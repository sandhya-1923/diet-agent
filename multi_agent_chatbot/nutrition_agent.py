"""Nutrition Helper: all agents, tools and the guardrail.

Flow:  user -> food_topic_guardrail -> Breakfast Advisor (orchestrator)
         |- Breakfast Planner      (agent used as a tool)
         |- Nutrition Assistant    (agent used as a tool; calorie_lookup_tool RAG, Exa fallback)
         '- Price Checker          (handoff; Exa web search)
"""
import asyncio
import os
import sys
from pathlib import Path

import chromadb
from agents import (
    Agent,
    GuardrailFunctionOutput,
    ModelSettings,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
)
from agents.mcp import MCPServerStreamableHttp
from dotenv import load_dotenv
from openai.types.shared import Reasoning
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
load_dotenv()  # also honour a .env in the working directory

MODEL = os.getenv("OPENAI_DEFAULT_MODEL", "gpt-5-nano")
EXA_TIMEOUT = 200  # Exa can be slow under load; a short timeout made searches fail
SETTINGS = ModelSettings(reasoning=Reasoning(effort="low"))

# --------------------------------------------------------------------------- RAG
CHROMA_PATH = ROOT / "chroma"
_collection = None


def _get_collection():
    """Open the ChromaDB collection; build it from the CSV if it does not exist."""
    global _collection
    if _collection is None:
        sys.path.insert(0, str(ROOT / "rag_setup"))
        from create_chroma_db import COLLECTION, build

        build()  # no-op when already indexed
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _collection = client.get_collection(COLLECTION)
    return _collection


def warm_up() -> None:
    """Load the embedding model once at startup so the first user query is fast."""
    _get_collection().query(query_texts=["banana"], n_results=1)


def _search_foods(query: str) -> str:
    result = _get_collection().query(query_texts=[query], n_results=3)
    docs = result["documents"][0]
    if not docs:
        return "No match found in the nutrition database."
    return "Closest foods in the database (calories per 100 g):\n" + "\n".join(
        f"- {d}" for d in docs
    )


@function_tool
async def calorie_lookup_tool(food: str) -> str:
    """Look up calories per 100 g for a food in the nutrition database (semantic search).

    Args:
        food: Name of a single food or ingredient, e.g. "banana" or "cooked rice".
    """
    # Run in a thread so the first call (model load) never blocks the whole server.
    return await asyncio.to_thread(_search_foods, food)


# --------------------------------------------------------------------- Guardrail
class FoodTopicOutput(BaseModel):
    only_about_food: bool
    reasoning: str


food_classifier = Agent(
    name="Food topic classifier",
    instructions=(
        "Decide whether the user's message is about food, nutrition, diet, calories, "
        "recipes, meal planning, cooking, ingredients or food prices. Short follow-ups "
        "such as 'how much would those cost?' or 'make it vegetarian' count as food. "
        "Greetings count as food. Coding, maths, politics, homework, etc. do not. "
        "Set only_about_food accordingly."
    ),
    output_type=FoodTopicOutput,
    model=MODEL,
    model_settings=SETTINGS,
)


@input_guardrail
async def food_topic_guardrail(
    ctx: RunContextWrapper[None],
    agent: Agent,
    input: str | list[TResponseInputItem],
) -> GuardrailFunctionOutput:
    result = await Runner.run(food_classifier, input, context=ctx.context)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.only_about_food,
    )


# ------------------------------------------------------------------------ MCP
def make_exa_server() -> MCPServerStreamableHttp:
    """Exa web-search MCP server. The key MUST be in the URL as exaApiKey=."""
    key = os.getenv("EXA_API_KEY", "")
    return MCPServerStreamableHttp(
        name="Exa",
        params={"url": f"https://mcp.exa.ai/mcp?exaApiKey={key}", "timeout": EXA_TIMEOUT},
        cache_tools_list=True,
        client_session_timeout_seconds=EXA_TIMEOUT,
    )


# ----------------------------------------------------------------------- Agents
def build_advisor(exa: MCPServerStreamableHttp | None) -> Agent:
    """Create the full agent team for one chat (the MCP connection is per chat)."""
    mcp = [exa] if exa is not None else []

    price_checker = Agent(
        name="Breakfast Price Checker Assistant",
        handoff_description="Finds approximate prices of breakfast items or ingredients in INR.",
        instructions=(
            "You estimate approximate prices in Indian rupees (INR) for the breakfast "
            "items or ingredients discussed in the conversation. Use the Exa web search "
            "tool to find current prices, then give a short table with item, quantity and "
            "approximate price, plus a total. Say clearly that prices are approximate and "
            "vary by city and store."
        ),
        mcp_servers=mcp,
        model=MODEL,
        model_settings=SETTINGS,
    )

    nutrition = Agent(
        name="Nutrition Assistant",
        instructions=(
            "You calculate calories for a food or a whole meal. For each ingredient call "
            "calorie_lookup_tool first (values are kcal per 100 g). Only use a database "
            "result if it is truly the same food. If the food is not in the database "
            "(e.g. paneer paratha, aloo sandwich), use Exa web search to find the recipe "
            "and typical ingredient amounts, then look up each ingredient. Show a short "
            "ingredient-by-ingredient breakdown and a total in kcal. State portion "
            "assumptions."
        ),
        tools=[calorie_lookup_tool],
        mcp_servers=mcp,
        model=MODEL,
        model_settings=SETTINGS,
    )

    planner = Agent(
        name="Breakfast Planner Assistant",
        instructions=(
            "You plan healthy breakfasts that fit the user's preferences (diet type, goal, "
            "allergies, time available, Indian or global cuisine). Suggest 2-3 options with "
            "ingredients and quick steps. Use Exa web search for recipe ideas when helpful. "
            "Respect any diet profile given in the message."
        ),
        mcp_servers=mcp,
        model=MODEL,
        model_settings=SETTINGS,
    )

    return Agent(
        name="Breakfast Advisor",
        instructions=(
            "You are Nutrition Helper's Breakfast Advisor. Pick the right specialist:\n"
            "- Meal ideas or plans -> call the breakfast-planner tool.\n"
            "- Calories of a food or meal -> call the calorie-calculator tool.\n"
            "- Cost or price questions -> hand off to the Breakfast Price Checker Assistant.\n"
            "You may combine the planner and calorie tools (plan first, then calories). "
            "Always honour the user's diet profile if one is given. Keep answers clear, "
            "friendly and concise. You only discuss food and nutrition."
        ),
        tools=[
            planner.as_tool(
                tool_name="breakfast-planner",
                tool_description="Plans healthy breakfasts for the user's preferences.",
            ),
            nutrition.as_tool(
                tool_name="calorie-calculator",
                tool_description="Calculates calories for a food or meal, ingredient by ingredient.",
            ),
        ],
        handoffs=[price_checker],
        input_guardrails=[food_topic_guardrail],
        model=MODEL,
        model_settings=SETTINGS,
    )
