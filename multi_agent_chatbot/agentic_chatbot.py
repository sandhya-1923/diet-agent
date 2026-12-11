"""Chainlit UI for Nutrition Helper.

Run locally:   cd multi_agent_chatbot && chainlit run agentic_chatbot.py -w
"""
import os
import time

import chainlit as cl
from agents import Runner, SQLiteSession
from agents.exceptions import InputGuardrailTripwireTriggered
from chainlit.input_widget import Select
from openai.types.responses import ResponseTextDeltaEvent

import nutrition_agent as na

# Optional MLflow tracing (local only):  ENABLE_MLFLOW=1  pip install mlflow
# then run `mlflow ui` and open http://localhost:5000
if os.getenv("ENABLE_MLFLOW") == "1":
    try:
        import mlflow

        mlflow.set_experiment("nutrition-helper")
        mlflow.openai.autolog()
    except Exception as exc:  # tracing must never break the app
        print(f"MLflow tracing disabled: {exc}")

na.warm_up()  # pre-load the embedding model so the first query does not freeze the server

DIET_TYPES = ["No preference", "Vegetarian", "Vegan", "Eggetarian", "Non-vegetarian", "Jain"]
GOALS = ["General healthy eating", "Weight loss", "Muscle gain", "High protein", "Low carb", "Diabetic friendly"]


# ------------------------------------------------------------------------ auth
@cl.password_auth_callback
async def auth_callback(username: str, password: str):
    if (
        username == os.getenv("CHAINLIT_USERNAME", "admin")
        and password == os.getenv("CHAINLIT_PASSWORD", "admin")
    ):
        return cl.User(identifier=username, metadata={"role": "user"})
    return None


# --------------------------------------------------------------------- starters
@cl.set_starters
async def starters():
    return [
        cl.Starter(label="High-protein veg breakfasts", message="Suggest 3 high-protein vegetarian breakfasts."),
        cl.Starter(label="Calories in my meal", message="How many calories are in 2 boiled eggs, 2 slices of whole wheat bread and a banana?"),
        cl.Starter(label="Paneer paratha calories", message="How many calories are in one paneer paratha?"),
        cl.Starter(label="Quick 10-minute ideas", message="I have only 10 minutes. What can I eat for a healthy breakfast?"),
    ]


# ------------------------------------------------------------------------- chat
@cl.on_chat_start
async def on_chat_start():
    # Each chat gets its own memory (the class code shared ONE session between all users).
    session_id = cl.user_session.get("id")
    cl.user_session.set("session", SQLiteSession(session_id, "conversations.db"))

    # Connect Exa MCP once per chat and build the agent team around it.
    exa = na.make_exa_server()
    try:
        await exa.connect()
        cl.user_session.set("exa", exa)
    except Exception as exc:
        await cl.Message(content=f"Web search is unavailable right now ({exc}). The calorie database still works.").send()
        exa = None  # agents are built without web search
    cl.user_session.set("advisor", na.build_advisor(exa))

    cl.user_session.set("profile", {"diet": DIET_TYPES[0], "goal": GOALS[0]})
    await cl.ChatSettings(
        [
            Select(id="diet", label="Diet type", values=DIET_TYPES, initial_index=0),
            Select(id="goal", label="Goal", values=GOALS, initial_index=0),
        ]
    ).send()


@cl.on_settings_update
async def on_settings_update(settings):
    cl.user_session.set("profile", {"diet": settings["diet"], "goal": settings["goal"]})


@cl.on_chat_end
async def on_chat_end():
    exa = cl.user_session.get("exa")
    if exa is not None:
        try:
            await exa.cleanup()
        except Exception:
            pass


def _with_profile(text: str) -> str:
    p = cl.user_session.get("profile") or {}
    notes = []
    if p.get("diet") and p["diet"] != DIET_TYPES[0]:
        notes.append(f"diet: {p['diet']}")
    if p.get("goal") and p["goal"] != GOALS[0]:
        notes.append(f"goal: {p['goal']}")
    return f"[User diet profile - {', '.join(notes)}]\n{text}" if notes else text


@cl.on_message
async def on_message(message: cl.Message):
    advisor = cl.user_session.get("advisor")
    session = cl.user_session.get("session")
    reply = cl.Message(content="")
    steps: dict[str, cl.Step] = {}
    agents_used, tools_used = {advisor.name}, []
    started = time.perf_counter()

    try:
        result = Runner.run_streamed(advisor, _with_profile(message.content), session=session)
        async for event in result.stream_events():
            if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                await reply.stream_token(event.data.delta)

            elif event.type == "agent_updated_stream_event":
                agents_used.add(event.new_agent.name)

            elif event.type == "run_item_stream_event":
                item = event.item
                if item.type == "tool_call_item":
                    raw = item.raw_item
                    name = getattr(raw, "name", None) or getattr(raw, "type", "tool")
                    call_id = getattr(raw, "call_id", None) or getattr(raw, "id", name)
                    tools_used.append(name)
                    step = cl.Step(name=f"Tool: {name}", type="tool")
                    step.input = str(getattr(raw, "arguments", ""))
                    await step.send()
                    steps[call_id] = step
                elif item.type == "tool_call_output_item":
                    raw = item.raw_item
                    call_id = raw.get("call_id") if isinstance(raw, dict) else getattr(raw, "call_id", None)
                    step = steps.get(call_id)
                    if step is not None:
                        step.output = str(item.output)[:1500]
                        await step.update()
                elif item.type == "handoff_output_item":
                    target = getattr(item.target_agent, "name", "another agent")
                    agents_used.add(target)
                    step = cl.Step(name=f"Handoff to {target}", type="tool")
                    step.output = f"Conversation passed from {item.source_agent.name} to {target}."
                    await step.send()
    except InputGuardrailTripwireTriggered:
        await cl.Message(
            content="I can only help with food, nutrition, recipes and meal planning. Ask me something about what to eat!"
        ).send()
        return
    except Exception as exc:
        await cl.Message(content=f"Something went wrong: `{exc}`").send()
        return

    await reply.send()

    # Monitoring footer: latency, model, tokens, agents, tools
    latency = time.perf_counter() - started
    try:
        tokens = result.context_wrapper.usage.total_tokens
    except Exception:
        tokens = "n/a"
    footer = (
        f"{latency:.1f}s · {na.MODEL} · {tokens} tokens · "
        f"agents: {', '.join(sorted(agents_used))} · "
        f"tools: {', '.join(tools_used) if tools_used else 'none'}"
    )
    await cl.Message(content=f"<sub>{footer}</sub>", author="monitor").send()
