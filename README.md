# Nutrition Helper

Multi-agent chatbot: OpenAI Agents SDK, Chainlit, ChromaDB (RAG), Exa MCP, Python 3.13.

```
User -> food_topic_guardrail -> Breakfast Advisor (orchestrator)
          |- Breakfast Planner Assistant   (agent as tool: breakfast-planner)
          |- Nutrition Assistant           (agent as tool: calorie-calculator)
          |      |- calorie_lookup_tool    RAG over ChromaDB collection nutrition_db
          |      '- Exa web search         fallback for foods not in the database
          '- Breakfast Price Checker       (handoff, prices in INR, Exa web search)
```

Memory: one `SQLiteSession` per chat. Login: `CHAINLIT_USERNAME` / `CHAINLIT_PASSWORD`.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # fill in keys
chainlit create-secret          # paste the value into CHAINLIT_AUTH_SECRET in .env
python rag_setup/create_chroma_db.py
cd multi_agent_chatbot && chainlit run agentic_chatbot.py -w
```

## Deploy on Render

1. Push this repo to GitHub (public): `git add . && git commit -m "Nutrition Helper" && git push`
2. Render -> New -> Web Service -> pick the repo. Type: Free.
3. Build command: `pip install -r requirements.txt && python rag_setup/create_chroma_db.py`
4. Start command: `cd multi_agent_chatbot && chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0`
5. Environment: `OPENAI_API_KEY`, `EXA_API_KEY`, `DEFAULT_MODEL=gpt-5-nano`, `CHAINLIT_AUTH_SECRET`, `CHAINLIT_USERNAME`, `CHAINLIT_PASSWORD`, `PYTHON_VERSION=3.13.5`
   (or use "Add from .env"). `render.yaml` holds the same settings as a blueprint.
6. Redeploy = `git push`. The URL stays the same. Free instances sleep after ~15 min.

## Dataset

`data/calories.csv` ships with 108 common Indian and global foods so the app works immediately.
For the full 2,225-food Kaggle dataset (CC0), replace the file keeping these columns
(`FoodCategory, FoodItem, per100grams, Cals_per100grams, KJ_per100grams`), delete `chroma/`,
and rerun `python rag_setup/create_chroma_db.py`.

## Demo script (viva)

1. Log in, click **High-protein veg breakfasts**, open the steps to show the tools.
2. Ask **"how much would those cost?"** -> memory + handoff to the Price Checker.
3. Ask a coding question -> the guardrail blocks it.
4. Change diet/goal in settings -> answers adapt. Point at the monitoring footer.

## Optional MLflow tracing (bonus points, local only)

```bash
pip install mlflow
ENABLE_MLFLOW=1 chainlit run agentic_chatbot.py   # from multi_agent_chatbot/
mlflow ui                                          # http://localhost:5000
```
