# Agent System Design & Project Brief

## Project Brief: Dinner Planner
- **Project title:** Dinner Planner (Planer Obiadu)
- **Intended user:** A busy person who has some ingredients but little time. They want a quick recipe for a meal.
- **Problem and primary task:** The user gives ingredients and time limit. The agent searches for a good recipe and gives cooking instructions.
- **Why an agent is appropriate:** The agent uses tools to search a local database. It decides which recipe is the best for the user and tells them how to cook it.
- **Planned data:** A local JSON file (`data/recipes.json`) with ingredients, time, and instructions.
- **Planned tools:** 
  1. `search_recipes(ingredients: list, max_time_mins: int)` - Returns a short list of good recipes.
  2. `get_recipe(recipe_id: str)` - Returns the full recipe details.
- **Planned visual input:** Optional: user can send a photo of the fridge to recognize ingredients.
- **Success criteria:** The agent gets the user's message, uses `search_recipes`, gets details with `get_recipe`, and gives a formatted recipe in Polish.
- **Non-goals and safety boundaries:** The agent does not order food online. It does not make medical diets. It only suggests recipes from the database.

## System Design and Architecture
The system is built locally with Python 3.12 managed by `uv`.

- **Model Clients:**
  - `LocalClient`: Domyślny i główny klient projektu. Uruchamia model lokalnie przez Ollama (`qwen2.5:3b` na `http://localhost:11434/v1`). Zapewnia pełną prywatność, brak kosztów i działanie offline.
  - `MockClient`: Deterministyczny klient wykorzystywany w testach jednostkowych pytest (`tests/test_agent.py`), umożliwiający powtarzalne testowanie pętli agenta bez uruchamiania serwera.
  - `OpenRouterClient`: Opcjonalny klient sieciowy.
- **Tool Request Validation:**
  - `validate_tool_call()` in `main.py` validates arguments before executing any tool (`search_recipes`, `get_recipe`). If malformed parameters are provided, the error is fed back to the model as a tool error.
- **Bounded Agent Loop:**
  - `main.py` runs a loop with a strict limit of 12 steps. It stops when the agent outputs a final text answer without tool calls, or if the step limit is reached.
- **Observability and Traces:**
  - All decisions, tool calls, and tool results are recorded in JSONL format via `append_trace()`.
  - Checkpoint traces are stored in `evidence/run_success.jsonl` and `evidence/run_unsuccessful.jsonl`.
- **Future Work:**
  - Add image input support to inspect photos of the fridge.
  - Add semantic search / RAG vector embeddings for recipes instead of keyword matching.
