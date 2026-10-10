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

## System Design and Features
The system is built locally without Docker. We use `uv` to manage packages.

- **Local Execution:** We run the model locally. We use Ollama with the `qwen2.5:3b` model from Hugging Face. This model is small and fast. We do not use slow "thinking" models.
- **Model Client:** We wrote a `LocalClient` in `src/agent_project/llm.py`. It connects to local Ollama on `localhost:11434`. It works like the OpenAI API.
- **Agent Loop:** The main file `src/agent_project/main.py` has a loop. It sends the user message to the model. We put a limit of 12 steps so it does not run forever.
- **Tools:** When the model wants to use a tool, `main.py` runs the Python function from `src/agent_project/tools.py`. It sends the result back to the model.
- **Future Work:** In the future, we will add caching to save time if we ask the same question again. We will also use RAG (vectors and cosine similarity) instead of simple JSON search.
