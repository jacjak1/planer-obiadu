# My Agent Project

Student project for **Designing LLM/VLM Agents**.

## Setup

Create your own repository with **Use this template**, then clone your new
repository:

```bash
git clone <your-repository-url>
cd <your-repository-directory>
uv sync --locked
cp .env.example .env
uv run pytest
```

Add the individual OpenRouter key supplied by the instructor to `.env`. Never
commit this file or place the key in code, traces, issues, or reports.

## Coding Agent

If you already use Codex or Claude Code, nothing else is required. Otherwise,
install [Antigravity CLI](https://antigravity.google/docs/cli/install/) before
Meeting 1.

## Project Brief

- **Project title:** Dinner Planner (Planer Obiadu)
- **Intended user:** A busy person who has some ingredients but little time. They want a quick recipe for a meal.
- **Problem and primary task:** The user gives ingredients and time limit. The agent searches for a good recipe and gives cooking instructions.
- **Why an agent is appropriate:** The agent uses tools to search a local database. It decides which recipe is the best for the user and tells them how to cook it.
- **Planned data:** A local JSON file (`data/recipes.json`) with ingredients, time, and instructions.
- **Planned tools:** `search_recipes(ingredients, max_time_mins)` and `get_recipe(recipe_id)`.
- **Planned visual input:** Optional: user can send a photo of the fridge to recognize ingredients.
- **Success criteria:** The agent gets the user's message, uses tools, and gives a formatted recipe.
- **Non-goals and safety boundaries:** The agent does not order food online. It does not make medical diets. It only suggests recipes from the local database.

## Checkpoint 1 Demonstrations (Evidence)

The project includes two recorded execution traces in `evidence/`:
- `evidence/run_success.jsonl` — **Successful run:** The user provides ingredients (`makaron`, `pomidory`, `cebula`) and a 20-minute limit. The agent searches recipes with `search_recipes`, retrieves full instructions with `get_recipe`, and presents a complete recipe in Polish.
- `evidence/run_unsuccessful.jsonl` — **Unsuccessful run:** The user provides ingredients not present in the database (`truskawki`, `musztarda`). The agent searches the database, observes the empty result, replans without calling `get_recipe`, and clearly informs the user that no suitable meal could be prepared with those constraints.

## Starter Code

The repository contains only:

- `src/agent_project/llm.py` — an OpenRouter client and a mock client. A live
  call returns the text, tool calls, finish reason, model, provider, latency,
  and token usage with cost. Requests time out after 60 seconds and replies are
  limited to 1,024 tokens. If a provider returns an empty reply instead of the
  model's answer, the client retries once on another provider.
  `image_part(path)` adds an image to a message;
- `src/agent_project/tracing.py` — a JSON Lines trace helper;
- `tests/test_setup.py` — setup checks;
- `data/` — approved project data;
- `traces/` — generated traces, ignored by Git; and
- `evidence/` — the traces and results you submit.

The agent loop, domain tools, state, retrieval, multimodal behavior, evaluation,
and safety controls are intentionally left for you to design and implement.

## Course Limits

- One model for all live work: `google/gemma-4-26b-a4b-it`.
- USD 2 per key for the whole course, enforced by OpenRouter.
- In your own code: at most 12 model steps and USD 0.10 per agent run.

## Working with the Course Model

- The model usually requests one tool call per turn. Tell it in the system
  prompt that independent calls may be requested together.
- For typed output, such as a plan or facts read from an image, offer one tool
  whose parameters are your Pydantic schema and validate its arguments. Keep
  `tool_choice` at its default, `"auto"`, and give lists a maximum length;
  free-form JSON output sometimes repeats itself until the token limit.
- Results vary between identical runs. Run your fixed evaluation set at least
  three times and report the worst run as well as the average.
- A typical agent run costs well under USD 0.01. Use the mock client in tests.
- Copy the traces you submit to `evidence/`. Check them first for keys,
  personal data, and absolute file paths.

## Commands

Run repeatable mock tests and linter checks:

```bash
uv run pytest
uv run ruff check .
```

Run the agent:

```bash
uv run python -m agent_project.main
```

Use the assignments published on the course website as the source of truth.
