import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent_project.llm import LocalClient, ModelClient, OpenRouterClient
from agent_project.tools import get_recipe, search_recipes
from agent_project.tracing import append_trace

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_recipes",
            "description": (
                "Szuka przepisów po składnikach oraz opcjonalnym limicie czasu. "
                "Zwraca listę pasujących przepisów (id, tytuł, czas)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ingredients": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Lista dostępnych składników, np. ['kurczak', 'ryż']"
                        ),
                    },
                    "max_time_mins": {
                        "type": "integer",
                        "description": (
                            "Maksymalny czas przygotowania w minutach (opcjonalnie)"
                        ),
                    },
                },
                "required": ["ingredients"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recipe",
            "description": (
                "Pobiera pełne szczegóły przepisu i instrukcję gotowania po ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "recipe_id": {
                        "type": "string",
                        "description": "Unikalne ID przepisu, np. 'recipe_1'",
                    }
                },
                "required": ["recipe_id"],
            },
        },
    },
]


def validate_tool_call(
    name: str, raw_arguments: str | dict[str, Any]
) -> tuple[bool, str | None, dict[str, Any]]:
    """Sprawdza poprawność nazwy i argumentów wywołania narzędzia.

    Zwraca (czy_poprawne, komunikat_bledu, przetworzone_argumenty).
    """
    if isinstance(raw_arguments, str):
        try:
            args = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            return False, f"Błąd parsowania JSON w argumentach: {exc}", {}
    elif isinstance(raw_arguments, dict):
        args = raw_arguments
    else:
        return False, "Argumenty muszą być słownikiem lub ciągiem JSON.", {}

    if not isinstance(args, dict):
        return False, "Argumenty narzędzia muszą być obiektem JSON.", {}

    if name == "search_recipes":
        if "ingredients" not in args:
            return False, "Brak wymaganego pola 'ingredients'.", {}
        if not isinstance(args["ingredients"], list):
            return False, "Pole 'ingredients' musi być listą.", {}
        if not all(isinstance(item, str) for item in args["ingredients"]):
            return False, "Każdy element 'ingredients' musi być tekstem.", {}
        if "max_time_mins" in args and args["max_time_mins"] is not None:
            if not isinstance(args["max_time_mins"], int) or args["max_time_mins"] <= 0:
                return False, "Pole 'max_time_mins' musi być liczbą dodatnią.", {}
        return True, None, args

    if name == "get_recipe":
        if "recipe_id" not in args:
            return False, "Brak wymaganego pola 'recipe_id'.", {}
        if not isinstance(args["recipe_id"], str) or not args["recipe_id"].strip():
            return False, "Pole 'recipe_id' musi być niepustym tekstem.", {}
        return True, None, args

    return False, f"Nieznane narzędzie: '{name}'.", {}


def get_default_client() -> ModelClient:
    """Wybiera klienta: OpenRouter (gdy skonfigurowany w .env) lub LocalClient."""
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("MODEL_NAME")
    if api_key and model and api_key != "replace-with-your-individual-course-key":
        return OpenRouterClient()
    return LocalClient()


def run_agent(
    user_query: str,
    client: ModelClient | None = None,
    trace_file: Path | str | None = None,
    max_steps: int = 12,
) -> dict[str, Any]:
    """Uruchamia ograniczoną pętlę agenta z walidacją narzędzi i śledzeniem JSONL."""
    active_client = client or get_default_client()
    target_trace = Path(trace_file) if trace_file else Path("traces/run.jsonl")

    if target_trace.exists():
        target_trace.unlink()

    print("=" * 60)
    print("ZAPYTANIE UŻYTKOWNIKA:", user_query)
    print("KLIENT MODELU:", type(active_client).__name__)
    print("=" * 60)

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "Jesteś asystentem kulinarnym - Planerem Obiadu. "
                "Twoim zadaniem jest znalezienie i polecenie idealnego przepisu.\n"
                "1. Najpierw przeszukaj bazę narzędziem 'search_recipes'.\n"
                "2. Jeśli znajdziesz pasujące danie, użyj 'get_recipe', "
                "aby poznać pełną instrukcję.\n"
                "3. Jeśli w bazie nie ma pasującego przepisu, powiedz o tym "
                "wprost i wyjaśnij dlaczego.\n"
                "4. Na koniec przedstaw użytkownikowi gotową propozycję z instrukcją."
            ),
        },
        {"role": "user", "content": user_query},
    ]

    final_answer = ""
    status = "completed"
    steps_taken = 0

    for step in range(max_steps):
        steps_taken = step + 1
        print(f"\n[Krok {steps_taken}/{max_steps}] Agent podejmuje decyzję...")

        response = active_client.complete(messages=messages, tools=TOOLS)
        append_trace(target_trace, f"step_{step}_complete", response)

        model_msg: dict[str, Any] = {"role": "assistant"}
        response_text = response.get("text") or ""
        model_msg["content"] = response_text
        if response_text:
            print(f"Model: {response_text}")

        tool_calls = response.get("tool_calls") or []
        if tool_calls:
            model_msg["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": (
                            call["arguments"]
                            if isinstance(call["arguments"], str)
                            else json.dumps(call["arguments"])
                        ),
                    },
                }
                for call in tool_calls
            ]
        messages.append(model_msg)

        if not tool_calls:
            final_answer = response_text
            print("\n[KONIEC] Agent nie potrzebuje kolejnych narzędzi.")
            break

        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_id = tool_call["id"]
            raw_args = tool_call.get("arguments", "{}")

            valid, err_msg, parsed_args = validate_tool_call(tool_name, raw_args)
            if not valid:
                print(f" [BŁĄD WALIDACJI] {tool_name}: {err_msg}")
                tool_result: dict[str, Any] = {"error": err_msg}
            else:
                print(f" ---> Wywołuję: {tool_name}({parsed_args})")
                try:
                    if tool_name == "search_recipes":
                        tool_result = search_recipes(**parsed_args)
                    elif tool_name == "get_recipe":
                        tool_result = get_recipe(**parsed_args)
                    else:
                        tool_result = {"error": f"Nieznane narzędzie: {tool_name}"}
                except Exception as exc:
                    tool_result = {"error": f"Wyjątek wykonania narzędzia: {exc}"}

            tool_msg = {
                "role": "tool",
                "tool_call_id": tool_id,
                "content": json.dumps(tool_result, ensure_ascii=False),
            }
            messages.append(tool_msg)
            payload = (
                tool_result
                if isinstance(tool_result, dict)
                else {"items": tool_result}
            )
            append_trace(
                target_trace,
                f"step_{step}_tool_{tool_name}_result",
                payload,
            )
    else:
        status = "step_limit_reached"
        print("\n[UWAGA] Pętla osiągnęła maksymalny limit kroków.")

    return {
        "status": status,
        "steps_taken": steps_taken,
        "final_answer": final_answer,
        "trace_file": str(target_trace),
    }


if __name__ == "__main__":
    test_query = (
        "Wróciłem zmęczony z pracy. Mam tylko makaron, pomidory i cebulę, "
        "a chcę zjeść coś ciepłego w maksymalnie 20 minut. Co możesz zaproponować?"
    )
    try:
        run_agent(test_query)
    except Exception as exc:
        print(f"\n[BŁĄD POŁĄCZENIA]: {exc}")
        print(
            "\nAby uruchomić agenta na żywo, upewnij się, że:\n"
            "  1. Podałeś OPENROUTER_API_KEY w .env (wymóg kursowy), LUB\n"
            "  2. Masz aktywną lokalną usługę Ollama (model qwen2.5:3b).\n"
            "Wszystkie testy jednostkowe możesz uruchomić offline przez: uv run pytest"
        )
