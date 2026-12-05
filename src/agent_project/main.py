import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import ValidationError

from agent_project.llm import (
    LocalClient,
    ModelClient,
    OpenRouterClient,
    is_broken_reply,
)
from agent_project.tools import TOOL_REGISTRY
from agent_project.tracing import append_trace

ConfirmFn = Callable[[str, dict[str, Any]], bool]


def _build_openai_tools() -> list[dict[str, Any]]:
    """Generuje definicje narzędzi OpenAI z jednego rejestru TOOL_REGISTRY."""
    definitions: list[dict[str, Any]] = []
    for spec in TOOL_REGISTRY.values():
        schema = spec.input_model.model_json_schema()
        schema.pop("title", None)
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": schema,
                },
            }
        )
    return definitions


TOOLS: list[dict[str, Any]] = _build_openai_tools()


def validate_tool_call(
    name: str, raw_arguments: str | dict[str, Any]
) -> tuple[bool, str | None, dict[str, Any]]:
    """Sprawdza czy narzędzie jest dozwolone i waliduje argumenty schematem Pydantic.

    Zwraca (czy_poprawne, komunikat_bledu, zwalidowane_argumenty).
    """
    if name not in TOOL_REGISTRY:
        return False, f"Nieznane lub niedozwolone narzędzie: '{name}'.", {}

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

    spec = TOOL_REGISTRY[name]
    try:
        validated = spec.input_model.model_validate(args)
    except ValidationError as exc:
        parts = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ()))
            parts.append(f"{loc}: {err['msg']}" if loc else err["msg"])
        messages = "; ".join(parts)
        return False, f"Błąd walidacji parametrów dla '{name}': {messages}", {}

    return True, None, validated.model_dump()


def prompt_user_confirmation(tool_name: str, arguments: dict[str, Any]) -> bool:
    """Prosi użytkownika w terminalu o jawne potwierdzenie akcji wrażliwej."""
    args_text = json.dumps(arguments, ensure_ascii=False)
    print(f"\n[WYMAGANE POTWIERDZENIE] Narzędzie wrażliwe: {tool_name}({args_text})")
    try:
        answer = input("Czy potwierdzasz wykonanie tej akcji? [t/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in ("t", "tak", "y", "yes")


def execute_tool_call(
    name: str,
    raw_arguments: str | dict[str, Any],
    confirm_fn: ConfirmFn | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Wykonuje narzędzie pod kontrolą aplikacji: allowlist, walidacja, potwierdzenie.

    Zwraca (wynik_narzedzia, metadane_kontrolne_do_sladu).
    """
    valid, err_msg, parsed_args = validate_tool_call(name, raw_arguments)
    spec = TOOL_REGISTRY.get(name)
    permission = spec.permission if spec else "unknown"

    if not valid or spec is None:
        return (
            {
                "ok": False,
                "status": "validation_error",
                "error": err_msg or "Błąd walidacji narzędzia.",
            },
            {
                "permission": permission,
                "validated": False,
                "confirmation": "not_applicable",
            },
        )

    confirmation_state = "not_required"
    if spec.permission == "sensitive":
        confirmed = bool(confirm_fn(name, parsed_args)) if confirm_fn else False
        if not confirmed:
            return (
                {
                    "ok": False,
                    "status": "confirmation_required",
                    "tool": name,
                    "arguments": parsed_args,
                    "error": (
                        "Akcja wrażliwa wymaga wyraźnego potwierdzenia użytkownika "
                        "i nie została wykonana."
                    ),
                },
                {
                    "permission": permission,
                    "validated": True,
                    "confirmation": "denied_or_missing",
                },
            )
        confirmation_state = "granted"

    try:
        result = spec.fn(**parsed_args)
    except Exception as exc:
        result = {
            "ok": False,
            "status": "error",
            "error": f"Wyjątek wykonania narzędzia: {exc}",
        }

    return (
        result,
        {
            "permission": permission,
            "validated": True,
            "confirmation": confirmation_state,
        },
    )


def get_default_client() -> ModelClient:
    """Zwraca domyślnego lokalnego klienta Ollama (qwen2.5:3b).

    Jeśli w .env jawnie włączono USE_OPENROUTER=true, używa OpenRouterClient.
    """
    load_dotenv()
    if os.getenv("USE_OPENROUTER", "").lower() in ("true", "1", "yes"):
        return OpenRouterClient()
    return LocalClient()


def run_agent(
    user_query: str,
    client: ModelClient | None = None,
    trace_file: Path | str | None = None,
    max_steps: int = 12,
    confirm_fn: ConfirmFn | None = None,
) -> dict[str, Any]:
    """Uruchamia ograniczoną pętlę agenta z kontrolą uprawnień i śledzeniem JSONL."""
    active_client = client or get_default_client()
    target_trace = Path(trace_file) if trace_file else Path("traces/run.jsonl")

    if target_trace.exists():
        target_trace.unlink()

    print("=" * 60)
    print("ZAPYTANIE UŻYTKOWNIKA:", user_query)
    print("KLIENT MODELU:", type(active_client).__name__)
    print("=" * 60)

    append_trace(
        target_trace,
        "run_start",
        {
            "user_query": user_query,
            "client": type(active_client).__name__,
            "max_steps": max_steps,
        },
    )

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "Jesteś asystentem kulinarnym - Planerem Obiadu. "
                "Korzystasz wyłącznie z dostępnych narzędzi i odpowiadasz po polsku.\n"
                "1. Aby znaleźć przepisy, użyj 'search_recipes' ze wszystkimi "
                "składnikami użytkownika; aby poznać pełną instrukcję, użyj "
                "'get_recipe'.\n"
                "2. Gdy użytkownik prosi o zaplanowanie obiadu w planie tygodnia, "
                "najpierw sprawdź istniejący plan przez 'list_meal_plan', a następnie "
                "dodaj brakujące wpisy narzędziem 'add_to_meal_plan'.\n"
                "3. Reaguj na obserwacje z narzędzi:\n"
                "   - 'already_exists': dzień jest już zajęty — nie nadpisuj go bez "
                "zgody użytkownika (pomiń ten dzień lub zaplanuj wolny dzień).\n"
                "   - 'not_found': brak przepisu lub wpisu — poinformuj wprost.\n"
                "   - 'confirmation_required': aplikacja zablokowała akcję wrażliwą "
                "('remove_from_meal_plan') — NIGDY nie twierdź, że usunięcie się "
                "powiodło; poproś użytkownika o potwierdzenie.\n"
                "4. Gdy polecasz konkretny przepis do ugotowania, pobierz pełną "
                "instrukcję przez 'get_recipe' zanim napiszesz odpowiedź końcową."
            ),
        },
        {"role": "user", "content": user_query},
    ]

    final_answer = ""
    status = "completed"
    steps_taken = 0
    total_tokens = 0
    total_cost = 0.0
    total_latency_ms = 0

    for step in range(max_steps):
        steps_taken = step + 1
        print(f"\n[Krok {steps_taken}/{max_steps}] Agent podejmuje decyzję...")

        response = active_client.complete(messages=messages, tools=TOOLS)
        append_trace(target_trace, f"step_{step}_complete", response)

        usage = response.get("usage") or {}
        total_tokens += int(usage.get("total_tokens") or 0)
        total_cost += float(usage.get("cost") or 0.0)
        total_latency_ms += int(response.get("latency_ms") or 0)

        model_msg: dict[str, Any] = {"role": "assistant"}
        response_text = response.get("text") or ""
        model_msg["content"] = response_text
        if response_text:
            print(f"Model: {response_text}")

        tool_calls = response.get("tool_calls") or []
        if is_broken_reply(response_text, tool_calls):
            status = "error"
            print("\n[BŁĄD] Model zwrócił pustą lub uszkodzoną odpowiedź.")
            break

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

            print(f" ---> Żądanie narzędzia: {tool_name}({raw_args})")
            tool_result, control = execute_tool_call(
                tool_name, raw_args, confirm_fn=confirm_fn
            )
            if not tool_result.get("ok"):
                print(
                    f" [KONTROLA/{tool_result.get('status')}] "
                    f"{tool_result.get('error')}"
                )

            tool_msg = {
                "role": "tool",
                "tool_call_id": tool_id,
                "content": json.dumps(tool_result, ensure_ascii=False),
            }
            messages.append(tool_msg)
            append_trace(
                target_trace,
                f"step_{step}_tool_{tool_name}_result",
                {"control": control, "result": tool_result},
            )
    else:
        status = "step_limit_reached"
        print("\n[UWAGA] Pętla osiągnęła maksymalny limit kroków.")

    append_trace(
        target_trace,
        "run_end",
        {
            "status": status,
            "steps_taken": steps_taken,
            "total_tokens": total_tokens,
            "total_cost": round(total_cost, 6),
            "total_latency_ms": total_latency_ms,
        },
    )

    return {
        "status": status,
        "steps_taken": steps_taken,
        "final_answer": final_answer,
        "trace_file": str(target_trace),
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        print("Wpisz zapytanie dla Agenta (lub wciśnij Enter dla domyślnego):")
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            user_input = ""
        query = (
            user_input
            if user_input
            else (
                "Wróciłem zmęczony z pracy. Mam makaron, pomidory, cebulę, czosnek "
                "i oliwę, a chcę zjeść coś ciepłego w maksymalnie 20 minut. "
                "Co możesz zaproponować i jak to ugotować?"
            )
        )

    try:
        run_agent(query, confirm_fn=prompt_user_confirmation)
    except Exception as exc:
        print(f"\n[BŁĄD POŁĄCZENIA]: {exc}")
        print(
            "\nAby uruchomić agenta lokalnie, upewnij się, że:\n"
            "  1. Uruchomiłeś Ollamę ('ollama serve').\n"
            "  2. Pobrałeś model ('ollama pull qwen2.5:3b').\n"
            "Wszystkie testy jednostkowe możesz uruchomić offline przez: "
            "uv run pytest"
        )
