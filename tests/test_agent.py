import json
from pathlib import Path

from agent_project.llm import MockClient
from agent_project.main import run_agent, validate_tool_call
from agent_project.tools import get_recipe, search_recipes


def test_search_recipes_match() -> None:
    results = search_recipes(["makaron"])
    assert len(results) >= 1
    assert any(r["id"] == "recipe_1" for r in results)


def test_search_recipes_time_filter() -> None:
    # Przepis 1 trwa 15 minut, więc przy filtrze 10 minut nie powinien się pojawić
    filtered = search_recipes(["makaron"], max_time_mins=10)
    assert len(filtered) == 0

    # Sałatka grecka (recipe_3) trwa 10 minut
    fast = search_recipes(["pomidor"], max_time_mins=10)
    assert any(r["id"] == "recipe_3" for r in fast)


def test_search_recipes_no_match() -> None:
    results = search_recipes(["kawior", "trufla"])
    assert results == []


def test_get_recipe_success() -> None:
    recipe = get_recipe("recipe_1")
    assert recipe["id"] == "recipe_1"
    assert "instructions" in recipe
    assert "pomidory" in recipe["ingredients"]


def test_get_recipe_not_found() -> None:
    result = get_recipe("recipe_999_nonexistent")
    assert "error" in result


def test_validate_tool_call_valid() -> None:
    valid, err, args = validate_tool_call(
        "search_recipes",
        '{"ingredients": ["kurczak"], "max_time_mins": 30}',
    )
    assert valid is True
    assert err is None
    assert args["ingredients"] == ["kurczak"]
    assert args["max_time_mins"] == 30

    valid, err, args = validate_tool_call(
        "get_recipe",
        {"recipe_id": "recipe_2"},
    )
    assert valid is True
    assert err is None
    assert args["recipe_id"] == "recipe_2"


def test_validate_tool_call_invalid() -> None:
    # search_recipes z brakiem ingredients
    valid, err, _ = validate_tool_call("search_recipes", "{}")
    assert valid is False
    assert "ingredients" in (err or "")

    # search_recipes z niepoprawnym typem ingredients
    valid, err, _ = validate_tool_call(
        "search_recipes",
        '{"ingredients": "kurczak"}',
    )
    assert valid is False

    # search_recipes z ujemnym czasem
    valid, err, _ = validate_tool_call(
        "search_recipes",
        '{"ingredients": ["ryż"], "max_time_mins": -5}',
    )
    assert valid is False

    # get_recipe z pustym ID
    valid, err, _ = validate_tool_call("get_recipe", '{"recipe_id": ""}')
    assert valid is False

    # nieznane narzędzie
    valid, err, _ = validate_tool_call("delete_all", "{}")
    assert valid is False


def test_mock_agent_successful_run(tmp_path: Path) -> None:
    mock_responses = [
        # Krok 1: Model decyduje się przeszukać bazę
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "search_recipes",
                    "arguments": json.dumps({
                        "ingredients": ["makaron", "pomidory"],
                        "max_time_mins": 20,
                    }),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 120,
            "usage": {"cost": 0.001, "total_tokens": 50},
        },
        # Krok 2: Model wybiera przepis i prosi o pełną instrukcję
        {
            "text": "Znalazłem pasujący przepis. Pobieram szczegóły.",
            "tool_calls": [
                {
                    "id": "call_2",
                    "name": "get_recipe",
                    "arguments": json.dumps({"recipe_id": "recipe_1"}),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 110,
            "usage": {"cost": 0.001, "total_tokens": 70},
        },
        # Krok 3: Model prezentuje końcową odpowiedź i kończy działanie
        {
            "text": (
                "Polecam Makaron z sosem pomidorowym. "
                "Czas przygotowania to 15 minut. Instrukcja: ugotuj makaron..."
            ),
            "tool_calls": [],
            "finish_reason": "stop",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 90,
            "usage": {"cost": 0.001, "total_tokens": 100},
        },
    ]

    client = MockClient(mock_responses)
    trace_file = tmp_path / "mock_success_trace.jsonl"

    result = run_agent(
        "Mam makaron i pomidory, chcę obiad w 20 minut.",
        client=client,
        trace_file=trace_file,
    )

    assert result["status"] == "completed"
    assert result["steps_taken"] == 3
    assert "Makaron z sosem pomidorowym" in result["final_answer"]
    assert trace_file.exists()

    trace_lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(trace_lines) == 5  # step_0, tool_result, step_1, tool_result, step_2


def test_mock_agent_unsuccessful_run_no_matches(tmp_path: Path) -> None:
    mock_responses = [
        # Krok 1: Model szuka przepisu ze składnikami, których nie ma w bazie
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "search_recipes",
                    "arguments": json.dumps({
                        "ingredients": ["truskawki", "musztarda"],
                        "max_time_mins": 15,
                    }),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 100,
            "usage": {"cost": 0.0005, "total_tokens": 40},
        },
        # Krok 2: Model po otrzymaniu pustej listy stwierdza brak możliwości celu
        {
            "text": (
                "Niestety w naszej bazie przepisów nie ma dania łączącego truskawki "
                "i musztardę w 15 minut. Nie mogę zaproponować odpowiedniego posiłku."
            ),
            "tool_calls": [],
            "finish_reason": "stop",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 95,
            "usage": {"cost": 0.0005, "total_tokens": 60},
        },
    ]

    client = MockClient(mock_responses)
    trace_file = tmp_path / "mock_unsuccessful_trace.jsonl"

    result = run_agent(
        "Mam tylko truskawki i musztardę, zrób obiad w 15 minut.",
        client=client,
        trace_file=trace_file,
    )

    assert result["status"] == "completed"
    assert result["steps_taken"] == 2
    assert "Niestety" in result["final_answer"]
    assert trace_file.exists()


def test_mock_agent_step_limit_guard(tmp_path: Path) -> None:
    # Model w nieskończoność wywołuje narzędzie
    endless_responses = [
        {
            "text": "",
            "tool_calls": [
                {
                    "id": f"call_{i}",
                    "name": "search_recipes",
                    "arguments": json.dumps({"ingredients": ["makaron"]}),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 50,
            "usage": {"cost": 0.0001, "total_tokens": 20},
        }
        for i in range(15)
    ]

    client = MockClient(endless_responses)
    trace_file = tmp_path / "mock_limit_trace.jsonl"

    result = run_agent(
        "Szukaj bez końca.",
        client=client,
        trace_file=trace_file,
        max_steps=5,  # testujemy bezpiecznik pętli przy limicie 5 kroków
    )

    assert result["status"] == "step_limit_reached"
    assert result["steps_taken"] == 5
