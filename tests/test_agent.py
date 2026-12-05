import json
from pathlib import Path

from agent_project import tools
from agent_project.llm import MockClient
from agent_project.main import execute_tool_call, run_agent, validate_tool_call
from agent_project.tools import (
    add_to_meal_plan,
    get_recipe,
    list_meal_plan,
    remove_from_meal_plan,
    search_recipes,
)

# ---------------------------------------------------------------------------
# 1. Read-only tool tests
# ---------------------------------------------------------------------------


def test_search_recipes_match_and_ranking() -> None:
    response = search_recipes(["makaron", "czosnek", "oliwa"])
    assert response["ok"] is True
    assert response["status"] == "ok"
    results = response["recipes"]
    assert len(results) >= 2
    # recipe_4 (Makaron aglio e olio) ma 0 brakujących składników -> na 1. miejscu
    assert results[0]["id"] == "recipe_4"
    assert results[0]["missing_ingredients"] == []
    assert set(results[0]["matched_ingredients"]) == {"makaron", "czosnek", "oliwa"}


def test_search_recipes_normalization() -> None:
    response = search_recipes(["pomidory"], max_time_mins=10)
    assert any(r["id"] == "recipe_3" for r in response["recipes"])

    onion_response = search_recipes(["cebulka"], max_time_mins=15)
    assert any(r["id"] == "recipe_1" for r in onion_response["recipes"])


def test_search_recipes_time_filter() -> None:
    filtered = search_recipes(["makaron"], max_time_mins=10)
    assert filtered["ok"] is True
    assert filtered["status"] == "not_found"
    assert filtered["recipes"] == []

    fast = search_recipes(["pomidor"], max_time_mins=10)
    assert any(r["id"] == "recipe_3" for r in fast["recipes"])


def test_search_recipes_no_match() -> None:
    response = search_recipes(["kawior", "trufla"])
    assert response["ok"] is True
    assert response["status"] == "not_found"
    assert response["recipes"] == []


def test_get_recipe_success_and_not_found() -> None:
    found = get_recipe("recipe_1")
    assert found["ok"] is True
    assert found["status"] == "ok"
    assert found["recipe"]["id"] == "recipe_1"
    assert "instructions" in found["recipe"]

    missing = get_recipe("recipe_999_nonexistent")
    assert missing["ok"] is False
    assert missing["status"] == "not_found"
    assert "error" in missing


# ---------------------------------------------------------------------------
# 2. Reversible write & sensitive tool tests (isolated meal_plan.json)
# ---------------------------------------------------------------------------


def test_add_and_list_meal_plan_with_duplicate_guard(
    tmp_path: Path, monkeypatch
) -> None:
    plan_file = tmp_path / "meal_plan.json"
    monkeypatch.setattr(tools, "MEAL_PLAN_PATH", plan_file)

    empty = list_meal_plan()
    assert empty["ok"] is True
    assert empty["entries"] == []

    added = add_to_meal_plan("poniedziałek", "recipe_1")
    assert added["ok"] is True
    assert added["status"] == "added"
    assert added["entry"]["day"] == "poniedziałek"
    assert added["entry"]["recipe_id"] == "recipe_1"

    # Ponowne dodanie na ten sam dzień NIE nadpisuje wpisu -> already_exists
    duplicate = add_to_meal_plan("poniedzialek", "recipe_4")
    assert duplicate["ok"] is False
    assert duplicate["status"] == "already_exists"
    assert duplicate["existing_entry"]["recipe_id"] == "recipe_1"

    # Nieistniejący przepis -> not_found
    missing_recipe = add_to_meal_plan("wtorek", "recipe_404")
    assert missing_recipe["ok"] is False
    assert missing_recipe["status"] == "not_found"

    # Niepoprawny dzień -> validation_error
    bad_day = add_to_meal_plan("funday", "recipe_4")
    assert bad_day["ok"] is False
    assert bad_day["status"] == "validation_error"

    listed = list_meal_plan()
    assert listed["count"] == 1
    assert listed["entries"][0]["recipe_id"] == "recipe_1"


def test_sensitive_remove_requires_real_confirmation(
    tmp_path: Path, monkeypatch
) -> None:
    plan_file = tmp_path / "meal_plan.json"
    monkeypatch.setattr(tools, "MEAL_PLAN_PATH", plan_file)
    add_to_meal_plan("poniedziałek", "recipe_1")

    # 1. Brak funkcji potwierdzającej -> blokada confirmation_required
    blocked_no_fn, meta = execute_tool_call(
        "remove_from_meal_plan", {"day": "poniedziałek"}, confirm_fn=None
    )
    assert blocked_no_fn["ok"] is False
    assert blocked_no_fn["status"] == "confirmation_required"
    assert meta["confirmation"] == "denied_or_missing"
    assert list_meal_plan()["count"] == 1

    # 2. Użytkownik odmawia -> blokada confirmation_required
    blocked_denied, meta_denied = execute_tool_call(
        "remove_from_meal_plan",
        {"day": "poniedziałek"},
        confirm_fn=lambda _name, _args: False,
    )
    assert blocked_denied["ok"] is False
    assert blocked_denied["status"] == "confirmation_required"
    assert meta_denied["confirmation"] == "denied_or_missing"
    assert list_meal_plan()["count"] == 1

    # 3. Użytkownik potwierdza -> usunięcie wykonane i zweryfikowane
    deleted, meta_ok = execute_tool_call(
        "remove_from_meal_plan",
        {"day": "poniedziałek"},
        confirm_fn=lambda _name, _args: True,
    )
    assert deleted["ok"] is True
    assert deleted["status"] == "deleted"
    assert deleted["removed_entry"]["recipe_id"] == "recipe_1"
    assert meta_ok["confirmation"] == "granted"
    assert list_meal_plan()["count"] == 0

    # 4. Usunięcie nieistniejącego wpisu -> not_found
    missing = remove_from_meal_plan("środa")
    assert missing["ok"] is False
    assert missing["status"] == "not_found"


# ---------------------------------------------------------------------------
# 3. Validation tests (Pydantic schemas & permission boundary)
# ---------------------------------------------------------------------------


def test_validate_tool_call_valid() -> None:
    valid, err, args = validate_tool_call(
        "search_recipes",
        '{"ingredients": ["kurczak"], "max_time_mins": 30}',
    )
    assert valid is True
    assert err is None
    assert args == {"ingredients": ["kurczak"], "max_time_mins": 30}

    valid, err, args = validate_tool_call(
        "add_to_meal_plan",
        {"day": "sroda", "recipe_id": "recipe_2"},
    )
    assert valid is True
    assert err is None
    assert args == {"day": "środa", "recipe_id": "recipe_2"}


def test_validate_tool_call_invalid() -> None:
    # Brak wymaganego pola
    valid, err, _ = validate_tool_call("search_recipes", "{}")
    assert valid is False
    assert "ingredients" in (err or "")

    # Pusta lista składników
    valid, _, _ = validate_tool_call("search_recipes", '{"ingredients": []}')
    assert valid is False

    # Zły typ ingredients
    valid, _, _ = validate_tool_call("search_recipes", '{"ingredients": "kurczak"}')
    assert valid is False

    # Ujemny czas i bool zamiast int
    valid, _, _ = validate_tool_call(
        "search_recipes", '{"ingredients": ["ryż"], "max_time_mins": -5}'
    )
    assert valid is False
    valid, _, _ = validate_tool_call(
        "search_recipes", {"ingredients": ["ryż"], "max_time_mins": True}
    )
    assert valid is False

    # Nadmiarowy parametr
    valid, _, _ = validate_tool_call(
        "search_recipes", '{"ingredients": ["ryż"], "cuisine": "polish"}'
    )
    assert valid is False

    # Model NIE może podszyć się pod potwierdzenie przez dodatkowy parametr
    valid, _, _ = validate_tool_call(
        "remove_from_meal_plan",
        {"day": "poniedziałek", "confirmed": True},
    )
    assert valid is False

    # Niepoprawny dzień tygodnia
    valid, _, _ = validate_tool_call(
        "add_to_meal_plan", {"day": "jutro", "recipe_id": "recipe_1"}
    )
    assert valid is False

    # Nieznane narzędzie
    valid, _, _ = validate_tool_call("delete_all", "{}")
    assert valid is False


# ---------------------------------------------------------------------------
# 4. Deterministic multi-tool mock agent loop tests
# ---------------------------------------------------------------------------


def test_mock_agent_successful_run(tmp_path: Path) -> None:
    mock_responses = [
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "search_recipes",
                    "arguments": json.dumps(
                        {"ingredients": ["makaron", "pomidory"], "max_time_mins": 20}
                    ),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 120,
            "usage": {"cost": 0.001, "total_tokens": 50},
        },
        {
            "text": "Pobieram szczegóły wybranego przepisu.",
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
        {
            "text": (
                "Polecam Makaron z sosem pomidorowym (15 min). "
                "Instrukcja: ugotuj makaron..."
            ),
            "tool_calls": [],
            "finish_reason": "stop",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 90,
            "usage": {"cost": 0.001, "total_tokens": 100},
        },
    ]

    trace_file = tmp_path / "mock_success_trace.jsonl"
    query = "Mam makaron i pomidory, chcę obiad w 20 minut."

    result = run_agent(query, client=MockClient(mock_responses), trace_file=trace_file)

    assert result["status"] == "completed"
    assert result["steps_taken"] == 3
    assert "Makaron z sosem pomidorowym" in result["final_answer"]

    records = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(records) == 7
    assert records[0]["event"] == "run_start"
    assert records[0]["payload"]["user_query"] == query
    assert records[-1]["event"] == "run_end"
    assert records[-1]["payload"]["total_tokens"] == 220
    assert records[-1]["payload"]["total_latency_ms"] == 320


def test_mock_agent_multi_tool_replan_on_already_exists(
    tmp_path: Path, monkeypatch
) -> None:
    """Pokazuje wielonarzędziowy przebieg, gdzie already_exists zmienia decyzję."""
    plan_file = tmp_path / "meal_plan.json"
    monkeypatch.setattr(tools, "MEAL_PLAN_PATH", plan_file)
    add_to_meal_plan("poniedziałek", "recipe_1")

    mock_responses = [
        # Krok 1: Szuka szybkiego dania z makaronem i czosnkiem
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "search_recipes",
                    "arguments": json.dumps(
                        {"ingredients": ["makaron", "czosnek", "oliwa"]}
                    ),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 80,
            "usage": {"cost": 0.0, "total_tokens": 40},
        },
        # Krok 2: Próbuje dodać na poniedziałek -> aplikacja zwróci already_exists
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_2",
                    "name": "add_to_meal_plan",
                    "arguments": json.dumps(
                        {"day": "poniedziałek", "recipe_id": "recipe_4"}
                    ),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 70,
            "usage": {"cost": 0.0, "total_tokens": 50},
        },
        # Krok 3: Po obserwacji already_exists zmienia plan i dodaje na wtorek
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_3",
                    "name": "add_to_meal_plan",
                    "arguments": json.dumps(
                        {"day": "wtorek", "recipe_id": "recipe_4"}
                    ),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 75,
            "usage": {"cost": 0.0, "total_tokens": 55},
        },
        # Krok 4: Podsumowanie
        {
            "text": (
                "Poniedziałek był już zajęty (Makaron z sosem pomidorowym), "
                "więc zaplanowałem Makaron aglio e olio na wtorek."
            ),
            "tool_calls": [],
            "finish_reason": "stop",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 60,
            "usage": {"cost": 0.0, "total_tokens": 65},
        },
    ]

    trace_file = tmp_path / "replan_trace.jsonl"
    result = run_agent(
        "Dodaj szybki makaron z czosnkiem na poniedziałek lub wolny dzień.",
        client=MockClient(mock_responses),
        trace_file=trace_file,
    )

    assert result["status"] == "completed"
    assert result["steps_taken"] == 4
    plan = list_meal_plan()["entries"]
    assert len(plan) == 2
    assert {e["day"]: e["recipe_id"] for e in plan} == {
        "poniedziałek": "recipe_1",
        "wtorek": "recipe_4",
    }

    records = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").strip().splitlines()
    ]
    step1_tool = next(
        r for r in records if r["event"] == "step_1_tool_add_to_meal_plan_result"
    )
    assert step1_tool["payload"]["result"]["status"] == "already_exists"


def test_mock_agent_sensitive_tool_confirmation_flow(
    tmp_path: Path, monkeypatch
) -> None:
    """Pokazuje blokadę bez potwierdzenia oraz wykonanie po potwierdzeniu."""
    plan_file = tmp_path / "meal_plan.json"
    monkeypatch.setattr(tools, "MEAL_PLAN_PATH", plan_file)
    add_to_meal_plan("poniedziałek", "recipe_1")

    # Scenariusz A: brak potwierdzenia -> status confirmation_required, wpis zostaje
    denied_responses = [
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_del_1",
                    "name": "remove_from_meal_plan",
                    "arguments": json.dumps({"day": "poniedziałek"}),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 50,
            "usage": {"cost": 0.0, "total_tokens": 30},
        },
        {
            "text": (
                "Usunięcie obiadu z poniedziałku wymaga Twojego potwierdzenia — "
                "wpis nie został usunięty."
            ),
            "tool_calls": [],
            "finish_reason": "stop",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 45,
            "usage": {"cost": 0.0, "total_tokens": 40},
        },
    ]

    denied_trace = tmp_path / "sensitive_denied.jsonl"
    res_denied = run_agent(
        "Usuń obiad z poniedziałku.",
        client=MockClient(denied_responses),
        trace_file=denied_trace,
        confirm_fn=lambda _n, _a: False,
    )
    assert res_denied["status"] == "completed"
    assert list_meal_plan()["count"] == 1  # wpis nienaruszony

    # Scenariusz B: użytkownik potwierdza -> wpis usunięty
    confirmed_responses = [
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_del_2",
                    "name": "remove_from_meal_plan",
                    "arguments": json.dumps({"day": "poniedziałek"}),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 50,
            "usage": {"cost": 0.0, "total_tokens": 30},
        },
        {
            "text": "Usunąłem zaplanowany obiad z poniedziałku po Twoim potwierdzeniu.",
            "tool_calls": [],
            "finish_reason": "stop",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 45,
            "usage": {"cost": 0.0, "total_tokens": 40},
        },
    ]

    confirmed_trace = tmp_path / "sensitive_confirmed.jsonl"
    res_ok = run_agent(
        "Usuń obiad z poniedziałku.",
        client=MockClient(confirmed_responses),
        trace_file=confirmed_trace,
        confirm_fn=lambda _n, _a: True,
    )
    assert res_ok["status"] == "completed"
    assert list_meal_plan()["count"] == 0


def test_mock_agent_unsuccessful_run_no_matches(tmp_path: Path) -> None:
    mock_responses = [
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": "search_recipes",
                    "arguments": json.dumps(
                        {"ingredients": ["truskawki", "musztarda"], "max_time_mins": 15}
                    ),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 100,
            "usage": {"cost": 0.0005, "total_tokens": 40},
        },
        {
            "text": (
                "Niestety w naszej bazie przepisów nie ma dania łączącego truskawki "
                "i musztardę w 15 minut."
            ),
            "tool_calls": [],
            "finish_reason": "stop",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 95,
            "usage": {"cost": 0.0005, "total_tokens": 60},
        },
    ]

    trace_file = tmp_path / "mock_unsuccessful_trace.jsonl"
    result = run_agent(
        "Mam tylko truskawki i musztardę, zrób obiad w 15 minut.",
        client=MockClient(mock_responses),
        trace_file=trace_file,
    )

    assert result["status"] == "completed"
    assert result["steps_taken"] == 2
    assert "Niestety" in result["final_answer"]


def test_mock_agent_validation_error_recovery(tmp_path: Path) -> None:
    mock_responses = [
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_bad",
                    "name": "search_recipes",
                    "arguments": json.dumps(
                        {"ingredients": ["makaron"], "max_time_mins": -5}
                    ),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 50,
            "usage": {"cost": 0.0, "total_tokens": 30},
        },
        {
            "text": "",
            "tool_calls": [
                {
                    "id": "call_good",
                    "name": "search_recipes",
                    "arguments": json.dumps(
                        {"ingredients": ["makaron"], "max_time_mins": 15}
                    ),
                }
            ],
            "finish_reason": "tool_calls",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 60,
            "usage": {"cost": 0.0, "total_tokens": 45},
        },
        {
            "text": "Poprawiłem wyszukiwanie — polecam Makaron aglio e olio (12 min).",
            "tool_calls": [],
            "finish_reason": "stop",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 70,
            "usage": {"cost": 0.0, "total_tokens": 55},
        },
    ]

    trace_file = tmp_path / "mock_recovery_trace.jsonl"
    result = run_agent(
        "Mam makaron, coś w 15 minut.",
        client=MockClient(mock_responses),
        trace_file=trace_file,
    )

    assert result["status"] == "completed"
    assert result["steps_taken"] == 3
    records = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").strip().splitlines()
    ]
    tool_err = next(
        r for r in records if r["event"] == "step_0_tool_search_recipes_result"
    )
    assert tool_err["payload"]["result"]["status"] == "validation_error"


def test_mock_agent_broken_reply_stops_with_error(tmp_path: Path) -> None:
    mock_responses = [
        {
            "text": "",
            "tool_calls": [],
            "finish_reason": "stop",
            "model": "mock-model",
            "provider": "mock-provider",
            "latency_ms": 40,
            "usage": {"cost": 0.0, "total_tokens": 10},
        }
    ]

    trace_file = tmp_path / "mock_broken_trace.jsonl"
    result = run_agent(
        "Co na obiad?", client=MockClient(mock_responses), trace_file=trace_file
    )

    assert result["status"] == "error"
    assert result["steps_taken"] == 1
    assert result["final_answer"] == ""


def test_mock_agent_step_limit_guard(tmp_path: Path) -> None:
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

    trace_file = tmp_path / "mock_limit_trace.jsonl"
    result = run_agent(
        "Szukaj bez końca.",
        client=MockClient(endless_responses),
        trace_file=trace_file,
        max_steps=5,
    )

    assert result["status"] == "step_limit_reached"
    assert result["steps_taken"] == 5
