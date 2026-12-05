import asyncio
import json
from pathlib import Path

from agent_project import tools
from agent_project.mcp_server import MCP_EXPOSED_TOOLS, create_mcp_server


def _decode_tool_result(result) -> dict:
    assert result.is_error is False
    assert len(result.content) >= 1
    return json.loads(result.content[0].text)


def test_mcp_server_exposes_shared_tools_without_sensitive_delete() -> None:
    server = create_mcp_server()
    exposed = asyncio.run(server.list_tools())
    names = {tool.name for tool in exposed}

    assert set(MCP_EXPOSED_TOOLS).issubset(names)
    assert len(names) >= 2
    # Akcja wrażliwa nie jest wystawiona bez bramki potwierdzenia użytkownika
    assert "remove_from_meal_plan" not in names


def test_mcp_server_read_only_search_and_get_recipe() -> None:
    server = create_mcp_server()

    search_res = asyncio.run(
        server.call_tool(
            "search_recipes",
            {"ingredients": ["makaron", "czosnek", "oliwa"], "max_time_mins": 15},
        )
    )
    payload = _decode_tool_result(search_res)
    assert payload["ok"] is True
    assert payload["recipes"][0]["id"] == "recipe_4"

    recipe_res = asyncio.run(
        server.call_tool("get_recipe", {"recipe_id": "recipe_4"})
    )
    recipe_payload = _decode_tool_result(recipe_res)
    assert recipe_payload["ok"] is True
    assert recipe_payload["recipe"]["title"] == "Makaron aglio e olio"


def test_mcp_server_reversible_write_reuses_same_state_and_guards(
    tmp_path: Path, monkeypatch
) -> None:
    plan_file = tmp_path / "meal_plan.json"
    monkeypatch.setattr(tools, "MEAL_PLAN_PATH", plan_file)

    server = create_mcp_server()

    # Pierwsze dodanie przez MCP -> added
    first = _decode_tool_result(
        asyncio.run(
            server.call_tool(
                "add_to_meal_plan",
                {"day": "wtorek", "recipe_id": "recipe_4"},
            )
        )
    )
    assert first["ok"] is True
    assert first["status"] == "added"

    # Powtórne dodanie na ten sam dzień -> already_exists (ta sama funkcja)
    duplicate = _decode_tool_result(
        asyncio.run(
            server.call_tool(
                "add_to_meal_plan",
                {"day": "wtorek", "recipe_id": "recipe_1"},
            )
        )
    )
    assert duplicate["ok"] is False
    assert duplicate["status"] == "already_exists"

    # Sprawdzenie przez list_meal_plan w MCP
    listed = _decode_tool_result(asyncio.run(server.call_tool("list_meal_plan", {})))
    assert listed["ok"] is True
    assert listed["count"] == 1
    assert listed["entries"][0]["day"] == "wtorek"
