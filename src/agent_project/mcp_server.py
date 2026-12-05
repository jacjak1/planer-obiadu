"""Local MCP server exposing Dinner Planner domain tools without duplication.

Reuses the exact same Python functions from ``agent_project.tools`` that the
agent loop invokes. Sensitive actions (``remove_from_meal_plan``) remain gated
behind explicit user confirmation in the host application.
"""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from agent_project.tools import TOOL_REGISTRY

MCP_EXPOSED_TOOLS: tuple[str, ...] = (
    "search_recipes",
    "get_recipe",
    "list_meal_plan",
    "add_to_meal_plan",
)


def create_mcp_server() -> MCPServer:
    """Tworzy lokalny serwer MCP współdzielący funkcje z agent_project.tools."""
    server = MCPServer(
        name="planer-obiadu",
        instructions=(
            "Lokalny serwer MCP Planera Obiadu: wyszukiwanie przepisów, "
            "pobieranie instrukcji oraz bezpieczne dopisywanie do planu obiadów."
        ),
    )

    for tool_name in MCP_EXPOSED_TOOLS:
        spec = TOOL_REGISTRY[tool_name]
        is_read_only = spec.permission == "read_only"
        server.add_tool(
            spec.fn,
            name=spec.name,
            description=spec.description,
            annotations=ToolAnnotations(
                readOnlyHint=is_read_only,
                destructiveHint=False,
                idempotentHint=is_read_only,
                openWorldHint=False,
            ),
        )

    return server


mcp_server = create_mcp_server()


if __name__ == "__main__":
    mcp_server.run(transport="stdio")
