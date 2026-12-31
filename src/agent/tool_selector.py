
import json
from pathlib import Path

from src.agent.question_router import QuestionRoute


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "src" / "agent_tools" / "registry.json"


class ToolSelectionError(RuntimeError):
    pass


def load_registry(registry_path=None):
    path = Path(registry_path) if registry_path else DEFAULT_REGISTRY

    if not path.is_file():
        raise ToolSelectionError("Tool registry does not exist.")

    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ToolSelectionError("Unable to read tool registry.") from exc

    if not isinstance(registry, dict):
        raise ToolSelectionError("Malformed tool registry.")

    if registry.get("schema_version") != 1:
        raise ToolSelectionError("Unsupported registry schema version.")

    tools = registry.get("tools")

    if not isinstance(tools, dict):
        raise ToolSelectionError("Registry tools section is invalid.")

    for name, entry in tools.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ToolSelectionError("Malformed tool registry entry.")

        if not isinstance(entry.get("enabled"), bool):
            raise ToolSelectionError(
                "Invalid enabled status for registered tool: " + name
            )

    return tools


def select_tools(route: QuestionRoute, registry_path=None):
    if not isinstance(route, QuestionRoute):
        raise ToolSelectionError("Invalid question route.")

    if not route.supported:
        raise ToolSelectionError("Question is not supported.")

    if not route.tools:
        raise ToolSelectionError("No tools were selected for this question.")

    if len(route.tools) != len(set(route.tools)):
        raise ToolSelectionError("Duplicate tool names in question route.")

    registry = load_registry(registry_path)

    for tool_name in route.tools:
        if tool_name not in registry:
            raise ToolSelectionError(
                "Tool is not registered: " + tool_name
            )

        if not registry[tool_name]["enabled"]:
            raise ToolSelectionError(
                "Tool is disabled: " + tool_name
            )

    return route.tools
