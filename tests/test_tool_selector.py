
import json
import tempfile
import unittest
from pathlib import Path

from src.agent.question_router import route_question
from src.agent.tool_selector import (
    ToolSelectionError,
    select_tools,
)


class TestToolSelector(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.registry_path = Path(self.temp_dir.name) / "registry.json"

        self.registry = {
            "schema_version": 1,
            "tools": {
                "spacebio_inspect_matrix": {
                    "enabled": True
                },
                "spacebio_summarize_pca_loadings": {
                    "enabled": True
                },
            },
        }

        self.write_registry()

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_registry(self):
        self.registry_path.write_text(
            json.dumps(self.registry),
            encoding="utf-8",
        )

    def test_select_registered_tool(self):
        route = route_question("Check matrix validation")
        result = select_tools(route, self.registry_path)

        self.assertEqual(
            result,
            ("spacebio_inspect_matrix",),
        )

    def test_select_pca_tool(self):
        route = route_question("Summarize PCA loadings")
        result = select_tools(route, self.registry_path)

        self.assertEqual(
            result,
            ("spacebio_summarize_pca_loadings",),
        )

    def test_reject_unsupported_question(self):
        route = route_question(
            "Can we prove that spore formation causes heat resistance?"
        )

        with self.assertRaises(ToolSelectionError):
            select_tools(route, self.registry_path)

    def test_reject_unregistered_tool(self):
        route = route_question("Validate Panaroo reduction")

        with self.assertRaises(ToolSelectionError):
            select_tools(route, self.registry_path)

    def test_reject_disabled_tool(self):
        self.registry["tools"]["spacebio_inspect_matrix"]["enabled"] = False
        self.write_registry()

        route = route_question("Check matrix validation")

        with self.assertRaises(ToolSelectionError):
            select_tools(route, self.registry_path)

    def test_reject_invalid_registry_schema(self):
        self.registry["schema_version"] = 99
        self.write_registry()

        route = route_question("Check matrix validation")

        with self.assertRaises(ToolSelectionError):
            select_tools(route, self.registry_path)

    def test_reject_duplicate_tool_names(self):
        route = route_question("Check matrix validation")
        route = type(route)(
            category=route.category,
            supported=True,
            tools=(route.tools[0], route.tools[0]),
            reason=route.reason,
        )

        with self.assertRaises(ToolSelectionError):
            select_tools(route, self.registry_path)


if __name__ == "__main__":
    unittest.main()
