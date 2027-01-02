import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agent_tools.mcp_server import server


ANALYSIS_TOOLS = {
    "spacebio_inspect_feature_qc",
    "spacebio_inspect_matrix",
    "spacebio_summarize_pca_loadings",
    "spacebio_validate_panaroo_reduction",
}
MCP_TOOLS = ANALYSIS_TOOLS | {"spacebio_investigate"}


class TestMCPServer(unittest.IsolatedAsyncioTestCase):
    async def test_registers_all_five_mcp_endpoints(self):
        tools = await server.list_tools()
        self.assertEqual({tool.name for tool in tools}, MCP_TOOLS)

        investigator = next(
            tool for tool in tools if tool.name == "spacebio_investigate"
        )
        self.assertEqual(
            investigator.input_schema["properties"]["question"]["type"],
            "string",
        )
        self.assertEqual(investigator.input_schema["required"], ["question"])

    async def test_configured_tools_match_mcp_registration(self):
        config_path = Path(__file__).resolve().parents[1] / ".mcp.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        configured_tools = config["mcpServers"]["spacebioAgent"]["tools"]

        self.assertEqual(set(configured_tools), MCP_TOOLS)

    @patch("src.agent_tools.mcp_server.run_registered_tool")
    async def test_direct_analysis_endpoints_dispatch_to_registered_runner(
        self, mock_runner
    ):
        mock_runner.return_value = {"ok": True}

        for tool_name in ANALYSIS_TOOLS:
            await server.call_tool(tool_name, {})

        self.assertEqual(
            {call.args[0] for call in mock_runner.call_args_list},
            ANALYSIS_TOOLS,
        )
        self.assertEqual(mock_runner.call_count, len(ANALYSIS_TOOLS))

    @patch("src.agent_tools.mcp_server.investigate")
    async def test_investigator_endpoint_dispatches_question(self, mock_investigate):
        question = "Inspect matrix validation"
        mock_investigate.return_value = {"status": "answer_generated"}

        await server.call_tool(
            "spacebio_investigate",
            {"question": question},
        )

        mock_investigate.assert_called_once_with(question)


if __name__ == "__main__":
    unittest.main()
