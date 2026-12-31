
import unittest
from unittest.mock import patch

from src.agent.orchestrator import (
    investigate,
    OrchestrationError,
)


class TestOrchestrator(unittest.TestCase):

    @patch("src.agent.orchestrator.run_registered_tool")
    @patch("src.agent.orchestrator.synthesize_evidence")
    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_successful_investigation(
        self,
        mock_context,
        mock_selector,
        mock_synthesizer,
        mock_runner,
    ):
        mock_context.return_value = {"project": {}}

        mock_selector.return_value = (
            "spacebio_inspect_matrix",
        )

        mock_runner.return_value = {
            "ok": True,
            "status": "ok",
            "returncode": 0,
            "stdout": "{}",
        }

        mock_synthesizer.return_value = {
            "status": "evidence_ready"
        }

        result = investigate("Check matrix validation")

        self.assertEqual(result["status"], "evidence_ready")
        self.assertEqual(
            result["selected_tools"],
            ["spacebio_inspect_matrix"],
        )
        mock_runner.assert_called_once_with(
            "spacebio_inspect_matrix"
        )

    @patch("src.agent.orchestrator.run_registered_tool")
    def test_unsupported_question_does_not_execute_tools(
        self,
        mock_runner,
    ):
        result = investigate(
            "Can we prove spore formation causes heat resistance?"
        )

        self.assertEqual(result["status"], "unsupported")
        mock_runner.assert_not_called()

    @patch("src.agent.orchestrator.load_research_context")
    def test_context_failure(self, mock_context):
        mock_context.side_effect = RuntimeError("Context failure")

        with self.assertRaises(OrchestrationError):
            investigate("Check matrix validation")

    @patch("src.agent.orchestrator.run_registered_tool")
    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_tool_failure(
        self,
        mock_context,
        mock_selector,
        mock_runner,
    ):
        mock_context.return_value = {"project": {}}
        mock_selector.return_value = (
            "spacebio_inspect_matrix",
        )
        mock_runner.return_value = {
            "ok": False,
            "status": "error",
        }

        with self.assertRaises(OrchestrationError):
            investigate("Check matrix validation")

    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_selection_failure(
        self,
        mock_context,
        mock_selector,
    ):
        mock_context.return_value = {"project": {}}
        mock_selector.side_effect = RuntimeError("Selection failure")

        with self.assertRaises(OrchestrationError):
            investigate("Check matrix validation")


if __name__ == "__main__":
    unittest.main()
