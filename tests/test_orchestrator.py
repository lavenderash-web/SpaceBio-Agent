
import unittest
from unittest.mock import patch

from src.agent.orchestrator import (
    investigate,
    OrchestrationError,
)
from src.agent.feature_qc_report import FeatureQCReportError


class TestOrchestrator(unittest.TestCase):

    @patch("src.agent.orchestrator.generate_dataset_quality_report")
    @patch("src.agent.orchestrator.run_registered_tool")
    @patch("src.agent.orchestrator.synthesize_evidence")
    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_successful_dataset_quality_report_generation(
        self,
        mock_context,
        mock_selector,
        mock_synthesizer,
        mock_runner,
        mock_generator,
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
            "status": "evidence_ready",
            "tool_evidence": {
                "spacebio_inspect_matrix": {
                    "tool": "inspect_matrix",
                    "status": "ok",
                    "matrices": {},
                }
            },
        }
        mock_generator.return_value = {
            "status": "passed",
            "overall_status": "passed",
            "matrices": {},
        }

        result = investigate("Check matrix validation")

        self.assertEqual(result["status"], "answer_generated")
        self.assertEqual(
            result["answer_type"],
            "deterministic_dataset_quality_report",
        )
        self.assertEqual(result["report"]["status"], "passed")
        self.assertEqual(
            result["selected_tools"],
            ["spacebio_inspect_matrix"],
        )
        mock_generator.assert_called_once()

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

    @patch("src.agent.orchestrator.validate_scientific_claims")
    @patch("src.agent.orchestrator.generate_pca_answer")
    @patch("src.agent.orchestrator.run_registered_tool")
    @patch("src.agent.orchestrator.synthesize_evidence")
    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_successful_pca_answer_generation(
        self,
        mock_context,
        mock_selector,
        mock_synthesizer,
        mock_runner,
        mock_generator,
        mock_guardrails,
    ):
        mock_context.return_value = {"project": {}}
        mock_selector.return_value = (
            "spacebio_summarize_pca_loadings",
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
        mock_generator.return_value = {
            "status": "answer_generated",
            "answer_type": "deterministic_pca_evidence_report",
            "interpretation_status": "evidence_summary_only",
            "answer": "Validated PCA evidence summary.",
            "validated_blocks": [
                "COG", "KEGG", "Modules", "Stress", "Panaroo"
            ],
        }
        mock_guardrails.return_value = {
            "valid": True,
            "violations": [],
        }

        result = investigate(
            "Interpret PCA loadings for the feature blocks"
        )

        self.assertEqual(result["status"], "answer_generated")
        self.assertEqual(
            result["answer"],
            "Validated PCA evidence summary.",
        )
        self.assertEqual(result["guardrails"], "passed")
        self.assertEqual(
            len(result["validated_blocks"]),
            5,
        )
        mock_generator.assert_called_once()
        mock_guardrails.assert_called_once_with(
            "Validated PCA evidence summary."
        )

    @patch("src.agent.orchestrator.validate_scientific_claims")
    @patch("src.agent.orchestrator.generate_pca_answer")
    @patch("src.agent.orchestrator.run_registered_tool")
    @patch("src.agent.orchestrator.synthesize_evidence")
    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_guardrail_violation_blocks_pca_answer(
        self,
        mock_context,
        mock_selector,
        mock_synthesizer,
        mock_runner,
        mock_generator,
        mock_guardrails,
    ):
        mock_context.return_value = {"project": {}}
        mock_selector.return_value = (
            "spacebio_summarize_pca_loadings",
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
        mock_generator.return_value = {
            "status": "answer_generated",
            "answer_type": "deterministic_pca_evidence_report",
            "interpretation_status": "evidence_summary_only",
            "answer": "Spore formation causes heat resistance.",
            "validated_blocks": [
                "COG", "KEGG", "Modules", "Stress", "Panaroo"
            ],
        }
        mock_guardrails.return_value = {
            "valid": False,
            "violations": [
                {
                    "rule": "causal_claim",
                    "matched_text": "causes",
                }
            ],
        }

        with self.assertRaises(OrchestrationError):
            investigate(
                "Interpret PCA loadings for the feature blocks"
            )

        mock_guardrails.assert_called_once()
        mock_generator.assert_called_once()

    @patch("src.agent.orchestrator.generate_dataset_quality_report")
    @patch("src.agent.orchestrator.run_registered_tool")
    @patch("src.agent.orchestrator.synthesize_evidence")
    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_diagnostic_matrix_failure_generates_failed_report(
        self,
        mock_context,
        mock_selector,
        mock_synthesizer,
        mock_runner,
        mock_generator,
    ):
        mock_context.return_value = {"project": {}}
        mock_selector.return_value = (
            "spacebio_inspect_matrix",
        )
        mock_runner.return_value = {
            "ok": False,
            "status": "tool_error",
            "returncode": 1,
            "stdout": '{"tool": "inspect_matrix", "status": "validation_failed", "matrices": {}}',
        }
        mock_synthesizer.return_value = {
            "status": "evidence_ready",
            "tool_evidence": {
                "spacebio_inspect_matrix": {
                    "tool": "inspect_matrix",
                    "status": "validation_failed",
                    "matrices": {},
                }
            },
        }
        mock_generator.return_value = {
            "status": "incomplete",
            "overall_status": "incomplete",
            "matrices": {},
        }

        result = investigate("Check matrix validation")

        self.assertEqual(result["status"], "answer_generated")
        self.assertEqual(result["report"]["status"], "incomplete")
        mock_generator.assert_called_once()

    @patch("src.agent.orchestrator.generate_feature_qc_report")
    @patch("src.agent.orchestrator.run_registered_tool")
    @patch("src.agent.orchestrator.synthesize_evidence")
    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_successful_feature_qc_report_generation(
        self,
        mock_context,
        mock_selector,
        mock_synthesizer,
        mock_runner,
        mock_generator,
    ):
        mock_context.return_value = {"project": {}}
        mock_selector.return_value = ("spacebio_inspect_feature_qc",)
        mock_runner.return_value = {
            "ok": True,
            "status": "ok",
            "returncode": 0,
            "stdout": "{}",
        }
        evidence = {
            "status": "evidence_ready",
            "tool_evidence": {
                "spacebio_inspect_feature_qc": {
                    "tool": "inspect_feature_qc",
                    "status": "ok",
                    "matrices": {},
                }
            },
        }
        mock_synthesizer.return_value = evidence
        report = {"status": "passed", "matrices": {}}
        mock_generator.return_value = report

        result = investigate("Identify rare features")

        self.assertEqual(result["status"], "answer_generated")
        self.assertEqual(result["category"], "feature_quality")
        self.assertEqual(
            result["selected_tools"],
            ["spacebio_inspect_feature_qc"],
        )
        self.assertEqual(result["answer_type"], "deterministic_feature_qc_report")
        self.assertEqual(
            result["interpretation_status"],
            "evidence_summary_only",
        )
        self.assertIs(result["report"], report)
        self.assertEqual(result["guardrails"], "passed")
        mock_generator.assert_called_once_with(evidence)

    @patch("src.agent.orchestrator.generate_feature_qc_report")
    @patch("src.agent.orchestrator.run_registered_tool")
    @patch("src.agent.orchestrator.synthesize_evidence")
    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_diagnostic_feature_qc_failure_generates_report(
        self,
        mock_context,
        mock_selector,
        mock_synthesizer,
        mock_runner,
        mock_generator,
    ):
        mock_context.return_value = {"project": {}}
        mock_selector.return_value = ("spacebio_inspect_feature_qc",)
        mock_runner.return_value = {
            "ok": False,
            "status": "tool_error",
            "returncode": 1,
            "stdout": (
                '{"tool":"inspect_feature_qc",'
                '"status":"validation_failed","matrices":{}}'
            ),
        }
        evidence = {
            "status": "evidence_ready",
            "tool_evidence": {
                "spacebio_inspect_feature_qc": {
                    "tool": "inspect_feature_qc",
                    "status": "validation_failed",
                    "matrices": {},
                }
            },
        }
        mock_synthesizer.return_value = evidence
        report = {"status": "validation_failed", "matrices": {}}
        mock_generator.return_value = report

        result = investigate("Identify rare features")

        self.assertEqual(result["status"], "answer_generated")
        self.assertEqual(result["report"]["status"], "validation_failed")
        mock_generator.assert_called_once_with(evidence)

    @patch("src.agent.orchestrator.generate_feature_qc_report")
    @patch("src.agent.orchestrator.run_registered_tool")
    @patch("src.agent.orchestrator.synthesize_evidence")
    @patch("src.agent.orchestrator.select_tools")
    @patch("src.agent.orchestrator.load_research_context")
    def test_feature_qc_report_error_becomes_orchestration_error(
        self,
        mock_context,
        mock_selector,
        mock_synthesizer,
        mock_runner,
        mock_generator,
    ):
        mock_context.return_value = {"project": {}}
        mock_selector.return_value = ("spacebio_inspect_feature_qc",)
        mock_runner.return_value = {
            "ok": True,
            "status": "ok",
            "returncode": 0,
            "stdout": "{}",
        }
        mock_synthesizer.return_value = {"status": "evidence_ready"}
        mock_generator.side_effect = FeatureQCReportError("Malformed report")

        with self.assertRaisesRegex(
            OrchestrationError,
            "Feature quality report generation failed.",
        ):
            investigate("Identify rare features")


if __name__ == "__main__":
    unittest.main()
