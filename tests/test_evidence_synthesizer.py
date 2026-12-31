
import json
import unittest

from src.agent.evidence_synthesizer import (
    EvidenceSynthesisError,
    synthesize_evidence,
)


class TestEvidenceSynthesizer(unittest.TestCase):

    def setUp(self):
        self.context = {
            "project": {"title": "Test project"},
            "data_audit": {"audit": "preserved"},
            "feature_profile": {"profile": "preserved"},
            "pca_evidence": {"large_report": ["redundant"]},
            "dataset_inventory": [{"dataset": "preserved"}],
            "genus_variance_decomposition": [{"variance": "preserved"}],
            "pca_group_descriptives": [{"descriptive": "preserved"}],
            "pca_group_exploratory_tests": [{"test": "preserved"}],
            "redundancy_summary": [{"redundancy": "preserved"}],
            "panaroo_pattern_mapping": "mapping.csv",
            "scientific_constraints": [
                "Do not claim causality."
            ],
        }

        self.execution = {
            "ok": True,
            "status": "ok",
            "returncode": 0,
            "stdout": json.dumps({
                "tool": "inspect_matrix",
                "status": "ok",
                "matrices": {},
            }),
        }
        self.pca_result = {
            "tool": "summarize_pca_loadings",
            "status": "ok",
            "blocks": {
                "COG": {
                    "validation_status": "valid",
                    "feature_count": 23,
                    "explained_variance": {
                        "PC1": {"explained_variance_ratio": 0.4},
                        "PC2": {"explained_variance_ratio": 0.2},
                    },
                    "PC1": {
                        "top_positive": [{"feature": "COG_A", "loading": 0.3}],
                        "top_negative": [{"feature": "COG_B", "loading": -0.2}],
                    },
                },
            },
        }
        self.pca_execution = {
            "ok": True,
            "status": "ok",
            "returncode": 0,
            "stdout": json.dumps(self.pca_result),
        }

    def test_synthesize_valid_evidence(self):
        result = synthesize_evidence(
            self.context,
            {"spacebio_inspect_matrix": self.execution},
        )

        self.assertEqual(result["status"], "evidence_ready")
        self.assertIn(
            "spacebio_inspect_matrix",
            result["tool_evidence"],
        )
        self.assertEqual(
            result["interpretation_status"],
            "not_performed",
        )
        self.assertEqual(
            result["existing_evidence"]["pca_evidence"],
            self.context["pca_evidence"],
        )

    def test_pca_investigation_omits_context_and_preserves_validated_tool_output(self):
        result = synthesize_evidence(
            self.context,
            {"spacebio_summarize_pca_loadings": self.pca_execution},
        )

        self.assertEqual(result["status"], "evidence_ready")
        self.assertNotIn("pca_evidence", result["existing_evidence"])
        self.assertEqual(
            result["tool_evidence"]["spacebio_summarize_pca_loadings"],
            self.pca_result,
        )
        self.assertEqual(
            result["scientific_constraints"],
            self.context["scientific_constraints"],
        )

    def test_multi_tool_investigation_retains_existing_pca_context(self):
        result = synthesize_evidence(
            self.context,
            {
                "spacebio_summarize_pca_loadings": self.pca_execution,
                "spacebio_inspect_matrix": self.execution,
            },
        )

        self.assertEqual(
            result["existing_evidence"]["pca_evidence"],
            self.context["pca_evidence"],
        )
        self.assertEqual(
            result["existing_evidence"]["data_audit"],
            self.context["data_audit"],
        )

    def test_reject_failed_execution(self):
        execution = dict(self.execution)
        execution["ok"] = False

        with self.assertRaisesRegex(
            EvidenceSynthesisError,
            "Tool execution failed: spacebio_inspect_matrix",
        ):
            synthesize_evidence(
                self.context,
                {"spacebio_inspect_matrix": execution},
            )

    def test_reject_invalid_json(self):
        execution = dict(self.execution)
        execution["stdout"] = "not json"

        with self.assertRaises(EvidenceSynthesisError):
            synthesize_evidence(
                self.context,
                {"spacebio_inspect_matrix": execution},
            )

    def test_reject_tool_identity_mismatch(self):
        execution = dict(self.execution)
        execution["stdout"] = json.dumps({
            "tool": "different_tool",
            "status": "ok",
        })

        with self.assertRaises(EvidenceSynthesisError):
            synthesize_evidence(
                self.context,
                {"spacebio_inspect_matrix": execution},
            )

    def test_reject_tool_validation_failure(self):
        execution = dict(self.execution)
        execution["stdout"] = json.dumps({
            "tool": "inspect_matrix",
            "status": "validation_failed",
        })

        with self.assertRaises(EvidenceSynthesisError):
            synthesize_evidence(
                self.context,
                {"spacebio_inspect_matrix": execution},
            )

    def test_reject_unknown_tool(self):
        with self.assertRaises(EvidenceSynthesisError):
            synthesize_evidence(
                self.context,
                {"unknown_tool": self.execution},
            )

    def test_reject_missing_constraints(self):
        context = dict(self.context)
        context["scientific_constraints"] = []

        with self.assertRaises(EvidenceSynthesisError):
            synthesize_evidence(context, {})


if __name__ == "__main__":
    unittest.main()
