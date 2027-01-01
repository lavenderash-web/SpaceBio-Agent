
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
            "cohort_summary": {
                "total_isolates": 63,
                "spore_forming": 55,
                "non_spore_forming": 8,
            },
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
        self.assertEqual(
            result["existing_evidence"]["cohort_summary"],
            self.context["cohort_summary"],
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
        self.assertEqual(
            result["existing_evidence"]["cohort_summary"],
            self.context["cohort_summary"],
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


    def test_accept_diagnostic_validation_failure(self):
        execution = {
            "ok": False,
            "status": "tool_error",
            "returncode": 1,
            "stdout": json.dumps({
                "tool": "inspect_matrix",
                "status": "validation_failed",
                "matrices": {
                    "COG": {
                        "numeric_validation": {
                            "valid": False,
                            "invalid_value_count": 2,
                        }
                    }
                },
            }),
        }

        result = synthesize_evidence(
            self.context,
            {"spacebio_inspect_matrix": execution},
        )

        self.assertEqual(result["status"], "evidence_ready")
        diagnostic = result["tool_evidence"]["spacebio_inspect_matrix"]
        self.assertEqual(diagnostic["status"], "validation_failed")
        self.assertEqual(
            diagnostic["matrices"]["COG"]["numeric_validation"]
            ["invalid_value_count"],
            2,
        )

    def test_reject_inconsistent_validation_failure_execution_status(self):
        execution = {
            "ok": True,
            "status": "ok",
            "returncode": 0,
            "stdout": json.dumps({
                "tool": "inspect_matrix",
                "status": "validation_failed",
                "matrices": {},
            }),
        }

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

    def test_accept_feature_qc_diagnostic_failure(self):
        execution = {
            "ok": False,
            "status": "tool_error",
            "returncode": 1,
            "stdout": json.dumps({
                "tool": "inspect_feature_qc",
                "status": "validation_failed",
                "matrices": {"Stress": {"error": "Invalid values"}},
            }),
        }

        result = synthesize_evidence(
            self.context,
            {"spacebio_inspect_feature_qc": execution},
        )

        diagnostic = result["tool_evidence"]["spacebio_inspect_feature_qc"]
        self.assertEqual(diagnostic["status"], "validation_failed")

    def test_accept_panaroo_validation_failure(self):
        execution = {
            "ok": False,
            "status": "tool_error",
            "returncode": 1,
            "stdout": json.dumps({
                "tool": "validate_panaroo_reduction",
                "status": "ok",
                "validation_status": "invalid",
                "original_feature_count": 59762,
                "reduced_pattern_count": 17807,
                "isolate_count": 63,
                "isolate_order_matches": True,
                "mapping_unique": True,
                "mapping_complete": True,
                "pattern_mismatch_count": 3,
                "pattern_comparison": {
                    "status": "compared",
                    "reason": None,
                },
                "mismatch_count": 3,
                "mismatches": [{"feature": "gene_A"}],
            }),
        }

        result = synthesize_evidence(
            self.context,
            {"spacebio_validate_panaroo_reduction": execution},
        )

        diagnostic = result["tool_evidence"]["spacebio_validate_panaroo_reduction"]
        self.assertEqual(diagnostic["validation_status"], "invalid")
        self.assertEqual(diagnostic["mismatch_count"], 3)

    def test_reject_panaroo_inconsistent_validation_status(self):
        execution = {
            "ok": True,
            "status": "ok",
            "returncode": 0,
            "stdout": json.dumps({
                "tool": "validate_panaroo_reduction",
                "status": "ok",
                "validation_status": "invalid",
                "original_feature_count": 10,
                "reduced_pattern_count": 5,
                "isolate_count": 63,
                "mismatch_count": 1,
                "mismatches": [],
            }),
        }

        with self.assertRaises(EvidenceSynthesisError):
            synthesize_evidence(
                self.context,
                {"spacebio_validate_panaroo_reduction": execution},
            )


    def test_reject_tool_error_json(self):
        execution = {
            "ok": False,
            "status": "tool_error",
            "returncode": 1,
            "stdout": json.dumps({
                "tool": "inspect_matrix",
                "status": "error",
                "error": "Unexpected processing failure",
            }),
        }

        with self.assertRaises(EvidenceSynthesisError):
            synthesize_evidence(
                self.context,
                {"spacebio_inspect_matrix": execution},
            )

    def test_reject_diagnostic_with_wrong_exit_code(self):
        execution = {
            "ok": False,
            "status": "tool_error",
            "returncode": 2,
            "stdout": json.dumps({
                "tool": "inspect_matrix",
                "status": "validation_failed",
                "matrices": {},
            }),
        }

        with self.assertRaises(EvidenceSynthesisError):
            synthesize_evidence(
                self.context,
                {"spacebio_inspect_matrix": execution},
            )

    def test_reject_missing_constraints(self):
        context = dict(self.context)
        context["scientific_constraints"] = []

        with self.assertRaises(EvidenceSynthesisError):
            synthesize_evidence(context, {})


if __name__ == "__main__":
    unittest.main()
