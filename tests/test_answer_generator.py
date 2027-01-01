
import unittest

from src.agent.answer_generator import (
    generate_pca_answer,
    AnswerGenerationError,
    EXPECTED_BLOCKS,
)


def make_pca_result():
    blocks = {}

    for name in EXPECTED_BLOCKS:
        blocks[name] = {
            "path": f"outputs/pca/{name}_Loadings.csv",
            "error": None,
            "validation_status": "valid",
            "feature_count": 10,
            "explained_variance": {
                "PC1": {
                    "explained_variance": 4.0,
                    "explained_variance_ratio": 0.4,
                    "cumulative_variance": 0.4,
                },
                "PC2": {
                    "explained_variance": 2.0,
                    "explained_variance_ratio": 0.2,
                    "cumulative_variance": 0.6,
                },
            },
            "explained_variance_validation": {
                "valid": True,
                "non_numeric_count": 0,
                "missing_count": 0,
                "positive_infinity_count": 0,
                "negative_infinity_count": 0,
                "by_column": {},
            },
            "PC1": {
                "invalid_loading_count": 0,
                "non_numeric_loading_count": 0,
                "missing_loading_count": 0,
                "positive_infinity_loading_count": 0,
                "negative_infinity_loading_count": 0,
                "top_positive": [],
                "top_negative": [],
                "top_absolute": [
                    {"feature": f"{name}_feature_{i}", "loading": 0.9 - i * 0.1}
                    for i in range(10)
                ],
            },
            "PC2": {
                "invalid_loading_count": 0,
                "non_numeric_loading_count": 0,
                "missing_loading_count": 0,
                "positive_infinity_loading_count": 0,
                "negative_infinity_loading_count": 0,
                "top_positive": [],
                "top_negative": [],
                "top_absolute": [
                    {"feature": f"{name}_pc2_feature_{i}", "loading": 0.8 - i * 0.1}
                    for i in range(10)
                ],
            },
        }

    return {
        "tool": "summarize_pca_loadings",
        "status": "ok",
        "blocks": blocks,
    }


def make_evidence_package():
    return {
        "status": "evidence_ready",
        "existing_evidence": {
            "cohort_summary": {
                "total_isolates": 63,
                "spore_forming": 55,
                "non_spore_forming": 8,
            }
        },
        "tool_evidence": {
            "spacebio_summarize_pca_loadings": make_pca_result()
        },
    }


class TestAnswerGenerator(unittest.TestCase):

    def test_generates_pca_report(self):
        result = generate_pca_answer(make_evidence_package())

        self.assertEqual(result["status"], "answer_generated")
        self.assertEqual(
            result["answer_type"],
            "deterministic_pca_evidence_report",
        )
        self.assertEqual(result["interpretation_status"], "evidence_summary_only")
        self.assertEqual(result["validated_blocks"], list(EXPECTED_BLOCKS))

    def test_variance_percentages_are_formatted_correctly(self):
        result = generate_pca_answer(make_evidence_package())

        self.assertIn("40.00%", result["answer"])
        self.assertIn("20.00%", result["answer"])
        self.assertIn("60.00%", result["answer"])

    def test_only_five_absolute_loadings_are_reported_per_component(self):
        result = generate_pca_answer(make_evidence_package())

        answer = result["answer"]

        self.assertIn("COG_feature_0", answer)
        self.assertIn("COG_feature_4", answer)
        self.assertNotIn("COG_feature_5", answer)

    def test_missing_evidence_package_is_rejected(self):
        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(None)

    def test_wrong_evidence_status_is_rejected(self):
        package = make_evidence_package()
        package["status"] = "error"

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_missing_pca_tool_evidence_is_rejected(self):
        package = {
            "status": "evidence_ready",
            "tool_evidence": {},
        }

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_failed_pca_validation_is_rejected(self):
        package = make_evidence_package()
        package["tool_evidence"][
            "spacebio_summarize_pca_loadings"
        ]["status"] = "validation_failed"

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_missing_pca_block_is_rejected(self):
        package = make_evidence_package()
        del package["tool_evidence"][
            "spacebio_summarize_pca_loadings"
        ]["blocks"]["COG"]

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_invalid_variance_ratio_is_rejected(self):
        package = make_evidence_package()
        package["tool_evidence"][
            "spacebio_summarize_pca_loadings"
        ]["blocks"]["COG"]["explained_variance"]["PC1"][
            "explained_variance_ratio"
        ] = 1.5

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_non_finite_loading_is_rejected(self):
        package = make_evidence_package()
        package["tool_evidence"][
            "spacebio_summarize_pca_loadings"
        ]["blocks"]["COG"]["PC1"]["top_absolute"][0][
            "loading"
        ] = float("inf")

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)


    def test_invalid_explained_variance_validation_is_rejected(self):
        package = make_evidence_package()
        package["tool_evidence"][
            "spacebio_summarize_pca_loadings"
        ]["blocks"]["COG"]["explained_variance_validation"][
            "valid"
        ] = False

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_nonzero_loading_error_count_is_rejected(self):
        package = make_evidence_package()
        package["tool_evidence"][
            "spacebio_summarize_pca_loadings"
        ]["blocks"]["COG"]["PC1"][
            "missing_loading_count"
        ] = 1

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_missing_variance_validation_count_is_rejected(self):
        package = make_evidence_package()
        del package["tool_evidence"][
            "spacebio_summarize_pca_loadings"
        ]["blocks"]["COG"]["explained_variance_validation"][
            "missing_count"
        ]

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_missing_cohort_summary_is_rejected(self):
        package = make_evidence_package()
        del package["existing_evidence"]["cohort_summary"]

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_inconsistent_cohort_counts_are_rejected(self):
        package = make_evidence_package()
        package["existing_evidence"]["cohort_summary"][
            "non_spore_forming"
        ] = 9

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_missing_cumulative_variance_is_rejected(self):
        package = make_evidence_package()
        del package["tool_evidence"][
            "spacebio_summarize_pca_loadings"
        ]["blocks"]["COG"]["explained_variance"]["PC2"][
            "cumulative_variance"
        ]

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)

    def test_inconsistent_cumulative_variance_is_rejected(self):
        package = make_evidence_package()
        package["tool_evidence"][
            "spacebio_summarize_pca_loadings"
        ]["blocks"]["COG"]["explained_variance"]["PC2"][
            "cumulative_variance"
        ] = 0.7

        with self.assertRaises(AnswerGenerationError):
            generate_pca_answer(package)



if __name__ == "__main__":
    unittest.main()
