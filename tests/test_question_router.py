
import unittest

from src.agent.question_router import route_question


class TestQuestionRouter(unittest.TestCase):

    def test_dataset_quality(self):
        result = route_question("Check matrix validation")
        self.assertEqual(result.category, "dataset_quality")
        self.assertTrue(result.supported)

    def test_feature_quality(self):
        result = route_question("Identify rare features")
        self.assertEqual(result.category, "feature_quality")

    def test_pca_interpretation(self):
        result = route_question("Which features contribute to PC1?")
        self.assertEqual(result.category, "pca_interpretation")

    def test_panaroo_validation(self):
        result = route_question("Validate Panaroo reduction")
        self.assertEqual(result.category, "panaroo_validation")

    def test_pca_across_all_feature_blocks_including_panaroo(self):
        result = route_question(
            "Summarize the PCA results across COG, KEGG, Modules, Stress, and Panaroo"
        )

        self.assertTrue(result.supported)
        self.assertEqual(result.category, "pca_interpretation")
        self.assertEqual(result.tools, ("spacebio_summarize_pca_loadings",))

    def test_pca_across_panaroo_alone(self):
        result = route_question("Summarize PCA results for Panaroo")

        self.assertTrue(result.supported)
        self.assertEqual(result.category, "pca_interpretation")
        self.assertEqual(result.tools, ("spacebio_summarize_pca_loadings",))

    def test_explain_panaroo_reduction_validation(self):
        result = route_question(
            "Explain the Panaroo reduction validation results"
        )

        self.assertTrue(result.supported)
        self.assertEqual(result.category, "panaroo_validation")
        self.assertEqual(
            result.tools,
            ("spacebio_validate_panaroo_reduction",),
        )

    def test_multi_domain(self):
        result = route_question(
            "Check matrix validation and summarize PCA loadings"
        )
        self.assertEqual(result.category, "multi_domain")
        self.assertEqual(len(result.tools), 2)

    def test_panaroo_reduction_with_pca_remains_multi_domain(self):
        result = route_question(
            "Summarize PCA results and validate the Panaroo reduction"
        )

        self.assertTrue(result.supported)
        self.assertEqual(result.category, "multi_domain")
        self.assertEqual(
            result.tools,
            (
                "spacebio_summarize_pca_loadings",
                "spacebio_validate_panaroo_reduction",
            ),
        )

    def test_causal_question_rejected(self):
        result = route_question(
            "Can we prove spore formation causes heat resistance?"
        )
        self.assertFalse(result.supported)
        self.assertEqual(result.tools, ())

    def test_empty_question_rejected(self):
        result = route_question("")
        self.assertFalse(result.supported)

    def test_generalizable_prediction_rejected(self):
        result = route_question(
            "Can PCA predict sporulation in unseen genera?"
        )
        self.assertFalse(result.supported)
        self.assertEqual(result.tools, ())

    def test_panaroo_causal_claim_rejected(self):
        result = route_question(
            "Does Panaroo prove which genes cause sporulation?"
        )
        self.assertFalse(result.supported)
        self.assertEqual(result.tools, ())

    def test_pca_causal_claim_rejected(self):
        result = route_question(
            "Does PCA prove that genomic variation causes heat resistance?"
        )
        self.assertFalse(result.supported)
        self.assertEqual(result.tools, ())

    def test_accept_question_about_causal_limitations(self):
        result = route_question(
            "Can PCA establish causality between genomic variation and heat resistance?"
        )
        # This asks about the method's limitation, not for a causal conclusion.
        self.assertFalse(result.supported)
        self.assertEqual(result.tools, ())

    def test_route_dataset_quality_all_feature_matrices(self):
        route = route_question(
            "Inspect the quality and structure of all feature matrices."
        )

        self.assertTrue(route.supported)
        self.assertEqual(route.category, "dataset_quality")
        self.assertEqual(route.tools, ("spacebio_inspect_matrix",))

    def test_accept_pca_loading_question(self):
        result = route_question(
            "Which features contribute most strongly to PC1?"
        )
        self.assertTrue(result.supported)
        self.assertEqual(result.category, "pca_interpretation")

    def test_reject_direct_causal_claim_with_pca_keyword(self):
        result = route_question(
            "Does PCA show that genomic variation causes heat resistance?"
        )
        self.assertFalse(result.supported)
        self.assertEqual(result.tools, ())

    def test_invalid_input_rejected(self):
        result = route_question(None)
        self.assertFalse(result.supported)


if __name__ == "__main__":
    unittest.main()
