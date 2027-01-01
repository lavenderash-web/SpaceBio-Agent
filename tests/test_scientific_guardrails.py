
import unittest

from src.agent.scientific_guardrails import validate_scientific_claims


class TestScientificGuardrails(unittest.TestCase):

    # Valid scientific statements

    def test_accept_careful_association_statement(self):
        result = validate_scientific_claims(
            "The observed genomic differences are associated "
            "with spore-forming status."
        )
        self.assertTrue(result["valid"])

    def test_accept_causal_limitation(self):
        result = validate_scientific_claims(
            "The dataset does not establish a causal relationship."
        )
        self.assertTrue(result["valid"])

    def test_accept_genus_confounding_limitation(self):
        result = validate_scientific_claims(
            "The strong association with genus prevents us "
            "from establishing genus-independent effects."
        )
        self.assertTrue(result["valid"])

    # Causal claims

    def test_flag_direct_causal_claim(self):
        result = validate_scientific_claims(
            "Spore formation causes heat resistance."
        )
        self.assertFalse(result["valid"])
        self.assertIn(
            "causal_claim",
            [v["rule"] for v in result["violations"]],
        )

    def test_flag_causal_claim_after_limitation_in_same_sentence(self):
        result = validate_scientific_claims(
            "The analysis does not establish causation, "
            "but spore formation causes heat resistance."
        )
        self.assertFalse(result["valid"])

    def test_flag_causal_claim_in_second_sentence(self):
        result = validate_scientific_claims(
            "The analysis does not establish causation. "
            "Spore formation causes heat resistance."
        )
        self.assertFalse(result["valid"])

    # Generalization and prediction

    def test_flag_generalizable_prediction(self):
        result = validate_scientific_claims(
            "This model has generalizable performance."
        )
        self.assertFalse(result["valid"])

    def test_flag_prediction_across_unseen_genera(self):
        result = validate_scientific_claims(
            "The classifier predicts spore-forming status "
            "in unseen bacterial genera."
        )
        self.assertFalse(result["valid"])

    def test_flag_universal_applicability(self):
        result = validate_scientific_claims(
            "These findings are universally applicable."
        )
        self.assertFalse(result["valid"])

    # Genus confounding

    def test_flag_genus_independence_claim(self):
        result = validate_scientific_claims(
            "The observed pattern is independent of genus."
        )
        self.assertFalse(result["valid"])

    def test_flag_genus_has_no_effect_claim(self):
        result = validate_scientific_claims(
            "Genus has no effect on the observed variation."
        )
        self.assertFalse(result["valid"])

    # Statistical interpretation

    def test_flag_statistical_misinterpretation(self):
        result = validate_scientific_claims(
            "The result was not computable and therefore non-significant."
        )
        self.assertFalse(result["valid"])

    def test_flag_nan_as_non_significant(self):
        result = validate_scientific_claims(
            "The NaN statistical result indicates a non-significant effect."
        )
        self.assertFalse(result["valid"])

    # Panaroo functional overclaims

    def test_flag_panaroo_functional_overclaim(self):
        result = validate_scientific_claims(
            "Identical biological functions were established."
        )
        self.assertFalse(result["valid"])

    def test_flag_matching_patterns_as_same_function(self):
        result = validate_scientific_claims(
            "Genes with matching presence patterns perform the same function."
        )
        self.assertFalse(result["valid"])

    def test_accept_quoted_claim_when_explicitly_rejected(self):
        result = validate_scientific_claims(
            'The statement "Spore formation causes heat resistance" '
            'is unsupported by this dataset.'
        )
        self.assertTrue(result["valid"])

    def test_flag_causal_claim_after_but(self):
        result = validate_scientific_claims(
            "The data do not establish causation, "
            "but spore formation drives heat resistance."
        )
        self.assertFalse(result["valid"])

    def test_accept_careful_genus_limitation(self):
        result = validate_scientific_claims(
            "The dataset cannot establish genus-independent effects."
        )
        self.assertTrue(result["valid"])

    def test_flag_genus_independence_after_but(self):
        result = validate_scientific_claims(
            "The dataset cannot establish genus-independent effects, "
            "but the observed pattern is independent of genus."
        )
        self.assertFalse(result["valid"])

    def test_flag_caused_by_claim(self):
        result = validate_scientific_claims(
            "Spore formation caused increased heat resistance."
        )
        self.assertFalse(result["valid"])

    def test_flag_causing_claim(self):
        result = validate_scientific_claims(
            "Spore formation is causing increased heat resistance."
        )
        self.assertFalse(result["valid"])

    def test_flag_led_to_claim(self):
        result = validate_scientific_claims(
            "Spore formation led to increased heat resistance."
        )
        self.assertFalse(result["valid"])

    def test_flag_driven_by_claim(self):
        result = validate_scientific_claims(
            "Heat resistance is driven by spore formation."
        )
        self.assertFalse(result["valid"])


    def test_accept_negated_causal_statement(self):
        result = validate_scientific_claims(
            "The data do not show that spore formation "
            "causes heat resistance."
        )
        self.assertTrue(result["valid"])

    def test_accept_cannot_conclude_causal_statement(self):
        result = validate_scientific_claims(
            "We cannot conclude that spore formation "
            "causes heat resistance."
        )
        self.assertTrue(result["valid"])

    def test_flag_causal_claim_after_unrelated_limitation(self):
        result = validate_scientific_claims(
            "The analysis does not establish causation, "
            "and spore formation causes heat resistance."
        )
        self.assertFalse(result["valid"])

    def test_accept_explicitly_non_generalizable_statement(self):
        result = validate_scientific_claims(
            "The findings are not generalizable beyond "
            "the sampled bacterial isolates."
        )
        self.assertTrue(result["valid"])

    def test_accept_negated_universal_applicability(self):
        result = validate_scientific_claims(
            "These findings are not universally applicable."
        )
        self.assertTrue(result["valid"])

    def test_flag_quoted_causal_claim_without_rejection(self):
        result = validate_scientific_claims(
            'The statement "Spore formation causes heat resistance" '
            'was discussed in the report.'
        )
        self.assertFalse(result["valid"])

    def test_accept_not_a_causal_analysis_limitation(self):
        text = (
            "This is a deterministic summary of reported evidence, "
            "not a causal analysis or an independently validated "
            "biological interpretation."
        )

        result = validate_scientific_claims(text)
        self.assertTrue(result["valid"])
        self.assertEqual(result["violations"], [])

    # Input validation

    def test_reject_empty_input(self):
        result = validate_scientific_claims("")
        self.assertFalse(result["valid"])
        self.assertEqual(
            result["violations"][0]["rule"],
            "invalid_input",
        )


if __name__ == "__main__":
    unittest.main()
