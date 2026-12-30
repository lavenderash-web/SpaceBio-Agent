import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.agent_tools.tools import validate_panaroo_reduction as validator


def valid_inputs():
    original = pd.DataFrame({
        "isolate": ["isolate-1", "isolate-2"],
        "feature-a": [1, 0],
        "feature-b": [0, 1],
    })
    reduced = pd.DataFrame({
        "isolate": ["isolate-1", "isolate-2"],
        "feature-a": [1, 0],
        "feature-b": [0, 1],
    })
    mapping = pd.DataFrame({
        "original_feature": ["feature-a", "feature-b"],
        "representative_feature": ["feature-a", "feature-b"],
        "is_representative": [True, True],
    })
    return original, reduced, mapping


def run_validation(original, reduced, mapping):
    with patch.object(
        validator,
        "_read_csv",
        side_effect=[original, reduced, mapping],
    ):
        return validator.validate_panaroo_reduction()


class ValidatePanarooReductionTests(unittest.TestCase):
    def assert_mismatch(self, result, mismatch_type):
        self.assertEqual(result["validation_status"], "invalid")
        matching = [
            mismatch for mismatch in result["mismatches"]
            if mismatch["type"] == mismatch_type
        ]
        self.assertTrue(matching, "Expected mismatch type %r" % mismatch_type)
        self.assertLessEqual(len(matching[0].get("examples", [])), 20)
        return matching[0]

    def test_valid_reduction(self):
        result = run_validation(*valid_inputs())
        self.assertEqual(result["validation_status"], "valid")
        self.assertEqual(result["pattern_mismatch_count"], 0)
        self.assertEqual(result["pattern_comparison"]["status"], "compared")

    def test_skips_pattern_comparison_for_reordered_isolate_ids(self):
        original, reduced, mapping = valid_inputs()
        reduced = reduced.iloc[::-1].reset_index(drop=True)
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "isolate_order")
        self.assertIsNone(result["pattern_mismatch_count"])
        self.assertEqual(
            result["pattern_comparison"],
            {"status": "skipped", "reason": "isolate_order_mismatch"},
        )

    def test_skips_pattern_comparison_for_different_isolate_ids(self):
        original, reduced, mapping = valid_inputs()
        reduced.loc[0, "isolate"] = "different-isolate"
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "isolate_order")
        self.assertIsNone(result["pattern_mismatch_count"])
        self.assertEqual(
            result["pattern_comparison"],
            {"status": "skipped", "reason": "isolate_order_mismatch"},
        )

    def test_malformed_representative_value_returns_validation_mismatch(self):
        original, reduced, mapping = valid_inputs()
        mapping["representative_feature"] = mapping["representative_feature"].astype(object)
        mapping.at[0, "representative_feature"] = ["feature-a"]
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "invalid_representative_feature_value")

    def test_rejects_duplicate_columns_in_each_matrix(self):
        for matrix_name in ("original", "reduced"):
            with self.subTest(matrix=matrix_name):
                original, reduced, mapping = valid_inputs()
                frame = original if matrix_name == "original" else reduced
                frame.insert(
                    len(frame.columns),
                    "feature-a",
                    frame["feature-a"].copy(),
                    allow_duplicates=True,
                )
                result = run_validation(original, reduced, mapping)
                mismatch = self.assert_mismatch(
                    result, "duplicate_matrix_columns"
                )
                self.assertEqual(mismatch["matrix"], matrix_name)
                self.assertEqual(mismatch["count"], 1)
                self.assertIn("feature-a", mismatch["columns"])
                self.assertEqual(mismatch["examples"], ["feature-a"])
                self.assertIsNone(result["isolate_order_matches"])
                self.assertIsNone(result["mapping_unique"])
                self.assertIsNone(result["mapping_complete"])
                self.assertIsNone(result["pattern_mismatch_count"])

    def test_rejects_duplicate_isolate_ids_in_each_matrix(self):
        for matrix_name in ("original", "reduced"):
            with self.subTest(matrix=matrix_name):
                original, reduced, mapping = valid_inputs()
                frame = original if matrix_name == "original" else reduced
                frame.loc[1, "isolate"] = frame.loc[0, "isolate"]
                result = run_validation(original, reduced, mapping)
                self.assert_mismatch(
                    result, "duplicate_isolate_id"
                )

    def test_rejects_missing_isolate_ids_in_each_matrix(self):
        for matrix_name in ("original", "reduced"):
            with self.subTest(matrix=matrix_name):
                original, reduced, mapping = valid_inputs()
                frame = original if matrix_name == "original" else reduced
                frame["isolate"] = frame["isolate"].astype("string")
                frame.loc[1, "isolate"] = None
                result = run_validation(original, reduced, mapping)
                self.assert_mismatch(result, "missing_isolate_id")

    def test_rejects_missing_non_numeric_nan_and_infinite_feature_values(self):
        invalid_values = [None, "not-a-number", np.nan, np.inf, -np.inf]
        for matrix_name in ("original", "reduced"):
            for invalid_value in invalid_values:
                with self.subTest(matrix=matrix_name, value=invalid_value):
                    original, reduced, mapping = valid_inputs()
                    frame = original if matrix_name == "original" else reduced
                    frame["feature-a"] = frame["feature-a"].astype(object)
                    frame.loc[0, "feature-a"] = invalid_value
                    result = run_validation(original, reduced, mapping)
                    mismatch_type = "invalid_%s_feature_values" % matrix_name
                    self.assert_mismatch(result, mismatch_type)

    def test_rejects_invalid_representative_flag(self):
        original, reduced, mapping = valid_inputs()
        mapping["is_representative"] = mapping["is_representative"].astype(object)
        mapping.loc[0, "is_representative"] = "sometimes"
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "invalid_representative_flag")

    def test_representative_rows_must_be_unique_and_self_mapped(self):
        original, reduced, mapping = valid_inputs()
        mapping.loc[1, "representative_feature"] = "feature-a"
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "representative_row_count")
        self.assert_mismatch(result, "representative_not_self_mapped")

    def test_every_reduced_feature_requires_one_self_representative_row(self):
        original, reduced, mapping = valid_inputs()
        mapping.loc[1, "representative_feature"] = "feature-a"
        mapping.loc[1, "is_representative"] = False
        result = run_validation(original, reduced, mapping)
        unmapped = self.assert_mismatch(result, "unmapped_reduced_feature")
        self.assertIn("feature-b", unmapped["examples"])
        representative_counts = self.assert_mismatch(
            result, "representative_row_count"
        )
        feature_b_count = [
            example for example in representative_counts["examples"]
            if example["representative_feature"] == "feature-b"
        ]
        self.assertEqual(feature_b_count[0]["representative_row_count"], 0)

        mapping.loc[1, "is_representative"] = True
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "representative_not_self_mapped")
        representative_counts = self.assert_mismatch(
            result, "representative_row_count"
        )
        feature_a_count = [
            example for example in representative_counts["examples"]
            if example["representative_feature"] == "feature-a"
        ]
        self.assertEqual(feature_a_count[0]["representative_row_count"], 2)

    def test_representative_feature_must_exist_in_reduced_matrix(self):
        original, reduced, mapping = valid_inputs()
        mapping.loc[0, "representative_feature"] = "missing-feature"
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "representative_missing_from_reduced")

    def test_rejects_unknown_mapping_features(self):
        original, reduced, mapping = valid_inputs()
        mapping.loc[len(mapping)] = ["unknown-feature", "feature-a", False]
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "unknown_mapping_feature")

    def test_rejects_duplicate_and_missing_mappings(self):
        original, reduced, mapping = valid_inputs()
        mapping.loc[len(mapping)] = ["feature-a", "feature-a", True]
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "duplicate_mapping")

        original, reduced, mapping = valid_inputs()
        mapping = mapping.iloc[:1]
        result = run_validation(original, reduced, mapping)
        self.assert_mismatch(result, "missing_mapping")

    def test_rejects_exact_pattern_mismatch(self):
        original, reduced, mapping = valid_inputs()
        reduced["feature-a"] = reduced["feature-a"].astype(float)
        reduced.loc[0, "feature-a"] = 1.0000000001
        result = run_validation(original, reduced, mapping)
        mismatch = self.assert_mismatch(result, "pattern_mismatch")
        self.assertEqual(mismatch["count"], 1)
        self.assertEqual(result["pattern_mismatch_count"], 1)


if __name__ == "__main__":
    unittest.main()
