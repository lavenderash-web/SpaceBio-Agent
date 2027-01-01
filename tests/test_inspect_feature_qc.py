import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.agent_tools.tools import inspect_feature_qc as inspector


def valid_frame():
    return pd.DataFrame({
        "isolate": ["isolate-1", "isolate-2"],
        "feature-a": [0, 1],
    })


def inspect_with_frame(frame):
    with patch.object(inspector, "_read_matrix", return_value=frame):
        return inspector.inspect_feature_qc()


class InspectFeatureQCTests(unittest.TestCase):
    def test_every_feature_gets_numeric_missing_and_prevalence_results(self):
        frame = pd.DataFrame({
            "isolate": ["i1", "i2", "i3", "i4"],
            "first-feature": ["not-numeric", 0, None, 0],
            "last-feature": [1, 1, 0, 0],
        })
        result = inspect_with_frame(frame)
        matrix = result["matrices"]["Stress"]

        self.assertEqual(
            matrix["numeric_validation"]["non_numeric_values_by_feature"],
            {"first-feature": 1},
        )
        self.assertEqual(
            matrix["missing_values_by_feature"],
            {"first-feature": 1},
        )
        self.assertEqual(matrix["missing_values_by_column"], {"first-feature": 1})
        self.assertEqual(matrix["missing_values"], 1)
        self.assertEqual(set(matrix["prevalence"]), {"first-feature", "last-feature"})
        self.assertEqual(matrix["prevalence"]["first-feature"], 0.0)
        self.assertEqual(matrix["prevalence"]["last-feature"], 0.5)
        self.assertIn("first-feature", matrix["rare_features"]["features"])
        self.assertNotIn("first-feature", matrix["common_features"]["features"])

    def test_numeric_validation_distinguishes_invalid_and_missing_values(self):
        frame = pd.DataFrame({
            "isolate": ["i%d" % index for index in range(10)],
            "feature-a": pd.Series(
                [
                    "not-numeric",
                    None,
                    np.nan,
                    "",
                    "   ",
                    "NaN",
                    "nan",
                    np.inf,
                    -np.inf,
                    1,
                ],
                dtype=object,
            ),
        })
        matrix = inspect_with_frame(frame)["matrices"]["Stress"]
        numeric = matrix["numeric_validation"]

        self.assertFalse(numeric["valid"])
        self.assertEqual(numeric["non_numeric_values_by_feature"], {"feature-a": 1})
        self.assertEqual(numeric["positive_infinity_values_by_feature"], {"feature-a": 1})
        self.assertEqual(numeric["negative_infinity_values_by_feature"], {"feature-a": 1})
        self.assertEqual(numeric["invalid_values_by_feature"], {"feature-a": 3})
        self.assertEqual(numeric["non_numeric_value_count"], 1)
        self.assertEqual(numeric["positive_infinity_value_count"], 1)
        self.assertEqual(numeric["negative_infinity_value_count"], 1)
        self.assertEqual(matrix["missing_values_by_feature"]["feature-a"], 6)
        self.assertEqual(matrix["nan_values_by_feature"]["feature-a"], 3)
        self.assertEqual(matrix["missing_values"], 6)

    def test_missing_value_summary_omits_zero_count_features_but_keeps_total(self):
        frame = pd.DataFrame({
            "isolate": ["i1", "i2", "i3"],
            "feature-with-missing": [0, None, 1],
            "feature-without-missing": [0, 1, 1],
        })
        matrix = inspect_with_frame(frame)["matrices"]["Stress"]

        self.assertEqual(matrix["missing_values"], 1)
        self.assertEqual(
            matrix["missing_values_by_feature"], {"feature-with-missing": 1}
        )
        self.assertEqual(
            matrix["missing_values_by_column"], {"feature-with-missing": 1}
        )

    def test_large_feature_summaries_are_bounded_with_full_counts(self):
        columns = {"isolate": ["i1", "i2"]}
        for index in range(1200):
            pattern = index % 3
            columns["feature-%04d" % index] = {
                0: [0, 0],
                1: [1, 0],
                2: [1, 1],
            }[pattern]
        frame = pd.DataFrame(columns)

        result = inspect_with_frame(frame)
        matrix = result["matrices"]["Stress"]
        encoded = json.dumps(result, allow_nan=False).encode("utf-8")

        self.assertLess(len(encoded), 100_000)
        self.assertEqual(matrix["prevalence_feature_count"], 1200)
        self.assertTrue(matrix["prevalence_truncated"])
        self.assertEqual(len(matrix["prevalence"]), 10)
        self.assertEqual(matrix["rare_features"]["count"], 400)
        self.assertTrue(matrix["rare_features"]["truncated"])
        self.assertTrue(
            matrix["identical_feature_patterns"]["patterns"][0][
                "features_truncated"
            ]
        )

    def test_prevalence_uses_total_isolate_count_when_values_are_missing(self):
        frame = pd.DataFrame({
            "isolate": ["i1", "i2", "i3", "i4"],
            "feature-a": [1, None, 1, 0],
        })
        matrix = inspect_with_frame(frame)["matrices"]["Stress"]
        self.assertEqual(matrix["prevalence"]["feature-a"], 0.5)
        self.assertEqual(
            matrix["prevalence_definition"],
            "Prevalence is calculated as the proportion of isolates with finite numeric "
            "values greater than zero. Missing and invalid values are assessed "
            "separately by QC validation.",
        )

    def test_rare_and_common_threshold_boundaries_are_inclusive(self):
        frame = pd.DataFrame({
            "isolate": ["i%d" % index for index in range(10)],
            "rare-boundary": [1] + [0] * 9,
            "common-boundary": [1] * 9 + [0],
        })
        matrix = inspect_with_frame(frame)["matrices"]["Stress"]

        self.assertEqual(matrix["prevalence"]["rare-boundary"], 0.1)
        self.assertEqual(matrix["prevalence"]["common-boundary"], 0.9)
        self.assertIn("rare-boundary", matrix["rare_features"]["features"])
        self.assertIn("common-boundary", matrix["common_features"]["features"])
        self.assertTrue(matrix["rare_features"]["inclusive"])
        self.assertTrue(matrix["common_features"]["inclusive"])

    def test_missing_and_duplicate_isolate_ids_are_separate(self):
        frame = pd.DataFrame({
            "isolate": [None, "", "  ", "duplicate", "duplicate"],
            "feature-a": [0, 0, 0, 1, 1],
        })
        matrix = inspect_with_frame(frame)["matrices"]["Stress"]

        self.assertFalse(matrix["isolate_validation"]["valid"])
        self.assertEqual(matrix["isolate_validation"]["missing_count"], 3)
        self.assertEqual(matrix["isolate_validation"]["missing_rows"], [0, 1, 2])
        self.assertEqual(matrix["isolate_validation"]["duplicate_count"], 1)
        self.assertEqual(matrix["isolate_validation"]["duplicate_ids"], ["duplicate"])

    def test_isolate_example_truncation_is_reported_with_full_counts(self):
        isolate_ids = [None] * 21 + [
            "duplicate-%02d" % index
            for index in range(21)
            for _ in range(2)
        ]
        frame = pd.DataFrame({
            "isolate": isolate_ids,
            "feature-a": [0] * len(isolate_ids),
        })
        matrix = inspect_with_frame(frame)["matrices"]["Stress"]
        isolate_validation = matrix["isolate_validation"]

        self.assertEqual(isolate_validation["missing_count"], 21)
        self.assertEqual(len(isolate_validation["missing_rows"]), 20)
        self.assertTrue(isolate_validation["missing_rows_truncated"])
        self.assertEqual(isolate_validation["duplicate_count"], 21)
        self.assertEqual(len(isolate_validation["duplicate_ids"]), 20)
        self.assertTrue(isolate_validation["duplicate_ids_truncated"])

    def test_missing_isolate_id_fails_overall_status_with_valid_features(self):
        frame = pd.DataFrame({
            "isolate": [None, "isolate-2"],
            "feature-a": [0, 1],
        })
        result = inspect_with_frame(frame)
        matrix = result["matrices"]["Stress"]

        self.assertTrue(matrix["numeric_validation"]["valid"])
        self.assertEqual(matrix["isolate_validation"]["missing_count"], 1)
        self.assertEqual(result["status"], "validation_failed")

    def test_groups_identical_feature_patterns(self):
        frame = pd.DataFrame({
            "isolate": ["i1", "i2", "i3"],
            "feature-a": [0, 1, np.nan],
            "feature-b": [0, 1, None],
            "feature-c": [0, 0, 1],
        })
        matrix = inspect_with_frame(frame)["matrices"]["Stress"]
        patterns = matrix["identical_feature_patterns"]

        self.assertEqual(patterns["pattern_count"], 1)
        self.assertEqual(patterns["patterns"][0]["representative"], "feature-a")
        self.assertEqual(
            patterns["patterns"][0]["features"], ["feature-a", "feature-b"]
        )

    def test_hash_collisions_do_not_group_different_patterns(self):
        frame = pd.DataFrame({
            "isolate": ["i1", "i2"],
            "feature-a": [0, 1],
            "feature-b": [1, 0],
        })

        def colliding_hash(series, index=False):
            result_index = series.index if not index else pd.RangeIndex(len(series))
            return pd.Series([1] * len(series), index=result_index)

        with patch.object(
            inspector.pd.util,
            "hash_pandas_object",
            side_effect=colliding_hash,
        ):
            matrix = inspect_with_frame(frame)["matrices"]["Stress"]

        self.assertEqual(
            matrix["identical_feature_patterns"],
            {
                "pattern_count": 0,
                "patterns": [],
                "patterns_truncated": False,
            },
        )

    def test_pattern_output_is_deterministic_across_feature_column_order(self):
        first = pd.DataFrame({
            "isolate": ["i1", "i2", "i3"],
            "feature-z": [0, 1, np.nan],
            "feature-b": [0, 1, None],
            "feature-c": [1, 0, np.nan],
            "feature-a": [1, 0, None],
            "feature-unique": [0, 0, 1],
        })
        reordered = first[
            [
                "isolate",
                "feature-unique",
                "feature-a",
                "feature-c",
                "feature-b",
                "feature-z",
            ]
        ]

        first_patterns = inspect_with_frame(first)["matrices"]["Stress"][
            "identical_feature_patterns"
        ]
        reordered_patterns = inspect_with_frame(reordered)["matrices"]["Stress"][
            "identical_feature_patterns"
        ]

        self.assertEqual(first_patterns, reordered_patterns)
        self.assertEqual(
            first_patterns["patterns"],
            [
                {
                    "representative": "feature-a",
                    "feature_count": 2,
                    "features": ["feature-a", "feature-c"],
                    "features_truncated": False,
                },
                {
                    "representative": "feature-b",
                    "feature_count": 2,
                    "features": ["feature-b", "feature-z"],
                    "features_truncated": False,
                },
            ],
        )

    def test_unhashable_isolate_id_becomes_per_matrix_error(self):
        unhashable_frame = pd.DataFrame({
            "isolate": pd.Series([["unhashable"], "isolate-2"], dtype=object),
            "feature-a": [0, 1],
        })
        failing_path = inspector.ALLOWLIST["Stress"]

        def read_matrix(relative_path):
            return unhashable_frame if relative_path == failing_path else valid_frame()

        with patch.object(inspector, "_read_matrix", side_effect=read_matrix):
            result = inspector.inspect_feature_qc()

        self.assertIn("error", result["matrices"]["Stress"])
        self.assertIn("unhashable", result["matrices"]["Stress"]["error"])
        self.assertEqual(result["matrices"]["Modules"]["isolate_count"], 2)
        self.assertEqual(result["status"], "validation_failed")

    def test_missing_or_malformed_matrix_does_not_stop_other_inspections(self):
        missing_path = inspector.ALLOWLIST["Modules"]
        malformed_path = inspector.ALLOWLIST["Panaroo"]
        calls = []

        def read_matrix(relative_path):
            calls.append(relative_path)
            if relative_path == missing_path:
                raise RuntimeError("Missing input file: " + relative_path)
            if relative_path == malformed_path:
                raise RuntimeError("Malformed matrix: missing isolate column")
            return valid_frame()

        with patch.object(inspector, "_read_matrix", side_effect=read_matrix):
            result = inspector.inspect_feature_qc()

        self.assertEqual(calls, list(inspector.ALLOWLIST.values()))
        self.assertEqual(len(result["matrices"]), len(inspector.ALLOWLIST))
        self.assertIn("Missing input file", result["matrices"]["Modules"]["error"])
        self.assertIn("Malformed matrix", result["matrices"]["Panaroo"]["error"])
        self.assertEqual(result["matrices"]["Stress"]["isolate_count"], 2)
        self.assertIsNone(result["matrices"]["Stress"]["error"])
        self.assertEqual(result["status"], "validation_failed")

    def test_main_writes_json_stdout_and_matrix_diagnostics_to_stderr(self):
        failed_path = inspector.ALLOWLIST["Stress"]

        def read_matrix(relative_path):
            if relative_path == failed_path:
                raise RuntimeError("Missing input file: " + relative_path)
            return valid_frame()

        stdout = StringIO()
        stderr = StringIO()
        with patch.object(inspector, "_read_matrix", side_effect=read_matrix):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = inspector.main()

        output = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 1)
        self.assertEqual(output["status"], "validation_failed")
        self.assertIn("inspect_feature_qc Stress error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
