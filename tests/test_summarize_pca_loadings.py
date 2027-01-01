import json
import math
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.agent_tools.tools import summarize_pca_loadings as summarizer


def valid_loadings():
    return pd.DataFrame({
        "feature": ["feature-a", "feature-b"],
        "PC1": [1.0, -1.0],
        "PC2": [-2.0, 2.0],
    })


def valid_explained_variance():
    return pd.DataFrame({
        "PC": ["PC1", "PC2"],
        "explained_variance": [2.0, 1.0],
        "explained_variance_ratio": [0.6, 0.3],
        "cumulative_variance": [0.6, 0.9],
    })


def run_summary(loadings=None, explained=None, failures=None, missing_files=None):
    if loadings is None:
        loadings = {}
    if explained is None:
        explained = {}
    if failures is None:
        failures = {}
    if missing_files is None:
        missing_files = set()
    else:
        missing_files = set(missing_files)
    all_explained = {
        block: valid_explained_variance() for block in summarizer.BLOCKS
    }
    all_explained.update(explained)
    variance_paths = {
        "outputs/pca/%s/PCA_Explained_Variance.csv" % block
        for block in all_explained
    }
    variance_paths.update(
        path for path in failures if path.endswith("/PCA_Explained_Variance.csv")
    )

    def read_csv(relative_path, required_columns=None):
        if relative_path in failures:
            raise RuntimeError(failures[relative_path])
        for block in summarizer.BLOCKS:
            loading_path = "outputs/pca/%s/PCA_Loadings.csv" % block
            variance_path = "outputs/pca/%s/PCA_Explained_Variance.csv" % block
            if relative_path == loading_path:
                if block in loadings:
                    frame = loadings[block].copy()
                else:
                    frame = valid_loadings()
                if required_columns:
                    missing = [
                        name for name in required_columns if name not in frame.columns
                    ]
                    if missing:
                        raise RuntimeError("Missing required columns: " + ", ".join(missing))
                return frame
            if relative_path == variance_path:
                return all_explained[block].copy()
        raise AssertionError("Unexpected input path: " + relative_path)

    def file_exists(full_path):
        relative_path = full_path.removeprefix(os.getcwd() + os.sep)
        return (
            relative_path in variance_paths
            and relative_path not in missing_files
        )

    with patch.object(summarizer, "_read_csv", side_effect=read_csv):
        with patch.object(summarizer.os.path, "isfile", side_effect=file_exists):
            return summarizer.summarize_pca_loadings()


class SummarizePcaLoadingsTests(unittest.TestCase):
    def test_ranks_top_positive_negative_and_absolute_loadings(self):
        frame = pd.DataFrame({
            "feature": ["zeta", "alpha", "beta", "gamma"],
            "PC1": [5.0, 5.0, -5.0, -1.0],
        })
        result = summarizer._rank_loadings(frame, "PC1")

        self.assertEqual(
            result["top_positive"],
            [
                {"feature": "alpha", "loading": 5.0},
                {"feature": "zeta", "loading": 5.0},
            ],
        )
        self.assertEqual(
            result["top_negative"],
            [
                {"feature": "beta", "loading": -5.0},
                {"feature": "gamma", "loading": -1.0},
            ],
        )
        self.assertEqual(
            result["top_absolute"],
            [
                {"feature": "alpha", "loading": 5.0},
                {"feature": "beta", "loading": -5.0},
                {"feature": "zeta", "loading": 5.0},
                {"feature": "gamma", "loading": -1.0},
            ],
        )

    def test_ties_are_deterministic_and_rankings_are_limited_to_ten(self):
        features = ["feature-%02d" % index for index in range(12)]
        frame = pd.DataFrame({"feature": features, "PC1": [1.0] * len(features)})
        result = summarizer._rank_loadings(frame, "PC1")

        expected = [
            {"feature": name, "loading": 1.0}
            for name in sorted(features)[:10]
        ]
        self.assertEqual(result["top_positive"], expected)
        self.assertEqual(result["top_absolute"], expected)
        self.assertEqual(result["top_negative"], [])

    def test_rejects_missing_blank_and_duplicate_feature_names(self):
        invalid_frames = {
            "missing": pd.DataFrame({
                "feature": ["feature-a", None],
                "PC1": [1.0, 2.0],
                "PC2": [1.0, 2.0],
            }),
            "blank": pd.DataFrame({
                "feature": ["feature-a", "   "],
                "PC1": [1.0, 2.0],
                "PC2": [1.0, 2.0],
            }),
            "duplicate": pd.DataFrame({
                "feature": ["feature-a", "feature-a"],
                "PC1": [1.0, 2.0],
                "PC2": [1.0, 2.0],
            }),
        }
        expected_messages = {
            "missing": "missing or blank feature names",
            "blank": "missing or blank feature names",
            "duplicate": "duplicate feature names",
        }

        for case, frame in invalid_frames.items():
            with self.subTest(case=case):
                result = run_summary({"COG": frame})
                self.assertIn(expected_messages[case], result["blocks"]["COG"]["error"])
                self.assertEqual(result["status"], "validation_failed")
                self.assertIn("KEGG", result["blocks"])

    def test_whitespace_normalized_duplicate_feature_names_are_rejected(self):
        frame = pd.DataFrame({
            "feature": ["feature-a", " feature-a "],
            "PC1": [1.0, 2.0],
            "PC2": [2.0, 1.0],
        })
        result = run_summary({"COG": frame})
        self.assertIn(
            "duplicate feature names: feature-a",
            result["blocks"]["COG"]["error"],
        )
        self.assertEqual(result["status"], "validation_failed")

    def test_feature_names_are_trimmed_before_ranking(self):
        frame = pd.DataFrame({
            "feature": [" feature-a ", "feature-b  "],
            "PC1": [2.0, 1.0],
            "PC2": [-1.0, -2.0],
        })
        result = run_summary({"COG": frame})
        self.assertEqual(
            [row["feature"] for row in result["blocks"]["COG"]["PC1"]["top_positive"]],
            ["feature-a", "feature-b"],
        )

    def test_reports_non_numeric_missing_and_both_infinities(self):
        frame = pd.DataFrame({
            "feature": ["a", "b", "c", "d", "e", "f", "g"],
            "PC1": pd.Series(
                ["not-numeric", None, np.nan, "NaN", np.inf, -np.inf, 1.0],
                dtype=object,
            ),
            "PC2": [1.0] * 7,
        })
        result = run_summary({"COG": frame})
        pc1 = result["blocks"]["COG"]["PC1"]

        self.assertEqual(pc1["non_numeric_loading_count"], 1)
        self.assertEqual(pc1["missing_loading_count"], 3)
        self.assertEqual(pc1["positive_infinity_loading_count"], 1)
        self.assertEqual(pc1["negative_infinity_loading_count"], 1)
        self.assertEqual(pc1["invalid_loading_count"], 3)
        self.assertEqual(pc1["top_positive"], [{"feature": "g", "loading": 1.0}])
        self.assertEqual(result["status"], "validation_failed")

    def test_rejects_empty_loading_matrix(self):
        empty = pd.DataFrame({
            "feature": [],
            "PC1": [],
            "PC2": [],
        })
        result = run_summary({"COG": empty})
        block = result["blocks"]["COG"]

        self.assertNotEqual(block["validation_status"], "valid")
        self.assertEqual(result["status"], "validation_failed")

    def test_rejects_negative_explained_variance(self):
        explained = valid_explained_variance()
        explained["explained_variance"] = [-0.01, 1.0]

        result = run_summary(explained={"COG": explained})

        self.assertEqual(
            result["blocks"]["COG"]["validation_status"],
            "validation_failed",
        )
        self.assertEqual(result["status"], "validation_failed")

    def test_rejects_explained_variance_ratios_outside_zero_to_one(self):
        invalid_ratios = (
            [-0.01, 0.3],
            [0.6, 1.01],
        )
        for ratios in invalid_ratios:
            with self.subTest(ratios=ratios):
                explained = valid_explained_variance()
                explained["explained_variance_ratio"] = ratios
                result = run_summary(explained={"COG": explained})

                self.assertEqual(
                    result["blocks"]["COG"]["validation_status"],
                    "validation_failed",
                )
                self.assertEqual(result["status"], "validation_failed")

    def test_rejects_cumulative_variance_outside_zero_to_one(self):
        invalid_cumulative = (
            [-1.01e-8, 0.3],
            [0.6, 1.01],
        )
        for cumulative in invalid_cumulative:
            with self.subTest(cumulative=cumulative):
                explained = valid_explained_variance()
                explained["cumulative_variance"] = cumulative
                result = run_summary(explained={"COG": explained})

                self.assertEqual(
                    result["blocks"]["COG"]["validation_status"],
                    "validation_failed",
                )
                self.assertEqual(result["status"], "validation_failed")

    def test_accepts_cumulative_variance_rounding_above_one(self):
        explained = valid_explained_variance()
        explained["explained_variance_ratio"] = [0.6, 0.4000000000000004]
        explained["cumulative_variance"] = [0.6, 1.0000000000000004]

        result = run_summary(explained={"COG": explained})
        block = result["blocks"]["COG"]

        self.assertEqual(block["validation_status"], "valid")
        self.assertTrue(block["explained_variance_validation"]["valid"])
        self.assertEqual(result["status"], "ok")

    def test_rejects_decreasing_cumulative_variance(self):
        explained = valid_explained_variance()
        explained["cumulative_variance"] = [0.6, 0.5]

        result = run_summary(explained={"COG": explained})

        self.assertEqual(
            result["blocks"]["COG"]["validation_status"],
            "validation_failed",
        )
        self.assertEqual(result["status"], "validation_failed")

    def test_rejects_cumulative_variance_inconsistent_with_ratio_sum(self):
        explained = valid_explained_variance()
        explained["cumulative_variance"] = [0.6, 0.8]

        result = run_summary(explained={"COG": explained})

        self.assertEqual(
            result["blocks"]["COG"]["validation_status"],
            "validation_failed",
        )
        self.assertEqual(result["status"], "validation_failed")

    def test_accepts_fractional_variance_with_rounding_within_tolerance(self):
        explained = pd.DataFrame({
            "PC": ["PC1", "PC2"],
            "explained_variance": [0.123456789, 0.234567891],
            "explained_variance_ratio": [0.123456789, 0.234567891],
            "cumulative_variance": [0.123456789, 0.358024684],
        })

        result = run_summary(explained={"COG": explained})
        block = result["blocks"]["COG"]

        self.assertTrue(block["explained_variance_validation"]["valid"])
        self.assertEqual(block["validation_status"], "valid")
        self.assertEqual(result["status"], "ok")

    def test_missing_and_malformed_loading_files_are_reported_per_block(self):
        missing_path = "outputs/pca/COG/PCA_Loadings.csv"
        malformed = pd.DataFrame({"feature": ["a"], "PC1": [1.0]})
        result = run_summary(
            {"KEGG": malformed},
            failures={missing_path: "Missing input file: " + missing_path},
        )

        self.assertIn("Missing input file", result["blocks"]["COG"]["error"])
        self.assertIn("required PC1 and PC2 columns", result["blocks"]["KEGG"]["error"])
        self.assertEqual(result["blocks"]["Modules"]["feature_count"], 2)
        self.assertEqual(set(result["blocks"]), set(summarizer.BLOCKS))
        self.assertEqual(result["status"], "validation_failed")

    def test_missing_explained_variance_file_is_a_block_error(self):
        missing_path = "outputs/pca/COG/PCA_Explained_Variance.csv"
        result = run_summary(missing_files={missing_path})

        self.assertIn(
            "Missing explained-variance file",
            result["blocks"]["COG"]["error"],
        )
        self.assertEqual(result["blocks"]["COG"]["validation_status"], "validation_failed")
        self.assertEqual(result["blocks"]["KEGG"]["validation_status"], "valid")
        self.assertEqual(result["status"], "validation_failed")

    def test_each_explained_variance_schema_column_is_required(self):
        for missing_column in summarizer.EXPLAINED_VARIANCE_COLUMNS:
            with self.subTest(column=missing_column):
                explained = valid_explained_variance().drop(columns=[missing_column])
                result = run_summary(explained={"COG": explained})

                self.assertIn(
                    "missing required columns " + missing_column,
                    result["blocks"]["COG"]["error"],
                )
                self.assertEqual(
                    result["blocks"]["COG"]["validation_status"],
                    "validation_failed",
                )
                self.assertEqual(
                    result["blocks"]["KEGG"]["validation_status"], "valid"
                )

    def test_duplicate_explained_variance_pc_rows_are_reported(self):
        explained = pd.DataFrame({
            "PC": ["PC1", "PC1", "PC2"],
            "explained_variance": [0.6, 0.5, 0.3],
            "explained_variance_ratio": [0.5, 0.4, 0.3],
            "cumulative_variance": [0.5, 0.9, 0.9],
        })
        result = run_summary(explained={"COG": explained})

        self.assertIn("duplicate PC rows", result["blocks"]["COG"]["error"])
        self.assertIn("COG", result["blocks"]["COG"]["error"])
        self.assertEqual(result["blocks"]["KEGG"]["feature_count"], 2)
        self.assertEqual(result["status"], "validation_failed")

    def test_whitespace_normalized_duplicate_pc_labels_are_rejected(self):
        explained = valid_explained_variance()
        explained["PC"] = ["PC1", " PC1 "]
        result = run_summary(explained={"COG": explained})

        self.assertIn("duplicate PC rows PC1", result["blocks"]["COG"]["error"])
        self.assertEqual(result["status"], "validation_failed")

    def test_whitespace_padded_pc1_and_pc2_labels_are_valid(self):
        explained = valid_explained_variance()
        explained["PC"] = [" PC1 ", "PC2  "]
        result = run_summary(explained={"COG": explained})
        block = result["blocks"]["COG"]

        self.assertEqual(block["validation_status"], "valid")
        self.assertTrue(block["explained_variance_validation"]["valid"])
        self.assertEqual(
            block["explained_variance"]["PC1"]["explained_variance"], 2.0
        )
        self.assertEqual(
            block["explained_variance"]["PC2"]["explained_variance"], 1.0
        )

    def test_pc_label_that_is_blank_after_normalization_is_rejected(self):
        explained = valid_explained_variance()
        explained["PC"] = ["PC1", "   "]
        result = run_summary(explained={"COG": explained})

        self.assertIn("missing PC values", result["blocks"]["COG"]["error"])
        self.assertEqual(result["status"], "validation_failed")

    def test_invalid_explained_variance_values_are_counted_by_type(self):
        explained = pd.DataFrame({
            "PC": ["PC1", "PC2"],
            "explained_variance": ["not-numeric", np.inf],
            "explained_variance_ratio": [None, -np.inf],
            "cumulative_variance": [0.5, 0.9],
        })
        result = run_summary(explained={"COG": explained})
        block = result["blocks"]["COG"]
        validation = block["explained_variance_validation"]

        self.assertFalse(validation["valid"])
        self.assertEqual(validation["non_numeric_count"], 1)
        self.assertEqual(validation["missing_count"], 1)
        self.assertEqual(validation["positive_infinity_count"], 1)
        self.assertEqual(validation["negative_infinity_count"], 1)
        self.assertEqual(block["validation_status"], "validation_failed")
        self.assertEqual(result["status"], "validation_failed")

    def test_missing_explained_variance_component_rows_are_errors(self):
        for missing_component in ("PC1", "PC2"):
            with self.subTest(component=missing_component):
                explained = valid_explained_variance()
                explained = explained[explained["PC"] != missing_component]
                result = run_summary(explained={"COG": explained})

                self.assertIn(
                    "missing component rows " + missing_component,
                    result["blocks"]["COG"]["error"],
                )
                self.assertEqual(
                    result["blocks"]["COG"]["validation_status"],
                    "validation_failed",
                )
                self.assertEqual(
                    result["blocks"]["KEGG"]["validation_status"], "valid"
                )
                self.assertEqual(result["status"], "validation_failed")

    def test_malformed_block_does_not_prevent_remaining_blocks(self):
        malformed_path = "outputs/pca/Modules/PCA_Loadings.csv"
        result = run_summary(
            failures={malformed_path: "Unable to read malformed PCA file"}
        )

        self.assertIn("Unable to read malformed", result["blocks"]["Modules"]["error"])
        for block in ("COG", "KEGG", "Stress", "Panaroo"):
            self.assertEqual(result["blocks"][block]["feature_count"], 2)

    def test_main_emits_finite_json_for_invalid_loading_and_variance_values(self):
        loading_frame = pd.DataFrame({
            "feature": ["positive-inf", "negative-inf", "missing", "finite"],
            "PC1": [np.inf, -np.inf, np.nan, 1.0],
            "PC2": [1.0, 2.0, 3.0, 4.0],
        })
        explained = pd.DataFrame({
            "PC": ["PC1", "PC2"],
            "explained_variance": [np.inf, np.nan],
            "explained_variance_ratio": [0.6, 0.3],
            "cumulative_variance": [0.6, 0.9],
        })
        stdout = StringIO()
        stderr = StringIO()

        def read_csv(path, required_columns=None):
            frame = (
                loading_frame.copy()
                if path.endswith("PCA_Loadings.csv")
                else explained.copy()
            )
            if required_columns:
                self.assertTrue(all(name in frame.columns for name in required_columns))
            return frame

        with patch.object(
            summarizer,
            "_read_csv",
            side_effect=read_csv,
        ):
            with patch.object(summarizer.os.path, "isfile", return_value=True):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    exit_code = summarizer.main()

        result = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 1)
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["blocks"]["COG"]["explained_variance"]["PC1"]["explained_variance"], None)

        def assert_finite_json(value):
            if isinstance(value, float):
                self.assertTrue(math.isfinite(value))
            elif isinstance(value, dict):
                for child in value.values():
                    assert_finite_json(child)
            elif isinstance(value, list):
                for child in value:
                    assert_finite_json(child)

        assert_finite_json(result)
        self.assertEqual(stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
