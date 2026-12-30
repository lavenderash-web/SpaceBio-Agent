import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.agent_tools.tools import inspect_matrix as inspector


def valid_frame():
    return pd.DataFrame({
        "isolate": ["isolate-1", "isolate-2"],
        "feature-a": [0, 1],
    })


def inspect_with_frame(frame):
    with patch.object(inspector, "_read_csv", return_value=frame):
        return inspector.inspect_matrix()


class InspectMatrixTests(unittest.TestCase):
    def test_reports_missing_blank_and_duplicate_isolate_ids_separately(self):
        frame = pd.DataFrame({
            "isolate": [None, "", "   ", "duplicate", "duplicate"],
            "feature-a": [0, 1, 0, 1, 0],
        })
        result = inspect_with_frame(frame)
        matrix = result["matrices"]["COG"]

        self.assertEqual(matrix["missing_isolate_ids"]["count"], 3)
        self.assertEqual(matrix["missing_isolate_ids"]["rows"], [0, 1, 2])
        self.assertEqual(matrix["duplicate_isolate_ids"]["count"], 1)
        self.assertEqual(matrix["duplicate_isolate_ids"]["ids"], ["duplicate"])

    def test_numeric_validation_detects_non_numeric_missing_and_both_infinities(self):
        frame = pd.DataFrame({
            "isolate": ["i%d" % index for index in range(8)],
            "feature-a": pd.Series(
                [1, "not-numeric", None, np.nan, np.inf, -np.inf, "NaN", ""],
                dtype=object,
            ),
        })
        result = inspect_with_frame(frame)
        matrix = result["matrices"]["COG"]
        numeric = matrix["numeric_validation"]

        self.assertFalse(numeric["valid"])
        self.assertEqual(numeric["non_numeric_values_by_feature"], {"feature-a": 1})
        self.assertEqual(numeric["positive_infinity_values_by_feature"], {"feature-a": 1})
        self.assertEqual(numeric["negative_infinity_values_by_feature"], {"feature-a": 1})
        self.assertEqual(numeric["invalid_values_by_feature"], {"feature-a": 3})
        self.assertEqual(matrix["missing_values"]["by_column"]["feature-a"], 4)
        self.assertEqual(numeric["invalid_value_count"], 3)

    def test_missing_numeric_values_are_separate_and_invalidate_numeric_data(self):
        frame = pd.DataFrame({
            "isolate": ["i1", "i2"],
            "feature-a": [1, np.nan],
        })
        result = inspect_with_frame(frame)
        matrix = result["matrices"]["COG"]

        self.assertFalse(matrix["numeric_validation"]["valid"])
        self.assertEqual(matrix["numeric_validation"]["invalid_values_by_feature"], {})
        self.assertEqual(matrix["missing_values"]["total"], 1)
        self.assertEqual(matrix["missing_values"]["by_column"], {"feature-a": 1})

    def test_missing_matrix_does_not_prevent_inspecting_the_others(self):
        missing_path = inspector.MATRICES[2][1]
        calls = []

        def read_csv(relative_path):
            calls.append(relative_path)
            if relative_path == missing_path:
                raise RuntimeError("Missing input file: " + relative_path)
            return valid_frame()

        with patch.object(inspector, "_read_csv", side_effect=read_csv):
            result = inspector.inspect_matrix()

        self.assertEqual(calls, [path for _, path in inspector.MATRICES])
        self.assertEqual(len(result["matrices"]), 6)
        self.assertIn("Missing input file", result["matrices"]["KEGG"]["error"])
        self.assertEqual(result["matrices"]["COG"]["row_count"], 2)
        self.assertIsNone(result["matrices"]["COG"]["error"])
        self.assertEqual(result["status"], "validation_failed")

    def test_malformed_matrix_is_reported_without_stopping_inspection(self):
        malformed_path = inspector.MATRICES[0][1]
        with patch.object(
            inspector,
            "_read_csv",
            side_effect=[
                pd.DataFrame({"feature-a": [0, 1]})
                if path == malformed_path
                else valid_frame()
                for _, path in inspector.MATRICES
            ],
        ):
            result = inspector.inspect_matrix()

        self.assertIn("missing 'isolate' column", result["matrices"]["COG"]["error"])
        self.assertEqual(result["matrices"]["Integrated"]["row_count"], 2)
        self.assertEqual(result["status"], "validation_failed")

    def test_main_writes_valid_json_to_stdout_and_matrix_errors_to_stderr(self):
        failed_path = inspector.MATRICES[0][1]

        def read_csv(relative_path):
            if relative_path == failed_path:
                raise RuntimeError("Missing input file: " + relative_path)
            return valid_frame()

        stdout = StringIO()
        stderr = StringIO()
        with patch.object(inspector, "_read_csv", side_effect=read_csv):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = inspector.main()

        output = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 1)
        self.assertEqual(output["status"], "validation_failed")
        self.assertIn("inspect_matrix COG error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
