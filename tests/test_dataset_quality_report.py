import unittest

from src.agent.dataset_quality_report import (
    DatasetQualityReportError,
    generate_dataset_quality_report,
)


MATRIX_NAMES = (
    "COG",
    "Integrated",
    "KEGG",
    "Modules",
    "Panaroo",
    "Stress",
)


def valid_matrix(name):
    return {
        "path": "data/processed/" + name + "_Feature_Matrix.csv",
        "error": None,
        "row_count": 63,
        "feature_count": 10,
        "missing_values": {
            "total": 0,
            "by_column": {},
        },
        "missing_isolate_ids": {
            "count": 0,
            "rows": [],
        },
        "duplicate_isolate_ids": {
            "count": 0,
            "ids": [],
        },
        "numeric_validation": {
            "valid": True,
            "invalid_feature_count": 0,
            "invalid_value_count": 0,
            "invalid_values_by_feature": {},
            "non_numeric_values_by_feature": {},
            "positive_infinity_values_by_feature": {},
            "negative_infinity_values_by_feature": {},
        },
    }


def evidence_package(matrices=None):
    if matrices is None:
        matrices = {name: valid_matrix(name) for name in MATRIX_NAMES}

    return {
        "status": "evidence_ready",
        "tool_evidence": {
            "spacebio_inspect_matrix": {
                "tool": "inspect_matrix",
                "status": "ok",
                "matrices": matrices,
            }
        },
    }


class TestDatasetQualityReport(unittest.TestCase):

    def test_all_six_matrices_valid_is_passed(self):
        report = generate_dataset_quality_report(evidence_package())

        self.assertEqual(report["status"], "passed")
        self.assertEqual(set(report["matrices"]), set(MATRIX_NAMES))

        for name in MATRIX_NAMES:
            summary = report["matrices"][name]
            self.assertEqual(summary["row_count"], 63)
            self.assertEqual(summary["feature_count"], 10)
            self.assertEqual(summary["missing_values"]["total"], 0)
            self.assertEqual(summary["missing_isolate_ids"]["count"], 0)
            self.assertEqual(summary["duplicate_isolate_ids"]["count"], 0)
            self.assertTrue(summary["numeric_validation"]["valid"])
            self.assertIsNone(summary["error"])

    def test_missing_values_or_duplicate_ids_is_validation_failed(self):
        missing = evidence_package()
        missing["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]["missing_values"] = {
            "total": 2,
            "by_column": {"feature-a": 2},
        }
        missing["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]["numeric_validation"]["valid"] = False

        duplicate = evidence_package()
        duplicate["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["KEGG"]["duplicate_isolate_ids"] = {
            "count": 1,
            "ids": ["isolate-1"],
        }

        for package in (missing, duplicate):
            report = generate_dataset_quality_report(package)
            self.assertEqual(report["status"], "validation_failed")

    def test_invalid_numeric_values_is_validation_failed(self):
        package = evidence_package()
        numeric = package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["Stress"]["numeric_validation"]
        numeric.update({
            "valid": False,
            "invalid_feature_count": 1,
            "invalid_value_count": 3,
            "invalid_values_by_feature": {"feature-a": 3},
            "non_numeric_values_by_feature": {"feature-a": 1},
            "positive_infinity_values_by_feature": {"feature-a": 1},
            "negative_infinity_values_by_feature": {"feature-a": 1},
        })

        report = generate_dataset_quality_report(package)

        self.assertEqual(report["status"], "validation_failed")
        summary = report["matrices"]["Stress"]
        self.assertEqual(summary["numeric_validation"]["invalid_value_count"], 3)
        self.assertEqual(
            summary["numeric_validation"]["non_numeric_values_by_feature"],
            {"feature-a": 1},
        )
        self.assertEqual(
            summary["numeric_validation"]["positive_infinity_values_by_feature"],
            {"feature-a": 1},
        )
        self.assertEqual(
            summary["numeric_validation"]["negative_infinity_values_by_feature"],
            {"feature-a": 1},
        )

    def test_one_matrix_read_error_is_incomplete(self):
        package = evidence_package()
        package["tool_evidence"]["spacebio_inspect_matrix"]["status"] = "validation_failed"
        package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["KEGG"] = {
            "path": "data/processed/KEGG_Feature_Matrix.csv",
            "error": "Missing input file: data/processed/KEGG_Feature_Matrix.csv",
        }

        report = generate_dataset_quality_report(package)

        self.assertEqual(report["status"], "incomplete")
        self.assertIn("Missing input file", report["matrices"]["KEGG"]["error"])

    def test_missing_matrix_entry_is_incomplete(self):
        matrices = {name: valid_matrix(name) for name in MATRIX_NAMES}
        del matrices["Integrated"]

        report = generate_dataset_quality_report(evidence_package(matrices))

        self.assertEqual(report["status"], "incomplete")
        self.assertIn("Integrated", report["missing_matrices"])

    def test_malformed_tool_output_is_rejected(self):
        packages = (
            None,
            {},
            {"status": "evidence_ready", "tool_evidence": {}},
        )

        for package in packages:
            with self.subTest(package=package):
                with self.assertRaises(DatasetQualityReportError):
                    generate_dataset_quality_report(package)

    def test_missing_required_matrix_fields_are_rejected(self):
        package = evidence_package()
        del package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]["row_count"]

        with self.assertRaises(DatasetQualityReportError):
            generate_dataset_quality_report(package)

    def test_inconsistent_row_count_is_rejected(self):
        for row_count in (62, 64, 0):
            package = evidence_package()
            package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]["row_count"] = row_count

            with self.subTest(row_count=row_count):
                with self.assertRaises(DatasetQualityReportError):
                    generate_dataset_quality_report(package)

    def test_successful_and_error_matrix_paths_must_be_non_empty_strings(self):
        successful = evidence_package()
        successful["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]["path"] = "  "

        errored = evidence_package()
        errored["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["KEGG"] = {
            "path": None,
            "error": "Missing input file",
        }

        for package in (successful, errored):
            with self.subTest(package=package):
                with self.assertRaises(DatasetQualityReportError):
                    generate_dataset_quality_report(package)

    def test_missing_value_total_must_equal_column_sum(self):
        package = evidence_package()
        matrix = package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]
        matrix["missing_values"] = {
            "total": 3,
            "by_column": {"feature-a": 2},
        }
        matrix["numeric_validation"]["valid"] = False

        with self.assertRaises(DatasetQualityReportError):
            generate_dataset_quality_report(package)

    def test_missing_isolate_count_rows_and_indices_must_be_consistent(self):
        variations = (
            {"count": 1, "rows": []},
            {"count": 1, "rows": [True]},
            {"count": 1, "rows": [-1]},
            {"count": 1, "rows": [63]},
            {"count": 2, "rows": [1, 1]},
        )

        for missing_ids in variations:
            package = evidence_package()
            matrix = package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]
            matrix["missing_isolate_ids"] = missing_ids

            with self.subTest(missing_ids=missing_ids):
                with self.assertRaises(DatasetQualityReportError):
                    generate_dataset_quality_report(package)

    def test_duplicate_isolate_consistency_is_validated(self):
        variations = (
            {"count": -1, "ids": []},
            {"count": 1, "ids": []},
            {"count": 1, "ids": ["duplicate", "duplicate"]},
            {"count": 1, "ids": [123]},
            {"count": 21, "ids": ["isolate-%d" % i for i in range(21)]},
        )

        for duplicate_ids in variations:
            package = evidence_package()
            matrix = package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]
            matrix["duplicate_isolate_ids"] = duplicate_ids

            with self.subTest(duplicate_ids=duplicate_ids):
                with self.assertRaises(DatasetQualityReportError):
                    generate_dataset_quality_report(package)

    def test_duplicate_isolate_truncation_is_accepted(self):
        package = evidence_package()
        matrix = package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]
        matrix["duplicate_isolate_ids"] = {
            "count": 21,
            "ids": ["isolate-%d" % i for i in range(20)],
        }

        report = generate_dataset_quality_report(package)
        self.assertEqual(report["status"], "validation_failed")

    def test_numeric_feature_and_value_counts_must_be_consistent(self):
        variations = (
            {"invalid_feature_count": 2, "invalid_value_count": 1},
            {"invalid_feature_count": 1, "invalid_value_count": 2},
            {"invalid_feature_count": 1, "invalid_value_count": 1, "valid": True},
        )

        for numeric_changes in variations:
            package = evidence_package()
            numeric = package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]["numeric_validation"]
            numeric.update({
                "invalid_feature_count": 1,
                "invalid_value_count": 1,
                "invalid_values_by_feature": {"feature-a": 1},
                "non_numeric_values_by_feature": {"feature-a": 1},
                "positive_infinity_values_by_feature": {},
                "negative_infinity_values_by_feature": {},
            })
            numeric.update(numeric_changes)

            with self.subTest(numeric_changes=numeric_changes):
                with self.assertRaises(DatasetQualityReportError):
                    generate_dataset_quality_report(package)

    def test_numeric_feature_components_must_sum_to_invalid_value_count(self):
        package = evidence_package()
        numeric = package["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]["numeric_validation"]
        numeric.update({
            "valid": False,
            "invalid_feature_count": 1,
            "invalid_value_count": 3,
            "invalid_values_by_feature": {"feature-a": 3},
            "non_numeric_values_by_feature": {"feature-a": 1},
            "positive_infinity_values_by_feature": {"feature-a": 1},
            "negative_infinity_values_by_feature": {"feature-a": 0},
        })

        with self.assertRaises(DatasetQualityReportError):
            generate_dataset_quality_report(package)

    def test_numeric_flag_must_match_invalid_and_missing_feature_values(self):
        valid_but_missing = evidence_package()
        matrix = valid_but_missing["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]
        matrix["missing_values"] = {
            "total": 1,
            "by_column": {"feature-a": 1},
        }

        invalid_but_flagged_valid = evidence_package()
        numeric = invalid_but_flagged_valid["tool_evidence"]["spacebio_inspect_matrix"]["matrices"]["COG"]["numeric_validation"]
        numeric.update({
            "valid": True,
            "invalid_feature_count": 1,
            "invalid_value_count": 1,
            "invalid_values_by_feature": {"feature-a": 1},
            "non_numeric_values_by_feature": {"feature-a": 1},
        })

        for package in (valid_but_missing, invalid_but_flagged_valid):
            with self.subTest(package=package):
                with self.assertRaises(DatasetQualityReportError):
                    generate_dataset_quality_report(package)


if __name__ == "__main__":
    unittest.main()
