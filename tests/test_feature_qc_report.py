import unittest

from src.agent.feature_qc_report import (
    FeatureQCReportError,
    generate_feature_qc_report,
)


MATRIX_NAMES = (
    "COG",
    "Integrated",
    "KEGG",
    "Modules",
    "Panaroo",
    "Stress",
)


def valid_matrix(isolate_count=63):
    return {
        "path": "data/processed/matrix.csv",
        "error": None,
        "isolate_count": isolate_count,
        "feature_count": 1,
        "data_types": {"int64": isolate_count + 1},
        "missing_values": 0,
        "missing_values_by_feature": {},
        "missing_values_by_feature_truncated": False,
        "missing_values_by_column": {},
        "missing_values_by_column_truncated": False,
        "nan_values_by_feature": {},
        "nan_values_by_feature_truncated": False,
        "isolate_validation": {
            "valid": True,
            "missing_count": 0,
            "missing_rows": [],
            "missing_rows_truncated": False,
            "duplicate_count": 0,
            "duplicate_ids": [],
            "duplicate_ids_truncated": False,
        },
        "numeric_validation": {
            "valid": True,
            "invalid_feature_count": 0,
            "invalid_value_count": 0,
            "invalid_values_by_feature": {},
            "invalid_values_by_feature_truncated": False,
            "non_numeric_value_count": 0,
            "non_numeric_values_by_feature": {},
            "non_numeric_values_by_feature_truncated": False,
            "positive_infinity_value_count": 0,
            "positive_infinity_values_by_feature": {},
            "positive_infinity_values_by_feature_truncated": False,
            "negative_infinity_value_count": 0,
            "negative_infinity_values_by_feature": {},
            "negative_infinity_values_by_feature_truncated": False,
        },
        "prevalence": {"feature-a": 0.5},
        "prevalence_feature_count": 1,
        "prevalence_truncated": False,
        "prevalence_distribution": {"0.5": 1},
        "prevalence_distribution_count": 1,
        "prevalence_distribution_truncated": False,
        "prevalence_definition": "finite numeric values greater than zero",
        "rare_features": {
            "threshold": 0.10,
            "inclusive": True,
            "count": 0,
            "features": [],
            "truncated": False,
        },
        "common_features": {
            "threshold": 0.90,
            "inclusive": True,
            "count": 0,
            "features": [],
            "truncated": False,
        },
        "identical_feature_patterns": {
            "pattern_count": 0,
            "patterns": [],
            "patterns_truncated": False,
        },
    }


def evidence_package(matrices=None, status="ok"):
    if matrices is None:
        matrices = {name: valid_matrix() for name in MATRIX_NAMES}
    return {
        "tool": "inspect_feature_qc",
        "status": status,
        "matrices": matrices,
    }


class TestFeatureQCReport(unittest.TestCase):

    def test_all_six_valid_matrices_pass(self):
        report = generate_feature_qc_report(evidence_package())

        self.assertEqual(report["status"], "passed")
        self.assertEqual(set(report["matrices"]), set(MATRIX_NAMES))
        self.assertEqual(report["matrices"]["COG"]["feature_count"], 1)

    def test_numeric_example_maps_match_full_counts_and_truncation(self):
        mismatched_total = evidence_package()
        numeric = mismatched_total["matrices"]["COG"]["numeric_validation"]
        numeric.update({
            "valid": False,
            "invalid_feature_count": 1,
            "invalid_value_count": 3,
            "invalid_values_by_feature": {"feature-a": 2},
            "non_numeric_value_count": 2,
            "non_numeric_values_by_feature": {"feature-a": 2},
        })

        mismatched_truncation = evidence_package()
        numeric = mismatched_truncation["matrices"]["COG"]["numeric_validation"]
        numeric.update({
            "valid": False,
            "invalid_feature_count": 11,
            "invalid_value_count": 11,
            "invalid_values_by_feature": {
                "feature-%d" % index: 1 for index in range(10)
            },
            "invalid_values_by_feature_truncated": False,
            "non_numeric_value_count": 11,
            "non_numeric_values_by_feature": {
                "feature-%d" % index: 1 for index in range(10)
            },
            "non_numeric_values_by_feature_truncated": False,
        })

        for package in (mismatched_total, mismatched_truncation):
            with self.subTest(package=package):
                with self.assertRaises(FeatureQCReportError):
                    generate_feature_qc_report(package)

    def test_every_numeric_example_map_validates_its_count_and_flag(self):
        fields = (
            (
                "invalid_feature_count",
                "invalid_values_by_feature",
                "invalid_values_by_feature_truncated",
            ),
            (
                "invalid_value_count",
                "invalid_values_by_feature",
                "invalid_values_by_feature_truncated",
            ),
            (
                "non_numeric_value_count",
                "non_numeric_values_by_feature",
                "non_numeric_values_by_feature_truncated",
            ),
            (
                "positive_infinity_value_count",
                "positive_infinity_values_by_feature",
                "positive_infinity_values_by_feature_truncated",
            ),
            (
                "negative_infinity_value_count",
                "negative_infinity_values_by_feature",
                "negative_infinity_values_by_feature_truncated",
            ),
        )

        for count_field, examples_field, truncated_field in fields:
            count_mismatch = evidence_package()
            numeric = count_mismatch["matrices"]["COG"]["numeric_validation"]
            numeric.update({
                "valid": False,
                "invalid_feature_count": 1,
                "invalid_value_count": 1,
                "invalid_values_by_feature": {"feature-a": 1},
                "non_numeric_value_count": 1,
                "non_numeric_values_by_feature": {"feature-a": 1},
            })
            numeric[count_field] += 1

            flag_mismatch = evidence_package()
            numeric = flag_mismatch["matrices"]["COG"]["numeric_validation"]
            numeric[truncated_field] = True

            for package in (count_mismatch, flag_mismatch):
                with self.subTest(
                    count_field=count_field,
                    truncated_field=truncated_field,
                    package=package,
                ):
                    with self.assertRaises(FeatureQCReportError):
                        generate_feature_qc_report(package)

    def test_consistent_truncated_numeric_examples_are_accepted(self):
        package = evidence_package()
        numeric = package["matrices"]["COG"]["numeric_validation"]
        examples = {"feature-%d" % index: 1 for index in range(10)}
        numeric.update({
            "valid": False,
            "invalid_feature_count": 12,
            "invalid_value_count": 12,
            "invalid_values_by_feature": examples,
            "invalid_values_by_feature_truncated": True,
            "non_numeric_value_count": 12,
            "non_numeric_values_by_feature": examples,
            "non_numeric_values_by_feature_truncated": True,
        })

        report = generate_feature_qc_report(package)
        self.assertEqual(report["status"], "validation_failed")

    def test_numeric_validity_must_match_invalid_and_missing_values(self):
        falsely_valid_numeric = evidence_package()
        numeric = falsely_valid_numeric["matrices"]["COG"]["numeric_validation"]
        numeric.update({
            "valid": True,
            "invalid_feature_count": 1,
            "invalid_value_count": 1,
            "invalid_values_by_feature": {"feature-a": 1},
            "invalid_values_by_feature_truncated": False,
            "non_numeric_value_count": 1,
            "non_numeric_values_by_feature": {"feature-a": 1},
            "non_numeric_values_by_feature_truncated": False,
        })

        falsely_valid_missing = evidence_package()
        matrix = falsely_valid_missing["matrices"]["COG"]
        matrix.update({
            "missing_values": 1,
            "missing_values_by_feature": {"feature-a": 1},
            "missing_values_by_column": {"feature-a": 1},
        })

        falsely_invalid_numeric = evidence_package()
        falsely_invalid_numeric["matrices"]["COG"]["numeric_validation"]["valid"] = False

        for package in (
            falsely_valid_numeric,
            falsely_valid_missing,
            falsely_invalid_numeric,
        ):
            with self.subTest(package=package):
                with self.assertRaises(FeatureQCReportError):
                    generate_feature_qc_report(package)

    def test_non_dictionary_prevalence_maps_are_rejected(self):
        for field in ("prevalence", "prevalence_distribution"):
            package = evidence_package()
            package["matrices"]["COG"][field] = ["not", "a", "mapping"]

            with self.subTest(field=field):
                with self.assertRaises(FeatureQCReportError):
                    generate_feature_qc_report(package)

    def test_successfully_read_matrices_must_share_a_cohort_size(self):
        matrices = {name: valid_matrix() for name in MATRIX_NAMES}
        matrices["Stress"] = valid_matrix(isolate_count=62)

        with self.assertRaises(FeatureQCReportError):
            generate_feature_qc_report(evidence_package(matrices))

    def test_legitimate_incomplete_report_checks_available_cohort(self):
        matrices = {name: valid_matrix() for name in MATRIX_NAMES}
        matrices["Stress"] = {
            "path": "data/processed/Stress_Feature_Matrix.csv",
            "error": "Unable to read matrix",
        }

        report = generate_feature_qc_report(
            evidence_package(matrices, status="validation_failed")
        )

        self.assertEqual(report["status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
