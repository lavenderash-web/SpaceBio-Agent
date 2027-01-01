MATRIX_NAMES = (
    "COG",
    "Integrated",
    "KEGG",
    "Modules",
    "Panaroo",
    "Stress",
)

EXPECTED_ROW_COUNT = 63


class DatasetQualityReportError(RuntimeError):
    pass


def _non_negative_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DatasetQualityReportError("Invalid count: " + label)
    return value


def _extract_matrix_result(report_input):
    if not isinstance(report_input, dict):
        raise DatasetQualityReportError(
            "Dataset quality evidence must be a dictionary."
        )

    if report_input.get("tool") == "inspect_matrix":
        result = report_input
    else:
        tool_evidence = report_input.get("tool_evidence")
        if not isinstance(tool_evidence, dict):
            raise DatasetQualityReportError(
                "Missing matrix tool evidence."
            )
        result = tool_evidence.get("spacebio_inspect_matrix")

    if not isinstance(result, dict):
        raise DatasetQualityReportError(
            "Missing spacebio_inspect_matrix result."
        )
    if result.get("tool") != "inspect_matrix":
        raise DatasetQualityReportError("Unexpected matrix tool identity.")
    if result.get("status") not in {"ok", "validation_failed"}:
        raise DatasetQualityReportError(
            "Malformed matrix tool status."
        )
    matrices = result.get("matrices")
    if not isinstance(matrices, dict):
        raise DatasetQualityReportError("Matrix summaries are missing.")

    return result, matrices


def _validate_count_map(value, label):
    if not isinstance(value, dict):
        raise DatasetQualityReportError("Malformed count map: " + label)
    for feature, count in value.items():
        if not isinstance(feature, str):
            raise DatasetQualityReportError("Malformed feature name: " + label)
        _non_negative_int(count, label + "." + feature)


def _validate_valid_matrix(name, matrix):
    required = (
        "path",
        "error",
        "row_count",
        "feature_count",
        "missing_values",
        "missing_isolate_ids",
        "duplicate_isolate_ids",
        "numeric_validation",
    )
    missing = [field for field in required if field not in matrix]
    if missing:
        raise DatasetQualityReportError(
            "Missing required fields for " + name + ": " + ", ".join(missing)
        )

    if matrix["error"] is not None:
        raise DatasetQualityReportError("Invalid matrix error shape: " + name)
    if not isinstance(matrix["path"], str) or not matrix["path"].strip():
        raise DatasetQualityReportError("Invalid matrix path: " + name)

    row_count = _non_negative_int(matrix["row_count"], name + ".row_count")
    if row_count != EXPECTED_ROW_COUNT:
        raise DatasetQualityReportError(
            "Inconsistent row count for "
            + name
            + ": expected "
            + str(EXPECTED_ROW_COUNT)
            + ", got "
            + str(row_count)
        )
    _non_negative_int(matrix["feature_count"], name + ".feature_count")

    missing_values = matrix["missing_values"]
    if not isinstance(missing_values, dict):
        raise DatasetQualityReportError("Malformed missing values: " + name)
    if "total" not in missing_values or "by_column" not in missing_values:
        raise DatasetQualityReportError("Missing missing-values fields: " + name)
    missing_total = _non_negative_int(
        missing_values["total"],
        name + ".missing_values.total",
    )
    _validate_count_map(missing_values["by_column"], name + ".missing_values")
    missing_by_column = missing_values["by_column"]
    missing_sum = sum(missing_by_column.values())
    if missing_total != missing_sum:
        raise DatasetQualityReportError(
            "Missing-value count inconsistency: " + name
        )

    missing_ids = matrix["missing_isolate_ids"]
    if not isinstance(missing_ids, dict):
        raise DatasetQualityReportError("Malformed missing isolate IDs: " + name)
    if "count" not in missing_ids or "rows" not in missing_ids:
        raise DatasetQualityReportError("Missing missing-isolate fields: " + name)
    missing_id_count = _non_negative_int(
        missing_ids["count"],
        name + ".missing_isolate_ids.count",
    )
    if not isinstance(missing_ids["rows"], list):
        raise DatasetQualityReportError("Malformed missing-isolate rows: " + name)
    missing_id_rows = missing_ids["rows"]
    if missing_id_count != len(missing_id_rows):
        raise DatasetQualityReportError(
            "Missing-isolate count inconsistency: " + name
        )
    if len(set(missing_id_rows)) != len(missing_id_rows):
        raise DatasetQualityReportError(
            "Missing-isolate rows contain duplicates: " + name
        )
    for row_index in missing_id_rows:
        if (
            isinstance(row_index, bool)
            or not isinstance(row_index, int)
            or row_index < 0
            or row_index >= row_count
        ):
            raise DatasetQualityReportError(
                "Invalid missing-isolate row index: " + name
            )

    isolate_missing = missing_by_column.get("isolate", 0)
    if isolate_missing != missing_id_count:
        raise DatasetQualityReportError(
            "Missing-isolate consistency mismatch: " + name
        )

    duplicates = matrix["duplicate_isolate_ids"]
    if not isinstance(duplicates, dict):
        raise DatasetQualityReportError("Malformed duplicate isolate IDs: " + name)
    if "count" not in duplicates or "ids" not in duplicates:
        raise DatasetQualityReportError("Missing duplicate-isolate fields: " + name)
    duplicate_count = _non_negative_int(
        duplicates["count"],
        name + ".duplicate_isolate_ids.count",
    )
    if not isinstance(duplicates["ids"], list):
        raise DatasetQualityReportError("Malformed duplicate-isolate IDs: " + name)
    duplicate_ids = duplicates["ids"]
    if any(not isinstance(isolate_id, str) for isolate_id in duplicate_ids):
        raise DatasetQualityReportError(
            "Duplicate isolate IDs must be strings: " + name
        )
    if len(set(duplicate_ids)) != len(duplicate_ids):
        raise DatasetQualityReportError(
            "Duplicate isolate ID list contains duplicates: " + name
        )
    if len(duplicate_ids) != min(duplicate_count, 20):
        raise DatasetQualityReportError(
            "Duplicate isolate ID list length inconsistency: " + name
        )

    numeric = matrix["numeric_validation"]
    if not isinstance(numeric, dict):
        raise DatasetQualityReportError("Malformed numeric validation: " + name)
    numeric_required = (
        "valid",
        "invalid_feature_count",
        "invalid_value_count",
        "invalid_values_by_feature",
        "non_numeric_values_by_feature",
        "positive_infinity_values_by_feature",
        "negative_infinity_values_by_feature",
    )
    missing_numeric = [field for field in numeric_required if field not in numeric]
    if missing_numeric:
        raise DatasetQualityReportError(
            "Missing numeric validation fields for "
            + name
            + ": "
            + ", ".join(missing_numeric)
        )
    if not isinstance(numeric["valid"], bool):
        raise DatasetQualityReportError("Malformed numeric validity: " + name)
    invalid_feature_count = _non_negative_int(
        numeric["invalid_feature_count"],
        name + ".numeric_validation.invalid_feature_count",
    )
    invalid_value_count = _non_negative_int(
        numeric["invalid_value_count"],
        name + ".numeric_validation.invalid_value_count",
    )
    numeric_maps = {}
    for field in (
        "invalid_values_by_feature",
        "non_numeric_values_by_feature",
        "positive_infinity_values_by_feature",
        "negative_infinity_values_by_feature",
    ):
        numeric_maps[field] = numeric[field]
        _validate_count_map(
            numeric[field],
            name + ".numeric_validation." + field,
        )

    invalid_by_feature = numeric_maps["invalid_values_by_feature"]
    non_numeric_by_feature = numeric_maps["non_numeric_values_by_feature"]
    positive_infinity_by_feature = (
        numeric_maps["positive_infinity_values_by_feature"]
    )
    negative_infinity_by_feature = (
        numeric_maps["negative_infinity_values_by_feature"]
    )

    if invalid_feature_count != len(invalid_by_feature):
        raise DatasetQualityReportError(
            "Invalid-feature count inconsistency: " + name
        )
    if invalid_value_count != sum(invalid_by_feature.values()):
        raise DatasetQualityReportError(
            "Invalid-value count inconsistency: " + name
        )

    all_numeric_features = set(invalid_by_feature)
    all_numeric_features.update(non_numeric_by_feature)
    all_numeric_features.update(positive_infinity_by_feature)
    all_numeric_features.update(negative_infinity_by_feature)
    for feature in all_numeric_features:
        expected_invalid = (
            non_numeric_by_feature.get(feature, 0)
            + positive_infinity_by_feature.get(feature, 0)
            + negative_infinity_by_feature.get(feature, 0)
        )
        if invalid_by_feature.get(feature, 0) != expected_invalid:
            raise DatasetQualityReportError(
                "Numeric invalid-value inconsistency: "
                + name
                + "."
                + feature
            )

    missing_feature_value_count = sum(
        count
        for column, count in missing_by_column.items()
        if column != "isolate"
    )
    actual_valid = (
        invalid_value_count == 0
        and missing_feature_value_count == 0
    )
    if numeric["valid"] != actual_valid:
        raise DatasetQualityReportError(
            "Contradictory numeric validation flag: " + name
        )


def generate_dataset_quality_report(report_input):
    tool_result, matrices = _extract_matrix_result(report_input)
    summaries = {}
    missing_matrices = []

    for name in MATRIX_NAMES:
        if name not in matrices:
            missing_matrices.append(name)
            continue

        matrix = matrices[name]
        if not isinstance(matrix, dict):
            raise DatasetQualityReportError("Malformed matrix summary: " + name)

        if matrix.get("error") is not None:
            if not isinstance(matrix["error"], str) or not matrix["error"].strip():
                raise DatasetQualityReportError("Malformed matrix error: " + name)
            if not isinstance(matrix.get("path"), str) or not matrix["path"].strip():
                raise DatasetQualityReportError("Invalid matrix path: " + name)
            summaries[name] = dict(matrix)
            continue

        _validate_valid_matrix(name, matrix)
        summaries[name] = dict(matrix)

    unexpected = sorted(set(matrices) - set(MATRIX_NAMES))
    if unexpected:
        raise DatasetQualityReportError(
            "Unexpected matrices: " + ", ".join(unexpected)
        )

    if missing_matrices or any(
        summary.get("error") is not None
        for summary in summaries.values()
    ):
        status = "incomplete"
    elif any(
        summary["missing_values"]["total"] > 0
        or summary["missing_isolate_ids"]["count"] > 0
        or summary["duplicate_isolate_ids"]["count"] > 0
        or summary["numeric_validation"]["valid"] is not True
        for summary in summaries.values()
    ):
        status = "validation_failed"
    else:
        status = "passed"

    return {
        "status": status,
        "overall_status": status,
        "matrices": summaries,
        "matrix_summaries": summaries,
        "missing_matrices": missing_matrices,
        "tool_status": tool_result["status"],
    }


def build_dataset_quality_report(report_input):
    return generate_dataset_quality_report(report_input)
