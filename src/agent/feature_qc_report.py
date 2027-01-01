
MATRIX_NAMES = (
    "COG",
    "Integrated",
    "KEGG",
    "Modules",
    "Panaroo",
    "Stress",
)

MAX_NUMERIC_EXAMPLES = 10


class FeatureQCReportError(RuntimeError):
    pass


def _count(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise FeatureQCReportError("Invalid count: " + label)
    return value


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FeatureQCReportError("Invalid number: " + label)
    if value != value or value in (float("inf"), float("-inf")):
        raise FeatureQCReportError("Non-finite number: " + label)
    return float(value)


def _count_map(value, label):
    if not isinstance(value, dict):
        raise FeatureQCReportError("Invalid count map: " + label)
    for key, number in value.items():
        if not isinstance(key, str):
            raise FeatureQCReportError("Invalid map key: " + label)
        _count(number, label + "." + key)


def _validate_numeric_examples(items, count, truncated, label, count_keys=False):
    _count_map(items, label)
    if not isinstance(truncated, bool):
        raise FeatureQCReportError("Invalid truncation flag: " + label)

    example_count = len(items) if count_keys else sum(items.values())
    if truncated:
        if len(items) > MAX_NUMERIC_EXAMPLES or count <= example_count:
            raise FeatureQCReportError(
                "Inconsistent truncated examples: " + label
            )
    elif count != example_count:
        raise FeatureQCReportError(
            "Example count mismatch: " + label
        )


def _validate_examples(items, count, truncated, label):
    if not isinstance(items, list):
        raise FeatureQCReportError("Invalid examples: " + label)
    if not isinstance(truncated, bool):
        raise FeatureQCReportError("Invalid truncation flag: " + label)
    if len(items) > count:
        raise FeatureQCReportError("Examples exceed count: " + label)
    if truncated != (count > len(items)):
        raise FeatureQCReportError("Inconsistent truncation flag: " + label)


def _validate_matrix(name, matrix):
    if not isinstance(matrix, dict):
        raise FeatureQCReportError("Malformed matrix: " + name)

    if matrix.get("error") is not None:
        error = matrix["error"]
        if not isinstance(error, str) or not error.strip():
            raise FeatureQCReportError("Malformed error: " + name)
        if not isinstance(matrix.get("path"), str):
            raise FeatureQCReportError("Missing error path: " + name)
        return {"matrix": name, "status": "error", "error": error}

    required = (
        "path", "isolate_count", "feature_count", "data_types",
        "missing_values", "missing_values_by_feature",
        "missing_values_by_feature_truncated",
        "missing_values_by_column",
        "missing_values_by_column_truncated",
        "nan_values_by_feature", "nan_values_by_feature_truncated",
        "isolate_validation", "numeric_validation",
        "prevalence", "prevalence_feature_count", "prevalence_truncated",
        "prevalence_distribution", "prevalence_distribution_count",
        "prevalence_distribution_truncated", "prevalence_definition",
        "rare_features", "common_features", "identical_feature_patterns",
    )
    missing = [key for key in required if key not in matrix]
    if missing:
        raise FeatureQCReportError(
            "Missing fields for " + name + ": " + ", ".join(missing)
        )

    if not isinstance(matrix["path"], str) or not matrix["path"]:
        raise FeatureQCReportError("Invalid path: " + name)

    isolates = _count(matrix["isolate_count"], name + ".isolate_count")
    features = _count(matrix["feature_count"], name + ".feature_count")
    if isolates == 0:
        raise FeatureQCReportError("Zero isolates: " + name)

    if not isinstance(matrix["data_types"], dict):
        raise FeatureQCReportError("Invalid data types: " + name)
    for dtype, number in matrix["data_types"].items():
        if not isinstance(dtype, str):
            raise FeatureQCReportError("Invalid dtype key: " + name)
        _count(number, name + ".data_types." + dtype)

    missing_total = _count(matrix["missing_values"], name + ".missing_values")
    for field in (
        "missing_values_by_feature",
        "missing_values_by_column",
        "nan_values_by_feature",
    ):
        _count_map(matrix[field], name + "." + field)

    for field in (
        "missing_values_by_feature_truncated",
        "missing_values_by_column_truncated",
        "nan_values_by_feature_truncated",
    ):
        if not isinstance(matrix[field], bool):
            raise FeatureQCReportError("Invalid truncation flag: " + name)

    isolate = matrix["isolate_validation"]
    if not isinstance(isolate, dict):
        raise FeatureQCReportError("Invalid isolate validation: " + name)
    for field in ("valid",):
        if not isinstance(isolate.get(field), bool):
            raise FeatureQCReportError("Invalid isolate flag: " + name)

    missing_ids = _count(isolate.get("missing_count"), name + ".missing_count")
    duplicate_ids = _count(
        isolate.get("duplicate_count"), name + ".duplicate_count"
    )
    _validate_examples(
        isolate.get("missing_rows"),
        missing_ids,
        isolate.get("missing_rows_truncated"),
        name + ".missing_rows",
    )
    _validate_examples(
        isolate.get("duplicate_ids"),
        duplicate_ids,
        isolate.get("duplicate_ids_truncated"),
        name + ".duplicate_ids",
    )

    numeric = matrix["numeric_validation"]
    if not isinstance(numeric, dict):
        raise FeatureQCReportError("Invalid numeric validation: " + name)
    if not isinstance(numeric.get("valid"), bool):
        raise FeatureQCReportError("Invalid numeric validity: " + name)

    numeric_examples = (
        ("invalid_feature_count", "invalid_values_by_feature", True),
        ("invalid_value_count", "invalid_values_by_feature", False),
        ("non_numeric_value_count", "non_numeric_values_by_feature", False),
        (
            "positive_infinity_value_count",
            "positive_infinity_values_by_feature",
            False,
        ),
        (
            "negative_infinity_value_count",
            "negative_infinity_values_by_feature",
            False,
        ),
    )
    numeric_counts = {}
    for count_field, examples_field, count_keys in numeric_examples:
        count = _count(
            numeric.get(count_field),
            name + ".numeric_validation." + count_field,
        )
        examples = numeric.get(examples_field)
        truncated_field = examples_field + "_truncated"
        _validate_numeric_examples(
            examples,
            count,
            numeric.get(truncated_field),
            name + ".numeric_validation." + examples_field,
            count_keys=count_keys,
        )
        numeric_counts[count_field] = count

    missing_feature_values = (
        matrix["missing_values"] > isolate.get("missing_count", 0)
        or bool(matrix["missing_values_by_feature"])
        or matrix["missing_values_by_feature_truncated"]
    )
    numeric_should_be_valid = (
        numeric_counts["invalid_value_count"] == 0
        and not missing_feature_values
    )
    if numeric["valid"] != numeric_should_be_valid:
        raise FeatureQCReportError(
            "Contradictory numeric validity: " + name
        )

    prevalence_count = _count(
        matrix["prevalence_feature_count"], name + ".prevalence_feature_count"
    )
    if prevalence_count != features:
        raise FeatureQCReportError(
            "Feature/prevalence count mismatch: " + name
        )
    if not isinstance(matrix["prevalence"], dict):
        raise FeatureQCReportError("Invalid prevalence map: " + name)
    _validate_examples(
        list(matrix["prevalence"].items()),
        prevalence_count,
        matrix["prevalence_truncated"],
        name + ".prevalence",
    )
    for feature, value in matrix["prevalence"].items():
        if not isinstance(feature, str):
            raise FeatureQCReportError("Invalid prevalence feature: " + name)
        prevalence = _number(value, name + ".prevalence." + feature)
        if not 0 <= prevalence <= 1:
            raise FeatureQCReportError("Prevalence outside 0..1: " + name)

    distribution_count = _count(
        matrix["prevalence_distribution_count"],
        name + ".prevalence_distribution_count",
    )
    if not isinstance(matrix["prevalence_distribution"], dict):
        raise FeatureQCReportError(
            "Invalid prevalence distribution: " + name
        )
    _validate_examples(
        list(matrix["prevalence_distribution"].items()),
        distribution_count,
        matrix["prevalence_distribution_truncated"],
        name + ".prevalence_distribution",
    )
    _count_map(matrix["prevalence_distribution"], name + ".prevalence_distribution")

    if not isinstance(matrix["prevalence_definition"], str):
        raise FeatureQCReportError("Invalid prevalence definition: " + name)

    feature_groups = {}
    for label, expected_threshold in (
        ("rare_features", 0.10),
        ("common_features", 0.90),
    ):
        group = matrix[label]
        if not isinstance(group, dict):
            raise FeatureQCReportError("Invalid feature group: " + name)
        threshold = _number(group.get("threshold"), name + "." + label)
        if threshold != expected_threshold or group.get("inclusive") is not True:
            raise FeatureQCReportError("Unexpected threshold: " + name)
        group_count = _count(group.get("count"), name + "." + label + ".count")
        _validate_examples(
            group.get("features"),
            group_count,
            group.get("truncated"),
            name + "." + label,
        )
        if not all(isinstance(item, str) for item in group["features"]):
            raise FeatureQCReportError("Invalid feature names: " + name)
        feature_groups[label] = {
            "count": group_count,
            "threshold": threshold,
            "examples": group["features"],
            "truncated": group["truncated"],
        }

    patterns = matrix["identical_feature_patterns"]
    if not isinstance(patterns, dict):
        raise FeatureQCReportError("Invalid pattern summary: " + name)
    pattern_count = _count(
        patterns.get("pattern_count"), name + ".pattern_count"
    )
    pattern_list = patterns.get("patterns")
    _validate_examples(
        pattern_list,
        pattern_count,
        patterns.get("patterns_truncated"),
        name + ".patterns",
    )

    pattern_examples = []
    for group in pattern_list:
        if not isinstance(group, dict):
            raise FeatureQCReportError("Malformed pattern group: " + name)
        representative = group.get("representative")
        if not isinstance(representative, str):
            raise FeatureQCReportError("Invalid pattern representative: " + name)
        group_size = _count(group.get("feature_count"), name + ".pattern_size")
        members = group.get("features")
        if not isinstance(members, list) or not members:
            raise FeatureQCReportError("Invalid pattern members: " + name)
        if not all(isinstance(item, str) for item in members):
            raise FeatureQCReportError("Invalid pattern feature name: " + name)
        _validate_examples(
            members,
            group_size,
            group.get("features_truncated"),
            name + ".pattern_features",
        )
        pattern_examples.append({
            "representative": representative,
            "feature_count": group_size,
            "features": members,
            "features_truncated": group["features_truncated"],
        })

    quality_failed = (
        missing_total > 0
        or missing_ids > 0
        or duplicate_ids > 0
        or isolate["valid"] is not True
        or numeric["valid"] is not True
    )

    return {
        "matrix": name,
        "status": "validation_failed" if quality_failed else "passed",
        "isolate_count": isolates,
        "feature_count": features,
        "missing_values": missing_total,
        "missing_isolate_ids": missing_ids,
        "duplicate_isolate_ids": duplicate_ids,
        "numeric_validation": numeric["valid"],
        "rare_features": feature_groups["rare_features"],
        "common_features": feature_groups["common_features"],
        "identical_pattern_group_count": pattern_count,
        "identical_pattern_examples": pattern_examples,
        "patterns_truncated": patterns["patterns_truncated"],
        "prevalence_definition": matrix["prevalence_definition"],
    }


def generate_feature_qc_report(report_input):
    if not isinstance(report_input, dict):
        raise FeatureQCReportError("Feature-QC evidence must be a dictionary.")

    if report_input.get("tool") == "inspect_feature_qc":
        result = report_input
    else:
        evidence = report_input.get("tool_evidence")
        if not isinstance(evidence, dict):
            raise FeatureQCReportError("Missing feature-QC tool evidence.")
        result = evidence.get("spacebio_inspect_feature_qc")

    if not isinstance(result, dict):
        raise FeatureQCReportError("Missing inspect_feature_qc result.")
    if result.get("tool") != "inspect_feature_qc":
        raise FeatureQCReportError("Unexpected feature-QC tool identity.")
    if result.get("status") not in {"ok", "validation_failed"}:
        raise FeatureQCReportError("Malformed feature-QC tool status.")

    matrices = result.get("matrices")
    if not isinstance(matrices, dict):
        raise FeatureQCReportError("Feature-QC matrices are missing.")

    unexpected = sorted(set(matrices) - set(MATRIX_NAMES))
    if unexpected:
        raise FeatureQCReportError(
            "Unexpected matrices: " + ", ".join(unexpected)
        )

    reports = {}
    missing = []
    cohort_sizes = {}
    for name in MATRIX_NAMES:
        if name not in matrices:
            missing.append(name)
            continue
        reports[name] = _validate_matrix(name, matrices[name])
        if matrices[name].get("error") is None:
            cohort_sizes[name] = matrices[name]["isolate_count"]

    if len(set(cohort_sizes.values())) > 1:
        raise FeatureQCReportError(
            "Matrices represent inconsistent isolate cohorts."
        )

    if missing or any(item["status"] == "error" for item in reports.values()):
        status = "incomplete"
    elif any(item["status"] == "validation_failed" for item in reports.values()):
        status = "validation_failed"
    elif result["status"] != "ok":
        status = "validation_failed"
    else:
        status = "passed"

    return {
        "status": status,
        "overall_status": status,
        "matrices": reports,
        "missing_matrices": missing,
        "tool_status": result["status"],
        "scientific_caveats": [
            "Prevalence is the proportion of finite numeric values greater than zero; it is not pathway completeness or biological activity.",
            "Identical presence patterns do not establish identical biological functions.",
            "Feature and pattern examples may be truncated; counts represent the full reported totals.",
        ],
    }


def build_feature_qc_report(report_input):
    return generate_feature_qc_report(report_input)
