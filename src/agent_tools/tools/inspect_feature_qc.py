import json
import os
import sys

import numpy as np
import pandas as pd


ALLOWLIST = {
    "COG": "data/processed/COG_Feature_Matrix.csv",
    "KEGG": "data/processed/KEGG_Feature_Matrix.csv",
    "Stress": "data/processed/Stress_Feature_Matrix.csv",
    "Modules": "data/processed/Modules_Feature_Matrix.csv",
    "Panaroo": "data/processed/Panaroo_Feature_Matrix.csv",
    "Integrated": "data/processed/Integrated_Feature_Matrix.csv",
}
MISSING_THRESHOLD = 0.10
COMMON_THRESHOLD = 0.90
MAX_OUTPUT_EXAMPLES = 10
MAX_ISOLATE_EXAMPLES = 20


def _fail(message):
    raise RuntimeError(message)


def _read_matrix(relative_path):
    full_path = os.path.join(os.getcwd(), relative_path)
    if not os.path.isfile(full_path):
        _fail("Missing input file: " + relative_path)
    try:
        frame = pd.read_csv(full_path)
    except Exception as exc:
        _fail("Unable to read %s: %s" % (relative_path, exc))
    if frame.shape[1] == 0:
        _fail("Malformed matrix: no columns in " + relative_path)
    if "isolate" not in frame.columns:
        _fail("Malformed matrix: missing 'isolate' column in " + relative_path)
    if frame.columns.duplicated().any():
        _fail("Malformed matrix: duplicate column names in " + relative_path)
    return frame


def _is_missing_value(value):
    if isinstance(value, str):
        normalized = value.strip().lower()
        return not normalized or normalized in {"nan", "+nan", "-nan"}
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _is_nan_value(value):
    if isinstance(value, str):
        return value.strip().lower() in {"nan", "+nan", "-nan"}
    return isinstance(value, (float, np.floating)) and np.isnan(value)


def _bounded_mapping(mapping):
    items = list(mapping.items())
    return dict(items[:MAX_OUTPUT_EXAMPLES]), max(
        0, len(items) - MAX_OUTPUT_EXAMPLES
    )


def _pattern_hash_value(value):
    if _is_missing_value(value):
        return ("missing",)
    try:
        hash(value)
    except TypeError:
        return ("unhashable", repr(value))
    return value


def _patterns_equal(left_values, right_values):
    try:
        return np.array_equal(left_values, right_values, equal_nan=True)
    except TypeError:
        for left, right in zip(left_values, right_values):
            left_missing = _is_missing_value(left)
            right_missing = _is_missing_value(right)
            if left_missing or right_missing:
                if left_missing != right_missing:
                    return False
                continue
            try:
                equal = left == right
            except (TypeError, ValueError):
                return False
            if not isinstance(equal, (bool, np.bool_)) or not equal:
                return False
        return len(left_values) == len(right_values)


def _identical_pattern_groups(frame, feature_names):
    """Group exact column patterns using hashes and exact NumPy comparisons."""
    buckets = {}
    for name in feature_names:
        normalized_series = frame[name].map(
            lambda value: np.nan if _is_missing_value(value) else value
        )
        normalized = normalized_series.to_numpy()
        try:
            digest = pd.util.hash_pandas_object(
                normalized_series, index=False
            ).sum()
        except Exception:
            digest = hash(tuple(_pattern_hash_value(value) for value in normalized))
        bucket = buckets.setdefault(int(digest), [])
        matched = False
        for representative, members in bucket:
            other = frame[representative].to_numpy()
            other = np.asarray([
                np.nan if _is_missing_value(value) else value
                for value in other
            ])
            if _patterns_equal(normalized, other):
                members.append(name)
                matched = True
                break
        if not matched:
            bucket.append((name, [name]))

    groups = []
    for bucket in buckets.values():
        for representative, members in bucket:
            if len(members) > 1:
                groups.append({
                    "representative": representative,
                    "feature_count": len(members),
                    "features": members,
                })
    groups.sort(key=lambda item: (-item["feature_count"], item["representative"]))
    return groups


def _inspect_frame(relative_path, frame):
    isolate_ids = frame["isolate"]
    missing_isolate_mask = isolate_ids.map(_is_missing_value)
    missing_isolate_count = int(missing_isolate_mask.sum())
    for row_index, (isolate_id, missing) in enumerate(
        zip(isolate_ids, missing_isolate_mask)
    ):
        if missing:
            continue
        try:
            hash(isolate_id)
        except TypeError as exc:
            raise RuntimeError(
                "Malformed matrix: unhashable isolate ID at row %d" % row_index
            ) from exc
    duplicate_ids = (
        isolate_ids[~missing_isolate_mask].value_counts()
    )
    duplicate_ids = duplicate_ids[duplicate_ids > 1].index.tolist()
    isolate_valid = not missing_isolate_count and not duplicate_ids

    feature_names = [name for name in frame.columns if name != "isolate"]
    prevalence = {}
    rare = []
    common = []
    invalid_by_feature = {}
    non_numeric_by_feature = {}
    positive_infinity_by_feature = {}
    negative_infinity_by_feature = {}
    missing_by_feature = {}
    nan_by_feature = {}
    missing_by_column = {}
    for column in frame.columns:
        missing_count = int(frame[column].map(_is_missing_value).sum())
        if missing_count:
            missing_by_column[str(column)] = missing_count

    isolate_count = len(frame)
    missing_feature_count = 0
    for name in feature_names:
        raw_values = frame[name]
        missing_mask = raw_values.map(_is_missing_value)
        missing_count = int(missing_mask.sum())
        if missing_count:
            missing_by_feature[name] = missing_count
        missing_feature_count += missing_count
        nan_count = int(raw_values.map(_is_nan_value).sum())
        if nan_count:
            nan_by_feature[name] = nan_count

        numeric = pd.to_numeric(raw_values, errors="coerce")
        non_numeric_mask = numeric.isna() & ~missing_mask
        positive_infinity_mask = numeric.eq(np.inf).fillna(False)
        negative_infinity_mask = numeric.eq(-np.inf).fillna(False)
        non_numeric_count = int(non_numeric_mask.sum())
        positive_infinity_count = int(positive_infinity_mask.sum())
        negative_infinity_count = int(negative_infinity_mask.sum())

        if non_numeric_count:
            non_numeric_by_feature[name] = non_numeric_count
        if positive_infinity_count:
            positive_infinity_by_feature[name] = positive_infinity_count
        if negative_infinity_count:
            negative_infinity_by_feature[name] = negative_infinity_count
        invalid_count = (
            non_numeric_count
            + positive_infinity_count
            + negative_infinity_count
        )
        if invalid_count:
            invalid_by_feature[name] = invalid_count

        detected = numeric.replace([np.inf, -np.inf], np.nan).gt(0).fillna(False)
        prevalence[name] = (
            float(detected.sum() / isolate_count) if isolate_count else 0.0
        )
        if prevalence[name] <= MISSING_THRESHOLD:
            rare.append(name)
        if prevalence[name] >= COMMON_THRESHOLD:
            common.append(name)

    invalid_numeric = bool(invalid_by_feature)
    missing_values = sum(missing_by_column.values())
    if not isolate_valid or invalid_numeric or missing_values:
        overall_failed = True
    else:
        overall_failed = False

    identical = _identical_pattern_groups(frame, feature_names)
    missing_feature_examples, missing_feature_omitted = _bounded_mapping(
        missing_by_feature
    )
    missing_column_examples, missing_column_omitted = _bounded_mapping(
        missing_by_column
    )
    nan_feature_examples, nan_feature_omitted = _bounded_mapping(nan_by_feature)
    prevalence_examples, prevalence_omitted = _bounded_mapping(prevalence)
    prevalence_distribution = {}
    for value in prevalence.values():
        key = format(value, ".12g")
        prevalence_distribution[key] = prevalence_distribution.get(key, 0) + 1
    prevalence_distribution = dict(
        sorted(
            prevalence_distribution.items(),
            key=lambda item: float(item[0]),
        )
    )
    prevalence_distribution_examples, prevalence_distribution_omitted = (
        _bounded_mapping(prevalence_distribution)
    )
    rare_examples = rare[:MAX_OUTPUT_EXAMPLES]
    common_examples = common[:MAX_OUTPUT_EXAMPLES]
    pattern_examples = [
        {
            "representative": group["representative"],
            "feature_count": group["feature_count"],
            "features": group["features"][:MAX_OUTPUT_EXAMPLES],
            "features_truncated": (
                len(group["features"]) > MAX_OUTPUT_EXAMPLES
            ),
        }
        for group in identical[:MAX_OUTPUT_EXAMPLES]
    ]
    invalid_examples, invalid_omitted = _bounded_mapping(invalid_by_feature)
    non_numeric_examples, non_numeric_omitted = _bounded_mapping(
        non_numeric_by_feature
    )
    positive_infinity_examples, positive_infinity_omitted = _bounded_mapping(
        positive_infinity_by_feature
    )
    negative_infinity_examples, negative_infinity_omitted = _bounded_mapping(
        negative_infinity_by_feature
    )
    dtype_counts = {
        dtype: int(count)
        for dtype, count in frame.dtypes.astype(str).value_counts().sort_index().items()
    }
    return {
        "path": relative_path,
        "error": None,
        "isolate_count": int(isolate_count),
        "feature_count": len(feature_names),
        "data_types": dtype_counts,
        "missing_values": missing_values,
        "missing_values_by_feature": missing_feature_examples,
        "missing_values_by_feature_truncated": missing_feature_omitted > 0,
        "missing_values_by_column": missing_column_examples,
        "missing_values_by_column_truncated": missing_column_omitted > 0,
        "nan_values_by_feature": nan_feature_examples,
        "nan_values_by_feature_truncated": nan_feature_omitted > 0,
        "isolate_validation": {
            "valid": bool(isolate_valid),
            "missing_count": missing_isolate_count,
            "missing_rows": [
                int(index)
                for index, missing in enumerate(missing_isolate_mask)
                if missing
            ][:MAX_ISOLATE_EXAMPLES],
            "missing_rows_truncated": (
                missing_isolate_count > MAX_ISOLATE_EXAMPLES
            ),
            "duplicate_count": len(duplicate_ids),
            "duplicate_ids": [
                str(value) for value in duplicate_ids[:MAX_ISOLATE_EXAMPLES]
            ],
            "duplicate_ids_truncated": (
                len(duplicate_ids) > MAX_ISOLATE_EXAMPLES
            ),
        },
        "numeric_validation": {
            "valid": not invalid_numeric and missing_feature_count == 0,
            "invalid_feature_count": len(invalid_by_feature),
            "invalid_value_count": sum(invalid_by_feature.values()),
            "invalid_values_by_feature": invalid_examples,
            "invalid_values_by_feature_truncated": invalid_omitted > 0,
            "non_numeric_value_count": sum(non_numeric_by_feature.values()),
            "non_numeric_values_by_feature": non_numeric_examples,
            "non_numeric_values_by_feature_truncated": non_numeric_omitted > 0,
            "positive_infinity_value_count": sum(
                positive_infinity_by_feature.values()
            ),
            "positive_infinity_values_by_feature": positive_infinity_examples,
            "positive_infinity_values_by_feature_truncated": (
                positive_infinity_omitted > 0
            ),
            "negative_infinity_value_count": sum(
                negative_infinity_by_feature.values()
            ),
            "negative_infinity_values_by_feature": negative_infinity_examples,
            "negative_infinity_values_by_feature_truncated": (
                negative_infinity_omitted > 0
            ),
        },
        "prevalence": prevalence_examples,
        "prevalence_feature_count": len(prevalence),
        "prevalence_truncated": prevalence_omitted > 0,
        "prevalence_distribution": prevalence_distribution_examples,
        "prevalence_distribution_count": len(prevalence_distribution),
        "prevalence_distribution_truncated": (
            prevalence_distribution_omitted > 0
        ),
        "prevalence_definition": (
            "finite numeric values greater than zero divided by total isolate count; "
            "missing and invalid values are not detected"
        ),
        "rare_features": {
            "threshold": MISSING_THRESHOLD,
            "inclusive": True,
            "count": len(rare),
            "features": rare_examples,
            "truncated": len(rare) > MAX_OUTPUT_EXAMPLES,
        },
        "common_features": {
            "threshold": COMMON_THRESHOLD,
            "inclusive": True,
            "count": len(common),
            "features": common_examples,
            "truncated": len(common) > MAX_OUTPUT_EXAMPLES,
        },
        "identical_feature_patterns": {
            "pattern_count": len(identical),
            "patterns": pattern_examples,
            "patterns_truncated": len(identical) > MAX_OUTPUT_EXAMPLES,
        },
    }, overall_failed


def inspect_feature_qc():
    results = {}
    overall_failed = False
    for block, relative_path in ALLOWLIST.items():
        try:
            frame = _read_matrix(relative_path)
            matrix_result, matrix_failed = _inspect_frame(
                relative_path, frame
            )
            results[block] = matrix_result
            overall_failed = overall_failed or matrix_failed
        except Exception as exc:
            error = str(exc)
            print("inspect_feature_qc %s error: %s" % (block, error), file=sys.stderr)
            results[block] = {"path": relative_path, "error": error}
            overall_failed = True
    return {
        "tool": "inspect_feature_qc",
        "status": "validation_failed" if overall_failed else "ok",
        "matrices": results,
    }


def main():
    try:
        result = inspect_feature_qc()
        print(json.dumps(result, allow_nan=False))
        return 0 if result["status"] == "ok" else 1
    except Exception as exc:
        print("inspect_feature_qc error: %s" % exc, file=sys.stderr)
        print(json.dumps({"tool": "inspect_feature_qc", "status": "error", "error": str(exc)}, allow_nan=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
