import json
import os
import sys

import numpy as np
import pandas as pd


ORIGINAL_PATH = "data/processed/Panaroo_Feature_Matrix.csv"
REDUCED_PATH = "outputs/reports/Panaroo_Unique_Pattern_Matrix.csv"
MAPPING_PATH = "outputs/reports/Panaroo_Feature_Pattern_Mapping.csv"
ROW_CHUNK_SIZE = 1024
FEATURE_CHUNK_SIZE = 64
EXAMPLE_LIMIT = 20


def _read_csv(relative_path):
    full_path = os.path.join(os.getcwd(), relative_path)
    if not os.path.isfile(full_path):
        raise RuntimeError("Missing input file: " + relative_path)
    try:
        return pd.read_csv(full_path)
    except Exception as exc:
        raise RuntimeError("Unable to read %s: %s" % (relative_path, exc))


def _display(value):
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _is_feature_name(value):
    return isinstance(value, str) and bool(value.strip())


def _same_isolate_id(left, right):
    left_missing = pd.isna(left)
    right_missing = pd.isna(right)
    if left_missing or right_missing:
        return bool(left_missing and right_missing)
    return bool(left == right)


def _isolate_id_problems(frame, frame_name):
    isolate_ids = frame["isolate"]
    missing_mask = isolate_ids.isna() | isolate_ids.map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    duplicate_mask = isolate_ids.duplicated(keep=False) & ~missing_mask
    duplicate_ids = isolate_ids[duplicate_mask].drop_duplicates().tolist()
    problems = []
    if missing_mask.any():
        row_indices = np.flatnonzero(missing_mask.to_numpy())
        problems.append({
            "type": "missing_isolate_id",
            "message": "%s matrix contains missing isolate IDs" % frame_name,
            "count": int(len(row_indices)),
            "examples": [
                {"row": int(index), "isolate": None}
                for index in row_indices[:EXAMPLE_LIMIT]
            ],
        })
    if duplicate_ids:
        problems.append({
            "type": "duplicate_isolate_id",
            "message": "%s matrix contains duplicate isolate IDs" % frame_name,
            "count": len(duplicate_ids),
            "examples": [_display(value) for value in duplicate_ids[:EXAMPLE_LIMIT]],
        })
    return problems


def _numeric_validation(frame, features, frame_name):
    invalid_features = set()
    invalid_count = 0
    examples = []

    for start in range(0, len(features), FEATURE_CHUNK_SIZE):
        feature_chunk = features[start:start + FEATURE_CHUNK_SIZE]
        raw_values = frame[feature_chunk]
        numeric_values = raw_values.apply(pd.to_numeric, errors="coerce")
        raw_missing = raw_values.isna().to_numpy()
        numeric_array = numeric_values.to_numpy(dtype="float64", na_value=np.nan)
        numeric_nan = np.isnan(numeric_array)
        non_finite = ~np.isfinite(numeric_array) & ~numeric_nan
        invalid_mask = raw_missing | numeric_nan | non_finite

        if not invalid_mask.any():
            continue
        invalid_count += int(invalid_mask.sum())
        invalid_columns = np.flatnonzero(invalid_mask.any(axis=0))
        invalid_features.update(feature_chunk[index] for index in invalid_columns)

        for row_index in range(invalid_mask.shape[0]):
            for column_index in np.flatnonzero(invalid_mask[row_index]):
                if len(examples) >= EXAMPLE_LIMIT:
                    break
                raw_value = raw_values.iloc[row_index, column_index]
                numeric_value_is_nan = numeric_nan[row_index, column_index]
                if raw_missing[row_index, column_index]:
                    reason = "missing"
                elif numeric_value_is_nan:
                    reason = "non_numeric"
                else:
                    reason = "infinite"
                examples.append({
                    "isolate": _display(frame["isolate"].iloc[row_index]),
                    "feature": feature_chunk[column_index],
                    "value": _display(raw_value),
                    "reason": reason,
                })
            if len(examples) >= EXAMPLE_LIMIT:
                break

    problems = []
    if invalid_count:
        problems.append({
            "type": "invalid_%s_feature_values" % frame_name,
            "message": "%s feature columns contain missing, non-numeric, or non-finite values" % frame_name,
            "count": invalid_count,
            "invalid_feature_count": len(invalid_features),
            "examples": examples,
        })
    return invalid_features, problems


def _parse_representative_flag(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1"):
            return True
        if normalized in ("false", "0"):
            return False
    return None


def _compare_patterns(original, reduced, features_by_representative,
                      original_features, reduced_features, invalid_original,
                      invalid_reduced):
    original_indices = {feature: original.columns.get_loc(feature) for feature in original_features}
    reduced_indices = {feature: reduced.columns.get_loc(feature) for feature in reduced_features}
    mismatch_count = 0
    examples = []

    for representative, mapped_features in features_by_representative.items():
        if representative not in reduced_indices or representative in invalid_reduced:
            continue
        comparable = [
            feature for feature in mapped_features
            if feature not in invalid_original
        ]
        for feature_start in range(0, len(comparable), FEATURE_CHUNK_SIZE):
            feature_chunk = comparable[feature_start:feature_start + FEATURE_CHUNK_SIZE]
            mismatched = np.zeros(len(feature_chunk), dtype=bool)
            original_columns = [original_indices[feature] for feature in feature_chunk]
            reduced_column = reduced_indices[representative]

            row_count = min(len(original), len(reduced))
            for row_start in range(0, row_count, ROW_CHUNK_SIZE):
                row_end = min(row_start + ROW_CHUNK_SIZE, row_count)
                original_values = original.iloc[
                    row_start:row_end, original_columns
                ].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
                representative_values = pd.to_numeric(
                    reduced.iloc[row_start:row_end, reduced_column],
                    errors="coerce",
                ).to_numpy(dtype="float64")
                mismatched |= np.any(
                    original_values != representative_values[:, None], axis=0
                )

            mismatch_count += int(mismatched.sum())
            for index in np.flatnonzero(mismatched):
                if len(examples) >= EXAMPLE_LIMIT:
                    break
                examples.append({
                    "original_feature": feature_chunk[index],
                    "representative_feature": representative,
                })

    return mismatch_count, examples


def validate_panaroo_reduction():
    original = _read_csv(ORIGINAL_PATH)
    reduced = _read_csv(REDUCED_PATH)
    mapping = _read_csv(MAPPING_PATH)

    duplicate_column_mismatches = []
    for frame_name, frame in (("original", original), ("reduced", reduced)):
        duplicate_columns = frame.columns[
            frame.columns.duplicated(keep=False)
        ].unique().tolist()
        if duplicate_columns:
            duplicate_column_mismatches.append({
                "type": "duplicate_matrix_columns",
                "message": "%s matrix contains duplicate column names" % frame_name,
                "matrix": frame_name,
                "count": len(duplicate_columns),
                "columns": [str(column) for column in duplicate_columns],
                "examples": [str(column) for column in duplicate_columns[:EXAMPLE_LIMIT]],
            })
    if duplicate_column_mismatches:
        return {
            "tool": "validate_panaroo_reduction",
            "status": "validation_failed",
            "validation_status": "invalid",
            "original_feature_count": sum(
                column != "isolate" for column in original.columns
            ),
            "reduced_pattern_count": sum(
                column != "isolate" for column in reduced.columns
            ),
            "isolate_count": len(original),
            "isolate_order_matches": None,
            "mapping_unique": None,
            "mapping_complete": None,
            "pattern_mismatch_count": None,
            "pattern_comparison": {
                "status": "skipped",
                "reason": "duplicate_matrix_columns",
            },
            "mismatch_count": len(duplicate_column_mismatches),
            "mismatches": duplicate_column_mismatches,
        }

    for frame_name, frame in (("original", original), ("reduced", reduced)):
        if "isolate" not in frame.columns:
            raise RuntimeError("Malformed %s matrix: missing 'isolate' column" % frame_name)
    required_mapping = {"original_feature", "representative_feature", "is_representative"}
    missing_mapping = sorted(required_mapping.difference(mapping.columns))
    if missing_mapping:
        raise RuntimeError("Malformed mapping: missing columns %s" % ", ".join(missing_mapping))

    mismatches = []
    original_features = [name for name in original.columns if name != "isolate"]
    reduced_features = [name for name in reduced.columns if name != "isolate"]
    original_feature_set = set(original_features)
    reduced_feature_set = set(reduced_features)

    original_id_problems = _isolate_id_problems(original, "original")
    reduced_id_problems = _isolate_id_problems(reduced, "reduced")
    mismatches.extend(original_id_problems)
    mismatches.extend(reduced_id_problems)

    isolate_matches = [
        _same_isolate_id(left, right)
        for left, right in zip(original["isolate"], reduced["isolate"])
    ]
    isolate_order_matches = len(original) == len(reduced) and all(isolate_matches)
    if not isolate_order_matches:
        order_examples = []
        for index, (original_id, reduced_id, matches) in enumerate(
            zip(original["isolate"], reduced["isolate"], isolate_matches)
        ):
            if not matches:
                order_examples.append({
                    "row": index,
                    "original_isolate": _display(original_id),
                    "reduced_isolate": _display(reduced_id),
                })
                if len(order_examples) >= EXAMPLE_LIMIT:
                    break
        mismatches.append({
            "type": "isolate_order",
            "message": "Original and reduced isolate orders differ",
            "count": sum(not matches for matches in isolate_matches)
            + abs(len(original) - len(reduced)),
            "examples": order_examples,
        })

    mapping_rows = mapping["original_feature"]
    valid_mapping_values = mapping_rows.map(_is_feature_name)
    known_mapping_rows = valid_mapping_values & mapping_rows.map(
        lambda value: _is_feature_name(value) and value in original_feature_set
    )
    unknown_mapping_rows = ~known_mapping_rows
    invalid_mapping_values = ~valid_mapping_values
    if invalid_mapping_values.any():
        mismatches.append({
            "type": "invalid_mapping_feature_value",
            "message": "Mapping original_feature values must be non-empty feature names",
            "count": int(invalid_mapping_values.sum()),
            "examples": [
                {
                    "row": int(index),
                    "original_feature": _display(mapping_rows.iloc[index]),
                }
                for index in np.flatnonzero(invalid_mapping_values.to_numpy())[:EXAMPLE_LIMIT]
            ],
        })
    if unknown_mapping_rows.any():
        mismatches.append({
            "type": "unknown_mapping_feature",
            "message": "Mapping rows refer to features absent from the original matrix",
            "count": int(unknown_mapping_rows.sum()),
            "examples": [
                {
                    "row": int(index),
                    "original_feature": _display(mapping_rows.iloc[index]),
                }
                for index in np.flatnonzero(unknown_mapping_rows.to_numpy())[:EXAMPLE_LIMIT]
            ],
        })

    mapping_counts = {}
    for feature in mapping_rows[known_mapping_rows]:
        mapping_counts[feature] = mapping_counts.get(feature, 0) + 1
    duplicate_mapping_features = [
        feature for feature, count in mapping_counts.items() if count > 1
    ]
    missing_mappings = [
        feature for feature in original_features if mapping_counts.get(feature, 0) == 0
    ]
    mapping_unique = not bool(duplicate_mapping_features) and not bool(unknown_mapping_rows.any())
    mapping_complete = not missing_mappings and not bool(duplicate_mapping_features)
    if duplicate_mapping_features:
        mismatches.append({
            "type": "duplicate_mapping",
            "message": "Original features must have exactly one mapping row",
            "count": len(duplicate_mapping_features),
            "examples": [_display(feature) for feature in duplicate_mapping_features[:EXAMPLE_LIMIT]],
        })
    if missing_mappings:
        mismatches.append({
            "type": "missing_mapping",
            "message": "Original features have no mapping row",
            "count": len(missing_mappings),
            "examples": [_display(feature) for feature in missing_mappings[:EXAMPLE_LIMIT]],
        })

    representative_values = mapping["representative_feature"]
    valid_representative_values = representative_values.map(_is_feature_name)
    invalid_representative_values = ~valid_representative_values
    if invalid_representative_values.any():
        mismatches.append({
            "type": "invalid_representative_feature_value",
            "message": "Mapping representative_feature values must be non-empty feature names",
            "count": int(invalid_representative_values.sum()),
            "examples": [
                {
                    "row": int(index),
                    "representative_feature": _display(representative_values.iloc[index]),
                }
                for index in np.flatnonzero(invalid_representative_values.to_numpy())[:EXAMPLE_LIMIT]
            ],
        })
    invalid_targets = ~representative_values.map(
        lambda value: _is_feature_name(value) and value in reduced_feature_set
    )
    if invalid_targets.any():
        mismatches.append({
            "type": "representative_missing_from_reduced",
            "message": "Mapping representative features must exist in the reduced matrix",
            "count": int(invalid_targets.sum()),
            "examples": [
                {
                    "row": int(index),
                    "representative_feature": _display(representative_values.iloc[index]),
                }
                for index in np.flatnonzero(invalid_targets.to_numpy())[:EXAMPLE_LIMIT]
            ],
        })
    mapped_representatives = set(
        representative_values[valid_representative_values]
    )
    unmapped_reduced_features = [
        feature for feature in reduced_features if feature not in mapped_representatives
    ]
    if unmapped_reduced_features:
        mismatches.append({
            "type": "unmapped_reduced_feature",
            "message": "Reduced matrix features must be represented in the mapping",
            "count": len(unmapped_reduced_features),
            "examples": [_display(feature) for feature in unmapped_reduced_features[:EXAMPLE_LIMIT]],
        })

    parsed_flags = mapping["is_representative"].map(_parse_representative_flag)
    invalid_flags = parsed_flags.isna()
    if invalid_flags.any():
        mismatches.append({
            "type": "invalid_representative_flag",
            "message": "is_representative values must be boolean or 0/1",
            "count": int(invalid_flags.sum()),
            "examples": [
                {
                    "row": int(index),
                    "value": _display(mapping["is_representative"].iloc[index]),
                }
                for index in np.flatnonzero(invalid_flags.to_numpy())[:EXAMPLE_LIMIT]
            ],
        })

    representative_rows = parsed_flags.fillna(False)
    true_rows = mapping.loc[representative_rows]
    self_mapping = pd.Series(
        [
            _is_feature_name(feature)
            and _is_feature_name(representative)
            and feature == representative
            for feature, representative in zip(
                true_rows["original_feature"],
                true_rows["representative_feature"],
            )
        ],
        index=true_rows.index,
        dtype=bool,
    )
    invalid_self_mapping = ~self_mapping
    if invalid_self_mapping.any():
        mismatches.append({
            "type": "representative_not_self_mapped",
            "message": "Representative rows must map an original feature to itself",
            "count": int(invalid_self_mapping.sum()),
            "examples": [
                {
                    "row": int(index),
                    "original_feature": _display(true_rows.loc[index, "original_feature"]),
                    "representative_feature": _display(true_rows.loc[index, "representative_feature"]),
                }
                for index in true_rows.index[invalid_self_mapping][:EXAMPLE_LIMIT]
            ],
        })

    representative_counts = {}
    representatives_to_check = (
        set(representative_values[valid_representative_values])
        | reduced_feature_set
    )
    for representative in representatives_to_check:
        rows_for_representative = representative_values.map(
            lambda value: _is_feature_name(value) and value == representative
        )
        true_count = int((representative_rows & rows_for_representative).sum())
        if true_count != 1:
            representative_counts[representative] = true_count
    if representative_counts:
        mismatches.append({
            "type": "representative_row_count",
            "message": "Each representative_feature must have exactly one representative row",
            "count": len(representative_counts),
            "examples": [
                {
                    "representative_feature": _display(feature),
                    "representative_row_count": count,
                }
                for feature, count in list(representative_counts.items())[:EXAMPLE_LIMIT]
            ],
        })

    invalid_original, original_numeric_problems = _numeric_validation(
        original, original_features, "original"
    )
    invalid_reduced, reduced_numeric_problems = _numeric_validation(
        reduced, reduced_features, "reduced"
    )
    mismatches.extend(original_numeric_problems)
    mismatches.extend(reduced_numeric_problems)

    features_by_representative = {}
    for feature, representative in zip(mapping_rows, representative_values):
        if (
            _is_feature_name(feature)
            and feature in original_feature_set
            and _is_feature_name(representative)
            and representative in reduced_feature_set
            and mapping_counts.get(feature, 0) == 1
        ):
            features_by_representative.setdefault(representative, []).append(feature)

    if isolate_order_matches:
        exact_mismatch_count, exact_mismatch_examples = _compare_patterns(
            original,
            reduced,
            features_by_representative,
            original_features,
            reduced_features,
            invalid_original,
            invalid_reduced,
        )
        pattern_comparison = {"status": "compared", "reason": None}
    else:
        exact_mismatch_count = None
        exact_mismatch_examples = []
        pattern_comparison = {
            "status": "skipped",
            "reason": "isolate_order_mismatch",
        }
    if exact_mismatch_count:
        mismatches.append({
            "type": "pattern_mismatch",
            "message": "Original feature patterns differ from their mapped representatives",
            "count": exact_mismatch_count,
            "examples": exact_mismatch_examples,
        })

    status_valid = not mismatches
    return {
        "tool": "validate_panaroo_reduction",
        "status": "ok" if status_valid else "validation_failed",
        "validation_status": "valid" if status_valid else "invalid",
        "original_feature_count": len(original_features),
        "reduced_pattern_count": len(reduced_features),
        "isolate_count": len(original),
        "isolate_order_matches": isolate_order_matches,
        "mapping_unique": mapping_unique,
        "mapping_complete": mapping_complete,
        "pattern_mismatch_count": exact_mismatch_count,
        "pattern_comparison": pattern_comparison,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def main():
    try:
        result = validate_panaroo_reduction()
        print(json.dumps(result, allow_nan=False))
        return 0 if result["validation_status"] == "valid" else 1
    except Exception as exc:
        print("validate_panaroo_reduction error: %s" % exc, file=sys.stderr)
        print(json.dumps({"tool": "validate_panaroo_reduction", "status": "error", "error": str(exc)}, allow_nan=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
