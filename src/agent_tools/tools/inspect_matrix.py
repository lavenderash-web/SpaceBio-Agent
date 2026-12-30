import json
import os
import sys

import pandas as pd


MATRICES = (
    ("COG", "data/processed/COG_Feature_Matrix.csv"),
    ("Integrated", "data/processed/Integrated_Feature_Matrix.csv"),
    ("KEGG", "data/processed/KEGG_Feature_Matrix.csv"),
    ("Modules", "data/processed/Modules_Feature_Matrix.csv"),
    ("Panaroo", "data/processed/Panaroo_Feature_Matrix.csv"),
    ("Stress", "data/processed/Stress_Feature_Matrix.csv"),
)


def _read_csv(relative_path):
    full_path = os.path.join(os.getcwd(), relative_path)
    if not os.path.isfile(full_path):
        raise RuntimeError("Missing input file: " + relative_path)
    try:
        return pd.read_csv(full_path, low_memory=False)
    except Exception as exc:
        raise RuntimeError("Unable to read %s: %s" % (relative_path, exc))


def _blank_or_nan_text(value):
    return isinstance(value, str) and (
        not value.strip() or value.strip().lower() in {"nan", "+nan", "-nan"}
    )


def _inspect_frame(frame, relative_path):
    if frame.columns.duplicated().any():
        raise RuntimeError("Malformed matrix %s: duplicate column names" % relative_path)
    if "isolate" not in frame.columns:
        raise RuntimeError("Malformed matrix %s: missing 'isolate' column" % relative_path)

    isolate_ids = frame["isolate"]
    missing_isolate_mask = isolate_ids.isna() | isolate_ids.map(_blank_or_nan_text)
    missing_isolate_rows = [
        index for index, missing in enumerate(missing_isolate_mask) if missing
    ]
    non_missing_isolates = isolate_ids[~missing_isolate_mask]
    isolate_counts = non_missing_isolates.value_counts()
    duplicate_isolates = isolate_counts[isolate_counts > 1].index.tolist()

    feature_names = [column for column in frame.columns if column != "isolate"]
    non_numeric_by_feature = {}
    positive_infinity_by_feature = {}
    negative_infinity_by_feature = {}
    missing_numeric_by_feature = {}

    for feature in feature_names:
        raw = frame[feature]
        numeric = pd.to_numeric(raw, errors="coerce")
        missing_mask = raw.isna() | raw.map(_blank_or_nan_text)
        non_numeric_mask = numeric.isna() & ~missing_mask
        positive_infinity_mask = numeric.eq(float("inf")).fillna(False)
        negative_infinity_mask = numeric.eq(float("-inf")).fillna(False)

        non_numeric_count = int(non_numeric_mask.sum())
        positive_infinity_count = int(positive_infinity_mask.sum())
        negative_infinity_count = int(negative_infinity_mask.sum())
        missing_count = int(missing_mask.sum())
        if non_numeric_count:
            non_numeric_by_feature[feature] = non_numeric_count
        if positive_infinity_count:
            positive_infinity_by_feature[feature] = positive_infinity_count
        if negative_infinity_count:
            negative_infinity_by_feature[feature] = negative_infinity_count
        if missing_count:
            missing_numeric_by_feature[feature] = missing_count

    invalid_by_feature = {}
    for feature in feature_names:
        invalid_count = (
            non_numeric_by_feature.get(feature, 0)
            + positive_infinity_by_feature.get(feature, 0)
            + negative_infinity_by_feature.get(feature, 0)
        )
        if invalid_count:
            invalid_by_feature[feature] = invalid_count

    missing_by_column = {
        str(column): int(count)
        for column, count in frame.isna().sum().items()
        if int(count) > 0
    }
    for feature, count in missing_numeric_by_feature.items():
        missing_by_column[feature] = count
    if missing_isolate_mask.any():
        missing_by_column["isolate"] = int(missing_isolate_mask.sum())

    dtype_counts = {
        dtype: int(count)
        for dtype, count in frame.dtypes.astype(str).value_counts().sort_index().items()
    }
    isolate_missing_count = int(missing_isolate_mask.sum())
    missing_numeric_count = sum(missing_numeric_by_feature.values())
    missing_value_count = sum(missing_by_column.values())
    numeric_valid = not invalid_by_feature and not missing_numeric_count

    return {
        "path": relative_path,
        "error": None,
        "row_count": int(len(frame)),
        "feature_count": len(feature_names),
        "data_types": dtype_counts,
        "missing_values": {
            "total": missing_value_count,
            "by_column": missing_by_column,
        },
        "missing_isolate_ids": {
            "count": isolate_missing_count,
            "rows": missing_isolate_rows,
        },
        "duplicate_isolate_ids": {
            "count": len(duplicate_isolates),
            "ids": [str(value) for value in duplicate_isolates[:20]],
        },
        "numeric_validation": {
            "valid": bool(numeric_valid),
            "invalid_feature_count": len(invalid_by_feature),
            "invalid_value_count": sum(invalid_by_feature.values()),
            "invalid_values_by_feature": invalid_by_feature,
            "non_numeric_values_by_feature": non_numeric_by_feature,
            "positive_infinity_values_by_feature": positive_infinity_by_feature,
            "negative_infinity_values_by_feature": negative_infinity_by_feature,
        },
        "feature_name_sample": feature_names[:10],
    }


def inspect_matrix():
    matrices = {}
    overall_failed = False
    for name, relative_path in MATRICES:
        try:
            frame = _read_csv(relative_path)
            result = _inspect_frame(frame, relative_path)
            matrices[name] = result
            if (
                result["error"]
                or result["missing_values"]["total"]
                or result["duplicate_isolate_ids"]["count"]
                or not result["numeric_validation"]["valid"]
            ):
                overall_failed = True
        except Exception as exc:
            error = str(exc)
            print("inspect_matrix %s error: %s" % (name, error), file=sys.stderr)
            matrices[name] = {"path": relative_path, "error": error}
            overall_failed = True

    return {
        "tool": "inspect_matrix",
        "status": "validation_failed" if overall_failed else "ok",
        "matrices": matrices,
    }


def main():
    try:
        result = inspect_matrix()
        print(json.dumps(result, allow_nan=False))
        return 0 if result["status"] == "ok" else 1
    except Exception as exc:
        print("inspect_matrix error: %s" % exc, file=sys.stderr)
        print(json.dumps({"tool": "inspect_matrix", "status": "error", "error": str(exc)}, allow_nan=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
