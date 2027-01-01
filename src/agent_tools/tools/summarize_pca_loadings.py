import json
import math
import os
import sys

import pandas as pd


BLOCKS = ("COG", "KEGG", "Modules", "Stress", "Panaroo")
EXPLAINED_VARIANCE_COLUMNS = (
    "PC",
    "explained_variance",
    "explained_variance_ratio",
    "cumulative_variance",
)
NUMERICAL_TOLERANCE = 1e-8


def _read_csv(relative_path, required_columns=None):
    full_path = os.path.join(os.getcwd(), relative_path)
    if not os.path.isfile(full_path):
        raise RuntimeError("Missing input file: " + relative_path)
    try:
        frame = pd.read_csv(full_path)
    except Exception as exc:
        raise RuntimeError("Unable to read %s: %s" % (relative_path, exc))
    if required_columns:
        missing = [name for name in required_columns if name not in frame.columns]
        if missing:
            raise RuntimeError("Malformed PCA file %s: missing columns %s" % (relative_path, ", ".join(missing)))
    return frame


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _is_missing_value(value):
    if isinstance(value, str):
        normalized = value.strip().lower()
        return not normalized or normalized in {"nan", "+nan", "-nan"}
    try:
        if pd.api.types.is_scalar(value):
            return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
    return False


def _validate_feature_names(frame):
    features = frame["feature"]
    normalized_features = features.map(
        lambda value: value.strip() if isinstance(value, str) else value
    )
    missing_mask = normalized_features.map(_is_missing_value)
    missing_count = int(missing_mask.sum())
    normalized = normalized_features.astype(str)
    duplicate_names = (
        normalized[~missing_mask][normalized[~missing_mask].duplicated(keep=False)]
        .drop_duplicates()
        .tolist()
    )
    problems = []
    if missing_count:
        problems.append("missing or blank feature names: %d" % missing_count)
    if duplicate_names:
        problems.append(
            "duplicate feature names: %s"
            % ", ".join(str(name) for name in duplicate_names[:20])
        )
    if problems:
        raise RuntimeError("Malformed loading matrix: " + "; ".join(problems))
    normalized_frame = frame.copy()
    normalized_frame["feature"] = normalized_features
    return normalized_frame


def _validate_explained_variance(frame, relative_path):
    missing_columns = [
        column for column in EXPLAINED_VARIANCE_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        raise RuntimeError(
            "Malformed explained variance file %s: missing required columns %s"
            % (relative_path, ", ".join(missing_columns))
        )
    normalized_pc = frame["PC"].map(
        lambda value: value.strip() if isinstance(value, str) else value
    )
    missing_pc = normalized_pc.map(_is_missing_value)
    if missing_pc.any():
        raise RuntimeError(
            "Malformed explained variance file %s: missing PC values" % relative_path
        )

    pc_names = normalized_pc.astype(str)
    duplicate_pc = pc_names.duplicated(keep=False)
    if duplicate_pc.any():
        duplicate_names = pc_names[duplicate_pc].drop_duplicates().tolist()
        raise RuntimeError(
            "Malformed explained variance file %s: duplicate PC rows %s"
            % (relative_path, ", ".join(duplicate_names[:20]))
        )
    missing_components = [
        component for component in ("PC1", "PC2") if component not in set(pc_names)
    ]
    if missing_components:
        raise RuntimeError(
            "Malformed explained variance file %s: missing component rows %s"
            % (relative_path, ", ".join(missing_components))
        )

    variance_columns = (
        "explained_variance",
        "explained_variance_ratio",
        "cumulative_variance",
    )
    totals = {
        "non_numeric_count": 0,
        "missing_count": 0,
        "positive_infinity_count": 0,
        "negative_infinity_count": 0,
    }
    by_column = {}
    for column in variance_columns:
        if column not in frame.columns:
            continue
        raw = frame[column]
        numeric = pd.to_numeric(raw, errors="coerce")
        missing = raw.map(_is_missing_value)
        counts = {
            "non_numeric_count": int((numeric.isna() & ~missing).sum()),
            "missing_count": int(missing.sum()),
            "positive_infinity_count": int(
                numeric.eq(float("inf")).fillna(False).sum()
            ),
            "negative_infinity_count": int(
                numeric.eq(float("-inf")).fillna(False).sum()
            ),
        }
        by_column[column] = counts
        for key, count in counts.items():
            totals[key] += count

    validation = {
        "valid": not any(totals.values()),
        **totals,
        "by_column": by_column,
    }
    indexed = frame.assign(PC=pc_names).set_index("PC")
    values = {}
    for component in ("PC1", "PC2"):
        entry = {}
        for column in variance_columns:
            if column in indexed.columns:
                entry[column] = _finite_number(indexed.loc[component, column])
        values[component] = entry

    semantic_invalid = False
    ordered_components = sorted(
        pc_names,
        key=lambda component: (
            int(component[2:])
            if component.startswith("PC") and component[2:].isdigit()
            else float("inf"),
            component,
        ),
    )
    cumulative_values = []
    running_sum = 0.0
    running_sum_valid = True
    for component in ordered_components:
        explained_variance = _finite_number(
            indexed.loc[component, "explained_variance"]
        )
        ratio = _finite_number(
            indexed.loc[component, "explained_variance_ratio"]
        )
        cumulative = _finite_number(
            indexed.loc[component, "cumulative_variance"]
        )

        if explained_variance is not None and explained_variance < 0:
            semantic_invalid = True
        if ratio is not None and not 0 <= ratio <= 1:
            semantic_invalid = True
        if cumulative is not None:
            if (
                cumulative < -NUMERICAL_TOLERANCE
                or cumulative > 1.0 + NUMERICAL_TOLERANCE
            ):
                semantic_invalid = True
            cumulative_values.append(cumulative)

        if ratio is None:
            running_sum_valid = False
        elif running_sum_valid:
            running_sum += ratio

        if (
            running_sum_valid
            and cumulative is not None
            and not math.isclose(
                cumulative,
                running_sum,
                rel_tol=NUMERICAL_TOLERANCE,
                abs_tol=NUMERICAL_TOLERANCE,
            )
        ):
            semantic_invalid = True

    if any(
        following < preceding
        for preceding, following in zip(
            cumulative_values,
            cumulative_values[1:],
        )
    ):
        semantic_invalid = True

    validation["valid"] = validation["valid"] and not semantic_invalid
    return values, validation


def _rank_loadings(frame, component, limit=10):
    if component not in frame.columns:
        raise RuntimeError("Malformed loading matrix: missing %s column" % component)

    numeric = pd.to_numeric(frame[component], errors="coerce")
    missing_mask = frame[component].map(_is_missing_value)
    non_numeric_count = int((numeric.isna() & ~missing_mask).sum())
    missing_count = int(missing_mask.sum())
    positive_infinity_count = int(numeric.eq(float("inf")).fillna(False).sum())
    negative_infinity_count = int(numeric.eq(float("-inf")).fillna(False).sum())
    finite_mask = numeric.map(
        lambda value: not pd.isna(value) and math.isfinite(float(value))
    )
    valid = pd.DataFrame({
        "feature": frame["feature"].map(
            lambda value: value.strip() if isinstance(value, str) else value
        ).astype(str),
        "loading": numeric,
    }).loc[finite_mask]

    positive = valid[valid["loading"] > 0].sort_values(
        ["loading", "feature"], ascending=[False, True]
    ).head(limit)
    negative = valid[valid["loading"] < 0].sort_values(
        ["loading", "feature"], ascending=[True, True]
    ).head(limit)
    absolute = valid.assign(_absolute=valid["loading"].abs()).sort_values(
        ["_absolute", "feature"], ascending=[False, True]
    ).head(limit)

    def rows(selected):
        return [
            {"feature": str(row.feature), "loading": float(row.loading)}
            for row in selected.itertuples(index=False)
        ]

    return {
        "invalid_loading_count": (
            non_numeric_count + positive_infinity_count + negative_infinity_count
        ),
        "non_numeric_loading_count": non_numeric_count,
        "missing_loading_count": missing_count,
        "positive_infinity_loading_count": positive_infinity_count,
        "negative_infinity_loading_count": negative_infinity_count,
        "top_positive": rows(positive),
        "top_negative": rows(negative),
        "top_absolute": rows(absolute),
    }


def summarize_pca_loadings():
    blocks = {}
    overall_failed = False
    for block in BLOCKS:
        base = "outputs/pca/" + block
        loading_path = base + "/PCA_Loadings.csv"
        try:
            frame = _read_csv(loading_path, ["feature"])
            frame = _validate_feature_names(frame)
            if frame.empty:
                raise RuntimeError(
                    "Malformed loading matrix: no features"
                )
            if "PC1" not in frame.columns or "PC2" not in frame.columns:
                raise RuntimeError(
                    "Malformed PCA loading file %s: required PC1 and PC2 columns"
                    % loading_path
                )

            ev_path = base + "/PCA_Explained_Variance.csv"
            explained = None
            explained_validation = None
            if not os.path.isfile(os.path.join(os.getcwd(), ev_path)):
                raise RuntimeError(
                    "Missing explained-variance file: " + ev_path
                )
            ev = _read_csv(ev_path)
            explained, explained_validation = _validate_explained_variance(
                ev, ev_path
            )

            pc1 = _rank_loadings(frame, "PC1")
            pc2 = _rank_loadings(frame, "PC2")
            block_failed = bool(
                (explained_validation and not explained_validation["valid"])
                or
                pc1["invalid_loading_count"]
                or pc1["missing_loading_count"]
                or pc2["invalid_loading_count"]
                or pc2["missing_loading_count"]
            )
            if block_failed:
                overall_failed = True
            blocks[block] = {
                "path": loading_path,
                "error": None,
                "validation_status": (
                    "validation_failed" if block_failed else "valid"
                ),
                "feature_count": int(len(frame)),
                "explained_variance": explained,
                "explained_variance_validation": explained_validation,
                "PC1": pc1,
                "PC2": pc2,
            }
        except Exception as exc:
            error = str(exc)
            print("summarize_pca_loadings %s error: %s" % (block, error), file=sys.stderr)
            blocks[block] = {
                "path": loading_path,
                "error": error,
                "validation_status": "validation_failed",
            }
            overall_failed = True
    return {
        "tool": "summarize_pca_loadings",
        "status": "validation_failed" if overall_failed else "ok",
        "blocks": blocks,
    }


def main():
    try:
        result = summarize_pca_loadings()
        print(json.dumps(result, allow_nan=False))
        return 0 if result["status"] == "ok" else 1
    except Exception as exc:
        print("summarize_pca_loadings error: %s" % exc, file=sys.stderr)
        print(json.dumps({"tool": "summarize_pca_loadings", "status": "error", "error": str(exc)}, allow_nan=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
