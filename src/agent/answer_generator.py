
import math


EXPECTED_BLOCKS = ("COG", "KEGG", "Modules", "Stress", "Panaroo")


class AnswerGenerationError(RuntimeError):
    pass


def _number(value, label):
    if isinstance(value, bool):
        raise AnswerGenerationError("Invalid numeric value: " + label)

    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AnswerGenerationError(
            "Missing or invalid numeric value: " + label
        ) from exc

    if not math.isfinite(result):
        raise AnswerGenerationError("Non-finite numeric value: " + label)

    return result


def _validate_pca_result(result):
    if not isinstance(result, dict):
        raise AnswerGenerationError("PCA evidence must be a dictionary.")

    if result.get("tool") != "summarize_pca_loadings":
        raise AnswerGenerationError("Unexpected PCA tool identity.")

    if result.get("status") != "ok":
        raise AnswerGenerationError(
            "PCA evidence validation failed; report generation stopped."
        )

    blocks = result.get("blocks")

    if not isinstance(blocks, dict):
        raise AnswerGenerationError("PCA blocks are missing.")

    missing = [name for name in EXPECTED_BLOCKS if name not in blocks]
    if missing:
        raise AnswerGenerationError(
            "Missing PCA blocks: " + ", ".join(missing)
        )

    for name in EXPECTED_BLOCKS:
        block = blocks[name]

        if not isinstance(block, dict):
            raise AnswerGenerationError("Malformed PCA block: " + name)

        if block.get("validation_status") != "valid":
            raise AnswerGenerationError(
                "PCA block failed validation: " + name
            )

        if block.get("error") is not None:
            raise AnswerGenerationError(
                "PCA block contains an error: " + name
            )

        feature_count = block.get("feature_count")

        if (
            isinstance(feature_count, bool)
            or not isinstance(feature_count, int)
            or feature_count <= 0
        ):
            raise AnswerGenerationError(
                "Invalid feature count for " + name
            )

        variance_validation = block.get(
            "explained_variance_validation"
        )

        if not isinstance(variance_validation, dict):
            raise AnswerGenerationError(
                "Missing explained-variance validation for " + name
            )

        if variance_validation.get("valid") is not True:
            raise AnswerGenerationError(
                "Explained-variance validation failed for " + name
            )

        variance_error_counts = (
            "non_numeric_count",
            "missing_count",
            "positive_infinity_count",
            "negative_infinity_count",
        )

        for count_name in variance_error_counts:
            count = variance_validation.get(count_name)

            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or count != 0
            ):
                raise AnswerGenerationError(
                    "Invalid explained-variance data: "
                    + name + " " + count_name
                )

        variance = block.get("explained_variance")

        if not isinstance(variance, dict):
            raise AnswerGenerationError(
                "Missing explained variance for " + name
            )

        for component in ("PC1", "PC2"):
            values = variance.get(component)

            if not isinstance(values, dict):
                raise AnswerGenerationError(
                    "Missing " + component + " variance for " + name
                )

            ratio = _number(
                values.get("explained_variance_ratio"),
                name + " " + component,
            )

            if not 0 <= ratio <= 1:
                raise AnswerGenerationError(
                    "Variance ratio outside [0, 1]: " + name
                )

            loading_data = block.get(component)

            if not isinstance(loading_data, dict):
                raise AnswerGenerationError(
                    "Missing " + component + " loadings for " + name
                )

            loading_error_counts = (
                "invalid_loading_count",
                "non_numeric_loading_count",
                "missing_loading_count",
                "positive_infinity_loading_count",
                "negative_infinity_loading_count",
            )

            for count_name in loading_error_counts:
                count = loading_data.get(count_name)

                if (
                    isinstance(count, bool)
                    or not isinstance(count, int)
                    or count != 0
                ):
                    raise AnswerGenerationError(
                        "Invalid loading data: "
                        + name + " " + component + " " + count_name
                    )

            top_absolute = loading_data.get("top_absolute")

            if not isinstance(top_absolute, list) or not top_absolute:
                raise AnswerGenerationError(
                    "Missing absolute loadings for " + name
                )

            for item in top_absolute:
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("feature"), str)
                    or not item["feature"].strip()
                ):
                    raise AnswerGenerationError(
                        "Malformed loading entry for " + name
                    )

                _number(
                    item.get("loading"),
                    name + " " + component + " loading",
                )

        # Validate PC1 + PC2 against cumulative variance.
        pc1_ratio = _number(
            variance["PC1"]["explained_variance_ratio"],
            name + " PC1",
        )

        pc2_ratio = _number(
            variance["PC2"]["explained_variance_ratio"],
            name + " PC2",
        )

        pc2_cumulative = _number(
            variance["PC2"].get("cumulative_variance"),
            name + " PC2 cumulative variance",
        )

        if not 0 <= pc2_cumulative <= 1:
            raise AnswerGenerationError(
                "Cumulative variance outside [0, 1]: " + name
            )

        if not math.isclose(
            pc1_ratio + pc2_ratio,
            pc2_cumulative,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise AnswerGenerationError(
                "PC1 + PC2 variance does not match cumulative variance: "
                + name
            )

    return blocks


def _format_percent(value):
    return "%.2f%%" % (value * 100)


def _format_loadings(block, component, limit=5):
    entries = block[component]["top_absolute"][:limit]

    formatted = []

    for item in entries:
        loading = float(item["loading"])
        sign = "+" if loading > 0 else ""

        formatted.append(
            "%s (%s%.4f)"
            % (item["feature"], sign, loading)
        )

    return "; ".join(formatted)


def _validate_cohort_summary(evidence_package):
    existing_evidence = evidence_package.get("existing_evidence")

    if not isinstance(existing_evidence, dict):
        raise AnswerGenerationError(
            "Existing research context is missing."
        )

    cohort = existing_evidence.get("cohort_summary")

    if not isinstance(cohort, dict):
        raise AnswerGenerationError("Cohort summary is missing.")

    total = cohort.get("total_isolates")
    spore = cohort.get("spore_forming")
    non_spore = cohort.get("non_spore_forming")

    for label, value in (
        ("total isolates", total),
        ("spore-forming isolates", spore),
        ("non-spore-forming isolates", non_spore),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise AnswerGenerationError(
                "Invalid cohort count: " + label
            )

    if spore + non_spore != total:
        raise AnswerGenerationError("Inconsistent cohort counts.")

    return total, spore, non_spore


def generate_pca_answer(evidence_package):
    if not isinstance(evidence_package, dict):
        raise AnswerGenerationError(
            "Evidence package must be a dictionary."
        )

    if evidence_package.get("status") != "evidence_ready":
        raise AnswerGenerationError("Evidence package is not ready.")

    tool_evidence = evidence_package.get("tool_evidence")

    if not isinstance(tool_evidence, dict):
        raise AnswerGenerationError("Tool evidence is missing.")

    pca_result = tool_evidence.get(
        "spacebio_summarize_pca_loadings"
    )

    blocks = _validate_pca_result(pca_result)

    total, spore, non_spore = _validate_cohort_summary(
        evidence_package
    )

    lines = [
        "## PCA evidence interpretation",
        "",
        "This report summarizes the validated PCA loading and "
        "explained-variance outputs for five feature blocks.",
        "",
        "### Explained variance",
        "",
        "| Feature block | Features | PC1 | PC2 | Combined |",
        "|---|---:|---:|---:|---:|",
    ]

    for name in EXPECTED_BLOCKS:
        block = blocks[name]
        variance = block["explained_variance"]

        pc1_ratio = _number(
            variance["PC1"]["explained_variance_ratio"],
            name + " PC1",
        )

        pc2_ratio = _number(
            variance["PC2"]["explained_variance_ratio"],
            name + " PC2",
        )

        lines.append(
            "| %s | %d | %s | %s | %s |"
            % (
                name,
                block["feature_count"],
                _format_percent(pc1_ratio),
                _format_percent(pc2_ratio),
                _format_percent(pc1_ratio + pc2_ratio),
            )
        )

    lines.extend([
        "",
        "### Principal-component loading patterns",
        "",
        "The following are the five largest absolute loadings reported "
        "for each component. Positive and negative signs indicate "
        "loading direction; they do not independently establish "
        "biological mechanisms.",
    ])

    for name in EXPECTED_BLOCKS:
        block = blocks[name]

        lines.extend([
            "",
            "**%s**" % name,
            "- PC1: " + _format_loadings(block, "PC1"),
            "- PC2: " + _format_loadings(block, "PC2"),
        ])

    lines.extend([
        "",
        "### Interpretation limits",
        "",
        "- PCA describes variation in the supplied feature matrices; "
        "it does not establish causation.",
        "- Loading identifiers alone do not establish the biological "
        "function or mechanism represented by a feature.",
        "- Explained-variance percentages depend on the feature "
        "matrix and its preprocessing. They should not be treated "
        "as directly comparable measures of biological importance "
        "between different blocks.",
        "- The dataset contains %d isolates: %d spore-forming and "
        "%d non-spore-forming. Spore-forming status is strongly "
        "confounded with genus, so group separation cannot be "
        "attributed independently to spore-forming status."
        % (total, spore, non_spore),
        "",
        "### Evidence status",
        "",
        "All five PCA blocks passed the registered tool's validation. "
        "This is a deterministic summary of reported evidence, not "
        "a causal analysis or an independently validated biological "
        "interpretation.",
    ])

    return {
        "status": "answer_generated",
        "answer_type": "deterministic_pca_evidence_report",
        "interpretation_status": "evidence_summary_only",
        "answer": "\n".join(lines),
        "validated_blocks": list(EXPECTED_BLOCKS),
    }
