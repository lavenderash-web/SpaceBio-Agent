
from src.agent.question_router import route_question
from src.agent.context_loader import load_research_context
from src.agent.tool_selector import select_tools
from src.agent.evidence_synthesizer import synthesize_evidence
from src.agent_tools.runner import run_registered_tool
from src.agent.answer_generator import (
    generate_pca_answer,
    AnswerGenerationError,
)
from src.agent.dataset_quality_report import (
    generate_dataset_quality_report,
    DatasetQualityReportError,
)
from src.agent.feature_qc_report import (
    generate_feature_qc_report,
    FeatureQCReportError,
)
from src.agent.scientific_guardrails import validate_scientific_claims

class OrchestrationError(RuntimeError):
    pass


def _generate_panaroo_validation_answer(evidence):
    if not isinstance(evidence, dict):
        raise OrchestrationError("Panaroo validation evidence is missing.")

    tool_evidence = evidence.get("tool_evidence")
    if not isinstance(tool_evidence, dict):
        raise OrchestrationError("Panaroo validation evidence is missing.")
    validation = tool_evidence.get("spacebio_validate_panaroo_reduction")
    if not isinstance(validation, dict):
        raise OrchestrationError("Panaroo validation result is missing.")
    if validation.get("tool") != "validate_panaroo_reduction":
        raise OrchestrationError("Panaroo validation evidence has invalid tool identity.")

    validation_status = validation.get("validation_status")
    tool_status = validation.get("status")
    if (
        (validation_status == "valid" and tool_status != "ok")
        or (validation_status == "invalid" and tool_status != "validation_failed")
        or validation_status not in {"valid", "invalid"}
    ):
        raise OrchestrationError("Panaroo validation status is inconsistent.")

    counts = {}
    for field in (
        "original_feature_count",
        "reduced_pattern_count",
        "isolate_count",
    ):
        value = validation.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise OrchestrationError(
                "Panaroo validation evidence has invalid " + field + "."
            )
        counts[field] = value
    if counts["original_feature_count"] == 0:
        raise OrchestrationError(
            "Panaroo validation evidence has zero original features."
        )
    if counts["reduced_pattern_count"] == 0:
        raise OrchestrationError(
            "Panaroo validation evidence has zero reduced patterns."
        )
    if counts["reduced_pattern_count"] > counts["original_feature_count"]:
        raise OrchestrationError(
            "Panaroo reduced pattern count exceeds original feature count."
        )
    if counts["isolate_count"] == 0:
        raise OrchestrationError("Panaroo validation evidence has zero isolates.")

    for field in (
        "isolate_order_matches",
        "mapping_unique",
        "mapping_complete",
    ):
        if not isinstance(validation.get(field), bool):
            raise OrchestrationError(
                "Panaroo validation evidence has invalid " + field + "."
            )

    comparison = validation.get("pattern_comparison")
    if not isinstance(comparison, dict):
        raise OrchestrationError("Panaroo pattern comparison evidence is missing.")
    pattern_mismatch_count = validation.get("pattern_mismatch_count")
    if isinstance(pattern_mismatch_count, bool):
        raise OrchestrationError("Panaroo pattern mismatch count is invalid.")
    if isinstance(pattern_mismatch_count, int) and pattern_mismatch_count >= 0:
        if comparison.get("status") != "compared":
            raise OrchestrationError(
                "Panaroo pattern comparison status is inconsistent."
            )
        mismatch_text = str(pattern_mismatch_count)
    elif (
        pattern_mismatch_count is None
        and comparison.get("status") == "skipped"
        and isinstance(comparison.get("reason"), str)
        and comparison["reason"].strip()
    ):
        mismatch_text = (
            "not computed (comparison skipped: "
            + comparison["reason"]
            + ")"
        )
    else:
        raise OrchestrationError("Panaroo pattern mismatch count is invalid.")

    if validation_status == "valid":
        if (
            validation["isolate_order_matches"] is not True
            or validation["mapping_unique"] is not True
            or validation["mapping_complete"] is not True
            or pattern_mismatch_count != 0
            or comparison.get("status") != "compared"
        ):
            raise OrchestrationError(
                "Panaroo valid status contradicts the validation evidence."
            )
        answer = (
            "Panaroo reduction validation passed: "
            f"{counts['original_feature_count']:,} original features were reduced "
            f"to {counts['reduced_pattern_count']:,} patterns across "
            f"{counts['isolate_count']:,} isolates. "
            f"Isolate order matches: {validation['isolate_order_matches']}. "
            f"Mapping unique: {validation['mapping_unique']}; complete: "
            f"{validation['mapping_complete']}. "
            f"Pattern mismatch count: {mismatch_text}. "
            "The reduction groups identical feature-presence patterns across "
            "isolates; this does not establish biological or functional equivalence."
        )
    else:
        answer = (
            "Panaroo reduction validation failed: "
            f"{counts['original_feature_count']:,} original features, "
            f"{counts['reduced_pattern_count']:,} reduced patterns, and "
            f"{counts['isolate_count']:,} isolates were reported. "
            f"Isolate order matches: {validation['isolate_order_matches']}. "
            f"Mapping unique: {validation['mapping_unique']}; complete: "
            f"{validation['mapping_complete']}. "
            f"Pattern mismatch count: {mismatch_text}. "
            "The reduction is intended to group identical feature-presence "
            "patterns across isolates, but this failed validation does not "
            "establish a successful reduction or biological or functional equivalence."
        )

    guardrail_result = validate_scientific_claims(answer)
    if not guardrail_result["valid"]:
        raise OrchestrationError(
            "Scientific guardrails rejected the Panaroo report: "
            + str(guardrail_result["violations"])
        )

    return {
        "answer": answer,
        "validation_status": validation_status,
        "interpretation_status": "evidence_summary_only",
    }


def investigate(question: str) -> dict:
    # 1. Classify the research question.
    route = route_question(question)

    if not route.supported:
        return {
            "status": "unsupported",
            "question": question,
            "category": route.category,
            "reason": route.reason,
            "evidence": None,
        }

    # 2. Load and validate existing research evidence.
    try:
        context = load_research_context()
    except Exception as exc:
        raise OrchestrationError(
            "Research context validation failed."
        ) from exc

    # 3. Verify selected tools against the registry.
    try:
        selected_tools = select_tools(route)
    except Exception as exc:
        raise OrchestrationError(
            "Tool selection failed."
        ) from exc

    # 4. Execute only through the secure registered runner.
    tool_results = {}

    for tool_name in selected_tools:
        try:
            result = run_registered_tool(tool_name)
        except Exception as exc:
            raise OrchestrationError(
                "Secure tool execution failed: " + tool_name
            ) from exc

        if not isinstance(result, dict):
            raise OrchestrationError(
                "Malformed runner response: " + tool_name
            )

        tool_results[tool_name] = result


    # 5. Validate and assemble the evidence.
    try:
        evidence = synthesize_evidence(
            context,
            tool_results,
        )
    except Exception as exc:
        raise OrchestrationError(
            "Evidence synthesis failed."
        ) from exc

    # 6. Generate a deterministic dataset-quality report.
    if route.category == "dataset_quality":
        try:
            generated = generate_dataset_quality_report(evidence)
        except DatasetQualityReportError as exc:
            raise OrchestrationError(
                "Dataset quality report generation failed."
            ) from exc

        return {
            "status": "answer_generated",
            "question": question,
            "category": route.category,
            "selected_tools": list(selected_tools),
            "reason": route.reason,
            "answer_type": "deterministic_dataset_quality_report",
            "interpretation_status": "evidence_summary_only",
            "report": generated,
            "guardrails": "passed",
        }

    # 6. Generate a deterministic feature-QC report.
    if route.category == "feature_quality":
        try:
            generated = generate_feature_qc_report(evidence)
        except FeatureQCReportError as exc:
            raise OrchestrationError(
                "Feature quality report generation failed."
            ) from exc

        return {
            "status": "answer_generated",
            "question": question,
            "category": route.category,
            "selected_tools": list(selected_tools),
            "reason": route.reason,
            "answer_type": "deterministic_feature_qc_report",
            "interpretation_status": "evidence_summary_only",
            "report": generated,
            "guardrails": "passed",
        }

    if route.category == "panaroo_validation":
        generated = _generate_panaroo_validation_answer(evidence)
        return {
            "status": "answer_generated",
            "question": question,
            "category": route.category,
            "selected_tools": list(selected_tools),
            "reason": route.reason,
            "answer_type": "deterministic_panaroo_validation_report",
            "interpretation_status": generated["interpretation_status"],
            "validation_status": generated["validation_status"],
            "answer": generated["answer"],
            "guardrails": "passed",
        }

    # 6. Generate a deterministic PCA report.
    if route.category == "pca_interpretation":
        try:
            generated = generate_pca_answer(evidence)
        except AnswerGenerationError as exc:
            raise OrchestrationError(
                "PCA answer generation failed."
            ) from exc

        # 7. Validate generated claims before returning the answer.
        guardrail_result = validate_scientific_claims(
            generated["answer"]
        )

        if not guardrail_result["valid"]:
            raise OrchestrationError(
                "Scientific guardrails rejected the generated answer: "
                + str(guardrail_result["violations"])
            )

        return {
            "status": "answer_generated",
            "question": question,
            "category": route.category,
            "selected_tools": list(selected_tools),
            "reason": route.reason,
            "answer_type": generated["answer_type"],
            "interpretation_status": generated["interpretation_status"],
            "answer": generated["answer"],
            "validated_blocks": generated["validated_blocks"],
            "guardrails": "passed",
        }

    # Other supported categories still return structured evidence.
    return {
        "status": "evidence_ready",
        "question": question,
        "category": route.category,
        "selected_tools": list(selected_tools),
        "reason": route.reason,
        "evidence": evidence,
    }
