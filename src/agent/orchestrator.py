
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
