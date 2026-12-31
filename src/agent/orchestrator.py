
from src.agent.question_router import route_question
from src.agent.context_loader import load_research_context
from src.agent.tool_selector import select_tools
from src.agent.evidence_synthesizer import synthesize_evidence
from src.agent_tools.runner import run_registered_tool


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

        if result.get("ok") is not True:
            raise OrchestrationError(
                "Tool execution did not succeed: " + tool_name
            )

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

    # 6. Return structured evidence, not an invented conclusion.
    return {
        "status": "evidence_ready",
        "question": question,
        "category": route.category,
        "selected_tools": list(selected_tools),
        "reason": route.reason,
        "evidence": evidence,
    }
