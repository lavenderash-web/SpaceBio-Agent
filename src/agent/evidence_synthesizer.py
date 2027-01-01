
import json


EXPECTED_TOOLS = {
    "spacebio_inspect_matrix": "inspect_matrix",
    "spacebio_inspect_feature_qc": "inspect_feature_qc",
    "spacebio_summarize_pca_loadings": "summarize_pca_loadings",
    "spacebio_validate_panaroo_reduction": "validate_panaroo_reduction",
}

DIAGNOSTIC_FAILURE_STATUSES = {
    "spacebio_inspect_matrix": {"validation_failed"},
    "spacebio_inspect_feature_qc": {"validation_failed"},
}


class EvidenceSynthesisError(RuntimeError):
    pass


def _is_diagnostic_failure(tool_name, result):
    if not isinstance(result, dict):
        return False

    if tool_name in DIAGNOSTIC_FAILURE_STATUSES:
        return (
            result.get("status")
            in DIAGNOSTIC_FAILURE_STATUSES[tool_name]
            and isinstance(result.get("matrices"), dict)
        )

    if tool_name == "spacebio_validate_panaroo_reduction":
        required_fields = {
            "validation_status",
            "original_feature_count",
            "reduced_pattern_count",
            "isolate_count",
            "mismatch_count",
            "mismatches",
        }

        return (
            result.get("status") == "ok"
            and result.get("validation_status") == "invalid"
            and required_fields.issubset(result)
            and isinstance(result.get("mismatches"), list)
        )

    return False


def _parse_tool_output(tool_name, execution):
    if tool_name not in EXPECTED_TOOLS:
        raise EvidenceSynthesisError(
            "Unrecognized tool: " + str(tool_name)
        )

    if not isinstance(execution, dict):
        raise EvidenceSynthesisError(
            "Malformed execution result for " + tool_name
        )

    stdout = execution.get("stdout")

    if not isinstance(stdout, str) or not stdout.strip():
        raise EvidenceSynthesisError(
            "Tool returned empty output: " + tool_name
        )

    try:
        result = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise EvidenceSynthesisError(
            "Tool returned invalid JSON: " + tool_name
        ) from exc

    if not isinstance(result, dict):
        raise EvidenceSynthesisError(
            "Tool output must be a JSON object: " + tool_name
        )

    expected_internal_name = EXPECTED_TOOLS[tool_name]

    if result.get("tool") != expected_internal_name:
        raise EvidenceSynthesisError(
            "Tool identity mismatch: " + tool_name
        )

    runner_ok = execution.get("ok") is True
    runner_status = execution.get("status")
    returncode = execution.get("returncode")

    if runner_ok:
        if runner_status != "ok":
            raise EvidenceSynthesisError(
                "Tool runner did not report success: " + tool_name
            )

        if returncode != 0:
            raise EvidenceSynthesisError(
                "Tool returned a non-zero exit code: " + tool_name
            )

        if result.get("status") != "ok":
            raise EvidenceSynthesisError(
                "Tool-level validation did not pass: " + tool_name
            )

        if (
            tool_name == "spacebio_validate_panaroo_reduction"
            and result.get("validation_status") != "valid"
        ):
            raise EvidenceSynthesisError(
                "Panaroo validation status is inconsistent: " + tool_name
            )

        return result

    diagnostic_execution = (
        runner_ok is False
        and runner_status == "tool_error"
        and returncode == 1
    )

    if (
        diagnostic_execution
        and _is_diagnostic_failure(tool_name, result)
    ):
        return result

    raise EvidenceSynthesisError(
    "Tool execution failed: " + tool_name
    )

def synthesize_evidence(context, tool_results):
    if not isinstance(context, dict):
        raise EvidenceSynthesisError(
            "Research context must be a validated dictionary."
        )

    if not isinstance(tool_results, dict):
        raise EvidenceSynthesisError(
            "Tool results must be supplied as a dictionary."
        )

    if not context.get("scientific_constraints"):
        raise EvidenceSynthesisError(
            "Scientific constraints are missing."
        )

    parsed_results = {}

    for tool_name, execution in tool_results.items():
        parsed_results[tool_name] = _parse_tool_output(
            tool_name,
            execution,
        )

    existing_evidence = {
        "data_audit": context["data_audit"],
        "cohort_summary": context["cohort_summary"],
        "feature_profile": context["feature_profile"],
        "pca_evidence": context["pca_evidence"],
        "dataset_inventory": context["dataset_inventory"],
        "genus_variance_decomposition": (
            context["genus_variance_decomposition"]
        ),
        "pca_group_descriptives": (
            context["pca_group_descriptives"]
        ),
        "pca_group_exploratory_tests": (
            context["pca_group_exploratory_tests"]
        ),
        "redundancy_summary": context["redundancy_summary"],
        "panaroo_pattern_mapping": (
            context["panaroo_pattern_mapping"]
        ),
    }

    if set(parsed_results) == {"spacebio_summarize_pca_loadings"}:
        existing_evidence.pop("pca_evidence")

    return {
        "status": "evidence_ready",
        "project": context["project"],
        "existing_evidence": existing_evidence,
        "tool_evidence": parsed_results,
        "scientific_constraints": list(
            context["scientific_constraints"]
        ),
        "interpretation_status": "not_performed",
    }
