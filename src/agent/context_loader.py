
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONTEXT = (
    ROOT / "outputs" / "reports" / "research_context.json"
)

REQUIRED_SECTIONS = {
    "project": dict,
    "cohort_summary": dict,
    "data_audit": dict,
    "feature_profile": dict,
    "pca_evidence": dict,
    "dataset_inventory": list,
    "genus_variance_decomposition": list,
    "pca_group_descriptives": list,
    "pca_group_exploratory_tests": list,
    "redundancy_summary": list,
    "panaroo_pattern_mapping": str,
    "scientific_constraints": list,
}


class ContextLoadError(RuntimeError):
    pass


def load_research_context(context_path=None):
    path = Path(context_path) if context_path else DEFAULT_CONTEXT

    if not path.is_file():
        raise ContextLoadError("Research context file does not exist.")

    try:
        context = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContextLoadError(
            "Unable to read research context JSON."
        ) from exc

    if not isinstance(context, dict):
        raise ContextLoadError(
            "Research context must be a JSON object."
        )

    missing = [
        section
        for section in REQUIRED_SECTIONS
        if section not in context
    ]

    if missing:
        raise ContextLoadError(
            "Missing required context sections: " + ", ".join(missing)
        )

    for section, expected_type in REQUIRED_SECTIONS.items():
        if not isinstance(context[section], expected_type):
            raise ContextLoadError(
                "Invalid type for context section: " + section
            )

    if not context["project"]:
        raise ContextLoadError("Project context is empty.")

    constraints = context["scientific_constraints"]

    if not constraints:
        raise ContextLoadError(
            "Scientific constraints are missing."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in constraints
    ):
        raise ContextLoadError(
            "Scientific constraints contain invalid entries."
        )

    return context
