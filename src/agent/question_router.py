
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class QuestionRoute:
    category: str
    supported: bool
    tools: tuple[str, ...]
    reason: str


TOOL_MATRIX = "spacebio_inspect_matrix"
TOOL_QC = "spacebio_inspect_feature_qc"
TOOL_PCA = "spacebio_summarize_pca_loadings"
TOOL_PANAROO = "spacebio_validate_panaroo_reduction"


ROUTES = {
    "dataset_quality": QuestionRoute(
        category="dataset_quality",
        supported=True,
        tools=(TOOL_MATRIX,),
        reason="Checks matrix structure, isolate IDs and numeric validity.",
    ),
    "feature_quality": QuestionRoute(
        category="feature_quality",
        supported=True,
        tools=(TOOL_QC,),
        reason="Inspects prevalence, rare/common features and identical patterns.",
    ),
    "pca_interpretation": QuestionRoute(
        category="pca_interpretation",
        supported=True,
        tools=(TOOL_PCA,),
        reason="Summarizes validated PCA loadings and explained variance.",
    ),
    "panaroo_validation": QuestionRoute(
        category="panaroo_validation",
        supported=True,
        tools=(TOOL_PANAROO,),
        reason="Validates the lossless Panaroo pattern reduction.",
    ),
    "evidence_synthesis": QuestionRoute(
        category="evidence_synthesis",
        supported=True,
        tools=(
            TOOL_MATRIX,
            TOOL_QC,
            TOOL_PCA,
            TOOL_PANAROO,
        ),
        reason="Combines existing project evidence with registered tool outputs.",
    ),
}


KEYWORDS = {
    "dataset_quality": (
        "dataset quality",
        "matrix validation",
        "data validation",
        "missing values",
        "matrix structure",
        "isolate ids",
        "all feature matrices",
        "feature matrix quality",
        "quality and structure",
        "matrix integrity",
        "numeric validity",
    ),
    "feature_quality": (
        "feature quality",
        "feature prevalence",
        "rare features",
        "common features",
        "identical patterns",
        "redundant features",
        "feature qc",
    ),
    "pca_interpretation": (
        "pca",
        "principal component",
        "loadings",
        "pc1",
        "pc2",
        "explained variance",
    ),
    "panaroo_validation": (
        "panaroo reduction",
        "pattern reduction",
        "reduced matrix",
        "lossless reduction",
    ),
    "evidence_synthesis": (
        "summarize the evidence",
        "overall findings",
        "synthesize results",
        "research findings",
        "what does the evidence support",
    ),
}


# These tools inspect and summarize existing evidence.
# They do not establish causality or validate generalizable predictions.
UNSUPPORTED_INTENT_PATTERNS = (
    re.compile(
        r"\b(?:cause|causes|caused|causing|causally|"
        r"lead to|leads to|led to|result in|results in|"
        r"resulted in|drive|drives|driven by)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:prove|demonstrate|establish)\b.{0,100}"
        r"\b(?:cause|causes|causing|causal|causality)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:generalizable|generalizable prediction|"
        r"universally predict|universal prediction|"
        r"predict|prediction|predictive performance)\b"
        r".{0,100}\b(?:unseen genera|new genera|"
        r"other genera|all genera|across genera)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:unseen genera|new genera|other genera|all genera|"
        r"across genera)\b.{0,100}"
        r"\b(?:generalizable|predict|prediction|predictive)\b",
        re.IGNORECASE,
    ),
)


def _unsupported_intent_reason(question: str) -> str | None:
    for pattern in UNSUPPORTED_INTENT_PATTERNS:
        if pattern.search(question):
            return (
                "This request asks for causal or generalizable predictive "
                "conclusions that the currently registered tools cannot establish."
            )

    return None


def route_question(question: str) -> QuestionRoute:
    if not isinstance(question, str) or not question.strip():
        return QuestionRoute(
            category="invalid_question",
            supported=False,
            tools=(),
            reason="A non-empty research question is required.",
        )

    normalized = " ".join(question.lower().split())

    unsupported_reason = _unsupported_intent_reason(normalized)
    if unsupported_reason:
        return QuestionRoute(
            category="unsupported",
            supported=False,
            tools=(),
            reason=unsupported_reason,
        )

    matches = []

    for category, keywords in KEYWORDS.items():
        if any(keyword in normalized for keyword in keywords):
            matches.append(category)

    if len(matches) == 1:
        return ROUTES[matches[0]]

    if len(matches) > 1:
        selected_tools = tuple(
            dict.fromkeys(
                tool
                for category in matches
                for tool in ROUTES[category].tools
            )
        )

        return QuestionRoute(
            category="multi_domain",
            supported=True,
            tools=selected_tools,
            reason="The question spans multiple supported evidence domains.",
        )

    return QuestionRoute(
        category="unsupported",
        supported=False,
        tools=(),
        reason=(
            "The question does not match a currently supported evidence domain. "
            "It may require additional analysis or scientific interpretation."
        ),
    )
