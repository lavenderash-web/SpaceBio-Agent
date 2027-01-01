
import re


RULES = {
    "causal_claim": [
    r"\bcaus(?:e|es|ed|ing)\b",
    r"\bcausal(?:ly)?\b",
    r"\b(?:leads?|led) to\b",
    r"\bresults? in\b",
    r"\bdriv(?:e|es|en|ing)\b",
    r"\bdue to\b",
    ],
    "generalizable_prediction": [
        r"\bgeneraliz(?:able|ability)\b",
        r"\buniversally predict(?:s|ed|ive)?\b",
        r"\bpredictive across (?:all|different) genera\b",
        r"\bproven predictive performance\b",
        r"\bpredict(?:s|ed|ive)?\b.{0,100}\bunseen (?:bacterial )?genera\b",
        r"\bunseen (?:bacterial )?genera\b.{0,100}\bpredict(?:s|ed|ive)?\b",
        r"\bunseen genera\b.{0,100}\bpredict(?:s|ed|ive)?\b",
        r"\buniversally applicable\b",
        r"\buniversal(?:ly)? applicable\b",
        r"\bapplicable to all (?:bacterial )?genera\b",
    ],
    "unsupported_genus_independence": [
        r"\bindependent of genus\b",
        r"\bgenus-independent\b",
        r"\bnot confounded by genus\b",
        r"\bgenus has no effect\b",
    ],
    "statistical_misinterpretation": [
        r"\bnot computable\b.{0,80}\bnon-significant\b",
        r"\bnon-significant\b.{0,80}\bnot computable\b",
        r"\bNaN\b.{0,80}\bnon-significant\b",
    ],
    "panaroo_functional_overclaim": [
        r"\bidentical patterns prove identical functions\b",
        r"\bsame presence pattern proves same function\b",
        r"\bidentical biological functions\b",
        r"\bmatching presence patterns\b.{0,100}\bsame function\b",
        r"\bsame function\b.{0,100}\bmatching presence patterns\b",
    ],
}


def _get_sentence(text, start, end):
    sentence_start = max(
        text.rfind(".", 0, start),
        text.rfind("!", 0, start),
        text.rfind("?", 0, start),
    ) + 1

    sentence_end_candidates = [
        position
        for punctuation in (".", "!", "?")
        if (position := text.find(punctuation, end)) != -1
    ]

    sentence_end = (
        min(sentence_end_candidates)
        if sentence_end_candidates
        else len(text)
    )

    return text[sentence_start:sentence_end].lower()



def _is_careful_causal_limitation(text, start, end):
    sentence = _get_sentence(text, start, end)

    sentence_start = max(
        text.rfind(".", 0, start),
        text.rfind("!", 0, start),
        text.rfind("?", 0, start),
    ) + 1

    relative_start = start - sentence_start
    prefix = sentence[:relative_start]
    if re.search(r"\bnot\s+(?:a\s+)?$", prefix):
        return True

    limitation_patterns = [
        r"\bnot\s+(?:a\s+)?causal(?:\s+analysis)?\b",
        r"\bdoes not establish\b",
        r"\bdo not establish\b",
        r"\bcannot establish\b",
        r"\bcan not establish\b",
        r"\bdoes not prove\b",
        r"\bdo not prove\b",
        r"\bcannot prove\b",
        r"\bno evidence (?:that|of)\b",
        r"\bnot evidence of\b",
        r"\bdoes not demonstrate\b",
        r"\bnot establish(?:ed)?\b",
        r"\bdoes not show that\b",
        r"\bdo not show that\b",
        r"\bcannot show that\b",
        r"\bcan not show that\b",
        r"\bcannot conclude that\b",
        r"\bcan not conclude that\b",
        r"\bdoes not conclude that\b",
        r"\bdo not conclude that\b",
    ]

    limitation_matches = []

    for pattern in limitation_patterns:
        limitation_matches.extend(
            re.finditer(pattern, prefix)
        )

    if not limitation_matches:
        return False

    last_limitation = max(
        limitation_matches,
        key=lambda match: match.start(),
    )

    text_after_limitation = prefix[last_limitation.end():]

    # A contrast or a separate clause ends the limitation's scope.
    if re.search(
        r"[,;]|\b(?:but|however|yet|whereas|and)\b",
        text_after_limitation,
    ):
        return False

    return True


def _is_careful_genus_limitation(text, start, end):
    sentence = _get_sentence(text, start, end)

    sentence_start = max(
        text.rfind(".", 0, start),
        text.rfind("!", 0, start),
        text.rfind("?", 0, start),
    ) + 1

    relative_start = start - sentence_start
    prefix = sentence[:relative_start]

    limitation_patterns = [
        r"\bprevents? us from establishing\b",
        r"\bdoes not establish\b",
        r"\bcannot establish\b",
        r"\bdoes not demonstrate\b",
        r"\bcannot demonstrate\b",
        r"\bdoes not support\b",
        r"\bcannot support\b",
        r"\bnot sufficient to establish\b",
    ]

    limitation_positions = []

    for pattern in limitation_patterns:
        for match in re.finditer(pattern, prefix):
            limitation_positions.append(match.start())

    if not limitation_positions:
        return False

    contrast_matches = list(
        re.finditer(
            r"\b(?:but|however|yet|whereas)\b",
            prefix,
        )
    )

    if contrast_matches:
        if contrast_matches[-1].start() > max(limitation_positions):
            return False

    return True

def _is_explicitly_rejected_quote(text, start, end):
    quote_pairs = [
        ('"', '"'),
        ("'", "'"),
        ("“", "”"),
        ("‘", "’"),
    ]

    for opening, closing in quote_pairs:
        quote_start = text.rfind(opening, 0, start + 1)

        if quote_start == -1:
            continue

        quote_end = text.find(closing, end)

        if quote_end == -1:
            continue

        # Ensure the match is inside the quoted passage.
        if not (quote_start < start and end <= quote_end):
            continue

        following_text = text[quote_end + len(closing):]

        rejection_patterns = [
            r"^\s*(?:is|was|are|were)\s+unsupported\b",
            r"^\s*(?:is|was|are|were)\s+not supported\b",
            r"^\s*(?:is|was|are|were)\s+incorrect\b",
            r"^\s*(?:is|was|are|were)\s+rejected\b",
            r"^\s*(?:is|was|are|were)\s+unsubstantiated\b",
        ]

        if any(
            re.search(pattern, following_text, re.IGNORECASE)
            for pattern in rejection_patterns
        ):
            return True

    return False


def _is_negated_generalizability(text, start):
    prefix = text[max(0, start - 50):start]

    return bool(
        re.search(
            r"\bnot\s+$",
            prefix,
            re.IGNORECASE,
        )
    )
def validate_scientific_claims(text):
    if not isinstance(text, str) or not text.strip():
        return {
            "valid": False,
            "violations": [
                {
                    "rule": "invalid_input",
                    "matched_text": "",
                }
            ],
        }

    violations = []

    for rule_name, patterns in RULES.items():
        for pattern in patterns:
            for match in re.finditer(
                pattern,
                text,
                flags=re.IGNORECASE,
            ):
                if _is_explicitly_rejected_quote(
                    text,
                    match.start(),
                    match.end(),
                ):
                    continue
                if rule_name == "generalizable_prediction":
                    if _is_negated_generalizability(
                        text,
                        match.start(),
                    ):
                        continue
                if rule_name == "causal_claim":
                    if _is_careful_causal_limitation(
                        text,
                        match.start(),
                        match.end(),
                    ):
                        continue

                if rule_name == "unsupported_genus_independence":
                    if _is_careful_genus_limitation(
                        text,
                        match.start(),
                        match.end(),
                    ):
                        continue

                violations.append({
                    "rule": rule_name,
                    "matched_text": match.group(0),
                })

    return {
        "valid": not violations,
        "violations": violations,
    }
