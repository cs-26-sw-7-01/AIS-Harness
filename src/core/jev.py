"""The Jev client: asks TypeSafe's System One API which stored template fits a question.

Jev answers a multiple-choice question. The choices are the candidate templates plus
"none", so Jev can also say that no template fits.
"""

import os
from dataclasses import dataclass

import httpx

BASE_URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MODEL = "jev-latest"
# The Jev API accepts at most this many candidates per request.
MAX_CANDIDATES = 254
QUESTION_ID = "query_template"
NONE_OPTION = "none"

INSTRUCTIONS = (
    "Choose the best matching query template only if its requested result and every filter match "
    "the user's question. Check every parameter slot: the question must contain a value for that "
    "slot. Deterministic extraction is followed by one LLM extraction attempt, so you may select a "
    "matching template when context distinguishes parameter roles, such as a vessel name from a "
    "zone name. Parameter values may differ from prior questions because slots are filled from the "
    "current question; do not treat them as fixed literals. Choose none if a required value is "
    "absent, remains ambiguous even with context, requires multiple values in a scalar slot, or if "
    "the requested result, filter, operator, ordering, count behavior, or limit differs. The "
    "source and row meaning must also match: vessels returns one static record per vessel, "
    "while ais_all returns AIS reports. Do not use a static vessel template for report history "
    "or values at a requested time, or a report-count template to count vessels. "
    "List slots accept every requested name/type alternative and may contain different values "
    "and lengths in a new question. IN alternatives differ from AND constraints. Literal "
    "substring CONTAINS differs from exact-name equality. Aggregates (AVG, COUNT DISTINCT), "
    "grouping fields and their output columns must match; distinguish report counts from "
    "distinct vessel counts and scalar averages from grouped averages. "
    "Every-report history must not reuse a scalar latest-report lookup. Missing-value "
    "predicates (IS NULL) differ from equality to a literal such as Unknown. The "
    "vessels view can contain several vessels with the same name: absent an explicitly "
    "requested result limit, reject templates that limit those matches to one row. The "
    "question's vessel-type qualifiers require matching filters: 'passenger vessel X' needs "
    "both name and Passenger ship_type filters. Reject a name-only template for such a question, "
    "even when its intent sounds similar. The "
    "template returns exactly the columns it lists, each with its meaning in parentheses: it "
    "matches only if the question asks for every listed column and for no other column. A template "
    "that returns more, fewer, or different columns does not match, even when its intent sounds "
    "similar; for example, vessel length is not a GPS antenna distance. Literal filter values are "
    "fixed and must equal the value in the question. Do not select the closest approximate intent "
    "when any required part does not match."
)
NONE_DESCRIPTION = "None of the supplied query templates safely matches the user's requested data and filters."

# One client for the whole process, so the connection to the Jev API is reused.
http = httpx.Client()


@dataclass
class JevSelection:
    # The id of the template Jev picked, or None when it picked "none".
    choice: str | None
    # How sure Jev is of its answer (0-1). The pipeline compares it with `jev_confidence_requirement`.
    confidence: float
    # The probability Jev gave to the choice it made (0-1).
    choice_probability: float
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


def select_candidate(question: str, descriptions: dict[str, str], timeout_secs: int) -> JevSelection:
    """Asks Jev which template fits the question.

    `descriptions` maps each template id to a description of that template.
    """
    api_key = os.getenv("TYPESAFE_API_KEY")
    if not api_key:
        raise ValueError("TYPESAFE_API_KEY must be set to call Jev")
    check_descriptions(descriptions)

    payload = {
        "model": os.getenv("JEV_MODEL") or DEFAULT_MODEL,
        "state": question,
        "questions": {
            QUESTION_ID: {
                "type": "choice",
                "instructions": INSTRUCTIONS,
                "criteria": {**descriptions, NONE_OPTION: NONE_DESCRIPTION},
            }
        },
    }
    response = http.post(
        BASE_URL,
        json=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout_secs,
    )
    if not response.is_success:
        raise RuntimeError(f"TypeSafe System One API returned {response.status_code}: {response.text}")
 
    body = response.json()
    answer = body.get("answers", {}).get(QUESTION_ID)
    if answer is None:
        raise RuntimeError("TypeSafe response did not include the query_template answer")
    if answer.get("type") != "choice":
        raise RuntimeError(f"TypeSafe returned answer type '{answer.get('type')}', expected 'choice'")

    selection = check_selection(answer["choice"], answer["confidence"], answer["probabilities"], descriptions)
    usage = body.get("usage") or {}
    selection.model = body.get("model")
    selection.input_tokens = usage.get("input_tokens")
    selection.output_tokens = usage.get("output_tokens")
    return selection


def check_descriptions(descriptions: dict[str, str]) -> None:
    """Checks that there is at least one description, no more than Jev accepts, and that none is empty."""
    if not descriptions:
        raise ValueError("At least one query template candidate is required")
    if len(descriptions) > MAX_CANDIDATES:
        raise ValueError(f"At most {MAX_CANDIDATES} query template candidates can be sent to Jev")
    for template_id, description in descriptions.items():
        if not template_id.strip() or template_id == NONE_OPTION:
            raise ValueError("Template IDs must be non-empty and cannot be 'none'")
        if not description.strip():
            raise ValueError(f"Template '{template_id}' must include a description")


def check_selection(
    choice: str, confidence: float, probabilities: dict[str, float], descriptions: dict[str, str]
) -> JevSelection:
    """Checks Jev's answer, so that a malformed one is an error instead of a wrong reuse."""
    if not is_probability(confidence):
        raise RuntimeError("TypeSafe returned confidence outside the range 0 to 1")
    if choice != NONE_OPTION and choice not in descriptions:
        raise RuntimeError(f"TypeSafe returned unknown query template candidate '{choice}'")
    if choice not in probabilities:
        raise RuntimeError(f"TypeSafe did not return a probability for choice '{choice}'")
    if not is_probability(probabilities[choice]):
        raise RuntimeError("TypeSafe returned a choice probability outside the range 0 to 1")

    return JevSelection(
        choice=None if choice == NONE_OPTION else choice,
        confidence=confidence,
        choice_probability=probabilities[choice],
    )


def is_probability(value: object) -> bool:
    """A number from 0 to 1. NaN fails both comparisons, so it is rejected too."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1
