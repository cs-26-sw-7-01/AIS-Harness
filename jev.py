"""The Jev client: asks TypeSafe's System One API which stored template fits a question.

Jev answers a multiple-choice question. The choices are the candidate templates plus
"none", so Jev can also say that no template fits.
"""

import os

import httpx

SYSTEM_ONE_URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MODEL = "jev-latest"
QUESTION_ID = "query_template"
NONE_OPTION = "none"

INSTRUCTIONS = (
    "Choose the best matching query template only if its requested result and every filter match "
    "the user's question. Check every parameter slot: the question must contain a value that the "
    "stated extractor can resolve for that slot. Parameter values may differ from prior questions "
    "because slots are filled from the current question; do not treat them as fixed literals. "
    "Choose none if a required value is absent, cannot be extracted by its stated extractor, is "
    "ambiguous, or if the requested result, filter, operator, ordering, count behavior, or limit "
    "differs. Do not select the closest approximate intent when any required part does not match."
)
NONE_DESCRIPTION = "None of the supplied query templates safely matches the user's requested data and filters."

# One client for the whole process, so the connection to the Jev API is reused.
http = httpx.Client()


def select_candidate(question: str, candidates: dict[str, str], timeout_secs: int) -> str | None:
    """Returns the id of the template Jev picked, or None when it picked "none".

    `candidates` maps each template id to a description of that template.
    """
    api_key = os.getenv("TYPESAFE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("TYPESAFE_API_KEY must be set to call Jev")
    if not candidates or NONE_OPTION in candidates:
        raise ValueError("Jev needs at least one candidate, and none of them may be called 'none'")

    payload = {
        "model": os.getenv("JEV_MODEL", "").strip() or DEFAULT_MODEL,
        "state": question,
        "questions": {
            QUESTION_ID: {
                "type": "choice",
                "instructions": INSTRUCTIONS,
                "criteria": {**candidates, NONE_OPTION: NONE_DESCRIPTION},
            }
        },
    }
    response = http.post(
        SYSTEM_ONE_URL,
        json=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout_secs,
    )
    if not response.is_success:
        raise RuntimeError(f"TypeSafe System One API returned {response.status_code}: {response.text}")

    choice = response.json()["answers"][QUESTION_ID]["choice"]
    if choice == NONE_OPTION:
        return None
    if choice not in candidates:
        raise RuntimeError(f"TypeSafe returned unknown query template candidate '{choice}'")
    return choice
