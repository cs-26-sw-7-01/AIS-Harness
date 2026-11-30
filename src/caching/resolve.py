"""Fills in a template's parameters and returns the final SQL.

Works for both kinds of template (QueryPlan and DirectTemplate), through the small
interface they share: parameters, check(), operators_for(), literal_zone_names(),
reusable_template() and to_sql(values, canonical_zones).

There are two modes:
- generated (cached=False): the template was just written by the LLM for this question,
  so its parameters carry the values the LLM read. They are checked and normalised here,
  without another LLM call.
- cached (cached=True): the template comes from Qdrant and its stored values belong to an
  older question, so they are ignored. Values are extracted from this question
  (parameters.py), and slots that extraction cannot fill (NotFound or Ambiguous) get one
  shared LLM call (fill_missing.py).

PlanError or ExtractionError means "this template cannot answer the question"; the
pipeline then generates a fresh plan. Database errors are passed on unchanged.
"""

import math
import re
from typing import Any

import src.core.db as db
import src.caching.parameters as parameters
from src.caching.fill_missing import MAX_CANDIDATES, Unresolved, fill_missing
from src.caching.parameters import DATABASE_EXTRACTORS, Ambiguous, ExtractionError, NotFound
from src.sql_generation.plan import PlanError


def resolve_parameters(question: str, template, cached: bool) -> str:
    """The final SQL for `question`, with every parameter of `template` filled in."""
    template.check()

    values = {}
    unresolved = []
    for parameter in template.parameters:

        # For new SQL generation
        if not cached and parameter.value is not None:
            value = check_value(parameter.extractor, parameter.value)
            if parameter.extractor in {"mmsi", "callsign", "imo"} and not value_is_in_question(question, value):
                raise PlanError(f"'{parameter.name}' is not present in the question")
            if parameter.extractor in DATABASE_EXTRACTORS:
                candidates = parameters.database_candidates(question, parameter.extractor)
                supplied = parameters.database_candidates(str(value), parameter.extractor)
                matches = [candidate for candidate in supplied if candidate in candidates]
                if len(matches) != 1:
                    raise PlanError(f"'{parameter.name}' is not a known value mentioned in the question")
                value = matches[0]
            values[parameter.name] = value

        # For when the template is cached 
        elif parameter.extractor in DATABASE_EXTRACTORS: 
            candidates = parameters.database_candidates(question, parameter.extractor)
            if not candidates:
                raise NotFound(f"no known database value for '{parameter.name}'")
            if len(candidates) == 1:
                values[parameter.name] = candidates[0]
            elif not cached:
                raise Ambiguous()
            elif len(candidates) > MAX_CANDIDATES:
                raise ExtractionError("too many parameter candidates for compact extraction")
            else:
                unresolved.append(Unresolved(parameter.name, parameter.extractor, candidates))
        else:
            try:
                values[parameter.name] = check_value(parameter.extractor, extract_value(question, template, parameter))
            except (NotFound, Ambiguous):
                # Only a missing or doubled value may ask the LLM. A broken value
                # (time 25:00, "slower than" for a "faster than" template) must not be repaired.
                if not cached:
                    raise
                unresolved.append(Unresolved(parameter.name, parameter.extractor, []))

    # Zones the LLM wrote (fixed literals, or values it supplied while generating) must exist
    # and be the zone the question names. Extracted zones come from the database already.
    canonical_zones = {zone: check_zone(question, zone) for zone in template.literal_zone_names()}
    if not cached:
        for parameter in template.parameters:
            if parameter.extractor == "zone_name_from_db" and parameter.value is not None:
                values[parameter.name] = check_zone(question, values[parameter.name])

    if unresolved:
        values.update(fill_missing(question, template.reusable_template(), values, unresolved))

    for parameter in template.parameters:
        if parameter.extractor in {"mmsi", "callsign", "imo"}:
            if not db.vessel_identifier_exists(parameter.extractor, values[parameter.name]):
                raise NotFound(f"unknown vessel {parameter.extractor}")

    check_date_range(template, values)
    return template.to_sql(values, canonical_zones)


def value_is_in_question(question: str, value: Any) -> bool:
    tokens = parameters.words(question)
    return bool(parameters.find_phrase(tokens, parameters.words(str(value))))


def extract_value(question: str, template, parameter) -> Any:
    """The value for a slot that is not in the database (an MMSI, a number, a date)."""
    match parameter.extractor:
        case "mmsi":
            return parameters.extract_mmsi(question)
        case "callsign":
            return parameters.extract_callsign(question)
        case "imo":
            return parameters.extract_imo(question)
        case "explicit_date":
            return parameters.extract_single_date(question)
        case "date_range_start":
            return parameters.extract_date_range(question)[0]
        case "date_range_end":
            return parameters.extract_date_range(question)[1]
        case "number":
            operator, value = parameters.extract_numeric_comparison(question)
            # "slower than 5" must not fill a template that was written for "faster than".
            if any(expected != operator for expected in template.operators_for(parameter.name)):
                raise ExtractionError("numeric comparison does not match the template operator")
            return value
        case _:
            raise PlanError(f"unknown extractor '{parameter.extractor}'")


def check_value(extractor: str, value: Any) -> Any:
    """A value the LLM supplied must look like what its extractor would have produced.

    Returns it in database spelling. The LLM sometimes writes a number as text
    ("245319000"), which is accepted and converted.
    """
    match extractor:
        case "mmsi":
            if isinstance(value, bool) or not re.fullmatch(r"\d{9}", str(value)):
                raise PlanError("parameter from 'mmsi' must be a nine-digit integer")
            return int(value)
        case "number":
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = math.nan
            if isinstance(value, bool) or not math.isfinite(number):
                raise PlanError("parameter from 'number' must be a finite number")
            return number
        case "callsign":
            # Stored call signs are upper case, some with one inner space ("OU 1234").
            callsign = " ".join(value.split()) if isinstance(value, str) else ""
            if not callsign:
                raise PlanError("parameter from 'callsign' must be non-empty text")
            # The one mixed-case stored value is the placeholder for a missing call sign.
            return "Unknown" if callsign.lower() == "unknown" else callsign.upper()
        case "imo":
            # The imo column holds bare digits, so "IMO 9017769" and 9017769 both become "9017769".
            text = str(value).strip() if isinstance(value, (str, int)) and not isinstance(value, bool) else ""
            if text[:3].lower() == "imo":
                text = text[3:].lstrip()
            if not re.fullmatch(r"[0-9]{7}", text):
                raise PlanError("parameter from 'imo' must be a seven-digit IMO number")
            return text
        case "explicit_date" | "date_range_start" | "date_range_end":
            if not isinstance(value, str) or parameters.as_moment(value.strip()) is None:
                raise PlanError(f"parameter from '{extractor}' must be a valid ISO date or timestamp")
            return value.strip()
        case _:
            if not isinstance(value, str) or not value.strip():
                raise PlanError(f"parameter from '{extractor}' must be non-empty text")
            return value.strip()


def check_zone(question: str, value: Any) -> str:
    """A zone the LLM wrote must exist in the database and be the zone the question names.

    Without this check a misread zone name would silently return rows for another place.
    Returns the zone's name as the database spells it.
    """
    if not isinstance(value, str):
        raise PlanError("zone filters need a text value")
    named = parameters.database_candidates(value, "zone_name_from_db")
    in_question = parameters.database_candidates(question, "zone_name_from_db")
    if len(named) != 1 or named != in_question:
        raise PlanError("fixed zone does not uniquely match the question")
    return named[0]


def check_date_range(template, values: dict[str, Any]) -> None:
    """The start of a date range must not come after its end, whoever supplied the values."""
    moments = {}
    for parameter in template.parameters:
        if parameter.extractor in ("date_range_start", "date_range_end"):
            moments[parameter.extractor] = parameters.as_moment(values[parameter.name])
    start, end = moments.get("date_range_start"), moments.get("date_range_end")
    if start and end and start > end:
        raise PlanError("extracted date range is reversed")

