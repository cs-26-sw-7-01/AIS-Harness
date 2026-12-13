"""Fills in a template's parameters and returns the final SQL.

Works for both kinds of template (QueryPlan and DirectTemplate), through the small
interface they share: parameters, check(), operators_for(), literal_zone_names(),
reusable_template() and to_sql(values, canonical_zones).

There are two modes:
- generated (cached=False): the template was just written by the LLM for this question,
  so its parameters carry the values the LLM read. They are checked and normalised here,
  without another LLM call.
- cached (cached=True): the template comes from Qdrant. Values are extracted from this question
  (parameters.py), and slots that extraction cannot fill (NotFound or Ambiguous) get one
  shared LLM call (fill_missing.py).

TemplateError or ExtractionError means "this template cannot answer the question"; the
pipeline then generates a fresh plan. Database errors are passed on unchanged.
"""

import math
import re
from typing import Any

import src.core.db as db
import src.caching.parameters as parameters
from src.caching.fill_missing import MAX_CANDIDATES, Unresolved, fill_missing
from src.caching.parameters import DATABASE_EXTRACTORS, Ambiguous, ExtractionError, NotFound
from src.sql_generation.template import TemplateError


def resolve_parameters(question: str, template, cached: bool) -> str:
    """Validate or extract each parameter, then render the template as SQL.

    Generated templates use their supplied values, checked against the question and database.
    Cached templates ignore old values and extract new ones; only missing or ambiguous cached
    values may be sent together to the LLM fallback.
    """
    template.check()

    values: dict[str, Any] = {}
    unresolved: list[Unresolved] = []
    for parameter in template.parameters:
        if parameter.extractor in LIST_EXTRACTORS:
            values[parameter.name] = resolve_list(question, parameter, cached)
            continue
        # Validate the LLM's value for a newly generated template.
        if not cached and parameter.value is not None:
            value = check_value(parameter.extractor, parameter.value)
            if parameter.extractor in {"mmsi", "callsign", "imo"} and not value_is_in_question(question, value):
                raise TemplateError(f"'{parameter.name}' is not present in the question")
            if parameter.extractor == "name_fragment" and not value_is_in_question(question, value):
                raise TemplateError("name fragment is not present in the question")
            if parameter.extractor in DATABASE_EXTRACTORS:
                candidates = parameters.database_candidates(question, parameter.extractor)
                supplied = parameters.database_candidates(str(value), parameter.extractor)
                matches = [candidate for candidate in supplied if candidate in candidates]
                if len(matches) != 1:
                    raise TemplateError(f"'{parameter.name}' is not a known value mentioned in the question")
                value = matches[0]
            values[parameter.name] = value
            continue

        # Resolve database-backed values from the question; ambiguity is fillable only for cache.
        if parameter.extractor in DATABASE_EXTRACTORS:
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
            continue

        # Extract other values from the question; only cached templates can use the LLM fallback.
        try:
            values[parameter.name] = check_value(
                parameter.extractor, extract_value(question, template, parameter)
            )
        except (NotFound, Ambiguous):
            # Invalid values must fail; only absent or ambiguous values may use the fallback.
            if not cached:
                raise
            unresolved.append(Unresolved(parameter.name, parameter.extractor, []))

    # Validate fixed zones and normalize their spelling; extracted cached zones are already canonical.
    canonical_zones = {zone: check_zone(question, zone) for zone in template.literal_zone_names()}
    if not cached:
        for parameter in template.parameters:
            if parameter.extractor == "zone_name_from_db" and parameter.value is not None:
                values[parameter.name] = check_zone(question, values[parameter.name])

    # Resolve all remaining cached slots in one LLM call.
    if unresolved:
        values.update(fill_missing(question, template.reusable_template(), values, unresolved))

    # Identifiers must refer to an existing vessel before SQL is rendered.
    for parameter in template.parameters:
        if parameter.extractor in {"mmsi", "callsign", "imo"}:
            if not db.vessel_identifier_exists(parameter.extractor, values[parameter.name]):
                raise NotFound(f"unknown vessel {parameter.extractor}")

    # Check cross-parameter constraints, then render the final SQL.
    check_date_range(template, values)
    return template.to_sql(values, canonical_zones)


def value_is_in_question(question: str, value: Any) -> bool:
    """Whether the value appears as a complete phrase in the question."""
    tokens = parameters.words(question)
    return bool(parameters.find_phrase(tokens, parameters.words(str(value))))


def extract_value(question: str, template, parameter) -> Any:
    """Extract a non-database value and ensure numeric comparisons match the template."""
    match parameter.extractor:
        case "name_fragment":
            return parameters.extract_name_fragment(question)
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
            raise TemplateError(f"unknown extractor '{parameter.extractor}'")


def check_value(extractor: str, value: Any) -> Any:
    """Validate and normalize a value supplied by the LLM.

    Values are returned in the form expected by SQL generation: numeric strings become numbers,
    and identifiers and dates are validated and normalized.
    """
    match extractor:
        case "name_fragment":
            if not isinstance(value, str) or not value.strip() or len(value) > 128:
                raise TemplateError("name fragment must contain 1 to 128 characters")
            return value.strip()
        case "mmsi":
            if isinstance(value, bool) or not re.fullmatch(r"\d{9}", str(value)):
                raise TemplateError("parameter from 'mmsi' must be a nine-digit integer")
            return int(value)
        case "number":
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = math.nan
            if isinstance(value, bool) or not math.isfinite(number):
                raise TemplateError("parameter from 'number' must be a finite number")
            return number
        case "callsign":
            # Stored call signs are upper case, some with one inner space ("OU 1234").
            callsign = " ".join(value.split()) if isinstance(value, str) else ""
            if not callsign:
                raise TemplateError("parameter from 'callsign' must be non-empty text")
            # The one mixed-case stored value is the placeholder for a missing call sign.
            return "Unknown" if callsign.lower() == "unknown" else callsign.upper()
        case "imo":
            # The imo column holds bare digits, so "IMO 9017769" and 9017769 both become "9017769".
            text = str(value).strip() if isinstance(value, (str, int)) and not isinstance(value, bool) else ""
            if text[:3].lower() == "imo":
                text = text[3:].lstrip()
            if not re.fullmatch(r"[0-9]{7}", text):
                raise TemplateError("parameter from 'imo' must be a seven-digit IMO number")
            return text
        case "explicit_date" | "date_range_start" | "date_range_end":
            if not isinstance(value, str) or parameters.as_moment(value.strip()) is None:
                raise TemplateError(f"parameter from '{extractor}' must be a valid ISO date or timestamp")
            return value.strip()
        case _:
            if not isinstance(value, str) or not value.strip():
                raise TemplateError(f"parameter from '{extractor}' must be non-empty text")
            return value.strip()


LIST_EXTRACTORS = {
    "vessel_names_from_db": "vessel_name_from_db",
    "ship_types_from_db": "ship_type_from_db",
}


def resolve_list(question: str, parameter, cached: bool) -> list[str]:
    """List slots represent all named alternatives, never an arbitrary candidate subset.

    Regenerate when deterministic extraction cannot resolve the list. The scalar LLM
    fallback deliberately cannot fill list slots or silently drop a requested entity.
    """
    extractor = LIST_EXTRACTORS[parameter.extractor]
    candidates = parameters.database_candidates(question, extractor)
    if not 1 <= len(candidates) <= 100:
        raise TemplateError("list extraction requires 1 to 100 known values in the question")
    if not cached:
        supplied = parameter.value
        if not isinstance(supplied, list) or not 1 <= len(supplied) <= 100:
            raise TemplateError("generated list parameter requires a nonempty JSON list")
        canonical = []
        for value in supplied:
            if not isinstance(value, str) or not value.strip():
                raise TemplateError("list entries must be nonempty text")
            matches = parameters.database_candidates(value, extractor)
            if len(matches) != 1:
                raise TemplateError("list entry must identify one known database value")
            canonical.append(matches[0])
        if len(set(canonical)) != len(canonical) or set(canonical) != set(candidates):
            raise TemplateError("list parameter must include every requested value exactly once")
    return candidates


def check_zone(question: str, value: Any) -> str:
    """Require a proposed zone to exist and uniquely match a zone named in the question.

    Without this check a misread zone name would silently return rows for another place.
    Return the zone's canonical database spelling.
    """
    if not isinstance(value, str):
        raise TemplateError("zone filters need a text value")
    named = parameters.database_candidates(value, "zone_name_from_db")
    in_question = parameters.database_candidates(question, "zone_name_from_db")
    if len(named) != 1 or named != in_question:
        raise TemplateError("fixed zone does not uniquely match the question")
    return named[0]


def check_date_range(template, values: dict[str, Any]) -> None:
    """Reject a date range whose resolved start is later than its resolved end."""
    moments = {}
    for parameter in template.parameters:
        if parameter.extractor in ("date_range_start", "date_range_end"):
            moments[parameter.extractor] = parameters.as_moment(values[parameter.name])
    start, end = moments.get("date_range_start"), moments.get("date_range_end")
    if start and end and start > end:
        raise TemplateError("extracted date range is reversed")

