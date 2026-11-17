"""Fills in a plan's parameters, so that every filter ends up with a literal value.

A freshly generated plan already carries the values the LLM read from the question.
A stored template has none, so they are extracted from the new question (parameters.py).
"""

import math
import re
from datetime import datetime
from typing import Any

import parameters
from plan import NUMERIC_FIELDS, TEXT_FIELDS, Parameter, PlanError, QueryPlan

# The fields each extractor can deliver a value for.
EXTRACTOR_FIELDS = {
    "vessel_name_from_db": {"name"},
    "ship_type_from_db": {"ship_type"},
    "zone_name_from_db": {"zone"},
    "mmsi": {"mmsi"},
    "number": NUMERIC_FIELDS,
    "explicit_date": {"ts_raw"},
    "date_range_start": {"ts_raw"},
    "date_range_end": {"ts_raw"},
    "quoted_text": TEXT_FIELDS,
}


def resolve_parameters(question: str, template: QueryPlan) -> QueryPlan:
    """Returns a copy of the plan in which every filter has a value and none has a parameter."""
    check_plan(template)
    plan = template.model_copy(deep=True)

    values = {parameter.name: parameter_value(question, plan, parameter) for parameter in plan.parameters}
    for filter in plan.filters:
        if filter.parameter is not None:
            filter.value = values[filter.parameter]
            filter.parameter = None
        if filter.field == "zone":
            filter.value = check_zone(question, filter.value)
    return plan


def check_plan(plan: QueryPlan) -> None:
    """The LLM wrote the plan, so check that it is consistent before trusting it."""
    if not plan.intent.strip():
        raise PlanError("query template must include a non-empty intent")

    extractors = {}
    for parameter in plan.parameters:
        if not parameter.name.strip():
            raise PlanError("query parameter names cannot be empty")
        if parameter.name in extractors:
            raise PlanError(f"query template defines parameter '{parameter.name}' more than once")
        # With two parameters of one kind, extraction could not tell which value goes where.
        if parameter.extractor in extractors.values():
            raise PlanError(f"query template can define at most one '{parameter.extractor}' parameter")
        extractors[parameter.name] = parameter.extractor

    used = set()
    for filter in plan.filters:
        if (filter.value is None) == (filter.parameter is None):
            raise PlanError(f"{filter.field} filter must contain exactly one of a literal value or a parameter")
        if filter.parameter is None:
            continue
        if filter.parameter not in extractors:
            raise PlanError(f"filter references undefined query parameter '{filter.parameter}'")
        extractor = extractors[filter.parameter]
        if filter.field not in EXTRACTOR_FIELDS[extractor]:
            raise PlanError(f"extractor '{extractor}' cannot provide a value for field '{filter.field}'")
        used.add(filter.parameter)

    for name in extractors:
        if name not in used:
            raise PlanError(f"query parameter '{name}' is not referenced by a filter")


def parameter_value(question: str, plan: QueryPlan, parameter: Parameter) -> Any:
    if parameter.value is not None:
        return check_value(parameter.extractor, parameter.value)
    return extract_value(question, plan, parameter)


def extract_value(question: str, plan: QueryPlan, parameter: Parameter) -> Any:
    """The value for an empty parameter slot, taken from the question."""
    match parameter.extractor:
        case "vessel_name_from_db":
            return parameters.extract_vessel_name(question)
        case "ship_type_from_db":
            return parameters.extract_ship_type(question)
        case "zone_name_from_db":
            return parameters.extract_zone_name(question)
        case "mmsi":
            return parameters.extract_mmsi(question)
        case "explicit_date":
            return parameters.extract_single_date(question)
        case "date_range_start":
            return parameters.extract_date_range(question)[0]
        case "date_range_end":
            return parameters.extract_date_range(question)[1]
        case "quoted_text":
            return parameters.extract_quoted_text(question)
        case "number":
            operator, value = parameters.extract_numeric_comparison(question)
            # "slower than 5" must not fill a template that was written for "faster than".
            for filter in plan.filters:
                if filter.parameter == parameter.name and filter.operator != operator:
                    raise PlanError(f"numeric comparison for parameter '{parameter.name}' does not match the template operator")
            return value


def check_value(extractor: str, value: Any) -> Any:
    """A value the LLM supplied must look like what its extractor would have produced.

    The LLM sometimes writes a number as text ("245319000"), which is accepted and converted.
    """
    match extractor:
        case "mmsi":
            if not re.fullmatch(r"\d{9}", str(value)):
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
        case "explicit_date" | "date_range_start" | "date_range_end":
            try:
                datetime.fromisoformat(value.strip())
            except (AttributeError, ValueError):
                raise PlanError(f"parameter from '{extractor}' must be a valid ISO date or timestamp")
            return value.strip()
        case _:
            if not isinstance(value, str) or not value.strip():
                raise PlanError(f"parameter from '{extractor}' must be non-empty text")
            return value.strip()


def check_zone(question: str, value: Any) -> str:
    """A zone must exist in the database and be the zone the question names.

    Without this check a misread zone name would silently return rows for another place.
    Returns the zone's name as the database spells it.
    """
    if not isinstance(value, str):
        raise PlanError("zone filters need a text value")
    supplied = parameters.extract_zone_name(value)
    in_question = parameters.extract_zone_name(question)
    if supplied.lower() != in_question.lower():
        raise PlanError(f"zone filter '{value}' does not match the zone in the question ('{in_question}')")
    return in_question


def is_number(value: Any) -> bool:
    # In Python True and False are also ints, but they are not numbers here.
    return isinstance(value, (int, float)) and not isinstance(value, bool)
