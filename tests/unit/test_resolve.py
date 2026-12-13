"""resolve_parameters with a fake template, so these tests depend only on the shared interface.

The database catalog and the LLM are replaced by fakes: `candidates` says which database
values a question mentions, and `llm` records each fallback request.
"""

import json
from typing import Any

import psycopg
import pytest
from pydantic import BaseModel

import src.core.db as db
import src.caching.fill_missing as fill_missing
import src.caching.parameters as parameters
from src.caching.parameters import ExtractionError
from src.sql_generation.template import TemplateError
from src.caching.resolve import check_value, resolve_parameters


class FakeParameter(BaseModel):
    name: str
    extractor: str
    value: Any = None


class FakeTemplate(BaseModel):
    """Implements the template interface that QueryPlan and DirectTemplate share."""
    intent: str = "Find a vessel"
    limit: int | None = 5
    parameters: list[FakeParameter]
    operators: dict[str, list[str]] = {}
    zones: list[str] = []
    broken: bool = False

    def check(self) -> None:
        if self.broken:
            raise TemplateError("broken template")

    def operators_for(self, name: str) -> list[str]:
        return self.operators.get(name, ["eq"])

    def literal_zone_names(self) -> list[str]:
        return self.zones

    def reusable_template(self) -> "FakeTemplate":
        template = self.model_copy(deep=True)
        for parameter in template.parameters:
            parameter.value = None
        return template

    def to_sql(self, values: dict[str, object], canonical_zones: dict[str, str] | None = None) -> str:
        values = {**values, **{f"zone {name}": zone for name, zone in (canonical_zones or {}).items()}}
        return " AND ".join(f"{name} = {values[name]!r}" for name in sorted(values))


def template(**changes) -> FakeTemplate:
    """Vessel name, zone and MMSI slots."""
    return FakeTemplate(parameters=[
        FakeParameter(name="vessel", extractor="vessel_name_from_db"),
        FakeParameter(name="zone", extractor="zone_name_from_db"),
        FakeParameter(name="id", extractor="mmsi"),
    ], **changes)


def one_slot(extractor: str, value: Any = None, operator: str = "eq") -> FakeTemplate:
    return FakeTemplate(parameters=[FakeParameter(name="slot", extractor=extractor, value=value)],
                        operators={"slot": [operator]})


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("canonical", ["Dredging", "Dredging or underwater ops"])
def test_dredger_qualifier_resolves_in_generated_and_cached_templates(monkeypatch, cached, canonical):
    monkeypatch.setattr(db, "load_ship_types", lambda: [canonical])
    typed = one_slot("ship_type_from_db", canonical)
    assert resolve_parameters("how wide is the dredger SIF R", typed, cached=cached) == (
        f"slot = '{canonical}'"
    )


QUESTION = "show vessel Aalborg near Kattegat with MMSI 219012345"
GOOD_RESPONSE = {"compatible": True, "parameters": {
    "vessel": {"value": "Aalborg", "evidence": "Aalborg", "operator": None},
    "zone": {"value": "Kattegat", "evidence": "Kattegat", "operator": None},
}}


class Fakes:
    def __init__(self, monkeypatch, candidates: dict[str, list[str]], response: Any = None):
        self.candidates = candidates
        self.requests = []
        self.response = json.dumps(response) if isinstance(response, dict) else response
        self.database_error = False
        self.identifier_exists = True

        def database_candidates(question: str, extractor: str) -> list[str]:
            if self.database_error:
                raise psycopg.OperationalError("database is down")
            tokens = parameters.words(question)
            return [
                candidate for candidate in candidates.get(extractor, [])
                if parameters.find_phrase(tokens, parameters.words(candidate))
            ]

        def vessel_identifier_exists(field: str, value: str | int) -> bool:
            if self.database_error:
                raise psycopg.OperationalError("database is down")
            return self.identifier_exists

        def prompt_llm(prompt, instruction=None, *, purpose="", timeout=120):
            self.requests.append(json.loads(prompt))
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

        monkeypatch.setattr(parameters, "database_candidates", database_candidates)
        monkeypatch.setattr(db, "vessel_identifier_exists", vessel_identifier_exists)
        monkeypatch.setattr(fill_missing, "prompt_llm", prompt_llm)


@pytest.fixture
def unique(monkeypatch):
    """Every database slot has exactly one candidate."""
    return Fakes(monkeypatch, {"vessel_name_from_db": ["Aalborg"], "zone_name_from_db": ["Kattegat"]})


@pytest.fixture
def ambiguous(monkeypatch):
    """"Aalborg" and "Kattegat" are both a vessel and a zone, so only the LLM can tell roles apart."""
    both = ["Aalborg", "Kattegat"]
    return Fakes(monkeypatch, {"vessel_name_from_db": both, "zone_name_from_db": both}, GOOD_RESPONSE)


def test_deterministic_success_never_calls_the_llm_and_ignores_stale_values(unique):
    stale = template()
    stale.parameters[0].value = "stale name"
    sql = resolve_parameters(QUESTION, stale, cached=True)
    assert sql == "id = 219012345 AND vessel = 'Aalborg' AND zone = 'Kattegat'"
    assert unique.requests == []


def test_all_unresolved_slots_share_one_llm_call(ambiguous):
    sql = resolve_parameters(QUESTION, template(), cached=True)
    assert sql == "id = 219012345 AND vessel = 'Aalborg' AND zone = 'Kattegat'"
    [request] = ambiguous.requests
    assert request["question"] == QUESTION
    assert request["resolved"] == {"id": 219012345}
    assert [slot["name"] for slot in request["unresolved"]] == ["vessel", "zone"]
    assert request["unresolved"][0]["candidates"] == ["Aalborg", "Kattegat"]
    assert request["template"]["limit"] == 5


def test_generated_ambiguous_slots_do_not_make_another_llm_call(ambiguous):
    with pytest.raises(ExtractionError):
        resolve_parameters(QUESTION, template(), cached=False)
    assert ambiguous.requests == []


def test_a_database_error_is_passed_on_and_never_reaches_the_llm(ambiguous):
    ambiguous.database_error = True
    with pytest.raises(psycopg.Error):
        resolve_parameters(QUESTION, template(), cached=True)
    assert ambiguous.requests == []


def test_unknown_database_names_do_not_offer_the_whole_catalog_to_the_llm(monkeypatch):
    fakes = Fakes(monkeypatch, {}, GOOD_RESPONSE)
    with pytest.raises(ExtractionError):
        resolve_parameters(QUESTION, template(), cached=True)
    assert fakes.requests == []


def test_a_broken_template_is_rejected_before_any_database_or_llm_call(ambiguous):
    ambiguous.database_error = True
    with pytest.raises(TemplateError):
        resolve_parameters(QUESTION, template(broken=True), cached=True)
    assert ambiguous.requests == []


def test_oversized_prompts_and_too_many_candidates_skip_the_llm(monkeypatch, ambiguous):
    with pytest.raises(TemplateError):
        resolve_parameters(QUESTION, template(intent="x" * 16_000), cached=True)
    assert ambiguous.requests == []

    seventeen = [f"Vessel {index}" for index in range(17)]
    fakes = Fakes(monkeypatch, {"vessel_name_from_db": seventeen, "zone_name_from_db": ["Kattegat"]}, GOOD_RESPONSE)
    with pytest.raises(ExtractionError):
        resolve_parameters(QUESTION, template(), cached=True)
    assert fakes.requests == []


def test_llm_failure_becomes_a_plan_error(ambiguous):
    ambiguous.response = RuntimeError("provider unavailable")
    with pytest.raises(TemplateError):
        resolve_parameters(QUESTION, template(), cached=True)
    assert len(ambiguous.requests) == 1


# ---- Generated mode: the LLM's own values are checked, not extracted again ----

@pytest.mark.parametrize("extractor, supplied, expected", [
    ("mmsi", 219012345, 219012345),
    ("mmsi", "219012345", 219012345),
    ("imo", "IMO9017769", "9017769"),
    ("imo", "IMO 9017769", "9017769"),
    ("imo", 9017769, "9017769"),
    ("callsign", " c6wu3 ", "C6WU3"),
    ("callsign", "ou   1234", "OU 1234"),
    ("callsign", "unknown", "Unknown"),
    ("number", 12.5, 12.5),
    ("explicit_date", " 2026-09-08T20:00 ", "2026-09-08T20:00"),
    ("vessel_name_from_db", " RODSAND ", "RODSAND"),
])
def test_check_value_normalises_to_database_spelling(extractor, supplied, expected):
    assert check_value(extractor, supplied) == expected


@pytest.mark.parametrize("extractor, supplied", [
    ("mmsi", "not an integer"),
    ("mmsi", 12345),
    ("mmsi", True),
    ("imo", "Unknown"),
    ("imo", "95483"),
    ("callsign", "   "),
    ("callsign", 123),
    ("number", "fast"),
    ("number", float("inf")),
    ("explicit_date", "2026-02-30"),
    ("explicit_date", "20260908"),
    ("explicit_date", "2026-09-08T25:00"),
    ("ship_type_from_db", ""),
])
def test_check_value_rejects_values_of_the_wrong_shape(extractor, supplied):
    with pytest.raises(TemplateError):
        check_value(extractor, supplied)


def test_generated_values_skip_extraction(unique):
    sql = resolve_parameters(
        "find this vessel with MMSI 219012345",
        one_slot("mmsi", 219012345),
        cached=False,
    )
    assert sql == "slot = 219012345"
    with pytest.raises(TemplateError):
        resolve_parameters("find this vessel", one_slot("mmsi", "not an integer"), cached=False)
    assert unique.requests == []


def test_generated_identifier_must_match_question_and_database(unique):
    with pytest.raises(TemplateError):
        resolve_parameters(
            "find the vessel with MMSI 219012345",
            one_slot("mmsi", 219012346),
            cached=False,
        )

    unique.identifier_exists = False
    with pytest.raises(ExtractionError):
        resolve_parameters(
            "find the vessel with MMSI 219012345",
            one_slot("mmsi", 219012345),
            cached=False,
        )


def test_generated_database_values_must_be_named_in_the_question(unique):
    unique.candidates["cargo_type_from_db"] = ["Category Y"]
    sql = resolve_parameters(
        "show vessels with cargo type category y",
        one_slot("cargo_type_from_db", "category y"),
        cached=False,
    )
    assert sql == "slot = 'Category Y'"

    with pytest.raises(TemplateError):
        resolve_parameters(
            "show cargo vessels",
            one_slot("cargo_type_from_db", "Category Y"),
            cached=False,
        )


def test_identifiers_must_exist_in_the_vessels_view(unique):
    unique.identifier_exists = False
    with pytest.raises(ExtractionError):
        resolve_parameters(QUESTION, template(), cached=True)


@pytest.mark.parametrize("extractor, question, expected", [
    ("callsign", "which ship has call sign C6WU3", "C6WU3"),
    ("imo", "find the vessel with IMO 9017769", "9017769"),
])
def test_cached_callsigns_and_imos_are_checked_in_the_view(unique, extractor, question, expected):
    assert resolve_parameters(question, one_slot(extractor), cached=True) == f"slot = '{expected}'"


def test_supplied_dates_must_not_form_a_reversed_range(unique):
    reversed_range = FakeTemplate(parameters=[
        FakeParameter(name="start", extractor="date_range_start", value="2026-09-10"),
        FakeParameter(name="end", extractor="date_range_end", value="2026-09-08"),
    ])
    with pytest.raises(TemplateError):
        resolve_parameters("reports between these dates", reversed_range, cached=False)
    assert unique.requests == []


@pytest.mark.parametrize("extractor, question, stale, expected", [
    ("callsign", "which ship has call sign OWXY2, show its name", "SLDW", "slot = 'OWXY2'"),
    ("imo", "which vessel has IMO number 9548354", "9822865", "slot = '9548354'"),
    ("explicit_date", "speed on 2026-09-08 at 20:00", "2026-09-09", "slot = '2026-09-08T20:00'"),
    ("number", "faster than 12,5 knots", 3, "slot = 12.5"),
])
def test_cached_slots_take_the_current_questions_value(unique, extractor, question, stale, expected):
    operator = "gt" if extractor == "number" else "eq"
    sql = resolve_parameters(question, one_slot(extractor, stale, operator), cached=True)
    assert sql == expected
    assert unique.requests == []


@pytest.mark.parametrize("extractor, question, operator", [
    ("explicit_date", "reports at 08/09/2026 25:00:00", "eq"),   # broken time
    ("number", "faster than 12 knots", "lt"),                     # operator mismatch
    ("imo", "which vessel has IMO 95483", "eq"),                  # wrong length
])
def test_broken_values_are_not_sent_to_the_llm(unique, extractor, question, operator):
    with pytest.raises(ExtractionError):
        resolve_parameters(question, one_slot(extractor, operator=operator), cached=True)
    assert unique.requests == []


def test_cached_date_range_is_extracted_in_order(unique):
    date_range = FakeTemplate(parameters=[
        FakeParameter(name="start", extractor="date_range_start"),
        FakeParameter(name="end", extractor="date_range_end"),
    ])
    sql = resolve_parameters("between 2026-09-08 and 2026-09-10T12:00", date_range, cached=True)
    assert sql == "end = '2026-09-10T12:00' AND start = '2026-09-08'"
    with pytest.raises(ExtractionError):
        resolve_parameters("from 2026-09-10 to 2026-09-08", date_range, cached=True)


# ---- Zones the LLM wrote are checked against the database ----

def zone_fakes(monkeypatch, zone_of: dict[str, list[str]]) -> None:
    """Zone candidates depend on the text: the question or the zone name being checked."""
    monkeypatch.setattr(parameters, "database_candidates", lambda text, extractor: zone_of.get(text, []))


def test_literal_zone_must_be_the_zone_in_the_question(monkeypatch):
    zone_fakes(monkeypatch, {"the Kattegat": ["Kattegat"], "ships in Kattegat": ["Kattegat"],
                             "ships in Aalborg": ["AALBORG"]})
    fixed = FakeTemplate(parameters=[], zones=["the Kattegat"])
    # The fixed zone is handed to to_sql in its database spelling.
    assert resolve_parameters("ships in Kattegat", fixed, cached=True) == "zone the Kattegat = 'Kattegat'"
    with pytest.raises(TemplateError):
        resolve_parameters("ships in Aalborg", fixed, cached=True)


def test_generated_zone_value_becomes_the_database_spelling(monkeypatch):
    zone_fakes(monkeypatch, {
        "Aalborg": ["AALBORG"], "AALBORG": ["AALBORG"], "ships near Aalborg": ["AALBORG"],
    })
    sql = resolve_parameters("ships near Aalborg", one_slot("zone_name_from_db", "Aalborg"), cached=False)
    assert sql == "slot = 'AALBORG'"
    with pytest.raises(TemplateError):
        resolve_parameters("ships near Skagen", one_slot("zone_name_from_db", "Aalborg"), cached=False)
