import pytest

import db
import parameters
from parameters import ExtractionError


def test_words_keeps_numbers_whole_and_splits_dates():
    assert parameters.words("Faster than 13.4 knots, or -5?") == ["faster", "than", "13.4", "knots", "or", "-5"]
    assert parameters.words("on 2026-09-08") == ["on", "2026", "09", "08"]


def test_mmsi_is_the_nine_digits_after_the_label():
    assert parameters.extract_mmsi("call sign for mmsi 636091995") == 636091995
    assert parameters.extract_mmsi("the MMSI number is 219026257?") == 219026257


@pytest.mark.parametrize("question", [
    "what is the call sign of AIDABELLA",       # no MMSI
    "mmsi 12345",                               # too short
    "compare mmsi 219026257 and mmsi 636091995",  # two of them
])
def test_mmsi_that_is_missing_wrong_or_ambiguous_fails(question):
    with pytest.raises(ExtractionError):
        parameters.extract_mmsi(question)


@pytest.mark.parametrize("question, expected", [
    ("ships going faster than 5 knots", ("gt", 5.0)),
    ("vessels of at least 100.5 metres", ("gte", 100.5)),
    ("no less than 20 metres wide", ("gte", 20.0)),   # not the shorter "less than"
    ("draught under 4", ("lt", 4.0)),
    ("up to 12 knots", ("lte", 12.0)),
])
def test_numeric_comparison(question, expected):
    assert parameters.extract_numeric_comparison(question) == expected


@pytest.mark.parametrize("question", ["show cargo ships", "faster than 5 but slower than 9", "faster than light"])
def test_numeric_comparison_that_is_missing_ambiguous_or_not_a_number_fails(question):
    with pytest.raises(ExtractionError):
        parameters.extract_numeric_comparison(question)


def test_dates_with_and_without_a_time():
    question = "between 2026-09-08 and 09/09/2026, then 2026-09-08 at 23:01:44 and 2026-09-10T01:02:03"
    assert parameters.extract_explicit_dates(question) == [
        "2026-09-08", "2026-09-09", "2026-09-08T23:01:44", "2026-09-10T01:02:03",
    ]
    assert parameters.extract_explicit_dates("on 2026-13-45") == []


def test_single_date_and_date_range():
    assert parameters.extract_single_date("reports on 2026-09-08?") == "2026-09-08"
    assert parameters.extract_date_range("from 2026-09-08 to 2026-09-10") == ("2026-09-08", "2026-09-10")
    with pytest.raises(ExtractionError):
        parameters.extract_single_date("from 2026-09-08 to 2026-09-10")
    with pytest.raises(ExtractionError):
        parameters.extract_date_range("on 2026-09-08")


def test_quoted_text():
    assert parameters.extract_quoted_text('destination "DKCPH" please') == "DKCPH"
    with pytest.raises(ExtractionError):
        parameters.extract_quoted_text('"one" and "two"')


@pytest.mark.parametrize("question, name", [
    ("what is the mmsi of the vessel STENA GERMANICA", "STENA GERMANICA"),
    ("which MMSI belongs to the vessel named CENTURION", "CENTURION"),
    ("where was the vessel WISMAR on 2026-09-08 at 23:01:44", "WISMAR"),
    ("how long is the ship called RI 428 NORDKYSTEN", "RI 428 NORDKYSTEN"),
])
def test_vessel_name_after_a_cue_word(question, name):
    assert parameters.extract_vessel_name_from_question(question) == name


@pytest.mark.parametrize("question", ["what is the vessel with mmsi 245319000 called", "name of the ship with mmsi 538003488"])
def test_no_vessel_name_after_the_cue_word(question):
    with pytest.raises(ExtractionError):
        parameters.extract_vessel_name_from_question(question)


def test_known_value_prefers_the_longest_match_and_knows_other_spellings():
    known = {"STENA": [], "STENA GERMANICA": [], "KOEBENHAVN": ["Copenhagen", "København"]}
    assert parameters.extract_known_value("how long is stena germanica", known) == "STENA GERMANICA"
    assert parameters.extract_known_value("ships near Copenhagen", known) == "KOEBENHAVN"
    with pytest.raises(ExtractionError):
        parameters.extract_known_value("ships near Aalborg", known)
    with pytest.raises(ExtractionError):
        parameters.extract_known_value("STENA or Copenhagen", known)


def test_vessel_name_falls_back_to_the_names_in_the_database(monkeypatch):
    monkeypatch.setattr(db, "load_vessel_names", lambda: ["LADY ELA", "KAISA"])
    assert parameters.extract_vessel_name("how long is KAISA") == "KAISA"


def test_ship_type_and_zone_come_from_the_database(monkeypatch):
    monkeypatch.setattr(db, "load_ship_types", lambda: ["Cargo", "Tanker"])
    monkeypatch.setattr(db, "load_zone_names", lambda: {"AALBORG": ["Aalborg Havn"]})
    assert parameters.extract_ship_type("show me cargo ships") == "Cargo"
    assert parameters.extract_zone_name("ships in aalborg havn") == "AALBORG"
