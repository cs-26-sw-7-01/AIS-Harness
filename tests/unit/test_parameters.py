from datetime import datetime

import pytest

import src.core.db as db
import src.caching.parameters as parameters
from src.caching.parameters import Ambiguous, ExtractionError, NotFound


def test_words_keeps_numbers_whole_and_splits_dates():
    assert parameters.words("Faster than 13.4 knots, or -5?") == ["faster", "than", "13.4", "knots", "or", "-5"]
    assert parameters.words("on 2026-09-08") == ["on", "2026", "09", "08"]
    # A decimal comma is one number only when reading comparison values.
    assert parameters.words("vessel 12,5") == ["vessel", "12", "5"]
    assert parameters.words("faster than 12,5", decimal_comma=True) == ["faster", "than", "12,5"]


# ---- MMSI ----

@pytest.mark.parametrize("question, mmsi", [
    ("call sign for mmsi 636091995", 636091995),
    ("the MMSI number is 219026257?", 219026257),
    ("Show me the vessel with MMSI: 219012345.", 219012345),
])
def test_mmsi_is_the_nine_digits_after_the_label(question, mmsi):
    assert parameters.extract_mmsi(question) == mmsi


@pytest.mark.parametrize("question, error", [
    ("Show me vessels near 219012345", NotFound),
    ("mmsi 12345", ExtractionError),
    ("compare mmsi 219026257 and mmsi 636091995", Ambiguous),
])
def test_mmsi_that_is_missing_wrong_or_ambiguous_fails(question, error):
    with pytest.raises(error) as raised:
        parameters.extract_mmsi(question)
    assert type(raised.value) is error


# ---- IMO ----

@pytest.mark.parametrize("question, imo", [
    ("which vessel has IMO number 9548354", "9548354"),
    ("find the mmsi of the vessel with IMO 9878462", "9878462"),
    ("call sign of the vessel with imo: 7424358.", "7424358"),
    ("find the mmsi of the vessel IMO9017769", "9017769"),
    ("what is the IMO number of the vessel with IMO 9548354", "9548354"),
])
def test_imo_is_the_seven_digits_after_the_label(question, imo):
    assert parameters.extract_imo(question) == imo


@pytest.mark.parametrize("question, error", [
    ("which vessel has number 9548354", NotFound),
    ("list important vessels near 9548354", NotFound),
    # "IMO" names the requested column here, so there is no value to extract.
    ("what is the IMO number of the vessel with mmsi 246058000", NotFound),
    ("which vessel has IMO 95483", ExtractionError),
    ("IMO 9548354 or IMO 9878462", Ambiguous),
])
def test_imo_that_is_missing_wrong_or_ambiguous_fails(question, error):
    with pytest.raises(error) as raised:
        parameters.extract_imo(question)
    assert type(raised.value) is error


# ---- Call sign ----

@pytest.mark.parametrize("question, callsign", [
    ("which ship has call sign OWXY2, show its name", "OWXY2"),
    ("what ship type has the vessel with call sign XPH4211", "XPH4211"),
    ("which ship has call sign SLDW", "SLDW"),
    ("mmsi of the vessel whose callsign is c6wu3", "C6WU3"),
])
def test_callsign_is_read_after_the_label_in_upper_case(question, callsign):
    assert parameters.extract_callsign(question) == callsign


@pytest.mark.parametrize("question, error", [
    # The label names the requested column in these questions, not a value.
    ("what is the call sign of the vessel ABBY", NotFound),
    ("call sign for mmsi 244870428", NotFound),
    ("which ship has call sign sldw", NotFound),
    ("WHICH SHIP HAS CALL SIGN SLDW", NotFound),
    ("which ship has mmsi 244870428", NotFound),
    ("what is the call sign, IMO 9548354", NotFound),
    # "OU 1234" could be a spaced call sign or a call sign followed by another number.
    ("which ship has call sign OU 1234", Ambiguous),
    ("call sign OWXY2 or call sign SLDW", Ambiguous),
])
def test_callsign_is_never_guessed(question, error):
    with pytest.raises(error) as raised:
        parameters.extract_callsign(question)
    assert type(raised.value) is error


# ---- Numbers ----

@pytest.mark.parametrize("question, expected", [
    ("ships going faster than 5 knots", ("gt", 5.0)),
    ("vessels of at least 100.5 metres", ("gte", 100.5)),
    ("no less than 20 metres wide", ("gte", 20.0)),   # not the shorter "less than"
    ("draught under 4", ("lt", 4.0)),
    ("up to 12 knots", ("lte", 12.0)),
    ("latitude above -12.5", ("gt", -12.5)),
    ("SOG not more than 20", ("lte", 20.0)),
    ("show vessels faster than 12,5 knots", ("gt", 12.5)),
    ("latitude below -57,5", ("lt", -57.5)),
])
def test_numeric_comparison(question, expected):
    assert parameters.extract_numeric_comparison(question) == expected


@pytest.mark.parametrize("question, error", [
    ("show cargo ships", NotFound),
    ("faster than 5 but slower than 9", Ambiguous),
    ("faster than light", ExtractionError),
    ("faster than 12,5,6 knots", ExtractionError),
])
def test_numeric_comparison_that_is_missing_ambiguous_or_not_a_number_fails(question, error):
    with pytest.raises(error) as raised:
        parameters.extract_numeric_comparison(question)
    assert type(raised.value) is error


# ---- Date helpers ----

@pytest.mark.parametrize("value, moment", [
    ("2026-09-08", datetime(2026, 9, 8)),
    ("2026-09-08T20:15", datetime(2026, 9, 8, 20, 15)),
    ("2026-09-08 20:15", datetime(2026, 9, 8, 20, 15)),
    ("2026-09-08T20:15:58", datetime(2026, 9, 8, 20, 15, 58)),
    ("2026-09-08T20:15:58.125", datetime(2026, 9, 8, 20, 15, 58, 125000)),
    ("2026-02-30", None),
    ("2026-09-08T25:00", None),
    ("20260908", None),               # fromisoformat would accept this, the ISO check does not
    ("2026-09-08T20", None),
    ("2026-09-08T20:15:58+02:00", None),
])
def test_as_moment_accepts_only_a_day_minute_or_timestamp(value, moment):
    assert parameters.as_moment(value) == moment


def test_day_minute_and_timestamp_parsers_are_separate():
    assert parameters.parse_day("2026-09-08").isoformat() == "2026-09-08"
    assert parameters.parse_day("2026-09-08T20:00") is None
    assert parameters.parse_minute("2026-09-08T20:00") == datetime(2026, 9, 8, 20, 0)
    assert parameters.parse_minute("2026-09-08T20:00:00") is None
    assert parameters.parse_timestamp("2026-09-08T20:00") is None


# ---- Dates in a question ----

@pytest.mark.parametrize("question, date", [
    ("reports on 2026-09-08.", "2026-09-08"),
    ("reports from 08/09/2026", "2026-09-08"),
    ("reports at 2026-09-08T08:30:00", "2026-09-08T08:30:00"),
    ("reports at 08/09/2026 08:30", "2026-09-08T08:30"),
    ("reports at 2026-09-08T08:30", "2026-09-08T08:30"),
    ("reports at 08/09/2026 08:30:00.125.", "2026-09-08T08:30:00.125"),
    ("speed of WILSON DUNDEE on 2026-09-08 at 20:00", "2026-09-08T20:00"),
    ("position on 2026-09-08 at 20:00:58, show latitude", "2026-09-08T20:00:58"),
    ("position on 2026-09-08 at   20:00:58", "2026-09-08T20:00:58"),
    # "at" followed by something other than a time leaves the whole date.
    ("reports on 2026-09-08 at Aalborg", "2026-09-08"),
])
def test_single_date_keeps_the_precision_of_the_question(question, date):
    assert parameters.extract_single_date(question) == date


@pytest.mark.parametrize("question, error", [
    ("reports on 2026-02-30", NotFound),   # not a real date, so not a date at all
    ("reports between 2026-09-08 and 2026-09-10", Ambiguous),
    # A real date with a broken time must not widen the filter to the whole day.
    ("reports at 08/09/2026 25:00:00", ExtractionError),
    ("reports on 2026-09-08 at 25:00", ExtractionError),
    ("reports at 2026-09-08T25:00:00", ExtractionError),
    ("reports from 08/09/2026 25:00:00 to 09/09/2026", ExtractionError),
])
def test_single_date_failures(question, error):
    with pytest.raises(error) as raised:
        parameters.extract_single_date(question)
    assert type(raised.value) is error


def test_explicit_dates_lists_every_date():
    question = "between 2026-09-08 and 09/09/2026, then 2026-09-08 at 23:01:44 and 2026-09-10T01:02:03"
    assert parameters.extract_explicit_dates(question) == [
        "2026-09-08", "2026-09-09", "2026-09-08T23:01:44", "2026-09-10T01:02:03",
    ]


@pytest.mark.parametrize("question, expected", [
    ("between 2026-09-08 and 2026-09-10", ("2026-09-08", "2026-09-10")),
    ("from 2026-09-08 to 2026-09-08T01:00:00", ("2026-09-08", "2026-09-08T01:00:00")),
])
def test_date_range(question, expected):
    assert parameters.extract_date_range(question) == expected


@pytest.mark.parametrize("question, error", [
    ("on 2026-09-08", Ambiguous),
    ("no dates at all", NotFound),
    ("between 2026-09-08 and 2026-09-10 and 2026-09-12", Ambiguous),
    ("from 2026-09-10 to 2026-09-08", ExtractionError),          # reversed
    ("from 2026-09-08T01:00:00 to 2026-09-08", ExtractionError),  # reversed, mixed precision
    ("reports from 08/09/2026 25:00:00 to 09/09/2026 and 10/09/2026", ExtractionError),
])
def test_date_range_failures(question, error):
    with pytest.raises(error) as raised:
        parameters.extract_date_range(question)
    assert type(raised.value) is error


# ---- Known values from the database ----

def test_known_value_prefers_the_longest_match_and_knows_other_spellings():
    known = {"STENA": [], "STENA GERMANICA": [], "KOEBENHAVN": ["Copenhagen", "København"]}
    assert parameters.extract_known_value("how long is stena germanica", known) == "STENA GERMANICA"
    assert parameters.extract_known_value("ships near Copenhagen", known) == "KOEBENHAVN"
    with pytest.raises(NotFound):
        parameters.extract_known_value("ships near Aalborg", known)
    with pytest.raises(Ambiguous):
        parameters.extract_known_value("STENA or Copenhagen", known)
    # A decimal comma does not stop the words of a name from matching.
    assert parameters.extract_known_value("find vessel 12,5", {"12 5": []}) == "12 5"


VESSELS = ["WISMAR", "North Star", "STENA GERMANICA", "King of Denmark", "RODSAND"]


@pytest.mark.parametrize("question, names", [
    ("show me the mmsi of the vessel with the name WISMAR", ["WISMAR"]),
    ("find the mmsi of the vessel named North Star", ["North Star"]),
    ("vessel named North Star travelling faster than 10 knots", ["North Star"]),
    ("find the vessel named \"King of Denmark\"", ["King of Denmark"]),
    ("find the vessel named King of Denmark", ["King of Denmark"]),
    ("find the vessel named 'RODSAND'", ["RODSAND"]),
    ("what is the mmsi of the vessel STENA GERMANICA", ["STENA GERMANICA"]),
    ("find rodsand", ["RODSAND"]),
    ("find a vessel with MMSI 219012345", []),
    # Only names the database knows count, whatever cue word comes before them.
    ("find the vessel named INVENTED VESSEL", []),
    ("find WISMAR and RODSAND", ["RODSAND", "WISMAR"]),
])
def test_vessel_names_come_only_from_the_database(monkeypatch, question, names):
    monkeypatch.setattr(db, "load_vessel_names", lambda: VESSELS)
    assert parameters.database_candidates(question, "vessel_name_from_db") == names


def test_ship_type_comes_from_the_database(monkeypatch):
    monkeypatch.setattr(db, "load_ship_types", lambda: ["Cargo", "Tanker", "Passenger"])
    assert parameters.database_candidates("show me cargo ships", "ship_type_from_db") == ["Cargo"]
    assert parameters.database_candidates("cargo and tanker ships", "ship_type_from_db") == ["Cargo", "Tanker"]


@pytest.mark.parametrize("wording", ["dredger", "dredgers", "dredging vessel", "dredging ship"])
@pytest.mark.parametrize("canonical", ["Dredging", "Dredging or underwater ops"])
def test_ship_type_aliases_resolve_only_existing_catalog_values(monkeypatch, wording, canonical):
    monkeypatch.setattr(db, "load_ship_types", lambda: [canonical, "Cargo"])
    assert parameters.database_candidates(f"how wide is the {wording} SIF R", "ship_type_from_db") == [
        canonical
    ]
    assert parameters.database_candidates("a dredgerish vessel", "ship_type_from_db") == []
    monkeypatch.setattr(db, "load_ship_types", lambda: ["Cargo"])
    assert parameters.database_candidates(wording, "ship_type_from_db") == []


@pytest.mark.parametrize("extractor, loader, question, expected", [
    ("cargo_type_from_db", "load_cargo_types", "ships with cargo type category y", ["Category Y"]),
    ("type_of_mobile_from_db", "load_type_of_mobile_values", "class a transponders", ["Class A"]),
    ("position_fixing_device_from_db", "load_position_fixing_devices", "uses combined gps/glonass", ["Combined GPS/GLONASS"]),
])
def test_static_vessel_values_are_matched_against_view_catalogs(
    monkeypatch, extractor, loader, question, expected,
):
    monkeypatch.setattr(db, loader, lambda: expected)
    assert parameters.database_candidates(question, extractor) == expected


ZONES = {
    "AALBORG": ["Aalborg", "Olborg", "Alborg"],
    "Kattegat": ["Kattegat", "The Kattegat"],
    "Port of Aarhus": [],
    "Aa": ["Aa", "A", "Aa", "Å"],
    "North Harbour": ["Harbour"],
    "South Harbour": ["Harbour"],
}


@pytest.mark.parametrize("question, zones", [
    ("show ships in aalborg", ["AALBORG"]),
    ("show ships in the Kattegat", ["Kattegat"]),
    ("show ships near Olborg", ["AALBORG"]),
    ("show ships in Copenhagen", []),
    ("show ships in Aalborg and Kattegat", ["AALBORG", "Kattegat"]),
    ("show the vessel named Aalborg near Kattegat", ["AALBORG", "Kattegat"]),
    # Aliases under three letters ("A", "Å") would match ordinary words.
    ("reports near Aalborg that had a speed above 5", ["AALBORG"]),
    # The zone's own name still matches, however short.
    ("reports near Aa", ["Aa"]),
    ("show ships near Harbour", ["North Harbour", "South Harbour"]),
])
def test_zone_candidates(monkeypatch, question, zones):
    monkeypatch.setattr(db, "load_zone_names", lambda: ZONES)
    assert parameters.database_candidates(question, "zone_name_from_db") == zones
