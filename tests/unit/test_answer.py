"""The text answer is written from the rows, in a fixed format."""

from src.utils.answer import format_answer
import pytest


def test_a_single_row_is_reported_instead_of_claiming_no_match():
    assert format_answer([{"mmsi": 205210000}]) == "Found 1 matching result: MMSI: 205210000."


def test_no_results_is_only_said_when_there_are_no_rows():
    assert format_answer([]) == "No matching records were found."
    assert format_answer([{"mmsi": None}]) == "Matching records were found, but they contain no displayable values."


def test_only_the_first_five_rows_are_shown():
    rows = [{"mmsi": 205210000 + number} for number in range(6)]
    assert format_answer(rows) == (
        "Found 6 matching results: MMSI: 205210000; MMSI: 205210001; MMSI: 205210002; "
        "MMSI: 205210003; MMSI: 205210004; and 1 more."
    )


def test_fields_get_readable_names_and_empty_fields_are_left_out():
    row = {"sog": 12.5, "ship_type": "Cargo", "name": None, "moored": True}
    assert format_answer([row]) == "Found 1 matching result: moored: true, ship type: Cargo, speed over ground: 12.5 kn."


@pytest.mark.parametrize(("field", "value", "expected"), [
    ("length", 178, "length: 178 m"),
    ("sog", 0, "speed over ground: 0 kn"),
    ("latitude", 54.621458, "latitude: 54.621458 °"),
    ("avg_sog", 12.5, "average speed over ground: 12.5 kn"),
    ("avg_length", "178.5", "average length: 178.5 m"),
    ("count", 178, "count: 178"),
    ("mmsi", 205210000, "MMSI: 205210000"),
    ("length", "Unknown", "length: Unknown"),
])
def test_units_follow_returned_fields_without_changing_data(field, value, expected):
    row = {field: value}
    assert format_answer([row]) == f"Found 1 matching result: {expected}."
    assert row == {field: value}


def test_a_long_value_is_cut_off():
    assert format_answer([{"destination": "A" * 200}]) == f"Found 1 matching result: destination: {'A' * 160}...."
