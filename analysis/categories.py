"""Question categories for the accuracy breakdowns.

Derived from the golden set itself (the question text and the columns of expected_data),
so the golden set needs no labels.
"""

import re


def temporal(question):
    """A question about one moment in time names a date, such as 2026-09-08."""
    return "time-dependent" if re.search(r"\d{4}-\d{2}-\d{2}", question["question"]) else "static"


def lookup_key(question):
    """What the question identifies the vessel by.

    A question about the vessels near a place selects them by zone. An MMSI is a nine-digit
    number and an IMO number has seven digits. A call sign is the key unless it is what the
    question asks for.
    """
    text = question["question"].lower()
    numbers = {len(run) for run in re.findall(r"\d+", text)}
    words = re.split(r"[^a-z0-9]+", text)
    if "near" in words:
        return "zone"
    if 9 in numbers:
        return "mmsi"
    if "imo" in words and 7 in numbers:
        return "imo"
    if "call sign" in text and "callsign" not in expected_columns(question):
        return "call sign"
    return "name"


DATA_GROUPS = {
    "identity": {"mmsi", "name", "callsign", "imo"},
    "classification": {"ship_type", "type_of_mobile", "position_fixing_device", "cargo_type"},
    "dimensions": {"length", "width", "size_a", "size_b", "size_c", "size_d"},
    "position": {"latitude", "longitude"},
    "motion": {"sog", "cog", "heading"},
    "status": {"nav_status"},
    "voyage": {"destination", "eta", "draught"},
    "count": {"count"},
}


def requested_data(question):
    """What kind of data the answer holds, from the columns of expected_data."""
    groups = set()
    for column in expected_columns(question):
        groups.add(next((group for group, columns in DATA_GROUPS.items() if column in columns), "other"))
    return " + ".join(sorted(groups))


def expected_columns(question):
    return {column for row in question["expected_data"] if isinstance(row, dict) for column in row}


# Each breakdown's name and how it puts a question in a category.
BREAKDOWNS = [
    ("static or time-dependent", temporal),
    ("lookup key", lookup_key),
    ("requested data", requested_data),
]
