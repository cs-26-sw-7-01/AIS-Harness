"""Finds the values a query template needs in a question, without asking an LLM.

Each `extract_...` function looks for one kind of value (an MMSI, a date, a vessel name).
A template has one slot per kind of value, so finding none or finding several both raise
ExtractionError: a wrong guess would silently answer a different question.
"""

import math
import re
from datetime import datetime

import db


class ExtractionError(Exception):
    """A value could not be found in the question."""


def exactly_one(values: list):
    if not values:
        raise ExtractionError("no matching value was found")
    if len(values) > 1:
        raise ExtractionError("multiple matching values were found")
    return values[0]


# ---- Splitting text into words ----

# A number (with an optional minus sign and decimals) or a run of letters and digits.
# The minus only counts at the start of a number, so the date 2026-09-08 is three words.
WORD = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?\b|\w+")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def find_phrase(tokens: list[str], phrase: list[str]) -> list[tuple[int, int]]:
    """Every (start, end) position where the words of `phrase` occur in `tokens`."""
    if not phrase:
        return []
    last_start = len(tokens) - len(phrase)
    return [(start, start + len(phrase)) for start in range(last_start + 1)
            if tokens[start:start + len(phrase)] == phrase]


def longest_matches(matches: list[tuple]) -> list[tuple]:
    """Drops every match that overlaps a longer one. A match is (start, end, what it means).

    "no less than" also contains "less than", and the vessel "STENA GERMANICA" also contains
    a vessel called "STENA". The longer match is the one the user meant.
    """
    def overlaps_longer(match: tuple) -> bool:
        start, end = match[0], match[1]
        return any(other[1] - other[0] > end - start and other[0] < end and start < other[1]
                   for other in matches)

    return [match for match in matches if not overlaps_longer(match)]


# ---- Numbers ----

MMSI_FILLERS = {"is", "number", "no", "equals", "equal"}


def extract_mmsi(question: str) -> int:
    """The nine-digit number after the word "mmsi"."""
    tokens = words(question)
    index = exactly_one([i for i, token in enumerate(tokens) if token == "mmsi"]) + 1
    while index < len(tokens) and tokens[index] in MMSI_FILLERS:
        index += 1
    if index == len(tokens) or not re.fullmatch(r"\d{9}", tokens[index]):
        raise ExtractionError("an MMSI of exactly nine digits must follow the MMSI label")
    return int(tokens[index])


COMPARISONS = {
    "greater than": "gt", "more than": "gt", "faster than": "gt", "above": "gt", "over": "gt",
    "at least": "gte", "no less than": "gte", "not less than": "gte",
    "less than": "lt", "slower than": "lt", "below": "lt", "under": "lt",
    "at most": "lte", "no more than": "lte", "not more than": "lte", "up to": "lte",
}


def extract_numeric_comparison(question: str) -> tuple[str, float]:
    """The operator and number of a phrase like "faster than 5": ("gt", 5.0)."""
    tokens = words(question)
    matches = []
    for phrase, operator in COMPARISONS.items():
        for start, end in find_phrase(tokens, phrase.split()):
            matches.append((start, end, operator))
    _, end, operator = exactly_one(longest_matches(matches))

    try:
        value = float(tokens[end])
    except (IndexError, ValueError):
        raise ExtractionError("a number must follow the comparison phrase")
    if not math.isfinite(value):
        raise ExtractionError("the comparison value must be a finite number")
    return operator, value


# ---- Dates ----

# A date as 2026-09-08 or 08/09/2026, optionally followed by a time:
# "2026-09-08T23:01:44", "2026-09-08 23:01:44" or "2026-09-08 at 23:01:44".
DATE = re.compile(r"(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})(?:(?:T| at | )(\d{2}:\d{2}:\d{2}))?")


def extract_explicit_dates(question: str) -> list[str]:
    """Every date in the question as an ISO string: "2026-09-08" or "2026-09-08T23:01:44"."""
    dates = []
    for day, time in DATE.findall(question):
        day_format = "%Y-%m-%d" if "-" in day else "%d/%m/%Y"
        try:
            moment = datetime.strptime(f"{day} {time or '00:00:00'}", f"{day_format} %H:%M:%S")
        except ValueError:
            continue  # looks like a date but is not one, such as 2026-13-45
        dates.append(moment.isoformat() if time else moment.date().isoformat())
    return dates


def extract_single_date(question: str) -> str:
    return exactly_one(extract_explicit_dates(question))


def extract_date_range(question: str) -> tuple[str, str]:
    """The start and end of "between DATE and DATE", in the order they are written."""
    dates = extract_explicit_dates(question)
    if not dates:
        raise ExtractionError("no matching value was found")
    if len(dates) != 2:
        raise ExtractionError("a date range needs exactly two dates")
    return dates[0], dates[1]


# ---- Text ----

def extract_quoted_text(question: str) -> str:
    """The one value written in "double" or 'single' quotes."""
    quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', question)
    values = [(double or single).strip() for double, single in quoted]
    return exactly_one([value for value in values if value])


def extract_known_value(question: str, known: dict[str, list[str]]) -> str:
    """The one value from `known` that the question mentions.

    `known` maps each value to its other spellings: {"KOEBENHAVN": ["Copenhagen"], ...}.
    """
    tokens = words(question)
    matches = []
    for value, other_spellings in known.items():
        for spelling in [value, *other_spellings]:
            for start, end in find_phrase(tokens, words(spelling)):
                matches.append((start, end, value))

    # The same value can match twice (by name and by another spelling), so count each once.
    mentioned = {value.lower(): value for _, _, value in longest_matches(matches)}
    return exactly_one(list(mentioned.values()))


NAME_CUES = {"called", "name", "named", "vessel"}
NAME_FILLERS = {"called", "is", "name", "named", "of", "the", "with"}
NAME_STOP_WORDS = {"and", "at", "by", "for", "from", "in", "mmsi", "near", "on", "that", "which", "with"}
VESSEL_WORDS = {"boat", "ship", "vessel"}


def extract_vessel_name_from_question(question: str) -> str:
    """The name after a cue word: "the vessel named STENA GERMANICA on ..." gives STENA GERMANICA.

    The name runs from the first word after the cue (and fillers like "named" or "the")
    up to a stop word like "on", or to the end of the question.
    """
    tokens = list(re.finditer(r"[\w'-]+", question))
    lowered = [token.group().lower() for token in tokens]

    names = {}
    for index, word in enumerate(lowered):
        if word not in NAME_CUES:
            continue
        first = index + 1
        while first < len(lowered) and lowered[first] in NAME_FILLERS:
            first += 1
        end = first
        while end < len(lowered) and lowered[end] not in NAME_STOP_WORDS:
            end += 1
        if end == first or lowered[first] in VESSEL_WORDS:
            continue  # no name here, as in "the vessel with mmsi ..." or "name of the ship ..."
        name = question[tokens[first].start():tokens[end - 1].end()]
        names[name.lower()] = name

    return exactly_one(list(names.values()))


# ---- Values that must exist in the database ----

def extract_vessel_name(question: str) -> str:
    """Tries the cue words first. Only if they find nothing, looks for a name the database knows."""
    try:
        return extract_vessel_name_from_question(question)
    except ExtractionError:
        return extract_known_value(question, {name: [] for name in db.load_vessel_names()})


def extract_ship_type(question: str) -> str:
    return extract_known_value(question, {ship_type: [] for ship_type in db.load_ship_types()})


def extract_zone_name(question: str) -> str:
    return extract_known_value(question, db.load_zone_names())
