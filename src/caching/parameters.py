"""Finds the values a query template needs in a question, without asking an LLM.

Each `extract_...` function looks for one kind of value (an MMSI, a date, a call sign).
A template has one slot per kind of value, so finding none raises NotFound and finding
several raises Ambiguous: a wrong guess would silently answer a different question.
Only those two may be handed to the LLM fallback (fill_missing.py). Any other
ExtractionError means the question holds a broken value, such as the time 25:00, which
must not be repaired.
"""

import math
import re
from datetime import date, datetime

import src.core.db as db


class ExtractionError(Exception):
    """A value could not be taken from the question."""


class NotFound(ExtractionError):
    def __init__(self, message: str = "no matching value was found"):
        super().__init__(message)


class Ambiguous(ExtractionError):
    def __init__(self, message: str = "multiple matching values were found"):
        super().__init__(message)


def exactly_one(values: list):
    if not values:
        raise NotFound()
    if len(values) > 1:
        raise Ambiguous()
    return values[0]


def extract_name_fragment(question: str) -> str:
    """Read literal contains text; quoted fragments may include spaces/punctuation."""
    matches = re.findall(
        r"\bcontain(?:s|ing)?\s+(?:\"(.+?)\"(?=\s|[,;?.]|$)|'(.+?)'(?=\s|[,;?.]|$)|([^,;?.]+))",
        question, flags=re.IGNORECASE,
    )
    fragments = []
    for double, single, unquoted in matches:
        if unquoted.startswith(('"', "'")):
            raise ExtractionError("unclosed quoted name fragment")
        fragment = double or single or re.split(
            r"\s+(?:ignoring\s+case|case[- ]insensitive|ordered\s+by|in\s+ascending|in\s+descending)\b",
            unquoted, maxsplit=1, flags=re.IGNORECASE,
        )[0]
        fragments.append(fragment.strip())
    return exactly_one(fragments)


# ---- Splitting text into words ----

# A number (with an optional minus sign and decimals) or a run of letters and digits.
# The minus only counts at the start of a number, so the date 2026-09-08 is three words.
WORD = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)*\b|\w+")
# The same, but "12,5" is also one number. Only used to read comparison values, so that
# the vessel name "12 5" still matches the words of "find vessel 12,5".
WORD_WITH_DECIMAL_COMMA = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*\b|\w+")


def words(text: str, decimal_comma: bool = False) -> list[str]:
    pattern = WORD_WITH_DECIMAL_COMMA if decimal_comma else WORD
    return pattern.findall(text.lower())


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


# ---- Identifiers: MMSI, IMO, call sign ----

# Words that may sit between a label and its value, as in "IMO number 9548354".
LABEL_FILLERS = {"is", "number", "no", "equals", "equal"}


def extract_mmsi(question: str) -> int:
    """The nine-digit number after the word "mmsi"."""
    tokens = words(question)
    index = exactly_one([i for i, token in enumerate(tokens) if token == "mmsi"]) + 1
    while index < len(tokens) and tokens[index] in LABEL_FILLERS:
        index += 1
    if index == len(tokens) or not re.fullmatch(r"\d{9}", tokens[index]):
        raise ExtractionError("an MMSI of exactly nine digits must follow the MMSI label")
    return int(tokens[index])


def identifier_tokens(text: str) -> list[str]:
    """Runs of letters and digits in their original case: case helps spot a call sign."""
    return re.findall(r"[^\W_]+", text)


def extract_imo(question: str) -> str:
    """The seven-digit number after "IMO", as in "IMO number 9548354" or "IMO9548354".

    A label without a number after it ("what is the IMO of ...") names the requested column,
    not a value, so it is not counted.
    """
    tokens = identifier_tokens(question)
    values = []
    for index, token in enumerate(tokens):
        if token[:3].lower() != "imo":
            continue
        value = token[3:]
        if not value:
            following = [word for word in tokens[index + 1:] if word.lower() not in LABEL_FILLERS]
            value = following[0] if following else ""
        if value.isascii() and value.isdigit():
            values.append(value)

    imo = exactly_one(values)
    if len(imo) != 7:
        raise ExtractionError("IMO number must contain exactly seven digits")
    return imo


def extract_callsign(question: str) -> str:
    """The call sign after "call sign" or "callsign", in upper case as the database stores it.

    A call sign has no fixed shape, so the word after the label only counts when it does not
    read as an ordinary word: it has a digit, or it is in capitals in a question that also
    uses lower case. Anything else is NotFound, never a guess.
    """
    tokens = identifier_tokens(question)
    label_ends = []
    for index, token in enumerate(tokens):
        if token.lower() == "callsign":
            label_ends.append(index + 1)
        elif token.lower() == "call" and index + 1 < len(tokens) and tokens[index + 1].lower() == "sign":
            label_ends.append(index + 2)

    index = exactly_one(label_ends)
    while index < len(tokens) and tokens[index].lower() in LABEL_FILLERS:
        index += 1
    if index == len(tokens):
        raise NotFound()

    value = tokens[index]
    has_digit = any(character.isdigit() for character in value)
    in_capitals = any(c.islower() for c in question) and not any(c.islower() for c in value)
    if (not value.isascii() or not 2 <= len(value) <= 10 or not (has_digit or in_capitals)
            or value.lower() in ("mmsi", "imo")):
        raise NotFound()
    # "OU 1234": a number right after the value may be the rest of a spaced call sign.
    if index + 1 < len(tokens) and tokens[index + 1].isdigit():
        raise Ambiguous()
    return value.upper()


# ---- Numbers ----

COMPARISONS = {
    "greater than": "gt", "more than": "gt", "faster than": "gt", "above": "gt", "over": "gt",
    "at least": "gte", "no less than": "gte", "not less than": "gte",
    "less than": "lt", "slower than": "lt", "below": "lt", "under": "lt",
    "at most": "lte", "no more than": "lte", "not more than": "lte", "up to": "lte",
}


def extract_numeric_comparison(question: str) -> tuple[str, float]:
    """The operator and number of a phrase like "faster than 5": ("gt", 5.0).

    A decimal comma is accepted: "faster than 12,5" gives 12.5.
    """
    tokens = words(question, decimal_comma=True)
    matches = []
    for phrase, operator in COMPARISONS.items():
        for start, end in find_phrase(tokens, phrase.split()):
            matches.append((start, end, operator))
    _, end, operator = exactly_one(longest_matches(matches))

    try:
        value = float(tokens[end].replace(",", "."))
    except (IndexError, ValueError):
        raise ExtractionError("a number must follow the comparison phrase")
    if not math.isfinite(value):
        raise ExtractionError("the comparison value must be a finite number")
    return operator, value


# ---- Date helpers, shared with build_sql.py ----
# A value is a whole day ("2026-09-08"), a minute ("2026-09-08T20:00", which stands for
# that whole minute) or an exact timestamp ("2026-09-08T20:00:58", maybe with fractions).

def parse_with(value: str, formats: list[str]) -> datetime | None:
    for format in formats:
        try:
            return datetime.strptime(value, format)
        except ValueError:
            pass
    return None


def parse_day(value: str) -> date | None:
    """"2026-09-08" as a date, else None."""
    moment = parse_with(value, ["%Y-%m-%d"])
    return moment.date() if moment else None


def parse_minute(value: str) -> datetime | None:
    """"2026-09-08T20:00" (or with a space instead of T), else None."""
    return parse_with(value, ["%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M"])


def parse_timestamp(value: str) -> datetime | None:
    """"2026-09-08T20:00:58", optionally with fractional seconds or a space instead of T."""
    return parse_with(value, ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f",
                              "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"])


def as_moment(value: str) -> datetime | None:
    """The first instant a day, minute or timestamp stands for, so they can be compared.

    None when the value is none of the three. A day counts as midnight, a minute as its
    first second.
    """
    day = parse_day(value)
    if day:
        return datetime(day.year, day.month, day.day)
    return parse_minute(value) or parse_timestamp(value)


def format_timestamp(moment: datetime) -> str:
    """ISO text with seconds, and fractions only when there are some: "...T08:30:00.125"."""
    text = moment.strftime("%Y-%m-%dT%H:%M:%S")
    if moment.microsecond % 1000 == 0 and moment.microsecond:
        return text + f".{moment.microsecond // 1000:03d}"
    if moment.microsecond:
        return text + f".{moment.microsecond:06d}"
    return text


# ---- Dates in a question ----

def parse_explicit_datetime(value: str) -> str | None:
    """A timestamp written in the question, keeping its precision: minute or seconds."""
    minute = parse_with(value, ["%Y-%m-%dT%H:%M"])
    if minute:
        return minute.strftime("%Y-%m-%dT%H:%M")
    moment = parse_timestamp(value)
    return format_timestamp(moment) if moment else None


def extract_explicit_dates(question: str) -> list[str]:
    """Every date in the question as ISO text: "2026-09-08", "2026-09-08T20:00" or with seconds.

    Dates are written 2026-09-08 or 08/09/2026, and may be followed by a time, directly or
    after "at". A date that does not exist (2026-02-30) is skipped, but a real date with a
    broken time raises ExtractionError: dropping the time would widen the filter to a day.
    """
    tokens = question.split()
    dates = []
    index = 0
    while index < len(tokens):
        token = re.sub(r"^[^A-Za-z0-9/:.-]+|[^A-Za-z0-9/:.-]+$", "", tokens[index]).rstrip(".")

        timestamp = parse_explicit_datetime(token)
        day = parse_day(token) or parse_with(token, ["%d/%m/%Y"])
        if timestamp:
            dates.append(timestamp)
        elif day:
            day_text = day.strftime("%Y-%m-%d")
            time_index = index + 1
            if time_index < len(tokens) and tokens[time_index].lower() == "at":
                time_index += 1
            if time_index < len(tokens) and ":" in tokens[time_index]:
                time = tokens[time_index].strip(",.;?!'\"()")
                timestamp = parse_explicit_datetime(f"{day_text}T{time}")
                if not timestamp:
                    raise ExtractionError("explicit timestamp contains an invalid time")
                dates.append(timestamp)
                index = time_index
            else:
                dates.append(day_text)
        elif ":" in token and "T" in token:
            raise ExtractionError("invalid explicit timestamp")
        index += 1
    return dates


def extract_single_date(question: str) -> str:
    return exactly_one(extract_explicit_dates(question))


def extract_date_range(question: str) -> tuple[str, str]:
    """The start and end of "between DATE and DATE", in the order they are written."""
    dates = extract_explicit_dates(question)
    if not dates:
        raise NotFound()
    if len(dates) != 2:
        raise Ambiguous()
    start, end = dates
    if as_moment(start) > as_moment(end):
        raise ExtractionError("date range start must not follow its end")
    return start, end


# ---- Values that must exist in the database ----

def known_value_candidates(question: str, known: dict[str, list[str]]) -> list[str]:
    """Every value from `known` that the question mentions, without guessing between them.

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
    return sorted(mentioned.values(), key=str.lower)


def extract_known_value(question: str, known: dict[str, list[str]]) -> str:
    return exactly_one(known_value_candidates(question, known))


def usable_zone_spellings(zones: dict[str, list[str]]) -> dict[str, list[str]]:
    """Drops other spellings shorter than three letters.

    Aliases such as "A" for the zone Aa match ordinary words in questions. A zone's own
    name is kept however short it is.
    """
    return {name: [alias for alias in aliases if len(alias) >= 3] for name, aliases in zones.items()}


DATABASE_EXTRACTORS = {
    "vessel_name_from_db",
    "ship_type_from_db",
    "cargo_type_from_db",
    "type_of_mobile_from_db",
    "position_fixing_device_from_db",
    "zone_name_from_db",
}

# Common vessel-type wording differs from the AIS catalog label. Aliases only apply
# when the corresponding canonical value actually exists in the database catalog.
SHIP_TYPE_ALIASES = {
    "Dredging": ["dredger", "dredgers", "dredging vessel", "dredging ship"],
    "Dredging or underwater ops": ["dredger", "dredgers", "dredging vessel", "dredging ship"],
}


def database_candidates(question: str, extractor: str) -> list[str]:
    """The database values of this kind that the question mentions, in database spelling.

    Vessel names are matched only against the database, never guessed from cue words like
    "named", so an invented name is NotFound rather than a query for a missing vessel.
    """
    if extractor == "vessel_name_from_db":
        known = {name: [] for name in db.load_vessel_names()}
    elif extractor == "ship_type_from_db":
        known = {ship_type: SHIP_TYPE_ALIASES.get(ship_type, []) for ship_type in db.load_ship_types()}
    elif extractor == "cargo_type_from_db":
        known = {cargo_type: [] for cargo_type in db.load_cargo_types()}
    elif extractor == "type_of_mobile_from_db":
        known = {value: [] for value in db.load_type_of_mobile_values()}
    elif extractor == "position_fixing_device_from_db":
        known = {value: [] for value in db.load_position_fixing_devices()}
    elif extractor == "zone_name_from_db":
        known = usable_zone_spellings(db.load_zone_names())
    else:
        raise ValueError(f"'{extractor}' is not a database extractor")
    return known_value_candidates(question, known)
