"""The short text answer of /query, written from the result rows without an LLM.

A fixed format is free and fast, and it can never claim "no matches" when there are rows.
"""

import json
from decimal import Decimal, InvalidOperation

MAX_ROWS_IN_ANSWER = 5
MAX_VALUE_LENGTH = 160

# Column names that read badly when shown as they are.
FIELD_NAMES = {
    "mmsi": "MMSI",
    "imo": "IMO",
    "sog": "speed over ground",
    "cog": "course over ground",
    "rot": "rate of turn",
}

# Units of the stored AIS fields, not guessed from the question. Counts and
# identifiers deliberately have no unit; an average retains its field's unit.
FIELD_UNITS = {
    **dict.fromkeys(("length", "width", "draught", "size_a", "size_b", "size_c", "size_d"), "m"),
    **dict.fromkeys(("latitude", "longitude", "cog", "heading"), "°"),
    "sog": "kn",
    "rot": "°/min",
}


def format_answer(rows: list[dict]) -> str:
    """Describes the rows in one sentence, showing at most the first five."""
    shown_rows = [text for text in map(format_row, rows) if text]

    if not shown_rows:
        if not rows:
            return "No matching records were found."
        return "Matching records were found, but they contain no displayable values."

    count = len(shown_rows)
    noun = "result" if count == 1 else "results"
    answer = f"Found {count} matching {noun}: " + "; ".join(shown_rows[:MAX_ROWS_IN_ANSWER])
    if count > MAX_ROWS_IN_ANSWER:
        answer += f"; and {count - MAX_ROWS_IN_ANSWER} more"
    return answer + "."


def format_row(row: dict) -> str:
    """One row as "field: value, field: value", without its empty (null) fields."""
    fields = []
    # Sorted by column name, so the same row always reads the same.
    for name in sorted(row):
        if row[name] is not None:
            fields.append(f"{display_field_name(name)}: {display_field_value(name, row[name])}")
    return ", ".join(fields)


def display_field_name(name: str) -> str:
    if name.startswith("avg_"):
        return f"average {display_field_name(name[4:])}"
    return FIELD_NAMES.get(name, name.replace("_", " "))


def display_field_value(name: str, value: object) -> str:
    text = display_value(value)
    unit = FIELD_UNITS.get(name[4:] if name.startswith("avg_") else name)
    if unit and not isinstance(value, bool):
        try:
            if Decimal(str(value)).is_finite():
                return f"{text} {unit}"
        except InvalidOperation:
            pass
    return text


def display_value(value: object) -> str:
    """Text as it is, anything else as JSON. Long values are cut off."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) > MAX_VALUE_LENGTH:
        return text[:MAX_VALUE_LENGTH] + "..."
    return text
