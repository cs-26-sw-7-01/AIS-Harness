"""The golden set, how returned rows are kept in the result files, and the scorer.

The scorer works on the stored form of the rows, so the score always matches what the
run file holds.
"""

import hashlib
import json
from pathlib import Path

GOLDEN_FILE = Path(__file__).parent / "golden_sample.json"

# Results with more rows than this are stored as distinct rows with counts.
MAX_STORED_ROWS = 1000


def golden_set(limit: int | None = None) -> list[dict]:
    """The golden questions: [{"id": ..., "question": ..., "expected_data": [...]}, ...]."""
    return json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))[:limit]


def golden_sha256() -> str:
    """Hash of the golden file, stored with every result so a changed golden set is noticed."""
    return hashlib.sha256(GOLDEN_FILE.read_bytes()).hexdigest()


def rows_sha256(rows: list) -> str:
    """SHA-256 of the rows as compact JSON with sorted keys, so equal rows give the same hash."""
    return hashlib.sha256(compact_json(rows).encode("utf-8")).hexdigest()


def compact_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def stored_rows(rows: list) -> dict:
    """The rows a query returned, in the form the result files keep them.

    Up to MAX_STORED_ROWS rows:  {"row_count", "sha256", "rows": [...]}
    Above that:                  {"row_count", "sha256", "distinct": {"count", "rows": [{"row", "count"}]}}
    """
    stored = {"row_count": len(rows), "sha256": rows_sha256(rows)}
    if len(rows) <= MAX_STORED_ROWS:
        stored["rows"] = rows
        return stored

    # A wrong query can return the same few rows tens of thousands of times, so keep each
    # different row once with its count. Only the first MAX_STORED_ROWS different rows are kept.
    counts: dict[str, dict] = {}
    kept = []
    for row in rows:
        key = compact_json(row)
        if key not in counts:
            counts[key] = {"row": row, "count": 0}
            if len(kept) < MAX_STORED_ROWS:
                kept.append(counts[key])
        counts[key]["count"] += 1
    stored["distinct"] = {"count": len(counts), "rows": kept}
    return stored


def passes(expected: list, returned: dict | None) -> bool:
    """The scorer: a question passes when the returned rows are exactly the expected rows,
    with the same columns and values in the same order. No result (an error) is a fail.

    Compared through the hash, which works for both stored forms. It is also stricter than
    Python's `==`, where 1 == 1.0 == True: as JSON those are three different values.
    """
    if returned is None:
        return False
    return returned["row_count"] == len(expected) and returned["sha256"] == rows_sha256(expected)
