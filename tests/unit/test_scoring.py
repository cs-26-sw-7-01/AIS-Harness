"""The golden set, the stored form of returned rows, and pass/fail. No network."""

import json

from benchmark.scoring import MAX_STORED_ROWS, golden_set, golden_sha256, passes, rows_sha256, stored_rows

EXPECTED = [{"mmsi": 266331000, "callsign": "SLDW"}]


def test_passes_only_on_exactly_the_expected_rows():
    # Column order within a row does not matter.
    assert passes(EXPECTED, stored_rows([{"callsign": "SLDW", "mmsi": 266331000}]))
    assert not passes(EXPECTED, stored_rows([{"mmsi": 266331000}]))
    assert not passes(EXPECTED, stored_rows([{"mmsi": 266331000, "callsign": "SLDW", "imo": "1"}]))
    assert not passes(EXPECTED, stored_rows([]))
    # The same row twice is not the expected single row.
    assert not passes(EXPECTED, stored_rows(EXPECTED + EXPECTED))
    # No result at all: the question failed with an error.
    assert not passes(EXPECTED, None)


def test_origin_is_checked_against_the_golden_expectation():
    returned = stored_rows(EXPECTED)

    assert passes(EXPECTED, returned, "generated", "generated")
    assert not passes(EXPECTED, returned, "generated", "cached")
    assert not passes(EXPECTED, returned, "generated", None)
    assert passes(EXPECTED, returned, None, "cached")


def test_origin_is_not_checked_without_a_golden_baseline():
    assert passes(EXPECTED, stored_rows(EXPECTED), None, "cached")


def test_row_order_matters_and_numbers_are_compared_as_json():
    first, second = {"mmsi": 1}, {"mmsi": 2}
    assert not passes([first, second], stored_rows([second, first]))
    # In Python 1 == 1.0 == True, but as JSON these are different values.
    assert not passes([{"length": 1}], stored_rows([{"length": 1.0}]))
    assert not passes([{"length": 1}], stored_rows([{"length": True}]))


def test_hash_does_not_depend_on_key_order():
    a = json.loads('[{"length": 229, "width": 32}]')
    b = json.loads('[{"width": 32, "length": 229}]')
    assert rows_sha256(a) == rows_sha256(b)
    assert rows_sha256(a) != rows_sha256([])


def test_small_results_are_stored_row_by_row():
    rows = [{"mmsi": number} for number in range(MAX_STORED_ROWS)]
    assert stored_rows(rows) == {"row_count": MAX_STORED_ROWS, "sha256": rows_sha256(rows), "rows": rows}


def test_large_results_keep_distinct_rows_with_counts():
    common, rare = {"length": 229, "width": 32}, {"length": 230, "width": 32}
    large = [common] * (MAX_STORED_ROWS + 500) + [rare, common]
    stored = stored_rows(large)

    assert stored["row_count"] == MAX_STORED_ROWS + 502
    assert "rows" not in stored
    assert stored["distinct"] == {
        "count": 2,
        "rows": [{"row": common, "count": MAX_STORED_ROWS + 501}, {"row": rare, "count": 1}],
    }
    # Still scored exactly: equal to itself, not to the single expected row.
    assert passes(large, stored)
    assert not passes([common], stored)


def test_distinct_rows_are_capped():
    large = [{"mmsi": number} for number in range(MAX_STORED_ROWS + 7)]
    distinct = stored_rows(large)["distinct"]

    assert distinct["count"] == MAX_STORED_ROWS + 7
    assert len(distinct["rows"]) == MAX_STORED_ROWS
    assert all(entry["count"] == 1 for entry in distinct["rows"])


def test_golden_set_loads_with_unique_ids():
    golden = golden_set()
    assert len(golden) == 110
    assert len({question["id"] for question in golden}) == 110
    assert all(set(question) == {"id", "question", "expected_data", "expected_origin"} for question in golden)
    assert all(question["expected_origin"] in {"cached", "generated"} for question in golden[:100])
    assert all(question["expected_origin"] is None for question in golden[100:])
    assert {
        question["id"] for question in golden[:100] if question["expected_origin"] == "cached"
    } == {
        "q004", "q011", "q012", "q024", "q026", "q027", "q028", "q030", "q032",
        "q033", "q036", "q037", "q038", "q039", "q040", "q041", "q051", "q052",
        "q054", "q055", "q057", "q058", "q059", "q060", "q061", "q062", "q063",
        "q064", "q065", "q066", "q067", "q068", "q069", "q070", "q071", "q074",
        "q075", "q076", "q077", "q079", "q081", "q082", "q083", "q084", "q086",
        "q087", "q088", "q092", "q096", "q097", "q098", "q099", "q100",
    }
    assert golden[0]["expected_origin"] == "generated"
    assert golden[3]["expected_origin"] == "cached"
    assert len(golden_set(limit=3)) == 3
    assert len(golden_sha256()) == 64
