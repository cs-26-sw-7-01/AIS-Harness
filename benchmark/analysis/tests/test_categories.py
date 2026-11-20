import pytest

import results
from benchmark.analysis.categories import lookup_key, requested_data, temporal

# (question, expected row, static or time-dependent, lookup key, requested data)
CASES = [
    ("what is the mmsi of the vessel STENA GERMANICA", {"mmsi": 1}, "static", "name", "identity"),
    ("call sign for mmsi 636091995", {"callsign": "A8VF7"}, "static", "mmsi", "identity"),
    ("I'm on the bridge and need the call sign of the vessel AIDABELLA", {"callsign": "ICGS"}, "static", "name", "identity"),
    ("which ship has call sign SLDW, show its name", {"name": "STENA GERMANICA"}, "static", "call sign", "identity"),
    ("what is the call sign of the vessel with IMO 9380673", {"callsign": "9LU2058"}, "static", "imo", "identity"),
    ("what is the IMO number of the ship LADY ELA", {"imo": "9511442"}, "static", "name", "identity"),
    ("what is the IMO number of the vessel with mmsi 247229700", {"imo": "9362542"}, "static", "mmsi", "identity"),
    ("how long is the vessel with mmsi 667001255", {"length": 228}, "static", "mmsi", "dimensions"),
    ("what kind of vessel is GOTE II", {"ship_type": "SAR"}, "static", "name", "classification"),
    ("where was the vessel WISMAR on 2026-09-08 at 23:01:44, show latitude and longitude",
     {"latitude": 54.6, "longitude": 11.3}, "time-dependent", "name", "position"),
    ("show the navigational status and speed over ground of WADDENSTROOM on 2026-09-08 at 23:01:44",
     {"nav_status": "Under way using engine", "sog": 0}, "time-dependent", "name", "motion + status"),
    ("what is the ETA of CORAL MONACTIS on 2026-09-08 at 20:00:58",
     {"eta": "10/09/2026 15:00:00"}, "time-dependent", "name", "voyage"),
    ("how many position reports were recorded near Esbjerg on 2026-09-08",
     {"count": 314929}, "time-dependent", "zone", "count"),
    ("show the name and speed over ground of the fastest vessel near Gedser on 2026-09-13",
     {"name": "DANPILOT INDIA", "sog": 22.2}, "time-dependent", "zone", "identity + motion"),
]


@pytest.mark.parametrize("text, expected, time, key, data", CASES)
def test_categories_come_from_the_question_and_its_expected_columns(text, expected, time, key, data):
    question = {"id": "q", "question": text, "expected_data": [expected]}
    assert (temporal(question), lookup_key(question), requested_data(question)) == (time, key, data)


def test_every_golden_question_gets_a_known_data_category():
    for question in results.golden_set():
        assert "other" not in requested_data(question), question["id"]
