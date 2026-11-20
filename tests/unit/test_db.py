import re
from pathlib import Path

import pytest

import src.core.db as db

RUST_SCHEMA = Path("/home/user/rust-ref/crates/q2sql/src/database/schema.rs")


class FakeConnection:
    """Stands in for a pooled connection: remembers the SQL and returns fixed rows."""
    def __init__(self, rows, executed):
        self.rows, self.executed = rows, executed

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql):
        self.executed.append(sql)
        if isinstance(self.rows, Exception):
            raise self.rows
        return self

    def fetchall(self):
        return self.rows


@pytest.fixture
def fake_db(monkeypatch):
    state = {"rows": [], "executed": [], "recorded": []}

    class FakePool:
        def connection(self):
            return FakeConnection(state["rows"], state["executed"])

    monkeypatch.setattr(db, "pool", lambda: FakePool())
    monkeypatch.setattr(db, "record_db_query", lambda *args: state["recorded"].append(args))
    for loader in (db.load_vessel_names, db.load_ship_types, db.load_zone_names):
        loader.cache_clear()
    yield state
    for loader in (db.load_vessel_names, db.load_ship_types, db.load_zone_names):
        loader.cache_clear()


def test_query_db_wraps_rows_as_json_and_records_the_query(fake_db):
    fake_db["rows"] = [({"mmsi": 1},), ({"mmsi": 2},)]
    assert db.query_db("SELECT mmsi FROM ais_all;", "validation") == [{"mmsi": 1}, {"mmsi": 2}]
    assert fake_db["executed"] == ["SELECT to_jsonb(t) FROM (SELECT mmsi FROM ais_all) t"]
    [(purpose, ms, ok, rows)] = fake_db["recorded"]
    assert (purpose, ok, rows) == ("validation", True, 2)
    assert ms >= 0


def test_a_failed_query_is_recorded_and_raised(fake_db):
    fake_db["rows"] = RuntimeError("connection lost")
    with pytest.raises(RuntimeError):
        db.query_db("SELECT 1")
    assert [(purpose, ok, rows) for purpose, _, ok, rows in fake_db["recorded"]] == [("query", False, None)]


def test_vessel_catalogs_come_from_the_vessels_view(fake_db):
    fake_db["rows"] = [("RODSAND",)]
    assert db.load_vessel_names() == ["RODSAND"]
    assert db.load_ship_types() == ["RODSAND"]
    assert all("FROM vessels" in sql for sql in fake_db["executed"])
    assert [entry[0] for entry in fake_db["recorded"]] == ["load_vessel_names", "load_ship_types"]


def test_zone_catalog_lists_other_spellings(fake_db):
    fake_db["rows"] = [("AALBORG", "Aalborg", "Olborg, Alborg,")]
    assert db.load_zone_names() == {"AALBORG": ["Aalborg", "Olborg", "Alborg"]}


def test_table_metadata_is_copied_word_for_word_from_rust():
    if not RUST_SCHEMA.exists():
        pytest.skip("Rust reference not available")
    rust = re.search(r'r#"(.*?)"#;', RUST_SCHEMA.read_text(), re.S).group(1)
    assert db.TABLE_METADATA == rust
