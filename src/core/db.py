"""Read-only access to the AIS database.

The database lives on another server. Its tables, indexes and data already exist, so this
module only connects and runs SELECT queries.
"""

import atexit
import os
import time
from functools import cache

from psycopg_pool import ConnectionPool

from benchmark.report import record_db_query


@cache
def pool() -> ConnectionPool:
    """One connection pool for the whole process, opened on first use.

    Reusing connections avoids a new network handshake for every query. The connections
    are read-only, so not even SQL written by an LLM can change the data.
    """
    connections = ConnectionPool(
        kwargs={
            "host": os.environ["DB_HOST"],
            "port": os.environ["DB_PORT"],
            "dbname": os.environ["DB_NAME"],
            "user": os.environ["DB_USER"],
            "password": os.environ["DB_PASSWORD"],
            "options": "-c default_transaction_read_only=on",
        },
        min_size=1,
        max_size=10,
        open=True,
    )
    # Close the pool's background threads cleanly when the program ends.
    atexit.register(connections.close)
    return connections


def fetch_all(sql: str, purpose: str, params: tuple | None = None) -> list[tuple]:
    """Runs one query and records it (purpose, time, row count) in the current report."""
    started = time.perf_counter()
    waited = None
    rows = None
    try:
        with pool().connection() as connection:
            # The time spent waiting for a free connection: under load, every copy's ten are busy.
            waited = time.perf_counter()
            query = connection.execute(sql) if params is None else connection.execute(sql, params)
            rows = query.fetchall()
        return rows
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        wait_ms = None if waited is None else (waited - started) * 1000
        record_db_query(purpose, elapsed_ms, rows is not None, None if rows is None else len(rows), wait_ms=wait_ms)


def query_db(sql: str, purpose: str = "query") -> list[dict]:
    """Runs a SELECT and returns each row as a JSON-style dict.

    Postgres builds the JSON itself (to_jsonb), so timestamps and numbers come back in the
    same form whatever columns the query selects.
    """
    wrapped = f"SELECT to_jsonb(t) FROM ({sql.strip().rstrip(';')}) t"
    return [row[0] for row in fetch_all(wrapped, purpose)]


# These catalogs never change while the server runs, so each is loaded only once. The
# `vessels` view has one row per vessel, which is much faster to scan than ais_all.

def load_vessel_catalog(column: str, purpose: str) -> list[str]:
    """Load distinct values from an explicitly allowed static text column."""
    if column not in {"name", "ship_type", "cargo_type",
                      "type_of_mobile", "position_fixing_device"}:
        raise ValueError(f"'{column}' is not a vessel catalog column")
    rows = fetch_all(
        f"SELECT DISTINCT {column} FROM vessels "
        f"WHERE {column} IS NOT NULL AND BTRIM({column}) <> '' ORDER BY {column}",
        purpose,
    )
    return [row[0] for row in rows]

@cache
def load_vessel_names() -> list[str]:
    return load_vessel_catalog("name", "load_vessel_names")


@cache
def load_ship_types() -> list[str]:
    return load_vessel_catalog("ship_type", "load_ship_types")


@cache
def load_cargo_types() -> list[str]:
    return load_vessel_catalog("cargo_type", "load_cargo_types")


@cache
def load_type_of_mobile_values() -> list[str]:
    return load_vessel_catalog("type_of_mobile", "load_type_of_mobile_values")


@cache
def load_position_fixing_devices() -> list[str]:
    return load_vessel_catalog("position_fixing_device", "load_position_fixing_devices")


def vessel_identifier_exists(field: str, value: str | int) -> bool:
    """Check an explicitly parsed identifier using the view's indexed columns."""
    columns = {"mmsi": "mmsi", "callsign": "callsign", "imo": "imo"}
    column = columns.get(field)
    if column is None:
        raise ValueError(f"'{field}' is not an indexed vessel identifier")
    return bool(fetch_all(
        f"SELECT EXISTS (SELECT 1 FROM vessels WHERE {column} = %s)",
        f"validate_vessel_{column}",
        (value,),
    )[0][0])


@cache
def load_zone_names() -> dict[str, list[str]]:
    """Every zone name with its other spellings: {"KOEBENHAVN": ["Copenhagen", ...], ...}."""
    rows = fetch_all(
        "SELECT BTRIM(name), COALESCE(asciiname, ''), COALESCE(alternatenames, '') FROM zone "
        "WHERE name IS NOT NULL AND BTRIM(name) <> '' "
        "AND latitude IS NOT NULL AND longitude IS NOT NULL ORDER BY BTRIM(name)",
        "load_zone_names",
    )
    zones = {}
    for name, ascii_name, alternate_names in rows:
        spellings = [ascii_name, *alternate_names.split(",")]
        zones[name] = [spelling.strip() for spelling in spellings if spelling.strip()]
    return zones


# Schema description given to the LLM prompts that generate and validate SQL.
TABLE_METADATA = """
        View: public.ais_all
        Purpose: one row per AIS position report from a vessel (Danish waters), covering
        2026-09-08 to 2026-09-14. Only vessels are included: every report comes from a Class A or
        Class B transponder. Base stations, aids to navigation, SAR aircraft and emergency beacons
        were removed.
        A UNION ALL view over daily public tables named "aisdk-YYYY-MM-DD".
        A vessel can have several rows for the same timestamp. List each vessel once
        (deduplicate per vessel), but count position reports as rows.

        Columns:
        - ts_raw                  TIMESTAMP (no time zone)  When the position report was recorded
        - type_of_mobile          TEXT              AIS transponder class: 'Class A' or 'Class B'
        - mmsi                    BIGINT            Unique vessel identifier (Maritime Mobile Service Identity)
        - latitude                DOUBLE PRECISION  Latitude in decimal degrees (WGS84)
        - longitude               DOUBLE PRECISION  Longitude in decimal degrees (WGS84)
        - nav_status              TEXT              Navigational status, e.g. 'Under way using engine', 'Moored', 'Engaged in fishing', 'Restricted maneuverability'
        - rot                     DOUBLE PRECISION  Rate of turn
        - sog                     DOUBLE PRECISION  Speed over ground in knots
        - cog                     DOUBLE PRECISION  Course over ground in degrees, 0-360 (0 = north, 90 = east, 180 = south, 270 = west). The direction the vessel is actually moving.
        - heading                 DOUBLE PRECISION  True heading in degrees, 0-360. The direction the bow points, which can differ from cog.
        - imo                     TEXT              IMO ship number ('Unknown' if not available)
        - callsign                TEXT              Radio call sign
        - name                    TEXT              Vessel name
        - ship_type               TEXT              Vessel category, e.g. 'Cargo', 'Tanker', 'Passenger', 'Fishing', 'Pleasure'
        - cargo_type              TEXT              Cargo classification, often NULL
        - width                   DOUBLE PRECISION  Vessel width in metres
        - length                  DOUBLE PRECISION  Vessel length in metres
        - position_fixing_device  TEXT              Positioning device, e.g. 'GPS'
        - draught                 DOUBLE PRECISION  Draught in metres
        - destination             TEXT              Reported destination (free text)
        - eta                     TEXT              Estimated time of arrival, formatted DD/MM/YYYY HH:MM:SS
        - size_a, size_b, size_c, size_d  DOUBLE PRECISION  Distances in metres from the GPS antenna to bow, stern, port and starboard

        Materialized view: public.vessels
        Purpose: one row per vessel with its static details, not position reports.
        Columns: mmsi BIGINT (unique), name TEXT, callsign TEXT, imo TEXT, ship_type TEXT,
        type_of_mobile TEXT, cargo_type TEXT, position_fixing_device TEXT,
        length, width, size_a, size_b, size_c, size_d DOUBLE PRECISION,
        report_count BIGINT, first_seen TIMESTAMP, last_seen TIMESTAMP.
        Each static column holds the vessel's most common known value across all its reports;
        empty, 'Unknown', 'Undefined' and 'Unknown value' are ignored and become NULL when a
        vessel never reports a real value. report_count is the vessel's number of reports, and
        first_seen and last_seen are its first and last report times.
        Refreshed explicitly after new data loads; it does not update automatically.
        Btree indexes: mmsi (unique), name, callsign, imo and ship_type.
        Use ais_all for positions, timestamps, speeds, and other report fields, and for fields
        that change during a voyage: nav_status, destination, eta and draught.

        Table: zone
        Purpose: named geographic reference points used by spatial AIS filters.
        Columns: name TEXT, asciiname TEXT, alternatenames TEXT, latitude DOUBLE PRECISION,
        longitude DOUBLE PRECISION, geom POINT (SRID 4326).
        Zone filters match AIS positions within 10,000 metres of the named point using
        ST_DWithin on geography values; do not replace this with a text-only zone comparison.
        A zone name can have several points (Aalborg has two). Match a position once if it is
        near any of them, e.g. with EXISTS; a join on zone would count it once per point.

        Daily-table optimization:
        - Validated CHECK constraints bound ts_raw to each table's calendar day.
          Prefer direct timestamp bounds (ts_raw >= start AND ts_raw < end) for date windows,
          rather than casting ts_raw to date, so excluded daily tables can be skipped.
        - Btree indexes: mmsi, (name, mmsi), and sog. The name/MMSI index supports vessel lookups;
          the sog index supports speed filters and fastest-first ordering.
        - A BRIN index on ts_raw supports timestamp ranges within each day.
        - The GiST position index uses this exact geography expression:
          (CASE WHEN latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180
           THEN ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography END).
          For indexed spatial filtering, use this expression as the AIS position argument
          to ST_DWithin, with a geography reference point and a distance in metres.

        Notes:
        - Skagerrak is not a column; it is an area, roughly latitude 57.0-59.0 and longitude 8.0-11.0.
        - "Southwest" corresponds to a course of roughly 202.5-247.5 degrees.
        - The data only covers 2026-09-08 to 2026-09-14, so relative time ranges like "last 24 hours" will return no rows.
    """
