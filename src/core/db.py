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


def fetch_all(sql: str, purpose: str) -> list[tuple]:
    """Runs one query and records it (purpose, time, row count) in the current report."""
    started = time.perf_counter()
    rows = None
    try:
        with pool().connection() as connection:
            rows = connection.execute(sql).fetchall()
        return rows
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        record_db_query(purpose, elapsed_ms, rows is not None, None if rows is None else len(rows))


def query_db(sql: str, purpose: str = "query") -> list[dict]:
    """Runs a SELECT and returns each row as a JSON-style dict.

    Postgres builds the JSON itself (to_jsonb), so timestamps and numbers come back in the
    same form whatever columns the query selects.
    """
    wrapped = f"SELECT to_jsonb(t) FROM ({sql.strip().rstrip(';')}) t"
    return [row[0] for row in fetch_all(wrapped, purpose)]


# The three lists below never change while the server runs, so each is loaded only once.
# Names and ship types come from the small `vessels` view (one row per vessel), which is
# much faster than scanning every position report in ais_all.

@cache
def load_vessel_names() -> list[str]:
    rows = fetch_all("SELECT DISTINCT name FROM vessels WHERE name IS NOT NULL ORDER BY name", "load_vessel_names")
    return [row[0] for row in rows]


@cache
def load_ship_types() -> list[str]:
    rows = fetch_all(
        "SELECT DISTINCT ship_type FROM vessels WHERE ship_type IS NOT NULL ORDER BY ship_type",
        "load_ship_types",
    )
    return [row[0] for row in rows]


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
# Copied word for word from the Rust schema.rs.
TABLE_METADATA = """
        View: public.ais_all
        Purpose: one row per AIS position report from a vessel (Danish waters), covering
        2026-09-08 to 2026-09-14. Only vessels are included: every report comes from a Class A or
        Class B transponder. Base stations, aids to navigation, SAR aircraft and emergency beacons
        were removed.
        A UNION ALL view over daily public tables named "aisdk-YYYY-MM-DD".
        The data contains duplicate rows for the same vessel and timestamp, so results should be
        deduplicated per vessel.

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
