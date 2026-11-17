"""Read-only access to the AIS database.

The database lives on another server. Its tables, indexes and data already exist, so this
module only connects and runs SELECT queries.
"""

import atexit
import os
from functools import cache

from psycopg_pool import ConnectionPool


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


def query_db(sql: str) -> list[dict]:
    """Runs a SELECT and returns each row as a JSON-style dict.

    Postgres builds the JSON itself (to_jsonb), so timestamps and numbers come back in the
    same form whatever columns the query selects.
    """
    wrapped = f"SELECT to_jsonb(t) FROM ({sql.strip().rstrip(';')}) t"
    with pool().connection() as connection:
        return [row[0] for row in connection.execute(wrapped).fetchall()]


def fetch_all(sql: str) -> list[tuple]:
    with pool().connection() as connection:
        return connection.execute(sql).fetchall()


# The three lists below never change while the server runs, so each is loaded only once.

@cache
def load_vessel_names() -> list[str]:
    rows = fetch_all(
        "SELECT DISTINCT BTRIM(name) FROM ais_all "
        "WHERE name IS NOT NULL AND BTRIM(name) <> '' ORDER BY BTRIM(name)"
    )
    return [row[0] for row in rows]


@cache
def load_ship_types() -> list[str]:
    rows = fetch_all(
        "SELECT DISTINCT BTRIM(ship_type) FROM ais_all "
        "WHERE ship_type IS NOT NULL AND BTRIM(ship_type) <> '' ORDER BY BTRIM(ship_type)"
    )
    return [row[0] for row in rows]


@cache
def load_zone_names() -> dict[str, list[str]]:
    """Every zone name with its other spellings: {"KOEBENHAVN": ["Copenhagen", ...], ...}."""
    rows = fetch_all(
        "SELECT BTRIM(name), COALESCE(asciiname, ''), COALESCE(alternatenames, '') FROM zone "
        "WHERE name IS NOT NULL AND BTRIM(name) <> '' "
        "AND latitude IS NOT NULL AND longitude IS NOT NULL ORDER BY BTRIM(name)"
    )
    zones = {}
    for name, ascii_name, alternate_names in rows:
        spellings = [ascii_name, *alternate_names.split(",")]
        zones[name] = [spelling.strip() for spelling in spellings if spelling.strip()]
    return zones


# Schema description given to the LLM prompts that validate SQL.
TABLE_METADATA = """
        Table: ais_all
        Purpose: one row per AIS position report (Danish waters), covering 2026-09-08 to 2026-09-14.
        The data contains duplicate rows for the same vessel and timestamp, so results should be
        deduplicated per vessel.

        Columns:
        - ts_raw                  TIMESTAMP (no time zone)  When the position report was recorded
        - type_of_mobile          TEXT              AIS transponder class, e.g. 'Class A', 'Class B'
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
        - data_source_type        TEXT              Data source, e.g. 'AIS'
        - size_a, size_b, size_c, size_d  DOUBLE PRECISION  Distances in metres from the GPS antenna to bow, stern, port and starboard

        Table: zone
        Purpose: named geographic reference points used by spatial AIS filters.
        Columns: name TEXT, asciiname TEXT, alternatenames TEXT, latitude DOUBLE PRECISION,
        longitude DOUBLE PRECISION, geom POINT (SRID 4326).
        Zone filters match AIS positions within 10,000 metres of the named point using
        ST_DWithin on geography values; do not replace this with a text-only zone comparison.

        Notes:
        - Skagerrak is not a column; it is an area, roughly latitude 57.0-59.0 and longitude 8.0-11.0.
        - "Southwest" corresponds to a course of roughly 202.5-247.5 degrees.
        - The data only covers 2026-09-08 to 2026-09-14, so relative time ranges like "last 24 hours" will return no rows.
    """
