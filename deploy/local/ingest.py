"""Loads AIS data into the local database. `uv run deploy/cluster.py ingest` runs it in the cluster:

    python -m deploy.local.ingest                                    the newest 3 days, the first hour of each
    python -m deploy.local.ingest --last 7                           the newest 7 days
    python -m deploy.local.ingest --from 2026-09-08 --to 2026-09-14  those days and every day between them
    python -m deploy.local.ingest 2026-09-10 --hours 24              one day, all of it

The newest days are the newest the Danish Maritime Authority has published, which is a few days
before today. 2026-09-08 to 2026-09-14 are the days in production's database, which the app's
description of the data names (TABLE_METADATA in src/core/db.py) and the benchmark asks about.

For each day it streams aisdk-<day>.zip from the Danish Maritime Authority and keeps the vessel
reports (Class A and B) of the day's first --hours hours. The file is decompressed while it
downloads and never saved, so a few hours need only a small part of its 650 MB. The reports go
into the table "aisdk-<day>" with the day's CHECK constraint and the five indexes the app relies
on. Then the view ais_all is rebuilt over every day, the materialized view vessels is rebuilt,
and the zones are loaded: every place in Denmark from GeoNames, as in production. The tables,
views and indexes are the production database's (see TABLE_METADATA in src/core/db.py).
"""

import argparse
import csv
import io
import os
import time
import zipfile
import zlib
from datetime import date, timedelta
from itertools import chain

import httpx
import psycopg
from psycopg import sql

AIS_URL = "http://aisdata.ais.dk/aisdk-{day}.zip"
ZONES_URL = "https://download.geonames.org/export/dump/DK.zip"
NEWEST_DAYS = 3  # how many days to load when no days are given

# CSV column -> table column. "Data source type" is left out, as in production.
COLUMNS = {
    "# Timestamp": "ts_raw", "Type of mobile": "type_of_mobile", "MMSI": "mmsi", "Latitude": "latitude",
    "Longitude": "longitude", "Navigational status": "nav_status", "ROT": "rot", "SOG": "sog", "COG": "cog",
    "Heading": "heading", "IMO": "imo", "Callsign": "callsign", "Name": "name", "Ship type": "ship_type",
    "Cargo type": "cargo_type", "Width": "width", "Length": "length",
    "Type of position fixing device": "position_fixing_device", "Draught": "draught", "Destination": "destination",
    "ETA": "eta", "A": "size_a", "B": "size_b", "C": "size_c", "D": "size_d",
}
NUMBERS = {"latitude", "longitude", "rot", "sog", "cog", "heading", "width", "length", "draught",
           "size_a", "size_b", "size_c", "size_d"}
TYPES = {column: "double precision" if column in NUMBERS else "text" for column in COLUMNS.values()}
TYPES.update(ts_raw="timestamp", mmsi="bigint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("days", nargs="*", type=date.fromisoformat, default=[], help="days to load, such as 2026-09-14")
    which.add_argument("--from", dest="start", type=date.fromisoformat, metavar="DAY",
                       help="the first day of a range, given with --to")
    which.add_argument("--last", type=int, metavar="N", help=f"the newest N days with data (default: {NEWEST_DAYS})")
    parser.add_argument("--to", dest="end", type=date.fromisoformat, metavar="DAY", help="the last day of the range")
    parser.add_argument("--hours", type=int, default=1, help="the first N hours of each day; 24 is the whole day")
    args = parser.parse_args()
    check_days(parser, args)
    days = days_to_load(args)

    with psycopg.connect(host=os.environ["DB_HOST"], port=os.environ["DB_PORT"], dbname=os.environ["DB_NAME"],
                         user=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"], autocommit=True) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS postgis")
        # Both are built on the daily tables, which cannot be replaced while they exist.
        db.execute("DROP MATERIALIZED VIEW IF EXISTS vessels")
        db.execute("DROP VIEW IF EXISTS ais_all")
        try:
            for day in days:
                load_day(db, day, args.hours)
        finally:
            # Also after a failure: the day that failed keeps its old table, so the app keeps working.
            if create_ais_all(db):
                create_vessels(db)
        load_zones(db)
    print("Done.", flush=True)


# ---- Which days ----

def check_days(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """What argparse cannot check itself. deploy/cluster.py checks the same, before the Job starts."""
    if (args.start is None) != (args.end is None):
        parser.error("--from and --to go together")
    if args.start and args.end < args.start:
        parser.error("--to is before --from")
    if args.last is not None and args.last < 1:
        parser.error("--last needs 1 or more")


def days_to_load(args: argparse.Namespace) -> list[date]:
    """The days given, every day from --from to --to, or else the newest --last days with data.
    All are checked first, so that a missing day stops the ingestion before anything changes."""
    if args.days:
        days = args.days
    elif args.start:
        days = [args.start + timedelta(days=n) for n in range((args.end - args.start).days + 1)]
    else:
        newest = newest_day()
        days = [newest - timedelta(days=n) for n in reversed(range(args.last or NEWEST_DAYS))]
    missing = [str(day) for day in days if not published(day)]
    if missing:
        raise SystemExit(f"The Danish Maritime Authority has no file for {', '.join(missing)} (yet).")
    return days


def newest_day() -> date:
    """The newest day the Danish Maritime Authority has published. It publishes each day a few days later."""
    day = date.today()
    for _ in range(30):
        if published(day):
            print(f"The newest day with data is {day}.", flush=True)
            return day
        day -= timedelta(days=1)
    raise SystemExit("The Danish Maritime Authority has published none of the last 30 days.")


def published(day: date) -> bool:
    response = httpx.head(AIS_URL.format(day=day), timeout=60, follow_redirects=True)
    if response.status_code == 404:
        return False
    response.raise_for_status()
    return True


# ---- AIS reports ----

def load_day(db: psycopg.Connection, day: date, hours: int) -> None:
    table = sql.Identifier(f"aisdk-{day}")
    started = time.time()
    print(f"aisdk-{day}: loading 00:00 to {hours:02}:00 ...", flush=True)
    with db.transaction():
        db.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
        db.execute(sql.SQL("CREATE TABLE {} ({})").format(table, sql.SQL(", ").join(
            sql.SQL("{} {}").format(sql.Identifier(column), sql.SQL(kind)) for column, kind in TYPES.items())))
        db.execute("SET LOCAL datestyle = 'ISO, DMY'")  # the file writes 14/09/2026 00:00:00
        rows = 0
        copy_into = sql.SQL("COPY {} FROM STDIN").format(table)
        with db.cursor().copy(copy_into) as copy:
            for row in vessel_reports(day, hours):
                copy.write_row(row)
                rows += 1
        add_constraint_and_indexes(db, day)
    print(f"aisdk-{day}: {rows:,} vessel reports in {time.time() - started:.0f} s", flush=True)


def vessel_reports(day: date, hours: int):
    """The day's Class A and B reports from its first `hours` hours, in table column order."""
    reader = csv.reader(zip_lines(AIS_URL.format(day=day)))
    header = next(reader)
    positions = [header.index(name) for name in COLUMNS]
    day_text, later = day.strftime("%d/%m/%Y"), 0
    for fields in reader:
        if len(fields) != len(header) or not fields[0].startswith(day_text):
            continue
        if int(fields[0][11:13]) >= hours:
            # The file is in time order: a long run of later reports means the hours are done.
            later += 1
            if later > 10_000:
                return
            continue
        later = 0
        if fields[1] in ("Class A", "Class B"):
            yield [value(column, fields[i]) for column, i in zip(COLUMNS.values(), positions)]


def value(column: str, text: str) -> str | None:
    """The field as COPY expects it, or None (NULL) when it is empty or not a valid number."""
    text = text.strip()
    if not text:
        return None
    if column in NUMBERS:
        try:
            float(text)
        except ValueError:
            return None
    if column == "mmsi" and not text.isdigit():
        return None
    return text


def zip_lines(url: str):
    """The lines of the first file in a zip, decompressed while downloading. Stopping early
    closes the download, so only the part that is read is fetched."""
    with httpx.stream("GET", url, timeout=60, follow_redirects=True) as response:
        if response.status_code == 404:
            raise SystemExit(f"There is no {url}: the Danish Maritime Authority has no file for that day (yet).")
        response.raise_for_status()
        chunks = response.iter_bytes(1 << 20)
        head = b""
        for chunk in chunks:
            head += chunk
            if len(head) >= 30:
                break
        # The local file header: a signature, then the compression method (8 = deflate).
        if head[:4] != b"PK\x03\x04" or int.from_bytes(head[8:10], "little") != 8:
            raise SystemExit(f"{url} is not a zip file with a deflated first file")
        start = 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
        while len(head) < start:
            head += next(chunks)
        inflate, rest = zlib.decompressobj(-zlib.MAX_WBITS), b""
        for chunk in chain([head[start:]], chunks):
            rest += inflate.decompress(chunk)
            *lines, rest = rest.split(b"\n")
            for line in lines:
                yield line.decode("utf-8", "replace")
            if inflate.eof:
                break
        if rest:
            yield rest.decode("utf-8", "replace")


def add_constraint_and_indexes(db: psycopg.Connection, day: date) -> None:
    """The production table's day bound (so a time filter skips other days) and its five indexes."""
    name = f"aisdk-{day}"
    table = sql.Identifier(name)
    db.execute(sql.SQL("ALTER TABLE {} ADD CONSTRAINT {} CHECK (ts_raw >= {} AND ts_raw < {})").format(
        table, sql.Identifier(f"{name}_ts_raw_day"), sql.Literal(day), sql.Literal(day + timedelta(days=1))))
    for suffix, method, columns in [("mmsi_idx", "btree", "mmsi"), ("name_mmsi_idx", "btree", "name, mmsi"),
                                    ("sog_idx", "btree", "sog"), ("ts_raw_brin", "brin", "ts_raw")]:
        db.execute(sql.SQL("CREATE INDEX {} ON {} USING {} ({})").format(
            sql.Identifier(f"{name}_{suffix}"), table, sql.SQL(method), sql.SQL(columns)))
    # Must stay identical to REPORT_POSITION in src/sql_generation/build_sql.py, or zone filters
    # stop using it.
    db.execute(sql.SQL(
        "CREATE INDEX {} ON {} USING gist ((CASE WHEN latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180 "
        "THEN ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography END))"
    ).format(sql.Identifier(f"{name}_position_gist"), table))
    db.execute(sql.SQL("ANALYZE {}").format(table))


def create_ais_all(db: psycopg.Connection) -> bool:
    """ais_all: a UNION ALL view over every daily table. False when there are none yet."""
    tables = [name for (name,) in db.execute(
        "SELECT relname FROM pg_class WHERE relkind = 'r' AND relnamespace = 'public'::regnamespace "
        "AND relname ~ '^aisdk-\\d{4}-\\d{2}-\\d{2}$' ORDER BY relname")]
    if not tables:
        return False
    columns = sql.SQL(", ").join(sql.Identifier(column) for column in TYPES)
    body = sql.SQL(" UNION ALL ").join(
        sql.SQL("SELECT {} FROM public.{}").format(columns, sql.Identifier(table)) for table in tables)
    db.execute(sql.SQL("CREATE VIEW ais_all AS {}").format(body))
    print(f"ais_all: {len(tables)} days", flush=True)
    return True


def create_vessels(db: psycopg.Connection) -> None:
    """vessels: one row per vessel, each static field its most common known value."""
    known = ", ".join(
        f"CASE WHEN lower(btrim({c})) IN ('', 'unknown', 'undefined', 'unknown value') THEN NULL ELSE btrim({c}) END AS {c}"
        for c in ("name", "callsign", "imo", "ship_type", "type_of_mobile", "cargo_type", "position_fixing_device"))
    most_common = ", ".join(
        f"mode() WITHIN GROUP (ORDER BY {c}) AS {c}"
        for c in ("name", "callsign", "imo", "ship_type", "type_of_mobile", "cargo_type", "position_fixing_device",
                  "length", "width", "size_a", "size_b", "size_c", "size_d"))
    db.execute(f"""
        CREATE MATERIALIZED VIEW vessels AS
        WITH known AS (SELECT mmsi, ts_raw, {known}, length, width, size_a, size_b, size_c, size_d FROM ais_all)
        SELECT mmsi, {most_common}, count(*) AS report_count, min(ts_raw) AS first_seen, max(ts_raw) AS last_seen
        FROM known GROUP BY mmsi""")
    db.execute("CREATE UNIQUE INDEX vessels_mmsi_idx ON vessels (mmsi)")
    for column in ("name", "callsign", "imo", "ship_type"):
        db.execute(f"CREATE INDEX vessels_{column}_idx ON vessels ({column})")
    db.execute("ANALYZE vessels")
    count = db.execute("SELECT count(*) FROM vessels").fetchone()[0]
    print(f"vessels: {count:,} vessels", flush=True)


# ---- Zones ----

def load_zones(db: psycopg.Connection) -> None:
    """Every place in Denmark (towns, ports, bays, straits), which zone filters match ("near Esbjerg")."""
    archive = zipfile.ZipFile(io.BytesIO(httpx.get(ZONES_URL, timeout=60, follow_redirects=True).content))
    places = [line.split("\t") for line in archive.read("DK.txt").decode("utf-8").splitlines()]
    with db.transaction():
        db.execute("CREATE TABLE IF NOT EXISTS zone (name text, asciiname text, alternatenames text, "
                   "latitude double precision, longitude double precision, geom geometry(Point, 4326))")
        db.execute("TRUNCATE zone")
        with db.cursor().copy("COPY zone (name, asciiname, alternatenames, latitude, longitude) FROM STDIN") as copy:
            for place in places:
                copy.write_row(place[1:6])
        db.execute("UPDATE zone SET geom = ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)")
        db.execute("CREATE INDEX IF NOT EXISTS zone_name_idx ON zone (name)")
    count = db.execute("SELECT count(*) FROM zone").fetchone()[0]
    print(f"zone: {count:,} places", flush=True)


if __name__ == "__main__":
    main()
