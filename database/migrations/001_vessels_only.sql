-- Vessels only: rebuild the daily AIS tables without non-vessel reports and without the
-- data_source_type column, recreate ais_all, and replace the vessels materialized view with one
-- row per vessel.
--
-- Run with psql as the owner of the tables (currently "docker"):
--
--   psql -h <host> -p <port> -U docker -d <database> -f database/migrations/001_vessels_only.sql
--
-- Before running:
--   * Take a backup. The removed rows (base stations, aids to navigation, SAR aircraft and
--     emergency transponders) are deleted permanently.
--   * Stop the server. ais_all and vessels do not exist while part 1 runs, so queries fail.
--   * About 7 GB of free disk is needed: one new daily table sits next to its old one until the
--     old one is dropped.
--   * Expect it to take a while: each day is about 18 million rows and five indexes.
--
-- Safety:
--   * The script stops at the first error.
--   * Each day is rebuilt and checked in its own transaction. If a check fails, that day rolls
--     back, keeps its old table, and the script stops.
--   * Rerunning is safe: days that are already rebuilt are skipped.
--   * If it stops partway, ais_all and vessels are missing until it is rerun to completion.

\set ON_ERROR_STOP on
\timing on

SET statement_timeout = 0;
SET lock_timeout = '30s';
SET work_mem = '256MB';
SET maintenance_work_mem = '512MB';
-- Parallel workers share memory through /dev/shm, which is small in a Docker container and has
-- already failed queries on this server with "No space left on device". Run single-threaded.
SET max_parallel_workers_per_gather = 0;
SET max_parallel_maintenance_workers = 0;

-- ---------------------------------------------------------------------------------------------
-- Part 1: rebuild each daily table.
-- ---------------------------------------------------------------------------------------------

-- Only reports from vessels are kept. A vessel carries a Class A or Class B transponder; every
-- other type_of_mobile value is a base station, a navigation aid, an aircraft or a beacon.
CREATE OR REPLACE PROCEDURE pg_temp.rebuild_daily_table(day date)
LANGUAGE plpgsql AS $$
DECLARE
    old_table text := format('aisdk-%s', to_char(day, 'YYYY-MM-DD'));
    new_table text := old_table || '-new';
    expected bigint;
    copied bigint;
BEGIN
    IF to_regclass(format('public.%I', old_table)) IS NULL THEN
        RAISE EXCEPTION 'table % does not exist', old_table;
    END IF;

    -- A table without data_source_type was already rebuilt by an earlier run.
    IF NOT EXISTS (
        SELECT 1 FROM pg_attribute
        WHERE attrelid = format('public.%I', old_table)::regclass
          AND attname = 'data_source_type' AND NOT attisdropped
    ) THEN
        RAISE NOTICE '% is already rebuilt, skipping', old_table;
        RETURN;
    END IF;

    -- Blocks writes, so the count below matches what was copied.
    EXECUTE format('LOCK TABLE public.%I IN SHARE MODE', old_table);
    EXECUTE format('DROP TABLE IF EXISTS public.%I', new_table);

    -- Same columns and order as before, minus data_source_type. Sorting by time keeps the
    -- timestamp BRIN index effective.
    EXECUTE format($sql$
        CREATE TABLE public.%I AS
        SELECT ts_raw, type_of_mobile, mmsi, latitude, longitude, nav_status, rot, sog, cog,
               heading, imo, callsign, name, ship_type, cargo_type, width, length,
               position_fixing_device, draught, destination, eta,
               size_a, size_b, size_c, size_d
        FROM public.%I
        WHERE type_of_mobile IN ('Class A', 'Class B')
        ORDER BY ts_raw
    $sql$, new_table, old_table);

    -- Check before anything is dropped.
    EXECUTE format(
        'SELECT count(*) FROM public.%I WHERE type_of_mobile IN (''Class A'', ''Class B'')',
        old_table) INTO expected;
    EXECUTE format('SELECT count(*) FROM public.%I', new_table) INTO copied;
    IF copied <> expected OR copied = 0 THEN
        RAISE EXCEPTION '%: copied % rows but found % vessel rows; old table kept',
            old_table, copied, expected;
    END IF;

    -- Drop the old table and its indexes, then give the new table the old name.
    EXECUTE format('DROP TABLE public.%I', old_table);
    EXECUTE format('ALTER TABLE public.%I RENAME TO %I', new_table, old_table);

    -- The day bound lets the database skip other days' tables in a time filter.
    EXECUTE format(
        'ALTER TABLE public.%I ADD CONSTRAINT %I CHECK (ts_raw >= %L::timestamp AND ts_raw < %L::timestamp)',
        old_table, old_table || '_ts_raw_day', day::timestamp, (day + 1)::timestamp);

    -- The same indexes as before, with the same names.
    EXECUTE format('CREATE INDEX %I ON public.%I USING btree (mmsi)',
        old_table || '_mmsi_idx', old_table);
    EXECUTE format('CREATE INDEX %I ON public.%I USING btree (name, mmsi)',
        old_table || '_name_mmsi_idx', old_table);
    EXECUTE format('CREATE INDEX %I ON public.%I USING btree (sog)',
        old_table || '_sog_idx', old_table);
    EXECUTE format('CREATE INDEX %I ON public.%I USING brin (ts_raw)',
        old_table || '_ts_raw_brin', old_table);
    -- This expression must stay identical to the one the query builder writes for zone filters
    -- (crates/q2sql/src/sql_generation/build_sql.rs), or those filters stop using the index.
    EXECUTE format($sql$
        CREATE INDEX %I ON public.%I USING gist ((
            CASE WHEN latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180
                 THEN ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography
            END))
    $sql$, old_table || '_position_gist', old_table);

    RAISE NOTICE '%: kept % vessel reports', old_table, copied;
END;
$$;

-- vessels is built on ais_all, which is built on the daily tables, so both must go before any
-- daily table can be dropped. They are recreated in parts 2 and 3.
DROP MATERIALIZED VIEW IF EXISTS public.vessels;
DROP VIEW IF EXISTS public.ais_all;

-- One transaction per day, so a failure keeps the days already done and frees their space.
BEGIN; CALL pg_temp.rebuild_daily_table('2026-09-08'); COMMIT;
BEGIN; CALL pg_temp.rebuild_daily_table('2026-09-09'); COMMIT;
BEGIN; CALL pg_temp.rebuild_daily_table('2026-09-10'); COMMIT;
BEGIN; CALL pg_temp.rebuild_daily_table('2026-09-11'); COMMIT;
BEGIN; CALL pg_temp.rebuild_daily_table('2026-09-12'); COMMIT;
BEGIN; CALL pg_temp.rebuild_daily_table('2026-09-13'); COMMIT;
BEGIN; CALL pg_temp.rebuild_daily_table('2026-09-14'); COMMIT;

-- Planner statistics for the rebuilt tables.
ANALYZE public."aisdk-2026-09-08";
ANALYZE public."aisdk-2026-09-09";
ANALYZE public."aisdk-2026-09-10";
ANALYZE public."aisdk-2026-09-11";
ANALYZE public."aisdk-2026-09-12";
ANALYZE public."aisdk-2026-09-13";
ANALYZE public."aisdk-2026-09-14";

-- ---------------------------------------------------------------------------------------------
-- Part 2: ais_all over every daily table.
-- ---------------------------------------------------------------------------------------------

BEGIN;

-- Built from whichever aisdk-YYYY-MM-DD tables exist, so rerunning this block after loading a
-- new day adds that day.
DO $$
DECLARE
    columns text := 'ts_raw, type_of_mobile, mmsi, latitude, longitude, nav_status, rot, sog, '
        || 'cog, heading, imo, callsign, name, ship_type, cargo_type, width, length, '
        || 'position_fixing_device, draught, destination, eta, size_a, size_b, size_c, size_d';
    body text;
BEGIN
    SELECT string_agg(format('SELECT %s FROM public.%I', columns, relname),
                      E'\nUNION ALL\n' ORDER BY relname)
    INTO body
    FROM pg_class
    WHERE relkind = 'r'
      AND relnamespace = 'public'::regnamespace
      AND relname ~ '^aisdk-\d{4}-\d{2}-\d{2}$';
    IF body IS NULL THEN
        RAISE EXCEPTION 'no aisdk-YYYY-MM-DD tables found';
    END IF;
    EXECUTE 'CREATE OR REPLACE VIEW public.ais_all AS ' || body;
END;
$$;

-- ---------------------------------------------------------------------------------------------
-- Part 3: vessels, one row per vessel.
-- ---------------------------------------------------------------------------------------------

-- Each static field is the vessel's most common known value. NULL, empty strings, 'Unknown',
-- 'Undefined' and 'Unknown value' are not known values. Ties are broken by the smallest value,
-- so the result is the same on every refresh. Fields that change during a voyage (destination,
-- eta, draught, nav_status) stay in ais_all only.
CREATE MATERIALIZED VIEW public.vessels AS
WITH known AS (
    SELECT mmsi, ts_raw,
           CASE WHEN lower(btrim(name)) IN ('', 'unknown', 'undefined', 'unknown value')
                THEN NULL ELSE btrim(name) END AS name,
           CASE WHEN lower(btrim(callsign)) IN ('', 'unknown', 'undefined', 'unknown value')
                THEN NULL ELSE btrim(callsign) END AS callsign,
           CASE WHEN lower(btrim(imo)) IN ('', 'unknown', 'undefined', 'unknown value')
                THEN NULL ELSE btrim(imo) END AS imo,
           CASE WHEN lower(btrim(ship_type)) IN ('', 'unknown', 'undefined', 'unknown value')
                THEN NULL ELSE btrim(ship_type) END AS ship_type,
           CASE WHEN lower(btrim(type_of_mobile)) IN ('', 'unknown', 'undefined', 'unknown value')
                THEN NULL ELSE btrim(type_of_mobile) END AS type_of_mobile,
           CASE WHEN lower(btrim(cargo_type)) IN ('', 'unknown', 'undefined', 'unknown value')
                THEN NULL ELSE btrim(cargo_type) END AS cargo_type,
           CASE WHEN lower(btrim(position_fixing_device)) IN ('', 'unknown', 'undefined', 'unknown value')
                THEN NULL ELSE btrim(position_fixing_device) END AS position_fixing_device,
           length, width, size_a, size_b, size_c, size_d
    FROM public.ais_all
)
SELECT mmsi,
       mode() WITHIN GROUP (ORDER BY name) AS name,
       mode() WITHIN GROUP (ORDER BY callsign) AS callsign,
       mode() WITHIN GROUP (ORDER BY imo) AS imo,
       mode() WITHIN GROUP (ORDER BY ship_type) AS ship_type,
       mode() WITHIN GROUP (ORDER BY type_of_mobile) AS type_of_mobile,
       mode() WITHIN GROUP (ORDER BY cargo_type) AS cargo_type,
       mode() WITHIN GROUP (ORDER BY position_fixing_device) AS position_fixing_device,
       mode() WITHIN GROUP (ORDER BY length) AS length,
       mode() WITHIN GROUP (ORDER BY width) AS width,
       mode() WITHIN GROUP (ORDER BY size_a) AS size_a,
       mode() WITHIN GROUP (ORDER BY size_b) AS size_b,
       mode() WITHIN GROUP (ORDER BY size_c) AS size_c,
       mode() WITHIN GROUP (ORDER BY size_d) AS size_d,
       count(*) AS report_count,
       min(ts_raw) AS first_seen,
       max(ts_raw) AS last_seen
FROM known
GROUP BY mmsi
WITH NO DATA;

-- The unique index also allows REFRESH MATERIALIZED VIEW CONCURRENTLY, which refreshes without
-- blocking readers.
CREATE UNIQUE INDEX vessels_mmsi_idx ON public.vessels (mmsi);
CREATE INDEX vessels_name_idx ON public.vessels (name);
CREATE INDEX vessels_callsign_idx ON public.vessels (callsign);
CREATE INDEX vessels_imo_idx ON public.vessels (imo);
CREATE INDEX vessels_ship_type_idx ON public.vessels (ship_type);

COMMIT;

-- Filling the view reads every report once.
REFRESH MATERIALIZED VIEW public.vessels;
ANALYZE public.vessels;

-- ---------------------------------------------------------------------------------------------
-- Checks: these only report results, they change nothing.
-- ---------------------------------------------------------------------------------------------

\echo 'Reports per kind of transponder (expect only Class A and Class B):'
SELECT type_of_mobile, count(*) AS reports FROM public.ais_all GROUP BY 1 ORDER BY 2 DESC;

\echo 'ais_all columns (expect 25, without data_source_type):'
SELECT count(*) AS columns,
       bool_or(attname = 'data_source_type') AS has_data_source_type
FROM pg_attribute
WHERE attrelid = 'public.ais_all'::regclass AND attnum > 0 AND NOT attisdropped;

\echo 'Indexes per daily table (expect 5 each):'
SELECT tablename, count(*) AS indexes FROM pg_indexes
WHERE tablename ~ '^aisdk-\d{4}-\d{2}-\d{2}$' GROUP BY 1 ORDER BY 1;

\echo 'vessels (expect one row per mmsi):'
SELECT count(*) AS vessels, count(DISTINCT mmsi) AS distinct_mmsi,
       count(callsign) AS with_callsign, count(imo) AS with_imo
FROM public.vessels;

\echo 'Size of all daily tables:'
SELECT pg_size_pretty(sum(pg_total_relation_size(oid))) AS size FROM pg_class
WHERE relkind = 'r' AND relname ~ '^aisdk-\d{4}-\d{2}-\d{2}$';
