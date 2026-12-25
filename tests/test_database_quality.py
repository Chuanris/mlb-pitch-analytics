from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "database" / "mlb_pitch_analytics.duckdb"


@unittest.skipUnless(
    DATABASE_PATH.exists(),
    "Generated DuckDB artifact is not available in this checkout",
)
class DatabaseQualityTests(unittest.TestCase):
    def test_unknown_exit_velocity_never_becomes_negative_training_label(self):
        unknown, mislabeled, leaked = self.connection.execute("""
            SELECT
                COUNT(*) FILTER (WHERE p.batted_ball_flag = 1 AND p.launch_speed IS NULL),
                COUNT(*) FILTER (WHERE p.batted_ball_flag = 1 AND p.launch_speed IS NULL AND p.hard_hit_flag IS NOT NULL),
                COUNT(*) FILTER (WHERE p.batted_ball_flag = 1 AND p.launch_speed IS NULL AND t.pitch_id IS NOT NULL)
            FROM silver.fact_pitch p LEFT JOIN gold.training_pitch_hard_hit t USING (pitch_id)
        """).fetchone()
        self.assertEqual(mislabeled, 0)
        self.assertEqual(leaked, 0)

    def test_summary_hard_hit_rates_use_measured_denominator(self):
        invalid = self.connection.execute("""
            SELECT COUNT(*) FROM gold.pitcher_pitch_type_summary
            WHERE measured_batted_ball_count > batted_ball_count
               OR ABS(hard_hit_rate - hard_hit_count::DOUBLE / NULLIF(measured_batted_ball_count, 0)) > 1e-12
               OR (measured_batted_ball_count = 0 AND hard_hit_rate IS NOT NULL)
        """).fetchone()[0]
        self.assertEqual(invalid, 0)

    @classmethod
    def setUpClass(cls):
        cls.connection = duckdb.connect(str(DATABASE_PATH), read_only=True)

    @classmethod
    def tearDownClass(cls):
        cls.connection.close()

    def test_expected_layers_exist(self):
        tables = {
            tuple(row)
            for row in self.connection.execute(
                """
                SELECT table_schema, table_name
                FROM information_schema.tables
                WHERE table_schema IN ('bronze', 'silver', 'gold')
                """
            ).fetchall()
        }
        self.assertIn(("bronze", "raw_statcast"), tables)
        self.assertIn(("bronze", "raw_game_context"), tables)
        self.assertIn(("silver", "fact_pitch"), tables)
        self.assertIn(("silver", "fact_game_context"), tables)
        self.assertIn(("gold", "pitcher_pitch_type_summary"), tables)
        self.assertIn(("gold", "pitch_model_features"), tables)
        self.assertIn(("gold", "training_pitch_whiff"), tables)
        self.assertIn(("gold", "training_pitch_hard_hit"), tables)
        self.assertIn(("gold", "training_pitch_run_value"), tables)

    def test_pitch_id_is_unique(self):
        total, distinct_total = self.connection.execute(
            "SELECT COUNT(*), COUNT(DISTINCT pitch_id) FROM silver.fact_pitch"
        ).fetchone()
        self.assertEqual(total, distinct_total)

    def test_rate_relationships(self):
        whiffs, swings, chases, out_of_zone, hard_hits, batted_balls = self.connection.execute(
            """
            SELECT
                SUM(whiff_flag),
                SUM(swing_flag),
                SUM(chase_flag),
                SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END),
                SUM(hard_hit_flag),
                SUM(batted_ball_flag)
            FROM silver.fact_pitch
            """
        ).fetchone()
        self.assertLessEqual(whiffs, swings)
        self.assertLessEqual(chases, out_of_zone)
        self.assertLessEqual(hard_hits, batted_balls)

    def test_fact_respects_runtime_config(self):
        outside_season, outside_dates = self.connection.execute(
            """
            SELECT
                COUNT(*) FILTER (
                    WHERE NOT EXISTS (
                        SELECT 1 FROM metadata.pipeline_ranges AS configured
                        WHERE fact_pitch.season = configured.season
                    )
                ),
                COUNT(*) FILTER (
                    WHERE NOT EXISTS (
                        SELECT 1 FROM metadata.pipeline_ranges AS configured
                        WHERE fact_pitch.season = configured.season
                          AND fact_pitch.game_date BETWEEN configured.start_date AND configured.end_date
                    )
                )
            FROM silver.fact_pitch AS fact_pitch
            """
        ).fetchone()
        self.assertEqual(outside_season, 0)
        self.assertEqual(outside_dates, 0)

    def test_whiff_training_mart_matches_swing_denominator(self):
        training_rows, swing_rows = self.connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM gold.training_pitch_whiff),
                (SELECT SUM(swing_flag) FROM silver.fact_pitch)
            """
        ).fetchone()
        self.assertEqual(training_rows, swing_rows)

    def test_whiff_training_mart_has_no_same_pitch_outcome_features(self):
        forbidden = {
            "pitch_description",
            "plate_appearance_event",
            "launch_speed",
            "launch_angle",
            "estimated_woba",
            "delta_run_exp",
        }
        columns = {
            row[0]
            for row in self.connection.execute(
                "DESCRIBE gold.training_pitch_whiff"
            ).fetchall()
        }
        self.assertFalse(columns.intersection(forbidden))

    def test_all_statcast_games_join_to_game_context_once(self):
        missing, duplicate_context = self.connection.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE context.game_pk IS NULL),
                (
                    SELECT COUNT(*) - COUNT(DISTINCT game_pk)
                    FROM silver.fact_game_context
                )
            FROM (SELECT DISTINCT game_pk FROM silver.fact_pitch) AS pitch_games
            LEFT JOIN silver.fact_game_context AS context USING (game_pk)
            """
        ).fetchone()
        self.assertEqual(missing, 0)
        self.assertEqual(duplicate_context, 0)

    def test_weather_and_time_feature_coverage(self):
        coverage = self.connection.execute(
            """
            SELECT
                COUNT(temperature_f)::DOUBLE / COUNT(*),
                COUNT(wind_speed_mph)::DOUBLE / COUNT(*),
                COUNT(local_start_hour)::DOUBLE / COUNT(*),
                COUNT(venue_id)::DOUBLE / COUNT(*)
            FROM gold.training_pitch_whiff
            """
        ).fetchone()
        self.assertGreaterEqual(coverage[0], 0.99)
        self.assertGreaterEqual(coverage[1], 0.99)
        self.assertEqual(coverage[2], 1.0)
        self.assertEqual(coverage[3], 1.0)

    def test_hard_hit_training_mart_matches_batted_ball_denominator(self):
        training_rows, batted_ball_rows = self.connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM gold.training_pitch_hard_hit),
                (SELECT COUNT(*) FROM silver.fact_pitch WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL)
            """
        ).fetchone()
        self.assertEqual(training_rows, batted_ball_rows)

    def test_hard_hit_training_mart_excludes_contact_outcomes(self):
        forbidden = {
            "launch_speed",
            "launch_angle",
            "bat_speed",
            "swing_length",
            "estimated_woba",
            "delta_run_exp",
        }
        columns = {
            row[0]
            for row in self.connection.execute(
                "DESCRIBE gold.training_pitch_hard_hit"
            ).fetchall()
        }
        self.assertFalse(columns.intersection(forbidden))

    def test_rolling_features_are_constant_within_player_game(self):
        whiff_changes, hard_hit_changes = self.connection.execute(
            """
            SELECT
                (
                    SELECT COUNT(*) FROM (
                        SELECT game_pk, pitcher_id
                        FROM gold.training_pitch_whiff
                        GROUP BY game_pk, pitcher_id
                        HAVING COUNT(DISTINCT pitcher_swings_prior_200) > 1
                            OR COUNT(DISTINCT pitcher_whiff_rate_prior_200_swings) > 1
                            OR COUNT(DISTINCT pitcher_swings_prior_14d) > 1
                            OR COUNT(DISTINCT pitcher_whiff_rate_prior_14d) > 1
                    )
                ),
                (
                    SELECT COUNT(*) FROM (
                        SELECT game_pk, batter_id
                        FROM gold.training_pitch_hard_hit
                        GROUP BY game_pk, batter_id
                        HAVING COUNT(DISTINCT batter_batted_balls_prior_50) > 1
                            OR COUNT(DISTINCT batter_hard_hit_rate_prior_50_batted_balls) > 1
                            OR COUNT(DISTINCT batter_batted_balls_prior_14d) > 1
                            OR COUNT(DISTINCT batter_hard_hit_rate_prior_14d) > 1
                    )
                )
            """
        ).fetchone()
        self.assertEqual(whiff_changes, 0)
        self.assertEqual(hard_hit_changes, 0)

    def test_rolling_event_windows_are_bounded(self):
        invalid_whiff, invalid_hard_hit = self.connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM gold.training_pitch_whiff
                 WHERE pitcher_swings_prior_200 NOT BETWEEN 0 AND 200
                    OR batter_swings_prior_50 NOT BETWEEN 0 AND 50),
                (SELECT COUNT(*) FROM gold.training_pitch_hard_hit
                 WHERE pitcher_batted_balls_prior_200 NOT BETWEEN 0 AND 200
                    OR batter_batted_balls_prior_50 NOT BETWEEN 0 AND 50)
            """
        ).fetchone()
        self.assertEqual(invalid_whiff, 0)
        self.assertEqual(invalid_hard_hit, 0)

    def test_first_observed_game_has_no_player_history(self):
        invalid = self.connection.execute(
            """
            WITH
            whiff_first AS (
                SELECT pitcher_id, MIN(game_datetime_utc) AS first_time
                FROM gold.training_pitch_whiff GROUP BY pitcher_id
            ),
            hard_hit_first AS (
                SELECT batter_id, MIN(game_datetime_utc) AS first_time
                FROM gold.training_pitch_hard_hit GROUP BY batter_id
            )
            SELECT
                (SELECT COUNT(*) FROM gold.training_pitch_whiff AS training
                 JOIN whiff_first AS first USING (pitcher_id)
                 WHERE training.game_datetime_utc = first.first_time
                   AND training.pitcher_swings_prior_200 <> 0)
                +
                (SELECT COUNT(*) FROM gold.training_pitch_hard_hit AS training
                 JOIN hard_hit_first AS first USING (batter_id)
                 WHERE training.game_datetime_utc = first.first_time
                   AND training.batter_batted_balls_prior_50 <> 0)
            """
        ).fetchone()[0]
        self.assertEqual(invalid, 0)

    def test_pitch_type_and_matchup_windows_are_bounded(self):
        invalid_whiff, invalid_hard_hit = self.connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM gold.training_pitch_whiff
                 WHERE pitcher_pitch_type_swings_prior_100 NOT BETWEEN 0 AND 100
                    OR batter_pitch_type_swings_prior_30 NOT BETWEEN 0 AND 30
                    OR matchup_swings_prior_30 NOT BETWEEN 0 AND 30),
                (SELECT COUNT(*) FROM gold.training_pitch_hard_hit
                 WHERE pitcher_pitch_type_batted_balls_prior_100 NOT BETWEEN 0 AND 100
                    OR batter_pitch_type_batted_balls_prior_30 NOT BETWEEN 0 AND 30
                    OR matchup_batted_balls_prior_20 NOT BETWEEN 0 AND 20)
            """
        ).fetchone()
        self.assertEqual(invalid_whiff, 0)
        self.assertEqual(invalid_hard_hit, 0)

    def test_pitch_type_and_matchup_features_are_constant_within_game(self):
        invalid = self.connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM (
                    SELECT game_pk, pitcher_id, pitch_type
                    FROM gold.training_pitch_whiff
                    GROUP BY game_pk, pitcher_id, pitch_type
                    HAVING COUNT(DISTINCT pitcher_pitch_type_swings_prior_100) > 1
                        OR COUNT(DISTINCT pitcher_pitch_type_whiff_rate_prior_100_swings) > 1
                ))
                +
                (SELECT COUNT(*) FROM (
                    SELECT game_pk, pitcher_id, batter_id
                    FROM gold.training_pitch_hard_hit
                    GROUP BY game_pk, pitcher_id, batter_id
                    HAVING COUNT(DISTINCT matchup_batted_balls_prior_20) > 1
                        OR COUNT(DISTINCT matchup_hard_hit_rate_prior_20_batted_balls) > 1
                ))
            """
        ).fetchone()[0]
        self.assertEqual(invalid, 0)


class PhysicsAndRunValueFeatureTests(unittest.TestCase):
    @staticmethod
    def _build_fixture(pitches: list[dict], games: list[dict]) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(":memory:")
        con.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver; CREATE SCHEMA gold; CREATE SCHEMA metadata;")
        con.execute(
            """
            CREATE TABLE metadata.pipeline_ranges (
                season INTEGER,
                start_date DATE,
                end_date DATE,
                chunk_days INTEGER,
                latest_complete_day BOOLEAN
            )
            """
        )
        con.execute(
            "INSERT INTO metadata.pipeline_ranges VALUES (2025, DATE '2025-03-01', DATE '2025-10-01', 7, FALSE)"
        )
        con.execute(
            """
            CREATE TABLE silver.fact_game_context (
                game_pk BIGINT,
                official_date DATE,
                game_status VARCHAR,
                game_datetime_utc TIMESTAMPTZ,
                game_datetime_local VARCHAR,
                local_start_hour DOUBLE,
                local_start_hour_sin DOUBLE,
                local_start_hour_cos DOUBLE,
                local_day_of_week INTEGER,
                local_month INTEGER,
                weekend_flag INTEGER,
                day_night VARCHAR,
                venue_id BIGINT,
                venue_name VARCHAR,
                time_zone_id VARCHAR,
                latitude DOUBLE,
                longitude DOUBLE,
                elevation_ft DOUBLE,
                roof_type VARCHAR,
                turf_type VARCHAR,
                temperature_f DOUBLE,
                weather_condition VARCHAR,
                wind_speed_mph DOUBLE,
                wind_direction VARCHAR,
                wind_out_flag INTEGER,
                wind_in_flag INTEGER,
                crosswind_flag INTEGER,
                indoor_flag INTEGER
            )
            """
        )
        for g in games:
            con.execute(
                """
                INSERT INTO silver.fact_game_context VALUES (
                    ?, CAST(? AS DATE), 'Final', CAST(? AS TIMESTAMPTZ), '2025-04-01T19:00:00',
                    19.0, -0.96, 0.25, 2, 4, 0, 'night', 1, 'Test Park', 'America/New_York',
                    40.7, -74.0, 50.0, 'Open', 'Grass', 70.0, 'Clear', 8.0, 'Out to CF', 1, 0, 0, 0
                )
                """,
                [g["game_pk"], g["game_date"], g.get("game_datetime_utc")],
            )

        con.execute(
            """
            CREATE TABLE bronze.raw_statcast (
                game_pk BIGINT,
                game_date VARCHAR,
                game_year INTEGER,
                at_bat_number INTEGER,
                pitch_number INTEGER,
                inning INTEGER,
                inning_topbot VARCHAR,
                pitcher BIGINT,
                player_name VARCHAR,
                home_team VARCHAR,
                away_team VARCHAR,
                batter BIGINT,
                stand VARCHAR,
                p_throws VARCHAR,
                pitch_type VARCHAR,
                pitch_name VARCHAR,
                balls INTEGER,
                strikes INTEGER,
                description VARCHAR,
                events VARCHAR,
                zone INTEGER,
                release_speed DOUBLE,
                effective_speed DOUBLE,
                release_spin_rate DOUBLE,
                spin_axis DOUBLE,
                release_pos_x DOUBLE,
                release_pos_y DOUBLE,
                release_pos_z DOUBLE,
                release_extension DOUBLE,
                arm_angle DOUBLE,
                pfx_x DOUBLE,
                pfx_z DOUBLE,
                plate_x DOUBLE,
                plate_z DOUBLE,
                sz_top DOUBLE,
                sz_bot DOUBLE,
                outs_when_up INTEGER,
                on_1b BIGINT,
                on_2b BIGINT,
                on_3b BIGINT,
                bat_score INTEGER,
                fld_score INTEGER,
                n_thruorder_pitcher INTEGER,
                pitcher_days_since_prev_game DOUBLE,
                batter_days_since_prev_game DOUBLE,
                age_pit DOUBLE,
                age_bat DOUBLE,
                launch_speed DOUBLE,
                launch_angle DOUBLE,
                estimated_woba_using_speedangle DOUBLE,
                delta_run_exp DOUBLE,
                bat_speed DOUBLE,
                swing_length DOUBLE,
                attack_angle DOUBLE,
                attack_direction DOUBLE,
                swing_path_tilt DOUBLE,
                hc_x DOUBLE,
                hc_y DOUBLE,
                woba_value DOUBLE,
                woba_denom DOUBLE,
                game_type VARCHAR,
                source_start_date VARCHAR,
                source_end_date VARCHAR,
                loaded_at_utc VARCHAR
            )
            """
        )
        defaults = {
            "game_year": 2025,
            "inning": 1,
            "inning_topbot": "Top",
            "player_name": "Pitcher, Test",
            "home_team": "NYY",
            "away_team": "BOS",
            "batter": 2001,
            "stand": "R",
            "p_throws": "R",
            "pitch_type": "FF",
            "pitch_name": "4-Seam Fastball",
            "balls": 0,
            "strikes": 0,
            "description": "swinging_strike",
            "events": None,
            "zone": 5,
            "release_speed": 95.0,
            "effective_speed": 95.5,
            "release_spin_rate": 2300.0,
            "spin_axis": 210.0,
            "release_pos_x": -1.5,
            "release_pos_y": 54.0,
            "release_pos_z": 6.0,
            "release_extension": 6.5,
            "arm_angle": 42.0,
            "pfx_x": -0.6,
            "pfx_z": 1.4,
            "plate_x": 0.0,
            "plate_z": 2.5,
            "sz_top": 3.5,
            "sz_bot": 1.5,
            "outs_when_up": 0,
            "on_1b": None,
            "on_2b": None,
            "on_3b": None,
            "bat_score": 0,
            "fld_score": 0,
            "n_thruorder_pitcher": 1,
            "pitcher_days_since_prev_game": 5.0,
            "batter_days_since_prev_game": 1.0,
            "age_pit": 28.0,
            "age_bat": 27.0,
            "launch_speed": None,
            "launch_angle": None,
            "estimated_woba_using_speedangle": None,
            "delta_run_exp": -0.05,
            "bat_speed": None,
            "swing_length": None,
            "attack_angle": None,
            "attack_direction": None,
            "swing_path_tilt": None,
            "hc_x": None,
            "hc_y": None,
            "woba_value": None,
            "woba_denom": None,
            "game_type": "R",
            "source_start_date": "2025-04-01",
            "source_end_date": "2025-04-07",
            "loaded_at_utc": "2025-04-08T00:00:00Z",
        }
        columns = [
            "game_pk", "game_date", "game_year", "at_bat_number", "pitch_number",
            "inning", "inning_topbot", "pitcher", "player_name", "home_team", "away_team",
            "batter", "stand", "p_throws", "pitch_type", "pitch_name", "balls", "strikes",
            "description", "events", "zone", "release_speed", "effective_speed",
            "release_spin_rate", "spin_axis", "release_pos_x", "release_pos_y",
            "release_pos_z", "release_extension", "arm_angle", "pfx_x", "pfx_z",
            "plate_x", "plate_z", "sz_top", "sz_bot", "outs_when_up", "on_1b", "on_2b",
            "on_3b", "bat_score", "fld_score", "n_thruorder_pitcher",
            "pitcher_days_since_prev_game", "batter_days_since_prev_game", "age_pit",
            "age_bat", "launch_speed", "launch_angle", "estimated_woba_using_speedangle",
            "delta_run_exp", "bat_speed", "swing_length", "attack_angle",
            "attack_direction", "swing_path_tilt", "hc_x", "hc_y", "woba_value",
            "woba_denom", "game_type", "source_start_date", "source_end_date",
            "loaded_at_utc",
        ]
        placeholders = ", ".join(["?"] * len(columns))
        for p in pitches:
            row = {**defaults, **p}
            con.execute(
                f"INSERT INTO bronze.raw_statcast VALUES ({placeholders})",
                [row[col] for col in columns],
            )

        con.execute((PROJECT_ROOT / "sql" / "01_build_silver.sql").read_text(encoding="utf-8"))
        con.execute((PROJECT_ROOT / "sql" / "02_build_gold.sql").read_text(encoding="utf-8"))
        return con

    def test_physics_features_mirror_handedness_and_exclude_delta_run_exp_from_whiff_and_hard_hit(self):
        games = [
            {"game_pk": 1001, "game_date": "2025-04-01", "game_datetime_utc": "2025-04-01T23:00:00Z"},
        ]
        pitches = [
            # RHP vs RHB, dead center inside zone, pitch 1 of AB 1
            {
                "game_pk": 1001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 101, "batter": 201, "p_throws": "R", "stand": "R",
                "pitch_type": "FF", "description": "swinging_strike",
                "release_pos_x": -1.5, "release_pos_z": 6.0,
                "pfx_x": -0.60, "pfx_z": 1.40,
                "plate_x": 0.50, "plate_z": 2.50, "sz_bot": 1.50, "sz_top": 3.50,
                "delta_run_exp": -0.07,
            },
            # RHP vs LHB (plate_x flips sign), outside corner (dx=0.30, dz=0.40 -> 0.50), pitch 2 of AB 1 (tunnel delta=0.50)
            {
                "game_pk": 1001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 2,
                "pitcher": 101, "batter": 202, "p_throws": "R", "stand": "L",
                "pitch_type": "SL", "description": "hit_into_play", "events": "single",
                "launch_speed": 98.0, "launch_angle": 12.0, "estimated_woba_using_speedangle": 0.55,
                "release_pos_x": -1.2, "release_pos_z": 6.4,
                "pfx_x": 0.40, "pfx_z": 0.10,
                "plate_x": 1.13, "plate_z": 3.90, "sz_bot": 1.50, "sz_top": 3.50,
                "zone": 12, "delta_run_exp": 0.42,
            },
            # LHP vs LHB (both plate_x and pfx_x flip sign), on exact zone edge (dist = 0.0), pitch 1 of AB 2
            {
                "game_pk": 1001, "game_date": "2025-04-01", "at_bat_number": 2, "pitch_number": 1,
                "pitcher": 102, "batter": 202, "p_throws": "L", "stand": "L",
                "pitch_type": "FF", "description": "called_strike",
                "release_pos_x": 1.8, "release_pos_z": 5.9,
                "pfx_x": 0.60, "pfx_z": 1.35,
                "plate_x": 0.83, "plate_z": 2.50, "sz_bot": 1.50, "sz_top": 3.50,
                "delta_run_exp": -0.04,
            },
            # LHP vs RHB (pfx_x flips sign, plate_x unchanged), invalid zone (sz_top <= sz_bot -> NULL dist), NULL delta_run_exp
            {
                "game_pk": 1001, "game_date": "2025-04-01", "at_bat_number": 3, "pitch_number": 1,
                "pitcher": 102, "batter": 201, "p_throws": "L", "stand": "R",
                "pitch_type": "SL", "description": "ball",
                "release_pos_x": 1.8, "release_pos_z": 5.9,
                "pfx_x": -0.45, "pfx_z": 0.20,
                "plate_x": -0.30, "plate_z": 2.00, "sz_bot": 3.00, "sz_top": 2.00,
                "zone": 13, "delta_run_exp": None,
            },
        ]
        con = self._build_fixture(pitches, games)
        self.addCleanup(con.close)

        rows = {
            row[0]: row[1:]
            for row in con.execute(
                """
                SELECT
                    pitch_id, same_hand_flag, plate_x_batter_rel, pfx_x_arm_side,
                    dist_from_zone_edge, delta_run_exp
                FROM silver.fact_pitch
                """
            ).fetchall()
        }
        # RHP vs RHB: inside zone (min(0.83 - 0.50, 1.0, 1.0) = 0.33 -> -0.33)
        self.assertEqual(rows["1001-1-1"][0], 1)
        self.assertAlmostEqual(rows["1001-1-1"][1], 0.50, places=6)
        self.assertAlmostEqual(rows["1001-1-1"][2], -0.60, places=6)
        self.assertAlmostEqual(rows["1001-1-1"][3], -0.33, places=6)
        self.assertAlmostEqual(rows["1001-1-1"][4], -0.07, places=6)

        # RHP vs LHB: plate_x flipped, corner outside zone dist = sqrt(0.3^2 + 0.4^2) = 0.5
        self.assertEqual(rows["1001-1-2"][0], 0)
        self.assertAlmostEqual(rows["1001-1-2"][1], -1.13, places=6)
        self.assertAlmostEqual(rows["1001-1-2"][2], 0.40, places=6)
        self.assertAlmostEqual(rows["1001-1-2"][3], 0.50, places=6)
        self.assertAlmostEqual(rows["1001-1-2"][4], 0.42, places=6)

        # LHP vs LHB: both plate_x and pfx_x flipped, on exact edge -> 0.0
        self.assertEqual(rows["1001-2-1"][0], 1)
        self.assertAlmostEqual(rows["1001-2-1"][1], -0.83, places=6)
        self.assertAlmostEqual(rows["1001-2-1"][2], -0.60, places=6)
        self.assertAlmostEqual(rows["1001-2-1"][3], 0.0, places=6)

        # LHP vs RHB: pfx_x flipped, plate_x unchanged, invalid sz -> NULL dist, NULL delta_run_exp
        self.assertEqual(rows["1001-3-1"][0], 0)
        self.assertAlmostEqual(rows["1001-3-1"][1], -0.30, places=6)
        self.assertAlmostEqual(rows["1001-3-1"][2], 0.45, places=6)
        self.assertIsNone(rows["1001-3-1"][3])
        self.assertIsNone(rows["1001-3-1"][4])

        # Tunnel release delta: NULL on pitch 1 of AB, 0.50 on pitch 2 of AB 1, NULL on pitch 1 of AB 2
        tunnels = dict(
            con.execute(
                "SELECT pitch_id, tunnel_release_delta FROM gold.pitch_model_features"
            ).fetchall()
        )
        self.assertIsNone(tunnels["1001-1-1"])
        self.assertAlmostEqual(tunnels["1001-1-2"], 0.50, places=6)
        self.assertIsNone(tunnels["1001-2-1"])

        # delta_run_exp must be excluded from pitch_model_features, whiff, and hard_hit
        for table in ("gold.pitch_model_features", "gold.training_pitch_whiff", "gold.training_pitch_hard_hit"):
            cols = {row[0] for row in con.execute(f"DESCRIBE {table}").fetchall()}
            self.assertNotIn("delta_run_exp", cols, f"{table} leaked delta_run_exp")

        # gold.training_pitch_run_value keeps only non-null delta_run_exp as target_run_exp and excludes outcomes
        rv_cols = {row[0] for row in con.execute("DESCRIBE gold.training_pitch_run_value").fetchall()}
        self.assertIn("target_run_exp", rv_cols)
        for required_col in (
            "same_hand_flag", "plate_x_batter_rel", "pfx_x_arm_side", "dist_from_zone_edge",
            "tunnel_release_delta", "velo_diff_vs_ff", "ivb_diff_vs_ff", "hb_diff_vs_ff",
        ):
            self.assertIn(required_col, rv_cols)
        forbidden_outcomes = {
            "delta_run_exp", "pitch_description", "plate_appearance_event",
            "launch_speed", "launch_angle", "estimated_woba",
            "swing_flag", "whiff_flag", "batted_ball_flag", "hard_hit_flag",
        }
        self.assertFalse(rv_cols.intersection(forbidden_outcomes))

        rv_rows = dict(
            con.execute(
                "SELECT pitch_id, target_run_exp FROM gold.training_pitch_run_value"
            ).fetchall()
        )
        self.assertEqual(set(rv_rows.keys()), {"1001-1-1", "1001-1-2", "1001-2-1"})
        self.assertAlmostEqual(rv_rows["1001-1-2"], 0.42, places=6)

    def test_pregame_fastball_baseline_is_constant_within_game_and_handles_cold_start(self):
        games = [
            {"game_pk": 2001, "game_date": "2025-04-01", "game_datetime_utc": "2025-04-01T23:00:00Z"},
            {"game_pk": 2002, "game_date": "2025-04-06", "game_datetime_utc": "2025-04-06T23:00:00Z"},
            {"game_pk": 2003, "game_date": "2025-04-11", "game_datetime_utc": "2025-04-11T23:00:00Z"},
        ]
        pitches = [
            # Pitcher 301 (RHP) Game 1: FF (95, 1.4, -0.6) then SL (84, 0.1, 0.4) -> BOTH must be NULL (no same-game leak)
            {
                "game_pk": 2001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 301, "p_throws": "R", "pitch_type": "FF",
                "release_speed": 95.0, "pfx_z": 1.4, "pfx_x": -0.6,
            },
            {
                "game_pk": 2001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 2,
                "pitcher": 301, "p_throws": "R", "pitch_type": "SL",
                "release_speed": 84.0, "pfx_z": 0.1, "pfx_x": 0.4,
            },
            # Pitcher 301 Game 2: FF (99, 1.6, -0.8) then SL (85, 0.2, 0.5) -> BOTH must use Game 1 baseline (95, 1.4, -0.6)
            {
                "game_pk": 2002, "game_date": "2025-04-06", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 301, "p_throws": "R", "pitch_type": "FF",
                "release_speed": 99.0, "pfx_z": 1.6, "pfx_x": -0.8,
            },
            {
                "game_pk": 2002, "game_date": "2025-04-06", "at_bat_number": 1, "pitch_number": 2,
                "pitcher": 301, "p_throws": "R", "pitch_type": "SL",
                "release_speed": 85.0, "pfx_z": 0.2, "pfx_x": 0.5,
            },
            # Pitcher 301 Game 3: SL (86, 0.0, 0.3) -> uses average of Game 1 + Game 2 FFs = (97.0, 1.5, -0.7)
            {
                "game_pk": 2003, "game_date": "2025-04-11", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 301, "p_throws": "R", "pitch_type": "SL",
                "release_speed": 86.0, "pfx_z": 0.0, "pfx_x": 0.3,
            },
            # Pitcher 302 (RHP) throws 0 fastballs in Game 1 (only SL), then FF+SL in Game 2 -> still NULL in Game 2
            {
                "game_pk": 2001, "game_date": "2025-04-01", "at_bat_number": 2, "pitch_number": 1,
                "pitcher": 302, "p_throws": "R", "pitch_type": "SL",
                "release_speed": 83.0, "pfx_z": 0.2, "pfx_x": 0.5,
            },
            {
                "game_pk": 2002, "game_date": "2025-04-06", "at_bat_number": 2, "pitch_number": 1,
                "pitcher": 302, "p_throws": "R", "pitch_type": "FF",
                "release_speed": 94.0, "pfx_z": 1.3, "pfx_x": -0.5,
            },
            {
                "game_pk": 2002, "game_date": "2025-04-06", "at_bat_number": 2, "pitch_number": 2,
                "pitcher": 302, "p_throws": "R", "pitch_type": "SL",
                "release_speed": 84.0, "pfx_z": 0.1, "pfx_x": 0.4,
            },
            # Pitcher 303 (LHP) throws only SI in Game 1 (no FF) -> Game 2 falls back to SI with LHP-mirrored pfx_x_arm_side
            {
                "game_pk": 2001, "game_date": "2025-04-01", "at_bat_number": 3, "pitch_number": 1,
                "pitcher": 303, "p_throws": "L", "pitch_type": "SI",
                "release_speed": 92.0, "pfx_z": 0.8, "pfx_x": 1.2,
            },
            {
                "game_pk": 2002, "game_date": "2025-04-06", "at_bat_number": 3, "pitch_number": 1,
                "pitcher": 303, "p_throws": "L", "pitch_type": "SL",
                "release_speed": 82.0, "pfx_z": 0.0, "pfx_x": -0.4,
            },
            # Pitcher 304 (RHP) throws only FC in Game 1 -> Game 2 falls back to FC
            {
                "game_pk": 2001, "game_date": "2025-04-01", "at_bat_number": 4, "pitch_number": 1,
                "pitcher": 304, "p_throws": "R", "pitch_type": "FC",
                "release_speed": 90.0, "pfx_z": 0.6, "pfx_x": 0.2,
            },
            {
                "game_pk": 2002, "game_date": "2025-04-06", "at_bat_number": 4, "pitch_number": 1,
                "pitcher": 304, "p_throws": "R", "pitch_type": "CU",
                "release_speed": 78.0, "pfx_z": -0.9, "pfx_x": 0.6,
            },
        ]
        con = self._build_fixture(pitches, games)
        self.addCleanup(con.close)

        diffs = {
            row[0]: row[1:]
            for row in con.execute(
                """
                SELECT pitch_id, velo_diff_vs_ff, ivb_diff_vs_ff, hb_diff_vs_ff
                FROM gold.pitch_model_features
                """
            ).fetchall()
        }
        # Pitcher 301 Game 1: cold start -> all NULL
        self.assertEqual(diffs["2001-1-1"], (None, None, None))
        self.assertEqual(diffs["2001-1-2"], (None, None, None))

        # Pitcher 301 Game 2: frozen at Game 1 FF (95.0, 1.4, -0.6)
        self.assertAlmostEqual(diffs["2002-1-1"][0], 4.0, places=6)
        self.assertAlmostEqual(diffs["2002-1-1"][1], 0.2, places=6)
        self.assertAlmostEqual(diffs["2002-1-1"][2], -0.2, places=6)
        self.assertAlmostEqual(diffs["2002-1-2"][0], -10.0, places=6)
        self.assertAlmostEqual(diffs["2002-1-2"][1], -1.2, places=6)
        self.assertAlmostEqual(diffs["2002-1-2"][2], 1.1, places=6)

        # Pitcher 301 Game 3: average of Game 1 + Game 2 FFs (97.0, 1.5, -0.7)
        self.assertAlmostEqual(diffs["2003-1-1"][0], -11.0, places=6)
        self.assertAlmostEqual(diffs["2003-1-1"][1], -1.5, places=6)
        self.assertAlmostEqual(diffs["2003-1-1"][2], 1.0, places=6)

        # Pitcher 302 Game 2: 0 prior fastballs -> NULL for both pitches
        self.assertEqual(diffs["2002-2-1"], (None, None, None))
        self.assertEqual(diffs["2002-2-2"], (None, None, None))

        # Pitcher 303 (LHP) Game 2: SI fallback with mirrored pfx_x_arm_side (-(-0.4) - (-1.2) = +1.6)
        self.assertAlmostEqual(diffs["2002-3-1"][0], -10.0, places=6)
        self.assertAlmostEqual(diffs["2002-3-1"][1], -0.8, places=6)
        self.assertAlmostEqual(diffs["2002-3-1"][2], 1.6, places=6)

        # Pitcher 304 Game 2: FC fallback
        self.assertAlmostEqual(diffs["2002-4-1"][0], -12.0, places=6)
        self.assertAlmostEqual(diffs["2002-4-1"][1], -1.5, places=6)
        self.assertAlmostEqual(diffs["2002-4-1"][2], 0.4, places=6)

        # Also verify NULL game_datetime_utc fallback uses game_date without crashing
        games_null_ts = [
            {"game_pk": 3001, "game_date": "2025-04-01", "game_datetime_utc": None},
            {"game_pk": 3002, "game_date": "2025-04-06", "game_datetime_utc": None},
        ]
        pitches_null_ts = [
            {
                "game_pk": 3001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 401, "p_throws": "R", "pitch_type": "FF",
                "release_speed": 96.0, "pfx_z": 1.5, "pfx_x": -0.5,
            },
            {
                "game_pk": 3002, "game_date": "2025-04-06", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 401, "p_throws": "R", "pitch_type": "SL",
                "release_speed": 85.0, "pfx_z": 0.2, "pfx_x": 0.4,
            },
        ]
        con_null = self._build_fixture(pitches_null_ts, games_null_ts)
        self.addCleanup(con_null.close)
        null_ts_diffs = dict(
            con_null.execute(
                "SELECT pitch_id, velo_diff_vs_ff FROM gold.pitch_model_features"
            ).fetchall()
        )
        self.assertIsNone(null_ts_diffs["3001-1-1"])
        self.assertAlmostEqual(null_ts_diffs["3002-1-1"], -11.0, places=6)

    def test_validate_data_checks_cover_run_value_and_pregame_fastball_baseline(self):
        from src.validate_data import CHECKS

        check_map = {name: (query, expected) for name, query, expected in CHECKS}
        required_checks = {
            "run_value_training_rows_match_non_null_delta_run_exp",
            "run_value_training_target_not_null",
            "run_value_training_excludes_outcome_columns",
            "pregame_fastball_baseline_is_constant_within_game",
            "pregame_fastball_baseline_excludes_first_observed_pitcher_game",
            "physics_handedness_flags_and_mirroring_valid",
        }
        self.assertTrue(required_checks.issubset(check_map.keys()))

        games = [
            {"game_pk": 4001, "game_date": "2025-04-01", "game_datetime_utc": "2025-04-01T23:00:00Z"},
            {"game_pk": 4002, "game_date": "2025-04-06", "game_datetime_utc": "2025-04-06T23:00:00Z"},
        ]
        pitches = [
            {
                "game_pk": 4001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 501, "batter": 601, "p_throws": "R", "stand": "R", "pitch_type": "FF",
                "description": "swinging_strike", "release_speed": 95.0, "pfx_z": 1.4, "pfx_x": -0.6,
                "delta_run_exp": -0.06,
            },
            {
                "game_pk": 4001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 2,
                "pitcher": 501, "batter": 601, "p_throws": "R", "stand": "R", "pitch_type": "SL",
                "description": "hit_into_play", "events": "single", "launch_speed": 97.0,
                "release_speed": 84.0, "pfx_z": 0.1, "pfx_x": 0.4, "delta_run_exp": 0.35,
            },
            {
                "game_pk": 4002, "game_date": "2025-04-06", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 501, "batter": 602, "p_throws": "R", "stand": "L", "pitch_type": "FF",
                "description": "swinging_strike", "release_speed": 97.0, "pfx_z": 1.5, "pfx_x": -0.7,
                "delta_run_exp": -0.05,
            },
            {
                "game_pk": 4002, "game_date": "2025-04-06", "at_bat_number": 1, "pitch_number": 2,
                "pitcher": 501, "batter": 602, "p_throws": "R", "stand": "L", "pitch_type": "SL",
                "description": "hit_into_play", "events": "field_out", "launch_speed": 85.0,
                "release_speed": 85.0, "pfx_z": 0.2, "pfx_x": 0.5, "delta_run_exp": -0.22,
            },
        ]
        con = self._build_fixture(pitches, games)
        self.addCleanup(con.close)

        for name, query, expected in CHECKS:
            observed = con.execute(query).fetchone()[0]
            self.assertEqual(observed, expected, f"SQL quality check failed: {name}")

        # Negative test: mutating velo_diff_vs_ff mid-game must fail constancy check
        con.execute(
            "UPDATE gold.pitch_model_features SET velo_diff_vs_ff = velo_diff_vs_ff + 1.5 WHERE pitch_id = '4002-1-2'"
        )
        constancy_query, _ = check_map["pregame_fastball_baseline_is_constant_within_game"]
        self.assertFalse(con.execute(constancy_query).fetchone()[0])

    def test_hitter_physics_columns_and_pregame_rolling_invariants(self):
        from src.validate_data import CHECKS

        self.assertEqual(len(CHECKS), 42)
        check_map = {name: (query, expected) for name, query, expected in CHECKS}
        required_hitter_checks = {
            "pitcher_training_tables_exclude_hitter_tracking_columns",
            "hitter_spray_mirroring_valid",
            "hitter_pregame_rolling_constant_within_game_and_null_on_first_game",
        }
        self.assertTrue(required_hitter_checks.issubset(check_map.keys()))

        games = [
            {"game_pk": 5001, "game_date": "2025-04-01", "game_datetime_utc": "2025-04-01T23:00:00Z"},
            {"game_pk": 5002, "game_date": "2025-04-02", "game_datetime_utc": "2025-04-02T23:00:00Z"},
            {"game_pk": 5003, "game_date": "2025-04-03", "game_datetime_utc": "2025-04-03T23:00:00Z"},
        ]
        pitches = [
            # Game 1, RHB 701: fast whiff in-zone
            {
                "game_pk": 5001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 801, "batter": 701, "stand": "R", "p_throws": "R", "pitch_type": "FF",
                "description": "swinging_strike", "zone": 5, "release_speed": 95.0,
                "bat_speed": 76.0, "swing_length": 7.2, "attack_angle": 12.0,
                "attack_direction": 2.0, "swing_path_tilt": 31.0,
                "delta_run_exp": -0.06,
            },
            # Game 1, RHB 701: out-of-zone take (no chase)
            {
                "game_pk": 5001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 2,
                "pitcher": 801, "batter": 701, "stand": "R", "p_throws": "R", "pitch_type": "SL",
                "description": "ball", "zone": 12, "release_speed": 85.0,
                "delta_run_exp": 0.04,
            },
            # Game 1, RHB 701: out-of-zone chase, pulled air blast home run
            {
                "game_pk": 5001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 3,
                "pitcher": 801, "batter": 701, "stand": "R", "p_throws": "R", "pitch_type": "FF",
                "description": "hit_into_play", "events": "home_run", "zone": 14, "release_speed": 95.0,
                "launch_speed": 108.0, "launch_angle": 26.0, "estimated_woba_using_speedangle": 0.95,
                "bat_speed": 78.0, "swing_length": 7.4, "attack_angle": 14.0,
                "attack_direction": 5.0, "swing_path_tilt": 33.0,
                "hc_x": 65.42, "hc_y": 98.27, "woba_value": 2.0, "woba_denom": 1.0,
                "delta_run_exp": 1.40,
            },
            # Game 1, LHB 702: pulled air single, slow swing, NOT squared up
            {
                "game_pk": 5001, "game_date": "2025-04-01", "at_bat_number": 2, "pitch_number": 1,
                "pitcher": 801, "batter": 702, "stand": "L", "p_throws": "R", "pitch_type": "FF",
                "description": "hit_into_play", "events": "single", "zone": 5, "release_speed": 95.0,
                "launch_speed": 80.0, "launch_angle": 25.0, "estimated_woba_using_speedangle": 0.40,
                "bat_speed": 70.0, "swing_length": 6.8, "attack_angle": 8.0,
                "attack_direction": -3.0, "swing_path_tilt": 28.0,
                "hc_x": 185.42, "hc_y": 98.27, "woba_value": 0.9, "woba_denom": 1.0,
                "delta_run_exp": 0.45,
            },
            # Game 1, LHB 702: opposite-field air out, slow swing, squared up (not blast)
            {
                "game_pk": 5001, "game_date": "2025-04-01", "at_bat_number": 3, "pitch_number": 1,
                "pitcher": 801, "batter": 702, "stand": "L", "p_throws": "R", "pitch_type": "FF",
                "description": "hit_into_play", "events": "field_out", "zone": 5, "release_speed": 95.0,
                "launch_speed": 95.0, "launch_angle": 22.0, "estimated_woba_using_speedangle": 0.20,
                "bat_speed": 71.0, "swing_length": 6.9, "attack_angle": 10.0,
                "attack_direction": -1.0, "swing_path_tilt": 29.0,
                "hc_x": 65.42, "hc_y": 98.27, "woba_value": 0.0, "woba_denom": 1.0,
                "delta_run_exp": -0.25,
            },
            # Game 2, RHB 701: 0 swings and 0 BBE (1 OOZ take + 1 in-zone take) -> must still carry Game 1 history
            {
                "game_pk": 5002, "game_date": "2025-04-02", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 801, "batter": 701, "stand": "R", "p_throws": "R", "pitch_type": "SL",
                "description": "ball", "zone": 11, "release_speed": 84.0,
                "delta_run_exp": 0.04,
            },
            {
                "game_pk": 5002, "game_date": "2025-04-02", "at_bat_number": 1, "pitch_number": 2,
                "pitcher": 801, "batter": 701, "stand": "R", "p_throws": "R", "pitch_type": "FF",
                "description": "called_strike", "zone": 5, "release_speed": 95.0,
                "delta_run_exp": -0.04,
            },
            # Game 2, LHB 702: OOZ chase whiff + pulled air double (both pitches frozen at Game 1 pregame stats)
            {
                "game_pk": 5002, "game_date": "2025-04-02", "at_bat_number": 2, "pitch_number": 1,
                "pitcher": 801, "batter": 702, "stand": "L", "p_throws": "R", "pitch_type": "SL",
                "description": "swinging_strike", "zone": 11, "release_speed": 85.0,
                "bat_speed": 76.0, "swing_length": 7.1, "attack_angle": 11.0,
                "delta_run_exp": -0.06,
            },
            {
                "game_pk": 5002, "game_date": "2025-04-02", "at_bat_number": 2, "pitch_number": 2,
                "pitcher": 801, "batter": 702, "stand": "L", "p_throws": "R", "pitch_type": "FF",
                "description": "hit_into_play", "events": "double", "zone": 5, "release_speed": 96.0,
                "launch_speed": 102.0, "launch_angle": 18.0, "estimated_woba_using_speedangle": 0.70,
                "bat_speed": 76.0, "swing_length": 7.0, "attack_angle": 12.0,
                "hc_x": 185.42, "hc_y": 98.27, "woba_value": 1.25, "woba_denom": 1.0,
                "delta_run_exp": 0.75,
            },
            # Game 3, RHB 701 & LHB 702: verifies accumulated multi-game rolling history
            {
                "game_pk": 5003, "game_date": "2025-04-03", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 801, "batter": 701, "stand": "R", "p_throws": "R", "pitch_type": "FF",
                "description": "foul", "zone": 5, "release_speed": 94.0,
                "bat_speed": 72.0, "swing_length": 7.0, "attack_angle": 9.0,
                "delta_run_exp": -0.03,
            },
            {
                "game_pk": 5003, "game_date": "2025-04-03", "at_bat_number": 2, "pitch_number": 1,
                "pitcher": 801, "batter": 702, "stand": "L", "p_throws": "R", "pitch_type": "SL",
                "description": "ball", "zone": 11, "release_speed": 84.0,
                "delta_run_exp": 0.04,
            },
        ]
        con = self._build_fixture(pitches, games)
        self.addCleanup(con.close)

        expected_spray_abs = math.degrees(math.atan2(60.0, 100.0))
        silver_rows = {
            row[0]: row[1:]
            for row in con.execute(
                """
                SELECT
                    pitch_id, spray_angle_deg, spray_angle_batter_rel, pull_air_flag,
                    fast_swing_flag, squared_up_flag, blast_flag, home_run_flag,
                    woba_value, woba_denom
                FROM silver.fact_pitch
                """
            ).fetchall()
        }
        # RHB whiff (no BBE): fast_swing_flag=1, spray/BBE flags NULL
        self.assertEqual(silver_rows["5001-1-1"], (None, None, None, 1, None, None, None, None, None))
        # RHB pulled air blast HR: spray_angle_deg negative, batter_rel positive
        rhb_hr = silver_rows["5001-1-3"]
        self.assertAlmostEqual(rhb_hr[0], -expected_spray_abs, places=6)
        self.assertAlmostEqual(rhb_hr[1], expected_spray_abs, places=6)
        self.assertEqual(rhb_hr[2:7], (1, 1, 1, 1, 1))
        self.assertAlmostEqual(rhb_hr[7], 2.0, places=6)
        self.assertAlmostEqual(rhb_hr[8], 1.0, places=6)

        # LHB pulled air single: spray_angle_deg positive, batter_rel positive, slow & not squared up
        lhb_pull = silver_rows["5001-2-1"]
        self.assertAlmostEqual(lhb_pull[0], expected_spray_abs, places=6)
        self.assertAlmostEqual(lhb_pull[1], expected_spray_abs, places=6)
        self.assertEqual(lhb_pull[2:7], (1, 0, 0, 0, 0))

        # LHB opposite-field air out: batter_rel negative -> pull_air=0, squared_up=1, fast_swing=0 -> blast=0
        lhb_oppo = silver_rows["5001-3-1"]
        self.assertAlmostEqual(lhb_oppo[0], -expected_spray_abs, places=6)
        self.assertAlmostEqual(lhb_oppo[1], -expected_spray_abs, places=6)
        self.assertEqual(lhb_oppo[2:7], (0, 0, 1, 0, 0))

        # Gold table row count matches silver.fact_pitch 1:1
        gold_count, silver_count = con.execute(
            "SELECT (SELECT COUNT(*) FROM gold.training_hitter_process), (SELECT COUNT(*) FROM silver.fact_pitch)"
        ).fetchone()
        self.assertEqual(gold_count, silver_count)

        # Verify pregame rolling values
        rolling = {
            row[0]: row[1:]
            for row in con.execute(
                """
                SELECT
                    pitch_id,
                    batter_swings_prior_100, batter_bat_speed_prior_100,
                    batter_swing_length_prior_100, batter_attack_angle_prior_100,
                    batter_fast_swing_rate_prior_100, batter_contact_rate_prior_100,
                    batter_chase_rate_prior_100, batter_bbe_prior_100,
                    batter_pull_air_rate_prior_100, batter_squared_up_rate_prior_100,
                    batter_xwoba_prior_100
                FROM gold.training_hitter_process
                """
            ).fetchall()
        }
        # First game for both batters: 0 counts and NULL rates/averages across every pitch in Game 1
        for first_game_pid in ("5001-1-1", "5001-1-2", "5001-1-3", "5001-2-1", "5001-3-1"):
            r = rolling[first_game_pid]
            self.assertEqual(r[0], 0, first_game_pid)
            self.assertEqual(r[7], 0, first_game_pid)
            for idx in (1, 2, 3, 4, 5, 6, 8, 9, 10):
                self.assertIsNone(r[idx], f"{first_game_pid} col {idx} should be NULL on first game")

        # Game 2, RHB 701 (0 swings in Game 2): BOTH pitches carry identical Game 1 stats
        self.assertEqual(rolling["5002-1-1"], rolling["5002-1-2"])
        r701_g2 = rolling["5002-1-1"]
        self.assertEqual(r701_g2[0], 2)  # 2 prior swings
        self.assertAlmostEqual(r701_g2[1], 77.0, places=6)  # avg(76, 78)
        self.assertAlmostEqual(r701_g2[2], 7.3, places=6)   # avg(7.2, 7.4)
        self.assertAlmostEqual(r701_g2[3], 13.0, places=6)  # avg(12, 14)
        self.assertAlmostEqual(r701_g2[4], 1.0, places=6)   # 2/2 fast swings
        self.assertAlmostEqual(r701_g2[5], 0.5, places=6)   # 1/2 contact
        self.assertAlmostEqual(r701_g2[6], 0.5, places=6)   # 1 chase / 2 OOZ
        self.assertEqual(r701_g2[7], 1)  # 1 prior BBE
        self.assertAlmostEqual(r701_g2[8], 1.0, places=6)   # pull_air 1/1
        self.assertAlmostEqual(r701_g2[9], 1.0, places=6)   # squared_up 1/1
        self.assertAlmostEqual(r701_g2[10], 0.95, places=6) # xwoba 0.95

        # Game 3, RHB 701: swings/BBE unchanged from Game 1, but OOZ chase updated for Game 2's OOZ take (1/3)
        r701_g3 = rolling["5003-1-1"]
        self.assertEqual(r701_g3[0], 2)
        self.assertAlmostEqual(r701_g3[6], 1.0 / 3.0, places=6)
        self.assertEqual(r701_g3[7], 1)

        # Game 2, LHB 702: BOTH pitches frozen at Game 1 pregame stats (2 swings, 0 OOZ -> NULL chase, 2 BBE)
        self.assertEqual(rolling["5002-2-1"], rolling["5002-2-2"])
        r702_g2 = rolling["5002-2-1"]
        self.assertEqual(r702_g2[0], 2)
        self.assertAlmostEqual(r702_g2[1], 70.5, places=6)
        self.assertAlmostEqual(r702_g2[4], 0.0, places=6)
        self.assertAlmostEqual(r702_g2[5], 1.0, places=6)
        self.assertIsNone(r702_g2[6])  # 0 prior OOZ pitches
        self.assertEqual(r702_g2[7], 2)
        self.assertAlmostEqual(r702_g2[8], 0.5, places=6)
        self.assertAlmostEqual(r702_g2[9], 0.5, places=6)
        self.assertAlmostEqual(r702_g2[10], 0.30, places=6)

        # Game 3, LHB 702: reflects Game 1 + Game 2 (4 swings, 1/1 OOZ chase, 3 BBE)
        r702_g3 = rolling["5003-2-1"]
        self.assertEqual(r702_g3[0], 4)
        self.assertAlmostEqual(r702_g3[5], 0.75, places=6)
        self.assertAlmostEqual(r702_g3[6], 1.0, places=6)
        self.assertEqual(r702_g3[7], 3)

        # All 42 validate_data.CHECKS pass
        for name, query, expected in CHECKS:
            observed = con.execute(query).fetchone()[0]
            self.assertEqual(observed, expected, f"SQL quality check failed: {name}")

        # Negative tests: violating rolling constancy or spray mirroring must fail the new checks
        con.execute(
            "UPDATE gold.training_hitter_process SET batter_bat_speed_prior_100 = 80.0 WHERE pitch_id = '5002-2-2'"
        )
        self.assertFalse(
            con.execute(check_map["hitter_pregame_rolling_constant_within_game_and_null_on_first_game"][0]).fetchone()[0]
        )
        con.execute(
            "UPDATE silver.fact_pitch SET spray_angle_batter_rel = -spray_angle_batter_rel WHERE pitch_id = '5001-1-3'"
        )
        self.assertFalse(
            con.execute(check_map["hitter_spray_mirroring_valid"][0]).fetchone()[0]
        )

    def test_minimal_parquet_without_bat_tracking_columns_builds_cleanly(self):
        from src import build_database
        from src.validate_data import CHECKS

        self.assertEqual(len(CHECKS), 42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            context_dir = root / "context"
            raw_dir.mkdir()
            context_dir.mkdir()
            venue_path = root / "mlb_venues.parquet"
            db_path = root / "minimal.duckdb"
            config_path = root / "config.json"

            # Minimal Statcast Parquet strictly WITHOUT bat_speed, swing_length, attack_angle,
            # attack_direction, swing_path_tilt, hc_x, hc_y, woba_value, woba_denom.
            statcast_df = pd.DataFrame(
                [
                    {
                        "game_pk": 6001, "game_date": "2025-04-01", "game_year": 2025,
                        "at_bat_number": 1, "pitch_number": 1, "inning": 1, "inning_topbot": "Top",
                        "pitcher": 901, "player_name": "Minimal, Pitcher", "home_team": "NYY", "away_team": "BOS",
                        "batter": 951, "stand": "R", "p_throws": "R", "pitch_type": "FF",
                        "pitch_name": "4-Seam Fastball", "balls": 0, "strikes": 0,
                        "description": "swinging_strike", "events": None, "zone": 5,
                        "release_speed": 95.0, "effective_speed": 95.5, "release_spin_rate": 2300.0,
                        "spin_axis": 210.0, "release_pos_x": -1.5, "release_pos_y": 54.0,
                        "release_pos_z": 6.0, "release_extension": 6.5, "arm_angle": 42.0,
                        "pfx_x": -0.6, "pfx_z": 1.4, "plate_x": 0.0, "plate_z": 2.5,
                        "sz_top": 3.5, "sz_bot": 1.5, "outs_when_up": 0,
                        "on_1b": None, "on_2b": None, "on_3b": None,
                        "bat_score": 0, "fld_score": 0, "n_thruorder_pitcher": 1,
                        "pitcher_days_since_prev_game": 5.0, "batter_days_since_prev_game": 1.0,
                        "age_pit": 28.0, "age_bat": 27.0,
                        "launch_speed": None, "launch_angle": None,
                        "estimated_woba_using_speedangle": None, "delta_run_exp": -0.06,
                        "game_type": "R", "source_start_date": "2025-04-01",
                        "source_end_date": "2025-04-03", "loaded_at_utc": "2025-04-04T00:00:00Z",
                    },
                    {
                        "game_pk": 6002, "game_date": "2025-04-02", "game_year": 2025,
                        "at_bat_number": 1, "pitch_number": 1, "inning": 1, "inning_topbot": "Top",
                        "pitcher": 901, "player_name": "Minimal, Pitcher", "home_team": "NYY", "away_team": "BOS",
                        "batter": 951, "stand": "R", "p_throws": "R", "pitch_type": "SL",
                        "pitch_name": "Slider", "balls": 0, "strikes": 1,
                        "description": "hit_into_play", "events": "home_run", "zone": 14,
                        "release_speed": 85.0, "effective_speed": 85.2, "release_spin_rate": 2500.0,
                        "spin_axis": 70.0, "release_pos_x": -1.4, "release_pos_y": 54.0,
                        "release_pos_z": 6.0, "release_extension": 6.5, "arm_angle": 41.0,
                        "pfx_x": 0.4, "pfx_z": 0.1, "plate_x": 0.9, "plate_z": 2.4,
                        "sz_top": 3.5, "sz_bot": 1.5, "outs_when_up": 0,
                        "on_1b": None, "on_2b": None, "on_3b": None,
                        "bat_score": 0, "fld_score": 0, "n_thruorder_pitcher": 1,
                        "pitcher_days_since_prev_game": 1.0, "batter_days_since_prev_game": 1.0,
                        "age_pit": 28.0, "age_bat": 27.0,
                        "launch_speed": 103.0, "launch_angle": 28.0,
                        "estimated_woba_using_speedangle": 0.85, "delta_run_exp": 1.35,
                        "game_type": "R", "source_start_date": "2025-04-01",
                        "source_end_date": "2025-04-03", "loaded_at_utc": "2025-04-04T00:00:00Z",
                    },
                ]
            )
            statcast_df.to_parquet(raw_dir / "statcast_2025-04-01_2025-04-03.parquet", index=False)

            context_df = pd.DataFrame(
                [
                    {
                        "game_pk": 6001, "official_date": "2025-04-01", "game_status": "Final",
                        "game_datetime_utc": "2025-04-01T23:00:00Z",
                        "game_datetime_local": "2025-04-01T19:00:00-04:00",
                        "local_start_hour": 19.0, "local_day_of_week": 2, "local_month": 4,
                        "weekend_flag": 0, "day_night": "night", "venue_id": 1,
                        "venue_name": "Test Park", "temperature_f": 70.0,
                        "weather_condition": "Clear", "wind_speed_mph": 8.0,
                        "wind_direction": "Out to CF", "wind_out_flag": 1,
                        "wind_in_flag": 0, "crosswind_flag": 0, "indoor_flag": 0,
                        "source_url": "https://example.test/context",
                        "source_start_date": "2025-04-01", "source_end_date": "2025-04-03",
                        "loaded_at_utc": "2025-04-04T00:00:00Z",
                    },
                    {
                        "game_pk": 6002, "official_date": "2025-04-02", "game_status": "Final",
                        "game_datetime_utc": "2025-04-02T23:00:00Z",
                        "game_datetime_local": "2025-04-02T19:00:00-04:00",
                        "local_start_hour": 19.0, "local_day_of_week": 3, "local_month": 4,
                        "weekend_flag": 0, "day_night": "night", "venue_id": 1,
                        "venue_name": "Test Park", "temperature_f": 68.0,
                        "weather_condition": "Clear", "wind_speed_mph": 7.0,
                        "wind_direction": "Out to CF", "wind_out_flag": 1,
                        "wind_in_flag": 0, "crosswind_flag": 0, "indoor_flag": 0,
                        "source_url": "https://example.test/context",
                        "source_start_date": "2025-04-01", "source_end_date": "2025-04-03",
                        "loaded_at_utc": "2025-04-04T00:00:00Z",
                    },
                ]
            )
            context_df.to_parquet(context_dir / "game_context_2025-04-01_2025-04-03.parquet", index=False)

            venue_df = pd.DataFrame(
                [
                    {
                        "venue_id": 1, "venue_name": "Test Park", "city": "New York",
                        "state": "NY", "country": "USA", "latitude": 40.7, "longitude": -74.0,
                        "azimuth_angle": 0.0, "elevation_ft": 50.0,
                        "time_zone_id": "America/New_York", "roof_type": "Open",
                        "turf_type": "Grass", "source_url": "https://example.test/venues",
                        "loaded_at_utc": "2025-04-04T00:00:00Z",
                    }
                ]
            )
            venue_df.to_parquet(venue_path, index=False)

            config = {
                "season": 2025,
                "sample": {"start_date": "2025-04-01", "end_date": "2025-04-03", "chunk_days": 3},
                "paths": {
                    "database": str(db_path),
                    "raw_dir": str(raw_dir),
                    "game_context_dir": str(context_dir),
                    "venue_reference": str(venue_path),
                },
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with patch("sys.argv", ["build_database", "--config", str(config_path), "--mode", "sample"]), redirect_stdout(io.StringIO()):
                build_database.main()

            con = duckdb.connect(str(db_path), read_only=True)
            self.addCleanup(con.close)

            rows = con.execute(
                """
                SELECT
                    pitch_id, bat_speed, hc_x, woba_value, spray_angle_deg,
                    spray_angle_batter_rel, pull_air_flag, fast_swing_flag,
                    squared_up_flag, blast_flag, home_run_flag
                FROM silver.fact_pitch
                ORDER BY pitch_id
                """
            ).fetchall()
            self.assertEqual(len(rows), 2)
            # First pitch (whiff): all tracking/spray/HR flags NULL
            self.assertEqual(rows[0][1:], (None,) * 10)
            # Second pitch (HR batted ball): tracking/spray flags NULL, home_run_flag = 1
            self.assertEqual(rows[1][1:10], (None,) * 9)
            self.assertEqual(rows[1][10], 1)

            for name, query, expected in CHECKS:
                observed = con.execute(query).fetchone()[0]
                self.assertEqual(observed, expected, f"Minimal fixture check failed: {name}")

    def test_pitcher_training_tables_and_forbidden_list_exclude_all_16_hitter_columns(self):
        from src.train_whiff_model import FORBIDDEN_LEAKAGE_COLUMNS, assert_feature_contract

        hitter_16_columns = {
            "bat_speed", "swing_length", "attack_angle", "attack_direction",
            "swing_path_tilt", "hc_x", "hc_y", "woba_value", "woba_denom",
            "spray_angle_deg", "spray_angle_batter_rel", "pull_air_flag",
            "fast_swing_flag", "squared_up_flag", "blast_flag", "home_run_flag",
        }
        self.assertTrue(hitter_16_columns.issubset(FORBIDDEN_LEAKAGE_COLUMNS))
        for col in sorted(hitter_16_columns):
            with self.assertRaises(ValueError, msg=f"assert_feature_contract allowed {col}"):
                assert_feature_contract([col])

        games = [
            {"game_pk": 7001, "game_date": "2025-04-01", "game_datetime_utc": "2025-04-01T23:00:00Z"},
        ]
        pitches = [
            {
                "game_pk": 7001, "game_date": "2025-04-01", "at_bat_number": 1, "pitch_number": 1,
                "pitcher": 911, "batter": 961, "stand": "R", "p_throws": "R", "pitch_type": "FF",
                "description": "hit_into_play", "events": "home_run", "launch_speed": 106.0,
                "launch_angle": 27.0, "bat_speed": 77.0, "hc_x": 70.0, "hc_y": 100.0,
                "woba_value": 2.0, "woba_denom": 1.0, "delta_run_exp": 1.4,
            },
        ]
        con = self._build_fixture(pitches, games)
        self.addCleanup(con.close)

        for table in (
            "gold.pitch_model_features",
            "gold.training_pitch_whiff",
            "gold.training_pitch_hard_hit",
            "gold.training_pitch_run_value",
        ):
            cols = {row[0] for row in con.execute(f"DESCRIBE {table}").fetchall()}
            self.assertFalse(
                cols.intersection(hitter_16_columns),
                f"{table} leaked hitter columns: {sorted(cols.intersection(hitter_16_columns))}",
            )


if __name__ == "__main__":
    unittest.main()
