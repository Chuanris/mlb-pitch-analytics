from __future__ import annotations

import unittest
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]


class UntrackedPitchTests(unittest.TestCase):
    """Real pitches without Statcast classification are kept apart, not dropped."""

    def setUp(self):
        self.connection = duckdb.connect(":memory:")
        self.addCleanup(self.connection.close)
        self.connection.execute("CREATE SCHEMA bronze")
        self.connection.execute("CREATE SCHEMA silver")
        self.connection.execute("CREATE SCHEMA metadata")
        self.connection.execute(
            "CREATE TABLE metadata.pipeline_ranges AS "
            "SELECT 2026 AS season, DATE '2026-03-26' AS start_date, DATE '2026-09-27' AS end_date"
        )
        self.connection.execute("""
            CREATE TABLE bronze.raw_statcast (
                game_pk BIGINT, game_date VARCHAR, game_year INTEGER, game_type VARCHAR,
                at_bat_number INTEGER, pitch_number INTEGER, pitcher BIGINT, batter BIGINT,
                pitch_type VARCHAR, description VARCHAR, events VARCHAR, loaded_at_utc VARCHAR
            )
        """)
        self.connection.execute("""
            INSERT INTO bronze.raw_statcast VALUES
                -- untracked real pitch: kept
                (1, '2026-09-10', 2026, 'R', 5, 2, 10, 20, NULL, 'ball', NULL, '2026-09-11T00:00'),
                -- the same pitch loaded twice: kept once, latest load wins
                (1, '2026-09-10', 2026, 'R', 5, 2, 10, 20, NULL, 'ball', NULL, '2026-09-12T00:00'),
                -- pitch-clock violation: not a thrown pitch
                (1, '2026-09-10', 2026, 'R', 6, 1, 10, 21, NULL, 'automatic_ball', NULL, '2026-09-11T00:00'),
                -- tracked pitch: belongs in silver.fact_pitch, not here
                (1, '2026-09-10', 2026, 'R', 5, 1, 10, 20, 'FF', 'called_strike', NULL, '2026-09-11T00:00'),
                -- spring training and out-of-range dates: excluded like fact_pitch
                (2, '2026-03-01', 2026, 'S', 1, 1, 10, 20, NULL, 'ball', NULL, '2026-03-02T00:00'),
                (3, '2026-10-05', 2026, 'R', 1, 1, 10, 20, NULL, 'ball', NULL, '2026-10-06T00:00'),
                -- missing plate-appearance key: cannot be reconciled
                (1, '2026-09-10', 2026, 'R', NULL, 1, 10, 20, NULL, 'foul', NULL, '2026-09-11T00:00')
        """)
        sql = (ROOT / "sql" / "01b_build_untracked_pitch.sql").read_text(encoding="utf-8")
        self.connection.execute(sql)

    def test_keeps_only_real_unclassified_regular_season_pitches_once(self):
        rows = self.connection.execute("""
            SELECT pitch_id, game_pk, game_date, at_bat_number, pitch_number, description, loaded_at_utc
            FROM silver.untracked_pitch
        """).fetchall()
        self.assertEqual(len(rows), 1)
        pitch_id, game_pk, game_date, at_bat, pitch_number, description, loaded = rows[0]
        self.assertEqual(pitch_id, "1-5-2")
        self.assertEqual((game_pk, str(game_date), at_bat, pitch_number), (1, "2026-09-10", 5, 2))
        self.assertEqual(description, "ball")
        self.assertEqual(loaded, "2026-09-12T00:00")


if __name__ == "__main__":
    unittest.main()
