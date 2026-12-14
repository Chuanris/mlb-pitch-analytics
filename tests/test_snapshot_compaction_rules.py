from __future__ import annotations

import copy
import unittest

from src.snapshot_compaction import (
    PITCH_SUMMARY_ENCODING_NOTE,
    ZERO_OMITTED_COUNTS,
    compact_pitch_summary_rows,
    compact_snapshot,
)

FULL_ROW = {
    "season": 2026, "pitcher_id": 1, "pitcher_name": "Ace, Al", "pitch_name": "Slider",
    "count_state": "Even", "pitch_count": 12, "in_zone_count": 5, "swing_count": 0,
    "whiff_count": 0, "chase_count": 0, "batted_ball_count": 3,
    "measured_batted_ball_count": 3, "hard_hit_count": 0, "velocity_total": 1020.5,
    "missing_velocity_count": 0, "first_game_date": "2026-04-01", "last_game_date": "2026-09-20",
}


def read_count(row: dict, field: str) -> int:
    """How the dashboard reads a compacted row: missing counts are zero and
    measured batted balls default to all batted balls."""
    if field == "measured_batted_ball_count":
        return int(row.get(field, row.get("batted_ball_count", 0)) or 0)
    return int(row.get(field, 0) or 0)


class SnapshotCompactionRuleTests(unittest.TestCase):
    def test_zero_counts_and_equal_measured_balls_are_omitted(self):
        [row] = compact_pitch_summary_rows([FULL_ROW])
        for field in ("swing_count", "whiff_count", "chase_count", "hard_hit_count",
                      "missing_velocity_count", "measured_batted_ball_count"):
            self.assertNotIn(field, row)
        self.assertEqual(row["pitch_count"], 12)
        self.assertEqual(row["in_zone_count"], 5)
        self.assertEqual(row["batted_ball_count"], 3)
        self.assertEqual(row["velocity_total"], 1020.5)
        self.assertEqual(row["last_game_date"], "2026-09-20")

    def test_unmeasured_batted_balls_keep_an_explicit_zero(self):
        source = {**FULL_ROW, "measured_batted_ball_count": 0}
        [row] = compact_pitch_summary_rows([source])
        self.assertEqual(row["measured_batted_ball_count"], 0)
        self.assertEqual(read_count(row, "measured_batted_ball_count"), 0)

    def test_every_count_reads_back_exactly_and_compaction_is_idempotent(self):
        variants = [
            FULL_ROW,
            {**FULL_ROW, "measured_batted_ball_count": 2, "hard_hit_count": 1},
            {**FULL_ROW, "batted_ball_count": 0, "measured_batted_ball_count": 0},
            {**FULL_ROW, "missing_velocity_count": 2, "swing_count": 4, "whiff_count": 1},
        ]
        once = compact_pitch_summary_rows(variants)
        twice = compact_pitch_summary_rows(once)
        self.assertEqual(once, twice)
        for source, row in zip(variants, once):
            for field in (*ZERO_OMITTED_COUNTS, "measured_batted_ball_count", "pitch_count"):
                self.assertEqual(read_count(row, field), source[field], field)

    def test_compacting_a_snapshot_touches_only_pitch_summary_and_notes_it_once(self):
        snapshot = {
            "queries": {
                "pitch_summary": {"rows": [dict(FULL_ROW)], "source": {"filters": ["Regular season."]}},
                "location_density": {"rows": [{"pitch_count": 0}]},
            }
        }
        original_location = copy.deepcopy(snapshot["queries"]["location_density"])
        compact_snapshot(snapshot)
        compact_snapshot(snapshot)
        summary = snapshot["queries"]["pitch_summary"]
        self.assertNotIn("whiff_count", summary["rows"][0])
        self.assertEqual(summary["source"]["filters"].count(PITCH_SUMMARY_ENCODING_NOTE), 1)
        self.assertEqual(snapshot["queries"]["location_density"], original_location)


if __name__ == "__main__":
    unittest.main()
