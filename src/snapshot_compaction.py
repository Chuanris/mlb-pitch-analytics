"""Lossless compaction of the dashboard's pitch_summary rows.

pitch_summary is about three quarters of dashboard/src/data.json and most of its bytes
are repeated JSON keys. Counts equal to zero, and measured batted balls equal to all
batted balls, carry no information, so they are left out. The dashboard reads a missing
count as 0 and a missing measured_batted_ball_count as batted_ball_count
(dashboard/src/content/dashboard/pitch-analysis.js and draft-board.js).

This module has no pandas dependency so it can also re-encode an existing snapshot:

    python -m src.snapshot_compaction dashboard/src/data.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ZERO_OMITTED_COUNTS = (
    "in_zone_count",
    "swing_count",
    "whiff_count",
    "chase_count",
    "batted_ball_count",
    "hard_hit_count",
    "missing_velocity_count",
)
PITCH_SUMMARY_ENCODING_NOTE = (
    "Encoding: count fields equal to zero are omitted (read them as 0), and "
    "measured_batted_ball_count is omitted when it equals batted_ball_count."
)


def _count(value) -> int:
    return int(value or 0)


def compact_pitch_summary_row(source_row: dict) -> dict:
    row = dict(source_row)
    batted = _count(row.get("batted_ball_count"))
    measured = _count(row.pop("measured_batted_ball_count", batted))
    for field in ZERO_OMITTED_COUNTS:
        if field in row and _count(row[field]) == 0:
            del row[field]
    # Kept even when zero: an explicit 0 means batted balls exist but none was measured.
    if measured != batted:
        row["measured_batted_ball_count"] = measured
    return row


def compact_pitch_summary_rows(rows: list[dict]) -> list[dict]:
    return [compact_pitch_summary_row(row) for row in rows]


def compact_snapshot(snapshot: dict) -> dict:
    """Compact pitch_summary in place and record the encoding in its source notes."""
    summary = snapshot["queries"]["pitch_summary"]
    summary["rows"] = compact_pitch_summary_rows(summary["rows"])
    notes = summary.setdefault("source", {}).setdefault("filters", [])
    if PITCH_SUMMARY_ENCODING_NOTE not in notes:
        notes.append(PITCH_SUMMARY_ENCODING_NOTE)
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-encode a dashboard snapshot's pitch_summary.")
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    before = args.snapshot.stat().st_size
    snapshot = compact_snapshot(json.loads(args.snapshot.read_text(encoding="utf-8")))
    temporary = args.snapshot.with_suffix(".tmp")
    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(args.snapshot)
    after = args.snapshot.stat().st_size
    print(f"{args.snapshot}: {before:,} -> {after:,} bytes ({(after - before) / before:+.1%})")


if __name__ == "__main__":
    main()
