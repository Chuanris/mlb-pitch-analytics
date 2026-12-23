from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

import src.build_dashboard_snapshot as snapshot_mod


def _make_sample_existing_snapshot() -> dict:
    archived_starts = [
        {
            "game_pk": 700000 + idx,
            "pitcher_id": 500000 + (idx % 40),
            "pitcher_name": f"Archived Starter {idx % 40}",
            "predicted_strikeouts": 5.2,
            "actual_strikeouts": 6 if idx % 2 == 0 else 4,
            "archive_file": "outputs/forecast/archive/2026-06-01.csv",
        }
        for idx in range(272)
    ]
    return {
        "id": snapshot_mod.APP_ID,
        "surface": "dashboard",
        "title": "MLB Pitch Intelligence & Fantasy Radar",
        "generatedAt": "2026-09-01T12:00:00+00:00",
        "status": "reviewed",
        "filters": [],
        "queries": {
            "starter_forecast_history": {
                "rows": archived_starts,
                "source": {"label": "Archived live starts", "files": ["outputs/forecast/forecast_history.csv"]},
            },
            "starter_live_monitor": {
                "rows": [{"model_version": "v1", "observed_starts": 272, "mae": 1.81}],
                "source": {"label": "Live monitor", "files": ["outputs/forecast/live_monitor.csv"]},
            },
            "starter_forecasts": {
                "rows": [{"game_pk": 800001, "pitcher_name": "Probable Ace", "predicted_strikeouts": 6.8}],
                "source": {"label": "Upcoming starts", "files": ["outputs/forecast/upcoming.csv"]},
            },
            "matchup_stream_planner": {
                "rows": [
                    {
                        "profile_key": "roto_balance",
                        "game_date": "2026-09-02",
                        "pitcher_name": "Stream Target",
                        "probable_status": "Confirmed probable",
                        "stream_score": 78.5,
                    }
                ],
                "reportingField": "game_date",
                "source": {"label": "Existing stream planner"},
            },
            "hitter_schedule": {
                "rows": [{"team": "LAD", "game_date": "2026-09-02", "opponent": "SD"}],
                "source": {"label": "Existing hitter schedule"},
            },
            "fantasy_hitters": {
                "rows": [{"player_id": 660271, "player_name": "Shohei Ohtani", "planned_pa": 24}],
                "source": {"label": "Existing fantasy hitters"},
            },
            "hitter_metadata": {
                "rows": [{"data_through": "2026-09-01", "schedule_games": 142}],
                "source": {"label": "Existing hitter metadata"},
            },
            "pitch_summary": {
                "rows": [{"season": 2026, "pitcher_name": "Existing Pitcher", "pitch_count": 1200}],
                "reportingField": "last_game_date",
                "source": {"label": "Existing pitch summary"},
            },
            "location_density": {
                "rows": [{"season": 2026, "plate_x_bin": 0.0, "plate_z_bin": 2.5, "pitch_count": 500}],
                "source": {"label": "Existing location density"},
            },
            # Non-preserved DS queries that should be overwritten by the new snapshot
            "model_evaluation": {
                "rows": [{"target_key": "whiff", "model": "old_whiff_model", "log_loss": 0.45}],
                "source": {"label": "Old model evaluation"},
            },
            "model_calibration": {
                "rows": [{"target": "Whiff", "series": "Old calibration", "bin": 0}],
                "source": {"label": "Old calibration"},
            },
            "model_leaderboard": {
                "rows": [{"target_key": "whiff", "entity_type": "pitcher", "rank": 1, "entity": "Old Leader"}],
                "source": {"label": "Old leaderboard"},
            },
            "pitch_model_predictions": {
                "rows": [{"target_key": "whiff", "pitch_id": 1, "predicted_probability": 0.30}],
                "source": {"label": "Old predictions"},
            },
            "starter_forecast_evaluation": {
                "rows": [{"model": "old_baseline", "mae": 2.1}],
                "source": {"label": "Old forecast eval"},
            },
            "hitter_validation": {
                "rows": [{"category": "HR", "mae": 0.55}],
                "source": {"label": "Old hitter validation"},
            },
            "pitcher_comparison": {
                "rows": [{"pitcher_id": 1, "pitcher_name": "Old Comparison"}],
                "source": {"label": "Old comparison"},
            },
            "fantasy_pitcher_radar": {
                "rows": [{"pitcher_id": 1, "window_days": 14, "fantasy_signal": 50.0}],
                "source": {"label": "Old fantasy radar"},
            },
        },
        "coverage": {
            "configuredStart": "2025-03-27",
            "configuredEnd": "2026-09-01",
            "actualStart": "2025-03-27",
            "actualEnd": "2026-09-01",
        },
    }


def _create_minimal_full_pipeline_fixture(root: Path) -> tuple[Path, Path, Path, Path]:
    db_path = root / "mlb.duckdb"
    outputs_dir = root / "outputs"
    snapshot_path = root / "data.json"
    config_path = root / "config.json"

    for sub in ("models", "predictions", "fantasy", "forecast", "hitters"):
        (outputs_dir / sub).mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path))
    try:
        con.execute("CREATE SCHEMA metadata")
        con.execute("CREATE SCHEMA silver")
        con.execute("CREATE SCHEMA gold")
        con.execute(
            """
            CREATE TABLE metadata.pipeline_config AS
            SELECT 'full' AS mode, 2025 AS start_season, 2026 AS end_season,
                   DATE '2025-03-27' AS start_date, DATE '2026-09-22' AS end_date
            """
        )
        con.execute(
            """
            CREATE TABLE silver.fact_pitch AS
            SELECT
                2026 AS season,
                101 AS pitcher_id,
                'New Pitcher' AS pitcher_name,
                'NYY' AS pitcher_team,
                'R' AS pitcher_throws,
                'R' AS batter_stand,
                'Four-Seam Fastball' AS pitch_name,
                'FF' AS pitch_type,
                'Fastball' AS pitch_family,
                '0-0' AS count_state,
                1 AS in_zone_flag,
                1 AS swing_flag,
                1 AS whiff_flag,
                0 AS chase_flag,
                0 AS batted_ball_flag,
                NULL::INTEGER AS hard_hit_flag,
                96.5 AS release_speed,
                0.1 AS plate_x,
                2.5 AS plate_z,
                DATE '2026-09-22' AS game_date
            """
        )
        con.execute(
            """
            CREATE TABLE gold.training_pitch_whiff AS
            SELECT 0.25::DOUBLE AS matchup_whiff_rate_prior_30_swings
            """
        )
        con.execute(
            """
            CREATE TABLE gold.training_pitch_hard_hit AS
            SELECT 0.35::DOUBLE AS matchup_hard_hit_rate_prior_20_batted_balls
            """
        )
    finally:
        con.close()

    for target_key, rate_key, pred_key, champ in (
        ("whiff", "whiff_rate", "predicted_whiff_rate", "hist_gradient_boosting_tuned_pitch_type_matchup_platt_calibrated"),
        ("hard_hit", "hard_hit_rate", "predicted_hard_hit_rate", "hist_gradient_boosting_rolling_form_pitch_type"),
    ):
        base = "hist_gradient_boosting_tuned_pitch_type_matchup" if target_key == "whiff" else champ
        metrics = {
            "smoothed_group_baseline": {
                "test": {
                    "rows": 1000,
                    rate_key: 0.30,
                    pred_key: 0.30,
                    "log_loss": 0.60,
                    "brier_score": 0.21,
                    "roc_auc": 0.60,
                    "average_precision": 0.40,
                    "expected_calibration_error": 0.02,
                }
            },
            base: {
                "test": {
                    "rows": 1000,
                    rate_key: 0.30,
                    pred_key: 0.30,
                    "log_loss": 0.45,
                    "brier_score": 0.15,
                    "roc_auc": 0.80,
                    "average_precision": 0.65,
                    "expected_calibration_error": 0.015,
                }
            },
        }
        if champ != base:
            metrics[champ] = {
                "test": {
                    "rows": 1000,
                    rate_key: 0.30,
                    pred_key: 0.30,
                    "log_loss": 0.44,
                    "brier_score": 0.148,
                    "roc_auc": 0.80,
                    "average_precision": 0.65,
                    "expected_calibration_error": 0.009,
                }
            }
        manifest = {
            "generated_at_utc": "2026-12-23T00:00:00+00:00",
            "champion": champ,
            "champion_base_model": base,
            "probability_calibration": {"accepted": champ != base, "method": "platt" if champ != base else "none"},
            "split": {"test_start": "2026-06-20", "test_end": "2026-09-22"},
            "metrics": metrics,
        }
        (outputs_dir / "models" / f"{target_key}_model_metrics.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        cal_rows = [
            {
                "model": champ,
                "split": "test",
                "bin": 1,
                "rows": 500,
                "predicted_rate": 0.25,
                "observed_rate": 0.25,
            }
        ]
        if champ != base:
            cal_rows.append(
                {
                    "model": base,
                    "split": "test",
                    "bin": 1,
                    "rows": 500,
                    "predicted_rate": 0.26,
                    "observed_rate": 0.25,
                }
            )
        pd.DataFrame(cal_rows).to_csv(
            outputs_dir / "models" / f"{target_key}_model_calibration.csv", index=False
        )
        pd.DataFrame(
            [
                {
                    "target_key": target_key,
                    "game_date": "2026-09-22",
                    "game_pk": 900001,
                    "pitch_id": 1,
                    "predicted_probability": 0.42,
                    "actual_event": 1,
                    "actual_minus_expected": 0.58,
                }
            ]
        ).to_parquet(outputs_dir / "predictions" / f"{target_key}_test_predictions.parquet", index=False)

    pd.DataFrame(
        [
            {
                "target_key": "whiff",
                "entity_type": "pitcher",
                "rank": 1,
                "pitcher_id": 101,
                "entity": "Updated Whiff Ace",
                "predicted_rate": 0.36,
                "sample_size": 250,
                "minimum_sample": 100,
                "last_game_date": "2026-09-22",
            }
        ]
    ).to_csv(outputs_dir / "predictions" / "model_leaderboards.csv", index=False)

    pd.DataFrame(
        [
            {
                "window_days": 14,
                "profile_key": "roto_balance",
                "rank": 1,
                "pitcher_id": 101,
                "pitcher_name": "Updated Radar Ace",
                "fantasy_signal": 91.5,
                "window_end": "2026-09-22",
            }
        ]
    ).to_csv(outputs_dir / "fantasy" / "pitcher_fantasy_radar.csv", index=False)

    pd.DataFrame([{"model": "ridge_retrained", "mae": 1.72}]).to_csv(
        outputs_dir / "forecast" / "evaluation.csv", index=False
    )
    pd.DataFrame([{"pitcher_id": 101, "pitcher_name": "Updated Comparison Ace"}]).to_csv(
        outputs_dir / "forecast" / "comparison.csv", index=False
    )
    (outputs_dir / "hitters" / "evaluation.json").write_text(
        json.dumps([{"category": "HR", "mae": 0.41}]), encoding="utf-8"
    )
    (outputs_dir / "hitters" / "evaluation_manifest.json").write_text(
        json.dumps({"sources": []}), encoding="utf-8"
    )

    config = {
        "paths": {
            "database": str(db_path),
            "outputs_dir": str(outputs_dir),
            "dashboard_snapshot": str(snapshot_path),
        }
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return db_path, outputs_dir, snapshot_path, config_path


class DashboardSnapshotMergeTests(unittest.TestCase):
    def test_preserved_live_queries_constant_matches_contract(self):
        expected = {
            "starter_forecast_history",
            "starter_live_monitor",
            "starter_forecasts",
            "matchup_stream_planner",
            "hitter_schedule",
            "fantasy_hitters",
            "hitter_metadata",
            "pitch_summary",
            "location_density",
        }
        self.assertEqual(set(snapshot_mod.PRESERVED_LIVE_QUERIES), expected)

    def test_merge_existing_snapshot_preserves_live_archives_and_schedules(self):
        existing = _make_sample_existing_snapshot()
        existing_copy = copy.deepcopy(existing)

        new_snapshot = copy.deepcopy(existing)
        new_snapshot["generatedAt"] = "2026-12-23T18:00:00+00:00"
        new_snapshot["coverage"]["actualEnd"] = "2026-09-22"
        # Simulate offseason rebuild where live schedules/archives would be empty or truncated
        for key in snapshot_mod.PRESERVED_LIVE_QUERIES:
            new_snapshot["queries"][key] = {"rows": [], "source": {"label": f"Empty offseason {key}"}}
        # Simulate updated DS queries + a new compact DS query
        new_snapshot["queries"]["model_evaluation"] = {
            "rows": [{"target_key": "whiff", "model": "new_whiff_champion", "log_loss": 0.401}],
            "source": {"label": "Updated model evaluation"},
        }
        new_snapshot["queries"]["model_leaderboard"] = {
            "rows": [{"target_key": "whiff", "entity_type": "pitcher", "rank": 1, "entity": "New Leader"}],
            "source": {"label": "Updated leaderboard"},
        }
        new_snapshot["queries"]["model_calibration"] = {
            "rows": [{"target": "Whiff", "series": "New calibration", "bin": 1}],
            "source": {"label": "Updated calibration"},
        }
        new_snapshot["queries"]["pitch_model_predictions"] = {
            "rows": [{"target_key": "whiff", "pitch_id": 999, "predicted_probability": 0.55}],
            "source": {"label": "Updated predictions"},
        }
        new_snapshot["queries"]["starter_forecast_evaluation"] = {
            "rows": [{"model": "new_ridge", "mae": 1.68}],
            "source": {"label": "Updated forecast eval"},
        }
        new_snapshot["queries"]["hitter_validation"] = {
            "rows": [{"category": "HR", "mae": 0.42}],
            "source": {"label": "Updated hitter validation"},
        }
        new_snapshot["queries"]["pitcher_comparison"] = {
            "rows": [{"pitcher_id": 99, "pitcher_name": "Updated Comparison"}],
            "source": {"label": "Updated comparison"},
        }
        new_snapshot["queries"]["fantasy_pitcher_radar"] = {
            "rows": [{"pitcher_id": 99, "window_days": 14, "fantasy_signal": 94.0}],
            "source": {"label": "Updated fantasy radar"},
        }
        new_snapshot["queries"]["model_drift_audit"] = {
            "rows": [{"month": "2026-09", "psi": 0.04}],
            "source": {"label": "New DS query"},
        }

        merged = snapshot_mod.merge_existing_snapshot(new_snapshot, existing)

        # All 272 archived starts and every preserved query must survive verbatim
        self.assertEqual(len(merged["queries"]["starter_forecast_history"]["rows"]), 272)
        self.assertTrue(len(merged["queries"]["matchup_stream_planner"]["rows"]) > 0)
        for key in snapshot_mod.PRESERVED_LIVE_QUERIES:
            self.assertEqual(merged["queries"][key], existing_copy["queries"][key])

        # Updated DS queries and future compact DS queries must come from new_snapshot
        for key in (
            "model_evaluation",
            "model_calibration",
            "model_leaderboard",
            "pitch_model_predictions",
            "starter_forecast_evaluation",
            "hitter_validation",
            "pitcher_comparison",
            "fantasy_pitcher_radar",
            "model_drift_audit",
        ):
            self.assertEqual(merged["queries"][key], new_snapshot["queries"][key])

        # Coverage and timestamp reflect the new build
        self.assertEqual(merged["generatedAt"], "2026-12-23T18:00:00+00:00")
        self.assertEqual(merged["coverage"]["actualEnd"], "2026-09-22")

    def test_cli_merge_existing_snapshot_flag_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, snapshot_path, config_path = _create_minimal_full_pipeline_fixture(root)
            existing = _make_sample_existing_snapshot()
            snapshot_path.write_text(json.dumps(existing), encoding="utf-8")

            # Note: offseason live CSV/JSON files (matchup_stream_planner.csv, forecast_history.csv,
            # live_monitor.csv, upcoming.csv, radar.json, schedule.json, manifest.json) are intentionally
            # absent from outputs_dir; --merge-existing-snapshot should preserve them from data.json!
            snapshot_mod.main(["--config", str(config_path), "--merge-existing-snapshot"])

            merged = json.loads(snapshot_path.read_text(encoding="utf-8"))
            self.assertEqual(len(merged["queries"]["starter_forecast_history"]["rows"]), 272)
            self.assertEqual(
                merged["queries"]["matchup_stream_planner"],
                existing["queries"]["matchup_stream_planner"],
            )
            self.assertEqual(
                merged["queries"]["pitch_summary"],
                existing["queries"]["pitch_summary"],
            )
            self.assertEqual(
                merged["queries"]["location_density"],
                existing["queries"]["location_density"],
            )
            self.assertEqual(
                merged["queries"]["model_leaderboard"]["rows"][0]["entity"],
                "Updated Whiff Ace",
            )
            self.assertEqual(
                merged["queries"]["starter_forecast_evaluation"]["rows"][0]["model"],
                "ridge_retrained",
            )
            self.assertEqual(
                merged["queries"]["hitter_validation"]["rows"][0]["mae"],
                0.41,
            )
            self.assertEqual(
                merged["queries"]["pitcher_comparison"]["rows"][0]["pitcher_name"],
                "Updated Comparison Ace",
            )
            self.assertEqual(
                merged["queries"]["fantasy_pitcher_radar"]["rows"][0]["pitcher_name"],
                "Updated Radar Ace",
            )
            self.assertEqual(merged["coverage"]["actualEnd"], "2026-09-22")

    def test_cli_without_merge_flag_rebuilds_all_queries_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, outputs_dir, snapshot_path, config_path = _create_minimal_full_pipeline_fixture(root)
            # Supply all live files so non-merge build succeeds completely
            pd.DataFrame(
                [
                    {
                        "profile_key": "roto_balance",
                        "game_datetime_utc": "2026-09-22T23:00:00Z",
                        "stream_score": 81.0,
                    }
                ]
            ).to_csv(outputs_dir / "fantasy" / "matchup_stream_planner.csv", index=False)
            pd.DataFrame([{"model_version": "fresh", "observed_starts": 1}]).to_csv(
                outputs_dir / "forecast" / "live_monitor.csv", index=False
            )
            pd.DataFrame([{"game_pk": 1, "pitcher_name": "Fresh"}]).to_csv(
                outputs_dir / "forecast" / "upcoming.csv", index=False
            )
            pd.DataFrame([{"game_pk": 1, "archive_file": "outputs/forecast/archive/a.csv"}]).to_csv(
                outputs_dir / "forecast" / "forecast_history.csv", index=False
            )
            (outputs_dir / "hitters" / "radar.json").write_text(json.dumps([{"player_id": 1}]), encoding="utf-8")
            (outputs_dir / "hitters" / "schedule.json").write_text(json.dumps([{"team": "NYY"}]), encoding="utf-8")
            (outputs_dir / "hitters" / "manifest.json").write_text(
                json.dumps({"data_through": "2026-09-22", "sources": [], "caveats": []}), encoding="utf-8"
            )

            existing = _make_sample_existing_snapshot()
            snapshot_path.write_text(json.dumps(existing), encoding="utf-8")

            snapshot_mod.main(["--config", str(config_path)])

            rebuilt = json.loads(snapshot_path.read_text(encoding="utf-8"))
            self.assertEqual(len(rebuilt["queries"]["starter_forecast_history"]["rows"]), 1)
            self.assertEqual(
                rebuilt["queries"]["matchup_stream_planner"]["rows"][0]["stream_score"], 81.0
            )


if __name__ == "__main__":
    unittest.main()
