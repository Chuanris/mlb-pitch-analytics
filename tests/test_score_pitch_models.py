from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.model_stats import (
    apply_calibrator,
    fit_beta_calibrator,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
)
from src.build_dashboard_snapshot import prediction_leaderboard_rows
from src.score_pitch_models import (
    TARGETS,
    build_leaderboards,
    leaderboard_rows,
    score_target,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = PROJECT_ROOT / "outputs" / "predictions"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
RECENT_ARTIFACTS_AVAILABLE = (
    (PREDICTION_DIR / "prediction_manifest.json").exists()
    and all(
        (PREDICTION_DIR / f"{target}_recent_predictions.parquet").exists()
        for target in TARGETS
    )
)
TEST_ARTIFACTS_AVAILABLE = all(
    (MODEL_DIR / f"{target}_model_metrics.json").exists()
    and (PREDICTION_DIR / f"{target}_test_predictions.parquet").exists()
    for target in TARGETS
)
LEADERBOARD_ARTIFACT_AVAILABLE = (PREDICTION_DIR / "model_leaderboards.csv").exists()


def _create_scoring_db(con: duckdb.DuckDBPyConnection, target_key: str) -> None:
    spec = TARGETS[target_key]
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    con.execute("CREATE SCHEMA IF NOT EXISTS silver")
    frame = pd.DataFrame(
        {
            "pitch_id": [1, 2, 3, 4],
            "game_pk": [101, 101, 102, 102],
            "game_date": pd.to_datetime(["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-04"]),
            "season": [2026, 2026, 2026, 2026],
            "pitcher_id": [10, 10, 20, 20],
            "pitcher_team": ["AAA", "AAA", "BBB", "BBB"],
            "batter_id": [100, 101, 102, 103],
            "pitch_type": ["FF", "SL", "FF", "CH"],
            "pitch_family": ["fastball", "breaking", "fastball", "offspeed"],
            "count_state": ["0-0", "0-1", "1-1", "2-2"],
            "release_speed": [96.0, 84.0, 94.0, 85.0],
            spec.target_column: [0, 1, 0, 1],
        }
    )
    fact = pd.DataFrame(
        {
            "pitch_id": [1, 2, 3, 4],
            "pitcher_name": ["Pitcher A", "Pitcher A", "Pitcher B", "Pitcher B"],
            "pitch_name": ["4-Seam Fastball", "Slider", "4-Seam Fastball", "Changeup"],
        }
    )
    con.register("tmp_training", frame)
    con.register("tmp_fact", fact)
    con.execute(f"CREATE OR REPLACE TABLE {spec.source_table} AS SELECT * FROM tmp_training")
    con.execute("CREATE OR REPLACE TABLE silver.fact_pitch AS SELECT * FROM tmp_fact")


class PitchModelScoringTests(unittest.TestCase):
    @unittest.skipUnless(
        RECENT_ARTIFACTS_AVAILABLE,
        "Generated recent prediction artifacts are not available in this checkout",
    )
    def test_recent_monitoring_is_separate_and_supports_two_30_day_windows(self):
        manifest = json.loads((PREDICTION_DIR / "prediction_manifest.json").read_text())
        end = pd.Timestamp(manifest["recent_monitoring"]["data_through"])
        for target in TARGETS:
            recent = pd.read_parquet(PREDICTION_DIR / f"{target}_recent_predictions.parquet")
            dates = pd.to_datetime(recent["game_date"])
            self.assertEqual(len(recent), manifest["recent_monitoring"]["rows"][target])
            self.assertTrue(dates.between(end - pd.Timedelta(days=59), end).all())
            self.assertEqual(dates.max(), end)
            self.assertFalse(recent["pitch_id"].duplicated().any())

    def test_leaderboard_direction_rewards_more_whiffs(self):
        frame = pd.DataFrame(
            {
                "pitcher_id": [1, 1, 2, 2],
                "pitcher_name": ["A", "A", "B", "B"],
                "pitcher_team": ["AAA", "AAA", "BBB", "BBB"],
                "pitch_name": ["Slider", "Slider", "Fastball", "Fastball"],
                "actual_event": [1, 0, 0, 0],
                "predicted_probability": [0.7, 0.5, 0.2, 0.2],
                "release_speed": [85.0, 86.0, 95.0, 96.0],
                "game_date": pd.to_datetime(["2026-07-01"] * 4),
            }
        )
        rows = leaderboard_rows(frame, TARGETS["whiff"], "Pitcher", 2)
        self.assertEqual(rows.iloc[0]["entity_label"], "A")
        self.assertGreater(rows.iloc[0]["model_edge_pp"], 0)

    def test_leaderboard_direction_rewards_less_hard_contact(self):
        frame = pd.DataFrame(
            {
                "pitcher_id": [1, 1, 2, 2],
                "pitcher_name": ["A", "A", "B", "B"],
                "pitcher_team": ["AAA", "AAA", "BBB", "BBB"],
                "pitch_name": ["Sweeper", "Sweeper", "Sinker", "Sinker"],
                "actual_event": [0, 0, 1, 0],
                "predicted_probability": [0.2, 0.2, 0.6, 0.4],
                "release_speed": [84.0, 85.0, 94.0, 95.0],
                "game_date": pd.to_datetime(["2026-07-01"] * 4),
            }
        )
        rows = leaderboard_rows(frame, TARGETS["hard_hit"], "Pitcher", 2)
        self.assertEqual(rows.iloc[0]["entity_label"], "A")
        self.assertGreater(rows.iloc[0]["model_edge_pp"], 0)

    def test_leaderboard_rows_include_pitcher_id_and_separate_same_name_pitchers(self):
        frame = pd.DataFrame(
            {
                "pitcher_id": [805074, 805074, 628708, 628708],
                "pitcher_name": ["Marte, Yunior"] * 4,
                "pitcher_team": ["SEA"] * 4,
                "pitch_name": ["4-Seam Fastball", "4-Seam Fastball", "Slider", "Slider"],
                "pitch_type": ["FF", "FF", "SL", "SL"],
                "actual_event": [1, 1, 0, 0],
                "predicted_probability": [0.7, 0.7, 0.2, 0.2],
                "release_speed": [96.0, 96.0, 85.0, 85.0],
                "game_date": pd.to_datetime(["2026-07-01"] * 4),
            }
        )
        pitcher_rows = leaderboard_rows(frame, TARGETS["whiff"], "Pitcher", 2)
        self.assertIn("pitcher_id", pitcher_rows.columns)
        self.assertEqual(pitcher_rows["pitcher_id"].tolist(), [805074, 628708])
        self.assertEqual(pitcher_rows["entity_label"].tolist(), ["Marte, Yunior", "Marte, Yunior"])

        pitch_type_rows = leaderboard_rows(frame, TARGETS["whiff"], "Pitch type", 2)
        self.assertIn("pitcher_id", pitch_type_rows.columns)
        self.assertEqual(len(pitch_type_rows), 2)
        self.assertTrue(all(value is None for value in pitch_type_rows["pitcher_id"]))

    def test_prediction_leaderboard_rows_preserves_integer_pitcher_id_across_csv_round_trip(self):
        whiff_frame = pd.DataFrame(
            {
                "pitcher_id": [805074] * 500 + [628708] * 500,
                "pitcher_name": ["Marte, Yunior"] * 1000,
                "pitcher_team": ["SEA"] * 1000,
                "pitch_name": ["4-Seam Fastball"] * 500 + ["Slider"] * 500,
                "pitch_type": ["FF"] * 500 + ["SL"] * 500,
                "actual_event": [1] * 500 + [0] * 500,
                "predicted_probability": [0.7] * 500 + [0.2] * 500,
                "release_speed": [96.0] * 500 + [85.0] * 500,
                "game_date": pd.to_datetime(["2026-07-01"] * 1000),
            }
        )
        leaderboards = build_leaderboards({"whiff": whiff_frame})
        with tempfile.TemporaryDirectory() as tmp:
            outputs_dir = Path(tmp)
            pred_dir = outputs_dir / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            leaderboards.to_csv(pred_dir / "model_leaderboards.csv", index=False)
            rows = prediction_leaderboard_rows(outputs_dir)

        pitcher_rows = [row for row in rows if row["entity_type"] == "Pitcher"]
        pitch_type_rows = [row for row in rows if row["entity_type"] == "Pitch type"]
        self.assertEqual([row["pitcher_id"] for row in pitcher_rows], [805074, 628708])
        self.assertTrue(all(type(row["pitcher_id"]) is int for row in pitcher_rows))
        self.assertEqual(len(pitch_type_rows), 2)
        self.assertTrue(all(row["pitcher_id"] is None for row in pitch_type_rows))


    def test_score_target_applies_hard_hit_calibrator_when_accepted(self):
        for method, fitter in (
            ("beta", fit_beta_calibrator),
            ("isotonic", fit_isotonic_calibrator),
        ):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                model_dir = Path(tmp)
                dummy = DummyClassifier(strategy="prior")
                # Raw predict_proba returns 0.25 for class 1
                dummy.fit(np.zeros((4, 1)), np.array([0, 0, 0, 1]))
                joblib.dump(
                    {"pipeline": dummy, "features": ["release_speed"]},
                    model_dir / "hard_hit_dummy_base.joblib",
                )
                calibrator = fitter(
                    np.array([0, 1, 1, 1, 1, 1, 1, 1]),
                    np.array([0.05, 0.20, 0.25, 0.25, 0.30, 0.40, 0.60, 0.80]),
                )
                joblib.dump(
                    {
                        "calibrator": calibrator,
                        "base_model": "dummy_base",
                        "method": method,
                    },
                    model_dir / "hard_hit_probability_calibrator.joblib",
                )
                manifest = {
                    "champion": f"dummy_base_{method}_calibrated",
                    "champion_base_model": "dummy_base",
                    "split": {"test_start": "2026-07-01", "test_end": "2026-07-04"},
                    "probability_calibration": {"accepted": True, "method": method},
                }
                (model_dir / "hard_hit_model_metrics.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                with duckdb.connect(":memory:") as con:
                    _create_scoring_db(con, "hard_hit")
                    scored, _ = score_target(con, model_dir, TARGETS["hard_hit"])

                raw_probs = np.full(4, 0.25, dtype=float)
                expected = apply_calibrator(method, calibrator, raw_probs)
                self.assertFalse(np.allclose(scored["predicted_probability"].to_numpy(), raw_probs))
                np.testing.assert_allclose(
                    scored["predicted_probability"].to_numpy(),
                    expected,
                    rtol=1e-6,
                    atol=1e-6,
                )

    def test_score_target_supports_legacy_platt_and_uncalibrated_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            dummy = DummyClassifier(strategy="prior")
            dummy.fit(np.zeros((4, 1)), np.array([0, 0, 0, 1]))
            joblib.dump(
                {"pipeline": dummy, "features": ["release_speed"]},
                model_dir / "whiff_dummy_base.joblib",
            )
            calibrator = fit_platt_calibrator(
                np.array([0, 1, 1, 1, 1, 1]),
                np.array([0.05, 0.25, 0.25, 0.4, 0.6, 0.8]),
            )
            joblib.dump(
                {
                    "calibrator": calibrator,
                    "base_model": "dummy_base",
                    "method": "platt_logistic_on_probability_logit",
                },
                model_dir / "whiff_probability_calibrator.joblib",
            )
            manifest = {
                "champion": "dummy_base_platt_calibrated",
                "champion_base_model": "dummy_base",
                "split": {"test_start": "2026-07-01", "test_end": "2026-07-04"},
                "probability_calibration": {
                    "accepted": True,
                    "method": "platt_logistic_on_probability_logit",
                },
            }
            (model_dir / "whiff_model_metrics.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with duckdb.connect(":memory:") as con:
                _create_scoring_db(con, "whiff")
                scored, _ = score_target(con, model_dir, TARGETS["whiff"])

            raw_probs = np.full(4, 0.25, dtype=float)
            expected = apply_calibrator("platt_logistic_on_probability_logit", calibrator, raw_probs)
            np.testing.assert_allclose(
                scored["predicted_probability"].to_numpy(),
                expected,
                rtol=1e-6,
                atol=1e-6,
            )

            # Legacy calibrator artifact without explicit "method" key falls back to Platt
            joblib.dump(
                {"calibrator": calibrator, "base_model": "dummy_base"},
                model_dir / "whiff_probability_calibrator.joblib",
            )
            manifest["probability_calibration"] = {"accepted": True}
            (model_dir / "whiff_model_metrics.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with duckdb.connect(":memory:") as con:
                _create_scoring_db(con, "whiff")
                scored_legacy, _ = score_target(con, model_dir, TARGETS["whiff"])
            np.testing.assert_allclose(
                scored_legacy["predicted_probability"].to_numpy(),
                expected,
                rtol=1e-6,
                atol=1e-6,
            )

            # Uncalibrated target (accepted=False) returns raw model probabilities
            manifest["probability_calibration"] = {"accepted": False, "method": "none"}
            manifest["champion"] = "dummy_base"
            (model_dir / "whiff_model_metrics.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with duckdb.connect(":memory:") as con:
                _create_scoring_db(con, "whiff")
                scored_raw, _ = score_target(con, model_dir, TARGETS["whiff"])
            np.testing.assert_allclose(
                scored_raw["predicted_probability"].to_numpy(),
                raw_probs,
                rtol=1e-6,
                atol=1e-6,
            )

    @unittest.skipUnless(
        TEST_ARTIFACTS_AVAILABLE,
        "Generated test prediction artifacts are not available in this checkout",
    )
    def test_prediction_artifacts_reconcile_to_test_manifests(self):
        for target_key in TARGETS:
            manifest = json.loads(
                (MODEL_DIR / f"{target_key}_model_metrics.json").read_text(encoding="utf-8")
            )
            frame = pd.read_parquet(
                PREDICTION_DIR / f"{target_key}_test_predictions.parquet"
            )
            champion = manifest["champion"]
            self.assertEqual(len(frame), manifest["metrics"][champion]["test"]["rows"])
            self.assertEqual(frame["pitch_id"].nunique(), len(frame))
            self.assertEqual(set(frame["model"]), {champion})
            self.assertTrue(frame["predicted_probability"].between(0, 1).all())
            self.assertEqual(
                frame["game_date"].min().date().isoformat(), manifest["split"]["test_start"]
            )
            self.assertEqual(
                frame["game_date"].max().date().isoformat(), manifest["split"]["test_end"]
            )

    def test_score_run_value_and_stuff_location_leaderboard_contract(self):
        from sklearn.dummy import DummyRegressor
        from src.score_pitch_models import (
            build_stuff_location_leaderboard,
            score_run_value,
        )

        # Preserve TARGETS backward compatibility for whiff/hard_hit leaderboards & 500-row cap
        self.assertEqual(set(TARGETS.keys()), {"whiff", "hard_hit"})

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            # Create simple deterministic regressors for stuff, location, pitching_plus
            for component, constant_pred in (
                ("stuff", -0.02),
                ("location", -0.01),
                ("pitching_plus", -0.03),
            ):
                reg = DummyRegressor(strategy="constant", constant=constant_pred)
                reg.fit(np.zeros((2, 1)), np.array([constant_pred, constant_pred]))
                joblib.dump(
                    {
                        "pipeline": reg,
                        "features": ["release_speed"],
                        "component": component,
                    },
                    model_dir / f"run_value_{component}.joblib",
                )

            manifest = {
                "split": {"test_start": "2026-07-01", "test_end": "2026-07-04"},
                "plus_calibration": {
                    "stuff": {"mean": 0.0, "std": 0.02},
                    "location": {"mean": 0.0, "std": 0.01},
                    "pitching_plus": {"mean": 0.0, "std": 0.03},
                },
            }
            (model_dir / "run_value_model_metrics.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            with duckdb.connect(":memory:") as con:
                con.execute("CREATE SCHEMA gold; CREATE SCHEMA silver")
                n_a, n_b, n_c = 320, 310, 50
                total = n_a + n_b + n_c
                dates = pd.date_range("2026-07-01", "2026-07-04", periods=total)
                pitchers = [805074] * n_a + [628708] * n_b + [999999] * n_c
                teams = ["SEA"] * n_a + ["NYM"] * n_b + ["BOS"] * n_c
                throws = ["R"] * n_a + ["L"] * n_b + ["R"] * n_c
                training = pd.DataFrame(
                    {
                        "pitch_id": np.arange(1, total + 1),
                        "game_pk": np.arange(1, total + 1) // 20 + 1000,
                        "game_date": dates,
                        "season": [2026] * total,
                        "pitcher_id": pitchers,
                        "pitcher_team": teams,
                        "pitcher_throws": throws,
                        "batter_id": [100] * total,
                        "pitch_type": ["FF"] * total,
                        "pitch_family": ["fastball"] * total,
                        "count_state": ["0-0"] * total,
                        "release_speed": [95.0] * total,
                        "target_run_exp": [-0.025] * n_a + [0.015] * n_b + [0.0] * n_c,
                    }
                )
                fact = pd.DataFrame(
                    {
                        "pitch_id": np.arange(1, total + 1),
                        "pitcher_name": ["Marte, Yunior"] * (n_a + n_b) + ["Small Sample"] * n_c,
                        "pitch_name": ["4-Seam Fastball"] * total,
                    }
                )
                con.register("tmp_rv", training)
                con.register("tmp_fact", fact)
                con.execute(
                    "CREATE TABLE gold.training_pitch_run_value AS SELECT * FROM tmp_rv"
                )
                con.execute("CREATE TABLE silver.fact_pitch AS SELECT * FROM tmp_fact")

                scored, _ = score_run_value(con, model_dir)
                recent_scored, _ = score_run_value(con, model_dir, recent_through="2026-07-04")
                empty_scored, _ = score_run_value(con, model_dir, recent_through="2026-10-15")

            self.assertEqual(len(scored), total)
            self.assertEqual(len(recent_scored), total)
            self.assertTrue(empty_scored.empty)
            self.assertTrue(build_stuff_location_leaderboard(empty_scored).empty)
            np.testing.assert_allclose(scored["stuff_plus"].to_numpy(), 110.0)
            np.testing.assert_allclose(scored["location_plus"].to_numpy(), 110.0)
            np.testing.assert_allclose(scored["pitching_plus"].to_numpy(), 110.0)

            # Adjust one pitcher's pitching_plus to verify ranking order & min 300 threshold
            scored.loc[scored["pitcher_id"] == 628708, "pitching_plus"] = 95.0
            scored.loc[scored["pitcher_id"] == 628708, "predicted_run_exp_pitching_plus"] = 0.015
            board = build_stuff_location_leaderboard(scored, minimum_sample=300)

            self.assertEqual(board["pitcher_id"].tolist(), [805074, 628708])
            self.assertEqual(board["pitches"].tolist(), [320, 310])
            self.assertEqual(board["pitcher_name"].tolist(), ["Marte, Yunior", "Marte, Yunior"])
            self.assertEqual(board["team"].tolist(), ["SEA", "NYM"])
            self.assertEqual(board["pitcher_throws"].tolist(), ["R", "L"])
            for col in (
                "pitcher_id",
                "pitcher_name",
                "team",
                "pitcher_throws",
                "pitches",
                "stuff_plus",
                "location_plus",
                "pitching_plus",
                "expected_run_value_per_100",
                "observed_run_value_per_100",
                "first_game_date",
                "last_game_date",
            ):
                self.assertIn(col, board.columns)
            self.assertAlmostEqual(float(board.iloc[0]["expected_run_value_per_100"]), -3.0, places=6)
            self.assertAlmostEqual(float(board.iloc[0]["observed_run_value_per_100"]), -2.5, places=6)

    @unittest.skipUnless(
        LEADERBOARD_ARTIFACT_AVAILABLE,
        "Generated model leaderboard is not available in this checkout",
    )
    def test_leaderboard_artifact_respects_sample_thresholds(self):
        frame = pd.read_csv(PREDICTION_DIR / "model_leaderboards.csv")
        self.assertTrue((frame["sample_size"] >= frame["minimum_sample"]).all())
        for _, group in frame.groupby(["target_key", "entity_type"]):
            expected = list(range(1, len(group) + 1))
            self.assertEqual(group.sort_values("rank")["rank"].tolist(), expected)


if __name__ == "__main__":
    unittest.main()
