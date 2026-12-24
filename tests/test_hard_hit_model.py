from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from src.train_hard_hit_model import (
    HARD_HIT_MATCHUP_NUMERIC_FEATURES,
    HARD_HIT_PHYSICS_EB_PAIRS,
    HARD_HIT_PITCH_TYPE_ROLLING_NUMERIC_FEATURES,
    HARD_HIT_RECENT_FORM_NUMERIC_FEATURES,
    HARD_HIT_ROLLING_NUMERIC_FEATURES,
    MODEL_COMPLEXITY_RANK,
    PHYSICS_NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_lightgbm_pipeline,
    evaluate_predictions,
    fit_baseline,
    generate_pitcher_grouped_oof,
    main as train_hard_hit_main,
    predict_baseline,
)
from src.train_whiff_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _make_synthetic_hard_hit_frame(seed: int = 321) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    all_numeric = (
        NUMERIC_FEATURES
        + PHYSICS_NUMERIC_FEATURES
        + HARD_HIT_ROLLING_NUMERIC_FEATURES
        + HARD_HIT_RECENT_FORM_NUMERIC_FEATURES
        + HARD_HIT_PITCH_TYPE_ROLLING_NUMERIC_FEATURES
        + HARD_HIT_MATCHUP_NUMERIC_FEATURES
    )
    rows = []
    splits = [
        ("2025-04-01", "2025-09-20", 2025, 240, 1000, -1.7),
        ("2026-03-26", "2026-06-10", 2026, 240, 2000, 1.3),
        ("2026-06-15", "2026-08-25", 2026, 180, 3000, 1.3),
    ]
    pitch_id = 1
    for start, end, season, n_rows, game_base, logit_shift in splits:
        dates = pd.date_range(start, end, periods=n_rows)
        for i in range(n_rows):
            speed = float(rng.normal(93.0, 4.0))
            plate_z = float(rng.normal(2.5, 0.8))
            logit = logit_shift + 0.3 * (speed - 93.0) - 0.6 * (plate_z - 2.5)
            prob = 1.0 / (1.0 + np.exp(-logit))
            target = int(rng.random() < prob)
            row = {
                "pitch_id": pitch_id,
                "game_pk": game_base + (i // 8),
                "game_date": dates[i].date(),
                "season": season,
                "pitcher_id": 100 + (i % 6),
                "batter_id": 200 + (i % 10),
                TARGET_COLUMN: target,
            }
            for col in all_numeric:
                row[col] = float(rng.normal(0.0, 1.0))
            row["release_speed"] = speed
            row["plate_z"] = plate_z
            row["balls"] = float(i % 4)
            row["strikes"] = float(i % 3)
            row["same_hand_flag"] = float(i % 2)
            row["pitcher_batted_balls_prior_200"] = float(max(0, (i % 20) * 4))
            if i % 5 == 0:
                row["matchup_hard_hit_rate_prior_20_batted_balls"] = np.nan
                row["pitcher_hard_hit_rate_allowed_prior_200_batted_balls"] = np.nan
                row["pitcher_batted_balls_prior_200"] = 0.0
                row["velo_diff_vs_ff"] = np.nan
            for col in CATEGORICAL_FEATURES:
                row[col] = "A" if i % 2 == 0 else "B"
            row["pitch_type"] = "FF" if i % 2 == 0 else "SL"
            row["batter_stand"] = "R" if i % 3 else "L"
            rows.append(row)
            pitch_id += 1
    return pd.DataFrame(rows)


class HardHitModelTests(unittest.TestCase):
    def test_rolling_features_do_not_include_contact_outcomes(self):
        forbidden_tokens = {"launch_speed", "launch_angle", "estimated_woba"}
        all_history_features = (
            HARD_HIT_ROLLING_NUMERIC_FEATURES
            + HARD_HIT_PITCH_TYPE_ROLLING_NUMERIC_FEATURES
            + HARD_HIT_MATCHUP_NUMERIC_FEATURES
        )
        self.assertFalse(set(all_history_features).intersection(forbidden_tokens))

    def test_smoothed_baseline_falls_back_for_unseen_group(self):
        train = pd.DataFrame(
            {
                "pitch_type": ["FF", "FF", "SL", "SL"],
                "balls": [0, 0, 1, 1],
                "strikes": [0, 0, 2, 2],
                "batter_stand": ["R", "R", "L", "L"],
                TARGET_COLUMN: [0, 1, 1, 1],
            }
        )
        evaluation = pd.DataFrame(
            {
                "pitch_type": ["CH"],
                "balls": [3],
                "strikes": [2],
                "batter_stand": ["R"],
            }
        )
        predicted = predict_baseline(fit_baseline(train), evaluation)
        self.assertAlmostEqual(predicted[0], train[TARGET_COLUMN].mean())

    def test_metrics_are_finite(self):
        metrics = evaluate_predictions(
            pd.Series([0, 0, 1, 1]),
            np.array([0.1, 0.3, 0.7, 0.9]),
        )
        for value in metrics.values():
            self.assertTrue(np.isfinite(value))

    def test_complexity_rank_penalizes_noisy_matchup_variants(self):
        self.assertLess(
            MODEL_COMPLEXITY_RANK["hist_gradient_boosting_rolling_form"],
            MODEL_COMPLEXITY_RANK["hist_gradient_boosting_rolling_form_matchup"],
        )
        self.assertLess(
            MODEL_COMPLEXITY_RANK["hist_gradient_boosting_rolling_form_pitch_type"],
            MODEL_COMPLEXITY_RANK["hist_gradient_boosting_rolling_form_pitch_type_matchup"],
        )

    def test_train_hard_hit_model_records_calibration_parsimony_and_bootstraps(self):
        frame = _make_synthetic_hard_hit_frame()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "hard_hit_test.duckdb"
            out_dir = tmp_path / "outputs"
            cfg_path = tmp_path / "config.json"

            with duckdb.connect(str(db_path)) as con:
                con.execute("CREATE SCHEMA gold")
                con.register("src_frame", frame)
                con.execute("CREATE TABLE gold.training_pitch_hard_hit AS SELECT * FROM src_frame")

            cfg_path.write_text(
                json.dumps(
                    {
                        "paths": {
                            "database": str(db_path),
                            "outputs_dir": str(out_dir),
                        },
                        "model_evaluation": {
                            "train_end": "2025-12-31",
                            "validation_start": "2026-03-25",
                            "test_start": "2026-06-13",
                            "test_end": "2026-09-22",
                        },
                    }
                ),
                encoding="utf-8",
            )
            train_hard_hit_main(["--config", str(cfg_path), "--skip-gradient"])

            manifest = json.loads(
                (out_dir / "models" / "hard_hit_model_metrics.json").read_text(encoding="utf-8")
            )
            self.assertIn("champion_base_model", manifest)
            self.assertIn("champion_selection", manifest)
            self.assertIn("parsimony_override", manifest["champion_selection"])
            self.assertIn("comparisons", manifest["champion_selection"])
            self.assertIn("probability_calibration", manifest)
            self.assertIn("candidates", manifest["probability_calibration"])
            self.assertEqual(
                set(manifest["probability_calibration"]["candidates"].keys()),
                {"platt", "beta", "isotonic"},
            )
            self.assertTrue(manifest["probability_calibration"]["accepted"])
            self.assertIn("test_bootstrap_vs_baseline", manifest)
            self.assertIn("ci_low", manifest["test_bootstrap_vs_baseline"])
            self.assertIn("ci_high", manifest["test_bootstrap_vs_baseline"])
            self.assertIn("test_bootstrap_vs_runner_up", manifest)

            cal_path = out_dir / "models" / "hard_hit_probability_calibrator.joblib"
            self.assertTrue(cal_path.exists())
            cal_artifact = joblib.load(cal_path)
            self.assertIn(cal_artifact["method"], {"platt", "beta", "isotonic"})
            self.assertEqual(cal_artifact["base_model"], manifest["champion_base_model"])
            self.assertTrue(
                manifest["champion"].endswith(f"_{cal_artifact['method']}_calibrated")
            )

    def test_parsimony_gate_blocks_noisy_matchup_model_within_noise_floor(self):
        from src.train_whiff_model import finalize_champion_and_calibration
        from src.train_hard_hit_model import calibration_rows, monthly_rows

        rng = np.random.default_rng(99)
        n_val = 400
        n_test = 200
        val_dates = pd.date_range("2026-04-01", "2026-06-01", periods=n_val)
        test_dates = pd.date_range("2026-06-20", "2026-08-01", periods=n_test)

        true_val_p = rng.uniform(0.25, 0.75, size=n_val)
        y_val = (rng.random(n_val) < true_val_p).astype(int)
        true_test_p = rng.uniform(0.25, 0.75, size=n_test)
        y_test = (rng.random(n_test) < true_test_p).astype(int)

        val_df = pd.DataFrame(
            {
                "game_date": val_dates,
                "game_pk": 1000 + (np.arange(n_val) // 8),
                TARGET_COLUMN: y_val,
            }
        )
        test_df = pd.DataFrame(
            {
                "game_date": test_dates,
                "game_pk": 2000 + (np.arange(n_test) // 8),
                TARGET_COLUMN: y_test,
            }
        )

        baseline_val = np.full(n_val, y_val.mean())
        baseline_test = np.full(n_test, y_val.mean())
        pitch_type_val = true_val_p.copy()
        pitch_type_test = true_test_p.copy()

        # Construct a higher-complexity matchup candidate with tiny noisy validation advantage
        noise = rng.normal(0.0, 0.015, size=n_val)
        matchup_val = np.clip(pitch_type_val + noise, 1e-4, 1.0 - 1e-4)
        # Nudge slightly toward y_val so point validation log_loss is barely lower, but within CI noise
        step = 0.002 * (y_val - pitch_type_val)
        matchup_val = np.clip(matchup_val + step, 1e-4, 1.0 - 1e-4)
        while evaluate_predictions(val_df[TARGET_COLUMN], matchup_val)["log_loss"] >= evaluate_predictions(
            val_df[TARGET_COLUMN], pitch_type_val
        )["log_loss"]:
            matchup_val = np.clip(matchup_val + 0.001 * (y_val - matchup_val), 1e-4, 1.0 - 1e-4)
        matchup_test = np.clip(pitch_type_test + rng.normal(0.0, 0.02, size=n_test), 1e-4, 1.0 - 1e-4)

        prediction_cache = {
            "validation": {
                "smoothed_group_baseline": baseline_val,
                "hist_gradient_boosting_rolling_form_pitch_type": pitch_type_val,
                "hist_gradient_boosting_rolling_form_pitch_type_matchup": matchup_val,
            },
            "test": {
                "smoothed_group_baseline": baseline_test,
                "hist_gradient_boosting_rolling_form_pitch_type": pitch_type_test,
                "hist_gradient_boosting_rolling_form_pitch_type_matchup": matchup_test,
            },
        }
        metrics = {
            name: {
                "validation": evaluate_predictions(val_df[TARGET_COLUMN], prediction_cache["validation"][name]),
                "test": evaluate_predictions(test_df[TARGET_COLUMN], prediction_cache["test"][name]),
            }
            for name in prediction_cache["validation"]
        }
        selection = finalize_champion_and_calibration(
            target_column=TARGET_COLUMN,
            partitions={"validation": val_df, "test": test_df},
            metrics=metrics,
            prediction_cache=prediction_cache,
            complexity_rank=MODEL_COMPLEXITY_RANK,
            evaluate_fn=evaluate_predictions,
            calibration_rows_fn=calibration_rows,
            monthly_rows_fn=monthly_rows,
            calibration_output=[],
            monthly_output=[],
            n_boot=200,
            seed=42,
        )
        self.assertEqual(
            selection["champion_base_model"],
            "hist_gradient_boosting_rolling_form_pitch_type",
        )
        self.assertTrue(selection["champion_selection"]["parsimony_override"])
        self.assertEqual(
            selection["champion_selection"]["best_unconstrained_model"],
            "hist_gradient_boosting_rolling_form_pitch_type_matchup",
        )

    def test_lightgbm_pipeline_with_eb_rolling_handles_cold_start_nans(self):
        import warnings

        rng = np.random.default_rng(88)
        n = 180
        numeric_cols = [
            "release_speed",
            "velo_diff_vs_ff",
            "ivb_diff_vs_ff",
            "hb_diff_vs_ff",
            "pitcher_batted_balls_prior_200",
            "pitcher_hard_hit_rate_allowed_prior_200_batted_balls",
            "batter_batted_balls_prior_50",
            "batter_hard_hit_rate_prior_50_batted_balls",
        ]
        categorical_cols = ["pitch_type", "batter_stand"]
        eb_pairs = [
            (
                "pitcher_hard_hit_rate_allowed_prior_200_batted_balls",
                "pitcher_batted_balls_prior_200",
                50.0,
            ),
            (
                "batter_hard_hit_rate_prior_50_batted_balls",
                "batter_batted_balls_prior_50",
                25.0,
            ),
        ]
        frame = pd.DataFrame(
            {
                "release_speed": rng.normal(93.0, 3.5, size=n),
                "velo_diff_vs_ff": rng.normal(-3.5, 3.0, size=n),
                "ivb_diff_vs_ff": rng.normal(-4.0, 3.5, size=n),
                "hb_diff_vs_ff": rng.normal(2.5, 4.0, size=n),
                "pitcher_batted_balls_prior_200": rng.integers(0, 200, size=n).astype(float),
                "pitcher_hard_hit_rate_allowed_prior_200_batted_balls": rng.uniform(
                    0.25, 0.55, size=n
                ),
                "batter_batted_balls_prior_50": rng.integers(0, 50, size=n).astype(float),
                "batter_hard_hit_rate_prior_50_batted_balls": rng.uniform(0.25, 0.55, size=n),
                "pitch_type": np.where(np.arange(n) % 2 == 0, "FF", "SI"),
                "batter_stand": np.where(np.arange(n) % 3 == 0, "L", "R"),
            }
        )
        frame.loc[::3, "velo_diff_vs_ff"] = np.nan
        frame.loc[::4, "pitcher_hard_hit_rate_allowed_prior_200_batted_balls"] = np.nan
        frame.loc[::4, "pitcher_batted_balls_prior_200"] = 0.0
        frame.loc[::5, "batter_hard_hit_rate_prior_50_batted_balls"] = np.nan
        target = ((frame["release_speed"] > 93.0) ^ (frame["pitch_type"] == "SI")).astype(int)

        cold_start_eval = frame.iloc[:20].copy()
        cold_start_eval["velo_diff_vs_ff"] = np.nan
        cold_start_eval["pitcher_hard_hit_rate_allowed_prior_200_batted_balls"] = np.nan
        cold_start_eval["pitcher_batted_balls_prior_200"] = 0.0
        cold_start_eval["batter_hard_hit_rate_prior_50_batted_balls"] = np.nan
        cold_start_eval.loc[cold_start_eval.index[0], "pitch_type"] = "FS"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe = build_lightgbm_pipeline(
                numeric_cols,
                categorical_cols,
                eb_pairs=eb_pairs,
                n_estimators=20,
                min_child_samples=5,
                num_leaves=15,
            )
            pipe.fit(frame, target)
            preds = pipe.predict_proba(cold_start_eval)[:, 1]

        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        self.assertEqual(user_warnings, [], f"Unexpected LightGBM warnings: {user_warnings}")
        self.assertEqual(preds.shape, (len(cold_start_eval),))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all((preds > 0.0) & (preds < 1.0)))

    def test_pitcher_grouped_oof_covers_every_train_row_without_pitcher_overlap(self):
        frame = _make_synthetic_hard_hit_frame(seed=2026)
        train_frame = frame[frame["season"] == 2025].reset_index(drop=True)
        train_frame["pitcher_id"] = 2000 + (np.arange(len(train_frame)) % 10)
        feature_cols = [
            "release_speed",
            "plate_z",
            "velo_diff_vs_ff",
            "pitcher_batted_balls_prior_200",
            "pitcher_hard_hit_rate_allowed_prior_200_batted_balls",
            "pitch_type",
            "batter_stand",
        ]
        fold_train_indices: list[set[int]] = []

        class _SpyWrapper:
            def __init__(self, inner):
                self._inner = inner

            def fit(self, X, y):
                fold_train_indices.append(set(X.index.tolist()))
                self._inner.fit(X, y)
                return self

            def predict_proba(self, X):
                return self._inner.predict_proba(X)

        def build_fn():
            return _SpyWrapper(
                build_lightgbm_pipeline(
                    [
                        "release_speed",
                        "plate_z",
                        "velo_diff_vs_ff",
                        "pitcher_batted_balls_prior_200",
                        "pitcher_hard_hit_rate_allowed_prior_200_batted_balls",
                    ],
                    ["pitch_type", "batter_stand"],
                    eb_pairs=[
                        (
                            "pitcher_hard_hit_rate_allowed_prior_200_batted_balls",
                            "pitcher_batted_balls_prior_200",
                            50.0,
                        )
                    ],
                    n_estimators=15,
                    min_child_samples=5,
                    num_leaves=7,
                )
            )

        oof = generate_pitcher_grouped_oof(
            train_frame=train_frame,
            build_fn=build_fn,
            feature_columns=feature_cols,
            target_col=TARGET_COLUMN,
            n_splits=5,
        )
        required_cols = {
            "pitch_id",
            "game_pk",
            "game_date",
            "pitcher_id",
            "predicted_probability",
            "actual_event",
        }
        self.assertTrue(required_cols.issubset(oof.columns))
        self.assertEqual(len(oof), len(train_frame))
        self.assertEqual(oof["pitch_id"].tolist(), train_frame["pitch_id"].tolist())
        self.assertTrue(np.all(np.isfinite(oof["predicted_probability"])))
        self.assertTrue(
            np.all((oof["predicted_probability"] > 0.0) & (oof["predicted_probability"] < 1.0))
        )
        self.assertTrue((oof.groupby("pitcher_id")["oof_fold"].nunique() == 1).all())
        self.assertEqual(oof["oof_fold"].nunique(), 5)
        self.assertEqual(len(fold_train_indices), 5)
        for fold_idx, tr_idx_set in enumerate(fold_train_indices):
            train_pitchers = set(train_frame.loc[list(tr_idx_set), "pitcher_id"].tolist())
            val_pitchers = set(oof.loc[oof["oof_fold"] == fold_idx, "pitcher_id"].tolist())
            self.assertTrue(val_pitchers)
            self.assertTrue(train_pitchers.isdisjoint(val_pitchers))

    def test_full_hard_hit_gradient_training_exports_oof_and_physics_ablation(self):
        self.assertTrue(len(HARD_HIT_PHYSICS_EB_PAIRS) >= 4)
        self.assertIn("hist_gradient_boosting_physics", MODEL_COMPLEXITY_RANK)
        self.assertIn("hist_gradient_boosting_physics_eb_rolling", MODEL_COMPLEXITY_RANK)
        self.assertIn("lightgbm_physics_eb_rolling", MODEL_COMPLEXITY_RANK)

        frame = _make_synthetic_hard_hit_frame(seed=888)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "hard_hit_full.duckdb"
            out_dir = tmp_path / "outputs"
            cfg_path = tmp_path / "config.json"

            with duckdb.connect(str(db_path)) as con:
                con.execute("CREATE SCHEMA gold")
                con.register("src_frame", frame)
                con.execute("CREATE TABLE gold.training_pitch_hard_hit AS SELECT * FROM src_frame")

            cfg_path.write_text(
                json.dumps(
                    {
                        "paths": {"database": str(db_path), "outputs_dir": str(out_dir)},
                        "model_evaluation": {
                            "train_end": "2025-12-31",
                            "validation_start": "2026-03-25",
                            "test_start": "2026-06-13",
                            "test_end": "2026-09-22",
                        },
                    }
                ),
                encoding="utf-8",
            )
            train_hard_hit_main(["--config", str(cfg_path)])

            manifest = json.loads(
                (out_dir / "models" / "hard_hit_model_metrics.json").read_text(encoding="utf-8")
            )
            for key in (
                "hist_gradient_boosting_physics",
                "hist_gradient_boosting_physics_eb_rolling",
                "lightgbm_physics_eb_rolling",
            ):
                self.assertIn(key, manifest["metrics"])
            self.assertIn("physics_ablation", manifest)
            self.assertIsNotNone(manifest["physics_ablation"])
            self.assertIn("lightgbm_vs_hgb", manifest)
            self.assertIsNotNone(manifest["lightgbm_vs_hgb"])
            self.assertIn("lightgbm_expanding_cv", manifest)
            self.assertIn("oof_artifacts", manifest)

            oof_path = out_dir / "predictions" / "hard_hit_oof_2025.parquet"
            val_path = out_dir / "predictions" / "hard_hit_val_predictions.parquet"
            self.assertTrue(oof_path.exists())
            self.assertTrue(val_path.exists())
            required_cols = {
                "pitch_id",
                "game_pk",
                "game_date",
                "pitcher_id",
                "predicted_probability",
                "actual_event",
            }
            oof_df = pd.read_parquet(oof_path)
            val_df = pd.read_parquet(val_path)
            self.assertTrue(required_cols.issubset(oof_df.columns))
            self.assertTrue(required_cols.issubset(val_df.columns))
            self.assertEqual(len(oof_df), 240)
            self.assertEqual(len(val_df), 240)


if __name__ == "__main__":
    unittest.main()
