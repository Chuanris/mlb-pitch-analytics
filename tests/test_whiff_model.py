from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from src.train_whiff_model import (
    ALL_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FORBIDDEN_LEAKAGE_COLUMNS,
    IDENTIFIER_COLUMNS,
    MODEL_COMPLEXITY_RANK,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    apply_platt_calibrator,
    assert_feature_contract,
    build_gradient_pipeline,
    evaluate_predictions,
    fit_baseline,
    fit_platt_calibrator,
    main as train_whiff_main,
    make_time_split,
    predict_baseline,
)


def _make_synthetic_whiff_frame(seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    splits = [
        ("2025-04-01", "2025-09-20", 2025, 240, 1000, -1.8),
        ("2026-03-26", "2026-06-10", 2026, 240, 2000, 1.4),
        ("2026-06-15", "2026-08-25", 2026, 180, 3000, 1.4),
    ]
    pitch_id = 1
    for start, end, season, n_rows, game_base, logit_shift in splits:
        dates = pd.date_range(start, end, periods=n_rows)
        for i in range(n_rows):
            speed = float(rng.normal(93.0, 4.0))
            plate_z = float(rng.normal(2.5, 0.8))
            logit = logit_shift + 0.35 * (speed - 93.0) + 0.7 * (plate_z - 2.5)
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
            for col in ALL_NUMERIC_FEATURES:
                row[col] = float(rng.normal(0.0, 1.0))
            row["release_speed"] = speed
            row["plate_z"] = plate_z
            row["balls"] = float(i % 4)
            row["strikes"] = float(i % 3)
            if i % 5 == 0:
                row["pitcher_whiff_rate_prior_200_swings"] = np.nan
            for col in CATEGORICAL_FEATURES:
                row[col] = "A" if i % 2 == 0 else "B"
            row["pitch_type"] = "FF" if i % 2 == 0 else "SL"
            row["batter_stand"] = "R" if i % 3 else "L"
            rows.append(row)
            pitch_id += 1
    return pd.DataFrame(rows)


class WhiffModelTests(unittest.TestCase):
    def test_model_feature_contract_excludes_outcomes_and_future_data(self):
        model_features = set(ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES)
        self.assertFalse(model_features.intersection(FORBIDDEN_LEAKAGE_COLUMNS))
        assert_feature_contract(ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    def test_feature_contract_rejects_leakage(self):
        with self.assertRaises(ValueError):
            assert_feature_contract(["release_speed", "launch_speed"])

    def test_time_split_is_strictly_chronological(self):
        frame = pd.DataFrame(
            {
                "season": [2025, 2025, 2026, 2026, 2026, 2026],
                "game_date": [
                    "2025-04-01",
                    "2025-09-28",
                    "2026-03-25",
                    "2026-04-01",
                    "2026-07-01",
                    "2026-08-30",
                ],
                "target_whiff": [0, 1, 0, 1, 0, 1],
            }
        )
        split = make_time_split(frame)
        self.assertLess(split.train["game_date"].max(), split.validation["game_date"].min())
        self.assertLess(split.validation["game_date"].max(), split.test["game_date"].min())

    def test_smoothed_baseline_falls_back_for_unseen_group(self):
        train = pd.DataFrame(
            {
                "pitch_type": ["FF", "FF", "SL", "SL"],
                "balls": [0, 0, 1, 1],
                "strikes": [0, 0, 2, 2],
                "batter_stand": ["R", "R", "L", "L"],
                "target_whiff": [0, 1, 1, 1],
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
        model = fit_baseline(train)
        predicted = predict_baseline(model, evaluation)
        self.assertAlmostEqual(predicted[0], train["target_whiff"].mean())

    def test_metrics_are_finite(self):
        metrics = evaluate_predictions(pd.Series([0, 0, 1, 1]), np.array([0.1, 0.3, 0.7, 0.9]))
        for value in metrics.values():
            self.assertTrue(np.isfinite(value))

    def test_platt_calibrator_returns_monotonic_probabilities(self):
        raw = np.array([0.05, 0.15, 0.35, 0.55, 0.75, 0.9])
        observed = pd.Series([0, 0, 0, 1, 1, 1])
        calibrator = fit_platt_calibrator(observed, raw)
        calibrated = apply_platt_calibrator(calibrator, raw)
        self.assertTrue(np.all(np.diff(calibrated) > 0))
        self.assertTrue(np.all((calibrated > 0) & (calibrated < 1)))

    def test_build_gradient_pipeline_preserves_numeric_nans_without_imputer(self):
        numeric_cols = ["release_speed", "plate_z", "rolling_rate"]
        categorical_cols = ["pitch_type", "batter_stand"]
        pipeline = build_gradient_pipeline(
            numeric_cols,
            categorical_cols,
            max_iter=15,
            min_samples_leaf=5,
        )
        preprocess = pipeline.named_steps["preprocess"]
        numeric_spec = next(
            transformer
            for name, transformer, _ in preprocess.transformers
            if name == "numeric"
        )
        self.assertEqual(numeric_spec, "passthrough")
        self.assertFalse(isinstance(numeric_spec, SimpleImputer))

        rng = np.random.default_rng(7)
        n = 120
        frame = pd.DataFrame(
            {
                "release_speed": rng.normal(93.0, 3.0, size=n),
                "plate_z": rng.normal(2.5, 0.6, size=n),
                "rolling_rate": rng.uniform(0.1, 0.5, size=n),
                "pitch_type": np.where(np.arange(n) % 2 == 0, "FF", "SL"),
                "batter_stand": np.where(np.arange(n) % 3 == 0, "L", "R"),
            }
        )
        frame.loc[::4, "rolling_rate"] = np.nan
        frame.loc[::10, "plate_z"] = np.nan
        target = ((frame["release_speed"] > 93.0) | frame["rolling_rate"].isna()).astype(int)

        transformed = preprocess.fit_transform(frame)
        expected_nans = int(frame[numeric_cols].isna().sum().sum())
        actual_nans = int(np.isnan(transformed[:, : len(numeric_cols)]).sum())
        self.assertEqual(actual_nans, expected_nans)

        pipeline.fit(frame, target)
        preds = pipeline.predict_proba(frame)[:, 1]
        self.assertEqual(preds.shape, (n,))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all((preds >= 0.0) & (preds <= 1.0)))

    def test_whiff_complexity_rank_and_end_to_end_manifest_fields(self):
        self.assertLess(
            MODEL_COMPLEXITY_RANK["smoothed_group_baseline"],
            MODEL_COMPLEXITY_RANK["logistic_regression"],
        )
        self.assertLess(
            MODEL_COMPLEXITY_RANK["hist_gradient_boosting_rolling_form_pitch_type"],
            MODEL_COMPLEXITY_RANK["hist_gradient_boosting_rolling_form_pitch_type_matchup"],
        )

        frame = _make_synthetic_whiff_frame()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "whiff_test.duckdb"
            out_dir = tmp_path / "outputs"
            cfg_path = tmp_path / "config.json"

            with duckdb.connect(str(db_path)) as con:
                con.execute("CREATE SCHEMA gold")
                con.register("src_frame", frame)
                con.execute("CREATE TABLE gold.training_pitch_whiff AS SELECT * FROM src_frame")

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
            train_whiff_main(["--config", str(cfg_path), "--skip-gradient"])

            manifest = json.loads(
                (out_dir / "models" / "whiff_model_metrics.json").read_text(encoding="utf-8")
            )
            self.assertIn("champion_selection", manifest)
            self.assertIn("parsimony_override", manifest["champion_selection"])
            self.assertIn("comparisons", manifest["champion_selection"])
            self.assertIn("test_bootstrap_vs_baseline", manifest)
            self.assertIn("ci_low", manifest["test_bootstrap_vs_baseline"])
            self.assertIn("ci_high", manifest["test_bootstrap_vs_baseline"])
            self.assertIn("test_bootstrap_vs_runner_up", manifest)
            self.assertIn("candidates", manifest["probability_calibration"])
            self.assertEqual(
                set(manifest["probability_calibration"]["candidates"].keys()),
                {"platt", "beta", "isotonic"},
            )
            self.assertTrue(manifest["probability_calibration"]["accepted"])
            cal_path = out_dir / "models" / "whiff_probability_calibrator.joblib"
            self.assertTrue(cal_path.exists())
            cal_artifact = joblib.load(cal_path)
            self.assertIn(cal_artifact["method"], {"platt", "beta", "isotonic"})


if __name__ == "__main__":
    unittest.main()
