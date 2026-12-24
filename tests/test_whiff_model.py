from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from src.model_stats import Float64NumericTransformer
from src.train_whiff_model import (
    ALL_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FORBIDDEN_LEAKAGE_COLUMNS,
    IDENTIFIER_COLUMNS,
    MODEL_COMPLEXITY_RANK,
    NUMERIC_FEATURES,
    PHYSICS_NUMERIC_FEATURES,
    TARGET_COLUMN,
    WHIFF_PHYSICS_EB_PAIRS,
    LightGBMFramePreprocessor,
    _SmoothedGroupBaselineEstimator,
    apply_platt_calibrator,
    assert_feature_contract,
    build_gradient_pipeline,
    build_lightgbm_pipeline,
    evaluate_predictions,
    fit_baseline,
    fit_platt_calibrator,
    generate_pitcher_grouped_oof,
    main as train_whiff_main,
    make_time_split,
    predict_baseline,
    tune_lightgbm_expanding_cv,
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
            row["same_hand_flag"] = float(i % 2)
            row["pitcher_swings_prior_200"] = float(max(0, (i % 20) * 5))
            if i % 5 == 0:
                row["pitcher_whiff_rate_prior_200_swings"] = np.nan
                row["pitcher_swings_prior_200"] = 0.0
                row["velo_diff_vs_ff"] = np.nan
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
        self.assertIsInstance(numeric_spec, Float64NumericTransformer)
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

    def test_build_gradient_pipeline_handles_nullable_int32_pd_na(self):
        numeric_cols = ["release_speed", "previous_pitch_number"]
        categorical_cols = ["pitch_type", "batter_stand"]
        pipeline = build_gradient_pipeline(
            numeric_cols,
            categorical_cols,
            max_iter=15,
            min_samples_leaf=5,
        )

        rng = np.random.default_rng(19)
        n = 120
        prev_pitch = pd.Series(
            [pd.NA if i % 4 == 0 else (i % 7) + 1 for i in range(n)],
            dtype=pd.Int32Dtype(),
        )
        frame = pd.DataFrame(
            {
                "release_speed": rng.normal(93.0, 3.0, size=n),
                "previous_pitch_number": prev_pitch,
                "pitch_type": np.where(np.arange(n) % 2 == 0, "FF", "SL"),
                "batter_stand": np.where(np.arange(n) % 3 == 0, "L", "R"),
            }
        )
        target = ((frame["release_speed"] > 93.0) | frame["previous_pitch_number"].isna()).astype(int)

        preprocess = pipeline.named_steps["preprocess"]
        transformed = preprocess.fit_transform(frame)
        self.assertEqual(transformed.dtype, np.float64)
        self.assertEqual(int(np.isnan(transformed[:, 1]).sum()), int(prev_pitch.isna().sum()))
        self.assertIn("numeric__previous_pitch_number", list(preprocess.get_feature_names_out()))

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

            oof_path = out_dir / "predictions" / "whiff_oof_2025.parquet"
            val_pred_path = out_dir / "predictions" / "whiff_val_predictions.parquet"
            self.assertTrue(oof_path.exists())
            self.assertTrue(val_pred_path.exists())
            required_cols = {
                "pitch_id",
                "game_pk",
                "game_date",
                "pitcher_id",
                "predicted_probability",
                "actual_event",
            }
            oof_df = pd.read_parquet(oof_path)
            val_df = pd.read_parquet(val_pred_path)
            self.assertTrue(required_cols.issubset(oof_df.columns))
            self.assertTrue(required_cols.issubset(val_df.columns))
            self.assertEqual(len(oof_df), 240)
            self.assertEqual(len(val_df), 240)

    def test_lightgbm_pipeline_with_eb_rolling_handles_cold_start_nans(self):
        import warnings

        expected_physics = [
            "same_hand_flag",
            "plate_x_batter_rel",
            "pfx_x_arm_side",
            "dist_from_zone_edge",
            "tunnel_release_delta",
            "velo_diff_vs_ff",
            "ivb_diff_vs_ff",
            "hb_diff_vs_ff",
        ]
        self.assertEqual(PHYSICS_NUMERIC_FEATURES, expected_physics)
        for col in expected_physics:
            self.assertIn(col, ALL_NUMERIC_FEATURES)

        rng = np.random.default_rng(77)
        n = 180
        numeric_cols = [
            "release_speed",
            "velo_diff_vs_ff",
            "ivb_diff_vs_ff",
            "hb_diff_vs_ff",
            "pitcher_swings_prior_200",
            "pitcher_whiff_rate_prior_200_swings",
            "batter_swings_prior_50",
            "batter_whiff_rate_prior_50_swings",
        ]
        categorical_cols = ["pitch_type", "batter_stand"]
        eb_pairs = [
            ("pitcher_whiff_rate_prior_200_swings", "pitcher_swings_prior_200", 50.0),
            ("batter_whiff_rate_prior_50_swings", "batter_swings_prior_50", 25.0),
        ]
        frame = pd.DataFrame(
            {
                "release_speed": rng.normal(94.0, 3.0, size=n),
                "velo_diff_vs_ff": rng.normal(-4.0, 3.0, size=n),
                "ivb_diff_vs_ff": rng.normal(-5.0, 4.0, size=n),
                "hb_diff_vs_ff": rng.normal(3.0, 4.0, size=n),
                "pitcher_swings_prior_200": rng.integers(0, 200, size=n).astype(float),
                "pitcher_whiff_rate_prior_200_swings": rng.uniform(0.1, 0.45, size=n),
                "batter_swings_prior_50": rng.integers(0, 50, size=n).astype(float),
                "batter_whiff_rate_prior_50_swings": rng.uniform(0.1, 0.45, size=n),
                "pitch_type": np.where(np.arange(n) % 2 == 0, "FF", "SL"),
                "batter_stand": np.where(np.arange(n) % 3 == 0, "L", "R"),
            }
        )
        # Cold-start NaNs in fastball diff and rolling rates
        frame.loc[::3, "velo_diff_vs_ff"] = np.nan
        frame.loc[::4, "pitcher_whiff_rate_prior_200_swings"] = np.nan
        frame.loc[::4, "pitcher_swings_prior_200"] = 0.0
        frame.loc[::5, "batter_whiff_rate_prior_50_swings"] = np.nan
        target = ((frame["release_speed"] > 94.0) ^ (frame["pitch_type"] == "SL")).astype(int)

        cold_start_eval = frame.iloc[:20].copy()
        cold_start_eval["velo_diff_vs_ff"] = np.nan
        cold_start_eval["pitcher_whiff_rate_prior_200_swings"] = np.nan
        cold_start_eval["pitcher_swings_prior_200"] = 0.0
        cold_start_eval["batter_whiff_rate_prior_50_swings"] = np.nan
        cold_start_eval.loc[cold_start_eval.index[0], "pitch_type"] = "KN"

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
        frame = _make_synthetic_whiff_frame(seed=2025)
        train_frame = frame[frame["season"] == 2025].reset_index(drop=True)
        # Give 10 distinct pitchers so 5-fold GroupKFold has 2 pitchers per fold
        train_frame["pitcher_id"] = 1000 + (np.arange(len(train_frame)) % 10)
        feature_cols = [
            "release_speed",
            "plate_z",
            "velo_diff_vs_ff",
            "pitcher_swings_prior_200",
            "pitcher_whiff_rate_prior_200_swings",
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
                        "pitcher_swings_prior_200",
                        "pitcher_whiff_rate_prior_200_swings",
                    ],
                    ["pitch_type", "batter_stand"],
                    eb_pairs=[
                        ("pitcher_whiff_rate_prior_200_swings", "pitcher_swings_prior_200", 50.0)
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
        # Every pitcher appears in validation of exactly one fold
        self.assertTrue((oof.groupby("pitcher_id")["oof_fold"].nunique() == 1).all())
        self.assertEqual(oof["oof_fold"].nunique(), 5)
        # Zero train/val pitcher overlap per fold
        self.assertEqual(len(fold_train_indices), 5)
        for fold_idx, tr_idx_set in enumerate(fold_train_indices):
            train_pitchers = set(train_frame.loc[list(tr_idx_set), "pitcher_id"].tolist())
            val_pitchers = set(oof.loc[oof["oof_fold"] == fold_idx, "pitcher_id"].tolist())
            self.assertTrue(val_pitchers)
            self.assertTrue(train_pitchers.isdisjoint(val_pitchers))

        # Small synthetic frame clamping (< n_splits unique pitchers)
        small = train_frame[train_frame["pitcher_id"].isin([1000, 1001, 1002])].reset_index(drop=True)
        oof_small = generate_pitcher_grouped_oof(
            train_frame=small,
            build_fn=build_fn,
            feature_columns=feature_cols,
            target_col=TARGET_COLUMN,
            n_splits=5,
        )
        self.assertEqual(len(oof_small), len(small))
        self.assertEqual(oof_small["oof_fold"].nunique(), 3)

        # Single pitcher must raise ValueError
        one_pitcher = train_frame[train_frame["pitcher_id"] == 1000].reset_index(drop=True)
        with self.assertRaises(ValueError):
            generate_pitcher_grouped_oof(
                train_frame=one_pitcher,
                build_fn=build_fn,
                feature_columns=feature_cols,
                target_col=TARGET_COLUMN,
                n_splits=5,
            )

    def test_expanding_cv_and_full_whiff_gradient_training_manifest(self):
        frame = _make_synthetic_whiff_frame(seed=777)
        train_2025 = frame[frame["season"] == 2025].reset_index(drop=True)
        best_params, cv_summary = tune_lightgbm_expanding_cv(
            train_frame=train_2025,
            numeric_features=["release_speed", "plate_z", "velo_diff_vs_ff"],
            categorical_features=["pitch_type", "batter_stand"],
            target_col=TARGET_COLUMN,
            eb_pairs=None,
            n_splits=3,
            param_grid=[
                {"num_leaves": 7, "min_child_samples": 5, "learning_rate": 0.05},
                {"num_leaves": 15, "min_child_samples": 5, "learning_rate": 0.08},
            ],
            base_model_overrides={"n_estimators": 15},
        )
        self.assertIn("num_leaves", best_params)
        self.assertEqual(cv_summary["n_splits"], 3)
        self.assertEqual(len(cv_summary["candidates"]), 2)
        for cand in cv_summary["candidates"]:
            self.assertEqual(len(cand["fold_log_losses"]), 3)
            for fold_info in cand["fold_boundaries"]:
                self.assertLess(fold_info["train_end"], fold_info["val_start"])

        self.assertIn("hist_gradient_boosting_physics", MODEL_COMPLEXITY_RANK)
        self.assertIn("hist_gradient_boosting_physics_eb_rolling", MODEL_COMPLEXITY_RANK)
        self.assertIn("lightgbm_physics_eb_rolling", MODEL_COMPLEXITY_RANK)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "whiff_full.duckdb"
            out_dir = tmp_path / "outputs"
            cfg_path = tmp_path / "config.json"

            with duckdb.connect(str(db_path)) as con:
                con.execute("CREATE SCHEMA gold")
                con.register("src_frame", frame)
                con.execute("CREATE TABLE gold.training_pitch_whiff AS SELECT * FROM src_frame")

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
            train_whiff_main(["--config", str(cfg_path)])

            manifest = json.loads(
                (out_dir / "models" / "whiff_model_metrics.json").read_text(encoding="utf-8")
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
            self.assertTrue((out_dir / "predictions" / "whiff_oof_2025.parquet").exists())
            self.assertTrue((out_dir / "predictions" / "whiff_val_predictions.parquet").exists())

    def test_lightgbm_preprocessor_module_and_cross_process_joblib_load(self):
        self.assertEqual(LightGBMFramePreprocessor.__module__, "src.model_stats")
        self.assertEqual(_SmoothedGroupBaselineEstimator.__module__, "src.model_stats")

        repo_root = Path(__file__).resolve().parents[1]
        frame = _make_synthetic_whiff_frame(seed=909)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "whiff_pickle.duckdb"
            out_dir = tmp_path / "outputs"
            cfg_path = tmp_path / "config.json"

            with duckdb.connect(str(db_path)) as con:
                con.execute("CREATE SCHEMA metadata")
                con.execute(
                    "CREATE TABLE metadata.dataset_version (run_id VARCHAR, mode VARCHAR, data_through DATE)"
                )
                con.execute(
                    "INSERT INTO metadata.dataset_version VALUES ('run-1', 'sample', DATE '2026-08-25')"
                )
                con.execute("CREATE SCHEMA gold")
                con.register("src_frame", frame)
                con.execute("CREATE TABLE gold.training_pitch_whiff AS SELECT * FROM src_frame")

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

            train_proc = subprocess.run(
                [sys.executable, "-m", "src.train_whiff_model", "--config", str(cfg_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                train_proc.returncode,
                0,
                f"train_whiff_model subprocess failed:\nSTDOUT:\n{train_proc.stdout}\nSTDERR:\n{train_proc.stderr}",
            )

            lgbm_joblib_path = out_dir / "models" / "whiff_lightgbm_physics_eb_rolling.joblib"
            self.assertTrue(lgbm_joblib_path.is_file())

            load_proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import joblib, sys; "
                        "bundle = joblib.load(sys.argv[1]); "
                        "prep = bundle['pipeline'].named_steps['preprocess']; "
                        "assert prep.__class__.__module__ == 'src.model_stats', prep.__class__.__module__; "
                        "print(prep.__class__.__module__)"
                    ),
                    str(lgbm_joblib_path),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                load_proc.returncode,
                0,
                f"Cross-process joblib.load failed:\nSTDOUT:\n{load_proc.stdout}\nSTDERR:\n{load_proc.stderr}",
            )
            self.assertEqual(load_proc.stdout.strip(), "src.model_stats")


if __name__ == "__main__":
    unittest.main()
