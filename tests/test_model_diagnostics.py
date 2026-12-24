from __future__ import annotations

import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from src.model_diagnostics import (
    DRIFT_FEATURES,
    FEATURE_GROUP_MAP,
    SEMANTIC_FEATURE_GROUPS,
    _normalize_positive_shap_values,
    assign_cold_start_tier,
    compute_calibration_slope_intercept,
    compute_feature_drift,
    compute_grouped_permutation_importance,
    compute_ks_statistic,
    compute_monthly_calibration_drift,
    compute_psi,
    compute_shap_summary,
    compute_slice_metrics,
    main as diagnostics_main,
    map_feature_to_group,
)
from src.model_stats import fit_platt_calibrator
from src.train_hard_hit_model import (
    HARD_HIT_MATCHUP_NUMERIC_FEATURES,
    HARD_HIT_PHYSICS_EB_PAIRS,
    HARD_HIT_PITCH_TYPE_ROLLING_NUMERIC_FEATURES,
    HARD_HIT_RECENT_FORM_NUMERIC_FEATURES,
    HARD_HIT_ROLLING_NUMERIC_FEATURES,
)
from src.train_whiff_model import (
    ALL_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    WHIFF_PHYSICS_EB_PAIRS,
    build_gradient_pipeline,
    build_lightgbm_pipeline,
)


def _make_synthetic_pitch_frame(
    n: int = 320,
    seed: int = 42,
    target_col: str = "target_whiff",
    count_col: str = "pitcher_swings_prior_200",
    rate_col: str = "pitcher_whiff_rate_prior_200_swings",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    release_speed = rng.normal(94.0, 3.0, n)
    plate_z = rng.normal(2.5, 0.7, n)
    plate_x = rng.normal(0.0, 0.6, n)
    release_speed_change = rng.normal(0.0, 4.0, n)
    balls = rng.integers(0, 4, n)
    strikes = rng.integers(0, 3, n)
    # Cover all four cold-start tiers: 0, 1-50, 51-199, 200
    tier_choices = np.array([0.0, 20.0, 120.0, 200.0])
    prior_counts = rng.choice(tier_choices, size=n, p=[0.2, 0.25, 0.25, 0.3])
    prior_rates = np.where(prior_counts == 0.0, np.nan, rng.uniform(0.15, 0.40, n))
    pitch_type = rng.choice(["FF", "SL", "CH"], size=n)
    pitch_family = np.where(pitch_type == "FF", "Fastball", np.where(pitch_type == "SL", "Breaking", "Offspeed"))
    count_state = [f"{b}-{s}" for b, s in zip(balls, strikes)]
    tracking_regime = rng.choice(["PRE_2026_TRACKING", "2026_ABS_ALIGNMENT"], size=n)

    logit = (
        -0.6
        + 0.35 * (release_speed - 94.0)
        + 0.85 * (plate_z - 2.5)
        - 0.15 * release_speed_change
        + 0.4 * (strikes - balls)
        + 2.0 * (np.nan_to_num(prior_rates, nan=0.25) - 0.25)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob).astype(int)

    dates = pd.date_range("2026-06-15", periods=n, freq="6h").normalize()
    frame = pd.DataFrame(
        {
            "pitch_id": np.arange(1, n + 1, dtype=int),
            "game_pk": np.arange(1, n + 1, dtype=int) // 8 + 1000,
            "game_date": dates,
            "season": 2026,
            "pitcher_id": rng.integers(100, 120, n),
            "batter_id": rng.integers(200, 240, n),
            "release_speed": release_speed,
            "plate_z": plate_z,
            "plate_x": plate_x,
            "release_speed_change": release_speed_change,
            "balls": balls.astype(float),
            "strikes": strikes.astype(float),
            count_col: prior_counts,
            rate_col: prior_rates,
            "pitch_type": pitch_type,
            "pitch_family": pitch_family,
            "count_state": count_state,
            "tracking_regime": tracking_regime,
            "previous_pitch_type": rng.choice(["FF", "SL", "CH", None], size=n),
            target_col: y,
            "_true_prob": prob,
        }
    )
    return frame


class ModelDiagnosticsTests(unittest.TestCase):
    def test_psi_and_ks_detect_shifted_distribution_and_zero_on_identical(self) -> None:
        rng = np.random.default_rng(42)
        base = rng.normal(loc=2.5, scale=0.6, size=2000)
        shifted = rng.normal(loc=3.5, scale=0.6, size=2000)

        psi_identical = compute_psi(base, base.copy())
        ks_identical = compute_ks_statistic(base, base.copy())
        self.assertIsNotNone(psi_identical)
        self.assertAlmostEqual(psi_identical, 0.0, places=9)
        self.assertAlmostEqual(ks_identical["ks_statistic"], 0.0, places=9)
        self.assertAlmostEqual(ks_identical["ks_p_value"], 1.0, places=9)

        psi_shifted = compute_psi(base, shifted)
        ks_shifted = compute_ks_statistic(base, shifted)
        self.assertIsNotNone(psi_shifted)
        self.assertGreater(psi_shifted, 0.25)
        self.assertGreater(ks_shifted["ks_statistic"], 0.30)
        self.assertLess(ks_shifted["ks_p_value"], 0.01)

        # Discrete binary feature (like in_zone_flag) must also detect shift cleanly.
        binary_base = rng.binomial(1, 0.50, size=2000).astype(float)
        binary_shifted = rng.binomial(1, 0.85, size=2000).astype(float)
        self.assertAlmostEqual(compute_psi(binary_base, binary_base.copy()), 0.0, places=9)
        self.assertGreater(compute_psi(binary_base, binary_shifted), 0.25)

    def test_slice_error_analysis_covers_cold_start_and_calibration_slope(self) -> None:
        frame = _make_synthetic_pitch_frame(n=600, seed=7)
        predicted = frame["_true_prob"].to_numpy(dtype=float)

        tiers = assign_cold_start_tier(frame["pitcher_swings_prior_200"])
        self.assertEqual(set(tiers.unique()), {"0", "1-50", "51-199", "200"})
        # Missing values map to cold-start tier "0".
        self.assertEqual(assign_cold_start_tier(pd.Series([np.nan, 0, 1, 50, 51, 199, 200])).tolist(),
                         ["0", "0", "1-50", "1-50", "51-199", "51-199", "200"])

        slices = compute_slice_metrics(
            frame=frame,
            predicted=predicted,
            target_col="target_whiff",
            cold_start_count_col="pitcher_swings_prior_200",
        )
        for dimension in ("cold_start_tier", "pitch_family", "count_state", "tracking_regime"):
            self.assertIn(dimension, slices)
            total_rows = sum(entry["rows"] for entry in slices[dimension].values())
            self.assertEqual(total_rows, len(frame))

        self.assertEqual(list(slices["cold_start_tier"].keys()), ["0", "1-50", "51-199", "200"])
        cold_zero = slices["cold_start_tier"]["0"]
        expected_zero_rows = int((frame["pitcher_swings_prior_200"] == 0).sum())
        self.assertEqual(cold_zero["rows"], expected_zero_rows)
        for required_key in (
            "rows",
            "observed_rate",
            "predicted_rate",
            "log_loss",
            "roc_auc",
            "ece",
            "calibration_slope",
        ):
            self.assertIn(required_key, cold_zero)

        self.assertIsNotNone(cold_zero["calibration_slope"])
        self.assertTrue(math.isfinite(cold_zero["calibration_slope"]))

        # Well-calibrated probabilities should yield calibration slope near 1.0.
        slope, intercept = compute_calibration_slope_intercept(
            frame["target_whiff"].to_numpy(dtype=int),
            predicted,
        )
        self.assertIsNotNone(slope)
        self.assertIsNotNone(intercept)
        self.assertGreater(slope, 0.7)
        self.assertLess(slope, 1.3)

        # Single-class slice returns None cleanly instead of NaN or raising.
        single_slope, single_intercept = compute_calibration_slope_intercept(
            np.zeros(10, dtype=int),
            np.linspace(0.1, 0.9, 10),
        )
        self.assertIsNone(single_slope)
        self.assertIsNone(single_intercept)

    def test_shap_group_shares_sum_to_one(self) -> None:
        frame = _make_synthetic_pitch_frame(n=360, seed=11)
        numeric_features = [
            "release_speed",
            "plate_z",
            "plate_x",
            "release_speed_change",
            "balls",
            "strikes",
            "pitcher_swings_prior_200",
            "pitcher_whiff_rate_prior_200_swings",
        ]
        categorical_features = [
            "pitch_type",
            "count_state",
            "previous_pitch_type",
        ]
        eb_pairs = [("pitcher_whiff_rate_prior_200_swings", "pitcher_swings_prior_200", 50.0)]
        feature_cols = numeric_features + categorical_features

        # Verify every production whiff, hard_hit, and EB feature is explicitly mapped.
        all_raw_features = (
            set(ALL_NUMERIC_FEATURES)
            | set(CATEGORICAL_FEATURES)
            | set(HARD_HIT_ROLLING_NUMERIC_FEATURES)
            | set(HARD_HIT_RECENT_FORM_NUMERIC_FEATURES)
            | set(HARD_HIT_PITCH_TYPE_ROLLING_NUMERIC_FEATURES)
            | set(HARD_HIT_MATCHUP_NUMERIC_FEATURES)
        )
        self.assertEqual(sorted(all_raw_features - set(FEATURE_GROUP_MAP.keys())), [])
        for rate_col, _, _ in WHIFF_PHYSICS_EB_PAIRS + HARD_HIT_PHYSICS_EB_PAIRS:
            self.assertEqual(map_feature_to_group(f"numeric__{rate_col}_eb"), "prior_form")
            self.assertEqual(map_feature_to_group(f"{rate_col}_eb"), "prior_form")

        # Verify EB feature name maps to prior_form regardless of transformer prefix.
        self.assertEqual(
            map_feature_to_group("numeric__pitcher_whiff_rate_prior_200_swings_eb"),
            "prior_form",
        )
        self.assertEqual(map_feature_to_group("categorical__pitch_type"), "stuff")
        self.assertEqual(map_feature_to_group("dist_from_zone_edge"), "location")
        self.assertEqual(map_feature_to_group("tunnel_release_delta"), "sequencing")
        self.assertEqual(map_feature_to_group("tracking_regime"), "context")

        # Verify positive-class SHAP output normalization for 2D, 3D, and 2-element list.
        arr_2d = np.arange(12, dtype=float).reshape(4, 3)
        np.testing.assert_array_equal(_normalize_positive_shap_values(arr_2d), arr_2d)
        arr_3d = np.stack([-arr_2d, arr_2d], axis=-1)
        np.testing.assert_array_equal(_normalize_positive_shap_values(arr_3d), arr_2d)
        np.testing.assert_array_equal(_normalize_positive_shap_values([-arr_2d, arr_2d]), arr_2d)

        pipelines = [
            (
                "hgb",
                build_gradient_pipeline(
                    numeric_features,
                    categorical_features,
                    eb_pairs=eb_pairs,
                    max_iter=20,
                    min_samples_leaf=10,
                ),
            ),
            (
                "lgbm",
                build_lightgbm_pipeline(
                    numeric_features,
                    categorical_features,
                    eb_pairs=eb_pairs,
                    n_estimators=20,
                    min_child_samples=10,
                ),
            ),
        ]

        X = frame[feature_cols]
        y = frame["target_whiff"]
        for label, pipe in pipelines:
            with self.subTest(pipeline=label):
                pipe.fit(X, y)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    summary = compute_shap_summary(pipe, X.iloc[:100], top_n=15)
                self.assertEqual(
                    [str(w.message) for w in caught],
                    [],
                    f"Unexpected warnings during SHAP for {label}: {caught}",
                )
                shares = summary["group_shares"]
                self.assertEqual(tuple(shares.keys()), SEMANTIC_FEATURE_GROUPS)
                self.assertAlmostEqual(sum(shares.values()), 1.0, places=6)
                for share in shares.values():
                    self.assertGreaterEqual(share, 0.0)
                    self.assertLessEqual(share, 1.0)
                self.assertGreater(len(summary["top_15_features"]), 0)
                self.assertLessEqual(len(summary["top_15_features"]), 15)

                perm_a = compute_grouped_permutation_importance(
                    pipe, X.iloc[:120], y.iloc[:120], feature_columns=feature_cols, seed=42
                )
                perm_b = compute_grouped_permutation_importance(
                    pipe, X.iloc[:120], y.iloc[:120], feature_columns=feature_cols, seed=42
                )
                self.assertEqual(tuple(perm_a.keys()), SEMANTIC_FEATURE_GROUPS)
                self.assertEqual(perm_a, perm_b)
                # At least one signal group should increase log-loss when permuted.
                self.assertGreater(max(g["log_loss_delta"] for g in perm_a.values()), 0.0)

    def test_end_to_end_diagnostics_cli_writes_strict_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            db_path = root / "test.duckdb"
            outputs_dir = root / "outputs"
            model_dir = outputs_dir / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            config_path = root / "config.json"

            boundaries = {
                "train_end": "2025-09-28",
                "validation_start": "2026-03-25",
                "test_start": "2026-06-13",
                "test_end": "2026-09-03",
            }
            config = {
                "paths": {
                    "database": str(db_path),
                    "outputs_dir": str(outputs_dir),
                },
                "model_evaluation": boundaries,
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            # Build synthetic multi-window tables for whiff, hard_hit, and silver.fact_pitch.
            def build_window_frame(
                dates: pd.DatetimeIndex,
                seed: int,
                target_col: str,
                count_col: str,
                rate_col: str,
                plate_z_shift: float = 0.0,
            ) -> pd.DataFrame:
                df = _make_synthetic_pitch_frame(
                    n=len(dates),
                    seed=seed,
                    target_col=target_col,
                    count_col=count_col,
                    rate_col=rate_col,
                ).drop(columns=["_true_prob"])
                df["game_date"] = dates
                df["season"] = dates.year
                df["plate_z"] = df["plate_z"] + plate_z_shift
                df["release_spin_rate"] = np.random.default_rng(seed + 100).normal(2300.0, 150.0, len(dates))
                df["normalized_plate_z"] = (df["plate_z"] - 1.5) / 2.0
                df["in_zone_flag"] = ((df["plate_x"].abs() <= 0.83) & (df["plate_z"].between(1.5, 3.5))).astype(int)
                df["tracking_regime"] = np.where(df["season"] >= 2026, "2026_ABS_ALIGNMENT", "PRE_2026_TRACKING")
                return df

            train_dates = pd.date_range("2025-04-01", "2025-09-20", periods=200).normalize()
            val_dates = pd.date_range("2026-04-01", "2026-06-10", periods=160).normalize()
            test_dates = pd.date_range("2026-06-15", "2026-09-03", periods=180).normalize()

            whiff_train = build_window_frame(
                train_dates, 1, "target_whiff", "pitcher_swings_prior_200", "pitcher_whiff_rate_prior_200_swings", 0.0
            )
            whiff_val = build_window_frame(
                val_dates, 2, "target_whiff", "pitcher_swings_prior_200", "pitcher_whiff_rate_prior_200_swings", 0.9
            )
            whiff_test = build_window_frame(
                test_dates, 3, "target_whiff", "pitcher_swings_prior_200", "pitcher_whiff_rate_prior_200_swings", 0.9
            )
            whiff_all = pd.concat([whiff_train, whiff_val, whiff_test], ignore_index=True)

            hh_train = build_window_frame(
                train_dates, 4, "target_hard_hit", "pitcher_batted_balls_prior_200", "pitcher_hard_hit_rate_allowed_prior_200_batted_balls", 0.0
            )
            hh_val = build_window_frame(
                val_dates, 5, "target_hard_hit", "pitcher_batted_balls_prior_200", "pitcher_hard_hit_rate_allowed_prior_200_batted_balls", 0.9
            )
            hh_test = build_window_frame(
                test_dates, 6, "target_hard_hit", "pitcher_batted_balls_prior_200", "pitcher_hard_hit_rate_allowed_prior_200_batted_balls", 0.9
            )
            hh_all = pd.concat([hh_train, hh_val, hh_test], ignore_index=True)

            fact_pitch = whiff_all[["game_date", *DRIFT_FEATURES]].copy()

            con = duckdb.connect(str(db_path))
            try:
                con.execute("CREATE SCHEMA silver")
                con.execute("CREATE SCHEMA gold")
                con.register("fact_df", fact_pitch)
                con.execute("CREATE TABLE silver.fact_pitch AS SELECT * FROM fact_df")
                con.register("whiff_df", whiff_all)
                con.execute("CREATE TABLE gold.training_pitch_whiff AS SELECT * FROM whiff_df")
                con.register("hh_df", hh_all)
                con.execute("CREATE TABLE gold.training_pitch_hard_hit AS SELECT * FROM hh_df")
            finally:
                con.close()

            # Fit one HGB champion (whiff) and one LightGBM champion (hard_hit) + calibrator.
            whiff_num = [
                "release_speed", "plate_z", "plate_x", "release_speed_change",
                "balls", "strikes", "pitcher_swings_prior_200", "pitcher_whiff_rate_prior_200_swings",
            ]
            whiff_cat = ["pitch_type", "count_state", "previous_pitch_type"]
            whiff_pipe = build_gradient_pipeline(
                whiff_num,
                whiff_cat,
                eb_pairs=[("pitcher_whiff_rate_prior_200_swings", "pitcher_swings_prior_200", 50.0)],
                max_iter=15,
                min_samples_leaf=10,
            )
            whiff_feats = whiff_num + whiff_cat
            whiff_pipe.fit(whiff_train[whiff_feats], whiff_train["target_whiff"])
            whiff_cal = fit_platt_calibrator(
                whiff_val["target_whiff"],
                whiff_pipe.predict_proba(whiff_val[whiff_feats])[:, 1],
            )
            joblib.dump(
                {"pipeline": whiff_pipe, "features": whiff_feats},
                model_dir / "whiff_hist_gradient_boosting_physics_eb_rolling.joblib",
            )
            joblib.dump(
                {"calibrator": whiff_cal, "method": "platt"},
                model_dir / "whiff_probability_calibrator.joblib",
            )
            (model_dir / "whiff_model_metrics.json").write_text(
                json.dumps(
                    {
                        "champion": "hist_gradient_boosting_physics_eb_rolling_platt_calibrated",
                        "champion_base_model": "hist_gradient_boosting_physics_eb_rolling",
                        "probability_calibration": {"accepted": True, "selected_method": "platt"},
                    }
                ),
                encoding="utf-8",
            )

            hh_num = [
                "release_speed", "plate_z", "plate_x", "release_speed_change",
                "balls", "strikes", "pitcher_batted_balls_prior_200",
                "pitcher_hard_hit_rate_allowed_prior_200_batted_balls",
            ]
            hh_cat = ["pitch_type", "count_state", "previous_pitch_type"]
            hh_pipe = build_lightgbm_pipeline(
                hh_num,
                hh_cat,
                eb_pairs=[
                    ("pitcher_hard_hit_rate_allowed_prior_200_batted_balls", "pitcher_batted_balls_prior_200", 50.0)
                ],
                n_estimators=15,
                min_child_samples=10,
            )
            hh_feats = hh_num + hh_cat
            hh_pipe.fit(hh_train[hh_feats], hh_train["target_hard_hit"])
            joblib.dump(
                {"pipeline": hh_pipe, "features": hh_feats},
                model_dir / "hard_hit_lightgbm_physics_eb_rolling.joblib",
            )
            (model_dir / "hard_hit_model_metrics.json").write_text(
                json.dumps(
                    {
                        "champion": "lightgbm_physics_eb_rolling",
                        "champion_base_model": "lightgbm_physics_eb_rolling",
                        "probability_calibration": {"accepted": False, "selected_method": None},
                    }
                ),
                encoding="utf-8",
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                diagnostics_main(["--config", str(config_path), "--sample-size", "120"])
            self.assertEqual([str(w.message) for w in caught], [])

            out_path = model_dir / "model_diagnostics.json"
            self.assertTrue(out_path.is_file())
            raw_text = out_path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_text)
            self.assertNotIn("Infinity", raw_text)
            payload = json.loads(raw_text)

            for key in (
                "shap_feature_groups",
                "slice_metrics",
                "feature_drift",
                "monthly_calibration_drift",
            ):
                self.assertIn(key, payload)

            for target in ("whiff", "hard_hit"):
                self.assertIn(target, payload["shap_feature_groups"])
                self.assertAlmostEqual(
                    sum(payload["shap_feature_groups"][target]["group_shares"].values()),
                    1.0,
                    places=6,
                )
                self.assertIn(target, payload["slice_metrics"])
                self.assertIn("cold_start_tier", payload["slice_metrics"][target])
                self.assertIn(target, payload["monthly_calibration_drift"])
                self.assertGreater(len(payload["monthly_calibration_drift"][target]), 0)

            # plate_z had a +0.9 ft shift from 2025 -> 2026 so train_to_validation PSI must exceed 0.25.
            t2v_plate_z = payload["feature_drift"]["transitions"]["train_to_validation"]["features"]["plate_z"]
            self.assertGreater(t2v_plate_z["psi"], 0.25)

            # Confirm compute_feature_drift and compute_monthly_calibration_drift are also directly callable.
            drift_direct = compute_feature_drift(fact_pitch, boundaries)
            self.assertIn("transitions", drift_direct)
            monthly_direct = compute_monthly_calibration_drift(
                whiff_test,
                whiff_pipe.predict_proba(whiff_test[whiff_feats])[:, 1],
                target_col="target_whiff",
                split_name="test",
            )
            self.assertGreater(len(monthly_direct), 0)
            self.assertIn("calibration_slope", monthly_direct[0])
            self.assertIn("calibration_intercept", monthly_direct[0])
            self.assertIn("ece", monthly_direct[0])


if __name__ == "__main__":
    unittest.main()
