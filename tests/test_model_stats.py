from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from src.model_stats import (
    EmpiricalBayesRollingTransformer,
    Float64NumericTransformer,
    _SmoothedGroupBaselineEstimator,
    apply_beta_calibrator,
    apply_calibrator,
    apply_isotonic_calibrator,
    apply_platt_calibrator,
    binary_log_loss,
    cluster_bootstrap_metric_diff,
    expected_calibration_error,
    fit_beta_calibrator,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    select_champion_with_parsimony,
    select_validation_calibrator,
)


class ModelStatsTests(unittest.TestCase):
    def test_cluster_bootstrap_detects_real_improvement_and_rejects_noise(self):
        rng = np.random.default_rng(123)
        n_clusters = 80
        rows_per_cluster = 30
        n = n_clusters * rows_per_cluster
        cluster_ids = np.repeat(np.arange(1000, 1000 + n_clusters), rows_per_cluster)

        signal = rng.normal(0.0, 1.0, size=n)
        true_prob = 1.0 / (1.0 + np.exp(-signal))
        y_true = rng.binomial(1, true_prob)

        pred_good = np.clip(true_prob + rng.normal(0.0, 0.02, size=n), 0.02, 0.98)
        pred_weak = np.clip(0.5 * true_prob + 0.25 + rng.normal(0.0, 0.05, size=n), 0.02, 0.98)

        real_result = cluster_bootstrap_metric_diff(
            y_true,
            pred_good,
            pred_weak,
            cluster_ids,
            metric_fn=binary_log_loss,
            n_boot=500,
            seed=42,
        )
        self.assertEqual(
            set(real_result.keys()),
            {"diff", "ci_low", "ci_high", "p_value", "n_clusters", "is_significant"},
        )
        self.assertEqual(real_result["n_clusters"], n_clusters)
        self.assertLess(real_result["diff"], 0.0)
        self.assertLess(real_result["ci_high"], 0.0)
        self.assertLess(real_result["p_value"], 0.05)
        self.assertTrue(real_result["is_significant"])

        # Pure zero-mean cluster-level symmetric noise around the same predictions
        cluster_noise = rng.normal(0.0, 0.015, size=n_clusters)
        noise_per_row = cluster_noise[cluster_ids - 1000]
        pred_noisy_a = np.clip(pred_good + noise_per_row, 0.02, 0.98)
        pred_noisy_b = np.clip(pred_good - noise_per_row, 0.02, 0.98)

        noise_result = cluster_bootstrap_metric_diff(
            y_true,
            pred_noisy_a,
            pred_noisy_b,
            cluster_ids,
            metric_fn=binary_log_loss,
            n_boot=500,
            seed=42,
        )
        self.assertEqual(noise_result["n_clusters"], n_clusters)
        self.assertLessEqual(noise_result["ci_low"], 0.0)
        self.assertGreaterEqual(noise_result["ci_high"], 0.0)
        self.assertGreaterEqual(noise_result["p_value"], 0.05)
        self.assertFalse(noise_result["is_significant"])

    def test_cluster_bootstrap_handles_zero_variance_and_single_cluster(self):
        y_true = np.array([0, 1, 0, 1, 0, 1, 1, 0])
        pred_a = np.array([0.2, 0.8, 0.3, 0.7, 0.25, 0.75, 0.85, 0.15])
        pred_b = np.array([0.4, 0.6, 0.45, 0.55, 0.4, 0.6, 0.6, 0.4])
        multi_clusters = np.array([1, 1, 2, 2, 3, 3, 4, 4])
        single_cluster = np.ones(len(y_true), dtype=int)

        identical_res = cluster_bootstrap_metric_diff(
            y_true,
            pred_a,
            pred_a.copy(),
            multi_clusters,
            metric_fn=binary_log_loss,
            n_boot=200,
            seed=42,
        )
        self.assertEqual(identical_res["diff"], 0.0)
        self.assertEqual(identical_res["ci_low"], 0.0)
        self.assertEqual(identical_res["ci_high"], 0.0)
        self.assertFalse(identical_res["is_significant"])
        self.assertEqual(identical_res["n_clusters"], 4)
        for key in ("diff", "ci_low", "ci_high", "p_value"):
            self.assertTrue(np.isfinite(identical_res[key]))

        single_res = cluster_bootstrap_metric_diff(
            y_true,
            pred_a,
            pred_b,
            single_cluster,
            metric_fn=binary_log_loss,
            n_boot=200,
            seed=42,
        )
        self.assertEqual(single_res["diff"], 0.0)
        self.assertEqual(single_res["ci_low"], 0.0)
        self.assertEqual(single_res["ci_high"], 0.0)
        self.assertFalse(single_res["is_significant"])
        self.assertEqual(single_res["n_clusters"], 1)
        for key in ("diff", "ci_low", "ci_high", "p_value"):
            self.assertTrue(np.isfinite(single_res[key]))

    def test_cluster_bootstrap_performance_on_150k_rows_and_1200_clusters(self):
        rng = np.random.default_rng(7)
        n_rows = 150_000
        n_clusters = 1_200
        cluster_ids = rng.integers(0, n_clusters, size=n_rows)
        p = rng.uniform(0.1, 0.9, size=n_rows)
        y = rng.binomial(1, p)
        pred_a = np.clip(p + rng.normal(0.0, 0.03, size=n_rows), 0.01, 0.99)
        pred_b = np.clip(p + rng.normal(0.0, 0.06, size=n_rows), 0.01, 0.99)

        t0 = time.perf_counter()
        result = cluster_bootstrap_metric_diff(
            y,
            pred_a,
            pred_b,
            cluster_ids,
            metric_fn=binary_log_loss,
            n_boot=1000,
            seed=42,
        )
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 2.0, f"Bootstrap took {elapsed:.3f}s on 150k rows")
        self.assertEqual(result["n_clusters"], n_clusters)
        expected_diff = binary_log_loss(y, pred_a) - binary_log_loss(y, pred_b)
        self.assertAlmostEqual(result["diff"], expected_diff, places=10)
        self.assertTrue(result["is_significant"])

    def test_cluster_bootstrap_supports_custom_and_non_additive_metrics(self):
        rng = np.random.default_rng(99)
        n_clusters = 30
        rows_per_cluster = 25
        n = n_clusters * rows_per_cluster
        clusters = np.repeat(np.arange(n_clusters), rows_per_cluster)
        latent = rng.normal(0.0, 1.2, size=n)
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-latent)))
        pred_a = 1.0 / (1.0 + np.exp(-latent))
        pred_b = 1.0 / (1.0 + np.exp(-0.3 * latent))

        # sklearn log_loss fast path
        sk_ll = cluster_bootstrap_metric_diff(y, pred_a, pred_b, clusters, metric_fn=log_loss, n_boot=200, seed=42)
        self.assertAlmostEqual(sk_ll["diff"], log_loss(y, pred_a) - log_loss(y, pred_b), places=9)
        self.assertTrue(sk_ll["is_significant"])

        # sklearn brier & rmse fast paths
        brier_res = cluster_bootstrap_metric_diff(
            y, pred_a, pred_b, clusters, metric_fn=brier_score_loss, n_boot=200, seed=42
        )
        self.assertAlmostEqual(
            brier_res["diff"],
            brier_score_loss(y, pred_a) - brier_score_loss(y, pred_b),
            places=9,
        )
        rmse_res = cluster_bootstrap_metric_diff(
            y, pred_a, pred_b, clusters, metric_fn=root_mean_squared_error, n_boot=200, seed=42
        )
        self.assertAlmostEqual(
            rmse_res["diff"],
            root_mean_squared_error(y, pred_a) - root_mean_squared_error(y, pred_b),
            places=9,
        )

        # Custom additive lambda
        custom_mse = lambda yt, yp: float(np.mean((yt - yp) ** 2))
        custom_res = cluster_bootstrap_metric_diff(
            y, pred_a, pred_b, clusters, metric_fn=custom_mse, n_boot=200, seed=42
        )
        self.assertAlmostEqual(custom_res["diff"], brier_res["diff"], places=9)
        self.assertAlmostEqual(custom_res["ci_low"], brier_res["ci_low"], places=6)

        # Non-additive metric (ROC AUC, higher is better so pred_a - pred_b > 0)
        pred_b_auc = 1.0 / (1.0 + np.exp(-(0.5 * latent + rng.normal(0.0, 1.5, size=n))))
        auc_res = cluster_bootstrap_metric_diff(
            y, pred_a, pred_b_auc, clusters, metric_fn=roc_auc_score, n_boot=100, seed=42
        )
        self.assertGreater(auc_res["diff"], 0.0)
        self.assertGreater(auc_res["ci_low"], 0.0)
        self.assertTrue(auc_res["is_significant"])

    def test_parsimony_gate_keeps_simpler_model_within_noise_floor(self):
        rng = np.random.default_rng(2026)
        n_clusters = 60
        rows_per_cluster = 30
        n = n_clusters * rows_per_cluster
        cluster_ids = np.repeat(np.arange(n_clusters), rows_per_cluster)

        signal = rng.normal(0.0, 1.0, size=n)
        true_prob = 1.0 / (1.0 + np.exp(-signal))
        y_val = rng.binomial(1, true_prob)

        pred_baseline = np.full(n, float(y_val.mean()))
        pred_simple = np.clip(true_prob + rng.normal(0.0, 0.08, size=n), 0.02, 0.98)

        # Complex model improves on ~55% of clusters and degrades on ~45%, giving a tiny
        # favorable point log-loss difference that stays well inside the cluster-bootstrap CI.
        cluster_direction = np.where(np.arange(n_clusters) < 33, 1.0, -1.0)[cluster_ids]
        pred_complex = np.clip(
            pred_simple + 0.03 * cluster_direction * (true_prob - pred_simple),
            0.02,
            0.98,
        )

        self.assertLess(
            binary_log_loss(y_val, pred_complex),
            binary_log_loss(y_val, pred_simple),
            "Test setup requires complex model to have slightly lower point log-loss",
        )

        val_predictions = {
            "baseline": pred_baseline,
            "simple_hgb": pred_simple,
            "complex_hgb_matchup": pred_complex,
        }
        metrics_by_model = {
            name: {"validation": {"log_loss": binary_log_loss(y_val, preds)}}
            for name, preds in val_predictions.items()
        }
        complexity_rank = {
            "baseline": 0,
            "simple_hgb": 1,
            "complex_hgb_matchup": 2,
        }

        champion, report = select_champion_with_parsimony(
            metrics_by_model=metrics_by_model,
            val_predictions=val_predictions,
            y_val=y_val,
            cluster_ids=cluster_ids,
            complexity_rank=complexity_rank,
            min_improvement=0.0,
            n_boot=400,
            seed=42,
        )

        self.assertEqual(champion, "simple_hgb")
        self.assertEqual(report["best_unconstrained_model"], "complex_hgb_matchup")
        self.assertTrue(report["parsimony_override"])
        self.assertIn("comparisons", report)
        self.assertTrue(any(c["challenger"] == "complex_hgb_matchup" and not c["promoted"] for c in report["comparisons"]))

    def test_parsimony_gate_promotes_complex_model_when_statistically_significant(self):
        rng = np.random.default_rng(77)
        n_clusters = 60
        rows_per_cluster = 30
        n = n_clusters * rows_per_cluster
        cluster_ids = np.repeat(np.arange(n_clusters), rows_per_cluster)

        x1 = rng.normal(0.0, 1.0, size=n)
        x2 = rng.normal(0.0, 1.0, size=n)
        true_prob = 1.0 / (1.0 + np.exp(-(x1 + 1.2 * x2)))
        y_val = rng.binomial(1, true_prob)

        pred_simple = np.clip(1.0 / (1.0 + np.exp(-x1)), 0.02, 0.98)
        pred_complex = np.clip(true_prob, 0.02, 0.98)

        val_predictions = {"simple": pred_simple, "complex": pred_complex}
        # Also verify flat metrics dict support
        metrics_by_model = {
            "simple": {"log_loss": binary_log_loss(y_val, pred_simple)},
            "complex": {"log_loss": binary_log_loss(y_val, pred_complex)},
        }
        complexity_rank = {"simple": 1, "complex": 2}

        champion, report = select_champion_with_parsimony(
            metrics_by_model,
            val_predictions,
            y_val,
            cluster_ids,
            complexity_rank,
            min_improvement=0.005,
            n_boot=400,
            seed=42,
        )
        self.assertEqual(champion, "complex")
        self.assertFalse(report["parsimony_override"])

    def test_select_validation_calibrator_chooses_best_on_chronological_tail(self):
        rng = np.random.default_rng(314)
        n_days = 60
        rows_per_day = 40
        n = n_days * rows_per_day
        dates = np.repeat(pd.date_range("2026-03-25", periods=n_days, freq="D"), rows_per_day)
        cluster_ids = np.repeat(np.arange(1, n_days + 1), rows_per_day)

        # Intentionally miscalibrated raw predictions (overconfident + shifted)
        latent = rng.normal(-0.5, 1.4, size=n)
        true_prob = 1.0 / (1.0 + np.exp(-latent))
        y_val = rng.binomial(1, true_prob)
        # Distort probabilities monotonically so calibration strongly helps both log-loss and ECE
        raw_val_pred = 1.0 / (1.0 + np.exp(-(2.4 * latent + 0.9)))

        # Deliberately pass unsorted rows to verify chronological sorting inside selector
        perm = rng.permutation(n)
        manifest, calibrator = select_validation_calibrator(
            y_val=y_val[perm],
            raw_val_pred=raw_val_pred[perm],
            game_dates=dates[perm],
            cluster_ids=cluster_ids[perm],
            n_boot=300,
            seed=42,
        )

        self.assertTrue(manifest["accepted"])
        self.assertIn(manifest["method"], {"platt", "beta", "isotonic"})
        self.assertEqual(set(manifest["candidates"].keys()), {"platt", "beta", "isotonic"})
        self.assertIsNotNone(calibrator)

        raw_tail = manifest["raw_check_metrics"]
        cal_tail = manifest["calibrated_check_metrics"]
        self.assertLess(cal_tail["log_loss"], raw_tail["log_loss"])
        self.assertLess(cal_tail["expected_calibration_error"], raw_tail["expected_calibration_error"])

        # Verify refit calibrator works via apply_calibrator and improves full validation metrics
        calibrated_full = apply_calibrator(manifest["method"], calibrator, raw_val_pred)
        self.assertEqual(calibrated_full.shape, raw_val_pred.shape)
        self.assertTrue(np.all((calibrated_full > 0.0) & (calibrated_full < 1.0)))
        self.assertLess(binary_log_loss(y_val, calibrated_full), binary_log_loss(y_val, raw_val_pred))
        self.assertLess(
            expected_calibration_error(y_val, calibrated_full),
            expected_calibration_error(y_val, raw_val_pred),
        )

        # Verify chronological tail boundary matches 70/30 split of sorted dates
        self.assertEqual(manifest["fit_rows"], int(n * 0.70))
        self.assertEqual(manifest["check_rows"], n - int(n * 0.70))
        expected_check_start = pd.Timestamp(np.sort(dates)[int(n * 0.70)]).date().isoformat()
        self.assertEqual(manifest["check_start"], expected_check_start)

        # Deterministic rejection check: when the early 70% has shifted base rate but the
        # chronological 30% tail is already exact, fitting calibrators on the first 70%
        # degrades the 30% tail and must be rejected cleanly with calibrator=None.
        n_tail_start = int(n * 0.70)
        y_shifted = np.empty(n, dtype=int)
        y_shifted[:n_tail_start] = rng.binomial(1, np.clip(true_prob[:n_tail_start] * 0.35, 0.02, 0.98))
        y_shifted[n_tail_start:] = rng.binomial(1, true_prob[n_tail_start:])
        manifest_reject, cal_reject = select_validation_calibrator(
            y_val=y_shifted,
            raw_val_pred=true_prob,
            game_dates=dates,
            cluster_ids=cluster_ids,
            n_boot=200,
            seed=42,
        )
        self.assertFalse(manifest_reject["accepted"])
        self.assertIsNone(cal_reject)
        self.assertEqual(manifest_reject["method"], "none")
        self.assertIsNone(manifest_reject["selected_method"])

    def test_calibrator_suite_individual_methods_and_dispatch(self):
        rng = np.random.default_rng(11)
        latent = rng.normal(0.0, 1.3, size=600)
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-latent)))
        raw = 1.0 / (1.0 + np.exp(-(2.0 * latent - 0.6)))

        platt = fit_platt_calibrator(y, raw)
        beta = fit_beta_calibrator(y, raw)
        iso = fit_isotonic_calibrator(y, raw)

        p_platt = apply_platt_calibrator(platt, raw)
        p_beta = apply_beta_calibrator(beta, raw)
        p_iso = apply_isotonic_calibrator(iso, raw)

        np.testing.assert_allclose(p_platt, apply_calibrator("platt", platt, raw))
        np.testing.assert_allclose(
            p_platt, apply_calibrator("platt_logistic_on_probability_logit", platt, raw)
        )
        np.testing.assert_allclose(p_beta, apply_calibrator("beta", beta, raw))
        np.testing.assert_allclose(p_iso, apply_calibrator("isotonic", iso, raw))

        for probs in (p_platt, p_beta, p_iso):
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertTrue(np.all((probs >= 1e-6) & (probs <= 1.0 - 1e-6)))
            self.assertLess(binary_log_loss(y, probs), binary_log_loss(y, raw))

        with self.assertRaises(ValueError):
            apply_calibrator("unknown_method", platt, raw)

    def test_empirical_bayes_rolling_transformer_uses_train_prior_only(self):
        train_df = pd.DataFrame(
            {
                "pitcher_whiff_rate_prior_200": [0.40, 0.20, np.nan, 0.30, 0.10],
                "pitcher_swings_prior_200": [100.0, 100.0, 0.0, 50.0, 50.0],
                "batter_whiff_rate_prior_50": [0.25, 0.35, 0.15, np.nan, 0.50],
                "batter_swings_prior_50": [50.0, 50.0, 20.0, 0.0, 40.0],
            }
        )
        # Exact training mean = 0.20 (1 positive out of 5)
        y_train = pd.Series([1, 0, 0, 0, 0])

        # Validation has a radically different observed rate and label distribution
        # to prove transform() NEVER reads validation labels or refits priors.
        val_df = pd.DataFrame(
            {
                "pitcher_whiff_rate_prior_200": [np.nan, 0.80, 0.60, np.nan, 0.70],
                "pitcher_swings_prior_200": [0.0, 10_000.0, 50.0, 120.0, np.nan],
                "batter_whiff_rate_prior_50": [0.90, 0.50, 0.40, 0.30, np.nan],
                "batter_swings_prior_50": [0.0, 5_000.0, 25.0, 25.0, 0.0],
            },
            index=[10, 20, 30, 40, 50],
        )

        pair_specs = [
            ("pitcher_whiff_rate_prior_200", "pitcher_swings_prior_200", 50.0),
            ("batter_whiff_rate_prior_50", "batter_swings_prior_50", 25.0),
        ]
        transformer = EmpiricalBayesRollingTransformer(pair_specs=pair_specs)
        transformer.fit(train_df, y_train)
        transformed = transformer.transform(val_df)

        self.assertIsInstance(transformed, pd.DataFrame)
        self.assertEqual(
            list(transformed.columns),
            ["pitcher_whiff_rate_prior_200_eb", "batter_whiff_rate_prior_50_eb"],
        )
        self.assertEqual(list(transformed.index), [10, 20, 30, 40, 50])
        self.assertTrue(np.all(np.isfinite(transformed.to_numpy(dtype=float))))

        train_mean = 0.20
        # Row 0 (index 10): count=0 & rate=NaN -> exact training mean
        self.assertAlmostEqual(transformed.loc[10, "pitcher_whiff_rate_prior_200_eb"], train_mean, places=10)
        # Row 0 batter: count=0 even with non-null rate 0.90 -> exact training mean
        self.assertAlmostEqual(transformed.loc[10, "batter_whiff_rate_prior_50_eb"], train_mean, places=10)
        # Row 1 (index 20): high count=10,000 converges to observed rate 0.80
        expected_high = (10_000.0 * 0.80 + 50.0 * train_mean) / (10_000.0 + 50.0)
        self.assertAlmostEqual(transformed.loc[20, "pitcher_whiff_rate_prior_200_eb"], expected_high, places=10)
        self.assertAlmostEqual(transformed.loc[20, "pitcher_whiff_rate_prior_200_eb"], 0.80, places=2)
        # Row 2 (index 30): count == prior_weight -> exact midpoint (0.60 + 0.20) / 2 = 0.40
        self.assertAlmostEqual(transformed.loc[30, "pitcher_whiff_rate_prior_200_eb"], 0.40, places=10)
        # Row 3 (index 40): missing rate despite positive count -> shrinks cleanly to train_mean
        self.assertAlmostEqual(transformed.loc[40, "pitcher_whiff_rate_prior_200_eb"], train_mean, places=10)
        # Row 4 (index 50): missing count -> shrinks cleanly to train_mean
        self.assertAlmostEqual(transformed.loc[50, "pitcher_whiff_rate_prior_200_eb"], train_mean, places=10)

    def test_empirical_bayes_rolling_transformer_pipeline_column_transformer_and_joblib(self):
        rng = np.random.default_rng(55)
        n = 200
        frame = pd.DataFrame(
            {
                "release_speed": rng.normal(94.0, 3.0, size=n),
                "pitcher_whiff_rate_prior_200": np.where(
                    rng.random(n) < 0.15, np.nan, rng.uniform(0.1, 0.5, size=n)
                ),
                "pitcher_swings_prior_200": rng.integers(0, 200, size=n).astype(float),
            }
        )
        y = rng.binomial(1, 0.28, size=n)

        eb_specs = [("pitcher_whiff_rate_prior_200", "pitcher_swings_prior_200", 50.0)]
        eb_cols = ["pitcher_whiff_rate_prior_200", "pitcher_swings_prior_200"]
        preprocessor = ColumnTransformer(
            [
                ("num", "passthrough", ["release_speed"]),
                ("eb", EmpiricalBayesRollingTransformer(pair_specs=eb_specs), eb_cols),
            ],
            sparse_threshold=0,
        )
        pipeline = Pipeline(
            [
                ("preprocess", preprocessor),
                ("model", HistGradientBoostingClassifier(max_iter=20, random_state=42)),
            ]
        )
        pipeline.fit(frame.iloc[:150], y[:150])
        preds_before = pipeline.predict_proba(frame.iloc[150:])[:, 1]

        self.assertEqual(
            list(preprocessor.named_transformers_["eb"].get_feature_names_out()),
            ["pitcher_whiff_rate_prior_200_eb"],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact = Path(tmpdir) / "eb_pipeline.joblib"
            joblib.dump(pipeline, artifact)
            reloaded = joblib.load(artifact)
            preds_after = reloaded.predict_proba(frame.iloc[150:])[:, 1]

        np.testing.assert_allclose(preds_before, preds_after)

        # Also verify non-[0,1] regression targets (e.g. delta_run_exp) fall back to X-based prior
        reg_y = rng.normal(-0.02, 0.25, size=n)
        eb_reg = EmpiricalBayesRollingTransformer(pair_specs=eb_specs).fit(frame.iloc[:150], reg_y[:150])
        prior = eb_reg.priors_["pitcher_whiff_rate_prior_200"]
        self.assertGreater(prior, 0.05)
        self.assertLess(prior, 0.55)

    def test_float64_numeric_transformer_coerces_nullable_dtypes_without_imputation(self):
        frame = pd.DataFrame(
            {
                "prev_num": pd.Series([1, pd.NA, 3], dtype=pd.Int32Dtype()),
                "swings": pd.Series([10, 20, pd.NA], dtype=pd.Int64Dtype()),
                "rate": pd.Series([0.25, pd.NA, 0.5], dtype=pd.Float64Dtype()),
            }
        )
        transformer = Float64NumericTransformer()
        transformed = transformer.fit_transform(frame)
        self.assertEqual(transformed.dtype, np.float64)
        self.assertEqual(transformed.shape, (3, 3))
        np.testing.assert_allclose(
            transformed,
            np.array([[1.0, 10.0, 0.25], [np.nan, 20.0, np.nan], [3.0, np.nan, 0.5]]),
            equal_nan=True,
        )
        self.assertEqual(
            list(transformer.get_feature_names_out()),
            ["prev_num", "swings", "rate"],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact = Path(tmpdir) / "float64_transformer.joblib"
            joblib.dump(transformer, artifact)
            reloaded = joblib.load(artifact)
            np.testing.assert_allclose(reloaded.transform(frame), transformed, equal_nan=True)

    def test_smoothed_group_baseline_handles_nullable_int32_pd_na(self):
        train_df = pd.DataFrame(
            {
                "pitch_type": pd.Series(["FF", "FF", "SL", None, "SL"], dtype="object"),
                "balls": pd.Series([0, 1, pd.NA, 2, pd.NA], dtype=pd.Int32Dtype()),
                "strikes": pd.Series([0, 2, 1, pd.NA, 1], dtype=pd.Int64Dtype()),
                "batter_stand": pd.Series(["R", "L", "R", "L", "R"], dtype="object"),
            }
        )
        y_train = np.array([0, 1, 1, 0, 1], dtype=float)
        estimator = _SmoothedGroupBaselineEstimator(target_column="target_whiff", smoothing=10.0)
        estimator.fit(train_df, y_train)

        test_df = pd.DataFrame(
            {
                "pitch_type": pd.Series(["SL", "CH", None], dtype="object"),
                "balls": pd.Series([pd.NA, 3, 2], dtype=pd.Int32Dtype()),
                "strikes": pd.Series([1, pd.NA, pd.NA], dtype=pd.Int64Dtype()),
                "batter_stand": pd.Series(["R", "R", "L"], dtype="object"),
            }
        )
        proba = estimator.predict_proba(test_df)
        self.assertEqual(proba.shape, (3, 2))
        self.assertTrue(np.all(np.isfinite(proba)))
        np.testing.assert_allclose(proba.sum(axis=1), np.ones(3))
        global_rate = float(y_train.mean())
        # Row 0 matches ("SL", "__MISSING__", "1", "R") seen twice with sum=2
        expected_row0 = (2.0 + 10.0 * global_rate) / (2.0 + 10.0)
        self.assertAlmostEqual(proba[0, 1], expected_row0, places=6)
        # Row 1 is unseen -> falls back to global_rate
        self.assertAlmostEqual(proba[1, 1], global_rate, places=6)
        # Row 2 matches ("__MISSING__", "2", "__MISSING__", "L") seen once with sum=0
        expected_row2 = (0.0 + 10.0 * global_rate) / (1.0 + 10.0)
        self.assertAlmostEqual(proba[2, 1], expected_row2, places=6)


if __name__ == "__main__":
    unittest.main()
