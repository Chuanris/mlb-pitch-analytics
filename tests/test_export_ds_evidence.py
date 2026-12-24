from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import src.export_ds_evidence as exporter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = PROJECT_ROOT / "evidence" / "ds-evaluation"


def _write_synthetic_outputs(outputs_dir: Path) -> None:
    for sub in ("models", "predictions", "forecast", "hitters"):
        (outputs_dir / sub).mkdir(parents=True, exist_ok=True)

    for target, champ, base in (
        ("whiff", "lightgbm_physics_eb_rolling_platt_calibrated", "lightgbm_physics_eb_rolling"),
        ("hard_hit", "lightgbm_physics_eb_rolling_beta_calibrated", "lightgbm_physics_eb_rolling"),
    ):
        rate_key = "whiff_rate" if target == "whiff" else "hard_hit_rate"
        pred_key = "predicted_whiff_rate" if target == "whiff" else "predicted_hard_hit_rate"
        metrics = {
            "smoothed_group_baseline": {
                "validation": {"rows": 100, rate_key: 0.25, pred_key: 0.25, "log_loss": 0.52, "brier_score": 0.18, "roc_auc": 0.60, "average_precision": 0.30, "expected_calibration_error": 0.02},
                "test": {"rows": 100, rate_key: 0.25, pred_key: 0.25, "log_loss": 0.52, "brier_score": 0.18, "roc_auc": 0.60, "average_precision": 0.30, "expected_calibration_error": 0.02},
            },
            base: {
                "validation": {"rows": 100, rate_key: 0.25, pred_key: 0.25, "log_loss": 0.43, "brier_score": 0.14, "roc_auc": 0.80, "average_precision": 0.60, "expected_calibration_error": 0.014},
                "test": {"rows": 100, rate_key: 0.25, pred_key: 0.25, "log_loss": 0.42, "brier_score": 0.14, "roc_auc": 0.80, "average_precision": 0.60, "expected_calibration_error": 0.014},
            },
            champ: {
                "validation": {"rows": 100, rate_key: 0.25, pred_key: 0.25, "log_loss": 0.425, "brier_score": 0.138, "roc_auc": 0.80, "average_precision": 0.60, "expected_calibration_error": 0.008},
                "test": {"rows": 100, rate_key: 0.25, pred_key: 0.25, "log_loss": 0.415, "brier_score": 0.138, "roc_auc": 0.80, "average_precision": 0.60, "expected_calibration_error": 0.008},
            },
        }
        (outputs_dir / "models" / f"{target}_model_metrics.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": "2026-12-24T00:00:00+00:00",
                    "champion": champ,
                    "champion_base_model": base,
                    "split": {"train_end": "2025-09-28", "validation_start": "2026-03-25", "validation_end": "2026-06-12", "test_start": "2026-06-13", "test_end": "2026-09-03"},
                    "probability_calibration": {"accepted": True, "method": "platt"},
                    "physics_ablation": {"test_log_loss_delta_physics_vs_reference": -0.004},
                    "lightgbm_vs_hgb": {"test_log_loss_delta": -0.001},
                    "test_bootstrap_vs_baseline": {"diff": -0.105, "ci_low": -0.11, "ci_high": -0.10, "p_value": 0.0, "is_significant": True},
                    "metrics": metrics,
                }
            ),
            encoding="utf-8",
        )

    (outputs_dir / "models" / "run_value_model_metrics.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-24T00:00:00+00:00",
                "selected_models": {"stuff": "lightgbm", "location": "lightgbm", "pitching_plus": "lightgbm"},
                "metrics": {"constant_mean_baseline": {"test": {"rmse": 0.25}}, "pitching_plus": {"test": {"rmse": 0.24}}},
                "test_bootstraps": {"pitching_plus_vs_baseline": {"diff": -0.01, "p_value": 0.0}},
            }
        ),
        encoding="utf-8",
    )

    pd.DataFrame(
        [
            {
                "rank": idx + 1,
                "pitcher_id": 600000 + idx,
                "pitcher_name": f"Pitcher {idx + 1}",
                "team": "LAD",
                "pitcher_throws": "R",
                "pitches": 500 + idx,
                "stuff_plus": 110.0 - idx * 0.5,
                "location_plus": 103.0,
                "pitching_plus": 105.0 - idx * 0.2,
                "expected_run_value_per_100": -0.8,
                "observed_run_value_per_100": -0.9,
                "first_game_date": "2026-06-13",
                "last_game_date": "2026-09-03",
            }
            for idx in range(20)
        ]
    ).to_csv(outputs_dir / "predictions" / "stuff_location_leaderboard.csv", index=False)

    (outputs_dir / "models" / "model_diagnostics.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-24T00:00:00+00:00",
                "sample_size": 1000,
                "seed": 42,
                "shap_feature_groups": {
                    "whiff": {"groups": {"location": {"share": 0.41}}, "top_15_features": []},
                    "hard_hit": {"groups": {"location": {"share": 0.51}}, "top_15_features": []},
                },
                "slice_metrics": {"whiff": {"pitch_family": {}}, "hard_hit": {"pitch_family": {}}},
                "feature_drift": {"summary": {"max_psi": 0.025, "high_psi_features": []}},
                "monthly_calibration_drift": {"whiff": [], "hard_hit": []},
            }
        ),
        encoding="utf-8",
    )

    (outputs_dir / "forecast" / "model_manifest.json").write_text(
        json.dumps(
            {
                "champion": "gbdt_poisson_k",
                "interval_method": "adaptive_conformal_negbin",
                "interval_nominal": 0.8,
                "monthly_test_metrics": [],
                "bootstrap_vs_recent_starts": {"diff": -0.05, "p_value": 0.01},
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"model": "recent_starts", "is_selected": False, "rows": 200, "mae": 1.86, "rmse": 2.31, "crps": 1.29, "interval_coverage": 0.80, "mean_interval_width": 5.0, "bayes_interval_width_80": 5.7, "mae_diff_vs_recent_starts": 0.0, "mae_diff_significant": False},
            {"model": "gbdt_poisson_k", "is_selected": True, "rows": 200, "mae": 1.80, "rmse": 2.25, "crps": 1.25, "interval_coverage": 0.80, "mean_interval_width": 4.9, "bayes_interval_width_80": 5.6, "mae_diff_vs_recent_starts": -0.06, "mae_diff_significant": True},
        ]
    ).to_csv(outputs_dir / "forecast" / "evaluation.csv", index=False)

    (outputs_dir / "hitters" / "evaluation.json").write_text(
        json.dumps(
            [
                {"metric": "R", "player_weeks": 900, "smoothed_mae": 1.12, "season_mae": 1.15, "prior_n": 700.0, "recent_weight": 1.0, "adopted_eb": True},
                {"metric": "SB", "player_weeks": 900, "smoothed_mae": 0.38, "season_mae": 0.38, "prior_n": 60.0, "recent_weight": 0.0, "adopted_eb": False},
            ]
        ),
        encoding="utf-8",
    )
    (outputs_dir / "hitters" / "evaluation_manifest.json").write_text(
        json.dumps({"data_through": "2026-09-22", "method": "conditional-rate-eb-v2"}),
        encoding="utf-8",
    )

    (outputs_dir / "models" / "policy_backtest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-24T00:00:00+00:00",
                "streaming_policy_backtest": {
                    "test_weeks": 13,
                    "k_values": [3, 5, 10],
                    "by_k": {
                        "5": {
                            "k": 5,
                            "policies": {
                                "model_k_forecast": {
                                    "selected_starts": 65,
                                    "realized_means": {"strikeouts": 7.1},
                                    "bootstrap": {},
                                    "selected_start_keys": ["700001:100"] * 500,
                                }
                            },
                        }
                    },
                },
                "draft_board_cross_season_backtest": {
                    "variants": {"original_draft_board": {"targets": {}}},
                    "comparisons_vs_original": {},
                    "lean_cohorts": {},
                },
            }
        ),
        encoding="utf-8",
    )

    (outputs_dir / "models" / "causal_study.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-24T00:00:00+00:00",
                "study_design": {"pre_season": 2025, "post_season": 2026},
                "sample_counts": {"matched_pairs": 79},
                "matching": {"method": "mahalanobis"},
                "covariate_balance": {"max_abs_smd_after": 0.056},
                "estimators": {"whiff_rate": {"did": {"att": 0.0028}}, "run_value_per_100": {"did": {"att": -0.671}}},
                "refutations": {"summary": {"all_refutations_passed": False}},
                "interpretation": {"whiff_rate_verdict": "indistinguishable_from_null"},
            }
        ),
        encoding="utf-8",
    )


class ExportDsEvidenceTests(unittest.TestCase):
    def test_synthetic_export_creates_all_six_manifests_and_strips_verbose_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs_dir = root / "outputs"
            out_dir = root / "evidence"
            _write_synthetic_outputs(outputs_dir)

            sizes = exporter.export_ds_evidence(outputs_dir, out_dir)
            self.assertEqual(set(sizes.keys()), set(exporter.EXPECTED_MANIFESTS))
            self.assertLess(sum(sizes.values()), exporter.MAX_EVIDENCE_BYTES)

            eval_summary = json.loads((out_dir / "model_evaluation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(eval_summary["stuff_location_leaderboard_top15"]), 15)

            policy = json.loads((out_dir / "policy_backtest.json").read_text(encoding="utf-8"))
            self.assertNotIn(
                "selected_start_keys",
                policy["streaming_policy_backtest"]["by_k"]["5"]["policies"]["model_k_forecast"],
            )

    def test_rejects_nan_and_infinity(self):
        with self.assertRaises(ValueError):
            exporter._sanitize_strict({"metric": math.nan})
        with self.assertRaises(ValueError):
            exporter._sanitize_strict({"metric": math.inf})

    def test_enforces_max_total_bytes_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs_dir = root / "outputs"
            out_dir = root / "evidence"
            _write_synthetic_outputs(outputs_dir)
            with self.assertRaises(ValueError):
                exporter.export_ds_evidence(outputs_dir, out_dir, max_total_bytes=100)

    def test_committed_evidence_directory_is_valid_and_under_budget(self):
        self.assertTrue(EVIDENCE_DIR.is_dir(), f"Missing {EVIDENCE_DIR}")
        files = {p.name for p in EVIDENCE_DIR.glob("*.json")}
        self.assertTrue(set(exporter.EXPECTED_MANIFESTS).issubset(files))
        total_bytes = sum(p.stat().st_size for p in EVIDENCE_DIR.rglob("*") if p.is_file())
        self.assertLess(total_bytes, exporter.MAX_EVIDENCE_BYTES)
        for name in exporter.EXPECTED_MANIFESTS:
            raw_text = (EVIDENCE_DIR / name).read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_text)
            self.assertNotIn("Infinity", raw_text)
            self.assertNotIn("/home/antigravity", raw_text)
            payload = json.loads(raw_text)
            self.assertEqual(payload.get("schema_version"), exporter.SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main()
