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
                {
                    "metric": "R",
                    "player_weeks": 900,
                    "smoothed_mae": 1.12,
                    "season_mae": 1.15,
                    "eb_league_mae": 1.125,
                    "eb_conditional_mae": 1.12,
                    "selected_method": "eb_conditional",
                    "mae_delta_selected_minus_season": -0.03,
                    "prior_n": 700.0,
                    "conditional_prior_n": 700.0,
                    "conditional_alpha": 50.0,
                    "recent_weight": 1.0,
                    "adopted_eb": True,
                },
                {
                    "metric": "HR",
                    "player_weeks": 900,
                    "smoothed_mae": 0.58,
                    "season_mae": 0.59,
                    "eb_league_mae": 0.58,
                    "eb_conditional_mae": 0.585,
                    "selected_method": "eb_league",
                    "mae_delta_selected_minus_season": -0.01,
                    "prior_n": 1000.0,
                    "conditional_prior_n": 1000.0,
                    "conditional_alpha": 50.0,
                    "recent_weight": 0.5,
                    "adopted_eb": True,
                },
                {
                    "metric": "SB",
                    "player_weeks": 900,
                    "smoothed_mae": 0.38,
                    "season_mae": 0.38,
                    "eb_league_mae": 0.39,
                    "eb_conditional_mae": 0.392,
                    "selected_method": "naive_season",
                    "mae_delta_selected_minus_season": 0.0,
                    "prior_n": 60.0,
                    "conditional_prior_n": 73.0,
                    "conditional_alpha": 50.0,
                    "recent_weight": 0.0,
                    "adopted_eb": False,
                },
            ]
        ),
        encoding="utf-8",
    )
    (outputs_dir / "hitters" / "evaluation_manifest.json").write_text(
        json.dumps({"data_through": "2026-09-22", "method": "conditional-rate-eb-v3"}),
        encoding="utf-8",
    )

    (outputs_dir / "models" / "hitter_process_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-25T09:35:00+00:00",
                "source": f"{PROJECT_ROOT}/database/mlb_pitch_analytics.duckdb",
                "source_table": "gold.training_hitter_process",
                "seasons": [2025, 2026],
                "evaluation_boundaries": {
                    "train_end": "2025-09-28",
                    "validation_start": "2026-03-25",
                    "test_start": "2026-06-13",
                    "test_end": "2026-09-03",
                },
                "split": {
                    "train_start": "2025-03-18",
                    "train_end": "2025-09-28",
                    "train_rows": 700000,
                    "validation_start": "2026-03-25",
                    "validation_end": "2026-06-12",
                    "validation_rows": 300000,
                    "test_start": "2026-06-13",
                    "test_end": "2026-09-03",
                    "test_rows": 310000,
                },
                "leaderboard_window": "2026 Season (through 2026-09-22)",
                "leaderboard_summary": {
                    "path": f"{PROJECT_ROOT}/outputs/predictions/hitter_process_leaderboard.csv",
                    "total_batters": 30,
                    "qualified_batters": 27,
                    "min_pitches": 50,
                    "qualified_min_pitches": 200,
                },
                "feature_contract": {"pitch_context_features": ["balls", "strikes"]},
                "decision": {
                    "swing_prob": {
                        "selected_model_family": "lightgbm",
                        "features": ["balls", "strikes"],
                        "validation": {"rows": 1000, "log_loss": 0.46, "roc_auc": 0.86, "brier_score": 0.15, "expected_calibration_error": 0.02},
                        "test": {"rows": 1000, "log_loss": 0.46, "roc_auc": 0.86, "brier_score": 0.15, "expected_calibration_error": 0.02},
                        "candidates": {"lightgbm": {"test": {"log_loss": 0.46}}},
                    },
                    "v_swing": {
                        "selected_model_family": "lightgbm",
                        "features": ["balls", "strikes"],
                        "validation": {"rows": 500, "rmse": 0.30, "mae": 0.16, "r2": 0.02},
                        "test": {"rows": 500, "rmse": 0.30, "mae": 0.16, "r2": 0.02},
                        "candidates": {"lightgbm": {"test": {"rmse": 0.30}}},
                    },
                    "v_take": {
                        "selected_model_family": "hist_gradient_boosting",
                        "features": ["balls", "strikes"],
                        "validation": {"rows": 500, "rmse": 0.04, "mae": 0.02, "r2": 0.74},
                        "test": {"rows": 500, "rmse": 0.04, "mae": 0.02, "r2": 0.74},
                        "candidates": {"hist_gradient_boosting": {"test": {"rmse": 0.04}}},
                    },
                    "attack_threshold": 0.048,
                    "take_threshold": -0.095,
                    "calibration": {"k_decision": 250.0, "qualified_batters": 491},
                },
                "contact_ablation": {
                    "champion_step": "contact_with_bat_tracking",
                    "parsimony_selection": {"champion": "contact_with_bat_tracking", "parsimony_override": False},
                    "steps": {
                        "contact_pitch_only": {
                            "selected_model_family": "lightgbm",
                            "features": ["balls"],
                            "validation": {"rows": 500, "log_loss": 0.43, "roc_auc": 0.78},
                            "test": {"rows": 500, "log_loss": 0.43, "roc_auc": 0.79},
                            "candidates": {"lightgbm": {"test": {"log_loss": 0.43}}},
                        },
                        "contact_with_bat_tracking": {
                            "selected_model_family": "lightgbm",
                            "features": ["balls", "bat_speed"],
                            "validation": {"rows": 500, "log_loss": 0.34, "roc_auc": 0.88},
                            "test": {"rows": 500, "log_loss": 0.33, "roc_auc": 0.88},
                            "candidates": {"lightgbm": {"test": {"log_loss": 0.33}}},
                        },
                    },
                    "test_bootstraps": {
                        "bat_tracking_vs_history_log_loss": {"diff": -0.09, "ci_low": -0.092, "ci_high": -0.088, "p_value": 0.0, "is_significant": True}
                    },
                    "calibration": {"k_contact": 150.0},
                },
                "power_ablation": {
                    "champion_step": "power_plus_bat_tracking",
                    "scoring_step": "power_plus_bat_tracking_and_pull_air",
                    "parsimony_selection": {"champion": "power_plus_bat_tracking", "parsimony_override": True},
                    "steps": {
                        "power_plus_bat_tracking": {
                            "selected_model_family": "lightgbm",
                            "features": ["balls", "bat_speed"],
                            "validation": {"rows": 500, "rmse": 0.373, "r2": 0.075},
                            "test": {"rows": 500, "rmse": 0.360, "r2": 0.074},
                            "candidates": {"lightgbm": {"test": {"rmse": 0.360}}},
                        },
                        "power_plus_bat_tracking_and_pull_air": {
                            "selected_model_family": "lightgbm",
                            "features": ["balls", "bat_speed", "batter_pull_air_rate_prior_100"],
                            "validation": {"rows": 500, "rmse": 0.372, "r2": 0.076},
                            "test": {"rows": 500, "rmse": 0.359, "r2": 0.076},
                            "candidates": {"lightgbm": {"test": {"rmse": 0.359}}},
                        },
                    },
                    "test_bootstraps": {
                        "pull_air_vs_bat_tracking_rmse": {"diff": -0.0003, "ci_low": -0.0006, "ci_high": -0.0001, "p_value": 0.0067, "is_significant": True}
                    },
                    "calibration": {"k_power": 80.0},
                },
                "hr_ablation": {
                    "champion_step": "hr_plus_bat_tracking",
                    "parsimony_selection": {"champion": "hr_plus_bat_tracking", "parsimony_override": True},
                    "steps": {
                        "hr_plus_bat_tracking": {
                            "selected_model_family": "lightgbm",
                            "features": ["balls", "bat_speed"],
                            "validation": {"rows": 500, "log_loss": 0.146, "roc_auc": 0.832},
                            "test": {"rows": 500, "log_loss": 0.151, "roc_auc": 0.835},
                            "candidates": {"lightgbm": {"test": {"log_loss": 0.151}}},
                        },
                    },
                    "test_bootstraps": {
                        "pull_air_vs_bat_tracking_log_loss": {"diff": -0.00007, "ci_low": -0.00042, "ci_high": 0.00028, "p_value": 0.6933, "is_significant": False}
                    },
                },
                "process_plus_weights": {
                    "decision_plus": 0.17,
                    "contact_plus": 0.33,
                    "power_plus": 0.50,
                    "alpha": 10.0,
                    "h1_h2_batters": 276,
                },
                "cross_season_validation": {
                    "qualification_min_pa": 100,
                    "n_batters": 262,
                    "woba_2026_test": {"predictors": {"process_plus_2025": {"spearman_rho": 0.183}}},
                    "hr_per_pa_2026_test": {"predictors": {"power_plus_2025": {"spearman_rho": 0.432}}},
                },
            }
        ),
        encoding="utf-8",
    )

    pd.DataFrame(
        [
            {
                "batter_id": 700000 + idx,
                "batter_name": f"Batter {idx + 1}",
                "team": "NYY",
                "bats": "L" if idx % 2 == 0 else "R",
                "pitches": 1200 + idx if idx < 27 else 80,
                "swings": 500 + idx,
                "bbe": 200 + idx,
                "pa": 350 + idx,
                "decision_plus": 105.0 - idx * 0.2,
                "contact_plus": 104.0 - idx * 0.1,
                "power_plus": 120.0 - idx * 0.5,
                "process_plus": 140.0 - idx * 1.1 if idx < 27 else 160.0,
                "decision_rv_per_100": 0.12,
                "contact_above_expected": 0.01,
                "expected_xwobacon": 0.42,
                "selective_aggression": 0.72,
                "bad_chase_rate": 0.21,
                "avg_bat_speed": 74.5,
                "avg_swing_length": 7.3,
                "avg_attack_angle": 10.2,
                "pull_air_rate": 0.18,
                "squared_up_rate": 0.62,
                "chase_rate": 0.23,
                "whiff_rate": 0.22,
                "qualified_leaderboard": idx < 27,
            }
            for idx in range(30)
        ]
    ).to_csv(outputs_dir / "predictions" / "hitter_process_leaderboard.csv", index=False)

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
    def test_synthetic_export_creates_all_seven_manifests_and_strips_verbose_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs_dir = root / "outputs"
            out_dir = root / "evidence"
            _write_synthetic_outputs(outputs_dir)

            sizes = exporter.export_ds_evidence(outputs_dir, out_dir)
            self.assertEqual(len(exporter.EXPECTED_MANIFESTS), 7)
            self.assertIn("hitter_process_summary.json", exporter.EXPECTED_MANIFESTS)
            self.assertEqual(set(sizes.keys()), set(exporter.EXPECTED_MANIFESTS))
            self.assertLess(sum(sizes.values()), exporter.MAX_EVIDENCE_BYTES)
            self.assertLessEqual(sizes["hitter_process_summary.json"], 80_000)

            eval_summary = json.loads((out_dir / "model_evaluation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(eval_summary["stuff_location_leaderboard_top15"]), 15)

            policy = json.loads((out_dir / "policy_backtest.json").read_text(encoding="utf-8"))
            self.assertNotIn(
                "selected_start_keys",
                policy["streaming_policy_backtest"]["by_k"]["5"]["policies"]["model_k_forecast"],
            )

            hitter_proc_text = (out_dir / "hitter_process_summary.json").read_text(encoding="utf-8")
            self.assertNotIn(str(PROJECT_ROOT), hitter_proc_text)
            hitter_proc = json.loads(hitter_proc_text)
            self.assertEqual(hitter_proc["schema_version"], exporter.SCHEMA_VERSION)
            self.assertEqual(len(hitter_proc["leaderboard_top25"]), 25)
            self.assertTrue(all(row["qualified_leaderboard"] for row in hitter_proc["leaderboard_top25"]))
            self.assertEqual(hitter_proc["leaderboard_top25"][0]["batter_name"], "Batter 1")
            self.assertEqual(hitter_proc["power_ablation"]["champion_step"], "power_plus_bat_tracking")
            self.assertEqual(
                hitter_proc["power_ablation"]["scoring_step"],
                "power_plus_bat_tracking_and_pull_air",
            )
            self.assertNotIn("candidates", hitter_proc["decision"]["swing_prob"])
            self.assertNotIn(
                "candidates",
                hitter_proc["contact_ablation"]["steps"]["contact_with_bat_tracking"],
            )

    def test_build_hitter_eb_validation_summary_preserves_legacy_and_adds_three_way_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs_dir = Path(tmp) / "outputs"
            _write_synthetic_outputs(outputs_dir)

            summary = exporter.build_hitter_eb_validation_summary(outputs_dir)
            self.assertEqual(summary["method"], "conditional-rate-eb-v3")
            self.assertEqual(summary["summary"]["total_categories"], 3)
            self.assertEqual(summary["summary"]["adopted_eb_count"], 2)
            self.assertEqual(summary["summary"]["adopted_conditional_count"], 1)
            self.assertEqual(summary["summary"]["adopted_league_eb_count"], 1)
            self.assertEqual(summary["summary"]["improved_or_tied_count"], 3)

            by_metric = {row["metric"]: row for row in summary["categories"]}
            self.assertEqual(by_metric["R"]["selected_method"], "eb_conditional")
            self.assertAlmostEqual(by_metric["R"]["eb_league_mae"], 1.125)
            self.assertAlmostEqual(by_metric["R"]["eb_conditional_mae"], 1.12)
            self.assertAlmostEqual(by_metric["R"]["mae_delta_selected_minus_season"], -0.03)
            self.assertAlmostEqual(by_metric["R"]["conditional_prior_n"], 700.0)
            self.assertAlmostEqual(by_metric["R"]["conditional_alpha"], 50.0)
            # Legacy fields preserved
            self.assertAlmostEqual(by_metric["R"]["smoothed_mae"], 1.12)
            self.assertAlmostEqual(by_metric["R"]["season_mae"], 1.15)
            self.assertTrue(by_metric["R"]["adopted_eb"])
            self.assertEqual(by_metric["SB"]["selected_method"], "naive_season")
            self.assertFalse(by_metric["SB"]["adopted_eb"])

    def test_build_hitter_process_summary_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs_dir = Path(tmp) / "outputs"
            _write_synthetic_outputs(outputs_dir)
            payload = exporter.build_hitter_process_summary(outputs_dir)
            self.assertEqual(payload["schema_version"], exporter.SCHEMA_VERSION)
            self.assertEqual(payload["leaderboard_window"], "2026 Season (through 2026-09-22)")
            self.assertEqual(len(payload["leaderboard_top25"]), 25)
            self.assertIn("cross_season_validation", payload)
            self.assertIn("process_plus_weights", payload)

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
        self.assertEqual(len(exporter.EXPECTED_MANIFESTS), 7)
        self.assertTrue(set(exporter.EXPECTED_MANIFESTS).issubset(files))
        total_bytes = sum(p.stat().st_size for p in EVIDENCE_DIR.rglob("*") if p.is_file())
        self.assertLess(total_bytes, exporter.MAX_EVIDENCE_BYTES)
        self.assertLessEqual((EVIDENCE_DIR / "hitter_process_summary.json").stat().st_size, 80_000)
        for name in exporter.EXPECTED_MANIFESTS:
            raw_text = (EVIDENCE_DIR / name).read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_text)
            self.assertNotIn("Infinity", raw_text)
            self.assertNotIn("/home/antigravity", raw_text)
            payload = json.loads(raw_text)
            self.assertEqual(payload.get("schema_version"), exporter.SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main()
