from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from notebooks import build_hard_hit_model_notebook as hh_nb
from notebooks import build_hitter_process_notebook as hitter_nb
from notebooks import build_whiff_model_notebook as whiff_nb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_HARDCODED_TOKENS = (
    "June 11",
    "June 12",
    "August 31",
    "September 1",
    "0.59443",
    "0.65775",
    "0.59625",
    "0.59647",
    "0.42224",
    "0.51854",
    "0.42359",
    "0.0161",
    "0.0108",
    "0.7952",
    "0.7105",
    "0.7076",
)


def _sample_manifest(
    *,
    target_key: str,
    champion: str,
    base_model: str,
    test_start: str,
    test_end: str,
    val_start: str = "2026-03-26",
    val_end: str = "2026-06-24",
    train_end: str = "2025-09-28",
    champ_ll: float = 0.41123,
    base_ll: float = 0.41345,
    baseline_ll: float = 0.52000,
    champ_auc: float = 0.8123,
    base_auc: float = 0.8121,
    champ_ece: float = 0.0084,
    base_ece: float = 0.0149,
    cal_accepted: bool = True,
    cal_method: str = "beta",
    rolling_ll: float = 0.58910,
    rolling_auc: float = 0.7140,
    matchup_ll: float = 0.59020,
) -> dict:
    rate_key = "whiff_rate" if target_key == "whiff" else "hard_hit_rate"
    pred_key = "predicted_whiff_rate" if target_key == "whiff" else "predicted_hard_hit_rate"
    metrics = {
        "smoothed_group_baseline": {
            "test": {
                "rows": 25000,
                rate_key: 0.28,
                pred_key: 0.28,
                "log_loss": baseline_ll,
                "brier_score": 0.20,
                "roc_auc": 0.62,
                "average_precision": 0.35,
                "expected_calibration_error": 0.018,
            }
        },
        "hist_gradient_boosting_rolling_form": {
            "test": {
                "rows": 25000,
                rate_key: 0.28,
                pred_key: 0.28,
                "log_loss": rolling_ll,
                "brier_score": 0.19,
                "roc_auc": rolling_auc,
                "average_precision": 0.45,
                "expected_calibration_error": 0.014,
            }
        },
        "hist_gradient_boosting_rolling_form_matchup": {
            "test": {
                "rows": 25000,
                rate_key: 0.28,
                pred_key: 0.28,
                "log_loss": matchup_ll,
                "brier_score": 0.191,
                "roc_auc": rolling_auc - 0.001,
                "average_precision": 0.449,
                "expected_calibration_error": 0.0145,
            }
        },
        base_model: {
            "test": {
                "rows": 25000,
                rate_key: 0.28,
                pred_key: 0.28,
                "log_loss": base_ll,
                "brier_score": 0.145,
                "roc_auc": base_auc,
                "average_precision": 0.64,
                "expected_calibration_error": base_ece,
            }
        },
    }
    metrics[champion] = {
        "test": {
            "rows": 25000,
            rate_key: 0.28,
            pred_key: 0.28,
            "log_loss": champ_ll,
            "brier_score": 0.143,
            "roc_auc": champ_auc,
            "average_precision": 0.645,
            "expected_calibration_error": champ_ece,
        }
    }
    return {
        "generated_at_utc": "2026-12-23T18:00:00+00:00",
        "champion": champion,
        "champion_base_model": base_model,
        "probability_calibration": {
            "accepted": cal_accepted,
            "method": cal_method if cal_accepted else "none",
            "selected_method": cal_method if cal_accepted else None,
        },
        "split": {
            "train_end": train_end,
            "validation_start": val_start,
            "validation_end": val_end,
            "test_start": test_start,
            "test_end": test_end,
        },
        "champion_test_log_loss_improvement_pct_vs_baseline": 100.0
        * (baseline_ll - champ_ll)
        / baseline_ll,
        "metrics": metrics,
    }


class NotebookBuildersTests(unittest.TestCase):
    def test_notebook_tldr_reads_live_manifest_values_dynamically(self):
        whiff_a = _sample_manifest(
            target_key="whiff",
            champion="lightgbm_physics_pitch_type_matchup_beta_calibrated",
            base_model="lightgbm_physics_pitch_type_matchup",
            test_start="2026-06-25",
            test_end="2026-09-22",
            champ_ll=0.40512,
            base_ll=0.40789,
            baseline_ll=0.51500,
            champ_auc=0.8142,
            champ_ece=0.0072,
            base_ece=0.0138,
            cal_accepted=True,
            cal_method="beta",
        )
        whiff_b = _sample_manifest(
            target_key="whiff",
            champion="hist_gradient_boosting_rolling_form_pitch_type",
            base_model="hist_gradient_boosting_rolling_form_pitch_type",
            test_start="2026-07-04",
            test_end="2026-09-27",
            champ_ll=0.43111,
            base_ll=0.43111,
            baseline_ll=0.53000,
            champ_auc=0.7888,
            champ_ece=0.0115,
            base_ece=0.0115,
            cal_accepted=False,
            cal_method="none",
        )

        hh_a = _sample_manifest(
            target_key="hard_hit",
            champion="catboost_physics_pitch_type_platt_calibrated",
            base_model="catboost_physics_pitch_type",
            test_start="2026-06-25",
            test_end="2026-09-22",
            champ_ll=0.57777,
            base_ll=0.57999,
            baseline_ll=0.65000,
            champ_auc=0.7315,
            champ_ece=0.0091,
            base_ece=0.0155,
            cal_accepted=True,
            cal_method="platt",
        )
        hh_b = _sample_manifest(
            target_key="hard_hit",
            champion="hist_gradient_boosting_rolling_form_pitch_type",
            base_model="hist_gradient_boosting_rolling_form_pitch_type",
            test_start="2026-07-10",
            test_end="2026-09-28",
            champ_ll=0.58888,
            base_ll=0.58888,
            baseline_ll=0.66000,
            champ_auc=0.7199,
            champ_ece=0.0124,
            base_ece=0.0124,
            cal_accepted=False,
            cal_method="none",
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for label, builder, render_fn, m_a, m_b in (
                ("whiff", whiff_nb, whiff_nb.render_whiff_tldr, whiff_a, whiff_b),
                ("hard_hit", hh_nb, hh_nb.render_hard_hit_tldr, hh_a, hh_b),
            ):
                tldr_a = render_fn(m_a)
                tldr_b = render_fn(m_b)
                self.assertNotEqual(tldr_a, tldr_b)

                # Verify live manifest A values appear in generated .ipynb
                m_a_path = tmp_dir / f"{label}_a.json"
                nb_a_path = tmp_dir / f"{label}_a.ipynb"
                m_a_path.write_text(json.dumps(m_a), encoding="utf-8")
                builder.main(["--metrics-json", str(m_a_path), "--output", str(nb_a_path)])

                nb_a = json.loads(nb_a_path.read_text(encoding="utf-8"))
                self.assertEqual(nb_a["nbformat"], 4)
                first_cell = "".join(nb_a["cells"][0]["source"])
                full_markdown = "\n".join(
                    "".join(cell["source"])
                    for cell in nb_a["cells"]
                    if cell["cell_type"] == "markdown"
                )

                self.assertIn(m_a["champion"], first_cell)
                self.assertIn(m_a["champion_base_model"], first_cell)
                self.assertIn(m_a["split"]["test_start"], first_cell)
                self.assertIn(m_a["split"]["test_end"], first_cell)
                self.assertIn(f"{m_a['metrics'][m_a['champion']]['test']['log_loss']:.5f}", first_cell)
                self.assertIn(f"{m_a['metrics']['smoothed_group_baseline']['test']['log_loss']:.5f}", first_cell)
                self.assertIn(f"{m_a['metrics'][m_a['champion']]['test']['roc_auc']:.4f}", first_cell)
                self.assertIn(f"{m_a['metrics'][m_a['champion']]['test']['expected_calibration_error']:.4f}", first_cell)
                self.assertIn(m_a["probability_calibration"]["method"], first_cell.lower())

                # Verify changing manifest changes generated .ipynb TL;DR
                m_b_path = tmp_dir / f"{label}_b.json"
                nb_b_path = tmp_dir / f"{label}_b.ipynb"
                m_b_path.write_text(json.dumps(m_b), encoding="utf-8")
                builder.main(["--metrics-json", str(m_b_path), "--output", str(nb_b_path)])

                nb_b = json.loads(nb_b_path.read_text(encoding="utf-8"))
                first_cell_b = "".join(nb_b["cells"][0]["source"])
                self.assertIn(m_b["champion"], first_cell_b)
                self.assertIn(m_b["split"]["test_start"], first_cell_b)
                self.assertIn(m_b["split"]["test_end"], first_cell_b)
                self.assertIn(f"{m_b['metrics'][m_b['champion']]['test']['log_loss']:.5f}", first_cell_b)
                self.assertNotIn(m_a["champion"], first_cell_b)

                # Zero hardcoded legacy strings in either generated notebook
                full_markdown_b = "\n".join(
                    "".join(cell["source"])
                    for cell in nb_b["cells"]
                    if cell["cell_type"] == "markdown"
                )
                for token in FORBIDDEN_HARDCODED_TOKENS:
                    self.assertNotIn(token, full_markdown, f"Found legacy token {token!r} in {label} notebook A")
                    self.assertNotIn(token, full_markdown_b, f"Found legacy token {token!r} in {label} notebook B")

    def test_builder_scripts_contain_no_hardcoded_legacy_dates_or_metrics(self):
        for rel in (
            "notebooks/build_whiff_model_notebook.py",
            "notebooks/build_hard_hit_model_notebook.py",
        ):
            source = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
            for token in FORBIDDEN_HARDCODED_TOKENS:
                self.assertNotIn(token, source, f"Found hardcoded token {token!r} in {rel}")

    def test_notebook_builders_support_combined_summary_manifest(self):
        combined = {
            "whiff": _sample_manifest(
                target_key="whiff",
                champion="whiff_summary_champ",
                base_model="whiff_summary_champ",
                test_start="2026-06-25",
                test_end="2026-09-22",
                cal_accepted=False,
                cal_method="none",
            ),
            "hard_hit": _sample_manifest(
                target_key="hard_hit",
                champion="hh_summary_champ",
                base_model="hh_summary_champ",
                test_start="2026-06-25",
                test_end="2026-09-22",
                cal_accepted=False,
                cal_method="none",
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            summary_path = tmp_dir / "model_evaluation_summary.json"
            summary_path.write_text(json.dumps(combined), encoding="utf-8")

            whiff_out = tmp_dir / "whiff.ipynb"
            hh_out = tmp_dir / "hh.ipynb"
            whiff_nb.main(["--metrics-json", str(summary_path), "--output", str(whiff_out)])
            hh_nb.main(["--metrics-json", str(summary_path), "--output", str(hh_out)])

            whiff_tldr = "".join(json.loads(whiff_out.read_text(encoding="utf-8"))["cells"][0]["source"])
            hh_tldr = "".join(json.loads(hh_out.read_text(encoding="utf-8"))["cells"][0]["source"])
            self.assertIn("whiff_summary_champ", whiff_tldr)
            self.assertIn("hh_summary_champ", hh_tldr)

    def test_physics_eb_rolling_includes_reference_feature_families(self):
        whiff_manifest = _sample_manifest(
            target_key="whiff",
            champion="lightgbm_physics_eb_rolling_platt_calibrated",
            base_model="lightgbm_physics_eb_rolling",
            test_start="2026-06-13",
            test_end="2026-09-03",
            cal_accepted=True,
            cal_method="platt",
        )
        whiff_manifest["physics_ablation"] = {
            "reference_model": "hist_gradient_boosting_rolling_form_pitch_type_matchup"
        }
        w_inc, w_exc = whiff_nb._feature_family_summary(
            "lightgbm_physics_eb_rolling", whiff_manifest
        )
        self.assertIn("pitch-type history", w_inc)
        self.assertIn("pitcher-batter matchup history", w_inc)
        self.assertIn("pitch-physics features", w_inc)
        self.assertIn("Empirical Bayes rolling shrinkage", w_inc)
        self.assertNotIn("pitch-type history", w_exc)
        self.assertNotIn("pitcher-batter matchup history", w_exc)

        hh_manifest = _sample_manifest(
            target_key="hard_hit",
            champion="lightgbm_physics_eb_rolling_beta_calibrated",
            base_model="lightgbm_physics_eb_rolling",
            test_start="2026-06-13",
            test_end="2026-09-03",
            cal_accepted=True,
            cal_method="beta",
        )
        hh_manifest["physics_ablation"] = {
            "reference_model": "hist_gradient_boosting_rolling_form_pitch_type"
        }
        h_inc, h_exc = hh_nb._feature_family_summary(
            "lightgbm_physics_eb_rolling", hh_manifest
        )
        self.assertIn("pitch-type history", h_inc)
        self.assertIn("pitch-physics features", h_inc)
        self.assertIn("Empirical Bayes rolling shrinkage", h_inc)
        self.assertNotIn("pitch-type history", h_exc)
        self.assertIn("pitcher-batter matchup history", h_exc)

    def test_hitter_process_notebook_renders_dynamically_from_fixtures(self):
        def _sample_hitter_manifest(
            *,
            test_start: str,
            test_end: str,
            contact_bt_ll: float,
            power_bt_rmse: float,
            power_pa_rmse: float,
            hr_pull_air_p: float,
            woba_rho: float,
            hr_rho: float,
        ) -> dict:
            return {
                "schema_version": "1.0.0",
                "leaderboard_window": f"2026 Season (through {test_end})",
                "leaderboard_summary": {"total_batters": 600, "qualified_batters": 510, "qualified_min_pitches": 200},
                "split": {
                    "train_start": "2025-03-18",
                    "train_end": "2025-09-28",
                    "train_rows": 709909,
                    "validation_start": "2026-03-25",
                    "validation_end": "2026-06-12",
                    "validation_rows": 306135,
                    "test_start": test_start,
                    "test_end": test_end,
                    "test_rows": 313857,
                },
                "decision": {
                    "swing_prob": {"selected_model_family": "lightgbm", "test": {"rows": 313857, "log_loss": 0.46161, "roc_auc": 0.8622, "brier_score": 0.1524, "expected_calibration_error": 0.0287}},
                    "v_swing": {"selected_model_family": "lightgbm", "test": {"rows": 150947, "rmse": 0.3056, "mae": 0.1676, "r2": 0.0183}},
                    "v_take": {"selected_model_family": "hist_gradient_boosting", "test": {"rows": 162910, "rmse": 0.0416, "mae": 0.0202, "r2": 0.7384}},
                    "attack_threshold": 0.0479,
                    "take_threshold": -0.0948,
                    "calibration": {"k_decision": 250.0, "qualified_batters": 491},
                },
                "contact_ablation": {
                    "champion_step": "contact_with_bat_tracking",
                    "parsimony_selection": {"champion": "contact_with_bat_tracking", "parsimony_override": False},
                    "steps": {
                        "contact_pitch_only": {"selected_model_family": "lightgbm", "validation": {"log_loss": 0.4339, "roc_auc": 0.7825}, "test": {"rows": 150947, "log_loss": 0.4307, "roc_auc": 0.7862, "brier_score": 0.1359}},
                        "contact_with_history": {"selected_model_family": "lightgbm", "validation": {"log_loss": 0.4271, "roc_auc": 0.7900}, "test": {"rows": 150947, "log_loss": 0.4227, "roc_auc": 0.7945, "brier_score": 0.1330}},
                        "contact_with_bat_tracking": {"selected_model_family": "lightgbm", "validation": {"log_loss": 0.3364, "roc_auc": 0.8773}, "test": {"rows": 150947, "log_loss": contact_bt_ll, "roc_auc": 0.8800, "brier_score": 0.1002}},
                    },
                    "test_bootstraps": {
                        "history_vs_pitch_only_log_loss": {"diff": -0.0081, "ci_low": -0.0088, "ci_high": -0.0074, "p_value": 0.0, "is_significant": True},
                        "bat_tracking_vs_history_log_loss": {"diff": -0.0904, "ci_low": -0.0922, "ci_high": -0.0883, "p_value": 0.0, "is_significant": True},
                    },
                },
                "power_ablation": {
                    "champion_step": "power_plus_bat_tracking",
                    "scoring_step": "power_plus_bat_tracking_and_pull_air",
                    "parsimony_selection": {"champion": "power_plus_bat_tracking", "best_unconstrained_model": "power_plus_bat_tracking_and_pull_air", "parsimony_override": True, "best_unconstrained_vs_champion": {"diff": -0.00017, "ci_low": -0.00039, "ci_high": 0.00004, "p_value": 0.12, "is_significant": False}},
                    "steps": {
                        "power_pitch_and_history": {"selected_model_family": "lightgbm", "validation": {"rmse": 0.3802, "r2": 0.0384}, "test": {"rows": 54512, "rmse": 0.3667, "mae": 0.2805, "r2": 0.0372}},
                        "power_plus_bat_tracking": {"selected_model_family": "lightgbm", "validation": {"rmse": 0.3728, "r2": 0.0756}, "test": {"rows": 54512, "rmse": power_bt_rmse, "mae": 0.2749, "r2": 0.0741}},
                        "power_plus_bat_tracking_and_pull_air": {"selected_model_family": "lightgbm", "validation": {"rmse": 0.3726, "r2": 0.0764}, "test": {"rows": 54512, "rmse": power_pa_rmse, "mae": 0.2745, "r2": 0.0758}},
                    },
                    "test_bootstraps": {
                        "bat_tracking_vs_pitch_and_history_rmse": {"diff": -0.0071, "ci_low": -0.0077, "ci_high": -0.0064, "p_value": 0.0, "is_significant": True},
                        "pull_air_vs_bat_tracking_rmse": {"diff": -0.00033, "ci_low": -0.00056, "ci_high": -0.00011, "p_value": 0.0067, "is_significant": True},
                    },
                },
                "hr_ablation": {
                    "champion_step": "hr_plus_bat_tracking",
                    "parsimony_selection": {"champion": "hr_plus_bat_tracking", "best_unconstrained_model": "hr_plus_bat_tracking_and_pull_air", "parsimony_override": True},
                    "steps": {
                        "hr_pitch_and_history": {"selected_model_family": "lightgbm", "validation": {"log_loss": 0.1662, "roc_auc": 0.7113}, "test": {"rows": 54996, "log_loss": 0.1730, "roc_auc": 0.7149}},
                        "hr_plus_bat_tracking": {"selected_model_family": "lightgbm", "validation": {"log_loss": 0.1461, "roc_auc": 0.8321}, "test": {"rows": 54996, "log_loss": 0.1512, "roc_auc": 0.8352}},
                        "hr_plus_bat_tracking_and_pull_air": {"selected_model_family": "lightgbm", "validation": {"log_loss": 0.1458, "roc_auc": 0.8335}, "test": {"rows": 54996, "log_loss": 0.1511, "roc_auc": 0.8355}},
                    },
                    "test_bootstraps": {
                        "bat_tracking_vs_pitch_and_history_log_loss": {"diff": -0.0219, "ci_low": -0.0235, "ci_high": -0.0200, "p_value": 0.0, "is_significant": True},
                        "pull_air_vs_bat_tracking_log_loss": {"diff": -0.00007, "ci_low": -0.00042, "ci_high": 0.00028, "p_value": hr_pull_air_p, "is_significant": False},
                    },
                },
                "process_plus_weights": {"decision_plus": 0.1713, "contact_plus": 0.3304, "power_plus": 0.4983, "alpha": 10.0, "h1_h2_batters": 276},
                "cross_season_validation": {
                    "qualification_min_pa": 100,
                    "n_batters": 262,
                    "woba_2026_test": {
                        "predictors": {
                            "observed_2025_woba": {"spearman_rho": 0.1865, "pearson_r": 0.1953, "r2": 0.0381},
                            "process_plus_2025": {"spearman_rho": woba_rho, "pearson_r": 0.1955, "r2": 0.0382},
                        },
                        "bootstraps_spearman": {
                            "process_plus_vs_observed_woba": {"diff": woba_rho - 0.1865, "ci_low": -0.1083, "ci_high": 0.0996, "p_value": 0.98, "is_significant": False},
                        },
                    },
                    "hr_per_pa_2026_test": {
                        "predictors": {
                            "observed_2025_hr_per_pa": {"spearman_rho": 0.4277, "pearson_r": 0.4108, "r2": 0.1688},
                            "power_plus_2025": {"spearman_rho": hr_rho, "pearson_r": 0.4067, "r2": 0.1654},
                            "avg_bat_speed_2025": {"spearman_rho": 0.4766, "pearson_r": 0.4742, "r2": 0.2249},
                        },
                        "bootstraps_spearman": {
                            "power_plus_vs_observed_hr_per_pa": {"diff": hr_rho - 0.4277, "ci_low": -0.0913, "ci_high": 0.0899, "p_value": 0.96, "is_significant": False},
                        },
                    },
                },
            }

        eb_a = [
            {"metric": "R", "player_weeks": 927, "smoothed_mae": 1.1294, "season_mae": 1.1467, "eb_league_mae": 1.1263, "eb_conditional_mae": 1.1294, "selected_method": "eb_conditional", "mae_delta_selected_minus_season": -0.0173, "adopted_eb": True},
            {"metric": "SB", "player_weeks": 927, "smoothed_mae": 0.3813, "season_mae": 0.3813, "eb_league_mae": 0.3915, "eb_conditional_mae": 0.3926, "selected_method": "naive_season", "mae_delta_selected_minus_season": 0.0, "adopted_eb": False},
        ]
        eb_b = [
            {"metric": "R", "player_weeks": 927, "smoothed_mae": 1.0500, "season_mae": 1.1100, "eb_league_mae": 1.0500, "eb_conditional_mae": 1.0600, "selected_method": "eb_league", "mae_delta_selected_minus_season": -0.0600, "adopted_eb": True},
            {"metric": "SB", "player_weeks": 927, "smoothed_mae": 0.3500, "season_mae": 0.3500, "eb_league_mae": 0.3650, "eb_conditional_mae": 0.3660, "selected_method": "naive_season", "mae_delta_selected_minus_season": 0.0, "adopted_eb": False},
        ]
        lb_a = [{"rank": 1, "batter_name": "Alpha Slugger", "team": "WSH", "process_plus": 144.89, "decision_plus": 103.5, "contact_plus": 94.7, "power_plus": 139.7}]
        lb_b = [{"rank": 1, "batter_name": "Beta Contact", "team": "LAD", "process_plus": 131.22, "decision_plus": 112.1, "contact_plus": 118.4, "power_plus": 119.8}]

        m_a = _sample_hitter_manifest(
            test_start="2026-06-13",
            test_end="2026-09-03",
            contact_bt_ll=0.3323,
            power_bt_rmse=0.3596,
            power_pa_rmse=0.3593,
            hr_pull_air_p=0.6933,
            woba_rho=0.1827,
            hr_rho=0.4318,
        )
        m_b = _sample_hitter_manifest(
            test_start="2026-07-01",
            test_end="2026-09-20",
            contact_bt_ll=0.3111,
            power_bt_rmse=0.3444,
            power_pa_rmse=0.3411,
            hr_pull_air_p=0.4125,
            woba_rho=0.2244,
            hr_rho=0.4555,
        )

        nb_a = hitter_nb.build_notebook(m_a, eb_a, lb_a)
        nb_b = hitter_nb.build_notebook(m_b, eb_b, lb_b)

        self.assertEqual(nb_a["nbformat"], 4)
        self.assertEqual(nb_b["nbformat"], 4)

        md_a = "\n".join("".join(c["source"]) for c in nb_a["cells"] if c["cell_type"] == "markdown")
        md_b = "\n".join("".join(c["source"]) for c in nb_b["cells"] if c["cell_type"] == "markdown")
        code_a = "\n".join("".join(c["source"]) for c in nb_a["cells"] if c["cell_type"] == "code")

        self.assertNotEqual(md_a, md_b)
        self.assertIn("0.3323", md_a)
        self.assertIn("0.6933", md_a)
        self.assertIn("Alpha Slugger", md_a)
        self.assertIn("power_plus_bat_tracking", md_a)
        self.assertIn("power_plus_bat_tracking_and_pull_air", md_a)
        self.assertIn("naive_season", md_a)

        self.assertIn("0.3111", md_b)
        self.assertIn("0.4125", md_b)
        self.assertIn("Beta Contact", md_b)
        self.assertNotIn("Alpha Slugger", md_b)
        self.assertNotIn("0.3323", md_b)

        # Notebook code cells must read from evidence/ds-evaluation/, never outputs/ directly
        self.assertIn("evidence", code_a)
        self.assertIn("hitter_process_summary.json", code_a)
        self.assertIn("hitter_eb_validation.json", code_a)
        self.assertNotIn("outputs/", code_a)
        self.assertNotIn('"outputs"', code_a)

        for token in FORBIDDEN_HARDCODED_TOKENS:
            self.assertNotIn(token, md_a)
            self.assertNotIn(token, md_b)

        builder_src = (PROJECT_ROOT / "notebooks" / "build_hitter_process_notebook.py").read_text(encoding="utf-8")
        for token in FORBIDDEN_HARDCODED_TOKENS:
            self.assertNotIn(token, builder_src)


if __name__ == "__main__":
    unittest.main()
