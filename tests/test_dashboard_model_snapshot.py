from __future__ import annotations

import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = PROJECT_ROOT / "dashboard" / "src" / "data.json"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
MODEL_MANIFESTS_AVAILABLE = all(
    (MODEL_DIR / f"{target}_model_metrics.json").exists()
    for target in ("whiff", "hard_hit")
)


class DashboardModelSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        cls.evaluation_rows = cls.snapshot["queries"]["model_evaluation"]["rows"]
        cls.calibration_rows = cls.snapshot["queries"]["model_calibration"]["rows"]
        cls.leaderboard_rows = cls.snapshot["queries"]["model_leaderboard"]["rows"]
        cls.prediction_rows = cls.snapshot["queries"]["pitch_model_predictions"]["rows"]
        cls.fantasy_rows = cls.snapshot["queries"]["fantasy_pitcher_radar"]["rows"]
        cls.stream_rows = cls.snapshot["queries"]["matchup_stream_planner"]["rows"]

    def test_snapshot_has_one_champion_per_target(self):
        champions = [row for row in self.evaluation_rows if row["is_champion"]]
        self.assertEqual({row["target_key"] for row in champions}, {"whiff", "hard_hit"})
        self.assertEqual(len(champions), 2)

    @unittest.skipUnless(
        MODEL_MANIFESTS_AVAILABLE,
        "Generated model manifests are not available in this checkout",
    )
    def test_snapshot_champions_reconcile_to_model_manifests(self):
        for target_key in ("whiff", "hard_hit"):
            manifest = json.loads(
                (MODEL_DIR / f"{target_key}_model_metrics.json").read_text(encoding="utf-8")
            )
            row = next(
                item
                for item in self.evaluation_rows
                if item["target_key"] == target_key and item["is_champion"]
            )
            self.assertEqual(row["model"], manifest["champion"])
            self.assertAlmostEqual(
                row["log_loss"],
                manifest["metrics"][manifest["champion"]]["test"]["log_loss"],
            )

    @unittest.skipUnless(
        MODEL_MANIFESTS_AVAILABLE,
        "Generated model manifests are not available in this checkout",
    )
    def test_whiff_calibration_improves_untouched_test(self):
        manifest = json.loads(
            (MODEL_DIR / "whiff_model_metrics.json").read_text(encoding="utf-8")
        )
        raw = manifest["metrics"][manifest["champion_base_model"]]["test"]
        calibrated = manifest["metrics"][manifest["champion"]]["test"]
        self.assertTrue(manifest["probability_calibration"]["accepted"])
        self.assertLess(calibrated["log_loss"], raw["log_loss"])
        self.assertLess(
            calibrated["expected_calibration_error"],
            raw["expected_calibration_error"],
        )

    def test_calibration_query_includes_ideal_and_target_champions(self):
        series = {row["series"] for row in self.calibration_rows}
        self.assertIn("Ideal calibration", series)
        self.assertIn("Whiff \u00b7 calibrated champion", series)
        self.assertIn("Whiff \u00b7 raw champion", series)
        self.assertIn("Hard hit \u00b7 champion", series)

    def test_prediction_queries_cover_both_targets(self):
        self.assertEqual(
            {row["target_key"] for row in self.leaderboard_rows},
            {"whiff", "hard_hit"},
        )
        self.assertEqual(
            {row["target_key"] for row in self.prediction_rows},
            {"whiff", "hard_hit"},
        )
        self.assertEqual(len(self.prediction_rows), 500)

    def test_leaderboard_rows_show_sample_and_expected_rate(self):
        self.assertTrue(self.leaderboard_rows)
        self.assertTrue(
            all(row["sample_size"] >= row["minimum_sample"] for row in self.leaderboard_rows)
        )
        self.assertTrue(
            all(0 <= row["predicted_rate"] <= 1 for row in self.leaderboard_rows)
        )

    def test_fantasy_query_has_all_profiles_and_windows(self):
        self.assertTrue(self.fantasy_rows)
        self.assertEqual(
            {row["profile_key"] for row in self.fantasy_rows},
            {"roto_balance", "strikeout_upside", "ratio_protection"},
        )
        self.assertEqual({row["window_days"] for row in self.fantasy_rows}, {7, 14, 30})
        self.assertTrue(all(0 <= row["fantasy_signal"] <= 100 for row in self.fantasy_rows))

    def test_stream_planner_preserves_probable_and_tbd_status(self):
        self.assertTrue(self.stream_rows)
        self.assertEqual(
            {row["profile_key"] for row in self.stream_rows},
            {"roto_balance", "strikeout_upside", "ratio_protection"},
        )
        self.assertTrue(
            {row["probable_status"] for row in self.stream_rows}.issubset(
                {"Confirmed probable", "TBD"}
            )
        )
        self.assertTrue(
            all(row["stream_score"] is None for row in self.stream_rows if row["probable_status"] == "TBD")
        )

    def test_policy_backtest_draft_board_variants_have_nonzero_metrics_and_baseline_label(self):
        policy_rows = self.snapshot["queries"]["policy_backtest"]["rows"]
        draft_rows = [row for row in policy_rows if row.get("record_type") == "draft_board_variant"]
        self.assertEqual(len(draft_rows), 3)
        by_variant = {row["variant"]: row for row in draft_rows}
        self.assertIn("original_draft_board", by_variant)
        self.assertEqual(
            by_variant["original_draft_board"]["variant_label"],
            "Current Draft Board (40/25/20/15)",
        )
        self.assertIsNone(by_variant["original_draft_board"]["p_value_vs_original_composite"])
        for variant_key, row in by_variant.items():
            self.assertGreater(row["n_pitchers"], 0, f"{variant_key} n_pitchers should be > 0")
            self.assertGreater(
                row["composite_spearman_rho"], 0.0, f"{variant_key} composite_spearman_rho should be > 0"
            )
            self.assertGreater(
                row["top_quintile_composite_lift"],
                0.0,
                f"{variant_key} top_quintile_composite_lift should be > 0",
            )

    def test_causal_study_attaches_aipw_specific_e_values(self):
        causal_rows = self.snapshot["queries"]["causal_study"]["rows"]
        est_rows = [row for row in causal_rows if row.get("record_type") == "estimator"]
        by_key = {(row["outcome"], row["estimator"]): row for row in est_rows}
        self.assertIn(("whiff_rate", "did"), by_key)
        self.assertIn(("whiff_rate", "aipw"), by_key)
        self.assertIn(("run_value_per_100", "did"), by_key)
        self.assertIn(("run_value_per_100", "aipw"), by_key)
        # AIPW E-values must come from sensitivity[outcome]['aipw'], distinct from DiD
        self.assertNotEqual(
            by_key[("whiff_rate", "aipw")]["e_value_point"],
            by_key[("whiff_rate", "did")]["e_value_point"],
        )
        self.assertNotEqual(
            by_key[("run_value_per_100", "aipw")]["e_value_point"],
            by_key[("run_value_per_100", "did")]["e_value_point"],
        )
        causal_manifest_path = MODEL_DIR / "causal_study.json"
        if causal_manifest_path.is_file():
            causal_manifest = json.loads(causal_manifest_path.read_text(encoding="utf-8"))
            for outcome in ("whiff_rate", "run_value_per_100"):
                sens = causal_manifest["refutations"]["sensitivity"][outcome]
                self.assertAlmostEqual(
                    by_key[(outcome, "did")]["e_value_point"],
                    round(float(sens["e_value_point"]), 2),
                )
                self.assertAlmostEqual(
                    by_key[(outcome, "aipw")]["e_value_point"],
                    round(float(sens["aipw"]["e_value_point"]), 2),
                )

    def test_starter_forecast_metadata_uses_negbin_glm_not_ridge_k(self):
        formula = self.snapshot["queries"]["starter_forecast_evaluation"]["source"][
            "metricDefinitions"
        ][0]["formula"]
        self.assertIn("negbin_glm", formula)
        self.assertNotIn("ridge_k", formula)


if __name__ == "__main__":
    unittest.main()
