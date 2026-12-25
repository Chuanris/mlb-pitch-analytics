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

    def test_snapshot_has_hitter_process_profiles_and_three_way_hitter_validation(self):
        self.assertIn("hitter_process_profiles", self.snapshot["queries"])
        profiles = self.snapshot["queries"]["hitter_process_profiles"]["rows"]
        self.assertGreaterEqual(len(profiles), 500)
        self.assertLessEqual(len(profiles), 650)
        first = profiles[0]
        for key in (
            "batter_id",
            "batter_name",
            "team",
            "bats",
            "pitches",
            "swings",
            "bbe",
            "decision_plus",
            "contact_plus",
            "power_plus",
            "process_plus",
            "avg_bat_speed",
            "avg_swing_length",
            "avg_attack_angle",
            "pull_air_rate",
            "squared_up_rate",
            "selective_aggression",
            "bad_chase_rate",
            "qualified_leaderboard",
            "window_label",
        ):
            self.assertIn(key, first)
        self.assertIsInstance(first["qualified_leaderboard"], bool)
        self.assertEqual(first["window_label"], "2026 Season (through 2026-09-22)")

        validation_rows = self.snapshot["queries"]["hitter_validation"]["rows"]
        self.assertEqual(len(validation_rows), 5)
        for row in validation_rows:
            self.assertIn("season_mae", row)
            self.assertIn("eb_league_mae", row)
            self.assertIn("eb_conditional_mae", row)
            self.assertIn("selected_method", row)


class HitterProcessSnapshotBuildTests(unittest.TestCase):
    def test_snapshot_includes_hitter_process_profiles_and_preserves_live_hitters_on_merge(self):
        import tempfile
        import pandas as pd
        import src.build_dashboard_snapshot as snapshot_mod
        from tests.test_dashboard_snapshot_merge import (
            _create_minimal_full_pipeline_fixture,
            _make_sample_existing_snapshot,
        )

        self.assertEqual(snapshot_mod.HITTER_PROCESS_QUERY_ID, "hitter_process_profiles")
        self.assertNotIn(snapshot_mod.HITTER_PROCESS_QUERY_ID, snapshot_mod.PRESERVED_LIVE_QUERIES)
        self.assertNotIn("hitter_validation", snapshot_mod.PRESERVED_LIVE_QUERIES)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, outputs_dir, snapshot_path, config_path = _create_minimal_full_pipeline_fixture(root)
            pd.DataFrame(
                [
                    {
                        "batter_id": 660271,
                        "batter_name": "Shohei Ohtani",
                        "team": "LAD",
                        "bats": "L",
                        "pitches": 2271,
                        "swings": 1058,
                        "bbe": 363,
                        "pa": 577,
                        "decision_plus": 92.0557,
                        "contact_plus": 96.1118,
                        "power_plus": 128.1774,
                        "process_plus": 127.7076,
                        "selective_aggression": 0.77826,
                        "bad_chase_rate": 0.26608,
                        "avg_bat_speed": 72.9728,
                        "avg_swing_length": 7.8441,
                        "avg_attack_angle": 12.5087,
                        "pull_air_rate": 0.19113,
                        "squared_up_rate": 0.72804,
                        "qualified_leaderboard": True,
                    },
                    {
                        "batter_id": 592450,
                        "batter_name": "Aaron Judge",
                        "team": "NYY",
                        "bats": "R",
                        "pitches": 120,
                        "swings": 55,
                        "bbe": 22,
                        "pa": 32,
                        "decision_plus": 105.44,
                        "contact_plus": 91.22,
                        "power_plus": 130.15,
                        "process_plus": 120.51,
                        "selective_aggression": 0.74074,
                        "bad_chase_rate": 0.21629,
                        "avg_bat_speed": 74.2002,
                        "avg_swing_length": 8.0110,
                        "avg_attack_angle": 11.0981,
                        "pull_air_rate": 0.16340,
                        "squared_up_rate": 0.68707,
                        "qualified_leaderboard": False,
                    },
                ]
            ).to_csv(outputs_dir / "predictions" / "hitter_process_leaderboard.csv", index=False)
            (outputs_dir / "models" / "hitter_process_manifest.json").write_text(
                json.dumps({"leaderboard_window": "2026 Season (through 2026-09-22)"}),
                encoding="utf-8",
            )
            (outputs_dir / "hitters" / "evaluation.json").write_text(
                json.dumps(
                    [
                        {
                            "metric": "HR",
                            "player_weeks": 927,
                            "season_mae": 0.583,
                            "smoothed_mae": 0.580,
                            "eb_league_mae": 0.587,
                            "eb_conditional_mae": 0.580,
                            "selected_method": "eb_conditional",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            existing = _make_sample_existing_snapshot()
            snapshot_path.write_text(json.dumps(existing), encoding="utf-8")

            snapshot_mod.main(["--config", str(config_path), "--merge-existing-snapshot"])
            merged = json.loads(snapshot_path.read_text(encoding="utf-8"))

            profiles = merged["queries"]["hitter_process_profiles"]["rows"]
            self.assertEqual(len(profiles), 2)
            self.assertEqual(profiles[0]["batter_id"], 660271)
            self.assertEqual(profiles[0]["process_plus"], 127.7)
            self.assertEqual(profiles[0]["avg_bat_speed"], 73.0)
            self.assertEqual(profiles[0]["pull_air_rate"], 0.191)
            self.assertIs(profiles[0]["qualified_leaderboard"], True)
            self.assertIs(profiles[1]["qualified_leaderboard"], False)
            self.assertEqual(profiles[0]["window_label"], "2026 Season (through 2026-09-22)")

            # hitte_validation refreshes with 3-way EB columns
            val_row = merged["queries"]["hitter_validation"]["rows"][0]
            self.assertEqual(val_row["eb_conditional_mae"], 0.580)
            self.assertEqual(val_row["eb_league_mae"], 0.587)
            self.assertEqual(val_row["selected_method"], "eb_conditional")

            # Preserved live queries remain strictly equal to existing snapshot
            for preserved_key in (
                "fantasy_hitters",
                "hitter_schedule",
                "hitter_metadata",
                "starter_forecast_history",
            ):
                self.assertEqual(
                    merged["queries"][preserved_key],
                    existing["queries"][preserved_key],
                )

    def test_hitter_process_profiles_empty_gracefully_in_sample_mode(self):
        import tempfile
        import duckdb
        import src.build_dashboard_snapshot as snapshot_mod
        from tests.test_dashboard_snapshot_merge import _create_minimal_full_pipeline_fixture

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Missing CSV -> []
            self.assertEqual(snapshot_mod.hitter_process_profile_rows(root), [])

            # Sample mode -> [] even if CSV exists
            db_path, outputs_dir, _, _ = _create_minimal_full_pipeline_fixture(root)
            con = duckdb.connect(str(db_path))
            try:
                con.execute("UPDATE metadata.pipeline_config SET mode = 'sample'")
            finally:
                con.close()
            (outputs_dir / "predictions" / "hitter_process_leaderboard.csv").write_text(
                "batter_id,batter_name,team,bats,pitches,swings,bbe,decision_plus,contact_plus,power_plus,process_plus,avg_bat_speed,avg_swing_length,avg_attack_angle,pull_air_rate,squared_up_rate,selective_aggression,bad_chase_rate,qualified_leaderboard\n"
                "660271,Shohei Ohtani,LAD,L,2271,1058,363,92.1,96.1,128.2,127.7,73.0,7.8,12.5,0.191,0.728,0.778,0.266,True\n",
                encoding="utf-8",
            )
            snapshot = snapshot_mod.build_snapshot(db_path, outputs_dir)
            self.assertEqual(snapshot["queries"]["hitter_process_profiles"]["rows"], [])


if __name__ == "__main__":
    unittest.main()
