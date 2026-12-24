from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.build_start_forecast import (
    MODELS,
    _read_upcoming_slots,
    adaptive_count_bounds,
    chronological_predictions,
    count_bounds,
    crps_count_distribution,
    estimate_negbin_alpha,
    evaluate_backtest,
    load_pitch_model_daily_aggregates,
    negbin_scale,
    settle_archives,
    upcoming_predictions,
)


BOUNDARIES = dict(train_end="2025-09-28", validation_start="2026-03-25",
                  test_start="2026-06-13", test_end="2026-09-03")


def appearances():
    rows = []
    for index, date in enumerate(["2025-04-01","2025-04-02","2026-03-25","2026-03-26",
                                   "2026-03-27","2026-03-28","2026-06-13","2026-06-14"]):
        for pitcher in (1,2):
            rows.append(dict(game_pk=index+1,game_date=date,pitcher_id=pitcher,pitcher_name=f"P{pitcher}",
                             pitcher_team="A" if pitcher==1 else "B",opponent_team="B" if pitcher==1 else "A",
                             is_starter=True,batters_faced=20,strikeouts=3+index%3+pitcher,pitches=80,
                             game_datetime_utc=pd.Timestamp(date+"T19:00:00Z")))
    return pd.DataFrame(rows)


def rich_appearances_and_pitch_predictions():
    train_dates = pd.date_range("2025-04-01", periods=22, freq="5D").strftime("%Y-%m-%d").tolist()
    val_dates = pd.date_range("2026-03-25", periods=16, freq="5D").strftime("%Y-%m-%d").tolist()
    test_dates = pd.date_range("2026-06-13", periods=8, freq="5D").strftime("%Y-%m-%d").tolist()
    all_dates = train_dates + val_dates + test_dates

    app_rows = []
    whiff_rows = []
    hard_hit_rows = []
    rv_rows = []
    pitch_counter = 1

    for idx, date in enumerate(all_dates):
        game_pk = 1000 + idx
        venue_id = 10 if idx % 2 == 0 else 20
        for pitcher in (1, 2):
            throws = "R" if pitcher == 1 else "L"
            bf = 24 if pitcher == 1 else 20
            # Pitcher 1 has elite stuff/whiff and high K; Pitcher 2 has lower stuff/whiff and lower K.
            ks = min(bf, (8 if pitcher == 1 else 3) + (idx % 3))
            velo = (96.5 if pitcher == 1 else 91.5) + 0.05 * (idx % 4)
            app_rows.append(
                dict(
                    game_pk=game_pk,
                    game_date=date,
                    pitcher_id=pitcher,
                    pitcher_name=f"P{pitcher}",
                    pitcher_team="A" if pitcher == 1 else "B",
                    opponent_team="B" if pitcher == 1 else "A",
                    pitcher_throws=throws,
                    venue_id=venue_id,
                    avg_ff_velocity=velo,
                    is_starter=True,
                    batters_faced=bf,
                    strikeouts=ks,
                    pitches=90,
                    game_datetime_utc=pd.Timestamp(date + "T19:00:00Z"),
                )
            )
            for _ in range(5):
                pid_str = f"p_{pitch_counter}"
                pitch_counter += 1
                whiff_rows.append(
                    dict(
                        pitch_id=pid_str,
                        game_pk=game_pk,
                        game_date=date,
                        pitcher_id=pitcher,
                        predicted_probability=0.35 if pitcher == 1 else 0.16,
                    )
                )
                hard_hit_rows.append(
                    dict(
                        pitch_id=pid_str,
                        game_pk=game_pk,
                        game_date=date,
                        pitcher_id=pitcher,
                        predicted_probability=0.30 if pitcher == 1 else 0.45,
                    )
                )
                rv_rows.append(
                    dict(
                        pitch_id=pid_str,
                        game_pk=game_pk,
                        game_date=date,
                        pitcher_id=pitcher,
                        stuff_plus=118.0 if pitcher == 1 else 86.0,
                        location_plus=106.0 if pitcher == 1 else 94.0,
                        pitching_plus=114.0 if pitcher == 1 else 88.0,
                    )
                )

    pitch_preds = {
        "whiff": pd.DataFrame(whiff_rows),
        "hard_hit": pd.DataFrame(hard_hit_rows),
        "run_value": pd.DataFrame(rv_rows),
    }
    return pd.DataFrame(app_rows), pitch_preds


class StartForecastTests(unittest.TestCase):
    def test_same_day_outcomes_cannot_change_either_starters_forecast(self):
        data = appearances()
        before, _ = chronological_predictions(data, BOUNDARIES)
        data.loc[(data.game_date == "2026-06-13") & (data.pitcher_id == 1), "strikeouts"] = 19
        after, _ = chronological_predictions(data, BOUNDARIES)
        columns = list(MODELS) + ["prior_starts", "pitcher_k_rate", "opponent_k_rate"]
        pd.testing.assert_frame_equal(before.loc[before.game_date == "2026-06-13", columns],
                                      after.loc[after.game_date == "2026-06-13", columns])
        self.assertTrue((pd.to_datetime(before.feature_data_through) < pd.to_datetime(before.game_date)).all())

    def test_test_labels_cannot_choose_model_or_calibration_radius(self):
        predictions, _ = chronological_predictions(appearances(), BOUNDARIES)
        before, _ = evaluate_backtest(predictions, BOUNDARIES)
        predictions.loc[predictions.game_date >= BOUNDARIES["test_start"], "actual_k"] = 20
        after, _ = evaluate_backtest(predictions, BOUNDARIES)
        self.assertEqual(before["champion"], after["champion"])
        self.assertEqual(before["interval_radius"], after["interval_radius"])
        self.assertLess(before["selection_end"], before["calibration_start"])
        self.assertLess(before["calibration_end"], BOUNDARIES["test_start"])

    def test_future_dates_do_not_move_fixed_backtest(self):
        data = appearances()
        before, _ = chronological_predictions(data, BOUNDARIES)
        future = data.iloc[-2:].copy()
        future["game_date"] = "2026-09-04"
        after, _ = chronological_predictions(pd.concat([data,future]), BOUNDARIES)
        pd.testing.assert_frame_equal(before, after)

    def test_integer_interval_contains_only_counts_within_error_radius(self):
        lower, upper = count_bounds([0.5, 5.2], 2.0)
        self.assertEqual(lower.tolist(), [0,4])
        self.assertEqual(upper.tolist(), [2,7])

    def test_only_future_confirmed_starters_are_forecast_with_rookie_fallback(self):
        predictions, history = chronological_predictions(appearances(), BOUNDARIES)
        model, _ = evaluate_backtest(predictions, BOUNDARIES)
        slot = dict(game_pk=50,pitcher_team="A",pitcher_name="Rookie",pitcher_id=99,opponent_team="B",
                    game_date="2026-06-16",game_datetime_utc="2026-06-16T19:00:00Z",probable_status="Confirmed probable")
        slots = pd.DataFrame([slot, dict(slot), dict(slot, game_pk=51, probable_status="TBD"),
                              dict(slot, game_pk=52,game_date="2026-06-14",game_datetime_utc="2026-06-14T19:00:00Z")])
        result = upcoming_predictions(slots, history, model, datetime(2026,6,15,tzinfo=timezone.utc))
        self.assertEqual(len(result),1)
        self.assertEqual(result.iloc[0].prior_starts,0)
        self.assertGreaterEqual(result.iloc[0].predicted_k,0)
        self.assertEqual(result.iloc[0].sample_status,"Limited starting history")

    def test_archive_keeps_first_forecast_and_never_scores_changed_starter_as_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            early = dict(game_pk=7,pitcher_id=1,generated_at_utc="2026-06-12T20:00:00+00:00",predicted_k=3)
            root.joinpath("one.json").write_text(json.dumps({"predictions":[early, dict(early,pitcher_id=99)]}))
            root.joinpath("two.json").write_text(json.dumps({"predictions":[dict(early,generated_at_utc="2026-06-13T10:00:00+00:00",predicted_k=9)]}))
            result = settle_archives(root, appearances())
            observed = result[result.pitcher_id==1].iloc[0]
            self.assertEqual(observed.predicted_k,3)
            self.assertEqual(observed.outcome_status,"observed")
            changed = result[result.pitcher_id==99].iloc[0]
            self.assertEqual(changed.outcome_status,"did_not_start")
            self.assertTrue(pd.isna(changed.actual_k))

    def test_no_archives_produces_readable_empty_result_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            frame = settle_archives(Path(directory), appearances())
            self.assertTrue(frame.empty)
            self.assertIn("outcome_status",frame.columns)

    def test_pitch_model_features_are_strictly_prior_day_only(self):
        data, pitch_preds = rich_appearances_and_pitch_predictions()
        before, _ = chronological_predictions(data, BOUNDARIES, pitch_predictions=pitch_preds)

        # Prior-day pitch-model signals must distinguish high-stuff vs low-stuff pitchers.
        june13_before = before[before.game_date == "2026-06-13"].set_index("pitcher_id")
        self.assertGreater(
            june13_before.loc[1, "expected_whiff_rate"],
            june13_before.loc[2, "expected_whiff_rate"],
        )
        self.assertGreater(
            june13_before.loc[1, "stuff_plus"],
            june13_before.loc[2, "stuff_plus"],
        )

        # Mutate same-day 2026-06-13 pitch-model outputs, velocity, and outcomes dramatically.
        mutated_data = data.copy()
        mutated_data.loc[(mutated_data.game_date == "2026-06-13") & (mutated_data.pitcher_id == 1), "strikeouts"] = 20
        mutated_data.loc[(mutated_data.game_date == "2026-06-13") & (mutated_data.pitcher_id == 1), "avg_ff_velocity"] = 109.0
        mutated_pitch = {k: v.copy() for k, v in pitch_preds.items()}
        mutated_pitch["whiff"].loc[
            (mutated_pitch["whiff"].game_date == "2026-06-13") & (mutated_pitch["whiff"].pitcher_id == 1),
            "predicted_probability",
        ] = 0.99
        mutated_pitch["hard_hit"].loc[
            (mutated_pitch["hard_hit"].game_date == "2026-06-13") & (mutated_pitch["hard_hit"].pitcher_id == 1),
            "predicted_probability",
        ] = 0.01
        mutated_pitch["run_value"].loc[
            (mutated_pitch["run_value"].game_date == "2026-06-13") & (mutated_pitch["run_value"].pitcher_id == 1),
            ["stuff_plus", "location_plus", "pitching_plus"],
        ] = 250.0

        after, _ = chronological_predictions(mutated_data, BOUNDARIES, pitch_predictions=mutated_pitch)
        checked_cols = list(MODELS) + [
            "expected_whiff_rate",
            "expected_hard_hit_rate",
            "stuff_plus",
            "location_plus",
            "pitching_plus",
            "ff_velo_trend",
            "days_rest",
            "opponent_hand_k_rate",
            "park_k_factor",
        ]
        pd.testing.assert_frame_equal(
            before.loc[before.game_date == "2026-06-13", checked_cols],
            after.loc[after.game_date == "2026-06-13", checked_cols],
        )
        # Next start (2026-06-18) MUST observe the mutated 2026-06-13 pitch-model scores.
        next_before = before[(before.game_date == "2026-06-18") & (before.pitcher_id == 1)].iloc[0]
        next_after = after[(after.game_date == "2026-06-18") & (after.pitcher_id == 1)].iloc[0]
        self.assertGreater(next_after["stuff_plus"], next_before["stuff_plus"])
        self.assertGreater(next_after["expected_whiff_rate"], next_before["expected_whiff_rate"])

    def test_adaptive_conformal_bounds_scale_with_expected_k_and_never_negative(self):
        # Higher predicted K must get a wider integer interval than low predicted K.
        alpha = 0.08
        q_scaled = 1.4
        means = [0.0, 2.0, 9.0]
        scales = negbin_scale(means, alpha=alpha)
        lower, upper = adaptive_count_bounds(means, scales, q_scaled)
        widths = upper - lower

        self.assertTrue((lower >= 0).all())
        self.assertTrue((upper >= lower).all())
        self.assertEqual(lower.dtype.kind, "i")
        self.assertEqual(upper.dtype.kind, "i")
        self.assertGreater(int(widths[2]), int(widths[1]))

        # Zero expected_bf / predicted_mean=0 must produce valid integers 0 <= lower_k <= upper_k.
        zero_lower, zero_upper = adaptive_count_bounds(0.0, negbin_scale(0.0, alpha=alpha), q_scaled)
        self.assertGreaterEqual(int(zero_lower), 0)
        self.assertGreaterEqual(int(zero_upper), int(zero_lower))

        data, pitch_preds = rich_appearances_and_pitch_predictions()
        preds, history = chronological_predictions(data, BOUNDARIES, pitch_predictions=pitch_preds)
        zero_bf_row = preds.iloc[[0]].copy()
        zero_bf_row["expected_batters_faced"] = 0.0
        for model_name in ("negbin_glm", "gbdt_poisson_k"):
            mu_zero = float(history.fitted_models[model_name].predict(zero_bf_row)[0])
            self.assertEqual(mu_zero, 0.0)
            z_lo, z_hi = adaptive_count_bounds(mu_zero, negbin_scale(mu_zero, alpha=history.negbin_alpha), q_scaled)
            self.assertGreaterEqual(int(z_lo), 0)
            self.assertGreaterEqual(int(z_hi), int(z_lo))

        # Underdispersion must clamp alpha_hat >= 0; overdispersion yields alpha_hat > 0.
        alpha_under = estimate_negbin_alpha([5, 5, 5, 5, 5, 5], [5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
        self.assertEqual(alpha_under, 0.0)
        alpha_over = estimate_negbin_alpha([0, 12, 0, 14, 1, 13], [6.0, 6.0, 6.0, 6.0, 6.0, 6.0])
        self.assertGreater(alpha_over, 0.0)

    def test_pitch_model_parquet_loading_deduplicates_and_degrades_gracefully(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Empty dir gracefully returns empty schema.
            empty = load_pitch_model_daily_aggregates(root)
            self.assertTrue(empty.empty)
            self.assertIn("stuff_plus_sum", empty.columns)

            # Overlapping pitch_id across test and recent parquets must deduplicate cleanly.
            pd.DataFrame([
                dict(pitch_id="p1", game_date="2026-06-13", pitcher_id=1, predicted_probability=0.40),
                dict(pitch_id="p2", game_date="2026-06-13", pitcher_id=1, predicted_probability=0.20),
            ]).to_parquet(root / "whiff_test_predictions.parquet", index=False)
            pd.DataFrame([
                dict(pitch_id="p2", game_date="2026-06-13", pitcher_id=1, predicted_probability=0.99),
            ]).to_parquet(root / "whiff_recent_predictions.parquet", index=False)
            pd.DataFrame([
                dict(pitch_id="p1", game_date="2026-06-13", pitcher_id=1, stuff_plus=120.0, location_plus=105.0, pitching_plus=115.0),
            ]).to_parquet(root / "run_value_test_predictions.parquet", index=False)

            agg = load_pitch_model_daily_aggregates(root)
            self.assertEqual(len(agg), 1)
            self.assertEqual(int(agg.iloc[0]["whiff_count"]), 2)
            self.assertAlmostEqual(float(agg.iloc[0]["whiff_sum"]), 0.60, places=6)
            self.assertAlmostEqual(float(agg.iloc[0]["stuff_plus_sum"]), 120.0, places=6)

    def test_evaluation_manifest_includes_crps_bayes_width_and_bootstrap_ci(self):
        self.assertIn("negbin_glm", MODELS)
        self.assertIn("gbdt_poisson_k", MODELS)

        data, pitch_preds = rich_appearances_and_pitch_predictions()
        predictions, history = chronological_predictions(data, BOUNDARIES, pitch_predictions=pitch_preds)
        manifest, backtest = evaluate_backtest(predictions, BOUNDARIES)

        # Manifest structure checks.
        self.assertIn("q_scaled", manifest)
        self.assertIn("negbin_alpha", manifest)
        self.assertGreaterEqual(manifest["negbin_alpha"], 0.0)
        self.assertIn("bayes_interval_width_80", manifest)
        self.assertGreaterEqual(manifest["bayes_interval_width_80"], 0.0)
        self.assertIn("bootstrap_vs_recent_starts", manifest)
        boot = manifest["bootstrap_vs_recent_starts"]
        for key in ("diff", "ci_low", "ci_high", "p_value", "n_clusters", "is_significant"):
            self.assertIn(key, boot)
        self.assertLessEqual(boot["ci_low"], boot["ci_high"])
        self.assertGreater(boot["n_clusters"], 0)

        # Every model in MODELS must have CRPS, Bayes width, and bootstrap diff columns.
        metrics_by_model = {row["model"]: row for row in manifest["test_metrics"]}
        self.assertEqual(set(metrics_by_model), set(MODELS))
        for row in manifest["test_metrics"]:
            self.assertGreaterEqual(row["crps"], 0.0)
            self.assertGreaterEqual(row["bayes_interval_width_80"], 0.0)
            self.assertIn("mae_diff_vs_recent_starts", row)
            self.assertIn("mae_diff_ci_low", row)
            self.assertIn("mae_diff_ci_high", row)

        # Backtest bounds must be valid non-negative integers.
        self.assertTrue((backtest["lower_k"] >= 0).all())
        self.assertTrue((backtest["upper_k"] >= backtest["lower_k"]).all())

        # Discrete CRPS sanity checks.
        self.assertAlmostEqual(crps_count_distribution([0], [0.0], alpha=0.0), 0.0, places=6)
        self.assertLess(
            crps_count_distribution([6, 6, 6], [6.0, 6.0, 6.0], alpha=0.05),
            crps_count_distribution([6, 6, 6], [2.0, 2.0, 2.0], alpha=0.05),
        )

        # Untouched test labels must never influence model selection, calibration, or predictions.
        mutated = predictions.copy()
        mutated.loc[mutated.game_date >= BOUNDARIES["test_start"], "actual_k"] = 19
        after_manifest, after_backtest = evaluate_backtest(mutated, BOUNDARIES)
        self.assertEqual(manifest["champion"], after_manifest["champion"])
        self.assertEqual(manifest["q_scaled"], after_manifest["q_scaled"])
        self.assertEqual(manifest["interval_radius"], after_manifest["interval_radius"])
        self.assertEqual(manifest["negbin_alpha"], after_manifest["negbin_alpha"])
        self.assertLess(manifest["selection_end"], manifest["calibration_start"])
        self.assertLess(manifest["calibration_end"], BOUNDARIES["test_start"])
        pd.testing.assert_frame_equal(
            backtest.loc[backtest.split == "test", ["predicted_k", "lower_k", "upper_k"]],
            after_backtest.loc[after_backtest.split == "test", ["predicted_k", "lower_k", "upper_k"]],
        )

        # Upcoming predictions work seamlessly with adaptive bounds even when champion is an ML model.
        ml_manifest = {**manifest, "champion": "negbin_glm"}
        slots = pd.DataFrame([
            dict(
                game_pk=9999,
                pitcher_team="A",
                pitcher_name="P1",
                pitcher_id=1,
                opponent_team="B",
                pitcher_throws="R",
                venue_id=10,
                game_date="2026-08-01",
                game_datetime_utc="2026-08-01T19:00:00Z",
                probable_status="Confirmed probable",
            )
        ])
        upcoming = upcoming_predictions(slots, history, ml_manifest, datetime(2026, 7, 30, tzinfo=timezone.utc))
        self.assertEqual(len(upcoming), 1)
        self.assertGreaterEqual(int(upcoming.iloc[0]["lower_k"]), 0)
        self.assertGreaterEqual(int(upcoming.iloc[0]["upper_k"]), int(upcoming.iloc[0]["lower_k"]))

    def test_empty_offseason_matchup_planner_and_empty_slots_return_empty_forecast_schema(self):
        predictions, history = chronological_predictions(appearances(), BOUNDARIES)
        model, _ = evaluate_backtest(predictions, BOUNDARIES)
        now = datetime(2026, 12, 24, tzinfo=timezone.utc)

        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "matchup_stream_planner.csv"
            csv_path.write_bytes(b"")
            slots_from_zero_byte = _read_upcoming_slots(csv_path)
            self.assertTrue(slots_from_zero_byte.empty)
            self.assertEqual(
                list(slots_from_zero_byte.columns),
                ["game_pk", "pitcher_team", "probable_status", "pitcher_id", "game_datetime_utc", "game_date"],
            )
            forecasts_from_csv = upcoming_predictions(slots_from_zero_byte, history, model, now)
            self.assertTrue(forecasts_from_csv.empty)
            self.assertIn("predicted_k", forecasts_from_csv.columns)
            self.assertIn("game_datetime_utc", forecasts_from_csv.columns)

        empty_no_cols = pd.DataFrame()
        forecasts_from_empty = upcoming_predictions(empty_no_cols, history, model, now)
        self.assertTrue(forecasts_from_empty.empty)
        self.assertEqual(list(forecasts_from_empty.columns), list(forecasts_from_csv.columns))


if __name__ == "__main__":
    unittest.main()
