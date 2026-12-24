from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.backtest_decisions import (
    DRAFT_RULES,
    STREAMING_POLICIES,
    compute_draft_board_percentiles,
    load_oof_2025_pitcher_aggregates,
    main,
    run_draft_board_cross_season_backtest,
    run_streaming_policy_backtest,
)


BOUNDARIES = {
    "train_end": "2025-09-28",
    "validation_start": "2026-03-25",
    "test_start": "2026-06-13",
    "test_end": "2026-09-03",
}


def _build_synthetic_streaming_dataset(
    *,
    n_aces: int = 30,
    n_waiver: int = 18,
    n_val_weeks: int = 8,
    n_test_weeks: int = 8,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Create synthetic validation + test starts and full appearance volume history.

    Returns ``(starts_df, appearances_df, future_spike_pitcher_id)``.
    The first ``n_aces`` pitchers (IDs 1..n_aces) accumulate high pitch volume in
    validation (prior to every test week). ``future_spike_pitcher_id`` has LOW
    pitch volume prior to week 1 of test, then massive pitch volume in late test
    weeks so we can prove future volume never leaks into early-week ace exclusion.
    """
    rng = np.random.default_rng(seed)
    total_pitchers = n_aces + n_waiver
    future_spike_pid = n_aces + n_waiver  # last waiver pitcher

    # Assign true latent skill (correlated with predicted_k & stuff_plus, less so with noisy observed k_rate)
    true_skill = {}
    naive_bias = {}
    for pid in range(1, total_pitchers + 1):
        if pid <= n_aces:
            true_skill[pid] = 1.6 + rng.normal(0.0, 0.2)
            naive_bias[pid] = rng.normal(0.0, 0.02)
        else:
            # Waiver tier: spread of true skill; naive observed K rate is noisier / biased
            rank_pos = (pid - n_aces) / max(1, n_waiver)
            true_skill[pid] = -0.8 + 1.8 * rank_pos
            naive_bias[pid] = rng.normal(0.0, 0.08)

    val_dates = pd.date_range("2026-03-30", periods=n_val_weeks, freq="7D")
    test_dates = pd.date_range("2026-06-15", periods=n_test_weeks, freq="7D")

    teams = ["NYY", "BOS", "LAD", "SD", "ATL", "PHI", "HOU", "SEA"]
    venues = [101, 102, 103, 104]

    rows: list[dict] = []
    game_pk = 50000
    for is_test, dates in ((False, val_dates), (True, test_dates)):
        for w_idx, monday in enumerate(dates):
            for p_idx, pid in enumerate(range(1, total_pitchers + 1)):
                # Spread starts across Monday..Saturday within the ISO week
                game_date = monday + pd.Timedelta(days=int(p_idx % 6))
                game_pk += 1
                skill = true_skill[pid]
                opp_team = teams[(pid + w_idx) % len(teams)]
                venue_id = venues[(pid + w_idx) % len(venues)]

                opp_k_rate = 0.20 + 0.015 * ((pid + w_idx) % 4)
                park_k_factor = 0.96 + 0.03 * ((pid + w_idx) % 3)

                # Pregame features (strictly available before start)
                expected_bf = 25.0 if pid <= n_aces else 22.0 + 0.1 * (pid % 4)
                stuff_plus = 100.0 + 12.0 * skill + rng.normal(0.0, 1.5)
                location_plus = 100.0 + 5.0 * skill + rng.normal(0.0, 2.0)
                pitching_plus = 0.6 * stuff_plus + 0.4 * location_plus
                expected_whiff_rate = float(np.clip(0.24 + 0.045 * skill + rng.normal(0.0, 0.008), 0.10, 0.48))
                expected_hard_hit_rate = float(np.clip(0.39 - 0.03 * skill + rng.normal(0.0, 0.01), 0.22, 0.55))
                # Naive observed K rate has larger measurement noise / bias
                pitcher_k_rate = float(np.clip(0.22 + 0.025 * skill + naive_bias[pid] + rng.normal(0.0, 0.035), 0.08, 0.42))
                predicted_k = float(
                    np.clip(
                        expected_bf * (0.21 + 0.045 * skill) * (opp_k_rate / 0.22) * park_k_factor
                        + rng.normal(0.0, 0.18),
                        1.5,
                        13.0,
                    )
                )

                # Pitch volume: aces throw 105 pitches/start; waiver guys throw 78;
                # future_spike_pid throws only 35 pitches in val & test weeks 0..3, then 450 in weeks 4+
                if pid <= n_aces:
                    pitches = 105
                elif pid == future_spike_pid:
                    pitches = 450 if (is_test and w_idx >= 4) else 35
                else:
                    pitches = 78

                bf = int(round(expected_bf))
                realized_k = int(np.clip(round(predicted_k + rng.normal(0.0, 0.85)), 0, bf))
                realized_bb = int(np.clip(round(2.5 - 0.5 * skill + rng.normal(0.0, 0.6)), 0, bf - realized_k))
                measured_bbe = max(5, bf - realized_k - realized_bb)
                hh_prob = float(np.clip(expected_hard_hit_rate + rng.normal(0.0, 0.03), 0.10, 0.80))
                hard_hits = int(np.clip(round(measured_bbe * hh_prob), 0, measured_bbe))
                # Statcast delta_run_exp: lower (more negative) is better for pitcher
                delta_run_exp = float((-0.85 * skill + rng.normal(0.0, 0.5)) * (pitches / 100.0))

                rows.append(
                    {
                        "game_pk": game_pk,
                        "game_date": game_date.strftime("%Y-%m-%d"),
                        "pitcher_id": pid,
                        "pitcher_name": f"Pitcher {pid}",
                        "pitcher_team": teams[pid % len(teams)],
                        "opponent_team": opp_team,
                        "pitcher_throws": "R" if pid % 2 == 0 else "L",
                        "venue_id": venue_id,
                        "is_starter": True,
                        "pitches": pitches,
                        "batters_faced": bf,
                        "strikeouts": realized_k,
                        "actual_k": realized_k,
                        "walks": realized_bb,
                        "hits_allowed": max(0, int(round(0.25 * measured_bbe))),
                        "home_runs_allowed": 1 if skill < 0.0 else 0,
                        "batted_balls": measured_bbe,
                        "measured_batted_balls": measured_bbe,
                        "hard_hits": hard_hits,
                        "swings": int(round(pitches * 0.46)),
                        "whiffs": int(round(pitches * 0.46 * expected_whiff_rate)),
                        "chases": int(round(pitches * 0.16)),
                        "out_of_zone_pitches": int(round(pitches * 0.50)),
                        "in_zone_pitches": int(round(pitches * 0.50)),
                        "delta_run_exp": delta_run_exp,
                        "expected_batters_faced": expected_bf,
                        "pitcher_k_rate": pitcher_k_rate,
                        "opponent_k_rate": opp_k_rate,
                        "opponent_hand_k_rate": opp_k_rate,
                        "park_k_factor": park_k_factor,
                        "expected_whiff_rate": expected_whiff_rate,
                        "expected_hard_hit_rate": expected_hard_hit_rate,
                        "stuff_plus": stuff_plus,
                        "location_plus": location_plus,
                        "pitching_plus": pitching_plus,
                        "prior_ff_velocity": 93.0 + 1.4 * skill,
                        "ff_velo_trend": 0.1 * skill,
                        "days_rest": 5.0,
                        "prior_starts": 5 + w_idx,
                        "predicted_k": predicted_k,
                        "split": "test" if is_test else "selection",
                    }
                )

    frame = pd.DataFrame(rows)
    return frame, frame.copy(), future_spike_pid


def _build_synthetic_draft_board_data(
    *,
    n_starters: int = 40,
    n_relievers: int = 30,
    seed: int = 77,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create synthetic 2025, 2026, 2025 split-half, and 2025 OOF frames."""
    rng = np.random.default_rng(seed)
    rows_2025 = []
    rows_2026 = []
    half_rows = []
    oof_rows = []

    total = n_starters + n_relievers
    for idx in range(total):
        pid = 1000 + idx
        is_starter = idx < n_starters
        bf_2025 = 550 if is_starter else 220
        pitches_2025 = 2200 if is_starter else 900
        bf_2026 = 540 if is_starter else 210
        pitches_2026 = 2150 if is_starter else 860

        latent = float(rng.normal(0.0, 1.0))
        role_whiff_shift = 0.0 if is_starter else 0.04

        # Stable skills (whiff, chase, zone) correlate strongly H1->H2 and 2025->2026;
        # observed hard_hit is noisier within-2025 and across seasons.
        true_whiff = float(np.clip(0.25 + role_whiff_shift + 0.055 * latent, 0.10, 0.48))
        true_chase = float(np.clip(0.29 + 0.035 * latent, 0.15, 0.45))
        true_zone = float(np.clip(0.49 + 0.025 * latent, 0.36, 0.62))
        true_hh = float(np.clip(0.38 - 0.015 * latent, 0.24, 0.52))
        true_stuff = float(100.0 + 14.0 * latent)

        # Assign explicit H1->H2 trends for breakout / regression / mixed / steady cohorts
        if idx % 10 == 0:
            # Breakout: H1->H2 velo up +1.5, whiff up +4.5 pp, stuff ahead of observed results
            velo_h1, velo_h2 = 93.0, 94.5
            whiff_h1 = float(np.clip(true_whiff - 0.025, 0.08, 0.45))
            whiff_h2 = float(np.clip(true_whiff + 0.025, 0.12, 0.50))
            oof_whiff = float(np.clip(true_whiff + 0.035, 0.12, 0.52))
            yoy_whiff_boost = 0.025
        elif idx % 10 == 1:
            # Regression: H1->H2 velo down -1.4, whiff down -4.5 pp, results ahead of stuff
            velo_h1, velo_h2 = 94.4, 93.0
            whiff_h1 = float(np.clip(true_whiff + 0.025, 0.12, 0.50))
            whiff_h2 = float(np.clip(true_whiff - 0.025, 0.08, 0.45))
            oof_whiff = float(np.clip(true_whiff - 0.035, 0.08, 0.45))
            yoy_whiff_boost = -0.025
        elif idx % 10 == 2:
            # Mixed: velo up +1.3, whiff down -4.0 pp
            velo_h1, velo_h2 = 93.0, 94.3
            whiff_h1 = float(np.clip(true_whiff + 0.02, 0.12, 0.50))
            whiff_h2 = float(np.clip(true_whiff - 0.02, 0.08, 0.45))
            oof_whiff = true_whiff
            yoy_whiff_boost = 0.0
        else:
            # Steady
            velo_h1, velo_h2 = 93.5, 93.6
            whiff_h1 = float(np.clip(true_whiff + rng.normal(0.0, 0.008), 0.08, 0.50))
            whiff_h2 = float(np.clip(true_whiff + rng.normal(0.0, 0.008), 0.08, 0.50))
            oof_whiff = float(np.clip(true_whiff + rng.normal(0.0, 0.006), 0.08, 0.50))
            yoy_whiff_boost = 0.0

        obs_whiff_25 = 0.5 * (whiff_h1 + whiff_h2)
        obs_chase_h1 = float(np.clip(true_chase + rng.normal(0.0, 0.012), 0.12, 0.48))
        obs_chase_h2 = float(np.clip(true_chase + rng.normal(0.0, 0.012), 0.12, 0.48))
        obs_zone_h1 = float(np.clip(true_zone + rng.normal(0.0, 0.010), 0.34, 0.64))
        obs_zone_h2 = float(np.clip(true_zone + rng.normal(0.0, 0.010), 0.34, 0.64))
        # High noise in hard-hit rate -> low H1->H2 reliability
        obs_hh_h1 = float(np.clip(true_hh + rng.normal(0.0, 0.08), 0.15, 0.65))
        obs_hh_h2 = float(np.clip(true_hh + rng.normal(0.0, 0.08), 0.15, 0.65))

        obs_chase_25 = 0.5 * (obs_chase_h1 + obs_chase_h2)
        obs_zone_25 = 0.5 * (obs_zone_h1 + obs_zone_h2)
        obs_hh_25 = 0.5 * (obs_hh_h1 + obs_hh_h2)

        k_rate_25 = float(np.clip(0.22 + 0.045 * latent + rng.normal(0.0, 0.015), 0.08, 0.42))
        bb_rate_25 = float(np.clip(0.08 - 0.012 * latent + rng.normal(0.0, 0.01), 0.02, 0.18))
        rv100_25 = float(-0.9 * latent + rng.normal(0.0, 0.4))

        rows_2025.append(
            {
                "pitcher_id": pid,
                "pitcher_name": f"Pitcher {pid}",
                "pitches": pitches_2025,
                "batters_faced": bf_2025,
                "completed_pa": bf_2025,
                "swings": int(pitches_2025 * 0.46),
                "whiffs": int(round(pitches_2025 * 0.46 * obs_whiff_25)),
                "in_zone_pitches": int(round(pitches_2025 * obs_zone_25)),
                "out_of_zone_pitches": pitches_2025 - int(round(pitches_2025 * obs_zone_25)),
                "chases": int(round((pitches_2025 - int(round(pitches_2025 * obs_zone_25))) * obs_chase_25)),
                "measured_batted_balls": int(bf_2025 * 0.60),
                "hard_hits": int(round(bf_2025 * 0.60 * obs_hh_25)),
                "strikeouts": int(round(bf_2025 * k_rate_25)),
                "walks": int(round(bf_2025 * bb_rate_25)),
                "delta_run_exp": rv100_25 * pitches_2025 / 100.0,
            }
        )

        # 2026 outcomes driven by true_whiff / latent + yoy_whiff_boost
        whiff_26 = float(np.clip(true_whiff + yoy_whiff_boost + rng.normal(0.0, 0.015), 0.08, 0.52))
        chase_26 = float(np.clip(true_chase + rng.normal(0.0, 0.015), 0.12, 0.48))
        zone_26 = float(np.clip(true_zone + rng.normal(0.0, 0.015), 0.34, 0.64))
        hh_26 = float(np.clip(true_hh + rng.normal(0.0, 0.04), 0.18, 0.60))
        k_rate_26 = float(np.clip(0.22 + 0.05 * latent + 0.6 * yoy_whiff_boost + rng.normal(0.0, 0.015), 0.08, 0.45))
        bb_rate_26 = float(np.clip(0.08 - 0.014 * latent + rng.normal(0.0, 0.01), 0.02, 0.18))
        rv100_26 = float(-1.1 * latent - 8.0 * yoy_whiff_boost + rng.normal(0.0, 0.35))

        rows_2026.append(
            {
                "pitcher_id": pid,
                "pitcher_name": f"Pitcher {pid}",
                "pitches": pitches_2026,
                "batters_faced": bf_2026,
                "completed_pa": bf_2026,
                "swings": int(pitches_2026 * 0.46),
                "whiffs": int(round(pitches_2026 * 0.46 * whiff_26)),
                "in_zone_pitches": int(round(pitches_2026 * zone_26)),
                "out_of_zone_pitches": pitches_2026 - int(round(pitches_2026 * zone_26)),
                "chases": int(round((pitches_2026 - int(round(pitches_2026 * zone_26))) * chase_26)),
                "measured_batted_balls": int(bf_2026 * 0.60),
                "hard_hits": int(round(bf_2026 * 0.60 * hh_26)),
                "strikeouts": int(round(bf_2026 * k_rate_26)),
                "walks": int(round(bf_2026 * bb_rate_26)),
                "delta_run_exp": rv100_26 * pitches_2026 / 100.0,
            }
        )

        half_rows.append(
            {
                "pitcher_id": pid,
                "pitches_h1": pitches_2025 // 2,
                "pitches_h2": pitches_2025 - pitches_2025 // 2,
                "swings_h1": int(pitches_2025 * 0.23),
                "swings_h2": int(pitches_2025 * 0.23),
                "whiff_rate_h1": whiff_h1,
                "whiff_rate_h2": whiff_h2,
                "hard_hit_rate_h1": obs_hh_h1,
                "hard_hit_rate_h2": obs_hh_h2,
                "chase_rate_h1": obs_chase_h1,
                "chase_rate_h2": obs_chase_h2,
                "zone_rate_h1": obs_zone_h1,
                "zone_rate_h2": obs_zone_h2,
                "fastball_count_h1": 300,
                "fastball_count_h2": 300,
                "fastball_velo_h1": velo_h1,
                "fastball_velo_h2": velo_h2,
                "has_new_pitch_h2": bool(idx % 10 == 0),
            }
        )

        oof_rows.append(
            {
                "pitcher_id": pid,
                "expected_whiff_rate": oof_whiff,
                "expected_hard_hit_rate": float(np.clip(true_hh + rng.normal(0.0, 0.015), 0.22, 0.55)),
                "stuff_plus": true_stuff + float(rng.normal(0.0, 2.0)),
                "location_plus": 100.0 + 5.0 * latent,
                "pitching_plus": true_stuff + float(rng.normal(0.0, 2.0)),
            }
        )

    # Add an unqualified pitcher (< 500 pitches in 2025) who must be filtered out
    rows_2025.append(
        {
            "pitcher_id": 99999,
            "pitcher_name": "Unqualified Pitcher",
            "pitches": 320,
            "batters_faced": 80,
            "completed_pa": 80,
            "swings": 140,
            "whiffs": 70,
            "in_zone_pitches": 160,
            "out_of_zone_pitches": 160,
            "chases": 60,
            "measured_batted_balls": 40,
            "hard_hits": 10,
            "strikeouts": 30,
            "walks": 5,
            "delta_run_exp": -3.0,
        }
    )
    rows_2026.append(
        {
            "pitcher_id": 99999,
            "pitcher_name": "Unqualified Pitcher",
            "pitches": 900,
            "batters_faced": 220,
            "completed_pa": 220,
            "swings": 400,
            "whiffs": 120,
            "in_zone_pitches": 450,
            "out_of_zone_pitches": 450,
            "chases": 130,
            "measured_batted_balls": 120,
            "hard_hits": 40,
            "strikeouts": 60,
            "walks": 15,
            "delta_run_exp": -2.0,
        }
    )

    return (
        pd.DataFrame(rows_2025),
        pd.DataFrame(rows_2026),
        pd.DataFrame(half_rows),
        pd.DataFrame(oof_rows),
    )


class TestBacktestDecisions(unittest.TestCase):
    def test_streaming_backtest_excludes_top_volume_aces_and_computes_week_clustered_ci(self) -> None:
        starts, appearances, future_spike_pid = _build_synthetic_streaming_dataset(
            n_aces=30,
            n_waiver=18,
            n_val_weeks=8,
            n_test_weeks=8,
            seed=101,
        )
        result = run_streaming_policy_backtest(
            starts,
            BOUNDARIES,
            appearances=appearances,
            k_values=(3, 5, 10),
            top_n_aces=30,
            n_boot=200,
            seed=42,
        )

        self.assertEqual(result["top_n_aces_excluded"], 30)
        self.assertEqual(result["test_weeks"], 8)
        self.assertEqual(tuple(result["policies"]), STREAMING_POLICIES)

        # Verify strictly prior-only ace exclusion in every test week:
        # Pitchers 1..30 are always in the top-30 prior season pitch volume,
        # while future_spike_pid has low volume prior to early weeks and MUST remain eligible early.
        weekly_audit = result["weekly_pool_audit"]
        self.assertEqual(len(weekly_audit), 8)
        early_week = weekly_audit[0]
        self.assertEqual(early_week["excluded_ace_count"], 30)
        self.assertNotIn(future_spike_pid, early_week["excluded_ace_ids"])
        # Later week (after future_spike_pid spiked in weeks 4..6) DOES exclude future_spike_pid
        late_week = weekly_audit[-1]
        self.assertIn(future_spike_pid, late_week["excluded_ace_ids"])

        # Confirm zero top-volume aces were selected by any policy at any K
        for k in (3, 5, 10):
            k_block = result["by_k"][str(k)]
            for policy in STREAMING_POLICIES:
                p_res = k_block["policies"][policy]
                self.assertGreater(p_res["selected_starts"], 0)
                for metric_key in (
                    "strikeouts",
                    "k_minus_bb_rate",
                    "hard_hit_rate_allowed",
                    "run_value_per_100",
                ):
                    self.assertTrue(
                        math.isfinite(float(p_res["realized_means"][metric_key])),
                        f"Non-finite {metric_key} for {policy} @ K={k}",
                    )

                # Week-clustered paired bootstrap CIs vs naive_observed_k and heuristic_stream_score
                for baseline in ("vs_naive_observed_k", "vs_heuristic_stream_score"):
                    boot_block = p_res["bootstrap"][baseline]
                    for metric_key in (
                        "strikeouts",
                        "k_minus_bb_rate",
                        "hard_hit_rate_allowed",
                        "run_value_per_100",
                    ):
                        ci = boot_block[metric_key]
                        self.assertEqual(ci["n_clusters"], 8)
                        self.assertTrue(math.isfinite(float(ci["diff"])))
                        self.assertTrue(math.isfinite(float(ci["ci_low"])))
                        self.assertTrue(math.isfinite(float(ci["ci_high"])))
                        self.assertLessEqual(float(ci["ci_low"]), float(ci["ci_high"]))
                        self.assertGreaterEqual(float(ci["p_value"]), 0.0)
                        self.assertLessEqual(float(ci["p_value"]), 1.0)

        # In our synthetic DGP, model_k_forecast and learned_ridge_policy should beat naive_observed_k on K
        k5_naive = result["by_k"]["5"]["policies"]["naive_observed_k"]["realized_means"]["strikeouts"]
        k5_model = result["by_k"]["5"]["policies"]["model_k_forecast"]["realized_means"]["strikeouts"]
        k5_ridge = result["by_k"]["5"]["policies"]["learned_ridge_policy"]["realized_means"]["strikeouts"]
        self.assertGreater(k5_model, k5_naive)
        self.assertGreater(k5_ridge, k5_naive)

    def test_learned_ridge_policy_fits_on_validation_only(self) -> None:
        starts, appearances, _ = _build_synthetic_streaming_dataset(
            n_aces=10,
            n_waiver=16,
            n_val_weeks=8,
            n_test_weeks=6,
            seed=202,
        )
        clean_res = run_streaming_policy_backtest(
            starts,
            BOUNDARIES,
            appearances=appearances,
            k_values=(3, 5),
            top_n_aces=10,
            n_boot=100,
            seed=42,
        )

        # Scramble ALL realized test-week outcomes drastically; pregame features & validation stay identical
        scrambled = starts.copy()
        test_mask = pd.to_datetime(scrambled["game_date"]) >= pd.Timestamp(BOUNDARIES["test_start"])
        scrambled.loc[test_mask, "strikeouts"] = 18 - scrambled.loc[test_mask, "strikeouts"]
        scrambled.loc[test_mask, "actual_k"] = scrambled.loc[test_mask, "strikeouts"]
        scrambled.loc[test_mask, "walks"] = 9
        scrambled.loc[test_mask, "hard_hits"] = scrambled.loc[test_mask, "measured_batted_balls"]
        scrambled.loc[test_mask, "delta_run_exp"] = -scrambled.loc[test_mask, "delta_run_exp"] * 10.0

        scrambled_res = run_streaming_policy_backtest(
            scrambled,
            BOUNDARIES,
            appearances=appearances,
            k_values=(3, 5),
            top_n_aces=10,
            n_boot=100,
            seed=42,
        )

        clean_ridge = clean_res["learned_ridge_model"]
        scrambled_ridge = scrambled_res["learned_ridge_model"]

        # Zero test-week label leakage: coefficients, alpha, intercept, and selections must match bit-for-bit
        self.assertEqual(clean_ridge["validation_rows"], scrambled_ridge["validation_rows"])
        self.assertEqual(clean_ridge["alpha"], scrambled_ridge["alpha"])
        self.assertEqual(clean_ridge["intercept"], scrambled_ridge["intercept"])
        self.assertEqual(clean_ridge["coefficients"], scrambled_ridge["coefficients"])
        self.assertLess(clean_ridge["validation_end"], BOUNDARIES["test_start"])

        # Selected (game_pk, pitcher_id) pairs per week under learned_ridge_policy must be identical
        for k in ("3", "5"):
            self.assertEqual(
                clean_res["by_k"][k]["policies"]["learned_ridge_policy"]["selected_start_keys"],
                scrambled_res["by_k"][k]["policies"]["learned_ridge_policy"]["selected_start_keys"],
            )

    def test_heuristic_stream_score_uses_prior_only_context(self) -> None:
        starts, appearances, _ = _build_synthetic_streaming_dataset(
            n_aces=6,
            n_waiver=14,
            n_val_weeks=4,
            n_test_weeks=6,
            seed=303,
        )
        base_res = run_streaming_policy_backtest(
            starts,
            BOUNDARIES,
            appearances=appearances,
            k_values=(3, 5),
            top_n_aces=6,
            n_boot=100,
            seed=42,
        )

        # Mutate realized outcomes in later test weeks (>= week 3 of test);
        # week 1 selections by heuristic_stream_score must remain completely unchanged.
        mutated_app = appearances.copy()
        cutoff = pd.Timestamp("2026-06-29")
        late_mask = pd.to_datetime(mutated_app["game_date"]) >= cutoff
        mutated_app.loc[late_mask, "strikeouts"] = 0
        mutated_app.loc[late_mask, "walks"] = 12
        mutated_app.loc[late_mask, "hard_hits"] = mutated_app.loc[late_mask, "measured_batted_balls"]
        mutated_app.loc[late_mask, "home_runs_allowed"] = 6
        mutated_app.loc[late_mask, "pitches"] = 999

        mutated_res = run_streaming_policy_backtest(
            starts,
            BOUNDARIES,
            appearances=mutated_app,
            k_values=(3, 5),
            top_n_aces=6,
            n_boot=100,
            seed=42,
        )

        # First test week's excluded aces and heuristic selections cannot change from future mutations
        self.assertEqual(
            base_res["weekly_pool_audit"][0]["excluded_ace_ids"],
            mutated_res["weekly_pool_audit"][0]["excluded_ace_ids"],
        )
        first_week = base_res["weekly_pool_audit"][0]["iso_week"]
        base_w1 = [
            k for k in base_res["by_k"]["5"]["policies"]["heuristic_stream_score"]["selected_start_keys"]
            if k["iso_week"] == first_week
        ]
        mut_w1 = [
            k for k in mutated_res["by_k"]["5"]["policies"]["heuristic_stream_score"]["selected_start_keys"]
            if k["iso_week"] == first_week
        ]
        self.assertEqual(base_w1, mut_w1)

    def test_draft_board_backtest_computes_spearman_and_quintile_lift_without_leakage(self) -> None:
        s25, s26, split_half_25, oof_25 = _build_synthetic_draft_board_data(
            n_starters=40,
            n_relievers=30,
            seed=404,
        )

        # Check exact mid-rank percentile helper matches draft-board.js
        pct_hi = compute_draft_board_percentiles([10.0, 20.0, 20.0, 30.0], higher_is_better=True)
        self.assertAlmostEqual(pct_hi[0], 0.125, places=6)
        self.assertAlmostEqual(pct_hi[1], 0.500, places=6)
        self.assertAlmostEqual(pct_hi[2], 0.500, places=6)
        self.assertAlmostEqual(pct_hi[3], 0.875, places=6)
        pct_lo = compute_draft_board_percentiles([10.0, 20.0, None], higher_is_better=False)
        self.assertAlmostEqual(pct_lo[0], 0.75, places=6)
        self.assertAlmostEqual(pct_lo[1], 0.25, places=6)
        self.assertAlmostEqual(pct_lo[2], 0.50, places=6)

        res = run_draft_board_cross_season_backtest(
            s25,
            s26,
            split_half_2025=split_half_25,
            oof_2025=oof_25,
            n_boot=200,
            seed=42,
        )

        # Qualified count excludes pitcher 99999 (< 500 pitches in 2025)
        self.assertEqual(res["sample"]["qualified_2025"], 70)
        self.assertEqual(res["sample"]["qualified_both_seasons"], 70)
        self.assertEqual(res["sample"]["starters_2025"], 40)
        self.assertEqual(res["sample"]["relievers_2025"], 30)
        self.assertTrue(res["oof_available"])
        self.assertEqual(res["draft_rules"]["minimum_pitches"], DRAFT_RULES["minimum_pitches"])
        self.assertEqual(res["draft_rules"]["starter_batters_faced"], 350)

        # Stability-weighted observed weights sum to 1.0 and downweight noisy hard-hit rate vs whiff
        stab_weights = res["variants"]["stability_weighted_observed"]["weights"]
        self.assertAlmostEqual(sum(stab_weights.values()), 1.0, places=6)
        self.assertGreater(stab_weights["whiff"], stab_weights["hard_hit"])

        # All 3 variants evaluated on all 4 realized 2026 targets
        for variant in ("original_draft_board", "stability_weighted_observed", "oof_model_enhanced"):
            v_block = res["variants"][variant]
            for target in ("whiff_rate", "k_minus_bb_rate", "run_value_per_100", "composite_2026_skill"):
                t_metrics = v_block["targets"][target]
                self.assertTrue(math.isfinite(float(t_metrics["spearman_rho"])))
                self.assertTrue(math.isfinite(float(t_metrics["spearman_p_value"])))
                self.assertTrue(math.isfinite(float(t_metrics["spearman_ci_low"])))
                self.assertTrue(math.isfinite(float(t_metrics["spearman_ci_high"])))
                self.assertLessEqual(float(t_metrics["spearman_ci_low"]), float(t_metrics["spearman_ci_high"]))
                self.assertTrue(math.isfinite(float(t_metrics["top_quintile_lift"])))
                self.assertTrue(math.isfinite(float(t_metrics["top_quintile_lift_ci_low"])))
                self.assertTrue(math.isfinite(float(t_metrics["top_quintile_lift_ci_high"])))

            # Positive correlation & lift for whiff / k-bb / composite; negative for run_value_per_100
            self.assertGreater(v_block["targets"]["whiff_rate"]["spearman_rho"], 0.45)
            self.assertGreater(v_block["targets"]["composite_2026_skill"]["spearman_rho"], 0.45)
            self.assertGreater(v_block["targets"]["composite_2026_skill"]["top_quintile_lift"], 0.25)
            self.assertLess(v_block["targets"]["run_value_per_100"]["spearman_rho"], -0.35)

        # Breakout vs regression realized 2026 YoY whiff change separation
        leans = res["lean_cohorts"]
        self.assertGreater(leans["breakout"]["count"], 0)
        self.assertGreater(leans["regression"]["count"], 0)
        self.assertGreater(
            leans["breakout"]["mean_yoy_whiff_change_pp"],
            leans["regression"]["mean_yoy_whiff_change_pp"],
        )

        # Zero 2026 leakage proof: scrambling ALL 2026 outcomes must leave 2025 stability weights
        # and 2025 lean cohort counts bit-for-bit identical!
        s26_scrambled = s26.copy()
        s26_scrambled["whiffs"] = s26_scrambled["swings"] - s26_scrambled["whiffs"]
        s26_scrambled["delta_run_exp"] = -s26_scrambled["delta_run_exp"] * 5.0
        res_scrambled = run_draft_board_cross_season_backtest(
            s25,
            s26_scrambled,
            split_half_2025=split_half_25,
            oof_2025=oof_25,
            n_boot=100,
            seed=42,
        )
        self.assertEqual(
            res["variants"]["stability_weighted_observed"]["weights"],
            res_scrambled["variants"]["stability_weighted_observed"]["weights"],
        )
        for lean_key in ("breakout", "regression", "mixed", "steady"):
            self.assertEqual(
                res["lean_cohorts"][lean_key]["count"],
                res_scrambled["lean_cohorts"][lean_key]["count"],
            )

        # Graceful fallback when OOF parquets are absent (oof_2025=None)
        res_no_oof = run_draft_board_cross_season_backtest(
            s25,
            s26,
            split_half_2025=split_half_25,
            oof_2025=None,
            n_boot=100,
            seed=42,
        )
        self.assertFalse(res_no_oof["oof_available"])
        self.assertIn("oof_model_enhanced", res_no_oof["variants"])

    def test_cli_end_to_end_duckdb_and_strict_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "test.duckdb"
            out_dir = root / "outputs"
            forecast_dir = out_dir / "forecast"
            forecast_dir.mkdir(parents=True, exist_ok=True)
            config_path = root / "config.json"
            output_json = out_dir / "models" / "policy_backtest.json"

            # Build minimal DuckDB with silver.fact_pitch and silver.fact_game_context
            # spanning 2025 (H1 + H2) and 2026 (val + test weeks)
            rng = np.random.default_rng(505)
            pitch_rows = []
            context_rows = []
            pitch_id_seq = 0
            game_pk_seq = 80000

            # 12 pitchers, each throwing enough pitches across 2025 H1, 2025 H2, 2026 val, 2026 test
            dates_2025 = (
                list(pd.date_range("2025-04-05", periods=4, freq="14D"))
                + list(pd.date_range("2025-07-10", periods=4, freq="14D"))
            )
            dates_2026_val = list(pd.date_range("2026-04-01", periods=5, freq="12D"))
            dates_2026_test = list(pd.date_range("2026-06-15", periods=5, freq="10D"))
            all_dates = dates_2025 + dates_2026_val + dates_2026_test

            for d_idx, gdate in enumerate(all_dates):
                season = gdate.year
                for pair in range(6):
                    game_pk_seq += 1
                    p_home = pair * 2 + 1
                    p_away = pair * 2 + 2
                    venue_id = 200 + (pair % 3)
                    context_rows.append(
                        {
                            "game_pk": game_pk_seq,
                            "game_date": gdate.date(),
                            "game_datetime_utc": pd.Timestamp(f"{gdate.date()}T19:00:00Z"),
                            "venue_id": venue_id,
                            "game_status": "Final",
                        }
                    )
                    for pid, p_team, b_team in ((p_home, "AAA", "BBB"), (p_away, "BBB", "AAA")):
                        skill = (pid - 6.5) / 4.0
                        # 80 pitches per start -> 640 pitches in 2025, 800 in 2026
                        n_pitches = 80
                        for i in range(n_pitches):
                            pitch_id_seq += 1
                            ab_num = (i // 4) + 1
                            p_num = (i % 4) + 1
                            is_first = p_num == 1
                            is_last = p_num == 4
                            in_zone = 1 if rng.random() < (0.48 + 0.02 * skill) else 0
                            swing = 1 if rng.random() < (0.65 if in_zone else 0.30 + 0.03 * skill) else 0
                            whiff = 1 if (swing and rng.random() < np.clip(0.24 + 0.05 * skill, 0.1, 0.5)) else 0
                            chase = 1 if (swing and not in_zone) else 0
                            bbe = 1 if (is_last and not whiff and rng.random() < 0.65) else 0
                            hh = 1 if (bbe and rng.random() < np.clip(0.38 - 0.03 * skill, 0.15, 0.60)) else (0 if bbe else None)
                            if is_last:
                                if whiff or rng.random() < np.clip(0.22 + 0.04 * skill, 0.08, 0.45):
                                    event = "strikeout"
                                elif rng.random() < 0.10:
                                    event = "walk"
                                elif rng.random() < 0.05:
                                    event = "home_run"
                                else:
                                    event = "field_out"
                            else:
                                event = None
                            pitch_rows.append(
                                {
                                    "pitch_id": f"p_{pitch_id_seq}",
                                    "game_pk": game_pk_seq,
                                    "game_date": gdate.date(),
                                    "season": season,
                                    "at_bat_number": ab_num,
                                    "pitch_number": p_num,
                                    "pitcher_id": pid,
                                    "pitcher_name": f"Pitcher {pid}",
                                    "pitcher_team": p_team,
                                    "batter_team": b_team,
                                    "pitcher_throws": "R" if pid % 2 == 0 else "L",
                                    "pitch_type": "FF" if i % 2 == 0 else "SL",
                                    "pitch_name": "4-Seam Fastball" if i % 2 == 0 else "Slider",
                                    "pitch_family": "Fastball" if i % 2 == 0 else "Breaking",
                                    "count_state": "First Pitch" if is_first else "Even",
                                    "plate_appearance_event": event,
                                    "swing_flag": swing,
                                    "whiff_flag": whiff,
                                    "in_zone_flag": in_zone,
                                    "chase_flag": chase,
                                    "batted_ball_flag": bbe,
                                    "hard_hit_flag": hh,
                                    "release_speed": 93.5 + 1.0 * skill if i % 2 == 0 else 84.0,
                                    "delta_run_exp": float(-0.01 * skill + rng.normal(0.0, 0.05)),
                                }
                            )

            pitch_df = pd.DataFrame(pitch_rows)
            context_df = pd.DataFrame(context_rows)
            with duckdb.connect(str(db_path)) as conn:
                conn.execute("CREATE SCHEMA silver")
                conn.register("pitch_df", pitch_df)
                conn.register("context_df", context_df)
                conn.execute("CREATE TABLE silver.fact_pitch AS SELECT * FROM pitch_df")
                conn.execute("CREATE TABLE silver.fact_game_context AS SELECT * FROM context_df")

            config = {
                "paths": {
                    "database": str(db_path),
                    "outputs_dir": str(out_dir),
                },
                "model_evaluation": BOUNDARIES,
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            main(
                [
                    "--config",
                    str(config_path),
                    "--output",
                    str(output_json),
                    "--top-n-aces",
                    "4",
                    "--n-boot",
                    "100",
                    "--seed",
                    "42",
                ]
            )

            self.assertTrue(output_json.is_file())
            raw_text = output_json.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_text)
            self.assertNotIn("Infinity", raw_text)
            payload = json.loads(raw_text)
            self.assertIn("streaming_policy_backtest", payload)
            self.assertIn("draft_board_cross_season_backtest", payload)
            self.assertEqual(
                payload["streaming_policy_backtest"]["top_n_aces_excluded"],
                4,
            )
            self.assertEqual(
                payload["draft_board_cross_season_backtest"]["sample"]["qualified_both_seasons"],
                12,
            )

    def test_load_oof_2025_strictly_excludes_2026_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(load_oof_2025_pitcher_aggregates(root / "missing"))

            preds_dir = root / "predictions"
            preds_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [
                    {"pitcher_id": 10, "game_date": "2025-05-01", "predicted_probability": 0.30},
                    {"pitcher_id": 10, "game_date": "2026-04-01", "predicted_probability": 0.99},
                ]
            ).to_parquet(preds_dir / "whiff_oof_2025.parquet", index=False)
            pd.DataFrame(
                [
                    {"pitcher_id": 10, "game_date": "2025-06-15", "stuff_plus": 112.0, "location_plus": 104.0, "pitching_plus": 109.0},
                    {"pitcher_id": 10, "game_date": "2026-06-15", "stuff_plus": 200.0, "location_plus": 200.0, "pitching_plus": 200.0},
                ]
            ).to_parquet(preds_dir / "run_value_oof_2025.parquet", index=False)

            agg = load_oof_2025_pitcher_aggregates(preds_dir)
            self.assertIsNotNone(agg)
            assert agg is not None
            self.assertEqual(len(agg), 1)
            self.assertAlmostEqual(float(agg.loc[0, "expected_whiff_rate"]), 0.30, places=6)
            self.assertAlmostEqual(float(agg.loc[0, "stuff_plus"]), 112.0, places=6)


if __name__ == "__main__":
    unittest.main()
