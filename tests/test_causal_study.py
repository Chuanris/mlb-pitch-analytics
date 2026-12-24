from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from notebooks import build_causal_study_notebook as causal_nb
from src.causal_study import (
    MATCHING_CONFOUNDERS,
    build_pitcher_panel,
    compute_e_value,
    estimate_did_and_aipw,
    match_pitcher_panel,
    run_causal_study_from_panel,
    run_refutation_suite,
)


def _make_synthetic_panel(
    *,
    n: int = 400,
    true_att_whiff: float = 0.030,
    true_att_rv: float = -0.60,
    velo_treatment_shift: float = 0.0,
    velo_effect_on_whiff: float = 0.015,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a confounded 2-period synthetic pitcher panel with known ATT."""
    rng = np.random.default_rng(seed)
    pitcher_ids = np.arange(1000, 1000 + n, dtype=int)

    is_starter = rng.binomial(1, 0.45, size=n).astype(float)
    pre_fastball_velocity = rng.normal(93.8 + 0.8 * (1 - is_starter), 2.1, size=n)
    pre_whiff_rate = np.clip(
        0.24 + 0.012 * (pre_fastball_velocity - 94.0) + rng.normal(0.0, 0.035, size=n),
        0.08,
        0.48,
    )
    pre_hard_hit_rate = np.clip(
        0.39 - 0.008 * (pre_fastball_velocity - 94.0) + rng.normal(0.0, 0.045, size=n),
        0.20,
        0.60,
    )
    pre_age = np.clip(rng.normal(28.5, 3.2, size=n), 21.0, 39.0)
    pre_pitches = np.round(
        np.clip(
            650 + 1350 * is_starter + rng.normal(0.0, 260.0, size=n),
            320.0,
            3200.0,
        )
    )

    # Strong confounding: treatment probability depends on baseline confounders
    prop_logit = (
        -0.45
        + 0.70 * is_starter
        + 0.35 * (pre_fastball_velocity - 94.0)
        - 10.0 * (pre_whiff_rate - 0.24)
        + 6.0 * (pre_hard_hit_rate - 0.39)
        - 0.12 * (pre_age - 28.5)
        + 0.0004 * (pre_pitches - 1200.0)
    )
    prop = 1.0 / (1.0 + np.exp(-prop_logit))
    treated = rng.binomial(1, np.clip(prop, 0.08, 0.92)).astype(int)

    # Concurrent velocity change (optional confounding channel)
    delta_velo = (
        rng.normal(0.0, 0.55, size=n)
        - 0.03 * (pre_age - 28.5)
        + velo_treatment_shift * treated
    )
    post_fastball_velocity = pre_fastball_velocity + delta_velo

    # Baseline trend depends on confounders (regression to mean + aging)
    baseline_whiff_trend = (
        0.004
        - 0.20 * (pre_whiff_rate - 0.24)
        - 0.0012 * (pre_age - 28.5)
        + 0.005 * is_starter
        + velo_effect_on_whiff * delta_velo
    )
    post_whiff_rate = np.clip(
        pre_whiff_rate
        + baseline_whiff_trend
        + true_att_whiff * treated
        + rng.normal(0.0, 0.018, size=n),
        0.05,
        0.60,
    )

    pre_run_value_per_100 = (
        -12.0 * (pre_whiff_rate - 0.24)
        + 10.0 * (pre_hard_hit_rate - 0.39)
        + rng.normal(0.0, 0.9, size=n)
    )
    baseline_rv_trend = (
        0.10
        - 0.25 * pre_run_value_per_100
        + 0.04 * (pre_age - 28.5)
        - 0.25 * delta_velo
    )
    post_run_value_per_100 = (
        pre_run_value_per_100
        + baseline_rv_trend
        + true_att_rv * treated
        + rng.normal(0.0, 0.55, size=n)
    )

    # Pre-period H1 -> H2 parallel trends (zero differential trend for treated)
    pre_h1_whiff_rate = np.clip(pre_whiff_rate - 0.003 + rng.normal(0.0, 0.015, size=n), 0.05, 0.60)
    pre_h2_whiff_rate = np.clip(pre_whiff_rate + 0.003 + rng.normal(0.0, 0.015, size=n), 0.05, 0.60)
    pre_h1_rv = pre_run_value_per_100 - 0.05 + rng.normal(0.0, 0.45, size=n)
    pre_h2_rv = pre_run_value_per_100 + 0.05 + rng.normal(0.0, 0.45, size=n)

    # Mid-2025 placebo split inside H1 (zero treatment effect)
    placebo_pre_whiff_rate = np.clip(pre_h1_whiff_rate - 0.002 + rng.normal(0.0, 0.015, size=n), 0.05, 0.60)
    placebo_post_whiff_rate = np.clip(pre_h1_whiff_rate + 0.002 + rng.normal(0.0, 0.015, size=n), 0.05, 0.60)
    placebo_pre_rv = pre_h1_rv - 0.03 + rng.normal(0.0, 0.45, size=n)
    placebo_post_rv = pre_h1_rv + 0.03 + rng.normal(0.0, 0.45, size=n)

    # Negative-control biomechanical outcomes (unaffected by pitch addition)
    pre_release_extension = rng.normal(6.35, 0.35, size=n)
    post_release_extension = pre_release_extension + 0.02 + rng.normal(0.0, 0.09, size=n)
    pre_fb_release_pos_z = rng.normal(5.85, 0.42, size=n)
    post_fb_release_pos_z = pre_fb_release_pos_z - 0.01 + rng.normal(0.0, 0.08, size=n)

    return pd.DataFrame(
        {
            "pitcher_id": pitcher_ids,
            "pitcher_name": [f"Pitcher {pid}" for pid in pitcher_ids],
            "treated": treated,
            "added_pitch_types": ["ST" if t else "" for t in treated],
            "primary_added_pitch": ["ST" if t else None for t in treated],
            "primary_added_usage_2026": [0.14 if t else 0.0 for t in treated],
            "is_starter": is_starter,
            "pre_pitches": pre_pitches,
            "post_pitches": np.round(np.clip(pre_pitches + rng.normal(0, 120, size=n), 320, 3200)),
            "pre_age": pre_age,
            "pre_fastball_velocity": pre_fastball_velocity,
            "post_fastball_velocity": post_fastball_velocity,
            "delta_fastball_velocity": delta_velo,
            "pre_whiff_rate": pre_whiff_rate,
            "post_whiff_rate": post_whiff_rate,
            "pre_hard_hit_rate": pre_hard_hit_rate,
            "post_hard_hit_rate": np.clip(pre_hard_hit_rate + rng.normal(0, 0.03, size=n), 0.15, 0.65),
            "pre_run_value_per_100": pre_run_value_per_100,
            "post_run_value_per_100": post_run_value_per_100,
            "pre_h1_whiff_rate": pre_h1_whiff_rate,
            "pre_h2_whiff_rate": pre_h2_whiff_rate,
            "pre_h1_run_value_per_100": pre_h1_rv,
            "pre_h2_run_value_per_100": pre_h2_rv,
            "placebo_pre_whiff_rate": placebo_pre_whiff_rate,
            "placebo_post_whiff_rate": placebo_post_whiff_rate,
            "placebo_pre_run_value_per_100": placebo_pre_rv,
            "placebo_post_run_value_per_100": placebo_post_rv,
            "pre_release_extension": pre_release_extension,
            "post_release_extension": post_release_extension,
            "pre_fb_release_pos_z": pre_fb_release_pos_z,
            "post_fb_release_pos_z": post_fb_release_pos_z,
        }
    )


def _make_pitch_level_fixture() -> pd.DataFrame:
    """Build minimal silver.fact_pitch-compatible pitch rows for panel construction tests."""
    rng = np.random.default_rng(123)
    rows: list[dict] = []

    def add_season_pitches(
        *,
        pitcher_id: int,
        pitcher_name: str,
        season: int,
        n_pitches: int,
        pitch_mix: dict[str, float],
        is_starter_game: bool,
        base_velo: float,
        whiff_prob: float,
        rv_mean: float,
        age: float,
    ) -> None:
        pitch_types = list(pitch_mix.keys())
        probs = np.array(list(pitch_mix.values()), dtype=float)
        probs = probs / probs.sum()
        # Distribute across 4 dates spanning Q1, Q2, H2 so sub-periods are populated
        dates = [
            f"{season}-04-15",
            f"{season}-06-05",
            f"{season}-07-20",
            f"{season}-08-25",
        ]
        counts = np.round(probs * n_pitches).astype(int)
        counts[0] += n_pitches - counts.sum()
        seq = []
        for pt, c in zip(pitch_types, counts):
            seq.extend([pt] * int(c))
        rng.shuffle(seq)
        for idx, pt in enumerate(seq):
            game_idx = idx % len(dates)
            game_pk = season * 10000 + pitcher_id * 10 + game_idx
            is_swing = int(((idx // len(dates)) + idx) % 2 == 0)
            is_whiff = int(is_swing and (rng.random() < whiff_prob))
            is_bb = int(is_swing and not is_whiff and (((idx // len(dates)) + idx) % 4 == 0))
            hh = int(rng.random() < 0.38) if is_bb else None
            family = "Fastball" if pt in ("FF", "SI", "FC") else ("Breaking" if pt in ("SL", "ST", "CU") else "Offspeed")
            # Starter pitches from at_bat_number=1; reliever enters at at_bat_number=20
            ab = (1 + (idx // 4)) if is_starter_game else (20 + (idx // 4))
            rows.append(
                {
                    "season": season,
                    "game_pk": game_pk,
                    "game_date": pd.Timestamp(dates[game_idx]).date(),
                    "at_bat_number": ab,
                    "pitch_number": 1 + (idx % 4),
                    "pitcher_id": pitcher_id,
                    "pitcher_name": pitcher_name,
                    "pitcher_team": "NYY",
                    "pitch_type": pt,
                    "pitch_family": family,
                    "whiff_flag": is_whiff,
                    "swing_flag": is_swing,
                    "hard_hit_flag": hh,
                    "batted_ball_flag": is_bb,
                    "release_speed": base_velo if family == "Fastball" else base_velo - 9.0,
                    "release_pos_z": 5.9,
                    "release_extension": 6.4,
                    "pitcher_age": age,
                    "delta_run_exp": rv_mean / 100.0,
                    "count_state": "First Pitch" if (idx % 4 == 0) else "Even",
                }
            )
            # If this pitcher is a reliever, add a starter pitch in the same game at ab=1
            if not is_starter_game and idx < len(dates):
                rows.append(
                    {
                        "season": season,
                        "game_pk": game_pk,
                        "game_date": pd.Timestamp(dates[game_idx]).date(),
                        "at_bat_number": 1,
                        "pitch_number": 1,
                        "pitcher_id": 99999,
                        "pitcher_name": "Opener Dummy",
                        "pitcher_team": "NYY",
                        "pitch_type": "FF",
                        "pitch_family": "Fastball",
                        "whiff_flag": 0,
                        "swing_flag": 1,
                        "hard_hit_flag": None,
                        "batted_ball_flag": 0,
                        "release_speed": 93.0,
                        "release_pos_z": 6.0,
                        "release_extension": 6.2,
                        "pitcher_age": 30.0,
                        "delta_run_exp": 0.0,
                        "count_state": "First Pitch",
                    }
                )

    # Pitcher 1: Qualified starter, TREATED (adds ST at 15% = 60 pitches in 2026; 0% in 2025)
    add_season_pitches(
        pitcher_id=1, pitcher_name="Treated Starter", season=2025, n_pitches=400,
        pitch_mix={"FF": 0.60, "SL": 0.25, "CH": 0.15}, is_starter_game=True,
        base_velo=95.0, whiff_prob=0.25, rv_mean=-0.5, age=27.0,
    )
    add_season_pitches(
        pitcher_id=1, pitcher_name="Treated Starter", season=2026, n_pitches=400,
        pitch_mix={"FF": 0.50, "SL": 0.20, "CH": 0.15, "ST": 0.15}, is_starter_game=True,
        base_velo=95.2, whiff_prob=0.30, rv_mean=-1.1, age=28.0,
    )

    # Pitcher 2: Qualified reliever, CONTROL (uses FS at 4% in 2025 -> 12% in 2026; fails usage_2025 < 0.02)
    add_season_pitches(
        pitcher_id=2, pitcher_name="Control Reliever", season=2025, n_pitches=360,
        pitch_mix={"FF": 0.60, "SL": 0.36, "FS": 0.04}, is_starter_game=False,
        base_velo=96.5, whiff_prob=0.31, rv_mean=-0.8, age=29.0,
    )
    add_season_pitches(
        pitcher_id=2, pitcher_name="Control Reliever", season=2026, n_pitches=360,
        pitch_mix={"FF": 0.55, "SL": 0.33, "FS": 0.12}, is_starter_game=False,
        base_velo=96.4, whiff_prob=0.30, rv_mean=-0.7, age=30.0,
    )

    # Pitcher 3: Qualified starter, CONTROL (adds CH at 10% of 320 = 32 pitches; fails >= 50 pitches)
    add_season_pitches(
        pitcher_id=3, pitcher_name="LowCount NewPitch Control", season=2025, n_pitches=320,
        pitch_mix={"FF": 0.65, "CU": 0.35}, is_starter_game=True,
        base_velo=92.5, whiff_prob=0.22, rv_mean=0.2, age=31.0,
    )
    add_season_pitches(
        pitcher_id=3, pitcher_name="LowCount NewPitch Control", season=2026, n_pitches=320,
        pitch_mix={"FF": 0.58, "CU": 0.32, "CH": 0.10}, is_starter_game=True,
        base_velo=92.4, whiff_prob=0.22, rv_mean=0.3, age=32.0,
    )

    # Pitcher 4: Unqualified (<300 pitches in 2026) -> must be excluded
    add_season_pitches(
        pitcher_id=4, pitcher_name="Unqualified Pitcher", season=2025, n_pitches=350,
        pitch_mix={"FF": 0.70, "SL": 0.30}, is_starter_game=True,
        base_velo=93.0, whiff_prob=0.20, rv_mean=0.1, age=26.0,
    )
    add_season_pitches(
        pitcher_id=4, pitcher_name="Unqualified Pitcher", season=2026, n_pitches=200,
        pitch_mix={"FF": 0.50, "SL": 0.30, "ST": 0.20}, is_starter_game=True,
        base_velo=93.0, whiff_prob=0.28, rv_mean=-0.5, age=27.0,
    )

    return pd.DataFrame(rows)


class CausalStudyTests(unittest.TestCase):
    def test_did_and_aipw_recover_known_synthetic_treatment_effect(self):
        panel = _make_synthetic_panel(
            n=420,
            true_att_whiff=0.030,
            true_att_rv=-0.60,
            velo_treatment_shift=0.0,
            seed=42,
        )
        matched = match_pitcher_panel(panel, seed=42)
        balance = matched["covariate_balance"]

        # Pre-match panel has real confounding; matching must sharply reduce max |SMD|
        self.assertGreater(balance["max_abs_smd_before"], 0.20)
        self.assertLess(balance["max_abs_smd_after"], balance["max_abs_smd_before"])
        self.assertLess(balance["max_abs_smd_after"], 0.15)

        estimates = estimate_did_and_aipw(
            matched["matched_panel"],
            common_support_panel=matched["common_support_panel"],
            seed=42,
        )

        # Primary whiff_rate outcome: both DiD and AIPW recover +0.030 within tolerance
        did_whiff = estimates["whiff_rate"]["did"]
        did_velo_whiff = estimates["whiff_rate"]["did_velocity_controlled"]
        aipw_whiff = estimates["whiff_rate"]["aipw"]

        for label, est in (
            ("DiD", did_whiff),
            ("DiD+Velo", did_velo_whiff),
            ("AIPW", aipw_whiff),
        ):
            self.assertAlmostEqual(est["att"], 0.030, delta=0.012, msg=f"{label} failed ATT recovery")
            self.assertLess(est["p_value"], 0.05, msg=f"{label} should detect +0.030 ATT")
            self.assertLessEqual(est["ci_low"], 0.030 + 0.008)
            self.assertGreaterEqual(est["ci_high"], 0.030 - 0.008)
            self.assertGreater(est["se"], 0.0)

        # Secondary run_value_per_100 outcome: recovers negative (run-preventing) ATT around -0.60
        did_rv = estimates["run_value_per_100"]["did"]
        aipw_rv = estimates["run_value_per_100"]["aipw"]
        self.assertAlmostEqual(did_rv["att"], -0.60, delta=0.25)
        self.assertAlmostEqual(aipw_rv["att"], -0.60, delta=0.25)

        # Velocity-controlled DiD isolates arsenal addition when treated also gain +1.0 mph velocity
        velo_confounded = _make_synthetic_panel(
            n=420,
            true_att_whiff=0.030,
            true_att_rv=-0.60,
            velo_treatment_shift=1.2,
            velo_effect_on_whiff=0.020,
            seed=77,
        )
        matched_v = match_pitcher_panel(velo_confounded, seed=77)
        est_v = estimate_did_and_aipw(
            matched_v["matched_panel"],
            common_support_panel=matched_v["common_support_panel"],
            seed=77,
        )
        # Uncontrolled DiD absorbs +1.2 * 0.020 = +0.024 extra -> ~0.054; velocity-controlled stays near 0.030
        self.assertGreater(
            est_v["whiff_rate"]["did"]["att"],
            est_v["whiff_rate"]["did_velocity_controlled"]["att"] + 0.012,
        )
        self.assertAlmostEqual(
            est_v["whiff_rate"]["did_velocity_controlled"]["att"],
            0.030,
            delta=0.012,
        )

    def test_refutation_suite_returns_null_on_placebo_and_negative_control(self):
        panel = _make_synthetic_panel(
            n=400,
            true_att_whiff=0.030,
            true_att_rv=-0.60,
            seed=19,
        )
        matched = match_pitcher_panel(panel, seed=19)
        estimates = estimate_did_and_aipw(
            matched["matched_panel"],
            common_support_panel=matched["common_support_panel"],
            seed=19,
        )
        refutations = run_refutation_suite(matched["matched_panel"], estimates)

        # Pre-trend parallel trends check (2025 H1 -> H2) should be non-significant
        pre_whiff = refutations["pre_trend"]["whiff_rate"]
        self.assertGreater(pre_whiff["p_value"], 0.05)
        self.assertTrue(pre_whiff["passed"])

        # Mid-2025 placebo treatment date should be non-significant
        placebo_whiff = refutations["placebo_date"]["whiff_rate"]
        self.assertGreater(placebo_whiff["p_value"], 0.05)
        self.assertTrue(placebo_whiff["passed"])

        # Negative-control kinematic outcomes should be non-significant
        neg_ext = refutations["negative_control"]["release_extension"]
        neg_posz = refutations["negative_control"]["fb_release_pos_z"]
        self.assertGreater(neg_ext["p_value"], 0.05)
        self.assertTrue(neg_ext["passed"])
        self.assertGreater(neg_posz["p_value"], 0.05)
        self.assertTrue(neg_posz["passed"])

        # E-value sensitivity bounds must be >= 1.0, point >= ci >= 1.0
        sens_whiff = refutations["sensitivity"]["whiff_rate"]
        self.assertGreaterEqual(sens_whiff["e_value_point"], 1.0)
        self.assertGreaterEqual(sens_whiff["e_value_ci"], 1.0)
        self.assertGreaterEqual(sens_whiff["e_value_point"], sens_whiff["e_value_ci"])
        self.assertGreater(sens_whiff["e_value_point"], 1.1)

        # Direct E-value unit check: CI crossing zero must yield e_value_ci == 1.0
        null_ev = compute_e_value(estimate=0.005, ci_low=-0.010, ci_high=0.020, outcome_sd=0.04)
        self.assertGreaterEqual(null_ev["e_value_point"], 1.0)
        self.assertEqual(null_ev["e_value_ci"], 1.0)

    def test_balance_and_common_support_drop_unmatched_outliers(self):
        base = _make_synthetic_panel(n=260, true_att_whiff=0.025, seed=99)

        # Inject extreme treated outliers & extreme control outliers outside common support
        n_out = 10
        treated_outliers = base.iloc[:n_out].copy()
        treated_outliers["pitcher_id"] = np.arange(9000, 9000 + n_out)
        treated_outliers["treated"] = 1
        treated_outliers["is_starter"] = 1.0
        treated_outliers["pre_fastball_velocity"] = 112.0
        treated_outliers["pre_whiff_rate"] = 0.04
        treated_outliers["pre_hard_hit_rate"] = 0.72
        treated_outliers["pre_age"] = 45.0
        treated_outliers["pre_pitches"] = 4800.0

        control_outliers = base.iloc[:n_out].copy()
        control_outliers["pitcher_id"] = np.arange(9500, 9500 + n_out)
        control_outliers["treated"] = 0
        control_outliers["is_starter"] = 0.0
        control_outliers["pre_fastball_velocity"] = 74.0
        control_outliers["pre_whiff_rate"] = 0.55
        control_outliers["pre_hard_hit_rate"] = 0.12
        control_outliers["pre_age"] = 18.0
        control_outliers["pre_pitches"] = 301.0

        panel_with_outliers = pd.concat(
            [base, treated_outliers, control_outliers], ignore_index=True
        )
        matched = match_pitcher_panel(panel_with_outliers, seed=99)
        counts = matched["sample_counts"]

        self.assertGreater(counts["dropped_out_of_support_treated"], 0)
        self.assertGreater(counts["dropped_out_of_support_control"], 0)

        matched_ids = set(matched["matched_panel"]["pitcher_id"].astype(int))
        for pid in range(9000, 9000 + n_out):
            self.assertNotIn(pid, matched_ids)
        for pid in range(9500, 9500 + n_out):
            self.assertNotIn(pid, matched_ids)

        # Exact accounting reconciliation
        self.assertEqual(
            counts["treated_before"],
            counts["treated_in_support"] + counts["dropped_out_of_support_treated"],
        )
        self.assertEqual(
            counts["control_before"],
            counts["control_in_support"] + counts["dropped_out_of_support_control"],
        )
        self.assertEqual(
            counts["treated_in_support"],
            counts["matched_treated"] + counts["dropped_caliper_treated"],
        )
        self.assertEqual(counts["matched_treated"], counts["matched_control"])

        # Balance improves markedly
        bal = matched["covariate_balance"]
        self.assertLess(bal["max_abs_smd_after"], bal["max_abs_smd_before"])
        self.assertEqual(len(bal["features"]), len(MATCHING_CONFOUNDERS))

    def test_build_pitcher_panel_from_pitches_identifies_treatment_and_subperiods(self):
        pitches = _make_pitch_level_fixture()
        panel = build_pitcher_panel(pitches)

        # Only pitchers 1, 2, 3 qualify (>= 300 pitches in both 2025 & 2026); pitcher 4 & dummy excluded
        self.assertEqual(sorted(panel["pitcher_id"].astype(int).tolist()), [1, 2, 3])

        by_id = panel.set_index("pitcher_id")
        self.assertEqual(int(by_id.loc[1, "treated"]), 1)
        self.assertEqual(by_id.loc[1, "primary_added_pitch"], "ST")
        self.assertEqual(int(by_id.loc[1, "is_starter"]), 1)

        self.assertEqual(int(by_id.loc[2, "treated"]), 0)
        self.assertEqual(int(by_id.loc[2, "is_starter"]), 0)

        self.assertEqual(int(by_id.loc[3, "treated"]), 0)
        self.assertEqual(int(by_id.loc[3, "is_starter"]), 1)

        # Sub-period and negative-control columns populated cleanly
        for col in (
            "pre_whiff_rate",
            "post_whiff_rate",
            "pre_run_value_per_100",
            "post_run_value_per_100",
            "pre_h1_whiff_rate",
            "pre_h2_whiff_rate",
            "placebo_pre_whiff_rate",
            "placebo_post_whiff_rate",
            "pre_release_extension",
            "post_release_extension",
            "pre_fb_release_pos_z",
            "post_fb_release_pos_z",
        ):
            self.assertIn(col, panel.columns)
            self.assertFalse(panel[col].isna().any(), f"Unexpected NaN in {col}")

    def test_causal_study_strict_json_and_dynamic_notebook_builder(self):
        panel_sig = _make_synthetic_panel(n=340, true_att_whiff=0.032, true_att_rv=-0.65, seed=11)
        panel_null = _make_synthetic_panel(n=340, true_att_whiff=0.000, true_att_rv=0.00, seed=22)

        study_sig = run_causal_study_from_panel(panel_sig, seed=11)
        study_null = run_causal_study_from_panel(panel_null, seed=22)

        # Strict JSON serialization (no NaN / Inf)
        serialized_sig = json.dumps(study_sig, allow_nan=False)
        serialized_null = json.dumps(study_null, allow_nan=False)
        self.assertTrue(len(serialized_sig) > 200)
        self.assertTrue(len(serialized_null) > 200)

        # Honest interpretation distinguishes significant vs null studies
        self.assertEqual(study_sig["interpretation"]["whiff_rate_verdict"], "statistically_significant")
        self.assertEqual(study_null["interpretation"]["whiff_rate_verdict"], "indistinguishable_from_null")

        # Dynamic TL;DR rendering and notebook generation via CLI
        tldr_sig = causal_nb.render_causal_tldr(study_sig)
        tldr_null = causal_nb.render_causal_tldr(study_null)
        self.assertNotEqual(tldr_sig, tldr_null)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sig_json = tmp_dir / "study_sig.json"
            null_json = tmp_dir / "study_null.json"
            sig_nb_path = tmp_dir / "causal_sig.ipynb"
            null_nb_path = tmp_dir / "causal_null.ipynb"

            sig_json.write_text(serialized_sig, encoding="utf-8")
            null_json.write_text(serialized_null, encoding="utf-8")

            causal_nb.main(["--input", str(sig_json), "--output", str(sig_nb_path)])
            causal_nb.main(["--input", str(null_json), "--output", str(null_nb_path)])

            nb_sig = json.loads(sig_nb_path.read_text(encoding="utf-8"))
            nb_null = json.loads(null_nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb_sig["nbformat"], 4)
            self.assertEqual(nb_null["nbformat"], 4)

            first_sig = "".join(nb_sig["cells"][0]["source"])
            first_null = "".join(nb_null["cells"][0]["source"])

            # Verify live numbers appear dynamically in TL;DR
            did_att_sig = study_sig["estimators"]["whiff_rate"]["did"]["att"]
            aipw_att_sig = study_sig["estimators"]["whiff_rate"]["aipw"]["att"]
            smd_after_sig = study_sig["covariate_balance"]["max_abs_smd_after"]
            ev_sig = study_sig["refutations"]["sensitivity"]["whiff_rate"]["e_value_point"]

            self.assertIn(f"{did_att_sig:+.4f}", first_sig)
            self.assertIn(f"{aipw_att_sig:+.4f}", first_sig)
            self.assertIn(f"{smd_after_sig:.3f}", first_sig)
            self.assertIn(f"{ev_sig:.2f}", first_sig)
            self.assertIn(str(study_sig["sample_counts"]["matched_treated"]), first_sig)
            self.assertNotEqual(first_sig, first_null)


if __name__ == "__main__":
    unittest.main()
