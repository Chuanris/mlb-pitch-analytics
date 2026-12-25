from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import duckdb
import joblib
import numpy as np
import pandas as pd

from src.artifact_lineage import DEPENDENCIES, PATTERNS, digest
from src.build_fantasy_hitters import stats_url
from src.model_release import FEATURE_FILES, publish_release
from src.train_hitter_process_model import (
    BAT_TRACKING_FEATURES,
    PITCH_CONTEXT_FEATURES,
    POWER_FORBIDDEN_SAME_PITCH_COLUMNS,
    assert_power_feature_contract,
    compute_hitter_process_features_as_of,
    load_batter_name_map,
    load_hitter_process_artifacts,
    to_hitter_plus_index,
    train_hitter_process,
)


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _assert_all_finite(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            _assert_all_finite(value, f"{path}[{idx}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj!r}")


def _make_synthetic_hitter_process_frame(seed: int = 2026) -> pd.DataFrame:
    """Create a synthetic 2025-2026 gold.training_hitter_process DataFrame.

    Includes 12 regular batters (some >= 200 pitches in 2026, some 60-180 pitches,
    one switch-hitter, one SFG team alias) plus 1 small-sample degenerate batter
    with constant/missing Bat Tracking values.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    # Batter latent skills: higher skill -> better decisions, contact, bat speed, pull air.
    n_batters = 13
    batter_ids = [700001 + i for i in range(n_batters)]
    batter_skill = np.linspace(-1.0, 1.0, n_batters)
    batter_teams = [
        "SFG" if i == 0 else ("ARI" if i == 1 else ("NYY" if i % 2 == 0 else "LAD"))
        for i in range(n_batters)
    ]

    # Split windows: 2025 H1, 2025 H2, 2026 val, 2026 test, 2026 post-test (through Sep 22).
    # Keep total rows compact (~3,600) so training completes in a few seconds while
    # hitting production leaderboard thresholds (>= 50 and >= 200 pitches in 2026).
    split_specs = [
        ("2025-04-01", "2025-06-28", 2025, 1100, 10000),
        ("2025-07-02", "2025-09-20", 2025, 1100, 20000),
        ("2026-03-26", "2026-06-10", 2026, 900, 30000),
        ("2026-06-15", "2026-09-01", 2026, 900, 40000),
        ("2026-09-05", "2026-09-22", 2026, 220, 50000),
    ]

    # Batter pitch weights: batters 0..5 get high volume (>=200 pitches in 2026),
    # batters 6..10 get medium volume (70..160 pitches in 2026), batter 11 gets ~25,
    # batter 12 is degenerate constant-feature/NaN batter with ~65 pitches in 2026.
    batter_weights = np.array(
        [0.12, 0.12, 0.11, 0.11, 0.11, 0.11, 0.055, 0.055, 0.055, 0.055, 0.055, 0.012, 0.033],
        dtype=float,
    )
    batter_weights /= batter_weights.sum()

    pitch_id = 1
    for start, end, season, n_rows, game_base in split_specs:
        dates = pd.date_range(start, end, periods=n_rows)
        chosen_batters = rng.choice(n_batters, size=n_rows, p=batter_weights)
        for i in range(n_rows):
            b_idx = int(chosen_batters[i])
            batter_id = batter_ids[b_idx]
            skill = float(batter_skill[b_idx])
            is_degenerate = b_idx == (n_batters - 1)

            pitch_type = "FF" if i % 2 == 0 else "SL"
            pitch_family = "fastball" if pitch_type == "FF" else "breaking"
            release_speed = float(rng.normal(95.0 if pitch_type == "FF" else 85.0, 2.0))
            pfx_x = float(rng.normal(0.5, 0.4))
            vert_mov = float(rng.normal(1.2 if pitch_type == "FF" else 0.0, 0.4))
            extension = float(rng.normal(6.4, 0.3))
            arm_angle = float(rng.normal(38.0, 6.0)) if i % 8 != 0 else np.nan
            plate_x_rel = float(rng.normal(0.0, 0.75))
            norm_z = float(rng.normal(0.5, 0.35))
            dist_edge = float(abs(plate_x_rel) + abs(norm_z - 0.5))
            in_zone = int(dist_edge < 0.85)
            balls = int(i % 4)
            strikes = int(i % 3)
            pitcher_throws = "R" if (i % 5) < 3 else "L"
            if b_idx == 1:
                # Switch hitter: bats L vs RHP, R vs LHP
                batter_stand = "L" if pitcher_throws == "R" else "R"
            else:
                batter_stand = "R" if b_idx % 2 == 0 else "L"
            same_hand = int(batter_stand == pitcher_throws)

            # Good batters swing more in zone and chase less out of zone.
            swing_logit = (
                1.2 * in_zone
                - 1.4 * dist_edge
                + 0.35 * strikes
                + 0.45 * skill * (1.0 if in_zone else -1.0)
            )
            p_swing_true = 1.0 / (1.0 + math.exp(-swing_logit))
            swing_flag = int(rng.random() < p_swing_true)
            chase_flag = int(swing_flag == 1 and in_zone == 0)

            if swing_flag == 1:
                if is_degenerate:
                    bat_speed = np.nan
                    swing_length = np.nan
                    attack_angle = np.nan
                    attack_direction = np.nan
                    swing_path_tilt = np.nan
                    fast_swing_flag = np.nan
                else:
                    bat_speed = float(rng.normal(72.0 + 3.0 * skill, 2.5))
                    swing_length = float(rng.normal(7.2 - 0.25 * skill, 0.4))
                    attack_angle = float(rng.normal(10.0 + 2.0 * skill, 4.0))
                    attack_direction = float(rng.normal(0.0 + 3.0 * skill, 5.0))
                    swing_path_tilt = float(rng.normal(31.0, 3.0))
                    fast_swing_flag = float(bat_speed >= 75.0)

                contact_logit = (
                    1.1
                    - 0.6 * dist_edge
                    - 0.04 * (release_speed - 92.0)
                    + 0.5 * skill
                    - (0.15 * ((swing_length - 7.2) if not np.isnan(swing_length) else 0.0))
                )
                p_contact_true = 1.0 / (1.0 + math.exp(-contact_logit))
                contact_flag = int(rng.random() < p_contact_true)
                whiff_flag = 1 - contact_flag
                batted_ball_flag = int(contact_flag == 1 and rng.random() < 0.55)
            else:
                bat_speed = np.nan
                swing_length = np.nan
                attack_angle = np.nan
                attack_direction = np.nan
                swing_path_tilt = np.nan
                fast_swing_flag = np.nan
                whiff_flag = np.nan
                batted_ball_flag = 0

            prior_pull_air = (
                np.nan if is_degenerate else float(np.clip(0.18 + 0.08 * skill + rng.normal(0, 0.03), 0.02, 0.5))
            )
            prior_sq_up = (
                np.nan if is_degenerate else float(np.clip(0.28 + 0.07 * skill + rng.normal(0, 0.03), 0.05, 0.65))
            )
            prior_xwoba = (
                np.nan if is_degenerate else float(np.clip(0.36 + 0.06 * skill + rng.normal(0, 0.03), 0.15, 0.65))
            )
            prior_contact = (
                np.nan if is_degenerate else float(np.clip(0.75 + 0.06 * skill + rng.normal(0, 0.02), 0.45, 0.95))
            )
            prior_chase = (
                np.nan if is_degenerate else float(np.clip(0.28 - 0.06 * skill + rng.normal(0, 0.02), 0.10, 0.50))
            )

            if batted_ball_flag == 1:
                bs_eff = 72.0 if np.isnan(bat_speed) else bat_speed
                pa_eff = 0.18 if np.isnan(prior_pull_air) else prior_pull_air
                est_woba = float(
                    np.clip(
                        0.32
                        + 0.028 * (bs_eff - 72.0)
                        + 0.55 * (pa_eff - 0.18)
                        - 0.04 * dist_edge
                        + rng.normal(0.0, 0.12),
                        0.0,
                        2.0,
                    )
                )
                hr_logit = -2.4 + 0.22 * (bs_eff - 72.0) + 3.5 * (pa_eff - 0.18)
                hr_prob = 1.0 / (1.0 + math.exp(-hr_logit))
                home_run_flag = int(rng.random() < hr_prob)
                pull_air_flag = int(rng.random() < pa_eff)
                squared_up_flag = int(rng.random() < (0.28 if np.isnan(prior_sq_up) else prior_sq_up))
                blast_flag = int(squared_up_flag == 1 and fast_swing_flag == 1.0)
                launch_speed = float(np.clip(88.0 + 1.1 * (bs_eff - 72.0) + rng.normal(0, 6.0), 55.0, 118.0))
                launch_angle = float(rng.normal(15.0 + 4.0 * skill, 18.0))
                spray_rel = float(rng.normal(18.0 if pull_air_flag else -5.0, 15.0))
                woba_denom = 1.0
                woba_value = 2.0 if home_run_flag == 1 else float(np.clip(est_woba + rng.normal(0, 0.15), 0.0, 1.6))
                plate_event = "home_run" if home_run_flag == 1 else ("single" if woba_value > 0.6 else "field_out")
            else:
                est_woba = np.nan
                home_run_flag = np.nan
                pull_air_flag = np.nan
                squared_up_flag = np.nan
                blast_flag = np.nan
                launch_speed = np.nan
                launch_angle = np.nan
                spray_rel = np.nan
                # Make ~25% of non-BBE pitches terminal PAs (walks or strikeouts)
                if swing_flag == 0 and balls == 3:
                    woba_denom = 1.0
                    woba_value = 0.69
                    plate_event = "walk"
                elif swing_flag == 1 and whiff_flag == 1 and strikes == 2:
                    woba_denom = 1.0
                    woba_value = 0.0
                    plate_event = "strikeout"
                else:
                    woba_denom = 0.0
                    woba_value = np.nan
                    plate_event = None

            # Expected run value: swinging in-zone is positive, chasing out-of-zone is negative.
            if swing_flag == 1:
                delta_run_exp = float(
                    0.06 * in_zone
                    - 0.09 * dist_edge
                    + 0.03 * skill
                    + (0.08 * (est_woba - 0.35) if not np.isnan(est_woba) else -0.02)
                    + rng.normal(0.0, 0.06)
                )
            else:
                delta_run_exp = float(
                    -0.05 * in_zone
                    + 0.04 * dist_edge
                    + 0.01 * (balls - strikes)
                    + rng.normal(0.0, 0.04)
                )

            rows.append(
                {
                    "pitch_id": pitch_id,
                    "game_pk": game_base + (i // 20),
                    "game_date": dates[i].date(),
                    "season": season,
                    "at_bat_number": (i // 3) + 1,
                    "pitch_number": (i % 3) + 1,
                    "pitcher_id": 600001 + (i % 10),
                    "batter_id": batter_id,
                    "pitcher_team": "LAD" if i % 2 == 0 else "NYY",
                    "batter_team": batter_teams[b_idx],
                    "pitch_type": pitch_type,
                    "pitch_family": pitch_family,
                    "release_speed": release_speed,
                    "horizontal_movement": pfx_x,
                    "vertical_movement": vert_mov,
                    "pfx_x_arm_side": pfx_x,
                    "release_extension": extension,
                    "arm_angle": arm_angle,
                    "plate_x": plate_x_rel,
                    "plate_z": 2.5 + norm_z,
                    "plate_x_batter_rel": plate_x_rel,
                    "normalized_plate_z": norm_z,
                    "dist_from_zone_edge": dist_edge,
                    "balls": float(balls),
                    "strikes": float(strikes),
                    "count_state": f"{balls}-{strikes}",
                    "batter_stand": batter_stand,
                    "pitcher_throws": pitcher_throws,
                    "same_hand_flag": float(same_hand),
                    "batter_age": 27.0,
                    "times_through_order": 1.0,
                    "in_zone_flag": float(in_zone),
                    "plate_appearance_event": plate_event,
                    "swing_flag": float(swing_flag),
                    "whiff_flag": float(whiff_flag) if not np.isnan(whiff_flag) else np.nan,
                    "chase_flag": float(chase_flag),
                    "batted_ball_flag": float(batted_ball_flag),
                    "hard_hit_flag": float(launch_speed >= 95.0) if not np.isnan(launch_speed) else np.nan,
                    "bat_speed": bat_speed,
                    "swing_length": swing_length,
                    "attack_angle": attack_angle,
                    "attack_direction": attack_direction,
                    "swing_path_tilt": swing_path_tilt,
                    "fast_swing_flag": fast_swing_flag,
                    "spray_angle_deg": spray_rel,
                    "spray_angle_batter_rel": spray_rel,
                    "pull_air_flag": float(pull_air_flag) if not np.isnan(pull_air_flag) else np.nan,
                    "squared_up_flag": float(squared_up_flag) if not np.isnan(squared_up_flag) else np.nan,
                    "blast_flag": float(blast_flag) if not np.isnan(blast_flag) else np.nan,
                    "launch_speed": launch_speed,
                    "launch_angle": launch_angle,
                    "estimated_woba": est_woba,
                    "woba_value": woba_value,
                    "woba_denom": woba_denom,
                    "home_run_flag": float(home_run_flag) if not np.isnan(home_run_flag) else np.nan,
                    "delta_run_exp": delta_run_exp,
                    "batter_swings_prior_100": 0.0 if is_degenerate else float(50 + (i % 50)),
                    "batter_bat_speed_prior_100": np.nan if is_degenerate else float(72.0 + 3.0 * skill),
                    "batter_swing_length_prior_100": np.nan if is_degenerate else float(7.2 - 0.25 * skill),
                    "batter_attack_angle_prior_100": np.nan if is_degenerate else float(10.0 + 2.0 * skill),
                    "batter_fast_swing_rate_prior_100": np.nan if is_degenerate else float(0.25 + 0.1 * skill),
                    "batter_contact_rate_prior_100": prior_contact,
                    "batter_chase_rate_prior_100": prior_chase,
                    "batter_bbe_prior_100": 0.0 if is_degenerate else float(25 + (i % 50)),
                    "batter_pull_air_rate_prior_100": prior_pull_air,
                    "batter_squared_up_rate_prior_100": prior_sq_up,
                    "batter_xwoba_prior_100": prior_xwoba,
                }
            )
            pitch_id += 1
    return pd.DataFrame(rows)


class HitterProcessModelTests(unittest.TestCase):
    def test_assert_power_feature_contract_rejects_same_pitch_post_contact_columns(self):
        valid_features = (
            list(PITCH_CONTEXT_FEATURES)
            + list(BAT_TRACKING_FEATURES)
            + [
                "batter_xwoba_prior_100",
                "batter_bbe_prior_100",
                "batter_pull_air_rate_prior_100",
                "batter_squared_up_rate_prior_100",
            ]
        )
        assert_power_feature_contract(valid_features)

        for forbidden in (
            "pull_air_flag",
            "spray_angle_batter_rel",
            "spray_angle_deg",
            "launch_angle",
            "launch_speed",
            "hc_x",
            "hc_y",
            "woba_value",
            "woba_denom",
            "squared_up_flag",
            "blast_flag",
            "estimated_woba",
            "home_run_flag",
            "delta_run_exp",
            "plate_appearance_event",
            "pitch_description",
        ):
            self.assertIn(forbidden, POWER_FORBIDDEN_SAME_PITCH_COLUMNS)
            with self.subTest(forbidden=forbidden):
                with self.assertRaises(ValueError):
                    assert_power_feature_contract(valid_features + [forbidden])

        with self.assertRaises(ValueError):
            assert_power_feature_contract(valid_features + ["bat_speed"])

    def test_load_batter_name_map_reads_cache_and_falls_back_offline(self):
        cutoff = date(2026, 9, 22)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cache_dir = out_dir / "hitters" / "cache"
            cache_dir.mkdir(parents=True)

            # 1) Exact stats_url cache hit without network calls
            url = stats_url(date(2026, 1, 1), cutoff)
            url_hash = hashlib.sha256(url.encode()).hexdigest()
            payload = {
                "stats": [
                    {
                        "totalSplits": 2,
                        "splits": [
                            {
                                "player": {"id": 592450, "fullName": "Aaron Judge"},
                                "position": {"abbreviation": "CF"},
                                "stat": {
                                    "plateAppearances": 100,
                                    "atBats": 80,
                                    "hits": 25,
                                    "runs": 20,
                                    "homeRuns": 10,
                                    "rbi": 22,
                                    "stolenBases": 1,
                                    "caughtStealing": 0,
                                    "baseOnBalls": 18,
                                    "strikeOuts": 25,
                                    "gamesPlayed": 25,
                                },
                            },
                            {
                                "player": {"id": 660271, "fullName": "Shohei Ohtani"},
                                "position": {"abbreviation": "DH"},
                                "stat": {
                                    "plateAppearances": 100,
                                    "atBats": 85,
                                    "hits": 28,
                                    "runs": 21,
                                    "homeRuns": 9,
                                    "rbi": 20,
                                    "stolenBases": 5,
                                    "caughtStealing": 1,
                                    "baseOnBalls": 15,
                                    "strikeOuts": 24,
                                    "gamesPlayed": 25,
                                },
                            },
                        ],
                    }
                ]
            }
            (cache_dir / f"{url_hash}.json").write_text(
                json.dumps({"url": url, "fetched_at_utc": "2026-09-22T00:00:00Z", "payload": payload}),
                encoding="utf-8",
            )
            (out_dir / "hitters" / "radar.json").write_text(
                json.dumps([{"batter_id": 665742, "batter_name": "Juan Soto"}]),
                encoding="utf-8",
            )

            with patch(
                "src.train_hitter_process_model.fetch_json",
                side_effect=AssertionError("Network call must not happen when cached"),
            ):
                names = load_batter_name_map(out_dir, 2026, cutoff, offline=False)

            self.assertEqual(names[592450], "Aaron Judge")
            self.assertEqual(names[660271], "Shohei Ohtani")
            self.assertEqual(names[665742], "Juan Soto")
            self.assertEqual(names[999999], "Batter 999999")

        # 2) Offline + completely empty cache falls back cleanly without network
        with tempfile.TemporaryDirectory() as empty_tmp:
            empty_out = Path(empty_tmp)
            with patch(
                "src.train_hitter_process_model.fetch_json",
                side_effect=AssertionError("Network call must not happen offline"),
            ):
                empty_names = load_batter_name_map(empty_out, 2026, cutoff, offline=True)
            self.assertEqual(empty_names[777123], "Batter 777123")

    def test_degenerate_zero_variance_plus_calibration_returns_100(self):
        scores = np.array([0.05, 0.05, 0.05], dtype=float)
        result = to_hitter_plus_index(scores, ref_mean=0.05, ref_std=0.0)
        self.assertTrue(np.all(np.isfinite(result)))
        np.testing.assert_allclose(result, np.full(3, 100.0))

        result_tiny = to_hitter_plus_index(scores, ref_mean=0.05, ref_std=1e-15)
        np.testing.assert_allclose(result_tiny, np.full(3, 100.0))

    def test_end_to_end_synthetic_training_produces_finite_manifest_and_leaderboard(self):
        frame = _make_synthetic_hitter_process_frame()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "hitter_process.duckdb"
            out_dir = root / "outputs"
            cfg_path = root / "config.json"

            with duckdb.connect(str(db_path)) as con:
                con.execute("CREATE SCHEMA gold")
                con.register("src_frame", frame)
                con.execute("CREATE TABLE gold.training_hitter_process AS SELECT * FROM src_frame")

            cfg_path.write_text(
                json.dumps(
                    {
                        "paths": {
                            "database": str(db_path),
                            "outputs_dir": str(out_dir),
                        },
                        "model_evaluation": {
                            "train_end": "2025-09-28",
                            "validation_start": "2026-03-25",
                            "test_start": "2026-06-13",
                            "test_end": "2026-09-03",
                        },
                    }
                ),
                encoding="utf-8",
            )

            manifest = train_hitter_process(str(cfg_path), n_boot=20, offline=True)

            model_dir = out_dir / "models"
            pred_dir = out_dir / "predictions"
            manifest_path = model_dir / "hitter_process_manifest.json"
            decision_path = model_dir / "hitter_decision_models.joblib"
            contact_path = model_dir / "hitter_contact_model.joblib"
            power_path = model_dir / "hitter_power_model.joblib"
            leaderboard_path = pred_dir / "hitter_process_leaderboard.csv"

            for artifact in (manifest_path, decision_path, contact_path, power_path, leaderboard_path):
                self.assertTrue(artifact.is_file(), f"Missing expected artifact: {artifact}")

            loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            _assert_all_finite(loaded_manifest)
            for key in (
                "decision",
                "contact_ablation",
                "power_ablation",
                "hr_ablation",
                "process_plus_weights",
                "cross_season_validation",
                "leaderboard_window",
            ):
                self.assertIn(key, loaded_manifest)
                self.assertIn(key, manifest)

            self.assertEqual(loaded_manifest["leaderboard_window"], "2026 Season (through 2026-09-22)")

            weights = loaded_manifest["process_plus_weights"]
            for comp in ("decision_plus", "contact_plus", "power_plus"):
                self.assertGreaterEqual(float(weights[comp]), 0.0)
            self.assertAlmostEqual(
                float(weights["decision_plus"])
                + float(weights["contact_plus"])
                + float(weights["power_plus"]),
                1.0,
                places=6,
            )

            # Verify joblib bundle contents
            dec_bundle = joblib.load(decision_path)
            for key in ("swing_prob", "v_swing", "v_take", "attack_threshold", "take_threshold", "calibration"):
                self.assertIn(key, dec_bundle)
            con_bundle = joblib.load(contact_path)
            for key in ("contact_pitch_only", "contact_with_bat_tracking", "calibration"):
                self.assertIn(key, con_bundle)
            pow_bundle = joblib.load(power_path)
            for key in (
                "power_plus_bat_tracking_and_pull_air",
                "hr_champion",
                "calibration",
                "process_ridge",
            ):
                self.assertIn(key, pow_bundle)

            # Verify leaderboard CSV schema and values
            lb = pd.read_csv(leaderboard_path)
            required_lb_cols = [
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
            ]
            for col in required_lb_cols:
                self.assertIn(col, lb.columns)
            self.assertGreater(len(lb), 0)
            self.assertTrue((lb["pitches"] >= 50).all())
            self.assertEqual(lb["qualified_leaderboard"].dtype, bool)
            self.assertTrue(lb["qualified_leaderboard"].any())
            self.assertFalse(lb["qualified_leaderboard"].all())
            self.assertTrue(lb["team"].notna().all())
            self.assertTrue(lb["bats"].notna().all())
            # Normalized SFG -> SF for batter 700001 and switch-hitter 'S' for 700002
            b0 = lb.loc[lb["batter_id"] == 700001].iloc[0]
            self.assertEqual(b0["team"], "SF")
            b1 = lb.loc[lb["batter_id"] == 700002].iloc[0]
            self.assertEqual(b1["team"], "AZ")
            self.assertEqual(b1["bats"], "S")

            # Verify point-in-time helper strictly excludes game_date > cutoff_date
            cutoff = "2026-06-10"
            artifacts = load_hitter_process_artifacts(model_dir)
            self.assertIsNotNone(artifacts)
            with duckdb.connect(str(db_path), read_only=True) as con:
                raw_pit = compute_hitter_process_features_as_of(con, cutoff, artifacts=None)
                scored_pit = compute_hitter_process_features_as_of(con, cutoff, artifacts=artifacts)
                expected_counts = (
                    con.execute(
                        """
                        SELECT batter_id, COUNT(*) AS pitches
                        FROM gold.training_hitter_process
                        WHERE season = 2026 AND game_date <= DATE '2026-06-10'
                        GROUP BY batter_id
                        """
                    )
                    .fetchdf()
                    .set_index("batter_id")["pitches"]
                    .to_dict()
                )

            self.assertEqual(
                raw_pit.set_index("batter_id")["pitches"].to_dict(),
                expected_counts,
            )
            self.assertEqual(
                scored_pit.set_index("batter_id")["pitches"].to_dict(),
                expected_counts,
            )
            for col in (
                "decision_plus",
                "contact_plus",
                "power_plus",
                "process_plus",
                "selective_aggression",
                "bad_chase_rate",
            ):
                self.assertNotIn(col, raw_pit.columns)
                self.assertIn(col, scored_pit.columns)
            self.assertTrue(np.all(np.isfinite(scored_pit["process_plus"].to_numpy(dtype=float))))

            # Mutating post-cutoff pitches must NOT alter as-of features for cutoff=2026-06-10
            with duckdb.connect(str(db_path)) as con:
                con.execute(
                    """
                    UPDATE gold.training_hitter_process
                    SET bat_speed = 99.0, pull_air_flag = 1, swing_flag = 1, whiff_flag = 0
                    WHERE game_date > DATE '2026-06-10'
                    """
                )
                scored_pit_after = compute_hitter_process_features_as_of(
                    con, cutoff, artifacts=artifacts
                )
            pd.testing.assert_frame_equal(
                scored_pit.sort_values("batter_id").reset_index(drop=True),
                scored_pit_after.sort_values("batter_id").reset_index(drop=True),
            )

    def test_lineage_and_model_release_include_hitter_process_when_present(self):
        self.assertIn("train_hitter_process_model", DEPENDENCIES)
        self.assertEqual(DEPENDENCIES["train_hitter_process_model"], [])
        self.assertIn("train_hitter_process_model", PATTERNS)
        self.assertEqual(
            PATTERNS["train_hitter_process_model"],
            ["models/hitter_*", "predictions/hitter_process_leaderboard.csv"],
        )
        self.assertIn("src/train_hitter_process_model.py", FEATURE_FILES)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "test.duckdb"
            out_dir = root / "outputs"
            (out_dir / "models").mkdir(parents=True)
            (out_dir / "predictions").mkdir(parents=True)
            (out_dir / "lineage").mkdir(parents=True)

            with duckdb.connect(str(db_path)) as con:
                con.execute("CREATE SCHEMA metadata")
                con.execute(
                    "CREATE TABLE metadata.dataset_version (run_id VARCHAR, mode VARCHAR, data_through DATE)"
                )
                con.execute(
                    "INSERT INTO metadata.dataset_version VALUES ('run-h1', 'full', DATE '2026-09-22')"
                )

            config = {"paths": {"database": str(db_path), "outputs_dir": str(out_dir)}}
            config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            identity = {"run_id": "run-h1", "mode": "full", "data_through": "2026-09-22"}

            stage_files = {
                "train_whiff_model": out_dir / "models" / "whiff_model_metrics.json",
                "train_hard_hit_model": out_dir / "models" / "hard_hit_model_metrics.json",
                "train_run_value_model": out_dir / "models" / "run_value_model_metrics.json",
            }
            upstream_digests = {}
            for stage, artifact in stage_files.items():
                artifact.write_text("{}", encoding="utf-8")
                receipt_path = out_dir / "lineage" / f"{stage}.json"
                receipt_path.write_text(
                    json.dumps(
                        {
                            "stage": stage,
                            "dataset": identity,
                            "config_hash": config_hash,
                            "arguments": [],
                            "dependencies": {},
                            "files": {str(artifact.resolve()): digest(artifact)},
                        }
                    ),
                    encoding="utf-8",
                )
                upstream_digests[stage] = digest(receipt_path)

            pred_files = {}
            for name in (
                "whiff_test_predictions.parquet",
                "hard_hit_test_predictions.parquet",
                "run_value_test_predictions.parquet",
                "model_leaderboards.csv",
                "stuff_location_leaderboard.csv",
            ):
                p = out_dir / "predictions" / name
                p.write_bytes(b"stub")
                pred_files[str(p.resolve())] = digest(p)
            manifest_path = out_dir / "predictions" / "prediction_manifest.json"
            manifest_path.write_text(
                json.dumps({"targets": {"whiff": {}}, "leaderboard_rows": 10}),
                encoding="utf-8",
            )
            pred_files[str(manifest_path.resolve())] = digest(manifest_path)

            (out_dir / "lineage" / "score_pitch_models.json").write_text(
                json.dumps(
                    {
                        "stage": "score_pitch_models",
                        "dataset": identity,
                        "config_hash": config_hash,
                        "arguments": [],
                        "dependencies": upstream_digests,
                        "files": pred_files,
                    }
                ),
                encoding="utf-8",
            )

            # Backward-compatible publish when hitter receipt does not exist yet
            release_without = publish_release(config)
            self.assertIn("src/train_hitter_process_model.py", release_without["feature_contract"])

            # Now write train_hitter_process_model receipt and verify its artifacts are included
            hitter_manifest = out_dir / "models" / "hitter_process_manifest.json"
            hitter_lb = out_dir / "predictions" / "hitter_process_leaderboard.csv"
            hitter_manifest.write_text("{}", encoding="utf-8")
            hitter_lb.write_text("batter_id,process_plus\n1,100.0\n", encoding="utf-8")
            (out_dir / "lineage" / "train_hitter_process_model.json").write_text(
                json.dumps(
                    {
                        "stage": "train_hitter_process_model",
                        "dataset": identity,
                        "config_hash": config_hash,
                        "arguments": [],
                        "dependencies": {},
                        "files": {
                            str(hitter_manifest.resolve()): digest(hitter_manifest),
                            str(hitter_lb.resolve()): digest(hitter_lb),
                        },
                    }
                ),
                encoding="utf-8",
            )

            release_with = publish_release(config)
            self.assertIn(str(hitter_manifest.resolve()), release_with["files"])
            self.assertIn(str(hitter_lb.resolve()), release_with["files"])

            # Limited-row hitter training receipts must be rejected from frozen releases
            (out_dir / "lineage" / "train_hitter_process_model.json").write_text(
                json.dumps(
                    {
                        "stage": "train_hitter_process_model",
                        "dataset": identity,
                        "config_hash": config_hash,
                        "arguments": ["--config", "cfg.json", "--max-rows-per-split", "100"],
                        "dependencies": {},
                        "files": {
                            str(hitter_manifest.resolve()): digest(hitter_manifest),
                            str(hitter_lb.resolve()): digest(hitter_lb),
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "Limited-row"):
                publish_release(config)


if __name__ == "__main__":
    unittest.main()
