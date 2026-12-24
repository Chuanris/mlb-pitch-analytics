from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from src.artifact_lineage import DEPENDENCIES, PATTERNS, digest
from src.model_release import FEATURE_FILES, publish_release
from src.model_stats import Float64NumericTransformer
from src.train_run_value_model import (
    LOCATION_CATEGORICAL_FEATURES,
    LOCATION_FEATURES,
    LOCATION_NUMERIC_FEATURES,
    OOF_REQUIRED_COLUMNS,
    PITCHING_PLUS_CATEGORICAL_FEATURES,
    PITCHING_PLUS_FEATURES,
    PITCHING_PLUS_NUMERIC_FEATURES,
    STUFF_CATEGORICAL_FEATURES,
    STUFF_FEATURES,
    STUFF_NUMERIC_FEATURES,
    TARGET_COLUMN,
    assert_stuff_feature_contract,
    build_hgb_regressor_pipeline,
    fit_plus_calibration,
    main as train_run_value_main,
    to_plus_index,
)
from src.train_whiff_model import FORBIDDEN_LEAKAGE_COLUMNS


def _make_synthetic_run_value_frame(seed: int = 321) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    splits = [
        ("2025-04-01", "2025-09-20", 2025, 300, 1000),
        ("2026-03-26", "2026-06-10", 2026, 200, 2000),
        ("2026-06-15", "2026-08-25", 2026, 200, 3000),
    ]
    pitch_id = 1
    for start, end, season, n_rows, game_base in splits:
        dates = pd.date_range(start, end, periods=n_rows)
        for i in range(n_rows):
            pitch_type = "FF" if i % 2 == 0 else "SL"
            pitch_family = "fastball" if pitch_type == "FF" else "breaking"
            speed = float(rng.normal(95.0 if pitch_type == "FF" else 85.0, 2.5))
            ivb = float(rng.normal(1.3 if pitch_type == "FF" else 0.1, 0.4))
            plate_x_rel = float(rng.normal(0.0, 0.7))
            norm_z = float(rng.normal(0.5, 0.35))
            dist_edge = float(abs(plate_x_rel) + abs(norm_z - 0.5))
            tunnel_delta = float(abs(rng.normal(0.18, 0.08)))
            balls = float(i % 4)
            strikes = float(i % 3)
            # Lower delta_run_exp is better for the pitcher: higher velocity, tighter tunnel,
            # strikes, and edge command reduce expected runs.
            run_exp = (
                -0.012 * (speed - 90.0)
                - 0.025 * ivb
                + 0.030 * (balls - strikes)
                + 0.035 * dist_edge
                + 0.040 * tunnel_delta
                + float(rng.normal(0.0, 0.06))
            )
            row = {
                "pitch_id": pitch_id,
                "game_pk": game_base + (i // 10),
                "game_date": dates[i].date(),
                "season": season,
                "pitcher_id": 100 + (i % 10),
                "batter_id": 500 + (i % 15),
                "pitcher_team": "LAD" if i % 2 == 0 else "NYY",
                "release_speed": speed,
                "effective_speed": speed + float(rng.normal(0.0, 0.4)),
                "release_spin_rate": float(rng.normal(2350.0, 200.0)),
                "spin_axis": float(rng.uniform(0.0, 360.0)),
                "release_pos_x": float(rng.normal(-1.5, 0.5)),
                "release_pos_y": float(rng.normal(54.0, 0.5)),
                "release_pos_z": float(rng.normal(6.0, 0.4)),
                "release_extension": float(rng.normal(6.4, 0.3)),
                "arm_angle": float(rng.normal(38.0, 8.0)) if i % 7 != 0 else np.nan,
                "horizontal_movement": float(rng.normal(0.5, 0.6)),
                "vertical_movement": ivb,
                "pfx_x_arm_side": float(rng.normal(0.6, 0.5)),
                "velo_diff_vs_ff": 0.0 if pitch_type == "FF" else speed - 95.0,
                "ivb_diff_vs_ff": 0.0 if pitch_type == "FF" else ivb - 1.3,
                "hb_diff_vs_ff": float(rng.normal(0.0, 0.4)) if i % 9 != 0 else np.nan,
                "balls": balls,
                "strikes": strikes,
                "same_hand_flag": float(i % 2),
                "plate_x_batter_rel": plate_x_rel,
                "normalized_plate_z": norm_z,
                "dist_from_zone_edge": dist_edge,
                "in_zone_flag": float(dist_edge < 0.8),
                "plate_x_change": float(rng.normal(0.0, 0.8)) if i % 4 != 0 else np.nan,
                "plate_z_change": float(rng.normal(0.0, 0.8)) if i % 4 != 0 else np.nan,
                "tunnel_release_delta": tunnel_delta if i % 4 != 0 else np.nan,
                "release_speed_change": float(rng.normal(0.0, 4.0)) if i % 4 != 0 else np.nan,
                "pitch_type": pitch_type,
                "pitch_family": pitch_family,
                "pitcher_throws": "R" if (i % 10) < 7 else "L",
                "batter_stand": "R" if i % 3 else "L",
                "count_state": f"{int(balls)}-{int(strikes)}",
                "tracking_regime": "hawkeye_2025",
                "previous_pitch_type": "FF" if i % 4 != 0 else None,
                "previous_pitch_family": "fastball" if i % 4 != 0 else None,
                TARGET_COLUMN: run_exp,
            }
            rows.append(row)
            pitch_id += 1
    return pd.DataFrame(rows)


class RunValueModelTests(unittest.TestCase):
    def test_stuff_feature_set_excludes_location_count_and_player_priors(self):
        forbidden_for_stuff = {
            "plate_x",
            "plate_z",
            "plate_x_batter_rel",
            "normalized_plate_z",
            "dist_from_zone_edge",
            "zone",
            "in_zone_flag",
            "balls",
            "strikes",
            "count_state",
            "strike_zone_top",
            "strike_zone_bottom",
            "plate_x_change",
            "plate_z_change",
            "previous_plate_x",
            "previous_plate_z",
            "batter_stand",
            "same_hand_flag",
            "pitcher_whiff_rate_prior_200_swings",
            "batter_whiff_rate_prior_50_swings",
            "pitcher_hard_hit_rate_allowed_prior_200_batted_balls",
        }
        stuff_set = set(STUFF_FEATURES)
        self.assertEqual(STUFF_FEATURES, STUFF_NUMERIC_FEATURES + STUFF_CATEGORICAL_FEATURES)
        self.assertFalse(stuff_set.intersection(forbidden_for_stuff))
        self.assertFalse(stuff_set.intersection(FORBIDDEN_LEAKAGE_COLUMNS))
        for col in STUFF_FEATURES:
            self.assertNotIn("prior_", col)
            self.assertNotIn("rolling", col)
            self.assertNotIn("whiff_rate", col)
            self.assertNotIn("hard_hit_rate", col)
        for required in (
            "release_speed",
            "release_spin_rate",
            "release_extension",
            "arm_angle",
            "pfx_x_arm_side",
            "vertical_movement",
            "velo_diff_vs_ff",
            "ivb_diff_vs_ff",
            "hb_diff_vs_ff",
            "pitch_type",
            "pitch_family",
            "pitcher_throws",
            "tracking_regime",
        ):
            self.assertIn(required, stuff_set)

        assert_stuff_feature_contract(STUFF_FEATURES)
        for bad_col in ("plate_x", "plate_z", "zone", "in_zone_flag", "balls", "strikes", "pitcher_whiff_rate_prior_30d"):
            with self.assertRaises(ValueError):
                assert_stuff_feature_contract(STUFF_FEATURES + [bad_col])

        # Location + Sequencing union check for Pitching+
        location_set = set(LOCATION_FEATURES)
        for required in (
            "balls",
            "strikes",
            "same_hand_flag",
            "plate_x_batter_rel",
            "normalized_plate_z",
            "dist_from_zone_edge",
            "in_zone_flag",
            "plate_x_change",
            "plate_z_change",
            "pitch_family",
            "count_state",
            "batter_stand",
            "pitcher_throws",
            "previous_pitch_family",
        ):
            self.assertIn(required, location_set)

        pitching_set = set(PITCHING_PLUS_FEATURES)
        self.assertTrue(stuff_set.issubset(pitching_set))
        self.assertTrue(location_set.issubset(pitching_set))
        for seq_col in ("tunnel_release_delta", "release_speed_change", "previous_pitch_type"):
            self.assertIn(seq_col, pitching_set)
        self.assertEqual(len(PITCHING_PLUS_FEATURES), len(pitching_set))

    def test_plus_index_higher_means_better_run_prevention(self):
        oof_preds = np.array([-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04], dtype=float)
        cal = fit_plus_calibration(oof_preds)
        calibrated = to_plus_index(oof_preds, cal["mean"], cal["std"])

        self.assertAlmostEqual(float(np.mean(calibrated)), 100.0, places=9)
        self.assertAlmostEqual(float(np.std(calibrated, ddof=0)), 10.0, places=9)

        # Lower predicted delta_run_exp -> higher '+' score (> 100)
        elite_pitch_plus = float(to_plus_index(np.array([-0.04]), cal["mean"], cal["std"])[0])
        poor_pitch_plus = float(to_plus_index(np.array([0.04]), cal["mean"], cal["std"])[0])
        self.assertGreater(elite_pitch_plus, 100.0)
        self.assertLess(poor_pitch_plus, 100.0)
        self.assertGreater(elite_pitch_plus, poor_pitch_plus)
        self.assertTrue(np.all(np.diff(calibrated) < 0))

    def test_train_run_value_model_end_to_end_artifacts_oof_and_bootstraps(self):
        frame = _make_synthetic_run_value_frame()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "run_value_test.duckdb"
            out_dir = tmp_path / "outputs"
            cfg_path = tmp_path / "config.json"

            with duckdb.connect(str(db_path)) as con:
                con.execute("CREATE SCHEMA gold")
                con.register("src_frame", frame)
                con.execute(
                    "CREATE TABLE gold.training_pitch_run_value AS SELECT * FROM src_frame"
                )

            cfg_path.write_text(
                json.dumps(
                    {
                        "paths": {
                            "database": str(db_path),
                            "outputs_dir": str(out_dir),
                        },
                        "model_evaluation": {
                            "train_end": "2025-12-31",
                            "validation_start": "2026-03-25",
                            "test_start": "2026-06-13",
                            "test_end": "2026-09-22",
                        },
                    }
                ),
                encoding="utf-8",
            )
            train_run_value_main(["--config", str(cfg_path)])

            model_dir = out_dir / "models"
            pred_dir = out_dir / "predictions"
            for component in ("stuff", "location", "pitching_plus"):
                artifact_path = model_dir / f"run_value_{component}.joblib"
                self.assertTrue(artifact_path.is_file(), f"Missing {artifact_path}")
                artifact = joblib.load(artifact_path)
                self.assertIn("pipeline", artifact)
                self.assertIn("features", artifact)
                self.assertIn("plus_calibration", artifact)

            manifest = json.loads(
                (model_dir / "run_value_model_metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["source_table"], "gold.training_pitch_run_value")
            self.assertIn("plus_calibration", manifest)
            self.assertEqual(
                manifest["plus_calibration"]["fit_scope"],
                "2025_pitcher_grouped_5fold_oof",
            )
            self.assertIn("test_bootstraps", manifest)
            for key in (
                "stuff_vs_baseline",
                "location_vs_baseline",
                "pitching_plus_vs_baseline",
                "pitching_plus_vs_stuff",
                "pitching_plus_vs_location",
            ):
                boot = manifest["test_bootstraps"][key]
                for field in ("diff", "ci_low", "ci_high", "p_value", "n_clusters", "is_significant"):
                    self.assertIn(field, boot)

            oof = pd.read_parquet(pred_dir / "run_value_oof_2025.parquet")
            val = pd.read_parquet(pred_dir / "run_value_val_predictions.parquet")
            for required_col in OOF_REQUIRED_COLUMNS:
                self.assertIn(required_col, oof.columns)
                self.assertIn(required_col, val.columns)

            train_rows = frame[pd.to_datetime(frame["game_date"]) <= pd.Timestamp("2025-12-31")]
            val_rows = frame[
                pd.to_datetime(frame["game_date"]).between(
                    pd.Timestamp("2026-03-25"), pd.Timestamp("2026-06-13"), inclusive="left"
                )
            ]
            self.assertEqual(len(oof), len(train_rows))
            self.assertEqual(len(val), len(val_rows))
            self.assertEqual(set(oof["pitch_id"]), set(train_rows["pitch_id"]))
            # Zero pitcher overlap across OOF folds
            pitchers_per_fold = oof.groupby("oof_fold")["pitcher_id"].apply(set)
            for i in range(len(pitchers_per_fold)):
                for j in range(i + 1, len(pitchers_per_fold)):
                    self.assertFalse(
                        pitchers_per_fold.iloc[i].intersection(pitchers_per_fold.iloc[j])
                    )

            # Plus indices fit strictly on 2025 OOF have mean 100 and SD 10 on OOF
            for comp, col in (
                ("stuff", "stuff_plus"),
                ("location", "location_plus"),
                ("pitching_plus", "pitching_plus"),
            ):
                self.assertAlmostEqual(float(oof[col].mean()), 100.0, places=6)
                self.assertAlmostEqual(float(oof[col].std(ddof=0)), 10.0, places=6)
                cal = manifest["plus_calibration"][comp]
                raw_col = f"predicted_run_exp_{comp}"
                self.assertAlmostEqual(cal["mean"], float(oof[raw_col].mean()), places=9)
                self.assertAlmostEqual(cal["std"], float(oof[raw_col].std(ddof=0)), places=9)

    def test_lineage_and_model_release_include_run_value_model(self):
        self.assertIn("train_run_value_model", DEPENDENCIES)
        self.assertIn("train_run_value_model", DEPENDENCIES["score_pitch_models"])
        self.assertIn("train_run_value_model", PATTERNS)
        self.assertIn("src/train_run_value_model.py", FEATURE_FILES)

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
                    "INSERT INTO metadata.dataset_version VALUES ('run-1', 'full', DATE '2026-09-03')"
                )

            config = {"paths": {"database": str(db_path), "outputs_dir": str(out_dir)}}
            import hashlib

            config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            identity = {"run_id": "run-1", "mode": "full", "data_through": "2026-09-03"}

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

            release = publish_release(config)
            self.assertEqual(release["kind"], "frozen_model_release")
            self.assertIn("src/train_run_value_model.py", release["feature_contract"])
            self.assertIn(
                str((out_dir / "models" / "run_value_model_metrics.json").resolve()),
                release["files"],
            )
            self.assertIn(
                str((out_dir / "predictions" / "run_value_test_predictions.parquet").resolve()),
                release["files"],
            )
            self.assertIn(
                str((out_dir / "predictions" / "stuff_location_leaderboard.csv").resolve()),
                release["files"],
            )

    def test_build_hgb_regressor_pipeline_handles_nullable_int32_pd_na(self):
        numeric_cols = ["release_speed", "previous_pitch_number"]
        categorical_cols = ["pitch_type", "batter_stand"]
        pipeline = build_hgb_regressor_pipeline(
            numeric_cols,
            categorical_cols,
            max_iter=15,
            min_samples_leaf=5,
        )
        preprocess = pipeline.named_steps["preprocess"]
        numeric_spec = next(
            transformer
            for name, transformer, _ in preprocess.transformers
            if name == "numeric"
        )
        self.assertIsInstance(numeric_spec, Float64NumericTransformer)

        rng = np.random.default_rng(29)
        n = 120
        prev_pitch = pd.Series(
            [pd.NA if i % 4 == 0 else (i % 7) + 1 for i in range(n)],
            dtype=pd.Int32Dtype(),
        )
        frame = pd.DataFrame(
            {
                "release_speed": rng.normal(93.0, 3.0, size=n),
                "previous_pitch_number": prev_pitch,
                "pitch_type": np.where(np.arange(n) % 2 == 0, "FF", "SL"),
                "batter_stand": np.where(np.arange(n) % 3 == 0, "L", "R"),
            }
        )
        target = -0.01 * (frame["release_speed"] - 93.0) + np.where(
            frame["previous_pitch_number"].isna(), 0.02, -0.01
        )

        transformed = preprocess.fit_transform(frame)
        self.assertEqual(transformed.dtype, np.float64)
        self.assertEqual(int(np.isnan(transformed[:, 1]).sum()), int(prev_pitch.isna().sum()))
        self.assertIn("numeric__previous_pitch_number", list(preprocess.get_feature_names_out()))

        pipeline.fit(frame, target)
        preds = pipeline.predict(frame)
        self.assertEqual(preds.shape, (n,))
        self.assertTrue(np.all(np.isfinite(preds)))


if __name__ == "__main__":
    unittest.main()
