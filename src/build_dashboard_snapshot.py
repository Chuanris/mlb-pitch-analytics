from __future__ import annotations

import argparse
import copy
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from src.common import load_config, project_path
from src.snapshot_compaction import PITCH_SUMMARY_ENCODING_NOTE, compact_pitch_summary_rows


APP_ID = "7dcc5b0c-3b12-473d-943c-54187439bfad"
SUMMARY_QUERY_ID = "pitch_summary"
LOCATION_QUERY_ID = "location_density"
MODEL_EVALUATION_QUERY_ID = "model_evaluation"
MODEL_CALIBRATION_QUERY_ID = "model_calibration"
MODEL_LEADERBOARD_QUERY_ID = "model_leaderboard"
PITCH_PREDICTIONS_QUERY_ID = "pitch_model_predictions"
MODEL_DIAGNOSTICS_QUERY_ID = "model_diagnostics"
STUFF_LOCATION_QUERY_ID = "stuff_location_leaderboard"
POLICY_BACKTEST_QUERY_ID = "policy_backtest"
CAUSAL_STUDY_QUERY_ID = "causal_study"
FANTASY_RADAR_QUERY_ID = "fantasy_pitcher_radar"
STREAM_PLANNER_QUERY_ID = "matchup_stream_planner"
HITTER_PROCESS_QUERY_ID = "hitter_process_profiles"

PRESERVED_LIVE_QUERIES = frozenset(
    {
        "starter_forecast_history",
        "starter_live_monitor",
        "starter_forecasts",
        STREAM_PLANNER_QUERY_ID,
        "hitter_schedule",
        "fantasy_hitters",
        "hitter_metadata",
        SUMMARY_QUERY_ID,
        LOCATION_QUERY_ID,
    }
)

MODEL_LABELS = {
    "smoothed_group_baseline": "Smoothed baseline",
    "logistic_regression": "Logistic regression",
    "hist_gradient_boosting_base": "Base HGB",
    "hist_gradient_boosting_time_weather": "Base + weather",
    "hist_gradient_boosting_rolling_form": "Rolling form",
    "hist_gradient_boosting_rolling_form_recent": "Rolling + 14-day form",
    "hist_gradient_boosting_rolling_form_time_weather": "Rolling + weather",
    "hist_gradient_boosting_rolling_form_pitch_type": "Rolling + pitch type",
    "hist_gradient_boosting_rolling_form_recent_pitch_type": "Rolling + 14-day form + pitch type",
    "hist_gradient_boosting_rolling_form_matchup": "Rolling + matchup",
    "hist_gradient_boosting_rolling_form_pitch_type_matchup": "Rolling + pitch type + matchup",
    "hist_gradient_boosting_rolling_form_recent_pitch_type_matchup": "Rolling + 14-day form + pitch type + matchup",
    "hist_gradient_boosting_tuned_pitch_type": "Tuned rolling + pitch type",
    "hist_gradient_boosting_tuned_pitch_type_matchup": "Tuned rolling + pitch type + matchup",
    "hist_gradient_boosting_tuned_pitch_type_matchup_platt_calibrated": "Calibrated tuned champion",
    "hist_gradient_boosting_rolling_form_pitch_type_matchup_platt_calibrated": "Calibrated combined champion",
    "hist_gradient_boosting_physics": "Physics HGB",
    "hist_gradient_boosting_physics_eb_rolling": "Physics + EB rolling HGB",
    "hist_gradient_boosting_physics_eb_rolling_platt_calibrated": "Calibrated Physics HGB (Platt)",
    "hist_gradient_boosting_physics_eb_rolling_beta_calibrated": "Calibrated Physics HGB (Beta)",
    "hist_gradient_boosting_physics_eb_rolling_isotonic_calibrated": "Calibrated Physics HGB (Isotonic)",
    "lightgbm_physics_eb_rolling": "LightGBM physics + EB",
    "lightgbm_physics_eb_rolling_platt_calibrated": "Calibrated LightGBM (Platt)",
    "lightgbm_physics_eb_rolling_beta_calibrated": "Calibrated LightGBM (Beta)",
    "lightgbm_physics_eb_rolling_isotonic_calibrated": "Calibrated LightGBM (Isotonic)",
}

PITCH_SUMMARY_SQL = """
SELECT
    season,
    pitcher_id,
    pitcher_name,
    pitcher_team,
    pitcher_throws,
    batter_stand,
    COALESCE(pitch_name, pitch_type, 'Unknown') AS pitch_name,
    pitch_family,
    count_state,
    COUNT(*)::BIGINT AS pitch_count,
    SUM(in_zone_flag)::BIGINT AS in_zone_count,
    SUM(swing_flag)::BIGINT AS swing_count,
    SUM(whiff_flag)::BIGINT AS whiff_count,
    SUM(chase_flag)::BIGINT AS chase_count,
    SUM(batted_ball_flag)::BIGINT AS batted_ball_count,
    COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL) AS measured_batted_ball_count,
    SUM(hard_hit_flag)::BIGINT AS hard_hit_count,
    ROUND(SUM(release_speed), 2) AS velocity_total,
    COUNT(*) FILTER (WHERE release_speed IS NULL)::BIGINT AS missing_velocity_count,
    STRFTIME(MIN(game_date), '%Y-%m-%d') AS first_game_date,
    STRFTIME(MAX(game_date), '%Y-%m-%d') AS last_game_date
FROM silver.fact_pitch
GROUP BY ALL
ORDER BY season, pitcher_name, pitch_name, count_state, batter_stand
""".strip()

LOCATION_DENSITY_SQL = """
SELECT
    season,
    batter_stand,
    pitch_family,
    count_state,
    ROUND(plate_x * 4) / 4 AS plate_x_bin,
    ROUND(plate_z * 4) / 4 AS plate_z_bin,
    COUNT(*)::BIGINT AS pitch_count
FROM silver.fact_pitch
WHERE plate_x BETWEEN -2 AND 2
  AND plate_z BETWEEN 0 AND 5
GROUP BY ALL
ORDER BY season, plate_z_bin, plate_x_bin, pitch_family
""".strip()


def summary_metric_definitions() -> list[dict]:
    source = [{"tables": ["silver.fact_pitch"], "files": ["database/mlb_pitch_analytics.duckdb"]}]
    return [
        {
            "label": "Pitch count",
            "definition": "Reviewed regular-season pitches remaining after the selected dashboard filters.",
            "formula": "SUM(pitch_count)",
            "componentIds": ["pitch-count", "pitch-usage", "pitch-mix-by-season", "count-strategy", "pitcher-table"],
            "sourceLineage": source,
        },
        {
            "label": "Zone rate",
            "definition": "Pitches in Statcast zones 1 through 9 divided by all reviewed pitches.",
            "formula": "SUM(in_zone_count) / SUM(pitch_count)",
            "componentIds": ["zone-rate", "pitcher-table"],
            "sourceLineage": source,
        },
        {
            "label": "Whiff rate",
            "definition": "Swinging strikes divided by swings. Called strikes and taken pitches are excluded.",
            "formula": "SUM(whiff_count) / SUM(swing_count)",
            "componentIds": ["whiff-rate", "outcome-rates", "velocity-whiff-profile", "pitcher-table"],
            "sourceLineage": source,
        },
        {
            "label": "Chase rate",
            "definition": "Out-of-zone swings divided by pitches outside Statcast zones 1 through 9.",
            "formula": "SUM(chase_count) / (SUM(pitch_count) - SUM(in_zone_count))",
            "componentIds": ["chase-rate", "outcome-rates", "pitcher-table"],
            "sourceLineage": source,
        },
        {
            "label": "Hard-hit rate",
            "definition": "Batted balls with launch speed of at least 95 mph divided by batted-ball events with measured exit velocity; missing measurements are excluded.",
            "formula": "SUM(hard_hit_count) / SUM(measured_batted_ball_count)",
            "componentIds": ["hard-hit-rate", "outcome-rates", "pitcher-table"],
            "sourceLineage": source,
        },
        {
            "label": "Average velocity",
            "definition": "Pitch-count-weighted mean Statcast release speed in miles per hour.",
            "formula": "SUM(velocity_total) / SUM(pitch_count - COALESCE(missing_velocity_count, 0))",
            "componentIds": ["velocity-whiff-profile", "pitcher-table"],
            "sourceLineage": source,
        },
    ]


def location_metric_definitions() -> list[dict]:
    return [
        {
            "label": "Location density",
            "definition": "Reviewed regular-season pitches counted in quarter-foot horizontal and vertical plate-location bins.",
            "formula": "SUM(pitch_count) by plate_x_bin and plate_z_bin",
            "componentIds": ["location-density"],
            "sourceLineage": [
                {"tables": ["silver.fact_pitch"], "files": ["database/mlb_pitch_analytics.duckdb"]}
            ],
        }
    ]


def reviewed_rows(connection: duckdb.DuckDBPyConnection, sql: str) -> list[dict]:
    frame = connection.execute(sql).fetchdf()
    frame = frame.astype(object).where(frame.notna(), None)
    return frame.to_dict(orient="records")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dataframe_rows(frame: pd.DataFrame) -> list[dict]:
    prepared = frame.copy()
    for column in prepared.columns:
        if pd.api.types.is_datetime64_any_dtype(prepared[column]):
            prepared[column] = prepared[column].dt.strftime("%Y-%m-%d")
    return json.loads(prepared.to_json(orient="records", date_format="iso"))


def prediction_leaderboard_rows(outputs_dir: Path) -> list[dict]:
    path = outputs_dir / "predictions" / "model_leaderboards.csv"
    frame = pd.read_csv(path, dtype={"pitcher_id": "Int64"})
    return dataframe_rows(frame.sort_values(["target_key", "entity_type", "rank"]))


def latest_pitch_prediction_rows(outputs_dir: Path, rows_per_target: int = 250) -> list[dict]:
    frames = []
    for target_key in ("whiff", "hard_hit"):
        path = outputs_dir / "predictions" / f"{target_key}_test_predictions.parquet"
        frame = pd.read_parquet(path)
        frame = frame.sort_values(
            ["game_date", "game_pk", "pitch_id"], ascending=[False, False, False]
        ).head(rows_per_target)
        frame["predicted_probability_display"] = frame["predicted_probability"].map(
            lambda value: f"{value:.1%}"
        )
        frame["actual_outcome"] = frame["actual_event"].map(
            {1: "Whiff", 0: "Contact"}
            if target_key == "whiff"
            else {1: "Hard hit", 0: "Not hard hit"}
        )
        frame["actual_minus_expected_pp"] = frame["actual_minus_expected"] * 100.0
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    return dataframe_rows(
        combined.sort_values(
            ["target_key", "game_date", "game_pk", "pitch_id"],
            ascending=[True, False, False, False],
        )
    )


def fantasy_pitcher_radar_rows(outputs_dir: Path) -> list[dict]:
    path = outputs_dir / "fantasy" / "pitcher_fantasy_radar.csv"
    frame = pd.read_csv(path)
    return dataframe_rows(
        frame.sort_values(["window_days", "profile_key", "rank"])
    )


def matchup_stream_planner_rows(outputs_dir: Path) -> list[dict]:
    path = outputs_dir / "fantasy" / "matchup_stream_planner.csv"
    frame = pd.read_csv(path)
    return dataframe_rows(
        frame.sort_values(["profile_key", "game_datetime_utc", "stream_score"], na_position="last")
    )


def model_evaluation_rows(outputs_dir: Path, matchup_coverage: dict[str, float]) -> list[dict]:
    rows = []
    for target_key, target_label in (("whiff", "Whiff"), ("hard_hit", "Hard hit")):
        manifest = load_json(outputs_dir / "models" / f"{target_key}_model_metrics.json")
        baseline_loss = manifest["metrics"]["smoothed_group_baseline"]["test"]["log_loss"]
        champion = manifest["champion"]
        champion_base_model = manifest.get("champion_base_model", champion)
        cal_block = manifest.get("probability_calibration", {})
        calibration_accepted = bool(cal_block.get("accepted", False))
        calibration_method = str(cal_block.get("selected_method") or cal_block.get("method") or "none")
        shortlist = {
            "smoothed_group_baseline",
            "hist_gradient_boosting_base",
            "hist_gradient_boosting_rolling_form",
            "hist_gradient_boosting_rolling_form_pitch_type",
            "hist_gradient_boosting_tuned_pitch_type",
            "hist_gradient_boosting_tuned_pitch_type_matchup",
            "hist_gradient_boosting_physics",
            "hist_gradient_boosting_physics_eb_rolling",
            "lightgbm_physics_eb_rolling",
            champion_base_model,
            champion,
        }
        for model_name, split_metrics in manifest["metrics"].items():
            if "test" not in split_metrics:
                continue
            metrics = split_metrics["test"]
            observed_key = "whiff_rate" if target_key == "whiff" else "hard_hit_rate"
            predicted_key = "predicted_whiff_rate" if target_key == "whiff" else "predicted_hard_hit_rate"
            label = MODEL_LABELS.get(model_name, model_name.replace("_", " ").title())
            rows.append(
                {
                    "target": target_label,
                    "target_key": target_key,
                    "model": model_name,
                    "model_label": label,
                    "display_label": f"{target_label} · {label}",
                    "status": "Champion" if model_name == champion else "Candidate",
                    "is_champion": model_name == champion,
                    "is_champion_base": model_name == champion_base_model,
                    "probability_calibration_accepted": calibration_accepted,
                    "calibration_method": calibration_method,
                    "is_shortlist": model_name in shortlist,
                    "test_rows": metrics["rows"],
                    "observed_rate": metrics[observed_key],
                    "predicted_rate": metrics[predicted_key],
                    "log_loss": metrics["log_loss"],
                    "brier_score": metrics["brier_score"],
                    "roc_auc": metrics["roc_auc"],
                    "average_precision": metrics["average_precision"],
                    "expected_calibration_error": metrics["expected_calibration_error"],
                    "log_loss_reduction_pct": 100.0 * (baseline_loss - metrics["log_loss"]) / baseline_loss,
                    "matchup_history_coverage": matchup_coverage[target_key],
                    "test_start": manifest["split"]["test_start"],
                    "test_end": manifest["split"]["test_end"],
                    "generated_at_utc": manifest["generated_at_utc"],
                }
            )
    return rows


def model_calibration_rows(outputs_dir: Path) -> list[dict]:
    rows = []
    for target_key, target_label in (("whiff", "Whiff"), ("hard_hit", "Hard hit")):
        manifest = load_json(outputs_dir / "models" / f"{target_key}_model_metrics.json")
        selected_models = {manifest["champion"]}
        if target_key == "whiff" and manifest.get("champion_base_model"):
            selected_models.add(manifest["champion_base_model"])
        csv_path = outputs_dir / "models" / f"{target_key}_model_calibration.csv"
        with csv_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row["split"] != "test" or row["model"] not in selected_models:
                    continue
                calibrated = (
                    target_key == "whiff"
                    and row["model"] == manifest["champion"]
                    and row["model"] != manifest.get("champion_base_model")
                )
                series = (
                    "Whiff · calibrated champion" if calibrated
                    else f"{target_label} · {'raw champion' if target_key == 'whiff' else 'champion'}"
                )
                rows.append(
                    {
                        "target": target_label,
                        "series": series,
                        "model": row["model"],
                        "bin": int(row["bin"]),
                        "rows": int(row["rows"]),
                        "predicted_rate": float(row["predicted_rate"]),
                        "observed_rate": float(row["observed_rate"]),
                        "is_reference": False,
                    }
                )
    rows.extend(
        {
            "target": "Reference",
            "series": "Ideal calibration",
            "model": "ideal_calibration",
            "bin": index,
            "rows": None,
            "predicted_rate": index / 10,
            "observed_rate": index / 10,
            "is_reference": True,
        }
        for index in range(11)
    )
    return sorted(rows, key=lambda row: (row["series"], row["predicted_rate"]))


SHAP_GROUP_LABELS = {
    "location": "Location",
    "prior_form": "Prior Form",
    "stuff": "Stuff & Physics",
    "context": "Context",
    "sequencing": "Sequencing",
}


def model_diagnostics_rows(outputs_dir: Path) -> list[dict]:
    path = outputs_dir / "models" / "model_diagnostics.json"
    if not path.is_file():
        return []
    raw = load_json(path)
    rows: list[dict] = []

    shap_block = raw.get("shap_feature_groups", {})
    for target_key, target_label in (("whiff", "Whiff"), ("hard_hit", "Hard hit")):
        target_shap = shap_block.get(target_key, {})
        groups = target_shap.get("groups", {})
        for group_key, stats in groups.items():
            rows.append(
                {
                    "record_type": "shap_group",
                    "target_key": target_key,
                    "target": target_label,
                    "group_key": group_key,
                    "group_label": SHAP_GROUP_LABELS.get(group_key, group_key.replace("_", " ").title()),
                    "mean_abs_shap": round(float(stats["mean_abs_shap"]), 4),
                    "shap_share_pct": round(float(stats["share"]) * 100.0, 2),
                    "feature_count": int(stats["feature_count"]),
                    "permutation_log_loss_delta": round(float(stats.get("permutation_log_loss_delta", 0.0)), 5),
                }
            )

    drift_summary = raw.get("feature_drift", {}).get("summary", {})
    if drift_summary:
        max_psi = float(drift_summary.get("max_psi", 0.0))
        status = "Stable" if max_psi < 0.10 else ("Moderate shift" if max_psi < 0.25 else "High drift")
        rows.append(
            {
                "record_type": "drift_overview",
                "target_key": "all",
                "target": "All tracked pitches",
                "max_psi": round(max_psi, 4),
                "max_psi_feature": drift_summary.get("max_psi_feature"),
                "max_psi_transition": drift_summary.get("max_psi_transition"),
                "high_psi_count": len(drift_summary.get("high_psi_features", [])),
                "drift_status": status,
            }
        )

    slice_block = raw.get("slice_metrics", {})
    for target_key, target_label in (("whiff", "Whiff"), ("hard_hit", "Hard hit")):
        target_slices = slice_block.get(target_key, {})
        for slice_type in ("pitch_family", "count_state", "cold_start_tier"):
            entries = target_slices.get(slice_type, {})
            if not isinstance(entries, dict):
                continue
            for slice_value, metrics in entries.items():
                rows.append(
                    {
                        "record_type": "slice_error",
                        "target_key": target_key,
                        "target": target_label,
                        "slice_type": slice_type,
                        "slice_value": str(slice_value),
                        "rows": int(metrics["rows"]),
                        "observed_rate": round(float(metrics["observed_rate"]), 4),
                        "predicted_rate": round(float(metrics["predicted_rate"]), 4),
                        "log_loss": round(float(metrics["log_loss"]), 5),
                        "roc_auc": round(float(metrics["roc_auc"]), 4),
                        "ece": round(float(metrics["ece"]), 4),
                    }
                )
    return rows


def stuff_location_leaderboard_rows(outputs_dir: Path, top_n: int = 50) -> list[dict]:
    path = outputs_dir / "predictions" / "stuff_location_leaderboard.csv"
    if not path.is_file():
        return []
    frame = pd.read_csv(path, dtype={"pitcher_id": "Int64"}).sort_values("rank").head(top_n)
    for col in (
        "stuff_plus",
        "location_plus",
        "pitching_plus",
        "expected_run_value_per_100",
        "observed_run_value_per_100",
    ):
        if col in frame.columns:
            frame[col] = frame[col].round(2)
    return dataframe_rows(frame)


HITTER_PROCESS_DEFAULT_WINDOW = "2026 Season (through 2026-09-22)"


def hitter_process_profile_rows(outputs_dir: Path) -> list[dict]:
    path = outputs_dir / "predictions" / "hitter_process_leaderboard.csv"
    if not path.is_file():
        return []
    manifest_path = outputs_dir / "models" / "hitter_process_manifest.json"
    window_label = HITTER_PROCESS_DEFAULT_WINDOW
    if manifest_path.is_file():
        try:
            manifest = load_json(manifest_path)
            if manifest.get("leaderboard_window"):
                window_label = str(manifest["leaderboard_window"])
        except Exception:
            pass

    frame = pd.read_csv(path, dtype={"batter_id": "Int64"})
    if frame.empty:
        return []

    sort_cols = [c for c in ("process_plus", "pitches", "batter_id") if c in frame.columns]
    if sort_cols:
        ascending = [c == "batter_id" for c in sort_cols]
        frame = frame.sort_values(sort_cols, ascending=ascending, na_position="last")

    def _opt_int(val):
        return None if pd.isna(val) else int(val)

    def _opt_float(val, digits: int):
        return None if pd.isna(val) else round(float(val), digits)

    def _opt_str(val):
        return None if pd.isna(val) else str(val)

    def _opt_bool(val) -> bool:
        if pd.isna(val):
            return False
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in {"true", "1", "yes"}
        return bool(val)

    rows: list[dict] = []
    for record in frame.to_dict(orient="records"):
        rows.append(
            {
                "batter_id": _opt_int(record.get("batter_id")),
                "batter_name": _opt_str(record.get("batter_name")),
                "team": _opt_str(record.get("team")),
                "bats": _opt_str(record.get("bats")),
                "pitches": _opt_int(record.get("pitches")),
                "swings": _opt_int(record.get("swings")),
                "bbe": _opt_int(record.get("bbe")),
                "decision_plus": _opt_float(record.get("decision_plus"), 1),
                "contact_plus": _opt_float(record.get("contact_plus"), 1),
                "power_plus": _opt_float(record.get("power_plus"), 1),
                "process_plus": _opt_float(record.get("process_plus"), 1),
                "avg_bat_speed": _opt_float(record.get("avg_bat_speed"), 1),
                "avg_swing_length": _opt_float(record.get("avg_swing_length"), 1),
                "avg_attack_angle": _opt_float(record.get("avg_attack_angle"), 1),
                "pull_air_rate": _opt_float(record.get("pull_air_rate"), 3),
                "squared_up_rate": _opt_float(record.get("squared_up_rate"), 3),
                "selective_aggression": _opt_float(record.get("selective_aggression"), 3),
                "bad_chase_rate": _opt_float(record.get("bad_chase_rate"), 3),
                "qualified_leaderboard": _opt_bool(record.get("qualified_leaderboard")),
                "window_label": window_label,
            }
        )
    return rows


POLICY_LABELS = {
    "naive_observed_k": "Naive observed K",
    "heuristic_stream_score": "Heuristic stream score",
    "model_k_forecast": "Model K forecast (GBDT Poisson)",
    "learned_ridge_policy": "Learned Ridge streaming policy",
}

DRAFT_VARIANT_LABELS = {
    "original_draft_board": "Current Draft Board (40/25/20/15)",
    "stability_weighted_observed": "Stability-weighted observed",
    "oof_model_enhanced": "2025 OOF model-enhanced",
}


def policy_backtest_rows(outputs_dir: Path) -> list[dict]:
    path = outputs_dir / "models" / "policy_backtest.json"
    if not path.is_file():
        return []
    raw = load_json(path)
    rows: list[dict] = []

    streaming = raw.get("streaming_policy_backtest", {})
    by_k = streaming.get("by_k", {})
    for k_str in ("3", "5", "10"):
        k_block = by_k.get(k_str)
        if not isinstance(k_block, dict):
            continue
        for policy_key, policy_data in k_block.get("policies", {}).items():
            means = policy_data.get("realized_means", {})
            vs_naive = policy_data.get("bootstrap", {}).get("vs_naive_observed_k", {})
            k_boot = vs_naive.get("strikeouts", {})
            rv_boot = vs_naive.get("run_value_per_100", {})
            rows.append(
                {
                    "record_type": "streaming",
                    "k": int(k_str),
                    "policy": policy_key,
                    "policy_label": POLICY_LABELS.get(policy_key, policy_key),
                    "selected_starts": int(policy_data.get("selected_starts", 0)),
                    "weeks_covered": int(policy_data.get("weeks_covered", 0)),
                    "mean_strikeouts": round(float(means.get("strikeouts", 0.0)), 2),
                    "mean_k_minus_bb_rate": round(float(means.get("k_minus_bb_rate", 0.0)), 4),
                    "mean_hard_hit_rate": round(float(means.get("hard_hit_rate_allowed", 0.0)), 4),
                    "mean_run_value_per_100": round(float(means.get("run_value_per_100", 0.0)), 2),
                    "k_diff_vs_naive": round(float(k_boot.get("diff", 0.0)), 2),
                    "k_ci_low": round(float(k_boot.get("ci_low", 0.0)), 2),
                    "k_ci_high": round(float(k_boot.get("ci_high", 0.0)), 2),
                    "k_p_value": round(float(k_boot.get("p_value", 1.0)), 3),
                    "k_significant": bool(k_boot.get("is_significant", False)),
                    "rv_diff_vs_naive": round(float(rv_boot.get("diff", 0.0)), 2),
                    "rv_p_value": round(float(rv_boot.get("p_value", 1.0)), 3),
                }
            )

    draft_bt = raw.get("draft_board_cross_season_backtest", {})
    variants = draft_bt.get("variants", {})
    comps = draft_bt.get("comparisons_vs_original", {})
    for variant_key, vdata in variants.items():
        targets = vdata.get("targets") or vdata.get("overall") or {}
        comp_skill = targets.get("composite_2026_skill", {})
        whiff_skill = targets.get("whiff_rate", {})
        kbb_skill = targets.get("k_minus_bb_rate", {})
        rv_skill = targets.get("run_value_per_100", {})
        diff_block = comps.get(variant_key, {}).get("composite_2026_skill", {})
        rows.append(
            {
                "record_type": "draft_board_variant",
                "variant": variant_key,
                "variant_label": DRAFT_VARIANT_LABELS.get(variant_key, variant_key),
                "n_pitchers": int(comp_skill.get("n", 0)),
                "composite_spearman_rho": round(float(comp_skill.get("spearman_rho", 0.0)), 3),
                "whiff_spearman_rho": round(float(whiff_skill.get("spearman_rho", 0.0)), 3),
                "k_minus_bb_spearman_rho": round(float(kbb_skill.get("spearman_rho", 0.0)), 3),
                "rv100_spearman_rho": round(float(rv_skill.get("spearman_rho", 0.0)), 3),
                "top_quintile_composite_lift": round(float(comp_skill.get("top_quintile_lift", 0.0)), 3),
                "diff_vs_original_composite": (
                    round(float(diff_block["diff"]), 3) if "diff" in diff_block else 0.0
                ),
                "p_value_vs_original_composite": (
                    round(float(diff_block["p_value"]), 3) if "p_value" in diff_block else None
                ),
                "is_significant": bool(diff_block.get("is_significant", False)),
            }
        )

    for lean_key, ldata in draft_bt.get("lean_cohorts", {}).items():
        rows.append(
            {
                "record_type": "draft_board_lean",
                "lean": lean_key,
                "count": int(ldata.get("count", 0)),
                "mean_yoy_whiff_change_pp": round(float(ldata.get("mean_yoy_whiff_change_pp", 0.0)), 2),
                "mean_yoy_k_minus_bb_change_pp": round(float(ldata.get("mean_yoy_k_minus_bb_change_pp", 0.0)), 2),
                "mean_yoy_run_value_per_100_change": round(float(ldata.get("mean_yoy_run_value_per_100_change", 0.0)), 2),
                "mean_2026_composite_skill": round(float(ldata.get("mean_2026_composite_skill", 0.0)), 3),
            }
        )
    return rows


CAUSAL_ESTIMATOR_LABELS = {
    "did": "Matched TWFE DiD",
    "did_velocity_controlled": "Velocity-controlled DiD",
    "aipw": "Cross-fitted DR AIPW",
}


def causal_study_rows(outputs_dir: Path) -> list[dict]:
    path = outputs_dir / "models" / "causal_study.json"
    if not path.is_file():
        return []
    raw = load_json(path)
    rows: list[dict] = []

    counts = raw.get("sample_counts", {})
    balance = raw.get("covariate_balance", {})
    estimators = raw.get("estimators", {})
    refutations = raw.get("refutations", {})
    sensitivity = refutations.get("sensitivity", {})
    interp = raw.get("interpretation", {})

    for outcome_key, outcome_label in (
        ("whiff_rate", "Whiff rate"),
        ("run_value_per_100", "Run value / 100 pitches"),
    ):
        oblock = estimators.get(outcome_key, {})
        sens = sensitivity.get(outcome_key, {})
        verdict = interp.get(f"{outcome_key}_verdict", "unknown")
        for est_key in ("did", "did_velocity_controlled", "aipw"):
            eblock = oblock.get(est_key)
            if not isinstance(eblock, dict):
                continue
            est_sens = sens.get("aipw", sens) if est_key == "aipw" else sens
            rows.append(
                {
                    "record_type": "estimator",
                    "outcome": outcome_key,
                    "outcome_label": outcome_label,
                    "direction": oblock.get("direction"),
                    "estimator": est_key,
                    "estimator_label": CAUSAL_ESTIMATOR_LABELS.get(est_key, est_key),
                    "att": round(float(eblock["att"]), 4),
                    "se": round(float(eblock["se"]), 4),
                    "ci_low": round(float(eblock["ci_low"]), 4),
                    "ci_high": round(float(eblock["ci_high"]), 4),
                    "p_value": round(float(eblock["p_value"]), 4),
                    "n_treated": int(eblock.get("n_treated", 0)),
                    "n_control": int(eblock.get("n_control", 0)),
                    "verdict": verdict,
                    "e_value_point": round(float(est_sens.get("e_value_point", 1.0)), 2),
                    "e_value_ci": round(float(est_sens.get("e_value_ci", 1.0)), 2),
                    "matched_pairs": int(counts.get("matched_pairs", 0)),
                    "max_abs_smd_before": round(float(balance.get("max_abs_smd_before", 0.0)), 3),
                    "max_abs_smd_after": round(float(balance.get("max_abs_smd_after", 0.0)), 3),
                }
            )

    ref_summary = refutations.get("summary", {})
    pre_trend = refutations.get("pre_trend", {})
    placebo = refutations.get("placebo_date", {})
    neg_ctrl = refutations.get("negative_control", {})
    ref_specs = [
        (
            "pre_trend",
            "Pre-trend (2025 H1 vs H2)",
            bool(ref_summary.get("pre_trend_passed", False)),
            f"Whiff p={pre_trend.get('whiff_rate', {}).get('p_value', 1.0):.3f}; RV/100 p={pre_trend.get('run_value_per_100', {}).get('p_value', 1.0):.3f}",
        ),
        (
            "placebo_date",
            "Placebo date (2025-05-15)",
            bool(ref_summary.get("placebo_date_passed", False)),
            f"Whiff p={placebo.get('whiff_rate', {}).get('p_value', 1.0):.3f}; RV/100 p={placebo.get('run_value_per_100', {}).get('p_value', 1.0):.3f}",
        ),
        (
            "negative_control",
            "Negative control (release kinematics)",
            bool(ref_summary.get("negative_control_passed", False)),
            f"Extension p={neg_ctrl.get('release_extension', {}).get('p_value', 1.0):.3f}; FB release_z p={neg_ctrl.get('fb_release_pos_z', {}).get('p_value', 1.0):.3f}",
        ),
    ]
    for check_key, check_label, passed, detail in ref_specs:
        rows.append(
            {
                "record_type": "refutation",
                "check_key": check_key,
                "check_label": check_label,
                "passed": passed,
                "status_label": "PASS (null)" if passed else "FAIL (non-null)",
                "detail": detail,
                "all_refutations_passed": bool(ref_summary.get("all_refutations_passed", False)),
                "summary_note": interp.get("summary", ""),
            }
        )
    return rows


def merge_existing_snapshot(
    new_snapshot: dict,
    existing_snapshot: dict | None,
    preserved_queries: frozenset[str] = PRESERVED_LIVE_QUERIES,
) -> dict:
    """Merge a newly built snapshot with an existing snapshot by preserving live queries verbatim."""
    merged = copy.deepcopy(new_snapshot)
    if not isinstance(existing_snapshot, dict):
        return merged
    existing_queries = existing_snapshot.get("queries")
    if not isinstance(existing_queries, dict):
        return merged
    merged_queries = merged.setdefault("queries", {})
    for query_id in preserved_queries:
        if query_id in existing_queries:
            merged_queries[query_id] = copy.deepcopy(existing_queries[query_id])
    return merged


def starter_forecast_queries(
    outputs_dir: Path,
    mode: str,
    preserved_queries: dict[str, dict] | None = None,
) -> dict:
    preserved = preserved_queries or {}
    specifications = {
        "starter_live_monitor": ("live_monitor.csv", "Live first-forecast outcomes by archived model version; excludes historical backtests", "starter-live-monitor"),
        "pitcher_comparison": ("comparison.csv", "Pitcher comparison: recent observed skill and next-start baseline", "pitcher-comparison"),
        "starter_forecasts": ("upcoming.csv", "Timestamped pregame strikeout baselines for confirmed probable starters", "starter-forecast-table"),
        "starter_forecast_evaluation": ("evaluation.csv", "Fixed out-of-time evaluation of pregame starter strikeout baselines", "starter-forecast-evaluation"),
        "starter_forecast_history": ("forecast_history.csv", "First archived pregame forecast per game and pitcher, with observed outcomes", "starter-forecast-history"),
    }
    queries = {}
    for key, (filename, label, component) in specifications.items():
        if key in PRESERVED_LIVE_QUERIES and key in preserved:
            queries[key] = copy.deepcopy(preserved[key])
            continue
        queries[key] = {
            "rows": dataframe_rows(pd.read_csv(outputs_dir / "forecast" / filename)) if mode == "full" else [],
            "source": {
                "label": label,
                "tables": ["silver.fact_pitch", "silver.fact_game_context"],
                "files": [f"outputs/forecast/{filename}", "outputs/forecast/model_manifest.json"],
                "filters": [
                    "Pregame features use completed games from earlier calendar dates only.",
                    "Model selected on early validation; interval calibrated on separate validation tail.",
                    "Retrospective backtest covers observed first pitchers, not historical probable-starter announcements.",
                    "Prediction intervals target 80% empirical coverage; future coverage is not guaranteed.",
                    "No lineup, injury or weather adjustments; lack of a confirmed future start is not a zero prediction.",
                ],
                "metricDefinitions": [
                    {
                        "label": "Next-start strikeouts",
                        "definition": label,
                        "formula": "Champion: gbdt_poisson_k (LightGBM Poisson regression with pregame workload, matchup, park, velocity, and expected-whiff/hard-hit pitch-model features) paired with adaptive NegBin conformal prediction intervals targeting 80% coverage. Baselines: training league mean, recent_starts shrinkage, workload_opponent, and negbin_glm. MAE = mean(abs(predicted K - actual K)).",
                        "componentIds": [component],
                        "sourceLineage": [{"files": [f"outputs/forecast/{filename}", "outputs/forecast/model_manifest.json"]}],
                    }
                ],
            },
        }
    queries["pitcher_comparison"]["source"]["files"].extend([
        "outputs/fantasy/pitcher_fantasy_radar.csv", "outputs/forecast/upcoming.csv"])
    archives = sorted({row["archive_file"] for row in queries["starter_forecast_history"]["rows"] if row.get("archive_file")})
    if "starter_forecast_history" not in preserved:
        queries["starter_forecast_history"]["source"]["files"].extend(archives)
    if "starter_live_monitor" not in preserved:
        queries["starter_live_monitor"]["source"]["files"].extend(["outputs/forecast/forecast_history.csv", *archives])
        queries["starter_live_monitor"]["source"]["metricDefinitions"] = [{
            "label": "Live forecast monitoring", "definition": "Observed first archived predictions grouped by model version; pending and excluded outcomes never enter error denominators.",
            "formula": "MAE=mean(abs(predicted-actual)); RMSE=sqrt(mean((predicted-actual)^2)); bias=mean(predicted-actual). Coverage uses only observed rows with valid archived bounds. Fewer than 30 observations is labeled limited sample; 30 is a display threshold, not statistical validation.",
            "componentIds": ["starter-live-monitor"]}]
    return queries


def hitter_queries(
    outputs_dir: Path,
    mode: str,
    preserved_queries: dict[str, dict] | None = None,
) -> dict:
    preserved = preserved_queries or {}
    directory = outputs_dir / 'hitters'
    manifest_path = directory / 'manifest.json'
    if mode == 'full' and (manifest_path.exists() or not preserved):
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        manifest = {}
    evaluation_manifest_path = directory / 'evaluation_manifest.json'
    evaluation_manifest = json.loads(evaluation_manifest_path.read_text(encoding='utf-8')) if mode == 'full' and evaluation_manifest_path.exists() else {}
    definitions = {
        'fantasy_hitters': ('radar.json', 'Daily 5x5 hitter opportunity and contact evidence',
                            ['hitters-board', 'hitters-detail', 'hitters-impact', 'hitters-table']),
        'hitter_schedule': ('schedule.json', 'MLB games still scheduled at snapshot time', ['hitters-schedule', 'hitters-board', 'hitters-impact']),
        'hitter_validation': ('evaluation.json', 'Chronological conditional-rate diagnostic', ['hitters-validation']),
        'hitter_metadata': ('manifest.json', 'Separate statistics, roster and schedule cutoffs', ['hitters-method']),
    }
    result = {}
    for key, (filename, label, components) in definitions.items():
        if key in PRESERVED_LIVE_QUERIES and key in preserved:
            result[key] = copy.deepcopy(preserved[key])
            continue
        rows = json.loads((directory / filename).read_text(encoding='utf-8')) if mode == 'full' else []
        if key == 'hitter_metadata':
            rows = [{k: v for k, v in manifest.items() if k not in ('sources', 'caveats', 'coverage')}] if manifest else []
        result[key] = {'rows': rows, 'source': {
            'label': label, 'tables': ['bronze.raw_statcast'],
            'files': [f'outputs/hitters/{filename}', 'outputs/hitters/schedule.json', 'outputs/hitters/manifest.json', 'src/build_fantasy_hitters.py'],
            'urls': [s['url'] for s in (evaluation_manifest if key == 'hitter_validation' else manifest).get('sources', [])] + ['https://baseballsavant.mlb.com/csv-docs'],
            'filters': manifest.get('caveats', []) + ['5x5 categories; daily lineup changes. No fantasy ownership feed.'],
            'metricDefinitions': [{'label': label, 'componentIds': components,
                'definition': 'Official R, HR, RBI, SB, H and AB through the completed Statcast cutoff; tracked quality has its own denominators.',
                'formula': 'Default pace = season count/PA (H/AB for AVG). Empirical Bayes pace learns category-specific prior strength (prior_n) via Method of Moments on pre-window rates and tunes recent-30-day weight on earlier chronological validation windows; categories adopt EB shrinkage only when validation MAE beats naive season pace (otherwise falling back to naive season pace). Planned PA = selected unstarted games * last14 current-team PA/team game (max 5). The player row schedule_json contains the joined reviewed team schedule. AVG impact = planned H - target AVG * planned AB.',
                'sourceLineage': [{'files': [f'outputs/hitters/{filename}']}]}]}}
        if key == 'hitter_validation':
            result[key]['source']['files'].append('outputs/hitters/evaluation_manifest.json')
            result[key]['source']['tables'] = []
            result[key]['source']['metricDefinitions'][0].update(
                definition='Three chronological holdout weeks comparing Naive Season, League Empirical Bayes, and Conditional Empirical Bayes (shrinking toward Ridge-predicted Decision+/Contact+/Power+ process priors) after tuning on earlier validation windows. Results are conditional on observed future playing time.',
                formula='MAE = mean(abs(prior rate * actual future PA or AB - observed next-week count)). Three-way validation gate selects among Naive Season, League EB, and Conditional EB (process-prior shrinkage) per category on earlier chronological validation windows; categories adopt EB only when validation MAE beats naive season pace. Eligibility uses season PA >=100 and recent30 PA >=30 at each origin; zero-future-PA players are excluded.')
    return result


def build_snapshot(
    database_path: Path,
    outputs_dir: Path,
    existing_snapshot: dict | None = None,
) -> dict:
    existing_queries = (
        existing_snapshot.get("queries", {})
        if isinstance(existing_snapshot, dict) and isinstance(existing_snapshot.get("queries"), dict)
        else {}
    )
    preserved_existing = {
        key: existing_queries[key]
        for key in PRESERVED_LIVE_QUERIES
        if key in existing_queries
    }

    connection = duckdb.connect(str(database_path), read_only=True)
    try:
        summary_rows = (
            []
            if SUMMARY_QUERY_ID in preserved_existing
            else compact_pitch_summary_rows(reviewed_rows(connection, PITCH_SUMMARY_SQL))
        )
        location_rows = (
            []
            if LOCATION_QUERY_ID in preserved_existing
            else reviewed_rows(connection, LOCATION_DENSITY_SQL)
        )
        mode, start_season, end_season, configured_start, configured_end = connection.execute(
            "SELECT mode, start_season, end_season, start_date, end_date FROM metadata.pipeline_config"
        ).fetchone()
        actual_start, actual_end = connection.execute(
            "SELECT MIN(game_date), MAX(game_date) FROM silver.fact_pitch"
        ).fetchone()
        whiff_matchup_coverage = connection.execute(
            "SELECT COUNT(matchup_whiff_rate_prior_30_swings)::DOUBLE / COUNT(*) FROM gold.training_pitch_whiff"
        ).fetchone()[0]
        hard_hit_matchup_coverage = connection.execute(
            "SELECT COUNT(matchup_hard_hit_rate_prior_20_batted_balls)::DOUBLE / COUNT(*) FROM gold.training_pitch_hard_hit"
        ).fetchone()[0]
    finally:
        connection.close()

    matchup_coverage = {
        "whiff": float(whiff_matchup_coverage),
        "hard_hit": float(hard_hit_matchup_coverage),
    }
    evaluation_rows = model_evaluation_rows(outputs_dir, matchup_coverage) if mode == "full" else []
    calibration_rows = model_calibration_rows(outputs_dir) if mode == "full" else []
    leaderboard_rows = prediction_leaderboard_rows(outputs_dir) if mode == "full" else []
    prediction_rows = latest_pitch_prediction_rows(outputs_dir) if mode == "full" else []
    diagnostics_rows = model_diagnostics_rows(outputs_dir) if mode == "full" else []
    stuff_location_rows = stuff_location_leaderboard_rows(outputs_dir, top_n=50) if mode == "full" else []
    hitter_process_rows = hitter_process_profile_rows(outputs_dir) if mode == "full" else []
    policy_rows = policy_backtest_rows(outputs_dir) if mode == "full" else []
    causal_rows = causal_study_rows(outputs_dir) if mode == "full" else []
    fantasy_rows = fantasy_pitcher_radar_rows(outputs_dir) if mode == "full" else []
    stream_planner_rows = (
        []
        if STREAM_PLANNER_QUERY_ID in preserved_existing
        else (matchup_stream_planner_rows(outputs_dir) if mode == "full" else [])
    )

    season_label = str(start_season) if start_season == end_season else f"{start_season}-{end_season}"
    caveats = [
        f"Regular-season games only; configured seasons {season_label}.",
        f"Configured window: {configured_start} through {configured_end}.",
        f"Latest reviewed game date available in this snapshot: {actual_end}.",
    ]
    if mode == "sample":
        caveats.append("The sample is descriptive and is not a full-season benchmark.")
    else:
        caveats.append("The active season stops at the latest complete day and excludes postseason games.")

    snapshot = {
        "id": APP_ID,
        "surface": "dashboard",
        "title": "MLB Pitch Intelligence & Fantasy Radar",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "status": "reviewed",
        "filters": [
            {"id": "season", "label": "Season", "field": "season", "defaultValue": "all", "queryIds": [SUMMARY_QUERY_ID, LOCATION_QUERY_ID]},
            {"id": "pitcher", "label": "Pitcher", "field": "pitcher_name", "defaultValue": "all", "queryIds": [SUMMARY_QUERY_ID]},
            {"id": "team", "label": "Team", "field": "pitcher_team", "defaultValue": "all", "queryIds": [SUMMARY_QUERY_ID]},
            {"id": "batterSide", "label": "Batter side", "field": "batter_stand", "defaultValue": "all", "queryIds": [SUMMARY_QUERY_ID, LOCATION_QUERY_ID]},
            {"id": "countState", "label": "Count state", "field": "count_state", "defaultValue": "all", "queryIds": [SUMMARY_QUERY_ID, LOCATION_QUERY_ID]},
            {"id": "pitchFamily", "label": "Pitch family", "field": "pitch_family", "defaultValue": "all", "queryIds": [SUMMARY_QUERY_ID, LOCATION_QUERY_ID]},
        ],
        "queries": {
            **starter_forecast_queries(outputs_dir, mode, preserved_queries=preserved_existing),
            **hitter_queries(outputs_dir, mode, preserved_queries=preserved_existing),
            SUMMARY_QUERY_ID: {
                "rows": summary_rows,
                "reportingField": "last_game_date",
                "source": {
                    "label": f"Reviewed {mode} Statcast pitch summary",
                    "sql": PITCH_SUMMARY_SQL,
                    "tables": ["silver.fact_pitch"],
                    "files": ["database/mlb_pitch_analytics.duckdb"],
                    "filters": [*caveats, PITCH_SUMMARY_ENCODING_NOTE],
                    "metricDefinitions": summary_metric_definitions(),
                },
            },
            LOCATION_QUERY_ID: {
                "rows": location_rows,
                "source": {
                    "label": f"Reviewed {mode} Statcast plate-location density",
                    "sql": LOCATION_DENSITY_SQL,
                    "tables": ["silver.fact_pitch"],
                    "files": ["database/mlb_pitch_analytics.duckdb"],
                    "filters": caveats + ["Pitcher and team filters do not apply to the location-density query."],
                    "metricDefinitions": location_metric_definitions(),
                },
            },
            MODEL_EVALUATION_QUERY_ID: {
                "rows": evaluation_rows,
                "reportingField": "test_end",
                "source": {
                    "label": "Reviewed chronological model evaluation",
                    "tables": ["gold.training_pitch_whiff", "gold.training_pitch_hard_hit"],
                    "files": [
                        "outputs/models/whiff_model_metrics.json",
                        "outputs/models/hard_hit_model_metrics.json",
                    ],
                    "filters": [
                        "2025 trains the models; early 2026 is validation; later 2026 is untouched test.",
                        "Champion selection uses validation, never test performance.",
                        "Whiff uses swings; hard hit uses batted-ball events.",
                        (f"Untouched test window: {evaluation_rows[0]['test_start']} through {evaluation_rows[0]['test_end']}." if evaluation_rows else "Model evaluation is unavailable in sample mode."),
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Log-loss reduction",
                            "definition": "Percent reduction in untouched-test log loss versus the target-specific smoothed group baseline.",
                            "formula": "100 * (baseline_log_loss - model_log_loss) / baseline_log_loss",
                            "componentIds": ["model-lift", "whiff-model-champion", "hard-hit-model-champion"],
                            "sourceLineage": [{"files": ["outputs/models/whiff_model_metrics.json", "outputs/models/hard_hit_model_metrics.json"]}],
                        },
                        {
                            "label": "Expected calibration error",
                            "definition": "Weighted absolute gap between predicted and observed event rates across ten probability bins.",
                            "formula": "SUM(bin_share * ABS(observed_rate - predicted_rate))",
                            "componentIds": ["whiff-calibration-status", "model-calibration"],
                            "sourceLineage": [{"files": ["outputs/models/whiff_model_calibration.csv", "outputs/models/hard_hit_model_calibration.csv"]}],
                        },
                    ],
                },
            },
            MODEL_CALIBRATION_QUERY_ID: {
                "rows": calibration_rows,
                "source": {
                    "label": "Reviewed untouched-test calibration bins",
                    "tables": ["gold.training_pitch_whiff", "gold.training_pitch_hard_hit"],
                    "files": [
                        "outputs/models/whiff_model_calibration.csv",
                        "outputs/models/hard_hit_model_calibration.csv",
                    ],
                    "filters": [
                        "Ten equal-width predicted-probability bins; empty bins are omitted.",
                        "The diagonal reference is a computed identity line where predicted rate equals observed rate.",
                        "Probability calibration (Platt/Beta/Isotonic) is fitted and selected on the chronological validation tail only, then evaluated on untouched test.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Calibration curve",
                            "definition": "Observed event rate versus mean predicted probability within each populated test bin.",
                            "formula": "AVG(target) and AVG(prediction) by predicted-probability bin",
                            "componentIds": ["model-calibration"],
                            "sourceLineage": [{"files": ["outputs/models/whiff_model_calibration.csv", "outputs/models/hard_hit_model_calibration.csv"]}],
                        }
                    ],
                },
            },
            MODEL_LEADERBOARD_QUERY_ID: {
                "rows": leaderboard_rows,
                "reportingField": "last_game_date",
                "source": {
                    "label": "Reviewed champion-model player and pitch-type rankings",
                    "tables": ["gold.training_pitch_whiff", "gold.training_pitch_hard_hit"],
                    "files": [
                        "outputs/predictions/model_leaderboards.csv",
                        "outputs/predictions/prediction_manifest.json",
                    ],
                    "filters": [
                        "Rankings use only the untouched chronological test window.",
                        "Whiff rankings require at least 100 swings per pitcher and 500 swings per pitch type.",
                        "Hard-hit rankings require at least 50 batted-ball events per pitcher and 200 per pitch type.",
                        "Positive model edge means better than the target-wide expected rate: more whiffs or fewer hard hits allowed.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Model-expected rate",
                            "definition": "Mean champion-model probability across the entity's eligible test events.",
                            "formula": "AVG(predicted_probability)",
                            "componentIds": ["model-leaderboard-chart", "model-leaderboard-table"],
                            "sourceLineage": [{"files": ["outputs/predictions/model_leaderboards.csv"]}],
                        },
                        {
                            "label": "Model edge",
                            "definition": "Target-direction-adjusted difference from the test-window average expected rate, in percentage points.",
                            "formula": "whiff: entity_expected - overall_expected; hard hit: overall_expected - entity_expected",
                            "componentIds": ["model-leaderboard-chart", "model-leaderboard-table"],
                            "sourceLineage": [{"files": ["outputs/predictions/model_leaderboards.csv"]}],
                        },
                    ],
                },
            },
            PITCH_PREDICTIONS_QUERY_ID: {
                "rows": prediction_rows,
                "reportingField": "game_date",
                "source": {
                    "label": "Latest champion-model pitch scores from the untouched test window",
                    "tables": ["gold.training_pitch_whiff", "gold.training_pitch_hard_hit"],
                    "files": [
                        "outputs/predictions/whiff_test_predictions.parquet",
                        "outputs/predictions/hard_hit_test_predictions.parquet",
                    ],
                    "filters": [
                        "The dashboard embeds the latest 250 scored events per target; the parquet artifacts retain every test row.",
                        "Whiff probability is conditional on a recorded swing; hard-hit probability is conditional on a batted-ball event.",
                        "These are post-release pitch-quality scores, not pre-pitch forecasts or game-winner predictions.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Pitch event probability",
                            "definition": "Champion-model probability for the target-specific eligible event.",
                            "formula": "calibrated LightGBM whiff (Platt) or hard-hit (Beta) champion predict_proba",
                            "componentIds": ["latest-pitch-predictions"],
                            "sourceLineage": [{"files": ["outputs/predictions/whiff_test_predictions.parquet", "outputs/predictions/hard_hit_test_predictions.parquet"]}],
                        }
                    ],
                },
            },
            MODEL_DIAGNOSTICS_QUERY_ID: {
                "rows": diagnostics_rows,
                "source": {
                    "label": "SHAP feature-group attribution, subgroup slice errors, and covariate drift audit",
                    "tables": ["gold.training_pitch_whiff", "gold.training_pitch_hard_hit"],
                    "files": ["outputs/models/model_diagnostics.json", "evidence/ds-evaluation/model_diagnostics.json"],
                    "filters": [
                        "TreeSHAP attributions computed on 10,000-pitch seeded untouched-test samples per target.",
                        "Feature groups partition every model feature into Location, Prior Form, Stuff & Physics, Context, and Sequencing.",
                        "Covariate drift monitors Population Stability Index (PSI) across 2025 training to 2026 test/recent windows; PSI < 0.10 indicates stable distributions.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "SHAP group share",
                            "definition": "Share of total mean absolute TreeSHAP value attributed to each semantic feature group on the untouched test sample.",
                            "formula": "100 * SUM_group(mean(|SHAP_j|)) / SUM_all(mean(|SHAP_j|))",
                            "componentIds": ["model-shap-groups", "model-drift-badge"],
                            "sourceLineage": [{"files": ["outputs/models/model_diagnostics.json"]}],
                        },
                        {
                            "label": "Population Stability Index (PSI)",
                            "definition": "Symmetric divergence measuring feature distribution shift between 2025 training and 2026 test/recent windows.",
                            "formula": "SUM((actual_share - expected_share) * ln(actual_share / expected_share))",
                            "componentIds": ["model-drift-badge"],
                            "sourceLineage": [{"files": ["outputs/models/model_diagnostics.json"]}],
                        },
                    ],
                },
            },
            STUFF_LOCATION_QUERY_ID: {
                "rows": stuff_location_rows,
                "reportingField": "last_game_date",
                "source": {
                    "label": "Stuff+, Location+, and Pitching+ expected run-value leaderboard (top 50 qualified)",
                    "tables": ["gold.training_pitch_run_value"],
                    "files": ["outputs/predictions/stuff_location_leaderboard.csv", "outputs/models/run_value_model_metrics.json"],
                    "filters": [
                        "Untouched chronological test window; league mean = 100 and +10 points = 1 standard deviation better than league average (lower expected run value).",
                        "Stuff+ uses release/trajectory physics only; Location+ uses plate-location and count features; Pitching+ combines both.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Stuff+ / Location+ / Pitching+",
                            "definition": "Standardized expected run-value grades on a 100-mean scale where higher values indicate stronger run prevention.",
                            "formula": "100 + 10 * (-(predicted_delta_run_exp - mean_train) / sd_train)",
                            "componentIds": ["stuff-location-table"],
                            "sourceLineage": [{"files": ["outputs/predictions/stuff_location_leaderboard.csv", "outputs/models/run_value_model_metrics.json"]}],
                        }
                    ],
                },
            },
            HITTER_PROCESS_QUERY_ID: {
                "rows": hitter_process_rows,
                "source": {
                    "label": "Hitter Process+ profiles: SEAGER Decision+, Contact+, and Power+ with Statcast bat tracking",
                    "tables": ["gold.training_hitter_process"],
                    "files": [
                        "outputs/predictions/hitter_process_leaderboard.csv",
                        "outputs/models/hitter_process_manifest.json",
                    ],
                    "filters": [
                        "2026 Season (through 2026-09-22); includes batters with >= 50 seen pitches, with qualified_leaderboard=true at >= 200 pitches.",
                        "League mean = 100 and +10 points = 1 standard deviation better than league average across qualified hitters.",
                        "Decision+ (SEAGER-style pitch selection run value), Contact+ (swing contact above pitch/bat-tracking expectation), Power+ (expected xwOBAcon from swing mechanics and prior history), and Process+ composite.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Decision+ / Contact+ / Power+ / Process+",
                            "definition": "Standardized hitter process grades (100 = league mean, +10 = +1 SD) separating pitch selection, bat-to-ball contact skill, and batted-ball power mechanics.",
                            "formula": "Empirical-Bayes shrunk batter residuals standardized to 100 + 10 * z on qualified batters; Process+ combines Decision+, Contact+, and Power+.",
                            "componentIds": ["hitters-process-quadrant", "hitters-detail"],
                            "sourceLineage": [
                                {
                                    "files": [
                                        "outputs/predictions/hitter_process_leaderboard.csv",
                                        "outputs/models/hitter_process_manifest.json",
                                    ]
                                }
                            ],
                        }
                    ],
                },
            },
            POLICY_BACKTEST_QUERY_ID: {
                "rows": policy_rows,
                "source": {
                    "label": "Offline streaming policy backtest and 2025-to-2026 Draft Board validation",
                    "tables": ["silver.fact_pitch"],
                    "files": ["outputs/models/policy_backtest.json", "evidence/ds-evaluation/policy_backtest.json"],
                    "filters": [
                        "Streaming backtest evaluates weekly top-K non-ace picks (K=3, 5, 10) across 13 untouched 2026 test weeks with 1,000-draw week-clustered bootstrap CIs.",
                        "Draft Board validation scores 2025 skill boards against realized 2026 outcomes (n=321 qualified pitchers) using out-of-fold 2025 model predictions.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Offline policy lift",
                            "definition": "Realized weekly strikeout and run-value outcomes of candidate streaming policies versus naive observed-K selection.",
                            "formula": "Mean realized strikeouts and run value per 100 pitches across selected weekly starts; 95% CIs via week-clustered bootstrap",
                            "componentIds": ["policy-causal-summary"],
                            "sourceLineage": [{"files": ["outputs/models/policy_backtest.json"]}],
                        }
                    ],
                },
            },
            CAUSAL_STUDY_QUERY_ID: {
                "rows": causal_rows,
                "source": {
                    "label": "Quasi-experimental causal study of pitch-arsenal additions (2025 to 2026)",
                    "tables": ["silver.fact_pitch"],
                    "files": ["outputs/models/causal_study.json", "evidence/ds-evaluation/causal_study.json"],
                    "filters": [
                        "Matched 1:1 Mahalanobis + propensity-caliper panel (79 treated, 79 control; max |SMD| reduced from 0.436 to 0.057).",
                        "Evaluates Matched TWFE DiD, velocity-controlled DiD, and 5-fold cross-fitted Doubly Robust AIPW with pre-trend, placebo-date, negative-control, and E-value checks.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Average Treatment Effect on the Treated (ATT)",
                            "definition": "Estimated 2025-to-2026 shift in whiff rate or run value per 100 pitches among pitchers who added a qualifying new pitch type.",
                            "formula": "TWFE DiD (pitcher-clustered SE) and cross-fitted DR AIPW (influence-function SE); negative-control kinematics check flags arm-slot confounding",
                            "componentIds": ["policy-causal-summary"],
                            "sourceLineage": [{"files": ["outputs/models/causal_study.json"]}],
                        }
                    ],
                },
            },
            FANTASY_RADAR_QUERY_ID: {
                "rows": fantasy_rows,
                "reportingField": "window_end",
                "source": {
                    "label": "Reviewed recent-form fantasy pitching radar",
                    "tables": ["silver.fact_pitch", "gold.training_pitch_whiff", "gold.training_pitch_hard_hit"],
                    "files": [
                        "outputs/fantasy/pitcher_fantasy_radar.csv",
                        "outputs/fantasy/fantasy_radar_manifest.json",
                        "outputs/predictions/whiff_recent_predictions.parquet",
                        "outputs/predictions/hard_hit_recent_predictions.parquet",
                    ],
                    "filters": [
                        "Skills-based fantasy decision support, not projected fantasy points or a roster-availability feed.",
                        "Profiles combine model-expected whiff and hard-hit suppression with recent K-BB%, chase rate, and walk suppression.",
                        "Seven-, fourteen-, and thirty-day windows use visible workload and model-score minimums.",
                        "Wins, saves, earned runs, official innings pitched, opponent schedules, and roster availability are not available in this source.",
                        "Role is inferred from recent pitches per game and is not an official roster designation.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Fantasy skill signal",
                            "definition": "A zero-to-100 weighted percentile score for recent pitching skills. It is a comparison signal, not projected league points.",
                            "formula": "Roto balance: 25% expected whiff + 25% expected hard-hit suppression + 25% K-BB + 15% chase + 10% walk suppression; alternate profiles change these documented weights.",
                            "componentIds": ["fantasy-insight-board", "fantasy-qualified-pool", "fantasy-high-skill-pool", "fantasy-rising-pool", "fantasy-starter-pool", "fantasy-radar-chart", "fantasy-radar-table"],
                            "sourceLineage": [{"files": ["outputs/fantasy/pitcher_fantasy_radar.csv", "outputs/fantasy/fantasy_radar_manifest.json"]}],
                        },
                        {
                            "label": "Expected whiff rate",
                            "definition": "Mean calibrated champion-model whiff probability across recorded swings in the selected recent window.",
                            "formula": "AVG(calibrated_whiff_probability)",
                            "componentIds": ["fantasy-radar-table"],
                            "sourceLineage": [{"files": ["outputs/predictions/whiff_recent_predictions.parquet"]}],
                        },
                        {
                            "label": "Expected hard-hit rate allowed",
                            "definition": "Mean hard-hit champion probability across batted-ball events in the selected recent window; lower is better.",
                            "formula": "AVG(hard_hit_probability)",
                            "componentIds": ["fantasy-radar-table"],
                            "sourceLineage": [{"files": ["outputs/predictions/hard_hit_recent_predictions.parquet"]}],
                        },
                        {
                            "label": "Underlying skill gap",
                            "definition": "A research flag comparing model-expected whiff and hard-hit rates with observed rates in the same window. Positive means the two model expectations are collectively stronger than the recent observed results.",
                            "formula": "0.5 * ((expected_whiff_rate - observed_whiff_rate) + (observed_hard_hit_rate - expected_hard_hit_rate)) * 100",
                            "componentIds": ["fantasy-insight-board", "fantasy-radar-table"],
                            "sourceLineage": [{"files": ["outputs/fantasy/pitcher_fantasy_radar.csv"]}],
                        },
                        {
                            "label": "Sample strength",
                            "definition": "The smallest qualifying-event multiple across pitches, batters faced, scored swings, and scored batted-ball events. Labels describe evidence volume, not model certainty.",
                            "formula": "MIN(actual_count / window_minimum) across four qualification gates",
                            "componentIds": ["fantasy-insight-board", "fantasy-radar-table"],
                            "sourceLineage": [{"files": ["outputs/fantasy/pitcher_fantasy_radar.csv", "outputs/fantasy/fantasy_radar_manifest.json"]}],
                        },
                    ],
                },
            },
            STREAM_PLANNER_QUERY_ID: {
                "rows": stream_planner_rows,
                "reportingField": "game_date",
                "source": {
                    "label": "Upcoming matchup-aware fantasy pitching stream planner",
                    "tables": ["silver.fact_pitch", "silver.fact_game_context"],
                    "files": [
                        "outputs/fantasy/matchup_stream_planner.csv",
                        "outputs/fantasy/matchup_stream_planner_manifest.json",
                        "outputs/fantasy/pitcher_fantasy_radar.csv",
                        "data/game_context/mlb_venues.parquet",
                    ],
                    "urls": [
                        "https://statsapi.mlb.com/api/v1/schedule",
                        "https://api.open-meteo.com/v1/forecast",
                        "https://support.espn.com/hc/en-us/articles/360003946651-Scoring-Formats",
                        "https://help.yahoo.com/kb/fantasy-baseball/SLN6785.html",
                    ],
                    "filters": [
                        "Upcoming seven-day regular-season schedule from MLB Stats API; completed and in-progress games are omitted.",
                        "Probable pitchers are displayed only when present in the schedule response; TBD rotation slots are never inferred.",
                        "Pitcher skill uses the current 14-day fantasy radar profile; opponent tendencies use the most recent 30 complete data days.",
                        "Weather is the Open-Meteo hourly forecast nearest scheduled first pitch and is used only as a risk flag.",
                        "League Strategy Lab is a client-side scenario overlay: Categories uses the selected skill profile; Points skill proxy blends 60% selected profile with 40% strikeout upside before an optional risk haircut.",
                        "Player Pool Manager labels are user-supplied and stored only in local browser storage; they filter the workspace without changing reviewed source rows or model scores.",
                        "Roster availability, league rules, confirmed roof status, and late rotation changes remain outside this source.",
                    ],
                    "metricDefinitions": [
                        {
                            "label": "Stream score",
                            "definition": "A zero-to-100 research ranking for confirmed probable pitchers with a qualifying recent skill score. It is not projected fantasy points or a start guarantee.",
                            "formula": "65% recent pitcher skill + 25% opponent batting tendency + 10% historical park contact suppression; optional context is renormalized when unavailable",
                            "componentIds": ["stream-confirmed-probables", "stream-scored-matchups", "stream-strong-options", "stream-planner-chart", "stream-planner-table"],
                            "sourceLineage": [{"files": ["outputs/fantasy/matchup_stream_planner.csv", "outputs/fantasy/matchup_stream_planner_manifest.json"]}],
                        },
                        {
                            "label": "Personalized fit",
                            "definition": "A zero-to-100 scenario ranking layered on the unchanged Stream Score. It helps shortlist research under selected league and risk preferences; it is not projected fantasy points.",
                            "formula": "Categories: selected-profile Stream Score. Points skill proxy: 60% selected-profile score + 40% strikeout-upside score. Low risk subtracts 8/4/3 for elevated-rain/roof-decision/weather-watch, 4/2 for qualified/solid sample, and 3 for cooling. Balanced risk subtracts 4/2/1, 2/1, and 1 respectively. High risk subtracts zero.",
                            "componentIds": ["stream-strong-options", "stream-planner-chart", "stream-planner-table"],
                            "sourceLineage": [{"files": ["outputs/fantasy/matchup_stream_planner.csv"]}],
                        },
                        {
                            "label": "Player pool status",
                            "definition": "A user-maintained browser-local label for an upcoming pitcher: Available, My roster, Watchlist, Unavailable, or Unclassified. It is not sourced from a fantasy platform.",
                            "formula": "User selection keyed by MLB pitcher ID in local browser storage; default is Unclassified",
                            "componentIds": ["stream-player-pool", "stream-planner-chart", "stream-planner-table"],
                        },
                        {
                            "label": "Opponent matchup signal",
                            "definition": "Pitcher-favorable percentile blend of the opponent's recent strikeout, walk, and hard-hit batting rates.",
                            "formula": "50% strikeout favorability + 25% walk suppression favorability + 25% hard-hit suppression favorability",
                            "componentIds": ["stream-planner-chart", "stream-planner-table"],
                            "sourceLineage": [{"tables": ["silver.fact_pitch"]}],
                        },
                        {
                            "label": "Weather risk",
                            "definition": "Forecast and roof-context flag nearest scheduled first pitch. It does not change the base Stream Score, but low- and balanced-risk Personalized Fit scenarios can apply a transparent haircut.",
                            "formula": "Open-Meteo precipitation probability thresholds with MLB venue roof type",
                            "componentIds": ["stream-weather-flags", "stream-planner-table"],
                            "sourceLineage": [{"urls": ["https://api.open-meteo.com/v1/forecast"], "files": ["data/game_context/mlb_venues.parquet"]}],
                        },
                    ],
                },
            },
        },
        "coverage": {
            "configuredStart": str(configured_start),
            "configuredEnd": str(configured_end),
            "actualStart": str(actual_start),
            "actualEnd": str(actual_end),
        },
    }
    if existing_snapshot is not None:
        return merge_existing_snapshot(snapshot, existing_snapshot)
    return snapshot


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build reviewed data for the MLB dashboard.")
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument(
        "--merge-existing-snapshot",
        action="store_true",
        help=(
            "Preserve live archive, schedule, hitter, and pitch-summary queries verbatim "
            "from the existing dashboard snapshot while updating model and evaluation queries."
        ),
    )
    parser.add_argument(
        "--existing-snapshot",
        default=None,
        help="Optional path to an existing snapshot JSON to merge from (defaults to output path).",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    database_path = project_path(config["paths"]["database"])
    outputs_dir = project_path(config["paths"]["outputs_dir"])
    output_path = project_path(config["paths"].get("dashboard_snapshot", "dashboard/src/data.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing_snapshot = None
    if args.merge_existing_snapshot:
        existing_path = project_path(args.existing_snapshot) if args.existing_snapshot else output_path
        if args.existing_snapshot and not existing_path.is_file():
            raise FileNotFoundError(f"Existing snapshot not found: {existing_path}")
        if existing_path.is_file():
            existing_snapshot = load_json(existing_path)

    snapshot = build_snapshot(database_path, outputs_dir, existing_snapshot=existing_snapshot)
    temporary = output_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(output_path)
    print(
        "Dashboard snapshot: "
        f"{len(snapshot['queries'][SUMMARY_QUERY_ID]['rows']):,} summary rows, "
        f"{len(snapshot['queries'][LOCATION_QUERY_ID]['rows']):,} location rows -> {output_path}"
        f"; {len(snapshot['queries'][MODEL_EVALUATION_QUERY_ID]['rows']):,} model rows"
        f"; {len(snapshot['queries'][MODEL_CALIBRATION_QUERY_ID]['rows']):,} calibration rows"
        f"; {len(snapshot['queries'][MODEL_LEADERBOARD_QUERY_ID]['rows']):,} leaderboard rows"
        f"; {len(snapshot['queries'][PITCH_PREDICTIONS_QUERY_ID]['rows']):,} latest prediction rows"
        f"; {len(snapshot['queries'][MODEL_DIAGNOSTICS_QUERY_ID]['rows']):,} diagnostics rows"
        f"; {len(snapshot['queries'][STUFF_LOCATION_QUERY_ID]['rows']):,} stuff/location rows"
        f"; {len(snapshot['queries'][HITTER_PROCESS_QUERY_ID]['rows']):,} hitter process rows"
        f"; {len(snapshot['queries'][POLICY_BACKTEST_QUERY_ID]['rows']):,} policy rows"
        f"; {len(snapshot['queries'][CAUSAL_STUDY_QUERY_ID]['rows']):,} causal rows"
        f"; {len(snapshot['queries'][FANTASY_RADAR_QUERY_ID]['rows']):,} fantasy radar rows"
        f"; {len(snapshot['queries'][STREAM_PLANNER_QUERY_ID]['rows']):,} stream planner rows"
    )


if __name__ == "__main__":
    from src.artifact_lineage import run_versioned
    run_versioned("build_dashboard_snapshot", main)
