from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.common import PROJECT_ROOT, load_config, project_path

MAX_EVIDENCE_BYTES = 500_000
MAX_HITTER_PROCESS_SUMMARY_BYTES = 80_000
SCHEMA_VERSION = "1.0.0"

EXPECTED_MANIFESTS = (
    "model_evaluation_summary.json",
    "model_diagnostics.json",
    "start_forecast_summary.json",
    "hitter_eb_validation.json",
    "hitter_process_summary.json",
    "policy_backtest.json",
    "causal_study.json",
)


def _portable_path(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    root_str = str(PROJECT_ROOT).rstrip("/") + "/"
    if value.startswith(root_str):
        return value[len(root_str):]
    return value


def _sanitize_strict(value: Any, path: str = "$") -> Any:
    """Recursively convert numpy/pandas scalars and reject NaN/Infinity values."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return float(value)
    if hasattr(value, "item") and callable(value.item):
        return _sanitize_strict(value.item(), path=path)
    if isinstance(value, dict):
        return {
            str(k): _sanitize_strict(v, path=f"{path}.{k}")
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _sanitize_strict(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    raise TypeError(f"Unsupported value type at {path}: {type(value).__name__}")


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required pipeline artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _compact_pitch_target_manifest(raw: dict[str, Any]) -> dict[str, Any]:
    oof = raw.get("oof_artifacts")
    compact_oof = None
    if isinstance(oof, dict):
        compact_oof = {
            k: _portable_path(v) if k.endswith("_path") else v
            for k, v in oof.items()
        }
    return {
        "generated_at_utc": raw.get("generated_at_utc"),
        "source_table": raw.get("source_table"),
        "prediction_horizon": raw.get("prediction_horizon"),
        "target": raw.get("target"),
        "seasons": raw.get("seasons"),
        "evaluation_boundaries": raw.get("evaluation_boundaries"),
        "split": raw.get("split"),
        "champion": raw["champion"],
        "champion_base_model": raw.get("champion_base_model", raw["champion"]),
        "champion_selection": raw.get("champion_selection"),
        "probability_calibration": raw.get("probability_calibration"),
        "lightgbm_expanding_cv": raw.get("lightgbm_expanding_cv"),
        "physics_ablation": raw.get("physics_ablation"),
        "lightgbm_vs_hgb": raw.get("lightgbm_vs_hgb"),
        "test_bootstrap_vs_baseline": raw.get("test_bootstrap_vs_baseline"),
        "test_bootstrap_vs_runner_up": raw.get("test_bootstrap_vs_runner_up"),
        "champion_test_log_loss_improvement_pct_vs_baseline": raw.get(
            "champion_test_log_loss_improvement_pct_vs_baseline"
        ),
        "oof_artifacts": compact_oof,
        "metrics": raw["metrics"],
    }


def build_model_evaluation_summary(outputs_dir: Path) -> dict[str, Any]:
    whiff_raw = _load_json(outputs_dir / "models" / "whiff_model_metrics.json")
    hard_hit_raw = _load_json(outputs_dir / "models" / "hard_hit_model_metrics.json")
    run_value_raw = _load_json(outputs_dir / "models" / "run_value_model_metrics.json")

    sl_path = outputs_dir / "predictions" / "stuff_location_leaderboard.csv"
    if not sl_path.is_file():
        raise FileNotFoundError(f"Required pipeline artifact not found: {sl_path}")
    sl_df = pd.read_csv(sl_path).sort_values("rank").head(15)
    top15_rows: list[dict[str, Any]] = []
    for rec in sl_df.to_dict(orient="records"):
        cleaned: dict[str, Any] = {}
        for k, v in rec.items():
            if pd.isna(v):
                cleaned[k] = None
            elif k in ("rank", "pitcher_id", "pitches"):
                cleaned[k] = int(v)
            elif isinstance(v, (int, float)):
                cleaned[k] = float(v)
            else:
                cleaned[k] = str(v)
        top15_rows.append(cleaned)

    run_value_compact = {
        "generated_at_utc": run_value_raw.get("generated_at_utc"),
        "source_table": run_value_raw.get("source_table"),
        "prediction_horizon": run_value_raw.get("prediction_horizon"),
        "target": run_value_raw.get("target"),
        "seasons": run_value_raw.get("seasons"),
        "evaluation_boundaries": run_value_raw.get("evaluation_boundaries"),
        "split": run_value_raw.get("split"),
        "selected_models": run_value_raw.get("selected_models"),
        "plus_calibration": run_value_raw.get("plus_calibration"),
        "test_bootstraps": run_value_raw.get("test_bootstraps"),
        "metrics": run_value_raw.get("metrics"),
    }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "whiff": _compact_pitch_target_manifest(whiff_raw),
        "hard_hit": _compact_pitch_target_manifest(hard_hit_raw),
        "run_value": run_value_compact,
        "stuff_location_leaderboard_top15": top15_rows,
    }
    _validate_model_evaluation_summary(summary)
    return summary


def _validate_model_evaluation_summary(payload: dict[str, Any]) -> None:
    for target in ("whiff", "hard_hit"):
        block = payload.get(target)
        if not isinstance(block, dict):
            raise ValueError(f"model_evaluation_summary missing {target}")
        champ = block.get("champion")
        if not champ or champ not in block.get("metrics", {}):
            raise ValueError(f"model_evaluation_summary.{target} champion missing from metrics")
    if not isinstance(payload.get("run_value", {}).get("metrics"), dict):
        raise ValueError("model_evaluation_summary missing run_value.metrics")
    if not isinstance(payload.get("stuff_location_leaderboard_top15"), list):
        raise ValueError("model_evaluation_summary missing stuff_location_leaderboard_top15")


def build_model_diagnostics_summary(outputs_dir: Path) -> dict[str, Any]:
    raw = _load_json(outputs_dir / "models" / "model_diagnostics.json")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": raw.get("generated_at_utc") or datetime.now(timezone.utc).isoformat(),
        "sample_size": raw.get("sample_size"),
        "seed": raw.get("seed"),
        "evaluation_boundaries": raw.get("evaluation_boundaries"),
        "semantic_feature_groups": raw.get("semantic_feature_groups"),
        "shap_feature_groups": raw["shap_feature_groups"],
        "slice_metrics": raw["slice_metrics"],
        "feature_drift": raw["feature_drift"],
        "monthly_calibration_drift": raw["monthly_calibration_drift"],
    }
    _validate_model_diagnostics_summary(summary)
    return summary


def _validate_model_diagnostics_summary(payload: dict[str, Any]) -> None:
    for key in ("shap_feature_groups", "slice_metrics", "feature_drift", "monthly_calibration_drift"):
        if key not in payload or not isinstance(payload[key], dict):
            raise ValueError(f"model_diagnostics missing {key}")
    for target in ("whiff", "hard_hit"):
        if target not in payload["shap_feature_groups"]:
            raise ValueError(f"model_diagnostics.shap_feature_groups missing {target}")
        if target not in payload["slice_metrics"]:
            raise ValueError(f"model_diagnostics.slice_metrics missing {target}")


def build_start_forecast_summary(outputs_dir: Path) -> dict[str, Any]:
    manifest = _load_json(outputs_dir / "forecast" / "model_manifest.json")
    eval_path = outputs_dir / "forecast" / "evaluation.csv"
    if not eval_path.is_file():
        raise FileNotFoundError(f"Required pipeline artifact not found: {eval_path}")
    eval_df = pd.read_csv(eval_path)
    models: list[dict[str, Any]] = []
    for rec in eval_df.to_dict(orient="records"):
        row: dict[str, Any] = {}
        for k, v in rec.items():
            if pd.isna(v):
                row[k] = None
            elif k in ("is_selected", "mae_diff_significant"):
                row[k] = bool(v)
            elif k in ("rows", "bootstrap_n_clusters"):
                row[k] = int(v)
            elif isinstance(v, (int, float)):
                row[k] = float(v)
            else:
                row[k] = str(v)
        models.append(row)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion": manifest["champion"],
        "interval_method": manifest.get("interval_method"),
        "interval_nominal": manifest.get("interval_nominal"),
        "interval_radius": manifest.get("interval_radius"),
        "q_scaled": manifest.get("q_scaled"),
        "negbin_alpha": manifest.get("negbin_alpha"),
        "bayes_interval_width_80": manifest.get("bayes_interval_width_80"),
        "selection_end": manifest.get("selection_end"),
        "calibration_start": manifest.get("calibration_start"),
        "calibration_end": manifest.get("calibration_end"),
        "calibration_rows": manifest.get("calibration_rows"),
        "boundaries": manifest.get("boundaries"),
        "pitch_model_features_available": manifest.get("pitch_model_features_available"),
        "population": manifest.get("population"),
        "limitations": manifest.get("limitations"),
        "dataset": manifest.get("dataset"),
        "model_version": manifest.get("model_version"),
        "bootstrap_vs_recent_starts": manifest.get("bootstrap_vs_recent_starts"),
        "models": models,
        "monthly_test_metrics": manifest.get("monthly_test_metrics", []),
    }
    _validate_start_forecast_summary(summary)
    return summary


def _validate_start_forecast_summary(payload: dict[str, Any]) -> None:
    if not payload.get("champion"):
        raise ValueError("start_forecast_summary missing champion")
    models = payload.get("models")
    if not isinstance(models, list) or len(models) < 1:
        raise ValueError("start_forecast_summary must contain at least one model evaluation row")
    model_names = {row.get("model") for row in models}
    if payload["champion"] not in model_names:
        raise ValueError(f"start_forecast_summary champion {payload['champion']} not in models")


def build_hitter_eb_validation_summary(outputs_dir: Path) -> dict[str, Any]:
    rows = _load_json(outputs_dir / "hitters" / "evaluation.json")
    manifest_path = outputs_dir / "hitters" / "evaluation_manifest.json"
    eval_manifest = _load_json(manifest_path) if manifest_path.is_file() else {}

    categories: list[dict[str, Any]] = []
    for row in rows:
        smoothed = float(row["smoothed_mae"])
        season = float(row["season_mae"])
        adopted_eb = bool(row.get("adopted_eb", False))
        selected_method = (
            str(row["selected_method"])
            if row.get("selected_method") is not None
            else ("eb_league" if adopted_eb else "naive_season")
        )
        mae_delta_selected = (
            float(row["mae_delta_selected_minus_season"])
            if row.get("mae_delta_selected_minus_season") is not None
            else (smoothed - season)
        )
        categories.append(
            {
                "metric": str(row["metric"]),
                "player_weeks": int(row["player_weeks"]),
                "smoothed_mae": smoothed,
                "season_mae": season,
                "eb_league_mae": (
                    float(row["eb_league_mae"])
                    if row.get("eb_league_mae") is not None
                    else None
                ),
                "eb_conditional_mae": (
                    float(row["eb_conditional_mae"])
                    if row.get("eb_conditional_mae") is not None
                    else None
                ),
                "selected_method": selected_method,
                "mae_delta_eb_minus_season": smoothed - season,
                "mae_delta_selected_minus_season": mae_delta_selected,
                "prior_n": float(row["prior_n"]) if row.get("prior_n") is not None else None,
                "conditional_prior_n": (
                    float(row["conditional_prior_n"])
                    if row.get("conditional_prior_n") is not None
                    else None
                ),
                "conditional_alpha": (
                    float(row["conditional_alpha"])
                    if row.get("conditional_alpha") is not None
                    else None
                ),
                "recent_weight": (
                    float(row["recent_weight"]) if row.get("recent_weight") is not None else None
                ),
                "adopted_eb": adopted_eb,
                "validation_windows": row.get("validation_windows"),
                "windows": row.get("windows"),
                "scope": row.get("scope"),
            }
        )

    adopted_count = sum(1 for c in categories if c["adopted_eb"])
    adopted_conditional_count = sum(
        1 for c in categories if c["selected_method"] == "eb_conditional"
    )
    adopted_league_eb_count = sum(
        1 for c in categories if c["selected_method"] == "eb_league"
    )
    improved_or_tied = sum(1 for c in categories if c["smoothed_mae"] <= c["season_mae"] + 1e-12)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": eval_manifest.get("generated_at_utc")
        or datetime.now(timezone.utc).isoformat(),
        "data_through": eval_manifest.get("data_through"),
        "method": eval_manifest.get("method", "conditional-rate-eb-v3"),
        "validation_windows": eval_manifest.get("validation_windows"),
        "scope": eval_manifest.get("scope"),
        "summary": {
            "total_categories": len(categories),
            "adopted_eb_count": adopted_count,
            "adopted_conditional_count": adopted_conditional_count,
            "adopted_league_eb_count": adopted_league_eb_count,
            "improved_or_tied_count": improved_or_tied,
        },
        "categories": categories,
    }
    _validate_hitter_eb_validation_summary(summary)
    return summary


def _validate_hitter_eb_validation_summary(payload: dict[str, Any]) -> None:
    cats = payload.get("categories")
    if not isinstance(cats, list) or len(cats) == 0:
        raise ValueError("hitter_eb_validation must contain category rows")
    for row in cats:
        for req in (
            "metric",
            "smoothed_mae",
            "season_mae",
            "prior_n",
            "recent_weight",
            "adopted_eb",
            "selected_method",
            "mae_delta_selected_minus_season",
        ):
            if req not in row:
                raise ValueError(f"hitter_eb_validation category missing {req}")


def _compact_hitter_step(step: dict[str, Any]) -> dict[str, Any]:
    features = step.get("features") or []
    return {
        "selected_model_family": step.get("selected_model_family"),
        "feature_count": len(features),
        "features": list(features),
        "validation": step.get("validation"),
        "test": step.get("test"),
    }


def _compact_ablation_block(
    block: dict[str, Any],
    *,
    include_scoring_step: bool = False,
    include_calibration: bool = True,
) -> dict[str, Any]:
    steps = block.get("steps") or {}
    compact: dict[str, Any] = {
        "champion_step": block["champion_step"],
    }
    if include_scoring_step:
        compact["scoring_step"] = block.get("scoring_step", block["champion_step"])
    compact["parsimony_selection"] = block.get("parsimony_selection")
    compact["steps"] = {
        str(name): _compact_hitter_step(step_data)
        for name, step_data in steps.items()
    }
    compact["test_bootstraps"] = block.get("test_bootstraps")
    if include_calibration and "calibration" in block:
        compact["calibration"] = block.get("calibration")
    return compact


def build_hitter_process_summary(outputs_dir: Path) -> dict[str, Any]:
    raw = _load_json(outputs_dir / "models" / "hitter_process_manifest.json")

    lb_path = outputs_dir / "predictions" / "hitter_process_leaderboard.csv"
    if not lb_path.is_file():
        raise FileNotFoundError(f"Required pipeline artifact not found: {lb_path}")
    lb_df = pd.read_csv(lb_path)
    if "qualified_leaderboard" in lb_df.columns:
        qualified_mask = lb_df["qualified_leaderboard"].astype(bool)
        if qualified_mask.any():
            lb_df = lb_df.loc[qualified_mask].copy()
    if "process_plus" in lb_df.columns:
        lb_df = lb_df.sort_values("process_plus", ascending=False)
    lb_top = lb_df.head(25)

    int_cols = {"rank", "batter_id", "pitches", "swings", "bbe", "pa"}
    bool_cols = {"qualified_leaderboard"}
    top25_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(lb_top.to_dict(orient="records"), start=1):
        cleaned: dict[str, Any] = {"rank": idx}
        for k, v in rec.items():
            if pd.isna(v):
                cleaned[k] = None
            elif k in bool_cols:
                cleaned[k] = bool(v)
            elif k in int_cols:
                cleaned[k] = int(v)
            elif isinstance(v, (int, float)):
                cleaned[k] = round(float(v), 4)
            else:
                cleaned[k] = str(v)
        top25_rows.append(cleaned)

    raw_lb_summary = raw.get("leaderboard_summary")
    compact_lb_summary = None
    if isinstance(raw_lb_summary, dict):
        compact_lb_summary = {
            k: (_portable_path(v) if k == "path" else v)
            for k, v in raw_lb_summary.items()
        }

    decision_raw = raw["decision"]
    compact_decision = {
        "swing_prob": _compact_hitter_step(decision_raw["swing_prob"]),
        "v_swing": _compact_hitter_step(decision_raw["v_swing"]),
        "v_take": _compact_hitter_step(decision_raw["v_take"]),
        "attack_threshold": decision_raw.get("attack_threshold"),
        "take_threshold": decision_raw.get("take_threshold"),
        "calibration": decision_raw.get("calibration"),
    }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": raw.get("generated_at_utc") or datetime.now(timezone.utc).isoformat(),
        "source": _portable_path(raw.get("source")),
        "source_table": raw.get("source_table"),
        "seasons": raw.get("seasons"),
        "evaluation_boundaries": raw.get("evaluation_boundaries"),
        "split": raw.get("split"),
        "leaderboard_window": raw.get("leaderboard_window"),
        "leaderboard_summary": compact_lb_summary,
        "feature_contract": raw.get("feature_contract"),
        "library_versions": raw.get("library_versions"),
        "decision": compact_decision,
        "contact_ablation": _compact_ablation_block(
            raw["contact_ablation"],
            include_scoring_step=False,
            include_calibration=True,
        ),
        "power_ablation": _compact_ablation_block(
            raw["power_ablation"],
            include_scoring_step=True,
            include_calibration=True,
        ),
        "hr_ablation": _compact_ablation_block(
            raw["hr_ablation"],
            include_scoring_step=False,
            include_calibration=False,
        ),
        "process_plus_weights": raw.get("process_plus_weights"),
        "cross_season_validation": raw.get("cross_season_validation"),
        "leaderboard_top25": top25_rows,
    }
    _validate_hitter_process_summary(summary)
    return summary


def _validate_hitter_process_summary(payload: dict[str, Any]) -> None:
    for key in (
        "split",
        "decision",
        "contact_ablation",
        "power_ablation",
        "hr_ablation",
        "process_plus_weights",
        "cross_season_validation",
    ):
        if key not in payload or not isinstance(payload[key], dict):
            raise ValueError(f"hitter_process_summary missing {key}")
    for ablation_key in ("contact_ablation", "power_ablation", "hr_ablation"):
        block = payload[ablation_key]
        champ = block.get("champion_step")
        if not champ or champ not in (block.get("steps") or {}):
            raise ValueError(f"hitter_process_summary.{ablation_key} champion_step missing from steps")
    if not isinstance(payload.get("leaderboard_top25"), list):
        raise ValueError("hitter_process_summary missing leaderboard_top25")


def build_policy_backtest_summary(outputs_dir: Path) -> dict[str, Any]:
    raw = _load_json(outputs_dir / "models" / "policy_backtest.json")
    sp_raw = raw["streaming_policy_backtest"]

    compact_by_k: dict[str, Any] = {}
    for k_str, k_block in sp_raw["by_k"].items():
        compact_policies: dict[str, Any] = {}
        for policy_name, policy_data in k_block["policies"].items():
            # Omit verbose per-start key arrays to keep evidence compact
            compact_policies[policy_name] = {
                key: val
                for key, val in policy_data.items()
                if key != "selected_start_keys"
            }
        compact_by_k[str(k_str)] = {
            "k": k_block.get("k", int(k_str)),
            "policies": compact_policies,
        }

    compact_streaming = {
        "window": sp_raw.get("window"),
        "top_n_aces_excluded": sp_raw.get("top_n_aces_excluded"),
        "test_weeks": sp_raw.get("test_weeks"),
        "total_test_starts": sp_raw.get("total_test_starts"),
        "policies": sp_raw.get("policies"),
        "metrics": sp_raw.get("metrics"),
        "k_values": sp_raw.get("k_values"),
        "learned_ridge_model": sp_raw.get("learned_ridge_model"),
        "by_k": compact_by_k,
    }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": raw.get("generated_at_utc") or datetime.now(timezone.utc).isoformat(),
        "config_path": _portable_path(raw.get("config_path")),
        "n_boot": raw.get("n_boot"),
        "seed": raw.get("seed"),
        "streaming_policy_backtest": compact_streaming,
        "draft_board_cross_season_backtest": raw["draft_board_cross_season_backtest"],
    }
    _validate_policy_backtest_summary(summary)
    return summary


def _validate_policy_backtest_summary(payload: dict[str, Any]) -> None:
    sp = payload.get("streaming_policy_backtest")
    if not isinstance(sp, dict) or not isinstance(sp.get("by_k"), dict):
        raise ValueError("policy_backtest missing streaming_policy_backtest.by_k")
    db = payload.get("draft_board_cross_season_backtest")
    if not isinstance(db, dict) or not isinstance(db.get("variants"), dict):
        raise ValueError("policy_backtest missing draft_board_cross_season_backtest.variants")


def build_causal_study_summary(outputs_dir: Path) -> dict[str, Any]:
    raw = _load_json(outputs_dir / "models" / "causal_study.json")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": raw.get("generated_at_utc") or datetime.now(timezone.utc).isoformat(),
        "study_design": raw["study_design"],
        "sample_counts": raw["sample_counts"],
        "added_pitch_breakdown": raw.get("added_pitch_breakdown", []),
        "matching": raw["matching"],
        "covariate_balance": raw["covariate_balance"],
        "estimators": raw["estimators"],
        "refutations": raw["refutations"],
        "interpretation": raw["interpretation"],
        "config_path": _portable_path(raw.get("config_path")),
        "database_path": _portable_path(raw.get("database_path")),
    }
    _validate_causal_study_summary(summary)
    return summary


def _validate_causal_study_summary(payload: dict[str, Any]) -> None:
    for key in (
        "study_design",
        "sample_counts",
        "covariate_balance",
        "estimators",
        "refutations",
        "interpretation",
    ):
        if key not in payload or not isinstance(payload[key], dict):
            raise ValueError(f"causal_study missing {key}")
    for outcome in ("whiff_rate", "run_value_per_100"):
        if outcome not in payload["estimators"]:
            raise ValueError(f"causal_study.estimators missing {outcome}")


def export_ds_evidence(
    outputs_dir: Path,
    output_dir: Path,
    *,
    max_total_bytes: int = MAX_EVIDENCE_BYTES,
) -> dict[str, int]:
    builders = {
        "model_evaluation_summary.json": build_model_evaluation_summary,
        "model_diagnostics.json": build_model_diagnostics_summary,
        "start_forecast_summary.json": build_start_forecast_summary,
        "hitter_eb_validation.json": build_hitter_eb_validation_summary,
        "hitter_process_summary.json": build_hitter_process_summary,
        "policy_backtest.json": build_policy_backtest_summary,
        "causal_study.json": build_causal_study_summary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    rendered: dict[str, str] = {}
    sizes: dict[str, int] = {}

    for filename, builder in builders.items():
        payload = _sanitize_strict(builder(outputs_dir), path=filename)
        text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        encoded = text.encode("utf-8")
        rendered[filename] = text
        sizes[filename] = len(encoded)

    if sizes["hitter_process_summary.json"] > MAX_HITTER_PROCESS_SUMMARY_BYTES:
        raise ValueError(
            f"hitter_process_summary.json size {sizes['hitter_process_summary.json']:,} bytes "
            f"exceeds strict limit of {MAX_HITTER_PROCESS_SUMMARY_BYTES:,} bytes"
        )

    total_bytes = sum(sizes.values())
    if total_bytes >= max_total_bytes:
        raise ValueError(
            f"Exported evidence directory size {total_bytes:,} bytes exceeds "
            f"strict limit of {max_total_bytes:,} bytes: {sizes}"
        )

    for filename, text in rendered.items():
        target = output_dir / filename
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target)

    # Also verify total directory size including any pre-existing files in output_dir
    dir_total = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
    if dir_total >= max_total_bytes:
        raise ValueError(
            f"Total directory size of {output_dir} is {dir_total:,} bytes, "
            f"exceeding strict limit of {max_total_bytes:,} bytes"
        )

    return sizes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export compact, schema-validated DS evaluation evidence manifests."
    )
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument("--outputs-dir", default=None)
    parser.add_argument("--output-dir", default="evidence/ds-evaluation")
    parser.add_argument("--max-total-bytes", type=int, default=MAX_EVIDENCE_BYTES)
    args = parser.parse_args(argv)

    if args.outputs_dir:
        outputs_dir = Path(args.outputs_dir)
        if not outputs_dir.is_absolute():
            outputs_dir = project_path(args.outputs_dir)
    else:
        config = load_config(args.config)
        outputs_dir = project_path(config["paths"]["outputs_dir"])

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_path(args.output_dir)

    sizes = export_ds_evidence(
        outputs_dir=outputs_dir,
        output_dir=output_dir,
        max_total_bytes=args.max_total_bytes,
    )
    total = sum(sizes.values())
    print(f"Exported {len(sizes)} DS evidence manifests to {output_dir} ({total:,} bytes total):")
    for filename, size in sizes.items():
        print(f"  - {filename}: {size:,} bytes")


if __name__ == "__main__":
    main()
