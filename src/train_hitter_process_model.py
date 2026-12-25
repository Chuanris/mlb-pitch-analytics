"""Pitch-level three-submodel hitter Process+ trainer (Decision+, Contact+, Power+ & HR).

Trains strictly on 2025 regular-season pitches (<= train_end), selects model families
on 2026 validation (validation_start .. test_start), and evaluates zero-leakage feature
ablations and 2025->2026 predictiveness on untouched 2026 test (test_start .. test_end).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import date, datetime, timezone
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm
from lightgbm import LGBMClassifier, LGBMRegressor
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.build_fantasy_hitters import official_stats, stats_url
from src.build_matchup_stream_planner import normalize_team
from src.common import load_config, project_path
from src.extract_game_context import fetch_json
from src.model_stats import (
    Float64NumericTransformer,
    LightGBMFramePreprocessor,
    binary_log_loss,
    cluster_bootstrap_metric_diff,
    expected_calibration_error,
    select_champion_with_parsimony,
)
from src.train_whiff_model import limit_rows, make_time_split


SOURCE_TABLE = "gold.training_hitter_process"
LGBM_N_JOBS = max(1, int(os.environ.get("LGBM_N_JOBS", "2")))

# Exact 15 pitch-context-only features (no batter identity, no rolling history, no mechanics).
PITCH_CONTEXT_NUMERIC_FEATURES: list[str] = [
    "same_hand_flag",
    "balls",
    "strikes",
    "release_speed",
    "pfx_x_arm_side",
    "vertical_movement",
    "release_extension",
    "arm_angle",
    "plate_x_batter_rel",
    "normalized_plate_z",
    "dist_from_zone_edge",
]
PITCH_CONTEXT_CATEGORICAL_FEATURES: list[str] = [
    "pitch_type",
    "pitch_family",
    "batter_stand",
    "pitcher_throws",
]
PITCH_CONTEXT_FEATURES: list[str] = (
    PITCH_CONTEXT_NUMERIC_FEATURES + PITCH_CONTEXT_CATEGORICAL_FEATURES
)

# Strictly pre-contact Statcast Bat Tracking mechanics.
BAT_TRACKING_FEATURES: list[str] = [
    "bat_speed",
    "swing_length",
    "attack_angle",
    "attack_direction",
    "swing_path_tilt",
    "fast_swing_flag",
]

# Strictly pregame-frozen batter rolling history columns.
CONTACT_HISTORY_FEATURES: list[str] = [
    "batter_contact_rate_prior_100",
    "batter_chase_rate_prior_100",
    "batter_swings_prior_100",
]
POWER_HISTORY_FEATURES: list[str] = [
    "batter_xwoba_prior_100",
    "batter_bbe_prior_100",
]
POWER_PULL_AIR_HISTORY_FEATURES: list[str] = [
    "batter_pull_air_rate_prior_100",
    "batter_squared_up_rate_prior_100",
]

# Same-pitch post-contact / outcome columns strictly forbidden from Power+ and HR models.
POWER_FORBIDDEN_SAME_PITCH_COLUMNS: frozenset[str] = frozenset(
    {
        "launch_angle",
        "launch_speed",
        "hc_x",
        "hc_y",
        "spray_angle_deg",
        "spray_angle_batter_rel",
        "pull_air_flag",
        "squared_up_flag",
        "blast_flag",
        "estimated_woba",
        "home_run_flag",
        "woba_value",
        "woba_denom",
        "delta_run_exp",
        "plate_appearance_event",
        "pitch_description",
    }
)

# Empirical Bayes shrinkage constants and qualification floors (Spec §5.2).
K_DECISION = 250.0
K_CONTACT = 150.0
K_POWER = 80.0
MIN_PITCHES_DECISION_CAL = 300
MIN_SWINGS_CONTACT_CAL = 150
MIN_BBE_POWER_CAL = 100
MIN_PA_H1_RIDGE = 150
MIN_PA_CROSS_SEASON = 100
LEADERBOARD_MIN_PITCHES = 50
LEADERBOARD_QUALIFIED_PITCHES = 200

RAW_PIT_COLUMNS: list[str] = [
    "batter_id",
    "pitches",
    "swings",
    "bbe",
    "avg_bat_speed",
    "avg_swing_length",
    "avg_attack_angle",
    "pull_air_rate",
    "squared_up_rate",
    "chase_rate",
    "whiff_rate",
]
SCORED_PIT_COLUMNS: list[str] = RAW_PIT_COLUMNS + [
    "decision_plus",
    "contact_plus",
    "power_plus",
    "process_plus",
    "selective_aggression",
    "bad_chase_rate",
]

MODEL_QUERY_COLUMNS: list[str] = list(
    dict.fromkeys(
        [
            "pitch_id",
            "game_pk",
            "game_date",
            "season",
            "at_bat_number",
            "pitch_number",
            "batter_id",
            "batter_team",
            "in_zone_flag",
            "swing_flag",
            "whiff_flag",
            "chase_flag",
            "batted_ball_flag",
            "pull_air_flag",
            "squared_up_flag",
            "estimated_woba",
            "woba_value",
            "woba_denom",
            "home_run_flag",
            "delta_run_exp",
        ]
        + PITCH_CONTEXT_FEATURES
        + BAT_TRACKING_FEATURES
        + CONTACT_HISTORY_FEATURES
        + POWER_HISTORY_FEATURES
        + POWER_PULL_AIR_HISTORY_FEATURES
    )
)


class _BatterNameMap(dict[int, str]):
    """Dictionary mapping batter_id -> full name with deterministic fallback."""

    def __missing__(self, key: int) -> str:
        return f"Batter {int(key)}"


def assert_power_feature_contract(columns: list[str]) -> None:
    """Enforce zero same-pitch post-contact / outcome leakage for Power+ and HR models."""
    overlap = POWER_FORBIDDEN_SAME_PITCH_COLUMNS.intersection(columns)
    if overlap:
        raise ValueError(
            f"Same-pitch post-contact or outcome columns are forbidden in Power+/HR models: "
            f"{sorted(overlap)}"
        )
    duplicated = pd.Index(columns)[pd.Index(columns).duplicated()].tolist()
    if duplicated:
        raise ValueError(f"Duplicate model features in Power+/HR contract: {duplicated}")


def _extract_names_from_stats_payload(payload: dict[str, Any]) -> dict[int, str]:
    names: dict[int, str] = {}
    if not isinstance(payload, dict):
        return names
    try:
        parsed = official_stats(payload)
        for pid, row in parsed.items():
            full_name = row.get("batter_name")
            if full_name:
                names[int(pid)] = str(full_name)
        if names:
            return names
    except Exception:
        pass
    for block in payload.get("stats", []) or []:
        for split in block.get("splits", []) or []:
            player = split.get("player") or {}
            pid = player.get("id")
            full_name = player.get("fullName")
            if pid is not None and full_name:
                names[int(pid)] = str(full_name)
    return names


def load_batter_name_map(
    outputs_dir: Path,
    season: int,
    cutoff: date,
    offline: bool = False,
) -> dict[int, str]:
    """Resolve batter_id -> batter_name from local cache/radar first, optional live fetch, else fallback."""
    resolved = _BatterNameMap()
    base = Path(outputs_dir)
    cache_dir = base / "hitters" / "cache"
    target_url = stats_url(date(int(season), 1, 1), cutoff)
    target_file = cache_dir / f"{hashlib.sha256(target_url.encode()).hexdigest()}.json"
    exact_hit = False

    if target_file.is_file():
        try:
            saved = json.loads(target_file.read_text(encoding="utf-8"))
            payload = saved.get("payload", saved) if isinstance(saved, dict) else {}
            resolved.update(_extract_names_from_stats_payload(payload))
            exact_hit = True
        except Exception:
            exact_hit = False

    if cache_dir.is_dir():
        season_token = f"season={int(season)}"
        cache_files = sorted(cache_dir.glob("*.json"))
        # Prefer same-season hitting payloads first, then other hitting payloads as backfill.
        prioritized = []
        secondary = []
        for path in cache_files:
            if path == target_file:
                continue
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(saved, dict):
                continue
            url_str = str(saved.get("url", ""))
            if "group=hitting" not in url_str:
                continue
            if season_token in url_str:
                prioritized.append(saved)
            else:
                secondary.append(saved)
        for saved in prioritized + secondary:
            for pid, name in _extract_names_from_stats_payload(saved.get("payload", saved)).items():
                resolved.setdefault(pid, name)

    radar_path = base / "hitters" / "radar.json"
    if radar_path.is_file():
        try:
            radar = json.loads(radar_path.read_text(encoding="utf-8"))
            rows = radar if isinstance(radar, list) else radar.get("rows", [])
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and row.get("batter_id") is not None and row.get("batter_name"):
                        resolved.setdefault(int(row["batter_id"]), str(row["batter_name"]))
        except Exception:
            pass

    if not offline and not exact_hit:
        try:
            payload = fetch_json(target_url)
            cache_dir.mkdir(parents=True, exist_ok=True)
            saved = {
                "url": target_url,
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "payload": payload,
            }
            tmp_file = target_file.with_suffix(".tmp")
            tmp_file.write_text(json.dumps(saved), encoding="utf-8")
            tmp_file.replace(target_file)
            for pid, name in _extract_names_from_stats_payload(payload).items():
                resolved[pid] = name
        except Exception:
            pass

    return resolved


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else 0.0
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _safe_spearman_rho(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if int(mask.sum()) < 2:
        return 0.0
    ry = pd.Series(y[mask]).rank(method="average").to_numpy(dtype=float)
    rp = pd.Series(p[mask]).rank(method="average").to_numpy(dtype=float)
    sy = float(np.std(ry, ddof=0))
    sp = float(np.std(rp, ddof=0))
    if sy <= 1e-12 or sp <= 1e-12:
        return 0.0
    corr = float(np.mean((ry - np.mean(ry)) * (rp - np.mean(rp))) / (sy * sp))
    return corr if math.isfinite(corr) else 0.0


def _safe_pearson_r(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if int(mask.sum()) < 2:
        return 0.0
    yv = y[mask]
    pv = p[mask]
    sy = float(np.std(yv, ddof=0))
    sp = float(np.std(pv, ddof=0))
    if sy <= 1e-12 or sp <= 1e-12:
        return 0.0
    corr = float(np.mean((yv - np.mean(yv)) * (pv - np.mean(pv))) / (sy * sp))
    return corr if math.isfinite(corr) else 0.0


def fit_hitter_plus_calibration(
    scores: pd.Series | np.ndarray,
    *,
    qualified_mask: pd.Series | np.ndarray | None = None,
    min_qualification_label: str = "all",
) -> dict[str, Any]:
    """Fit mean & SD on 2025 OOF batter scores for 100-mean / 10-SD '+' scaling."""
    arr = np.asarray(scores, dtype=float)
    if qualified_mask is not None:
        mask = np.asarray(qualified_mask, dtype=bool) & np.isfinite(arr)
    else:
        mask = np.isfinite(arr)
    used_fallback = False
    subset = arr[mask]
    if len(subset) < 2:
        subset = arr[np.isfinite(arr)]
        used_fallback = True
    if len(subset) == 0:
        return {
            "oof_mean": 0.0,
            "oof_sd": 0.0,
            "qualified_batters": 0,
            "qualification": min_qualification_label,
            "used_fallback": True,
        }
    oof_mean = float(np.mean(subset))
    oof_sd = float(np.std(subset, ddof=0))
    if not math.isfinite(oof_sd) or oof_sd <= 1e-12:
        oof_sd = 0.0
    return {
        "oof_mean": oof_mean,
        "oof_sd": oof_sd,
        "qualified_batters": int(len(subset)),
        "qualification": min_qualification_label,
        "used_fallback": bool(used_fallback),
    }


def to_hitter_plus_index(
    scores: pd.Series | np.ndarray,
    ref_mean: float,
    ref_std: float,
) -> np.ndarray:
    """Map hitter skill scores to 100-mean / 10-SD '+' indices (higher is better for hitter)."""
    arr = np.asarray(scores, dtype=float)
    if not math.isfinite(float(ref_std)) or float(ref_std) <= 1e-12:
        return np.full(len(arr), 100.0, dtype=float)
    z = (arr - float(ref_mean)) / float(ref_std)
    out = 100.0 + 10.0 * z
    return np.where(np.isfinite(out), out, 100.0)


def _split_numeric_categorical(features: list[str]) -> tuple[list[str], list[str]]:
    cat_set = set(PITCH_CONTEXT_CATEGORICAL_FEATURES)
    num_cols = [c for c in features if c not in cat_set]
    cat_cols = [c for c in features if c in cat_set]
    return num_cols, cat_cols


def build_hgb_classifier_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    **model_overrides: Any,
) -> Pipeline:
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "encode",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", Float64NumericTransformer(), list(numeric_features)),
            ("categorical", categorical, list(categorical_features)),
        ],
        sparse_threshold=0,
    )
    categorical_indices = list(
        range(len(numeric_features), len(numeric_features) + len(categorical_features))
    )
    params: dict[str, Any] = {
        "learning_rate": 0.06,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "l2_regularization": 2.0,
        "categorical_features": categorical_indices,
        "random_state": 42,
    }
    params.update(model_overrides)
    return Pipeline(
        [
            ("preprocess", preprocessing),
            ("model", HistGradientBoostingClassifier(**params)),
        ]
    )


def build_lgbm_classifier_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    **model_overrides: Any,
) -> Pipeline:
    params: dict[str, Any] = {
        "objective": "binary",
        "learning_rate": 0.05,
        "n_estimators": 200,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
        "random_state": 42,
        "n_jobs": LGBM_N_JOBS,
        "verbose": -1,
    }
    params.update(model_overrides)
    return Pipeline(
        [
            (
                "preprocess",
                LightGBMFramePreprocessor(list(numeric_features), list(categorical_features)),
            ),
            ("model", LGBMClassifier(**params)),
        ]
    )


def build_hgb_regressor_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    **model_overrides: Any,
) -> Pipeline:
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "encode",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", Float64NumericTransformer(), list(numeric_features)),
            ("categorical", categorical, list(categorical_features)),
        ],
        sparse_threshold=0,
    )
    categorical_indices = list(
        range(len(numeric_features), len(numeric_features) + len(categorical_features))
    )
    params: dict[str, Any] = {
        "learning_rate": 0.06,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "l2_regularization": 2.0,
        "categorical_features": categorical_indices,
        "random_state": 42,
    }
    params.update(model_overrides)
    return Pipeline(
        [
            ("preprocess", preprocessing),
            ("model", HistGradientBoostingRegressor(**params)),
        ]
    )


def build_lgbm_regressor_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    **model_overrides: Any,
) -> Pipeline:
    params: dict[str, Any] = {
        "objective": "regression",
        "learning_rate": 0.05,
        "n_estimators": 200,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
        "random_state": 42,
        "n_jobs": LGBM_N_JOBS,
        "verbose": -1,
    }
    params.update(model_overrides)
    return Pipeline(
        [
            (
                "preprocess",
                LightGBMFramePreprocessor(list(numeric_features), list(categorical_features)),
            ),
            ("model", LGBMRegressor(**params)),
        ]
    )


def _predict_binary_prob(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    probs = np.asarray(pipe.predict_proba(X), dtype=float)
    if probs.ndim == 2 and probs.shape[1] >= 2:
        p = probs[:, 1]
    else:
        classes = getattr(pipe.named_steps["model"], "classes_", [1])
        p = np.ones(len(X), dtype=float) if int(classes[0]) == 1 else np.zeros(len(X), dtype=float)
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def evaluate_binary(observed: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> dict[str, float | int]:
    y = np.asarray(observed, dtype=int)
    p = np.clip(np.asarray(predicted, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y) == 0:
        return {
            "rows": 0,
            "positive_rate": 0.0,
            "log_loss": 0.0,
            "roc_auc": 0.5,
            "brier_score": 0.0,
            "expected_calibration_error": 0.0,
        }
    roc = float(roc_auc_score(y, p)) if len(np.unique(y)) >= 2 else 0.5
    return {
        "rows": int(len(y)),
        "positive_rate": float(np.mean(y)),
        "log_loss": _safe_float(binary_log_loss(y, p)),
        "roc_auc": _safe_float(roc, 0.5),
        "brier_score": _safe_float(brier_score_loss(y, p)),
        "expected_calibration_error": _safe_float(expected_calibration_error(y, p)),
    }


def evaluate_regression(observed: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> dict[str, float | int]:
    y = np.asarray(observed, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if len(y) == 0:
        return {
            "rows": 0,
            "observed_mean": 0.0,
            "predicted_mean": 0.0,
            "rmse": 0.0,
            "mae": 0.0,
            "r2": 0.0,
            "mean_bias": 0.0,
        }
    r2_val = float(r2_score(y, p)) if len(y) > 1 and float(np.var(y)) > 1e-12 else 0.0
    return {
        "rows": int(len(y)),
        "observed_mean": _safe_float(np.mean(y)),
        "predicted_mean": _safe_float(np.mean(p)),
        "rmse": _safe_float(root_mean_squared_error(y, p)),
        "mae": _safe_float(mean_absolute_error(y, p)),
        "r2": _safe_float(r2_val),
        "mean_bias": _safe_float(np.mean(p - y)),
    }


def _fit_select_binary_family(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target_col: str,
    *,
    label: str,
) -> dict[str, Any]:
    num_cols, cat_cols = _split_numeric_categorical(features)
    eff_leaf = min(100, max(5, len(train_df) // 25))
    builders: dict[str, Callable[[], Pipeline]] = {
        "hist_gradient_boosting": partial(
            build_hgb_classifier_pipeline,
            num_cols,
            cat_cols,
            min_samples_leaf=eff_leaf,
        ),
        "lightgbm": partial(
            build_lgbm_classifier_pipeline,
            num_cols,
            cat_cols,
            min_child_samples=eff_leaf,
        ),
    }
    y_train = train_df[target_col].astype(int).to_numpy()
    y_val = val_df[target_col].astype(int).to_numpy()
    y_test = test_df[target_col].astype(int).to_numpy()

    candidates: dict[str, dict[str, Any]] = {}
    fitted: dict[str, tuple[Pipeline, np.ndarray, np.ndarray]] = {}
    for family, builder in builders.items():
        print(f"Training {label} ({family}) on {len(train_df):,} rows...", flush=True)
        pipe = builder()
        pipe.fit(train_df[features], y_train)
        val_pred = _predict_binary_prob(pipe, val_df[features])
        test_pred = _predict_binary_prob(pipe, test_df[features])
        fitted[family] = (pipe, val_pred, test_pred)
        candidates[family] = {
            "validation": evaluate_binary(y_val, val_pred),
            "test": evaluate_binary(y_test, test_pred),
        }

    best_family = min(
        ("lightgbm", "hist_gradient_boosting"),
        key=lambda fam: candidates[fam]["validation"]["log_loss"],
    )
    best_pipe, best_val_pred, best_test_pred = fitted[best_family]
    return {
        "selected_model_family": best_family,
        "pipeline": best_pipe,
        "builder": builders[best_family],
        "features": list(features),
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "val_pred": best_val_pred,
        "test_pred": best_test_pred,
        "validation": candidates[best_family]["validation"],
        "test": candidates[best_family]["test"],
        "candidates": candidates,
    }


def _fit_select_regression_family(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target_col: str,
    *,
    label: str,
) -> dict[str, Any]:
    num_cols, cat_cols = _split_numeric_categorical(features)
    eff_leaf = min(100, max(5, len(train_df) // 25))
    builders: dict[str, Callable[[], Pipeline]] = {
        "hist_gradient_boosting": partial(
            build_hgb_regressor_pipeline,
            num_cols,
            cat_cols,
            min_samples_leaf=eff_leaf,
        ),
        "lightgbm": partial(
            build_lgbm_regressor_pipeline,
            num_cols,
            cat_cols,
            min_child_samples=eff_leaf,
        ),
    }
    y_train = train_df[target_col].astype(float).to_numpy()
    y_val = val_df[target_col].astype(float).to_numpy()
    y_test = test_df[target_col].astype(float).to_numpy()

    candidates: dict[str, dict[str, Any]] = {}
    fitted: dict[str, tuple[Pipeline, np.ndarray, np.ndarray]] = {}
    for family, builder in builders.items():
        print(f"Training {label} ({family}) on {len(train_df):,} rows...", flush=True)
        pipe = builder()
        pipe.fit(train_df[features], y_train)
        val_pred = np.asarray(pipe.predict(val_df[features]), dtype=float)
        test_pred = np.asarray(pipe.predict(test_df[features]), dtype=float)
        fitted[family] = (pipe, val_pred, test_pred)
        candidates[family] = {
            "validation": evaluate_regression(y_val, val_pred),
            "test": evaluate_regression(y_test, test_pred),
        }

    best_family = min(
        ("lightgbm", "hist_gradient_boosting"),
        key=lambda fam: candidates[fam]["validation"]["rmse"],
    )
    best_pipe, best_val_pred, best_test_pred = fitted[best_family]
    return {
        "selected_model_family": best_family,
        "pipeline": best_pipe,
        "builder": builders[best_family],
        "features": list(features),
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "val_pred": best_val_pred,
        "test_pred": best_test_pred,
        "validation": candidates[best_family]["validation"],
        "test": candidates[best_family]["test"],
        "candidates": candidates,
    }


def _generate_decision_oof(
    train_df: pd.DataFrame,
    swing_builder: Callable[[], Pipeline],
    v_swing_builder: Callable[[], Pipeline],
    v_take_builder: Callable[[], Pipeline],
    features: list[str],
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """5-fold batter-grouped 2025 OOF predictions for p_swing, V_swing, V_take."""
    work = train_df.reset_index(drop=True)
    n_unique = int(work["batter_id"].nunique(dropna=False))
    eff_splits = min(int(n_splits), n_unique)
    if eff_splits < 2:
        raise ValueError(f"Decision+ OOF requires at least 2 unique batters, got {n_unique}")

    p_swing_oof = np.full(len(work), np.nan, dtype=float)
    v_swing_oof = np.full(len(work), np.nan, dtype=float)
    v_take_oof = np.full(len(work), np.nan, dtype=float)

    splitter = GroupKFold(n_splits=eff_splits)
    for tr_idx, va_idx in splitter.split(work, groups=work["batter_id"]):
        fold_tr = work.iloc[tr_idx]
        fold_va = work.iloc[va_idx]

        sw_tr = fold_tr[fold_tr["swing_flag"].notna()]
        m_sw = swing_builder()
        m_sw.fit(sw_tr[features], sw_tr["swing_flag"].astype(int).to_numpy())
        p_swing_oof[va_idx] = _predict_binary_prob(m_sw, fold_va[features])

        vs_tr = fold_tr[(fold_tr["swing_flag"] == 1) & fold_tr["delta_run_exp"].notna()]
        m_vs = v_swing_builder()
        m_vs.fit(vs_tr[features], vs_tr["delta_run_exp"].astype(float).to_numpy())
        v_swing_oof[va_idx] = np.asarray(m_vs.predict(fold_va[features]), dtype=float)

        vt_tr = fold_tr[(fold_tr["swing_flag"] == 0) & fold_tr["delta_run_exp"].notna()]
        m_vt = v_take_builder()
        m_vt.fit(vt_tr[features], vt_tr["delta_run_exp"].astype(float).to_numpy())
        v_take_oof[va_idx] = np.asarray(m_vt.predict(fold_va[features]), dtype=float)

    return p_swing_oof, v_swing_oof, v_take_oof


def _generate_grouped_oof_binary(
    train_df: pd.DataFrame,
    builder: Callable[[], Pipeline],
    features: list[str],
    target_col: str,
    n_splits: int = 5,
) -> np.ndarray:
    work = train_df.reset_index(drop=True)
    n_unique = int(work["batter_id"].nunique(dropna=False))
    eff_splits = min(int(n_splits), n_unique)
    if eff_splits < 2:
        raise ValueError(f"OOF requires at least 2 unique batters, got {n_unique}")

    oof = np.full(len(work), np.nan, dtype=float)
    splitter = GroupKFold(n_splits=eff_splits)
    for tr_idx, va_idx in splitter.split(work, groups=work["batter_id"]):
        fold_tr = work.iloc[tr_idx]
        fold_va = work.iloc[va_idx]
        model = builder()
        model.fit(fold_tr[features], fold_tr[target_col].astype(int).to_numpy())
        oof[va_idx] = _predict_binary_prob(model, fold_va[features])
    return oof


def _generate_grouped_oof_regression(
    train_df: pd.DataFrame,
    builder: Callable[[], Pipeline],
    features: list[str],
    target_col: str,
    n_splits: int = 5,
) -> np.ndarray:
    work = train_df.reset_index(drop=True)
    n_unique = int(work["batter_id"].nunique(dropna=False))
    eff_splits = min(int(n_splits), n_unique)
    if eff_splits < 2:
        raise ValueError(f"OOF requires at least 2 unique batters, got {n_unique}")

    oof = np.full(len(work), np.nan, dtype=float)
    splitter = GroupKFold(n_splits=eff_splits)
    for tr_idx, va_idx in splitter.split(work, groups=work["batter_id"]):
        fold_tr = work.iloc[tr_idx]
        fold_va = work.iloc[va_idx]
        model = builder()
        model.fit(fold_tr[features], fold_tr[target_col].astype(float).to_numpy())
        oof[va_idx] = np.asarray(model.predict(fold_va[features]), dtype=float)
    return oof


def _aggregate_batter_decision(
    pitch_df: pd.DataFrame,
    p_swing: np.ndarray,
    v_swing: np.ndarray,
    v_take: np.ndarray,
    attack_threshold: float,
    take_threshold: float,
    prior_mean: float,
    k_decision: float = K_DECISION,
) -> pd.DataFrame:
    swing_raw = pd.to_numeric(pitch_df["swing_flag"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(swing_raw) & np.isfinite(p_swing) & np.isfinite(v_swing) & np.isfinite(v_take)
    if not np.any(valid):
        return pd.DataFrame(
            columns=["batter_id", "pitches", "decision_rv_per_100", "selective_aggression", "bad_chase_rate"]
        )
    swing = swing_raw[valid]
    p_sw = np.asarray(p_swing, dtype=float)[valid]
    delta = np.asarray(v_swing, dtype=float)[valid] - np.asarray(v_take, dtype=float)[valid]
    decision_rv = (swing - p_sw) * delta

    tmp = pd.DataFrame(
        {
            "batter_id": pitch_df["batter_id"].to_numpy()[valid].astype(int),
            "swing": swing,
            "decision_rv": decision_rv,
            "attack_opp": (delta >= float(attack_threshold)).astype(float),
            "attack_swing": ((delta >= float(attack_threshold)) & (swing == 1.0)).astype(float),
            "chase_opp": (delta <= float(take_threshold)).astype(float),
            "bad_chase_swing": ((delta <= float(take_threshold)) & (swing == 1.0)).astype(float),
        }
    )
    agg = tmp.groupby("batter_id", as_index=False).agg(
        pitches=("decision_rv", "size"),
        decision_rv_sum=("decision_rv", "sum"),
        attack_opps=("attack_opp", "sum"),
        attack_swings=("attack_swing", "sum"),
        chase_opps=("chase_opp", "sum"),
        bad_chase_swings=("bad_chase_swing", "sum"),
    )
    agg["decision_rv_per_100"] = 100.0 * (
        (agg["decision_rv_sum"] + float(k_decision) * float(prior_mean))
        / (agg["pitches"] + float(k_decision))
    )
    agg["selective_aggression"] = np.where(
        agg["attack_opps"] > 0,
        agg["attack_swings"] / agg["attack_opps"],
        np.nan,
    )
    agg["bad_chase_rate"] = np.where(
        agg["chase_opps"] > 0,
        agg["bad_chase_swings"] / agg["chase_opps"],
        np.nan,
    )
    return agg[
        ["batter_id", "pitches", "decision_rv_per_100", "selective_aggression", "bad_chase_rate"]
    ]


def _aggregate_batter_contact(
    swing_df: pd.DataFrame,
    p_contact_pitch: np.ndarray,
    prior_mean: float,
    k_contact: float = K_CONTACT,
) -> pd.DataFrame:
    if len(swing_df) == 0:
        return pd.DataFrame(columns=["batter_id", "swings", "contact_above_expected"])
    contact = (
        1.0 - pd.to_numeric(swing_df["whiff_flag"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    )
    residual = contact - np.asarray(p_contact_pitch, dtype=float)
    tmp = pd.DataFrame(
        {
            "batter_id": swing_df["batter_id"].astype(int).to_numpy(),
            "residual": residual,
        }
    )
    agg = tmp.groupby("batter_id", as_index=False).agg(
        swings=("residual", "size"),
        residual_sum=("residual", "sum"),
    )
    agg["contact_above_expected"] = (
        agg["residual_sum"] + float(k_contact) * float(prior_mean)
    ) / (agg["swings"] + float(k_contact))
    return agg[["batter_id", "swings", "contact_above_expected"]]


def _aggregate_batter_power(
    bbe_df: pd.DataFrame,
    pred_xwobacon: np.ndarray,
    prior_mean: float,
    k_power: float = K_POWER,
) -> pd.DataFrame:
    if len(bbe_df) == 0:
        return pd.DataFrame(columns=["batter_id", "bbe", "expected_xwobacon"])
    tmp = pd.DataFrame(
        {
            "batter_id": bbe_df["batter_id"].astype(int).to_numpy(),
            "pred_xwobacon": np.asarray(pred_xwobacon, dtype=float),
        }
    )
    agg = tmp.groupby("batter_id", as_index=False).agg(
        bbe=("pred_xwobacon", "size"),
        pred_sum=("pred_xwobacon", "sum"),
    )
    agg["expected_xwobacon"] = (
        agg["pred_sum"] + float(k_power) * float(prior_mean)
    ) / (agg["bbe"] + float(k_power))
    return agg[["batter_id", "bbe", "expected_xwobacon"]]


def _score_pitch_frame_to_batters(
    pitch_df: pd.DataFrame,
    artifacts: dict[str, Any],
) -> pd.DataFrame:
    """Score a pitch-level DataFrame into batter-level Decision+/Contact+/Power+/Process+."""
    if pitch_df.empty:
        return pd.DataFrame(
            columns=[
                "batter_id",
                "decision_rv_per_100",
                "contact_above_expected",
                "expected_xwobacon",
                "decision_plus",
                "contact_plus",
                "power_plus",
                "process_plus",
                "selective_aggression",
                "bad_chase_rate",
            ]
        )

    dec_bundle = artifacts["decision"]
    con_bundle = artifacts["contact"]
    pow_bundle = artifacts["power"]

    dec_features = dec_bundle["swing_prob"]["features"]
    p_swing = _predict_binary_prob(dec_bundle["swing_prob"]["pipeline"], pitch_df[dec_features])
    v_swing = np.asarray(
        dec_bundle["v_swing"]["pipeline"].predict(pitch_df[dec_bundle["v_swing"]["features"]]),
        dtype=float,
    )
    v_take = np.asarray(
        dec_bundle["v_take"]["pipeline"].predict(pitch_df[dec_bundle["v_take"]["features"]]),
        dtype=float,
    )
    dec_cal = dec_bundle["calibration"]
    dec_batters = _aggregate_batter_decision(
        pitch_df,
        p_swing=p_swing,
        v_swing=v_swing,
        v_take=v_take,
        attack_threshold=float(dec_bundle["attack_threshold"]),
        take_threshold=float(dec_bundle["take_threshold"]),
        prior_mean=float(dec_cal["prior_mean"]),
        k_decision=float(dec_cal.get("k_decision", K_DECISION)),
    )

    swings_df = pitch_df[(pitch_df["swing_flag"] == 1) & pitch_df["whiff_flag"].notna()]
    con_spec = con_bundle["contact_pitch_only"]
    con_cal = con_bundle["calibration"]
    if len(swings_df) > 0:
        p_contact = _predict_binary_prob(con_spec["pipeline"], swings_df[con_spec["features"]])
        con_batters = _aggregate_batter_contact(
            swings_df,
            p_contact_pitch=p_contact,
            prior_mean=float(con_cal["prior_mean"]),
            k_contact=float(con_cal.get("k_contact", K_CONTACT)),
        )
    else:
        con_batters = pd.DataFrame(columns=["batter_id", "swings", "contact_above_expected"])

    bbe_df = pitch_df[pitch_df["batted_ball_flag"] == 1]
    pow_spec = pow_bundle["power_plus_bat_tracking_and_pull_air"]
    assert_power_feature_contract(list(pow_spec["features"]))
    pow_cal = pow_bundle["calibration"]
    if len(bbe_df) > 0:
        pred_xwoba = np.asarray(
            pow_spec["pipeline"].predict(bbe_df[pow_spec["features"]]),
            dtype=float,
        )
        pow_batters = _aggregate_batter_power(
            bbe_df,
            pred_xwobacon=pred_xwoba,
            prior_mean=float(pow_cal["prior_mean"]),
            k_power=float(pow_cal.get("k_power", K_POWER)),
        )
    else:
        pow_batters = pd.DataFrame(columns=["batter_id", "bbe", "expected_xwobacon"])

    merged = (
        dec_batters.merge(
            con_batters[["batter_id", "contact_above_expected"]],
            on="batter_id",
            how="left",
        ).merge(
            pow_batters[["batter_id", "expected_xwobacon"]],
            on="batter_id",
            how="left",
        )
    )
    # Batters with 0 swings / 0 BBE shrink cleanly to the frozen 2025 OOF prior mean.
    merged["contact_above_expected"] = merged["contact_above_expected"].fillna(
        float(con_cal["prior_mean"])
    )
    merged["expected_xwobacon"] = merged["expected_xwobacon"].fillna(
        float(pow_cal["prior_mean"])
    )

    merged["decision_plus"] = to_hitter_plus_index(
        merged["decision_rv_per_100"],
        ref_mean=float(dec_cal["oof_mean"]),
        ref_std=float(dec_cal["oof_sd"]),
    )
    merged["contact_plus"] = to_hitter_plus_index(
        merged["contact_above_expected"],
        ref_mean=float(con_cal["oof_mean"]),
        ref_std=float(con_cal["oof_sd"]),
    )
    merged["power_plus"] = to_hitter_plus_index(
        merged["expected_xwobacon"],
        ref_mean=float(pow_cal["oof_mean"]),
        ref_std=float(pow_cal["oof_sd"]),
    )

    ridge_info = pow_bundle["process_ridge"]
    weights = ridge_info["weights"]
    raw_process = (
        float(weights["decision_plus"]) * merged["decision_plus"].to_numpy(dtype=float)
        + float(weights["contact_plus"]) * merged["contact_plus"].to_numpy(dtype=float)
        + float(weights["power_plus"]) * merged["power_plus"].to_numpy(dtype=float)
    )
    proc_cal = ridge_info["calibration"]
    merged["process_plus"] = to_hitter_plus_index(
        raw_process,
        ref_mean=float(proc_cal["oof_mean"]),
        ref_std=float(proc_cal["oof_sd"]),
    )
    return merged[
        [
            "batter_id",
            "decision_rv_per_100",
            "contact_above_expected",
            "expected_xwobacon",
            "decision_plus",
            "contact_plus",
            "power_plus",
            "process_plus",
            "selective_aggression",
            "bad_chase_rate",
        ]
    ]


def load_hitter_process_artifacts(model_dir: Path | str) -> dict[str, Any] | None:
    """Load the 3 hitter Process+ joblib bundles from model_dir if all are present."""
    base = Path(model_dir)
    paths = {
        "decision": base / "hitter_decision_models.joblib",
        "contact": base / "hitter_contact_model.joblib",
        "power": base / "hitter_power_model.joblib",
    }
    if not all(p.is_file() for p in paths.values()):
        return None
    try:
        return {key: joblib.load(path) for key, path in paths.items()}
    except Exception:
        return None


def _is_valid_artifacts_bundle(artifacts: Any) -> bool:
    if not isinstance(artifacts, dict):
        return False
    required = {
        "decision": ("swing_prob", "v_swing", "v_take", "attack_threshold", "take_threshold", "calibration"),
        "contact": ("contact_pitch_only", "calibration"),
        "power": ("power_plus_bat_tracking_and_pull_air", "calibration", "process_ridge"),
    }
    for top_key, subkeys in required.items():
        section = artifacts.get(top_key)
        if not isinstance(section, dict) or not all(sk in section for sk in subkeys):
            return False
    return True


def _coerce_date(value: date | datetime | pd.Timestamp | str) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def compute_hitter_process_features_as_of(
    con: duckdb.DuckDBPyConnection,
    cutoff_date: date | str,
    artifacts: dict[str, Any] | None = None,
    *,
    season: int | None = None,
) -> pd.DataFrame:
    """Compute strictly point-in-time (game_date <= cutoff_date) batter process features.

    When ``artifacts`` is None, returns raw SQL Bat Tracking / Pull-Air% / squared-up /
    chase / whiff aggregates strictly from ``game_date <= cutoff_date``.
    When ``artifacts`` is a valid loaded model bundle, also scores ``decision_plus``,
    ``contact_plus``, ``power_plus``, ``process_plus``, ``selective_aggression``, and
    ``bad_chase_rate`` strictly from ``game_date <= cutoff_date``.
    """
    cutoff = _coerce_date(cutoff_date)
    effective_season = int(season) if season is not None else int(cutoff.year)
    use_artifacts = _is_valid_artifacts_bundle(artifacts)
    empty_cols = SCORED_PIT_COLUMNS if use_artifacts else RAW_PIT_COLUMNS

    exists = con.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_schema = 'gold' AND table_name = 'training_hitter_process'
        """
    ).fetchone()[0]
    if not exists:
        return pd.DataFrame(columns=empty_cols)

    raw_df = con.execute(
        """
        SELECT
            CAST(batter_id AS BIGINT) AS batter_id,
            CAST(COUNT(*) AS BIGINT) AS pitches,
            CAST(SUM(CASE WHEN swing_flag = 1 THEN 1 ELSE 0 END) AS BIGINT) AS swings,
            CAST(SUM(CASE WHEN batted_ball_flag = 1 THEN 1 ELSE 0 END) AS BIGINT) AS bbe,
            AVG(bat_speed) FILTER (WHERE swing_flag = 1) AS avg_bat_speed,
            AVG(swing_length) FILTER (WHERE swing_flag = 1) AS avg_swing_length,
            AVG(attack_angle) FILTER (WHERE swing_flag = 1) AS avg_attack_angle,
            AVG(CAST(pull_air_flag AS DOUBLE)) FILTER (
                WHERE batted_ball_flag = 1 AND pull_air_flag IS NOT NULL
            ) AS pull_air_rate,
            AVG(CAST(squared_up_flag AS DOUBLE)) FILTER (
                WHERE batted_ball_flag = 1 AND squared_up_flag IS NOT NULL
            ) AS squared_up_rate,
            AVG(CAST(chase_flag AS DOUBLE)) FILTER (
                WHERE in_zone_flag = 0 AND chase_flag IS NOT NULL
            ) AS chase_rate,
            AVG(CAST(whiff_flag AS DOUBLE)) FILTER (
                WHERE swing_flag = 1 AND whiff_flag IS NOT NULL
            ) AS whiff_rate
        FROM gold.training_hitter_process
        WHERE season = ? AND CAST(game_date AS DATE) <= ? AND batter_id IS NOT NULL
        GROUP BY batter_id
        ORDER BY batter_id
        """,
        [effective_season, cutoff],
    ).fetchdf()

    if raw_df.empty or not use_artifacts:
        return raw_df if not raw_df.empty else pd.DataFrame(columns=empty_cols)

    score_cols = list(
        dict.fromkeys(
            [
                "batter_id",
                "swing_flag",
                "whiff_flag",
                "batted_ball_flag",
            ]
            + list(artifacts["decision"]["swing_prob"]["features"])
            + list(artifacts["contact"]["contact_pitch_only"]["features"])
            + list(artifacts["power"]["power_plus_bat_tracking_and_pull_air"]["features"])
        )
    )
    pitch_df = con.execute(
        "SELECT "
        + ", ".join(score_cols)
        + f" FROM {SOURCE_TABLE} WHERE season = ? AND CAST(game_date AS DATE) <= ? AND batter_id IS NOT NULL",
        [effective_season, cutoff],
    ).fetchdf()

    scored = _score_pitch_frame_to_batters(pitch_df, artifacts)
    out = raw_df.merge(
        scored[
            [
                "batter_id",
                "decision_plus",
                "contact_plus",
                "power_plus",
                "process_plus",
                "selective_aggression",
                "bad_chase_rate",
            ]
        ],
        on="batter_id",
        how="left",
    )
    return out[SCORED_PIT_COLUMNS]


def _aggregate_full_pa_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate full-PA wOBA and HR/PA per batter (including walks, HBPs, strikeouts)."""
    if df.empty:
        return pd.DataFrame(columns=["batter_id", "pa", "woba", "hr_per_pa"])
    work = pd.DataFrame(
        {
            "batter_id": df["batter_id"].astype(int).to_numpy(),
            "woba_denom": pd.to_numeric(df["woba_denom"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
            "woba_value": pd.to_numeric(df["woba_value"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
            "hr": (pd.to_numeric(df["home_run_flag"], errors="coerce").fillna(0.0) == 1.0).astype(float).to_numpy(),
        }
    )
    agg = work.groupby("batter_id", as_index=False).agg(
        pa=("woba_denom", "sum"),
        woba_num=("woba_value", "sum"),
        hr_count=("hr", "sum"),
    )
    agg = agg[agg["pa"] > 0].copy()
    agg["woba"] = agg["woba_num"] / agg["pa"]
    agg["hr_per_pa"] = agg["hr_count"] / agg["pa"]
    return agg[["batter_id", "pa", "woba", "hr_per_pa"]]


def _aggregate_physical_rates(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "batter_id",
                "swings",
                "bbe",
                "avg_bat_speed",
                "avg_swing_length",
                "avg_attack_angle",
                "pull_air_rate",
                "squared_up_rate",
                "chase_rate",
                "whiff_rate",
            ]
        )
    bid = df["batter_id"].astype(int).to_numpy()
    sw_mask = df["swing_flag"] == 1
    bbe_mask = df["batted_ball_flag"] == 1
    ooz_mask = df["in_zone_flag"] == 0

    base = pd.DataFrame({"batter_id": np.unique(bid)})

    sw_df = df[sw_mask]
    if not sw_df.empty:
        sw_agg = sw_df.groupby("batter_id", as_index=False).agg(
            swings=("swing_flag", "size"),
            avg_bat_speed=("bat_speed", "mean"),
            avg_swing_length=("swing_length", "mean"),
            avg_attack_angle=("attack_angle", "mean"),
            whiff_rate=("whiff_flag", "mean"),
        )
    else:
        sw_agg = pd.DataFrame(
            columns=[
                "batter_id",
                "swings",
                "avg_bat_speed",
                "avg_swing_length",
                "avg_attack_angle",
                "whiff_rate",
            ]
        )

    bbe_df = df[bbe_mask]
    if not bbe_df.empty:
        bbe_agg = bbe_df.groupby("batter_id", as_index=False).agg(
            bbe=("batted_ball_flag", "size"),
            pull_air_rate=("pull_air_flag", "mean"),
            squared_up_rate=("squared_up_flag", "mean"),
        )
    else:
        bbe_agg = pd.DataFrame(columns=["batter_id", "bbe", "pull_air_rate", "squared_up_rate"])

    ooz_df = df[ooz_mask]
    if not ooz_df.empty:
        ooz_agg = ooz_df.groupby("batter_id", as_index=False).agg(chase_rate=("chase_flag", "mean"))
    else:
        ooz_agg = pd.DataFrame(columns=["batter_id", "chase_rate"])

    out = base.merge(sw_agg, on="batter_id", how="left").merge(bbe_agg, on="batter_id", how="left").merge(
        ooz_agg, on="batter_id", how="left"
    )
    out["swings"] = out["swings"].fillna(0).astype(int)
    out["bbe"] = out["bbe"].fillna(0).astype(int)
    return out


def _derive_team_and_bats(season_df: pd.DataFrame) -> pd.DataFrame:
    """Derive deterministic normalized team and handedness ('S' if both L and R appear) per batter."""
    if season_df.empty:
        return pd.DataFrame(columns=["batter_id", "team", "bats"])
    ordered = season_df.sort_values(
        ["game_date", "game_pk", "at_bat_number", "pitch_number", "pitch_id"],
        kind="mergesort",
    )
    rows: list[dict[str, Any]] = []
    for batter_id, grp in ordered.groupby("batter_id", sort=False):
        teams = grp["batter_team"].dropna().astype(str)
        raw_team = teams.iloc[-1] if len(teams) > 0 else None
        team = normalize_team(raw_team) or "UNK"

        stands = grp["batter_stand"].dropna().astype(str).str.upper()
        stand_set = {s for s in stands.unique() if s in {"L", "R"}}
        if stand_set == {"L", "R"}:
            bats = "S"
        elif len(stands) > 0:
            bats = stands.iloc[-1]
        else:
            bats = "R"
        rows.append({"batter_id": int(batter_id), "team": team, "bats": bats})
    return pd.DataFrame(rows)


def _evaluate_cross_season_target(
    merged: pd.DataFrame,
    target_col: str,
    predictor_map: dict[str, str],
    baseline_col: str,
    comparison_pairs: list[tuple[str, str, str]],
    *,
    n_boot: int,
) -> dict[str, Any]:
    y = merged[target_col].to_numpy(dtype=float)
    clusters = merged["batter_id"].to_numpy()
    predictors_report: dict[str, dict[str, float | int]] = {}
    for label, col in predictor_map.items():
        x = merged[col].to_numpy(dtype=float)
        mask = np.isfinite(y) & np.isfinite(x)
        rho = _safe_spearman_rho(y[mask], x[mask])
        r = _safe_pearson_r(y[mask], x[mask])
        predictors_report[label] = {
            "n_batters": int(mask.sum()),
            "spearman_rho": _safe_float(rho),
            "pearson_r": _safe_float(r),
            "r2": _safe_float(r * r),
        }

    bootstraps: dict[str, dict[str, Any]] = {}
    for comp_name, col_a, col_b in comparison_pairs:
        xa = merged[col_a].to_numpy(dtype=float)
        xb = merged[col_b].to_numpy(dtype=float)
        mask = np.isfinite(y) & np.isfinite(xa) & np.isfinite(xb)
        boot = cluster_bootstrap_metric_diff(
            y[mask],
            xa[mask],
            xb[mask],
            clusters[mask],
            metric_fn=_safe_spearman_rho,
            n_boot=n_boot,
            seed=42,
        )
        bootstraps[comp_name] = {
            "metric": "spearman_rho_diff",
            "predictor_a": col_a,
            "predictor_b": col_b,
            **boot,
        }

    return {
        "target": target_col,
        "baseline_column": baseline_col,
        "n_batters": int(len(merged)),
        "predictors": predictors_report,
        "bootstraps_spearman": bootstraps,
    }


def train_hitter_process(
    config_path: str,
    *,
    max_rows_per_split: int | None = None,
    n_boot: int = 300,
    offline: bool = False,
) -> dict[str, Any]:
    """Train all three Process+ submodels + HR companion, validate out-of-time, and export artifacts."""
    # Enforce zero same-pitch post-contact leakage on every Power+/HR feature set up front.
    power_step_features: dict[str, list[str]] = {
        "power_pitch_and_history": list(PITCH_CONTEXT_FEATURES) + list(POWER_HISTORY_FEATURES),
        "power_plus_bat_tracking": (
            list(PITCH_CONTEXT_FEATURES) + list(POWER_HISTORY_FEATURES) + list(BAT_TRACKING_FEATURES)
        ),
        "power_plus_bat_tracking_and_pull_air": (
            list(PITCH_CONTEXT_FEATURES)
            + list(POWER_HISTORY_FEATURES)
            + list(BAT_TRACKING_FEATURES)
            + list(POWER_PULL_AIR_HISTORY_FEATURES)
        ),
    }
    hr_step_features: dict[str, list[str]] = {
        "hr_pitch_and_history": list(power_step_features["power_pitch_and_history"]),
        "hr_plus_bat_tracking": list(power_step_features["power_plus_bat_tracking"]),
        "hr_plus_bat_tracking_and_pull_air": list(
            power_step_features["power_plus_bat_tracking_and_pull_air"]
        ),
    }
    for feat_list in list(power_step_features.values()) + list(hr_step_features.values()):
        assert_power_feature_contract(feat_list)

    contact_step_features: dict[str, list[str]] = {
        "contact_pitch_only": list(PITCH_CONTEXT_FEATURES),
        "contact_with_history": list(PITCH_CONTEXT_FEATURES) + list(CONTACT_HISTORY_FEATURES),
        "contact_with_bat_tracking": (
            list(PITCH_CONTEXT_FEATURES)
            + list(CONTACT_HISTORY_FEATURES)
            + list(BAT_TRACKING_FEATURES)
        ),
    }

    config = load_config(config_path)
    database_path = project_path(config["paths"]["database"])
    outputs_dir = project_path(config["paths"]["outputs_dir"])
    model_dir = outputs_dir / "models"
    predictions_dir = outputs_dir / "predictions"
    model_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(database_path), read_only=True)
    try:
        available = {row[0] for row in con.execute(f"DESCRIBE {SOURCE_TABLE}").fetchall()}
        missing = sorted(set(MODEL_QUERY_COLUMNS) - available)
        if missing:
            raise ValueError(f"Training mart {SOURCE_TABLE} is missing required columns: {missing}")
        frame = con.execute(
            "SELECT "
            + ", ".join(MODEL_QUERY_COLUMNS)
            + f" FROM {SOURCE_TABLE} ORDER BY game_date, game_pk, at_bat_number, pitch_number, pitch_id"
        ).fetchdf()
    finally:
        con.close()

    frame = frame[frame["batter_id"].notna()].copy()
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    split = make_time_split(frame, config["model_evaluation"])
    train = limit_rows(split.train, max_rows_per_split, 42).reset_index(drop=True)
    validation = limit_rows(split.validation, max_rows_per_split, 43).reset_index(drop=True)
    test = limit_rows(split.test, max_rows_per_split, 44).reset_index(drop=True)

    print(
        "Hitter Process+ time split | "
        f"train={train['game_date'].min().date()}..{train['game_date'].max().date()} ({len(train):,}), "
        f"val={validation['game_date'].min().date()}..{validation['game_date'].max().date()} ({len(validation):,}), "
        f"test={test['game_date'].min().date()}..{test['game_date'].max().date()} ({len(test):,})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Sub-model 1: Decision+ (SEAGER pitch-level decision value)
    # ------------------------------------------------------------------
    sw_train = train[train["swing_flag"].notna()].reset_index(drop=True)
    sw_val = validation[validation["swing_flag"].notna()].reset_index(drop=True)
    sw_test = test[test["swing_flag"].notna()].reset_index(drop=True)
    swing_prob_res = _fit_select_binary_family(
        sw_train,
        sw_val,
        sw_test,
        PITCH_CONTEXT_FEATURES,
        "swing_flag",
        label="decision_swing_prob",
    )

    vs_train = train[(train["swing_flag"] == 1) & train["delta_run_exp"].notna()].reset_index(drop=True)
    vs_val = validation[(validation["swing_flag"] == 1) & validation["delta_run_exp"].notna()].reset_index(drop=True)
    vs_test = test[(test["swing_flag"] == 1) & test["delta_run_exp"].notna()].reset_index(drop=True)
    v_swing_res = _fit_select_regression_family(
        vs_train,
        vs_val,
        vs_test,
        PITCH_CONTEXT_FEATURES,
        "delta_run_exp",
        label="decision_v_swing",
    )

    vt_train = train[(train["swing_flag"] == 0) & train["delta_run_exp"].notna()].reset_index(drop=True)
    vt_val = validation[(validation["swing_flag"] == 0) & validation["delta_run_exp"].notna()].reset_index(drop=True)
    vt_test = test[(test["swing_flag"] == 0) & test["delta_run_exp"].notna()].reset_index(drop=True)
    v_take_res = _fit_select_regression_family(
        vt_train,
        vt_val,
        vt_test,
        PITCH_CONTEXT_FEATURES,
        "delta_run_exp",
        label="decision_v_take",
    )

    print("Generating 5-fold batter-grouped 2025 OOF predictions for Decision+...", flush=True)
    p_swing_oof, v_swing_oof, v_take_oof = _generate_decision_oof(
        train,
        swing_prob_res["builder"],
        v_swing_res["builder"],
        v_take_res["builder"],
        PITCH_CONTEXT_FEATURES,
        n_splits=5,
    )
    delta_oof = v_swing_oof - v_take_oof
    swing_arr_train = pd.to_numeric(train["swing_flag"], errors="coerce").to_numpy(dtype=float)
    decision_rv_oof = (swing_arr_train - p_swing_oof) * delta_oof
    decision_prior_mean = _safe_float(np.nanmean(decision_rv_oof), 0.0)
    attack_threshold = _safe_float(np.nanpercentile(delta_oof, 75), 0.0)
    take_threshold = _safe_float(np.nanpercentile(delta_oof, 25), 0.0)

    dec_oof_batters = _aggregate_batter_decision(
        train,
        p_swing=p_swing_oof,
        v_swing=v_swing_oof,
        v_take=v_take_oof,
        attack_threshold=attack_threshold,
        take_threshold=take_threshold,
        prior_mean=decision_prior_mean,
        k_decision=K_DECISION,
    )
    dec_cal = {
        "k_decision": float(K_DECISION),
        "prior_mean": decision_prior_mean,
        **fit_hitter_plus_calibration(
            dec_oof_batters["decision_rv_per_100"],
            qualified_mask=dec_oof_batters["pitches"] >= MIN_PITCHES_DECISION_CAL,
            min_qualification_label=f"pitches>={MIN_PITCHES_DECISION_CAL}",
        ),
    }
    dec_oof_batters["decision_plus"] = to_hitter_plus_index(
        dec_oof_batters["decision_rv_per_100"],
        ref_mean=float(dec_cal["oof_mean"]),
        ref_std=float(dec_cal["oof_sd"]),
    )

    # ------------------------------------------------------------------
    # Sub-model 2: Contact+ (swing contact ablation)
    # ------------------------------------------------------------------
    con_train = train[(train["swing_flag"] == 1) & train["whiff_flag"].notna()].copy().reset_index(drop=True)
    con_val = validation[(validation["swing_flag"] == 1) & validation["whiff_flag"].notna()].copy().reset_index(drop=True)
    con_test = test[(test["swing_flag"] == 1) & test["whiff_flag"].notna()].copy().reset_index(drop=True)
    for part in (con_train, con_val, con_test):
        part["contact_flag"] = (1 - part["whiff_flag"].astype(int)).astype(int)

    contact_results: dict[str, dict[str, Any]] = {}
    for step_name, feats in contact_step_features.items():
        contact_results[step_name] = _fit_select_binary_family(
            con_train,
            con_val,
            con_test,
            feats,
            "contact_flag",
            label=step_name,
        )

    y_con_val = con_val["contact_flag"].to_numpy(dtype=int)
    y_con_test = con_test["contact_flag"].to_numpy(dtype=int)
    con_val_clusters = con_val["game_pk"].to_numpy()
    con_test_clusters = con_test["game_pk"].to_numpy()
    contact_champ_name, contact_parsimony = select_champion_with_parsimony(
        metrics_by_model={k: {"validation": v["validation"]} for k, v in contact_results.items()},
        val_predictions={k: v["val_pred"] for k, v in contact_results.items()},
        y_val=y_con_val,
        cluster_ids=con_val_clusters,
        complexity_rank={
            "contact_pitch_only": 0,
            "contact_with_history": 1,
            "contact_with_bat_tracking": 2,
        },
        n_boot=n_boot,
        seed=42,
        metric_fn=binary_log_loss,
        metric_key="log_loss",
    )
    contact_test_bootstraps = {
        "history_vs_pitch_only_log_loss": cluster_bootstrap_metric_diff(
            y_con_test,
            contact_results["contact_with_history"]["test_pred"],
            contact_results["contact_pitch_only"]["test_pred"],
            con_test_clusters,
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=42,
        ),
        "bat_tracking_vs_history_log_loss": cluster_bootstrap_metric_diff(
            y_con_test,
            contact_results["contact_with_bat_tracking"]["test_pred"],
            contact_results["contact_with_history"]["test_pred"],
            con_test_clusters,
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=42,
        ),
        "bat_tracking_vs_pitch_only_log_loss": cluster_bootstrap_metric_diff(
            y_con_test,
            contact_results["contact_with_bat_tracking"]["test_pred"],
            contact_results["contact_pitch_only"]["test_pred"],
            con_test_clusters,
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=42,
        ),
        "bat_tracking_vs_history_brier": cluster_bootstrap_metric_diff(
            y_con_test,
            contact_results["contact_with_bat_tracking"]["test_pred"],
            contact_results["contact_with_history"]["test_pred"],
            con_test_clusters,
            metric_fn=brier_score_loss,
            n_boot=n_boot,
            seed=42,
        ),
    }

    print("Generating 5-fold batter-grouped 2025 OOF predictions for Contact+...", flush=True)
    p_contact_pitch_oof = _generate_grouped_oof_binary(
        con_train,
        contact_results["contact_pitch_only"]["builder"],
        contact_step_features["contact_pitch_only"],
        "contact_flag",
        n_splits=5,
    )
    contact_resid_oof = con_train["contact_flag"].to_numpy(dtype=float) - p_contact_pitch_oof
    contact_prior_mean = _safe_float(np.nanmean(contact_resid_oof), 0.0)
    con_oof_batters = _aggregate_batter_contact(
        con_train,
        p_contact_pitch=p_contact_pitch_oof,
        prior_mean=contact_prior_mean,
        k_contact=K_CONTACT,
    )
    con_cal = {
        "k_contact": float(K_CONTACT),
        "prior_mean": contact_prior_mean,
        **fit_hitter_plus_calibration(
            con_oof_batters["contact_above_expected"],
            qualified_mask=con_oof_batters["swings"] >= MIN_SWINGS_CONTACT_CAL,
            min_qualification_label=f"swings>={MIN_SWINGS_CONTACT_CAL}",
        ),
    }
    con_oof_batters["contact_plus"] = to_hitter_plus_index(
        con_oof_batters["contact_above_expected"],
        ref_mean=float(con_cal["oof_mean"]),
        ref_std=float(con_cal["oof_sd"]),
    )

    # ------------------------------------------------------------------
    # Sub-model 3A: Power+ (xwOBAcon regression ablation, zero same-pitch leakage)
    # ------------------------------------------------------------------
    pow_train = train[(train["batted_ball_flag"] == 1) & train["estimated_woba"].notna()].reset_index(drop=True)
    pow_val = validation[(validation["batted_ball_flag"] == 1) & validation["estimated_woba"].notna()].reset_index(drop=True)
    pow_test = test[(test["batted_ball_flag"] == 1) & test["estimated_woba"].notna()].reset_index(drop=True)

    power_results: dict[str, dict[str, Any]] = {}
    for step_name, feats in power_step_features.items():
        assert_power_feature_contract(feats)
        power_results[step_name] = _fit_select_regression_family(
            pow_train,
            pow_val,
            pow_test,
            feats,
            "estimated_woba",
            label=step_name,
        )

    y_pow_val = pow_val["estimated_woba"].to_numpy(dtype=float)
    y_pow_test = pow_test["estimated_woba"].to_numpy(dtype=float)
    pow_val_clusters = pow_val["game_pk"].to_numpy()
    pow_test_clusters = pow_test["game_pk"].to_numpy()
    power_champ_name, power_parsimony = select_champion_with_parsimony(
        metrics_by_model={k: {"validation": v["validation"]} for k, v in power_results.items()},
        val_predictions={k: v["val_pred"] for k, v in power_results.items()},
        y_val=y_pow_val,
        cluster_ids=pow_val_clusters,
        complexity_rank={
            "power_pitch_and_history": 0,
            "power_plus_bat_tracking": 1,
            "power_plus_bat_tracking_and_pull_air": 2,
        },
        n_boot=n_boot,
        seed=42,
        metric_fn=root_mean_squared_error,
        metric_key="rmse",
    )
    power_test_bootstraps = {
        "bat_tracking_vs_pitch_and_history_rmse": cluster_bootstrap_metric_diff(
            y_pow_test,
            power_results["power_plus_bat_tracking"]["test_pred"],
            power_results["power_pitch_and_history"]["test_pred"],
            pow_test_clusters,
            metric_fn=root_mean_squared_error,
            n_boot=n_boot,
            seed=42,
        ),
        "pull_air_vs_bat_tracking_rmse": cluster_bootstrap_metric_diff(
            y_pow_test,
            power_results["power_plus_bat_tracking_and_pull_air"]["test_pred"],
            power_results["power_plus_bat_tracking"]["test_pred"],
            pow_test_clusters,
            metric_fn=root_mean_squared_error,
            n_boot=n_boot,
            seed=42,
        ),
        "pull_air_vs_pitch_and_history_rmse": cluster_bootstrap_metric_diff(
            y_pow_test,
            power_results["power_plus_bat_tracking_and_pull_air"]["test_pred"],
            power_results["power_pitch_and_history"]["test_pred"],
            pow_test_clusters,
            metric_fn=root_mean_squared_error,
            n_boot=n_boot,
            seed=42,
        ),
    }

    print("Generating 5-fold batter-grouped 2025 OOF predictions for Power+...", flush=True)
    power_full_step = "power_plus_bat_tracking_and_pull_air"
    pred_xwoba_oof = _generate_grouped_oof_regression(
        pow_train,
        power_results[power_full_step]["builder"],
        power_step_features[power_full_step],
        "estimated_woba",
        n_splits=5,
    )
    power_prior_mean = _safe_float(np.nanmean(pred_xwoba_oof), 0.35)
    pow_oof_batters = _aggregate_batter_power(
        pow_train,
        pred_xwobacon=pred_xwoba_oof,
        prior_mean=power_prior_mean,
        k_power=K_POWER,
    )
    pow_cal = {
        "k_power": float(K_POWER),
        "prior_mean": power_prior_mean,
        **fit_hitter_plus_calibration(
            pow_oof_batters["expected_xwobacon"],
            qualified_mask=pow_oof_batters["bbe"] >= MIN_BBE_POWER_CAL,
            min_qualification_label=f"bbe>={MIN_BBE_POWER_CAL}",
        ),
    }
    pow_oof_batters["power_plus"] = to_hitter_plus_index(
        pow_oof_batters["expected_xwobacon"],
        ref_mean=float(pow_cal["oof_mean"]),
        ref_std=float(pow_cal["oof_sd"]),
    )

    # ------------------------------------------------------------------
    # Sub-model 3B: Companion HR probability ablation (zero same-pitch leakage)
    # ------------------------------------------------------------------
    hr_train = train[(train["batted_ball_flag"] == 1) & train["home_run_flag"].notna()].reset_index(drop=True)
    hr_val = validation[(validation["batted_ball_flag"] == 1) & validation["home_run_flag"].notna()].reset_index(drop=True)
    hr_test = test[(test["batted_ball_flag"] == 1) & test["home_run_flag"].notna()].reset_index(drop=True)

    hr_results: dict[str, dict[str, Any]] = {}
    for step_name, feats in hr_step_features.items():
        assert_power_feature_contract(feats)
        hr_results[step_name] = _fit_select_binary_family(
            hr_train,
            hr_val,
            hr_test,
            feats,
            "home_run_flag",
            label=step_name,
        )

    y_hr_val = hr_val["home_run_flag"].astype(int).to_numpy()
    y_hr_test = hr_test["home_run_flag"].astype(int).to_numpy()
    hr_val_clusters = hr_val["game_pk"].to_numpy()
    hr_test_clusters = hr_test["game_pk"].to_numpy()
    hr_champ_name, hr_parsimony = select_champion_with_parsimony(
        metrics_by_model={k: {"validation": v["validation"]} for k, v in hr_results.items()},
        val_predictions={k: v["val_pred"] for k, v in hr_results.items()},
        y_val=y_hr_val,
        cluster_ids=hr_val_clusters,
        complexity_rank={
            "hr_pitch_and_history": 0,
            "hr_plus_bat_tracking": 1,
            "hr_plus_bat_tracking_and_pull_air": 2,
        },
        n_boot=n_boot,
        seed=42,
        metric_fn=binary_log_loss,
        metric_key="log_loss",
    )
    hr_test_bootstraps = {
        "bat_tracking_vs_pitch_and_history_log_loss": cluster_bootstrap_metric_diff(
            y_hr_test,
            hr_results["hr_plus_bat_tracking"]["test_pred"],
            hr_results["hr_pitch_and_history"]["test_pred"],
            hr_test_clusters,
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=42,
        ),
        "pull_air_vs_bat_tracking_log_loss": cluster_bootstrap_metric_diff(
            y_hr_test,
            hr_results["hr_plus_bat_tracking_and_pull_air"]["test_pred"],
            hr_results["hr_plus_bat_tracking"]["test_pred"],
            hr_test_clusters,
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=42,
        ),
        "pull_air_vs_pitch_and_history_log_loss": cluster_bootstrap_metric_diff(
            y_hr_test,
            hr_results["hr_plus_bat_tracking_and_pull_air"]["test_pred"],
            hr_results["hr_pitch_and_history"]["test_pred"],
            hr_test_clusters,
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=42,
        ),
    }

    # ------------------------------------------------------------------
    # Composite Process+ via non-negative Ridge on 2025 H1 OOF -> 2025 H2 full-PA wOBA
    # ------------------------------------------------------------------
    h1_mask = train["game_date"].between(pd.Timestamp("2025-03-18"), pd.Timestamp("2025-06-30"))
    h2_mask = train["game_date"].between(pd.Timestamp("2025-07-01"), pd.Timestamp("2025-09-28"))

    h1_dec = _aggregate_batter_decision(
        train[h1_mask],
        p_swing=p_swing_oof[h1_mask.to_numpy()],
        v_swing=v_swing_oof[h1_mask.to_numpy()],
        v_take=v_take_oof[h1_mask.to_numpy()],
        attack_threshold=attack_threshold,
        take_threshold=take_threshold,
        prior_mean=decision_prior_mean,
        k_decision=K_DECISION,
    )
    h1_dec["decision_plus"] = to_hitter_plus_index(
        h1_dec["decision_rv_per_100"], float(dec_cal["oof_mean"]), float(dec_cal["oof_sd"])
    )

    con_h1_mask = con_train["game_date"].between(pd.Timestamp("2025-03-18"), pd.Timestamp("2025-06-30"))
    h1_con = _aggregate_batter_contact(
        con_train[con_h1_mask],
        p_contact_pitch=p_contact_pitch_oof[con_h1_mask.to_numpy()],
        prior_mean=contact_prior_mean,
        k_contact=K_CONTACT,
    )
    h1_con["contact_plus"] = to_hitter_plus_index(
        h1_con["contact_above_expected"], float(con_cal["oof_mean"]), float(con_cal["oof_sd"])
    )

    pow_h1_mask = pow_train["game_date"].between(pd.Timestamp("2025-03-18"), pd.Timestamp("2025-06-30"))
    h1_pow = _aggregate_batter_power(
        pow_train[pow_h1_mask],
        pred_xwobacon=pred_xwoba_oof[pow_h1_mask.to_numpy()],
        prior_mean=power_prior_mean,
        k_power=K_POWER,
    )
    h1_pow["power_plus"] = to_hitter_plus_index(
        h1_pow["expected_xwobacon"], float(pow_cal["oof_mean"]), float(pow_cal["oof_sd"])
    )

    h1_pa = _aggregate_full_pa_outcomes(train[h1_mask]).rename(columns={"pa": "pa_h1", "woba": "woba_h1"})
    h2_pa = _aggregate_full_pa_outcomes(train[h2_mask]).rename(columns={"pa": "pa_h2", "woba": "woba_h2"})

    h1_h2 = (
        h1_pa[["batter_id", "pa_h1", "woba_h1"]]
        .merge(h2_pa[["batter_id", "pa_h2", "woba_h2"]], on="batter_id", how="inner")
        .merge(h1_dec[["batter_id", "decision_plus"]], on="batter_id", how="left")
        .merge(h1_con[["batter_id", "contact_plus"]], on="batter_id", how="left")
        .merge(h1_pow[["batter_id", "power_plus"]], on="batter_id", how="left")
    )
    h1_h2["decision_plus"] = h1_h2["decision_plus"].fillna(100.0)
    h1_h2["contact_plus"] = h1_h2["contact_plus"].fillna(100.0)
    h1_h2["power_plus"] = h1_h2["power_plus"].fillna(100.0)
    h1_h2_qual = h1_h2[(h1_h2["pa_h1"] >= MIN_PA_H1_RIDGE) & (h1_h2["pa_h2"] >= 1)].copy()

    ridge_model: Ridge | None = None
    used_equal_fallback = False
    raw_coefs = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    intercept = 0.0
    if len(h1_h2_qual) >= 10:
        X_ridge = h1_h2_qual[["decision_plus", "contact_plus", "power_plus"]].to_numpy(dtype=float)
        y_ridge = h1_h2_qual["woba_h2"].to_numpy(dtype=float)
        w_ridge = h1_h2_qual["pa_h2"].to_numpy(dtype=float)
        ridge_model = Ridge(alpha=10.0, positive=True, random_state=42)
        ridge_model.fit(X_ridge, y_ridge, sample_weight=w_ridge)
        coefs = np.maximum(np.asarray(ridge_model.coef_, dtype=float), 0.0)
        intercept = _safe_float(ridge_model.intercept_, 0.0)
        if float(np.sum(coefs)) > 1e-12:
            raw_coefs = [float(c) for c in coefs]
            norm = coefs / float(np.sum(coefs))
            weights = {
                "decision_plus": float(norm[0]),
                "contact_plus": float(norm[1]),
                "power_plus": float(norm[2]),
            }
        else:
            used_equal_fallback = True
            weights = {
                "decision_plus": 1.0 / 3.0,
                "contact_plus": 1.0 / 3.0,
                "power_plus": 1.0 / 3.0,
            }
    else:
        used_equal_fallback = True
        weights = {
            "decision_plus": 1.0 / 3.0,
            "contact_plus": 1.0 / 3.0,
            "power_plus": 1.0 / 3.0,
        }

    # Calibrate Process+ on full-season 2025 OOF batters
    oof_2025 = (
        dec_oof_batters[["batter_id", "pitches", "decision_rv_per_100", "decision_plus", "selective_aggression", "bad_chase_rate"]]
        .merge(
            con_oof_batters[["batter_id", "swings", "contact_above_expected", "contact_plus"]],
            on="batter_id",
            how="left",
        )
        .merge(
            pow_oof_batters[["batter_id", "bbe", "expected_xwobacon", "power_plus"]],
            on="batter_id",
            how="left",
        )
    )
    oof_2025["swings"] = oof_2025["swings"].fillna(0).astype(int)
    oof_2025["bbe"] = oof_2025["bbe"].fillna(0).astype(int)
    oof_2025["contact_plus"] = oof_2025["contact_plus"].fillna(
        float(to_hitter_plus_index([con_cal["prior_mean"]], con_cal["oof_mean"], con_cal["oof_sd"])[0])
    )
    oof_2025["power_plus"] = oof_2025["power_plus"].fillna(
        float(to_hitter_plus_index([pow_cal["prior_mean"]], pow_cal["oof_mean"], pow_cal["oof_sd"])[0])
    )
    oof_2025["raw_process"] = (
        weights["decision_plus"] * oof_2025["decision_plus"]
        + weights["contact_plus"] * oof_2025["contact_plus"]
        + weights["power_plus"] * oof_2025["power_plus"]
    )
    process_cal = fit_hitter_plus_calibration(
        oof_2025["raw_process"],
        qualified_mask=oof_2025["pitches"] >= MIN_PITCHES_DECISION_CAL,
        min_qualification_label=f"pitches>={MIN_PITCHES_DECISION_CAL}",
    )
    oof_2025["process_plus"] = to_hitter_plus_index(
        oof_2025["raw_process"],
        ref_mean=float(process_cal["oof_mean"]),
        ref_std=float(process_cal["oof_sd"]),
    )

    # ------------------------------------------------------------------
    # 2025 -> 2026 Cross-Season Validation on untouched 2026 test window
    # ------------------------------------------------------------------
    pa_2025 = _aggregate_full_pa_outcomes(train).rename(
        columns={"pa": "pa_2025", "woba": "observed_2025_woba", "hr_per_pa": "observed_2025_hr_per_pa"}
    )
    phys_2025 = _aggregate_physical_rates(train).rename(
        columns={
            "avg_bat_speed": "avg_bat_speed_2025",
            "pull_air_rate": "pull_air_rate_2025",
            "squared_up_rate": "squared_up_rate_2025",
        }
    )
    pa_2026_test = _aggregate_full_pa_outcomes(test).rename(
        columns={"pa": "pa_2026_test", "woba": "woba_2026_test", "hr_per_pa": "hr_per_pa_2026_test"}
    )
    cross_all = (
        oof_2025[["batter_id", "decision_plus", "contact_plus", "power_plus", "process_plus"]]
        .rename(
            columns={
                "decision_plus": "decision_plus_2025",
                "contact_plus": "contact_plus_2025",
                "power_plus": "power_plus_2025",
                "process_plus": "process_plus_2025",
            }
        )
        .merge(pa_2025, on="batter_id", how="inner")
        .merge(
            phys_2025[["batter_id", "avg_bat_speed_2025", "pull_air_rate_2025", "squared_up_rate_2025"]],
            on="batter_id",
            how="left",
        )
        .merge(pa_2026_test, on="batter_id", how="inner")
    )
    cross_qual = cross_all[
        (cross_all["pa_2025"] >= MIN_PA_CROSS_SEASON) & (cross_all["pa_2026_test"] >= MIN_PA_CROSS_SEASON)
    ].copy()
    cross_used_fallback = False
    if len(cross_qual) < 5:
        cross_qual = cross_all[(cross_all["pa_2025"] >= 1) & (cross_all["pa_2026_test"] >= 1)].copy()
        cross_used_fallback = True

    woba_validation = _evaluate_cross_season_target(
        cross_qual,
        target_col="woba_2026_test",
        predictor_map={
            "observed_2025_woba": "observed_2025_woba",
            "process_plus_2025": "process_plus_2025",
            "power_plus_2025": "power_plus_2025",
            "decision_plus_2025": "decision_plus_2025",
            "contact_plus_2025": "contact_plus_2025",
            "avg_bat_speed_2025": "avg_bat_speed_2025",
            "pull_air_rate_2025": "pull_air_rate_2025",
        },
        baseline_col="observed_2025_woba",
        comparison_pairs=[
            ("process_plus_vs_observed_woba", "process_plus_2025", "observed_2025_woba"),
            ("power_plus_vs_observed_woba", "power_plus_2025", "observed_2025_woba"),
        ],
        n_boot=n_boot,
    )
    hr_validation = _evaluate_cross_season_target(
        cross_qual,
        target_col="hr_per_pa_2026_test",
        predictor_map={
            "observed_2025_hr_per_pa": "observed_2025_hr_per_pa",
            "process_plus_2025": "process_plus_2025",
            "power_plus_2025": "power_plus_2025",
            "decision_plus_2025": "decision_plus_2025",
            "contact_plus_2025": "contact_plus_2025",
            "avg_bat_speed_2025": "avg_bat_speed_2025",
            "pull_air_rate_2025": "pull_air_rate_2025",
        },
        baseline_col="observed_2025_hr_per_pa",
        comparison_pairs=[
            ("power_plus_vs_observed_hr_per_pa", "power_plus_2025", "observed_2025_hr_per_pa"),
            ("process_plus_vs_observed_hr_per_pa", "process_plus_2025", "observed_2025_hr_per_pa"),
            ("avg_bat_speed_vs_observed_hr_per_pa", "avg_bat_speed_2025", "observed_2025_hr_per_pa"),
        ],
        n_boot=n_boot,
    )

    # ------------------------------------------------------------------
    # Save frozen 2025 model artifacts
    # ------------------------------------------------------------------
    trained_through = train["game_date"].max().date().isoformat()
    decision_bundle = {
        "swing_prob": {
            "pipeline": swing_prob_res["pipeline"],
            "features": swing_prob_res["features"],
            "numeric_features": swing_prob_res["numeric_features"],
            "categorical_features": swing_prob_res["categorical_features"],
            "model_family": swing_prob_res["selected_model_family"],
        },
        "v_swing": {
            "pipeline": v_swing_res["pipeline"],
            "features": v_swing_res["features"],
            "numeric_features": v_swing_res["numeric_features"],
            "categorical_features": v_swing_res["categorical_features"],
            "model_family": v_swing_res["selected_model_family"],
        },
        "v_take": {
            "pipeline": v_take_res["pipeline"],
            "features": v_take_res["features"],
            "numeric_features": v_take_res["numeric_features"],
            "categorical_features": v_take_res["categorical_features"],
            "model_family": v_take_res["selected_model_family"],
        },
        "attack_threshold": attack_threshold,
        "take_threshold": take_threshold,
        "calibration": dec_cal,
        "trained_through": trained_through,
    }
    contact_bundle = {
        "contact_pitch_only": {
            "pipeline": contact_results["contact_pitch_only"]["pipeline"],
            "features": contact_results["contact_pitch_only"]["features"],
            "numeric_features": contact_results["contact_pitch_only"]["numeric_features"],
            "categorical_features": contact_results["contact_pitch_only"]["categorical_features"],
            "model_family": contact_results["contact_pitch_only"]["selected_model_family"],
        },
        "contact_with_bat_tracking": {
            "pipeline": contact_results["contact_with_bat_tracking"]["pipeline"],
            "features": contact_results["contact_with_bat_tracking"]["features"],
            "numeric_features": contact_results["contact_with_bat_tracking"]["numeric_features"],
            "categorical_features": contact_results["contact_with_bat_tracking"]["categorical_features"],
            "model_family": contact_results["contact_with_bat_tracking"]["selected_model_family"],
        },
        "calibration": con_cal,
        "trained_through": trained_through,
    }
    power_bundle = {
        "power_plus_bat_tracking_and_pull_air": {
            "pipeline": power_results[power_full_step]["pipeline"],
            "features": power_results[power_full_step]["features"],
            "numeric_features": power_results[power_full_step]["numeric_features"],
            "categorical_features": power_results[power_full_step]["categorical_features"],
            "model_family": power_results[power_full_step]["selected_model_family"],
        },
        "hr_champion": {
            "step_name": hr_champ_name,
            "pipeline": hr_results[hr_champ_name]["pipeline"],
            "features": hr_results[hr_champ_name]["features"],
            "numeric_features": hr_results[hr_champ_name]["numeric_features"],
            "categorical_features": hr_results[hr_champ_name]["categorical_features"],
            "model_family": hr_results[hr_champ_name]["selected_model_family"],
        },
        "calibration": pow_cal,
        "process_ridge": {
            "model": ridge_model,
            "weights": weights,
            "raw_coef": raw_coefs,
            "intercept": intercept,
            "alpha": 10.0,
            "positive": True,
            "h1_h2_batters": int(len(h1_h2_qual)),
            "used_fallback_equal_weights": bool(used_equal_fallback),
            "calibration": process_cal,
        },
        "trained_through": trained_through,
    }

    joblib.dump(decision_bundle, model_dir / "hitter_decision_models.joblib")
    joblib.dump(contact_bundle, model_dir / "hitter_contact_model.joblib")
    joblib.dump(power_bundle, model_dir / "hitter_power_model.joblib")

    # ------------------------------------------------------------------
    # Full-2026 Season Leaderboard (scored strictly by 2025-frozen models)
    # ------------------------------------------------------------------
    season_2026 = frame[frame["season"] == 2026].copy()
    if season_2026.empty:
        season_2026 = pd.concat([validation, test], ignore_index=True)
    max_2026_date = season_2026["game_date"].max().date()
    leaderboard_window = f"2026 Season (through {max_2026_date.isoformat()})"

    artifacts_bundle = {
        "decision": decision_bundle,
        "contact": contact_bundle,
        "power": power_bundle,
    }
    scored_2026 = _score_pitch_frame_to_batters(season_2026, artifacts_bundle)
    phys_2026 = _aggregate_physical_rates(season_2026)
    pa_2026 = _aggregate_full_pa_outcomes(season_2026)[["batter_id", "pa"]]
    pitch_counts_2026 = season_2026.groupby("batter_id", as_index=False).size().rename(columns={"size": "pitches"})
    team_bats_2026 = _derive_team_and_bats(season_2026)
    name_map = load_batter_name_map(outputs_dir, 2026, max_2026_date, offline=offline)

    leaderboard = (
        pitch_counts_2026.merge(team_bats_2026, on="batter_id", how="left")
        .merge(phys_2026, on="batter_id", how="left")
        .merge(pa_2026, on="batter_id", how="left")
        .merge(scored_2026, on="batter_id", how="left")
    )
    leaderboard["pa"] = leaderboard["pa"].fillna(0).astype(int)
    leaderboard["swings"] = leaderboard["swings"].fillna(0).astype(int)
    leaderboard["bbe"] = leaderboard["bbe"].fillna(0).astype(int)
    leaderboard["team"] = leaderboard["team"].fillna("UNK")
    leaderboard["bats"] = leaderboard["bats"].fillna("R")
    leaderboard["batter_name"] = [name_map[int(bid)] for bid in leaderboard["batter_id"]]
    leaderboard = leaderboard[leaderboard["pitches"] >= LEADERBOARD_MIN_PITCHES].copy()
    leaderboard["qualified_leaderboard"] = (leaderboard["pitches"] >= LEADERBOARD_QUALIFIED_PITCHES).astype(bool)
    leaderboard = leaderboard.sort_values(
        ["process_plus", "pitches", "batter_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    lb_columns = [
        "batter_id",
        "batter_name",
        "team",
        "bats",
        "pitches",
        "swings",
        "bbe",
        "pa",
        "decision_plus",
        "contact_plus",
        "power_plus",
        "process_plus",
        "decision_rv_per_100",
        "contact_above_expected",
        "expected_xwobacon",
        "selective_aggression",
        "bad_chase_rate",
        "avg_bat_speed",
        "avg_swing_length",
        "avg_attack_angle",
        "pull_air_rate",
        "squared_up_rate",
        "chase_rate",
        "whiff_rate",
        "qualified_leaderboard",
    ]
    leaderboard = leaderboard[lb_columns]
    leaderboard_path = predictions_dir / "hitter_process_leaderboard.csv"
    leaderboard.to_csv(leaderboard_path, index=False)

    # ------------------------------------------------------------------
    # Manifest (100% finite JSON, untouched 2026 test ablations)
    # ------------------------------------------------------------------
    def _strip_step_metrics(step_dict: dict[str, Any]) -> dict[str, Any]:
        return {
            "selected_model_family": step_dict["selected_model_family"],
            "features": step_dict["features"],
            "validation": step_dict["validation"],
            "test": step_dict["test"],
            "candidates": step_dict["candidates"],
        }

    manifest = _sanitize_json(
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": str(database_path),
            "source_table": SOURCE_TABLE,
            "seasons": sorted(frame["season"].astype(int).unique().tolist()),
            "evaluation_boundaries": config["model_evaluation"],
            "split": {
                "train_start": train["game_date"].min().date().isoformat(),
                "train_end": trained_through,
                "train_rows": int(len(train)),
                "validation_start": validation["game_date"].min().date().isoformat(),
                "validation_end": validation["game_date"].max().date().isoformat(),
                "validation_rows": int(len(validation)),
                "test_start": test["game_date"].min().date().isoformat(),
                "test_end": test["game_date"].max().date().isoformat(),
                "test_rows": int(len(test)),
            },
            "leaderboard_window": leaderboard_window,
            "leaderboard_summary": {
                "path": str(leaderboard_path),
                "total_batters": int(len(leaderboard)),
                "qualified_batters": int(leaderboard["qualified_leaderboard"].sum()),
                "min_pitches": int(LEADERBOARD_MIN_PITCHES),
                "qualified_min_pitches": int(LEADERBOARD_QUALIFIED_PITCHES),
            },
            "feature_contract": {
                "pitch_context_features": PITCH_CONTEXT_FEATURES,
                "bat_tracking_features": BAT_TRACKING_FEATURES,
                "contact_history_features": CONTACT_HISTORY_FEATURES,
                "power_history_features": POWER_HISTORY_FEATURES,
                "power_pull_air_history_features": POWER_PULL_AIR_HISTORY_FEATURES,
                "power_forbidden_same_pitch_columns": sorted(POWER_FORBIDDEN_SAME_PITCH_COLUMNS),
            },
            "library_versions": {
                "duckdb": duckdb.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "lightgbm": lightgbm.__version__,
            },
            "decision": {
                "swing_prob": _strip_step_metrics(swing_prob_res),
                "v_swing": _strip_step_metrics(v_swing_res),
                "v_take": _strip_step_metrics(v_take_res),
                "attack_threshold": attack_threshold,
                "take_threshold": take_threshold,
                "calibration": dec_cal,
            },
            "contact_ablation": {
                "champion_step": contact_champ_name,
                "parsimony_selection": contact_parsimony,
                "steps": {k: _strip_step_metrics(v) for k, v in contact_results.items()},
                "test_bootstraps": contact_test_bootstraps,
                "calibration": con_cal,
            },
            "power_ablation": {
                "champion_step": power_champ_name,
                "scoring_step": power_full_step,
                "parsimony_selection": power_parsimony,
                "steps": {k: _strip_step_metrics(v) for k, v in power_results.items()},
                "test_bootstraps": power_test_bootstraps,
                "calibration": pow_cal,
            },
            "hr_ablation": {
                "champion_step": hr_champ_name,
                "parsimony_selection": hr_parsimony,
                "steps": {k: _strip_step_metrics(v) for k, v in hr_results.items()},
                "test_bootstraps": hr_test_bootstraps,
            },
            "process_plus_weights": {
                **weights,
                "raw_ridge_coef": {
                    "decision_plus": raw_coefs[0],
                    "contact_plus": raw_coefs[1],
                    "power_plus": raw_coefs[2],
                },
                "intercept": intercept,
                "alpha": 10.0,
                "positive": True,
                "h1_h2_batters": int(len(h1_h2_qual)),
                "min_pa_h1": int(MIN_PA_H1_RIDGE),
                "used_fallback_equal_weights": bool(used_equal_fallback),
                "calibration": process_cal,
            },
            "cross_season_validation": {
                "qualification_min_pa": int(MIN_PA_CROSS_SEASON),
                "used_fallback": bool(cross_used_fallback),
                "n_batters": int(len(cross_qual)),
                "woba_2026_test": woba_validation,
                "hr_per_pa_2026_test": hr_validation,
            },
        }
    )

    manifest_path = model_dir / "hitter_process_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(
        f"Hitter Process+ complete | leaderboard={len(leaderboard)} batters "
        f"({int(leaderboard['qualified_leaderboard'].sum())} qualified) | "
        f"weights=({weights['decision_plus']:.3f}, {weights['contact_plus']:.3f}, {weights['power_plus']:.3f}) | "
        f"window={leaderboard_window}",
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train three-submodel pitch-level hitter Process+ (Decision+, Contact+, Power+ & HR) "
            "on gold.training_hitter_process."
        )
    )
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument(
        "--max-rows-per-split",
        type=int,
        default=None,
        help="Optional deterministic row cap per split for development runs.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=300,
        help="Number of cluster bootstrap resamples for paired 95%% CIs.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable live MLB Stats API batter name fetch; use local caches/fallback only.",
    )
    args = parser.parse_args(argv)
    train_hitter_process(
        args.config,
        max_rows_per_split=args.max_rows_per_split,
        n_boot=args.n_boot,
        offline=args.offline,
    )


if __name__ == "__main__":
    from src.artifact_lineage import run_versioned

    run_versioned("train_hitter_process_model", main)
