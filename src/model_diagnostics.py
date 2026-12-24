"""Model interpretability (SHAP), subgroup error slices, and post-scoring ML drift diagnostics."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.common import load_config, project_path
from src.model_stats import (
    PROB_CLIP_EPS,
    apply_calibrator,
    binary_log_loss,
    expected_calibration_error,
    probability_logit,
)


SEMANTIC_FEATURE_GROUPS: tuple[str, ...] = (
    "stuff",
    "location",
    "sequencing",
    "context",
    "prior_form",
)
COLD_START_TIER_ORDER: tuple[str, ...] = ("0", "1-50", "51-199", "200")
DRIFT_FEATURES: tuple[str, ...] = (
    "release_speed",
    "release_spin_rate",
    "plate_x",
    "plate_z",
    "normalized_plate_z",
    "in_zone_flag",
)
PSI_MODERATE_THRESHOLD = 0.10
PSI_HIGH_THRESHOLD = 0.25

_TRANSFORMER_PREFIXES: tuple[str, ...] = (
    "numeric__",
    "categorical__",
    "remainder__",
    "eb_rolling__",
    "preprocess__",
)

_STUFF_FEATURES: frozenset[str] = frozenset(
    {
        "pitch_type",
        "pitch_family",
        "release_speed",
        "effective_speed",
        "release_spin_rate",
        "spin_axis",
        "release_pos_x",
        "release_pos_y",
        "release_pos_z",
        "release_extension",
        "arm_angle",
        "horizontal_movement",
        "vertical_movement",
        "pfx_x_arm_side",
        "velo_diff_vs_ff",
        "ivb_diff_vs_ff",
        "hb_diff_vs_ff",
    }
)
_LOCATION_FEATURES: frozenset[str] = frozenset(
    {
        "plate_x",
        "plate_z",
        "plate_x_batter_rel",
        "strike_zone_top",
        "strike_zone_bottom",
        "normalized_plate_z",
        "dist_from_zone_edge",
        "in_zone_flag",
    }
)
_SEQUENCING_FEATURES: frozenset[str] = frozenset(
    {
        "previous_pitch_number",
        "previous_pitch_type",
        "previous_pitch_family",
        "previous_release_speed",
        "previous_plate_x",
        "previous_plate_z",
        "release_speed_change",
        "plate_x_change",
        "plate_z_change",
        "tunnel_release_delta",
    }
)
_CONTEXT_FEATURES: frozenset[str] = frozenset(
    {
        "balls",
        "strikes",
        "count_state",
        "inning",
        "inning_half",
        "outs_when_up",
        "runner_on_first_flag",
        "runner_on_second_flag",
        "runner_on_third_flag",
        "batter_score_diff",
        "times_through_order",
        "pitcher_pitch_number_in_game",
        "pitcher_throws",
        "batter_stand",
        "same_hand_flag",
        "pitcher_days_rest",
        "batter_days_rest",
        "pitcher_age",
        "batter_age",
        "tracking_regime",
        "local_start_hour_sin",
        "local_start_hour_cos",
        "weekend_flag",
        "venue_latitude",
        "venue_longitude",
        "elevation_ft",
        "temperature_f",
        "wind_speed_mph",
        "wind_out_flag",
        "wind_in_flag",
        "crosswind_flag",
        "indoor_flag",
        "local_day_of_week",
        "local_month",
        "day_night",
        "venue_id",
        "time_zone_id",
        "roof_type",
        "turf_type",
        "weather_condition",
        "wind_direction",
    }
)
_PRIOR_FORM_FEATURES: frozenset[str] = frozenset(
    {
        "pitcher_swings_prior_200",
        "pitcher_whiff_rate_prior_200_swings",
        "pitcher_swings_prior_30d",
        "pitcher_whiff_rate_prior_30d",
        "pitcher_swings_prior_14d",
        "pitcher_whiff_rate_prior_14d",
        "batter_swings_prior_50",
        "batter_whiff_rate_prior_50_swings",
        "batter_swings_prior_30d",
        "batter_whiff_rate_prior_30d",
        "batter_swings_prior_14d",
        "batter_whiff_rate_prior_14d",
        "pitcher_pitch_type_swings_prior_100",
        "pitcher_pitch_type_whiff_rate_prior_100_swings",
        "pitcher_pitch_type_swings_prior_30d",
        "pitcher_pitch_type_whiff_rate_prior_30d",
        "batter_pitch_type_swings_prior_30",
        "batter_pitch_type_whiff_rate_prior_30_swings",
        "batter_pitch_type_swings_prior_30d",
        "batter_pitch_type_whiff_rate_prior_30d",
        "matchup_swings_prior_30",
        "matchup_whiff_rate_prior_30_swings",
        "pitcher_batted_balls_prior_200",
        "pitcher_hard_hit_rate_allowed_prior_200_batted_balls",
        "pitcher_batted_balls_prior_30d",
        "pitcher_hard_hit_rate_allowed_prior_30d",
        "pitcher_batted_balls_prior_14d",
        "pitcher_hard_hit_rate_allowed_prior_14d",
        "batter_batted_balls_prior_50",
        "batter_hard_hit_rate_prior_50_batted_balls",
        "batter_batted_balls_prior_30d",
        "batter_hard_hit_rate_prior_30d",
        "batter_batted_balls_prior_14d",
        "batter_hard_hit_rate_prior_14d",
        "pitcher_pitch_type_batted_balls_prior_100",
        "pitcher_pitch_type_hard_hit_rate_allowed_prior_100_batted_balls",
        "pitcher_pitch_type_batted_balls_prior_30d",
        "pitcher_pitch_type_hard_hit_rate_allowed_prior_30d",
        "batter_pitch_type_batted_balls_prior_30",
        "batter_pitch_type_hard_hit_rate_prior_30_batted_balls",
        "batter_pitch_type_batted_balls_prior_30d",
        "batter_pitch_type_hard_hit_rate_prior_30d",
        "matchup_batted_balls_prior_20",
        "matchup_hard_hit_rate_prior_20_batted_balls",
    }
)

FEATURE_GROUP_MAP: dict[str, str] = {
    **{name: "stuff" for name in _STUFF_FEATURES},
    **{name: "location" for name in _LOCATION_FEATURES},
    **{name: "sequencing" for name in _SEQUENCING_FEATURES},
    **{name: "context" for name in _CONTEXT_FEATURES},
    **{name: "prior_form" for name in _PRIOR_FORM_FEATURES},
}
_SORTED_KNOWN_FEATURES: tuple[str, ...] = tuple(
    sorted(FEATURE_GROUP_MAP.keys(), key=len, reverse=True)
)


@dataclass(frozen=True)
class DiagnosticsTargetSpec:
    key: str
    source_table: str
    target_column: str
    artifact_prefix: str
    cold_start_count_column: str


DIAGNOSTICS_TARGETS: tuple[DiagnosticsTargetSpec, ...] = (
    DiagnosticsTargetSpec(
        key="whiff",
        source_table="gold.training_pitch_whiff",
        target_column="target_whiff",
        artifact_prefix="whiff",
        cold_start_count_column="pitcher_swings_prior_200",
    ),
    DiagnosticsTargetSpec(
        key="hard_hit",
        source_table="gold.training_pitch_hard_hit",
        target_column="target_hard_hit",
        artifact_prefix="hard_hit",
        cold_start_count_column="pitcher_batted_balls_prior_200",
    ),
)


def sanitize_for_json(value: Any) -> Any:
    """Recursively convert numpy/pandas values and non-finite floats into strict JSON types."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        scalar = float(value)
        return scalar if np.isfinite(scalar) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [sanitize_for_json(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(item) for item in value]
    return value


def normalize_transformed_feature_name(name: str) -> str:
    """Strip scikit-learn ColumnTransformer step prefixes while preserving base / _eb names."""
    cleaned = str(name)
    for prefix in _TRANSFORMER_PREFIXES:
        if cleaned.startswith(prefix):
            return cleaned[len(prefix) :]
    if "__" in cleaned:
        _, suffix = cleaned.split("__", 1)
        return suffix
    return cleaned


def map_feature_to_group(feature_name: str) -> str:
    """Map any raw or transformed feature name (including *_eb) to one of the 5 semantic groups."""
    cleaned = normalize_transformed_feature_name(feature_name)
    if cleaned in FEATURE_GROUP_MAP:
        return FEATURE_GROUP_MAP[cleaned]
    if cleaned.endswith("_eb"):
        base = cleaned[:-3]
        if base in FEATURE_GROUP_MAP:
            return FEATURE_GROUP_MAP[base]
        return "prior_form"
    if "_prior_" in cleaned or cleaned.startswith("matchup_"):
        return "prior_form"
    for known in _SORTED_KNOWN_FEATURES:
        if cleaned.startswith(f"{known}_"):
            return FEATURE_GROUP_MAP[known]
    return "context"


def _normalize_positive_shap_values(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across 2D arrays, 3D (n, f, 2) arrays, and 2-element lists."""
    values = raw_shap.values if hasattr(raw_shap, "values") else raw_shap
    if isinstance(values, (list, tuple)):
        if len(values) == 2:
            arr = np.asarray(values[1], dtype=float)
        elif len(values) == 1:
            arr = np.asarray(values[0], dtype=float)
        else:
            raise ValueError(f"Unsupported SHAP list length: {len(values)}")
    else:
        arr = np.asarray(values, dtype=float)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] == 2:
            return arr[:, :, 1]
        if arr.shape[2] == 1:
            return arr[:, :, 0]
        if arr.shape[0] == 2:
            return arr[1]
    raise ValueError(f"Unsupported SHAP values shape: {arr.shape}")


def stratified_sample(
    frame: pd.DataFrame,
    target_col: str,
    sample_size: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically draw up to sample_size rows preserving binary class proportions."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if len(frame) <= sample_size:
        return frame.reset_index(drop=True).copy()

    rng = np.random.default_rng(seed)
    work = frame.reset_index(drop=True)
    y = work[target_col].to_numpy()
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        chosen = np.sort(rng.choice(len(work), size=sample_size, replace=False))
        return work.iloc[chosen].reset_index(drop=True).copy()

    raw_alloc = counts / counts.sum() * sample_size
    alloc = np.floor(raw_alloc).astype(int)
    alloc = np.minimum(alloc, counts)
    remainder = sample_size - int(alloc.sum())
    if remainder > 0:
        frac = raw_alloc - np.floor(raw_alloc)
        order = np.argsort(-frac)
        for idx in order:
            if remainder == 0:
                break
            if alloc[idx] < counts[idx]:
                alloc[idx] += 1
                remainder -= 1

    sampled_indices: list[np.ndarray] = []
    for cls, take in zip(classes, alloc):
        cls_indices = np.flatnonzero(y == cls)
        if take >= len(cls_indices):
            sampled_indices.append(cls_indices)
        elif take > 0:
            sampled_indices.append(rng.choice(cls_indices, size=int(take), replace=False))

    combined = np.sort(np.concatenate(sampled_indices))
    return work.iloc[combined].reset_index(drop=True).copy()


def extract_pipeline_shap_inputs(
    pipeline: Any,
    X: pd.DataFrame,
) -> tuple[Any, Any, list[str]]:
    """Extract the terminal estimator, transformed design matrix, and output feature names."""
    if isinstance(pipeline, Pipeline):
        estimator = pipeline.steps[-1][1]
        if len(pipeline.steps) > 1:
            preprocessor = pipeline[:-1]
            X_transformed = preprocessor.transform(X)
            try:
                feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
            except Exception:
                if isinstance(X_transformed, pd.DataFrame):
                    feature_names = [str(col) for col in X_transformed.columns]
                else:
                    n_cols = int(np.asarray(X_transformed).shape[1])
                    feature_names = [f"feature_{i}" for i in range(n_cols)]
        else:
            X_transformed = X
            feature_names = [str(col) for col in X.columns]
    else:
        estimator = pipeline
        X_transformed = X
        feature_names = [str(col) for col in X.columns]
    return estimator, X_transformed, feature_names


def compute_shap_summary(
    pipeline: Any,
    X_sample: pd.DataFrame,
    *,
    top_n: int = 15,
) -> dict[str, Any]:
    """Compute mean |SHAP| group shares (summing to 1.0) and top individual features."""
    estimator, X_transformed, feature_names = extract_pipeline_shap_inputs(pipeline, X_sample)
    explainer = shap.TreeExplainer(estimator)
    # Using explainer(X) (from_call=True) avoids LightGBM's legacy shap_values() UserWarning.
    explanation = explainer(X_transformed)
    shap_matrix = _normalize_positive_shap_values(explanation)
    if shap_matrix.shape[1] != len(feature_names):
        raise ValueError(
            f"SHAP feature count ({shap_matrix.shape[1]}) does not match feature names ({len(feature_names)})"
        )

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    group_mean_abs: dict[str, float] = {group: 0.0 for group in SEMANTIC_FEATURE_GROUPS}
    group_feature_counts: dict[str, int] = {group: 0 for group in SEMANTIC_FEATURE_GROUPS}
    feature_rows: list[dict[str, Any]] = []

    for raw_name, importance in zip(feature_names, mean_abs):
        clean_name = normalize_transformed_feature_name(raw_name)
        group = map_feature_to_group(raw_name)
        val = float(importance)
        group_mean_abs[group] += val
        group_feature_counts[group] += 1
        feature_rows.append(
            {
                "feature": clean_name,
                "raw_feature": raw_name,
                "group": group,
                "mean_abs_shap": val,
            }
        )

    total_abs = float(sum(group_mean_abs.values()))
    if total_abs > 0.0:
        group_shares = {
            group: float(group_mean_abs[group] / total_abs)
            for group in SEMANTIC_FEATURE_GROUPS
        }
        for row in feature_rows:
            row["share"] = float(row["mean_abs_shap"] / total_abs)
    else:
        group_shares = {group: 0.0 for group in SEMANTIC_FEATURE_GROUPS}
        for row in feature_rows:
            row["share"] = 0.0

    feature_rows.sort(key=lambda item: (-item["mean_abs_shap"], item["feature"]))
    groups_detail = {
        group: {
            "mean_abs_shap": float(group_mean_abs[group]),
            "share": float(group_shares[group]),
            "feature_count": int(group_feature_counts[group]),
        }
        for group in SEMANTIC_FEATURE_GROUPS
    }
    return {
        "estimator_type": type(estimator).__name__,
        "sample_size": int(len(X_sample)),
        "total_mean_abs_shap": total_abs,
        "group_shares": group_shares,
        "groups": groups_detail,
        "top_15_features": feature_rows[:top_n],
    }


def _predict_with_optional_calibration(
    pipeline: Any,
    X: pd.DataFrame,
    *,
    calibrator: Any = None,
    calibration_method: str | None = None,
) -> np.ndarray:
    raw = np.asarray(pipeline.predict_proba(X)[:, 1], dtype=float)
    if calibrator is not None and calibration_method is not None:
        return apply_calibrator(calibration_method, calibrator, raw)
    return np.clip(raw, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)


def compute_grouped_permutation_importance(
    pipeline: Any,
    X_sample: pd.DataFrame,
    y_sample: pd.Series | np.ndarray,
    *,
    feature_columns: list[str] | None = None,
    calibrator: Any = None,
    calibration_method: str | None = None,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Measure delta log-loss when permuting all raw columns of each semantic feature group."""
    cols = list(feature_columns) if feature_columns is not None else list(X_sample.columns)
    X_base = X_sample[cols].reset_index(drop=True).copy()
    y = np.asarray(y_sample, dtype=int)

    base_pred = _predict_with_optional_calibration(
        pipeline, X_base, calibrator=calibrator, calibration_method=calibration_method
    )
    baseline_loss = binary_log_loss(y, base_pred)

    grouped_columns: dict[str, list[str]] = {group: [] for group in SEMANTIC_FEATURE_GROUPS}
    for col in cols:
        grouped_columns[map_feature_to_group(col)].append(col)

    rng = np.random.default_rng(seed)
    results: dict[str, dict[str, Any]] = {}
    for group in SEMANTIC_FEATURE_GROUPS:
        group_cols = grouped_columns[group]
        if not group_cols or len(X_base) < 2:
            results[group] = {
                "feature_count": int(len(group_cols)),
                "baseline_log_loss": float(baseline_loss),
                "permuted_log_loss": float(baseline_loss),
                "log_loss_delta": 0.0,
            }
            continue
        perm_idx = rng.permutation(len(X_base))
        X_perm = X_base.copy()
        for col in group_cols:
            X_perm[col] = X_base[col].iloc[perm_idx].reset_index(drop=True)
        perm_pred = _predict_with_optional_calibration(
            pipeline, X_perm, calibrator=calibrator, calibration_method=calibration_method
        )
        perm_loss = binary_log_loss(y, perm_pred)
        results[group] = {
            "feature_count": int(len(group_cols)),
            "baseline_log_loss": float(baseline_loss),
            "permuted_log_loss": float(perm_loss),
            "log_loss_delta": float(perm_loss - baseline_loss),
        }
    return results


def compute_calibration_slope_intercept(
    observed: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> tuple[float | None, float | None]:
    """Fit logistic regression on predicted log-odds to estimate calibration slope and intercept."""
    y = np.asarray(observed, dtype=int)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None, None
    logits = probability_logit(predicted)
    if not np.all(np.isfinite(logits)) or float(np.std(logits)) < 1e-12:
        return None, None
    model = LogisticRegression(solver="lbfgs", C=1e4, max_iter=500)
    model.fit(logits, y)
    slope = float(model.coef_[0, 0])
    intercept = float(model.intercept_[0])
    if not (np.isfinite(slope) and np.isfinite(intercept)):
        return None, None
    return slope, intercept


def assign_cold_start_tier(prior_counts: pd.Series | np.ndarray) -> pd.Series:
    """Bucket prior exposure counts into canonical cold-start tiers: 0, 1-50, 51-199, 200."""
    numeric = pd.to_numeric(pd.Series(prior_counts), errors="coerce").fillna(0.0)
    tiers = np.where(
        numeric <= 0.0,
        "0",
        np.where(numeric <= 50.0, "1-50", np.where(numeric <= 199.0, "51-199", "200")),
    )
    return pd.Series(tiers, index=numeric.index, dtype="object")


def _evaluate_slice(observed: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    y = np.asarray(observed, dtype=int)
    p = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    rows = int(len(y))
    if rows == 0:
        return {
            "rows": 0,
            "observed_rate": None,
            "predicted_rate": None,
            "log_loss": None,
            "roc_auc": None,
            "ece": None,
            "calibration_slope": None,
            "calibration_intercept": None,
        }
    roc_auc = float(roc_auc_score(y, p)) if len(np.unique(y)) >= 2 else None
    slope, intercept = compute_calibration_slope_intercept(y, p)
    return {
        "rows": rows,
        "observed_rate": float(y.mean()),
        "predicted_rate": float(p.mean()),
        "log_loss": binary_log_loss(y, p),
        "roc_auc": roc_auc,
        "ece": expected_calibration_error(y, p),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
    }


def compute_slice_metrics(
    frame: pd.DataFrame,
    predicted: pd.Series | np.ndarray,
    *,
    target_col: str,
    cold_start_count_col: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute subgroup error and calibration slices across cold-start, pitch family, count, and regime."""
    work = frame.reset_index(drop=True)
    y = work[target_col].to_numpy(dtype=int)
    p = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)

    if cold_start_count_col in work.columns:
        cold_tiers = assign_cold_start_tier(work[cold_start_count_col]).to_numpy(dtype="object")
    else:
        cold_tiers = np.full(len(work), "0", dtype="object")

    dimensions: dict[str, tuple[np.ndarray, list[str] | None]] = {
        "cold_start_tier": (cold_tiers, list(COLD_START_TIER_ORDER)),
    }
    for col in ("pitch_family", "count_state", "tracking_regime"):
        if col in work.columns:
            labels = (
                work[col]
                .astype("object")
                .where(work[col].notna(), "__MISSING__")
                .astype(str)
                .to_numpy(dtype="object")
            )
            dimensions[col] = (labels, None)

    output: dict[str, dict[str, dict[str, Any]]] = {}
    for dim_name, (labels, preferred_order) in dimensions.items():
        unique_labels = set(labels.tolist())
        if preferred_order is not None:
            ordered = [val for val in preferred_order if val in unique_labels]
            ordered.extend(sorted(unique_labels - set(ordered)))
        else:
            ordered = sorted(unique_labels)
        dim_results: dict[str, dict[str, Any]] = {}
        for label in ordered:
            mask = labels == label
            dim_results[str(label)] = _evaluate_slice(y[mask], p[mask])
        output[dim_name] = dim_results
    return output


def _clean_finite_array(values: pd.Series | np.ndarray) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return arr[np.isfinite(arr)]


def compute_psi(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    *,
    bins: int = 10,
    eps: float = 1e-6,
) -> float | None:
    """Compute Population Stability Index using reference quantile bins (or exact values for discrete features)."""
    exp_clean = _clean_finite_array(expected)
    act_clean = _clean_finite_array(actual)
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return None

    unique_exp = np.unique(exp_clean)
    if len(unique_exp) <= bins:
        categories = np.unique(np.concatenate([unique_exp, np.unique(act_clean)]))
        p_e = np.array([float(np.mean(exp_clean == cat)) for cat in categories], dtype=float)
        p_a = np.array([float(np.mean(act_clean == cat)) for cat in categories], dtype=float)
    else:
        quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
        interior_edges = np.unique(np.quantile(exp_clean, quantiles))
        edges = np.concatenate(([-np.inf], interior_edges, [np.inf]))
        counts_e, _ = np.histogram(exp_clean, bins=edges)
        counts_a, _ = np.histogram(act_clean, bins=edges)
        p_e = counts_e.astype(float) / float(counts_e.sum())
        p_a = counts_a.astype(float) / float(counts_a.sum())

    p_e_smooth = np.where(p_e <= 0.0, eps, p_e)
    p_e_smooth = p_e_smooth / p_e_smooth.sum()
    p_a_smooth = np.where(p_a <= 0.0, eps, p_a)
    p_a_smooth = p_a_smooth / p_a_smooth.sum()

    psi = float(np.sum((p_a_smooth - p_e_smooth) * np.log(p_a_smooth / p_e_smooth)))
    return max(0.0, psi) if np.isfinite(psi) else None


def _psi_severity(psi: float | None) -> str:
    if psi is None:
        return "unavailable"
    if psi >= PSI_HIGH_THRESHOLD:
        return "high"
    if psi >= PSI_MODERATE_THRESHOLD:
        return "moderate"
    return "low"


def compute_ks_statistic(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
) -> dict[str, float | None]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    exp_clean = _clean_finite_array(expected)
    act_clean = _clean_finite_array(actual)
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return {"ks_statistic": None, "ks_p_value": None}
    result = ks_2samp(exp_clean, act_clean)
    return {
        "ks_statistic": float(result.statistic),
        "ks_p_value": float(result.pvalue),
    }


def compute_feature_drift(
    frame: pd.DataFrame,
    boundaries: dict[str, str],
    *,
    features: tuple[str, ...] = DRIFT_FEATURES,
    recent_days: int = 30,
    bins: int = 10,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute PSI and 2-sample KS across train -> validation -> test -> recent (30d) windows."""
    work = frame.copy()
    dates = pd.to_datetime(work["game_date"]).dt.normalize()
    train_end = pd.Timestamp(boundaries["train_end"])
    validation_start = pd.Timestamp(boundaries["validation_start"])
    test_start = pd.Timestamp(boundaries["test_start"])
    test_end = pd.Timestamp(boundaries["test_end"])

    max_date = dates.max() if len(dates) > 0 else pd.NaT
    recent_start = (
        max_date - pd.Timedelta(days=max(0, int(recent_days) - 1))
        if pd.notna(max_date)
        else pd.NaT
    )

    window_masks = {
        "train": dates <= train_end,
        "validation": (dates >= validation_start) & (dates < test_start),
        "test": (dates >= test_start) & (dates <= test_end),
        "recent": (dates >= recent_start) & (dates <= max_date)
        if pd.notna(max_date)
        else pd.Series(False, index=work.index),
    }

    windows_meta: dict[str, dict[str, Any]] = {}
    window_frames: dict[str, pd.DataFrame] = {}
    for name, mask in window_masks.items():
        subset = work.loc[mask]
        window_frames[name] = subset
        sub_dates = dates.loc[mask]
        windows_meta[name] = {
            "rows": int(len(subset)),
            "start_date": sub_dates.min().date().isoformat() if len(sub_dates) > 0 else None,
            "end_date": sub_dates.max().date().isoformat() if len(sub_dates) > 0 else None,
        }

    transition_pairs = (
        ("train_to_validation", "train", "validation"),
        ("validation_to_test", "validation", "test"),
        ("test_to_recent", "test", "recent"),
        ("train_to_test", "train", "test"),
        ("train_to_recent", "train", "recent"),
    )

    transitions: dict[str, dict[str, Any]] = {}
    max_psi: float | None = None
    max_psi_feature: str | None = None
    max_psi_transition: str | None = None
    high_psi_features: set[str] = set()

    for trans_key, ref_name, tgt_name in transition_pairs:
        ref_df = window_frames[ref_name]
        tgt_df = window_frames[tgt_name]
        feature_stats: dict[str, dict[str, Any]] = {}
        for feat in features:
            if feat not in work.columns:
                continue
            ref_vals = _clean_finite_array(ref_df[feat])
            tgt_vals = _clean_finite_array(tgt_df[feat])
            psi_val = compute_psi(ref_vals, tgt_vals, bins=bins, eps=eps)
            ks_res = compute_ks_statistic(ref_vals, tgt_vals)
            ref_mean = float(np.mean(ref_vals)) if len(ref_vals) > 0 else None
            tgt_mean = float(np.mean(tgt_vals)) if len(tgt_vals) > 0 else None
            ref_std = float(np.std(ref_vals)) if len(ref_vals) > 0 else None
            tgt_std = float(np.std(tgt_vals)) if len(tgt_vals) > 0 else None
            mean_shift = (
                float(tgt_mean - ref_mean)
                if ref_mean is not None and tgt_mean is not None
                else None
            )
            feature_stats[feat] = {
                "psi": psi_val,
                "psi_severity": _psi_severity(psi_val),
                "ks_statistic": ks_res["ks_statistic"],
                "ks_p_value": ks_res["ks_p_value"],
                "reference_rows": int(len(ref_vals)),
                "target_rows": int(len(tgt_vals)),
                "reference_mean": ref_mean,
                "target_mean": tgt_mean,
                "mean_shift": mean_shift,
                "reference_std": ref_std,
                "target_std": tgt_std,
            }
            if psi_val is not None:
                if max_psi is None or psi_val > max_psi:
                    max_psi = psi_val
                    max_psi_feature = feat
                    max_psi_transition = trans_key
                if psi_val >= PSI_HIGH_THRESHOLD:
                    high_psi_features.add(feat)
        transitions[trans_key] = {
            "reference_window": ref_name,
            "target_window": tgt_name,
            "features": feature_stats,
        }

    return {
        "source_table": "silver.fact_pitch",
        "monitored_features": list(features),
        "recent_window_days": int(recent_days),
        "psi_thresholds": {
            "moderate": PSI_MODERATE_THRESHOLD,
            "high": PSI_HIGH_THRESHOLD,
        },
        "windows": windows_meta,
        "transitions": transitions,
        "summary": {
            "max_psi": max_psi,
            "max_psi_feature": max_psi_feature,
            "max_psi_transition": max_psi_transition,
            "high_psi_features": sorted(high_psi_features),
        },
    }


def compute_monthly_calibration_drift(
    frame: pd.DataFrame,
    predicted: pd.Series | np.ndarray,
    *,
    target_col: str,
    split_name: str | None = None,
) -> list[dict[str, Any]]:
    """Compute monthly calibration slope, intercept, and ECE on scored predictions."""
    if frame.empty:
        return []
    months = pd.to_datetime(frame["game_date"]).dt.to_period("M").astype(str).to_numpy()
    y = frame[target_col].to_numpy(dtype=int)
    p = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)

    rows: list[dict[str, Any]] = []
    for month in sorted(set(months.tolist())):
        mask = months == month
        y_m = y[mask]
        p_m = p[mask]
        slope, intercept = compute_calibration_slope_intercept(y_m, p_m)
        obs_rate = float(y_m.mean())
        pred_rate = float(p_m.mean())
        entry: dict[str, Any] = {
            "month": str(month),
            "rows": int(len(y_m)),
            "observed_rate": obs_rate,
            "predicted_rate": pred_rate,
            "rate_gap": float(obs_rate - pred_rate),
            "log_loss": binary_log_loss(y_m, p_m),
            "ece": expected_calibration_error(y_m, p_m),
            "calibration_slope": slope,
            "calibration_intercept": intercept,
        }
        if split_name is not None:
            entry = {"split": split_name, **entry}
        rows.append(entry)
    return rows


def _load_target_artifacts(
    model_dir: Path,
    spec: DiagnosticsTargetSpec,
) -> tuple[dict[str, Any], dict[str, Any], Any, str | None]:
    manifest_path = model_dir / f"{spec.artifact_prefix}_model_metrics.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_model = manifest.get("champion_base_model", manifest["champion"])
    artifact = joblib.load(model_dir / f"{spec.artifact_prefix}_{base_model}.joblib")

    calibrator = None
    calibration_method = None
    calibration_info = manifest.get("probability_calibration", {})
    calibrator_path = model_dir / f"{spec.artifact_prefix}_probability_calibrator.joblib"
    if calibration_info.get("accepted") and calibrator_path.is_file():
        cal_artifact = joblib.load(calibrator_path)
        calibrator = cal_artifact["calibrator"]
        calibration_method = (
            cal_artifact.get("method")
            or calibration_info.get("selected_method")
            or calibration_info.get("method")
            or "platt"
        )
    return manifest, artifact, calibrator, calibration_method


def _load_target_evaluation_frame(
    connection: duckdb.DuckDBPyConnection,
    spec: DiagnosticsTargetSpec,
    feature_columns: list[str],
    validation_start: str,
    test_end: str,
) -> pd.DataFrame:
    available_columns = {
        row[0] for row in connection.execute(f"DESCRIBE {spec.source_table}").fetchall()
    }
    slice_columns = [
        col
        for col in (
            "game_date",
            "game_pk",
            "pitch_id",
            "pitch_family",
            "count_state",
            "tracking_regime",
            spec.cold_start_count_column,
            spec.target_column,
        )
        if col in available_columns
    ]
    selected = list(dict.fromkeys(slice_columns + list(feature_columns)))
    missing = sorted(set(selected) - available_columns)
    if missing:
        raise ValueError(f"{spec.source_table} is missing required columns: {missing}")
    query = (
        f"SELECT {', '.join(selected)} FROM {spec.source_table} "
        "WHERE game_date BETWEEN ? AND ? "
        "ORDER BY game_date, game_pk, pitch_id"
    )
    return connection.execute(query, [validation_start, test_end]).fetchdf()


def run_diagnostics(
    config: dict[str, Any],
    *,
    sample_size: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run SHAP interpretability, subgroup slice error analysis, and post-scoring ML drift checks."""
    database_path = project_path(config["paths"]["database"])
    model_dir = project_path(config["paths"]["outputs_dir"]) / "models"
    boundaries = config["model_evaluation"]

    validation_start = pd.Timestamp(boundaries["validation_start"])
    test_start = pd.Timestamp(boundaries["test_start"])
    test_end = pd.Timestamp(boundaries["test_end"])

    shap_feature_groups: dict[str, Any] = {}
    slice_metrics: dict[str, Any] = {}
    monthly_calibration_drift: dict[str, Any] = {}

    connection = duckdb.connect(str(database_path), read_only=True)
    try:
        for spec in DIAGNOSTICS_TARGETS:
            manifest, artifact, calibrator, calibration_method = _load_target_artifacts(
                model_dir, spec
            )
            pipeline = artifact["pipeline"]
            feature_columns = list(artifact["features"])
            champion_name = str(manifest["champion"])
            champion_base_model = str(manifest.get("champion_base_model", champion_name))

            eval_frame = _load_target_evaluation_frame(
                connection,
                spec,
                feature_columns,
                boundaries["validation_start"],
                boundaries["test_end"],
            )
            dates = pd.to_datetime(eval_frame["game_date"]).dt.normalize()
            val_frame = eval_frame.loc[(dates >= validation_start) & (dates < test_start)].reset_index(
                drop=True
            )
            test_frame = eval_frame.loc[(dates >= test_start) & (dates <= test_end)].reset_index(
                drop=True
            )
            if test_frame.empty:
                raise ValueError(f"Empty test partition for {spec.key} diagnostics")

            test_preds = _predict_with_optional_calibration(
                pipeline,
                test_frame[feature_columns],
                calibrator=calibrator,
                calibration_method=calibration_method,
            )

            test_sample = stratified_sample(
                test_frame, spec.target_column, sample_size=sample_size, seed=seed
            )
            shap_summary = compute_shap_summary(
                pipeline, test_sample[feature_columns], top_n=15
            )
            perm_summary = compute_grouped_permutation_importance(
                pipeline,
                test_sample[feature_columns],
                test_sample[spec.target_column],
                feature_columns=feature_columns,
                calibrator=calibrator,
                calibration_method=calibration_method,
                seed=seed,
            )
            for group in SEMANTIC_FEATURE_GROUPS:
                shap_summary["groups"][group]["permutation_log_loss_delta"] = perm_summary[
                    group
                ]["log_loss_delta"]
            baseline_sample_loss = next(
                (entry["baseline_log_loss"] for entry in perm_summary.values()), None
            )
            shap_feature_groups[spec.key] = {
                "model": champion_name,
                "base_model": champion_base_model,
                "split": "test",
                "seed": int(seed),
                "baseline_log_loss": baseline_sample_loss,
                **shap_summary,
                "grouped_permutation_log_loss_delta": {
                    group: perm_summary[group]["log_loss_delta"]
                    for group in SEMANTIC_FEATURE_GROUPS
                },
            }

            slice_metrics[spec.key] = {
                "model": champion_name,
                "split": "test",
                "cold_start_feature": spec.cold_start_count_column,
                **compute_slice_metrics(
                    test_frame,
                    test_preds,
                    target_col=spec.target_column,
                    cold_start_count_col=spec.cold_start_count_column,
                ),
            }

            monthly_entries: list[dict[str, Any]] = []
            if not val_frame.empty:
                val_preds = _predict_with_optional_calibration(
                    pipeline,
                    val_frame[feature_columns],
                    calibrator=calibrator,
                    calibration_method=calibration_method,
                )
                monthly_entries.extend(
                    compute_monthly_calibration_drift(
                        val_frame,
                        val_preds,
                        target_col=spec.target_column,
                        split_name="validation",
                    )
                )
            monthly_entries.extend(
                compute_monthly_calibration_drift(
                    test_frame,
                    test_preds,
                    target_col=spec.target_column,
                    split_name="test",
                )
            )
            monthly_calibration_drift[spec.key] = monthly_entries

        drift_cols = ["game_date", *DRIFT_FEATURES]
        drift_query = f"SELECT {', '.join(drift_cols)} FROM silver.fact_pitch WHERE game_date IS NOT NULL"
        fact_pitch = connection.execute(drift_query).fetchdf()
        feature_drift = compute_feature_drift(fact_pitch, boundaries)
    finally:
        connection.close()

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(database_path),
        "sample_size": int(sample_size),
        "seed": int(seed),
        "evaluation_boundaries": boundaries,
        "semantic_feature_groups": list(SEMANTIC_FEATURE_GROUPS),
        "shap_feature_groups": shap_feature_groups,
        "slice_metrics": slice_metrics,
        "feature_drift": feature_drift,
        "monthly_calibration_drift": monthly_calibration_drift,
    }
    return sanitize_for_json(payload)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description="Compute SHAP interpretability, subgroup error slices, and post-scoring ML drift."
    )
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10000,
        help="Stratified test sample size for SHAP and grouped permutation importance.",
    )
    args = parser.parse_args(argv)
    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")

    config = load_config(args.config)
    payload = run_diagnostics(config, sample_size=args.sample_size, seed=42)

    model_dir = project_path(config["paths"]["outputs_dir"]) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    output_path = model_dir / "model_diagnostics.json"
    output_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Wrote model diagnostics: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
