from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.common import load_config, project_path
from src.model_stats import (
    EmpiricalBayesRollingTransformer,
    Float64NumericTransformer,
    apply_calibrator,
    apply_platt_calibrator,
    binary_log_loss,
    cluster_bootstrap_metric_diff,
    expected_calibration_error,
    fit_beta_calibrator,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    probability_logit,
    select_champion_with_parsimony,
    select_validation_calibrator,
)


TARGET_COLUMN = "target_whiff"
IDENTIFIER_COLUMNS = [
    "pitch_id",
    "game_pk",
    "game_date",
    "season",
    "pitcher_id",
    "batter_id",
]
BASE_NUMERIC_FEATURES = [
    "balls",
    "strikes",
    "inning",
    "outs_when_up",
    "runner_on_first_flag",
    "runner_on_second_flag",
    "runner_on_third_flag",
    "batter_score_diff",
    "times_through_order",
    "pitcher_days_rest",
    "batter_days_rest",
    "pitcher_age",
    "batter_age",
    "pitcher_pitch_number_in_game",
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
    "plate_x",
    "plate_z",
    "strike_zone_top",
    "strike_zone_bottom",
    "normalized_plate_z",
    "in_zone_flag",
    "previous_pitch_number",
    "previous_release_speed",
    "previous_plate_x",
    "previous_plate_z",
    "release_speed_change",
    "plate_x_change",
    "plate_z_change",
]
BASE_CATEGORICAL_FEATURES = [
    "pitch_type",
    "pitch_family",
    "pitcher_throws",
    "batter_stand",
    "count_state",
    "inning_half",
    "tracking_regime",
    "previous_pitch_type",
    "previous_pitch_family",
]
TIME_WEATHER_NUMERIC_FEATURES = [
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
]
TIME_WEATHER_CATEGORICAL_FEATURES = [
    "local_day_of_week",
    "local_month",
    "day_night",
    "venue_id",
    "time_zone_id",
    "roof_type",
    "turf_type",
    "weather_condition",
    "wind_direction",
]
WHIFF_ROLLING_NUMERIC_FEATURES = [
    "pitcher_swings_prior_200",
    "pitcher_whiff_rate_prior_200_swings",
    "pitcher_swings_prior_30d",
    "pitcher_whiff_rate_prior_30d",
    "batter_swings_prior_50",
    "batter_whiff_rate_prior_50_swings",
    "batter_swings_prior_30d",
    "batter_whiff_rate_prior_30d",
]
WHIFF_RECENT_FORM_NUMERIC_FEATURES = [
    "pitcher_swings_prior_14d",
    "pitcher_whiff_rate_prior_14d",
    "batter_swings_prior_14d",
    "batter_whiff_rate_prior_14d",
]
WHIFF_PITCH_TYPE_ROLLING_NUMERIC_FEATURES = [
    "pitcher_pitch_type_swings_prior_100",
    "pitcher_pitch_type_whiff_rate_prior_100_swings",
    "pitcher_pitch_type_swings_prior_30d",
    "pitcher_pitch_type_whiff_rate_prior_30d",
    "batter_pitch_type_swings_prior_30",
    "batter_pitch_type_whiff_rate_prior_30_swings",
    "batter_pitch_type_swings_prior_30d",
    "batter_pitch_type_whiff_rate_prior_30d",
]
WHIFF_MATCHUP_NUMERIC_FEATURES = [
    "matchup_swings_prior_30",
    "matchup_whiff_rate_prior_30_swings",
]
PHYSICS_NUMERIC_FEATURES = [
    "same_hand_flag",
    "plate_x_batter_rel",
    "pfx_x_arm_side",
    "dist_from_zone_edge",
    "tunnel_release_delta",
    "velo_diff_vs_ff",
    "ivb_diff_vs_ff",
    "hb_diff_vs_ff",
]
WHIFF_PHYSICS_EB_PAIRS: list[tuple[str, str, float]] = [
    ("pitcher_whiff_rate_prior_200_swings", "pitcher_swings_prior_200", 50.0),
    ("pitcher_whiff_rate_prior_30d", "pitcher_swings_prior_30d", 30.0),
    ("batter_whiff_rate_prior_50_swings", "batter_swings_prior_50", 25.0),
    ("batter_whiff_rate_prior_30d", "batter_swings_prior_30d", 25.0),
    ("pitcher_pitch_type_whiff_rate_prior_100_swings", "pitcher_pitch_type_swings_prior_100", 35.0),
    ("pitcher_pitch_type_whiff_rate_prior_30d", "pitcher_pitch_type_swings_prior_30d", 25.0),
    ("batter_pitch_type_whiff_rate_prior_30_swings", "batter_pitch_type_swings_prior_30", 20.0),
    ("batter_pitch_type_whiff_rate_prior_30d", "batter_pitch_type_swings_prior_30d", 20.0),
    ("matchup_whiff_rate_prior_30_swings", "matchup_swings_prior_30", 20.0),
]
NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + TIME_WEATHER_NUMERIC_FEATURES
CATEGORICAL_FEATURES = BASE_CATEGORICAL_FEATURES + TIME_WEATHER_CATEGORICAL_FEATURES
ALL_NUMERIC_FEATURES = (
    NUMERIC_FEATURES
    + PHYSICS_NUMERIC_FEATURES
    + WHIFF_ROLLING_NUMERIC_FEATURES
    + WHIFF_RECENT_FORM_NUMERIC_FEATURES
    + WHIFF_PITCH_TYPE_ROLLING_NUMERIC_FEATURES
    + WHIFF_MATCHUP_NUMERIC_FEATURES
)
BASELINE_GROUP_COLUMNS = ["pitch_type", "balls", "strikes", "batter_stand"]
FORBIDDEN_LEAKAGE_COLUMNS = {
    "pitch_description",
    "plate_appearance_event",
    "launch_speed",
    "launch_angle",
    "bat_speed",
    "swing_length",
    "miss_distance",
    "estimated_woba",
    "delta_run_exp",
    "post_home_score",
    "post_away_score",
    "pitcher_days_until_next_game",
}


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    validation_start: pd.Timestamp
    test_start: pd.Timestamp


def assert_feature_contract(columns: list[str]) -> None:
    overlap = FORBIDDEN_LEAKAGE_COLUMNS.intersection(columns)
    if overlap:
        raise ValueError(f"Outcome or future columns cannot be model features: {sorted(overlap)}")
    duplicated = pd.Index(columns)[pd.Index(columns).duplicated()].tolist()
    if duplicated:
        raise ValueError(f"Duplicate model features: {duplicated}")


def make_time_split(frame: pd.DataFrame, boundaries: dict | None = None) -> TimeSplit:
    # Explicit calendar boundaries keep benchmark membership stable as data grows.
    if boundaries is None:
        boundaries = load_config("config/pipeline_config.json")["model_evaluation"]
    train_end, validation_start, test_start, test_end = (
        pd.Timestamp(boundaries[key]) for key in
        ("train_end", "validation_start", "test_start", "test_end")
    )
    if any(pd.isna(value) for value in (train_end, validation_start, test_start, test_end)) or not (
        train_end < validation_start < test_start <= test_end
    ):
        raise ValueError("Model evaluation requires train_end < validation_start < test_start <= test_end")
    data = frame.copy()
    data["game_date"] = pd.to_datetime(data["game_date"])
    train = data[data["game_date"] <= train_end].copy()
    validation = data[data["game_date"].between(validation_start, test_start, inclusive="left")].copy()
    test = data[data["game_date"].between(test_start, test_end)].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological split produced an empty partition.")
    if train["game_date"].max() >= validation["game_date"].min():
        raise ValueError("Training data must end before validation data begins.")
    if validation["game_date"].max() >= test["game_date"].min():
        raise ValueError("Validation data must end before test data begins.")

    return TimeSplit(
        train=train,
        validation=validation,
        test=test,
        validation_start=validation["game_date"].min(),
        test_start=test_start,
    )


def limit_rows(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    if not limit or len(frame) <= limit:
        return frame
    return frame.sample(n=limit, random_state=seed).sort_values("game_date").copy()


def fit_baseline(train: pd.DataFrame, smoothing: float = 50.0) -> dict:
    prepared = train.copy()
    for column in BASELINE_GROUP_COLUMNS:
        prepared[column] = prepared[column].fillna("__MISSING__").astype(str)
    global_rate = float(prepared[TARGET_COLUMN].mean())
    grouped = (
        prepared.groupby(BASELINE_GROUP_COLUMNS, dropna=False)[TARGET_COLUMN]
        .agg(["sum", "count"])
        .reset_index()
    )
    grouped["prediction"] = (
        grouped["sum"] + smoothing * global_rate
    ) / (grouped["count"] + smoothing)
    return {
        "global_rate": global_rate,
        "smoothing": smoothing,
        "groups": grouped[BASELINE_GROUP_COLUMNS + ["prediction"]],
    }


def predict_baseline(model: dict, frame: pd.DataFrame) -> np.ndarray:
    prepared = frame[BASELINE_GROUP_COLUMNS].copy()
    for column in BASELINE_GROUP_COLUMNS:
        prepared[column] = prepared[column].fillna("__MISSING__").astype(str)
    merged = prepared.merge(model["groups"], on=BASELINE_GROUP_COLUMNS, how="left")
    return merged["prediction"].fillna(model["global_rate"]).to_numpy(dtype=float)


MODEL_COMPLEXITY_RANK: dict[str, int] = {
    "smoothed_group_baseline": 0,
    "logistic_regression": 1,
    "hist_gradient_boosting_base": 2,
    "hist_gradient_boosting_rolling_form": 3,
    "hist_gradient_boosting_time_weather": 3,
    "hist_gradient_boosting_rolling_form_recent": 4,
    "hist_gradient_boosting_rolling_form_time_weather": 4,
    "hist_gradient_boosting_rolling_form_pitch_type": 4,
    "hist_gradient_boosting_rolling_form_matchup": 5,
    "hist_gradient_boosting_rolling_form_pitch_type_matchup": 6,
    "hist_gradient_boosting_tuned_pitch_type_matchup": 7,
    "hist_gradient_boosting_rolling_form_recent_pitch_type_matchup": 7,
    "hist_gradient_boosting_physics": 8,
    "hist_gradient_boosting_physics_eb_rolling": 9,
    "lightgbm_physics_eb_rolling": 10,
}

LIGHTGBM_CV_GRID: list[dict[str, float | int]] = [
    {"num_leaves": 31, "min_child_samples": 100, "learning_rate": 0.05},
    {"num_leaves": 63, "min_child_samples": 150, "learning_rate": 0.05},
    {"num_leaves": 31, "min_child_samples": 200, "learning_rate": 0.03},
    {"num_leaves": 15, "min_child_samples": 100, "learning_rate": 0.08},
]


class LightGBMFramePreprocessor(BaseEstimator, TransformerMixin):
    """DataFrame-preserving numeric + native-categorical preprocessor for LightGBM.

    Numeric features preserve NaNs natively as float64; categorical features are
    encoded with frozen training categories via ``Categorical.from_codes`` so unseen
    or missing values map cleanly to NaN without pandas or LightGBM warnings.
    """

    def __init__(
        self,
        numeric_features: list[str],
        categorical_features: list[str],
    ) -> None:
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
    ) -> LightGBMFramePreprocessor:
        categories: dict[str, pd.Index] = {}
        for col in self.categorical_features:
            series = X[col].astype("object").where(X[col].notna(), "__MISSING__").astype(str)
            categories[col] = pd.Index(sorted(series.unique().tolist()), dtype="object")
        self.categories_ = categories
        self.feature_names_out_ = np.asarray(
            list(self.numeric_features) + list(self.categorical_features),
            dtype=object,
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["categories_", "feature_names_out_"])
        out: dict[str, Any] = {}
        for col in self.numeric_features:
            out[col] = pd.to_numeric(X[col], errors="coerce").to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
        for col in self.categorical_features:
            series = X[col].astype("object").where(X[col].notna(), "__MISSING__").astype(str)
            cats = self.categories_[col]
            codes = cats.get_indexer(series.to_numpy(dtype="object"))
            out[col] = pd.Categorical.from_codes(codes, categories=cats)
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, ["feature_names_out_"])
        return self.feature_names_out_.copy()


class _SmoothedGroupBaselineEstimator:
    """Adapter exposing fit/predict_proba for the smoothed group baseline in OOF loops."""

    def __init__(self, target_column: str, smoothing: float = 50.0) -> None:
        self.target_column = target_column
        self.smoothing = smoothing
        self._model: dict | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> _SmoothedGroupBaselineEstimator:
        prepared = X[BASELINE_GROUP_COLUMNS].copy()
        for column in BASELINE_GROUP_COLUMNS:
            prepared[column] = prepared[column].fillna("__MISSING__").astype(str)
        y_arr = np.asarray(y, dtype=float)
        prepared[self.target_column] = y_arr
        global_rate = float(y_arr.mean())
        grouped = (
            prepared.groupby(BASELINE_GROUP_COLUMNS, dropna=False)[self.target_column]
            .agg(["sum", "count"])
            .reset_index()
        )
        grouped["prediction"] = (
            grouped["sum"] + self.smoothing * global_rate
        ) / (grouped["count"] + self.smoothing)
        self._model = {
            "global_rate": global_rate,
            "smoothing": self.smoothing,
            "groups": grouped[BASELINE_GROUP_COLUMNS + ["prediction"]],
        }
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Baseline estimator must be fitted before predict_proba.")
        p1 = np.clip(predict_baseline(self._model, X), 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])


def build_logistic_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(handle_unknown="ignore", min_frequency=100),
            ),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric, numeric_features),
            ("categorical", categorical, categorical_features),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocessing),
            (
                "model",
                LogisticRegression(
                    solver="lbfgs",
                    max_iter=250,
                    random_state=42,
                ),
            ),
        ]
    )


def build_gradient_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    eb_pairs: list[tuple[str, str, float]] | None = None,
    **model_overrides,
) -> Pipeline:
    steps: list[tuple[str, Any]] = []
    effective_numeric = list(numeric_features)
    if eb_pairs:
        steps.append(
            (
                "eb_rolling",
                EmpiricalBayesRollingTransformer(pair_specs=list(eb_pairs), passthrough=True),
            )
        )
        for rate_col, _, _ in eb_pairs:
            eb_col = f"{rate_col}_eb"
            if eb_col not in effective_numeric:
                effective_numeric.append(eb_col)
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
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
            ("numeric", Float64NumericTransformer(), effective_numeric),
            ("categorical", categorical, categorical_features),
        ],
        sparse_threshold=0,
    )
    categorical_indices = list(
        range(len(effective_numeric), len(effective_numeric) + len(categorical_features))
    )
    model_parameters = {
        "learning_rate": 0.08,
        "max_iter": 160,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "l2_regularization": 1.0,
        "categorical_features": categorical_indices,
        "random_state": 42,
    }
    model_parameters.update(model_overrides)
    steps.append(("preprocess", preprocessing))
    steps.append(("model", HistGradientBoostingClassifier(**model_parameters)))
    return Pipeline(steps)


def build_lightgbm_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    eb_pairs: list[tuple[str, str, float]] | None = None,
    **model_overrides,
) -> Pipeline:
    """Build a leakage-free LightGBM pipeline with optional Empirical Bayes rolling shrinkage."""
    steps: list[tuple[str, Any]] = []
    effective_numeric = list(numeric_features)
    if eb_pairs:
        steps.append(
            (
                "eb_rolling",
                EmpiricalBayesRollingTransformer(pair_specs=list(eb_pairs), passthrough=True),
            )
        )
        for rate_col, _, _ in eb_pairs:
            eb_col = f"{rate_col}_eb"
            if eb_col not in effective_numeric:
                effective_numeric.append(eb_col)
    model_parameters: dict[str, Any] = {
        "objective": "binary",
        "learning_rate": 0.05,
        "n_estimators": 250,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    model_parameters.update(model_overrides)
    steps.append(
        (
            "preprocess",
            LightGBMFramePreprocessor(effective_numeric, list(categorical_features)),
        )
    )
    steps.append(("model", LGBMClassifier(**model_parameters)))
    return Pipeline(steps)


def _make_expanding_chronological_folds(
    ordered_frame: pd.DataFrame,
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create n_splits expanding chronological folds aligned on game_date boundaries."""
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1")
    dates = pd.to_datetime(ordered_frame["game_date"]).dt.normalize()
    unique_dates = dates.drop_duplicates().sort_values().to_numpy()
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    if len(unique_dates) >= n_splits + 1:
        date_blocks = np.array_split(unique_dates, n_splits + 1)
        for fold_idx in range(n_splits):
            train_dates = np.concatenate(date_blocks[: fold_idx + 1])
            val_dates = date_blocks[fold_idx + 1]
            tr_idx = np.flatnonzero(dates.isin(train_dates).to_numpy())
            va_idx = np.flatnonzero(dates.isin(val_dates).to_numpy())
            folds.append((tr_idx, va_idx))
        return folds
    if len(ordered_frame) < n_splits + 1:
        raise ValueError(
            f"Not enough rows ({len(ordered_frame)}) for {n_splits}-fold expanding chronological CV"
        )
    idx_blocks = np.array_split(np.arange(len(ordered_frame)), n_splits + 1)
    for fold_idx in range(n_splits):
        tr_idx = np.concatenate(idx_blocks[: fold_idx + 1])
        va_idx = idx_blocks[fold_idx + 1]
        folds.append((tr_idx, va_idx))
    return folds


def tune_lightgbm_expanding_cv(
    train_frame: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    target_col: str,
    eb_pairs: list[tuple[str, str, float]] | None = None,
    n_splits: int = 3,
    param_grid: list[dict[str, float | int]] | None = None,
    base_model_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, float | int], dict[str, Any]]:
    """Select LightGBM hyperparameters via strictly chronological expanding CV inside train_frame."""
    sort_cols = [c for c in ("game_date", "game_pk", "pitch_id") if c in train_frame.columns]
    ordered = train_frame.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    folds = _make_expanding_chronological_folds(ordered, n_splits=n_splits)
    grid = list(param_grid) if param_grid is not None else [dict(cfg) for cfg in LIGHTGBM_CV_GRID]
    feature_columns = list(dict.fromkeys(list(numeric_features) + list(categorical_features)))
    overrides = dict(base_model_overrides or {})

    candidate_results: list[dict[str, Any]] = []
    best_params: dict[str, float | int] = dict(grid[0])
    best_loss = float("inf")

    for params in grid:
        fold_losses: list[float] = []
        fold_boundaries: list[dict[str, Any]] = []
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            fold_train = ordered.iloc[tr_idx]
            fold_val = ordered.iloc[va_idx]
            y_tr = fold_train[target_col].to_numpy(dtype=int)
            y_va = fold_val[target_col].to_numpy(dtype=int)
            if len(np.unique(y_tr)) < 2:
                pred_va = np.full(len(va_idx), float(y_tr.mean()), dtype=float)
            else:
                merged = {**overrides, **params}
                pipe = build_lightgbm_pipeline(
                    numeric_features,
                    categorical_features,
                    eb_pairs=eb_pairs,
                    **merged,
                )
                pipe.fit(fold_train[feature_columns], fold_train[target_col])
                pred_va = np.asarray(
                    pipe.predict_proba(fold_val[feature_columns])[:, 1],
                    dtype=float,
                )
            loss_val = float(binary_log_loss(y_va, pred_va))
            fold_losses.append(loss_val)
            fold_boundaries.append(
                {
                    "fold": fold_idx,
                    "train_rows": int(len(fold_train)),
                    "val_rows": int(len(fold_val)),
                    "train_end": pd.Timestamp(fold_train["game_date"].max()).date().isoformat(),
                    "val_start": pd.Timestamp(fold_val["game_date"].min()).date().isoformat(),
                    "val_end": pd.Timestamp(fold_val["game_date"].max()).date().isoformat(),
                }
            )
        mean_loss = float(np.mean(fold_losses))
        candidate_results.append(
            {
                "params": dict(params),
                "mean_log_loss": mean_loss,
                "fold_log_losses": fold_losses,
                "fold_boundaries": fold_boundaries,
            }
        )
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_params = dict(params)

    summary = {
        "n_splits": int(n_splits),
        "best_params": best_params,
        "best_cv_log_loss": best_loss,
        "candidates": candidate_results,
    }
    return best_params, summary


def generate_pitcher_grouped_oof(
    train_frame: pd.DataFrame,
    build_fn: Callable[[], Any],
    feature_columns: list[str],
    target_col: str,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Generate leakage-free pitcher-grouped K-fold OOF predictions on the training season."""
    required_meta = ["pitch_id", "game_pk", "game_date", "pitcher_id"]
    missing_meta = [col for col in required_meta + [target_col] if col not in train_frame.columns]
    if missing_meta:
        raise ValueError(f"train_frame is missing required columns for OOF: {missing_meta}")

    work = train_frame.reset_index(drop=True)
    n_unique_pitchers = int(work["pitcher_id"].nunique(dropna=False))
    if n_unique_pitchers < 2:
        raise ValueError(
            f"generate_pitcher_grouped_oof requires at least 2 unique pitchers, got {n_unique_pitchers}"
        )
    effective_splits = min(int(n_splits), n_unique_pitchers)
    if effective_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")

    oof_preds = np.full(len(work), np.nan, dtype=float)
    oof_folds = np.full(len(work), -1, dtype=int)
    splitter = GroupKFold(n_splits=effective_splits)

    for fold_idx, (tr_idx, va_idx) in enumerate(
        splitter.split(work, work[target_col], groups=work["pitcher_id"])
    ):
        fold_train = work.iloc[tr_idx]
        fold_val = work.iloc[va_idx]
        y_fold_train = fold_train[target_col].to_numpy(dtype=int)
        if len(np.unique(y_fold_train)) < 2:
            fold_prob = np.full(len(fold_val), float(y_fold_train.mean()), dtype=float)
        else:
            fold_model = build_fn()
            fold_model.fit(fold_train[feature_columns], fold_train[target_col])
            fold_prob = np.asarray(
                fold_model.predict_proba(fold_val[feature_columns])[:, 1],
                dtype=float,
            )
        oof_preds[va_idx] = np.clip(fold_prob, 1e-6, 1.0 - 1e-6)
        oof_folds[va_idx] = fold_idx

    optional_meta = [
        col
        for col in ("season", "batter_id", "pitch_type", "pitch_family")
        if col in work.columns
    ]
    out = work[required_meta + optional_meta].copy()
    out["oof_fold"] = oof_folds
    out["predicted_probability"] = oof_preds
    out["actual_event"] = work[target_col].astype(int)
    return out


def build_validation_predictions_frame(
    val_frame: pd.DataFrame,
    predicted_probabilities: np.ndarray,
    target_col: str,
    model_name: str,
) -> pd.DataFrame:
    """Format validation split predictions matching the OOF parquet schema."""
    required_meta = ["pitch_id", "game_pk", "game_date", "pitcher_id"]
    optional_meta = [
        col
        for col in ("season", "batter_id", "pitch_type", "pitch_family")
        if col in val_frame.columns
    ]
    work = val_frame.reset_index(drop=True)
    out = work[required_meta + optional_meta].copy()
    out["model"] = model_name
    out["predicted_probability"] = np.clip(
        np.asarray(predicted_probabilities, dtype=float), 1e-6, 1.0 - 1e-6
    )
    out["actual_event"] = work[target_col].astype(int)
    return out


def summarize_ablation_and_comparison(
    *,
    target_column: str,
    partitions: dict[str, pd.DataFrame],
    metrics: dict[str, dict[str, dict]],
    prediction_cache: dict[str, dict[str, np.ndarray]],
    reference_model: str,
    physics_model: str = "hist_gradient_boosting_physics",
    physics_eb_model: str = "hist_gradient_boosting_physics_eb_rolling",
    lightgbm_model: str = "lightgbm_physics_eb_rolling",
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build structured physics/EB ablation and LightGBM vs HGB comparison manifests with bootstrap CIs."""
    val = partitions["validation"].reset_index(drop=True)
    test = partitions["test"].reset_index(drop=True)
    val_preds = prediction_cache["validation"]
    test_preds = prediction_cache["test"]

    physics_ablation = {
        "reference_model": reference_model,
        "physics_model": physics_model,
        "physics_eb_model": physics_eb_model,
        "validation_log_loss_delta_physics_vs_reference": float(
            metrics[physics_model]["validation"]["log_loss"]
            - metrics[reference_model]["validation"]["log_loss"]
        ),
        "test_log_loss_delta_physics_vs_reference": float(
            metrics[physics_model]["test"]["log_loss"]
            - metrics[reference_model]["test"]["log_loss"]
        ),
        "test_bootstrap_physics_vs_reference": cluster_bootstrap_metric_diff(
            test[target_column],
            test_preds[physics_model],
            test_preds[reference_model],
            test["game_pk"],
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=seed,
        ),
        "validation_log_loss_delta_eb_vs_physics": float(
            metrics[physics_eb_model]["validation"]["log_loss"]
            - metrics[physics_model]["validation"]["log_loss"]
        ),
        "test_log_loss_delta_eb_vs_physics": float(
            metrics[physics_eb_model]["test"]["log_loss"]
            - metrics[physics_model]["test"]["log_loss"]
        ),
        "test_bootstrap_eb_vs_physics": cluster_bootstrap_metric_diff(
            test[target_column],
            test_preds[physics_eb_model],
            test_preds[physics_model],
            test["game_pk"],
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=seed,
        ),
    }

    lightgbm_vs_hgb = {
        "lightgbm_model": lightgbm_model,
        "hgb_model": physics_eb_model,
        "validation_log_loss_delta": float(
            metrics[lightgbm_model]["validation"]["log_loss"]
            - metrics[physics_eb_model]["validation"]["log_loss"]
        ),
        "test_log_loss_delta": float(
            metrics[lightgbm_model]["test"]["log_loss"]
            - metrics[physics_eb_model]["test"]["log_loss"]
        ),
        "validation_bootstrap": cluster_bootstrap_metric_diff(
            val[target_column],
            val_preds[lightgbm_model],
            val_preds[physics_eb_model],
            val["game_pk"],
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=seed,
        ),
        "test_bootstrap": cluster_bootstrap_metric_diff(
            test[target_column],
            test_preds[lightgbm_model],
            test_preds[physics_eb_model],
            test["game_pk"],
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=seed,
        ),
    }
    return physics_ablation, lightgbm_vs_hgb


def _fit_named_calibrator(
    method: str,
    observed: pd.Series | np.ndarray,
    predicted: np.ndarray,
) -> object:
    if method == "platt":
        return fit_platt_calibrator(observed, predicted)
    if method == "beta":
        return fit_beta_calibrator(observed, predicted)
    if method == "isotonic":
        return fit_isotonic_calibrator(observed, predicted)
    raise ValueError(f"Unsupported calibration method: {method}")


def finalize_champion_and_calibration(
    *,
    target_column: str,
    partitions: dict[str, pd.DataFrame],
    metrics: dict[str, dict[str, dict]],
    prediction_cache: dict[str, dict[str, np.ndarray]],
    complexity_rank: dict[str, int],
    evaluate_fn,
    calibration_rows_fn,
    monthly_rows_fn,
    calibration_output: list[dict],
    monthly_output: list[dict],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Select champion with parsimony gate, run chronological calibration, and compute test bootstrap CIs."""
    validation = partitions["validation"].reset_index(drop=True)
    test = partitions["test"].reset_index(drop=True)
    base_model_names = list(prediction_cache["validation"].keys())

    champion_base_model, champion_selection = select_champion_with_parsimony(
        metrics_by_model={name: metrics[name] for name in base_model_names},
        val_predictions=prediction_cache["validation"],
        y_val=validation[target_column],
        cluster_ids=validation["game_pk"],
        complexity_rank=complexity_rank,
        min_improvement=0.0,
        n_boot=n_boot,
        seed=seed,
        metric_fn=binary_log_loss,
        metric_key="log_loss",
    )

    validation_predictions = prediction_cache["validation"][champion_base_model]
    raw_calibration_manifest, probability_calibrator = select_validation_calibrator(
        validation[target_column],
        validation_predictions,
        validation["game_date"],
        validation["game_pk"],
        n_boot=n_boot,
        seed=seed,
    )
    calibration_manifest = {
        "base_model": champion_base_model,
        **raw_calibration_manifest,
    }
    calibration_accepted = bool(
        calibration_manifest["accepted"] and probability_calibrator is not None
    )
    calibration_method = (
        calibration_manifest.get("selected_method") or calibration_manifest.get("method")
    )

    if calibration_accepted:
        calibration_name = f"{champion_base_model}_{calibration_method}_calibrated"
        order = np.argsort(
            pd.to_datetime(validation["game_date"]).to_numpy(dtype="datetime64[ns]"),
            kind="mergesort",
        )
        validation_sorted = validation.iloc[order].reset_index(drop=True)
        val_pred_sorted = np.asarray(validation_predictions, dtype=float)[order]
        cut = max(1, min(len(validation_sorted) - 1, int(len(validation_sorted) * 0.70)))
        tail_calibrator = _fit_named_calibrator(
            str(calibration_method),
            validation_sorted[target_column].iloc[:cut],
            val_pred_sorted[:cut],
        )
        calibration_check = validation_sorted.iloc[cut:]
        calibration_check_predicted = apply_calibrator(
            str(calibration_method),
            tail_calibrator,
            val_pred_sorted[cut:],
        )
        calibrated_test_predictions = apply_calibrator(
            str(calibration_method),
            probability_calibrator,
            prediction_cache["test"][champion_base_model],
        )
        metrics[calibration_name] = {
            "validation_calibration_check": calibration_manifest["calibrated_check_metrics"],
            "test": evaluate_fn(test[target_column], calibrated_test_predictions),
        }
        calibration_output.extend(
            calibration_rows_fn(
                calibration_name,
                "validation_calibration_check",
                calibration_check,
                calibration_check_predicted,
            )
        )
        calibration_output.extend(
            calibration_rows_fn(
                calibration_name,
                "test",
                test,
                calibrated_test_predictions,
            )
        )
        monthly_output.extend(
            monthly_rows_fn(
                calibration_name,
                "test",
                test,
                calibrated_test_predictions,
            )
        )
        champion = calibration_name
        champion_test_predictions = calibrated_test_predictions
    else:
        champion = champion_base_model
        champion_test_predictions = prediction_cache["test"][champion_base_model]

    test_bootstrap_vs_baseline = {
        "champion": champion,
        "reference": "smoothed_group_baseline",
        "metric": "log_loss",
        **cluster_bootstrap_metric_diff(
            test[target_column],
            champion_test_predictions,
            prediction_cache["test"]["smoothed_group_baseline"],
            test["game_pk"],
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=seed,
        ),
    }

    other_base_models = [name for name in base_model_names if name != champion_base_model]
    default_rank = max(complexity_rank.values(), default=0) + 1
    runner_up = (
        min(
            other_base_models,
            key=lambda name: (
                metrics[name]["validation"]["log_loss"],
                complexity_rank.get(name, default_rank),
                name,
            ),
        )
        if other_base_models
        else None
    )
    test_bootstrap_vs_runner_up = (
        {
            "champion": champion,
            "reference": runner_up,
            "metric": "log_loss",
            **cluster_bootstrap_metric_diff(
                test[target_column],
                champion_test_predictions,
                prediction_cache["test"][runner_up],
                test["game_pk"],
                metric_fn=binary_log_loss,
                n_boot=n_boot,
                seed=seed,
            ),
        }
        if runner_up is not None
        else None
    )

    return {
        "champion": champion,
        "champion_base_model": champion_base_model,
        "champion_selection": champion_selection,
        "probability_calibration": calibration_manifest,
        "probability_calibrator": probability_calibrator if calibration_accepted else None,
        "calibration_method": calibration_method if calibration_accepted else None,
        "test_bootstrap_vs_baseline": test_bootstrap_vs_baseline,
        "test_bootstrap_vs_runner_up": test_bootstrap_vs_runner_up,
    }


def evaluate_predictions(
    observed: pd.Series,
    predicted: np.ndarray,
) -> dict[str, float | int]:
    clipped = np.clip(np.asarray(predicted, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(observed, dtype=int)
    return {
        "rows": int(len(y)),
        "whiff_rate": float(y.mean()),
        "predicted_whiff_rate": float(clipped.mean()),
        "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, clipped)),
        "roc_auc": float(roc_auc_score(y, clipped)),
        "average_precision": float(average_precision_score(y, clipped)),
        "expected_calibration_error": expected_calibration_error(y, clipped),
    }


def calibration_rows(
    model_name: str,
    split_name: str,
    frame: pd.DataFrame,
    predicted: np.ndarray,
    bins: int = 10,
) -> list[dict]:
    scored = pd.DataFrame(
        {
            "observed": frame[TARGET_COLUMN].to_numpy(dtype=int),
            "predicted": np.asarray(predicted, dtype=float),
        }
    )
    scored["bin"] = pd.cut(
        scored["predicted"],
        bins=np.linspace(0, 1, bins + 1),
        labels=False,
        include_lowest=True,
    )
    summary = (
        scored.groupby("bin", observed=True)
        .agg(rows=("observed", "size"), observed_rate=("observed", "mean"), predicted_rate=("predicted", "mean"))
        .reset_index()
    )
    summary.insert(0, "split", split_name)
    summary.insert(0, "model", model_name)
    return summary.to_dict(orient="records")


def monthly_rows(
    model_name: str,
    split_name: str,
    frame: pd.DataFrame,
    predicted: np.ndarray,
) -> list[dict]:
    scored = pd.DataFrame(
        {
            "month": pd.to_datetime(frame["game_date"]).dt.to_period("M").astype(str),
            "observed": frame[TARGET_COLUMN].to_numpy(dtype=int),
            "predicted": np.asarray(predicted, dtype=float),
        }
    )
    summary = (
        scored.groupby("month")
        .agg(rows=("observed", "size"), observed_whiff_rate=("observed", "mean"), predicted_whiff_rate=("predicted", "mean"))
        .reset_index()
    )
    summary.insert(0, "split", split_name)
    summary.insert(0, "model", model_name)
    return summary.to_dict(orient="records")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate post-release pitch whiff-probability models."
    )
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument(
        "--max-rows-per-split",
        type=int,
        help="Optional deterministic cap for development runs; defaults to all rows.",
    )
    parser.add_argument("--skip-gradient", action="store_true")
    args = parser.parse_args(argv)

    assert_feature_contract(ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    config = load_config(args.config)
    database_path = project_path(config["paths"]["database"])
    model_dir = project_path(config["paths"]["outputs_dir"]) / "models"
    predictions_dir = project_path(config["paths"]["outputs_dir"]) / "predictions"
    model_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    selected_columns = IDENTIFIER_COLUMNS + ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    connection = duckdb.connect(str(database_path), read_only=True)
    try:
        available_columns = {
            row[0]
            for row in connection.execute(
                "DESCRIBE gold.training_pitch_whiff"
            ).fetchall()
        }
        missing = sorted(set(selected_columns) - available_columns)
        if missing:
            raise ValueError(f"Training mart is missing required columns: {missing}")
        query = (
            "SELECT "
            + ", ".join(selected_columns)
            + " FROM gold.training_pitch_whiff "
            + "ORDER BY game_date, game_pk, pitch_id"
        )
        frame = connection.execute(query).fetchdf()
    finally:
        connection.close()

    split = make_time_split(frame, config["model_evaluation"])
    partitions = {
        "train": limit_rows(split.train, args.max_rows_per_split, 42),
        "validation": limit_rows(split.validation, args.max_rows_per_split, 43),
        "test": limit_rows(split.test, args.max_rows_per_split, 44),
    }
    train = partitions["train"]
    baseline = fit_baseline(train)

    model_builders: dict[str, tuple[Callable[[], Any], list[str]]] = {
        "logistic_regression": (
            partial(build_logistic_pipeline, BASE_NUMERIC_FEATURES, BASE_CATEGORICAL_FEATURES),
            BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES,
        )
    }
    lgbm_cv_summary: dict[str, Any] | None = None
    if not args.skip_gradient:
        model_builders["hist_gradient_boosting_base"] = (
            partial(build_gradient_pipeline, BASE_NUMERIC_FEATURES, BASE_CATEGORICAL_FEATURES),
            BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES,
        )
        model_builders["hist_gradient_boosting_time_weather"] = (
            partial(build_gradient_pipeline, NUMERIC_FEATURES, CATEGORICAL_FEATURES),
            NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        )
        rolling_numeric = BASE_NUMERIC_FEATURES + WHIFF_ROLLING_NUMERIC_FEATURES
        model_builders["hist_gradient_boosting_rolling_form"] = (
            partial(build_gradient_pipeline, rolling_numeric, BASE_CATEGORICAL_FEATURES),
            rolling_numeric + BASE_CATEGORICAL_FEATURES,
        )
        recent_form_numeric = rolling_numeric + WHIFF_RECENT_FORM_NUMERIC_FEATURES
        model_builders["hist_gradient_boosting_rolling_form_recent"] = (
            partial(build_gradient_pipeline, recent_form_numeric, BASE_CATEGORICAL_FEATURES),
            recent_form_numeric + BASE_CATEGORICAL_FEATURES,
        )
        rolling_weather_numeric = NUMERIC_FEATURES + WHIFF_ROLLING_NUMERIC_FEATURES
        model_builders["hist_gradient_boosting_rolling_form_time_weather"] = (
            partial(build_gradient_pipeline, rolling_weather_numeric, CATEGORICAL_FEATURES),
            rolling_weather_numeric + CATEGORICAL_FEATURES,
        )
        pitch_type_numeric = rolling_numeric + WHIFF_PITCH_TYPE_ROLLING_NUMERIC_FEATURES
        model_builders["hist_gradient_boosting_rolling_form_pitch_type"] = (
            partial(build_gradient_pipeline, pitch_type_numeric, BASE_CATEGORICAL_FEATURES),
            pitch_type_numeric + BASE_CATEGORICAL_FEATURES,
        )
        matchup_numeric = rolling_numeric + WHIFF_MATCHUP_NUMERIC_FEATURES
        model_builders["hist_gradient_boosting_rolling_form_matchup"] = (
            partial(build_gradient_pipeline, matchup_numeric, BASE_CATEGORICAL_FEATURES),
            matchup_numeric + BASE_CATEGORICAL_FEATURES,
        )
        pitch_type_matchup_numeric = (
            rolling_numeric
            + WHIFF_PITCH_TYPE_ROLLING_NUMERIC_FEATURES
            + WHIFF_MATCHUP_NUMERIC_FEATURES
        )
        model_builders["hist_gradient_boosting_rolling_form_pitch_type_matchup"] = (
            partial(build_gradient_pipeline, pitch_type_matchup_numeric, BASE_CATEGORICAL_FEATURES),
            pitch_type_matchup_numeric + BASE_CATEGORICAL_FEATURES,
        )
        model_builders["hist_gradient_boosting_tuned_pitch_type_matchup"] = (
            partial(
                build_gradient_pipeline,
                pitch_type_matchup_numeric,
                BASE_CATEGORICAL_FEATURES,
                learning_rate=0.06,
                max_iter=220,
                min_samples_leaf=80,
                l2_regularization=2.0,
            ),
            pitch_type_matchup_numeric + BASE_CATEGORICAL_FEATURES,
        )
        recent_pitch_type_matchup_numeric = (
            recent_form_numeric
            + WHIFF_PITCH_TYPE_ROLLING_NUMERIC_FEATURES
            + WHIFF_MATCHUP_NUMERIC_FEATURES
        )
        model_builders["hist_gradient_boosting_rolling_form_recent_pitch_type_matchup"] = (
            partial(
                build_gradient_pipeline,
                recent_pitch_type_matchup_numeric,
                BASE_CATEGORICAL_FEATURES,
            ),
            recent_pitch_type_matchup_numeric + BASE_CATEGORICAL_FEATURES,
        )
        physics_numeric = pitch_type_matchup_numeric + PHYSICS_NUMERIC_FEATURES
        model_builders["hist_gradient_boosting_physics"] = (
            partial(build_gradient_pipeline, physics_numeric, BASE_CATEGORICAL_FEATURES),
            physics_numeric + BASE_CATEGORICAL_FEATURES,
        )
        model_builders["hist_gradient_boosting_physics_eb_rolling"] = (
            partial(
                build_gradient_pipeline,
                physics_numeric,
                BASE_CATEGORICAL_FEATURES,
                eb_pairs=WHIFF_PHYSICS_EB_PAIRS,
            ),
            physics_numeric + BASE_CATEGORICAL_FEATURES,
        )
        print("Tuning LightGBM via 3-fold expanding chronological CV inside 2025 train...", flush=True)
        lgbm_best_params, lgbm_cv_summary = tune_lightgbm_expanding_cv(
            train_frame=train,
            numeric_features=physics_numeric,
            categorical_features=BASE_CATEGORICAL_FEATURES,
            target_col=TARGET_COLUMN,
            eb_pairs=WHIFF_PHYSICS_EB_PAIRS,
            n_splits=3,
        )
        model_builders["lightgbm_physics_eb_rolling"] = (
            partial(
                build_lightgbm_pipeline,
                physics_numeric,
                BASE_CATEGORICAL_FEATURES,
                eb_pairs=WHIFF_PHYSICS_EB_PAIRS,
                **lgbm_best_params,
            ),
            physics_numeric + BASE_CATEGORICAL_FEATURES,
        )

    model_specs: dict[str, tuple[Pipeline, list[str]]] = {
        name: (builder(), feature_columns)
        for name, (builder, feature_columns) in model_builders.items()
    }

    print(
        "Time split | "
        f"train={train['game_date'].min().date()}..{train['game_date'].max().date()} ({len(train):,}), "
        f"validation={partitions['validation']['game_date'].min().date()}..{partitions['validation']['game_date'].max().date()} ({len(partitions['validation']):,}), "
        f"test={partitions['test']['game_date'].min().date()}..{partitions['test']['game_date'].max().date()} ({len(partitions['test']):,})"
    )

    for name, (model, feature_columns) in model_specs.items():
        print(f"Training {name}...", flush=True)
        model.fit(train[feature_columns], train[TARGET_COLUMN])

    metrics: dict[str, dict[str, dict]] = {
        "smoothed_group_baseline": {},
        **{name: {} for name in model_specs},
    }
    calibration_output: list[dict] = []
    monthly_output: list[dict] = []
    prediction_cache: dict[str, dict[str, np.ndarray]] = {}
    for split_name in ("validation", "test"):
        evaluation = partitions[split_name]
        predictions = {
            "smoothed_group_baseline": predict_baseline(baseline, evaluation),
            **{
                name: model.predict_proba(evaluation[feature_columns])[:, 1]
                for name, (model, feature_columns) in model_specs.items()
            },
        }
        prediction_cache[split_name] = predictions
        for model_name, predicted in predictions.items():
            metrics[model_name][split_name] = evaluate_predictions(
                evaluation[TARGET_COLUMN], predicted
            )
            calibration_output.extend(
                calibration_rows(model_name, split_name, evaluation, predicted)
            )
            monthly_output.extend(
                monthly_rows(model_name, split_name, evaluation, predicted)
            )

    selection = finalize_champion_and_calibration(
        target_column=TARGET_COLUMN,
        partitions=partitions,
        metrics=metrics,
        prediction_cache=prediction_cache,
        complexity_rank=MODEL_COMPLEXITY_RANK,
        evaluate_fn=evaluate_predictions,
        calibration_rows_fn=calibration_rows,
        monthly_rows_fn=monthly_rows,
        calibration_output=calibration_output,
        monthly_output=monthly_output,
    )
    champion = str(selection["champion"])
    champion_base_model = str(selection["champion_base_model"])
    calibration_manifest = selection["probability_calibration"]
    probability_calibrator = selection["probability_calibrator"]
    calibration_method = selection["calibration_method"]

    if champion_base_model == "smoothed_group_baseline":
        champion_builder: Callable[[], Any] = partial(
            _SmoothedGroupBaselineEstimator, TARGET_COLUMN
        )
        champion_features = list(BASELINE_GROUP_COLUMNS)
    else:
        champion_builder, champion_features = model_builders[champion_base_model]

    print(
        f"Generating 5-fold pitcher-grouped 2025 OOF for champion base '{champion_base_model}'...",
        flush=True,
    )
    oof_frame = generate_pitcher_grouped_oof(
        train_frame=train,
        build_fn=champion_builder,
        feature_columns=champion_features,
        target_col=TARGET_COLUMN,
        n_splits=5,
    )
    oof_frame["model"] = champion_base_model
    oof_path = predictions_dir / "whiff_oof_2025.parquet"
    oof_frame.to_parquet(oof_path, index=False)

    raw_val_pred = prediction_cache["validation"][champion_base_model]
    if probability_calibrator is not None and calibration_method is not None:
        val_pred_for_export = apply_calibrator(
            str(calibration_method), probability_calibrator, raw_val_pred
        )
    else:
        val_pred_for_export = np.clip(np.asarray(raw_val_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    val_predictions_frame = build_validation_predictions_frame(
        partitions["validation"],
        val_pred_for_export,
        TARGET_COLUMN,
        champion,
    )
    val_predictions_path = predictions_dir / "whiff_val_predictions.parquet"
    val_predictions_frame.to_parquet(val_predictions_path, index=False)

    physics_ablation: dict[str, Any] | None = None
    lightgbm_vs_hgb: dict[str, Any] | None = None
    if not args.skip_gradient:
        physics_ablation, lightgbm_vs_hgb = summarize_ablation_and_comparison(
            target_column=TARGET_COLUMN,
            partitions=partitions,
            metrics=metrics,
            prediction_cache=prediction_cache,
            reference_model="hist_gradient_boosting_rolling_form_pitch_type_matchup",
        )

    baseline_test_loss = metrics["smoothed_group_baseline"]["test"]["log_loss"]
    champion_test_loss = metrics[champion]["test"]["log_loss"]
    improvement = 100.0 * (baseline_test_loss - champion_test_loss) / baseline_test_loss
    rolling_delta = (
        metrics["hist_gradient_boosting_rolling_form"]["test"]["log_loss"]
        - metrics["hist_gradient_boosting_base"]["test"]["log_loss"]
        if not args.skip_gradient
        else None
    )
    rolling_weather_delta = (
        metrics["hist_gradient_boosting_rolling_form_time_weather"]["test"]["log_loss"]
        - metrics["hist_gradient_boosting_rolling_form"]["test"]["log_loss"]
        if not args.skip_gradient
        else None
    )
    pitch_type_delta = (
        metrics["hist_gradient_boosting_rolling_form_pitch_type"]["test"]["log_loss"]
        - metrics["hist_gradient_boosting_rolling_form"]["test"]["log_loss"]
        if not args.skip_gradient
        else None
    )
    matchup_delta = (
        metrics["hist_gradient_boosting_rolling_form_matchup"]["test"]["log_loss"]
        - metrics["hist_gradient_boosting_rolling_form"]["test"]["log_loss"]
        if not args.skip_gradient
        else None
    )
    pitch_type_matchup_delta = (
        metrics["hist_gradient_boosting_rolling_form_pitch_type_matchup"]["test"]["log_loss"]
        - metrics["hist_gradient_boosting_rolling_form"]["test"]["log_loss"]
        if not args.skip_gradient
        else None
    )
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(database_path),
        "source_table": "gold.training_pitch_whiff",
        "prediction_horizon": "post_release_pitch_quality",
        "target": "whiff conditional on a recorded swing",
        "seasons": sorted(frame["season"].astype(int).unique().tolist()),
        "evaluation_boundaries": config["model_evaluation"],
        "split": {
            "train_end": train["game_date"].max().date().isoformat(),
            "validation_start": partitions["validation"]["game_date"].min().date().isoformat(),
            "validation_end": partitions["validation"]["game_date"].max().date().isoformat(),
            "test_start": partitions["test"]["game_date"].min().date().isoformat(),
            "test_end": partitions["test"]["game_date"].max().date().isoformat(),
        },
        "features": {
            "base_numeric": BASE_NUMERIC_FEATURES,
            "base_categorical": BASE_CATEGORICAL_FEATURES,
            "physics_numeric": PHYSICS_NUMERIC_FEATURES,
            "time_weather_numeric": TIME_WEATHER_NUMERIC_FEATURES,
            "time_weather_categorical": TIME_WEATHER_CATEGORICAL_FEATURES,
            "rolling_form_numeric": WHIFF_ROLLING_NUMERIC_FEATURES,
            "recent_form_numeric": WHIFF_RECENT_FORM_NUMERIC_FEATURES,
            "pitch_type_rolling_numeric": WHIFF_PITCH_TYPE_ROLLING_NUMERIC_FEATURES,
            "matchup_numeric": WHIFF_MATCHUP_NUMERIC_FEATURES,
            "eb_rolling_pairs": [
                {"rate": rate, "count": count, "prior_weight": weight}
                for rate, count, weight in WHIFF_PHYSICS_EB_PAIRS
            ],
            "forbidden_leakage_columns": sorted(FORBIDDEN_LEAKAGE_COLUMNS),
        },
        "library_versions": {
            "duckdb": duckdb.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "champion": champion,
        "champion_base_model": champion_base_model,
        "champion_selection": selection["champion_selection"],
        "probability_calibration": calibration_manifest,
        "lightgbm_expanding_cv": lgbm_cv_summary,
        "physics_ablation": physics_ablation,
        "lightgbm_vs_hgb": lightgbm_vs_hgb,
        "test_bootstrap_vs_baseline": selection["test_bootstrap_vs_baseline"],
        "test_bootstrap_vs_runner_up": selection["test_bootstrap_vs_runner_up"],
        "oof_artifacts": {
            "oof_2025_path": str(oof_path),
            "oof_2025_rows": int(len(oof_frame)),
            "oof_2025_folds": int(oof_frame["oof_fold"].nunique()),
            "oof_2025_metrics": evaluate_predictions(
                oof_frame["actual_event"], oof_frame["predicted_probability"].to_numpy()
            ),
            "val_predictions_path": str(val_predictions_path),
            "val_predictions_rows": int(len(val_predictions_frame)),
        },
        "champion_test_log_loss_improvement_pct_vs_baseline": improvement,
        "rolling_form_test_log_loss_delta_vs_base": rolling_delta,
        "rolling_form_time_weather_test_log_loss_delta_vs_rolling_form": rolling_weather_delta,
        "pitch_type_test_log_loss_delta_vs_rolling_form": pitch_type_delta,
        "matchup_test_log_loss_delta_vs_rolling_form": matchup_delta,
        "pitch_type_matchup_test_log_loss_delta_vs_rolling_form": pitch_type_matchup_delta,
        "physics_test_log_loss_delta_vs_reference": (
            physics_ablation["test_log_loss_delta_physics_vs_reference"]
            if physics_ablation is not None
            else None
        ),
        "eb_rolling_test_log_loss_delta_vs_physics": (
            physics_ablation["test_log_loss_delta_eb_vs_physics"]
            if physics_ablation is not None
            else None
        ),
        "lightgbm_vs_hgb_test_log_loss_delta": (
            lightgbm_vs_hgb["test_log_loss_delta"]
            if lightgbm_vs_hgb is not None
            else None
        ),
        "metrics": metrics,
    }

    for name, (model, feature_columns) in model_specs.items():
        joblib.dump(
            {
                "pipeline": model,
                "features": feature_columns,
                "trained_through": train["game_date"].max().date().isoformat(),
                "prediction_horizon": "post_release_pitch_quality",
            },
            model_dir / f"whiff_{name}.joblib",
        )
    calibrator_path = model_dir / "whiff_probability_calibrator.joblib"
    if probability_calibrator is not None:
        joblib.dump(
            {
                "calibrator": probability_calibrator,
                "base_model": champion_base_model,
                "fit_period": {
                    "start": partitions["validation"]["game_date"].min().date().isoformat(),
                    "end": partitions["validation"]["game_date"].max().date().isoformat(),
                },
                "method": calibration_method,
            },
            calibrator_path,
        )
    elif calibrator_path.exists():
        calibrator_path.unlink()
    (model_dir / "whiff_model_metrics.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    pd.DataFrame(calibration_output).to_csv(
        model_dir / "whiff_model_calibration.csv", index=False
    )
    pd.DataFrame(monthly_output).to_csv(
        model_dir / "whiff_model_monthly.csv", index=False
    )

    print(f"Champion: {champion}")
    for model_name, result in metrics.items():
        test_metrics = result["test"]
        print(
            f"{model_name:26} | test log_loss={test_metrics['log_loss']:.5f} | "
            f"brier={test_metrics['brier_score']:.5f} | "
            f"roc_auc={test_metrics['roc_auc']:.4f} | "
            f"ECE={test_metrics['expected_calibration_error']:.4f}"
        )
    print(f"Artifacts: {model_dir}")


if __name__ == "__main__":
    from src.artifact_lineage import run_versioned
    run_versioned("train_whiff_model", main)
