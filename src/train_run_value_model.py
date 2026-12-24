from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
import json
from typing import Any

import duckdb
import joblib
import lightgbm
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.common import load_config, project_path
from src.model_stats import Float64NumericTransformer, cluster_bootstrap_metric_diff
from src.train_whiff_model import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    IDENTIFIER_COLUMNS,
    LightGBMFramePreprocessor,
    assert_feature_contract,
    limit_rows,
    make_time_split,
)


SOURCE_TABLE = "gold.training_pitch_run_value"
TARGET_COLUMN = "target_run_exp"
COMPONENTS = ("stuff", "location", "pitching_plus")

STUFF_NUMERIC_FEATURES = [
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
]
STUFF_CATEGORICAL_FEATURES = [
    "pitch_type",
    "pitch_family",
    "pitcher_throws",
    "tracking_regime",
]
STUFF_FEATURES = STUFF_NUMERIC_FEATURES + STUFF_CATEGORICAL_FEATURES

LOCATION_NUMERIC_FEATURES = [
    "balls",
    "strikes",
    "same_hand_flag",
    "plate_x_batter_rel",
    "normalized_plate_z",
    "dist_from_zone_edge",
    "in_zone_flag",
    "plate_x_change",
    "plate_z_change",
]
LOCATION_CATEGORICAL_FEATURES = [
    "pitch_family",
    "count_state",
    "batter_stand",
    "pitcher_throws",
    "previous_pitch_family",
]
LOCATION_FEATURES = LOCATION_NUMERIC_FEATURES + LOCATION_CATEGORICAL_FEATURES

SEQUENCING_NUMERIC_FEATURES = [
    "tunnel_release_delta",
    "release_speed_change",
]
SEQUENCING_CATEGORICAL_FEATURES = [
    "previous_pitch_type",
]

PITCHING_PLUS_NUMERIC_FEATURES = list(
    dict.fromkeys(
        STUFF_NUMERIC_FEATURES
        + LOCATION_NUMERIC_FEATURES
        + SEQUENCING_NUMERIC_FEATURES
    )
)
PITCHING_PLUS_CATEGORICAL_FEATURES = list(
    dict.fromkeys(
        STUFF_CATEGORICAL_FEATURES
        + LOCATION_CATEGORICAL_FEATURES
        + SEQUENCING_CATEGORICAL_FEATURES
    )
)
PITCHING_PLUS_FEATURES = (
    PITCHING_PLUS_NUMERIC_FEATURES + PITCHING_PLUS_CATEGORICAL_FEATURES
)

COMPONENT_SPECS: dict[str, tuple[list[str], list[str]]] = {
    "stuff": (STUFF_NUMERIC_FEATURES, STUFF_CATEGORICAL_FEATURES),
    "location": (LOCATION_NUMERIC_FEATURES, LOCATION_CATEGORICAL_FEATURES),
    "pitching_plus": (PITCHING_PLUS_NUMERIC_FEATURES, PITCHING_PLUS_CATEGORICAL_FEATURES),
}

STUFF_FORBIDDEN_COLUMNS = {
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
}
STUFF_FORBIDDEN_SUBSTRINGS = (
    "prior_",
    "rolling",
    "whiff_rate",
    "hard_hit_rate",
    "swings_prior",
    "batted_balls_prior",
)

OOF_REQUIRED_COLUMNS = [
    "pitch_id",
    "game_pk",
    "game_date",
    "pitcher_id",
    "season",
    "predicted_run_exp_stuff",
    "predicted_run_exp_location",
    "predicted_run_exp_pitching_plus",
    "stuff_plus",
    "location_plus",
    "pitching_plus",
    "actual_run_exp",
]


def assert_stuff_feature_contract(columns: list[str]) -> None:
    """Enforce strict separation: Stuff+ must exclude location, count, and player priors."""
    assert_feature_contract(columns)
    overlap = STUFF_FORBIDDEN_COLUMNS.intersection(columns)
    if overlap:
        raise ValueError(
            f"Location, count, or matchup columns cannot be Stuff+ features: {sorted(overlap)}"
        )
    prior_like = [
        col
        for col in columns
        if any(token in col for token in STUFF_FORBIDDEN_SUBSTRINGS)
    ]
    if prior_like:
        raise ValueError(
            f"Player rolling priors cannot be Stuff+ features: {sorted(prior_like)}"
        )


def fit_plus_calibration(oof_predictions: pd.Series | np.ndarray) -> dict[str, float | int]:
    """Fit mean and SD strictly on 2025 OOF predictions for 100-mean / 10-SD '+' scaling."""
    arr = np.asarray(oof_predictions, dtype=float)
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        raise ValueError("Cannot fit plus index calibration on empty or non-finite predictions.")
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=0))
    if not np.isfinite(std) or std <= 0.0:
        std = 1.0
    return {"mean": mean, "std": std, "rows": int(len(finite))}


def to_plus_index(
    predictions: pd.Series | np.ndarray,
    ref_mean: float,
    ref_std: float,
) -> np.ndarray:
    """Map expected run value predictions to 100-mean / 10-SD '+' scores.

    Lower predicted delta_run_exp represents better run prevention for the pitcher
    and therefore maps to a higher '+' score (> 100).
    """
    arr = np.asarray(predictions, dtype=float)
    if not np.isfinite(ref_std) or ref_std <= 0.0:
        raise ValueError(f"ref_std must be a finite positive float, got {ref_std}")
    return 100.0 - 10.0 * (arr - float(ref_mean)) / float(ref_std)


def build_hgb_regressor_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    **model_overrides: Any,
) -> Pipeline:
    """Build a HistGradientBoostingRegressor pipeline preserving numeric NaNs natively."""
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
    model_parameters: dict[str, Any] = {
        "learning_rate": 0.06,
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 100,
        "l2_regularization": 2.0,
        "categorical_features": categorical_indices,
        "random_state": 42,
    }
    model_parameters.update(model_overrides)
    return Pipeline(
        [
            ("preprocess", preprocessing),
            ("model", HistGradientBoostingRegressor(**model_parameters)),
        ]
    )


def build_lgbm_regressor_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    **model_overrides: Any,
) -> Pipeline:
    """Build a LightGBM regressor pipeline with native categorical handling."""
    model_parameters: dict[str, Any] = {
        "objective": "regression",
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
    return Pipeline(
        [
            (
                "preprocess",
                LightGBMFramePreprocessor(list(numeric_features), list(categorical_features)),
            ),
            ("model", LGBMRegressor(**model_parameters)),
        ]
    )


def evaluate_regression(
    observed: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> dict[str, float | int]:
    y = np.asarray(observed, dtype=float)
    p = np.asarray(predicted, dtype=float)
    r2_val = float(r2_score(y, p)) if len(y) > 1 and float(np.var(y)) > 0.0 else 0.0
    return {
        "rows": int(len(y)),
        "observed_mean_run_exp": float(np.mean(y)),
        "predicted_mean_run_exp": float(np.mean(p)),
        "rmse": float(root_mean_squared_error(y, p)),
        "mae": float(mean_absolute_error(y, p)),
        "r2": r2_val,
        "mean_bias": float(np.mean(p - y)),
    }


def generate_run_value_oof(
    train_frame: pd.DataFrame,
    builders_by_component: dict[str, tuple[Callable[[], Any], list[str]]],
    n_splits: int = 5,
) -> tuple[pd.DataFrame, dict[str, dict[str, float | int]]]:
    """Generate leakage-free pitcher-grouped 5-fold OOF predictions and '+' calibration."""
    required_meta = ["pitch_id", "game_pk", "game_date", "pitcher_id", "season"]
    missing = [col for col in required_meta + [TARGET_COLUMN] if col not in train_frame.columns]
    if missing:
        raise ValueError(f"train_frame is missing required columns for OOF: {missing}")

    work = train_frame.reset_index(drop=True)
    n_unique_pitchers = int(work["pitcher_id"].nunique(dropna=False))
    if n_unique_pitchers < 2:
        raise ValueError(
            f"generate_run_value_oof requires at least 2 unique pitchers, got {n_unique_pitchers}"
        )
    effective_splits = min(int(n_splits), n_unique_pitchers)
    if effective_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")

    oof_preds: dict[str, np.ndarray] = {
        component: np.full(len(work), np.nan, dtype=float)
        for component in COMPONENTS
    }
    oof_folds = np.full(len(work), -1, dtype=int)
    splitter = GroupKFold(n_splits=effective_splits)

    for fold_idx, (tr_idx, va_idx) in enumerate(
        splitter.split(work, work[TARGET_COLUMN], groups=work["pitcher_id"])
    ):
        fold_train = work.iloc[tr_idx]
        fold_val = work.iloc[va_idx]
        oof_folds[va_idx] = fold_idx
        for component in COMPONENTS:
            builder, feature_cols = builders_by_component[component]
            fold_model = builder()
            fold_model.fit(fold_train[feature_cols], fold_train[TARGET_COLUMN])
            oof_preds[component][va_idx] = np.asarray(
                fold_model.predict(fold_val[feature_cols]),
                dtype=float,
            )

    plus_calibration: dict[str, dict[str, float | int]] = {
        component: fit_plus_calibration(oof_preds[component])
        for component in COMPONENTS
    }

    out = work[required_meta].copy()
    out["oof_fold"] = oof_folds
    for component in COMPONENTS:
        out[f"predicted_run_exp_{component}"] = oof_preds[component]
    out["stuff_plus"] = to_plus_index(
        oof_preds["stuff"],
        float(plus_calibration["stuff"]["mean"]),
        float(plus_calibration["stuff"]["std"]),
    )
    out["location_plus"] = to_plus_index(
        oof_preds["location"],
        float(plus_calibration["location"]["mean"]),
        float(plus_calibration["location"]["std"]),
    )
    out["pitching_plus"] = to_plus_index(
        oof_preds["pitching_plus"],
        float(plus_calibration["pitching_plus"]["mean"]),
        float(plus_calibration["pitching_plus"]["std"]),
    )
    out["actual_run_exp"] = work[TARGET_COLUMN].to_numpy(dtype=float)
    return out[OOF_REQUIRED_COLUMNS + ["oof_fold"]], plus_calibration


def build_validation_run_value_frame(
    val_frame: pd.DataFrame,
    val_predictions: dict[str, np.ndarray],
    plus_calibration: dict[str, dict[str, float | int]],
) -> pd.DataFrame:
    """Format validation split predictions using strictly 2025-OOF '+' calibration."""
    work = val_frame.reset_index(drop=True)
    out = work[["pitch_id", "game_pk", "game_date", "pitcher_id", "season"]].copy()
    for component in COMPONENTS:
        out[f"predicted_run_exp_{component}"] = np.asarray(
            val_predictions[component], dtype=float
        )
    out["stuff_plus"] = to_plus_index(
        val_predictions["stuff"],
        float(plus_calibration["stuff"]["mean"]),
        float(plus_calibration["stuff"]["std"]),
    )
    out["location_plus"] = to_plus_index(
        val_predictions["location"],
        float(plus_calibration["location"]["mean"]),
        float(plus_calibration["location"]["std"]),
    )
    out["pitching_plus"] = to_plus_index(
        val_predictions["pitching_plus"],
        float(plus_calibration["pitching_plus"]["mean"]),
        float(plus_calibration["pitching_plus"]["std"]),
    )
    out["actual_run_exp"] = work[TARGET_COLUMN].to_numpy(dtype=float)
    return out[OOF_REQUIRED_COLUMNS]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train Stuff+, Location+, and Pitching+ expected run-value models on "
            "gold.training_pitch_run_value."
        )
    )
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument(
        "--max-rows-per-split",
        type=int,
        help="Optional deterministic cap for development runs; defaults to all rows.",
    )
    args = parser.parse_args(argv)

    assert_stuff_feature_contract(STUFF_FEATURES)
    assert_feature_contract(LOCATION_FEATURES)
    assert_feature_contract(PITCHING_PLUS_FEATURES)

    config = load_config(args.config)
    database_path = project_path(config["paths"]["database"])
    outputs_dir = project_path(config["paths"]["outputs_dir"])
    model_dir = outputs_dir / "models"
    predictions_dir = outputs_dir / "predictions"
    model_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    selected_columns = list(
        dict.fromkeys(
            IDENTIFIER_COLUMNS
            + PITCHING_PLUS_NUMERIC_FEATURES
            + PITCHING_PLUS_CATEGORICAL_FEATURES
            + [TARGET_COLUMN]
        )
    )
    connection = duckdb.connect(str(database_path), read_only=True)
    try:
        available_columns = {
            row[0]
            for row in connection.execute(f"DESCRIBE {SOURCE_TABLE}").fetchall()
        }
        missing = sorted(set(selected_columns) - available_columns)
        if missing:
            raise ValueError(f"Training mart {SOURCE_TABLE} is missing required columns: {missing}")
        query = (
            "SELECT "
            + ", ".join(selected_columns)
            + f" FROM {SOURCE_TABLE} "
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
    validation = partitions["validation"]
    test = partitions["test"]

    print(
        "Run-value time split | "
        f"train={train['game_date'].min().date()}..{train['game_date'].max().date()} ({len(train):,}), "
        f"validation={validation['game_date'].min().date()}..{validation['game_date'].max().date()} ({len(validation):,}), "
        f"test={test['game_date'].min().date()}..{test['game_date'].max().date()} ({len(test):,})",
        flush=True,
    )

    # Full production runs use leaf floor 100; compact dev/test frames scale down cleanly.
    effective_min_leaf = min(100, max(5, len(train) // 25))
    baseline_mean = float(train[TARGET_COLUMN].mean())
    baseline_val_pred = np.full(len(validation), baseline_mean, dtype=float)
    baseline_test_pred = np.full(len(test), baseline_mean, dtype=float)

    metrics: dict[str, dict[str, Any]] = {
        "constant_mean_baseline": {
            "train_mean": baseline_mean,
            "validation": evaluate_regression(validation[TARGET_COLUMN], baseline_val_pred),
            "test": evaluate_regression(test[TARGET_COLUMN], baseline_test_pred),
        }
    }
    selected_models: dict[str, str] = {}
    winning_pipelines: dict[str, tuple[Pipeline, list[str], list[str], list[str]]] = {}
    winning_builders: dict[str, tuple[Callable[[], Any], list[str]]] = {}
    val_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for component in COMPONENTS:
        num_cols, cat_cols = COMPONENT_SPECS[component]
        feature_cols = num_cols + cat_cols
        candidates: dict[str, Callable[[], Pipeline]] = {
            "hist_gradient_boosting": partial(
                build_hgb_regressor_pipeline,
                num_cols,
                cat_cols,
                min_samples_leaf=effective_min_leaf,
            ),
            "lightgbm": partial(
                build_lgbm_regressor_pipeline,
                num_cols,
                cat_cols,
                min_child_samples=effective_min_leaf,
            ),
        }
        candidate_metrics: dict[str, dict[str, Any]] = {}
        candidate_fitted: dict[str, tuple[Pipeline, np.ndarray, np.ndarray]] = {}
        for family_name, builder in candidates.items():
            print(f"Training run_value_{component} ({family_name})...", flush=True)
            pipe = builder()
            pipe.fit(train[feature_cols], train[TARGET_COLUMN])
            val_pred = np.asarray(pipe.predict(validation[feature_cols]), dtype=float)
            test_pred = np.asarray(pipe.predict(test[feature_cols]), dtype=float)
            candidate_fitted[family_name] = (pipe, val_pred, test_pred)
            candidate_metrics[family_name] = {
                "validation": evaluate_regression(validation[TARGET_COLUMN], val_pred),
                "test": evaluate_regression(test[TARGET_COLUMN], test_pred),
            }

        best_family = min(
            ("lightgbm", "hist_gradient_boosting"),
            key=lambda fam: candidate_metrics[fam]["validation"]["rmse"],
        )
        best_pipe, best_val_pred, best_test_pred = candidate_fitted[best_family]
        selected_models[component] = best_family
        winning_pipelines[component] = (best_pipe, feature_cols, num_cols, cat_cols)
        winning_builders[component] = (candidates[best_family], feature_cols)
        val_predictions[component] = best_val_pred
        test_predictions[component] = best_test_pred
        metrics[component] = {
            "selected_model_family": best_family,
            "validation": candidate_metrics[best_family]["validation"],
            "test": candidate_metrics[best_family]["test"],
            "candidates": candidate_metrics,
        }

    print(
        "Generating 5-fold pitcher-grouped 2025 OOF predictions and '+' calibration...",
        flush=True,
    )
    oof_frame, plus_calibration = generate_run_value_oof(
        train_frame=train,
        builders_by_component=winning_builders,
        n_splits=5,
    )
    for component in COMPONENTS:
        metrics[component]["oof_2025"] = evaluate_regression(
            oof_frame["actual_run_exp"],
            oof_frame[f"predicted_run_exp_{component}"].to_numpy(dtype=float),
        )

    oof_path = predictions_dir / "run_value_oof_2025.parquet"
    oof_frame.to_parquet(oof_path, index=False)

    val_frame = build_validation_run_value_frame(
        validation, val_predictions, plus_calibration
    )
    val_path = predictions_dir / "run_value_val_predictions.parquet"
    val_frame.to_parquet(val_path, index=False)

    y_test = test[TARGET_COLUMN].to_numpy(dtype=float)
    test_clusters = test["game_pk"].to_numpy()
    test_bootstraps = {
        "stuff_vs_baseline": {
            "model": "stuff",
            "reference": "constant_mean_baseline",
            "metric": "rmse",
            **cluster_bootstrap_metric_diff(
                y_test,
                test_predictions["stuff"],
                baseline_test_pred,
                test_clusters,
                metric_fn=root_mean_squared_error,
                n_boot=1000,
                seed=42,
            ),
        },
        "location_vs_baseline": {
            "model": "location",
            "reference": "constant_mean_baseline",
            "metric": "rmse",
            **cluster_bootstrap_metric_diff(
                y_test,
                test_predictions["location"],
                baseline_test_pred,
                test_clusters,
                metric_fn=root_mean_squared_error,
                n_boot=1000,
                seed=42,
            ),
        },
        "pitching_plus_vs_baseline": {
            "model": "pitching_plus",
            "reference": "constant_mean_baseline",
            "metric": "rmse",
            **cluster_bootstrap_metric_diff(
                y_test,
                test_predictions["pitching_plus"],
                baseline_test_pred,
                test_clusters,
                metric_fn=root_mean_squared_error,
                n_boot=1000,
                seed=42,
            ),
        },
        "pitching_plus_vs_stuff": {
            "model": "pitching_plus",
            "reference": "stuff",
            "metric": "rmse",
            **cluster_bootstrap_metric_diff(
                y_test,
                test_predictions["pitching_plus"],
                test_predictions["stuff"],
                test_clusters,
                metric_fn=root_mean_squared_error,
                n_boot=1000,
                seed=42,
            ),
        },
        "pitching_plus_vs_location": {
            "model": "pitching_plus",
            "reference": "location",
            "metric": "rmse",
            **cluster_bootstrap_metric_diff(
                y_test,
                test_predictions["pitching_plus"],
                test_predictions["location"],
                test_clusters,
                metric_fn=root_mean_squared_error,
                n_boot=1000,
                seed=42,
            ),
        },
    }

    trained_through = train["game_date"].max().date().isoformat()
    for component in COMPONENTS:
        pipe, feature_cols, num_cols, cat_cols = winning_pipelines[component]
        joblib.dump(
            {
                "pipeline": pipe,
                "features": feature_cols,
                "numeric_features": num_cols,
                "categorical_features": cat_cols,
                "component": component,
                "model_family": selected_models[component],
                "trained_through": trained_through,
                "prediction_horizon": "post_release_pitch_quality",
                "plus_calibration": plus_calibration[component],
            },
            model_dir / f"run_value_{component}.joblib",
        )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(database_path),
        "source_table": SOURCE_TABLE,
        "prediction_horizon": "post_release_pitch_quality",
        "target": "delta_run_exp (expected run value per pitch; lower is better for pitcher)",
        "seasons": sorted(frame["season"].astype(int).unique().tolist()),
        "evaluation_boundaries": config["model_evaluation"],
        "split": {
            "train_end": trained_through,
            "validation_start": validation["game_date"].min().date().isoformat(),
            "validation_end": validation["game_date"].max().date().isoformat(),
            "test_start": test["game_date"].min().date().isoformat(),
            "test_end": test["game_date"].max().date().isoformat(),
        },
        "features": {
            "stuff_numeric": STUFF_NUMERIC_FEATURES,
            "stuff_categorical": STUFF_CATEGORICAL_FEATURES,
            "location_numeric": LOCATION_NUMERIC_FEATURES,
            "location_categorical": LOCATION_CATEGORICAL_FEATURES,
            "pitching_plus_numeric": PITCHING_PLUS_NUMERIC_FEATURES,
            "pitching_plus_categorical": PITCHING_PLUS_CATEGORICAL_FEATURES,
            "forbidden_leakage_columns": sorted(FORBIDDEN_LEAKAGE_COLUMNS),
        },
        "library_versions": {
            "duckdb": duckdb.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "selected_models": selected_models,
        "plus_calibration": {
            "fit_scope": "2025_pitcher_grouped_5fold_oof",
            "direction": "higher_plus_means_lower_expected_run_value_better_for_pitcher",
            "formula": "100.0 - 10.0 * (pred - ref_mean) / ref_std",
            **plus_calibration,
        },
        "oof_artifacts": {
            "oof_2025_path": str(oof_path),
            "oof_2025_rows": int(len(oof_frame)),
            "oof_2025_folds": int(oof_frame["oof_fold"].nunique()),
            "val_predictions_path": str(val_path),
            "val_predictions_rows": int(len(val_frame)),
        },
        "test_bootstraps": test_bootstraps,
        "metrics": metrics,
    }
    (model_dir / "run_value_model_metrics.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    for component in COMPONENTS:
        test_m = metrics[component]["test"]
        print(
            f"run_value_{component:13} ({selected_models[component]:22}) | "
            f"test rmse={test_m['rmse']:.6f} | mae={test_m['mae']:.6f} | r2={test_m['r2']:.5f}"
        )
    print(f"Artifacts: {model_dir}")


if __name__ == "__main__":
    from src.artifact_lineage import run_versioned

    run_versioned("train_run_value_model", main)
