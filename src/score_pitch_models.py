from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from src.common import load_config, project_path
from src.model_stats import apply_calibrator
from src.train_run_value_model import COMPONENTS as RUN_VALUE_COMPONENTS, to_plus_index


@dataclass(frozen=True)
class TargetSpec:
    key: str
    label: str
    source_table: str
    target_column: str
    artifact_prefix: str
    denominator: str
    pitcher_minimum: int
    pitch_type_minimum: int
    higher_is_better: bool


TARGETS = {
    "whiff": TargetSpec(
        key="whiff",
        label="Whiff",
        source_table="gold.training_pitch_whiff",
        target_column="target_whiff",
        artifact_prefix="whiff",
        denominator="swings",
        pitcher_minimum=100,
        pitch_type_minimum=500,
        higher_is_better=True,
    ),
    "hard_hit": TargetSpec(
        key="hard_hit",
        label="Hard hit allowed",
        source_table="gold.training_pitch_hard_hit",
        target_column="target_hard_hit",
        artifact_prefix="hard_hit",
        denominator="batted-ball events",
        pitcher_minimum=50,
        pitch_type_minimum=200,
        higher_is_better=False,
    ),
}

OUTPUT_COLUMNS = [
    "target_key",
    "target",
    "denominator",
    "model",
    "pitch_id",
    "game_pk",
    "game_date",
    "season",
    "pitcher_id",
    "pitcher_name",
    "pitcher_team",
    "batter_id",
    "pitch_type",
    "pitch_name",
    "pitch_family",
    "count_state",
    "release_speed",
    "predicted_probability",
    "actual_event",
    "actual_minus_expected",
]


def load_manifest(model_dir: Path, spec: TargetSpec) -> dict:
    path = model_dir / f"{spec.artifact_prefix}_model_metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_scoring_frame(
    connection: duckdb.DuckDBPyConnection,
    spec: TargetSpec,
    feature_columns: list[str],
    test_start: str,
    test_end: str,
) -> pd.DataFrame:
    metadata_columns = [
        "pitch_id",
        "game_pk",
        "game_date",
        "season",
        "pitcher_id",
        "pitcher_team",
        "batter_id",
        "pitch_type",
        "pitch_family",
        "count_state",
        "release_speed",
        spec.target_column,
    ]
    selected = list(dict.fromkeys(metadata_columns + feature_columns))
    selected_sql = ", ".join(f"training.{column}" for column in selected)
    query = f"""
        SELECT
            {selected_sql},
            fact.pitcher_name,
            COALESCE(fact.pitch_name, training.pitch_type) AS pitch_name
        FROM {spec.source_table} AS training
        LEFT JOIN silver.fact_pitch AS fact USING (pitch_id)
        WHERE training.game_date BETWEEN ? AND ?
        ORDER BY training.game_date, training.game_pk, training.pitch_id
    """
    return connection.execute(query, [test_start, test_end]).fetchdf()


def score_target(
    connection: duckdb.DuckDBPyConnection,
    model_dir: Path,
    spec: TargetSpec,
    recent_through: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    manifest = load_manifest(model_dir, spec)
    base_model = manifest.get("champion_base_model", manifest["champion"])
    artifact = joblib.load(model_dir / f"{spec.artifact_prefix}_{base_model}.joblib")
    features = artifact["features"]
    split = manifest["split"]
    start, end = split["test_start"], split["test_end"]
    if recent_through is not None:
        # Two 30-day windows support current/previous Fantasy comparisons. Never
        # score validation observations as independent recent monitoring data.
        end = recent_through
        start = max(start, (pd.Timestamp(end) - pd.Timedelta(days=59)).date().isoformat())
    frame = load_scoring_frame(
        connection,
        spec,
        features,
        start,
        end,
    )
    predicted = artifact["pipeline"].predict_proba(frame[features])[:, 1]
    calibration_info = manifest.get("probability_calibration", {})
    if calibration_info.get("accepted"):
        calibrator_path = model_dir / f"{spec.artifact_prefix}_probability_calibrator.joblib"
        calibration_artifact = joblib.load(calibrator_path)
        calibration_method = (
            calibration_artifact.get("method")
            or calibration_info.get("selected_method")
            or calibration_info.get("method")
            or "platt"
        )
        predicted = apply_calibrator(
            calibration_method,
            calibration_artifact["calibrator"],
            predicted,
        )

    scored = frame[
        [
            "pitch_id",
            "game_pk",
            "game_date",
            "season",
            "pitcher_id",
            "pitcher_name",
            "pitcher_team",
            "batter_id",
            "pitch_type",
            "pitch_name",
            "pitch_family",
            "count_state",
            "release_speed",
        ]
    ].copy()
    scored.insert(0, "model", manifest["champion"])
    scored.insert(0, "denominator", spec.denominator)
    scored.insert(0, "target", spec.label)
    scored.insert(0, "target_key", spec.key)
    scored["predicted_probability"] = np.clip(predicted, 1e-6, 1 - 1e-6)
    scored["actual_event"] = frame[spec.target_column].astype(int)
    scored["actual_minus_expected"] = (
        scored["actual_event"] - scored["predicted_probability"]
    )
    scored["pitcher_name"] = scored["pitcher_name"].fillna(
        scored["pitcher_id"].map(lambda value: f"Pitcher {value}")
    )
    scored["pitch_name"] = scored["pitch_name"].fillna(scored["pitch_type"])
    return scored[OUTPUT_COLUMNS], manifest


def most_common_value(values: pd.Series) -> str | None:
    usable = values.dropna().astype(str)
    if usable.empty:
        return None
    return usable.value_counts().index[0]


def leaderboard_rows(
    scored: pd.DataFrame,
    spec: TargetSpec,
    entity_type: str,
    minimum_sample: int,
) -> pd.DataFrame:
    if entity_type == "Pitcher":
        group_columns = ["pitcher_id", "pitcher_name"]
        label_column = "pitcher_name"
    elif entity_type == "Pitch type":
        group_columns = ["pitch_type", "pitch_name"]
        label_column = "pitch_name"
    else:
        raise ValueError(f"Unsupported leaderboard entity: {entity_type}")

    grouped = (
        scored.groupby(group_columns, dropna=False)
        .agg(
            sample_size=("actual_event", "size"),
            predicted_rate=("predicted_probability", "mean"),
            observed_rate=("actual_event", "mean"),
            avg_release_speed=("release_speed", "mean"),
            first_game_date=("game_date", "min"),
            last_game_date=("game_date", "max"),
            pitcher_count=("pitcher_id", "nunique"),
            team=("pitcher_team", most_common_value),
        )
        .reset_index()
    )
    grouped = grouped[grouped["sample_size"] >= minimum_sample].copy()
    overall = float(scored["predicted_probability"].mean())
    grouped["actual_minus_expected_pp"] = (
        grouped["observed_rate"] - grouped["predicted_rate"]
    ) * 100.0
    direction = 1.0 if spec.higher_is_better else -1.0
    grouped["model_edge_pp"] = direction * (
        grouped["predicted_rate"] - overall
    ) * 100.0
    grouped = grouped.sort_values(
        ["model_edge_pp", "sample_size"], ascending=[False, False]
    ).reset_index(drop=True)
    grouped["rank"] = np.arange(1, len(grouped) + 1)
    grouped.insert(0, "entity_label", grouped[label_column])
    grouped.insert(0, "entity_type", entity_type)
    grouped.insert(0, "target", spec.label)
    grouped.insert(0, "target_key", spec.key)
    grouped["denominator"] = spec.denominator
    grouped["minimum_sample"] = minimum_sample
    grouped["overall_predicted_rate"] = overall
    grouped["performance_direction"] = (
        "Higher expected whiff is better"
        if spec.higher_is_better
        else "Lower expected hard-hit allowed is better"
    )
    if entity_type == "Pitcher":
        grouped["pitcher_id"] = grouped["pitcher_id"].astype("Int64")
        pitch_counts = (
            scored.groupby(["pitcher_id", "pitch_name"], dropna=False)
            .size()
            .rename("rows")
            .reset_index()
            .sort_values(["pitcher_id", "rows", "pitch_name"], ascending=[True, False, True])
            .drop_duplicates("pitcher_id")
            .rename(columns={"pitch_name": "primary_pitch"})
        )
        grouped = grouped.merge(
            pitch_counts[["pitcher_id", "primary_pitch"]], on="pitcher_id", how="left"
        )
    else:
        grouped["pitcher_id"] = None
        grouped["primary_pitch"] = grouped["pitch_name"]
        grouped["team"] = None
    return grouped[
        [
            "target_key",
            "target",
            "entity_type",
            "pitcher_id",
            "entity_label",
            "rank",
            "team",
            "primary_pitch",
            "sample_size",
            "denominator",
            "predicted_rate",
            "observed_rate",
            "actual_minus_expected_pp",
            "model_edge_pp",
            "overall_predicted_rate",
            "avg_release_speed",
            "pitcher_count",
            "minimum_sample",
            "performance_direction",
            "first_game_date",
            "last_game_date",
        ]
    ]


def build_leaderboards(scored_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for target_key, scored in scored_frames.items():
        spec = TARGETS[target_key]
        rows.append(
            leaderboard_rows(scored, spec, "Pitcher", spec.pitcher_minimum)
        )
        rows.append(
            leaderboard_rows(scored, spec, "Pitch type", spec.pitch_type_minimum)
        )
    return pd.concat(rows, ignore_index=True)


RUN_VALUE_SOURCE_TABLE = "gold.training_pitch_run_value"
RUN_VALUE_TARGET_COLUMN = "target_run_exp"
RUN_VALUE_PITCHER_MINIMUM = 300
RUN_VALUE_OUTPUT_COLUMNS = [
    "pitch_id",
    "game_pk",
    "game_date",
    "season",
    "pitcher_id",
    "pitcher_name",
    "pitcher_team",
    "pitcher_throws",
    "batter_id",
    "pitch_type",
    "pitch_name",
    "pitch_family",
    "count_state",
    "release_speed",
    "predicted_run_exp_stuff",
    "predicted_run_exp_location",
    "predicted_run_exp_pitching_plus",
    "stuff_plus",
    "location_plus",
    "pitching_plus",
    "actual_run_exp",
]
RUN_VALUE_LEADERBOARD_COLUMNS = [
    "rank",
    "pitcher_id",
    "pitcher_name",
    "team",
    "pitcher_throws",
    "pitches",
    "stuff_plus",
    "location_plus",
    "pitching_plus",
    "expected_run_value_per_100",
    "observed_run_value_per_100",
    "first_game_date",
    "last_game_date",
]


def load_run_value_manifest(model_dir: Path) -> dict:
    path = model_dir / "run_value_model_metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_value_scoring_frame(
    connection: duckdb.DuckDBPyConnection,
    feature_columns: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    metadata_columns = [
        "pitch_id",
        "game_pk",
        "game_date",
        "season",
        "pitcher_id",
        "pitcher_team",
        "pitcher_throws",
        "batter_id",
        "pitch_type",
        "pitch_family",
        "count_state",
        "release_speed",
        RUN_VALUE_TARGET_COLUMN,
    ]
    selected = list(dict.fromkeys(metadata_columns + feature_columns))
    selected_sql = ", ".join(f"training.{column}" for column in selected)
    query = f"""
        SELECT
            {selected_sql},
            fact.pitcher_name,
            COALESCE(fact.pitch_name, training.pitch_type) AS pitch_name
        FROM {RUN_VALUE_SOURCE_TABLE} AS training
        LEFT JOIN silver.fact_pitch AS fact USING (pitch_id)
        WHERE training.game_date BETWEEN ? AND ?
        ORDER BY training.game_date, training.game_pk, training.pitch_id
    """
    return connection.execute(query, [start_date, end_date]).fetchdf()


def score_run_value(
    connection: duckdb.DuckDBPyConnection,
    model_dir: Path,
    recent_through: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Score Stuff+, Location+, and Pitching+ expected run values on test or recent 60d pitches."""
    manifest = load_run_value_manifest(model_dir)
    artifacts = {
        component: joblib.load(model_dir / f"run_value_{component}.joblib")
        for component in RUN_VALUE_COMPONENTS
    }
    union_features = list(
        dict.fromkeys(
            feature
            for component in RUN_VALUE_COMPONENTS
            for feature in artifacts[component]["features"]
        )
    )
    split = manifest["split"]
    start, end = split["test_start"], split["test_end"]
    if recent_through is not None:
        end = recent_through
        start = max(start, (pd.Timestamp(end) - pd.Timedelta(days=59)).date().isoformat())

    frame = load_run_value_scoring_frame(connection, union_features, start, end)
    if frame.empty:
        return pd.DataFrame(columns=RUN_VALUE_OUTPUT_COLUMNS), manifest
    scored = frame[
        [
            "pitch_id",
            "game_pk",
            "game_date",
            "season",
            "pitcher_id",
            "pitcher_name",
            "pitcher_team",
            "pitcher_throws",
            "batter_id",
            "pitch_type",
            "pitch_name",
            "pitch_family",
            "count_state",
            "release_speed",
        ]
    ].copy()

    calibration_block = manifest.get("plus_calibration", {})
    for component in RUN_VALUE_COMPONENTS:
        artifact = artifacts[component]
        features = artifact["features"]
        preds = np.asarray(artifact["pipeline"].predict(frame[features]), dtype=float)
        scored[f"predicted_run_exp_{component}"] = preds
        cal = calibration_block.get(component) or artifact.get("plus_calibration")
        if not cal:
            raise ValueError(f"Missing plus_calibration parameters for run_value_{component}")
        plus_col = f"{component}_plus" if not component.endswith("_plus") else component
        scored[plus_col] = to_plus_index(preds, float(cal["mean"]), float(cal["std"]))

    scored["actual_run_exp"] = frame[RUN_VALUE_TARGET_COLUMN].astype(float)
    scored["pitcher_name"] = scored["pitcher_name"].fillna(
        scored["pitcher_id"].map(lambda value: f"Pitcher {value}")
    )
    scored["pitch_name"] = scored["pitch_name"].fillna(scored["pitch_type"])
    return scored[RUN_VALUE_OUTPUT_COLUMNS], manifest


def build_stuff_location_leaderboard(
    scored: pd.DataFrame,
    minimum_sample: int = RUN_VALUE_PITCHER_MINIMUM,
) -> pd.DataFrame:
    """Build pitcher-keyed Stuff+/Location+/Pitching+ leaderboard (min 300 pitches by default)."""
    if scored.empty:
        return pd.DataFrame(columns=RUN_VALUE_LEADERBOARD_COLUMNS)

    grouped = (
        scored.groupby(["pitcher_id"], dropna=False)
        .agg(
            pitcher_name=("pitcher_name", most_common_value),
            team=("pitcher_team", most_common_value),
            pitcher_throws=("pitcher_throws", most_common_value),
            pitches=("actual_run_exp", "size"),
            stuff_plus=("stuff_plus", "mean"),
            location_plus=("location_plus", "mean"),
            pitching_plus=("pitching_plus", "mean"),
            mean_expected_run_exp=("predicted_run_exp_pitching_plus", "mean"),
            mean_observed_run_exp=("actual_run_exp", "mean"),
            first_game_date=("game_date", "min"),
            last_game_date=("game_date", "max"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["pitches"] >= minimum_sample].copy()
    if grouped.empty:
        return pd.DataFrame(columns=RUN_VALUE_LEADERBOARD_COLUMNS)

    grouped["expected_run_value_per_100"] = grouped["mean_expected_run_exp"] * 100.0
    grouped["observed_run_value_per_100"] = grouped["mean_observed_run_exp"] * 100.0
    grouped = grouped.sort_values(
        ["pitching_plus", "pitches", "pitcher_id"], ascending=[False, False, True]
    ).reset_index(drop=True)
    grouped["rank"] = np.arange(1, len(grouped) + 1)
    grouped["pitcher_id"] = grouped["pitcher_id"].astype("Int64")
    return grouped[RUN_VALUE_LEADERBOARD_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score untouched-test pitches with the validation-selected champion models."
    )
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument("--recent-only", action="store_true", help="Reuse the frozen model release and benchmark; refresh recent scores only.")
    parser.add_argument(
        "--target", choices=["all", *TARGETS, "run_value"], default="all",
        help="Target to score; defaults to whiff, hard-hit, and run-value models.",
    )
    args = parser.parse_args()
    if args.recent_only and args.target != "all":
        parser.error("--recent-only requires --target all")

    config = load_config(args.config)
    database_path = project_path(config["paths"]["database"])
    outputs_dir = project_path(config["paths"]["outputs_dir"])
    model_dir = outputs_dir / "models"
    prediction_dir = outputs_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    requested = (
        list(TARGETS)
        if args.target == "all"
        else ([] if args.target == "run_value" else [args.target])
    )
    run_value_available = (model_dir / "run_value_model_metrics.json").is_file()
    score_rv = args.target == "run_value" or (args.target == "all" and run_value_available)
    release = None
    if args.recent_only:
        from src.model_release import verify_release
        release = verify_release(config)

    connection = duckdb.connect(str(database_path), read_only=True)
    try:
        scored_frames = {} if args.recent_only else {
            target_key: score_target(connection, model_dir, TARGETS[target_key])[0]
            for target_key in requested
        }
        data_through = str(connection.execute("SELECT MAX(game_date) FROM silver.fact_pitch").fetchone()[0])
        recent_frames = {
            key: score_target(connection, model_dir, TARGETS[key], recent_through=data_through)[0]
            for key in requested
        }
        run_value_test = None
        run_value_recent = None
        if score_rv:
            if not args.recent_only:
                run_value_test, _ = score_run_value(connection, model_dir)
            run_value_recent, _ = score_run_value(
                connection, model_dir, recent_through=data_through
            )
    finally:
        connection.close()

    for target_key, scored in scored_frames.items():
        scored.to_parquet(
            prediction_dir / f"{target_key}_test_predictions.parquet", index=False
        )
    for target_key in requested:
        recent_frames[target_key].to_parquet(
            prediction_dir / f"{target_key}_recent_predictions.parquet", index=False
        )

    stuff_location_leaderboard = None
    if run_value_test is not None:
        run_value_test.to_parquet(
            prediction_dir / "run_value_test_predictions.parquet", index=False
        )
        stuff_location_leaderboard = build_stuff_location_leaderboard(run_value_test)
        stuff_location_leaderboard.to_csv(
            prediction_dir / "stuff_location_leaderboard.csv", index=False
        )
    if run_value_recent is not None:
        run_value_recent.to_parquet(
            prediction_dir / "run_value_recent_predictions.parquet", index=False
        )

    if args.recent_only or not scored_frames:
        leaderboards = None
    elif set(scored_frames) == set(TARGETS):
        leaderboards = build_leaderboards(scored_frames)
        leaderboards.to_csv(prediction_dir / "model_leaderboards.csv", index=False)
    else:
        leaderboards = pd.concat(
            [
                leaderboard_rows(
                    scored_frames[key], TARGETS[key], "Pitcher", TARGETS[key].pitcher_minimum
                )
                for key in requested
            ],
            ignore_index=True,
        )

    recent_row_counts = {key: len(frame) for key, frame in recent_frames.items()}
    if run_value_recent is not None:
        recent_row_counts["run_value"] = int(len(run_value_recent))

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "untouched chronological test windows",
        "recent_monitoring": {
            "scope": "post-release scores for the latest 60 calendar days, after validation only; separate from benchmark metrics",
            "data_through": data_through,
            "rows": recent_row_counts,
        },
        "targets": release["benchmark_targets"] if release else {
            key: {
                "rows": int(len(scored)),
                "start": scored["game_date"].min().date().isoformat(),
                "end": scored["game_date"].max().date().isoformat(),
                "model": scored["model"].iloc[0],
                "denominator": TARGETS[key].denominator,
            }
            for key, scored in scored_frames.items()
        },
        "run_value": (
            release.get("benchmark_run_value")
            if release
            else (
                {
                    "test_rows": int(len(run_value_test)),
                    "start": run_value_test["game_date"].min().date().isoformat()
                    if not run_value_test.empty
                    else None,
                    "end": run_value_test["game_date"].max().date().isoformat()
                    if not run_value_test.empty
                    else None,
                    "leaderboard_rows": int(len(stuff_location_leaderboard))
                    if stuff_location_leaderboard is not None
                    else 0,
                }
                if run_value_test is not None
                else None
            )
        ),
        "leaderboard_rows": release["leaderboard_rows"]
        if release
        else (int(len(leaderboards)) if leaderboards is not None else 0),
        "workflow": "daily" if args.recent_only else "retrain",
        "model_training_dataset": release["dataset"] if release else None,
    }
    (prediction_dir / "prediction_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    details = ", ".join(
        f"{key}={count:,}" for key, count in recent_row_counts.items()
    )
    print(f"Recent scored pitches: {details}; benchmark leaderboard rows={manifest['leaderboard_rows']:,}")
    print(f"Artifacts: {prediction_dir}")


if __name__ == "__main__":
    from src.artifact_lineage import run_versioned
    run_versioned("score_pitch_models", main)
