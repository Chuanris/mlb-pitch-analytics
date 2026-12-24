from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "notebooks" / "02_whiff_model_evaluation.ipynb"
DEFAULT_METRICS_CANDIDATES = (
    PROJECT_ROOT / "outputs" / "models" / "whiff_model_metrics.json",
    PROJECT_ROOT / "evidence" / "ds-evaluation" / "whiff_model_metrics.json",
    PROJECT_ROOT / "evidence" / "ds-evaluation" / "model_evaluation_summary.json",
)


def _extract_target_manifest(payload: dict[str, Any], target_key: str) -> dict[str, Any]:
    if "metrics" in payload and "champion" in payload:
        return payload
    if target_key in payload and isinstance(payload[target_key], dict):
        return payload[target_key]
    targets = payload.get("targets")
    if isinstance(targets, dict) and isinstance(targets.get(target_key), dict):
        return targets[target_key]
    return payload


def load_whiff_manifest(metrics_json: str | Path | None = None) -> dict[str, Any]:
    if metrics_json is not None:
        candidate = Path(metrics_json)
        if not candidate.is_absolute() and not candidate.exists():
            candidate = PROJECT_ROOT / candidate
        if not candidate.is_file():
            raise FileNotFoundError(f"Whiff metrics manifest not found: {candidate}")
        return _extract_target_manifest(
            json.loads(candidate.read_text(encoding="utf-8")), "whiff"
        )

    for candidate in DEFAULT_METRICS_CANDIDATES:
        if candidate.is_file():
            return _extract_target_manifest(
                json.loads(candidate.read_text(encoding="utf-8")), "whiff"
            )

    searched = ", ".join(str(path) for path in DEFAULT_METRICS_CANDIDATES)
    raise FileNotFoundError(
        f"Could not find a whiff model metrics manifest in default locations: {searched}"
    )


def _feature_family_summary(
    base_model: str, manifest: dict[str, Any] | None = None
) -> tuple[list[str], list[str]]:
    tokens = base_model.lower()
    effective = tokens
    if "physics" in tokens or "eb_rolling" in tokens:
        ref_model = (
            (manifest or {}).get("physics_ablation", {}).get("reference_model")
            or "hist_gradient_boosting_rolling_form_pitch_type_matchup"
        )
        effective = f"{tokens} {str(ref_model).lower()}"
    checks = (
        ("pitch-type history", "pitch_type" in effective),
        ("pitcher-batter matchup history", "matchup" in effective),
        ("14-day recent form", "recent" in effective),
        ("weather context", "weather" in effective),
        ("pitch-physics features", "physics" in effective or "stuff" in effective),
        ("Empirical Bayes rolling shrinkage", "eb_rolling" in effective),
    )
    included = [label for label, present in checks if present]
    excluded = [label for label, present in checks if not present]
    return included, excluded


def _compute_improvement_pct(manifest: dict[str, Any], baseline_ll: float, champ_ll: float) -> float:
    stored = manifest.get("champion_test_log_loss_improvement_pct_vs_baseline")
    if stored is not None:
        return float(stored)
    if baseline_ll == 0:
        return 0.0
    return 100.0 * (baseline_ll - champ_ll) / baseline_ll


def render_whiff_tldr(manifest: dict[str, Any]) -> str:
    champion = str(manifest["champion"])
    base_model = str(manifest.get("champion_base_model", champion))
    metrics = manifest["metrics"]
    champ_test = metrics[champion]["test"]
    base_test = metrics.get(base_model, {}).get("test", champ_test)
    baseline_test = metrics["smoothed_group_baseline"]["test"]

    split = manifest.get("split", {})
    test_start = split.get("test_start", "unknown")
    test_end = split.get("test_end", "unknown")

    champ_ll = float(champ_test["log_loss"])
    base_ll = float(base_test["log_loss"])
    baseline_ll = float(baseline_test["log_loss"])
    improvement_pct = _compute_improvement_pct(manifest, baseline_ll, champ_ll)
    champ_auc = float(champ_test["roc_auc"])
    champ_ece = float(champ_test["expected_calibration_error"])
    base_ece = float(base_test["expected_calibration_error"])

    calibration = manifest.get("probability_calibration", {})
    cal_accepted = bool(calibration.get("accepted", False))
    cal_method = str(
        calibration.get("selected_method")
        or calibration.get("method")
        or ("platt" if cal_accepted else "none")
    )

    if cal_accepted and champion != base_model:
        calibration_sentence = (
            f"Validation-selected **{cal_method}** calibration was accepted, moving "
            f"untouched-test log loss from **{base_ll:.5f}** to **{champ_ll:.5f}** and "
            f"expected calibration error (ECE) from **{base_ece:.4f}** to **{champ_ece:.4f}** "
            f"(ROC-AUC **{champ_auc:.4f}**)."
        )
    else:
        calibration_sentence = (
            f"Probability calibration was not accepted on validation (`method={cal_method}`), "
            f"so uncalibrated `{base_model}` remains champion with ECE **{champ_ece:.4f}** "
            f"and ROC-AUC **{champ_auc:.4f}**."
        )

    included, excluded = _feature_family_summary(base_model, manifest)
    included_text = ", ".join(included) if included else "base tracking and rolling-form features"
    excluded_text = ", ".join(excluded) if excluded else "none of the evaluated optional families"
    feature_sentence = (
        f"Through the chronological validation gate, the champion base model `{base_model}` "
        f"includes {included_text} and excludes {excluded_text}."
    )

    return (
        "# MLB Whiff Probability Model Audit\n\n"
        "## TL;DR\n\n"
        f"The current whiff champion is **`{champion}`** (base model: `{base_model}`). "
        f"On the untouched `{test_start}` through `{test_end}` test period, its log loss is "
        f"**{champ_ll:.5f}** versus **{baseline_ll:.5f}** for `smoothed_group_baseline`, "
        f"a **{improvement_pct:.1f}%** improvement. {calibration_sentence}\n\n"
        f"{feature_sentence}\n\n"
        "This is a post-release pitch-quality model: it estimates `P(whiff | swing)` after "
        "the pitch has been tracked. It is not a pre-pitch forecast and does not predict "
        "game winners."
    )


def render_whiff_context(manifest: dict[str, Any]) -> str:
    split = manifest.get("split", {})
    train_end = split.get("train_end", "unknown")
    val_start = split.get("validation_start", "unknown")
    val_end = split.get("validation_end", "unknown")
    test_start = split.get("test_start", "unknown")
    test_end = split.get("test_end", "unknown")

    return (
        "## Context and Methods\n\n"
        "The source is `gold.training_pitch_whiff` in\n"
        "`database/mlb_pitch_analytics.duckdb`. The mart contains one row per recorded\n"
        "swing and excludes same-pitch result text, batted-ball outcomes, run-expectancy\n"
        "changes, post-pitch scores, and future rest fields.\n\n"
        "### Key assumptions\n\n"
        f"- Training uses completed regular-season games through `{train_end}`.\n"
        f"- `{val_start}` through `{val_end}` is chronological validation; "
        f"`{test_start}` through `{test_end}` is the untouched chronological test.\n"
        "- The first 70% of validation fits candidate probability calibrators (Platt, "
        "Beta, isotonic) and the final 30% is the acceptance check. After acceptance, "
        "the winner refits on all validation rows before one untouched test evaluation.\n"
        "- Current-pitch velocity, movement, release, and location are valid only because\n"
        "  the prediction horizon is post-release pitch quality.\n"
        "- Rolling history is frozen at the start of each player-game. No current-game\n"
        "  event is included in its own form features.\n"
        "- Candidate feature sets (rolling form, 14-day form, pitch-type history,\n"
        "  pitcher-batter matchup history, weather, and pitch physics) must win\n"
        "  chronological validation to enter the champion.\n"
        "- `tracking_regime` identifies the 2026 Statcast/ABS alignment change.\n\n"
        "Field definitions: [Baseball Savant CSV documentation](https://baseballsavant.mlb.com/csv-docs)."
    )


def render_whiff_takeaways(manifest: dict[str, Any]) -> str:
    champion = str(manifest["champion"])
    base_model = str(manifest.get("champion_base_model", champion))
    metrics = manifest["metrics"]
    champ_test = metrics[champion]["test"]
    base_test = metrics.get(base_model, {}).get("test", champ_test)
    baseline_test = metrics["smoothed_group_baseline"]["test"]

    champ_ll = float(champ_test["log_loss"])
    base_ll = float(base_test["log_loss"])
    baseline_ll = float(baseline_test["log_loss"])
    improvement_pct = _compute_improvement_pct(manifest, baseline_ll, champ_ll)
    champ_ece = float(champ_test["expected_calibration_error"])
    base_ece = float(base_test["expected_calibration_error"])
    champ_auc = float(champ_test["roc_auc"])

    calibration = manifest.get("probability_calibration", {})
    cal_accepted = bool(calibration.get("accepted", False))
    cal_method = str(
        calibration.get("selected_method")
        or calibration.get("method")
        or ("platt" if cal_accepted else "none")
    )
    included, excluded = _feature_family_summary(base_model, manifest)

    bullets = [
        f"- `{base_model}` won chronological validation and produced the final champion "
        f"`{champion}` (test log loss **{champ_ll:.5f}**, **{improvement_pct:.1f}%** better "
        f"than `smoothed_group_baseline` at **{baseline_ll:.5f}**, ROC-AUC **{champ_auc:.4f}**)."
    ]
    if cal_accepted and champion != base_model:
        bullets.append(
            f"- Validation-selected `{cal_method}` calibration was accepted and shifted "
            f"untouched-test log loss from **{base_ll:.5f}** to **{champ_ll:.5f}** and ECE "
            f"from **{base_ece:.4f}** to **{champ_ece:.4f}**."
        )
    else:
        bullets.append(
            f"- Probability calibration did not pass the validation acceptance gate "
            f"(`method={cal_method}`), so the uncalibrated `{base_model}` probabilities "
            f"remain in production (test ECE **{champ_ece:.4f}**)."
        )
    if included:
        bullets.append(f"- Validated optional feature families in the champion: {', '.join(included)}.")
    if excluded:
        bullets.append(
            f"- Candidate feature families kept outside the champion scorer: {', '.join(excluded)}."
        )

    boot = manifest.get("test_bootstrap_vs_baseline")
    if isinstance(boot, dict) and "diff" in boot and "ci_low" in boot and "ci_high" in boot:
        bullets.append(
            f"- Game-clustered paired bootstrap vs. baseline: log-loss delta "
            f"**{float(boot['diff']):+.5f}** (95% CI `[{float(boot['ci_low']):+.5f}, {float(boot['ci_high']):+.5f}]`)."
        )

    bullets.append(
        "- Dashboard fantasy rankings use the champion expected-whiff output as one "
        "skill component; they are not projected fantasy points."
    )
    return "## Takeaways\n\n" + "\n".join(bullets)


def build_whiff_notebook(manifest: dict[str, Any]) -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3"}
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(render_whiff_tldr(manifest)),
        nbf.v4.new_markdown_cell(render_whiff_context(manifest)),
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json

import duckdb
import matplotlib.pyplot as plt
import pandas as pd

project_root = Path.cwd()
if not (project_root / "database" / "mlb_pitch_analytics.duckdb").exists():
    project_root = Path.cwd().parent

database_path = project_root / "database" / "mlb_pitch_analytics.duckdb"
model_dir = project_root / "outputs" / "models"
database_path, model_dir"""
        ),
        nbf.v4.new_markdown_cell("## Data"),
        nbf.v4.new_code_cell(
            """connection = duckdb.connect(str(database_path), read_only=True)
profile = connection.execute(
    '''
    SELECT
        season,
        COUNT(*) AS swing_rows,
        SUM(target_whiff) AS whiffs,
        AVG(target_whiff) AS whiff_rate,
        COUNT(temperature_f)::DOUBLE / COUNT(*) AS temperature_coverage,
        COUNT(wind_speed_mph)::DOUBLE / COUNT(*) AS wind_coverage,
        MIN(game_date) AS first_date,
        MAX(game_date) AS last_date
    FROM gold.training_pitch_whiff
    GROUP BY season
    ORDER BY season
    '''
).fetchdf()
connection.close()
profile"""
        ),
        nbf.v4.new_markdown_cell(
            """## Results

The cells below read the checked-in artifacts produced by
`python -m src.train_whiff_model`. Training is intentionally not rerun during
notebook rendering, so the audit remains fast and does not overwrite reviewed
model files."""
        ),
        nbf.v4.new_code_cell(
            """manifest = json.loads((model_dir / "whiff_model_metrics.json").read_text(encoding="utf-8"))
metric_rows = []
for model_name, split_metrics in manifest["metrics"].items():
    for split_name, values in split_metrics.items():
        metric_rows.append({"model": model_name, "split": split_name, **values})
metrics = pd.DataFrame(metric_rows)
metrics[[
    "model", "split", "rows", "log_loss", "brier_score", "roc_auc",
    "average_precision", "expected_calibration_error"
]].sort_values(["split", "log_loss"])"""
        ),
        nbf.v4.new_code_cell(
            """test_metrics = metrics[metrics["split"] == "test"].sort_values("log_loss")
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
axes[0].barh(test_metrics["model"], test_metrics["log_loss"], color="#1261A0")
axes[0].set_title("Untouched 2026 test: log loss")
axes[0].set_xlabel("Lower is better")
axes[1].barh(test_metrics["model"], test_metrics["roc_auc"], color="#F28C28")
axes[1].set_title("Untouched 2026 test: ROC-AUC")
axes[1].set_xlabel("Higher is better")
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_code_cell(
            """monthly = pd.read_csv(model_dir / "whiff_model_monthly.csv")
champion = manifest["champion"]
champion_monthly = monthly[monthly["model"] == champion].copy()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(champion_monthly["month"], champion_monthly["observed_whiff_rate"], marker="o", label="Observed")
ax.plot(champion_monthly["month"], champion_monthly["predicted_whiff_rate"], marker="o", label="Predicted")
ax.set_title("Champion model: observed vs predicted whiff rate")
ax.set_ylabel("Whiff rate")
ax.tick_params(axis="x", rotation=45)
ax.legend()
plt.tight_layout()
plt.show()
champion_monthly"""
        ),
        nbf.v4.new_markdown_cell(render_whiff_takeaways(manifest)),
    ]
    return notebook


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build the whiff model audit notebook dynamically from model metrics JSON."
    )
    parser.add_argument(
        "--metrics-json",
        default=None,
        help=(
            "Path to whiff_model_metrics.json (defaults to outputs/models/whiff_model_metrics.json "
            "with fallback to evidence/ds-evaluation/)."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_PATH),
        help="Destination path for the generated .ipynb notebook.",
    )
    args = parser.parse_args(argv)

    manifest = load_whiff_manifest(args.metrics_json)
    notebook = build_whiff_notebook(manifest)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(nbf.writes(notebook), encoding="utf-8")
    print(f"Notebook written: {output_path}")


if __name__ == "__main__":
    main()
