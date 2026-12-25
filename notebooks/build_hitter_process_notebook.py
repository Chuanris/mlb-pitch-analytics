from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "notebooks" / "05_hitter_process_evaluation.ipynb"
DEFAULT_EVIDENCE_DIR = PROJECT_ROOT / "evidence" / "ds-evaluation"


def _normalize_eb_rows(hitter_eb_eval: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(hitter_eb_eval, dict):
        cats = hitter_eb_eval.get("categories")
        if isinstance(cats, list):
            return cats
        return []
    return list(hitter_eb_eval)


def load_hitter_process_evidence(
    *,
    evidence_dir: str | Path | None = None,
    summary_json: str | Path | None = None,
    eb_json: str | Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    base_dir = Path(evidence_dir) if evidence_dir is not None else DEFAULT_EVIDENCE_DIR
    if not base_dir.is_absolute():
        base_dir = PROJECT_ROOT / base_dir

    summary_path = Path(summary_json) if summary_json is not None else (base_dir / "hitter_process_summary.json")
    if not summary_path.is_absolute() and not summary_path.exists():
        summary_path = PROJECT_ROOT / summary_path
    if not summary_path.is_file():
        raise FileNotFoundError(f"Hitter process summary JSON not found: {summary_path}")

    eb_path = Path(eb_json) if eb_json is not None else (base_dir / "hitter_eb_validation.json")
    if not eb_path.is_absolute() and not eb_path.exists():
        eb_path = PROJECT_ROOT / eb_path
    if not eb_path.is_file():
        raise FileNotFoundError(f"Hitter EB validation JSON not found: {eb_path}")

    hitter_manifest = json.loads(summary_path.read_text(encoding="utf-8"))
    eb_payload = json.loads(eb_path.read_text(encoding="utf-8"))
    eb_rows = _normalize_eb_rows(eb_payload)
    leaderboard_top = list(hitter_manifest.get("leaderboard_top25") or [])
    return hitter_manifest, eb_rows, leaderboard_top


def _fmt_boot(boot: dict[str, Any] | None, *, decimals: int = 4) -> str:
    if not isinstance(boot, dict) or boot.get("diff") is None:
        return "N/A"
    diff = float(boot["diff"])
    ci_lo = float(boot["ci_low"])
    ci_hi = float(boot["ci_high"])
    pval = float(boot["p_value"])
    sig = "significant" if boot.get("is_significant") else "not significant"
    return (
        f"**{diff:+.{decimals}f}** "
        f"(95% CI `[{ci_lo:+.{decimals}f}, {ci_hi:+.{decimals}f}]`, p={pval:.4f}, {sig})"
    )


def render_hitter_process_tldr(
    hitter_manifest: dict[str, Any],
    hitter_eb_eval: list[dict[str, Any]],
    leaderboard_top: list[dict[str, Any]],
) -> str:
    split = hitter_manifest.get("split", {})
    decision = hitter_manifest["decision"]
    contact = hitter_manifest["contact_ablation"]
    power = hitter_manifest["power_ablation"]
    hr = hitter_manifest["hr_ablation"]
    weights = hitter_manifest.get("process_plus_weights", {})
    cross = hitter_manifest.get("cross_season_validation", {})

    swing_test = decision["swing_prob"]["test"]
    v_swing_test = decision["v_swing"]["test"]
    v_take_test = decision["v_take"]["test"]

    c_steps = contact["steps"]
    c_champ = contact["champion_step"]
    c_champ_test = c_steps[c_champ]["test"]
    c_hist_test = c_steps.get("contact_with_history", c_steps[c_champ])["test"]
    c_bt_boot = (contact.get("test_bootstraps") or {}).get("bat_tracking_vs_history_log_loss")

    p_steps = power["steps"]
    p_champ = power["champion_step"]
    p_scoring = power.get("scoring_step", p_champ)
    p_champ_test = p_steps[p_champ]["test"]
    p_scoring_test = p_steps.get(p_scoring, p_steps[p_champ])["test"]
    p_bt_boot = (power.get("test_bootstraps") or {}).get("bat_tracking_vs_pitch_and_history_rmse")
    p_pa_boot = (power.get("test_bootstraps") or {}).get("pull_air_vs_bat_tracking_rmse")
    p_parsimony = power.get("parsimony_selection") or {}
    p_val_vs = p_parsimony.get("best_unconstrained_vs_champion")

    hr_steps = hr["steps"]
    hr_champ = hr["champion_step"]
    hr_champ_test = hr_steps[hr_champ]["test"]
    hr_bt_boot = (hr.get("test_bootstraps") or {}).get("bat_tracking_vs_pitch_and_history_log_loss")
    hr_pa_boot = (hr.get("test_bootstraps") or {}).get("pull_air_vs_bat_tracking_log_loss")

    w_dec = float(weights.get("decision_plus", 0.0))
    w_con = float(weights.get("contact_plus", 0.0))
    w_pow = float(weights.get("power_plus", 0.0))

    woba_val = cross.get("woba_2026_test", {})
    woba_preds = woba_val.get("predictors", {})
    woba_proc = woba_preds.get("process_plus_2025", {})
    woba_obs = woba_preds.get("observed_2025_woba", {})
    woba_boot = (woba_val.get("bootstraps_spearman") or {}).get("process_plus_vs_observed_woba")

    hr_val = cross.get("hr_per_pa_2026_test", {})
    hr_preds = hr_val.get("predictors", {})
    hr_pow = hr_preds.get("power_plus_2025", {})
    hr_obs = hr_preds.get("observed_2025_hr_per_pa", {})
    hr_bat = hr_preds.get("avg_bat_speed_2025", {})
    hr_boot = (hr_val.get("bootstraps_spearman") or {}).get("power_plus_vs_observed_hr_per_pa")

    eb_rows = _normalize_eb_rows(hitter_eb_eval)
    cond_cats = [r["metric"] for r in eb_rows if r.get("selected_method") == "eb_conditional"]
    league_cats = [r["metric"] for r in eb_rows if r.get("selected_method") == "eb_league"]
    naive_cats = [r["metric"] for r in eb_rows if r.get("selected_method") == "naive_season"]

    top_batter_line = "N/A"
    if leaderboard_top:
        top = leaderboard_top[0]
        top_batter_line = (
            f"**{top['batter_name']}** ({top.get('team', 'N/A')}): "
            f"Process+ **{float(top['process_plus']):.1f}** "
            f"(Decision+ {float(top['decision_plus']):.1f}, "
            f"Contact+ {float(top['contact_plus']):.1f}, "
            f"Power+ {float(top['power_plus']):.1f})"
        )

    if p_champ != p_scoring:
        power_step_note = (
            f"Validation parsimony selected **`{p_champ}`** (override=`{p_parsimony.get('parsimony_override')}`, "
            f"validation Pull-Air delta {_fmt_boot(p_val_vs, decimals=5)}), while **`{p_scoring}`** is retained "
            f"as `scoring_step` (untouched-test RMSE **{float(p_champ_test['rmse']):.4f}** vs "
            f"**{float(p_scoring_test['rmse']):.4f}**, test Pull-Air delta {_fmt_boot(p_pa_boot, decimals=5)})."
        )
    else:
        power_step_note = (
            f"Selected **`{p_champ}`** (untouched-test RMSE **{float(p_champ_test['rmse']):.4f}**, "
            f"test Pull-Air delta {_fmt_boot(p_pa_boot, decimals=5)})."
        )

    return (
        "# MLB Hitter Process+ (SEAGER Decision+, Contact+, Power+) & 3-Way Conditional EB Evaluation\n\n"
        "## TL;DR\n\n"
        f"This audit notebook evaluates the chronological hitter process stack (**Train:** "
        f"`{split.get('train_start', 'N/A')}` to `{split.get('train_end', 'N/A')}`, "
        f"`{int(split.get('train_rows', 0)):,}` pitches; **Validation:** "
        f"`{split.get('validation_start', 'N/A')}` to `{split.get('validation_end', 'N/A')}`, "
        f"`{int(split.get('validation_rows', 0)):,}` pitches; **Untouched Test:** "
        f"`{split.get('test_start', 'N/A')}` to `{split.get('test_end', 'N/A')}`, "
        f"`{int(split.get('test_rows', 0)):,}` pitches) and 3-way OOPSY Conditional EB hitter projections.\n\n"
        f"- **SEAGER `Decision+` Submodels (Untouched Test):** `swing_prob` ({decision['swing_prob']['selected_model_family']}) "
        f"log loss **{float(swing_test['log_loss']):.5f}**, ROC-AUC **{float(swing_test['roc_auc']):.4f}**; "
        f"`v_swing` ({decision['v_swing']['selected_model_family']}) RMSE **{float(v_swing_test['rmse']):.4f}** "
        f"(R² **{float(v_swing_test['r2']):.4f}**); `v_take` ({decision['v_take']['selected_model_family']}) "
        f"RMSE **{float(v_take_test['rmse']):.4f}** (R² **{float(v_take_test['r2']):.4f}**).\n"
        f"- **`Contact+` Bat Tracking Ablation:** Champion **`{c_champ}`** achieved untouched-test log loss "
        f"**{float(c_champ_test['log_loss']):.4f}** (ROC-AUC **{float(c_champ_test['roc_auc']):.4f}**) vs "
        f"**{float(c_hist_test['log_loss']):.4f}** without Bat Tracking — cluster-bootstrap delta "
        f"{_fmt_boot(c_bt_boot, decimals=4)}.\n"
        f"- **Zero-Leakage `Power+` (`xwOBAcon`) Ablation:** Bat Tracking lift on untouched test is "
        f"{_fmt_boot(p_bt_boot, decimals=4)}. {power_step_note}\n"
        f"- **Zero-Leakage `HR` Ablation:** Champion **`{hr_champ}`** achieved untouched-test log loss "
        f"**{float(hr_champ_test['log_loss']):.4f}** (ROC-AUC **{float(hr_champ_test['roc_auc']):.4f}**). "
        f"Bat Tracking lift is {_fmt_boot(hr_bt_boot, decimals=4)}, whereas prior Pull-Air history is null on "
        f"untouched test: {_fmt_boot(hr_pa_boot, decimals=5)}.\n"
        f"- **`Process+` Composite Weights (2025 H1→H2 Positive Ridge, n={weights.get('h1_h2_batters', 'N/A')}):** "
        f"Decision+ **{w_dec:.1%}**, Contact+ **{w_con:.1%}**, Power+ **{w_pow:.1%}**.\n"
        f"- **Cross-Season Validation (2025→2026 Untouched Test, n={cross.get('n_batters', 'N/A')}, min PA={cross.get('qualification_min_pa', 'N/A')}):**\n"
        f"  - Future wOBA: `process_plus_2025` Spearman ρ **{float(woba_proc.get('spearman_rho', 0.0)):.4f}** vs "
        f"`observed_2025_woba` ρ **{float(woba_obs.get('spearman_rho', 0.0)):.4f}** "
        f"(bootstrap Δ {_fmt_boot(woba_boot, decimals=4)}).\n"
        f"  - Future HR/PA: `power_plus_2025` Spearman ρ **{float(hr_pow.get('spearman_rho', 0.0)):.4f}** vs "
        f"`observed_2025_hr_per_pa` ρ **{float(hr_obs.get('spearman_rho', 0.0)):.4f}** "
        f"(bootstrap Δ {_fmt_boot(hr_boot, decimals=4)}; `avg_bat_speed_2025` ρ **{float(hr_bat.get('spearman_rho', 0.0)):.4f}**).\n"
        f"- **3-Way OOPSY Conditional EB Projection Validation:** "
        f"`eb_conditional` selected for **{', '.join(cond_cats) if cond_cats else 'none'}**; "
        f"`eb_league` selected for **{', '.join(league_cats) if league_cats else 'none'}**; "
        f"`naive_season` retained (rejecting EB) for **{', '.join(naive_cats) if naive_cats else 'none'}**.\n"
        f"- **Top Qualified Batter ({hitter_manifest.get('leaderboard_window', 'N/A')}):** {top_batter_line}."
    )


def render_hitter_process_takeaways(
    hitter_manifest: dict[str, Any],
    hitter_eb_eval: list[dict[str, Any]],
) -> str:
    power = hitter_manifest["power_ablation"]
    hr = hitter_manifest["hr_ablation"]
    eb_rows = _normalize_eb_rows(hitter_eb_eval)
    naive_cats = [r["metric"] for r in eb_rows if r.get("selected_method") == "naive_season"]
    hr_pa_boot = (hr.get("test_bootstraps") or {}).get("pull_air_vs_bat_tracking_log_loss")

    bullets = [
        "- **Bat Tracking drives the real lift:** Across `Contact+`, `Power+`, and `HR`, Statcast Bat Tracking "
        "(`bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`, `fast_swing_flag`) "
        "delivers large, statistically significant improvements on the untouched 2026 test window.",
        f"- **Parsimony vs. Scoring Transparency (`Power+`):** Validation parsimony selects "
        f"`{power['champion_step']}` while `{power.get('scoring_step', power['champion_step'])}` is recorded as "
        f"`scoring_step`; both are tracked explicitly in `evidence/ds-evaluation/hitter_process_summary.json`.",
        f"- **Honest Null on `HR` Pull-Air History:** Adding lagged Pull-Air / Squared-Up rates to `HR` on top of "
        f"Bat Tracking yields {_fmt_boot(hr_pa_boot, decimals=5)} on untouched test — indistinguishable from zero.",
        "- **Cross-Season Realism:** `Process+` matches observed 2025 wOBA in predicting 2026 untouched-test wOBA "
        "without claiming an unsupported beat, and `Power+` matches observed 2025 HR/PA while raw `avg_bat_speed` "
        "remains the strongest single-metric HR/PA predictor.",
        f"- **3-Way Conditional EB Discipline:** Category-specific validation guards prevent blind shrinkage — "
        f"`{', '.join(naive_cats) if naive_cats else 'none'}` explicitly rejects both league EB and conditional EB "
        f"when naive season rates have lower out-of-sample MAE.",
        "- **Reproducibility:** Every code cell in this notebook reads exclusively from committed "
        "`evidence/ds-evaluation/hitter_process_summary.json` and `evidence/ds-evaluation/hitter_eb_validation.json`, "
        "so it executes cleanly on a fresh clone with no local database or `outputs/` artifacts required.",
    ]
    return "## Takeaways & Limitations\n\n" + "\n".join(bullets)


def build_notebook(
    hitter_manifest: dict[str, Any],
    hitter_eb_eval: list[dict[str, Any]] | dict[str, Any],
    leaderboard_top: list[dict[str, Any]],
) -> nbf.NotebookNode:
    eb_rows = _normalize_eb_rows(hitter_eb_eval)
    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3"}
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(
            render_hitter_process_tldr(hitter_manifest, eb_rows, leaderboard_top)
        ),
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

project_root = Path.cwd()
if not (project_root / "evidence" / "ds-evaluation").is_dir():
    project_root = Path.cwd().parent

evidence_dir = project_root / "evidence" / "ds-evaluation"
summary_path = evidence_dir / "hitter_process_summary.json"
eb_path = evidence_dir / "hitter_eb_validation.json"

hitter_summary = json.loads(summary_path.read_text(encoding="utf-8"))
eb_validation = json.loads(eb_path.read_text(encoding="utf-8"))

print("Loaded:", summary_path.name, "| schema:", hitter_summary["schema_version"])
print("Loaded:", eb_path.name, "| method:", eb_validation["method"])
hitter_summary["split"]"""
        ),
        nbf.v4.new_markdown_cell(
            "## 1. SEAGER Decision+ Submodels & Contact+ Bat Tracking Ablation"
        ),
        nbf.v4.new_code_cell(
            """decision = hitter_summary["decision"]
decision_rows = []
for sub_name in ("swing_prob", "v_swing", "v_take"):
    blk = decision[sub_name]
    t = blk["test"]
    decision_rows.append(
        {
            "submodel": sub_name,
            "family": blk["selected_model_family"],
            "test_rows": t["rows"],
            "primary_metric": "log_loss" if "log_loss" in t else "rmse",
            "primary_value": t.get("log_loss", t.get("rmse")),
            "secondary_metric": "roc_auc" if "roc_auc" in t else "r2",
            "secondary_value": t.get("roc_auc", t.get("r2")),
        }
    )
decision_df = pd.DataFrame(decision_rows)

contact_steps = hitter_summary["contact_ablation"]["steps"]
contact_df = pd.DataFrame(
    [
        {
            "step": name,
            "family": blk["selected_model_family"],
            "val_log_loss": blk["validation"]["log_loss"],
            "test_log_loss": blk["test"]["log_loss"],
            "test_roc_auc": blk["test"]["roc_auc"],
            "test_brier": blk["test"].get("brier_score"),
        }
        for name, blk in contact_steps.items()
    ]
)

fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.bar(contact_df["step"], contact_df["test_log_loss"], color=["#7A8B99", "#4C78A8", "#1B9E77"])
ax.set_ylabel("Untouched-Test Log Loss (lower is better)")
ax.set_title("Contact+ Ablation Ladder: Pitch Context -> History -> Bat Tracking")
ax.grid(axis="y", alpha=0.25)
plt.xticks(rotation=12, ha="right")
plt.tight_layout()
plt.show()

decision_df, contact_df"""
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Zero-Leakage Power+ (`xwOBAcon`) & HR Ablations"
        ),
        nbf.v4.new_code_cell(
            """power_abl = hitter_summary["power_ablation"]
hr_abl = hitter_summary["hr_ablation"]

power_df = pd.DataFrame(
    [
        {
            "step": name,
            "is_champion": name == power_abl["champion_step"],
            "is_scoring": name == power_abl.get("scoring_step"),
            "val_rmse": blk["validation"]["rmse"],
            "test_rmse": blk["test"]["rmse"],
            "test_r2": blk["test"]["r2"],
        }
        for name, blk in power_abl["steps"].items()
    ]
)

hr_df = pd.DataFrame(
    [
        {
            "step": name,
            "is_champion": name == hr_abl["champion_step"],
            "val_log_loss": blk["validation"]["log_loss"],
            "test_log_loss": blk["test"]["log_loss"],
            "test_roc_auc": blk["test"]["roc_auc"],
        }
        for name, blk in hr_abl["steps"].items()
    ]
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
axes[0].bar(power_df["step"], power_df["test_rmse"], color=["#7A8B99", "#1B9E77", "#4C78A8"])
axes[0].set_title("Power+ (xwOBAcon) Untouched-Test RMSE")
axes[0].set_ylabel("RMSE (lower is better)")
axes[0].tick_params(axis="x", rotation=18)
axes[0].grid(axis="y", alpha=0.25)

axes[1].bar(hr_df["step"], hr_df["test_log_loss"], color=["#7A8B99", "#1B9E77", "#D95F02"])
axes[1].set_title("HR Probability Untouched-Test Log Loss")
axes[1].set_ylabel("Log Loss (lower is better)")
axes[1].tick_params(axis="x", rotation=18)
axes[1].grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.show()

power_df, hr_df"""
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Process+ Cross-Season Validation (2025 → 2026 Untouched Test) & Top 25 Leaderboard"
        ),
        nbf.v4.new_code_cell(
            """cross = hitter_summary["cross_season_validation"]
woba_df = pd.DataFrame(
    [
        {"predictor": k, **v}
        for k, v in cross["woba_2026_test"]["predictors"].items()
    ]
).sort_values("spearman_rho", ascending=False)

hr_val_df = pd.DataFrame(
    [
        {"predictor": k, **v}
        for k, v in cross["hr_per_pa_2026_test"]["predictors"].items()
    ]
).sort_values("spearman_rho", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
axes[0].barh(woba_df["predictor"], woba_df["spearman_rho"], color="#1261A0")
axes[0].invert_yaxis()
axes[0].set_title("2025 Predictors -> 2026 Test wOBA (Spearman rho)")
axes[0].set_xlabel("Spearman rho")
axes[0].grid(axis="x", alpha=0.25)

axes[1].barh(hr_val_df["predictor"], hr_val_df["spearman_rho"], color="#1B9E77")
axes[1].invert_yaxis()
axes[1].set_title("2025 Predictors -> 2026 Test HR/PA (Spearman rho)")
axes[1].set_xlabel("Spearman rho")
axes[1].grid(axis="x", alpha=0.25)

plt.tight_layout()
plt.show()

lb_df = pd.DataFrame(hitter_summary["leaderboard_top25"])
lb_cols = [
    c
    for c in (
        "rank",
        "batter_name",
        "team",
        "pitches",
        "pa",
        "process_plus",
        "decision_plus",
        "contact_plus",
        "power_plus",
        "avg_bat_speed",
    )
    if c in lb_df.columns
]
lb_df[lb_cols].head(15)"""
        ),
        nbf.v4.new_markdown_cell(
            "## 4. 3-Way OOPSY Conditional EB Hitter Projection Validation"
        ),
        nbf.v4.new_code_cell(
            """eb_df = pd.DataFrame(eb_validation["categories"])
x = np.arange(len(eb_df))
width = 0.26

fig, ax = plt.subplots(figsize=(9.5, 4.2))
ax.bar(x - width, eb_df["season_mae"], width, label="Naive Season", color="#7A8B99")
ax.bar(x, eb_df["eb_league_mae"], width, label="EB League", color="#4C78A8")
ax.bar(x + width, eb_df["eb_conditional_mae"], width, label="EB Conditional (OOPSY)", color="#1B9E77")
ax.set_xticks(x)
ax.set_xticklabels(eb_df["metric"])
ax.set_ylabel("Out-of-Sample Weekly MAE (lower is better)")
ax.set_title("3-Way Hitter Projection Evaluation by Category")
ax.legend()
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()

eb_cols = [
    c
    for c in (
        "metric",
        "player_weeks",
        "season_mae",
        "eb_league_mae",
        "eb_conditional_mae",
        "selected_method",
        "mae_delta_selected_minus_season",
        "adopted_eb",
    )
    if c in eb_df.columns
]
eb_df[eb_cols]"""
        ),
        nbf.v4.new_markdown_cell(
            render_hitter_process_takeaways(hitter_manifest, eb_rows)
        ),
    ]
    return notebook


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the hitter Process+ and 3-way Conditional EB audit notebook dynamically "
            "from evidence/ds-evaluation/ manifests."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional pipeline config path (accepted for CLI parity; notebook always reads evidence/ds-evaluation/).",
    )
    parser.add_argument(
        "--evidence-dir",
        default=str(DEFAULT_EVIDENCE_DIR),
        help="Directory containing hitter_process_summary.json and hitter_eb_validation.json.",
    )
    parser.add_argument("--summary-json", default=None, help="Explicit path to hitter_process_summary.json.")
    parser.add_argument("--eb-json", default=None, help="Explicit path to hitter_eb_validation.json.")
    parser.add_argument(
        "--output",
        default=str(OUTPUT_PATH),
        help="Destination path for the generated .ipynb notebook.",
    )
    args = parser.parse_args(argv)

    hitter_manifest, eb_rows, leaderboard_top = load_hitter_process_evidence(
        evidence_dir=args.evidence_dir,
        summary_json=args.summary_json,
        eb_json=args.eb_json,
    )
    notebook = build_notebook(hitter_manifest, eb_rows, leaderboard_top)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(nbf.writes(notebook), encoding="utf-8")
    print(f"Notebook written: {output_path}")


if __name__ == "__main__":
    main()
