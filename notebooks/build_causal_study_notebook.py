from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "notebooks" / "04_causal_pitching_study.ipynb"
DEFAULT_INPUT_CANDIDATES = (
    PROJECT_ROOT / "outputs" / "models" / "causal_study.json",
    PROJECT_ROOT / "evidence" / "ds-evaluation" / "causal_study.json",
)


def load_causal_study(input_json: str | Path | None = None) -> dict[str, Any]:
    if input_json is not None:
        candidate = Path(input_json)
        if not candidate.is_absolute() and not candidate.exists():
            candidate = PROJECT_ROOT / candidate
        if not candidate.is_file():
            raise FileNotFoundError(f"Causal study JSON not found: {candidate}")
        return json.loads(candidate.read_text(encoding="utf-8"))

    for candidate in DEFAULT_INPUT_CANDIDATES:
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))

    searched = ", ".join(str(path) for path in DEFAULT_INPUT_CANDIDATES)
    raise FileNotFoundError(
        f"Could not find causal_study.json in default locations: {searched}"
    )


def _fmt_est(
    block: dict[str, Any] | None,
    *,
    decimals: int = 4,
) -> str:
    if not isinstance(block, dict) or block.get("att") is None:
        return "N/A"
    att = float(block["att"])
    ci_lo = float(block["ci_low"])
    ci_hi = float(block["ci_high"])
    pval = float(block["p_value"])
    return f"**{att:+.{decimals}f}** (95% CI `[{ci_lo:+.{decimals}f}, {ci_hi:+.{decimals}f}]`, p={pval:.4f})"


def _fmt_pass(passed: bool | None) -> str:
    if passed is None:
        return "N/A"
    return "PASS (null)" if passed else "FAIL (non-null)"


def render_causal_tldr(study: dict[str, Any]) -> str:
    design = study.get("study_design", {})
    pre_season = design.get("pre_season", 2025)
    post_season = design.get("post_season", 2026)
    min_pitches = design.get("min_pitches_per_season", 300)

    counts = study["sample_counts"]
    balance = study["covariate_balance"]
    estimators = study["estimators"]
    refutations = study["refutations"]
    interpretation = study["interpretation"]

    whiff = estimators["whiff_rate"]
    rv = estimators["run_value_per_100"]

    whiff_did_str = _fmt_est(whiff.get("did"), decimals=4)
    whiff_did_velo_str = _fmt_est(whiff.get("did_velocity_controlled"), decimals=4)
    whiff_aipw_str = _fmt_est(whiff.get("aipw"), decimals=4)

    rv_did_str = _fmt_est(rv.get("did"), decimals=3)
    rv_did_velo_str = _fmt_est(rv.get("did_velocity_controlled"), decimals=3)
    rv_aipw_str = _fmt_est(rv.get("aipw"), decimals=3)

    ref_summary = refutations.get("summary", {})
    sens_whiff = refutations.get("sensitivity", {}).get("whiff_rate", {})
    sens_rv = refutations.get("sensitivity", {}).get("run_value_per_100", {})

    ev_whiff_pt = float(sens_whiff.get("e_value_point", 1.0))
    ev_whiff_ci = float(sens_whiff.get("e_value_ci", 1.0))
    ev_rv_pt = float(sens_rv.get("e_value_point", 1.0))
    ev_rv_ci = float(sens_rv.get("e_value_ci", 1.0))

    max_smd_before = float(balance["max_abs_smd_before"])
    max_smd_after = float(balance["max_abs_smd_after"])

    return (
        "# MLB Pitch Arsenal Addition — Quasi-Experimental Causal Study\n\n"
        "## TL;DR\n\n"
        f"This study evaluates the causal impact of adding a qualifying new pitch type between "
        f"**{pre_season}** (pre) and **{post_season}** (post) among pitchers with at least "
        f"**{min_pitches}** pitches in each season.\n\n"
        f"- **Sample & Overlap:** **{counts['total_qualified']}** qualified pitchers "
        f"(**{counts['treated_before']}** treated, **{counts['control_before']}** control) -> "
        f"common-support trimming dropped **{counts['dropped_out_of_support_treated']}** treated and "
        f"**{counts['dropped_out_of_support_control']}** control outliers -> "
        f"**{counts['matched_pairs']}** matched 1:1 pairs (**{counts['matched_treated']}** treated, "
        f"**{counts['matched_control']}** control).\n"
        f"- **Covariate Balance:** Maximum absolute standardized mean difference (`max |SMD|`) "
        f"moved from **{max_smd_before:.3f}** before matching to **{max_smd_after:.3f}** after matching.\n"
        f"- **Whiff Rate ATT (higher favors pitcher):**\n"
        f"  - Matched TWFE DiD: {whiff_did_str}\n"
        f"  - Velocity-Controlled TWFE DiD: {whiff_did_velo_str}\n"
        f"  - Cross-Fitted DR AIPW: {whiff_aipw_str}\n"
        f"- **Run Value / 100 Pitches ATT (lower/more negative favors pitcher):**\n"
        f"  - Matched TWFE DiD: {rv_did_str}\n"
        f"  - Velocity-Controlled TWFE DiD: {rv_did_velo_str}\n"
        f"  - Cross-Fitted DR AIPW: {rv_aipw_str}\n"
        f"- **Refutation Suite & Sensitivity:**\n"
        f"  - Pre-trend (`{pre_season}` H1 -> H2): **{_fmt_pass(ref_summary.get('pre_trend_passed'))}**\n"
        f"  - Mid-`{pre_season}` placebo date: **{_fmt_pass(ref_summary.get('placebo_date_passed'))}**\n"
        f"  - Negative-control kinematics (`release_extension`, `fb_release_pos_z`): "
        f"**{_fmt_pass(ref_summary.get('negative_control_passed'))}**\n"
        f"  - VanderWeele & Ding E-value: whiff rate **{ev_whiff_pt:.2f}** (CI bound **{ev_whiff_ci:.2f}**); "
        f"run value / 100 **{ev_rv_pt:.2f}** (CI bound **{ev_rv_ci:.2f}**).\n\n"
        f"**Verdict (`whiff_rate={interpretation['whiff_rate_verdict']}`, "
        f"`run_value_per_100={interpretation['run_value_per_100_verdict']}`):** "
        f"{interpretation['summary']}"
    )


def render_causal_context(study: dict[str, Any]) -> str:
    design = study.get("study_design", {})
    treat = design.get("treatment_definition", {})
    matching = study.get("matching", {})
    pre_season = design.get("pre_season", 2025)
    post_season = design.get("post_season", 2026)
    min_pitches = design.get("min_pitches_per_season", 300)
    min_post_usage = float(treat.get("min_post_usage", 0.08))
    max_pre_usage = float(treat.get("max_pre_usage", 0.02))
    min_post_pitches = int(treat.get("min_post_pitches", 50))
    cs_bounds = matching.get("common_support_bounds", [0.02, 0.98])
    caliper_sd = float(matching.get("caliper_sd_propensity_logit", 0.25))

    return (
        "## Identification Strategy & Methods\n\n"
        "The panel is built directly from `silver.fact_pitch` in `database/mlb_pitch_analytics.duckdb`.\n\n"
        "### Design & Eligibility\n\n"
        f"- **Balanced Pitcher Panel:** Pitchers with `>= {min_pitches}` regular-season pitches in "
        f"both `{pre_season}` (pre) and `{post_season}` (post).\n"
        f"- **Treatment (`treated = 1`):** Added at least one pitch type with `{post_season}` usage "
        f"`>= {min_post_usage:.0%}`, `{pre_season}` usage `< {max_pre_usage:.0%}`, and "
        f"`>= {min_post_pitches}` pitches thrown in `{post_season}`.\n"
        f"- **Common Support & Caliper Matching:** Propensity score estimated via regularized logistic "
        f"regression on pre-period confounders (`is_starter`, `pre_fastball_velocity`, `pre_whiff_rate`, "
        f"`pre_hard_hit_rate`, `pre_age`, `pre_pitches`); trimmed to empirical overlap "
        f"`[{cs_bounds[0]:.3f}, {cs_bounds[1]:.3f}]`; matched 1:1 optimally via Mahalanobis distance "
        f"within a `{caliper_sd:.2f}` SD propensity-logit caliper.\n"
        "- **Estimators:**\n"
        "  1. Matched Two-Way Fixed Effects DiD with pitcher-clustered standard errors (`statsmodels` OLS).\n"
        "  2. Velocity-controlled TWFE DiD adding `delta_fastball_velocity` to isolate pitch addition "
        "from concurrent offseason velocity gains.\n"
        "  3. 5-fold stratified cross-fitted Doubly Robust AIPW on `delta Y = Y_post - Y_pre` "
        "(Sant'Anna & Zhao 2020 DR-DiD ATT) with analytical influence-function SEs and `[0.05, 0.95]` propensity clipping.\n"
        "- **Mandatory Refutations:** Pre-trend parallel trends (`H1 -> H2`), mid-pre-season placebo cutoff, "
        "biomechanical negative controls (`release_extension`, fastball `release_pos_z`), and "
        "VanderWeele & Ding (2017) continuous-outcome E-values."
    )


def _fmt_att(block: dict[str, Any] | None, *, decimals: int = 4) -> str:
    if not isinstance(block, dict) or block.get("att") is None:
        return "N/A"
    return f"{float(block['att']):+.{decimals}f}"


def render_causal_takeaways(study: dict[str, Any]) -> str:
    interpretation = study["interpretation"]
    balance = study["covariate_balance"]
    counts = study["sample_counts"]
    whiff = study["estimators"]["whiff_rate"]
    rv = study["estimators"]["run_value_per_100"]

    bullets = [
        f"- **Primary conclusion:** {interpretation['summary']}",
        f"- **Balance check:** Optimal 1:1 caliper matching on {counts['matched_pairs']} pairs reduced "
        f"max `|SMD|` from **{balance['max_abs_smd_before']:.3f}** to **{balance['max_abs_smd_after']:.3f}** "
        f"(`balanced_under_0_10={balance['balanced_under_0_10']}`).",
        f"- **Estimator concordance (whiff rate):** DiD `{_fmt_att(whiff.get('did'), decimals=4)}` vs. "
        f"Velocity-Controlled DiD `{_fmt_att(whiff.get('did_velocity_controlled'), decimals=4)}` vs. "
        f"Cross-Fitted AIPW `{_fmt_att(whiff.get('aipw'), decimals=4)}`.",
        f"- **Estimator concordance (run value / 100):** DiD `{_fmt_att(rv.get('did'), decimals=3)}` vs. "
        f"Velocity-Controlled DiD `{_fmt_att(rv.get('did_velocity_controlled'), decimals=3)}` vs. "
        f"Cross-Fitted AIPW `{_fmt_att(rv.get('aipw'), decimals=3)}`.",
    ]
    for caveat in interpretation.get("caveats", []):
        bullets.append(f"- **Caveat:** {caveat}")
    return "## Takeaways & Limitations\n\n" + "\n".join(bullets)


def build_causal_notebook(study: dict[str, Any]) -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3"}
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(render_causal_tldr(study)),
        nbf.v4.new_markdown_cell(render_causal_context(study)),
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

project_root = Path.cwd()
if not (project_root / "config" / "pipeline_config.json").exists():
    project_root = Path.cwd().parent

candidates = [
    project_root / "outputs" / "models" / "causal_study.json",
    project_root / "evidence" / "ds-evaluation" / "causal_study.json",
]
artifact_path = next((p for p in candidates if p.is_file()), None)
if artifact_path is None:
    raise FileNotFoundError(f"causal_study.json not found in {candidates}")

study = json.loads(artifact_path.read_text(encoding="utf-8"))
artifact_path, study["sample_counts"]"""
        ),
        nbf.v4.new_markdown_cell("## Sample Accounting & Covariate Balance (Love Plot)"),
        nbf.v4.new_code_cell(
            """balance_df = pd.DataFrame(study["covariate_balance"]["features"])
display_cols = [
    "feature",
    "treated_mean_before",
    "control_mean_before",
    "smd_before",
    "treated_mean_after",
    "control_mean_after",
    "smd_after",
]
fig, ax = plt.subplots(figsize=(8.5, 4.5))
y_pos = np.arange(len(balance_df))
ax.scatter(balance_df["abs_smd_before"], y_pos, label="Before matching", color="#D95F02", s=70, zorder=3)
ax.scatter(balance_df["abs_smd_after"], y_pos, label="After 1:1 caliper matching", color="#1B9E77", s=70, zorder=3)
for idx, row in balance_df.iterrows():
    ax.plot([row["abs_smd_before"], row["abs_smd_after"]], [idx, idx], color="#888888", linewidth=1.2, zorder=2)
ax.axvline(0.10, color="#333333", linestyle="--", linewidth=1.0, label="|SMD| = 0.10 balance target")
ax.set_yticks(y_pos)
ax.set_yticklabels(balance_df["feature"])
ax.set_xlabel("Absolute Standardized Mean Difference |SMD|")
ax.set_title("Covariate Balance Before vs. After Matching")
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.show()
balance_df[display_cols]"""
        ),
        nbf.v4.new_markdown_cell("## Treatment Effect Estimates (DiD, Velocity-Controlled DiD, Cross-Fitted AIPW)"),
        nbf.v4.new_code_cell(
            """est_rows = []
for outcome_name, block in study["estimators"].items():
    for method_key, label in (
        ("did", "Matched TWFE DiD"),
        ("did_velocity_controlled", "TWFE DiD (+ Velocity Control)"),
        ("aipw", "Cross-Fitted DR AIPW"),
        ("aipw_velocity_controlled", "DR AIPW (+ Velocity Control)"),
    ):
        m = block.get(method_key)
        if isinstance(m, dict) and m.get("att") is not None:
            est_rows.append(
                {
                    "outcome": outcome_name,
                    "estimator": label,
                    "att": m["att"],
                    "se": m["se"],
                    "ci_low": m["ci_low"],
                    "ci_high": m["ci_high"],
                    "p_value": m["p_value"],
                    "n_treated": m["n_treated"],
                    "n_control": m["n_control"],
                }
            )
est_df = pd.DataFrame(est_rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, outcome_name, title in (
    (axes[0], "whiff_rate", "Whiff Rate ATT (higher favors pitcher)"),
    (axes[1], "run_value_per_100", "Run Value / 100 ATT (lower favors pitcher)"),
):
    sub = est_df[est_df["outcome"] == outcome_name].reset_index(drop=True)
    y = np.arange(len(sub))
    xerr = np.vstack([sub["att"] - sub["ci_low"], sub["ci_high"] - sub["att"]])
    ax.errorbar(sub["att"], y, xerr=xerr, fmt="o", color="#1261A0", capsize=4, linewidth=1.8)
    ax.axvline(0.0, color="#B22222", linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["estimator"])
    ax.set_title(title)
    ax.set_xlabel("ATT (95% CI)")
    ax.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.show()
est_df"""
        ),
        nbf.v4.new_markdown_cell("## Refutation Suite & E-Value Sensitivity Analysis"),
        nbf.v4.new_code_cell(
            """ref = study["refutations"]
ref_rows = []
for check_name, sub_dict in (
    ("Pre-trend (H1 -> H2)", ref.get("pre_trend", {})),
    ("Placebo Date (Mid-Pre)", ref.get("placebo_date", {})),
    ("Negative Control", ref.get("negative_control", {})),
):
    for outcome_key, vals in sub_dict.items():
        if isinstance(vals, dict) and "att" in vals:
            ref_rows.append(
                {
                    "check": check_name,
                    "outcome": outcome_key,
                    "estimate": vals["att"],
                    "se": vals["se"],
                    "ci_low": vals["ci_low"],
                    "ci_high": vals["ci_high"],
                    "p_value": vals["p_value"],
                    "passed": vals["passed"],
                }
            )
ref_df = pd.DataFrame(ref_rows)

sens_rows = []
for outcome_key, vals in ref.get("sensitivity", {}).items():
    sens_rows.append(
        {
            "outcome": outcome_key,
            "cohens_d": vals["cohens_d"],
            "approx_rr_point": vals["approx_rr_point"],
            "e_value_point": vals["e_value_point"],
            "e_value_ci": vals["e_value_ci"],
        }
    )
sens_df = pd.DataFrame(sens_rows)
ref_df, sens_df"""
        ),
        nbf.v4.new_markdown_cell(render_causal_takeaways(study)),
    ]
    return notebook


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build the quasi-experimental causal study audit notebook dynamically from causal_study.json."
    )
    parser.add_argument(
        "--input",
        default=None,
        help=(
            "Path to causal_study.json (defaults to outputs/models/causal_study.json "
            "with fallback to evidence/ds-evaluation/causal_study.json)."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_PATH),
        help="Destination path for the generated .ipynb notebook.",
    )
    args = parser.parse_args(argv)

    study = load_causal_study(args.input)
    notebook = build_causal_notebook(study)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(nbf.writes(notebook), encoding="utf-8")
    print(f"Notebook written: {output_path}")


if __name__ == "__main__":
    main()
