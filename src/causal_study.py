"""Quasi-experimental causal inference study of MLB pitch arsenal addition (2025 -> 2026).

Estimates the Average Treatment Effect on the Treated (ATT) of adding a new pitch type
between 2025 (pre) and 2026 (post) on pitcher whiff rate and run value per 100 pitches using:
  1. Propensity score estimation + common-support trimming + optimal 1:1 caliper
     Mahalanobis/propensity matching on pre-period confounders.
  2. Two-Way Fixed Effects Difference-in-Differences (pitcher-clustered SEs),
     with and without concurrent fastball velocity controls.
  3. Cross-fitted Doubly Robust AIPW (Sant'Anna & Zhao 2020 DR-DiD ATT) with
     analytical influence-function SEs.
  4. Mandatory refutation suite: 2025 H1 -> H2 pre-trend test, mid-2025 placebo-date
     DiD, negative-control biomechanical outcomes (release extension & fastball release
     height), and VanderWeele & Ding (2017) continuous-outcome E-value sensitivity bounds.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

from src.common import load_config, project_path


MATCHING_CONFOUNDERS: tuple[str, ...] = (
    "is_starter",
    "pre_fastball_velocity",
    "pre_whiff_rate",
    "pre_hard_hit_rate",
    "pre_age",
    "pre_pitches",
)

PRIMARY_OUTCOMES: tuple[tuple[str, str, str], ...] = (
    ("whiff_rate", "pre_whiff_rate", "post_whiff_rate"),
    ("run_value_per_100", "pre_run_value_per_100", "post_run_value_per_100"),
)

NEGATIVE_CONTROL_OUTCOMES: tuple[tuple[str, str, str], ...] = (
    ("release_extension", "pre_release_extension", "post_release_extension"),
    ("fb_release_pos_z", "pre_fb_release_pos_z", "post_fb_release_pos_z"),
)

DEFAULT_PRE_SEASON = 2025
DEFAULT_POST_SEASON = 2026
DEFAULT_MIN_PITCHES = 300
DEFAULT_MIN_NEW_USAGE = 0.08
DEFAULT_MAX_PRE_USAGE = 0.02
DEFAULT_MIN_NEW_PITCHES = 50
DEFAULT_PRE_SPLIT_DATE = "2025-07-01"
DEFAULT_PLACEBO_CUTOFF_DATE = "2025-05-15"
DEFAULT_PROPENSITY_CLIP = (0.05, 0.95)
DEFAULT_COMMON_SUPPORT_BOUNDS = (0.02, 0.98)


def _sanitize_json(value: Any) -> Any:
    """Recursively convert NumPy/Pandas scalars and replace NaN/Inf with None."""
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return fval
    if value is pd.NA:
        return None
    return value


def _write_strict_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(payload)
    output_path.write_text(
        json.dumps(clean, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _panel_query_sql(
    table_name: str,
    *,
    pre_season: int,
    post_season: int,
    min_pitches: int,
    min_new_usage: float,
    max_pre_usage: float,
    min_new_pitches: int,
    pre_split_date: str,
    placebo_cutoff_date: str,
) -> str:
    return f"""
    WITH base AS (
        SELECT
            CAST(season AS INTEGER) AS season,
            CAST(game_pk AS BIGINT) AS game_pk,
            CAST(game_date AS DATE) AS game_date,
            CAST(at_bat_number AS INTEGER) AS at_bat_number,
            CAST(pitch_number AS INTEGER) AS pitch_number,
            CAST(pitcher_id AS BIGINT) AS pitcher_id,
            CAST(pitcher_name AS VARCHAR) AS pitcher_name,
            CAST(pitcher_team AS VARCHAR) AS pitcher_team,
            CAST(pitch_type AS VARCHAR) AS pitch_type,
            CAST(pitch_family AS VARCHAR) AS pitch_family,
            CAST(whiff_flag AS INTEGER) AS whiff_flag,
            CAST(swing_flag AS INTEGER) AS swing_flag,
            CAST(hard_hit_flag AS DOUBLE) AS hard_hit_flag,
            CAST(batted_ball_flag AS INTEGER) AS batted_ball_flag,
            CAST(release_speed AS DOUBLE) AS release_speed,
            CAST(release_pos_z AS DOUBLE) AS release_pos_z,
            CAST(release_extension AS DOUBLE) AS release_extension,
            CAST(pitcher_age AS DOUBLE) AS pitcher_age,
            CAST(delta_run_exp AS DOUBLE) AS delta_run_exp
        FROM {table_name}
        WHERE CAST(season AS INTEGER) IN ({int(pre_season)}, {int(post_season)})
          AND pitch_type IS NOT NULL
          AND pitcher_id IS NOT NULL
    ),
    ordered_pre AS (
        SELECT
            game_pk,
            pitcher_team,
            pitcher_id,
            FIRST_VALUE(pitcher_id) OVER (
                PARTITION BY game_pk, pitcher_team
                ORDER BY at_bat_number, pitch_number
            ) AS first_pitcher
        FROM base
        WHERE season = {int(pre_season)}
    ),
    pre_appearances AS (
        SELECT
            pitcher_id,
            game_pk,
            CASE WHEN BOOL_OR(pitcher_id = first_pitcher) THEN 1 ELSE 0 END AS started_game
        FROM ordered_pre
        GROUP BY pitcher_id, game_pk
    ),
    pre_role AS (
        SELECT
            pitcher_id,
            COUNT(*)::BIGINT AS pre_games,
            SUM(started_game)::BIGINT AS pre_starts,
            SUM(started_game)::DOUBLE / NULLIF(COUNT(*), 0) AS pre_starter_share,
            CASE
                WHEN SUM(started_game)::DOUBLE / NULLIF(COUNT(*), 0) >= 0.5 THEN 1.0
                ELSE 0.0
            END AS is_starter
        FROM pre_appearances
        GROUP BY pitcher_id
    ),
    season_agg AS (
        SELECT
            season,
            pitcher_id,
            ARG_MAX(pitcher_name, game_date) AS pitcher_name,
            COUNT(*)::BIGINT AS pitches,
            SUM(swing_flag)::BIGINT AS swings,
            SUM(whiff_flag)::BIGINT AS whiffs,
            SUM(whiff_flag)::DOUBLE / NULLIF(SUM(swing_flag), 0) AS whiff_rate,
            SUM(COALESCE(hard_hit_flag, 0.0))::DOUBLE
                / NULLIF(COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL), 0)
                AS hard_hit_rate,
            SUM(COALESCE(delta_run_exp, 0.0))::DOUBLE * 100.0
                / NULLIF(COUNT(*), 0) AS run_value_per_100,
            COALESCE(
                AVG(release_speed) FILTER (WHERE pitch_type = 'FF'),
                AVG(release_speed) FILTER (WHERE pitch_family = 'Fastball'),
                AVG(release_speed)
            ) AS fastball_velocity,
            COALESCE(
                AVG(release_extension) FILTER (WHERE pitch_family = 'Fastball'),
                AVG(release_extension)
            ) AS release_extension,
            COALESCE(
                AVG(release_pos_z) FILTER (WHERE pitch_family = 'Fastball'),
                AVG(release_pos_z)
            ) AS fb_release_pos_z,
            AVG(pitcher_age) AS age
        FROM base
        GROUP BY season, pitcher_id
    ),
    qualified AS (
        SELECT
            pre.pitcher_id,
            COALESCE(post.pitcher_name, pre.pitcher_name) AS pitcher_name,
            pre.pitches AS pre_pitches,
            post.pitches AS post_pitches,
            pre.swings AS pre_swings,
            post.swings AS post_swings,
            pre.whiff_rate AS pre_whiff_rate,
            post.whiff_rate AS post_whiff_rate,
            pre.hard_hit_rate AS pre_hard_hit_rate,
            post.hard_hit_rate AS post_hard_hit_rate,
            pre.run_value_per_100 AS pre_run_value_per_100,
            post.run_value_per_100 AS post_run_value_per_100,
            pre.fastball_velocity AS pre_fastball_velocity,
            post.fastball_velocity AS post_fastball_velocity,
            post.fastball_velocity - pre.fastball_velocity AS delta_fastball_velocity,
            pre.release_extension AS pre_release_extension,
            post.release_extension AS post_release_extension,
            pre.fb_release_pos_z AS pre_fb_release_pos_z,
            post.fb_release_pos_z AS post_fb_release_pos_z,
            pre.age AS pre_age,
            post.age AS post_age
        FROM season_agg pre
        INNER JOIN season_agg post
            ON pre.pitcher_id = post.pitcher_id
        WHERE pre.season = {int(pre_season)}
          AND post.season = {int(post_season)}
          AND pre.pitches >= {int(min_pitches)}
          AND post.pitches >= {int(min_pitches)}
    ),
    pitch_mix AS (
        SELECT
            b.pitcher_id,
            b.pitch_type,
            COUNT(*) FILTER (WHERE b.season = {int(pre_season)})::BIGINT AS pre_pt_pitches,
            COUNT(*) FILTER (WHERE b.season = {int(post_season)})::BIGINT AS post_pt_pitches,
            COUNT(*) FILTER (WHERE b.season = {int(pre_season)})::DOUBLE
                / NULLIF(q.pre_pitches, 0) AS usage_pre,
            COUNT(*) FILTER (WHERE b.season = {int(post_season)})::DOUBLE
                / NULLIF(q.post_pitches, 0) AS usage_post
        FROM base b
        INNER JOIN qualified q
            ON b.pitcher_id = q.pitcher_id
        GROUP BY b.pitcher_id, b.pitch_type, q.pre_pitches, q.post_pitches
    ),
    pitch_mix_flagged AS (
        SELECT
            *,
            CASE
                WHEN usage_post >= {float(min_new_usage)}
                 AND usage_pre < {float(max_pre_usage)}
                 AND post_pt_pitches >= {int(min_new_pitches)}
                THEN 1 ELSE 0
            END AS is_new_pitch
        FROM pitch_mix
    ),
    treatment AS (
        SELECT
            pitcher_id,
            MAX(is_new_pitch)::INTEGER AS treated,
            SUM(is_new_pitch)::INTEGER AS n_added_pitches,
            COALESCE(
                STRING_AGG(pitch_type, ',' ORDER BY usage_post DESC)
                    FILTER (WHERE is_new_pitch = 1),
                ''
            ) AS added_pitch_types,
            ARG_MAX(pitch_type, usage_post) FILTER (WHERE is_new_pitch = 1) AS primary_added_pitch,
            COALESCE(MAX(usage_post) FILTER (WHERE is_new_pitch = 1), 0.0) AS primary_added_usage_2026
        FROM pitch_mix_flagged
        GROUP BY pitcher_id
    ),
    pre_subperiods AS (
        SELECT
            b.pitcher_id,
            COUNT(*) FILTER (WHERE b.game_date < DATE '{pre_split_date}')::BIGINT AS pre_h1_pitches,
            SUM(b.whiff_flag) FILTER (WHERE b.game_date < DATE '{pre_split_date}')::DOUBLE
                / NULLIF(SUM(b.swing_flag) FILTER (WHERE b.game_date < DATE '{pre_split_date}'), 0)
                AS pre_h1_whiff_rate,
            SUM(COALESCE(b.delta_run_exp, 0.0)) FILTER (WHERE b.game_date < DATE '{pre_split_date}')::DOUBLE * 100.0
                / NULLIF(COUNT(*) FILTER (WHERE b.game_date < DATE '{pre_split_date}'), 0)
                AS pre_h1_run_value_per_100,
            COUNT(*) FILTER (WHERE b.game_date >= DATE '{pre_split_date}')::BIGINT AS pre_h2_pitches,
            SUM(b.whiff_flag) FILTER (WHERE b.game_date >= DATE '{pre_split_date}')::DOUBLE
                / NULLIF(SUM(b.swing_flag) FILTER (WHERE b.game_date >= DATE '{pre_split_date}'), 0)
                AS pre_h2_whiff_rate,
            SUM(COALESCE(b.delta_run_exp, 0.0)) FILTER (WHERE b.game_date >= DATE '{pre_split_date}')::DOUBLE * 100.0
                / NULLIF(COUNT(*) FILTER (WHERE b.game_date >= DATE '{pre_split_date}'), 0)
                AS pre_h2_run_value_per_100,
            COUNT(*) FILTER (WHERE b.game_date < DATE '{placebo_cutoff_date}')::BIGINT AS placebo_pre_pitches,
            SUM(b.whiff_flag) FILTER (WHERE b.game_date < DATE '{placebo_cutoff_date}')::DOUBLE
                / NULLIF(SUM(b.swing_flag) FILTER (WHERE b.game_date < DATE '{placebo_cutoff_date}'), 0)
                AS placebo_pre_whiff_rate,
            SUM(COALESCE(b.delta_run_exp, 0.0)) FILTER (WHERE b.game_date < DATE '{placebo_cutoff_date}')::DOUBLE * 100.0
                / NULLIF(COUNT(*) FILTER (WHERE b.game_date < DATE '{placebo_cutoff_date}'), 0)
                AS placebo_pre_run_value_per_100,
            COUNT(*) FILTER (
                WHERE b.game_date >= DATE '{placebo_cutoff_date}'
                  AND b.game_date < DATE '{pre_split_date}'
            )::BIGINT AS placebo_post_pitches,
            SUM(b.whiff_flag) FILTER (
                WHERE b.game_date >= DATE '{placebo_cutoff_date}'
                  AND b.game_date < DATE '{pre_split_date}'
            )::DOUBLE
                / NULLIF(
                    SUM(b.swing_flag) FILTER (
                        WHERE b.game_date >= DATE '{placebo_cutoff_date}'
                          AND b.game_date < DATE '{pre_split_date}'
                    ),
                    0
                ) AS placebo_post_whiff_rate,
            SUM(COALESCE(b.delta_run_exp, 0.0)) FILTER (
                WHERE b.game_date >= DATE '{placebo_cutoff_date}'
                  AND b.game_date < DATE '{pre_split_date}'
            )::DOUBLE * 100.0
                / NULLIF(
                    COUNT(*) FILTER (
                        WHERE b.game_date >= DATE '{placebo_cutoff_date}'
                          AND b.game_date < DATE '{pre_split_date}'
                    ),
                    0
                ) AS placebo_post_run_value_per_100
        FROM base b
        INNER JOIN qualified q
            ON b.pitcher_id = q.pitcher_id
        WHERE b.season = {int(pre_season)}
        GROUP BY b.pitcher_id
    )
    SELECT
        q.*,
        COALESCE(r.is_starter, 0.0) AS is_starter,
        COALESCE(r.pre_games, 0) AS pre_games,
        COALESCE(r.pre_starts, 0) AS pre_starts,
        COALESCE(r.pre_starter_share, 0.0) AS pre_starter_share,
        t.treated,
        t.n_added_pitches,
        t.added_pitch_types,
        t.primary_added_pitch,
        t.primary_added_usage_2026,
        q.post_whiff_rate - q.pre_whiff_rate AS delta_whiff_rate,
        q.post_run_value_per_100 - q.pre_run_value_per_100 AS delta_run_value_per_100,
        s.pre_h1_pitches,
        s.pre_h1_whiff_rate,
        s.pre_h1_run_value_per_100,
        s.pre_h2_pitches,
        s.pre_h2_whiff_rate,
        s.pre_h2_run_value_per_100,
        s.placebo_pre_pitches,
        s.placebo_pre_whiff_rate,
        s.placebo_pre_run_value_per_100,
        s.placebo_post_pitches,
        s.placebo_post_whiff_rate,
        s.placebo_post_run_value_per_100
    FROM qualified q
    LEFT JOIN pre_role r
        ON q.pitcher_id = r.pitcher_id
    INNER JOIN treatment t
        ON q.pitcher_id = t.pitcher_id
    LEFT JOIN pre_subperiods s
        ON q.pitcher_id = s.pitcher_id
    ORDER BY q.pitcher_id
    """


def build_pitcher_panel(
    source: pd.DataFrame | duckdb.DuckDBPyConnection | str | Path,
    *,
    pre_season: int = DEFAULT_PRE_SEASON,
    post_season: int = DEFAULT_POST_SEASON,
    min_pitches: int = DEFAULT_MIN_PITCHES,
    min_new_usage: float = DEFAULT_MIN_NEW_USAGE,
    max_pre_usage: float = DEFAULT_MAX_PRE_USAGE,
    min_new_pitches: int = DEFAULT_MIN_NEW_PITCHES,
    pre_split_date: str = DEFAULT_PRE_SPLIT_DATE,
    placebo_cutoff_date: str = DEFAULT_PLACEBO_CUTOFF_DATE,
) -> pd.DataFrame:
    """Build a 2-period pitcher panel from silver.fact_pitch or a pitch-level DataFrame."""
    query_kwargs = {
        "pre_season": pre_season,
        "post_season": post_season,
        "min_pitches": min_pitches,
        "min_new_usage": min_new_usage,
        "max_pre_usage": max_pre_usage,
        "min_new_pitches": min_new_pitches,
        "pre_split_date": pre_split_date,
        "placebo_cutoff_date": placebo_cutoff_date,
    }

    if isinstance(source, pd.DataFrame):
        conn = duckdb.connect(":memory:")
        try:
            conn.register("_pitches_input", source)
            sql = _panel_query_sql("_pitches_input", **query_kwargs)
            return conn.execute(sql).fetchdf()
        finally:
            conn.close()

    if isinstance(source, duckdb.DuckDBPyConnection):
        sql = _panel_query_sql("silver.fact_pitch", **query_kwargs)
        return source.execute(sql).fetchdf()

    db_path = Path(source)
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        sql = _panel_query_sql("silver.fact_pitch", **query_kwargs)
        return conn.execute(sql).fetchdf()
    finally:
        conn.close()


def _standardized_mean_difference(
    treated_vals: np.ndarray,
    control_vals: np.ndarray,
) -> tuple[float, float, float]:
    t_clean = treated_vals[np.isfinite(treated_vals)]
    c_clean = control_vals[np.isfinite(control_vals)]
    t_mean = float(np.mean(t_clean)) if len(t_clean) else float("nan")
    c_mean = float(np.mean(c_clean)) if len(c_clean) else float("nan")
    if len(t_clean) < 2 or len(c_clean) < 2:
        return t_mean, c_mean, 0.0
    t_var = float(np.var(t_clean, ddof=1))
    c_var = float(np.var(c_clean, ddof=1))
    pooled_sd = math.sqrt(0.5 * (t_var + c_var))
    if pooled_sd <= 1e-12:
        smd = 0.0 if abs(t_mean - c_mean) <= 1e-12 else float("nan")
    else:
        smd = (t_mean - c_mean) / pooled_sd
    return t_mean, c_mean, smd


def compute_covariate_balance(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    confounders: tuple[str, ...] = MATCHING_CONFOUNDERS,
) -> dict[str, Any]:
    """Compute pre- and post-matching Standardized Mean Differences (SMDs)."""
    features: list[dict[str, Any]] = []
    abs_before: list[float] = []
    abs_after: list[float] = []

    t_before = before_df["treated"].to_numpy(dtype=int) == 1
    t_after = after_df["treated"].to_numpy(dtype=int) == 1

    for col in confounders:
        b_vals = before_df[col].to_numpy(dtype=float)
        a_vals = after_df[col].to_numpy(dtype=float)
        tb_mean, cb_mean, smd_b = _standardized_mean_difference(b_vals[t_before], b_vals[~t_before])
        ta_mean, ca_mean, smd_a = _standardized_mean_difference(a_vals[t_after], a_vals[~t_after])

        abs_b = abs(smd_b) if math.isfinite(smd_b) else 0.0
        abs_a = abs(smd_a) if math.isfinite(smd_a) else 0.0
        abs_before.append(abs_b)
        abs_after.append(abs_a)
        features.append(
            {
                "feature": col,
                "treated_mean_before": tb_mean,
                "control_mean_before": cb_mean,
                "smd_before": smd_b,
                "abs_smd_before": abs_b,
                "treated_mean_after": ta_mean,
                "control_mean_after": ca_mean,
                "smd_after": smd_a,
                "abs_smd_after": abs_a,
            }
        )

    max_before = float(max(abs_before)) if abs_before else 0.0
    max_after = float(max(abs_after)) if abs_after else 0.0
    return {
        "features": features,
        "max_abs_smd_before": max_before,
        "max_abs_smd_after": max_after,
        "mean_abs_smd_before": float(np.mean(abs_before)) if abs_before else 0.0,
        "mean_abs_smd_after": float(np.mean(abs_after)) if abs_after else 0.0,
        "balanced_under_0_10": bool(max_after < 0.10),
        "balanced_under_0_20": bool(max_after < 0.20),
    }


def match_pitcher_panel(
    panel: pd.DataFrame,
    *,
    confounders: tuple[str, ...] = MATCHING_CONFOUNDERS,
    exact_match_cols: tuple[str, ...] = ("is_starter",),
    caliper_sd: float = 0.25,
    max_mahalanobis: float = 4.5,
    common_support_bounds: tuple[float, float] = DEFAULT_COMMON_SUPPORT_BOUNDS,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate propensity scores, trim out-of-common-support units, and perform optimal 1:1 caliper matching."""
    missing_cols = [c for c in ("pitcher_id", "treated", *confounders) if c not in panel.columns]
    if missing_cols:
        raise ValueError(f"Panel is missing required columns for matching: {missing_cols}")

    work = panel.copy().reset_index(drop=True)
    treated = work["treated"].to_numpy(dtype=int)
    n_treated_before = int(np.sum(treated == 1))
    n_control_before = int(np.sum(treated == 0))
    if n_treated_before < 2 or n_control_before < 2:
        raise ValueError(
            f"Need at least 2 treated and 2 control pitchers for matching "
            f"(got treated={n_treated_before}, control={n_control_before})."
        )

    raw_x = work[list(confounders)].to_numpy(dtype=float)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_imp = imputer.fit_transform(raw_x)
    x_std = scaler.fit_transform(x_imp)

    prop_model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    prop_model.fit(x_std, treated)
    prop_scores = prop_model.predict_proba(x_std)[:, 1]
    prop_clipped = np.clip(prop_scores, 1e-4, 1.0 - 1e-4)
    prop_logit = np.log(prop_clipped / (1.0 - prop_clipped))

    work["propensity_score"] = prop_scores
    work["propensity_logit"] = prop_logit

    t_scores = prop_scores[treated == 1]
    c_scores = prop_scores[treated == 0]
    min_bound, max_bound = common_support_bounds
    cs_low = max(float(np.min(t_scores)), float(np.min(c_scores)), float(min_bound))
    cs_high = min(float(np.max(t_scores)), float(np.max(c_scores)), float(max_bound))

    if cs_low >= cs_high:
        # Fall back to empirical overlap window if fixed trim bounds leave no overlap
        cs_low = max(float(np.min(t_scores)), float(np.min(c_scores)))
        cs_high = min(float(np.max(t_scores)), float(np.max(c_scores)))
    if cs_low >= cs_high:
        raise ValueError("No propensity common-support overlap between treated and control units.")

    in_support_mask = (prop_scores >= cs_low) & (prop_scores <= cs_high)
    work["in_common_support"] = in_support_mask

    treated_in_support_idx = np.where((treated == 1) & in_support_mask)[0]
    control_in_support_idx = np.where((treated == 0) & in_support_mask)[0]

    dropped_oos_treated = n_treated_before - int(len(treated_in_support_idx))
    dropped_oos_control = n_control_before - int(len(control_in_support_idx))

    if len(treated_in_support_idx) == 0 or len(control_in_support_idx) == 0:
        raise ValueError("Common-support trimming left zero treated or zero control units.")

    # Standardize confounders + propensity logit within the common-support sample for Mahalanobis distance
    cs_indices = np.concatenate([treated_in_support_idx, control_in_support_idx])
    logit_cs = prop_logit[cs_indices]
    logit_sd = max(float(np.std(logit_cs, ddof=1)) if len(logit_cs) > 1 else 1.0, 1e-6)
    caliper_logit = float(caliper_sd) * logit_sd

    logit_std_all = (prop_logit - float(np.mean(logit_cs))) / logit_sd
    match_matrix = np.column_stack([x_std, logit_std_all])

    cov = np.cov(match_matrix[cs_indices], rowvar=False)
    cov = np.atleast_2d(cov) + 1e-4 * np.eye(match_matrix.shape[1])
    inv_cov = np.linalg.pinv(cov)

    m_treated = match_matrix[treated_in_support_idx]
    m_control = match_matrix[control_in_support_idx]
    d_mahal = cdist(m_treated, m_control, metric="mahalanobis", VI=inv_cov)
    d_logit = np.abs(
        prop_logit[treated_in_support_idx][:, None] - prop_logit[control_in_support_idx][None, :]
    )

    eligible = (d_logit <= caliper_logit) & (d_mahal <= float(max_mahalanobis))
    applied_exact_cols: list[str] = []
    for col in exact_match_cols:
        if col in work.columns:
            t_vals = work[col].to_numpy()[treated_in_support_idx]
            c_vals = work[col].to_numpy()[control_in_support_idx]
            eligible = eligible & (t_vals[:, None] == c_vals[None, :])
            applied_exact_cols.append(col)

    n_t = len(treated_in_support_idx)
    n_c = len(control_in_support_idx)

    # Optimal 1:1 bipartite matching with dummy unmatched columns to strictly enforce calipers
    unmatched_cost = 1e6
    ineligible_cost = 1e9
    cost_matrix = np.full((n_t, n_c + n_t), unmatched_cost, dtype=float)
    cost_matrix[:, :n_c] = np.where(eligible, d_mahal, ineligible_cost)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_rows: list[int] = []
    pair_ids: list[int] = []
    pair_counter = 0
    for r, c in zip(row_ind, col_ind):
        if c < n_c and eligible[r, c]:
            pair_counter += 1
            matched_rows.append(int(treated_in_support_idx[r]))
            pair_ids.append(pair_counter)
            matched_rows.append(int(control_in_support_idx[c]))
            pair_ids.append(pair_counter)

    if pair_counter == 0:
        raise ValueError("No treated/control pairs satisfied the matching caliper.")

    matched_panel = work.iloc[matched_rows].copy().reset_index(drop=True)
    matched_panel["match_pair_id"] = pair_ids
    common_support_panel = work.loc[in_support_mask].copy().reset_index(drop=True)

    dropped_caliper_treated = n_t - pair_counter
    dropped_unmatched_control = n_c - pair_counter

    balance = compute_covariate_balance(work, matched_panel, confounders=confounders)

    sample_counts = {
        "total_qualified": int(len(work)),
        "treated_before": n_treated_before,
        "control_before": n_control_before,
        "treated_in_support": int(n_t),
        "control_in_support": int(n_c),
        "dropped_out_of_support_treated": int(dropped_oos_treated),
        "dropped_out_of_support_control": int(dropped_oos_control),
        "dropped_caliper_treated": int(dropped_caliper_treated),
        "dropped_unmatched_control": int(dropped_unmatched_control),
        "matched_pairs": int(pair_counter),
        "matched_treated": int(pair_counter),
        "matched_control": int(pair_counter),
        "matched_total": int(len(matched_panel)),
    }

    matching_diagnostics = {
        "method": "optimal_1to1_mahalanobis_within_propensity_caliper",
        "confounders": list(confounders),
        "exact_match_cols": applied_exact_cols,
        "caliper_sd_propensity_logit": float(caliper_sd),
        "caliper_logit_value": float(caliper_logit),
        "max_mahalanobis": float(max_mahalanobis),
        "common_support_bounds": [float(cs_low), float(cs_high)],
        "propensity_summary": {
            "treated_mean_before": float(np.mean(t_scores)),
            "control_mean_before": float(np.mean(c_scores)),
            "treated_mean_after": float(
                np.mean(matched_panel.loc[matched_panel["treated"] == 1, "propensity_score"])
            ),
            "control_mean_after": float(
                np.mean(matched_panel.loc[matched_panel["treated"] == 0, "propensity_score"])
            ),
        },
    }

    return {
        "full_panel": work,
        "common_support_panel": common_support_panel,
        "matched_panel": matched_panel,
        "sample_counts": sample_counts,
        "covariate_balance": balance,
        "matching_diagnostics": matching_diagnostics,
    }


def _fit_twfe_did(
    panel: pd.DataFrame,
    pre_col: str,
    post_col: str,
    *,
    control_pre_col: str | None = None,
    control_post_col: str | None = None,
) -> dict[str, Any]:
    """Two-Way Fixed Effects DiD via within-unit demeaning and pitcher-clustered OLS."""
    required = ["pitcher_id", "treated", pre_col, post_col]
    if control_pre_col is not None and control_post_col is not None:
        required.extend([control_pre_col, control_post_col])

    valid = panel[required].dropna().copy()
    n_treated = int((valid["treated"] == 1).sum())
    n_control = int((valid["treated"] == 0).sum())
    if n_treated < 2 or n_control < 2:
        return {
            "att": None,
            "se": None,
            "t_stat": None,
            "p_value": None,
            "ci_low": None,
            "ci_high": None,
            "n_treated": n_treated,
            "n_control": n_control,
            "n_clusters": int(len(valid)),
            "n_obs": int(2 * len(valid)),
        }

    pids = valid["pitcher_id"].to_numpy()
    treated = valid["treated"].to_numpy(dtype=float)
    y_pre = valid[pre_col].to_numpy(dtype=float)
    y_post = valid[post_col].to_numpy(dtype=float)

    long_data: dict[str, Any] = {
        "pitcher_id": np.concatenate([pids, pids]),
        "post": np.concatenate([np.zeros(len(valid)), np.ones(len(valid))]),
        "treated_post": np.concatenate([np.zeros(len(valid)), treated]),
        "y": np.concatenate([y_pre, y_post]),
    }
    regressors = ["post", "treated_post"]

    if control_pre_col is not None and control_post_col is not None:
        long_data["control_var"] = np.concatenate(
            [
                valid[control_pre_col].to_numpy(dtype=float),
                valid[control_post_col].to_numpy(dtype=float),
            ]
        )
        regressors.append("control_var")

    long_df = pd.DataFrame(long_data)
    cols_to_demean = ["y", *regressors]
    demeaned = long_df[cols_to_demean] - long_df.groupby("pitcher_id")[cols_to_demean].transform("mean")

    model = sm.OLS(demeaned["y"], demeaned[regressors]).fit(
        cov_type="cluster",
        cov_kwds={"groups": long_df["pitcher_id"].to_numpy()},
    )
    ci = model.conf_int(alpha=0.05)

    result: dict[str, Any] = {
        "att": float(model.params["treated_post"]),
        "se": float(model.bse["treated_post"]),
        "t_stat": float(model.tvalues["treated_post"]),
        "p_value": float(model.pvalues["treated_post"]),
        "ci_low": float(ci.loc["treated_post", 0]),
        "ci_high": float(ci.loc["treated_post", 1]),
        "n_treated": n_treated,
        "n_control": n_control,
        "n_clusters": int(len(valid)),
        "n_obs": int(len(long_df)),
        "se_type": "cluster_pitcher_id",
    }
    if "control_var" in regressors:
        result["velocity_coef"] = float(model.params["control_var"])
        result["velocity_se"] = float(model.bse["control_var"])
        result["velocity_p_value"] = float(model.pvalues["control_var"])
    return result


def _fit_crossfitted_aipw(
    panel: pd.DataFrame,
    pre_col: str,
    post_col: str,
    *,
    confounders: tuple[str, ...] = MATCHING_CONFOUNDERS,
    extra_outcome_covariates: tuple[str, ...] = (),
    n_splits: int = 5,
    propensity_clip: tuple[float, float] = DEFAULT_PROPENSITY_CLIP,
    seed: int = 42,
) -> dict[str, Any]:
    """Cross-fitted Doubly Robust ATT on delta Y = Y_post - Y_pre (Sant'Anna & Zhao 2020)."""
    needed_cols = list(dict.fromkeys(["treated", pre_col, post_col, *confounders, *extra_outcome_covariates]))
    valid = panel[needed_cols].dropna(subset=["treated", pre_col, post_col]).copy().reset_index(drop=True)
    d = valid["treated"].to_numpy(dtype=int)
    n = len(valid)
    n_treated = int(np.sum(d == 1))
    n_control = int(np.sum(d == 0))

    if n_treated < 2 or n_control < 2:
        return {
            "att": None,
            "se": None,
            "z_stat": None,
            "p_value": None,
            "ci_low": None,
            "ci_high": None,
            "n_treated": n_treated,
            "n_control": n_control,
            "n_total": n,
        }

    dy = valid[post_col].to_numpy(dtype=float) - valid[pre_col].to_numpy(dtype=float)
    x_prop = valid[list(confounders)].to_numpy(dtype=float)
    outcome_cols = list(confounders) + [c for c in extra_outcome_covariates if c not in confounders]
    x_out = valid[outcome_cols].to_numpy(dtype=float)

    effective_splits = min(int(n_splits), n_treated, n_control)
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)

    e_hat_raw = np.empty(n, dtype=float)
    m0_hat = np.empty(n, dtype=float)

    for train_idx, val_idx in skf.split(x_prop, d):
        d_tr = d[train_idx]
        prop_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
            ]
        )
        prop_pipe.fit(x_prop[train_idx], d_tr)
        e_hat_raw[val_idx] = prop_pipe.predict_proba(x_prop[val_idx])[:, 1]

        ctrl_train = train_idx[d_tr == 0]
        out_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=10.0)),
            ]
        )
        out_pipe.fit(x_out[ctrl_train], dy[ctrl_train])
        m0_hat[val_idx] = out_pipe.predict(x_out[val_idx])

    clip_lo, clip_hi = propensity_clip
    clipped_mask = (e_hat_raw < clip_lo) | (e_hat_raw > clip_hi)
    e_hat = np.clip(e_hat_raw, clip_lo, clip_hi)

    d_float = d.astype(float)
    w1 = d_float / float(np.mean(d_float))
    raw_w0 = (1.0 - d_float) * (e_hat / (1.0 - e_hat))
    mean_raw_w0 = float(np.mean(raw_w0))
    if mean_raw_w0 <= 1e-12:
        raise ValueError("AIPW control propensity weights collapsed to zero.")
    w0 = raw_w0 / mean_raw_w0

    resid = dy - m0_hat
    theta1 = float(np.mean(w1 * resid))
    theta0 = float(np.mean(w0 * resid))
    att = theta1 - theta0

    # Hajek-normalized efficient influence function for DR-DiD ATT
    psi = w1 * (resid - theta1) - w0 * (resid - theta0)
    se = float(math.sqrt(float(np.sum(psi ** 2)) / (n * (n - 1)))) if n > 1 else float("nan")
    z_crit = float(norm.ppf(0.975))
    if se > 1e-12:
        z_stat = att / se
        p_value = float(2.0 * norm.sf(abs(z_stat)))
    else:
        z_stat = 0.0
        p_value = 1.0

    return {
        "att": float(att),
        "se": float(se),
        "z_stat": float(z_stat),
        "p_value": float(p_value),
        "ci_low": float(att - z_crit * se),
        "ci_high": float(att + z_crit * se),
        "n_treated": n_treated,
        "n_control": n_control,
        "n_total": int(n),
        "n_folds": int(effective_splits),
        "propensity_clip": [float(clip_lo), float(clip_hi)],
        "propensity_clipped_share": float(np.mean(clipped_mask)),
        "se_type": "analytical_influence_function",
    }


def estimate_did_and_aipw(
    matched_panel: pd.DataFrame,
    *,
    common_support_panel: pd.DataFrame | None = None,
    confounders: tuple[str, ...] = MATCHING_CONFOUNDERS,
    n_splits: int = 5,
    propensity_clip: tuple[float, float] = DEFAULT_PROPENSITY_CLIP,
    seed: int = 42,
) -> dict[str, Any]:
    """Run TWFE DiD (matched), velocity-controlled TWFE DiD, and cross-fitted DR AIPW."""
    aipw_source = common_support_panel if common_support_panel is not None else matched_panel
    has_velo = (
        "pre_fastball_velocity" in matched_panel.columns
        and "post_fastball_velocity" in matched_panel.columns
    )
    if has_velo and "delta_fastball_velocity" not in aipw_source.columns:
        aipw_source = aipw_source.copy()
        aipw_source["delta_fastball_velocity"] = (
            aipw_source["post_fastball_velocity"] - aipw_source["pre_fastball_velocity"]
        )

    results: dict[str, Any] = {}
    for outcome_name, pre_col, post_col in PRIMARY_OUTCOMES:
        if pre_col not in matched_panel.columns or post_col not in matched_panel.columns:
            continue

        did = _fit_twfe_did(matched_panel, pre_col, post_col)
        if has_velo:
            did_velo = _fit_twfe_did(
                matched_panel,
                pre_col,
                post_col,
                control_pre_col="pre_fastball_velocity",
                control_post_col="post_fastball_velocity",
            )
        else:
            did_velo = None

        aipw = _fit_crossfitted_aipw(
            aipw_source,
            pre_col,
            post_col,
            confounders=confounders,
            n_splits=n_splits,
            propensity_clip=propensity_clip,
            seed=seed,
        )
        aipw_velo = (
            _fit_crossfitted_aipw(
                aipw_source,
                pre_col,
                post_col,
                confounders=confounders,
                extra_outcome_covariates=("delta_fastball_velocity",),
                n_splits=n_splits,
                propensity_clip=propensity_clip,
                seed=seed,
            )
            if has_velo
            else None
        )

        # Unadjusted raw difference-in-differences on matched panel for reference
        delta = matched_panel[post_col] - matched_panel[pre_col]
        t_mask = matched_panel["treated"] == 1
        outcome_sd = float(np.std(delta.dropna().to_numpy(dtype=float), ddof=1)) if delta.notna().sum() > 1 else None

        results[outcome_name] = {
            "direction": "higher_is_better" if outcome_name == "whiff_rate" else "lower_is_better",
            "treated_pre_mean": float(matched_panel.loc[t_mask, pre_col].mean()),
            "treated_post_mean": float(matched_panel.loc[t_mask, post_col].mean()),
            "control_pre_mean": float(matched_panel.loc[~t_mask, pre_col].mean()),
            "control_post_mean": float(matched_panel.loc[~t_mask, post_col].mean()),
            "delta_outcome_sd": outcome_sd,
            "did": did,
            "did_velocity_controlled": did_velo,
            "aipw": aipw,
            "aipw_velocity_controlled": aipw_velo,
        }

    return results


def compute_e_value(
    *,
    estimate: float | None,
    ci_low: float | None,
    ci_high: float | None,
    outcome_sd: float | None,
) -> dict[str, Any]:
    """VanderWeele & Ding (2017) E-value for continuous outcomes via RR = exp(0.91 * d)."""
    if (
        estimate is None
        or ci_low is None
        or ci_high is None
        or outcome_sd is None
        or not math.isfinite(estimate)
        or not math.isfinite(ci_low)
        or not math.isfinite(ci_high)
        or not math.isfinite(outcome_sd)
        or outcome_sd <= 1e-12
    ):
        return {
            "cohens_d": None,
            "approx_rr_point": 1.0,
            "approx_rr_ci": 1.0,
            "e_value_point": 1.0,
            "e_value_ci": 1.0,
            "outcome_sd": outcome_sd,
        }

    def _rr_to_evalue(rr: float) -> float:
        rr_clamped = max(float(rr), 1.0)
        return float(rr_clamped + math.sqrt(rr_clamped * (rr_clamped - 1.0)))

    cohens_d = abs(float(estimate)) / float(outcome_sd)
    rr_point = math.exp(0.91 * cohens_d)
    e_point = _rr_to_evalue(rr_point)

    if float(ci_low) <= 0.0 <= float(ci_high):
        rr_ci = 1.0
        e_ci = 1.0
    else:
        bound = min(abs(float(ci_low)), abs(float(ci_high)))
        d_ci = bound / float(outcome_sd)
        rr_ci = math.exp(0.91 * d_ci)
        e_ci = _rr_to_evalue(rr_ci)

    return {
        "cohens_d": float(cohens_d),
        "approx_rr_point": float(rr_point),
        "approx_rr_ci": float(rr_ci),
        "e_value_point": max(float(e_point), 1.0),
        "e_value_ci": max(float(e_ci), 1.0),
        "outcome_sd": float(outcome_sd),
    }


def run_refutation_suite(
    matched_panel: pd.DataFrame,
    estimates: dict[str, Any],
    *,
    alpha: float = 0.05,
    pre_split_date: str = DEFAULT_PRE_SPLIT_DATE,
    placebo_cutoff_date: str = DEFAULT_PLACEBO_CUTOFF_DATE,
) -> dict[str, Any]:
    """Run pre-trend, mid-2025 placebo-date, negative-control, and E-value refutations."""
    pre_trend: dict[str, Any] = {"split_date": pre_split_date}
    pre_trend_passes: list[bool] = []
    for outcome_name, _, _ in PRIMARY_OUTCOMES:
        h1_col = f"pre_h1_{outcome_name}"
        h2_col = f"pre_h2_{outcome_name}"
        if h1_col in matched_panel.columns and h2_col in matched_panel.columns:
            res = _fit_twfe_did(matched_panel, h1_col, h2_col)
            passed = (res["p_value"] is not None) and (res["p_value"] >= alpha)
            res["passed"] = bool(passed)
            pre_trend[outcome_name] = res
            if res["p_value"] is not None:
                pre_trend_passes.append(bool(passed))

    placebo_date: dict[str, Any] = {
        "cutoff_date": placebo_cutoff_date,
        "window_end": pre_split_date,
    }
    placebo_passes: list[bool] = []
    for outcome_name, _, _ in PRIMARY_OUTCOMES:
        p_pre = f"placebo_pre_{outcome_name}"
        p_post = f"placebo_post_{outcome_name}"
        if p_pre in matched_panel.columns and p_post in matched_panel.columns:
            res = _fit_twfe_did(matched_panel, p_pre, p_post)
            passed = (res["p_value"] is not None) and (res["p_value"] >= alpha)
            res["passed"] = bool(passed)
            placebo_date[outcome_name] = res
            if res["p_value"] is not None:
                placebo_passes.append(bool(passed))

    negative_control: dict[str, Any] = {}
    neg_passes: list[bool] = []
    for outcome_name, pre_col, post_col in NEGATIVE_CONTROL_OUTCOMES:
        if pre_col in matched_panel.columns and post_col in matched_panel.columns:
            res = _fit_twfe_did(matched_panel, pre_col, post_col)
            passed = (res["p_value"] is not None) and (res["p_value"] >= alpha)
            res["passed"] = bool(passed)
            negative_control[outcome_name] = res
            if res["p_value"] is not None:
                neg_passes.append(bool(passed))

    sensitivity: dict[str, Any] = {}
    for outcome_name, pre_col, post_col in PRIMARY_OUTCOMES:
        if outcome_name not in estimates:
            continue
        out_block = estimates[outcome_name]
        did = out_block["did"]
        aipw = out_block["aipw"]
        outcome_sd = out_block.get("delta_outcome_sd")
        if outcome_sd is None and pre_col in matched_panel.columns and post_col in matched_panel.columns:
            delta = (matched_panel[post_col] - matched_panel[pre_col]).dropna().to_numpy(dtype=float)
            outcome_sd = float(np.std(delta, ddof=1)) if len(delta) > 1 else None

        did_ev = compute_e_value(
            estimate=did.get("att"),
            ci_low=did.get("ci_low"),
            ci_high=did.get("ci_high"),
            outcome_sd=outcome_sd,
        )
        aipw_ev = compute_e_value(
            estimate=aipw.get("att"),
            ci_low=aipw.get("ci_low"),
            ci_high=aipw.get("ci_high"),
            outcome_sd=outcome_sd,
        )
        sensitivity[outcome_name] = {
            **did_ev,
            "based_on": "did",
            "aipw": aipw_ev,
        }

    pre_trend_ok = bool(pre_trend_passes) and all(pre_trend_passes)
    placebo_ok = bool(placebo_passes) and all(placebo_passes)
    neg_ok = bool(neg_passes) and all(neg_passes)

    return {
        "alpha": float(alpha),
        "pre_trend": pre_trend,
        "placebo_date": placebo_date,
        "negative_control": negative_control,
        "sensitivity": sensitivity,
        "summary": {
            "pre_trend_passed": pre_trend_ok,
            "placebo_date_passed": placebo_ok,
            "negative_control_passed": neg_ok,
            "all_refutations_passed": bool(pre_trend_ok and placebo_ok and neg_ok),
        },
    }


def _classify_outcome_verdict(
    outcome_block: dict[str, Any],
    *,
    alpha: float = 0.05,
) -> str:
    did = outcome_block.get("did") or {}
    did_v = outcome_block.get("did_velocity_controlled") or {}
    aipw = outcome_block.get("aipw") or {}

    did_p = did.get("p_value")
    aipw_p = aipw.get("p_value")
    did_att = did.get("att")
    aipw_att = aipw.get("att")

    if did_p is None or aipw_p is None or did_att is None or aipw_att is None:
        return "insufficient_data"

    did_sig = did_p < alpha
    aipw_sig = aipw_p < alpha
    same_sign = (did_att * aipw_att) > 0.0

    if did_sig and aipw_sig and same_sign:
        if did_v and did_v.get("p_value") is not None and did_v["p_value"] >= alpha:
            return "attenuated_after_velocity_control"
        return "statistically_significant"
    if did_sig or aipw_sig:
        return "mixed_across_estimators"
    return "indistinguishable_from_null"


def build_interpretation(
    sample_counts: dict[str, Any],
    balance: dict[str, Any],
    estimates: dict[str, Any],
    refutations: dict[str, Any],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Generate an honest, evidence-bound causal interpretation block."""
    whiff_verdict = (
        _classify_outcome_verdict(estimates["whiff_rate"], alpha=alpha)
        if "whiff_rate" in estimates
        else "insufficient_data"
    )
    rv_verdict = (
        _classify_outcome_verdict(estimates["run_value_per_100"], alpha=alpha)
        if "run_value_per_100" in estimates
        else "insufficient_data"
    )
    ref_summary = refutations.get("summary", {})
    all_refs_passed = bool(ref_summary.get("all_refutations_passed", False))

    parts: list[str] = []
    if "whiff_rate" in estimates:
        w_did = estimates["whiff_rate"]["did"]
        w_aipw = estimates["whiff_rate"]["aipw"]
        if whiff_verdict == "statistically_significant":
            parts.append(
                f"Adding a qualifying pitch is associated with a statistically significant "
                f"whiff-rate ATT (DiD {w_did['att']:+.4f}, p={w_did['p_value']:.4f}; "
                f"AIPW {w_aipw['att']:+.4f}, p={w_aipw['p_value']:.4f})."
            )
        elif whiff_verdict == "attenuated_after_velocity_control":
            w_dv = estimates["whiff_rate"]["did_velocity_controlled"]
            parts.append(
                f"Baseline DiD ({w_did['att']:+.4f}) and AIPW ({w_aipw['att']:+.4f}) show a "
                f"whiff-rate shift, but controlling for concurrent fastball velocity change "
                f"attenuates the estimate ({w_dv['att']:+.4f}, p={w_dv['p_value']:.4f})."
            )
        elif whiff_verdict == "mixed_across_estimators":
            parts.append(
                f"Whiff-rate estimates are mixed across estimators (DiD {w_did['att']:+.4f}, "
                f"p={w_did['p_value']:.4f}; AIPW {w_aipw['att']:+.4f}, p={w_aipw['p_value']:.4f}) "
                f"and do not support a strong standalone causal claim."
            )
        else:
            parts.append(
                f"The estimated whiff-rate ATT is statistically indistinguishable from null "
                f"(DiD {w_did['att']:+.4f}, p={w_did['p_value']:.4f}; "
                f"AIPW {w_aipw['att']:+.4f}, p={w_aipw['p_value']:.4f})."
            )

    if "run_value_per_100" in estimates:
        r_did = estimates["run_value_per_100"]["did"]
        r_aipw = estimates["run_value_per_100"]["aipw"]
        if rv_verdict == "statistically_significant":
            parts.append(
                f"Run value per 100 pitches also shifts significantly "
                f"(DiD {r_did['att']:+.3f}, p={r_did['p_value']:.4f}; "
                f"AIPW {r_aipw['att']:+.3f}, p={r_aipw['p_value']:.4f}; negative favors pitcher)."
            )
        else:
            parts.append(
                f"Run value per 100 pitches is {rv_verdict.replace('_', ' ')} "
                f"(DiD {r_did['att']:+.3f}, p={r_did['p_value']:.4f}; "
                f"AIPW {r_aipw['att']:+.3f}, p={r_aipw['p_value']:.4f})."
            )

    if all_refs_passed:
        parts.append(
            "All pre-trend, mid-2025 placebo-date, and negative-control kinematic refutation "
            "checks returned null effects (p >= 0.05), consistent with parallel trends."
        )
    else:
        failed_checks = [
            name
            for name, key in (
                ("pre-trend", "pre_trend_passed"),
                ("placebo-date", "placebo_date_passed"),
                ("negative-control", "negative_control_passed"),
            )
            if not ref_summary.get(key, False)
        ]
        parts.append(
            f"Caution: one or more falsification checks did not pass ({', '.join(failed_checks)}), "
            f"weakening causal identification."
        )

    caveats = [
        "Observational quasi-experiment: pitchers self-select into pitch-design changes based on unmeasured coaching, biomechanics, or health factors.",
        f"Matched sample size ({sample_counts['matched_treated']} treated, {sample_counts['matched_control']} control pairs) limits power to detect small (<1 pp) whiff-rate or run-value shifts.",
        "Any common 2025-to-2026 league-wide shift (including 2026 Statcast/ABS alignment) is absorbed by the period fixed effect, assuming symmetric impact across matched groups.",
    ]
    if not balance.get("balanced_under_0_10", False):
        caveats.append(
            f"Post-matching max |SMD| is {balance['max_abs_smd_after']:.3f} (>= 0.10); residual covariate imbalance remains possible."
        )

    return {
        "whiff_rate_verdict": whiff_verdict,
        "run_value_per_100_verdict": rv_verdict,
        "all_refutations_passed": all_refs_passed,
        "summary": " ".join(parts),
        "caveats": caveats,
    }


def _summarize_added_pitch_types(panel: pd.DataFrame) -> list[dict[str, Any]]:
    if "primary_added_pitch" not in panel.columns:
        return []
    treated_df = panel[panel["treated"] == 1]
    counts = (
        treated_df["primary_added_pitch"]
        .dropna()
        .value_counts()
    )
    return [
        {"pitch_type": str(pt), "pitchers": int(cnt)}
        for pt, cnt in counts.items()
    ]


def run_causal_study_from_panel(
    panel: pd.DataFrame,
    *,
    confounders: tuple[str, ...] = MATCHING_CONFOUNDERS,
    caliper_sd: float = 0.25,
    max_mahalanobis: float = 4.5,
    n_splits: int = 5,
    propensity_clip: tuple[float, float] = DEFAULT_PROPENSITY_CLIP,
    pre_season: int = DEFAULT_PRE_SEASON,
    post_season: int = DEFAULT_POST_SEASON,
    min_pitches: int = DEFAULT_MIN_PITCHES,
    min_new_usage: float = DEFAULT_MIN_NEW_USAGE,
    max_pre_usage: float = DEFAULT_MAX_PRE_USAGE,
    min_new_pitches: int = DEFAULT_MIN_NEW_PITCHES,
    pre_split_date: str = DEFAULT_PRE_SPLIT_DATE,
    placebo_cutoff_date: str = DEFAULT_PLACEBO_CUTOFF_DATE,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the complete matching, DiD/AIPW estimation, refutation, and interpretation pipeline."""
    matched = match_pitcher_panel(
        panel,
        confounders=confounders,
        caliper_sd=caliper_sd,
        max_mahalanobis=max_mahalanobis,
        seed=seed,
    )
    estimates = estimate_did_and_aipw(
        matched["matched_panel"],
        common_support_panel=matched["common_support_panel"],
        confounders=confounders,
        n_splits=n_splits,
        propensity_clip=propensity_clip,
        seed=seed,
    )
    refutations = run_refutation_suite(
        matched["matched_panel"],
        estimates,
        pre_split_date=pre_split_date,
        placebo_cutoff_date=placebo_cutoff_date,
    )
    interpretation = build_interpretation(
        matched["sample_counts"],
        matched["covariate_balance"],
        estimates,
        refutations,
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_design": {
            "pre_season": int(pre_season),
            "post_season": int(post_season),
            "min_pitches_per_season": int(min_pitches),
            "treatment_definition": {
                "min_post_usage": float(min_new_usage),
                "max_pre_usage": float(max_pre_usage),
                "min_post_pitches": int(min_new_pitches),
            },
            "pre_trend_split_date": pre_split_date,
            "placebo_cutoff_date": placebo_cutoff_date,
            "seed": int(seed),
        },
        "sample_counts": matched["sample_counts"],
        "added_pitch_breakdown": _summarize_added_pitch_types(matched["full_panel"]),
        "matching": matched["matching_diagnostics"],
        "covariate_balance": matched["covariate_balance"],
        "estimators": estimates,
        "refutations": refutations,
        "interpretation": interpretation,
    }
    return _sanitize_json(payload)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description=(
            "Run quasi-experimental causal inference study (DiD + cross-fitted AIPW + "
            "refutation suite) for MLB pitch arsenal additions (2025 -> 2026)."
        )
    )
    parser.add_argument(
        "--config",
        default="config/pipeline_config.json",
        help="Path to pipeline configuration JSON.",
    )
    parser.add_argument(
        "--output",
        default="outputs/models/causal_study.json",
        help="Destination JSON path for causal study artifacts.",
    )
    parser.add_argument(
        "--min-pitches",
        type=int,
        default=DEFAULT_MIN_PITCHES,
        help="Minimum pitches required in both pre (2025) and post (2026) seasons.",
    )
    parser.add_argument(
        "--min-new-usage",
        type=float,
        default=DEFAULT_MIN_NEW_USAGE,
        help="Minimum 2026 usage share for a newly added pitch type.",
    )
    parser.add_argument(
        "--max-pre-usage",
        type=float,
        default=DEFAULT_MAX_PRE_USAGE,
        help="Maximum 2025 usage share allowed for a pitch type to count as newly added.",
    )
    parser.add_argument(
        "--min-new-pitches",
        type=int,
        default=DEFAULT_MIN_NEW_PITCHES,
        help="Minimum 2026 pitch count thrown for the newly added pitch type.",
    )
    parser.add_argument(
        "--caliper-sd",
        type=float,
        default=0.25,
        help="Propensity-logit caliper width in standard deviations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for propensity/AIPW cross-fitting.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    database_path = project_path(config["paths"]["database"])
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_path(args.output)

    panel = build_pitcher_panel(
        database_path,
        min_pitches=args.min_pitches,
        min_new_usage=args.min_new_usage,
        max_pre_usage=args.max_pre_usage,
        min_new_pitches=args.min_new_pitches,
    )
    payload = run_causal_study_from_panel(
        panel,
        caliper_sd=args.caliper_sd,
        min_pitches=args.min_pitches,
        min_new_usage=args.min_new_usage,
        max_pre_usage=args.max_pre_usage,
        min_new_pitches=args.min_new_pitches,
        seed=args.seed,
    )
    payload["config_path"] = str(args.config)
    payload["database_path"] = str(database_path)

    _write_strict_json(payload, output_path)
    counts = payload["sample_counts"]
    whiff_did = payload["estimators"]["whiff_rate"]["did"]
    print(
        f"Causal study complete -> {output_path} "
        f"(qualified={counts['total_qualified']}, matched_pairs={counts['matched_pairs']}, "
        f"max_smd_after={payload['covariate_balance']['max_abs_smd_after']:.3f}, "
        f"whiff_did={whiff_did['att']:+.4f}, p={whiff_did['p_value']:.4f})"
    )
    return payload


if __name__ == "__main__":
    main()
