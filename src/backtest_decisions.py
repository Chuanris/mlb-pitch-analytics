"""Offline streaming decision policy backtest and 2025-to-2026 Draft Board validation.

Strict anti-leakage design:
1. Streaming waiver-pool exclusion identifies top-N season-volume aces strictly from
   games with ``game_date < week_start`` for each ISO week in the test window.
2. Heuristic stream scores compute pitcher skill, opponent matchup, and park contact
   suppression signals strictly from prior-day games (``< game_date``) and cross-sectional
   percentiles strictly within each test week.
3. The learned RidgeCV policy fits its target standardization, imputation, scaling,
   and regularization weights strictly on validation starts (``validation_start <= date < test_start``)
   and never observes test-window labels.
4. Cross-season Draft Board backtesting scores 2025 qualified pitchers using only 2025
   data, within-2025 H1->H2 split-half stability weights, and strictly 2025 OOF predictions,
   then evaluates realized 2026 performance and YoY cohort changes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.build_start_forecast import (
    chronological_predictions,
    evaluate_backtest,
    load_pitch_model_daily_aggregates,
)
from src.common import load_config, project_path
from src.model_stats import cluster_bootstrap_metric_diff


STREAMING_POLICIES: tuple[str, ...] = (
    "naive_observed_k",
    "heuristic_stream_score",
    "model_k_forecast",
    "learned_ridge_policy",
)
STREAMING_METRICS: tuple[str, ...] = (
    "strikeouts",
    "k_minus_bb_rate",
    "hard_hit_rate_allowed",
    "run_value_per_100",
)
DRAFT_BOARD_VARIANTS: tuple[str, ...] = (
    "original_draft_board",
    "stability_weighted_observed",
    "oof_model_enhanced",
)
DRAFT_BOARD_TARGETS: tuple[str, ...] = (
    "whiff_rate",
    "k_minus_bb_rate",
    "run_value_per_100",
    "composite_2026_skill",
)

# Exact mirror of dashboard/src/content/dashboard/draft-board.js DRAFT_RULES.
DRAFT_RULES: dict[str, Any] = {
    "minimum_pitches": 500,
    "starter_batters_faced": 350,
    "prior_minimum_swings": 150,
    "prior_minimum_fastballs": 150,
    "whiff_change_pp": 3.0,
    "velocity_change_mph": 1.0,
    "stuff_gap_pp": 2.0,
    "new_pitch_usage": 0.08,
    "new_pitch_prior_usage": 0.02,
    "new_pitch_prior_minimum_pitches": 300,
    "weights": {
        "whiff": 0.40,
        "hard_hit": 0.25,
        "chase": 0.20,
        "zone": 0.15,
    },
}

OOF_ENHANCED_WEIGHTS: dict[str, float] = {
    "expected_whiff_rate": 0.35,
    "stuff_plus": 0.30,
    "chase_rate": 0.20,
    "zone_rate": 0.15,
}

RIDGE_CANDIDATE_FEATURES: tuple[str, ...] = (
    "predicted_k",
    "expected_batters_faced",
    "pitcher_k_rate",
    "opponent_k_rate",
    "opponent_hand_k_rate",
    "park_k_factor",
    "expected_whiff_rate",
    "expected_hard_hit_rate",
    "stuff_plus",
    "location_plus",
    "pitching_plus",
    "prior_ff_velocity",
    "ff_velo_trend",
    "days_rest",
    "prior_starts",
    "prior_pitcher_k_minus_bb_rate",
    "prior_pitcher_walk_rate",
    "prior_pitcher_chase_rate",
)

THIRTY_DAYS = pd.Timedelta(days=30)

APPEARANCE_OUTCOMES_SQL = """
WITH ordered AS (
    SELECT *, FIRST_VALUE(pitcher_id) OVER (
        PARTITION BY game_pk, pitcher_team ORDER BY at_bat_number, pitch_number
    ) AS first_pitcher
    FROM silver.fact_pitch
), appearances AS (
    SELECT
        game_pk,
        game_date,
        ANY_VALUE(season) AS season,
        pitcher_id,
        pitcher_team,
        ANY_VALUE(pitcher_name) AS pitcher_name,
        ANY_VALUE(batter_team) AS opponent_team,
        ANY_VALUE(pitcher_throws) AS pitcher_throws,
        BOOL_OR(pitcher_id = first_pitcher) AS is_starter,
        COUNT(*)::BIGINT AS pitches,
        COUNT(*) FILTER (
            WHERE plate_appearance_event IS NOT NULL
              AND plate_appearance_event <> 'truncated_pa'
        )::BIGINT AS batters_faced,
        SUM(CASE WHEN plate_appearance_event IN ('strikeout', 'strikeout_double_play') THEN 1 ELSE 0 END)::BIGINT AS strikeouts,
        SUM(CASE WHEN plate_appearance_event = 'walk' THEN 1 ELSE 0 END)::BIGINT AS walks,
        SUM(CASE WHEN plate_appearance_event IN ('single', 'double', 'triple', 'home_run') THEN 1 ELSE 0 END)::BIGINT AS hits_allowed,
        SUM(CASE WHEN plate_appearance_event = 'home_run' THEN 1 ELSE 0 END)::BIGINT AS home_runs_allowed,
        SUM(swing_flag)::BIGINT AS swings,
        SUM(whiff_flag)::BIGINT AS whiffs,
        SUM(chase_flag)::BIGINT AS chases,
        SUM(in_zone_flag)::BIGINT AS in_zone_pitches,
        SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END)::BIGINT AS out_of_zone_pitches,
        SUM(batted_ball_flag)::BIGINT AS batted_balls,
        COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL)::BIGINT AS measured_batted_balls,
        SUM(COALESCE(hard_hit_flag, 0))::BIGINT AS hard_hits,
        SUM(COALESCE(delta_run_exp, 0.0))::DOUBLE AS delta_run_exp,
        COALESCE(
            AVG(release_speed) FILTER (WHERE pitch_type = 'FF'),
            AVG(release_speed) FILTER (WHERE pitch_family = 'Fastball')
        ) AS avg_ff_velocity
    FROM ordered
    GROUP BY game_pk, game_date, pitcher_id, pitcher_team
)
SELECT a.*, c.game_datetime_utc, c.venue_id
FROM appearances a
JOIN silver.fact_game_context c USING (game_pk)
WHERE c.game_status IN ('Final', 'Game Over', 'Completed Early')
ORDER BY a.game_date, a.game_pk, a.pitcher_id
"""

SEASON_PITCHER_SUMMARY_SQL = """
SELECT
    season,
    pitcher_id,
    ARG_MAX(pitcher_name, game_date) AS pitcher_name,
    COUNT(*)::BIGINT AS pitches,
    COUNT(*) FILTER (WHERE count_state = 'First Pitch')::BIGINT AS batters_faced,
    COUNT(*) FILTER (
        WHERE plate_appearance_event IS NOT NULL
          AND plate_appearance_event <> 'truncated_pa'
    )::BIGINT AS completed_pa,
    SUM(swing_flag)::BIGINT AS swings,
    SUM(whiff_flag)::BIGINT AS whiffs,
    SUM(in_zone_flag)::BIGINT AS in_zone_pitches,
    SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END)::BIGINT AS out_of_zone_pitches,
    SUM(chase_flag)::BIGINT AS chases,
    COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL)::BIGINT AS measured_batted_balls,
    SUM(COALESCE(hard_hit_flag, 0))::BIGINT AS hard_hits,
    SUM(CASE WHEN plate_appearance_event IN ('strikeout', 'strikeout_double_play') THEN 1 ELSE 0 END)::BIGINT AS strikeouts,
    SUM(CASE WHEN plate_appearance_event = 'walk' THEN 1 ELSE 0 END)::BIGINT AS walks,
    SUM(COALESCE(delta_run_exp, 0.0))::DOUBLE AS delta_run_exp
FROM silver.fact_pitch
WHERE season IN (2025, 2026)
GROUP BY season, pitcher_id
ORDER BY season, pitcher_id
"""

SPLIT_HALF_2025_SQL = """
WITH base AS (
    SELECT
        pitcher_id,
        CASE WHEN game_date < DATE '2025-07-01' THEN 'h1' ELSE 'h2' END AS half,
        pitch_name,
        pitch_family,
        swing_flag,
        whiff_flag,
        in_zone_flag,
        chase_flag,
        batted_ball_flag,
        hard_hit_flag,
        release_speed
    FROM silver.fact_pitch
    WHERE season = 2025
),
half_agg AS (
    SELECT
        pitcher_id,
        COUNT(*) FILTER (WHERE half = 'h1')::BIGINT AS pitches_h1,
        COUNT(*) FILTER (WHERE half = 'h2')::BIGINT AS pitches_h2,
        SUM(swing_flag) FILTER (WHERE half = 'h1')::BIGINT AS swings_h1,
        SUM(swing_flag) FILTER (WHERE half = 'h2')::BIGINT AS swings_h2,
        SUM(whiff_flag) FILTER (WHERE half = 'h1')::DOUBLE / NULLIF(SUM(swing_flag) FILTER (WHERE half = 'h1'), 0) AS whiff_rate_h1,
        SUM(whiff_flag) FILTER (WHERE half = 'h2')::DOUBLE / NULLIF(SUM(swing_flag) FILTER (WHERE half = 'h2'), 0) AS whiff_rate_h2,
        SUM(COALESCE(hard_hit_flag, 0)) FILTER (WHERE half = 'h1' AND batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL)::DOUBLE
            / NULLIF(COUNT(*) FILTER (WHERE half = 'h1' AND batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL), 0) AS hard_hit_rate_h1,
        SUM(COALESCE(hard_hit_flag, 0)) FILTER (WHERE half = 'h2' AND batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL)::DOUBLE
            / NULLIF(COUNT(*) FILTER (WHERE half = 'h2' AND batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL), 0) AS hard_hit_rate_h2,
        SUM(chase_flag) FILTER (WHERE half = 'h1')::DOUBLE / NULLIF(SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END) FILTER (WHERE half = 'h1'), 0) AS chase_rate_h1,
        SUM(chase_flag) FILTER (WHERE half = 'h2')::DOUBLE / NULLIF(SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END) FILTER (WHERE half = 'h2'), 0) AS chase_rate_h2,
        SUM(in_zone_flag) FILTER (WHERE half = 'h1')::DOUBLE / NULLIF(COUNT(*) FILTER (WHERE half = 'h1'), 0) AS zone_rate_h1,
        SUM(in_zone_flag) FILTER (WHERE half = 'h2')::DOUBLE / NULLIF(COUNT(*) FILTER (WHERE half = 'h2'), 0) AS zone_rate_h2
    FROM base
    GROUP BY pitcher_id
),
primary_fb AS (
    SELECT
        pitcher_id,
        pitch_name AS primary_fb_name,
        ROW_NUMBER() OVER (PARTITION BY pitcher_id ORDER BY COUNT(*) DESC, pitch_name ASC) AS rn
    FROM base
    WHERE pitch_family = 'Fastball'
    GROUP BY pitcher_id, pitch_name
),
fb_halves AS (
    SELECT
        b.pitcher_id,
        COUNT(*) FILTER (WHERE b.half = 'h1')::BIGINT AS fastball_count_h1,
        COUNT(*) FILTER (WHERE b.half = 'h2')::BIGINT AS fastball_count_h2,
        AVG(b.release_speed) FILTER (WHERE b.half = 'h1') AS fastball_velo_h1,
        AVG(b.release_speed) FILTER (WHERE b.half = 'h2') AS fastball_velo_h2
    FROM base b
    JOIN primary_fb pf ON pf.pitcher_id = b.pitcher_id AND pf.primary_fb_name = b.pitch_name AND pf.rn = 1
    GROUP BY b.pitcher_id
),
mix_halves AS (
    SELECT
        pitcher_id,
        pitch_name,
        COUNT(*) FILTER (WHERE half = 'h1')::DOUBLE AS n_h1,
        COUNT(*) FILTER (WHERE half = 'h2')::DOUBLE AS n_h2
    FROM base
    GROUP BY pitcher_id, pitch_name
),
new_pitch_flag AS (
    SELECT
        h.pitcher_id,
        BOOL_OR(
            h.pitches_h1 >= 150
            AND h.pitches_h2 > 0
            AND (m.n_h2 / h.pitches_h2) >= 0.08
            AND (m.n_h1 / h.pitches_h1) < 0.02
        ) AS has_new_pitch_h2
    FROM half_agg h
    LEFT JOIN mix_halves m ON m.pitcher_id = h.pitcher_id
    GROUP BY h.pitcher_id
)
SELECT
    h.*,
    COALESCE(f.fastball_count_h1, 0)::BIGINT AS fastball_count_h1,
    COALESCE(f.fastball_count_h2, 0)::BIGINT AS fastball_count_h2,
    f.fastball_velo_h1,
    f.fastball_velo_h2,
    COALESCE(n.has_new_pitch_h2, FALSE) AS has_new_pitch_h2
FROM half_agg h
LEFT JOIN fb_halves f ON f.pitcher_id = h.pitcher_id
LEFT JOIN new_pitch_flag n ON n.pitcher_id = h.pitcher_id
ORDER BY h.pitcher_id
"""


def _sanitize_json(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars and replace non-finite floats with None."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def _write_strict_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(payload)
    text = json.dumps(clean, indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)


def _mean_prediction_metric(_y_true: np.ndarray, values: np.ndarray) -> float:
    return float(np.mean(values))


def _iso_week_label(ts: pd.Timestamp) -> str:
    iso = ts.isocalendar()
    return f"{int(iso.year)}-W{int(iso.week):02d}"


def _iso_week_monday(iso_week_label: str) -> pd.Timestamp:
    year_str, week_str = iso_week_label.split("-W")
    return pd.Timestamp.fromisocalendar(int(year_str), int(week_str), 1)


def compute_draft_board_percentiles(
    values: Sequence[float | None] | pd.Series | np.ndarray,
    higher_is_better: bool = True,
) -> list[float]:
    """Mid-rank percentile in [0, 1] matching dashboard/src/content/dashboard/draft-board.js."""
    raw_list: list[float | None] = []
    for val in values:
        if val is None or pd.isna(val):
            raw_list.append(None)
        else:
            fval = float(val)
            raw_list.append(fval if math.isfinite(fval) else None)
    known = sorted(v for v in raw_list if v is not None)
    n_known = len(known)
    out: list[float] = []
    for val in raw_list:
        if val is None or n_known == 0:
            out.append(0.5)
            continue
        below = 0
        equal = 0
        for other in known:
            if other < val:
                below += 1
            elif other == val:
                equal += 1
        score = (below + equal / 2.0) / n_known
        out.append(score if higher_is_better else 1.0 - score)
    return out


def _safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    return num.div(den.where(den > 0))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if len(xv) < 3 or np.std(xv) <= 0.0 or np.std(yv) <= 0.0:
        return 0.0, 1.0
    res = spearmanr(xv, yv)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if not math.isfinite(rho):
        return 0.0, 1.0
    if not math.isfinite(pval):
        pval = 1.0
    return rho, pval


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if len(xv) < 3 or np.std(xv) <= 0.0 or np.std(yv) <= 0.0:
        return 0.0
    val = float(np.corrcoef(xv, yv)[0, 1])
    return val if math.isfinite(val) else 0.0


def _ensure_start_realized_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["game_date_ts"] = pd.to_datetime(df["game_date"]).dt.normalize()
    if "strikeouts" not in df.columns and "actual_k" in df.columns:
        df["strikeouts"] = pd.to_numeric(df["actual_k"], errors="coerce")
    else:
        df["strikeouts"] = pd.to_numeric(df["strikeouts"], errors="coerce")
    if "actual_k" not in df.columns:
        df["actual_k"] = df["strikeouts"]

    df["walks"] = pd.to_numeric(df["walks"], errors="coerce").fillna(0.0) if "walks" in df.columns else 0.0
    df["batters_faced"] = pd.to_numeric(df["batters_faced"], errors="coerce") if "batters_faced" in df.columns else np.nan
    df["pitches"] = pd.to_numeric(df["pitches"], errors="coerce") if "pitches" in df.columns else np.nan
    df["hard_hits"] = pd.to_numeric(df["hard_hits"], errors="coerce") if "hard_hits" in df.columns else np.nan
    df["measured_batted_balls"] = (
        pd.to_numeric(df["measured_batted_balls"], errors="coerce")
        if "measured_batted_balls" in df.columns
        else np.nan
    )
    df["delta_run_exp"] = pd.to_numeric(df["delta_run_exp"], errors="coerce") if "delta_run_exp" in df.columns else np.nan

    if "k_minus_bb_rate" not in df.columns:
        df["k_minus_bb_rate"] = _safe_rate(df["strikeouts"] - df["walks"], df["batters_faced"])
    if "hard_hit_rate_allowed" not in df.columns:
        df["hard_hit_rate_allowed"] = _safe_rate(df["hard_hits"], df["measured_batted_balls"])
    if "run_value_per_100" not in df.columns:
        df["run_value_per_100"] = _safe_rate(df["delta_run_exp"] * 100.0, df["pitches"])
    return df


def _attach_prior_only_context(
    starts_df: pd.DataFrame,
    appearances_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly prior-day (< game_date) pitcher, opponent, and park context features.

    Iterates chronologically day by day and extracts features for date ``d`` BEFORE
    observing any appearance on date ``d``.
    """
    app = appearances_df.copy()
    app["game_date_ts"] = pd.to_datetime(app["game_date"]).dt.normalize()
    for col in (
        "pitches",
        "batters_faced",
        "strikeouts",
        "walks",
        "chases",
        "out_of_zone_pitches",
        "hard_hits",
        "measured_batted_balls",
        "home_runs_allowed",
    ):
        if col not in app.columns:
            app[col] = 0.0
        else:
            app[col] = pd.to_numeric(app[col], errors="coerce").fillna(0.0)

    has_opp_team = "opponent_team" in app.columns
    has_venue = "venue_id" in app.columns

    starts = starts_df.copy()
    starts["game_date_ts"] = pd.to_datetime(starts["game_date"]).dt.normalize()

    # Track rolling 30-day pitcher, rolling 30-day opponent, and expanding park histories.
    pitcher_hist: dict[int, deque[dict[str, Any]]] = defaultdict(deque)
    opp_hist: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
    park_totals: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])  # [hh, mbbe, hr, bf]

    # Pre-index starts by date for fast lookup during chronological walk.
    starts_by_date: dict[pd.Timestamp, list[tuple[int, int, Any, Any, Any]]] = defaultdict(list)
    opp_col_vals = starts["opponent_team"].tolist() if "opponent_team" in starts.columns else [None] * len(starts)
    opp_k_vals = starts["opponent_k_rate"].tolist() if "opponent_k_rate" in starts.columns else [None] * len(starts)
    venue_vals = starts["venue_id"].tolist() if "venue_id" in starts.columns else [None] * len(starts)
    for row_idx, gdate, pid_raw, opp_val, opp_k_val, vid_val in zip(
        starts.index,
        starts["game_date_ts"],
        starts["pitcher_id"],
        opp_col_vals,
        opp_k_vals,
        venue_vals,
    ):
        starts_by_date[pd.Timestamp(gdate)].append(
            (row_idx, int(pid_raw), opp_val, opp_k_val, vid_val)
        )

    app_by_date: dict[pd.Timestamp, pd.DataFrame] = {
        pd.Timestamp(gdate): grp for gdate, grp in app.groupby("game_date_ts", sort=True)
    }
    all_dates = sorted(set(app_by_date.keys()) | set(starts_by_date.keys()))

    # Global prior defaults for Empirical Bayes shrinkage (kept strictly constant/unleaked).
    prior_k_minus_bb = 0.14
    prior_walk_rate = 0.08
    prior_chase_rate = 0.28
    prior_opp_k_rate = 0.225
    prior_opp_bb_rate = 0.085
    prior_opp_hh_rate = 0.39
    prior_park_hh_rate = 0.39
    prior_park_hr_rate = 0.030

    out_cols: dict[str, dict[int, float]] = {
        "prior_pitcher_k_minus_bb_rate": {},
        "prior_pitcher_walk_rate": {},
        "prior_pitcher_chase_rate": {},
        "prior_opp_k_rate_30d": {},
        "prior_opp_walk_rate_30d": {},
        "prior_opp_hard_hit_rate_30d": {},
        "prior_park_hard_hit_rate": {},
        "prior_park_hr_rate": {},
    }

    for date in all_dates:
        cutoff_30 = date - THIRTY_DAYS

        # 1. Extract strictly prior-day features for starts scheduled on `date`.
        for row_idx, pid, opp, opp_k_fallback, vid in starts_by_date.get(date, []):
            p_recs = [r for r in pitcher_hist[pid] if cutoff_30 <= r["date"] < date]
            p_bf = sum(r["bf"] for r in p_recs)
            p_k = sum(r["k"] for r in p_recs)
            p_bb = sum(r["bb"] for r in p_recs)
            p_ch = sum(r["chases"] for r in p_recs)
            p_ooz = sum(r["ooz"] for r in p_recs)

            out_cols["prior_pitcher_k_minus_bb_rate"][row_idx] = (
                (p_k - p_bb + 40.0 * prior_k_minus_bb) / (p_bf + 40.0)
            )
            out_cols["prior_pitcher_walk_rate"][row_idx] = (
                (p_bb + 40.0 * prior_walk_rate) / (p_bf + 40.0)
            )
            out_cols["prior_pitcher_chase_rate"][row_idx] = (
                (p_ch + 40.0 * prior_chase_rate) / (p_ooz + 40.0)
            )

            if opp is not None and pd.notna(opp):
                o_recs = [r for r in opp_hist[str(opp)] if cutoff_30 <= r["date"] < date]
                o_bf = sum(r["bf"] for r in o_recs)
                o_k = sum(r["k"] for r in o_recs)
                o_bb = sum(r["bb"] for r in o_recs)
                o_hh = sum(r["hh"] for r in o_recs)
                o_mbbe = sum(r["mbbe"] for r in o_recs)
                out_cols["prior_opp_k_rate_30d"][row_idx] = (
                    (o_k + 100.0 * prior_opp_k_rate) / (o_bf + 100.0)
                )
                out_cols["prior_opp_walk_rate_30d"][row_idx] = (
                    (o_bb + 100.0 * prior_opp_bb_rate) / (o_bf + 100.0)
                )
                out_cols["prior_opp_hard_hit_rate_30d"][row_idx] = (
                    (o_hh + 60.0 * prior_opp_hh_rate) / (o_mbbe + 60.0)
                )
            else:
                out_cols["prior_opp_k_rate_30d"][row_idx] = float(
                    opp_k_fallback
                    if opp_k_fallback is not None and pd.notna(opp_k_fallback)
                    else prior_opp_k_rate
                )
                out_cols["prior_opp_walk_rate_30d"][row_idx] = prior_opp_bb_rate
                out_cols["prior_opp_hard_hit_rate_30d"][row_idx] = prior_opp_hh_rate

            if vid is not None and pd.notna(vid):
                p_hh, p_mbbe, p_hr, p_vbf = park_totals[int(vid)]
                out_cols["prior_park_hard_hit_rate"][row_idx] = (
                    (p_hh + 200.0 * prior_park_hh_rate) / (p_mbbe + 200.0)
                )
                out_cols["prior_park_hr_rate"][row_idx] = (
                    (p_hr + 400.0 * prior_park_hr_rate) / (p_vbf + 400.0)
                )
            else:
                out_cols["prior_park_hard_hit_rate"][row_idx] = prior_park_hh_rate
                out_cols["prior_park_hr_rate"][row_idx] = prior_park_hr_rate

        # 2. Observe appearances from `date` AFTER scoring `date`.
        day_app = app_by_date.get(date)
        if day_app is None or day_app.empty:
            continue

        for rec in day_app.to_dict("records"):
            pid = int(rec["pitcher_id"])
            ph = pitcher_hist[pid]
            ph.append(
                {
                    "date": date,
                    "bf": float(rec["batters_faced"]),
                    "k": float(rec["strikeouts"]),
                    "bb": float(rec["walks"]),
                    "chases": float(rec["chases"]),
                    "ooz": float(rec["out_of_zone_pitches"]),
                }
            )
            while ph and ph[0]["date"] < cutoff_30:
                ph.popleft()

        if has_opp_team:
            for team, grp in day_app.groupby("opponent_team"):
                if pd.isna(team):
                    continue
                oh = opp_hist[str(team)]
                oh.append(
                    {
                        "date": date,
                        "bf": float(grp["batters_faced"].sum()),
                        "k": float(grp["strikeouts"].sum()),
                        "bb": float(grp["walks"].sum()),
                        "hh": float(grp["hard_hits"].sum()),
                        "mbbe": float(grp["measured_batted_balls"].sum()),
                    }
                )
                while oh and oh[0]["date"] < cutoff_30:
                    oh.popleft()

        if has_venue:
            valid_v = day_app.dropna(subset=["venue_id"])
            for vid_raw, grp in valid_v.groupby("venue_id"):
                vid = int(vid_raw)
                totals = park_totals[vid]
                totals[0] += float(grp["hard_hits"].sum())
                totals[1] += float(grp["measured_batted_balls"].sum())
                totals[2] += float(grp["home_runs_allowed"].sum())
                totals[3] += float(grp["batters_faced"].sum())

    for col_name, mapping in out_cols.items():
        starts[col_name] = starts.index.map(mapping).astype(float)
    return starts


def _compute_weekly_heuristic_stream_score(pool: pd.DataFrame) -> np.ndarray:
    """Compute 65% pitcher skill + 25% opponent matchup + 10% park percentile score within a single week.

    Mirrors ``build_matchup_stream_planner.py`` + ``build_fantasy_pitcher_radar.py``
    (roto_balance profile) using strictly prior-day features.
    """
    n = len(pool)
    if n == 0:
        return np.array([], dtype=float)

    def _pct_series(col: str, higher_is_better: bool) -> np.ndarray | None:
        if col not in pool.columns:
            return None
        vals = pd.to_numeric(pool[col], errors="coerce")
        if vals.notna().sum() == 0:
            return None
        return np.asarray(compute_draft_board_percentiles(vals, higher_is_better=higher_is_better), dtype=float)

    # 65% pitcher skill (roto_balance weights from build_fantasy_pitcher_radar.py)
    skill_specs = [
        ("expected_whiff_rate", True, 0.25),
        ("expected_hard_hit_rate", False, 0.25),
        ("prior_pitcher_k_minus_bb_rate", True, 0.25),
        ("prior_pitcher_chase_rate", True, 0.15),
        ("prior_pitcher_walk_rate", False, 0.10),
    ]
    skill_num = np.zeros(n, dtype=float)
    skill_den = 0.0
    for col, hi, weight in skill_specs:
        pct = _pct_series(col, hi)
        if pct is not None:
            skill_num += weight * pct
            skill_den += weight
    if skill_den <= 0.0:
        fallback = _pct_series("pitcher_k_rate", True)
        skill_signal = 100.0 * (fallback if fallback is not None else np.full(n, 0.5))
    else:
        skill_signal = 100.0 * (skill_num / skill_den)

    # 25% opponent matchup (build_matchup_stream_planner.py: 50% K + 25% low BB + 25% low HH)
    opp_k_col = "prior_opp_k_rate_30d" if "prior_opp_k_rate_30d" in pool.columns else "opponent_k_rate"
    opp_specs = [
        (opp_k_col, True, 0.50),
        ("prior_opp_walk_rate_30d", False, 0.25),
        ("prior_opp_hard_hit_rate_30d", False, 0.25),
    ]
    opp_num = np.zeros(n, dtype=float)
    opp_den = 0.0
    for col, hi, weight in opp_specs:
        pct = _pct_series(col, hi)
        if pct is not None:
            opp_num += weight * pct
            opp_den += weight
    matchup_signal = 100.0 * (opp_num / opp_den) if opp_den > 0.0 else None

    # 10% park contact suppression (build_matchup_stream_planner.py: 60% low HH + 40% low HR)
    park_specs = [
        ("prior_park_hard_hit_rate", False, 0.60),
        ("prior_park_hr_rate", False, 0.40),
    ]
    park_num = np.zeros(n, dtype=float)
    park_den = 0.0
    for col, hi, weight in park_specs:
        pct = _pct_series(col, hi)
        if pct is not None:
            park_num += weight * pct
            park_den += weight
    if park_den > 0.0:
        park_signal = 100.0 * (park_num / park_den)
    else:
        park_k = _pct_series("park_k_factor", True)
        park_signal = 100.0 * park_k if park_k is not None else None

    total = 0.65 * skill_signal
    coverage = 0.65
    if matchup_signal is not None:
        total = total + 0.25 * matchup_signal
        coverage += 0.25
    if park_signal is not None:
        total = total + 0.10 * park_signal
        coverage += 0.10
    return total / coverage


def _fit_learned_ridge_policy(
    val_df: pd.DataFrame,
) -> tuple[Pipeline, list[str], dict[str, Any]]:
    """Fit RidgeCV strictly on validation starts predicting composite next-start value.

    Composite target (all standardized strictly on validation rows):
        y = (z(strikeouts) + z(k_minus_bb_rate) - z(run_value_per_100)) / 3
    """
    if val_df.empty or len(val_df) < 5:
        raise ValueError("Need at least 5 validation starts to fit learned_ridge_policy")

    def _val_zscore(series: pd.Series) -> tuple[np.ndarray, float, float]:
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            return np.zeros(len(arr), dtype=float), 0.0, 1.0
        mean_val = float(np.mean(finite))
        std_val = float(np.std(finite))
        filled = np.where(np.isfinite(arr), arr, mean_val)
        if std_val <= 1e-12:
            return np.zeros(len(arr), dtype=float), mean_val, 1.0
        return (filled - mean_val) / std_val, mean_val, std_val

    z_k, k_mean, k_std = _val_zscore(val_df["strikeouts"])
    z_kbb, kbb_mean, kbb_std = _val_zscore(val_df["k_minus_bb_rate"])
    z_rv, rv_mean, rv_std = _val_zscore(val_df["run_value_per_100"])
    y_val = (z_k + z_kbb - z_rv) / 3.0

    feature_cols: list[str] = []
    for col in RIDGE_CANDIDATE_FEATURES:
        if col in val_df.columns:
            vals = pd.to_numeric(val_df[col], errors="coerce")
            if vals.notna().any():
                feature_cols.append(col)
    if not feature_cols:
        raise ValueError("No valid pregame feature columns available for learned_ridge_policy")

    x_val = val_df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 25))),
        ]
    )
    pipeline.fit(x_val, y_val)
    ridge = pipeline.named_steps["ridge"]
    coefs = {
        col: float(weight)
        for col, weight in zip(feature_cols, np.asarray(ridge.coef_, dtype=float))
    }
    metadata = {
        "validation_rows": int(len(val_df)),
        "validation_start": str(val_df["game_date_ts"].min().date()),
        "validation_end": str(val_df["game_date_ts"].max().date()),
        "alpha": float(ridge.alpha_),
        "intercept": float(ridge.intercept_),
        "feature_columns": feature_cols,
        "coefficients": coefs,
        "target_standardization": {
            "strikeouts": {"mean": k_mean, "std": k_std, "sign": 1.0},
            "k_minus_bb_rate": {"mean": kbb_mean, "std": kbb_std, "sign": 1.0},
            "run_value_per_100": {"mean": rv_mean, "std": rv_std, "sign": -1.0},
        },
    }
    return pipeline, feature_cols, metadata


def _excluded_aces_for_week(
    appearances_df: pd.DataFrame,
    iso_week_label: str,
    top_n_aces: int,
) -> list[int]:
    """Identify top-N season-volume aces strictly from games with game_date < week_start."""
    if top_n_aces <= 0 or appearances_df.empty:
        return []
    week_start = _iso_week_monday(iso_week_label)
    season_year = int(iso_week_label.split("-W")[0])
    season_start = pd.Timestamp(year=season_year, month=1, day=1)

    dates = appearances_df["game_date_ts"]
    same_season_prior = appearances_df[(dates >= season_start) & (dates < week_start)]
    prior = same_season_prior if not same_season_prior.empty else appearances_df[dates < week_start]
    if prior.empty:
        return []

    vol = prior.groupby("pitcher_id", as_index=False)["pitches"].sum()
    vol = vol[vol["pitches"] > 0]
    if vol.empty:
        return []
    vol = vol.sort_values(["pitches", "pitcher_id"], ascending=[False, True])
    return [int(pid) for pid in vol["pitcher_id"].head(top_n_aces).tolist()]


def _paired_week_bootstrap(
    sel_a: pd.DataFrame,
    sel_b: pd.DataFrame,
    metric: str,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, float | int | bool]:
    """Week-clustered paired bootstrap for mean(sel_a[metric]) - mean(sel_b[metric])."""
    a_by_week: dict[str, np.ndarray] = {}
    b_by_week: dict[str, np.ndarray] = {}
    for week, grp in sel_a.groupby("iso_week", sort=True):
        vals = pd.to_numeric(grp[metric], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) > 0:
            a_by_week[str(week)] = vals
    for week, grp in sel_b.groupby("iso_week", sort=True):
        vals = pd.to_numeric(grp[metric], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) > 0:
            b_by_week[str(week)] = vals

    common_weeks = sorted(set(a_by_week.keys()) & set(b_by_week.keys()))
    if not common_weeks:
        return {
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "n_clusters": 0,
            "is_significant": False,
        }

    # Replicate each week's mean by the week's paired start count so the point estimate
    # matches the start-level mean while resampling clusters strictly by ISO week.
    arr_a_parts: list[np.ndarray] = []
    arr_b_parts: list[np.ndarray] = []
    week_parts: list[np.ndarray] = []
    for week in common_weeks:
        va = a_by_week[week]
        vb = b_by_week[week]
        weight_n = max(1, min(len(va), len(vb)))
        arr_a_parts.append(np.full(weight_n, float(np.mean(va)), dtype=float))
        arr_b_parts.append(np.full(weight_n, float(np.mean(vb)), dtype=float))
        week_parts.append(np.full(weight_n, week, dtype=object))

    arr_a = np.concatenate(arr_a_parts)
    arr_b = np.concatenate(arr_b_parts)
    clusters = np.concatenate(week_parts)
    return cluster_bootstrap_metric_diff(
        np.zeros(len(arr_a), dtype=float),
        arr_a,
        arr_b,
        clusters,
        metric_fn=_mean_prediction_metric,
        n_boot=n_boot,
        seed=seed,
    )


def run_streaming_policy_backtest(
    starts: pd.DataFrame,
    boundaries: dict[str, str],
    *,
    appearances: pd.DataFrame | None = None,
    k_values: tuple[int, ...] = (3, 5, 10),
    top_n_aces: int = 30,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate weekly top-K waiver-tier starter selection policies over the fixed test window.

    Compares ``naive_observed_k``, ``heuristic_stream_score``, ``model_k_forecast``, and
    ``learned_ridge_policy`` (fit strictly on validation starts) with ISO-week-clustered
    paired bootstrap 95% CIs.
    """
    starts_df = _ensure_start_realized_metrics(starts)
    app_df = _ensure_start_realized_metrics(appearances if appearances is not None else starts)

    enriched = _attach_prior_only_context(starts_df, app_df)

    val_start = pd.Timestamp(boundaries["validation_start"])
    test_start = pd.Timestamp(boundaries["test_start"])
    test_end = pd.Timestamp(boundaries["test_end"])

    val_df = enriched[(enriched["game_date_ts"] >= val_start) & (enriched["game_date_ts"] < test_start)].copy()
    test_df = enriched[(enriched["game_date_ts"] >= test_start) & (enriched["game_date_ts"] <= test_end)].copy()
    if test_df.empty:
        raise ValueError("No test-window starts available for streaming policy backtest")

    # Fit RidgeCV strictly on validation starts — test labels are NEVER passed here.
    ridge_pipeline, ridge_features, ridge_meta = _fit_learned_ridge_policy(val_df)
    x_test = test_df[ridge_features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    test_df["learned_ridge_score"] = ridge_pipeline.predict(x_test).astype(float)
    test_df["iso_week"] = test_df["game_date_ts"].map(_iso_week_label)

    # Ensure primary ranking columns are numeric with clean deterministic fallbacks.
    if "pitcher_k_rate" not in test_df.columns:
        test_df["pitcher_k_rate"] = test_df["prior_pitcher_k_minus_bb_rate"]
    else:
        test_df["pitcher_k_rate"] = pd.to_numeric(test_df["pitcher_k_rate"], errors="coerce")
    if "predicted_k" not in test_df.columns:
        raise ValueError("starts DataFrame must contain 'predicted_k' column for model_k_forecast policy")
    test_df["predicted_k"] = pd.to_numeric(test_df["predicted_k"], errors="coerce")
    if "expected_hard_hit_rate" not in test_df.columns:
        test_df["expected_hard_hit_rate"] = 0.38
    else:
        test_df["expected_hard_hit_rate"] = pd.to_numeric(
            test_df["expected_hard_hit_rate"], errors="coerce"
        ).fillna(0.38)

    test_weeks = sorted(test_df["iso_week"].unique().tolist())
    weekly_pools: dict[str, pd.DataFrame] = {}
    weekly_audit: list[dict[str, Any]] = []

    for week in test_weeks:
        week_starts = test_df[test_df["iso_week"] == week].copy()
        excluded_ids = _excluded_aces_for_week(app_df, week, top_n_aces)
        excluded_set = set(excluded_ids)
        pool = week_starts[~week_starts["pitcher_id"].isin(excluded_set)].copy()
        if not pool.empty:
            pool["heuristic_stream_score"] = _compute_weekly_heuristic_stream_score(pool)
        else:
            pool["heuristic_stream_score"] = pd.Series(dtype=float)
        weekly_pools[week] = pool
        weekly_audit.append(
            {
                "iso_week": week,
                "week_start": str(_iso_week_monday(week).date()),
                "total_starts": int(len(week_starts)),
                "excluded_ace_count": int(len(excluded_ids)),
                "excluded_ace_ids": excluded_ids,
                "waiver_pool_starts": int(len(pool)),
            }
        )

    def _select_week_top_k(pool: pd.DataFrame, policy: str, k: int) -> pd.DataFrame:
        if pool.empty:
            return pool
        if policy == "naive_observed_k":
            ranked = pool.sort_values(
                ["pitcher_k_rate", "game_pk", "pitcher_id"],
                ascending=[False, True, True],
                na_position="last",
            )
        elif policy == "heuristic_stream_score":
            ranked = pool.sort_values(
                ["heuristic_stream_score", "game_pk", "pitcher_id"],
                ascending=[False, True, True],
                na_position="last",
            )
        elif policy == "model_k_forecast":
            ranked = pool.sort_values(
                ["predicted_k", "expected_hard_hit_rate", "game_pk", "pitcher_id"],
                ascending=[False, True, True, True],
                na_position="last",
            )
        elif policy == "learned_ridge_policy":
            ranked = pool.sort_values(
                ["learned_ridge_score", "game_pk", "pitcher_id"],
                ascending=[False, True, True],
                na_position="last",
            )
        else:
            raise ValueError(f"Unknown streaming policy: {policy}")
        return ranked.head(min(k, len(ranked)))

    by_k: dict[str, Any] = {}
    for k in k_values:
        selected_frames: dict[str, pd.DataFrame] = {}
        for policy in STREAMING_POLICIES:
            parts = [_select_week_top_k(weekly_pools[w], policy, k) for w in test_weeks]
            non_empty = [p for p in parts if not p.empty]
            selected_frames[policy] = pd.concat(non_empty, ignore_index=True) if non_empty else test_df.iloc[0:0].copy()

        policy_summaries: dict[str, Any] = {}
        for policy in STREAMING_POLICIES:
            sel = selected_frames[policy]
            realized_means = {}
            for m in STREAMING_METRICS:
                vals = pd.to_numeric(sel[m], errors="coerce").dropna() if not sel.empty else pd.Series(dtype=float)
                realized_means[m] = float(vals.mean()) if len(vals) > 0 else None

            boot_vs_naive = {
                m: _paired_week_bootstrap(
                    sel,
                    selected_frames["naive_observed_k"],
                    m,
                    n_boot=n_boot,
                    seed=seed,
                )
                for m in STREAMING_METRICS
            }
            boot_vs_heuristic = {
                m: _paired_week_bootstrap(
                    sel,
                    selected_frames["heuristic_stream_score"],
                    m,
                    n_boot=n_boot,
                    seed=seed,
                )
                for m in STREAMING_METRICS
            }
            selected_keys = [
                {
                    "iso_week": str(r.iso_week),
                    "game_pk": int(r.game_pk),
                    "pitcher_id": int(r.pitcher_id),
                }
                for r in sel[["iso_week", "game_pk", "pitcher_id"]].itertuples(index=False)
            ]
            policy_summaries[policy] = {
                "selected_starts": int(len(sel)),
                "weeks_covered": int(sel["iso_week"].nunique()) if not sel.empty else 0,
                "realized_means": realized_means,
                "bootstrap": {
                    "vs_naive_observed_k": boot_vs_naive,
                    "vs_heuristic_stream_score": boot_vs_heuristic,
                },
                "selected_start_keys": selected_keys,
            }
        by_k[str(k)] = {
            "k": int(k),
            "policies": policy_summaries,
        }

    return {
        "window": {
            "validation_start": boundaries["validation_start"],
            "test_start": boundaries["test_start"],
            "test_end": boundaries["test_end"],
        },
        "top_n_aces_excluded": int(top_n_aces),
        "test_weeks": int(len(test_weeks)),
        "total_test_starts": int(len(test_df)),
        "policies": list(STREAMING_POLICIES),
        "metrics": list(STREAMING_METRICS),
        "k_values": [int(k) for k in k_values],
        "learned_ridge_model": ridge_meta,
        "weekly_pool_audit": weekly_audit,
        "by_k": by_k,
    }


def _ensure_season_rates(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    for col in (
        "pitches",
        "batters_faced",
        "completed_pa",
        "swings",
        "whiffs",
        "in_zone_pitches",
        "out_of_zone_pitches",
        "chases",
        "measured_batted_balls",
        "hard_hits",
        "strikeouts",
        "walks",
        "delta_run_exp",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "completed_pa" not in df.columns:
        df["completed_pa"] = df["batters_faced"] if "batters_faced" in df.columns else np.nan
    pa_den = df["completed_pa"].where(df["completed_pa"] > 0, df["batters_faced"])

    if "whiff_rate" not in df.columns and {"whiffs", "swings"} <= set(df.columns):
        df["whiff_rate"] = _safe_rate(df["whiffs"], df["swings"])
    if "hard_hit_rate" not in df.columns and {"hard_hits", "measured_batted_balls"} <= set(df.columns):
        df["hard_hit_rate"] = _safe_rate(df["hard_hits"], df["measured_batted_balls"])
    if "chase_rate" not in df.columns:
        if {"chases", "out_of_zone_pitches"} <= set(df.columns):
            df["chase_rate"] = _safe_rate(df["chases"], df["out_of_zone_pitches"])
        elif {"chases", "pitches", "in_zone_pitches"} <= set(df.columns):
            df["chase_rate"] = _safe_rate(df["chases"], df["pitches"] - df["in_zone_pitches"])
    if "zone_rate" not in df.columns and {"in_zone_pitches", "pitches"} <= set(df.columns):
        df["zone_rate"] = _safe_rate(df["in_zone_pitches"], df["pitches"])
    if "k_rate" not in df.columns and "strikeouts" in df.columns:
        df["k_rate"] = _safe_rate(df["strikeouts"], pa_den)
    if "bb_rate" not in df.columns and "walks" in df.columns:
        df["bb_rate"] = _safe_rate(df["walks"], pa_den)
    if "k_minus_bb_rate" not in df.columns and {"k_rate", "bb_rate"} <= set(df.columns):
        df["k_minus_bb_rate"] = df["k_rate"] - df["bb_rate"]
    if "run_value_per_100" not in df.columns and {"delta_run_exp", "pitches"} <= set(df.columns):
        df["run_value_per_100"] = _safe_rate(df["delta_run_exp"] * 100.0, df["pitches"])
    return df


def _compute_split_half_stability_weights(
    split_half_2025: pd.DataFrame | None,
) -> tuple[dict[str, float], dict[str, float], bool]:
    """Derive 2025-only skill weights proportional to within-2025 H1->H2 split-half reliability r."""
    default_weights = dict(DRAFT_RULES["weights"])
    if split_half_2025 is None or split_half_2025.empty:
        return default_weights, {k: 0.0 for k in default_weights}, True

    df = split_half_2025.copy()
    if {"pitches_h1", "pitches_h2"} <= set(df.columns):
        df = df[(pd.to_numeric(df["pitches_h1"], errors="coerce") >= 100) & (pd.to_numeric(df["pitches_h2"], errors="coerce") >= 100)]
    if len(df) < 5:
        return default_weights, {k: 0.0 for k in default_weights}, True

    col_map = {
        "whiff": ("whiff_rate_h1", "whiff_rate_h2"),
        "hard_hit": ("hard_hit_rate_h1", "hard_hit_rate_h2"),
        "chase": ("chase_rate_h1", "chase_rate_h2"),
        "zone": ("zone_rate_h1", "zone_rate_h2"),
    }
    reliabilities: dict[str, float] = {}
    for key, (c1, c2) in col_map.items():
        if {c1, c2} <= set(df.columns):
            x = pd.to_numeric(df[c1], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(df[c2], errors="coerce").to_numpy(dtype=float)
            reliabilities[key] = _safe_pearson(x, y)
        else:
            reliabilities[key] = 0.0

    clipped = {k: max(0.0, r) for k, r in reliabilities.items()}
    total = sum(clipped.values())
    if total <= 1e-9:
        return default_weights, reliabilities, True
    weights = {k: float(v / total) for k, v in clipped.items()}
    return weights, reliabilities, False


def _score_role_board(
    frame: pd.DataFrame,
    component_specs: list[tuple[str, bool, float]],
) -> np.ndarray:
    """Compute role-specific mid-rank percentile board scores on 0..100 scale."""
    scores = np.full(len(frame), 50.0, dtype=float)
    for role in ("starter", "reliever"):
        mask = (frame["role"] == role).to_numpy()
        if not np.any(mask):
            continue
        sub = frame.loc[mask]
        num = np.zeros(len(sub), dtype=float)
        den = 0.0
        for col, higher_is_better, weight in component_specs:
            if weight <= 0.0 or col not in sub.columns:
                continue
            vals = pd.to_numeric(sub[col], errors="coerce")
            if vals.notna().sum() == 0:
                continue
            pct = np.asarray(compute_draft_board_percentiles(vals, higher_is_better=higher_is_better), dtype=float)
            num += weight * pct
            den += weight
        if den > 0.0:
            scores[mask] = np.round((num / den) * 1000.0) / 10.0
    return scores


def _assign_2025_leans(
    board_2025: pd.DataFrame,
    split_half_2025: pd.DataFrame | None,
) -> pd.Series:
    """Assign strictly-2025 breakout/regression/mixed/steady leans (zero 2026 leakage).

    Uses within-2025 H1->H2 velocity, whiff, and new-pitch changes plus 2025 OOF
    observed-minus-expected whiff gap, following ``draft-board.js`` ``signalsFor``/``leanFor``.
    """
    half_lookup: dict[int, dict[str, Any]] = {}
    if split_half_2025 is not None and not split_half_2025.empty:
        for rec in split_half_2025.to_dict("records"):
            half_lookup[int(rec["pitcher_id"])] = rec

    min_half_swings = DRAFT_RULES["prior_minimum_swings"] / 2.0
    min_half_fb = DRAFT_RULES["prior_minimum_fastballs"] / 2.0
    velo_thresh = float(DRAFT_RULES["velocity_change_mph"])
    whiff_thresh = float(DRAFT_RULES["whiff_change_pp"])
    stuff_gap_thresh = float(DRAFT_RULES["stuff_gap_pp"])

    leans: list[str] = []
    for row in board_2025.to_dict("records"):
        pid = int(row["pitcher_id"])
        half = half_lookup.get(pid, {})
        ups = 0
        downs = 0

        # 1. Fastball velocity change (2025 H1 -> H2)
        fb_c1 = half.get("fastball_count_h1", 0) or 0
        fb_c2 = half.get("fastball_count_h2", 0) or 0
        fb_v1 = half.get("fastball_velo_h1")
        fb_v2 = half.get("fastball_velo_h2")
        if (
            fb_c1 >= min_half_fb
            and fb_c2 >= min_half_fb
            and fb_v1 is not None
            and fb_v2 is not None
            and pd.notna(fb_v1)
            and pd.notna(fb_v2)
        ):
            velo_diff = float(fb_v2) - float(fb_v1)
            if velo_diff >= velo_thresh:
                ups += 1
            elif velo_diff <= -velo_thresh:
                downs += 1

        # 2. Whiff rate change (2025 H1 -> H2)
        sw_1 = half.get("swings_h1", 0) or 0
        sw_2 = half.get("swings_h2", 0) or 0
        wr_1 = half.get("whiff_rate_h1")
        wr_2 = half.get("whiff_rate_h2")
        if (
            sw_1 >= min_half_swings
            and sw_2 >= min_half_swings
            and wr_1 is not None
            and wr_2 is not None
            and pd.notna(wr_1)
            and pd.notna(wr_2)
        ):
            whiff_diff_pp = (float(wr_2) - float(wr_1)) * 100.0
            if whiff_diff_pp >= whiff_thresh:
                ups += 1
            elif whiff_diff_pp <= -whiff_thresh:
                downs += 1

        # 3. 2025 OOF stuff gap: (observed_whiff_2025 - oof_expected_whiff_2025) * 100
        obs_w = row.get("whiff_rate")
        exp_w = row.get("expected_whiff_rate")
        if obs_w is not None and exp_w is not None and pd.notna(obs_w) and pd.notna(exp_w):
            gap_pp = (float(obs_w) - float(exp_w)) * 100.0
            if gap_pp <= -stuff_gap_thresh:
                ups += 1
            elif gap_pp >= stuff_gap_thresh:
                downs += 1

        # 4. New pitch added in 2025 H2
        if bool(half.get("has_new_pitch_h2", False)):
            ups += 1

        if ups >= 2 and downs == 0:
            leans.append("breakout")
        elif downs >= 2 and ups == 0:
            leans.append("regression")
        elif ups > 0 and downs > 0:
            leans.append("mixed")
        else:
            leans.append("steady")
    return pd.Series(leans, index=board_2025.index, dtype="object")


def _batch_spearman(x_2d: np.ndarray, y_2d: np.ndarray) -> np.ndarray:
    """Vectorized row-wise Spearman correlation across (n_boot, n) arrays."""
    rx = rankdata(x_2d, axis=1)
    ry = rankdata(y_2d, axis=1)
    dx = rx - np.mean(rx, axis=1, keepdims=True)
    dy = ry - np.mean(ry, axis=1, keepdims=True)
    denom = np.sqrt(np.sum(dx * dx, axis=1) * np.sum(dy * dy, axis=1))
    out = np.full(x_2d.shape[0], np.nan, dtype=float)
    valid = denom > 0.0
    if np.any(valid):
        out[valid] = np.sum(dx[valid] * dy[valid], axis=1) / denom[valid]
    return out


def _evaluate_score_vs_target(
    score: np.ndarray,
    target: np.ndarray,
    pitcher_ids: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute Spearman rho (with p-value & bootstrap 95% CI) and top-quintile vs rest lift."""
    mask = np.isfinite(score) & np.isfinite(target)
    s = score[mask]
    y = target[mask]
    pids = pitcher_ids[mask]
    n = len(s)
    if n < 5:
        return {
            "n": int(n),
            "spearman_rho": 0.0,
            "spearman_p_value": 1.0,
            "spearman_ci_low": 0.0,
            "spearman_ci_high": 0.0,
            "top_quintile_n": 0,
            "rest_n": 0,
            "top_quintile_mean": None,
            "rest_mean": None,
            "top_quintile_lift": 0.0,
            "top_quintile_lift_ci_low": 0.0,
            "top_quintile_lift_ci_high": 0.0,
        }

    rho, p_val = _safe_spearman(s, y)

    # Deterministic top quintile (top 20% sorted by score descending, pitcher_id ascending)
    order = np.lexsort((pids, -s))
    top_n = max(1, min(n - 1, int(round(0.20 * n))))
    top_idx = order[:top_n]
    rest_idx = order[top_n:]
    top_mean = float(np.mean(y[top_idx]))
    rest_mean = float(np.mean(y[rest_idx]))
    lift = float(top_mean - rest_mean)

    rng = np.random.default_rng(seed)
    idx_2d = rng.integers(0, n, size=(n_boot, n))
    s_boot = s[idx_2d]
    y_boot = y[idx_2d]
    boot_rhos = _batch_spearman(s_boot, y_boot)

    # Vectorized tie-broken top-quintile lift across bootstrap draws:
    # Scale-adaptive tie-breaker guarantees unequal scores never swap while exact ties
    # break by ascending pitcher_id, matching np.lexsort((pids, -s)).
    pid_order = np.argsort(np.argsort(pids))
    unique_s = np.unique(s)
    min_pos_diff = float(np.min(np.diff(unique_s))) if len(unique_s) >= 2 else 1.0
    tie_eps = (0.25 * min_pos_diff) / max(1, n)
    key_boot = -(s_boot - tie_eps * pid_order[idx_2d])
    b_order = np.argsort(key_boot, axis=1, kind="mergesort")
    rows_arange = np.arange(n_boot)[:, None]
    y_sorted = y_boot[rows_arange, b_order]
    boot_lifts = np.mean(y_sorted[:, :top_n], axis=1) - np.mean(y_sorted[:, top_n:], axis=1)

    valid_rhos = boot_rhos[np.isfinite(boot_rhos)]
    valid_lifts = boot_lifts[np.isfinite(boot_lifts)]
    rho_ci_low, rho_ci_high = (
        (float(np.quantile(valid_rhos, 0.025)), float(np.quantile(valid_rhos, 0.975)))
        if len(valid_rhos) > 0
        else (rho, rho)
    )
    lift_ci_low, lift_ci_high = (
        (float(np.quantile(valid_lifts, 0.025)), float(np.quantile(valid_lifts, 0.975)))
        if len(valid_lifts) > 0
        else (lift, lift)
    )

    return {
        "n": int(n),
        "spearman_rho": rho,
        "spearman_p_value": p_val,
        "spearman_ci_low": rho_ci_low,
        "spearman_ci_high": rho_ci_high,
        "top_quintile_n": int(top_n),
        "rest_n": int(n - top_n),
        "top_quintile_mean": top_mean,
        "rest_mean": rest_mean,
        "top_quintile_lift": lift,
        "top_quintile_lift_ci_low": lift_ci_low,
        "top_quintile_lift_ci_high": lift_ci_high,
    }


def _paired_spearman_diff_bootstrap(
    score_a: np.ndarray,
    score_b: np.ndarray,
    target: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, float | int | bool]:
    """Paired bootstrap 95% CI for Spearman(score_a, target) - Spearman(score_b, target)."""
    mask = np.isfinite(score_a) & np.isfinite(score_b) & np.isfinite(target)
    a = score_a[mask]
    b = score_b[mask]
    y = target[mask]
    n = len(y)
    if n < 5:
        return {
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "n": int(n),
            "is_significant": False,
        }
    rho_a, _ = _safe_spearman(a, y)
    rho_b, _ = _safe_spearman(b, y)
    point_diff = float(rho_a - rho_b)

    rng = np.random.default_rng(seed)
    idx_2d = rng.integers(0, n, size=(n_boot, n))
    y_boot = y[idx_2d]
    diffs = _batch_spearman(a[idx_2d], y_boot) - _batch_spearman(b[idx_2d], y_boot)

    valid = diffs[np.isfinite(diffs)]
    if len(valid) == 0:
        return {
            "diff": point_diff,
            "ci_low": point_diff,
            "ci_high": point_diff,
            "p_value": 1.0,
            "n": int(n),
            "is_significant": False,
        }
    ci_low = float(np.quantile(valid, 0.025))
    ci_high = float(np.quantile(valid, 0.975))
    p_ge = float(np.mean(valid >= 0.0))
    p_le = float(np.mean(valid <= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_ge, p_le)))
    return {
        "diff": point_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "n": int(n),
        "is_significant": bool(ci_low > 0.0 or ci_high < 0.0),
    }


def run_draft_board_cross_season_backtest(
    season_2025: pd.DataFrame,
    season_2026: pd.DataFrame,
    *,
    split_half_2025: pd.DataFrame | None = None,
    oof_2025: pd.DataFrame | None = None,
    min_pitches_2025: int = DRAFT_RULES["minimum_pitches"],
    min_pitches_2026: int = DRAFT_RULES["minimum_pitches"],
    starter_bf_threshold: int = DRAFT_RULES["starter_batters_faced"],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate 2025 Draft Board scoring variants against realized 2026 pitching skill.

    Zero 2026 information enters 2025 qualification, role percentiles, stability weights,
    OOF features, or breakout/regression lean labels.
    """
    s25 = _ensure_season_rates(season_2025)
    s26 = _ensure_season_rates(season_2026)

    q25 = s25[pd.to_numeric(s25["pitches"], errors="coerce") >= min_pitches_2025].copy()
    if q25.empty:
        raise ValueError(f"No 2025 pitchers meet min_pitches_2025={min_pitches_2025}")
    q25["pitcher_id"] = q25["pitcher_id"].astype(int)
    q25["role"] = np.where(
        pd.to_numeric(q25["batters_faced"], errors="coerce").fillna(0) >= starter_bf_threshold,
        "starter",
        "reliever",
    )

    # Merge strictly-2025 OOF predictions when available.
    oof_available = False
    if oof_2025 is not None and not oof_2025.empty and "pitcher_id" in oof_2025.columns:
        oof_clean = oof_2025.copy()
        oof_clean["pitcher_id"] = oof_clean["pitcher_id"].astype(int)
        keep_oof = [
            col
            for col in ("pitcher_id", "expected_whiff_rate", "expected_hard_hit_rate", "stuff_plus", "location_plus", "pitching_plus")
            if col in oof_clean.columns
        ]
        oof_clean = oof_clean[keep_oof].drop_duplicates(subset=["pitcher_id"], keep="first")
        q25 = q25.merge(oof_clean, on="pitcher_id", how="left")
        oof_available = bool(
            ("expected_whiff_rate" in q25.columns and q25["expected_whiff_rate"].notna().any())
            or ("stuff_plus" in q25.columns and q25["stuff_plus"].notna().any())
        )

    # 1. Original draft-board.js weights (0.40 whiff, 0.25 hard_hit, 0.20 chase, 0.15 zone)
    orig_w = dict(DRAFT_RULES["weights"])
    q25["score_original_draft_board"] = _score_role_board(
        q25,
        [
            ("whiff_rate", True, orig_w["whiff"]),
            ("hard_hit_rate", False, orig_w["hard_hit"]),
            ("chase_rate", True, orig_w["chase"]),
            ("zone_rate", True, orig_w["zone"]),
        ],
    )

    # 2. Within-2025 H1->H2 split-half reliability weighted observed board (zero 2026 leakage)
    stab_weights, split_half_r, stab_fallback = _compute_split_half_stability_weights(split_half_2025)
    q25["score_stability_weighted_observed"] = _score_role_board(
        q25,
        [
            ("whiff_rate", True, stab_weights["whiff"]),
            ("hard_hit_rate", False, stab_weights["hard_hit"]),
            ("chase_rate", True, stab_weights["chase"]),
            ("zone_rate", True, stab_weights["zone"]),
        ],
    )

    # 3. 2025 OOF model-enhanced board (expected_whiff_rate + stuff_plus + chase + zone)
    oof_specs: list[tuple[str, bool, float]] = [
        ("expected_whiff_rate", True, OOF_ENHANCED_WEIGHTS["expected_whiff_rate"]),
        ("stuff_plus", True, OOF_ENHANCED_WEIGHTS["stuff_plus"]),
        ("chase_rate", True, OOF_ENHANCED_WEIGHTS["chase_rate"]),
        ("zone_rate", True, OOF_ENHANCED_WEIGHTS["zone_rate"]),
    ]
    if not oof_available:
        # Graceful fallback when OOF parquets are absent: replace missing OOF terms with observed whiff/hard_hit
        oof_specs = [
            ("whiff_rate", True, OOF_ENHANCED_WEIGHTS["expected_whiff_rate"]),
            ("hard_hit_rate", False, OOF_ENHANCED_WEIGHTS["stuff_plus"]),
            ("chase_rate", True, OOF_ENHANCED_WEIGHTS["chase_rate"]),
            ("zone_rate", True, OOF_ENHANCED_WEIGHTS["zone_rate"]),
        ]
    q25["score_oof_model_enhanced"] = _score_role_board(q25, oof_specs)

    # Assign strictly-2025 lean labels BEFORE joining 2026 outcomes.
    q25["lean_2025"] = _assign_2025_leans(q25, split_half_2025)

    # Filter 2026 to qualified pitchers and join on pitcher_id.
    q26 = s26[pd.to_numeric(s26["pitches"], errors="coerce") >= min_pitches_2026].copy()
    q26["pitcher_id"] = q26["pitcher_id"].astype(int)

    eval_cols_26 = [
        col
        for col in (
            "pitcher_id",
            "pitches",
            "whiff_rate",
            "hard_hit_rate",
            "chase_rate",
            "zone_rate",
            "k_rate",
            "bb_rate",
            "k_minus_bb_rate",
            "run_value_per_100",
        )
        if col in q26.columns
    ]
    merged = q25.merge(q26[eval_cols_26], on="pitcher_id", how="inner", suffixes=("_2025", "_2026"))

    # Compute realized 2026 composite skill (within-role standardized +whiff +k_minus_bb -rv100).
    merged["composite_2026_skill"] = np.nan
    for role in ("starter", "reliever"):
        mask = (merged["role"] == role).to_numpy()
        if int(np.sum(mask)) < 2:
            continue
        sub = merged.loc[mask]
        comp_parts = []
        for col, sign in (
            ("whiff_rate_2026", 1.0),
            ("k_minus_bb_rate_2026", 1.0),
            ("run_value_per_100_2026", -1.0),
        ):
            arr = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)
            finite = arr[np.isfinite(arr)]
            if len(finite) >= 2 and float(np.std(finite)) > 1e-12:
                z = (np.where(np.isfinite(arr), arr, float(np.mean(finite))) - float(np.mean(finite))) / float(np.std(finite))
                comp_parts.append(sign * z)
        if comp_parts:
            merged.loc[mask, "composite_2026_skill"] = np.mean(comp_parts, axis=0)

    # Fallback global composite if a role bucket had < 2 rows.
    if merged["composite_2026_skill"].isna().any() and len(merged) >= 2:
        comp_parts = []
        for col, sign in (
            ("whiff_rate_2026", 1.0),
            ("k_minus_bb_rate_2026", 1.0),
            ("run_value_per_100_2026", -1.0),
        ):
            arr = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=float)
            finite = arr[np.isfinite(arr)]
            if len(finite) >= 2 and float(np.std(finite)) > 1e-12:
                z = (np.where(np.isfinite(arr), arr, float(np.mean(finite))) - float(np.mean(finite))) / float(np.std(finite))
                comp_parts.append(sign * z)
        if comp_parts:
            global_comp = np.mean(comp_parts, axis=0)
            merged["composite_2026_skill"] = merged["composite_2026_skill"].fillna(
                pd.Series(global_comp, index=merged.index)
            )

    target_col_map = {
        "whiff_rate": "whiff_rate_2026",
        "k_minus_bb_rate": "k_minus_bb_rate_2026",
        "run_value_per_100": "run_value_per_100_2026",
        "composite_2026_skill": "composite_2026_skill",
    }
    variant_meta = {
        "original_draft_board": {
            "score_col": "score_original_draft_board",
            "weights": orig_w,
        },
        "stability_weighted_observed": {
            "score_col": "score_stability_weighted_observed",
            "weights": stab_weights,
            "split_half_2025_reliability_r": split_half_r,
            "used_fallback_weights": bool(stab_fallback),
        },
        "oof_model_enhanced": {
            "score_col": "score_oof_model_enhanced",
            "weights": dict(OOF_ENHANCED_WEIGHTS),
            "oof_available": bool(oof_available),
        },
    }

    pids_all = merged["pitcher_id"].to_numpy(dtype=int)
    variants_out: dict[str, Any] = {}
    for variant in DRAFT_BOARD_VARIANTS:
        meta = variant_meta[variant]
        score_arr = merged[meta["score_col"]].to_numpy(dtype=float)
        targets_eval = {}
        for target_name, col_name in target_col_map.items():
            target_arr = pd.to_numeric(merged[col_name], errors="coerce").to_numpy(dtype=float)
            targets_eval[target_name] = _evaluate_score_vs_target(
                score_arr,
                target_arr,
                pids_all,
                n_boot=n_boot,
                seed=seed,
            )

        by_role: dict[str, Any] = {}
        for role in ("starter", "reliever"):
            rmask = (merged["role"] == role).to_numpy()
            by_role[role] = {
                "n": int(np.sum(rmask)),
                "composite_2026_skill": _evaluate_score_vs_target(
                    score_arr[rmask],
                    pd.to_numeric(merged.loc[rmask, "composite_2026_skill"], errors="coerce").to_numpy(dtype=float),
                    pids_all[rmask],
                    n_boot=n_boot,
                    seed=seed,
                ),
                "whiff_rate": _evaluate_score_vs_target(
                    score_arr[rmask],
                    pd.to_numeric(merged.loc[rmask, "whiff_rate_2026"], errors="coerce").to_numpy(dtype=float),
                    pids_all[rmask],
                    n_boot=n_boot,
                    seed=seed,
                ),
            }

        variants_out[variant] = {
            **{k: v for k, v in meta.items() if k != "score_col"},
            "targets": targets_eval,
            "by_role": by_role,
        }

    # Paired bootstrap comparison of alternative boards vs original_draft_board
    orig_scores = merged["score_original_draft_board"].to_numpy(dtype=float)
    comparisons_vs_original: dict[str, Any] = {}
    for alt_variant in ("stability_weighted_observed", "oof_model_enhanced"):
        alt_scores = merged[variant_meta[alt_variant]["score_col"]].to_numpy(dtype=float)
        comparisons_vs_original[alt_variant] = {
            target_name: _paired_spearman_diff_bootstrap(
                alt_scores,
                orig_scores,
                pd.to_numeric(merged[col_name], errors="coerce").to_numpy(dtype=float),
                n_boot=n_boot,
                seed=seed,
            )
            for target_name, col_name in target_col_map.items()
        }

    # Realized 2026 YoY changes by strictly-2025 lean cohort
    merged["yoy_whiff_change_pp"] = (
        pd.to_numeric(merged["whiff_rate_2026"], errors="coerce")
        - pd.to_numeric(merged["whiff_rate_2025"], errors="coerce")
    ) * 100.0
    merged["yoy_k_rate_change_pp"] = (
        pd.to_numeric(merged["k_rate_2026"], errors="coerce")
        - pd.to_numeric(merged["k_rate_2025"], errors="coerce")
    ) * 100.0
    merged["yoy_k_minus_bb_change_pp"] = (
        pd.to_numeric(merged["k_minus_bb_rate_2026"], errors="coerce")
        - pd.to_numeric(merged["k_minus_bb_rate_2025"], errors="coerce")
    ) * 100.0
    merged["yoy_run_value_per_100_change"] = (
        pd.to_numeric(merged["run_value_per_100_2026"], errors="coerce")
        - pd.to_numeric(merged["run_value_per_100_2025"], errors="coerce")
    )

    lean_cohorts: dict[str, Any] = {}
    for lean_key in ("breakout", "regression", "mixed", "steady"):
        grp = merged[merged["lean_2025"] == lean_key]
        if grp.empty:
            lean_cohorts[lean_key] = {
                "count": 0,
                "mean_yoy_whiff_change_pp": None,
                "mean_yoy_k_rate_change_pp": None,
                "mean_yoy_k_minus_bb_change_pp": None,
                "mean_yoy_run_value_per_100_change": None,
                "mean_2026_whiff_rate": None,
                "mean_2026_k_minus_bb_rate": None,
                "mean_2026_composite_skill": None,
            }
        else:
            def _col_mean(col: str) -> float | None:
                vals = pd.to_numeric(grp[col], errors="coerce").dropna()
                return float(vals.mean()) if len(vals) > 0 else None

            lean_cohorts[lean_key] = {
                "count": int(len(grp)),
                "mean_yoy_whiff_change_pp": _col_mean("yoy_whiff_change_pp"),
                "mean_yoy_k_rate_change_pp": _col_mean("yoy_k_rate_change_pp"),
                "mean_yoy_k_minus_bb_change_pp": _col_mean("yoy_k_minus_bb_change_pp"),
                "mean_yoy_run_value_per_100_change": _col_mean("yoy_run_value_per_100_change"),
                "mean_2026_whiff_rate": _col_mean("whiff_rate_2026"),
                "mean_2026_k_minus_bb_rate": _col_mean("k_minus_bb_rate_2026"),
                "mean_2026_composite_skill": _col_mean("composite_2026_skill"),
            }

    return {
        "draft_rules": {
            "minimum_pitches": int(min_pitches_2025),
            "minimum_pitches_2026": int(min_pitches_2026),
            "starter_batters_faced": int(starter_bf_threshold),
            "original_weights": orig_w,
        },
        "oof_available": bool(oof_available),
        "sample": {
            "qualified_2025": int(len(q25)),
            "qualified_2026": int(len(q26)),
            "qualified_both_seasons": int(len(merged)),
            "starters_2025": int((q25["role"] == "starter").sum()),
            "relievers_2025": int((q25["role"] == "reliever").sum()),
            "starters_both_seasons": int((merged["role"] == "starter").sum()),
            "relievers_both_seasons": int((merged["role"] == "reliever").sum()),
        },
        "variants": variants_out,
        "comparisons_vs_original": comparisons_vs_original,
        "lean_cohorts": lean_cohorts,
    }


def load_oof_2025_pitcher_aggregates(predictions_dir: Path | None) -> pd.DataFrame | None:
    """Load strictly 2025 OOF pitch-model parquets and aggregate to pitcher means."""
    if predictions_dir is None:
        return None
    root = Path(predictions_dir)
    if not root.is_dir():
        return None

    frames: list[pd.DataFrame] = []
    specs = (
        ("whiff_oof_2025.parquet", {"predicted_probability": "expected_whiff_rate"}),
        ("hard_hit_oof_2025.parquet", {"predicted_probability": "expected_hard_hit_rate"}),
        (
            "run_value_oof_2025.parquet",
            {
                "stuff_plus": "stuff_plus",
                "location_plus": "location_plus",
                "pitching_plus": "pitching_plus",
            },
        ),
    )
    for filename, col_map in specs:
        path = root / filename
        if not path.is_file():
            continue
        raw = pd.read_parquet(path)
        if raw.empty or "pitcher_id" not in raw.columns:
            continue
        if "game_date" in raw.columns:
            raw = raw[pd.to_datetime(raw["game_date"]) < pd.Timestamp("2026-01-01")].copy()
        if raw.empty:
            continue
        raw["pitcher_id"] = pd.to_numeric(raw["pitcher_id"], errors="coerce")
        raw = raw.dropna(subset=["pitcher_id"])
        if raw.empty:
            continue
        raw["pitcher_id"] = raw["pitcher_id"].astype(int)
        agg_dict = {
            target_col: (src_col, "mean")
            for src_col, target_col in col_map.items()
            if src_col in raw.columns
        }
        if not agg_dict:
            continue
        frames.append(raw.groupby("pitcher_id", as_index=False).agg(**agg_dict))

    if not frames:
        return None
    merged = frames[0]
    for extra in frames[1:]:
        merged = merged.merge(extra, on="pitcher_id", how="outer")
    return merged


def _load_or_build_forecast_backtest(
    appearances: pd.DataFrame,
    boundaries: dict[str, str],
    outputs_dir: Path,
) -> tuple[pd.DataFrame, str]:
    backtest_csv = outputs_dir / "forecast" / "backtest.csv"
    if backtest_csv.is_file():
        return pd.read_csv(backtest_csv), str(backtest_csv)
    pitch_daily = load_pitch_model_daily_aggregates(outputs_dir / "predictions")
    preds, history = chronological_predictions(
        appearances,
        boundaries,
        pitch_predictions=pitch_daily,
    )
    _, backtest = evaluate_backtest(preds, boundaries, negbin_alpha=history.negbin_alpha)
    return backtest, "computed_on_the_fly"


def _merge_backtest_with_outcomes(
    backtest: pd.DataFrame,
    appearances: pd.DataFrame,
) -> pd.DataFrame:
    bt = backtest.copy()
    bt["game_pk"] = bt["game_pk"].astype(int)
    bt["pitcher_id"] = bt["pitcher_id"].astype(int)
    bt["game_date"] = pd.to_datetime(bt["game_date"]).dt.strftime("%Y-%m-%d")

    starters = (
        appearances[appearances["is_starter"]]
        .copy()
        .drop_duplicates(subset=["game_pk", "pitcher_id"], keep="first")
    )
    starters["game_pk"] = starters["game_pk"].astype(int)
    starters["pitcher_id"] = starters["pitcher_id"].astype(int)
    starters["game_date"] = pd.to_datetime(starters["game_date"]).dt.strftime("%Y-%m-%d")

    outcome_cols = [
        col
        for col in (
            "game_pk",
            "pitcher_id",
            "pitcher_name",
            "pitcher_team",
            "opponent_team",
            "pitcher_throws",
            "venue_id",
            "pitches",
            "batters_faced",
            "strikeouts",
            "walks",
            "hits_allowed",
            "home_runs_allowed",
            "batted_balls",
            "measured_batted_balls",
            "hard_hits",
            "swings",
            "whiffs",
            "chases",
            "out_of_zone_pitches",
            "in_zone_pitches",
            "delta_run_exp",
        )
        if col in ("game_pk", "pitcher_id") or (col in starters.columns and col not in bt.columns)
    ]
    return bt.merge(starters[outcome_cols], on=["game_pk", "pitcher_id"], how="inner")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Run offline streaming policy backtest and 2025-to-2026 Draft Board validation."
    )
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument("--output", default="outputs/models/policy_backtest.json")
    parser.add_argument("--top-n-aces", type=int, default=30)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    database_path = project_path(config["paths"]["database"])
    outputs_dir = project_path(config["paths"]["outputs_dir"])
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_path(args.output)
    boundaries = config["model_evaluation"]

    with duckdb.connect(str(database_path), read_only=True) as conn:
        appearances = conn.execute(APPEARANCE_OUTCOMES_SQL).fetchdf()
        season_summary = conn.execute(SEASON_PITCHER_SUMMARY_SQL).fetchdf()
        split_half_2025 = conn.execute(SPLIT_HALF_2025_SQL).fetchdf()

    backtest_df, forecast_source = _load_or_build_forecast_backtest(
        appearances,
        boundaries,
        outputs_dir,
    )
    starts_with_outcomes = _merge_backtest_with_outcomes(backtest_df, appearances)

    streaming_result = run_streaming_policy_backtest(
        starts_with_outcomes,
        boundaries,
        appearances=appearances,
        k_values=(3, 5, 10),
        top_n_aces=args.top_n_aces,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    season_2025 = season_summary[season_summary["season"] == 2025].copy()
    season_2026 = season_summary[season_summary["season"] == 2026].copy()
    oof_2025 = load_oof_2025_pitcher_aggregates(outputs_dir / "predictions")

    draft_board_result = run_draft_board_cross_season_backtest(
        season_2025,
        season_2026,
        split_half_2025=split_half_2025,
        oof_2025=oof_2025,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config),
        "forecast_source": forecast_source,
        "n_boot": int(args.n_boot),
        "seed": int(args.seed),
        "streaming_policy_backtest": streaming_result,
        "draft_board_cross_season_backtest": draft_board_result,
    }
    _write_strict_json(payload, output_path)
    print(
        f"Policy backtest complete -> {output_path} "
        f"(test_weeks={streaming_result['test_weeks']}, "
        f"qualified_both_seasons={draft_board_result['sample']['qualified_both_seasons']})"
    )
    return payload


if __name__ == "__main__":
    main()
