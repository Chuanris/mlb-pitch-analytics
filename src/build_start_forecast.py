"""Pregame strikeout forecasts, chronological evaluation, and immutable archives.

The retrospective population is observed first pitchers in completed games, not
historical probable-starter announcements. Same-day pitch scores, velocity,
opponent stats, park stats, and outcomes never enter pregame features.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import duckdb
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import statsmodels.api as sm

from src.artifact_lineage import dataset_identity
from src.common import load_config, project_path
from src.model_stats import cluster_bootstrap_metric_diff


BASELINE_MODELS = ("league_mean", "recent_starts", "workload_opponent")
ML_MODELS = ("negbin_glm", "gbdt_poisson_k")
MODELS = (*BASELINE_MODELS, *ML_MODELS)
THIRTY_DAYS = pd.Timedelta(days=30)

NEGBIN_FEATURE_COLUMNS = (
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
)
GBDT_FEATURE_COLUMNS = (
    "expected_batters_faced",
    *NEGBIN_FEATURE_COLUMNS,
    "recent_starts",
    "workload_opponent",
)
PITCH_DAILY_COLUMNS = (
    "game_date",
    "pitcher_id",
    "whiff_sum",
    "whiff_count",
    "hard_hit_sum",
    "hard_hit_count",
    "stuff_plus_sum",
    "stuff_plus_count",
    "location_plus_sum",
    "location_plus_count",
    "pitching_plus_sum",
    "pitching_plus_count",
)

APPEARANCES_SQL = """
WITH ordered AS (
    SELECT *, FIRST_VALUE(pitcher_id) OVER (
        PARTITION BY game_pk, pitcher_team ORDER BY at_bat_number, pitch_number
    ) AS first_pitcher
    FROM silver.fact_pitch
), appearances AS (
    SELECT game_pk, game_date, pitcher_id, pitcher_team,
           ANY_VALUE(pitcher_name) AS pitcher_name,
           ANY_VALUE(batter_team) AS opponent_team,
           ANY_VALUE(pitcher_throws) AS pitcher_throws,
           BOOL_OR(pitcher_id = first_pitcher) AS is_starter,
           COUNT(*) AS pitches,
           COUNT(*) FILTER (WHERE plate_appearance_event IS NOT NULL
                             AND plate_appearance_event <> 'truncated_pa') AS batters_faced,
           SUM(CASE WHEN plate_appearance_event IN ('strikeout', 'strikeout_double_play') THEN 1 ELSE 0 END) AS strikeouts,
           COALESCE(
               AVG(release_speed) FILTER (WHERE pitch_type = 'FF'),
               AVG(release_speed) FILTER (WHERE pitch_family = 'Fastball')
           ) AS avg_ff_velocity
    FROM ordered GROUP BY game_pk, game_date, pitcher_id, pitcher_team
)
SELECT a.*, c.game_datetime_utc, c.venue_id FROM appearances a
JOIN silver.fact_game_context c USING (game_pk)
WHERE c.game_status IN ('Final','Game Over','Completed Early')
ORDER BY game_date, game_pk, pitcher_id
"""


def _empty_pitch_daily() -> pd.DataFrame:
    return pd.DataFrame(columns=list(PITCH_DAILY_COLUMNS))


def _dedupe_pitch_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    if "pitch_id" in frame.columns:
        return frame.drop_duplicates(subset=["pitch_id"], keep="first")
    return frame


def _aggregate_signal_frame(
    frame: pd.DataFrame | None,
    value_specs: list[tuple[str, str, str]],
) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["game_date", "pitcher_id"])
    work = _dedupe_pitch_frame(frame)
    required = ["game_date", "pitcher_id"]
    if any(col not in work.columns for col in required):
        return pd.DataFrame(columns=["game_date", "pitcher_id"])
    work = work.copy()
    work["game_date"] = pd.to_datetime(work["game_date"]).dt.normalize()
    work["pitcher_id"] = pd.to_numeric(work["pitcher_id"], errors="coerce")
    work = work.dropna(subset=["game_date", "pitcher_id"])
    if work.empty:
        return pd.DataFrame(columns=["game_date", "pitcher_id"])
    work["pitcher_id"] = work["pitcher_id"].astype(int)

    agg_dict: dict[str, tuple[str, str]] = {}
    for source_col, sum_col, count_col in value_specs:
        if source_col in work.columns:
            work[source_col] = pd.to_numeric(work[source_col], errors="coerce")
            agg_dict[sum_col] = (source_col, "sum")
            agg_dict[count_col] = (source_col, "count")
    if not agg_dict:
        return pd.DataFrame(columns=["game_date", "pitcher_id"])
    return work.groupby(["game_date", "pitcher_id"], as_index=False).agg(**agg_dict)


def load_pitch_model_daily_aggregates(predictions_dir: Path | None) -> pd.DataFrame:
    """Load OOF/val/test/recent pitch-model parquets and aggregate to pitcher-day sums/counts."""
    if predictions_dir is None:
        return _empty_pitch_daily()
    root = Path(predictions_dir)
    if not root.is_dir():
        return _empty_pitch_daily()

    suffixes = ("oof_2025", "val_predictions", "test_predictions", "recent_predictions")
    loaded: dict[str, pd.DataFrame] = {}
    for prefix, cols in (
        ("whiff", ["pitch_id", "game_date", "pitcher_id", "predicted_probability"]),
        ("hard_hit", ["pitch_id", "game_date", "pitcher_id", "predicted_probability"]),
        ("run_value", ["pitch_id", "game_date", "pitcher_id", "stuff_plus", "location_plus", "pitching_plus"]),
    ):
        parts = []
        for suffix in suffixes:
            path = root / f"{prefix}_{suffix}.parquet"
            if path.is_file():
                part = pd.read_parquet(path)
                keep = [c for c in cols if c in part.columns]
                parts.append(part[keep])
        if parts:
            loaded[prefix] = _dedupe_pitch_frame(pd.concat(parts, ignore_index=True))
    return aggregate_pitch_predictions(loaded)


def aggregate_pitch_predictions(
    pitch_predictions: Path | str | dict[str, pd.DataFrame] | pd.DataFrame | None,
) -> pd.DataFrame:
    """Normalize raw or pre-aggregated pitch-model outputs into pitcher-day sums and counts."""
    if pitch_predictions is None:
        return _empty_pitch_daily()
    if isinstance(pitch_predictions, (Path, str)):
        return load_pitch_model_daily_aggregates(Path(pitch_predictions))
    if isinstance(pitch_predictions, pd.DataFrame):
        if pitch_predictions.empty:
            return _empty_pitch_daily()
        if all(col in pitch_predictions.columns for col in PITCH_DAILY_COLUMNS):
            out = pitch_predictions[list(PITCH_DAILY_COLUMNS)].copy()
            out["game_date"] = pd.to_datetime(out["game_date"]).dt.normalize()
            out["pitcher_id"] = out["pitcher_id"].astype(int)
            return out.sort_values(["game_date", "pitcher_id"]).reset_index(drop=True)
        # Support a single combined pitch-level DataFrame if passed directly.
        whiff_col = next(
            (c for c in ("expected_whiff_rate", "whiff_probability", "predicted_whiff_probability") if c in pitch_predictions.columns),
            None,
        )
        hh_col = next(
            (c for c in ("expected_hard_hit_rate", "hard_hit_probability", "predicted_hard_hit_probability") if c in pitch_predictions.columns),
            None,
        )
        specs = []
        if whiff_col:
            specs.append((whiff_col, "whiff_sum", "whiff_count"))
        if hh_col:
            specs.append((hh_col, "hard_hit_sum", "hard_hit_count"))
        for col in ("stuff_plus", "location_plus", "pitching_plus"):
            if col in pitch_predictions.columns:
                specs.append((col, f"{col}_sum", f"{col}_count"))
        merged = _aggregate_signal_frame(pitch_predictions, specs)
    elif isinstance(pitch_predictions, dict):
        whiff_agg = _aggregate_signal_frame(
            pitch_predictions.get("whiff"),
            [("predicted_probability", "whiff_sum", "whiff_count")],
        )
        hh_agg = _aggregate_signal_frame(
            pitch_predictions.get("hard_hit"),
            [("predicted_probability", "hard_hit_sum", "hard_hit_count")],
        )
        rv_agg = _aggregate_signal_frame(
            pitch_predictions.get("run_value"),
            [
                ("stuff_plus", "stuff_plus_sum", "stuff_plus_count"),
                ("location_plus", "location_plus_sum", "location_plus_count"),
                ("pitching_plus", "pitching_plus_sum", "pitching_plus_count"),
            ],
        )
        frames = [f for f in (whiff_agg, hh_agg, rv_agg) if not f.empty]
        if not frames:
            return _empty_pitch_daily()
        merged = frames[0]
        for extra in frames[1:]:
            merged = merged.merge(extra, on=["game_date", "pitcher_id"], how="outer")
    else:
        raise TypeError(f"Unsupported pitch_predictions type: {type(pitch_predictions)!r}")

    if merged.empty:
        return _empty_pitch_daily()
    for col in PITCH_DAILY_COLUMNS:
        if col not in merged.columns:
            merged[col] = 0 if col.endswith("_count") else 0.0
        elif col.endswith("_count"):
            merged[col] = merged[col].fillna(0).astype(int)
        elif col.endswith("_sum"):
            merged[col] = merged[col].fillna(0.0).astype(float)
    return merged[list(PITCH_DAILY_COLUMNS)].sort_values(["game_date", "pitcher_id"]).reset_index(drop=True)


def _weighted_prior(frame: pd.DataFrame, sum_col: str, count_col: str, default: float) -> float:
    if frame.empty or sum_col not in frame.columns or count_col not in frame.columns:
        return float(default)
    total_count = float(frame[count_col].sum())
    if total_count <= 0.0:
        return float(default)
    return float(frame[sum_col].sum() / total_count)


def learn_priors(
    appearances: pd.DataFrame,
    train_end: str,
    pitch_daily: pd.DataFrame | None = None,
) -> dict:
    train = appearances[pd.to_datetime(appearances.game_date) <= pd.Timestamp(train_end)]
    starts = train[train.is_starter]
    if starts.empty or starts.batters_faced.sum() <= 0:
        raise ValueError("No completed training starts for the pregame baseline")
    opp_k_rate = float(train.strikeouts.sum() / train.batters_faced.sum())

    opp_k_rate_r = opp_k_rate
    opp_k_rate_l = opp_k_rate
    if "pitcher_throws" in train.columns:
        vs_r = train[train["pitcher_throws"] == "R"]
        if not vs_r.empty and vs_r.batters_faced.sum() > 0:
            opp_k_rate_r = float(vs_r.strikeouts.sum() / vs_r.batters_faced.sum())
        vs_l = train[train["pitcher_throws"] == "L"]
        if not vs_l.empty and vs_l.batters_faced.sum() > 0:
            opp_k_rate_l = float(vs_l.strikeouts.sum() / vs_l.batters_faced.sum())

    avg_ff_velocity = 93.5
    if "avg_ff_velocity" in starts.columns:
        velos = pd.to_numeric(starts["avg_ff_velocity"], errors="coerce").dropna()
        if not velos.empty:
            avg_ff_velocity = float(velos.mean())

    pitch_train = _empty_pitch_daily()
    if pitch_daily is not None and not pitch_daily.empty:
        pitch_train = pitch_daily[pd.to_datetime(pitch_daily["game_date"]) <= pd.Timestamp(train_end)]

    return {
        "start_bf": float(starts.batters_faced.mean()),
        "start_k": float(starts.strikeouts.mean()),
        "start_k_rate": float(starts.strikeouts.sum() / starts.batters_faced.sum()),
        "opponent_k_rate": opp_k_rate,
        "opponent_k_rate_vs_r": opp_k_rate_r,
        "opponent_k_rate_vs_l": opp_k_rate_l,
        "park_k_rate": opp_k_rate,
        "avg_ff_velocity": avg_ff_velocity,
        "days_rest": 5.0,
        "expected_whiff_rate": _weighted_prior(pitch_train, "whiff_sum", "whiff_count", 0.25),
        "expected_hard_hit_rate": _weighted_prior(pitch_train, "hard_hit_sum", "hard_hit_count", 0.38),
        "stuff_plus": _weighted_prior(pitch_train, "stuff_plus_sum", "stuff_plus_count", 100.0),
        "location_plus": _weighted_prior(pitch_train, "location_plus_sum", "location_plus_count", 100.0),
        "pitching_plus": _weighted_prior(pitch_train, "pitching_plus_sum", "pitching_plus_count", 100.0),
    }


def estimate_negbin_alpha(y_true, predicted_mean, n_params: int = 1) -> float:
    """Estimate NB2 overdispersion alpha >= 0 from Var(Y) = mu + alpha * mu^2."""
    y = np.asarray(y_true, dtype=float)
    mu = np.maximum(0.0, np.asarray(predicted_mean, dtype=float))
    valid = np.isfinite(y) & np.isfinite(mu)
    y = y[valid]
    mu = mu[valid]
    n = len(y)
    denom = float(np.sum(np.square(mu)))
    if n <= 1 or denom <= 1e-12:
        return 0.0
    dof_scale = float(n) / float(max(1, n - max(0, int(n_params))))
    alpha_raw = float(np.sum(dof_scale * np.square(y - mu) - mu) / denom)
    return float(max(0.0, min(5.0, alpha_raw)))


def negbin_scale(predicted_mean, alpha: float = 0.0, min_scale: float = 0.25):
    """Negative Binomial standard deviation scale sqrt(mu + alpha * mu^2) with positive floor."""
    mu = np.maximum(0.0, np.asarray(predicted_mean, dtype=float))
    alpha_clamped = max(0.0, float(alpha))
    return np.maximum(float(min_scale), np.sqrt(mu + alpha_clamped * np.square(mu)))


def adaptive_count_bounds(predicted_mean, scale, q_scaled: float):
    """Locally-weighted integer conformal count bounds guaranteed 0 <= lower_k <= upper_k."""
    mu = np.maximum(0.0, np.asarray(predicted_mean, dtype=float))
    s = np.maximum(0.0, np.asarray(scale, dtype=float))
    q = max(0.0, float(q_scaled))
    radius = q * s
    lower = np.maximum(0, np.ceil(mu - radius)).astype(int)
    upper = np.maximum(lower, np.floor(mu + radius)).astype(int)
    return lower, upper


def crps_count_distribution(
    y_true,
    predicted_mean,
    alpha: float = 0.0,
    *,
    per_row: bool = False,
):
    """Exact discrete Negative Binomial (or Poisson when alpha == 0) CRPS.

    For integer count distributions supported on {0, 1, ...},
        CRPS(F, y) = sum_{k=0}^{inf} (F(k) - 1{k >= y})^2.
    """
    y = np.maximum(0.0, np.asarray(y_true, dtype=float))
    mu = np.maximum(0.0, np.asarray(predicted_mean, dtype=float))
    if len(y) == 0:
        return np.array([], dtype=float) if per_row else float("nan")

    alpha_clamped = max(0.0, float(alpha))
    sigma = np.sqrt(mu + alpha_clamped * np.square(mu))
    k_max = int(
        max(
            40,
            np.ceil(float(np.max(y))) + 15,
            np.ceil(float(np.max(mu + 12.0 * sigma))) + 5,
        )
    )
    k_grid = np.arange(0, k_max + 1, dtype=float)[None, :]
    cdf = np.ones((len(mu), k_max + 1), dtype=float)
    pos = mu > 0.0
    if np.any(pos):
        mu_pos = mu[pos, None]
        if alpha_clamped <= 1e-10:
            cdf[pos] = poisson.cdf(k_grid, mu_pos)
        else:
            r_param = 1.0 / alpha_clamped
            p_param = 1.0 / (1.0 + alpha_clamped * mu_pos)
            cdf[pos] = nbinom.cdf(k_grid, r_param, p_param)
    indicator = (k_grid >= y[:, None]).astype(float)
    row_crps = np.sum(np.square(cdf - indicator), axis=1)
    if per_row:
        return row_crps
    return float(np.mean(row_crps))


def negbin_bayes_interval_width(
    predicted_mean,
    alpha: float = 0.0,
    nominal: float = 0.8,
) -> float:
    """Theoretical equal-tailed NegBin (or Poisson) central predictive interval width."""
    mu = np.maximum(0.0, np.asarray(predicted_mean, dtype=float))
    if len(mu) == 0:
        return float("nan")
    tail = (1.0 - float(nominal)) / 2.0
    lower = np.zeros(len(mu), dtype=float)
    upper = np.zeros(len(mu), dtype=float)
    pos = mu > 0.0
    if np.any(pos):
        mu_pos = mu[pos]
        alpha_clamped = max(0.0, float(alpha))
        if alpha_clamped <= 1e-10:
            lower[pos] = poisson.ppf(tail, mu_pos)
            upper[pos] = poisson.ppf(1.0 - tail, mu_pos)
        else:
            r_param = 1.0 / alpha_clamped
            p_param = 1.0 / (1.0 + alpha_clamped * mu_pos)
            lower[pos] = nbinom.ppf(tail, r_param, p_param)
            upper[pos] = nbinom.ppf(1.0 - tail, r_param, p_param)
    return float(np.mean(np.maximum(0.0, upper - lower)))


def _select_full_rank_features(
    frame: pd.DataFrame,
    candidate_columns: tuple[str, ...],
    max_features: int,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Standardize non-constant features and prune near-collinear columns cleanly."""
    selected_cols: list[str] = []
    selected_means: list[float] = []
    selected_stds: list[float] = []
    selected_z: list[np.ndarray] = []
    n = len(frame)
    for col in candidate_columns:
        if len(selected_cols) >= max_features:
            break
        if col not in frame.columns:
            continue
        raw = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(raw)):
            finite_vals = raw[np.isfinite(raw)]
            fill = float(np.mean(finite_vals)) if len(finite_vals) else 0.0
            raw = np.where(np.isfinite(raw), raw, fill)
        mean = float(np.mean(raw))
        std = float(np.std(raw))
        if std <= 1e-8:
            continue
        z = (raw - mean) / std
        if selected_z:
            basis = np.column_stack(selected_z)
            coef, _, _, _ = np.linalg.lstsq(basis, z, rcond=None)
            resid = z - basis @ coef
            if float(np.sqrt(np.mean(np.square(resid)))) < 0.15:
                continue
        selected_cols.append(col)
        selected_means.append(mean)
        selected_stds.append(std)
        selected_z.append(z)
    if selected_z:
        Z = np.column_stack(selected_z)
    else:
        Z = np.empty((n, 0), dtype=float)
    return (
        selected_cols,
        np.asarray(selected_means, dtype=float),
        np.asarray(selected_stds, dtype=float),
        Z,
    )


class NegBinGLMModel:
    """Negative Binomial GLM with log(expected_batters_faced) offset fitted on 2025 training starts."""

    def __init__(self, feature_columns: tuple[str, ...] = NEGBIN_FEATURE_COLUMNS):
        self.feature_columns = feature_columns
        self.active_features_: list[str] = []
        self.means_: np.ndarray = np.array([], dtype=float)
        self.stds_: np.ndarray = np.array([], dtype=float)
        self.params_: np.ndarray = np.array([np.log(0.22)], dtype=float)
        self.alpha_: float = 0.0
        self.fallback_rate_: float = 0.22

    def fit(self, train_df: pd.DataFrame) -> "NegBinGLMModel":
        bf = pd.to_numeric(train_df["expected_batters_faced"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(train_df["actual_k"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(bf) & (bf > 0.0) & np.isfinite(y) & (y >= 0.0)
        if not np.any(valid):
            return self

        work = train_df.loc[valid].reset_index(drop=True)
        bf_v = bf[valid]
        y_v = y[valid]
        self.fallback_rate_ = float(np.clip(float(y_v.sum()) / max(float(bf_v.sum()), 1e-6), 0.02, 0.70))
        if float(y_v.sum()) <= 0.0:
            self.active_features_ = []
            self.means_ = np.array([], dtype=float)
            self.stds_ = np.array([], dtype=float)
            self.params_ = np.array([np.log(self.fallback_rate_)], dtype=float)
            self.alpha_ = 0.0
            return self

        offset = np.log(np.maximum(bf_v, 1e-6))
        max_feats = 0 if len(y_v) < 15 else max(1, min(len(self.feature_columns), len(y_v) // 4))
        active_cols, means, stds, Z = _select_full_rank_features(work, self.feature_columns, max_feats)
        X_design = np.column_stack([np.ones(len(y_v), dtype=float), Z]) if Z.shape[1] > 0 else np.ones((len(y_v), 1), dtype=float)

        try:
            pois_res = sm.GLM(y_v, X_design, family=sm.families.Poisson(), offset=offset).fit(maxiter=100)
            mu_hat = np.asarray(pois_res.predict(X_design, offset=offset), dtype=float)
            if not (np.all(np.isfinite(pois_res.params)) and np.all(np.isfinite(mu_hat))):
                raise ValueError("Non-finite Poisson GLM fit")
            alpha_hat = estimate_negbin_alpha(y_v, mu_hat, n_params=X_design.shape[1])
            chosen_params = np.asarray(pois_res.params, dtype=float)
            if alpha_hat > 0.0:
                try:
                    nb_res = sm.GLM(
                        y_v,
                        X_design,
                        family=sm.families.NegativeBinomial(alpha=alpha_hat),
                        offset=offset,
                    ).fit(maxiter=100)
                    if nb_res.converged and np.all(np.isfinite(nb_res.params)):
                        chosen_params = np.asarray(nb_res.params, dtype=float)
                except Exception:
                    pass
            self.active_features_ = active_cols
            self.means_ = means
            self.stds_ = stds
            self.params_ = chosen_params
            self.alpha_ = alpha_hat
        except Exception:
            self.active_features_ = []
            self.means_ = np.array([], dtype=float)
            self.stds_ = np.array([], dtype=float)
            self.params_ = np.array([np.log(self.fallback_rate_)], dtype=float)
            self.alpha_ = estimate_negbin_alpha(y_v, bf_v * self.fallback_rate_, n_params=1)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        bf = pd.to_numeric(frame["expected_batters_faced"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        preds = np.zeros(len(frame), dtype=float)
        pos = bf > 0.0
        if not np.any(pos):
            return preds
        sub = frame.loc[pos]
        if self.active_features_:
            cols = []
            for idx, col in enumerate(self.active_features_):
                val = pd.to_numeric(sub[col], errors="coerce").fillna(self.means_[idx]).to_numpy(dtype=float)
                z = np.clip((val - self.means_[idx]) / self.stds_[idx], -6.0, 6.0)
                cols.append(z)
            X_design = np.column_stack([np.ones(len(sub), dtype=float), *cols])
        else:
            X_design = np.ones((len(sub), 1), dtype=float)
        eta = np.clip(X_design @ self.params_, -10.0, 2.0)
        rate = np.clip(np.exp(eta), 0.01, 0.85)
        preds[pos] = np.clip(bf[pos] * rate, 0.0, 27.0)
        return preds


class GBDTPoissonModel:
    """Poisson gradient-boosted count model (LightGBM with HGB fallback on small samples)."""

    def __init__(self, feature_columns: tuple[str, ...] = GBDT_FEATURE_COLUMNS):
        self.feature_columns = feature_columns
        self.medians_: np.ndarray = np.zeros(len(feature_columns), dtype=float)
        self.estimator_ = None
        self.backend_: str = "constant_rate_fallback"
        self.fallback_rate_: float = 0.22

    def _to_matrix(self, frame: pd.DataFrame, fit: bool = False) -> np.ndarray:
        cols = []
        for idx, col in enumerate(self.feature_columns):
            if col in frame.columns:
                arr = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
            else:
                arr = np.full(len(frame), np.nan, dtype=float)
            if fit:
                finite = arr[np.isfinite(arr)]
                self.medians_[idx] = float(np.median(finite)) if len(finite) else 0.0
            arr = np.where(np.isfinite(arr), arr, self.medians_[idx])
            cols.append(arr)
        return np.column_stack(cols) if cols else np.zeros((len(frame), 0), dtype=float)

    def fit(self, train_df: pd.DataFrame) -> "GBDTPoissonModel":
        bf = pd.to_numeric(train_df["expected_batters_faced"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        y = np.maximum(0.0, pd.to_numeric(train_df["actual_k"], errors="coerce").fillna(0.0).to_numpy(dtype=float))
        if len(y) == 0:
            return self
        self.fallback_rate_ = float(np.clip(float(y.sum()) / max(float(bf.sum()), 1e-6), 0.02, 0.70))
        X = self._to_matrix(train_df, fit=True)
        if len(y) < 10 or float(y.sum()) <= 0.0 or float(np.std(y)) <= 1e-8:
            self.estimator_ = None
            self.backend_ = "constant_rate_fallback"
            return self
        if len(y) >= 40:
            estimator = LGBMRegressor(
                objective="poisson",
                n_estimators=200,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=min(20, max(5, len(y) // 10)),
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                verbose=-1,
                random_state=42,
            )
            estimator.fit(X, y)
            self.estimator_ = estimator
            self.backend_ = "lightgbm_poisson"
        else:
            estimator = HistGradientBoostingRegressor(
                loss="poisson",
                max_iter=60,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=max(2, len(y) // 8),
                l2_regularization=1.0,
                random_state=42,
            )
            estimator.fit(X, y)
            self.estimator_ = estimator
            self.backend_ = "hist_gradient_boosting_poisson"
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        bf = pd.to_numeric(frame["expected_batters_faced"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        preds = np.zeros(len(frame), dtype=float)
        pos = bf > 0.0
        if not np.any(pos):
            return preds
        if self.estimator_ is None:
            preds[pos] = np.clip(bf[pos] * self.fallback_rate_, 0.0, 27.0)
            return preds
        X = self._to_matrix(frame.loc[pos], fit=False)
        raw = np.asarray(self.estimator_.predict(X), dtype=float)
        preds[pos] = np.clip(np.where(np.isfinite(raw), raw, bf[pos] * self.fallback_rate_), 0.0, 27.0)
        return preds


class PregameHistory:
    def __init__(self, priors: dict):
        self.priors = priors
        self.starts = defaultdict(lambda: deque(maxlen=5))
        self.velo_history = defaultdict(lambda: deque(maxlen=15))
        self.pitcher_throws: dict[int, str] = {}
        self.opponents = defaultdict(deque)
        self.opponents_by_hand = defaultdict(deque)
        self.park_history = defaultdict(list)
        self.park_totals = defaultdict(lambda: [0, 0])
        self.pitch_scores = defaultdict(deque)
        self.data_through = None
        self.fitted_models: dict[str, object] = {}
        self.negbin_alpha: float = 0.0
        self.has_pitch_model_data: bool = False

    def set_fitted_models(self, models: dict[str, object], negbin_alpha: float) -> None:
        self.fitted_models = dict(models)
        self.negbin_alpha = max(0.0, float(negbin_alpha))

    def features(
        self,
        pitcher_id: int,
        opponent_team: str,
        game_date,
        pitcher_throws: str | None = None,
        venue_id: int | None = None,
        include_ml_predictions: bool = True,
    ) -> dict:
        date = game_date if isinstance(game_date, pd.Timestamp) else pd.Timestamp(game_date)
        cutoff_30 = date - THIRTY_DAYS
        pid = int(pitcher_id)
        # Filter explicitly as a second safeguard for direct callers and archives.
        starts = [r for r in self.starts[pid] if r["game_date"] < date]
        opponent = [
            r
            for r in self.opponents[str(opponent_team)]
            if cutoff_30 <= r["game_date"] < date
        ]
        bf = sum(r["batters_faced"] for r in starts)
        ks = sum(r["strikeouts"] for r in starts)
        opponent_bf = sum(r["batters_faced"] for r in opponent)
        opponent_ks = sum(r["strikeouts"] for r in opponent)
        expected_bf = (bf + 3 * self.priors["start_bf"]) / (len(starts) + 3)
        k_rate = (ks + 50 * self.priors["start_k_rate"]) / (bf + 50)
        opponent_rate = (opponent_ks + 100 * self.priors["opponent_k_rate"]) / (opponent_bf + 100)
        adjustment = float(np.clip((opponent_rate / self.priors["opponent_k_rate"]) ** 0.5, 0.8, 1.2))

        # Handedness-split opponent K rate (strictly prior-day, 30d rolling).
        hand = pitcher_throws if pitcher_throws in ("R", "L") else self.pitcher_throws.get(pid)
        if hand in ("R", "L"):
            opp_hand_rows = [
                r
                for r in self.opponents_by_hand[(str(opponent_team), hand)]
                if cutoff_30 <= r["game_date"] < date
            ]
            opp_hand_bf = sum(r["batters_faced"] for r in opp_hand_rows)
            opp_hand_ks = sum(r["strikeouts"] for r in opp_hand_rows)
            hand_prior = self.priors.get(
                "opponent_k_rate_vs_r" if hand == "R" else "opponent_k_rate_vs_l",
                self.priors["opponent_k_rate"],
            )
            opponent_hand_k_rate = (opp_hand_ks + 100 * hand_prior) / (opp_hand_bf + 100)
        else:
            opponent_hand_k_rate = opponent_rate

        # Prior-only park K factor (expanding history, shrunk toward league prior).
        park_prior = self.priors.get("park_k_rate", self.priors["opponent_k_rate"])
        if venue_id is not None and not pd.isna(venue_id):
            vid = int(venue_id)
            if self.data_through is None or date > self.data_through:
                park_bf, park_ks = self.park_totals[vid]
            else:
                prior_park = [r for r in self.park_history[vid] if r["game_date"] < date]
                park_bf = sum(r["batters_faced"] for r in prior_park)
                park_ks = sum(r["strikeouts"] for r in prior_park)
            park_k_rate = (park_ks + 300 * park_prior) / (park_bf + 300)
            park_k_factor = float(np.clip(park_k_rate / max(park_prior, 1e-6), 0.85, 1.15))
        else:
            park_k_factor = 1.0

        # Strictly prior-day rolling 30d pitch-model aggregates.
        pitch_rows = [
            r
            for r in self.pitch_scores[pid]
            if cutoff_30 <= r["game_date"] < date
        ]
        whiff_sum = sum(r["whiff_sum"] for r in pitch_rows)
        whiff_cnt = sum(r["whiff_count"] for r in pitch_rows)
        hh_sum = sum(r["hard_hit_sum"] for r in pitch_rows)
        hh_cnt = sum(r["hard_hit_count"] for r in pitch_rows)
        stuff_sum = sum(r["stuff_plus_sum"] for r in pitch_rows)
        stuff_cnt = sum(r["stuff_plus_count"] for r in pitch_rows)
        loc_sum = sum(r["location_plus_sum"] for r in pitch_rows)
        loc_cnt = sum(r["location_plus_count"] for r in pitch_rows)
        pitching_sum = sum(r["pitching_plus_sum"] for r in pitch_rows)
        pitching_cnt = sum(r["pitching_plus_count"] for r in pitch_rows)

        expected_whiff_rate = (whiff_sum + 50 * self.priors.get("expected_whiff_rate", 0.25)) / (whiff_cnt + 50)
        expected_hard_hit_rate = (hh_sum + 30 * self.priors.get("expected_hard_hit_rate", 0.38)) / (hh_cnt + 30)
        stuff_plus = (stuff_sum + 100 * self.priors.get("stuff_plus", 100.0)) / (stuff_cnt + 100)
        location_plus = (loc_sum + 100 * self.priors.get("location_plus", 100.0)) / (loc_cnt + 100)
        pitching_plus = (pitching_sum + 100 * self.priors.get("pitching_plus", 100.0)) / (pitching_cnt + 100)

        # Prior fastball velocity & recent trend (strictly prior starts).
        velo_rows = [r for r in self.velo_history[pid] if r["game_date"] < date]
        prior_velo_default = self.priors.get("avg_ff_velocity", 93.5)
        if velo_rows:
            recent_velos = [r["avg_ff_velocity"] for r in velo_rows[-3:]]
            all_velos = [r["avg_ff_velocity"] for r in velo_rows]
            prior_ff_velocity = (sum(recent_velos) + 2 * prior_velo_default) / (len(recent_velos) + 2)
            ff_velo_trend = float(np.mean(recent_velos) - np.mean(all_velos)) if len(all_velos) >= 2 else 0.0
        else:
            prior_ff_velocity = float(prior_velo_default)
            ff_velo_trend = 0.0

        # Days rest since previous start, clipped to [0, 15].
        if starts:
            days_rest = float(np.clip((date - starts[-1]["game_date"]).days, 0.0, 15.0))
        else:
            days_rest = float(self.priors.get("days_rest", 5.0))

        row = {
            "prior_starts": len(starts),
            "prior_batters_faced": bf,
            "opponent_prior_pa": opponent_bf,
            "expected_batters_faced": expected_bf,
            "pitcher_k_rate": k_rate,
            "opponent_k_rate": opponent_rate,
            "opponent_hand_k_rate": opponent_hand_k_rate,
            "opponent_adjustment": adjustment,
            "park_k_factor": park_k_factor,
            "expected_whiff_rate": float(expected_whiff_rate),
            "expected_hard_hit_rate": float(expected_hard_hit_rate),
            "stuff_plus": float(stuff_plus),
            "location_plus": float(location_plus),
            "pitching_plus": float(pitching_plus),
            "pitch_model_pitches_30d": int(max(stuff_cnt, whiff_cnt)),
            "prior_ff_velocity": float(prior_ff_velocity),
            "ff_velo_trend": float(ff_velo_trend),
            "days_rest": days_rest,
            "last_start_date": str(starts[-1]["game_date"].date()) if starts else None,
            "feature_data_through": str(self.data_through.date()) if self.data_through is not None else None,
            "league_mean": self.priors["start_k"],
            "recent_starts": (ks + 3 * self.priors["start_k"]) / (len(starts) + 3),
            "workload_opponent": expected_bf * k_rate * adjustment,
        }
        if include_ml_predictions and self.fitted_models:
            single = pd.DataFrame([row])
            for name, fitted in self.fitted_models.items():
                row[name] = float(fitted.predict(single)[0])
        return row

    def observe_day(
        self,
        date,
        rows: pd.DataFrame,
        pitch_day: pd.DataFrame | None = None,
    ) -> None:
        date = date if isinstance(date, pd.Timestamp) else pd.Timestamp(date)
        cutoff_30 = date - THIRTY_DAYS
        if self.data_through is not None and date <= self.data_through:
            raise ValueError("History must be updated once per day in chronological order")
        for row in rows.to_dict("records"):
            pid = int(row["pitcher_id"])
            throws = row.get("pitcher_throws")
            if throws in ("R", "L"):
                self.pitcher_throws[pid] = str(throws)
            record = {
                "game_date": date,
                "batters_faced": int(row["batters_faced"]),
                "strikeouts": int(row["strikeouts"]),
            }
            if row["is_starter"]:
                self.starts[pid].append(record)
                velo = row.get("avg_ff_velocity")
                if velo is not None and not pd.isna(velo):
                    self.velo_history[pid].append({"game_date": date, "avg_ff_velocity": float(velo)})

        for team, group in rows.groupby("opponent_team"):
            history = self.opponents[str(team)]
            history.append({
                "game_date": date,
                "batters_faced": int(group.batters_faced.sum()),
                "strikeouts": int(group.strikeouts.sum()),
            })
            while history and history[0]["game_date"] < cutoff_30:
                history.popleft()

        if "pitcher_throws" in rows.columns:
            valid_hand = rows[rows["pitcher_throws"].isin(["R", "L"])]
            for (team, hand), group in valid_hand.groupby(["opponent_team", "pitcher_throws"]):
                hand_hist = self.opponents_by_hand[(str(team), str(hand))]
                hand_hist.append({
                    "game_date": date,
                    "batters_faced": int(group.batters_faced.sum()),
                    "strikeouts": int(group.strikeouts.sum()),
                })
                while hand_hist and hand_hist[0]["game_date"] < cutoff_30:
                    hand_hist.popleft()

        if "venue_id" in rows.columns:
            valid_venues = rows.dropna(subset=["venue_id"])
            for venue_id, group in valid_venues.groupby("venue_id"):
                vid = int(venue_id)
                v_bf = int(group.batters_faced.sum())
                v_ks = int(group.strikeouts.sum())
                self.park_history[vid].append({"game_date": date, "batters_faced": v_bf, "strikeouts": v_ks})
                self.park_totals[vid][0] += v_bf
                self.park_totals[vid][1] += v_ks

        if pitch_day is not None and not pitch_day.empty:
            self.has_pitch_model_data = True
            for prow in pitch_day.to_dict("records"):
                pid = int(prow["pitcher_id"])
                p_hist = self.pitch_scores[pid]
                p_hist.append({
                    "game_date": date,
                    "whiff_sum": float(prow["whiff_sum"]),
                    "whiff_count": int(prow["whiff_count"]),
                    "hard_hit_sum": float(prow["hard_hit_sum"]),
                    "hard_hit_count": int(prow["hard_hit_count"]),
                    "stuff_plus_sum": float(prow["stuff_plus_sum"]),
                    "stuff_plus_count": int(prow["stuff_plus_count"]),
                    "location_plus_sum": float(prow["location_plus_sum"]),
                    "location_plus_count": int(prow["location_plus_count"]),
                    "pitching_plus_sum": float(prow["pitching_plus_sum"]),
                    "pitching_plus_count": int(prow["pitching_plus_count"]),
                })
                while p_hist and p_hist[0]["game_date"] < cutoff_30:
                    p_hist.popleft()

        self.data_through = date


def chronological_predictions(
    appearances: pd.DataFrame,
    boundaries: dict,
    pitch_predictions: Path | str | dict[str, pd.DataFrame] | pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, PregameHistory]:
    pitch_daily = aggregate_pitch_predictions(pitch_predictions)
    history = PregameHistory(learn_priors(appearances, boundaries["train_end"], pitch_daily=pitch_daily))
    data = appearances.copy()
    data["game_date"] = pd.to_datetime(data.game_date).dt.normalize()

    pitch_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    if not pitch_daily.empty:
        for p_date, p_group in pitch_daily.groupby("game_date", sort=True):
            pitch_by_date[pd.Timestamp(p_date)] = p_group

    train_end = pd.Timestamp(boundaries["train_end"])
    val_start = pd.Timestamp(boundaries["validation_start"])
    test_end = pd.Timestamp(boundaries["test_end"])

    train_rows = []
    eval_rows = []
    models_fitted = False

    for date, games in data.groupby("game_date", sort=True):
        if date > train_end and not models_fitted:
            train_df = pd.DataFrame(train_rows)
            negbin_model = NegBinGLMModel().fit(train_df)
            gbdt_model = GBDTPoissonModel().fit(train_df)
            history.set_fitted_models(
                {"negbin_glm": negbin_model, "gbdt_poisson_k": gbdt_model},
                negbin_alpha=negbin_model.alpha_,
            )
            models_fitted = True

        if date <= train_end:
            # Collect strictly prior-day 2025 training features BEFORE observing that day.
            for row in games[games.is_starter].to_dict("records"):
                feats = history.features(
                    row["pitcher_id"],
                    row["opponent_team"],
                    date,
                    pitcher_throws=row.get("pitcher_throws"),
                    venue_id=row.get("venue_id"),
                    include_ml_predictions=False,
                )
                train_rows.append({
                    "game_pk": int(row["game_pk"]),
                    "pitcher_id": int(row["pitcher_id"]),
                    "game_date": str(date.date()),
                    "actual_k": int(row["strikeouts"]),
                    **feats,
                })
        elif val_start <= date <= test_end:
            # Score every start on this date BEFORE observing any result or pitch score that day.
            for row in games[games.is_starter].to_dict("records"):
                feats = history.features(
                    row["pitcher_id"],
                    row["opponent_team"],
                    date,
                    pitcher_throws=row.get("pitcher_throws"),
                    venue_id=row.get("venue_id"),
                    include_ml_predictions=False,
                )
                eval_rows.append({
                    "game_pk": int(row["game_pk"]),
                    "pitcher_id": int(row["pitcher_id"]),
                    "game_date": str(date.date()),
                    "actual_k": int(row["strikeouts"]),
                    **feats,
                })
        history.observe_day(date, games, pitch_day=pitch_by_date.get(date))

    if not models_fitted and train_rows:
        train_df = pd.DataFrame(train_rows)
        negbin_model = NegBinGLMModel().fit(train_df)
        gbdt_model = GBDTPoissonModel().fit(train_df)
        history.set_fitted_models(
            {"negbin_glm": negbin_model, "gbdt_poisson_k": gbdt_model},
            negbin_alpha=negbin_model.alpha_,
        )

    predictions = pd.DataFrame(eval_rows)
    if not predictions.empty and history.fitted_models:
        for model_name, fitted in history.fitted_models.items():
            predictions[model_name] = fitted.predict(predictions)
    predictions.attrs["negbin_alpha"] = float(history.negbin_alpha)
    return predictions, history


def count_bounds(predicted, radius: float):
    lower = np.maximum(0, np.ceil(np.asarray(predicted) - radius)).astype(int)
    upper = np.maximum(lower, np.floor(np.asarray(predicted) + radius)).astype(int)
    return lower, upper


def summarize_errors(
    frame: pd.DataFrame,
    model: str,
    radius: float | None = None,
    *,
    q_scaled: float | None = None,
    negbin_alpha: float = 0.0,
) -> dict:
    predicted = np.maximum(0.0, frame[model].to_numpy(dtype=float))
    actual = frame.actual_k.to_numpy(dtype=float)
    if q_scaled is not None:
        scales = negbin_scale(predicted, negbin_alpha)
        lower, upper = adaptive_count_bounds(predicted, scales, q_scaled)
    else:
        lower, upper = count_bounds(predicted, 0.0 if radius is None else float(radius))
    return {
        "rows": int(len(frame)),
        "mae": float(np.abs(predicted - actual).mean()),
        "rmse": float(np.sqrt(np.square(predicted - actual).mean())),
        "bias": float((predicted - actual).mean()),
        "crps": float(crps_count_distribution(actual, predicted, alpha=negbin_alpha)),
        "interval_coverage": float(((actual >= lower) & (actual <= upper)).mean()),
        "mean_interval_width": float((upper - lower).mean()),
        "bayes_interval_width_80": float(negbin_bayes_interval_width(predicted, alpha=negbin_alpha, nominal=0.8)),
    }


def _calibrate_q_scaled(calibration: pd.DataFrame, model: str, negbin_alpha: float, nominal: float = 0.8) -> float:
    pred = np.maximum(0.0, calibration[model].to_numpy(dtype=float))
    actual = calibration["actual_k"].to_numpy(dtype=float)
    scales = negbin_scale(pred, negbin_alpha)
    scores = np.abs(actual - pred) / scales
    quantile = min(1.0, float(np.ceil((len(scores) + 1) * nominal) / len(scores)))
    return float(np.quantile(scores, quantile, method="higher"))


def evaluate_backtest(
    predictions: pd.DataFrame,
    boundaries: dict,
    negbin_alpha: float | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict, pd.DataFrame]:
    alpha_hat = max(
        0.0,
        float(negbin_alpha if negbin_alpha is not None else predictions.attrs.get("negbin_alpha", 0.0)),
    )
    available_models = tuple(model for model in MODELS if model in predictions.columns)
    if not available_models:
        raise ValueError("No recognized forecast model columns found in predictions DataFrame")

    validation = predictions[predictions.game_date < boundaries["test_start"]]
    test = predictions[predictions.game_date >= boundaries["test_start"]]
    dates = sorted(validation.game_date.unique())
    if len(dates) < 4 or test.empty:
        raise ValueError("Need at least four validation dates and nonempty fixed test data")
    cut = dates[max(1, min(len(dates) - 1, int(len(dates) * 0.7)))]
    selection = validation[validation.game_date < cut]
    calibration = validation[validation.game_date >= cut]
    champion = min(available_models, key=lambda model: float((selection[model] - selection.actual_k).abs().mean()))

    # Validation tail is separate from model selection. Coverage is measured on
    # held-out starts, not guaranteed under temporal distribution shift.
    error = (calibration[champion] - calibration.actual_k).abs().to_numpy(dtype=float)
    quantile = min(1.0, float(np.ceil((len(error) + 1) * 0.8) / len(error)))
    radius = float(np.quantile(error, quantile, method="higher"))
    q_scaled_by_model = {
        model: _calibrate_q_scaled(calibration, model, alpha_hat, nominal=0.8)
        for model in available_models
    }
    champion_q_scaled = q_scaled_by_model[champion]

    # Paired game-clustered bootstrap on fixed test split vs recent_starts baseline.
    reference_model = "recent_starts" if "recent_starts" in available_models else available_models[0]
    test_y = test["actual_k"].to_numpy(dtype=float)
    test_ref = np.maximum(0.0, test[reference_model].to_numpy(dtype=float))
    test_clusters = test["game_pk"].to_numpy()

    boot_mae_by_model: dict[str, dict] = {}
    for model in available_models:
        boot_mae_by_model[model] = cluster_bootstrap_metric_diff(
            test_y,
            np.maximum(0.0, test[model].to_numpy(dtype=float)),
            test_ref,
            test_clusters,
            metric_fn=mean_absolute_error,
            n_boot=n_boot,
            seed=seed,
        )

    champ_pred_test = np.maximum(0.0, test[champion].to_numpy(dtype=float))
    champ_boot_rmse = cluster_bootstrap_metric_diff(
        test_y,
        champ_pred_test,
        test_ref,
        test_clusters,
        metric_fn=root_mean_squared_error,
        n_boot=n_boot,
        seed=seed,
    )
    champ_boot_crps = cluster_bootstrap_metric_diff(
        test_y,
        champ_pred_test,
        test_ref,
        test_clusters,
        metric_fn=lambda y_arr, p_arr: crps_count_distribution(y_arr, p_arr, alpha=alpha_hat),
        n_boot=n_boot,
        seed=seed,
    )

    rows = []
    for model in available_models:
        boot = boot_mae_by_model[model]
        rows.append({
            "model": model,
            "is_selected": bool(model == champion),
            "selection_mae": float((selection[model] - selection.actual_k).abs().mean()),
            "test_start": boundaries["test_start"],
            "test_end": boundaries["test_end"],
            "q_scaled": float(q_scaled_by_model[model]),
            **summarize_errors(test, model, q_scaled=q_scaled_by_model[model], negbin_alpha=alpha_hat),
            "mae_diff_vs_recent_starts": float(boot["diff"]),
            "mae_diff_ci_low": float(boot["ci_low"]),
            "mae_diff_ci_high": float(boot["ci_high"]),
            "mae_diff_p_value": float(boot["p_value"]),
            "mae_diff_significant": bool(boot["is_significant"]),
            "bootstrap_n_clusters": int(boot["n_clusters"]),
        })

    monthly = [
        {
            "month": month,
            "model": champion,
            **summarize_errors(group, champion, q_scaled=champion_q_scaled, negbin_alpha=alpha_hat),
        }
        for month, group in test.groupby(test.game_date.str[:7])
    ]
    champ_row = next(row for row in rows if row["is_selected"])
    manifest = {
        "champion": champion,
        "interval_method": "adaptive_conformal_negbin",
        "interval_radius": radius,
        "q_scaled": champion_q_scaled,
        "negbin_alpha": alpha_hat,
        "interval_nominal": 0.8,
        "bayes_interval_width_80": float(champ_row["bayes_interval_width_80"]),
        "selection_end": str(selection.game_date.max()),
        "calibration_start": cut,
        "calibration_end": str(calibration.game_date.max()),
        "calibration_rows": int(len(calibration)),
        "boundaries": boundaries,
        "bootstrap_vs_recent_starts": {
            "champion": champion,
            "baseline": reference_model,
            "metric": "mae",
            **boot_mae_by_model[champion],
            "rmse": champ_boot_rmse,
            "crps": champ_boot_crps,
            "by_model": boot_mae_by_model,
        },
        "test_metrics": rows,
        "monthly_test_metrics": monthly,
        "population": "Observed first pitchers in completed regular-season games; includes openers and short starts",
        "limitations": [
            "Retrospective feature backtest; no archived probable-starter selection or cancellation replay.",
            "Counts completed recorded plate appearances; no official innings-pitched target.",
            "Prior-day data only; no current-game velocity, location, workload, pitch-model scores, or outcomes.",
            "Empirical adaptive conformal interval coverage may change under distribution shift; not a guarantee.",
            "No confirmed lineup, injury, pitch-limit, or game-day weather adjustments.",
        ],
    }
    predictions = predictions.copy()
    predictions["split"] = np.where(
        predictions.game_date >= boundaries["test_start"],
        "test",
        np.where(predictions.game_date >= cut, "calibration", "selection"),
    )
    predictions["predicted_k"] = np.maximum(0.0, predictions[champion].to_numpy(dtype=float))
    pred_scales = negbin_scale(predictions["predicted_k"], alpha_hat)
    predictions["lower_k"], predictions["upper_k"] = adaptive_count_bounds(
        predictions["predicted_k"], pred_scales, champion_q_scaled
    )
    predictions.attrs["negbin_alpha"] = alpha_hat
    return manifest, predictions


UPCOMING_SLOT_COLUMNS = [
    "game_pk",
    "pitcher_team",
    "probable_status",
    "pitcher_id",
    "game_datetime_utc",
    "game_date",
]


def _read_upcoming_slots(path: Path) -> pd.DataFrame:
    if path.exists() and path.stat().st_size == 0:
        return pd.DataFrame(columns=UPCOMING_SLOT_COLUMNS)
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=UPCOMING_SLOT_COLUMNS)


def upcoming_predictions(slots: pd.DataFrame, history: PregameHistory, model: dict, now: datetime) -> pd.DataFrame:
    columns = [
        "game_pk", "pitcher_id", "pitcher_name", "pitcher_team", "opponent_team", "game_date",
        "game_datetime_utc", "generated_at_utc", "model", "predicted_k", "lower_k", "upper_k", "prior_starts",
        "last_start_date", "expected_batters_faced", "pitcher_k_rate", "opponent_k_rate", "feature_data_through", "sample_status",
    ]
    if slots.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    slots = slots.drop_duplicates(["game_pk", "pitcher_team"])
    for slot in slots.to_dict("records"):
        if slot.get("probable_status") != "Confirmed probable" or pd.isna(slot.get("pitcher_id")):
            continue
        start = pd.Timestamp(slot["game_datetime_utc"])
        date = str(slot["game_date"])[:10]
        if start <= pd.Timestamp(now) or pd.Timestamp(date) <= history.data_through:
            continue
        throws = slot.get("pitcher_throws")
        if pd.isna(throws):
            throws = None
        venue = slot.get("venue_id")
        if pd.isna(venue):
            venue = None
        features = history.features(
            int(slot["pitcher_id"]),
            slot["opponent_team"],
            date,
            pitcher_throws=throws,
            venue_id=venue,
        )
        mean = max(0.0, float(features[model["champion"]]))
        if "q_scaled" in model:
            alpha_hat = max(0.0, float(model.get("negbin_alpha", history.negbin_alpha)))
            scale = negbin_scale(mean, alpha_hat)
            lower, upper = adaptive_count_bounds(mean, scale, float(model["q_scaled"]))
        else:
            radius = model["interval_radius"]
            lower, upper = count_bounds(mean, radius)
        rows.append({
            "game_pk": int(slot["game_pk"]),
            "pitcher_id": int(slot["pitcher_id"]),
            "pitcher_name": slot["pitcher_name"],
            "pitcher_team": slot["pitcher_team"],
            "opponent_team": slot["opponent_team"],
            "game_date": date,
            "game_datetime_utc": start.isoformat(),
            "generated_at_utc": now.isoformat(),
            "model": model["champion"],
            "predicted_k": mean,
            "lower_k": int(lower),
            "upper_k": int(upper),
            "prior_starts": features["prior_starts"],
            "last_start_date": features["last_start_date"],
            "expected_batters_faced": features["expected_batters_faced"],
            "pitcher_k_rate": features["pitcher_k_rate"],
            "opponent_k_rate": features["opponent_k_rate"],
            "feature_data_through": features["feature_data_through"],
            "sample_status": "Limited starting history" if features["prior_starts"] < 3 else "At least 3 prior starts",
        })
    return pd.DataFrame(rows, columns=columns).sort_values(["game_date", "predicted_k"], ascending=[True, False])


def settle_archives(directory: Path, appearances: pd.DataFrame) -> pd.DataFrame:
    first = {}
    for path in sorted(directory.glob("*.json")):
        artifact = json.loads(path.read_text(encoding="utf-8"))
        for row in artifact["predictions"]:
            key = (row["game_pk"], row["pitcher_id"])
            if key not in first or row["generated_at_utc"] < first[key]["generated_at_utc"]:
                first[key] = {**row, "archive_file": f"outputs/forecast/archive/{path.name}"}
    actual = {(int(row.game_pk),int(row.pitcher_id)): row for row in appearances[appearances.is_starter].itertuples()}
    completed = set(appearances.game_pk)
    results = []
    for key, forecast in first.items():
        row = actual.get(key)
        status = "pending" if key[0] not in completed else "did_not_start"
        observed = None
        if row is not None:
            # Compare to the actual recorded start too, in case start times changed.
            if pd.Timestamp(forecast["generated_at_utc"]) < pd.Timestamp(row.game_datetime_utc):
                status, observed = "observed", int(row.strikeouts)
            else:
                status = "excluded_after_actual_start"
        results.append({**forecast, "outcome_status": status, "actual_k": observed,
                        "absolute_error": abs(observed-forecast["predicted_k"]) if observed is not None else None})
    return pd.DataFrame(results, columns=["game_pk","pitcher_id","pitcher_name","pitcher_team","game_date",
                                        "generated_at_utc","model_version","predicted_k","lower_k","upper_k",
                                        "outcome_status","actual_k","absolute_error","archive_file"])


def build_comparison(radar: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    radar = radar[(radar.window_days == 14) & (radar.profile_key == "roto_balance")].copy()
    nearest = forecasts.sort_values("game_datetime_utc").drop_duplicates("pitcher_id")
    # Upcoming rookies remain selectable even when absent from the qualified radar.
    result = radar.merge(nearest, on="pitcher_id", how="outer", suffixes=("", "_forecast"))
    for field in ("pitcher_name", "pitcher_team"):
        result[field] = result[field].fillna(result[f"{field}_forecast"])
    fields = ["pitcher_id","pitcher_name","pitcher_team","window_start","window_end","pitches","games",
              "avg_velocity","k_minus_bb_rate","expected_whiff_rate","hard_hit_rate_allowed","measured_batted_balls",
              "sample_strength","fantasy_signal","game_date","opponent_team","predicted_k","lower_k","upper_k",
              "prior_starts","expected_batters_faced","feature_data_through","model"]
    return result.reindex(columns=fields).sort_values("fantasy_signal", ascending=False, na_position="last")


def write_csv(frame: pd.DataFrame, path: Path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/pipeline_config.json")
    args = parser.parse_args()
    config = load_config(args.config)
    output = project_path(config["paths"]["outputs_dir"])
    directory = output / "forecast"
    archive = directory / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(project_path(config["paths"]["database"])), read_only=True) as connection:
        appearances = connection.execute(APPEARANCES_SQL).fetchdf()
    if (appearances.strikeouts > appearances.batters_faced).any():
        raise ValueError("Strikeouts exceed completed plate appearances")
    pitch_daily = load_pitch_model_daily_aggregates(output / "predictions")
    backtest, history = chronological_predictions(
        appearances,
        config["model_evaluation"],
        pitch_predictions=pitch_daily,
    )
    model, backtest = evaluate_backtest(
        backtest,
        config["model_evaluation"],
        negbin_alpha=history.negbin_alpha,
    )
    model["pitch_model_features_available"] = bool(not pitch_daily.empty)
    model["priors"] = history.priors
    model["dataset"] = dataset_identity(config)
    model["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    model["model_version"] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:16]
    now = datetime.now(timezone.utc)
    forecasts = upcoming_predictions(_read_upcoming_slots(output / "fantasy" / "matchup_stream_planner.csv"), history, model, now)
    forecasts["model_version"] = model["model_version"]
    predictions = json.loads(forecasts.to_json(orient="records"))
    archive_path = archive / f"{now.strftime('%Y%m%dT%H%M%S%fZ')}-{uuid4().hex[:8]}.json"
    # Exclusive creation; previously emitted predictions are never overwritten.
    with archive_path.open("x", encoding="utf-8") as file:
        json.dump({"generated_at_utc": now.isoformat(), "model": model, "predictions": predictions}, file, indent=2)
    write_csv(backtest, directory / "backtest.csv")
    write_csv(pd.DataFrame(model["test_metrics"]), directory / "evaluation.csv")
    write_csv(forecasts, directory / "upcoming.csv")
    settled = settle_archives(archive, appearances)
    write_csv(settled, directory / "forecast_history.csv")
    from src.forecast_monitor import summarize_live
    write_csv(summarize_live(settled, model["dataset"]["data_through"]), directory / "live_monitor.csv")
    comparison = build_comparison(pd.read_csv(output / "fantasy" / "pitcher_fantasy_radar.csv"), forecasts)
    write_csv(comparison, directory / "comparison.csv")
    (directory / "model_manifest.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    selected = next(row for row in model["test_metrics"] if row["is_selected"])
    print(
        f"Starter forecast: {model['champion']}; fixed-test MAE={selected['mae']:.3f}, "
        f"CRPS={selected['crps']:.3f}, adaptive 80% coverage={selected['interval_coverage']:.1%} "
        f"(width={selected['mean_interval_width']:.2f} vs Bayes={selected['bayes_interval_width_80']:.2f})"
    )
    print(f"Upcoming: {len(forecasts)}; comparison pitchers: {len(comparison)}; archived pregame forecasts: {archive_path.name}")


if __name__ == "__main__":
    from src.artifact_lineage import run_versioned
    run_versioned("build_start_forecast", main)
