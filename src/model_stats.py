from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
)
from sklearn.utils.validation import check_is_fitted


PROB_CLIP_EPS = 1e-6
CALIBRATOR_CANDIDATE_ORDER = ("platt", "beta", "isotonic")


def probability_logit(predicted: pd.Series | np.ndarray) -> np.ndarray:
    """Convert probabilities into clipped log-odds column vectors."""
    clipped = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def beta_calibration_features(predicted: pd.Series | np.ndarray) -> np.ndarray:
    """Build two-feature Beta calibration design matrix [log(p), -log(1 - p)]."""
    clipped = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    return np.column_stack([np.log(clipped), -np.log(1.0 - clipped)])


def binary_log_loss(
    observed: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> float:
    """Binary cross-entropy with [1e-6, 1 - 1e-6] probability clipping."""
    y = np.asarray(observed, dtype=float)
    if len(y) == 0:
        return float(np.nan)
    p = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def expected_calibration_error(
    observed: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
    bins: int = 10,
) -> float:
    """Weighted average absolute gap between observed and predicted rates across uniform bins."""
    y = np.asarray(observed, dtype=float)
    p = np.asarray(predicted, dtype=float)
    total = len(y)
    if total == 0:
        return float(np.nan)
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.clip(np.digitize(p, edges[1:-1], right=True), 0, bins - 1)
    error = 0.0
    for index in range(bins):
        mask = assignments == index
        if mask.any():
            error += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(error)


def _factorize_clusters(cluster_ids: pd.Series | np.ndarray) -> tuple[np.ndarray, int]:
    """Map arbitrary cluster identifiers to contiguous integer codes [0, n_clusters)."""
    codes, uniques = pd.factorize(np.asarray(cluster_ids), sort=False)
    n_clusters = int(len(uniques))
    if np.any(codes < 0):
        codes = codes.copy()
        codes[codes < 0] = n_clusters
        n_clusters += 1
    return codes.astype(np.int64, copy=False), n_clusters


def _fast_sample_losses(
    y: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return per-sample loss arrays for known mean-decomposable metrics, or None."""
    if metric_fn is binary_log_loss:
        pa = np.clip(a, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
        pb = np.clip(b, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
        loss_a = -(y * np.log(pa) + (1.0 - y) * np.log(1.0 - pa))
        loss_b = -(y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))
        return loss_a, loss_b
    if metric_fn is log_loss:
        eps = float(np.finfo(float).eps)
        pa = np.clip(a, eps, 1.0 - eps)
        pb = np.clip(b, eps, 1.0 - eps)
        loss_a = -(y * np.log(pa) + (1.0 - y) * np.log(1.0 - pa))
        loss_b = -(y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))
        return loss_a, loss_b
    if metric_fn is brier_score_loss or metric_fn is mean_squared_error:
        return (y - a) ** 2, (y - b) ** 2
    if metric_fn is mean_absolute_error:
        return np.abs(y - a), np.abs(y - b)
    return None


def _supports_sample_weight(
    metric_fn: Callable[..., float],
    y: np.ndarray,
    a: np.ndarray,
) -> bool:
    """Check whether metric_fn accepts a sample_weight keyword argument."""
    try:
        sig = inspect.signature(metric_fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    has_param = "sample_weight" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if not has_param:
        return False
    try:
        probe = metric_fn(y, a, sample_weight=np.ones(len(y), dtype=float))
        return bool(np.isfinite(float(probe)))
    except Exception:
        return False


def cluster_bootstrap_metric_diff(
    y_true: pd.Series | np.ndarray,
    pred_a: pd.Series | np.ndarray,
    pred_b: pd.Series | np.ndarray,
    cluster_ids: pd.Series | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = binary_log_loss,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int | bool]:
    """Game-clustered paired bootstrap for metric(y_true, pred_a) - metric(y_true, pred_b).

    Draws multinomial cluster multiplicities across unique clusters so within-cluster
    correlation is preserved. Vectorizes per-cluster aggregation for mean-decomposable
    and RMSE metrics so 150k rows / 1,000+ clusters complete well under 1 second.
    """
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")

    y = np.asarray(y_true, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    clusters = np.asarray(cluster_ids)

    if not (len(y) == len(a) == len(b) == len(clusters)):
        raise ValueError("y_true, pred_a, pred_b, and cluster_ids must have equal length")

    if len(y) == 0:
        return {
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "n_clusters": 0,
            "is_significant": False,
        }

    cluster_idx, n_clusters = _factorize_clusters(clusters)

    if n_clusters < 2 or np.allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True):
        return {
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "n_clusters": n_clusters,
            "is_significant": False,
        }

    rng = np.random.default_rng(seed)
    probs = np.full(n_clusters, 1.0 / n_clusters, dtype=float)
    weights = rng.multinomial(n_clusters, probs, size=n_boot).astype(float)
    cluster_counts = np.bincount(cluster_idx, minlength=n_clusters).astype(float)

    fast_losses = _fast_sample_losses(y, a, b, metric_fn)
    if fast_losses is not None:
        loss_a, loss_b = fast_losses
        point_diff = float(np.mean(loss_a - loss_b))
        cluster_diff_sums = np.bincount(
            cluster_idx, weights=loss_a - loss_b, minlength=n_clusters
        )
        boot_counts = weights @ cluster_counts
        boot_diffs = (weights @ cluster_diff_sums) / boot_counts
    elif metric_fn is root_mean_squared_error:
        sq_a = (y - a) ** 2
        sq_b = (y - b) ** 2
        point_diff = float(np.sqrt(np.mean(sq_a)) - np.sqrt(np.mean(sq_b)))
        sse_a = np.bincount(cluster_idx, weights=sq_a, minlength=n_clusters)
        sse_b = np.bincount(cluster_idx, weights=sq_b, minlength=n_clusters)
        boot_counts = weights @ cluster_counts
        boot_diffs = np.sqrt((weights @ sse_a) / boot_counts) - np.sqrt(
            (weights @ sse_b) / boot_counts
        )
    else:
        point_a = float(metric_fn(y, a))
        point_b = float(metric_fn(y, b))
        point_diff = point_a - point_b

        order = np.argsort(cluster_idx, kind="mergesort")
        y_ord = y[order]
        a_ord = a[order]
        b_ord = b[order]
        int_counts = cluster_counts.astype(np.int64)
        ends = np.cumsum(int_counts)
        starts = np.empty(n_clusters, dtype=np.int64)
        starts[0] = 0
        starts[1:] = ends[:-1]

        additive_ok = True
        cluster_a = np.empty(n_clusters, dtype=float)
        cluster_b = np.empty(n_clusters, dtype=float)
        try:
            for g in range(n_clusters):
                s = starts[g]
                e = ends[g]
                cluster_a[g] = float(metric_fn(y_ord[s:e], a_ord[s:e]))
                cluster_b[g] = float(metric_fn(y_ord[s:e], b_ord[s:e]))
            if not (np.all(np.isfinite(cluster_a)) and np.all(np.isfinite(cluster_b))):
                additive_ok = False
            else:
                total_rows = float(cluster_counts.sum())
                weighted_a = float(np.dot(cluster_counts, cluster_a) / total_rows)
                weighted_b = float(np.dot(cluster_counts, cluster_b) / total_rows)
                mid = max(1, n_clusters // 2)
                mid_end = int(ends[mid - 1])
                mid_rows = float(cluster_counts[:mid].sum())
                half_a = float(metric_fn(y_ord[:mid_end], a_ord[:mid_end]))
                half_b = float(metric_fn(y_ord[:mid_end], b_ord[:mid_end]))
                weighted_half_a = float(np.dot(cluster_counts[:mid], cluster_a[:mid]) / mid_rows)
                weighted_half_b = float(np.dot(cluster_counts[:mid], cluster_b[:mid]) / mid_rows)
                additive_ok = bool(
                    np.isclose(weighted_a, point_a, rtol=1e-7, atol=1e-9)
                    and np.isclose(weighted_b, point_b, rtol=1e-7, atol=1e-9)
                    and np.isclose(weighted_half_a, half_a, rtol=1e-7, atol=1e-9)
                    and np.isclose(weighted_half_b, half_b, rtol=1e-7, atol=1e-9)
                )
        except Exception:
            additive_ok = False

        if additive_ok:
            cluster_diff_sums = cluster_counts * (cluster_a - cluster_b)
            boot_counts = weights @ cluster_counts
            boot_diffs = (weights @ cluster_diff_sums) / boot_counts
        elif _supports_sample_weight(metric_fn, y, a):
            boot_diffs = np.empty(n_boot, dtype=float)
            for idx in range(n_boot):
                row_weights = weights[idx, cluster_idx]
                mask = row_weights > 0.0
                try:
                    val_a = float(metric_fn(y[mask], a[mask], sample_weight=row_weights[mask]))
                    val_b = float(metric_fn(y[mask], b[mask], sample_weight=row_weights[mask]))
                    boot_diffs[idx] = val_a - val_b
                except Exception:
                    boot_diffs[idx] = np.nan
        else:
            cluster_slices = [order[starts[g] : ends[g]] for g in range(n_clusters)]
            int_weights = weights.astype(np.int64)
            boot_diffs = np.empty(n_boot, dtype=float)
            for idx in range(n_boot):
                sampled_parts = []
                w_row = int_weights[idx]
                for g in np.flatnonzero(w_row):
                    count = int(w_row[g])
                    sl = cluster_slices[int(g)]
                    sampled_parts.append(sl if count == 1 else np.tile(sl, count))
                sampled_idx = np.concatenate(sampled_parts)
                try:
                    boot_diffs[idx] = float(
                        metric_fn(y[sampled_idx], a[sampled_idx])
                        - metric_fn(y[sampled_idx], b[sampled_idx])
                    )
                except Exception:
                    boot_diffs[idx] = np.nan

    valid_diffs = boot_diffs[np.isfinite(boot_diffs)]
    if len(valid_diffs) == 0 or not np.isfinite(point_diff):
        return {
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "n_clusters": n_clusters,
            "is_significant": False,
        }

    ci_low = float(np.quantile(valid_diffs, alpha / 2.0))
    ci_high = float(np.quantile(valid_diffs, 1.0 - alpha / 2.0))
    p_ge_zero = float(np.mean(valid_diffs >= 0.0))
    p_le_zero = float(np.mean(valid_diffs <= 0.0))
    p_value = float(min(1.0, 2.0 * min(p_ge_zero, p_le_zero)))
    is_significant = bool(ci_high < 0.0 or ci_low > 0.0)

    return {
        "diff": float(point_diff),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "n_clusters": n_clusters,
        "is_significant": is_significant,
    }


def _extract_validation_metric(entry: Any, metric_key: str = "log_loss") -> float:
    """Extract validation scalar metric from nested or flat metrics dictionaries."""
    if isinstance(entry, dict):
        validation_block = entry.get("validation")
        if isinstance(validation_block, dict) and metric_key in validation_block:
            return float(validation_block[metric_key])
        if metric_key in entry:
            return float(entry[metric_key])
    elif isinstance(entry, (int, float, np.floating, np.integer)):
        return float(entry)
    raise KeyError(f"Could not find validation metric '{metric_key}' in entry: {entry!r}")


def select_champion_with_parsimony(
    metrics_by_model: dict[str, Any],
    val_predictions: dict[str, np.ndarray],
    y_val: pd.Series | np.ndarray,
    cluster_ids: pd.Series | np.ndarray,
    complexity_rank: dict[str, int],
    min_improvement: float = 0.0,
    n_boot: int = 1000,
    seed: int = 42,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = binary_log_loss,
    metric_key: str = "log_loss",
) -> tuple[str, dict[str, Any]]:
    """Select validation champion under a game-clustered bootstrap parsimony gate.

    Promotes a higher-complexity candidate over a simpler incumbent ONLY when the
    paired cluster bootstrap 95% CI upper bound on (complex - simple) loss is strictly
    less than ``-min_improvement``.
    """
    if not metrics_by_model:
        raise ValueError("metrics_by_model must not be empty")
    if min_improvement < 0.0:
        raise ValueError("min_improvement must be non-negative")

    missing_preds = sorted(set(metrics_by_model) - set(val_predictions))
    if missing_preds:
        raise KeyError(f"val_predictions missing entries for models: {missing_preds}")

    default_rank = max(complexity_rank.values(), default=0) + 1
    ranks = {name: int(complexity_rank.get(name, default_rank)) for name in metrics_by_model}
    val_metrics = {
        name: _extract_validation_metric(entry, metric_key=metric_key)
        for name, entry in metrics_by_model.items()
    }

    ordered_models = sorted(
        metrics_by_model.keys(),
        key=lambda name: (ranks[name], val_metrics[name], name),
    )
    best_unconstrained = min(
        ordered_models,
        key=lambda name: (val_metrics[name], ranks[name], name),
    )

    incumbent = ordered_models[0]
    comparisons: list[dict[str, Any]] = []
    boot_cache: dict[tuple[str, str], dict[str, float | int | bool]] = {}

    for challenger in ordered_models[1:]:
        incumbent_before = incumbent
        challenger_loss = val_metrics[challenger]
        incumbent_loss = val_metrics[incumbent_before]
        challenger_rank = ranks[challenger]
        incumbent_rank = ranks[incumbent_before]

        if challenger_loss >= incumbent_loss:
            comparisons.append(
                {
                    "challenger": challenger,
                    "incumbent": incumbent_before,
                    "challenger_rank": challenger_rank,
                    "incumbent_rank": incumbent_rank,
                    "challenger_metric": challenger_loss,
                    "incumbent_metric": incumbent_loss,
                    "promoted": False,
                    "reason": "not_better_than_incumbent",
                    "bootstrap": None,
                }
            )
            continue

        boot = cluster_bootstrap_metric_diff(
            y_val,
            val_predictions[challenger],
            val_predictions[incumbent_before],
            cluster_ids,
            metric_fn=metric_fn,
            n_boot=n_boot,
            seed=seed,
        )
        boot_cache[(challenger, incumbent_before)] = boot

        if challenger_rank <= incumbent_rank:
            incumbent = challenger
            promoted = True
            reason = "same_complexity_lower_loss"
        elif float(boot["ci_high"]) < -float(min_improvement):
            incumbent = challenger
            promoted = True
            reason = "significant_improvement"
        else:
            promoted = False
            reason = "within_noise_floor"

        comparisons.append(
            {
                "challenger": challenger,
                "incumbent": incumbent_before,
                "challenger_rank": challenger_rank,
                "incumbent_rank": incumbent_rank,
                "challenger_metric": challenger_loss,
                "incumbent_metric": incumbent_loss,
                "promoted": promoted,
                "reason": reason,
                "bootstrap": boot,
            }
        )

    best_vs_champion = None
    if incumbent != best_unconstrained:
        best_vs_champion = boot_cache.get((best_unconstrained, incumbent))
        if best_vs_champion is None:
            best_vs_champion = cluster_bootstrap_metric_diff(
                y_val,
                val_predictions[best_unconstrained],
                val_predictions[incumbent],
                cluster_ids,
                metric_fn=metric_fn,
                n_boot=n_boot,
                seed=seed,
            )

    report = {
        "champion": incumbent,
        "best_unconstrained_model": best_unconstrained,
        "parsimony_override": bool(incumbent != best_unconstrained),
        "metric": metric_key,
        "min_improvement": float(min_improvement),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "complexity_rank": {name: ranks[name] for name in ordered_models},
        "validation_metrics": {name: val_metrics[name] for name in ordered_models},
        "best_unconstrained_vs_champion": best_vs_champion,
        "comparisons": comparisons,
    }
    return incumbent, report


def fit_platt_calibrator(
    observed: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> LogisticRegression:
    """Fit Platt scaling via 1-feature logistic regression on probability log-odds."""
    calibrator = LogisticRegression(
        solver="lbfgs",
        C=1.0,
        max_iter=250,
        random_state=42,
    )
    calibrator.fit(probability_logit(predicted), np.asarray(observed, dtype=int))
    return calibrator


def apply_platt_calibrator(
    calibrator: LogisticRegression,
    predicted: pd.Series | np.ndarray,
) -> np.ndarray:
    """Apply a fitted Platt calibrator."""
    probs = calibrator.predict_proba(probability_logit(predicted))[:, 1]
    return np.clip(np.asarray(probs, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)


def fit_beta_calibrator(
    observed: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> LogisticRegression:
    """Fit Beta calibration via 2-feature logistic regression on [log(p), -log(1 - p)]."""
    calibrator = LogisticRegression(
        solver="lbfgs",
        C=1.0,
        max_iter=250,
        random_state=42,
    )
    calibrator.fit(beta_calibration_features(predicted), np.asarray(observed, dtype=int))
    return calibrator


def apply_beta_calibrator(
    calibrator: LogisticRegression,
    predicted: pd.Series | np.ndarray,
) -> np.ndarray:
    """Apply a fitted Beta calibrator."""
    probs = calibrator.predict_proba(beta_calibration_features(predicted))[:, 1]
    return np.clip(np.asarray(probs, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)


def fit_isotonic_calibrator(
    observed: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> IsotonicRegression:
    """Fit clipped isotonic regression calibrator."""
    calibrator = IsotonicRegression(
        y_min=PROB_CLIP_EPS,
        y_max=1.0 - PROB_CLIP_EPS,
        out_of_bounds="clip",
    )
    clipped = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    calibrator.fit(clipped, np.asarray(observed, dtype=float))
    return calibrator


def apply_isotonic_calibrator(
    calibrator: IsotonicRegression,
    predicted: pd.Series | np.ndarray,
) -> np.ndarray:
    """Apply a fitted isotonic regression calibrator."""
    clipped = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    probs = np.asarray(calibrator.predict(clipped), dtype=float)
    return np.clip(probs, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)


def apply_calibrator(
    method: str | None,
    calibrator: Any,
    predicted: pd.Series | np.ndarray,
) -> np.ndarray:
    """Dispatch calibration prediction by method name (including legacy aliases)."""
    raw = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    if calibrator is None or method is None:
        return raw
    normalized = str(method).strip().lower()
    if normalized in {"", "none", "identity", "raw"}:
        return raw
    if normalized == "platt" or normalized.startswith("platt"):
        return apply_platt_calibrator(calibrator, raw)
    if normalized == "beta" or normalized.startswith("beta"):
        return apply_beta_calibrator(calibrator, raw)
    if normalized == "isotonic" or normalized.startswith("isotonic"):
        return apply_isotonic_calibrator(calibrator, raw)
    raise ValueError(f"Unsupported calibration method: {method}")


def _fit_named_calibrator(
    method: str,
    observed: np.ndarray,
    predicted: np.ndarray,
) -> Any:
    if method == "platt":
        return fit_platt_calibrator(observed, predicted)
    if method == "beta":
        return fit_beta_calibrator(observed, predicted)
    if method == "isotonic":
        return fit_isotonic_calibrator(observed, predicted)
    raise ValueError(f"Unsupported calibration method: {method}")


def _calibration_check_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(observed, dtype=float)
    p = np.clip(np.asarray(predicted, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    return {
        "rows": int(len(y)),
        "log_loss": binary_log_loss(y, p),
        "brier_score": float(np.mean((y - p) ** 2)),
        "expected_calibration_error": expected_calibration_error(y, p),
    }


def select_validation_calibrator(
    y_val: pd.Series | np.ndarray,
    raw_val_pred: pd.Series | np.ndarray,
    game_dates: pd.Series | np.ndarray,
    cluster_ids: pd.Series | np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], object | None]:
    """Compare Platt, Beta, and Isotonic calibrators on the chronological 70/30 validation tail.

    Refits the winning calibrator on the full validation split only when both log-loss
    and expected calibration error (ECE) strictly improve on the chronological tail.
    """
    y = np.asarray(y_val, dtype=int)
    raw = np.clip(np.asarray(raw_val_pred, dtype=float), PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
    dates = pd.to_datetime(pd.Series(game_dates)).reset_index(drop=True)
    clusters = np.asarray(cluster_ids)

    n = len(y)
    if not (n == len(raw) == len(dates) == len(clusters)):
        raise ValueError("y_val, raw_val_pred, game_dates, and cluster_ids must have equal length")

    selection_rule = (
        "compare platt, beta, isotonic on chronological 70/30 validation tail; "
        "refit lowest tail log-loss winner on full validation only if both log loss and ECE improve"
    )
    if n < 4 or len(np.unique(y)) < 2:
        raw_metrics = _calibration_check_metrics(y, raw)
        manifest = {
            "method": "none",
            "selected_method": None,
            "accepted": False,
            "selection_rule": selection_rule,
            "fit_rows": 0,
            "check_rows": int(n),
            "check_start": dates.min().date().isoformat() if n > 0 else None,
            "check_end": dates.max().date().isoformat() if n > 0 else None,
            "raw_check_metrics": raw_metrics,
            "calibrated_check_metrics": raw_metrics,
            "bootstrap_vs_raw": None,
            "candidates": {},
        }
        return manifest, None

    order = np.argsort(dates.to_numpy(dtype="datetime64[ns]"), kind="mergesort")
    y_sorted = y[order]
    raw_sorted = raw[order]
    dates_sorted = dates.iloc[order].reset_index(drop=True)
    clusters_sorted = clusters[order]

    cut = max(1, min(n - 1, int(n * 0.70)))
    y_fit, y_check = y_sorted[:cut], y_sorted[cut:]
    raw_fit, raw_check = raw_sorted[:cut], raw_sorted[cut:]
    clusters_check = clusters_sorted[cut:]
    dates_check = dates_sorted.iloc[cut:]

    raw_check_metrics = _calibration_check_metrics(y_check, raw_check)
    candidates: dict[str, dict[str, Any]] = {}
    eligible: list[tuple[float, float, int, str]] = []

    can_fit_binary = len(np.unique(y_fit)) >= 2
    for rank_idx, method in enumerate(CALIBRATOR_CANDIDATE_ORDER):
        if not can_fit_binary and method in {"platt", "beta"}:
            candidates[method] = {
                "accepted_candidate": False,
                "reason": "single_class_fit_slice",
                "check_metrics": None,
                "bootstrap_vs_raw": None,
            }
            continue
        fitted = _fit_named_calibrator(method, y_fit, raw_fit)
        cal_check = apply_calibrator(method, fitted, raw_check)
        check_metrics = _calibration_check_metrics(y_check, cal_check)
        boot = cluster_bootstrap_metric_diff(
            y_check,
            cal_check,
            raw_check,
            clusters_check,
            metric_fn=binary_log_loss,
            n_boot=n_boot,
            seed=seed,
        )
        improves_both = bool(
            check_metrics["log_loss"] < raw_check_metrics["log_loss"]
            and check_metrics["expected_calibration_error"]
            < raw_check_metrics["expected_calibration_error"]
        )
        candidates[method] = {
            "accepted_candidate": improves_both,
            "check_metrics": check_metrics,
            "log_loss_delta": float(check_metrics["log_loss"] - raw_check_metrics["log_loss"]),
            "ece_delta": float(
                check_metrics["expected_calibration_error"]
                - raw_check_metrics["expected_calibration_error"]
            ),
            "bootstrap_vs_raw": boot,
        }
        if improves_both:
            eligible.append(
                (
                    float(check_metrics["log_loss"]),
                    float(check_metrics["expected_calibration_error"]),
                    rank_idx,
                    method,
                )
            )

    if eligible:
        eligible.sort()
        winner_method = eligible[0][3]
        refit_calibrator = _fit_named_calibrator(winner_method, y_sorted, raw_sorted)
        manifest = {
            "method": winner_method,
            "selected_method": winner_method,
            "accepted": True,
            "selection_rule": selection_rule,
            "fit_rows": int(len(y_fit)),
            "check_rows": int(len(y_check)),
            "check_start": dates_check.min().date().isoformat(),
            "check_end": dates_check.max().date().isoformat(),
            "raw_check_metrics": raw_check_metrics,
            "calibrated_check_metrics": candidates[winner_method]["check_metrics"],
            "bootstrap_vs_raw": candidates[winner_method]["bootstrap_vs_raw"],
            "candidates": candidates,
        }
        return manifest, refit_calibrator

    manifest = {
        "method": "none",
        "selected_method": None,
        "accepted": False,
        "selection_rule": selection_rule,
        "fit_rows": int(len(y_fit)),
        "check_rows": int(len(y_check)),
        "check_start": dates_check.min().date().isoformat(),
        "check_end": dates_check.max().date().isoformat(),
        "raw_check_metrics": raw_check_metrics,
        "calibrated_check_metrics": raw_check_metrics,
        "bootstrap_vs_raw": None,
        "candidates": candidates,
    }
    return manifest, None


class Float64NumericTransformer(BaseEstimator, TransformerMixin):
    """Coerce numeric DataFrame or array inputs to float64 while preserving missing values as np.nan.

    Performs zero imputation. Converts pandas nullable dtypes (e.g., ``Int32``, ``Int64``,
    ``Float64`` with ``pd.NA``) into dense ``np.float64`` arrays with ``np.nan`` so
    ``ColumnTransformer`` and downstream ``HistGradientBoosting*`` estimators handle
    missing values natively without ``ValueError`` from sklearn output validation.
    """

    def fit(
        self,
        X: pd.DataFrame | pd.Series | np.ndarray,
        y: pd.Series | np.ndarray | None = None,
    ) -> Float64NumericTransformer:
        if isinstance(X, pd.DataFrame):
            self.n_features_in_ = int(X.shape[1])
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif isinstance(X, pd.Series):
            self.n_features_in_ = 1
            if X.name is not None:
                self.feature_names_in_ = np.asarray([X.name], dtype=object)
            elif hasattr(self, "feature_names_in_"):
                delattr(self, "feature_names_in_")
        else:
            arr = np.asarray(X)
            if arr.ndim == 1:
                self.n_features_in_ = 1
            elif arr.ndim == 2:
                self.n_features_in_ = int(arr.shape[1])
            else:
                raise ValueError(f"Expected 1D or 2D input, got shape {arr.shape}")
            if hasattr(self, "feature_names_in_"):
                delattr(self, "feature_names_in_")
        return self

    def transform(self, X: pd.DataFrame | pd.Series | np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["n_features_in_"])
        if isinstance(X, pd.DataFrame):
            n_rows, n_cols = X.shape
            if n_cols == 0:
                return np.empty((n_rows, 0), dtype=np.float64)
            out = np.empty((n_rows, n_cols), dtype=np.float64)
            for idx in range(n_cols):
                out[:, idx] = pd.to_numeric(X.iloc[:, idx], errors="coerce").to_numpy(
                    dtype=np.float64,
                    na_value=np.nan,
                )
            return out
        if isinstance(X, pd.Series):
            return (
                pd.to_numeric(X, errors="coerce")
                .to_numpy(dtype=np.float64, na_value=np.nan)
                .reshape(-1, 1)
            )
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D input, got shape {arr.shape}")
        n_rows, n_cols = arr.shape
        if n_cols == 0:
            return np.empty((n_rows, 0), dtype=np.float64)
        if np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.bool_):
            return arr.astype(np.float64, copy=False)
        out = np.empty((n_rows, n_cols), dtype=np.float64)
        for idx in range(n_cols):
            out[:, idx] = pd.to_numeric(pd.Series(arr[:, idx]), errors="coerce").to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, ["n_features_in_"])
        feature_names_in = getattr(self, "feature_names_in_", None)
        if input_features is not None:
            names = np.asarray(input_features, dtype=object)
            if feature_names_in is not None and not np.array_equal(feature_names_in, names):
                raise ValueError("input_features is not equal to feature_names_in_")
            if len(names) != self.n_features_in_:
                raise ValueError(
                    f"input_features should have length {self.n_features_in_}, got {len(names)}"
                )
            return names.copy()
        if feature_names_in is not None:
            return feature_names_in.copy()
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class EmpiricalBayesRollingTransformer(BaseEstimator, TransformerMixin):
    """Leakage-free Empirical Bayes shrinkage for rolling (rate, count) feature pairs.

    Fits training-only global priors for each ``(rate_col, count_col, prior_weight)`` tuple
    and transforms raw rates + exposure counts into shrunk ``{rate_col}_eb`` rates:

        shrunk_rate = (count * rate + prior_weight * prior) / (count + prior_weight)

    Rows with zero/missing count or missing rate shrink cleanly to the training prior.
    Validation and test labels are never read during ``transform``.
    """

    def __init__(
        self,
        pair_specs: list[tuple[str, str, float]],
        passthrough: bool = False,
        use_target_prior: bool | str = "auto",
    ) -> None:
        self.pair_specs = pair_specs
        self.passthrough = passthrough
        self.use_target_prior = use_target_prior

    def _validate_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "EmpiricalBayesRollingTransformer expects a pandas DataFrame input"
            )
        required = {
            col
            for rate_col, count_col, _ in self.pair_specs
            for col in (rate_col, count_col)
        }
        missing = sorted(required - set(X.columns))
        if missing:
            raise KeyError(
                f"EmpiricalBayesRollingTransformer missing required columns: {missing}"
            )
        return X

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> EmpiricalBayesRollingTransformer:
        frame = self._validate_frame(X)

        target_prior: float | None = None
        if y is not None and self.use_target_prior is not False:
            if isinstance(y, pd.Series):
                y_arr = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            else:
                y_arr = np.asarray(y, dtype=float)
            finite_y = y_arr[np.isfinite(y_arr)]
            if len(finite_y) > 0:
                if self.use_target_prior is True or (
                    float(finite_y.min()) >= 0.0 and float(finite_y.max()) <= 1.0
                ):
                    target_prior = float(finite_y.mean())

        priors: dict[str, float] = {}
        weights: dict[str, float] = {}
        output_names: list[str] = []

        for rate_col, count_col, prior_weight in self.pair_specs:
            weight_val = float(prior_weight)
            if weight_val < 0.0 or not np.isfinite(weight_val):
                raise ValueError(
                    f"prior_weight for '{rate_col}' must be a finite non-negative float, got {prior_weight}"
                )
            weights[rate_col] = weight_val
            output_names.append(f"{rate_col}_eb")

            if target_prior is not None:
                priors[rate_col] = target_prior
                continue

            rates = pd.to_numeric(frame[rate_col], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
            counts = pd.to_numeric(frame[count_col], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
            valid = np.isfinite(rates) & np.isfinite(counts) & (counts > 0.0)
            if np.any(valid):
                priors[rate_col] = float(
                    np.sum(rates[valid] * counts[valid]) / np.sum(counts[valid])
                )
            else:
                finite_rates = rates[np.isfinite(rates)]
                priors[rate_col] = float(finite_rates.mean()) if len(finite_rates) > 0 else 0.0

        self.priors_ = priors
        self.prior_weights_ = weights
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.eb_feature_names_ = output_names
        if self.passthrough:
            self.feature_names_out_ = np.asarray(
                list(frame.columns) + output_names, dtype=object
            )
        else:
            self.feature_names_out_ = np.asarray(output_names, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["priors_", "prior_weights_", "eb_feature_names_"])
        frame = self._validate_frame(X)

        eb_columns: dict[str, np.ndarray] = {}
        for rate_col, count_col, _ in self.pair_specs:
            prior = self.priors_[rate_col]
            prior_weight = self.prior_weights_[rate_col]

            raw_rate = pd.to_numeric(frame[rate_col], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
            raw_count = pd.to_numeric(frame[count_col], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )

            valid = np.isfinite(raw_rate) & np.isfinite(raw_count) & (raw_count > 0.0)
            eff_count = np.where(valid, raw_count, 0.0)
            eff_rate = np.where(valid, raw_rate, 0.0)

            denom = eff_count + prior_weight
            shrunk = np.where(
                denom > 0.0,
                (eff_count * eff_rate + prior_weight * prior) / np.where(denom > 0.0, denom, 1.0),
                prior,
            )
            eb_columns[f"{rate_col}_eb"] = shrunk.astype(float, copy=False)

        eb_df = pd.DataFrame(eb_columns, index=frame.index)
        if self.passthrough:
            return pd.concat([frame, eb_df], axis=1)
        return eb_df

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, ["feature_names_out_"])
        return self.feature_names_out_.copy()


BASELINE_GROUP_COLUMNS = ["pitch_type", "balls", "strikes", "batter_stand"]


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
            prepared[column] = (
                prepared[column]
                .astype("object")
                .where(prepared[column].notna(), "__MISSING__")
                .astype(str)
            )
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
        prepared = X[BASELINE_GROUP_COLUMNS].copy()
        for column in BASELINE_GROUP_COLUMNS:
            prepared[column] = (
                prepared[column]
                .astype("object")
                .where(prepared[column].notna(), "__MISSING__")
                .astype(str)
            )
        merged = prepared.merge(self._model["groups"], on=BASELINE_GROUP_COLUMNS, how="left")
        raw_pred = merged["prediction"].fillna(self._model["global_rate"]).to_numpy(dtype=float)
        p1 = np.clip(raw_pred, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS)
        return np.column_stack([1.0 - p1, p1])

