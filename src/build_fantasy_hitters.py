"""Official 5x5 totals, tracked-contact evidence and daily hitter planning baselines.

No player-name parsing, inferred RBI/SB, fabricated lineup, or BvP multiplier.
Source windows stop at the committed Statcast cutoff. Roster/schedule freshness
is recorded separately; estimates are planning paces, not calibrated forecasts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from src.common import load_config, project_path
from src.extract_game_context import API_ROOT, fetch_json
from src.build_matchup_stream_planner import normalize_team, schedule_url

COUNTS = {'pa': 'plateAppearances', 'ab': 'atBats', 'h': 'hits', 'r': 'runs',
          'hr': 'homeRuns', 'rbi': 'rbi', 'sb': 'stolenBases', 'cs': 'caughtStealing',
          'bb': 'baseOnBalls', 'k': 'strikeOuts', 'games': 'gamesPlayed'}
PACE_CATEGORIES = ('r', 'hr', 'rbi', 'sb', 'h', 'ab')
BINOMIAL_CATEGORIES = frozenset({'h', 'ab'})
EB_CANDIDATE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
EB_MIN_EXPOSURE = 20
MIN_PRIOR_N = 10.0
MAX_PRIOR_N = 1500.0
CONDITIONAL_RIDGE_ALPHAS = (1.0, 10.0, 50.0)
CONDITIONAL_FEATURE_COLUMNS = (
    'process_plus',
    'decision_plus',
    'contact_plus',
    'power_plus',
    'avg_bat_speed',
    'avg_swing_length',
    'avg_attack_angle',
    'pull_air_rate',
    'squared_up_rate',
    'chase_rate',
    'whiff_rate',
)
SWINGS = {'swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip',
          'hit_into_play', 'hit_into_play_no_out', 'hit_into_play_score',
          'foul_bunt', 'missed_bunt', 'bunt_foul_tip'}
WHIFFS = {'swinging_strike', 'swinging_strike_blocked', 'missed_bunt'}
HITS = {'single', 'double', 'triple', 'home_run'}
NO_AB = {'walk', 'intent_walk', 'hit_by_pitch', 'sac_bunt', 'sac_fly',
         'sac_fly_double_play', 'catcher_interf', 'sac_bunt_double_play'}


def ratio(n, d):
    return float(n) / float(d) if d and pd.notna(d) and pd.notna(n) else None


class SourceCache:
    def __init__(self, path: Path, offline=False):
        self.path, self.offline, self.sources = path, offline, []
        path.mkdir(parents=True, exist_ok=True)

    def get(self, url):
        file = self.path / (hashlib.sha256(url.encode()).hexdigest() + '.json')
        if self.offline:
            saved = json.loads(file.read_text(encoding='utf-8'))
        else:
            saved = {'url': url, 'fetched_at_utc': datetime.now(timezone.utc).isoformat(),
                     'payload': fetch_json(url)}
            tmp = file.with_suffix('.tmp')
            tmp.write_text(json.dumps(saved), encoding='utf-8')
            tmp.replace(file)
        self.sources.append({'url': url, 'fetched_at_utc': saved['fetched_at_utc'],
                             'sha256': hashlib.sha256(file.read_bytes()).hexdigest()})
        return saved['payload']


def official_stats(payload):
    """All-player byDateRange includes an aggregate row for traded players.

    Refuse ambiguous duplicates instead of silently double-counting a split.
    """
    blocks = payload.get('stats', [])
    if not blocks:
        raise ValueError('Official hitting statistics are missing')
    block = blocks[0]
    splits = block.get('splits', [])
    if int(block.get('totalSplits', len(splits))) != len(splits):
        raise ValueError('Official hitting response is paginated/incomplete')
    grouped = {}
    for split in splits:
        grouped.setdefault(int(split['player']['id']), []).append(split)
    result = {}
    for player_id, options in grouped.items():
        if len(options) > 1:
            total = [s for s in options if not s.get('team')]
            if len(total) != 1:
                raise ValueError(f'Ambiguous official player split: {player_id}')
            options = total
        s = options[0]
        row = {key: int(s['stat'][value]) for key, value in COUNTS.items()}
        if any(value < 0 for value in row.values()) or row['h'] > row['ab'] or row['ab'] > row['pa']:
            raise ValueError(f'Invalid official hitting counts: {player_id}')
        result[player_id] = {**row, 'batter_id': player_id, 'batter_name': s['player']['fullName'],
                             'position': s.get('position', {}).get('abbreviation', 'Unknown')}
    return result


def stats_url(start, end):
    return f'{API_ROOT}/v1/stats?' + urlencode(dict(stats='byDateRange', group='hitting',
        startDate=str(start), endDate=str(end), season=end.year, sportIds=1, gameType='R',
        playerPool='ALL', limit=20000))


def load_raw(connection, start, end):
    # Include untracked/automatic terminal events omitted by pitch_type filters.
    frame = connection.execute('''
      SELECT game_pk, CAST(game_date AS DATE) game_date, at_bat_number, pitch_number,
        batter batter_id, pitcher pitcher_id, p_throws, stand, events, description,
        CASE WHEN inning_topbot='Top' THEN away_team ELSE home_team END batter_team,
        home_team, away_team, zone, launch_speed, launch_speed_angle,
        estimated_ba_using_speedangle xba, estimated_woba_using_speedangle xwoba
      FROM bronze.raw_statcast
      WHERE game_type='R' AND CAST(game_date AS DATE) BETWEEN ? AND ?
        AND game_pk IS NOT NULL AND batter IS NOT NULL AND at_bat_number IS NOT NULL
      QUALIFY ROW_NUMBER() OVER (PARTITION BY game_pk,at_bat_number,pitch_number
                                ORDER BY loaded_at_utc DESC)=1
    ''', [start, end]).fetchdf()
    frame['game_date'] = pd.to_datetime(frame.game_date)
    frame['batter_team'] = frame.batter_team.map(normalize_team)
    return frame


def terminal_rows(raw):
    return (raw[raw.events.notna() & (raw.events != 'truncated_pa')]
            .sort_values(['game_pk', 'at_bat_number', 'pitch_number'])
            .drop_duplicates(['game_pk', 'at_bat_number'], keep='last').copy())


def contact_metrics(raw):
    pa = terminal_rows(raw)
    result = {}
    for pid, pitches in raw.groupby('batter_id'):
        end = pa[pa.batter_id == pid]
        bbe = end[end.description.isin({'hit_into_play', 'hit_into_play_no_out', 'hit_into_play_score'})]
        measured = bbe[bbe.launch_speed.notna()]
        classified = bbe[bbe.launch_speed_angle.notna()]
        ab = end[~end.events.isin(NO_AB)]
        # Only compare actual and expected hits on the SAME covered ABs.
        covered = ab[ab.xba.notna() | ab.events.isin({'strikeout', 'strikeout_double_play'})]
        expected_hits = covered.xba.fillna(0).sum()
        covered_hits = covered.events.isin(HITS).sum()
        swings = pitches.description.isin(SWINGS)
        out_zone = pitches.zone.notna() & ~pitches.zone.between(1, 9)
        d = dict(statcast_pa=len(end), bbe=len(bbe), measured_bbe=len(measured),
                 classified_bbe=len(classified), covered_ab=len(covered), statcast_ab=len(ab),
                 coverage=ratio(len(covered), len(ab)),
                 hard_hit=ratio((measured.launch_speed >= 95).sum(), len(measured)),
                 barrel=ratio((classified.launch_speed_angle == 6).sum(), len(classified)),
                 ev=ratio(measured.launch_speed.sum(), len(measured)),
                 whiff=ratio(pitches.description.isin(WHIFFS).sum(), swings.sum()),
                 chase=ratio((swings & out_zone).sum(), out_zone.sum()),
                 covered_avg=ratio(covered_hits, len(covered)),
                 covered_xba=ratio(expected_hits, len(covered)))
        for hand in ('L', 'R'):
            split = bbe[(bbe.p_throws == hand) & bbe.xwoba.notna()]
            d[f'con_{hand}_n'] = len(split)
            d[f'con_{hand}_xwoba'] = ratio(split.xwoba.sum(), len(split))
        result[int(pid)] = d
    return result


def league_rates(stats):
    totals = {key: sum(row[key] for row in stats.values()) for key in COUNTS}
    return {key: ratio(totals[key], totals['ab' if key == 'h' else 'pa']) or 0
            for key in PACE_CATEGORIES}


def fit_empirical_bayes_priors(season_stats: dict, recent_stats: dict, league: dict) -> dict[str, dict]:
    """Fit per-category Method-of-Moments Empirical Bayes shrinkage priors.

    Uses Beta-Binomial MoM for bounded proportions (``h`` over ``ab``, ``ab``
    over ``pa``) and Gamma-Poisson MoM for rate counts (``r``, ``hr``, ``rbi``,
    ``sb`` over ``pa``). Underdispersion (observed weighted variance <= expected
    sampling variance) and degenerate/zero-exposure cohorts are safely clamped
    to finite bounds ``[MIN_PRIOR_N, MAX_PRIOR_N]``.
    """
    priors: dict[str, dict] = {}
    recent_players = len(recent_stats) if recent_stats else 0
    for key in PACE_CATEGORIES:
        denom = 'ab' if key == 'h' else 'pa'
        model_family = 'beta_binomial' if key in BINOMIAL_CATEGORIES else 'gamma_poisson'
        positive = [
            (float(row.get(key) or 0), float(row.get(denom) or 0))
            for row in season_stats.values()
            if (row.get(denom) or 0) > 0
        ]
        qualified = [(y, n) for y, n in positive if n >= EB_MIN_EXPOSURE]
        sample = qualified if len(qualified) >= 2 else positive
        m = len(sample)
        if m < 2:
            mean_rate = float(league.get(key, 0.0) or 0.0)
            priors[key] = {
                'prior_n': float(MAX_PRIOR_N),
                'recent_weight': 0.0,
                'adopted_eb': True,
                'between_player_var': 0.0,
                'observed_var': 0.0,
                'sampling_var': 0.0,
                'mean_rate': mean_rate,
                'model_family': model_family,
                'sample_players': int(m),
                'recent_players': int(recent_players),
            }
            continue

        total_n = sum(n for _, n in sample)
        total_y = sum(y for y, _ in sample)
        mu = total_y / total_n
        weights = [n / total_n for _, n in sample]
        sum_w2 = sum(w * w for w in weights)
        obs_s2 = sum(w * ((y / n) - mu) ** 2 for (y, n), w in zip(sample, weights))
        inv_n_factor = (m - 1.0) / total_n
        weight_factor = 1.0 - sum_w2

        if model_family == 'beta_binomial':
            expected_sampling = mu * (1.0 - mu) * inv_n_factor
            denom_factor = weight_factor - inv_n_factor
            degenerate = mu <= 0.0 or mu >= 1.0 or denom_factor <= 0.0
        else:
            expected_sampling = mu * inv_n_factor
            denom_factor = weight_factor
            degenerate = mu <= 0.0 or denom_factor <= 0.0

        if degenerate:
            tau2 = 0.0
            prior_n = MAX_PRIOR_N
        else:
            raw_tau2 = (obs_s2 - expected_sampling) / denom_factor
            if not math.isfinite(raw_tau2) or raw_tau2 <= 0.0:
                tau2 = 0.0
                prior_n = MAX_PRIOR_N
            else:
                tau2 = raw_tau2
                raw_prior_n = (
                    (mu * (1.0 - mu)) / tau2 - 1.0
                    if model_family == 'beta_binomial'
                    else mu / tau2
                )
                if not math.isfinite(raw_prior_n):
                    prior_n = MAX_PRIOR_N
                else:
                    prior_n = min(MAX_PRIOR_N, max(MIN_PRIOR_N, raw_prior_n))

        observed_var = obs_s2 / weight_factor if weight_factor > 0.0 else 0.0
        sampling_var = expected_sampling / weight_factor if weight_factor > 0.0 else 0.0
        priors[key] = {
            'prior_n': float(prior_n),
            'recent_weight': 0.0,
            'adopted_eb': True,
            'between_player_var': float(tau2),
            'observed_var': float(observed_var),
            'sampling_var': float(sampling_var),
            'mean_rate': float(mu),
            'model_family': model_family,
            'sample_players': int(m),
            'recent_players': int(recent_players),
        }
    return priors


def _load_optional_hitter_process_artifacts(outputs_dir: Path) -> dict | None:
    """Load the 3 hitter Process+ .joblib bundles when all exist; return None otherwise."""
    from src.train_hitter_process_model import load_hitter_process_artifacts

    base = Path(outputs_dir)
    for candidate in (base / 'models', base):
        artifacts = load_hitter_process_artifacts(candidate)
        if artifacts is not None:
            return artifacts
    return None


def _query_hitter_process_features_as_of(
    con,
    cutoff_date,
    artifacts: dict | None = None,
    *,
    season: int | None = None,
) -> pd.DataFrame | None:
    """Safely query strictly point-in-time (game_date <= cutoff_date) hitter process features."""
    if con is None:
        return None
    from src.train_hitter_process_model import compute_hitter_process_features_as_of

    try:
        df = compute_hitter_process_features_as_of(
            con,
            cutoff_date,
            artifacts=artifacts,
            season=season,
        )
    except Exception:
        return None
    if df is None or df.empty:
        return None
    return df


def _standardize_matrix(
    x_train: np.ndarray,
    x_apply: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Median-impute and z-score columns strictly from x_train statistics."""
    medians = np.nanmedian(x_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    train_imp = np.where(np.isfinite(x_train), x_train, medians)
    means = np.mean(train_imp, axis=0)
    stds = np.std(train_imp, axis=0, ddof=0)
    safe_stds = np.where(stds > 1e-12, stds, 1.0)
    train_scaled = (train_imp - means) / safe_stds
    if x_apply is None:
        return train_scaled, None
    apply_imp = np.where(np.isfinite(x_apply), x_apply, medians)
    apply_scaled = (apply_imp - means) / safe_stds
    return train_scaled, apply_scaled


def fit_conditional_eb_priors(
    season_stats: dict,
    recent_stats: dict,
    league: dict,
    hitter_features: pd.DataFrame | None,
) -> dict[str, dict]:
    """Fit OOPSY-style exposure-weighted Ridge conditional EB priors strictly on pre-origin batters.

    Selects ``alpha`` from ``CONDITIONAL_RIDGE_ALPHAS = (1.0, 10.0, 50.0)`` via
    exposure-weighted inner K-fold CV on the pre-origin qualified cohort, clamps
    predicted player-specific priors ``mu_hat`` to the ``[5th, 95th]`` empirical
    percentile of pre-origin qualified rates, and estimates residual between-player
    variance via Method-of-Moments subtraction of expected sampling variance with
    ``prior_n`` clamped to ``[MIN_PRIOR_N, MAX_PRIOR_N]``.
    """
    recent_players = len(recent_stats) if recent_stats else 0

    feat_indexed: pd.DataFrame | None = None
    candidate_cols: list[str] = []
    if (
        hitter_features is not None
        and isinstance(hitter_features, pd.DataFrame)
        and not hitter_features.empty
        and 'batter_id' in hitter_features.columns
    ):
        work = hitter_features.dropna(subset=['batter_id']).copy()
        work['batter_id'] = pd.to_numeric(work['batter_id'], errors='coerce')
        work = work.dropna(subset=['batter_id']).copy()
        if not work.empty:
            work['batter_id'] = work['batter_id'].astype(int)
            work = work.drop_duplicates(subset=['batter_id'], keep='last').set_index('batter_id')
            candidate_cols = [c for c in CONDITIONAL_FEATURE_COLUMNS if c in work.columns]
            if candidate_cols:
                feat_indexed = work[candidate_cols].apply(pd.to_numeric, errors='coerce')

    priors: dict[str, dict] = {}
    for key in PACE_CATEGORIES:
        denom = 'ab' if key == 'h' else 'pa'
        model_family = 'beta_binomial' if key in BINOMIAL_CATEGORIES else 'gamma_poisson'
        mean_rate_default = float(league.get(key, 0.0) or 0.0)

        positive = [
            (int(pid), float(row.get(key) or 0.0), float(row.get(denom) or 0.0))
            for pid, row in season_stats.items()
            if (row.get(denom) or 0) > 0
        ]
        qualified = [(pid, y, n) for pid, y, n in positive if n >= EB_MIN_EXPOSURE]
        cohort = qualified if len(qualified) >= 2 else positive

        def _unavailable(sample_n: int = 0) -> dict:
            return {
                'player_priors': {},
                'prior_n': float(MAX_PRIOR_N),
                'alpha': None,
                'between_player_var': 0.0,
                'observed_var': 0.0,
                'sampling_var': 0.0,
                'mean_rate': mean_rate_default,
                'model_family': model_family,
                'feature_columns': [],
                'conditional_available': False,
                'sample_players': int(sample_n),
                'recent_players': int(recent_players),
            }

        if feat_indexed is None or len(cohort) < 2:
            priors[key] = _unavailable(len(cohort))
            continue

        matched = sorted(
            [(pid, y, n) for pid, y, n in cohort if pid in feat_indexed.index],
            key=lambda item: item[0],
        )
        m = len(matched)
        if m < 2:
            priors[key] = _unavailable(m)
            continue

        train_pids = [pid for pid, _, _ in matched]
        y_arr = np.asarray([y for _, y, _ in matched], dtype=float)
        n_arr = np.asarray([n for _, _, n in matched], dtype=float)
        rate_arr = y_arr / n_arr

        x_train_df = feat_indexed.loc[train_pids, candidate_cols]
        usable_cols: list[str] = []
        for col in candidate_cols:
            vals = x_train_df[col].to_numpy(dtype=float)
            finite_vals = vals[np.isfinite(vals)]
            if len(finite_vals) >= 2 and float(np.std(finite_vals, ddof=0)) > 1e-12:
                usable_cols.append(col)

        if not usable_cols:
            priors[key] = _unavailable(m)
            continue

        x_train_raw = x_train_df[usable_cols].to_numpy(dtype=float)
        cohort_rates = np.asarray([y / n for _, y, n in cohort], dtype=float)
        p05, p95 = np.percentile(cohort_rates, [5.0, 95.0])
        p05 = max(0.0, float(p05))
        p95 = float(p95)
        if model_family == 'beta_binomial':
            p95 = min(1.0, p95)
        if p95 < p05:
            p05, p95 = p95, p05

        n_splits = min(5, m)
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        alpha_losses: dict[float, float] = {}
        for alpha in CONDITIONAL_RIDGE_ALPHAS:
            weighted_sq_err = 0.0
            total_val_n = 0.0
            for tr_idx, va_idx in splitter.split(x_train_raw):
                x_tr_s, x_va_s = _standardize_matrix(x_train_raw[tr_idx], x_train_raw[va_idx])
                tr_p05, tr_p95 = np.percentile(rate_arr[tr_idx], [5.0, 95.0])
                tr_p05 = max(0.0, float(tr_p05))
                tr_p95 = min(1.0, float(tr_p95)) if model_family == 'beta_binomial' else float(tr_p95)
                model = Ridge(alpha=float(alpha))
                model.fit(x_tr_s, rate_arr[tr_idx], sample_weight=n_arr[tr_idx])
                preds = np.clip(np.asarray(model.predict(x_va_s), dtype=float), tr_p05, tr_p95)
                weighted_sq_err += float(np.sum(n_arr[va_idx] * (rate_arr[va_idx] - preds) ** 2))
                total_val_n += float(np.sum(n_arr[va_idx]))
            alpha_losses[float(alpha)] = (
                weighted_sq_err / total_val_n if total_val_n > 0.0 else float('inf')
            )

        best_alpha = min(CONDITIONAL_RIDGE_ALPHAS, key=lambda a: alpha_losses[float(a)])

        all_pids = feat_indexed.index.to_numpy(dtype=int)
        x_all_raw = feat_indexed[usable_cols].to_numpy(dtype=float)
        x_train_scaled, x_all_scaled = _standardize_matrix(x_train_raw, x_all_raw)

        final_model = Ridge(alpha=float(best_alpha))
        final_model.fit(x_train_scaled, rate_arr, sample_weight=n_arr)

        train_mu_hat = np.clip(np.asarray(final_model.predict(x_train_scaled), dtype=float), p05, p95)
        all_mu_hat = np.clip(np.asarray(final_model.predict(x_all_scaled), dtype=float), p05, p95)

        player_priors = {
            int(pid): float(val)
            for pid, val in zip(all_pids, all_mu_hat)
            if math.isfinite(float(val))
        }

        total_n = float(np.sum(n_arr))
        weights = n_arr / total_n
        mean_rate = float(np.sum(y_arr) / total_n)
        obs_resid_s2 = float(np.sum(weights * (rate_arr - train_mu_hat) ** 2))

        if model_family == 'beta_binomial':
            clipped_mu = np.clip(train_mu_hat, 0.0, 1.0)
            expected_sampling = float(np.sum(clipped_mu * (1.0 - clipped_mu)) / total_n)
            denom_factor = 1.0 - (float(m) / total_n)
            mean_var = float(np.sum(weights * clipped_mu * (1.0 - clipped_mu)))
            degenerate = denom_factor <= 0.0 or mean_var <= 0.0
        else:
            pos_mu = np.maximum(train_mu_hat, 0.0)
            expected_sampling = float(np.sum(pos_mu) / total_n)
            denom_factor = 1.0
            mean_var = float(np.sum(weights * pos_mu))
            degenerate = mean_var <= 0.0

        if degenerate:
            tau2 = 0.0
            prior_n = float(MAX_PRIOR_N)
        else:
            raw_tau2 = (obs_resid_s2 - expected_sampling) / denom_factor
            if not math.isfinite(raw_tau2) or raw_tau2 <= 0.0:
                tau2 = 0.0
                prior_n = float(MAX_PRIOR_N)
            else:
                tau2 = float(raw_tau2)
                raw_prior_n = (
                    (mean_var / tau2) - 1.0
                    if model_family == 'beta_binomial'
                    else (mean_var / tau2)
                )
                if not math.isfinite(raw_prior_n):
                    prior_n = float(MAX_PRIOR_N)
                else:
                    prior_n = float(min(MAX_PRIOR_N, max(MIN_PRIOR_N, raw_prior_n)))

        priors[key] = {
            'player_priors': player_priors,
            'prior_n': float(prior_n),
            'alpha': float(best_alpha),
            'between_player_var': float(tau2),
            'observed_var': float(obs_resid_s2),
            'sampling_var': float(expected_sampling),
            'mean_rate': float(mean_rate),
            'model_family': model_family,
            'feature_columns': list(usable_cols),
            'conditional_available': True,
            'sample_players': int(m),
            'recent_players': int(recent_players),
        }
    return priors


def _category_pace_rate(season, recent, league, key, prior_cfg=None, prior_mu=None):
    denom = 'ab' if key == 'h' else 'pa'
    old_n, old_y = season[denom] - recent[denom], season[key] - recent[key]
    if old_n < 0 or old_y < 0:
        raise ValueError('Official season and recent windows do not reconcile')
    if prior_cfg is None:
        prior = (old_y + 200 * league[key]) / (old_n + 200)
        return (recent[key] + 100 * prior) / (recent[denom] + 100)
    selected_method = prior_cfg.get('selected_method')
    if selected_method == 'naive_season' or (selected_method is None and not prior_cfg.get('adopted_eb', True)):
        season_rate = ratio(season[key], season[denom])
        return float(league[key]) if season_rate is None else season_rate
    if not prior_cfg.get('adopted_eb', True):
        season_rate = ratio(season[key], season[denom])
        return float(league[key]) if season_rate is None else season_rate
    prior_n = float(prior_cfg['prior_n'])
    if not math.isfinite(prior_n) or prior_n <= 0.0:
        prior_n = MAX_PRIOR_N
    recent_weight = min(1.0, max(0.0, float(prior_cfg.get('recent_weight', 0.0))))
    if (
        selected_method == 'eb_conditional'
        and prior_mu is not None
        and math.isfinite(float(prior_mu))
    ):
        base_mu = float(prior_mu)
    else:
        base_mu = float(league[key])
    eb_season = (season[key] + prior_n * base_mu) / (season[denom] + prior_n)
    if recent_weight <= 0.0:
        return eb_season
    prior_pre = (old_y + prior_n * base_mu) / (old_n + prior_n)
    eb_recent = (recent[key] + prior_n * prior_pre) / (recent[denom] + prior_n)
    return (1.0 - recent_weight) * eb_season + recent_weight * eb_recent


def pace_rates(season, recent, league, priors=None, player_prior_mu=None):
    """No overlapping prior: season minus last 30d, shrunk toward league or conditional prior.

    When ``priors`` is ``None`` (legacy 3-arg call), applies the original
    (200 league PA/AB, 100 player PA/AB) smoothing constants for backward
    compatibility. When ``priors`` is supplied, applies each category's
    Method-of-Moments ``prior_n``, validated ``recent_weight``, and
    ``adopted_eb`` / ``selected_method`` (shrinking toward player-specific
    ``player_prior_mu[key]`` when ``selected_method == 'eb_conditional'``,
    toward ``league[key]`` for ``eb_league``, or falling back to naive season
    rate when not adopted).
    """
    rates = {}
    for key in PACE_CATEGORIES:
        if priors is None:
            prior_cfg = None
            mu_override = None
        else:
            prior_cfg = priors.get(
                key,
                {'adopted_eb': False, 'prior_n': MAX_PRIOR_N, 'recent_weight': 0.0},
            )
            mu_override = None
            if prior_cfg.get('selected_method') == 'eb_conditional':
                if isinstance(player_prior_mu, dict) and key in player_prior_mu:
                    mu_override = player_prior_mu[key]
                elif (
                    isinstance(prior_cfg.get('player_priors'), dict)
                    and season.get('batter_id') is not None
                ):
                    mu_override = prior_cfg['player_priors'].get(int(season['batter_id']))
        rates[key] = _category_pace_rate(
            season, recent, league, key, prior_cfg=prior_cfg, prior_mu=mu_override
        )
    return rates


def upcoming_games(payload, now, hands):
    rows, seen = [], set()
    for day in payload.get('dates', []):
        for game in day.get('games', []):
            if game['gamePk'] in seen or game.get('gameType') != 'R':
                continue
            seen.add(game['gamePk'])
            status = game.get('status', {})
            if status.get('abstractGameState') != 'Preview' or status.get('detailedState') in {'Postponed', 'Cancelled', 'Suspended'}:
                continue
            starts = datetime.fromisoformat(game['gameDate'].replace('Z', '+00:00'))
            tbd = status.get('startTimeTBD', False)
            if not tbd and starts <= now:
                continue
            for side, opponent in [('home', 'away'), ('away', 'home')]:
                team = game['teams'][side]['team']
                opp = game['teams'][opponent]
                pitcher = opp.get('probablePitcher', {})
                rows.append(dict(game_pk=game['gamePk'], game_date=game.get('officialDate', day['date']),
                    starts_at_utc=game['gameDate'], time_tbd=tbd, team_id=team['id'],
                    team=normalize_team(team.get('abbreviation')), opponent=normalize_team(opp['team'].get('abbreviation')),
                    home=side == 'home', pitcher_name=pitcher.get('fullName', 'Unannounced'),
                    pitcher_hand=hands.get(pitcher.get('id'), 'Unknown'),
                    venue=game.get('venue', {}).get('name', 'Unknown')))
    return sorted(rows, key=lambda row: (row['game_date'], row['starts_at_utc'], row['team']))


def usage_catalog(raw, cutoff):
    pa = terminal_rows(raw)
    result, defaults = {}, {}
    for days, offset, label in [(14, 0, '14'), (7, 0, '7'), (7, 7, 'prev7')]:
        end = pd.Timestamp(cutoff - timedelta(days=offset))
        start = end - pd.Timedelta(days=days - 1)
        recent = raw[raw.game_date.between(start, end)]
        games = recent[['game_pk', 'home_team', 'away_team']].drop_duplicates('game_pk')
        teams = pd.concat([games[['game_pk','home_team']].rename(columns={'home_team':'team'}),
                           games[['game_pk','away_team']].rename(columns={'away_team':'team'})])
        teams['team'] = teams.team.map(normalize_team)
        team_counts = teams.groupby('team').game_pk.nunique().to_dict()
        for team, count in team_counts.items():
            defaults.setdefault(team, {}).update({f'team_games_{label}': int(count),
                f'pa_per_team_game_{label}': 0.0, f'games_3pa_{label}': 0})
        for (pid, team), p in pa[pa.game_date.between(start, end)].groupby(['batter_id','batter_team']):
            count = team_counts.get(team, 0)
            result.setdefault((int(pid), team), {}).update({f'team_games_{label}': int(count),
                f'pa_per_team_game_{label}': ratio(len(p), count),
                f'games_3pa_{label}': int((p.groupby('game_pk').size() >= 3).sum())})
    return result, defaults


def select_hitter_eb_weights_chronologically(
    cache,
    cutoff,
    validation_offsets=(63, 49),
    *,
    con=None,
    hitter_artifacts=None,
) -> dict[str, dict]:
    """Select per-category EB method and recent-30d blend weights on earlier chronological windows.

    Compares ``naive_season``, league-mean MoM EB (``eb_league``), and OOPSY-style
    conditional-prior EB (``eb_conditional``) strictly on pre-window history at each
    validation origin (default ``(63, 49)``, strictly preceding the held-out
    evaluation origins ``(35, 21, 7)``). Adopts ``eb_conditional`` only if it
    strictly improves validation MAE over BOTH ``eb_league`` and ``naive_season``
    by ``> 1e-12``; otherwise adopts ``eb_league`` only if it strictly beats
    ``naive_season`` by ``> 1e-12``; otherwise falls back cleanly to
    ``naive_season`` (``adopted_eb=False, recent_weight=0.0``).
    """
    season_errors = {key: [] for key in PACE_CATEGORIES}
    eb_errors = {key: {w: [] for w in EB_CANDIDATE_WEIGHTS} for key in PACE_CATEGORIES}
    cond_errors = {key: {w: [] for w in EB_CANDIDATE_WEIGHTS} for key in PACE_CATEGORIES}
    prior_ns = {key: [] for key in PACE_CATEGORIES}
    between_vars = {key: [] for key in PACE_CATEGORIES}
    cond_prior_ns = {key: [] for key in PACE_CATEGORIES}
    cond_between_vars = {key: [] for key in PACE_CATEGORIES}
    cond_alphas = {key: [] for key in PACE_CATEGORIES}
    windows = []

    for offset in validation_offsets:
        train_end = cutoff - timedelta(days=offset)
        season = official_stats(cache.get(stats_url(date(cutoff.year, 1, 1), train_end)))
        recent = official_stats(cache.get(stats_url(train_end - timedelta(days=29), train_end)))
        future = official_stats(cache.get(stats_url(train_end + timedelta(days=1), train_end + timedelta(days=7))))
        league = league_rates(season)
        window_priors = fit_empirical_bayes_priors(season, recent, league)
        hitter_features = (
            _query_hitter_process_features_as_of(
                con, train_end, artifacts=hitter_artifacts, season=cutoff.year
            )
            if con is not None
            else None
        )
        window_cond_priors = (
            fit_conditional_eb_priors(season, recent, league, hitter_features)
            if hitter_features is not None
            else None
        )

        for key in PACE_CATEGORIES:
            prior_ns[key].append(window_priors[key]['prior_n'])
            between_vars[key].append(window_priors[key]['between_player_var'])
            if window_cond_priors is not None and window_cond_priors[key].get('conditional_available'):
                cond_prior_ns[key].append(window_cond_priors[key]['prior_n'])
                cond_between_vars[key].append(window_cond_priors[key]['between_player_var'])
                if window_cond_priors[key].get('alpha') is not None:
                    cond_alphas[key].append(float(window_cond_priors[key]['alpha']))

        for pid, history in season.items():
            short = recent.get(pid)
            if history['pa'] < 100 or not short or short['pa'] < 30:
                continue
            actual = future.get(pid, {key: 0 for key in COUNTS})
            if not actual['pa']:
                continue
            for key in PACE_CATEGORIES:
                denom = 'ab' if key == 'h' else 'pa'
                simple = ratio(history[key], history[denom]) or 0.0
                season_errors[key].append(abs(simple * actual[denom] - actual[key]))
                base_prior = window_priors[key]
                cond_prior = (
                    window_cond_priors[key]
                    if window_cond_priors is not None and window_cond_priors[key].get('conditional_available')
                    else None
                )
                player_mu = cond_prior['player_priors'].get(pid) if cond_prior is not None else None
                for weight in EB_CANDIDATE_WEIGHTS:
                    pred_rate = _category_pace_rate(
                        history,
                        short,
                        league,
                        key,
                        prior_cfg={
                            **base_prior,
                            'recent_weight': weight,
                            'adopted_eb': True,
                            'selected_method': 'eb_league',
                        },
                    )
                    eb_errors[key][weight].append(abs(pred_rate * actual[denom] - actual[key]))
                    if cond_prior is not None:
                        cond_rate = _category_pace_rate(
                            history,
                            short,
                            league,
                            key,
                            prior_cfg={
                                **cond_prior,
                                'recent_weight': weight,
                                'adopted_eb': True,
                                'selected_method': 'eb_conditional',
                            },
                            prior_mu=player_mu,
                        )
                        cond_errors[key][weight].append(abs(cond_rate * actual[denom] - actual[key]))
        windows.append(f'{train_end + timedelta(days=1)}–{train_end + timedelta(days=7)}')

    windows_str = '; '.join(windows)
    selected: dict[str, dict] = {}
    for key in PACE_CATEGORIES:
        model_family = 'beta_binomial' if key in BINOMIAL_CATEGORIES else 'gamma_poisson'
        val_n = len(season_errors[key])
        val_season_mae = ratio(sum(season_errors[key]), val_n)
        candidate_maes = {
            str(weight): ratio(sum(eb_errors[key][weight]), len(eb_errors[key][weight]))
            for weight in EB_CANDIDATE_WEIGHTS
        }
        cond_complete = val_n > 0 and all(len(cond_errors[key][w]) == val_n for w in EB_CANDIDATE_WEIGHTS)
        cond_candidate_maes = (
            {
                str(weight): ratio(sum(cond_errors[key][weight]), len(cond_errors[key][weight]))
                for weight in EB_CANDIDATE_WEIGHTS
            }
            if cond_complete
            else None
        )
        mean_prior_n = ratio(sum(prior_ns[key]), len(prior_ns[key]))
        mean_between_var = ratio(sum(between_vars[key]), len(between_vars[key]))
        mean_cond_prior_n = ratio(sum(cond_prior_ns[key]), len(cond_prior_ns[key])) if cond_prior_ns[key] else None
        mean_cond_between_var = (
            ratio(sum(cond_between_vars[key]), len(cond_between_vars[key])) if cond_between_vars[key] else None
        )
        chosen_cond_alpha = float(cond_alphas[key][-1]) if cond_alphas[key] else None

        if val_season_mae is not None and val_n > 0:
            best_league_weight = min(
                EB_CANDIDATE_WEIGHTS,
                key=lambda w: candidate_maes[str(w)],
            )
            best_league_mae = candidate_maes[str(best_league_weight)]
            if cond_candidate_maes is not None:
                best_cond_weight = min(
                    EB_CANDIDATE_WEIGHTS,
                    key=lambda w: cond_candidate_maes[str(w)],
                )
                best_cond_mae = cond_candidate_maes[str(best_cond_weight)]
            else:
                best_cond_weight = 0.0
                best_cond_mae = None

            if (
                best_cond_mae is not None
                and best_cond_mae < val_season_mae - 1e-12
                and (best_league_mae is None or best_cond_mae < best_league_mae - 1e-12)
            ):
                selected_method = 'eb_conditional'
                adopted_eb = True
                chosen_weight = float(best_cond_weight)
                chosen_eb_mae = best_cond_mae
            elif best_league_mae is not None and best_league_mae < val_season_mae - 1e-12:
                selected_method = 'eb_league'
                adopted_eb = True
                chosen_weight = float(best_league_weight)
                chosen_eb_mae = best_league_mae
            else:
                selected_method = 'naive_season'
                adopted_eb = False
                chosen_weight = 0.0
                chosen_eb_mae = best_league_mae
        else:
            best_league_weight = 0.0
            best_league_mae = None
            best_cond_weight = 0.0
            best_cond_mae = None
            selected_method = 'naive_season'
            adopted_eb = False
            chosen_weight = 0.0
            chosen_eb_mae = None

        selected_prior_n = (
            mean_cond_prior_n
            if selected_method == 'eb_conditional' and mean_cond_prior_n is not None
            else mean_prior_n
        )
        selected_between_var = (
            mean_cond_between_var
            if selected_method == 'eb_conditional' and mean_cond_between_var is not None
            else mean_between_var
        )

        selected[key] = {
            'prior_n': float(MAX_PRIOR_N if selected_prior_n is None else selected_prior_n),
            'league_prior_n': float(MAX_PRIOR_N if mean_prior_n is None else mean_prior_n),
            'conditional_prior_n': float(mean_cond_prior_n) if mean_cond_prior_n is not None else None,
            'conditional_alpha': chosen_cond_alpha,
            'recent_weight': chosen_weight,
            'league_recent_weight': float(best_league_weight),
            'conditional_recent_weight': float(best_cond_weight),
            'adopted_eb': adopted_eb,
            'selected_method': selected_method,
            'between_player_var': float(0.0 if selected_between_var is None else selected_between_var),
            'model_family': model_family,
            'validation_season_mae': val_season_mae,
            'validation_eb_mae': chosen_eb_mae,
            'validation_eb_league_mae': best_league_mae,
            'validation_eb_conditional_mae': best_cond_mae,
            'validation_candidate_maes': candidate_maes,
            'validation_conditional_candidate_maes': cond_candidate_maes,
            'validation_player_weeks': int(val_n),
            'validation_windows': windows_str,
        }
    return selected


def validate_rates(cache, cutoff, eb_config=None, *, con=None, hitter_artifacts=None):
    """Chronological 3-way rate diagnostic conditional on observed next-week PA/AB.

    Does NOT validate future playing time, waiver availability or lineup choices.
    Candidate membership uses only prior PA, never future statistics or rosters.
    EB method selection, blend weights, and adoption flags come strictly from
    earlier validation windows (``select_hitter_eb_weights_chronologically``),
    never from held-out evaluation windows ``(35, 21, 7)``.
    """
    if eb_config is None:
        eb_config = select_hitter_eb_weights_chronologically(
            cache, cutoff, con=con, hitter_artifacts=hitter_artifacts
        )

    eval_keys = ('r', 'hr', 'rbi', 'sb', 'h')
    selected_errors = {key: [] for key in eval_keys}
    season_errors = {key: [] for key in eval_keys}
    league_errors = {key: [] for key in eval_keys}
    cond_errors = {key: [] for key in eval_keys}
    window_prior_ns = {key: [] for key in eval_keys}
    window_cond_prior_ns = {key: [] for key in eval_keys}
    window_cond_alphas = {key: [] for key in eval_keys}
    windows = []

    for offset in (35, 21, 7):
        train_end = cutoff - timedelta(days=offset)
        season = official_stats(cache.get(stats_url(date(cutoff.year, 1, 1), train_end)))
        recent = official_stats(cache.get(stats_url(train_end - timedelta(days=29), train_end)))
        future = official_stats(cache.get(stats_url(train_end + timedelta(days=1), train_end + timedelta(days=7))))
        league = league_rates(season)
        window_priors = fit_empirical_bayes_priors(season, recent, league)
        hitter_features = (
            _query_hitter_process_features_as_of(
                con, train_end, artifacts=hitter_artifacts, season=cutoff.year
            )
            if con is not None
            else None
        )
        window_cond_priors = (
            fit_conditional_eb_priors(season, recent, league, hitter_features)
            if hitter_features is not None
            else None
        )

        effective_priors = {}
        league_eval_priors = {}
        cond_eval_priors = {}
        for key in PACE_CATEGORIES:
            sel = eb_config.get(key, {})
            sel_method = str(
                sel.get('selected_method', 'eb_league' if sel.get('adopted_eb', False) else 'naive_season')
            )
            league_w = float(
                sel.get(
                    'league_recent_weight',
                    sel.get('recent_weight', 0.0) if sel_method == 'eb_league' else 0.0,
                )
            )
            cond_w = float(
                sel.get(
                    'conditional_recent_weight',
                    sel.get('recent_weight', 0.0) if sel_method == 'eb_conditional' else 0.0,
                )
            )
            league_eval_priors[key] = {
                **window_priors[key],
                'recent_weight': league_w,
                'adopted_eb': True,
                'selected_method': 'eb_league',
            }
            cond_avail = (
                window_cond_priors is not None
                and bool(window_cond_priors[key].get('conditional_available'))
            )
            if cond_avail:
                cond_eval_priors[key] = {
                    **window_cond_priors[key],
                    'recent_weight': cond_w,
                    'adopted_eb': True,
                    'selected_method': 'eb_conditional',
                }
            else:
                cond_eval_priors[key] = None

            if sel_method == 'eb_conditional' and cond_avail:
                effective_priors[key] = {
                    **window_cond_priors[key],
                    'recent_weight': float(sel.get('recent_weight', 0.0)),
                    'adopted_eb': True,
                    'selected_method': 'eb_conditional',
                }
            elif sel_method in ('eb_league', 'eb_conditional') and bool(sel.get('adopted_eb', False)):
                effective_priors[key] = {
                    **window_priors[key],
                    'recent_weight': float(sel.get('recent_weight', 0.0)),
                    'adopted_eb': True,
                    'selected_method': 'eb_league',
                }
            else:
                effective_priors[key] = {
                    **window_priors[key],
                    'recent_weight': 0.0,
                    'adopted_eb': False,
                    'selected_method': 'naive_season',
                }

        for key in eval_keys:
            window_prior_ns[key].append(effective_priors[key]['prior_n'])
            if cond_eval_priors[key] is not None:
                window_cond_prior_ns[key].append(cond_eval_priors[key]['prior_n'])
                if cond_eval_priors[key].get('alpha') is not None:
                    window_cond_alphas[key].append(float(cond_eval_priors[key]['alpha']))

        for pid, history in season.items():
            short = recent.get(pid)
            if history['pa'] < 100 or not short or short['pa'] < 30:
                continue
            actual = future.get(pid, {key: 0 for key in COUNTS})
            if not actual['pa']:
                continue
            player_mu = {
                key: cond_eval_priors[key]['player_priors'][pid]
                for key in PACE_CATEGORIES
                if cond_eval_priors[key] is not None
                and pid in cond_eval_priors[key].get('player_priors', {})
            }
            rates = pace_rates(
                history, short, league, priors=effective_priors, player_prior_mu=player_mu or None
            )
            league_only_rates = pace_rates(history, short, league, priors=league_eval_priors)
            for key in eval_keys:
                denom = 'ab' if key == 'h' else 'pa'
                simple = ratio(history[key], history[denom]) or 0.0
                selected_errors[key].append(abs(rates[key] * actual[denom] - actual[key]))
                season_errors[key].append(abs(simple * actual[denom] - actual[key]))
                league_errors[key].append(abs(league_only_rates[key] * actual[denom] - actual[key]))
                if cond_eval_priors[key] is not None:
                    cond_rate = _category_pace_rate(
                        history,
                        short,
                        league,
                        key,
                        prior_cfg=cond_eval_priors[key],
                        prior_mu=player_mu.get(key),
                    )
                    cond_errors[key].append(abs(cond_rate * actual[denom] - actual[key]))
        windows.append(f'{train_end + timedelta(days=1)}–{train_end + timedelta(days=7)}')

    results = []
    for key in eval_keys:
        sel = eb_config.get(key, {})
        sel_method = str(
            sel.get('selected_method', 'eb_league' if sel.get('adopted_eb', False) else 'naive_season')
        )
        n_weeks = len(selected_errors[key])
        smoothed_mae = ratio(sum(selected_errors[key]), n_weeks)
        season_mae = ratio(sum(season_errors[key]), len(season_errors[key]))
        eb_league_mae = ratio(sum(league_errors[key]), len(league_errors[key]))
        eb_cond_mae = (
            ratio(sum(cond_errors[key]), len(cond_errors[key]))
            if len(cond_errors[key]) == n_weeks and n_weeks > 0
            else None
        )
        mae_delta = (
            float(smoothed_mae - season_mae)
            if smoothed_mae is not None and season_mae is not None
            else None
        )
        cond_prior_n = (
            ratio(sum(window_cond_prior_ns[key]), len(window_cond_prior_ns[key]))
            if window_cond_prior_ns[key]
            else sel.get('conditional_prior_n')
        )
        cond_alpha = (
            float(window_cond_alphas[key][-1])
            if window_cond_alphas[key]
            else sel.get('conditional_alpha')
        )
        results.append(
            dict(
                metric=key.upper(),
                player_weeks=n_weeks,
                smoothed_mae=smoothed_mae,
                season_mae=season_mae,
                eb_league_mae=eb_league_mae,
                eb_conditional_mae=eb_cond_mae,
                selected_method=sel_method,
                mae_delta_selected_minus_season=mae_delta,
                prior_n=(
                    ratio(sum(window_prior_ns[key]), len(window_prior_ns[key]))
                    if window_prior_ns[key]
                    else float(sel.get('prior_n', MAX_PRIOR_N))
                ),
                conditional_prior_n=float(cond_prior_n) if cond_prior_n is not None else None,
                conditional_alpha=float(cond_alpha) if cond_alpha is not None else None,
                recent_weight=float(sel.get('recent_weight', 0.0)),
                adopted_eb=bool(sel.get('adopted_eb', False)),
                validation_windows=str(sel.get('validation_windows', '')),
                windows='; '.join(windows),
                scope='Conditional on observed future PA/AB; not a playing-time or roster backtest',
            )
        )
    return results


def resolve_hitter_eb_priors(
    season_stats: dict,
    recent_stats: dict,
    league: dict,
    cache,
    cutoff,
    *,
    offline: bool = False,
    evaluate: bool = False,
    validation_offsets=(63, 49),
    con=None,
    hitter_artifacts=None,
) -> tuple[dict[str, dict], dict[str, dict] | None, str, list[dict]]:
    """Fit current MoM / conditional priors and apply 3-way chronological validation gating.

    In ``--offline`` mode without ``--evaluate``, if the historical validation
    cache files are missing, rolls back any partial source records appended to
    ``cache.sources`` and fails safe to naive season rate (``adopted_eb=False``,
    ``selected_method='naive_season'``, ``recent_weight=0.0``,
    ``validation_windows=''``) for every category so unvalidated EB shrinkage
    is never applied.
    """
    current_priors = fit_empirical_bayes_priors(season_stats, recent_stats, league)
    val_source_start = len(cache.sources)
    if evaluate or not offline:
        eb_selection = select_hitter_eb_weights_chronologically(
            cache,
            cutoff,
            validation_offsets=validation_offsets,
            con=con,
            hitter_artifacts=hitter_artifacts,
        )
    else:
        try:
            eb_selection = select_hitter_eb_weights_chronologically(
                cache,
                cutoff,
                validation_offsets=validation_offsets,
                con=con,
                hitter_artifacts=hitter_artifacts,
            )
        except FileNotFoundError:
            del cache.sources[val_source_start:]
            eb_selection = None
    val_sources = list(cache.sources[val_source_start:])

    any_conditional = bool(
        eb_selection
        and any(
            sel.get('selected_method') == 'eb_conditional'
            for sel in eb_selection.values()
        )
    )
    current_cond_priors = None
    if any_conditional and con is not None:
        current_features = _query_hitter_process_features_as_of(
            con, cutoff, artifacts=hitter_artifacts, season=cutoff.year
        )
        if current_features is not None:
            current_cond_priors = fit_conditional_eb_priors(
                season_stats, recent_stats, league, current_features
            )

    validation_windows = ''
    eb_priors: dict[str, dict] = {}
    for key in PACE_CATEGORIES:
        entry = dict(current_priors[key])
        if eb_selection and key in eb_selection:
            sel = eb_selection[key]
            sel_method = str(
                sel.get('selected_method', 'eb_league' if sel.get('adopted_eb', False) else 'naive_season')
            )
            if (
                sel_method == 'eb_conditional'
                and current_cond_priors is not None
                and current_cond_priors[key].get('conditional_available')
            ):
                cond_entry = current_cond_priors[key]
                entry.update(
                    prior_n=float(cond_entry['prior_n']),
                    between_player_var=float(cond_entry['between_player_var']),
                    observed_var=float(cond_entry['observed_var']),
                    sampling_var=float(cond_entry['sampling_var']),
                    player_priors=dict(cond_entry['player_priors']),
                    alpha=cond_entry.get('alpha'),
                    feature_columns=list(cond_entry.get('feature_columns', [])),
                    conditional_available=True,
                    selected_method='eb_conditional',
                    recent_weight=float(sel['recent_weight']),
                    adopted_eb=True,
                    validation_season_mae=sel.get('validation_season_mae'),
                    validation_eb_mae=sel.get('validation_eb_mae'),
                    validation_eb_league_mae=sel.get('validation_eb_league_mae'),
                    validation_eb_conditional_mae=sel.get('validation_eb_conditional_mae'),
                    validation_windows=str(sel.get('validation_windows', '')),
                )
            else:
                effective_method = 'eb_league' if sel_method == 'eb_conditional' else sel_method
                effective_weight = (
                    float(sel.get('league_recent_weight', 0.0))
                    if sel_method == 'eb_conditional'
                    else float(sel['recent_weight'])
                )
                entry.update(
                    selected_method=effective_method,
                    recent_weight=effective_weight,
                    adopted_eb=bool(sel['adopted_eb']) if effective_method != 'naive_season' else False,
                    validation_season_mae=sel.get('validation_season_mae'),
                    validation_eb_mae=sel.get('validation_eb_mae'),
                    validation_eb_league_mae=sel.get('validation_eb_league_mae'),
                    validation_eb_conditional_mae=sel.get('validation_eb_conditional_mae'),
                    validation_windows=str(sel.get('validation_windows', '')),
                )
            if not validation_windows and sel.get('validation_windows'):
                validation_windows = str(sel['validation_windows'])
        else:
            entry.update(
                selected_method='naive_season',
                adopted_eb=False,
                recent_weight=0.0,
                validation_windows='',
            )
        eb_priors[key] = entry
    return eb_priors, eb_selection, validation_windows, val_sources


def _serialize_eb_priors_for_manifest(eb_priors: dict[str, dict]) -> dict[str, dict]:
    serialized: dict[str, dict] = {}
    for key, entry in eb_priors.items():
        clean = {k: v for k, v in entry.items() if k != 'player_priors'}
        if isinstance(entry.get('player_priors'), dict):
            clean['conditional_players_scored'] = len(entry['player_priors'])
        serialized[key] = clean
    return serialized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/pipeline_config.json')
    parser.add_argument('--offline', action='store_true', help='Use exact cached API URLs; fail on missing cache')
    parser.add_argument('--evaluate', action='store_true', help='Run three chronological conditional-rate diagnostics')
    args = parser.parse_args()
    config = load_config(args.config)
    outputs_dir = project_path(config['paths']['outputs_dir'])
    out = outputs_dir / 'hitters'
    out.mkdir(parents=True, exist_ok=True)
    cache = SourceCache(out / 'cache', args.offline)
    hitter_artifacts = _load_optional_hitter_process_artifacts(outputs_dir)
    now = datetime.now(timezone.utc)
    with duckdb.connect(str(project_path(config['paths']['database'])), read_only=True) as con:
        cutoff = con.execute('select max(game_date) from silver.fact_pitch').fetchone()[0]
        raw = load_raw(con, cutoff - timedelta(days=29), cutoff)
        hands = dict(con.execute('select pitcher_id,arg_max(pitcher_throws,game_date) from silver.fact_pitch group by pitcher_id').fetchall())
        starts = max(cutoff + timedelta(days=1), now.astimezone(ZoneInfo('America/New_York')).date())
        specs = {'season': (date(cutoff.year, 1, 1), cutoff),
                 '30': (cutoff - timedelta(days=29), cutoff), '14': (cutoff - timedelta(days=13), cutoff),
                 '7': (cutoff - timedelta(days=6), cutoff),
                 'prev14': (cutoff - timedelta(days=27), cutoff - timedelta(days=14))}
        stats = {key: official_stats(cache.get(stats_url(*dates))) for key, dates in specs.items()}
        teams = cache.get(f'{API_ROOT}/v1/teams?sportId=1')['teams']
        active = {}
        def roster(team):
            return team, cache.get(f'{API_ROOT}/v1/teams/{team["id"]}/roster?rosterType=active')
        with ThreadPoolExecutor(max_workers=4) as pool:
            for team, payload in pool.map(roster, teams):
                if 'roster' not in payload:
                    raise ValueError(f'Missing active roster for {team["id"]}')
                for person in payload['roster']:
                    active[person['person']['id']] = dict(team_id=team['id'], team=normalize_team(team['abbreviation']),
                        position=person.get('position', {}).get('abbreviation', 'Unknown'))
        games_url = schedule_url(starts, starts + timedelta(days=6))
        games = upcoming_games(cache.get(games_url), now, hands)
        skill = {}
        for label in ('30', '14', 'prev14'):
            start, end = specs[label]
            skill[label] = contact_metrics(raw[raw.game_date.between(pd.Timestamp(start), pd.Timestamp(end))])
        league = league_rates(stats['season'])
        eb_priors, eb_selection, validation_windows, val_sources = resolve_hitter_eb_priors(
            stats['season'],
            stats['30'],
            league,
            cache,
            cutoff,
            offline=args.offline,
            evaluate=args.evaluate,
            con=con,
            hitter_artifacts=hitter_artifacts,
        )
        # Precompute team/player usage once per active current team, not on each UI render.
        latest = raw.sort_values('game_date').groupby('batter_id').tail(1).set_index('batter_id')
        rows = []
        usage, usage_defaults = usage_catalog(raw, cutoff)
        for pid, recent in stats['30'].items():
            if pid not in stats['season']:
                raise ValueError(f'Recent player absent from season statistics: {pid}')
            season = stats['season'][pid]
            team = active.get(pid, {}).get('team', latest.loc[pid, 'batter_team'] if pid in latest.index else 'Unknown')
            row = dict(batter_id=pid, batter_name=recent['batter_name'], team=team,
                       schedule_json=json.dumps([g for g in games if g['team'] == team], separators=(',', ':')),
                       position=active.get(pid, {}).get('position', recent['position']),
                       active_mlb=pid in active, data_through=str(cutoff),
                       last_seen=str(latest.loc[pid, 'game_date'].date()) if pid in latest.index else None)
            for label, values in stats.items():
                s = values.get(pid, {key: 0 for key in COUNTS})
                row.update({f'{key}_{label}': s[key] for key in COUNTS})
                row[f'avg_{label}'] = ratio(s['h'], s['ab'])
                row[f'k_rate_{label}'] = ratio(s['k'], s['pa'])
                row[f'bb_rate_{label}'] = ratio(s['bb'], s['pa'])
            for label, values in skill.items():
                row.update({f'{key}_{label}': value for key, value in values.get(pid, {}).items()})
            player_mu = {
                key: eb_priors[key]['player_priors'][pid]
                for key in PACE_CATEGORIES
                if eb_priors[key].get('selected_method') == 'eb_conditional'
                and isinstance(eb_priors[key].get('player_priors'), dict)
                and pid in eb_priors[key]['player_priors']
            }
            row.update({
                f'pace_{key}': value
                for key, value in pace_rates(
                    season, recent, league, priors=eb_priors, player_prior_mu=player_mu or None
                ).items()
            })
            row.update({f'season_rate_{key}': ratio(season[key], season['ab' if key == 'h' else 'pa'])
                        for key in PACE_CATEGORIES})
            row.update({**{f'{metric}_{label}': 0 for label in ('14','7','prev7')
                          for metric in ('team_games','pa_per_team_game','games_3pa')},
                        **usage_defaults.get(team, {}), **usage.get((pid, team), {})})
            row['pa_coverage_30'] = ratio(row.get('statcast_pa_30', 0), row['pa_30'])
            row['eligible'] = bool(row['active_mlb'] and row['pa_30'] >= 30 and row['pa_season'] >= 100 and
                row['team_games_14'] >= 5 and (row['pa_per_team_game_14'] or 0) >= 2 and
                row['last_seen'] and (cutoff - date.fromisoformat(row['last_seen'])).days <= 4 and
                .95 <= (row['pa_coverage_30'] or 0) <= 1.05)
            rows.append(row)
        evaluation_file = out / 'evaluation.json'
        if args.evaluate:
            source_start = len(cache.sources)
            evaluation = validate_rates(
                cache,
                cutoff,
                eb_config=eb_selection,
                con=con,
                hitter_artifacts=hitter_artifacts,
            )
            evaluation_file.write_text(json.dumps(evaluation, indent=2), encoding='utf-8')
            (out / 'evaluation_manifest.json').write_text(json.dumps({
                'data_through': str(cutoff), 'generated_at_utc': datetime.now(timezone.utc).isoformat(),
                'method': 'conditional-rate-eb-v3', 'validation_windows': validation_windows,
                'sources': val_sources + cache.sources[source_start:],
                'scope': 'Observed future PA/AB isolate rate quality; no playing-time validation.'
            }, indent=2), encoding='utf-8')
        elif not evaluation_file.exists():
            evaluation_file.write_text('[]', encoding='utf-8')
    # JSON serialization converts absent measurements to null; no fabricated zeros.
    clean_rows = json.loads(pd.DataFrame(rows).to_json(orient='records', double_precision=10))
    (out / 'radar.json').write_text(json.dumps(clean_rows, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    (out / 'schedule.json').write_text(json.dumps(games, ensure_ascii=False), encoding='utf-8')
    manifest = dict(data_through=str(cutoff), generated_at_utc=now.isoformat(),
        schedule_fetched_at_utc=next(s['fetched_at_utc'] for s in cache.sources if s['url'] == games_url),
        roster_fetched_at_utc=min(s['fetched_at_utc'] for s in cache.sources if '/roster?' in s['url']),
        schedule_start=str(starts), schedule_end=str(starts + timedelta(days=6)),
        offline=args.offline, sources=sorted(cache.sources, key=lambda s: s['url']),
        rate_method=(
            'Default: season count / PA (H uses AB). '
            'Optional: 3-way chronologically validation-gated Empirical Bayes '
            '(naive season vs league-mean MoM EB vs OOPSY-style Ridge conditional-prior EB; '
            'Beta-Binomial for H/AB, Gamma-Poisson for R/HR/RBI/SB) '
            'with chronologically selected recent-30d blend weight; '
            'falls back cleanly to naive season rate when EB fails validation.'
        ),
        empirical_bayes_priors=_serialize_eb_priors_for_manifest(eb_priors),
        validation_windows=validation_windows,
        coverage=dict(players=len(rows), eligible=sum(r['eligible'] for r in rows), active=sum(r['active_mlb'] for r in rows)),
        caveats=['MLB active roster is not confirmed batting lineup or fantasy ownership.',
                 'Current primary position is not platform eligibility.',
                 'Planning pace is not a calibrated forecast; no park, weather, injury or BvP adjustment.',
                 'AVG impact uses expected hits and AB, never an average of player batting averages.',
                 'Statcast covered-AB xBA comparison is descriptive, not a guaranteed rebound.',
                 'Schedule and roster were fetched separately from the completed statistical cutoff.'])
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest['coverage']), f'; {len(games)} team-game rows; through {cutoff}')


if __name__ == '__main__':
    from src.artifact_lineage import run_versioned
    run_versioned('build_fantasy_hitters', main)
