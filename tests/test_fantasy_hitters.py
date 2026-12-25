import math
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse
import duckdb
import numpy as np
import pandas as pd

from src.build_fantasy_hitters import (
    CONDITIONAL_RIDGE_ALPHAS,
    COUNTS,
    MAX_PRIOR_N,
    MIN_PRIOR_N,
    _load_optional_hitter_process_artifacts,
    contact_metrics,
    fit_conditional_eb_priors,
    fit_empirical_bayes_priors,
    league_rates,
    official_stats,
    pace_rates,
    resolve_hitter_eb_priors,
    select_hitter_eb_weights_chronologically,
    terminal_rows,
    upcoming_games,
    usage_catalog,
    validate_rates,
)


def pitch(**kwargs):
    return dict(game_pk=1, game_date=pd.Timestamp('2026-08-30'),at_bat_number=1,pitch_number=1,
        batter_id=10,batter_team='NYY',home_team='NYY',away_team='BOS',p_throws='R',
        events='single',description='hit_into_play',zone=5,launch_speed=100,
        launch_speed_angle=6,xba=.6,xwoba=.8,**kwargs)


def make_player_row(pid, pa=300, ab=260, h=65, r=36, hr=9, rbi=36, sb=4, cs=1, bb=30, k=60, games=75):
    return {
        'pa': int(pa), 'ab': int(ab), 'h': int(h), 'r': int(r), 'hr': int(hr),
        'rbi': int(rbi), 'sb': int(sb), 'cs': int(cs), 'bb': int(bb), 'k': int(k),
        'games': int(games), 'batter_id': int(pid), 'batter_name': f'Player {pid}', 'position': 'OF',
    }


def make_stats_payload(rows_by_pid):
    splits = []
    for pid, row in rows_by_pid.items():
        stat = {api_key: int(row[short_key]) for short_key, api_key in COUNTS.items()}
        splits.append({
            'player': {'id': int(pid), 'fullName': row.get('batter_name', f'Player {pid}')},
            'position': {'abbreviation': row.get('position', 'OF')},
            'stat': stat,
        })
    return {'stats': [{'totalSplits': len(splits), 'splits': splits}]}


class HitterMetricsTests(unittest.TestCase):
    def test_missing_contact_does_not_become_zero_and_coverage_is_explicit(self):
        a=pitch()
        b={**a,'at_bat_number':2,'events':'field_out','launch_speed':None,'launch_speed_angle':None,'xba':None}
        c={**a,'at_bat_number':3,'events':'strikeout','description':'swinging_strike','xba':None,'zone':None}
        d={**a,'at_bat_number':4,'events':'intent_walk','description':'intent_ball','xba':None}
        r=contact_metrics(pd.DataFrame([a,b,c,d]))[10]
        self.assertEqual(r['statcast_pa'],4)
        self.assertEqual(r['measured_bbe'],1)
        self.assertEqual(r['hard_hit'],1)
        self.assertEqual(r['barrel'],1)
        self.assertEqual(r['statcast_ab'],3)
        self.assertEqual(r['covered_ab'],2)
        self.assertAlmostEqual(r['covered_avg'],.5)
        self.assertAlmostEqual(r['covered_xba'],.3)
        self.assertAlmostEqual(r['coverage'],2/3)
        self.assertIsNone(r['chase'])  # Missing zone is not known out-of-zone.

    def test_terminal_pa_count_is_not_pitch_count(self):
        a=pitch()
        b={**a,'pitch_number':2,'events':'double'}
        c={**a,'at_bat_number':2,'events':'truncated_pa'}
        self.assertEqual(terminal_rows(pd.DataFrame([a,b,c])).events.tolist(),['double'])

    def test_season_prior_does_not_double_count_recent_data(self):
        season={k:0 for k in COUNTS};season.update(pa=200,ab=160,h=40,hr=10,r=30,rbi=20,sb=4)
        recent={k:0 for k in COUNTS};recent.update(pa=100,ab=80,h=20,hr=10,r=10,rbi=10,sb=4)
        league={k:.1 for k in ('r','hr','rbi','sb','h','ab')}
        rates=pace_rates(season,recent,league)
        self.assertAlmostEqual(rates['hr'],(10+100*(0+200*.1)/(100+200))/(100+100))
        with self.assertRaises(ValueError):pace_rates(season,{**recent,'hr':11},league)

    def test_stats_refuse_truncation_and_ambiguous_trade_splits(self):
        stat={v:0 for v in COUNTS.values()};stat.update(plateAppearances=10,atBats=8,hits=2)
        split={'stat':stat,'player':{'id':10,'fullName':'Test'},'team':{'id':1}}
        payload={'stats':[{'totalSplits':1,'splits':[split]}]}
        self.assertEqual(official_stats(payload)[10]['h'],2)
        with self.assertRaises(ValueError):official_stats({'stats':[{'totalSplits':2,'splits':[split]}]})
        with self.assertRaises(ValueError):official_stats({'stats':[{'splits':[split,split]}]})
        total={k:v for k,v in split.items() if k!='team'}
        self.assertEqual(official_stats({'stats':[{'splits':[split,total]}]})[10]['pa'],10)

    def test_scheduled_games_deduplicate_and_exclude_started_or_postponed(self):
        team=lambda i,code:{'team':{'id':i,'abbreviation':code}}
        base={'gamePk':1,'gameType':'R','gameDate':'2026-09-07T18:00:00Z','officialDate':'2026-09-07',
              'status':{'abstractGameState':'Preview'},'teams':{'home':team(1,'NYY'),'away':team(2,'BOS')}}
        games=[base,base,{**base,'gamePk':2,'status':{'abstractGameState':'Live'}},
               {**base,'gamePk':3,'status':{'abstractGameState':'Preview','detailedState':'Postponed'}},
               {**base,'gamePk':4,'gameDate':'2026-09-07T10:00:00Z'}]
        rows=upcoming_games({'dates':[{'date':'2026-09-07','games':games}]},datetime(2026,9,7,12,tzinfo=timezone.utc),{})
        self.assertEqual(len(rows),2)
        self.assertEqual({r['team'] for r in rows},{'NYY','BOS'})
        self.assertTrue(all(r['pitcher_hand']=='Unknown' for r in rows))

    def test_bench_days_are_in_opportunity_denominator(self):
        a=pitch()
        b={**a,'game_pk':2,'game_date':pd.Timestamp('2026-08-31'),'batter_id':20}
        usage,defaults=usage_catalog(pd.DataFrame([a,b]),date(2026,8,31))
        self.assertEqual(usage[(10,'NYY')]['pa_per_team_game_14'],.5)
        self.assertEqual(defaults['NYY']['team_games_14'],2)

    def test_mom_empirical_bayes_recovers_larger_prior_for_noisier_rare_events(self):
        rng = np.random.default_rng(42)
        n_players = 250
        pa = 400
        ab = 360

        # Tight between-player variance (high prior_n) vs wide between-player variance (low prior_n).
        tight_season = {}
        wide_season = {}
        for pid in range(1, n_players + 1):
            # Beta-Binomial for H/AB (mu = 0.25): M0 = 500 (tight) vs M0 = 60 (wide)
            p_h_tight = rng.beta(0.25 * 500, 0.75 * 500)
            p_h_wide = rng.beta(0.25 * 60, 0.75 * 60)
            # Gamma-Poisson for HR/PA (mu = 0.03): beta = 450 (tight) vs beta = 60 (wide)
            lam_hr_tight = rng.gamma(0.03 * 450, 1.0 / 450)
            lam_hr_wide = rng.gamma(0.03 * 60, 1.0 / 60)
            # Gamma-Poisson for SB/PA (rare & tight: beta = 600) vs R/PA (higher spread: beta = 100)
            lam_sb_tight = rng.gamma(0.015 * 600, 1.0 / 600)
            lam_r_wide = rng.gamma(0.12 * 100, 1.0 / 100)

            tight_season[pid] = make_player_row(
                pid, pa=pa, ab=ab,
                h=int(rng.binomial(ab, p_h_tight)),
                hr=int(rng.poisson(pa * lam_hr_tight)),
                sb=int(rng.poisson(pa * lam_sb_tight)),
                r=int(rng.poisson(pa * lam_r_wide)),
                rbi=int(rng.poisson(pa * 0.12)),
            )
            wide_season[pid] = make_player_row(
                pid, pa=pa, ab=ab,
                h=int(rng.binomial(ab, p_h_wide)),
                hr=int(rng.poisson(pa * lam_hr_wide)),
                sb=int(rng.poisson(pa * rng.gamma(0.015 * 50, 1.0 / 50))),
                r=int(rng.poisson(pa * lam_r_wide)),
                rbi=int(rng.poisson(pa * rng.gamma(0.12 * 60, 1.0 / 60))),
            )

        tight_priors = fit_empirical_bayes_priors(tight_season, {}, league_rates(tight_season))
        wide_priors = fit_empirical_bayes_priors(wide_season, {}, league_rates(wide_season))

        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertIn(key, tight_priors)
            self.assertTrue(math.isfinite(tight_priors[key]['prior_n']))
            self.assertGreater(tight_priors[key]['prior_n'], 0.0)
            self.assertTrue(math.isfinite(wide_priors[key]['prior_n']))
            self.assertGreater(wide_priors[key]['prior_n'], 0.0)

        # Smaller between-player variance produces larger shrinkage prior_n.
        self.assertGreater(tight_priors['h']['prior_n'], wide_priors['h']['prior_n'])
        self.assertGreater(tight_priors['hr']['prior_n'], wide_priors['hr']['prior_n'])
        self.assertGreater(tight_priors['sb']['prior_n'], wide_priors['sb']['prior_n'])
        # Within the tight dataset, rare homogeneous SB needs stronger prior than spread-out R.
        self.assertGreater(tight_priors['sb']['prior_n'], tight_priors['r']['prior_n'])

    def test_mom_empirical_bayes_handles_underdispersion_and_zero_exposure(self):
        # Case 1: Underdispersed (identical rates across players -> obs var == 0 < sampling var)
        # mixed with zero-PA / zero-AB players.
        underdispersed = {
            pid: make_player_row(pid, pa=100, ab=80, h=20, r=12, hr=3, rbi=12, sb=2)
            for pid in range(1, 25)
        }
        underdispersed[99] = make_player_row(99, pa=0, ab=0, h=0, r=0, hr=0, rbi=0, sb=0)
        underdispersed[100] = make_player_row(100, pa=5, ab=0, h=0, r=0, hr=0, rbi=0, sb=0)

        priors = fit_empirical_bayes_priors(underdispersed, {}, league_rates(underdispersed))
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            p = priors[key]
            self.assertTrue(math.isfinite(p['prior_n']), f'{key} prior_n not finite: {p}')
            self.assertGreater(p['prior_n'], 0.0)
            self.assertLessEqual(p['prior_n'], 1500.0)
            self.assertEqual(p['between_player_var'], 0.0)

        # Case 2: All players have zero exposure (or single-PA binomial denominator edge case).
        all_zero = {
            1: make_player_row(1, pa=0, ab=0, h=0, r=0, hr=0, rbi=0, sb=0),
            2: make_player_row(2, pa=0, ab=0, h=0, r=0, hr=0, rbi=0, sb=0),
        }
        zero_priors = fit_empirical_bayes_priors(all_zero, {}, league_rates(all_zero))
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertTrue(math.isfinite(zero_priors[key]['prior_n']))
            self.assertGreater(zero_priors[key]['prior_n'], 0.0)

        one_pa = {
            1: make_player_row(1, pa=1, ab=1, h=1, r=1, hr=0, rbi=0, sb=0),
            2: make_player_row(2, pa=1, ab=1, h=0, r=0, hr=0, rbi=0, sb=0),
        }
        one_pa_priors = fit_empirical_bayes_priors(one_pa, {}, league_rates(one_pa))
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertTrue(math.isfinite(one_pa_priors[key]['prior_n']))
            self.assertGreater(one_pa_priors[key]['prior_n'], 0.0)

    def test_mom_empirical_bayes_guards_none_denominators_and_zero_exposure_pace_rates(self):
        # Rows with explicit None denominators and numerators must not raise TypeError.
        mixed_none = {
            1: make_player_row(1, pa=200, ab=180, h=48, r=26, hr=8, rbi=28, sb=5),
            2: make_player_row(2, pa=220, ab=195, h=55, r=30, hr=5, rbi=24, sb=9),
            3: {'pa': None, 'ab': None, 'h': None, 'r': None, 'hr': None, 'rbi': None, 'sb': None},
            4: {'pa': 120, 'ab': None, 'h': None, 'r': None, 'hr': 3, 'rbi': 12, 'sb': 2},
        }
        sample_league = {'r': 0.12, 'hr': 0.03, 'rbi': 0.12, 'sb': 0.02, 'h': 0.25, 'ab': 0.90}
        priors = fit_empirical_bayes_priors(mixed_none, {}, sample_league)
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertTrue(math.isfinite(priors[key]['prior_n']))
            self.assertGreater(priors[key]['prior_n'], 0.0)

        all_none = {
            1: {'pa': None, 'ab': None, 'h': None, 'r': None, 'hr': None, 'rbi': None, 'sb': None},
            2: {'pa': None, 'ab': None, 'h': None, 'r': None, 'hr': None, 'rbi': None, 'sb': None},
        }
        none_priors = fit_empirical_bayes_priors(all_none, {}, sample_league)
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertTrue(math.isfinite(none_priors[key]['prior_n']))
            self.assertEqual(none_priors[key]['sample_players'], 0)

        # Zero-exposure pace_rates must return finite league rates under EB adopted, rejected, and legacy modes.
        zero_row = {k: 0 for k in COUNTS}
        adopted_rates = pace_rates(zero_row, zero_row, sample_league, priors=priors)
        rejected_priors = {k: {**v, 'adopted_eb': False, 'recent_weight': 0.0} for k, v in priors.items()}
        rejected_rates = pace_rates(zero_row, zero_row, sample_league, priors=rejected_priors)
        legacy_rates = pace_rates(zero_row, zero_row, sample_league, priors=None)
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertAlmostEqual(adopted_rates[key], sample_league[key])
            self.assertAlmostEqual(rejected_rates[key], sample_league[key])
            self.assertAlmostEqual(legacy_rates[key], sample_league[key])

    def test_validation_gate_falls_back_to_season_rate_when_recent_noise_hurts(self):
        cutoff = date(2026, 9, 22)
        heldout_earliest_future_start = cutoff - timedelta(days=35) + timedelta(days=1)

        class FakeCache:
            def __init__(self):
                self.requested_ranges = []

            def get(self, url):
                qs = parse_qs(urlparse(url).query)
                start = date.fromisoformat(qs['startDate'][0])
                end = date.fromisoformat(qs['endDate'][0])
                self.requested_ranges.append((start, end))
                span_days = (end - start).days + 1
                rows = {}
                # 40 synthetic players:
                # - SB: true bimodal skill (0.10 vs 0.00) where season rate is exact and recent 30d
                #   is pure inverted noise -> shrinkage/recency hurts MAE, so gate must reject EB.
                # - HR: homogeneous true rate 0.04 with noisy season/recent observations -> EB
                #   shrinkage toward league mean strictly improves MAE, so gate must adopt EB.
                for pid in range(1, 41):
                    is_fast = pid <= 20
                    is_lucky = pid % 2 == 0
                    if span_days > 40:
                        # Season window: 200 PA, 180 AB
                        sb_val = 20 if is_fast else 0
                        hr_val = 14 if is_lucky else 2  # noisy around 8 (0.04)
                        rows[pid] = make_player_row(
                            pid, pa=200, ab=180, h=45, r=24, hr=hr_val, rbi=24, sb=sb_val
                        )
                    elif span_days >= 25:
                        # Recent 30d window: 50 PA, 45 AB
                        # Inverted SB noise (within season totals): fast gets 0 recent SB, slow gets 0
                        sb_rec = 0
                        hr_rec = 1 if is_lucky else 1
                        rows[pid] = make_player_row(
                            pid, pa=50, ab=45, h=11, r=6, hr=hr_rec, rbi=6, sb=sb_rec
                        )
                    else:
                        # Future 7d window: 25 PA, 22 AB
                        # SB matches true season rate exactly (2.5 -> 3 vs 0); HR matches league mean 0.04 (1 HR)
                        sb_fut = 3 if is_fast else 0
                        rows[pid] = make_player_row(
                            pid, pa=25, ab=22, h=6, r=3, hr=1, rbi=3, sb=sb_fut
                        )
                return make_stats_payload(rows)

        cache = FakeCache()
        eb_config = select_hitter_eb_weights_chronologically(cache, cutoff, validation_offsets=(63, 49))

        # 1. Validation selection must NEVER touch held-out windows (35, 21, 7).
        self.assertTrue(len(cache.requested_ranges) > 0)
        for _start, end in cache.requested_ranges:
            self.assertLess(end, heldout_earliest_future_start)

        # 2. SB must fail validation gate and fall back to naive season rate.
        self.assertFalse(eb_config['sb']['adopted_eb'])
        self.assertEqual(eb_config['sb']['recent_weight'], 0.0)

        # 3. HR must pass validation gate and adopt EB.
        self.assertTrue(eb_config['hr']['adopted_eb'])

        # 4. pace_rates falls back cleanly to naive season rate when adopted_eb is False.
        sample_season = make_player_row(1, pa=200, ab=180, h=45, r=24, hr=14, rbi=24, sb=20)
        sample_recent = make_player_row(1, pa=50, ab=45, h=11, r=6, hr=1, rbi=6, sb=0)
        sample_league = {'r': 0.12, 'hr': 0.04, 'rbi': 0.12, 'sb': 0.05, 'h': 0.25, 'ab': 0.9}
        rates = pace_rates(sample_season, sample_recent, sample_league, priors=eb_config)
        self.assertAlmostEqual(rates['sb'], 20 / 200)
        self.assertLess(rates['hr'], 14 / 200)  # shrunk toward league 0.04

        # 5. validate_rates preserves dashboard schema and reports EB gate metadata.
        evaluation = validate_rates(cache, cutoff, eb_config=eb_config)
        by_metric = {row['metric']: row for row in evaluation}
        for metric in ('R', 'HR', 'RBI', 'SB', 'H'):
            row = by_metric[metric]
            for col in ('metric', 'player_weeks', 'smoothed_mae', 'season_mae', 'windows', 'scope',
                        'prior_n', 'recent_weight', 'adopted_eb', 'validation_windows'):
                self.assertIn(col, row)
        self.assertFalse(by_metric['SB']['adopted_eb'])
        self.assertEqual(by_metric['SB']['recent_weight'], 0.0)
        self.assertAlmostEqual(by_metric['SB']['smoothed_mae'], by_metric['SB']['season_mae'])
        self.assertTrue(by_metric['HR']['adopted_eb'])
        self.assertLess(by_metric['HR']['smoothed_mae'], by_metric['HR']['season_mae'])

    def test_offline_missing_validation_cache_falls_back_to_season_rate_and_rolls_back_sources(self):
        cutoff = date(2026, 9, 22)
        season_stats = {
            pid: make_player_row(
                pid, pa=200, ab=180, h=40 + (pid % 15), r=20 + (pid % 10),
                hr=4 + (pid % 7), rbi=20 + (pid % 10), sb=pid % 6,
            )
            for pid in range(1, 21)
        }
        recent_stats = {
            pid: make_player_row(pid, pa=50, ab=45, h=10, r=5, hr=1, rbi=5, sb=0)
            for pid in range(1, 21)
        }
        league = league_rates(season_stats)

        class PartialOfflineCache:
            def __init__(self):
                self.sources = [{'url': 'https://statsapi.mlb.com/existing', 'fetched_at_utc': '2026-09-22T00:00:00Z', 'sha256': 'abc'}]
                self.calls = 0

            def get(self, url):
                self.calls += 1
                # First two validation calls succeed and append partial sources; third misses cache.
                if self.calls <= 2:
                    self.sources.append({'url': url, 'fetched_at_utc': '2026-09-22T00:00:00Z', 'sha256': f'part-{self.calls}'})
                    return make_stats_payload(season_stats)
                raise FileNotFoundError(f'Missing offline cache for {url}')

        cache = PartialOfflineCache()
        eb_priors, eb_selection, validation_windows, val_sources = resolve_hitter_eb_priors(
            season_stats, recent_stats, league, cache, cutoff, offline=True, evaluate=False
        )

        # Must fail safe: no unvalidated EB adopted, empty validation_windows, partial sources rolled back.
        self.assertIsNone(eb_selection)
        self.assertEqual(validation_windows, '')
        self.assertEqual(val_sources, [])
        self.assertEqual(len(cache.sources), 1)
        self.assertEqual(cache.sources[0]['url'], 'https://statsapi.mlb.com/existing')

        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertFalse(eb_priors[key]['adopted_eb'])
            self.assertEqual(eb_priors[key]['recent_weight'], 0.0)
            self.assertEqual(eb_priors[key]['validation_windows'], '')

        # pace_rates must fall back identically to naive season rate for every category.
        sample_season = season_stats[1]
        sample_recent = recent_stats[1]
        rates = pace_rates(sample_season, sample_recent, league, priors=eb_priors)
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            denom = 'ab' if key == 'h' else 'pa'
            self.assertAlmostEqual(rates[key], sample_season[key] / sample_season[denom])

        # With --offline --evaluate, missing validation cache must still raise FileNotFoundError.
        strict_cache = PartialOfflineCache()
        with self.assertRaises(FileNotFoundError):
            resolve_hitter_eb_priors(
                season_stats, recent_stats, league, strict_cache, cutoff, offline=True, evaluate=True
            )

    @staticmethod
    def _build_synthetic_hitter_process_db(player_ids, *, dates):
        con = duckdb.connect(':memory:')
        con.execute('CREATE SCHEMA gold')
        con.execute('''
            CREATE TABLE gold.training_hitter_process (
                season INTEGER,
                game_date DATE,
                batter_id BIGINT,
                swing_flag INTEGER,
                batted_ball_flag INTEGER,
                in_zone_flag INTEGER,
                bat_speed DOUBLE,
                swing_length DOUBLE,
                attack_angle DOUBLE,
                pull_air_flag INTEGER,
                squared_up_flag INTEGER,
                chase_flag INTEGER,
                whiff_flag INTEGER
            )
        ''')
        rows = []
        for gdate in dates:
            for pid in player_ids:
                is_slugger = pid <= (len(player_ids) // 2)
                bat_speed = 78.0 + (pid % 5) * 0.4 if is_slugger else 66.0 + (pid % 5) * 0.4
                swing_length = 7.4 if is_slugger else 6.6
                attack_angle = 14.0 if is_slugger else 6.0
                pull_air = 1 if is_slugger else 0
                squared_up = 1 if is_slugger else 0
                chase = 0 if (pid % 3 == 0) else 1
                whiff = 1 if is_slugger else 0
                # Insert 2 pitches per player per date (1 in-zone BBE swing, 1 out-of-zone pitch)
                rows.append((
                    gdate.year, gdate, int(pid), 1, 1, 1,
                    bat_speed, swing_length, attack_angle,
                    pull_air, squared_up, 0, whiff,
                ))
                rows.append((
                    gdate.year, gdate, int(pid), chase, 0, 0,
                    bat_speed if chase else None,
                    swing_length if chase else None,
                    attack_angle if chase else None,
                    None, None, chase, 0 if chase else None,
                ))
        con.executemany(
            'INSERT INTO gold.training_hitter_process VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            rows,
        )
        return con

    @staticmethod
    def _make_three_way_cache(n_players=40):
        class ThreeWayCache:
            def __init__(self):
                self.requested_ranges = []
                self.sources = []

            def get(self, url):
                qs = parse_qs(urlparse(url).query)
                start = date.fromisoformat(qs['startDate'][0])
                end = date.fromisoformat(qs['endDate'][0])
                self.requested_ranges.append((start, end))
                span_days = (end - start).days + 1
                rows = {}
                for pid in range(1, n_players + 1):
                    is_slugger = pid <= (n_players // 2)
                    # Alternate high/low noise on pre-cutoff HR around true slugger (0.08) vs contact (0.01)
                    is_noisy_high = (pid % 2 == 0)
                    # SB true skill is strictly orthogonal to slugger status (pid % 2 == 1 -> fast)
                    is_fast = (pid % 2 == 1)
                    if span_days > 40:
                        # Season window: 200 PA, 180 AB
                        # Sluggers average 16 HR (0.08) with huge +/-8 noise (24 vs 8).
                        # Non-sluggers average 2 HR (0.01) with noise (4 vs 0).
                        if is_slugger:
                            hr_val = 24 if is_noisy_high else 8
                        else:
                            hr_val = 4 if is_noisy_high else 0
                        # SB: exact season signal (20 vs 0), completely uncorrelated with bat_speed
                        sb_val = 20 if is_fast else 0
                        rows[pid] = make_player_row(
                            pid, pa=200, ab=180, h=45, r=24, hr=hr_val, rbi=24, sb=sb_val
                        )
                    elif span_days >= 25:
                        # Recent 30d window: 50 PA, 45 AB (noisy just like season totals)
                        if is_slugger:
                            hr_rec = 6 if is_noisy_high else 2
                        else:
                            hr_rec = 1 if is_noisy_high else 0
                        sb_rec = 0
                        rows[pid] = make_player_row(
                            pid, pa=50, ab=45, h=11, r=6, hr=hr_rec, rbi=6, sb=sb_rec
                        )
                    else:
                        # Future 7d window: 25 PA, 22 AB
                        # True HR rate: sluggers hit 2 HR in 25 PA (0.08), non-sluggers hit 0 HR (0.00)
                        hr_fut = 2 if is_slugger else 0
                        # True SB rate: fast players steal 3 in 25 PA, slow players steal 0
                        sb_fut = 3 if is_fast else 0
                        rows[pid] = make_player_row(
                            pid, pa=25, ab=22, h=6, r=3, hr=hr_fut, rbi=3, sb=sb_fut
                        )
                return make_stats_payload(rows)

        return ThreeWayCache()

    def test_fit_conditional_eb_priors_clamps_predictions_and_handles_degenerate_residuals(self):
        rng = np.random.default_rng(123)
        n_players = 60
        season_stats = {}
        feat_rows = []
        for pid in range(1, n_players + 1):
            bat_speed = 65.0 + 16.0 * (pid / n_players)
            pull_air = 0.05 + 0.35 * (pid / n_players)
            # Inject an extreme feature outlier to test [p05, p95] clamping
            if pid == n_players:
                bat_speed = 110.0
                pull_air = 0.99
            elif pid == 1:
                bat_speed = 40.0
                pull_air = 0.0
            true_hr = max(0.005, 0.005 + 0.06 * (pid / n_players))
            pa = 300
            ab = 270
            hr = int(rng.poisson(pa * true_hr))
            season_stats[pid] = make_player_row(
                pid, pa=pa, ab=ab,
                h=int(rng.binomial(ab, 0.25)),
                r=int(rng.poisson(pa * 0.12)),
                hr=hr,
                rbi=int(rng.poisson(pa * 0.12)),
                sb=int(rng.poisson(pa * 0.02)),
            )
            feat_rows.append({
                'batter_id': pid,
                'avg_bat_speed': bat_speed,
                'avg_swing_length': 7.0 + 0.01 * pid,
                'avg_attack_angle': 10.0,  # constant column mixed with varying columns
                'pull_air_rate': pull_air,
                'squared_up_rate': 0.20 + 0.002 * pid,
                'chase_rate': 0.30,
                'whiff_rate': 0.22,
            })

        hitter_features = pd.DataFrame(feat_rows)
        league = league_rates(season_stats)
        cond_priors = fit_conditional_eb_priors(season_stats, {}, league, hitter_features)

        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            entry = cond_priors[key]
            self.assertTrue(entry['conditional_available'])
            self.assertIn(entry['alpha'], CONDITIONAL_RIDGE_ALPHAS)
            self.assertTrue(math.isfinite(entry['prior_n']))
            self.assertGreaterEqual(entry['prior_n'], MIN_PRIOR_N)
            self.assertLessEqual(entry['prior_n'], MAX_PRIOR_N)
            self.assertNotIn('avg_attack_angle', entry['feature_columns'])

            denom = 'ab' if key == 'h' else 'pa'
            emp_rates = [row[key] / row[denom] for row in season_stats.values() if row[denom] >= 20]
            p05, p95 = np.percentile(emp_rates, [5.0, 95.0])
            self.assertEqual(len(entry['player_priors']), n_players)
            for mu_hat in entry['player_priors'].values():
                self.assertTrue(math.isfinite(mu_hat))
                self.assertGreaterEqual(mu_hat, p05 - 1e-12)
                self.assertLessEqual(mu_hat, p95 + 1e-12)

        # Slugger outlier must have higher predicted HR prior than low-bat-speed outlier.
        self.assertGreater(cond_priors['hr']['player_priors'][n_players], cond_priors['hr']['player_priors'][1])

        # Degenerate Case 1: All features are constant -> safe fallback with finite clamped prior_n.
        const_features = pd.DataFrame([
            {'batter_id': pid, 'avg_bat_speed': 72.0, 'pull_air_rate': 0.20}
            for pid in range(1, n_players + 1)
        ])
        const_priors = fit_conditional_eb_priors(season_stats, {}, league, const_features)
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertFalse(const_priors[key]['conditional_available'])
            self.assertGreaterEqual(const_priors[key]['prior_n'], MIN_PRIOR_N)
            self.assertLessEqual(const_priors[key]['prior_n'], MAX_PRIOR_N)

        # Degenerate Case 2: Underdispersed residuals (identical rates across players) -> clamped prior_n.
        underdispersed = {
            pid: make_player_row(pid, pa=200, ab=180, h=45, r=24, hr=6, rbi=24, sb=4)
            for pid in range(1, n_players + 1)
        }
        under_priors = fit_conditional_eb_priors(
            underdispersed, {}, league_rates(underdispersed), hitter_features
        )
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertTrue(math.isfinite(under_priors[key]['prior_n']))
            self.assertGreaterEqual(under_priors[key]['prior_n'], MIN_PRIOR_N)
            self.assertLessEqual(under_priors[key]['prior_n'], MAX_PRIOR_N)
            self.assertEqual(under_priors[key]['between_player_var'], 0.0)

    def test_three_way_validation_gate_adopts_conditional_only_when_strictly_better(self):
        cutoff = date(2026, 9, 22)
        player_ids = list(range(1, 41))
        con = self._build_synthetic_hitter_process_db(
            player_ids,
            dates=[date(2026, 5, 15), date(2026, 7, 10), date(2026, 8, 1)],
        )
        try:
            cache = self._make_three_way_cache(n_players=40)
            eb_config = select_hitter_eb_weights_chronologically(
                cache, cutoff, validation_offsets=(63, 49), con=con
            )

            # HR tracks bat_speed / pull_air_rate strongly -> eb_conditional must win strictly.
            self.assertEqual(eb_config['hr']['selected_method'], 'eb_conditional')
            self.assertTrue(eb_config['hr']['adopted_eb'])
            self.assertIsNotNone(eb_config['hr']['validation_eb_conditional_mae'])
            self.assertLess(
                eb_config['hr']['validation_eb_conditional_mae'],
                eb_config['hr']['validation_eb_league_mae'] - 1e-12,
            )
            self.assertLess(
                eb_config['hr']['validation_eb_conditional_mae'],
                eb_config['hr']['validation_season_mae'] - 1e-12,
            )

            # SB is uncorrelated with Bat Tracking -> eb_conditional must be rejected.
            self.assertNotEqual(eb_config['sb']['selected_method'], 'eb_conditional')
            self.assertIn(eb_config['sb']['selected_method'], ('eb_league', 'naive_season'))

            # pace_rates uses player_prior_mu when selected_method == 'eb_conditional'
            # and preserves 3-arg / 4-arg backward compatibility.
            slugger_season = make_player_row(1, pa=200, ab=180, h=45, r=24, hr=8, rbi=24, sb=20)
            slugger_recent = make_player_row(1, pa=50, ab=45, h=11, r=6, hr=4, rbi=6, sb=0)
            sample_league = {'r': 0.12, 'hr': 0.045, 'rbi': 0.12, 'sb': 0.05, 'h': 0.25, 'ab': 0.90}
            cond_rates = pace_rates(
                slugger_season, slugger_recent, sample_league,
                priors=eb_config, player_prior_mu={'hr': 0.085},
            )
            league_only_cfg = {
                **eb_config,
                'hr': {**eb_config['hr'], 'selected_method': 'eb_league'},
            }
            league_rates_out = pace_rates(
                slugger_season, slugger_recent, sample_league, priors=league_only_cfg
            )
            self.assertGreater(cond_rates['hr'], league_rates_out['hr'])
        finally:
            con.close()

    def test_validate_rates_records_three_way_metrics_and_preserves_legacy_keys(self):
        cutoff = date(2026, 9, 22)
        player_ids = list(range(1, 41))
        con = self._build_synthetic_hitter_process_db(
            player_ids,
            dates=[date(2026, 5, 15), date(2026, 7, 10), date(2026, 8, 15), date(2026, 9, 10)],
        )
        try:
            cache = self._make_three_way_cache(n_players=40)
            eb_config = select_hitter_eb_weights_chronologically(
                cache, cutoff, validation_offsets=(63, 49), con=con
            )
            evaluation = validate_rates(cache, cutoff, eb_config=eb_config, con=con)
            by_metric = {row['metric']: row for row in evaluation}

            legacy_keys = (
                'metric', 'player_weeks', 'smoothed_mae', 'season_mae', 'prior_n',
                'recent_weight', 'adopted_eb', 'validation_windows', 'windows', 'scope',
            )
            new_keys = (
                'eb_league_mae', 'eb_conditional_mae', 'selected_method',
                'mae_delta_selected_minus_season', 'conditional_prior_n', 'conditional_alpha',
            )
            for metric in ('R', 'HR', 'RBI', 'SB', 'H'):
                row = by_metric[metric]
                for col in legacy_keys + new_keys:
                    self.assertIn(col, row, f'Missing key {col} for {metric}')
                self.assertAlmostEqual(
                    row['mae_delta_selected_minus_season'],
                    row['smoothed_mae'] - row['season_mae'],
                    places=12,
                )

            hr_row = by_metric['HR']
            self.assertEqual(hr_row['selected_method'], 'eb_conditional')
            self.assertTrue(hr_row['adopted_eb'])
            self.assertAlmostEqual(hr_row['smoothed_mae'], hr_row['eb_conditional_mae'], places=12)
            self.assertLess(hr_row['eb_conditional_mae'], hr_row['eb_league_mae'])
            self.assertLess(hr_row['eb_conditional_mae'], hr_row['season_mae'])
            self.assertIn(hr_row['conditional_alpha'], CONDITIONAL_RIDGE_ALPHAS)
            self.assertIsNotNone(hr_row['conditional_prior_n'])
        finally:
            con.close()

    def test_offline_mode_missing_process_artifacts_and_validation_cache_fails_safe(self):
        cutoff = date(2026, 9, 22)
        season_stats = {
            pid: make_player_row(
                pid, pa=200, ab=180, h=42 + (pid % 10), r=22 + (pid % 8),
                hr=4 + (pid % 6), rbi=20 + (pid % 9), sb=pid % 5,
            )
            for pid in range(1, 21)
        }
        recent_stats = {
            pid: make_player_row(pid, pa=50, ab=45, h=10, r=5, hr=1, rbi=5, sb=0)
            for pid in range(1, 21)
        }
        league = league_rates(season_stats)

        with tempfile.TemporaryDirectory() as tmpdir:
            artifacts = _load_optional_hitter_process_artifacts(Path(tmpdir))
            self.assertIsNone(artifacts)

        class OfflineMissingValidationCache:
            def __init__(self):
                self.sources = [
                    {'url': 'https://statsapi.mlb.com/base', 'fetched_at_utc': '2026-09-22T00:00:00Z', 'sha256': 'base'}
                ]
                self.calls = 0

            def get(self, url):
                self.calls += 1
                if self.calls == 1:
                    self.sources.append(
                        {'url': url, 'fetched_at_utc': '2026-09-22T00:00:00Z', 'sha256': 'partial'}
                    )
                    return make_stats_payload(season_stats)
                raise FileNotFoundError(f'Missing offline validation cache: {url}')

        cache = OfflineMissingValidationCache()
        with mock.patch('src.build_fantasy_hitters.fetch_json', side_effect=AssertionError('Network call forbidden in offline mode')):
            eb_priors, eb_selection, validation_windows, val_sources = resolve_hitter_eb_priors(
                season_stats, recent_stats, league, cache, cutoff,
                offline=True, evaluate=False, con=None, hitter_artifacts=None,
            )

        self.assertIsNone(eb_selection)
        self.assertEqual(validation_windows, '')
        self.assertEqual(val_sources, [])
        self.assertEqual(len(cache.sources), 1)
        self.assertEqual(cache.sources[0]['url'], 'https://statsapi.mlb.com/base')
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            self.assertFalse(eb_priors[key]['adopted_eb'])
            self.assertEqual(eb_priors[key]['selected_method'], 'naive_season')
            self.assertEqual(eb_priors[key]['recent_weight'], 0.0)

        sample_season = season_stats[1]
        sample_recent = recent_stats[1]
        rates = pace_rates(sample_season, sample_recent, league, priors=eb_priors)
        for key in ('r', 'hr', 'rbi', 'sb', 'h', 'ab'):
            denom = 'ab' if key == 'h' else 'pa'
            self.assertAlmostEqual(rates[key], sample_season[key] / sample_season[denom])


if __name__=='__main__':unittest.main()

