import test from 'node:test';
import assert from 'node:assert/strict';
import { buildDraftBoard, draftListCsv, DRAFT_RULES } from '../src/content/dashboard/draft-board.js';

// One pitch_summary row; counts default to a neutral profile.
function row(overrides) {
  return {
    season: 2026, pitcher_id: 1, pitcher_name: 'Ace, Al', pitcher_team: 'AAA', pitcher_throws: 'R',
    batter_stand: 'R', pitch_name: '4-Seam Fastball', pitch_family: 'Fastball', count_state: 'Even',
    pitch_count: 0, in_zone_count: 0, swing_count: 0, whiff_count: 0, chase_count: 0,
    batted_ball_count: 0, measured_batted_ball_count: 0, hard_hit_count: 0, velocity_total: 0,
    first_game_date: '2026-04-01', last_game_date: '2026-09-20', ...overrides,
  };
}

// A pitcher-season: fastballs + sliders, plus a "First Pitch" row that sets batters faced.
function season(id, name, year, { fastballs = 400, velo = 95, sliders = 300, swings = 300, whiffs = 75,
  outOfZone = 300, chases = 90, bbe = 100, hard = 35, battersFaced = 200, team = 'AAA', lastDate } = {}) {
  const pitches = fastballs + sliders;
  const inZone = pitches - outOfZone;
  const last = lastDate ?? `${year}-09-20`;
  const base = { season: year, pitcher_id: id, pitcher_name: name, pitcher_team: team,
    first_game_date: `${year}-04-01`, last_game_date: last };
  return [
    row({ ...base, pitch_name: '4-Seam Fastball', pitch_family: 'Fastball', pitch_count: fastballs,
      in_zone_count: Math.round(inZone * fastballs / pitches), swing_count: Math.round(swings / 2),
      whiff_count: Math.round(whiffs / 2), chase_count: Math.round(chases / 2),
      measured_batted_ball_count: Math.round(bbe / 2), batted_ball_count: Math.round(bbe / 2),
      hard_hit_count: Math.round(hard / 2), velocity_total: fastballs * velo }),
    row({ ...base, pitch_name: 'Slider', pitch_family: 'Breaking', pitch_count: sliders,
      in_zone_count: inZone - Math.round(inZone * fastballs / pitches), swing_count: swings - Math.round(swings / 2),
      whiff_count: whiffs - Math.round(whiffs / 2), chase_count: chases - Math.round(chases / 2),
      measured_batted_ball_count: bbe - Math.round(bbe / 2), batted_ball_count: bbe - Math.round(bbe / 2),
      hard_hit_count: hard - Math.round(hard / 2), velocity_total: sliders * 85 }),
    row({ ...base, pitch_name: '4-Seam Fastball', pitch_family: 'Fastball', count_state: 'First Pitch',
      pitch_count: battersFaced, in_zone_count: battersFaced, velocity_total: battersFaced * velo }),
  ];
}

const whiffModel = (name, team, observed, predicted, sample = 300) => ({ target_key: 'whiff', entity_type: 'Pitcher',
  entity_label: name, team, sample_size: sample, observed_rate: observed, predicted_rate: predicted,
  actual_minus_expected_pp: (observed - predicted) * 100, first_game_date: '2026-06-13', last_game_date: '2026-09-03' });

test('aggregates a season profile, estimates batters faced from first pitches, and excludes small samples', () => {
  const pitchRows = [
    ...season(1, 'Ace, Al', 2026, { battersFaced: 500 }),
    ...season(2, 'Tiny, Tim', 2026, { fastballs: 100, sliders: 100 }),
  ];
  const board = buildDraftBoard({ pitchRows });
  assert.equal(board.season, 2026);
  assert.equal(board.priorSeason, 2025);
  assert.equal(board.rows.length, 1, 'a pitcher under the pitch minimum is not ranked');
  const ace = board.rows[0];
  assert.equal(ace.pitches, 700 + 500);
  assert.equal(ace.batters_faced, 500);
  assert.equal(ace.role, 'starter');
  assert.equal(ace.whiff_rate, 75 / 300);
  assert.equal(ace.chase_rate, 90 / 300);
  assert.equal(ace.hard_hit_rate, 35 / 100);
  assert.equal(ace.fastball_velocity, 95);
  assert.equal(ace.whiff_change_pp, null, 'no prior season means no year-over-year change');
  assert.deepEqual(ace.signals, []);
  assert.equal(ace.lean, 'steady');
});

test('flags velocity, whiff, and stuff-versus-results changes and classifies the lean', () => {
  const pitchRows = [
    ...season(1, 'Riser, Ray', 2025, { velo: 94, whiffs: 60 }),
    ...season(1, 'Riser, Ray', 2026, { velo: 95.4, whiffs: 75 }),
    ...season(2, 'Fader, Fay', 2025, { velo: 96, whiffs: 90 }),
    ...season(2, 'Fader, Fay', 2026, { velo: 94.5, whiffs: 75 }),
  ];
  const leaderboardRows = [
    whiffModel('Riser, Ray', 'AAA', 0.24, 0.28),
    whiffModel('Fader, Fay', 'AAA', 0.27, 0.24),
  ];
  const board = buildDraftBoard({ pitchRows, leaderboardRows });
  const riser = board.rows.find(r => r.pitcher_id === 1);
  const fader = board.rows.find(r => r.pitcher_id === 2);

  assert.ok(Math.abs(riser.velocity_change_mph - 1.4) < 1e-9);
  assert.ok(Math.abs(riser.whiff_change_pp - 5) < 1e-9);
  assert.ok(Math.abs(riser.whiff_gap_pp - -4) < 1e-9);
  assert.deepEqual(riser.signals.map(s => s.key).sort(), ['stuff_ahead', 'velo_up', 'whiff_up']);
  assert.equal(riser.lean, 'breakout');

  assert.deepEqual(fader.signals.map(s => s.key).sort(), ['results_ahead', 'velo_down', 'whiff_down']);
  assert.equal(fader.lean, 'regression');
  assert.equal(board.counts.breakout, 1);
  assert.equal(board.counts.regression, 1);
});

test('mixed and single signals do not become breakout or regression calls', () => {
  const pitchRows = [
    ...season(1, 'Mixed, Max', 2025, { velo: 94, whiffs: 75 }),
    ...season(1, 'Mixed, Max', 2026, { velo: 95.5, whiffs: 60 }),
    ...season(2, 'Single, Sam', 2025, { velo: 94 }),
    ...season(2, 'Single, Sam', 2026, { velo: 95.5 }),
  ];
  const board = buildDraftBoard({ pitchRows });
  assert.equal(board.rows.find(r => r.pitcher_id === 1).lean, 'mixed');
  assert.equal(board.rows.find(r => r.pitcher_id === 2).lean, 'steady');
});

test('changes below thresholds or on thin prior samples are not signals', () => {
  const pitchRows = [
    ...season(1, 'Calm, Cal', 2025, { velo: 95, whiffs: 70 }),
    ...season(1, 'Calm, Cal', 2026, { velo: 95.9, whiffs: 75 }),
    // Prior season too small to compare: 100 swings, 100 fastballs.
    ...season(2, 'Rookie, Ron', 2025, { fastballs: 100, sliders: 100, battersFaced: 20, swings: 100, whiffs: 10, outOfZone: 100, chases: 20, bbe: 30, hard: 10 }),
    ...season(2, 'Rookie, Ron', 2026, { velo: 99, whiffs: 90 }),
  ];
  const board = buildDraftBoard({ pitchRows });
  assert.deepEqual(board.rows.find(r => r.pitcher_id === 1).signals, []);
  const rookie = board.rows.find(r => r.pitcher_id === 2);
  assert.equal(rookie.whiff_change_pp, null);
  assert.equal(rookie.velocity_change_mph, null);
  assert.deepEqual(rookie.signals, []);
});

test('detects a new pitch only when it was absent or rare in a real prior sample', () => {
  const prior = season(1, 'Learner, Lou', 2025);
  const current = [...season(1, 'Learner, Lou', 2026),
    row({ pitcher_id: 1, pitcher_name: 'Learner, Lou', pitch_name: 'Sweeper', pitch_family: 'Breaking', pitch_count: 120 })];
  const board = buildDraftBoard({ pitchRows: [...prior, ...current] });
  const lou = board.rows[0];
  assert.deepEqual(lou.new_pitches, ['Sweeper']);
  assert.ok(lou.signals.some(s => s.key === 'new_pitch'));
});

test('skill score ranks better whiff, chase, zone, and contact suppression higher', () => {
  const pitchRows = [
    ...season(1, 'Good, Gus', 2026, { whiffs: 100, chases: 110, outOfZone: 280, hard: 25 }),
    ...season(2, 'Mid, Mo', 2026),
    ...season(3, 'Weak, Wes', 2026, { whiffs: 50, chases: 60, outOfZone: 340, hard: 50 }),
  ];
  const board = buildDraftBoard({ pitchRows });
  assert.deepEqual(board.rows.map(r => r.pitcher_name), ['Good, Gus', 'Mid, Mo', 'Weak, Wes']);
  assert.deepEqual(board.rows.map(r => r.rank), [1, 2, 3]);
  assert.ok(board.rows[0].skill_score > board.rows[1].skill_score);
  assert.ok(board.rows.every(r => r.skill_score >= 0 && r.skill_score <= 100));
  const weightTotal = Object.values(DRAFT_RULES.weights).reduce((sum, value) => sum + value, 0);
  assert.ok(Math.abs(weightTotal - 1) < 1e-9);
});

test('uses the latest team and joins the model only when the name is unambiguous', () => {
  const pitchRows = [
    ...season(1, 'Traded, Ty', 2026, { team: 'AAA', lastDate: '2026-07-01' }),
    ...season(1, 'Traded, Ty', 2026, { team: 'BBB', lastDate: '2026-09-20', battersFaced: 10 }),
    ...season(2, 'Twin, Tom', 2026, { team: 'CCC' }),
    ...season(3, 'Twin, Tom', 2026, { team: 'DDD' }),
  ];
  const leaderboardRows = [whiffModel('Traded, Ty', 'BBB', 0.2, 0.25), whiffModel('Twin, Tom', 'DDD', 0.2, 0.25)];
  const board = buildDraftBoard({ pitchRows, leaderboardRows });
  assert.equal(board.rows.find(r => r.pitcher_id === 1).pitcher_team, 'BBB');
  assert.ok(Math.abs(board.rows.find(r => r.pitcher_id === 1).whiff_gap_pp - -5) < 1e-9);
  assert.equal(board.rows.find(r => r.pitcher_id === 2).whiff_gap_pp, null, 'same name, other team: no join');
  assert.ok(Math.abs(board.rows.find(r => r.pitcher_id === 3).whiff_gap_pp - -5) < 1e-9);
});

test('empty input yields an empty board rather than throwing', () => {
  const board = buildDraftBoard({ pitchRows: [] });
  assert.deepEqual(board.rows, []);
  assert.equal(board.season, null);
});

test('CSV export escapes names and keeps unknown values blank', () => {
  const csv = draftListCsv([{ rank: 1, pitcher_name: 'Smith, "Big" Joe', pitcher_team: 'AAA', role: 'starter',
    skill_score: 88.25, whiff_rate: 0.3, whiff_change_pp: null, fastball_velocity: 96.1,
    velocity_change_mph: 1.2, whiff_gap_pp: -2.5, lean: 'breakout', signals: [{ key: 'velo_up' }] }]);
  const [header, line] = csv.trim().split('\n');
  assert.match(header, /^rank,pitcher,team,role,skill_score/);
  assert.equal(line, '1,"Smith, ""Big"" Joe",AAA,starter,88.3,30.0,,96.1,1.2,-2.5,breakout,velo_up');
});

test('starters and relievers are ranked within their own role', () => {
  const pitchRows = [
    ...season(1, 'Closer, Cy', 2026, { whiffs: 110, battersFaced: 200 }),
    ...season(2, 'Starter, Stu', 2026, { whiffs: 70, battersFaced: 600 }),
    ...season(3, 'Starter, Sid', 2026, { whiffs: 60, battersFaced: 600 }),
  ];
  const board = buildDraftBoard({ pitchRows });
  const stu = board.rows.find(r => r.pitcher_id === 2);
  const closer = board.rows.find(r => r.pitcher_id === 1);
  assert.equal(stu.role, 'starter');
  assert.equal(stu.rank, 1, 'best starter is #1 among starters despite a reliever with more whiffs');
  assert.equal(closer.role, 'reliever');
  assert.equal(closer.rank, 1);
});

test('velocity compares the primary fastball by name, so adding a slower fastball is not a velocity drop', () => {
  const pitchRows = [
    ...season(1, 'Mixer, Mel', 2025, { velo: 95 }),
    ...season(1, 'Mixer, Mel', 2026, { velo: 95.2 }),
    row({ pitcher_id: 1, pitcher_name: 'Mixer, Mel', pitch_name: 'Sinker', pitch_family: 'Fastball',
      pitch_count: 150, velocity_total: 150 * 90 }),
  ];
  const mel = buildDraftBoard({ pitchRows }).rows[0];
  assert.equal(mel.fastball_pitch, '4-Seam Fastball');
  assert.ok(Math.abs(mel.fastball_velocity - 95.2) < 1e-9);
  assert.ok(Math.abs(mel.velocity_change_mph - 0.2) < 1e-9);
  assert.ok(!mel.signals.some(s => s.key === 'velo_down'));
});

test('joins whiff model by pitcher_id so same-name same-team pitchers do not collide', () => {
  const pitchRows = [
    ...season(805074, 'Marte, Yunior', 2026, { team: 'SEA', whiffs: 90 }),
    ...season(628708, 'Marte, Yunior', 2026, { team: 'SEA', whiffs: 60 }),
    ...season(999999, 'Marte, Yunior', 2026, { team: 'SEA', whiffs: 75 }),
  ];
  const leaderboardRows = [
    { ...whiffModel('Marte, Yunior', 'SEA', 0.30, 0.24), pitcher_id: 805074 },
    { ...whiffModel('Marte, Yunior', 'SEA', 0.20, 0.27), pitcher_id: 628708 },
  ];
  const board = buildDraftBoard({ pitchRows, leaderboardRows });
  const first = board.rows.find(r => r.pitcher_id === 805074);
  const second = board.rows.find(r => r.pitcher_id === 628708);
  const unmatched = board.rows.find(r => r.pitcher_id === 999999);

  assert.equal(first.expected_whiff_rate, 0.24);
  assert.ok(Math.abs(first.whiff_gap_pp - 6) < 1e-9);
  assert.equal(second.expected_whiff_rate, 0.27);
  assert.ok(Math.abs(second.whiff_gap_pp - -7) < 1e-9);
  assert.equal(unmatched.expected_whiff_rate, null);
  assert.equal(unmatched.whiff_gap_pp, null);
});

test('legacy leaderboard rows lacking pitcher_id still fall back to name and team without throwing', () => {
  const pitchRows = [
    ...season(805074, 'Marte, Yunior', 2026, { team: 'SEA' }),
    ...season(628708, 'Marte, Yunior', 2026, { team: 'CIN' }),
  ];
  const leaderboardRows = [
    whiffModel('Marte, Yunior', 'SEA', 0.30, 0.25),
    whiffModel('Marte, Yunior', 'CIN', 0.21, 0.26),
  ];
  const board = buildDraftBoard({ pitchRows, leaderboardRows });
  const sea = board.rows.find(r => r.pitcher_id === 805074);
  const cin = board.rows.find(r => r.pitcher_id === 628708);

  assert.equal(sea.expected_whiff_rate, 0.25);
  assert.ok(Math.abs(sea.whiff_gap_pp - 5) < 1e-9);
  assert.equal(cin.expected_whiff_rate, 0.26);
  assert.ok(Math.abs(cin.whiff_gap_pp - -5) < 1e-9);
});
