// Season-level draft board built only from reviewed pitch_summary and model_leaderboard rows.
// It ranks pitching skill and flags year-over-year change; it is not a fantasy-points projection.

export const DRAFT_RULES = Object.freeze({
  minimumPitches: 500,            // latest-season pitches needed to be ranked
  starterBattersFaced: 350,       // estimated batters faced for "starter volume"
  priorMinimumSwings: 150,        // both seasons, to compare whiff rate
  priorMinimumFastballs: 150,     // both seasons, to compare fastball velocity
  whiffChangePp: 3,
  velocityChangeMph: 1,
  stuffGapPp: 2,                  // |observed - model-expected| whiff, fixed test window
  newPitchUsage: 0.08,
  newPitchPriorUsage: 0.02,
  newPitchPriorMinimumPitches: 300,
  weights: Object.freeze({ whiff: 0.4, hardHit: 0.25, chase: 0.2, zone: 0.15 }),
});

const number = (value) => Number(value) || 0;
const rate = (numerator, denominator) => (denominator > 0 ? numerator / denominator : null);

function emptySeason() {
  return { pitches: 0, battersFaced: 0, inZone: 0, swings: 0, whiffs: 0, chases: 0, bbe: 0, hard: 0,
    fastballs: new Map(), mix: new Map(), team: null, teamDate: '' };
}

function seasonProfiles(pitchRows) {
  const pitchers = new Map();
  for (const row of pitchRows) {
    const id = String(row.pitcher_id);
    const pitcher = pitchers.get(id) ?? { id: row.pitcher_id, name: row.pitcher_name || `Pitcher ${id}`,
      throws: row.pitcher_throws || null, seasons: new Map() };
    const year = Number(row.season);
    const season = pitcher.seasons.get(year) ?? emptySeason();
    const pitches = number(row.pitch_count);
    season.pitches += pitches;
    if (row.count_state === 'First Pitch') season.battersFaced += pitches;
    season.inZone += number(row.in_zone_count);
    season.swings += number(row.swing_count);
    season.whiffs += number(row.whiff_count);
    season.chases += number(row.chase_count);
    season.bbe += number(row.measured_batted_ball_count ?? row.batted_ball_count);
    season.hard += number(row.hard_hit_count);
    const pitchName = row.pitch_name || 'Unknown';
    if (row.pitch_family === 'Fastball') {
      const fastball = season.fastballs.get(pitchName) ?? { count: 0, veloTotal: 0 };
      fastball.count += pitches;
      fastball.veloTotal += number(row.velocity_total);
      season.fastballs.set(pitchName, fastball);
    }
    season.mix.set(pitchName, (season.mix.get(pitchName) ?? 0) + pitches);
    const lastDate = String(row.last_game_date ?? '');
    if (row.pitcher_team && lastDate >= season.teamDate) { season.team = row.pitcher_team; season.teamDate = lastDate; }
    pitcher.seasons.set(year, season);
    pitchers.set(id, pitcher);
  }
  return [...pitchers.values()];
}

// Velocity is compared on one named pitch (the most-thrown fastball), so a new cutter or sinker
// does not masquerade as a velocity change.
function primaryFastball(season) {
  const [name] = [...season.fastballs.entries()].sort((left, right) => right[1].count - left[1].count)[0] ?? [];
  return name ?? null;
}

function fastballOf(season, name) {
  const fastball = season?.fastballs.get(name);
  return fastball ? { count: fastball.count, velocity: rate(fastball.veloTotal, fastball.count) } : { count: 0, velocity: null };
}

function seasonStats(season) {
  if (!season) return null;
  return {
    pitches: season.pitches,
    swings: season.swings,
    whiffRate: rate(season.whiffs, season.swings),
    chaseRate: rate(season.chases, season.pitches - season.inZone),
    zoneRate: rate(season.inZone, season.pitches),
    hardHitRate: rate(season.hard, season.bbe),
  };
}

function newPitches(current, prior) {
  if (!prior || prior.pitches < DRAFT_RULES.newPitchPriorMinimumPitches) return [];
  return [...current.mix.entries()]
    .filter(([name, count]) => count / current.pitches >= DRAFT_RULES.newPitchUsage
      && (prior.mix.get(name) ?? 0) / prior.pitches < DRAFT_RULES.newPitchPriorUsage)
    .sort((left, right) => right[1] - left[1])
    .map(([name]) => name);
}

// Whiff model rows match by pitcher_id when present; legacy snapshots without pitcher_id fall back to name/team.
function whiffModelLookup(leaderboardRows, ambiguousNames) {
  const byId = new Map();
  const byName = new Map();
  for (const row of leaderboardRows) {
    if (row.target_key !== 'whiff' || row.entity_type !== 'Pitcher') continue;
    if (row.pitcher_id != null && row.pitcher_id !== '') {
      byId.set(String(row.pitcher_id), row);
      continue;
    }
    const list = byName.get(row.entity_label) ?? [];
    list.push(row);
    byName.set(row.entity_label, list);
  }
  return (id, name, team) => {
    if (id != null && id !== '') {
      const matched = byId.get(String(id));
      if (matched) return matched;
    }
    const candidates = byName.get(name) ?? [];
    if (ambiguousNames.has(name)) return candidates.find((row) => row.team === team) ?? null;
    return candidates.length === 1 ? candidates[0] : candidates.find((row) => row.team === team) ?? null;
  };
}

// Mid-rank percentile in [0, 1]; null values sit at the median.
function percentiles(values, higherIsBetter) {
  const known = values.filter((value) => value !== null).sort((a, b) => a - b);
  return values.map((value) => {
    if (value === null || known.length === 0) return 0.5;
    let below = 0; let equal = 0;
    for (const other of known) { if (other < value) below += 1; else if (other === value) equal += 1; }
    const score = (below + equal / 2) / known.length;
    return higherIsBetter ? score : 1 - score;
  });
}

function signalsFor(row) {
  const signals = [];
  const add = (key, direction) => signals.push({ key, direction });
  if (row.velocity_change_mph !== null) {
    if (row.velocity_change_mph >= DRAFT_RULES.velocityChangeMph) add('velo_up', 'up');
    else if (row.velocity_change_mph <= -DRAFT_RULES.velocityChangeMph) add('velo_down', 'down');
  }
  if (row.whiff_change_pp !== null) {
    if (row.whiff_change_pp >= DRAFT_RULES.whiffChangePp) add('whiff_up', 'up');
    else if (row.whiff_change_pp <= -DRAFT_RULES.whiffChangePp) add('whiff_down', 'down');
  }
  if (row.whiff_gap_pp !== null) {
    if (row.whiff_gap_pp <= -DRAFT_RULES.stuffGapPp) add('stuff_ahead', 'up');
    else if (row.whiff_gap_pp >= DRAFT_RULES.stuffGapPp) add('results_ahead', 'down');
  }
  if (row.new_pitches.length) add('new_pitch', 'up');
  return signals;
}

function leanFor(signals) {
  const ups = signals.filter((signal) => signal.direction === 'up').length;
  const downs = signals.length - ups;
  if (ups >= 2 && downs === 0) return 'breakout';
  if (downs >= 2 && ups === 0) return 'regression';
  if (ups && downs) return 'mixed';
  return 'steady';
}

export function buildDraftBoard({ pitchRows = [], leaderboardRows = [] } = {}) {
  const profiles = seasonProfiles(pitchRows);
  const seasons = [...new Set(profiles.flatMap((pitcher) => [...pitcher.seasons.keys()]))].filter(Number.isFinite);
  if (!seasons.length) return { season: null, priorSeason: null, rows: [], counts: { qualified: 0, breakout: 0, regression: 0, mixed: 0, velocityGainers: 0 } };
  const season = Math.max(...seasons);
  const priorSeason = season - 1;

  const nameIds = new Map();
  for (const pitcher of profiles) nameIds.set(pitcher.name, (nameIds.get(pitcher.name) ?? 0) + 1);
  const ambiguousNames = new Set([...nameIds].filter(([, count]) => count > 1).map(([name]) => name));
  const modelFor = whiffModelLookup(leaderboardRows, ambiguousNames);

  const rows = [];
  for (const pitcher of profiles) {
    const currentSeason = pitcher.seasons.get(season);
    if (!currentSeason || currentSeason.pitches < DRAFT_RULES.minimumPitches) continue;
    const priorRaw = pitcher.seasons.get(priorSeason);
    const current = seasonStats(currentSeason);
    const prior = seasonStats(priorRaw);
    const canCompareWhiff = prior && prior.swings >= DRAFT_RULES.priorMinimumSwings
      && current.swings >= DRAFT_RULES.priorMinimumSwings;
    const fastballName = primaryFastball(currentSeason);
    const currentFastball = fastballOf(currentSeason, fastballName);
    const priorFastball = fastballOf(priorRaw, fastballName);
    const canCompareVelocity = priorFastball.count >= DRAFT_RULES.priorMinimumFastballs
      && currentFastball.count >= DRAFT_RULES.priorMinimumFastballs;
    const model = modelFor(pitcher.id, pitcher.name, currentSeason.team);
    const row = {
      pitcher_id: pitcher.id,
      pitcher_name: pitcher.name,
      pitcher_team: currentSeason.team,
      pitcher_throws: pitcher.throws,
      pitches: currentSeason.pitches,
      batters_faced: currentSeason.battersFaced,
      role: currentSeason.battersFaced >= DRAFT_RULES.starterBattersFaced ? 'starter' : 'reliever',
      whiff_rate: current.whiffRate,
      chase_rate: current.chaseRate,
      zone_rate: current.zoneRate,
      hard_hit_rate: current.hardHitRate,
      fastball_pitch: fastballName,
      fastball_velocity: currentFastball.velocity,
      whiff_change_pp: canCompareWhiff ? (current.whiffRate - prior.whiffRate) * 100 : null,
      velocity_change_mph: canCompareVelocity ? currentFastball.velocity - priorFastball.velocity : null,
      expected_whiff_rate: model ? Number(model.predicted_rate) : null,
      whiff_gap_pp: model ? Number(model.actual_minus_expected_pp) : null,
      model_window: model ? `${model.first_game_date} – ${model.last_game_date}` : null,
      new_pitches: newPitches(currentSeason, priorRaw),
    };
    row.signals = signalsFor(row);
    row.lean = leanFor(row.signals);
    rows.push(row);
  }

  // Starters and relievers are scored and ranked against their own role: relievers post higher
  // whiff rates in short stints, so one shared percentile would bury every starter.
  const { weights } = DRAFT_RULES;
  for (const role of ['starter', 'reliever']) {
    const group = rows.filter((row) => row.role === role);
    const whiff = percentiles(group.map((row) => row.whiff_rate), true);
    const hard = percentiles(group.map((row) => row.hard_hit_rate), false);
    const chase = percentiles(group.map((row) => row.chase_rate), true);
    const zone = percentiles(group.map((row) => row.zone_rate), true);
    group.forEach((row, index) => {
      const score = weights.whiff * whiff[index] + weights.hardHit * hard[index]
        + weights.chase * chase[index] + weights.zone * zone[index];
      row.skill_score = Math.round(score * 1000) / 10;
    });
  }
  rows.sort((left, right) => right.skill_score - left.skill_score
    || right.pitches - left.pitches || String(left.pitcher_name).localeCompare(String(right.pitcher_name)));
  const roleRanks = { starter: 0, reliever: 0 };
  rows.forEach((row) => { roleRanks[row.role] += 1; row.rank = roleRanks[row.role]; });

  const counts = {
    qualified: rows.length,
    breakout: rows.filter((row) => row.lean === 'breakout').length,
    regression: rows.filter((row) => row.lean === 'regression').length,
    mixed: rows.filter((row) => row.lean === 'mixed').length,
    velocityGainers: rows.filter((row) => row.signals.some((signal) => signal.key === 'velo_up')).length,
  };
  return { season, priorSeason, rows, counts };
}

const csvCell = (value) => {
  if (value === null || value === undefined) return '';
  const text = String(value);
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
};
const fixed = (value, digits = 1) => (value === null || value === undefined || !Number.isFinite(Number(value))
  ? null : Number(value).toFixed(digits));

export function draftListCsv(rows) {
  const header = ['rank', 'pitcher', 'team', 'role', 'skill_score', 'whiff_pct', 'whiff_change_pp',
    'fastball_mph', 'velocity_change_mph', 'stuff_gap_pp', 'lean', 'signals'];
  const lines = rows.map((row) => [
    row.rank, row.pitcher_name, row.pitcher_team, row.role, fixed(row.skill_score),
    row.whiff_rate === null ? null : fixed(row.whiff_rate * 100), fixed(row.whiff_change_pp),
    fixed(row.fastball_velocity), fixed(row.velocity_change_mph), fixed(row.whiff_gap_pp),
    row.lean, (row.signals ?? []).map((signal) => signal.key).join(';'),
  ].map(csvCell).join(','));
  return `${[header.join(','), ...lines].join('\n')}\n`;
}
