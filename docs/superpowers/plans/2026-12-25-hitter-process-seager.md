# Modern Hitter Modeling V2 (`Process+`, SEAGER, Bat Tracking & Conditional Empirical Bayes) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a leak-free, out-of-time validated hitter modeling stack (`Decision+`, `Contact+`, `Power+`, composite `Process+`, and OOPSY-style Conditional Empirical Bayes) on the already-downloaded 2025–2026 Statcast Bat Tracking & spray data, publish compact versioned evidence + audit notebook + Hitters tab editorial visuals, and lock every metric under CI numeric parity.

**Architecture:** Extend `bronze.raw_statcast` (with backward-compatible nullable column guards), `silver.fact_pitch`, and `gold.training_hitter_process` (with strictly pregame-frozen batter rolling windows) while keeping all three pitcher training tables 100% isolated. Train a three-submodel pitch-level hitter module (`src/train_hitter_process_model.py`), wire strictly pre-origin hitter skill features into a 3-way validation-gated Conditional Empirical Bayes ranker in `src/build_fantasy_hitters.py`, execute the full cloud retrain + merge snapshot (`hitter_process_profiles` joined client-side by `batter_id` without mutating `PRESERVED_LIVE_QUERIES`), and ship compact evidence, notebook `05`, and Hitters UI visuals.

**Tech Stack:** Python 3.12 (`.venv/bin/python`), DuckDB, pandas, NumPy, scikit-learn, LightGBM, joblib; Node 22.12+, React/Vite (`dashboard/`).

**Spec:** [`docs/superpowers/specs/2026-12-25-hitter-process-seager-design.md`](../specs/2026-12-25-hitter-process-seager-design.md)

## Global Constraints

- **Runtime & Data:** `.venv/bin/python` (Python 3.12), Node 22.12+; zero new Statcast downloads (use pinned cloud dataset `config/cloud_pinned_2026_09_22.json`, `2025-03-18..2026-09-22`, `1,403,067` pitches).
- **Fixed Chronological Split:** `train_end = 2025-09-28`, `validation_start = 2026-03-25` (through `2026-06-12`), `test_start = 2026-06-13`, `test_end = 2026-09-03`. Never tune, select, calibrate, or fit regression weights on test.
- **DAG & Lineage Contracts:**
  - `run_pipeline.py --mode full --workflow daily` MUST stay 12 canonical modules (`orchestration/scripts/assert_dag_contract.py` unchanged).
  - `run_pipeline.py --mode full --workflow retrain` grows from 15 to 16 steps (`src.train_hitter_process_model` added immediately after `src.train_run_value_model`).
  - Rebuilding DuckDB mints a new `metadata.dataset_version.run_id`; run the full `--workflow retrain` sequence + downstream diagnostics/backtest/causal so every receipt shares one `dataset_run_id` without weakening `src/artifact_lineage.py` or `src/model_release.py`.
- **Protected & Unchanged Files:** `dashboard/protected-runtime.json`, `dashboard/package.json`, `config/observability.json`, `src/observability.py`, `orchestration/scripts/assert_dag_contract.py`, `dashboard/src/content/dashboard/draft-board.js`, `.github/`.
- **Budgets:** `evidence/ds-evaluation/` total `< 500,000` bytes (`hitter_process_summary.json <= 80,000` bytes); `config/dashboard_performance.json` (`snapshot <= 44,000,000`, `built_html <= 47,200,000`, `built_html_gzip <= 3,750,000`, `pitch_summary <= 33,000,000` / `<= 75,000` rows).
- **Snapshot & Copy Rules:** Keep `PRESERVED_LIVE_QUERIES` (`fantasy_hitters`, `starter_forecast_history` 272 rows, `matchup_stream_planner` 426 rows, `hitter_schedule` 142 rows, `hitter_metadata`, `pitch_summary`, `location_density`, `starter_live_monitor`, `starter_forecasts`) 100% verbatim under `--merge-existing-snapshot`. Keep `README.md` 100% English-only (zero CJK characters). Report null/negative results honestly (`pstack-explain-the-number`, `pstack-unslop`).

## Review Focus

1. **Minimal synthetic Parquet fixtures lacking Bat Tracking / spray / wOBA columns:** Existing tests build DuckDB from Parquet files without `bat_speed`, `hc_x`, or `woba_value`; `build_database.py` must add missing columns as nullable `DOUBLE` so Silver/Gold SQL builds cleanly with `NULL`s and all 42 `validate_data.py` checks pass (pinned in Task 1).
2. **Same-pitch post-contact leakage into `Power+` / `HR` or pitcher training tables:** Passing `pull_air_flag`, `spray_angle_batter_rel`, `launch_angle`, `hc_x`, `hc_y`, or `woba_value` into any `Power+` / `HR` feature list or pitcher training table must raise `ValueError` at feature-contract assertion time and fail SQL quality validation (pinned in Tasks 1 & 2).
3. **Zero-variance or tiny-sample batter cohorts in `Decision+` / `Process+` / Conditional EB:** Constant features, `oof_sd == 0`, or underdispersed residuals around $\hat{\mu}_{i,k}$ must clamp cleanly to finite defaults (`100.0` score, `[5th, 95th]` percentile prior bounds, `[MIN_PRIOR_N, MAX_PRIOR_N]`) with zero `NaN`/`Inf` (pinned in Tasks 2 & 3).
4. **Offline / missing-artifact fail-safe in `train_hitter_process_model.py` and `build_fantasy_hitters.py`:** `load_batter_name_map(..., offline=True)` must fall back to `f"Batter {batter_id}"` without network calls, and `build_fantasy_hitters.py --offline` with missing hitter-process `.joblib`s or missing historical validation caches must never hit the network or pollute `cache.sources`, falling back to raw SQL physical features or league-mean EB / naive season rate (pinned in Tasks 2 & 3).
5. **Snapshot merge & missing-profile UI resilience:** `--merge-existing-snapshot` must leave `PRESERVED_LIVE_QUERIES` byte-identical while refreshing `hitter_process_profiles` and `hitter_validation`; selecting a `< 50`-pitch batter absent from `hitter_process_profiles` in `HitterWorkspace.jsx` must render `hitters-detail` without throwing or displaying `NaN` (pinned in Task 6).

---

### Task 1: Bronze/Silver/Gold Hitter Physics SQL & 3 New Leakage Gates

**Files:**
- Modify: `src/build_database.py:111-125`
- Modify: `sql/01_build_silver.sql:168-198`
- Modify: `sql/02_build_gold.sql:820-835`
- Modify: `src/validate_data.py:528-545`
- Modify: `src/train_whiff_model.py:200-214` (imported by `src/train_hard_hit_model.py` and `src/train_run_value_model.py`)
- Test: `tests/test_database_quality.py`

**Interfaces:**
- Consumes: `bronze.raw_statcast`, `silver.fact_game_context`, `silver.fact_pitch`.
- Produces:
  - 16 new columns on `silver.fact_pitch`: `bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`, `hc_x`, `hc_y`, `woba_value`, `woba_denom`, `spray_angle_deg`, `spray_angle_batter_rel`, `pull_air_flag`, `fast_swing_flag`, `squared_up_flag`, `blast_flag`, `home_run_flag`.
  - New Gold table `gold.training_hitter_process` (1 row per pitch, joined with `silver.fact_game_context` + strictly pregame-frozen batter rolling columns: `batter_swings_prior_100`, `batter_bat_speed_prior_100`, `batter_swing_length_prior_100`, `batter_attack_angle_prior_100`, `batter_fast_swing_rate_prior_100`, `batter_contact_rate_prior_100`, `batter_chase_rate_prior_100`, `batter_bbe_prior_100`, `batter_pull_air_rate_prior_100`, `batter_squared_up_rate_prior_100`, `batter_xwoba_prior_100`).
  - 3 new checks in `src/validate_data.py::CHECKS` (total **42 checks**): `pitcher_training_tables_exclude_hitter_tracking_columns`, `hitter_spray_mirroring_valid`, `hitter_pregame_rolling_constant_within_game_and_null_on_first_game`.
  - Updated `src/train_whiff_model.py::FORBIDDEN_LEAKAGE_COLUMNS` containing all 16 new hitter/wOBA columns.

- [ ] **Step 1: Write failing tests in `tests/test_database_quality.py`**

Add tests covering:
1. `test_hitter_physics_columns_and_pregame_rolling_invariants`: builds a synthetic multi-game DuckDB fixture with RHB & LHB batters, pulled & opposite-field batted balls, fast/slow swings, `woba_value`/`woba_denom`, and verifies `spray_angle_batter_rel` mirroring (`stand='R'` vs `'L'`), `pull_air_flag`, `fast_swing_flag`, `squared_up_flag`, `blast_flag`, `home_run_flag`, pregame rolling constancy within `(batter_id, game_pk)` and `NULL`/`0` on each batter's first game, and all **42** `validate_data.CHECKS` passing.
2. `test_minimal_parquet_without_bat_tracking_columns_builds_cleanly` (Review Focus #1): builds DuckDB from a minimal Parquet lacking `bat_speed`, `hc_x`, `hc_y`, `woba_value`, `woba_denom` and asserts build succeeds with `NULL` derived columns and all 42 `CHECKS` pass.
3. `test_pitcher_training_tables_and_forbidden_list_exclude_all_16_hitter_columns` (Review Focus #2): asserts none of the 16 columns appear in `gold.training_pitch_whiff`, `gold.training_pitch_hard_hit`, or `gold.training_pitch_run_value`, and `assert_feature_contract(["pull_air_flag"])` / `assert_feature_contract(["woba_value"])` raises `ValueError`.

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_database_quality -v`
Expected: FAIL on the 3 new tests (`column not found` / `table gold.training_hitter_process does not exist` / check count 39 != 42).

- [ ] **Step 3: Add nullable Bronze column guard in `src/build_database.py:111-125`**

Define `OPTIONAL_HITTER_RAW_COLUMNS = ("bat_speed", "swing_length", "attack_angle", "attack_direction", "swing_path_tilt", "hc_x", "hc_y", "woba_value", "woba_denom")` and execute `ALTER TABLE bronze.raw_statcast ADD COLUMN IF NOT EXISTS {col} DOUBLE` right after `CREATE OR REPLACE TABLE bronze.raw_statcast`.

- [ ] **Step 4: Add Silver hitter physics & full-PA wOBA columns in `sql/01_build_silver.sql`**

Select the 9 `CAST(... AS DOUBLE)` columns in the `cleaned` CTE, and compute the 7 derived columns (`spray_angle_deg`, `spray_angle_batter_rel`, `pull_air_flag`, `fast_swing_flag`, `squared_up_flag`, `blast_flag`, `home_run_flag`) using the exact formulas in Spec §5.1 (wrapping a second CTE `enriched` before final `QUALIFY ROW_NUMBER()...` so `spray_angle_batter_rel`, `pull_air_flag`, `squared_up_flag`, and `blast_flag` never duplicate sub-expressions).

- [ ] **Step 5: Append `gold.training_hitter_process` in `sql/02_build_gold.sql`**

Create `gold.training_hitter_process` joining `silver.fact_pitch` with `silver.fact_game_context` (`game_datetime_utc`, `temperature_f`, `wind_speed_mph`, `elevation_ft`, `roof_type`), computing two strictly pregame-frozen batter rolling CTEs (mirroring the `ROW_NUMBER() ... WHERE batter_game_event_number = 1` pattern in `gold.training_pitch_whiff` & `gold.training_pitch_hard_hit`):
- Swing rolling (`swing_flag = 1`, `ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING` ordered by `effective_game_ts, game_pk, at_bat_number, pitch_number, pitch_id`): `batter_swings_prior_100`, `batter_bat_speed_prior_100`, `batter_swing_length_prior_100`, `batter_attack_angle_prior_100`, `batter_fast_swing_rate_prior_100`, `batter_contact_rate_prior_100`, and out-of-zone chase rolling (`in_zone_flag = 0`): `batter_chase_rate_prior_100`.
- Batted-ball rolling (`batted_ball_flag = 1`, `ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING`): `batter_bbe_prior_100`, `batter_pull_air_rate_prior_100`, `batter_squared_up_rate_prior_100`, `batter_xwoba_prior_100`.
- Verify `gold.pitch_model_features` and the 3 pitcher training tables remain completely untouched in column schema.

- [ ] **Step 6: Add 3 SQL checks in `src/validate_data.py` & update `FORBIDDEN_LEAKAGE_COLUMNS` in `src/train_whiff_model.py`**

Append the 3 checks from Spec §5.1 to `CHECKS` in `src/validate_data.py` (making 42 checks total) and append all 16 new hitter/wOBA columns to `FORBIDDEN_LEAKAGE_COLUMNS` in `src/train_whiff_model.py`.

- [ ] **Step 7: Run tests and blast-radius check**

Run: `.venv/bin/python -m unittest tests.test_database_quality tests.test_whiff_model tests.test_hard_hit_model tests.test_run_value_model -v`
Expected: PASS (all existing + 3 new tests green, proving zero blast-radius breakage on synthetic fixtures or pitcher models).

- [ ] **Step 8: Commit**

```bash
git add src/build_database.py sql/01_build_silver.sql sql/02_build_gold.sql src/validate_data.py src/train_whiff_model.py tests/test_database_quality.py
git commit -m "feat(sql): add silver hitter physics, gold training_hitter_process, and 3 leakage gates"
```

---

### Task 2: Pitch-Level Three-Submodel `Process+` Trainer & 16-Step Retrain Wiring

**Files:**
- Create: `src/train_hitter_process_model.py`
- Modify: `run_pipeline.py:82-95`
- Modify: `src/artifact_lineage.py:19-39`
- Modify: `src/model_release.py:13-85`
- Test: `tests/test_hitter_process_model.py` (Create)
- Modify: `tests/test_run_pipeline.py:49-92`

**Interfaces:**
- Consumes: `gold.training_hitter_process` (Task 1), `src/model_stats.py` (`Float64NumericTransformer`, `LightGBMFramePreprocessor`, `cluster_bootstrap_metric_diff`, `select_champion_with_parsimony`), `src/train_whiff_model.py` (`make_time_split`, `limit_rows`), `src/build_fantasy_hitters.py` (`stats_url`, `official_stats`).
- Produces:
  - `src/train_hitter_process_model.py`:
    - `POWER_FORBIDDEN_SAME_PITCH_COLUMNS: frozenset[str]` (`launch_angle`, `launch_speed`, `hc_x`, `hc_y`, `spray_angle_deg`, `spray_angle_batter_rel`, `pull_air_flag`, `squared_up_flag`, `blast_flag`, `estimated_woba`, `home_run_flag`, `woba_value`, `woba_denom`, `delta_run_exp`, `plate_appearance_event`, `pitch_description`)
    - `assert_power_feature_contract(columns: list[str]) -> None`
    - `load_batter_name_map(outputs_dir: Path, season: int, cutoff: date, offline: bool = False) -> dict[int, str]`
    - `compute_hitter_process_features_as_of(con: duckdb.DuckDBPyConnection, cutoff_date: date | str, artifacts: dict | None = None, *, season: int | None = None) -> pd.DataFrame` (returns 1 row per `batter_id` strictly from `game_date <= cutoff_date` with `batter_id`, `pitches`, `swings`, `bbe`, `avg_bat_speed`, `avg_swing_length`, `avg_attack_angle`, `pull_air_rate`, `squared_up_rate`, `chase_rate`, `whiff_rate`, plus `decision_plus`, `contact_plus`, `power_plus`, `process_plus`, `selective_aggression`, `bad_chase_rate` when `artifacts` is provided and valid)
    - `train_hitter_process(config_path: str, *, max_rows_per_split: int | None = None, n_boot: int = 300, offline: bool = False) -> dict[str, Any]`
    - CLI: `.venv/bin/python -m src.train_hitter_process_model --config ... [--max-rows-per-split N] [--n-boot N] [--offline]` (wrapped in `run_versioned("train_hitter_process_model", main)`)
    - Output artifacts:
      - `outputs/models/hitter_process_manifest.json`
      - `outputs/models/hitter_decision_models.joblib` (bundle of `swing_prob`, `v_swing`, `v_take`, `attack_threshold`, `take_threshold`, `calibration`)
      - `outputs/models/hitter_contact_model.joblib` (champion `contact_pitch_only` + `contact_with_bat_tracking` + `calibration`)
      - `outputs/models/hitter_power_model.joblib` (champion `power_plus_bat_tracking_and_pull_air` + `hr_champion` + `calibration` + `process_ridge`)
      - `outputs/predictions/hitter_process_leaderboard.csv` (full-season 2026 batters `>= 50` pitches, with `qualified_leaderboard` boolean for `>= 200` pitches, strictly scored by 2025-frozen models)
  - `run_pipeline.py`: `--workflow retrain` has **16 steps** (`src.train_hitter_process_model` right after `src.train_run_value_model`); `--workflow daily` stays **12 steps**.
  - `src/artifact_lineage.py`: registers `"train_hitter_process_model": []` in `DEPENDENCIES` and `["models/hitter_*", "predictions/hitter_process_leaderboard.csv"]` in `PATTERNS`.
  - `src/model_release.py`: adds `"src/train_hitter_process_model.py"` to `FEATURE_FILES` and includes `train_hitter_process_model` receipt files in `publish_release` when the receipt exists (preserving backward compatibility for unit tests that only generate the 3 pitcher training receipts).

- [ ] **Step 1: Write failing unit tests in `tests/test_hitter_process_model.py` and update `tests/test_run_pipeline.py`**

In `tests/test_hitter_process_model.py`, test:
1. `test_assert_power_feature_contract_rejects_same_pitch_post_contact_columns` (Review Focus #2): raises `ValueError` for `pull_air_flag`, `spray_angle_batter_rel`, `launch_angle`, `hc_x`, `woba_value`, `squared_up_flag`, `home_run_flag`, and accepts `bat_speed`, `batter_pull_air_rate_prior_100`, `batter_squared_up_rate_prior_100`.
2. `test_load_batter_name_map_reads_cache_and_falls_back_offline` (Review Focus #4): reads cached JSON in `outputs/hitters/cache/` or `radar.json` without network calls, and returns `f"Batter {batter_id}"` when offline and uncached.
3. `test_end_to_end_synthetic_training_produces_finite_manifest_and_leaderboard` (Review Focus #3): builds a synthetic 2025–2026 DuckDB `gold.training_hitter_process` (including a degenerate constant-feature / small-sample batter edge case), runs `train_hitter_process(..., n_boot=20, offline=True)`, asserts:
   - manifest contains `decision`, `contact_ablation`, `power_ablation`, `hr_ablation`, `process_plus_weights` (non-negative), `cross_season_validation`, `leaderboard_window` (`"2026 Season (through ...)"`), all finite floats, zero `NaN`/`Inf`.
   - `hitter_process_leaderboard.csv` has required columns and `qualified_leaderboard` boolean.
   - `compute_hitter_process_features_as_of(con, cutoff_date, artifacts=None)` and with loaded artifacts strictly exclude pitches with `game_date > cutoff_date`.
In `tests/test_run_pipeline.py`, update `test_daily_workflow_still_has_exactly_12_modules_while_retrain_includes_run_value` and `test_full_preview_never_executes_steps` to assert:
- `daily` remains 12 modules and excludes `src.train_hitter_process_model`.
- `retrain` has 16 modules (`Step 16/16`), with `src.train_hitter_process_model` placed immediately after `src.train_run_value_model` and before `src.score_pitch_models`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_hitter_process_model tests.test_run_pipeline -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.train_hitter_process_model'`, `15 != 16`).

- [ ] **Step 3: Implement `src/train_hitter_process_model.py`**

Implement all components per Spec §5.2:
- `PITCH_CONTEXT_FEATURES` (exact 15 pitch/location/count/handedness features, no batter ID/history/mechanics).
- `load_batter_name_map(outputs_dir, season, cutoff, offline=False)` checking `outputs/hitters/cache/` (matching full-season `stats_url(date(season, 1, 1), cutoff)` hash or any cached `group=hitting` payload) and `outputs/hitters/radar.json`, fetching once if online & uncached, falling back to `f"Batter {batter_id}"`.
- **Sub-model 1 (`Decision+`):** train HGB vs LightGBM on 2025 train (`<= 2025-09-28`), select champion on 2026 val (`2026-03-25..2026-06-12`) for `p_swing`, `V_swing`, `V_take`; compute 5-fold **batter-grouped** 2025 OOF `decision_rv = (swing - p_swing) * (V_swing - V_take)`, freeze 2025 train `attack_threshold` (75th pct) & `take_threshold` (25th pct) for `selective_aggression` and `bad_chase_rate`; apply EB shrinkage (`k_decision = 250`) and standardize on qualified 2025 OOF batters (`>= 300` pitches, guarding `oof_sd <= 1e-12` → `100.0`).
- **Sub-model 2 (`Contact+`):** `swing_flag = 1`, `contact_flag = 1 - whiff_flag`; run 3-step ablation (`contact_pitch_only`, `contact_with_history`, `contact_with_bat_tracking`) with untouched 2026 test log-loss, ROC-AUC, Brier, and game-clustered paired bootstrap 95% CIs (`cluster_bootstrap_metric_diff`); compute 5-fold batter-grouped 2025 OOF EB-shrunk `(contact_flag - p_contact_pitch)` (`k_contact = 150` swings), calibrated on qualified 2025 OOF batters (`>= 150` swings).
- **Sub-model 3 (`Power+` & `HR`):** `batted_ball_flag = 1` with non-null `estimated_woba`; enforce `assert_power_feature_contract` on every feature list; run 3-step `xwOBAcon` regression ablation (`power_pitch_and_history`, `power_plus_bat_tracking`, `power_plus_bat_tracking_and_pull_air`) + companion `home_run_flag` classifier ablation (`hr_pitch_and_history`, `hr_plus_bat_tracking`, `hr_plus_bat_tracking_and_pull_air`), both with untouched 2026 test metrics and game-clustered paired bootstrap 95% CIs; compute 5-fold batter-grouped 2025 OOF EB-shrunk predicted `xwOBAcon` (`k_power = 80` BBE), calibrated on qualified 2025 OOF batters (`>= 100` BBE).
- **Composite `Process+` & 2025→2026 Validation:** fit `Ridge(alpha=10.0, positive=True)` on 2025 H1 OOF batters (`>= 150` PA in `2025-03-18..2025-06-30`) predicting 2025 H2 full-PA observed `wOBA` (`SUM(woba_value) / SUM(woba_denom)` on `2025-07-01..2025-09-28`, falling back to equal weights if `< 10` H1/H2 batters in tiny synthetic tests), calibrate `Process+` (`100 ± 10` on qualified 2025 OOF batters). Evaluate 2025→2026 predictiveness on qualified batters (`>= 100` PA in 2025 and untouched 2026 test `2026-06-13..2026-09-03`) for full-PA `wOBA` and `HR/PA` with Spearman $\rho$, $R^2$, and batter-clustered paired bootstrap 95% CIs.
- **Full-2026 Leaderboard & Point-in-Time Helper:** score all 2026 pitches through `max(game_date)` (`2026-09-22` on cloud) using strictly 2025-frozen models, write `outputs/predictions/hitter_process_leaderboard.csv` (`>= 50` pitches; `qualified_leaderboard = pitches >= 200`, resolved `batter_name`, `team`, `bats`), and expose `compute_hitter_process_features_as_of(con, cutoff_date, artifacts=None, *, season=None)`.
- Wrap CLI entry point with `run_versioned("train_hitter_process_model", main)`.

- [ ] **Step 4: Wire `run_pipeline.py`, `src/artifact_lineage.py`, and `src/model_release.py`**

- `run_pipeline.py`: append `[python, "-m", "src.train_hitter_process_model", "--config", config]` right after `src.train_run_value_model` inside `if workflow == "retrain":`.
- `src/artifact_lineage.py`: add `"train_hitter_process_model": []` to `DEPENDENCIES` and `"train_hitter_process_model": ["models/hitter_*", "predictions/hitter_process_leaderboard.csv"]` to `PATTERNS`.
- `src/model_release.py`: add `"src/train_hitter_process_model.py"` to `FEATURE_FILES` and, in `publish_release`, if `(output / "lineage" / "train_hitter_process_model.json").is_file()`, verify its receipt and include its files in `release["files"]`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_hitter_process_model tests.test_run_pipeline tests.test_artifact_lineage tests.test_model_release -v`
Expected: PASS (all unit tests green; `orchestration/scripts/assert_dag_contract.py` untouched & daily = 12 steps).

- [ ] **Step 6: Commit**

```bash
git add src/train_hitter_process_model.py run_pipeline.py src/artifact_lineage.py src/model_release.py tests/test_hitter_process_model.py tests/test_run_pipeline.py
git commit -m "feat(models): add pitch-level Process+/SEAGER/Bat-Tracking hitter trainer and retrain wiring"
```

---

### Task 3: OOPSY-Style Conditional Empirical Bayes in `src/build_fantasy_hitters.py`

**Files:**
- Modify: `src/build_fantasy_hitters.py:169-585`, `src/build_fantasy_hitters.py:622-685`
- Test: `tests/test_fantasy_hitters.py`

**Interfaces:**
- Consumes: `compute_hitter_process_features_as_of` from `src/train_hitter_process_model.py` (Task 2), DuckDB `gold.training_hitter_process` / `silver.fact_pitch` (Task 1), cached official stats in `outputs/hitters/cache/`.
- Produces:
  - `fit_conditional_eb_priors(season_stats: dict, recent_stats: dict, league: dict, hitter_features: pd.DataFrame | None) -> dict[str, dict]` (fits exposure-weighted Ridge with inner CV `alpha in (1.0, 10.0, 50.0)` strictly on pre-origin qualified batters, clamps $\hat{\mu}_{i,k}$ to `[5th, 95th]` empirical percentile, estimates residual MoM $\hat{\tau}^2_{\text{cond},k}$ and `prior_n_cond` clamped to `[MIN_PRIOR_N, MAX_PRIOR_N]`; returns per-category dict with `player_priors: dict[int, float]`, `prior_n`, `alpha`, `between_player_var`, `feature_columns`, `conditional_available: bool`).
  - Updated `pace_rates(season, recent, league, priors=None, player_prior_mu=None)` preserving 100% 3-arg & 4-arg backward compatibility while supporting per-player conditional prior $\hat{\mu}_{i,k}$ when `selected_method == "eb_conditional"`.
  - Updated `select_hitter_eb_weights_chronologically(cache, cutoff, validation_offsets=(63, 49), *, con=None, hitter_artifacts=None)` implementing the **3-way chronological validation gate** (`naive_season` vs `eb_league` vs `eb_conditional` per category).
  - Updated `resolve_hitter_eb_priors(season_stats, recent_stats, league, cache, cutoff, *, offline=False, evaluate=False, validation_offsets=(63, 49), con=None, hitter_artifacts=None)` forwarding `con` and `hitter_artifacts` to chronological validation and fitting current-cutoff conditional priors when any category adopts `eb_conditional`.
  - Updated `validate_rates(cache, cutoff, eb_config=None, *, con=None, hitter_artifacts=None)` evaluating all 3 methods side-by-side on untouched `(35, 21, 7)` and returning rows containing both legacy fields (`metric`, `player_weeks`, `smoothed_mae`, `season_mae`, `prior_n`, `recent_weight`, `adopted_eb`, `validation_windows`, `windows`, `scope`) AND new 3-way fields (`eb_league_mae`, `eb_conditional_mae`, `selected_method`, `mae_delta_selected_minus_season`, `conditional_prior_n`, `conditional_alpha`).

- [ ] **Step 1: Write failing tests in `tests/test_fantasy_hitters.py`**

Add tests covering:
1. `test_fit_conditional_eb_priors_clamps_predictions_and_handles_degenerate_residuals` (Review Focus #3): verifies exposure-weighted Ridge produces finite player-specific $\hat{\mu}_{i,k}$ strictly inside `[5th, 95th]` empirical percentile, chooses `alpha in {1.0, 10.0, 50.0}`, and clamps `prior_n` to `[MIN_PRIOR_N, MAX_PRIOR_N]` even when features are constant or residuals are underdispersed.
2. `test_three_way_validation_gate_adopts_conditional_only_when_strictly_better`: synthetic validation history where `HR` strongly tracks `bat_speed`/`pull_air_rate` (so `eb_conditional` wins strictly) while `SB` is pure noise relative to Bat Tracking (so `eb_conditional` is rejected in favor of `eb_league` or `naive_season`).
3. `test_validate_rates_records_three_way_metrics_and_preserves_legacy_keys`: verifies `validate_rates` outputs `eb_league_mae`, `eb_conditional_mae`, `selected_method`, `mae_delta_selected_minus_season`, alongside all legacy keys (`smoothed_mae`, `season_mae`, `adopted_eb`).
4. `test_offline_mode_missing_process_artifacts_and_validation_cache_fails_safe` (Review Focus #4): verifies `resolve_hitter_eb_priors(..., offline=True, evaluate=False)` with no `.joblib` artifacts and missing validation cache makes zero network calls, rolls back `cache.sources`, and falls back cleanly to naive season rate without error.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_fantasy_hitters -v`
Expected: FAIL (`AttributeError: module 'src.build_fantasy_hitters' has no attribute 'fit_conditional_eb_priors'`).

- [ ] **Step 3: Implement Conditional EB & 3-way validation gate in `src/build_fantasy_hitters.py`**

Implement:
- `CONDITIONAL_RIDGE_ALPHAS = (1.0, 10.0, 50.0)` and `CONDITIONAL_FEATURE_COLUMNS = ("process_plus", "decision_plus", "contact_plus", "power_plus", "avg_bat_speed", "avg_swing_length", "avg_attack_angle", "pull_air_rate", "squared_up_rate", "chase_rate", "whiff_rate")`.
- Helper `_load_optional_hitter_process_artifacts(outputs_dir: Path) -> dict | None` that loads `hitter_decision_models.joblib`, `hitter_contact_model.joblib`, `hitter_power_model.joblib` when all exist and returns `None` cleanly otherwise.
- `fit_conditional_eb_priors`: standardizes available non-constant columns (median-imputed strictly on the pre-origin training cohort), fits exposure-weighted `Ridge` across `CONDITIONAL_RIDGE_ALPHAS` using 5-fold (or `min(5, m)`) CV weighted by `n` (never peeking beyond `train_end`), predicts $\hat{\mu}_{i,k}$ clamped to `[p05, p95]` of qualified rates, computes weighted residual variance $\sum w_i (y_i/n_i - \hat{\mu}_{i,k})^2$ minus expected sampling variance (`beta_binomial` for `h`/`ab`, `gamma_poisson` for `r`/`hr`/`rbi`/`sb`), and clamps `prior_n` to `[MIN_PRIOR_N, MAX_PRIOR_N]`.
- Update `_category_pace_rate` and `pace_rates` to accept optional `prior_mu: float | None = None` (defaulting to `league[key]` when `None` or when `selected_method != "eb_conditional"`), keeping 3-arg `pace_rates(season, recent, league)` 100% identical.
- Update `select_hitter_eb_weights_chronologically` to query `compute_hitter_process_features_as_of(con, train_end, artifacts=hitter_artifacts)` when `con` is supplied, evaluate `naive_season`, `eb_league` (`w in EB_CANDIDATE_WEIGHTS`), and `eb_conditional` (`w in EB_CANDIDATE_WEIGHTS`) on `validation_offsets=(63, 49)`, and select strictly per Spec §5.3 (`eb_conditional` only if strictly better than BOTH `eb_league` and `naive_season` by `> 1e-12`).
- Update `validate_rates`, `resolve_hitter_eb_priors`, and `main()` (keeping the read-only DuckDB connection open through `resolve_hitter_eb_priors` & `--evaluate`, setting `method: 'conditional-rate-eb-v3'` in `evaluation_manifest.json`, and preserving all existing fields in `radar.json` & `evaluation.json`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_fantasy_hitters -v`
Expected: PASS (all existing + 4 new tests green).

- [ ] **Step 5: Commit**

```bash
git add src/build_fantasy_hitters.py tests/test_fantasy_hitters.py
git commit -m "feat(hitters): add OOPSY-style Conditional Empirical Bayes with 3-way chronological validation gate"
```

---

### Task 4: Full Cloud Pipeline Execution on Pinned 2026-09-22 Dataset

**Files:**
- Generated runtime outputs (gitignored in `database/` and `outputs/`): `database/mlb_pitch_analytics.duckdb`, `outputs/models/hitter_process_manifest.json`, `outputs/models/hitter_*.joblib`, `outputs/predictions/hitter_process_leaderboard.csv`, `outputs/hitters/evaluation.json`, `outputs/lineage/model_release.json`, and refreshed pitcher/diagnostics/backtest/causal outputs sharing the single new `dataset_run_id`.

**Interfaces:**
- Consumes: `config/cloud_pinned_2026_09_22.json`, Tasks 1–3 code, existing `data/raw/*.parquet` & `outputs/hitters/cache/`.
- Produces: Complete lineage-verified artifacts under `outputs/` with 100% consistent `dataset_run_id`, ready for Task 5 (`export_ds_evidence` + notebook `05`) and Task 6 (merged snapshot).

- [ ] **Step 1: Rebuild DuckDB and verify 42/42 SQL quality & leakage checks**

Run:
```bash
.venv/bin/python -m src.build_database --config config/cloud_pinned_2026_09_22.json --mode full
.venv/bin/python -m src.validate_data --config config/cloud_pinned_2026_09_22.json
```
Expected: `1,403,067` regular-season pitch rows; **42/42** checks `PASS` (`0` alerts, exit code `0`).

- [ ] **Step 2: Run full staged retrain sequence to maintain honest single-`dataset_run_id` lineage**

Run each stage sequentially (respecting the 10-minute per-command limit and safe threading):
1. `.venv/bin/python -m src.train_whiff_model --config config/cloud_pinned_2026_09_22.json`
2. `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m src.train_hard_hit_model --config config/cloud_pinned_2026_09_22.json`
3. `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m src.train_run_value_model --config config/cloud_pinned_2026_09_22.json`
4. `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m src.train_hitter_process_model --config config/cloud_pinned_2026_09_22.json`
5. `.venv/bin/python -m src.score_pitch_models --config config/cloud_pinned_2026_09_22.json`
6. `.venv/bin/python -m src.model_release --config config/cloud_pinned_2026_09_22.json --action publish`
7. `.venv/bin/python -m src.model_release --config config/cloud_pinned_2026_09_22.json --action verify`

Expected: Every stage exits `0`; `model_release verify` confirms all model/prediction receipts match the single rebuilt `dataset_run_id`.

- [ ] **Step 3: Run downstream diagnostics, fantasy products, backtest, and causal stages**

Run:
```bash
.venv/bin/python -m src.model_diagnostics --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.build_fantasy_pitcher_radar --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.build_matchup_stream_planner --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.build_start_forecast --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.build_fantasy_hitters --config config/cloud_pinned_2026_09_22.json --offline --evaluate
.venv/bin/python -m src.backtest_decisions --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.causal_study --config config/cloud_pinned_2026_09_22.json
```
*(Note: If `build_fantasy_hitters --offline --evaluate` encounters a missing historical validation cache URL on disk, re-run without `--offline` for that single fetch or verify all 5 validation/eval dates are cached; never fabricate cache data.)*

- [ ] **Step 4: Audit real measured numbers (`pstack-explain-the-number` & `pstack-prove-it-works`)**

Inspect `outputs/models/hitter_process_manifest.json`, `outputs/predictions/hitter_process_leaderboard.csv` (top 10 batters + row count + null checks), and `outputs/hitters/evaluation.json` directly via a short Python read command. Confirm:
- Every ablation has exact untouched 2026 test point estimates + game-clustered paired bootstrap 95% CIs.
- No NaN/Inf, no leaked features, realistic baseball leaders (e.g., high-Bat-Speed / high-Process+ MLB stars), and honest 3-way Conditional EB vs League EB vs Naive results (including noting which categories adopted vs rejected `eb_conditional`).
- Confirm `git status --short` shows zero untracked binary/data files committed.

---

### Task 5: Compact Evidence Export & Manifest-Driven Audit Notebook `05`

**Files:**
- Modify: `src/export_ds_evidence.py:17-25`, `src/export_ds_evidence.py:253-310`, `src/export_ds_evidence.py:400-448`
- Create: `notebooks/build_hitter_process_notebook.py`
- Create: `notebooks/05_hitter_process_evaluation.ipynb` (generated from real outputs)
- Create: `evidence/ds-evaluation/hitter_process_summary.json` (generated from real outputs)
- Modify: `evidence/ds-evaluation/hitter_eb_validation.json` (and any refreshed manifests from Task 4)
- Test: `tests/test_export_ds_evidence.py`, `tests/test_notebook_builders.py`

**Interfaces:**
- Consumes: `outputs/models/hitter_process_manifest.json`, `outputs/predictions/hitter_process_leaderboard.csv`, `outputs/hitters/evaluation.json`, `outputs/hitters/evaluation_manifest.json`.
- Produces:
  - `src/export_ds_evidence.py::build_hitter_process_summary(outputs_dir: Path) -> dict[str, Any]` and updated `EXPECTED_MANIFESTS` (7 manifests including `"hitter_process_summary.json"`).
  - Updated `build_hitter_eb_validation_summary` preserving all existing fields while adding `eb_league_mae`, `eb_conditional_mae`, `selected_method`, `mae_delta_selected_minus_season`, `conditional_prior_n`, `conditional_alpha`, and summary counts (`adopted_conditional_count`, `adopted_league_eb_count`).
  - `notebooks/build_hitter_process_notebook.py::build_notebook(hitter_manifest: dict, hitter_eb_eval: list[dict], leaderboard_top: list[dict]) -> dict` and CLI generating `notebooks/05_hitter_process_evaluation.ipynb`.

- [ ] **Step 1: Write failing tests in `tests/test_export_ds_evidence.py` and `tests/test_notebook_builders.py`**

- In `tests/test_export_ds_evidence.py`: test `build_hitter_process_summary`, updated `build_hitter_eb_validation_summary` (3-way fields + legacy fields), `export_ds_evidence` exporting all **7** manifests strictly `< 500,000` bytes with zero NaN and zero absolute local paths.
- In `tests/test_notebook_builders.py`: test `notebooks.build_hitter_process_notebook.build_notebook` renders dynamic values from synthetic manifest/evaluation fixtures (switching metric numbers changes markdown cells; zero hardcoded stale tokens; valid nbformat 4 structure).

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_export_ds_evidence tests.test_notebook_builders -v`
Expected: FAIL (`ImportError` / missing `build_hitter_process_summary`).

- [ ] **Step 3: Implement `build_hitter_process_summary` in `src/export_ds_evidence.py` and `notebooks/build_hitter_process_notebook.py`**

- In `src/export_ds_evidence.py`: add `"hitter_process_summary.json"` to `EXPECTED_MANIFESTS` and `builders`; implement `build_hitter_process_summary` (compact schema `1.0.0`, `<= 80 KB`: split boundaries, submodel ablations + bootstrap 95% CIs for `decision`, `contact`, `power`, `hr`, `process_plus_weights`, `cross_season_validation`, `leaderboard_window`, and top 25 qualified `Process+` batters); extend `build_hitter_eb_validation_summary` with the 3-way Conditional EB fields.
- Create `notebooks/build_hitter_process_notebook.py` producing `notebooks/05_hitter_process_evaluation.ipynb` dynamically from `outputs/models/hitter_process_manifest.json`, `outputs/hitters/evaluation.json`, and `outputs/predictions/hitter_process_leaderboard.csv` (covering SEAGER `Decision+`, `Contact+` Bat Tracking ablation, zero-leakage `Power+` / `HR` ablations, `Process+` 2025→2026 validation, and 3-way OOPSY Conditional EB evaluation).

- [ ] **Step 4: Run exporters against real cloud outputs and verify budgets (`pstack-prove-it-works`)**

Run:
```bash
.venv/bin/python -m src.export_ds_evidence --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m notebooks.build_hitter_process_notebook --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m unittest tests.test_export_ds_evidence tests.test_notebook_builders -v
```
Expected: All 7 manifests written to `evidence/ds-evaluation/` with total size strictly `< 500,000` bytes (`hitter_process_summary.json <= 80,000` B); `notebooks/05_hitter_process_evaluation.ipynb` generated cleanly; all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/export_ds_evidence.py notebooks/build_hitter_process_notebook.py notebooks/05_hitter_process_evaluation.ipynb evidence/ds-evaluation/ tests/test_export_ds_evidence.py tests/test_notebook_builders.py
git commit -m "feat(evidence): export hitter Process+ summary, 3-way EB manifest, and notebook 05"
```

---

### Task 6: Merged Dashboard Snapshot (`hitter_process_profiles`) & Hitters UI Visual Upgrade

**Files:**
- Modify: `src/build_dashboard_snapshot.py:17-44`, `src/build_dashboard_snapshot.py:724-770`, `src/build_dashboard_snapshot.py:1095-1105`, `src/build_dashboard_snapshot.py:1265-1284`
- Modify: `dashboard/src/content/dashboard/BaseballVisuals.jsx`
- Modify: `dashboard/src/content/dashboard/HitterWorkspace.jsx`
- Modify: `dashboard/src/content/dashboard/visuals.css`
- Regenerate: `dashboard/src/data.json` (via `--merge-existing-snapshot`)
- Test: `tests/test_dashboard_model_snapshot.py`, `tests/test_dashboard_snapshot_merge.py`

**Interfaces:**
- Consumes: `outputs/predictions/hitter_process_leaderboard.csv` (Task 2/4), `outputs/models/hitter_process_manifest.json`, `outputs/hitters/evaluation.json` (Task 3/4), `dashboard/src/content/dashboard/PlayerAvatar.jsx` (`PlayerAvatar`, `TeamBadge`, `teamAccentColor`, `mlbHeadshotUrl`, `playerInitials`).
- Produces:
  - New non-preserved snapshot query `HITTER_PROCESS_QUERY_ID = "hitter_process_profiles"` in `dashboard/src/data.json` (~550 batters `>= 50` pitches, compact fields: `batter_id`, `batter_name`, `team`, `bats`, `pitches`, `swings`, `bbe`, `decision_plus`, `contact_plus`, `power_plus`, `process_plus`, `avg_bat_speed`, `avg_swing_length`, `avg_attack_angle`, `pull_air_rate`, `squared_up_rate`, `selective_aggression`, `bad_chase_rate`, `qualified_leaderboard`, `window_label`).
  - Refreshed non-preserved `hitter_validation` query with 3-way EB columns while keeping `PRESERVED_LIVE_QUERIES` (`fantasy_hitters`, `hitter_schedule`, `hitter_metadata`, `starter_forecast_history` 272 rows, `matchup_stream_planner` 426 rows, etc.) 100% verbatim.
  - Exported React component `HitterProcessQuadrant({ rows, language, onSelectBatter })` in `BaseballVisuals.jsx` (Bat Speed mph on X vs SEAGER `Decision+` on Y, `71.5 mph` / `100` crosshairs, 4 editorial quadrants, Top-5 `Process+` ESPN headshot medallions + pill buttons + interactive Hitter Spotlight Card, explicitly labeled `"2026 Season (through 2026-09-22)"`).
  - `HitterWorkspace.jsx` client-side `batter_id` lookup into `hitter_process_profiles` rendering `HitterProcessQuadrant`, the expanded `Process+` profile strip inside `hitters-detail` (gracefully omitted when a `< 50`-pitch batter has no profile row), and the updated 3-way `hitters-validation` table (`Season MAE`, `League EB MAE`, `Conditional EB MAE`, `Selected`).

- [ ] **Step 1: Write failing tests in `tests/test_dashboard_model_snapshot.py`**

Add tests covering:
1. `test_snapshot_includes_hitter_process_profiles_and_preserves_live_hitters_on_merge` (Review Focus #5): asserts `hitter_process_profiles` rows are populated with expected rounded fields & `qualified_leaderboard` boolean, `hitter_validation` refreshes with 3-way columns, and `--merge-existing-snapshot` keeps `fantasy_hitters`, `hitter_schedule`, `hitter_metadata`, and `starter_forecast_history` strictly equal to the existing snapshot.
2. `test_hitter_process_profiles_empty_gracefully_in_sample_mode`: returns `[]` cleanly when `mode != "full"` or leaderboard CSV is absent.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_dashboard_model_snapshot tests.test_dashboard_snapshot_merge -v`
Expected: FAIL (`KeyError: 'hitter_process_profiles'`).

- [ ] **Step 3: Add `hitter_process_profiles` query to `src/build_dashboard_snapshot.py`**

Define `HITTER_PROCESS_QUERY_ID = "hitter_process_profiles"` (explicitly NOT in `PRESERVED_LIVE_QUERIES`), add `hitter_process_profile_rows(outputs_dir: Path) -> list[dict]` reading `outputs/predictions/hitter_process_leaderboard.csv` and rounding floats cleanly (1 decimal for plus scores / mph / degrees, 3 decimals for rates) to keep JSON/gzip compact (~12 KB gzip), wire it into `build_snapshot`, and update `hitter_validation` source formula text to document the 3-way Conditional EB validation gate.

- [ ] **Step 4: Build `HitterProcessQuadrant` in `BaseballVisuals.jsx`, integrate in `HitterWorkspace.jsx` & `visuals.css`**

Before editing frontend JSX/CSS, run `lookup_skill("modern-web-guidance")` if needed for accessibility/responsive standards, then:
- Add `HitterProcessQuadrant` to `BaseballVisuals.jsx` mirroring `StuffLocationQuadrant` (filtering to `qualified_leaderboard === true`, Top 50 by `process_plus`, X = `avg_bat_speed` with `71.5 mph` crosshair, Y = `decision_plus` with `100` crosshair, 4 editorial quadrant labels, Top-5 ESPN headshot medallions via `mlbHeadshotUrl(row.batter_id, 120)` + `playerInitials(row.batter_name)` fallback with unique SVG clipPath IDs `hitter-quad-clip-${row.batter_id}`, interactive Spotlight Card showing `Process+`, `Decision+`, `Contact+`, `Power+`, `Bat Speed`, `Attack Angle`, `Pull-Air%`, `Sel. Aggr.`, `Bad Chase`, and `"2026 Season (through 2026-09-22)"` caption; clicking a batter in the quadrant can also sync selection if present in `fantasy_hitters`).
- In `HitterWorkspace.jsx`:
  - Read `const processProfiles = useMemo(() => reviewedRows('hitter_process_profiles'), [reviewedRows]);` and build `processById = new Map(processProfiles.map(r => [String(r.batter_id), r]))`.
  - Render a `DataComponent` card (`id="hitters-process-quadrant"`, `queryId="hitter_process_profiles"`) hosting `HitterProcessQuadrant` when `processProfiles.length > 0`.
  - Inside `hitters-detail`, look up `const selectedProcess = selected ? processById.get(String(selected.batter_id)) : null;` and when present render a compact `Process+` profile strip (`Process+`, `Decision+`, `Contact+`, `Power+`, `Bat Speed`, `Attack Angle`, `Pull-Air%`, plus the `"2026 Season (through 2026-09-22)"` label) — cleanly hidden when `selectedProcess` is `null` (Review Focus #5).
  - Update `hitters-validation` table columns to show `Season MAE`, `League EB`, `Conditional EB`, `Selected` (using safe fallbacks if older snapshot rows omit the new columns).
- Add compact editorial styles for `.mlb-hitter-process-strip` and responsive `HitterProcessQuadrant` rules in `visuals.css`.

- [ ] **Step 5: Regenerate merged `dashboard/src/data.json`, build, and verify all runtime/payload/test gates**

Run:
```bash
.venv/bin/python -m src.build_dashboard_snapshot --config config/cloud_pinned_2026_09_22.json --merge-existing-snapshot
.venv/bin/python -m unittest tests.test_dashboard_model_snapshot tests.test_dashboard_snapshot_merge -v
npm --prefix dashboard run verify:runtime
npm --prefix dashboard run build
node dashboard/scripts/check_dashboard_payload.mjs
node dashboard/tests/run_mlb_dashboard_tests.mjs
```
Expected:
- All Python snapshot tests PASS; `starter_forecast_history` = 272 rows, `matchup_stream_planner` = 426 rows, `hitter_schedule` = 142 rows, `fantasy_hitters` preserved verbatim; `hitter_process_profiles` populated.
- `verify:runtime` passes (140 files), `vite build` succeeds, `check_dashboard_payload.mjs` reports `0` violations across all 5 budgets (including `built_html_gzip <= 3,750,000`), and `28/28` JS tests PASS.

- [ ] **Step 6: Live Browser Visual QA on Hitters tab (`pstack-prove-it-works`)**

Start a temporary Vite preview daemon (`npm --prefix dashboard run preview -- --host 127.0.0.1 --port 4173`, `IsDaemon: true`), delegate a fresh `browser` subagent (`Model: "flash"`) to open `http://127.0.0.1:4173/`, navigate to the **Hitters** tab at `1440×900`, inspect `HitterProcessQuadrant` (headshot medallions, axes, crosshairs, spotlight card, zero clipping/overlap), inspect `hitters-detail` (`Process+` strip + `ContactQualityMeter`), inspect `hitters-validation` (3-way EB table), check zero console/page errors, capture a screenshot, then kill the preview daemon cleanly. Fix any visual defect before committing.

- [ ] **Step 7: Commit**

```bash
git add src/build_dashboard_snapshot.py dashboard/src/data.json dashboard/src/content/dashboard/BaseballVisuals.jsx dashboard/src/content/dashboard/HitterWorkspace.jsx dashboard/src/content/dashboard/visuals.css tests/test_dashboard_model_snapshot.py
git commit -m "feat(dashboard): add hitter_process_profiles snapshot query and Hitters Process+ quadrant UI"
```

---

### Task 7: `pstack-unslop` Docs Update, CI Numeric Parity Gate & Final Verification

**Files:**
- Modify: `docs/DATA_SCIENCE.md`
- Modify: `README.md` (strictly 100% English-only — zero CJK characters)
- Modify: `docs/PORTFOLIO.md` (bilingual DS/DE bullets)
- Modify: `tests/test_portfolio_evidence.py:22-31`, `tests/test_portfolio_evidence.py:300-422`

**Interfaces:**
- Consumes: `evidence/ds-evaluation/hitter_process_summary.json`, `evidence/ds-evaluation/hitter_eb_validation.json`, `notebooks/05_hitter_process_evaluation.ipynb`.
- Produces: Complete numeric parity assertions in `tests/test_portfolio_evidence.py` covering all **7** manifests in `evidence/ds-evaluation/` (`< 500,000` bytes total), `notebooks/05_hitter_process_evaluation.ipynb`, `docs/DATA_SCIENCE.md`, `README.md`, and `docs/PORTFOLIO.md`.

- [ ] **Step 1: Write failing parity tests in `tests/test_portfolio_evidence.py`**

Update `EXPECTED_DS_MANIFESTS` to include `"hitter_process_summary.json"` (7 manifests) and add tests asserting:
1. `hitter_process_summary.json` exists, is valid schema `1.0.0`, `<= 80,000` bytes, and total `evidence/ds-evaluation/` `< 500,000` bytes.
2. Exact headline metrics from `hitter_process_summary.json` (contact/power/HR test ablation deltas, 2025→2026 full-PA `wOBA` Spearman $\rho$ / $R^2$) and 3-way Conditional EB results from `hitter_eb_validation.json` appear verbatim in `docs/DATA_SCIENCE.md` and `notebooks/05_hitter_process_evaluation.ipynb`, and `README.md` + `docs/PORTFOLIO.md` reference `notebooks/05_hitter_process_evaluation.ipynb` and `evidence/ds-evaluation/hitter_process_summary.json`.
3. `test_readme_language_claim_matches_english_only_readme` remains strictly enforced (zero CJK in `README.md`).

- [ ] **Step 2: Run parity tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_portfolio_evidence -v`
Expected: FAIL on missing V2 sections/numbers in docs.

- [ ] **Step 3: Update `docs/DATA_SCIENCE.md`, `README.md`, and `docs/PORTFOLIO.md` (applying `pstack-unslop`)**

Read exact numbers directly from `evidence/ds-evaluation/hitter_process_summary.json` and `evidence/ds-evaluation/hitter_eb_validation.json` — zero rounded guesses, zero AI-slop hype prose, explicit reporting of null/rejected Conditional EB categories and zero-leakage feature boundaries:
- `docs/DATA_SCIENCE.md`: add Section on Modern Hitter Modeling V2 (`Decision+` SEAGER, `Contact+` Bat Tracking ablation, zero-leakage `Power+`/`HR` ablations, 2025→2026 full-PA `wOBA` & `HR/PA` validation, 3-way OOPSY Conditional EB validation table, and explicit limitations).
- `README.md` (100% English-only): add concise bullet + evidence/notebook link for Modern Hitter `Process+` / SEAGER / Bat Tracking & Conditional EB.
- `docs/PORTFOLIO.md`: add concise bilingual (EN + 繁體中文) DS/DE highlight bullets with exact manifest numbers.

- [ ] **Step 4: Run complete `verification-before-completion` suite**

Run every verification command cleanly and confirm exact output:
```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
.venv/bin/python run_pipeline.py --mode full --workflow daily --dry-run
.venv/bin/python run_pipeline.py --mode full --workflow retrain --dry-run
.venv/bin/python orchestration/scripts/assert_dag_contract.py
node dashboard/tests/run_mlb_dashboard_tests.mjs
node dashboard/scripts/check_dashboard_payload.mjs
npm --prefix dashboard run verify:runtime
npm --prefix dashboard run build
git status --short
```
Expected:
- Full Python `unittest discover`: 100% OK.
- `daily --dry-run`: `Step 12/12`; `retrain --dry-run`: `Step 16/16`; `assert_dag_contract.py`: PASS.
- `28/28` JS tests PASS; `check_dashboard_payload.mjs`: `0` violations; `verify:runtime`: `140` files PASS; `vite build`: PASS.
- `git status --short`: only intended tracked changes, zero leaked `data/`/`database/`/`outputs/` binaries.

- [ ] **Step 5: Commit**

```bash
git add docs/DATA_SCIENCE.md README.md docs/PORTFOLIO.md tests/test_portfolio_evidence.py
git commit -m "docs(ds): document V2 hitter Process+/SEAGER/Conditional EB results and lock CI numeric parity"
```
