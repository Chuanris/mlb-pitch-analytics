# MLB Pitch Analytics Data Science Portfolio Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `Chuanris/mlb-pitch-analytics` across four verifiable units (bug/contract fixes, physics/Stuff+/SHAP/drift modeling, CQR/Empirical-Bayes/policy backtesting, and quasi-experimental causal inference + DS portfolio documentation) executed entirely in the Antigravity cloud VM with zero local data on the user's machine.

**Architecture:** Build a shared statistical core (`src/model_stats.py`) powering game-clustered bootstrap model selection, calibration, and leakage-free Empirical Bayes transforms; extend Silver/Gold SQL with handedness-mirrored physics and pregame fastball baselines; add a `run_value` Stuff+/Location+/Pitching+ trainer integrated into `--workflow retrain` while leaving the 12-module daily Airflow DAG untouched; connect 5-fold 2025 OOF and 2026 out-of-sample pitch scores into a CQR starter-K forecaster, Empirical Bayes hitter model, offline policy backtester, and DiD/AIPW causal study; merge compact results into the pinned `2026-09-22` dashboard snapshot and versioned `evidence/ds-evaluation/` manifests.

**Tech Stack:** Python 3.12 · DuckDB · pandas · scikit-learn · LightGBM · SciPy · statsmodels · SHAP · PyYAML · nbformat · Node.js 22 · React · Vite

**Spec:** [`docs/superpowers/specs/2026-12-23-ds-portfolio-upgrade-design.md`](../specs/2026-12-23-ds-portfolio-upgrade-design.md)

---

## Global Constraints

- Python 3.12; all new Python DS dependencies (`lightgbm`, `scipy`, `statsmodels`, `shap`) pinned in `requirements.txt` and compatible with `.github/workflows/ci.yml`.
- Fixed chronological split in `config/pipeline_config.json`: `train_end = 2025-09-28`, `validation_start = 2026-03-25`, `test_start = 2026-06-13`, `test_end = 2026-09-03`. Never tune, calibrate, or select features/weights on the untouched test split.
- Daily pipeline contract preserved verbatim: `run_pipeline.py --mode full --workflow daily` keeps its exact 12 canonical modules and `orchestration/scripts/assert_dag_contract.py` stays 100% green.
- Protected runtime untouched: do NOT modify `dashboard/protected-runtime.json`, `dashboard/package.json`, or `config/observability.json`.
- Offseason snapshot preservation: pin full-data cloud extraction to `2026-09-22` (`1,403,065` Silver pitches baseline) and merge updated model/DS queries into `dashboard/src/data.json` without losing the 272 archived `starter_forecast_history` records or in-season `matchup_stream_planner` / `hitter_schedule` rows.
- Dashboard payload budgets (`config/dashboard_performance.json`): `snapshot_max_bytes <= 44,000,000`, `built_html_max_bytes <= 47,200,000`, `built_html_gzip_max_bytes <= 3,750,000`, `pitch_summary_max_bytes <= 33,000,000`, `pitch_summary_max_rows <= 75,000`.
- `README.md` MUST remain English-only (zero CJK characters, enforced by `tests/test_portfolio_evidence.py`).
- Raw Parquet files (`data/`), DuckDB (`database/`), and `.joblib` artifacts remain gitignored inside the cloud VM; only compact JSON evidence (`evidence/ds-evaluation/`, `< 500 KB` total), notebooks, docs, and reviewed snapshot are committed.

## Review Focus

1. **Zero-variance or single-cluster bootstrap input** (`pred_a == pred_b` or `< 2` `game_pk` clusters in `cluster_bootstrap_metric_diff`) -> must return `diff=0.0, ci_low=0.0, ci_high=0.0, is_significant=False` cleanly without NaN or division-by-zero (pinned in Task 2).
2. **Cold-start players with 0 prior games or no primary fastball** (`prior_swings=0`, `velo_diff_vs_ff=NULL`, `tunnel_release_delta=NULL`) -> SQL emits `NULL`, `EmpiricalBayesRollingTransformer` shrinks smoothly to training-only league prior, and HGB/LightGBM route NaNs natively without crashing (pinned in Task 6 & Task 7).
3. **Duplicate pitcher display name (`Marte, Yunior` -> MLB IDs `805074`, `628708`) and legacy snapshots missing `pitcher_id`** -> `whiffModelLookup` keys on `pitcher_id` first and falls back to name+team without throwing on legacy rows (pinned in Task 4).
4. **Underdispersed or zero-exposure count distributions in Empirical Bayes hitters & CQR starter intervals** (observed variance `<=` Poisson mean, or `expected_bf == 0`) -> `fit_empirical_bayes_priors` clamps cleanly to finite positive shrinkage / season-rate fallback, and CQR always returns integer bounds `0 <= lower_k <= upper_k` (pinned in Task 10 & Task 11).
5. **Offseason snapshot merge overwriting live archives or exceeding payload budgets** -> `--merge-existing-snapshot` preserves all 272 `starter_forecast_history` rows and non-empty `matchup_stream_planner` / `hitter_schedule` while rejecting any output violating `config/dashboard_performance.json` (pinned in Task 5 & Task 14).

---

## Setup & Environment

### Task 1: Cloud VM Environment, Pinned DS Dependencies & Clean MLB Dashboard Test Runner

**Files:**
- Modify: `requirements.txt:1-11`
- Create: `scripts/run_mlb_dashboard_tests.mjs`
- Create: `config/cloud_pinned_2026_09_22.json`

**Interfaces:**
- Produces: `.venv/bin/python` with all pipeline + DS packages (`lightgbm`, `scipy`, `statsmodels`, `shap`), `scripts/run_mlb_dashboard_tests.mjs` (exit 0 when all MLB dashboard/snapshot/payload tests pass), and `config/cloud_pinned_2026_09_22.json` (clone of `config/pipeline_config.json` with 2026 `end_date: "2026-09-22"` and `latest_complete_day: false`).

- [ ] **Step 1: Pin DS libraries in `requirements.txt` and build `.venv` in the cloud VM**
  Append exact pinned versions of `lightgbm`, `scipy`, `statsmodels`, and `shap` compatible with Python 3.12 + `pandas==3.0.5` + `scikit-learn==1.9.0` to `requirements.txt`, create `.venv` (`python3 -m venv .venv`), and run `.venv/bin/python -m pip install -r requirements.txt`. Verify `import duckdb, pandas, sklearn, lightgbm, scipy, statsmodels, shap, yaml` succeeds.

- [ ] **Step 2: Run existing Python test suite to establish baseline**
  Run: `.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v`
  Expected: All non-PostgreSQL tests pass (Postgres integration tests skip cleanly when `TEST_DATABASE_URL` is unset).

- [ ] **Step 3: Create `scripts/run_mlb_dashboard_tests.mjs`**
  Node ESM runner invoking `node --test` over `dashboard/tests/mlb-pitch-analysis.test.mjs`, `dashboard/tests/mlb-draft-board.test.mjs`, `dashboard/tests/mlb-hitter-analysis.test.mjs`, `dashboard/tests/dashboard-payload-budget.test.mjs`, and `dashboard/tests/snapshot-integrity.test.mjs`, forwarding exit code cleanly without touching `dashboard/package.json` or `dashboard/protected-runtime.json`.

- [ ] **Step 4: Create `config/cloud_pinned_2026_09_22.json`**
  Copy `config/pipeline_config.json`, setting the 2026 range `end_date` to `"2026-09-22"` and `latest_complete_day` to `false`, preserving identical `model_evaluation` boundaries (`train_end: 2025-09-28`, `validation_start: 2026-03-25`, `test_start: 2026-06-13`, `test_end: 2026-09-03`).

- [ ] **Step 5: Verify dashboard runner and protected runtime**
  Run: `node scripts/run_mlb_dashboard_tests.mjs && (cd dashboard && npm run verify:runtime)`
  Expected: 26+ tests pass (exit 0) and protected runtime verification passes.

- [ ] **Step 6: Commit**
  ```bash
  git add requirements.txt scripts/run_mlb_dashboard_tests.mjs config/cloud_pinned_2026_09_22.json
  git commit -m "chore: pin DS dependencies, add MLB test runner and 2026-09-22 cloud config"
  ```

---

## Unit 0: Subtract Before You Add — Integrity, Contracts & Bug Fixes

### Task 2: Shared Statistical Gate, Calibration Suite & Leakage-Free Rolling Transformer (`src/model_stats.py`)

**Files:**
- Create: `src/model_stats.py`
- Test: `tests/test_model_stats.py`

**Interfaces:**
- Produces:
  - `cluster_bootstrap_metric_diff(y_true, pred_a, pred_b, cluster_ids, metric_fn, n_boot=1000, seed=42) -> dict` (keys: `diff`, `ci_low`, `ci_high`, `p_value`, `n_clusters`, `is_significant`)
  - `select_champion_with_parsimony(metrics_by_model, val_predictions, y_val, cluster_ids, complexity_rank, min_improvement=0.0, n_boot=1000, seed=42) -> tuple[str, dict]`
  - `fit_platt_calibrator`, `apply_platt_calibrator`, `fit_beta_calibrator`, `apply_beta_calibrator`, `fit_isotonic_calibrator`, `apply_isotonic_calibrator`, `apply_calibrator(method: str, calibrator, predicted: np.ndarray) -> np.ndarray`
  - `select_validation_calibrator(y_val, raw_val_pred, game_dates, cluster_ids, n_boot=1000, seed=42) -> tuple[dict, object | None]`
  - `EmpiricalBayesRollingTransformer(pair_specs: list[tuple[str, str, float]])` (scikit-learn `BaseEstimator, TransformerMixin`; fits training-only global target rates per `(rate_col, count_col, prior_weight)` and transforms raw rate + count into shrunk rate without reading validation/test labels).

- [ ] **Step 1: Write failing tests in `tests/test_model_stats.py`**
  Pin:
  1. `test_cluster_bootstrap_detects_real_improvement_and_rejects_noise` (clustered differences significant when real, non-significant when shuffled).
  2. `test_cluster_bootstrap_handles_zero_variance_and_single_cluster` (**Review Focus #1**: identical predictions or 1 cluster returns `diff=0.0, ci_low=0.0, ci_high=0.0, is_significant=False` with finite floats).
  3. `test_parsimony_gate_keeps_simpler_model_within_noise_floor` (more complex model with tiny non-significant validation gain does NOT beat simpler model).
  4. `test_select_validation_calibrator_chooses_best_on_chronological_tail` (compares `platt`, `beta`, `isotonic` on 70/30 chronological validation tail, refits winner on full validation only if log-loss and ECE both improve).
  5. `test_empirical_bayes_rolling_transformer_uses_train_prior_only` (zero count shrinks to exact training mean; high count converges to observed rate; missing rate handled cleanly).

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_model_stats -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'src.model_stats'`).

- [ ] **Step 3: Implement `src/model_stats.py`**
  Vectorize `cluster_bootstrap_metric_diff` over unique clusters using `np.random.default_rng(seed)` multinomial cluster weights (fast on 150k rows / 1,000+ games). Implement Beta calibration via 2-feature logistic regression on `[log(p), -log(1 - p)]`, Isotonic via `IsotonicRegression(y_min=1e-6, y_max=1-1e-6, out_of_bounds="clip")`, and `EmpiricalBayesRollingTransformer` outputting `{rate_col}_eb` shrunk rates.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_model_stats -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/model_stats.py tests/test_model_stats.py
  git commit -m "feat: add cluster bootstrap parsimony gate, calibrator selector, and EB rolling transformer"
  ```

---

### Task 3: Fix HGB Native NaN Routing, Wire Parsimony Gate & Hard-Hit Calibration

**Files:**
- Modify: `src/train_whiff_model.py:255-365,610-795`
- Modify: `src/train_hard_hit_model.py:310-446`
- Modify: `src/score_pitch_models.py:121-155`
- Test: `tests/test_whiff_model.py`, `tests/test_hard_hit_model.py`, `tests/test_score_pitch_models.py`

**Interfaces:**
- Consumes: `src.model_stats` (`cluster_bootstrap_metric_diff`, `select_champion_with_parsimony`, `select_validation_calibrator`, `apply_calibrator`)
- Produces: Native-NaN `build_gradient_pipeline` (no numeric `SimpleImputer`), unified `probability_calibration` manifest + `*_probability_calibrator.joblib` + `champion_selection` bootstrap report in both `whiff_model_metrics.json` and `hard_hit_model_metrics.json`, and automatic calibrator loading for both `whiff` and `hard_hit` in `score_pitch_models.py`.

- [ ] **Step 1: Write failing tests in `tests/test_whiff_model.py`, `tests/test_hard_hit_model.py`, and `tests/test_score_pitch_models.py`**
  Pin:
  1. `build_gradient_pipeline` preserves `NaN` in numeric columns without a `SimpleImputer` step, and fits/predicts cleanly when numeric columns contain `np.nan`.
  2. `train_hard_hit_model` runs the chronological validation calibration gate, records `champion_selection` bootstrap CIs, and `score_pitch_models` loads and applies `hard_hit_probability_calibrator.joblib` when `probability_calibration.accepted` is `True`.

- [ ] **Step 2: Run targeted tests to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_whiff_model tests.test_hard_hit_model tests.test_score_pitch_models -v`
  Expected: FAIL on new assertions.

- [ ] **Step 3: Update `train_whiff_model.py`, `train_hard_hit_model.py`, and `score_pitch_models.py`**
  - In `build_gradient_pipeline`, replace `("numeric", Pipeline([("impute", SimpleImputer(...))]), numeric_features)` with `("numeric", "passthrough", numeric_features)`.
  - Define explicit `MODEL_COMPLEXITY_RANK` dicts in both trainers so `select_champion_with_parsimony` prevents noisy higher-complexity variants (e.g., hard-hit matchup) from winning inside the cluster-bootstrap noise floor.
  - Replace inline Platt logic in `train_whiff_model.py` and add matching `select_validation_calibrator` block in `train_hard_hit_model.py` writing `hard_hit_probability_calibrator.joblib` with `method` metadata.
  - Record `test_bootstrap_vs_baseline` and `test_bootstrap_vs_runner_up` (game-clustered paired bootstrap 95% CIs) in both manifests.
  - In `score_pitch_models.py::score_target`, apply `{spec.artifact_prefix}_probability_calibrator.joblib` via `apply_calibrator` for any target whose manifest has `probability_calibration.accepted == True`.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_whiff_model tests.test_hard_hit_model tests.test_score_pitch_models -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/train_whiff_model.py src/train_hard_hit_model.py src/score_pitch_models.py tests/test_whiff_model.py tests/test_hard_hit_model.py tests/test_score_pitch_models.py
  git commit -m "fix: use native HGB NaN routing, parsimony selection gate, and hard-hit calibration"
  ```

---

### Task 4: Fix Pitcher Identity Key (`pitcher_id`) End-to-End (Resolves `Marte, Yunior` Collision)

**Files:**
- Modify: `src/score_pitch_models.py:190-284`
- Modify: `dashboard/src/content/dashboard/draft-board.js:92-196`
- Test: `tests/test_score_pitch_models.py`, `dashboard/tests/mlb-draft-board.test.mjs`

**Interfaces:**
- Produces: `pitcher_id` column in `model_leaderboards.csv` (int for `entity_type == "Pitcher"`, `None` for `"Pitch type"`) and `pitcher_id`-first lookup in `dashboard/src/content/dashboard/draft-board.js::whiffModelLookup`.

- [ ] **Step 1: Write failing Python and Node tests**
  - In `tests/test_score_pitch_models.py`: assert `leaderboard_rows(..., "Pitcher", ...)` includes `pitcher_id` matching input IDs and preserves distinct rows for two pitchers sharing `"Marte, Yunior"`, while `"Pitch type"` sets `pitcher_id` to `None`.
  - In `dashboard/tests/mlb-draft-board.test.mjs` (**Review Focus #3**): assert two qualified pitchers both named `"Marte, Yunior"` on the same team with MLB IDs `805074` and `628708` receive their distinct `expected_whiff_rate` and `whiff_gap_pp` values when `pitcher_id` is present, and legacy leaderboard rows lacking `pitcher_id` still fall back to name+team without throwing.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_score_pitch_models -v && node --test dashboard/tests/mlb-draft-board.test.mjs`
  Expected: FAIL.

- [ ] **Step 3: Implement `pitcher_id` propagation in `src/score_pitch_models.py` and `draft-board.js`**
  - Add `"pitcher_id"` to `leaderboard_rows` output columns (setting `grouped["pitcher_id"] = None` for `"Pitch type"`).
  - Update `whiffModelLookup` in `draft-board.js` to index by `String(row.pitcher_id)` when `row.pitcher_id != null` and resolve `(id, name, team)` via ID first before name/team fallback.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_score_pitch_models -v && node scripts/run_mlb_dashboard_tests.mjs`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/score_pitch_models.py dashboard/src/content/dashboard/draft-board.js tests/test_score_pitch_models.py dashboard/tests/mlb-draft-board.test.mjs
  git commit -m "fix: join model leaderboard to draft board by pitcher_id to prevent name collisions"
  ```

---

### Task 5: Snapshot Merge Mode, Dynamic Audit Notebooks & Cloud Full-Data Extraction (`2026-09-22`)

**Files:**
- Modify: `src/build_dashboard_snapshot.py:690-758`
- Modify: `notebooks/build_whiff_model_notebook.py:1-173`
- Modify: `notebooks/build_hard_hit_model_notebook.py:1-179`
- Test: `tests/test_dashboard_snapshot_merge.py`, `tests/test_notebook_builders.py`

**Interfaces:**
- Produces:
  - `src/build_dashboard_snapshot.py --merge-existing-snapshot` flag preserving `starter_forecast_history`, `starter_live_monitor`, `starter_forecasts`, `matchup_stream_planner`, `hitter_schedule`, `fantasy_hitters`, `hitter_metadata`, `pitch_summary`, and `location_density` from existing `dashboard/src/data.json` while replacing model/evaluation/leaderboard/prediction/backtest/diagnostic queries.
  - `render_whiff_tldr(manifest: dict) -> str` and `render_hard_hit_tldr(manifest: dict) -> str` dynamically formatting TL;DR markdown cells from `*_model_metrics.json` (or `evidence/ds-evaluation/`).

- [ ] **Step 1: Write failing tests in `tests/test_dashboard_snapshot_merge.py` and `tests/test_notebook_builders.py`**
  Pin:
  1. `test_merge_existing_snapshot_preserves_live_archives_and_schedules` (**Review Focus #5**: given an existing snapshot with 272 `starter_forecast_history` rows and non-empty `matchup_stream_planner`, merging updates `model_evaluation`/`model_leaderboard` while keeping all 272 archived rows and schedule rows intact).
  2. `test_notebook_tldr_reads_live_manifest_values_dynamically` (changing champion name, test dates, and log-loss in a temporary manifest JSON changes the generated `.ipynb` TL;DR markdown accordingly; zero hardcoded `June 11` / `June 12` / `0.59443` / `0.42224`).

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_dashboard_snapshot_merge tests.test_notebook_builders -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `--merge-existing-snapshot` and dynamic notebook TL;DR rendering**
  - Add `PRESERVED_LIVE_QUERIES` constant and `--merge-existing-snapshot` option to `src/build_dashboard_snapshot.py`, retaining preserved query objects verbatim from the existing snapshot when present.
  - Refactor `notebooks/build_whiff_model_notebook.py` and `notebooks/build_hard_hit_model_notebook.py` to accept `--metrics-json` (defaulting to `outputs/models/*_model_metrics.json` with fallback to `evidence/ds-evaluation/`) and generate TL;DR and Takeaways dynamically from manifest fields.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_dashboard_snapshot_merge tests.test_notebook_builders -v`
  Expected: PASS.

- [ ] **Step 5: Extract pinned `2025` + `2026-09-22` dataset into the cloud VM**
  Run in cloud VM (zero local files on user computer):
  ```bash
  .venv/bin/python -m src.extract_statcast --config config/cloud_pinned_2026_09_22.json --mode full
  .venv/bin/python -m src.extract_game_context --config config/cloud_pinned_2026_09_22.json --mode full
  .venv/bin/python -m src.build_database --config config/cloud_pinned_2026_09_22.json --mode full
  .venv/bin/python -m src.validate_data --config config/cloud_pinned_2026_09_22.json
  ```
  Expected: `silver.fact_pitch` built through `2026-09-22` (~1.40M rows) and all SQL quality checks pass.

- [ ] **Step 6: Commit code changes**
  ```bash
  git add src/build_dashboard_snapshot.py notebooks/build_whiff_model_notebook.py notebooks/build_hard_hit_model_notebook.py tests/test_dashboard_snapshot_merge.py tests/test_notebook_builders.py
  git commit -m "feat: add offseason snapshot merge mode and dynamic audit notebook TL;DR rendering"
  ```

---

## Unit 1: Modeling Depth — Physics Features, Stuff+/Location+, OOF, Interpretability & Drift

### Task 6: Baseball Physics Features, Pregame Fastball Baseline & `delta_run_exp` Target Table

**Files:**
- Modify: `sql/01_build_silver.sql:95-155`
- Modify: `sql/02_build_gold.sql:140-245`
- Modify: `src/validate_data.py:13-260`
- Test: `tests/test_database_quality.py`

**Interfaces:**
- Produces:
  - `silver.fact_pitch`: adds `delta_run_exp`, `same_hand_flag`, `plate_x_batter_rel`, `pfx_x_arm_side`, `dist_from_zone_edge`.
  - `gold.pitch_model_features`: adds `tunnel_release_delta`, pregame-frozen `velo_diff_vs_ff`, `ivb_diff_vs_ff`, `hb_diff_vs_ff` (computed strictly from prior games before current `game_pk`).
  - `gold.training_pitch_run_value`: pitch-level table (`WHERE delta_run_exp IS NOT NULL`) with physics/location/sequencing features and `target_run_exp = delta_run_exp` (excluded from `training_pitch_whiff` and `training_pitch_hard_hit`).

- [ ] **Step 1: Write failing leakage & edge-case tests in `tests/test_database_quality.py`**
  Pin:
  1. `test_physics_features_mirror_handedness_and_exclude_delta_run_exp_from_whiff_and_hard_hit` (`plate_x_batter_rel` flips sign for LHB; `pfx_x_arm_side` flips sign for LHP; `delta_run_exp` is absent from `gold.training_pitch_whiff` and `gold.training_pitch_hard_hit` but present as `target_run_exp` in `gold.training_pitch_run_value`).
  2. `test_pregame_fastball_baseline_is_constant_within_game_and_handles_cold_start` (**Review Focus #2**: pitcher with 0 prior fastballs gets `NULL` for `velo_diff_vs_ff`, `ivb_diff_vs_ff`, `hb_diff_vs_ff`, and within any game a pitcher's fastball baseline never updates from same-game pitches).

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_database_quality -v`
  Expected: FAIL.

- [ ] **Step 3: Update `sql/01_build_silver.sql`, `sql/02_build_gold.sql`, and `src/validate_data.py`**
  - Add `CAST(delta_run_exp AS DOUBLE) AS delta_run_exp`, `same_hand_flag`, `plate_x_batter_rel`, `pfx_x_arm_side`, and signed/Euclidean `dist_from_zone_edge` to `silver.fact_pitch`.
  - In `gold.pitch_model_features`, compute `tunnel_release_delta` via `SQRT(POW(release_pos_x - LAG(release_pos_x), 2) + POW(release_pos_z - LAG(release_pos_z), 2))` over `plate_appearance_sequence`, and compute pregame pitcher fastball averages (`FF`/`SI`/`FC` fallback priority: pitcher's primary fastball from strictly prior games `game_datetime_utc < first pitch of current game`) joined at `(game_pk, pitcher_id)` grain so same-game fastballs cannot leak.
  - Create `gold.training_pitch_run_value` excluding `pitch_description`, `plate_appearance_event`, `launch_speed`, `launch_angle`, `estimated_woba`.
  - Add corresponding SQL leakage checks to `CHECKS` in `src/validate_data.py`.

- [ ] **Step 4: Run tests and rebuild DuckDB in cloud VM**
  Run:
  ```bash
  .venv/bin/python -m unittest tests.test_database_quality -v
  .venv/bin/python -m src.build_database --config config/cloud_pinned_2026_09_22.json --mode full
  .venv/bin/python -m src.validate_data --config config/cloud_pinned_2026_09_22.json
  ```
  Expected: All unit tests and SQL quality checks pass.

- [ ] **Step 5: Commit**
  ```bash
  git add sql/01_build_silver.sql sql/02_build_gold.sql src/validate_data.py tests/test_database_quality.py
  git commit -m "feat: add handedness-mirrored physics, tunneling, pregame fastball diffs, and run-value mart"
  ```

---

### Task 7: LightGBM Candidates, Empirical Bayes Rolling Features, Expanding-Window CV & 5-Fold 2025 OOF

**Files:**
- Modify: `src/train_whiff_model.py`
- Modify: `src/train_hard_hit_model.py`
- Test: `tests/test_whiff_model.py`, `tests/test_hard_hit_model.py`

**Interfaces:**
- Consumes: `src.model_stats` (`EmpiricalBayesRollingTransformer`, `select_champion_with_parsimony`, `select_validation_calibrator`, `cluster_bootstrap_metric_diff`)
- Produces:
  - `build_lightgbm_pipeline(numeric_features, categorical_features, eb_pairs=None, **model_overrides) -> Pipeline`
  - `generate_pitcher_grouped_oof(train_frame, build_fn, feature_columns, target_col, n_splits=5) -> pd.DataFrame` writing `outputs/predictions/{whiff,hard_hit}_oof_2025.parquet` and `outputs/predictions/{whiff,hard_hit}_val_predictions.parquet` during full training.
  - Updated `whiff_model_metrics.json` & `hard_hit_model_metrics.json` with physics ablation, LightGBM vs HGB comparison, Platt vs Beta vs Isotonic calibration table, and paired cluster bootstrap CIs.

- [ ] **Step 1: Write failing tests in `tests/test_whiff_model.py` and `tests/test_hard_hit_model.py`**
  Pin:
  1. `test_lightgbm_pipeline_with_eb_rolling_handles_cold_start_nans` (**Review Focus #2**: fits and predicts cleanly when `velo_diff_vs_ff` and prior rolling rates are `NaN`).
  2. `test_pitcher_grouped_oof_covers_every_train_row_without_pitcher_overlap` (every `pitcher_id` appears in validation of exactly one fold; zero train/val pitcher overlap per fold; finite probabilities in `(0, 1)`).

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_whiff_model tests.test_hard_hit_model -v`
  Expected: FAIL.

- [ ] **Step 3: Implement physics feature group, LightGBM candidates, EB rolling pipeline, and 5-fold OOF in both trainers**
  - Add `PHYSICS_NUMERIC_FEATURES = ["same_hand_flag", "plate_x_batter_rel", "pfx_x_arm_side", "dist_from_zone_edge", "tunnel_release_delta", "velo_diff_vs_ff", "ivb_diff_vs_ff", "hb_diff_vs_ff"]`.
  - Add HGB+physics, HGB+physics+EB-rolling, and LightGBM+physics+EB-rolling candidates (using 3-fold expanding chronological CV inside 2025 for LightGBM `num_leaves`/`min_child_samples`/`learning_rate` tuning; untouched test never touched).
  - Select champion via `select_champion_with_parsimony` on chronological validation and calibrate via `select_validation_calibrator` (`platt` vs `beta` vs `isotonic`).
  - Export 5-fold `GroupKFold(n_splits=5)` (grouped by `pitcher_id`) OOF predictions for 2025 and validation predictions for 2026 using the champion specification.

- [ ] **Step 4: Run unit tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_whiff_model tests.test_hard_hit_model -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/train_whiff_model.py src/train_hard_hit_model.py tests/test_whiff_model.py tests/test_hard_hit_model.py
  git commit -m "feat: add physics features, LightGBM, EB rolling transform, multi-calibrator gate, and 2025 OOF"
  ```

---

### Task 8: Stuff+ / Location+ / Pitching+ Expected Run Value Model & Release Integration

**Files:**
- Create: `src/train_run_value_model.py`
- Modify: `src/score_pitch_models.py`
- Modify: `src/model_release.py:13-59`
- Modify: `src/artifact_lineage.py:19-38`
- Modify: `run_pipeline.py:82-98`
- Test: `tests/test_run_value_model.py`, `tests/test_run_pipeline.py`, `tests/test_score_pitch_models.py`

**Interfaces:**
- Produces:
  - `src/train_run_value_model.py` CLI (`--config`, `--max-rows-per-split`) writing `outputs/models/run_value_{stuff,location,pitching_plus}.joblib`, `outputs/models/run_value_model_metrics.json`, and 2025 OOF `outputs/predictions/run_value_oof_2025.parquet` + `outputs/predictions/run_value_val_predictions.parquet`.
  - Standardized `100` mean / `10` SD indices (`stuff_plus`, `location_plus`, `pitching_plus` where lower predicted `delta_run_exp` -> higher `+` score) fit strictly on 2025 OOF distribution parameters saved in `run_value_model_metrics.json`.
  - `score_pitch_models.py` scores `run_value` for test and recent 60d (preserving `TARGETS` backward compatibility for `whiff`/`hard_hit` leaderboards and 500-row `pitch_model_predictions`), writing `outputs/predictions/run_value_{test,recent}_predictions.parquet` and `outputs/predictions/stuff_location_leaderboard.csv`.

- [ ] **Step 1: Write failing tests in `tests/test_run_value_model.py` and `tests/test_run_pipeline.py`**
  Pin:
  1. `test_stuff_feature_set_excludes_location_count_and_player_priors` (`plate_x`, `plate_z`, `zone`, `in_zone_flag`, `balls`, `strikes`, rolling rates strictly absent from `STUFF_FEATURES`).
  2. `test_plus_index_higher_means_better_run_prevention` (lower predicted `delta_run_exp` maps to `> 100` `stuff_plus`, with mean `100.0` and SD `10.0` on reference calibration frame).
  3. `test_daily_workflow_still_has_exactly_12_modules_while_retrain_includes_run_value` (asserts `assert_dag_contract.py` invariant is preserved: daily = 12 modules, retrain includes `src.train_run_value_model`).

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_run_value_model tests.test_run_pipeline -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `src/train_run_value_model.py` and wire into release/lineage/scoring/retrain**
  - Train nested `LGBMRegressor` / `HistGradientBoostingRegressor` models (`stuff`, `location`, `pitching_plus`) on `gold.training_pitch_run_value` over the fixed chronological split; compute game-clustered paired bootstrap 95% CI on test RMSE vs constant mean baseline and `pitching_plus` vs `stuff` / `location`.
  - Add `train_run_value_model` to `run_pipeline.py` inside `if workflow == "retrain":` ONLY (zero changes to `daily` branch), update `tests/test_run_pipeline.py` `Step 15/15` for full retrain dry-run, and add `train_run_value_model` to `artifact_lineage.py` and `model_release.py` (`FEATURE_FILES` + release receipts).
  - Extend `score_pitch_models.py` to score `run_value` test + recent predictions and emit `stuff_location_leaderboard.csv` (keyed by `pitcher_id`, min 300 pitches).

- [ ] **Step 4: Run tests including Airflow source contract**
  Run: `.venv/bin/python -m unittest tests.test_run_value_model tests.test_run_pipeline tests.test_score_pitch_models tests.test_airflow_source_contract -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/train_run_value_model.py src/score_pitch_models.py src/model_release.py src/artifact_lineage.py run_pipeline.py tests/test_run_value_model.py tests/test_run_pipeline.py tests/test_score_pitch_models.py
  git commit -m "feat: add Stuff+/Location+/Pitching+ run-value models and integrate into retrain release"
  ```

---

### Task 9: Model Interpretability (SHAP), Subgroup Error Slices & Post-Scoring ML Drift

**Files:**
- Create: `src/model_diagnostics.py`
- Modify: `src/health_check.py:13-45`
- Test: `tests/test_model_diagnostics.py`, `tests/test_health_check.py`

**Interfaces:**
- Produces:
  - `src/model_diagnostics.py` CLI (`--config`, `--sample-size 10000`) writing `outputs/models/model_diagnostics.json` containing:
    - `shap_feature_groups` (`stuff`, `location`, `sequencing`, `context`, `prior_form` mean `|SHAP|` share + top 15 individual features + grouped permutation log-loss delta) for `whiff` and `hard_hit` champions
    - `slice_metrics` (cold-start tiers `0 / 1-50 / 51-199 / 200`, `pitch_family`, `count_state`, `tracking_regime`) with `rows, observed_rate, predicted_rate, log_loss, roc_auc, ece, calibration_slope`
    - `feature_drift` (PSI and 2-sample KS statistic across `train (2025)` -> `validation (2026 H1)` -> `test (2026 H2)` -> `recent (30d)` on `release_speed`, `release_spin_rate`, `plate_x`, `plate_z`, `normalized_plate_z`, `in_zone_flag`) and `monthly_calibration_drift` (slope, intercept, ECE).
  - Non-blocking `ml_drift` informational entry in `src/health_check.py::inspect_health` (status `"info"` or `"pass"`, NEVER elevating `exit_code` above existing operational checks).

- [ ] **Step 1: Write failing tests in `tests/test_model_diagnostics.py` and `tests/test_health_check.py`**
  Pin:
  1. `test_psi_and_ks_detect_shifted_distribution_and_zero_on_identical` (PSI near 0 on identical arrays, > 0.25 on shifted distribution).
  2. `test_slice_error_analysis_covers_cold_start_and_calibration_slope` (cold-start tier `0` separated cleanly; calibration slope finite).
  3. `test_shap_group_shares_sum_to_one` (on a synthetic fitted tree model, SHAP group importance shares sum to `1.0` within `1e-6`).
  4. `test_health_check_surfaces_ml_drift_as_non_blocking_info` (even when `model_diagnostics.json` reports high PSI on `plate_z`, `inspect_health` includes `ml_drift` without causing `exit_code != 0`).

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_model_diagnostics tests.test_health_check -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `src/model_diagnostics.py` and non-blocking summary in `src/health_check.py`**
  Use `shap.TreeExplainer` on the underlying tree estimator with deterministic stratified sampling (`seed=42`, `sample_size=10000`), `scipy.stats.ks_2samp` for KS, quantile-binned PSI with epsilon smoothing, and logistic calibration slope/intercept (`LogisticRegression` on logit). In `src/health_check.py`, read `outputs/models/model_diagnostics.json` if present and append an informational `ml_drift` check without modifying `exit_code` rules.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_model_diagnostics tests.test_health_check -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/model_diagnostics.py src/health_check.py tests/test_model_diagnostics.py tests/test_health_check.py
  git commit -m "feat: add SHAP interpretability, subgroup slice diagnostics, and post-scoring ML drift monitoring"
  ```

---

## Unit 2: Decision Science Loop — CQR Starter K Forecast, Empirical Bayes Hitters & Offline Policy Backtest

### Task 10: ML-Powered Starter Strikeout Forecast with Adaptive CQR Intervals

**Files:**
- Modify: `src/build_start_forecast.py:1-305`
- Test: `tests/test_start_forecast.py`

**Interfaces:**
- Consumes: `outputs/predictions/{whiff,hard_hit,run_value}_{oof_2025,val_predictions,test_predictions,recent_predictions}.parquet` (gracefully degrades to baseline-only if pitch prediction files are absent in minimal synthetic tests).
- Produces:
  - Extended `MODELS` including `negbin_glm` (`statsmodels` Negative Binomial GLM with `log(expected_bf)` offset) and `gbdt_poisson_k` (`LGBMRegressor(objective="poisson")` / `HistGradientBoostingRegressor(loss="poisson")`).
  - Adaptive locally-weighted conformal intervals (`adaptive_count_bounds(predicted_mean, scale, q_scaled)` using NegBin std scale $\sqrt{\hat{\mu} + \hat{\alpha}\hat{\mu}^2}$ calibrated on the independent 30% validation tail, guaranteed `0 <= lower_k <= upper_k`).
  - `crps_negbin` / empirical CRPS, theoretical NegBin Bayes 80% interval width benchmark, and game-clustered paired bootstrap 95% CI vs `recent_starts` in `outputs/forecast/model_manifest.json` and `evaluation.csv`.

- [ ] **Step 1: Write failing tests in `tests/test_start_forecast.py`**
  Pin:
  1. `test_pitch_model_features_are_strictly_prior_day_only` (same-day `xWhiff` / `stuff_plus` never leak into that day's starter feature vector).
  2. `test_adaptive_conformal_bounds_scale_with_expected_k_and_never_negative` (**Review Focus #4**: higher predicted K gets wider integer interval than low predicted K; `expected_bf=0` / `predicted_mean=0` produces valid integers `0 <= lower_k <= upper_k`; underdispersion clamps $\hat{\alpha} \ge 0$).
  3. `test_evaluation_manifest_includes_crps_bayes_width_and_bootstrap_ci` (strictly selected on validation selection slice; untouched test never influences selection or calibration).

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_start_forecast -v`
  Expected: FAIL.

- [ ] **Step 3: Upgrade `src/build_start_forecast.py`**
  - Extend `PregameHistory` to accumulate strictly prior-day pitch-model aggregates per pitcher (rolling 30d `expected_whiff_rate`, `expected_hard_hit_rate`, `stuff_plus`, `location_plus`, fastball velo trend, days rest) and handedness-split opponent K rate + prior-only park K factor.
  - Fit `negbin_glm` and `gbdt_poisson_k` strictly on 2025 OOF starts (`game_date <= train_end`), score chronologically on `validation` and `test`, select champion on validation selection slice (`< cut`), calibrate locally-scaled conformal quantile `q_scaled` on validation calibration slice (`>= cut`), and report `MAE`, `RMSE`, `CRPS`, `interval_coverage`, `mean_interval_width`, theoretical NegBin Bayes width, and bootstrap CI vs `recent_starts`.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_start_forecast -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/build_start_forecast.py tests/test_start_forecast.py
  git commit -m "feat: connect OOF pitch models into NegBin/Poisson GBDT starter K forecast with adaptive conformal intervals"
  ```

---

### Task 11: Validation-Gated Empirical Bayes Hitter Shrinkage

**Files:**
- Modify: `src/build_fantasy_hitters.py:156-263,320-368`
- Test: `tests/test_fantasy_hitters.py`

**Interfaces:**
- Produces:
  - `fit_empirical_bayes_priors(season_stats: dict, recent_stats: dict, league: dict) -> dict[str, dict]` (Method-of-Moments Beta-Binomial for `h/ab` and Gamma-Poisson for `r, hr, rbi, sb` per `pa`, returning `{prior_n, recent_weight}` per category).
  - `select_hitter_eb_weights_chronologically(cache, cutoff, validation_offsets=(63, 49)) -> dict[str, dict]` fitting and validating per-category recent blend weight $\lambda_k \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$ strictly on earlier chronological validation windows (distinct from the held-out evaluation windows `(35, 21, 7)`), falling back cleanly to season rate (`\lambda_k = 0.0`) whenever EB fails to improve validation MAE.

- [ ] **Step 1: Write failing tests in `tests/test_fantasy_hitters.py`**
  Pin:
  1. `test_mom_empirical_bayes_recovers_larger_prior_for_noisier_rare_events` (synthetic Beta-Binomial / Gamma-Poisson data produces finite positive `prior_n`, with larger `prior_n` when between-player variance is smaller).
  2. `test_mom_empirical_bayes_handles_underdispersion_and_zero_exposure` (**Review Focus #4**: when observed variance `<=` Poisson/Binomial sampling variance or players have 0 PA, returns safe finite upper-bound shrinkage without NaN/ZeroDivisionError).
  3. `test_validation_gate_falls_back_to_season_rate_when_recent_noise_hurts` (ensures held-out windows never tune parameters and noisy categories fall back cleanly to naive season rate).

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_fantasy_hitters -v`
  Expected: FAIL.

- [ ] **Step 3: Implement Empirical Bayes MoM & validation gate in `src/build_fantasy_hitters.py`**
  Replace hardcoded `(200, 100)` constants with `fit_empirical_bayes_priors` + chronological validation selection; persist learned per-category `prior_n`, `recent_weight`, and `adopted_eb` flag in `outputs/hitters/manifest.json` and `evaluation.json`.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_fantasy_hitters -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/build_fantasy_hitters.py tests/test_fantasy_hitters.py
  git commit -m "feat: replace hardcoded hitter priors with validation-gated Method-of-Moments Empirical Bayes"
  ```

---

### Task 12: Offline Decision / Policy Backtest & Evidence-Backed Draft Board Weights

**Files:**
- Create: `src/backtest_decisions.py`
- Modify: `dashboard/src/content/dashboard/draft-board.js:4-16` (only if validation-backed weights beat current weights cleanly)
- Test: `tests/test_backtest_decisions.py`, `dashboard/tests/mlb-draft-board.test.mjs`

**Interfaces:**
- Produces:
  - `src/backtest_decisions.py` CLI (`--config`, `--output outputs/models/policy_backtest.json`) running:
    1. `run_streaming_policy_backtest(...) -> dict`: weekly top-$K$ (`K = 3, 5, 10`) waiver-tier starter selection (excluding top-30 season-volume aces) over `2026-06-13..2026-09-03` comparing `naive_observed_k`, `heuristic_stream_score`, `model_k_forecast`, and `learned_ridge_policy` (fit strictly on `2026-03-25..2026-06-12`), reporting realized K, K-BB%, hard-hit rate, and delta-run-exp allowed with week-clustered paired bootstrap 95% CIs.
    2. `run_draft_board_cross_season_backtest(...) -> dict`: scores 2025 qualified pitchers (`>= 500` pitches) using original `draft-board.js` weights vs OOF `xWhiff` / `stuff_plus` / stability-weighted composite, evaluating 2026 Spearman $\rho$, top-quintile lift, and `breakout` / `regression` realized YoY whiff & K-rate changes.

- [ ] **Step 1: Write failing tests in `tests/test_backtest_decisions.py`**
  Pin:
  1. `test_streaming_backtest_excludes_top_volume_aces_and_computes_week_clustered_ci` (waiver pool strictly excludes top-volume aces computed from prior-only games; week-clustered bootstrap returns finite CIs).
  2. `test_learned_ridge_policy_fits_on_validation_only` (zero test-week labels passed into policy weight fitting).
  3. `test_draft_board_backtest_computes_spearman_and_quintile_lift_without_leakage` (2025 features strictly predict 2026 realized rates).

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_backtest_decisions -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `src/backtest_decisions.py`**
  Use `scipy.stats.spearmanr`, `sklearn.linear_model.RidgeCV` (on validation only), and `src.model_stats.cluster_bootstrap_metric_diff` (clustered by ISO week). Output compact JSON to `outputs/models/policy_backtest.json`.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_backtest_decisions -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/backtest_decisions.py tests/test_backtest_decisions.py
  git commit -m "feat: add offline streaming policy backtest and 2025-to-2026 draft board validation"
  ```

---

## Unit 3: Quasi-Experimental Causal Study, Cloud Full-Data Run & DS Portfolio Reframe

### Task 13: Quasi-Experimental Causal Inference Study (Pitch Arsenal Addition) & Audit Notebook

**Files:**
- Create: `src/causal_study.py`
- Create: `notebooks/build_causal_study_notebook.py`
- Test: `tests/test_causal_study.py`

**Interfaces:**
- Produces:
  - `src/causal_study.py` CLI (`--config`, `--output outputs/models/causal_study.json`) implementing:
    - Panel construction from `silver.fact_pitch` (`>= 300` pitches in both 2025 pre and 2026 post; treatment = new pitch with `usage_post >= 0.08`, `usage_pre < 0.02`, `>= 50` post pitches).
    - Propensity score estimation + 1:1 / k-NN caliper Mahalanobis/propensity matching on pre-period role, fastball velocity, whiff rate, hard-hit rate, age, and pitch volume, reporting pre- and post-matching `|SMD|` balance table.
    - Estimators: Two-way Fixed Effects DiD (pitcher-clustered SEs) + Doubly Robust AIPW on $\Delta\text{whiff\_rate}$ and $\Delta\text{run\_value\_per\_100}$ (plus velocity-controlled specification separating concurrent velocity gains).
    - Mandatory refutation suite: (1) 2025 H1 -> H2 pre-trend parallel trends test, (2) mid-2025 placebo treatment-date test, (3) negative-control outcome test (pre-to-post change in unrelated fastball release height / extension), and (4) E-value sensitivity bound.
  - `notebooks/build_causal_study_notebook.py` generating `notebooks/04_causal_pitching_study.ipynb` dynamically from `causal_study.json`.

- [ ] **Step 1: Write failing tests in `tests/test_causal_study.py`**
  Pin:
  1. `test_did_and_aipw_recover_known_synthetic_treatment_effect` (on a synthetic 2-period panel with confounding and true ATT `+0.030`, both DiD and AIPW recover `+0.030` within tolerance while reducing post-match max `|SMD|`).
  2. `test_refutation_suite_returns_null_on_placebo_and_negative_control` (placebo date and negative control produce non-significant estimates; E-value >= 1.0).
  3. `test_balance_and_common_support_drop_unmatched_outliers` (out-of-support units excluded cleanly with counts logged).

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_causal_study -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `src/causal_study.py` and `notebooks/build_causal_study_notebook.py`**
  Use `statsmodels` OLS with `cov_type="cluster"` (clustered on `pitcher_id`) for DiD, cross-fitted logistic/ridge AIPW with influence-function SEs, and clean JSON serialization.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/python -m unittest tests.test_causal_study -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/causal_study.py notebooks/build_causal_study_notebook.py tests/test_causal_study.py
  git commit -m "feat: add DiD/AIPW causal inference study for pitch arsenal addition with refutation suite"
  ```

---

### Task 14: Cloud VM Full-Data Execution (1.4M+ Pitches), Evidence Export & Merged Dashboard Integration

**Files:**
- Create: `src/export_ds_evidence.py`
- Create: `evidence/ds-evaluation/*.json` (generated compact summaries, `< 500 KB` total)
- Modify: `src/build_dashboard_snapshot.py` (add compact `model_diagnostics`, `stuff_location_leaderboard`, `policy_backtest`, `causal_study` queries under payload budget)
- Modify: `dashboard/src/content/dashboard/DashboardContent.jsx` & `dashboard/src/content/dashboard/i18n.js` (render compact DS diagnostics, Stuff+/Location+ table, policy backtest, and causal summary cards in `Models` tab)
- Modify: `dashboard/src/data.json` (merged preserving all 272 live forecast records and in-season schedules)
- Modify: `notebooks/02_whiff_model_evaluation.ipynb`, `notebooks/03_hard_hit_model_evaluation.ipynb`, `notebooks/04_causal_pitching_study.ipynb`
- Modify (only if Unit 2 validation backs weight update): `dashboard/src/content/dashboard/draft-board.js`

**Interfaces:**
- Produces: Versioned `evidence/ds-evaluation/` manifests (`model_evaluation_summary.json`, `model_diagnostics.json`, `start_forecast_summary.json`, `hitter_eb_validation.json`, `policy_backtest.json`, `causal_study.json`), regenerated dynamic audit notebooks, and updated `dashboard/src/data.json` passing all payload and integrity budgets.

- [ ] **Step 1: Implement `src/export_ds_evidence.py`**
  Collects compact, schema-validated JSON summaries from `outputs/models/`, `outputs/forecast/`, `outputs/hitters/`, and `outputs/predictions/` into `evidence/ds-evaluation/`, asserting total directory size `< 500,000` bytes and zero NaN/Infinity values.

- [ ] **Step 2: Run full 4-Unit pipeline on cloud VM `2026-09-22` DuckDB (1.4M+ pitches)**
  ```bash
  .venv/bin/python -m src.train_whiff_model --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.train_hard_hit_model --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.train_run_value_model --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.score_pitch_models --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.model_release --config config/cloud_pinned_2026_09_22.json --action publish
  .venv/bin/python -m src.model_diagnostics --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.build_fantasy_pitcher_radar --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.build_matchup_stream_planner --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.build_start_forecast --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.build_fantasy_hitters --config config/cloud_pinned_2026_09_22.json --evaluate
  .venv/bin/python -m src.backtest_decisions --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.causal_study --config config/cloud_pinned_2026_09_22.json
  .venv/bin/python -m src.export_ds_evidence --config config/cloud_pinned_2026_09_22.json
  ```
  Inspect every single printed metric, bootstrap CI, calibration bin, CQR width, hitter EB table, policy backtest, and causal refutation table before touching dashboard or docs (`pstack: principle-explain-the-number`).

- [ ] **Step 3: Regenerate all three audit notebooks dynamically from real full-data manifests**
  ```bash
  .venv/bin/python notebooks/build_whiff_model_notebook.py
  .venv/bin/python notebooks/build_hard_hit_model_notebook.py
  .venv/bin/python notebooks/build_causal_study_notebook.py
  ```

- [ ] **Step 4: Merge upgraded queries into `dashboard/src/data.json` and update Dashboard `Models` workspace**
  - Run `.venv/bin/python -m src.build_dashboard_snapshot --config config/cloud_pinned_2026_09_22.json --merge-existing-snapshot` (**Review Focus #5**: verify 272 `starter_forecast_history` rows and non-empty `matchup_stream_planner`/`hitter_schedule` are preserved).
  - Add compact SHAP group importance, slice error summary, ML drift status, Stuff+/Location+ leaderboard, CQR K-forecast comparison, and causal study cards in `DashboardContent.jsx` + bilingual labels in `i18n.js`.
  - If Unit 2 cross-season validation proves improved Draft Board weights, update `DRAFT_RULES.weights` in `draft-board.js` with comments linking `evidence/ds-evaluation/policy_backtest.json` and update `dashboard/tests/mlb-draft-board.test.mjs`.

- [ ] **Step 5: Verify dashboard build, protected runtime, payload budgets, and tests**
  ```bash
  (cd dashboard && npm run verify:runtime && npm run build)
  node scripts/check_dashboard_payload.mjs
  node scripts/run_mlb_dashboard_tests.mjs
  .venv/bin/python -m unittest tests.test_dashboard_model_snapshot -v
  ```
  Expected: Build passes, payload strictly under all limits in `config/dashboard_performance.json`, all MLB dashboard and snapshot tests pass.

- [ ] **Step 6: Commit**
  ```bash
  git add src/export_ds_evidence.py src/build_dashboard_snapshot.py evidence/ds-evaluation/ notebooks/ dashboard/src/
  git commit -m "feat: publish full-data DS evaluation evidence, regenerated notebooks, and merged dashboard diagnostics"
  ```

---

### Task 15: DS-First Portfolio Narrative (`pstack: unslop`), CI Numeric Consistency Gate & Final Verification

**Files:**
- Create: `docs/DATA_SCIENCE.md`
- Modify: `README.md` (strictly English-only!)
- Modify: `docs/PORTFOLIO.md` (split into Data Science Track + Data Engineering Track; synchronize pitch counts)
- Modify: `tests/test_portfolio_evidence.py`

**Interfaces:**
- Produces:
  - `docs/DATA_SCIENCE.md` documenting every measured result with exact CIs, limits, and reproducible commands.
  - Updated `README.md` (English-only) and `docs/PORTFOLIO.md` (bilingual) with dedicated Data Science resume bullets backed by `evidence/ds-evaluation/`.
  - Automated CI assertions in `tests/test_portfolio_evidence.py` locking numeric parity between `evidence/ds-evaluation/*.json`, `README.md`, `docs/DATA_SCIENCE.md`, `docs/PORTFOLIO.md`, and `notebooks/02..04*.ipynb`.

- [ ] **Step 1: Write failing evidence-consistency tests in `tests/test_portfolio_evidence.py`**
  Pin:
  1. `test_ds_evidence_manifests_exist_and_stay_compact` (`evidence/ds-evaluation/` contains all 6 JSON files, total `< 500 KB`).
  2. `test_readme_and_docs_match_ds_evidence_metrics` (champion ROC AUC, log-loss, bootstrap CI bounds, Stuff+ metrics, CQR MAE/width, and causal ATT in `README.md` and `docs/DATA_SCIENCE.md` match `evidence/ds-evaluation/` verbatim).
  3. `test_notebooks_have_zero_stale_hardcoded_metrics` (each notebook's TL;DR matches `evidence/ds-evaluation/` champion name and test log-loss).
  4. `test_portfolio_has_separate_ds_and_de_resume_tracks` and existing `test_readme_language_claim_matches_english_only_readme` passes.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/python -m unittest tests.test_portfolio_evidence -v`
  Expected: FAIL.

- [ ] **Step 3: Author `docs/DATA_SCIENCE.md` and update `README.md` & `docs/PORTFOLIO.md`**
  Apply `pstack: unslop` rules (active voice, concrete measured numbers + 95% CIs, explicit limits and null/negative findings reported honestly, zero filler prose, strictly English-only `README.md`).

- [ ] **Step 4: Run complete end-to-end verification suite (`verification-before-completion`)**
  ```bash
  .venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
  .venv/bin/python run_pipeline.py --mode full --workflow daily --dry-run
  .venv/bin/python run_pipeline.py --mode full --workflow retrain --dry-run
  .venv/bin/python -m src.health_check --config config/cloud_pinned_2026_09_22.json --max-age-days 120
  node scripts/run_mlb_dashboard_tests.mjs
  node scripts/check_dashboard_payload.mjs
  (cd dashboard && npm run verify:runtime && npm run build)
  git status --short
  ```
  Expected: Every single test, contract, dry-run, health check, payload check, and build passes cleanly with zero untracked data/model artifacts staged.

- [ ] **Step 5: Commit**
  ```bash
  git add docs/DATA_SCIENCE.md README.md docs/PORTFOLIO.md tests/test_portfolio_evidence.py
  git commit -m "docs: add Data Science methodology guide, DS/DE resume tracks, and CI evidence parity checks"
  ```
