# MLB Pitch Analytics — Data Science Portfolio Upgrade Design

Date: 2026-12-23
Status: Ready for approval (incorporates Builder Check resolutions and user decisions)
Methodology: `pstack` (Lauren Tan / `@poteto`: `/interrogate`, `/sharpen`, `Subtract Before You Add`, `Explain the Number`, `Attack the Premise`, `Prove It Works`) + `superpowers` (`brainstorming` → `writing-plans` → TDD → `verification-before-completion`)

---

## 1. Intent and Why

`Chuanris/mlb-pitch-analytics` already demonstrates strong Data Engineering and Analytics Engineering practices (DuckDB/dbt medallion warehouse, Airflow 3 DAG, PostgreSQL OLTP companion, Terraform/BigQuery contracts, 6-job CI, observability, and official MLB feed reconciliation). However, direct `pstack /interrogate` probes against the live repository snapshot (`dashboard/src/data.json`), notebooks, and source code proved seven concrete Data Science gaps:

1. **No statistical uncertainty / parsimony gate in model selection (F1):** The hard-hit champion (`rolling_form_pitch_type_matchup`, test log-loss `0.59387`) performs worse on the untouched test split than the simpler `rolling_form_pitch_type` (`0.59380`), and `train_hard_hit_model.py` has no probability calibration gate.
2. **Stale, contradicting audit notebooks (F2):** `notebooks/02_whiff_model_evaluation.ipynb` and `notebooks/03_hard_hit_model_evaluation.ipynb` hardcode outdated test dates and metrics; `03_hard_hit_model_evaluation.ipynb` explicitly claims matchup features are excluded from the champion even though they are included.
3. **Hitter smoothing heuristic loses to naive baseline (F3):** `src/build_fantasy_hitters.py` hardcodes `(200 PA league prior, 100 PA player prior)` for all 5 categories, causing `HR` (`+0.0056` MAE) and `SB` (`+0.0192` MAE) to lose to naive season averages across 895 player-weeks.
4. **Disconnected pregame starter K forecast with low lift and wide intervals (F4):** Across 204 live observed starts, `src/build_start_forecast.py` achieves `1.9538` MAE (only `+0.162 K` better than a constant `4.80 K` mean) with a `5.51 K` mean 80% interval width, and never uses pitch-level `xWhiff` or `xHardHit`.
5. **High-probability whiff calibration bias (F5):** Even after Platt scaling (`ECE = 0.0109`), bins 6 and 7 overpredict whiff probability by `3.5 pp` and `3.3 pp`.
6. **Unvalidated heuristic weights and real pitcher identity bug (F6):** `model_leaderboards.csv` drops `pitcher_id`, forcing name-based joins in `dashboard/src/content/dashboard/draft-board.js` where a real 2026 name collision exists (`Marte, Yunior` → MLB IDs `805074`, `628708`). Across 321 qualified pitchers (2025→2026), observed `hard_hit_rate` ($r = 0.401$) is far noisier than `whiff_rate` ($r = 0.772$), `zone_rate` ($r = 0.648$), and `chase_rate` ($r = 0.552$), yet Draft Board weights raw `hard_hit_rate` at 25%.
7. **Zero implementation of core DS pillars (F7):** Zero SHAP/permutation interpretability, zero paired cluster bootstrap CIs, zero subgroup slice error analysis, zero ML feature/calibration drift monitoring, zero offline decision/policy backtesting, zero quasi-experimental causal inference, and zero DS resume bullets in `docs/PORTFOLIO.md` (which also still cites `1,355,356` pitches vs `README.md`'s `1,403,065`).

**Success criterion:** Execute a full 4-Unit upgrade entirely inside this remote Antigravity cloud VM (zero data stored on the user's local computer), preserving the existing in-season `2026-09-22` snapshot evidence and all six Data Platform CI jobs, while delivering verifiable, interview-ready Data Science code, manifests, diagnostics, backtests, and causal analysis.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Eliminate all verified contradictions and defects (F1–F7) first (`Subtract Before You Add`).
- Upgrade pitch-level modeling with physics/handedness features, Empirical Bayes shrinkage, 2025 out-of-fold (OOF) predictions, Stuff+/Location+/Pitching+ Expected Run Value modeling, non-parametric calibration comparison, LightGBM vs HGB comparison, game-clustered paired bootstrap CIs, SHAP/grouped permutation interpretability, subgroup error slices, and post-scoring 2025→2026 ML drift monitoring.
- Close the ML-to-decision loop: feed strictly out-of-sample pitch-model skills into a count-distribution / Conformalized Quantile Regression (CQR) starter K forecaster, replace hardcoded hitter priors with validation-gated Empirical Bayes priors, and validate streaming and draft-board rankings via offline policy backtesting.
- Add one rigorous, reproducible quasi-experimental causal inference study grounded directly in the Statcast dataset (`new_pitch` arsenal adoption).
- Restructure portfolio documentation (`docs/DATA_SCIENCE.md`, `README.md`, `docs/PORTFOLIO.md`) with separate Data Science and Data Engineering tracks, with CI-enforced numeric consistency.
- Run all full-data extractions, DuckDB builds, trainings, and experiments inside this remote Antigravity cloud VM (`4 vCPU`, `15 GiB RAM`, `85 GiB free disk`), committing only code, compact `evidence/ds-evaluation/` manifests, regenerated notebooks, and merged dashboard snapshot updates.

### Non-Goals
- Storing Statcast Parquet files, DuckDB, or `.joblib` models on the user's local machine or committing them to Git.
- Deploying a live production API server or paying for managed cloud infrastructure (GCP apply remains optional and out of scope).
- Rebuilding `dashboard/src/data.json` as an empty offseason `2026-09-27` snapshot or discarding the 272 archived live pregame forecasts.
- Modifying `dashboard/protected-runtime.json`, `dashboard/package.json`, `config/observability.json`, or the 15-task daily Airflow DAG topology.

### Anti-Goals (Failure even if code runs)
- Tuning hyperparameters, calibrators, EB priors, or feature selection on the untouched chronological test set (`2026-06-13`..`2026-09-03`).
- Claiming model lift without a game-clustered paired bootstrap 95% confidence interval.
- Hardcoding evaluation metrics or dates into markdown/notebooks so they drift from JSON manifests again.
- Breaking temporal leakage hygiene (same-game features, future targets, or in-sample 2025 pitch scores leaking into Unit 2 training/validation).
- Exceeding the dashboard payload budgets in `config/dashboard_performance.json` (`snapshot_max_bytes: 44,000,000`, `built_html_max_bytes: 47,200,000`, `built_html_gzip_max_bytes: 3,750,000`).

---

## 3. Global Constraints & Resolved Decisions

### User-Confirmed Decisions
1. **Scope:** Full 4-Unit upgrade (Unit 0 → Unit 1 → Unit 2 → Unit 3).
2. **Cloud Execution Environment:** Run directly inside this remote Antigravity Linux cloud VM (requires user to enable Turbo mode or allowlist `pypi.org`, `files.pythonhosted.org`, `baseballsavant.mlb.com`, `statsapi.mlb.com`, `api.open-meteo.com`). Zero data is installed or stored on the user's local machine.
3. **Offseason Snapshot Preservation (`2026-09-22` cutoff + merge mode):**
   - Pin the cloud full-data extraction cutoff to `2026-09-22` (matching the existing reviewed snapshot's `data_through: 2026-09-22` and `1,403,065` cleaned Silver pitches).
   - Add an explicit `--merge-existing-snapshot` mode to `src/build_dashboard_snapshot.py` that preserves the existing in-season live queries (`starter_forecast_history` with its 272 archived live starts, `starter_live_monitor`, `starter_forecasts`, `matchup_stream_planner`, `hitter_schedule`, `fantasy_hitters`, `hitter_metadata`, `pitch_summary`, `location_density`) while updating model evaluation, calibration, leaderboards (with `pitcher_id`), pitch predictions, starter forecast backtest evaluation, hitter rate validation, and new compact DS diagnostic/backtest/causal queries. This preserves all 272 live forecast records and keeps `test_dashboard_model_snapshot.py` and Pages smoke checks green during the offseason.

### Builder-Check Engineering Calls (Accepted)
1. **2025 Out-of-Fold (OOF) Pitch Predictions (zero in-sample leakage):** During `--workflow retrain`, `whiff`, `hard_hit`, and `run_value` trainers generate 5-fold pitcher-grouped OOF predictions across 2025 (`outputs/predictions/*_oof_2025.parquet`) plus validation (`2026-03-25..2026-06-12`) and test (`2026-06-13..2026-09-03`) predictions. Unit 2's `build_start_forecast.py` trains `negbin_glm` / `gbdt_poisson_k` strictly on 2025 OOF starts (~4,800 starts), selects and CQR-calibrates on 2026 validation, and evaluates once on untouched 2026 test. Unit 2's 2025→2026 Draft Board cross-season validation uses strictly OOF 2025 `xWhiff`/`Stuff+`.
2. **Daily 12-Module / 15-Task DAG Contract Preserved:** `src/train_run_value_model.py` is integrated into `--workflow retrain`, `src/model_release.py`, `src/artifact_lineage.py`, and `src/score_pitch_models.py` (extending `TARGETS` with `"run_value"`). Consequently, `run_pipeline.py --mode full --workflow daily` keeps its exact 12 canonical modules and `orchestration/scripts/assert_dag_contract.py` stays 100% unchanged and green.
3. **Protected Runtime Untouched:** `dashboard/protected-runtime.json` and `dashboard/package.json` are NOT modified. Add a root test runner script `scripts/run_mlb_dashboard_tests.mjs` (invoked by CI and documented in `README.md`) that runs all MLB dashboard, snapshot, and payload tests cleanly with exit code 0.
4. **Pre-Registered Test Hypotheses (No Test Tuning):** All quantitative targets on the untouched test set (`max_bin_abs_error < 0.020`, CQR interval width `< 5.0 K` vs. Negative Binomial Bayes lower bound, 5/5 hitter EB categories) are pre-registered hypotheses, NOT hard tuning gates. Every selection and fallback decision (including per-category fallback to season rate for Hitters EB) runs strictly on chronological validation; untouched test results are reported verbatim.
5. **Post-Scoring Non-Blocking ML Drift:** Do NOT modify `config/observability.json` (preserving the SQLite scope hash and all `tests/test_observability.py` contracts) and do NOT add blocking drift checks to pre-training `validate_data.py`. Compute PSI/KS feature drift and rolling calibration slope/intercept post-scoring in `src/model_diagnostics.py` (`outputs/models/model_diagnostics.json`) and surface a non-blocking informational summary in `src/health_check.py`.
6. **Unit 3 Causal Inference Topic:** Default to **Topic A** — causal effect of pitch arsenal addition (`new_pitch`, e.g., Sweeper/Offspeed added at `>= 8%` usage after `< 2%` prior usage) on whiff rate and expected run value per 100 pitches, directly testing the premise of the Draft Board's `new_pitch` signal.

### Fixed Technical Boundaries
- **Python:** 3.12; pin new DS libraries (`lightgbm`, `scipy`, `statsmodels`, `shap`) in `requirements.txt` (compatible with `ci.yml`'s `python-and-pipeline-contracts` job).
- **Fixed chronological split (`config/pipeline_config.json`):** `train_end = 2025-09-28`, `validation_start = 2026-03-25`, `test_start = 2026-06-13`, `test_end = 2026-09-03`.
- **Dashboard payload budget (`config/dashboard_performance.json`):** `snapshot_max_bytes <= 44,000,000`, `built_html_max_bytes <= 47,200,000`, `built_html_gzip_max_bytes <= 3,750,000`, `pitch_summary_max_bytes <= 33,000,000`, `pitch_summary_max_rows <= 75,000`.

---

## 4. Approaches Considered

1. **Approach A — Applied ML / Modeling DS Only (Units 0 + 1 + 2a):** Deepens pitch modeling, SHAP, drift, and CQR K-forecasting, but leaves Product DS / offline policy evaluation and causal inference unaddressed.
2. **Approach B — Product DS / Decision Science Only (Units 0 + 2 + 3):** Strong on Empirical Bayes, policy backtesting, and causal inference, but leaves pitch-level physics features, Stuff+/Location+, SHAP, and ML drift thin.
3. **Approach C — Full 4-Unit Integrated DS Upgrade (Selected):** Executes Unit 0 (Subtract & Fix) → Unit 1 (Modeling Depth, Stuff+/Location+, SHAP, Slices & Drift) → Unit 2 (OOF-Fed CQR Forecast, Validation-Gated EB Hitters & Offline Policy Backtest) → Unit 3 (Quasi-Experimental Causal Study & DS Portfolio Reframe). Each Unit ships independently tested, verifiable deliverables and compact versioned JSON manifests under `evidence/ds-evaluation/`.

---

## 5. Architecture & Detailed Design by Unit

### Unit 0: Subtract Before You Add — Integrity, Contracts & Bug Fixes

**Scope:** Resolve F1, F2, F6 identity bug, F7 tree-imputation bug, documentation count mismatches, and clean MLB dashboard test execution.

1. **Statistical Uncertainty & Parsimony Gate (`src/model_stats.py`):**
   - `cluster_bootstrap_metric_diff(y_true, pred_a, pred_b, cluster_ids, metric_fn, n_boot=1000, seed=42) -> dict`: game-clustered (`game_pk`) paired bootstrap returning `diff`, `ci_low`, `ci_high`, `p_value`, `n_clusters`, and `is_significant`.
   - `select_champion_with_parsimony(metrics_by_model, val_predictions, y_val, cluster_ids, complexity_rank, min_improvement=0.0, n_boot=1000, seed=42) -> tuple[str, dict]`: promotes a higher-complexity candidate over a simpler model ONLY if the paired cluster bootstrap 95% CI upper bound on validation log-loss difference `(complex - simple)` is strictly `< -min_improvement`.
   - Shared probability calibration utilities (`fit_platt_calibrator`, `apply_platt_calibrator`, `fit_beta_calibrator`, `apply_beta_calibrator`, `fit_isotonic_calibrator`, `apply_isotonic_calibrator`, and `select_validation_calibrator`).
2. **Fix Tree Imputation & Add Hard-Hit Calibration:**
   - Remove `SimpleImputer(strategy="median")` from `build_gradient_pipeline` in `src/train_whiff_model.py` so `HistGradientBoostingClassifier` routes NaNs natively (retain `SimpleImputer` in `build_logistic_pipeline`).
   - Wire `select_champion_with_parsimony` and `select_validation_calibrator` into both `src/train_whiff_model.py` and `src/train_hard_hit_model.py`, and apply `hard_hit_probability_calibrator.joblib` in `src/score_pitch_models.py` when accepted.
3. **Fix Pitcher Identity Key (`pitcher_id`):**
   - Output `pitcher_id` (nullable int for `Pitcher`, null for `Pitch type`) in `src/score_pitch_models.py::leaderboard_rows` → `model_leaderboards.csv` → `src/build_dashboard_snapshot.py`.
   - Update `dashboard/src/content/dashboard/draft-board.js::whiffModelLookup` to join by `String(row.pitcher_id)` first, falling back to name+team only when `pitcher_id` is absent.
4. **Dynamic Audit Notebooks & CI Evidence Sync:**
   - Refactor `notebooks/build_whiff_model_notebook.py` and `notebooks/build_hard_hit_model_notebook.py` to render TL;DR numbers and dates programmatically from `outputs/models/*_model_metrics.json` (or `evidence/ds-evaluation/` fallback).
   - Add snapshot merge mode (`--merge-existing-snapshot`) to `src/build_dashboard_snapshot.py` and `--end-date-override` (or config cutoff `2026-09-22` for pinned rebuilds) so cloud runs preserve the 272 archived live forecasts and in-season schedules.
   - Add `scripts/run_mlb_dashboard_tests.mjs` without touching `dashboard/protected-runtime.json` or `dashboard/package.json`.
   - Extend `tests/test_portfolio_evidence.py` to enforce numeric consistency across `README.md`, `docs/PORTFOLIO.md`, notebooks, and `evidence/ds-evaluation/`.

---

### Unit 1: Modeling Depth — Physics Features, Stuff+/Location+, OOF, Interpretability & Drift

**Scope:** Deepen pitch modeling (`sql/01_build_silver.sql`, `sql/02_build_gold.sql`, `src/train_whiff_model.py`, `src/train_hard_hit_model.py`, new `src/train_run_value_model.py`, `src/score_pitch_models.py`, `src/model_release.py`, new `src/model_diagnostics.py`, `src/health_check.py`).

1. **Baseball Physics, Handedness & Pregame Fastball Baseline (`sql/01_build_silver.sql` & `sql/02_build_gold.sql`):**
   - Retain `delta_run_exp` in `silver.fact_pitch` (explicitly kept in `FORBIDDEN_LEAKAGE_COLUMNS` for whiff and hard-hit models; used strictly as target in `gold.training_pitch_run_value`).
   - Add handedness-mirrored & spatial geometry features:
     - `same_hand_flag`, `plate_x_batter_rel`, `pfx_x_arm_side`, `dist_from_zone_edge`, `tunnel_release_delta`.
   - Add pregame-frozen pitcher primary fastball baseline (computed solely from games strictly prior to current `game_pk` via the same `*_game_event_number = 1` snapshot pattern) to compute `velo_diff_vs_ff`, `ivb_diff_vs_ff`, `hb_diff_vs_ff`.
   - Add SQL leakage gates in `src/validate_data.py` proving fastball baseline differentials and rolling histories never change within a player-game.
   - Compute Empirical Bayes shrunk rolling features inside a scikit-learn `Transformer` (`EmpiricalBayesRollingTransformer` in `src/model_stats.py`) fit strictly on `train` so `league_prior` and shrinkage strength never touch validation or test labels.
2. **Model Families, Non-Parametric Calibration & 5-Fold 2025 OOF:**
   - Add `LightGBM` (`LGBMClassifier`) candidates alongside `HistGradientBoostingClassifier` using 3-fold expanding-window chronological CV inside 2025 for hyperparameter selection; select final champion via `select_champion_with_parsimony` on chronological validation (`2026-03-25..2026-06-12`).
   - Evaluate Platt vs. Beta vs. Isotonic calibration on the 70/30 chronological validation split (tracking log-loss, ECE, and max-bin absolute residual; pre-registered hypothesis: `max_bin_abs_error < 0.020` on untouched test).
   - Generate 5-fold pitcher-grouped OOF predictions on 2025 (`outputs/predictions/{whiff,hard_hit,run_value}_oof_2025.parquet`) during `--workflow retrain` so Unit 2 has strictly out-of-sample 2025 scores.
3. **Stuff+ / Location+ / Pitching+ Expected Run Value Model (`src/train_run_value_model.py`):**
   - Target: pitch-level `delta_run_exp` from `gold.training_pitch_run_value` (`WHERE delta_run_exp IS NOT NULL`), evaluated on RMSE and $R^2$ over the identical chronological split.
   - Train nested models: **Stuff** (kinematics/release/fastball-diffs + pitcher handedness, zero plate location/count/player priors), **Location** (count, handedness matchup, `plate_x_batter_rel`, `normalized_plate_z`, `dist_from_zone_edge`, pitch family, location delta), and **Pitching+** (Stuff + Location + sequencing).
   - Standardize out-of-sample predictions to `100` mean / `10` SD (`stuff_plus`, `location_plus`, `pitching_plus`, higher = better run prevention), wire into `src/score_pitch_models.py` (`TARGETS["run_value"]`) and `src/model_release.py` (`FEATURE_FILES` + release receipts).
4. **Interpretability, Slice Error Analysis & Post-Scoring ML Drift (`src/model_diagnostics.py`):**
   - **SHAP & Grouped Permutation Importance:** Exact `TreeExplainer` SHAP values on a deterministic stratified 10,000-row test sample + grouped permutation log-loss importance decomposing **Stuff vs. Location vs. Sequencing vs. Context vs. Prior Form**.
   - **Subgroup Slice Error Analysis:** Log-loss, ROC-AUC, ECE, calibration slope/intercept across cold-start sample tiers (`0`, `1–50`, `51–199`, `200`), pitch families, count states, and `tracking_regime` (`PRE_2026_TRACKING` vs. `2026_ABS_ALIGNMENT`).
   - **Post-Scoring ML Drift:** Feature PSI and two-sample KS statistics (`2025 train` → `2026 val` → `2026 test` → `latest 30d`) on `release_speed`, `release_spin_rate`, `plate_x`, `plate_z`, `normalized_plate_z`, `in_zone_flag`, plus monthly calibration slope/intercept. Write compact `outputs/models/model_diagnostics.json` (and copy compact summary to `evidence/ds-evaluation/model_diagnostics.json`) and surface as a non-blocking informational section in `src/health_check.py`.

---

### Unit 2: Decision Science Loop — CQR Starter K Forecast, Empirical Bayes Hitters & Offline Policy Backtest

**Scope:** Connect strictly out-of-sample pitch-model outputs to pregame forecasts and validate decision value (`src/build_start_forecast.py`, `src/build_fantasy_hitters.py`, new `src/backtest_decisions.py`, `dashboard/src/content/dashboard/draft-board.js`).

1. **ML-Powered Starter Strikeout Forecast with Adaptive CQR Intervals (`src/build_start_forecast.py`):**
   - Consume strictly out-of-sample prior-game pitch-model aggregates (2025 OOF for 2025 training starts; validation/test/recent scored parquets for 2026): rolling 30d `expected_whiff_rate`, `expected_hard_hit_rate`, `stuff_plus`, `location_plus`, fastball velocity trend (last 3 starts vs. prior season), `expected_batters_faced`, `pitcher_days_rest`, handedness-split `opponent_k_rate`, and prior-only `park_k_factor`.
   - Fit `negbin_glm` (Negative Binomial GLM with `log(expected_bf)` offset) and `gbdt_poisson_k` (Poisson GBDT) strictly on 2025 starts (~4,800 starts); select champion against `league_mean`, `recent_starts`, and `workload_opponent` on 2026 validation selection slice (`2026-03-25`..70% cut).
   - Replace fixed global conformal radius with **Conformalized Quantile Regression (CQR)** / locally-weighted NegBin-scaled conformal intervals calibrated on the independent 30% validation tail.
   - Report `MAE`, `RMSE`, `CRPS`, `interval_coverage`, `mean_interval_width`, theoretical NegBin Bayes width benchmark, and game-clustered paired bootstrap 95% CI vs. `recent_starts` on untouched test (`2026-06-13..2026-09-03`).
2. **Validation-Gated Empirical Bayes Hitter Shrinkage (`src/build_fantasy_hitters.py`):**
   - Implement Method-of-Moments Empirical Bayes (`fit_empirical_bayes_priors`): Beta-Binomial MoM for `H / AB` and Gamma-Poisson MoM for `R, HR, RBI, SB` per `PA`, plus validation-selected recent-window blend weight $\lambda_k \in [0, 1]$ per category fit strictly on earlier chronological windows.
   - Validation gate: adopt EB rate for category $k$ only when it beats naive season rate on chronological validation; otherwise cleanly fall back to season rate (`\lambda_k = 0`).
3. **Offline Decision / Policy Backtest (`src/backtest_decisions.py`):**
   - **Streaming Policy Backtest (`2026-06-13..2026-09-03`):** Simulate weekly top-$K$ (`K = 3, 5, 10`) waiver-tier starter selection (excluding top-30 season-volume aces) comparing: (1) `naive_observed_k`, (2) `heuristic_stream_score` (original `65/25/10`), (3) `model_k_forecast`, and (4) `learned_ridge_policy` (weights fit on 2026 validation only). Report realized strikeouts, K-BB%, hard-hit allowed, and delta-run-exp allowed with week-clustered bootstrap 95% CIs.
   - **Draft Board Cross-Season Validation (2025 → 2026):** Score 2025 qualified pitchers using original `draft-board.js` weights vs. OOF Stuff+/xWhiff/EB-shrunk weights; evaluate 2026 Spearman $\rho$, top-quintile lift, and realized 2026 skill change for `breakout`/`regression` labels. Update `draft-board.js` weights only with validation-backed, documented evidence.

---

### Unit 3: Quasi-Experimental Causal Study & DS Portfolio Reframe

**Scope:** Deliver one rigorous causal study (`src/causal_study.py`, `notebooks/04_causal_pitching_study.ipynb`), wire compact DS diagnostics into the merged dashboard snapshot, and publish a DS-first portfolio narrative (`docs/DATA_SCIENCE.md`, `README.md`, `docs/PORTFOLIO.md`).

1. **Causal Inference Study — Arsenal Addition (`src/causal_study.py` & `notebooks/04_causal_pitching_study.ipynb`):**
   - **Research Question:** Does adopting a new pitch type (`usage_post >= 0.08`, `usage_pre < 0.02`, `>= 50` pitches) causally improve pitcher `whiff_rate` and `run_value_per_100`, or is the Draft Board `new_pitch` breakout signal driven by selection bias / concurrent velocity gains?
   - **Identification & Estimation:**
     - Pitcher-period panel (2025 pre vs. 2026 post, `>= 300` pitches in each period).
     - Propensity-score / Mahalanobis matching on pre-period role, fastball velocity, whiff rate, hard-hit rate, age, and pitch volume with common support and strict covariate balance reporting (`|SMD| < 0.10` before vs. after matching).
     - Two-way fixed effects Difference-in-Differences (DiD) with pitcher-clustered SEs + Doubly Robust (AIPW) estimator on outcome change.
   - **Mandatory Refutation Suite:**
     1. Pre-trend parallel trends test (2025 H1 → 2025 H2 trajectory difference between eventual adopters and matched controls).
     2. Placebo treatment-date test (pseudo-adoption at mid-2025; expect null).
     3. Negative-control outcome test (e.g., fastball release height / unrelated kinematic covariate; expect null).
     4. Unobserved confounding sensitivity analysis (E-value / Rosenbaum bound) + honest interpretation regardless of whether the ATT is significant or null.
2. **Evidence Manifests, Dashboard Integration & `pstack: unslop` Portfolio Reframe:**
   - Persist compact, auditable JSON summaries (`< 500 KB` total) under `evidence/ds-evaluation/` (`model_evaluation_summary.json`, `model_diagnostics.json`, `start_forecast_summary.json`, `hitter_eb_validation.json`, `policy_backtest.json`, `causal_study.json`).
   - Merge compact DS tables into `dashboard/src/data.json` via `--merge-existing-snapshot` and render them in the Dashboard `Models` workspace (SHAP group bars, slice error table, drift badge, CQR K-forecast comparison, policy backtest table) while passing `scripts/check_dashboard_payload.mjs` and `scripts/run_mlb_dashboard_tests.mjs`.
   - Author `docs/DATA_SCIENCE.md` and reorganize `README.md` + `docs/PORTFOLIO.md` into distinct **Data Science Track** and **Data Engineering Track** sections with CI-enforced numeric parity (`tests/test_portfolio_evidence.py`).

---

## 6. Design Decisions Left to Builder

- Exact LightGBM hyperparameter search grid within the 3-fold expanding-window chronological CV and thread counts.
- Internal helper decomposition inside `src/model_stats.py`, `src/model_diagnostics.py`, `src/backtest_decisions.py`, and `src/causal_study.py`, provided public CLI entry points, artifact schemas, and verification tests match this specification.
- Exact React card layout for the new diagnostics views in `dashboard/src/content/dashboard/DashboardContent.jsx`, subject to `config/dashboard_performance.json` budgets and bilingual `i18n.js` parity.
