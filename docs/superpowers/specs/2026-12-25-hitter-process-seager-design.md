# V2 Design Specification: Modern Hitter Modeling (`Process+`, SEAGER Swing Decisions, Bat Tracking & Conditional Empirical Bayes)

- **Date:** 2026-12-25
- **Repository:** `Chuanris/mlb-pitch-analytics` (`/home/antigravity/Chuanris/mlb-pitch-analytics`)
- **Branch (for implementation):** `feat/hitter-process-seager`
- **Pinned Cloud Dataset:** `config/cloud_pinned_2026_09_22.json` (`2025-03-18` to `2026-09-22`, `1,403,067` cleaned regular-season pitches, `652,349` Statcast Bat Tracking swings, `245,737` spray-tracked batted balls across `2025` and `2026` — **zero new Statcast downloads required**)

---

## 1. Intent & Why

After completing the 4-Unit Data Science portfolio upgrade, the repository has deep pitch-level ML, Stuff+/Location+/Pitching+, adaptive conformal strikeout forecasting, policy backtesting, and causal inference on the **pitching side**, while the **hitting side** (`src/build_fantasy_hitters.py`) relies only on aggregate box-score counts, basic 30-day contact rates, and a league-mean Method-of-Moments Empirical Bayes smoother (where `HR` regressed slightly by `+0.0033` MAE over naive season rate and `SB` fell back to naive).

US sabermetric literature from 2024–2026 (FanGraphs **OOPSY** by Jordan Rosenblum, Robert Orr's **SEAGER**, Pitcher List **Process+**, and Statcast **Bat Tracking** + **Pull-Air%**) demonstrates three high-signal hitter modeling levers that are **already present inside this repository's raw Parquet files (`data/raw/*.parquet`)**:
1. **Pitch-level swing decision value (SEAGER / Decision+)**: evaluating whether a batter swings at high-damage pitches (`Selective Aggression`) and takes low-value chase pitches (`Bad Chase`), rather than relying on raw `Chase%`.
2. **Statcast Bat Tracking (`bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`)**: `bat_speed` stabilizes in small samples similarly to pitcher velocity and drives nonlinear power gains above ~70 mph (`OOPSY`).
3. **Pulled Air Contact (`spray_angle_batter_rel`, `pull_air_flag`) + Conditional Empirical Bayes**: shrinking hitter fantasy rates toward a **player-specific skill prior** predicted from out-of-sample `Process+` / `bat_speed` / `Pull-Air%` rather than a single league constant.

This V2 upgrade turns `mlb-pitch-analytics` into a balanced **two-way (Pitcher + Hitter) modern Statcast ML and Fantasy decision platform**, rigorously tested out-of-time and reported with complete epistemic honesty.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Ingest the 9 already-downloaded Statcast hitter/spray/wOBA columns (`bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`, `hc_x`, `hc_y`, `woba_value`, `woba_denom`) into `silver.fact_pitch` with derived batter-relative physics flags (`spray_angle_batter_rel`, `pull_air_flag`, `fast_swing_flag`, `squared_up_flag`, `blast_flag`, `home_run_flag`) and zero leakage into any pitcher training table.
- Build a dedicated three-submodel pitch-level hitter trainer (`src/train_hitter_process_model.py`) producing 2025 5-fold batter-grouped OOF and untouched 2026 test evaluations for:
  1. **`Decision+` (SEAGER pitch-level decision value)**
  2. **`Contact+` (swing contact probability with Bat Tracking ablation)**
  3. **`Power+` (`xwOBAcon` & `HR` probability with strictly pre-contact Bat Tracking + pregame rolling Pull-Air% ablation)**
  4. **Composite `Process+`** validated out-of-sample on untouched 2026 full-PA `wOBA` and `HR/PA`.
- Upgrade `src/build_fantasy_hitters.py` with an **OOPSY-style Conditional-Prior Empirical Bayes** candidate (`eb_conditional`) competing fairly against `naive_season` and `eb_league_prior` on chronological validation windows `validation_offsets=(63, 49)` before untouched evaluation on `(35, 21, 7)`.
- Export compact versioned evidence (`evidence/ds-evaluation/hitter_process_summary.json` + updated `hitter_eb_validation.json`), generate a manifest-driven audit notebook (`notebooks/05_hitter_process_evaluation.ipynb`), add compact editorial visualizations to the **Hitters** tab (Bat Speed vs SEAGER `Decision+` quadrant plot with ESPN headshot medallions + `Process+` profile bars), and lock all metrics with CI numeric parity tests.

### Non-Goals
- No new Baseball Savant scraping or extraction changes (`data/raw/*.parquet` already contains 99%+ coverage for 2025–2026).
- No changes to the 12-module `--workflow daily` DAG (`orchestration/scripts/assert_dag_contract.py` stays untouched and green).
- No changes to pitcher-side model algorithms, feature lists, or hyperparameters (only appending the 15 new Silver hitter/wOBA columns to `FORBIDDEN_LEAKAGE_COLUMNS` in `train_whiff_model.py` and `train_hard_hit_model.py`, then executing a clean full retrain so `metadata.dataset_version.run_id` and `model_release.json` lineage remain 100% consistent).
- No modification of Draft Board weights (`draft-board.js`) or protected dashboard runtime files (`dashboard/protected-runtime.json`, `dashboard/package.json`).
- No playing-time / injury / lineup-slot forecasting (rate skill and exposure remain cleanly decoupled, preserving existing `hitter-analysis.js` open-date scheduling contracts).

### Anti-Goals
- **Zero leakage:**
  - Never allow any of the 15 new hitter/wOBA columns (`bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`, `hc_x`, `hc_y`, `woba_value`, `woba_denom`, `spray_angle_deg`, `spray_angle_batter_rel`, `pull_air_flag`, `fast_swing_flag`, `squared_up_flag`, `blast_flag`, `home_run_flag`) into `gold.training_pitch_whiff`, `gold.training_pitch_hard_hit`, or `gold.training_pitch_run_value`.
  - **Never use same-pitch `pull_air_flag` or same-pitch `spray_angle_batter_rel` (which leak same-pitch `launch_angle` / post-contact ball trajectory) as features when predicting `estimated_woba_using_speedangle` or `home_run_flag`.** Use strictly pre-contact swing mechanics (`bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`, `fast_swing_flag`) plus strictly **pregame rolling** `batter_pull_air_rate_prior_100`.
  - Never leak current-game batter stats into pregame rolling hitter features. Never fit conditional EB prior regressions on future evaluation windows.
- **Zero forced adoption:** If `eb_conditional` does not strictly beat both `naive_season` and `eb_league_prior` on chronological validation MAE for a category (e.g., `SB`), it MUST NOT be adopted for that category. Null or negative results must be reported transparently in `evidence/ds-evaluation/`, `docs/DATA_SCIENCE.md`, and UI.
- **Zero budget or snapshot regressions:** Keep `PRESERVED_LIVE_QUERIES` (including `fantasy_hitters`, `starter_forecast_history` 272 rows, `matchup_stream_planner` 426 rows, `hitter_schedule` 142 rows) **100% verbatim** under `--merge-existing-snapshot`; keep `evidence/ds-evaluation/` `< 500,000` bytes and all 5 dashboard payload budgets strictly green.

---

## 3. Binding Global Constraints

- **Python / Node:** `.venv/bin/python` (Python 3.12), Node 22.12+.
- **Fixed Chronological Split (identical across all pitch/hitter models):**
  - `train_end = 2025-09-28`
  - `validation_start = 2026-03-25` (through `2026-06-12`)
  - `test_start = 2026-06-13`, `test_end = 2026-09-03`
  - Never tune, select, calibrate, or fit regression weights on test.
- **Pipeline & Lineage Contracts:**
  - `run_pipeline.py --mode full --workflow daily` MUST remain 12 canonical modules (`orchestration/scripts/assert_dag_contract.py` unchanged).
  - `run_pipeline.py --mode full --workflow retrain` grows from 15 to **16 steps** by adding `src.train_hitter_process_model` right after `src.train_run_value_model` (`tests/test_run_pipeline.py` updated accordingly).
  - Rebuilding DuckDB (`build_database.py --mode full`) mints a new `metadata.dataset_version.run_id`. To maintain 100% honest end-to-end lineage without weakening `src/artifact_lineage.py` or `src/model_release.py`, the cloud run executes the full `--workflow retrain` stage sequence (pitcher + hitter models, scoring, release publish, diagnostics, products, backtest, causal) on the rebuilt DuckDB so every receipt shares the exact same `dataset_run_id`.
  - In `--workflow daily`, `src.build_fantasy_hitters` reads `outputs/models/hitter_process_manifest.json` / models if present (and gracefully falls back to raw SQL Bat Tracking / Pull-Air% or league-mean EB if absent) without adding a mandatory release-gate failure for minimal fixtures; `src.model_release` includes `hitter_process_manifest.json` and its model `.joblib` files in `publish` / `verify` when present.
- **Protected & Unchanged Files:** `dashboard/protected-runtime.json`, `dashboard/package.json`, `config/observability.json`, `src/observability.py`, `orchestration/scripts/assert_dag_contract.py`, `dashboard/src/content/dashboard/draft-board.js`, `.github/`.
- **Payload & Evidence Budgets:**
  - `evidence/ds-evaluation/` total bytes `< 500,000` (currently `224,740` B; new `hitter_process_summary.json` target `<= 80,000` B).
  - `config/dashboard_performance.json`: `snapshot <= 44,000,000`, `built_html <= 47,200,000`, `built_html_gzip <= 3,750,000` (currently `3,482,125` B — ~268 KB gzip headroom), `pitch_summary <= 33,000,000` / `<= 75,000` rows.
- **Language & Parity:** `README.md` MUST stay **100% English-only** (zero CJK characters). `docs/DATA_SCIENCE.md`, `README.md`, `docs/PORTFOLIO.md`, and `notebooks/05_hitter_process_evaluation.ipynb` must pass automated numeric parity tests in `tests/test_portfolio_evidence.py`.

---

## 4. Approaches Considered & Chosen Design

- **Approach A (Selected): Three-Submodel Pitch-Level `Process+` (`Decision+` / `Contact+` / `Power+`) + OOPSY-Style Conditional Empirical Bayes**
  - Mirrors the repository's pitcher-side `Stuff+ / Location+ / Pitching+` decomposition, separates plate discipline (SEAGER) from contact mechanics and raw bat-speed/pull-air power, enables clean zero-leakage feature ablations on untouched 2026 test data, and directly feeds player-specific priors into the Fantasy 5×5 validation gate.
- **Approach B (Rejected): Single End-to-End `delta_run_exp` `Hitter+` Model**
  - Smaller codebase (~30% less code), but conflates swing decisions, contact skill, and batted-ball power into a noisy single target, losing SEAGER interpretability and providing weaker signal for category-specific Fantasy (`AVG` vs `HR`).
- **Approach C (Rejected): Batter-Season Aggregate Regression Only**
  - Fastest to implement, but discards 652k pitch-level swings and cannot estimate pitch-context swing-vs-take decision value (SEAGER).

---

## 5. Technical Design & Settled Engineering Calls

### 5.1 Bronze/Silver/Gold SQL & Data-Quality Gates
**Files:** `src/build_database.py`, `sql/01_build_silver.sql`, `sql/02_build_gold.sql`, `src/validate_data.py`, `src/train_whiff_model.py`, `src/train_hard_hit_model.py`, `tests/test_database_quality.py`

1. **Backward-Compatible Bronze Column Guard (`src/build_database.py`):**
   - Immediately after `CREATE OR REPLACE TABLE bronze.raw_statcast`, run `ALTER TABLE bronze.raw_statcast ADD COLUMN IF NOT EXISTS <col> DOUBLE` for `bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`, `hc_x`, `hc_y`, `woba_value`, `woba_denom` so minimal synthetic Parquet fixtures in existing tests continue working without schema errors.
2. **Silver Derived Hitter Physics & Full-PA wOBA (`sql/01_build_silver.sql` — Builder Check Call #5):**
   - Select `CAST(bat_speed AS DOUBLE) AS bat_speed`, `CAST(swing_length AS DOUBLE) AS swing_length`, `CAST(attack_angle AS DOUBLE) AS attack_angle`, `CAST(attack_direction AS DOUBLE) AS attack_direction`, `CAST(swing_path_tilt AS DOUBLE) AS swing_path_tilt`, `CAST(hc_x AS DOUBLE) AS hc_x`, `CAST(hc_y AS DOUBLE) AS hc_y`, `CAST(woba_value AS DOUBLE) AS woba_value`, `CAST(woba_denom AS DOUBLE) AS woba_denom`.
   - Derive:
     - `spray_angle_deg`: `CASE WHEN hc_x IS NOT NULL AND hc_y IS NOT NULL THEN DEGREES(ATAN2(CAST(hc_x AS DOUBLE) - 125.42, 198.27 - CAST(hc_y AS DOUBLE))) ELSE NULL END`
     - `spray_angle_batter_rel`: flips sign by batter handedness so **positive = pulled, negative = opposite field** for both RHB and LHB (`stand = 'R'` → `-spray_angle_deg`, `stand = 'L'` → `spray_angle_deg`, else `NULL`).
     - `pull_air_flag`: `CASE WHEN batted_ball_flag = 1 AND hc_x IS NOT NULL AND hc_y IS NOT NULL AND launch_angle IS NOT NULL AND stand IN ('L', 'R') THEN CASE WHEN spray_angle_batter_rel >= 15.0 AND launch_angle BETWEEN 10.0 AND 50.0 THEN 1 ELSE 0 END ELSE NULL END`
     - `fast_swing_flag`: `CASE WHEN bat_speed IS NULL THEN NULL WHEN bat_speed >= 75.0 THEN 1 ELSE 0 END`
     - `squared_up_flag`: using Statcast's theoretical max exit velocity `max_ev = 1.23 * bat_speed + 0.2116 * release_speed`: `CASE WHEN batted_ball_flag = 1 AND launch_speed IS NOT NULL AND bat_speed IS NOT NULL AND release_speed IS NOT NULL AND (1.23 * bat_speed + 0.2116 * release_speed) > 0 THEN CASE WHEN launch_speed >= 0.80 * (1.23 * bat_speed + 0.2116 * release_speed) THEN 1 ELSE 0 END ELSE NULL END`
     - `blast_flag`: `CASE WHEN squared_up_flag IS NULL OR fast_swing_flag IS NULL THEN NULL WHEN squared_up_flag = 1 AND fast_swing_flag = 1 THEN 1 ELSE 0 END`
     - `home_run_flag`: `CASE WHEN batted_ball_flag = 1 THEN CASE WHEN plate_appearance_event = 'home_run' THEN 1 ELSE 0 END ELSE NULL END`
   - **Pitcher-side leakage isolation:** Verify `gold.pitch_model_features`, `gold.training_pitch_whiff`, `gold.training_pitch_hard_hit`, and `gold.training_pitch_run_value` explicitly select their existing columns and EXCLUDE all 16 new hitter/wOBA columns. Append all 16 columns to `FORBIDDEN_LEAKAGE_COLUMNS` in `src/train_whiff_model.py` and `src/train_hard_hit_model.py`.
3. **New Gold Mart `gold.training_hitter_process` (`sql/02_build_gold.sql`):**
   - Grain: 1 row per pitch from `silver.fact_pitch` joined with `silver.fact_game_context` (`game_datetime_utc`, `temperature_f`, `wind_speed_mph`, `elevation_ft`, `roof_type`).
   - Includes pitch context (`pitch_type`, `pitch_family`, `release_speed`, `horizontal_movement`, `vertical_movement`, `pfx_x_arm_side`, `release_extension`, `arm_angle`, `plate_x`, `plate_z`, `plate_x_batter_rel`, `normalized_plate_z`, `dist_from_zone_edge`, `balls`, `strikes`, `count_state`, `batter_stand`, `pitcher_throws`, `same_hand_flag`, `batter_age`, `times_through_order`), swing/batted-ball/PA measurements (`swing_flag`, `whiff_flag`, `chase_flag`, `batted_ball_flag`, `hard_hit_flag`, `bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`, `fast_swing_flag`, `spray_angle_batter_rel`, `pull_air_flag`, `squared_up_flag`, `blast_flag`, `launch_speed`, `launch_angle`, `estimated_woba`, `woba_value`, `woba_denom`, `home_run_flag`, `delta_run_exp`), AND **strictly pregame-frozen batter rolling history** (computed strictly from games prior to `(batter_id, game_pk)` and shared identically across every pitch in `(batter_id, game_pk)` so current-game outcomes never leak):
     - `batter_swings_prior_100`, `batter_bat_speed_prior_100`, `batter_swing_length_prior_100`, `batter_attack_angle_prior_100`, `batter_fast_swing_rate_prior_100`, `batter_contact_rate_prior_100`, `batter_chase_rate_prior_100`
     - `batter_bbe_prior_100`, `batter_pull_air_rate_prior_100`, `batter_squared_up_rate_prior_100`, `batter_xwoba_prior_100`
4. **New SQL Quality & Leakage Checks (`src/validate_data.py`):**
   - `pitcher_training_tables_exclude_hitter_tracking_columns`: verifies none of the 16 new hitter/wOBA columns exist in `gold.training_pitch_whiff`, `gold.training_pitch_hard_hit`, or `gold.training_pitch_run_value`.
   - `hitter_spray_mirroring_valid`: verifies `spray_angle_batter_rel` sign mirroring for LHB vs RHB and `pull_air_flag` / `fast_swing_flag` / `squared_up_flag` invariants.
   - `hitter_pregame_rolling_constant_within_game_and_null_on_first_game`: verifies `gold.training_hitter_process` pregame rolling columns never change within `(batter_id, game_pk)` and are `NULL` / `0` on each batter's first observed game.

### 5.2 Pitch-Level Three-Submodel `Process+` Trainer (`src/train_hitter_process_model.py`)
**Files:** `src/train_hitter_process_model.py`, `tests/test_hitter_process_model.py`, `run_pipeline.py`, `tests/test_run_pipeline.py`, `src/model_release.py`, `src/artifact_lineage.py`

All submodels use the exact fixed chronological split (`train <= 2025-09-28`, `val = 2026-03-25..2026-06-12`, `test = 2026-06-13..2026-09-03`), reuse `src/model_stats.py` (`Float64NumericTransformer`, `LightGBMFramePreprocessor`, `cluster_bootstrap_metric_diff`, `select_champion_with_parsimony`), and run under safe thread settings.

1. **Batter Name Resolution (Builder Check Call #4):**
   - Resolve `batter_id → batter_name` via a deterministic helper `load_batter_name_map(outputs_dir, season, cutoff, offline=False)` that checks cached MLB Stats API full-season hitter JSONs under `outputs/hitters/cache/` (and `outputs/hitters/radar.json`) first, fetches the single MLB Stats API full-season hitting endpoint (`stats_url(date(season, 1, 1), cutoff)`) if online and cache is absent, and gracefully falls back to `f"Batter {batter_id}"` in offline/unit-test environments. Keeps `train_hitter_process_model.py` 100% air-gap testable and ensures full-season batter name coverage (even for batters who missed September).

2. **Sub-model 1 — SEAGER Pitch-Level Decision Value (`Decision+`):**
   - Pitch-context-only features `PITCH_CONTEXT_FEATURES` (NO batter identity, NO swing mechanics): `pitch_type`, `pitch_family`, `batter_stand`, `pitcher_throws`, `same_hand_flag`, `balls`, `strikes`, `release_speed`, `pfx_x_arm_side`, `vertical_movement`, `release_extension`, `arm_angle`, `plate_x_batter_rel`, `normalized_plate_z`, `dist_from_zone_edge`.
   - Train 3 pitch-context models strictly on 2025 train (selecting between HGB and LightGBM on 2026 validation):
     - $\hat{p}_{\text{swing}}(x) = P(\text{swing}=1 \mid x)$ (binary classifier)
     - $\hat{V}_{\text{swing}}(x) = \mathbb{E}[\text{delta\_run\_exp} \mid \text{swing}=1, x]$ (regressor on swings; positive `delta_run_exp` favors the batter)
     - $\hat{V}_{\text{take}}(x) = \mathbb{E}[\text{delta\_run\_exp} \mid \text{swing}=0, x]$ (regressor on takes)
   - Define **Swing Advantage** $\hat{\Delta}(x) = \hat{V}_{\text{swing}}(x) - \hat{V}_{\text{take}}(x)$ and **Pitch-Level Decision Value (SEAGER RV)** per pitch:
     $$\text{decision\_rv}_j = \big(\text{swing}_j - \hat{p}_{\text{swing}}(x_j)\big) \cdot \hat{\Delta}(x_j)$$
   - Derive interpretable SEAGER rates per batter using 2025 train-frozen $\hat{\Delta}$ thresholds (`attack_threshold = 75th percentile`, `take_threshold = 25th percentile`):
     - `selective_aggression`: swing rate on pitches with $\hat{\Delta} \ge \text{attack\_threshold}$
     - `bad_chase_rate`: swing rate on pitches with $\hat{\Delta} \le \text{take\_threshold}$
   - Compute 2025 5-fold **batter-grouped** OOF `decision_rv_per_100` with Empirical Bayes shrinkage (`k_decision = 250` pitches); calibrate `Decision+ = 100 + 10 * (score - oof_mean) / oof_sd` using qualified 2025 OOF batters (`>= 300` pitches).

3. **Sub-model 2 — Swing Contact Model (`Contact+`):**
   - Universe: `swing_flag = 1`, target `contact_flag = 1 - whiff_flag`.
   - Run clean **ablation** on untouched 2026 test set with game-clustered paired bootstrap 95% CI:
     - `contact_pitch_only`: `PITCH_CONTEXT_FEATURES` only (computes pitch-difficulty baseline $\hat{p}_{\text{contact,pitch}}(x)$)
     - `contact_with_history`: adds pregame batter rolling features (`batter_contact_rate_prior_100`, `batter_chase_rate_prior_100`, `batter_swings_prior_100`)
     - `contact_with_bat_tracking`: adds pre-contact swing mechanics (`bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`, `fast_swing_flag`)
   - Batter-level **Contact Skill Above Expected** = Empirical-Bayes-shrunk mean of `(contact_flag - p_contact_pitch)` (`k_contact = 150` swings), calibrated on qualified 2025 OOF batters (`>= 150` swings) to `Contact+ = 100 + 10 * z`.

4. **Sub-model 3 — Batted-Ball Power Model (`Power+`) — Zero Same-Pitch `launch_angle` Leakage (Builder Check Call #1):**
   - Universe: `batted_ball_flag = 1` with non-null `estimated_woba`.
   - Run strictly **pre-contact + pregame-rolling** 3-step ablation on untouched 2026 test RMSE & $R^2$ (game-clustered paired bootstrap 95% CI):
     - `power_pitch_and_history`: `PITCH_CONTEXT_FEATURES` + pregame batter rolling (`batter_xwoba_prior_100`, `batter_bbe_prior_100`) — NO Bat Tracking, NO Pull-Air%
     - `power_plus_bat_tracking`: adds **pre-contact** Bat Tracking swing mechanics (`bat_speed`, `swing_length`, `attack_angle`, `attack_direction`, `swing_path_tilt`, `fast_swing_flag`)
     - `power_plus_bat_tracking_and_pull_air`: adds **strictly pregame rolling** `batter_pull_air_rate_prior_100` and `batter_squared_up_rate_prior_100` (ZERO same-pitch `launch_angle`, `hc_x`, `hc_y`, `pull_air_flag`, or `spray_angle_batter_rel`!)
   - Companion **Home Run Probability (`home_run_flag`)** classifier ablation (`hr_pitch_and_history` vs `hr_plus_bat_tracking` vs `hr_plus_bat_tracking_and_pull_air`) using the exact same zero-leakage pre-contact + pregame-rolling feature sets, evaluated on untouched 2026 test log-loss, ROC-AUC, and game-clustered paired bootstrap 95% CI.
   - Batter-level **Expected Power (`Power+`)**: Empirical-Bayes-shrunk mean of predicted `xwOBAcon` from the champion `Power+` model (`k_power = 80` BBE), calibrated on qualified 2025 OOF batters (`>= 100` BBE) to `Power+ = 100 + 10 * z`.

5. **Composite `Process+` & Evaluation/Profile Window Alignment (Builder Check Calls #5 & #6):**
   - Fit non-negative Ridge weights (`Ridge(alpha=10.0, positive=True)`) on 2025 H1 OOF batters (`>= 150` PA in `2025-03-18..2025-06-30`) mapping `(Decision+, Contact+, Power+)` to **2025 H2 full-PA observed `wOBA`** (`SUM(woba_value) / SUM(woba_denom)` on `2025-07-01..2025-09-28`, ensuring walks, HBPs, and strikeouts are fully represented so `Decision+`, `Contact+`, and `Power+` all earn real weight), and calibrate `Process+` (`100 ± 10` on qualified 2025 OOF batters).
   - Validate **2025 → 2026** out-of-sample predictiveness across qualified batters (`>= 100` PA in both 2025 and the untouched 2026 test window `2026-06-13..2026-09-03`): compare 2025 observed full-PA `wOBA` & `HR/PA` vs 2025 `Process+` / `Power+` / `bat_speed` / `Pull-Air%` using Spearman $\rho$, $R^2$, and batter-clustered paired bootstrap CIs.
   - **Window alignment rule (Call #6):**
     - All **model evaluation metrics & ablations** (`hitter_process_manifest.json` & `hitter_process_summary.json`) are reported strictly on the **untouched 2026 test window (`2026-06-13`–`2026-09-03`)**.
     - The **leaderboard & batter profile table** (`outputs/predictions/hitter_process_leaderboard.csv` → dashboard `hitter_process_profiles` query) is aggregated over the **full 2026 season through `2026-09-22`** using the strictly 2025-frozen pitch models (Top 50 qualified `>= 200` pitches for `HitterProcessQuadrant`; all `>= 50`-pitch batters for `hitters-detail` profile lookup), explicitly labeled `"2026 Season (through 2026-09-22)"` so a batter ALWAYS shows identical `Process+` and `Bat Speed` numbers across the Quadrant and Detail Banner.
   - Export helper `compute_hitter_process_features_as_of(con, cutoff_date, artifacts=None)` that computes strictly `game_date <= cutoff_date` batter physical + Process+ features for zero-leakage point-in-time lookup inside `src/build_fantasy_hitters.py`.

### 5.3 OOPSY-Style Conditional Empirical Bayes in `src/build_fantasy_hitters.py`
**Files:** `src/build_fantasy_hitters.py`, `tests/test_fantasy_hitters.py`

- Preserve 100% backward compatibility for 3-arg `pace_rates(season, recent, league)` and for `--offline` mode when hitter process artifacts are absent (graceful fallback to existing league-mean MoM EB).
- At each chronological validation origin `train_end` (`validation_offsets=(63, 49)`):
  1. Compute strictly pre-origin (`game_date <= train_end`, current season) batter physical features via DuckDB (`avg_bat_speed`, `avg_swing_length`, `avg_attack_angle`, `pull_air_rate`, `squared_up_rate`, `decision_plus`, `contact_plus`, `power_plus`, `process_plus` — gracefully falling back to raw SQL `avg_bat_speed`, `pull_air_rate`, `squared_up_rate`, `chase_rate`, `whiff_rate` if trained model `.joblib`s are absent).
  2. Fit an exposure-weighted **Ridge regression (`alpha` chosen from `{1.0, 10.0, 50.0}` via inner GCV/CV on `<= train_end` qualified batters)** mapping standardized hitter process features to each category's rate $y_{i,k} / n_{i,k}$, producing a player-specific conditional prior $\hat{\mu}_{i,k}$ clamped to the `[5th, 95th]` empirical percentile of qualified pre-cutoff rates.
  3. Estimate residual between-player variance $\hat{\tau}^2_{\text{cond},k}$ around $\hat{\mu}_{i,k}$ via MoM subtraction of expected sampling variance (clamped to `[MIN_PRIOR_N, MAX_PRIOR_N]`), giving the conditional posterior rate:
     $$\hat{r}^{\text{cond}}_{i,k} = \frac{y_{i,k} + n_{0,\text{cond},k} \cdot \hat{\mu}_{i,k}}{n_{i,k} + n_{0,\text{cond},k}}$$
     (with optional recent-30d blend weight $w \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$ selected strictly on `validation_offsets=(63, 49)`).
  4. **3-Way Chronological Validation Gate per category (`R, HR, RBI, SB, H`):**
     - Compare `naive_season`, `eb_league`, and `eb_conditional` on `validation_offsets=(63, 49)`.
     - Select `eb_conditional` **only if** its validation MAE strictly beats BOTH `eb_league` and `naive_season`; else select `eb_league` if it strictly beats `naive_season`; else fall back to `naive_season`.
  5. Evaluate all 3 methods side-by-side on the untouched evaluation origins `(35, 21, 7)` in `outputs/hitters/evaluation.json`, recording `season_mae`, `eb_league_mae`, `eb_conditional_mae`, `selected_method`, and `mae_delta_selected_minus_season` while preserving existing field names (`eb_mae`, `adopted_eb`, `mae_delta_eb_minus_season`) for full backward compatibility.

### 5.4 Evidence Export, Audit Notebook, Merged Snapshot & Hitters UI
**Files:** `src/export_ds_evidence.py`, `tests/test_export_ds_evidence.py`, `notebooks/build_hitter_process_notebook.py`, `notebooks/05_hitter_process_evaluation.ipynb`, `src/build_dashboard_snapshot.py`, `dashboard/src/content/dashboard/BaseballVisuals.jsx`, `dashboard/src/content/dashboard/HitterWorkspace.jsx`, `dashboard/src/content/dashboard/visuals.css`, `docs/DATA_SCIENCE.md`, `README.md`, `docs/PORTFOLIO.md`, `tests/test_portfolio_evidence.py`

1. **Evidence (`evidence/ds-evaluation/`):**
   - Add `hitter_process_summary.json` (schema `1.0.0`, finite floats, zero local paths, `<= 80 KB` — submodel ablations + bootstrap CIs + 2025→2026 predictiveness + top 25 full-season Process+ batters).
   - Update `hitter_eb_validation.json` to include the 3-way validation comparison (`naive` vs `eb_league` vs `eb_conditional`).
   - Total `evidence/ds-evaluation/` remains strictly `< 500,000` bytes.
2. **Audit Notebook (`notebooks/05_hitter_process_evaluation.ipynb`):**
   - Generated dynamically by `notebooks/build_hitter_process_notebook.py` directly from `outputs/models/hitter_process_manifest.json` and `outputs/hitters/evaluation.json` (zero hardcoded stale numbers).
3. **Merged Dashboard Snapshot — Verbatim Preservation of `PRESERVED_LIVE_QUERIES` (Builder Check Call #2):**
   - Keep `PRESERVED_LIVE_QUERIES` (including `fantasy_hitters`, `starter_forecast_history`, `matchup_stream_planner`, `hitter_schedule`) **100% verbatim** under `--merge-existing-snapshot` (`tests/test_dashboard_snapshot_merge.py` remains untouched and green!).
   - Add a new non-preserved compact query **`hitter_process_profiles`** containing all `>= 50`-pitch 2026 batters (~550 rows, ~55 KB JSON / ~12 KB gzip, ranked by `process_plus`, with `batter_id`, `batter_name`, `team`, `bats`, `pitches`, `swings`, `bbe`, `decision_plus`, `contact_plus`, `power_plus`, `process_plus`, `avg_bat_speed`, `avg_swing_length`, `avg_attack_angle`, `pull_air_rate`, `squared_up_rate`, `selective_aggression`, `bad_chase_rate`, `qualified_leaderboard`).
   - Update `hitter_validation` (not in `PRESERVED_LIVE_QUERIES`, or verify in `build_dashboard_snapshot.py` — check during planning!) so the Hitters validation table displays the 3-way `Naive` vs `League EB` vs `Conditional EB (Process+)` metrics cleanly.
4. **Hitters UI Visual Upgrade (`BaseballVisuals.jsx`, `HitterWorkspace.jsx`, `visuals.css`):**
   - **`HitterProcessQuadrant`** (mirrors `StuffLocationQuadrant` in editorial Statcast style): filters `hitter_process_profiles` to Top 50 qualified (`qualified_leaderboard === true`) batters, plotting **Bat Speed (mph)** on X-axis vs **SEAGER `Decision+`** on Y-axis (`71.5 mph` / `100` crosshairs, 4 editorial quadrants), Top 5 `Process+` batters rendered as circular ESPN headshot medallions, clicking/hovering updates the live Hitter Spotlight Card (`Process+`, `Decision+`, `Contact+`, `Power+`, `Bat Speed`, `Pull-Air%`).
   - **Expanded Hitter Detail Profile Banner**: looks up `selected.batter_id` in `hitter_process_profiles` client-side (covering all active batters seamlessly without mutating `fantasy_hitters`), rendering `Process+`, `Decision+`, `Contact+`, `Power+`, `Bat Speed`, `Attack Angle`, and `Pull-Air%` alongside `ContactQualityMeter`.
5. **Docs & CI Numeric Parity:**
   - Add Hitter `Process+` / SEAGER / Bat Tracking / Conditional EB sections to `docs/DATA_SCIENCE.md`, English-only `README.md`, and bilingual `docs/PORTFOLIO.md`.
   - Extend `tests/test_portfolio_evidence.py` to enforce manifest-driven numeric parity for `hitter_process_summary.json` and `notebooks/05_hitter_process_evaluation.ipynb`.

---

## 6. Verification Plan & Left to Builder

### Left to Builder
- Exact hyperparameter grids for LightGBM/HGB inside `train_hitter_process_model.py` (within runtime budget so full cloud training finishes cleanly under 5 minutes).
- Exact unit test synthetic fixtures in `tests/test_hitter_process_model.py`, `tests/test_fantasy_hitters.py`, `tests/test_database_quality.py`, `tests/test_notebook_builders.py`, and `tests/test_export_ds_evidence.py`.
- Exact CSS responsive breakpoints for `HitterProcessQuadrant` on mobile viewports.

### Acceptance Gates
1. All SQL quality & leakage checks (39 existing + 3 new hitter checks = **42 checks**) pass 100% on the rebuilt 1.40M-pitch cloud DuckDB.
2. Full `--workflow retrain` + downstream diagnostics/backtest/causal run cleanly on `config/cloud_pinned_2026_09_22.json` with 100% consistent `dataset_run_id` and published `model_release.json`.
3. Untouched 2026 test ablations in `hitter_process_manifest.json` report exact zero-leakage metrics + game-clustered paired bootstrap 95% CIs (whether gains are significant or null).
4. `build_fantasy_hitters.py --config config/cloud_pinned_2026_09_22.json --evaluate` runs cleanly with 3-way validation (`naive` vs `eb_league` vs `eb_conditional`), and `--offline` mode preserves strict zero-regression fallback behavior.
5. `evidence/ds-evaluation/` total `< 500,000` bytes; `dashboard/src/data.json` preserves all `PRESERVED_LIVE_QUERIES` verbatim (272 archived live starts, 426 stream rows, 142 hitter schedule rows, 508/514 live hitter schedules) and clears all 5 payload budgets with 0 violations; `npm run verify:runtime` (140 files), `vite build`, `28/28` JS tests, full Python `unittest discover`, `daily` (12 steps) / `retrain` (16 steps) dry-runs, and live browser QA on Hitters tab all pass cleanly.
