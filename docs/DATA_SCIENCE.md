# Data Science Methodology and Evaluation Evidence

This document records the modeling, uncertainty quantification, interpretability, decision backtesting, and quasi-experimental causal inference results in `mlb-pitch-analytics`. Every number below is sourced directly from the seven versioned JSON manifests in [`evidence/ds-evaluation/`](../evidence/ds-evaluation/) (`279,866` bytes total, schema `1.0.0`) generated against the pinned regular-season dataset through `2026-09-22`.

## 1. Data Scope and Leakage Controls

- **Dataset:** `1,403,067` cleaned regular-season pitches in `silver.fact_pitch` across `4,787` games and `1,128` pitchers (`2025-03-18` through `2026-09-22`), plus `542` unclassified Statcast pitches quarantined in `silver.untracked_pitch`. `39/39` SQL quality checks pass.
- **Fixed chronological split (never shifted by later refreshes):**
  - **Train:** `2025-03-18` to `2025-09-28` (`709,909` pitches)
  - **Validation:** `2026-03-25` to `2026-06-12` (`306,135` pitches) — split 70/30 chronologically (`2026-05-20` to `2026-06-12` check window) for probability calibrator selection and conformal residual calibration
  - **Untouched test:** `2026-06-13` to `2026-09-03` (`313,857` pitches; `1,069` games)
  - **Recent drift window:** `2026-08-24` to `2026-09-22` (`116,137` pitches)
- **Strict horizon separation:**
  - Post-release pitch-quality models (whiff, hard-hit, Stuff+/Location+/Pitching+) may use tracked current-pitch physics and location, and freeze all rolling/matchup form strictly prior to the current game (`game_date < current`). They exclude same-pitch outcome text, launch speed, launch angle, and post-pitch run expectancy from features.
  - Pregame starter strikeout forecasts use strictly prior-day game logs and pitcher-grouped out-of-fold (OOF) pitch-model skill — zero same-game velocity, location, or pitch-count inputs.
- **Statistical inference rule:** All model comparisons use paired game-clustered bootstrap resampling (`n_boot = 1,000`, `seed = 42`, resampling `1,069` test games or `1,065` starter-forecast games) rather than iid pitch-level tests, because pitches within the same game share umpire, ballpark, weather, and lineup correlation.

---

## 2. Pitch-Quality Classifiers: Whiff and Hard-Hit

Source manifest: [`evidence/ds-evaluation/model_evaluation_summary.json`](../evidence/ds-evaluation/model_evaluation_summary.json) · Audit notebooks: [`02_whiff_model_evaluation.ipynb`](../notebooks/02_whiff_model_evaluation.ipynb), [`03_hard_hit_model_evaluation.ipynb`](../notebooks/03_hard_hit_model_evaluation.ipynb).

### Feature Engineering and Model Selection

Candidate feature families entered the champion only through a chronological validation gate paired with a parsimony rule (a more complex candidate must beat the incumbent with a statistically significant game-clustered bootstrap log-loss reduction on `1,039` validation games). Engineered physics features (`PHYSICS_NUMERIC_FEATURES`) include platoon handedness alignment (`same_hand_flag`), handedness-mirrored horizontal break (`pfx_x_arm_side`), batter-relative plate location (`plate_x_batter_rel`), zone-edge geometry (`dist_from_zone_edge`), pitch-to-pitch release tunneling deltas (`tunnel_release_delta`), and pregame-frozen fastball velocity, vertical break, and horizontal break differentials (`velo_diff_vs_ff`, `ivb_diff_vs_ff`, `hb_diff_vs_ff`). Empirical Bayes rolling shrinkage (`eb_rolling`) shrinks small-sample rolling rates toward league/pitch-type priors using training-only priors. LightGBM hyperparameters were tuned via 3-fold chronological expanding-window CV inside 2025 (`num_leaves=63, min_child_samples=150, lr=0.05` for whiff; `num_leaves=31, min_child_samples=200, lr=0.03` for hard-hit).

### Untouched Test Results (`2026-06-13` to `2026-09-03`)

| Target | Test rows | Model | ROC AUC | Log loss | Brier | ECE | Delta log loss vs. baseline (95% game-clustered CI) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Whiff `P(whiff \| swing)` | 150,947 | `smoothed_group_baseline` | 0.6289 | 0.51816 | 0.1695 | 0.0041 | — |
| | | `logistic_regression` | 0.7206 | 0.47692 | 0.1525 | 0.0424 | -8.0% |
| | | `hist_gradient_boosting_physics_eb_rolling` (runner-up) | 0.7996 | 0.41903 | 0.1319 | 0.0154 | -19.1% |
| | | `lightgbm_physics_eb_rolling` (uncalibrated) | 0.8017 | 0.41761 | 0.1314 | 0.0145 | -19.4% |
| | | **`lightgbm_physics_eb_rolling_platt_calibrated`** (champion) | **0.8017** | **0.41661** | **0.1310** | **0.0076** | **-0.10155** (`[-0.10388, -0.09945]`, -19.6%, `p < 0.001`) |
| Hard-hit `P(EV >= 95 \| BBE)` | 54,819 | `smoothed_group_baseline` | 0.5738 | 0.65815 | 0.2329 | 0.0308 | — |
| | | `logistic_regression` | 0.6377 | 0.63539 | 0.2229 | 0.0235 | -3.5% |
| | | `hist_gradient_boosting_physics_eb_rolling` (runner-up) | 0.7167 | 0.59016 | 0.2040 | 0.0068 | -10.3% |
| | | `lightgbm_physics_eb_rolling` (uncalibrated) | 0.7184 | 0.58896 | 0.2035 | 0.0084 | -10.5% |
| | | **`lightgbm_physics_eb_rolling_beta_calibrated`** (champion) | **0.7184** | **0.58874** | **0.2035** | **0.0112** | **-0.06941** (`[-0.07220, -0.06660]`, -10.5%, `p < 0.001`) |

### Ablation, Calibration, and Honest Limits

- **Physics ablation (test set, `1,069` games):** Adding pitch-physics features to `HistGradientBoosting` lowered test log loss by **-0.00444** (`95% CI [-0.00496, -0.00396], p < 0.001`) for whiff and **-0.00410** (`95% CI [-0.00498, -0.00327], p < 0.001`) for hard-hit.
- **EB rolling ablation (null on HGB alone):** Adding EB-shrunk rolling rates on top of `HistGradientBoosting + physics` produced a non-significant test log-loss shift (**-0.00012**, `95% CI [-0.00037, +0.00015], p = 0.404` for whiff; **-0.00040**, `p = 0.178` for hard-hit). The validation parsimony gate rejected `hist_gradient_boosting_physics_eb_rolling` over `hist_gradient_boosting_physics` for both targets, while switching to `lightgbm_physics_eb_rolling` produced a significant gain over HGB (**-0.00142** on whiff and **-0.00120** on hard-hit, `p < 0.001`).
- **Calibrated champion vs. runner-up (test set):** The calibrated LightGBM champions beat `hist_gradient_boosting_physics_eb_rolling` by **-0.00242** (`95% CI [-0.00289, -0.00198], p < 0.001`) on whiff and **-0.00142** (`95% CI [-0.00194, -0.00085], p < 0.001`) on hard-hit.
- **Calibration trade-off on hard-hit:** Platt calibration cut whiff test ECE from `0.0145` to `0.0076`. For hard-hit, Beta calibration reduced untouched test log loss (`0.58896 -> 0.58874`), but untouched test ECE rose from `0.0084` to `0.0112` as the league-wide observed hard-hit rate dipped from `39.6%` in spring validation to `38.0%` in summer test.
- **2025 pitcher-grouped 5-fold OOF:** Whiff OOF (`339,082` swings) achieved ROC AUC `0.7971`, log loss `0.42159`, ECE `0.0045`; hard-hit OOF (`124,452` batted balls) achieved ROC AUC `0.7173`, log loss `0.60068`, ECE `0.0062`. These leak-free OOF predictions feed both downstream start forecasting and the 2025→2026 Draft Board backtest.

---

## 3. Stuff+, Location+, and Pitching+ Run-Value Decomposition

Source manifest: [`evidence/ds-evaluation/model_evaluation_summary.json`](../evidence/ds-evaluation/model_evaluation_summary.json) (`run_value` section).

Three separate models predict per-pitch `delta_run_exp` (negative favors the pitcher) on `313,857` untouched test pitches (`709,909` training pitches):

| Model | Feature scope | Selected family | Test RMSE | Test R² | RMSE delta vs. constant mean (95% game-clustered CI) |
| --- | --- | --- | ---: | ---: | --- |
| Constant mean baseline | 2025 training mean (`-0.000328`) | Baseline | 0.222850 | -0.000002 | — |
| **Stuff+** | Pure pitch physics, release geometry, fastball differentials (zero location/count) | `hist_gradient_boosting` | **0.222775** | 0.000676 | **-0.000076** (`[-0.000102, -0.000053], p < 0.001`) |
| **Location+** | Pitch type, zone coordinates, count state, batter handedness | `lightgbm` | **0.219271** | 0.031858 | **-0.003579** (`[-0.003730, -0.003431], p < 0.001`) |
| **Pitching+** | Combined physics + location + sequencing | `hist_gradient_boosting` | **0.219107** | 0.033307 | **-0.003743** (`[-0.003890, -0.003596], p < 0.001`) |

- **Incremental value:** Pitching+ significantly improves RMSE over both Stuff+ (`-0.003667, p < 0.001`) and Location+ (`-0.000164, 95% CI [-0.000217, -0.000111], p < 0.001`).
- **Plus scaling:** Standardized strictly against 2025 pitcher-grouped 5-fold OOF mean and standard deviation via `100 - 10 * (pred - ref_mean) / ref_std` so higher scores denote better run prevention without post-2025 data leakage.
- **Test-period leader (`>= 300` test pitches):** Chris Sale (`ATL`, `1,031` pitches: Stuff+ `111.5`, Location+ `101.6`, Pitching+ `102.6`).
- **Honest variance limit:** Single-pitch `delta_run_exp` is dominated by batted-ball outcomes and count leverage, so pitch-level R² (`0.07%` for Stuff+, `3.32%` for Pitching+) is expectedly small; predictive stability emerges after aggregating across hundreds of pitches per pitcher.

---

## 4. SHAP Interpretability, Subgroup Slices, and Drift Monitoring

Source manifest: [`evidence/ds-evaluation/model_diagnostics.json`](../evidence/ds-evaluation/model_diagnostics.json).

### Semantic Feature Attribution (`n = 10,000` test pitches, `seed = 42`)

Exact `TreeExplainer` SHAP values and grouped permutation log-loss deltas show that pitch location dominates both post-release targets, while physics (`stuff`) and prior rolling skill (`prior_form`) each contribute roughly 18–21% of total attribution:

| Semantic group | Whiff SHAP share | Whiff perm. log-loss delta | Hard-hit SHAP share | Hard-hit perm. log-loss delta |
| --- | ---: | ---: | ---: | ---: |
| `location` | **40.9%** | +0.1928 | **51.7%** | +0.1160 |
| `prior_form` | 20.2% | +0.0217 | 20.5% | +0.0227 |
| `stuff` | 18.5% | +0.0192 | 17.8% | +0.0138 |
| `context` | 15.5% | +0.0141 | 7.3% | +0.0032 |
| `sequencing` | 4.8% | +0.0022 | 2.7% | +0.0004 |

Top individual driver for both models: `dist_from_zone_edge` (`19.3%` whiff SHAP share; `16.7%` hard-hit SHAP share).

### Subgroup Slice Audits and Cold-Start Behavior

- **Pitch family (whiff test):** Breaking balls achieve the strongest separation (ROC AUC `0.8339`, `42,436` swings), followed by offspeed (`0.7781`, `23,278` swings) and fastballs (`0.7664`, `84,604` swings).
- **Cold-start degradation (transparent caveat):** On debut pitchers with `0` prior swings/batted balls, whiff discrimination drops modestly from ROC AUC `0.8020` (`200+` prior swings, ECE `0.0072`) to `0.7851` (`1,632` rows, ECE `0.0165`). For hard-hit, cold-start tier `0` (`640` rows) maintains ROC AUC `0.7217` vs. `0.7193` for tier `200`, but calibration degrades to **ECE `0.0594`** (observed `36.9%` vs. predicted `40.0%`) due to small-sample debut variance.

### Feature and Calibration Drift (`2025` Train → `2026` Recent)

- Across 6 monitored Statcast features (`release_speed`, `release_spin_rate`, `plate_x`, `plate_z`, `normalized_plate_z`, `in_zone_flag`), maximum Population Stability Index is **PSI = `0.0246`** on `normalized_plate_z` (`train_to_recent`) — well below moderate (`0.10`) and high (`0.25`) thresholds, with zero high-PSI alerts.
- **2026 ABS alignment shift:** Between 2025 train and 2026 test (`2026_ABS_ALIGNMENT`), `in_zone_flag` shifted **-3.1 pp** (`50.6% -> 47.4%`, KS `0.0315`) and mean `plate_z` shifted **-0.069 ft** (`2.325 -> 2.256 ft`). Monthly test calibration absorbed this regime shift cleanly for whiff (ECE `0.0065`–`0.0119`, slopes `0.993`–`1.049`) and stayed within `0.0111`–`0.0229` ECE for hard-hit (September's `0.0229` covers only `2,071` rows through September 3).

---

## 5. Pregame Starter Strikeout Forecast and Adaptive Conformal Intervals

Source manifest: [`evidence/ds-evaluation/start_forecast_summary.json`](../evidence/ds-evaluation/start_forecast_summary.json).

- **Population:** `2,130` untouched test starts (`1,065` games, `2026-06-13` to `2026-09-03`), strictly prior-day features plus OOF pitch-model skill (`stuff_plus`, `location_plus`, `pitching_plus`, expected whiff/hard-hit).
- **Conformal calibration:** Residual scale calibrated on `618` chronological validation starts (`2026-05-20` to `2026-06-12`) using `adaptive_conformal_negbin` (`q_scaled = 1.2731`, `negbin_alpha = 0.0201`, nominal 80% coverage).

| Model | Test MAE | Test RMSE | Test CRPS | 80% Coverage | Mean CQR Width (K) | Parametric NegBin Width (K) | MAE delta vs. `recent_starts` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `league_mean` | 2.018 | 2.518 | 1.413 | 81.6% | 6.000 | 6.000 | +0.155 (`[+0.119, +0.192]`) |
| `recent_starts` (baseline) | 1.863 | 2.318 | 1.295 | 79.9% | 5.000 | 5.724 | — |
| `workload_opponent` | 1.841 | 2.299 | 1.283 | 80.1% | 4.995 | 5.787 | -0.022 (`[-0.032, -0.012]`) |
| `negbin_glm` | 1.792 | 2.239 | 1.245 | 80.5% | 4.862 | 5.832 | -0.071 (`[-0.094, -0.047]`, `p < 0.001`) |
| **`gbdt_poisson_k`** (champion) | **1.788** | **2.232** | **1.241** | **80.2%** | **4.821** | **5.793** | **-0.075** (`[-0.098, -0.050]`, `p < 0.001`) |

- **Key gains:** `gbdt_poisson_k` beats `recent_starts` on RMSE (**-0.087**, `95% CI [-0.112, -0.060], p < 0.001`) and CRPS (**-0.054**, `95% CI [-0.069, -0.039], p < 0.001`). Adaptive conformal intervals hit **80.2%** empirical test coverage at **4.821 K** mean width, **16.8% narrower** than the uncalibrated parametric Negative Binomial interval (`5.793 K`).
- **Scope limits:** Retrospective backtest on observed first pitchers (includes openers and injury exits); no archived probable-starter scratch replay, confirmed daily lineups, pitch limits, or game-day weather.

---

## 6. Modern Hitter Modeling V2: Process+, SEAGER, Bat Tracking, and 3-Way Conditional EB

Source manifests: [`evidence/ds-evaluation/hitter_process_summary.json`](../evidence/ds-evaluation/hitter_process_summary.json) and [`evidence/ds-evaluation/hitter_eb_validation.json`](../evidence/ds-evaluation/hitter_eb_validation.json) · Audit notebook: [`05_hitter_process_evaluation.ipynb`](../notebooks/05_hitter_process_evaluation.ipynb).

### Pitch-level hitter process decomposition (`Decision+`, `Contact+`, `Power+`, and `HR`)

All hitter submodels use the same fixed chronological split (`709,909` training pitches in 2025, `306,135` validation pitches across `1,039` games in spring 2026, `313,857` untouched test pitches across `1,069` games from `2026-06-13` to `2026-09-03`) and paired game-clustered bootstrap tests (`n_boot = 300`, `seed = 42`).

- **Zero-leakage feature boundary:** `Power+` (`xwOBAcon`) and `HR` models exclude 16 same-pitch outcome columns (`launch_speed`, `launch_angle`, `estimated_woba`, `spray_angle_deg`, `pull_air_flag`, `squared_up_flag`, `blast_flag`, `home_run_flag`, `delta_run_exp`, and batted-ball coordinates). Rolling batter histories (`prior_100`) are frozen strictly prior to the current game.
- **SEAGER `Decision+` submodels (15 pitch-context features, untouched test):**
  - `swing_prob` (`lightgbm`, `313,857` pitches): log loss **`0.46161`**, ROC AUC **`0.8622`**, Brier `0.1524`, ECE `0.0287`.
  - `v_swing` (`lightgbm`, `150,947` swings): RMSE **`0.3056`**, R² `0.0183`.
  - `v_take` (`hist_gradient_boosting`, `162,910` takes): RMSE **`0.0416`**, R² `0.7384`.

| Component | Test rows | Step | Features | Untouched-test primary metric | Secondary metric | Delta vs. prior step (95% game-clustered CI) |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `Contact+` (`P(contact \| swing)`) | 150,947 | `contact_pitch_only` | 15 | Log loss `0.4307` | ROC AUC `0.7862` | — |
| | | `contact_with_history` | 18 | Log loss `0.4227` | ROC AUC `0.7945` | `-0.0081` (`[-0.0088, -0.0074]`, `p < 0.001`) |
| | | **`contact_with_bat_tracking`** (champion) | 24 | **Log loss `0.3323`** | **ROC AUC `0.8800`** | **`-0.0904`** (`[-0.0922, -0.0883]`, `p < 0.001`) |
| `Power+` (`xwOBAcon \| BBE`) | 54,512 | `power_pitch_and_history` | 17 | RMSE `0.3667` | R² `0.0372` | — |
| | | **`power_plus_bat_tracking`** (`champion_step`) | 23 | **RMSE `0.3596`** | R² `0.0741` | **`-0.0071`** (`[-0.0077, -0.0064]`, `p < 0.001`) |
| | | `power_plus_bat_tracking_and_pull_air` (`scoring_step`) | 25 | RMSE `0.3593` | R² `0.0758` | **`-0.00033`** (`[-0.00056, -0.00011]`, `p = 0.0067`) |
| `HR` (`P(HR \| BBE)`) | 54,996 | `hr_pitch_and_history` | 17 | Log loss `0.1730` | ROC AUC `0.7149` | — |
| | | **`hr_plus_bat_tracking`** (champion) | 23 | **Log loss `0.1512`** | **ROC AUC `0.8352`** | **`-0.0219`** (`[-0.0235, -0.0200]`, `p < 0.001`) |
| | | `hr_plus_bat_tracking_and_pull_air` (rejected) | 25 | Log loss `0.1511` | ROC AUC `0.8355` | `-0.00007` (`[-0.00042, +0.00028]`, **`p = 0.6933`**, null) |

- **Parsimony override on `Power+` (`champion_step` vs. `scoring_step`):** On spring validation (`1,039` games), adding prior Pull-Air history reduced `Power+` RMSE by `-0.00017` (`95% CI [-0.00039, +0.00004]`, `p = 0.1200`), inside the noise floor. The parsimony gate set `parsimony_override = true` and selected `power_plus_bat_tracking` as `champion_step`. Downstream leaderboard scoring retains `power_plus_bat_tracking_and_pull_air` as `scoring_step` (`0.3593` vs. `0.3596` test RMSE; `-0.00033`, `p = 0.0067`), and both are reported side by side.
- **Null Pull-Air result on `HR`:** Bat Tracking drove a large test log-loss gain on `HR` (`-0.0219`, `p < 0.001`), whereas adding prior Pull-Air and squared-up rates produced a null shift on both validation (`p = 0.1333`) and untouched test (`-0.00007`, `p = 0.6933`).
- **`Process+` composite and 2026 leaderboard:** Positive Ridge regression (`alpha = 10.0`) on 2025 H1→H2 batters (`n = 276`, `min PA = 150`) assigned weights **`17.1%`** `Decision+`, **`33.0%`** `Contact+`, and **`49.8%`** `Power+`. Standardized against 2025 OOF (`491` batters, `pitches >= 300`), the 2026 leaderboard (`525` qualified batters of `617` total through `2026-09-22`) ranks James Wood (`WSH`) first at `Process+` `144.9` (`Decision+` `103.5`, `Contact+` `94.7`, `Power+` `139.7`).

### Cross-season validation (2025 → 2026 untouched test, `n = 262`, `min PA = 100`)

- **Future `wOBA`:** `process_plus_2025` reached Spearman `rho = 0.1827` (`R² = 0.0382`) versus `observed_2025_woba` `rho = 0.1865` (`R² = 0.0381`). The paired bootstrap difference is **`-0.0038`** (`95% CI [-0.1083, +0.0996]`, `p = 0.9800`, not significant): `Process+` matches prior full-season `wOBA` without beating it over a single cross-season split.
- **Future `HR/PA`:** `power_plus_2025` reached Spearman `rho = 0.4318` (`R² = 0.1654`) versus `observed_2025_hr_per_pa` `rho = 0.4277` (`R² = 0.1688`; delta `+0.0041`, `95% CI [-0.0913, +0.0899]`, `p = 0.9600`, not significant). Raw `avg_bat_speed_2025` reached `rho = 0.4766` (`R² = 0.2249`; delta `+0.0489`, `p = 0.3600`).

### 3-way OOPSY Conditional Empirical Bayes (`conditional-rate-eb-v3`)

`conditional-rate-eb-v3` runs a 3-way chronological validation gate across `naive_season`, `eb_league` (Method-of-Moments league prior), and `eb_conditional` (Ridge prior conditioned on hitter `Process+` components, `alpha = 50.0`). Priors are tuned on two validation weeks (`2026-07-22–2026-07-28; 2026-08-05–2026-08-11`) and evaluated on three untouched test weeks (`2026-08-19–2026-08-25; 2026-09-02–2026-09-08; 2026-09-16–2026-09-22`, `927` player-weeks per category), conditional on observed future PA/AB:

| Category | Selected method | Fitted `prior_n` | Recent weight | Naive Season MAE | League EB MAE | Conditional EB MAE | Selected MAE delta vs. Naive | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `R` | `eb_conditional` | 1494.0 | 1.00 | 1.1467 | 1.1263 | 1.1294 | **-0.0173** | Improved (`eb_conditional` adopted) |
| `HR` | `eb_conditional` | 1500.0 | 0.50 | 0.5833 | 0.5867 | 0.5804 | **-0.0030** | Improved (reversed league-EB `+0.0033` regression) |
| `RBI` | `eb_conditional` | 529.1 | 0.00 | 1.3973 | 1.3688 | 1.3681 | **-0.0292** | Improved (`eb_conditional` adopted) |
| `SB` | **`naive_season`** | 60.2 | 0.00 | 0.3813 | 0.3915 | 0.3926 | **0.0000** | Rejected both EB variants (bimodal speed skill) |
| `H` | `eb_conditional` | 1500.0 | 1.00 | 1.4729 | 1.4567 | 1.4480 | **-0.0249** | Improved (`eb_conditional` adopted) |

- **Explicit limits:** `SB` rejected both `eb_league` (`0.3915`) and `eb_conditional` (`0.3926`) and retained `naive_season` (`0.3813`) because sprint speed and stolen-base intent are not driven by swing mechanics. On `R`, `eb_conditional` won the validation gate and beat `naive_season` on test (`-0.0173`), though `eb_league` had a slightly lower test MAE (`1.1263` vs. `1.1294`). Playing-time projection is out of scope for this conditional rate evaluation.

---

## 7. Decision Policy Backtest and Cross-Season Draft Board Validation

Source manifest: [`evidence/ds-evaluation/policy_backtest.json`](../evidence/ds-evaluation/policy_backtest.json).

### Weekly Waiver-Wire Streaming Policy (`13` untouched test weeks, `2,130` starts, top `30` aces excluded)

| Policy (`K = 5` starts/week, `65` waiver starts) | Realized K/start | K-BB% | Hard-hit allowed | Run value / 100 | K diff vs. heuristic (week-clustered 95% CI, `n = 13` weeks) |
| --- | ---: | ---: | ---: | ---: | --- |
| `heuristic_stream_score` | 6.785 | 24.0% | 33.3% | -1.040 | — |
| `naive_observed_k` | 6.923 | 23.2% | 34.6% | -0.722 | +0.138 (`[-0.477, +0.754], p = 0.624`) |
| `model_k_forecast` (`gbdt_poisson_k`) | **6.938** | 23.3% | 33.4% | -0.859 | +0.154 (`[-0.446, +0.800], p = 0.598`) |
| `learned_ridge_policy` (val-fit `alpha=562.34`) | **7.077** | 24.6% | 35.6% | -0.961 | +0.292 (`[-0.539, +1.000], p = 0.450`) |

- **Statistical power and trade-offs (honest reporting):** At `K = 3` (`39` starts), `learned_ridge_policy` beats `heuristic_stream_score` by **+0.949 K/start** (`7.282` vs. `6.333`, `95% CI [+0.128, +1.846], p = 0.038`), while `model_k_forecast` shows `+0.949 K/start` (`95% CI [-0.128, +1.974], p = 0.080`). At `K = 5` (`65` starts), both `model_k_forecast` (`6.938 K`) and `learned_ridge_policy` (`7.077 K`) show directional gains over `heuristic_stream_score` (`6.785 K`), with week-clustered 95% CIs crossing zero across `13` test weeks. At `K = 10` (`130` starts), chasing strikeout volume raises hard-hit allowed (`37.6%` and `37.3%` vs. `34.3%` for heuristic).

### 2025 → 2026 Draft Board Cross-Season Backtest (`n = 321` pitchers qualified in both seasons)

Out of `478` pitchers qualified (`>= 500` pitches) in 2025 and `462` in 2026, `321` (`127` starters, `194` relievers) qualified in both seasons:

| Draft Board variant | Weights | 2026 Composite Skill `rho` (95% CI) | 2026 Whiff `rho` | 2026 K-BB% `rho` | Top-quintile Composite Lift | Delta composite `rho` vs. original (`p`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `original_draft_board` (production) | `0.40/0.25/0.20/0.15` (whiff/HH/chase/zone) | **0.522** (`[0.429, 0.602]`) | 0.563 | 0.465 | +0.889 SD | — |
| `stability_weighted_observed` | `0.372/0.124/0.215/0.289` (2025 split-half) | 0.512 (`[0.414, 0.589]`) | 0.523 | 0.513 | +0.938 SD | -0.010 (`p = 0.586`) |
| `oof_model_enhanced` | `0.35` xWhiff / `0.30` Stuff+ / `0.20` chase / `0.15` zone | 0.514 (`[0.421, 0.587]`) | 0.562 | 0.482 | +0.966 SD | -0.008 (`p = 0.856`) |

- **Deliberate retention decision:** `stability_weighted_observed` improved K-BB% correlation (`+0.049, p = 0.004`) at the cost of whiff correlation (`-0.040, p = 0.008`), and neither challenger significantly changed overall `composite_2026_skill` Spearman `rho` (`p = 0.586` and `p = 0.856`). Production weights (`0.40/0.25/0.20/0.15`) were retained rather than changed for noise, while all three variants are published for auditability.
- **Breakout vs. regression lean cohorts (`n = 321`):** Pitchers flagged as `regression` (`n = 12`) fell **-4.66 pp** YoY in whiff rate and **-5.02 pp** in K-BB%; `breakout` pitchers (`n = 16`) rose **+0.25 pp** in whiff rate and **+0.24 pp** in K-rate (though **-0.78 pp** in K-BB%).

---

## 8. Quasi-Experimental Causal Study: Adding a New Pitch Type (2025 → 2026)

Source manifest: [`evidence/ds-evaluation/causal_study.json`](../evidence/ds-evaluation/causal_study.json) · Notebook: [`04_causal_pitching_study.ipynb`](../notebooks/04_causal_pitching_study.ipynb).

### Identification Design and Covariate Balance

- **Sample:** Balanced 2025→2026 panel of `396` pitchers (`>= 300` regular-season pitches/season): `80` treated (added a pitch type with `>= 8%` 2026 usage, `< 2%` 2025 usage, and `>= 50` pitches in 2026; top additions: `SI` 21, `FC` 18, `ST` 10, `SL` 9, `CH` 8) and `316` controls.
- **Overlap & matching:** Common-support trimming on propensity scores `[0.093, 0.490]` removed `0` treated and `19` control outliers (`80` treated, `297` controls in support). Optimal 1:1 Mahalanobis matching within a `0.25` SD propensity-logit caliper with exact starter/reliever matching produced **79 matched pairs** (`158` pitchers) and reduced maximum absolute standardized mean difference (`max |SMD|`) from **0.436** (`pre_hard_hit_rate`) to **0.057** (`balanced_under_0_10 = True`).

### Treatment Effect Estimates (ATT)

| Outcome | Estimator | ATT | 95% CI | p-value | Verdict |
| --- | --- | ---: | --- | ---: | --- |
| **Whiff rate** (higher favors pitcher) | Matched TWFE DiD (`79` pairs) | **+0.0028** (+0.28 pp) | `[-0.0076, +0.0131]` | 0.604 | Null |
| | Velocity-controlled TWFE DiD | +0.0029 (+0.29 pp) | `[-0.0070, +0.0128]` | 0.567 | Null (velo coef `+0.94 pp/mph, p = 0.0024`) |
| | 5-fold Cross-Fitted DR AIPW (`n = 377`) | **+0.0072** (+0.72 pp) | `[-0.0005, +0.0150]` | 0.067 | Indistinguishable from null |
| | Velocity-controlled DR AIPW | +0.0065 (+0.65 pp) | `[-0.0006, +0.0137]` | 0.073 | Indistinguishable from null |
| **Run value / 100 pitches** (negative favors pitcher) | Matched TWFE DiD (`79` pairs) | **-0.671** | `[-1.036, -0.305]` | 0.0003 | Statistically significant |
| | Velocity-controlled TWFE DiD | -0.673 | `[-1.037, -0.309]` | 0.0003 | Statistically significant |
| | 5-fold Cross-Fitted DR AIPW (`n = 377`) | **-0.639** | `[-0.933, -0.345]` | < 0.0001 | Statistically significant |
| | Velocity-controlled DR AIPW | -0.626 | `[-0.917, -0.335]` | < 0.0001 | Statistically significant |

### Refutation Suite, Failed Negative Control, and E-Value Sensitivity

- **Pre-trend parallel trends (`2025` H1 → H2, split `2025-07-01`, `139` pitchers):** **PASS** (whiff `+0.0066, p = 0.505`; run value / 100 `+0.582, p = 0.058`).
- **Mid-2025 placebo date (`2025-05-15`, `113` pitchers):** **PASS** (whiff `-0.0048, p = 0.717`; run value / 100 `-0.026, p = 0.942`).
- **Negative-control kinematics (`79` pairs) — MIXED / IDENTIFICATION CAVEAT:**
  - `release_extension`: **PASS** (`+0.010 ft, p = 0.608`).
  - **`fb_release_pos_z`: FAILED** (**-0.042 ft**, `95% CI [-0.080, -0.003], p = 0.033`). Adopters lowered fastball vertical release height by ~0.5 inches relative to matched controls, signaling a concurrent arm-slot or mechanical adjustment rather than an isolated grip change. This weakens pure pitch-addition attribution and is reported transparently rather than hidden.
- **VanderWeele & Ding (2017) E-values:**
  - Whiff rate: DiD E-value `1.37` (CI bound `1.00`); AIPW E-value `1.74` (CI bound `1.00`).
  - Run value / 100: DiD E-value **2.69** (CI bound **1.82**); AIPW E-value **2.61** (CI bound **1.91**). An unmeasured confounder would need an association of at least `1.82x`–`1.91x` on the approximate risk-ratio scale with both arsenal adoption and run-value change to move the 95% CI across zero — substantial, though arm-slot mechanics (`fb_release_pos_z`) shows that bundled coaching/biomechanical changes are a plausible candidate.
- **Bottom-line interpretation:** Adding a pitch type does **not** show a statistically reliable whiff-rate gain once baseline confounders are matched — concurrent offseason fastball velocity gains (`+0.94 pp/mph, p = 0.0024`) drive whiff changes instead. Pitch-design adopters do achieve large run-value improvements (`-0.671` DiD / `-0.639` AIPW per 100 pitches), likely via contact management and repertoire coverage (dominated by sinkers `SI` and cutters `FC`), subject to the arm-slot mechanical shift detected by the failed `fb_release_pos_z` negative control.

---

## 9. Reproduce Every Evaluation Manifest

From the repository root using the pinned `2026-09-22` configuration:

```bash
# 1. Pitch-quality classifiers (whiff + hard-hit), run-value models (Stuff+/Location+/Pitching+), & pitch scoring
.venv/bin/python -m src.train_whiff_model --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.train_hard_hit_model --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.train_run_value_model --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.score_pitch_models --config config/cloud_pinned_2026_09_22.json

# 2. SHAP interpretability, subgroup slices & PSI/KS drift diagnostics
.venv/bin/python -m src.model_diagnostics --config config/cloud_pinned_2026_09_22.json

# 3. Fantasy pitcher radar & pregame starter K forecast (gbdt_poisson_k + negbin_glm + adaptive conformal intervals)
.venv/bin/python -m src.build_fantasy_pitcher_radar --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.build_start_forecast --config config/cloud_pinned_2026_09_22.json

# 4. Pitch-level hitter Process+ (SEAGER Decision+, Contact+, Power+, HR) & 3-way Conditional EB hitters
.venv/bin/python -m src.train_hitter_process_model --config config/cloud_pinned_2026_09_22.json
.venv/bin/python -m src.build_fantasy_hitters --config config/cloud_pinned_2026_09_22.json --evaluate

# 5. Offline streaming policy backtest & 2025->2026 Draft Board validation
.venv/bin/python -m src.backtest_decisions --config config/cloud_pinned_2026_09_22.json

# 6. Quasi-experimental pitch-arsenal causal study (DiD + Cross-Fitted DR AIPW + refutations)
.venv/bin/python -m src.causal_study --config config/cloud_pinned_2026_09_22.json

# 7. Export all 7 compact, schema-validated manifests to evidence/ds-evaluation/ (< 500 KB) & rebuild audit notebooks
.venv/bin/python -m src.export_ds_evidence --config config/cloud_pinned_2026_09_22.json
.venv/bin/python notebooks/build_hitter_process_notebook.py

# 8. Verify CI numeric parity across evidence manifests, docs, and notebooks
.venv/bin/python -m unittest tests.test_portfolio_evidence -v
```
