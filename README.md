# MLB Pitch Analytics

[![Data platform CI](https://github.com/Chuanris/mlb-pitch-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/Chuanris/mlb-pitch-analytics/actions/workflows/ci.yml)

An end-to-end MLB Statcast data science and analytics platform: **1.40M+ regular-season pitches** flow through a tested Python → DuckDB/dbt medallion pipeline into calibrated LightGBM pitch-quality classifiers, Stuff+/Location+/Pitching+ run-value models, conformal pregame strikeout forecasts, a quasi-experimental causal study, and a bilingual React dashboard.

**[Live dashboard](https://chuanris.github.io/mlb-pitch-analytics/)** · [Data Science methodology](docs/DATA_SCIENCE.md) · [Portfolio evidence](docs/PORTFOLIO.md) · [Operations guide](docs/OPERATIONS.md)

[![Dashboard: ranked pitcher matchups, decision rail, and expected vs. observed whiff](docs/images/dashboard-fantasy.jpg)](https://chuanris.github.io/mlb-pitch-analytics/)

## At a glance

- **Data:** `1,403,067` cleaned regular-season pitch rows across `4,787` games and `1,128` pitchers (`2025-03-18` through `2026-09-22`, plus `542` unclassified pitches quarantined in `silver.untracked_pitch`), guarded by `39` SQL quality checks and an official MLB feed reconciliation.
- **Pitch-quality & run-value models:** Physics-engineered LightGBM champions (`lightgbm_physics_eb_rolling_platt_calibrated` and `lightgbm_physics_eb_rolling_beta_calibrated`) evaluated on a fixed out-of-time test window (`2026-06-13` to `2026-09-03`) lift whiff ROC AUC from `0.6289` to `0.8018` (`-19.6%` log loss) and hard-hit ROC AUC from `0.5738` to `0.7183` (`-10.5%` log loss), alongside 2025 OOF-calibrated Stuff+, Location+, and Pitching+ run-value models.
- **Forecasting, causal inference & decision evaluation:** Pregame starter strikeout forecasting (`gbdt_poisson_k`, MAE `1.788` K with `80.1%` adaptive conformal coverage at `4.852` K width), validation-gated Empirical Bayes hitter projections, offline waiver-streaming and 2025→2026 Draft Board backtests, and a matched DiD + cross-fitted DR AIPW pitch-arsenal causal study — all audited in six compact versioned JSON manifests under [`evidence/ds-evaluation/`](evidence/ds-evaluation/) (`224,740` bytes total).
- **Data engineering:** dbt (20 data tests), Airflow 3 DAG, PostgreSQL operational store, Terraform for GCS/BigQuery, and a six-job GitHub Actions CI enforcing numeric parity between evidence manifests, docs, and audit notebooks.

**Stack:** Python · LightGBM · scikit-learn · SHAP · statsmodels · SciPy · pandas · DuckDB · SQL · dbt · Airflow · PostgreSQL · Terraform · GCP (GCS, BigQuery) · React · Vite

## Data science results

All models use a fixed chronological split (`2025` train through `2025-09-28`; `2026-03-25` to `2026-06-12` validation; `2026-06-13` to `2026-09-03` untouched test) and paired game-clustered bootstrap 95% confidence intervals (`n_boot = 1,000`, `1,069` test games). Full methodology, ablations, SHAP attribution, drift metrics, and null/negative findings are documented in [Data Science methodology](docs/DATA_SCIENCE.md) and [`evidence/ds-evaluation/`](evidence/ds-evaluation/).

### Pitch-quality classifiers and Stuff+ / Location+ / Pitching+

| Target | Test rows | Model | Metric 1 | Metric 2 | vs. baseline (95% game-clustered CI) |
| --- | ---: | --- | ---: | ---: | --- |
| Whiff `P(whiff \| swing)` | 150,947 | `smoothed_group_baseline` | ROC AUC 0.6289 | Log loss 0.51816 | — |
| | | `logistic_regression` | ROC AUC 0.7206 | Log loss 0.47692 | −8.0% log loss |
| | | **`lightgbm_physics_eb_rolling_platt_calibrated`** | **ROC AUC 0.8018** | **Log loss 0.41659** (ECE 0.0077) | **−0.10157** (`[-0.10389, -0.09950]`, −19.6%) |
| Hard hit `P(EV >= 95 \| BBE)` | 54,819 | `smoothed_group_baseline` | ROC AUC 0.5738 | Log loss 0.65815 | — |
| | | `logistic_regression` | ROC AUC 0.6377 | Log loss 0.63539 | −3.5% log loss |
| | | **`lightgbm_physics_eb_rolling_beta_calibrated`** | **ROC AUC 0.7183** | **Log loss 0.58881** (ECE 0.0113) | **−0.06934** (`[-0.07209, -0.06663]`, −10.5%) |
| Run value (`delta_run_exp`) | 313,857 | **Stuff+** (`hist_gradient_boosting`, physics only) | RMSE **0.222776** | R² 0.000660 | −0.000074 vs. constant mean (`p < 0.001`) |
| | | **Location+** (`lightgbm`, location + count) | RMSE **0.219271** | R² 0.031858 | −0.003579 vs. constant mean (`p < 0.001`) |
| | | **Pitching+** (`hist_gradient_boosting`, combined) | RMSE **0.219119** | R² 0.033202 | −0.003731 vs. constant mean (`p < 0.001`) |

- **Pregame starter K forecast (`2,130` test starts, `1,065` games):** `gbdt_poisson_k` (beating `negbin_glm`, `workload_opponent`, and `recent_starts`) achieves test **MAE `1.788` K** (RMSE `2.232`, CRPS `1.241`), a **−0.075 K** MAE improvement over `recent_starts` (`95% CI [-0.099, -0.050], p < 0.001`). Adaptive conformal intervals hit **80.1%** test coverage at **4.852 K** mean width (`16.1%` narrower than `5.780 K` parametric NegBin intervals).
- **Quasi-experimental pitch-arsenal causal study (`79` matched 1:1 pairs, `max |SMD|` `0.436 -> 0.057`):** Adding a qualifying pitch type (`2025 -> 2026`) is **indistinguishable from null on whiff rate** (DiD **`+0.0028`**, `p = 0.604`; cross-fitted DR AIPW **`+0.0072`**, `p = 0.067`; concurrent velocity drives whiff gains at `+0.94 pp/mph, p = 0.0024`), while improving **run value / 100 pitches** significantly (DiD **`-0.671`**, `p = 0.0003`; AIPW **`-0.639`**, `p < 0.0001`). Refutation caveat: pre-trend and mid-2025 placebo checks pass, but negative control `fb_release_pos_z` fails (`-0.042 ft, p = 0.033`), indicating a concurrent arm-slot shift among adopters.
- **Validation-gated EB hitters & policy backtests:** Method-of-Moments EB improves `R`, `RBI`, and `H` conditional test MAE while auto-rejecting `SB` (`0.0000` delta) to prevent prior regression; waiver streaming shows directional gains over heuristic at `K = 5` (`7.138` K vs. `6.708` K across 13 test weeks, CIs crossing zero) and significant lift at `K = 3` (`+1.179` K/start, `p < 0.001`); 2025→2026 Draft Board backtesting (`n = 321`) confirmed non-significant composite `rho` deltas (`p = 0.586`, `p = 0.836`), so production `0.40/0.25/0.20/0.15` weights were retained.

Both pitch-quality classifiers and Stuff+/Location+/Pitching+ use features of the pitch being scored, so they describe post-release pitch quality and are not pre-pitch forecasts; see [Interpretation and limits](#interpretation-and-limits) and audit notebooks [`02_whiff_model_evaluation.ipynb`](notebooks/02_whiff_model_evaluation.ipynb), [`03_hard_hit_model_evaluation.ipynb`](notebooks/03_hard_hit_model_evaluation.ipynb), and [`04_causal_pitching_study.ipynb`](notebooks/04_causal_pitching_study.ipynb).

## How the system fits together

```mermaid
flowchart LR
    S["Baseball Savant Statcast"] --> X["Python extractors"]
    C["MLB schedule and venue data"] --> X
    X --> B["Bronze: dated Parquet and raw tables"]
    B --> V["Silver: DuckDB pitch and game facts"]
    V --> G["Gold: SQL analysis marts"]
    V --> M["Pitch quality, Stuff+, K forecast & causal study"]
    G --> J["Reviewed JSON snapshot"]
    M --> J
    M --> E["Versioned DS evidence manifests"]
    J --> U["Static React dashboard"]
    O["Live MLB schedule and game feeds"] --> R["Official source reconciliation"]
    B --> R
    V --> R
    R --> A["Versioned audit manifest"]
```

The public dashboard is a published snapshot. Its data cutoff may differ from the local snapshot and from today's date.

## Explore the dashboard

| Workspace | What it helps answer |
| --- | --- |
| **Fantasy** | Which pitchers merit a closer look across recent skill, Stuff+/Pitching+, upcoming starts, and 2027 draft-prep breakout/regression flags? |
| **Hitters** | Which available hitters fit open lineup dates and 5×5 category needs using validation-gated Empirical Bayes rate projections? |
| **Compare** | How do two or three pitchers differ in observed skill and adaptive-conformal next-start strikeout forecasts? |
| **Models** | How did pitch-quality classifiers, Stuff+/Location+/Pitching+, SHAP feature groups, drift PSI, policy backtests, and the causal study perform? |
| **Pitch Lab** | How do pitch mix, location, count, handedness, and outcomes relate? |

The interface supports English and Traditional Chinese. The hitter player pool is saved in the browser; it is not a live connection to a fantasy league.

## Verified results

These are dated measurements, not claims that every source, deployment, or future run is complete.

| Evidence | Result | Scope |
| --- | --- | --- |
| Reviewed local dataset, pinned through September 22, 2026 | `1,437,857` Raw rows across all game types, `1,408,305` regular-season Raw rows, `1,403,067` cleaned Silver pitch rows (`542` quarantined in `silver.untracked_pitch`), `4,787` games, and `1,128` pitchers; `39/39` SQL quality checks passed | Local DuckDB and reviewed dashboard snapshot; the public site may show an earlier version |
| [Data Science evaluation manifests](evidence/ds-evaluation/), December 24, 2026 | Six schema-validated JSON manifests (`224,740` bytes total, `< 500 KB` budget) locking whiff/hard-hit/Stuff+ metrics, SHAP & PSI drift (`max PSI = 0.0246`), conformal start forecasts, hitter EB validation, policy/Draft Board backtests, and causal DiD/AIPW results | Reproducible from `config/cloud_pinned_2026_09_22.json`; CI asserts numeric parity across manifests, docs, and notebooks |
| Dashboard payload, December 24, 2026 | Reviewed snapshot `38,464,832` bytes (vs. `44,000,000` budget; down from `45,673,684` originally); self-contained HTML `41,576,449` bytes; deterministic gzip-9 `3,461,381` bytes | Same `71,677`-row `pitch_summary` grain plus merged DS diagnostics; CI enforces source, build, gzip, query-size, and row-count budgets |
| [DuckDB benchmark](docs/SQL_PERFORMANCE.md), September 12, 2026 | Four workloads over **1,355,356** pitch facts; 1/2/4/8-thread results matched by checksum; best measured scan and join median speedups were 1.93× and 1.95× | Warm local DuckDB runs on one machine, before the later data refresh |
| [Data platform CI run](https://github.com/Chuanris/mlb-pitch-analytics/actions/runs/34642844311) | Six jobs passed, including Python, PostgreSQL, dbt, BigQuery target parsing, Terraform validation, and Airflow plan execution | BigQuery and Terraform checks did not run a live GCP deployment |

**MLB source audit (September 9–20, 2026):** the official feeds reported 159 final games, 12,110 all plays, 12,087 pitch-bearing plate appearances, and 46,843 actual pitch events. Daily Raw counts (46,843 proxy rows) matched on all 12 dates. Silver holds 46,821 tracked pitches plus 22 real pitches that Statcast recorded without a `pitch_type`; those are quarantined in `silver.untracked_pitch` instead of being dropped, so all 12 dates reconcile at plate-appearance grain. Details and limits: [source reconciliation](docs/SOURCE_RECONCILIATION.md) and the [audit manifest](evidence/mlb-source-audit/2026-09-09_2026-09-20.json).

## Architecture details

The Silver pitch fact is keyed by `game_pk + at_bat_number + pitch_number` and contains retained, classified pitches. Its current null-`pitch_type` exclusion is the coverage gap described above. The source-audit branch separately fetches MLB schedule and play-by-play responses, then compares their counts with the documented Raw proxy and local Silver data; it does not run as part of the normal dashboard render.

The main local analytical path uses DuckDB. The [dbt project](docs/DBT.md) reproduces the core Bronze-to-Silver-to-Gold transformation in isolated local schemas and defines a BigQuery target with incremental merge, date partitioning, and clustering. That target and its [Terraform infrastructure](docs/CLOUD.md) have passed credential-free contracts; a real GCP run still needs a project, billing, and an approved deployment.

The optional [PostgreSQL OLTP store](docs/OLTP.md) keeps mutable run, partition, forecast-request, and watchlist state with constraints and transactional writes. The [Airflow 3 DAG](docs/AIRFLOW.md) schedules the pipeline, limits parallel work, serializes shared DuckDB writes, and ends with a health check. CI executes the DAG in plan-only mode; that test does not refresh data or prove a continuously running scheduler.

## Run locally

Use Python 3.11+ for the pipeline and Node.js 22.12+ for the dashboard. Commands below use Windows PowerShell and start from the repository root unless a section says otherwise.

### View the included snapshot

This path needs no Statcast download or model training:

```powershell
Set-Location dashboard
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1
```

Open the localhost address printed by Vite. Return to the repository root before running the commands below.

### Build a small teaching dataset

The sample covers April 1–3, 2025. It replaces the tracked dashboard snapshot with sample output, so preserve any reviewed full-data snapshot before running it.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_pipeline.py --mode sample --dry-run
.\.venv\Scripts\python.exe run_pipeline.py --mode sample
```

`--dry-run` prints the command plan without downloading data or writing outputs. It does not validate cached data or installed dependencies. Existing Parquet partitions are checked before reuse. See [operations](docs/OPERATIONS.md) for cache and failure recovery.

### Refresh the full dataset

Full mode uses the configured 2025 season and the latest complete Los Angeles calendar date in the configured 2026 range. The first full run, or a run after a model feature-contract change, needs retraining:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --mode full --workflow retrain --dry-run
.\.venv\Scripts\python.exe run_pipeline.py --mode full --workflow retrain
```

Once a model release exists and verifies successfully, a daily run reuses it and refreshes recent scores and downstream outputs:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --mode full --workflow daily --dry-run
.\.venv\Scripts\python.exe run_pipeline.py --mode full --workflow daily
```

The daily workflow checks the frozen release before extraction. `--skip-extract` rebuilds from cached partitions; it cannot be combined with `--refresh-days` or `--force-extract`. The default full run downloads substantially more data than sample mode. A local refresh does not commit the snapshot or redeploy GitHub Pages.

For the optional Windows schedule, use [install_daily_update_task.ps1](scripts/install_daily_update_task.ps1); [run_daily_update.ps1](scripts/run_daily_update.ps1) runs the same update manually. See the [operations guide](docs/OPERATIONS.md) for setup and publishing steps.

### Check data and rebuild the dashboard

```powershell
# Read-only operational status; data age uses UTC calendar dates.
.\.venv\Scripts\python.exe -m src.health_check --max-age-days 2

# In-memory examples of pass, attention, and integrity-error behavior.
.\.venv\Scripts\python.exe -m src.observability_demo

# Live official MLB comparison for one date; writes a local evidence JSON.
.\.venv\Scripts\python.exe -m src.reconcile_mlb_source --date 2026-09-20 `
  --output outputs/observability/mlb-source-reconciliation-2026-09-20.json

# Rebuild the compact, versioned 12-date source-audit manifest.
.\.venv\Scripts\python.exe -m src.build_mlb_source_audit `
  --start-date 2026-09-09 `
  --end-date 2026-09-20 `
  --output evidence/mlb-source-audit/2026-09-09_2026-09-20.json

Set-Location dashboard
npm.cmd run verify:runtime
npm.cmd run build
```

The single-date reconciler returns `0` for agreement, `1` when official evidence is unavailable or no final games exist, and `2` for a mismatch. The range audit applies the same source contract to every date, adds the documented Raw proxy comparison, and writes its manifest even when it returns nonzero. On the versioned audit, September 20 returns `2` because Silver is short by one pitch. The current [observability policy](docs/OBSERVABILITY.md) treats missing same-date completed-game coverage as an error and pitch-volume anomalies as attention; neither rule alone proves source completeness.

## Validation and engineering evidence

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
node --test dashboard/tests/mlb-pitch-analysis.test.mjs `
  dashboard/tests/mlb-draft-board.test.mjs `
  dashboard/tests/mlb-hitter-analysis.test.mjs `
  dashboard/tests/dashboard-payload-budget.test.mjs `
  dashboard/tests/snapshot-integrity.test.mjs
node scripts/check_dashboard_payload.mjs
node scripts/check_compare.mjs prepublish
```

The payload check reads the reviewed snapshot and built HTML, then enforces the limits in `config/dashboard_performance.json`; its gzip figure is a deterministic local compression measurement, not proof of a particular CDN response header. The browser check requires Chrome and a fresh `dashboard/dist/index.html` build. It opens an isolated profile, exercises Compare and Hitters, checks desktop and mobile overflow, and saves local evidence under `outputs/performance/`. The last local `npm test` attempt was not green: generic starter-maintainer tests assert example queries and theme defaults that this MLB app intentionally replaces, and the broad run did not exit cleanly. The scoped checks and Chrome prepublication smoke above passed on the documented snapshot.

| Area | Inspectable evidence | Current boundary |
| --- | --- | --- |
| Data science & causal inference | [Methodology, ablations, SHAP, drift, conformal K, EB hitters, policy backtests, and causal study](docs/DATA_SCIENCE.md) + [6 versioned JSON manifests](evidence/ds-evaluation/) | Fixed `2026-06-13`–`2026-09-03` test split; observational causal study notes `fb_release_pos_z` negative-control caveat |
| SQL and parallelism | [Benchmark inputs, plans, checksums, median and p95](docs/SQL_PERFORMANCE.md) | Local DuckDB behavior, not distributed MPP performance |
| Transformation | [dbt models, incremental rerun, and 20 data tests](docs/DBT.md) | DuckDB build verified; BigQuery target parsed and contract-tested |
| OLTP | [PostgreSQL schema and service-backed CI tests](docs/OLTP.md) | Operational companion, not the analytical warehouse |
| Cloud | [GCS, BigQuery, OIDC, and Terraform design](docs/CLOUD.md) | Deployable and validated without a live GCP apply |
| Orchestration | [Airflow DAG and topology contracts](docs/AIRFLOW.md) | CI plan execution, not a live scheduler run |
| Reliability | [Observability rules](docs/OBSERVABILITY.md) and [official source reconciliation](docs/SOURCE_RECONCILIATION.md) | Local checks and dated official comparisons have different claims |
| Engineering process | [AI-assisted workflow and human review evidence](docs/AI_WORKFLOW.md) | No unmeasured productivity claim |

## Interpretation and limits

- The whiff model estimates `P(whiff | swing)`, the hard-hit model scores eligible batted balls using pre-contact pitch tracking, and Stuff+/Location+/Pitching+ score per-pitch `delta_run_exp`. All three describe post-release pitch quality and must not be presented as pre-pitch forecasts.
- Compare includes a separate **pregame** strikeout forecast (`gbdt_poisson_k`) with adaptive conformal 80% prediction intervals. Its fixed chronological test period ends September 3, 2026; later data refreshes do not silently change test membership. Historical backtests are conditional on the pitcher actually starting; confirmed lineups, injury exits, and pitch-limit information are incomplete.
- A live forecast remains pending until an observed outcome is available. Postponed games and changed starters are not scored as zero strikeouts. See the [forecast monitoring guide](docs/OPERATIONS.md).
- `Whiff rate = whiffs / swings`; `chase rate = out-of-zone swings / out-of-zone pitches`; `hard-hit rate = 95+ mph batted balls / batted balls with measured exit velocity`. Review denominators and sample sizes before comparing players.
- The dashboard supports fantasy research. It does not know every league's roster availability or scoring rules and does not guarantee decisions or outcomes.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/`, `sql/`, `config/` | Extraction, transformations, validation, and pipeline policy |
| `warehouse/`, `oltp/`, `orchestration/` | dbt, PostgreSQL, and Airflow implementations |
| `infra/`, `cloud/`, `benchmarks/` | Cloud infrastructure, verification, and SQL performance evidence |
| `dashboard/` | React application, reviewed JSON snapshot, and build tooling |
| `tests/`, `docs/`, `evidence/` | Regression contracts, detailed engineering evidence, and compact versioned audit manifests |
| `data/`, `database/`, `outputs/`, `logs/` | Generated local data and artifacts; generally excluded from Git |

Primary sources: [Baseball Savant Statcast](https://baseballsavant.mlb.com/statcast_search), [Statcast CSV field documentation](https://baseballsavant.mlb.com/csv-docs), [MLB schedule API](https://statsapi.mlb.com/api/v1/schedule), and [pybaseball documentation](https://github.com/jldbc/pybaseball/blob/master/docs/statcast.md).

Do not commit credentials, raw data, generated databases, model files, logs, or browser profiles. Review [SECURITY.md](SECURITY.md) before publication. No license has been added; all rights are reserved unless the repository owner states otherwise.
