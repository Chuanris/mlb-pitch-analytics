# Portfolio evidence and resume bullets / 作品集證據與履歷重點

Use this page to present verified evidence split across two hiring tracks — **Data Science Track** and **Data Engineering Track** — backed by versioned manifests in [`evidence/ds-evaluation/`](../evidence/ds-evaluation/) and [`evidence/mlb-source-audit/`](../evidence/mlb-source-audit/2026-09-09_2026-09-20.json). Current cleaned regular-season dataset: **`1,403,067` pitches** across `4,787` games and `1,128` pitchers (`2025-03-18` to `2026-09-22`, plus `542` unclassified pitches quarantined in `silver.untracked_pitch`). Credential-free PostgreSQL, dbt, BigQuery, Terraform and Airflow contracts have run successfully in GitHub Actions; do not claim a live GCP deployment until the guarded cloud workflow completes in a personal cloud project.

這一頁將可檢查的作品集證據明確拆分為 **資料科學路線（Data Science Track）** 與 **資料工程路線（Data Engineering Track）**，所有指標皆對應版本化的 [`evidence/ds-evaluation/`](../evidence/ds-evaluation/) 與 [`evidence/mlb-source-audit/`](../evidence/mlb-source-audit/2026-09-09_2026-09-20.json)。目前清理後的例行賽資料為 **`1,403,067` 筆逐球紀錄**、橫跨 `4,787` 場比賽與 `1,128` 位投手（`2025-03-18` 至 `2026-09-22`，另有 `542` 筆無球種標籤投球隔離於 `silver.untracked_pitch`）。PostgreSQL、dbt、BigQuery、Terraform 與 Airflow 的免憑證 contracts 已在 GitHub Actions 成功執行；在 guarded cloud workflow 尚未於個人雲端專案完成前，不要宣稱已正式部署至 GCP。

## Job-description coverage / 職缺條件涵蓋度

### Data Science Track / 資料科學路線

| Capability | Repository evidence | Status |
| --- | --- | --- |
| Predictive modeling & feature physics | Calibrated LightGBM pitch-quality classifiers (`lightgbm_physics_eb_rolling_platt_calibrated`, whiff ROC AUC `0.8017`, log loss `0.41661`, `-19.6%` vs. baseline; `lightgbm_physics_eb_rolling_beta_calibrated`, hard-hit ROC AUC `0.7184`, log loss `0.58874`, `-10.5%`), plus 2025 OOF-calibrated Stuff+ / Location+ / Pitching+ run-value models; see [Data Science methodology](DATA_SCIENCE.md) | Verified on fixed untouched test window (`2026-06-13`–`2026-09-03`) with game-clustered bootstrap 95% CIs |
| Hitter process modeling (SEAGER & Bat Tracking) | Pitch-level `Process+` (`Decision+` SEAGER, `Contact+` Bat Tracking `-0.0904` log loss to `0.8800` ROC AUC, zero-leakage `Power+` `-0.0071` RMSE with validation parsimony override, `HR` Pull-Air null `p = 0.6933`) and 2025→2026 validation (`n = 262`: `wOBA` `rho = 0.1827`, `HR/PA` `rho = 0.4318`) | Verified in [`hitter_process_summary.json`](../evidence/ds-evaluation/hitter_process_summary.json) and [`05_hitter_process_evaluation.ipynb`](../notebooks/05_hitter_process_evaluation.ipynb) |
| Uncertainty & forecasting | Pregame starter strikeout count forecast (`gbdt_poisson_k`, test MAE `1.788` K vs. `1.863` K `recent_starts`, beating `negbin_glm`) with adaptive conformal 80% prediction intervals (`80.2%` empirical coverage at `4.821` K width, `16.8%` narrower than `5.793` K parametric NegBin) | Verified on `2,130` test starts (`1,065` games) in [`start_forecast_summary.json`](../evidence/ds-evaluation/start_forecast_summary.json) |
| Hierarchical / Conditional Empirical Bayes | 3-way OOPSY Conditional EB hitter rate projections (`conditional-rate-eb-v3`) adopting `eb_conditional` for `R`/`HR`/`RBI`/`H` and retaining `naive_season` for `SB` (`0.0000` delta) | Verified across `927` player-weeks per category in [`hitter_eb_validation.json`](../evidence/ds-evaluation/hitter_eb_validation.json) |
| Interpretability & drift monitoring | Exact `TreeExplainer` SHAP + grouped permutation log-loss attribution (`location` `40.9%` whiff / `51.7%` hard-hit), cold-start/pitch-family/count subgroup slices, and PSI/KS feature & monthly calibration drift (`max PSI = 0.0246`) | Verified in [`model_diagnostics.json`](../evidence/ds-evaluation/model_diagnostics.json) and wired into `src.health_check` |
| Decision & ranking backtesting | Offline weekly waiver-streaming backtest (`13` test weeks, `K = 3/5/10`) and 2025→2026 Draft Board cross-season validation (`n = 321` pitchers across 3 weight variants; retained production weights after non-significant `p = 0.586` / `p = 0.856` deltas) | Verified in [`policy_backtest.json`](../evidence/ds-evaluation/policy_backtest.json) |
| Quasi-experimental causal inference | 2025→2026 pitch-arsenal addition study (`79` matched 1:1 pairs, `max \|SMD\|` `0.436 -> 0.057`) comparing TWFE DiD, velocity-controlled DiD, and 5-fold cross-fitted DR AIPW with pre-trend, placebo, negative-control (`fb_release_pos_z` failure documented transparently), and E-value sensitivity checks | Verified in [`causal_study.json`](../evidence/ds-evaluation/causal_study.json) and [`04_causal_pitching_study.ipynb`](../notebooks/04_causal_pitching_study.ipynb) |

### Data Engineering Track / 資料工程路線

| Capability | Repository evidence | Status |
| --- | --- | --- |
| SQL and performance | Window functions, conditional aggregation, incremental dbt model, date partitioning/clustering, plus a reproducible [DuckDB benchmark](SQL_PERFORMANCE.md) with 1/2/4/8 threads, median/p95, exact-result checksums and query plans | Historical 1.35M-row local benchmark measured; current dataset is `1,403,067` rows; live BigQuery metrics pending one cloud run |
| Traditional OLTP | PostgreSQL run/request/watchlist schema, constraints, idempotent writes, transactions, operational indexes and service-backed CI tests | Implemented; local Docker verification depends on Docker availability |
| MPP platform | BigQuery dbt target, merge strategy, `game_date` partition, `pitcher_id, pitch_type` clustering, IaC datasets and an executable verification query | Deployable and contract-tested; live run pending credentials/billing |
| Cloud storage and security | Private versioned GCS, enforced public-access prevention, repository/branch-scoped GitHub OIDC, split deploy/runtime identities and dataset/bucket-scoped runtime grants | Implemented as Terraform; live apply pending |
| Transformation tools | dbt source-to-staging-to-incremental-to-mart DAG, seed, documentation and 20 data tests | Implemented and verified on DuckDB |
| Medallion architecture | Bronze raw source, Silver staging/outcomes (`1,403,067` pitches + `542` quarantined) and Gold analytical/training marts (`39/39` SQL quality checks) | Implemented |
| DevOps & CI contracts | Airflow 3 daily DAG, bounded parallelism, retries/timeouts, PostgreSQL metadata, Git, GitHub Actions, Python/PostgreSQL/dbt tests, Terraform CI, protected cloud plan/apply, and CI numeric parity checks across DS manifests, docs, and notebooks | Six-job CI matrix verified; live scheduler service pending Docker |
| Communication | English-only README for public scanning, dedicated [Data Science methodology](DATA_SCIENCE.md), plus bilingual operations, OLTP, dbt, cloud, Airflow, portfolio and AI-workflow guides | Implemented |
| AI proficiency | [AI workflow](AI_WORKFLOW.md), human-review boundaries, public failure-to-fix case study, PR evidence template and CI-enforced claim contracts | Implemented with traceable evidence; no unmeasured productivity claim |

## Verified evidence / 已驗證證據

### Data Science Evidence Summary / 資料科學實證摘要

- [Data Science methodology](DATA_SCIENCE.md) and the seven versioned manifests in [`evidence/ds-evaluation/`](../evidence/ds-evaluation/) (`279,866` bytes total, `< 500 KB` budget) lock every metric on the `1,403,067`-pitch dataset (`2025-03-18` to `2026-09-22`) with automated CI parity checks against `README.md`, `docs/DATA_SCIENCE.md`, `docs/PORTFOLIO.md`, and audit notebooks `02`–`05`.
- **Pitch quality & run value:** `lightgbm_physics_eb_rolling_platt_calibrated` reached `0.8017` ROC AUC and `0.41661` log loss (`-19.6%`, game-clustered 95% CI `[-0.10388, -0.09945]`, ECE `0.0076`) on `150,947` untouched test swings; `lightgbm_physics_eb_rolling_beta_calibrated` reached `0.7184` ROC AUC and `0.58874` log loss (`-10.5%`, 95% CI `[-0.07220, -0.06660]`) on `54,819` test batted balls. Stuff+ (`0.222775` RMSE), Location+ (`0.219271`), and Pitching+ (`0.219107`) all beat the constant-mean baseline (`p < 0.001`) on `313,857` test pitches.
- **Hitter Process+ (SEAGER / Bat Tracking) & 3-way Conditional EB:** On untouched test (`150,947` swings, `54,512` BBE), Bat Tracking cut `Contact+` log loss by `-0.0904` (ROC AUC `0.8800`) and zero-leakage `Power+` RMSE by `-0.0071` (validation parsimony selected `power_plus_bat_tracking`, while `power_plus_bat_tracking_and_pull_air` is kept for scoring), whereas prior Pull-Air history was null for `HR` (`p = 0.6933`). Cross-season (`n = 262`), `process_plus_2025` matched 2026 `wOBA` (`rho = 0.1827` vs. `0.1865`, `p = 0.98`) and `power_plus_2025` tracked `HR/PA` (`rho = 0.4318` vs. `0.4277`). `conditional-rate-eb-v3` adopted `eb_conditional` for `R` (`-0.0173`), `HR` (`-0.0030`), `RBI` (`-0.0292`), and `H` (`-0.0249`) while rejecting EB for `SB` (`naive_season`, `0.0000` delta).
- **Forecasting & backtests:** Pregame `gbdt_poisson_k` cut starter K MAE to `1.788` (`-0.075` vs. `recent_starts`, 95% CI `[-0.098, -0.050]`, beating `negbin_glm` at `1.792`) with `80.2%` adaptive conformal coverage at `4.821` K width (`-16.8%` narrower than `5.793` K parametric NegBin). Waiver streaming (`13` test weeks) beat heuristic at `K = 3` (`learned_ridge_policy` `+0.949` K/start, `p = 0.038`) and showed directional gains at `K = 5` (`6.938` K `model_k_forecast` and `7.077` K `learned_ridge_policy` vs. `6.785` K, CIs crossing zero). Draft Board 2025→2026 backtesting (`n = 321`) confirmed `composite_2026_skill` Spearman `rho = 0.522` with non-significant challenger deltas (`p = 0.586`, `p = 0.856`), so production weights were retained.
- **Causal inference with honest caveats:** Across `79` 1:1 matched pairs (`max |SMD|` `0.436 -> 0.057`), pitch-arsenal addition was indistinguishable from null on whiff rate (DiD `+0.0028, p = 0.604`; AIPW `+0.0072, p = 0.067`; concurrent velocity drove whiff gains at `+0.94 pp/mph, p = 0.0024`), while improving run value / 100 pitches significantly (DiD `-0.671, p = 0.0003`; AIPW `-0.639, p < 0.0001`; E-value `2.69`, CI bound `1.82`). Pre-trend and placebo tests passed, while negative control `fb_release_pos_z` failed (`-0.042 ft, p = 0.033`), documented explicitly as an arm-slot mechanics caveat.

- [資料科學方法論](DATA_SCIENCE.md) 與 [`evidence/ds-evaluation/`](../evidence/ds-evaluation/) 內七份版本化 JSON manifests（總計 `279,866` bytes，低於 `500 KB` 上限）鎖定 `1,403,067` 筆逐球資料的所有模型與因果指標，並透過 CI 自動檢查 `README.md`、`docs/DATA_SCIENCE.md`、`docs/PORTFOLIO.md` 與 `02`–`05` 稽核 notebooks 的數值一致性。
- **球質與失分期望值模型：** `lightgbm_physics_eb_rolling_platt_calibrated` 在 `150,947` 筆未觸碰測試揮棒上達到 ROC AUC `0.8017`、log loss `0.41661`（較 baseline 降 `19.6%`，以場次分群 bootstrap 95% CI `[-0.10388, -0.09945]`、ECE `0.0076`）；強擊球冠軍達 ROC AUC `0.7184`、log loss `0.58874`（`-10.5%`）。Stuff+（`0.222775` RMSE）／Location+（`0.219271`）／Pitching+（`0.219107`）在 `313,857` 筆測試逐球上皆顯著優於常數基準（`p < 0.001`）。
- **打者 Process+（SEAGER／揮棒追蹤）與三方條件 EB：** 在未觸碰測試集（`150,947` 次揮棒、`54,512` 球擊入球）上，揮棒追蹤讓 `Contact+` log loss 降 `-0.0904`（ROC AUC `0.8800`）、無洩漏 `Power+` RMSE 降 `-0.0071`（驗證精簡閘門選出 `power_plus_bat_tracking`，`power_plus_bat_tracking_and_pull_air` 留作評分步驟），而拉打飛球歷史對 `HR` 為零結果（`p = 0.6933`）。跨季驗證（`n = 262`）`process_plus_2025` 預測 2026 `wOBA` 達 `rho = 0.1827`（對照實測 `0.1865`，`p = 0.98`），`power_plus_2025` 預測 `HR/PA` 達 `rho = 0.4318`（對照 `0.4277`）。`conditional-rate-eb-v3` 在 `R`（`-0.0173`）、`HR`（`-0.0030`）、`RBI`（`-0.0292`）、`H`（`-0.0249`）採用 `eb_conditional`，並在 `SB` 拒絕 EB 保留 `naive_season`（`0.0000` 差異）。
- **先發三振預測與決策回測：** 賽前 `gbdt_poisson_k` 將先發三振 MAE 降至 `1.788`（較 `recent_starts` 降 `0.075`，優於 `negbin_glm` 的 `1.792`），自適應共形 80% 區間實測覆蓋率 `80.2%`、平均寬度 `4.821` K（較參數負二項區間 `5.793` K 窄 `16.8%`）。13 週串流回測在 `K = 3` 由 `learned_ridge_policy` 顯著提升 `+0.949` K/start（`p = 0.038`），`K = 5` 呈正向趨勢（`6.938` 與 `7.077` vs. `6.785` K，CI 跨零）；2025→2026 Draft Board（`n = 321`）證實權重變體與原版無顯著差異（`p = 0.586`、`p = 0.856`），因而保留線上權重。
- **因果推論與誠實識別界線：** 79 組 1:1 配對（`max |SMD|` 由 `0.436` 降至 `0.057`）顯示新增球種對揮空率無顯著效果（DiD `+0.0028, p = 0.604`；AIPW `+0.0072, p = 0.067`；揮空提升主要來自同期球速增加 `+0.94 pp/mph, p = 0.0024`），但每百球失分期望值顯著改善（DiD `-0.671, p = 0.0003`；AIPW `-0.639, p < 0.0001`；E-value `2.69`，CI 下界 `1.82`）。平行趨勢與安慰劑檢定通過，但負控制 `fb_release_pos_z` 未通過（`-0.042 ft, p = 0.033`），已透明揭露為放球點與投球機制伴隨變動之限制。

### Data Engineering Evidence Summary / 資料工程實證摘要

The [observability implementation](OBSERVABILITY.md) persists SQL-quality outcomes and freshness/schema/volume alerts before the existing CLI/Airflow quality gate fails. Synthetic fault tests verify failed retries cannot replace successful baselines and that recovery preserves history. Calendar freshness and total-volume thresholds have documented limits; outbound paging is not configured.

[資料觀測實作](OBSERVABILITY.md)會在既有 CLI／Airflow 品質閘門失敗前，保存 SQL 品質結果及 freshness／schema／筆數提醒。合成故障測試驗證失敗重試不會取代成功基準，並保留恢復歷史。Calendar freshness 與總筆數閾值的限制已記錄；尚未設定外部 paging。

Run `.\.venv\Scripts\python.exe -m src.observability_demo` for a credential-free, in-memory demonstration. Its machine-readable output verifies a healthy date (`pass`), an unsettled date (`attention`), and missing same-date completed-game coverage (`error`). This proves the implemented branch contract; it does not prove upstream source completeness.

The Data Platform CI workflow is configured to publish the same JSON as `observability-contract-evidence` for 30 days, but cite it as a public run artifact only after the updated workflow completes successfully on GitHub.

The live [MLB source reconciliation](SOURCE_RECONCILIATION.md) separately compares official schedule and play-by-play responses with DuckDB. The versioned [September 9–20 manifest](../evidence/mlb-source-audit/2026-09-09_2026-09-20.json) checked 159 final games and 46,843 pitch events across 12 dates. Its documented Raw proxy matched daily official totals on all 12 dates. Silver holds 46,821 tracked pitches plus 22 real pitches Statcast left unclassified, which are quarantined in `silver.untracked_pitch` rather than dropped, so all 12 dates reconcile. This is bounded count-reconciliation evidence, not proof of season-wide or semantic completeness.

執行 `.\.venv\Scripts\python.exe -m src.observability_demo` 可使用不需憑證的 in-memory 展示。機器可讀輸出會驗證健康日期（`pass`）、未定狀態日期（`attention`），以及 completed game 缺少同日 coverage（`error`）。這能證明已實作的分支契約，但不能證明上游來源完整。

Data Platform CI 已設定將同一份 JSON 以 `observability-contract-evidence` 保存 30 天；只有更新後的 workflow 在 GitHub 成功完成，才能把它引用為公開 run artifact。

即時 [MLB 來源對帳](SOURCE_RECONCILIATION.md)會另外將官方 schedule／play-by-play response 與 DuckDB 比較。版本化的 [9 月 9–20 日 manifest](../evidence/mlb-source-audit/2026-09-09_2026-09-20.json) 在 12 天檢查 159 場 Final games 與 46,843 個 pitch events；文件定義的 Raw proxy 每日總數皆與官方一致，Silver 有 46,821 筆已追蹤投球，另有 22 顆 Statcast 未分類的投球隔離在 `silver.untracked_pitch` 而非丟棄，因此 12 天全部對帳通過。這是有限期間的 count reconciliation 證據，不是整季或語意完整性的證明。

Published CI baseline and current local verification:

- [Data platform CI run 34642844311](https://github.com/Chuanris/mlb-pitch-analytics/actions/runs/34642844311) passed all six jobs: Python/pipeline contracts, PostgreSQL integration, two dbt builds, BigQuery parse/MPP contracts, two Terraform module validations and Airflow DAG execution.
- The [AI-assisted engineering case study](AI_WORKFLOW.md) traces an invalid workflow, environment-specific Python/Airflow failures, focused repair commits and the final six-job green run. The PR template requires human review, rejected-suggestion notes, validation evidence and claim/security checks.
- The [SQL performance study](SQL_PERFORMANCE.md) (measured on the earlier September 12, 2026 `1,355,356`-pitch snapshot) benchmarked four workloads. Eight threads produced 1.930x and 1.954x median speedups for full-scan aggregation and the fact/context join; the selective query peaked at four threads and the window workload scaled only 1.165x. All cross-thread result checksums matched.
- The self-contained dashboard snapshot was reduced from 45,673,684 to 42,985,307 bytes (5.9%) and then via lossless `pitch_summary` compaction to 38,412,131 bytes; after merging full DS diagnostics, policy backtests, and causal results on December 24, 2026, the snapshot stands at `38,464,832` bytes (HTML `41,576,449` bytes, deterministic gzip-9 `3,461,381` bytes) — well under the `44,000,000`-byte CI budget with every aggregate recomputed identically.
- `dbt build` completed 25/25 resources: four models, one seed and 20 tests. A second fixture build retained exactly nine pitch rows, proving incremental rerun idempotency. Full-data dbt reconciliation on the earlier `1,355,356`-row baseline matched both analytical marts (`13,288` pitcher/pitch-type rows and `56,191` count-strategy rows).
- The BigQuery target parsed with `dbt-bigquery==1.12.0`; its manifest records merge incrementality, daily partitioning and two clustering keys. Authentication and warehouse execution are still pending.
- Both Terraform modules are included in credential-free CI format/validate contracts. The guarded cloud workflow, OIDC boundary, landing manifest and BigQuery evidence collector are implemented, but no live GCP metrics should be claimed until an `apply` artifact exists.
- The Airflow DAG defines 15 tasks, two parallel stages, a serial DuckDB/dbt barrier, one active run, four active tasks, retries and execution/DAG timeouts. CI successfully imported, serialized and executed it in plan-only `dag.test()` mode; a live scheduler run should not be claimed until Docker or a managed Airflow environment completes it.

已發布的 CI baseline 與目前本機驗證結果：

- [Data platform CI run 34642844311](https://github.com/Chuanris/mlb-pitch-analytics/actions/runs/34642844311) 的六個 jobs 全部成功：Python／pipeline contracts、PostgreSQL integration、兩次 dbt build、BigQuery parse／MPP contracts、兩個 Terraform modules validation，以及 Airflow DAG execution。
- [AI 輔助工程 case study](AI_WORKFLOW.md) 追蹤 invalid workflow、Python／Airflow 環境差異 failures、針對性修正 commits 與最終六個 jobs 全綠的 run；PR template 要求人工審核、被拒絕建議、驗證證據，以及 claims／security checks。
- [SQL 效能研究](SQL_PERFORMANCE.md)（於 2026 年 9 月 12 日的 `1,355,356` 筆逐球快照量測）測試四類 workload。8 threads 讓 full-scan aggregation 與 fact/context join 的 median 分別改善 1.930x 與 1.954x；selective query 在 4 threads 最佳，而 window workload 只改善 1.165x。所有跨 thread 結果 checksums 都一致。
- 自含 dashboard snapshot 先從 45,673,684 降至 42,985,307 bytes（5.9%），再經 `pitch_summary` 無損壓縮降至 38,412,131 bytes；2026 年 12 月 24 日合併完整 DS 診斷、策略回測與因果結果後，snapshot 為 `38,464,832` bytes（HTML `41,576,449` bytes、gzip-9 `3,461,381` bytes），仍大幅低於 `44,000,000` bytes 的 CI 預算。
- `dbt build` 完成 25/25：四個 models、一個 seed、20 個 tests；Fixture 第二次執行維持九筆逐球資料，證明 incremental rerun 冪等；在先前 `1,355,356` 筆基準上，兩個分析 marts（`13,288` 與 `56,191` 筆）與既有 gold 輸出完全對齊。
- BigQuery target 已以 `dbt-bigquery==1.12.0` 成功 parse；manifest 記錄 merge incremental、每日分區與兩個 clustering keys。雲端認證與 warehouse 實跑仍待完成。
- 兩個 Terraform modules 都已加入不需憑證的 CI format／validate contracts；具 guard 的 cloud workflow、OIDC 邊界、landing manifest 與 BigQuery evidence collector 已完成，但在 `apply` artifact 出現前不可宣稱真實 GCP metrics。
- Airflow DAG 定義 15 個 tasks、兩個平行階段、serial DuckDB／dbt barrier、單一 active run、四個 active tasks、retries 與 execution／DAG timeouts。CI 已成功匯入、序列化並以 plan-only `dag.test()` mode 執行；在 Docker 或 managed Airflow environment 真實完成前，不可宣稱 live scheduler run。

## Resume bullets ready to use / 可直接使用的履歷 bullet points

### Data Science Track — English

- Engineered handedness-mirrored pitch-physics, tunneling, and pregame-frozen fastball-differential features over `1,403,067` MLB Statcast pitches; trained Platt/Beta-calibrated LightGBM classifiers with expanding-window CV and game-clustered bootstrap parsimony gates, lifting untouched out-of-time whiff ROC AUC to `0.8017` (`-19.6%` log loss, `0.41661`, 95% CI `[-0.10388, -0.09945]`, ECE `0.0076`) and hard-hit ROC AUC to `0.7184` (`-10.5%` log loss, `0.58874`).
- Built a pitch-level hitter `Process+` stack (SEAGER `Decision+`, Bat-Tracking `Contact+`, zero-leakage `Power+`/`HR`) and 3-way Conditional Empirical Bayes (`conditional-rate-eb-v3`) over `1,403,067` pitches; Bat Tracking reduced untouched-test `Contact+` log loss by `-0.0904` (ROC AUC `0.8800`) and `Power+` RMSE by `-0.0071`, while validation parsimony retained `power_plus_bat_tracking` as champion, reported the `HR` Pull-Air null (`p = 0.6933`), and adopted `eb_conditional` for `R`/`HR`/`RBI`/`H` while rejecting EB for `SB` (`naive_season`, `0.0000` delta).
- Built pitcher-grouped 5-fold OOF-calibrated Stuff+, Location+, and Pitching+ per-pitch run-value models (`313,857` test pitches; Pitching+ RMSE `0.219107`, beating Stuff+, Location+, and constant mean at `p < 0.001`) and wired leak-free OOF skill scores into pregame starter strikeout forecasting.
- Developed a pregame starter strikeout count model (`gbdt_poisson_k`, beating `negbin_glm` and heuristic baselines to `1.788` MAE across `2,130` test starts, `-0.075` vs. `recent_starts`, 95% CI `[-0.098, -0.050]`) paired with adaptive conformal 80% prediction intervals (`80.2%` test coverage at `4.821` K width, `16.8%` narrower than `5.793` K parametric Negative Binomial intervals).
- Designed a quasi-experimental causal study of 2025→2026 pitch-arsenal additions (`79` optimally matched 1:1 pairs reducing `max |SMD|` from `0.436` to `0.057`) using TWFE DiD, velocity-controlled DiD, and 5-fold cross-fitted DR AIPW; found null whiff-rate ATT (`+0.0028` DiD / `+0.0072` AIPW, driven instead by concurrent velocity `+0.94 pp/mph`), significant run-value improvement (`-0.671` DiD / `-0.639` AIPW per 100 pitches; E-value `2.69`, CI bound `1.82`), and transparently reported a failed `fb_release_pos_z` negative control (`-0.042 ft, p = 0.033`).
- Built SHAP (`TreeExplainer`) + grouped permutation diagnostics, subgroup cold-start audits, PSI/KS drift monitoring (`max PSI = 0.0246` across the 2026 ABS zone shift), and offline streaming/Draft Board backtests (`n = 321`) backed by seven CI-verified JSON evidence manifests.

### Data Science Track — 繁體中文

- 在 `1,403,067` 筆 MLB Statcast 逐球資料上建構左右投鏡像球路物理、共軌（tunneling）與賽前凍結速球差值特徵；以展開式時間序列 CV、場次分群 bootstrap 精簡閘門與 Platt／Beta 機率校準訓練 LightGBM 球質模型，在未觸碰測試集將揮空 ROC AUC 提升至 `0.8017`（log loss `0.41661`，較基準降 `19.6%`，95% CI `[-0.10388, -0.09945]`、ECE `0.0076`）、強擊球 ROC AUC 提升至 `0.7184`（log loss `0.58874`，`-10.5%`）。
- 建置逐球打者 `Process+` 模型組（SEAGER `Decision+`、揮棒追蹤 `Contact+`、無洩漏 `Power+`/`HR`）與三方條件 Empirical Bayes（`conditional-rate-eb-v3`）；揮棒追蹤在未觸碰測試集將 `Contact+` log loss 降 `-0.0904`（ROC AUC `0.8800`）、`Power+` RMSE 降 `-0.0071`，並由驗證精簡閘門選出 `power_plus_bat_tracking` 冠軍、誠實回報 `HR` 拉打飛球零結果（`p = 0.6933`），同時在 `R`/`HR`/`RBI`/`H` 採用 `eb_conditional` 並在 `SB` 拒絕 EB（保留 `naive_season`、`0.0000` 差異）。
- 建置以 2025 年投手分組 5-fold OOF 校準之 Stuff+、Location+ 與 Pitching+ 逐球失分期望值模型（`313,857` 筆測試逐球；Pitching+ RMSE `0.219107`，顯著優於 Stuff+、Location+ 與常數基準，`p < 0.001`），並將無洩漏 OOF 能力值銜接至賽前先發預測。
- 開發賽前先發三振計數模型（`gbdt_poisson_k`，在 `2,130` 場測試先發上將 MAE 降至 `1.788`，顯著優於 `negbin_glm` 與 `recent_starts` 的 `-0.075`、95% CI `[-0.098, -0.050]`），搭配自適應共形 80% 預測區間（實測覆蓋率 `80.2%`、平均寬度 `4.821` K，較參數負二項區間 `5.793` K 窄 `16.8%`）。
- 設計 2025→2026 新增球種之準實驗因果研究（`79` 組 1:1 最佳化配對將 `max |SMD|` 由 `0.436` 降至 `0.057`），對照 TWFE DiD、球速控制 DiD 與 5-fold 交叉擬合 DR AIPW；驗證新增球種對揮空率無顯著效果（DiD `+0.0028`／AIPW `+0.0072`，改由球速變動 `+0.94 pp/mph` 主導），但顯著降低每百球失分期望值（DiD `-0.671`／AIPW `-0.639`；E-value `2.69`，CI 下界 `1.82`），並誠實揭露負控制 `fb_release_pos_z` 未通過（`-0.042 ft, p = 0.033`）。
- 建立 SHAP（`TreeExplainer`）與分群置換歸因、冷啟動子群稽核、PSI／KS 特徵飄移監控（跨 2026 ABS 好球帶調整 `max PSI = 0.0246`），以及串流／Draft Board 離線回測（`n = 321`），全數以七份版本化 JSON manifests 與 CI 數值一致性檢查鎖定。

### Data Engineering Track — English

- Built a tested medallion analytics pipeline for `1,403,067` cleaned MLB Statcast regular-season pitches (`4,787` games, `1,128` pitchers) using Python, DuckDB, SQL and dbt, guarded by `39` SQL quality checks, an untracked-pitch quarantine table (`silver.untracked_pitch`), and 20 dbt data tests.
- Implemented a persistent DuckDB observability gate with freshness/schema/SQL-quality history, post-scoring ML drift checks, and same-date game coverage; separated deterministic integrity errors from unsettled/baseline/volume uncertainty, integrated Airflow failure propagation, and verified the contract with regression tests plus an in-memory demo.
- Built a versioned official MLB schedule/live-feed audit at game and plate-appearance grain; checked 159 final games and 46,843 pitch events across 12 dates, matched a documented Raw proxy on all 12, and quarantined 22 unclassified Statcast pitches in `silver.untracked_pitch` so all 12 dates reconcile without overstating completeness.
- Engineered a deployable GCS/BigQuery MPP platform with Terraform, merge-based dbt incrementality, daily partitioning, clustering and parallel execution while retaining a zero-cost DuckDB development target.
- Secured cloud CI/CD with repository- and branch-scoped GitHub OIDC, separate infrastructure/runtime identities, private versioned object storage, least-privilege dataset grants, manual approval and query-cost guards.
- Orchestrated a 15-task Airflow 3 daily pipeline with safe parallel extraction/product branches, serialized DuckDB/dbt write barriers, retry and timeout policies, overlap prevention and final health gates; validated DAG serialization and complete plan-only execution in GitHub Actions.
- Engineered a PostgreSQL OLTP companion for mutable pipeline and forecast state with relational constraints, transactional writes, idempotency keys and workload-specific indexes; automated service-backed integration tests in GitHub Actions.
- Built a reproducible DuckDB SQL benchmark over 1.36M pitch facts (earlier snapshot) with scans, filters, hash joins and partitioned windows; verified exact results across 1/2/4/8 threads and measured up to 1.95x median speedup while documenting non-linear scaling and cache limits.
- Reduced a self-contained dashboard snapshot from `45.7 MB` to `38.5 MB` (even after adding full DS diagnostic payloads) via lossless encoding without changing analytical grain or metric outputs; added CI-enforced raw, gzip, query-size, row-count, and DS evidence-parity gates.
- Published an English-only README, dedicated [Data Science methodology](DATA_SCIENCE.md), and bilingual engineering guides, applying human-reviewed AI-assisted workflows (`docs/AI_WORKFLOW.md`) without inventing productivity metrics or live-cloud claims.

### Data Engineering Track — 繁體中文

- 使用 Python、DuckDB、SQL 與 dbt 建立具測試的 Medallion 分析管線，處理 `1,403,067` 筆清理後 MLB Statcast 例行賽逐球資料（`4,787` 場、`1,128` 位投手），配備 `39` 項 SQL 品質檢查、未分類投球隔離表（`silver.untracked_pitch`）與 20 項 dbt 測試。
- 實作持久化 DuckDB observability gate，涵蓋 freshness／schema／SQL 品質歷史、模型飄移監控與同日場次 coverage；區分確定性 integrity errors 與 unsettled／baseline／volume 不確定性、串接 Airflow 失敗傳遞，並以回歸測試及 in-memory demo 驗證契約。
- 建立版本化的 MLB 官方 schedule／live-feed 稽核，以 game 與 plate-appearance grain 在 12 天檢查 159 場 Final games 與 46,843 個 pitch events；12 天的文件化 Raw proxy 都一致，並將 22 筆 Statcast 未分類投球隔離至 `silver.untracked_pitch` 使 12 天全部對帳通過。
- 使用 Terraform 建立可部署的 GCS／BigQuery MPP 平台，結合 dbt merge incremental、每日分區、clustering 與平行執行，同時保留零成本 DuckDB 開發 target。
- 以限定 repository／branch 的 GitHub OIDC、分離的 infrastructure／runtime identities、私有版本化 object storage、最小權限 dataset grants、人工核准與 query-cost guards 強化雲端 CI/CD。
- 使用 Airflow 3 編排 15-task daily pipeline，包含安全平行的 extraction／product branches、序列化 DuckDB／dbt write barriers、retry／timeout policies、防止重疊執行與最終 health gates，並在 GitHub Actions 驗證 DAG serialization 與完整 plan-only execution。
- 為可變動的 pipeline 與預測狀態建立 PostgreSQL OLTP 配套，涵蓋關聯約束、交易式寫入、冪等鍵與依工作負載設計的索引，並在 GitHub Actions 自動執行 service-backed integration tests。
- 建立可重跑的 DuckDB SQL benchmark，涵蓋 136 萬筆逐球 facts（前期快照）的 scan、filter、hash join 與 partitioned window；驗證 1／2／4／8 threads 結果完全一致、量測最高 1.95x median speedup，並記錄非線性 scaling 與 cache 限制。
- 在不改分析 grain 或指標輸出的前提下透過無損編碼將自含 dashboard snapshot 由 `45.7 MB` 降至 `38.5 MB`（含完整 DS 診斷與因果 payload），並加入 CI 強制執行的 raw、gzip、query-size、row-count 與 DS 數值一致性閘門。
- 以英文 README、專章 [資料科學方法論](DATA_SCIENCE.md) 與雙語工程指南呈現架構、驗證結果與邊界，並以經人工審核的 AI 輔助工程記錄（`docs/AI_WORKFLOW.md`）追蹤修正與六個 jobs 全綠證據鏈。

## Interview story / 面試敘事

### Data Science Track Story / 資料科學面試敘事

1. **Leakage discipline first:** Explain the strict separation between post-release pitch quality (whiff, hard-hit, Stuff+/Location+/Pitching+) and pregame starter strikeout forecasting, plus pitcher-grouped 5-fold OOF predictions and fixed chronological test boundaries (`2026-06-13` to `2026-09-03`).
2. **Statistical rigor over point-estimate hunting:** Show how game-clustered paired bootstrap parsimony gates rejected `EB rolling` on HGB alone (`p = 0.404` whiff), retained production Draft Board weights (`p = 0.586`, `p = 0.836`), and auto-rejected `SB` shrinkage (`0.0000` delta) when validation failed.
3. **Uncertainty & interpretability:** Contrast adaptive conformal intervals (`80.1%` coverage, `4.852` K width) against parametric NegBin (`5.780` K), and walk through `TreeExplainer` SHAP + permutation attribution showing location drives 41–52% of post-release prediction while cold-start debut hard-hit ECE (`0.0594`) remains a known limit.
4. **Epistemic honesty in causal inference:** Walk through the pitch-arsenal study (`79` pairs, `max |SMD| = 0.057`) explaining why whiff ATT is null (velocity confounder `+0.94 pp/mph` explains whiff gains), why run-value ATT (`-0.671` DiD / `-0.639` AIPW, E-value `2.69`) is substantive, and why reporting the failed `fb_release_pos_z` negative control (`-0.042 ft, p = 0.033`) strengthens rather than weakens scientific credibility.

1. **先談防洩漏紀律：** 清楚區分球出後球質模型（揮空、強擊、Stuff+/Location+/Pitching+）與賽前先發三振預測，以及投手分組 5-fold OOF 與固定時間測試窗（`2026-06-13` 至 `2026-09-03`）。
2. **統計檢定勝過盲追點估計：** 說明場次分群 bootstrap 精簡閘門如何拒絕未達顯著的 HGB+EB（`p = 0.404`）、保留無顯著差異的 Draft Board 權重（`p = 0.586`、`p = 0.836`），以及自動拒絕 `SB` EB 縮減（`0.0000` 差異）避免回歸退步。
3. **不確定性與可解釋性：** 對照自適應共形區間（`80.1%` 覆蓋、`4.852` K 寬度）與參數負二項（`5.780` K），並用 SHAP 與分群置換說明控球佔 41–52% 歸因，同時坦承菜鳥冷啟動強擊 ECE（`0.0594`）的限制。
4. **因果推論的誠實態度：** 走讀新增球種研究（`79` 對、`max |SMD| = 0.057`），說明揮空率為零結果（實際由同期球速 `+0.94 pp/mph` 驅動）、每百球失分期望值顯著改善（`-0.671` DiD／`-0.639` AIPW，E-value `2.69`），以及為何主動呈現負控制 `fb_release_pos_z` 未通過（`-0.042 ft, p = 0.033`）反而體現嚴謹的識別判讀。

### Data Engineering Track Story / 資料工程面試敘事

1. Start with the separation of workloads: PostgreSQL owns mutable operational state; DuckDB/BigQuery owns analytical scans.
2. Walk through the dbt lineage from raw source to deduplicated staging, incremental pitch outcomes and two marts, plus `silver.untracked_pitch` quarantine for null-`pitch_type` Statcast rows.
3. Explain denominator correctness: whiffs divide by swings, chase events by out-of-zone pitches, and hard hits by measured batted balls.
4. Show the migration safety net: deterministic edge-case fixture plus full-data reconciliation against existing gold outputs and CI numeric parity contracts across `evidence/ds-evaluation/`, docs, and notebooks.
5. Explain the cloud trust boundary and MPP proof: Terraform separates bootstrap/platform state, OIDC replaces stored keys, dbt runs under a narrower identity, and the final artifact measures bytes and slot time. Be explicit that live numbers require a successful cloud run.
6. Show orchestration judgment rather than only the graph: parallelize disjoint I/O and read-only products, serialize the shared DuckDB writer, cap concurrency, fail before extraction when the frozen model release is invalid, and finish with a health gate.
7. Open the SQL benchmark evidence: explain why scan/join scaling differed from selective/window workloads, why median and p95 both matter, and how exact checksums caught parallel floating-point reduction differences before the fixed-point repair.

1. 先說明工作負載分離：PostgreSQL 負責會變動的操作狀態；DuckDB／BigQuery 負責分析掃描。
2. 依序展示 dbt lineage：raw source、去重 staging、incremental 逐球結果、兩個 marts，以及處理 Statcast 無球種標籤的 `silver.untracked_pitch` 隔離表。
3. 解釋分母正確性：揮空除以揮棒、追打除以好球帶外投球、強擊球除以有測得初速的擊球。
4. 展示遷移與證據安全網：含邊界案例的 deterministic fixture、完整資料對既有 gold 的 reconciliation，以及鎖定 `evidence/ds-evaluation/`、文件與 notebooks 的 CI 數值一致性檢查。
5. 說明 cloud trust boundary 與 MPP 證據：Terraform 拆分 bootstrap／platform state、OIDC 取代已儲存金鑰、dbt 使用較小權限 identity，最終 artifact 量測 bytes 與 slot time；同時明確指出真實數值必須來自成功的雲端執行。
6. 不只展示 DAG 圖，也解釋 orchestration 判斷：不重疊的 I/O 與 read-only products 才平行化；共享 DuckDB writer 保持序列；限制 concurrency；frozen model release 無效時在 extraction 前失敗；最後以 health gate 收尾。
7. 打開 SQL benchmark 證據：說明 scan／join 與 selective／window workloads 為何呈現不同 scaling、median 與 p95 為何都重要，以及 exact checksum 如何先抓到平行浮點歸約差異，再以 fixed-point 修正。

### Conditional bullet after a successful cloud run / 雲端成功執行後才可使用

Replace the bracketed values only from `bigquery_verification.json`:

- Deployed and verified a BigQuery medallion pipeline through keyless GitHub OIDC; validated 9 deduplicated pitch facts and measured a partition-filtered query at `[bytes processed]` bytes and `[slot_millis]` slot-ms under a 100 MB billing guard.

只能用 `bigquery_verification.json` 的真實數字替換括號：

- 透過無長效金鑰的 GitHub OIDC 部署並驗證 BigQuery Medallion pipeline；確認 9 筆去重逐球 facts，並在 100 MB billing guard 下量測分區篩選查詢的 `[bytes processed]` bytes 與 `[slot_millis]` slot-ms。
