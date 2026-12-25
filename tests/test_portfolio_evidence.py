from __future__ import annotations

import json
from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
AI_GUIDE = ROOT / "docs" / "AI_WORKFLOW.md"
DATA_SCIENCE_GUIDE = ROOT / "docs" / "DATA_SCIENCE.md"
SQL_GUIDE = ROOT / "docs" / "SQL_PERFORMANCE.md"
SOURCE_RECONCILIATION = ROOT / "docs" / "SOURCE_RECONCILIATION.md"
PORTFOLIO = ROOT / "docs" / "PORTFOLIO.md"
OPERATIONS = ROOT / "docs" / "OPERATIONS.md"
README = ROOT / "README.md"
PR_TEMPLATE = ROOT / ".github" / "pull_request_template.md"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
SOURCE_AUDIT = ROOT / "evidence" / "mlb-source-audit" / "2026-09-09_2026-09-20.json"
DS_EVIDENCE_DIR = ROOT / "evidence" / "ds-evaluation"
EXPECTED_DS_MANIFESTS = (
    "model_evaluation_summary.json",
    "model_diagnostics.json",
    "start_forecast_summary.json",
    "hitter_eb_validation.json",
    "hitter_process_summary.json",
    "policy_backtest.json",
    "causal_study.json",
)
HITTER_PROCESS_MAX_BYTES = 80_000
DS_EVIDENCE_MAX_BYTES = 500_000


class PortfolioEvidenceContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ai_guide = AI_GUIDE.read_text(encoding="utf-8")
        cls.sql_guide = SQL_GUIDE.read_text(encoding="utf-8")
        cls.source_reconciliation = SOURCE_RECONCILIATION.read_text(encoding="utf-8")
        cls.portfolio = PORTFOLIO.read_text(encoding="utf-8")
        cls.operations = OPERATIONS.read_text(encoding="utf-8")
        cls.readme = README.read_text(encoding="utf-8")
        cls.pr_template = PR_TEMPLATE.read_text(encoding="utf-8")
        cls.ci_workflow = CI_WORKFLOW.read_text(encoding="utf-8")
        cls.ci_contract = yaml.load(cls.ci_workflow, Loader=yaml.BaseLoader)
        cls.source_audit = json.loads(SOURCE_AUDIT.read_text(encoding="utf-8"))

    def test_ai_case_study_links_failed_diagnostic_and_green_runs(self):
        for run_id in ("34539763740", "34540591806", "34540760348"):
            self.assertIn(
                f"https://github.com/Chuanris/mlb-pitch-analytics/actions/runs/{run_id}",
                self.ai_guide,
            )
        for commit in ("a75a99d", "56fcafb", "198bbfc"):
            self.assertIn(
                f"https://github.com/Chuanris/mlb-pitch-analytics/commit/{commit}",
                self.ai_guide,
            )

    def test_ai_case_study_keeps_claim_boundaries_explicit(self):
        for boundary in (
            "does not prove a data refresh",
            "do not prove a live GCP deployment",
            "not a continuously running scheduler",
            "does not claim a percentage productivity gain or hours saved",
        ):
            self.assertIn(boundary, self.ai_guide)

    def test_pr_template_requires_human_review_and_evidence(self):
        for field in (
            "Human review performed",
            "Suggestions corrected or rejected",
            "Evidence used to verify the result",
            "No secrets, credentials, generated databases or personal practice files",
            "Cloud and production claims match the linked evidence",
        ):
            self.assertIn(field, self.pr_template)

    def test_readme_and_portfolio_expose_ai_evidence(self):
        self.assertIn("docs/AI_WORKFLOW.md", self.readme)
        self.assertIn("[AI workflow](AI_WORKFLOW.md)", self.portfolio)
        self.assertNotIn("Process evidence pending a published PR", self.portfolio)

    def test_readme_and_portfolio_expose_sql_performance_evidence(self):
        self.assertIn("docs/SQL_PERFORMANCE.md", self.readme)
        self.assertIn("[DuckDB benchmark](SQL_PERFORMANCE.md)", self.portfolio)
        for boundary in (
            "not called a cold-cache result",
            "does not claim physical partition pruning",
            "cross-thread correctness checks",
        ):
            self.assertIn(boundary, self.sql_guide)

    def test_observability_demo_is_discoverable_without_overclaiming(self):
        command = ".\\.venv\\Scripts\\python.exe -m src.observability_demo"
        for document in (self.readme, self.portfolio, self.operations):
            self.assertIn(command, document)
        self.assertIn("does not prove upstream source completeness", self.portfolio)

    def test_ci_publishes_observability_contract_evidence(self):
        steps = self.ci_contract["jobs"]["python-and-pipeline-contracts"]["steps"]
        by_name = {step["name"]: step for step in steps}
        generate = by_name["Generate observability contract evidence"]
        upload = by_name["Upload observability contract evidence"]

        self.assertIn(
            "python -m src.observability_demo > outputs/ci/observability-demo.json",
            generate["run"],
        )
        self.assertIn("python -m json.tool", generate["run"])
        self.assertEqual(upload["uses"], "actions/upload-artifact@v6")
        self.assertEqual(upload["with"]["name"], "observability-contract-evidence")
        self.assertEqual(upload["with"]["path"], "outputs/ci/observability-demo.json")
        self.assertEqual(upload["with"]["if-no-files-found"], "error")
        self.assertEqual(upload["with"]["retention-days"], "30")

        names = [step["name"] for step in steps]
        self.assertLess(
            names.index("Validate the full pipeline plan"),
            names.index("Generate observability contract evidence"),
        )

    def test_source_reconciliation_evidence_has_explicit_claim_boundaries(self):
        self.assertIn("docs/SOURCE_RECONCILIATION.md", self.readme)
        self.assertIn("[MLB source reconciliation](SOURCE_RECONCILIATION.md)", self.portfolio)
        audit_link = "evidence/mlb-source-audit/2026-09-09_2026-09-20.json"
        self.assertIn(audit_link, self.readme)
        self.assertIn(f"../{audit_link}", self.source_reconciliation)
        self.assertIn(f"../{audit_link}", self.portfolio)

        summary = self.source_audit["summary"]
        for document in (self.readme, self.source_reconciliation):
            for value in (
                summary["official_final_games"],
                summary["official_plate_appearances"],
                summary["official_pitch_plate_appearances"],
                summary["official_pitch_events"],
                summary["raw_pitch_proxy_rows"],
                summary["silver_pitch_rows"],
            ):
                self.assertIn(f"{value:,}", document)

        self.assertIn("all plays", self.source_reconciliation.lower())
        self.assertIn("pitch-bearing plate appearances", self.source_reconciliation.lower())
        self.assertIn("not an independent audit of MLB", self.source_reconciliation)
        self.assertNotIn("zero context games", self.source_reconciliation)
        self.assertNotIn("0 context games", self.source_reconciliation)

    def test_versioned_source_audit_is_reproducible_and_publishable(self):
        command = ".\\.venv\\Scripts\\python.exe -m src.build_mlb_source_audit"
        for document in (self.readme, self.source_reconciliation, self.operations):
            self.assertIn(command, document)
        self.assertIn(
            "dashboard/tests/snapshot-integrity.test.mjs",
            self.operations,
        )

    def test_readme_language_claim_matches_english_only_readme(self):
        self.assertFalse(any("\u4e00" <= character <= "\u9fff" for character in self.readme))
        self.assertIn("English-only README", self.portfolio)

    def test_ds_evidence_manifests_exist_and_stay_compact(self):
        self.assertTrue(DS_EVIDENCE_DIR.is_dir(), "evidence/ds-evaluation/ directory is missing")
        self.assertEqual(len(EXPECTED_DS_MANIFESTS), 7)
        for filename in EXPECTED_DS_MANIFESTS:
            path = DS_EVIDENCE_DIR / filename
            self.assertTrue(path.is_file(), f"Missing DS evidence manifest: {filename}")
            size = path.stat().st_size
            self.assertGreater(size, 0, f"Empty DS evidence manifest: {filename}")
            if filename == "hitter_process_summary.json":
                self.assertLessEqual(
                    size,
                    HITTER_PROCESS_MAX_BYTES,
                    f"{filename} size {size:,} bytes exceeds {HITTER_PROCESS_MAX_BYTES:,} bytes",
                )
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload.get("schema_version"), "1.0.0")
        dir_total = sum(p.stat().st_size for p in DS_EVIDENCE_DIR.rglob("*") if p.is_file())
        self.assertLess(
            dir_total,
            DS_EVIDENCE_MAX_BYTES,
            f"evidence/ds-evaluation/ total size {dir_total:,} bytes exceeds {DS_EVIDENCE_MAX_BYTES:,} bytes",
        )

    def test_readme_and_docs_match_ds_evidence_metrics(self):
        self.assertTrue(DATA_SCIENCE_GUIDE.is_file(), "docs/DATA_SCIENCE.md is missing")
        ds_doc = DATA_SCIENCE_GUIDE.read_text(encoding="utf-8")

        eval_summary = json.loads(
            (DS_EVIDENCE_DIR / "model_evaluation_summary.json").read_text(encoding="utf-8")
        )
        diagnostics = json.loads(
            (DS_EVIDENCE_DIR / "model_diagnostics.json").read_text(encoding="utf-8")
        )
        start_forecast = json.loads(
            (DS_EVIDENCE_DIR / "start_forecast_summary.json").read_text(encoding="utf-8")
        )
        hitter_eb = json.loads(
            (DS_EVIDENCE_DIR / "hitter_eb_validation.json").read_text(encoding="utf-8")
        )
        policy = json.loads(
            (DS_EVIDENCE_DIR / "policy_backtest.json").read_text(encoding="utf-8")
        )
        causal = json.loads(
            (DS_EVIDENCE_DIR / "causal_study.json").read_text(encoding="utf-8")
        )

        # Cross-links
        self.assertIn("docs/DATA_SCIENCE.md", self.readme)
        self.assertIn("evidence/ds-evaluation/", self.readme)
        self.assertIn("evidence/ds-evaluation/", ds_doc)

        # Whiff & Hard-hit champions, ROC AUC, log loss, and bootstrap 95% CIs
        whiff = eval_summary["whiff"]
        whiff_champ = whiff["champion"]
        whiff_test = whiff["metrics"][whiff_champ]["test"]
        whiff_boot = whiff["test_bootstrap_vs_baseline"]

        hh = eval_summary["hard_hit"]
        hh_champ = hh["champion"]
        hh_test = hh["metrics"][hh_champ]["test"]
        hh_boot = hh["test_bootstrap_vs_baseline"]

        # Run-value (Stuff+ / Location+ / Pitching+)
        rv = eval_summary["run_value"]
        stuff_rmse = rv["metrics"]["stuff"]["test"]["rmse"]
        loc_rmse = rv["metrics"]["location"]["test"]["rmse"]
        pp_rmse = rv["metrics"]["pitching_plus"]["test"]["rmse"]
        pp_boot = rv["test_bootstraps"]["pitching_plus_vs_baseline"]

        # Start forecast & adaptive conformal intervals
        sf_champ = start_forecast["champion"]
        sf_row = next(m for m in start_forecast["models"] if m["model"] == sf_champ)
        sf_boot = start_forecast["bootstrap_vs_recent_starts"]

        # Causal ATTs & refutation
        whiff_did = causal["estimators"]["whiff_rate"]["did"]
        whiff_aipw = causal["estimators"]["whiff_rate"]["aipw"]
        rv_did = causal["estimators"]["run_value_per_100"]["did"]
        rv_aipw = causal["estimators"]["run_value_per_100"]["aipw"]
        neg_ctrl_z = causal["refutations"]["negative_control"]["fb_release_pos_z"]
        max_smd_before = causal["covariate_balance"]["max_abs_smd_before"]
        max_smd_after = causal["covariate_balance"]["max_abs_smd_after"]

        shared_expected_tokens = (
            whiff_champ,
            f"{whiff_test['rows']:,}",
            f"{whiff_test['roc_auc']:.4f}",
            f"{whiff_test['log_loss']:.5f}",
            f"{whiff_test['expected_calibration_error']:.4f}",
            f"{whiff_boot['ci_low']:.5f}",
            f"{whiff_boot['ci_high']:.5f}",
            hh_champ,
            f"{hh_test['rows']:,}",
            f"{hh_test['roc_auc']:.4f}",
            f"{hh_test['log_loss']:.5f}",
            f"{hh_boot['ci_low']:.5f}",
            f"{hh_boot['ci_high']:.5f}",
            f"{stuff_rmse:.6f}",
            f"{loc_rmse:.6f}",
            f"{pp_rmse:.6f}",
            sf_champ,
            f"{sf_row['mae']:.3f}",
            f"{sf_row['mean_interval_width']:.3f}",
            f"{sf_row['interval_coverage'] * 100:.1f}%",
            f"{sf_boot['ci_low']:.3f}",
            f"{sf_boot['ci_high']:.3f}",
            f"{rv_did['att']:.3f}",
            f"{rv_aipw['att']:.3f}",
            f"{whiff_did['att']:+.4f}",
            f"{whiff_aipw['att']:+.4f}",
            "1,403,067",
            "4,787",
        )
        stale_doc_tokens = (
            "1,403,065",
            "4,788 games",
            "150,945 swings",
            "54,816 batted balls",
            "ridge_k",
            "release_pos_x_arm_side",
        )
        for doc_name, document in (("README.md", self.readme), ("docs/DATA_SCIENCE.md", ds_doc)):
            for token in shared_expected_tokens:
                self.assertIn(token, document, f"{doc_name} missing DS evidence token {token!r}")
            for stale in stale_doc_tokens:
                self.assertNotIn(stale, document, f"{doc_name} still contains stale token {stale!r}")
        for stale in stale_doc_tokens:
            self.assertNotIn(stale, self.portfolio, f"docs/PORTFOLIO.md still contains stale token {stale!r}")

        # Detailed DS guide parity (diagnostics, hitter EB, policy backtest, draft board, causal refutations)
        sb_row = next(c for c in hitter_eb["categories"] if c["metric"] == "SB")
        hr_row = next(c for c in hitter_eb["categories"] if c["metric"] == "HR")
        rbi_row = next(c for c in hitter_eb["categories"] if c["metric"] == "RBI")
        self.assertFalse(sb_row["adopted_eb"])

        k5 = policy["streaming_policy_backtest"]["by_k"]["5"]["policies"]
        draft = policy["draft_board_cross_season_backtest"]
        orig_rho = draft["variants"]["original_draft_board"]["targets"]["composite_2026_skill"]["spearman_rho"]
        stab_p = draft["comparisons_vs_original"]["stability_weighted_observed"]["composite_2026_skill"]["p_value"]
        oof_p = draft["comparisons_vs_original"]["oof_model_enhanced"]["composite_2026_skill"]["p_value"]
        max_psi = diagnostics["feature_drift"]["summary"]["max_psi"]

        for token in (
            f"{pp_boot['diff']:.6f}",
            f"{sf_row['bayes_interval_width_80']:.3f}",
            "negbin_glm",
            f"{max_psi:.4f}",
            f"{rbi_row['mae_delta_eb_minus_season']:.4f}",
            f"{hr_row['mae_delta_eb_minus_season']:+.4f}",
            "0.0000",
            f"{k5['model_k_forecast']['realized_means']['strikeouts']:.3f}",
            f"{k5['learned_ridge_policy']['realized_means']['strikeouts']:.3f}",
            f"{k5['heuristic_stream_score']['realized_means']['strikeouts']:.3f}",
            f"{draft['sample']['qualified_both_seasons']}",
            f"{orig_rho:.3f}",
            f"{stab_p:.3f}",
            f"{oof_p:.3f}",
            f"{max_smd_before:.3f}",
            f"{max_smd_after:.3f}",
            f"{neg_ctrl_z['att']:.3f}",
            f"{neg_ctrl_z['p_value']:.3f}",
            f"{causal['refutations']['sensitivity']['run_value_per_100']['e_value_point']:.2f}",
        ):
            self.assertIn(token, ds_doc, f"docs/DATA_SCIENCE.md missing detailed token {token!r}")

    def test_notebooks_have_zero_stale_hardcoded_metrics(self):
        eval_summary = json.loads(
            (DS_EVIDENCE_DIR / "model_evaluation_summary.json").read_text(encoding="utf-8")
        )
        causal = json.loads(
            (DS_EVIDENCE_DIR / "causal_study.json").read_text(encoding="utf-8")
        )

        def read_notebook(notebook_name: str) -> tuple[str, str]:
            nb = json.loads((ROOT / "notebooks" / notebook_name).read_text(encoding="utf-8"))
            tldr = "".join(nb["cells"][0]["source"])
            all_cells = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
            return tldr, all_cells

        common_stale = (
            "1,403,065",
            "4,788 games",
            "150,945 swings",
            "54,816 batted balls",
            "ridge_k",
            "release_pos_x_arm_side",
        )

        whiff = eval_summary["whiff"]
        whiff_champ = whiff["champion"]
        whiff_test = whiff["metrics"][whiff_champ]["test"]
        whiff_base = whiff["metrics"]["smoothed_group_baseline"]["test"]
        nb02_tldr, nb02_all = read_notebook("02_whiff_model_evaluation.ipynb")
        for token in (
            whiff_champ,
            f"{whiff_test['log_loss']:.5f}",
            f"{whiff_base['log_loss']:.5f}",
            f"{whiff_test['roc_auc']:.4f}",
        ):
            self.assertIn(token, nb02_tldr)
        for stale in ("0.422", "0.795") + common_stale:
            self.assertNotIn(stale, nb02_all, f"02_whiff_model_evaluation.ipynb contains stale token {stale!r}")

        hh = eval_summary["hard_hit"]
        hh_champ = hh["champion"]
        hh_test = hh["metrics"][hh_champ]["test"]
        hh_base = hh["metrics"]["smoothed_group_baseline"]["test"]
        nb03_tldr, nb03_all = read_notebook("03_hard_hit_model_evaluation.ipynb")
        for token in (
            hh_champ,
            f"{hh_test['log_loss']:.5f}",
            f"{hh_base['log_loss']:.5f}",
            f"{hh_test['roc_auc']:.4f}",
        ):
            self.assertIn(token, nb03_tldr)
        for stale in ("0.594", "0.712") + common_stale:
            self.assertNotIn(stale, nb03_all, f"03_hard_hit_model_evaluation.ipynb contains stale token {stale!r}")

        nb04_tldr, nb04_all = read_notebook("04_causal_pitching_study.ipynb")
        for token in (
            str(causal["sample_counts"]["matched_pairs"]),
            f"{causal['covariate_balance']['max_abs_smd_before']:.3f}",
            f"{causal['covariate_balance']['max_abs_smd_after']:.3f}",
            f"{causal['estimators']['whiff_rate']['did']['att']:+.4f}",
            f"{causal['estimators']['whiff_rate']['aipw']['att']:+.4f}",
            f"{causal['estimators']['run_value_per_100']['did']['att']:.3f}",
            f"{causal['estimators']['run_value_per_100']['aipw']['att']:.3f}",
            "FAIL",
        ):
            self.assertIn(token, nb04_tldr)
        for stale in common_stale:
            self.assertNotIn(stale, nb04_all, f"04_causal_pitching_study.ipynb contains stale token {stale!r}")

    def test_portfolio_has_separate_ds_and_de_resume_tracks(self):
        eval_summary = json.loads(
            (DS_EVIDENCE_DIR / "model_evaluation_summary.json").read_text(encoding="utf-8")
        )
        start_forecast = json.loads(
            (DS_EVIDENCE_DIR / "start_forecast_summary.json").read_text(encoding="utf-8")
        )
        causal = json.loads(
            (DS_EVIDENCE_DIR / "causal_study.json").read_text(encoding="utf-8")
        )

        self.assertIn("Data Science Track", self.portfolio)
        self.assertIn("Data Engineering Track", self.portfolio)
        self.assertIn("資料科學", self.portfolio)
        self.assertIn("資料工程", self.portfolio)
        self.assertIn("[Data Science methodology](DATA_SCIENCE.md)", self.portfolio)
        self.assertIn("../evidence/ds-evaluation/", self.portfolio)
        self.assertIn("1,403,067", self.portfolio)

        whiff_test = eval_summary["whiff"]["metrics"][eval_summary["whiff"]["champion"]]["test"]
        sf_row = next(
            m for m in start_forecast["models"] if m["model"] == start_forecast["champion"]
        )
        rv_did = causal["estimators"]["run_value_per_100"]["did"]["att"]
        for token in (
            f"{whiff_test['roc_auc']:.4f}",
            f"{whiff_test['log_loss']:.5f}",
            f"{sf_row['mae']:.3f}",
            f"{rv_did:.3f}",
        ):
            self.assertIn(token, self.portfolio)

    def test_hitter_process_v2_and_conditional_eb_numeric_parity(self):
        ds_doc = DATA_SCIENCE_GUIDE.read_text(encoding="utf-8")
        hp = json.loads(
            (DS_EVIDENCE_DIR / "hitter_process_summary.json").read_text(encoding="utf-8")
        )
        eb = json.loads(
            (DS_EVIDENCE_DIR / "hitter_eb_validation.json").read_text(encoding="utf-8")
        )
        nb05_path = ROOT / "notebooks" / "05_hitter_process_evaluation.ipynb"
        self.assertTrue(nb05_path.is_file(), "notebooks/05_hitter_process_evaluation.ipynb is missing")
        nb05 = json.loads(nb05_path.read_text(encoding="utf-8"))
        nb05_tldr = "".join(nb05["cells"][0]["source"])

        decision = hp["decision"]
        contact = hp["contact_ablation"]
        power = hp["power_ablation"]
        hr = hp["hr_ablation"]
        weights = hp["process_plus_weights"]
        cross = hp["cross_season_validation"]

        contact_champ = contact["champion_step"]
        contact_test = contact["steps"][contact_champ]["test"]
        contact_boot = contact["test_bootstraps"]["bat_tracking_vs_history_log_loss"]

        power_champ = power["champion_step"]
        power_scoring = power["scoring_step"]
        power_bt_boot = power["test_bootstraps"]["bat_tracking_vs_pitch_and_history_rmse"]
        power_pa_boot = power["test_bootstraps"]["pull_air_vs_bat_tracking_rmse"]

        hr_champ = hr["champion_step"]
        hr_test = hr["steps"][hr_champ]["test"]
        hr_bt_boot = hr["test_bootstraps"]["bat_tracking_vs_pitch_and_history_log_loss"]
        hr_pa_boot = hr["test_bootstraps"]["pull_air_vs_bat_tracking_log_loss"]

        woba_preds = cross["woba_2026_test"]["predictors"]
        woba_boot = cross["woba_2026_test"]["bootstraps_spearman"]["process_plus_vs_observed_woba"]
        hr_preds = cross["hr_per_pa_2026_test"]["predictors"]

        # Exact V2 metrics required in both docs/DATA_SCIENCE.md and notebook 05 TL;DR
        v2_shared_tokens = (
            f"{decision['swing_prob']['test']['log_loss']:.5f}",
            f"{decision['swing_prob']['test']['roc_auc']:.4f}",
            f"{decision['v_swing']['test']['rmse']:.4f}",
            f"{decision['v_take']['test']['rmse']:.4f}",
            contact_champ,
            f"{contact_test['log_loss']:.4f}",
            f"{contact_test['roc_auc']:.4f}",
            f"{contact_boot['diff']:.4f}",
            f"{contact_boot['ci_low']:.4f}",
            f"{contact_boot['ci_high']:.4f}",
            power_champ,
            power_scoring,
            f"{power_bt_boot['diff']:.4f}",
            f"{power_pa_boot['diff']:.5f}",
            hr_champ,
            f"{hr_test['log_loss']:.4f}",
            f"{hr_test['roc_auc']:.4f}",
            f"{hr_bt_boot['diff']:.4f}",
            f"{hr_pa_boot['p_value']:.4f}",
            f"{weights['decision_plus'] * 100:.1f}%",
            f"{weights['contact_plus'] * 100:.1f}%",
            f"{weights['power_plus'] * 100:.1f}%",
            str(cross["n_batters"]),
            f"{woba_preds['process_plus_2025']['spearman_rho']:.4f}",
            f"{woba_preds['observed_2025_woba']['spearman_rho']:.4f}",
            f"{woba_boot['diff']:.4f}",
            f"{hr_preds['power_plus_2025']['spearman_rho']:.4f}",
            f"{hr_preds['observed_2025_hr_per_pa']['spearman_rho']:.4f}",
            f"{hr_preds['avg_bat_speed_2025']['spearman_rho']:.4f}",
            "eb_conditional",
            "naive_season",
        )
        for doc_name, text in (
            ("docs/DATA_SCIENCE.md", ds_doc),
            ("notebooks/05_hitter_process_evaluation.ipynb", nb05_tldr),
        ):
            for token in v2_shared_tokens:
                self.assertIn(token, text, f"{doc_name} missing V2 hitter token {token!r}")

        # Detailed 3-way Conditional EB parity in docs/DATA_SCIENCE.md
        self.assertEqual(eb["method"], "conditional-rate-eb-v3")
        self.assertIn(eb["method"], ds_doc)
        self.assertIn("hitter_process_summary.json", ds_doc)
        self.assertIn("05_hitter_process_evaluation.ipynb", ds_doc)
        self.assertIn(f"{woba_preds['process_plus_2025']['r2']:.4f}", ds_doc)
        for cat in eb["categories"]:
            delta_tok = (
                "0.0000"
                if abs(cat["mae_delta_selected_minus_season"]) < 1e-12
                else f"{cat['mae_delta_selected_minus_season']:+.4f}"
            )
            self.assertIn(
                delta_tok,
                ds_doc,
                f"docs/DATA_SCIENCE.md missing EB delta {delta_tok!r} for {cat['metric']}",
            )
            self.assertIn(
                f"{cat['eb_conditional_mae']:.4f}",
                ds_doc,
                f"docs/DATA_SCIENCE.md missing eb_conditional_mae for {cat['metric']}",
            )
            self.assertIn(
                f"{cat['eb_league_mae']:.4f}",
                ds_doc,
                f"docs/DATA_SCIENCE.md missing eb_league_mae for {cat['metric']}",
            )

        # Cross-links & headline metrics in README.md and docs/PORTFOLIO.md
        for doc_name, text in (("README.md", self.readme), ("docs/PORTFOLIO.md", self.portfolio)):
            self.assertIn(
                "notebooks/05_hitter_process_evaluation.ipynb",
                text,
                f"{doc_name} missing link to notebooks/05_hitter_process_evaluation.ipynb",
            )
            self.assertIn(
                "evidence/ds-evaluation/hitter_process_summary.json",
                text,
                f"{doc_name} missing link to evidence/ds-evaluation/hitter_process_summary.json",
            )
            for token in (
                f"{contact_boot['diff']:.4f}",
                f"{contact_test['roc_auc']:.4f}",
                f"{power_bt_boot['diff']:.4f}",
                f"{hr_pa_boot['p_value']:.4f}",
                f"{woba_preds['process_plus_2025']['spearman_rho']:.4f}",
                f"{hr_preds['power_plus_2025']['spearman_rho']:.4f}",
                eb["method"],
            ):
                self.assertIn(token, text, f"{doc_name} missing V2 headline token {token!r}")


if __name__ == "__main__":
    unittest.main()
