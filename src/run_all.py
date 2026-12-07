"""Run the whole pipeline from the raw CSVs and log the time of every step.

Usage (from the repository root):
    python -m src.run_all            # everything, including the data build
    python -m src.run_all --from clean

Output: the step log data/processed/pipeline_times.json (not tracked). Each step is the module's own command, so a step can
also be run alone (see README).
"""
import json
import os
import platform
import subprocess
import sys
import time

from src.config import PROCESSED_DIR, ROOT

STEPS = [
    ("build_data", [sys.executable, "-m", "src.build_data"]),
    ("verify_data", [sys.executable, "-m", "src.verify_data"]),
    ("clean", [sys.executable, "-m", "src.clean"]),
    ("features", [sys.executable, "-m", "src.features"]),
    ("splits", [sys.executable, "-m", "src.splits"]),
    ("facts", [sys.executable, "-m", "src.facts"]),
    ("baselines", [sys.executable, "-m", "src.baselines"]),
    ("label_delay", [sys.executable, "-m", "src.label_delay"]),
    ("memory_official", [sys.executable, "-m", "src.memory_sets", "official"]),
    ("memory_delay0", [sys.executable, "-m", "src.memory_sets", "delay", "0"]),
    ("check_nested", [sys.executable, "-m", "src.check_nested"]),
    ("memory_nested", [sys.executable, "-m", "src.memory_sets", "nested"]),
    *[(f"cv_lgbm_{f}", [sys.executable, "-m", "src.models", "cv", "lgbm", f]) for f in
      ["base", "keys", "base+keys", "memory", "base+memory",
       *[f"keys+fam:{fam}" for fam in ["account", "ip", "cloud_app", "device", "file", "url", "mail", "registry",
                                       "account,ip"]],
       "memory-fam:account", "memory-fam:ip", "memory-fam:account,ip",
       "memory-agg:max,min", "memory-xorg:device,file,url,mail,cloud_app,registry"]],
    ("cv_rf", [sys.executable, "-m", "src.models", "cv", "rf", "base+memory"]),
    # logistic regression on every input (lbfgs, ~800 inputs) is not a step; run alone:
    #   python -m src.models cv lr base+memory
    ("cv_lr_memory_sample", [sys.executable, "-m", "src.models", "cv", "lr", "memory", "--sample", "150000"]),
    ("check_mismatch", [sys.executable, "-m", "src.check_mismatch"]),
    ("tune", [sys.executable, "-m", "src.tune", "25"]),
    ("cv_lgbm_tuned", [sys.executable, "-m", "src.models", "cv", "lgbm_tuned", "base+memory"]),
    ("cv_xgb", [sys.executable, "-m", "src.models", "cv", "xgb", "base+memory"]),
    ("cv_et", [sys.executable, "-m", "src.models", "cv", "et", "base+memory"]),
    ("cv_dt", [sys.executable, "-m", "src.models", "cv", "dt", "base+memory"]),
    ("cv_lr_l1_sample", [sys.executable, "-m", "src.models", "cv", "lr_l1", "base+memory", "--sample", "150000"]),
    ("iforest", [sys.executable, "-m", "src.models", "iforest", "base+memory"]),
    # post hoc arms of docs/stage5_public_pipelines_design.md section 18 (content-only features, other settings)
    ("cv_lgbm_tuned_base", [sys.executable, "-m", "src.models", "cv", "lgbm_tuned", "base"]),
    ("cv_lgbm_bparams_base", [sys.executable, "-m", "src.models", "cv", "lgbm_bparams", "base"]),
    ("models_summary", [sys.executable, "-m", "src.models", "summary"]),
    ("final_calib", [sys.executable, "-m", "src.final", "calib"]),
    ("final_test", [sys.executable, "-m", "src.final", "test"]),
    ("final_extra", [sys.executable, "-m", "src.final", "extra"]),   # post hoc test column (docs/test_set_use.md row 23)
    ("check_memorization", [sys.executable, "-m", "src.check_memorization"]),
    ("memory_delay7", [sys.executable, "-m", "src.memory_sets", "delay", "7"]),
    ("temporal_models", [sys.executable, "-m", "src.temporal"]),
    ("by_slice", [sys.executable, "-m", "src.by_slice"]),
    ("explain_perm", [sys.executable, "-m", "src.explain", "perm"]),
    ("explain_shap", [sys.executable, "-m", "src.explain", "shap"]),
    ("entity_lookup", [sys.executable, "-m", "src.entity_lookup"]),
    # organization protocol: three draws of the org folds (seed 0 = fold_org, 1 / 2 = fold_org_s1 / _s2)
    *[step for seed in [0, 1, 2] for step in [
        (f"memory_org_nested_s{seed}", [sys.executable, "-m", "src.memory_sets", "org_nested", str(seed)]),
        *[(f"cv_org_s{seed}_lgbm_{f}", [sys.executable, "-m", "src.models", "cv", "lgbm", f, "--protocol",
                                        "org" if seed == 0 else f"org_s{seed}"])
          for f in ["base", "keys", "memory", "base+memory"]],
        (f"org_protocol_s{seed}", [sys.executable, "-m", "src.org_protocol", str(seed)])]],
    ("org_protocol_summary", [sys.executable, "-m", "src.org_protocol", "summary"]),
    ("combiner_official", [sys.executable, "-m", "src.combiner", "official"]),
    ("combiner_official_nocontent", [sys.executable, "-m", "src.combiner", "official", "--drop", "content"]),
    ("combiner_org", [sys.executable, "-m", "src.combiner", "org"]),
    ("combiner_org_shares", [sys.executable, "-m", "src.combiner", "org", "--shares"]),
    ("combiner_org_s1_shares", [sys.executable, "-m", "src.combiner", "org_s1", "--shares"]),
    ("combiner_org_s2_shares", [sys.executable, "-m", "src.combiner", "org_s2", "--shares"]),
    ("comparator", [sys.executable, "-m", "src.comparator"]),   # docs/stage4_comparator_design.md
    # per-organization readouts of the organization protocol (docs/stage5_tenant_readouts_design.md)
    ("tenant_readouts", [sys.executable, "-m", "src.tenant_readouts"]),
    ("tenant_readouts_cause", [sys.executable, "-m", "src.tenant_readouts", "cause"]),   # post hoc, design section 5
    ("tenant_attribution", [sys.executable, "-m", "src.tenant_readouts", "attribution"]),   # docs/stage5_attribution_design.md
    ("temporal_calibration", [sys.executable, "-m", "src.temporal", "calibration"]),
    ("stage2_summary", [sys.executable, "-m", "src.stage2_summary"]),
    ("auto_close_prereg", [sys.executable, "-m", "src.auto_close", "prereg"]),
    ("auto_close_test", [sys.executable, "-m", "src.auto_close", "test"]),
    ("auto_close_posthoc", [sys.executable, "-m", "src.auto_close", "posthoc"]),
    # stage 4, F1: auto-closing with a guarantee per memory-depth / organization-size group
    ("group_close_design", [sys.executable, "-m", "src.group_close", "design"]),
    ("group_close_redraws", [sys.executable, "-m", "src.group_close", "redraws"]),
    ("group_close_certify", [sys.executable, "-m", "src.group_close", "certify"]),
    # stage 4, F2: the same with a design-effect binomial for organization clustering (before the post hoc readout,
    # which reads both certificate files)
    ("cluster_close_redraws", [sys.executable, "-m", "src.cluster_close", "redraws"]),
    ("cluster_close_certify", [sys.executable, "-m", "src.cluster_close", "certify"]),
    ("group_close_posthoc", [sys.executable, "-m", "src.group_close", "posthoc"]),
    # memory-depth partition robustness, development re-draws (docs/stage5_partition_robustness_design.md)
    ("partition_robustness", [sys.executable, "-m", "src.partition_robustness"]),
    ("partition_robustness_cause", [sys.executable, "-m", "src.partition_robustness", "cause"]),   # post hoc, section 7
    ("partition_robustness_cause2", [sys.executable, "-m", "src.partition_robustness", "cause2"]),   # post hoc, section 8
    ("partition_robustness_cause3", [sys.executable, "-m", "src.partition_robustness", "cause3"]),   # post hoc, section 9
    ("partition_robustness_cause4", [sys.executable, "-m", "src.partition_robustness", "cause4"]),   # post hoc, section 10
    ("partition_robustness_cause5", [sys.executable, "-m", "src.partition_robustness", "cause5"]),   # post hoc, section 11
    ("partition_robustness_cause6", [sys.executable, "-m", "src.partition_robustness", "cause6"]),   # post hoc, section 12
    # start rule of the per-group certificates (docs/stage5_start_rule_preregistration.md)
    ("start_rule", [sys.executable, "-m", "src.start_rule"]),
    # tenant-level tolerance certificate, organization re-draws (docs/stage5_tenant_certificate_preregistration.md)
    ("tenant_certificate", [sys.executable, "-m", "src.tenant_certificate"]),
    ("tenant_certificate_conformal_check", [sys.executable, "-m", "src.tenant_certificate", "conformal_check"]),   # post hoc, section 9
    # TP-loss frontier of the auto-closing policies, FNR baseline, cost model (docs/stage5_tp_loss_frontier_design.md)
    ("frontier", [sys.executable, "-m", "src.frontier"]),
    ("frontier_figure", [sys.executable, "-m", "src.frontier", "figure"]),
    ("frontier_cause", [sys.executable, "-m", "src.frontier", "cause"]),   # post hoc, design section 8
    ("frontier_cause_fnr_exact", [sys.executable, "-m", "src.frontier", "cause_fnr_exact"]),   # added after rule 3
    # stage 4, F3: own labels for new organizations (EpiTA's locked protocol; our organization folds; the
    # organization-protocol test column, registered in docs/stage4_f3_preregistration.md)
    ("few_labels_epita", [sys.executable, "-m", "src.few_labels", "epita"]),
    ("few_labels_org", [sys.executable, "-m", "src.few_labels", "org"]),
    ("few_labels_certify_org", [sys.executable, "-m", "src.few_labels", "certify_org"]),
    ("few_labels_test_column", [sys.executable, "-m", "src.few_labels", "test_column"]),
    # post hoc (docs/stage4_comparator_design.md section 9.2): + LR chain + k on the same test queries
    ("few_labels_test_column_lr", [sys.executable, "-m", "src.few_labels", "test_column_lr"]),
    ("stage4_figures", [sys.executable, "-m", "src.stage4_figures"]),
    # stage 4, LIFECYCLE: switching auto-closing on per organization (design in docs/stage4_lifecycle_design.md)
    ("lifecycle_check", [sys.executable, "-m", "src.lifecycle", "check"]),
    ("lifecycle_synthetic", [sys.executable, "-m", "src.lifecycle", "synthetic"]),
    ("lifecycle_scores", [sys.executable, "-m", "src.lifecycle", "scores"]),
    ("lifecycle_scores_pastpool", [sys.executable, "-m", "src.lifecycle", "scores_pastpool"]),
    ("lifecycle_semisynthetic", [sys.executable, "-m", "src.lifecycle", "semisynthetic"]),
    ("lifecycle_simulate", [sys.executable, "-m", "src.lifecycle", "simulate"]),
    ("lifecycle_readout", [sys.executable, "-m", "src.lifecycle", "readout"]),
    ("lifecycle_posthoc", [sys.executable, "-m", "src.lifecycle", "posthoc"]),   # failure analysis after iteration 1
    ("lifecycle_law", [sys.executable, "-m", "src.lifecycle", "law"]),
    ("lifecycle_forecast", [sys.executable, "-m", "src.lifecycle", "forecast"]),
    ("lifecycle_forecast_split", [sys.executable, "-m", "src.lifecycle", "forecast_split"]),
    ("lifecycle_a2", [sys.executable, "-m", "src.lifecycle", "a2"]),
    ("lifecycle_b_001", [sys.executable, "-m", "src.lifecycle", "b", "0.01"]),
    ("lifecycle_b_005", [sys.executable, "-m", "src.lifecycle", "b", "0.05"]),
    ("lifecycle_b_readout", [sys.executable, "-m", "src.lifecycle", "b_readout"]),
    ("lifecycle_detector", [sys.executable, "-m", "src.lifecycle", "detector"]),
    ("lifecycle_trigger_posthoc", [sys.executable, "-m", "src.lifecycle", "trigger_posthoc"]),
    ("lifecycle_c_devcheck", [sys.executable, "-m", "src.lifecycle", "c_devcheck"]),
    ("lifecycle_c_devcheck_thin", [sys.executable, "-m", "src.lifecycle", "c_devcheck_thin"]),
    ("lifecycle_c_smoke", [sys.executable, "-m", "src.lifecycle", "c_smoke"]),   # synthetic test labels
    # sensitivity arm (docs/stage4_comparator_design.md section 9.3): LR chain + k as the score
    ("lifecycle_lr", [sys.executable, "-m", "src.lifecycle", "lr"]),
    ("lifecycle_c_devcheck_lr", [sys.executable, "-m", "src.lifecycle", "c_devcheck_lr"]),
    ("lifecycle_figures", [sys.executable, "-m", "src.stage4_figures", "lifecycle"]),   # test panel reads the committed lifecycle_test.json
    # the registered test run (once): python -m src.lifecycle test_run
    # stage 4, (g): attack-level coverage of missed TPs (design in docs/stage4_attack_coverage_design.md)
    ("attack_coverage", [sys.executable, "-m", "src.attack_coverage"]),
    ("attack_coverage_posthoc", [sys.executable, "-m", "src.attack_coverage", "posthoc"]),   # after the claim check
    ("attack_coverage_cause", [sys.executable, "-m", "src.attack_coverage", "cause"]),   # post hoc, user request
    # stage 4, F4: novelty gate (design in docs/stage4_f4_design.md); development data only
    ("novelty_bar", [sys.executable, "-m", "src.novelty", "bar"]),
    ("novelty_deciles", [sys.executable, "-m", "src.novelty", "deciles"]),
    ("novelty_gates", [sys.executable, "-m", "src.novelty", "gates"]),   # F4a, run once at the committed design
    ("novelty_loto_feasibility", [sys.executable, "-m", "src.novelty", "loto_feasibility"]),
    ("novelty_loto_null", [sys.executable, "-m", "src.novelty", "loto_null"]),   # refit pipeline check
    ("novelty_loto", [sys.executable, "-m", "src.novelty", "loto"]),   # 3 groups x 5 refits
    ("novelty_loto_cause", [sys.executable, "-m", "src.novelty", "loto_cause"]),   # post hoc, two fold-0 refits
    ("novelty_f4b", [sys.executable, "-m", "src.novelty", "f4b"]),   # needs the lifecycle steps (open-loop runs, b)
    # stage 4, TYPOLOGY (design in docs/stage4_typology_design.md); saved predictions only
    ("typology", [sys.executable, "-m", "src.typology"]),
    # two public pipelines re-implemented on our folds (docs/stage5_public_pipelines_design.md); train-file labels only
    ("public_features", [sys.executable, "-m", "src.public_pipelines", "features"]),
    ("public_fidelity", [sys.executable, "-m", "src.public_pipelines", "fidelity"]),
    ("public_official", [sys.executable, "-m", "src.public_pipelines", "official"]),
    ("public_calib", [sys.executable, "-m", "src.public_pipelines", "calib"]),
    ("public_org", [sys.executable, "-m", "src.public_pipelines", "org"]),
    ("public_cause", [sys.executable, "-m", "src.public_pipelines", "cause"]),
    ("public_cause2", [sys.executable, "-m", "src.public_pipelines", "cause2"]),   # post hoc, design section 9
    # follow-ups, design sections 11-18 (post hoc rules written before each run); summary last
    ("public_followup_official", [sys.executable, "-m", "src.public_pipelines", "followup", "official"]),
    ("public_followup_draw0", [sys.executable, "-m", "src.public_pipelines", "followup", "draw0"]),
    ("public_followup_draw1", [sys.executable, "-m", "src.public_pipelines", "followup", "draw1"]),
    ("public_followup_draw2", [sys.executable, "-m", "src.public_pipelines", "followup", "draw2"]),
    ("public_followup_b4", [sys.executable, "-m", "src.public_pipelines", "followup", "b4"]),
    ("public_followup_b4why", [sys.executable, "-m", "src.public_pipelines", "followup", "b4why"]),
    ("public_followup_b4path", [sys.executable, "-m", "src.public_pipelines", "followup", "b4path"]),
    ("public_followup_b4extra", [sys.executable, "-m", "src.public_pipelines", "followup", "b4extra"]),
    ("public_followup_baseparams", [sys.executable, "-m", "src.public_pipelines", "followup", "baseparams"]),
    ("public_followup_alertcount", [sys.executable, "-m", "src.public_pipelines", "followup", "alertcount"]),
    ("public_followup_rareorg", [sys.executable, "-m", "src.public_pipelines", "followup", "rareorg"]),
    ("public_followup_summary", [sys.executable, "-m", "src.public_pipelines", "followup", "summary"]),
    # partial pooling of organization / detector-set conventions (docs/stage5_partial_pooling_design.md)
    ("partial_pooling_official", [sys.executable, "-m", "src.partial_pooling", "official"]),
    ("partial_pooling_org", [sys.executable, "-m", "src.partial_pooling", "org"]),
    ("partial_pooling_cause", [sys.executable, "-m", "src.partial_pooling", "cause"]),   # post hoc, section 9
    # follow-ups, design sections 11-16
    ("partial_pooling_cause2_unseen", [sys.executable, "-m", "src.partial_pooling", "cause2", "unseen"]),
    ("partial_pooling_cause2_org0", [sys.executable, "-m", "src.partial_pooling", "cause2", "org0"]),
    ("partial_pooling_cause2_org1", [sys.executable, "-m", "src.partial_pooling", "cause2", "org1"]),
    ("partial_pooling_cause2_org2", [sys.executable, "-m", "src.partial_pooling", "cause2", "org2"]),
    ("partial_pooling_cause2_summary", [sys.executable, "-m", "src.partial_pooling", "cause2", "summary"]),
    ("partial_pooling_cause3", [sys.executable, "-m", "src.partial_pooling", "cause3"]),
    ("partial_pooling_cause4", [sys.executable, "-m", "src.partial_pooling", "cause4"]),
    ("partial_pooling_cause5", [sys.executable, "-m", "src.partial_pooling", "cause5"]),
    ("partial_pooling_cause6", [sys.executable, "-m", "src.partial_pooling", "cause6"]),
    # leave-organizations-out robustness of the headlines (docs/stage5_influence_design.md); development first,
    # then the post hoc test recomputations (docs/test_set_use.md rows 20-22)
    ("influence_dev", [sys.executable, "-m", "src.influence", "dev"]),
    ("influence_test", [sys.executable, "-m", "src.influence", "test"]),
    ("influence_cause", [sys.executable, "-m", "src.influence", "cause"]),   # post hoc, design section 9
    ("course_figures", [sys.executable, "-m", "src.course_figures"]),   # descriptive; test panels = ledger row 24
    ("tests", [sys.executable, "-m", "pytest", "-q"]),
    ("eda_notebook", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                      "--ExecutePreprocessor.timeout=3600", "notebooks/01_eda.ipynb"]),
]


def main():
    names = [s[0] for s in STEPS]
    first = names.index(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    import psutil
    log = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(),
                       "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1), "python": platform.python_version(),
                       "note": "the machine is shared with other long jobs; times are wall-clock under that load"},
           "first_step": STEPS[first][0], "steps": []}
    total = time.time()
    for name, cmd in STEPS[first:]:
        start = time.time()
        print(f"=== {name}", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True,
                       stdout=subprocess.DEVNULL if name == "eda_notebook" else None)
        log["steps"].append({"step": name, "seconds": round(time.time() - start, 1)})
        print(f"=== {name} done in {time.time() - start:.0f} s", flush=True)
    log["total_seconds"] = round(time.time() - total, 1)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # local step log (not tracked); plain json.dumps, because to_json leaves run times out
    (PROCESSED_DIR / "pipeline_times.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
