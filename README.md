# SOC Incident Triage on Microsoft GUIDE

Team GradSoccer: Mainul Kabir, Evgenii Volkov.

Security Operations Centers receive far more incidents than analysts can review. The goal of this project is to predict
the triage grade of an incident (TruePositive / BenignPositive / FalsePositive) from its evidence, using Microsoft's
GUIDE dataset, and to evaluate the model the way a SOC would use it: honest train/test splits, calibrated
probabilities, safe auto-closing of false positives, and ranking of analyst queues.
Proposal: `docs/GradSoccer.pdf`.

## Repository layout

```
README.md          this file: setup and exact commands to reproduce the results
requirements.txt   pinned library versions (Python 3.12)
data/raw/          original Kaggle CSVs (not in git, see "Data" below)
data/processed/    DuckDB database and Parquet files built by src/build_data.py (not in git)
notebooks/         EDA notebook (01_eda.ipynb)
src/               data build, verification, cleaning, features, splits, baselines, label delay, memory features,
                   learned models (CV, tuning, final test), temporal and organization protocols, metrics
tests/             checks of the metric and memory-feature code
models/            trained models (large binaries are not committed)
results/           figures, metric tables, logs
docs/              proposal and project documents
```

## Setup

```
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

## Data

Source: [Microsoft Security Incident Prediction (GUIDE)](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction)
on Kaggle, license CDLA-2.0 (as listed on Kaggle), downloaded 2026-10-27.
Download the archive from that page and unzip the three CSVs into `data/raw/`:

| file | size | content |
|---|---|---|
| GUIDE_Train.csv | 2.43 GB | evidence-level training data (70%) |
| GUIDE_Test.csv | 1.09 GB | evidence-level test data (30%), with Kaggle `Usage` = Public / Private |
| GUIDE_Test_Queue_Rankings.csv | 136 KB | expert priority ranks of test incidents inside SOC queues (OrgId, IncidentId, QueueRank) |

## Reproduce

All commands run from the repository root. Paths are relative to the repository, the random seed is fixed in `src/config.py`.

Two exceptions to "one command reproduces everything": the `lr base+memory` row of `results/models_summary.csv`
(logistic regression on every input) is a manual run, `python -m src.models cv lr base+memory`, not a
run_all step, so a fresh run_all leaves that row out; and `python -m src.lifecycle test_run` (the registered test run)
is run once by hand. `auto_close test` and `few_labels test_column` are run_all steps: they recompute the registered
runs deterministically, they are not new looks at the test (every use of test labels: `docs/test_set_use.md`). JSON
outputs are standard JSON: an undefined value (an organization that never switched off, a log loss that does not exist
for hard labels) is written as `null`.

One command runs everything:

```
python -m src.run_all                  # whole pipeline from the raw CSVs
python -m src.run_all --from features  # or start at a later step
```

The steps, in order (each can also be run alone):

| step | command | output | what it does |
|---|---|---|---|
| 1 | `python -m src.build_data` | `data/processed/guide.duckdb`, Parquet | CSV -> DuckDB with an explicit schema; no row is dropped or changed |
| 2 | `python -m src.verify_data` | `results/data_checks.txt` | asserts the data facts below |
| 3 | `python -m src.clean` | tables `train_clean`, `test_clean`; `results/cleaning.json` | drops unlabeled train incidents (remediation slice) and duplicate rows inside incidents; placeholder ids -> NULL; every step counted |
| 4 | `python -m src.features` | `data/processed/features.parquet`; `results/features_schema.json` | label-free incident features; the model inputs are listed in `features_schema.json["model_features"]` |
| 5 | `python -m src.splits` | `data/processed/splits.parquet`; `results/splits.json` | calibration slice, alert-component / incident / organization folds, temporal periods, test slices |
| 6 | `python -m src.facts` | `results/facts.json` | descriptive facts on labeled train and label-free test quantities, with permutation chance levels |
| 7 | `python -m src.baselines` | `results/baselines.json`, `.csv` | lookup baselines with bootstrap CIs: train out-of-fold, calibration and test, by test slice |
| 8 | `python -m src.label_delay` | `results/label_delay.json`, `.csv`, `label_delay_days.csv`, `figures/label_delay_curve.png` | the lookup when labels come only from the past: label delay d = 0, 1, 3, 7 days, rolling and frozen-at-cut memory, per-day curve |
| 9 | `python -m src.memory_sets official` (also `delay <d>`, `org`) | `data/processed/memory_<protocol>.parquet`; `results/memory_sets.json` | memory features per protocol: (org, detector set), detector set, entity memory per family inside the org and across orgs; `nested` = one table per outer CV fold (that fold apply-only) for model CV |
| 10 | `python -m src.check_nested` | `results/check_nested.json` | does out-of-fold memory leak the evaluation fold's labels into CV scores (nested cross-fitting on one fold) |
| 11 | `python -m src.memory_sets nested` | `data/processed/memory_nested<k>.parquet` | memory recomputed for each outer fold k, so fold k's labels never enter training features |
| 12 | `python -m src.models cv <model> <feature set>`; `python -m src.models summary` | `results/models_cv.csv`, `models_summary.csv/.json`, `data/processed/oof/` | 5-fold nested CV of LightGBM / random forest / logistic regression, plus one untuned row each of XGBoost, extra trees, a single decision tree, L1 logistic regression (150,000-row sample per fold) and a semi-supervised Isolation Forest fit on non-TP incidents (`python -m src.models iforest`, TP-vs-rest AUC) on a ladder of feature sets (content only, lookup keys, entity families added and dropped one at a time; without the per-key max / min aggregates; without cross-org memory of the six non-account / IP families; logistic regression on memory with a 150,000-row training sample per fold) and the paired difference from the lookup |
| 13 | `python -m src.check_mismatch` | `results/check_mismatch.json` | scored rows see more memory references than training rows: does that shift help or hurt |
| 14 | `python -m src.tune 25` | `results/tune_lgbm.json` | Optuna search for LightGBM on folds 0-1 only; folds 2-4 measure what tuning buys |
| 15 | `python -m src.final calib`, then `python -m src.final test` | `results/final_<stage>.csv/.json` | models fit on all of train-proper, scored on the calibration slice, then on the official test set, against the lookup; the test comparison was fixed in advance and run once, a rerun only reproduces it |
| 16 | `python -m src.check_memorization` | `results/check_memorization.json` | calibration only: how much of the model's score comes from training on the scored incidents' alert-component neighbours (drop them vs drop as many random incidents), and the spread over three seeds |
| 17 | `python -m src.memory_sets delay 7`, then `python -m src.temporal` | `results/temporal_models.csv/.json`, `temporal_analysis.json`, `temporal_days.csv`, `figures/temporal_days.png` | temporal protocol: a model fit once at the cut, applied June 13-17 with memory of past labels only (label delay 0, 1, 3, 7 days), against the rolling lookup with the same visibility; per-day curve, per-class scores, class-shift prior correction, the same rows under the official protocol |
| 18 | `python -m src.by_slice` | `results/by_slice.csv/.json`, `figures/by_slice_margins.png`, `data/processed/anchors.parquet` | model vs lookup by protocol (CV, calibration, test, temporal d = 0/1/3/7) and by slice: exact duplicate of / shared alert with a training incident, new incident with a known or unseen (org, detector set) key; TP recall at the lookup's TP precision (threshold set on a validation set), concentration over organizations; saved predictions only, no fitting |
| 19 | `python -m src.explain perm`, `python -m src.explain shap` | `results/explain_perm.csv/.json`, `explain_shap.json`, `figures/explain_*.png` | calibration slice: permutation importance by feature block (content, lookup keys, account / IP / other entity memory) and SHAP values of the final model; needs `models/final_*.joblib` (not in git), written by `python -m src.final calib` |
| 20 | `python -m src.entity_lookup` | `results/entity_lookup.csv/.json`, `data/processed/lookups/*.npz` | the lookup extended with an exact-content level and account / IP levels (hard back-off rules and smoothed Dirichlet chains), on the official and temporal protocols; the learned model against every rule by slice, with the same memory visibility (CV, temporal, plain/plain, blind/blind) and the registered pairing; how much of the model's margin a counting rule reproduces |
| 21 | `python -m src.memory_sets org_nested <seed>`, `python -m src.models cv lgbm <feature set> --protocol org[_s<seed>]`, `python -m src.org_protocol <seed>`, then `python -m src.org_protocol summary` | `results/org_protocol[_s<seed>].json/.csv`, `org_protocol_seeds.json`, `models_cv_org*.csv`, `data/processed/oof_org*/` | organization protocol (new organizations): GroupKFold over OrgId with three seeds; each org scored with memory from other organizations only (nested), org-free counting rules (detector set, cross-org entity history) and the likelihood-ratio org-free chain (the headline comparator since `docs/stage4_comparator_design.md` section 8, scored next to the counting chain) vs LightGBM; org-cluster CIs, fold variance, class weights chosen leave-one-fold-out, concentration over organizations, TP-vs-rest AUC; the same incidents under the official protocol |
| 22 | `python -m src.combiner official`, `python -m src.combiner official --drop content`, `python -m src.combiner org`, `python -m src.combiner org --shares`, `python -m src.combiner org_s1 --shares`, `python -m src.combiner org_s2 --shares` (organization fold draws 1 and 2), then `python -m src.comparator` (`results/comparator.json`: a likelihood-ratio organization-free chain against the counting chain, the learned combiner and LightGBM on the 3 organization fold draws, with a pre-registered switching rule; design and result in `docs/stage4_comparator_design.md`; its log shows harmless numerical warnings from calibration / test rows, which have no reference prior on this protocol and are never scored there), then `python -m src.tenant_readouts` (`results/tenant_readouts.json`: per-organization readouts of the organization protocol - organization-averaged macro-F1 and accuracy, within-organization TP-AUC, paired model minus rule per organization with organization bootstrap intervals, splits by purity and size - and the likelihood-ratio chain with keys shared by more than 10 / 100 reference organizations dropped; saved predictions plus recounted levels, no test; design in `docs/stage5_tenant_readouts_design.md`), then (post hoc, design section 5) `python -m src.tenant_readouts cause` (`results/tenant_readouts_cause.json`: absent predicted grades, macro-F1 over true grades only, tie bounds of the within-organization TP-AUC, the >= 1,000-incident band) | `results/combiner_<protocol>[-content / -shares].json`, `data/processed/combiner/` | learned combiner: LightGBM given only the counting rule's per-level grade counts (nested per outer fold), against the rule and against LightGBM on the memory features; is the model's margin over the rule a better weighting of the same counts |
| 23 | `python -m src.temporal calibration`, then `python -m src.stage2_summary` | `results/temporal_calibration.json`, `data/processed/temporal/cal_*`; `results/stage2_table.csv`, `stage2_summary.json` | the temporal calibration slice for stage 3 (the temporal model refit two days before the cut, scored on June 11-12 and, unchanged, on June 13-17); the stage-2 table (lookup, best counting rule and learned model by protocol, validation and test columns, org-cluster CIs) with per-class disagreements, memory ablations, TP recall at equal precision, the combiner next to the chain, content vs all features for TP ranking and a duplicate-disagreement bound; saved predictions only |
| 24 | `python -m src.auto_close prereg`, then `python -m src.auto_close test` (draws the figures; `figures` redraws them), then `python -m src.auto_close posthoc` | `results/auto_close_prereg.json`, `results/auto_close_registered.json` (the frozen thresholds, written once, never overwritten), `data/processed/auto_close/`; `results/auto_close.json/.csv` and `figures/auto_close_{tradeoff,days,stratum}.png` (written by the registered run); `results/auto_close_posthoc.json` (readouts decided after the registered run, labelled post hoc: organizations above / below the per-org size cut, without OrgId 24, the expert queue with an org interval, overdispersion of flagged organizations, closed TPs by organization size and memory depth, calibration vs test composition) | stage 3, auto-closing with a finite-sample guarantee on the TP share among closed incidents (Learn-then-Test, exact binomial p-values, fixed-sequence testing on a grid set from development data): thresholds and validation numbers from calibration and validation data only (design and expectations in `docs/stage3_preregistration.md`, committed before the first test run); then the registered run on the official test and temporal test post (model vs counting rules vs naive threshold vs a hard lookup rule, re-draw validity incident-level and by organization, per day, per organization, the expert queue, the stratum of TPs with benign memory, and the organization-protocol infeasibility check); the test stage recomputes the thresholds and stops unless they match the frozen file (integers exactly, floats to a relative 1e-6), so a rerun only reproduces it. `auto_close_prereg.json` was last regenerated with the single-organization flag rule: a Mondrian group made of one organization is judged on its exact binomial interval alone, because an organization-cluster interval needs more than one organization. This turns one validation flag, OrgId 24 (temporal train post, global threshold, 4.9% TP among closed, exact 95% [3.1, 7.2]%), to significantly over alpha; no result sentence relied on the earlier flag (`docs/stage4_comparator_design.md` section 10) |
| 25 | `python -m src.group_close design`, `redraws`, `certify`; `python -m src.cluster_close redraws`, `certify`; then `python -m src.group_close posthoc` | `results/group_close_design.json` (group sizes, per-group calibration of the score, reliability), `group_close_redraws.json` (the primary evaluation), `group_close_registered.json` (per-group thresholds on the calibration slice, written once, never overwritten), `group_close_posthoc.json` (official test, post hoc) | stage 4, F1: auto-closing with a guarantee per group (memory depth of the (org, detector set) pair: 0 / 1-4 / 5-49 / 50+ references; organization size), Learn-then-Test per group with a union bound over groups and partitions and a start chosen on labeled development data; validity and cost by repeated re-draws of calibration / development / evaluation sets from train-proper OOF, by incident and by organization, against the stage-3 global threshold, "close only where memory is deep" and the hard lookup rule (design and expectations in `docs/stage4_f1_preregistration.md`); F2 (`src/cluster_close.py`, `results/cluster_close_{redraws,registered}.json`): the same certificates with the binomial deflated by a design effect for organization clustering (intra-organization correlation from development data, cluster sizes from the calibration set, per grid point), a heuristic correction checked by organization-level re-draws, with a noise-floor readout; `group_close_posthoc.json` reads both certificate files; then `python -m src.partition_robustness` (`results/partition_robustness.json`, development re-draws only): the same per-group certificates over alternative memory-depth partitions (log-spaced and quantile cut points, fixed in `docs/stage5_partition_robustness_design.md` before the run) and a depth x organization-size cross partition, each also in a pruned variant, with a stability criterion evaluated in code and a reproduction check of the stage-4 re-draws; then `python -m src.tenant_certificate` (`results/tenant_certificate.json`, development re-draws by organization only): auto-closing with a guarantee whose unit is the tenant (with probability 1 - delta, at most epsilon of tenants closing at least 50 incidents see a TP share above alpha among their closed incidents; binomial test over calibration tenants, development start), against the stage-3 threshold and conformal selection (Benjamini-Hochberg on conformal p-values), for seen tenants and new tenants (organization-protocol scores), two calibration sizes, with noise-floor and boundary references; design in `docs/stage5_tenant_certificate_preregistration.md`, checked on simulated tenants in `tests/test_tenant_certificate.py` |
| 26 | `python -m src.few_labels epita`, `org`, `certify_org`, then (registered, run once) `test_column`; post hoc `test_column_lr` (the likelihood-ratio chain + own labels on the same test queries from the registered run's cached predictions, every registered number asserted unchanged; `docs/stage4_comparator_design.md` section 9.2); `python -m src.stage4_figures` | `results/few_labels_{epita,org,org_certify,org_test,org_test_lr}.json`, `data/processed/few_labels/`, `results/figures/stage4_*.png`; external input `data/external/epita_org_groups.csv` | stage 4, F3: how many own labels a new organization needs. EpiTA's locked protocol reproduced on our data (their 313 organizations; support majority and first-half majority match their numbers) and our organization-fold protocol (day granularity, fixed organization set, query after the support day, arm without alert-sharing incidents): support majority, own-label lookup, org-free counting chain + own labels, LightGBM + own labels, LightGBM trained on memory of the deployment depth (episodic), with and without an organization-level memory block; auto-closing for new organizations (frozen stage-3 thresholds, realized; organization-calibrated certificates); the official-test column of the organization protocol (design and expectations in `docs/stage4_f3_preregistration.md`, committed before its run) |
| 27 | `python -m src.lifecycle check`, `synthetic`, `scores`, `scores_pastpool`, `semisynthetic`, `simulate`, `readout`; then (failure analysis after iteration 1) `python -m src.lifecycle posthoc`; iteration 2: `law`, `forecast`, `forecast_split`, `a2`, `b 0.01`, `b 0.05` (one run per alpha: `b_readout` reads every `b_events*` file), `b_readout`, `detector`, `trigger_posthoc`, `c_devcheck`, `c_devcheck_thin`, `c_smoke` (no test label read); sensitivity arm with the likelihood-ratio chain as the score's organization-free part: `lr`, `c_devcheck_lr` (`results/lifecycle_lr.json`, `lifecycle_c_devcheck_lr.json`; `docs/stage4_comparator_design.md` section 9.3); then `python -m src.stage4_figures lifecycle` (all four lifecycle figures; the test panel reads the committed `results/lifecycle_test.json`); the registered test run `test_run` (once, after its pre-registration `docs/stage4_lifecycle_test_preregistration.md`; run without `python -O`) | `results/lifecycle.json`, `results/lifecycle_{synthetic,semisynthetic,posthoc,law,forecast,forecast_split,a2,b,detector,trigger_posthoc,c_devcheck,c_devcheck_thin,c_smoke,test}.json` (+ `_orgs.csv.gz` per-organization tables), `data/processed/lifecycle/`, `results/figures/stage4_lifecycle{,_law,_monitor,_test}.png` (headline; switch-on law with the organizations on it; monitoring frontier and injected-burst detection; test run vs its development basis) | stage 4, LIFECYCLE: when auto-closing can be switched on for a new organization as its grades arrive (anytime-valid betting test per organization, daily past-only memory), random audits with a switch-off test after switch-on, closed-loop memory (closed incidents stop feeding memory); comparators: daily peeking, Bonferroni-daily, fixed-n, a global threshold from day one; design in `docs/stage4_lifecycle_design.md`, committed before the run |
| 28 | `python -m src.attack_coverage` (refuses modified code / design files: src, tests, docs); then (post hoc, after the claim check) `python -m src.attack_coverage posthoc` and `cause` | `results/attack_coverage.json`, `results/attack_coverage_posthoc.json` (organization-reweighted chance ratio, stage-3 closed vs not-closed TPs on the same test set, organization 85's alert chains, missed TPs with a handled TP in their alert component), `results/attack_coverage_cause.json` (closed vs not-closed TPs' cross-alert links: organization-matched, by train TP history, by score decile) | stage 4, (g): attack-level coverage of missed TPs, descriptive oracle readout: is a missed TP (auto-closed, never audited) linked to a TP incident an analyst handled (same organization, shared rare entity value, within 6 / 24 / 72 h, outside its alert component), next to a chance level (the same link for incidents the policy closed correctly); for the stage-3 registered policy on the official test and for the lifecycle iteration-1 closed loop and selected monitor on the development and test streams (the test closes re-derived post hoc from the registered run's code; labels already read by that run); design in `docs/stage4_attack_coverage_design.md`, committed before the run |
| 29 | `python -m src.novelty bar`, `deciles`, `gates`, then `loto_feasibility`, `loto_null`, `loto`, `loto_cause`; `f4b` (after row 27) | `results/novelty_{bar,deciles,gates,loto_feasibility,loto_null,loto,loto_cause,f4b}.json`; caches `data/processed/novelty/loto_<group>.npy` / `.json` and `data/processed/novelty/link_counts.parquet` and `gate_scores.npz` / `.json` (out-of-fold Isolation Forest scores; each cache stores the size and time of its input files and is refused after features or memory are rebuilt: delete it and rerun) | stage 4, F4: a novelty gate next to auto-closing, development data only (train-proper OOF). F4-0 (`bar`): the bar a gate must beat - the stripe (the closed incidents with the highest scores just below the threshold) - against simple label-free flags (unseen (org, detector set) or detector set, also from past-only memory; new entity values per family; within-key novelty) at equal size, with organization-cluster intervals, concentration and tail readouts. F4a (`gates`, run once at the design committed before it): four Isolation Forest gates (fit on non-TP or on all incidents; content, or content + familiarity counts) and a content-only LightGBM reference vs the stripe; no gate beats the stripe at any size, so the pre-registered stop rule fired. LOTO (`loto_feasibility`, `loto_null`, `loto`, descriptive): how many incidents of a technique / category keep a familiar detector set once the group is removed (almost none: technique ~ detector), a check that the refit pipeline reproduces the official OOF, and for three held-out groups how much the auto-closer closes without the group in training and memory, next to the same incidents seen, and what an unseen detector-set / tag routing rule costs on the other incidents; `loto_cause` (post hoc): why the held-out phishing incidents score in the middle band (TreeSHAP by feature block on two fold-0 refits, calibration of the pool the threshold is certified on). F4b (`f4b`, `results/novelty_f4b.json`, `data/processed/novelty/f4b_*.parquet`): in the lifecycle closed loop (development streams), a dynamic closing scope - a detector set that first appears after switch-on becomes closable once analysts have graded it m times - against the frozen scope of the selected monitor and no scope rule, with injected bursts on new detector sets; `f4b` runs the simulations when `data/processed/novelty/f4b_*` is missing and otherwise only re-reads the saved runs - these files carry no input stamp, so delete them by hand after the lifecycle steps are rerun. `deciles`: OOF vs calibration-slice score deciles (descriptive). Design and result in `docs/stage4_f4_design.md` |
| 30 | `python -m src.typology` (after rows 18, 20, 21 and the temporal / final steps) | `results/typology.json` (no figure) | stage 4, TYPOLOGY: where the model's gains and losses over the smoothed content + entity chain concentrate - on shared detector sets or on types of organizations. Detector-set decomposition of the net per protocol (official test with the same memory visibility for model and rule, temporal d = 0 / 7, organization protocol 3 seeds); the reference grade mix behind the organizations that decide the organization-protocol gap; types of organizations by grading habits, by label-free alert mix and both (k-means and a diagonal Gaussian mixture, subsample stability against a Gaussian null, purity and size splits as baselines), tested against the direction of change per organization with a pre-registered rule; a continuous regression; and whether alert-mix types predict how organizations grade shared detectors. Saved predictions only, no fitting, post hoc on test labels already read; seed 0; asserts that it reproduces src.by_slice's organization concentration (4,160; 24, 61, 36, 195, 115); design in `docs/stage4_typology_design.md`, committed before the run |
| 31 | `python -m pytest` | - | `tests/`: attack-coverage link logic on synthetic tables; metric code vs scikit-learn; memory features and the entity-lookup counts vs brute force (fold, component-blind, cross-org and past-only modes); the stage-3 threshold code (closed counts, binomial p-value vs Clopper-Pearson, fixed-sequence stopping, a simulation of the guarantee); the stage-4 per-group threshold code (rejection count, development start, a simulation with confident TPs at the lowest scores, whole-organization draws); the F4 comparison code (stripe, paired comparison, concentration, tails, tag rule) and the dynamic closing scope of the lifecycle simulator; the typology helpers (conformity excludes the organization's own incidents, direction-of-change counts, permutation test) |
| 32 | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb` | `results/figures/eda_*.png`, `results/drift_*.csv` | exploratory data analysis (report sections 3-4) |

Shared modules: `src/metrics.py` (macro-F1, per-class scores, clustered bootstrap CIs, paired bootstrap, slice
decomposition), `src/memory.py` (cross-fitted "memory" features from earlier grades, component-blind for apply-only
rows), `src/drift.py` (PSI / KS).

Evaluation rules used everywhere: each final learned model is scored on the official test once (every use of test
labels, including counting rules built later and post-hoc readouts, is listed in `docs/test_set_use.md`); models are
selected by cross-validation on train-proper (labeled train minus the calibration slice) with folds over alert
components, so incidents that share an alert never sit on both sides of a fold; label-based features use only labels
the incident may see (other folds, or train-proper for calibration and test rows).

## Data facts (verified on the data; size, overlap, label, duplicate, time and queue facts are asserted by `src/verify_data.py`)

- **Incident key = (OrgId, IncidentId)**: IncidentId repeats across organizations.
  Train: 9,516,837 evidence rows, 730,778 incidents. Test: 4,147,992 rows, 303,220 incidents.
- **Train and test incidents are disjoint**, but 4,054 of the 4,400 test organizations appear in train, and 40% of the
  test (OrgId, AlertId) pairs also occur in train (an alert can belong to several incidents: 295,643 such alerts in train).
- IncidentGrade is constant inside an incident. Test is fully labeled; 23,670 train incidents (3.2%, 0.54% of rows) have no label.
- Class balance among labeled train incidents: **BenignPositive 49.0%, FalsePositive 30.4%, TruePositive 20.6%**.
  By evidence rows: BP 43.4%, TP 35.1%, FP 21.5% (TP incidents have more evidence rows).
- Placeholder values stand for "no entity" instead of NULL, e.g. DeviceId 98799 (96.2% of rows), Sha256 138268 (92.3%),
  IpAddress 360606 (77.1%), AccountSid 441377 (76.3%), Url 160396 (92.8%).
- Real NULLs: ActionGrouped/ActionGranular 99.4%, ThreatFamily 99.2%, EmailClusterId 99.0%, AntispamDirection 98.1%,
  Roles 97.7%, SuspicionLevel 84.8%, LastVerdict 76.5%, MitreTechniques 57.5% (1,193 combinations, e.g. `T1078;T1078.004`).
- ActionGrouped/ActionGranular are labels of a different task (remediation) and are never used as features.
- Text fields: Category (20 values), EntityType (33), EvidenceRole (2), MitreTechniques, ThreatFamily, LastVerdict,
  SuspicionLevel. AlertTitle, DetectorId and all entity fields are anonymized integers.
- Time: 2023-11-20 to 2024-06-17, but 91% of train rows fall in June 2024; a time-based split by June days is possible.
- Duplicates (all columns except Id): 22,559 rows in train, 104 in test; inside labeled train incidents 22,541 rows in
  47 incidents, exact whole multiples (x2, x3) of the incident - removed in `src/clean.py`.
- Organizations are very unequal: median 7 incidents, 99th percentile 2,314, maximum 28,522; the top 10 organizations hold 20% of incidents.
- Queue rankings: 499 organizations with exactly 20 incidents each (ranks 1-20), all 9,980 incidents are in test and none
  in train; BP 5,486, FP 2,279, TP 2,215. The mean rank is almost the same for all classes (10.4-10.5).

## Hardware and software

| item | value |
|---|---|
| computer | desktop PC |
| CPU / RAM | Intel Core i7-13700KF (16 cores, 24 threads), 64 GB |
| GPU | NVIDIA T1000 8 GB |
| OS | Windows 11 Pro |
| language and libraries | Python 3.12.10; versions in `requirements.txt` |

## References

- Freitas, S., Kalajdjieski, J., Gharib, A., & McCann, R. (2024). *AI-Driven Guided Response for Security Operation
  Centers with Microsoft Copilot for Security.* arXiv:2407.09017. https://arxiv.org/abs/2407.09017
- Freitas, S., Gharib, A., & Magenheim, M. (2026). *Adaptive Incident Prioritization for Security Operations at Scale.*
  arXiv:2607.16963. https://arxiv.org/abs/2607.16963
- Kaggle dataset: https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction

Note on the first paper: its 0.87 F1 refers to Microsoft's internal model evaluated by region, not to a benchmark on GUIDE.
