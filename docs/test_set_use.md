# Test-set use ledger

Every use of test labels in the project, in time order. Two labeled test sets exist:

- **official test**: the GUIDE test file (303,220 incidents; the lifecycle streams use the 302,701 incidents of
  organizations seen in train);
- **temporal test post**: the official-test incidents that start June 13-17 (68,407 incidents), the test side of
  the temporal protocol.

Kinds of use:

- **registered**: the comparison and its expectations were written down and committed before the run, the run was
  made once, and its result is scored against the expectations;
- **recomputation**: `run_all` reruns a registered run deterministically from the same code and inputs; the step
  asserts or reproduces the committed numbers, so it is not a new look at the test;
- **post hoc**: decided after test labels had already been read; descriptive, never a confirmation of anything;
- **baseline**: label-based lookup rules scored on the test before any learned model was scored there;
- **no labels**: the test incidents' structure is read (rows, days, links, volumes), not their grades.

"Saved predictions" means the readout re-reads predictions written by an earlier run and fits nothing new.

| # | date | stage | kind | what was read | where |
|---|---|---|---|---|---|
| 1 | 2026-11-29 | 1 | baseline | Lookup rules on the official test before any model: global majority, OrgId, detector set, (OrgId, detector set) with back-off (macro-F1 0.927), coverage of a simple "(OrgId, detector set) never TP" closing rule; then the train-proper lookup and its smoothed version on the calibration slice and the official test, by test slice | scratch re-check (research journal); `results/baselines.json` |
| 2 | 2026-11-30 | 2 | baseline | Lookup macro-F1 on temporal test post at label delays 0-7 days (rolling, frozen, window memories) | `results/label_delay.json` |
| 3 | 2026-11-30 | 2 | registered | Learned models (tuned LightGBM primary, LightGBM, random forest; blind and plain memory arms) against the lookup on the official test, scored once. The comparison and expectations were written in the research journal before the run and committed with the run (903bf5c), not separately before it | `results/final_test.json`; README row 15 |
| 4 | 2026-11-30 | 2 | post hoc (repeated) | Temporal protocol: the model fit at the cut and the rolling lookup on temporal test post at delays 0, 1, 3, 7. Test post was computed in three code versions on the same day (past-only training memory; training memory as known at the cut, after the d = 7 collapse; a column-filter fix). Design choices were made on train post, whose numbers agreed (d = 0 +0.0146, d = 7 +0.0076), but the test-post numbers were visible each time, so this column is not a single untouched look | `results/temporal_models.json`, `temporal_analysis.json`, `temporal_days.csv` |
| 5 | 2026-11-30 | 2 | post hoc | Model vs lookup by slice (duplicate / shared alert / new key) on the official test and temporal test post, from saved predictions; TP recall at the lookup's TP precision | `results/by_slice.json` |
| 6 | 2026-11-30 | 2 | post hoc | New counting rules built after row 3 (exact-content and account / IP levels, hard back-off and smoothed chains) scored on the official test (plain and blind memory) and temporal test post; the learned model's saved predictions against each rule. The stage-2 comparator "smoothed content + entity chain" therefore exists only after the test was read | `results/entity_lookup.json` |
| 7 | 2026-11-30 | 2 | post hoc | Model vs smoothed content + entity chain where they disagree, temporal test post, by class (saved predictions) | scratch readout (research journal) |
| 8 | 2026-12-01 | 2 | post hoc | Stage-2 summary table: test columns re-read from rows 3, 4 and 6 (no fitting, no new test look) | `results/stage2_summary.json`, `stage2_table.csv` |
| 9 | 2026-12-01 | 3 | registered | Auto-closing with a Learn-then-Test guarantee on the official test and temporal test post, thresholds frozen from calibration data, run once after the pre-registration push (ef7c21e) | `results/auto_close.json`; `docs/stage3_preregistration.md` |
| 10 | 2026-12-02 | 3 | recomputation + post hoc | Rerun of row 9 after fixes: registered readouts identical except per-day labels and Mondrian fields; added model-vs-rule pairs (post hoc); readouts decided after row 9 (organization size split, without OrgId 24, expert queue, overdispersion, memory depth, composition) | `results/auto_close.json`, `results/auto_close_posthoc.json` |
| 11 | 2026-12-02 | 4 (F1 / F2) | post hoc | Per-memory-depth-group thresholds (certified on the calibration slice) and the design-effect-corrected global threshold applied to the official test | `results/group_close_posthoc.json`; `docs/stage4_f1_preregistration.md` |
| 12 | 2026-12-03 | 4 (F3) | registered | Organization-protocol test column: own-label methods on 257,570 official-test query incidents of 1,337 organizations, run once after the pre-registration push | `results/few_labels_org_test.json`; `docs/stage4_f3_preregistration.md` |
| 13 | 2026-12-03 | 4 (LIFECYCLE) | no labels | Two smoke tests of the lifecycle test path with every test label replaced by a synthetic draw | `results/lifecycle_c_smoke.json` |
| 14 | 2026-12-03 | 4 (LIFECYCLE) | post hoc | During a plan review, an independent reviewer read test-split daily TP counts of organizations 85 and 174 and test TP shares of organizations 85, 174, 43, 11, 18, 92 and 220 (disclosed in the pre-registration, section 2) | research journal |
| 15 | 2026-12-03 | 4 (LIFECYCLE) | registered | Lifecycle test run on the official test streams, run once by hand at the pushed pre-registration commit (0bbd1f9); not a run_all step | `results/lifecycle_test.json`, `lifecycle_test_orgs.csv.gz`; `docs/stage4_lifecycle_test_preregistration.md`, `docs/stage4_lifecycle_test_results.md` |
| 16 | 2026-12-03 | 4 (attack coverage) | post hoc | Whether the TPs the stage-3 policy closed on the official test, and the lifecycle test run's closes (re-derived from its code, guarded against its per-organization table), share a rare entity value with a handled TP. Design written before the run, but the test labels had been read by rows 9 and 15 | `results/attack_coverage.json`; `docs/stage4_attack_coverage_design.md` |
| 17 | 2026-12-03 | 4 (attack coverage) | post hoc | Organization-reweighted and same-policy readouts; cause of the closed / not-closed gap on all 62,540 official-test TPs | `results/attack_coverage_posthoc.json`, `attack_coverage_cause.json` |
| 18 | 2026-12-04 | 4 (TYPOLOGY) | post hoc | Detector-set decomposition of the model's net gain over the smoothed content + entity chain on the official test (same memory visibility) and temporal test post (d = 0, 7), from saved predictions; design committed before the run (c598b05) | `results/typology.json`; `docs/stage4_typology_design.md` |
| 19 | 2026-12-04 | 4 (comparator) | post hoc | Likelihood-ratio chain + own labels on the same official-test queries as row 12, from that run's cached predictions; a declared secondary row, with every registered number of row 12 asserted unchanged and the registered file not rewritten | `results/few_labels_org_test_lr.json`; `docs/stage4_comparator_design.md` section 9 |

Not test uses: the organization protocol, the comparator, F4 (novelty gates, LOTO, F4b), the lifecycle development
runs, the calibration-slice checks (`src.final calib`, `src.check_memorization`) and the explanation step use train or
calibration data only.

Recomputations inside `run_all` are not new looks: rows 3, 9, 12 and 19 are rerun from the same code and inputs; the
stage-3 test step stops unless it recomputes the frozen thresholds, the F3 test steps assert the committed numbers, and
the stage-2 test step is deterministic (the clean-clone reruns reproduced `results/final_test.json`). Row 15 is not
rerun by `run_all`.
