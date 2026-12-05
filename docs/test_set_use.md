# Test-set use ledger

Every use of test labels in the project, in time order. Two labeled test sets exist:

- **official test**: the GUIDE test file (303,220 incidents; the lifecycle streams use the 302,701 incidents of
  organizations with at least one train-proper incident);
- **temporal test post**: the official-test incidents that start June 13-17 (68,407 incidents), the test side of
  the temporal protocol.

Kinds of use:

- **exploratory**: test labels read before any model or fixed comparison existed; some informed design choices (named
  in the row);
- **baseline**: label-based lookup rules scored on the test before any learned model was scored there;
- **pre-specified, not committed**: as registered, except that the comparison and expectations were written only in
  the research journal (outside the repository) and never committed;
- **registered**: the comparison and its expectations were written down and committed before the run, the run was
  made once, and its result is scored against the expectations;
- **recomputation**: a rerun of an earlier run from the same code and inputs that reproduces its numbers; not a new
  look at the test;
- **post hoc**: decided after test labels had already been read; descriptive, never a confirmation of anything;
- **no labels**: the test incidents' structure is read (rows, days, links, volumes), not their grades.

"Saved predictions" means the readout re-reads predictions written by an earlier run and fits nothing new. Rows with
a letter (0a, 0b, 5b, 8b, 14b) were added after the first version of this list.

| # | date | stage | kind | what was read | where |
|---|---|---|---|---|---|
| 0a | 2026-11-29 | 1 | exploratory | First version of the dataset-facts script, committed with its output: official-test class shares; lookup ladder (global, OrgId, detector set, (OrgId, detector set) with back-off, macro-F1 0.927); a "(OrgId, detector set) never TP" closing rule whose size threshold k = 10 was chosen on the test (noted in the file); test cross-entropy of the lookups; alert-vote and exact-duplicate-vote accuracy; lookup on alert-disjoint test incidents; detector majority flips on train + test labels; expert-queue rank vs test TP; a June-13 cut on pooled train + test incidents (includes the labels of the 68,407 temporal-test-post incidents; lookup and closing rule) and OrgId-mod-5 holdouts on pooled train + test. Removed from the script the same day (89ad1af) | `src/facts.py`, `results/facts.json` at c9609a7 (git history) |
| 0b | 2026-11-29 | 1 | exploratory | Scratch reads: re-check of the lookup ladder and closing rule; test TP share by the cross-organization grade history of shared entities; alert re-use vote accuracy and alert-vote-then-lookup macro-F1; macro-F1 of memory-rate argmax on the official test with plain, alert-blind and component-blind reference sets (two rounds, next to train OOF and calibration). The component-blind reference rule for apply rows was adopted with these test numbers visible (stated reason: test memory features should match the train-OOF distribution, which calibration also showed) | research journal (not in the repository) |
| 1 | 2026-11-29 | 1 | baseline | Train-proper lookup and its smoothed version on the calibration slice and the official test, plain and component-blind, by test slice (the first version also scored an alert-vote hybrid, dropped); rerun on 2026-11-30 after the fold fix | `results/baselines.json` |
| 2 | 2026-11-30 | 2 | baseline | Lookup macro-F1 on temporal test post at label delays 0-7 days (rolling, frozen, window memories); two versions the same day, the second adding official plain memory, component-blind rolling and window memories | `results/label_delay.json` |
| 3 | 2026-11-30 | 2 | pre-specified, not committed | Learned models (tuned LightGBM primary, LightGBM, random forest; blind and plain memory arms) against the lookup on the official test, scored once after the calibration-slice check. The comparison, the model-selection rule and the expectations were written in the research journal before the run and never committed; the code that ran the test and its results were committed after the run (903bf5c; one docstring edited after the run). The all-rows expectation was wrong | `results/final_test.json`; README row 15 |
| 4 | 2026-11-30 | 2 | post hoc (repeated) | Temporal protocol: the model fit at the cut and the rolling lookup on temporal test post. d = 0 and 7 were computed in three code versions the same day: (1) past-only training memory; (2) training memory as known at the cut, adopted after the d = 7 collapse had been seen on test post and train post alike; (3) a column-filter fix, adding d = 1 and 3, the per-day curve, a prior correction, the without-June-13 and minus-account/IP arms. Train post was declared the temporal validation set only after (2); its numbers agree (d = 0 +0.0146, d = 7 +0.0076). Not a single untouched look | `results/temporal_models.json`, `temporal_analysis.json`, `temporal_days.csv` |
| 5 | 2026-11-30 | 2 | post hoc | Model vs lookup by slice on the official test and temporal test post, from saved predictions; TP recall at the lookup's TP precision, first with a threshold read off the scored test labels (still saved as `model_tp_recall_oracle`, reference only), then with a threshold set on validation data; concentration over organizations (top organizations chosen by outcome) | `results/by_slice.json` |
| 5b | 2026-11-30 | 2 | post hoc | Reviewer scratch readouts on saved official-test and test-post predictions: tuned vs untuned by slice, TP recall at equal precision, model vs lookup on identical test-post rows, duplicate rows without a training twin, net counts of organizations 24 and 61 against plain rules, symmetric TP-recall pairs | research journal |
| 6 | 2026-11-30 | 2 | post hoc | New counting rules built after row 3 (exact-content and account / IP levels, hard back-off and smoothed chains) scored on the official test (plain and blind memory) and temporal test post; the learned model's saved predictions against each rule. The stage-2 comparator "smoothed content + entity chain" therefore exists only after the test was read. Computed in four runs on 2026-11-30; between them the "smoothed all" chain was added and the chains' smoothing alpha rule changed from out-of-fold log-loss to out-of-fold macro-F1 (chosen on train OOF), with earlier test-side numbers visible | `results/entity_lookup.json` |
| 7 | 2026-11-30 | 2 | post hoc | Model vs smoothed content + entity chain where they disagree, temporal test post, by class (saved predictions) | scratch readout (research journal); ported to `results/stage2_summary.json` on 2026-12-01 (d = 0, 1, 3, 7) |
| 8 | 2026-12-01 | 2 | post hoc | Stage-2 summary from saved predictions (no fitting): test columns re-read from rows 3, 4 and 6, plus new readouts on test labels: per-class disagreements at d = 1 and 3, symmetric TP recall at the rule's precision (thresholds from validation data), the operating-point check and average precision on the official test and test post, TP-AUC of content vs all features on test post | `results/stage2_summary.json`, `stage2_table.csv` |
| 8b | 2026-12-01 | 2 | post hoc | Temporal calibration models (the temporal recipe refit at June 10, d = 0 and 7) scored on temporal test post (macro-F1 0.934 / 0.886, class shares), in two code versions (2a01f86, 151e4b2). The d = 0 model is the stage-3 temporal score, so its test-post macro-F1 was known before the stage-3 pre-registration | `results/temporal_calibration.json` |
| 9 | 2026-12-01 | 3 | registered | Auto-closing with a Learn-then-Test guarantee on the official test and temporal test post, thresholds frozen from calibration data, run once after the pre-registration push (ef7c21e) | `results/auto_close.json`; `docs/stage3_preregistration.md` |
| 10 | 2026-12-01 / 02 | 3 | recomputation + post hoc | Reruns of row 9 (2026-12-01 after a day-label fix: identical except day keys; 2026-12-02 after fixes: registered readouts identical except per-day labels and Mondrian fields); added model-vs-rule pairs (post hoc); readouts decided after row 9 (organization size split, without OrgId 24, expert queue, overdispersion, memory depth, composition) | `results/auto_close.json`, `results/auto_close_posthoc.json` |
| 11 | 2026-12-02 | 4 (F1 / F2) | post hoc | Per-memory-depth-group thresholds (certified on the calibration slice) and the design-effect-corrected global threshold applied to the official test. The memory-depth partition was chosen after the row-10 readout by memory depth on both test sets; the design-effect readout exists in two method versions (v2, then v3 after a synthetic check showed the v2 correction inflating on independent data) | `results/group_close_posthoc.json`; `docs/stage4_f1_preregistration.md` |
| 12 | 2026-12-03 | 4 (F3) | registered | Organization-protocol test column: own-label methods on 257,570 official-test query incidents of 1,337 organizations, run once after the pre-registration push | `results/few_labels_org_test.json`; `docs/stage4_f3_preregistration.md` |
| 13 | 2026-12-03 | 4 (LIFECYCLE) | no labels | Two smoke tests of the lifecycle test path with every test label replaced by a synthetic draw | `results/lifecycle_c_smoke.json` |
| 14 | 2026-12-03 | 4 (LIFECYCLE) | post hoc | During a plan review, an independent reviewer read test-split daily TP counts of organizations 85 and 174 and test TP shares of organizations 85, 174, 43, 11, 18, 92 and 220 (disclosed in the pre-registration, section 2) | research journal |
| 14b | 2026-12-03 | 4 (F4 plan) | post hoc | During the F4 plan review the reviewer read official-test numbers: the TPs just below the stage-3 threshold (from row 11), a familiarity gate's closed TPs at equal closed share, closed TPs by memory depth, the TP share (26%) of test incidents with an unseen (org, detector set). The F4 runs use development data only | research journal |
| 15 | 2026-12-03 | 4 (LIFECYCLE) | registered | Lifecycle test run on the official test streams, run once by hand at the pushed pre-registration commit (0bbd1f9); not a run_all step | `results/lifecycle_test.json`, `lifecycle_test_orgs.csv.gz`; `docs/stage4_lifecycle_test_preregistration.md`, `docs/stage4_lifecycle_test_results.md` |
| 16 | 2026-12-03 | 4 (attack coverage) | post hoc | Whether the TPs the stage-3 policy closed on the official test, and the lifecycle test run's closes (re-derived from its code, guarded against its per-organization table), share a rare entity value with a handled TP. Design written before the run, but the test labels had been read by rows 9 and 15 | `results/attack_coverage.json`; `docs/stage4_attack_coverage_design.md` |
| 17 | 2026-12-03 | 4 (attack coverage) | post hoc | Organization-reweighted and same-policy readouts; cause of the closed / not-closed gap on all 62,540 official-test TPs | `results/attack_coverage_posthoc.json`, `attack_coverage_cause.json` |
| 18 | 2026-12-04 | 4 (TYPOLOGY) | post hoc | Detector-set decomposition of the model's net gain over the smoothed content + entity chain on the official test (same memory visibility) and temporal test post (d = 0, 7), from saved predictions; design committed before the run (c598b05). The primary pairing (plain / plain) was fixed in the design after the reviewer had read the net counts of the three pairings on the official test (-2,646 / +840 / +4,744) | `results/typology.json`; `docs/stage4_typology_design.md` |
| 19 | 2026-12-04 | 4 (comparator) | post hoc | Likelihood-ratio chain + own labels on the same official-test queries as row 12, from that run's cached predictions; a declared secondary row, with every registered number of row 12 asserted unchanged and the registered file not rewritten | `results/few_labels_org_test_lr.json`; `docs/stage4_comparator_design.md` section 9 |

Not test uses: the organization protocol, the comparator, the combiner, the CV model rows and tuning, the F4 runs
(novelty gates, LOTO, F4b; their plan cited rows 11 and 14b), the lifecycle development runs, the calibration-slice
checks (`src.final calib`, `src.check_memorization`) and the explanation step use train or calibration data only. The
current `src.facts`, `src.drift`, `src.clean` and the EDA notebook read test structure (counts, alert links, feature
distributions), not grades. The lifecycle pre-registration (section 2) lists only the model, stage-3, F1 / F2 and F3
uses of the official test; rows 0a-1 and 5-8 also read it before then.

`run_all` reruns every test-reading step above except row 15 (run once by hand) and the scratch and review reads (rows
0b, 5b, 7 in its scratch form, 14, 14b). These reruns recompute from the same code and inputs and are not new looks.
Built-in checks: the stage-3 test step stops unless it recomputes the frozen thresholds; the post-hoc F3 step (row 19)
asserts every registered number of row 12. The other steps, rows 3 and 12 included, have no assertion against the
committed file; the clean-clone reruns reproduced their committed results (0 numeric differences; `final_test.json`
differs only by a format key).
