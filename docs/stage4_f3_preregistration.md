# Stage 4, F3 pre-registration: own labels for new organizations, and the organization-protocol test column

Written on 2026-12-02 after the development runs below and BEFORE the test column was computed. The commit that adds
this file is pushed before `python -m src.few_labels test_column` is run once. Code: `src/few_labels.py`.

## 1. Question

How many of its own labels does a new organization need before (a) grading is useful and (b) auto-closing is safe,
and which tool uses a few labels best: a counting rule, a learned model, or a learned model trained on memory of the
depth it will meet? External reference: EpiTA (Yang, Luo, Tan; Zenodo 24560767; github.com/yangguizheng/EpiTA) reports
84.14 +- 1.26 pooled macro-F1 with 10 labels on 313 locked organizations; LanG 2.0 (arXiv 2610.41072) 0.695 / 0.771 with
10 / 25 labels on its 17 largest test organizations (supplement, no interval, not reproducible).

## 2. Uses of the data before this file

- Train only (development): `few_labels epita` (EpiTA's locked protocol: their 313 organizations, our train incidents,
  pool = train-proper incidents of every other organization; the locked organizations' calibration-slice incidents
  are among the query incidents) and `few_labels org` (organization folds fold_org seed 0) with
  `few_labels certify_org` (organization-level certification readout). Results: `results/few_labels_epita.json`,
  `few_labels_org.json`, `few_labels_org_certify.json`.
- Official test: read for auto-closing in stage 3 and post hoc in F1 (all organizations). No few-label quantity has
  been computed on any test incident. The test labels of the organizations in this column were read in aggregate in
  stage 2 / 3 (official protocol, with their full memory).
- Methods, alphas (src.org_protocol, src.entity_lookup) and the episodic variant were fixed before the organization-
  fold development run; the episodic variant was added after the first EpiTA-protocol run showed LightGBM below the
  counting rules, and the organization-level memory block ("lgbm episodic + org") after the second, when the student
  asked why EpiTA's model is better and the memory blocks turned out to have no organization level (both stated in
  the module docstring). All three were run on both development protocols before this file.

## 3. The test column (what is computed once)

Guard: each fold's models are refit for the test column; before any test readout the run checks that the refit
predictions on the fold's development queries equal the saved development predictions (all three LightGBM variants,
every k, absolute tolerance 1e-5) and stops otherwise.


For each fold f of fold_org (seed 0): the official-test incidents of the fold's organizations. Support = the same
earliest k TRAIN incidents of the organization (k = 0, 5, 10, 25; first day, ties in a seeded order) as in
development; pool = train-proper incidents of the other four folds; the same per-fold models (refit, deterministic).
Query = test incidents of the development fixed-set organizations (>= 25 support incidents and >= 10 train incidents
after the day of the 25th) that start after the day of the 25th support incident. Arms: all query incidents; without
query incidents sharing an alert component with the k-support. Plus the 519 test incidents of the 418 organizations
with no incident in train-proper (the models' pool) (k = 0 only, scored in fold 0's setting; descriptive).

Readouts: pooled macro-F1 per method and k with an org-cluster interval; per-class F1; org-mean accuracy; registered
paired differences (org-cluster bootstrap): PRIMARY = lgbm episodic + org - org-free chain + k at k = 10; secondary:
lgbm episodic + org - lgbm episodic + k; lgbm episodic + k - org-free chain + k; org-free chain + k - own lookup;
lgbm + k - org-free chain + k; lgbm episodic + k - lgbm + k (all k). Auto-closing: the frozen stage-3 thresholds applied to
lgbm + k, lgbm episodic + k and lgbm episodic + org (realized TP share among closed, exact and org-cluster intervals, TP loss share); and
per-fold certificates calibrated on the OTHER folds' development queries (the next fold as development part, the
remaining three as calibration), plain exact binomial and design-effect (src.cluster_close) versions, applied to the
fold's test queries with lgbm + k scores.

## 4. Expectations (scored after the run)

- PRIMARY (k = 10): lgbm episodic + org - org-free chain + k is a tie, tested as equivalence: the org-cluster 95%
  interval lies inside [-0.03, +0.03] (development: +0.001 [-0.014, +0.017] on our protocol; +0.016 [-0.034, +0.062]
  on EpiTA's).
- T1 ordering at k = 5 and 10: org-free chain + k >= own lookup >= support majority (points); lgbm + k below the chain
  with the org-cluster upper bound < 0 (development: -0.070 [-0.095, -0.042] and -0.057 [-0.076, -0.036]).
- T2 the chain's gain from k = 0 to k = 10 is >= 0.25 macro-F1 (development 0.50 -> 0.82).
- T3 the organization block helps at k = 5: lgbm episodic + org - lgbm episodic + k > 0 with the org-cluster lower
  bound > 0 (development +0.047).
- T4 frozen stage-3 threshold at alpha 1% on lgbm + k: realized TP share among closed > 1% at every k, org-cluster
  lower bound > 1% at k <= 10 (development: k = 0 8.5% [5.5, 12.6]; k = 5 3.9% [2.7, 5.6]; k = 10 3.3% [2.3, 4.8];
  k = 25 2.5% [1.8, 3.4]).
- T5 organization-calibrated certificates (other folds calibrate, exactly as in the development readout
  results/few_labels_org_certify_lofo.json): the design-effect version closes < 5% of the test query at every k and
  alpha (development: at most 3.5%); the plain version closes < 25% at every k and alpha and certifies in at most 2 of
  5 folds (development: at most 21.6%, at most 2 folds). Organization re-draws with 70,711-incident calibration sets
  (results/few_labels_org_certify.json): plain closes 22-34% at alpha 1% and exceeds alpha in 40-44% of draws; the
  design effect closes ~0%.
- T6 organizations never seen in train-proper: no method above 0.6 macro-F1 at k = 0 (519 incidents; descriptive).

## 5. Development numbers (train only)

Our organization-fold protocol (1,338 organizations in the fixed set, 540,287 query incidents; pooled macro-F1 at
k = 0 / 5 / 10 / 25): support majority 0.224 / 0.713 / 0.781 / 0.798; own lookup 0.483 / 0.795 / 0.816 / 0.834;
org-free chain + k 0.500 / 0.798 / 0.820 / 0.843; lgbm + k 0.507 / 0.728 / 0.763 / 0.810; lgbm episodic + k 0.537 /
0.767 / 0.787 / 0.834; lgbm episodic + org 0.537 / 0.813 / 0.821 / 0.846. Without alert-sharing query incidents
(98% of the query stays): every row within 0.006. Frozen stage-3 thresholds on lgbm + k at 1%: k = 10 59% closed at
3.3% TP; k = 25 64% at 2.5%. Organization-level certification re-draws (300, calibration sets of 70,711): plain closes
22-34% at 1% and exceeds alpha in 40-44% of draws; the design-effect version closes ~0%. The test column's own
certificate design on development queries (certify_lofo_dev): plain closes 0-22%, design effect 0-3.5%.
EpiTA's locked protocol (pooled macro-F1 at k = 0 / 5 / 10 / 20 / 50): support majority 21.5 / 76.95 / 78.88 / 79.44
/ 80.80 (= EpiTA's C3); first-half majority 84.31 (= theirs); own lookup 45.6 / 79.0 / 80.8 / 82.2 / 86.3; org-free
chain + k 49.1 / 80.6 / 80.9 / 82.4 / 87.3; lgbm + k 51.0 / 74.1 / 77.4 / 78.8 / 84.6; lgbm episodic + k 49.3 / 75.6
/ 78.5 / 81.0 / 87.2; lgbm episodic + org 49.3 / 80.9 / 82.4 / 83.8 / 89.5. EpiTA reports 43.70 / 82.24 / 84.14 / 84.87
/ 88.65 (not pairable: their predictions are not public).

## 6. Wording rules

No "guarantee for new customers"; certificates calibrated on other new organizations are "organization-calibrated"
with the design effect as an approximation. EpiTA comparison: only the EpiTA-protocol rows are comparable to their
84.14; our protocol (day granularity, query after the support day, all remaining incidents) is not.

## 7. Scoring after the run (added 2026-12-03; sections 1-6 unchanged)

Run: `python -m src.few_labels test_column` once, after the push of 1639e54 (no `-O`; the refit-equals-development
assertion of section 3 passed in all five folds). 257,570 test query incidents of 1,337 organizations
(`results/few_labels_org_test.json`).
- PRIMARY: RIGHT. k = 10, lgbm episodic + org - org-free chain + k = +0.0012 [-0.0149, +0.0182], inside [-0.03, +0.03].
- T1: RIGHT on the registered point ordering (chain - own lookup is only +0.003 [-0.004, 0.013] at k = 5 and
  +0.004 [-0.003, 0.011] at k = 10: no claim that the chain beats the lookup); lgbm + k - chain -0.0702 [-0.0996,
  -0.0418] (k = 5), -0.0579 [-0.0797, -0.0382] (k = 10).
- T2: RIGHT (0.5023 -> 0.8202). T3: RIGHT (+0.0465 [0.0251, 0.0704]).
- T4: RIGHT (8.56 / 3.93 / 3.39 / 2.49% TP among closed at k = 0 / 5 / 10 / 25; org-cluster lower bounds 5.52 / 2.76 /
  2.35 / 1.75%).
- T5: RIGHT (design effect at most 3.53% closed; plain at most 21.46%, at most 2 of 5 folds). Plain is nominally over
  alpha in 2 of the 6 cells where it closes (k = 10, 1%: 1.16% [0.50, 2.32]; k = 25, 0.5%: 0.98%).
- T6: WRONG at the point estimate only (lgbm + k 0.628 on the 519 incidents of organizations with no train-proper
  incident; no interval, per-row predictions not saved; 30 BP incidents, 79% FP; a constant FP prediction gives 0.30).
- The test column is a second incident sample of the SAME organizations, supports and models (every cell within
  0.0023 of development): it checks incident-level, not organization-level, generalization. The organization block and
  the episodic variant were chosen after development runs on these organizations; the test column cannot guard
  against that choice.
