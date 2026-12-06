# Organization protocol per tenant: paired readouts and the likelihood-ratio chain without widely shared keys - design

Committed before the run of `src/tenant_readouts.py`. Organization protocol only (train-proper incidents, organization
folds, the 3 fold draws of `src/org_protocol.py`); no test label is read.

## 1. Why

The organization-protocol headline compares pooled numbers: LightGBM base+memory leads the likelihood-ratio (LR) chain
by +0.017 argmax macro-F1 (intervals include 0 in every draw, `docs/stage4_comparator_design.md` section 8) and by
+0.08 TP-vs-rest ROC-AUC (TP-AUC). Pooled numbers weight large organizations heavily and mix organizations' base
rates. `results/org_protocol*.json` already holds per-tenant point estimates for all three fold draws, without
intervals (read before this note):

- organization-averaged macro-F1 (organizations with at least 50 incidents, 1,162): model 0.366 / 0.370 / 0.365,
  detector-set lookup 0.368 / 0.363 / 0.360, LR chain 0.352 / 0.363 / 0.357;
- mean within-organization TP-AUC (organizations with at least 50 incidents and at least 5 TP and 5 non-TP, 676):
  model 0.691 / 0.694 / 0.699, LR chain 0.634 / 0.640 / 0.643 at its macro-F1 alpha and 0.638 / 0.636 / 0.643 at its
  log-loss alpha;
- organization-averaged accuracy (all organizations): model 0.672 / 0.669 / 0.671, detector-set lookup 0.654 / 0.656 /
  0.650.
- Also read before this note (a draw-0 check on the eligible organizations): mean per-organization accuracy model
  0.578, detector-set lookup 0.558, LR chain 0.562; by purity, model minus lookup +0.011 on organizations grading at
  least 90% of incidents one way and +0.027 on the others, model minus LR chain +0.017 and +0.014.

Why both metrics: per-organization macro-F1 averages F1 over the classes present in the organization, so in a nearly
single-grade organization (533 of the 1,162 eligible organizations grade at least 90% of incidents one way; 12.6%
grade all of them one way) any minority prediction is punished heavily. Per-organization accuracy does not have this
property. A per-tenant sentence must not depend on that choice, so both are reported.

Separately, the LR chain still depends on widely shared keys: it removes the override of a high-count key but not the
key's mix (ApplicationId 0 in draw 1 shifts the TP-vs-FP odds about 3.7x; comparator design section 2). The declared
sensitivity of the comparator design dropped keys carried by more than X organizations from the counting ("current")
chain only. This note runs the same drop for the LR chain.

## 2. What runs

`python -m src.tenant_readouts` -> `results/tenant_readouts.json`. Inputs: the saved organization-protocol predictions
(`data/processed/lookups/org[_s<seed>]_oof.npz`, `data/processed/oof_org[_s<seed>]/`,
`data/processed/combiner/org[_s<seed>]-shares.npy`); the level counts are rebuilt as in `src/comparator.py` for part B.

### A. Per-tenant paired readouts (saved predictions only)

Rows: LightGBM base+memory (the model), LightGBM memory, LightGBM base, detector-set lookup (hard), smoothed detector
set, counting chain, LR chain, learned combiner (shares); both chains also at their log-loss alpha. Decision rule:
argmax and leave-one-fold-out class weights (`src.org_protocol.lofo_weights`) for every probability row; every paired
readout is given for both, and the rule in section 4 uses argmax.

Per draw and row: pooled macro-F1; organization-averaged macro-F1 and accuracy (organizations with >= 50 incidents);
organization-averaged accuracy over all organizations; mean within-organization TP-AUC (the 676-organization set of
`src.org_protocol.within_org_auc`).

Paired model minus each comparator (detector-set lookup, counting chain, LR chain, combiner; for TP-AUC the chains at
BOTH alphas - the text quotes the smaller gap):
- per-organization macro-F1, accuracy (eligible organizations and all organizations) and within-organization TP-AUC
  differences: mean, percentile interval from 2,000 bootstrap re-samples of organizations (seed 0), and the shares of
  organizations where the model is higher / lower / tied;
- PRIMARY: the per-organization difference averaged over the three draws (the organizations are the same in every
  draw), with one organization bootstrap. The per-draw intervals are secondary;
- descriptive splits of the per-organization macro-F1 and accuracy differences (primary three-draw average): by
  purity (largest grade share >= 0.9 vs < 0.9) and by size band (50-199 / 200-999 / >= 1,000 incidents).

Re-sampling organizations treats them as exchangeable. The interval includes each organization's own small-sample
noise (organizations of 50+ incidents) as part of the spread between organizations. It does not include fold-model
training variance, which the three draws show only partly. Organizations scored by the same fold model are not
independent. The interval describes spread over tenants; it is not a test of the learner.

### B. LR chain without widely shared keys (sensitivity, declared here)

For X in {10, 100}: for each scored fold, cross-organization keys carried by more than X organizations among the
reference folds (train-proper, fold != k; label-free organization count) are dropped (`src.comparator.drop_shared_keys`),
the levels are recounted, and the LR chain is rebuilt with one alpha from the grid by pooled out-of-fold macro-F1
(the LR chain's own rule); the log-loss alpha is recorded and used for a ranking row. Before any readout, the rebuild
without a drop must reproduce the saved `proba__LR_chain` at its saved alpha. Readouts as in A, plus: the paired
pooled macro-F1 (model minus it, organization-cluster bootstrap, 1,000 re-samples, as in `src.comparator`) with its
three-draw mean and sd (descriptive only); per draw and X the number of keys dropped per family and the share of
incidents that lose at least one level or whose counts change; the grades of OrgId 62, 121, 243.

## 3. Expectations (written before the run)

These expectations restate points already read (section 1); the new information is the interval width and the
shares higher / lower.
- A, macro-F1: model minus detector-set lookup per organization near 0 (read points -0.002 / +0.007 / +0.005), interval
  including 0; model minus LR chain small positive (read points +0.014 / +0.006 / +0.008), interval may include 0.
- A, accuracy: model minus lookup and minus LR chain positive (draw-0 points +0.020 / +0.015 on the eligible set),
  intervals above 0.
- A, TP-AUC: the within-organization lead over the LR chain (about +0.05 at either alpha) has intervals above 0, and
  the model is higher in at least 60% of the 676 organizations.
- B: as for the counting chain (macro-F1 sd 0.0211 -> 0.0021 at X = 10, 0.0016 at X = 100; `results/comparator.json`
  three_draw; a three-draw sd is descriptive only), the LR chain without widely shared keys is more stable across
  draws and not higher on average; the model's pooled gap does not shrink.

## 4. How the results are used

- A gives H4 its per-tenant sentence with intervals, stated on both metrics (macro-F1 and accuracy), and the paired
  interval for the within-organization TP-AUC edge.
- B: the key-drop rows are sensitivity rows and never the headline comparator (comparator design section 4). If a
  variant's three-draw mean argmax macro-F1 is >= 0.005 above the LR chain's and higher in at least 2 of 3 draws (the
  comparator's switch rule), H4 states the model's gap against both in one sentence (LR chain +0.017; the variant
  ...). Otherwise the variant's gap goes into the limitation sentence. In neither case are the section-6 reruns of the
  comparator design triggered. If both X qualify, the higher-mean variant is quoted, with the note that it is the best
  of 2 X values x 5 alphas chosen on the same rows (this favours the comparator). The flag is computed in code.

## 5. Post hoc cause readouts (added after the run and its claim check, before they were computed)

The claim check of the results left two causes unread. Both readouts use the saved predictions only and are labelled
post hoc; `python -m src.tenant_readouts cause` -> `results/tenant_readouts_cause.json`.

- (a) Organizations grading at least 90% of incidents one way (533 of the 1,162 eligible): per method (model,
  detector-set lookup, LR chain, counting chain, combiner), the share of incidents predicted as a grade other than the
  organization's dominant grade, recall of the dominant grade, and accuracy on the dominant-grade and on the minority
  incidents; organization-averaged and pooled, averaged over the three draws. Reading fixed here: if the model
  predicts a non-dominant grade clearly more often than the lookup while its accuracy on the dominant-grade incidents
  is lower and on the minority incidents higher, the macro-F1 loss is the minority-prediction penalty of
  per-organization macro-F1 (design section 1), not worse triage; otherwise the cause stays unread.
- (b) Ties: within each of the 676 organizations of the within-organization TP-AUC, the share of (TP, non-TP) pairs
  with equal scores, and two bounds of the AUC - ties counted as losses (strict) and as wins (optimistic) - per method.
  Reading fixed here: if the model's AUC is above the comparator's optimistic bound, ties do not explain the gap;
  if the comparator's optimistic bound reaches the model's AUC, part of the gap is score resolution, stated as such.
  The rule probabilities are stored as float32, which can only add ties (their effect on the AUC was <= 7e-5 in the
  reproduction check).
- (a2) Added after (a) came out (the model predicts a non-dominant grade slightly LESS often than the lookup in these
  organizations, 33.2% vs 34.0% organization-averaged, with dominant-grade recall 0.675 vs 0.666, so (a)'s reading
  "minority-prediction penalty" is not supported and its cause stays unread). Per-organization macro-F1 averages F1
  over the grades present in the true OR the predicted labels (`src.metrics.macro_f1_cm`), so a predicted grade that
  the organization never has adds a class with F1 0. Readout: per method, the organization-averaged number of
  predicted grades absent from the organization's true grades, and the macro-F1 recomputed over the true grades only.
  Reading fixed here: if the model has clearly more absent predicted grades than the lookup and the macro-F1 gap on
  these organizations shrinks to within its interval when computed over the true grades only, the loss comes from
  how the metric counts errors spread over absent grades, not from more errors; otherwise the cause stays unread.
