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

- (a3) Added after section 6 was adopted, before computing: the same (a2) readout (predicted grades absent from the
  organization, macro-F1 over true grades only, model minus lookup with an organization interval) on the 128
  organizations with at least 1,000 incidents. Reading rule as (a2): if the model has clearly more absent predicted
  grades and the true-grades-only difference has an interval including 0, the size-band loss has the same cause;
  otherwise it stays unread. Written to `results/tenant_readouts_cause.json` under "size >= 1000".

## 6. Results and adopted wording (after two claim checks)

Results: `results/tenant_readouts.json` (sections 2-4) and `results/tenant_readouts_cause.json` (section 5, post hoc).
Every expectation of section 3 came out as stated; the per-organization macro-F1 lead over the likelihood-ratio chain
was stronger than expected (primary interval above 0). The key-drop variants do not meet the comparator's switch rule
(lower than the likelihood-ratio chain in all 3 draws), so no H4 restatement and no reruns.

H4, per tenant:

> "Organization protocol (cross-validation over organization folds, three fold draws; organizations with at least 50
> incidents, 1,162; per-organization differences averaged over the draws; intervals from an organization bootstrap,
> which describe spread over tenants and leave out fold-model training variance, so they are not a test of the
> learner): LightGBM base+memory leads the likelihood-ratio chain by +0.009 [0.003, 0.016] in per-organization
> macro-F1 (per-draw intervals include 0 in 2 of 3 draws) and by +0.015 [0.006, 0.024] in per-organization accuracy.
> Its pooled macro-F1 lead is +0.017, with intervals that include 0 in every draw. Against the detector-set lookup, no
> per-organization macro-F1 difference is resolved (+0.003 [-0.006, 0.012]); the model leads on accuracy (+0.021
> [0.011, 0.032]). Its accuracy lead over the counting chain (+0.007 [-0.000, 0.015]) and over the learned combiner
> (+0.002 [-0.004, 0.009]) is not resolved. Descriptively, and split by grades that are not known for a new
> organization, the macro-F1 difference against the lookup is -0.036 [-0.053, -0.019] on the 533 organizations that
> grade at least 90% of incidents one way and +0.036 on the other 629; on accuracy the same split gives +0.009
> [-0.009, 0.027] and +0.031. In those 533 organizations the model predicts a grade the organization never has more
> often than the lookup (0.694 vs 0.545 such grades per organization, difference +0.149 [0.108, 0.190]), and
> per-organization macro-F1 counts each such grade as a class with F1 0; computed over the organization's true grades
> only, the difference is +0.005 [-0.009, 0.020]. The macro-F1 loss there therefore comes from how the metric scores
> errors spread over grades the organization does not have, with no resolved accuracy difference on the same
> organizations (post hoc; a first candidate cause, more predictions outside the dominant grade, was not supported:
> 33.2% vs 34.0% of incidents). On the 128 organizations with at least 1,000 incidents, the per-organization macro-F1
> difference against the lookup (absent grades counted) is -0.032 [-0.059, -0.006], with accuracy +0.004 [-0.032,
> 0.041]; the same readout gives the same picture there (0.354 vs 0.250 absent grades predicted per organization,
> difference +0.104 [0.055, 0.164]; over true grades only -0.008 [-0.029, 0.016]; post hoc, readout (a3)). The largest gap relative to its interval is in ranking true positives inside
> an organization: within-organization TP-AUC is +0.055 [0.043, 0.068] over the likelihood-ratio chain (similar at its
> log-loss alpha), higher in 65-66% of 676 organizations (at least 5 TP and 5 non-TP), and +0.028 [0.020, 0.037] over
> the learned combiner. Ties do not explain the whole gap over the chain: even with every tied pair counted as a win,
> the chain's within-organization AUC is at most 0.675, against 0.695 for the model (7.2% vs 2.6% tied TP / non-TP
> pairs), so ties could account for at most 0.036 of the 0.056 gap (post hoc). Against the combiner, whose optimistic
> bound (0.702) is above the model's AUC, part or all of the smaller gap may be score resolution."

Limitation sentence (sensitivity, not a comparator):

> "Rebuilding the likelihood-ratio chain without cross-organization keys shared by more than 10 / 100 organizations
> makes it more stable across draws (pooled macro-F1 sd 0.011 -> 0.001 / 0.002) but lower (-0.030 / -0.016
> three-draw mean; lower in all 3 draws). The model's pooled gap therefore widens to +0.048 / +0.034 (in draw 0 both
> organization-cluster intervals include 0). Removing the widely shared keys does not help the chain at either
> threshold tested, so the model's lead over it does not come from the chain's use of them."
