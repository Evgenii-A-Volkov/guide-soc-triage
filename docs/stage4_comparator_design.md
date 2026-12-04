# Stage 4: a better organization-free comparator - design (committed before any number of this experiment)

## 1. Why

On the organization protocol, LightGBM is compared with the organization-free counting chain (src/org_protocol.py):
smoothed detector set -> cross-organization IP -> account -> device, file, url, mail, cloud_app, registry. Each level is
an add-alpha estimate shrunk toward the previous level. With alpha 3, a level with N references leaves its parent a
weight of 3 / (N + 3), so any level with about 30 or more references overrides everything before it.

Known before this note (post hoc diagnostics):
- A few widely shared values have tens of thousands of cross-organization references: ApplicationId / ApplicationName
  0 (743 organizations, 39,185 training incidents), FileName 0 / 1, FolderPath 0-2 and Sha256 0 (393-514
  organizations). They decide the chain's grade for many incidents: in fold draw 0, the cloud-app level is decisive for
  18.4% of incidents and the file level for 11.2%.
- OrgId 62's fold-draw dependence (top gainer in two draws, top loser in one) comes from this. Its grade is the mix of
  ApplicationId 0 in the other folds, which depends on which few large organizations share its fold.
- Dropping the dominating levels (an unregistered check, kept out of every headline) makes the chain more stable
  across fold draws (macro-F1 sd 0.021 -> 0.002) but not better on average. The model's gap does not shrink: it grows
  from a mean of 0.036 to 0.045.

So the weakness makes the comparator unstable; it does not inflate the model's average gain. Open: is there a better
use of the same counts? The learned combiner (src/combiner.py) beat the chain by +0.029 [-0.001, 0.064] on fold draw 0
only.

## 2. What runs

Organization protocol only: train-proper incidents, i.e. labeled train minus the calibration slice; organization
folds; 3 fold draws (fold_org, _s1, _s2). No test.

### Step 0 - learned reference

`python -m src.combiner org_s1 --shares` and `org_s2 --shares` (draw 0 exists). LightGBM sees only the chain's
per-level counts (class shares and log count). Readings:
- model minus combiner = what the model uses beyond the counts;
- combiner minus chain = what a better weighting of the same counts gains.

The shares-vs-counts encoding pair exists for draw 0 only (no counts run for draws 1 and 2).

### Primary new rule comparator - likelihood-ratio chain

  log p(c) = log p_detset(c) + sum over the 8 entity levels L of [ log p_L(c) - log pi(c) ] + const

normalized with logsumexp, computed in log space. Definitions:
- pi = the class shares of the reference folds, one row per scored fold (as in src/org_protocol.py, prior);
- p_detset = smooth(detector-set counts, pi, alpha) - the current first level;
- p_L = smooth(level L counts, pi, alpha) - shrunk toward pi, NOT toward the previous level;
- level counts are averaged over the incident's keys with a reference BEFORE smoothing (summed counts / keys_hit, as in
  src/entity_lookup.counted_levels); the likelihood ratio is never averaged per key;
- a level with no reference gives p_L = pi exactly, so its term is 0 (no branch needed); p_L > 0 because alpha > 0 and
  every pi > 0;
- ONE alpha for the detector set and all 8 levels, from the grid ALPHAS [1, 3, 10, 30, 100], chosen per fold draw by
  pooled out-of-fold macro-F1; the log-loss choice is recorded, plus a ranking row at the log-loss alpha (as the
  current "org-free chain (alpha by log-loss)" row for TP-AUC). The current rules' log-loss alpha sits at the grid edge
  (100) in all three draws; if the likelihood-ratio chain's does too, its log-loss is flagged as cut off at the edge
  and not used as calibration evidence.

A key whose grade mix equals the population mix then contributes nothing, whatever its count. Expected effect, stated
honestly: the chain removes the override, not the dependence on a key's mix. In draw 1, ApplicationId 0 (BP .416 / FP
.164 / TP .420 against shares of about .49 / .30 / .21) still enters with likelihood ratios of about 2.0 (TP) and 0.55
(FP), a 3.7x shift in the TP-vs-FP odds; in draw 0 about 1.2. So OrgId 62 can still change grade between draws; the
spread readout is a test, not a promised fix. Known limitation, not a variant: inside a level, the key-averaged counts
are still weighted by count, so a 25,000-reference key swamps a 5-reference key within cloud_app. Multiplying the
detector set and 8 ratio terms treats correlated evidence as independent; the class-weight row and log-loss show its
calibration.

### Sensitivity (declared here, neither variant chosen)

The current chain with cross-organization keys dropped when they are carried by more than X organizations, X in {10,
100}. The organization count is label-free and computed per scored fold over the REFERENCE folds only (train-proper
incidents with fold != k), as the counts are.

## 3. Readouts

Per fold draw and pooled over the three:
- argmax macro-F1, macro-F1 with leave-one-fold-out class weights, log-loss, TP-vs-rest ROC-AUC;
- the spread across fold draws;
- paired LightGBM base+memory minus each comparator, with organization-cluster intervals;
- paired likelihood-ratio chain minus current chain (organization-cluster interval per draw, plus the three-draw
  mean), on argmax and on leave-one-fold-out class weights. A win on argmax but not with class weights reads as a
  decision-threshold effect (a sharper rule), not a better use of the evidence;
- the grades given to OrgId 62, 121 and 243 per fold draw.

## 4. Selection rule (fixed here)

Every comparator is reported, and the model gap is always reported against both rules in the organization-protocol
table. The HEADLINE rule comparator switches from the current chain to the likelihood-ratio chain only if the latter's
three-draw mean argmax macro-F1 is >= 0.005 higher AND it is higher in at least 2 of the 3 draws. Otherwise the current
chain stays the headline and the likelihood-ratio chain is a reference row. Taking the better of two rules on the same
data inflates the comparator (2 rules x 5 alphas), so the model gap can only shrink: the bias runs the conservative
way, and the winner's own score is reported with that note. The sensitivity variants, the combiner and the
dropped-levels check are never the headline rule.

## 5. What would change the report (outcome sentences written in advance)

- (a) The likelihood-ratio chain becomes the headline: the organization-protocol gap is restated against it, with the
  reruns of section 6.
- (b) It does not win: "an evidence-ratio reweighting of the same counts did not beat the chain (difference, interval);
  the learned combiner gains X (interval) over three draws."
- (c) The combiner beats the chain in 3 of 3 draws: the model's gap splits into a weighting part (combiner minus chain)
  and a detail part (model minus combiner).
- (d) The spread across draws, with OrgId 62 / 121 / 243: the limitation sentence ("the chain's spread across fold
  draws, and the small draw-1 gap, come mainly from one widely shared cloud-app value; it does not inflate the model's
  average gap") is kept or revised.

## 6. If the headline comparator changes - reruns

With the new rule as the organization-free comparator:
- src.org_protocol for the 3 draws and its summary; the combiner comparison rows;
- the auto_close organization-free row;
- the F3 development arms that use the chain (src.few_labels; its assert against proba__org-free_chain follows the new
  rule); the registered F3 test numbers stay as registered, a new-comparator test number only as a disclosed post-hoc
  secondary;
- the LIFECYCLE development readouts that use chain scores (its fixed ALPHA_ORGFREE becomes the likelihood-ratio
  chain's draw-0 alpha); the registered test run T1-T8 stays untouched;
- src.typology's organization-protocol readout (R1, the org-protocol rows of R0);
- src.stage2_summary's organization-protocol row (rule F1, model minus rule) - only the official / temporal rows of
  the stage-2 table are unaffected (their chains count the organization's own history, where large counts are the
  right estimator; dropping levels with more than 1,000 references changes 0.1-0.5% of their predictions);
- the F3 figure (src.stage4_figures); README / docs sentences quoting the organization-protocol gap.

## 7. Code, tests, cost

- src/combiner.py gains the protocols org_s1 / org_s2 (same code, other fold column and inputs); README lists them.
- New module `python -m src.comparator` -> results/comparator.json (recomputes the organization-protocol levels per
  draw); a run_all step and a README row. Cost: timed in the run.
- Tests: the module rebuilds the current chain at the recorded alpha and asserts it equals proba__org-free_chain in
  lookups/org{suffix}_oof.npz (atol 1e-6) before any new readout; with the detector set as the only level, the
  likelihood-ratio chain equals smooth(sig, pi, alpha); a level with N = 0 leaves p unchanged; a key with the population
  mix leaves p unchanged; a pure key moves it; extreme counts (N = 1e5, alpha = 1) give finite rows summing to 1; the
  sensitivity with X = infinity reproduces the current levels exactly.
