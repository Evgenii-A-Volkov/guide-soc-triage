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

## 8. Result (appended after the run; sections 1-7 above are unchanged)

Run once at this design (`python -m src.comparator`, results/comparator.json; step 0:
results/combiner_org_s1-shares.json and _s2). The current chain was rebuilt and matched the saved one in every fold
draw (largest difference 3e-8).

Organization-free comparator. The counting chain lets any level with about 30 or more references override the levels
before it, so a few cross-organization values shared by hundreds of organizations decide many grades. We
pre-registered a likelihood-ratio chain that combines the same counts as evidence relative to the population grade mix
(one smoothing alpha per fold draw, chosen by out-of-fold macro-F1) and a rule for switching to it.

Three-draw argmax macro-F1:

| rule | mean +- sd |
|---|---|
| likelihood-ratio chain | 0.541 +- 0.011 |
| counting chain | 0.522 +- 0.021 |
| difference | +0.018 |

The likelihood-ratio chain is higher in 3 of 3 draws. In draw 1 the margin is only +0.002 [-0.023, 0.026], which the
rule allows. The organization-cluster CI excludes 0 in 1 of 3 draws. Under the rule the likelihood-ratio chain
replaces the counting chain as the headline organization-free baseline.

The gain is in the decision rather than in the ranking:
- With class weights chosen leave-one-fold-out, the gain shrinks to +0.010.
- TP-vs-rest ROC-AUC is unchanged: 0.629-0.650 vs 0.637-0.648.
- Log-loss is higher: 1.02-1.11 vs 0.96-1.01. The log-loss alpha sits at the grid edge (100) in every draw, so this is
  not calibration evidence. It is consistent with treating correlated levels as independent; cause unread.

The likelihood-ratio chain moves three large, almost all-TruePositive organizations (OrgId 62, 121, 243) from 0-1%
predicted TruePositive, where the counting chain grades them BenignPositive, toward their true grade. In draw 0 this is
only partial (31-44%). How much of the gain they carry was not measured.

Against the likelihood-ratio chain, LightGBM base+memory leads by:
- +0.017 macro-F1 at argmax (per draw +0.027 / +0.012 / +0.014; the interval includes 0 in every draw);
- +0.023 with class weights (interval above 0 in 1 of 3 draws).

Against the counting chain the leads were +0.036 / +0.033.

A LightGBM combiner given only the same counts ties the likelihood-ratio chain at argmax (+0.005 / +0.004 / -0.004),
but is better with class weights (+0.013 / +0.019 / +0.006) and better calibrated (log-loss 0.90-0.91). Over the
counting chain the combiner is ahead in 3 of 3 draws (+0.029 / +0.005 / +0.026; every interval includes 0), as outcome
5(c) anticipated. Against the new headline the model's gap therefore splits into two parts:
- a weighting part (combiner minus likelihood-ratio chain) of about 0 at argmax and +0.012 with class weights;
- a detail part (model minus combiner) of +0.016 at argmax and +0.011 with class weights.

The model's clearest edge is TP ranking: TP-AUC 0.718-0.722, vs 0.633-0.642 for the likelihood-ratio chain at its
log-loss alpha. No paired interval has been computed for this yet.

The baseline is the better of two rules, chosen together with its alpha on the same rows. That favours the baseline.

Sensitivity: dropping cross-organization keys carried by more than 10 or 100 reference organizations lowers the
counting chain's macro-F1 by 0.007-0.025 (0.498 and 0.516). The widely shared values carry information; the
likelihood-ratio form weights it instead of letting it override.

Notes:
- In draw 0 the F1-chosen alpha (1) ties alpha 3 at four decimals. The rule keeps the smaller one, and the log-loss
  quoted for draw 0 is the alpha-1 value (1.106; 1.054 at alpha 3).
- The run log shows numerical warnings. They come from calibration and test rows, which have no reference prior on
  this protocol. These rows are never scored here, and no reported number is affected.

Pending (section 6): the reruns with the likelihood-ratio chain as the organization-free comparator. These cover the
organization-protocol rows and summary, the stage-2 table's organization row, the TYPOLOGY organization-protocol
readouts and the auto_close organization-free row. The F3 and LIFECYCLE development readouts need their own addendum
first, because "likelihood-ratio chain plus the organization's own labels" is a new rule. Those readouts use P(TP)
ranking, where the likelihood-ratio chain is not better, so both rules will be reported there.
