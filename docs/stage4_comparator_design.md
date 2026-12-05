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
  draw); a run_all step and a README row.
- Tests: the module rebuilds the current chain at the recorded alpha and asserts it equals proba__org-free_chain in
  lookups/org{suffix}_oof.npz (atol 1e-6) before any new readout; with the detector set as the only level, the
  likelihood-ratio chain equals smooth(sig, pi, alpha); a level with N = 0 leaves p unchanged; a key with the population
  mix leaves p unchanged; a pure key moves it; extreme counts (N = 1e5, alpha = 1) give finite rows summing to 1; the
  sensitivity with X = infinity reproduces the current levels exactly.

## 8. Result (appended after the run; sections 1-7 above are unchanged except wording-only edits on 2026-12-05: internal journal pointers and reviewer references made neutral, effort / run-time estimates removed; commits 9264068, 8ea21b6; no design content changed)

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

## 9. Addendum: F3 and LIFECYCLE with the likelihood-ratio chain (written before any of these runs)

Added on 2026-12-04, after section 8 and before any F3 or LIFECYCLE number with the new rule. Sections 1-8 are
unchanged. Section 6 listed the F3 development arms and the LIFECYCLE development readouts among the reruns. It left
open the rule that combines the likelihood-ratio chain with an organization's own labels, and it gave LIFECYCLE's
score two roles at once (section 9.3).

### 9.1 The rule "LR chain + k"

It is the same as "org-free chain + k" (`src.few_labels.orgfree_chain_k`, `src.lifecycle.chain_scores`) except for
the first step: `lr_chain` of the pool levels, toward the pool prior, replaces `chain`. Everything after that first
step is unchanged:
- the factor for the organization's grade mix;
- the within-organization levels (counting chain, alpha_within). They count the organization's own history, where
  large counts are the right estimator (section 6).

Alpha is 1, the likelihood-ratio chain's alpha chosen by out-of-fold macro-F1 in fold draw 0 (the draw F3 and
LIFECYCLE use). It is not re-chosen on F3 or LIFECYCLE data. Section 4 has no tie rule. In draw 0, alphas 1 and 3
tie at four decimals, and the code (`choose_alpha`) keeps the first grid value among equal rounded scores, which is
1. The F1-chosen alpha differs across draws (1 / 10 / 3), and 1 is the bottom of the grid, so alpha 1 is weakly
determined. No second alpha is declared:
- F3 reads argmax macro-F1, the metric alpha was chosen on.
- LIFECYCLE's counting-chain alpha (3) was chosen the same way, so alpha 1 is the like-for-like arm.
- LIFECYCLE re-derives its thresholds from the arm's own scores, so only ranking in the low-p_TP tail matters. In
  draw 0, alpha barely moves the ranking: TP-AUC 0.629 at alpha 1 vs 0.633 at the log-loss alpha.

Check: at k = 0 on fold_org seed 0, "LR chain + k" must equal `proba__LR_chain` of `org_oof.npz`. The references are
the same, so the run asserts this, as it already does for the counting chain.

### 9.2 F3

Development (both protocols, `few_labels org` and `few_labels epita`):
- Add "LR chain + k" as a method at every k. It is kept out of the registered method list, so
  `few_labels test_column` and its registered result file are unchanged.
- Every number of the committed `few_labels_org.json` / `few_labels_epita.json` must be unchanged in the new run.
  This is asserted before the file is written.
- Readouts:
  - pooled macro-F1 per k, with an org-cluster interval;
  - org-cluster paired differences at every k:
    - LR chain + k - org-free chain + k;
    - lgbm episodic + org - LR chain + k (the registered primary pair, with the new comparator);
    - lgbm episodic + k - LR chain + k;
    - LR chain + k - own lookup;
    - lgbm + k - LR chain + k.
- Expectations (descriptive, scored after the run):
  - at k = 0, LR chain + k is above org-free chain + k;
  - at k >= 5 the two chain rules are within 0.01 of each other, because the organization's own labels dominate.

Text rules (fixed here; `few_labels org` only, the EpiTA protocol is descriptive):
- k = 10 (the primary): against the counting chain, lgbm episodic + org - chain + k is +0.0013 [-0.0136, +0.0165].
  If the pair against "LR chain + k" moves by more than 0.01 from that, or its interval leaves [-0.03, +0.03], the
  F3 text reports both comparators side by side. Otherwise it adds one sentence: the same holds against the
  likelihood-ratio chain (development).
- k = 5: against the counting chain this pair is +0.0155 [0.001, 0.034], the only k where its interval excludes 0.
  If against the LR rule the interval stops excluding 0, the text says so.
- On the EpiTA protocol the k = 10 interval is already [-0.034, +0.062], so the interval condition would fire
  trivially there.

Test column. Post-hoc secondary, declared here as section 6 allowed:
- The registered run saved its per-row test predictions of the learned arms
  (`data/processed/few_labels/testcol_fold_*`), so the LR row on the test queries needs no refit.
- It is computed once by `few_labels test_column_lr` into a separate file, `results/few_labels_org_test_lr.json`.
  The run asserts that every registered number of `few_labels_org_test.json` is reproduced unchanged. The registered
  file is not rewritten.
- Nothing is selected on it: the rule and alpha come from development. The report labels it post hoc and adds it to
  the test-use ledger.

Not re-run, with reasons:
- `certify_org` and every auto-closing readout read lgbm + k scores, which this change does not touch.
- The F3 figure (`src.stage4_figures`, listed in section 6) shows the registered methods. It stays as it is, and its
  caption names the comparator. An LR curve is added only if the k = 10 text rule fires.

### 9.3 LIFECYCLE (development only)

The LIFECYCLE score stays "org-free chain + k" with alpha 3, in every readout and in the registered test run. This
departs from section 6, which said ALPHA_ORGFREE would become the likelihood-ratio chain's alpha. Reasons:
- In LIFECYCLE, "chain + k" is the system's score, not a baseline that a model is compared with. The switch of
  section 4 concerns the headline comparator; section 6's sentence mixed up the two roles.
- The switch-on guarantee holds for any predictable score, so the score changes power, not validity.
- The new evidence of section 8: the likelihood-ratio chain's gain is in the argmax decision only. LIFECYCLE
  thresholds read p_TP ranking, where in draw 0 the likelihood-ratio chain is lower (TP-AUC 0.629 vs 0.644 for the
  counting chain).
- That T1-T8 stay untouched was already stated in section 6. It is not a new reason.

The likelihood-ratio chain enters as a sensitivity arm on the development streams.

Scores. `chain_scores` takes the org-free rule as a parameter, and `simulate` and `c_main` pass it through, so the
closed-loop daily re-scoring uses the arm's own rule. Open-loop scores of the arm are written under a new tag,
`open_lr`. Two asserts:
- With no organization label visible, `open_lr` equals `proba__LR_chain` of `org_oof.npz` on the same rows.
- The existing `open_fold*.npz` files are not overwritten.

Lambda grids are re-derived by the rule of section 3 of `stage4_lifecycle_design.md`, from the other folds' `open_lr`
scores.

Runs:
- (i) The iteration-1 headline: betting, open loop, eps 0, seed 0, at alpha 1% and 5%.
- (ii) The registered configuration on the development streams, as `c_devcheck`: betting open eps 0; betting closed
  eps 0 m0; betting closed eps 5% m1 with law bets.

Readouts, per alpha, for the >= 300 band:
- the number of organizations that switch on;
- the Jaccard index between the switched-on sets of the two scores;
- median labels to switch-on;
- closed share after switch-on;
- pooled TP share among closed, with an org-cluster interval;
- organizations significantly over alpha (Holm);
- missed TPs per 1,000 incidents;
- the share of closed TPs carried by the worst organization.

Also: the TP-AUC of the open-loop p_TP for both scores, pooled and within organizations, and the within-organization
difference as an org-cluster paired interval.

Text rule (fixed here; run (i), alpha 1%, against result wording C1 of `stage4_lifecycle_design.md`).

C1 holds with the likelihood-ratio chain if all four of these hold:
- the Jaccard index of the switched-on sets is >= 0.9;
- the number switched on is within +-10% of 119;
- the pooled TP share among closed has an org-cluster upper bound <= alpha;
- the worst organization still carries about half of the closed TPs (40-60%).

If they do, the LIFECYCLE text adds one sentence: the results hold with the likelihood-ratio chain as the score's
organization-free part (development). Otherwise both scores are reported side by side in the LIFECYCLE result, and
the report names the difference. No configuration is re-selected.

Not re-run (each on the frozen score), with reasons:
- **Semi-synthetic check.** It uses each organization's real daily would-be-closed counts at lambda_1, which depend
  on the score. But it is a validity check with labels drawn from Bernoulli(alpha), and validity does not depend on
  the score.
- **Synthetic check and `law`.** They are data-free.
- **`posthoc`, `trigger_posthoc` and `detector`.** These are failure analyses of specific organizations and events
  on the frozen score.
- **Forecast, forecast_split and A2.** They read the switch-on law and its variants. Run (i) shows whether switch-on
  moves at all.
- **B (bursts and configurations).** This is the selection experiment. Nothing is re-selected, and run (ii) carries
  the selected configuration.
- **`c_devcheck_thin` and `c_smoke`.** These are guards of the registered test path: thin streams and synthetic test
  labels.
- **The past-only-pool and other-bet-cap arms.** They are sensitivities of the frozen score. One sensitivity at a
  time.
- **The lifecycle figures.** They show the frozen score. The LR arm appears as a line in the result text, and in a
  figure only if the text rule fires.
- **F4b (novelty).** It reads the frozen-score B runs.

Reuse of cached work:
- few_labels org and epita: the learned arms' predictions are cached.
- test_column_lr: cached test predictions; certificates as in the registered run.

## 10. Reruns with the likelihood-ratio chain (results; sections 1-9 above are unchanged except wording-only edits on 2026-12-05: internal journal pointers and reviewer references made neutral, effort / run-time estimates removed; commits 9264068, 8ea21b6; no design content changed)

Every rerun of the organization protocol, stage-2 table, F3, TYPOLOGY and auto_close asserted, or was checked, that
the numbers it shares with its committed result are unchanged. LIFECYCLE asserted that the frozen score files are
unchanged. The frozen arm of run (i) is read from the committed run files, and that of run (ii) was re-run with the
current code. What was added:
- the likelihood-ratio rows;
- a predicted-class-share field on every row;
- best_rule, which now names the likelihood-ratio chain.

The stage-2 organization row's rule columns were switched by design, and the old values are kept in
`counting_chain_*`.

### Organization protocol (`src.org_protocol`, three fold draws)

The likelihood-ratio chain's alpha and macro-F1 reproduce `comparator.json` in every draw.

Where the gain comes from (read post hoc; no ablation):
- The likelihood-ratio chain calls TruePositive more often. The predicted TruePositive share moves 9.4 -> 15.6%,
  11.7 -> 16.2% and 13.4 -> 17.6% (draws 0 / 1 / 2). The true share is 20.6%: both chains under-call TruePositive, the
  likelihood-ratio chain less so.
- TruePositive F1 moves 0.25 -> 0.30, 0.35 -> 0.38 and 0.31 -> 0.40. In draws 0 and 1 the chain trades precision for
  recall (TruePositive precision 0.40 -> 0.35 and 0.49 -> 0.43).
- BenignPositive and FalsePositive F1 move by at most 0.01 in draws 0 and 2. In draw 1 BenignPositive F1 drops 0.021,
  which offsets most of the TruePositive gain (net +0.002).
- Part of the gain (+0.024 / +0.002 / +0.030) is concentrated in draws 0 and 2. Removing the three largest gainers and
  losers leaves +0.014 [0.006, 0.022] / +0.003 [-0.004, 0.011] / +0.011 [0.002, 0.019]. These are chosen on the same
  data, so the intervals are descriptive.
- The largest gainers are mostly nearly all-TruePositive organizations (OrgId 62, 66, 121, 243; 95.6-99.6%
  TruePositive), plus OrgId 124 in draw 0 (0.7% TruePositive).
- The largest losers are near-zero-TruePositive organizations: OrgId 48 (0.4%) in draws 1 and 2, and 246, 18, 175.
  OrgId 62 itself is a loser in draw 1.
- Removing OrgId 62 alone lowers the gain by 0.010 of 0.024 in draw 0 and by 0.018 of 0.030 in draw 2. These are
  leave-one-organization-out differences and are not additive.

Ranking (post hoc):
- LightGBM base+memory's TP-AUC exceeds the likelihood-ratio chain at its log-loss alpha by +0.087 / +0.083 / +0.076.
  The org-cluster intervals are above 0 in all three draws: [0.036, 0.148], [0.035, 0.122], [0.029, 0.113].
- At the chain's F1-chosen alpha the gaps are +0.092 / +0.075 / +0.068 (no interval computed).
- At the log-loss alphas the two chains rank alike: -0.007 / -0.0003 / -0.002, all intervals include 0.
- At the F1-chosen alphas the likelihood-ratio chain is lower in draw 0 (-0.015 [-0.032, -0.001]; the deficit cited
  in section 9.3) and not lower in draws 1 and 2 (+0.011, +0.002).

Stage-2 table, organization row: the rule is now the likelihood-ratio chain.
- Rule macro-F1: 0.541, was 0.522.
- Model minus rule: +0.017, was +0.036.
- The intervals include 0 in every draw, as they did against the counting chain. The counting chain is kept in
  separate columns.

### F3 (section 9.2)

`few_labels org`, pooled macro-F1 at k = 0 / 5 / 10 / 25:

| rule | k = 0 | k = 5 | k = 10 | k = 25 |
|---|---|---|---|---|
| LR chain + k | 0.526 | 0.796 | 0.818 | 0.841 |
| org-free chain + k | 0.500 | 0.798 | 0.820 | 0.843 |

Both expectations held:
- At k = 0 the likelihood-ratio rule is higher: +0.026 [0.002, 0.054]. The organization-protocol subsection above
  gives the mechanism: more TruePositive calls.
- At k >= 5 the two rules are within 0.01: -0.0020 / -0.0021 / -0.0018 at k = 5 / 10 / 25.

At k = 10 and 25 the likelihood-ratio rule is slightly but consistently lower: the intervals exclude 0 (-0.0021
[-0.0044, -0.0002] and -0.0018 [-0.0034, -0.0006]; the test column gives the same). The small size fits the
expectation of section 9.2 that the organization's own labels dominate. The cause of the remaining drop was not
read.

Text rule, k = 10: lgbm episodic + org - LR chain + k is +0.0035 [-0.0115, +0.0187], against +0.0013 versus the
counting chain. The shift (+0.0022) is below 0.01 and the interval stays inside +-0.03, so the F3 primary reading holds against
the likelihood-ratio chain (development). At k = 5 the pair still excludes 0: +0.0175 [0.0023, 0.0364].

EpiTA protocol (descriptive): +0.086 at k = 0, and within 0.003 at k >= 5.

Test column (post hoc secondary, `results/few_labels_org_test_lr.json`):
- The run asserted that every number of the registered `few_labels_org_test.json` is reproduced
  (`same_as_committed`; only the run time differs), and the registered file was not rewritten.
- The rule and alpha come from development; nothing is selected on this file.
- LR chain + k: 0.528 / 0.796 / 0.818 / 0.840.
- The k = 10 primary pair against it: +0.0036 [-0.0126, +0.0202] (registered against the counting chain: +0.0012
  [-0.0149, +0.0182]).
- At k = 5 the test interval includes 0 against either comparator: +0.0169 [-0.0005, 0.0376] against the
  likelihood-ratio rule, and +0.015 [-0.002, 0.035] registered against the counting chain. That the k = 5 interval
  excludes 0 is a development reading only.

### LIFECYCLE (section 9.3; development, the frozen score unchanged)

Run (i), alpha 1%, >= 300 band, frozen score vs "LR chain + k":
- switched on: 119 vs 122 (Jaccard 0.94);
- median labels to switch-on: 614 vs 617;
- TP share among closed: 0.144% [0.048, 0.328] vs 0.138% [0.043, 0.323];
- organizations over alpha (Holm): 2 vs 2;
- worst organization (OrgId 85): 50% vs 52% of the closed TPs;
- closed share after switch-on: 95.9% vs 95.8%;
- missed TPs per 1,000 incidents: 0.44 vs 0.42;
- pooled TP-AUC of the open-loop score: 0.979 vs 0.978.

The frozen arm is read from the committed run files, not re-simulated, and its readouts equal `results/lifecycle.json`.
The run asserted two things: with no own label, the LR arm's score equals `proba__LR_chain` (five folds), and the
frozen `open_fold*.npz` files are unchanged.

All four conditions of the text rule hold, so C1 holds with the likelihood-ratio chain as the score's organization-
free part.

At alpha 5% (no text rule was fixed):
- switched on: 260 vs 260 (Jaccard 0.98);
- TP share among closed: 0.55% [0.35, 0.78] vs 0.51% [0.33, 0.73];
- worst organization (OrgId 11): 19% vs 20% of the closed TPs.

Within-organization TP-AUC of the open-loop score, LR minus frozen: +0.001 [-0.001, +0.004] (org-cluster paired).

Run (ii), the registered configuration on the development streams, alpha 1%. The frozen arm is
`lifecycle_c_devcheck.json`, re-run with the current code to get its per-organization table:
- Its main bands equal the previously committed file.
- That file predated the extended list of known development events (6 -> 9 organizations: + OrgId 33, 201, 220), so
  only the strata without those events changed.

All pairs below are frozen vs LR:
- iteration-1 closed loop: TP share among closed 0.191% vs 0.166%, missed TPs 295 vs 255. 29 of the 40 fewer missed
  TPs are OrgId 18, a known development event, where the LR score closes 1,300 fewer incidents.
- selected monitor: TP share among closed 0.129% vs 0.121%, missed TPs 175 vs 162.
  - OrgId 18 accounts for 11 of the 13: 21 -> 10 missed TPs, with 971 fewer closures.
  - OrgId 141 moves the other way: +5.
- selected minus iteration 1: -0.19 [-0.37, -0.06] vs -0.15 [-0.32, -0.04] missed TPs per 1,000 development
  incidents. The interval excludes 0 under both scores. The LR reduction is smaller because its iteration-1 baseline
  is lower.

The missed-TP share (missed TPs over TPs after switch-on) is not comparable across the two scores, because they switch
on different organizations on different days. In run (i) the denominator grows from 1,370 to 2,039:
- OrgId 38 (8,600 incidents, 45% TruePositive) switches on only under the LR score, on day 13. It closes 477
  incidents with no TP. Its 867 later TPs stay with the analysts and enter the denominator.
- OrgId 74 moves the other way: switch-on on day 14 instead of day 7, 187 fewer post-switch TPs, 354 fewer closures,
  and no closed TP under either score.

So the share falls from 16.2% to 10.3% while missed TPs barely change (222 vs 211). Without OrgId 38 the LR share
would be 18.0%. For the selected monitor the shares are 12.8% vs 8.0%. Compare missed TPs as counts or per 1,000
incidents.

### TYPOLOGY and auto_close

TYPOLOGY (`R1_LR_chain`, the R0 rows marked "(LR chain)"): the organization-protocol concentration persists.
- The losing side reads as before: the chain gives single-grade organizations their own grade, and the model loses.
- On the gaining side, the likelihood-ratio chain's errors are no longer mostly BenignPositive. They also go to
  TruePositive and FalsePositive.

The dated note in section 6 of `docs/stage4_typology_design.md` states it.

auto_close, organization-protocol infeasibility row (`results/auto_close_prereg.json`): auto-closing for new
organizations stays almost impossible with the likelihood-ratio chain as the score.
- The most lenient certifiable closed share is 0 / 0 / 0.09 / 0.43% at alpha 0.1 / 0.5 / 1 / 5%. That makes it the
  most closable of the three scores: the counting chain is 0 / 0 / 0.07 / 0.24%, and LightGBM is 0 at every alpha
  pooled.
- With leave-one-fold-out calibration, the most lenient closed share is at most 1.04% (fold 0, alpha 5%).
- Its lowest 1% of P(TP) are still 9.9% TruePositive, against a base rate of 20.6% (counting chain 17.1%, LightGBM
  21.0%). Its lowest 10% are 16.5% TruePositive (counting chain 15.5%).

The regenerated file also carries two changes already known from the clean-clone rerun:
- per-day labels as dates;
- org_ci is dropped for single-organization Mondrian readouts, which are now flagged on the exact interval alone.
  This flips one flag, OrgId 24 (temporal train post, global threshold, realized 4.9%, exact 95% [3.1, 7.2]%), to
  significantly over alpha.
