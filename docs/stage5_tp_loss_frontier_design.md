# TP-loss frontier of the auto-closing policies, a TP-loss certificate as a baseline, and a cost model - design

Committed before the run of `src/frontier.py`. Development data only (train-proper out-of-fold re-draws); the
registered stage-3 test numbers already in `results/auto_close.json` are shown in a separate panel (no new test read).

Version 2: an independent plan review of version 1 asked for changes to the note; they are applied: operating points
summarised over closing draws (medians, p10-p90, share of draws closing) instead of means that count non-closing draws
as (0, 0); the test points in their own panel; expectations that held by construction replaced (per-draw curve excess,
certification slack, per-organization TP-loss tolerance); the item-4 tenant certificates added to the organization panel
from their results file; the FNR certificate's reduction and its Neyman-Pearson source stated; the cost model per draw
with one minute-free column.

Version 3: a second independent review asked for small edits; they are applied: E4 scored against a binomial noise
floor; matched pairs from a dense beta grid on the log scale; scoring rules for E1-E4; the start rules stated per
policy; the TP counts corrected; the calibration-vs-evaluation TP loss recorded for E2's cause; the tenant-certificate
points labelled as the accounting arm; the cost ratio's meaning for precision policies stated.

## 1. Why

Every certificate so far controls the TP share among closed incidents (closure precision). A SOC reader asks the
other question first: how many true positives does auto-closing throw away for how much analyst time? The registered
stage-3 run closed 61.0 / 74.0 / 76.9% of incidents at alpha 0.1 / 0.5 / 1% and with them 0.26 / 1.94 / 3.60% of all
true positives (H5). This item puts the policies on one plane - share of incidents closed (x) against share of true
positives closed ("TP loss", the auto-closer's miss rate; y, log scale) - and adds the certificate that controls TP
loss directly. That certificate is a baseline, not a contribution: it is the Neyman-Pearson umbrella algorithm (Tong,
Feng and Li 2018, Science Advances 4:eaao1659, arXiv:1608.03109) on a grid, a special case of Learn-then-Test
(Angelopoulos et al. 2021, arXiv:2110.01052), and ATTEST (Kaggle, awasim) controls miss rates of prediction sets on
GUIDE. Industry reference level: AACT reports a false negative rate of 1.36% with 61% fewer alerts shown to analysts
over six months in a real SOC (Turcotte et al. 2025, arXiv:2505.09843; a different dataset and unit).

## 2. What runs

`python -m src.frontier` -> `results/frontier.json`; `python -m src.frontier figure` ->
`results/figures/stage5_frontier.png`.

Pool and draws: the `src.group_close` pool (train-proper OOF of tuned LightGBM base+memory, 636,397 incidents), its
split (calibration 70,711 = the calibration-slice size, labeled development 150,000, evaluation the rest), its 300
incident and 300 organization draws (`src.group_close.SEED`). At alpha 0.1 / 0.5 / 1% every `src.group_close` policy
must reproduce `results/group_close_redraws.json` (violation rate and mean closed share; asserted).

Policies on the same draws:
- the eight `src.group_close` policies as stored: global dev and the five group policies (depth groups, depth groups
  pruned, size groups, deep only 5, deep only 50) use the stage-4 start rule (R0 of
  `docs/stage5_start_rule_preregistration.md`; this item is not a "later per-group certificate" in that note's sense);
  global s3 is the stage-3 rule (`src.auto_close.certify`, START_FACTOR start); the hard rule is the naive
  `src.auto_close.choose_k` with no guarantee (labelled so in the figure);
- **FNR baseline** (new): one threshold lambda with P(score <= lambda | TP) <= beta with probability >= 1 - delta
  (delta = 0.1). Grid: development-score quantiles at closed shares Q_STEP .. Q_MAX. At each grid point the null
  "TP loss > beta" is tested with k = calibration TPs at or below lambda among the n calibration TPs, p =
  P(Bin(n, beta) <= k). k grows along the grid, so p does too, and the fixed sequence reduces to "the largest grid
  point with p <= delta" (no multiplicity; the nulls are nested because the TP loss only grows along the grid). This
  is Learn-then-Test with binomial p-values and a fixed sequence; its order-statistic form is the Neyman-Pearson
  umbrella algorithm. Valid when the calibration TPs are exchangeable with the evaluated ones; checked on simulated
  data in `tests/test_frontier.py`. Q_MAX = 0.95 caps every certificate's closed share, not the evaluation-part
  oracles of the slack (harmless at these levels).
  Per draw it also records the calibration TP loss at the certified threshold (k / n_TP), for E2's cause.
- organization panel only, read from `results/tenant_certificate.json` (seen tenants, N_CAL 70,711, alpha 0.5 / 1%;
  item 4's reproduction check shows these are the same organization draws): T-tol and conformal selection, plotted
  as the mean over closing draws of the accounting arm (closed share and TP loss as stored there), no bars, with the
  share of draws closing.
- Not on the plane: the chain and lookup scores (no train-proper OOF chain score is saved in the pool's order; the
  memory rule is on the plane as "hard rule").

Levels: precision alpha in {0.1, 0.25, 0.5, 1, 2, 5}%; FNR beta in {0.25, 0.5, 1, 2, 5, 10}% (the report levels).
A dense FNR grid of 25 log-spaced betas from 0.1% to 20% is run on the same draws for the matched pairs only.

**Operating curve of the score on the evaluation part** (a reference, label-based): per draw, the realized closed
share and TP loss of every threshold of the score on that draw's evaluation part. Every single threshold of this
score lies on it by definition.

Per policy, level and draw kind (`results/frontier.json`):
- share of draws closing; among closing draws: median and p10 / p90 of closed share and of TP loss, mean TP share
  among closed; the means over all draws (non-closing = 0) are kept for reference only;
- violation rate of the policy's own target (precision: TP share among closed > alpha; FNR: TP loss > beta), over all
  draws and among closing draws;
- **curve excess** (group policies, hard rule; global s3 as a sanity check, expected about 0): per closing draw, the
  policy's TP loss minus the same draw's curve TP loss at the policy's realized closed count; median and p10 / p90;
- **certification slack** (global s3 and FNR): per draw, the closed share of the evaluation part's own best threshold
  for the target (precision: the largest closed share whose TP share among closed is <= alpha; FNR: the largest
  closed share whose TP loss is <= beta) minus the certified closed share; median and p10 / p90 over all draws and
  over closing draws;
- **per-organization TP-loss tolerance** (global s3 and FNR): per closing draw, the share of evaluation
  organizations with at least 20 TPs whose own TP loss exceeds beta (FNR at its beta; global s3 at the matched beta,
  below), and its **noise floor**: the mean over the same organizations of P(Bin(n_TP,o, L) > floor(beta n_TP,o)),
  L = that draw's pooled TP loss (the share expected if every organization lost TPs at the pooled rate; the pattern
  of `src.tenant_certificate.noise_floor`). Reported: observed, floor and their difference per draw.

Matched pairs (fixed now): for each alpha, the beta of the dense grid whose median TP loss among closing incident
draws is nearest to global s3's on the log scale (|log ratio|); the distance is recorded. Slack and tolerance are
compared on these pairs; organization draws use the same pairs.

## 3. Cost model (sensitivity grid, not a fact)

For the policies in the figure (global s3, depth groups, hard rule, FNR baseline), per level and draw kind, over
closing draws:
- incidents auto-closed per 1,000 and true positives auto-closed ("missed") per 1,000, both computed per draw
  (tp_closed / n of that draw), median;
- **incidents auto-closed per missed TP** (ratio of the sums over closing draws), the minute-free column. For the
  precision certificates it is 1 / (realized TP share among closed), about 1 / alpha by design (about 107 at alpha
  1%): no new information there; the new information is the FNR rows and the missed-per-1,000 column;
- analyst hours saved per missed TP = that ratio x m / 60, for m = 5, 10, 20 minutes per incident review (an assumed
  grid; no measured review time exists for GUIDE). Break-even: the policy pays off if one missed TP costs less than
  that many analyst hours.
Caption caveats: "missed" is measured against analyst grades and the review arm is treated as perfect (the analysts'
own miss rate is unknown), which overstates the harm; GUIDE gives no severity, so every TP counts the same.

## 4. Expectations (written before the run; scored after, not tests)

Checks (not expectations): the reproduction assert; global s3's and global dev's curve excess is 0 by construction
(single thresholds; `s <= t` closes the whole tie block); FNR violation rate <= delta under incident draws (pool TP
share about 0.206: about 14,550 calibration TPs and about 85,600 evaluation TPs per draw).

Expectations and their scoring rules:
- E1. Group policies and the hard rule: at equal closed share their TP loss is no lower than the curve. Scored:
  median curve excess >= 0 under incident draws for every group policy and the hard rule at every alpha with at least
  30 closing draws. Falsifiable: per-group thresholds amount to a different ranking and can land below the global
  curve when the score is miscalibrated across groups (`results/group_close_design.json`).
- E2. FNR baseline under organization draws: violation rate above delta + 2 SE (> 0.135 at 300 draws) at every
  report beta <= 1%. Mechanism: TP loss does not depend on the organizations' TP shares (unlike precision), so it
  fails only where the score distribution within true positives differs by organization. Cause readout: per draw,
  evaluation minus calibration TP loss at the certified threshold (median, p10-p90), incident vs organization
  draws: binomial spread under incident draws; a wider or shifted spread under organization draws is the
  between-organization shift of TP scores (an alternative, a smaller effective calibration size from whole-organization
  clusters, is stated alongside).
- E3. Certification slack: at every matched pair, the FNR baseline's median slack over all draws (a non-closing draw
  is lost room) is smaller than global s3's (TP loss is certified from about 14,550 calibration TPs; precision at
  small alpha rests on the few TPs in the closed set). The median over closing draws is reported too.
- E4. Per-organization TP-loss tolerance under organization draws: at every matched pair, the observed share of
  organizations (>= 20 TPs) over beta exceeds its noise floor in at least 80% of closing draws, for both
  certificates (TP loss, like precision, holds on average, not per tenant, beyond binomial noise).

## 5. How the results are used

Fig 5: two development panels (incident draws; organization draws with T-tol and conformal selection), showing global
s3, depth groups, hard rule, the FNR baseline and the operating curve; points = medians over closing draws with p10-p90
bars, labelled with the share of draws closing; log y axis. A third panel / table holds the registered stage-3 test
points, with the caption "different score (full-train blind model), data (official calibration slice and test) and
grid start; the development curve does not apply". Plotted TP losses of 0 are drawn as hollow markers at the axis
floor (0.01%), stated in the caption. The cost table for the figure's policies, with a level-kind column (alpha or
beta). H5 keeps its numbers; the
report adds one sentence placing them next to the FNR baseline and AACT's level, and one on per-tenant TP loss.

## 6. Test use

None. The registered stage-3 points are read from `results/auto_close.json` (ledger row 9); item 6 is added to the
ledger's "Not test uses" paragraph.

## 7. Results (development only; `results/frontier.json`; no test read; adopted after the claim check)

Checks. `results/group_close_redraws.json` is reproduced at alpha 0.1 / 0.5 / 1% (assert). Global s3 and global dev
have curve excess 0 in every closing draw, as constructed. Under incident draws the FNR baseline violates beta in 0.12
/ 0.11 / 0.08 / 0.093 / 0.047 / 0.023 of draws at beta 0.25 / 0.5 / 1 / 2 / 5 / 10%. All are within delta + 2 SE
(0.135), but the two strictest are above delta, and so are six of the eight dense-grid betas below 0.5% (0.11-0.13).
Reading, not checked by a run: the certificate bounds the threshold's TP loss in the population, while the check counts
the realized loss on about 85,600 evaluation TPs. That sampling noise lifts the expected realized violation of an exact
test from 0.10 to about 0.12 (variance ratio n_cal / n_eval about 0.17). The coarse grid (0.25% of incidents per step,
up to about 2 calibration SEs at beta 10%) makes the certificate conservative at large beta.

Matched pairs (alpha -> beta, |log ratio|): 0.1 -> 0.19% (0.042), 0.25 -> 0.73% (0.019), 0.5 -> 1.76% (0.059), 1 ->
3.42% (0.050), 2 -> 8.27% (0.092), 5 -> 20.0% (0.004, the end of the dense grid).

E1 (group policies and the hard rule at or above the score's curve): wrong at alpha 0.1%. There, depth groups, depth
groups pruned and deep only 50 lie below the curve in more than 90% of closing draws (median excess -0.011 / -0.014 /
-0.014 percentage points of all TPs, about 9 fewer TPs per draw at the same closed count). In the other 33 of 36 cells
the excess is at or above 0 and grows with alpha: depth groups +0.15 / +0.68 / +1.56 / +3.0 / +7.5 points at alpha
0.25-5%, deep only 50 +13.3 points at 5%, hard rule +0.04 to +1.36 points at every alpha. At the strictest level the
per-depth thresholds rank the lowest-score tail slightly better than the global score. This is the mechanism the
falsification clause named, but the cause is unread. Ties are ruled out: the tie block near the operating point is 43
incidents.

E2 (FNR baseline fails under organization draws): right. Violation is 0.48 / 0.46 / 0.46 at beta 0.25 / 0.5 / 1% and
0.44-0.49 at every level, against delta 0.1. The baseline closes in every draw. At beta 1% its TP loss has median 0.95%
and p90 1.92%. Evaluation minus calibration TP loss at the certified threshold:
- incident draws: median about 0, p10-p90 [-0.11, +0.11] points at beta 1%, the binomial spread of the two parts;
- organization draws: median +0.08 points, p10-p90 [-0.51, +1.03], 4.4 / 5.4 / 7.1 times wider at beta 0.25 / 0.5 / 1%.

The calibration organizations' TP scores do not represent the evaluated organizations'. A "smaller effective
calibration size" is the same fact in other units, not a separate cause.

E3 (FNR slack below global s3's): right under incident draws at all six pairs (median slack over all draws 0.049 vs
0.082 at the alpha 0.1% pair, 0.015 vs 0.020, 0.0038 vs 0.0087, then 0.0057 vs 0.0063, 0.0028 vs 0.0034, 0.0025 vs
0.0027). Clear only at alpha <= 0.5%; at 1-5% the gap (<= 0.07 points of incidents) is within the pairing tolerance.
Under organization draws global s3's slack is dominated by the 41-61% of draws in which it closes nothing. Among
closing draws its median slack is negative at every pair, meaning it over-closes.

E4 (organizations over beta above the binomial noise floor): wrong. At pairs up to alpha 1% the observed share is below
the floor in most closing draws (organization draws, 1% pair: global s3 0.345 vs 0.590, 10% of draws above; FNR 0.290
vs 0.477, 21%). It is above the floor in about half of the draws only at the 2% and 5% pairs. Incident draws show the
same pattern (0% of draws above up to the 1% pair, 82-87% at the 5% pair). So it is not an organization-shift effect. At
small loss an organization with 20 TPs is "over beta" after one lost TP, so the floor is mostly the chance of losing at
least one TP. Below the floor means more organizations lose none than a uniform rate predicts. That is consistent with
TP losses concentrated in fewer organizations, but it is not measured. The share of organizations over beta is
therefore not a harm-beyond-noise measure here. What it does show: at the 1% pair, 24-35% of organizations with at
least 20 evaluation TPs lose more than beta of their TPs while the pooled loss sits near beta.

Frontier (Fig 5). Global s3 and the FNR baseline are single thresholds of one score, so they lie on the same operating
curve. The FNR baseline is a different control target (share of TPs lost instead of TP share among closed), not a
better frontier. Depth groups lie above the curve except at alpha 0.1% (E1). The hard rule lies above it at every
alpha; from alpha 1% its k rule saturates at 55.9% closed / 1.77% TP loss, and at alpha 0.1-0.5% it violates its
precision level in 24-38% of incident draws (it has no guarantee). Under organization draws every policy spreads widely
(global s3 at alpha 1%: TP loss p10-p90 2.3-6.2%, closing in 52% of draws). T-tol at alpha 0.5 / 1% closes 45.7 /
50.9% of incidents with TP loss 0.24 / 0.36%, as means over the 34 / 39% of draws in which it closes. Conformal
selection closes 66.0 / 70.3% with TP loss 1.88 / 3.61% in every draw.

Cost (incident draws, medians over closing draws; a sensitivity grid, not a measured cost). Global s3 at alpha 1%
auto-closes 738 of 1,000 incidents and with them 6.9 true positives: 108 closures per missed TP, which is 1 / realized
precision by design. The FNR baseline at beta 1% closes 642 and misses 1.8: 355 per missed TP. At 5 / 10 / 20 minutes
per review that is 9 / 18 / 36 and 30 / 59 / 118 analyst hours saved per missed TP. The averages hide the margin (post
hoc, from the medians): moving global s3 from alpha 0.5% to 1% closes 49 more incidents per 1,000 for 3.8 more missed
TPs, about 13 closures (about 2 analyst hours at 10 minutes) per extra missed TP; from 1% to 2% it is about 6. Caveats:
"missed" means graded TP by GUIDE's analysts, and the review arm is treated as perfect (the analysts' own miss rate is
unknown), which overstates the harm. GUIDE has no severity, so every TP counts the same. No review time is measured for
GUIDE. These are development (train-proper out-of-fold) numbers; under organization draws global s3 at alpha 1% closes
in only 52% of draws, at 81 closures per missed TP.

H5 context. At a TP loss of the order of AACT's reported 1.36% false-negative rate (61% fewer alerts shown, a real SOC,
alerts rather than incidents; Turcotte et al. 2025), the development curve closes about 67-69% of incidents (FNR
baseline at beta 1.41 / 1.76%: TP loss 1.27 / 1.60%, closed 67.5 / 69.4%). The registered test run at alpha 0.5% closed
74.0% with TP loss 1.94%. These are different data, units and review processes: a scale reference, not a comparison.

**Fig 5 caption.** Incidents auto-closed (x) against true positives auto-closed (TP loss, y, log scale). Development
data only: out-of-fold scores of the tuned LightGBM base+memory model, 636,397 incidents, 300 re-draws (calibration
70,711 / development 150,000 / evaluation the rest). Left: incidents drawn at random. Middle: whole organizations
drawn. Points are medians over draws that close anything (x and y medians taken separately), with p10-p90 bars.
Precision levels alpha 0.1-5% for global s3, depth groups and the hard rule (no guarantee; saturates from alpha 1%);
TP-loss levels beta 0.25-10% for the FNR baseline (delta 0.1). Percent labels show the share of draws in which global
s3 closes anything, when below 90%; other policies' shares are in the results file (depth groups closes in 64-86% of
organization draws at alpha 0.1-1%). Dashed line: the score's operating curve on the evaluation part (median over
draws); single-threshold policies lie on it by construction; zero TP losses are drawn at 0.01% (the flat start of the
curve). Middle panel: T-tol and conformal selection (alpha 0.5 / 1%, means over closing draws, no bars). Right:
registered stage-3 test run, 61.0 / 74.0 / 76.9% closed with TP loss 0.26 / 1.94 / 3.60% at alpha 0.1 / 0.5 / 1%;
different score, data and grid start, and the development curve does not apply.

The figure's layout was redrawn after the run (fewer labels, legend below the panels, the test panel's points labelled
with their values); its data are unchanged.

## 8. Post hoc cause readouts (rules written before computing; `python -m src.frontier cause`)

`results/frontier_cause.json`; development data only.
1. **E1 at alpha 0.1%.** The first 50 incident draws of the stored sequence: per depth group, closed incidents and TPs
   under the depth-groups policy and under the global threshold that closes the same number of evaluation incidents.
   Reading: "per-depth thresholds move closures away from groups whose lowest scores hold TPs" if at least 70% of the
   TP saving (global minus depth TPs among closed, summed over draws) comes from groups where the depth policy closes
   fewer incidents than the matched global threshold; otherwise unread.
2. **E4 direction.** On the whole pool, at the threshold whose pooled TP loss equals the 1% pair's beta (3.42%): per
   organization with at least 20 TPs, TPs lost vs n_o L. Reported: Pearson chi-square / df of lost vs n_o L, the share
   of organizations losing no TP vs the mean of (1 - L)^n_o, and the Spearman correlation of the loss rate with n_o.
   Reading: "over-dispersion" if chi-square / df >= 2 and the zero-loss share exceeds its expectation; "size-correlated
   loss" if |Spearman| >= 0.3; both can hold; otherwise unread.
3. **FNR incident violation 0.12.** Simulation, 2,000 draws: TP scores uniform (TP loss at lambda = lambda), 14,559
   calibration and 85,590 evaluation TPs, grid step 0.0001 in TP loss, beta 0.25%, delta 0.1, the same certificate
   code. Reported: realized violation (evaluation TP loss > beta) and population violation (lambda > beta). Reading:
   "explained by evaluation sampling" if the population violation is <= 0.10 + 2 SE and the realized violation within
   0.02 of 0.12; otherwise the certificate code is checked for a bug.
4. **E3 at alpha 1-5%.** Per incident draw, the paired difference (FNR slack - global s3 slack) at each matched pair.
   Reported: median, share of draws with the FNR slack smaller, sign-test p. Reading: "smaller beyond draw noise" at a
   pair if that share is >= 0.6 and p < 0.05; otherwise "not distinguishable" at that pair.

## 9. Cause readouts (post hoc; rules in section 8, committed before computing; `results/frontier_cause.json`; adopted after the claim check)

These answer the "cause unread" (E1), "not measured" (E4), "Reading, not checked by a run" (FNR violation) and "within
the pairing tolerance" (E3) clauses of section 7; the corrections to section 7 are listed at the end (section 7 itself
is left as written).

1. **E1 at alpha 0.1% (rule met).** In the closing draws among the first 50 incident draws, the depth-groups policy
   closes only in the 50+ group; no 0, 1-4 or 5-49 group is certified at this level. The global threshold that closes
   the same number of evaluation incidents closes 200,679 incidents in those three groups, holding 1,037 TPs (0.52%).
   Of these TPs, 1,001 are in the 5-49 group (0.58% of its 171,830 closures). The depth policy instead closes as many
   further 50+ incidents, holding 587 TPs (0.29%). Net: 450 fewer TPs closed, about 9 per draw, the excess of section
   7. The gain at the strictest level comes from leaving the 5-49 group unclosed, whose lowest scores hold about twice
   the TP rate of the deep incidents closed instead. It is a group exclusion, not a better ranking within groups; deep
   only 50 shows the same excess (-0.014 points). Why the score under-ranks TPs of the 5-49 group at its lowest scores
   is unread.
2. **E4 (reading: over-dispersion).** On the whole pool at the threshold with pooled TP loss 3.42% (the alpha 1% pair),
   over the 591 organizations with at least 20 TPs: 48.7% lose no TP, against 18.2% expected if every organization
   lost TPs at the pooled rate. Pearson chi-square / df of TPs lost against n_o L is 83.1 (about 1 expected), and the
   loss rate does not depend on the organization's TP count (Spearman -0.04). The below-floor shares of section 7
   therefore come from TP losses concentrated in fewer organizations, not from small or large organizations as a class.
   This is read at one pair on the pool, not per draw. It does not separate a between-organization shift of TP scores
   (the E2 cause) from clustered, near-repeated incidents within an organization.
3. **FNR violation 0.12 at beta 0.25% under incident draws (rule not met).** The simulation gave population violation
   0.068 and realized 0.0975 (uniform TP scores, 14,559 calibration and 85,590 evaluation TPs, TP-loss grid step 0.0001,
   2,000 draws). The realized value is not within 0.02 of 0.12, so, per the rule, the certificate code was checked. No
   bug was found. The simulation repeats `certify_fnr`'s steps and matches the exact expectation of its own design
   (population 0.059, realized 0.090; seeds 2-4: 0.054-0.061 / 0.084-0.092), and `tests/test_frontier.py` confirms
   population validity on independent synthetic data. Beyond the rule (added after it was not met; `python -m
   src.frontier cause_fnr_exact`): the rule's 0.12 came from section 7's normal approximation, which ignores the
   binomial's discreteness, and the simulated grid is about three times coarser in TP loss than the real one at this
   beta (0.0001 vs about 0.00003 per 0.25% step) with a point exactly at beta. For a continuous grid the exact
   expectation (population 0.091, realized 0.109) puts the observed 36 of 300 draws within one binomial SE (0.018). The
   evaluation-minus-calibration TP loss at the certified threshold (p10-p90 [-0.04, +0.07] points) has the width an
   exact certificate produces. The dense-grid betas below 0.5% (0.07-0.13) use the same draws and are not independent
   evidence. Reading: consistent with evaluation sampling noise on a valid certificate.
4. **E3, paired over 300 incident draws (sign test).** The FNR slack is smaller in 0.94 / 0.81 / 0.87 / 0.86 of draws
   at the 0.1 / 0.25 / 0.5 / 2% pairs (p < 0.0001): smaller beyond draw noise. At the 1% pair it is smaller in 0.593
   (p 0.001), the same direction but below the rule's 0.6 bar. At the 5% pair (beta 20%, the end of the dense grid) it
   is smaller in only 0.427 (p 0.013, median paired difference +0.06 points): E3 is wrong there. At 1-5% the median
   paired differences are at most 0.06 points of incidents (0.6 per 1,000) either way, practically equal. This fits
   E3's own mechanism: at large alpha the precision certificate rests on many TPs in the closed set. The cause of the
   reversal at 5% is unread.

Corrections to section 7 (to be used in the report instead of the section-7 sentences):
- E3: "right under incident draws at all six pairs" -> "right at the 0.1-0.5% and 2% pairs by the paired readout
  (9.4), same direction below the rule's bar at 1%, wrong at 5%".
- FNR check reading: "from 0.10 to about 0.12" -> "from 0.091 to about 0.109" (9.3).
- E1: "per-depth thresholds rank the lowest-score tail slightly better than the global score ... cause is unread" ->
  see 9.1 (a group exclusion of the 5-49 group).
- E4: "but it is not measured" -> "(9.2)".
