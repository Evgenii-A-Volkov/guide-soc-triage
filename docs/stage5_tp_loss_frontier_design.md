# TP-loss frontier of the auto-closing policies, a TP-loss certificate as a baseline, and a cost model - design

Committed before the run of `src/frontier.py`. Development data only (train-proper out-of-fold re-draws); the
registered stage-3 test numbers already in `results/auto_close.json` are shown in a separate panel (no new test read).

Version 2: the observer's plan review of version 1 (RECONSIDER the note) is applied: operating points summarised over
closing draws (medians, p10-p90, share of draws closing) instead of means that count non-closing draws as (0, 0); the
test points in their own panel; expectations that held by construction replaced (per-draw curve excess, certification
slack, per-organization TP-loss tolerance); the item-4 tenant certificates added to the organization panel from their
results file; the FNR certificate's reduction and its Neyman-Pearson source stated; the cost model per draw with one
minute-free column.

Version 3: the observer's re-review (RECONSIDER, small edits) is applied: E4 scored against a binomial noise floor;
matched pairs from a dense beta grid on the log scale; scoring rules for E1-E4; the start rules stated per policy;
the TP counts corrected; the calibration-vs-evaluation TP loss recorded for E2's cause; the tenant-certificate points
labelled as the accounting arm; the cost ratio's meaning for precision policies stated.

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
