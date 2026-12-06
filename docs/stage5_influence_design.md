# Leave-organizations-out robustness of the headline statistics - design

Committed before the run of `src/influence.py`. Development, CV and re-draw data first (`python -m src.influence
dev`); the post hoc recomputations that read official-test labels (section 6, ledger rows 20-22, added to
`docs/test_set_use.md` in the same commit as this note) run afterwards, as a separate command (`python -m
src.influence test`), once the development results are written.

Version 2: the observer's plan review of version 1 (CONTINUE with required changes) is applied: two breakdown counts
per statistic, an equivalence criterion for the tie, d = 1 / 3 added to the label-delay statistic, the stage-3 pool
re-draws added as B2 (H5's own source) next to the stage-4 development re-draws (B1), paired draws and size-matched
random controls in family B, the conditional violation rate, C4's criterion at 0.5% corrected, family C restated as
an evaluation-side drop, the LOTO statistic replaced by the held-out minus seen contrast, known results marked.

## 1. Why

GUIDE has 5,719 organizations (5,232 in train-proper), but a few of them carry a large share of some effects: one
organization accounts for the 0.5% excess of the stage-3 test run, two organizations carry 61 of the 73 extra closed
TPs of the closed loop at alpha 1%, and organization 85 accounts for 45 of the 67 misses of the selected monitor in
the registered lifecycle test. A reader can ask of every headline: does it hold without the few organizations that
contribute most to it? Earlier readouts removed organizations picked after their outcome was seen (18 / 24 / 62 / 85
/ 88). This note fixes the rule before any number is computed.

The question follows Broderick, Giordano and Meager (2020, arXiv:2011.14999): how much of the data has to be dropped
to change a conclusion. They rank units with a linear (influence-function) approximation and confirm by refitting.
Here the unit is a whole organization and every removal is recomputed exactly; the set is built greedily. For
statistics that are a ratio of sums over organizations (linear-fractional in the removed set), the most influential
set of a given size can be found exactly with Dinkelbach's method (Konrad and Kuschnig 2026, arXiv:2606.05919); for
those statistics the exact set is computed as a check of the greedy one.

## 2. The drop rule (one rule for every statistic)

For a statistic S over organizations, with a claim that names a direction ("S > c", "S <= c", "the interval lies
inside [-m, m]"):

1. **Leave-one-organization-out (jackknife).** For every organization o in the statistic's scope (n organizations,
   stated per statistic), S(-o) is recomputed exactly without o's incidents. The influence of o is how much its
   removal moves S toward breaking the claim (for "S > c": S - S(-o); for "S < c": S(-o) - S). Reported: the jackknife
   standard error sqrt((n - 1) / n * sum (S(-o) - mean S(-.))^2), the largest influence, and the share of |S - c|
   removed by the top 1 / 5 organizations.
2. **Greedy path.** Remove the organization with the largest influence (ties: the lowest OrgId), recompute every
   remaining S(-o), repeat, up to K_MAX = min(25, floor(0.05 n)) removals. Recorded at every step k: S, the claim's
   interval (where the claim has one), the removed organization with its incident count and largest-grade share
   (purity), and the cumulative shares of organizations and of incidents removed.
3. **Two breakdown counts** (Broderick et al. report sign change, loss of significance and significant opposite sign
   separately): (a) the first step at which the point estimate crosses c; (b) the first step at which the claim's
   interval criterion fails (section 3). Each is reported with the share of organizations and of incidents removed
   by then, or as "> K_MAX".
4. **Two-sided claims** (an equivalence) get one path per side, and the largest |S| reached on each path is reported.
5. **Exact check** for linear-fractional statistics (A5, C2-C4): the most influential set of each size k on the path,
   by Dinkelbach's method; reported: S at the exact set, and whether it equals the greedy set.

Reading.
- The path is greedy on the point estimate, not on the interval bound: for interval criteria the count (b) is the
  first failure along a path built for (a). A constructed set is one breaking set, not the smallest: both counts are
  upper bounds on the smallest number of organizations whose removal breaks the claim, and "> K_MAX" does not prove
  that no other set of K_MAX organizations breaks it (weaker still for interval criteria).
- Intervals along the path are computed after an outcome-driven removal: descriptive, not a valid test.
- A small breakdown count says that few organizations drive the result, which happens when the per-organization
  signal-to-noise ratio is low; it does not say the result is false, and it does not shrink as more organizations are
  added (Broderick et al.).
- Every family except B is an **evaluation-side drop**: the removed organizations leave the scored set only. Models,
  memory, cross-organization levels, development grids and certified thresholds stay as they were built with those
  organizations present, so the drop understates an organization's influence through training and through the other
  organizations' memory (in the lifecycle, `src.lifecycle.fold_grids` and the org-free chain levels use the other
  folds' labels). Family B re-certifies without them; it is still not a refit of the score.

## 3. Statistics, data and criteria

Intervals: organization-cluster bootstrap as in each headline's source (same function, seed and number of
re-samples, so step 0 reproduces the published interval; asserted where the source value is stored). The results
file names n per statistic.

### A. Saved predictions (evaluation-side, no refit)

| id | headline | statistic (source) | criterion (b) | sides |
|---|---|---|---|---|
| A1 | H1 | official CV OOF macro-F1, LightGBM base+memory minus base+keys (0.928 - 0.909; `data/processed/oof`) | org interval above 0 | one |
| A2 | H1 | counts-only learner (combiner, `data/processed/combiner/official.npy`) minus LightGBM base+memory, both with leave-one-fold-out class weights as in the source, official CV (+0.0003 [-0.0022, 0.0032], `stage2_summary.json`) | equivalence: org interval inside [-0.005, 0.005] (0.005 = the project's tie margin, `src.comparator.TIE_MARGIN`) | two |
| A3 | H2 | official CV, LightGBM base+memory minus the smoothed content + entity chain (+0.0053 [0.003, 0.0079], `stage2_table.csv`) | lower side: org interval above 0; upper side: point < 0.01 | two |
| A4 | H3 | temporal train post, margin(model - chain) at d minus margin at d = 0, for d = 1, 3, 7 (`stage2_table.csv` rows) | org interval not above 0 ("does not grow") | one (toward growth) |
| A5 | H4 | organization protocol, per-organization model minus LR chain averaged over the 3 draws (`src.tenant_readouts` inputs): (i) accuracy, (ii) macro-F1 (1,162 organizations with >= 50 incidents), (iii) within-organization TP-AUC (676) | org interval above 0 | one |
| A6 | H4 | organization protocol, pooled argmax macro-F1 model minus LR chain, mean of the 3 draws (+0.017) | point > 0 only (descriptive: the headline already calls this lead unresolved) | one |
| A7 | H9 | LOTO at alpha 5%, held-out T1566 and SuspiciousActivity: closed TPs of the group, held-out score minus seen score (`novelty_loto.json` `closed_tp_diff_held_out_minus_seen`, with its org interval); the group's closed share and TP loss reported along the path | org interval above 0 | one |

A1-A3 and A6: exact jackknife from per-organization joint confusion cells (truth x prediction a x prediction b);
intervals from `src.metrics.paired_bootstrap` on the remaining rows (A1-A3: 1,000 re-samples as `src.stage2_summary`;
A6 has no interval). A4: joint cells of the truth and four predictions (3^5); `paired_bootstrap` handles two
predictions only, so A4 uses the same Poisson organization re-sampling generalised to any cell statistic
(`src.influence.poisson_ci`, 1,000 re-samples, the seed of `src.metrics`); its step 0 has no published interval to
reproduce; a test checks that this function reproduces `paired_bootstrap` exactly for two predictions. H3's wording
quotes d = 0 and 7 only, while d = 3 is +0.0068 [0.0021, 0.0133] against +0.0034 at d = 0 (`stage2_table.csv`); A4
adds d = 1 and 3, and the H3 wording question is recorded for the report, outside this item. A5: per-organization
differences, interval = `src.tenant_readouts.paired_orgs` (2,000). A7: interval = `src.novelty.org_boot` (1,000,
seed 0) over all train-proper organizations.

### B. Re-draws with organizations removed from the pool (re-certified; paired draws)

| id | headline | statistic | criterion (b) |
|---|---|---|---|
| B1 | H5, "(development)" half: incident-level certificates under organization re-draws | violation rate of the stage-3 rule ("global s3") under the 300 organization re-draws of the `src.group_close` pool (train-proper OOF of tuned LightGBM base+memory), alpha 0.5% and 1% (0.280 / 0.353, `group_close_redraws.json`) | rate > 0.1 (nominal delta) with its exact binomial 95% interval above 0.1 |
| B2 | H5, "21-30% of 1,000 re-draws" | the same rule on the stage-3 official pool (calibration slice + official test, registered blind score, grid from the fixed development data), 1,000 organization re-draws, alpha 0.1 / 0.5 / 1% (0.256 / 0.304 / 0.206, `auto_close.json` `official_pool_redraws` model blind org_clustered) | as B1 |

B2 reads official-test labels (the pool contains the test incidents): post hoc, ledger row 22, run with the test
command.

Ranking (no greedy path: a path would need one full re-draw run per candidate). A declared proxy, label-based, fixed
before any re-draw and ranked separately for each alpha: t_a = B1: the global s3 threshold certified on incident draw
0 of `src.group_close.SEED` (the first incident draw of the stored run); B2: the registered stage-3 threshold
(`results/auto_close_registered.json`). Per organization, the excess e_o = sum over its pool incidents with score <=
t_a of (1{TP} - alpha). Removed sets: the top k = 1, 3, 5, 10, 25 organizations by e_o (nested).

Paired draws: the removal must not change the draws of the other organizations. The stored draw code permutes all
organization codes (`split_draw`, `redraw_validity`); the removed organizations' codes are deleted from each
permutation, and the stored codes and seed are kept, so every draw assigns the remaining organizations in the same
order. k = 0 reproduces the stored rates exactly (asserted). A test checks the pairing (k = 0 identical draws; for
k > 0 the remaining organizations keep their relative order).

Random control (size-matched): for each top-k set and seed (3 seeds), every removed organization is replaced by a
random organization from the 20 nearest in pool-incident rank that is not in the top-k set, so the control removes
about the same incident volume from other organizations.

Reported per configuration: violation rate (unconditional, closing nothing = no violation) with its exact interval,
violation rate among closing draws, share of draws closing, mean closed share, mean realized risk among closing
draws, incidents removed (count and share). The unconditional rate can rise when a cleaner pool certifies more often;
the conditional rate separates that.

### C. Saved per-organization tables and saved test closures (evaluation-side)

| id | headline | statistic (source) | criterion (b) |
|---|---|---|---|
| C1 | H6 (development) | closed minus open loop TP share among closed, eps 0, on the open run's switched-on organizations after switch-on (`src.lifecycle.matched`: +0.047 pts [0.002, 0.099] at 1%, 119 organizations; +0.236 [0.084, 0.480] at 5%, 399) | 1%: point > 0 (the headline says its interval touches 0); 5%: org interval above 0 |
| C2 | H7, development analogue (in-sample: the monitor was chosen on these streams) | selected monitor minus iteration 1, missed TPs per 1,000, primary pool, `lifecycle_c_devcheck_orgs.csv.gz` (`src.lifecycle.paired_missed`) | org interval below 0 |
| C3 | H7 (registered numbers, post hoc recomputation) | the same on `lifecycle_test_orgs.csv.gz` (-0.13 [-0.24, -0.05] at 1%, -0.88 [-1.33, -0.52] at 5%) | org interval below 0 |
| C4 | H5 (registered numbers, post hoc recomputation) | official test, registered blind score and frozen thresholds (`auto_close_registered.json`; counts asserted against `auto_close.json`): realized TP share among closed at 1% (0.967%) and 0.5% (0.541%) | 1%: point <= alpha ("within alpha on average"); 0.5%: exact incident-level 95% lower bound > alpha ("above alpha beyond incident-level noise"), the org interval reported alongside |

Scopes: C1 the matched organizations; C2 and C3 all organizations of the table; C4 the organizations with at least
one closed test incident. C1 rebuilds the per-organization counts of `matched` from the saved runs and its interval
with `matched`'s bootstrap; C2 and C3 use `paired_missed(..., exclude=removed)`; C4 uses `src.auto_close.evaluate`'s
exact interval and `ratio_ci`.

### Not recomputed

- H8 (switch-on coverage, 60 of 190): a count of organizations, each contributing at most one. Removing k
  organizations moves the share between (60 - k) / (190 - k) and 60 / (190 - k): 28.6-33.0% at k = 5, 26.3-33.3% at
  k = 10. Arithmetic, no data read.
- H1's learner range (0.917-0.928) and H4's "14 of 18 deciding organizations": descriptive, no direction to break.

## 4. Expectations (written before the run; scored after, not tests)

Known or near-certain from earlier records, not scored as predictions:
- C4 at 0.5%: without organization 24 the realized share is 0.50015% with exact interval [0.471, 0.530]%
  (`auto_close_posthoc.json` "official_without_org_24"), so criterion (b) fails at k = 1 if organization 24 is
  removed first, while the point stays above alpha.
- C1 at 1% (two organizations carry 61 of 73 extra closed TPs) and C3 at 1% (organization 85: 45 of 67 misses) were
  read before; both break within 1-2 steps.
- A7: the held-out minus seen contrast (+17,424 closed TPs) spreads over 1,649 organizations; near-certain to hold.
- B's random controls are size-matched, so they are not null by construction, but their direction is expected
  (little change).

Predictions:
- A1 holds to K_MAX on both counts.
- A2: the equivalence holds at least to k = 5 on both sides; the largest |S| on the paths stays below 0.01.
- A3 lower side: (b) breaks within 10 (its org interval [0.003, 0.0079] is about two SEs from 0); upper side holds.
- A4 holds to K_MAX at d = 1 and 7; d = 3 starts nearer its bound.
- A5 (i) accuracy and (iii) TP-AUC hold to K_MAX; (ii) macro-F1 (b) breaks within K_MAX. A6 (a) breaks within 10.
- B1 / B2: the violation rate falls as the top-excess organizations are removed, but stays above 0.1 at k = 5 at
  every alpha; the size-matched random removals stay within two binomial SEs of k = 0.
- C1 at 5%: (b) breaks within 5. C2: as C3.
- C3 at 5%: (b) holds at least to k = 3.
- C4 at 1%: holds to K_MAX.

## 5. How the results are used

Each headline gets one line in its report section, always with the share of organizations and of incidents removed:
"holds without the top k organizations (x% of organizations, y% of incidents; evaluation-side / re-certified)" or
"rests on n organizations (x%, y%)". A claim whose breakdown count is <= 3 is restated with that qualifier, never
dropped silently. No headline number changes. The report keeps the Broderick reading (few units drive it; not
false).

## 6. Test use

C3, C4 and B2 read official-test labels again, post hoc, from saved predictions and the registered run's saved
per-organization table; nothing is refit, the stage-3 thresholds are not re-certified for C4: ledger rows 20 (C4),
21 (C3) and 22 (B2), added with this note. They run only with `python -m src.influence test`, after the development
results are written.

## 7. What runs

`python -m src.influence dev` (A, B1, C1, C2) and then `python -m src.influence test` (B2, C3, C4) ->
`results/influence.json` (B runs its re-draws per removed set at Idle priority). Tests: `tests/test_influence.py`
(exact jackknife of macro-F1 equals direct recomputation; the generalised Poisson interval reproduces
`paired_bootstrap`; the greedy path breaks at a known k; Dinkelbach finds the exact set on a small brute-force
example; paired draws keep the remaining organizations' order).

## 8. Results and adopted wording (after the claim check; sections above unchanged)

Results: `results/influence.json` (development part: A, B1, C1, C2; post hoc test part: B2, C3, C4, ledger rows
20-22). Step 0 reproduces the source number in every statistic (asserted in code where the source value is stored).
Counts below are greedy upper bounds on the smallest breaking set ("not broken by the greedy top k"; other sets are
not excluded); intervals after removal are descriptive. A and C are evaluation-side drops; B re-certifies on
proxy-ranked nested sets of 1 / 3 / 5 / 10 / 25 organizations (the score is not refit).

Adopted wording per headline:
- **H1 memory:** The memory gain (+0.018 [0.011, 0.030]) is not broken by removing the 25 organizations that contribute
  most to it (greedy; 0.48% of organizations, 6.4% of incidents; evaluation-side), but it falls to +0.008 [0.007,
  0.010], and organization 24 alone carries a quarter of it.
- **H1 tie:** The counts-only learner's tie (+0.0003 [-0.0022, 0.0032]) stays within +-0.004 on both 25-organization
  greedy paths, but its interval leaves the +-0.005 tie margin after 8 removals (0.15% of organizations, 8.4% of
  incidents; evaluation-side), and removing 6-9 organizations moves the interval off 0 in either direction: the tie is
  a balance of organizations favouring each learner.
- **H2:** The cross-validation margin over the rule (+0.0053 [0.003, 0.008]) stays positive after the greedy top 25
  (+0.0015), and its interval reaches 0 after 21 (0.40% of organizations, 6.7% of incidents); on the opposite path it
  stays below 0.01 through 25 (0.0099; 16.5% of incidents) (evaluation-side).
- **H3 (replaces "does not grow"):** Growth of the margin over 0 days is not detected and not excluded: -0.0021
  [-0.0058, 0.0015] at 1 day, +0.0033 [-0.0010, 0.0087] at 3 days (margin +0.0068 [0.0021, 0.0133]), -0.0005 [-0.0082,
  0.0071] at 7 days (organization intervals, 3,048 organizations); removing 3 organizations makes the 3-day growth
  interval exclude 0 (0.10% of organizations, 6.8% of incidents; 12 at 7 days, 22 at 1 day; evaluation-side).
- **H4 per organization:** The per-organization leads over the LR chain rest on a few organizations: the accuracy
  interval reaches 0 after removing 16 of 1,162 organizations (1.4%; 1.2% of incidents) and the macro-F1 interval after
  9 (0.8%; 0.25%); the within-organization TP-AUC edge (+0.055 [0.043, 0.068]) is not broken by removing 25 of 676
  (3.7%; 3.3%), and it is +0.038 [0.027, 0.050] then (evaluation-side).
- **H4 pooled:** The pooled +0.017 lead rests on two organizations (18 and 48; 0.04% of organizations, 3.9% of
  incidents; organization 18 alone carries three quarters of it); without the greedy top 25 the LR chain leads by
  0.030 (evaluation-side).
- **H5 at 1%:** "Within alpha on average" (0.967%) rests on one organization: without organization 3 (all 7,887 of its test
  incidents closed, 1 TP among them; 3.4% of closed test incidents) the realized share is 1.0007% (post hoc, evaluation-side, thresholds not
  re-certified, ledger row 20; the average is within alpha by dilution from one large clean organization, section 9).
  The 1% share was never shown to be within alpha beyond noise (incident interval
  [0.928, 1.008]%).
- **H5 at 0.5%:** The excess beyond incident noise rests on organization 24 (0.7% of closed incidents): without it
  0.500% [0.471, 0.530]%; without organizations 24 and 11, 0.490% (post hoc, ledger row 20).
- **H5 re-draws:** Removing the organizations with the largest excess below the threshold and re-certifying leaves the
  violation rate above the nominal 10%: official pool 16-27% (lowest 15.8% [13.6, 18.2] at 1% without 3
  organizations, 2.9% of pool incidents; size-matched random removals 19-33%; post hoc, ledger row 22), development
  pool 20-33% (random 24-40%) (re-certified; proxy-ranked sets of 1-25 organizations; the score is not refit). At 0.5%
  on the development pool, removing the top 3-5 raises the rate (0.280 -> 0.290 -> 0.330; top 1 leaves it at 0.280)
  before it falls (0.197 at top 25). The draws that turn to violation are those whose calibration part lost a removed
  organization and certified a looser threshold (31 of 31); 16 draws turn the other way, and the net rise is marginal
  (McNemar p = 0.04, post hoc).
- **H6:** At 1% the rise rests on 5 of 119 organizations (4.2%; 19.7% of their incidents; organizations 18 and 85 take
  82% of it); at 5% it stays above 0, with its interval above 0, after the 19 most contributing of 399 organizations
  (4.8%; 18.5%), shrinking from +0.24 to +0.02 points (development, evaluation-side).
- **H7:** At 1% the cut comes from the 10 organizations in which the two monitors differ (0.25% of organizations, 8.3%
  of incidents), and its interval reaches 0 after 7 (0.18%; 6.1%); organization 85 holds 45 of the 67 misses but a
  quarter of the cut. At 5% the cut is not broken by removing 25 organizations (0.63%; 15.3%; -0.18 [-0.25, -0.12])
  (post hoc, evaluation-side, ledger row 21; the development analogue, which is in-sample: 19 / 16 at 1%, not broken by
  25 at 5%). Once the 1% point reaches 0 the remaining path removes organizations in OrgId order (ties at 0
  difference); those steps are not reported or plotted.
- **H8:** the section-3 arithmetic bound; not recomputed.
- **H9:** The held-out minus seen excess of closed TPs is not broken by removing the 25 most contributing
  organizations: T1566 +17,424 -> +7,105 [5,831, 8,418] (14% of the group's incidents), SuspiciousActivity +32,228 ->
  +5,035 [4,103, 6,195] (32%); the held-out closed share stays at 98-99% (development, evaluation-side).

The greedy path equals the exact most influential set (Dinkelbach) at every step for C2-C4; for A5 the equality is
trivial (an unweighted mean is broken most by its top values).

Expectations of section 4, scored: right - A1; A2; A3 upper side (by 0.00006); A4 "d3 starts nearer its bound"; A5
TP-AUC; A5 macro-F1 breaks; A6; B1 / B2 above 0.1 at k = 5 (through top 25, lowest lower bound 0.136); C3 at 5%.
Wrong - A3 lower side within 10 (21); A4 holds at d1 and d7 (interval at 22 and 12, point at 4 and 1); A5 accuracy
holds (interval at 16); C1 at 5% breaks within 5 (> 19); C2 at 1% as C3 (16 / 19); C4 at 1% holds (k = 1). Partial -
"the rate falls with top-k removal" (right for B2 and B1 at 1%; wrong for B1 at 0.5% top 1-5; never monotone in k);
random controls within two binomial SEs (4 of 75 configurations exceed it, all B2 at 1% seed 0). Known items: C4 at
0.5% (organization 24) confirmed; A7 confirmed; C1 and C3 at 1% "break within 1-2" wrong - the premise took an
organization's share of the level (organization 85: 45 of 67 misses) for its share of the difference (a quarter of
the cut, because both monitors miss there).

Cause readouts (section 9; post hoc, rules written before computing; `results/influence_cause.json`): (1) C4 at 1%,
organization 3: all 7,887 of its test incidents are closed, 1 of them a TP (0.013%; 3.4% of all closed; its test
grades are 99.97% BenignPositive). The pre-written reading is met: the 1% result rests on dilution by a large clean
organization. The next organization on the path is another such block (organization 18, 7,839 closed; without both,
1.033%), so the average is within alpha by less than one such organization's weight. (2) A4 at 3 days: pooled, the
model and the rule both lose macro-F1 at a 3-day delay (-0.023 and -0.026), and the growth (+0.0033) is the gap
between the two losses. In none of the first three organizations on the greedy path (11, 61, 28) does the rule lose
more than the model, so the pre-written reading is not met and "consistent with noise" stands (S / jackknife SE 1.5).
An organization's own macro-F1 change is not its contribution to the pooled statistic (organization 11's own growth is
+0.037, yet removing it raises the pooled growth), so these per-organization changes are not read as causes. (3) B1
at 0.5%, top 5 removed (0.280 -> 0.330): 31 paired draws turn from no violation to violation and 16 turn the other
way. All 31 had a removed organization in the calibration part and certified a looser threshold after removal, so the
pre-written reading is met. A removed organization sat in calibration in 136 of the 300 draws; in those the threshold
never tightened and violations rose from 14 to 45. All 16 reverse flips are draws without a removed organization in
calibration (14 with one in the development part, which sets the threshold grid; 2 with one only in the evaluation
part), and across those 164 draws violations fell from 70 to 54. The net rise is the balance of the two routes and is
marginal against paired-draw noise (31 vs 16, exact McNemar p = 0.04, read post hoc from one of 75 configurations).
The descriptive counts of (3) beyond the rule were added to the readout after the claim check, before being cited.

## 9. Post hoc cause readouts (rules written before computing; `python -m src.influence cause`)

`results/influence_cause.json`. Each reads saved predictions / tables; (1) reads official-test labels again (post
hoc, added to ledger row 20).
1. **C4 at 1%, organization 3.** Its closed test incidents, TPs among them, TP share among its closed, its share of all
   closed, its own test grade mix and closed share, and the top-5 detector sets of its closed incidents. Reading: "the
   1% result rests on dilution by a large clean organization" if organization 3's TP share among its closed incidents
   is at most alpha / 10 (0.1%) and it holds at least 3% of all closed incidents; otherwise unread.
2. **A4 at 3 days.** The growth (margin at d - margin at 0) split into the model's change (F1 at d - F1 at 0) and the
   rule's change, pooled and for organizations 11, 61, 28 (the greedy path's first three), each organization's
   incident count and largest-grade share. Reading: "the 3-day growth is the rule losing more at a 3-day delay than
   the model" if the rule's macro-F1 change is negative and larger in size than the model's, pooled and in at least 2
   of the 3 organizations; otherwise "consistent with noise" stands (S / jackknife SE = 1.5).
3. **B1 at 0.5%, top 1-5 raising the violation rate.** Per paired draw at k = 0 and top 5: violation, certified
   threshold, whether any removed organization sat in the calibration part at k = 0. Reading: "removing them from
   calibration certifies looser thresholds" if at least 70% of the draws that turn from no violation to violation had
   a removed organization in calibration and a higher certified threshold after removal; otherwise unread.
