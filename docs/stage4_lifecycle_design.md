# Stage 4, LIFECYCLE design note: switching auto-closing on for a new organization, and keeping it safe

Written on 2026-12-03 BEFORE any lifecycle quantity was computed on GUIDE data (only the data-free synthetic checks of
section 5 and the equality check of the counting code had run), then amended after an independent design review, still
before the run. Development only: train-proper incidents (the calibration slice and the official test are not used).
The commit that adds this file precedes `python -m src.lifecycle scores`. Lighter than a pre-registration: no test
column is planned; any later test readout is post hoc.

## 1. Question

F3 showed that a closing threshold calibrated on other organizations does not transfer to a new organization (plain
certificate over alpha in 40-44% of organization re-draws; design-effect certificate nearly empty). The remaining
route is per organization: grade everything at first, and switch auto-closing on only when the organization's own
labels show that the TP share among would-be-closed incidents is below alpha. Labels arrive day by day and the
decision is re-checked every day, so a fixed-sample test re-run daily is invalid (repeated looks inflate the error);
an anytime-valid test is not. Questions: (1) how many own labels (days) until switch-on, and for what share of
organizations; (2) is the TP share among incidents closed after switch-on at or below alpha; (3) after switch-on,
closed incidents are no longer graded - what do random audits at rate eps buy (switch-off when the organization
turns unsafe), and how does memory change when closed incidents stop feeding it (closed loop)?

This piece also answers the provable half of the F3b idea (LOG 2026-12-02): the smallest number of own labels at
which a per-organization certificate exists, through the fixed-n arm, the labels-to-switch-on curve and the floor
table of section 3.

Prior work. The machinery is not new: anytime-valid risk control by betting with a labelling policy and inverse-
probability weighting is Xu, Karampatziakis & Mineiro, "Active, anytime-valid risk controlling prediction sets"
(arXiv 2406.10490); betting confidence sequences: Waudby-Smith & Ramdas (JRSS-B 2023, arXiv 2010.09686); IPW inside
betting: Waudby-Smith et al., "Anytime-valid off-policy inference for contextual bandits" (arXiv 2210.10768);
sequential risk tracking of a deployed model with partially revealed labels: Podkopaev & Ramdas (arXiv 2110.06177).
Our part is the application: per-organization switch-on of auto-closing, audits and closed-loop memory on real SOC
grading data.

## 2. Setting

- Organizations: the five organization folds (fold_org, seed 0, as F3). Each fold's organizations are new customers;
  memory of other customers = train-proper incidents of the other four folds, all days (the same pool as F3). This
  emulates a provider with an established customer base, and it contains days later than the target's current day
  (a cross-organization time leak): a sensitivity arm uses a past-only pool (section 6). The closed loop is closed for
  the target organization only: the pool keeps every label. All organizations of a fold are streamed (5,232
  organizations, 636,397 incidents; 350 with >= 300 incidents, 227 >= 500, 128 >= 1,000).
- Time: day granularity (timestamps carry ~3 h of noise). Days 0-16; incidents before day 0 (11,333) form one
  pre-window day -1. An incident is scored and the closing decision is made on its first day; its label (analyst
  grade, or audit) becomes visible on the day after its last evidence day (the past-only rule of src.memory, delay 0).
  Multi-day incidents (3.0% of train) are TP more often (31-40% vs 20.3% for single-day ones); their labels arrive
  later, and their first-day score uses incident features that include later alerts (a look-ahead inside the
  incident): their share among closed and would-be-closed incidents is reported.
- Score: p_TP of the org-free chain + own memory (src.few_labels "org-free chain + k") with the target organization's
  memory PAST-ONLY: organization grade mix, org x detector set and the within-organization entity levels count only
  the organization's labels visible before the day. Scores are recomputed daily. Open loop: every label of the
  organization becomes visible. Closed loop: only graded and audited incidents become visible.

## 3. The switch-on rule (anytime-valid)

- Thresholds: for each alpha, a grid of up to three p_TP thresholds lambda_1 < lambda_2 < lambda_3, set per fold from
  the OTHER folds' open-loop scores and labels: lambda_j = the largest DISTINCT score value whose pooled TP share among
  incidents with p_TP <= lambda_j is <= f_j x alpha, f = 0.1, 0.25, 0.5 (duplicates removed).
- Per organization and threshold j, the sequence of its would-be-closed graded incidents (p_TP <= lambda_j when
  scored), in order of label visibility (within a day: a seeded random order), Z_i = 1 if TP. Test of
  H0_j: the conditional TP probability of every such incident, given the past, is >= alpha, by betting:
      K_j,t = prod_i (1 + b_i (alpha - Z_i)),   evidence when K_j,t >= 1 / delta, delta = 0.1.
  b_i predictable, aGRAPA (Waudby-Smith & Ramdas, appendix B.3) for the direction alpha - Z:
  b_i = clip((alpha - m) / (v + (alpha - m)^2), 0, c / (1 - alpha)), m and v the running mean and variance of past Z
  with a prior pseudo-observation at alpha / 2. Bet cap c chosen on data-free Bernoulli streams with the horizon an
  organization has in the window (300-1,000 would-be-closed labels): c = 0.9 at alpha 1% (the only cap that can switch
  on by 300 labels; zero-TP floor 255, vs 457 at c = 0.5), c = 0.5 at alpha 5% (more power at r = alpha / 2: 0.85 vs
  0.58 by 600 labels); the other cap is a sensitivity arm. Under H0_j each factor has conditional mean <= 1, so K_j is
  a nonnegative supermartingale and Ville's inequality gives P(K_j ever >= 1/delta) <= delta. Waudby-Smith & Ramdas
  state their sequences for a constant conditional mean; the step-wise null is the supermartingale extension.
- Fixed sequence over j (strict to loose): threshold j is certified at day end if K_1..K_j have all crossed 1/delta
  by then (crossings kept: Ville covers the whole path). A false certification of any j requires the first true null
  in the order to be crossed, so P(any false certification) <= delta per organization.
- Switch-on: at the start of the day after the first certification, closing starts at the loosest certified
  lambda_j; the threshold is then frozen (no extension).
- What the guarantee says: for an organization whose would-be-closed incidents have a conditional TP probability >=
  alpha at EVERY step, P(switch-on) <= delta. It says nothing about an organization that is safe only for a while: in
  a detector storm (many FP incidents of one detector set) the step-wise TP probability really is near 0, a switch-on
  during the storm is correct under this null, and the post-storm incidents may differ. Readouts in section 6 measure
  this (cause readouts). The guarantee is per organization, not simultaneous over organizations.
- Floors (zero-TP closed labels for the exact test at delta = 0.1, ln(delta) / ln(1 - alpha)): 2,302 at 0.1%, 460 at
  0.5%, 230 at 1%, 45 at 5%; the betting test needs 255 at 1% (c = 0.9) and 89 at 5% (c = 0.5; 50 with c = 0.9); Bonferroni-daily
  (delta / 18) needs 517 at 1%. alpha 0.1% and 0.5% are not run: the window gives almost no organization such counts.

## 4. After switch-on: audits, switch-off, closed loop

- Each closed incident is audited (graded anyway) independently with probability eps = 0, 1, 5% (seeded).
- Switch-off: a second betting test of H0': TP share among closed <= alpha, on the post-switch CLOSED incidents only
  (graded incidents above the threshold never enter), with inverse-probability weights W_i = A_i Z_i / eps (A_i = 1 if
  audited; E[W_i | past] = TP probability): M_t = mean over constant bets g in {0.5, 1, 2, 5} (g < 1 / alpha) of
  prod (1 + g (W_i - alpha)). A mixture of constant bets rather than aGRAPA: a predictable plug-in bet is zero while
  the running mean is below alpha and would waste the first (rare, large) audited TP. The organization switches off
  (grades everything again until the window ends) on the day after M_t >= 1 / delta. With eps = 0 there is no
  switch-off.
- Closed loop: unaudited closed incidents never reach the organization's memory; open loop: all do.

## 5. Comparators and checks

- Peeking: every day, the exact binomial test of the fixed-sample LTT (p = Binom(k; n, alpha) <= delta) on all
  would-be-closed incidents so far, fixed sequence over j; switch-on the first day it passes. Not valid.
- Bonferroni-daily: the same daily exact test at delta / 18 (18 fixed looks: days -1 to 16). Valid, the simplest
  adaptive baseline.
- Fixed-n per organization: one exact test, fixed sequence over j, on the day the strictest threshold's would-be-closed
  set first reaches n_fix = 2 x n_min(alpha) (460 at 1%, 90 at 5%; factor 2 as the stage-3 grid start); if it fails, no
  switch-on in the window. Valid, not adaptive.
- Global threshold from day one: the largest grid threshold certified by the exact test on the OTHER folds' pooled
  incidents, applied from the organization's first day with no per-organization check (replaces "frozen stage-3
  threshold": the stage-3 thresholds are on another model's scores).
- Synthetic check (data-free, run before this amendment): Bernoulli streams, r = 0, alpha/4, alpha/2, alpha, 1.5 alpha,
  20 looks of 25-200 observations, 10,000 streams: ever switch-on for betting vs peeking.
- Semi-synthetic check: each organization's REAL daily would-be-closed counts at lambda_1 (open loop, organizations
  with >= 300 incidents, at most the first 5,000), Z ~ Bern(alpha) and Bern(1.5 alpha), 200 repetitions: false
  switch-on of betting (must be <= delta within Monte Carlo error), peeking and Bonferroni-daily.
- Loops: betting x alpha x eps runs in open AND closed loop (seed 0; within-day order seeds 1, 2 in open loop, eps 0);
  global runs in both loops with eps 0; peeking, Bonferroni-daily and fixed-n run in open loop only (before switch-on
  the loops are identical). Sensitivity arms (open loop, betting, eps 0, seed 0): the other bet cap; the past-only pool
  (thresholds kept).

## 6. Readouts (unit = organization)

alpha = 1% carries the headline (the stage-3 level); 5% is a "mechanics" level (where a 17-day window leaves room to
switch on), not a SOC operating point. Per policy, loop and alpha, per organization: ever switched on; graded labels
and days to switch-on; certified threshold; closed share after switch-on; realized TP share among closed after
switch-on (ORACLE readout: GUIDE grades of closed incidents are known in the data, audited or not; never used by a
decision); exact 95% interval; switched off and when; audits.
- Pooled: TP share among all incidents closed after switch-on with an org-cluster bootstrap interval; share of
  switched-on organizations whose realized TP share is over alpha and significantly over (exact lower bound > alpha);
  org-size bands (< 100, 100-299, 300-999, >= 1,000 incidents).
- Matched comparison: global-from-day-one, peeking, Bonferroni-daily and fixed-n read on the SAME organizations and
  post-switch days as betting (open loop, eps 0, seed 0): TP share among closed and closed share, paired differences
  with an org-cluster bootstrap. The all-organization readout of each policy is a second line.
- Power (not error): whole-window TP share among would-be-closed incidents per lambda_j (open loop); share of the
  organizations under alpha by this proxy that switch on. The proxy contains the labels that triggered switch-on, so
  it is not used for the false switch-on rate (read from the post-switch realized rates and the semi-synthetic check).
- Cause readouts (switched-on organizations): share of the pre-switch certified sequence from the organization's most
  common detector set; post-switch TP share among closed, split by detector sets present / absent in the pre-switch
  sequence; share of multi-day incidents among closed.
- Value: whole-window share of the organization's incidents never analyst-graded (closed and not audited); TPs auto-
  closed and never audited; audit power ceiling per organization = eps x closed x realized TP share (expected audited
  TPs).
- Closed loop minus open loop: closed share, realized TP share among closed, labels in memory.
- Seed spread (within-day order) for the open-loop betting policy. Past-only pool arm: change in labels to switch-on
  and in realized TP share.

HEADLINE FIGURE (named before the run): (left) CDF over organizations with >= 300 incidents of graded labels until
switch-on (organizations that never switch on are mass at infinity: the curve ends below 1), betting vs peeking vs
Bonferroni-daily vs fixed-n, alpha 1% (5% in a second row or panel); (right) realized TP share among closed after
switch-on vs alpha on the matched set (pooled with org-cluster intervals, and the share of organizations over alpha)
for betting with eps = 0 / 1 / 5% (closed loop), peeking and global from day one (loop named on each entry).

## 7. Expectations (written before the run; scored after it, descriptive)

E1. alpha 1%: 15-50% of the >= 300 band switches on (betting, open loop); none with fewer than 255 graded would-be-
    closed labels (by construction; 89 at 5%). alpha 5%: > 50% of the >= 300 band switches on.
E2. Semi-synthetic, r = alpha: betting <= 0.10 + Monte Carlo error; peeking >= 0.15; Bonferroni-daily <= 0.10.
E3. Matched set, alpha 1%: betting's pooled realized TP share among closed after switch-on <= 1% with an org-cluster
    upper bound <= 1.5%; global from day one higher than betting on the same incidents (paired difference > 0).
E4. eps = 1%: switch-off in < 5% of switched-on organizations at alpha 1%, because the expected number of audited TPs
    per organization (audit power ceiling) is far below 1; eps = 5%: more switch-offs than eps = 1%.
E5. Closed loop minus open loop: closed share and realized TP share differ by less than 1 point.
E6. Cost of validity, among organizations where both switch on: betting needs fewer graded labels to switch on than
    Bonferroni-daily and fixed-n (median), and more than peeking.

## 8. Caveats (to state wherever results are used)

A confidence sequence certifies past behaviour under the step-wise null, not the future; the window is 17 days, so
post-switch periods are short; the guarantee is per organization; the primary pool contains other organizations'
later days and never starves (closed loop for the target only); multi-day incidents carry later alerts into their
first-day score; train-only streams are thinner than the real ones (34% of alert components span train and test);
the grade is the analyst's, not ground truth; the realized readout is an oracle that a deployed SOC would not have.
