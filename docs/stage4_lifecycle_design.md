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

This piece also answers the provable half of the F3b idea (research journal, 2026-12-02): the smallest number of own labels at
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

## 9. Iteration 2 (specified on development data after iteration 1 and its failure analysis, before any v2 run)

Provenance. Iteration 1 = sections 1-8 (pre-specified, run, claim-checked). Failure analysis = the post-hoc readouts
(a)-(e) of `python -m src.lifecycle posthoc` (results/lifecycle_posthoc.json), run after iteration 1 and labelled so.
Iteration 2 = this section, fixed before any of its runs and reviewed independently. A registered run on the official
test streams follows (C); it supersedes the sentence "no test column is planned" of the header (decision of
2026-12-03: the work is written as a paper).

What iteration 1 left open. (1) The switch-on result was read inside GUIDE's 17-day window; the number of labels does
not depend on the window, days follow from an organization's volume. (2) The worst failure at 1% (one organization,
half of the closed TPs) is an organization-wide grade flip after switch-on: about 980 incidents with no TP on days 2-8,
then 3 TPs on day 9 and 103 of 206 on day 10 across four detector sets. After switch-on the organization closes 100%
of its incidents, so only audits see its labels, and the earliest reaction of a daily label-based monitor is the day
after onset. Its score gives no warning (day-10 medians: TP 8.7e-7, non-TP 8.8e-7); whether label-free features do
(alerts and evidence rows per incident roughly doubled on the precursor day, one organization, exploratory) is open.
(3) The test controls the TP share among closed incidents, but what a SOC loses is missed TPs: 222 of the 1,370 TPs
among post-switch incidents of switched-on organizations were auto-closed (16.2%; 9.1% without that organization).
(4) Closed-loop memory starvation is confirmed: 96-99% of the incidents closed only in the closed loop follow a hidden
TP of the same (organization, detector set).

A. Switch-on law and forecast (dataset-free law; forecast checked on the data).
- Law: labels needed by the betting test, N(r; alpha, delta, c), as a function of the TP share r among would-be-closed
  incidents: median and quartiles of the first crossing on Bernoulli streams, r / alpha = 0, 0.1, ..., 0.9 (closed form
  at r = 0); days = N(r) / (would-be-closed labels per day).
- Forecast for a new customer: from its first d = 3 days of labels (r with its upper 95% bound, the would-be-closed
  daily rate), predict the switch-on day with a prediction interval (Bernoulli streams at the estimated rate and
  r drawn over its interval); readout = coverage of the interval and the error of the point forecast on the
  organizations that switch on in the window, and the share of non-switching organizations whose forecast lies beyond
  the window.
- Projection for every organization (>= 300 incidents): days to switch-on under a stationary continuation of its
  stream, with r at its upper 95% bound; "not reachable under this rule" when that bound is >= alpha; horizon capped at
  365 days; every projected point labelled "projection under stationarity". Stationarity check: first-half vs
  second-half test of r and of the daily rate (share of organizations that fail). Limits stated: the would-be-closed
  rate is endogenous (own memory lowers p_TP over time), real TPs cluster (more spread than Bernoulli).
- Figure: days to switch-on vs would-be-closed incidents per day (log-log), law curves for r / alpha = 0, 0.25, 0.5,
  organizations observed to switch on, projected organizations, GUIDE's window shaded.

B. Keeping auto-closing safe after switch-on (development, train streams, closed loop).
- Monitoring law (data-free, fixed before any development run): expected log-growth of the switch-off wealth per closed
  incident at TP share r' and audit rate eps for a constant bet g: eps r' ln(1 + g (1/eps - alpha)) + (1 - eps r')
  ln(1 - g alpha); closed incidents to switch-off vs (r', eps, g); the switch-off bet grid is chosen from it (the mixture
  of constant bets that covers r' from 2 alpha to 50% at eps 1-20%), replacing the designed {0.5, 1, 2, 5}.
- Burst injection (main evidence for the organization-wide flip): organizations that switch on in iteration 1 and whose
  realized post-switch TP share is <= alpha; keep their real volumes, scores, label days and audit draws; from a random
  day after switch-on, relabel incidents as TP with probability r' in {2 alpha, 5 alpha, 20%, 50%} in the organization's
  top detector set or in all its sets, for 1 or 3 days; repeated injections (seeded). Readouts: detection delay (days
  from onset to switch-off), missed TPs per event (closed, never audited), share of events never detected in the
  window; false switch-off on non-injected organizations. The floor is stated: with labels visible the day after an
  incident's last day (an assumption of the simulation: GUIDE has no grading times), every TP closed before the first
  audited label of the burst is missed whatever the monitor.
- Configurations: eps in {1, 5, 20}% x scope rule m in {0, 1} (m = 1: close only detector sets with at least one graded
  label before switch-on; covers failures in unseen sets) with the law-chosen bet grid; anchors on the same streams:
  grade everything, iteration-1 betting with eps 0, global threshold from day one.
- Selection rule (fixed here): audit budget <= 50 audits per 1,000 closed incidents (eps <= 5%); among the
  configurations within the budget, the one with the fewest missed TPs (injected events plus real development streams,
  pooled per 1,000 incidents); secondary: organizations significantly over alpha (per-organization exact bound with
  Holm correction over the organizations that close). Selection optimism: select on four organization folds, read the
  fifth, rotating. eps 20% is reported on the frontier, not selectable.
- Headline metrics, every configuration: TP share among closed (org-cluster interval), missed-TP share (closed and
  never audited TPs / TPs among post-switch incidents), workload (graded + audited per 1,000 incidents), with and
  without the organization carrying the most missed TPs.
- Label-free change detector (readout, not a switch-off): per organization and day, shifts in alerts per incident,
  evidence rows per incident, the share of new alert titles and the category mix against the organization's pre-switch
  days; its false-alarm rate on safe switched-on organizations and its hits on injected events (label-free features of
  injected events are unchanged by construction - reported as such) and on the real failing organizations. If it
  separates, one arm uses it as a trigger for extra audits (audit probability raised for that day, IPW with the known
  probability).
- Dropped with reasons: re-switch-on after a switch-off (a second test doubles delta per organization and cannot reach
  the 255-label floor after day 11 in this window); a cap on the closed share (random = audits; by score rank = not
  IPW-able and the failing organization has no score signal).

C. Registered run on the official TEST streams (robustness, run once). What it is: the same organizations and days as
development, with new incidents (an incident-level split): it re-samples the same events (the failing organization's
burst is present in the test split on the same day), so it tests robustness to incident re-sampling and to streams
about half as thick (0.48), not a fix on new events. Stream = an organization's test incidents; own memory = its earlier
test labels only (unit test: every reference row of a test-stream own-memory count is a test row of the same
organization); other customers = the train-proper pool of the other folds (primary) and the past-only pool (arm);
thresholds and grids from development. Organizations never in train (346, at most 5 test incidents each) are excluded
(they cannot switch on). The pre-registration (committed and pushed before the run) contains: frozen commit hash,
lambda grids per fold, primary configuration and alpha, primary metrics with intervals and the multiplicity rule,
comparators, seeds, inclusion by test volume band, a minimum number of switched-on organizations below which the 1%
readout is declared underpowered and 5% becomes primary, numeric expectations scaled to the thinner streams, a "known
development events" stratum (organizations 85, 174, 43, 18, 92, 11 and any development organization with a burst)
reported apart and the headline with and without it, the prior uses of the test set (stage 3 per-organization
readouts, F3 test column) and what the reviewer read (test daily TP counts of organizations 85 and 174, test TP shares
of 85, 174, 43, 11, 18, 92, 220), and "one run, no re-runs".

A2 (added after the A forecast run, before its own run). The forecast showed that most organizations that do not
switch on at 1% are volume-limited, not unsafe: of 231 in the >= 300 band, 207 have no TP among their would-be-closed
incidents at lambda_1 but fewer than 255 of them in the window (median 15; a value of 25 written here at commit fa30f18 was wrong), because the fixed sequence gates switch-on
on the strictest threshold, whose stream is the thinnest. Switch-on variants, all valid per organization at delta:
(i) fixed sequence strict to loose (iteration 1); (ii) one test at lambda_3 only; (iii) Bonferroni over the three
thresholds (each test at delta / 3, the loosest certified threshold is used). Open loop, eps 0, seed 0, both alphas.
Readouts as iteration 1 (switched on, labels to switch-on, closed share, TP share among closed with org-cluster
intervals, organizations significantly over alpha, missed-TP share). Rule fixed here: the switch-on variant of the
registered test run stays (i) unless another variant switches on at least 1.5 times as many organizations of the
>= 300 band with the org-cluster upper bound of its pooled TP share among closed <= alpha; then that variant.
Forecast note (A): the projection uses r drawn from its posterior and the whole-window rate, not r's upper 95% bound
(with no TP that bound exceeds 1% below 299 labels and labels every thin stream unreachable).

Corrections and post-hoc analyses after the iteration-2 claim check (recorded before the registered test run):
the label-free detector of iteration 2 had a flawed baseline (unweighted per-day means over all pre-switch days,
one-incident days included) and its negative reading is retracted; version 2 (pre-switch days with >= 20 incidents,
median / MAD, one-sided z; specified after organization 85's precursor was known, so its z of 21.9 there is not an
independent test) shows no general separation (ROC-AUC 0.57 at 1%, 8 organizations with bursts; 0.52 at 5%, 62), so no
trigger arm is registered. Post hoc, for the one organization with a precursor (85): suspending closing the day after a
z > 5 alarm cuts its missed TPs from 95 to 3 if the features were available within the day (L = 1), and not at all at
next-day availability (L = 2), which is what GUIDE's first-24-hour summaries allow; at 5%, 1,129 -> 1,070 / 1,113. The pessimism of the switch-on forecast is split into the post-onboarding rate ramp (main) and the
prior on r (secondary); the projection reported is law-conditional under a stationary rate.

## 10. Results (appended after the runs; earlier sections unchanged except wording-only edits on 2026-12-05: internal journal pointers and reviewer references made neutral, effort / run-time estimates removed; commits 9264068, 8ea21b6; no design content changed)

Sections 1-9 above are unchanged (except wording-only edits on 2026-12-05: internal journal pointers and reviewer references made neutral, effort / run-time estimates removed; commits 9264068, 8ea21b6; no design content changed). Result wordings below are copied verbatim from the project's research journal (not part of the repository) (hard
line breaks removed); where a wording was later corrected, a note says what corrected it. Iteration 1 results:
results/lifecycle.json; iteration 2: results/lifecycle_law.json, _forecast.json, _forecast_split.json, _a2.json,
_detector.json, _b.json; post-hoc failure analysis: results/lifecycle_posthoc.json.

### Iteration 1

Expectations of section 7, scored after the run (as recorded):

- E1 RIGHT (34% in 15-50%; 74% > 50% at 5%; floor exact).
- E2 PARTLY: betting and Bonferroni RIGHT; peeking >= 0.15 WRONG at 1% (7.0%: few looks with enough labels), RIGHT at 5%
  (19.6%).
- E3 RIGHT (0.144% <= 1%, upper 0.33 <= 1.5; global > betting on matched incidents, but only +0.009 pts at 1%).
- E4 PARTLY: eps 1% switch-off 0 RIGHT; "eps 5% more" WRONG at 5% (0 vs 0), trivially at 1% (1 vs 0) - audit ceiling far
  below 1.
- E5 RIGHT for betting (closed share +0.1 pt, TP share +0.05 / +0.24 pt); global at 5% +3.0 pts (outside E5's scope,
  reported).
- E6: 1% RIGHT (betting fewer labels than Bonferroni in 89% of orgs where both switch on, median 705 vs 1,058; than
  fixed-n 85%, 697 vs 895; never fewer than peeking); 5% WRONG vs fixed-n (fewer in 1.6%, 235 vs 229) and unclear vs
  Bonferroni (32%, median diff 0): at 5% switch-on falls in the first days, day granularity dominates.

Scoring amended when the results were checked: E5 -> PARTLY (global at 5% +3.0 pts WRONG; betting and global 1% RIGHT);
E6 PARTLY; E4's "because" wrong for unsafe orgs (bet grid). Final: E1 RIGHT, E2 PARTLY, E3 RIGHT, E4 PARTLY, E5 PARTLY,
E6 PARTLY.

Result wording C1:

> "Development data (train split only, 17-day window). With an anytime-valid betting test per organization (alpha 1%,
> delta 0.1), 119 of the 350 organizations with at least 300 incidents (34%) switch auto-closing on: median day 8, after
> a median of 614 graded incidents (IQR 447-877). No organization can switch on before 255 zero-TP would-be-closed
> labels, so none of the 4,452 organizations under 100 incidents ever does; 120 of 5,232 overall. The organizations that
> switch on are almost TP-free (median whole-window TP share 0.07%). After switch-on they close 96% of their incidents
> (pooled), at a pooled TP share of 0.14% [org-cluster 95% 0.05, 0.33] - an oracle readout from analyst grades a
> deployed SOC would not see. One organization closes 751 incidents at 14.6% TP and carries half of the closed TPs: its
> TPs arrived after switch-on in detector sets it had already shown, and the two fixed-sample tests switched it on as
> well. Without it the pooled share is 0.07%. 2 of 119 organizations are significantly above 1% (per-organization exact
> bound, no multiplicity correction). The test guarantees only that an organization whose TP probability is at least 1%
> at every step is switched on with probability at most 10%; it does not cover later changes."

Cause next to C1: the certificate mostly rests on one detector set's stream (median 71%); "closed incidents of detector
sets unseen before switch-on are 7% of closed at about 4x the TP share (0.50% vs 0.12%), still under alpha; the worst
organization failed in detector sets it had already shown."

Result wording C2 (recorded as the content the wording must carry, not as one finished sentence): denominators 140 of
2,426 closing orgs (5.8%) vs 2 of 119 (1.7%); >= 300 band 24 / 322 vs 2 / 118; global = lambda_3 (pool share <= 0.5
alpha) = betting's threshold in 100 / 119 -> isolates the per-org gate; global pooled 0.50% is within alpha (failure is
per organization); matched +0.009 pts [0.001, 0.021]; 5% closed loop 5.5% [3.9, 7.8] (open 2.5%; 5% = mechanics level);
peeking inflates only at 5% (19.6% vs 5.1%), at 1% 7.0% vs 3.9% below delta; valid-rule advantage at 1% only and rests
on c = 0.9 (chosen before the run on data-free streams); optional: peeking at 1% switches on 36% at the same realized
0.146% (validity costs little here).

Result wording C3:

> "When closed incidents stop feeding the organization's memory (closed loop), the TP share among closed rises by a
> third to a half (1%: 0.144% to 0.191%, paired +0.05 pts [0.00, 0.10]; 5%: 0.55% to 0.78%, +0.24 [0.08, 0.48]). The
> rise is concentrated: at 1% two organizations carry 61 of 73 extra closed TPs; at 5% one organization goes from 1.5%
> to 30.5% and closes every one of its 850 post-switch incidents. Random audits of 5% of closed incidents bring the
> shares to 0.160% and 0.64%. At 5% this works through memory. At 1%, 32 of the 48 TPs recovered come from the one
> switch-off in the run, which hit the worst organization (14.6% TP, day 11). Most switched-on organizations are safe
> and expect well under one audited TP in the window (median 0 at 1%, 0.025 at 5%). For the unsafe ones at 5% the
> switch-off test as designed (constant bets 0.5-5) has negative expected growth even at 14-29% TP share, so it never
> fires; smaller bets would be needed (not run)."

Corrected wordings C1 and C3. The iteration-2 plan review (before any iteration-2 run) required fixes to C1 and C3.
The two quotations above are kept as written after iteration 1; the wordings below replace them wherever results are
used. The facts added come from section 9 ("What iteration 1 left open", items 2-3) and results/lifecycle_posthoc.json
(post hoc, after the claim check). The iteration-1 C3 uses "safe" / "unsafe" for "TP share among closed below /
above alpha in the window"; the corrected wording does not use the words.

C1 (corrected):

> "Development data (train split only, 17-day window). With an anytime-valid betting test per organization (alpha 1%,
> delta 0.1), 119 of the 350 organizations with at least 300 incidents (34%) switch auto-closing on: median day 8, after
> a median of 614 graded incidents (IQR 447-877). No organization can switch on before 255 zero-TP would-be-closed
> labels, so none of the 4,452 organizations under 100 incidents ever does; 120 of 5,232 overall. The organizations that
> switch on are almost TP-free (median whole-window TP share 0.08%). After switch-on they close 96% of their incidents
> (pooled), at a pooled TP share of 0.14% [org-cluster 95% 0.05, 0.33] - an oracle readout from analyst grades a
> deployed SOC would not see. What a SOC loses is missed TPs: in this run (open loop, no audits) 222 of the 1,370 TPs
> among post-switch incidents of the switched-on organizations were auto-closed (16.2%; 112 of 1,232, 9.1%, without one
> organization). That organization closes 751 incidents at 14.6% TP and carries half of the closed TPs. It switched on
> on day 5 and had no TP among its first 980 incidents (through day 8). Its grades then changed across the organization:
> 3 TPs in one detector set on day 9, then 103 of 206 incidents on day 10, with TPs in at least five detector sets; 104
> of its 110 closed TPs fall in four sets it had shown 525 times before switch-on without a TP. The two other valid
> rules (Bonferroni-daily and fixed-n) switched it on as well, on day 6: an organization-wide change after the
> certificate. Without it the pooled share is 0.07%. 2 of 119 organizations are significantly above 1% (per-organization
> exact bound, no multiplicity correction). The test guarantees only that an organization whose TP probability is at
> least 1% at every step is switched on with probability at most 10%; it does not cover later changes."

C3 (corrected):

> "When closed incidents stop feeding the organization's memory (closed loop), the TP share among closed rises by a
> third to a half (1%: 0.144% to 0.191%, paired +0.05 pts [0.00, 0.10]; 5%: 0.55% to 0.78%, +0.24 [0.08, 0.48]). The
> rise is concentrated: at 1% two organizations carry 61 of 73 extra closed TPs; at 5% one organization goes from 1.5%
> to 30.5% and closes every one of its 850 post-switch incidents. Random audits of 5% of closed incidents bring the
> shares to 0.160% and 0.64%. At 5% this works through memory. At 1%, 32 of the 48 TPs recovered come from the one
> switch-off in the run, which hit the worst organization on day 11, the day after its burst (103 TPs of 206 incidents
> on day 10); with labels visible the next day (a simulation assumption), no label-fed monitor can react to that burst
> earlier. Most switched-on organizations stay below alpha (with 5% audits, 115 of 119 closing organizations at 1%, 373
> of 399 at 5%) and expect well under one audited TP in the window (median over organizations with at least 300
> incidents: 0 at 1%, 0.025 at 5%). At 5% the switch-off test as designed (constant bets 0.5-5) never fires: with 1%
> audits its expected growth is negative even at a 29% TP share, and with 5% audits it turns positive only above about
> 21%, while the organizations above alpha are at 11.5% or less. Smaller bets (0.02-0.1, run post hoc, closed loop)
> switch the organization with the burst off on day 11 with 5% audits at both alphas: at 1% the same day as the designed
> test, at 5% where the designed test never did (137 to 106 closed TPs; its TP share among closed stays 11.5%). With 1%
> audits they do not switch it off. They leave every other organization above alpha on (25 of 26 at 5% with 5% audits,
> 27 of 27 with 1% audits), among them two organizations at 28.6% and 12.9% with 1% audits (4.1%, under alpha, and 7.8%
> with 5% audits), and they add one unneeded switch-off (an organization at 1.8%, 5% alpha, 1% audits). The cause is
> unread; bet size alone does not fix the monitoring. Label-free features are tested in iteration 2 (section 9): no
> general separation of burst days (ROC-AUC 0.57 at 1%, 8 organizations; 0.52 at 5%, 62); for the organization with the
> burst they would help only if available within the day."

### Iteration 2

Result wording D1 (recorded as the required changes, not as one finished sentence): i.i.d. Bernoulli; "labels" =
would-be-closed graded labels at the strictest threshold; "at r/alpha 0.8 / 0.9, 71% / 85% of streams do not switch on
within 20,000 labels (0.7: 44%; 0.6: median 7,667)"; days only "under a stationary rate".

Result wording D2:

> "Of the 231 organizations (300 or more incidents) not switched on at 1%, 207 had no TP among their would-be-closed
> incidents at the strictest threshold, but fewer than the 255 such labels the test needs (median 15; 79 had none). They
> are held back by volume; their TP share is unknown. Testing only the loosest threshold switches on 164 instead of 119
> at a similar pooled TP share among closed (0.156% vs 0.144%, overlapping org-cluster intervals), with 294 vs 222
> missed TPs and 3 vs 2 organizations significantly over alpha. The 1.5x rule fixed before the run was not met (1.38x),
> so the registered run keeps the fixed sequence. At 5%, the single test switches on fewer (243 vs 260)."

(1.5x rule committed 16:41 before the A2 json 16:44: provenance clean.)

Result wording D3 (the first wording was not supported as worded; replaced by):

> "A forecast from an organization's first three days is pessimistic, not calibrated. Organizations switched on inside
> the window more often than forecast (1%: 50% observed vs 31% with q10 inside the window). Two causes: the
> would-be-closed rate ramps after onboarding (window over early median 2.8x / 2.3x; a last-day-rate forecast moves the
> share below q10 from 79% / 59% to 49% / 40%), and the r posterior from about 50 zero-TP labels keeps much of its mass
> near alpha (q90 is 'never' for 95% / 60% of scored organizations)."

Split of causes unread until an r = 0 run. Projection: prefer the law-conditional one (days = 255 / rate at r = 0, 510 /
rate at 0.3 alpha; 207 volume-limited orgs: 39 / 79 / 110 within 30 / 90 / 365 d, 79 rate 0) labelled "projection under
a stationary rate".

Note: the split of causes was later read post hoc (results/lifecycle_forecast_split.json): share switched on before q10:
rate effect alone (r = 0, early rate) 77% (1%) / 54% (5%); prior effect alone (posterior r, realized window rate) 39% /
10% -> the rate ramp is the main cause, the prior adds at 1%. This supersedes "Split of causes unread until an r = 0
run".

Result wording D4:

> "After switch-on, closing only detector sets the organization had graded before switch-on cut missed TPs on the
> development streams by 26% / 46% (alpha 1% / 5%) at a cost of 1.7 / 4.6 points of closed share. Adding 5% random
> audits with a switch-off test (bets from a data-free law) brings the cut to 40% / 47% (295 -> 178; 2,307 -> 1,212;
> paired org-cluster interval of the difference per 1,000 incidents -0.19 [-0.37, -0.06] / -1.84 [-3.05, -0.95]); on
> real streams the switch-off fired once (org 85, 1%), with no false switch-off. On injected bursts (102 / 348
> organizations x 5 repetitions), a three-day burst of 50% TP across all detector sets was detected in 62% of 34 events
> at 1% (median delay 1 day) and 24% of 112 at 5%. One-day bursts and bursts of a few TPs were mostly missed: with
> labels visible the next day, a label-based monitor reacts after the burst."

Workload +3.7% / +12%; fold rotation trivially zero (the rule has no cost term: the choice follows from the budget).

D5 (the version-1 label-free detector reading) was not supported and is retracted; see "Corrections and post-hoc
analyses after the iteration-2 claim check" in section 9.

### Registered test run

The scored results of the registered run on the official test streams are in docs/stage4_lifecycle_test_results.md.
