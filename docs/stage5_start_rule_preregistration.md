# Start rule of the per-group certificates - pre-registration

Committed before any number of this file is computed. Development data only: train-proper out-of-fold scores of the
stage-3 model, re-drawn as in `src/group_close.py`; no calibration-slice certificate, no test label.

## 1. Why

The per-group certificates of stage 4 (`docs/stage4_f1_preregistration.md` section 4, rule changed after the first
development run, section 10) start their fixed sequence at the grid point with the largest predicted rejection
probability x development closed count, among points whose predicted rejection probability is at least 0.5
(`src.group_close.start_index`, POWER_MIN 0.5). The decomposition of `docs/stage5_partition_robustness_design.md`
sections 9-12 (post hoc) showed that this rule limits thin cells: in the cell "5-49 references x < 200 labeled
reference incidents" of the depth x size cross partition, the rule with exact TP shares would never start (best power
0.40 < 0.5), and in the 200-1,999 cell it trades power 0.89 for 0.77 to close more. The validity of Learn-then-Test
does not depend on how the start is chosen as long as it is chosen on data independent of the calibration set, so the
start rule is a power / closed-share choice under incident-level exchangeability; under organization draws, a rule
that closes more in small-organization cells can raise their violation rate (reported, section 3). A related prior
check: in stage 4 (`docs/stage4_f1_preregistration.md` section 10) high-power targets (0.8 / 0.95 / 0.99) lost to
"power x closings" on 60 development draws for the depth groups; the thin cells of the cross partition were not
examined then. This note compares a small set of start rules, fixed here, and adopts
one by a rule fixed here, chosen on one set of draws and confirmed on another.

## 2. Rules compared (all chosen on the development part only)

- R0 (current): among grid points with predicted rejection probability >= 0.5, the largest (predicted rejection
  probability x development closed count).
- R1 (lower gate): the same with a gate of 0.2 (a single arbitrary value, not tuned). Structural fact (closed counts
  are non-decreasing along the grid): the starts satisfy j2 <= j0 <= j1 wherever they exist, so R1 differs from R0
  only by starting at or after R0's point.
- R2 (maximum power): the grid point with the largest predicted rejection probability (> 0); ties to the point that
  closes more (close to the 0.99 target that lost for the depth groups in stage 4; included for the thin cross cells).
  The binomial power saturates at 1.0, so in large groups "maximum power" means the most-closing point whose power
  rounds to 1.0. Since j2 <= j0, R2's sequence contains R0's; once it passes j0 it runs the same tests at the same
  delta, so R2 can beat R0 in a group only where R0's first test fails or R0 has no start.
- R3 (fallback): R0; if R0 finds no point, the R2 point provided its predicted rejection probability is > 0 (a failed
  start costs nothing under a fixed per-group delta). R3 equals R0 wherever R0 starts, so its closed share is >= R0's in
  every draw by construction; its gain comes only from groups where R0 has no start.
- R4 (the fallback procedure for ordered hypotheses, Wiens 2003; weights delta / 2 on the R2 point and delta / 2 on the
  R0 point): walk from j2 at delta / 2; the R0 point is tested at delta if every test from j2 to j0 - 1 rejected,
  otherwise at delta / 2 (points after a failure and before j0 carry no weight); past j0 continue while tests reject;
  the most-closing rejected point is certified. Without an R0 point R2 gets the full delta (R4 = R3); with j2 = j0,
  R4 = R0. So R4 isolates one new case: R0's first test fails but an earlier start succeeds.
Everything else as `src.group_close.certify_dev`: grid from development scores, predicted calibration closed count
scaled from the development count, fixed sequence from the start toward more closing, stop at the first non-rejection.

## 3. What runs

`python -m src.start_rule` -> `results/start_rule.json`. Policies, each with the four start rules: "global dev" (one
group, delta), the registered stage-4 "depth groups" (D4, delta / 8 per group), and the depth x size cross partition
(12 cells, delta / 12 per cell). Alphas 0.1%, 0.5%, 1%; delta 0.1.
- Selection draws: 300 incident-level re-draws, seed 0 (the draws of sections 9-12 and of the stage-4 re-draws).
- Confirmation draws: 300 fresh incident-level re-draws, seed 1.
- Organization re-draws (300, seed 0): descriptive (calibration-customer shift; no start rule addresses it).
Readouts per policy, rule, alpha, draw set: mean closed share and TP loss share; violation rate overall and per group
(realized TP share among closed > alpha) and in any group; per group the share of draws in which it closes anything,
its mean closed share and mean closed count; for the three 5-49 cells of the cross partition the mean power at the start of R0-R3
(R4 has two weighted starts; not computed) computed with the pool's TP shares, a draw without a start counting 0;
R0's value at alpha 1% must equal L2 of `results/partition_robustness_cause3.json`; per cell, the cross-partition
gain at alpha 1% as the closed-count difference to R0 over the evaluation size (the section-12 L2 formula of the partition note); under organization
draws the per-cell violation rates of the "x < 200" cells per rule next to R0; the per-draw closed share (saved) for
paired comparisons. The confirmation set is run always and every rule is reported on it.
Implementation check: R0 must reproduce `results/group_close_redraws.json` ("global dev", "depth groups", incident and
organization draws, seed 0: closed share, TP loss share, violation rate and, for depth groups, the any-group rate,
exactly) and `results/partition_robustness.json` ("D4 x size", incident and organization, all three alphas). If R0
fails the validity gate of section 4 the run stops as an implementation error.

## 4. Adoption rule (fixed here)

On the selection draws a rule is eligible if its any-group violation rate is <= delta + 0.035 for every policy and
alpha (incident draws; global dev at 0.1% has 1.6 Monte Carlo SE of headroom, so a valid rule can fail by noise with a
few-percent chance) and its mean closed share on the cross partition is not below R0's by more than 0.5 point at any
alpha. Among eligible rules with a gain over R0 of at least 0.5 point on the cross partition at alpha 1%
(materiality from the ceiling of E5): the rule that is also non-inferior (0.5 point) on global dev and depth groups at
every alpha is preferred, the largest gain among those; if none is, the largest gain, adopted for the cross partition
alone (section 6 says so). No such rule: R0 stays. On the confirmation draws the adopted rule must (a) keep the
any-group violation rate <= delta + 0.035 for every policy and alpha, (b) stay non-inferior on the policies of its
scope at every alpha, and (c) close more than R0 for the cross partition at alpha 1%, the paired per-draw difference
beyond 2 SE of zero. If any fails: "no start-rule improvement confirmed"; R0 stays. The report quotes the confirmation
(seed-1) paired gain with its SE, next to the TP loss share, not the selection gain. The seed-1 draws re-split the same
pool: they control draw noise, not selection on this pool. Start-rule work stops after this run, whatever the outcome
(this is the seventh readout on these cells).

## 5. Expectations (written before any number)

- Implementation check (not an expectation): every rule keeps the incident-level validity of every policy (R0's
  any-group rates are far below the gate except global dev at 0.1%, 0.107).
- E2: R1, R3 and R4 raise the share of draws certifying the 5-49 x < 200 cell (from 11% to at least 25%); R3's gain
  comes only from cells without an R0 start.
- E3 (its direction is by construction - j2 <= j0 - only its size is informative): R2's closed share is below R0's
  for "global dev" and "depth groups" (an earlier start runs more tests and can stop at the first local TP cluster).
- E4: under organization draws, R1 / R2 / R3 / R4 raise the violation rate of the "x < 200" cells relative to R0
  (they close more where calibration-customer shift bites).
- E5: even at oracle power (0.40 at 22% closed) the 5-49 x < 200 cell adds at most about 0.5-0.7 point to the cross
  partition's closed share, so a gain above that would have to come from the 200-1,999 or 50+ cells (R2 / R4 changing
  the start there).

## 6. How the result is used

The adopted rule (or R0) is the start rule for any later per-group certificate; the stage-4 registered certificates
(`results/group_close_registered.json`) are not changed: they were certified on the calibration slice with R0, and a
new calibration-slice certificate would need its own note. The report states the comparison, the adoption by this
rule and its confirmation on fresh draws.

## 7. Results and adopted wording (after the claim check)

Results: `results/start_rule.json` (reproduction checks against the stage-4 re-draws and the partition-robustness
cross partition passed; R0's start power reproduces the partition note's L2). The adoption followed section 4; R4 was
adopted for all policies and confirmed. Start-rule work stops here.

> "Start rule (development re-draws). The stage-4 rule and four alternatives were pre-registered with an adoption
> rule, selected on 300 incident re-draws and confirmed on 300 fresh re-draws of the same pool (fresh draws control
> draw noise, not selection on this pool). The adopted rule is R4, the fallback procedure of Wiens (2003): delta is
> split between a maximum-power start and the stage-4 start, and the first half is carried to the stage-4 start only
> if every earlier test rejects. It is adopted for all three policies and confirmed. On the fresh draws, on the depth x
> size cross partition at alpha 1%, it closes 1.08 points more than the stage-4 rule (paired SE 0.22), while TP loss
> rises from 2.13% to 2.16% of TPs. Every policy's any-group violation rate stays within the pre-registered bound
> (largest 0.08 against 0.135). It is not below the stage-4 rule for any policy or alpha; at 0.1% on the cross
> partition the gain is nil (+0.12, SE 0.41). At alpha 0.1% it also closes 1.8 points more for the depth groups (SE
> 0.6) and 1.9 more for the single global threshold (SE 0.5); these are descriptive, since the confirmation test was
> registered for the cross partition at 1% only. By construction R4 can close more than the stage-4 rule in a group
> only where that rule has no start or its first test fails. The cross-partition gain splits accordingly. About half
> (47% on the selection draws, 43% on the fresh draws) comes from the 5-49 x < 200 cell, where the stage-4 rule mostly
> has no start; the cell is certified in 25% of fresh draws instead of 9% (selection draws: 28% instead of 11%). Most
> of the rest (48% / 52%) comes from the 50+ cells, where the stage-4 rule always starts but closes nothing in 1-6% of
> draws and R4 closes in all. Under organization re-draws the adopted rule closes more and fails alpha more often:
> cross partition at 1%, closed 45% -> 54%, any-cell violation 89% -> 93%, 5-49 x < 200 cell 35% -> 46%; global
> threshold 53% -> 60%; depth groups 69% -> 74% (300 draws, descriptive). It does not address calibration-customer
> shift, under which no start rule keeps the certificate valid. Expectations: E2 met for R3 and R4 (27% and 25% of
> fresh draws certify the cell; 29% and 28% on the selection draws) and missed for R1 (22% / 24%). E3 wrong, and its
> 'direction by construction' note in the pre-registration was an error: section 2 of the same note gives the route by
> which the maximum-power start R2 can gain (cells where the stage-4 rule has no start or its first test fails). R2
> closes 0.5-0.9 points more for the depth groups at 0.5% and 1% (beyond 2 SE on both draw sets) and less at 0.1%
> (-1.2 selection, -2.7 fresh, SE about 1). For the global threshold it closes 0.2-1.1 points more at every alpha,
> mostly within 2 SE. E4 right only for the 5-49 x < 200 cell (R2-R4 +6 to +12 points; R1 +0.3). The 50+ x < 200 cell
> is unchanged (17%), and the 0 x < 200 cell never closes. E5 right: the < 200 cell contributes 0.50 point, and the
> rest comes from the 50+ cells, not the 5-49 x 200-1,999 cell (-0.04). R2's fresh-draw gain (1.16, SE 0.24) cannot be
> told apart from R4's. By the registered rule R2 was not eligible: on the selection draws it was 0.55 point below the
> stage-4 rule on the cross partition at 0.1% (a point estimate within its SE of 0.60), and on the fresh draws it was
> 2.7 points below on the depth groups at 0.1%."

The registered stage-4 certificates (`results/group_close_registered.json`) are unchanged (certified with R0 on the
calibration slice).
