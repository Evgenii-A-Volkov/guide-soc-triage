# Memory-depth partition robustness and the depth x organization-size cross partition - design

Committed before the run of `src/partition_robustness.py`. Development data only (train-proper out-of-fold scores of
the stage-3 model, the re-draw scheme of `src/group_close.py`); no calibration-slice certificate, no test label.

## 1. Why

The memory-depth partition of the stage-4 group certificates (visible (organization, detector set) references
0 / 1-4 / 5-49 / 50+, `docs/stage4_f1_preregistration.md` section 3) was chosen after the stage-3 post hoc readout on
the official test (`docs/test_set_use.md`, row 11). A reader can ask whether the depth gradient of risk and the price
of per-group certificates depend on those cut points. This note fixes, before any number is computed, a grid of
alternative partitions and a criterion for "stable".

Second, the development re-draws already showed that depth and organization size are different axes: under the
per-depth certificate at alpha 1%, the small-organization group (< 200 labeled reference incidents) exceeds alpha in
95% of incident-level re-draws (`results/group_close_redraws.json`, "depth groups", size group "< 200"). A cross
partition (depth x size) tests whether certifying per cell closes that gap and what it costs.

## 2. What runs

`python -m src.partition_robustness` -> `results/partition_robustness.json`. Pool and draws as in `src.group_close`:
train-proper OOF scores of lgbm_tuned base+memory (636,397 incidents), each draw = calibration 70,711 / development
150,000 / evaluation the rest, 300 draws by incident and 300 by organization, seed 0 (the same draws as the stage-4
re-draws). Alphas 0.1%, 0.5%, 1%; delta 0.1.

Partitions (n_ref = visible (organization, detector set) references, as `src.group_close.groups`; the zero group is
kept as its own group in every partition):
- D4 (current): cut points 1, 5, 50.
- Log-spaced: D3-log 1, 10; D4-log 1, 10, 100; D5-log 1, 4, 16, 64.
- Quantile: the zero group plus 2 / 3 / 4 equal-count groups of the incidents with n_ref >= 1, cut points = quantiles
  of n_ref over train-proper (label-free): D3-q, D4-q, D5-q. Cut points (train-proper OOF n_ref, computed before the
  run; asserted in code): D3-q 1, 305; D4-q 1, 94, 986; D5-q 1, 48, 305, 1731. 75% of incidents with n_ref >= 1 have
  n_ref >= 48, so this family re-cuts deep memory and pools 1-4 references with deeper incidents; it tests gradient
  and price within deep memory, not the thin-memory statement.
- Group sizes of the log family (train-proper): D3-log 29,101 / 61,296 / 546,000; D4-log 29,101 / 61,296 / 145,699 /
  400,301; D5-log 29,101 / 29,690 / 51,911 / 91,506 / 434,189. The zero group (29,101) is the same set in every
  partition.
- Cross: D4 x organization size (< 200 / 200-1,999 / >= 2,000 labeled reference incidents, `src.group_close`), 12
  cells.

Policies per partition: the per-group certificate of `src.group_close` ("depth groups": grid from development
scores, start from development labels, fixed sequence) with the partition's own union bound, delta / b per group
(b = number of groups; each partition is certified alone, so the whole delta goes to it). The "D4" row here (delta / 4
per group) is therefore not the registered stage-4 policy (delta / 8 per group, the source of the stage-4 calibration
and post hoc test numbers). References on the same draws: the stage-3 global threshold ("global s3") and, as an
implementation check, D4 with the stage-4 split delta / (2 b), which must reproduce the "depth groups" rows of
`results/group_close_redraws.json` (closed share and violation rates, exactly), and global s3 must reproduce its
closed share there; the check is written to the results file before the run stops on a mismatch.
Secondary (reported, not in the criterion): a pruned variant of every partition (delta shared only among the groups
whose development data gives a start, as "depth groups pruned" of `src.group_close`), which separates the cost of
groups that cannot be certified from the cost of a smaller delta per group.

Readouts per partition, alpha and draw kind:
- R1 (gradient, P1 decomposition): under the global s3 threshold, per group: closed share, mean P(TP) among closed,
  realized TP share among closed (pooled over draws and per draw);
- R2 (certificate): mean closed share and TP loss share; overall violation rate; per group violation rate, closed
  share, share of draws in which the group closes anything; any-group violation rate; cost in closed share against
  global s3;
- R3 (size axis): for every partition, the realized TP share among closed and the violation rate per organization-size
  group (< 200 / 200-1,999 / >= 2,000);
- R3b (thin memory): for every partition's certificate, the realized TP share among closed and the violation rate per
  D4 bin (0 / 1-4 / 5-49 / 50+), so that partitions pooling 1-4 references with deeper memory show whether the
  thin-memory excess comes back;
- per group, the mean closed count per draw (to read a violation in a thin cell as noise or a fault).

## 3. Stability criterion (fixed here)

Known before this note: the D4 bins' realized shares under one global threshold (13.2% / 2.6% / 1.6% / 0.43%,
`results/group_close_design.json`) and D4's development cost (global s3 0.7377 vs depth groups 0.652 closed share at
alpha 1% by incident, 8.6 points, `results/group_close_redraws.json`). The zero group is common to every partition, so
statements about it are reported, not tested.

The depth reading is called stable if S1, S2 and S3b hold for every one of the six alternative depth partitions
(D3-log, D4-log, D5-log, D3-q, D4-q, D5-q), read on incident-level draws at alpha 1%:
- S1 (gradient): under global s3, the shallowest non-zero group's realized TP share among closed is >= 2 times the
  deepest group's in >= 90% of draws. The zero-to-deepest ratio is reported, not tested. Every adjacent inversion is
  reported with both pooled shares and the share of draws in which it occurs; it counts as a failure only if it occurs
  in >= 90% of draws.
- S2 (price): the per-group certificate's cost in closed share against global s3 lies within 0.5-1.5 times D4's cost
  on the same draws (the sentence it protects is "per-group certificates cost several points of closed share"; a
  relative band, since the cost itself is the quantity in question).
- S3b (thin memory): under every partition's certificate, incidents with 1-4 references have realized TP share among
  closed > alpha in <= 10% of draws.
- S3a (reported, not a criterion): the zero group closes nothing at 0.1% / 0.5%. It holds by construction: about
  3,200 zero-group calibration incidents per draw vs about 3,400 needed for a zero-TP certificate at 0.1%, and a
  realized 2.7% at 0.5%.
S4 (implementation, not part of "stable"): by incident, every partition's any-group violation rate is <= delta plus
Monte Carlo noise (0.1 + 0.035 with 300 draws); a violation counts evaluation-sample noise too, so the closed counts
are read with it.
Otherwise the sentence names the partitions and criteria that fail. Organization-level draws are read for R2 / R3 but
are not part of the criterion (they test calibration-customer shift, which no partition of incidents addresses).

## 4. Expectations (written before the run)

- S1 and S3b hold for the log family. S2 may fail for D3-q / D4-q: they pool thin memory with deeper memory, so a
  pooled group can be certifiable (rough mixture estimate for D3-q's 1-304 group: about 1.1% under the global
  threshold), and their cost may be well below D4's; S3b then shows whether the 1-4 incidents inside such a group
  exceed alpha.
- Cross partition, incident draws, alpha 1%: the small-organization violation rate falls from 95% (D4) to at most 10%;
  the cross partition closes at least 3 points less than D4; the pruned cross variant shows how much of that is
  groups that cannot be certified rather than a smaller delta per cell.
- Organization draws: every partition's overall violation rate stays above 2 delta at alpha 1% (as F1 E4).

## 5. How the results are used

- The H5 depth-gradient sentence and Fig 3 state the partition robustness: "stable over 7 partitions" (limited to the
  shallowest non-zero vs deepest gradient, the price and the 1-4 bin) or the named failures.
- The cross partition is reported as a descriptive arm: does per-cell certification remove the small-organization
  excess, at what price. It is not chosen as a new policy on these numbers; any calibration-slice certificate with it
  would need its own note.
- Reported for every partition; none is selected.

## 6. Results and adopted wording (after the claim check)

Results: `results/partition_robustness.json` (the reproduction check of the stage-4 re-draws passed for incident and
organization draws; S4 holds for every partition and alpha). Expectations of section 4: right for the log family,
the anticipated quantile failures, the cross partition and the organization draws.

> "Partition robustness (development re-draws of train-proper out-of-fold scores, 300 by incident, alpha 1%
> throughout; grid and criterion fixed before the run; each partition certified alone with delta / b per group, so
> the D4 row here, delta / 4, is not the registered stage-4 policy). Under one global threshold, the shallowest
> non-zero group's realized TP share among closed is at least twice the deepest group's in every draw for all seven
> partitions. The three log-spaced partitions meet every pre-registered criterion: the gradient has no adjacent
> inversion in any draw; the per-group certificate costs 6.75 / 7.8 / 10.7 points of closed share against the global
> threshold (D4: 8.3); and incidents with 1-4 references exceed alpha in at most 1 of 300 draws, mainly because these
> certificates close almost none of them (2.4% / 1.6% / 0.2% of that bin). The stability criterion as a whole is not
> met. D3-q fails the price criterion (2.7 points, below half of D4's) and the thin-memory test; D4-q fails the
> thin-memory test; D5-q fails the adjacent-inversion clause of the gradient test. The thin-memory failures come from
> pooling. When the shallowest non-zero group extends to 304 (D3-q) or 93 references (D4-q), its certificate bounds the
> group's pooled risk, and the 1-4 incidents inside it are closed (54% / 32% of the bin) at a realized 1.7% / 1.1%,
> above alpha in 98% / 58% of draws. Their lower cost (2.7 / 5.4 points) comes from closing those incidents. When the
> group stops at 47 references (D5-q), this happens in 2% of draws. The D5-q inversion lies inside deep memory and is
> small: realized 0.28% for 305-1,730 references vs 0.33% for 1,731+, both far below alpha. It appears in 98% of
> incident draws but in 31% of organization draws, and the model's mean P(TP) among closed shows the same order (0.14%
> vs 0.31%). It therefore reflects which incidents the global threshold closes in each group, not miscalibration. The
> thin-vs-deep gradient and the several-point price of per-group certificates do not depend on the cut points.
> Protection of incidents with 1-4 references depends on the shallowest non-zero group not reaching deep memory: it
> held up to 47 references and failed from 93.
>
> The depth x organization-size cross partition removes the small-organization excess by closing less there. The
> < 200 group exceeds alpha in 0% of draws, against 98% under D4 on the same draws, and closes 14.5% of its incidents
> instead of 35.1%. The cross certificate costs 14.0 points against the global threshold, 5.8 more than D4. About 5.4
> of those come from the 5-49-reference cells: that bin closes 19.5% instead of 48.8%, and its < 200 and >= 2,000 cells
> close anything in only 11% and 15% of draws (post hoc, sections 7 and 8, incident draws: in the >= 2,000 cell the low end
> of the scores is low-risk in the pool - 0.08% / 0.13% / 0.27% TP among the cell's lowest-scored 10% / 25% / 50% - but
> its calibration part holds only about 1,300 incidents. At the most-closing development point with a TP share <=
> alpha / 2, the predicted calibration closed count is below the 477 a zero-TP certificate at delta / 12 needs, or the
> predicted rejection probability is below 0.5. All 254 uncertified draws fall in this sample-size category. In the
> < 200 cell (about 6,900 calibration incidents) the first readout's categories had no majority of the 266
> uncertified draws (97 no low-risk development point; 121 too few predicted calibration closings or too little
> predicted power; 48 enough of both, but the calibration test did not reject). A second readout, labelled as such and
> with its rule written before it was computed (section 8), finds one cause covering the first readout's categories:
> the cell's low-score risk is too close to alpha for its calibration size. Even if the TP share at every threshold
> were known exactly (the pool's own shares), the binomial test at delta / 12 would certify with probability at most
> about 0.40 (best point: 22% of the cell closed, pool TP share 0.49%, about 1,500 calibration closings), so no start
> chosen from development data could certify the cell in most draws; power 0.8 at that point would need 2.25 times the
> cell's calibration size. The same oracle power is 0.89 for the 200-1,999 cell (certified in 71% of draws) and 0.57
> for the >= 2,000 cell (certified in 15%), whose best point has an expected 481 calibration closings, just above the
> 477 a zero-TP certificate needs, and would need twice its calibration size for power 0.8.
> Four further readouts (sections 9-12, each labelled post hoc, with its rule written before it was computed) split
> the gap between this ceiling and the observed share into consecutive steps, taken in this order (another order would
> split them differently). Each value is the mean loss in certification probability over the 300 draws (negative =
> gain), with its Monte Carlo SE; every step except the last is beyond 2 SE of zero. The steps are: calibration size
> varying by draw; the start rule itself, applied to the pool's exact TP shares (a start only where predicted power is
> at least 0.5, then the point with the most expected closings, so the rule does not aim at the highest power);
> development-sample noise in the start; the realized calibration closed count; and re-drawing one finite pool. The
> last level, the certification probability given the development part and the realized calibration closed count,
> equals the observed outcome's expectation up to a binomial approximation, so the chain closes by construction
> (remaining term at most 0.021 in absolute value, within 1.1 SE). < 200: calibration size 0.00, start rule 0.40 (with
> exact TP shares the rule finds no start in any draw: the best power, 0.40, is below its 0.5 gate), development noise
> -0.14, a gain (SE 0.01: noisy development estimates open the gate in 44% of draws; mean power at those starts, over
> all draws, 0.14), closed count 0.01, finite pool 0.03 (SE 0.002); observed 0.11. 200-1,999: calibration size 0.00,
> start rule 0.11 (SE 0.001; it picks a point with more expected closings, at mean power 0.77 instead of the best
> 0.89), development noise 0.02 (SE 0.004), closed count 0.01, finite pool 0.03 (SE 0.003); observed 0.71. >= 2,000:
> calibration size 0.03, start rule 0.09 (SE 0.010; no start with exact TP shares in the 18% of draws with smaller
> calibration parts: at the mean calibration size the best point expects 481 calibration closings, barely above the
> 477 a zero-TP certificate needs), development noise 0.21 (SE 0.016; the certificate finds no start in 35% of draws),
> closed count 0.03, finite pool 0.04 (SE 0.002); observed 0.15. Below the ceiling, then, the < 200 cell loses mainly
> at the start rule's power gate, which with exact TP shares would never open; its 11% comes only from draws where
> development noise opens it. The 200-1,999 cell loses mainly because the rule trades certification probability for
> expected closings by design (the closings gained are not measured here). The >= 2,000 cell loses mainly to
> development noise; this is consistent with the arithmetic of its development part (about 2,800 of the cell's
> incidents per draw, with about one expected TP below the best point, so the development risk estimate there rests on
> zero to two TPs), which is not decomposed further. About 3-4 points in every cell come from re-drawing one finite
> pool: when the development part looks clean below the start, the pool's few TPs there sit in the calibration and
> evaluation parts more often. Independent samples would not have this effect, so by this readout's arithmetic (not
> simulated) the observed shares are about that much lower than such samples would give.) Sharing delta only
> among cells that get a start (pruned variant, 13.4 points) recovers 0.7 points. Under organization-level re-draws,
> every partition's closed set still exceeds alpha in 51-78% of draws (2 delta = 20%); no partition of incidents
> addresses calibration-customer shift."

All draws re-split one fixed pool with fixed out-of-fold scores: "x% of draws" is sampling variation within that pool.
Organization-draw costs against the global threshold are negative and are not quoted (the global threshold closes in
only about half of the organization draws).

## 7. Post hoc cause readout: why two 5-49 cells of the cross partition are seldom certified (before computing)

Section 6 left unread why the cells "5-49 x < 200" and "5-49 x >= 2,000" close anything in only 11% / 15% of incident
draws at alpha 1%. `python -m src.partition_robustness cause` -> `results/partition_robustness_cause.json`; incident
draws (the same 300, seed 0), alpha 1%, the cross partition's delta / 12 per cell; the cell "5-49 x 200-1,999" for
contrast. Per draw and cell: the certificate's outcome (certified / no start / start not rejected); on the
development part, the lowest realized TP share among closed over grid points closing at least 5% of the cell, and the
predicted calibration closed count there; a zero-TP certificate at alpha 1% and delta / 12 needs at least
ceil(ln(120) / -ln(0.99)) = 477 closed calibration incidents. Pool-level (descriptive): cell size, TP share, and the
realized TP share among the cell's lowest-scored 10% / 25% / 50%.
Reading fixed here, per cell: a draw without a certificate counts as "risk" if no grid point closing >= 5% of the cell
has development realized share <= alpha / 2, and as "sample size" if such a point exists but its predicted calibration
closed count is below 477 or its predicted rejection probability is below 0.5. The cell's cause is the category that
holds in the majority of its uncertified draws; if neither has a majority, the cause stays unread.

## 8. Second post hoc cause readout for the < 200 cell (after section 7 left it unread, before computing)

Labelled as a second attempt after the first rule gave no majority. The draws are incident-level random splits of one
pool, so clustering of TPs by organization adds no variance beyond sampling; what remains is whether the cell's
low-score risk is too close to alpha for its calibration size. `python -m src.partition_robustness cause2` ->
`results/partition_robustness_cause2.json`, cells as in section 7, alpha 1%, delta / 12 per cell.
- A: per cell, the cross-table of section 7's category x certificate outcome over the 300 draws.
- B (oracle power): on the whole pool, for each grid point of the cell's scores (closed shares 0.25%, ..., 95%), the
  pool realized TP share r and the expected calibration closed count m = closed share x the cell's mean calibration
  size; power = P(Bin(m, r) <= c(m)) with c(m) the largest TP count whose binomial p-value at alpha is <= delta / 12.
  P* = the maximum over grid points, with its closed share; and the calibration size the cell would need for power
  0.8 at the grid point of P* (smallest multiple of its size, in steps of 0.25).
Reading fixed here: if P* < 0.5 for the < 200 cell, its cause is "low-score risk too close to alpha for its
calibration size" (a single cause covering both categories of section 7), stated with P*, the risk at that point and
the needed calibration size; if P* >= 0.5 while the cell certifies in only 11% of draws, the failures come from the
development start or the walk, and the cause stays unread. The same B readout is reported for the two other cells.

## 9. Third post hoc readout: decomposing the gap between oracle power and observed certification (before computing)

Section 8 left unread why every cell certifies less often than its oracle power (0.40 vs 11%, 0.89 vs 71%, 0.57 vs 15%).
`python -m src.partition_robustness cause3` -> `results/partition_robustness_cause3.json`; the same three cells, the
same 300 incident draws, alpha 1%, delta / 12 per cell. Four levels, each a mean over draws:
- L0: the section-8 oracle power (pool TP shares, mean calibration size, best grid point);
- L1: the same oracle with each draw's actual calibration size of the cell (best grid point per draw);
- L2: the power at the start the certificate actually picks on that draw's development part (src.group_close.start_index),
  evaluated with the pool's TP share at that threshold and the draw's calibration size (0 for a draw with no start);
- L3: the observed share of draws certified.
Components: calibration-size variation = L0 - L1; start chosen on development data = L1 - L2; residual = L2 - L3 (the
calibration sample's own TP count around the pool share, which L2 averages over), with a Monte Carlo SE from the 300
draws (SE of the mean of the per-draw difference between the L2 power and the certified indicator).
Reading fixed here: if the residual is within 2 SE of 0 in a cell, the decomposition of that cell is complete and the
gap is stated as the two components; the larger one is named as the main source. If the residual is beyond 2 SE, the
residual stays unread for that cell.

## 10. Fourth post hoc readout: the residual of section 9 (before computing)

Section 9 left the >= 2,000 cell's residual (L2 - L3 = 0.089, SE 0.020) unread. L2 used the expected calibration
closed count at the start threshold (pool share x calibration size); the certificate sees the realized count, and
this cell's start sits near the 477 a zero-TP certificate needs, below which certification is impossible.
`python -m src.partition_robustness cause4` -> `results/partition_robustness_cause4.json`, the same cells and draws.
L2b = the power at the development-chosen start with the draw's REALIZED calibration closed count at that threshold
and the pool's TP share there (0 without a start). Split of the residual: closed-count realization = L2 - L2b;
TP-count realization = L2b - L3, with the Monte Carlo SE of the per-draw difference (L2b power minus the certified
indicator). Reading fixed here: if L2b - L3 is within 2 SE of 0 in every cell, the residual is the closed-count
realization and the decomposition is complete for all three cells; otherwise the remaining part stays unread for
that cell.

## 11. Fifth post hoc readout: selection on a finite pool (before computing)

Section 10 left part of the >= 2,000 cell's residual unread (L2b - L3 = 0.061, SE 0.019). Below its start thresholds
the whole pool holds only a few TPs (TP share about 0.1%); the start is picked where the development part looks clean,
so the few TPs of that region are then more likely to sit in the calibration and evaluation parts (draws re-split one
finite pool). `python -m src.partition_robustness cause5` -> `results/partition_robustness_cause5.json`. L2c = as L2b
(realized calibration closed count at the development-chosen start), but with the TP share at that threshold among
the cell's non-development incidents of the draw instead of the whole pool. Selection component = L2b - L2c;
remaining = L2c - L3 with its Monte Carlo SE. Reading fixed here: if L2c - L3 is within 2 SE of 0 in every cell, the
gap is fully decomposed (calibration-size variation, development start, realized closed count, finite-pool selection,
TP count); otherwise the remaining part stays unread. Finite-pool selection would not exist in an unbounded tenant
population; it is a property of re-drawing one pool.

## 12. Sixth post hoc readout: start rule vs development noise, and SEs of every step (before computing)

The section-9 step L1 -> L2 mixes two things: the start rule itself (a start only where predicted power >= 0.5, then
the point with the most expected closings; `src.group_close.start_index`) and development-sample noise. L1 is the
best power over the grid, which the rule does not aim at. `python -m src.partition_robustness cause6` ->
`results/partition_robustness_cause6.json`, same cells and draws. New level L1r: per draw, `start_index` applied to the
cell's whole pool (exact TP shares) at the draw's calibration size, and the power at that start (0 without a start).
Steps, each with the Monte Carlo SE of its per-draw difference: calibration size L0 -> L1 (L0 is fixed, so its SE is
that of L1), start rule L1 -> L1r, development noise L1r -> L2, realized closed count L2 -> L2b, finite-pool selection
L2b -> L2c, remaining L2c -> L3. The means of L1, L2, L2b, L2c, L3 must reproduce sections 9-11 exactly. Reading fixed
here: in each cell, the start-rule and development-noise steps are reported with their SEs; the larger in absolute
value is named as the main part of the start step if it exceeds the other by more than 2 SE of their difference,
otherwise both are named. The last step closes by construction (L2c is the certification probability given the
development part and the realized calibration closed count, up to a binomial approximation), so "complete" describes
the chain, not a finding.
