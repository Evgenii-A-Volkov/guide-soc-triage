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
