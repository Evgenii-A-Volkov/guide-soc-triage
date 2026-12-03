# Stage 4, F1 pre-registration: auto-closing with a guarantee per memory-depth group

Status: a design note written before the runs it describes; it was not committed separately before them (the order
is recorded in the working log and the file times). Written on 2026-12-02, before the per-group thresholds of this file were computed on the official calibration slice
and before any per-group quantity of the new policies was read on the official test. Code: `src/group_close.py`.
Order of runs: `design` (development, done before this file) -> `redraws` (development, the primary evaluation) ->
`certify` (calibration slice; thresholds written once to `results/group_close_registered.json`) -> `posthoc`
(official test).

## 1. Question

The stage-3 guarantee is marginal. On the official test at alpha 1%, closed incidents were 5.6% TP when their
(organization, detector set) pair had no graded history and 0.53% when it had 50 or more references (post hoc,
`results/auto_close_posthoc.json`). Can the promise be made per group of incidents, so that it also holds where
memory is thin, and what does that cost in closed share? Is a one-line rule ("close only where memory is deep, send
the rest to analysts") as good?
Prior work: ATTEST (Malik and Javaid, Kaggle notebook awasim/attest-zero-day-threat-hunting-with-guarantees,
unpublished paper) gives group-conditional and simultaneous (PAC) guarantees on GUIDE for the miss rates of
prediction sets, with groups by ATT&CK tactic, kill-chain stage and incident size. Here the controlled risk is
closure precision (TP share among auto-closed incidents) and the groups are memory depth and organization size.

## 2. Uses of the data before this file

- Official test: read for auto-closing in stage 3 (registered run and post hoc readouts by memory depth and
  organization size). Every official-test number of F1 is therefore post hoc. The motivation for the depth partition
  came from those post hoc numbers.
- Official calibration slice: labels used in stage 3 for the global LTT thresholds, the per-organization (Mondrian)
  thresholds of five large organizations and the per-organization realized-risk table. No per-group quantity of
  this file has been computed on it. Reusing it for a new certificate is valid for that certificate as long as the
  hypotheses (groups, grid, start) do not depend on its labels; they come from train-proper OOF only. Because stage-3
  and F1 certificates share the calibration labels, "both hold" has probability >= 1 - 2 delta; this file does not
  choose between the global and the per-group policy on calibration numbers (both are reported).
- Train-proper OOF (development): `design` (group sizes, per-group calibration of the score, reliability) and one
  exploratory incident-level and one organization-level draw of all policies (timing check). The constants below were
  set before those draws and were not changed after them.

## 3. Groups (both partitions named here; both certified, union bound)

- depth: visible (OrgId, detector set) references 0 / 1-4 / 5-49 / 50+. OOF rows: references in the other four folds
  (checked equal to the memory the OOF score used, `memory_nested<k>`); calibration and test rows: all train-proper
  references minus the incident's own alert component (the blind memory of the registered score, checked against
  `memory_official.parquet`). OOF rows see about 80% of the references calibration rows see.
- size: labeled reference incidents of the organization < 200 / 200-1,999 / >= 2,000 (OOF rows: other folds).
- delta = 0.1 in total; delta / 2 per partition; delta / 8 per depth group and delta / 6 per size group. With
  probability >= 0.9 over the calibration draw, every group of both partitions has population TP share among
  closed <= alpha (if calibration and future incidents are i.i.d.). The statement is per group and simultaneous;
  it still says nothing per organization or day.

## 4. Procedure per group (src/group_close.py certify_dev)

Grid: quantiles of the group's development scores at closed shares 0.25%, 0.5%, ..., 95% (label-free). Start: from
labeled development data (train-proper OOF for the real certificate; a disjoint development part in each re-draw):
the grid point with the largest expected number of closed incidents at the first test (predicted probability of
rejection on a calibration set of the group's size x development closed count; development risk at that point,
expected calibration closed count, exact binomial), among points with predicted rejection probability >= 0.5 (rule
changed after the first development re-draw run, section 10). Fixed sequence from the
start toward more closing; stop at the first non-rejection; no start point -> the group closes nothing
("uncertifiable", an allowed outcome). Reason for a new start rule: in thin groups the lowest scores hold confident
TPs (OOF: the lowest 0.5-2% of the 1-4 and 5-49 groups are 0.3-0.6% TP), so the stage-3 start from the lowest
scores stops at its first step.
Alphas 0.1%, 0.5%, 1% (stage 3). Score: lgbm_tuned base+memory (OOF for development; the blind calibration / test
scores of stage 3 for `certify` / `posthoc`).

## 5. Policies (same draws, same incidents)

global s3 (stage-3 rule), global dev (one threshold, development start), depth groups, size groups, deep only 5 and
deep only 50 (one threshold certified on calibration incidents with >= 5 / >= 50 references, thinner memory never
closed), hard rule (>= k references and none TP; k chosen on calibration, no guarantee).

## 6. Primary evaluation: re-draws of train-proper OOF (636,397 incidents)

Each draw: calibration 70,711 / development 150,000 / evaluation the rest; 300 draws by incident and 300 by
organization (whole organizations go to one part; the parts then vary in size). Readouts per policy and alpha:
share of draws with realized TP share among closed > alpha overall, per group of both partitions, and in any group;
mean closed share and TP loss share; mean realized share per group. By-incident draws check the implementation and
power (exchangeable by construction); by-organization draws check what happens when calibration customers differ
from deployment customers.

## 7. Expectations (scored after the run)

- E1 (by incident): depth groups and size groups keep every group's violation rate <= its delta_g plus Monte Carlo
  noise (<= 0.035 with 300 draws) and the any-group rate <= 0.05 + noise (union bound gives 0.05 per partition).
  global s3 and global dev violate in group 0 and in 1-4 in >= 90% of draws at alpha 0.5% and 1%.
- E2: groups 0 and 1-4 are uncertifiable (close nothing) in >= 90% of by-incident draws at alpha 0.1% and 0.5%.
- E3 (cost, by incident, alpha 1%): depth groups close 4-10 points less than global s3; deep only 5 closes more than
  depth groups but violates in group 5-49 in >= 50% of draws (one threshold over 5-49 and 50+ is again marginal);
  deep only 50 closes >= 5 points less than depth groups.
- E4 (by organization): every LTT policy's overall violation rate exceeds 2 delta (0.2) at alpha 1%, and the
  per-group rates in the 50+ group exceed 2 delta_g. If so, F2 (cluster-robust LTT) is run next (bounded); if not,
  F2 is one paragraph.
- E5 (calibration slice, `certify`): depth group 0 certifies nothing at any alpha; 50+ certifies at all three.

## 8. Post hoc (official test)

The certified per-group thresholds applied to the official test: closed share, realized share per group with exact
and org-cluster intervals, TP loss share, next to the stage-3 global threshold. Labelled post hoc everywhere.

## 9. Wording rules

Never "guaranteed <= alpha per organization", "fails for new customers", "the promise breaks". A group
certificate is "with probability >= 90% over the calibration draw, every depth / size group's TP share among closed
is <= alpha, for incidents exchangeable with the calibration set".

## 10. Change after the first development re-draw run (before any calibration-slice certificate)

The first full re-draw run (300 + 300 draws, train-proper OOF only) used a start at the most lenient grid point with
predicted rejection probability >= 0.8. By construction that start fails at its first test in about one draw in five
(the group then closes nothing): by incident, the single-threshold variant closed nothing in 17-23% of draws and the
5-49 group in about 25%. A check on 60 further development draws compared targets 0.8 / 0.95 / 0.99 and the rule
"largest expected closed count at the first test" (rejection probability x closed count); the last closed the most
with no per-group violation (alpha 1%, depth groups: 66.0% closed; 5-49 certified in 97% of draws) and is now the
rule. The expectations of section 7 are unchanged and are scored on the rerun. The first run's file is kept as
results/group_close_redraws_v1.json.

## 11. Results in brief and F2 (added after the runs)

- E1, E2, E3, E4, E5 scored right (development re-draws; calibration slice). Incident-level re-draws are exchangeable
  by construction: they check the implementation and power, not deployment validity.
- Added after review, decided on development data: a "depth groups pruned" policy (the partition's delta / 2 shared
  only among groups whose development data gives a start) and violation rates among the draws that close anything.
- F2 (src/cluster_close.py): organization-level re-draws exceed alpha for every incident-level certificate (35-71% of
  draws at alpha 1%, 68-93% of the draws that close anything). A design-effect binomial (intra-organization
  correlation from development data by a one-way ANOVA estimator fitted monotone in the threshold, cluster sizes from
  the calibration set, per grid point) brings the any-depth-group rate to 0.7% at alpha 1% while closing 16% instead
  of 45%; a fixed threshold whose pool share is 0.8% exceeds 1% on the evaluation part in 3-4% of organization draws
  (evaluation-side noise floor). On the official calibration slice, whose large organizations contribute hundreds of
  incidents each, the per-group design-effect certificate closes nothing: the effective number of organizations, not
  of incidents, limits what can be certified when customers differ. Two earlier F2 versions (design effect measured on
  the development set directly; one grid point) are kept with suffixes _v1 / _v2 and described in the module
  docstring. A heuristic correction, not a finite-sample guarantee.
