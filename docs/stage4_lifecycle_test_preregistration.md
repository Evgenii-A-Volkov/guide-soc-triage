# Stage 4, LIFECYCLE: pre-registration of the run on the official TEST streams

Written on 2026-12-03 after the development work of iterations 1 and 2 (docs/stage4_lifecycle_design.md sections 1-9)
and BEFORE any lifecycle quantity was computed on a test label. The commit that adds this file is pushed before
`python -m src.lifecycle test_run` is run once. One run, no re-runs; any later readout is post hoc. The run refuses to
start with modified tracked files or without a commit hash, writes the hash into results/lifecycle_test.json, prints
nothing before the result files are written, and is run without `python -O` (its guards are asserts).

## 1. What this run is

GUIDE's official test split is an incident-level split of the same organizations and the same days as train. The run
therefore re-samples the development EVENTS with new incidents (the organization-wide burst of organization 85 is
present in the test split on the same day). It tests whether the lifecycle results hold under incident re-sampling and
with streams 0.48 times as thick (302,701 test incidents of organizations in the folds vs 636,397 development stream
incidents). It is not a test of the monitoring on new failure events; that evidence is the injection study of
iteration 2 (development).

## 2. Uses of the data before this file

- Development (train-proper only): iteration 1 (results/lifecycle.json), failure analysis (lifecycle_posthoc.json),
  iteration 2 (lifecycle_law, _forecast, _forecast_split, _a2, _detector, _trigger_posthoc, _b.json), dry runs of this
  run's code on the development streams (lifecycle_c_devcheck.json: reproduces development exactly) and on development
  streams thinned to the test volume (lifecycle_c_devcheck_thin.json: the basis of the expectations in section 5).
- Smoke tests of the test path with every test label replaced by a synthetic draw (no test label read; they read the
  test incidents' structure: rows, days, links, features, volumes - 190 organizations with >= 300 test incidents).
  The first (development class shares, ~21% TP) switched on no organization, so it exercised only the code before
  switch-on; the second (TP share 0.1%, results/lifecycle_c_smoke.json and _orgs.csv.gz) switches organizations on
  and runs the closed loop, audits, scope rule, switch-off test and the primary metric on the test structure.
- Official test, earlier uses: stages 1-2 final models scored once (`python -m src.final test`, results/final_test.json),
  stage 3 registered auto-closing readouts (incl. per organization), the F1 / F2 post-hoc readout
  (results/group_close_posthoc.json), and the F3 organization-protocol test column. No lifecycle quantity has been computed on a test label.
- The independent reviewer, during the iteration-2 plan review, read test-split daily TP counts of organizations 85
  and 174 and test TP shares of organizations 85, 174, 43, 11, 18, 92 and 220 (recorded in the notes).

## 3. Design (frozen at the commit of this file)

- Streams: for each organization fold (fold_org, seed 0), the official-test incidents of its organizations;
  organizations never in train (at most 5 test incidents each) are excluded. Own memory = the organization's earlier
  test labels only, past-only (run-time guards: every stream row is a test row; no within-organization key spans
  organizations). Other customers = the train-proper pool of the other folds (primary) and, as an arm, the same pool
  past-only.
- Thresholds (from development open-loop scores; p_TP grid lambda_1 < lambda_2 < lambda_3 per fold; global = the
  threshold certified on the other folds):
  - alpha 1%: fold 0 {0.000159087, 0.00166126, 0.00808629}, 1 {1.94939e-05, 0.00112737, 0.00752044}, 2 {9.60004e-06,
    0.000935436, 0.00649397}, 3 {5.85169e-07, 0.000923885, 0.00649296}, 4 {2.4258e-06, 0.00108186, 0.00884344};
    global = lambda_3 in every fold.
  - alpha 5%: fold 0 {0.00808629, 0.0693883, 0.231795}, 1 {0.00752044, 0.0639735, 0.24693}, 2 {0.00649397,
    0.0628536, 0.240058}, 3 {0.00649296, 0.0642246, 0.228178}, 4 {0.00884344, 0.0826822, 0.260925}; global = lambda_3.
- Switch-on: betting, fixed sequence strict to loose, c = 0.9 at alpha 1% and 0.5 at 5%, delta 0.1 (iteration 1; the
  A2 rule kept it).
- Monitoring (selected in iteration 2; the choice follows from the audit budget): audits eps 5%, scope rule m = 1
  (close only detector sets with at least one graded label before switch-on), switch-off test with the law bet grid
  (alpha 1%: 0.01, 0.03, 0.09, 0.27, 0.81, 2.43, 7.29, 21.9; 5%: 0.01 ... 2.43), closed loop. Reference: iteration-1
  closed loop (eps 0, m = 0). No label-free trigger (the version-2 detector does not separate in general).
- Comparators (primary pool): global threshold from day one (open and closed loop), daily peeking, Bonferroni-daily,
  fixed-n (open loop). Seed 0 for every random draw (iteration-2 development used seeds 10+; with seed 0 the selected
  monitor misses 175 instead of 178 development TPs at 1%).
- Bands by TEST volume: < 100, 100-299, >= 300 incidents, all.
- Known development events stratum (reported apart, every headline also without it): the organizations whose test
  numbers the reviewer read (85, 174, 43, 11, 18, 92, 220), those significantly over alpha in any development
  configuration (43, 85, 92, 174), the top-3 missed-TP organizations per alpha (85, 18, 92; 11, 174, 43), and those over
  1% in development (33, 201): {11, 18, 33, 43, 85, 92, 174, 201, 220}. Secondary readout (design note section 9 C:
  "any development organization with a burst"): also without the organizations with development burst days in the
  version-2 detector readout (results/lifecycle_detector.json, burst_days_by_org: 8 organizations at 1%, 62 at 5%).
- Output: results/lifecycle_test.json and the per-organization table of every run and arm
  (results/lifecycle_test_orgs.csv.gz: organization, incidents, switch-on / switch-off day, certified threshold, labels
  at switch-on, closed, closed TPs, missed TPs, audits), so that every clause is scored and any later readout needs no
  second run.

## 4. Primary metric and rules

PRIMARY: selected monitor minus iteration-1 closed loop, missed TPs (closed and never audited) per 1,000 incidents,
all organizations, with an org-cluster bootstrap 95% interval; reported with and without the stratum. alpha 1% is
primary unless fewer than 30 organizations of the >= 300 test band switch on under betting (open loop); then the 1%
readout is declared underpowered and 5% becomes primary. Secondary, per policy: switched-on share, TP share among closed
with an org-cluster interval (oracle readout), organizations significantly over alpha (exact binomial, Holm over the
organizations that close), closed share, workload (graded + audited per 1,000 incidents), audits per 1,000. The
missed-TP share among post-switch TPs is not compared across policies whose switched-on sets differ.

## 5. Expectations (scored after the run; numbers from the thinned development run in brackets)

T1. Betting, alpha 1%, >= 300 test band: 20-40% switch on [30%, 58 of 193]; none with fewer than 255 would-be-closed
    labels at lambda_1 at switch-on (elig_at_on in the per-organization table).
T2. Betting, pooled TP share among closed (>= 300 band, open loop) <= 1% with the org-cluster upper bound <= 1.5%, with
    and without the stratum [0.16%, 0.03-0.43%].
T3. Global from day one, all organizations, open loop: more organizations significantly over 1% (Holm) than betting
    [18 vs 1].
T4. PRIMARY: selected minus iteration-1 closed loop < 0 with the interval's upper bound < 0, at both alphas, all
    organizations [1%: -0.095 (-0.18, -0.02); 5%: -0.73 (-1.18, -0.45)]; and without the stratum [-0.053 (-0.11,
    -0.008); -0.69 (-1.10, -0.38)].
T5. alpha 1%: peeking switches on at least as many organizations as betting; Bonferroni-daily and fixed-n fewer
    [64 / 58 / 40 / 43].
T6. Past-only pool arm: betting switched-on share within 3 points of the primary pool at 1% [61 vs 58 of 193].
T7. alpha 5%: betting (open loop) switches on > 50% of the >= 300 band [77%]; its pooled TP share among closed <= 5%
    [0.43%]; global closed loop, all organizations, has a pooled TP share among closed above that of the selected
    monitor (all organizations) [5.8% vs 0.36%].
T8. Organization 85 (descriptive, the re-sampled burst): under the selected monitor at 1% it switches on before its
    burst day and the burst's closed TPs are mostly missed (the label-delay floor) [thinned: on day 6, not switched
    off, 64 missed]; its numbers are reported.

## 6. Caveats

Same events re-sampled (section 1); oracle readout; 17-day window; label visibility the day after the incident's last
day is an assumption of the simulation (no grading times in GUIDE); per-organization guarantee under the step-wise
null only.
