# Stage 4, F4: a novelty gate next to auto-closing - design (committed before any F4a number)

Question. Auto-closing closes the incidents with the lowest P(TP). A novelty gate would send a closed incident to an
analyst when it looks new, whatever its P(TP) ("something new -> analyst"), and would never be fed into the
supervised model as a feature, so it keeps its own view of "normal". Does such a gate remove more closed TPs than the
simplest alternative with the same cost, a stricter threshold?

Prior work. ATTEST (Kaggle, awasim) ranks incidents with benign-only conformal p-values and evaluates
leave-techniques-out hunting. Isolation Forest: Liu, Ting and Zhou, ICDM 2008. The increment here is the comparison at
equal closed share against a stricter threshold, the memory (familiarity) inputs, and the feedback loop of F4b.

## 1. What is already known (F4-0, development only; results/novelty_bar.json, `python -m src.novelty bar`)

Development pool: 636,397 train-proper incidents scored out of fold by lgbm_tuned base+memory (official CV,
alert-component folds, nested memory). Closed set at alpha: Learn-then-Test threshold with the pool as calibration
(alpha 1%: lambda 0.0819, 74.1% closed, 4,524 TPs = 0.96%; alpha 5%: lambda 0.801, 83.0% closed, 25,974 TPs).

- The stripe (the n closed incidents with the highest scores, just below lambda) is the bar. At 1% it holds 7-9% TPs
  for 0.25-5 points of the pool; 5 points hold 55% of the closed TPs. At 5% it holds 80% (0.25 points) to 35% (10).
- No simple label-free flag beats the stripe at equal size. Entity-novelty flags and "(org, detector set) with fewer
  than 5 references" lose significantly at both levels. "(org, detector set) unseen" and "detector set unseen" are
  inconclusive at 1%: their positive point estimate is one organization (OrgId 84, 874 TPs on detector set 68 in one
  fold). That burst looks unseen only because the folds are alert components: from past-only memory (labels a day
  old) 3 of its 1,238 incidents are unseen. The same flags from past-only memory lose significantly. At 5% every flag
  loses significantly.
- Within the same memory depth, an incident with a wholly new entity family has about twice the TP share of one whose
  values were all seen (50+ references: 0.50 vs 0.30%; 5-49: 1.67 vs 0.87%). That is a weak relative signal, far
  below the stripe in absolute terms, and the score already uses these counts.
- The "novelty share" ranking was not tested as a ranking: 66,023 closed incidents tie at share 1.

So the prior for a label-free gate is low. F4a is run once, with fixed settings, and stops if the bar is not met.

## 2. F4a: gate table on the development pool (out of fold)

Scores (each fold k scored by a model fitted on the other four folds' train-proper incidents; no search, no tuning):

| arm | training rows | inputs | labels used |
|---|---|---|---|
| (i-c) | non-TP incidents (BP + FP) | content | to choose rows (semi-supervised) |
| (i-cf) | non-TP incidents | content + familiarity | to choose rows |
| (ii-c) | all incidents | content | none |
| (ii-cf) | all incidents | content + familiarity | none (familiarity counts graded references) |
| (iii) | - | familiarity rules of F4-0 (carried, not rerun) | none |
| (iv) | all incidents | content (lgbm__base OOF P(TP), existing) | supervised reference |

- Isolation Forest: scikit-learn IsolationForest, 300 trees, max_samples "auto" (256), random_state 42, median
  imputation fit on the training rows; anomaly score = -score_samples (the settings of the existing semi-supervised
  row in src.models).
- content = the 220 label-free incident features of features_schema.json (no ids, no memory).
- familiarity = m_*_n_log and m_*_keys_hit of every memory block (orgsig, detset, 8 within-org and 8 cross-org entity
  families) from memory_nested<k>, the memory the score saw. No rate, TP or FP aggregate.
- (iv) is supervised: it shows how far a label-free gate is from a second, content-only opinion; it is not a
  candidate for the stop rule.

Gate. Flag the top n of the closed set by the gate score, for n at 0.25, 0.5, 1, 2, 3, 5, 7.5, 10 points of the pool;
lambda is held fixed (fixed-lambda removal; F4b uses a continuous lambda multiplier instead).

Comparison (primary): TPs among the n flagged minus TPs among the stripe of the same n; organization-cluster
bootstrap 95% interval of the paired difference (Poisson weights on organizations, 1,000 draws, sets held fixed).

Decision rule. A gate BEATS THE STRIPE if, at alpha 1% or 5%, at some n in [0.5, 5] points, the interval lies
above 0 AND the difference stays positive without the single most influential organization and without the single
most influential alert component. With 5 rates x 2 levels x 4 IF arms this rule is lenient toward the gates, so a
negative result is robust; a positive one is checked on LOTO before it counts.

STOP RULE. If no IF arm beats the stripe: record the negative result ("on development data a stricter threshold
dominates a label-free novelty gate at equal closed share"); no autoencoder, no IF variants, no novelty gate in F4b
(F4b keeps only the dynamic-scope arm).

Secondary readouts (descriptive, named after F4-0 showed concentration): T1 the largest single-org closed TP count
and its share; T2 organizations with >= 20 closed incidents whose closed TP share is above alpha (one-sided exact
binomial, Benjamini-Hochberg at 0.05); T3 the difference without the top organization / component - each for no gate,
gate and stripe. Within the closed set: TP-vs-rest ROC-AUC of each gate score next to the supervised score's own.
Every familiarity-based readout carries its past-only (memory_delay0) counterpart.

Test data: none. One pre-registered official-test column only if some arm beats the stripe on development data and
on LOTO; the org-84 component (359 test incidents unseen under blind memory) would repeat there and is not a
replication.

## 3. Later parts (each gets its own addendum to this note before it runs)

- LOTO (leave one technique / Category out): the honest setting for "new". Trivial bar = "detector set unseen ->
  analyst". First readout: does the supervised model close held-out incidents at all. Held-out incidents stay out of
  training, calibration and memory; T1078 / T1566 reported separately; technique-cluster intervals.
- F4b (lifecycle closed loop, development streams only, alpha 5% primary): dynamic scope (post-switch graded /
  audited / flagged incidents join the seen set; an (org, set) becomes closable after m grades). A novelty gate only
  if F4a passes. Familiarity is not a separate arm: dynamic scope covers it.

## 4. Commands

    python -m src.novelty bar        # F4-0
    python -m src.novelty deciles    # descriptive: OOF vs calibration slice score deciles
    python -m src.novelty gates      # F4a (added after this note is committed)

## 5. F4a result (appended after the run; sections 1-4 above are unchanged)

Run once at the design above (`python -m src.novelty gates`, results/novelty_gates.json). The `gates` code was written
after this note was committed (commit ff6ff8f) and follows section 2. The stop rule fired.

On the development pool (636,397 train-proper incidents scored out of fold under the official alert-component folds;
closed sets at alpha 1% and 5%), none of four Isolation Forest gates removed more closed TPs than a stricter threshold
removing the same number of incidents. The gates were fit on non-TP incidents (semi-supervised) or on all incidents
(label-free), on content only or on content plus familiarity counts, with one fixed configuration and out-of-fold fits.
Every gate removed significantly fewer TPs at every size from 0.25 to 10 points of the pool (organization-cluster 95%
intervals below zero; alpha 1%, 5 points: 336-372 vs 2,497 TPs).

The gate scores are close to independent of TP status. Over the pool their TP-vs-rest AUC is 0.50-0.55. Inside the
closed set at alpha 1% it is 0.55-0.57 (0.54-0.61 with organization 84, whose unseen-looking burst is a fold artifact),
against 0.88-0.89 for the model's own score. Fitting on non-TP incidents barely changes the ranking (Spearman
0.94-0.97 with the all-incident fit).

A content-only LightGBM used as a second opinion ranks closed TPs better than any Isolation Forest (0.64 vs at most
0.57 without organization 84). It also loses to the stricter threshold at every size.

The earlier semi-supervised Isolation Forest row (src.models iforest, TP-vs-rest AUC 0.77) differs from the matching
arm here (0.55) only by 162 label-derived memory columns (grade rates and per-key TP/FP aggregates). Its TP ranking
came from those columns, that is from label memory, not from novelty.

This tests novelty on incidents like the training data. Whether the model auto-closes incidents of techniques it never
saw is a separate question (LOTO, a descriptive readout; no gate is run there unless the trigger in its addendum fires).

Consequences (section 2 stop rule): no autoencoder, no Isolation Forest variants, no novelty gate in F4b; F4b keeps
only the dynamic-scope arm.

## 6. Addendum (b): leave one technique / category out (LOTO) - written after the feasibility table, before the run

Feasibility (`python -m src.novelty loto_feasibility`, results/novelty_loto_feasibility.json, descriptive). A group =
the train-proper incidents with a MITRE technique column (41 in the feature vocabulary) or an alert category (20) on
any alert. If a group is removed, how many of its incidents keep a detector set that another incident (any org, any
fold) has? For most groups, under 3% (T1078 0.05%, T1566 0.2%, InitialAccess 0.5%, Exfiltration 0.03%).

In GUIDE a technique is close to a detector, nearly by definition. Detector -> category is one-to-one for 7,799 of
7,813 detectors. A group keeps a seen detector set almost only through three "umbrella" detectors (3, 36, 44) that
carry 13-15 categories each. Among the still-seen incidents, detector 3, 36 or 44 is present in 99.9%
(SuspiciousActivity), 98.8% (Discovery), 100% (UnwantedSoftware), 99.9% (Malware) and 100% (Ransomware) of them. So
those groups are one scenario, not independent techniques: an umbrella detector the model was trained on, emitting a
category it never saw. T1204 is the only group with a residual on ordinary detectors (inconsistent technique tagging).
The table counts references in any fold; the run's rules use the other folds only, so in the run they flag somewhat
more than the table suggests.

A held-out technique or category is itself a visible, label-free tag. The rule "a tag with no graded reference ->
analyst" catches every held-out incident by construction. LOTO by a visible tag therefore cannot motivate a learned
gate, and the stop rule of section 2 already ruled one out. What the run adds is one descriptive row on SOC value: how
much of a never-seen group the auto-closer alone closes, and what a routing rule costs on everything else.

What runs (no gate):
- Groups: tech_T1566 (phishing; the degenerate case, 23,437 TPs, 28% TP), cat_SuspiciousActivity (the
  umbrella-detector case, 8,030 TPs with a still-seen set), tech_T1204 (the tag-inconsistency case, 120). Other
  groups are not run: Discovery / UnwantedSoftware / Malware / Ransomware repeat the umbrella case with few TPs;
  InitialAccess removes 42% of the pool and overlaps T1566; T1078 is degenerate like T1566.
- Score per group ("held out"): out of fold over the official folds. For fold k, lgbm_tuned (results/tune_lgbm.json
  settings) is fit on the train-proper incidents of the other folds that do not carry the group. Memory is rebuilt with
  the group's incidents and fold k apply-only, so the group is never a reference for training rows or scored rows.
  The group's own tech_ / cat_ column is all-zero in training, and so are the columns of detectors used only by the
  group; the trees cannot use them. Detectors the group shares (e.g. the umbrella detectors) stay in training.
- Checks before the run: the memory rebuild reproduces memory_nested<k> exactly with nothing removed (max difference
  0); the full refit with nothing removed reproduces the official OOF P(TP) of fold 0 (results/novelty_loto_null.json).
- Paired control ("seen"): the same incidents under the official OOF score. "Held out" removes the group from training
  rows AND memory; the two are not separated.
- Operating point: for each score, the LTT threshold certified with the pool OUTSIDE the group as calibration, at alpha
  1% and 5% (the development operating point of section 1), applied to the group.
- Readouts per group and alpha: closed share of the group, closed TPs, TP loss share, TP share among the group's closed
  incidents with an organization-cluster interval; held-out minus seen closed TPs with a paired organization-cluster
  interval. Routing rules from the LOTO references: detset (detector set unseen), tag (some tech_ / cat_ column
  unseen), either. For each: the share of the group it catches, and its COST outside the group (share of the other
  incidents and of their closed set it flags, and the TPs among those). Residual after "either" = empty by
  construction (reported as a check). Residual after "detset" alone = descriptive only.
- Development data only. No test column.

## 7. Addendum (c): F4b - dynamic scope in the lifecycle closed loop (written before any F4b number)

What is left of F4b. The stop rule of section 2 removed the novelty gate. What remains of the original F4b feedback loop is
its literal form. The lifecycle closed loop already feeds the grades of analyst-handled and audited incidents back into
the organization's memory (only closed, unaudited incidents are hidden). What it does not do is let the closing SCOPE
grow.

The selected monitor is lifecycle iteration 2 (docs/stage4_lifecycle_design.md section 9 B): betting switch-on, audits
eps 5%, law bet grid, scope rule m = 1. Under it an organization may close only detector sets with at least one graded
label visible before its switch-on day, and that set list is frozen there (src/lifecycle.py simulate: `seen` is updated
only while the organization is pre-switch). A detector set that first appears after switch-on is never closed.

On the development streams that rule costs closing (results/lifecycle_b.json, eps 5%):
- alpha 5%: closed share 45.8% with m = 0 vs 41.2% with m = 1; missed TPs 2.92 vs 1.90 per 1,000 incidents (1,860 vs
  1,212). Implied cost of the extra closing about 0.022 missed TPs per extra closed incident; the marginal set holds
  about 2.3% TPs.
- alpha 1%: 24.2% vs 22.6%; 251 vs 178 missed TPs.

Arm. DYNAMIC scope m: an (org, detector set) is closable if it had at least one graded label visible before switch-on
(the frozen m = 1 rule, unchanged) OR it has at least m graded labels counted over the whole stream. Graded labels are
those of incidents left to analysts; closed incidents never count, and they are in scope already. Grades of any
class count, as in the frozen rule. Everything else is unchanged: the pre-switch counting and switch-on are identical
in every arm (on_day asserted equal), and so are thresholds, audit draws, the switch-off test and scores.
- m = 1 PRIMARY. m = 3 and m = 5 secondary, with Holm over the three for the main test.
- Nested by construction: every arm closes at least what frozen m = 1 closes on the same day and state.

Comparators on the same streams and seeds: frozen m = 1 (the selected monitor) and frozen m = 0 (no scope rule), both
re-run with the same code path, so that every arm is paired.

Data: the lifecycle development streams only (organization folds, train-proper). The lifecycle test streams were spent
by the registered run, so no test exists for this question and the result is in-sample. alpha 5% PRIMARY (where the
scope rule costs most). alpha 1% descriptive (the m0-m1 gap is 73 TPs; any test there is underpowered). Inherited from
B: injected labels change no features, so scores react to an injected TP only through the recomputed within-org chain.

Readouts per arm (as the lifecycle B readout):
- closed share; TP share among closed (organization-cluster interval);
- missed TPs per 1,000 incidents (closed and never audited); workload per 1,000;
- organizations significantly over alpha (Holm); missed TPs without the organization carrying the most;
- iteration 2's selection score (real plus injected missed TPs per 1,000), so that any comparison with the selected
  monitor is on its own scale;
- every arm's closed incidents and missed TPs split by set status at switch-on: seen (>= 1 visible graded label) vs
  unseen. The designed difference must sit on unseen sets. On seen sets the arms should differ only by closed-loop
  spillover; if they differ more, investigate before reading anything;
- for sets admitted after switch-on: later closures and missed TPs, split by whether the admitting grades included a
  TP (the cheap check of "the score carries the TP history"; a "no TP grades" arm only if closures follow TP grades).

Main test (fixed here). Equal leakage at matched closed volume against the chord between frozen m = 1 and m = 0 (the
randomized mixture of the two at the dynamic arm's closed volume):
- r0 = (missed(m0) - missed(m1)) / (closed(m0) - closed(m1));
- E = (missed(dyn) - missed(m1)) - r0 x (closed(dyn) - closed(m1)).
Organization-cluster bootstrap with every arm paired, r0 recomputed in each replicate.

Dynamic scope m is the better way to recover closing if all three hold:
1. the 95% upper bound of E < 0 (Holm over m at alpha 5%);
2. the point estimate of the recovered share (closed(dyn) - closed(m1)) / (closed(m0) - closed(m1)) >= 0.25;
3. the organizations over alpha (Holm) are not more than under frozen m = 1.

r and r0 themselves are reported descriptively only.

Burst readout (the risk dynamic scope adds). The iteration-2 injection plan is drawn unchanged (same seeds, scopes
"top set" / "all sets"). Separate "new sets" events are drawn from their own seeded stream: one per eligible
organization and repetition (5 repetitions), TP rates 2 alpha / 5 alpha / 20% / 50%, 1 or 3 days. The burst falls on
the organization's incidents whose detector set had no graded label visible before switch-on. Organizations without
such incidents in the window are skipped and counted.

Events are split into:
- "brand new at onset": the set has no graded label yet. Its 1-day cell is near zero by construction, since labels
  are visible the day after.
- "admitted before onset": the set gained graded labels after switch-on. This is the real added risk.

Readouts per cell and arm: events, share with >= 1 injected TP, injected TPs per event, missed injected TPs per event,
detection (switch-off). Frozen m = 1 never closes new sets (0 by design), so the informative contrast is dynamic vs
m = 0.

Checks before the run:
- the dynamic keyword is off by default, and with it off the rerun of "eps0.05 m1 law", "eps0.05 m0 law" (real
  streams) and one injected repetition reproduce results/lifecycle_b.json and the saved b_orgs / b_events exactly
  (closed, missed, audits, switch-offs);
- unit tests: dynamic on with no post-switch grades = frozen; a set first seen after switch-on closes only from the
  day after its m-th grade is visible; the nested rule for m = 3; on_day identical across arms.

Commands: `python -m src.novelty f4b` (added after this note is committed) writes results/novelty_f4b.json. The
iteration-2 results and the selected monitor are not changed.

## 8. LOTO result (appended after the run; sections 1-7 above are unchanged except wording-only edits on 2026-12-05: internal journal pointers and reviewer references made neutral, effort / run-time estimates removed; commits 9264068, 8ea21b6; no design content changed)

Run once at section 6 (`python -m src.novelty loto`, results/novelty_loto.json; the refit pipeline reproduced the
official OOF exactly before the run, results/novelty_loto_null.json). Development data only, descriptive.

For three groups the model was refit out of fold with the group removed from training rows and from memory:
- phishing technique T1566: 83,914 incidents, 28% TP;
- category SuspiciousActivity: 127,342 incidents, 33% TP;
- technique T1204: 2,048 incidents, 20% TP.

It was then applied at the development operating point certified on the remaining incidents.

Without the group, the model's scores for it lose both tails. For T1566, 90% of them fall between 0.11 and 0.64. When
the group was seen, the same incidents scored bimodally, from 0.000 to 0.997. What follows depends on where the
threshold sits:
- At alpha 1% (threshold about 0.08) the auto-closer closes 3.6% of held-out T1566 (63.2% when seen) and 25% of
  SuspiciousActivity (59% when seen). It misses 0.7% and 4.8% of their TPs.
- At alpha 5% (threshold 0.80-0.85) it closes 98% of both groups. It misses 96% and 95% of their TPs (22,530 and
  39,756); when seen, it missed 22% and 18%.

The TP share among these closed incidents is then 27% and 32%, against a target of 5%. The guarantee holds on average
over incidents like the calibration pool, not for a technique the model never saw. Why the held-out scores sit in the
middle band is not read: missing memory alone does not explain it, so the content features place the group there too.

The groups were chosen for many TPs, and even seen, T1566 and T1204 are above alpha at 5% (7.9% and 13.3% TP among
their closed incidents). T1204, whose technique tags are inconsistent, barely changes (closed TPs at 1%: 33 vs 41,
paired organization-bootstrap difference -8 [-23, 7]).

Routing rules:
- "Detector set never seen -> analyst" catches 99.8% of T1566 and 85% of T1204, but only 73% of SuspiciousActivity:
  three umbrella detectors the model was trained on emit the new category. After that rule, 6,279 TPs (19% of what
  stays closed) are still auto-closed at 5%.
- "Technique or category tag never seen -> analyst" catches every held-out incident by construction. It flags nothing
  else here, because every tag recurs in this pool; that zero is not an estimate of its cost in deployment.

Outside the group, the detector-set rule sends 1.1-2.0% of the closed incidents to analysts. These are the incidents
the unseen-detector-set flag picks with no group removed (section 1, F4-0). Their TP share is 19-25%. At 1% most of it
comes from one organization (87% of the flagged TPs), whose alert component looks unseen only under the fold protocol.
At 5% that organization accounts for 38-43% of the flagged TPs.

## 9. F4b result (appended after the run; sections 1-8 above are unchanged except wording-only edits on 2026-12-05: internal journal pointers and reviewer references made neutral, effort / run-time estimates removed; commits 9264068, 8ea21b6; no design content changed)

Run once at section 7 (`python -m src.novelty f4b`, results/novelty_f4b.json; the block "posthoc" in that file was
added after the claim check). Setting: development lifecycle streams, closed loop, eps 5%, law bet grid. The result is
in-sample, because the test streams were spent by the registered run. The status the design calls "admitted before
onset" is reported as "graded before onset": it is a property of the stream, and for m = 3 / 5 it includes sets that
are not yet closable.

Checks:
- With the keyword off, frozen m = 1 and m = 0 reproduce the iteration-2 runs exactly (real streams and the injection
  plan, both alphas).
- On detector sets seen at switch-on, every arm closes 262,260-262,343 incidents and misses 1,212-1,214 TPs (alpha 5%).
  The difference between arms therefore sits on unseen sets, as designed.

Main test, alpha 5% (primary):

| | frozen m = 1 | dynamic m = 1 | dynamic m = 3 | dynamic m = 5 | no scope rule |
|---|---|---|---|---|---|
| closed share | 41.2% | 44.8% | 44.4% | 44.1% | 45.8% |
| closing recovered | - | 79% | 69% | 64% | 100% |
| missed TPs per extra closed incident | - | 0.0074 | 0.0047 | 0.0039 | 0.022 [0.012, 0.040] |
| E (vs the chord, missed TPs) | - | -343 [-533, -193] | -356 [-562, -199] | -343 [-534, -184] | - |

"Closing recovered" is the share of the closing the frozen rule gives up. E compares each dynamic arm with the chord
between the two frozen arms at equal closed volume.

All three m pass the pre-registered test: Holm, recovered share >= 0.25, and one organization over alpha, as under
the frozen rule. At alpha 1% (descriptive) the direction is the same: recovered 81 / 73 / 66%, upper bounds of E
-5 / -4 / -1. This test covers real streams only.

The selection score. On iteration 2's own selection score, which adds the injected bursts, the frozen rule stays
first: 15.00 missed TPs per 1,000, against 15.86 / 15.65 / 15.57 for dynamic m = 1 / 3 / 5 and 16.75 with no rule.
Post hoc, the paired organization-bootstrap differences are +0.86 [0.50, 1.30], +0.65 [0.33, 1.05] and
+0.57 [0.27, 0.96] per 1,000. The frozen rule is lowest in all five folds, at both alphas. The whole injected gap sits
on bursts spread over all of an organization's sets; bursts on its top set are missed identically in every arm.

The separate new-set bursts show the mechanism. On sets graded before the burst onset, dynamic scope misses 53-64% of
injected TPs (m = 5 to m = 1), against 74% with no scope rule. Frozen m = 1 misses 0.1%: a definitional remainder,
because the base run's switch-on day defines the new sets. The switch-off test fires on about 1% of these events, and
on none at alpha 1%. On sets brand new at onset, dynamic scope misses 6-11% (in 3-day bursts only), against 73%.
Organizations with no new-set incidents in the window are skipped: 570 over 5 repetitions at 5%, 185 at 1%.

Sets admitted on grades that included a TP were rarely closed afterwards: at m = 1, 60 of 1,652 later incidents,
against 22,970 of 23,984 for sets admitted on non-TP grades. Whether the TP grade or the set's existing score causes
this is not separated. At m = 3 / 5, TP-admitted sets close 174 / 387 later incidents, with 8 / 19 missed TPs.

The three m values form a monotone trade-off that the test does not rank; choosing one would be an in-sample choice.

Dynamic scope is the cheaper way to recover closing on the real streams. The frozen rule is the more robust one
against bursts on sets it never closes. Choosing between them is a SOC decision: +2.9 to +3.6 points of closed share,
against +0.57 to +0.86 missed TPs per 1,000 on the stress score.

## 10. Post hoc: why held-out T1566 scores sit in the middle band (added after section 8)

Fold 0, descriptive. `python -m src.novelty loto_cause`, results/novelty_loto_cause.json. The fold-0 refits reproduce
the cached scores in both worlds (max difference 3e-8). TreeSHAP contributions (TP raw score minus the mean of the
other two classes) are measured against the average training row (bias -1.57).

Contributions by feature block:

| | held-out T1566 | fold-0 incidents outside the group, detector set unseen |
|---|---|---|
| incidents | 16,573 | 1,492 |
| median P(TP) | 0.30 | 0.08 |
| (organization, detector set) and detector-set memory | +0.89 | +0.76 |
| content | +0.41 (mailbox entity +0.24, malicious verdict +0.16) | +0.005 |
| same-organization entity memory | +0.12 | -0.24 |
| entity memory, other organizations | -0.06 | -0.10 |

The memory term is the state "no (organization, detector set) reference": its TP rate equals the prior and its
per-key rates are missing. It is almost the same for both sets of incidents. Missing memory removes the strongly
negative evidence most training incidents carry, and lifts every memory-less incident toward the middle. What places
T1566 above other memory-less incidents is its phishing content and the absence of negative entity history. Inside the
group the scores no longer rank: within-group AUC is 0.98 seen and 0.59 held out (SuspiciousActivity 0.99 vs 0.77;
T1204 0.91 vs 0.82).

The level given to the memory-less state comes from training incidents without an (organization, detector set)
reference. In the held-out world's training rows these are TP-richer than the rest: 30.0% TP among these 23,251
incidents vs 18.9% among the rest, and 27.2% without organization 84, the one behind the alert-component artifact.
Training rows without a detector-set reference are TP-richer only because of that organization (27.4% vs 19.3%; 20.0%
vs 19.3% without it); the largest memory contributions come from the (organization, detector set) columns. Across development, the TP share
falls with memory depth, from 31% at depth 0 to about 19% at 50+ (results/group_close_design.json).

This level is not the group's own rate. Held-out mean P(TP) against the realized TP share:

| | held-out mean P(TP) | realized TP share |
|---|---|---|
| T1566 | 0.35 | 0.28 |
| SuspiciousActivity, detector set unseen | 0.20 | 0.37 |
| SuspiciousActivity, behind umbrella detectors | 0.23 | 0.23 |

Seen, the model matched T1566 (0.28 vs 0.28).

The breach at 5% comes from the threshold, not from a miscalibrated pool. On the incidents the threshold is certified
on, scores are calibrated in every band (0.10-0.30: mean P 0.18, TP share 0.21; 0.50-0.70: 0.60 vs 0.61). 88% of the
closed incidents score below 0.05, with 0.8% TP. This lets the threshold rise to 0.835, and it closes about 56,000
incidents between 0.05 and 0.835 whose TP share is 8-75%. A group scored around 0.3 falls under it entirely; at 1%
(threshold 0.08) it mostly does not. Missing memory matters at 5% because it moves the group out of the tails into a
band the marginal certificate already closes.

For T1566, the per-memory-depth certificate of F1 reduces to the detector-set rule: at least 99.8% of the held-out
group has no (organization, detector set) reference, and depth group 0 certified nothing on the calibration slice
(F1, E5). Whether it would cover the SuspiciousActivity incidents behind umbrella detectors is not read.
