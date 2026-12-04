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
