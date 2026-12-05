# Stage 4, TYPOLOGY: where the model's gains and losses concentrate - detector sets or types of organizations (design, committed before any number)

## 1. Question

Two stage-2 results were left with "cause unread":
- The two-sided organization concentration of the model's margin over the smoothed content + entity chain (c+e) at
  label delay d = 7: without the 5 most gaining organizations -0.0023, without the 5 most losing +0.0070; 44% of moved
  organizations gain; OrgId 88 -175 incidents against both rules (research journal, 2026-11-30). On the official test the top gainers
  (OrgId 24, 61) were already traced to entity / content memory (vs plain c+e: 24 -13, 61 -67); that cause is not
  reopened.
- The dependence of the organization protocol on single-grade organizations (OrgId 18, 99.7% FP; OrgId 62, 97.5% TP):
  whether the rule or the model grades them right depends on the fold draw.

Starting point (research journal, 2026-12-01): "gainers / losers" is a hand-made split, not a natural grouping. TYPOLOGY asks
whether a natural grouping exists and whether it explains where the model gains and loses.

Two competing explanations, both written down before any number:
- (T) organization TYPES: organizations of one kind of grading habit or alert mix gain, others lose;
- (D) DETECTOR SETS: the concentration sits on a few giant detector sets shared by hundreds of organizations with
  conflicting grading conventions; the outcome for an organization depends on how its own convention compares with
  the reference mix of the other organizations on that set. Known pointers: OrgId 24 and 61 have 94% and 99.8% of
  their test incidents on detector set "5", the set of 96% of OrgId 62's incidents; OrgId 18 has 79% on set "9" (used
  by 359 other organizations); the organization-protocol top gainers and losers are all single-grade organizations.

## 2. Data, references and unit

- References for every comparison: the smoothed c+e chain (the stage-2 adopted reference); the (organization, detector
  set) lookup only as a labelled secondary.
- Saved predictions only (no refit), all under data/processed/:
  - official test, PRIMARY = same memory visibility for model and rule (plain / plain):
    final/test__lgbm_tuned__plain.npy vs lookups/test_plain.npz; labelled secondaries: blind / blind
    (final/test__lgbm_tuned__blind.npy vs lookups/test_blind.npz) and the registered pairing (blind model vs plain
    rule). The registered pairing mixes in a visibility gap (the rule sees same-component memory the model is blinded
    from), which is not a property of organizations or detector sets; the ranking of organizations changes with the
    pairing (OrgId 61 is among the 5 most losing in two pairings and the 5 most gaining in the third).
  - temporal d = 0 / 7 test post: temporal/d{0,7}__cut_oof__base+memory.npy (rows temporal/targets.npy) vs
    lookups/temporal_d{0,7}_test_post.npz;
  - organization protocol, 3 seeds: oof_org{,_s1,_s2}/lgbm__base+memory.npy vs lookups/org{,_s1,_s2}_oof.npz
    (pred__org-free_chain; these arrays are train-proper row-aligned, 636,397 rows, while the test and temporal arrays
    are full-length, 1,010,328 rows; checked on load).
  Check before any new readout: the tuned blind model vs test_plain.npz pred__lookup reproduces src/by_slice.py
  (net_fixed 4,160, top 5 organizations 24, 61, 36, 195, 115).
- Typology unit: an organization with >= 50 labeled train-proper incidents (1,162 organizations, 94.3% of train-proper
  incidents). Smaller organizations get a type by nearest center, never used to choose types. For the temporal
  protocols the types are rebuilt from pre-cut rows only (22.6% of train-proper rows are post-cut, the weeks of test
  post), and the agreement of pre-cut and full types is reported (adjusted Rand index, ARI). Pre-cut types use the k
  chosen on full train-proper and are refit on organizations with >= 50 pre-cut labeled incidents (1,015
  organizations).

## 3. Readouts, in order

R0. Detector-set decomposition (explanation D, first). Per protocol: net incidents corrected by the model over c+e
    (model correct minus rule correct) and changed incidents (one right, the other wrong), split by detector set. Shares
    of net and of changed incidents on the top 10 sets by changed incidents, and on sets "5" and "9"; for each top set:
    organizations using it, their grade conventions (share of organizations whose majority grade on the set is BP / FP /
    TP), and the split of its net into organizations whose convention agrees / disagrees with the set's cross-
    organization majority.

R1. Direct reference-mix readout for the organization protocol (replaces a type-presence readout, which cannot vary:
    with about 230 organizations per fold every type is present in every reference). Per seed, for the 5 organizations
    contributing most on each side of the model-minus-chain gap: their main detector sets, the grade mix of those sets
    in the reference folds, the 3 largest organizations inside that reference, and the grade distributions of the
    model's and the chain's predictions on the organization's incidents. Types enter as one column ("type dominating
    that reference").

R2. Types (explanation T).
    Feature sets (bounded shares, no log-ratios: log-ratios with pseudo-counts encode size):
    - GRADING: grade shares BP / FP / TP (arcsine square root), purity (share of the main grade), conformity (share of
      the organization's incidents whose grade equals the majority grade of their detector set in OTHER organizations,
      detector sets used by >= 20 other organizations; organizations with < 20 such incidents: feature missing, flag
      set; the standardized feature is imputed with its mean, 0, and the flag is NOT a clustering feature - a binary
      flag would form its own cluster; the flagged share is reported per type).
    - LABEL-FREE: shares of incidents with each alert category on any alert (arcsine square root; not a composition),
      log alerts per incident, share with any MITRE technique, log distinct detector sets per 100 incidents.
    - FULL: both blocks, each block weighted by 1 / sqrt(number of its features).
    Size (log incidents) is kept out of the clustering and reported as a covariate.
    Method: standardize; PCA to 90% of the variance; k-means (k = 2..10, 20 restarts, seed 0) and a Gaussian mixture
    (diagonal covariance, reg_covar 1e-4, BIC reported). Stability = mean ARI between the full-set partition and
    partitions of 50 random 80% subsamples (seeds 0..49). Null: the same pipeline on 20 Gaussian draws with the
    observed mean and covariance (n = 1,162). k = argmax of stability minus the null's mean stability. A partition is
    called "stable with at least weak separation, above the null" only if at that k stability and silhouette both
    exceed the null's 95th percentile and k-means vs mixture ARI >= 0.6; otherwise "no typology beyond a continuum", and
    later readouts use k-means at that k as a descriptive partition, said so. Baselines with the same k: a purity split
    and a size split (quantile bins).

R3. Do types explain where the model gains and loses? (vs c+e; lookup secondary)
    Outcome per organization: direction of change = gains / (gains + losses) among its changed incidents
    (organizations with >= 10 changed incidents), plus net per rule error. Statistic: between-type variance of the
    direction outcome, organization-weighted, and an incident-weighted variant. Null: 10,000 permutations of type labels
    within quintile bins of the organization's rule error rate (headroom control). Also each type's share of the total
    net and of the changed incidents. Protocols: official test, temporal d = 0, d = 7.
    Rule error rate = c+e errors on the organization's scored incidents in that protocol.
    Decision (fixed here): explanation T is SUPPORTED if, for the LABEL-FREE types and the organization-weighted
    statistic, BOTH (i) the permutation within error-rate quintiles gives p < 0.05 / 2 and (ii) the incremental test -
    type labels permuted within the cells of purity-split group x error-rate quintile - gives p < 0.05 / 2, in the
    official test (plain / plain) AND in at least one temporal protocol. d = 0 and d = 7 score the same 68,407 test-post
    rows with the same pre-cut types, so they are not independent tries; hence "official and one temporal". GRADING and
    FULL types, the incident-weighted statistic and the secondary pairings are reported, not deciding. Power: the
    organizations with >= 10 changed incidents are 142 (official plain / plain, holding 4,899 of 7,690 changed
    incidents), 190 (official registered, 6,624 of 10,404), 80 (d = 7, 2,247 of 3,933) and 36 (d = 0, 895 of 2,184);
    d = 0 has little power.

R4. Continuous version (what goes with gains if there are no types): Spearman correlation and an organization-
    bootstrap linear regression of the direction outcome on purity, conformity, log size and rule error rate, per
    protocol, weighted by changed incidents (the outcome is a proportion with unequal denominators); purity and the rule
    error rate are collinear, so variance inflation factors are reported and each is also fit alone.

R5. Within-type grading of shared detectors, LABEL-FREE types only (the gate for any later cold-start prior): for
    detector sets used by >= 20 organizations, the share of the between-organization variance of their TP rate that lies
    between label-free types (organization-weighted), against 1,000 permutations of type labels. A cold-start prior is a
    separate experiment with its own note (and is close to EpiTA's "similar organizations" idea - cite it).

## 4. What would change the plan

- R0 / R1 show the concentration on a few shared detector sets with conflicting conventions -> explanation D is the
  answer to both carried questions, whatever R3 gives.
- R3 supports T -> a type-conditional section; R5 decides whether a cold-start prior is worth a note.
- Neither -> "the concentration is organization-specific; organizations differ on a continuum" (R4 says which
  properties go with gains).

## 5. Code, tests, cost

`python -m src.typology` (written after this note is committed) -> results/typology.json and figures. Seeds stated. Unit
test: conformity excludes the organization's own incidents. Assert: the by_slice reproduction above. run_all step and
README row. Saved predictions only; no new test read (all test and temporal labels used here were
read in stage 2).

## 6. Result (appended after the run; sections 1-5 above are unchanged except wording-only edits on 2026-12-05: internal journal pointers and reviewer references made neutral, effort / run-time estimates removed; commits 9264068, 8ea21b6; no design content changed)

Run once at this design (`python -m src.typology`, results/typology.json). The block "posthoc" in that file and the
fields marked posthoc_ were added after the claim check.

Deviations from the note:
- Stability subsamples use 10 k-means restarts (the full fits use 20).
- The Gaussian mixture uses 3 initializations.
- R5 cells need >= 5 incidents.
- The purity groups of the incremental test are quantiles over all scored organizations.
- Detector sets used by a single organization are reported as such in R0 (no "agreeing / disagreeing" split).
- No figure was drawn.
- The chosen LABEL-FREE partition (k = 10) contains two single-organization types and one of 3 organizations.

### Organization protocol

17 distinct organizations decide the gap between LightGBM and the organization-free chain: the five largest
leave-one-organization-out contributions on each side, in each of three fold draws. 12 of them have one grade on at
least 90% of their incidents.

The chain gives almost all of an organization's incidents one grade. For 11 of the 17 that grade is the global
majority grade, BenignPositive: the chain agrees with an all-BenignPositive rule on 89-100% of their incidents (post
hoc). The chain reaches BenignPositive in one of two ways:
- through the BenignPositive plurality of the two shared detector sets "5" and "9" (OrgId 18, 62, 121, 243);
- through the global prior, when no other organization uses the organization's detector sets (OrgId 16 on sets "24"
  and "55", 52, 54, 79).

The model spreads its predictions over grades (OrgId 18: 29-42% BenignPositive, 56-71% FalsePositive). So:
- single-grade organizations whose grade is not BenignPositive are the model's largest gains (18 FalsePositive; 62,
  121, 243 TruePositive);
- single-grade BenignPositive organizations are its largest losses (16, 52, 246).

In fold draw 0 the two sets used only by OrgId 16 carry a net of -9,744 incidents, against +20,335 on sets "5" and
"9" (total +11,655).

The fold draw matters where a cross-organization entity level overrides the detector-set level. OrgId 62 (97.5%
TruePositive) is a top gainer in draws 0 and 2, where the chain calls it all BenignPositive. It is a top loser in draw
1, where the chain predicts TruePositive for 91.5% of its incidents and agrees with the detector-set rule on 8.5% of
them (post hoc). Which entity level decides, and why the model spreads its predictions, were not read.

The pre-registered explanation D (conflicting conventions on shared detector sets) therefore accounts for the gaining
side. The common cause on both sides is a comparator that assigns a single-grade organization one grade, mostly the
majority grade.

Note added 2026-12-04, after `docs/stage4_comparator_design.md` (sections 8-10). The paragraphs above read the
counting chain, which was then the organization-free comparator. The headline comparator is now the likelihood-ratio
chain, and the same readouts were rerun against it (`R1_LR_chain`, and the R0 rows marked "(LR chain)" in
`results/typology.json`; the counting-chain numbers are unchanged).

The concentration persists:
- 18 distinct organizations decide the gap, 14 of them single-grade (counting chain: 17 and 12).
- The ten detector sets with the most changed incidents carry 51-63% of them (counting chain: 39-61%).

The gap itself is smaller: 0.027 / 0.012 / 0.014 against 0.050 / 0.013 / 0.043 in the three draws.

The losing side reads as before. The chain gives single-grade organizations their own grade, and the model, which
spreads its predictions, loses:
- BenignPositive organizations: OrgId 13, 16, 31, 52;
- FalsePositive organizations: OrgId 11, 124.

The gaining side changed. The counting chain's error there was almost always BenignPositive. The likelihood-ratio
chain's errors also go to TruePositive or FalsePositive:
- OrgId 18 (99.7% FalsePositive) is graded 78% TruePositive in draw 0;
- OrgId 48 (99.5% BenignPositive) is graded 42-43% FalsePositive and 46-47% TruePositive in draws 1 and 2;
- OrgId 5 is graded 35-62% FalsePositive.

BenignPositive remains the error only for OrgId 79 and for OrgId 18 in draw 2. Among single-grade deciders whose
grade is not BenignPositive, the chain gives at least 89% BenignPositive in at least one draw to 2 of 9 (OrgId 18,
79; counting chain: 5 of 8). Over all deciders, counted as in the paragraphs above: 7 of 18 (counting chain: 11 of
17).

### Types

Clustering 1,162 organizations (at least 50 labeled training incidents) gave no partition that meets the
pre-registered criterion at the chosen k. This holds for grading habits, for label-free alert mix and for both
together: k-means vs Gaussian-mixture agreement is ARI 0.44 / 0.27 / 0.15, against a threshold of 0.6.
- For alert mix and for the combined features, no k from 2 to 10 reaches 0.6.
- For grading habits, partitions with k = 2-7 do meet the criterion (post hoc). The selection rule chose k = 9
  because the stability of the Gaussian null falls with k. Beating that null reflects bounded, often-zero features
  rather than separated groups. The coarse grading partitions are the corners of the grade simplex, that is the
  single-grade organizations above.

Alert-mix types do not explain where the model gains and loses across protocols, so explanation T is not supported:

| setting | organizations | permutation p (within error-rate quintiles / incremental) |
|---|---|---|
| official test, same memory visibility for model and rule | 142 | 0.0002 / 0.0005 |
| official test, both blinded | 208 | 0.84 / 0.83 |
| official test, incident-weighted | 142 | 0.059 / 0.050 |
| temporal d = 7 | 80 | 0.45 / 0.32 |
| temporal d = 0 | 36 | 0.77 / 0.72 |

The official same-visibility result survives dropping the type that holds OrgId 18, 24, 61 and 62 (p 0.011 / 0.009,
125 organizations; post hoc).

Across organizations, the share of changed incidents the model wins rises with the rule's error rate (official +0.086
per standard deviation, d = 7 +0.254). This is expected by construction, since gains are possible only where the rule
errs. It rises weakly with organization size (+0.057, CI 0.013-0.106; d = 7 +0.051, 0.006-0.117).

The d = 7 concentration stays organization-specific. Its largest single loss (-175 incidents) is OrgId 88, on a
detector set only it uses. Sets "5" and "9" carry +47 and +4 of a net +41.

Alert-mix types hold 4.9% of the between-organization variance of the TruePositive rate on 40 shared detector sets
(permutation p 0.73). Post hoc, for the BenignPositive and FalsePositive rates the shares are 6.6% (p 0.04) and 6.3%
(p 0.07). A cold-start prior built on these types is not pursued. A nearest-neighbour or continuous similarity prior,
as in EpiTA, was not tested.
