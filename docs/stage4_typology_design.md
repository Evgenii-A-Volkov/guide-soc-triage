# Stage 4, TYPOLOGY: where the model's gains and losses concentrate - detector sets or types of organizations (design, committed before any number)

## 1. Question

Two stage-2 results were left with "cause unread":
- The two-sided organization concentration of the model's margin over the smoothed content + entity chain (c+e) at
  label delay d = 7: without the 5 most gaining organizations -0.0023, without the 5 most losing +0.0070; 44% of moved
  organizations gain; OrgId 88 -175 incidents against both rules (LOG 2026-11-30). On the official test the top gainers
  (OrgId 24, 61) were already traced to entity / content memory (vs plain c+e: 24 -13, 61 -67); that cause is not
  reopened.
- The dependence of the organization protocol on single-grade organizations (OrgId 18, 99.7% FP; OrgId 62, 97.5% TP):
  whether the rule or the model grades them right depends on the fold draw.

The user's point (LOG 2026-12-01): "gainers / losers" is a hand-made split, not a natural grouping. TYPOLOGY asks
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
README row. Minutes on CPU; saved predictions only; no new test read (all test and temporal labels used here were
read in stage 2).
