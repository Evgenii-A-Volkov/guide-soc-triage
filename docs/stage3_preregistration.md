# Stage 3 pre-registration: auto-closing incidents with a finite-sample guarantee

Written on 2026-12-01, before any stage-3 quantity was computed on the official test set or on temporal test post
(incidents of the official test set that start June 13-17). The commit that adds this file also adds the frozen
thresholds, `results/auto_close_registered.json` (sha256 in section 10). The registered run is
`python -m src.auto_close test`: it recomputes every threshold and stops unless they match the frozen file (integers
exactly, floats to a relative 1e-6, so a clean-clone rerun with last-bit differences in upstream scores still
passes). `python -m src.auto_close prereg` produced the validation numbers (`results/auto_close_prereg.json`); it
reads no official-test or test-post label and never overwrites the frozen file.

## 1. Question

How much analyst work can be removed by closing incidents automatically, with a finite-sample guarantee that few
real attacks are among the closed incidents, and where do the misses the guarantee allows concentrate (time shift,
other customers, single organizations, a specific kind of true positive)?
Closest prior work: ATTEST (Malik and Javaid, Kaggle notebook, unpublished paper) applies conformal risk control
to GUIDE and controls the miss rates of prediction sets; here the controlled quantity is the TP share among
auto-closed incidents, compared with the same procedure on counting rules and read under time and customer shift.

## 2. Uses of the calibration labels before this file

- Stage 2 checked the final models on the official calibration slice before the test run (macro-F1 of the tuned
  LightGBM and of the lookup); no threshold or auto-close quantity was chosen there.
- A feasibility read on the official calibration slice (in-sample, every threshold scanned, no multiplicity
  correction): 61% of incidents closable at alpha 0.1%, 77% at 1%; organization protocol 0% at alpha <= 5%. It set
  the alpha grid; every alpha of the grid is reported.
- The design constants (START_FACTOR = 2, grid step 0.25%, 95% cap, 20% temporal development share) were fixed
  before any threshold was computed on calibration labels; a mechanics test on train-proper OOF (development data)
  used the same constants. The method reading suggested a start factor of about 1.5; 2 was kept (larger first
  closed set, less risk of stopping at once). No start, step or grid variant was run on calibration labels, so no
  multiplicity correction for design choices is needed.
- Stage 2 reported the macro-F1 of the temporal calibration model on test post (0.934) and of the registered
  official model on the official test. No auto-close quantity was computed on either.
- The stratum definition (section 7) was proposed after a look at temporal train post (validation) only; its null
  rule was revised after the validation numbers of section 10 (stated there).

## 3. Definitions

- Unit: incident (OrgId, IncidentId). TP = true positive (a real attack); BP / FP (benign positive / false
  positive) may be closed.
- Score s(x) = predicted P(TP). Policy at threshold lambda: auto-close every incident with s(x) <= lambda.
- PRIMARY risk: R(lambda) = P(TP | closed), the TP share among auto-closed incidents.
- Reported next to it in every table (not controlled): TP loss share P(closed | TP), the share of all TPs that get
  auto-closed (at alpha = 1% it is about three times alpha in validation), and the closed share P(closed), the
  analyst work removed.

## 4. The guarantee and its wording

Learn-then-Test (Angelopoulos et al. 2021, arXiv 2110.01052, Theorem 1): if calibration and future incidents are
i.i.d. from one distribution, then with probability at least 1 - delta over the calibration draw, the certified
threshold has population risk R(lambda_hat) <= alpha. The guarantee is MARGINAL: an average over future incidents
like the calibration ones; it promises nothing for a single organization, day, detector or kind of TP (LTT section 5:
"all the guarantees in this paper are marginal"). Report wording: "with probability >= 90% over the calibration
draw, on average over incidents exchangeable with the calibration set".
- Official protocol: the calibration slice is a random 10% of train incidents stratified by OrgId x grade, never
  used for fitting or selection; calibration and test memory come from train-proper only; the grid comes from
  train-proper OOF scores. The theorem applies; one realized test share is the check that calibration and test are
  exchangeable.
- Temporal protocol: NOT formally covered, even inside June 11-12. With rolling d = 0 memory, June 12 calibration
  scores use June 11 calibration grades, so the calibration pairs are not independent, and the 20% development
  scores also see calibration labels through memory. The temporal LTT is a deployment rule ("the LTT rule applied
  to future days"); the realized test-post share is the evidence, not a guarantee.
- Organization protocol: no guarantee is attempted; a bounded infeasibility check.

## 5. Procedure (fixed)

- alpha in {0.1%, 0.5%, 1%}; primary alpha = 1% (the proposal's "99% precision"); delta = 0.1. Each alpha is a
  separate procedure with its own (alpha, delta) statement; all three are reported.
- p-value of H0(lambda): R(lambda) > alpha, from the n closed calibration incidents with k TPs among them:
  p = P(Bin(n, alpha) <= k) (exact binomial tail; LTT section 3.2 uses it for selective risk; valid conditionally on
  n for a fixed lambda, Geifman & El-Yaniv 2017, arXiv 1705.08500, proof of Theorem 1). Equivalent to a
  Clopper-Pearson upper bound <= alpha.
- Multiple testing: fixed-sequence testing (LTT section 2.3.1) over a grid ordered from few to many closed
  incidents, each test at level delta, stop at the first non-rejection; lambda_hat = the last rejected threshold;
  nothing rejected -> close nothing.
- Grid and start, set from DEVELOPMENT data that never enter calibration (LTT appendix 9, split fixed sequence):
  grid = quantiles of the development scores at closed shares q_start, q_start + 0.25%, ..., 95%;
  q_start = 2 n_min(alpha) / n_cal, where n_min(alpha) = smallest zero-TP closed set that rejects
  (2,302 / 460 / 230 incidents at alpha 0.1 / 0.5 / 1%). Starting at the smallest threshold fails by construction
  (about 45 closed incidents, p near 1).
  Development data: official = out-of-fold scores of train-proper (5-fold nested CV, the same recipe; CV models,
  not the final model, which affects power only); temporal = a random 20% of the June 11-12 calibration incidents
  (seed 0), scored by the calibration model; the other 80% calibrate. The 20% hold-out costs a fifth of the
  calibration labels (power) for a grid set without them.

## 6. Scores, calibration sets, policies

| protocol | calibration set | evaluated (test) | registered score |
|---|---|---|---|
| official | calibration slice, 70,711 incidents carved from train | official test, 303,220 | Optuna LightGBM base+memory, blind memory (`calib/test__lgbm_tuned__blind`) |
| temporal d = 0 | June 11-12 train-proper incidents whose grade is known by June 13 (80% of 110,743) | test post, 68,407 (train post 143,744 = validation) | the same recipe fit at June 10 (`src.temporal calibration`), never refit; rolling past-only memory |
| organization | other org folds' OOF rows (lenient) | - | LightGBM base+memory, org-nested memory; infeasibility statement only |

Policies (same calibration data, same alphas):
1. LTT on the model (registered).
2. LTT on the smoothed content + entity chain (the best counting rule of stage 2) and on the smoothed
   (OrgId, detector set) lookup: the same procedure on the rule's group rates.
3. Naive threshold (no guarantee): the largest grid threshold whose calibration TP share among closed is <= alpha.
4. Hard lookup rule (a SOC heuristic, no guarantee): close if the (org, detector set) group has >= k visible
   references and none was TP; k = the smallest of {1, 2, 3, 5, 10, 20, 50, 100} whose calibration TP share <= alpha.
5. Secondary: per-organization (Mondrian) LTT at alpha = 1% for organizations with >= 1,000 calibration incidents,
   each with its own threshold on the global development grid (about 15 certificates at delta = 0.1: about 1.5
   failures expected by chance). Reported per organization: closed share, realized share under its own threshold
   and under the global one. A certified organization is often one closed entirely because it has almost no TPs;
   a failure to certify can be a grid-start (power) failure, not evidence about the organization.
Official pairings: registered = blind-memory model vs plain-memory rules (the stage-2 comparison rule);
plain/plain and blind/blind reported next to it.

## 7. Stratum "TPs with benign memory"

Definition (frozen): incidents whose (OrgId, detector set) memory - as seen by the registered score - has at least 5
visible references (`m_orgsig_n_log >= log 6`) and a smoothed TP rate <= 0.05 (`m_orgsig_rate_TP`); the stratum is the
TPs among them. Memory: temporal = rolling d = 0 (primary); official CV OOF = the nested table of each fold
(secondary); official test = blind memory (descriptive, post hoc). It measures exposure: GUIDE has no attacker
ground truth.
Readouts: stratum size and share of TPs; population size and TP rate; within-population TP-vs-rest ROC-AUC and
average precision of the registered score vs the content-only model with an org-cluster CI of the AUC difference;
per policy (model, chain, lookup, hard rule) and alpha: closed TPs inside the stratum and their share of all closed
TPs, TP loss share inside the stratum vs among the other TPs and their ratio (org-cluster CI), TP share among closed
incidents inside vs outside the benign-memory population; without June 13; top-5 organization share; exact-duplicate
disagreement inside the population vs all incidents. If the rules close the same stratum TPs as the model, the
cause is the memory itself, not the learned model.
Null rule (revised after the validation look; the first version, "< 1% of TPs", fired on the validation value
0.79% although the stratum is the largest single source of closed TPs there): on test post, the stratum is reported
as the place where the allowed misses concentrate only if (i) stratum TPs are >= 10% of the model's closed TPs at
alpha 1%, (ii) that share stays >= 10% without June 13, (iii) the top-5 organizations hold < 80% of stratum TPs, and
(iv) the loss-share ratio's org-cluster CI lies above 1. Otherwise one limitation paragraph. The AUC criterion is
the difference registered minus content-only: its org-cluster CI above 0 says the model still ranks inside the
population better than content alone (it decides the ranking statement, not the null).

## 8. Readouts of the registered run

Per protocol x policy x alpha: threshold (or k), closed share, closed incidents, TPs closed, realized TP share among
closed with an exact 95% interval (independent incidents) and an org-cluster bootstrap interval, TP loss share,
"over alpha". Decision rule: "significantly over alpha" only when BOTH lower bounds exceed alpha. A single realized
share above alpha is not by itself a violation of an (alpha, delta) guarantee (allowed with probability delta, plus
test-set noise).
- Policy differences: paired org-cluster bootstrap intervals of the closed-share and TP-loss-share differences, model
  minus chain / lookup / hard rule / naive (official: registered, plain/plain, blind/blind pairings).
- Official re-draws: 1,000 re-draws of a calibration-sized set from the pool calibration + test (registered score;
  grid from the fixed development data). Incident-level re-draws are exchangeable by construction: they check the
  implementation and the sample size, not whether calibration and test are exchangeable. Organization-clustered
  re-draws (whole organizations on one side): "is the incident-level certificate overconfident when calibration and
  deployment customers differ" (the model still knows those customers' history; new organizations are the
  organization protocol). Reported: violation rate over all draws (closing nothing = no violation; compare with
  delta), the violation rate among draws that certify something, mean realized share when certified, the spread of
  calibration sizes (the last organization overshoots), and the same with the grid taken from the evaluated part
  (as in the development re-draws).
- Temporal: realized share per day (June 13 = detector storm day) and without June 13; incident-level and
  org-cluster bootstrap of the calibration set with each threshold applied to test post - the sensitivity of the
  threshold to the calibration sample under this one shift (one shift realization cannot give a violation
  probability under shift). The org-cluster resample repeats whole organizations two or three times, which inflates
  the binomial n and makes certification noticeably more liberal; part of its over-alpha rate is that artifact.
- Per organization (model): organizations with >= ceil(2 / alpha) closed incidents (200 / 400 / 2,000); number with
  realized share > alpha against the chance level (expected number if each had true risk exactly alpha: it says only
  whether realized shares sit below alpha, not that organizations are safe), number with one-sided binomial
  p < 0.05 against the number expected at risk alpha.
- Queue: share of the 9,980 expert-queue test incidents (QueueRank 1-20) that the registered policy closes, by rank.
- Stratum readouts of section 7 on test post (primary) and official test (descriptive, no content-only pair).
- Organization protocol: the most lenient certifiable closed share (all thresholds, no multiplicity correction:
  an upper bound for every valid procedure) per fold and pooled, and the TP share among the lowest scores.

## 9. Expectations (written before the run)

Each will be marked right or wrong in the results.
- E1 (official, registered model): realized TP share among closed test incidents <= alpha at all three alphas, none
  significantly over alpha; closed share on test within 2 points of calibration (61.1 / 74.0 / 76.9%).
- E2 (official re-draws): incident-level violation rate <= 0.12 (delta + 2 SE at 1,000 draws; 0.135 at 300);
  organization-clustered violation rate among certifying draws >= 0.3 (development: about 0.6).
- E3 (temporal): realized share on test post <= alpha at 0.5% and 1% (train post: 0.26% and 0.69%); June 13 and 14
  the highest days (train post: 0.74% and 0.77% at alpha 1%); bootstrap threshold over alpha: incident-level in
  <= 10% of draws at every alpha; org-cluster in <= 10% at 0.5% and 1% and in more than 10% at 0.1% (validation:
  0.38 / 0.08 / 0.003); at 0.1% the rule is barely certifiable at this n (2 grid steps, about 5% closed; depends on the grid step).
- E4 (policies; judged by the paired interval): at alpha 1% the model's closed share is within 3 points of the
  chain's in the registered pairing (official calibration: plain-memory chain 77.8% vs blind model 76.9%); the hard
  lookup rule closes at least 15 points less on temporal test post (validation 54% vs 77%); the naive threshold
  closes slightly more than LTT with a realized share near alpha (it can land above alpha).
- E5 (stratum, test post): passes the null rule of section 7; within-population AUC difference CI above 0; the
  chain and lookup each close a number of stratum TPs within +-30% of the model's count at alpha 1% (the memory is
  the cause).
- E6 (per organization): fewer organizations over alpha than the chance level; organizations with binomial
  p < 0.05 within twice the number expected at risk alpha (validation: 6 vs 3.6).
- Organization protocol: nothing certifiable at alpha <= 1% (this is the result; no test column until stage 4).

## 10. Validation numbers (no test label read)

`results/auto_close_prereg.json`; frozen thresholds `results/auto_close_registered.json`,
sha256 57dd8263118d5f62d23a60334105357ed3e6b9f799eb8d1850772f1b40ac9834. Labels read: train-proper OOF, official
calibration slice, June 11-12, train post.

Certified thresholds on calibration (closed share of the calibration set; TPs among closed; upper bound):

| protocol | policy | alpha 0.1% | alpha 0.5% | alpha 1% |
|---|---|---|---|---|
| official | LTT model blind (registered) | 61.1% (34 TP, UB 0.099%) | 74.0% (239) | 76.9% (507) |
| official | LTT model plain | 67.6% | 76.3% | 78.3% |
| official | LTT chain plain / blind | 63.0% / 34.2% | 75.4% / 68.5% | 77.8% / 74.0% |
| official | LTT lookup plain / blind | 58.4% / 31.9% | 71.0% / 66.5% | 75.5% / 72.6% |
| official | hard rule plain / blind: k | 10 / 50 | 1 / 2 | 1 / 1 |
| temporal d0 | LTT model (registered) | 5.5% (1 TP; 2 grid steps) | 63.1% (257) | 74.5% (615) |
| temporal d0 | LTT chain / lookup | 23.3% / 12.9% | 58.5% / 58.2% | 72.8% / 70.9% |
| temporal d0 | hard rule: k | none | 3 | 1 |

Official development re-draws (train-proper OOF, calibration-sized draws, grid from the evaluated part; violation
rate over all draws / among draws that certify something; nominal <= 0.1):

| score | incident-level 0.1 / 0.5 / 1% | org-clustered 0.1 / 0.5 / 1%: all draws; among certifying (n certifying) |
|---|---|---|
| model (500 draws) | 0.052 / 0.032 / 0.094 | 0.33 / 0.25 / 0.21; 0.62 / 0.57 / 0.67 (268 / 223 / 156) |
| chain (200) | 0.08 / 0.07 / 0.06 | 0.36 / 0.16 / 0.16; 0.62 / 0.58 / 0.60 |
| lookup (200) | 0.01 / 0.095 / 0.035 | 0.42 / 0.105 / 0.125; 0.64 / 0.70 / 0.83 |

Org-clustered calibration sizes: median 71,256, maximum 95,299 (the largest organization has 15,097 incidents).
Mean realized share when certified, model, org-clustered: 0.13 / 0.65 / 1.18%.

Temporal validation (June 11-12 thresholds applied to train post, 143,744 incidents; realized share with exact 95%):

| policy | alpha 0.1% | alpha 0.5% | alpha 1% |
|---|---|---|---|
| LTT model: closed / realized / TP loss | 5.1% / 0 TP / 0 | 67.8% / 0.264% [0.232, 0.298] / 0.99% | 77.2% / 0.685% [0.637, 0.735] / 2.93% |
| LTT chain | 24.1% / 0.058% | 60.9% / 0.195% | 74.6% / 0.584% |
| LTT lookup | 13.7% / 0.025% | 61.1% / 0.296% | 73.5% / 0.608% |
| naive model | 11.1% / 0.019% | 69.2% / 0.280% | 77.4% / 0.717% |
| hard rule | 0% | 52.2% / 0.305% | 54.4% / 0.436% |

Paired differences, closed share (org-cluster 95%), model minus: chain -19.0 [-24.9, -14.1] / +6.9 [3.4, 11.5] /
+2.6 [1.6, 3.9] points; lookup -8.6 / +6.8 / +3.8 [2.7, 5.1]; hard rule +5.1 / +15.7 [6.9, 26.2] / +22.8
[14.4, 32.8]; naive -6.0 / -1.3 / -0.2. TP loss share at 1%: model minus chain +0.51 points [0.22, 0.91], minus hard
rule +1.6 [1.0, 2.5].
Model, alpha 1%, per day (closed / realized): June 13 52,839 / 0.74%; 14: 30,529 / 0.77%; 15: 12,692 / 0.50%;
16: 11,466 / 0.51%; 17: 3,451 / 0.41%. Bootstrap of the calibration set: incident-level, threshold over alpha in 0
of 1,000 draws at every alpha (235 draws certify nothing at 0.1%); org-cluster (300 draws): model 0.38 / 0.08 /
0.003, chain 0 / 0 / 0, lookup 0.01 / 0.01 / 0. Per organization (model): alpha 1%, >= 200 closed: 14 of 112 over
alpha vs chance level 50.3, 6 with binomial p < 0.05 vs 3.6 expected at risk alpha, maximum 7.6%; alpha 0.5%, >= 400
closed: 5 of 48 vs 21.4, 2 vs 1.6. Per-org calibration (1%): official 4 of 5 organizations certified, temporal 6 of
10; of the official certificates 3 close the whole organization (orgs 3, 16, 18, threshold about 0.9995), of the
temporal ones 5 (orgs 3, 16, 18, 48, 34). OrgId 24 is not certified;
under the global threshold it is 23.9% closed with a realized share of 4.9% on train post.

Stratum (temporal train post; registered score = calibration model): 205 of 25,943 TPs (0.79%), 44 organizations,
top-5 share 60%, 134 on June 13; population 85,578 incidents (TP rate 0.24%); within-population TP-AUC 0.851 vs
content-only 0.619, difference +0.231, org CI [0.043, 0.348]; AP 0.081 vs 0.005. Without June 13: 71 TPs (0.44%),
AUC difference +0.198 [0.052, 0.344]. Exact-duplicate disagreement inside the population 0.44% vs 0.76% for all
train post incidents. Official CV OOF: 1,313 TPs (1.0%), 147 organizations, AUC 0.907 vs 0.646 (+0.261
[0.151, 0.332]).
Closed TPs inside the stratum (share of all closed TPs; stratum TP loss share vs other TPs; ratio with org CI):

| policy | alpha 0.5% | alpha 1% | alpha 1%, without June 13 |
|---|---|---|---|
| LTT model | 133 of 257 (52%); 65% vs 0.48%; 135x [77, 244] | 167 of 760 (22%); 81% vs 2.3%; 35x [24, 52] | 64 of 370 (17%); 90% vs 1.9%; 48x |
| LTT chain | 75 of 171 (44%) | 176 of 627 (28%); 86% vs 1.8%; 49x [32, 71] | 66 of 283 (23%) |
| LTT lookup | 127 of 260 (49%) | 205 of 642 (32%); 100% vs 1.7%; 59x [37, 94] | 71 of 286 (25%) |
| hard rule | 60 of 229 (26%) | 60 of 341 (18%); 29% vs 1.1%; 27x [11, 65] | 29 of 159 (18%) |

Inside the benign-memory population the closed incidents are safer per incident (model, 1%: TP share 0.20% inside vs
2.3% outside); the few TPs living there are the ones that get closed. The rules close as many stratum TPs as the
model: for the chain and the lookup the memory, not the learned model, puts them in the closed set (the hard rule
closes fewer, 60 vs 167). With these numbers the revised null rule of
section 7 passes on validation ((i) 22% >= 10%, (ii) 17%, (iii) 60% < 80%, (iv) CI above 1).

Organization protocol (pooled OOF, most lenient bound): LightGBM closes 0% at alpha 0.1 / 0.5 / 1 / 5%; the
org-free chain 0 / 0 / 0.07 / 0.24%. The lowest 1% of LightGBM's P(TP) for new organizations are 21.0% TP (base
rate 20.6%): without the organization's own history the score has no safe region.
