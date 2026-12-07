# Partial pooling: how much of the grade is tied to the tenant - design

Committed before the run of `src/partial_pooling.py`. Train-proper data only (official CV folds; the organization
protocol's three fold draws); no test label is read.

Version 2: an independent plan review of version 1 asked for changes; they are applied: the detector-set block
restricted to sets seen in two or more organizations (92% of detector sets occur in one organization only, so for them a
detector effect and a tenant-specific pair effect are the same column); scales re-selected per block subset; the
headline defined before the run (tenant share = organization + pair; share of out-of-fold cross-entropy reduction, not
of "variance"); the prior-variance reading dropped; the smoothed (organization, detector set) chain added as the primary
official comparator; marginal (not median-tenant) predictions for unseen organizations; per-organization metrics and
LightGBM rows on the organization protocol; a straw-man rule on intervals; a synthetic recovery test, convergence checks
and a grid-edge rule; a content offset arm; the 2026-12-04 prediction written as the expectation to beat.

Version 3: a second independent review asked for six changes; they are applied: the recovery test's truth is the
population projection of the true probabilities (soft labels) and its second setting a contrasting truth; the pair
and organization-vs-detector expectations scored where they are not met by construction; the counting split kept
as a descriptive line only; convergence, grid-edge and per-fold records kept for every arm; a synthetic test of the
out-of-fold Shapley machinery.

Version 4 (before any real-data run): the synthetic test of version 3 failed for the three-block Shapley split. In a
world where the grade depends on the detector set only (every set in many organizations), the pair block received
42% of the reduction, and in an organization-only world 38%: the pair block is nested in both main effects and can
represent either, so Shapley over nested blocks splits their shared power. The primary decomposition is therefore
the marginality-respecting one (an interaction is credited only after both of its main effects; Nelder 1977, *JRSS A*
140:48-77, doi:10.2307/2344517): organization and detector set split the reduction intercept -> organization +
detector set by their two-block Shapley values, and the pair block gets the further reduction to the full model.
With it the synthetic test passes (organization-only world: tenant share > 0.85; detector-only world: detector-set
share > 0.7). The three-block Shapley split is reported as secondary, labelled "nested blocks". An independent check of
v4 asked for three changes, applied: the recovery re-searches every subset the hierarchical split uses; the
tests add a pure-interaction world (the case where marginality can starve an interaction: pair share > 0.5 there)
and tighter bounds (organization-only: organization > 0.85, |detector| < 0.05; detector-only: detector > 0.85,
|pair| < 0.1; the three-block Shapley pair share > 0.3 in the detector-only world is kept as the recorded reason for
the switch); a split-pair-scale check if the pair expectation fails.

## 1. Why

The project's central claim (H1, H4) is that triage of known tenants is decided by tenant memory and that the
tenant's convention does not transfer. Missing are one number for "how much of the grade is tied to the tenant", and
a principled comparator: the lookup and the counting chains are ad hoc smoothers of (organization, detector set)
counts, and a reviewer can ask whether they are straw men. A multilevel model with an organization effect, a
detector-set effect and their interaction, each shrunk toward zero by its own scale (partial pooling; Gelman and Hill
2007, *Data Analysis Using Regression and Multilevel/Hierarchical Models*, ch. 12), is the textbook version.

Read before this note: `results/baselines.json` `information_bits_train_oof` (counting lookups, official OOF): prior
1.4959 bits, organization 0.5265, detector set 0.9387, (organization, detector set) 0.3032. A two-block split of the
reduction from those counts gives the organization about 67% and the detector set about 33%. On train-proper, 10,038
of the 10,885 detector sets (92%; 26.6% of incidents) occur in one organization only; 1,935 organizations have one
detector set (1.4% of incidents).

## 2. Model

Multinomial logit over the three grades for incident i of organization o with detector set d:

    eta_k(i) = mu_k + a_{o,k} + b_{d,k} + c_{(o,d),k},   k in {BP, FP, TP}

A penalized multinomial regression (joint posterior mode) with block scales chosen by held-out log-loss:
`sklearn.linear_model.LogisticRegression` (multinomial, lbfgs, L2, C = 1; its objective is summed loss + ||w||^2 /
(2C), so a coefficient of a column scaled by s has prior N(0, s^2 C); C and s enter only as s^2 C, so C = 1 is no
choice) on sparse one-hot blocks: organization (5,232), **detector set restricted to the sets seen in at least two
organizations of the fitting rows** (single-organization sets live only in the pair block, i.e. they count as
tenant-specific; stated in every sentence), and pair (35,411).

Scales: s per block on the grid {0.1, 0.3, 1, 3, 10}, extended by 0.03 / 30 if a block lands on an edge; coordinate
search (organization, detector set, pair; two passes; start 1; ties to the smaller s) minimizing the log-loss of one
inner split - official: fit on folds 1-4, score fold 0; organization protocol: draw 0, organization folds 1-4 -> fold
0. **Every block subset gets its own search** (a subset without the pair block re-fits the scales it has).

**Unseen keys (marginal prediction).** An organization or pair unseen in the fitting rows gets the prior-averaged
prediction: the softmax averaged over 200 draws of a ~ N(0, s_org^2 C) and c ~ N(0, s_int^2 C) per class (seed fixed),
not the prediction at a = c = 0 (which is the median tenant's, and mis-states log-loss for a large s). The
organization-protocol scale search scores the same marginal prediction. Official OOF: unseen organizations / pairs
are rare (fold 0: organization seen for 99.7% of incidents, pair for 95.9%), treated the same way.

Convergence: n_iter_ against MAX_ITER (500) and convergence warnings recorded for every fit and arm (offset arm
and recovery included); a scale chosen at an extended edge is flagged (30 read as practically unpooled); a negative
Shapley marginal (possible with per-subset scales) is reported, not clipped; one refit of the
selected official model with max_iter doubled must leave the out-of-fold log-loss within 1e-4.

## 3. What runs

`python -m src.partial_pooling official` then `python -m src.partial_pooling org` -> `results/partial_pooling.json`.

### A. Decomposition (official CV, primary)

Out-of-fold predictions on the five official folds for the intercept-only model and the 7 block subsets (scales per
subset). Shares of the out-of-fold cross-entropy reduction (intercept -> all three blocks), **hierarchical
(primary)**: organization and detector set split the reduction to the two-main-effect model by their two-block
Shapley values (the average over the two orders), the pair block gets the remaining reduction to the full model;
secondary: the three-block Shapley split (averaged over the 6 orders; nested blocks share credit). **Headline, defined
now:** tenant share = organization + pair (hierarchical); global detector share = detector set (multi-organization
sets). Under marginality the detector-set block takes priority over the pair: for a set seen in only a few
organizations its effect is close to those organizations' own pair effects, so tenant conventions there are credited
to the detector set (incidents of sets seen in 2-9 organizations: about 1.2% of train-proper); the tenant share is a
lower bound in that sense. Reported:
- shares with an organization-cluster bootstrap interval (1,000 re-samples of organizations, per-incident log-losses
  of all subsets re-summed; it covers scoring noise, not fit or scale-selection noise) and the fold spread;
- the full model's out-of-fold cross-entropy in bits and as a share of the prior entropy;
- the same shares on the incidents of multi-organization detector sets only (where detector and pair are separable);
- the shares on official folds 1-4 only (fold 0 chose the scales); stability: the full model's scales re-chosen on
  fold 1 (one pass of the search) and its out-of-fold log-loss with them;
- descriptive only (not comparable by convention): the counting split of `baselines.json` (about 67% organization)
  credits single-organization detector sets to the detector-set key, which this decomposition credits to the pair;
  shown next to the tenant share with this reason;
- **content offset arm** (secondary): the same decomposition with the content-only LightGBM's out-of-fold
  log-probabilities (`data/processed/oof/lgbm__base.npy`) as three extra columns scaled by 30 (practically
  unpenalized) in every subset including the intercept-only one, with the scales of the main decomposition: the
  tenant share net of what content explains.
  Caveat stated: an out-of-fold value of a training row came from a model that saw the scored fold (one level of
  nesting short), so this arm is descriptive;
- the incident-weighted variance of the fitted (shrunken) effects per block and contrast (TP vs BP, FP vs BP),
  labelled "shrunken, understates the effect spread".

The share is a share of the out-of-fold cross-entropy reduction explained by the blocks, not a share of "grade
variance"; the organization effect contains convention and case mix (organizations receive different attacks), not
separated except by the content offset arm.

### B. Synthetic recovery test

Labels simulated from a known model on the real design (the real keys of train-proper), two truths:
(i) the fitted official full model (its probabilities p_true); (ii) a contrasting truth, the same model with its
organization and pair effects set to 0 (intercept + detector-set effects only). The truth of each block subset is the
population projection of p_true: the subset fitted on the real design with soft labels (every row three times,
weights p_true), with the subset's own selected scales from the real-data search; its expected cross-entropy under
p_true gives the true Shapley shares. Recovery: one label draw per truth, the scale search with one pass for every subset
the hierarchical split uses - (organization), (detector set), (organization, detector set) and the full model (the
other subsets keep their real-data scales), out-of-fold decomposition as in A. Rule fixed
now: the test is informative only if the two truths' tenant shares differ by at least 0.15; then the decomposition is
read as identified if the recovered tenant share is within 0.10 of the truth in both; otherwise the headline is
reported with the measured bias (or the test as uninformative).

### C. Comparator rows

- Official CV (full model, out of fold): macro-F1 (argmax and leave-one-fold-out class weights), log-loss,
  TP-vs-rest ROC-AUC; paired differences (organization-cluster bootstrap, 1,000) in macro-F1 and log-loss against the
  **smoothed (organization, detector set) chain** (`train_OOF.npz` `proba__smoothed`: macro-F1 0.9084, log-loss
  0.2101 nats; the primary straw-man comparator), the smoothed content + entity chain (`proba__smoothed c+e`) and
  LightGBM keys-only (`data/processed/oof/lgbm__keys.npy`); the hard lookup (0.9074) for macro-F1 only.
- Organization protocol (three draws, new organizations, marginal predictions): pooled macro-F1, log-loss, TP-AUC,
  mean per-organization macro-F1 and accuracy (organizations with >= 50 incidents) and mean within-organization
  TP-AUC (676 organizations; `src.tenant_readouts` functions); paired differences against the LR chain, the
  detector-set lookup, LightGBM keys and LightGBM base+memory (`data/processed/oof_org*/`), per draw with
  organization intervals. The scales are chosen on draw 0's fold 0, which draw 0 also scores: draws 1 and 2 are
  the cleaner evidence for the straw-man rule.

## 4. Expectations (written before the run; scored after, not tests)

- The expectation to beat (LOG 2026-12-04, "partial pooling record"): the organization-to-organization variation is
  single-grade conventions, which an additive organization + detector model absorbs as an organization intercept.
  Scored (hierarchical shares): organization > pair (the pair share being the interaction beyond both main effects;
  not by construction: the single-organization detector sets, 26.6% of incidents, are credited to it; the ordering
  favours the organization, whose intercept is credited first) and organization > detector set, the second on all incidents and on the
  incidents of multi-organization sets (on all incidents the restriction tilts it).
- The pair block's hierarchical share, on the incidents of detector sets seen in two or more organizations (the only place where
  the pair term is an interaction; on all incidents it holds the single-organization sets by convention): interval
  lower bound > 0 and share >= 5%. If this fails, before the failure is read: the full model is refitted with the pair
  block split in two (pairs of single-organization sets / of multi-organization sets), each with its own scale (one
  pass), and the multi-organization share is recomputed (one pair scale may serve the single-organization sets, which
  want little shrinkage, at the cost of the interaction).
- Official CV against the smoothed (organization, detector set) chain: macro-F1 within the project's tie margin
  (+-0.005) and log-loss lower (the model's shrinkage is fitted per block, the chain's alpha is one number).
- Organization protocol, straw-man rule: the H4 comparator (LR chain) is called a straw man only if the model's paired
  organization interval excludes 0 in its favour in at least 2 of 3 draws on mean per-organization macro-F1 or on
  within-organization TP-AUC. Expected: not met (the convention does not transfer; the model has no content).

## 5. How the results are used

Section A gives H1 / H4 one sentence: "On the official protocol's cross-validation, the organization and the
(organization, detector set) pair carry x% [interval] of the cross-entropy reduction that the three keys achieve (the interaction credited only after
both main effects)
(detector sets seen in one organization counted as tenant-specific), the detector set across organizations y%",
with B's identification verdict. Section C adds one comparator row on both protocols; if the straw-man rule is met,
H4's comparator sentence is restated against this model (stated, not silently swapped).

## 6. Test use

None.

## 7. Run record

The first `official` run wrote sections A (decomposition, offset arm) and B (recovery) and stopped at the last
comparator row: the hard lookup's predictions are stored full-length, not in train-proper order (`ValueError` in
`paired_bootstrap`). Fixed (rows selected, assert); section C is computed by `python -m src.partial_pooling
official_comparators`, which refits the full model's out-of-fold predictions with the stored scales and asserts they
reproduce the stored out-of-fold bits. Sections A and B are not rerun.

## 8. Results and adopted wording (after the claim check)

Results: `results/partial_pooling.json` (official A, B, C; organization protocol). No test label is read.

**H1 / H4 tenant share.** On the official protocol's cross-validation, a partially pooled multinomial model with
organization, detector-set and (organization, detector set) effects lowers the out-of-fold cross-entropy from 1.496
bits (grade prior) to 0.283 bits. Of that reduction, the organization and the (organization, detector set) pair carry
85% [81%, 89%] (organization-cluster bootstrap of scoring noise; the interaction credited only after both main
effects; detector sets seen in one organization, 26.6% of incidents, counted as tenant-specific) and the detector set
across organizations 15% [11%, 19%]; on the incidents of detector sets seen in two or more organizations, 82% [77%,
86%] and 18% [14%, 23%], the interaction alone 13% [10%, 17%]. Crediting the detector set first still leaves 76% (all
incidents) and 70% (multi-organization sets) to the tenant. A synthetic test on the real keys recovered the tenant
share (0.85 recovered as 0.85; 0.32 as 0.30), so the split is identified. In the synthetic world without organization
or pair effects the share is 0.32, because the organization predicts which detector sets fire: the share measures
what the tenant key predicts (convention and case mix), not convention alone.

**Comparator.** On the same out-of-fold rows, the model's macro-F1 is 0.912 against 0.908 for the smoothed
(organization, detector set) chain, a difference of +0.0033 [0.0015, 0.0056], below the +-0.005 tie margin on the point
estimate (the interval reaches 0.0056 and excludes 0). Its log-loss is lower by 0.014 nats [0.009, 0.020] (0.196 vs
0.210). It is lower in macro-F1 than the smoothed content + entity chain (-0.0105 [-0.023, -0.002]), which uses more
keys. A fitted multilevel model on the same keys thus gains less than the tie margin over the counting smoother.

**Straw-man verdict (H4 comparator).** On new organizations (three organization-fold draws) the straw-man rule is not
met: the model's per-organization macro-F1 exceeds the LR chain's with an interval excluding 0 in 1 of 3 draws (draw
0, +0.017 [0.005, 0.028], the draw whose fold 0 chose the scales), and within-organization TP-AUC in 0 of 3; its pooled
macro-F1 is lower by 0.057-0.081 in all three draws. The held-out search set the organization and pair scales to the
grid's lower edge (0.03; the code extends the grid once, so the optimum may lie lower), so on new organizations the
model reduces to a shrunken detector-set model with no tenant term and fewer keys than the LR chain (the marginal
prediction then equals the median-tenant one); against the detector-set lookup on the same key it ties per
organization and is lower pooled by 0.013-0.027 (cause unread).

**Expectations scored.** Organization > pair and > detector set on both masks (hierarchical): met (the three-block
nested Shapley split reverses organization vs pair: 0.376 vs 0.531, so "organization > pair" holds only under the
marginality convention). The 2026-12-04 expectation ("an additive organization + detector model absorbs it as an
organization intercept"): partly right - the additive model takes the cross-entropy from 1.496 to 0.456 bits, the
interaction adds 0.173 bits (0.166 on multi-organization incidents); tenant conventions are partly detector-specific.
Pair share on multi-organization incidents >= 5% with lower bound > 0: met (0.132 [0.104, 0.167]). Official tie: met
on the point estimate; log-loss lower: met. Straw-man rule: not met, as expected. Recovery: informative (truths differ
by 0.53) and identified (|delta| 0.002 / 0.027), one label draw per truth, inside the model class.

**Content offset arm: not reported as shares.** Its full model is worse than its own sub-models (org + pair 0.352 bits,
full 0.416; the content-plus-keys full model is worse than the keys-only one, 0.283), which a converged fit cannot be;
all 35 keyed fits stopped at 500 iterations on offset columns reaching about -620 (30 x log p). Descriptive only, with
that caveat: on top of the content model's out-of-fold log-probabilities, the organization alone cuts cross-entropy
from 0.925 to 0.475 bits; the detector set (multi-organization sets) adds nothing (0.926 alone; 0.475 to 0.463 after
the organization), as expected since the content features already encode the detector.

Convergence: the selected official full fit reached the 500-iteration cap; with 1,000 iterations the held-out score
moves by 2.6e-5 bits (shares by about 2e-5). The main-effect subsets (det, org + det) hit the cap in every fold; not yet
checked (section 9). The organization-protocol arm has no extended-edge flag in the file; its scales (0.03) are stated
here.

## 9. Post hoc cause readouts (rules written before computing; `python -m src.partial_pooling cause`)

`results/partial_pooling_cause.json`; train-proper only.
1. **Offset arm non-monotonicity.** Official fold 0 (fit folds 1-4): every block subset with the content offset at
   scale 1 (instead of 30) and max_iter 2,000, the main decomposition's scales. Reading: "the arm's failure was
   numerical" if the full model's fold-0 bits are <= every sub-model's and every fit converges; then the fold-0
   hierarchical shares net of content are reported (descriptive, one fold); otherwise the arm stays unreported.
2. **Organization protocol, pooled deficit against the detector-set lookup.** Draw 0 out-of-fold predictions with the
   stored scales; the paired pooled macro-F1 difference model minus detector-set lookup split by the scored incident's
   detector set status in its fitting folds: seen in 2+ organizations / in exactly 1 / unseen (each part's
   contribution = the difference computed with the other parts' predictions set equal to the lookup's). Reading:
   "the restriction convention (single-organization sets get no column) causes it" if at least 70% of the deficit
   comes from sets seen in exactly one fitting organization; otherwise unread.
3. **Official +0.0033 over the smoothed (organization, detector set) chain.** The full model's official out-of-fold
   predictions with the stored scales; the paired macro-F1 difference split (same contribution rule) by the pair's
   reference count in the fitting folds: 0 / 1-4 / 5-49 / 50+. Reading: "the gain is the per-block shrinkage at thin
   pairs" if at least 70% of the net gain comes from pairs with 0-4 references; otherwise unread.
4. **Main-effect convergence.** Official fold 0: the org + det subset and the det subset refitted with max_iter 1,000
   vs 500. Reading: "the cap does not matter" if fold-0 bits change by <= 1e-4 for both; otherwise the decomposition is
   flagged and the shares are recomputed with those subsets refitted at 1,000 (fold 0, descriptive).

## 10. Post hoc cause readouts: results and corrections to section 8 (after the claim check)

Results: `results/partial_pooling_cause.json` (rules of section 9, committed before computing; train-proper only; no
test label is read). Section 8 stays as written; the corrections below replace the passages named.

**Correction 1 (replaces section 8's paragraph "Content offset arm: not reported as shares").** With the content
offset at scale 1 and up to 2,000 iterations, on official fold 0 (fit on folds 1-4; the main decomposition's scales,
not re-selected), every keyed fit converged (1,124-1,858 iterations) and the full model has the lowest fold-0
cross-entropy (0.266 bits): the section-8 failure (offset scale 30, 500-iteration cap) was numerical (rule 9.1 met).
The section-8 reason "which a converged fit cannot be" is withdrawn (a converged penalized fit can score worse held out
than its sub-model; the detector-set block on top of content does here), and the section-8 bits of the failed arm
(0.925, 0.475, 0.926, 0.463) are superseded. The content model's out-of-fold log-probabilities alone give 0.906 bits on
fold 0 (the raw content model 0.905, computed from saved predictions and not in the results file; pooled over the five folds 0.924, so fold 0 is an easier fold, as for the keys:
0.268 vs 0.283). On top of them the three keys lower fold-0 cross-entropy to 0.266 bits; of that 0.640-bit reduction
the organization carries 0.78, the (organization, detector set) pair 0.21 and the detector set across organizations
0.01 (hierarchical; the detector-set block alone raises the cross-entropy by 0.002 bits, after the organization lowers
it by 0.013). On the same fold without content the split is 0.70 / 0.16 / 0.14 (`shares_per_fold_hierarchical`) (organization / detector set / pair;
tenant 0.84), and the keys alone reach 0.268 bits: beyond the three keys, the content log-probabilities lower fold-0
cross-entropy by 0.002 bits. Descriptive only: one fold, no interval, scales chosen without the offset, and a training
row's content log-probability came from a model that saw fold 0.

**Correction 2 (replaces section 8's sentence "The main-effect subsets (det, org + det) hit the cap in every fold; not
yet checked (section 9).").** The subsets det and org + det hit the 500-iteration cap in every fold; refitted on fold 0
with 1,000 iterations they converge (740 and 616 iterations) and their fold-0 bits change by 8.8e-6 and 9.3e-6 (rule
9.4: the cap does not matter on fold 0). Also at the cap and not refitted: organization alone (folds 1-4; converged at
487 iterations on fold 0), which enters the hierarchical shares, and org + pair and det + pair (every fold), which
enter only the three-block split.

**Correction 3 (added to section 8's Comparator paragraph).** Where the +0.0033 over the smoothed (organization,
detector set) chain sits (rule 9.3 met; each part computed with the other parts' predictions set to the chain's, so
the parts need not add up; here they sum to the total): pairs with no reference in the fitting folds +0.0022 (29,101
incidents), 1-4 references +0.0012 (36,220), 5-49 references -0.0001 (117,915), 50+ references 0.0000 (453,161). The
gain is at unseen and thin pairs. For unseen pairs (two thirds of it) the two models differ in the back-off: fitted
organization and detector-set effects against the chain's product of separately smoothed organization and
detector-set rates. For 1-4 references they differ in how far the pair is shrunk. Which difference produces the gain
is unread, and the parts have no interval (the total's is [0.0015, 0.0056]).

**Correction 4 (replaces "(cause unread)" at the end of section 8's straw-man paragraph).** In draw 0 (-0.0177) the
deficit sits on detector sets seen in two or more fitting organizations (-0.0167; 463,676 incidents). Sets seen in
exactly one fitting organization, which get no column under the restriction convention, contribute -0.0009 (1,408
incidents). Unseen sets contribute 0.0000 (171,313 incidents; the lookup predicts the majority grade for all of them).
The parts sum to -0.0176 because macro-F1 is not additive. So the restriction convention is not the cause (rule 9.2
not met). Why the model loses to the per-set majority on multi-organization sets is unread (one draw, the draw whose
fold 0 chose the scales).

## 11. Follow-up readouts (rules written before computing; `python -m src.partial_pooling cause2 <part>`)

Results go to `results/partial_pooling_cause2.json`. Data: train-proper only. Scales: the stored ones, none
re-selected. Section 10 leaves two causes unread; these two readouts test them. An independent plan review of the first
draft asked for strata, intervals and a convergence arm; they are included below.

1. **Where the gain at unseen pairs comes from (official; part `unseen`).** Correction 3 found two thirds of the
   +0.0033 over the smoothed chain at incidents whose (organization, detector set) pair has no reference in the fitting
   folds (29,101). There the chain backs off to p_org x p_sig / prior, renormalized: a product of separately smoothed
   rates. Each hybrid below takes one prediction at the unseen-pair incidents of a stratum and keeps the chain's
   prediction everywhere else. Its gain over the chain is the macro-F1 difference, as in rule 9.3.

   Hybrids:
   (i) the full model's marginal prediction (section 10: +0.0022);
   (ii) the full model without the pair-prior averaging; for unseen organizations the averaging over the organization
        prior is kept;
   (iii) the chain's product formula applied to the partial-pooling rates: p(organization-only sub-model) x
         p(detector-set-only sub-model) / prior, renormalized. The divisor is the chain's own (train-proper class
         shares, `src.baselines`);
   (iv) the additive organization + detector-set sub-model.

   The sub-models are fitted out of fold with their stored subset scales; iteration counts are recorded.

   Strata, by status in the fitting folds:
   - **primary**: organization seen, detector set seen in 2+ organizations. Only here do the hybrids separate the two
     mechanisms;
   - organization seen, set seen in exactly one other organization. The partial-pooling set block has no column here
     ("restriction"), while the chain's p_sig uses the other tenant's counts;
   - organization seen, set unseen. The chain is p_org here; there is no product;
   - organization unseen. The partial-pooling fits average over the organization prior ("marginal over the
     organization prior"); the chain uses the prior.

   Per hybrid and stratum the run reports:
   - the gain over the chain;
   - an organization-cluster interval (`paired_bootstrap`, 1,000 re-samples), for the mixed prediction against the
     chain and for (ii), (iii) and (iv) each against (i);
   - net argmax flips against the chain (correct minus wrong);
   - the log-loss contribution (additive per incident; it bears on the comparator's significant log-loss gain).
   Also reported: (ii) - (iv), the main effects fitted with the pair block against without it. Reproduction check: (i)
   over all unseen pairs equals `partial_pooling_cause.json`'s band-0 value within 1e-5.

   Readings, on the primary stratum. Gate: no reading unless (i)'s interval against the chain excludes 0.
   - "the jointly fitted additive back-off produces the gain": (iv) reaches at least 70% of (i)'s gain and (iii) at
     most 30%;
   - "the per-block shrinkage of the separate rates produces the gain": (iii) reaches at least 70% of (i)'s gain;
   - otherwise unread.
   If (ii) differs from (i) by more than 0.0005, the pair-prior averaging is reported as contributing, with its
   interval and flip count. The other strata are reported under their own names, not as "the product back-off". The
   1-4-reference part (+0.0012) is not covered.
2. **Organization protocol: the deficit against the detector-set lookup (draws 0-2; parts `org0`, `org1`, `org2`).**
   Every stored-scale organization-protocol fit stopped at the 500-iteration cap (15 of 15, `partial_pooling.json`).
   The readout therefore separates the cap from the shrinkage. Per draw, three out-of-fold fits:
   - A: the stored scales (organization 0.03, detector set 1, pair 0.03) at the 500-iteration cap; this reproduces
     section 8;
   - B: the same scales with up to 5,000 iterations;
   - C: the detector-set scale at 30 (practically unpooled), with up to 5,000 iterations.
   Iteration counts and the converged flag are recorded per fold.

   Definitions per draw:
   - Delta_X = macro-F1(X) - macro-F1(lookup), pooled, with an organization interval (1,000 re-samples);
   - removed(X | Y) = (Delta_X - Delta_Y) / (-Delta_Y), for Delta_Y < 0.

   Readings, each per draw first, then by the 2-of-3 rule:
   - Cap: "the iteration cap, not the shrinkage" if removed(B | A) >= 0.8 in 2 of 3 draws.
   - Shrinkage, read on converged fits only (B and C converged in every fold of the draw; otherwise that draw reads
     "unread (not converged)"):
     - "the detector-set shrinkage causes the deficit" if removed(C | B) >= 0.8 in 2 of 3 draws;
     - "not the shrinkage" if removed(C | B) < 0.3 in 2 of 3 draws;
     - otherwise "partly", the rest unread.
     A deficit of B in the 500+ band at sets whose lookup majority margin is >= 0.05 rules shrinkage out for that
     part, whatever C shows. With s = 1, a N(0, 1) prior barely moves the log-odds of a set with 500+ incidents.
   - C as an equivalence check: with s = 30 and the organization and pair blocks near 0, the fit approaches per-set
     frequencies. Its argmax is expected to agree with the lookup on >= 99.5% of incidents of 2+-organization sets,
     not counting those whose fitting majority is tied. Residual disagreements are listed by source: tied majority,
     single-organization set, unseen set, fold not converged, other.
   - Trade-off: the out-of-fold log-loss of B and C are reported, so the sentence reads "the log-loss-selected
     shrinkage costs x macro-F1 under argmax and saves y nats" (or its reverse).

   Mechanism readouts (fit B, descriptive):
   - softmax of the fitted intercept, averaged over folds, next to the fitting rows' global class mix and the mix of
     the rows without a detector-set column. The intercept is unpenalized and, with the organization and pair blocks
     near 0, is set mostly by the column-less rows;
   - the share of disagreements with the lookup where the model's class equals the intercept's argmax;
   - per-class F1 (BP, FP, TP) of A, B, C and the lookup, and the argmax disagreement rate;
   - a table of the model's and the lookup's classes on disagreements, with which one is right;
   - B's deficit on 2+-organization sets split by the set's fitting incidents (< 50, 50-499, 500+) crossed with the
     lookup's majority margin (< 0.05, >= 0.05), with the contribution rule of 9.2;
   - the per-organization macro-F1 difference against the lookup for A, B and C (organizations with >= 50 incidents,
     `src.tenant_readouts`). The deficit is a pooled one; per organization the model tied in all three draws.

   Draw-0 reproduction check: A's total within 0.0005 of correction 4's -0.0177. That checks determinism, not
   convergence. Draws 1 and 2 are the cleaner evidence, as in section 3 C. Any wording keeps that the deficit is pooled
   only.

## 12. Follow-up readouts: results and corrections to section 10 (after the claim check)

Results: `results/partial_pooling_cause2.json` (rules of section 11, committed before computing; train-proper only;
no test label is read).

**Correction 5 (added to correction 3).** Part 1 of the results file.

Gain over the smoothed chain on the primary stratum: unseen-pair incidents whose organization is seen and whose
detector set is seen in two or more fitting organizations (16,585 of 636,397 incidents).

| Prediction at these incidents | Macro-F1 gain over the chain | Share of the full model's gain |
|---|---|---|
| Full model | +0.0016 [0.0003, 0.0031] | 100% |
| Additive organization + detector-set sub-model | +0.0014 [0.0005, 0.0027] | 87% |
| Chain's product formula on the partial-pooling rates | +0.00001 [-0.0002, 0.0002] | 0.6% |

- The full model's gain comes from 1,014 net correct argmax changes among 3,417 changed predictions.
- The additive sub-model differs from the full model by -0.0002 [-0.0008, 0.0008], so its 87% share is not pinned
  down.
- The product formula uses the partial-pooling organization-only and detector-set-only rates. It differs from the full
  model by -0.0015 [-0.0031, -0.0003].
- The three sub-models use the same scales (organization 3, detector set 1). They differ only in whether the two
  effects are fitted jointly or separately.

The rule's reading is met on its point-share terms. In macro-F1, the gain at these pairs comes from the jointly fitted
organization and detector-set effects, not from shrinking the two rates separately. Why joint fitting beats the
product of separately fitted rates is unread.

Removing the averaging over the pair prior changes macro-F1 by -0.00007 [-0.00017, -0.00000]. This is below the rule's
0.0005 bar, so the averaging is not reported as contributing.

Log-loss (descriptive, no interval). The figures are contributions to the mean over all incidents, so they add up to
the comparator's 0.014 nats. Over all unseen pairs:
- the full model contributes -0.0064 nats against the chain;
- without the averaging, it contributes -0.0038;
- the additive sub-model contributes +0.0008, worse than the chain (+0.0005 on the primary stratum).

So the log-loss gain at unseen pairs does not come from the additive back-off. It comes from main effects fitted
alongside the pair block, plus the averaging.

The other strata: the full model's gains there have intervals that include 0.

| Stratum | Gain over the chain |
|---|---|
| Detector set unseen (the chain is p_org there) | +0.0006 [-0.0005, 0.0019] |
| Organization unseen | +0.00005 [-0.0001, 0.0002] |
| Set seen in one other organization | 0.0000 [-0.00005, 0.00003] |

Limits:
- This splits a gain that is itself within the tie margin (section 8).
- 19 of 20 fits stopped at the 500-iteration cap; the organization-only fit converged on fold 0. Correction 2 found
  the cap immaterial for the fold-0 cross-entropy of the det and org + det fits. Its effect on these incidents' argmax
  was not measured.
- One data split. The intervals are organization-cluster bootstraps of scoring noise, not refit variance.

## 13. Post hoc: where the log-loss gain sits, and why the joint fit beats the product (rules written before computing; `python -m src.partial_pooling cause3`)

Correction 5 leaves the log-loss split without intervals and the mechanism unread. Log-loss is where the model beats
the chain beyond noise: section 8, -0.014 nats [-0.020, -0.009]. Unseen pairs hold about 46% of that gain, so the
section also covers the seen pairs.

Data: train-proper only, stored scales. The hybrids (i)-(iv) of section 11 item 1 are refitted. An independent plan
review asked for the reference-band split, a sign-aware mechanism test and an exact decomposition; they are included.
19 of 20 fits stop at the 500-iteration cap. Correction 2 covers cross-entropy, not coefficients, so coefficient-based
readouts carry that caveat.

Reproduction check: (i)'s log-loss contribution over all unseen pairs equals correction 5's -0.006398 within 1e-6.

1. **Log-loss split with intervals.** Mixed probability predictions: the given prediction at the incidents of a set,
   the chain elsewhere. Log-loss differences use organization-cluster intervals (`paired_bootstrap`, metric log-loss,
   1,000 re-samples). They are means over all incidents, so the parts add up to the comparator's total.

   Readouts:
   - (a) The full model against the chain, split by the pair's references in the fitting folds (0 / 1-4 / 5-49 / 50+;
     the bands of rule 9.3). Reading: the band holding at least half of the total gain is named; if none does, the
     split is reported without a reading.
   - (b) Unseen pairs (all, and the primary stratum), telescoped:
     (i) - chain = [(i) - (ii)] + [(ii) - (iv)] + [(iv) - chain]. Each term gets its interval. Only this order can be
     built, because the additive model has no pair prior to average over.

   Readings for (b), on all unseen pairs (both can hold):
   - "the main effects fitted alongside the pair block carry the log-loss gain at unseen pairs" if the (ii) - (iv)
     interval lies below 0;
   - "the pair-prior averaging contributes" if the (i) - (ii) interval lies below 0;
   - otherwise, for either, "not separable".

   Descriptive:
   - concentration: the share of the full model's gain over the chain that comes from the top 1% of incidents (by
     per-incident gain) and from the top 5 organizations;
   - why (ii) beats (iv): the incident-weighted slopes, through the origin, of the full model's organization and
     detector-set effects on the additive model's, and the mean predicted entropy of (ii) and (iv) at unseen pairs.
2. **Why the joint fit beats the product (primary stratum).** On the primary stratum the organization is seen and the
   detector set has a column, so no averaging enters. For each contrast c (TP vs BP, FP vs BP), the product's log-odds
   minus the joint (additive) fit's log-odds is exactly the sum of three terms; renormalization cancels in log-ratios:

       T1 = a_org-only - a_joint
       T2 = b_det-only - b_joint
       T3 = mu_org-only + mu_det-only - log(prior ratio) - mu_joint

   The two candidates:
   - **Double counting.** The organization predicts which sets fire, so the separately fitted effects overlap and the
     product amplifies them. Then T1 + T2 dominates and points the same way as the joint log-odds.
   - **Divisor / shrinkage-target artefact.** The detector-set-only fit's unpenalized intercept is set largely by the
     column-less rows. So its rates are shrunk toward a mix other than the global prior that the product divides by.
     Then T3 dominates.

   With s = the sign of the joint log-odds per incident, let A_c = mean(s (T1 + T2)) and B_c = mean(s T3).

   Readings:
   - "the product double-counts (amplifies) what the organization and the detector set share" if, in both contrasts,
     A_c > 0 and A_c > |B_c|;
   - "the product's divisor / shrinkage target produces the gap" if |B_c| > |A_c| in both contrasts;
   - otherwise unread.

   Descriptive:
   - the incident means of T1, T2 and T3;
   - the share of (iii)'s extra log-loss over (iv) that comes from incidents where (iii) gives the true class less than
     0.05;
   - the sign-aware correlation between the organization-only and the detector-set-only effects;
   - both joint-on-separate slopes (organization side and detector-set side; a positive correlation and slopes below 1
     are the double-counting pattern);
   - where (iii) and (iv) predict different classes, the share where each is right.

## 14. Results of section 13 and corrections (after the claim check)

**Correction 6 (results of section 13; post hoc).** Results: `results/partial_pooling_cause3.json` (rules of section
13, committed before computing; train-proper only; no test label is read).

Reproduction. The stored values match correction 5 to their 5-decimal rounding:

| Prediction | All unseen pairs, now vs correction 5 | Primary stratum (same in both) |
|---|---|---|
| Full model | -0.0064 vs -0.006398 | -0.0042 |
| Without the averaging | -0.0038 vs -0.0038 | not stored here |
| Additive | +0.0008 vs +0.0008 | +0.0005 |
| Product | +0.0028 vs +0.0028 | +0.0015 |

The file's flag `reproduction_-0.006398` is false only because the check compared the rounded value with a 1e-6
tolerance, so the pre-written 1e-6 check was not evaluated. The code now compares the unrounded estimate.

**Log-loss.** The full model's log-loss gain over the smoothed chain is -0.0139 nats [-0.0199, -0.0088]. It is spread
over all four pair-reference bands; each 95% interval excludes 0, two of them barely:

| Pair references | Gain (nats) | Share of the gain | Share of incidents |
|---|---|---|---|
| 0 (unseen) | -0.0064 [-0.0087, -0.0044] | 46% | 4.6% |
| 1-4 | -0.0016 [-0.0026, -0.0002] | 12% | 5.7% |
| 5-49 | -0.0043 [-0.0088, -0.0009] | 31% | 18.5% |
| 50+ | -0.0016 [-0.0034, -0.0001] | 11% | 71% |

No band holds half, so none is named. Per incident, the gain is largest where the pair has few or no references.

Across incidents the gain is concentrated:
- the 1% of incidents with the largest gains carry 130% of the net gain;
- the other 99% are together net worse, by 30% of it;
- which incidents these are is unread;
- the 5 organizations with the largest gains carry 35% of it; their share of incidents is not recorded.

At unseen pairs, both pre-written readings are met. The decomposition has one order, the only one that can be built.
- The main effects fitted alongside the pair block carry -0.0046 [-0.0064, -0.0031].
- The averaging over the pair prior carries -0.0026 [-0.0038, -0.0017].
- The additive sub-model does not differ from the chain: +0.0008 [-0.0014, 0.0029].

Correction 5's sentence "it comes from main effects fitted alongside the pair block, plus the averaging" now holds
with intervals.

Descriptive, from fits stopped at the 500-iteration cap:
- On the fitting rows, the full model's organization and detector-set effects are smaller than the additive model's
  (incident-weighted slopes through the origin 0.76-0.90).
- At unseen pairs its predictions are less confident: mean entropy 0.538 nats vs 0.500 (chain 0.589).

One possible reading: the pair block absorbs tenant-specific deviations that the additive model loads onto its main
effects, which makes the additive model overconfident where the pair is new. Another is not excluded: the iteration
cap acting as uneven shrinkage on the larger model. Neither is tested.

**Why the product of separately fitted rates does worse than the joint additive fit** (primary stratum). Its gain over
the chain:
- macro-F1: +0.00001 vs +0.0014 (section 12);
- log-loss: +0.0015 [0.0011, 0.0020] vs +0.0005 [-0.0011, 0.0019].

There is no paired interval between the two. Neither pre-written reading is met, and the cause is unread.

- **Double counting fails.** Sign-weighted by the joint fit's log-odds, the product's organization and detector-set
  terms are less extreme than the joint fit's, not more: A = -0.15 (TP vs BP), -0.36 (FP vs BP).
- **The B test could not detect a level shift.** The intercept / divisor term T3 is constant within each fold, so its
  sign-weighted mean (B = -0.015, +0.011) is near 0 whenever the signs of the joint log-odds are balanced. T3's raw
  mean (+0.23, +1.26) is largely offset by the effect terms: mean T1 + T2 = -0.13, -1.13. How the level splits between
  intercepts and effects depends on each fit's parametrization and is not read.
- **Including T3, the product is less extreme overall.** On average its log-odds are less extreme than the joint fit's
  in the joint fit's direction: A + B = -0.16, -0.35.
- **The double-counting pattern does not appear in the effects.** On the fitting rows, the organization-only and
  detector-set-only effects are positively correlated (0.40, 0.64), but the joint-on-separate slopes are not both
  below 1: organization 0.97 / 0.83, detector set 1.04 / 1.19. These are slopes through the origin on uncentred
  effects, from fits at the cap.

Descriptive:
- 99.8% of the product's net extra log-loss over the additive model comes from incidents where it gives the true grade
  less than 0.05. That is the usual shape of a log-loss gap; the number of such incidents is not recorded.
- Where the two predict different grades (2,791 of 16,585 incidents), the additive model is right in 57%, the product
  in 27%.

The product thus also loses in argmax, not only in confidence; why is unread.

Limits:
- As in section 12: one data split; organization-cluster bootstrap of scoring noise, not refit variance.
- 19 of 20 fits stopped at the 500-iteration cap. Correction 2 checked that for cross-entropy only, not for
  coefficients.
- The product's divisor is the train-proper grade prior, including the scored fold, as in section 12. Its effect is
  far below these differences.

## 15. Post hoc: why the product of separately fitted rates does worse (rules written before computing; `python -m src.partial_pooling cause4`)

Correction 6 left this unread. Its B statistic could not see a level shift, and there was no paired interval between
the product (iii) and the additive fit (iv). Here each candidate is tested by correcting only that thing and measuring
how much of the gap closes. An independent plan review of the first draft asked for cross-fitted corrections, a matched
correction of (iv), a size-dependent level candidate, a level fix inside the omitted-variable correction, a scalar
temperature, a validity guard and a stop rule; they are included.

Data: the primary stratum of section 11 item 1 (16,585 incidents). Train-proper only; stored scales. The
organization-only, detector-set-only and joint (organization + detector set) fits are refitted out of fold. Their
out-of-fold (iii) and (iv), T1-T3 (section 13) and E terms are stored.

Not candidates:
- the renormalization and the probability-space product: the renormalized product is exactly log-additive, since the
  per-incident normalizers cancel;
- the divisor's form: any divisor is a per-fold constant in log-odds, so the level correction L bounds it.

**Gap and gate.** G = log-loss of (iii) minus log-loss of (iv), on the primary stratum. Predictions are mixed with the
chain elsewhere, as in section 13. G gets a paired organization-cluster interval (1,000 re-samples), and so does the
macro-F1 difference. The readings are interpreted only if G's interval lies above 0. Otherwise: "the product is not
shown to be worse in log-loss".

**Corrections.** Each is cross-fitted: for fold k, its parameters are fitted by log-loss on the primary-stratum
out-of-fold rows of the other four folds, then applied to fold k. The fold-j rows come from fits that saw fold k; with
2-4 parameters this nesting leak is negligible. Each correction is applied to both (iii) and (iv), and the gap is read
against the corrected (iv).
- **L (level):** a class shift delta (two free values) on log p.
- **LS (level and scale):** one scalar temperature tau times log p, plus delta. A scalar multiple of log p does not
  depend on normalization.
- **Lb (size-dependent level):** delta per band of the detector set's fitting incidents (< 50, 50-499, 500+). This is
  the shrinkage-target candidate. The detector-set-only fit's unpenalized intercept is set by the column-less rows,
  and small sets keep it, because their effect is shrunk to about 0.
- **C+L (omitted variable plus level), (iii) only:** log p of (iii) minus (E_org + E_set), then a cross-fitted delta.
  - E_org = the joint fit's detector-set effects averaged over the organization's fitting incidents (0 for sets
    without a column).
  - E_set = the joint fit's organization effects averaged over the set's fitting incidents.
  - It is read against L applied to (iv).

Closed share of X = (G - G_X) / G, where G_X = log-loss(iii after X) - log-loss(iv after X); C+L uses (iv after L).

**Validity guard for C+L.** Per contrast, T1 is regressed on E_org and T2 on E_set, with an intercept and fold fixed
effects, over the primary stratum. If any slope lies outside [0.7, 1.3], or any R^2 is below 0.5, a failure of C+L
reads "the approximation is not valid; candidate untested".

Readings (if the gate passes):
- "a level (intercept / divisor) artefact" if L closes >= 70%;
- "the detector-set-only fit's shrinkage target (a size-dependent level)" if Lb closes >= 70% and L closes < 30%;
- "an amplitude miscalibration" if LS closes >= 70% and L closes < 30%;
- "the product's departure equals the other key's average carried by each separate rate" if either
  - C+L closes >= 70% and L closes < 30%, or
  - C+L closes at least 40 points more than L,
  and the guard passes. C uses the joint fit's own coefficients, so a pass is close to an identity. It restates what
  the product carries; it is not an independent mechanism. Correction 6's "double counting fails" referred to
  amplification in the joint fit's direction. Each separate rate can carry the other key's average against that
  direction, which is consistent with A < 0.
- Several readings may hold; all are reported.
- **Stop rule.** Otherwise the reading is "unread". The chain of cause readouts on this gain, which lies within the
  macro-F1 tie margin, ends here.

Descriptive:
- the mean of e = T1 + T2 + T3 per contrast, by the set's fitting-incident band and by the organization's
  fitting-incident band (< 100, 100-999, 1,000+);
- G split by whether the product is more or less confident than (iv) (lower or higher predicted entropy);
- the fitted delta and tau per fold;
- each corrected (iii)'s macro-F1 difference against the matched (iv);
- a probability-space E variant: E_org = log of the mean joint p over the organization's fitting rows - (mu_joint +
  a_joint), and likewise for the set, with C+L recomputed on it.

Convergence check (fold 0): the three fits are refitted with up to 5,000 iterations, and G and the mean e on fold 0's
primary stratum are recomputed. This separates the iteration cap from every candidate.

Limits: one data split; 19 of 20 main fits at the 500-iteration cap, with the fold-0 check above.

## 16. Post hoc: the large-set disagreement with the detector-set lookup (rule written after a look at saved predictions; `python -m src.partial_pooling cause5`)

Section 11 item 2 left the shrinkage reading unread: the unpooled arm C did not converge in any fold. Its pre-written
statement on the 500+ band applies, though. A deficit at sets with 500+ fitting incidents and a majority margin
>= 0.05 rules shrinkage out for that part, and in every draw most of the deficit sits in the 500+ band.

A scratch look at the saved draw-0-2 predictions found that almost all disagreements where the model says BP and the
lookup says TP fall on one detector set with about 60,000 fitting incidents. This rule was written after that look, so
the readout is descriptive and labelled as such. It uses no new fits: saved fit-B predictions
(`data/processed/partial_pooling/org*__B.npy`), the lookup, train-proper labels.

Per draw:
- the disagreements (model BP, lookup TP) by detector set, and the top set's share of them;
- for the top set:
  - its fitting-fold class counts and the model's mean P;
  - the true class mix of its scored incidents;
  - its 5 largest fitting organizations, by incidents, with their TP shares;
  - its fitting class shares without those 5 organizations.

Reading, "giant organizations set the pooled majority", if in 3 of 3 draws all four hold:
- the top set holds >= 80% of these disagreements;
- its scored incidents' majority is BP;
- its fitting majority without the 5 largest organizations is not TP;
- the model's argmax there is BP.

Otherwise unread. What the model does for this set (an organization-adjusted set effect) is described, not tested.

## 17. Results of section 15 and corrections (after the claim check)

**Correction 7 (results of section 15; post hoc).** Results: `results/partial_pooling_cause4.json` (rules of section
15, committed before computing in f60291a; train-proper only; no test label is read). Primary stratum: 16,585 of
636,397 incidents. Figures are contributions to the mean over all incidents unless stated otherwise.

**The gate fails.** The paired log-loss gap between the product (iii) and the joint additive fit (iv) is G = +0.0010
nats [-0.0003, +0.0027] (organization-cluster bootstrap, 1,000 re-samples). The product is not shown to be worse in
log-loss, so no candidate reading is interpreted. With the gap itself not shown, the stop rule applies a fortiori: the
chain of cause readouts on this comparison ends here.

**Macro-F1: a tie.** The paired difference is -0.0013 [-0.0027, -0.0005]. It excludes 0 but lies wholly inside the
+-0.005 tie margin, so by the project's rule it is a tie. Its cause is unread and, by the stop rule, not pursued.

**Amendment to correction 6** (and to the titles of section 13 item 2 and section 15). The heading "Why the product of
separately fitted rates does worse than the joint additive fit" is replaced by "The product of separately fitted rates
against the joint additive fit".
- Correction 6 had no paired interval; the paired ones are given above.
- Its "99.8% of the product's net extra log-loss" describes a gap not shown to differ from 0.
- Its argmax figures stand: 2,791 disagreements, the additive fit right in 57%, the product in 27%. So does the paired
  macro-F1 difference above, which is within the tie margin.

**Descriptive, not read.** Closed shares are ratios to a G whose interval includes 0, so each G_X is given with its
interval:

| Correction (both models unless stated) | G_X (nats) | Closed share | Macro-F1, (iii) after X minus (iv) after X |
|---|---|---|---|
| none | +0.0010 [-0.0003, 0.0027] | - | -0.0013 [-0.0027, -0.0005] |
| L | +0.0011 [-0.0003, 0.0028] | -0.10 | -0.0011 [-0.0024, -0.0003] |
| LS | +0.0006 [-0.00001, 0.0014] | 0.38 | -0.0012 [-0.0026, -0.0004] |
| Lb | +0.0013 [-0.0001, 0.0034] | -0.36 | -0.0011 [-0.0024, -0.0002] |
| C+L ((iii) only, vs (iv) after L) | +0.0040 [0.0024, 0.0062] | -3.03 | -0.0014 [-0.0025, -0.0006] |
| C+L, probability-space E | +0.0009 [0.0006, 0.0012] | 0.09 | -0.00029 [-0.00049, -0.00015] |

- No correction closes 70% of the point gap.
- C+L's validity guard fails: fold-fixed-effect slopes 0.11-0.58 and R^2 0.03-0.78, against the required 0.7-1.3 and
  at least 0.5. Even with a passing gate, the omitted-variable candidate would be untested.
- The cross-fitted temperature is 0.42-0.43 for the product and 0.44-0.45 for the joint fit, in every fold. A log-loss
  fit flattens both models' log-probabilities by more than half on this stratum. How much each model gains from it is
  not stored.
- The product's log-odds departure from the joint fit, e = T1 + T2 + T3, as a mean per contrast (TP vs BP / FP vs BP):

  | Band | e | Incidents |
  |---|---|---|
  | Detector set < 50 fitting incidents | +0.30 / +0.41 | 3,482 |
  | Detector set 50-499 | +0.41 / +0.41 | 4,221 |
  | Detector set 500+ | -0.13 / -0.10 | 8,882 |
  | Organization < 100 fitting incidents | +0.14 / +0.22 | 10,356 |
  | Organization 100-999 | +0.06 / +0.04 | 4,862 |
  | Organization 1,000+ | -0.08 / -0.15 | 1,367 |

  A per-band level correction (Lb) does not close the point gap (-0.36).
- Split by confidence (no intervals): the 7,877 of 16,585 incidents where the product's predicted entropy is lower than
  the joint fit's contribute +0.0022; the rest contribute -0.0012.
- Convergence, fold 0 only. With a 5,000-iteration cap the three fits converge (487, 740 and 616 iterations). Fold 0's
  gap per primary incident is 0.0662 nats both at the 500 cap and at convergence (0.06617 vs 0.06620). Mean e moves
  from 0.075 / 0.035 to 0.072 / 0.033. Fold 0's per-incident gap is about 1.8 times the pooled one (about 0.037 nats per
  primary incident).

Limits: one data split; the intervals bootstrap scoring noise, not refit variance; 19 of 20 main fits stopped at the
500-iteration cap, checked on fold 0 only.

**What the report may say.** "On unseen (organization, detector set) pairs whose organization is seen and whose
detector set is seen in two or more organizations (16,585 of 636,397 training incidents), multiplying separately fitted
organization and detector-set rates and fitting the two effects jointly do not differ beyond noise in log-loss (+0.0010
nats [-0.0003, +0.0027]). In macro-F1 the product is lower by 0.0013 [0.0005, 0.0027], inside the +-0.005 tie margin.
Why the two differ was not identified." Not to be written: "the joint fit beats the product", or any mechanism. Double
counting, level / divisor, shrinkage target and amplitude were all tested, and none was read.

## 18. Results of section 11 item 2 and section 16 (after the claim check)

**Correction 8 (results of section 11 item 2 and section 16; post hoc).** Results:
- `results/partial_pooling_cause2.json`, part 2 (rules of section 11 item 2, committed in b23209b before the runs);
- `results/partial_pooling_cause5.json` (section 16; the rule was written after a scratch look at saved predictions and
  committed in 9b9ca61 before the run; descriptive).

Train-proper only; no test label is read.

*Not the iteration cap.* Refitting the stored scales to convergence (fit B: 914-1,034 iterations, 15 of 15 folds
converged) leaves the pooled macro-F1 deficit against the detector-set lookup on new organizations in place:
-0.0177 [-0.0323, -0.0049] / -0.0129 [-0.0265, -0.0015] / -0.0272 [-0.0520, -0.0056] in draws 0 / 1 / 2
(organization-cluster intervals). Convergence removes 0.1% / 1.9% / 0% of the 500-iteration deficit.

*Detector-set shrinkage: ruled out for one part, otherwise unread.* The practically unpooled arm C (detector-set scale
30) did not converge in any of its 15 folds at 5,000 iterations, so the planned reading is unread. The bands are by
fitting incidents of the set and the lookup's majority margin; contributions follow rule 9.2, without intervals:

| Band | Draw 0 | Draw 1 | Draw 2 | Shrinkage |
|---|---|---|---|---|
| 500+ incidents, margin >= 0.05 | -0.0053 (30%) | -0.0041 (32%) | -0.0163 (60%) | ruled out by the statement written before the run |
| 500+ incidents, margin < 0.05 | -0.0093 | -0.0064 | -0.0072 | neither tested nor ruled out |
| All other bands together | at most -0.0011 | at most -0.0011 | at most -0.0011 | - |

The 500+, margin < 0.05 band covers 16,456 / 41,079 / 34,037 incidents.

*Where the model and the lookup disagree (descriptive).* They disagree on 6.4% / 5.0% / 6.8% of incidents. In 99% /
96% / 99% of these the model predicts BP, the argmax of its fitted intercept. Who is right on the disagreements:

| Right on the disagreements | Draw 0 | Draw 1 | Draw 2 |
|---|---|---|---|
| The model | 18,735 | 14,428 | 19,779 |
| The lookup | 10,861 | 8,389 | 13,315 |
| Neither | 10,808 | 8,750 | 10,218 |

The model's TP F1 is 0.12 in each draw against the lookup's 0.18 / 0.16 / 0.21, while its BP F1 is higher by
0.008-0.012. Macro-F1 weights the classes equally, so the TP F1 lost outweighs the extra correct incidents.

*One detector set (descriptive; selected after a look at the predictions).*
- 97% / 97% / 94% of the disagreements where the model says BP and the lookup says TP (30,351 / 22,509 / 36,014) fall
  on one detector set. It has 52,615-63,803 fitting incidents in the folds where these disagreements occur.
- Its true-TP incidents among them (6,890 / 4,653 / 9,540) are 63% / 55% / 72% of all disagreements the lookup gets
  right. Its share of the macro-F1 deficit was not computed.
- Its fitting majority is TP in each of those folds, by 2.5-15.9 points of share (for example 27,571 TP vs 22,225 BP).
- On its disagreement incidents the model's mean probabilities are BP 0.42, FP 0.21, TP 0.36. The true grades there
  are BP 14,675 / 10,529 / 16,812, FP 7,985 / 6,683 / 7,474, TP 6,890 / 4,653 / 9,540.
- The set's grade differs sharply by organization. Among its five largest fitting organizations, some are 97-100% TP,
  some 0-1% TP, and the largest (11,492 incidents) is 43% TP. Without those five, BP leads TP by 6-12 points in 8 of 10
  folds; TP leads by 0.5 and 2.2 points in two draw-0 folds.
- Section 16's reading "giant organizations set the pooled majority" needs all four conditions in 3 of 3 draws. Draw 0
  fails the condition on the fitting majority without the five largest, so the reading is unread. Two of the four
  conditions were computed on the disagreement incidents rather than on all of the set's scored incidents, and the
  model-argmax condition holds by construction.

*Per organization.* The per-organization macro-F1 difference against the lookup has an interval containing 0 in all
three draws for A, B and C (means -0.0012 to +0.0058, upper bounds up to +0.012). No per-organization difference is
shown.

*Correction 4's "Why the model loses to the per-set majority on multi-organization sets is unread" becomes:*
- The deficit is not the iteration cap.
- For the part at sets with 500+ fitting incidents and a majority margin of at least 0.05 (30-60% of it), it is not
  the detector-set shrinkage. For the rest, the cause is unread.
- Most of the disagreements the lookup wins are TP incidents of one large detector set whose grade differs sharply
  between organizations. On that set's disagreements the model predicts BP where the pooled fitting majority is TP,
  and BP is the true grade more often than TP. The TP F1 this costs outweighs the gain under macro-F1.
- Why the fitted model ranks BP above TP for this set, for example because organization effects absorb its TP-heavy
  tenants, is not tested.

**What the report may say in the H4 straw-man paragraph** (replacing "(cause unread)" after "lower pooled by
0.013-0.027"): "(intervals exclude 0; the per-organization difference is not shown to differ from 0). Fitting to
convergence leaves the deficit unchanged. The two disagree on 5-7% of new-organization incidents, almost always with the
model predicting BP. There the model is right more often than the lookup (for example 18,735 vs 10,861 incidents in
draw 0), but it loses TP F1 (0.12 vs 0.16-0.21), which macro-F1 weights equally. Most of the TP incidents it misses come
from one large detector set whose TP share ranges from 0% to 100% across organizations. Why the model favours BP there
has not been tested." Not to be written: "organization-adjusted", "not shrinkage" without the band restriction,
"mostly one set" as a share of the deficit, "tie".

## 19. Post hoc: the new-organization deficit - decision rule or probability model (rules written before computing; `python -m src.partial_pooling cause6`)

Correction 8 leaves open why fit B loses to the detector-set lookup in pooled macro-F1 on new organizations, although
it is right more often on their disagreements. An independent plan review of the first draft asked for changes; they
are applied:
- the "no tenant blocks" arm was dropped: it passes by construction;
- the decision rule was added as the leading candidate;
- a coefficient readout was added;
- the top set's share is computed both ways;
- a stop rule was added.

**Disclosure.** These rules were written before any result. However, a dry run of the code, made to catch errors
before the commit, computed readouts (a) and (b) from the saved predictions: they need no fit. So their values were
seen before this section was committed, and the rules below were not changed after seeing them. Only readout (c), the
coefficients, needs a fit, and it was not seen.

**Stop rule.** This is the last cause readout on the new-organization deficit. Whatever it reads goes into the H4
paragraph.

Data: train-proper only; draws 0-2; saved fit-B predictions (`data/processed/partial_pooling/org*__B.npy`); one
refit per draw for the coefficients.

**Analytic note (not a reading).** In the 500+, margin < 0.05 band, the top set's smallest fitting margin is 0.025,
about 1,500 incidents. A N(0, 1) prior on the set effect cannot flip a majority of that size, so section 11's
statement extends to those rows.

Readouts:
- **(a) Top set** (no fits; its id recorded per draw; all of its scored incidents):
  - its share of B's pooled deficit, both ways: B replaced by the lookup on the top set (the deficit removed), and the
    lookup replaced by B on the top set (the deficit created);
  - the 500+, margin < 0.05 band's deficit split into the top set and the rest;
  - the top set's true class mix and B's predicted mix.
- **(b) Decision rule** (no fits). Two predictions, each compared with the lookup (pooled macro-F1, organization
  interval):
  - B's probabilities with leave-one-fold-out class weights (`src.org_protocol.lofo_weights`, as for the official
    comparator rows);
  - the "smoothed detset" probabilities with the same weighting.
- **(c) Coefficients.** One refit of B per draw, stored scales, up to 5,000 iterations, on the fold where the top set
  has most scored incidents. Report:
  - softmax(mu + b_top): the prediction for a new organization, i.e. a typical tenant;
  - the incident-weighted mean of the fitted probabilities over the top set's fitting rows, with each row's own
    organization and pair effects;
  - the set's pooled fitting rates;
  - the organization-weighted mean of its tenants' rates;
  - a_o + c_od of its 5 largest tenants (TP vs BP contrast), against the prior sd 0.03.

  The gap between the first two is the gap between subject-specific and population-averaged predictions (Zeger, Liang
  and Albert 1988, *Biometrics* 44:1049-1060).

Readings:
- **Decision rule, from (b).**
  - "the deficit is the argmax decision rule under macro-F1, not the probability model" if the class-weighted B minus
    the lookup has an interval including 0 or lying above it, in at least 2 of 3 draws;
  - "the probability model" if it lies below 0 in at least 2 of 3 draws;
  - otherwise "partly".
- **Typical tenant, from (c).** "the new-organization prediction is the typical tenant's, below the incident-weighted
  rate" if, in at least 2 of 3 draws, both hold:
  - softmax(mu + b_top) has argmax BP while the incident-weighted fitted mean and the pooled rates have argmax TP;
  - the 5 largest tenants' |a_o + c_od| exceed 0.03 by a factor of 10 or more.

  Otherwise unread.

## 20. Results of section 19 (after the claim check)

**Correction 9 (results of section 19; post hoc).** The values of (a) and (b) were computed by a dry run and seen before
the rules were committed, and the rules were not changed; (c) was not seen. Results: `results/partial_pooling_cause6.json`.

**(a) The top set.** The same detector set is the top set in all three draws: 67,695 scored incidents, true mix BP
27,549 / FP 10,807 / TP 29,339. Its share of fit B's pooled deficit, computed both ways (no intervals):

| | Draw 0 | Draw 1 | Draw 2 |
|---|---|---|---|
| Pooled deficit | -0.0177 | -0.0129 | -0.0272 |
| Removed by putting the lookup in place of B on the set | 0.0154 (87%) | 0.0109 (85%) | 0.0233 (86%) |
| Created by B alone on the set, the lookup elsewhere | -0.0151 (85%) | -0.0107 (83%) | -0.0226 (83%) |

- B predicts BP for all of the set's incidents in draws 0-1 and for 99% in draw 2.
- The lookup follows each fold's fitting majority. It predicts TP for 29,550 / 21,865 / 34,462 of them (44% / 32% /
  51%) and BP for the rest.
- In the 500+, margin < 0.05 band, the set contributes -0.0093 / -0.0066 / -0.0074 and the rest of the band +0.0000 /
  +0.0002 / +0.0003. The remainder of the set's contribution lies in folds where its margin is 0.05 or more.

**(b) The decision rule.** With leave-one-fold-out class weights, B minus the unweighted lookup is +0.045 [0.000, 0.085]
/ +0.028 [-0.026, 0.095] / -0.051 [-0.092, -0.014]. The pre-written reading "the deficit is the argmax decision rule
under macro-F1, not the probability model" is met (2 of 3 draws). But the control does not support its second half:
- the same weighting applied to the smoothed detector-set rates gives -0.003 [-0.014, 0.005] / +0.052 [0.008, 0.095]
  / +0.042 [-0.000, 0.086] against the lookup;
- weighted B minus the weighted smoothed rates is +0.047 / -0.024 / -0.093 (point estimates).

So class weighting lifts a plain detector-set rate as much as B, and with the same decision rule B does not beat the
plain rate in 2 of 3 draws. The "not the probability model" half of the reading is not supported by its own control.

**(c) The coefficients.** The refits converged (914-994 iterations) on the fold where the set has most scored
incidents.
- In that fold the set's pooled fitting majority is BP in all three draws (BP 0.497 / 0.389 / 0.411 vs TP 0.233 /
  0.384 / 0.400). The lookup therefore also predicts BP there, and (c) does not describe the folds where B and the
  lookup disagree.
- B's new-organization prediction for the set is BP 0.43-0.46, TP 0.26-0.32. On the TP-vs-BP contrast it lies between
  the pooled rates and the organization-weighted mean of tenant rates (BP 0.40-0.41, TP 0.26-0.27): halfway in draw 0,
  at the organization-weighted value in draw 1, closer to it in draw 2.
- The incident-weighted fitted mean equals the pooled rates, as the set effect's score equation implies.
- The five largest tenants' TP shares range from 0% to 100%. Their organization + pair effects (TP vs BP) range from
  -2.1 to +2.7, against the stored scale 0.03.
- The "typical tenant" reading is unread: condition 1 fails in 3 of 3 draws, and condition 2 fails in draw 1 (effect
  0.16).
- The fitted tenant effects lie far outside the stored scale. With that scale, the model's population-averaged and
  subject-specific predictions for a new organization coincide (section 8). So the gap to the pooled rate is not the
  Zeger-Liang-Albert averaging gap.
- Not tested (stop rule): whether the narrow shared scale, or the fold assignment of a few 0%- or 100%-TP tenants,
  produces B's BP prediction in folds whose majority is TP.

**H4 paragraph** (replacing section 18's sentence after "lower pooled by 0.013-0.027"): "Post hoc, with the readout
rules committed after two of their values were seen: 83-87% of the deficit sits in one large detector set whose TP
share ranges from 0% to 100% across its largest tenants. On it the model predicts BP for (almost) all new-organization
incidents in every fold, while the lookup follows each fold's fitting majority and predicts TP for 32-51% of them.
Under macro-F1 the comparison depends on the decision rule. With class weights chosen on other folds, the model reaches
or exceeds the lookup in two of three draws. But the same weighting lifts the plain smoothed detector-set rate as much
or more, and the weighted model is below the weighted plain rate in two of three draws. Why the model keeps BP for this
set where the fold majority is TP has not been tested."

Not to be written: "largely the argmax decision", "not the probability model" without its control, "typical tenant",
"behaves like a subject-specific prediction", "ties", or "the lookup predicts the incident-weighted majority". The chain
of cause readouts on the new-organization deficit ends here (stop rule).
