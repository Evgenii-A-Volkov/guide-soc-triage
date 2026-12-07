# Stage 5: where the within-organization TP ranking edge on new organizations comes from (content and memory)

Written before any number of section 2 is computed (the stored values quoted in section 1 were read beforehand).
Organization protocol only (train-proper out-of-fold predictions, three organization fold draws); no test label is
read; no model is fitted.

## 1. Question

On organizations unseen in training, LightGBM with content + memory ranks true positives (TPs) inside an organization
better than the likelihood-ratio rule chain (LR chain, its alpha chosen by pooled macro-F1;
`docs/stage5_tenant_readouts_design.md` section 6: within-organization TP-AUC +0.055 [0.043, 0.068], three-draw mean
over 676 organizations). How much of that edge does each feature family reach alone, and is the increment of the joint
model over each single family separated from zero?

Stored values (read before this note): within-organization TP-AUC, draws 0 / 1 / 2 (`results/tenant_readouts.json`
`three_draw`): LightGBM content-only 0.672 / 0.668 / 0.674; memory-only 0.667 / 0.667 / 0.668; content + memory 0.691 /
0.694 / 0.699; LR chain 0.634 / 0.640 / 0.643. With every tied (TP, non-TP) pair counted as a win, the LR chain reaches
at most 0.675 (`results/tenant_readouts_cause.json`, 7.2% tied pairs). Pooled over incidents, content + memory minus
content-only is +0.019 [-0.018, 0.054], +0.011 [-0.024, 0.042], +0.008 [-0.020, 0.036] (organization intervals,
`results/org_protocol{,_s1,_s2}.json` `tp_auc_pairs`): not separated in any draw.

## 2. What runs (`python -m src.tenant_readouts attribution` -> `results/tenant_attribution.json`)

Same organizations and the same code as section A of the tenant readouts: organizations with at least 50 incidents
and at least 5 TP and 5 non-TP (the same 676 in every draw and row, asserted); per-organization TP-vs-rest ROC-AUC
(ties counted as half); `paired_orgs` (mean per-organization difference, percentile interval from 2,000 organization
re-samples, seed 0, shares higher / lower / tied); per draw, and the primary three-draw estimate (per-organization
differences averaged over the three draws, one organization bootstrap).

Paired differences:
- (a) primary: content + memory minus content-only;
- (c) secondary: content + memory minus memory-only;
- (b) secondary: content-only minus the LR chain, at its macro-F1 alpha and its log-loss alpha;
- (d) secondary: memory-only minus the LR chain, at both alphas;
- check: content + memory minus the LR chain (macro-F1 alpha) must reproduce the stored primary 0.0555 of
  `lgbm base+memory - LR chain` `tp_auc_within_org` (to 1e-4).

Shares of the edge E = (content + memory) minus LR chain, per draw from organization-averaged AUCs (descriptive, no
interval): content alone (content-only minus chain) / E, memory alone (memory-only minus chain) / E, and the
order-free (Shapley) split of E between the two families. Each per-draw denominator is asserted > 0.

Ties (`tie_bounds`, per organization): tied-pair share and the strict / optimistic AUC bounds for content-only,
memory-only, content + memory and the LR chain; organization-averaged per draw.

Pooled: the stored `tp_auc_pairs` of (a) are cited (not recomputed); no pooled share is printed.

Asserts: each row's per-draw organization-averaged within-organization AUC reproduces `tenant_readouts.json`
`three_draw` (LightGBM rows to 4 decimals, the stored reproduction difference is 0.0; the LR chain to 0.001, the
tolerance used there for float32 rule scores); the organization set is the same 676 for every row and draw.

Interval caveat (as tenant readouts section 2): re-sampling organizations treats them as exchangeable; the interval
includes each organization's own small-sample noise but not fold-model training variance, which the three draws show
only partly; organizations scored by the same fold model are not independent. The interval describes spread over
tenants; it is not a test of the learner. This matters here because (a) and (c) compare two LightGBM models trained on
the same folds; the per-draw values are therefore printed next to every three-draw interval.

## 3. Wording rule (fixed before the run; replaces the plan v4.2 H4 rule, which did not consider the memory-only row,
the tie bound or the pooled pairs)

- If the three-draw intervals of (a) and (c) both exclude 0: "Within organizations, content alone reaches X-Y% of the
  model's edge over the likelihood-ratio chain and cross-organization memory alone a similar Z-W%; together they add
  a separated +a [lo, hi] over content alone (+c [lo, hi] over memory alone); the two overlap (per-organization
  intervals over tenants; per draw +a0 / +a1 / +a2). Pooled over incidents the increment over content alone is not
  separated in any draw (+0.008 to +0.019)."
- If only one of (a), (c) excludes 0: the same sentence with "not separated" for the other.
- If neither: "content alone and memory alone each reach most of the edge within noise; their joint increment is not
  separated".
- (b) clause: if content-only's AUC (ties counted as half) is at or below the LR chain's tie-optimistic bound in the
  three-draw mean, add "part or all of content's lead over the chain may be score resolution (ties counted as half)";
  the same for memory-only and (d).
- Never "mostly content", never "comes from content, the rest from memory"; shares are printed with "ties counted as
  half".

## 4. Expectations (written before the run)

(a) +0.019 to +0.026 per draw, three-draw interval excluding 0 (organization-bootstrap SE about 0.004-0.006). (c) about
+0.025 to +0.03, interval excluding 0. (b) about +0.03 to +0.04, (d) about +0.025 to +0.03, both intervals above 0, but
the tie clause applies to both. Content and memory shares each about one half to two thirds, summing above 100%.

## 5. Test use

None. The organization protocol uses train-proper incidents only.

## 6. Run record

README row 22 (tenant readouts) lists the step; `src.run_all` step `tenant_attribution`.

## 7. Results and adopted wording

Results: `results/tenant_attribution.json` (every assert passed: 676 organizations in every row and draw, stored
within-organization AUCs reproduced, content + memory minus LR chain 0.0555 as stored). Expectations of section 4:
(a), (b), (c), (d) right; "content and memory shares summing above 100%" right in draw 0 only (124% / 101% / 99%).

> "Within organizations, content alone reaches 51-66% of the model's edge over the likelihood-ratio chain and
> cross-organization memory alone a similar 43-58% (per draw, ties counted as half; memory's share is the lower one in
> each draw, the difference not tested); together they add a separated +0.024 [0.015, 0.032] over content alone
> (+0.027 [0.020, 0.035] over cross-organization memory alone); the two intervals overlap (per-organization intervals
> over tenants; per draw +0.019 / +0.026 / +0.025). Pooled over incidents the increment over content alone is not
> separated in any draw (+0.008 to +0.019). Part or all of content's and of memory's lead over the chain may be score
> resolution, i.e. may lie in incident pairs the chain scores as equal: with every tied pair counted as a win the chain
> reaches 0.675, above content-only's 0.671 and memory-only's 0.667 (ties counted as half; three-draw means). The same
> bound covers the increment over memory alone: memory-only ties 7.2% of pairs and reaches 0.703 with those counted as
> wins, above the joint model's 0.695."

Not read: why the per-organization increment is separated while the pooled one is not (organizations weighted
equally vs pooled incidents dominated by large organizations: different estimands). In draw 0 content-only (0.672) is
above the chain's tie-optimistic bound (0.670); the content tie clause holds in the three-draw mean and in draws 1-2.
