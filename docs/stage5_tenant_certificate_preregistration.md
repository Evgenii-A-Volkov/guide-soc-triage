# Auto-closing with a tenant-level guarantee - pre-registration

Committed before any number of this file is computed (a first draft was revised after a design review on label-free
arithmetic only: number of eligible tenants per grid point, bet caps; no label of this experiment was read). Development
data only: train-proper out-of-fold (OOF) scores, re-drawn by organization. No calibration-slice certificate and no
test label are used here; a certificate on the official calibration slice and a test readout would need their own note.

## 1. Question

The stage-3 and stage-4 certificates treat incidents as exchangeable. When calibration organizations differ from
deployment organizations they exceed alpha: on the train-proper pool, the stage-3 global threshold in 28% / 35% of
organization re-draws at alpha 0.5% / 1% (`results/group_close_redraws.json`, org, global s3) and every incident-level
certificate in 35-71% at alpha 1% (`results/cluster_close_redraws.json`; `docs/stage4_f1_preregistration.md` section
11). The design-effect correction (F2) is a heuristic. A managed security service provider (MSSP) promises something to
each customer ("tenant"). This note asks: what does a guarantee whose unit is the tenant cost in closed share, how does
that cost depend on the number of calibration tenants, and does it hold under organization re-draws?

## 2. Target

For a threshold lambda, a tenant's realized risk is its TP share among its incidents with score <= lambda.

PRIMARY, tolerance: with probability >= 1 - delta over the calibration draw, q(lambda) <= epsilon, where q(lambda) is
the probability that a new tenant that closes at least M_MIN incidents has realized risk > alpha. epsilon = 0.1,
M_MIN = 50, delta = 0.1.

The per-tenant violation object is "realized risk > alpha" (decided here): it is what the customer sees, and it is
testable without modelling per-tenant true risk. It is strongly affected by binomial discreteness at M_MIN = 50: at
alpha 1% a tenant closing 50-99 incidents violates on any single TP (a tenant at true risk 0.5% violates with
probability 22% at n = 50, 9% at n = 100); at alpha 0.5%, any TP among 50-199 closed is a violation, so the target is
then effectively "zero-TP tenants". The noise-floor readout of section 4 separates this from tenant heterogeneity.

Validity. Tenants are treated as i.i.d. draws from a tenant population (organization re-draws approximate this).
Eligibility E_i and violation V_i at a threshold are functions of tenant i's own scores and labels, so given
K = sum E_i the eligible calibration tenants' V_i are i.i.d. Bernoulli(q(lambda)), q(lambda) = P(V = 1 | E = 1);
P(Bin(K, epsilon) <= V) is a valid p-value for H0: q(lambda) > epsilon. Grid and start use development organizations
only. The statement is over the data window: eligibility is the closed count over the window.

Tenants below M_MIN at a threshold are outside the statement. They are still closed by the same threshold; their closed
volume and pooled realized risk are reported separately. A second arm that closes nothing for them is reported as an
accounting arm, not an online policy (it uses the end-of-window closed count).

## 3. Procedures

Scores, two scopes:
- Seen tenants: OOF scores of lgbm_tuned base+memory (the stage-3 / F1 pool, 636,397 incidents). The model saw every
  organization in training; re-drawing organizations changes which tenants calibrate, not which the model saw.
  Calibration and evaluation tenants are scored by different official-fold models, so exchangeability is approximate
  here too.
- New tenants: organization-protocol OOF scores of LightGBM base+memory, fold draws 0, 1, 2 (`data/processed/oof_org`,
  `oof_org_s1`, `oof_org_s2`): every incident is scored by a model trained without its organization. Tenants in
  different folds are scored by different fold models, so tenant exchangeability is approximate.

Re-draws: whole organizations split into calibration (N_CAL incidents), development (150,000) and evaluation (the
rest), as `src.group_close.split_draw`. Seen scope: 300 draws; new scope: 100 draws per fold draw (300 in all); seed 0.
Calibration size arms: N_CAL = 70,711 (primary: the size of the official calibration slice) and N_CAL = 250,000
(secondary), so that the price can be read against the number of eligible calibration tenants K.

Grid: development-score quantiles at closed shares 0.25%, 0.5%, ..., 95% (label-free, as `src.group_close`).

- T-tol (primary). Start from development tenants (disjoint organizations; Learn-then-Test allows an order chosen on
  independent labeled data), the F1 rule (`src.group_close.start_index`) transferred to tenants: per grid point, K_dev
  and the violation share q_dev of eligible development tenants; predicted calibration K~ = round(K_dev x n_cal /
  n_dev), n_cal = the realized calibration incident count (whole organizations, label-free); predicted rejection probability P(Bin(K~, q_dev) <= c(K~)), with c(K) the largest V whose p-value at epsilon is
  <= delta; start = the grid point maximizing (predicted rejection probability x development closed count) among points
  with predicted rejection probability >= 0.5; none -> closes nothing. Then fixed-sequence testing toward more closing
  on the calibration tenants: p(lambda) = P(Bin(K, epsilon) <= V); stop at the first p > delta (K = 0 is a
  non-rejection). (A start at the lowest grid point would stop at step 1: the label-free median K at 0.25% closed is
  0 / 1 in the two scopes.)
- Conformal selection (baseline, not designed for this target; Jin and Candes, arXiv:2210.01408): conformal p-value for
  each evaluation incident j, p_j = (1 + #{calibration TPs i with s_i <= s_j}) / (n_cal + 1) (n_cal = all calibration
  incidents; "<=" so that tied scores do not make it anti-conservative), then Benjamini-Hochberg at level alpha over
  the evaluation incidents. It controls the expected TP share among the closed incidents (incident-weighted) for
  exchangeable incidents; its mean realized risk is the relevant readout.
- Global s3 (reference): the stage-3 incident-level LTT.
Alphas 0.5% and 1% (0.1% is not reachable for tenants at M_MIN = 50). delta = 0.1, epsilon = 0.1.
Not included: a tenant-weighted mean test (a [0,1]-bounded betting test needs at least about 230 eligible zero-risk
tenants at alpha 1% to reach 1 / delta, more than the eligible calibration tenants available; the mean is reported as a
readout only); Lee-Ren hierarchical e-BH (per-tenant e-values need hundreds of zero-TP closures per tenant, the
lifecycle volume floor); per-tenant switch-on as a competitor on these draws (a later item).

Synthetic check before the real run (`tests/test_tenant_certificate.py`): simulated tenants with known heterogeneous
risks and sizes drawn from the GUIDE organization-size distribution. It passes if T-tol's violation rate of q is
<= delta (+ Monte Carlo noise) when q is near or above epsilon, and it closes something when q is well below epsilon. The simulation
parameters of the validity case were chosen on simulated data only, so that the procedure certifies in a share of the
repetitions at thresholds whose true q is close to epsilon (a case in which nothing is certified would test nothing).

## 4. Readouts (per scope, N_CAL arm, policy, alpha)

On the evaluation organizations of each draw: closed share and TP loss share (all tenants; inside / outside the
statement); share of eligible evaluation tenants with realized risk > alpha (mean, 90th percentile over draws, and
share of draws above epsilon); tenant-weighted mean realized risk; incident-level realized risk; K at the certified
threshold; share of draws closing anything (and the readouts among closing draws, since global s3 closes in only about
half of the organization draws at alpha 1%).
- Noise floor per draw at the certified lambda: sum over eligible evaluation tenants of P(Bin(n_i, r_bar) > alpha n_i)
  / K_eval, with r_bar the pooled realized risk among their closed incidents: the violation share a homogeneous
  population with the same sizes would show.
- Validity readout (primary for E1): per draw, the violation share among eligible tenants of the non-calibration
  organizations (development + evaluation) at the certified threshold - the finite-population q the guarantee is about
  (calibration organizations are excluded: they passed the test).
- Boundary reference (secondary): lambda* = the largest grid point whose all-pool violation share among eligible
  tenants is <= epsilon (its share reported), an oracle reference fit on the whole pool; the share of draws in which
  the evaluation share at lambda* exceeds epsilon is reported next to the policies' evaluation shares (the evaluation
  share's spread depends on lambda and arm; at lambda* it is reported per cell).
- Per draw (saved): closing, closed share, violation shares, K at the start and at the certified threshold, first
  p-value; the price X (section 6) is computed from them; the new scope is also reported per fold draw.
- Secondary at the primary's certified threshold: the violation share for M_MIN = 100 and 300.

## 5. Expectations (written before any number)

Known before the run (label-free arithmetic): c(K) = -1 for every K below 22, and at N_CAL 70,711 the median number of
eligible calibration tenants in the seen scope is 1 / 6 / 7 / 13.5 / 21 / 50.5 at 1 / 5 / 10 / 20 / 30 / 50% closed, so
T-tol can only certify thresholds that close about 30% or more (new scope about 20%). Much of E2 and of the "not
certifiable" branch is therefore arithmetic; the labels decide only whether V is small enough at those closed shares.

- E1 (validity, primary): over all draws (a draw that closes nothing counts as no violation), the share of draws whose
  non-calibration violation share at T-tol's threshold exceeds epsilon is <= delta + 2 sqrt(delta (1 - delta) / D)
  (0.135 at D = 300). The evaluation share against the boundary reference is secondary. A cell in which T-tol closes
  in fewer than 30 draws is "validity not exercised on real data" (the synthetic check carries it); "E1 holds" is not
  written for it.
- E2: at N_CAL 70,711, T-tol closes far less than global s3, or nothing in most draws, in both scopes (known: at the
  stage-3 global 1% threshold, 46 of 215 official-test organizations with >= 200 closed exceed 1%, `results/auto_close.json`,
  post hoc); at N_CAL 250,000 it closes something in most draws (direction only).
- E3 (known from stage 3, not a test): in the new-tenant scope T-tol closes nothing or little at alpha 1% (the lowest
  1% of new-organization P(TP) is about 21% TP, `docs/stage3_preregistration.md` section 10).
- E4: conformal selection's mean realized risk is <= alpha in the seen-tenant scope, while its tenant violation share
  is above epsilon.

## 6. What would change the report

- The price: X = mean over all draws of (global s3 closed share - T-tol closed share), a policy's closed share being 0
  in draws where it closes nothing, with the 5th-95th percentile of the per-draw difference; among-closing values are
  secondary.
- T-tol closes something and E1 holds: "a guarantee whose unit is the tenant holds under organization re-draws and
  costs X points of closed share against the incident-level threshold at K eligible calibration tenants"; it then
  replaces the F2 heuristic as the tenant-shift answer (F2 kept as a reference).
- T-tol closes nothing in most draws at N_CAL 70,711: "with about K calibration tenants above the volume floor, a
  tenant-level tolerance at alpha is not certifiable"; the N_CAL 250,000 arm and the binomial give the number of
  tenants needed.
- The synthetic check fails: no real run until the fault is found.

## 7. Wording rules

Never "safe", "guaranteed for every customer". A tolerance certificate is "with probability >= 90% over the
calibration draw, at most 10% of new tenants that close at least 50 incidents see a TP share above alpha among their
closed incidents, for tenants exchangeable with the calibration tenants, over the data window".
