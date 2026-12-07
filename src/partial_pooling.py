"""Partial pooling of organization and detector-set grade conventions (docs/stage5_partial_pooling_design.md, v4).

Usage (from the repository root, after src.baselines, src.entity_lookup, src.models, src.org_protocol, src.combiner):
    python -m src.partial_pooling official   # decomposition, recovery test, official comparator rows
    python -m src.partial_pooling org        # organization-protocol comparator rows (3 draws), after official
    python -m src.partial_pooling cause      # post hoc cause readouts (design section 9)
    python -m src.partial_pooling cause2 <part>   # follow-up readouts (design section 11): unseen | org0 | org1 |
                                                  # org2 | summary -> results/partial_pooling_cause2.json
    python -m src.partial_pooling cause3     # post hoc (design section 13) -> results/partial_pooling_cause3.json
    python -m src.partial_pooling cause4     # post hoc (design section 15) -> results/partial_pooling_cause4.json
    python -m src.partial_pooling cause5     # post hoc, descriptive (design section 16) -> results/partial_pooling_cause5.json
    python -m src.partial_pooling cause6     # post hoc (design section 19) -> results/partial_pooling_cause6.json
    -> results/partial_pooling.json

Model: multinomial logit eta_k = mu_k + a_{org,k} + b_{detset,k} + c_{(org,detset),k}; a penalized multinomial
regression (joint posterior mode; sklearn LogisticRegression, lbfgs, L2, C = 1) on sparse one-hot blocks scaled by
per-block s, so a block's effects have prior N(0, s^2 C) (Gelman and Hill 2007, ch. 12). The detector-set block holds
only the sets seen in >= 2 organizations of the fitting rows (single-organization sets live in the pair block).
Scales: coordinate search on one inner split by held-out log-loss, per block subset. Unseen organizations / pairs get
the prior-averaged (marginal) prediction: softmax averaged over N_MC prior draws of the missing effects.
"""
import itertools
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.baselines import codes
from src.config import PROCESSED_DIR, RESULTS_DIR, SEED, to_json
from src.metrics import K, log_losses, macro_f1, paired_bootstrap

TP = 2
C_REG = 1.0
GRID = [0.1, 0.3, 1.0, 3.0, 10.0]
EDGE = {0.1: 0.03, 10.0: 30.0}
BLOCKS = ("org", "det", "pair")
N_BOOT = 1000
N_MC = 200
MAX_ITER = 500
OFFSET_SCALE = 30.0
LN2 = np.log(2)
OUT = RESULTS_DIR / "partial_pooling.json"


# ---------------------------------------------------------------- design and fit


class Keys:
    def __init__(self, org, det):
        self.org = codes(org)
        self.det = codes(det)
        self.pair = codes(org, det)
        self.offset = None                      # optional (n, K) unpenalized-ish columns
        # split-pair check (design section 4): pairs of single-organization detector sets / of multi-organization sets
        n_org = pd.DataFrame({"d": self.det, "o": self.org}).drop_duplicates().groupby("d").size()
        single = n_org.reindex(self.det).to_numpy() == 1
        self.NONE = int(self.pair.max()) + 1
        self.pair_single = np.where(single, self.pair, self.NONE)
        self.pair_multi = np.where(~single, self.pair, self.NONE)

    def __getitem__(self, b):
        return getattr(self, b)


def block_columns(keys, rows_fit, b):
    """Codes of block b that get a column: seen in the fitting rows (detector sets: in >= 2 organizations)."""
    k = keys[b][rows_fit]
    if b in ("pair_single", "pair_multi"):
        u = np.unique(k)
        return u[u != keys.NONE]
    if b != "det":
        return np.unique(k)
    pairs = np.unique(np.stack([k, keys.org[rows_fit]], 1), axis=0)
    n_org = np.bincount(pairs[:, 0], minlength=keys.det.max() + 1)
    return np.flatnonzero(n_org >= 2)


def design(keys, cols, rows, blocks, scales, offset=False):
    mats = []
    for b in blocks:
        pos = np.full(keys[b].max() + 1, -1)
        pos[cols[b]] = np.arange(len(cols[b]))
        c = pos[keys[b][rows]]
        ok = c >= 0
        mats.append(sps.csr_matrix((np.full(ok.sum(), scales[b]), (np.flatnonzero(ok), c[ok])),
                                   shape=(len(rows), len(cols[b]))))
    if offset:
        mats.append(sps.csr_matrix(OFFSET_SCALE * keys.offset[rows]))
    return sps.hstack(mats).tocsr() if mats else sps.csr_matrix((len(rows), 0))


class Fit:
    """One penalized fit on rows_fit with the given blocks and scales; marginal predictions for unseen keys."""

    def __init__(self, keys, y, rows_fit, blocks, scales, offset=False, max_iter=MAX_ITER):
        self.keys, self.blocks, self.scales, self.offset = keys, tuple(blocks), dict(scales), offset
        self.cols = {b: block_columns(keys, rows_fit, b) for b in self.blocks}
        X = design(keys, self.cols, rows_fit, self.blocks, scales, offset)
        if X.shape[1] == 0:
            self.prior = np.bincount(y[rows_fit], minlength=K) / len(rows_fit)
            self.model, self.iterations, self.converged = None, 0, True
            return
        self.model = LogisticRegression(C=C_REG, max_iter=max_iter, tol=1e-6)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.model.fit(X, y[rows_fit])
        self.iterations = int(np.max(self.model.n_iter_))
        self.converged = not any("converge" in str(x.message).lower() for x in w)

    def proba(self, rows, seed=SEED, average=None):
        """average: blocks whose unseen keys are averaged over their prior (default: every missing block)."""
        if self.model is None:
            return np.tile(self.prior, (len(rows), 1))
        X = design(self.keys, self.cols, rows, self.blocks, self.scales, self.offset)
        eta = self.model.decision_function(X)
        miss = np.zeros(len(rows), bool)
        sd = np.zeros((len(rows), 0))
        missing_blocks = []
        for b in ("org", "pair", "pair_single", "pair_multi"):
            if b in self.blocks and (average is None or b in average):
                unseen = ~np.isin(self.keys[b][rows], self.cols[b])
                if b.startswith("pair_"):
                    unseen &= self.keys[b][rows] != self.keys.NONE
                miss |= unseen
                missing_blocks.append((b, unseen))
        p = softmax(eta)
        if miss.any():
            rng = np.random.default_rng(seed)
            idx = np.flatnonzero(miss)
            acc = np.zeros((len(idx), K))
            for _ in range(N_MC):
                e = eta[idx].copy()
                for b, unseen in missing_blocks:
                    draw = rng.normal(0, self.scales[b] * np.sqrt(C_REG), size=(len(idx), K))
                    e += draw * unseen[idx][:, None]
                acc += softmax(e)
            p[idx] = acc / N_MC
        return p

    def effects(self, b):
        """(n_cols, K) fitted effects of block b (coefficient x scale)."""
        start = sum(len(self.cols[x]) for x in self.blocks[:self.blocks.index(b)])
        return self.model.coef_.T[start:start + len(self.cols[b])] * self.scales[b]


def softmax(e):
    e = e - e.max(1, keepdims=True)
    p = np.exp(e)
    return p / p.sum(1, keepdims=True)


def bits(y, p):
    return log_losses(y, p) / LN2


# ---------------------------------------------------------------- scales, out-of-fold, Shapley


def select_scales(keys, y, fit_rows, val_rows, blocks, passes=2, log=None, offset=False):
    """Coordinate search per block (grid, edge extension, ties to the smaller s) by validation log-loss."""
    if not blocks:
        return {}
    s = {b: 1.0 for b in blocks}
    cache = {}

    def score(sc):
        key = tuple(sc[b] for b in blocks)
        if key not in cache:
            f = Fit(keys, y, fit_rows, blocks, sc, offset)
            cache[key] = float(bits(y[val_rows], f.proba(val_rows)).mean())
            if log is not None:
                log.append({"blocks": list(blocks), "scales": list(key), "val_bits": round(cache[key], 6),
                            "iterations": f.iterations, "converged": f.converged})
            print("  scales", blocks, key, round(cache[key], 5), flush=True)
        return cache[key]
    for _ in range(passes):
        for b in blocks:
            grid = list(GRID)
            best = min(grid, key=lambda g: (round(score({**s, b: g}), 9), g))
            while best in EDGE and EDGE[best] not in grid:          # extend the grid at an edge
                grid.append(EDGE[best])
                best = min(grid, key=lambda g: (round(score({**s, b: g}), 9), g))
            s[b] = best
    return s


def oof(keys, y, fold, rows, blocks, scales, offset=False):
    out = np.zeros((len(rows), K))
    meta = []
    for k in range(5):
        tr, te = rows[fold[rows] != k], rows[fold[rows] == k]
        f = Fit(keys, y, tr, blocks, scales, offset)
        out[fold[rows] == k] = f.proba(te)
        meta.append({"fold": k, "iterations": f.iterations, "converged": f.converged})
    return out, meta


SUBSETS = [tuple(b for b in BLOCKS if b in c) for r in range(4) for c in itertools.combinations(BLOCKS, r)]


def shapley_from(ll):
    """ll: {subset: total (or mean) cross-entropy}. Shapley shares of the reduction intercept -> all blocks."""
    base, full = ll[()], ll[BLOCKS]
    vals = {b: 0.0 for b in BLOCKS}
    for order in itertools.permutations(BLOCKS):
        have = []
        for b in order:
            before = ll[tuple(x for x in BLOCKS if x in have)]
            have.append(b)
            vals[b] += (before - ll[tuple(x for x in BLOCKS if x in have)]) / 6
    tot = base - full
    return {b: v / tot for b, v in vals.items()}


def hierarchical_from(ll):
    """Marginality-respecting split (the interaction only after both main effects): organization and detector set
    share the reduction intercept -> org + det by their two-block Shapley values; the pair block gets the further
    reduction org + det -> all three. Shares of the total reduction intercept -> all three."""
    base, main, full = ll[()], ll[("org", "det")], ll[BLOCKS]
    o = 0.5 * ((base - ll[("org",)]) + (ll[("det",)] - main))
    d = 0.5 * ((base - ll[("det",)]) + (ll[("org",)] - main))
    tot = base - full
    return {"org": o / tot, "det": d / tot, "pair": (main - full) / tot}


def shares_with_ci(per_inc, org, mask=None, seed=0):
    """Shapley shares (and tenant share) with an organization Poisson bootstrap of the per-incident log-losses."""
    m = np.ones(len(org), bool) if mask is None else mask
    oc = codes(org[m])
    per = np.stack([np.bincount(oc, weights=per_inc[s][m]) for s in SUBSETS], 1)
    w = np.random.default_rng(seed).poisson(1.0, size=(N_BOOT, len(per)))
    boot = w @ per
    out = {"incidents": int(m.sum())}
    for name, fn in [("hierarchical (primary)", hierarchical_from), ("three-block Shapley (nested blocks)", shapley_from)]:
        point = fn(dict(zip(SUBSETS, per.sum(0))))
        bs = [fn(dict(zip(SUBSETS, row))) for row in boot]
        r = {}
        for b in BLOCKS:
            v = [x[b] for x in bs]
            r[b] = {"share": round(point[b], 4), "ci": [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]}
        t = [x["org"] + x["pair"] for x in bs]
        r["tenant (org + pair)"] = {"share": round(point["org"] + point["pair"], 4),
                                    "ci": [round(float(q), 4) for q in np.percentile(t, [2.5, 97.5])]}
        out[name] = r
    out["bits_per_incident"] = {"+".join(s) or "intercept": round(float(per_inc[s][m].mean()), 5) for s in SUBSETS}
    return out


# ---------------------------------------------------------------- official


def load():
    from src.memory_sets import load_inc
    from src.models import load_common
    sp, y, _ = load_common()
    _, sig = load_inc()
    return sp, y, np.asarray(sig)


def decomposition(keys, y, fold, rows, org, log, passes=2, offset=False, scales_given=None):
    scales, per_inc, meta = {}, {}, {}
    inner_fit, inner_val = rows[fold[rows] != 0], rows[fold[rows] == 0]
    for sub in SUBSETS:
        sc = (scales_given[sub] if scales_given is not None else
              select_scales(keys, y, inner_fit, inner_val, sub, passes, log, offset))
        scales[sub] = sc
        p, m = oof(keys, y, fold, rows, sub, sc, offset)
        per_inc[sub] = bits(y[rows], p)
        meta["+".join(sub) or "intercept"] = {"scales": sc, "folds": m}
        print("subset", sub, sc, round(float(per_inc[sub].mean()), 5), flush=True)
    return scales, per_inc, meta, p


def official():
    t0 = time.time()
    sp, y, sig = load()
    fold = sp["fold_official"].to_numpy()
    rows = np.flatnonzero(fold >= 0)
    org = sp["OrgId"].to_numpy()
    keys = Keys(org, sig)
    yr = y[rows]
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    log = []
    det_orgs = pd.DataFrame({"d": keys.det[rows], "o": keys.org[rows]}).drop_duplicates().groupby("d").size()
    multi = det_orgs.reindex(keys.det[rows]).to_numpy() >= 2
    shares = np.bincount(yr, minlength=K) / len(yr)
    A = {"rows": int(len(rows)), "prior_entropy_bits": round(float(-(shares * np.log2(shares)).sum()), 5),
         "detector_sets_single_org": int((det_orgs == 1).sum()), "detector_sets": int(len(det_orgs)),
         "incident_share_single_org_sets": round(float((~multi).mean()), 4)}
    scales, per_inc, meta, p_full = decomposition(keys, y, fold, rows, org[rows], log)
    A["scales_per_subset"] = {"+".join(s) or "intercept": scales[s] for s in SUBSETS}
    A["scales_at_extended_edge"] = {"+".join(s): [b for b, v in scales[s].items() if v in EDGE.values()]
                                    for s in SUBSETS if s}
    A["fits"] = meta
    A["full_model_bits"] = round(float(per_inc[BLOCKS].mean()), 5)
    A["intercept_bits"] = round(float(per_inc[()].mean()), 5)
    A["full_share_of_prior_entropy"] = round(float(per_inc[BLOCKS].mean() / per_inc[()].mean()), 4)
    A["shapley_all"] = shares_with_ci(per_inc, org[rows])
    A["shapley_multi_org_detector_sets"] = shares_with_ci(per_inc, org[rows], multi)
    A["shapley_folds_1_4"] = shares_with_ci(per_inc, org[rows], fold[rows] != 0)
    A["shares_per_fold_hierarchical"] = {k: {b: round(v, 4) for b, v in hierarchical_from(
        {s: per_inc[s][fold[rows] == k].sum() for s in SUBSETS}).items()} for k in range(5)}
    base = json.loads((RESULTS_DIR / "baselines.json").read_text(encoding="utf-8"))
    A["counting_information_bits"] = base.get("information_bits_train_oof")
    hm = A["shapley_multi_org_detector_sets"]["hierarchical (primary)"]["pair"]
    if not (hm["ci"][0] > 0 and hm["share"] >= 0.05):          # design section 4: run before reading a failure
        A["split_pair_scale_check"] = split_pair_check(keys, y, fold, rows, multi, scales[BLOCKS], per_inc)
    # convergence: the selected full model refitted with max_iter doubled
    f1 = Fit(keys, y, rows[fold[rows] != 0], BLOCKS, scales[BLOCKS])
    f2 = Fit(keys, y, rows[fold[rows] != 0], BLOCKS, scales[BLOCKS], max_iter=2 * MAX_ITER)
    v = rows[fold[rows] == 0]
    A["convergence_check"] = {"iterations": [f1.iterations, f2.iterations], "converged": [f1.converged, f2.converged],
                              "fold0_bits_diff": round(float(bits(y[v], f1.proba(v)).mean() - bits(y[v], f2.proba(v)).mean()), 7)}
    A["convergence_check"]["pass_1e-4"] = bool(abs(A["convergence_check"]["fold0_bits_diff"]) <= 1e-4)
    # stability: full-model scales re-chosen on fold 1 (one pass)
    s1 = select_scales(keys, y, rows[fold[rows] != 1], rows[fold[rows] == 1], BLOCKS, passes=1, log=log)
    p1, _ = oof(keys, y, fold, rows, BLOCKS, s1)
    A["stability_fold1_scales"] = {"scales": s1, "full_model_bits": round(float(bits(yr, p1).mean()), 5)}
    # fitted (shrunken) effect variances per block and contrast, incident-weighted
    fa = Fit(keys, y, rows, BLOCKS, scales[BLOCKS])
    A["fitted_effect_variance_shrunken"] = {}
    for b in BLOCKS:
        eff = fa.effects(b)
        pos = np.full(keys[b].max() + 1, -1)
        pos[fa.cols[b]] = np.arange(len(fa.cols[b]))
        c = pos[keys[b][rows]]
        e = np.where(c[:, None] >= 0, eff[np.maximum(c, 0)], 0.0)
        A["fitted_effect_variance_shrunken"][b] = {"TP vs BP": round(float(np.var(e[:, 2] - e[:, 0])), 4),
                                                   "FP vs BP": round(float(np.var(e[:, 1] - e[:, 0])), 4)}
    res["log_scale_search"] = log
    res["official"] = {"A_decomposition": A}
    OUT.write_text(to_json(res, indent=1, default=float), encoding="utf-8")
    # content offset arm (scales of the main decomposition)
    keys.offset = np.log(np.clip(np.nan_to_num(full_rows(sp, np.load(PROCESSED_DIR / "oof" / "lgbm__base.npy"), fold)), 1e-9, 1))
    _, per_off, meta_off, _ = decomposition(keys, y, fold, rows, org[rows], None, offset=True, scales_given=scales)
    res["official"]["A_content_offset_arm"] = {"note": "descriptive: training rows' offsets come from models that saw "
                                               "the scored fold", "shapley": shares_with_ci(per_off, org[rows]),
                                               "fits": meta_off}
    keys.offset = None
    OUT.write_text(to_json(res, indent=1, default=float), encoding="utf-8")
    res["official"]["B_recovery"] = recovery(keys, y, fold, rows, org, scales)
    OUT.write_text(to_json(res, indent=1, default=float), encoding="utf-8")
    res["official"]["C_comparators"] = official_comparators(sp, y, fold, rows, p_full)
    OUT.write_text(to_json(res, indent=1, default=float), encoding="utf-8")
    print("official done", round(time.time() - t0), "s")


def split_pair_check(keys, y, fold, rows, multi, s_full, per_inc):
    """The full model with the pair block split in two (pairs of single-organization detector sets / of
    multi-organization sets), each with its own scale (one pass, organization and detector-set scales fixed); the
    hierarchical pair share on the multi-organization incidents recomputed with it."""
    blocks = ("org", "det", "pair_single", "pair_multi")
    inner_fit, inner_val = rows[fold[rows] != 0], rows[fold[rows] == 0]
    sc = {"org": s_full["org"], "det": s_full["det"], "pair_single": s_full["pair"], "pair_multi": s_full["pair"]}
    for b in ("pair_single", "pair_multi"):
        sc[b] = min(GRID, key=lambda g: (round(float(bits(y[inner_val], Fit(keys, y, inner_fit, blocks, {**sc, b: g})
                                                          .proba(inner_val)).mean()), 9), g))
    p, meta = oof(keys, y, fold, rows, blocks, sc)
    ll = {k: v for k, v in per_inc.items()}
    ll[BLOCKS] = bits(y[rows], p)
    m = multi
    shares = hierarchical_from({k: v[m].sum() for k, v in ll.items()})
    return {"scales": sc, "fits": meta, "hierarchical_multi_org": {b: round(v, 4) for b, v in shares.items()}}


def full_rows(sp, arr_proper, fold):
    out = np.full((len(sp), arr_proper.shape[1]), np.nan)
    out[fold >= 0] = arr_proper
    return out


def soft_cross_entropy(keys, rows, sub, sc, p_true):
    """Population projection of p_true onto a block subset: the subset fitted with soft labels (every row three
    times, weights p_true); returns the expected cross-entropy (bits per incident) under p_true."""
    if not sub:
        q = np.tile(p_true.mean(0), (len(rows), 1))
    else:
        cols = {b: block_columns(keys, rows, b) for b in sub}
        X = design(keys, cols, rows, sub, sc)
        m = LogisticRegression(C=C_REG, max_iter=MAX_ITER, tol=1e-6)
        m.fit(sps.vstack([X] * K).tocsr(), np.repeat(np.arange(K), len(rows)), sample_weight=p_true.T.ravel())
        q = m.predict_proba(X)
    return float((p_true * -np.log2(np.clip(q, 1e-15, 1))).sum(1).mean())


def recovery(keys, y, fold, rows, org, scales):
    """Design section B: two truths on the real design - (i) the fitted official full model, (ii) the same with its
    organization and pair effects set to 0; true shares from the soft-label population projections; recovered shares
    from one simulated label draw (search: one pass for (org), (det), (org, det) and the full model; the other subsets,
    unused by the hierarchical split, keep their real-data scales)."""
    out = {}
    rng = np.random.default_rng(SEED)
    s_full = scales[BLOCKS]
    f = Fit(keys, y, rows, BLOCKS, s_full)
    truths = {"fitted model": softmax(f.model.decision_function(design(keys, f.cols, rows, BLOCKS, s_full))),
              "organization and pair effects set to 0": softmax(f.model.decision_function(
                  design(keys, f.cols, rows, BLOCKS, {**s_full, "org": 0.0, "pair": 0.0})))}
    for name, p_true in truths.items():
        true_ll = {sub: soft_cross_entropy(keys, rows, sub, scales[sub], p_true) for sub in SUBSETS}
        truth = hierarchical_from(true_ll)
        ysim = y.copy()
        ysim[rows] = (rng.random(len(rows))[:, None] > np.cumsum(p_true, 1)).sum(1)
        inner_fit, inner_val = rows[fold[rows] != 0], rows[fold[rows] == 0]
        given = dict(scales)
        for sub in [("org",), ("det",), ("org", "det"), BLOCKS]:      # every subset the hierarchical split uses
            given[sub] = select_scales(keys, ysim, inner_fit, inner_val, sub, passes=1)
        s3 = given[BLOCKS]
        _, per_inc, meta, _ = decomposition(keys, ysim, fold, rows, org[rows], None, scales_given=given)
        rec = hierarchical_from({sb: v.sum() for sb, v in per_inc.items()})
        out[name] = {"true_shares": {b: round(v, 4) for b, v in truth.items()},
                     "true_bits": {"+".join(sb) or "intercept": round(v, 5) for sb, v in true_ll.items()},
                     "recovered_shares": {b: round(v, 4) for b, v in rec.items()},
                     "tenant_true": round(truth["org"] + truth["pair"], 4),
                     "tenant_recovered": round(rec["org"] + rec["pair"], 4),
                     "recovery_scales_full": s3, "fits": meta}
        print("recovery", name, {k: out[name][k] for k in ["tenant_true", "tenant_recovered"]}, flush=True)
    t = [v["tenant_true"] for v in out.values()]
    out["informative"] = bool(abs(t[0] - t[1]) >= 0.15)
    out["identified"] = bool(out["informative"] and all(abs(v["tenant_true"] - v["tenant_recovered"]) <= 0.10
                                                        for k, v in out.items() if isinstance(v, dict)))
    return out


def official_comparators(sp, y, fold, rows, p_full):
    from src.org_protocol import lofo_weights
    yr = y[rows]
    org = codes(sp["OrgId"].to_numpy()[rows])
    z = np.load(PROCESSED_DIR / "lookups" / "train_OOF.npz")
    assert (z["rows"] == rows).all()
    comps = {"smoothed (org, detector set) chain": z["proba__smoothed"].astype(float),
             "smoothed content + entity chain": z["proba__smoothed c+e"].astype(float),
             "LightGBM keys": np.load(PROCESSED_DIR / "oof" / "lgbm__keys.npy").astype(float)}
    w_pp, _ = lofo_weights(yr, p_full, fold[rows])
    out = {"partial pooling": {"macro_f1": round(macro_f1(yr, p_full.argmax(1)), 4),
                               "macro_f1_lofo": round(macro_f1(yr, w_pp), 4),
                               "log_loss_nats": round(float(log_losses(yr, p_full).mean()), 4),
                               "tp_auc": round(float(roc_auc_score(yr == TP, p_full[:, TP])), 4)}, "pairs": {}}
    for name, pc in comps.items():
        d = paired_bootstrap(yr, p_full.argmax(1), pc.argmax(1), clusters=org, n_boot=N_BOOT)
        dl = paired_bootstrap(yr, p_full, pc, metric="log_loss", clusters=org, n_boot=N_BOOT)
        out["pairs"][name] = {"macro_f1": round(macro_f1(yr, pc.argmax(1)), 4),
                              "log_loss_nats": round(float(log_losses(yr, pc).mean()), 4),
                              "pp_minus_macro_f1": [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)],
                              "pp_minus_log_loss": [round(dl["estimate"], 4), round(dl["ci_low"], 4), round(dl["ci_high"], 4)]}
    look = z["pred__lookup"].astype(int)
    if len(look) != len(rows):                  # the hard lookup is stored full-length (-1 = not scored)
        look = look[rows]
    assert (look >= 0).all()
    d = paired_bootstrap(yr, p_full.argmax(1), look, clusters=org, n_boot=N_BOOT)
    out["pairs"]["lookup (hard)"] = {"macro_f1": round(macro_f1(yr, look), 4),
                                     "pp_minus_macro_f1": [round(d["estimate"], 4), round(d["ci_low"], 4), round(d["ci_high"], 4)]}
    print(out, flush=True)
    return out


# ---------------------------------------------------------------- organization protocol


def org_protocol():
    from src.memory_sets import org_fold_column
    from src.tenant_readouts import (MODEL, eligible, load_rows, org_groups, paired_orgs, per_org_acc, per_org_auc,
                                     per_org_f1)
    t0 = time.time()
    res = json.loads(OUT.read_text(encoding="utf-8"))
    assert "official" in res, "run the official part first"
    sp, y, sig = load()
    org_ids = sp["OrgId"].to_numpy()
    keys = Keys(org_ids, sig)
    proper = sp["fold_official"].to_numpy() >= 0
    rows = np.flatnonzero(proper)
    yp = y[rows]
    oc = codes(org_ids[rows])
    groups = org_groups(oc)
    f1_set, auc_set = eligible(yp, groups)
    log = []
    fold0 = sp[org_fold_column(0)].to_numpy()
    scales = select_scales(keys, y, rows[fold0[rows] != 0], rows[fold0[rows] == 0], BLOCKS, 2, log)
    out = {"scales_draw0_inner": scales, "draws": {}}
    flags = {"org_macro_f1": [], "tp_auc_within_org": []}
    for seed in [0, 1, 2]:
        fold = sp[org_fold_column(seed)].to_numpy()
        p, meta = oof(keys, y, fold, rows, BLOCKS, scales)
        saved = load_rows(seed, proper)
        D = {"fits": meta, "partial pooling": {
            "macro_f1": round(macro_f1(yp, p.argmax(1)), 4), "log_loss_nats": round(float(log_losses(yp, p).mean()), 4),
            "tp_auc": round(float(roc_auc_score(yp == TP, p[:, TP])), 4),
            "org_mean_macro_f1": round(float(per_org_f1(yp, p.argmax(1), groups, f1_set).mean()), 4),
            "org_mean_accuracy": round(float(per_org_acc(yp, p.argmax(1), groups, f1_set).mean()), 4),
            "tp_auc_within_org": round(float(per_org_auc(yp, p[:, TP], groups, auc_set).mean()), 4)}, "pairs": {}}
        suffix = "" if seed == 0 else f"_s{seed}"
        comps = {"LR chain": saved["LR chain"], "detset lookup": saved["detset lookup"], MODEL: saved[MODEL]}
        keys_path = PROCESSED_DIR / f"oof_org{suffix}" / "lgbm__keys.npy"
        if keys_path.exists():
            pk = np.load(keys_path).astype(float)
            comps["LightGBM keys"] = (pk.argmax(1), pk)
        for name, (pred, proba) in comps.items():
            r = {"pooled_pp_minus_macro_f1": [round(x, 4) for x in (lambda d: [d["estimate"], d["ci_low"], d["ci_high"]])(
                paired_bootstrap(yp, p.argmax(1), pred, clusters=oc, n_boot=N_BOOT))],
                 "org_macro_f1": paired_orgs(per_org_f1(yp, p.argmax(1), groups, f1_set) - per_org_f1(yp, pred, groups, f1_set))}
            if proba is not None:
                r["tp_auc_within_org"] = paired_orgs(per_org_auc(yp, p[:, TP], groups, auc_set)
                                                     - per_org_auc(yp, proba[:, TP], groups, auc_set))
            D["pairs"][name] = r
            if name == "LR chain":
                flags["org_macro_f1"].append(r["org_macro_f1"]["ci"][0] > 0)
                flags["tp_auc_within_org"].append(r["tp_auc_within_org"]["ci"][0] > 0)
        out["draws"][str(seed)] = D
        print(seed, D["partial pooling"], {k: v["org_macro_f1"]["mean"] for k, v in D["pairs"].items()}, flush=True)
    out["straw_man_rule"] = {k: int(sum(v)) for k, v in flags.items()}
    out["straw_man_rule_met"] = any(sum(v) >= 2 for v in flags.values())
    res["org"] = out
    res["log_scale_search_org"] = log
    OUT.write_text(to_json(res, indent=1, default=float), encoding="utf-8")
    print("org done", round(time.time() - t0), "s")


def official_comparators_only():
    """Rerun of section C alone (the first official run stopped at the hard-lookup row after A and B were written):
    the full model's out-of-fold predictions with the stored scales, then the comparator rows."""
    sp, y, sig = load()
    fold = sp["fold_official"].to_numpy()
    rows = np.flatnonzero(fold >= 0)
    keys = Keys(sp["OrgId"].to_numpy(), sig)
    res = json.loads(OUT.read_text(encoding="utf-8"))
    sc = res["official"]["A_decomposition"]["scales_per_subset"]["org+det+pair"]
    p_full, _ = oof(keys, y, fold, rows, BLOCKS, sc)
    assert abs(float(bits(y[rows], p_full).mean()) - res["official"]["A_decomposition"]["full_model_bits"]) < 1e-4
    res["official"]["C_comparators"] = official_comparators(sp, y, fold, rows, p_full)
    OUT.write_text(to_json(res, indent=1, default=float), encoding="utf-8")


# ---------------------------------------------------------------- post hoc cause readouts (design section 9)


def contribution(y, a, b, part, names):
    """Each part's contribution to macro-F1(a) - macro-F1(b): the difference when only that part uses a (others b)."""
    out = {}
    for k in names:
        mix = np.where(part == k, a, b)
        out[k] = round(macro_f1(y, mix) - macro_f1(y, b), 5)
    return out


def cause():
    from src.memory_sets import org_fold_column
    from src.tenant_readouts import load_rows
    t0 = time.time()
    res = json.loads(OUT.read_text(encoding="utf-8"))
    A = res["official"]["A_decomposition"]
    sc_sub = {tuple(k.split("+")) if k != "intercept" else (): v for k, v in A["scales_per_subset"].items()}
    sp, y, sig = load()
    org_ids = sp["OrgId"].to_numpy()
    keys = Keys(org_ids, sig)
    fold = sp["fold_official"].to_numpy()
    rows = np.flatnonzero(fold >= 0)
    fit0, val0 = rows[fold[rows] != 0], rows[fold[rows] == 0]
    out = {"note": "docs/stage5_partial_pooling_design.md section 9; post hoc; train-proper only"}
    # (1) offset arm, fold 0, offset scale 1, max_iter 2000
    global OFFSET_SCALE
    keys.offset = np.log(np.clip(np.nan_to_num(full_rows(sp, np.load(PROCESSED_DIR / "oof" / "lgbm__base.npy"), fold)), 1e-9, 1))
    old_scale, OFFSET_SCALE = OFFSET_SCALE, 1.0
    ll, conv = {}, {}
    for sub in SUBSETS:
        f = Fit(keys, y, fit0, sub, sc_sub[sub], offset=True, max_iter=2000)
        ll[sub] = float(bits(y[val0], f.proba(val0)).mean())
        conv["+".join(sub) or "intercept"] = [f.iterations, f.converged]
    OFFSET_SCALE = old_scale
    keys.offset = None
    mono = all(ll[BLOCKS] <= ll[s] + 1e-9 for s in SUBSETS)
    r1 = {"fold0_bits": {"+".join(s) or "intercept": round(v, 5) for s, v in ll.items()}, "fits": conv,
          "full_below_every_subset": bool(mono), "all_converged": bool(all(c[1] for c in conv.values()))}
    r1["reading_met"] = bool(mono and r1["all_converged"])
    if r1["reading_met"]:
        r1["hierarchical_fold0_net_of_content"] = {b: round(v, 4) for b, v in hierarchical_from(ll).items()}
    r1["reading"] = "the arm's failure was numerical" if r1["reading_met"] else "unread (arm stays unreported)"
    out["1 offset arm"] = r1
    print("1", r1, flush=True)
    # (4) main-effect convergence
    r4 = {}
    for sub in [("det",), ("org", "det")]:
        b5 = float(bits(y[val0], Fit(keys, y, fit0, sub, sc_sub[sub]).proba(val0)).mean())
        f10 = Fit(keys, y, fit0, sub, sc_sub[sub], max_iter=1000)
        b10 = float(bits(y[val0], f10.proba(val0)).mean())
        r4["+".join(sub)] = {"bits_500": round(b5, 6), "bits_1000": round(b10, 6), "diff": round(b5 - b10, 7),
                             "iterations_1000": f10.iterations, "converged_1000": f10.converged}
    r4["reading_met"] = bool(all(abs(v["diff"]) <= 1e-4 for v in r4.values() if isinstance(v, dict)))
    r4["reading"] = "the cap does not matter" if r4["reading_met"] else "flagged"
    out["4 main-effect convergence"] = r4
    print("4", r4, flush=True)
    # (3) official +0.0033 over the smoothed chain, by the pair's reference count in the fitting folds
    p_full, _ = oof(keys, y, fold, rows, BLOCKS, sc_sub[BLOCKS])
    z = np.load(PROCESSED_DIR / "lookups" / "train_OOF.npz")
    yr = y[rows]
    chain = z["proba__smoothed"].astype(float).argmax(1)
    refs = np.zeros(len(rows), int)
    pr = keys.pair[rows]
    for k in range(5):
        tr = fold[rows] != k
        cnt = np.bincount(pr[tr], minlength=keys.pair.max() + 1)
        refs[fold[rows] == k] = cnt[pr[fold[rows] == k]]
    band = np.select([refs == 0, refs < 5, refs < 50], ["0", "1-4", "5-49"], "50+")
    c3 = contribution(yr, p_full.argmax(1), chain, band, ["0", "1-4", "5-49", "50+"])
    tot = macro_f1(yr, p_full.argmax(1)) - macro_f1(yr, chain)
    thin = c3["0"] + c3["1-4"]
    out["3 official gain over the smoothed chain"] = {
        "total": round(tot, 5), "contribution_by_pair_refs": c3, "incidents_by_band": {k: int((band == k).sum()) for k in c3},
        "reading_met": bool(tot > 0 and thin / tot >= 0.7),
        "reading": "the gain is the per-block shrinkage at thin pairs" if tot > 0 and thin / tot >= 0.7 else "unread"}
    print("3", out["3 official gain over the smoothed chain"], flush=True)
    # (2) organization protocol draw 0, deficit against the detector-set lookup by detector-set status
    fo = sp[org_fold_column(0)].to_numpy()
    s_org = res["org"]["scales_draw0_inner"]
    p_org, _ = oof(keys, y, fo, rows, BLOCKS, s_org)
    look = load_rows(0, fold >= 0)["detset lookup"][0]
    status = np.empty(len(rows), object)
    for k in range(5):
        tr, te = rows[fo[rows] != k], fo[rows] == k
        pairs = np.unique(np.stack([keys.det[tr], keys.org[tr]], 1), axis=0)
        n_org = np.bincount(pairs[:, 0], minlength=keys.det.max() + 1)
        d = keys.det[rows[te]]
        status[te] = np.select([n_org[d] >= 2, n_org[d] == 1], ["2+ organizations", "1 organization"], "unseen")
    c2 = contribution(yr, p_org.argmax(1), look, status, ["2+ organizations", "1 organization", "unseen"])
    tot2 = macro_f1(yr, p_org.argmax(1)) - macro_f1(yr, look)
    out["2 organization protocol deficit vs detector-set lookup (draw 0)"] = {
        "total": round(tot2, 5), "contribution_by_status": c2,
        "incidents_by_status": {k: int((status == k).sum()) for k in c2},
        "reading_met": bool(tot2 < 0 and c2["1 organization"] / tot2 >= 0.7),
        "reading": ("the restriction convention causes it" if tot2 < 0 and c2["1 organization"] / tot2 >= 0.7 else "unread")}
    print("2", out["2 organization protocol deficit vs detector-set lookup (draw 0)"], flush=True)
    (RESULTS_DIR / "partial_pooling_cause.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print("done", round(time.time() - t0), "s")


# ---------------------------------------------------------------- follow-up readouts (design section 11)


CAUSE2 = RESULTS_DIR / "partial_pooling_cause2.json"
PART_DIR = PROCESSED_DIR / "partial_pooling"
MAX_ITER_CONVERGED = 5000
CHECK_REPRODUCTION = True


def product_backoff(p_org, p_det, prior):
    """The smoothed chain's back-off formula p_org * p_det / prior, renormalized (src.baselines.hierarchy)."""
    p = p_org * p_det / prior
    return p / p.sum(1, keepdims=True)


def reading_unseen(g_full, g_product, g_additive):
    """Section 11 item 1 on the primary stratum (gate applied by the caller)."""
    if g_full <= 0:
        return "unread"
    if g_additive / g_full >= 0.7 and g_product / g_full <= 0.3:
        return "the jointly fitted additive back-off produces the gain"
    if g_product / g_full >= 0.7:
        return "the per-block shrinkage of the separate rates produces the gain"
    return "unread"


def removed(d_x, d_y):
    """Share of Y's deficit (d_y < 0) that X removes."""
    return None if d_y is None or d_x is None or d_y >= 0 else round((d_x - d_y) / -d_y, 3)


def reading_cap_and_shrinkage(draws):
    """draws: per draw {'removed_B_A', 'removed_C_B', 'converged_B', 'converged_C'}."""
    cap = sum(d["removed_B_A"] is not None and d["removed_B_A"] >= 0.8 for d in draws) >= 2
    per = [("unread (not converged)" if not (d["converged_B"] and d["converged_C"]) else
            "no deficit left" if d["removed_C_B"] is None else d["removed_C_B"]) for d in draws]
    num = [x for x in per if not isinstance(x, str)]
    if sum(x >= 0.8 for x in num) >= 2:
        shr = "the detector-set shrinkage causes the deficit"
    elif sum(x < 0.3 for x in num) >= 2:
        shr = "not the shrinkage"
    elif len(num) < 2:
        shr = "unread"
    else:
        shr = "partly, the rest unread"
    return {"cap": "the iteration cap, not the shrinkage" if cap else "not the cap", "shrinkage": shr,
            "removed_C_B_per_draw": per}


def set_counts(keys, y, fold, rows):
    """Per scored incident (out of fold): its detector set's fitting organizations, fitting incidents and
    majority margin (top-1 minus top-2 class share in the fitting rows; 0 = tied)."""
    n_orgs, n_inc, margin = np.zeros(len(rows), int), np.zeros(len(rows), int), np.zeros(len(rows))
    nd = keys.det.max() + 1
    for k in range(5):
        tr, te = rows[fold[rows] != k], fold[rows] == k
        pairs = np.unique(np.stack([keys.det[tr], keys.org[tr]], 1), axis=0)
        no = np.bincount(pairs[:, 0], minlength=nd)
        cnt = np.bincount(keys.det[tr] * K + y[tr], minlength=nd * K).reshape(nd, K).astype(float)
        srt = np.sort(cnt, 1)
        tot = cnt.sum(1)
        mg = np.where(tot > 0, (srt[:, -1] - srt[:, -2]) / np.maximum(tot, 1), 0)
        d = keys.det[rows[te]]
        n_orgs[te], n_inc[te], margin[te] = no[d], tot[d], mg[d]
    return n_orgs, n_inc, margin


def ci3(d):
    return [round(d["estimate"], 5), round(d["ci_low"], 5), round(d["ci_high"], 5)]


def part_write(part, out):
    PART_DIR.mkdir(exist_ok=True)
    (PART_DIR / f"cause2_{part}.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")


def setup():
    res = json.loads(OUT.read_text(encoding="utf-8"))
    sp, y, sig = load()
    keys = Keys(sp["OrgId"].to_numpy(), sig)
    fold = sp["fold_official"].to_numpy()
    rows = np.flatnonzero(fold >= 0)
    return res, sp, y, keys, fold, rows, codes(sp["OrgId"].to_numpy()[rows])


def cause2_unseen():
    res, sp, y, keys, fold, rows, oc = setup()
    A = res["official"]["A_decomposition"]
    sc_sub = {tuple(k.split("+")) if k != "intercept" else (): v for k, v in A["scales_per_subset"].items()}
    yr = y[rows]
    chain_prior = np.bincount(yr, minlength=K) / len(yr)            # the chain's divisor (src.baselines)
    H = {h: np.zeros((len(rows), K)) for h in ["(i) full", "(ii) full, no pair averaging", "(iii) product", "(iv) additive"]}
    org_seen = np.zeros(len(rows), bool)
    fits = []
    for k in range(5):
        tr, te = rows[fold[rows] != k], rows[fold[rows] == k]
        m = fold[rows] == k
        f = Fit(keys, y, tr, BLOCKS, sc_sub[BLOCKS])
        H["(i) full"][m] = f.proba(te)
        H["(ii) full, no pair averaging"][m] = f.proba(te, average=("org",))
        fo = Fit(keys, y, tr, ("org",), sc_sub[("org",)])
        fd = Fit(keys, y, tr, ("det",), sc_sub[("det",)])
        fod = Fit(keys, y, tr, ("org", "det"), sc_sub[("org", "det")])
        H["(iii) product"][m] = product_backoff(fo.proba(te), fd.proba(te), chain_prior)
        H["(iv) additive"][m] = fod.proba(te)
        org_seen[m] = np.isin(keys.org[te], keys.org[tr])
        fits.append({"fold": k, **{nm: [x.iterations, x.converged] for nm, x in
                                   [("full", f), ("org", fo), ("det", fd), ("org+det", fod)]}})
        print("unseen fold", k, flush=True)
    full_bits = float(bits(yr, H["(i) full"]).mean())
    assert not CHECK_REPRODUCTION or abs(full_bits - A["full_model_bits"]) < 1e-4, (full_bits, A["full_model_bits"])
    z = np.load(PROCESSED_DIR / "lookups" / "train_OOF.npz")
    assert (z["rows"] == rows).all()
    chain_p = z["proba__smoothed"].astype(float)
    chain = chain_p.argmax(1)
    pr = keys.pair[rows]
    refs = np.zeros(len(rows), int)
    for k in range(5):
        tr = fold[rows] != k
        refs[fold[rows] == k] = np.bincount(pr[tr], minlength=keys.pair.max() + 1)[pr[fold[rows] == k]]
    n_orgs, _, _ = set_counts(keys, y, fold, rows)
    unseen = refs == 0
    PRIMARY = "primary: organization seen, set in 2+ organizations"
    cell = np.select([~unseen, ~org_seen, n_orgs >= 2, n_orgs == 1],
                     ["seen pair", "organization unseen (marginal over the organization prior)", PRIMARY,
                      "organization seen, set in 1 other organization (restriction)"],
                     "organization seen, set unseen (chain = p_org)")
    cells = [PRIMARY, "organization seen, set in 1 other organization (restriction)",
             "organization seen, set unseen (chain = p_org)", "organization unseen (marginal over the organization prior)"]
    ll_chain = log_losses(yr, chain_p)
    out = {"incidents": {c: int((cell == c).sum()) for c in cells + ["seen pair"]}, "fits": fits, "hybrids": {}}
    mixed = {}
    for h, q in H.items():
        qa = q.argmax(1)
        ll_h = log_losses(yr, q)
        r = {}
        for c in cells + ["all unseen pairs"]:
            sel = unseen if c == "all unseen pairs" else cell == c
            mix = np.where(sel, qa, chain)
            mixed[(h, c)] = mix
            ch = sel & (mix != chain)
            r[c] = {"macro_f1_gain": ci3(paired_bootstrap(yr, mix, chain, clusters=oc, n_boot=N_BOOT)),
                    "net_flips_right": int((mix[ch] == yr[ch]).sum() - (chain[ch] == yr[ch]).sum()),
                    "changed": int(ch.sum()),
                    "log_loss_contribution_nats": round(float((ll_h[sel] - ll_chain[sel]).sum() / len(yr)), 6)}
        out["hybrids"][h] = r
        print(h, {c: v["macro_f1_gain"] for c, v in r.items()}, flush=True)
    vs = {}
    for h in ["(ii) full, no pair averaging", "(iii) product", "(iv) additive"]:
        vs[f"{h} - (i) full"] = ci3(paired_bootstrap(yr, mixed[(h, PRIMARY)], mixed[("(i) full", PRIMARY)],
                                                     clusters=oc, n_boot=N_BOOT))
    vs["(ii) - (iv)"] = ci3(paired_bootstrap(yr, mixed[("(ii) full, no pair averaging", PRIMARY)],
                                             mixed[("(iv) additive", PRIMARY)], clusters=oc, n_boot=N_BOOT))
    out["primary_differences"] = vs
    g = {h: out["hybrids"][h][PRIMARY]["macro_f1_gain"][0] for h in H}
    gate = out["hybrids"]["(i) full"][PRIMARY]["macro_f1_gain"][1] > 0
    out["gate_i_interval_excludes_0"] = bool(gate)
    out["share_of_i_on_primary"] = {h: round(v / g["(i) full"], 3) if g["(i) full"] else None for h, v in g.items()}
    out["reading"] = (reading_unseen(g["(i) full"], g["(iii) product"], g["(iv) additive"]) if gate
                      else "unread (gate: (i)'s interval includes 0)")
    d_ii = abs(out["hybrids"]["(ii) full, no pair averaging"][PRIMARY]["macro_f1_gain"][0] - g["(i) full"])
    out["pair_prior_averaging_contributes"] = bool(d_ii > 0.0005)
    prev = json.loads((RESULTS_DIR / "partial_pooling_cause.json").read_text(encoding="utf-8"))
    band0 = prev["3 official gain over the smoothed chain"]["contribution_by_pair_refs"]["0"]
    out["reproduction_band0"] = {"section10": band0, "now": out["hybrids"]["(i) full"]["all unseen pairs"]["macro_f1_gain"][0],
                                 "within_1e-5": bool(abs(out["hybrids"]["(i) full"]["all unseen pairs"]["macro_f1_gain"][0] - band0) <= 1e-5)}
    part_write("unseen", out)
    print({k: out[k] for k in ["gate_i_interval_excludes_0", "share_of_i_on_primary", "reading", "reproduction_band0"]}, flush=True)


def oof_fits(keys, y, fold, rows, scales, max_iter):
    p = np.zeros((len(rows), K))
    meta, mus = [], []
    for k in range(5):
        tr, te = rows[fold[rows] != k], rows[fold[rows] == k]
        f = Fit(keys, y, tr, BLOCKS, scales, max_iter=max_iter)
        p[fold[rows] == k] = f.proba(te)
        meta.append({"fold": k, "iterations": f.iterations, "converged": f.converged})
        mus.append(softmax(f.model.intercept_[None, :])[0])
        print("  fold", k, meta[-1], flush=True)
    return p, meta, np.mean(mus, 0)


def cause2_org(seed):
    from sklearn.metrics import f1_score
    from src.memory_sets import org_fold_column
    from src.tenant_readouts import eligible, load_rows, org_groups, paired_orgs, per_org_f1
    t0 = time.time()
    res, sp, y, keys, fold_off, rows, oc = setup()
    yr = y[rows]
    fo = sp[org_fold_column(seed)].to_numpy()
    s_org = res["org"]["scales_draw0_inner"]
    arms = {"A (stored, 500 iterations)": (s_org, MAX_ITER), "B (stored, converged)": (s_org, MAX_ITER_CONVERGED),
            "C (detector set 30, converged)": ({**s_org, "det": 30.0}, MAX_ITER_CONVERGED)}
    P, meta, mu = {}, {}, {}
    for a, (sc, it) in arms.items():
        print(seed, a, flush=True)
        P[a], meta[a], mu[a] = oof_fits(keys, y, fo, rows, sc, it)
    suffix = "" if seed == 0 else f"_s{seed}"
    PART_DIR.mkdir(exist_ok=True)
    for a, p in P.items():
        np.save(PART_DIR / f"org{suffix}__{a.split()[0]}.npy", p.astype(np.float32))
    look = load_rows(seed, fold_off >= 0)["detset lookup"][0]
    groups = org_groups(oc)
    f1_set, _ = eligible(yr, groups)
    D = {"fits": meta, "arms": {}}
    delta = {}
    for a, p in P.items():
        q = p.argmax(1)
        d = ci3(paired_bootstrap(yr, q, look, clusters=oc, n_boot=N_BOOT))
        delta[a] = d[0]
        D["arms"][a] = {"delta_macro_f1_vs_lookup": d, "log_loss_nats": round(float(log_losses(yr, p).mean()), 5),
                        "per_class_f1_BP_FP_TP": [round(float(v), 4) for v in f1_score(yr, q, labels=range(K), average=None)],
                        "per_org_macro_f1_vs_lookup": paired_orgs(per_org_f1(yr, q, groups, f1_set) - per_org_f1(yr, look, groups, f1_set)),
                        "converged_all_folds": bool(all(m["converged"] for m in meta[a])),
                        "max_iterations": int(max(m["iterations"] for m in meta[a]))}
    D["lookup_per_class_f1_BP_FP_TP"] = [round(float(v), 4) for v in f1_score(yr, look, labels=range(K), average=None)]
    kA, kB, kC = list(arms)
    D["removed_B_A"] = removed(delta[kB], delta[kA])
    D["removed_C_B"] = removed(delta[kC], delta[kB])
    D["converged_B"], D["converged_C"] = D["arms"][kB]["converged_all_folds"], D["arms"][kC]["converged_all_folds"]
    n_orgs, n_inc, margin = set_counts(keys, y, fo, rows)
    col_less = np.zeros(len(rows), bool)
    mix_fit = []
    for k in range(5):
        tr = fo[rows] != k
        mix_fit.append(np.bincount(yr[tr], minlength=K) / tr.sum())
    # column-less fitting rows (set in < 2 fitting organizations), pooled over folds
    cl = []
    for k in range(5):
        tr = rows[fo[rows] != k]
        pairs = np.unique(np.stack([keys.det[tr], keys.org[tr]], 1), axis=0)
        no = np.bincount(pairs[:, 0], minlength=keys.det.max() + 1)
        cl.append(np.bincount(y[tr][no[keys.det[tr]] < 2], minlength=K))
    cl = np.sum(cl, 0)
    qB = P[kB].argmax(1)
    D["mechanism"] = {"softmax_intercept_B": [round(float(v), 4) for v in mu[kB]],
                      "fitting_rows_global_mix": [round(float(v), 4) for v in np.mean(mix_fit, 0)],
                      "column_less_rows_mix": [round(float(v), 4) for v in cl / cl.sum()]}
    dis = qB != look
    D["disagreement_rate_B"] = round(float(dis.mean()), 4)
    D["disagreements_B_equal_intercept_argmax"] = round(float((qB[dis] == int(np.argmax(mu[kB]))).mean()), 4)
    D["disagreements_B_class_x_lookup_class"] = pd.crosstab(qB[dis], look[dis]).reindex(
        index=range(K), columns=range(K), fill_value=0).to_numpy().tolist()
    D["disagreements_right"] = {"model": int((qB[dis] == yr[dis]).sum()), "lookup": int((look[dis] == yr[dis]).sum()),
                                "neither": int(((qB[dis] != yr[dis]) & (look[dis] != yr[dis])).sum())}
    size = np.select([n_inc < 50, n_inc < 500], ["< 50", "50-499"], "500+")
    mg = np.where(margin < 0.05, "margin < 0.05", "margin >= 0.05")
    band = np.where(n_orgs >= 2, "2+, " + size + ", " + mg, "not 2+ organizations")
    names = [f"2+, {a}, {b}" for a in ["< 50", "50-499", "500+"] for b in ["margin < 0.05", "margin >= 0.05"]] + ["not 2+ organizations"]
    D["B_contribution_by_band"] = contribution(yr, qB, look, band, names)
    D["incidents_by_band"] = {b: int((band == b).sum()) for b in names}
    D["shrinkage_ruled_out_for_500plus_margin_ge_0.05"] = bool(D["B_contribution_by_band"]["2+, 500+, margin >= 0.05"] < 0)
    qC = P[kC].argmax(1)
    two = n_orgs >= 2
    tied = margin == 0
    D["C_equivalence"] = {"agreement_2plus_untied": round(float((qC == look)[two & ~tied].mean()), 5),
                          "met_ge_0.995": bool((qC == look)[two & ~tied].mean() >= 0.995)}
    disC = qC != look
    notconv = np.zeros(len(rows), bool)
    for m_ in meta[kC]:
        if not m_["converged"]:
            notconv |= fo[rows] == m_["fold"]
    src = np.select([tied & (n_orgs >= 1), n_orgs == 1, n_orgs == 0, notconv],
                    ["tied majority", "single-organization set", "unseen set", "fold not converged"], "other")
    D["C_disagreements_by_source"] = {s_: int((disC & (src == s_)).sum()) for s_ in
                                      ["tied majority", "single-organization set", "unseen set", "fold not converged", "other"]}
    if seed == 0:
        D["reproduces_correction4_-0.0177"] = bool(abs(macro_f1(yr, P[kA].argmax(1)) - macro_f1(yr, look) + 0.0177) <= 0.0005)
    part_write(f"org{seed}", D)
    print(seed, {k: v for k, v in D.items() if k != "fits"}, round(time.time() - t0), "s", flush=True)


def cause2_summary():
    out = {"note": "docs/stage5_partial_pooling_design.md section 11; post hoc; train-proper only"}
    f = PART_DIR / "cause2_unseen.json"
    out["1 official gain at unseen pairs"] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    draws = {}
    for s_ in (0, 1, 2):
        f = PART_DIR / f"cause2_org{s_}.json"
        if f.exists():
            draws[str(s_)] = json.loads(f.read_text(encoding="utf-8"))
    r2 = {"draws": draws, "classes": ["BenignPositive", "FalsePositive", "TruePositive"]}
    if len(draws) == 3:
        r2["readings"] = reading_cap_and_shrinkage([draws[s_] for s_ in ("0", "1", "2")])
    out["2 organization protocol deficit vs detector-set lookup"] = r2
    CAUSE2.write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(r2.get("readings"), indent=1))


def cause2():
    part = sys.argv[2]
    if part.startswith("org"):
        cause2_org(int(part[3:]))
    else:
        {"unseen": cause2_unseen, "summary": cause2_summary}[part]()


# ---------------------------------------------------------------- post hoc (design section 13)


def block_effects_at(fit, b, keys_rows):
    """Fitted effects (coefficient x scale) of block b for the given key codes; NaN where the key has no column."""
    eff = fit.effects(b)
    cols = fit.cols[b]
    pos = np.searchsorted(cols, keys_rows)
    ok = (pos < len(cols)) & (cols[np.minimum(pos, len(cols) - 1)] == keys_rows)
    out = np.full((len(keys_rows), K), np.nan)
    out[ok] = eff[pos[ok]]
    return out


def reading_mechanism(A, B):
    """Section 13 item 2: A[c] = mean(s (T1 + T2)), B[c] = mean(s T3) per contrast."""
    if all(A[c] > 0 and A[c] > abs(B[c]) for c in A):
        return "the product double-counts (amplifies) what the organization and the detector set share"
    if all(abs(B[c]) > abs(A[c]) for c in A):
        return "the product's divisor / shrinkage target produces the gap"
    return "unread"


def contrast(e, a, b):
    return e[..., a] - e[..., b]


def slope0(x, y):
    return float((x * y).sum() / (x * x).sum())


def entropy(p):
    return float(-(p * np.log(np.clip(p, 1e-15, 1))).sum(1).mean())


def cause3():
    t0 = time.time()
    res, sp, y, keys, fold, rows, oc = setup()
    A = res["official"]["A_decomposition"]
    sc_sub = {tuple(k.split("+")) if k != "intercept" else (): v for k, v in A["scales_per_subset"].items()}
    yr = y[rows]
    chain_prior = np.bincount(yr, minlength=K) / len(yr)
    H = {h: np.zeros((len(rows), K)) for h in ["(i)", "(ii)", "(iii)", "(iv)"]}
    org_seen = np.zeros(len(rows), bool)
    C = {"TP vs BP": (2, 0), "FP vs BP": (1, 0)}
    T = {c: np.full((len(rows), 4), np.nan) for c in C}           # T1, T2, T3, joint log-odds per scored incident
    desc = {c: {k_: [] for k_ in ["corr_org_only_det_only", "slope_org_joint_on_org_only", "slope_det_joint_on_det_only",
                                  "slope_org_full_on_additive", "slope_det_full_on_additive"]} for c in C}
    for k in range(5):
        tr, te = rows[fold[rows] != k], rows[fold[rows] == k]
        m = fold[rows] == k
        f = Fit(keys, y, tr, BLOCKS, sc_sub[BLOCKS])
        H["(i)"][m] = f.proba(te)
        H["(ii)"][m] = f.proba(te, average=("org",))
        fo = Fit(keys, y, tr, ("org",), sc_sub[("org",)])
        fd = Fit(keys, y, tr, ("det",), sc_sub[("det",)])
        fod = Fit(keys, y, tr, ("org", "det"), sc_sub[("org", "det")])
        H["(iii)"][m] = product_backoff(fo.proba(te), fd.proba(te), chain_prior)
        H["(iv)"][m] = fod.proba(te)
        org_seen[m] = np.isin(keys.org[te], keys.org[tr])
        # exact log-odds decomposition on the scored incidents
        ao, bd = block_effects_at(fo, "org", keys.org[te]), block_effects_at(fd, "det", keys.det[te])
        aj, bj = block_effects_at(fod, "org", keys.org[te]), block_effects_at(fod, "det", keys.det[te])
        mo, md, mj = fo.model.intercept_, fd.model.intercept_, fod.model.intercept_
        for c, (a, b) in C.items():
            t3 = (mo[a] - mo[b]) + (md[a] - md[b]) - np.log(chain_prior[a] / chain_prior[b]) - (mj[a] - mj[b])
            T[c][m] = np.stack([contrast(ao, a, b) - contrast(aj, a, b), contrast(bd, a, b) - contrast(bj, a, b),
                                np.full(m.sum(), t3), (mj[a] - mj[b]) + contrast(aj, a, b) + contrast(bj, a, b)], 1)
        # descriptive effect geometry on the fitting rows of sets with a column
        e = {n: block_effects_at(fit_, blk, keys[blk][tr]) for n, fit_, blk in
             [("o", fo, "org"), ("d", fd, "det"), ("oj", fod, "org"), ("dj", fod, "det"), ("of", f, "org"), ("df", f, "det")]}
        has = ~np.isnan(e["d"][:, 0]) & ~np.isnan(e["df"][:, 0])
        for c, (a, b) in C.items():
            x = {n: contrast(v[has], a, b) for n, v in e.items()}
            desc[c]["corr_org_only_det_only"].append(float(np.corrcoef(x["o"], x["d"])[0, 1]))
            desc[c]["slope_org_joint_on_org_only"].append(slope0(x["o"], x["oj"]))
            desc[c]["slope_det_joint_on_det_only"].append(slope0(x["d"], x["dj"]))
            desc[c]["slope_org_full_on_additive"].append(slope0(x["oj"], x["of"]))
            desc[c]["slope_det_full_on_additive"].append(slope0(x["dj"], x["df"]))
        print("cause3 fold", k, flush=True)
    z = np.load(PROCESSED_DIR / "lookups" / "train_OOF.npz")
    assert (z["rows"] == rows).all()
    chain_p = z["proba__smoothed"].astype(float)
    pr = keys.pair[rows]
    refs = np.zeros(len(rows), int)
    for k in range(5):
        tr = fold[rows] != k
        refs[fold[rows] == k] = np.bincount(pr[tr], minlength=keys.pair.max() + 1)[pr[fold[rows] == k]]
    n_orgs, _, _ = set_counts(keys, y, fold, rows)
    unseen = refs == 0
    primary = unseen & org_seen & (n_orgs >= 2)
    bb = lambda a, b: ci3(paired_bootstrap(yr, a, b, metric="log_loss", clusters=oc, n_boot=N_BOOT))
    out = {"note": "docs/stage5_partial_pooling_design.md section 13; post hoc; train-proper only"}
    total = bb(H["(i)"], chain_p)
    band = np.select([refs == 0, refs < 5, refs < 50], ["0", "1-4", "5-49"], "50+")
    r1 = {"total full - chain": total, "by_pair_refs": {}}
    for bnd in ["0", "1-4", "5-49", "50+"]:
        sel = band == bnd
        r1["by_pair_refs"][bnd] = {"full - chain": bb(np.where(sel[:, None], H["(i)"], chain_p), chain_p),
                                   "incidents": int(sel.sum())}
    shares = {bnd: v["full - chain"][0] / total[0] for bnd, v in r1["by_pair_refs"].items()}
    r1["band_shares"] = {k_: round(v, 3) for k_, v in shares.items()}
    big = [bnd for bnd, v in shares.items() if v >= 0.5]
    r1["reading_a"] = f"band {big[0]} holds at least half of the gain" if big else "no band holds half; reported without a reading"
    for name, sel in [("all unseen pairs", unseen), ("primary stratum", primary)]:
        mix = {h: np.where(sel[:, None], q, chain_p) for h, q in H.items()}
        r1[name] = {"(i) - chain": bb(mix["(i)"], chain_p), "(i) - (ii)": bb(mix["(i)"], mix["(ii)"]),
                    "(ii) - (iv)": bb(mix["(ii)"], mix["(iv)"]), "(iv) - chain": bb(mix["(iv)"], chain_p),
                    "(iii) - chain": bb(mix["(iii)"], chain_p), "incidents": int(sel.sum())}
        print(name, r1[name], flush=True)
    au = r1["all unseen pairs"]
    raw_i = float(paired_bootstrap(yr, np.where(unseen[:, None], H["(i)"], chain_p), chain_p, metric="log_loss",
                                   clusters=oc, n_boot=2)["estimate"])             # unrounded point estimate
    r1["reproduction_-0.006398"] = bool(abs(raw_i + 0.006398) <= 1e-6)
    r1["readings_b"] = {
        "main effects with the pair block": ("the main effects fitted alongside the pair block carry the log-loss gain "
                                             "at unseen pairs" if au["(ii) - (iv)"][2] < 0 else "not separable"),
        "pair-prior averaging": "the pair-prior averaging contributes" if au["(i) - (ii)"][2] < 0 else "not separable"}
    g = log_losses(yr, chain_p) - log_losses(yr, H["(i)"])           # per-incident gain of the full model
    top = np.sort(g)[::-1][:max(1, len(g) // 100)]
    by_org = pd.Series(g).groupby(oc).sum().sort_values(ascending=False)
    r1["concentration"] = {"top_1pct_incidents_share": round(float(top.sum() / g.sum()), 3),
                           "top_5_organizations_share": round(float(by_org.iloc[:5].sum() / g.sum()), 3)}
    r1["entropy_at_unseen_pairs"] = {"(ii)": round(entropy(H["(ii)"][unseen]), 4), "(iv)": round(entropy(H["(iv)"][unseen]), 4),
                                     "chain": round(entropy(chain_p[unseen]), 4)}
    r1["effect_slopes_full_on_additive"] = {c: {k_: round(float(np.mean(desc[c][k_])), 3) for k_ in
                                                ["slope_org_full_on_additive", "slope_det_full_on_additive"]} for c in C}
    out["1 log-loss split"] = r1
    # (2) exact log-odds decomposition on the primary stratum
    r2 = {"means": {}, "A": {}, "B": {}}
    for c in C:
        t = T[c][primary]
        ok = ~np.isnan(t).any(1)
        t = t[ok]
        sgn = np.sign(t[:, 3])
        r2["means"][c] = {"T1": round(float(t[:, 0].mean()), 4), "T2": round(float(t[:, 1].mean()), 4),
                          "T3": round(float(t[:, 2].mean()), 4), "joint log-odds": round(float(t[:, 3].mean()), 4),
                          "incidents": int(ok.sum())}
        r2["A"][c] = round(float((sgn * (t[:, 0] + t[:, 1])).mean()), 4)
        r2["B"][c] = round(float((sgn * t[:, 2]).mean()), 4)
    r2["reading"] = reading_mechanism(r2["A"], r2["B"])
    l3, l4 = log_losses(yr[primary], H["(iii)"][primary]), log_losses(yr[primary], H["(iv)"][primary])
    conf_wrong = H["(iii)"][primary][np.arange(primary.sum()), yr[primary]] < 0.05
    r2["iii_extra_log_loss_share_from_true_class_below_0.05"] = round(float((l3 - l4)[conf_wrong].sum() / (l3 - l4).sum()), 3)
    r2["effect_geometry_fitting_rows"] = {c: {k_: round(float(np.mean(v)), 3) for k_, v in desc[c].items()
                                              if not k_.endswith("on_additive")} for c in C}
    a3, a4 = H["(iii)"][primary].argmax(1), H["(iv)"][primary].argmax(1)
    d = a3 != a4
    yp = yr[primary]
    r2["primary_iii_iv_disagree"] = int(d.sum())
    r2["right_when_disagree"] = {"(iii) product": round(float((a3[d] == yp[d]).mean()), 4),
                                 "(iv) additive": round(float((a4[d] == yp[d]).mean()), 4)}
    out["2 joint fit vs product"] = r2
    (RESULTS_DIR / "partial_pooling_cause3.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(r1["reading_a"], r1["readings_b"], r2["reading"], r2["A"], r2["B"], "done", round(time.time() - t0), "s", flush=True)


# ---------------------------------------------------------------- post hoc (design section 15)


def fit_calibration(logp, y, scale=False):
    """Class shift delta (first class fixed at 0) and optional temperature tau minimizing mean log-loss of
    softmax(tau * logp + delta) on the given rows."""
    from scipy.optimize import minimize

    def unpack(x):
        return (x[2] if scale else 1.0), np.array([0.0, x[0], x[1]])

    def loss(x):
        tau, d = unpack(x)
        e = tau * logp + d
        e = e - e.max(1, keepdims=True)
        return float(-(e[np.arange(len(y)), y] - np.log(np.exp(e).sum(1))).mean())
    x0 = np.array([0.0, 0.0, 1.0]) if scale else np.zeros(2)
    tau, d = unpack(minimize(loss, x0, method="L-BFGS-B").x)
    return tau, d


def apply_calibration(logp, tau, d):
    return softmax(tau * logp + d)


def group_mean_effects(codes_rows, eff_rows, codes_apply):
    """Mean of eff_rows (NaN -> 0) per code, looked up for codes_apply (unseen -> 0)."""
    e = np.nan_to_num(eff_rows)
    df = pd.DataFrame(e).groupby(codes_rows).mean()
    out = df.reindex(codes_apply).to_numpy()
    return np.nan_to_num(out)


def crossfit(logp, y, fold, mask, scale=False, band=None):
    """Cross-fitted calibration on the masked rows: for fold k, delta (and a scalar tau if scale) fitted on the masked
    rows of the other folds (per band if given), applied to the masked rows of fold k. Returns probabilities."""
    out = softmax(logp)
    params = []
    bands = np.zeros(len(logp), int) if band is None else band
    for k in np.unique(fold[mask]):
        for b in np.unique(bands[mask]):
            tr = mask & (fold != k) & (bands == b)
            ap = mask & (fold == k) & (bands == b)
            if not ap.any():
                continue
            tau, d = fit_calibration(logp[tr], y[tr], scale) if tr.sum() >= 30 else (1.0, np.zeros(K))
            out[ap] = apply_calibration(logp[ap], tau, d)
            params.append({"fold": int(k), "band": int(b), "tau": round(float(tau), 4), "delta": [round(float(v), 4) for v in d]})
    return out, params


def reading_product(gate, closed, guard_ok):
    if not gate:
        return ["the product is not shown to be worse in log-loss"]
    L = closed["L"]
    out = []
    if L >= 0.7:
        out.append("a level (intercept / divisor) artefact")
    if closed["Lb"] >= 0.7 and L < 0.3:
        out.append("the detector-set-only fit's shrinkage target (a size-dependent level)")
    if closed["LS"] >= 0.7 and L < 0.3:
        out.append("an amplitude miscalibration")
    c_ok = (closed["C+L"] >= 0.7 and L < 0.3) or closed["C+L"] - L >= 0.4
    if c_ok and guard_ok:
        out.append("the product's departure equals the other key's average carried by each separate rate")
    elif c_ok:
        out.append("C+L closes the gap but the approximation guard fails: candidate untested")
    return out or ["unread (stop rule: the chain of cause readouts on this gain ends here)"]


def fe_slope(x, t, fold):
    """Slope and R^2 of t on x with fold fixed effects (within-fold demeaning)."""
    xd, td = x.copy(), t.copy()
    for k in np.unique(fold):
        m = fold == k
        xd[m] -= x[m].mean()
        td[m] -= t[m].mean()
    b = float((xd * td).sum() / (xd * xd).sum())
    return round(b, 3), round(float(np.corrcoef(xd, td)[0, 1] ** 2), 3)


def cause4():
    t0 = time.time()
    res, sp, y, keys, fold, rows, oc = setup()
    A = res["official"]["A_decomposition"]
    sc_sub = {tuple(k.split("+")) if k != "intercept" else (): v for k, v in A["scales_per_subset"].items()}
    yr = y[rows]
    fr = fold[rows]
    n = len(rows)
    chain_prior = np.bincount(yr, minlength=K) / n
    C = {"TP vs BP": (2, 0), "FP vs BP": (1, 0)}
    P3, P4 = np.zeros((n, K)), np.zeros((n, K))
    Eo, Es, Eop, Esp = (np.zeros((n, K)) for _ in range(4))
    T = {c: np.zeros((n, 4)) for c in C}
    org_seen = np.zeros(n, bool)
    org_n = np.zeros(n, int)
    conv0 = {}

    def fits(tr, max_iter):
        return (Fit(keys, y, tr, ("org",), sc_sub[("org",)], max_iter=max_iter),
                Fit(keys, y, tr, ("det",), sc_sub[("det",)], max_iter=max_iter),
                Fit(keys, y, tr, ("org", "det"), sc_sub[("org", "det")], max_iter=max_iter))

    def terms(fo, fd, fod, te):
        ao, bd = block_effects_at(fo, "org", keys.org[te]), block_effects_at(fd, "det", keys.det[te])
        aj, bj = block_effects_at(fod, "org", keys.org[te]), block_effects_at(fod, "det", keys.det[te])
        mo, md, mj = fo.model.intercept_, fd.model.intercept_, fod.model.intercept_
        out = {}
        for c, (a, b) in C.items():
            t3 = (mo[a] - mo[b]) + (md[a] - md[b]) - np.log(chain_prior[a] / chain_prior[b]) - (mj[a] - mj[b])
            out[c] = np.stack([contrast(ao, a, b) - contrast(aj, a, b), contrast(bd, a, b) - contrast(bj, a, b),
                               np.full(len(te), t3), (mj[a] - mj[b]) + contrast(aj, a, b) + contrast(np.nan_to_num(bj), a, b)], 1)
        return out

    meta = []
    for k in range(5):
        tr, te = rows[fr != k], rows[fr == k]
        m = fr == k
        fo, fd, fod = fits(tr, MAX_ITER)
        P3[m] = product_backoff(fo.proba(te), fd.proba(te), chain_prior)
        P4[m] = fod.proba(te)
        tt = terms(fo, fd, fod, te)
        for c in C:
            T[c][m] = tt[c]
        bj_tr = block_effects_at(fod, "det", keys.det[tr])
        aj_tr = block_effects_at(fod, "org", keys.org[tr])
        Eo[m] = group_mean_effects(keys.org[tr], bj_tr, keys.org[te])
        Es[m] = group_mean_effects(keys.det[tr], aj_tr, keys.det[te])
        # probability-space variant: log mean joint p over the key's fitting rows - (mu_joint + own effect)
        pj = fod.proba(tr)
        lmo = np.log(np.clip(pd.DataFrame(pj).groupby(keys.org[tr]).mean().reindex(keys.org[te]).to_numpy(), 1e-15, 1))
        lms = np.log(np.clip(pd.DataFrame(pj).groupby(keys.det[tr]).mean().reindex(keys.det[te]).to_numpy(), 1e-15, 1))
        mj = fod.model.intercept_
        aj_te = np.nan_to_num(block_effects_at(fod, "org", keys.org[te]))
        bj_te = np.nan_to_num(block_effects_at(fod, "det", keys.det[te]))
        Eop[m] = np.nan_to_num(lmo - (mj + aj_te))
        Esp[m] = np.nan_to_num(lms - (mj + bj_te))
        org_seen[m] = np.isin(keys.org[te], keys.org[tr])
        org_n[m] = np.bincount(keys.org[tr], minlength=keys.org.max() + 1)[keys.org[te]]
        meta.append({"fold": k, **{nm: [f_.iterations, f_.converged] for nm, f_ in [("org", fo), ("det", fd), ("org+det", fod)]}})
        print("cause4 fold", k, meta[-1], flush=True)
    z = np.load(PROCESSED_DIR / "lookups" / "train_OOF.npz")
    assert (z["rows"] == rows).all()
    chain_p = z["proba__smoothed"].astype(float)
    pr = keys.pair[rows]
    refs = np.zeros(n, int)
    for k in range(5):
        trm = fr != k
        refs[fr == k] = np.bincount(pr[trm], minlength=keys.pair.max() + 1)[pr[fr == k]]
    n_orgs, n_inc, _ = set_counts(keys, y, fold, rows)
    prim = (refs == 0) & org_seen & (n_orgs >= 2)
    PART_DIR.mkdir(exist_ok=True)
    np.savez_compressed(PART_DIR / "cause4_arrays.npz", P3=P3, P4=P4, Eo=Eo, Es=Es, Eop=Eop, Esp=Esp, primary=prim,
                        **{f"T_{c.replace(' ', '_')}": v for c, v in T.items()})
    lp3, lp4 = np.log(np.clip(P3, 1e-15, 1)), np.log(np.clip(P4, 1e-15, 1))
    mix = lambda q: np.where(prim[:, None], q, chain_p)
    bb = lambda a, b, metric="log_loss": ci3(paired_bootstrap(yr, a, b, metric=metric, clusters=oc, n_boot=N_BOOT))
    G = bb(mix(P3), mix(P4))
    out = {"note": "docs/stage5_partial_pooling_design.md section 15; post hoc; train-proper only",
           "primary_incidents": int(prim.sum()), "fits": meta, "G (iii) - (iv) log-loss": G,
           "(iii) - (iv) macro-F1": bb(mix(P3).argmax(1), mix(P4).argmax(1), "macro_f1"),
           "gate_G_above_0": bool(G[1] > 0)}
    sband = np.select([n_inc < 50, n_inc < 500], [0, 1], 2)
    corr = {}
    params = {}
    for name, (scale, band) in {"L": (False, None), "LS": (True, None), "Lb": (False, sband)}.items():
        q3, p3 = crossfit(lp3, yr, fr, prim, scale, band)
        q4, p4 = crossfit(lp4, yr, fr, prim, scale, band)
        corr[name] = (q3, q4)
        params[name] = {"(iii)": p3, "(iv)": p4}
    corr["C+L"] = (crossfit(lp3 - (Eo + Es), yr, fr, prim)[0], corr["L"][1])
    corr["C+L (probability-space E)"] = (crossfit(lp3 - (Eop + Esp), yr, fr, prim)[0], corr["L"][1])
    closed, rows_ = {}, {}
    for name, (q3, q4) in corr.items():
        gx = bb(mix(q3), mix(q4))
        closed[name] = round((G[0] - gx[0]) / G[0], 3) if G[0] else None
        rows_[name] = {"G_X": gx, "closed_share": closed[name],
                       "macro-F1 (iii after X) - (iv after X)": bb(mix(q3).argmax(1), mix(q4).argmax(1), "macro_f1")}
        print(name, rows_[name], flush=True)
    out["corrections"] = rows_
    out["calibration_parameters"] = params
    guard = {}
    for c, (a, b) in C.items():
        t = T[c][prim]
        eo = (Eo[:, a] - Eo[:, b])[prim]
        es = (Es[:, a] - Es[:, b])[prim]
        guard[c] = {"T1 on E_org": fe_slope(eo, t[:, 0], fr[prim]), "T2 on E_set": fe_slope(es, t[:, 1], fr[prim])}
    guard_ok = all(0.7 <= v[0] <= 1.3 and v[1] >= 0.5 for g in guard.values() for v in g.values())
    out["guard_slope_r2"] = guard
    out["guard_ok"] = bool(guard_ok)
    out["readings"] = reading_product(out["gate_G_above_0"], closed, guard_ok)
    # descriptive
    oband = np.select([org_n < 100, org_n < 1000], ["< 100", "100-999"], "1,000+")
    sname = np.array(["< 50", "50-499", "500+"])[sband]
    e_tab = {}
    for c in C:
        e = T[c][:, :3].sum(1)
        e_tab[c] = {"by_set_band": {b: round(float(e[prim & (sname == b)].mean()), 4) if (prim & (sname == b)).any() else None
                                    for b in ["< 50", "50-499", "500+"]},
                    "by_org_band": {b: round(float(e[prim & (oband == b)].mean()), 4) if (prim & (oband == b)).any() else None
                                    for b in ["< 100", "100-999", "1,000+"]}}
    out["mean_e_T1_T2_T3"] = e_tab
    out["incidents_by_band"] = {"set": {b: int((prim & (sname == b)).sum()) for b in ["< 50", "50-499", "500+"]},
                                "org": {b: int((prim & (oband == b)).sum()) for b in ["< 100", "100-999", "1,000+"]}}
    ll3, ll4 = log_losses(yr, P3), log_losses(yr, P4)
    more = prim & (entropy_rows(P3) < entropy_rows(P4))
    out["G_split_by_confidence"] = {"product more confident": round(float((ll3 - ll4)[more].sum() / n), 6),
                                    "product less confident": round(float((ll3 - ll4)[prim & ~more].sum() / n), 6),
                                    "incidents_more_confident": int(more.sum())}
    # convergence check, fold 0
    tr, te = rows[fr != 0], rows[fr == 0]
    fo, fd, fod = fits(tr, 5000)
    m0 = (fr == 0) & prim
    p3c = product_backoff(fo.proba(te), fd.proba(te), chain_prior)[prim[fr == 0]]
    p4c = fod.proba(te)[prim[fr == 0]]
    tc = terms(fo, fd, fod, te)
    out["fold0_convergence"] = {
        "iterations": {nm: [f_.iterations, f_.converged] for nm, f_ in [("org", fo), ("det", fd), ("org+det", fod)]},
        "G_fold0_primary_mean_nats_500": round(float((ll3 - ll4)[m0].mean()), 5),
        "G_fold0_primary_mean_nats_5000": round(float((log_losses(yr[m0], p3c) - log_losses(yr[m0], p4c)).mean()), 5),
        "mean_e_500": {c: round(float(T[c][m0, :3].sum(1).mean()), 4) for c in C},
        "mean_e_5000": {c: round(float(tc[c][prim[fr == 0], :3].sum(1).mean()), 4) for c in C}}
    print(out["fold0_convergence"], flush=True)
    (RESULTS_DIR / "partial_pooling_cause4.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(out["readings"], closed, guard, "done", round(time.time() - t0), "s", flush=True)


def entropy_rows(p):
    return -(p * np.log(np.clip(p, 1e-15, 1))).sum(1)


# ---------------------------------------------------------------- post hoc (design section 16)


def cause5():
    from src.memory_sets import org_fold_column
    from src.tenant_readouts import load_rows
    res, sp, y, keys, fold_off, rows, oc = setup()
    yr = y[rows]
    org_raw = sp["OrgId"].to_numpy()[rows]
    nd = keys.det.max() + 1
    out = {"note": "docs/stage5_partial_pooling_design.md section 16; descriptive; rule written after a look at saved "
                   "predictions; train-proper only", "draws": {}}
    hits = []
    for seed in [0, 1, 2]:
        suffix = "" if seed == 0 else f"_s{seed}"
        fo = sp[org_fold_column(seed)].to_numpy()[rows]
        B = np.load(PART_DIR / f"org{suffix}__B.npy").astype(float)
        q = B.argmax(1)
        look = load_rows(seed, fold_off >= 0)["detset lookup"][0]
        d = (q == 0) & (look == 2)
        det = keys.det[rows]
        top_set, top_n = pd.Series(det[d]).value_counts().index[0], int(pd.Series(det[d]).value_counts().iloc[0])
        m = d & (det == top_set)
        r = {"bp_vs_tp_disagreements": int(d.sum()), "top_set_share": round(top_n / int(d.sum()), 4),
             "model_mean_P": [round(float(v), 4) for v in B[m].mean(0)],
             "scored_true_mix": np.bincount(yr[m], minlength=K).tolist()}
        # fitting counts of the top set, for the fold of its scored incidents (folds pooled: report per fold)
        per_fold = []
        no_top5 = []
        for k in np.unique(fo[m]):
            tr = (fo != k) & (det == top_set)
            cnt = np.bincount(yr[tr], minlength=K)
            sizes = pd.Series(org_raw[tr]).value_counts()
            top5 = sizes.index[:5]
            t5 = {str(o): {"incidents": int(sizes[o]), "tp_share": round(float((yr[tr][org_raw[tr] == o] == TP).mean()), 4)}
                  for o in top5}
            rest = np.bincount(yr[tr & ~np.isin(org_raw, top5)], minlength=K)
            per_fold.append({"fold": int(k), "fitting_counts": cnt.tolist(), "top5_orgs": t5,
                             "fitting_counts_without_top5": rest.tolist()})
            no_top5.append(int(np.argmax(rest)))
        r["per_scored_fold"] = per_fold
        r["model_argmax_on_top_set"] = int(np.bincount(q[m], minlength=K).argmax())
        ok = (r["top_set_share"] >= 0.8 and int(np.argmax(r["scored_true_mix"])) == 0
              and all(c != TP for c in no_top5) and r["model_argmax_on_top_set"] == 0)
        hits.append(ok)
        r["conditions_met"] = bool(ok)
        out["draws"][str(seed)] = r
        print(seed, {k_: v for k_, v in r.items() if k_ != "per_scored_fold"}, flush=True)
    out["reading"] = "giant organizations set the pooled majority" if all(hits) else "unread"
    (RESULTS_DIR / "partial_pooling_cause5.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(out["reading"])


# ---------------------------------------------------------------- post hoc (design section 19)


def reading_decision(cis):
    """cis: per draw [point, low, high] of class-weighted B - lookup macro-F1."""
    if sum(c[2] >= 0 and c[1] <= 0 or c[1] > 0 for c in cis) >= 2:
        return "the deficit is the argmax decision rule under macro-F1, not the probability model"
    if sum(c[2] < 0 for c in cis) >= 2:
        return "the probability model"
    return "partly"


def cause6():
    from src.memory_sets import org_fold_column
    from src.org_protocol import lofo_weights
    from src.tenant_readouts import load_rows
    res, sp, y, keys, fold_off, rows, oc = setup()
    yr = y[rows]
    org_rows = keys.org[rows]
    s_org = res["org"]["scales_draw0_inner"]
    out = {"note": "docs/stage5_partial_pooling_design.md section 19; post hoc; train-proper only", "draws": {}}
    dec_cis, typ_hits = [], []
    for seed in [0, 1, 2]:
        suffix = "" if seed == 0 else f"_s{seed}"
        fo_full = sp[org_fold_column(seed)].to_numpy()
        fo = fo_full[rows]
        B = np.load(PART_DIR / f"org{suffix}__B.npy").astype(float)
        q = B.argmax(1)
        L = load_rows(seed, fold_off >= 0)
        look, sm = L["detset lookup"][0], L["smoothed detset"][1]
        det = keys.det[rows]
        d = (q == 0) & (look == 2)
        top = int(pd.Series(det[d]).value_counts().index[0])
        part = det == top
        fB, fL = macro_f1(yr, q), macro_f1(yr, look)
        D = {"top_set_code": top, "top_set_incidents": int(part.sum()), "deficit": round(fB - fL, 5),
             "deficit_removed_by_lookup_on_top_set": round(macro_f1(yr, np.where(part, look, q)) - fB, 5),
             "deficit_created_by_B_on_top_set": round(macro_f1(yr, np.where(part, q, look)) - fL, 5),
             "top_set_true_mix": np.bincount(yr[part], minlength=K).tolist(),
             "top_set_B_predicted_mix": np.bincount(q[part], minlength=K).tolist(),
             "top_set_lookup_predicted_mix": np.bincount(look[part], minlength=K).tolist()}
        n_orgs, n_inc, margin = set_counts(keys, y, fo_full, rows)
        band = (n_orgs >= 2) & (n_inc >= 500) & (margin < 0.05)
        lab = np.where(band & part, "top set", np.where(band, "rest of the band", "outside the band"))
        D["band_500plus_margin_lt_0.05_split"] = contribution(yr, q, look, lab, ["top set", "rest of the band"])
        wB, chB = lofo_weights(yr, B, fo)
        wS, chS = lofo_weights(yr, sm, fo)
        for name, pred, ch in [("B class-weighted", wB, chB), ("smoothed detset class-weighted", wS, chS)]:
            dd = paired_bootstrap(yr, pred, look, clusters=oc, n_boot=N_BOOT)
            D[f"{name} - lookup, macro-F1"] = [round(dd["estimate"], 4), round(dd["ci_low"], 4), round(dd["ci_high"], 4)]
            D[f"{name} weights per fold"] = ch
        dec_cis.append(D["B class-weighted - lookup, macro-F1"])
        # (c) coefficients: one refit on the fold where the top set has most scored incidents
        k = int(pd.Series(fo[part]).value_counts().index[0])
        tr = rows[fo != k]
        f = Fit(keys, y, tr, BLOCKS, s_org, max_iter=5000)
        mu = f.model.intercept_
        b_top = block_effects_at(f, "det", np.array([top]))[0]
        p_new = softmax((mu + np.nan_to_num(b_top))[None, :])[0]
        set_tr = tr[keys.det[tr] == top]
        p_fit = f.proba(set_tr).mean(0)
        pooled = np.bincount(y[set_tr], minlength=K) / len(set_tr)
        tenants = pd.DataFrame({"o": keys.org[set_tr], "y": y[set_tr]})
        rates = pd.crosstab(tenants["o"], tenants["y"], normalize="index").reindex(columns=range(K), fill_value=0)
        sizes = tenants["o"].value_counts()
        top5 = sizes.index[:5].to_numpy()
        ao = block_effects_at(f, "org", top5)
        pc = codes_pair = np.array([keys.pair[set_tr][keys.org[set_tr] == o][0] for o in top5])
        cp = block_effects_at(f, "pair", pc)
        ac = np.nan_to_num(ao) + np.nan_to_num(cp)
        tp_bp = ac[:, 2] - ac[:, 0]
        D["coefficients"] = {"fold": k, "iterations": f.iterations, "converged": f.converged,
                             "new_org_prediction": [round(float(v), 4) for v in p_new],
                             "incident_weighted_fitted_mean": [round(float(v), 4) for v in p_fit],
                             "pooled_fitting_rates": [round(float(v), 4) for v in pooled],
                             "organization_weighted_tenant_rates": [round(float(v), 4) for v in rates.mean(0)],
                             "top5_tenants_incidents": [int(v) for v in sizes.iloc[:5]],
                             "top5_tenants_tp_share": [round(float(rates.loc[o, 2]), 4) for o in top5],
                             "top5_a_plus_c_tp_vs_bp": [round(float(v), 3) for v in tp_bp]}
        hit = (int(np.argmax(p_new)) == 0 and int(np.argmax(p_fit)) == 2 and int(np.argmax(pooled)) == 2
               and np.all(np.abs(tp_bp) >= 0.3))
        typ_hits.append(bool(hit))
        D["typical_tenant_conditions_met"] = bool(hit)
        out["draws"][str(seed)] = D
        print(seed, D, flush=True)
    out["readings"] = {"decision rule": reading_decision(dec_cis),
                       "typical tenant": ("the new-organization prediction is the typical tenant's, below the "
                                          "incident-weighted rate" if sum(typ_hits) >= 2 else "unread")}
    (RESULTS_DIR / "partial_pooling_cause6.json").write_text(to_json(out, indent=1, default=float), encoding="utf-8")
    print(out["readings"], flush=True)

if __name__ == "__main__":
    {"official": official, "org": org_protocol, "official_comparators": official_comparators_only,
     "cause": cause, "cause2": cause2, "cause3": cause3, "cause4": cause4,
     "cause5": cause5, "cause6": cause6}[sys.argv[1]]()
