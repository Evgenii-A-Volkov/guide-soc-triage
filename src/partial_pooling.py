"""Partial pooling of organization and detector-set grade conventions (docs/stage5_partial_pooling_design.md, v4).

Usage (from the repository root, after src.baselines, src.entity_lookup, src.models, src.org_protocol, src.combiner):
    python -m src.partial_pooling official   # decomposition, recovery test, official comparator rows
    python -m src.partial_pooling org        # organization-protocol comparator rows (3 draws), after official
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

    def proba(self, rows, seed=SEED):
        if self.model is None:
            return np.tile(self.prior, (len(rows), 1))
        X = design(self.keys, self.cols, rows, self.blocks, self.scales, self.offset)
        eta = self.model.decision_function(X)
        miss = np.zeros(len(rows), bool)
        sd = np.zeros((len(rows), 0))
        missing_blocks = []
        for b in ("org", "pair", "pair_single", "pair_multi"):
            if b in self.blocks:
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


if __name__ == "__main__":
    {"official": official, "org": org_protocol, "official_comparators": official_comparators_only,
     "cause": cause}[sys.argv[1]]()
