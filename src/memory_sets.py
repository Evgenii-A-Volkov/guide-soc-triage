"""Memory feature tables, one per protocol: what earlier grading says about each incident, as model inputs.

Usage (from the repository root, after python -m src.splits):
    python -m src.memory_sets official            # alert-component folds + component-blind apply rows
    python -m src.memory_sets delay 0             # past-only, labels d days old (temporal / label-delay)
    python -m src.memory_sets org                 # org folds (fold_org): a held-out org sees only other orgs
    python -m src.memory_sets nested              # memory_nested<k>.parquet, k = 0..4 (src.models CV)
    python -m src.memory_sets org_nested [seed]   # memory_orgnested<k>[_s<seed>].parquet: nested CV over org folds

Output: data/processed/memory_<protocol>.parquet (one row per incident, iid order = features.parquet), and
results/memory_sets.json (columns, coverage per block, time).

Blocks (src.memory.memory_features, 11 columns each: log count, keys hit, pooled rates, per-key mean / max / min;
the raw count is dropped). Pooled rates count a reference once per shared key, so an incident sharing Sid, Upn and
Name of one account with a reference counts it three times in the family's pooled rates; the per-key mean / max /
min do not pool. Per-key rates are NaN when no key is hit (impute + hit flag for linear models).
    m_orgsig        (OrgId, detector set)            the lookup's own key
    m_detset        detector set, any org            the lookup's signature level
    (no alert block: (OrgId, AlertId) memory is zero under all three rules - official folds and blinding are alert
     components, org folds keep an org's alerts together, and in past-only mode an incident sharing an alert is
     still open when the target starts (0.0% coverage on train post, src.label_delay). Alert re-use is reported
     only as the optimistic vote of src.baselines.)
    m_ent_<family>  (OrgId, id column, value)        entity memory inside the org, per family (memory.FAMILIES)
    m_xorg_<family> (id column, value), other orgs   cross-organization entity history (exclude_same_org)
    m_hist_log      delay mode only: log(1 + labeled references visible on the incident's first day), so a model
                    can tell a thin-history (warm-up) row from a key that is genuinely new
Reference set and visibility follow the protocol (memory.py docstring): fold mode for official and org, past-only
mode for delay. The org table's within-org blocks (m_orgsig, m_ent_*) are zero by construction (a held-out org
has no references in other folds): a zero importance there is not a finding. The org table is valid for train-proper rows only (OOF over org folds); test rows of an org held
out in fold k need references without fold k, which the org protocol's scoring step builds per fold.
References are always train-proper (labeled, fold_official >= 0) - calibration and test labels
are never memory.

nested_official(k): the official table recomputed for an outer CV fold k - fold k becomes apply-only and the other
four folds cross-fit among themselves. A model evaluated on fold k is then trained on memory that never saw fold k's
labels (the nested cross-fitting check, src.check_nested).
nested_org(k): the same over org folds (fold_org, or fold_org_s1 / _s2 with a seed): held-out orgs of fold k are
apply-only and see every other org; training rows cross-fit among the other four folds, so their memory comes from
other organizations only, like the held-out rows' memory. Within-org blocks are zero for every row.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RESULTS_DIR, to_json
from src.memory import FAMILIES, build_links, incident_index, memory_features, past_counts

ALPHA = 10.0


def all_links(idx, sig):
    """{block: (links, exclude_same_org)}; links are label-free and shared by every protocol."""
    det = pd.DataFrame({"iid": idx["iid"].to_numpy(),
                        "key": pd.util.hash_array(sig.astype(str)).view(np.int64)})
    out = {"m_orgsig": (build_links("signature", idx), False), "m_detset": (det, False)}
    for fam, cols in FAMILIES.items():
        out[f"m_ent_{fam}"] = (build_links("entity_org", idx, cols), False)
        out[f"m_xorg_{fam}"] = (build_links("entity", idx, cols), True)
    return out


def load_inc():
    sp = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    sig = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=["signature"])["signature"].to_numpy()
    return sp, sig


def build(sp, links, fold, delay=None, blind=False, log=None):
    """All blocks for one visibility rule. fold: reference folds (>= 0) for every incident, -1 = apply-only."""
    inc = pd.DataFrame({"iid": sp["iid"].to_numpy(), "OrgId": sp["OrgId"].to_numpy(),
                        "y": sp["y"].where(np.asarray(fold) >= 0, None).to_numpy(), "fold": np.asarray(fold),
                        "first_day": sp["first_day"].to_numpy(), "last_day": sp["last_day"].to_numpy()})
    blind_links = (pd.DataFrame({"iid": sp["iid"].to_numpy(), "key": sp["component_all"].to_numpy()})
                   if blind else None)
    parts = []
    for name, (lk, cross) in links.items():
        t = time.time()
        part = memory_features(inc, lk, name, blind_links=None if cross else blind_links,
                               exclude_same_org=cross, alpha=ALPHA, delay=delay)
        # raw counts dropped: they duplicate n_log for trees and are badly scaled for linear models
        parts.append(part.drop(columns=f"{name}_n").astype("float32"))
        if log is not None:
            log[name] = {"seconds": round(time.time() - t, 1),
                         "share_with_memory": round(float((part[f"{name}_n"] > 0).mean()), 4),
                         "mean_n": round(float(part[f"{name}_n"].mean()), 2)}
        print(f"  {name}: {time.time() - t:.0f} s", flush=True)
    tab = pd.concat(parts, axis=1)
    if delay is not None:
        ref = (inc["fold"] >= 0) & inc["y"].notna()
        n = past_counts(np.zeros(int(ref.sum()), np.int64), np.zeros(int(ref.sum()), int),
                        inc.loc[ref, "last_day"].to_numpy() + delay + 1, np.zeros(len(inc), np.int64),
                        inc["first_day"].to_numpy(), k=1)[:, 0]
        tab = tab.assign(m_hist_log=np.log1p(n).astype("float32"))
    return tab


def official_folds(sp):
    return sp["fold_official"].to_numpy()


def nested_official(sp, links, k):
    """Official memory for outer fold k: fold k rows (and calibration / test) are apply-only."""
    f = official_folds(sp).copy()
    f[f == k] = -1
    return build(sp, links, f, blind=False)


def org_fold_column(seed=0):
    return "fold_org" if seed == 0 else f"fold_org_s{seed}"


def nested_org(sp, links, k, seed=0):
    """Org-protocol memory for outer org fold k: fold k rows (and calibration / test) are apply-only."""
    f = sp[org_fold_column(seed)].to_numpy().copy()
    f[f == k] = -1
    tab = build(sp, links, f)
    # an org lies in one fold, so within-org memory must be empty for every train-proper row
    own = [c for c in tab.columns if c.startswith(("m_orgsig_", "m_ent_")) and c.endswith("_n_log")]
    assert not tab.loc[sp[org_fold_column(seed)].to_numpy() >= 0, own].to_numpy().any(), "within-org memory leak"
    return tab


def org_nested_path(k, seed=0):
    return PROCESSED_DIR / f"memory_orgnested{k}{'' if seed == 0 else f'_s{seed}'}.parquet"


def main():
    protocol = sys.argv[1]
    start = time.time()
    sp, sig = load_inc()
    idx = incident_index()
    assert (idx["iid"].to_numpy() == sp["iid"].to_numpy()).all()
    links = all_links(idx, sig)
    log = {}
    if protocol == "official":
        tab = build(sp, links, official_folds(sp), blind=True, log=log)
        out_name = "official"
    elif protocol == "delay":
        d = int(sys.argv[2])
        tab = build(sp, links, official_folds(sp), delay=d, log=log)
        out_name = f"delay{d}"
    elif protocol == "nested":
        # one table per outer official fold k (fold k apply-only), for nested CV of learned models
        for k in sorted(set(official_folds(sp)) - {-1}):
            t = time.time()
            nested_official(sp, links, k).reset_index(drop=True).to_parquet(
                PROCESSED_DIR / f"memory_nested{k}.parquet", index=False)
            log[f"fold{k}_seconds"] = round(time.time() - t, 1)
        tab = pd.read_parquet(PROCESSED_DIR / f"memory_nested{k}.parquet")
        out_name = "nested"
    elif protocol == "org_nested":
        seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        for k in sorted(set(sp[org_fold_column(seed)]) - {-1}):
            t = time.time()
            nested_org(sp, links, k, seed).reset_index(drop=True).to_parquet(org_nested_path(k, seed), index=False)
            log[f"fold{k}_seconds"] = round(time.time() - t, 1)
        tab = pd.read_parquet(org_nested_path(k, seed))
        out_name = f"org_nested{'' if seed == 0 else f'_s{seed}'}"
    elif protocol == "org":
        tab = build(sp, links, sp["fold_org"].to_numpy(), log=log)
        out_name = "org"
    else:
        raise ValueError(protocol)
    if not out_name.startswith(("nested", "org_nested")):
        tab.reset_index(drop=True).to_parquet(PROCESSED_DIR / f"memory_{out_name}.parquet", index=False)
    path = RESULTS_DIR / "memory_sets.json"
    allres = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allres[out_name] = {"blocks": log, "n_columns": tab.shape[1], "alpha": ALPHA,
                        "seconds": round(time.time() - start, 1)}
    path.write_text(to_json(allres, indent=1), encoding="utf-8")
    print(f"{out_name}: {tab.shape} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
