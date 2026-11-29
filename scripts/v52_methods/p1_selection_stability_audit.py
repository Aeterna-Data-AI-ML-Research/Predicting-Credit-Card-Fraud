#!/usr/bin/env python3
"""V53 P1b — Codex-mandated selection-stability + leave-champ-out audit. NO_SUBMIT."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

NO_SUBMIT = True
assert NO_SUBMIT
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v52_v53"
LOG = ROOT / "logs/v52"
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def load1(p):
    return np.load(p).ravel().astype(np.float64)


def fold_deltas(y, base, cand, folds):
    return np.array([
        roc_auc_score(y[folds == k], cand[folds == k]) - roc_auc_score(y[folds == k], base[folds == k])
        for k in range(5)
    ], float)


def build_recipes(y, base, base_te, members):
    """Return list of {name, oof, te} frozen recipes (same family as P1)."""
    recipes = []
    # R4 LOMO among top5 by solo
    top = sorted(members, key=lambda m: -m["solo"])[:5]
    for drop in range(len(top)):
        keep = [m for i, m in enumerate(top) if i != drop]
        oof = U(base)
        te = U(base_te)
        for m in keep:
            oof = oof + U(m["oof"])
            te = te + U(m["te"])
        recipes.append({"name": f"R4_LOMO_drop_{top[drop]['name'][:40]}", "oof": U(oof), "te": U(te),
                        "keep": [m["name"] for m in keep]})
    # R1 thr
    for thr in (0.995,):
        sel = [m for m in members if m["rho"] < thr][:6]
        if len(sel) < 2:
            continue
        oof = U(base)
        te = U(base_te)
        for m in sel:
            oof = oof + U(m["oof"])
            te = te + U(m["te"])
        recipes.append({"name": f"R1_rank_eq_rho<{thr}", "oof": U(oof), "te": U(te),
                        "keep": [m["name"] for m in sel]})
    # locked best from P1 for diagnostics
    return recipes


def pairwise_fix_break(y, base, cand, n_sample=2_000_000, seed=0):
    """Sample discordant pairs under base; count fixes/breaks under cand."""
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    # sample pairs
    ip = rng.choice(pos, size=n_sample, replace=True)
    inn = rng.choice(neg, size=n_sample, replace=True)
    b_wrong = base[ip] < base[inn]
    # among base-wrong, cand fix if cand[pos] > cand[neg]
    fix = int(np.sum(b_wrong & (cand[ip] > cand[inn])))
    # among base-correct, break if cand reverses
    b_ok = base[ip] > base[inn]
    brk = int(np.sum(b_ok & (cand[ip] < cand[inn])))
    n_wrong = int(b_wrong.sum())
    n_ok = int(b_ok.sum())
    return {"n_sample": n_sample, "base_wrong": n_wrong, "fixed": fix, "base_ok": n_ok, "broken": brk,
            "net_fix_minus_break": fix - brk}


def main():
    log("P1b selection-stability audit START")
    y = pd.read_csv(ROOT / "data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(int)
    folds = np.load(OUT / "folds42.npy")
    base = np.load(OUT / "champ_zr_oof.npy")
    base_te = np.load(OUT / "champ_zr_test.npy")
    zmod = load1(ROOT / "out/v42_1_modern/z_modern_pub_oof.npy")

    inv = json.loads((LOG / "STAGE1_ASSET_INVENTORY.json").read_text())
    skip = {"z_modern_pub_oof", "z_modern_all_oof"}
    members = []
    for c in inv["pairs_top40"]:
        if c["name"] in skip:
            continue
        o = load1(c["oof"])
        t = load1(c["test"])
        rho = float(spearmanr(U(o), U(base)).correlation)
        members.append({"name": c["name"], "oof": o, "te": t, "solo": c["solo"], "rho": rho})
        if len(members) >= 12:
            break

    recipes = build_recipes(y, base, base_te, members)
    log(f"recipes={len(recipes)} members={len(members)}")

    # Locked P1 best (by name match)
    p1 = json.loads((LOG / "P1_CACHED_ENSEMBLE.json").read_text())
    best_name = p1["best"]["name"]
    locked = next(r for r in recipes if r["name"] == best_name)
    log(f"locked={locked['name']}")

    # Diagnostics on locked
    rho_champ = float(spearmanr(U(locked["oof"]), U(base)).correlation)
    rho_zmod = float(spearmanr(U(locked["oof"]), U(zmod)).correlation)
    d = fold_deltas(y, base, locked["oof"], folds)
    # leave-champ-out: blend keep members only (no base)
    oof_lco = None
    for mname in locked["keep"]:
        m = next(x for x in members if x["name"] == mname)
        oof_lco = U(m["oof"]) if oof_lco is None else oof_lco + U(m["oof"])
    oof_lco = U(oof_lco)
    d_lco = fold_deltas(y, base, oof_lco, folds)
    pairs = pairwise_fix_break(y, base, locked["oof"])

    # Selection stability: on each outer fold k, pick recipe by mean delta on folds != k, eval on k
    selected = []
    hold_deltas = []
    for k in range(5):
        best_r, best_score = None, -1e9
        for r in recipes:
            d_tr = fold_deltas(y, base, r["oof"], folds)
            score = float(np.mean([d_tr[j] for j in range(5) if j != k]))
            if score > best_score:
                best_score, best_r = score, r
        d_all = fold_deltas(y, base, best_r["oof"], folds)
        hold_deltas.append(float(d_all[k]))
        selected.append({"hold_fold": k, "selected": best_r["name"], "hold_delta_e5": float(d_all[k] * 1e5)})
        log(f"  outer k={k} selected={best_r['name'][:50]} hold_Δe5={d_all[k]*1e5:+.2f}")

    hold = np.asarray(hold_deltas, float)
    # paired bootstrap on hold-out selection deltas
    rng = np.random.RandomState(0)
    boots = [hold[rng.randint(0, 5, 5)].mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])

    out = {
        "NO_SUBMIT": True,
        "locked_recipe": locked["name"],
        "locked_keep": locked["keep"],
        "locked_oof_auc": float(roc_auc_score(y, locked["oof"])),
        "locked_mean_e5": float(d.mean() * 1e5),
        "locked_folds_e5": (d * 1e5).tolist(),
        "rho_vs_champ_zr": rho_champ,
        "rho_vs_z_modern_pub_raw": rho_zmod,
        "leave_champ_out_oof_auc": float(roc_auc_score(y, oof_lco)),
        "leave_champ_out_mean_e5": float(d_lco.mean() * 1e5),
        "leave_champ_out_folds_e5": (d_lco * 1e5).tolist(),
        "pairwise_sample": pairs,
        "selection_stability": {
            "per_fold": selected,
            "mean_hold_e5": float(hold.mean() * 1e5),
            "pos_hold": int((hold > 0).sum()),
            "boot_ci95_e5": [float(lo * 1e5), float(hi * 1e5)],
            "same_as_locked_count": sum(1 for s in selected if s["selected"] == locked["name"]),
        },
        "codex_decision_hint": (
            "CONFIRMED" if (hold.mean() > 0 and lo > 0) else "EXPLORATORY_FREEZE"
        ),
    }
    (LOG / "P1B_SELECTION_STABILITY.json").write_text(json.dumps(out, indent=2))
    log(f"selection mean_hold_e5={out['selection_stability']['mean_hold_e5']:+.2f} "
        f"CI={out['selection_stability']['boot_ci95_e5']} verdict={out['codex_decision_hint']}")
    log("P1b DONE NO_SUBMIT")


if __name__ == "__main__":
    main()
