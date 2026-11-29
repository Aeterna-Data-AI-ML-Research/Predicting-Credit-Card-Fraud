#!/usr/bin/env python3
"""Iterate: combine P1 R4 + P3 scale-pass members; fix P4 with cached residuals (not P2). NO_SUBMIT."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common_gate import OUT, LOG, ROOT, U, nested_metrics, write_json

NO_SUBMIT = True
assert NO_SUBMIT
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def main():
    log("ITERATE P1×P3 + fixed P4 START")
    y = pd.read_csv(ROOT / "data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(int)
    folds = np.load(OUT / "folds42.npy")
    base = np.load(OUT / "champ_zr_oof.npy")
    base_te = np.load(OUT / "champ_zr_test.npy")
    p1_o = np.load(OUT / "p1_best_oof.npy")
    p1_t = np.load(OUT / "p1_best_test.npy")

    inv = json.loads((LOG / "STAGE1_ASSET_INVENTORY.json").read_text())
    # load P3 scale-pass style members
    want = [
        "P_super_v7_regime_only_oof", "P_super_v7_oof", "P_super_v7_clean_reg_oof",
        "P_super_v7_master_oof", "P_super_v7_clean_oof", "P_super_v8_part12_rect_oof",
        "P_super_v9_frontier_rect_oof", "cpu_transductive_histgb_oof",
    ]
    bank = {}
    for c in inv["pairs_top40"]:
        if c["name"] in want:
            o = np.load(c["oof"]).ravel()
            t = np.load(c["test"]).ravel()
            bank[c["name"]] = (o, t)

    recipes = []

    # I1: tiny blend P1 + champ (already P1) vs P1 + regime
    for name, w in [("regime", 0.05), ("regime", 0.10), ("regime", 0.15),
                    ("v7", 0.05), ("v7", 0.10), ("v7", 0.15)]:
        key = "P_super_v7_regime_only_oof" if name == "regime" else "P_super_v7_oof"
        if key not in bank:
            continue
        o, t = bank[key]
        cand = U(U(p1_o) + w * U(o))
        te = U(U(p1_t) + w * U(t))
        g = nested_metrics(y, base, cand, folds)
        recipes.append({"name": f"I1_P1+{name}_w{w}", "gate": g, "oof": cand, "te": te,
                        "rho_p1": float(spearmanr(U(cand), U(p1_o)).correlation)})
        log(f"  I1_P1+{name}_w{w} Δe5={g['mean_e5']:+.2f} pos={g['pos']} screen={g['screen_pass']} scale={g['scale_pass']}")

    # I2: equal rank blend champ + top scale-pass members (refined LOMO)
    members = []
    for k in ["P_super_v8_part12_rect_oof", "P_super_v9_frontier_rect_oof",
              "P_super_v7_oof", "P_super_v7_regime_only_oof", "P_super_v7_clean_reg_oof"]:
        if k in bank:
            members.append((k, bank[k]))
    # LOMO each
    for drop in range(len(members)):
        keep = [m for i, m in enumerate(members) if i != drop]
        oof = U(base)
        te = U(base_te)
        for _, (o, t) in keep:
            oof = oof + U(o)
            te = te + U(t)
        oof, te = U(oof), U(te)
        g = nested_metrics(y, base, oof, folds)
        recipes.append({"name": f"I2_LOMO5_drop_{members[drop][0][:30]}", "gate": g, "oof": oof, "te": te})
        log(f"  {recipes[-1]['name'][:50]} Δe5={g['mean_e5']:+.2f} pos={g['pos']} scale={g['scale_pass']}")

    # I3: weighted rank stack (predetermined weights favoring regime)
    weights = [
        ("eq", None),
        ("w_regime_heavy", {"P_super_v7_regime_only_oof": 1.5, "P_super_v7_oof": 1.0,
                           "P_super_v8_part12_rect_oof": 1.0, "P_super_v9_frontier_rect_oof": 1.0}),
        ("w_v8v9_heavy", {"P_super_v8_part12_rect_oof": 1.5, "P_super_v9_frontier_rect_oof": 1.5,
                          "P_super_v7_regime_only_oof": 1.0, "P_super_v7_oof": 0.5}),
    ]
    for wname, wmap in weights:
        oof = 1.0 * U(base)
        te = 1.0 * U(base_te)
        for k, (o, t) in members:
            w = 1.0 if wmap is None else wmap.get(k, 1.0)
            oof = oof + w * U(o)
            te = te + w * U(t)
        oof, te = U(oof), U(te)
        g = nested_metrics(y, base, oof, folds)
        recipes.append({"name": f"I3_{wname}", "gate": g, "oof": oof, "te": te})
        log(f"  I3_{wname} Δe5={g['mean_e5']:+.2f} pos={g['pos']} scale={g['scale_pass']}")

    # I4: P4 fixed — conditional inject of regime residual vs champ, not P2
    tr = pd.read_csv(ROOT / "data/train.csv")
    risk = tr["merchant_risk_score"].to_numpy()
    o_reg, t_reg = bank["P_super_v7_regime_only_oof"]
    resid = U(o_reg) - U(base)
    gates = {
        "high_risk": risk >= np.percentile(risk, 85),
        "mid_risk": (risk >= np.percentile(risk, 50)) & (risk < np.percentile(risk, 85)),
        "low_risk": risk < np.percentile(risk, 50),
    }
    for gname, gmask in gates.items():
        for alpha in (0.05, 0.10, 0.20):
            inj = np.zeros(len(y))
            inj[gmask] = alpha * resid[gmask]
            cand = U(U(base) + inj)
            g = nested_metrics(y, base, cand, folds, n_boot=400)
            recipes.append({"name": f"I4_P4fix_{gname}_a{alpha}", "gate": g, "oof": cand, "te": None})
            log(f"  I4_{gname}_a{alpha} Δe5={g['mean_e5']:+.2f} pos={g['pos']} cov={gmask.mean():.2f}")

    recipes = sorted(recipes, key=lambda r: -r["gate"]["mean_e5"])
    slim = []
    for r in recipes:
        g = r["gate"]
        slim.append({
            "name": r["name"], "mean_e5": g["mean_e5"], "pos": g["pos"], "sf": g["sf"],
            "oof_auc": g["oof_auc"], "boot_ci95_e5": g["boot_ci95_e5"],
            "screen_pass": g["screen_pass"], "scale_pass": g["scale_pass"],
            "folds_e5": g["folds_e5"],
        })
    best = recipes[0]
    if best["te"] is not None:
        np.save(OUT / "iter_best_oof.npy", best["oof"])
        np.save(OUT / "iter_best_test.npy", best["te"])
    write_json(LOG / "ITERATE_P1_P3.json", {
        "NO_SUBMIT": True,
        "p1_ref_e5": 10.007,
        "best": slim[0],
        "improved_vs_p1": slim[0]["mean_e5"] > 10.007,
        "top15": slim[:15],
        "n": len(slim),
    })
    log(f"BEST {slim[0]['name']} Δe5={slim[0]['mean_e5']:+.2f} improved_vs_p1={slim[0]['mean_e5']>10.007}")
    log("DONE")


if __name__ == "__main__":
    main()
