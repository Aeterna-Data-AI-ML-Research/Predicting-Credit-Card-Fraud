#!/usr/bin/env python3
"""V53 P1 — Cached residual/ensemble optimization vs z_modern_pub+Zr (0.952652). NO_SUBMIT."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, ks_2samp
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

NO_SUBMIT = True
assert NO_SUBMIT
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v52_v53"
LOG = ROOT / "logs/v52"
OUT.mkdir(parents=True, exist_ok=True)
LOG.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def folds42(y):
    f = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        f[va] = k
    return f


def hygiene(oof, te):
    return float(np.std(te) / (np.std(oof) + 1e-12)), float(ks_2samp(oof, te).statistic)


def nested_metrics(y, base, cand, folds):
    d = []
    sf = 0
    for k in range(5):
        m = folds == k
        d.append(roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m]))
        yk, ck, bk = y[m], cand[m], base[m]
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(yk, yk):
            if roc_auc_score(yk[va], ck[va]) > roc_auc_score(yk[va], bk[va]):
                sf += 1
    d = np.asarray(d, float)
    # paired bootstrap CI on mean fold delta
    rng = np.random.RandomState(0)
    boots = []
    for _ in range(1000):
        idx = rng.randint(0, 5, size=5)
        boots.append(d[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean_delta": float(d.mean()),
        "mean_e5": float(d.mean() * 1e5),
        "pos": int((d > 0).sum()),
        "sf": int(sf),
        "folds_e5": (d * 1e5).tolist(),
        "boot_ci95_e5": [float(lo * 1e5), float(hi * 1e5)],
        "oof_auc": float(roc_auc_score(y, cand)),
        "base_auc": float(roc_auc_score(y, base)),
    }


def load1(p):
    a = np.load(p)
    return a.ravel().astype(np.float64)


def main():
    log("P1 START NO_SUBMIT=$0")
    y = pd.read_csv(ROOT / "data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(int)
    folds = np.load(OUT / "folds42.npy")
    base = np.load(OUT / "champ_zr_oof.npy")
    base_te = np.load(OUT / "champ_zr_test.npy")
    base_auc = float(roc_auc_score(y, base))
    assert abs(base_auc - 0.952652) < 5e-6, base_auc
    log(f"champion AUC={base_auc:.6f}")

    inv = json.loads((LOG / "STAGE1_ASSET_INVENTORY.json").read_text())
    # Select diverse bank: top solos + sovereign + residuals with matched test
    bank = []
    # always include sovereign
    bank.append({
        "name": "z_sovereign_v0",
        "oof": ROOT / "preds/v47_sovereign/z_sovereign_v0_oof.npy",
        "test": ROOT / "preds/v47_sovereign/z_sovereign_v0_test.npy",
    })
    # residuals with test
    resid_specs = [
        ("own_p24_keyres_delta", ROOT / "preds/own_p24_keyres_delta_oof.npy", ROOT / "preds/own_p24_keyres_delta_test.npy"),
        ("cb_native_ctr4_resid", ROOT / "preds/cb_native_ctr4_5f/cb_native_ctr4_5f_resid_oof.npy",
         ROOT / "preds/cb_native_ctr4_5f/cb_native_ctr4_5f_resid_test.npy"),
        ("v10_ridge_resid", ROOT / "preds/v10_transductive_bulsah/v10_ridge_resid_oof.npy",
         ROOT / "preds/v10_transductive_bulsah/v10_ridge_resid_test.npy"),
        ("ebm_dig", ROOT / "artifacts/ebm_dig_oof.npy", ROOT / "artifacts/ebm_dig_test.npy"),
        ("realmlp_dig", ROOT / "artifacts/realmlp_dig_oof.npy", ROOT / "artifacts/realmlp_dig_test.npy"),
        ("delta_ebm", ROOT / "out/v44_step3_staged/delta_ebm_oof.npy", ROOT / "out/v44_step3_staged/delta_ebm_test.npy"),
        ("delta_fwfm", ROOT / "out/v44_step3_staged/delta_fwfm_oof.npy", ROOT / "out/v44_step3_staged/delta_fwfm_test.npy"),
    ]
    # top inventory excluding champ clones
    skip = {"z_modern_pub_oof", "z_modern_all_oof"}
    for c in inv["pairs_top40"]:
        if c["name"] in skip:
            continue
        if abs(c["solo"] - 0.952598) < 1e-6:
            continue
        bank.append({"name": c["name"], "oof": Path(c["oof"]), "test": Path(c["test"])})
        if len(bank) >= 12:
            break
    for name, o, t in resid_specs:
        if o.exists() and t.exists():
            bank.append({"name": name, "oof": o, "test": t})

    # dedupe by path
    seen = set()
    members = []
    for b in bank:
        key = str(b["oof"])
        if key in seen:
            continue
        seen.add(key)
        if not (Path(b["oof"]).exists() and Path(b["test"]).exists()):
            continue
        o = load1(b["oof"])
        t = load1(b["test"])
        if len(o) != 699960 or len(t) != 299984:
            continue
        if not (np.isfinite(o).all() and np.isfinite(t).all()):
            continue
        # skip near-identical to champ
        rho = float(spearmanr(U(o), U(base)).correlation)
        members.append({**b, "oof_arr": o, "te_arr": t, "solo": float(roc_auc_score(y, o)), "rho_champ": rho})
    log(f"members loaded={len(members)}")

    recipes = []

    # --- R1: rank-space equal blend of low-corr members with champ ---
    for thr in (0.98, 0.99, 0.995):
        sel = [m for m in members if m["rho_champ"] < thr][:6]
        if len(sel) < 2:
            continue
        oof = U(base)
        te = U(base_te)
        for m in sel:
            oof = oof + U(m["oof_arr"])
            te = te + U(m["te_arr"])
        oof = U(oof)
        te = U(te)
        g = nested_metrics(y, base, oof, folds)
        disp, ks = hygiene(oof, te)
        recipes.append({"name": f"R1_rank_eq_rho<{thr}_n{len(sel)}", "gate": g, "disp": disp, "KS": ks,
                        "members": [m["name"] for m in sel], "oof": oof, "te": te})

    # --- R2: signed residual add: champ + w * U(resid) ---
    for m in members:
        if "resid" not in m["name"].lower() and "delta" not in m["name"].lower() and "keyres" not in m["name"].lower():
            continue
        for w in (0.02, 0.05, 0.10, 0.15):
            oof = U(U(base) + w * U(m["oof_arr"]))
            te = U(U(base_te) + w * U(m["te_arr"]))
            g = nested_metrics(y, base, oof, folds)
            disp, ks = hygiene(oof, te)
            recipes.append({"name": f"R2_signed_{m['name']}_w{w}", "gate": g, "disp": disp, "KS": ks,
                            "members": [m["name"]], "oof": oof, "te": te})

    # --- R3: nested NNLS on [champ, top3 diverse] — note: uses full OOF bank (document limitation) ---
    # Proper nested: within each outer fold, fit on other folds' rows using cached OOF values
    # (limitation: those OOF may have seen the held fold during base training — document as RECIPE_CACHED_OOF)
    diverse = sorted(members, key=lambda m: m["rho_champ"])[:4]
    X = np.column_stack([U(base)] + [U(m["oof_arr"]) for m in diverse])
    Xte = np.column_stack([U(base_te)] + [U(m["te_arr"]) for m in diverse])
    oof = np.zeros(len(y))
    te_acc = []
    for k in range(5):
        tr, va = folds != k, folds == k
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=0.03, solver="lbfgs", max_iter=500)
        lr.fit(sc.transform(X[tr]), y[tr])
        oof[va] = lr.predict_proba(sc.transform(X[va]))[:, 1]
        te_acc.append(lr.predict_proba(sc.transform(Xte))[:, 1])
    te = np.mean(te_acc, 0)
    g = nested_metrics(y, base, oof, folds)
    disp, ks = hygiene(oof, te)
    recipes.append({"name": "R3_nested_NNLS_champ+4diverse", "gate": g, "disp": disp, "KS": ks,
                    "members": [m["name"] for m in diverse], "oof": oof, "te": te,
                    "nesting_note": "RECIPE_CACHED_OOF — base OOF may include fold leakage in training history"})

    # --- R4: LOMO prune — leave out highest-corr member from equal rank blend ---
    top = sorted(members, key=lambda m: -m["solo"])[:5]
    for drop in range(len(top)):
        keep = [m for i, m in enumerate(top) if i != drop]
        oof = U(base)
        te = U(base_te)
        for m in keep:
            oof = oof + U(m["oof_arr"])
            te = te + U(m["te_arr"])
        oof, te = U(oof), U(te)
        g = nested_metrics(y, base, oof, folds)
        disp, ks = hygiene(oof, te)
        recipes.append({"name": f"R4_LOMO_drop_{top[drop]['name'][:40]}", "gate": g, "disp": disp, "KS": ks,
                        "members": [m["name"] for m in keep], "oof": oof, "te": te})

    # rank recipes by mean_e5
    recipes_sorted = sorted(recipes, key=lambda r: -r["gate"]["mean_e5"])
    slim = []
    for r in recipes_sorted:
        g = r["gate"]
        # V53 screening: +2e-5 and >=3/5 pos
        screen = g["mean_delta"] >= 2e-5 and g["pos"] >= 3
        scale = g["mean_delta"] >= 5e-5 and g["pos"] >= 4 and 0.92 <= r["disp"] <= 1.08
        slim.append({
            "name": r["name"], "members": r["members"],
            "oof_auc": g["oof_auc"], "mean_e5": g["mean_e5"], "pos": g["pos"], "sf": g["sf"],
            "folds_e5": g["folds_e5"], "boot_ci95_e5": g["boot_ci95_e5"],
            "disp": r["disp"], "KS": r["KS"],
            "screen_pass": screen, "scale_pass": scale,
            "nesting_note": r.get("nesting_note", "frozen_rank_recipe"),
        })
        log(f"  {r['name'][:55]:55s} Δe5={g['mean_e5']:+7.2f} pos={g['pos']}/5 sf={g['sf']}/25 "
            f"screen={screen} scale={scale}")

    best = recipes_sorted[0]
    # save best oof/test for follow-up
    np.save(OUT / "p1_best_oof.npy", best["oof"])
    np.save(OUT / "p1_best_test.npy", best["te"])
    report = {
        "NO_SUBMIT": True,
        "cloud_spend_usd": 0.0,
        "pods": 0,
        "champion_auc": base_auc,
        "n_recipes": len(slim),
        "n_screen_pass": sum(1 for s in slim if s["screen_pass"]),
        "n_scale_pass": sum(1 for s in slim if s["scale_pass"]),
        "best": slim[0],
        "top10": slim[:10],
        "all": slim,
    }
    (LOG / "P1_CACHED_ENSEMBLE.json").write_text(json.dumps(report, indent=2))
    log(f"BEST {slim[0]['name']} Δe5={slim[0]['mean_e5']:+.2f} screen={slim[0]['screen_pass']} scale={slim[0]['scale_pass']}")
    log("P1 DONE NO_SUBMIT")


if __name__ == "__main__":
    main()
