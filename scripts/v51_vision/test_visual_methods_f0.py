#!/usr/bin/env python3
"""V51.1 — Leak-free out-of-subfold visual method tests on Fold 0. NO_SUBMIT. $0."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import ks_2samp, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

NO_SUBMIT = True
assert NO_SUBMIT

ROOT = Path(__file__).resolve().parents[2]
PRED = ROOT / "preds/v51_vision_f0"
LOG = ROOT / "logs/v51"
LOG.mkdir(parents=True, exist_ok=True)

DELTA_MIN = 5.0e-5
POS_MIN = 4


def folds42(y):
    f = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        f[va] = k
    return f


def r2_lin(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    b = (b - b.mean()) / (b.std() + 1e-12)
    a0 = (a - a.mean()) / (a.std() + 1e-12)
    beta = float(np.dot(a0, b) / (np.dot(b, b) + 1e-12))
    pred = beta * b
    return 1.0 - float(np.sum((a0 - pred) ** 2)) / (float(np.sum((a0 - a0.mean()) ** 2)) + 1e-12)


def hygiene(oof, te):
    return float(np.std(te) / (np.std(oof) + 1e-12)), float(ks_2samp(oof, te).statistic)


def grid_summaries(g):
    """(N,C,H,W) → compact summary features."""
    n = g.shape[0]
    # channel means, stds, spatial mean pool 2x2 blocks
    feats = [g.reshape(n, -1)]  # full flatten 4*8*8=256 — Ridge handles with alpha
    # also add channel-wise global stats
    ch_mean = g.mean(axis=(2, 3))
    ch_std = g.std(axis=(2, 3))
    return np.concatenate([feats[0], ch_mean, ch_std], axis=1).astype(np.float64)


def oof_subfold_eval(y, baseline, cand_builder, name):
    """
    cand_builder(tr_idx, va_idx) -> scores on va_idx (and optionally returns full oof fill).
    Returns metrics dict. All fits on tr_sf only.
    """
    skf = StratifiedKFold(5, shuffle=True, random_state=7)
    oof = np.zeros(len(y), float)
    deltas = []
    pos = 0
    for tr_i, va_i in skf.split(np.zeros(len(y)), y):
        s_va = cand_builder(tr_i, va_i)
        oof[va_i] = s_va
        auc_b = roc_auc_score(y[va_i], baseline[va_i])
        auc_c = roc_auc_score(y[va_i], s_va)
        d = auc_c - auc_b
        deltas.append(d)
        if d > 0:
            pos += 1
    deltas = np.asarray(deltas, float)
    solo = float(roc_auc_score(y, oof))
    return {
        "name": name,
        "solo_f0": solo,
        "mean_delta_auc_f0": float(deltas.mean()),
        "mean_delta_e5": float(deltas.mean() * 1e5),
        "pos_subfolds": int(pos),
        "n_subfolds": 5,
        "subfold_deltas_e5": (deltas * 1e5).tolist(),
        "R2_vs_sov": float(r2_lin(oof, baseline)),
        "spearman_vs_sov": float(spearmanr(oof, baseline).correlation),
        "oof": oof,
        "gate_pass": bool(deltas.mean() >= DELTA_MIN and pos >= POS_MIN),
    }


def main():
    print("[v51.1-tests] START NO_SUBMIT=$0", flush=True)
    tr = pd.read_csv(ROOT / "data/train.csv", usecols=["is_fraud"])
    y_full = tr["is_fraud"].to_numpy(int)
    folds = folds42(y_full)
    va0 = folds == 0
    y = y_full[va0]
    assert len(y) == 139992

    z_sov = np.load(ROOT / "preds/v47_sovereign/z_sovereign_v0_oof.npy").ravel()[va0].astype(float)
    vision = np.load(PRED / "vision_f0_oof.npy").ravel().astype(float)
    vision_te = np.load(PRED / "vision_f0_test.npy").ravel().astype(float)
    grid_va = np.load(PRED / "grid_f0_va.npy")
    grid_te = np.load(PRED / "grid_f0_te.npy")
    base_auc = float(roc_auc_score(y, z_sov))
    print(f"[v51.1-tests] baseline z_sov_f0={base_auc:.6f}", flush=True)

    Xsum = grid_summaries(grid_va)
    Xsum_te = grid_summaries(grid_te)

    results = []

    # --- Raw CNN blend: LR on [z_sov, vision] ---
    def blend_cnn(tr_i, va_i):
        Xtr = np.column_stack([z_sov[tr_i], vision[tr_i]])
        Xva = np.column_stack([z_sov[va_i], vision[va_i]])
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=0.1, solver="lbfgs", max_iter=500)
        lr.fit(sc.transform(Xtr), y[tr_i])
        return lr.predict_proba(sc.transform(Xva))[:, 1]

    r0 = oof_subfold_eval(y, z_sov, blend_cnn, "v51_cnn")
    disp, ks = hygiene(vision, vision_te)
    r0["disp_raw"] = disp
    r0["KS_raw"] = ks
    r0["solo_vision_f0"] = float(roc_auc_score(y, vision))
    results.append(r0)
    print(f"  v51_cnn solo={r0['solo_f0']:.6f} Δe5={r0['mean_delta_e5']:+.2f} pos={r0['pos_subfolds']}/5", flush=True)

    # --- V1: Ridge on grid features (standalone scores; Δ vs baseline) ---
    def ridge_grid(tr_i, va_i):
        sc = StandardScaler().fit(Xsum[tr_i])
        rg = Ridge(alpha=1000.0)
        rg.fit(sc.transform(Xsum[tr_i]), y[tr_i])
        return rg.predict(sc.transform(Xsum[va_i]))

    r1 = oof_subfold_eval(y, z_sov, ridge_grid, "V1_grid_ridge")
    # test hygiene via full-data ridge fit is optimistic for test — use OOF-style: average fold models
    # For disp/KS: build OOF already; for test use mean of 5 fold models fit on each tr_sf
    te_acc = []
    skf = StratifiedKFold(5, shuffle=True, random_state=7)
    for tr_i, _ in skf.split(np.zeros(len(y)), y):
        sc = StandardScaler().fit(Xsum[tr_i])
        rg = Ridge(alpha=1000.0).fit(sc.transform(Xsum[tr_i]), y[tr_i])
        te_acc.append(rg.predict(sc.transform(Xsum_te)))
    te_v1 = np.mean(te_acc, axis=0)
    r1["disp_raw"], r1["KS_raw"] = hygiene(r1["oof"], te_v1)
    results.append(r1)
    print(f"  V1 solo={r1['solo_f0']:.6f} Δe5={r1['mean_delta_e5']:+.2f} pos={r1['pos_subfolds']}/5", flush=True)

    # --- V2: uncertainty-gated vision blend ---
    def gate_blend(tr_i, va_i):
        # p_sov via Platt on tr_i only
        ztr = z_sov[tr_i].reshape(-1, 1)
        # detect scale
        if 0 <= z_sov.min() and z_sov.max() <= 1:
            ztr_l = logit(np.clip(z_sov[tr_i], 1e-6, 1 - 1e-6)).reshape(-1, 1)
            zva_l = logit(np.clip(z_sov[va_i], 1e-6, 1 - 1e-6)).reshape(-1, 1)
        else:
            ztr_l = ztr
            zva_l = z_sov[va_i].reshape(-1, 1)
        lr_p = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
        lr_p.fit(ztr_l, y[tr_i])
        p_tr = lr_p.predict_proba(ztr_l)[:, 1]
        p_va = lr_p.predict_proba(zva_l)[:, 1]
        unc_tr = p_tr * (1 - p_tr)
        thr = np.quantile(unc_tr, 0.75)  # top quartile uncertainty on tr_sf
        gate_tr = (unc_tr >= thr).astype(float)
        gate_va = ((p_va * (1 - p_va)) >= thr).astype(float)
        # weight for vision residual on gated rows — fit scalar on tr
        # score = p_sov + w * gate * (vision_rankish - mean)
        v_tr = vision[tr_i]
        v_va = vision[va_i]
        # standardize vision on tr
        mu, sd = v_tr.mean(), v_tr.std() + 1e-12
        vr_tr = (v_tr - mu) / sd
        vr_va = (v_va - mu) / sd
        # fit w via 1D ridge on gated residual target
        # use logit blend: logit(p) + w * gate * vr
        lo_tr = logit(np.clip(p_tr, 1e-6, 1 - 1e-6))
        Xw = (gate_tr * vr_tr).reshape(-1, 1)
        # logistic on [lo_tr, gate*vr]
        Xtr = np.column_stack([lo_tr, Xw.ravel()])
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=0.05, solver="lbfgs", max_iter=500)
        lr.fit(sc.transform(Xtr), y[tr_i])
        lo_va = logit(np.clip(p_va, 1e-6, 1 - 1e-6))
        Xva = np.column_stack([lo_va, gate_va * vr_va])
        return lr.predict_proba(sc.transform(Xva))[:, 1]

    r2 = oof_subfold_eval(y, z_sov, gate_blend, "V2_uncertainty_gate")
    r2["disp_raw"], r2["KS_raw"] = hygiene(vision, vision_te)  # vision channel hygiene
    results.append(r2)
    print(f"  V2 solo={r2['solo_f0']:.6f} Δe5={r2['mean_delta_e5']:+.2f} pos={r2['pos_subfolds']}/5", flush=True)

    # --- V3: shallow regularized residual on grid summaries + z_sov ---
    def shallow_resid(tr_i, va_i):
        # Ridge path
        Xtr = np.column_stack([z_sov[tr_i], Xsum[tr_i][:, -8:]])  # z + channel stats (8)
        # also a few pooled cells
        Xtr = np.column_stack([Xtr, Xsum[tr_i][:, :32]])  # first 32 flatten dims
        Xva = np.column_stack([z_sov[va_i], Xsum[va_i][:, -8:], Xsum[va_i][:, :32]])
        sc = StandardScaler().fit(Xtr)
        rg = Ridge(alpha=500.0)
        rg.fit(sc.transform(Xtr), y[tr_i])
        pred_r = rg.predict(sc.transform(Xva))
        # depth-2 tree residual on same features (heavy min_samples)
        tree = DecisionTreeRegressor(
            max_depth=2, min_samples_leaf=2000, min_samples_split=5000, random_state=0
        )
        tree.fit(sc.transform(Xtr), y[tr_i] - rg.predict(sc.transform(Xtr)))
        pred = pred_r + 0.25 * tree.predict(sc.transform(Xva))
        return pred

    r3 = oof_subfold_eval(y, z_sov, shallow_resid, "V3_shallow_resid")
    # test via mean of fold models
    te_acc = []
    for tr_i, _ in skf.split(np.zeros(len(y)), y):
        Xtr = np.column_stack([z_sov[tr_i], Xsum[tr_i][:, -8:], Xsum[tr_i][:, :32]])
        # for test, need z_sov_test — load
        z_te = np.load(ROOT / "preds/v47_sovereign/z_sovereign_v0_test.npy").ravel()
        Xte = np.column_stack([z_te, Xsum_te[:, -8:], Xsum_te[:, :32]])
        sc = StandardScaler().fit(Xtr)
        rg = Ridge(alpha=500.0).fit(sc.transform(Xtr), y[tr_i])
        tree = DecisionTreeRegressor(
            max_depth=2, min_samples_leaf=2000, min_samples_split=5000, random_state=0
        )
        tree.fit(sc.transform(Xtr), y[tr_i] - rg.predict(sc.transform(Xtr)))
        te_acc.append(rg.predict(sc.transform(Xte)) + 0.25 * tree.predict(sc.transform(Xte)))
    te_v3 = np.mean(te_acc, axis=0)
    r3["disp_raw"], r3["KS_raw"] = hygiene(r3["oof"], te_v3)
    results.append(r3)
    print(f"  V3 solo={r3['solo_f0']:.6f} Δe5={r3['mean_delta_e5']:+.2f} pos={r3['pos_subfolds']}/5", flush=True)

    any_pass = any(r["gate_pass"] for r in results)
    slim = []
    for r in results:
        slim.append({k: v for k, v in r.items() if k != "oof"})

    out = {
        "NO_SUBMIT": True,
        "cloud_spend_usd": 0.0,
        "pods": 0,
        "baseline": "z_sovereign_v0[f0]",
        "baseline_auc_f0": base_auc,
        "locked_target": 0.951251,
        "gate": {"mean_delta_ge": DELTA_MIN, "pos_ge": POS_MIN},
        "any_method_passes": any_pass,
        "methods": slim,
    }
    (LOG / "v51_1_visual_tests.json").write_text(json.dumps(out, indent=2))
    print(f"[v51.1-tests] any_pass={any_pass} wrote v51_1_visual_tests.json", flush=True)
    print("[v51.1-tests] DONE NO_SUBMIT", flush=True)
    return out


if __name__ == "__main__":
    main()
