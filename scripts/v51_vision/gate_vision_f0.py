#!/usr/bin/env python3
"""V51 — Leak-free Fold-0 gate for vision canary. NO_SUBMIT."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

NO_SUBMIT = True
assert NO_SUBMIT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "preds/v51_vision_f0"
LOG = ROOT / "logs/v51"
LOG.mkdir(parents=True, exist_ok=True)

SOLO_MIN = 0.9475
DISP_LO, DISP_HI = 0.92, 1.08
KS_MAX = 0.015
R2_MAX = 0.85
DELTA_MIN = 5.0e-5
POS_MIN = 4


def folds42(y):
    f = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        f[va] = k
    return f


def r2_rank(a, b):
    """R² of a ~ b after z-scoring (linear)."""
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    b = (b - b.mean()) / (b.std() + 1e-12)
    a = (a - a.mean()) / (a.std() + 1e-12)
    # a ≈ beta * b
    beta = float(np.dot(a, b) / (np.dot(b, b) + 1e-12))
    pred = beta * b
    ss_res = float(np.sum((a - pred) ** 2))
    ss_tot = float(np.sum((a - a.mean()) ** 2)) + 1e-12
    return 1.0 - ss_res / ss_tot


def main():
    t0 = time.time()
    print("[v51-gate] START NO_SUBMIT", flush=True)
    oof = np.load(OUT / "vision_f0_oof.npy").astype(float)
    te = np.load(OUT / "vision_f0_test.npy").astype(float)
    y_va = np.load(OUT / "y_f0_va.npy").astype(int)
    assert oof.shape == (139992,) and te.shape == (299984,)

    tr = pd.read_csv(ROOT / "data/train.csv", usecols=["is_fraud"])
    y = tr["is_fraud"].to_numpy(int)
    folds = folds42(y)
    va0 = folds == 0
    assert int(va0.sum()) == 139992

    # baselines on Fold 0
    z_sov = np.load(ROOT / "preds/v47_sovereign/z_sovereign_v0_oof.npy").ravel()[va0]
    z_mod = np.load(ROOT / "out/v42_1_modern/z_modern_pub_oof.npy").ravel()[va0]
    # locked reference
    sov_f0 = float(roc_auc_score(y_va, z_sov))
    mod_f0 = float(roc_auc_score(y_va, z_mod))
    solo = float(roc_auc_score(y_va, oof))
    print(f"[v51-gate] solo={solo:.6f} z_sov_f0={sov_f0:.6f} z_mod_f0={mod_f0:.6f}", flush=True)

    disp = float(np.std(te) / (np.std(oof) + 1e-12))
    ks = float(ks_2samp(oof, te).statistic)
    rho_sov = float(spearmanr(oof, z_sov).correlation)
    rho_mod = float(spearmanr(oof, z_mod).correlation)
    r2_sov = float(r2_rank(oof, z_sov))
    r2_mod = float(r2_rank(oof, z_mod))
    # primary baseline for orthogonality gate: z_sovereign_v0 (locked 0.951251 target)
    baseline = z_sov
    base_name = "z_sovereign_v0"
    one_m_rho = 1.0 - rho_sov
    r2 = r2_sov

    # 5 stratified subfolds on va0
    skf = StratifiedKFold(5, shuffle=True, random_state=7)
    deltas = []
    pos = 0
    for tr_i, va_i in skf.split(oof, y_va):
        # orthogonalized blend: LR on [baseline, vision] nested
        Xtr = np.column_stack([baseline[tr_i], oof[tr_i]])
        Xva = np.column_stack([baseline[va_i], oof[va_i]])
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xva_s = sc.transform(Xva)
        lr = LogisticRegression(C=0.1, solver="lbfgs", max_iter=500)
        lr.fit(Xtr_s, y_va[tr_i])
        blend = lr.predict_proba(Xva_s)[:, 1]
        auc_b = roc_auc_score(y_va[va_i], baseline[va_i])
        auc_c = roc_auc_score(y_va[va_i], blend)
        d = auc_c - auc_b
        deltas.append(d)
        if d > 0:
            pos += 1
    deltas = np.asarray(deltas, float)
    mean_d = float(deltas.mean())
    mean_e5 = mean_d * 1e5

    checks = {
        "solo_f0_ge_0.9475": solo >= SOLO_MIN,
        "disp_in_band": DISP_LO <= disp <= DISP_HI,
        "KS_lt_0.015": ks < KS_MAX,
        "R2_lt_0.85": r2 < R2_MAX,
        "mean_delta_ge_5e-5": mean_d >= DELTA_MIN,
        "pos_subfolds_ge_4": pos >= POS_MIN,
    }
    passed = all(checks.values())
    verdict = "PASS" if passed else "FAIL / NO_SCALE"

    report = {
        "NO_SUBMIT": True,
        "verdict": verdict,
        "checks": checks,
        "solo_f0": solo,
        "baseline": base_name,
        "baseline_f0_auc": sov_f0,
        "z_modern_pub_f0_auc": mod_f0,
        "locked_sov_target": 0.951251,
        "disp_raw": disp,
        "KS_raw": ks,
        "spearman_vs_sov": rho_sov,
        "one_minus_rho_vs_sov": one_m_rho,
        "R2_vs_sov": r2_sov,
        "spearman_vs_mod": rho_mod,
        "one_minus_rho_vs_mod": 1.0 - rho_mod,
        "R2_vs_mod": r2_mod,
        "mean_delta_auc_f0": mean_d,
        "mean_delta_e5": mean_e5,
        "pos_subfolds": pos,
        "n_subfolds": 5,
        "subfold_deltas_e5": (deltas * 1e5).tolist(),
        "elapsed_sec": round(time.time() - t0, 2),
        "cloud_spend_usd": 0.0,
        "pods": 0,
    }
    (OUT / "vision_f0_gate.json").write_text(json.dumps(report, indent=2))

    md = f"""# V51 Vision Fold-0 Canary Report

**NO_SUBMIT=True** · **$0.00 cloud** · **0 pods** · local MPS/CPU CompactCNN2D

## Setup
- Grids: `4×8×8` leak-free ranks/cats/flags (fit on `tr0 = folds!=0` only)
- Train: CompactCNN2D, Fold 0 only (`va0=139992`, `test=299984`)
- Gate baseline: `z_sovereign_v0` Fold-0 (target ~0.951251; measured **{sov_f0:.6f}**)
- Also recorded: `z_modern_pub` Fold-0 = **{mod_f0:.6f}**

## Metrics
| Metric | Value | Gate |
|--------|-------|------|
| solo Fold-0 ROC-AUC | **{solo:.6f}** | ≥ 0.9475 → {checks['solo_f0_ge_0.9475']} |
| disp_raw | **{disp:.4f}** | ∈ [0.92, 1.08] → {checks['disp_in_band']} |
| KS_raw | **{ks:.4f}** | < 0.015 → {checks['KS_lt_0.015']} |
| R² vs z_sov | **{r2_sov:.4f}** | < 0.85 → {checks['R2_lt_0.85']} |
| 1−ρ vs z_sov | **{one_m_rho:.4f}** | (info) |
| mean ΔAUC_f0 (e-5) | **{mean_e5:+.2f}** | ≥ +5.0 → {checks['mean_delta_ge_5e-5']} |
| pos subfolds | **{pos}/5** | ≥ 4 → {checks['pos_subfolds_ge_4']} |
| subfold Δe-5 | {', '.join(f'{x:+.2f}' for x in deltas*1e5)} | |

## Verdict
# **{verdict}**

{"Scale to folds 1–4 authorized." if passed else "Do **NOT** launch Folds 1–4. Stop."}

Artifacts: `preds/v51_vision_f0/vision_f0_{{oof,test}}.npy`, `vision_f0_meta.json`, `vision_f0_gate.json`
"""
    (LOG / "V51_VISION_F0_REPORT.md").write_text(md)
    print(json.dumps({k: report[k] for k in ("verdict", "solo_f0", "disp_raw", "KS_raw", "R2_vs_sov",
                                             "mean_delta_e5", "pos_subfolds")}, indent=2), flush=True)
    print(f"[v51-gate] wrote {LOG / 'V51_VISION_F0_REPORT.md'}", flush=True)
    print("[v51-gate] HARD_STOP NO_SUBMIT", flush=True)


if __name__ == "__main__":
    main()
