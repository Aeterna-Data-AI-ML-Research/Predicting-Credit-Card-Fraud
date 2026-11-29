"""V53 shared Fold-0 / 5-fold gate helpers. NO_SUBMIT."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v52_v53"
LOG = ROOT / "logs/v52"
CHAMP_AUC = 0.952652


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def folds42(y):
    f = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        f[va] = k
    return f


def nested_metrics(y, base, cand, folds, n_boot=1000):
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
    rng = np.random.RandomState(0)
    boots = [d[rng.randint(0, 5, size=5)].mean() for _ in range(n_boot)]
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
        "screen_pass": bool(d.mean() >= 2e-5 and (d > 0).sum() >= 3),
        "scale_pass": bool(d.mean() >= 5e-5 and (d > 0).sum() >= 4),
    }


def fold0_gate(y, base, cand, folds):
    """Fast Fold-0 outer gate + nested subfolds on Fold-0 only."""
    m0 = folds == 0
    d0 = float(roc_auc_score(y[m0], cand[m0]) - roc_auc_score(y[m0], base[m0]))
    yk, ck, bk = y[m0], cand[m0], base[m0]
    sf = 0
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(yk, yk):
        if roc_auc_score(yk[va], ck[va]) > roc_auc_score(yk[va], bk[va]):
            sf += 1
    return {
        "fold0_delta": d0,
        "fold0_e5": d0 * 1e5,
        "fold0_sf": sf,
        "fold0_cand_auc": float(roc_auc_score(y[m0], cand[m0])),
        "fold0_base_auc": float(roc_auc_score(y[m0], base[m0])),
        "screen_hint": bool(d0 >= 2e-5 and sf >= 3),
    }


def hygiene(oof, te):
    return float(np.std(te) / (np.std(oof) + 1e12)), float(ks_2samp(oof, te).statistic)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
