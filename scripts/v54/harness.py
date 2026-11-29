"""V54 evaluation harness vs champ + R4. NO_SUBMIT."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

NO_SUBMIT = True
assert NO_SUBMIT
ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/v54_independent_architecture_discovery"
OUT52 = ROOT / "out/v52_v53"
CHAMP_TARGET = 0.952652
R4_TARGET = 0.952758


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def load_baselines():
    champ = np.load(OUT52 / "champ_zr_oof.npy").ravel()
    r4 = np.load(OUT52 / "p1_best_oof.npy").ravel()
    folds = np.load(OUT52 / "folds42.npy")
    return champ, r4, folds


def nested_delta(y, base, cand, folds, n_boot=800):
    d, sf = [], 0
    for k in range(5):
        m = folds == k
        d.append(roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m]))
        yk, ck, bk = y[m], cand[m], base[m]
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(yk, yk):
            if roc_auc_score(yk[va], ck[va]) > roc_auc_score(yk[va], bk[va]):
                sf += 1
    d = np.asarray(d, float)
    rng = np.random.RandomState(0)
    boots = [d[rng.randint(0, 5, 5)].mean() for _ in range(n_boot)]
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
        "gate3_vs_r4": bool(d.mean() >= 2e-5 and (d > 0).sum() >= 4),  # used when base=R4
    }


def fold0_delta(y, base, cand, folds):
    m = folds == 0
    d0 = float(roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m]))
    yk, ck, bk = y[m], cand[m], base[m]
    sf = sum(
        1
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(yk, yk)
        if roc_auc_score(yk[va], ck[va]) > roc_auc_score(yk[va], bk[va])
    )
    return {
        "fold0_e5": d0 * 1e5,
        "fold0_sf": sf,
        "fold0_cand": float(roc_auc_score(y[m], cand[m])),
        "fold0_base": float(roc_auc_score(y[m], base[m])),
        "screen_hint": bool(d0 >= 2e-5 and sf >= 3),
    }


def pairwise_net(y, a, b, n=1_000_000, seed=0):
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    i, j = rng.choice(pos, n, True), rng.choice(neg, n, True)
    a_ok, b_ok = a[i] > a[j], b[i] > b[j]
    fix, brk = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
    return {"fix": fix, "break": brk, "net": fix - brk, "n": n}


def evaluate_candidate(y, cand, champ, r4, folds, name="cand"):
    solo = float(roc_auc_score(y, cand))
    g_c = nested_delta(y, champ, cand, folds)
    g_r = nested_delta(y, r4, cand, folds)
    # blend tiny alpha into R4
    blends = []
    for w in (0.05, 0.10, 0.15, 0.20):
        b = U(U(r4) + w * U(cand))
        gb = nested_delta(y, r4, b, folds)
        gc = nested_delta(y, champ, b, folds)
        blends.append({
            "w": w,
            "vs_r4_e5": gb["mean_e5"],
            "vs_r4_pos": gb["pos"],
            "vs_champ_e5": gc["mean_e5"],
            "vs_champ_pos": gc["pos"],
            "gate3": gb["gate3_vs_r4"],
            "scale_vs_champ": gc["scale_pass"],
            "oof": gc["oof_auc"],
        })
    best_b = max(blends, key=lambda x: x["vs_champ_e5"])
    rho_r4 = float(spearmanr(U(cand), U(r4)).correlation)
    rho_ch = float(spearmanr(U(cand), U(champ)).correlation)
    pb = pairwise_net(y, r4, U(U(r4) + best_b["w"] * U(cand)))
    f0 = fold0_delta(y, r4, cand, folds)
    return {
        "name": name,
        "NO_SUBMIT": True,
        "solo_auc": solo,
        "rho_r4": rho_r4,
        "rho_champ": rho_ch,
        "vs_champ": g_c,
        "vs_r4": g_r,
        "fold0_vs_r4": f0,
        "blends_into_r4": blends,
        "best_blend": best_b,
        "pairwise_best_blend_vs_r4": pb,
        "advance_gate3": bool(best_b["vs_r4_e5"] >= 2.0 and best_b["vs_r4_pos"] >= 4),
    }


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def update_state(patch: dict):
    p = RUN / "RESEARCH_STATE.json"
    cur = json.loads(p.read_text()) if p.exists() else {"NO_SUBMIT": True, "cloud_spend_usd": 0.0}
    cur.update(patch)
    cur["updated_unix"] = time.time()
    write_json(p, cur)
