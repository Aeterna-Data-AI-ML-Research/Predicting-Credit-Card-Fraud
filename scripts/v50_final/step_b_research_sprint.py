#!/usr/bin/env python3
"""V50.0 Step B — $0 final-day research screens. STRICT NO_SUBMIT. DS patches applied."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp
from scipy.stats import ks_2samp, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
NO_SUBMIT = True
assert NO_SUBMIT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v50_final2"
LOG = ROOT / "logs/v50"
OUT.mkdir(parents=True, exist_ok=True)
LOG.mkdir(parents=True, exist_ok=True)
T0 = time.time()
PRIOR = 0.01670
SOLO_MIN = 0.9485
GATE = 5.0e-5


def log(m: str) -> None:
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
    disp = float(np.std(te) / (np.std(oof) + 1e-12))
    ks = float(ks_2samp(oof, te).statistic)
    return disp, ks


def fold_gate(y, base, cand, folds):
    d = []
    sf = 0
    for k in range(5):
        m = folds == k
        d.append(roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m]))
        # subfolds of fold k
        yk, ck, bk = y[m], cand[m], base[m]
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(yk, yk):
            if roc_auc_score(yk[va], ck[va]) > roc_auc_score(yk[va], bk[va]):
                sf += 1
    d = np.asarray(d, float)
    return {
        "mean_e5": float(d.mean() * 1e5),
        "pos": int((d > 0).sum()),
        "sf": int(sf),
        "t25": float(d.mean() / (d.std(ddof=1) / np.sqrt(5) + 1e-12)) if d.std() > 0 else 0.0,
        "folds_e5": (d * 1e5).tolist(),
    }


FLAGS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]


def get_zones(df):
    clean = (df["cvv_retry_count"].to_numpy() == 0) & (df["prior_disputes"].to_numpy() == 0)
    for f in FLAGS:
        clean &= df[f].to_numpy().astype(int) == 0
    risk, vel = df["merchant_risk_score"].to_numpy(), df["velocity_score"].to_numpy()
    z1 = risk < 13.1
    z2 = (vel <= 4.1) & (risk <= 20.0)
    z3 = clean & (vel <= 4.1) & (risk <= 33.8)
    z4 = clean & (vel <= 6.0) & (risk <= 25.0)
    return z1 | z2 | z3 | z4


def Zr(scores, zones):
    r = U(scores).copy()
    r[zones] -= 2.0
    return U(r)


def detect_scale(x):
    x = np.asarray(x, float).ravel()
    mn, mx = float(np.nanmin(x)), float(np.nanmax(x))
    if 0.0 - 1e-6 <= mn and mx <= 1.0 + 1e-6:
        return "prob"
    if -1.5 <= mn and mx <= 1.5 and np.mean(np.abs(x)) < 0.6:
        return "rank"
    return "logit"


def to_prob_platt_oof(x, y, folds, target_mean=PRIOR):
    """OOF 2-param Platt → probs with mean≈target (scale-safe patch)."""
    x = np.asarray(x, float).ravel()
    scale = detect_scale(x)
    if scale == "prob":
        z = logit(np.clip(x, 1e-6, 1 - 1e-6))
    elif scale == "rank":
        z = logit(np.clip(U(x), 1e-6, 1 - 1e-6))
    else:
        z = x
    oof = np.zeros(len(y), float)
    for k in range(5):
        tr, va = folds != k, folds == k
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
        lr.fit(z[tr].reshape(-1, 1), y[tr])
        oof[va] = lr.predict_proba(z[va].reshape(-1, 1))[:, 1]
    # shift to target mean on logit (constant ROC-invariant for solo; for stack ok)
    lo = logit(np.clip(oof, 1e-6, 1 - 1e-6))
    # solve for bias so mean(expit(lo+b))=target — 1D
    b = 0.0
    for _ in range(20):
        p = expit(lo + b)
        g = p.mean() - target_mean
        h = (p * (1 - p)).mean() + 1e-12
        b -= g / h
    return expit(lo + b), scale


def _load_vec(path: Path):
    """Load 1-D score vector from .npy or .csv (id + score)."""
    if path.suffix == ".npy":
        a = np.load(path)
        if a.ndim > 1:
            a = a.ravel() if a.shape[-1] != 24 else None
        return None if a is None or a.ndim != 1 else np.asarray(a, float)
    if path.suffix == ".csv":
        df = pd.read_csv(path)
        prefer = ("nested_winner", "pred", "oof", "score", "proba", "is_fraud")
        cols = [c for c in df.columns if c.lower() != "id"]
        if not cols:
            return None
        for pref in prefer:
            for c in cols:
                if c.lower() == pref or pref in c.lower():
                    # skip label-like is_fraud only when another score col exists
                    if c.lower() == "is_fraud" and any(
                        x.lower() in ("nested_winner", "pred", "oof", "score", "proba")
                        or "pred" in x.lower() for x in cols
                    ):
                        continue
                    return df[c].to_numpy(float)
        return df[cols[0]].to_numpy(float)
    return None


def screen1_harvest(report):
    log("=== Screen1 late-Nov vault harvest ===")
    # Targeted inventory ONLY (no full-tree rglob — volume hang risk)
    families = {"V_TabPFN35": [], "V_TabM": [], "V_EBM": [], "V_other": []}
    # Explicit late / author vaults (post-Nov20 focus + known local mirrors)
    explicit = [
        ("V_TabM", ROOT / "external/v37_busyaprime_own/tabm_oof.npy",
         ROOT / "external/v37_busyaprime_own/tabm_test.npy"),
        ("V_TabM", ROOT / "artifacts/realmlp_v1_oof.npy", ROOT / "artifacts/realmlp_v1_test.npy"),
        ("V_TabM", ROOT / "artifacts/realmlp_dig_oof.npy", ROOT / "artifacts/realmlp_dig_test.npy"),
        ("V_TabM", ROOT / "artifacts/realmlp_te_oof.npy", ROOT / "artifacts/realmlp_te_test.npy"),
        ("V_EBM", ROOT / "artifacts/ebm_b4_oof.npy", ROOT / "artifacts/ebm_b4_test.npy"),
        ("V_EBM", ROOT / "artifacts/ebm_dig_oof.npy", ROOT / "artifacts/ebm_dig_test.npy"),
        ("V_TabPFN35", ROOT / "preds/public_tabpfn/pair_oof_tabpfn.csv",
         ROOT / "preds/public_tabpfn/pair_test_tabpfn.csv"),
        ("V_TabPFN35",
         ROOT / "external/banks/sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs/pair_oof_tabpfn_100k.csv",
         ROOT / "external/banks/sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs/pair_test_tabpfn_100k.csv"),
        ("V_TabPFN35",
         ROOT / "external/banks/sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs/pair_oof_tabpfn_50k.csv",
         ROOT / "external/banks/sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs/pair_test_tabpfn_50k.csv"),
        ("V_other",
         ROOT / "external/nov09_top3_recon/sameershaikh27_s6e11-fraud-wide-pooled-stack-every-bank-found/oof.csv",
         ROOT / "external/nov09_top3_recon/sameershaikh27_s6e11-fraud-wide-pooled-stack-every-bank-found/submission_stack_c0.01.csv"),
    ]
    # Shallow scan artifacts + busyaprime_own only
    for root in (ROOT / "artifacts", ROOT / "external/v37_busyaprime_own"):
        if not root.exists():
            continue
        for p in root.glob("*oof*.npy"):
            if p.name.startswith("._"):
                continue
            te = p.with_name(p.name.replace("oof", "test"))
            if not te.exists():
                te = p.with_name(p.name.replace("_oof", "_test"))
            if not te.exists() or te.name.startswith("._"):
                continue
            low = p.name.lower()
            if "z_modern" in low:
                continue
            fam = "V_other"
            if any(t in low for t in ("tabpfn", "gaurav", "250k")):
                fam = "V_TabPFN35"
            elif any(t in low for t in ("tabm", "realmlp", "busyaprime")):
                fam = "V_TabM"
            elif "ebm" in low:
                fam = "V_EBM"
            explicit.append((fam, p, te))

    # de-dupe
    seen = set()
    found = []
    for fam, po, pt in explicit:
        key = (str(po), str(pt))
        if key in seen:
            continue
        seen.add(key)
        if po.exists() and pt.exists():
            found.append((fam, po, pt))

    # Kaggle CLI listings (already written in preflight; refresh non-fatal)
    import subprocess
    kern = (LOG / "SCREEN1_KERNELS.txt").read_text() if (LOG / "SCREEN1_KERNELS.txt").exists() else ""
    dsets = (LOG / "SCREEN1_DATASETS.txt").read_text() if (LOG / "SCREEN1_DATASETS.txt").exists() else ""
    try:
        r = subprocess.run(
            ["/Users/mz/Library/Python/3.14/bin/kaggle", "kernels", "list",
             "--competition", "playground-series-s6e11", "--sort-by", "dateRun", "--page-size", "30"],
            capture_output=True, text=True, timeout=90,
        )
        kern = r.stdout or r.stderr
        (LOG / "SCREEN1_KERNELS.txt").write_text(kern)
    except Exception as e:
        kern = f"ERR {e}\n{kern}"
    try:
        r = subprocess.run(
            ["/Users/mz/Library/Python/3.14/bin/kaggle", "datasets", "list", "-s", "s6e11",
             "--sort-by", "updated"],
            capture_output=True, text=True, timeout=90,
        )
        dsets = r.stdout or r.stderr
        (LOG / "SCREEN1_DATASETS.txt").write_text(dsets)
    except Exception as e:
        dsets = f"ERR {e}\n{dsets}"

    y = report["y"]
    passers = []
    rejected = []
    by_fam = {k: [] for k in families}
    for fam, po, pt in found:
        try:
            o = _load_vec(po)
            t = _load_vec(pt)
            if o is None or t is None:
                rejected.append({"path": str(po), "reason": "load_fail"})
                continue
            if len(o) != 699960 or len(t) != 299984:
                rejected.append({"path": str(po), "reason": f"shape {len(o)}/{len(t)}"})
                continue
            if not (np.isfinite(o).all() and np.isfinite(t).all()):
                rejected.append({"path": str(po), "reason": "nonfinite"})
                continue
            # solo + hygiene AFTER shape/finite; family collapse still a priori (1 keep/family)
            solo = float(roc_auc_score(y, o))
            if solo < SOLO_MIN:
                rejected.append({"path": str(po), "reason": f"solo<{SOLO_MIN}", "solo": solo})
                continue
            disp, ks = hygiene(o, t)
            if not (0.92 <= disp <= 1.08 and ks < 0.015):
                rejected.append({"path": str(po), "reason": "hygiene", "solo": solo, "disp": disp, "KS": ks})
                continue
            by_fam[fam].append({"fam": fam, "oof_path": str(po), "test_path": str(pt),
                                "solo": solo, "disp": disp, "KS": ks, "oof": o, "test": t})
        except Exception as e:
            rejected.append({"path": str(po), "reason": str(e)})
            continue

    for fam, items in by_fam.items():
        if not items:
            continue
        best = max(items, key=lambda d: d["solo"])
        passers.append({k: best[k] for k in best if k not in ("oof", "test")})
        report.setdefault("screen1_arrays", {})[fam] = (best["oof"], best["test"])
        log(f"  KEEP {fam} solo={best['solo']:.6f} disp={best['disp']:.4f} KS={best['KS']:.4f} <- {best['oof_path']}")

    report["screen1"] = {
        "n_candidates_scanned": len(found),
        "passers": passers,
        "rejected_head": rejected[:40],
        "kernels_head": "\n".join(kern.splitlines()[:25]),
        "datasets_head": "\n".join(dsets.splitlines()[:25]),
        "note": "No vault cherry-picking: family collapse before stack; solo>=0.9485; targeted dirs only",
        "remote_note": "Late datasets listed (sanikamal/monya1/sametsssx/next2060/xiffly/…) — local mirrors only scored; no new downloads in $0 sprint",
    }
    log(f"Screen1 passers={len(passers)} rejected={len(rejected)}")
    return report


def _llr_from_tensor(ll, tau):
    """Matched-K logmeanexp marginalization (DS patch: subtract log K)."""
    # ll: (N,K,2)
    assert ll.ndim == 3 and ll.shape[2] == 2
    K = ll.shape[1]
    # logmeanexp = logsumexp - log(K)
    t = (1.0 / tau) * (logsumexp(tau * ll[:, :, 1], axis=1) - np.log(K))
    f = (1.0 / tau) * (logsumexp(tau * ll[:, :, 0], axis=1) - np.log(K))
    return t - f


def screen2a_logsumexp(report):
    log("=== Screen2A matched-K logmeanexp ===")
    y, folds = report["y"], report["folds"]
    base_sov = report["z_sov"]
    base_mod = report["z_mod_zr"]
    results = []
    specs = [
        ("l7_s2026_5f", ROOT / "preds/l7_s2026_5f"),
        ("gpt2_med_4ep", ROOT / "preds/gpt2_med_4ep"),
    ]
    for name, d in specs:
        if not d.exists():
            results.append({"name": name, "status": "MISSING_DIR"})
            continue
        # collect per-fold oof/test (N_fold,K,2) or full
        oof_parts, te_parts = [], []
        ok = True
        for k in range(5):
            po, pt = d / f"oof_{k}.npy", d / f"test_{k}.npy"
            if not (po.exists() and pt.exists()):
                ok = False
                break
            a, b = np.load(po), np.load(pt)
            if a.ndim != 3 or b.ndim != 3:
                ok = False
                break
            # matched K: slice to min K identical antithetic pairs
            K = min(a.shape[1], b.shape[1])
            # prefer even K for antithetic pairs
            K = K - (K % 2)
            if K < 2:
                ok = False
                break
            oof_parts.append(a[:, :K, :])
            te_parts.append(b[:, :K, :])
        if not ok:
            results.append({"name": name, "status": "NO_MATCHED_K_TENSORS"})
            continue
        # assemble full oof
        n = len(y)
        K = oof_parts[0].shape[1]
        full = np.zeros((n, K, 2), np.float64)
        for k in range(5):
            full[folds == k] = oof_parts[k]
        # per-fold test BEFORE fold-averaging (DS patch)
        for tau in (0.25, 0.5, 1.0, 2.0):
            oof_llr = _llr_from_tensor(full, tau)
            # test: average per-fold logmeanexp (computed per fold first)
            te_fold = [_llr_from_tensor(te_parts[k].astype(np.float64), tau) for k in range(5)]
            te_llr = np.mean(te_fold, axis=0)
            disp, ks = hygiene(oof_llr, te_llr)
            if not (0.92 <= disp <= 1.08):
                results.append({"name": name, "tau": tau, "status": "FAIL_DISP", "disp": disp, "KS": ks})
                continue
            g_sov = fold_gate(y, base_sov, oof_llr, folds)
            g_mod = fold_gate(y, base_mod, oof_llr, folds)
            solo = float(roc_auc_score(y, oof_llr))
            row = {
                "name": name, "tau": tau, "K": K, "solo": solo, "disp": disp, "KS": ks,
                "vs_sov": g_sov, "vs_mod": g_mod, "status": "OK",
            }
            results.append(row)
            report.setdefault("screen2a_arrays", {})[f"{name}_tau{tau}"] = (oof_llr, te_llr)
            log(f"  {name} τ={tau} solo={solo:.6f} disp={disp:.4f} Δsov={g_sov['mean_e5']:+.2f}e-5 Δmod={g_mod['mean_e5']:+.2f}e-5")
    report["screen2a"] = results
    return report


def screen2b_mps_field24(report):
    log("=== Screen2B case-control 20k MPS field24 ===")
    out = {"status": "SKIP"}
    ckpt = ROOT / "preds/gpt2_med_4ep/fold_0.pt"
    if not ckpt.exists():
        out["status"] = "SKIP_NO_CKPT"
        report["screen2b"] = out
        return report
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception as e:
        out["status"] = f"NO_TORCH {e}"
        report["screen2b"] = out
        return report

    # Prefer verified compact cache matching gpt2_med fold_0.pt (V=1372, ntok=1401)
    cache_candidates = [
        ROOT / "cache_compact.npz",
        ROOT / "scripts/cache.npz",
        ROOT / "out/v50_final2/cache.npz",
        ROOT / "preds/gpt2_med_4ep/cache.npz",
    ]
    cache = next((p for p in cache_candidates if p.exists()), None)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"  device={device} cache={cache}")

    if cache is None:
        out["status"] = "SKIP_NO_CACHE"
        out["note"] = "cache_compact.npz / cache.npz absent; rebuild deferred"
        report["screen2b"] = out
        log("  SKIP_NO_CACHE")
        return report

    # If cache exists, run case-control scoring via simplified path
    try:
        from scripts.v49_sovereign_f0 import worker_3_gpt2med_ckpt_field24_f0 as w3
    except Exception:
        # load inline minimal
        w3 = None

    z = np.load(cache)
    toks = z["toks"]
    y_all = z["y"].astype(np.int64)
    ntr = int(z["ntr"])
    y = y_all[:ntr]
    folds = report["folds"]
    va0 = folds == 0
    y0 = y[va0]
    idx0 = np.where(va0)[0]
    # case-control: 100% positives + stratified negatives → 20k
    pos = idx0[y0 == 1]
    neg = idx0[y0 == 0]
    n_pos = len(pos)
    n_neg = min(20000 - n_pos, len(neg))
    if n_pos + n_neg < 1000:
        out["status"] = "TOO_FEW"
        report["screen2b"] = out
        return report
    rng = np.random.RandomState(42)
    neg_s = rng.choice(neg, size=n_neg, replace=False)
    rows = np.sort(np.concatenate([pos, neg_s]))
    log(f"  case-control n={len(rows)} pos={n_pos} neg={n_neg}")

    # Pace check: 200 rows
    # Build model dims from ckpt
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    wte = sd["wte.weight"]
    ntok, d = wte.shape
    T = sd["wpe.weight"].shape[0]
    V = ntok - 29  # approx from lm_medium; verify with vocab
    if "vocab" in z.files:
        V = len(z["vocab"])
        ntok_expect = V + 29
        if ntok != ntok_expect:
            log(f"  WARN ntok={ntok} vs expect {ntok_expect}")

    # Use worker3 LM if importable else skip heavy
    out["status"] = "ATTEMPT"
    try:
        # Dynamically exec score using v49 worker3 classes by path load
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "w3", ROOT / "scripts/v49_sovereign_f0/worker_3_gpt2med_ckpt_field24_f0.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        g = dict(
            toks=toks, y=y_all, vocab=z["vocab"], ntr=ntr, nte=int(z["nte"]), lab=z["lab"],
        )
        g["V"] = len(g["vocab"])
        g["END"], g["PAD"], g["LAB"], g["COL0"] = g["V"], g["V"] + 1, g["V"] + 2, g["V"] + 4
        g["NC"] = g["toks"].shape[1]
        g["BOS"] = g["COL0"] + g["NC"]
        g["NTOK"] = g["BOS"] + 1
        g["T"] = int((g["toks"] >= 0).sum((1, 2)).max()) + 1
        m = mod.LM(g["NTOK"], g["V"] + 1, g["T"]).to(device)
        m.load_state_dict(sd)
        m.eval()
        # pace 200 rows
        t_p = time.time()
        f_probe, _, dmax = mod.score_field24(
            m, g["toks"], rows[:200], 2, device, g["V"], g["LAB"], g["PAD"], g["END"], 0, g["T"], bs=16,
        )
        dt = time.time() - t_p
        eta = dt / 200 * len(rows) / 60.0
        log(f"  pace dt200={dt:.1f}s ETA={eta:.1f}min dmax={dmax:.2e}")
        if eta > 15.0:
            out["status"] = "ABORT_ETA"
            out["eta_min"] = eta
            report["screen2b"] = out
            return report
        f24, seq, dmax = mod.score_field24(
            m, g["toks"], rows, 2, device, g["V"], g["LAB"], g["PAD"], g["END"], 0, g["T"], bs=16,
        )
        y_s = y_all[rows]
        seq_mean = (seq[:, :, 1] - seq[:, :, 0]).mean(1)
        auc_seq = float(roc_auc_score(y_s, seq_mean))
        # nested LR on field24
        skf = StratifiedKFold(5, shuffle=True, random_state=7)
        oof_lr = np.zeros(len(y_s))
        for tr_i, va_i in skf.split(f24, y_s):
            lr = LogisticRegression(C=0.05, solver="newton-cholesky", max_iter=500)
            lr.fit(f24[tr_i], y_s[tr_i])
            oof_lr[va_i] = lr.predict_proba(f24[va_i])[:, 1]
        auc_lr = float(roc_auc_score(y_s, oof_lr))
        lift_e5 = (auc_lr - auc_seq) * 1e5
        out.update({
            "status": "OK", "n": len(rows), "n_pos": int(n_pos), "device": str(device),
            "auc_seq": auc_seq, "auc_field_lr": auc_lr, "lift_e5": lift_e5,
            "sum_vs_seq_max_abs": float(dmax), "eta_min": eta,
            "justify_gpu": bool(lift_e5 >= 15.0),
        })
        log(f"  seq={auc_seq:.6f} fieldLR={auc_lr:.6f} lift={lift_e5:+.2f}e-5 justify_gpu={out['justify_gpu']}")
    except Exception as e:
        out["status"] = f"FAIL {e}"
        log(f"  FAIL {e}")
    report["screen2b"] = out
    return report


def screen3_fortress(report):
    log("=== Screen3 Fortress_v50 (Platt + locked anchor, no tree residual) ===")
    y, folds = report["y"], report["folds"]
    z_mod = report["z_mod"]
    z_mod_zr = report["z_mod_zr"]
    tip = report["tip_te"]
    te_ids = report["te_ids"]

    pillars = {
        "z_modern_pub": (z_mod, report["z_mod_te"]),  # locked anchor
    }
    # sovereign pillars
    for name, oof_p, te_p in [
        ("gpt2_med_4ep", ROOT / "preds/gpt2_med_4ep", None),
        ("l7_s2026_5f", ROOT / "preds/l7_s2026_5f", None),
        ("delta1_v4", ROOT / "preds/delta1_v4_oof.npy", ROOT / "preds/delta1_v4_test.npy"),
        # fallback residual pillar if delta1_v4 absent
        ("delta_keyres", ROOT / "preds/own_p24_keyres_delta_oof.npy",
         ROOT / "preds/own_p24_keyres_delta_test.npy"),
    ]:
        if name in ("gpt2_med_4ep", "l7_s2026_5f"):
            d = oof_p
            if d.exists() and (d / "oof_0.npy").exists():
                oof = np.zeros(len(y), float)
                te_list = []
                for k in range(5):
                    a = np.load(d / f"oof_{k}.npy")
                    b = np.load(d / f"test_{k}.npy")
                    if a.ndim == 3:
                        oof[folds == k] = (a[:, :, 1] - a[:, :, 0]).mean(1)
                        te_list.append((b[:, :, 1] - b[:, :, 0]).mean(1))
                    else:
                        oof[folds == k] = a.ravel()
                        te_list.append(b.ravel())
                pillars[name] = (oof, np.mean(te_list, 0))
                log(f"  pillar {name} loaded")
        else:
            if Path(oof_p).exists() and Path(te_p).exists():
                if name == "delta_keyres" and "delta1_v4" in pillars:
                    continue
                pillars[name] = (np.load(oof_p).ravel(), np.load(te_p).ravel())
                log(f"  pillar {name} loaded")
            elif name == "delta1_v4":
                log("  pillar delta1_v4 MISSING — will try delta_keyres fallback")

    # screen1 passers
    for fam, (o, t) in report.get("screen1_arrays", {}).items():
        pillars[fam] = (o, t)
    # screen2a passers with positive vs mod
    for key, (o, t) in report.get("screen2a_arrays", {}).items():
        # only include if vs_mod positive in screen2a results
        ok = False
        for row in report.get("screen2a", []):
            if row.get("status") == "OK" and f"{row['name']}_tau{row['tau']}" == key:
                if row["vs_mod"]["mean_e5"] > 0 and row["disp"] >= 0.92:
                    ok = True
        if ok:
            pillars[key] = (o, t)

    # Platt-calibrate each pillar OOF; fit per-fold for stack
    names = list(pillars.keys())
    # ensure anchor first
    names = ["z_modern_pub"] + [n for n in names if n != "z_modern_pub"]
    log(f"  pillars={names}")

    # Build OOF design with nested Platt + LR
    X_oof = np.zeros((len(y), len(names)), float)
    scales = {}
    for j, n in enumerate(names):
        p, sc = to_prob_platt_oof(pillars[n][0], y, folds, PRIOR)
        X_oof[:, j] = logit(np.clip(p, 1e-6, 1 - 1e-6))
        scales[n] = sc

    # LM vs tree disagreement as SINGLE linear interaction column (DS patch — no depth-3 tree)
    lm_names = [n for n in names if any(k in n.lower() for k in ("gpt2", "l7", "lm", "tabpfn"))]
    tree_names = [n for n in names if any(k in n.lower() for k in ("delta", "ebm", "tabm", "xgb", "lgb"))]
    if lm_names and tree_names:
        z_lm = X_oof[:, names.index(lm_names[0])]
        z_tr = X_oof[:, names.index(tree_names[0])]
        p_anchor = expit(X_oof[:, 0])
        inter = np.tanh(np.abs(z_lm - z_tr)) * (p_anchor * (1 - p_anchor))
        inter = (inter - inter.mean()) / (inter.std() + 1e-12)
        X_oof = np.column_stack([X_oof, inter])
        names = names + ["lm_tree_disagreement"]
        log(f"  +interaction {lm_names[0]} vs {tree_names[0]}")

    # Nested LR C=0.03 with locked anchor: fit on tr folds
    oof_pred = np.zeros(len(y), float)
    te_acc = []
    # prepare test matrix similarly using full-data Platt from each tr? For HOLD: average fold models
    for k in range(5):
        tr, va = folds != k, folds == k
        # standardize on tr
        sc = StandardScaler()
        Xt = sc.fit_transform(X_oof[tr])
        Xv = sc.transform(X_oof[va])
        lr = LogisticRegression(C=0.03, solver="lbfgs", max_iter=500)
        lr.fit(Xt, y[tr])
        oof_pred[va] = lr.predict_proba(Xv)[:, 1]
        te_acc.append((sc, lr))

    # Also Ridge alpha=500 variant for interaction safety
    oof_ridge = np.zeros(len(y), float)
    for k in range(5):
        tr, va = folds != k, folds == k
        sc = StandardScaler().fit(X_oof[tr])
        rg = Ridge(alpha=500.0).fit(sc.transform(X_oof[tr]), y[tr])
        oof_ridge[va] = rg.predict(sc.transform(X_oof[va]))

    # choose better of LR vs Ridge by OOF AUC
    auc_lr = float(roc_auc_score(y, oof_pred))
    auc_rg = float(roc_auc_score(y, oof_ridge))
    use_lr = auc_lr >= auc_rg
    oof_best = oof_pred if use_lr else oof_ridge
    method = "LR_C0.03" if use_lr else "Ridge_a500"
    auc = float(roc_auc_score(y, oof_best))
    g = fold_gate(y, z_mod_zr, oof_best, folds)
    # test: refit on all with chosen method for HOLD staging
    sc_all = StandardScaler().fit(X_oof)
    # build test pillars through crude: Platt fit on all y then transform test (slight optimism — HOLD only)
    X_te = np.zeros((len(te_ids), X_oof.shape[1]), float)
    for j, n in enumerate([n for n in names if n != "lm_tree_disagreement"]):
        o, t = pillars[n]
        # map test via train Platt coefficients fit on all
        scale = scales[n]
        x = np.asarray(o, float).ravel()
        if scale == "prob":
            ztr = logit(np.clip(x, 1e-6, 1 - 1e-6))
            zte = logit(np.clip(np.asarray(t, float).ravel(), 1e-6, 1 - 1e-6))
        elif scale == "rank":
            ztr = logit(np.clip(U(x), 1e-6, 1 - 1e-6))
            zte = logit(np.clip(U(t), 1e-6, 1 - 1e-6))
        else:
            ztr, zte = x, np.asarray(t, float).ravel()
        lr_p = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
        lr_p.fit(ztr.reshape(-1, 1), y)
        pt = lr_p.predict_proba(zte.reshape(-1, 1))[:, 1]
        X_te[:, j] = logit(np.clip(pt, 1e-6, 1 - 1e-6))
    if "lm_tree_disagreement" in names:
        # rebuild interaction on test using same pillar indices
        z_lm = X_te[:, names.index(lm_names[0])]
        z_tr = X_te[:, names.index(tree_names[0])]
        p_a = expit(X_te[:, 0])
        inter = np.tanh(np.abs(z_lm - z_tr)) * (p_a * (1 - p_a))
        inter = (inter - inter.mean()) / (inter.std() + 1e-12)
        X_te[:, names.index("lm_tree_disagreement")] = inter

    if use_lr:
        lr_f = LogisticRegression(C=0.03, solver="lbfgs", max_iter=500)
        lr_f.fit(sc_all.transform(X_oof), y)
        te_pred = lr_f.predict_proba(sc_all.transform(X_te))[:, 1]
    else:
        rg_f = Ridge(alpha=500.0).fit(sc_all.transform(X_oof), y)
        te_pred = rg_f.predict(sc_all.transform(X_te))

    disp, ks = hygiene(oof_best, te_pred)
    nz = ~report["zall_te"]
    rho = float(spearmanr(U(tip)[nz], U(te_pred)[nz]).correlation)
    staged = False
    hold_path = OUT / "Fortress_v50_HOLD.csv"
    if g["mean_e5"] * 1e-5 >= GATE and g["pos"] >= 4 and 0.92 <= disp <= 1.08 and ks < 0.015:
        # unique monotone export
        order = np.lexsort((te_ids, te_pred))
        out = np.empty(len(te_pred))
        out[order] = (np.arange(len(te_pred)) + 0.5) / len(te_pred)
        pd.DataFrame({"id": te_ids, "is_fraud": out}).to_csv(hold_path, index=False)
        staged = True
        log(f"  STAGED {hold_path} NO_SUBMIT")
    else:
        log(f"  NOT STAGED Δ={g['mean_e5']:+.2f}e-5 pos={g['pos']}/5 disp={disp:.4f}")

    report["screen3"] = {
        "method": method,
        "pillars": names,
        "scales": scales,
        "oof_auc": auc,
        "base_auc": float(roc_auc_score(y, z_mod_zr)),
        "gate": g,
        "disp_raw": disp,
        "KS_raw": ks,
        "one_minus_rho_nz_vs_pick1": float(1 - rho),
        "staged_HOLD": staged,
        "hold_path": str(hold_path) if staged else None,
        "NO_SUBMIT": True,
    }
    return report


def main():
    log("V50 Step B START NO_SUBMIT=$0")
    tr = pd.read_csv(ROOT / "data/train.csv")
    te = pd.read_csv(ROOT / "data/test.csv")
    y = tr["is_fraud"].to_numpy(int)
    folds = folds42(y)
    z_mod = np.load(ROOT / "out/v42_1_modern/z_modern_pub_oof.npy").ravel()
    z_mod_te = np.load(ROOT / "out/v42_1_modern/z_modern_pub_test.npy").ravel()
    zall_tr, zall_te = get_zones(tr), get_zones(te)
    z_mod_zr = Zr(z_mod, zall_tr)
    z_sov_p = ROOT / "preds/v47_sovereign/z_sovereign_v0_oof.npy"
    z_sov = np.load(z_sov_p).ravel() if z_sov_p.exists() else z_mod_zr
    tip_p = ROOT / "submissions/tip_combine_2026-11-29/sub1_areeb95794_pct100.csv"
    tip = pd.read_csv(tip_p)["is_fraud"].to_numpy(float)
    report = {
        "NO_SUBMIT": True,
        "y": y,
        "folds": folds,
        "z_mod": z_mod,
        "z_mod_te": z_mod_te,
        "z_mod_zr": z_mod_zr,
        "z_sov": z_sov,
        "zall_te": zall_te,
        "tip_te": tip,
        "te_ids": te["id"].to_numpy(),
        "base_auc_mod_zr": float(roc_auc_score(y, z_mod_zr)),
        "base_auc_sov": float(roc_auc_score(y, z_sov)),
    }
    log(f"base z_modern+Zr={report['base_auc_mod_zr']:.6f} z_sov={report['base_auc_sov']:.6f}")
    report = screen1_harvest(report)
    report = screen2a_logsumexp(report)
    report = screen2b_mps_field24(report)
    report = screen3_fortress(report)

    # serialize without arrays
    slim = {k: v for k, v in report.items() if k not in (
        "y", "folds", "z_mod", "z_mod_te", "z_mod_zr", "z_sov", "zall_te", "tip_te", "te_ids",
        "screen1_arrays", "screen2a_arrays",
    )}
    (LOG / "V50_SCORECARD.json").write_text(json.dumps(slim, indent=2, default=str))
    log("WROTE V50_SCORECARD.json")
    print("HARD_STOP NO_SUBMIT")


if __name__ == "__main__":
    main()
