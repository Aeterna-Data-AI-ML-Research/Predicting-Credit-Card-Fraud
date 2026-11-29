#!/usr/bin/env python3
"""V45 Day 3 — R3 subtype mixture + R4 orig20k domain prior + R6 conditional MoE.

NO_SUBMIT unless KEEP (+5e-5, ≥4/5). Writes logs/v45/V45_DAY3_*.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
SSD = Path("/tmp/s6e11_v39_ssd")
DATA = ROOT / "data" if (ROOT / "data/train.csv").exists() else SSD / "data"
ORIG_CANDS = [
    DATA / "orig20k.csv",
    SSD / "data/orig20k.csv",
    ROOT / "external/v37_twin_check/orig20k_uditjain.csv",
]
MOD = ROOT / "out/v42_1_modern"
OUT2 = ROOT / "out/v45_day2"
OUT = ROOT / "out/v45_day3"
LOGD = ROOT / "logs/v45"
OUT.mkdir(parents=True, exist_ok=True)
LOGD.mkdir(parents=True, exist_ok=True)

T0 = time.time()
KEEP_E5, KEEP_POS = 5.0, 4
FLAGS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
CONT = [
    "amount_usd", "hours_since_last_txn", "distance_from_home_km",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
]


def log(m: str) -> None:
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def get_zones(df: pd.DataFrame) -> np.ndarray:
    clean = (df["cvv_retry_count"].to_numpy() == 0) & (df["prior_disputes"].to_numpy() == 0)
    for f in FLAGS:
        clean &= df[f].to_numpy().astype(int) == 0
    risk, vel = df["merchant_risk_score"].to_numpy(), df["velocity_score"].to_numpy()
    return (
        (risk < 13.1)
        | ((vel <= 4.1) & (risk <= 20.0))
        | (clean & (((vel <= 4.1) & (risk <= 33.8)) | ((vel <= 6.0) & (risk <= 25.0))))
    )


def Zr(scores, zones):
    r = U(scores).copy()
    r[zones] -= 2.0
    return U(r)


def unit(v):
    v = np.asarray(v, float).ravel()
    return (v - v.mean()) / (v.std() + 1e-12)


def oof_delta(y, base, cand, folds):
    d = []
    for k in range(5):
        m = folds == k
        d.append((roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m])) * 1e5)
    d = np.asarray(d, float)
    return {
        "mean_e5": float(d.mean()),
        "pos": int((d > 0).sum()),
        "folds": d.tolist(),
        "t25": float(d.mean() / (d.std(ddof=1) / np.sqrt(5) + 1e-12)) if d.std() > 0 else 0.0,
    }


def is_keep(g):
    return g["mean_e5"] >= KEEP_E5 and g["pos"] >= KEEP_POS


def cont_matrix(df):
    return df[CONT].to_numpy(np.float64)


def platt_zcal(y, z, folds):
    z_cal = np.zeros(len(y))
    p_cal = np.zeros(len(y))
    for k in range(5):
        trm, va = folds != k, folds == k
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(z[trm].reshape(-1, 1), y[trm])
        p_cal[va] = lr.predict_proba(z[va].reshape(-1, 1))[:, 1]
        z_cal[va] = logit(np.clip(p_cal[va], 1e-7, 1 - 1e-7))
    return p_cal, z_cal


def gate_logit(y, base_zr, z_cal, h, zall, folds, name):
    hs = np.zeros_like(h)
    for k in range(5):
        m = folds == k
        hs[m] = unit(h[m])
    best = {"mean_e5": -1e9}
    for lam in (0.01, 0.02, 0.05, 0.08, 0.12, 0.20, 0.35):
        for sgn in (1.0, -1.0):
            cand = Zr(expit(z_cal + sgn * lam * hs), zall)
            g = oof_delta(y, base_zr, cand, folds)
            if g["mean_e5"] > best["mean_e5"]:
                best = {**g, "lam": lam, "sign": sgn}
    best["name"] = name
    best["KEEP"] = is_keep(best)
    log(f"gate {name}: Δe5={best['mean_e5']:.2f} pos={best['pos']} lam={best['lam']} KEEP={best['KEEP']}")
    return best


# ── R3 subtype mixture LLR ───────────────────────────────────
def subtype_mixture_llr(X, y, folds, Xte, Ks=(2, 3, 4)):
    """Fit GMM on fraud / legit in each fold; score log p1_mix - log p0_mix."""
    best_oof = None
    best_te = None
    best_meta = None
    best_auc = -1
    for K in Ks:
        oof = np.zeros(len(y))
        te = np.zeros(len(Xte))
        for k in range(5):
            trm, va = folds != k, folds == k
            sc = StandardScaler().fit(X[trm])
            Ztr, Zva, Zte = sc.transform(X[trm]), sc.transform(X[va]), sc.transform(Xte)
            ytr = y[trm]
            # fraud mixture
            g1 = GaussianMixture(n_components=K, covariance_type="diag", random_state=42 + k, max_iter=200, reg_covar=1e-4)
            g0 = GaussianMixture(n_components=min(K + 1, 6), covariance_type="diag", random_state=42 + k, max_iter=200, reg_covar=1e-4)
            if (ytr == 1).sum() < K * 5:
                continue
            g1.fit(Ztr[ytr == 1])
            g0.fit(Ztr[ytr == 0])
            oof[va] = g1.score_samples(Zva) - g0.score_samples(Zva)
            te += (g1.score_samples(Zte) - g0.score_samples(Zte)) / 5
            log(f"  subtype K={K} fold{k} done")
        auc = float(roc_auc_score(y, oof))
        log(f"  subtype K={K} standalone AUC={auc:.6f}")
        if auc > best_auc:
            best_auc, best_oof, best_te, best_meta = auc, oof, te, {"K": K, "auc": auc}
    return best_oof, best_te, best_meta


# ── R4 domain prior from orig20k ─────────────────────────────
def domain_prior_llr(tr, te, y, folds, orig):
    """Train-fold: LLR from orig fraud/legit histograms on CONT+FLAGS; apply to competition rows.
    Also learn α via nested blend weight on validation.
    """
    cols = CONT + ["cvv_retry_count", "prior_disputes"] + FLAGS
    # align columns
    missing = [c for c in cols if c not in orig.columns]
    if missing:
        log(f"orig missing {missing} — dropping")
        cols = [c for c in cols if c in orig.columns]
    yo = orig["is_fraud"].to_numpy(int) if "is_fraud" in orig.columns else None
    assert yo is not None

    oof = np.zeros(len(y))
    te_s = np.zeros(len(te))
    alphas = []
    for k in range(5):
        trm, va = folds != k, folds == k
        # build LLR from ORIGINAL data only (domain prior), not competition labels
        llr_va = np.zeros(va.sum())
        llr_te = np.zeros(len(te))
        for c in cols:
            xo = orig[c]
            if c in FLAGS or c in ("cvv_retry_count", "prior_disputes"):
                cats = pd.Categorical(
                    pd.concat([xo.astype(str), tr.loc[va, c].astype(str), te[c].astype(str)])
                )
                codes = cats.codes
                no = len(xo)
                nva = va.sum()
                co, cva, cte = codes[:no], codes[no : no + nva], codes[no + nva :]
                vmax = int(codes.max()) + 1
                c1 = np.bincount(co[yo == 1], minlength=vmax).astype(float) + 0.5
                c0 = np.bincount(co[yo == 0], minlength=vmax).astype(float) + 0.5
                c1 /= c1.sum()
                c0 /= c0.sum()
                lr = np.log(c1 / c0)
                llr_va += lr[cva]
                llr_te += lr[cte]
            else:
                edges = np.unique(np.quantile(xo.to_numpy(float), np.linspace(0, 1, 17)))
                if len(edges) < 3:
                    continue
                bo = np.clip(np.digitize(xo.to_numpy(float), edges[1:-1]), 0, len(edges) - 2)
                bva = np.clip(np.digitize(tr.loc[va, c].to_numpy(float), edges[1:-1]), 0, len(edges) - 2)
                bte = np.clip(np.digitize(te[c].to_numpy(float), edges[1:-1]), 0, len(edges) - 2)
                nb = int(max(bo.max(), bva.max(), bte.max()) + 1)
                c1 = np.bincount(bo[yo == 1], minlength=nb).astype(float) + 0.5
                c0 = np.bincount(bo[yo == 0], minlength=nb).astype(float) + 0.5
                c1 /= c1.sum()
                c0 /= c0.sum()
                lr = np.log(c1 / c0)
                llr_va += lr[bva]
                llr_te += lr[bte]
        oof[va] = llr_va
        te_s += llr_te / 5
        # learn α on fold: blend z_cal with domain on va via 1D grid using train? use va for report only — for OOF α pick on train proxy
        # nested α: fit on a split of train fold
        alphas.append(0.25)  # fixed conservative; gated externally
        log(f"  domain fold{k} done")
    return oof, te_s, {"alpha_default": 0.25, "orig_n": len(orig), "orig_fraud": int(yo.sum())}


# ── R6 conditional MoE ───────────────────────────────────────
def conditional_moe(y, z, folds, zall, experts: dict):
    """experts: name -> oof residual. Gate by base-score tercile + low_vel flag.
    Within each regime, pick weight via nested Ridge on [z_cal, expert].
    """
    # Build regime ids
    # regimes: 0 low score, 1 mid, 2 high; plus low_vel overlay handled as extra expert weight
    oof = np.zeros(len(y))
    # For simplicity: per fold, fit regime-specific blend weights on train
    expert_names = list(experts.keys())
    E = np.column_stack([unit(experts[n]) for n in expert_names])
    te_weights_accum = []  # not building test here fully — return oof blend residual

    for k in range(5):
        trm, va = folds != k, folds == k
        # terciles from train scores
        q1, q2 = np.quantile(z[trm], [1 / 3, 2 / 3])
        def regime(arr):
            r = np.zeros(len(arr), int)
            r[arr >= q1] = 1
            r[arr >= q2] = 2
            return r

        rtr, rva = regime(z[trm]), regime(z[va])
        # for each regime fit: y ~ σ(a*z + b·experts)
        pred_va = np.zeros(va.sum())
        for r in (0, 1, 2):
            mtr = trm & (regime(z) == r)
            mva_local = rva == r
            if mtr.sum() < 500 or mva_local.sum() == 0:
                # fallback: z only
                pred_va[mva_local] = z[va][mva_local]
                continue
            Xtr = np.column_stack([z[mtr], E[mtr]])
            Xva = np.column_stack([z[va][mva_local], E[va][mva_local]])
            lr = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500)
            lr.fit(Xtr, y[mtr])
            pred_va[mva_local] = lr.predict_proba(Xva)[:, 1]
        oof[va] = pred_va
        log(f"  MoE fold{k} done")
    return oof, expert_names


def main():
    log("=== V45 Day3 subtype / domain / MoE ===")
    report = {"NO_SUBMIT": True, "KEEP_E5": KEEP_E5}

    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    y = tr["is_fraud"].to_numpy(int)
    z = np.load(MOD / "z_modern_pub_oof.npy").ravel()
    z_te_score = np.load(MOD / "z_modern_pub_test.npy").ravel()
    zall = get_zones(tr)
    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k

    base_zr = Zr(U(z), zall)
    p_cal, z_cal = platt_zcal(y, z, folds)
    log(f"base AUC={roc_auc_score(y, base_zr):.6f}")

    X = cont_matrix(tr)
    Xte = cont_matrix(te)

    # R3
    log("R3 subtype mixture…")
    r3_o, r3_t, r3_meta = subtype_mixture_llr(X, y, folds, Xte, Ks=(2, 3, 4))
    np.save(OUT / "r3_subtype_oof.npy", r3_o)
    np.save(OUT / "r3_subtype_test.npy", r3_t)
    g_r3 = gate_logit(y, base_zr, z_cal, r3_o, zall, folds, "R3_subtype")
    report["R3"] = {"meta": r3_meta, "gate": g_r3}

    # R4
    orig_path = next(p for p in ORIG_CANDS if p.exists())
    orig = pd.read_csv(orig_path)
    log(f"R4 domain prior from {orig_path} n={len(orig)}")
    r4_o, r4_t, r4_meta = domain_prior_llr(tr, te, y, folds, orig)
    np.save(OUT / "r4_domain_oof.npy", r4_o)
    np.save(OUT / "r4_domain_test.npy", r4_t)
    g_r4 = gate_logit(y, base_zr, z_cal, r4_o, zall, folds, "R4_domain")
    # also α-blend: z_cal + α * unit(domain) already covered by gate_logit
    report["R4"] = {"meta": r4_meta, "gate": g_r4, "orig_path": str(orig_path)}

    # R6 MoE using day2 residuals + r3/r4
    log("R6 conditional MoE…")
    experts = {}
    for name, path in [
        ("hpr", OUT2 / "r2_hpr_oof.npy"),
        ("r1e", OUT2 / "r1e_ulsif_proxy_oof.npy"),
        ("r8", OUT2 / "r8_copula_oof.npy"),
    ]:
        if path.exists():
            experts[name] = np.load(path)
    experts["r3"] = r3_o
    experts["r4"] = r4_o
    moe_o, enames = conditional_moe(y, z, folds, zall, experts)
    np.save(OUT / "r6_moe_oof.npy", moe_o)
    # gate MoE prediction vs base (MoE already outputs probability-like)
    g_moe = oof_delta(y, base_zr, Zr(moe_o, zall), folds)
    g_moe["name"] = "R6_MoE"
    g_moe["KEEP"] = is_keep(g_moe)
    log(f"gate R6_MoE: Δe5={g_moe['mean_e5']:.2f} pos={g_moe['pos']} KEEP={g_moe['KEEP']}")
    report["R6"] = {"experts": enames, "gate": g_moe}

    # Also gate MoE as residual on z_cal
    g_moe_resid = gate_logit(y, base_zr, z_cal, moe_o, zall, folds, "R6_MoE_as_resid")
    report["R6_resid"] = g_moe_resid

    gates = [g_r3, g_r4, g_moe, g_moe_resid]
    report["any_KEEP"] = any(g.get("KEEP") for g in gates)
    report["submitted"] = False
    report["reason"] = "no KEEP" if not report["any_KEEP"] else "KEEP — await explicit fire policy"

    (LOGD / "V45_DAY3_RESULT.json").write_text(json.dumps(report, indent=2, default=float))

    md = ["# V45 Day 3 Status\n\n"]
    md.append("**NO_SUBMIT=True · 0 pods · tip frozen 0.95726**\n\n")
    md.append("| arm | Δe5 | pos/5 | KEEP |\n|---|---:|---:|---|\n")
    for g in gates:
        md.append(f"| {g['name']} | {g['mean_e5']:.2f} | {g['pos']} | {g.get('KEEP')} |\n")
    md.append(f"\nR3 meta: `{r3_meta}`\n")
    md.append(f"R4 orig: `{orig_path}` n={r4_meta['orig_n']} frauds={r4_meta['orig_fraud']}\n")
    md.append(f"\n**any_KEEP={report['any_KEEP']} · submitted={report['submitted']}**\n")
    (LOGD / "V45_DAY3_STATUS.md").write_text("".join(md))
    log(f"Day3 done any_KEEP={report['any_KEEP']}")
    print(json.dumps({g["name"]: g["mean_e5"] for g in gates} | {"KEEP": report["any_KEEP"]}, indent=2))


if __name__ == "__main__":
    main()
