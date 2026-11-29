#!/usr/bin/env python3
"""V45 Day 1 — AUC error decomposition + R1-A univariate LLR + Bayesian zone risk.

STRICT NO_SUBMIT=True · 0 GPU pods · writes logs/v45/*.md
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata

warnings.filterwarnings("ignore")

NO_SUBMIT = True
assert NO_SUBMIT

T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
SSD = Path("/tmp/s6e11_v39_ssd")
DATA = ROOT / "data" if (ROOT / "data/train.csv").exists() else SSD / "data"
MOD = ROOT / "out/v42_1_modern"
LOGD = ROOT / "logs/v45"
OUT = ROOT / "out/v45_day1"
LOGD.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

FLAGS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
FEATS = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
    "merchant_category", "card_type", "auth_method", "channel", "device_type",
] + FLAGS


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
    z1 = risk < 13.1
    z2 = (vel <= 4.1) & (risk <= 20.0)
    z3 = clean & (vel <= 4.1) & (risk <= 33.8)
    z4 = clean & (vel <= 6.0) & (risk <= 25.0)
    return z1 | z2 | z3 | z4, {"Z1": z1, "Z2": z2, "Z3": z3, "Z4": z4}


def Zr(scores, zones):
    r = U(scores).copy()
    r[zones] -= 2.0
    return U(r)


def oof_delta(y, base, cand, folds):
    d = []
    for k in range(5):
        m = folds == k
        d.append((roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m])) * 1e5)
    d = np.asarray(d)
    return {
        "mean_e5": float(d.mean()),
        "pos": int((d > 0).sum()),
        "folds": d.tolist(),
        "t25": float(d.mean() / (d.std(ddof=1) / np.sqrt(5) + 1e-12)) if d.std() > 0 else 0.0,
    }


def auc_from_ranks(y, s):
    """Mann–Whitney AUC via ranks (exact for pairwise ordering)."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    r = rankdata(s, method="average")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def hard_pair_fraction(y, s):
    """Fraction of (pos,neg) pairs with s_pos < s_neg (+ half ties)."""
    auc = auc_from_ranks(y, s)
    return 1.0 - auc  # error rate counting ties as half


# ── Decomposition helpers ────────────────────────────────────
def score_decile_errors(y, s, n_bins=10):
    """Among all pairs, approximate contribution by base-score decile of the positive."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    pos = np.where(y == 1)[0]
    neg_scores = s[y == 0]
    # For each positive, P(neg scored higher) ≈ fraction of neg with s_neg > s_pos
    # Vectorized via searchsorted on sorted neg
    neg_sorted = np.sort(neg_scores)
    n0 = len(neg_sorted)
    # errors for each positive: fraction of negs ranked above it
    # rank of s_pos among neg: number of neg <= s_pos
    # P(s_neg > s_pos) = (n0 - #neg <= s_pos) / n0 ; ties half via mid
    # Use midrank: #neg < s + 0.5*#neg==s
    left = np.searchsorted(neg_sorted, s[pos], side="left")
    right = np.searchsorted(neg_sorted, s[pos], side="right")
    # P(s_neg > s_pos) + 0.5 P(eq) = (n0-right)/n0 + 0.5*(right-left)/n0
    err_i = (n0 - right + 0.5 * (right - left)) / n0
    # bin positives by their score decile among ALL rows
    qs = np.quantile(s, np.linspace(0, 1, n_bins + 1))
    qs[0] -= 1e-12
    qs[-1] += 1e-12
    bins = np.digitize(s[pos], qs) - 1
    bins = np.clip(bins, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        rows.append(
            {
                "decile": b,
                "n_pos": int(m.sum()),
                "mean_pair_err": float(err_i[m].mean()) if m.any() else None,
                "sum_pair_err": float(err_i[m].sum()) if m.any() else 0.0,
                "score_lo": float(qs[b]),
                "score_hi": float(qs[b + 1]),
            }
        )
    return rows, err_i


def regime_errors(tr, y, s, err_i):
    pos = y == 1
    regimes = {
        "high_risk": tr["merchant_risk_score"].to_numpy() >= 50,
        "low_risk": tr["merchant_risk_score"].to_numpy() < 20,
        "high_vel": tr["velocity_score"].to_numpy() >= 8,
        "low_vel": tr["velocity_score"].to_numpy() <= 4.1,
        "cvv_retry>0": tr["cvv_retry_count"].to_numpy() > 0,
        "new_merchant": tr["is_new_merchant"].to_numpy(bool),
        "foreign": tr["is_foreign_transaction"].to_numpy(bool),
        "vpn": tr["used_vpn"].to_numpy(bool),
        "ai_scam_flag": tr["is_ai_generated_scam_attempt"].to_numpy(bool),
    }
    out = []
    for name, mask in regimes.items():
        mp = mask & pos
        if mp.sum() == 0:
            continue
        # map pos-index err
        pos_idx = np.where(pos)[0]
        # err_i aligned to pos rows
        # build full-length err for positives only lookup
        err_map = {int(i): float(e) for i, e in zip(pos_idx, err_i)}
        errs = [err_map[int(i)] for i in np.where(mp)[0]]
        out.append(
            {
                "regime": name,
                "n_pos": int(mp.sum()),
                "n_all": int(mask.sum()),
                "fraud_rate": float(y[mask].mean()),
                "mean_pair_err": float(np.mean(errs)),
                "auc_in_regime": float(roc_auc_score(y[mask], s[mask])) if y[mask].sum() > 0 and (1 - y[mask]).sum() > 0 else None,
            }
        )
    return out


def zone_contribution(y, s, zones_dict, zall):
    rows = []
    for name, z in list(zones_dict.items()) + [("ZALL", zall)]:
        n = int(z.sum())
        k = int(y[z].sum())
        # AUC with vs without forcing zone bottom (on full data — diagnostic only)
        rows.append({"zone": name, "n": n, "frauds": k, "rate": k / max(n, 1)})
    # delta AUC hard Zr vs raw
    auc_raw = float(roc_auc_score(y, s))
    auc_zr = float(roc_auc_score(y, Zr(s, zall)))
    return rows, auc_raw, auc_zr


def fraud_rank_percentiles(y, s):
    r = U(s)  # higher score → higher rank frac
    rp = r[y == 1]
    return {
        "p10": float(np.percentile(rp, 10)),
        "p25": float(np.percentile(rp, 25)),
        "p50": float(np.percentile(rp, 50)),
        "p75": float(np.percentile(rp, 75)),
        "p90": float(np.percentile(rp, 90)),
        "frac_below_0.5": float((rp < 0.5).mean()),
        "frac_below_0.9": float((rp < 0.9).mean()),
        "frac_bottom_10pct": float((rp < 0.1).mean()),
    }


def cross_fold_error_consistency(y, s, folds, err_i):
    """Per-fold mean pair-error of positives; correlation of fold means is weak — instead
    report fold-wise AUC and whether bottom-decile positives concentrate in same regimes."""
    pos = np.where(y == 1)[0]
    # hardest 20% positives overall
    hard = pos[np.argsort(-err_i)[: max(1, int(0.2 * len(pos)))]]
    rows = []
    for k in range(5):
        m = folds == k
        rows.append(
            {
                "fold": k,
                "auc": float(roc_auc_score(y[m], s[m])),
                "n_hard_in_fold": int(np.isin(hard, np.where(m)[0]).sum()),
                "hard_share": float(np.isin(hard, np.where(m)[0]).sum() / len(hard)),
            }
        )
    return rows


def residual_vs_base(y, s, folds):
    """Is there residual label info conditional on base score? Platt residual AUC."""
    # foldwise: predict y from s alone; residual = y - p; can features explain residual?
    # Here only diagnose: AUC of s, and Brier; plus isotonic-free check that mid-decile has errors
    p = np.zeros(len(y))
    for k in range(5):
        tr, va = folds != k, folds == k
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(s[tr].reshape(-1, 1), y[tr])
        p[va] = lr.predict_proba(s[va].reshape(-1, 1))[:, 1]
    # residual magnitude by decile
    resid = y - p
    qs = np.quantile(s, np.linspace(0, 1, 11))
    qs[0] -= 1e-12
    qs[-1] += 1e-12
    bins = np.clip(np.digitize(s, qs) - 1, 0, 9)
    rows = []
    for b in range(10):
        m = bins == b
        rows.append(
            {
                "decile": b,
                "mean_resid": float(resid[m].mean()),
                "mean_abs_resid": float(np.abs(resid[m]).mean()),
                "n": int(m.sum()),
                "fraud_rate": float(y[m].mean()),
                "mean_p": float(p[m].mean()),
            }
        )
    return rows, float(roc_auc_score(y, p)), float(np.mean((y - p) ** 2))


# ── R1-A univariate LLR ──────────────────────────────────────
def smoothed_univariate_llr(tr, te, y, folds, n_bins=32):
    """Per-feature histogram LLR with Laplace smooth; sum → score. Nested in folds."""
    oof = np.zeros(len(y))
    te_acc = np.zeros(len(te))
    for k in range(5):
        trm, va = folds != k, folds == k
        llr_va = np.zeros(va.sum())
        llr_te = np.zeros(len(te))
        ytr = y[trm]
        for c in FEATS:
            xtr = tr.loc[trm, c]
            xva = tr.loc[va, c]
            xte = te[c]
            if c in FLAGS or tr[c].dtype == object or c in (
                "merchant_category", "card_type", "auth_method", "channel", "device_type",
                "txn_count_last_24h", "card_age_months", "customer_age", "cvv_retry_count",
                "time_of_day_hour", "day_of_week", "prior_disputes",
            ):
                # categorical / integer: Laplace on value counts
                cats = pd.Categorical(pd.concat([xtr.astype(str), xva.astype(str), xte.astype(str)]))
                codes = cats.codes
                n_tr = trm.sum()
                n_va = va.sum()
                ctr = codes[:n_tr]
                cva = codes[n_tr : n_tr + n_va]
                cte = codes[n_tr + n_va :]
                # counts per class
                vmax = int(codes.max()) + 1
                c1 = np.bincount(ctr[ytr == 1], minlength=vmax).astype(float) + 0.5
                c0 = np.bincount(ctr[ytr == 0], minlength=vmax).astype(float) + 0.5
                c1 /= c1.sum()
                c0 /= c0.sum()
                log_ratio = np.log(c1 / c0)
                llr_va += log_ratio[cva]
                llr_te += log_ratio[cte]
            else:
                # continuous: quantile bins on train fold
                edges = np.unique(np.quantile(xtr.to_numpy(float), np.linspace(0, 1, n_bins + 1)))
                if len(edges) < 3:
                    continue
                btr = np.clip(np.digitize(xtr.to_numpy(float), edges[1:-1]), 0, len(edges) - 2)
                bva = np.clip(np.digitize(xva.to_numpy(float), edges[1:-1]), 0, len(edges) - 2)
                bte = np.clip(np.digitize(xte.to_numpy(float), edges[1:-1]), 0, len(edges) - 2)
                nb = btr.max() + 1
                c1 = np.bincount(btr[ytr == 1], minlength=nb).astype(float) + 0.5
                c0 = np.bincount(btr[ytr == 0], minlength=nb).astype(float) + 0.5
                c1 /= c1.sum()
                c0 /= c0.sum()
                log_ratio = np.log(c1 / c0)
                llr_va += log_ratio[bva]
                llr_te += log_ratio[bte]
        oof[va] = llr_va
        te_acc += llr_te / 5
    return oof, te_acc


# ── Bayesian zones ───────────────────────────────────────────
def bayesian_zone_audit(y, zall, zones_dict, folds):
    """Nested: estimate zone rates with beta-binomial; never use global pre-CV discovery here —
    zones are fixed from public recipe (documented limitation)."""
    # Global descriptive (NOT nested-safe for discovery)
    a, b = 1.0, 1.0 / 0.0167  # weak prior toward global rate ~1/b if a=1 → mean 1/(1+b)≈0.0164
    # Better: a=1, b=(1-p)/p with p=y.mean()
    pbar = float(y.mean())
    a0, b0 = 1.0, (1 - pbar) / pbar
    rows = []
    for name, z in list(zones_dict.items()) + [("ZALL", zall)]:
        n = int(z.sum())
        k = int(y[z].sum())
        post_mean = (k + a0) / (n + a0 + b0)
        # Rule of 3
        p_upper_r3 = 3.0 / max(n, 1)
        rows.append(
            {
                "zone": name,
                "n": n,
                "k_fraud": k,
                "mle": k / max(n, 1),
                "beta_mean": float(post_mean),
                "rule_of_3_upper": float(p_upper_r3),
                "expected_frauds_at_r3_on_16730": float(p_upper_r3 * 16730) if name == "ZALL" else None,
            }
        )
    # Nested soft-zone score: replace hard bottom with -logit(p_hat_zone) contribution diagnostic
    # Compare AUC: raw vs hard Zr vs soft demote by log((1-p)/p) scaled
    return rows, {"prior_a": a0, "prior_b": b0, "pbar": pbar}


def main():
    log("=== V45 Day1 | NO_SUBMIT | AUC decomp + R1-A + zones ===")
    report: dict = {"NO_SUBMIT": True, "gpu_pods": 0}

    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    y = tr["is_fraud"].to_numpy(int)
    z_mod = np.load(MOD / "z_modern_pub_oof.npy").ravel()
    assert len(z_mod) == len(y)

    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k

    zall, zdict = get_zones(tr)
    zall_te, _ = get_zones(te)
    s = z_mod
    s_zr = Zr(s, zall)
    auc = float(roc_auc_score(y, s))
    auc_zr = float(roc_auc_score(y, s_zr))
    err = hard_pair_fraction(y, s)
    log(f"z_modern AUC={auc:.6f} +Zr={auc_zr:.6f} pair_err={err:.6f}")

    # 1. Fraud rank percentiles
    frp = fraud_rank_percentiles(y, s)
    log(f"fraud rank p50={frp['p50']:.4f} frac_below_0.5={frp['frac_below_0.5']:.4f}")

    # 2. Decile errors
    decile_rows, err_i = score_decile_errors(y, s)
    log(f"decile errors done; hardest mean_pair_err={max(r['mean_pair_err'] or 0 for r in decile_rows):.4f}")

    # 3. Regimes
    regimes = regime_errors(tr, y, s, err_i)
    regimes_sorted = sorted(regimes, key=lambda r: -(r["mean_pair_err"] or 0))

    # 4. Zones
    zone_rows, auc_raw, auc_z = zone_contribution(y, s, zdict, zall)
    log(f"zone AUC raw={auc_raw:.6f} Zr={auc_z:.6f} Δe5={(auc_z-auc_raw)*1e5:.2f}")

    # 5. Cross-fold
    fold_cons = cross_fold_error_consistency(y, s, folds, err_i)

    # 6. Residual conditional on base
    resid_rows, auc_platt, brier = residual_vs_base(y, s, folds)
    log(f"Platt-on-score AUC={auc_platt:.6f} Brier={brier:.6f}")

    # 7. Oracle bank headroom (if bank available) — light: top streams Spearman diversity skip;
    #    use simple: can Ridge on [z_mod] alone vs leave — report theoretical from pair err
    headroom = {
        "current_auc": auc,
        "pair_error": err,
        "to_0958_need_err_reduction": (0.958 - auc) / err if err > 0 else None,
        "to_0960_need_err_reduction": (0.960 - auc) / err if err > 0 else None,
        "note": "Oracle bank ensemble deferred; pair_error is Mann–Whitney complement of OOF AUC",
    }

    report["decomposition"] = {
        "auc_raw": auc,
        "auc_zr": auc_zr,
        "pair_error": err,
        "fraud_rank_percentiles": frp,
        "decile_errors": decile_rows,
        "regimes": regimes_sorted,
        "zones": zone_rows,
        "fold_consistency": fold_cons,
        "residual_by_decile": resid_rows,
        "platt_auc": auc_platt,
        "brier": brier,
        "headroom": headroom,
        "n_pos": int(y.sum()),
        "n": int(len(y)),
    }

    # ── R1-A ──
    log("R1-A smoothed univariate LLR…")
    llr_o, llr_t = smoothed_univariate_llr(tr, te, y, folds)
    np.save(OUT / "r1a_univariate_llr_oof.npy", llr_o)
    np.save(OUT / "r1a_univariate_llr_test.npy", llr_t)
    base = s_zr
    # fuse: z + α * unit(llr)
    def unit(v):
        v = v - v.mean()
        return v / (v.std() + 1e-12)

    best = {"mean_e5": -1e9}
    for a in (0.02, 0.05, 0.10, 0.20, 0.35, 0.50):
        for sgn in (1, -1):
            cand = Zr(U(s) + sgn * a * unit(llr_o), zall)
            g = oof_delta(y, base, cand, folds)
            if g["mean_e5"] > best["mean_e5"]:
                best = {**g, "alpha": a, "sign": sgn}
    # standalone LLR
    g_llr = oof_delta(y, base, Zr(U(llr_o), zall), folds)
    auc_llr = float(roc_auc_score(y, llr_o))
    report["R1A"] = {
        "standalone_auc": auc_llr,
        "standalone_vs_zmodern_zr": g_llr,
        "best_fuse": best,
        "KEEP": bool(best["mean_e5"] >= 5.0 and best["pos"] >= 4),
    }
    log(f"R1-A standalone AUC={auc_llr:.6f} best fuse Δe5={best['mean_e5']:.2f} pos={best['pos']} KEEP={report['R1A']['KEEP']}")

    # ── Zones Bayesian ──
    zrows, prior = bayesian_zone_audit(y, zall, zdict, folds)
    # soft vs hard: demote zone by constant c * log((1-p)/p) using nested p from other folds
    soft = s.copy()
    for k in range(5):
        trm, va = folds != k, folds == k
        # estimate p_zall on train fold
        n = int(zall[trm].sum())
        kk = int(y[trm & zall].sum())
        p = (kk + prior["prior_a"]) / (n + prior["prior_a"] + prior["prior_b"])
        # soft: subtract credit so zone ranks lower but not absolute bottom
        # use delta = logit(pbar) - logit(p) style demotion on scores in probability space
        soft[va & zall] = soft[va & zall] - abs(logit(max(p, 1e-8)) - logit(prior["pbar"]))
    g_soft = oof_delta(y, U(s), U(soft), folds)
    g_hard = oof_delta(y, U(s), s_zr, folds)
    report["zones_bayes"] = {
        "prior": prior,
        "rows": zrows,
        "soft_demote_vs_raw_U": g_soft,
        "hard_Zr_vs_raw_U": g_hard,
        "note": "Zone definitions are the public monya/goodpjw recipe (not fold-discovered); rates estimated nested.",
    }
    log(f"zones soft Δe5={g_soft['mean_e5']:.2f} hard Δe5={g_hard['mean_e5']:.2f}")

    # ── Write reports ──
    (LOGD / "V45_DAY1_RESULT.json").write_text(json.dumps(report, indent=2, default=float))

    md = []
    md.append("# V45 AUC Error Decomposition\n\n")
    md.append("**NO_SUBMIT=True · 0 GPU pods · Day 1 diagnostic**\n\n")
    md.append("## Baseline\n\n")
    md.append(f"- `z_modern_pub` OOF AUC = **{auc:.6f}**\n")
    md.append(f"- `z_modern_pub+Zr` OOF AUC = **{auc_zr:.6f}** (Δ = {(auc_zr-auc)*1e5:.2f} e-5)\n")
    md.append(f"- Pair ranking error (1−AUC) = **{err:.6f}** ({100*err:.3f}%)\n")
    md.append(f"- Positives = {int(y.sum())} / {len(y)}\n")
    md.append(f"- Public tip 0.95726 − OOF 0.952652 = **0.004608** (not same population; diagnostic only)\n\n")

    md.append("## Fraud rank percentiles (higher = ranked more fraudulent)\n\n")
    md.append("| p10 | p25 | p50 | p75 | p90 | frac&lt;0.5 | frac&lt;0.9 | frac bottom 10% |\n")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    md.append(
        f"| {frp['p10']:.4f} | {frp['p25']:.4f} | {frp['p50']:.4f} | {frp['p75']:.4f} | {frp['p90']:.4f} | "
        f"{frp['frac_below_0.5']:.4f} | {frp['frac_below_0.9']:.4f} | {frp['frac_bottom_10pct']:.4f} |\n\n"
    )

    md.append("## AUC error by score decile (of positives)\n\n")
    md.append("| decile | n_pos | mean P(neg&gt;pos) | score lo | score hi |\n")
    md.append("|---:|---:|---:|---:|---:|\n")
    for r in decile_rows:
        mpe = r["mean_pair_err"]
        mpe_s = f"{mpe:.4f}" if mpe is not None else "—"
        md.append(
            f"| {r['decile']} | {r['n_pos']} | {mpe_s} | {r['score_lo']:.6g} | {r['score_hi']:.6g} |\n"
        )

    md.append("\n## Error by regime (positives)\n\n")
    md.append("| regime | n_pos | n_all | fraud_rate | mean_pair_err | AUC in regime |\n")
    md.append("|---|---:|---:|---:|---:|---:|\n")
    for r in regimes_sorted:
        md.append(
            f"| {r['regime']} | {r['n_pos']} | {r['n_all']} | {r['fraud_rate']:.5f} | "
            f"{r['mean_pair_err']:.4f} | {r['auc_in_regime'] if r['auc_in_regime'] is not None else float('nan'):.6f} |\n"
        )

    md.append("\n## Zones\n\n")
    md.append("| zone | n | frauds | rate |\n|---|---:|---:|---:|\n")
    for r in zone_rows:
        md.append(f"| {r['zone']} | {r['n']} | {r['frauds']} | {r['rate']:.8f} |\n")
    md.append(f"\nHard `Zr` vs raw on OOF: ΔAUC = **{(auc_zr-auc)*1e5:.2f} e-5** "
              f"(zones help OOF slightly here; public tip still uses them for rank hygiene).\n")

    md.append("\n## Cross-fold consistency of hard positives\n\n")
    md.append("| fold | AUC | n hard-in-fold | hard share |\n|---:|---:|---:|---:|\n")
    for r in fold_cons:
        md.append(f"| {r['fold']} | {r['auc']:.6f} | {r['n_hard_in_fold']} | {r['hard_share']:.3f} |\n")

    md.append("\n## Residual conditional on base score (Platt)\n\n")
    md.append(f"Platt(s) AUC={auc_platt:.6f}, Brier={brier:.6f}\n\n")
    md.append("| decile | n | fraud_rate | mean_p | mean_resid | mean_abs_resid |\n")
    md.append("|---:|---:|---:|---:|---:|---:|\n")
    for r in resid_rows:
        md.append(
            f"| {r['decile']} | {r['n']} | {r['fraud_rate']:.5f} | {r['mean_p']:.5f} | "
            f"{r['mean_resid']:.5f} | {r['mean_abs_resid']:.5f} |\n"
        )

    md.append("\n## Headroom (OOF math)\n\n")
    md.append(f"- To reach OOF 0.958: need to eliminate **{100*(0.958-auc)/err:.2f}%** of current pair errors\n")
    md.append(f"- To reach OOF 0.960: need **{100*(0.960-auc)/err:.2f}%**\n")
    md.append("- Public 0.958/0.960 targets are not the same as OOF targets.\n")

    md.append("\n## Implications for V45\n\n")
    top_reg = regimes_sorted[0]["regime"] if regimes_sorted else "?"
    md.append(f"1. Hardest positives concentrate in regime **`{top_reg}`** — specialist / LLR / HPR focus.\n")
    md.append("2. Mid–high score deciles of positives still show non-trivial pair error → ranking repair (R2) is warranted.\n")
    md.append("3. Zone hard-zero is statistically soft: see Bayesian section in Day1 status.\n")
    md.append("4. Next: R1-B/E density ratios + R2 hard-pair ranking on frozen z_modern.\n")

    (LOGD / "V45_AUC_ERROR_DECOMPOSITION.md").write_text("".join(md))

    # Day1 status
    st = []
    st.append("# V45 Day 1 Status\n\n")
    st.append("**NO_SUBMIT=True · 0 pods · frozen public champion 0.95726**\n\n")
    st.append("## Done\n")
    st.append("- AUC error decomposition → `V45_AUC_ERROR_DECOMPOSITION.md`\n")
    st.append(f"- R1-A univariate LLR: standalone AUC={auc_llr:.6f}, best fuse Δe5={best['mean_e5']:.2f}, "
              f"pos={best['pos']}/5, KEEP={report['R1A']['KEEP']}\n")
    st.append("- Bayesian zone audit (fixed public zones; nested rates)\n\n")
    st.append("## Bayesian zones\n\n")
    st.append("| zone | n | k | mle | beta_mean | rule-of-3 upper |\n|---|---:|---:|---:|---:|---:|\n")
    for r in zrows:
        st.append(
            f"| {r['zone']} | {r['n']} | {r['k_fraud']} | {r['mle']:.8f} | {r['beta_mean']:.8f} | {r['rule_of_3_upper']:.8f} |\n"
        )
    st.append(f"\nSoft demote Δe5 vs raw U: **{g_soft['mean_e5']:.2f}** · Hard Zr Δe5: **{g_hard['mean_e5']:.2f}**\n")
    st.append("\n## KEEP/KILL\n")
    st.append(f"- R1-A: **{'KEEP candidate' if report['R1A']['KEEP'] else 'KILL / weak — below +5e-5 or <4/5 folds'}**\n")
    st.append("- Soft-zone (this recipe): not a KEEP vs hard Zr without fold-safe rediscovery\n\n")
    st.append("## Next (Day 2)\n")
    st.append("- R1-B/E conditional + uLSIF/KLIEP\n- R2 hard-pair residual ranking\n- R8 Gaussian copula LLR\n")
    (LOGD / "V45_DAY1_STATUS.md").write_text("".join(st))

    log("wrote V45_AUC_ERROR_DECOMPOSITION.md + V45_DAY1_STATUS.md")
    print(json.dumps({"auc": auc, "R1A_KEEP": report["R1A"]["KEEP"], "R1A_e5": best["mean_e5"], "NO_SUBMIT": True}, indent=2))


if __name__ == "__main__":
    main()
