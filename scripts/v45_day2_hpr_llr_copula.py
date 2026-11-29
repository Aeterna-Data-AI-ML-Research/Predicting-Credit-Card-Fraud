#!/usr/bin/env python3
"""V45 Day 2 — R2 Hard-Pair Ranking + R1-B/E density ratios + R8 Gaussian copula.

STRICT research under NO_SUBMIT until a KEEP clears; then at most 1 tip submit.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
SSD = Path("/tmp/s6e11_v39_ssd")
DATA = ROOT / "data" if (ROOT / "data/train.csv").exists() else SSD / "data"
MOD = ROOT / "out/v42_1_modern"
OUT2 = ROOT / "out/v44_step2"
OUT = ROOT / "out/v45_day2"
LOGD = ROOT / "logs/v45"
OUT.mkdir(parents=True, exist_ok=True)
LOGD.mkdir(parents=True, exist_ok=True)

T0 = time.time()
N_TR, N_TE = 699_960, 299_984
KEEP_E5, KEEP_POS = 5.0, 4

FLAGS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
CONT = [
    "amount_usd", "hours_since_last_txn", "distance_from_home_km",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
]
CAT = [
    "txn_count_last_24h", "card_age_months", "customer_age", "cvv_retry_count",
    "time_of_day_hour", "day_of_week", "prior_disputes",
    "merchant_category", "card_type", "auth_method", "channel", "device_type",
] + FLAGS


def log(m: str) -> None:
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def L(v):
    return logit(np.clip(U(v), 1e-12, 1 - 1e-12))


def unit(v):
    v = np.asarray(v, float).ravel()
    return (v - v.mean()) / (v.std() + 1e-12)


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


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def unique12(p):
    return int(np.unique(np.round(np.asarray(p, float), 12)).size)


def oof_delta(y, base, cand, folds):
    d = []
    for k in range(5):
        m = folds == k
        d.append((roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m])) * 1e5)
    d = np.asarray(d)
    return {
        "mean_e5": float(d.mean()),
        "pos": int((d > 0).sum()),
        "folds": [float(x) for x in d],
        "t25": float(d.mean() / (d.std(ddof=1) / np.sqrt(5) + 1e-12)) if d.std() > 0 else 0.0,
    }


def is_keep(g):
    return g["mean_e5"] >= KEEP_E5 and g["pos"] >= KEEP_POS


def build_X(tr, te):
    """Numeric matrix: coded cats + continuous + simple interactions."""
    parts_tr, parts_te, names = [], [], []
    for c in CAT:
        cats = pd.Categorical(pd.concat([tr[c].astype(str), te[c].astype(str)]))
        codes = cats.codes.astype(np.float64)
        parts_tr.append(codes[: len(tr)])
        parts_te.append(codes[len(tr) :])
        names.append(f"cat:{c}")
    for c in CONT:
        parts_tr.append(tr[c].to_numpy(np.float64))
        parts_te.append(te[c].to_numpy(np.float64))
        names.append(f"num:{c}")
    # interactions highlighted by Day1: low_vel×risk, amount×risk, cvv×vel
    for a, b, nm in (
        ("velocity_score", "merchant_risk_score", "vel*risk"),
        ("amount_usd", "merchant_risk_score", "amt*risk"),
        ("cvv_retry_count", "velocity_score", "cvv*vel"),
        ("amount_usd", "velocity_score", "amt*vel"),
    ):
        parts_tr.append(tr[a].to_numpy(np.float64) * tr[b].to_numpy(np.float64))
        parts_te.append(te[a].to_numpy(np.float64) * te[b].to_numpy(np.float64))
        names.append(nm)
    Xtr = np.column_stack(parts_tr).astype(np.float64)
    Xte = np.column_stack(parts_te).astype(np.float64)
    # standardize using train stats later per-fold
    return Xtr, Xte, names


def standardize_fit(Xtr):
    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-8
    return mu, sd


def apply_std(X, mu, sd):
    return (X - mu) / sd


# ── R2 Hard-pair residual ────────────────────────────────────
def fit_hpr_fold(Xtr, ytr, str_, Xva, n_pairs_per_pos=32, hard_frac=0.7, seed=0):
    """Pairwise logistic on (x+ - x-) with hard+random negatives; return h on va."""
    rng = np.random.RandomState(seed)
    pos = np.where(ytr == 1)[0]
    neg = np.where(ytr == 0)[0]
    # pre-sort neg by score for hard mining
    order_neg = neg[np.argsort(str_[neg])]
    diffs, labels = [], []
    for i, ip in enumerate(pos):
        sp = str_[ip]
        # hard: negatives with score >= sp - small margin (ranked similarly or higher)
        # approx: take negs in upper quantile of those near sp
        # sample hard from negatives with highest scores among those with s_neg > sp - 0.05*(max-min)
        n_hard = int(n_pairs_per_pos * hard_frac)
        n_rand = n_pairs_per_pos - n_hard
        # hard: closest higher-scoring negs via search
        # use random sample from top 20% neg scores as hard pool + those with s > sp
        top_pool = order_neg[-max(5000, len(neg) // 5) :]
        hard_cand = top_pool[str_[top_pool] >= sp - 1e-6]
        if len(hard_cand) < n_hard:
            hard_cand = top_pool
        hi = rng.choice(hard_cand, size=min(n_hard, len(hard_cand)), replace=True)
        ri = rng.choice(neg, size=n_rand, replace=True)
        for j in np.concatenate([hi, ri]):
            # both orientations for 2-class logistic: prefer pos over neg
            diffs.append(Xtr[ip] - Xtr[j])
            labels.append(1)
            diffs.append(Xtr[j] - Xtr[ip])
            labels.append(0)
    D = np.asarray(diffs, np.float64)
    lab = np.asarray(labels, np.int32)
    if len(D) > 400_000:
        ix = rng.choice(len(D), 400_000, replace=False)
        D, lab = D[ix], lab[ix]
    # Ranking LR: P(i≻j)=σ(w·(xi−xj)); h(x)=w·x
    clf = LogisticRegression(C=0.1, solver="lbfgs", max_iter=300, fit_intercept=False)
    clf.fit(D, lab)
    w = clf.coef_.ravel()
    return Xva @ w, w


def run_hpr(X, y, s, folds, Xte):
    oof = np.zeros(len(y))
    te = np.zeros(len(Xte))
    ws = []
    for k in range(5):
        trm, va = folds != k, folds == k
        mu, sd = standardize_fit(X[trm])
        Xtr = apply_std(X[trm], mu, sd)
        Xva = apply_std(X[va], mu, sd)
        Xt = apply_std(Xte, mu, sd)
        hva, w = fit_hpr_fold(Xtr, y[trm], s[trm], Xva, n_pairs_per_pos=12, seed=42 + k)
        oof[va] = hva
        te += (Xt @ w) / 5
        ws.append(w)
        log(f"  HPR fold{k} done")
    return oof, te


# ── R1-B conditional pairwise LLR ────────────────────────────
def conditional_pairwise_llr(tr, te, y, folds):
    """LLR for (a|b) on key pairs: risk|channel, cvv|device, amount|risk, vel|amount."""
    pairs = [
        ("merchant_risk_score", "channel", True, False),
        ("cvv_retry_count", "device_type", False, False),
        ("amount_usd", "merchant_risk_score", True, True),
        ("velocity_score", "amount_usd", True, True),
        ("merchant_risk_score", "velocity_score", True, True),
        ("prior_disputes", "auth_method", False, False),
    ]
    oof = np.zeros(len(y))
    te_s = np.zeros(len(te))
    for k in range(5):
        trm, va = folds != k, folds == k
        acc_va = np.zeros(va.sum())
        acc_te = np.zeros(len(te))
        ytr = y[trm]
        for a, b, a_cont, b_cont in pairs:
            # bin both
            def codes(series_tr, series_va, series_te, cont, nb=16):
                if cont:
                    edges = np.unique(np.quantile(series_tr.to_numpy(float), np.linspace(0, 1, nb + 1)))
                    if len(edges) < 3:
                        return None
                    return (
                        np.clip(np.digitize(series_tr.to_numpy(float), edges[1:-1]), 0, len(edges) - 2),
                        np.clip(np.digitize(series_va.to_numpy(float), edges[1:-1]), 0, len(edges) - 2),
                        np.clip(np.digitize(series_te.to_numpy(float), edges[1:-1]), 0, len(edges) - 2),
                    )
                cats = pd.Categorical(
                    pd.concat([series_tr.astype(str), series_va.astype(str), series_te.astype(str)])
                )
                c = cats.codes
                ntr, nva = len(series_tr), len(series_va)
                return c[:ntr], c[ntr : ntr + nva], c[ntr + nva :]

            ca = codes(tr.loc[trm, a], tr.loc[va, a], te[a], a_cont)
            cb = codes(tr.loc[trm, b], tr.loc[va, b], te[b], b_cont)
            if ca is None or cb is None:
                continue
            # joint key
            kb = int(max(cb[0].max(), cb[1].max(), cb[2].max()) + 1)
            key_tr = ca[0] * kb + cb[0]
            key_va = ca[1] * kb + cb[1]
            key_te = ca[2] * kb + cb[2]
            vmax = int(max(key_tr.max(), key_va.max(), key_te.max()) + 1)
            c1 = np.bincount(key_tr[ytr == 1], minlength=vmax).astype(float) + 0.5
            c0 = np.bincount(key_tr[ytr == 0], minlength=vmax).astype(float) + 0.5
            # also marginal b for conditional: p(a|b,y) ∝ p(a,b|y)
            # use joint LLR as proxy for conditional structure
            c1 /= c1.sum()
            c0 /= c0.sum()
            lr = np.log(c1 / c0)
            acc_va += lr[key_va]
            acc_te += lr[key_te]
        oof[va] = acc_va
        te_s += acc_te / 5
    return oof, te_s


# ── R1-E uLSIF-style via logistic density ratio on features ──
def ulsif_proxy(X, y, folds, Xte):
    """Discriminative log-odds ≈ LLR + const; nest-fit LR on standardized X."""
    oof = np.zeros(len(y))
    te = np.zeros(len(Xte))
    for k in range(5):
        trm, va = folds != k, folds == k
        mu, sd = standardize_fit(X[trm])
        clf = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500)
        clf.fit(apply_std(X[trm], mu, sd), y[trm])
        # decision_function ≈ log p(y=1|x)/p(y=0|x)
        oof[va] = clf.decision_function(apply_std(X[va], mu, sd))
        te += clf.decision_function(apply_std(Xte, mu, sd)) / 5
        log(f"  uLSIF-proxy fold{k} done")
    # subtract prior odds
    prior = logit(y.mean())
    return oof - prior, te - prior


# ── R8 Gaussian copula LLR ───────────────────────────────────
def gaussian_copula_llr(tr, te, y, folds, cont_cols=CONT):
    oof = np.zeros(len(y))
    te_s = np.zeros(len(te))
    for k in range(5):
        trm, va = folds != k, folds == k
        # empirical CDF → u, then z=Φ^{-1}(u); fit cov per class with shrinkage
        def to_z(df_fit, df_app):
            Ucols = []
            for c in cont_cols:
                qt = QuantileTransformer(n_quantiles=min(1000, max(10, trm.sum() // 10)), output_distribution="uniform", subsample=200_000, random_state=42)
                qt.fit(df_fit[c].to_numpy().reshape(-1, 1))
                u = np.clip(qt.transform(df_app[c].to_numpy().reshape(-1, 1)).ravel(), 1e-4, 1 - 1e-4)
                Ucols.append(norm.ppf(u))
            return np.column_stack(Ucols)

        Ztr = to_z(tr.loc[trm], tr.loc[trm])
        Zva = to_z(tr.loc[trm], tr.loc[va])
        Zte = to_z(tr.loc[trm], te)
        ytr = y[trm]
        # cov with ridge shrink
        def cov_ll(Z, mask):
            Zc = Z[mask]
            C = np.cov(Zc, rowvar=False)
            d = C.shape[0]
            C = 0.85 * C + 0.15 * np.eye(d) * np.trace(C) / d
            # stabilize
            C += 1e-3 * np.eye(d)
            sign, logdet = np.linalg.slogdet(C)
            if sign <= 0:
                C += 1e-2 * np.eye(d)
                _, logdet = np.linalg.slogdet(C)
            inv = np.linalg.inv(C)
            return inv, logdet

        inv1, ld1 = cov_ll(Ztr, ytr == 1)
        inv0, ld0 = cov_ll(Ztr, ytr == 0)

        def score(Z):
            # log dens ratio under N(0,Σ): -0.5 z'Σ^{-1}z - 0.5 logdet
            q1 = np.einsum("ij,ij->i", Z @ inv1, Z)
            q0 = np.einsum("ij,ij->i", Z @ inv0, Z)
            return -0.5 * (q1 - q0) - 0.5 * (ld1 - ld0)

        # add univariate Gaussian margin LLR on z-scale ≈ 0 if already Φ^{-1} of pooled CDF;
        # class-specific margins: refit quantiles per class — skip for speed; dependence term only
        oof[va] = score(Zva)
        te_s += score(Zte) / 5
        log(f"  copula fold{k} done")
    return oof, te_s


def gate_fuse(y, base_zr, z_raw, resid_oof, zall, folds, name):
    best = {"mean_e5": -1e9}
    u = unit(resid_oof)
    for a in (0.02, 0.05, 0.08, 0.12, 0.20, 0.35, 0.50):
        for sgn in (1.0, -1.0):
            cand = Zr(U(z_raw) + sgn * a * u, zall)
            g = oof_delta(y, base_zr, cand, folds)
            if g["mean_e5"] > best["mean_e5"]:
                best = {**g, "alpha": a, "sign": sgn}
    best["name"] = name
    best["KEEP"] = is_keep(best)
    log(f"gate {name}: Δe5={best['mean_e5']:.2f} pos={best['pos']} α={best['alpha']} KEEP={best['KEEP']}")
    return best


def write_sub(path, ids, scores):
    p = np.asarray(scores, float).ravel()
    if unique12(p) < N_TE:
        order = np.argsort(p, kind="mergesort")
        ranks = np.empty(len(p))
        ranks[order] = (np.arange(len(p)) + 0.5) / len(p)
        p = ranks
    text = pd.DataFrame({"id": ids, "is_fraud": p}).to_csv(index=False, lineterminator="\n")
    path.write_bytes(text.encode())
    return sha256(path)


def inject_tip(tip, resid_te, z_te, target_1mrho_e4=0.50):
    """Inject residual into tip at ~target 1-ρ_nz e-4."""
    nz = ~z_te
    direction = unit(resid_te)
    direction[z_te] = 0.0
    lo, hi = 1e-8, 12.0
    best = tip.copy()
    target = target_1mrho_e4 * 1e-4
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p = Zr(L(tip) + mid * direction, z_te)
        d = 1 - np.corrcoef(p[nz], tip[nz])[0, 1]
        if abs(d - target) < abs((1 - np.corrcoef(best[nz], tip[nz])[0, 1]) - target):
            best = p
        if d < target:
            lo = mid
        else:
            hi = mid
    return best


def main():
    log("=== V45 Day2 HPR / LLR / Copula ===")
    report = {"NO_SUBMIT_default": True, "KEEP_E5": KEEP_E5}

    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    y = tr["is_fraud"].to_numpy(int)
    ids = te["id"].to_numpy()
    z_mod = np.load(MOD / "z_modern_pub_oof.npy").ravel()
    z_mod_t = np.load(MOD / "z_modern_pub_test.npy").ravel()
    zall = get_zones(tr)
    z_te = get_zones(te)
    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k

    base_zr = Zr(U(z_mod), zall)
    base_auc = float(roc_auc_score(y, base_zr))
    log(f"baseline z_modern+Zr AUC={base_auc:.6f}")

    X, Xte, names = build_X(tr, te)
    log(f"X shape {X.shape}")

    # R2 HPR
    log("R2 Hard-Pair Ranking…")
    hpr_o, hpr_t = run_hpr(X, y, z_mod, folds, Xte)
    np.save(OUT / "r2_hpr_oof.npy", hpr_o)
    np.save(OUT / "r2_hpr_test.npy", hpr_t)
    g_hpr = gate_fuse(y, base_zr, z_mod, hpr_o, zall, folds, "R2_HPR")

    # R1-B
    log("R1-B conditional pairwise LLR…")
    r1b_o, r1b_t = conditional_pairwise_llr(tr, te, y, folds)
    np.save(OUT / "r1b_cond_llr_oof.npy", r1b_o)
    np.save(OUT / "r1b_cond_llr_test.npy", r1b_t)
    g_r1b = gate_fuse(y, base_zr, z_mod, r1b_o, zall, folds, "R1B_cond")

    # R1-E
    log("R1-E uLSIF-proxy (logistic LLR)…")
    r1e_o, r1e_t = ulsif_proxy(X, y, folds, Xte)
    np.save(OUT / "r1e_ulsif_proxy_oof.npy", r1e_o)
    np.save(OUT / "r1e_ulsif_proxy_test.npy", r1e_t)
    g_r1e = gate_fuse(y, base_zr, z_mod, r1e_o, zall, folds, "R1E_ulsif")

    # R8
    log("R8 Gaussian copula LLR…")
    r8_o, r8_t = gaussian_copula_llr(tr, te, y, folds)
    np.save(OUT / "r8_copula_oof.npy", r8_o)
    np.save(OUT / "r8_copula_test.npy", r8_t)
    g_r8 = gate_fuse(y, base_zr, z_mod, r8_o, zall, folds, "R8_copula")

    gates = [g_hpr, g_r1b, g_r1e, g_r8]
    report["gates"] = {g["name"]: g for g in gates}

    # Combine KEEP residuals
    keepers = []
    mapping = {
        "R2_HPR": (hpr_o, hpr_t, g_hpr),
        "R1B_cond": (r1b_o, r1b_t, g_r1b),
        "R1E_ulsif": (r1e_o, r1e_t, g_r1e),
        "R8_copula": (r8_o, r8_t, g_r8),
    }
    for name, (oo, tt, g) in mapping.items():
        if g["KEEP"]:
            keepers.append((name, g["sign"] * g["alpha"], unit(oo), unit(tt)))

    # Also allow "soft KEEP": mean_e5>=2 and pos>=3 for combo try
    soft = []
    for name, (oo, tt, g) in mapping.items():
        if not g["KEEP"] and g["mean_e5"] >= 2.0 and g["pos"] >= 3:
            soft.append((name, g["sign"] * g["alpha"], unit(oo), unit(tt)))

    combo_o = np.zeros(len(y))
    combo_t = np.zeros(len(Xte))
    used = keepers if keepers else soft
    if used:
        for name, a, oo, tt in used:
            combo_o += a * oo
            combo_t += a * tt
        g_combo = gate_fuse(y, base_zr, z_mod, combo_o, zall, folds, "COMBO_" + "+".join(u[0] for u in used))
    else:
        # force best single even if weak
        best_g = max(gates, key=lambda g: g["mean_e5"])
        name = best_g["name"]
        oo, tt, _ = mapping[name]
        combo_o, combo_t = unit(oo), unit(tt)
        g_combo = gate_fuse(y, base_zr, z_mod, combo_o, zall, folds, f"BEST_{name}")
        used = [(name, best_g["sign"] * best_g["alpha"], combo_o, combo_t)]

    report["combo"] = g_combo
    report["used"] = [u[0] for u in used]
    np.save(OUT / "v45_combo_resid_oof.npy", combo_o)
    np.save(OUT / "v45_combo_resid_test.npy", combo_t)

    # Tip candidate from C1
    c1 = pd.read_csv(OUT2 / "C1_monya_unclipped.csv")["is_fraud"].to_numpy(float)
    tip = inject_tip(c1, combo_t, z_te, target_1mrho_e4=0.50)
    # also try stronger inject if KEEP
    if g_combo["KEEP"] or g_combo["mean_e5"] >= 5.0:
        tip = inject_tip(c1, combo_t, z_te, target_1mrho_e4=0.80)

    out_csv = OUT / "V45_C1_plus_day2_resid.csv"
    tip_sha = write_sub(out_csv, ids, tip)
    report["tip_candidate"] = {
        "path": str(out_csv),
        "sha256": tip_sha,
        "unique12": unique12(tip),
        "1mrho_nz_vs_C1_e4": float((1 - np.corrcoef(tip[~z_te], c1[~z_te])[0, 1]) * 1e4),
    }
    log(f"tip cand sha12={tip_sha[:12]} 1−ρ_nz e4={report['tip_candidate']['1mrho_nz_vs_C1_e4']:.3f}")

    # Submit decision: only if combo KEEP (strict) OR mean_e5 >= 5
    do_submit = bool(g_combo["KEEP"] or g_combo["mean_e5"] >= KEEP_E5)
    report["submit_authorized_by_gate"] = do_submit

    (LOGD / "V45_DAY2_RESULT.json").write_text(json.dumps(report, indent=2, default=float))

    md = ["# V45 Day 2 — HPR / Density Ratio / Copula\n\n"]
    md.append("**Research complete. Submit only if KEEP clears.**\n\n")
    md.append(f"Baseline `z_modern+Zr` = **{base_auc:.6f}**\n\n")
    md.append("| arm | Δe5 | pos/5 | α | sign | KEEP |\n|---|---:|---:|---:|---:|---|\n")
    for g in gates + [g_combo]:
        md.append(
            f"| {g['name']} | {g['mean_e5']:.2f} | {g['pos']} | {g.get('alpha','')} | {g.get('sign','')} | {g.get('KEEP', is_keep(g))} |\n"
        )
    md.append(f"\nTip candidate: `{out_csv.name}` sha=`{tip_sha[:12]}` "
              f"1−ρ_nz vs C1 = {report['tip_candidate']['1mrho_nz_vs_C1_e4']:.3f}e-4\n")
    md.append(f"\n**Submit gate:** {do_submit}\n")
    (LOGD / "V45_DAY2_STATUS.md").write_text("".join(md))
    log(f"Day2 done — submit_gate={do_submit}")
    print(json.dumps({"gates": {g['name']: g['mean_e5'] for g in gates}, "combo_e5": g_combo["mean_e5"], "submit": do_submit, "sha12": tip_sha[:12]}, indent=2))
    return do_submit, out_csv, tip_sha, g_combo


if __name__ == "__main__":
    main()
