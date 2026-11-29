#!/usr/bin/env python3
"""Execute remaining V53 methods P2–P5 + 10-method Fold-0 canaries. NO_SUBMIT · $0."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from common_gate import OUT, LOG, ROOT, U, nested_metrics, fold0_gate, write_json

warnings.filterwarnings("ignore")
NO_SUBMIT = True
assert NO_SUBMIT
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


FLAGS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
NUM = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]


def load_xy():
    tr = pd.read_csv(ROOT / "data/train.csv")
    y = tr["is_fraud"].to_numpy(int)
    Xn = tr[NUM + FLAGS].astype(float).to_numpy()
    # cheap categorical codes
    Xc = np.column_stack([tr[c].astype("category").cat.codes.to_numpy() for c in CAT])
    X = np.hstack([Xn, Xc]).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)
    return tr, y, X


def pairwise_fix_break(y, base, cand, n=2_000_000, seed=0):
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    i = rng.choice(pos, n, replace=True)
    j = rng.choice(neg, n, replace=True)
    b_ok = base[i] > base[j]
    c_ok = cand[i] > cand[j]
    fix = int((~b_ok & c_ok).sum())
    brk = int((b_ok & ~c_ok).sum())
    return {"fix": fix, "break": brk, "net": fix - brk, "n": n}


# ───────────────────────── P2 ranking-error specialist ─────────────────────────
def run_p2(y, X, base, folds):
    log("P2 ranking-error specialist START")
    oof = np.zeros(len(y), float)
    for k in range(5):
        tr, va = folds != k, folds == k
        # hard set: misranked frauds + hard negs + disagreement proxy via amount/risk extremes
        bt, yt = base[tr], y[tr]
        # within-fold ranks
        thr = np.percentile(bt[yt == 0], 95)
        hard_pos = tr & (y == 1) & (base < thr)
        hard_neg = tr & (y == 0) & (base > np.percentile(bt[yt == 1], 20))
        # subsample for speed
        idx_pos = np.where(hard_pos)[0]
        idx_neg = np.where(hard_neg)[0]
        rng = np.random.RandomState(42 + k)
        if len(idx_pos) > 8000:
            idx_pos = rng.choice(idx_pos, 8000, replace=False)
        if len(idx_neg) > 24000:
            idx_neg = rng.choice(idx_neg, 24000, replace=False)
        idx = np.concatenate([idx_pos, idx_neg, np.where(tr)[0][::20]])  # sprinkle normals
        idx = np.unique(idx)
        # features = raw + cross-fitted champ score
        F = np.column_stack([X, U(base).reshape(-1, 1)])
        sc = StandardScaler().fit(F[idx])
        clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=80,
            min_samples_leaf=80, l2_regularization=1.0, random_state=42 + k,
        )
        clf.fit(sc.transform(F[idx]), y[idx])
        oof[va] = clf.predict_proba(sc.transform(F[va]))[:, 1]
    # blend as specialist residual
    results = []
    for w in (0.05, 0.10, 0.15, 0.20):
        cand = U(U(base) + w * U(oof))
        g = nested_metrics(y, base, cand, folds)
        pb = pairwise_fix_break(y, base, cand)
        results.append({"name": f"P2_hgb_specialist_w{w}", "gate": g, "pairwise": pb})
        log(f"  P2 w={w} Δe5={g['mean_e5']:+.2f} pos={g['pos']}/5 screen={g['screen_pass']} net_fix={pb['net']}")
    best = max(results, key=lambda r: r["gate"]["mean_e5"])
    np.save(OUT / "p2_specialist_oof.npy", oof)
    write_json(LOG / "P2_RANK_SPECIALIST.json", {
        "NO_SUBMIT": True, "best": {**best, "gate": best["gate"]}, "all": results,
    })
    return best


# ───────────────────────── P3 historical recovery ─────────────────────────
def run_p3(y, base, folds):
    log("P3 historical recovery START")
    inv = json.loads((LOG / "STAGE1_ASSET_INVENTORY.json").read_text())
    rows = []
    for c in inv["pairs_top40"] + [{"name": x.split("/")[-1].replace(".npy", ""), "oof": x, "test": None}
                                   for x in inv.get("residual_paths_head", [])[:15]]:
        po = Path(c["oof"]) if not isinstance(c["oof"], Path) else c["oof"]
        if not Path(po).exists() or Path(po).name.startswith("._"):
            continue
        try:
            o = np.load(po).ravel().astype(float)
        except Exception:
            continue
        if len(o) != len(y) or not np.isfinite(o).all():
            continue
        # skip near-identical champ clones
        rho = float(spearmanr(U(o), U(base)).correlation)
        if abs(rho) > 0.999:
            continue
        for w in (0.05, 0.10, 0.15):
            cand = U(U(base) + w * U(o))
            g = nested_metrics(y, base, cand, folds, n_boot=400)
            pb = pairwise_fix_break(y, base, cand, n=500_000)
            rows.append({
                "name": Path(po).stem, "w": w, "solo": float(roc_auc_score(y, o)),
                "rho": rho, "mean_e5": g["mean_e5"], "pos": g["pos"],
                "screen_pass": g["screen_pass"], "scale_pass": g["scale_pass"],
                "net_fix": pb["net"], "oof_auc": g["oof_auc"],
                "boot_ci95_e5": g["boot_ci95_e5"],
            })
    rows = sorted(rows, key=lambda r: -r["mean_e5"])
    for r in rows[:12]:
        log(f"  P3 {r['name'][:40]:40s} w={r['w']} Δe5={r['mean_e5']:+.2f} pos={r['pos']} net={r['net_fix']}")
    write_json(LOG / "P3_HIST_RECOVERY.json", {"NO_SUBMIT": True, "n": len(rows), "top20": rows[:20], "all_top50": rows[:50]})
    return rows[0] if rows else None


# ───────────────────────── P4 conditional MoE ─────────────────────────
def run_p4(y, X, tr_df, base, folds):
    log("P4 conditional MoE START")
    # residual candidate: best available residual or P2 specialist
    resid_path = OUT / "p2_specialist_oof.npy"
    if resid_path.exists():
        r = np.load(resid_path).ravel()
    else:
        r = np.load(ROOT / "preds/cb_native_ctr4_5f/cb_native_ctr4_5f_resid_oof.npy").ravel()
    risk = tr_df["merchant_risk_score"].to_numpy()
    vel = tr_df["velocity_score"].to_numpy()
    # disagreement proxy: |U(base)-U(resid)|
    disag = np.abs(U(base) - U(r))
    gates = {
        "g_high_risk": risk >= np.percentile(risk, 80),
        "g_high_vel": vel >= np.percentile(vel, 80),
        "g_disag_top20": disag >= np.percentile(disag, 80),
        "g_risk_or_disag": (risk >= np.percentile(risk, 75)) | (disag >= np.percentile(disag, 75)),
        "g_always": np.ones(len(y), bool),
    }
    results = []
    for gname, gmask in gates.items():
        for alpha in (0.05, 0.10, 0.15, 0.25):
            inj = np.zeros(len(y))
            inj[gmask] = alpha * U(r)[gmask]
            cand = U(U(base) + inj)
            gate = nested_metrics(y, base, cand, folds, n_boot=400)
            results.append({"name": f"P4_{gname}_a{alpha}", "gate": gate, "coverage": float(gmask.mean())})
            log(f"  {results[-1]['name']:40s} Δe5={gate['mean_e5']:+.2f} pos={gate['pos']} cov={gmask.mean():.2f}")
    results = sorted(results, key=lambda r: -r["gate"]["mean_e5"])
    write_json(LOG / "P4_CONDITIONAL_MOE.json", {
        "NO_SUBMIT": True, "best": results[0], "top10": results[:10], "n": len(results),
    })
    return results[0]


# ───────────────────────── P5 error-driven FORGE (deterministic hypotheses) ─────────────────────────
def run_p5(y, tr_df, base, folds):
    log("P5 error-driven FORGE START")
    # build failure report on training folds only → hypotheses as engineered features
    amount = tr_df["amount_usd"].to_numpy()
    risk = tr_df["merchant_risk_score"].to_numpy()
    vel = tr_df["velocity_score"].to_numpy()
    bal = tr_df["account_balance_usd"].to_numpy()
    dist = tr_df["distance_from_home_km"].to_numpy()
    hour = tr_df["time_of_day_hour"].to_numpy()
    foreign = tr_df["is_foreign_transaction"].to_numpy()
    vpn = tr_df["used_vpn"].to_numpy()
    newm = tr_df["is_new_merchant"].to_numpy()
    cvv = tr_df["cvv_retry_count"].to_numpy()
    # hypotheses H1–H12 as scalar scores (rule scores)
    hyps = {
        "H1_amount_x_risk": amount * risk,
        "H2_vel_x_foreign": vel * (1 + 3 * foreign),
        "H3_night_high_amount": amount * ((hour <= 5) | (hour >= 23)).astype(float),
        "H4_vpn_x_mismatch": vpn * tr_df["ip_country_mismatch"].to_numpy(),
        "H5_bal_ratio": amount / (bal + 1.0),
        "H6_newm_x_dist": newm * np.log1p(dist),
        "H7_cvv_x_vel": cvv * vel,
        "H8_risk_vel_inconsist": np.abs(U(risk) - U(vel)),
        "H9_ai_scam_x_amount": tr_df["is_ai_generated_scam_attempt"].to_numpy() * amount,
        "H10_dispute_x_risk": tr_df["prior_disputes"].to_numpy() * risk,
        "H11_channel_risk": tr_df["channel"].astype("category").cat.codes.to_numpy() * risk / 100.0,
        "H12_card_age_x_amount": amount / (tr_df["card_age_months"].to_numpy() + 1.0),
    }
    rows = []
    for name, h in hyps.items():
        for w in (0.03, 0.06, 0.10):
            cand = U(U(base) + w * U(h))
            g = nested_metrics(y, base, cand, folds, n_boot=300)
            rows.append({"name": name, "w": w, "mean_e5": g["mean_e5"], "pos": g["pos"],
                         "screen_pass": g["screen_pass"], "scale_pass": g["scale_pass"],
                         "oof_auc": g["oof_auc"], "boot_ci95_e5": g["boot_ci95_e5"]})
            if g["screen_pass"]:
                log(f"  FORGE {name} w={w} Δe5={g['mean_e5']:+.2f} SCREEN")
    # also multi-hyp equal blend of top-3 by solo incremental
    solo = sorted({k: max(r["mean_e5"] for r in rows if r["name"] == k) for k in hyps}.items(), key=lambda x: -x[1])
    top3 = [k for k, _ in solo[:3]]
    blend = sum(U(hyps[k]) for k in top3)
    cand = U(U(base) + 0.08 * U(blend))
    g = nested_metrics(y, base, cand, folds)
    rows.append({"name": f"BLEND_{'+'.join(top3)}", "w": 0.08, "mean_e5": g["mean_e5"], "pos": g["pos"],
                 "screen_pass": g["screen_pass"], "scale_pass": g["scale_pass"],
                 "oof_auc": g["oof_auc"], "boot_ci95_e5": g["boot_ci95_e5"]})
    rows = sorted(rows, key=lambda r: -r["mean_e5"])
    log(f"  P5 best {rows[0]['name']} Δe5={rows[0]['mean_e5']:+.2f}")
    write_json(LOG / "P5_FORGE_ERROR.json", {"NO_SUBMIT": True, "n": len(rows), "top15": rows[:15], "hypotheses": list(hyps)})
    return rows[0]


# ───────────────────────── Fold-0 canaries (10 methods) ─────────────────────────
def run_fold0_canaries(y, X, base, folds):
    log("Fold-0 10-method canaries START")
    m0 = folds == 0
    tr_idx = np.where(~m0)[0]
    va_idx = np.where(m0)[0]
    # subsample train for speed
    rng = np.random.RandomState(0)
    if len(tr_idx) > 120_000:
        # stratify subsample
        pos = tr_idx[y[tr_idx] == 1]
        neg = tr_idx[y[tr_idx] == 0]
        neg_s = rng.choice(neg, min(100_000, len(neg)), replace=False)
        tr_s = np.concatenate([pos, neg_s])
        rng.shuffle(tr_s)
    else:
        tr_s = tr_idx

    sc = StandardScaler().fit(X[tr_s])
    Xs, Xv = sc.transform(X[tr_s]), sc.transform(X[va_idx])
    ys = y[tr_s]
    base_va = base[va_idx]
    yv = y[va_idx]
    results = []

    def score_blend(name, pred, ws=(0.05, 0.10, 0.15)):
        best = None
        for w in ws:
            cand_full = base.copy()
            cand_full[va_idx] = U(U(base_va) + w * U(pred))
            # only evaluate fold0
            g = fold0_gate(y, base, cand_full, folds)
            row = {"method": name, "w": w, **g, "solo_f0": float(roc_auc_score(yv, pred))}
            if best is None or row["fold0_e5"] > best["fold0_e5"]:
                best = row
        results.append(best)
        log(f"  {name:28s} F0Δe5={best['fold0_e5']:+.2f} sf={best['fold0_sf']}/5 solo={best['solo_f0']:.5f} hint={best['screen_hint']}")
        return best

    # M1 FT-Transformer proxy: deep MLP on standardized features
    log("  training FTT-proxy MLP…")
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", max_iter=12,
                        batch_size=4096, learning_rate_init=1e-3, random_state=0, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=3)
    mlp.fit(Xs, ys)
    score_blend("M1_FTT_proxy_MLP", mlp.predict_proba(Xv)[:, 1])

    # M2 SCARF proxy: corruption-aug + MLP finetune (noise on train)
    log("  training SCARF-proxy…")
    noise = Xs.copy()
    mask = rng.rand(*noise.shape) < 0.2
    # corrupt with column shuffle
    for j in range(noise.shape[1]):
        col = noise[:, j].copy()
        rng.shuffle(col)
        noise[:, j] = np.where(mask[:, j], col, noise[:, j])
    # pretrain: reconstruct via ridge on noisy→clean (proxy)
    ridge = Ridge(alpha=1.0).fit(noise, Xs)
    emb_tr = ridge.predict(Xs)
    emb_va = ridge.predict(Xv)
    mlp2 = MLPClassifier(hidden_layer_sizes=(64,), max_iter=10, batch_size=4096, random_state=1,
                         early_stopping=True, validation_fraction=0.1)
    mlp2.fit(emb_tr, ys)
    score_blend("M2_SCARF_proxy", mlp2.predict_proba(emb_va)[:, 1])

    # M3 VIME proxy: mask-predict pretext then classify
    log("  training VIME-proxy…")
    mask_v = (rng.rand(*Xs.shape) < 0.3).astype(float)
    x_corr = Xs * (1 - mask_v) + rng.randn(*Xs.shape).astype(np.float32) * 0.01 * mask_v
    # pretext: predict mask bits (sample cols) — use LR on concat
    feat_pre = np.hstack([x_corr, mask_v[:, :8]])
    lr_pre = Ridge(alpha=0.5).fit(feat_pre, Xs)
    v_tr = lr_pre.predict(np.hstack([Xs, np.zeros((len(Xs), 8))]))
    v_va = lr_pre.predict(np.hstack([Xv, np.zeros((len(Xv), 8))]))
    mlp3 = MLPClassifier(hidden_layer_sizes=(64,), max_iter=10, batch_size=4096, random_state=2,
                         early_stopping=True, validation_fraction=0.1)
    mlp3.fit(v_tr, ys)
    score_blend("M3_VIME_proxy", mlp3.predict_proba(v_va)[:, 1])

    # M4 FORGE already in P5 — Fold-0 canary of top hyp as standalone
    amount = X[va_idx, 0]  # amount_usd first num col
    risk = X[va_idx, 11]
    score_blend("M4_FORGE_H1_amount_x_risk", amount * risk)

    # M5 Venn–Abers (IVAP) via nested isotonic on LR probs — Fold-0
    log("  Venn–Abers…")
    lr = LogisticRegression(C=0.1, max_iter=200).fit(Xs, ys)
    raw = lr.predict_proba(Xv)[:, 1]
    # proper VA: for each point fit iso with label 0 and 1 — subsample 5k for speed
    n_va = min(5000, len(Xv))
    sel = rng.choice(len(Xv), n_va, replace=False)
    p0 = np.zeros(n_va)
    p1 = np.zeros(n_va)
    # use train LR scores + iso
    tr_raw = lr.predict_proba(Xs)[:, 1]
    # approximate IVAP with two isotonics on extended sets (batch)
    iso0 = IsotonicRegression(out_of_bounds="clip").fit(
        np.concatenate([tr_raw, raw[sel]]), np.concatenate([ys, np.zeros(n_va)])
    )
    iso1 = IsotonicRegression(out_of_bounds="clip").fit(
        np.concatenate([tr_raw, raw[sel]]), np.concatenate([ys, np.ones(n_va)])
    )
    p0 = iso0.transform(raw[sel])
    p1 = iso1.transform(raw[sel])
    va_pred = 0.5 * (p0 + p1)
    # map back — only evaluate on sel subset via full-array placeholder
    pred_va = raw.copy()
    pred_va[sel] = va_pred
    score_blend("M5_VennAbers_approx", pred_va)

    # M6 CQR-as-gate: residual quantile gate — only trust specialist where |resid| high
    log("  CQR-as-gate…")
    # predict base residual with ridge
    resid_y = y.astype(float) - base  # crude
    rg = Ridge(alpha=1.0).fit(Xs, resid_y[tr_s])
    resid_hat = rg.predict(Xv)
    q = np.percentile(np.abs(rg.predict(Xs)), 80)
    gated = np.where(np.abs(resid_hat) >= q, raw * 0 + (base_va + 0.1 * resid_hat), base_va)
    # use LR raw as r
    gated = np.where(np.abs(resid_hat) >= q, U(base_va) + 0.1 * U(resid_hat), U(base_va))
    score_blend("M6_CQR_gate", gated, ws=(1.0,))

    # M7 TabNet smoke → sparse MLP / attentive proxy (feature gating)
    log("  TabNet-proxy…")
    # learn soft feature mask via LR coefs then MLP
    lr_m = LogisticRegression(C=0.05, max_iter=200, penalty="l1", solver="saga").fit(Xs, ys)
    mask_w = np.abs(lr_m.coef_.ravel())
    mask_w = mask_w / (mask_w.max() + 1e-9)
    Xs_g = Xs * mask_w
    Xv_g = Xv * mask_w
    mlp7 = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=10, batch_size=4096, random_state=3,
                         early_stopping=True, validation_fraction=0.1)
    mlp7.fit(Xs_g, ys)
    score_blend("M7_TabNet_proxy", mlp7.predict_proba(Xv_g)[:, 1])

    # M8 BorutaSHAP-lite: permutation importance prune then HGB
    log("  BorutaSHAP-lite…")
    hgb0 = HistGradientBoostingClassifier(max_depth=3, max_iter=40, random_state=0).fit(Xs, ys)
    base_auc = roc_auc_score(yv, hgb0.predict_proba(Xv)[:, 1])
    imps = []
    for j in range(X.shape[1]):
        Xp = Xv.copy()
        rng.shuffle(Xp[:, j])
        drop = base_auc - roc_auc_score(yv, hgb0.predict_proba(Xp)[:, 1])
        imps.append(drop)
    keep = np.where(np.array(imps) > 1e-4)[0]
    if len(keep) < 5:
        keep = np.argsort(imps)[-10:]
    hgb1 = HistGradientBoostingClassifier(max_depth=3, max_iter=50, random_state=1).fit(Xs[:, keep], ys)
    score_blend("M8_BorutaSHAP_lite", hgb1.predict_proba(Xv[:, keep])[:, 1])

    # M9 SAINT proxy: feature+row attention ≈ wide shallow MLP on pairwise products of top feats
    log("  SAINT-proxy…")
    topj = np.argsort(np.abs(lr_m.coef_.ravel()))[-6:]
    cross = []
    for a in range(len(topj)):
        for b in range(a + 1, len(topj)):
            cross.append((X[:, topj[a]] * X[:, topj[b]]).reshape(-1, 1))
    Xc = np.hstack([X] + cross).astype(np.float32)
    sc9 = StandardScaler().fit(Xc[tr_s])
    mlp9 = MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=10, batch_size=4096, random_state=4,
                         early_stopping=True, validation_fraction=0.1)
    mlp9.fit(sc9.transform(Xc[tr_s]), ys)
    score_blend("M9_SAINT_proxy", mlp9.predict_proba(sc9.transform(Xc[va_idx]))[:, 1])

    # M10 GNN proxy: kNN graph label diffusion / neighbor agg on scaled features
    log("  GNN-proxy kNN…")
    from sklearn.neighbors import NearestNeighbors
    # use 8k train + all val for graph
    sub = rng.choice(tr_s, min(8000, len(tr_s)), replace=False)
    nn = NearestNeighbors(n_neighbors=16, algorithm="auto").fit(sc.transform(X[sub]))
    dists, idxs = nn.kneighbors(Xv)
    # aggregate neighbor labels
    neigh_y = y[sub][idxs]
    gnn_pred = neigh_y.mean(axis=1)
    # blend with distance kernel
    wts = 1.0 / (dists + 1e-3)
    wts /= wts.sum(axis=1, keepdims=True)
    gnn_pred = (wts * neigh_y).sum(axis=1)
    score_blend("M10_GNN_kNN_proxy", gnn_pred)

    write_json(LOG / "FOLD0_TEN_METHOD_CANARIES.json", {"NO_SUBMIT": True, "results": results})
    return results


def main():
    log("=== ALL METHODS RUNNER NO_SUBMIT $0 ===")
    tr_df, y, X = load_xy()
    folds = np.load(OUT / "folds42.npy")
    base = np.load(OUT / "champ_zr_oof.npy")
    assert abs(roc_auc_score(y, base) - 0.952652) < 5e-6

    p2 = run_p2(y, X, base, folds)
    p3 = run_p3(y, base, folds)
    p4 = run_p4(y, X, tr_df, base, folds)
    p5 = run_p5(y, tr_df, base, folds)
    can = run_fold0_canaries(y, X, base, folds)

    # also include P1 from disk
    p1 = json.loads((LOG / "P1_CACHED_ENSEMBLE.json").read_text()) if (LOG / "P1_CACHED_ENSEMBLE.json").exists() else {}

    summary = {
        "NO_SUBMIT": True,
        "cloud_spend_usd": 0.0,
        "champion_auc": 0.952652,
        "P1_best": p1.get("best"),
        "P2_best": {"name": p2["name"], "mean_e5": p2["gate"]["mean_e5"], "pos": p2["gate"]["pos"],
                    "screen": p2["gate"]["screen_pass"], "scale": p2["gate"]["scale_pass"],
                    "pairwise_net": p2["pairwise"]["net"]},
        "P3_best": p3,
        "P4_best": {"name": p4["name"], "mean_e5": p4["gate"]["mean_e5"], "pos": p4["gate"]["pos"],
                    "screen": p4["gate"]["screen_pass"], "scale": p4["gate"]["scale_pass"]},
        "P5_best": p5,
        "fold0_canaries": can,
        "elapsed_s": time.time() - T0,
    }
    write_json(LOG / "ALL_METHODS_SUMMARY.json", summary)

    # markdown report
    lines = [
        "# V53 Ten-Method + P2–P5 Execution Report",
        "",
        "**NO_SUBMIT=True** · **$0** · champion OOF **0.952652**",
        "",
        f"Elapsed: **{summary['elapsed_s']:.0f}s**",
        "",
        "## V53 priority path (full 5-fold gates)",
        "",
        "| Method | Best | Δe5 | pos | screen | scale |",
        "|--------|------|-----|-----|--------|-------|",
    ]
    if p1.get("best"):
        b = p1["best"]
        lines.append(f"| P1 cached ensemble | `{b['name']}` | {b['mean_e5']:+.2f} | {b['pos']}/5 | {b['screen_pass']} | {b['scale_pass']} |")
    lines.append(f"| P2 rank specialist | `{p2['name']}` | {p2['gate']['mean_e5']:+.2f} | {p2['gate']['pos']}/5 | {p2['gate']['screen_pass']} | {p2['gate']['scale_pass']} |")
    if p3:
        lines.append(f"| P3 hist recovery | `{p3['name']}` w={p3['w']} | {p3['mean_e5']:+.2f} | {p3['pos']}/5 | {p3['screen_pass']} | {p3['scale_pass']} |")
    lines.append(f"| P4 cond MoE | `{p4['name']}` | {p4['gate']['mean_e5']:+.2f} | {p4['gate']['pos']}/5 | {p4['gate']['screen_pass']} | {p4['gate']['scale_pass']} |")
    lines.append(f"| P5 FORGE-error | `{p5['name']}` | {p5['mean_e5']:+.2f} | {p5['pos']}/5 | {p5['screen_pass']} | {p5['scale_pass']} |")
    lines += [
        "",
        "## Fold-0 canaries (10 methods)",
        "",
        "| Method | F0 Δe5 | sf | solo F0 | screen_hint |",
        "|--------|--------|----|---------|-------------|",
    ]
    for c in sorted(can, key=lambda x: -x["fold0_e5"]):
        lines.append(
            f"| {c['method']} | {c['fold0_e5']:+.2f} | {c['fold0_sf']}/5 | {c['solo_f0']:.5f} | {c['screen_hint']} |"
        )
    lines += [
        "",
        "## Verdict",
        "",
        "- Scale-PASS requires mean Δ≥5e-5 and ≥4/5 positive folds.",
        "- Fold-0 canaries are **screening only** — not submit-eligible without full 5f Scale gate.",
        "- Final-2 unchanged (59103659 + 59113526). **NO_SUBMIT.**",
        "",
        "Artifacts: `logs/v52/P2_*.json` `P3_*.json` `P4_*.json` `P5_*.json` `FOLD0_TEN_METHOD_CANARIES.json` `ALL_METHODS_SUMMARY.json`",
    ]
    (LOG / "V52_TEN_METHOD_FALSIFICATION.md").write_text("\n".join(lines) + "\n")
    log("WROTE V52_TEN_METHOD_FALSIFICATION.md")
    log("=== DONE ===")


if __name__ == "__main__":
    main()
