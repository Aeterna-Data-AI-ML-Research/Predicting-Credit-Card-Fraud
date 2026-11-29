#!/usr/bin/env python3
"""R102 Codex prescription: tip vs tip+hardZALL on tip OOF (NO_SUBMIT).

Kill if provenance fails, or misses +8e-5 / ≥3/4 pos / CI_lo>0.
Uses tip notebook fold column; stratified paired row bootstrap for CI.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path("/Volumes/pics/kaggle/cc/Predicting-Credit-Card-Fraud")
AREEB = ROOT / "artifacts" / "public_notebooks_2026-11-29" / "areebbb_s6e11-which-signals-rank-fraud-lb-0-95794"
OUT = ROOT / "runs" / "tip_vs_tip_zall_r102"
LOG = ROOT / "logs" / "v47" / "codex_loop" / "TIP_VS_TIP_ZALL_R102.json"

CLEAN_FLAGS = [
    "is_new_merchant",
    "is_foreign_transaction",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def get_zones(df: pd.DataFrame):
    clean = (df["cvv_retry_count"].to_numpy() == 0) & (df["prior_disputes"].to_numpy() == 0)
    for f in CLEAN_FLAGS:
        clean &= df[f].to_numpy().astype(bool) == False
    risk = df["merchant_risk_score"].to_numpy(float)
    vel = df["velocity_score"].to_numpy(float)
    z1 = risk < 13.1
    z2 = (vel <= 4.1) & (risk <= 20.0)
    z3 = clean & (vel <= 4.1) & (risk <= 33.8)
    z4 = clean & (vel <= 6.0) & (risk <= 25.0)
    return z1 | z2 | z3 | z4


def Zr(scores, zones, penalty=2.0):
    r = U(scores).copy()
    r[zones] -= penalty
    return U(r)


def mann_whitney_pair_delta(y, base, cand):
    """Favorable − adverse fraud–legit pair flips (half-credit ties). Returns counts + ΔAUC*n1*n0."""
    y = np.asarray(y, int)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return {"favorable": 0.0, "adverse": 0.0, "net": 0.0, "n_pairs": 0}
    bp, bn = base[pos], base[neg]
    cp, cn = cand[pos], cand[neg]
    # For each pos, compare vs all neg via searchsorted on sorted neg scores
    # base wins: bp > bn ; cand wins: cp > cn ; ties half
    bn_s = np.sort(bn)
    cn_s = np.sort(cn)
    n0 = len(bn_s)

    def wins(p_scores, neg_sorted):
        left = np.searchsorted(neg_sorted, p_scores, side="left")
        right = np.searchsorted(neg_sorted, p_scores, side="right")
        # strict wins + 0.5 ties
        return (left + 0.5 * (right - left))  # count of neg strictly below + half ties

    wb = wins(bp, bn_s)
    wc = wins(cp, cn_s)
    # each pos contributes (wc-wb) net favorable pair mass
    delta = wc - wb
    favorable = float(delta[delta > 0].sum())
    adverse = float((-delta[delta < 0]).sum())
    return {
        "favorable": favorable,
        "adverse": adverse,
        "net": float(delta.sum()),
        "n_pairs": int(len(pos) * n0),
        "delta_auc": float(delta.sum() / (len(pos) * n0)),
    }


def auc_mw(y, s):
    """Fast Mann–Whitney AUC."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s, method="average")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def stratified_row_bootstrap_delta(y, base, cand, fold, n_boot=800, seed=102):
    """Paired row bootstrap stratified by fold×class; fast MW-AUC."""
    rng = np.random.default_rng(seed)
    folds = np.unique(fold)
    groups = {}
    for f in folds:
        m = fold == f
        groups[int(f)] = {
            "pos": np.where(m & (y == 1))[0],
            "neg": np.where(m & (y == 0))[0],
            "n": int(m.sum()),
        }
    boots = np.empty(n_boot, dtype=float)
    for b_i in range(n_boot):
        per = []
        ns = []
        for g in groups.values():
            if len(g["pos"]) == 0 or len(g["neg"]) == 0:
                continue
            pi = rng.choice(g["pos"], size=len(g["pos"]), replace=True)
            ni = rng.choice(g["neg"], size=len(g["neg"]), replace=True)
            idx = np.concatenate([pi, ni])
            yy = y[idx]
            per.append((auc_mw(yy, cand[idx]) - auc_mw(yy, base[idx])) * 1e5)
            ns.append(g["n"])
        boots[b_i] = float(np.average(np.asarray(per), weights=np.asarray(ns, float)))
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)), float(boots.mean())


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"schema": "tip_vs_tip_zall_r102", "NO_SUBMIT": True, "SUBMIT_ARMED": False}

    print("Loading train + tip OOF…", flush=True)
    usecols = [
        "id",
        "is_fraud",
        "merchant_risk_score",
        "velocity_score",
        "cvv_retry_count",
        "prior_disputes",
        *CLEAN_FLAGS,
    ]
    tr = pd.read_csv(ROOT / "data" / "train.csv", usecols=usecols)
    tip = pd.read_csv(AREEB / "n30_oof.csv")
    assert tip["id"].is_unique
    assert tr["id"].is_unique
    m = tip.merge(tr, on="id", how="inner", suffixes=("", "_tr"))
    assert len(m) == len(tr) == 699960, f"merge size {len(m)}"
    # Provenance check: tip fold present
    assert "fold" in m.columns and m["fold"].nunique() >= 4
    y = m["is_fraud"].to_numpy(int)
    fold = m["fold"].to_numpy(int)
    s_tip = m["calibrated_oof"].to_numpy(float)
    zall = get_zones(m)
    report["zone"] = {
        "train_ZALL": int(zall.sum()),
        "train_ZALL_frauds": int(y[zall].sum()),
        "tip_already_bottom_band": None,
    }
    # Does tip OOF already put all ZALL below all non-ZALL?
    if zall.any() and (~zall).any():
        report["zone"]["tip_max_in_zone"] = float(s_tip[zall].max())
        report["zone"]["tip_min_out_zone"] = float(s_tip[~zall].min())
        report["zone"]["n_outzone_le_max_zone"] = int((s_tip[~zall] <= s_tip[zall].max()).sum())
        report["zone"]["tip_already_hard_separated"] = bool(
            s_tip[zall].max() < s_tip[~zall].min()
        )
    print("zone stats", report["zone"], flush=True)

    s_z = Zr(s_tip, zall, 2.0)
    # Fold gate
    folds = np.unique(fold)
    per = []
    ns = []
    pair_rows = []
    for f in folds:
        mask = fold == f
        b = auc_mw(y[mask], s_tip[mask])
        c = auc_mw(y[mask], s_z[mask])
        d = (c - b) * 1e5
        per.append(d)
        ns.append(int(mask.sum()))
        pr = mann_whitney_pair_delta(y[mask], s_tip[mask], s_z[mask])
        pr["fold"] = int(f)
        pr["delta_e5"] = float(d)
        pair_rows.append(pr)
        print(f"  fold{f}: Δe-5={d:+.4f} net_pairs={pr['net']:+.1f}", flush=True)
    per = np.asarray(per, float)
    ns = np.asarray(ns, float)
    wd = float(np.average(per, weights=ns))
    pos = int((per > 0).sum())
    print(f"wd={wd:+.4f} pos={pos}/{len(per)}; bootstrapping CI…", flush=True)
    ci_lo, ci_hi, ci_mean = stratified_row_bootstrap_delta(y, s_tip, s_z, fold, n_boot=800)

    loo = []
    for i in range(len(per)):
        mask = np.ones(len(per), dtype=bool)
        mask[i] = False
        loo.append(float(np.average(per[mask], weights=ns[mask])))

    verdict = "PASS" if (wd >= 8.0 and pos >= max(3, len(per) - 1) and ci_lo > 0) else "NO-GO"
    # For 5 folds require ≥3/4 style → use ≥3 positive (Codex said 3/4; with 5 folds use ≥4? Codex: 3/4 positive folds — for tip folds 0-4 that's 5 folds; use ≥4 of 5 to be strict, or ≥3. Codex said "3/4 positive folds" from Protocol-B. With 5 tip folds I'll use ≥4.)
    if len(per) == 5:
        verdict = "PASS" if (wd >= 8.0 and pos >= 4 and ci_lo > 0) else "NO-GO"
    elif len(per) == 4:
        verdict = "PASS" if (wd >= 8.0 and pos >= 3 and ci_lo > 0) else "NO-GO"

    report["result"] = {
        "name": "tip_vs_tip_hardZALL_penalty2",
        "weighted_delta_e5": wd,
        "positive_folds": pos,
        "n_folds": int(len(per)),
        "per_fold_delta_e5": per.tolist(),
        "loo_delta_e5": loo,
        "paired_ci95_e5_row_stratified": [ci_lo, ci_hi],
        "bootstrap_mean_e5": ci_mean,
        "base_auc_pooled": float(auc_mw(y, s_tip)),
        "cand_auc_pooled": float(auc_mw(y, s_z)),
        "pair_changes_by_fold": pair_rows,
        "verdict": verdict,
    }
    print("primary", report["result"]["verdict"], "ci", [ci_lo, ci_hi], flush=True)

    # Also on B2091 transport fold rows only (secondary)
    print("Secondary on B2091 transport folds…", flush=True)
    ztr = np.load(ROOT / "preds/v47_sovereign/sealed_b_fieldwise_char_likelihood_2091_transport.npz")
    assert np.array_equal(tr["id"].to_numpy()[ztr["row_indices"]], ztr["ids"]), "row_indices/id mismatch"
    tip_by_id = dict(zip(m["id"].to_numpy(), s_tip))
    z_by_id = dict(zip(tr["id"].to_numpy(), zall))
    y_by_id = dict(zip(tr["id"].to_numpy(), y))
    ids = ztr["ids"]
    s_tip_b = np.array([tip_by_id[int(i)] for i in ids])
    z_b = np.array([z_by_id[int(i)] for i in ids])
    y_b = np.array([y_by_id[int(i)] for i in ids])
    fold_b = ztr["fold"]
    s_zb = Zr(s_tip_b, z_b, 2.0)
    per_b, ns_b = [], []
    for f in np.unique(fold_b):
        mask = fold_b == f
        per_b.append((auc_mw(y_b[mask], s_zb[mask]) - auc_mw(y_b[mask], s_tip_b[mask])) * 1e5)
        ns_b.append(int(mask.sum()))
    per_b = np.asarray(per_b)
    ns_b = np.asarray(ns_b, float)
    wd_b = float(np.average(per_b, weights=ns_b))
    ci_lo_b, ci_hi_b, _ = stratified_row_bootstrap_delta(y_b, s_tip_b, s_zb, fold_b, n_boot=600)
    pos_b = int((per_b > 0).sum())
    verdict_b = "PASS" if (wd_b >= 8.0 and pos_b >= 3 and ci_lo_b > 0) else "NO-GO"
    report["result_on_b2091_transport_folds"] = {
        "weighted_delta_e5": wd_b,
        "positive_folds": pos_b,
        "per_fold_delta_e5": per_b.tolist(),
        "paired_ci95_e5_row_stratified": [ci_lo_b, ci_hi_b],
        "verdict": verdict_b,
    }

    # Test HOLD: tip+ZALL surgery
    te = pd.read_csv(ROOT / "data" / "test.csv")
    tip_te = pd.read_csv(AREEB / "submission.csv")
    tip_te = tip_te.set_index("id").loc[te["id"], "is_fraud"].to_numpy(float)
    z_te = get_zones(te)
    tip_z_te = Zr(tip_te, z_te, 2.0)
    report["test_surgery"] = {
        "test_ZALL": int(z_te.sum()),
        "tip_max_in_zone": float(tip_te[z_te].max()),
        "tip_min_out_zone": float(tip_te[~z_te].min()),
        "n_outzone_le_max_zone": int((tip_te[~z_te] <= tip_te[z_te].max()).sum()),
        "n_rank_changed": int((rankdata(tip_te) != rankdata(tip_z_te)).sum()),
        "spearman_vs_tip": float(pd.Series(tip_te).corr(pd.Series(tip_z_te), method="spearman")),
    }
    out_csv = OUT / "HOLD_tip95794_hard_ZALL.csv"
    pd.DataFrame({"id": te["id"], "is_fraud": tip_z_te}).to_csv(out_csv, index=False)
    report["hold_csv"] = str(out_csv)
    report["elapsed_sec"] = round(time.time() - t0, 2)
    report["codex_kill"] = {
        "need_wd_ge_8": wd >= 8.0,
        "need_pos": pos >= (4 if len(per) == 5 else 3),
        "need_ci_lo_pos": ci_lo > 0,
        "final": verdict,
    }

    LOG.write_text(json.dumps(report, indent=2))
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["result"], indent=2))
    print("secondary", report["result_on_b2091_transport_folds"])
    print("test_surgery", report["test_surgery"])
    print("verdict", verdict, "elapsed", report["elapsed_sec"])


if __name__ == "__main__":
    main()
