#!/usr/bin/env python3
"""N29 lever suite — local NO_SUBMIT diagnostics only.

Levers:
  L1  Hard ZALL zone bottom-rank on B2091 OOF
  L2  Soft-zone / partial-zone variants on B2091
  L3  Clean rank-mix B2091⊕B2071⊕B2065 (± zones)
  L4  Tip OOF residual blends (global + disagreement-gated)
  L5  Tip-error stratum residual (pairs tip ranks wrong, B2091 right)
  L6  Support-distance gated residual
  L7  Test HOLD surgery artifacts (zone / residual) — write CSV only, no submit

Gate (Protocol-B style on folds 1–4): weighted Δe-5 ≥ +8, ≥3/4 positive,
paired 95% CI lower bound > 0.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path("/Volumes/pics/kaggle/cc/Predicting-Credit-Card-Fraud")
OUT_DIR = ROOT / "runs" / "lever_suite_n29"
LOG_JSON = ROOT / "logs" / "v47" / "codex_loop" / "LEVER_SUITE_N29_REPORT.json"
AREEB = ROOT / "artifacts" / "public_notebooks_2026-11-29" / "areebbb_s6e11-which-signals-rank-fraud-lb-0-95794"
CLEAN_FLAGS = [
    "is_new_merchant",
    "is_foreign_transaction",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


def U(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def get_zones(df: pd.DataFrame):
    # Matches v44 / public tip Z1–Z4 recipe (16,730 test ZALL).
    clean = (df["cvv_retry_count"].to_numpy() == 0) & (df["prior_disputes"].to_numpy() == 0)
    for f in CLEAN_FLAGS:
        clean &= df[f].to_numpy().astype(bool) == False
    risk = df["merchant_risk_score"].to_numpy(float)
    vel = df["velocity_score"].to_numpy(float)
    z1 = risk < 13.1
    z2 = (vel <= 4.1) & (risk <= 20.0)
    z3 = clean & (vel <= 4.1) & (risk <= 33.8)
    z4 = clean & (vel <= 6.0) & (risk <= 25.0)
    zall = z1 | z2 | z3 | z4
    return zall, {"Z1": z1, "Z2": z2, "Z3": z3, "Z4": z4, "Z34": z3 | z4}


def Zr(scores, zones, penalty: float = 2.0):
    r = U(scores).copy()
    r[zones] -= penalty
    return U(r)


def paired_ci_e5(deltas: np.ndarray, weights: np.ndarray | None = None, n_boot: int = 4000, seed: int = 2091):
    """Bootstrap CI over fold-level deltas.

    NOTE (Codex R102): resampling a handful of fold summaries is exploratory only;
    for promotion use stratified row-level bootstrap (see tip_vs_tip_zall_r102.py).
    """
    deltas = np.asarray(deltas, float)
    if weights is None:
        weights = np.ones_like(deltas)
    weights = np.asarray(weights, float)
    rng = np.random.default_rng(seed)
    n = len(deltas)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(np.average(deltas[idx], weights=weights[idx]))
    boots = np.asarray(boots)
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def fold_gate(y, base, cand, fold, name: str) -> dict:
    folds = np.unique(fold)
    per = []
    ns = []
    for f in folds:
        m = fold == f
        b = roc_auc_score(y[m], base[m])
        c = roc_auc_score(y[m], cand[m])
        per.append((c - b) * 1e5)
        ns.append(int(m.sum()))
    per = np.asarray(per, float)
    ns = np.asarray(ns, float)
    w = float(np.average(per, weights=ns))
    # leave-one-fold-out weighted means
    loo = []
    for i in range(len(per)):
        mask = np.ones(len(per), dtype=bool)
        mask[i] = False
        loo.append(float(np.average(per[mask], weights=ns[mask])))
    ci_lo, ci_hi = paired_ci_e5(per, ns)
    pos = int((per > 0).sum())
    pass_gate = (w >= 8.0) and (pos >= 3) and (ci_lo > 0)
    return {
        "name": name,
        "weighted_delta_e5": w,
        "positive_folds": pos,
        "n_folds": int(len(per)),
        "per_fold_delta_e5": per.tolist(),
        "loo_delta_e5": loo,
        "paired_ci95_e5": [ci_lo, ci_hi],
        "ci_method": "fold_summary_bootstrap_weighted_exploratory",
        "verdict": "PASS" if pass_gate else "NO-GO",
        "base_auc_pooled": float(roc_auc_score(y, base)),
        "cand_auc_pooled": float(roc_auc_score(y, cand)),
    }


def load_transport(path: Path):
    z = np.load(path)
    return {
        "ids": z["ids"].astype(np.int64),
        "fold": z["fold"].astype(np.int64),
        "control": z["control"].astype(float),
        "candidate": z["candidate"].astype(float),
        "row_indices": z["row_indices"].astype(np.int64),
    }


def write_test_csv(ids, scores, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "is_fraud": scores}).to_csv(path, index=False)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "lever_suite_n29_v1",
        "NO_SUBMIT": True,
        "SUBMIT_ARMED": False,
        "public_pin": 0.95794,
        "gate": "wd≥+8e-5, ≥3/4 pos, CI_lo>0 on B2091 transport folds 1–4",
        "levers": [],
        "artifacts": {},
    }

    print("Loading train + zones…")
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
    te = pd.read_csv(
        ROOT / "data" / "test.csv",
        usecols=[c for c in usecols if c != "is_fraud"],
    )
    y_all = tr["is_fraud"].to_numpy().astype(int)
    id_to_y = dict(zip(tr["id"].to_numpy(), y_all))
    zall_tr, zdict_tr = get_zones(tr)
    zall_te, zdict_te = get_zones(te)
    report["zone_counts"] = {
        "train_ZALL": int(zall_tr.sum()),
        "train_ZALL_frauds": int(y_all[zall_tr].sum()),
        "test_ZALL": int(zall_te.sum()),
        **{f"train_{k}": int(v.sum()) for k, v in zdict_tr.items()},
        **{f"test_{k}": int(v.sum()) for k, v in zdict_te.items()},
    }

    print("Loading B2091 / B2071 / B2065 transports…")
    b2091 = load_transport(ROOT / "preds/v47_sovereign/sealed_b_fieldwise_char_likelihood_2091_transport.npz")
    b2071 = load_transport(ROOT / "preds/v47_sovereign/sealed_b_sparse_lr_five_inner_2071_transport.npz")
    b2065 = load_transport(ROOT / "preds/v47_sovereign/sealed_b_multiscale_sparse_lr_2065_transport.npz")

    ids = b2091["ids"]
    fold = b2091["fold"]
    # Codex R102: assert row_indices ↔ id consistency before zone masks
    assert np.array_equal(tr["id"].to_numpy()[b2091["row_indices"]], ids), "B2091 row_indices/id mismatch"
    assert len(np.unique(ids)) == len(ids), "B2091 transport IDs not unique"
    y = np.array([id_to_y[int(i)] for i in ids], dtype=int)
    s2091 = b2091["candidate"]
    # zone mask on transport rows via row_indices
    z_rows = zall_tr[b2091["row_indices"]]

    # Sibling transports use different SKF seeds → partial ID overlap only.
    id2071 = {int(i): j for j, i in enumerate(b2071["ids"])}
    id2065 = {int(i): j for j, i in enumerate(b2065["ids"])}
    mix_mask = np.array([(int(i) in id2071 and int(i) in id2065) for i in ids], dtype=bool)
    report["clean_mix_overlap_n"] = int(mix_mask.sum())
    s2071_overlap = np.full(len(ids), np.nan)
    s2065_overlap = np.full(len(ids), np.nan)
    for k, i in enumerate(ids):
        if mix_mask[k]:
            s2071_overlap[k] = b2071["candidate"][id2071[int(i)]]
            s2065_overlap[k] = b2065["candidate"][id2065[int(i)]]

    # Map train id -> tip OOF
    print("Loading areeb n30_oof + support_distance…")
    tip_oof = pd.read_csv(AREEB / "n30_oof.csv")
    tip_map = tip_oof.set_index("id")["calibrated_oof"].to_dict()
    tip_xgb = tip_oof.set_index("id")["xgb_oof"].to_dict()
    tip_lm = tip_oof.set_index("id")["lm_oof"].to_dict()
    s_tip = np.array([float(tip_map[int(i)]) for i in ids])
    s_tip_xgb = np.array([float(tip_xgb[int(i)]) for i in ids])
    s_tip_lm = np.array([float(tip_lm[int(i)]) for i in ids])
    supp = pd.read_csv(AREEB / "n29_support_oof.csv")
    assert supp["id"].is_unique, "support OOF ids not unique"
    supp_map = supp.set_index("id")["support_distance"].to_dict()
    missing_supp = [int(i) for i in ids if int(i) not in supp_map]
    support_dist = np.array([float(supp_map[int(i)]) if int(i) in supp_map else np.nan for i in ids])
    report["support_join"] = {
        "n_transport": int(len(ids)),
        "n_missing_support_id": int(len(missing_supp)),
        "missing_support_ids_head": missing_supp[:10],
    }
    if len(missing_supp):
        # Explicit: do not silently coerce missing → 0
        support_dist = np.nan_to_num(support_dist, nan=0.0)
        report["support_join"]["missing_filled_with"] = 0.0
        report["support_join"]["warning"] = "missing support IDs filled with 0.0 after explicit count"

    def add(res: dict):
        report["levers"].append(res)
        print(
            f"  {res['name']}: wd={res['weighted_delta_e5']:+.4f}e-5 "
            f"pos={res['positive_folds']}/{res['n_folds']} "
            f"CI=[{res['paired_ci95_e5'][0]:+.3f},{res['paired_ci95_e5'][1]:+.3f}] "
            f"{res['verdict']}"
        )

    # ── L1 Hard ZALL ─────────────────────────────────────────
    print("L1 Hard ZALL…")
    add(fold_gate(y, s2091, Zr(s2091, z_rows, 2.0), fold, "L1_hard_ZALL_penalty2"))

    # ── L2 Soft / partial zones ──────────────────────────────
    print("L2 Soft / partial zones…")
    for pen in (0.25, 0.5, 1.0, 1.5):
        add(fold_gate(y, s2091, Zr(s2091, z_rows, pen), fold, f"L2_soft_ZALL_penalty{pen}"))
    for zname, zmask_all in zdict_tr.items():
        zm = zmask_all[b2091["row_indices"]]
        add(fold_gate(y, s2091, Zr(s2091, zm, 2.0), fold, f"L2_hard_{zname}_only"))

    # Zone only among low-score (already low risk) — push further down mid-risk zone rows
    pct = U(s2091)
    mid_zone = z_rows & (pct > 0.05) & (pct < 0.40)
    add(fold_gate(y, s2091, Zr(s2091, mid_zone, 2.0), fold, "L2_ZALL_midpercentile_only"))

    # Tiered confidence zones (v44 recipe)
    z1r = zdict_tr["Z1"][b2091["row_indices"]]
    z2r = zdict_tr["Z2"][b2091["row_indices"]]
    z34r = zdict_tr["Z34"][b2091["row_indices"]]
    tier = U(s2091).copy()
    tier = tier - 3.0 * z1r.astype(float)
    tier = tier - 2.0 * (z2r & ~z1r).astype(float)
    soft = z34r & ~(z1r | z2r)
    tier = tier - 0.5 * soft.astype(float)
    add(fold_gate(y, s2091, U(tier), fold, "L2_tiered_Z1_Z2_softZ34"))

    # ── L3 Clean rank mixes (overlap rows only; different SKF seeds) ──
    print("L3 Clean rank mixes on overlap…")
    if mix_mask.sum() > 100000:
        ids_m, fold_m, y_m = ids[mix_mask], fold[mix_mask], y[mix_mask]
        s2091_m = s2091[mix_mask]
        s2071_m = s2071_overlap[mix_mask]
        s2065_m = s2065_overlap[mix_mask]
        z_m = z_rows[mix_mask]
        r2091, r2071, r2065 = U(s2091_m), U(s2071_m), U(s2065_m)
        mix065 = 0.65 * r2091 + 0.20 * r2071 + 0.15 * r2065
        add(fold_gate(y_m, s2091_m, mix065, fold_m, "L3_rankmix_65_20_15_overlap"))
        mix_eq = (r2091 + r2071 + r2065) / 3.0
        add(fold_gate(y_m, s2091_m, mix_eq, fold_m, "L3_rankmix_equal_overlap"))
        mix_zone = Zr(mix065, z_m, 2.0)
        add(fold_gate(y_m, s2091_m, mix_zone, fold_m, "L3_rankmix_65_20_15_plus_ZALL_overlap"))
        report["L3_note"] = (
            "Overlap-only surrogate across different SKF seeds; "
            "public clean mix already scored 0.95095. Not tip-comparable."
        )
    else:
        report["L3_note"] = "Skipped — insufficient ID overlap across transports."

    # ── L4 Tip residual blends (OOF surrogate) ───────────────
    print("L4 Tip residual blends…")
    r_tip, r_own = U(s_tip), U(s2091)
    # Global residual onto tip — measures whether own helps tip ranking on labeled OOF
    for w in (0.002, 0.005, 0.01, 0.02, 0.05):
        cand = (1 - w) * r_tip + w * r_own
        add(fold_gate(y, s_tip, cand, fold, f"L4_tip_plus_own_w{w}"))
    # Own plus tip residual (clean base improvement from tip signal — contamination note)
    for w in (0.05, 0.10, 0.20, 0.35):
        cand = (1 - w) * r_own + w * r_tip
        add(fold_gate(y, s2091, cand, fold, f"L4_own_plus_tip_w{w}"))

    # Disagreement-gated: only blend where |rank diff| large
    d_rank = np.abs(r_tip - r_own)
    thr = np.quantile(d_rank, 0.90)
    gate = d_rank >= thr
    for w in (0.01, 0.05, 0.10):
        cand = r_tip.copy()
        cand[gate] = (1 - w) * r_tip[gate] + w * r_own[gate]
        add(fold_gate(y, s_tip, cand, fold, f"L4_disagreement90_tip_own_w{w}"))
        cand2 = r_own.copy()
        cand2[gate] = (1 - w) * r_own[gate] + w * r_tip[gate]
        add(fold_gate(y, s2091, cand2, fold, f"L4_disagreement90_own_tip_w{w}"))

    # Tip component ablations as residual onto B2091
    for label, scomp in (("tip_xgb", s_tip_xgb), ("tip_lm", s_tip_lm), ("tip_cal", s_tip)):
        for w in (0.05, 0.15):
            cand = (1 - w) * r_own + w * U(scomp)
            add(fold_gate(y, s2091, cand, fold, f"L4_own_plus_{label}_w{w}"))

    # ── L5 Tip-error stratum residual ────────────────────────
    print("L5 Tip-error stratum…")
    # Fold-local ranks: positive diff => own ranks fraud/rows higher than tip.
    r_own_f = np.zeros_like(s2091)
    r_tip_f = np.zeros_like(s_tip)
    for ff in np.unique(fold):
        m = fold == ff
        r_own_f[m] = U(s2091[m])
        r_tip_f[m] = U(s_tip[m])
    own_over_tip = np.clip(r_own_f - r_tip_f, 0, None)
    tip_over_own = np.clip(r_tip_f - r_own_f, 0, None)
    for w in (0.01, 0.05, 0.10, 0.25):
        cand = U(r_tip_f + w * own_over_tip)
        add(fold_gate(y, s_tip, cand, fold, f"L5_tip_plus_own_overrank_boost_w{w}"))
        cand2 = U(r_own_f + w * tip_over_own)
        add(fold_gate(y, s2091, cand2, fold, f"L5_own_plus_tip_overrank_boost_w{w}"))

    # Pairwise near-tie tip correction surrogate: among close tip percentiles, prefer own order
    print("L5b Near-tie tip reorder surrogate…")
    # Score = tip percentile + eps * (own - tip) when |own-tip| small? Actually:
    # candidate = tip + w * centered(own) but only reweight near-tie mass via soft gate
    near = np.abs(U(s_tip) - 0.5) < 0.15  # mid mass — weak proxy
    for w in (0.02, 0.05):
        cand = U(s_tip).copy()
        cand[near] = (1 - w) * U(s_tip)[near] + w * U(s2091)[near]
        add(fold_gate(y, s_tip, cand, fold, f"L5b_tip_midtails_own_w{w}"))

    # ── L6 Support-distance gated ────────────────────────────
    print("L6 Support-distance gated…")
    # support_distance > 0 marks support-ish rows in areeb notebook
    supp_pos = support_dist > 0
    report["support_rows_in_transport"] = int(supp_pos.sum())
    if supp_pos.sum() > 100:
        for w in (0.05, 0.15, 0.35):
            cand = U(s_tip).copy()
            cand[supp_pos] = (1 - w) * U(s_tip)[supp_pos] + w * U(s2091)[supp_pos]
            add(fold_gate(y, s_tip, cand, fold, f"L6_support_tip_own_w{w}"))
            cand2 = U(s2091).copy()
            cand2[supp_pos] = (1 - w) * U(s2091)[supp_pos] + w * U(s_tip)[supp_pos]
            add(fold_gate(y, s2091, cand2, fold, f"L6_support_own_tip_w{w}"))
    else:
        # continuous distance weight
        sd = support_dist
        sd_n = (sd - sd.min()) / (sd.max() - sd.min() + 1e-12)
        for w in (0.05, 0.15):
            cand = (1 - w * sd_n) * U(s_tip) + (w * sd_n) * U(s2091)
            add(fold_gate(y, s_tip, cand, fold, f"L6_supportdist_tip_own_w{w}"))

    # ── L7 Test HOLD surgery (no submit) ─────────────────────
    print("L7 Writing HOLD surgery CSVs (no submit)…")
    hold = pd.read_csv(
        ROOT / "artifacts/submission_review/HOLD_clean_fieldwise_char_likelihood_B2091_review.csv"
    )
    h_ids = hold["id"].to_numpy()
    h_s = hold["is_fraud"].to_numpy(dtype=float)
    assert np.array_equal(h_ids, te["id"].to_numpy()), "HOLD id order != test"
    h_zone = Zr(h_s, zall_te, 2.0)
    write_test_csv(h_ids, h_zone, OUT_DIR / "HOLD_B2091_hard_ZALL.csv")

    tip_te = pd.read_csv(AREEB / "submission.csv")
    tip_te = tip_te.set_index("id").loc[h_ids, tip_te.columns[-1]].to_numpy(dtype=float)
    # disagreement-gated tip⊕own 0.5% on test (already LB-known hurt; archive only)
    r_t, r_h = U(tip_te), U(h_s)
    d = np.abs(r_t - r_h)
    g = d >= np.quantile(d, 0.90)
    surg = r_t.copy()
    surg[g] = 0.995 * r_t[g] + 0.005 * r_h[g]
    write_test_csv(h_ids, U(surg), OUT_DIR / "HOLD_tip_disagreement90_own005.csv")
    # tip + L5-style boost from own overrank
    boost_te = np.clip(r_h - r_t, 0, None)
    surg2 = U(r_t + 0.05 * boost_te)
    write_test_csv(h_ids, surg2, OUT_DIR / "HOLD_tip_plus_own_overrank_w05.csv")

    report["artifacts"] = {
        "hold_b2091_zall": str(OUT_DIR / "HOLD_B2091_hard_ZALL.csv"),
        "hold_tip_disagree": str(OUT_DIR / "HOLD_tip_disagreement90_own005.csv"),
        "hold_tip_overrank": str(OUT_DIR / "HOLD_tip_plus_own_overrank_w05.csv"),
    }

    # Summary
    passes = [L for L in report["levers"] if L["verdict"] == "PASS"]
    report["n_levers"] = len(report["levers"])
    report["n_pass"] = len(passes)
    report["best_by_wd"] = sorted(report["levers"], key=lambda x: -x["weighted_delta_e5"])[:15]
    report["passes"] = passes
    report["elapsed_sec"] = round(time.time() - t0, 2)
    report["notes"] = [
        "Tip OOF blends are contaminated diagnostics (public tip lineage), not clean sovereignty.",
        "PASS on tip-base does NOT authorize submit; public tip already 0.95794 and tip⊕own LB hurt.",
        "Zone levers judged vs B2091 OOF; public tip notebooks already apply zones upstream.",
        "NO_SUBMIT=True throughout.",
    ]

    LOG_JSON.parent.mkdir(parents=True, exist_ok=True)
    LOG_JSON.write_text(json.dumps(report, indent=2))
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nDone. n={report['n_levers']} pass={report['n_pass']} elapsed={report['elapsed_sec']}s")
    print(f"Wrote {LOG_JSON}")
    if passes:
        print("PASSES:")
        for p in passes:
            print(f"  {p['name']} wd={p['weighted_delta_e5']:+.4f}")
    else:
        print("No lever passed Protocol-B-style gate.")


if __name__ == "__main__":
    main()
