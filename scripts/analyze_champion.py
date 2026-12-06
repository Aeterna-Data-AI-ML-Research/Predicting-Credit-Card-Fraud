#!/usr/bin/env python3
"""Exact champion diagnostics: family weight shares, top models, and rank-corr matrix."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_champion import greedy_centroid_cluster, to_logit_inplace
from s6e11.engine import fast_auc, fast_rank01, nested_logreg_cv

CACHE = ROOT / "tmp" / "dec6_cache"
LOGS = ROOT / "logs" / "dec6"


def read_sub_pred(path: Path) -> np.ndarray:
    preds = []
    with open(path, "r") as f:
        r = csv.reader(f)
        header = next(r)
        idx = len(header) - 1
        for row in r:
            preds.append(float(row[idx]))
    return np.asarray(preds, dtype=np.float64)


def main() -> None:
    t0 = time.time()
    meta = np.load(CACHE / "meta.npz")
    y = meta["y"].astype(np.int64)
    folds = meta["folds"].astype(np.int64)
    pool_meta = json.loads((CACHE / "pool_meta.json").read_text())

    cm = pool_meta["clean_models"]
    pmod = pool_meta["partial_models"]
    solo_aucs = np.array([m["auc"] for m in cm], dtype=np.float64)

    R = np.load(CACHE / "R_clean_f32.npy")
    no_tab_cols = np.array([i for i, m in enumerate(cm) if m["family"] != "TabPFN"], dtype=np.int64)
    order_auc = no_tab_cols[np.argsort(-solo_aucs[no_tab_cols])]

    rng = np.random.default_rng(42)
    cl_idx = rng.choice(len(y), size=80_000, replace=False)
    groups_377 = greedy_centroid_cluster(R[cl_idx][:, order_auc], corr_thresh=0.995)
    cnts = np.bincount(groups_377)

    to_logit_inplace(R)
    L_nt = np.ascontiguousarray(R[:, order_auc])
    del R

    Lp = np.load(CACHE / "R_part_f32.npy")
    to_logit_inplace(Lp)
    orth_part_idx = np.array(
        [i for i, m in enumerate(pmod) if not m["name"].startswith("amanatar::veto_")],
        dtype=np.int64,
    )
    Lp_o = np.ascontiguousarray(Lp[:, orth_part_idx])
    del Lp

    Xo = np.hstack([L_nt, Lp_o])
    del L_nt, Lp_o

    names = [cm[i]["name"] for i in order_auc] + [pmod[i]["name"] for i in orth_part_idx]
    families = [cm[i]["family"] for i in order_auc] + ["Partial_Signal"] * len(orth_part_idx)
    origins = [cm[i]["origin"] for i in order_auc] + ["partial"] * len(orth_part_idx)
    aucs = [float(cm[i]["auc"]) for i in order_auc] + [float(pmod[i]["auc"]) for i in orth_part_idx]

    C = 0.01
    g_sizes = cnts[groups_377].astype(np.float64)
    reg_base = (g_sizes ** 0.35) / C
    reg_part = np.full(len(orth_part_idx), 1500.0, dtype=np.float64)
    reg_vec = np.concatenate([reg_base, reg_part])

    dummy_te = np.zeros((1, Xo.shape[1]), dtype=np.float32)
    oof, _, coefs = nested_logreg_cv(Xo, dummy_te, y, folds, reg=reg_vec)
    oof_auc = fast_auc(y, oof)

    # Also check offline rank-blend of champ_Z1_lt_131 vs NativeLogitStd (0.94985 + 0.94984) on CV
    oof_champ_cbag = np.load(CACHE / "candidates" / "G_champ_noTab_orth37_cbag_oof.npy").astype(np.float64)
    oof_nat = np.load(CACHE / "candidates" / "A_native_logit_std_c02_oof.npy").astype(np.float64)
    tr_risk = meta["tr_risk"].astype(np.float64)
    from s6e11.engine import apply_zero_zones
    oof_champ_z131 = apply_zero_zones(oof_champ_cbag, [tr_risk < 13.1])
    oof_nat_z131 = apply_zero_zones(oof_nat, [tr_risk < 13.1])
    mix_tests = {}
    for w_n in [0.0, 0.25, 0.35, 0.50]:
        blend = (1.0 - w_n) * fast_rank01(oof_champ_z131) + w_n * fast_rank01(oof_nat_z131)
        mix_tests[f"w_nat_{w_n:.2f}"] = round(fast_auc(y, blend), 6)

    del Xo

    mean_w = coefs.mean(axis=0)
    abs_w = np.abs(mean_w)
    tot_abs = float(abs_w.sum())

    fam_summary = {}
    for j, fam in enumerate(families):
        d = fam_summary.setdefault(
            fam,
            {"count": 0, "sum_w": 0.0, "sum_abs_w": 0.0, "share_pct": 0.0, "n_pos": 0, "n_neg": 0},
        )
        d["count"] += 1
        d["sum_w"] += float(mean_w[j])
        d["sum_abs_w"] += float(abs_w[j])
        if mean_w[j] > 0:
            d["n_pos"] += 1
        else:
            d["n_neg"] += 1
    for fam, d in fam_summary.items():
        d["share_pct"] = round(100.0 * d["sum_abs_w"] / tot_abs, 2)
        d["sum_w"] = round(d["sum_w"], 5)
        d["sum_abs_w"] = round(d["sum_abs_w"], 5)

    origin_summary = {}
    for j, org in enumerate(origins):
        d = origin_summary.setdefault(org, {"count": 0, "sum_abs_w": 0.0, "sum_w": 0.0, "share_pct": 0.0})
        d["count"] += 1
        d["sum_w"] += float(mean_w[j])
        d["sum_abs_w"] += float(abs_w[j])
    for org, d in origin_summary.items():
        d["share_pct"] = round(100.0 * d["sum_abs_w"] / tot_abs, 2)
        d["sum_w"] = round(d["sum_w"], 5)
        d["sum_abs_w"] = round(d["sum_abs_w"], 5)

    top_idx = np.argsort(-abs_w)[:25]
    top_models = [
        {
            "name": names[i],
            "family": families[i],
            "origin": origins[i],
            "solo_auc": round(aucs[i], 6),
            "mean_w": round(float(mean_w[i]), 6),
            "share_pct": round(100.0 * float(abs_w[i]) / tot_abs, 2),
        }
        for i in top_idx
    ]
    top_pos = [
        {
            "name": names[i],
            "family": families[i],
            "origin": origins[i],
            "solo_auc": round(aucs[i], 6),
            "mean_w": round(float(mean_w[i]), 6),
            "share_pct": round(100.0 * float(abs_w[i]) / tot_abs, 2),
        }
        for i in np.argsort(-mean_w)[:15]
    ]

    sub_specs = [
        ("Champ_Z1_131 (0.94985)", ROOT / "submissions/dec6_late/18_champ_Z1_lt_131.csv"),
        ("NativeLogit (0.94984)", ROOT / "submissions/dec6_late/09_all380_native_logit_std.csv"),
        ("LogitRank (0.94980)", ROOT / "submissions/dec6_late/10_all380_logit_rank.csv"),
        ("Altan85_15 (0.94983)", ROOT / "submissions/dec6_late/14_altan_85S1_15LAPS_L.csv"),
        ("Own32_Z1 (0.94942)", ROOT / "submissions/dec6_late/06_own32_logit_rank_Z1_128.csv"),
        ("Nov7_PropRidge (0.94938)", ROOT / "submissions/nov07_ladder/sub_w2_pure_prop_ridge.csv"),
        ("Davut_Wall92 (0.94952)", ROOT / "submissions/dec6_late/03_pub_davutkursun_wall_92mem.csv"),
        ("Davut_WideZ12 (0.94926)", ROOT / "submissions/dec6_late/04_pub_davutkursun_what_worked.csv"),
        ("Amanatar (0.94852)", ROOT / "submissions/dec6_late/05_pub_amanatar_sovereign_095340.csv"),
        ("Hedge_Ama30 (0.94975)", ROOT / "submissions/dec6_late/19_champ_Z1_128_hedge_ama30.csv"),
        ("Quarantine_Leak (0.94840)", ROOT / "submissions/dec6_late/20_quarantine_tainted_leak.csv"),
        ("Nov30_PublicPeak (0.94609)", ROOT / "submissions/tip_refresh_2026-11-30/K_95801_full.csv"),
    ]
    ranks = []
    labels = []
    for label, p in sub_specs:
        r = fast_rank01(read_sub_pred(p)).astype(np.float64)
        r -= r.mean()
        r /= np.linalg.norm(r)
        ranks.append(r)
        labels.append(label)
    R_mat = np.column_stack(ranks)
    corr_mat = np.round(R_mat.T @ R_mat, 5).tolist()

    out = {
        "champ_c01_oof_auc": round(oof_auc, 6),
        "champ_vs_nativelogit_mix_oof": mix_tests,
        "total_abs_weight": round(tot_abs, 5),
        "family_weight_shares": fam_summary,
        "origin_weight_shares": origin_summary,
        "top25_by_abs_weight": top_models,
        "top15_positive_weight": top_pos,
        "corr_labels": labels,
        "spearman_corr_matrix": corr_mat,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (LOGS / "champion_diagnostics.json").write_text(json.dumps(out, indent=2))
    print(f"Done in {out['elapsed_s']}s | champ_C0.01 OOF={oof_auc:.6f}")
    print("Champ + NativeLogit mix OOF:", mix_tests)
    print("Origin shares:", origin_summary)
    print("Family shares:")
    for k, v in sorted(fam_summary.items(), key=lambda kv: -kv[1]["share_pct"]):
        print(f"  {k:18s}: count={v['count']:3d} share={v['share_pct']:5.2f}% sum_w={v['sum_w']:+.4f}")
    print("Top 12 positive weights:")
    for m in top_pos[:12]:
        print(f"  {m['name']:44s} fam={m['family']:14s} auc={m['solo_auc']:.5f} w={m['mean_w']:+.4f}")


if __name__ == "__main__":
    main()
