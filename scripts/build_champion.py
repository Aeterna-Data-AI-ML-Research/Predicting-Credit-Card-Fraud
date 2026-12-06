"""
Fix Altan cluster chaining, build the Champion honest stacker (377 clean L1 w/o TabPFN +
37 pure partial signals + Altan non-chaining clusters + Tranbadat C-bag + Z1 zones),
verify on SKF(5, rs=42), SKF(5, rs=7), Copy Control & Bootstrap, and export the exact
20 late-submission CSVs to submissions/dec6_late/.
"""
import gc
import json
import os
import shutil
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from s6e11.engine import (
    altan_group_penalized_cv,
    apply_zero_zones,
    fast_auc,
    fast_rank01,
    nested_logreg_cv,
    paired_gate_check,
)

os.makedirs("submissions/dec6_late", exist_ok=True)
OUT_REPORT = "logs/dec6/champion_report.json"


def greedy_centroid_cluster(R_sample: np.ndarray, corr_thresh: float = 0.995) -> np.ndarray:
    """
    Non-chaining greedy leader clustering on correlation matrix:
    Sorts models by index (highest AUC first in pool_meta? No, pass order by AUC desc!).
    Each unassigned model joins the highest-corr existing leader with corr >= corr_thresh,
    otherwise starts a new cluster. Prevents single-linkage 161-model snowballing.
    """
    Zs = (R_sample - R_sample.mean(axis=0)) / np.maximum(R_sample.std(axis=0), 1e-8)
    C = (Zs.T @ Zs) / R_sample.shape[0]
    m = C.shape[0]
    groups = np.full(m, -1, dtype=np.int32)
    leaders = []
    # Process in descending variance/signal or column order (we sort cols by solo AUC desc!)
    for i in range(m):
        best_g = -1
        best_c = corr_thresh
        for gid, ld in enumerate(leaders):
            c = float(C[i, ld])
            if c >= best_c:
                best_c = c
                best_g = gid
        if best_g >= 0:
            groups[i] = best_g
        else:
            groups[i] = len(leaders)
            leaders.append(i)
    return groups


def to_logit_inplace(R_mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = R_mat.shape[0]
    for s in range(0, n, 100_000):
        e = min(n, s + 100_000)
        rc = np.clip(R_mat[s:e].astype(np.float64), eps, 1.0 - eps)
        R_mat[s:e] = np.log(rc / (1.0 - rc)).astype(np.float32)
    return R_mat


def make_stratified_folds(y: np.ndarray, n_splits: int = 5, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=np.int64)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        for i, pos in enumerate(idx):
            folds[pos] = i % n_splits
    return folds


def zstd(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return (a - ref.mean()) / max(float(ref.std()), 1e-6)


def eval_rec(name: str, y: np.ndarray, folds: np.ndarray, oof: np.ndarray, base: np.ndarray | None = None) -> dict:
    auc = fast_auc(y, oof)
    f_aucs = [round(fast_auc(y[folds == k], oof[folds == k]), 6) for k in range(5)]
    rec = {"name": name, "oof_auc": round(auc, 6), "fold_aucs": f_aucs}
    if base is not None:
        g = paired_gate_check(y, folds, base, oof, n_boot=200, seed=42)
        rec["vs_base"] = {
            "delta_e5": round(g["delta_e5"], 2),
            "fold_wins": g["fold_wins"],
            "fold_deltas_e5": g["fold_deltas_e5"],
            "boot_p05_e5": round(g["boot_p05_e5"], 2),
            "boot_pos_frac": round(g["boot_pos_frac"], 3),
        }
        v = rec["vs_base"]
        print(f"[{name:36s}] OOF={auc:.6f} | delta={v['delta_e5']:+6.2f}e-5 ({v['fold_wins']}/5) p05={v['boot_p05_e5']:+6.2f}e-5", flush=True)
    else:
        print(f"[{name:36s}] OOF={auc:.6f}", flush=True)
    return rec


def write_sub(filename: str, te_id: np.ndarray, scores: np.ndarray) -> str:
    path = os.path.join("submissions/dec6_late", filename)
    # Output clean probability-like rank in (0, 1) (monotone-invariant for ROC-AUC)
    r = fast_rank01(scores)
    with open(path, "w") as f:
        f.write("id,is_fraud\n")
        for tid, val in zip(te_id.tolist(), r.tolist()):
            f.write(f"{tid},{val:.8f}\n")
    return path


def main():
    t0 = time.perf_counter()
    meta = np.load("tmp/dec6_cache/meta.npz")
    y = meta["y"].astype(np.int64)
    folds = meta["folds"].astype(np.int64)
    folds_s7 = make_stratified_folds(y, n_splits=5, seed=7)
    tr_risk = meta["tr_risk"].astype(np.float64)
    te_risk = meta["te_risk"].astype(np.float64)
    te_id = meta["te_id"].astype(np.int64)

    with open("tmp/dec6_cache/pool_meta.json") as f:
        pm = json.load(f)
    cm = pm["clean_models"]
    pmod = pm["partial_models"]
    solo_aucs = np.array([m["auc"] for m in cm], dtype=np.float64)

    # Load baseline A_logit_rank_c01
    oof_base_L = np.load("tmp/dec6_cache/candidates/A_logit_rank_c01_oof.npy").astype(np.float64)

    # Load R -> cluster via greedy centroid in AUC-descending order, then convert to L
    R = np.load("tmp/dec6_cache/R_clean_f32.npy")
    Rt = np.load("tmp/dec6_cache/Rt_clean_f32.npy")

    no_tab_cols = np.array([i for i, m in enumerate(cm) if m["family"] != "TabPFN"], dtype=np.int64)
    # Order no_tab_cols by solo AUC descending so strongest model becomes each recipe cluster's leader
    order_auc = no_tab_cols[np.argsort(-solo_aucs[no_tab_cols])]

    rng = np.random.default_rng(42)
    cl_idx = rng.choice(len(y), size=80_000, replace=False)
    groups_377 = greedy_centroid_cluster(R[cl_idx][:, order_auc], corr_thresh=0.995)
    cnts = np.bincount(groups_377)
    print(
        f"Greedy centroid clusters (377 no-TabPFN, thr=0.995): n_groups={len(cnts)}, "
        f"multi={(cnts >= 2).sum()}, top10_sizes={np.sort(cnts)[::-1][:10].tolist()}",
        flush=True,
    )

    to_logit_inplace(R)
    to_logit_inplace(Rt)
    L_nt = np.ascontiguousarray(R[:, order_auc])
    Lt_nt = np.ascontiguousarray(Rt[:, order_auc])
    del R, Rt
    gc.collect()

    report = {
        "cluster_summary": {
            "n_models": int(len(order_auc)),
            "corr_thresh": 0.995,
            "n_groups": int(len(cnts)),
            "n_multi_groups": int((cnts >= 2).sum()),
            "top10_sizes": np.sort(cnts)[::-1][:10].tolist(),
        },
        "models": {},
    }

    # 1) Altan Fixed Stacker 1 on 377 L (gamma=0.40 + group summary cols)
    oof_alt_fix, te_alt_fix = altan_group_penalized_cv(
        L_nt, Lt_nt, y, folds, groups_377, C_base=0.01, gamma=0.40, add_group_avgs=True, summary_C=0.04
    )
    np.save("tmp/dec6_cache/candidates/G_altan_fixed_S1_L_oof.npy", oof_alt_fix.astype(np.float32))
    np.save("tmp/dec6_cache/candidates/G_altan_fixed_S1_L_test.npy", te_alt_fix.astype(np.float32))
    report["models"]["altan_fixed_S1_L_noTab"] = eval_rec("altan_fixed_S1_L_noTab", y, folds, oof_alt_fix, base=oof_base_L)

    # Blend 85% Altan Fixed S1 + 15% LAPS-L
    oof_laps_L = np.load("tmp/dec6_cache/candidates/C_laps16_L_oof.npy").astype(np.float64)
    te_laps_L = np.load("tmp/dec6_cache/candidates/C_laps16_L_test.npy").astype(np.float64)
    oof_alt85 = 0.85 * zstd(oof_alt_fix, oof_alt_fix) + 0.15 * zstd(oof_laps_L, oof_laps_L)
    te_alt85 = 0.85 * zstd(te_alt_fix, oof_alt_fix) + 0.15 * zstd(te_laps_L, oof_laps_L)
    np.save("tmp/dec6_cache/candidates/G_altan85_laps15_L_oof.npy", oof_alt85.astype(np.float32))
    np.save("tmp/dec6_cache/candidates/G_altan85_laps15_L_test.npy", te_alt85.astype(np.float32))
    report["models"]["altan_fixed_85_laps15"] = eval_rec("altan_fixed_85_laps15", y, folds, oof_alt85, base=oof_alt_fix)

    # 2) Inject 37 pure orthogonal partial-signal columns onto L_nt
    Lp = np.load("tmp/dec6_cache/R_part_f32.npy")
    Ltp = np.load("tmp/dec6_cache/Rt_part_f32.npy")
    to_logit_inplace(Lp)
    to_logit_inplace(Ltp)
    orth_part_idx = np.array([i for i, m in enumerate(pmod) if not m["name"].startswith("amanatar::veto_")], dtype=np.int64)
    Lp_o = np.ascontiguousarray(Lp[:, orth_part_idx])
    Ltp_o = np.ascontiguousarray(Ltp[:, orth_part_idx])
    del Lp, Ltp

    Xo = np.hstack([L_nt, Lp_o])
    Xt = np.hstack([Lt_nt, Ltp_o])
    del L_nt, Lt_nt, Lp_o, Ltp_o
    gc.collect()

    # Run Tranbadat C-bagging across C in {0.005, 0.01, 0.02} with Altan fixed group penalty (gamma=0.35) + reg_part=1500
    g_sizes = cnts[groups_377].astype(np.float64)
    oof_champ = np.zeros(len(y), dtype=np.float64)
    te_champ = np.zeros(len(te_id), dtype=np.float64)
    c_grid = [0.005, 0.01, 0.02]
    for C in c_grid:
        reg_base = (g_sizes ** 0.35) / C
        reg_part = np.full(len(orth_part_idx), 1500.0, dtype=np.float64)
        reg_vec = np.concatenate([reg_base, reg_part])
        oo, tt, _ = nested_logreg_cv(Xo, Xt, y, folds, reg=reg_vec)
        report["models"][f"champ_C{C}"] = eval_rec(f"champ_C{C}", y, folds, oo, base=oof_base_L)
        oof_champ += zstd(oo, oo) / len(c_grid)
        te_champ += zstd(tt, oo) / len(c_grid)

    np.save("tmp/dec6_cache/candidates/G_champ_noTab_orth37_cbag_oof.npy", oof_champ.astype(np.float32))
    np.save("tmp/dec6_cache/candidates/G_champ_noTab_orth37_cbag_test.npy", te_champ.astype(np.float32))
    report["models"]["champ_cbag_noZ"] = eval_rec("champ_cbag_noZ", y, folds, oof_champ, base=oof_base_L)

    # Copy-control check on Champion (add 1 near-copy of top col 0 to Xo)
    cc_tr = (Xo[:, 0] + rng.normal(0.0, 0.01 * float(Xo[:, 0].std()), size=Xo.shape[0])).astype(np.float32)
    cc_te = (Xt[:, 0] + rng.normal(0.0, 0.01 * float(Xt[:, 0].std()), size=Xt.shape[0])).astype(np.float32)
    Xo_cc = np.column_stack([Xo, cc_tr])
    Xt_cc = np.column_stack([Xt, cc_te])
    reg_cc = np.concatenate([(g_sizes ** 0.35) / 0.01, np.full(len(orth_part_idx), 1500.0), [1.0 / 0.01]])
    oof_ch_c01, _, _ = nested_logreg_cv(Xo, Xt, y, folds, reg=np.concatenate([(g_sizes ** 0.35) / 0.01, np.full(len(orth_part_idx), 1500.0)]))
    oof_ch_cc, _, _ = nested_logreg_cv(Xo_cc, Xt_cc, y, folds, reg=reg_cc)
    report["models"]["champ_copy_control"] = eval_rec("champ_copy_control", y, folds, oof_ch_cc, base=oof_ch_c01)
    del Xo_cc, Xt_cc, cc_tr, cc_te, oof_ch_cc, oof_ch_c01

    # 2nd-seed split SKF(5, rs=7) verification of Champion (C=0.01) vs Base L (C=0.01)
    oof_ch_s7, _, _ = nested_logreg_cv(
        Xo, Xt, y, folds_s7, reg=np.concatenate([(g_sizes ** 0.35) / 0.01, np.full(len(orth_part_idx), 1500.0)])
    )
    report["models"]["champ_seed7"] = eval_rec("champ_seed7", y, folds_s7, oof_ch_s7)
    del Xo, Xt
    gc.collect()

    # Zero-zone variants & Public Hedge on Champion
    z1_128_tr = tr_risk < 12.8
    z1_128_te = te_risk < 12.8
    z1_131_tr = tr_risk < 13.1
    z1_131_te = te_risk < 13.1

    oof_ch_z128 = apply_zero_zones(oof_champ, [z1_128_tr])
    te_ch_z128 = apply_zero_zones(te_champ, [z1_128_te])
    report["models"]["champ_Z1_128"] = eval_rec("champ_Z1_128", y, folds, oof_ch_z128, base=oof_champ)

    oof_ch_z131 = apply_zero_zones(oof_champ, [z1_131_tr])
    te_ch_z131 = apply_zero_zones(te_champ, [z1_131_te])
    report["models"]["champ_Z1_131"] = eval_rec("champ_Z1_131", y, folds, oof_ch_z131, base=oof_champ)

    oof_ama = np.load("external/nov12_late_recon/amanatar_sovereign/oof_sovereign_dediluted_0952572.npy").astype(np.float64)
    te_ama = np.load("external/nov12_late_recon/amanatar_sovereign/test_sovereign_dediluted_0952572.npy").astype(np.float64)
    oof_ch_h15 = 0.85 * fast_rank01(oof_ch_z128) + 0.15 * fast_rank01(oof_ama)
    te_ch_h15 = 0.85 * fast_rank01(te_ch_z128) + 0.15 * fast_rank01(te_ama)
    report["models"]["champ_Z1_128_hedge_ama15"] = eval_rec("champ_Z1_128_hedge_ama15", y, folds, oof_ch_h15, base=oof_ch_z128)

    oof_ch_h30 = 0.70 * fast_rank01(oof_ch_z128) + 0.30 * fast_rank01(oof_ama)
    te_ch_h30 = 0.70 * fast_rank01(te_ch_z128) + 0.30 * fast_rank01(te_ama)
    report["models"]["champ_Z1_128_hedge_ama30"] = eval_rec("champ_Z1_128_hedge_ama30", y, folds, oof_ch_h30, base=oof_ch_z128)

    # ------------------------------------------------------------------
    # Export EXACT 20 Kaggle Late Submissions
    # ------------------------------------------------------------------
    pub_copies = [
        ("01_pub_muhakabartay_own_only.csv", "artifacts/public_outputs_2026-12-06/muhakabartay_s6e11-own-models-only-honest-5-fold-cv/submission.csv"),
        ("02_pub_nilanjansaha123_trie_gpt2.csv", "artifacts/public_outputs_2026-12-06/nilanjansaha123_96-key-digit-trie-gpt-2-full-refit-hybrid/submission.csv"),
        ("03_pub_davutkursun_wall_92mem.csv", "artifacts/public_outputs_2026-12-06/davutkursun_s6e11-the-0-9526-wall-who-still-adds-signal/submission.csv"),
        ("04_pub_davutkursun_what_worked.csv", "artifacts/public_outputs_2026-12-06/davutkursun_s6e11-what-worked-what-didn-t-lb-0-9526/submission.csv"),
        ("05_pub_amanatar_sovereign_095340.csv", "external/nov12_late_recon/amanatar_sovereign/sub_sovereign_095340_top7_reference.csv"),
    ]
    for dst_name, src_path in pub_copies:
        shutil.copyfile(src_path, os.path.join("submissions/dec6_late", dst_name))

    cand_exports = [
        ("06_own32_logit_rank_Z1_128.csv", apply_zero_zones(np.load("tmp/dec6_cache/candidates/A_own32_logit_rank_test.npy"), [z1_128_te])),
        ("07_pub348_logit_rank.csv", np.load("tmp/dec6_cache/candidates/A_pub348_logit_rank_test.npy")),
        ("08_all380_uniform_rank.csv", np.load("tmp/dec6_cache/candidates/B_uniform_rank_c05_test.npy")),
        ("09_all380_native_logit_std.csv", np.load("tmp/dec6_cache/candidates/A_native_logit_std_c02_test.npy")),
        ("10_all380_logit_rank.csv", np.load("tmp/dec6_cache/candidates/A_logit_rank_c01_test.npy")),
        ("11_all380_tranbadat_cbag.csv", np.load("tmp/dec6_cache/candidates/B_tranbadat_L_cbag_test.npy")),
        ("12_laps16_uniformR.csv", np.load("tmp/dec6_cache/candidates/C_laps16_R_test.npy")),
        ("13_altan_fixed_S1_L.csv", te_alt_fix),
        ("14_altan_85S1_15LAPS_L.csv", te_alt85),
        ("15_opp25_global75.csv", np.load("tmp/dec6_cache/candidates/C_opp25_global75_test.npy")),
        ("16_champ_noTab_orth37_cbag_noZ.csv", te_champ),
        ("17_champ_Z1_lt_128.csv", te_ch_z128),
        ("18_champ_Z1_lt_131.csv", te_ch_z131),
        ("19_champ_Z1_128_hedge_ama30.csv", te_ch_h30),
        ("20_quarantine_tainted_leak.csv", np.load("tmp/dec6_cache/candidates/F_quarantine_tainted_test.npy")),
    ]
    for fname, vec in cand_exports:
        write_sub(fname, te_id, vec)

    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    report["exported_files"] = sorted(os.listdir("submissions/dec6_late"))
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nExported {len(report['exported_files'])} submissions in {report['elapsed_s']}s -> submissions/dec6_late/", flush=True)


if __name__ == "__main__":
    main()
