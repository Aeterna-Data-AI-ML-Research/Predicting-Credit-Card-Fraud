"""
Memory-clean 4-stage pure-NumPy experiment suite synthesizing S6E11 Private-LB winning strategies.
Keeps at most ONE (699960, 380) float32 matrix (~1.5 GB incl. test) in RAM at any instant -> ZERO swap.
"""
import gc
import json
import multiprocessing as mp
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from s6e11.engine import (
    altan_group_penalized_cv,
    apply_zero_zones,
    correlation_cluster,
    fast_auc,
    fast_rank01,
    laps_select_fold,
    nested_logreg_cv,
    norm_ppf,
    paired_gate_check,
)

os.makedirs("logs/dec6", exist_ok=True)
os.makedirs("tmp/dec6_cache/candidates", exist_ok=True)
REPORT_PATH = "logs/dec6/experiments_report.json"

_G = {}


def _laps_worker(task: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray, list]:
    fold, seed = task
    X_mat = _G["X"]
    Xt_mat = _G["Xt"]
    y = _G["y"]
    folds = _G["folds"]
    solo_aucs = _G["solo_aucs"]
    tr = folds != fold
    va = folds == fold
    va_p, te_p, ch = laps_select_fold(
        X_mat[tr],
        y[tr],
        X_mat[va],
        Xt_mat,
        max_steps=40,
        top_single=8,
        n_boot=60,
        alpha_grid=(0.03, 0.06, 0.12),
        seed=1000 * fold + seed,
        boot_frac=0.75,
        sub_n=100_000,
        win_rate_thresh=0.60,
        solo_aucs_hint=solo_aucs,
    )
    return fold, seed, va_p, te_p, ch


def make_stratified_folds(y: np.ndarray, n_splits: int = 5, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=np.int64)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        for i, pos in enumerate(idx):
            folds[pos] = i % n_splits
    return folds


def fold_aucs_list(y: np.ndarray, folds: np.ndarray, pred: np.ndarray) -> list[float]:
    return [round(fast_auc(y[folds == k], pred[folds == k]), 6) for k in range(int(folds.max()) + 1)]


def cand_exists(name: str) -> bool:
    return (
        os.path.exists(f"tmp/dec6_cache/candidates/{name}_oof.npy")
        and os.path.exists(f"tmp/dec6_cache/candidates/{name}_test.npy")
    )


def load_cand(name: str) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.load(f"tmp/dec6_cache/candidates/{name}_oof.npy").astype(np.float64),
        np.load(f"tmp/dec6_cache/candidates/{name}_test.npy").astype(np.float64),
    )


def save_cand(name: str, oof: np.ndarray, test: np.ndarray) -> None:
    np.save(f"tmp/dec6_cache/candidates/{name}_oof.npy", oof.astype(np.float32))
    np.save(f"tmp/dec6_cache/candidates/{name}_test.npy", test.astype(np.float32))


def to_logit_inplace(R_mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = R_mat.shape[0]
    for s in range(0, n, 100_000):
        e = min(n, s + 100_000)
        rc = np.clip(R_mat[s:e].astype(np.float64), eps, 1.0 - eps)
        R_mat[s:e] = np.log(rc / (1.0 - rc)).astype(np.float32)
    return R_mat


def to_probit_inplace(R_mat: np.ndarray) -> np.ndarray:
    for j in range(R_mat.shape[1]):
        R_mat[:, j] = norm_ppf(R_mat[:, j]).astype(np.float32)
    return R_mat


def build_safe_native_logits(
    O: np.ndarray, T: np.ndarray, Rt: np.ndarray, R: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    n_tr, m = O.shape
    N = np.empty_like(O, dtype=np.float32)
    Nt = np.empty_like(T, dtype=np.float32)
    grid_o = (np.arange(n_tr, dtype=np.float64) + 0.5) / n_tr
    stats = {"matched_prob": 0, "matched_logit": 0, "quantile_aligned": 0, "rank_to_logit": 0}
    for j in range(m):
        vo = O[:, j].astype(np.float64)
        vt = T[:, j].astype(np.float64)
        mn_o, mx_o = float(vo.min()), float(vo.max())
        mn_t, mx_t = float(vt.min()), float(vt.max())
        dm = abs(float(vo.mean() - vt.mean()))
        rs = abs(float(vo.std()) - float(vt.std())) / max(float(vo.std()), 1e-6)
        is_unif_o = mn_o >= 0.0 and mx_o <= 1.0 and abs(float(vo.mean()) - 0.5) < 0.03 and abs(float(vo.std()) - 0.2886) < 0.02
        is_unif_t = mn_t >= 0.0 and mx_t <= 1.0 and abs(float(vt.mean()) - 0.5) < 0.03 and abs(float(vt.std()) - 0.2886) < 0.02

        if is_unif_o and is_unif_t:
            ro_c = np.clip(R[:, j].astype(np.float64), 1e-6, 1.0 - 1e-6)
            rt_c = np.clip(Rt[:, j].astype(np.float64), 1e-6, 1.0 - 1e-6)
            N[:, j] = np.log(ro_c / (1.0 - ro_c)).astype(np.float32)
            Nt[:, j] = np.log(rt_c / (1.0 - rt_c)).astype(np.float32)
            stats["rank_to_logit"] += 1
        elif (mn_o >= 0.0 and mx_o <= 1.0) and (mn_t >= 0.0 and mx_t <= 1.0) and (not is_unif_o) and (not is_unif_t) and dm <= 0.05 and rs <= 0.15:
            vo_c = np.clip(vo, 1e-6, 1.0 - 1e-6)
            vt_c = np.clip(vt, 1e-6, 1.0 - 1e-6)
            N[:, j] = np.log(vo_c / (1.0 - vo_c)).astype(np.float32)
            Nt[:, j] = np.log(vt_c / (1.0 - vt_c)).astype(np.float32)
            stats["matched_prob"] += 1
        elif (mn_o < 0.0 or mx_o > 1.0) and (mn_t < 0.0 or mx_t > 1.0) and dm <= 0.10 and rs <= 0.15:
            N[:, j] = vo.astype(np.float32)
            Nt[:, j] = vt.astype(np.float32)
            stats["matched_logit"] += 1
        else:
            if mn_o >= 0.0 and mx_o <= 1.0 and not is_unif_o:
                vo = np.log(np.clip(vo, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(vo, 1e-6, 1.0 - 1e-6)))
            elif is_unif_o:
                ro_c = np.clip(R[:, j].astype(np.float64), 1e-6, 1.0 - 1e-6)
                vo = np.log(ro_c / (1.0 - ro_c))
            N[:, j] = vo.astype(np.float32)
            Nt[:, j] = np.interp(Rt[:, j].astype(np.float64), grid_o, np.sort(vo)).astype(np.float32)
            stats["quantile_aligned"] += 1
    return N, Nt, stats


def eval_record(
    name: str,
    y: np.ndarray,
    folds: np.ndarray,
    oof: np.ndarray,
    base_oof: np.ndarray | None = None,
    extra: dict | None = None,
    n_boot: int = 200,
) -> dict:
    auc = fast_auc(y, oof)
    rec = {
        "name": name,
        "oof_auc": round(auc, 6),
        "fold_aucs": fold_aucs_list(y, folds, oof),
    }
    if base_oof is not None:
        g = paired_gate_check(y, folds, base_oof, oof, n_boot=n_boot, seed=42)
        rec["vs_base"] = {
            "delta_e5": round(g["delta_e5"], 2),
            "fold_wins": g["fold_wins"],
            "fold_deltas_e5": g["fold_deltas_e5"],
            "boot_p05_e5": round(g["boot_p05_e5"], 2),
            "boot_pos_frac": round(g["boot_pos_frac"], 3),
        }
    if extra:
        rec.update(extra)
    msg = f"[{name:34s}] OOF={auc:.6f}"
    if "vs_base" in rec:
        v = rec["vs_base"]
        msg += f" | delta={v['delta_e5']:+6.2f}e-5 ({v['fold_wins']}/5) p05={v['boot_p05_e5']:+6.2f}e-5"
    print(msg, flush=True)
    return rec


def run_laps_parallel(X: np.ndarray, Xt: np.ndarray, y: np.ndarray, folds: np.ndarray, solo_aucs: np.ndarray, label: str, n_seeds: int = 16, n_workers: int = 3) -> tuple[np.ndarray, np.ndarray, dict]:
    t0 = time.perf_counter()
    _G["X"] = X
    _G["Xt"] = Xt
    _G["y"] = y
    _G["folds"] = folds
    _G["solo_aucs"] = solo_aucs

    n_tr = len(y)
    n_te = Xt.shape[0]
    n_folds = int(folds.max()) + 1
    tasks = [(k, s) for k in range(n_folds) for s in range(n_seeds)]
    oof_seeds = np.zeros((n_seeds, n_tr), dtype=np.float64)
    test_seeds = np.zeros((n_seeds, n_te), dtype=np.float64)
    step_counts = []
    pick_counts = {}

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for fold, seed, va_p, te_p, ch in pool.imap_unordered(_laps_worker, tasks):
            oof_seeds[seed, folds == fold] = va_p
            test_seeds[seed] += te_p / n_folds
            step_counts.append(len(ch))
            for col_idx, _a in ch:
                pick_counts[col_idx] = pick_counts.get(col_idx, 0) + 1
    _G.clear()

    oof_avg = np.zeros(n_tr, dtype=np.float64)
    test_avg = np.zeros(n_te, dtype=np.float64)
    for s in range(n_seeds):
        oof_avg += fast_rank01(oof_seeds[s]) / n_seeds
        test_avg += fast_rank01(test_seeds[s]) / n_seeds

    top_picks = sorted(pick_counts.items(), key=lambda kv: -kv[1])[:15]
    info = {
        "mode": label,
        "n_seeds": n_seeds,
        "mean_steps": round(float(np.mean(step_counts)), 2),
        "min_steps": int(np.min(step_counts)),
        "max_steps": int(np.max(step_counts)),
        "single_seed_oof_mean": round(float(np.mean([fast_auc(y, oof_seeds[s]) for s in range(n_seeds)])), 6),
        "top_picks_col_counts": top_picks,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"LAPS({label}, {n_seeds} seeds) finished in {info['elapsed_s']}s | "
        f"steps={info['min_steps']}..{info['max_steps']} (mean {info['mean_steps']}) | "
        f"1-seed mean={info['single_seed_oof_mean']:.6f} -> 16-seed OOF={fast_auc(y, oof_avg):.6f}",
        flush=True,
    )
    return oof_avg, test_avg, info


def zstd(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return (a - ref.mean()) / max(float(ref.std()), 1e-6)


def main():
    t_all = time.perf_counter()
    report = {"meta": {}, "sections": {}}

    def flush_report():
        with open(REPORT_PATH, "w") as f:
            json.dump(report, f, indent=2)

    meta = np.load("tmp/dec6_cache/meta.npz")
    y = meta["y"].astype(np.int64)
    folds = meta["folds"].astype(np.int64)
    folds_s7 = make_stratified_folds(y, n_splits=5, seed=7)

    tr_risk = meta["tr_risk"].astype(np.float64)
    te_risk = meta["te_risk"].astype(np.float64)
    tr_vel = meta["tr_vel"].astype(np.float64)
    te_vel = meta["te_vel"].astype(np.float64)
    tr_cvv = meta["tr_cvv"].astype(np.int64)
    te_cvv = meta["te_cvv"].astype(np.int64)
    tr_disp = meta["tr_disp"].astype(np.int64)
    te_disp = meta["te_disp"].astype(np.int64)
    tr_flag = meta["tr_flag"].astype(bool)
    te_flag = meta["te_flag"].astype(bool)

    with open("tmp/dec6_cache/pool_meta.json") as f:
        pm = json.load(f)
    cm = pm["clean_models"]
    pmod = pm["partial_models"]
    solo_aucs = np.array([m["auc"] for m in cm], dtype=np.float64)

    report["meta"] = {
        "n_train": int(len(y)),
        "n_test": int(len(te_risk)),
        "n_clean": len(cm),
        "n_own": sum(1 for m in cm if m["origin"] == "own"),
        "n_public": sum(1 for m in cm if m["origin"] == "public"),
        "n_partial": len(pmod),
        "n_quarantine": len(pm["quarantine_models"]),
    }

    # ==================================================================
    # STAGE 1: ONLY LogitRank (L, Lt) in RAM (~1.5 GB)
    # ==================================================================
    print("\n=== STAGE 1: LOGIT-RANK (L) EXPERIMENTS ===", flush=True)
    t1 = time.perf_counter()
    L = np.load("tmp/dec6_cache/R_clean_f32.npy")
    Lt = np.load("tmp/dec6_cache/Rt_clean_f32.npy")

    # Compute clusters & top10 proxy from R BEFORE converting R -> L in-place!
    rng_cl = np.random.default_rng(42)
    cl_idx = rng_cl.choice(len(y), size=80_000, replace=False)
    groups = correlation_cluster(L[cl_idx], corr_thresh=0.992)
    n_groups = int(groups.max()) + 1
    n_multi = int((np.bincount(groups) >= 2).sum())
    top10_cols = np.argsort(-solo_aucs)[:10]
    top10_proxy = L[:, top10_cols].mean(axis=1).astype(np.float64)

    to_logit_inplace(L)
    to_logit_inplace(Lt)
    print(f"Stage 1 L ready in {time.perf_counter()-t1:.2f}s | clusters={n_groups} ({n_multi} multi)", flush=True)

    secA = {}
    if cand_exists("A_logit_rank_c01"):
        oof_L_c01, te_L_c01 = load_cand("A_logit_rank_c01")
    else:
        oof_L_c01, te_L_c01, _ = nested_logreg_cv(L, Lt, y, folds, reg=1.0 / 0.01)
        save_cand("A_logit_rank_c01", oof_L_c01, te_L_c01)
    secA["all_380_logit_rank_c01"] = eval_record("all_380_logit_rank_c01", y, folds, oof_L_c01)

    # Copy control
    rng_cc = np.random.default_rng(42)
    cc_tr = (L[:, 0] + rng_cc.normal(0.0, 0.01 * float(L[:, 0].std()), size=L.shape[0])).astype(np.float32)
    cc_te = (Lt[:, 0] + rng_cc.normal(0.0, 0.01 * float(Lt[:, 0].std()), size=Lt.shape[0])).astype(np.float32)
    L_cc = np.column_stack([L, cc_tr])
    Lt_cc = np.column_stack([Lt, cc_te])
    oof_cc, _, _ = nested_logreg_cv(L_cc, Lt_cc, y, folds, reg=1.0 / 0.01)
    secA["copy_control_L_c01"] = eval_record("copy_control_L_c01", y, folds, oof_cc, base_oof=oof_L_c01)
    del L_cc, Lt_cc, cc_tr, cc_te, oof_cc

    own_idx = np.array([i for i, m in enumerate(cm) if m["origin"] == "own"], dtype=np.int64)
    pub_idx = np.array([i for i, m in enumerate(cm) if m["origin"] == "public"], dtype=np.int64)
    if cand_exists("A_own32_logit_rank"):
        oof_own_L, te_own_L = load_cand("A_own32_logit_rank")
    else:
        oof_own_L, te_own_L, _ = nested_logreg_cv(L[:, own_idx], Lt[:, own_idx], y, folds, reg=1.0 / 0.01)
        save_cand("A_own32_logit_rank", oof_own_L, te_own_L)
    secA["own_32_logit_rank_c01"] = eval_record("own_32_logit_rank_c01", y, folds, oof_own_L, base_oof=oof_L_c01)

    if cand_exists("A_pub348_logit_rank"):
        oof_pub_L, te_pub_L = load_cand("A_pub348_logit_rank")
    else:
        oof_pub_L, te_pub_L, _ = nested_logreg_cv(L[:, pub_idx], Lt[:, pub_idx], y, folds, reg=1.0 / 0.01)
        save_cand("A_pub348_logit_rank", oof_pub_L, te_pub_L)
    secA["public_348_logit_rank_c01"] = eval_record("public_348_logit_rank_c01", y, folds, oof_pub_L, base_oof=oof_L_c01)

    true_lm_names = {
        "yukuo14::gpt2_variantB", "v4p::quey_gen", "megayak::target_first_lm",
        "davut::lm_gpt2_seed2027", "goodpjw::gpt2_seed2026", "masaya::gpt2_tf",
        "amanatar_q17::lm7_5fold", "own::gpt2_bidir_fixed", "own::gpt2_3ep_5f",
        "own::gpt2_rev_5f", "dariush::gx_target_first_lm",
        "own::v43ot_l7_R2_bayes_lse", "own::v43ot_l7_R2_minus_R3_curv",
        "own::v43ot_gpt2_R2_bayes_lse", "own::v43ot_gpt2_R2_minus_R3_curv",
    }
    loo_specs = {
        "minus_true_GPT2_LMs": [i for i, m in enumerate(cm) if m["name"] not in true_lm_names],
        "minus_all_GPT2_and_GBGPT2": [
            i for i, m in enumerate(cm) if (m["name"] not in true_lm_names) and ("gpt2" not in m["name"].lower())
        ],
        "minus_NN_and_Transformer": [
            i for i, m in enumerate(cm) if m["family"] not in ("Neural_Net", "Transformer")
        ],
        "minus_TabPFN": [i for i, m in enumerate(cm) if m["family"] != "TabPFN"],
        "minus_EBM": [i for i, m in enumerate(cm) if m["family"] != "EBM"],
        "minus_GLM_Linear": [i for i, m in enumerate(cm) if m["family"] != "GLM_Linear"],
    }
    for label, keep_cols in loo_specs.items():
        kc = np.array(keep_cols, dtype=np.int64)
        X_sub = L[:, kc].copy()
        Xt_sub = Lt[:, kc].copy()
        oof_loo, _, _ = nested_logreg_cv(X_sub, Xt_sub, y, folds, reg=1.0 / 0.01)
        secA[label] = eval_record(
            label, y, folds, oof_loo, base_oof=oof_L_c01, extra={"n_kept": int(len(kc)), "n_dropped": int(len(cm) - len(kc))}
        )
        del X_sub, Xt_sub, oof_loo

    # Section B (L part): C-sweep, Tranbadat C-bag, seed7 check
    secB = {}
    L_cbag_oof = np.zeros(len(y), dtype=np.float64)
    L_cbag_te = np.zeros(Lt.shape[0], dtype=np.float64)
    c_grid_L = [0.002, 0.005, 0.01, 0.02, 0.05]
    for C in c_grid_L:
        if C == 0.01:
            oo, tt = oof_L_c01, te_L_c01
        else:
            oo, tt, _ = nested_logreg_cv(L, Lt, y, folds, reg=1.0 / C)
            secB[f"logit_rank_c{C}"] = eval_record(f"logit_rank_c{C}", y, folds, oo, base_oof=oof_L_c01)
        L_cbag_oof += zstd(oo, oo) / len(c_grid_L)
        L_cbag_te += zstd(tt, oo) / len(c_grid_L)
    save_cand("B_tranbadat_L_cbag", L_cbag_oof, L_cbag_te)
    secB["tranbadat_L_cbag"] = eval_record("tranbadat_L_cbag", y, folds, L_cbag_oof, base_oof=oof_L_c01)

    oof_L_s7, _, _ = nested_logreg_cv(L, Lt, y, folds_s7, reg=1.0 / 0.01)
    secB["seed7_check"] = {"logit_rank_c01_s7": round(fast_auc(y, oof_L_s7), 6)}

    # Section C (L part): Altan S1 on L + 16-seed LAPS on L
    secC = {"cluster_info": {"corr_thresh": 0.992, "n_groups": n_groups, "n_multi_groups": n_multi}}
    oof_alt_L, te_alt_L = altan_group_penalized_cv(
        L, Lt, y, folds, groups, C_base=0.01, gamma=1.0, add_group_avgs=True, summary_C=0.03
    )
    save_cand("C_altan_s1_L", oof_alt_L, te_alt_L)
    secC["altan_s1_logitL"] = eval_record("altan_s1_logitL", y, folds, oof_alt_L, base_oof=oof_L_c01)

    oof_laps_L, te_laps_L, info_laps_L = run_laps_parallel(L, Lt, y, folds, solo_aucs, "L", n_seeds=16, n_workers=3)
    save_cand("C_laps16_L", oof_laps_L, te_laps_L)
    secC["laps16_logitL"] = eval_record("laps16_logitL", y, folds, oof_laps_L, base_oof=oof_L_c01, extra=info_laps_L)

    # Section F (L part): Quarantine leak reproduction
    secF = {}
    Oq = np.load("tmp/dec6_cache/O_quar_f32.npy")
    Tq = np.load("tmp/dec6_cache/T_quar_f32.npy")
    for j in range(Oq.shape[1]):
        Oq[:, j] = fast_rank01(Oq[:, j]).astype(np.float32)
        Tq[:, j] = fast_rank01(Tq[:, j]).astype(np.float32)
    to_logit_inplace(Oq)
    to_logit_inplace(Tq)
    L_with_q = np.hstack([L, Oq])
    Lt_with_q = np.hstack([Lt, Tq])
    n_quar = Oq.shape[1]
    del Oq, Tq
    oof_quar_mix, te_quar_mix, _ = nested_logreg_cv(L_with_q, Lt_with_q, y, folds, reg=1.0 / 0.01)
    save_cand("F_quarantine_tainted", oof_quar_mix, te_quar_mix)
    secF["quarantine_tainted_L_c01"] = eval_record(
        "quarantine_tainted_L_c01", y, folds, oof_quar_mix, base_oof=oof_L_c01, extra={"n_quar": int(n_quar)}
    )
    del L_with_q, Lt_with_q, L, Lt
    gc.collect()

    report["sections"]["A_pool_and_family_loo"] = secA
    report["sections"]["B_scales_and_tranbadat"] = secB
    report["sections"]["C_winning_stackers"] = secC
    report["sections"]["F_public_hedge_and_quarantine"] = secF
    flush_report()

    # ==================================================================
    # STAGE 2: ONLY UniformRank (R) -> ProbitRank (P) in RAM (~1.5 GB)
    # ==================================================================
    print("\n=== STAGE 2: UNIFORM RANK (R), LAPS-R & PROBIT-RANK (P) ===", flush=True)
    R = np.load("tmp/dec6_cache/R_clean_f32.npy")
    Rt = np.load("tmp/dec6_cache/Rt_clean_f32.npy")

    oof_laps_R, te_laps_R, info_laps_R = run_laps_parallel(R, Rt, y, folds, solo_aucs, "R", n_seeds=16, n_workers=3)
    save_cand("C_laps16_R", oof_laps_R, te_laps_R)

    # Center R -> R - 0.5 in-place for UniformRank LR
    R -= 0.5
    Rt -= 0.5
    oof_R_c05, te_R_c05, _ = nested_logreg_cv(R, Rt, y, folds, reg=1.0 / 0.05)
    save_cand("B_uniform_rank_c05", oof_R_c05, te_R_c05)
    secB["uniform_rank_c05"] = eval_record("uniform_rank_c05", y, folds, oof_R_c05, base_oof=oof_L_c01)
    secC["laps16_uniformR"] = eval_record("laps16_uniformR", y, folds, oof_laps_R, base_oof=oof_R_c05, extra=info_laps_R)

    oof_alt_R, te_alt_R = altan_group_penalized_cv(
        R, Rt, y, folds, groups, C_base=0.05, gamma=1.0, add_group_avgs=True, summary_C=0.10
    )
    save_cand("C_altan_s1_R", oof_alt_R, te_alt_R)
    secC["altan_s1_uniformR"] = eval_record("altan_s1_uniformR", y, folds, oof_alt_R, base_oof=oof_R_c05)

    # Restore R + 0.5 and convert to Probit in-place
    R += 0.5
    Rt += 0.5
    to_probit_inplace(R)
    to_probit_inplace(Rt)
    oof_P_c02, te_P_c02, _ = nested_logreg_cv(R, Rt, y, folds, reg=1.0 / 0.02)
    save_cand("B_probit_rank_c02", oof_P_c02, te_P_c02)
    secB["probit_rank_c02"] = eval_record("probit_rank_c02", y, folds, oof_P_c02, base_oof=oof_L_c01)
    del R, Rt
    gc.collect()
    flush_report()

    # ==================================================================
    # STAGE 3: ONLY NativeLogit (N, Nt) in RAM (~1.5 GB) + Partial (150 MB)
    # ==================================================================
    print("\n=== STAGE 3: NATIVE LOGIT (N), OPPENHEIMER, GTULI & PARTIAL ===", flush=True)
    O = np.load("tmp/dec6_cache/O_clean_f32.npy")
    T = np.load("tmp/dec6_cache/T_clean_f32.npy")
    R_tmp = np.load("tmp/dec6_cache/R_clean_f32.npy")
    Rt_tmp = np.load("tmp/dec6_cache/Rt_clean_f32.npy")
    N, Nt, scale_stats = build_safe_native_logits(O, T, Rt_tmp, R_tmp)
    report["meta"]["scale_stats"] = scale_stats
    del O, T, R_tmp, Rt_tmp
    gc.collect()
    print(f"NativeLogit N ready | scale_stats={scale_stats}", flush=True)

    if cand_exists("A_native_logit_std_c02"):
        oof_N_c02s, te_N_c02s = load_cand("A_native_logit_std_c02")
    else:
        oof_N_c02s, te_N_c02s, _ = nested_logreg_cv(N, Nt, y, folds, reg=1.0 / 0.02, standardize_in_fold=True)
        save_cand("A_native_logit_std_c02", oof_N_c02s, te_N_c02s)
    secA["all_380_native_logit_std_c02"] = eval_record(
        "all_380_native_logit_std_c02", y, folds, oof_N_c02s, base_oof=oof_L_c01
    )

    if cand_exists("A_own32_native_std"):
        oof_own_Ns, te_own_Ns = load_cand("A_own32_native_std")
    else:
        oof_own_Ns, te_own_Ns, _ = nested_logreg_cv(N[:, own_idx], Nt[:, own_idx], y, folds, reg=1.0 / 0.02, standardize_in_fold=True)
        save_cand("A_own32_native_std", oof_own_Ns, te_own_Ns)
    secA["own_32_native_std_c02"] = eval_record("own_32_native_std_c02", y, folds, oof_own_Ns, base_oof=oof_own_L)

    oof_pub_Ns, _, _ = nested_logreg_cv(N[:, pub_idx], Nt[:, pub_idx], y, folds, reg=1.0 / 0.02, standardize_in_fold=True)
    secA["public_348_native_std_c02"] = eval_record("public_348_native_std_c02", y, folds, oof_pub_Ns, base_oof=oof_N_c02s)
    del oof_pub_Ns

    oof_N_raw, _, _ = nested_logreg_cv(N, Nt, y, folds, reg=1.0 / 0.005)
    secB["native_logit_raw_c005"] = eval_record("native_logit_raw_c005", y, folds, oof_N_raw, base_oof=oof_L_c01)
    del oof_N_raw

    N_cbag_oof = np.zeros(len(y), dtype=np.float64)
    N_cbag_te = np.zeros(Nt.shape[0], dtype=np.float64)
    c_grid_N = [0.01, 0.02, 0.05]
    for C in c_grid_N:
        if C == 0.02:
            oo, tt = oof_N_c02s, te_N_c02s
        else:
            oo, tt, _ = nested_logreg_cv(N, Nt, y, folds, reg=1.0 / C, standardize_in_fold=True)
            secB[f"native_logit_std_c{C}"] = eval_record(f"native_logit_std_c{C}", y, folds, oo, base_oof=oof_N_c02s)
        N_cbag_oof += zstd(oo, oo) / len(c_grid_N)
        N_cbag_te += zstd(tt, oo) / len(c_grid_N)
    save_cand("B_tranbadat_Nstd_cbag", N_cbag_oof, N_cbag_te)
    secB["tranbadat_Nstd_cbag"] = eval_record("tranbadat_Nstd_cbag", y, folds, N_cbag_oof, base_oof=oof_N_c02s)

    oof_N_s7, _, _ = nested_logreg_cv(N, Nt, y, folds_s7, reg=1.0 / 0.02, standardize_in_fold=True)
    secB["seed7_check"]["native_std_c02_s7"] = round(fast_auc(y, oof_N_s7), 6)
    secB["seed7_check"]["delta_N_vs_L_s7_e5"] = round((fast_auc(y, oof_N_s7) - secB["seed7_check"]["logit_rank_c01_s7"]) * 1e5, 2)
    del oof_N_s7

    # Altan S1 on NativeLogit (fold-safe global standardization by label-free N stats)
    mu_n = N.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd_n = np.maximum(N.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    N -= mu_n
    N /= sd_n
    Nt -= mu_n
    Nt /= sd_n
    oof_alt_N, te_alt_N = altan_group_penalized_cv(
        N, Nt, y, folds, groups, C_base=0.02, gamma=1.0, add_group_avgs=True, summary_C=0.05
    )
    save_cand("C_altan_s1_Nstd", oof_alt_N, te_alt_N)
    secC["altan_s1_nativeN"] = eval_record("altan_s1_nativeN", y, folds, oof_alt_N, base_oof=oof_N_c02s)

    # Oppenheimer (10th): Hard-Row LR
    z1_mask_tr = tr_risk < 12.8
    q60_thr = float(np.quantile(top10_proxy[~z1_mask_tr], 0.60))
    hard_mask = (~z1_mask_tr) & (top10_proxy > q60_thr)
    oof_opp, te_opp, _ = nested_logreg_cv(N, Nt, y, folds, reg=1.0 / 0.01, mask_fit=hard_mask, standardize_in_fold=True)
    save_cand("C_oppenheimer_hard", oof_opp, te_opp)
    secC["oppenheimer_hard_only"] = eval_record(
        "oppenheimer_hard_only", y, folds, oof_opp, base_oof=oof_N_c02s, extra={"n_hard_rows": int(hard_mask.sum())}
    )

    # gtuli (31st): Tail-weighted LR
    q80_thr = float(np.quantile(top10_proxy[~z1_mask_tr], 0.80))
    gt_sw = np.where((~z1_mask_tr) & (top10_proxy > q80_thr), 2.5, 1.0)
    oof_gtuli, te_gtuli, _ = nested_logreg_cv(
        N, Nt, y, folds, reg=1.0 / 0.02, standardize_in_fold=True, sample_weight=gt_sw
    )
    save_cand("C_gtuli_tail_wt", oof_gtuli, te_gtuli)
    secC["gtuli_tail_weighted_LR"] = eval_record("gtuli_tail_weighted_LR", y, folds, oof_gtuli, base_oof=oof_N_c02s)

    # Section D: Partial-Signal Injection (40 cols vs 37 pure orth cols)
    print("\n=== SECTION D: PARTIAL-SIGNAL INJECTION ===", flush=True)
    secD = {}
    Lp = np.load("tmp/dec6_cache/R_part_f32.npy")
    Ltp = np.load("tmp/dec6_cache/Rt_part_f32.npy")
    to_logit_inplace(Lp)
    to_logit_inplace(Ltp)
    orth_part_idx = np.array([i for i, m in enumerate(pmod) if not m["name"].startswith("amanatar::veto_")], dtype=np.int64)

    best_orth_oof, best_orth_te = None, None
    best_orth_auc = -1.0
    for label, p_cols, reg_p in [
        ("plus_orth37_part_reg500", orth_part_idx, 500.0),
        ("plus_orth37_part_reg2000", orth_part_idx, 2000.0),
        ("plus_all40_part_reg2000", np.arange(Lp.shape[1]), 2000.0),
    ]:
        Xo = np.hstack([N, Lp[:, p_cols]])
        Xt = np.hstack([Nt, Ltp[:, p_cols]])
        reg_vec = np.concatenate([np.full(N.shape[1], 1.0 / 0.02), np.full(len(p_cols), reg_p)])
        oo, tt, _ = nested_logreg_cv(Xo, Xt, y, folds, reg=reg_vec, standardize_in_fold=True)
        save_cand(f"D_{label}", oo, tt)
        secD[label] = eval_record(label, y, folds, oo, base_oof=oof_N_c02s)
        auc_cur = fast_auc(y, oo)
        if len(p_cols) == len(orth_part_idx) and auc_cur > best_orth_auc:
            best_orth_auc = auc_cur
            best_orth_oof, best_orth_te = oo, tt
        del Xo, Xt

    del N, Nt, Lp, Ltp
    gc.collect()

    # ==================================================================
    # STAGE 4: LIGHTWEIGHT BLENDS, ZONES (E) & AMANATAR HEDGE (F)
    # ==================================================================
    print("\n=== STAGE 4: BLENDS, ZONES & PUBLIC HEDGE ===", flush=True)
    ms_oof = 0.45 * zstd(oof_N_c02s, oof_N_c02s) + 0.35 * zstd(oof_L_c01, oof_L_c01) + 0.20 * zstd(oof_P_c02, oof_P_c02)
    ms_te = 0.45 * zstd(te_N_c02s, oof_N_c02s) + 0.35 * zstd(te_L_c01, oof_L_c01) + 0.20 * zstd(te_P_c02, oof_P_c02)
    save_cand("B_multi_scale_LR", ms_oof, ms_te)
    secB["multi_scale_LR_N_L_P"] = eval_record("multi_scale_LR_N_L_P", y, folds, ms_oof, base_oof=oof_L_c01)

    # Altan 65/35 literal on R
    r_alt_R_oof, r_alt_R_te = fast_rank01(oof_alt_R), fast_rank01(te_alt_R)
    r_laps_R_oof, r_laps_R_te = fast_rank01(oof_laps_R), fast_rank01(te_laps_R)
    alt_blend65_R_oof = 0.65 * r_alt_R_oof + 0.35 * r_laps_R_oof
    alt_blend65_R_te = 0.65 * r_alt_R_te + 0.35 * r_laps_R_te
    save_cand("C_altan_65_35_R", alt_blend65_R_oof, alt_blend65_R_te)
    secC["altan_65S1_35LAPS_R"] = eval_record("altan_65S1_35LAPS_R", y, folds, alt_blend65_R_oof, base_oof=oof_alt_R)

    # Altan S1 (L) + LAPS (L) weight sweep + S1 (N) + LAPS (L) sweep
    sweep_laps = {}
    for w_s1 in [0.50, 0.65, 0.75, 0.85, 0.90, 0.95]:
        bo = w_s1 * zstd(oof_alt_L, oof_alt_L) + (1.0 - w_s1) * zstd(oof_laps_L, oof_laps_L)
        bt = w_s1 * zstd(te_alt_L, oof_alt_L) + (1.0 - w_s1) * zstd(te_laps_L, oof_laps_L)
        sweep_laps[str(w_s1)] = round(fast_auc(y, bo), 6)
        if w_s1 in (0.65, 0.85, 0.90):
            save_cand(f"C_S1L_LAPS_w{int(w_s1*100)}", bo, bt)
            secC[f"blend_S1L_{int(w_s1*100)}_LAPSL"] = eval_record(f"blend_S1L_{int(w_s1*100)}_LAPSL", y, folds, bo, base_oof=oof_alt_L)
    secC["blend_weight_sweep_S1L_LAPSL"] = sweep_laps

    for w_opp in [0.15, 0.25, 0.35]:
        bo = (1.0 - w_opp) * zstd(oof_N_c02s, oof_N_c02s) + w_opp * zstd(oof_opp, oof_opp)
        bt = (1.0 - w_opp) * zstd(te_N_c02s, oof_N_c02s) + w_opp * zstd(te_opp, oof_opp)
        if w_opp == 0.25:
            save_cand("C_opp25_global75", bo, bt)
        secC[f"oppenheimer_blend_w{int(w_opp*100)}"] = eval_record(f"oppenheimer_blend_w{int(w_opp*100)}", y, folds, bo, base_oof=oof_N_c02s)

    gt_bl_oof = 0.65 * zstd(oof_N_c02s, oof_N_c02s) + 0.35 * zstd(oof_gtuli, oof_gtuli)
    gt_bl_te = 0.65 * zstd(te_N_c02s, oof_N_c02s) + 0.35 * zstd(te_gtuli, oof_gtuli)
    secC["gtuli_35_global_65"] = eval_record("gtuli_35_global_65", y, folds, gt_bl_oof, base_oof=oof_N_c02s)

    # Composite blending ALL winning non-redundant ideas (Altan S1 L + Multi-scale + Oppenheimer + gtuli + LAPS-L)
    comp_clean_oof = (
        0.35 * zstd(oof_alt_L, oof_alt_L)
        + 0.25 * zstd(oof_alt_N, oof_alt_N)
        + 0.15 * zstd(ms_oof, ms_oof)
        + 0.10 * zstd(oof_opp, oof_opp)
        + 0.08 * zstd(oof_gtuli, oof_gtuli)
        + 0.07 * zstd(oof_laps_L, oof_laps_L)
    )
    comp_clean_te = (
        0.35 * zstd(te_alt_L, oof_alt_L)
        + 0.25 * zstd(te_alt_N, oof_alt_N)
        + 0.15 * zstd(ms_te, ms_oof)
        + 0.10 * zstd(te_opp, oof_opp)
        + 0.08 * zstd(te_gtuli, oof_gtuli)
        + 0.07 * zstd(te_laps_L, oof_laps_L)
    )
    save_cand("D_composite_clean380", comp_clean_oof, comp_clean_te)
    secD["composite_clean380"] = eval_record("composite_clean380", y, folds, comp_clean_oof, base_oof=oof_L_c01)

    best_honest_oof, best_honest_te = comp_clean_oof, comp_clean_te
    if best_orth_oof is not None:
        comp_p_oof = 0.70 * zstd(comp_clean_oof, comp_clean_oof) + 0.30 * zstd(best_orth_oof, best_orth_oof)
        comp_p_te = 0.70 * zstd(comp_clean_te, comp_clean_oof) + 0.30 * zstd(best_orth_te, best_orth_oof)
        save_cand("D_composite_plus_part", comp_p_oof, comp_p_te)
        secD["composite_plus_part"] = eval_record("composite_plus_part", y, folds, comp_p_oof, base_oof=comp_clean_oof)
        if fast_auc(y, comp_p_oof) > fast_auc(y, best_honest_oof):
            best_honest_oof, best_honest_te = comp_p_oof, comp_p_te

    # Zero-Fraud Zones (Section E)
    print("\n=== SECTION E: ZERO-FRAUD ZONES (IN-FOLD REFIT VS FULL-TRAIN LEAK) ===", flush=True)
    secE = {}
    secE["no_zones"] = eval_record("zones_none", y, folds, best_honest_oof)

    z1_128_tr = tr_risk < 12.8
    z1_128_te = te_risk < 12.8
    oof_z128 = apply_zero_zones(best_honest_oof, [z1_128_tr])
    te_z128 = apply_zero_zones(best_honest_te, [z1_128_te])
    save_cand("E_best_Z1_128", oof_z128, te_z128)
    secE["Z1_128"] = eval_record(
        "zones_Z1_lt_12.8", y, folds, oof_z128, base_oof=best_honest_oof,
        extra={"tr_rows": int(z1_128_tr.sum()), "tr_frauds": int(y[z1_128_tr].sum()), "te_rows": int(z1_128_te.sum())}
    )

    z1_131_tr = tr_risk < 13.1
    z1_131_te = te_risk < 13.1
    oof_z131 = apply_zero_zones(best_honest_oof, [z1_131_tr])
    te_z131 = apply_zero_zones(best_honest_te, [z1_131_te])
    save_cand("E_best_Z1_131", oof_z131, te_z131)
    secE["Z1_131"] = eval_record(
        "zones_Z1_lt_13.1", y, folds, oof_z131, base_oof=best_honest_oof,
        extra={"tr_rows": int(z1_131_tr.sum()), "tr_frauds": int(y[z1_131_tr].sum()), "te_rows": int(z1_131_te.sum())}
    )

    tr_clean_sub = (~tr_flag) & (tr_cvv == 0) & (tr_disp == 0)
    te_clean_sub = (~te_flag) & (te_cvv == 0) & (te_disp == 0)
    z2_r_tr = (tr_vel <= 4.1) & (tr_risk <= 20.0)
    z3_tr = tr_clean_sub & (tr_vel <= 4.1) & (tr_risk <= 33.8)
    z4_tr = tr_clean_sub & (tr_vel <= 6.0) & (tr_risk <= 25.0)
    z2_r_te = (te_vel <= 4.1) & (te_risk <= 20.0)
    z3_te = te_clean_sub & (te_vel <= 4.1) & (te_risk <= 33.8)
    z4_te = te_clean_sub & (te_vel <= 6.0) & (te_risk <= 25.0)

    oof_z14_leak = apply_zero_zones(best_honest_oof, [z1_131_tr, z2_r_tr, z4_tr, z3_tr])
    te_z14_leak = apply_zero_zones(best_honest_te, [z1_131_te, z2_r_te, z4_te, z3_te])
    save_cand("E_best_Z1_Z4_fulltrain_leak", oof_z14_leak, te_z14_leak)
    secE["Z1_Z4_fulltrain_leak"] = eval_record(
        "zones_Z1_Z4_fulltrain_leak", y, folds, oof_z14_leak, base_oof=best_honest_oof,
        extra={"tr_union": int((z1_131_tr | z2_r_tr | z3_tr | z4_tr).sum()), "te_union": int((z1_131_te | z2_r_te | z3_te | z4_te).sum())}
    )

    oof_z14_infold = np.empty_like(best_honest_oof)
    infold_cutoffs = []
    heldout_frauds_in_infold_zones = 0
    for k in range(5):
        tr = folds != k
        va = folds == k

        def max_zero_risk(cond_tr: np.ndarray) -> float:
            fraud_risks = tr_risk[tr & cond_tr & (y == 1)]
            return round(float(fraud_risks.min()) - 0.1, 1) if len(fraud_risks) > 0 else 999.0

        c1 = max_zero_risk(np.ones(len(y), dtype=bool))
        c2 = max_zero_risk(tr_vel <= 4.1)
        c3 = max_zero_risk(tr_clean_sub & (tr_vel <= 4.1))
        c4 = max_zero_risk(tr_clean_sub & (tr_vel <= 6.0))
        infold_cutoffs.append({"fold": k, "Z1_max": c1, "Z2_max": c2, "Z3_max": c3, "Z4_max": c4})

        m1 = va & (tr_risk <= c1)
        m2 = va & (tr_vel <= 4.1) & (tr_risk <= c2)
        m3 = va & tr_clean_sub & (tr_vel <= 4.1) & (tr_risk <= c3)
        m4 = va & tr_clean_sub & (tr_vel <= 6.0) & (tr_risk <= c4)
        heldout_frauds_in_infold_zones += int(y[m1 | m2 | m3 | m4].sum())
        oof_z14_infold[va] = apply_zero_zones(best_honest_oof[va], [m1[va], m2[va], m4[va], m3[va]])

    secE["Z1_Z4_infold_refit"] = eval_record(
        "zones_Z1_Z4_infold_refit", y, folds, oof_z14_infold, base_oof=best_honest_oof,
        extra={"heldout_frauds_caught": heldout_frauds_in_infold_zones, "fold_cutoffs": infold_cutoffs}
    )

    # Aman Atar Hedge (Section F)
    print("\n=== SECTION F: AMANATAR PUBLIC HEDGE ===", flush=True)
    try:
        oof_ama = np.load("external/nov12_late_recon/amanatar_sovereign/oof_sovereign_dediluted_0952572.npy").astype(np.float64)
        te_ama_npy = np.load("external/nov12_late_recon/amanatar_sovereign/test_sovereign_dediluted_0952572.npy").astype(np.float64)
        secF["amanatar_dediluted_raw"] = eval_record("amanatar_dediluted_raw", y, folds, oof_ama, base_oof=best_honest_oof)
        r_base = fast_rank01(oof_z128)
        r_base_te = fast_rank01(te_z128)
        r_ama = fast_rank01(oof_ama)
        r_ama_te = fast_rank01(te_ama_npy)
        for w_ama in [0.15, 0.30]:
            bo = (1.0 - w_ama) * r_base + w_ama * r_ama
            bt = (1.0 - w_ama) * r_base_te + w_ama * r_ama_te
            save_cand(f"F_hedge_ama_w{int(w_ama*100)}", bo, bt)
            secF[f"hedge_amanatar_w{int(w_ama*100)}"] = eval_record(
                f"hedge_amanatar_w{int(w_ama*100)}", y, folds, bo, base_oof=oof_z128,
                extra={"rank_corr_with_best": round(float(np.corrcoef(r_base, r_ama)[0, 1]), 5)}
            )
    except Exception as e:
        secF["amanatar_error"] = str(e)

    report["sections"]["B_scales_and_tranbadat"] = secB
    report["sections"]["C_winning_stackers"] = secC
    report["sections"]["D_partial_signals"] = secD
    report["sections"]["E_zero_fraud_zones"] = secE
    report["sections"]["F_public_hedge_and_quarantine"] = secF
    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    flush_report()
    print(f"\nALL 4 STAGES COMPLETE in {report['total_elapsed_s']}s -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
