#!/usr/bin/env python3
"""
Strict Provenance-Audited Pool Builder for Playground Series S6E11 (Dec 6, 2026).

Loads all verified SKF(5, shuffle=True, random_state=42) base models from:
  1. Own research artifacts (V1-V55, L7 compact-LM 5-fold, GPT-2 rev/3ep, GLM-boost seeds,
     CatBoost native CTR4, v10 pure FE/Ridge, TabM/XGB harvest, matrix_v2 pure5f,
     part11 IDF-Bayes/Graph-GLM/NADE, v43_order_tensor GPT-2/L7 readouts, v34/v36/v43-45).
  2. Public honest 5-fold OOF/test banks & kernel outputs:
     - goodpjw2008 (70-member OOF bank, fraud-series artifacts, GPT-2 seed 2026)
     - dariushafshar (golem 9-model library + GPU digit-transformer/LM/CatBoost)
     - davutkursun (what-worked 9-model bank + TPU seed 2027 GPT-2 32/16 orderings)
     - megayak (target-first LM, RealMLP member, 8-model per-value digit-TE shallow trees)
     - masayakawamata (GPT-2 target-first + TabPack)
     - alexchilton (38-model OOF predictions)
     - busyaprime (52-model own bank + TabM)
     - dimitriostsiakoulias (33-model own bank incl. FM, scorecard GLM, TabM, RealMLP)
     - wenimohamed (7-model BPE/RealMLP/TabM pack)
     - sadamtorres (clean 5-fold v4 GBDTs + TabPFN-3.5 50k/100k + v5_glm; v6 10-fold quarantined)
     - mathsonchain (17 single models)
     - nilanjansaha123 (5 unified 96-key models)
     - muhakabartay (6 own honest models)
     - malyshevdanil (32-member pooled_v9 + joint_token + wguesdon 8 tree models)
     - sametsssx (clean 5-fold own models ONLY; 10f/distill/pseudo/stack quarantined)
     - bizziberri (6 models), next2060 (5 models), xiffly (11 models), sanikamal (4 models)
     - yukuo14 (variantB), yekenot (RealMLP PyTabKit/PyTorch), sk20220623 (clean), subodh (clean)
     - amanatar (clean single models from q17 + order-stat vetoes/orth-cv/s24/trigen; stacks quarantined)
     - preds/v4p_bank_slim.npz (clean unique members like quey_gen, quey_cnn, glm_quad, lazy:*)

Quarantines (never mixed into pure L1 pool):
  - Any 10-fold model (sameer_glm10f, sametsssx 10f_*, sadamtorres v6_*)
  - Any pseudo-label or distillation model (sametsssx distill/pseudo, softpseudo)
  - Any 2nd-level stack or WideLM (wide_lm_stack, wide_stack, monya1_34m_lm_stack,
    amanatar sovereign/newton_12stream, B_clean, P_super_*, oof_stack_reference, etc.)
"""

import csv
import json
import os
import re
import sys
import time
import numpy as np


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return np.log(p / (1.0 - p))

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from s6e11.engine import (
    fast_auc,
    fast_rank01,
    probit_rank,
    xin_feng_consistency_audit,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
META_PATH = os.path.join(ROOT, "tmp", "dec6_cache", "meta.npz")
OUT_DIR = os.path.join(ROOT, "tmp", "dec6_cache")


def log_mean_exp(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    lse = np.squeeze(m, axis=axis) + np.log(np.mean(np.exp(arr - m), axis=axis))
    return lse


def infer_family(name: str, desc: str = "") -> str:
    s = f"{name} {desc}".lower()
    if any(k in s for k in ["transformer", "gx_digit"]):
        return "Transformer"
    if any(k in s for k in ["gpt2", "gpt-2", "lm7", "l7_s2026", "target_first_lm", "target-first lm",
                            "compact_lm", "lm_gpt2", "megalm", "quey_gen", "trigen", "3ep", "gpt2_rev",
                            "variantb", "lm_raw", "megayak_5f_lm"]):
        return "LM_GPT2"
    if any(k in s for k in ["tabpfn"]):
        return "TabPFN"
    if any(k in s for k in ["realmlp", "rmlp", "tabm", "resnet", "nn_", "gbn_", "mlp", "cnn", "quey_cnn",
                            "gpdvae", "tabpack", "nade", "fm_hires", "fwfm"]):
        return "Neural_Net"
    if any(k in s for k in ["ebm", "gbe_"]):
        return "EBM"
    if any(k in s for k in ["glm", "slr_", "spline", "logistic", "ridge", "ohk", "idf_bayes", "wilcoxon"]):
        if any(k in s for k in ["boost", "gb_", "gbx_", "gbc_", "gbr_", "lgb", "xgb", "cat", "glminit", "plaininit"]):
            return "GLM_Boost_GBDT"
        return "GLM_Linear"
    if any(k in s for k in ["gb_", "gbx_", "gbc_", "gbe_", "gbr_", "glmboost", "glminit", "plaininit",
                            "base_margin", "basemargin", "te_xgb_glm", "boost_j"]):
        return "GLM_Boost_GBDT"
    if any(k in s for k in ["cat", "cb_"]):
        return "CatBoost"
    if any(k in s for k in ["xgb"]):
        return "XGBoost"
    if any(k in s for k in ["lgb", "histgb", "extratrees", "ada"]):
        return "LightGBM_Tree"
    return "Other"


def is_quarantined_name(name: str) -> str | None:
    s = name.lower()
    if any(k in s for k in ["wide_stack", "wide_lm", "widelm"]):
        return "wide_lm_stack"
    if any(k in s for k in ["10f", "glm10", "v6_gb_lgb", "v6_gb_xgb", "v6_glm10", "sameer_glm"]):
        return "10fold_or_split_leak"
    if any(k in s for k in ["distill", "pseudo", "softpseudo"]):
        return "pseudo_or_distill_leak"
    if re.search(r"(?:^|_)pl(?:_|\d|$)", s):
        return "pseudo_or_distill_leak"
    if any(k in s for k in ["stack", "blend", "sovereign", "newton_cholesky_12stream",
                            "anchor_", "p_super", "v4p_hc", "frozen_selection",
                            "monya1_34m", "trigen_native_logodds", "orthcv_"]):
        return "second_level_stack"
    if re.search(r"(?:^|::|_)b_clean(?:$|_)", s):
        return "second_level_stack"
    if any(k in s for k in ["v34_1_", "v34_3_", "v43_2_", "v44_", "v45_",
                            "cb_native_ctr4", "v10_", "matrix_v2_", "matrix_8x5_",
                            "gb_superquad", "paradigm_b_xgb_llr", "u_c_tab_proxy",
                            "zjoint_graph", "lgb_gpt2_3ep", "xgb_lm_super_clean",
                            "veto_v1_", "veto_v2_"]):
        return "stage2_base_margin_or_resid"
    return None


class PoolCollector:
    def __init__(self, y: np.ndarray, folds: np.ndarray):
        self.y = y
        self.folds = folds
        self.n_oof = len(y)
        self.n_test = 299984
        self.clean_items = []       # Pure L1 models (AUC >= 0.925)
        self.partial_items = []     # Orthogonal / partial-signal columns
        self.quarantine_items = []  # Known leaky / 10f / stack columns for ablation audit
        self.rejected = []
        self.seen_raw_keys = set()

    def add(self, name: str, author: str, origin: str, oof: np.ndarray, test: np.ndarray,
            family: str | None = None, tier: str = "pure_l1", desc: str = ""):
        if name in self.seen_raw_keys:
            return
        self.seen_raw_keys.add(name)

        try:
            oof = np.asarray(oof, dtype=np.float64).ravel()
            test = np.asarray(test, dtype=np.float64).ravel()
        except Exception as e:
            self.rejected.append((name, f"cast_err:{e}"))
            return

        if oof.shape[0] != self.n_oof or test.shape[0] != self.n_test:
            self.rejected.append((name, f"shape:{oof.shape}/{test.shape}"))
            return
        if not (np.all(np.isfinite(oof)) and np.all(np.isfinite(test))):
            n_bad = int((~np.isfinite(oof)).sum() + (~np.isfinite(test)).sum())
            self.rejected.append((name, f"non_finite:{n_bad}"))
            return
        if np.std(oof) < 1e-8 or np.std(test) < 1e-8:
            self.rejected.append((name, "constant"))
            return

        # Quick constant-per-fold check
        for f in range(5):
            if np.std(oof[self.folds == f]) < 1e-8:
                self.rejected.append((name, f"constant_fold_{f}"))
                return

        auc = fast_auc(self.y, oof)
        if auc < 0.5 and tier == "pure_l1":
            # Only reject if genuinely broken
            if 1.0 - auc >= 0.90:
                oof = -oof
                test = -test
                auc = 1.0 - auc
            else:
                self.rejected.append((name, f"low_auc:{auc:.5f}"))
                return

        fold_aucs = [round(fast_auc(self.y[self.folds == f], oof[self.folds == f]), 6) for f in range(5)]

        q_reason = is_quarantined_name(name)
        if q_reason is not None and tier != "quarantine":
            tier = "quarantine"
            desc = f"{desc} [quarantined:{q_reason}]".strip()

        if tier == "pure_l1" and auc < 0.920:
            if auc >= 0.52 or abs(auc - 0.5) >= 0.015:
                tier = "partial_signal"
            else:
                self.rejected.append((name, f"low_auc:{auc:.5f}"))
                return

        fam = family or infer_family(name, desc)
        rec = {
            "name": name,
            "author": author,
            "origin": origin,
            "family": fam,
            "tier": tier,
            "auc": float(auc),
            "fold_aucs": fold_aucs,
            "desc": desc,
            "oof": oof.astype(np.float32),
            "test": test.astype(np.float32),
        }
        if tier == "pure_l1":
            self.clean_items.append(rec)
        elif tier == "partial_signal":
            self.partial_items.append(rec)
        else:
            self.quarantine_items.append(rec)


def fast_csv_col1(path: str) -> np.ndarray:
    with open(path, "r") as f:
        next(f)
        return np.fromiter((float(line.split(",")[1]) for line in f), dtype=np.float32)


def main():
    t0 = time.perf_counter()
    meta = np.load(META_PATH)
    y = meta["y"].astype(np.int8)
    folds = meta["folds"].astype(np.int8)
    pc = PoolCollector(y, folds)

    # =========================================================================
    # A. OWN CLEAN L1 MODELS & PARTIAL SIGNALS
    # =========================================================================
    print("Loading OWN clean models...")

    # 1. Own Compact-LM L7 seed2026 5-fold (ALL_FOLDS_DONE!)
    l7_dir = os.path.join(ROOT, "preds/l7_s2026_5f")
    if os.path.exists(os.path.join(l7_dir, "l7_s2026_oof_5fold_raw.npy")):
        so = np.load(os.path.join(l7_dir, "l7_s2026_oof_5fold_raw.npy"))  # (699960, 10, 2)
        st = np.load(os.path.join(l7_dir, "l7_s2026_test_5fold_raw.npy")) # (5, 299984, 10, 2)
        st_mean_folds = st.mean(axis=0)  # (299984, 10, 2)
        oof_lme = log_mean_exp(so[..., 1], axis=1) - log_mean_exp(so[..., 0], axis=1)
        # For test, compute per-fold LME then average across folds
        test_lme = np.mean(log_mean_exp(st[..., 1], axis=2) - log_mean_exp(st[..., 0], axis=2), axis=0)
        pc.add("own::l7_s2026_5f_lme", "own", "own", oof_lme, test_lme, family="LM_GPT2")

        oof_diff = (so[..., 1] - so[..., 0])
        test_diff = (st[..., 1] - st[..., 0]).mean(axis=0)
        pc.add("own::l7_s2026_5f_mean_diff", "own", "own", oof_diff.mean(axis=1), test_diff.mean(axis=1), family="LM_GPT2")
        pc.add("own::l7_s2026_5f_std_llr", "own", "own", oof_diff.std(axis=1), test_diff.std(axis=1),
               family="Partial_OrderTensor", tier="partial_signal")
        pc.add("own::l7_s2026_5f_std_y1", "own", "own", so[..., 1].std(axis=1), st_mean_folds[..., 1].std(axis=1),
               family="Partial_OrderTensor", tier="partial_signal")

    # 2. Own GPT-2 3-epoch, GPT-2 bidir, GPT-2 Medium 4-epoch, and GPT-2 reverse 5-fold
    lm3_oof_p = os.path.join(ROOT, "preds/lm_gpt2_3ep/lm_oof_5f.npy")
    lm3_tst_p = os.path.join(ROOT, "preds/lm_gpt2_3ep/lm_test_5f.npy")
    if os.path.exists(lm3_oof_p) and os.path.exists(lm3_tst_p):
        lo = np.load(lm3_oof_p)
        lt = np.load(lm3_tst_p)
        if 0.0 <= lt.min() and lt.max() <= 1.0 and (lo.min() < -1.0 or lo.max() > 2.0):
            lt = logit(np.clip(lt.astype(np.float64), 1e-7, 1.0 - 1.0e-7))
        pc.add("own::gpt2_3ep_5f", "own", "own", lo, lt, family="LM_GPT2")

    bi_op = os.path.join(ROOT, "preds/gpt2_3ep/gpt2_bidir_fixed_oof.npy")
    bi_tp = os.path.join(ROOT, "preds/gpt2_3ep/gpt2_bidir_fixed_test.npy")
    if os.path.exists(bi_op) and os.path.exists(bi_tp):
        pc.add("own::gpt2_bidir_fixed", "own", "own", np.load(bi_op), np.load(bi_tp), family="LM_GPT2")

    # Own GPT-2 Medium 4-epoch 5-fold
    gpmed_dir = os.path.join(ROOT, "preds/gpt2_med_4ep")
    if all(os.path.exists(os.path.join(gpmed_dir, f"oof_{f}.npy")) and os.path.exists(os.path.join(gpmed_dir, f"test_{f}.npy")) for f in range(5)):
        oof_med_lme = np.zeros(len(y), dtype=np.float64)
        oof_med_diff = np.zeros(len(y), dtype=np.float64)
        oof_med_std = np.zeros(len(y), dtype=np.float64)
        test_med_lme = np.zeros(299984, dtype=np.float64)
        test_med_diff = np.zeros(299984, dtype=np.float64)
        test_med_std = np.zeros(299984, dtype=np.float64)
        for f in range(5):
            ao = np.load(os.path.join(gpmed_dir, f"oof_{f}.npy"))   # (139992, 8, 2)
            at = np.load(os.path.join(gpmed_dir, f"test_{f}.npy"))  # (299984, 4, 2)
            do = ao[..., 1] - ao[..., 0]
            dt = at[..., 1] - at[..., 0]
            oof_med_lme[folds == f] = log_mean_exp(ao[..., 1], axis=1) - log_mean_exp(ao[..., 0], axis=1)
            oof_med_diff[folds == f] = do.mean(axis=1)
            oof_med_std[folds == f] = do.std(axis=1)
            test_med_lme += (log_mean_exp(at[..., 1], axis=1) - log_mean_exp(at[..., 0], axis=1)) / 5.0
            test_med_diff += dt.mean(axis=1) / 5.0
            test_med_std += dt.std(axis=1) / 5.0
        pc.add("own::gpt2_med_4ep_lme", "own", "own", oof_med_lme, test_med_lme, family="LM_GPT2")
        pc.add("own::gpt2_med_4ep_mean_diff", "own", "own", oof_med_diff, test_med_diff, family="LM_GPT2")
        pc.add("own::gpt2_med_4ep_std_llr", "own", "own", oof_med_std, test_med_std,
               family="Partial_OrderTensor", tier="partial_signal")

    # 3. Own GPT-2 reverse 5-fold
    gprev_dir = os.path.join(ROOT, "preds/gpt2_rev")
    if all(os.path.exists(os.path.join(gprev_dir, f"oof_{f}.npy")) for f in range(5)):
        oof_rev_lme = np.zeros(len(y), dtype=np.float64)
        oof_rev_std = np.zeros(len(y), dtype=np.float64)
        test_rev_lme = np.zeros(299984, dtype=np.float64)
        test_rev_std = np.zeros(299984, dtype=np.float64)
        for f in range(5):
            ao = np.load(os.path.join(gprev_dir, f"oof_{f}.npy"))   # (139992, 6, 2)
            at = np.load(os.path.join(gprev_dir, f"test_{f}.npy"))  # (299984, 4, 2)
            oof_rev_lme[folds == f] = log_mean_exp(ao[..., 1], axis=1) - log_mean_exp(ao[..., 0], axis=1)
            oof_rev_std[folds == f] = (ao[..., 1] - ao[..., 0]).std(axis=1)
            test_rev_lme += (log_mean_exp(at[..., 1], axis=1) - log_mean_exp(at[..., 0], axis=1)) / 5.0
            test_rev_std += (at[..., 1] - at[..., 0]).std(axis=1) / 5.0
        pc.add("own::gpt2_rev_5f", "own", "own", oof_rev_lme, test_rev_lme, family="LM_GPT2")
        pc.add("own::gpt2_rev_5f_std_llr", "own", "own", oof_rev_std, test_rev_std,
               family="Partial_OrderTensor", tier="partial_signal")

    # 4. Own GLM-boost + GPT-2 joint 5 seeds
    gb_seeds_dir = os.path.join(ROOT, "preds/gb_gpt2_joint_seeds")
    if os.path.isdir(gb_seeds_dir):
        for fn in sorted(os.listdir(gb_seeds_dir)):
            if fn.endswith("_oof.npy") and not fn.startswith("._"):
                tfn = fn[:-8] + "_test.npy"
                if os.path.exists(os.path.join(gb_seeds_dir, tfn)):
                    pc.add(f"own::gb_gpt2_{fn[:-8]}", "own", "own",
                           np.load(os.path.join(gb_seeds_dir, fn)),
                           np.load(os.path.join(gb_seeds_dir, tfn)), family="GLM_Boost_GBDT")

    # 5. Own CatBoost native CTR4 5-fold (quarantined: initialized from z_cal_o = wide_lm_stack)
    cb_dir = os.path.join(ROOT, "preds/cb_native_ctr4_5f")
    for stem in ["cb_native_ctr4_5f", "cb_native_ctr4_5f_resid"]:
        op, tp = os.path.join(cb_dir, f"{stem}_oof.npy"), os.path.join(cb_dir, f"{stem}_test.npy")
        if os.path.exists(op) and os.path.exists(tp):
            pc.add(f"own::{stem}", "own", "own", np.load(op), np.load(tp), family="CatBoost", tier="quarantine")

    # 6. Own fast_gpu_harvest (TabM, XGB clean, XGB harvest, kNN)
    fgh_dir = os.path.join(ROOT, "preds/fast_gpu_harvest")
    for name, o_fn, t_fn, fam, tr in [
        ("own::tabm_5f", "oof_tabm_5f.npy", "test_tabm_5f.npy", "Neural_Net", "pure_l1"),
        ("own::tabm_5f_std", "oof_tabm_5f_std.npy", "test_tabm_5f_std.npy", "Partial_OrderTensor", "partial_signal"),
        ("own::xgb_clean", "oof_xgb_clean.npy", "test_xgb_clean.npy", "XGBoost", "pure_l1"),
        ("own::xgb_fast_harvest", "oof_xgb_fast_harvest.npy", "test_xgb_fast_harvest.npy", "XGBoost", "pure_l1"),
        ("own::orig20k_knn", "oof_orig20k_knn.npy", "test_orig20k_knn.npy", "Other", "partial_signal"),
    ]:
        op, tp = os.path.join(fgh_dir, o_fn), os.path.join(fgh_dir, t_fn)
        if os.path.exists(op) and os.path.exists(tp):
            pc.add(name, "own", "own", np.load(op), np.load(tp), family=fam, tier=tr)

    knn_op, knn_tp = os.path.join(fgh_dir, "knn24_oof.npy"), os.path.join(fgh_dir, "knn24_test.npy")
    if os.path.exists(knn_op) and os.path.exists(knn_tp):
        ko = np.load(knn_op)
        kt = np.load(knn_tp)
        for col_idx, cname in [(7, "knn24_c07_dist_ratio"), (11, "knn24_c11_neg_dist"),
                               (20, "knn24_c20_prob"), (23, "knn24_c23_neg_dist")]:
            pc.add(f"own::{cname}", "own", "own", ko[:, col_idx], kt[:, col_idx],
                   family="Partial_OrderTensor", tier="partial_signal")

    # 7. Own v10_transductive_bulsah (quarantined: initialized from z_cal_o = wide_lm_stack)
    v10_dir = os.path.join(ROOT, "preds/v10_transductive_bulsah")
    for stem, fam in [
        ("v10_cb_d4_bag3", "CatBoost"),
        ("v10_lgb_d3_bag5", "LightGBM_Tree"),
        ("v10_lgb_pure_fe", "LightGBM_Tree"),
        ("v10_ridge_pure_fe", "GLM_Linear"),
        ("v10_ridge_bulsah_only", "GLM_Linear"),
        ("v10_ridge_resid", "GLM_Linear"),
    ]:
        op, tp = os.path.join(v10_dir, f"{stem}_oof.npy"), os.path.join(v10_dir, f"{stem}_test.npy")
        if os.path.exists(op) and os.path.exists(tp):
            pc.add(f"own::{stem}", "own", "own", np.load(op), np.load(tp), family=fam, tier="quarantine")

    # 8. Own pure glm_quad + part6_expand (GLM-margin only); quarantine Stage-B z_champ models
    gq_op, gq_tp = os.path.join(ROOT, "preds/ladder/glm_quad_oof.npy"), os.path.join(ROOT, "preds/ladder/glm_quad_test.npy")
    if os.path.exists(gq_op) and os.path.exists(gq_tp):
        pc.add("own::glm_quad", "own", "own", np.load(gq_op), np.load(gq_tp), family="GLM_Linear")

    for sub, stems, tr in [
        ("preds/matrix_v2", ["P4_L4.2_pure5f", "P4_L4.3_pure5f", "P4_L4.5_pure5f",
                             "P4_L4.2_ext", "P4_L4.3_ext", "harvest_p4_cuda_xgb"], "quarantine"),
        ("preds/matrix_8x5", ["P1_L1.3", "P1_L1.4", "P4_L4.1", "P4_L4.3", "P4_L4.4"], "quarantine"),
        ("preds/paradigm_B", ["xgb_llr"], "quarantine"),
    ]:
        for s in stems:
            op, tp = os.path.join(ROOT, sub, f"{s}_oof.npy"), os.path.join(ROOT, sub, f"{s}_test.npy")
            if os.path.exists(op) and os.path.exists(tp):
                pc.add(f"own::{os.path.basename(sub)}_{s}", "own", "own", np.load(op), np.load(tp), tier=tr)

    p6_dir = os.path.join(ROOT, "preds/part6_expand")
    for s in ["gb_cat_d2_d3_bag", "gb_resnet_mlp_bag", "gb_xgb_cuda_d1_bag"]:
        op, tp = os.path.join(p6_dir, f"oof_{s}.npy"), os.path.join(p6_dir, f"sub_{s}.npy")
        if os.path.exists(op) and os.path.exists(tp):
            pc.add(f"own::part6_{s}", "own", "own", np.load(op), np.load(tp))

    # 9. Own preds root clean single models (excluding gb_superquad which starts from z_Super)
    proot = os.path.join(ROOT, "preds")
    for s in ["lgb_k_0", "lgb_k_1", "lgb_k_2", "lgb_k_l7", "lgb_k_s100_0", "lgb_k_s100_1",
              "lgb_raw", "xgb_k", "glm_joint", "gb_gpt2_bag5"]:
        op, tp = os.path.join(proot, f"{s}_oof.npy"), os.path.join(proot, f"{s}_full.npy")
        if os.path.exists(op) and os.path.exists(tp):
            pc.add(f"own::{s}", "own", "own", np.load(op), np.load(tp))
    if os.path.exists(os.path.join(proot, "gb_superquad_bag5_oof.npy")):
        pc.add("own::gb_superquad_bag5", "own", "own",
               np.load(os.path.join(proot, "gb_superquad_bag5_oof.npy")),
               np.load(os.path.join(proot, "gb_superquad_bag5_full.npy")), tier="quarantine")
    for s in ["gb_gpt2_joint", "own_teglm", "own_telgb", "own_p24_keyres_delta"]:
        op, tp = os.path.join(proot, f"{s}_oof.npy"), os.path.join(proot, f"{s}_test.npy")
        if os.path.exists(op) and os.path.exists(tp):
            tr = "partial_signal" if "delta" in s else "pure_l1"
            pc.add(f"own::{s}", "own", "own", np.load(op), np.load(tp), tier=tr)

    # 10. Own Part 11 (Graph GLM, IDF-Bayes, Tabular NADE, Similarity)
    p11_dir = os.path.join(ROOT, "preds/part11")
    if os.path.isdir(p11_dir):
        for fn in sorted(os.listdir(p11_dir)):
            if fn.endswith("_oof.npy") and not fn.startswith("._"):
                stem = fn[:-8]
                tp = os.path.join(p11_dir, f"{stem}_test.npy")
                if os.path.exists(tp):
                    ao, at = np.load(os.path.join(p11_dir, fn)), np.load(tp)
                    auc_t = fast_auc(y, ao)
                    tr = "pure_l1" if auc_t >= 0.935 else "partial_signal"
                    pc.add(f"own::p11_{stem}", "own", "own", ao, at, tier=tr)

    # 11. Own v43_order_tensor (Ole-Jakob style GPT-2 & L7 partial-signal order readouts!)
    v43o_dir = os.path.join(ROOT, "preds/v43_order_tensor")
    if os.path.isdir(v43o_dir):
        for fn in sorted(os.listdir(v43o_dir)):
            if fn.endswith("_oof.npy") and not fn.startswith("._"):
                stem = fn[:-8]
                tp = os.path.join(v43o_dir, f"{stem}_test.npy")
                if os.path.exists(tp):
                    ao, at = np.load(os.path.join(v43o_dir, fn)), np.load(tp)
                    auc_t = fast_auc(y, ao)
                    tr = "pure_l1" if auc_t >= 0.935 else "partial_signal"
                    pc.add(f"own::v43ot_{stem}", "own", "own", ao, at, family="Partial_OrderTensor", tier=tr)

    # 12. Own v34_1, v34_3, out/v43_2, out/v44, out/v45 (quarantined Stage-B engines initialized from z_anchor/z_modern_pub)
    for sub_dir, prefix in [
        ("preds/v34_1_first_principles", "v34_1"),
        ("preds/v34_3_principal", "v34_3"),
        ("out/v43_2_local_engines", "v43_2"),
        ("out/v44_step3_staged", "v44"),
        ("out/v45_day1", "v45"),
        ("out/v45_day2", "v45"),
        ("out/v45_day3", "v45"),
    ]:
        dpath = os.path.join(ROOT, sub_dir)
        if not os.path.isdir(dpath):
            continue
        for fn in sorted(os.listdir(dpath)):
            if fn.endswith("_oof.npy") and not fn.startswith("._"):
                stem = fn[:-8]
                if any(bad in stem.lower() for bad in ["z_anchor", "z_wide", "z_final", "combo"]):
                    continue
                tp = os.path.join(dpath, f"{stem}_test.npy")
                if os.path.exists(tp):
                    ao, at = np.load(os.path.join(dpath, fn)), np.load(tp)
                    pc.add(f"own::{prefix}_{stem}", "own", "own", ao, at, tier="quarantine")

    print(f"After OWN models: {len(pc.clean_items)} pure_l1, {len(pc.partial_items)} partial_signal, {len(pc.rejected)} rejected")

    # =========================================================================
    # B. PUBLIC CLEAN 5-FOLD BANKS & MODELS
    # =========================================================================
    print("Loading PUBLIC clean banks...")

    # B1. goodpjw2008 OOF bank (70 members)
    gp_dir = os.path.join(ROOT, "external/banks/goodpjw2008_s6e11-oof-bank")
    with open(os.path.join(gp_dir, "manifest.csv")) as f:
        for r in csv.DictReader(f):
            nm = r["name"]
            op, tp = os.path.join(gp_dir, f"oof_{nm}.npy"), os.path.join(gp_dir, f"test_{nm}.npy")
            if os.path.exists(op) and os.path.exists(tp):
                pc.add(f"goodpjw::{nm}", "goodpjw2008", "public", np.load(op), np.load(tp), desc=r.get("family", ""))

    # B2. goodpjw2008 fraud-series-artifacts (extras like ebm_b4, gb_s0..s4, excluding wide stacks)
    gfa_dir = os.path.join(ROOT, "external/banks/goodpjw2008_s6e11-fraud-series-artifacts")
    for fn in sorted(os.listdir(gfa_dir)):
        if fn.startswith("._"):
            continue
        if fn.endswith("_oof.npy"):
            stem = fn[:-8]
            if any(b in stem.lower() for b in ["wide_stack", "wide_lm"]):
                pc.add(f"goodpjw_art::{stem}", "goodpjw2008", "public",
                       np.load(os.path.join(gfa_dir, fn)),
                       np.load(os.path.join(gfa_dir, f"{stem}_test.npy")) if os.path.exists(os.path.join(gfa_dir, f"{stem}_test.npy")) else np.load(os.path.join(gfa_dir, f"{stem}_full.npy")),
                       tier="quarantine")
                continue
            tp1, tp2 = os.path.join(gfa_dir, f"{stem}_test.npy"), os.path.join(gfa_dir, f"{stem}_full.npy")
            tp = tp1 if os.path.exists(tp1) else tp2
            if os.path.exists(tp):
                pc.add(f"goodpjw_art::{stem}", "goodpjw2008", "public", np.load(os.path.join(gfa_dir, fn)), np.load(tp))

    # Also quarantine wide_lm_stack_nested & wide_stack_nested explicitly for leak audit
    for ws_name in ["wide_lm_stack", "wide_stack"]:
        op = os.path.join(gfa_dir, f"{ws_name}_nested.npy")
        tp = os.path.join(gfa_dir, f"{ws_name}_test.npy")
        if os.path.exists(op) and os.path.exists(tp):
            pc.add(f"quarantine::{ws_name}", "goodpjw2008", "public", np.load(op), np.load(tp), tier="quarantine")

    # B3. goodpjw2008 target-first GPT-2 seed 2026
    gp26_dir = os.path.join(ROOT, "external/banks_extra/goodpjw2008_s6e11-target-first-gpt2-seed-2026")
    pc.add("goodpjw::gpt2_seed2026", "goodpjw2008", "public",
           np.load(os.path.join(gp26_dir, "gpt2_s2026_oof_5fold.npy")),
           np.load(os.path.join(gp26_dir, "gpt2_s2026_test_5fold.npy")), family="LM_GPT2")

    # B4. dariushafshar golem library (9) + GPU members (3)
    dg_dir = os.path.join(ROOT, "external/banks_dec6/dariushafshar_s6e11-golem-oof-library")
    with open(os.path.join(dg_dir, "manifest.csv")) as f:
        for r in csv.DictReader(f):
            m = r["member"]
            pc.add(f"dariush::golem_{m}", "dariushafshar", "public",
                   np.load(os.path.join(dg_dir, f"oof_{m}.npy")),
                   np.load(os.path.join(dg_dir, f"test_{m}.npy")), desc=r.get("implementation", ""))

    dgpu_dir = os.path.join(ROOT, "external/banks_extra/dariushafshar_s6e11-gpu-oof-members")
    for m, fam in [("gx_digit_transformer", "Transformer"), ("gx_target_first_lm", "LM_GPT2"), ("gx_catboost_allcat", "CatBoost")]:
        pc.add(f"dariush::{m}", "dariushafshar", "public",
               np.load(os.path.join(dgpu_dir, f"oof_{m}.npy")),
               np.load(os.path.join(dgpu_dir, f"test_{m}.npy")), family=fam)

    # B5. davutkursun what-worked bank (9) + TPU GPT-2 seed 2027 extra readouts
    dk_dir = os.path.join(ROOT, "artifacts/public_outputs_2026-12-06/davutkursun_s6e11-what-worked-what-didn-t-lb-0-9526/artifacts")
    with open(os.path.join(dk_dir, "oof_bank.csv")) as fo, open(os.path.join(dk_dir, "test_bank.csv")) as ft:
        ro = csv.reader(fo)
        rt = csv.reader(ft)
        ho = next(ro)
        ht = next(rt)
        oof_cols = [c for c in ho if c not in ("id", "fold") and c in ht]
        o_idx = [ho.index(c) for c in oof_cols]
        t_idx = [ht.index(c) for c in oof_cols]
        o_mat = np.zeros((len(y), len(oof_cols)), dtype=np.float32)
        t_mat = np.zeros((299984, len(oof_cols)), dtype=np.float32)
        for i, row in enumerate(ro):
            for j, ci in enumerate(o_idx):
                o_mat[i, j] = float(row[ci])
        for i, row in enumerate(rt):
            for j, ci in enumerate(t_idx):
                t_mat[i, j] = float(row[ci])
        for j, c in enumerate(oof_cols):
            pc.add(f"davut::{c}", "davutkursun", "public", o_mat[:, j], t_mat[:, j])

    dkt_dir = os.path.join(ROOT, "artifacts/public_outputs_2026-12-06/davutkursun_s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep/parts")
    if os.path.isdir(dkt_dir) and all(os.path.exists(os.path.join(dkt_dir, f"gpt2tf_f{k}_oof_scores.npy")) for k in range(5)):
        oof_mean = np.zeros(len(y), dtype=np.float64)
        oof_std = np.zeros(len(y), dtype=np.float64)
        test_mean = np.zeros(299984, dtype=np.float64)
        test_std = np.zeros(299984, dtype=np.float64)
        for k in range(5):
            vidx = np.load(os.path.join(dkt_dir, f"gpt2tf_f{k}_val_idx.npy"))
            oscr = np.load(os.path.join(dkt_dir, f"gpt2tf_f{k}_oof_scores.npy"))
            tscr = np.load(os.path.join(dkt_dir, f"gpt2tf_f{k}_test_scores.npy"))
            odiff = oscr[..., 1] - oscr[..., 0]
            tdiff = tscr[..., 1] - tscr[..., 0]
            oof_mean[vidx] = odiff.mean(axis=1)
            oof_std[vidx] = odiff.std(axis=1, ddof=1)
            test_mean += tdiff.mean(axis=1) / 5.0
            test_std += tdiff.std(axis=1, ddof=1) / 5.0
        pc.add("davut::tpu_gpt2_s2027_mean", "davutkursun", "public", oof_mean, test_mean, family="LM_GPT2")
        pc.add("davut::tpu_gpt2_s2027_std_order", "davutkursun", "public", oof_std, test_std,
               family="Partial_OrderTensor", tier="partial_signal")

    # B6. megayak: target-first LM, RealMLP member (2), per-value digit-TE shallow tree stack (8)
    m_lm = os.path.join(ROOT, "external/banks/megayak_s6e11-target-first-lm")
    pc.add("megayak::target_first_lm", "megayak", "public",
           np.load(os.path.join(m_lm, "lm_oof.npy")), np.load(os.path.join(m_lm, "lm_test.npy")), family="LM_GPT2")

    m_mlp = os.path.join(ROOT, "external/banks_dec6/megayak_s6e11-realmlp-member")
    for s in ["mlp", "mlp4"]:
        pc.add(f"megayak::realmlp_{s}", "megayak", "public",
               np.load(os.path.join(m_mlp, f"{s}_oof.npy")), np.load(os.path.join(m_mlp, f"{s}_test.npy")), family="Neural_Net")

    m_pv = os.path.join(ROOT, "artifacts/public_outputs_2026-12-06/megayak_s6e11-per-value-digit-te-shallow-tree-stack")
    for fn in sorted(os.listdir(m_pv)):
        if fn.startswith("oof_") and fn.endswith(".npy") and not fn.startswith("._"):
            stem = fn[4:-4]
            tp = os.path.join(m_pv, f"foldavg_{stem}.npy")
            if not os.path.exists(tp):
                tp = os.path.join(m_pv, f"test_{stem}.npy")
            if os.path.exists(tp):
                pc.add(f"megayak::pv_{stem}", "megayak", "public",
                       np.load(os.path.join(m_pv, fn)), np.load(tp))

    # B7. masayakawamata GPT-2 + TabPack
    mk_dir = os.path.join(ROOT, "external/banks/masayakawamata_s6e11-gpt2-target-first-oof")
    pc.add("masaya::gpt2_tf", "masayakawamata", "public",
           np.load(os.path.join(mk_dir, "oof.npy")), np.load(os.path.join(mk_dir, "test.npy")), family="LM_GPT2")

    mtp_p = os.path.join(ROOT, "artifacts/v55_recon/masayakawamata_s6e11-tabpack-cpu-starter-predictions/predictions.npz")
    if os.path.exists(mtp_p):
        ztp = np.load(mtp_p)
        pc.add("masaya::tabpack", "masayakawamata", "public", ztp["oof"], ztp["test"], family="Neural_Net")

    # B8. alexchilton (38 models)
    ax_dir = os.path.join(ROOT, "external/banks/alexchilton_s6e11-oof-predictions")
    am = json.load(open(os.path.join(ax_dir, "oof_manifest.json")))
    for h, info in am.items():
        op, tp = os.path.join(ax_dir, f"oof_{h}.npy"), os.path.join(ax_dir, f"test_{h}.npy")
        if os.path.exists(op) and os.path.exists(tp):
            pc.add(f"alex::{info['name'].replace(' ', '_')}_{h[:6]}", "alexchilton", "public",
                   np.load(op), np.load(tp), desc=info["name"])

    # B9. busyaprime (52 + tabm)
    bp_dir = os.path.join(ROOT, "external/v37_busyaprime_own")
    bp_o = np.load(os.path.join(bp_dir, "oof.npy"))
    bp_t = np.load(os.path.join(bp_dir, "test.npy"))
    with open(os.path.join(bp_dir, "manifest.csv")) as f:
        bp_rows = list(csv.DictReader(f))
    for i, r in enumerate(bp_rows):
        pc.add(f"busyaprime::{r['name']}", "busyaprime", "public", bp_o[:, i], bp_t[:, i], desc=r["family"])
    if os.path.exists(os.path.join(bp_dir, "tabm_oof.npy")):
        pc.add("busyaprime::tabm_oof", "busyaprime", "public",
               np.load(os.path.join(bp_dir, "tabm_oof.npy")),
               np.load(os.path.join(bp_dir, "tabm_test.npy")), family="Neural_Net")

    # B10. dimitriostsiakoulias (33 models)
    dim_dir = os.path.join(ROOT, "external/banks_extra/dimitriostsiakoulias_s6e11-fraud-stack-oof-test-predictions")
    for md in sorted(os.listdir(dim_dir)):
        mdp = os.path.join(dim_dir, md)
        if not os.path.isdir(mdp) or md.startswith("._"):
            continue
        op, tp = os.path.join(mdp, "oof.npy"), os.path.join(mdp, "test.npy")
        if not os.path.exists(op):
            for fn in os.listdir(mdp):
                if fn.endswith(".npz") and not fn.startswith("._"):
                    zz = np.load(os.path.join(mdp, fn))
                    o_k = "oof" if "oof" in zz.files else [k for k in zz.files if "oof" in k][0]
                    t_k = "test" if "test" in zz.files else [k for k in zz.files if "test" in k][0]
                    pc.add(f"dimitrios::{md}", "dimitrios", "public", zz[o_k], zz[t_k])
                    break
        elif os.path.exists(tp):
            pc.add(f"dimitrios::{md}", "dimitrios", "public", np.load(op), np.load(tp))

    # B11. wenimohamed (7 models)
    weni_dir = os.path.join(ROOT, "external/banks_extra/wenimohamed_s6e11-diverse-bpe-realmlp-tabm-oof-pack")
    with open(os.path.join(weni_dir, "model_summary.csv")) as f:
        for r in csv.DictReader(f):
            pc.add(f"wenimohamed::{r['model_name']}", "wenimohamed", "public",
                   np.load(os.path.join(weni_dir, r["oof_file"])),
                   np.load(os.path.join(weni_dir, r["test_file"])), desc=r["architecture"])

    print("  loaded B1-B11, loading B12-B21...", flush=True)

    # B12. sadamtorres (clean 5-fold v4/raw/tabpfn/v5_glm; v6 10-fold quarantined)
    sad_dir = os.path.join(ROOT, "external/banks/sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs")
    for fn in sorted(os.listdir(sad_dir)):
        if fn.startswith("pair_oof_") and fn.endswith(".csv") and not fn.startswith("._"):
            mname = fn[len("pair_oof_"):-4]
            tfn = f"pair_test_{mname}.csv"
            if not os.path.exists(os.path.join(sad_dir, tfn)):
                continue
            ov = fast_csv_col1(os.path.join(sad_dir, fn))
            tv = fast_csv_col1(os.path.join(sad_dir, tfn))
            tr = "quarantine" if mname.startswith("v6_") else "pure_l1"
            pc.add(f"sadam::{mname}", "sadamtorres", "public", ov, tv, tier=tr)

    # B13. mathsonchain (17 single models)
    mo_dir = os.path.join(ROOT, "external/banks/mathsonchain_s6e11-fraud-oof-test-17-single-models")
    for fn in sorted(os.listdir(mo_dir)):
        if fn.startswith("oof_") and fn.endswith(".npy") and not fn.startswith("._"):
            stem = fn[4:-4]
            tp = os.path.join(mo_dir, f"test_{stem}.npy")
            if os.path.exists(tp):
                pc.add(f"mathsonchain::{stem}", "mathsonchain", "public", np.load(os.path.join(mo_dir, fn)), np.load(tp))

    # B14. nilanjansaha123 (5 models)
    nil_dir = os.path.join(ROOT, "artifacts/public_outputs_2026-12-06/nilanjansaha123_96-key-digit-trie-gpt-2-full-refit-hybrid/preds")
    for fn in sorted(os.listdir(nil_dir)):
        if fn.endswith("_oof.npy") and not fn.startswith("._"):
            stem = fn[:-8]
            tp = os.path.join(nil_dir, f"{stem}_full.npy")
            if os.path.exists(tp):
                pc.add(f"nilanjan::{stem}", "nilanjansaha123", "public", np.load(os.path.join(nil_dir, fn)), np.load(tp))

    # B15. muhakabartay (6 own honest models)
    muh_dir = os.path.join(ROOT, "artifacts/public_outputs_2026-12-06/muhakabartay_s6e11-own-models-only-honest-5-fold-cv/runs")
    for md in sorted(os.listdir(muh_dir)):
        mdp = os.path.join(muh_dir, md)
        if os.path.isdir(mdp) and not md.startswith("._"):
            op, tp = os.path.join(mdp, "oof.npy"), os.path.join(mdp, "test.npy")
            if os.path.exists(op) and os.path.exists(tp):
                pc.add(f"muhakabartay::{md}", "muhakabartay", "public", np.load(op), np.load(tp))

    # B16. malyshevdanil pooled_v9 (32) + wguesdon (8 single models)
    mp9_dir = os.path.join(ROOT, "external/banks_dec6/malyshevdanil_pooled_v9")
    pm = json.load(open(os.path.join(mp9_dir, "pool_manifest.json")))
    with np.load(os.path.join(mp9_dir, "pool_bank.npz")) as zp9:
        for j, nm in enumerate(pm["names"]):
            pc.add(f"maly_v9::{nm}", "malyshevdanil", "public", zp9["oof"][:, j], zp9["test"][:, j])

    wg_dir = os.path.join(ROOT, "artifacts/v55_recon/wguesdon_s6e11-tree-ensemble-predictions")
    for fn in sorted(os.listdir(wg_dir)):
        if fn.endswith(".npz") and not fn.startswith("._"):
            stem = fn[:-4]
            with np.load(os.path.join(wg_dir, fn)) as zw:
                if "stack" in stem:
                    pc.add(f"wguesdon::{stem}", "wguesdon", "public",
                           zw["stack_oof"] if "stack_oof" in zw.files else zw["oof"],
                           zw["stack_test"] if "stack_test" in zw.files else zw["fold_test"].mean(0), tier="quarantine")
                elif "oof" in zw.files and "fold_test" in zw.files:
                    pc.add(f"wguesdon::{stem}", "wguesdon", "public", zw["oof"], zw["fold_test"].mean(axis=0))

    print("  loaded B12-B16, loading B17-B21...", flush=True)

    # B17. sametsssx (clean 5-fold own models ONLY; 10f/distill/pseudo/stack quarantined!)
    sx_dir = os.path.join(ROOT, "external/banks_extra/sametsssx_s6e11-own-oof-members")
    with open(os.path.join(sx_dir, "manifest.csv")) as f:
        for r in csv.DictReader(f):
            nm = r["name"]
            op, tp = os.path.join(sx_dir, f"oof_{nm}.npy"), os.path.join(sx_dir, f"test_{nm}.npy")
            if os.path.exists(op) and os.path.exists(tp):
                pc.add(f"sametsssx::{nm}", "sametsssx", "public", np.load(op), np.load(tp))

    # B18. bizziberri (6), next2060 (5), xiffly (11), sanikamal (4), yukuo14, yekenot (2), sk20220623, subodh
    for csv_dir, pref, cols in [
        ("external/banks_extra/bizziberri_s6e11-digit-te-shallow-trees-oof", "bizziberri",
         ["glm", "lgb3_s1", "lgb4", "xgb2", "glmboost", "glmboost_s1"]),
        ("external/banks_extra/next2060_s6e11-next2060-oof", "next2060",
         ["glmboost", "glmboost_pair", "realmlp", "glmboost_cnt", "glmboost_pair_cnt"]),
    ]:
        with open(os.path.join(ROOT, csv_dir, "oof.csv")) as fo, open(os.path.join(ROOT, csv_dir, "test.csv")) as ft:
            ro, rt = csv.reader(fo), csv.reader(ft)
            ho, ht = next(ro), next(rt)
            oi, ti = [ho.index(c) for c in cols], [ht.index(c) for c in cols]
            om = np.zeros((len(y), len(cols)), dtype=np.float32)
            tm = np.zeros((299984, len(cols)), dtype=np.float32)
            for i, row in enumerate(ro):
                for j, ci in enumerate(oi): om[i, j] = float(row[ci])
            for i, row in enumerate(rt):
                for j, ci in enumerate(ti): tm[i, j] = float(row[ci])
            for j, c in enumerate(cols):
                pc.add(f"{pref}::{c}", pref, "public", om[:, j], tm[:, j])

    xif_dir = os.path.join(ROOT, "external/banks_extra/xiffly_s6e11-eleven-models-oof-0-951227/models")
    for md in sorted(os.listdir(xif_dir)):
        if md.startswith("._"):
            continue
        pz = os.path.join(xif_dir, md, "predictions.npz")
        if os.path.exists(pz):
            with np.load(pz) as zx:
                pc.add(f"xiffly::{md}", "xiffly", "public", zx["oof_margin"], zx["test_margin"])

    san_dir = os.path.join(ROOT, "external/banks_extra/sanikamal_s6e11-fraud-gbdt-oof-and-test-predictions")
    for m in ["CatBoost", "LightGBM_tuned", "LightGBM_untuned", "XGBoost"]:
        pc.add(f"sanikamal::{m}", "sanikamal", "public",
               np.load(os.path.join(san_dir, f"oof_{m}.npy")),
               np.load(os.path.join(san_dir, f"test_{m}.npy")))

    yk_dir = os.path.join(ROOT, "external/banks_extra/yukuo14_s6e11-gpt2-label-anywhere-oof")
    pc.add("yukuo14::gpt2_variantB", "yukuo14", "public",
           np.load(os.path.join(yk_dir, "variantB_oof.npy")),
           np.load(os.path.join(yk_dir, "variantB_test.npy")), family="LM_GPT2")

    for yk_sub, yk_nm in [
        ("yekenot_ps-s6-e11-realmlp-pytabkit", "yekenot::realmlp_pytabkit"),
        ("yekenot_ps-s6-e11-realmlp-pytorch", "yekenot::realmlp_pytorch"),
    ]:
        yp = os.path.join(ROOT, "artifacts/public_outputs_2026-12-06", yk_sub)
        ov = fast_csv_col1(os.path.join(yp, "oof_preds.csv"))
        tv = fast_csv_col1(os.path.join(yp, "submission.csv"))
        pc.add(yk_nm, "yekenot", "public", ov, tv, family="Neural_Net")

    sk_dir = os.path.join(ROOT, "external/nov10_recon/sk20220623")
    for fn in sorted(os.listdir(sk_dir)):
        if fn.startswith("oof_") and fn.endswith(".npy") and not fn.startswith("._"):
            stem = fn[4:-4]
            tp = os.path.join(sk_dir, f"pred_{stem}.npy")
            if os.path.exists(tp):
                pc.add(f"sk20220623::{stem}", "sk20220623", "public", np.load(os.path.join(sk_dir, fn)), np.load(tp))

    sub_dir = os.path.join(ROOT, "external/nov10_recon/subodh")
    for fn in sorted(os.listdir(sub_dir)):
        if fn.endswith("_oof.npy") and not fn.startswith("._"):
            stem = fn[:-8]
            tp = os.path.join(sub_dir, f"{stem}_preds.npy")
            if os.path.exists(tp):
                pc.add(f"subodh::{stem}", "sometimessubodh", "public", np.load(os.path.join(sub_dir, fn)), np.load(tp))

    # B19. amanatar q17 single streams + orthogonal vault partial signals (stacks quarantined)
    with np.load(os.path.join(ROOT, "external/nov12_late_recon/amanatar_q17/rank1_q17_streams.npz"), allow_pickle=True) as aq17:
        for k in aq17["stream_names"]:
            kn = str(k)
            tr = "quarantine" if "sameer_glm10f" in kn else "pure_l1"
            pc.add(f"amanatar_q17::{kn}", "public_bundle", "public", aq17[f"oof_{kn}"], aq17[f"test_{kn}"], tier=tr)
        pc.add("quarantine::amanatar_anchor_095370", "amanatar", "public",
               aq17["oof_anchor_095370"], aq17["test_anchor_095370"], tier="quarantine")

    aov_dir = os.path.join(ROOT, "external/banks_dec6/amanatar_orthogonal_vault")
    for fn, tier, fam in [
        ("trigen_native_logodds_hybrid", "pure_l1", "LM_GPT2"),
        ("s24_chimera_bpe_synergy", "pure_l1", "Other"),
        ("sovereign_dediluted_0952572", "quarantine", "Stack"),
        ("newton_cholesky_12stream", "quarantine", "Stack"),
    ]:
        pc.add(f"amanatar::{fn}", "amanatar", "public",
               np.load(os.path.join(aov_dir, f"oof_{fn}.npy")),
               np.load(os.path.join(aov_dir, f"test_{fn}.npy")), family=fam, tier=tier)
    with np.load(os.path.join(aov_dir, "order_statistic_7way_vetoes_oof_test.npz"), allow_pickle=True) as zv:
        for j, cn in enumerate(zv["column_names"]):
            pc.add(f"amanatar::veto_{cn}", "amanatar", "public", zv["oof_vetoes"][:, j], zv["test_vetoes"][:, j],
                   family="Partial_OrderTensor", tier="partial_signal")
    with np.load(os.path.join(aov_dir, "orthogonal_control_variates_oof_test.npz"), allow_pickle=True) as zr:
        for j, cn in enumerate(zr["column_names"]):
            pc.add(f"amanatar::orthcv_{cn}", "amanatar", "public", zr["oof_r_orth"][:, j], zr["test_r_orth"][:, j],
                   family="Partial_OrderTensor", tier="partial_signal")

    # B20. preds/v4p_bank_slim.npz clean missing items (e.g. quey_gen, quey_cnn, glm_quad, lazy:*)
    with np.load(os.path.join(ROOT, "preds/v4p_bank_slim.npz"), allow_pickle=True) as zv4:
        for j, nm in enumerate(zv4["names_v4p"]):
            snm = str(nm)
            if any(b in snm.lower() for b in ["dhan_18_blend", "masaya_stack", "dualresid"]):
                pc.add(f"v4p::{snm}", "v4p", "public", zv4["O_v4p"][:, j], zv4["T_v4p"][:, j], tier="quarantine")
            else:
                auth = snm.split(":")[0] if ":" in snm else "v4p"
                pc.add(f"v4p::{snm}", auth, "public", zv4["O_v4p"][:, j], zv4["T_v4p"][:, j])

    # B21. Include quarantined monya1 stack for post-mortem audit
    with np.load(os.path.join(ROOT, "external/banks_extra/monya1_s6e11-34m-lm-oof-pack/monya1_34m_lm_stack.npz")) as zm1:
        pc.add("quarantine::monya1_34m_lm_stack", "monya1", "public", zm1["oof_logit"], zm1["test_logit"], tier="quarantine")

    print(f"Raw collected: {len(pc.clean_items)} pure_l1, {len(pc.partial_items)} partial_signal, "
          f"{len(pc.quarantine_items)} quarantine, {len(pc.rejected)} rejected")

    # =========================================================================
    # C. XIN FENG RIDGE CONSISTENCY & NEAR-DUPLICATE DEDUP
    # =========================================================================
    # Sort clean_items so own models and direct primary sources come BEFORE secondary v4p/bundle copies
    def priority_key(rec):
        orig_pri = 0 if rec["origin"] == "own" else 1
        src_pri = 2 if (rec["name"].startswith("v4p::") or rec["name"].startswith("amanatar_q17::")) else 0
        return (orig_pri, src_pri, -rec["auc"], rec["name"])

    pc.clean_items.sort(key=priority_key)

    print("Deduplicating pure_l1 on standardized probit-rank (threshold |r| >= 0.9995)...")
    # Fast two-stage dedup: first compare on 120k strided probit-ranks, confirm on all 699,960 rows!
    strided = np.arange(0, len(y), 6)
    kept_clean = []
    kept_z_full = []
    kept_z_sub = []
    dups = []

    for rec in pc.clean_items:
        zf = probit_rank(rec["oof"]).astype(np.float32)
        zf = (zf - zf.mean()) / (zf.std() + 1e-12)
        zs = zf[strided]
        zs = (zs - zs.mean()) / (zs.std() + 1e-12)

        is_dup = False
        if kept_z_sub:
            Z_sub = np.column_stack(kept_z_sub)
            c_sub = np.abs((zs @ Z_sub) / len(strided))
            cand_idx = np.where(c_sub >= 0.9985)[0]
            for ci in cand_idx:
                c_full = float(np.abs(np.dot(zf, kept_z_full[ci]) / len(y)))
                if c_full >= 0.9995:
                    dups.append((rec["name"], kept_clean[ci]["name"], c_full))
                    is_dup = True
                    break
        if not is_dup:
            kept_clean.append(rec)
            kept_z_full.append(zf)
            kept_z_sub.append(zs)

    print(f"Kept {len(kept_clean)} unique pure_l1 models (removed {len(dups)} near-duplicates)")

    # Run Xin Feng OOF -> Test Ridge Consistency Check on ALL kept_clean models!
    print("Running Xin Feng Ridge OOF -> Test Consistency Audit...", flush=True)
    M_oof_probit = np.column_stack(kept_z_full).astype(np.float64)
    M_test_probit = np.column_stack([probit_rank(r["test"]) for r in kept_clean]).astype(np.float64)
    self_corr, rank_match = xin_feng_consistency_audit(M_oof_probit, M_test_probit, alpha=100.0)

    flagged = []
    final_clean = []
    for idx, rec in enumerate(kept_clean):
        sc = float(self_corr[idx])
        rm = int(rank_match[idx])
        rec["xf_self_corr"] = sc
        rec["xf_rank_match"] = rm
        if sc < 0.90 or rm > 1:
            print(f"  [XF note] {rec['name']}: self_corr={sc:.4f}, rank_match={rm}, auc={rec['auc']:.5f}", flush=True)
        # Only reject genuinely broken/swapped test alignment
        if sc < 0.55 or (rm > 5 and sc < 0.85):
            flagged.append((rec["name"], sc, rm))
        else:
            final_clean.append(rec)

    print(f"Xin Feng flagged {len(flagged)} misaligned models: {flagged[:10]}", flush=True)

    # Deduplicate partial_signal columns too (at |r| >= 0.995)
    pc.partial_items.sort(key=lambda r: (0 if r["origin"] == "own" else 1, -abs(r["auc"] - 0.5), r["name"]))
    kept_part = []
    kp_z = []
    for rec in pc.partial_items:
        zf = probit_rank(rec["oof"]).astype(np.float32)
        zf = (zf - zf.mean()) / (zf.std() + 1e-12)
        if kp_z:
            Z_p = np.column_stack(kp_z)
            if np.max(np.abs((zf @ Z_p) / len(y))) >= 0.995:
                continue
        kept_part.append(rec)
        kp_z.append(zf)

    print(f"Kept {len(kept_part)} unique partial_signal columns")

    # Save raw contiguous float32 .npy arrays (instant mmap load on exFAT; avoid large np.savez)
    O_clean = np.column_stack([r["oof"] for r in final_clean]).astype(np.float32)
    T_clean = np.column_stack([r["test"] for r in final_clean]).astype(np.float32)
    np.save(os.path.join(OUT_DIR, "O_clean_f32.npy"), O_clean)
    np.save(os.path.join(OUT_DIR, "T_clean_f32.npy"), T_clean)

    O_part = np.column_stack([r["oof"] for r in kept_part]).astype(np.float32) if kept_part else np.zeros((len(y), 0), dtype=np.float32)
    T_part = np.column_stack([r["test"] for r in kept_part]).astype(np.float32) if kept_part else np.zeros((299984, 0), dtype=np.float32)
    np.save(os.path.join(OUT_DIR, "O_part_f32.npy"), O_part)
    np.save(os.path.join(OUT_DIR, "T_part_f32.npy"), T_part)

    O_quar = np.column_stack([r["oof"] for r in pc.quarantine_items]).astype(np.float32) if pc.quarantine_items else np.zeros((len(y), 0), dtype=np.float32)
    T_quar = np.column_stack([r["test"] for r in pc.quarantine_items]).astype(np.float32) if pc.quarantine_items else np.zeros((299984, 0), dtype=np.float32)
    np.save(os.path.join(OUT_DIR, "O_quar_f32.npy"), O_quar)
    np.save(os.path.join(OUT_DIR, "T_quar_f32.npy"), T_quar)

    def strip_arrays(recs):
        out = []
        for r in recs:
            out.append({k: v for k, v in r.items() if k not in ("oof", "test")})
        return out

    pool_meta = {
        "clean_models": strip_arrays(final_clean),
        "partial_models": strip_arrays(kept_part),
        "quarantine_models": strip_arrays(pc.quarantine_items),
        "xin_feng_flagged": flagged,
        "duplicates_removed_count": len(dups),
        "duplicates_sample": dups[:40],
        "rejected": pc.rejected,
        "summary": {
            "n_clean": len(final_clean),
            "n_clean_own": sum(1 for r in final_clean if r["origin"] == "own"),
            "n_clean_public": sum(1 for r in final_clean if r["origin"] == "public"),
            "n_partial": len(kept_part),
            "n_quarantine": len(pc.quarantine_items),
        },
    }
    with open(os.path.join(OUT_DIR, "pool_meta.json"), "w") as f:
        json.dump(pool_meta, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"DONE in {elapsed:.1f}s! Summary: {pool_meta['summary']}")


if __name__ == "__main__":
    main()
