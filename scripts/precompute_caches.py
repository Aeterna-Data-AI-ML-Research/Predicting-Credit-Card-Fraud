"""Precompute rank, logit(rank), probit(rank), and safe native-logit transforms into tmp/dec6_cache/."""
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from s6e11.engine import fast_rank01, norm_ppf, fast_auc

t_start = time.perf_counter()
O = np.load("tmp/dec6_cache/O_clean_f32.npy")
T = np.load("tmp/dec6_cache/T_clean_f32.npy")
Op = np.load("tmp/dec6_cache/O_part_f32.npy")
Tp = np.load("tmp/dec6_cache/T_part_f32.npy")
print(f"Loaded raw caches in {time.perf_counter() - t_start:.2f}s", flush=True)


def rank_matrix(M: np.ndarray) -> np.ndarray:
    n, m = M.shape
    R = np.empty((n, m), dtype=np.float32)
    # Transpose copy makes each column contiguous in memory
    Mt = np.ascontiguousarray(M.T)
    for j in range(m):
        R[:, j] = fast_rank01(Mt[j]).astype(np.float32)
    return R


t0 = time.perf_counter()
R = rank_matrix(O)
Rt = rank_matrix(T)
Rp = rank_matrix(Op)
Rtp = rank_matrix(Tp)
print(f"Ranked clean ({O.shape[1]}) + partial ({Op.shape[1]}) in {time.perf_counter() - t0:.2f}s", flush=True)

np.save("tmp/dec6_cache/R_clean_f32.npy", R)
np.save("tmp/dec6_cache/Rt_clean_f32.npy", Rt)
np.save("tmp/dec6_cache/R_part_f32.npy", Rp)
np.save("tmp/dec6_cache/Rt_part_f32.npy", Rtp)


def to_logit(R_mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n, m = R_mat.shape
    out = np.empty((n, m), dtype=np.float32)
    for s in range(0, n, 100_000):
        e = min(n, s + 100_000)
        rc = np.clip(R_mat[s:e].astype(np.float64), eps, 1.0 - eps)
        out[s:e] = np.log(rc / (1.0 - rc)).astype(np.float32)
    return out


def to_probit(R_mat: np.ndarray) -> np.ndarray:
    n, m = R_mat.shape
    out = np.empty((n, m), dtype=np.float32)
    for j in range(m):
        out[:, j] = norm_ppf(R_mat[:, j]).astype(np.float32)
    return out


t1 = time.perf_counter()
L = to_logit(R)
Lt = to_logit(Rt)
Lp = to_logit(Rp)
Ltp = to_logit(Rtp)
del Rp, Rtp
P = to_probit(R)
Pt = to_probit(Rt)
np.save("tmp/dec6_cache/L_clean_f32.npy", L)
np.save("tmp/dec6_cache/Lt_clean_f32.npy", Lt)
np.save("tmp/dec6_cache/L_part_f32.npy", Lp)
np.save("tmp/dec6_cache/Lt_part_f32.npy", Ltp)
np.save("tmp/dec6_cache/P_clean_f32.npy", P)
np.save("tmp/dec6_cache/Pt_clean_f32.npy", Pt)
del Lp, Ltp, P, Pt, R
print(f"Saved logit & probit transforms in {time.perf_counter() - t1:.2f}s", flush=True)

# Safe Native Logit (Ole-Jakob native-scale test without OOF/Test mismatch blowups):
# - If col is matched prob_01 (not uniform rank, min>=0, max<=1): logit(clip(v, 1e-6, 1-1e-6))
# - If col is matched logit_unbounded without mean/std drift: raw v
# - If col is rank_uniform OR has OOF-vs-Test format/scale drift: quantile-match T onto O's native logit scale
#   (when O is logit) or use logit(rank) if both are uniform ranks!
t2 = time.perf_counter()
N = np.empty_like(O, dtype=np.float32)
Nt = np.empty_like(T, dtype=np.float32)
n_tr = O.shape[0]
grid_o = (np.arange(n_tr, dtype=np.float64) + 0.5) / n_tr
scale_stats = {"matched_prob": 0, "matched_logit": 0, "quantile_aligned": 0, "rank_to_logit": 0}
for j in range(O.shape[1]):
    vo = O[:, j].astype(np.float64)
    vt = T[:, j].astype(np.float64)
    mn_o, mx_o = float(vo.min()), float(vo.max())
    mn_t, mx_t = float(vt.min()), float(vt.max())
    dm = abs(float(vo.mean() - vt.mean()))
    rs = abs(float(vo.std()) - float(vt.std())) / max(float(vo.std()), 1e-6)
    is_unif_o = (mn_o >= 0.0 and mx_o <= 1.0 and abs(float(vo.mean()) - 0.5) < 0.03 and abs(float(vo.std()) - 0.2886) < 0.02)
    is_unif_t = (mn_t >= 0.0 and mx_t <= 1.0 and abs(float(vt.mean()) - 0.5) < 0.03 and abs(float(vt.std()) - 0.2886) < 0.02)

    if is_unif_o and is_unif_t:
        N[:, j] = L[:, j]
        Nt[:, j] = Lt[:, j]
        scale_stats["rank_to_logit"] += 1
    elif (mn_o >= 0.0 and mx_o <= 1.0) and (mn_t >= 0.0 and mx_t <= 1.0) and (not is_unif_o) and (not is_unif_t) and dm <= 0.05 and rs <= 0.15:
        vo_c = np.clip(vo, 1e-6, 1.0 - 1e-6)
        vt_c = np.clip(vt, 1e-6, 1.0 - 1e-6)
        N[:, j] = np.log(vo_c / (1.0 - vo_c)).astype(np.float32)
        Nt[:, j] = np.log(vt_c / (1.0 - vt_c)).astype(np.float32)
        scale_stats["matched_prob"] += 1
    elif (mn_o < 0.0 or mx_o > 1.0) and (mn_t < 0.0 or mx_t > 1.0) and dm <= 0.10 and rs <= 0.15:
        N[:, j] = vo.astype(np.float32)
        Nt[:, j] = vt.astype(np.float32)
        scale_stats["matched_logit"] += 1
    else:
        # Quantile-align T via Rt onto O's native empirical CDF (convert prob_01 O to logit first if needed)
        if mn_o >= 0.0 and mx_o <= 1.0 and not is_unif_o:
            vo = np.log(np.clip(vo, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(vo, 1e-6, 1.0 - 1e-6)))
        elif is_unif_o:
            vo = L[:, j].astype(np.float64)
        N[:, j] = vo.astype(np.float32)
        Nt[:, j] = np.interp(Rt[:, j].astype(np.float64), grid_o, np.sort(vo)).astype(np.float32)
        scale_stats["quantile_aligned"] += 1

np.save("tmp/dec6_cache/N_clean_f32.npy", N)
np.save("tmp/dec6_cache/Nt_clean_f32.npy", Nt)
print(f"Saved safe native logits in {time.perf_counter() - t2:.2f}s | stats={scale_stats}", flush=True)
print(f"Total precompute time: {time.perf_counter() - t_start:.2f}s", flush=True)
