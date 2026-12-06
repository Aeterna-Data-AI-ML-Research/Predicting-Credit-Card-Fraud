"""Pure-NumPy engine for the S6E11 stacking pipeline.

Contents
--------
Metrics and transforms
    ``fast_auc`` (exact, tie-aware ROC-AUC), ``fast_rank01``, ``logit_rank``, ``probit_rank``,
    ``norm_ppf`` (Acklam inverse normal CDF).
Stackers
    ``fit_l2_logreg_newton`` (exact chunked Newton-Raphson L2 logistic regression with
    per-column penalties), ``nested_logreg_cv``, ``altan_group_penalized_cv``,
    ``oppenheimer_hard_row_cv``, ``laps_select_fold`` (bootstrap pair forward selection).
Audits and gates
    ``correlation_cluster``, ``xin_feng_consistency_audit`` (OOF-vs-test scale audit),
    ``paired_bootstrap_auc_deltas`` and ``paired_gate_check`` (fold wins plus paired
    bootstrap, the validation gate used throughout), ``apply_zero_zones`` (park provably
    fraud-free rows at the bottom of the ranking).

Only NumPy is required (no pandas / scikit-learn).
"""
import time
import numpy as np


def fast_rank01(v: np.ndarray) -> np.ndarray:
    """Tie-aware average fractional rank in (0, 1), matching (rankdata(v) - 0.5) / n."""
    v = np.asarray(v, dtype=np.float64).ravel()
    n = v.shape[0]
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    ranks = np.empty(n, dtype=np.float64)
    # Fast check for ties
    same = sv[1:] == sv[:-1]
    if not np.any(same):
        ranks[order] = (np.arange(n, dtype=np.float64) + 0.5) / n
        return ranks
    # Tie-aware average rank assignment
    idx = np.flatnonzero(~same)
    starts = np.empty(len(idx) + 1, dtype=np.int64)
    ends = np.empty(len(idx) + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = idx + 1
    ends[:-1] = idx + 1
    ends[-1] = n
    avg = (starts + ends - 1) * 0.5 + 1.0  # 1-based average rank
    r_sorted = np.repeat(avg, ends - starts)
    ranks[order] = (r_sorted - 0.5) / n
    return ranks


def fast_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney ROC AUC in pure NumPy."""
    y = np.asarray(y, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = s.shape[0]
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    sv = s[order]
    yv = y[order]
    same = sv[1:] == sv[:-1]
    if not np.any(same):
        pos_ranks = np.nonzero(yv)[0].astype(np.float64) + 1.0
    else:
        idx = np.flatnonzero(~same)
        starts = np.empty(len(idx) + 1, dtype=np.int64)
        ends = np.empty(len(idx) + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = idx + 1
        ends[:-1] = idx + 1
        ends[-1] = n
        avg = (starts + ends) * 0.5 + 0.5  # exact 1-based average rank = (start_0 + end_0 - 1)/2 + 1
        r_sorted = np.repeat(avg, ends - starts)
        pos_ranks = r_sorted[yv != 0]
    rank_sum = float(pos_ranks.sum())
    return (rank_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


def norm_ppf(p: np.ndarray) -> np.ndarray:
    """Peter J. Acklam inverse standard normal CDF (max error < 1.15e-9)."""
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    a = np.array([
        -3.969683028665376e01,  2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01,  2.506628277459239e00,
    ])
    b = np.array([
        -5.447609879822406e01,  1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01,
    ])
    c = np.array([
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00,  4.374664141464968e00,  2.938163982698783e00,
    ])
    d = np.array([
         7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e00,
         3.754408661907416e00,
    ])
    plow = 0.02425
    phigh = 1.0 - plow
    out = np.empty_like(p, dtype=np.float64)

    lo = p < plow
    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p[lo]))
        out[lo] = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                  ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)

    hi = p > phigh
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p[hi]))
        out[hi] = -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                   ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)

    mid = (~lo) & (~hi)
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        out[mid] = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
                   (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    return out


def probit_rank(v: np.ndarray) -> np.ndarray:
    return norm_ppf(fast_rank01(v))


def logit_rank(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    r = np.clip(fast_rank01(v), eps, 1.0 - eps)
    return np.log(r / (1.0 - r))


def fit_l2_logreg_newton(
    X: np.ndarray,
    y: np.ndarray,
    reg: float | np.ndarray = 100.0,
    max_iter: int = 35,
    tol: float = 1e-7,
    chunk_rows: int = 65536,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Exact damped Newton-Raphson L2 logistic regression matching sklearn LogisticRegression objective:
      min_{w,b}  0.5 * sum_j reg_j * w_j^2  +  sum_i sw_i * BCE(y_i, sigmoid(X_i @ w + b))
    where reg_j = 1.0 / C. Uses chunked BLAS accumulation so float32 inputs never
    allocate multi-GB float64/weighted copies.
    """
    y64 = np.asarray(y, dtype=np.float64).ravel()
    sw = np.ones_like(y64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()
    n, m = X.shape
    reg_vec = np.full(m, float(reg), dtype=np.float64) if np.ndim(reg) == 0 else np.asarray(reg, dtype=np.float64).ravel()
    assert reg_vec.shape[0] == m

    w = np.zeros(m, dtype=np.float64)
    p0 = float(np.clip(np.sum(sw * y64) / max(float(sw.sum()), 1e-12), 1e-6, 1.0 - 1e-6))
    b = float(np.log(p0 / (1.0 - p0)))

    def matvec_eta(w_v: np.ndarray, b_s: float) -> np.ndarray:
        if X.dtype == np.float64 and n * m <= 120_000_000:
            return X @ w_v + b_s
        eta_out = np.empty(n, dtype=np.float64)
        for s in range(0, n, chunk_rows):
            e = min(n, s + chunk_rows)
            eta_out[s:e] = X[s:e].astype(np.float64, copy=False) @ w_v + b_s
        return eta_out

    def loss_from_eta(eta_v: np.ndarray, w_v: np.ndarray) -> float:
        ll = np.sum(sw * (np.logaddexp(0.0, eta_v) - y64 * eta_v))
        return float(ll + 0.5 * np.dot(reg_vec, w_v * w_v))

    eta = matvec_eta(w, b)
    cur_loss = loss_from_eta(eta, w)
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -40.0, 40.0)))
        r = sw * (p - y64)
        wt = sw * np.maximum(p * (1.0 - p), 1e-12)

        g_w = np.zeros(m, dtype=np.float64)
        H_ww = np.zeros((m, m), dtype=np.float64)
        h_wb = np.zeros(m, dtype=np.float64)
        for s in range(0, n, chunk_rows):
            e = min(n, s + chunk_rows)
            Xc = X[s:e].astype(np.float64, copy=False)
            g_w += Xc.T @ r[s:e]
            wt_c = wt[s:e]
            h_wb += Xc.T @ wt_c
            Xw_c = Xc * wt_c[:, None]
            H_ww += Xc.T @ Xw_c
        g_w += reg_vec * w
        g_b = float(r.sum())
        grad_norm = float(np.sqrt(np.dot(g_w, g_w) + g_b * g_b))
        if grad_norm < tol * n:
            break

        H_ww[np.diag_indices(m)] += reg_vec + 1e-10
        h_bb = float(wt.sum()) + 1e-10

        H = np.empty((m + 1, m + 1), dtype=np.float64)
        H[:m, :m] = H_ww
        H[:m, m] = h_wb
        H[m, :m] = h_wb
        H[m, m] = h_bb

        g = np.empty(m + 1, dtype=np.float64)
        g[:m] = g_w
        g[m] = g_b

        try:
            L = np.linalg.cholesky(H)
            step = np.linalg.solve(L.T, np.linalg.solve(L, -g))
        except np.linalg.LinAlgError:
            step = np.linalg.solve(H + 1e-6 * np.eye(m + 1), -g)

        dw, db = step[:m], float(step[m])
        d_eta = matvec_eta(dw, db)
        slope = float(np.dot(g, step))
        alpha = 1.0
        accepted = False
        for _ls in range(20):
            cand_w = w + alpha * dw
            cand_b = b + alpha * db
            cand_eta = eta + alpha * d_eta
            cand_loss = loss_from_eta(cand_eta, cand_w)
            if cand_loss <= cur_loss + 1e-4 * alpha * slope:
                w, b, eta, cur_loss = cand_w, cand_b, cand_eta, cand_loss
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        if np.max(np.abs(alpha * step)) < tol:
            break
    return w, b


def nested_logreg_cv(
    Zo: np.ndarray,
    Zt: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    reg: float | np.ndarray = 100.0,
    mask_fit: np.ndarray | None = None,
    standardize_in_fold: bool = False,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run leakage-free K-fold nested logistic regression on (Zo, Zt).
    Returns: (oof_logits, test_logits_foldavg, coefs_per_fold).
    """
    n, m = Zo.shape
    nt = Zt.shape[0]
    oof = np.zeros(n, dtype=np.float64)
    test_logits = np.zeros(nt, dtype=np.float64)
    n_folds = int(folds.max()) + 1
    coefs = np.zeros((n_folds, m), dtype=np.float64)

    for k in range(n_folds):
        tr = folds != k
        va = folds == k
        tr_fit = tr if mask_fit is None else (tr & mask_fit)
        Xtr = Zo[tr_fit]
        Xva = Zo[va]
        Xte = Zt
        if standardize_in_fold:
            mu = Xtr.mean(axis=0, dtype=np.float64).astype(np.float32)
            sd = np.maximum(Xtr.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
            Xtr = Xtr.astype(np.float32, copy=True)
            Xtr -= mu
            Xtr /= sd
            Xva = (Xva.astype(np.float32, copy=False) - mu) / sd
            Xte = (Xte.astype(np.float32, copy=False) - mu) / sd
        sw_fit = None if sample_weight is None else sample_weight[tr_fit]
        w, b = fit_l2_logreg_newton(Xtr, y[tr_fit], reg=reg, sample_weight=sw_fit)
        oof[va] = Xva @ w + b
        test_logits += (Xte @ w + b) / n_folds
        coefs[k] = w
    return oof, test_logits, coefs


def correlation_cluster(Z_sample: np.ndarray, corr_thresh: float = 0.992) -> np.ndarray:
    """
    Greedy connected-components / single-linkage clustering on correlation matrix
    to group near-duplicate/same-recipe models (for Altan Sener per-group penalty & group avgs).
    """
    Zs = (Z_sample - Z_sample.mean(axis=0)) / np.maximum(Z_sample.std(axis=0), 1e-8)
    C = (Zs.T @ Zs) / Z_sample.shape[0]
    m = C.shape[0]
    adj = np.abs(C) >= corr_thresh
    visited = np.zeros(m, dtype=bool)
    groups = np.full(m, -1, dtype=np.int32)
    gid = 0
    for i in range(m):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            groups[u] = gid
            nbrs = np.nonzero(adj[u] & (~visited))[0]
            for v in nbrs:
                visited[v] = True
                stack.append(int(v))
        gid += 1
    return groups


def xin_feng_consistency_audit(
    Zo_sub: np.ndarray,
    Zt_sub: np.ndarray,
    alpha: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Xin Feng (7th place) Ridge OOF->Test consistency test.
    Solves leave-one-out Ridge reconstruction using Woodbury/precision inverse!
    Wait: exact leave-one-out multi-target Ridge inverse takes ONE Cholesky of (Z^T Z + alpha I)!
    Let A = Z^T Z + alpha I. Actually for each j:
      w_{-j} from A_{-j,-j}^{-1} (Z_{-j}^T z_j) -> can be computed via block matrix / precision matrix!
    Using P = (Zo^T Zo + alpha I)^{-1}:
      Leave-one-out regression residual of col j onto Z_{-j}:
      Exact Ridge LOO coefficient vector for target j on Z_{-j}:
        beta_{-j} = -P_{-j, j} / P_{j, j}  ? Wait let's verify!
    Let M = Zo^T Zo + alpha I. Let A_jj be submatrix excluding j.
    In least squares / Ridge with penalty alpha * ||w||^2:
      Notice P = M^{-1} satisfies M P = I.
      For column j of M P = I:
        (Z_{-j}^T Z_{-j} + alpha I) P_{-j, j} + Z_{-j}^T z_j P_{j, j} = 0
      Therefore:
        (Z_{-j}^T Z_{-j} + alpha I)^{-1} Z_{-j}^T z_j = - P_{-j, j} / P_{j, j}  !!!
    THAT IS AN EXACT ALGEBRAIC IDENTITY — solves ALL M columns simultaneously in ONE matrix inverse (~50ms)!
    Returns:
      self_corr: Pearson corr between reconstructed T_hat_j and actual T_j
      rank_match: Rank of self_corr among corr(T_hat_j, T_k) for all k (1 = exact top match)
    """
    Zo64 = np.asarray(Zo_sub, dtype=np.float64)
    Zt64 = np.asarray(Zt_sub, dtype=np.float64)
    mu_o = Zo64.mean(axis=0)
    sd_o = np.maximum(Zo64.std(axis=0), 1e-8)
    Zo_n = (Zo64 - mu_o) / sd_o
    Zt_n = (Zt64 - Zt64.mean(axis=0)) / np.maximum(Zt64.std(axis=0), 1e-8)

    m = Zo_n.shape[1]
    G = Zo_n.T @ Zo_n
    G[np.diag_indices(m)] += alpha
    P = np.linalg.inv(G)
    diagP = np.diag(P)
    # W[i, j] (i != j) = -P[i, j] / P[j, j], W[j, j] = 0
    W = -P / diagP[None, :]
    np.fill_diagonal(W, 0.0)

    T_hat = Zt_n @ W
    T_hat = (T_hat - T_hat.mean(axis=0)) / np.maximum(T_hat.std(axis=0), 1e-8)
    # Cross-correlation matrix C_jk = corr(T_hat_j, T_k)
    C = (T_hat.T @ Zt_n) / Zt_n.shape[0]
    self_corr = np.diag(C).copy()
    # Rank of self_corr among all columns k (1 = highest)
    rank_match = np.sum(C >= self_corr[:, None] - 1e-12, axis=1)
    return self_corr, rank_match


def build_group_summary_columns(
    Zo: np.ndarray,
    Zt: np.ndarray,
    groups: np.ndarray,
    min_group_size: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Altan Sener (2nd place) summary columns:
    Average correlated / multi-seed groups of models into clean summary columns,
    standardize, and return (Go, Gt, group_sizes_for_all_cols).
    """
    uniq_g, counts = np.unique(groups, return_counts=True)
    go_list, gt_list = [], []
    for g, cnt in zip(uniq_g, counts):
        if cnt < min_group_size:
            continue
        cols = np.flatnonzero(groups == g)
        go_g = Zo[:, cols].mean(axis=1)
        gt_g = Zt[:, cols].mean(axis=1)
        mu = go_g.mean()
        sd = max(float(go_g.std()), 1e-8)
        go_list.append((go_g - mu) / sd)
        gt_list.append((gt_g - mu) / sd)
    if not go_list:
        return np.empty((Zo.shape[0], 0)), np.empty((Zt.shape[0], 0)), counts[groups]
    Go = np.column_stack(go_list)
    Gt = np.column_stack(gt_list)
    return Go, Gt, counts[groups]


def altan_group_penalized_cv(
    Zo: np.ndarray,
    Zt: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    groups: np.ndarray,
    C_base: float = 0.01,
    gamma: float = 1.0,
    add_group_avgs: bool = True,
    summary_C: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Altan Sener Stacker 1:
    Regularized L2 Logistic Regression with stronger penalty on multi-member/correlated groups
    (`reg_j = (group_size_j ** gamma) / C_base`), optionally augmented with group-average summary columns!
    """
    Go, Gt, g_sizes = build_group_summary_columns(Zo, Zt, groups, min_group_size=2)
    reg_base = (g_sizes.astype(np.float64) ** gamma) / C_base
    if add_group_avgs and Go.shape[1] > 0:
        Xo = np.hstack([Zo, Go])
        Xt = np.hstack([Zt, Gt])
        reg_sum = np.full(Go.shape[1], 1.0 / summary_C, dtype=np.float64)
        reg = np.concatenate([reg_base, reg_sum])
    else:
        Xo, Xt, reg = Zo, Zt, reg_base
    oof, te, _ = nested_logreg_cv(Xo, Xt, y, folds, reg=reg)
    return oof, te


def oppenheimer_hard_row_cv(
    Zo: np.ndarray,
    Zt: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    zone1_tr: np.ndarray,
    oof_aucs: np.ndarray,
    C: float = 0.005,
    top_k: int = 10,
    q_keep: float = 0.60,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Oppenheimer (10th place) Focused Hard-Row L2 LR:
    Fit logistic stacker ONLY on rows outside Zone 1 whose top-K mean rank > quantile q_keep (0.60),
    then score all rows. Label-free mask!
    """
    top_cols = np.argsort(-oof_aucs)[:min(top_k, Zo.shape[1])]
    # Compute top10 mean in rank space (already monotonic in standardized logit/probit ranks)
    score_proxy = np.column_stack([fast_rank01(Zo[:, j]) for j in top_cols]).mean(axis=1)
    thresh = float(np.quantile(score_proxy[~zone1_tr], q_keep))
    hard_mask = (~zone1_tr) & (score_proxy > thresh)
    oof, te, _ = nested_logreg_cv(Zo, Zt, y, folds, reg=1.0 / C, mask_fit=hard_mask)
    return oof, te


def apply_zero_zones(
    scores: np.ndarray,
    masks_ordered: list[np.ndarray],
) -> np.ndarray:
    """
    Rank-preserving hierarchical zero-fraud zone placement at the bottom of the ranking.
    masks_ordered[0] is parked lowest, then masks_ordered[1], ..., active rows on top.
    """
    r = fast_rank01(scores)
    out = r.copy()
    used = np.zeros(len(scores), dtype=bool)
    n_masks = len(masks_ordered)
    for idx, m in enumerate(masks_ordered):
        m_eff = np.asarray(m, dtype=bool) & (~used)
        # Rank within m_eff preserved below everything above it
        out[m_eff] = r[m_eff] - float(n_masks - idx + 1)
        used |= m_eff
    return fast_rank01(out)


def _auc_from_sorted_boot_counts(
    y_sorted: np.ndarray,
    sv: np.ndarray,
    M_sorted: np.ndarray,
) -> np.ndarray:
    """Exact tie-aware AUC across B bootstrap weight columns simultaneously."""
    m_pos = M_sorted * y_sorted[:, None]
    m_neg = M_sorted * (1 - y_sorted)[:, None]
    same = sv[1:] == sv[:-1]
    if np.any(same):
        grp_starts = np.concatenate([np.array([0], dtype=np.int64), np.flatnonzero(~same) + 1])
        g_pos = np.add.reduceat(m_pos, grp_starts, axis=0)
        g_neg = np.add.reduceat(m_neg, grp_starts, axis=0)
    else:
        g_pos = m_pos
        g_neg = m_neg
    cum_neg_strict = np.cumsum(g_neg, axis=0) - g_neg
    num = np.sum(g_pos * (cum_neg_strict + 0.5 * g_neg), axis=0, dtype=np.float64)
    den = np.sum(g_pos, axis=0, dtype=np.float64) * np.sum(g_neg, axis=0, dtype=np.float64)
    return num / np.maximum(den, 1.0)


def paired_bootstrap_auc_deltas(
    y: np.ndarray,
    base: np.ndarray,
    cand: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
    chunk: int = 50,
) -> np.ndarray:
    """
    Exact O(N log N + N * n_boot) paired bootstrap AUC differences (cand - base).
    Sorts `base` and `cand` ONLY ONCE, then evaluates all `n_boot` multinomial draws vectorially!
    """
    y64 = np.asarray(y, dtype=np.int64).ravel()
    base64 = np.asarray(base, dtype=np.float64).ravel()
    cand64 = np.asarray(cand, dtype=np.float64).ravel()
    n = len(y64)

    ord_b = np.argsort(base64, kind="mergesort")
    sv_b, y_b = base64[ord_b], y64[ord_b]
    ord_c = np.argsort(cand64, kind="mergesort")
    sv_c, y_c = cand64[ord_c], y64[ord_c]

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    pos = 0
    while pos < n_boot:
        bsz = min(chunk, n_boot - pos)
        # Multinomial bootstrap columns (exact sampling with replacement)
        M = np.empty((n, bsz), dtype=np.int32)
        for j in range(bsz):
            idx = rng.integers(0, n, size=n)
            M[:, j] = np.bincount(idx, minlength=n)
        auc_b = _auc_from_sorted_boot_counts(y_b, sv_b, M[ord_b])
        auc_c = _auc_from_sorted_boot_counts(y_c, sv_c, M[ord_c])
        deltas[pos : pos + bsz] = auc_c - auc_b
        pos += bsz
    return deltas


def laps_select_fold(
    R_tr: np.ndarray,
    y_tr: np.ndarray,
    R_va: np.ndarray,
    R_te: np.ndarray,
    max_steps: int = 40,
    top_single: int = 8,
    n_boot: int = 60,
    alpha_grid: tuple[float, ...] = (0.03, 0.06, 0.12),
    seed: int = 0,
    boot_frac: float = 0.75,
    sub_n: int = 100_000,
    win_rate_thresh: float = 0.62,
    solo_aucs_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float]]]:
    """
    Fast Altan Sener LAPS (Lookahead Pairwise Forward Selection with Bootstrap Check).
    Uses a stratified subsample per seed + fast residual pre-screen + vectorized paired bootstrap.
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_tr == 1)
    neg_idx = np.flatnonzero(y_tr == 0)
    n_pos_keep = min(len(pos_idx), int(len(pos_idx) * boot_frac) + 1)
    n_neg_keep = min(len(neg_idx), max(20_000, sub_n - n_pos_keep))
    sub_idx = np.concatenate([
        rng.choice(pos_idx, size=n_pos_keep, replace=False),
        rng.choice(neg_idx, size=n_neg_keep, replace=False),
    ])
    sub_idx.sort()

    Rs = R_tr[sub_idx].astype(np.float64)
    ys = y_tr[sub_idx].astype(np.int64)
    n_s, m = Rs.shape
    Rs_n = (Rs - Rs.mean(axis=0)) / np.maximum(Rs.std(axis=0), 1e-8)

    M_boot = np.empty((n_s, n_boot), dtype=np.int16)
    for j in range(n_boot):
        bi = rng.integers(0, n_s, size=n_s)
        M_boot[:, j] = np.bincount(bi, minlength=n_s)

    def boot_pos_rate(cur_s: np.ndarray, cand_s: np.ndarray) -> tuple[float, float]:
        ord_b = np.argsort(cur_s, kind="mergesort")
        auc_b = _auc_from_sorted_boot_counts(ys[ord_b], cur_s[ord_b], M_boot[ord_b])
        ord_c = np.argsort(cand_s, kind="mergesort")
        auc_c = _auc_from_sorted_boot_counts(ys[ord_c], cand_s[ord_c], M_boot[ord_c])
        d = auc_c - auc_b
        return float(d.mean()), float((d > 0).mean())

    # Step 0: pick best single on this seed's stratified subset (top 80 by hint if provided)
    if solo_aucs_hint is not None and m > 80:
        cand0 = np.argsort(-solo_aucs_hint)[:80]
    else:
        cand0 = np.arange(m)
    best0 = int(cand0[0])
    best0_auc = -1.0
    for j in cand0:
        sc = fast_auc(ys, Rs[:, int(j)])
        if sc > best0_auc:
            best0_auc = sc
            best0 = int(j)

    cur_s = Rs[:, best0].copy()
    cur_va = R_va[:, best0].astype(np.float64, copy=True)
    cur_te = R_te[:, best0].astype(np.float64, copy=True)
    cur_auc = best0_auc
    chosen = [(best0, 1.0)]

    # Fast screening slice: all kept positives + 12k negatives (~19k rows)
    f_pos = np.flatnonzero(ys == 1)
    f_neg = rng.choice(np.flatnonzero(ys == 0), size=min(len(ys) - len(f_pos), 12_000), replace=False)
    f_idx = np.sort(np.concatenate([f_pos, f_neg]))
    Rf = Rs[f_idx]
    yf = ys[f_idx]
    top_hint_cols = np.argsort(-solo_aucs_hint)[:25] if solo_aucs_hint is not None else np.arange(min(25, m))

    for _step in range(1, max_steps):
        # Vectorized residual screen on Rs_n to narrow 380 -> top 75 candidates in <5ms
        cur_prob = 1.0 / (1.0 + np.exp(-np.clip((cur_s - cur_s.mean()) / max(float(cur_s.std()), 1e-6), -12.0, 12.0)))
        res = ys.astype(np.float64) - cur_prob
        res_corr = np.abs(Rs_n.T @ res)
        cand_pool = np.unique(np.concatenate([np.argsort(-res_corr)[:65], top_hint_cols]))

        screen_scores = np.full(m, -1.0, dtype=np.float64)
        cf = cur_s[f_idx]
        for j in cand_pool:
            screen_scores[j] = fast_auc(yf, 0.92 * cf + 0.08 * Rf[:, int(j)])
        shortlist = np.argsort(-screen_scores)[:top_single]

        best_single = None
        for j in shortlist:
            rj = Rs[:, int(j)]
            for a in alpha_grid:
                cand = (1.0 - a) * cur_s + a * rj
                sc = fast_auc(ys, cand)
                if best_single is None or sc > best_single[0]:
                    best_single = (sc, int(j), float(a), cand)

        pair_pool = shortlist[:5]
        best_pair = None
        for p_i in range(len(pair_pool)):
            j1 = int(pair_pool[p_i])
            for p_k in range(p_i + 1, len(pair_pool)):
                j2 = int(pair_pool[p_k])
                r_pair = 0.5 * (Rs[:, j1] + Rs[:, j2])
                for a in (0.06, 0.14, 0.22):
                    cand = (1.0 - a) * cur_s + a * r_pair
                    sc = fast_auc(ys, cand)
                    if best_pair is None or sc > best_pair[0]:
                        best_pair = (sc, j1, j2, float(a), cand)

        cands_to_check = [(best_single[1], best_single[2], best_single[3], best_single[0])]
        if best_pair is not None and best_pair[0] > best_single[0]:
            j1, j2, a_p = best_pair[1], best_pair[2], best_pair[3]
            c1 = (1.0 - 0.5 * a_p) * cur_s + 0.5 * a_p * Rs[:, j1]
            c2 = (1.0 - 0.5 * a_p) * cur_s + 0.5 * a_p * Rs[:, j2]
            s1, s2 = fast_auc(ys, c1), fast_auc(ys, c2)
            # Check the pair with bootstrap test and prioritize the better one
            mean_pair, _ = boot_pos_rate(c2, c1)
            if mean_pair >= 0.0:
                cands_to_check.insert(0, (j1, 0.5 * a_p, c1, s1))
            else:
                cands_to_check.insert(0, (j2, 0.5 * a_p, c2, s2))

        accepted = False
        for j_add, a_add, vec_add, sc_add in cands_to_check:
            if sc_add <= cur_auc + 3e-7:
                continue
            mean_d, win_rate = boot_pos_rate(cur_s, vec_add)
            if mean_d > 0 and win_rate >= win_rate_thresh:
                cur_s = vec_add
                cur_va = (1.0 - a_add) * cur_va + a_add * R_va[:, j_add].astype(np.float64)
                cur_te = (1.0 - a_add) * cur_te + a_add * R_te[:, j_add].astype(np.float64)
                cur_auc = sc_add
                chosen.append((j_add, a_add))
                accepted = True
                break
        if not accepted:
            break

    return cur_va, cur_te, chosen


def paired_gate_check(
    y: np.ndarray,
    folds: np.ndarray,
    base: np.ndarray,
    cand: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> dict:
    """Altan Sener evaluation gate: pooled delta, fold wins, and 95% paired bootstrap."""
    base_auc = fast_auc(y, base)
    cand_auc = fast_auc(y, cand)
    delta = cand_auc - base_auc
    fold_deltas = []
    for k in range(int(folds.max()) + 1):
        m = folds == k
        fold_deltas.append(fast_auc(y[m], cand[m]) - fast_auc(y[m], base[m]))
    fold_deltas = np.array(fold_deltas)
    wins = int((fold_deltas > 0).sum())

    b_deltas = paired_bootstrap_auc_deltas(y, base, cand, n_boot=n_boot, seed=seed)
    p05 = float(np.percentile(b_deltas, 5))
    return {
        "base_auc": base_auc,
        "cand_auc": cand_auc,
        "delta_e5": delta * 1e5,
        "fold_wins": wins,
        "fold_deltas_e5": np.round(fold_deltas * 1e5, 2).tolist(),
        "boot_p05_e5": p05 * 1e5,
        "boot_pos_frac": float((b_deltas > 0).mean()),
    }
