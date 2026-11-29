#!/usr/bin/env python3
"""V51.1 — 2D residual-error heatmap on Fold 0. NO_SUBMIT. $0."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

NO_SUBMIT = True
assert NO_SUBMIT

ROOT = Path(__file__).resolve().parents[2]
PRED = ROOT / "preds/v51_vision_f0"
LOG = ROOT / "logs/v51"
LOG.mkdir(parents=True, exist_ok=True)

X_FEAT = "amount_usd"
Y_FEAT = "merchant_risk_score"
N_BINS = 15


def folds42(y):
    f = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        f[va] = k
    return f


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def platt_oof_on_outer_train(z_full, y_full, folds, va0_mask):
    """Calibrate z_sov → p on rows outside Fold0 only; apply to va0 (leak-free)."""
    tr = ~va0_mask
    z_tr = z_full[tr].reshape(-1, 1)
    y_tr = y_full[tr]
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
    # if z already looks like probs, logit first
    z_use = z_full.copy()
    if 0.0 - 1e-6 <= float(np.nanmin(z_full)) and float(np.nanmax(z_full)) <= 1.0 + 1e-6:
        z_use = logit(np.clip(z_full, 1e-6, 1 - 1e-6))
    sc = StandardScaler()
    Xtr = sc.fit_transform(z_use[tr].reshape(-1, 1))
    lr.fit(Xtr, y_tr)
    p_va = lr.predict_proba(sc.transform(z_use[va0_mask].reshape(-1, 1)))[:, 1]
    return p_va


def main():
    print("[v51.1-heatmap] START NO_SUBMIT=$0", flush=True)
    tr = pd.read_csv(ROOT / "data/train.csv")
    y_full = tr["is_fraud"].to_numpy(int)
    folds = folds42(y_full)
    va0 = folds == 0
    assert int(va0.sum()) == 139992

    y = y_full[va0]
    x = tr.loc[va0, X_FEAT].to_numpy(float)
    yy = tr.loc[va0, Y_FEAT].to_numpy(float)

    z_sov_full = np.load(ROOT / "preds/v47_sovereign/z_sovereign_v0_oof.npy").ravel()
    z_sov = z_sov_full[va0]
    vision = np.load(PRED / "vision_f0_oof.npy").ravel().astype(float)
    assert vision.shape == (139992,)

    p_sov = platt_oof_on_outer_train(z_sov_full, y_full, folds, va0)
    r_sov = U(p_sov)
    r_vis = U(vision)

    # 15×15 quantile bins on va0 (fit edges on va0 — descriptive heatmap only, not a model gate)
    x_edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))
    y_edges = np.unique(np.quantile(yy, np.linspace(0, 1, N_BINS + 1)))
    # guard if too few unique edges
    if len(x_edges) < 3 or len(y_edges) < 3:
        raise RuntimeError("insufficient unique quantile edges")
    xi = np.clip(np.digitize(x, x_edges[1:-1], right=True), 0, len(x_edges) - 2)
    yi = np.clip(np.digitize(yy, y_edges[1:-1], right=True), 0, len(y_edges) - 2)
    n_bx, n_by = len(x_edges) - 1, len(y_edges) - 1

    n_bin = np.zeros((n_by, n_bx), float)
    pos_bin = np.zeros((n_by, n_bx), float)
    mae_sov = np.full((n_by, n_bx), np.nan)
    rank_err = np.full((n_by, n_bx), np.nan)  # |r_sov - y| proxy after scaling y
    mean_rdiff = np.full((n_by, n_bx), np.nan)
    mean_abs_rdiff = np.full((n_by, n_bx), np.nan)
    mae_vis_proxy = np.full((n_by, n_bx), np.nan)  # |y - r_vis| as rank-prob proxy
    bins_improved = []

    for by in range(n_by):
        for bx in range(n_bx):
            m = (yi == by) & (xi == bx)
            n = int(m.sum())
            n_bin[by, bx] = n
            if n == 0:
                continue
            pos_bin[by, bx] = int(y[m].sum())
            mae_sov[by, bx] = float(np.mean(np.abs(y[m] - p_sov[m])))
            rank_err[by, bx] = float(np.mean(np.abs(y[m].astype(float) - r_sov[m])))
            mean_rdiff[by, bx] = float(np.mean(r_vis[m] - r_sov[m]))
            mean_abs_rdiff[by, bx] = float(np.mean(np.abs(r_vis[m] - r_sov[m])))
            mae_vis_proxy[by, bx] = float(np.mean(np.abs(y[m].astype(float) - r_vis[m])))
            # "reduced error under vision" if rank-proxy MAE < sov MAE on same rows
            # Use comparable scale: mae on probability for sov vs clipped rank-as-p for vision
            mae_v = float(np.mean(np.abs(y[m] - np.clip(r_vis[m], 0, 1))))
            if mae_v + 1e-12 < mae_sov[by, bx]:
                bins_improved.append({
                    "by": by, "bx": bx, "n": n, "pos": int(pos_bin[by, bx]),
                    "mae_sov": mae_sov[by, bx], "mae_vis_rankproxy": mae_v,
                    "delta_mae": mae_v - mae_sov[by, bx],
                    "x_lo": float(x_edges[bx]), "x_hi": float(x_edges[bx + 1]),
                    "y_lo": float(y_edges[by]), "y_hi": float(y_edges[by + 1]),
                })

    # top-10 highest baseline-error bins (by mae_sov, n>=50)
    flat = []
    for by in range(n_by):
        for bx in range(n_bx):
            if n_bin[by, bx] < 50 or not np.isfinite(mae_sov[by, bx]):
                continue
            flat.append({
                "by": by, "bx": bx, "n": int(n_bin[by, bx]), "pos": int(pos_bin[by, bx]),
                "mae_sov": float(mae_sov[by, bx]),
                "rank_err_sov": float(rank_err[by, bx]),
                "mean_rank_diff_vis_minus_sov": float(mean_rdiff[by, bx]),
                "mean_abs_rank_diff": float(mean_abs_rdiff[by, bx]),
                "x_lo": float(x_edges[bx]), "x_hi": float(x_edges[bx + 1]),
                "y_lo": float(y_edges[by]), "y_hi": float(y_edges[by + 1]),
            })
    top10 = sorted(flat, key=lambda d: -d["mae_sov"])[:10]

    # global / bin correlations
    valid = np.isfinite(mae_sov) & (n_bin >= 50)
    corr = {}
    if valid.sum() >= 5:
        corr["spearman_mae_sov_vs_abs_rank_diff"] = float(
            spearmanr(mae_sov[valid], mean_abs_rdiff[valid]).correlation
        )
        corr["spearman_mae_sov_vs_mean_rank_diff"] = float(
            spearmanr(mae_sov[valid], mean_rdiff[valid]).correlation
        )
        corr["spearman_n_vs_mae_sov"] = float(spearmanr(n_bin[valid], mae_sov[valid]).correlation)
    corr["global_spearman_vision_vs_psov"] = float(spearmanr(vision, p_sov).correlation)
    corr["global_spearman_vision_vs_zsov"] = float(spearmanr(vision, z_sov).correlation)

    # plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    panels = [
        (mae_sov, f"Baseline MAE |y−p_sov|\n({X_FEAT} × {Y_FEAT})", "magma"),
        (mean_rdiff, "mean(rank(vision)−rank(p_sov))", "coolwarm"),
        (np.log1p(n_bin), "log1p(n_bin)", "viridis"),
    ]
    for ax, (mat, title, cmap) in zip(axes, panels):
        if "coolwarm" in cmap:
            v = np.nanmax(np.abs(mat[np.isfinite(mat)])) if np.isfinite(mat).any() else 1.0
            im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap, vmin=-v, vmax=v)
        else:
            im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"{X_FEAT} quantile bin")
        ax.set_ylabel(f"{Y_FEAT} quantile bin")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("V51.1 Fold-0 residual heatmap (NO_SUBMIT, $0)", fontsize=12)
    png = LOG / "v51_f0_residual_heatmap.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)

    summary = {
        "NO_SUBMIT": True,
        "cloud_spend_usd": 0.0,
        "pods": 0,
        "x_feature": X_FEAT,
        "y_feature": Y_FEAT,
        "n_bins_x": int(n_bx),
        "n_bins_y": int(n_by),
        "n_va0": 139992,
        "top10_highest_mae_sov_bins": top10,
        "n_bins_with_lower_vis_rankproxy_mae": len(bins_improved),
        "bins_improved_head": sorted(bins_improved, key=lambda d: d["delta_mae"])[:10],
        "any_bin_reduced_error_under_vision_rankproxy": len(bins_improved) > 0,
        "correlations": corr,
        "png": str(png),
        "note": "Heatmap bins are descriptive on va0; model gates remain out-of-subfold in test_visual_methods_f0.py",
    }
    (LOG / "v51_f0_heatmap_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[v51.1-heatmap] wrote {png}", flush=True)
    print(f"[v51.1-heatmap] improved_bins={len(bins_improved)} top_mae={top10[0]['mae_sov'] if top10 else None}", flush=True)
    print("[v51.1-heatmap] DONE NO_SUBMIT", flush=True)


if __name__ == "__main__":
    main()
