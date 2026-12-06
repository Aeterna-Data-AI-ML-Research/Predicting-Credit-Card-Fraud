"""Unit tests for the pure-NumPy engine (``s6e11.engine``)."""

from __future__ import annotations

import numpy as np
import pytest

from s6e11.engine import (
    apply_zero_zones,
    fast_auc,
    fast_rank01,
    fit_l2_logreg_newton,
    logit_rank,
    norm_ppf,
    paired_bootstrap_auc_deltas,
    paired_gate_check,
    probit_rank,
)


def brute_force_auc(y: np.ndarray, s: np.ndarray) -> float:
    """O(n_pos * n_neg) Mann-Whitney AUC with half credit for ties."""
    pos, neg = s[y == 1], s[y == 0]
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fast_auc_matches_brute_force_with_ties(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(400) < 0.2).astype(int)
    s = rng.integers(0, 15, size=400).astype(float) + 0.5 * y  # many ties, informative
    assert fast_auc(y, s) == pytest.approx(brute_force_auc(y, s), abs=1e-12)


def test_fast_auc_perfect_inverse_and_degenerate():
    y = np.array([0, 0, 1, 1])
    assert fast_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert fast_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert fast_auc(np.zeros(5, dtype=int), np.arange(5.0)) == 0.5  # no positives


def test_fast_rank01_ties_range_and_order():
    v = np.array([3.0, 1.0, 2.0, 2.0, 5.0])
    r = fast_rank01(v)
    assert r.min() > 0 and r.max() < 1
    assert r[2] == pytest.approx(r[3])  # tied values share the average rank
    assert np.array_equal(np.argsort(r, kind="stable"), np.argsort(v, kind="stable"))
    # (rank - 0.5) / n convention without ties
    assert fast_rank01(np.array([10.0, 20.0, 30.0])) == pytest.approx([1 / 6, 3 / 6, 5 / 6])


def test_norm_ppf_known_values():
    p = np.array([0.5, 0.975, 0.025, 0.8413447460685429])
    assert norm_ppf(p) == pytest.approx([0.0, 1.959963984540054, -1.959963984540054, 1.0], abs=1e-7)


def test_rank_transforms_are_monotone_and_symmetric():
    rng = np.random.default_rng(3)
    v = rng.normal(size=1000)
    for f in (logit_rank, probit_rank):
        out = f(v)
        assert np.all(np.diff(out[np.argsort(v)]) >= 0)
        assert abs(out.mean()) < 1e-9  # symmetric around zero for tie-free input


def test_newton_logreg_gradient_vanishes_and_regularisation_shrinks():
    rng = np.random.default_rng(4)
    n, m = 2000, 5
    X = rng.normal(size=(n, m))
    true_w = np.array([1.5, -1.0, 0.5, 0.0, 0.0])
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ true_w - 0.5)))).astype(float)

    reg = 10.0
    w, b = fit_l2_logreg_newton(X, y, reg=reg)
    p = 1 / (1 + np.exp(-(X @ w + b)))
    grad_w = X.T @ (p - y) + reg * w
    assert np.abs(grad_w).max() < 1e-3
    assert abs((p - y).sum()) < 1e-3  # intercept is unpenalised
    assert np.sign(w[0]) == 1 and np.sign(w[1]) == -1

    w_big, _ = fit_l2_logreg_newton(X, y, reg=1e6)
    assert np.abs(w_big).max() < 0.01 * np.abs(w).max()


def test_newton_logreg_per_column_penalty():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(1500, 3))
    y = (rng.random(1500) < 1 / (1 + np.exp(-(X @ np.array([1.0, 1.0, 1.0]))))).astype(float)
    w, _ = fit_l2_logreg_newton(X, y, reg=np.array([1.0, 1.0, 1e5]))
    assert abs(w[2]) < 0.05 < abs(w[0])


def test_apply_zero_zones_parks_masked_rows_at_bottom_preserving_order():
    rng = np.random.default_rng(6)
    scores = rng.normal(size=500)
    mask = np.zeros(500, dtype=bool)
    mask[rng.choice(500, 40, replace=False)] = True
    out = apply_zero_zones(scores, [mask])
    assert out[mask].max() < out[~mask].min()
    # relative order inside each group is unchanged
    assert np.array_equal(np.argsort(out[mask]), np.argsort(scores[mask]))
    assert np.array_equal(np.argsort(out[~mask]), np.argsort(scores[~mask]))


def test_apply_zero_zones_is_noop_without_masks():
    scores = np.random.default_rng(7).normal(size=100)
    assert apply_zero_zones(scores, []) == pytest.approx(fast_rank01(scores))


def _toy_problem(seed=8, n=6000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    signal = rng.normal(size=n) + 1.5 * y
    folds = np.arange(n) % 5
    return y, folds, signal, rng


def test_paired_gate_identical_candidate_has_zero_delta():
    y, folds, s, _ = _toy_problem()
    g = paired_gate_check(y, folds, s, s.copy(), n_boot=20, seed=1)
    assert g["delta_e5"] == 0.0 and g["fold_wins"] == 0
    assert g["boot_p05_e5"] == 0.0


def test_paired_gate_detects_improvement():
    y, folds, s, rng = _toy_problem()
    better = s + 1.0 * y + 0.1 * rng.normal(size=len(y))
    g = paired_gate_check(y, folds, s, better, n_boot=40, seed=1)
    assert g["delta_e5"] > 100 and g["fold_wins"] == 5 and g["boot_p05_e5"] > 0


def test_paired_bootstrap_is_deterministic_for_a_seed():
    y, _, s, rng = _toy_problem(n=2000)
    cand = s + 0.2 * rng.normal(size=len(y))
    a = paired_bootstrap_auc_deltas(y, s, cand, n_boot=10, seed=3)
    b = paired_bootstrap_auc_deltas(y, s, cand, n_boot=10, seed=3)
    c = paired_bootstrap_auc_deltas(y, s, cand, n_boot=10, seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
