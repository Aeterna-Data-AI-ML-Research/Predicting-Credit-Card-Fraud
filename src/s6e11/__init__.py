"""Pure-NumPy tools for the Kaggle Playground S6E11 (credit-card fraud, ROC-AUC) stacking pipeline."""

from .engine import (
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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "apply_zero_zones",
    "fast_auc",
    "fast_rank01",
    "fit_l2_logreg_newton",
    "logit_rank",
    "norm_ppf",
    "paired_bootstrap_auc_deltas",
    "paired_gate_check",
    "probit_rank",
]
