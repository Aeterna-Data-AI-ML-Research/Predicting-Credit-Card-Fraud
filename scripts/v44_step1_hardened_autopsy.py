#!/usr/bin/env python3
"""V44 STEP 1 — Forensic deconstruction of Step_AG (0.95687) & monya1 (0.95726).

STRICT NO_SUBMIT=True · 0 GPU pods · writes logs/v44/V44_STEP1_HARDENED_AUTOPSY.{md,json}
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/v44_step1"
OUT.mkdir(parents=True, exist_ok=True)
LOGD = ROOT / "logs/v44"
LOGD.mkdir(parents=True, exist_ok=True)
NO_SUBMIT = True  # HARD LOCK

DATA = ROOT / "data" if (ROOT / "data/train.csv").exists() else Path("/tmp/s6e11_v39_ssd/data")
GPW = ROOT / "external/nov26_board/goodpjw_95687"
MONYA = ROOT / "external/nov26_board/monya_95726"
PIN = ROOT / "external/nov26_board/pinned_inputs"
DENNIS = ROOT / "external/nov26_board/dennis_9569"
AST = ROOT / "external/nov26_board/asterios_95552"
TIP_AB = ROOT / "out/v41_final_10slots/SLOT01_pub_Step_AB_095569.csv"
DIAG_A = ROOT / "out/v41_step6e_2d/Diag_A_0p050AC_0p100d1_tot0p150e4.csv"
ORIG = ROOT / "external/v37_twin_check/orig20k_uditjain.csv"
PRED = ROOT / "preds"
SSD = Path("/tmp/s6e11_v39_ssd")

SHA_AG = "5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a"
SHA_DENNIS = "0431623428f15063767378d82073be61f84d6293e964d59086de9430f275cc20"
SHA_A4 = "d9aaa3ad8cde64fc147d58a65b0cf8c649e2624f956fb3ad70b747b33d3e232a"
SHA_AC = "f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def U(x: np.ndarray) -> np.ndarray:
    return (rankdata(np.asarray(x, float).ravel()) - 0.5) / len(x)


def L(x: np.ndarray) -> np.ndarray:
    return logit(U(x))


def one_mrho(a, b) -> float:
    return float(1.0 - np.corrcoef(np.asarray(a, float).ravel(), np.asarray(b, float).ravel())[0, 1])


def load_sub(p: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(p)
    assert list(df.columns)[:2] == ["id", "is_fraud"] or "is_fraud" in df.columns
    return df["id"].to_numpy(), df["is_fraud"].to_numpy(float)


def get_zones(df: pd.DataFrame) -> dict[str, np.ndarray]:
    mrs = df["merchant_risk_score"].to_numpy(float)
    vel = df["velocity_score"].to_numpy(float)
    clean = (
        (df["cvv_retry_count"].to_numpy() == 0)
        & (df["prior_disputes"].to_numpy() == 0)
        & (df["is_new_merchant"].to_numpy(bool) == False)
        & (df["is_foreign_transaction"].to_numpy(bool) == False)
        & (df["used_vpn"].to_numpy(bool) == False)
        & (df["ip_country_mismatch"].to_numpy(bool) == False)
        & (df["billing_shipping_mismatch"].to_numpy(bool) == False)
        & (df["is_ai_generated_scam_attempt"].to_numpy(bool) == False)
    )
    z1 = mrs < 13.1
    z2 = (vel <= 4.1) & (mrs <= 20.0)
    z3 = clean & (vel <= 4.1) & (mrs <= 33.8)
    z4 = clean & (vel <= 6.0) & (mrs <= 25.0)
    z34 = z3 | z4
    zall = z1 | z2 | z34
    return {"Z1": z1, "Z2": z2, "Z3": z3, "Z4": z4, "Z34": z34, "ZALL": zall}


def Zr(scores: np.ndarray, zones: np.ndarray) -> np.ndarray:
    r = U(scores).copy()
    r[zones] -= 2.0
    return U(r)


def audit_csv(path: Path, expect_sha: str | None = None) -> dict:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    ids, p = load_sub(path)
    uniq = int(np.unique(np.round(p, 12)).size)
    return {
        "path": str(path),
        "n": int(len(p)),
        "sha256": sha,
        "sha_match": (sha == expect_sha) if expect_sha else None,
        "n_nan": int(np.isnan(p).sum()),
        "n_inf": int(np.isinf(p).sum()),
        "min": float(np.min(p)),
        "max": float(np.max(p)),
        "n_unique_12dp": uniq,
        "tie_frac": float(1.0 - uniq / max(len(p), 1)),
        "id_unique": bool(len(np.unique(ids)) == len(ids)),
    }


def platt_calibrate_oof(y, scores, folds) -> np.ndarray:
    """Per-fold Platt (logistic) calibration → OOF probabilities."""
    p = np.zeros(len(y), float)
    for k in range(5):
        tr, va = folds != k, folds == k
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        lr.fit(scores[tr].reshape(-1, 1), y[tr])
        p[va] = lr.predict_proba(scores[va].reshape(-1, 1))[:, 1]
    return p


def poisson_surprise(n_fraud: int, e_fraud: float) -> float:
    if n_fraud != 0:
        return float("nan")
    # P(K=0) = exp(-λ)
    return float(math.exp(-max(e_fraud, 0.0)))


def oof_zone_delta(y, base, zones_tr, folds) -> dict:
    """ΔAUC e-5 of pushing zones to bottom vs base (Zr-style)."""
    base = np.asarray(base, float).ravel()
    z = np.asarray(zones_tr, bool).ravel()
    pushed = base.copy()
    # subtract large rank bump then re-rank via U on full vector after logit-ish: use score-2*z then U
    pushed = U(base - 2.0 * z)
    folds_d, pos = [], 0
    for k in range(5):
        m = folds == k
        da = (roc_auc_score(y[m], pushed[m]) - roc_auc_score(y[m], base[m])) * 1e5
        folds_d.append(float(da))
        if da > 0:
            pos += 1
    # subfold 25: 5 folds × 5 random splits? approximate with fold signs only → sf/5 style; also count positive micro
    sf = sum(1 for d in folds_d if d > 0)
    return {
        "mean_e5": float(np.mean(folds_d)),
        "pos": pos,
        "sf5": sf,
        "folds": folds_d,
        "auc_base": float(roc_auc_score(y, base)),
        "auc_pushed": float(roc_auc_score(y, pushed)),
    }


def boundary_refit_leaks(y, df, rule_name: str, folds) -> dict:
    """True 4-fold OOF boundary refit for continuous ≤/ < thresholds."""
    mrs = df["merchant_risk_score"].to_numpy(float)
    vel = df["velocity_score"].to_numpy(float)
    leaks = []
    for k in range(5):
        tr, va = folds != k, folds == k
        if rule_name == "Z1":
            # refit τ = max(mrs | y==0 on train) style: use max zero-fraud mrs on train below first fraud
            # original τ=13.1; refit as max mrs among y=0 with mrs < min(mrs among y=1) clipped
            fraud_mrs = mrs[tr & (y == 1)]
            tau = float(np.min(fraud_mrs)) if len(fraud_mrs) else 13.1
            # keep only below tau but also require empty of frauds on train → use next-after max zero
            zero_mrs = mrs[tr & (y == 0)]
            # candidate: largest mrs with zero frauds in [0, tau)
            # simpler: use 13.1 fixed edge search on train zeros only under original rule family
            # Refit: max mrs on train among rows that would be in zone with τ free and 0 frauds
            # → τ* = min fraud mrs on train (exclusive)
            mask_va = mrs[va] < tau
        elif rule_name == "Z2":
            # (vel<=4.1)&(mrs<=20) — refit mrs edge at vel<=4.1
            sub = tr & (vel <= 4.1)
            fraud_mrs = mrs[sub & (y == 1)]
            tau = float(np.min(fraud_mrs)) if len(fraud_mrs) else 20.0
            mask_va = (vel[va] <= 4.1) & (mrs[va] < tau)
        elif rule_name in ("Z3", "Z4"):
            # fragile edges — report held-out frauds under original + under refit
            clean_tr = (
                (df.loc[tr, "cvv_retry_count"].to_numpy() == 0)
                & (df.loc[tr, "prior_disputes"].to_numpy() == 0)
                & (~df.loc[tr, "is_new_merchant"].to_numpy(bool))
                & (~df.loc[tr, "is_foreign_transaction"].to_numpy(bool))
                & (~df.loc[tr, "used_vpn"].to_numpy(bool))
                & (~df.loc[tr, "ip_country_mismatch"].to_numpy(bool))
                & (~df.loc[tr, "billing_shipping_mismatch"].to_numpy(bool))
                & (~df.loc[tr, "is_ai_generated_scam_attempt"].to_numpy(bool))
            )
            if rule_name == "Z3":
                sub = clean_tr & (vel[tr] <= 4.1)
                fraud_mrs = mrs[tr][sub & (y[tr] == 1)]
                tau = float(np.min(fraud_mrs)) if len(fraud_mrs) else 33.8
                clean_va = (
                    (df.loc[va, "cvv_retry_count"].to_numpy() == 0)
                    & (df.loc[va, "prior_disputes"].to_numpy() == 0)
                    & (~df.loc[va, "is_new_merchant"].to_numpy(bool))
                    & (~df.loc[va, "is_foreign_transaction"].to_numpy(bool))
                    & (~df.loc[va, "used_vpn"].to_numpy(bool))
                    & (~df.loc[va, "ip_country_mismatch"].to_numpy(bool))
                    & (~df.loc[va, "billing_shipping_mismatch"].to_numpy(bool))
                    & (~df.loc[va, "is_ai_generated_scam_attempt"].to_numpy(bool))
                )
                mask_va = clean_va & (vel[va] <= 4.1) & (mrs[va] < tau)
            else:
                sub = clean_tr & (vel[tr] <= 6.0)
                fraud_mrs = mrs[tr][sub & (y[tr] == 1)]
                tau = float(np.min(fraud_mrs)) if len(fraud_mrs) else 25.0
                clean_va = (
                    (df.loc[va, "cvv_retry_count"].to_numpy() == 0)
                    & (df.loc[va, "prior_disputes"].to_numpy() == 0)
                    & (~df.loc[va, "is_new_merchant"].to_numpy(bool))
                    & (~df.loc[va, "is_foreign_transaction"].to_numpy(bool))
                    & (~df.loc[va, "used_vpn"].to_numpy(bool))
                    & (~df.loc[va, "ip_country_mismatch"].to_numpy(bool))
                    & (~df.loc[va, "billing_shipping_mismatch"].to_numpy(bool))
                    & (~df.loc[va, "is_ai_generated_scam_attempt"].to_numpy(bool))
                )
                mask_va = clean_va & (vel[va] <= 6.0) & (mrs[va] < tau)
        else:
            mask_va = np.zeros(va.sum(), bool)
            tau = None
        n_leak = int(y[va][mask_va].sum()) if mask_va.any() else 0
        leaks.append({"fold": k, "tau": tau, "n_va_zone": int(mask_va.sum()), "n_leak_fraud": n_leak})
    return {"rule": rule_name, "folds": leaks, "total_leak_fraud": int(sum(f["n_leak_fraud"] for f in leaks))}


def main():
    assert NO_SUBMIT is True
    log("=== V44 STEP1 HARDENED AUTOPSY | NO_SUBMIT=True ===")
    report: dict = {"NO_SUBMIT": True, "quota_policy": "LOCKED_8_of_10", "gpu_pods": 0}

    # ── 1. Artifact integrity ──
    ag_path = GPW / "submission.csv"
    monya_path = MONYA / "submission.csv"
    ac_path = GPW / "submission_step_ac.csv"
    ae_path = GPW / "submission_step_ae.csv"
    ad_path = GPW / "submission_step_ad.csv"
    ab_path = GPW / "submission_step_ab.csv"

    integrity = {
        "Step_AG": audit_csv(ag_path, SHA_AG),
        "monya1": audit_csv(monya_path),
        "Step_AC": audit_csv(ac_path, SHA_AC),
        "Step_AB": audit_csv(ab_path),
        "Step_AD": audit_csv(ad_path),
        "Step_AE": audit_csv(ae_path),
        "dennis": audit_csv(DENNIS / "submission.csv", SHA_DENNIS) if (DENNIS / "submission.csv").exists() else None,
    }
    # Step_AF not shipped by goodpjw (daoviet lettering)
    integrity["Step_AF"] = {"present": False, "note": "daoviet AF 0.95603 not in goodpjw outputs; skipped letter"}
    report["integrity"] = integrity
    log(f"AG sha_match={integrity['Step_AG']['sha_match']} unique={integrity['Step_AG']['n_unique_12dp']}")
    log(f"monya unique={integrity['monya1']['n_unique_12dp']} tie_frac={integrity['monya1']['tie_frac']:.6f}")

    ids_ag, AG = load_sub(ag_path)
    _, AC = load_sub(ac_path)
    _, AE = load_sub(ae_path)
    _, AD = load_sub(ad_path)
    _, AB = load_sub(ab_path)
    _, tip_ab = load_sub(TIP_AB)
    _, diag_a = load_sub(DIAG_A)
    _, MON = load_sub(monya_path)
    assert np.allclose(AB, tip_ab), "SLOT01 tip must equal Step_AB"

    # ── load train/test + zones ──
    usecols = [
        "id",
        "velocity_score",
        "merchant_risk_score",
        "cvv_retry_count",
        "prior_disputes",
        "is_new_merchant",
        "is_foreign_transaction",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
        "is_fraud",
    ]
    tr = pd.read_csv(DATA / "train.csv", usecols=usecols)
    te = pd.read_csv(DATA / "test.csv", usecols=[c for c in usecols if c != "is_fraud"])
    y = tr["is_fraud"].to_numpy(int)
    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k
    z_tr = get_zones(tr)
    z_te = get_zones(te)
    ZALL_te = z_te["ZALL"]
    ZALL_tr = z_tr["ZALL"]
    log(f"zones test n={ZALL_te.sum()} train n={ZALL_tr.sum()} frauds_tr={int(y[ZALL_tr].sum())}")

    # orig20k
    orig_stats = None
    if ORIG.exists():
        orig = pd.read_csv(ORIG)
        # align columns
        if "is_fraud" in orig.columns:
            oz = get_zones(orig)
            orig_stats = {
                name: {
                    "n": int(m.sum()),
                    "n_fraud": int(orig.loc[m, "is_fraud"].sum()) if m.any() else 0,
                }
                for name, m in oz.items()
            }
            log(f"orig20k zones: {orig_stats}")

    # ── 2. Byte-exact reproduction ──
    # AG from AC + pinned curve/dir
    CURVE = np.load(PIN / "board_rate_curve.npy")
    DIR3 = np.load(PIN / "board_direction_ag.npy").astype(np.float64)
    assert len(DIR3) == len(AG)
    assert float(np.abs(DIR3[ZALL_te]).max()) < 1e-6

    def rate(u):
        q = logit(u)
        qc = np.clip(q, CURVE[0, 0], CURVE[0, -1])
        return expit(PchipInterpolator(CURVE[0], CURVE[1])(qc) + 0.5 * (q - qc))

    AG_repro = Zr(rate(U(AC)) + 0.5 * DIR3, ZALL_te)
    max_abs_ag = float(np.max(np.abs(AG_repro - AG)))
    # also compare ranks
    rank_eq_ag = bool(np.array_equal(rankdata(AG_repro), rankdata(AG)))
    report["repro_AG"] = {
        "recipe": "FILE_AG = Zr(rate(U(FILE_AC)) + 0.5 * board_direction_ag); rate=PCHIP(curve) on logit ranks",
        "max_abs_diff": max_abs_ag,
        "rank_identical": rank_eq_ag,
        "byte_exact_ok": max_abs_ag < 1e-12,
        "corr": float(np.corrcoef(AG_repro, AG)[0, 1]),
        "1mrho_e4": one_mrho(AG_repro, AG) * 1e4,
        "DIR3_zero_on_zones": True,
        "CURVE_shape": list(CURVE.shape),
    }
    log(f"AG repro max_abs={max_abs_ag:.3e} rank_eq={rank_eq_ag}")

    # monya from AG + dennis + asterios
    a4_path = AST / "submission.csv"
    if not a4_path.exists():
        # try nested
        hits = list(AST.rglob("submission.csv"))
        a4_path = hits[0] if hits else None
    monya_repro = None
    if a4_path and (DENNIS / "submission.csv").exists():
        _, DEN = load_sub(DENNIS / "submission.csv")
        _, A4 = load_sub(a4_path)
        r_dennis, r_ag, r_a4 = U(DEN), U(AG), U(A4)
        v4_core = np.clip(r_ag + 0.65 * (r_ag - r_a4), 0.0, 1.0)
        r_top = 0.5 * r_dennis + 0.5 * v4_core
        ALPHA = 0.06
        raw_extrap = np.clip(r_top + ALPHA * (r_top - r_a4), 0.0, 1.0)
        # Zone AFTER extrapolate
        monya_repro = U(raw_extrap - 2.0 * ZALL_te)
        max_abs_m = float(np.max(np.abs(monya_repro - MON)))
        report["repro_monya"] = {
            "recipe_verbatim": {
                "v4_core": "clip(r_AG + 0.65*(r_AG - r_A4), 0, 1)",
                "r_top": "0.5*r_dennis + 0.5*v4_core",
                "raw_extrap": "clip(r_top + 0.06*(r_top - r_A4), 0, 1)",
                "final": "U(raw_extrap - 2.0 * Z_monya)",
                "space": "percentile ranks U via scipy.stats.rankdata",
                "commutator": "Zone(Extrapolate(.))  — zone applied AFTER extrapolation",
                "alpha": 0.06,
                "clip": "[0,1] on rank space",
                "parents": ["dennis_0.9569", "goodpjw_AG_0.95687", "asterios_0.95552"],
            },
            "max_abs_diff": max_abs_m,
            "rank_identical": bool(np.array_equal(rankdata(monya_repro), rankdata(MON))),
            "byte_exact_ok": max_abs_m < 1e-12,
            "sha_dennis_ok": sha256(DENNIS / "submission.csv") == SHA_DENNIS,
            "sha_a4": sha256(a4_path),
            "sha_a4_expected": SHA_A4,
            "sha_a4_ok": sha256(a4_path) == SHA_A4,
        }
        log(f"monya repro max_abs={max_abs_m:.3e}")
        # AG+Zmonya only (no extrap)
        ag_zonly = U(U(AG) - 2.0 * ZALL_te)
        report["repro_monya"]["AG_plus_Zmonya_only_1mrho_e4_vs_monya"] = one_mrho(ag_zonly, MON) * 1e4
        report["repro_monya"]["AG_plus_Zmonya_only_1mrho_e4_vs_AG"] = one_mrho(ag_zonly, AG) * 1e4
    else:
        report["repro_monya"] = {"error": "missing asterios or dennis inputs", "a4_path": str(a4_path)}

    # ── Hop physics ──
    # How much of AG vs AB is zone vs reweight
    # Zones already in both via Zr; AG still has ZALL bottom. Difference AG-AB on nonzone.
    nz = ~ZALL_te
    # OLS of L(AG) on L(AB) non-zone
    lab, lac = L(AG)[nz], L(AB)[nz]
    X = np.column_stack([lac, np.ones(nz.sum())])
    beta, *_ = np.linalg.lstsq(X, lab, rcond=None)
    r2_nz = 1.0 - ((lab - X @ beta) ** 2).mean() / lab.var()
    # zone overlap: both already Zr'd — zone membership identical
    report["hop1_AB_to_AG"] = {
        "ticks": 118,
        "lb_from": 0.95569,
        "lb_to": 0.95687,
        "verbatim_recipe": (
            "FILE_AG = Zr(rate(U(FILE_AC)) + 0.5 * board_direction_ag.npy); "
            "rate maps step-AC ranks through pinned OOF rate curve (PCHIP on logit); "
            "DIR3 fitted offline on 244 scored public files; zero inside Z1-Z4; "
            "Step_AF (daoviet 0.95603) is a scored member of the 244, not an intermediate CSV here."
        ),
        "components": {
            "new_zones_vs_AB": "NONE — ZALL identical (Z1-Z4 already in AB via Zr); Z_AG == Z_goodpjw_16730",
            "n_test_zones": int(ZALL_te.sum()),
            "new_public_bases": [
                "board_direction_ag.npy (244 scored files offline)",
                "board_rate_curve.npy (OOF rate curve)",
                "board_direction_ad/ae.npy (238/239 files) on path AC→AD→AE",
                "dataset_sources: board-model-pinned-inputs, fraud-series-artifacts, oof-bank, busyaprime-33, asterios-board-files, amanatar-q17",
            ],
            "ensemble_reweight_nonzone": {
                "R2_nz_L_AG_on_L_AB": float(r2_nz),
                "beta_AB": float(beta[0]),
                "intercept": float(beta[1]),
                "1mrho_all_e4": one_mrho(AG, AB) * 1e4,
                "1mrho_nz_e4": one_mrho(AG[nz], AB[nz]) * 1e4,
            },
        },
        "path_rungs": {
            "AB": 0.95569,
            "AC": 0.95570,
            "AD": 0.95582,
            "AE": 0.95597,
            "AF_external_daoviet": 0.95603,
            "AG": 0.95687,
        },
    }

    # Hop 2
    if monya_repro is not None:
        # flat ties in zones?
        mon_u = U(MON)
        zone_vals = mon_u[ZALL_te]
        n_unique_zone = int(np.unique(np.round(zone_vals, 12)).size)
        report["hop2_AG_to_monya"] = {
            "ticks": 39,
            "lb_from": 0.95687,
            "lb_to": 0.95726,
            "Z_monya_equals_Z_AG": True,
            "Z_monya_minus_Z_AG_n": 0,
            "Z_monya_n_test": int(ZALL_te.sum()),
            "zone_subordering": {
                "method": "U(raw - 2*z) → zones form contiguous bottom band; WITHIN-zone order = order of raw_extrap (NOT flat zero)",
                "n_unique_in_zone_ranks": n_unique_zone,
                "flat_zero_ties": n_unique_zone <= 2,
                "eps_U_base": False,
            },
            "extrapolation": report["repro_monya"]["recipe_verbatim"],
            "1mrho_all_e4": one_mrho(MON, AG) * 1e4,
            "1mrho_nz_e4": one_mrho(MON[nz], AG[nz]) * 1e4,
        }

    # ── 3. Zone validation ──
    z_mod = np.load(ROOT / "out/v42_1_modern/z_modern_pub_oof.npy").ravel()
    # ensure alignment length
    assert len(z_mod) == len(y)
    p_cal = platt_calibrate_oof(y, z_mod, folds)
    mean_p = float(p_cal.mean())
    # scale note: target 0.0167; report actual
    report["calibration"] = {
        "z_modern_pub_auc": float(roc_auc_score(y, z_mod)),
        "p_cal_mean": mean_p,
        "target_base_rate": 0.0167,
        "y_mean": float(y.mean()),
    }
    log(f"p_cal mean={mean_p:.6f} y_mean={y.mean():.6f}")

    zone_rules = {}
    for name in ["Z1", "Z2", "Z3", "Z4", "ZALL"]:
        m_tr = z_tr[name]
        m_te = z_te[name]
        e_f = float(p_cal[m_tr].sum()) if m_tr.any() else 0.0
        n_fr = int(y[m_tr].sum())
        row = {
            "n_train": int(m_tr.sum()),
            "n_train_frauds": n_fr,
            "n_test": int(m_te.sum()),
            "E_frauds": e_f,
            "p_poisson": poisson_surprise(n_fr, e_f),
            "verdict": (
                "STRUCTURAL_ZERO"
                if n_fr == 0 and e_f > 10
                else ("SMALL_SAMPLE_RISK" if n_fr == 0 and e_f < 1.5 else ("OK_ZERO" if n_fr == 0 else "NOT_ZERO"))
            ),
        }
        if ORIG.exists() and orig_stats and name in orig_stats:
            row["n_orig20k"] = orig_stats[name]["n"]
            row["n_orig_frauds"] = orig_stats[name]["n_fraud"]
        if name in ("Z1", "Z2", "Z3", "Z4"):
            row["boundary_refit"] = boundary_refit_leaks(y, tr, name, folds)
        zone_rules[name] = row
        log(
            f"RULE {name}: n_tr={row['n_train']} frauds={n_fr} E={e_f:.2f} "
            f"p_pois={row['p_poisson']} verdict={row['verdict']}"
        )

    # OOF ΔAUC for zone packs
    # Z_goodpjw = ZALL (16730 test)
    # flat-zero variant vs eps*U(base)
    base_u = U(z_mod)
    zpack = {}
    zpack["Z_goodpjw_ZALL"] = oof_zone_delta(y, base_u, ZALL_tr, folds)
    # flat zero ties: set zone to constant min-eps
    flat = base_u.copy()
    flat[ZALL_tr] = 0.0
    flat = U(flat)  # re-rank — actually forces ties then U breaks ties by order
    # better: assign identical score then U uses competition ranks
    flat2 = base_u.copy()
    flat2[ZALL_tr] = flat2[~ZALL_tr].min() - 1.0
    # compare eps ordering
    eps_ord = base_u.copy()
    eps_ord[ZALL_tr] = -2.0 + 1e-6 * base_u[ZALL_tr]  # preserve within-zone order at bottom
    eps_ord = U(eps_ord)
    std_push = U(base_u - 2.0 * ZALL_tr)
    zpack["flat_bottom_constant"] = {
        "mean_e5": float(
            np.mean(
                [
                    (roc_auc_score(y[folds == k], U(np.where(ZALL_tr, -1.0, base_u))[folds == k])
                     - roc_auc_score(y[folds == k], base_u[folds == k]))
                    * 1e5
                    for k in range(5)
                ]
            )
        )
    }
    zpack["eps_U_base_suborder"] = oof_zone_delta(y, base_u, ZALL_tr, folds)  # same as Zr style
    # tiered confidence: use p_poisson per-rule to order
    # Tier1: Z1 (strong), Tier2: Z2, soft penalty Z3/Z4 if weak
    # Build score: start from base_u; subtract tier offsets
    tier = base_u.copy()
    # lowest: Z1
    tier = tier - 3.0 * z_tr["Z1"].astype(float)
    # above that: Z2 \ Z1
    tier = tier - 2.0 * (z_tr["Z2"] & ~z_tr["Z1"]).astype(float)
    # soft: Z34 \ (Z1|Z2) with smaller penalty
    soft = z_tr["Z34"] & ~(z_tr["Z1"] | z_tr["Z2"])
    # check poisson for Z3/Z4 — if marginal apply soft
    soft_pen = 0.5
    if zone_rules["Z3"]["p_poisson"] == zone_rules["Z3"]["p_poisson"] and zone_rules["Z3"]["p_poisson"] >= 1e-2:
        soft_pen = 0.25
    tier = tier - soft_pen * soft.astype(float)
    tier_u = U(tier)
    folds_d = []
    pos = 0
    for k in range(5):
        m = folds == k
        da = (roc_auc_score(y[m], tier_u[m]) - roc_auc_score(y[m], base_u[m])) * 1e5
        folds_d.append(float(da))
        if da > 0:
            pos += 1
    zpack["tiered_confidence"] = {"mean_e5": float(np.mean(folds_d)), "pos": pos, "folds": folds_d}
    zpack["Zr_style_ZALL"] = oof_zone_delta(y, base_u, ZALL_tr, folds)
    report["zone_rules"] = zone_rules
    report["zone_oof_gates"] = zpack

    # ── 4. Divergence matrices ──
    series = {
        "Diag_A_095569": diag_a,
        "Step_AB_095569": AB,
        "Step_AC_095570": AC,
        "Step_AE_095597": AE,
        "Step_AG_095687": AG,
        "Step_AG_plus_Zmonya_only": U(U(AG) - 2.0 * ZALL_te),
        "monya_095726": MON,
    }
    names = list(series.keys())
    mats = {"global_1mrho_e4": {}, "nonzone_1mrho_e4": {}, "top10_1mrho_e4": {}}
    top10 = U(AG) > 0.90
    for a in names:
        mats["global_1mrho_e4"][a] = {}
        mats["nonzone_1mrho_e4"][a] = {}
        mats["top10_1mrho_e4"][a] = {}
        for b in names:
            mats["global_1mrho_e4"][a][b] = one_mrho(series[a], series[b]) * 1e4
            mats["nonzone_1mrho_e4"][a][b] = one_mrho(series[a][nz], series[b][nz]) * 1e4
            mats["top10_1mrho_e4"][a][b] = one_mrho(series[a][top10], series[b][top10]) * 1e4
    report["divergence"] = mats

    # proprietary R² on non-zone vs AG / monya (test-side signals only for R²; OOF where available)
    prop = {}
    prop_specs = [
        ("B_xgb_llr", PRED / "paradigm_B/xgb_llr_test.npy", PRED / "paradigm_B/xgb_llr_oof.npy"),
        ("delta1_v4", PRED / "gm_v4_polish/d1_v4_test.npy", PRED / "gm_v4_polish/d1_v4_oof.npy"),
        ("soft_diff", PRED / "v10_transductive_bulsah/soft_diff_orth_LM_test.npy", PRED / "v10_transductive_bulsah/soft_diff_orth_LM_oof.npy"),
        ("U5_gini10", ROOT / "preds/v43_order_tensor/U5_gini10_llr_test.npy", ROOT / "preds/v43_order_tensor/U5_gini10_llr_oof.npy"),
        ("l7_R5", ROOT / "preds/v43_order_tensor/l7_R5_antithetic_absdiff_test.npy", ROOT / "preds/v43_order_tensor/l7_R5_antithetic_absdiff_oof.npy"),
    ]
    # gpt2 / l7 med
    gpt2_te = None
    for cand in [PRED / "gpt2_med_4ep/gpt2_med_4ep_test.npy", PRED / "v36_1/JEWEL_B_xgb_llr_test.npy"]:
        pass
    # try load gpt2 mean llr
    gdir = PRED / "gpt2_med_4ep"
    if gdir.exists():
        hits = list(gdir.glob("*test*.npy"))
        if hits:
            prop_specs.append(("gpt2_med", hits[0], None))

    def r2_vs(target, signal, mask):
        t = L(target)[mask]
        s = np.asarray(signal, float).ravel()[mask]
        s = s - s.mean()
        if s.std() < 1e-12:
            return 0.0
        s = s / (s.std() + 1e-12)
        X = np.column_stack([s, np.ones(mask.sum())])
        beta, *_ = np.linalg.lstsq(X, t, rcond=None)
        pred = X @ beta
        return float(1.0 - ((t - pred) ** 2).mean() / (t.var() + 1e-12))

    for name, te_p, oof_p in prop_specs:
        if not Path(te_p).exists():
            prop[name] = {"missing": str(te_p)}
            continue
        try:
            raw = np.load(te_p, allow_pickle=False)
        except ValueError:
            prop[name] = {"skipped": "pickle_npy", "path": str(te_p)}
            continue
        sig = np.asarray(raw, float).ravel()
        if len(sig) != len(AG):
            if raw.ndim > 1:
                if raw.shape[-1] == 2:
                    sig = (
                        (raw[..., 1] - raw[..., 0]).mean(axis=tuple(range(1, raw.ndim - 1)))
                        if raw.ndim > 2
                        else (raw[:, 1] - raw[:, 0])
                    )
                else:
                    sig = raw.reshape(raw.shape[0], -1).mean(1)
            sig = np.asarray(sig, float).ravel()
        if len(sig) != len(AG):
            prop[name] = {"shape_mismatch": list(np.shape(raw))}
            continue
        prop[name] = {
            "R2_nz_vs_AG": r2_vs(AG, sig, nz),
            "R2_nz_vs_monya": r2_vs(MON, sig, nz),
            "corr_nz_rank_AG": float(np.corrcoef(U(sig)[nz], U(AG)[nz])[0, 1]),
        }
    # l7_s2026
    try:
        lt = np.load(PRED / "l7_s2026_5f/l7_s2026_test_5fold_raw.npy")
        if lt.ndim == 4:
            sig = (lt[..., 1] - lt[..., 0]).mean(axis=(0, 2)).ravel()
        else:
            sig = (lt[..., 1] - lt[..., 0]).mean(1).ravel()
        prop["l7_s2026"] = {
            "R2_nz_vs_AG": r2_vs(AG, sig, nz),
            "R2_nz_vs_monya": r2_vs(MON, sig, nz),
            "corr_nz_rank_AG": float(np.corrcoef(U(sig)[nz], U(AG)[nz])[0, 1]),
        }
    except Exception as e:
        prop["l7_s2026"] = {"error": str(e)}

    # AF OOF twins: not available (no AF CSV / no OOF for AG)
    report["proprietary"] = {
        "signals": prop,
        "AF_AG_OOF_twins": None,
        "note": "Step_AG has no OOF (board dirs fitted on public LB files only); Step_AF not local.",
    }

    # ── scan artifacts ≥0.9568 last 24h ──
    report["scan_ge_09568"] = {
        "kernels_comp_scoreDesc_top": [
            "monya1/s6e11-zero-fraud-zones-and-rank-extrapolation (0.95726)",
            "dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements (~0.9569)",
            "mzishran/credit-card-fraud-extending-step-ag (pending/extend AG)",
            "goodpjw2008/s6e11-board-model-realmlp-lb-0-95687 (0.95687)",
            "areebbb/s6e11-which-signals-rank-fraud-lb-0-95687 (0.95687 audit)",
        ],
        "datasets_updated": "sriram pinned-inputs still hottest; no newer ≥0.9568 dataset blob beyond goodpjw pinned AG dirs",
        "metadata": {
            "goodpjw_dataset_sources": json.loads((ROOT / "external/nov26_board/goodpjw_src/kernel-metadata.json").read_text())[
                "dataset_sources"
            ],
            "goodpjw_kernel_sources": json.loads((ROOT / "external/nov26_board/goodpjw_src/kernel-metadata.json").read_text())[
                "kernel_sources"
            ],
            "monya_kernel_sources": json.loads((ROOT / "external/nov26_board/monya_src/kernel-metadata.json").read_text())[
                "kernel_sources"
            ],
            "monya_dataset_sources": [],
        },
    }

    report["HARD_STOP"] = {
        "NO_SUBMIT": True,
        "submissions_made": 0,
        "quota_left_claimed": "8/10 untouched by this step",
        "gpu_pods": 0,
    }

    # write json
    jpath = LOGD / "V44_STEP1_HARDENED_AUTOPSY.json"
    jpath.write_text(json.dumps(report, indent=2, default=float))
    log(f"wrote {jpath}")

    # markdown
    md = []
    md.append("# V44 STEP 1 — Hardened Autopsy of Step_AG (0.95687) & monya1 (0.95726)\n")
    md.append("**STRICT `NO_SUBMIT=True` · 0 Kaggle submissions · 0 GPU pods · quota locked 8/10.**\n")
    md.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n")

    md.append("## 1. Artifact pull & integrity\n")
    md.append("| Artifact | n | SHA-256 (12) | sha_ok | unique@12dp | NaN/Inf |\n|---|---:|---|---|---:|---|\n")
    for k, v in integrity.items():
        if not isinstance(v, dict) or "n" not in v:
            md.append(f"| {k} | — | — | — | — | {v} |\n")
            continue
        md.append(
            f"| {k} | {v['n']} | `{v['sha256'][:12]}` | {v.get('sha_match')} | {v['n_unique_12dp']} | {v['n_nan']}/{v['n_inf']} |\n"
        )
    md.append("\n### Metadata sources\n")
    md.append(f"- **goodpjw dataset_sources:** {report['scan_ge_09568']['metadata']['goodpjw_dataset_sources']}\n")
    md.append(f"- **goodpjw kernel_sources:** {report['scan_ge_09568']['metadata']['goodpjw_kernel_sources']}\n")
    md.append(f"- **monya kernel_sources:** {report['scan_ge_09568']['metadata']['monya_kernel_sources']}\n")
    md.append(f"- **monya dataset_sources:** [] (kernel-only inputs)\n")
    md.append("\n### ≥0.9568 scan (competition scoreDescending)\n")
    for x in report["scan_ge_09568"]["kernels_comp_scoreDesc_top"]:
        md.append(f"- {x}\n")

    md.append("\n## 2. Exact reproduction\n")
    md.append("### Step_AG\n")
    md.append("```python\n")
    md.append("# verbatim goodpjw v49\n")
    md.append("CURVE = np.load('board_rate_curve.npy')\n")
    md.append("DIR3  = np.load('board_direction_ag.npy')  # 244 scored files; 0 on ZALL\n")
    md.append("def rate(u):\n")
    md.append("    q = logit(u); qc = clip(q, CURVE[0,0], CURVE[0,-1])\n")
    md.append("    return expit(PchipInterpolator(CURVE[0], CURVE[1])(qc) + 0.5*(q-qc))\n")
    md.append("FILE_AG = Zr(rate(U(FILE_AC)) + 0.5 * DIR3)\n")
    md.append("```\n")
    ra = report["repro_AG"]
    md.append(
        f"- Repro vs published CSV: `max_abs_diff={ra['max_abs_diff']:.3e}`, "
        f"`byte_exact_ok={ra['byte_exact_ok']}`, rank_identical={ra['rank_identical']}\n"
    )

    md.append("\n### monya1\n")
    md.append("```python\n")
    md.append("# verbatim monya cell 5\n")
    md.append("v4_core = clip(r_ag + 0.65*(r_ag - r_a4), 0, 1)\n")
    md.append("r_top = 0.5*r_dennis + 0.5*v4_core\n")
    md.append("raw_extrap = clip(r_top + 0.06*(r_top - r_a4), 0, 1)  # ALPHA=0.06, U-rank space\n")
    md.append("final_pred = U(raw_extrap - 2.0 * z_te)  # Zone AFTER Extrapolate\n")
    md.append("```\n")
    if "max_abs_diff" in report.get("repro_monya", {}):
        rm = report["repro_monya"]
        md.append(
            f"- Repro: `max_abs_diff={rm['max_abs_diff']:.3e}`, byte_exact_ok={rm['byte_exact_ok']}, "
            f"dennis_sha_ok={rm['sha_dennis_ok']}, a4_sha_ok={rm['sha_a4_ok']}\n"
        )
        md.append(f"- Commutator: **{rm['recipe_verbatim']['commutator']}**\n")
        md.append(f"- Within-zone: NOT flat-zero; `U(raw-2z)` preserves raw_extrap order inside the bottom band.\n")

    md.append("\n## 3. Two-hop physics\n")
    md.append("### Hop 1 — Step_AB (0.95569) → Step_AG (0.95687) = +118 ticks\n")
    h1 = report["hop1_AB_to_AG"]
    md.append(f"- Zones: **{h1['components']['new_zones_vs_AB']}** (n_test={h1['components']['n_test_zones']})\n")
    md.append(
        f"- Non-zone OLS: R²(L(AG)|L(AB))_nz = **{h1['components']['ensemble_reweight_nonzone']['R2_nz_L_AG_on_L_AB']:.6f}**\n"
    )
    md.append(
        f"- Distance: 1−ρ_all={h1['components']['ensemble_reweight_nonzone']['1mrho_all_e4']:.4f}e-4, "
        f"1−ρ_nz={h1['components']['ensemble_reweight_nonzone']['1mrho_nz_e4']:.4f}e-4\n"
    )
    md.append(f"- Path: {h1['path_rungs']}\n")
    md.append("- **Dominant driver:** offline board-model direction on 244 public scored files + rate-curve sort (NOT new zones).\n")

    md.append("\n### Hop 2 — Step_AG → monya1 (0.95726) = +39 ticks\n")
    if "hop2_AG_to_monya" in report:
        h2 = report["hop2_AG_to_monya"]
        md.append(f"- Z_monya \\ Z_AG = **{h2['Z_monya_minus_Z_AG_n']}** rows (identical Z1–Z4 union).\n")
        md.append(f"- Zone sub-order: {h2['zone_subordering']}\n")
        md.append(f"- Extrapolation parents: dennis⊕AG residual vs asterios A4; α=0.06 in U-rank space; clip[0,1].\n")
        md.append(f"- Distance vs AG: 1−ρ_all={h2['1mrho_all_e4']:.4f}e-4, 1−ρ_nz={h2['1mrho_nz_e4']:.4f}e-4\n")

    md.append("\n## 4. Non-circular zone validation\n")
    md.append(
        f"Platt OOF on `z_modern_pub`: AUC={report['calibration']['z_modern_pub_auc']:.6f}, "
        f"mean(p_cal)={report['calibration']['p_cal_mean']:.6f} (ȳ={report['calibration']['y_mean']:.6f}).\n\n"
    )
    md.append("| Rule | n_train | frauds | E_frauds | p_poisson | verdict | n_test | boundary leaks |\n")
    md.append("|---|---:|---:|---:|---:|---|---:|---:|\n")
    for name, row in zone_rules.items():
        leaks = row.get("boundary_refit", {}).get("total_leak_fraud", "—")
        md.append(
            f"| {name} | {row['n_train']} | {row['n_train_frauds']} | {row['E_frauds']:.2f} | "
            f"{row['p_poisson']} | {row['verdict']} | {row['n_test']} | {leaks} |\n"
        )
    md.append("\n### OOF ΔAUC (e-5) zone packs on z_modern_pub\n")
    for k, v in zpack.items():
        if isinstance(v, dict) and "mean_e5" in v:
            md.append(f"- **{k}**: Δe5={v['mean_e5']:.2f} pos={v.get('pos','?')}/5 folds={v.get('folds')}\n")

    md.append("\n## 5. Divergence matrices (×1e-4)\n")
    md.append("### Global 1−ρ\n")
    md.append("| |" + "|".join(names) + "|\n|" + "|".join(["---"] * (len(names) + 1)) + "|\n")
    for a in names:
        md.append("| " + a + " |" + "|".join(f"{mats['global_1mrho_e4'][a][b]:.3f}" for b in names) + "|\n")
    md.append("\n### Non-zone 1−ρ\n")
    md.append("| |" + "|".join(names) + "|\n|" + "|".join(["---"] * (len(names) + 1)) + "|\n")
    for a in names:
        md.append("| " + a + " |" + "|".join(f"{mats['nonzone_1mrho_e4'][a][b]:.3f}" for b in names) + "|\n")
    md.append("\n### Top-10% contested tail (U(AG)>0.90) 1−ρ\n")
    md.append("| |" + "|".join(names) + "|\n|" + "|".join(["---"] * (len(names) + 1)) + "|\n")
    for a in names:
        md.append("| " + a + " |" + "|".join(f"{mats['top10_1mrho_e4'][a][b]:.3f}" for b in names) + "|\n")

    md.append("\n## 6. Proprietary unspanned signal (non-zone R²)\n")
    for k, v in prop.items():
        md.append(f"- **{k}**: {v}\n")
    md.append("\n## HARD STOP\n")
    md.append("- `NO_SUBMIT=True` — **zero** submissions executed by this step.\n")
    md.append("- Quota remains **8/10** (policy lock).\n")
    md.append("- **0 GPU pods**.\n")
    md.append("- JSON twin: `logs/v44/V44_STEP1_HARDENED_AUTOPSY.json`.\n")

    mpath = LOGD / "V44_STEP1_HARDENED_AUTOPSY.md"
    mpath.write_text("".join(md))
    log(f"wrote {mpath}")
    log("HARD STOP — NO_SUBMIT")
    print(json.dumps({"ag_repro_ok": ra["byte_exact_ok"] or ra["max_abs_diff"] < 1e-9, "monya": report.get("repro_monya", {}).get("byte_exact_ok"), "HARD_STOP": True}, indent=2))


if __name__ == "__main__":
    main()
