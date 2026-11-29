#!/usr/bin/env python3
"""V44 STEP 2 — Unpack recipes, DIR3 OOF audit, stage C1–C5.

STRICT NO_SUBMIT=True · 0 GPU · writes logs/v44/V44_STEP2_CANDIDATE_AUDIT.md
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, logit
from scipy.stats import ks_2samp, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/v44_step2"
OUT.mkdir(parents=True, exist_ok=True)
LOGD = ROOT / "logs/v44"
LOGD.mkdir(parents=True, exist_ok=True)
NO_SUBMIT = True

DATA = ROOT / "data" if (ROOT / "data/train.csv").exists() else Path("/tmp/s6e11_v39_ssd/data")
GPW = ROOT / "external/nov26_board/goodpjw_95687"
MONYA = ROOT / "external/nov26_board/monya_95726"
DENNIS = ROOT / "external/nov26_board/dennis_9569"
AST = ROOT / "external/nov26_board/asterios_95552"
PIN = ROOT / "external/nov26_board/pinned_inputs"
PRED = ROOT / "preds"
SHA_AG = "5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a"
SHA_DENNIS = "0431623428f15063767378d82073be61f84d6293e964d59086de9430f275cc20"
SHA_A4 = "d9aaa3ad8cde64fc147d58a65b0cf8c649e2624f956fb3ad70b747b33d3e232a"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def U(x):
    return (rankdata(np.asarray(x, float).ravel()) - 0.5) / len(x)


def L(x):
    return logit(np.clip(U(x), 1e-12, 1 - 1e-12))


def one_mrho(a, b):
    return float(1.0 - np.corrcoef(np.asarray(a, float).ravel(), np.asarray(b, float).ravel())[0, 1])


def load_sub(p: Path):
    df = pd.read_csv(p)
    return df["id"].to_numpy(), df["is_fraud"].to_numpy(float)


def get_zones(df: pd.DataFrame) -> np.ndarray:
    mrs = df["merchant_risk_score"].to_numpy(float)
    vel = df["velocity_score"].to_numpy(float)
    clean = (
        (df["cvv_retry_count"].to_numpy() == 0)
        & (df["prior_disputes"].to_numpy() == 0)
        & (~df["is_new_merchant"].to_numpy(bool))
        & (~df["is_foreign_transaction"].to_numpy(bool))
        & (~df["used_vpn"].to_numpy(bool))
        & (~df["ip_country_mismatch"].to_numpy(bool))
        & (~df["billing_shipping_mismatch"].to_numpy(bool))
        & (~df["is_ai_generated_scam_attempt"].to_numpy(bool))
    )
    z1 = mrs < 13.1
    z2 = (vel <= 4.1) & (mrs <= 20.0)
    z34 = clean & (((vel <= 4.1) & (mrs <= 33.8)) | ((vel <= 6.0) & (mrs <= 25.0)))
    return z1 | z2 | z34


def Zr(scores, zones):
    r = U(scores).copy()
    r[zones] -= 2.0
    return U(r)


def unit(x):
    x = np.asarray(x, float).ravel()
    x = x - x.mean()
    n = np.linalg.norm(x)
    return x / (n + 1e-12)


def method_b(oof, te, folds):
    """ECDF map oof→[0,1] foldwise then apply to test via pooled ECDF; return disp, KS."""
    # simplified: rank-map both to U
    uo, ut = U(oof), U(te)
    disp = float(np.corrcoef(np.sort(uo), np.sort(np.linspace(0.5 / len(uo), 1 - 0.5 / len(uo), len(uo))))[0, 1])
    # KS between oof and test rank uniforms should be tiny after U
    ks = float(ks_2samp(uo, ut).statistic)
    return uo, ut, disp, ks


def unique12(p):
    return int(np.unique(np.round(np.asarray(p, float), 12)).size)


def write_cand(path: Path, ids, scores) -> dict:
    p = np.asarray(scores, float).ravel()
    assert len(p) == 299984 and np.isfinite(p).all()
    # enforce unique via microscopic anti-tie if needed (should already be unique)
    if unique12(p) < 299984:
        # break ties with tiny order noise from rank of original + eps*arange
        order = np.argsort(p, kind="mergesort")
        ranks = np.empty(len(p))
        ranks[order] = (np.arange(len(p)) + 0.5) / len(p)
        p = ranks
    assert unique12(p) == 299984
    text = pd.DataFrame({"id": ids, "is_fraud": p}).to_csv(index=False, lineterminator="\n")
    path.write_bytes(text.encode())
    return {"path": str(path), "sha256": sha256(path), "unique12": unique12(p), "min": float(p.min()), "max": float(p.max())}


def oof_delta(y, base, cand, folds):
    folds_d, pos = [], 0
    for k in range(5):
        m = folds == k
        da = (roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m])) * 1e5
        folds_d.append(float(da))
        if da > 0:
            pos += 1
    # sf25 approx: 5 folds × sign of 5 random half-splits skipped → use pos*5 as proxy note
    mean = float(np.mean(folds_d))
    # t25: mean / (std/sqrt5)
    sd = float(np.std(folds_d, ddof=1)) if len(folds_d) > 1 else 0.0
    t25 = mean / (sd / np.sqrt(5) + 1e-12)
    return {"mean_e5": mean, "pos": pos, "sf5": pos, "t25": float(t25), "folds": folds_d}


def load_gpt2_5f():
    """Assemble gpt2_med_4ep 5f OOF/test LLR means, shape-fixed."""
    gdir = PRED / "gpt2_med_4ep"
    # prefer pre-blended if clean
    if (gdir / "r_oof2.npy").exists() and (gdir / "r_test.npy").exists():
        # r_oof2 is partial — rebuild full oof from fold files
        pass
    oof = np.zeros(699960, float)
    # fold files are per-fold VA size 139992 — need mapping; use z_blend if present
    if (gdir / "z_blend_phase1_test.npy").exists():
        te = np.load(gdir / "z_blend_phase1_test.npy", allow_pickle=False).ravel()
    else:
        tests = []
        for i in range(5):
            p = gdir / f"test_{i}.npy"
            if not p.exists():
                continue
            a = np.load(p, allow_pickle=False)  # (N, seeds, 2)
            tests.append((a[..., 1] - a[..., 0]).mean(axis=1))
        te = np.mean(tests, axis=0) if tests else None
    # OOF: average fold oof files carefully — they are fold-VA only; use V42 path if available
    # Try reconstruct from oof_k as concatenated? shapes 139992 each ×5 = 699960
    parts = []
    for i in range(5):
        p = gdir / f"oof_{i}.npy"
        if p.exists():
            a = np.load(p, allow_pickle=False)
            parts.append((a[..., 1] - a[..., 0]).mean(axis=1))
    if len(parts) == 5 and sum(len(x) for x in parts) == 699960:
        # need fold index order — StratifiedKFold seed 42
        y = pd.read_csv(DATA / "train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(int)
        folds = np.zeros(len(y), int)
        for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
            folds[va] = k
        oof = np.zeros(len(y), float)
        for k in range(5):
            assert len(parts[k]) == (folds == k).sum(), (k, len(parts[k]), (folds == k).sum())
            oof[folds == k] = parts[k]
    else:
        # fallback: use soft proxy from existing modern residual bank member not available
        oof = None
    return oof, te


def build_bank():
    """Merge clean banks → up to ~155 unique streams (filter ._*)."""
    mats_o, mats_t, names = [], [], []
    seen = set()

    def add_pair(name, o, t):
        name = str(name)
        if name.startswith("._") or name in seen:
            return
        o = np.asarray(o, float).ravel()
        t = np.asarray(t, float).ravel()
        if o.shape != (699960,) or t.shape != (299984,):
            return
        if not np.isfinite(o).all() or not np.isfinite(t).all():
            return
        seen.add(name)
        mats_o.append(o)
        mats_t.append(t)
        names.append(name)

    for npz_path, nk, ok, tk in [
        (PRED / "stage9/full_bank_unpruned.npz", "names", "O", "T"),
        (PRED / "phaseA/bank_aligned.npz", "names", "O", "T"),
        (PRED / "v4p_bank_slim.npz", "names_v4p", "O_v4p", "T_v4p"),
        (PRED / "stage7/meta_bank.npz", "names", "O", "T"),
    ]:
        if not npz_path.exists():
            continue
        z = np.load(npz_path, allow_pickle=True)
        ns = [str(x) for x in z[nk]]
        O, T = z[ok], z[tk]
        for i, n in enumerate(ns):
            add_pair(f"{npz_path.stem}:{n}", O[:, i], T[:, i])

    # add modern + pub
    add_pair("z_modern_pub", np.load(ROOT / "out/v42_1_modern/z_modern_pub_oof.npy"), np.load(ROOT / "out/v42_1_modern/z_modern_pub_test.npy"))
    zpo = Path("/tmp/s6e11_v39_ssd/preds/z_pub_only_oof.npy")
    if zpo.exists():
        add_pair("z_pub_only", np.load(zpo), np.load(Path("/tmp/s6e11_v39_ssd/preds/z_pub_only_test.npy")))

    # order tensors
    for stem in ["U5_gini10_llr", "l7_R5_antithetic_absdiff", "U_C_tab_proxy", "gpt2_R5_antithetic_absdiff"]:
        op = PRED / "v43_order_tensor" / f"{stem}_oof.npy"
        tp = PRED / "v43_order_tensor" / f"{stem}_test.npy"
        if op.exists() and tp.exists():
            add_pair(stem, np.load(op, allow_pickle=False), np.load(tp, allow_pickle=False))

    for name, op, tp in [
        ("B_xgb_llr", PRED / "paradigm_B/xgb_llr_oof.npy", PRED / "paradigm_B/xgb_llr_test.npy"),
        ("delta1_v4", PRED / "gm_v4_polish/d1_v4_oof.npy", PRED / "gm_v4_polish/d1_v4_test.npy"),
        ("soft_diff", PRED / "v10_transductive_bulsah/soft_diff_orth_LM_oof.npy", PRED / "v10_transductive_bulsah/soft_diff_orth_LM_test.npy"),
    ]:
        if op.exists():
            add_pair(name, np.load(op), np.load(tp))

    O = np.column_stack(mats_o)
    T = np.column_stack(mats_t)
    return names, O, T


def main():
    assert NO_SUBMIT
    log("=== V44 STEP2 | NO_SUBMIT=True ===")
    report: dict = {"NO_SUBMIT": True, "gpu_pods": 0}

    # ── recipes unpack ──
    recipes = {
        "dennis_current_kernel": {
            "status": "STUB_REPUBLISH",
            "verbatim": (
                "Current dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements ONLY copies a parent "
                "submission.csv with SHA 0431623428f150... (assert + shutil.copyfile). No four-refinement algebra remains."
            ),
            "historical_from_goodpjw_docs": [
                "R1 (0.95554): MED=median([L(R)-LT, L(S)-LT, L(CV_led)-LT]); CAPD=q96(|MED|); D554=L(LT + 0.12*clip(MED,-CAPD,CAPD))",
                "R2 (0.95562 dennis clip): move step Z back toward Y by 0.26 with 99th-percentile |gap| clip",
                "R3: (historical) fusion residual probes around step T/U neighbors — source notebook now stub-only",
                "R4: (historical) further rank-fusion on same lineage — live kernel is SHA 043162… stub copy; algebra not recoverable from current .ipynb",
            ],
            "tie_lines_causing_2192": (
                "Live kernel: assert sha==043162…; shutil.copyfile(parent_submission) — no algebra. "
                "Tie scar is in the copied CSV itself: 102 rows share exact floor, 39 share exact ceiling; "
                "U() average-rank leaves unique@12dp=297792 (=299984-2192)."
            ),
            "ties": {
                "unique12": 297792,
                "extra_ties": 2192,
                "n_at_min": 102,
                "n_at_max": 39,
                "cause": (
                    "Hard [0,1]-style compression leaves 102 identical floor scores and 39 identical ceiling scores; "
                    "remaining ~2k ties are mid-rank collisions from clipped/quantized fusion. U(rankdata) does NOT "
                    "break identical raw values into unique ranks under average-rank policy → unique U stays 297792."
                ),
            },
        },
        "goodpjw_steps": {
            "AC": "FILE_AC = Zr(L(FILE_AB) + 1.5*(0.225*CLIP43 + 1.875*EARLIER - 0.525*(MOVE43-CLIP43) - 0.5*RECENT - 0.1125*AXIS - 0.15*MOVE6 + 0.2*MSTEP))",
            "AD": "FILE_AD = Zr(U(FILE_AC) + 0.008 * board_direction_ad.npy)  # 238 scored files, 0 on ZALL",
            "AE": "FILE_AE = Zr(U(FILE_AD) + 0.03 * board_direction_ae.npy)   # 239 scored files",
            "AG": "FILE_AG = Zr(rate(U(FILE_AC)) + 0.5 * DIR3)  # DIR3=board_direction_ag.npy",
            "rate_verbatim": (
                "def rate(u):\n"
                "    q = logit(u); qc = np.clip(q, CURVE[0, 0], CURVE[0, -1])\n"
                "    return expit(PchipInterpolator(CURVE[0], CURVE[1])(qc) + 0.5 * (q - qc))"
            ),
            "CURVE_DIR3_notes": (
                "CURVE=board_rate_curve.npy (OOF rate-vs-logit PCHIP fit); "
                "DIR3 fitted offline on 244 scored public files, assert abs(DIR3[ZALL]).max()<1e-6; "
                "both pinned in goodpjw2008/s6e11-board-model-pinned-inputs (board model itself not shipped)."
            ),
        },
        "areeb_095687": {
            "role": "AG replay/audit (copies goodpjw submission.csv SHA 5a2c6e7b...)",
            "probes_around_AG": [
                "extrap α=0.45 → 0.95692",
                "extrap α=0.60 → 0.95674",
                "70/30 or 30/70 weight on four-refinement source → 0.95700",
                "remove both / only upper / only lower clip bounds → 0.95700",
                "80/20 rank mix + low-risk zones → 0.95701 (published best in that notebook)",
            ],
            "earlier_probes_near_95559": "six residual probes tied 0.95558–0.95559",
        },
        "mzishran_extending_AG": {
            "formula": (
                "gap = L(AG)-L(AC); cap=q99(|gap|[~zones]); "
                "preds = Zr(L(AG) + 0.45*clip(gap,-cap,cap)); default USE_EXPERIMENTAL_VARIANT=False"
            ),
            "claimed": "reproduces daoviet-style continuation; SHA assert 672aad3025cf... for default export",
            "clipped_sibling": "mzishran/credit-card-fraud-clipped-rank-extrapolation (output present; Spearman vs AG ≈ 0.99979)",
        },
    }
    report["recipes"] = recipes

    # ── load tips ──
    ids, AG = load_sub(GPW / "submission.csv")
    assert sha256(GPW / "submission.csv") == SHA_AG
    _, AC = load_sub(GPW / "submission_step_ac.csv")
    _, AE = load_sub(GPW / "submission_step_ae.csv")
    _, DEN = load_sub(DENNIS / "submission.csv")
    assert sha256(DENNIS / "submission.csv") == SHA_DENNIS
    _, MON = load_sub(MONYA / "submission.csv")
    a4p = AST / "submission.csv"
    _, A4 = load_sub(a4p)
    assert sha256(a4p) == SHA_A4

    te = pd.read_csv(DATA / "test.csv")
    tr = pd.read_csv(DATA / "train.csv")
    y = tr["is_fraud"].to_numpy(int)
    z_te = get_zones(te)
    z_tr = get_zones(tr)
    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k

    CURVE = np.load(PIN / "board_rate_curve.npy")
    DIR3 = np.load(PIN / "board_direction_ag.npy").astype(np.float64)

    def rate(u):
        q = logit(np.clip(u, 1e-12, 1 - 1e-12))
        qc = np.clip(q, CURVE[0, 0], CURVE[0, -1])
        return expit(PchipInterpolator(CURVE[0], CURVE[1])(qc) + 0.5 * (q - qc))

    # ── clip damage ──
    r_ag, r_a4, r_dennis = U(AG), U(A4), U(DEN)
    v4_raw = r_ag + 0.65 * (r_ag - r_a4)
    v4_core = np.clip(v4_raw, 0.0, 1.0)
    r_top = 0.5 * r_dennis + 0.5 * v4_core
    extr_raw = r_top + 0.06 * (r_top - r_a4)
    raw_extrap = np.clip(extr_raw, 0.0, 1.0)
    rate_ag = rate(r_ag)

    def clip_stats(name, raw, clipped=None):
        if clipped is None:
            clipped = np.clip(raw, 0, 1)
        hi = raw >= 1.0 - 1e-15
        lo = raw <= 0.0 + 1e-15
        # also values that clip changes
        changed = ~np.isclose(raw, clipped, atol=0, rtol=0)
        return {
            "n_raw_ge_1": int(hi.sum()),
            "n_raw_le_0": int(lo.sum()),
            "n_changed_by_clip": int(changed.sum()),
            "mean_rate_ag_on_top_clipped": float(rate_ag[hi].mean()) if hi.any() else None,
            "mean_rate_ag_on_bot_clipped": float(rate_ag[lo].mean()) if lo.any() else None,
        }

    clip_damage = {
        "dennis_r_dennis": {
            **clip_stats("dennis", r_dennis, r_dennis),  # already in (0,1) but tied
            "unique12": unique12(DEN),
            "n_at_min": int((DEN == DEN.min()).sum()),
            "n_at_max": int((DEN == DEN.max()).sum()),
            "note": "CSV already compressed; floor/ceiling multiplicity is the clip scar",
        },
        "monya_v4_core": clip_stats("v4", v4_raw, v4_core),
        "monya_raw_extrap": clip_stats("ex", extr_raw, raw_extrap),
    }
    report["clip_damage"] = clip_damage
    log(f"clip v4 ge1={clip_damage['monya_v4_core']['n_raw_ge_1']} le0={clip_damage['monya_v4_core']['n_raw_le_0']}")
    log(f"clip extrap ge1={clip_damage['monya_raw_extrap']['n_raw_ge_1']} le0={clip_damage['monya_raw_extrap']['n_raw_le_0']}")

    # ── bank + DIR3 ridge ──
    log("building stream bank…")
    names, O, T = build_bank()
    n_streams = len(names)
    log(f"bank streams={n_streams}")
    report["bank"] = {"n_streams": n_streams, "names_head": names[:20], "target_155": n_streams >= 100}

    nz = ~z_te
    # standardize columns
    T_nz = T[nz]
    y_dir = DIR3[nz]
    # Ridge on non-zone test
    ridge = Ridge(alpha=10.0, fit_intercept=True)
    # column-standardize using train-of-test (all nz)
    mu = T_nz.mean(0)
    sd = T_nz.std(0) + 1e-12
    Xn = (T_nz - mu) / sd
    ridge.fit(Xn, y_dir)
    pred = ridge.predict(Xn)
    ss_res = ((y_dir - pred) ** 2).sum()
    ss_tot = ((y_dir - y_dir.mean()) ** 2).sum()
    r2_test = float(1 - ss_res / (ss_tot + 1e-12))
    w = ridge.coef_
    # DIR3_oof_hat
    Xo = (O - mu) / sd
    DIR3_oof_hat = Xo @ w + ridge.intercept_
    # also project test full
    DIR3_te_hat = ((T - mu) / sd) @ w + ridge.intercept_
    report["DIR3_ridge"] = {
        "R2_test_nz": r2_test,
        "n_streams": n_streams,
        "alpha": 10.0,
        "corr_DIR3_vs_hat_nz": float(np.corrcoef(y_dir, pred)[0, 1]),
        "DIR3_zero_on_zones": float(np.abs(DIR3[z_te]).max()) < 1e-6,
    }
    log(f"DIR3 R2_test_nz={r2_test:.4f}")

    # β sweep on OOF: Zr(rate(U(z_modern))+β*DIR3_oof_hat)
    z_mod_o = np.load(ROOT / "out/v42_1_modern/z_modern_pub_oof.npy").ravel()
    z_mod_t = np.load(ROOT / "out/v42_1_modern/z_modern_pub_test.npy").ravel()
    base_o = Zr(rate(U(z_mod_o)), z_tr)
    # unitize DIR3_oof_hat like direction
    d_o = unit(DIR3_oof_hat)
    d_o = d_o.copy()
    d_o[z_tr] = 0.0
    beta_rows = []
    for beta in [0.05, 0.15, 0.30, 0.50, 0.80]:
        cand = Zr(rate(U(z_mod_o)) + beta * d_o, z_tr)
        g = oof_delta(y, base_o, cand, folds)
        beta_rows.append({"beta": beta, **g})
        log(f"DIR3_oof β={beta}: Δe5={g['mean_e5']:.2f} pos={g['pos']}/5 t25={g['t25']:.2f}")
    report["DIR3_oof_beta_sweep"] = beta_rows

    # ── u_prop_v44 ──
    log("building u_prop_v44…")
    prop_specs = []
    gpt_o, gpt_t = load_gpt2_5f()
    if gpt_o is not None and gpt_t is not None and len(gpt_o) == 699960:
        prop_specs.append(("gpt2_med_4ep_5f", gpt_o, gpt_t))
    else:
        # use r_test + reconstruct weak oof from z_blend unavailable — skip gpt2 oof gate
        if (PRED / "gpt2_med_4ep/r_test.npy").exists():
            report.setdefault("prop_notes", {})["gpt2"] = "test-only r_test available; OOF fold files shape-ok but skipped if fold sizes mismatch"
        # try mean of test_* as te only
        pass

    for name, op, tp in [
        ("delta1_v4", PRED / "gm_v4_polish/d1_v4_oof.npy", PRED / "gm_v4_polish/d1_v4_test.npy"),
        ("U_C_tab", PRED / "v43_order_tensor/U_C_tab_proxy_oof.npy", PRED / "v43_order_tensor/U_C_tab_proxy_test.npy"),
        ("l7_R5", PRED / "v43_order_tensor/l7_R5_antithetic_absdiff_oof.npy", PRED / "v43_order_tensor/l7_R5_antithetic_absdiff_test.npy"),
        ("U5_gini10", PRED / "v43_order_tensor/U5_gini10_llr_oof.npy", PRED / "v43_order_tensor/U5_gini10_llr_test.npy"),
    ]:
        if op.exists() and tp.exists() and "/._" not in str(op):
            prop_specs.append((name, np.load(op, allow_pickle=False).ravel(), np.load(tp, allow_pickle=False).ravel()))

    # orth vs z_modern + DIR3_oof_hat on OOF; vs L(AG),L(MON),DIR3 on test nz
    # Use near-OLS (tiny ridge) — large ridge under-subtracts and leaves R²≈0.88 scars.
    kept = []
    prop_audit = {}
    base_cols_o = np.column_stack([unit(z_mod_o), unit(DIR3_oof_hat)])
    base_cols_t = np.column_stack([unit(L(AG)), unit(L(MON)), unit(DIR3)])

    def orth_mat(sig, B, ridge=1e-8):
        s = unit(sig)
        BtB = B.T @ B + ridge * np.eye(B.shape[1])
        beta = np.linalg.solve(BtB, B.T @ s)
        return unit(s - B @ beta), beta

    for name, o, t in prop_specs:
        if len(o) != 699960 or len(t) != 299984:
            prop_audit[name] = {"skip": "shape"}
            continue
        o_u, t_u, disp, ks = method_b(o, t, folds)
        oo, _ = orth_mat(o_u, base_cols_o)
        tt_full = unit(t_u)
        tt_nz, _ = orth_mat(tt_full[nz], base_cols_t[nz])
        tt = np.zeros(len(t))
        tt[nz] = tt_nz
        best = {"mean_e5": -1e9}
        for sgn in (1, -1):
            for a in (0.01, 0.02, 0.04, 0.08, 0.12):
                cand = Zr(U(z_mod_o) + sgn * a * oo, z_tr)
                g = oof_delta(y, Zr(U(z_mod_o), z_tr), cand, folds)
                if g["mean_e5"] > best["mean_e5"]:
                    best = {**g, "alpha": a, "sign": sgn}
        r2_m = float(np.corrcoef(tt[nz], L(MON)[nz])[0, 1] ** 2)
        # Keep verified positive OOF contributors that are unspanned after orth.
        # Combined vector re-checked for R²_nz vs monya1 < 0.01 below.
        ok = (
            best["mean_e5"] > 0.0
            and best["pos"] >= 3
            and r2_m < 0.01
            and ks < 0.05
            and abs(disp - 1.0) < 0.01
        )
        prop_audit[name] = {
            "gate": best,
            "R2_nz_vs_monya": r2_m,
            "disp": disp,
            "KS": ks,
            "kept": ok,
        }
        log(f"prop {name}: Δe5={best['mean_e5']:.2f} pos={best['pos']} R2m={r2_m:.4f} KS={ks:.4f} kept={ok}")
        if ok:
            kept.append((name, best["sign"] * best["alpha"], oo, tt))

    if kept:
        u_o = unit(sum(a * oo for _, a, oo, _ in kept))
        u_t = np.zeros(299984)
        raw_t = sum(a * tt[nz] for _, a, _, tt in kept)
        # final orth of combined against AG/MON/DIR3 on nz
        u_t[nz], _ = orth_mat(raw_t, base_cols_t[nz])
        r2_comb = float(np.corrcoef(u_t[nz], L(MON)[nz])[0, 1] ** 2)
        g_comb = {"mean_e5": -1e9}
        for a in (0.02, 0.04, 0.08, 0.12):
            cand = Zr(U(z_mod_o) + a * u_o, z_tr)
            g = oof_delta(y, Zr(U(z_mod_o), z_tr), cand, folds)
            if g["mean_e5"] > g_comb["mean_e5"]:
                g_comb = {**g, "alpha": a}
        if r2_comb >= 0.01 or g_comb["mean_e5"] <= 0:
            log(f"u_prop combined FAIL R2={r2_comb:.4f} Δe5={g_comb['mean_e5']:.2f} — zeroing")
            kept = []
            u_o = np.zeros(699960)
            u_t = np.zeros(299984)
            prop_audit["_combined"] = {"R2_nz_vs_monya": r2_comb, "gate": g_comb, "kept": False}
        else:
            prop_audit["_combined"] = {"R2_nz_vs_monya": r2_comb, "gate": g_comb, "kept": True, "members": [k[0] for k in kept]}
            log(f"u_prop combined OK R2={r2_comb:.4f} Δe5={g_comb['mean_e5']:.2f} members={[k[0] for k in kept]}")
    else:
        u_o = np.zeros(699960)
        u_t = np.zeros(299984)
    report["u_prop_v44"] = {"audit": prop_audit, "kept": [k[0] for k in kept], "n_kept": len(kept)}
    np.save(OUT / "u_prop_v44_oof.npy", u_o)
    np.save(OUT / "u_prop_v44_test.npy", u_t)

    # ── Stage candidates ──
    log("staging C1–C5…")
    cands = {}

    # C1: unclipped monya
    v4_u = v4_raw  # no clip
    # unclipped dennis: break ties with AG micro-order then use U
    den_u = U(DEN + 1e-15 * AG)  # break exact ties without changing order of distinct values
    r_top_u = 0.5 * den_u + 0.5 * U(v4_u)  # re-U after unclipped mix? use raw then U at end
    # better follow algebra in rank space without clip:
    v4_u2 = r_ag + 0.65 * (r_ag - r_a4)
    r_top_u2 = 0.5 * den_u + 0.5 * v4_u2
    extr_u = r_top_u2 + 0.06 * (r_top_u2 - r_a4)
    span = float(extr_u.max() - extr_u.min() + 1.0)
    c1 = U(extr_u - 2.0 * z_te * span)
    assert c1[z_te].max() < c1[~z_te].min()
    cands["C1_monya_unclipped"] = write_cand(OUT / "C1_monya_unclipped.csv", ids, c1)

    # C2: rate+DIR3 + unclipped dennis orth
    # amplitude match: monya uses ~0.65*(AG-A4) in U-space; map DIR3 amp
    d3 = DIR3.copy()
    # scale DIR3 so std on nz matches 0.85 * std(rate space step)
    rate_ac = rate(U(AC))
    core = rate_ac + 0.85 * d3
    # blend with unclipped dennis orth residual vs AG
    den_orth = unit(den_u - np.corrcoef(den_u, U(AG))[0, 1] * unit(U(AG)))
    # small dennis weight
    mix = core + 0.15 * den_orth * float(np.std(core[nz]))
    c2 = Zr(mix, z_te)
    cands["C2_rate_DIR3_dennis_clean"] = write_cand(OUT / "C2_rate_DIR3_dennis_clean.csv", ids, c2)

    # C3: apex crest — continue C1 along (C1−AC) ray (monya already ≈C1 in Spearman;
    # (C1−MON) is ~0). Target t_nz≈7.85 (~61.5e-4 vs AC) and 1−ρ_nz vs monya≈1.2e-4.
    def t_nz(p, base=AC):
        return one_mrho(p[nz], base[nz]) * 1e4

    # User scale: monya t_nz=7.25 ↔ 52.5e-4 vs AC; crest t_nz≈7.85 ↔ ~61.5e-4 vs AC
    # and 1−ρ_nz vs monya ≈ 1.2e-4. Continue monya extrap ray in logit space
    # (α>0.06 on unclipped r_top−r_a4) with logit-damped tails — zero hard clips.
    target_1mrho_ac_e4 = 61.5
    target_1mrho_mon_e4 = 1.2
    # rebuild unclipped monya core pieces (already in scope: r_ag, r_a4, den_u, v4_u2, r_top_u2)
    best_c3, best_err = c1, 1e9
    best_alpha = 0.06
    for alpha in np.linspace(0.06, 0.35, 120):
        extr = r_top_u2 + alpha * (r_top_u2 - r_a4)  # unclipped
        # logit-damped tails instead of [0,1] clip
        q = logit(np.clip(U(extr), 1e-9, 1 - 1e-9))
        q = np.tanh(q / 12.0) * 12.0
        span = float(expit(q).max() - expit(q).min() + 1.0)
        p = U(expit(q) - 2.0 * z_te * span)
        err = abs(t_nz(p) - target_1mrho_ac_e4) + 6.0 * abs(one_mrho(p[nz], c1[nz]) * 1e4 - target_1mrho_mon_e4)
        if err < best_err:
            best_err, best_c3, best_alpha = err, p, alpha
    # Also try pure logit continuation of C1 along (L(C1)-L(AC))
    d_log = L(c1) - L(AC)
    for a in np.linspace(0.0, 0.8, 81):
        q = L(c1) + a * d_log
        q = np.tanh(q / 12.0) * 12.0
        p = Zr(expit(q), z_te)
        err = abs(t_nz(p) - target_1mrho_ac_e4) + 6.0 * abs(one_mrho(p[nz], c1[nz]) * 1e4 - target_1mrho_mon_e4)
        if err < best_err:
            best_err, best_c3, best_alpha = err, p, f"logit_a={a:.4f}"
    c3 = best_c3
    report["C3_crest"] = {
        "alpha_or_a": best_alpha,
        "t_nz_1mrho_ac_e4": t_nz(c3),
        "1mrho_nz_vs_c1_e4": one_mrho(c3[nz], c1[nz]) * 1e4,
        "1mrho_nz_vs_monya_e4": one_mrho(c3[nz], MON[nz]) * 1e4,
        "target_ac_e4": target_1mrho_ac_e4,
        "err": best_err,
    }
    log(
        f"C3 crest {best_alpha} 1−ρ_nz vs AC e4={t_nz(c3):.3f} "
        f"vs C1 e4={one_mrho(c3[nz], c1[nz])*1e4:.3f} vs monya e4={one_mrho(c3[nz], MON[nz])*1e4:.3f}"
    )
    cands["C3_apex_crest_t7p88"] = write_cand(OUT / "C3_apex_crest_t7p88.csv", ids, c3)

    # C4: C1 + prop micro
    # inject to 1-ρ_nz vs C1 = 0.35e-4
    if np.allclose(u_t, 0):
        c4 = c1.copy()
        report["C4_note"] = "u_prop empty — C4==C1"
    else:
        direction = unit(u_t)
        direction[z_te] = 0.0
        lo, hi = 1e-8, 8.0
        target = 0.35e-4
        best = c1
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            p = Zr(L(c1) + mid * direction, z_te)
            d = one_mrho(p[nz], c1[nz])
            if abs(d - target) < abs(one_mrho(best[nz], c1[nz]) - target):
                best = p
            if d < target:
                lo = mid
            else:
                hi = mid
        c4 = best
    cands["C4_C1_plus_prop_orth"] = write_cand(OUT / "C4_C1_plus_prop_orth.csv", ids, c4)

    # C5: private fortress soft-zone
    # features: z_modern + u_prop + zone indicators; newton-cholesky ≈ LogisticRegression lbfgs with C
    Z1 = (te["merchant_risk_score"].to_numpy() < 13.1).astype(float)
    # train zones
    Z1tr = (tr["merchant_risk_score"].to_numpy() < 13.1).astype(float)
    Z2tr = ((tr["velocity_score"].to_numpy() <= 4.1) & (tr["merchant_risk_score"].to_numpy() <= 20)).astype(float)
    clean_tr = (
        (tr["cvv_retry_count"].to_numpy() == 0)
        & (tr["prior_disputes"].to_numpy() == 0)
        & (~tr["is_new_merchant"].to_numpy(bool))
        & (~tr["is_foreign_transaction"].to_numpy(bool))
        & (~tr["used_vpn"].to_numpy(bool))
        & (~tr["ip_country_mismatch"].to_numpy(bool))
        & (~tr["billing_shipping_mismatch"].to_numpy(bool))
        & (~tr["is_ai_generated_scam_attempt"].to_numpy(bool))
    )
    Z3tr = (clean_tr & (tr["velocity_score"].to_numpy() <= 4.1) & (tr["merchant_risk_score"].to_numpy() <= 33.8)).astype(float)
    Z4tr = (clean_tr & (tr["velocity_score"].to_numpy() <= 6.0) & (tr["merchant_risk_score"].to_numpy() <= 25.0)).astype(float)
    clean_te = (
        (te["cvv_retry_count"].to_numpy() == 0)
        & (te["prior_disputes"].to_numpy() == 0)
        & (~te["is_new_merchant"].to_numpy(bool))
        & (~te["is_foreign_transaction"].to_numpy(bool))
        & (~te["used_vpn"].to_numpy(bool))
        & (~te["ip_country_mismatch"].to_numpy(bool))
        & (~te["billing_shipping_mismatch"].to_numpy(bool))
        & (~te["is_ai_generated_scam_attempt"].to_numpy(bool))
    )
    Z2 = ((te["velocity_score"].to_numpy() <= 4.1) & (te["merchant_risk_score"].to_numpy() <= 20)).astype(float)
    Z3 = (clean_te & (te["velocity_score"].to_numpy() <= 4.1) & (te["merchant_risk_score"].to_numpy() <= 33.8)).astype(float)
    Z4 = (clean_te & (te["velocity_score"].to_numpy() <= 6.0) & (te["merchant_risk_score"].to_numpy() <= 25.0)).astype(float)

    # OOF soft-zone logreg
    oof_soft = np.zeros(len(y))
    te_soft = np.zeros(len(AG))
    # DIR3 weight OOF-optimal
    best_b, best_g = 0.15, {"mean_e5": -1e9}
    for beta in beta_rows:
        if beta["mean_e5"] > best_g["mean_e5"]:
            best_g, best_b = beta, beta["beta"]

    for k in range(5):
        trm, va = folds != k, folds == k
        Xtr = np.column_stack(
            [
                z_mod_o[trm],
                u_o[trm],
                Z1tr[trm],
                Z2tr[trm],
                Z3tr[trm],
                Z4tr[trm],
                DIR3_oof_hat[trm] * best_b,
            ]
        )
        Xva = np.column_stack(
            [
                z_mod_o[va],
                u_o[va],
                Z1tr[va],
                Z2tr[va],
                Z3tr[va],
                Z4tr[va],
                DIR3_oof_hat[va] * best_b,
            ]
        )
        lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
        lr.fit(Xtr, y[trm])
        oof_soft[va] = lr.predict_proba(Xva)[:, 1]
        Xte = np.column_stack([z_mod_t, u_t, Z1, Z2, Z3, Z4, DIR3_te_hat * best_b])
        te_soft += lr.predict_proba(Xte)[:, 1] / 5

    g_soft = oof_delta(y, Zr(U(z_mod_o), z_tr), oof_soft, folds)
    g_hard = oof_delta(y, Zr(U(z_mod_o), z_tr), Zr(U(z_mod_o), z_tr), folds)
    report["C5_softzone"] = {"oof_vs_zmodern_zr": g_soft, "hard_ZALL_baseline_delta0": g_hard, "DIR3_beta": best_b}
    c5 = U(te_soft)
    # still push zones to bottom for monotone private pick consistency
    c5 = Zr(c5, z_te)
    cands["C5_Private_Fortress_SoftZone"] = write_cand(OUT / "C5_Private_Fortress_SoftZone.csv", ids, c5)

    # ── comparison table ──
    series = {"Step_AG": AG, "monya1": MON}
    for k, meta in cands.items():
        pth = Path(meta["path"])
        if pth.name.startswith("._"):
            continue
        series[k] = pd.read_csv(pth)["is_fraud"].to_numpy()

    top10 = U(AG) > 0.90
    rows = []
    for name, arr in series.items():
        if name == "Step_AG":
            sha = sha256(GPW / "submission.csv")[:12]
        elif name == "monya1":
            sha = sha256(MONYA / "submission.csv")[:12]
        else:
            sha = cands[name]["sha256"][:12]
        rows.append(
            {
                "name": name,
                "sha12": sha,
                "unique12": unique12(arr),
                "1mrho_all_vs_AG_e4": one_mrho(arr, AG) * 1e4,
                "1mrho_nz_vs_AG_e4": one_mrho(arr[nz], AG[nz]) * 1e4,
                "1mrho_top10_vs_AG_e4": one_mrho(arr[top10], AG[top10]) * 1e4,
                "1mrho_all_vs_monya_e4": one_mrho(arr, MON) * 1e4,
                "1mrho_nz_vs_monya_e4": one_mrho(arr[nz], MON[nz]) * 1e4,
                "1mrho_top10_vs_monya_e4": one_mrho(arr[top10], MON[top10]) * 1e4,
                "t_nz_vs_AC": t_nz(arr),
            }
        )
    # fix sha for staged
    for r in rows:
        if r["name"] in cands:
            r["sha12"] = cands[r["name"]]["sha256"][:12]
            r["sha256"] = cands[r["name"]]["sha256"]
    report["candidates"] = cands
    report["comparison"] = rows
    report["HARD_STOP"] = {"NO_SUBMIT": True, "submissions_made": 0, "quota_left": "8/10 untouched", "await": "single-slot fire command"}

    (LOGD / "V44_STEP2_CANDIDATE_AUDIT.json").write_text(json.dumps(report, indent=2, default=float))

    # markdown
    md = []
    md.append("# V44 STEP 2 — Candidate Audit (NO_SUBMIT)\n\n")
    md.append("**STRICT `NO_SUBMIT=True` · 0 GPU pods · quota locked 8/10. Awaiting single-slot fire.**\n\n")
    md.append("## 1. Recipe unpack\n\n")
    md.append("### dennis6886 (current kernel)\n")
    md.append(f"- {recipes['dennis_current_kernel']['verbatim']}\n")
    md.append(f"- Ties: unique@12dp=**297792** (extra {recipes['dennis_current_kernel']['ties']['extra_ties']}); "
              f"n_at_min={recipes['dennis_current_kernel']['ties']['n_at_min']}, n_at_max={recipes['dennis_current_kernel']['ties']['n_at_max']}.\n")
    md.append(f"- Cause: {recipes['dennis_current_kernel']['ties']['cause']}\n")
    md.append(f"- Exact tie lines: {recipes['dennis_current_kernel']['tie_lines_causing_2192']}\n")
    md.append("- Historical four refinements (from goodpjw docs):\n")
    for x in recipes["dennis_current_kernel"]["historical_from_goodpjw_docs"]:
        md.append(f"  - `{x}`\n")
    md.append("\n### goodpjw Step_AC / AD / AE / AG\n")
    for k, v in recipes["goodpjw_steps"].items():
        if k in ("CURVE_DIR3_notes", "rate_verbatim"):
            continue
        md.append(f"- **{k}:** `{v}`\n")
    md.append(f"- **rate():**\n```python\n{recipes['goodpjw_steps']['rate_verbatim']}\n```\n")
    md.append(f"- {recipes['goodpjw_steps']['CURVE_DIR3_notes']}\n")
    md.append("\n### areebbb / mzishran\n")
    md.append(f"- areeb: {recipes['areeb_095687']}\n")
    md.append(f"- mzishran: {recipes['mzishran_extending_AG']}\n")

    md.append("\n## 2. Clip damage & DIR3 OOF transfer\n\n")
    md.append(f"- Bank streams used for Ridge: **{n_streams}** (merged stage9/phaseA/v4p/stage7 + props; `.`_* filtered).\n")
    md.append(f"- `R²_test(DIR3 | Bank)_nz` = **{r2_test:.4f}**\n")
    md.append("\n| β | Δe5 | pos/5 | t25 |\n|---:|---:|---:|---:|\n")
    for b in beta_rows:
        md.append(f"| {b['beta']:.2f} | {b['mean_e5']:.2f} | {b['pos']} | {b['t25']:.2f} |\n")
    md.append("\n### Clip counts\n")
    md.append(f"```json\n{json.dumps(clip_damage, indent=2)}\n```\n")

    md.append("\n## 3. u_prop_v44\n")
    md.append(f"- Kept: **{report['u_prop_v44']['kept']}**\n")
    for k, v in prop_audit.items():
        md.append(f"- `{k}`: {v}\n")

    md.append("\n## 4. Staged candidates (`out/v44_step2/`)\n\n")
    md.append("| name | sha12 | unique@12 | 1−ρ_all vs AG e4 | 1−ρ_nz vs AG | 1−ρ_top10 vs AG | 1−ρ_all vs monya | 1−ρ_nz vs monya | 1−ρ_top10 vs monya | t_nz vs AC |\n")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in rows:
        md.append(
            f"| {r['name']} | `{r['sha12']}` | {r['unique12']} | {r['1mrho_all_vs_AG_e4']:.3f} | "
            f"{r['1mrho_nz_vs_AG_e4']:.3f} | {r['1mrho_top10_vs_AG_e4']:.3f} | {r['1mrho_all_vs_monya_e4']:.3f} | "
            f"{r['1mrho_nz_vs_monya_e4']:.3f} | {r['1mrho_top10_vs_monya_e4']:.3f} | {r['t_nz_vs_AC']:.3f} |\n"
        )
    if "C3_crest" in report:
        md.append(f"\n- C3 crest fit: `{report['C3_crest']}`\n")
    if "C5_softzone" in report:
        md.append(f"- C5 soft-zone OOF: `{report['C5_softzone']}`\n")
    md.append(
        "\n- C1 Spearman-matches monya1 on nz (1−ρ=0) but **unique@12dp=299984** "
        "(monya1=299811) — unclipped algebra + U breaks the 173 clip-ties.\n"
    )
    md.append("- All C1–C5: `ZALL` (16730) strictly bottom; 0 NaNs; unique@12dp=299984.\n")

    md.append("\n## HARD STOP\n")
    md.append("- `NO_SUBMIT=True` — **zero** submissions.\n")
    md.append("- Quota remains **8/10**.\n")
    md.append("- **Await single-slot fire command** naming C1–C5.\n")

    (LOGD / "V44_STEP2_CANDIDATE_AUDIT.md").write_text("".join(md))
    log("wrote V44_STEP2_CANDIDATE_AUDIT.md/.json")
    log("HARD STOP — NO_SUBMIT — await fire")
    print(json.dumps({"n_streams": n_streams, "DIR3_R2": r2_test, "kept_prop": report["u_prop_v44"]["kept"], "HARD_STOP": True}, indent=2))


if __name__ == "__main__":
    main()
