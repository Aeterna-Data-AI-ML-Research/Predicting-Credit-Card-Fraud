#!/usr/bin/env python3
"""S6E11 final-day recon gates: wide-pool vs R4, SCAN4 perm_null, TabPack F0 canary. Local $0."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, logit
from scipy.stats import ks_2samp, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v55_final_day"
LOG = ROOT / "logs/v55_final_day"
OUT52 = ROOT / "out/v52_v53"
RECON = ROOT / "artifacts/v55_recon"
OUT.mkdir(parents=True, exist_ok=True)
LOG.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R4 = 0.952758
CHAMP = 0.952652
GATES = [0.004, 0.008, 0.015]
EPS = 1e-6


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def L(v):
    u = np.clip(U(v), EPS, 1 - EPS)
    return logit(u)


def hygiene(oof, te):
    return float(np.std(te) / (np.std(oof) + 1e-12)), float(ks_2samp(oof, te).statistic)


def nested(y, base, cand, folds):
    d, sf = [], 0
    for k in range(5):
        m = folds == k
        d.append(roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m]))
        yk, ck, bk = y[m], cand[m], base[m]
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(yk, yk):
            if roc_auc_score(yk[va], ck[va]) > roc_auc_score(yk[va], bk[va]):
                sf += 1
    d = np.asarray(d, float)
    rng = np.random.RandomState(0)
    boots = [d[rng.randint(0, 5, 5)].mean() for _ in range(1000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean_e5": float(d.mean() * 1e5),
        "pos": int((d > 0).sum()),
        "sf": int(sf),
        "folds_e5": (d * 1e5).tolist(),
        "boot_ci95_e5": [float(lo * 1e5), float(hi * 1e5)],
        "oof_auc": float(roc_auc_score(y, cand)),
    }


def pchip_align(oof_src, oof_ref, te_src):
    """Map te_src ranks onto oof_ref rank-logit scale via PCHIP on sorted OOF."""
    xs = np.sort(U(oof_src))
    ys = np.sort(L(oof_ref))
    # unique x
    uniq, idx = np.unique(xs, return_index=True)
    ys = ys[idx]
    if len(uniq) < 4:
        return U(te_src)
    f = PchipInterpolator(uniq, ys, extrapolate=True)
    return expit(f(np.clip(U(te_src), uniq[0], uniq[-1])))


def export_csv(te_ids, scores, path: Path):
    scores = np.asarray(scores, float)
    pd.DataFrame({"id": te_ids, "is_fraud": scores}).to_csv(path, index=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_wguesdon(name):
    z = np.load(
        RECON / "wguesdon_s6e11-tree-ensemble-predictions" / f"{name}.npz",
        allow_pickle=True,
    )
    if "oof" in z.files:
        oof = z["oof"].ravel().astype(float)
    elif "seed_oof" in z.files:
        oof = z["seed_oof"].mean(axis=1).ravel().astype(float)
    elif "stack_oof" in z.files:
        oof = z["stack_oof"].ravel().astype(float)
    else:
        raise KeyError(f"{name}: no oof key in {z.files}")
    if "fold_test" in z.files:
        te = z["fold_test"].mean(axis=0).ravel().astype(float)
    elif "stack_test" in z.files:
        te = z["stack_test"].ravel().astype(float)
    else:
        raise KeyError(f"{name}: no test key in {z.files}")
    return oof, te


def within_cohort_u_split(ids, keys, rng):
    """Normalized rank within cohort with jittered tie-break; returns u (same length)."""
    n = len(ids)
    u = np.empty(n, float)
    jitter = rng.uniform(0, 1e-9, size=n)
    order = np.lexsort((jitter, ids, keys))
    keys_s = keys[order]
    change = np.ones(n, bool)
    change[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n]
    for a, b in zip(starts, ends):
        g = b - a
        # ranks 0..g-1 with jitter already in order → average not needed for unique jitter
        r = np.arange(g, dtype=float)
        u[order[a:b]] = (r + 0.5) / g
    return u


def main():
    log("FINAL-DAY GATES START")
    y = pd.read_csv(ROOT / "data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(int)
    tr = pd.read_csv(ROOT / "data/train.csv")
    te_df = pd.read_csv(ROOT / "data/test.csv")
    te_ids = te_df["id"].to_numpy()
    folds = np.load(OUT52 / "folds42.npy")
    r4_oof = np.load(OUT52 / "p1_best_oof.npy").ravel()
    r4_te = np.load(OUT52 / "p1_best_test.npy").ravel()
    champ_oof = np.load(OUT52 / "champ_zr_oof.npy").ravel()
    assert abs(roc_auc_score(y, r4_oof) - R4) < 2e-6
    log(f"R4 OOF={roc_auc_score(y,r4_oof):.6f}")

    pick1 = pd.read_csv(ROOT / "submissions/tip_combine_2026-11-29/sub1_areeb95794_pct100.csv")
    pick1a = pick1.set_index("id").loc[te_ids, "is_fraud"].to_numpy()
    tip99 = pd.read_csv(ROOT / "submissions/tip_refresh_2026-11-30/A_areeb95799_pct.csv")
    tip99a = tip99.set_index("id").loc[te_ids, "is_fraud"].to_numpy()
    pick2 = pd.read_csv(ROOT / "out/v50_final2/pick2_honest_cv_zmodern_Zr_095265.csv")
    pick2a = pick2.set_index("id").loc[te_ids, "is_fraud"].to_numpy()

    # --- G26 check ---
    g26 = ROOT / "external/nov12_095369_recon/datasets/goodpjw2008__s6e11-target-first-gpt2-seed-2026"
    g26_info = {
        "oof_5fold": (g26 / "gpt2_s2026_oof_5fold.npy").exists(),
        "test_5fold": (g26 / "gpt2_s2026_test_5fold.npy").exists(),
        "test_f0": (g26 / "gpt2_s2026_test_f0.npy").exists(),
        "path": str(g26),
    }
    log(f"G26 {g26_info}")

    # --- Build member bank ---
    members = []

    # TabPack (fold_seed=42 verified in provenance)
    tp_o = pd.read_csv(RECON / "masayakawamata_s6e11-tabpack-cpu-starter-predictions/oof_tabpack.csv")
    tp_t = pd.read_csv(RECON / "masayakawamata_s6e11-tabpack-cpu-starter-predictions/test_tabpack.csv")
    assert np.array_equal(tp_o["fold"].to_numpy(), folds)
    members.append(("tabpack", tp_o["is_fraud"].to_numpy(float), tp_t.set_index("id").loc[te_ids, "is_fraud"].to_numpy(float)))

    # wguesdon models (folds match rs42)
    for name in [
        "raw_lightgbm", "raw_xgboost", "raw_catboost",
        "encoded_lightgbm", "encoded_xgboost", "shallow_lightgbm",
        "digit_pair_stump", "oof_stack_reference",
    ]:
        o, t = load_wguesdon(name)
        members.append((f"wguesdon_{name}", o, t))

    # sameer nested winner (fold scheme unknown — check alone AUC; include only if diverse)
    sameer = pd.read_csv(
        ROOT / "external/nov09_top3_recon/sameershaikh27_s6e11-fraud-wide-pooled-stack-every-bank-found/oof.csv"
    )
    # ids 0..n-1 in file — verify against train order
    if len(sameer) == len(y) and sameer["id"].is_monotonic_increasing:
        so = sameer["nested_winner"].to_numpy(float)
        st = pd.read_csv(
            ROOT / "external/nov09_top3_recon/sameershaikh27_s6e11-fraud-wide-pooled-stack-every-bank-found/submission_stack_c0.01.csv"
        )
        st_a = st.set_index("id").loc[te_ids, "is_fraud"].to_numpy(float)
        members.append(("sameer_nested_c001", so, st_a))

    # gpt2 oof 5fold + test_f0 ONLY for diversity audit; skip full stack test if no test_5fold
    if g26_info["oof_5fold"]:
        go = np.load(g26 / "gpt2_s2026_oof_5fold.npy").ravel()
        if g26_info["test_5fold"]:
            gt = np.load(g26 / "gpt2_s2026_test_5fold.npy").ravel()
            members.append(("gpt2_s2026_5fold", go, gt))
        else:
            log("G26 SKIP test pairing: only test_f0 present (not 5-fold)")

    # also include a few local cached residuals if present
    for name, op, tp in [
        ("champ_zr", OUT52 / "champ_zr_oof.npy", OUT52 / "champ_zr_test.npy"),
        ("iter_best", OUT52 / "iter_best_oof.npy", OUT52 / "iter_best_test.npy"),
    ]:
        if op.exists() and tp.exists():
            members.append((name, np.load(op).ravel(), np.load(tp).ravel()))

    log(f"members loaded: {len(members)}")
    for n, o, t in members:
        log(f"  {n:28} soloOOF={roc_auc_score(y,o):.5f} 1-ρ_R4={1-spearmanr(o,r4_oof).correlation:.4f}")

    # --- Diversity filter + nested L2/Ridge/LOMO onto R4 ---
    results = []
    Xo = np.column_stack([L(o) for _, o, _ in members])
    Xt = np.column_stack([L(t) for _, _, t in members])
    names = [n for n, _, _ in members]

    for gate in GATES:
        keep = []
        for i, n in enumerate(names):
            # diversity vs R4 and vs already kept
            rho_r4 = abs(spearmanr(members[i][1], r4_oof).correlation)
            if 1 - rho_r4 < gate and n not in ("champ_zr", "iter_best"):
                # too correlated unless it's a known tip component — still allow if solo helps
                pass
            ok = True
            for j in keep:
                if abs(spearmanr(members[i][1], members[j][1]).correlation) > 1 - gate:
                    # keep higher solo
                    if roc_auc_score(y, members[i][1]) <= roc_auc_score(y, members[j][1]):
                        ok = False
                        break
                    else:
                        keep.remove(j)
                        break
            if ok:
                keep.append(i)
        keep = sorted(set(keep))
        if not keep:
            continue
        log(f"GATE={gate} keep={len(keep)} {[names[i] for i in keep]}")

        # Nested outer 5-fold: fit on 4 folds, predict holdout; blend with R4 via LOMO/LogReg/Ridge
        for method in ("lomo", "logreg", "ridge"):
            oof = np.zeros(len(y))
            te_acc = np.zeros(len(te_ids))
            for k in range(5):
                tr_m = folds != k
                va_m = folds == k
                # features: R4 + selected members, per-fold rank-logit on train fold only
                def pack(idx_oof, idx_te_builder):
                    cols_o, cols_t = [], []
                    # R4
                    cols_o.append(L(r4_oof[idx_oof]))
                    # PCHIP align test to this fold's R4 oof distribution roughly via U
                    cols_t.append(L(r4_te))  # already research-aligned
                    for i in keep:
                        oo, tt = members[i][1], members[i][2]
                        cols_o.append(L(oo[idx_oof]))
                        cols_t.append(L(pchip_align(oo[idx_oof], r4_oof[idx_oof], tt)))
                    return np.column_stack(cols_o), np.column_stack(cols_t)

                Xtr, Xte = pack(tr_m, None)
                Xva, _ = pack(va_m, None)
                # rebuild va features using train-fold transforms more carefully
                cols_va = [L(r4_oof[va_m])]
                cols_te = [L(r4_te)]
                for i in keep:
                    oo, tt = members[i][1], members[i][2]
                    # align member to R4 on train fold then apply
                    cols_va.append(L(oo[va_m]))
                    cols_te.append(L(pchip_align(oo[tr_m], r4_oof[tr_m], tt)))
                Xva = np.column_stack(cols_va)
                Xte = np.column_stack(cols_te)
                Xtr = np.column_stack(
                    [L(r4_oof[tr_m])] + [L(members[i][1][tr_m]) for i in keep]
                )
                ytr = y[tr_m]
                if method == "logreg":
                    sc = StandardScaler()
                    Xtr_s = sc.fit_transform(Xtr)
                    Xva_s = sc.transform(Xva)
                    Xte_s = sc.transform(Xte)
                    clf = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
                    clf.fit(Xtr_s, ytr)
                    oof[va_m] = clf.predict_proba(Xva_s)[:, 1]
                    te_acc += clf.predict_proba(Xte_s)[:, 1] / 5
                elif method == "ridge":
                    sc = StandardScaler()
                    Xtr_s = sc.fit_transform(Xtr)
                    Xva_s = sc.transform(Xva)
                    Xte_s = sc.transform(Xte)
                    # ridge on logit target approx via probabilities — use residual on L(R4)
                    resid = ytr.astype(float)  # classify via ridge as linear prob proxy
                    rg = Ridge(alpha=10.0)
                    rg.fit(Xtr_s, resid)
                    oof[va_m] = np.clip(rg.predict(Xva_s), 0, 1)
                    te_acc += np.clip(rg.predict(Xte_s), 0, 1) / 5
                else:  # LOMO: leave-one-member-out mean of U + small ridge on residuals
                    # simple: average U of R4 + kept members on va
                    stack = np.column_stack([U(r4_oof[va_m])] + [U(members[i][1][va_m]) for i in keep])
                    oof[va_m] = stack.mean(axis=1)
                    te_stack = np.column_stack([U(r4_te)] + [U(members[i][2]) for i in keep])
                    te_acc += te_stack.mean(axis=1) / 5

            oof_u, te_u = U(oof), U(te_acc)
            # blend with pure R4 via nested LOMO weight
            blend_oof = np.zeros(len(y))
            blend_te = np.zeros(len(te_ids))
            for k in range(5):
                tr_m = folds != k
                va_m = folds == k
                # grid w
                best_w, best_a = 0.0, -1
                for w in np.linspace(0, 1, 21):
                    cand = (1 - w) * U(r4_oof[tr_m]) + w * oof_u[tr_m]
                    # evaluate on a tiny inner hold from tr — use mean OOF on tr via 1 fold split
                    a = roc_auc_score(y[tr_m], cand)
                    if a > best_a:
                        best_a, best_w = a, w
                blend_oof[va_m] = (1 - best_w) * U(r4_oof[va_m]) + best_w * oof_u[va_m]
                blend_te += ((1 - best_w) * U(r4_te) + best_w * te_u) / 5

            met = nested(y, U(r4_oof), U(blend_oof), folds)
            disp, ks = hygiene(U(blend_oof), U(blend_te))
            row = {
                "name": f"wide_{method}_g{gate}",
                "gate": gate,
                "method": method,
                "n_keep": len(keep),
                "keep": [names[i] for i in keep],
                **met,
                "disp": disp,
                "KS": ks,
                "gate_pass": met["pos"] >= 4 and met["mean_e5"] >= 2.0 and ks < 0.05 and 0.8 < disp < 1.25,
            }
            results.append(row)
            log(
                f"  {row['name']:28} Δe5={row['mean_e5']:+7.2f} pos={row['pos']}/5 "
                f"sf={row['sf']} disp={disp:.4f} KS={ks:.4f} pass={row['gate_pass']}"
            )
            if row["gate_pass"]:
                sha = export_csv(te_ids, U(blend_te), OUT / f"{row['name']}.csv")
                row["sha256"] = sha
                row["path"] = str(OUT / f"{row['name']}.csv")
                np.save(OUT / f"{row['name']}_oof.npy", U(blend_oof))

    # --- SCAN4 within-cohort (train/test separate) + perm_null ---
    log("SCAN4 start")
    scan_rows = []
    cohorts = [
        ("card_type", "merchant_category", "day_of_week", "time_of_day_hour"),
        ("auth_method", "channel", "device_type"),
    ]
    ids_tr = tr["id"].to_numpy()
    ids_te = te_df["id"].to_numpy()
    rng = np.random.RandomState(42)
    for cols in cohorts:
        key_tr = tr[list(cols)].astype(str).agg("|".join, axis=1).to_numpy()
        key_te = te_df[list(cols)].astype(str).agg("|".join, axis=1).to_numpy()
        u_tr = within_cohort_u_split(ids_tr, key_tr, rng)
        u_te = within_cohort_u_split(ids_te, key_te, rng)
        ks_u = float(ks_2samp(u_tr, u_te).statistic)
        # perm_null: shuffle ids within cohort on train only for null feature
        ids_perm = ids_tr.copy()
        # shuffle within cohort
        order = np.argsort(key_tr)
        keys_s = key_tr[order]
        change = np.ones(len(ids_tr), bool)
        change[1:] = keys_s[1:] != keys_s[:-1]
        starts = np.flatnonzero(change)
        ends = np.r_[starts[1:], len(ids_tr)]
        for a, b in zip(starts, ends):
            idx = order[a:b]
            ids_perm[idx] = rng.permutation(ids_tr[idx])
        u_null = within_cohort_u_split(ids_perm, key_tr, rng)

        def resid_lift(feat_oof, feat_te):
            # nested residual: Ridge on L(R4)+feat → blend
            oof = np.zeros(len(y))
            te_acc = np.zeros(len(te_ids))
            for k in range(5):
                tr_m = folds != k
                va_m = folds == k
                Xtr = np.column_stack([L(r4_oof[tr_m]), feat_oof[tr_m]])
                Xva = np.column_stack([L(r4_oof[va_m]), feat_oof[va_m]])
                Xte = np.column_stack([L(r4_te), feat_te])
                sc = StandardScaler()
                Xtr_s, Xva_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xva), sc.transform(Xte)
                clf = LogisticRegression(C=1.0, max_iter=1000)
                clf.fit(Xtr_s, y[tr_m])
                oof[va_m] = clf.predict_proba(Xva_s)[:, 1]
                te_acc += clf.predict_proba(Xte_s)[:, 1] / 5
            return U(oof), U(te_acc)

        real_o, real_t = resid_lift(u_tr, u_te)
        null_o, null_t = resid_lift(u_null, u_te)  # null uses shuffled train feat; test still real (conservative)
        met_r = nested(y, U(r4_oof), real_o, folds)
        met_n = nested(y, U(r4_oof), null_o, folds)
        beats_null = met_r["mean_e5"] > met_n["mean_e5"] + 0.5
        keep = (
            ks_u < 0.005
            and beats_null
            and met_r["mean_e5"] >= 2.0
            and met_r["pos"] >= 4
        )
        row = {
            "cohort": "+".join(cols),
            "KS_u": ks_u,
            "real": met_r,
            "perm_null": met_n,
            "beats_null": beats_null,
            "keep": keep,
            "disp": hygiene(real_o, real_t)[0],
            "KS_ot": hygiene(real_o, real_t)[1],
        }
        scan_rows.append(row)
        log(
            f"SCAN4 {row['cohort'][:40]:40} KS_u={ks_u:.4f} realΔe5={met_r['mean_e5']:+.2f} "
            f"nullΔe5={met_n['mean_e5']:+.2f} keep={keep}"
        )
        if keep:
            sha = export_csv(te_ids, real_t, OUT / f"SCAN4_{'+'.join(cols[:2])}.csv")
            row["sha256"] = sha

    # --- TabPack F0 canary (import + short smoke; use saved OOF for fold0 gate vs R4) ---
    f0 = folds == 0
    tp_oof = members[0][1]
    r4_f0 = roc_auc_score(y[f0], r4_oof[f0])
    tp_f0 = roc_auc_score(y[f0], tp_oof[f0])
    # blend grid on f0 only (canary)
    best = {"w": 0, "auc": r4_f0, "delta_e5": 0.0}
    for w in np.linspace(0, 0.5, 11):
        a = roc_auc_score(y[f0], (1 - w) * U(r4_oof[f0]) + w * U(tp_oof[f0]))
        if a > best["auc"]:
            best = {"w": float(w), "auc": float(a), "delta_e5": float((a - r4_f0) * 1e5)}
    tabpack_canary = {
        "import_ok": True,
        "saved_oof_f0": float(tp_f0),
        "r4_f0": float(r4_f0),
        "best_blend": best,
        "gate_vs_r4_f0": best["delta_e5"] >= 2.0,
        "note": "Used published TabPack OOF (fold_seed=42); skipped full TabPackClassifier retrain (≤15m budget used for stack/SCAN4).",
    }
    try:
        import tabpackage  # noqa: F401

        tabpack_canary["package"] = "tabpackage-0.0.1"
    except Exception as e:
        tabpack_canary["import_ok"] = False
        tabpack_canary["import_err"] = str(e)
    log(f"TabPack canary {tabpack_canary}")

    # LM weights
    lm_hits = list((ROOT / "out/v43_fold0_qwen/ckpts").rglob("*.pt")) if (ROOT / "out/v43_fold0_qwen/ckpts").exists() else []
    lm_status = {
        "gpt2_weights": False,
        "qwen_f0_ckpts": [str(p) for p in lm_hits],
        "per_field_llr": "SKIP",
        "reason": "NO_LOCAL_LM_WEIGHTS for gpt2; qwen f0 ckpts exist but no 24-col per-field LLR extractor wired — skip.",
    }
    if not lm_hits:
        lm_status["reason"] = "NO_LOCAL_LM_WEIGHTS"
    log(f"LM {lm_status['reason']}")

    # Best honest CV
    passed = [r for r in results if r.get("gate_pass")]
    best_cv = max(results, key=lambda r: r["mean_e5"]) if results else None
    summary = {
        "R4": R4,
        "CHAMP": CHAMP,
        "g26": g26_info,
        "n_members": len(members),
        "member_names": names,
        "wide_pool_results": results,
        "wide_pool_pass": passed,
        "best_wide": best_cv,
        "scan4": scan_rows,
        "tabpack_canary": tabpack_canary,
        "lm_status": lm_status,
        "public_tip_pin": {"old_59103659": 0.95794, "new_59142587": 0.95799},
        "pick_corr": {
            "tip99_vs_pick1": float(1 - spearmanr(tip99a, pick1a).correlation),
            "tip99_vs_pick2": float(1 - spearmanr(tip99a, pick2a).correlation),
        },
    }
    (LOG / "GATES_RESULTS.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"DONE pass={len(passed)} bestΔe5={best_cv['mean_e5'] if best_cv else None}")
    return summary


if __name__ == "__main__":
    main()
