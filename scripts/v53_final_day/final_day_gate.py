#!/usr/bin/env python3
"""S6E11 final-day leak-free gate vs 0.952652. Stage CSVs; research NO_SUBMIT flag in meta."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v53_final_day"
LOG = ROOT / "logs/v53"
OUT52 = ROOT / "out/v52_v53"
OUT.mkdir(parents=True, exist_ok=True)
LOG.mkdir(parents=True, exist_ok=True)
T0 = time.time()
QUAR = (
    "gb_soft_bag3", "idf_p3", "clean035", "v10_lgb_d3_bag5", "uid_catboost",
    "v41_d27_eb_zone", "fortress_v50", "cartoonist", "provenance_fail",
)
CHAMP = 0.952652


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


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


def hygiene(oof, te):
    return float(np.std(te) / (np.std(oof) + 1e-12)), float(ks_2samp(oof, te).statistic)


def load_arr(p: Path, n: int):
    if p.suffix == ".csv":
        df = pd.read_csv(p)
        col = [c for c in df.columns if c.lower() not in ("id",)][0]
        a = df[col].to_numpy(float)
    else:
        a = np.load(p)
        a = a.ravel().astype(float)
    if len(a) != n or not np.isfinite(a).all():
        raise ValueError(f"bad {p}")
    return a


def export_csv(te_ids, scores, path: Path):
    order = np.lexsort((te_ids, scores))
    out = np.empty(len(scores))
    out[order] = (np.arange(len(scores)) + 0.5) / len(scores)
    pd.DataFrame({"id": te_ids, "is_fraud": out}).to_csv(path, index=False)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    return out, h


def main():
    log("FINAL-DAY GATE START")
    y = pd.read_csv(ROOT / "data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(int)
    te_ids = pd.read_csv(ROOT / "data/sample_submission.csv")["id"].to_numpy()
    folds = np.load(OUT52 / "folds42.npy")
    base = np.load(OUT52 / "champ_zr_oof.npy")
    base_te = np.load(OUT52 / "champ_zr_test.npy")
    assert abs(roc_auc_score(y, base) - CHAMP) < 1e-5

    pick1 = pd.read_csv(ROOT / "submissions/tip_combine_2026-11-29/sub1_areeb95794_pct100.csv")
    pick1 = pick1.set_index("id").loc[te_ids, "is_fraud"].to_numpy()
    pick2 = pd.read_csv(ROOT / "out/v50_final2/pick2_honest_cv_zmodern_Zr_095265.csv")
    pick2 = pick2.set_index("id").loc[te_ids, "is_fraud"].to_numpy()

    # Candidate bank: known best + inventory top + residuals with test
    inv = json.loads((ROOT / "logs/v52/STAGE1_ASSET_INVENTORY.json").read_text())
    cands = []

    known = [
        ("R4_LOMO", OUT52 / "p1_best_oof.npy", OUT52 / "p1_best_test.npy"),
        ("I1_iter_best", OUT52 / "iter_best_oof.npy", OUT52 / "iter_best_test.npy"),
    ]
    for name, o, t in known:
        if o.exists() and t.exists():
            cands.append({"name": name, "oof": o, "test": t})

    for c in inv.get("pairs_top40", [])[:25]:
        low = c["name"].lower()
        if any(q in low for q in QUAR):
            continue
        if c["name"].startswith("._"):
            continue
        cands.append({"name": c["name"], "oof": Path(c["oof"]), "test": Path(c["test"])})

    # residual blends: champ + w * U(resid)
    resid_specs = [
        ("cb_native_ctr4_resid", ROOT / "preds/cb_native_ctr4_5f/cb_native_ctr4_5f_resid_oof.npy",
         ROOT / "preds/cb_native_ctr4_5f/cb_native_ctr4_5f_resid_test.npy"),
        ("own_p24_keyres", ROOT / "preds/own_p24_keyres_delta_oof.npy", ROOT / "preds/own_p24_keyres_delta_test.npy"),
        ("v10_ridge_resid", ROOT / "preds/v10_transductive_bulsah/v10_ridge_resid_oof.npy",
         ROOT / "preds/v10_transductive_bulsah/v10_ridge_resid_test.npy"),
    ]

    rows = []
    staged = []

    def eval_pair(name, oof, te, kind="direct"):
        g = nested(y, base, oof, folds)
        disp, ks = hygiene(oof, te)
        rho1 = float(1 - spearmanr(U(pick1), U(te)).correlation)
        rho2 = float(1 - spearmanr(U(pick2), U(te)).correlation)
        gate = (
            g["mean_e5"] >= 5.0
            and g["pos"] >= 4
            and 0.90 <= disp <= 1.10
            and ks < 0.05
            and len(te) == 299984
        )
        row = {
            "name": name, "kind": kind, "oof_auc": g["oof_auc"], "mean_e5": g["mean_e5"],
            "pos": g["pos"], "sf": g["sf"], "folds_e5": g["folds_e5"],
            "boot_ci95_e5": g["boot_ci95_e5"], "disp": disp, "KS": ks,
            "one_minus_rho_pick1": rho1, "one_minus_rho_pick2": rho2, "gate_pass": gate,
        }
        log(f"  {name[:48]:48s} Δe5={g['mean_e5']:+7.2f} pos={g['pos']}/5 sf={g['sf']:2d} "
            f"disp={disp:.4f} KS={ks:.4f} gate={gate}")
        return row, gate

    # direct candidates
    seen = set()
    for c in cands:
        key = str(c["oof"])
        if key in seen or not Path(c["oof"]).exists() or not Path(c["test"]).exists():
            continue
        if Path(c["oof"]).name.startswith("._"):
            continue
        seen.add(key)
        try:
            oof = load_arr(Path(c["oof"]), len(y))
            te = load_arr(Path(c["test"]), len(te_ids))
        except Exception as e:
            log(f"  SKIP {c['name']}: {e}")
            continue
        # skip near-identical to champ clones named z_modern
        if "z_modern" in c["name"] and abs(roc_auc_score(y, oof) - 0.952598) < 1e-5:
            continue
        row, gate = eval_pair(c["name"], oof, te, "direct")
        rows.append(row)
        if gate:
            path = OUT / f"STAGE_{c['name'][:60]}.csv"
            _, h = export_csv(te_ids, te, path)
            staged.append({**row, "path": str(path), "sha256": h})

    # residual injections
    for name, po, pt in resid_specs:
        if not (po.exists() and pt.exists()) or po.name.startswith("._"):
            continue
        try:
            ro, rt = load_arr(po, len(y)), load_arr(pt, len(te_ids))
        except Exception:
            continue
        for w in (0.05, 0.10, 0.15):
            oof = U(U(base) + w * U(ro))
            te = U(U(base_te) + w * U(rt))
            row, gate = eval_pair(f"resid_{name}_w{w}", oof, te, "residual")
            rows.append(row)
            if gate:
                path = OUT / f"STAGE_resid_{name}_w{w}.csv"
                _, h = export_csv(te_ids, te, path)
                staged.append({**row, "path": str(path), "sha256": h})

    # R4 vs I1 head-to-head already included; ensure R4 staged if gate
    rows = sorted(rows, key=lambda r: -r["mean_e5"])
    staged = sorted(staged, key=lambda r: -r["mean_e5"])

    report = {
        "NO_SUBMIT_research": True,
        "champion": CHAMP,
        "n_evaluated": len(rows),
        "n_gate_pass": len(staged),
        "top15": rows[:15],
        "staged": staged,
        "best": rows[0] if rows else None,
        "best_staged": staged[0] if staged else None,
        "elapsed_s": time.time() - T0,
        "final2_untouched": ["59103659", "59113526"],
    }
    (LOG / "FINAL_DAY_GATE.json").write_text(json.dumps(report, indent=2))

    md = [
        "# Final-Day Research Summary",
        "",
        f"**Champion OOF:** {CHAMP}",
        f"**Evaluated:** {len(rows)} · **Gate-pass staged:** {len(staged)}",
        f"**Final-2 untouched:** 59103659, 59113526",
        "",
        "## Top candidates vs 0.952652",
        "",
        "| name | OOF | Δe5 | pos | sf | disp | KS | gate |",
        "|------|-----|-----|-----|----|------|----|------|",
    ]
    for r in rows[:20]:
        md.append(
            f"| `{r['name'][:40]}` | {r['oof_auc']:.6f} | {r['mean_e5']:+.2f} | {r['pos']}/5 | "
            f"{r['sf']}/25 | {r['disp']:.4f} | {r['KS']:.4f} | {r['gate_pass']} |"
        )
    md += ["", "## Staged CSVs (`out/v53_final_day/`)", ""]
    if not staged:
        md.append("_None passed gate._")
    for s in staged:
        md.append(
            f"- **{s['name']}** OOF {s['oof_auc']:.6f} (Δ{s['mean_e5']:+.2f}e-5) → `{s['path']}` sha `{s['sha256'][:16]}…`"
        )
    md += [
        "",
        "## Submit decision input",
        "",
        f"- Best staged OOF: **{staged[0]['oof_auc']:.6f}**" if staged else "- No staged candidate",
        f"- Beats champion 0.952652: **{staged[0]['oof_auc'] > CHAMP if staged else False}**",
        "- Final-2 selections are NOT modified by a new LB submit.",
        "",
    ]
    (LOG / "FINAL_DAY_RESEARCH_SUMMARY.md").write_text("\n".join(md) + "\n")
    log(f"BEST {rows[0]['name'] if rows else None} staged={len(staged)}")
    log("DONE")


if __name__ == "__main__":
    main()
