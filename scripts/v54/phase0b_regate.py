#!/usr/bin/env python3
"""V54 Phase 0b — re-gate existing authentic OOFs vs champ + R4. NO_SUBMIT."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import ROOT, RUN, U, load_baselines, evaluate_candidate, write_json, update_state

NO_SUBMIT = True
assert NO_SUBMIT
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def load_oof(path: Path, n: int):
    if path.suffix == ".csv":
        df = pd.read_csv(path)
        col = [c for c in df.columns if c.lower() not in ("id", "index")][0]
        a = df[col].to_numpy(float)
    else:
        a = np.load(path)
        if a.ndim > 1:
            a = a.ravel()
        a = a.astype(float)
    if len(a) != n:
        raise ValueError(f"{path} len={len(a)} != {n}")
    if not np.isfinite(a).all():
        raise ValueError(f"{path} non-finite")
    return a


def main():
    log("Phase0b START")
    y = pd.read_csv(ROOT / "data/train.csv", usecols=["is_fraud"])["is_fraud"].to_numpy(int)
    champ, r4, folds = load_baselines()
    assert abs(roc_auc_score(y, champ) - 0.952652) < 1e-5
    assert abs(roc_auc_score(y, r4) - 0.952758) < 1e-5

    specs = [
        ("tabm_busyaprime", ROOT / "external/v37_busyaprime_own/tabm_oof.npy"),
        ("tabm_harvest_5f", ROOT / "preds/fast_gpu_harvest/oof_tabm_5f.npy"),
        ("tabm_harvest_5f_std", ROOT / "preds/fast_gpu_harvest/oof_tabm_5f_std.npy"),
        ("realmlp_dig", ROOT / "artifacts/realmlp_dig_oof.npy"),
        ("realmlp_v1", ROOT / "artifacts/realmlp_v1_oof.npy"),
        ("realmlp_te", ROOT / "artifacts/realmlp_te_oof.npy"),
        ("tabpfn_public", ROOT / "preds/public_tabpfn/pair_oof_tabpfn.csv"),
        ("tabpfn_100k", ROOT / "external/banks/sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs/pair_oof_tabpfn_100k.csv"),
        ("tabpfn_50k", ROOT / "external/banks/sadamtorres_ps-s6e11-tabpfn-gbdt-oof-test-pairs/pair_oof_tabpfn_50k.csv"),
    ]
    rows = []
    for name, path in specs:
        if not path.exists():
            log(f"MISSING {name}")
            continue
        try:
            o = load_oof(path, len(y))
        except Exception as e:
            log(f"SKIP {name}: {e}")
            continue
        log(f"eval {name}…")
        r = evaluate_candidate(y, o, champ, r4, folds, name=name)
        rows.append(r)
        b = r["best_blend"]
        log(
            f"  {name:22s} solo={r['solo_auc']:.5f} ρR4={r['rho_r4']:.3f} "
            f"blend_w{b['w']} vsR4={b['vs_r4_e5']:+.2f}e-5 pos={b['vs_r4_pos']} "
            f"vsChamp={b['vs_champ_e5']:+.2f} advance={r['advance_gate3']}"
        )
        np.save(RUN / "preds" / f"{name}_oof.npy", o.astype(np.float64))

    rows = sorted(rows, key=lambda r: -r["best_blend"]["vs_champ_e5"])
    write_json(RUN / "PHASE0B_REGATE.json", {
        "NO_SUBMIT": True,
        "n": len(rows),
        "results": rows,
        "best": rows[0] if rows else None,
        "elapsed_s": time.time() - T0,
    })
    update_state({"phase": "0b_done", "phase0b_best": rows[0]["name"] if rows else None})
    log(f"BEST {rows[0]['name'] if rows else None}")
    log("Phase0b DONE")


if __name__ == "__main__":
    main()
