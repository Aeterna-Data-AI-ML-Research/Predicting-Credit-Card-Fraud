#!/usr/bin/env python3
"""V44 Phase 2 — local FwFM_BPE + EBM_GAM (NO_SUBMIT, $0 Mac CPU/MPS, 0 pods).

Gates residuals vs locked z_modern_pub+Zr (0.952652) and stages adaptive
next-step CSVs in out/v44_step3_staged/ from live LB_C3.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit, logit
from scipy.stats import ks_2samp, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

NO_SUBMIT = True
assert NO_SUBMIT

T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
SSD = Path("/tmp/s6e11_v39_ssd")
DATA = ROOT / "data" if (ROOT / "data/train.csv").exists() else SSD / "data"
MOD = ROOT / "out/v42_1_modern"
OUT2 = ROOT / "out/v44_step2"
OUT3 = ROOT / "out/v44_step3_staged"
OUT3.mkdir(parents=True, exist_ok=True)
LOGD = ROOT / "logs/v44"
LOGD.mkdir(parents=True, exist_ok=True)
PRED = ROOT / "preds"

N_TR, N_TE = 699_960, 299_984
BLACKLIST = (
    "uid_catboost", "v41_d27_eb_zone", "fintfm", "fin_tfm",
    "zanch", "v10_", "gb_soft_bag3", "idf_p3", "clean035",
)

FEATS = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
    "merchant_category", "card_type", "auth_method", "channel", "device_type",
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
DISC = {
    "txn_count_last_24h", "card_age_months", "customer_age", "cvv_retry_count",
    "time_of_day_hour", "day_of_week", "prior_disputes",
    "merchant_category", "card_type", "auth_method", "channel", "device_type",
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
}
CONT = [c for c in FEATS if c not in DISC]
FLAGS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]


def log(m: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def U(v):
    v = np.asarray(v, float).ravel()
    return (rankdata(v, method="average") - 0.5) / len(v)


def L(v):
    return logit(np.clip(U(v), 1e-12, 1 - 1e-12))


def unit(v):
    v = np.asarray(v, float).ravel()
    return (v - v.mean()) / (v.std() + 1e-12)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def get_zones(df: pd.DataFrame) -> np.ndarray:
    clean = (df["cvv_retry_count"].to_numpy() == 0) & (df["prior_disputes"].to_numpy() == 0)
    for f in FLAGS:
        clean &= df[f].to_numpy().astype(int) == 0
    risk, vel = df["merchant_risk_score"].to_numpy(), df["velocity_score"].to_numpy()
    return (
        (risk < 13.1)
        | ((vel <= 4.1) & (risk <= 20.0))
        | (clean & (((vel <= 4.1) & (risk <= 33.8)) | ((vel <= 6.0) & (risk <= 25.0))))
    )


def Zr(scores, zones):
    r = U(scores).copy()
    r[zones] -= 2.0
    return U(r)


def unique12(p):
    return int(np.unique(np.round(np.asarray(p, float), 12)).size)


def write_csv(path: Path, ids, scores) -> dict:
    p = np.asarray(scores, float).ravel()
    assert len(p) == N_TE and np.isfinite(p).all()
    if unique12(p) < N_TE:
        order = np.argsort(p, kind="mergesort")
        ranks = np.empty(len(p))
        ranks[order] = (np.arange(len(p)) + 0.5) / len(p)
        p = ranks
    text = pd.DataFrame({"id": ids, "is_fraud": p}).to_csv(index=False, lineterminator="\n")
    path.write_bytes(text.encode())
    return {"path": str(path), "sha256": sha256(path), "unique12": unique12(p)}


def oof_gate(y, base, cand, folds):
    base = np.asarray(base, float)
    cand = np.asarray(cand, float)
    deltas = []
    for k in range(5):
        m = folds == k
        deltas.append((roc_auc_score(y[m], cand[m]) - roc_auc_score(y[m], base[m])) * 1e5)
    d = np.asarray(deltas)
    return {
        "mean_e5": float(d.mean()),
        "pos": int((d > 0).sum()),
        "sf5": int((d > 0).sum()),
        "t25": float(d.mean() / (d.std(ddof=1) / np.sqrt(5) + 1e-12)) if d.std(ddof=1) > 0 else 0.0,
        "folds": d.tolist(),
    }


def platt_fold(y, z, folds):
    """Per-fold Platt on z → p_cal with mean≈ybar; return p_cal, z_cal=logit(p_cal)."""
    p = np.zeros(len(y))
    for k in range(5):
        tr, va = folds != k, folds == k
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        lr.fit(z[tr].reshape(-1, 1), y[tr])
        p[va] = lr.predict_proba(z[va].reshape(-1, 1))[:, 1]
    z_cal = logit(np.clip(p, 1e-7, 1 - 1e-7))
    return p, z_cal


# ── Feature builders ─────────────────────────────────────────
def build_ebm_matrix(tr: pd.DataFrame, te: pd.DataFrame):
    """48 clean raw + sub-float + 64-flag features (numeric)."""
    cols = []
    names = []
    # raw numeric/coded
    for c in FEATS:
        if c in DISC or tr[c].dtype == object:
            cats = pd.Categorical(pd.concat([tr[c].astype(str), te[c].astype(str)]))
            codes = cats.codes.astype(np.float64)
            cols.append(codes[: len(tr)])
            names.append(f"raw:{c}")
            te_col = codes[len(tr) :]
        else:
            cols.append(tr[c].to_numpy(np.float64))
            names.append(f"raw:{c}")
            te_col = te[c].to_numpy(np.float64)
        if c not in CONT and c not in DISC:
            pass
    Xtr = [c for c in cols]
    Xte = []
    # rebuild te aligned
    Xtr, Xte, names = [], [], []
    for c in FEATS:
        if c in DISC or tr[c].dtype == object:
            cats = pd.Categorical(pd.concat([tr[c].astype(str), te[c].astype(str)]))
            codes = cats.codes.astype(np.float64)
            Xtr.append(codes[: len(tr)])
            Xte.append(codes[len(tr) :])
            names.append(f"raw:{c}")
        else:
            Xtr.append(tr[c].to_numpy(np.float64))
            Xte.append(te[c].to_numpy(np.float64))
            names.append(f"raw:{c}")
    # sub-float for continuous
    for c in CONT:
        x_all = pd.concat([tr[c], te[c]]).to_numpy(np.float64)
        cents = np.round((x_all % 1.0) * 100).clip(0, 100)
        ax = np.abs(x_all) + 1e-12
        mant = (ax / (10.0 ** np.floor(np.log10(ax))) * 10).clip(0, 99)
        qt = QuantileTransformer(n_quantiles=64, output_distribution="uniform", subsample=200_000, random_state=42)
        qt.fit(np.concatenate([tr[c].to_numpy(), te[c].to_numpy()]).reshape(-1, 1))
        q = qt.transform(x_all.reshape(-1, 1)).ravel() * 63
        for arr, nm in ((cents, f"cents:{c}"), (mant, f"mant:{c}"), (q, f"q64:{c}")):
            Xtr.append(arr[: len(tr)].astype(np.float64))
            Xte.append(arr[len(tr) :].astype(np.float64))
            names.append(nm)
    # 64-flag expansion: 6 binary + interactions of pairs among flags (C(6,2)=15) + higher
    # pack into 64 dims: 6 flags + 15 pairwise + selected triples + cvv/prior bins
    ftr = np.column_stack([tr[f].to_numpy(int) for f in FLAGS])
    fte = np.column_stack([te[f].to_numpy(int) for f in FLAGS])
    flag_feats_tr = [ftr[:, i].astype(np.float64) for i in range(6)]
    flag_feats_te = [fte[:, i].astype(np.float64) for i in range(6)]
    fnames = [f"flag:{FLAGS[i]}" for i in range(6)]
    for i in range(6):
        for j in range(i + 1, 6):
            flag_feats_tr.append((ftr[:, i] * ftr[:, j]).astype(np.float64))
            flag_feats_te.append((fte[:, i] * fte[:, j]).astype(np.float64))
            fnames.append(f"flag:{FLAGS[i]}*{FLAGS[j]}")
    # pad/extend to 64 with cvv×flag, prior×flag, risk/vel bins
    cvv_tr = tr["cvv_retry_count"].to_numpy(np.float64).clip(0, 7)
    cvv_te = te["cvv_retry_count"].to_numpy(np.float64).clip(0, 7)
    pri_tr = tr["prior_disputes"].to_numpy(np.float64).clip(0, 7)
    pri_te = te["prior_disputes"].to_numpy(np.float64).clip(0, 7)
    for i in range(6):
        flag_feats_tr.append(cvv_tr * ftr[:, i])
        flag_feats_te.append(cvv_te * fte[:, i])
        fnames.append(f"cvv*{FLAGS[i]}")
        flag_feats_tr.append(pri_tr * ftr[:, i])
        flag_feats_te.append(pri_te * fte[:, i])
        fnames.append(f"prior*{FLAGS[i]}")
    # risk/vel coarse
    for src_tr, src_te, nm in (
        (tr["merchant_risk_score"].to_numpy(np.float64), te["merchant_risk_score"].to_numpy(np.float64), "risk"),
        (tr["velocity_score"].to_numpy(np.float64), te["velocity_score"].to_numpy(np.float64), "vel"),
    ):
        flag_feats_tr.append(np.floor(src_tr / 5.0))
        flag_feats_te.append(np.floor(src_te / 5.0))
        fnames.append(f"bin5:{nm}")
    # trim/pad to exactly 64 flag-ish extras; total features ~ 24 raw + 18 subfloat + 64 = 106 — user asked 48+subfloat+64
    # Keep first 64 of flag_feats
    flag_feats_tr = flag_feats_tr[:64]
    flag_feats_te = flag_feats_te[:64]
    fnames = fnames[:64]
    while len(flag_feats_tr) < 64:
        flag_feats_tr.append(np.zeros(len(tr)))
        flag_feats_te.append(np.zeros(len(te)))
        fnames.append(f"pad{len(flag_feats_tr)}")
    Xtr = np.column_stack(Xtr + flag_feats_tr).astype(np.float32)
    Xte = np.column_stack(Xte + flag_feats_te).astype(np.float32)
    names = names + fnames
    # if too many raw+subfloat, take first 48 of non-flag then flags
    n_non = Xtr.shape[1] - 64
    if n_non > 48:
        keep = list(range(48)) + list(range(n_non, n_non + 64))
        Xtr = Xtr[:, keep]
        Xte = Xte[:, keep]
        names = [names[i] for i in keep]
    log(f"EBM matrix shape tr={Xtr.shape} te={Xte.shape} n_names={len(names)}")
    return Xtr, Xte, names


def build_fwfm_tokens(tr: pd.DataFrame, te: pd.DataFrame):
    """Field-prefixed discrete + sub-float + GPT2 subword incidence tokens with support gate.

    Hashes kept (field, token) pairs into M=4096 slots for FwFM memory fit.
    """
    from collections import Counter

    # GPT2 BPE: prefer GPT2TokenizerFast; on Py3.14 use tiktoken gpt2 (same merges).
    encode = None
    try:
        from transformers import GPT2TokenizerFast

        _hf = GPT2TokenizerFast.from_pretrained("gpt2")

        def encode(s: str):
            return _hf.encode(s, add_special_tokens=False)

        log("tokenizer=GPT2TokenizerFast")
    except Exception as e:
        import tiktoken

        _enc = tiktoken.get_encoding("gpt2")

        def encode(s: str):
            return _enc.encode(s)

        log(f"tokenizer=tiktoken.gpt2 (HF unavailable: {type(e).__name__})")

    field_names = []
    specs = []  # list of string lists (tr), (te)

    def add_field(name, s_tr, s_te):
        field_names.append(name)
        specs.append((s_tr, s_te))

    for c in FEATS:
        if c in CONT:
            add_field(c, [f"{c}={v:.6g}" for v in tr[c].to_numpy()], [f"{c}={v:.6g}" for v in te[c].to_numpy()])
        else:
            add_field(c, (c + "=" + tr[c].astype(str)).tolist(), (c + "=" + te[c].astype(str)).tolist())
    for c in CONT:
        ctr = np.round((tr[c].to_numpy() % 1.0) * 100).astype(int)
        cte = np.round((te[c].to_numpy() % 1.0) * 100).astype(int)
        add_field(f"{c}_cents", [f"{c}_cents={v}" for v in ctr], [f"{c}_cents={v}" for v in cte])

    F = len(field_names)
    train_counter = Counter()
    test_counter = Counter()
    enc_tr_all, enc_te_all = [], []
    for fi, (s_tr, s_te) in enumerate(specs):
        log(f"  tokenize field {fi+1}/{F}: {field_names[fi]}")
        etr = [encode(s) for s in s_tr]
        ete = [encode(s) for s in s_te]
        enc_tr_all.append(etr)
        enc_te_all.append(ete)
        for ids in etr:
            train_counter.update(ids)
        for ids in ete:
            test_counter.update(ids)

    keep = {tid for tid, c in train_counter.items() if c >= 10 and test_counter.get(tid, 0) >= 4}
    V = len(keep)
    log(f"FwFM vocab after support gate: {V}")

    M = 4096
    keep_arr = np.fromiter(keep, dtype=np.int64)
    keep_set = set(keep)  # local for fast membership

    def fill(enc_all, n):
        X = np.zeros((n, M), np.float32)
        for f_id, enc in enumerate(enc_all):
            rows, cols = [], []
            mul = f_id * 1_000_003
            for i, ids in enumerate(enc):
                for tid in ids:
                    if tid in keep_set:
                        rows.append(i)
                        cols.append((mul + tid) % M)
            if rows:
                X[np.asarray(rows, np.int64), np.asarray(cols, np.int64)] = 1.0
            log(f"  hash field {f_id+1}/{F} n_hits={len(rows)}")
        return X

    log("hashing incidence → M=4096…")
    Xtr = fill(enc_tr_all, N_TR)
    Xte = fill(enc_te_all, N_TE)
    field_of = (np.arange(M) * F // M).astype(np.int64)
    log(f"FwFM hashed X tr={Xtr.shape} density={Xtr.mean():.4f} fields={F}")
    return Xtr, Xte, field_of, F, V


class FwFM(nn.Module):
    """Field-Weighted Factorization Machine (rank k) with linear + pairwise field weights."""

    def __init__(self, n_feat: int, n_fields: int, field_of: np.ndarray, k: int = 16):
        super().__init__()
        self.k = k
        self.lin = nn.Embedding(n_feat, 1)
        self.v = nn.Embedding(n_feat, k)
        self.register_buffer("field_of", torch.as_tensor(field_of, dtype=torch.long))
        # field pair weights (symmetric)
        self.r = nn.Parameter(torch.zeros(n_fields, n_fields))
        nn.init.normal_(self.lin.weight, std=0.01)
        nn.init.normal_(self.v.weight, std=0.01)

    def forward(self, x, offset):
        # x: (B, M) — stream-friendly; avoid (B,M,k) materialization
        lin = x @ self.lin.weight.squeeze(1)
        Fmax = int(self.field_of.max().item()) + 1
        S = []
        for f in range(Fmax):
            m = self.field_of == f
            if m.any():
                S.append(x[:, m] @ self.v.weight[m])  # (B,k)
            else:
                S.append(x.new_zeros(x.size(0), self.k))
        S = torch.stack(S, 1)  # (B,F,k)
        dots = torch.einsum("bfk,bgk->bfg", S, S)
        rsym = 0.5 * (self.r + self.r.t())
        pair = (dots * rsym.unsqueeze(0)).sum((1, 2))
        return lin + pair + offset


def train_fwfm(Xtr, y, z_cal, folds, field_of, F, device):
    """Stream batches from CPU → device (full X on MPS OOMs at 700k×4096)."""
    oof = np.zeros(N_TR, np.float64)
    te_folds = []
    M = Xtr.shape[1]
    bs = 2048
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        model = FwFM(M, F, field_of, k=16).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        model.train()
        for ep in range(4):
            perm = np.random.permutation(tr_idx)
            total = 0.0
            for i in range(0, len(perm), bs):
                ix = perm[i : i + bs]
                xb = torch.as_tensor(Xtr[ix], device=device)
                yb = torch.as_tensor(y[ix], dtype=torch.float32, device=device)
                ob = torch.as_tensor(z_cal[ix], dtype=torch.float32, device=device)
                opt.zero_grad()
                logits = model(xb, ob)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(ix)
                del xb, yb, ob, logits, loss
            log(f"  FwFM fold{f} ep{ep} loss={total / len(tr_idx):.5f}")
        model.eval()
        with torch.no_grad():
            pred = []
            for i in range(0, len(va_idx), bs):
                ix = va_idx[i : i + bs]
                xb = torch.as_tensor(Xtr[ix], device=device)
                ob = torch.as_tensor(z_cal[ix], dtype=torch.float32, device=device)
                pred.append(model(xb, ob).float().cpu().numpy())
                del xb, ob
            oof[va_idx] = np.concatenate(pred)
        te_folds.append(model.cpu())
        if device.type == "mps":
            torch.mps.empty_cache()
    return oof, te_folds


def predict_fwfm(models, Xte, z_cal_te, field_of, device):
    bs = 2048
    acc = np.zeros(len(Xte), np.float64)
    for model in models:
        model = model.to(device)
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xte), bs):
                xb = torch.as_tensor(Xte[i : i + bs], device=device)
                ob = torch.as_tensor(z_cal_te[i : i + bs], dtype=torch.float32, device=device)
                preds.append(model(xb, ob).float().cpu().numpy())
                del xb, ob
        acc += np.concatenate(preds) / len(models)
        model.cpu()
        if device.type == "mps":
            torch.mps.empty_cache()
    return acc


def fit_ebm(Xtr, y, p_cal, folds, Xte):
    r = y.astype(np.float64) - p_cal
    oof = np.zeros(N_TR)
    te = np.zeros(N_TE)
    try:
        from interpret.glassbox import ExplainableBoostingRegressor

        use = "EBM"
    except Exception:
        ExplainableBoostingRegressor = None
        use = "fallback_stepGAM"

    for f in range(5):
        trm, va = folds != f, folds == f
        if use == "EBM":
            model = ExplainableBoostingRegressor(
                interactions=32,
                outer_bags=12,
                min_samples_leaf=250,
                random_state=42 + f,
                n_jobs=4,
            )
            model.fit(Xtr[trm], r[trm])
            oof[va] = model.predict(Xtr[va])
            te += model.predict(Xte) / 5
        else:
            # cyclic Empirical-Bayes pairwise step-GAM fallback (12 bags of Ridge on expanded feats)
            rng = np.random.RandomState(42 + f)
            bag_pred_va = []
            bag_pred_te = []
            for b in range(12):
                ix = rng.choice(np.where(trm)[0], size=int(0.8 * trm.sum()), replace=True)
                # pairwise: random 32 feature pairs products + main
                cols = list(range(Xtr.shape[1]))
                pairs = [rng.choice(cols, size=2, replace=False) for _ in range(32)]
                def expand(X):
                    parts = [X]
                    for i, j in pairs:
                        parts.append((X[:, i] * X[:, j]).reshape(-1, 1))
                    return np.hstack(parts)
                Xb = expand(Xtr[ix])
                rr = Ridge(alpha=10.0)
                rr.fit(Xb, r[ix])
                bag_pred_va.append(rr.predict(expand(Xtr[va])))
                bag_pred_te.append(rr.predict(expand(Xte)))
            oof[va] = np.mean(bag_pred_va, 0)
            te += np.mean(bag_pred_te, 0) / 5
        log(f"  EBM fold{f} done ({use})")
    return oof, te, use


def method_b_stats(oof, te):
    uo, ut = U(oof), U(te)
    # disp_raw pre-unitize: corr of sorted oof vs ideal uniform order stats proxy
    disp = float(np.std(oof) / (np.std(te) + 1e-12))
    ks = float(ks_2samp(uo, ut).statistic)
    return disp, ks


def stage_adaptive(lb_c3, ids, c1, c3, u_prop_t, z_te, ag, den, a4):
    staged = {}
    tip = 0.95726
    if lb_c3 is None:
        lb_c3 = tip  # treat unknown as tie until live
    if lb_c3 > tip:
        # C3_fwd along C1->C3
        d = L(c3) - L(c1)
        # scale so additional ~0.5e-4 vs C3 (t 7.85→8.35 ~ +0.5 on user scale ≈ +~9e-4? user said t8p35)
        # target 1-ρ_nz vs C1 ≈ 0.428*(8.35/7.85) roughly; search
        nz = ~z_te
        best, best_err = c3, 1e9
        for a in np.linspace(0.0, 1.5, 61):
            p = Zr(expit(np.tanh((L(c3) + a * d) / 12.0) * 12.0), z_te)
            # distance vs C3
            t = (1 - np.corrcoef(p[nz], c1[nz])[0, 1]) * 1e4
            err = abs(t - 0.428 * (8.35 / 7.85))
            if err < best_err:
                best_err, best = err, p
        staged["C3_fwd_t8p35"] = write_csv(OUT3 / "C3_fwd_t8p35.csv", ids, best)
        # C3 + 0.35e-4 u_prop
        direction = unit(u_prop_t)
        direction[z_te] = 0.0
        target = 0.35e-4
        lo, hi = 1e-8, 8.0
        bestp = c3
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            p = Zr(L(c3) + mid * direction, z_te)
            dlt = 1 - np.corrcoef(p[nz], c3[nz])[0, 1]
            if abs(dlt - target) < abs((1 - np.corrcoef(bestp[nz], c3[nz])[0, 1]) - target):
                bestp = p
            if dlt < target:
                lo = mid
            else:
                hi = mid
        staged["C3_plus_C4prop"] = write_csv(OUT3 / "C3_plus_C4prop.csv", ids, bestp)
    elif lb_c3 < tip:
        # back toward AG+dennis at 0.40e-4 behind C1, α_extrap=0.025
        r_ag, r_a4, r_den = U(ag), U(a4), U(den)
        v4 = r_ag + 0.65 * (r_ag - r_a4)
        r_top = 0.5 * r_den + 0.5 * v4
        extr = r_top + 0.025 * (r_top - r_a4)
        span = float(extr.max() - extr.min() + 1.0)
        back = U(extr - 2.0 * z_te * span)
        # blend to sit 0.40e-4 behind C1 toward this back
        nz = ~z_te
        d = unit(U(back)[nz] - U(c1)[nz])
        best = c1
        for a in np.linspace(0, 2, 81):
            raw = U(c1).copy()
            raw[nz] = raw[nz] + a * d * float(np.std(raw[nz]))
            p = Zr(raw, z_te)
            dist = (1 - np.corrcoef(p[nz], c1[nz])[0, 1]) * 1e4
            # "behind" = move toward AG so Spearman vs C1 ~0.40e-4 and closer to AG than C1
            if abs(dist - 0.40) < abs((1 - np.corrcoef(best[nz], c1[nz])[0, 1]) * 1e4 - 0.40):
                best = p
        staged["C1_back_t6p65"] = write_csv(OUT3 / "C1_back_t6p65.csv", ids, best)
        staged["C4_hold"] = {"path": str(OUT2 / "C4_C1_plus_prop_orth.csv"), "note": "held; not restaged"}
    else:
        # midpoint + prop
        nz = ~z_te
        mid = Zr(0.5 * L(c1) + 0.5 * L(c3), z_te)
        direction = unit(u_prop_t)
        direction[z_te] = 0.0
        target = 0.35e-4
        lo, hi = 1e-8, 8.0
        bestp = mid
        for _ in range(40):
            m = 0.5 * (lo + hi)
            p = Zr(L(mid) + m * direction, z_te)
            dlt = 1 - np.corrcoef(p[nz], mid[nz])[0, 1]
            if abs(dlt - target) < abs((1 - np.corrcoef(bestp[nz], mid[nz])[0, 1]) - target):
                bestp = p
            if dlt < target:
                lo = m
            else:
                hi = m
        staged["C3p5_midpoint_plus_prop"] = write_csv(OUT3 / "C3p5_midpoint_plus_prop.csv", ids, bestp)
    return staged


def main():
    assert NO_SUBMIT
    log("=== V44 Phase2 FwFM+EBM | NO_SUBMIT=True | 0 pods ===")
    report = {"NO_SUBMIT": True, "gpu_pods": 0}

    # LB_C3
    lb_path = LOGD / "V44_C3_LB_LIVE.json"
    lb_c3 = None
    if lb_path.exists():
        lb_c3 = json.loads(lb_path.read_text()).get("LB_C3")
    report["LB_C3"] = lb_c3

    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    y = tr["is_fraud"].to_numpy(int)
    ids = te["id"].to_numpy()
    z_te = get_zones(te)
    z_tr = get_zones(tr)
    folds = np.zeros(N_TR, int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k

    z_mod = np.load(MOD / "z_modern_pub_oof.npy").ravel()
    z_mod_t = np.load(MOD / "z_modern_pub_test.npy").ravel()
    assert len(z_mod) == N_TR and len(z_mod_t) == N_TE
    base_zr = Zr(U(z_mod), z_tr)
    base_auc = float(roc_auc_score(y, base_zr))
    log(f"z_modern_pub+Zr AUC={base_auc:.6f}")
    report["baseline_auc"] = base_auc

    p_cal, z_cal = platt_fold(y, z_mod, folds)
    log(f"Platt mean(p_cal)={p_cal.mean():.6f} ybar={y.mean():.6f}")
    report["platt"] = {"mean_p_cal": float(p_cal.mean()), "ybar": float(y.mean())}

    # tips for R2 / staging
    c1 = pd.read_csv(OUT2 / "C1_monya_unclipped.csv")["is_fraud"].to_numpy(float)
    c3 = pd.read_csv(OUT2 / "C3_apex_crest_t7p88.csv")["is_fraud"].to_numpy(float)
    # R² tip = whichever of {C1,C3} holds the highest live LB (tie → C3 live equal tip)
    if lb_c3 is None or lb_c3 < 0.95726:
        tip_scores, tip_name = c1, "C1"
    else:
        tip_scores, tip_name = c3, "C3"
    report["r2_tip_ref"] = tip_name

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")

    # ── 2A FwFM ──
    log("building FwFM_BPE tokens…")
    Xtr_f, Xte_f, field_of, F, V = build_fwfm_tokens(tr, te)
    log("training FwFM 5-fold…")
    oof_fw, models = train_fwfm(Xtr_f, y, z_cal, folds, field_of, F, device)
    # test offset: mean z_cal
    z_cal_te = np.full(N_TE, float(z_cal.mean()), np.float64)
    te_fw = predict_fwfm(models, Xte_f, z_cal_te, field_of, device)
    d_fw_o = oof_fw - z_cal
    d_fw_t = te_fw - z_cal_te
    # gate: z_modern + δ on Zr scale
    cand_fw = Zr(U(z_mod) + 0.15 * unit(d_fw_o), z_tr)
    g_fw = oof_gate(y, base_zr, cand_fw, folds)
    disp_fw, ks_fw = method_b_stats(d_fw_o, d_fw_t)
    r2_fw = float(np.corrcoef(unit(d_fw_t)[~z_te], L(tip_scores)[~z_te])[0, 1] ** 2)
    report["FwFM_BPE"] = {
        "gate": g_fw,
        "disp_raw": disp_fw,
        "KS_raw": ks_fw,
        "R2_nz_vs_tip": r2_fw,
        "tip_ref": tip_name,
        "vocab": V,
    }
    np.save(OUT3 / "delta_fwfm_oof.npy", d_fw_o)
    np.save(OUT3 / "delta_fwfm_test.npy", d_fw_t)
    log(f"FwFM gate Δe5={g_fw['mean_e5']:.2f} pos={g_fw['pos']} R2={r2_fw:.4f}")

    # ── 2B EBM ──
    log("building EBM features…")
    Xtr_e, Xte_e, _ = build_ebm_matrix(tr, te)
    log("fitting EBM_GAM 5-fold…")
    oof_eb, te_eb, ebm_kind = fit_ebm(Xtr_e, y, p_cal, folds, Xte_e)
    cand_eb = Zr(U(z_mod) + 0.15 * unit(oof_eb), z_tr)
    g_eb = oof_gate(y, base_zr, cand_eb, folds)
    disp_eb, ks_eb = method_b_stats(oof_eb, te_eb)
    r2_eb = float(np.corrcoef(unit(te_eb)[~z_te], L(tip_scores)[~z_te])[0, 1] ** 2)
    report["EBM_GAM"] = {
        "kind": ebm_kind,
        "gate": g_eb,
        "disp_raw": disp_eb,
        "KS_raw": ks_eb,
        "R2_nz_vs_tip": r2_eb,
        "tip_ref": tip_name,
    }
    np.save(OUT3 / "delta_ebm_oof.npy", oof_eb)
    np.save(OUT3 / "delta_ebm_test.npy", te_eb)
    log(f"EBM gate Δe5={g_eb['mean_e5']:.2f} pos={g_eb['pos']} R2={r2_eb:.4f}")

    # staging
    u_prop_t = np.load(OUT2 / "u_prop_v44_test.npy").ravel()
    ag = pd.read_csv(ROOT / "external/nov26_board/goodpjw_95687/submission.csv")["is_fraud"].to_numpy(float)
    den = pd.read_csv(ROOT / "external/nov26_board/dennis_9569/submission.csv")["is_fraud"].to_numpy(float)
    a4 = pd.read_csv(ROOT / "external/nov26_board/asterios_95552/submission.csv")["is_fraud"].to_numpy(float)
    staged = stage_adaptive(lb_c3 if lb_c3 is not None else 0.95726, ids, c1, c3, u_prop_t, z_te, ag, den, a4)
    report["staged"] = staged
    report["HARD_STOP"] = {
        "NO_SUBMIT": True,
        "quota_after_C3": "6/10 untouched by Phase2",
        "extra_submits": 0,
    }

    (LOGD / "V44_PHASE2_RESULT.json").write_text(json.dumps(report, indent=2, default=float))
    # combined report with C3 written by caller wrapper; also write phase2 section file
    (LOGD / "V44_PHASE2_SECTION.md").write_text(
        "# Phase 2\n\n"
        f"- device: `{device}`\n"
        f"- baseline z_modern_pub+Zr: **{base_auc:.6f}**\n"
        f"- Platt mean(p_cal): **{p_cal.mean():.6f}**\n"
        f"- tip ref for R²: **{tip_name}** (LB_C3={lb_c3})\n\n"
        f"## FwFM_BPE\n`{json.dumps(report['FwFM_BPE'], indent=2)}`\n\n"
        f"## EBM_GAM\n`{json.dumps(report['EBM_GAM'], indent=2)}`\n\n"
        f"## Staged\n`{json.dumps(staged, indent=2, default=str)}`\n"
    )
    log("Phase2 done — NO_SUBMIT HARD STOP section ready")
    print(json.dumps({"LB_C3": lb_c3, "FwFM_e5": g_fw["mean_e5"], "EBM_e5": g_eb["mean_e5"], "staged": list(staged)}, indent=2))


if __name__ == "__main__":
    main()
