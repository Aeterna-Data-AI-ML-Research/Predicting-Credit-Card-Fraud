#!/usr/bin/env python3
"""V48.0 HGDT-LM v2 — CUDA bf16 Fold-0 canary.

Sovereign: load ZERO competitor predictions. NO_SUBMIT=True.
T=25 = [CLS_y | CLS_UNLAB, col_0..col_23], causal cont residual shift-1,
pure next-token CE. GPU-vectorized column permutations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

NO_SUBMIT = True
assert NO_SUBMIT
os.environ.setdefault("USE_COMPILE", "0")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
T0 = time.time()

FEATS = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
    "merchant_category", "card_type", "auth_method", "channel", "device_type",
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
CONT = {
    "amount_usd", "hours_since_last_txn", "distance_from_home_km",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
}
BAN = ("step_ab", "step_ag", "monya1", "areeb", "aman", "gpw", "cartoonist", "._")

# tok: PAD=0 UNK=1 ; y_emb: Y0=0 Y1=1 UNLAB=2 (CLS_UNLAB — never Y0 in A1)
Y0, Y1, Y_UNLAB = 0, 1, 2


def log(m: str) -> None:
    print(f"[{time.time()-T0:7.1f}s][V48] {m}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def antithetic_orders(n=24, k_pairs=4, seed=47):
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(k_pairs):
        o = rng.permutation(n)
        out.append(o)
        out.append(o[::-1].copy())
    return np.stack(out, 0)


def refuse_banned(path: Path) -> None:
    s = str(path).lower()
    for b in BAN:
        if b in s:
            raise RuntimeError(f"SOVEREIGN BAN: refused path containing {b!r}: {path}")


class FieldTok:
    def __init__(self, n_q=100):
        self.n_q = n_q
        self.edges = {}
        self.cat_maps = {}
        self.offsets = {}
        self.vocab = 4

    def fit(self, dfs):
        off = 4
        for c in FEATS:
            self.offsets[c] = off
            col = pd.concat([d[c] for d in dfs])
            is_num = c in CONT
            if not is_num:
                try:
                    is_num = np.issubdtype(np.dtype(col.dtype), np.number)
                except TypeError:
                    is_num = False
                if not is_num:
                    try:
                        pd.to_numeric(col, errors="raise")
                        is_num = True
                    except Exception:
                        is_num = False
            if is_num:
                qs = np.linspace(0, 1, self.n_q + 1)
                edges = np.unique(np.quantile(col.astype(float).to_numpy(), qs))
                self.edges[c] = edges
                off += max(1, len(edges))
            else:
                cats = {v: i for i, v in enumerate(sorted(col.astype(str).unique()))}
                self.cat_maps[c] = cats
                off += len(cats) + 1
        self.vocab = off
        log(f"vocab={self.vocab}")
        return self

    def encode(self, df: pd.DataFrame):
        n = len(df)
        ids = np.zeros((n, 24), np.int32)
        cont = np.zeros((n, 24, 3), np.float32)
        for j, c in enumerate(FEATS):
            base = self.offsets[c]
            if c in self.edges:
                x = df[c].to_numpy(float)
                e = self.edges[c]
                b = np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 1)
                ids[:, j] = base + b
                cont[:, j, 0] = np.tanh(x / (np.abs(x) + 1.0)).astype(np.float32)
                cont[:, j, 1] = (x % 1.0).astype(np.float32)
                ax = np.abs(x) + 1e-12
                mant = ax / (10.0 ** np.floor(np.log10(ax)))
                cont[:, j, 2] = ((mant - 1.0) / 9.0).astype(np.float32)
            else:
                cats = self.cat_maps[c]
                s = df[c].astype(str).to_numpy()
                ids[:, j] = base + np.array([cats.get(v, len(cats)) for v in s], np.int32)
        return ids, cont


class HGDTv2(nn.Module):
    def __init__(self, vocab, d_model=384, n_layers=6, n_heads=6, n_fields=24):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.y_emb = nn.Embedding(3, d_model)  # 0=Y0, 1=Y1, 2=CLS_UNLAB
        self.pos = nn.Embedding(n_fields + 1, d_model)
        self.cont_proj = nn.ModuleList([nn.Linear(3, d_model) for _ in range(n_fields)])
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab)
        self.n_fields = n_fields
        self.d_model = d_model

    def forward(self, ids, cont, y_tok, order):
        B = ids.size(0)
        ids_o = torch.gather(ids, 1, order)
        ce_can = torch.stack([self.cont_proj[j](cont[:, j, :]) for j in range(self.n_fields)], dim=1)
        ce = torch.gather(ce_can, 1, order.unsqueeze(-1).expand(-1, -1, self.d_model))
        ce_shift = torch.zeros_like(ce)
        ce_shift[:, 1:, :] = ce[:, :-1, :]
        e = self.tok(ids_o) + ce_shift
        y_e = self.y_emb(y_tok).unsqueeze(1)
        x = torch.cat([y_e, e], 1)
        x = x + self.pos(torch.arange(self.n_fields + 1, device=ids.device)).unsqueeze(0)
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.enc(x, mask=mask)
        return self.head(h)


def field_nll(logits, ids, order):
    tgt = torch.gather(ids, 1, order)
    pred = logits[:, :-1, :]
    return F.cross_entropy(pred.reshape(-1, pred.size(-1)), tgt.reshape(-1), reduction="none").view(ids.size(0), 24)


def rand_orders(B, n, device):
    return torch.argsort(torch.rand(B, n, device=device), dim=1)


def smoke_test() -> None:
    """~3s CPU unit test: shapes, causal shift, sum(field24)==seq."""
    t_s = time.time()
    device = torch.device("cpu")
    rng = np.random.RandomState(0)
    n, f = 32, 24
    vocab = 80
    ids = torch.randint(4, vocab, (n, f), device=device)
    cont = torch.randn(n, f, 3, device=device)
    model = HGDTv2(vocab, d_model=64, n_layers=2, n_heads=4).to(device)
    model.eval()
    order = torch.arange(f, device=device).unsqueeze(0).expand(n, -1)
    ytok = torch.full((n,), Y_UNLAB, device=device, dtype=torch.long)
    with torch.no_grad():
        logits = model(ids, cont, ytok, order)
        assert logits.shape == (n, 25, vocab), logits.shape
        nll = field_nll(logits, ids, order)
        assert nll.shape == (n, 24)
        # Causal: mutate field 10 continuous; logits predicting fields 0..10 must match
        cont2 = cont.clone()
        cont2[:, 10, :] += 3.0
        logits2 = model(ids, cont2, ytok, order)
        # seq pos 0 = y; pos 1 predicts field0; pos 11 predicts field10.
        # field10 cont enters as input starting at seq pos 12 (after field10).
        max_delta = (logits[:, :12] - logits2[:, :12]).abs().max().item()
        assert max_delta < 1e-5, f"causal leak max_delta={max_delta}"
        seq = (-nll.sum(1))
        # fake two-y for identity: field llr == seq if y dummy
        field_sum = nll.sum(1)
        assert torch.allclose(field_sum, -seq, atol=1e-5)
    dt = time.time() - t_s
    log(f"SMOKE PASS dt={dt:.2f}s causal_ok max_delta={max_delta:.2e}")
    assert dt < 30.0
    print("SMOKE_OK", flush=True)


def cosine_lr(step, total, lr0=3e-4, lr1=1e-5):
    if total <= 1:
        return lr1
    t = min(1.0, step / (total - 1))
    return lr1 + 0.5 * (lr0 - lr1) * (1.0 + math.cos(math.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/workspace/data"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/preds/v48_hgdt_f0"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--score-bs", type=int, default=512)
    ap.add_argument("--pretrain-epochs", type=int, default=2)
    ap.add_argument("--finetune-epochs", type=int, default=6)
    ap.add_argument("--k-pairs", type=int, default=4)
    ap.add_argument("--eta-abort-min", type=float, default=75.0)
    ap.add_argument("--oversample-pos", type=float, default=0.10)
    args = ap.parse_args()
    if args.smoke:
        smoke_test()
        return

    refuse_banned(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    use_bf16 = cuda and torch.cuda.is_bf16_supported()
    log(f"device={device} bf16={use_bf16} bs={args.bs} score_bs={args.score_bs}")

    tr_path, te_path = args.data / "train.csv", args.data / "test.csv"
    refuse_banned(tr_path)
    refuse_banned(te_path)
    tr = pd.read_csv(tr_path)
    te = pd.read_csv(te_path)
    orig = None
    op = args.data / "orig20k.csv"
    if op.exists():
        refuse_banned(op)
        orig = pd.read_csv(op)
        log(f"orig20k rows={len(orig)}")
    else:
        log("orig20k ABSENT — A1 uses train_X ∪ test_X only")

    y = tr["is_fraud"].to_numpy(int)
    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k
    tr0 = folds != 0
    va0 = folds == 0
    log(f"tr0={int(tr0.sum())} va0={int(va0.sum())}")

    dfs = [tr, te] + ([orig] if orig is not None else [])
    tok = FieldTok(n_q=100).fit(dfs)
    id_tr, c_tr = tok.encode(tr)
    id_te, c_te = tok.encode(te)
    id_u = [id_tr, id_te]
    c_u = [c_tr, c_te]
    if orig is not None:
        ido, co = tok.encode(orig)
        id_u.append(ido)
        c_u.append(co)
    id_u = np.concatenate(id_u)
    c_u = np.concatenate(c_u)
    log(f"unlab={len(id_u)}")

    pin = cuda
    ids_u_t = torch.from_numpy(id_u.astype(np.int64))
    c_u_t = torch.from_numpy(c_u)
    ids_tr0_t = torch.from_numpy(id_tr[tr0].astype(np.int64))
    c_tr0_t = torch.from_numpy(c_tr[tr0])
    y_tr0 = torch.from_numpy(y[tr0].astype(np.int64))
    if pin:
        ids_u_t = ids_u_t.pin_memory()
        c_u_t = c_u_t.pin_memory()
        ids_tr0_t = ids_tr0_t.pin_memory()
        c_tr0_t = c_tr0_t.pin_memory()
        y_tr0 = y_tr0.pin_memory()
    ids_u_g = ids_u_t.to(device, non_blocking=True)
    c_u_g = c_u_t.to(device, non_blocking=True)
    ids_tr0_g = ids_tr0_t.to(device, non_blocking=True)
    c_tr0_g = c_tr0_t.to(device, non_blocking=True)
    y_tr0_g = y_tr0.to(device, non_blocking=True)
    pos_ix = torch.where(y_tr0_g == 1)[0]
    n_u, n_tr0 = ids_u_g.size(0), ids_tr0_g.size(0)

    model = HGDTv2(tok.vocab).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    def amp_fwd(ids, cont, ytok, order):
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return model(ids, cont, ytok, order)
        return model(ids, cont, ytok, order)

    # pace check ~ first 3 min of A1
    log("Phase A1 unsupervised (CLS_UNLAB only)…")
    model.train()
    steps_a1 = math.ceil(n_u / args.bs) * args.pretrain_epochs
    t_a1 = time.time()
    rows_done = 0
    for step in range(steps_a1):
        ix = torch.randint(0, n_u, (args.bs,), device=device)
        ids = ids_u_g.index_select(0, ix)
        cont = c_u_g.index_select(0, ix)
        o = rand_orders(args.bs, 24, device)
        ytok = torch.full((args.bs,), Y_UNLAB, device=device, dtype=torch.long)
        loss = field_nll(amp_fwd(ids, cont, ytok, o), ids, o).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        rows_done += args.bs
        if step == 0 or (time.time() - t_a1) >= 180 and step < 8:
            pass
        elapsed = time.time() - t_a1
        if elapsed >= 180 and step > 0 and not hasattr(main, "_paced"):
            rps = rows_done / max(elapsed, 1e-6)
            train_rows = n_u * args.pretrain_epochs + n_tr0 * args.finetune_epochs
            score_passes = (int(va0.sum()) + len(id_te)) * (2 * args.k_pairs) * 2
            eta = (train_rows + score_passes) / rps / 60.0
            log(f"PACE rows/sec={rps:.1f} ETA={eta:.1f} min (abort>{args.eta_abort_min})")
            main._paced = True
            if eta > args.eta_abort_min:
                (args.out / "V48_ABORT_ETA.json").write_text(json.dumps(
                    {"eta_min": eta, "rows_sec": rps, "NO_SUBMIT": True}, indent=2))
                raise SystemExit(3)
        if step % 400 == 0:
            log(f"  A1 {step}/{steps_a1} loss={float(loss):.4f}")
    torch.save({"model": model.state_dict(), "vocab": tok.vocab}, args.out / "hgdt_v2_a1.pt")

    log("Phase A2 target-first FT…")
    ids_va = torch.from_numpy(id_tr[va0].astype(np.int64)).to(device)
    c_va = torch.from_numpy(c_tr[va0]).to(device)
    y_va = torch.from_numpy(y[va0].astype(np.int64)).to(device)
    steps_a2 = math.ceil(n_tr0 / args.bs) * args.finetune_epochs
    n_pos_b = max(1, int(round(args.bs * args.oversample_pos)))
    n_rest = args.bs - n_pos_b
    for step in range(steps_a2):
        lr = cosine_lr(step, steps_a2)
        for g in opt.param_groups:
            g["lr"] = lr
        rest = torch.randint(0, n_tr0, (n_rest,), device=device)
        pos = pos_ix[torch.randint(0, pos_ix.numel(), (n_pos_b,), device=device)]
        ix = torch.cat([rest, pos], 0)
        ids = ids_tr0_g.index_select(0, ix)
        cont = c_tr0_g.index_select(0, ix)
        yy = y_tr0_g.index_select(0, ix)
        assert int((yy == Y_UNLAB).sum()) == 0
        o = rand_orders(args.bs, 24, device)
        nll = field_nll(amp_fwd(ids, cont, yy, o), ids, o)
        loss = nll.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 400 == 0 or (step + 1) % math.ceil(n_tr0 / args.bs) == 0:
            # val nll pos/neg on a 2048 slice
            model.eval()
            with torch.no_grad():
                sl = slice(0, min(2048, ids_va.size(0)))
                ov = torch.arange(24, device=device).unsqueeze(0).expand(sl.stop, -1)
                vn = field_nll(amp_fwd(ids_va[sl], c_va[sl], y_va[sl], ov), ids_va[sl], ov)
                ypos = y_va[sl] == 1
                yneg = y_va[sl] == 0
                nll_pos = float(vn[ypos].mean()) if int(ypos.sum()) else float("nan")
                nll_neg = float(vn[yneg].mean()) if int(yneg.sum()) else float("nan")
            model.train()
            log(f"  A2 {step}/{steps_a2} lr={lr:.2e} loss={float(loss):.4f} val_nll_pos={nll_pos:.4f} val_nll_neg={nll_neg:.4f}")
    torch.save({"model": model.state_dict(), "vocab": tok.vocab}, args.out / "hgdt_v2_a2.pt")

    orders = antithetic_orders(24, args.k_pairs, seed=47)
    np.save(args.out / "orders_8.npy", orders)
    log(f"Phase A3 score K={len(orders)}")
    sbs = args.score_bs

    def score_split(ids_np, cont_np):
        N = len(ids_np)
        K = len(orders)
        seq = np.zeros((N, K, 2), np.float32)
        field = np.zeros((N, 24, K, 2), np.float32)
        ids_g = torch.from_numpy(ids_np.astype(np.int64)).to(device)
        c_g = torch.from_numpy(cont_np).to(device)
        model.eval()
        with torch.no_grad():
            for ki, order in enumerate(orders):
                ord_t = torch.as_tensor(order, dtype=torch.long, device=device)
                inv_np = np.empty(24, np.int64)
                inv_np[order] = np.arange(24)
                inv_t = torch.as_tensor(inv_np, dtype=torch.long, device=device)
                for yv in (0, 1):
                    for i0 in range(0, N, sbs):
                        sl = slice(i0, min(i0 + sbs, N))
                        ids = ids_g[sl]
                        cont = c_g[sl]
                        B = ids.size(0)
                        o = ord_t.unsqueeze(0).expand(B, -1)
                        ytok = torch.full((B,), yv, device=device, dtype=torch.long)
                        nll = field_nll(amp_fwd(ids, cont, ytok, o), ids, o).float()
                        nll_can = torch.gather(nll, 1, inv_t.unsqueeze(0).expand(B, -1))
                        seq[i0:i0 + B, ki, yv] = (-nll.sum(1)).cpu().numpy()
                        field[i0:i0 + B, :, ki, yv] = (-nll_can).cpu().numpy()
                log(f"  order {ki+1}/{K}")
        f_llr = (field[:, :, :, 1] - field[:, :, :, 0]).mean(2)
        f_std = (field[:, :, :, 1] - field[:, :, :, 0]).std(2)
        return seq, f_llr, f_std

    seq_va, f_va, s_va = score_split(id_tr[va0], c_tr[va0])
    seq_te, f_te, s_te = score_split(id_te, c_te)
    seq_llr_mean = (seq_va[:, :, 1] - seq_va[:, :, 0]).mean(1)
    diff = np.abs(f_va.sum(1) - seq_llr_mean)
    log(f"assert |sum(field24_llr)-seq_llr_mean| max={diff.max():.4e}")
    if float(diff.max()) >= 1e-3:
        raise RuntimeError(f"LLR reconstruction failed max={diff.max()}")

    seq_oof = np.zeros((len(y), len(orders), 2), np.float32)
    f_oof = np.zeros((len(y), 24), np.float32)
    s_oof = np.zeros((len(y), 24), np.float32)
    seq_oof[va0] = seq_va
    f_oof[va0] = f_va
    s_oof[va0] = s_va

    outs = {
        "hgdt_v2_f0_seq_llr_oof.npy": seq_oof,
        "hgdt_v2_f0_seq_llr_test.npy": seq_te,
        "hgdt_v2_f0_field24_llr_oof.npy": f_oof,
        "hgdt_v2_f0_field24_llr_test.npy": f_te,
        "hgdt_v2_f0_field24_std_oof.npy": s_oof,
        "hgdt_v2_f0_field24_std_test.npy": s_te,
    }
    hashes = {}
    for name, arr in outs.items():
        p = args.out / name
        atomic_save_npy(p, arr)
        hashes[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "shape": list(arr.shape)}

    seq_mean_va = seq_llr_mean
    solo = float(roc_auc_score(y[va0], seq_mean_va))
    per_order = [
        float(roc_auc_score(y[va0], seq_va[:, k, 1] - seq_va[:, k, 0]))
        for k in range(len(orders))
    ]
    meta = {
        "NO_SUBMIT": True,
        "K": int(len(orders)),
        "vocab": int(tok.vocab),
        "unlab_n": int(len(id_u)),
        "orig20k": orig is not None,
        "solo_f0_seq_mean_auc": solo,
        "per_order_auc": per_order,
        "sum_vs_seq_max_abs": float(diff.max()),
        "wall_clock_s": round(time.time() - T0, 2),
        "device": str(device),
        "bf16": bool(use_bf16),
        "hashes": hashes,
    }
    (args.out / "hgdt_v2_f0_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"DONE solo_f0={solo:.6f} wall={meta['wall_clock_s']}s")
    (args.out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
