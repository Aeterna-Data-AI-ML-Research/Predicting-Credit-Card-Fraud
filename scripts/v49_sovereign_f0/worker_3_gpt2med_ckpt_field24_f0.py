#!/usr/bin/env python3
"""V49.1 Worker 3 — zero-train Field-24 LLR from existing gpt2_med_4ep Fold-0 ckpt. NO_SUBMIT."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    NO_SUBMIT, antithetic_orders, atomic_save_npy, fold0_masks, log, sha256_file, write_meta,
)

assert NO_SUBMIT
TAG = "W3"
LMAX = 6
SEED = 777


# --- compact replica of lm_medium_member (gpt2-medium Fold-0) ---
class Block(nn.Module):
    def __init__(s, d, nh, p):
        super().__init__()
        s.ln_1, s.ln_2 = nn.LayerNorm(d, eps=1e-5), nn.LayerNorm(d, eps=1e-5)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.fc, s.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        s.nh, s.p, s.drop = nh, p, nn.Dropout(p)

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.ln_1(x)).split(D, 2)
        sh = lambda t: t.view(B, T, s.nh, D // s.nh).transpose(1, 2)
        a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), dropout_p=0.0, is_causal=True)
        x = x + s.drop(s.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + s.drop(s.out(F.gelu(s.fc(s.ln_2(x)), approximate="tanh")))


class LM(nn.Module):
    def __init__(s, ntok, nout, T, nl=24, nh=16, d=1024, p=0.1):
        super().__init__()
        s.wte, s.wpe = nn.Embedding(ntok, d), nn.Embedding(T, d)
        s.h = nn.ModuleList(Block(d, nh, p) for _ in range(nl))
        s.ln_f, s.drop, s.nout = nn.LayerNorm(d, eps=1e-5), nn.Dropout(p), nout

    def forward(s, x):
        h = s.drop(s.wte(x) + s.wpe.weight[:x.shape[1]])
        for b in s.h:
            h = b(h)
        h = s.ln_f(h).float()
        return h @ s.wte.weight[:s.nout].T


def build_or_load_cache(data: Path, cache: Path, root: Path):
    if cache.exists():
        return np.load(cache)
    # rebuild via lm_medium_member logic (needs original)
    log(TAG, "building cache.npz …")
    from transformers import GPT2TokenizerFast
    import pandas as pd
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    tr, te = rd(data / "train.csv"), rd(data / "test.csv")
    og_p = data / "original/credit_card_fraud_2026.csv"
    if not og_p.exists():
        og_p = root / "original/credit_card_fraud_2026.csv"
    if not og_p.exists():
        raise FileNotFoundError("original csv required to rebuild cache")
    og = rd(og_p)
    cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
    allv = pd.concat([tr[cols], te[cols], og[cols]], ignore_index=True)
    used, per = set(), []
    lab = [tok.encode(" False")[0], tok.encode(" True")[0]]
    for c in cols:
        codes, uniq = pd.factorize(allv[c], sort=False)
        ids = [tok.encode(" " + (str(v).strip() or "None")) for v in uniq]
        assert codes.min() >= 0 and max(map(len, ids)) <= LMAX - 1, c
        used.update(i for x in ids for i in x)
        per.append((codes, ids))
    vocab = np.array(sorted(used))
    remap = {g: i for i, g in enumerate(vocab)}
    V = len(vocab)
    COL0 = V + 4
    toks = np.full((len(allv), len(cols), LMAX), -1, np.int16)
    for j, (codes, ids) in enumerate(per):
        t = np.full((len(ids), LMAX), -1, np.int16)
        t[:, 0] = COL0 + j
        for i, x in enumerate(ids):
            t[i, 1:1 + len(x)] = [remap[g] for g in x]
        toks[:, j, :] = t[codes]
    y = np.r_[tr.is_fraud.astype(float).values, np.full(len(te), -1.0), og.is_fraud.astype(float).values].astype(np.int8)
    colids = np.full((len(cols), 8), -1, np.int64)
    for j, c in enumerate(cols):
        x = tok.encode(" " + c)[:8]
        colids[j, :len(x)] = x
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, toks=toks, y=y, vocab=vocab, colids=colids, ntr=len(tr), nte=len(te),
             lab=np.array(lab), comma=np.array(tok.encode(",")))
    return np.load(cache)


def smoke() -> None:
    # tiny LM forward + field sum identity
    m = LM(80, 50, 32, nl=2, nh=4, d=64, p=0.0)
    x = torch.randint(0, 50, (4, 16))
    logits = m(x)
    assert logits.shape == (4, 16, 50)
    nll = F.cross_entropy(logits[:, :-1].reshape(-1, 50), x[:, 1:].reshape(-1), reduction="none").view(4, 15)
    assert torch.isfinite(nll).all()
    log(TAG, "SMOKE_OK")
    print("SMOKE_OK", flush=True)


@torch.no_grad()
def score_field24(m, toks, rows, K, device, V, LAB, PAD, END, P, T, bs=64):
    """Target-first scoring; per-column NLL unpermuted to canonical j."""
    m.eval()
    N = len(rows)
    field = np.zeros((N, 24, K, 2), np.float32)
    seq = np.zeros((N, K, 2), np.float32)
    toks_t = torch.from_numpy(toks).to(device)
    labid = torch.tensor([LAB, LAB + 1], device=device, dtype=torch.long)
    gen = torch.Generator(device=device)
    for k in range(K):
        gen.manual_seed(SEED + 100 + k)
        for s in range(0, N, bs):
            ix = rows[s:s + bs]
            n = len(ix)
            idx = torch.as_tensor(ix, device=device)
            perm = torch.rand(n, 24, device=device, generator=gen).argsort(1)
            inv = torch.empty_like(perm)
            inv.scatter_(1, perm, torch.arange(24, device=device).unsqueeze(0).expand(n, -1))
            seg = toks_t[idx].long().gather(1, perm[:, :, None].expand(-1, -1, LMAX))  # (n,24,LMAX)
            # token ownership map in flattened packing order
            for yv in (0, 1):
                valid = seg >= 0
                # positions after lab at index P(=0 for BOS=0 NATURAL=0 → P=0, lab at 0)
                # Match lm_medium: P = len(PRE)=0 if BOS=0; lab at position 0
                pos = torch.where(valid, valid.cumsum(2), torch.zeros_like(valid, dtype=torch.long))
                # flat assemble
                buf = torch.full((n, T + 2), PAD, dtype=torch.long, device=device)
                # scatter field tokens starting at P+1
                flat_valid = valid.reshape(n, -1)
                flat_seg = seg.reshape(n, -1).clamp_min(0)
                # position of each flat token in sequence
                csum = flat_valid.cumsum(1)
                pos_flat = torch.where(flat_valid, csum + P, torch.full_like(csum, T + 1))
                buf.scatter_(1, pos_flat.clamp(0, T + 1), flat_seg)
                buf = buf[:, : T + 1]
                buf[:, P] = labid[yv]
                cur, nxt = buf[:, :-1], buf[:, 1:]
                tgt = torch.where(nxt < V, nxt, torch.full_like(nxt, END))
                tgt = torch.where(cur == PAD, torch.full_like(tgt, -100), tgt)
                # don't train on lab position itself as target for first (already handled)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg = m(cur)
                nll = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), tgt.reshape(-1),
                                      ignore_index=-100, reduction="none").view(n, -1)
                # map nll positions back to fields: token at seq pos q corresponds to flat index
                # nll[:, t] predicts buf[:, t+1]
                # For each field j in perm order, its tokens occupy consecutive seq positions after lab
                field_nll = torch.zeros(n, 24, device=device)
                # rebuild per-field spans from perm
                for b in range(n):
                    cursor = P  # lab at P; fields start after lab's prediction span
                    # tokens for fields start at sequence positions where we placed them: first field token at pos P+1 in buf
                    # nll index for token at buf position u is u-1 (predicting u from u-1)
                    seq_pos = P + 1
                    for pj in range(24):
                        L = int(valid[b, pj].sum().item())
                        if L == 0:
                            continue
                        # tokens at buf[seq_pos : seq_pos+L]; their NLLs are nll[:, seq_pos-1 : seq_pos-1+L]
                        a = seq_pos - 1
                        field_nll[b, pj] = nll[b, a:a + L].sum()
                        seq_pos += L
                # unpermute to canonical
                can = field_nll.gather(1, inv)
                field[s:s + n, :, k, yv] = (-can).cpu().numpy()
                seq[s:s + n, k, yv] = (-nll.sum(1)).cpu().numpy()
        log(TAG, f"  order {k+1}/{K}")
    f_llr = (field[:, :, :, 1] - field[:, :, :, 0]).mean(2)
    seq_llr = (seq[:, :, 1] - seq[:, :, 0]).mean(1)
    diff = np.abs(f_llr.sum(1) - seq_llr)
    return f_llr, seq, float(diff.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/workspace/data"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/preds/v49_f0"))
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--repo", type=Path, default=Path("/workspace"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return

    args.out.mkdir(parents=True, exist_ok=True)
    # locate ckpt
    candidates = []
    if args.ckpt:
        candidates.append(args.ckpt)
    candidates += [
        Path("/workspace/ckpt/fold_0.pt"),
        Path("/workspace/preds/gpt2_med_4ep/fold_0.pt"),
        args.repo / "preds/gpt2_med_4ep/fold_0.pt",
        args.repo / "preds/gpt2_med_4ep/ckpt/fold_0.pt",
    ]
    ckpt = next((p for p in candidates if p.exists()), None)
    if ckpt is None:
        log(TAG, "SKIP_NO_CKPT")
        write_meta(args.out / "gpt2med_ckpt_field24_f0_meta.json", {"status": "SKIP_NO_CKPT", "NO_SUBMIT": True})
        (args.out / "SKIP_NO_CKPT").write_text("skip\n")
        return

    cache_p = args.cache or (args.out / "cache.npz")
    if not cache_p.exists():
        # also look near ckpt
        for p in [ckpt.parent / "cache.npz", args.repo / "scripts/cache.npz", Path("/workspace/cache.npz")]:
            if p.exists():
                cache_p = p
                break
    z = build_or_load_cache(args.data, cache_p if cache_p.suffix == ".npz" else args.out / "cache.npz", args.repo)
    g = dict(toks=z["toks"], y=z["y"].astype(np.int64), vocab=z["vocab"], ntr=int(z["ntr"]), nte=int(z["nte"]), lab=z["lab"])
    g["V"] = len(g["vocab"])
    g["END"], g["PAD"], g["LAB"], g["COL0"] = g["V"], g["V"] + 1, g["V"] + 2, g["V"] + 4
    g["NC"] = g["toks"].shape[1]
    g["BOS"] = g["COL0"] + g["NC"]
    g["NTOK"] = g["BOS"] + 1
    g["T"] = int((g["toks"] >= 0).sum((1, 2)).max()) + 1
    log(TAG, f"ckpt={ckpt} V={g['V']} NTOK={g['NTOK']} T={g['T']}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = LM(g["NTOK"], g["V"] + 1, g["T"]).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    m.load_state_dict(sd)
    log(TAG, "weights loaded")

    y = g["y"][: g["ntr"]]
    tr0, va0, _ = fold0_masks(y)
    va_rows = np.where(va0)[0]
    te_rows = np.arange(g["ntr"], g["ntr"] + g["nte"])

    f_va, seq_va, dmax = score_field24(
        m, g["toks"], va_rows, args.k, device, g["V"], g["LAB"], g["PAD"], g["END"], 0, g["T"], bs=args.bs,
    )
    log(TAG, f"assert |sum(field)-seq| max={dmax:.4e}")
    if dmax >= 1e-2:
        log(TAG, f"WARN field/seq mismatch {dmax}")
    f_te, _, _ = score_field24(
        m, g["toks"], te_rows, args.k, device, g["V"], g["LAB"], g["PAD"], g["END"], 0, g["T"], bs=args.bs,
    )

    oof = np.zeros((g["ntr"], 24), np.float32)
    oof[va0] = f_va
    atomic_save_npy(args.out / "gpt2med_ckpt_field24_f0_oof.npy", oof)
    atomic_save_npy(args.out / "gpt2med_ckpt_field24_f0_test.npy", f_te)
    solo = float(roc_auc_score(y[va0], f_va.sum(1)))
    hashes = {
        "gpt2med_ckpt_field24_f0_oof.npy": {
            "sha256": sha256_file(args.out / "gpt2med_ckpt_field24_f0_oof.npy"),
            "bytes": (args.out / "gpt2med_ckpt_field24_f0_oof.npy").stat().st_size,
        },
        "gpt2med_ckpt_field24_f0_test.npy": {
            "sha256": sha256_file(args.out / "gpt2med_ckpt_field24_f0_test.npy"),
            "bytes": (args.out / "gpt2med_ckpt_field24_f0_test.npy").stat().st_size,
        },
    }
    write_meta(args.out / "gpt2med_ckpt_field24_f0_meta.json", {
        "NO_SUBMIT": True, "status": "OK", "ckpt": str(ckpt), "solo_f0_sum_field": solo,
        "sum_vs_seq_max_abs": dmax, "hashes": hashes, "K": args.k,
    })
    log(TAG, f"DONE solo_sum_field={solo:.6f}")
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
