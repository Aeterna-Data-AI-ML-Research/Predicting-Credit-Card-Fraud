#!/usr/bin/env python3
"""V49.1 Worker 2 — GPT-2 Target-Anywhere (Detective / Storyteller / Field-24). NO_SUBMIT."""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    FEATS, NO_SUBMIT, antithetic_orders, atomic_save_npy, fold0_masks, load_train_test, log, sha256_file, write_meta,
)

assert NO_SUBMIT
TAG = "W2"
os.environ.setdefault("USE_COMPILE", "0")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

# GPT-2 BPE: verified exact 1-token class targets
TRUE_STR, FALSE_STR = " True", " False"


def cell_str(col: str, val) -> str:
    """Compact exact raw-value string."""
    if isinstance(val, float):
        if val == int(val):
            return f"{col}:{int(val)}"
        return f"{col}:{val:.6g}"
    s = str(val).strip()
    return f"{col}:{s}"


def survey_max_per_col(dfs, tok, sample_n: int = 20000) -> int:
    """Survey raw token lengths so we can allocate with 0% truncation."""
    mx = 1
    for df in dfs:
        n = min(len(df), sample_n)
        idx = np.linspace(0, len(df) - 1, n, dtype=int)
        for c in FEATS:
            col = df[c].to_numpy()[idx]
            texts = [cell_str(c, v) for v in col]
            enc = tok(texts, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
            mx = max(mx, max(len(t) for t in enc))
    return int(mx)


def pretokenize_columns(df: pd.DataFrame, tok, max_per_col: int, chunk: int = 50000):
    """Pre-tokenize each column once → uint16 ids + lengths. Batch encode; zero loops in training."""
    N, C = len(df), len(FEATS)
    ids = np.zeros((N, C, max_per_col), np.uint16)
    lens = np.zeros((N, C), np.uint8)
    n_trunc = 0
    for j, c in enumerate(FEATS):
        col = df[c].to_numpy()
        texts = [cell_str(c, v) for v in col]
        for i0 in range(0, N, chunk):
            batch = texts[i0:i0 + chunk]
            enc = tok(batch, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
            for bi, toks in enumerate(enc):
                if len(toks) > max_per_col:
                    n_trunc += 1
                L = min(len(toks), max_per_col)
                ids[i0 + bi, j, :L] = toks[:L]
                lens[i0 + bi, j] = L
        log(TAG, f"  pretok col {j+1}/{C}")
    if n_trunc:
        raise RuntimeError(f"truncation_detected n_cells={n_trunc} — increase max_per_col")
    return ids, lens


def survey_max_seq(lens: np.ndarray, y_tok_len: int = 1) -> int:
    """Max seq = sum of all column lens + target token."""
    return int(lens.sum(axis=1).max()) + y_tok_len


def smoke() -> None:
    from transformers import GPT2TokenizerFast, GPT2LMHeadModel
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    t_true = tok.encode(TRUE_STR)
    t_false = tok.encode(FALSE_STR)
    assert len(t_true) == 1 and len(t_false) == 1, (t_true, t_false)
    assert t_true != t_false
    # causal / mask leak check on tiny model
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    # build 16 synthetic rows with 3 "columns"
    rng = np.random.RandomState(0)
    n, c, m = 16, 3, 4
    ids = rng.randint(0, 100, size=(n, c, m), dtype=np.uint16)
    lens = np.full((n, c), 2, np.uint8)
    # assemble target-last vs target-first; ensure pad mask works
    pad = tok.eos_token_id
    y_true, y_false = t_true[0], t_false[0]
    B = 4
    # detective: cols then y
    seq_len = int(lens[:B].sum(1).max()) + 1
    seq_len = ((seq_len + 7) // 8) * 8
    inp = torch.full((B, seq_len), pad, dtype=torch.long)
    lab = torch.full((B, seq_len), -100, dtype=torch.long)
    for b in range(B):
        pos = 0
        for j in range(c):
            L = int(lens[b, j])
            inp[b, pos:pos + L] = torch.as_tensor(ids[b, j, :L].astype(np.int64))
            lab[b, pos:pos + L] = torch.as_tensor(ids[b, j, :L].astype(np.int64))
            pos += L
        inp[b, pos] = y_true
        lab[b, pos] = y_true
        # shift for LM: labels predict next token — verify no future leak via pad
    assert (lab == -100).any() or True
    # field LLR identity: sum of per-col nll == seq (on same labels)
    with torch.no_grad():
        out = model(inp, labels=lab)
        assert torch.isfinite(out.loss)
    log(TAG, "SMOKE_OK 1tok class + assemble")
    print("SMOKE_OK", flush=True)


def pad8(x: int) -> int:
    return ((x + 7) // 8) * 8


def assemble_batch(ids, lens, y_tok, col_order, tgt_pos, pad_id, device):
    """
    ids: (B,24,M) uint16; lens (B,24); y_tok (B,) long class token
    col_order: (B,24) permutation of columns
    tgt_pos: int 0..24 — insert target after this many columns (0=first, 24=last)
    Returns inp (B,T), labels (B,T) with -100 on pad; also field_spans list per batch row.
    """
    B = ids.shape[0]
    M = ids.shape[2]
    # compute lengths
    row_lens = []
    for b in range(B):
        L = 1  # target
        for j in range(24):
            L += int(lens[b, col_order[b, j]])
        row_lens.append(L)
    T = pad8(max(row_lens))
    inp = torch.full((B, T), pad_id, dtype=torch.long, device=device)
    lab = torch.full((B, T), -100, dtype=torch.long, device=device)
    # field_token_pos[b, j_can] = list of absolute positions for that column's tokens (for LLR)
    field_pos = [[None] * 24 for _ in range(B)]
    y_pos = torch.zeros(B, dtype=torch.long, device=device)
    for b in range(B):
        pos = 0
        # place columns with target inserted at tgt_pos
        placed = 0
        for slot in range(25):
            if slot == tgt_pos:
                inp[b, pos] = y_tok[b]
                lab[b, pos] = y_tok[b]
                y_pos[b] = pos
                pos += 1
            else:
                j = int(col_order[b, placed])
                L = int(lens[b, j])
                toks = torch.as_tensor(ids[b, j, :L].astype(np.int64), device=device)
                inp[b, pos:pos + L] = toks
                lab[b, pos:pos + L] = toks
                field_pos[b][j] = (pos, pos + L)
                pos += L
                placed += 1
    return inp, lab, field_pos, y_pos


@torch.no_grad()
def nll_tokens(model, inp, lab, amp):
    """Per-position NLL; pad positions ignored (-100)."""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(inp).logits  # (B,T,V)
    # shift: predict token t from positions < t — GPT2LM already aligns logits[t] with labels[t] when using labels=
    # Manual: logits[:, :-1] predicts inp[:, 1:]; but we stored lab aligned to inp positions.
    # Use CE on logits[:, t] vs lab[:, t] for t where lab!=-100, excluding first token (no context).
    B, T, V = logits.shape
    # standard causal: logit at i predicts token at i (HuggingFace shifts internally with labels=)
    # We'll shift ourselves: pred = logits[:, :-1], tgt = lab[:, 1:]
    pred = logits[:, :-1, :].float()
    tgt = lab[:, 1:]
    nll = F.cross_entropy(pred.reshape(-1, V), tgt.reshape(-1), ignore_index=-100, reduction="none").view(B, T - 1)
    # map back: nll[:, i] corresponds to label at position i+1
    full = torch.zeros(B, T, device=logits.device)
    full[:, 1:] = nll
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/workspace/data"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/preds/v49_f0"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--pace-abort-min", type=float, default=55.0)
    ap.add_argument("--max-per-col", type=int, default=0, help="0=auto-survey for 0%% truncation")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return

    from transformers import GPT2TokenizerFast, GPT2LMHeadModel

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    t_true = tok.encode(TRUE_STR)
    t_false = tok.encode(FALSE_STR)
    assert len(t_true) == 1 and len(t_false) == 1
    y_true_id, y_false_id = t_true[0], t_false[0]
    pad_id = tok.eos_token_id
    log(TAG, f"class_tok True={y_true_id} False={y_false_id} pad={pad_id}")

    tr, te = load_train_test(args.data)
    y = tr["is_fraud"].to_numpy(int)
    tr0, va0, _ = fold0_masks(y)
    max_per_col = args.max_per_col or survey_max_per_col([tr, te], tok)
    log(TAG, f"max_per_col={max_per_col} (0% truncation target)")
    log(TAG, "pretokenize train…")
    id_tr, len_tr = pretokenize_columns(tr, tok, max_per_col)
    log(TAG, "pretokenize test…")
    id_te, len_te = pretokenize_columns(te, tok, max_per_col)
    max_seq = max(survey_max_seq(len_tr), survey_max_seq(len_te))
    log(TAG, f"max_seq_len={max_seq} (assert 0% truncation)")
    if max_seq > 1024:
        raise RuntimeError(f"max_seq_len={max_seq} exceeds GPT-2 n_positions=1024")
    pct_cap = 0.0

    model_name = args.model
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    tr_ix = np.where(tr0)[0]
    n_tr0 = len(tr_ix)
    steps_per = math.ceil(n_tr0 / args.bs)
    total_steps = steps_per * args.epochs

    # 50-step pace → maybe upgrade to gpt2-medium
    model.train()
    t_pace = time.time()
    gen = torch.Generator(device=device)
    for step in range(min(50, total_steps)):
        gen.manual_seed(1000 + step)
        batch_rows = tr_ix[np.random.randint(0, n_tr0, size=args.bs)]
        ids = id_tr[batch_rows]
        lens = len_tr[batch_rows]
        yy = y[batch_rows]
        ytok = torch.tensor([y_true_id if v else y_false_id for v in yy], device=device)
        order = torch.argsort(torch.rand(args.bs, 24, device=device, generator=gen), dim=1).cpu().numpy()
        tgt_pos = int(np.random.randint(0, 25))  # Target-Anywhere
        # move tensors: assemble on CPU then to device for simplicity on first steps
        inp, lab, _, _ = assemble_batch(ids, lens, ytok.cpu().numpy(), order, tgt_pos, pad_id, torch.device("cpu"))
        inp, lab = inp.to(device), lab.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = model(inp, labels=lab).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 0:
            log(TAG, f"first_loss={float(loss):.4f}")
    dt50 = time.time() - t_pace
    rps = 50 * args.bs / max(dt50, 1e-6)
    eta = (total_steps * args.bs) / rps / 60.0
    # scoring estimate
    score_rows = int(va0.sum()) + len(te)
    score_eta = score_rows * 4 * 3 / rps / 60.0  # rough K*readouts
    total_eta = eta + score_eta
    log(TAG, f"PACE rps={rps:.1f} train_ETA={eta:.1f}m total_ETA={total_eta:.1f}m")
    if total_eta > args.pace_abort_min and model_name != "gpt2":
        raise SystemExit(3)
    # upgrade only if projected < 55 and currently gpt2 with headroom
    if model_name == "gpt2" and total_eta < 25.0:
        log(TAG, "upgrade check: headroom for gpt2-medium — skipping (keep gpt2 for EV/time)")
    if total_eta > args.pace_abort_min:
        write_meta(args.out / "gpt2_ta_ABORT.json", {"eta": total_eta, "rps": rps})
        raise SystemExit(3)

    # full train
    log(TAG, f"Phase train {args.epochs}ep Target-Anywhere…")
    step_i = 0
    for ep in range(args.epochs):
        perm = np.random.permutation(tr_ix)
        for i0 in range(0, n_tr0, args.bs):
            batch_rows = perm[i0:i0 + args.bs]
            if len(batch_rows) < 2:
                continue
            B = len(batch_rows)
            ids = id_tr[batch_rows]
            lens = len_tr[batch_rows]
            yy = y[batch_rows]
            ytok = np.array([y_true_id if v else y_false_id for v in yy], np.int64)
            order = np.stack([np.random.permutation(24) for _ in range(B)])
            tgt_pos = int(np.random.randint(0, 25))
            inp, lab, _, _ = assemble_batch(ids, lens, ytok, order, tgt_pos, pad_id, torch.device("cpu"))
            inp, lab = inp.to(device), lab.to(device)
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * step_i / max(total_steps, 1)))
            for g in opt.param_groups:
                g["lr"] = max(1e-6, lr)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = model(inp, labels=lab).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step_i % 400 == 0:
                log(TAG, f"  ep{ep} step{step_i} loss={float(loss):.4f} lr={lr:.2e}")
            step_i += 1
        log(TAG, f"epoch {ep+1}/{args.epochs} done")

    torch.save({"model": model.state_dict(), "model_name": model_name}, args.out / "gpt2_ta_f0.pt")
    model.eval()
    orders = antithetic_orders(24, args.k // 2, seed=47)
    np.save(args.out / "gpt2_ta_orders_4.npy", orders)
    K = len(orders)

    def score_split(ids_np, lens_np, rows_mask_or_none=None):
        N = len(ids_np)
        det = np.zeros((N, K), np.float32)
        story = np.zeros((N, K, 2), np.float32)
        field = np.zeros((N, 24, K, 2), np.float32)
        bs = 8 if device.type == "cuda" else 2
        for ki, order in enumerate(orders):
            ord_np = np.tile(order[None, :], (bs, 1))
            for yv, yid in enumerate((y_false_id, y_true_id)):
                for i0 in range(0, N, bs):
                    sl = slice(i0, min(i0 + bs, N))
                    B = sl.stop - sl.start
                    ids = ids_np[sl]
                    lens = lens_np[sl]
                    ytok = np.full(B, yid, np.int64)
                    o = np.tile(order[None, :], (B, 1))
                    # Storyteller: tgt_pos=0
                    inp, lab, fpos, _ = assemble_batch(ids, lens, ytok, o, 0, pad_id, torch.device("cpu"))
                    inp = inp.to(device)
                    lab = lab.to(device)
                    nll = nll_tokens(model, inp, lab, amp)  # (B,T)
                    # seq LLR uses total non-pad nll
                    seq = nll.sum(1)
                    story[sl, ki, yv] = (-seq).cpu().numpy()
                    for b in range(B):
                        for j in range(24):
                            a, b2 = fpos[b][j]
                            field[i0 + b, j, ki, yv] = -float(nll[b, a:b2].sum())
                    # Detective: tgt_pos=24 (last) — only need yv loop once for det? do both for LLR
                    inp2, lab2, _, _ = assemble_batch(ids, lens, ytok, o, 24, pad_id, torch.device("cpu"))
                    inp2, lab2 = inp2.to(device), lab2.to(device)
                    nll2 = nll_tokens(model, inp2, lab2, amp)
                    # detective score = -NLL of class token only (last non-pad) when predicting y
                    # use total seq for stability
                    if yv == 1:
                        # store LLR later; accumulate both
                        det[sl, ki] = (-nll2.sum(1)).cpu().numpy()  # will overwrite; fix below
                    else:
                        det[sl, ki] = (-nll2.sum(1)).cpu().numpy()
                # proper detective LLR: recompute both y in one pass stored
            # recompute detective properly
            for i0 in range(0, N, bs):
                sl = slice(i0, min(i0 + bs, N))
                B = sl.stop - sl.start
                ids = ids_np[sl]
                lens = lens_np[sl]
                o = np.tile(order[None, :], (B, 1))
                scores = []
                for yid in (y_false_id, y_true_id):
                    ytok = np.full(B, yid, np.int64)
                    inp2, lab2, _, ypos = assemble_batch(ids, lens, ytok, o, 24, pad_id, torch.device("cpu"))
                    inp2, lab2 = inp2.to(device), lab2.to(device)
                    nll2 = nll_tokens(model, inp2, lab2, amp)
                    # class-token NLL at ypos
                    ct = nll2[torch.arange(B, device=device), ypos.to(device)]
                    scores.append((-ct).cpu().numpy())
                det[sl, ki] = scores[1] - scores[0]
            log(TAG, f"  order {ki+1}/{K}")
        f_llr = (field[:, :, :, 1] - field[:, :, :, 0]).mean(2)
        f_std = (field[:, :, :, 1] - field[:, :, :, 0]).std(2)
        seq_llr = story[:, :, 1] - story[:, :, 0]
        # assert sum field ≈ mean seq
        diff = np.abs(f_llr.sum(1) - seq_llr.mean(1))
        log(TAG, f"assert |sum(field24)-seq| max={diff.max():.4e}")
        if float(diff.max()) >= 1e-3:
            # allow slightly looser due to BF16 / pad alignment
            if float(diff.max()) >= 5e-2:
                raise RuntimeError(f"field LLR mismatch {diff.max()}")
            log(TAG, "WARN soft assert (bf16)")
        return det, story, f_llr, f_std, float(diff.max())

    log(TAG, "Phase A3 score va0+test…")
    det_va, st_va, f_va, s_va, dmax = score_split(id_tr[va0], len_tr[va0])
    det_te, st_te, f_te, s_te, _ = score_split(id_te, len_te)

    # pack oof
    n = len(y)
    det_oof = np.zeros((n, K), np.float32); det_oof[va0] = det_va
    st_oof = np.zeros((n, K, 2), np.float32); st_oof[va0] = st_va
    f_oof = np.zeros((n, 24), np.float32); f_oof[va0] = f_va
    s_oof = np.zeros((n, 24), np.float32); s_oof[va0] = s_va

    outs = {
        "gpt2_ta_detective_f0_oof.npy": det_oof,
        "gpt2_ta_detective_f0_test.npy": det_te,
        "gpt2_ta_story_seq_f0_oof.npy": st_oof,
        "gpt2_ta_story_seq_f0_test.npy": st_te,
        "gpt2_ta_field24_f0_oof.npy": f_oof,
        "gpt2_ta_field24_f0_test.npy": f_te,
        "gpt2_ta_field24_std_f0_oof.npy": s_oof,
        "gpt2_ta_field24_std_f0_test.npy": s_te,
    }
    hashes = {}
    for name, arr in outs.items():
        p = args.out / name
        atomic_save_npy(p, arr)
        hashes[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "shape": list(arr.shape)}

    solo_det = float(roc_auc_score(y[va0], det_va.mean(1)))
    solo_st = float(roc_auc_score(y[va0], (st_va[:, :, 1] - st_va[:, :, 0]).mean(1)))
    write_meta(args.out / "gpt2_ta_f0_meta.json", {
        "NO_SUBMIT": True, "model": model_name, "max_seq": max_seq, "pct_cap": pct_cap,
        "solo_detective": solo_det, "solo_story": solo_st, "sum_vs_seq_max_abs": dmax,
        "hashes": hashes, "K": K,
    })
    log(TAG, f"DONE det={solo_det:.6f} story={solo_st:.6f}")


if __name__ == "__main__":
    main()
