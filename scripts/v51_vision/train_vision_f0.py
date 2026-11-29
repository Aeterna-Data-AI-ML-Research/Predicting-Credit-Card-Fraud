#!/usr/bin/env python3
"""V51 — Compact 2D CNN Fold-0 trainer (local MPS/CPU). NO_SUBMIT. $0 cloud."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

NO_SUBMIT = True
assert NO_SUBMIT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "preds/v51_vision_f0"
OUT.mkdir(parents=True, exist_ok=True)


class CompactCNN2D(nn.Module):
    """Lightweight 2D CNN for 4×8×8 tabular grids (no timm / no external weights)."""

    def __init__(self, in_ch: int = 4, width: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1, bias=False),  # 4×4
            nn.BatchNorm2d(width * 2),
            nn.GELU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(width * 2, width * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.GELU(),
            nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1, bias=False),  # 2×2
            nn.BatchNorm2d(width * 4),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width * 4, width * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width * 2, 1),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        return self.head(x).squeeze(-1)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, subset 8k/2k for wiring check")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    t0 = time.time()
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[v51-train] START device={device} NO_SUBMIT={NO_SUBMIT} $0cloud", flush=True)

    g_tr = np.load(OUT / "grid_f0_tr.npy")
    g_va = np.load(OUT / "grid_f0_va.npy")
    g_te = np.load(OUT / "grid_f0_te.npy")
    y_tr = np.load(OUT / "y_f0_tr.npy").astype(np.float32)
    y_va = np.load(OUT / "y_f0_va.npy").astype(np.float32)
    assert g_va.shape[0] == 139992 and g_te.shape[0] == 299984

    if args.smoke:
        # stratified-ish head for wiring
        rng = np.random.RandomState(0)
        pos = np.where(y_tr == 1)[0]
        neg = np.where(y_tr == 0)[0]
        idx = np.concatenate([
            rng.choice(pos, size=min(400, len(pos)), replace=False),
            rng.choice(neg, size=min(7600, len(neg)), replace=False),
        ])
        rng.shuffle(idx)
        g_tr, y_tr = g_tr[idx], y_tr[idx]
        g_va, y_va = g_va[:2000], y_va[:2000]
        g_te = g_te[:2000]
        args.epochs = 1
        print(f"[v51-train] SMOKE n_tr={len(y_tr)} n_va={len(y_va)}", flush=True)

    # class imbalance: pos_weight
    n_pos = float((y_tr == 1).sum())
    n_neg = float((y_tr == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)

    model = CompactCNN2D(in_ch=g_tr.shape[1], width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    tr_ds = TensorDataset(torch.from_numpy(g_tr), torch.from_numpy(y_tr))
    va_ds = TensorDataset(torch.from_numpy(g_va), torch.from_numpy(y_va))
    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=args.batch * 2, shuffle=False, num_workers=0)

    use_amp = device.type == "cuda"  # MPS AMP historically flaky; keep fp32 on MPS
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_auc, best_state, best_ep = -1.0, None, -1
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_acc, n_seen = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
                logits = model(xb)
                loss = crit(logits, yb)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            loss_acc += float(loss.item()) * len(yb)
            n_seen += len(yb)
        sched.step()

        model.eval()
        logits_va = []
        with torch.no_grad():
            for xb, _ in va_loader:
                xb = xb.to(device)
                logits_va.append(model(xb).float().cpu().numpy())
        logits_va = np.concatenate(logits_va)
        # score as probability for AUC (monotone)
        prob_va = 1.0 / (1.0 + np.exp(-np.clip(logits_va, -50, 50)))
        auc = float(roc_auc_score(y_va, prob_va)) if len(np.unique(y_va)) > 1 else float("nan")
        history.append({"epoch": ep, "loss": loss_acc / max(n_seen, 1), "va_auc": auc})
        print(f"[v51-train] ep={ep}/{args.epochs} loss={history[-1]['loss']:.5f} va_auc={auc:.6f}", flush=True)
        if auc > best_auc:
            best_auc, best_ep = auc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def predict(arr):
        ds = DataLoader(TensorDataset(torch.from_numpy(arr)), batch_size=args.batch * 2, shuffle=False)
        outs = []
        with torch.no_grad():
            for (xb,) in ds:
                outs.append(model(xb.to(device)).float().cpu().numpy())
        logits = np.concatenate(outs)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))

    if args.smoke:
        print("[v51-train] SMOKE done — not writing production preds", flush=True)
        return

    oof = predict(g_va).astype(np.float32)
    te = predict(g_te).astype(np.float32)
    assert oof.shape == (139992,) and te.shape == (299984,)
    assert np.isfinite(oof).all() and np.isfinite(te).all()

    p_oof = OUT / "vision_f0_oof.npy"
    p_te = OUT / "vision_f0_test.npy"
    np.save(p_oof, oof)
    np.save(p_te, te)
    meta = {
        "NO_SUBMIT": True,
        "device": str(device),
        "model": "CompactCNN2D",
        "width": args.width,
        "epochs": args.epochs,
        "best_epoch": best_ep,
        "fold0_roc_auc": best_auc,
        "history": history,
        "batch": args.batch,
        "lr": args.lr,
        "pos_weight": float(n_neg / max(n_pos, 1.0)),
        "wall_clock_sec": round(time.time() - t0, 2),
        "sha256": {"vision_f0_oof.npy": sha256_file(p_oof), "vision_f0_test.npy": sha256_file(p_te)},
        "shapes": {"oof": list(oof.shape), "test": list(te.shape)},
        "cloud_spend_usd": 0.0,
        "pods": 0,
    }
    (OUT / "vision_f0_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[v51-train] DONE best_ep={best_ep} auc={best_auc:.6f} wall={meta['wall_clock_sec']}s", flush=True)
    print("[v51-train] NO_SUBMIT", flush=True)


if __name__ == "__main__":
    main()
