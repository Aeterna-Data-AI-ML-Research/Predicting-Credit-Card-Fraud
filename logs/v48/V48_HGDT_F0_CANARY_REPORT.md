# V48 HGDT-LM v2 Fold-0 canary

- **verdict: FAIL** — do **not** spend ~$2.10 on Folds 1–4
- **NO_SUBMIT=True** · **0 Kaggle submissions** · HARD STOP
- Folds 1–4: **not launched**

## Pod (this run only)

| | |
|---|---|
| id | `g1lsep6ri5qgsz` (`v48-hgdt-f0-canary`) |
| GPU | Secure **NVIDIA A40** · **$0.59/hr** (cap $0.75; Community 4090/4080 SUPER stock **NONE**) |
| DC / CUDA | EU-SE-1 · host CUDA 13.2 · image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` |
| created → terminated | 2026-11-29T14:32:50Z → ~15:05:45Z (~33 min) |
| teardown | MCP `delete-pod` **204**; `get-pod` **404**; **0** V48 pods running |
| V48 GPU estimate | **~$0.32** (`0.59 × 33/60`) |
| prepaid | $43.2189 → $42.7901 (account Δ **$0.4288**, includes disk + a **foreign** A40 still running) |

On-pod 90-min `runpodctl` dead-man was **not armed** (`RUNPOD_API_KEY` absent in the container). Local `try/finally` MCP terminate is what killed **this** pod.

**Foreign pod safety:** PRE_EXISTING at launch was `[]`. After teardown, `list-pods` shows **only** `0y9fo6esfx825a` (`ntl-q8v6-op36k`, Secure A40 **$0.59/hr**, created 14:57:00Z). That pod was **not** created by this script and was **not** stopped, SSH’d, or removed.

## Training

- Local CPU `--smoke`: **SMOKE_OK** (causal leak max_delta=0, `sum(field24)==seq`)
- A1: 2 ep unlab **999,944** (orig20k **absent**; CLS_UNLAB only)
- A2: 6 ep Fold-0 `tr0=559968`, cosine 3e-4→1e-5, 10% y=1 oversample, `val_nll_pos/neg` logged
- A3: K=8 antithetic; `max|sum(field24_llr)-seq_llr_mean|=0`
- Pace at ~3 min: **5248.9 rows/s**, ETA **39.4 min** (<75 abort)
- Wall: **1186.82 s** (~19.8 min train; remainder rsync)
- SHA-256 of all six `.npy` vs `hgdt_v2_f0_meta.json`: **PASS**
- Competitor preds: **not loaded**. AppleDouble `._*` excluded from upload.

## Step 3 gate vs `z_sovereign_v0[f0]` (locked 0.951251)

| metric | value | bar |
|---|---|---|
| (a) seq_llr mean solo F0 AUC | **0.944534** | ≥0.9475 **MISS** |
| (b) OOS LR on `[field24_llr, field24_std]` | **0.944768** | ≥0.9475 **MISS** |
| (c) OOS LGBM + KMAT_68 | skipped (`KMAT_68.npy` not cached) | — |
| `disp_raw` | **0.9992** | [0.92, 1.08] **OK** |
| `KS_raw` | **0.00184** | <0.015 **OK** |
| R²(cand \| z_sovereign_v0[f0]) | **0.911** | collinear with champion |
| leak-free subfold ΔAUC mean | **0.0** | ≥ +8.0e-5 **MISS** |
| positive F0 subfolds | **0/5** | ≥4/5 **MISS** |

`w*` on each `tr_sf` collapsed to 0 (HGDT residual adds no held-out rank lift on `va_sf`).

## Decision

**FAIL.** Hygiene is fine; solo competence and ΔAUC are not. **HARD STOP. NO_SUBMIT=True. 0 submissions. Do not auto-launch Folds 1–4.**
