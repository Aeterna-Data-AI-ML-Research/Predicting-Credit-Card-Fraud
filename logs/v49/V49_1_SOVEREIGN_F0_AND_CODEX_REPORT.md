# V49.1 Sovereign Fold-0 Canary + Codex

- **verdict: FAIL / NO_SCALE** — no completed Fold-0 signal
- **NO_SUBMIT=True** · **0 Kaggle submissions** · HARD STOP
- Folds 1–4: **not launched**

## Pod

| | |
|---|---|
| id | `kdtub3rvhodtoq` (`v49-sovereign-f0-canary`) |
| GPU | Secure **NVIDIA A40** · **$0.59/hr** (CA-MTL-1) |
| created → terminated | 2026-11-29T16:08:43Z → ~16:40Z (~32 min) |
| teardown | MCP `delete-pod` **204**; `get-pod` **404** |
| V49 pods remaining | **0** (`$0.00/hr` V49) |
| V49 GPU estimate | **~$0.31** |
| prepaid | $42.149 → $41.600 (account Δ includes other billing) |

On-pod 2.5h `runpodctl` dead-man **not armed** (no `RUNPOD_API_KEY` in container). Local MCP finally terminated **this** pod only.

**Foreign pod safety:** PRE_EXISTING included `0y9fo6esfx825a` (`ntl-q8v6-op36k`). This script never stopped/SSH’d/removed it (only deleted `kdtub3rvhodtoq`). Post-teardown `list-pods` returned `[]` — foreign pod disappeared independently of this canary.

## Codex preflight

`PATCH_LIST` (3 fixes applied before boot):
1. TabPFN 1k query chunks + sequential bag VRAM checks + free cache
2. Nested Field-24 LR inside `tr_sf` for gate; combo DIAG_ONLY
3. `on_pod.sh` continues after W1 failure; local ~8500s hard kill

Smoke: W1/W2/W3 **SMOKE_OK**.

## Workers

| Worker | Status | Detail |
|---|---|---|
| W1 TabPFN-3.5 | **TABPFN_AUTH_SKIP** | No `HF_TOKEN` / `TABPFN_TOKEN` |
| W3 gpt2_med Field-24 | **SKIP_NO_CKPT** | `fold_0.pt` 3.4GB upload ~1MB/s — aborted to save budget |
| W2 Target-Anywhere GPT-2 | **PACE_ABORT** | pretok OK (`max_seq=207`, 0% trunc, class toks 6407/10352); rps=135.6; train_ETA=275m; total_ETA=**924m** ≫ 55m gate |

Root cause W2: CPU Python `assemble_batch` too slow for full `tr0×4ep` under canary budget. Not a modeling FAIL — infra/throughput abort.

## Step 2 gate

- signals completed: **0**
- any_pass: **false**
- promotion: **NO_SCALE**
- projected F1–4 if a winner had passed: 4×A40 × ~90m ≈ **$3.54** (not spent)

## Codex post-mortem

**`FREEZE_AND_LOCK_FINAL2`**
- Pick #1 — `sub1_areeb95794_pct100.csv` (59103659), public pin **0.95794**
- Pick #2 — `sub2_areeb70_tarunAG30.csv` (59103669), 70/30 Areeb–Tarun AG hedge (**0.95794**)
- No ≤$1 W2 retry — needs ~17× end-to-end speedup to clear the 55-min gate

## Decision

**HARD STOP. NO_SUBMIT=True. 0 submissions. Do not auto-launch Folds 1–4.**

