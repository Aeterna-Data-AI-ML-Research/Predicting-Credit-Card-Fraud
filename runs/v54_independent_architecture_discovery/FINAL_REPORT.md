# V54 Progress Report (interrupted — volume `/Volumes/pics` disconnected)

**NO_SUBMIT=True** · **$0** · Final-2 locked · Freeze **2026-11-30 19:59 UTC**

Baselines verified: champ **0.9526516** · R4 **0.9527579** (+10.01e-5)

Artifacts written under `runs/v54_independent_architecture_discovery/` **before** volume drop.

---

## Phase 0 — Novelty registry

Written: `METHOD_NOVELTY_REGISTRY.json`, `RESEARCH_PLAN.md`, `RESEARCH_STATE.json`.

## Codex V54-0

| Method | Decision |
|--------|----------|
| A01 xRFM | ADVANCE |
| A02 RFF | ADVANCE |
| A03 kernel residual | ADVANCE |
| A11 oblique RF | ADVANCE |
| A09 ModernNCA | ASSET_GAP |
| TabM / RealMLP / TabPFN re-gates | STOP (do not blend into R4) |
| TabICLv2 | KILL |
| TabDPT / LimiX / BART | ITERATE (feasibility) |
| FT-T authentic | STOP through Wave2 priority |
| SCARF/VIME/SAINT/TabNet | STOP pending late |

## Phase 0b — Existing OOF re-gate vs R4

| name | solo | ρ(R4) | blend vs R4 e-5 | vs champ e-5 | advance |
|------|------|-------|-----------------|--------------|---------|
| tabm_busyaprime | 0.9373 | 0.880 | −1.90 | +8.11 | False |
| tabm_harvest_5f | 0.9455 | 0.897 | −5.12 | +4.89 | False |
| realmlp_dig | 0.9485 | 0.963 | −2.39 | +7.62 | False |
| tabpfn_100k | 0.9488 | 0.971 | −1.93 | +8.08 | False |

**Verdict:** none beat pure R4 (+10.01e-5). Low-ρ TabM is diverse but hurts when blended.

## Wave 1 results (`WAVE1_RESULTS.json`)

| Method | Outcome |
|--------|---------|
| A02 RFF 1024 | solo weak (~0.89); blend vs champ **−24e-5** — FAIL |
| A02 multiscale RFF | blend vs champ **−8e-5** — FAIL |
| A03 HGB residual α=0.05 | vs champ **+10.00**, vs R4 **≈0** — no lift over R4 |
| A03b RFF residual | vs champ +9.76..+8.13 — below R4 |
| A11 SRP+ExtraTrees | blend **−6.8e-5** — FAIL (also n_comp>n_features warning) |
| A01 xRFM | package **0.4.5** installed; first fit API-fixed; **Fold-0 hung ~15m** on n≈46k then **volume unmounted** — incomplete |
| A12 BART | FEASIBILITY_FAILURE (700k) |
| pytabkit / rtdl | **ResolutionImpossible** on Python 3.14 |
| tabm pip module | present as `tabm.py` (verify authenticity on resume) |
| tabdpt | PyPI **1.3.2** available (not installed yet) |
| limix on PyPI | genetics package — **not** LimiX foundation model |

**Wave1 best name:** `A03_resid_a0.05` ≈ R4 (not an improvement).

## Blocker (now)

`/Volumes/pics` is **not mounted**. Cannot continue writing to project or finish A01/Wave2 until volume returns.

## Resume checklist

1. Remount `pics` volume.
2. Kill any stale `a01_xrfm` processes.
3. Re-run A01 with smaller n (e.g. 8k/24k) + `time_limit_s=300`.
4. Install `tabdpt==1.3.2`; feasibility smoke OR ASSET_GAP.
5. Wave2: clone Yandex TabM / use compatible Python env for pytabkit; patch MPS.
6. Codex V54-1 after A01 result.
7. Write `FINAL_REPORT.md` under `runs/v54_independent_architecture_discovery/`.

## Final-2

Unchanged: **59103659** + **59113526**. NO_SUBMIT.
