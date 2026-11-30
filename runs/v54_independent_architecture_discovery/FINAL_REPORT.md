# V54 Final Research Report — Independent Architecture Discovery

**NO_SUBMIT=True** · **$0** · **0 pods** · Freeze **2026-11-30 19:59 UTC**  
**Codex V54-1 verdict: STOP**

## Baselines (verified from disk)

| Baseline | OOF AUC | Notes |
|----------|---------|-------|
| Champion `z_modern_pub+Zr` | **0.952652** | Final-2 Pick #2 CV hedge |
| Exploratory R4 LOMO | **0.952758** | +10.01e-5 vs champ; Scale-PASS; research ceiling of cached stack |

## Final-2 (unchanged)

1. **59103659** — tip / public **0.95794**
2. **59113526** — honest CV **0.95324** (OOF 0.952652)

---

## Executive verdict

No authentic independent architecture cleared Gate 1 (+2e-5 vs R4, sf≥3). R4 remains the best verified research OOF. Codex V54-1 ordered **STOP**.

---

## Method outcomes

| ID | Method | Authentic? | Result | Codex |
|----|--------|------------|--------|-------|
| — | Phase0b TabM/RealMLP/TabPFN OOF re-gate | prior OOFs | All blends **hurt** vs pure R4 | STOP |
| A01 | xRFM 0.4.5 smoke ≤30k / 300s | **Yes** | solo F0 0.9206; blend −5.43e-5 | **KILL** |
| A02 | Adaptive RFF | Yes (sklearn) | blends −8 to −24e-5 vs champ | **KILL** |
| A03 | Kernel/HGB residual | Yes | ≈ R4 (no lift) | **KILL** |
| A04 | Yandex TabM (MPS) | **Yes** (`vendor/tabm`) | solo F0 0.9288; blend −13.5e-5 | **KILL** |
| A05 | TabICLv2 | Yes (prior V39) | prior F0 fail | **KILL** |
| A06 | RealMLP (pytabkit) | — | Py3.14 install conflict | **FEASIBILITY_FAILURE** |
| A07 | TabPFN own retrain | — | no token / prior AUTH_SKIP; public OOF re-gate fail | STOP/KILL |
| A08 | TabDPT 1.3.2 | **Yes** | MPS float64 fail; CPU full F0 solo 0.9405; blend −4.63e-5 sf=0 | **KILL** |
| A09 | ModernNCA / TALENT | No | not installed | **ASSET_GAP** |
| A10 | LimiX foundation | No | PyPI `limix` ≠ LimiX-2M | **ASSET_GAP** |
| A11 | Oblique-like SRP+ET | Partial | negative | **KILL** |
| A12 | BART | — | 700k infeasible | **FEASIBILITY_FAILURE** |
| A13 | FT-Transformer (`rtdl`) | — | Py3.14 install conflict | **FEASIBILITY_FAILURE** |
| A14 | SCARF/VIME/SAINT/TabNet | proxies only prior | deferred / low EV | STOP |

### TabDPT note

A 5k-subset smoke falsely suggested +56e-5 blend lift. **Full Fold-0** (20k context, 139992 preds, ~22 min CPU) falsified it: best blend **−4.63e-5**, sf=0.

### TabM authenticity

Used official Yandex `tabm.py` (`TabM.make`), **not** the homemade paradigm MLP.

---

## Best research candidate

Still **R4 LOMO** exploratory artifact:  
`out/v52_v53/HOLD_R4_LOMO_Psuper_EXPLORATORY_NOSUBMIT.csv`  
OOF **0.952758** · Δ vs champ **+10.01e-5** · **NOT submitted**.

No new ensemble was justified (no independent signal).

---

## Selection-bias / evidence strength

- Fold-0 screens used SKF rs=42 Fold-0 only for canaries.
- Full 5-fold Scale gate was **not** entered for any new architecture (none cleared Gate 1).
- Cached-stack R4 remains exploratory under selection pressure from prior V53 search.

---

## Resource consumption

| Item | Value |
|------|-------|
| Cloud spend | **$0.00** |
| RunPod pods | **0** |
| Local | Apple M3 Pro, 18 GB, MPS |
| Notable wall time | TabDPT full F0 ~22 min; xRFM smoke ~4 min; TabM F0 ~12 s |

---

## Artifacts

- Registries: `METHOD_NOVELTY_REGISTRY.json`, `WAVE1_RESULTS.json`, `PHASE0B_REGATE.json`
- A01: `A01_XRFM_SMOKE.json`
- A04: `A04_TABM_FOLD0.json`
- A08: `A08_TABDPT_FEASIBILITY.json`, `A08_TABDPT_FOLD0_STRICT.json`
- Codex: `logs/CODEX_V54_0_REVIEW.txt`, `logs/CODEX_V54_1_REVIEW.txt`
- Scripts: `scripts/v54/`

---

## Recommended next research (post-deadline / new assets)

1. Compatible Python (≤3.12) env for `pytabkit` RealMLP + authentic FT-T.
2. Official ModernNCA/TALENT + LimiX-2M checkpoints if licensing/eligible.
3. Only reopen TabDPT/xRFM with **new** feature geometry (digit/TE bank), not raw columns.

Until then: **keep Final-2**, **NO_SUBMIT**, no further architecture spend under current constraints.
