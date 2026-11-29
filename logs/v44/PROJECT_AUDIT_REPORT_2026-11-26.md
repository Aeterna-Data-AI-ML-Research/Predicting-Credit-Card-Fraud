# Predicting Credit Card Fraud — Project Audit Report

**Date:** 2026-11-26  
**Competition:** [Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Metric:** Public ROC-AUC (rank-sensitive; ties and zone order matter)  
**Live tip lock:** **0.95726** (monya1 / C1 / C3 — three submissions, identical public score)  
**Daily quota after V44 C3 fire:** **6/10** remaining  
**Operating rule:** default `NO_SUBMIT=True`; single-slot fires only on explicit authorize; 0 GPU pods unless explicitly launched

---

## 1. Goal

Maximize **public ROC-AUC** on ~300k test rows (train ~700k, fraud rate ≈ 1.67%), then survive **private** without overfit to the 60k public slice.

| Horizon | Target | Meaning |
|---------|--------|---------|
| Near-term (met) | **≥ 0.95726** | Match / hold the public frontier (monya1) |
| Stretch | **> 0.95726** | Strict lift via clean unclipped continuation or unspanned proprietary residual |
| Private risk | Preserve `ZALL` monotone bottom + avoid board-tilt-only rays | Zones verified on train; `DIR3` mostly public-board geometry |

**Process laws**

- Tip-lock discipline: do not burn slots on Spearman-near-identical micro-jumps without a clear hypothesis.
- Honest 5-fold OOF gates vs locked `z_modern_pub+Zr` (**0.952652**).
- Filter macOS `._*` AppleDouble junk; blacklist leaky stream names.
- Stage candidates with `unique@12dp == 299984`, SHA-256 preflight, then HARD STOP until fire command.

---

## 2. Current live portfolio (2026-11-26)

| File / tip | Public LB | SHA12 | Role |
|------------|----------:|-------|------|
| monya1 (public) | **0.95726** | `4c0ac048ac30` | Tip source: zones + U-space extrap on AG/dennis |
| **C1** unclipped monya | **0.95726** | `f5cbee297509` | Exact algebra, clips removed → unique=299984 |
| **C3** apex crest | **0.95726** | `6489ce11c4c2` | Further α≈0.1355 along unclipped ray; ΔLB=0 |
| Step_AG (goodpjw) | 0.95687 | `5a2c6e7bacb7` | Rate(AC)+0.5·DIR3 |
| Pre-V44 own tip (Step_AB mixes) | 0.95568–0.95569 | various | Local pub⊕prop tip-lock era |

**Held / quarantined (not submitted)**

| Candidate | Status | Why |
|-----------|--------|-----|
| C4 `8396ea8833f2` | Hold | C1 + `u_prop_v44` micro-inject (0.35e-4) |
| C3p5 midpoint+prop | Staged | Tie-branch next step; await fire |
| C2 rate+DIR3+dennis | Quarantine | 14.1e-4 from monya — noisy ray |
| C5 soft-zone fortress | Quarantine | Soft-zone OOF **−3.1e-5** vs z_modern |

Trajectory (selected): Strike ladder **0.95330** → board leap **0.95490** → Step_AB era **0.95569** → V44 public harvest **0.95687 → 0.95726** (plateau).

---

## 3. What we did (method stack)

### 3.1 Modeling & banks

| Layer | What | Role |
|-------|------|------|
| **Public board climb** | goodpjw Step_AB…AG, dennis fusion, monya zones+extrap | Highest LB tips are *rank algebra* on scored files, not new OOF models |
| **`z_modern_pub`** | Locked 5-fold modern stack | OOF ruler **0.952652**; Platt `mean(p_cal)≈0.01673` |
| **Stream banks** | stage7/9, phaseA, v4p, props (~70–270 streams) | Ridge / orth residual search; `._*` filtered |
| **Proprietary vectors** | gpt2_med, delta1_v4, l7_R5, U5_gini10, U_C_tab → `u_prop_v44` | Orth to modern/DIR3/AG/monya; combined R²_nz≈0, small +OOF |
| **Zones Z1–Z4 (`ZALL`)** | Train-zero-fraud regions → forced bottom ranks | Shared by AG→monya lineage; 16,730 test rows |

### 3.2 V44 campaign (this sprint)

1. **STEP1 autopsy (NO_SUBMIT)** — Byte-exact repro of Step_AG & monya1; document AC→AG = `rate`+DIR3; AG→monya = U-extrap + zones.  
2. **STEP2 stage C1–C5 (NO_SUBMIT)** — Unpack dennis/areeb/mzishran; clip-damage counts; DIR3→bank Ridge + OOF β sweep; build `u_prop_v44`; stage unique candidates.  
3. **Fire C1** — Unclipped monya → LB **0.95726** (Δ=0).  
4. **Fire C3** — Apex continuation → LB **0.95726** (Δ=0).  
5. **Phase2 local FwFM_BPE + EBM_GAM (NO_SUBMIT)** — Gate residuals vs z_modern; stage `C3p5` on LB tie.

Key artifacts: `logs/v44/V44_STEP1_HARDENED_AUTOPSY.md`, `V44_STEP2_CANDIDATE_AUDIT.md`, `V44_C3_LIVE_AND_PHASE2_REPORT.md`, `out/v44_step2/`, `out/v44_step3_staged/`.

### 3.3 Earlier eras (context)

- Strike 2→9 LB-gradient ladder to **0.95330**.  
- Public board leap notebooks **0.95490**.  
- V42/V43: macro engines, tip-mix with Step_AB, local 4-engine suite (all ~0 Δe5 on z_modern), Qwen F0 canary plans (pod path gated).

---

## 4. What worked

| Result | Evidence | Why it mattered |
|--------|----------|-----------------|
| **Tip jump 0.95569 → 0.95726** | Submit Step_AG then monya1 | Public frontier is board algebra; harvesting beat local peepholes |
| **Byte-exact AG / monya repro** | max_abs_diff=0 in STEP1 | Safe to surgically edit (clips, α) without mystery drift |
| **C1 unclip = unique 299984, same LB** | Fire ref `58938284` → 0.95726 | Proved [0,1] ceiling ties were cosmetic on *public*; cleaned file ready for private |
| **Forensic clarity on AG** | `FILE_AG = Zr(rate(U(AC))+0.5·DIR3)` | Separated calibration curve vs board direction vs zones |
| **Clip damage quantified** | monya v4: 39≥1 / 111≤0; top-clipped mean rate(AG)≈**0.974** | Motivated C1; documented dennis stub ties (102 floor / 39 ceil → unique 297792) |
| **`u_prop_v44` assembly** | Combined R²_nz vs monya ≈ 0; OOF Δe5 ≈ +0.15 | Honest unspanned residual exists at micro scale (C4 staged) |
| **Submit discipline** | Preflight SHA/rows/ZALL/ρ; HARD STOP | Quota preserved; no accidental C2/C4/C5 burns |
| **Process memory** | Autopsy / candidate / fire / phase2 reports | Audit trail for next slot decision |

---

## 5. What did not work

| Attempt | Outcome | Lesson |
|---------|---------|--------|
| **Local tabular/BPE residuals on z_modern** | V43.2 engines ≈ **+0.00e-5**; V44 FwFM **−1621e-5**, EBM **−1049e-5** | Bank already spans standard 24-col + BPE features; offsets without careful scale destroy AUC |
| **DIR3 as OOF signal** | Bank R²_nz ≈ **0.073**; β>0.05 OOF negative | Mostly **60k-board tilt**, not generalizable fraud signal |
| **Hard / soft zone packs as OOF lift** | Zones fail honest E>10 / soft-zone C5 OOF **−3.1e-5** | Zones help *public tip algebra* / ranking hygiene more than nested CV |
| **C3 beyond monya on public** | LB **0.95726** exactly (Δ=0) | Public slice saturated at monya geometry; further α moves Spearman without public gain |
| **dennis “four refinements” live kernel** | Stub copy SHA `043162…` | Cannot recover R3/R4 algebra from current notebook; historical formulas only via goodpjw docs |
| **HF `GPT2TokenizerFast` on Py3.14** | `tokenizers` / PyO3 build fail | Used **tiktoken gpt2** equivalent for Phase2 |
| **`interpret` EBM** | Not installable in env | Fell back to 12-bag pairwise Ridge step-GAM |
| **MPS full-tensor FwFM** | OOM on 700k×4096 | Fixed by CPU-resident X + streamed batches |
| **Peephole tip mixes &lt;0.30e-4 (pre-V44)** | Flat / terminated | Micro Spearman noise ≠ LB |

---

## 6. Risk & private outlook

| Risk | Assessment |
|------|------------|
| Public plateau at 0.95726 | Three distinct files (monya / C1 / C3) score identical — public cannot rank further α |
| Private differentiation | C1 (no clip ties) and C3 (stronger extrap) *may* diverge privately; C4 adds orth prop |
| Overfit to board DIR3 | Avoid large DIR3 weights; OOF says no |
| Zone fragility | Train ZALL has 0 frauds by construction; orig20k / stress checks showed limited fraud leakage in related audits — still a private bet shared with the whole tip lineage |

---

## 7. Recommended next moves (not authorized)

1. **Hold fire** until a hypothesis that can beat **0.95726** on public *or* a deliberate private-spread bet (C4 / C3p5) with eyes open.  
2. Do **not** resubmit near-duplicate α without a new axis (true OOF-positive residual, new board file, or private-only diversification).  
3. If probing: prefer **C4** or **C3p5** (prop micro) over C2/C5.  
4. Pod Qwen per-field LLR only if nested gate ≥ **+5e-5** on z_modern; else skip — local Phase2 already showed tabular/BPE dead.

---

## 8. HARD STOP status

- **Live tip:** 0.95726  
- **Quota:** 6/10  
- **Open fires:** none  
- **On disk ready:** C4, C3p5  
- **Quarantined:** C2, C5  
- **Phase2:** complete, `NO_SUBMIT`, 0 pods  

---

*Generated for audit from V44 autopsy/candidate/fire/phase2 logs and live Kaggle submission history (2026-11-26).*
