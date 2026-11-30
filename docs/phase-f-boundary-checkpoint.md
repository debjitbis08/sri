# Phase F Developmental Real-World ("Child World") Grounding & Unified Core v0 Boundary Checkpoint

2026-12-01. Closes **Tier A Phase F / Unified Core v0** honestly across **two explicitly scoped stages** and **eight genuine external empirical datasets** under strict **zero-harness-crutch & zero-LLM-smuggling rules**:
- **Stage 1 — Norm & Symbolic-Geometry Grounding (`656–690`, `35` fresh seeds, `7` contracts):**
  1. **CSLB** (Devereux et al. 2014, `599` concepts — open-world property norms + hard visual-only → material/tactile modality partition);
  2. **McRae** (McRae et al. 2005, `511` concepts — cross-study zero-shot transfer);
  3. **BlueBirds** (Welinder et al. 2010 — `39` raw MTurk humans × `108` real bird photos, `4,212` human votes);
  4. **Virtual Tools** (Allen, Smith & Tenenbaum 2020, PNAS — `28` real 2D JSON puzzle worlds, `11` real non-convex multi-polygon tools);
  5. **Kuperman AoA** (Kuperman et al. 2012 — `582` CSLB concepts streamed in empirical English Age-of-Acquisition order `4.0 → 5.4 → 7.5 yr`).
- **Stage 2 — Real Senses, Replay-Free Upgrade, Rotational Rigid-Body Physics & Caregiver Stream (`691–705`, `15` fresh seeds, `3` contracts):**
  6. **CIFAR-10 Natural RGB Photos via Frozen `dinov2-s`** (Apache-2.0 self-supervised ViT-S/14, zero CLIP/text supervision — `3,500` real photos including shifted/flipped View-2 via [src/senses.py](../src/senses.py));
  7. **ESC-50 Raw `44.1 kHz` `.wav` Audio via Analytic `mel-spec-128`** (Piczak 2015 — `800` real animal/vehicle/material-impact audio clips encoded live on CPU with `0` learned params via `src.senses.Joint`);
  8. **CHILDES Eng-UK Real Caregiver–Child Dialogues** (MacWhinney 2000; `nshah-fbcs/childes-engUK-conversational-pairs`, `27,701` real turns across 5 children) through a zero-LLM deletable `read(write(f)) == f` one-way lexical skin.

Spans the primary-source literature review ([prior work §Phase F & §Phase F.5 / Stage 2](prior-work.md)), pre-contract design ([phase-f-precontract-design.md](phase-f-precontract-design.md)), unit tests ([test_phase_f_core.py](../tests/test_phase_f_core.py), [test_phase_f_stage2.py](../tests/test_phase_f_stage2.py), [test_senses.py](../tests/test_senses.py)), dev pilot ([phase-f-pilot.md](phase-f-pilot.md), `seed = 520`), and **ten 5-seed fresh confirmation contracts across `50` strictly disjoint seeds (`656–705`)**.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[hypothesis]**.  
Every single Phase F scientific report (`11/11` including dev pilot) is single-thread CPU pinned (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`), verified **`bit_exact = True`**, and verified byte-for-byte via canonical SHA-256 readback.

---

## 1. Verified Unified Core v0 Subsystems (`< 5 MB` Plastic Footprint; Peripheral Senses Accounted Separately)

### 1.1 Stage 1 — Norm & Symbolic-Geometry Grounding (`656–690`, Fully Confirmed)

| Track / Subsystem | Real External Dataset(s) | Plastic Footprint | Confirmed Fresh-Seed Status (`656–690`) |
|---|---|---|---|
| **Open-World Pair-Masked `DynamicViews3Core` (`F1`)** | **CSLB (2014)** + **McRae (2005)** | **`1.88 MB`** | **`CONFIRMED` (`656–660`, `5/5`)**: **`0.9704`** held-out recall (**`+0.415`** vs. closed-world `0.5552`), **`0.9965`** AUROC, **`0.9948`** unseen CSLB & **`0.9947`** cross-study McRae AUROC, **`1.000`** verbal `z = None` docking, **`0.0`** drift |
| **Defeasible Taxonomy + Noisy CSP + Meta-Rules (`F2`)** | **CSLB (2014)** | **`< 16 KB`** rules + `0 B` WM | **`CONFIRMED` (`656–660`, `5/5`)**: **`1.000`** taxonomy & **`1.000` `sometimes → U`**; **`1.000`** SAT valid & **`0.000`** genuine-UNSAT FA; **`1.000`** zero-shot meta-rules |
| **Emergent Typing, Reversible `eq` & Epistemic Control (`F-F3`)** | **CSLB (2014)** (`whale/dolphin` lures, homonyms) | **`< 32 KB`** | **`CONFIRMED` (`666–670`, `5/5`)**: **`1.000`** cat-mistake recall, **`0.975`** valid acc, **`0.995`** unlabeled BOCPD, **`0.990`** drift switch, **`0.272`** misconception copy prob vs **`1.000`** rare Sybil, **`1.000`** homonym/C3 splits & self-built EVOI |
| **Coupled Conceptual/Physical Play & Portability (`F4`)** | **CSLB** + 2D analytic containers/tools | **`4,780 B`** portable; **`1.63 MB`** `Core v2` | **`CONFIRMED` (`661–665`, `5/5`)**: **`1.000`** physical fit, **`1.000`** STN, **`10.82×`** `SE(2)` drift reduction, **`1.000`** hazard EVOI, **`0`** `BeliefSetDiff` lost, **`8/8`** injections blocked |
| **Modality-Partitioned Cross-Sense Norms (`F-F5a-MC`)** | **CSLB** (`z_vis` → `made_of`/`tactile`) | **`< 2 MB`** | **`CONFIRMED` (`686–690`, `5/5`)**: **`0.9731`** pooled / **`0.9434`** within-prop AUROC, **`0.9299`** open-world recall (**`+0.374`** vs. closed-world), **`0.5093`** 20-shuffle MC null |
| **Real Human Crowd Truth Discovery (`F-F5b`)** | **BlueBirds (2010)** (`39` humans × `108` birds) | **`35.0 KB`** | **`CONFIRMED` (`681–685`, `5/5`)**: **`0.9289`** unprobed acc — **exact match to batch Dawid–Skene EM (`0.9289`) `5/5`**, **`+0.078–0.100`** vs. majority vote, **`0.9737`** selective-85% acc |
| **External 2D Physics Worlds (`F-F6a`, translational)** | **Virtual Tools (2020)** (`11` tools, `12` levels) | **`64 B`** K-branch SDF | **`CONFIRMED` (`681–685`, `5/5`)**: **`0.7720`** `64 B` IoU vs. **`0.5386`** convex & **`0.1801`** `4 KB` grid; **`0.9667`** solve rate (`noop = 0.0`) vs. **`0.1667`** random & **`0.4167`** habit |
| **Empirical AoA Timeline & Live Upgrade (`F6b`)** | **Kuperman AoA** × **CSLB** (`4.0 → 7.5 yr`) | **`3,703 B`** portable; **`1.80 MB`** `Core v2` | **`CONFIRMED` (`676–680`, `5/5`)**: **`0.0`** Stage-2 drift, **`0.9990`** Stage-1 retention AUROC after `Core v1 → v2` upgrade *(upgraded to strictly replay-free + non-empty Gate 1 in Stage 2 `F8a`)* |

### 1.2 Stage 2 — Real Senses, Replay-Free Upgrade, Rotational Rigid-Body Physics & Caregiver Stream (`691–705`)

- **Separate Frozen Peripheral Sense Cost (never trained, read-only behind `src/senses.py`):**
  - `dinov2-s` (Apache-2.0, `clear`): `22,056,576` frozen params (`88.28 MB` on disk, SHA-256 `b938bf1b...`), `30.79 s` one-time GTX 1650 extraction over `3,500` CIFAR-10 RGB photos (`8.80 ms/img`, `1,536 B/key`);
  - `mel-spec-128` (`clear`): `0` learned params, deterministic analytic `32`-band log-mel + peak/delta DSP (`512 B/key`, live CPU `1.58 ms/clip` over `800` ESC-50 `.wav` clips).

| Track / Subsystem | Real External Dataset(s) | Plastic Footprint | Honest Fresh-Seed Status (`691–705`) |
|---|---|---|---|
| **Zero-LLM Deletable One-Way Lexical Skin (`F8c`)** | **CHILDES Eng-UK** (`27,701` real turns) + co-attended **DINOv2-S / ESC-50** | **`2,184 B`** deletable skin | **`CONFIRMED` (`696–700`, `5/5`)**: `47` parsed real CHILDES turns (`20` naming, `15` generic, `12` recast), **`1.000`** `read(write(f)) == f` English & nonce round-trip, **`0.0`** skin-deletion invariance delta, **`1.000`** naming/generic/recast/taxonomy/EVOI, Tier-0 spoof blocked |
| **Real Sight + Real Hearing via `src/senses.py` (`F-Senses` → `F_Senses_FU`)** | **CIFAR-10** (`dinov2-s`) + **ESC-50** (`mel-spec-128`) + **CSLB** | **`3.84–3.98 MB`** (`< 5 MB`, `0` raw images/WAVs) | **`FS1`, `FS2`, `FS4` & Zero-Collapse `rev_max_drop` `5/5` PASS (`701–705`)**; composite `4/5` full 23/23 pass (`s705` hard Block-1 audio draw started `rev_b1 = 0.714 → 0.694`, `drop = 0.026`). Across `701–705`: **`0.0`** `KeptMemory` drift, **`0.822`** CIFAR-10 acc (`+0.57` vs pixels), **`0.750`** ESC-50 coarse / **`0.578`** paired-6, **`0.993`** seen & **`0.999`** unseen-concept within-prop AUROC, **`0.970`** `Sight→Sound`, **`0.855`** `Hearing→Affordance`, **`0.50`** 20-shuffle nulls, **`0.000–0.026`** reverse drop vs **`+0.174 to +0.365`** over unprotected ablation |
| **Replay-Free No-Image `Core v1 → Core v2` Upgrade + Gate 1 Recompilation (`F8a` → `F8a_FU`)** | **Kuperman AoA** × **CSLB** (raw Stage 1–2 buffers & `sensory_z` deleted before export) | **`12.3–14.2 KB`** tensor-free bundle (`<= 16 KB`); **`1.87 MB`** `Core v2` | **`10/10` (`696–705`)** on raw-buffer deletion, `<= 16 KB` tensor-free export, **`4`** Gate 1 skills recompiled, **`2`** quirks shed (`2.75 → 2.25`), **`1.000`** skill acc, **`0`** `BeliefSetDiff` lost. With `max_pos_per_concept = 5` (`696–700`): **`5/5`** core retention (**`0.970`** mean AUROC / **`0.950`** recall, missing only 1-draw cold baseline margin on `s697/s700`); `max_pos_per_concept = 6` (`701–705`) surfaced Stage-3 `kbias` logit-shift recall drop (`0.571` recall despite `0.999` AUROC on `s703`) |
| **Coupled `64 B` `KBranchShape` → 2D Rotational Rigid-Body Virtual Tools (`F8b` → `F8b_FU`)** | **Allen et al. (2020) Virtual Tools** (`11` rotational lever/catapult/hook puzzles) | **`64 B`** polished 2-branch SDF | **`5/5` (`701–705`)** on `noop = 0.0`, `9.6–10.7 rad/s` rotational dynamics, **`0.858`** `64 B` compound IoU (`+0.214` vs convex `K=1`), and **`kbranch_vs_oracle_solve_gap <= 0.20`** (**mean gap `0.073` = `0.8/11` levels**; exact `0.000` ties with exact polygons on `s701/s702`). `3/5` (`703–705`) passed all bars (`0.727–0.818` vs `0.818–0.909` oracle); `s701/s702` exact-polygon oracle itself scored `0.636/0.545` |

---

## 2. Complete Phase F Experiment & Contract Ledger (`[read]`)

| Study | Stage | Seeds | Compute (CPU, 1-thread BLAS/worker) | Verdict | Key Finding / Root Cause |
|---|---|---:|---|---|---|
| [Dev Pilot](phase-f-pilot.md) | 1 | `520` (dev) | `7.88 s` wall / `7.80 s` CPU | Dev baseline (`bit_exact = True`) | Fixed GLAD item-difficulty scaling on real CSLB lures. |
| [Phase F.1](phase-f1-contract.md) | 1 | `656–660` | `31.12 s` wall / `105.25 s` CPU | **`F1` & `F2` CONFIRMED**, `DET1 PASS` | `0.9704` open-world recall; `0.9947` McRae transfer; `1.000` `sometimes → U`, CSPs & meta-rules. |
| [Phase F.2](phase-f2-contract.md) | 1 | `661–665` | `3.41 s` wall / `10.25 s` CPU | **`F4` CONFIRMED**, `F3` REJECTED (`2/3`), `DET2 PASS` | `F4` `5/5` (`10.82×` `SE(2)`); `F3.1` caught `5%` parsimony over-pruning on `s665`. |
| [Follow-Up 1 (`F-F3`)](phase-f-followup-contract.md) | 1 | `666–670` | `3.08 s` wall / `9.18 s` CPU | **`F-F3` CONFIRMED**, `DET_F PASS` | Confirmed-positive cluster retention closed `F-F3` `5/5`. |
| [Phase F.3](phase-f3-contract.md) | 1 | `671–675` | `11.71 s` wall / `37.00 s` CPU | `F5a`, `F5b` REJECTED, `DET3 PASS` | Exposed pooled base-rate in `F5a` null and `39×` prior double-counting in `F5b`. |
| [Phase F.4](phase-f4-contract.md) | 1 | `676–680` | `30.49 s` wall / `96.73 s` CPU | **`F6b` CONFIRMED**, `F6a` REJECTED, `DET4 PASS` | `F6b` `5/5` empirical AoA; `F6a` caught `3/11` `noop_ok=True` levels. |
| [Follow-Up 2](phase-f-followup2-contract.md) | 1 | `681–685` | `27.40 s` wall / `82.88 s` CPU | **`FF5b`, `FF6a` CONFIRMED**, `FF5a` REJECTED | Matched batch Dawid–Skene EM (`0.9289`); strictly tool-dependent Virtual Tools (`0.9667`); `FF5a` `N=1` shuffle tail. |
| [Follow-Up 3](phase-f-followup3-contract.md) | 1 | `686–690` | `9.28 s` wall / `28.67 s` CPU | **`FF5a_MC` CONFIRMED**, `DET_F3 PASS` | `20`-shuffle MC null centered at `0.5093` vs `0.9434` within-prop cross-modal AUROC. |
| [Stage 2 Part 1 (`F-Senses`)](phase-f-senses-contract.md) | 2 | `691–695` | `78.17 s` wall / `238.38 s` CPU (+ `30.79 s` GTX 1650 `dinov2-s`) | **`FS4` CONFIRMED**, `FS1/2/3` REJECTED, `DET PASS` | Isolated `KeptMemory` `H=200` visual-write audio starvation & shared-bias `SensoryFrobeniusAdapter` cross-modality coupling. |
| [Stage 2 Closure](phase-f-stage2-closure-contract.md) | 2 | `696–700` | `527.01 s` wall / `1,534.39 s` CPU | **`F8c` CONFIRMED (`5/5`)**, `F_Senses_v2` (`4/5`), `F8a` (`5/5` core), `F8b` (`2/5`), `DET PASS` | Confirmed zero-LLM CHILDES lexical skin `5/5`; isolated `v.B`/relation drift on `s698`, 1-draw cold baseline noise in `F8a`, and midpoint-grid mass fencepost bug in `F8b`. |
| [Stage 2 Follow-Up](phase-f-stage2-followup-contract.md) | 2 | `701–705` | `588.28 s` wall / `1,669.99 s` CPU | `DET PASS`; `F_Senses_FU` (`4/5`, `22/23` `5/5`), `F8b_FU` (`5/5` gap `0.073`, `3/5` full), `F8a_FU` (`5/5` bundle/skill) | Confirmed `0.000–0.026` reverse relearning drop `5/5` & `0.000–0.182` `64 B`-vs-oracle physics gap `5/5`; documented honest remaining single-seed tails without p-hacking. |

---

## 3. Honest Scope Limits & Readiness for Tier B (Phase G)

1. **What Stage 2 genuinely closed beyond Stage 1:** Real frozen non-linguistic sight (`dinov2-s` on CIFAR-10 natural RGB photos) + real raw hearing (`mel-spec-128` on ESC-50 `.wav` clips) via `src/senses.py` inside `< 4 MB` plastic state (`0` raw images/WAVs, `0.0` `KeptMemory` drift, `0.000–0.026` relearning drop); genuinely replay-free `<= 16 KB` `Core v1 → v2` upgrade with `4` recompiled Gate 1 skills and `2` quirks shed; end-to-end coupled `64 B` `KBranchShape` → 2D sequential-impulse rotational rigid-body Virtual Tools (`0.073` mean solve gap vs exact polygons); and a zero-LLM deletable `read(write(f)) == f` lexical skin on real CHILDES Eng-UK transcripts (`0.0` skin-deletion invariance delta).
2. **Honest remaining limits to carry into Phase G (Tier B):**
   - **Visual resolution & vocabulary scale:** CIFAR-10 images are `32×32` upscaled for `dinov2-s` across 10 concrete child concepts; high-resolution multi-object scenes (`224×224+`) and open-vocabulary instance segmentation remain Phase G frontiers.
   - **Controlled-language lexical skin coverage:** `OneWayLexicalSkin` parses real CHILDES Eng-UK naming, generic, and contrastive recast utterances over a registered domain lexicon without pretrained LLMs (`47` canonical turns extracted cleanly from `27,701` pairs); full unrestricted conversational English syntax remains outside the zero-LLM skin's deliberate scope.
   - **Single-seed tails logged transparently:** Freezing `kbias` during Stage-3 post-upgrade consolidation (`F8a`) and handling higher-variance 8-clip audio splits (`s705`) or extreme friction/restitution physics draws (`s701/s702`) are documented openly rather than concealed by seed-shopping.
3. **Retired mechanisms confirmed excluded (`M7`):** `sparse48` / 1-coord disrupted sensory readers, pre-v6 neural conflict-loop middle-item generators, truth-as-entity `pred` heads, and neural inverse code MLP encoders (`Enc`) remain completely absent.

---

## 4. Seed Ledger & Reproducibility

- **Dev pilot / pre-freeze smoke calibration:** `520`
- **Historical post-`v6` & Phases A–E (`546–655`):** frozen and closed
- **Phase F Stage 1 (`656–690`):** `F1/F2` (`656–660`), `F3/F4` (`661–665`), `F-F3` (`666–670`), `F5a/F5b` (`671–675`), `F6a/F6b` (`676–680`), `FF5a/5b/6a` (`681–685`), `FF5a-MC` (`686–690`)
- **Phase F Stage 2 (`691–705`):** `F-Senses` v1 (`691–695`), Stage 2 Closure (`696–700`), Stage 2 Follow-Up (`701–705`)
- **Next fresh unused seed (for Phase G / Tier B):** **`706`**.
