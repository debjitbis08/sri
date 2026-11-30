# Phase F Developmental Real-World ("Child World") Grounding & Unified Core v0 Boundary Checkpoint

2026-11-30. Closes the **complete Tier A Phase F / Unified Core v0** developmental real-world grounding line across **five genuine external empirical datasets** under strict **zero-harness-crutch & zero-LLM-smuggling rules**:
1. **CSLB** (Devereux et al. 2014, `599` concepts — full open-world property norms + hard visual-only → material/tactile modality partition);
2. **McRae** (McRae et al. 2005, `511` concepts — cross-study zero-shot transfer);
3. **BlueBirds** (Welinder et al. 2010 — `39` real raw MTurk humans × `108` real bird photographs, `4,212` human votes);
4. **Virtual Tools** (Allen, Smith & Tenenbaum 2020, PNAS — `28` real external 2D JSON puzzle worlds, `11` real non-convex multi-polygon tools, `12` strictly tool-dependent `SpecificInGoal` worlds);
5. **Kuperman AoA** (Kuperman, Stadthagen-Gonzalez & Brysbaert 2012 — `582` CSLB concepts streamed strictly in empirical English Age-of-Acquisition order from `~4.0 yr → ~5.4 yr → ~7.5 yr` with live mid-stream `Core v1 → Core v2` upgrade).

Spans the primary-source literature review ([prior work §Phase F](prior-work.md#phase-f-developmental-real-world-child-world-grounding--unified-core-v0-2026-11-30)), pre-contract design ([phase-f-precontract-design.md](phase-f-precontract-design.md)), unit tests ([test_phase_f_core.py](../tests/test_phase_f_core.py), `7/7` PASS), dev pilot ([phase-f-pilot.md](phase-f-pilot.md), `seed = 520`), and **seven 5-seed fresh confirmation/follow-up contracts across `35` strictly disjoint seeds (`656–690`)**:
[phase-f1-contract.md](phase-f1-contract.md) (`656–660`), [phase-f2-contract.md](phase-f2-contract.md) (`661–665`), [phase-f-followup-contract.md](phase-f-followup-contract.md) (`666–670`), [phase-f3-contract.md](phase-f3-contract.md) (`671–675`), [phase-f4-contract.md](phase-f4-contract.md) (`676–680`), [phase-f-followup2-contract.md](phase-f-followup2-contract.md) (`681–685`), and [phase-f-followup3-contract.md](phase-f-followup3-contract.md) (`686–690`).

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[hypothesis]**.  
Every single Phase F scientific report (`8/8`) is single-thread CPU pinned (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`), verified **`bit_exact = True`**, and verified byte-for-byte via canonical SHA-256 readback.

---

## 1. Verified Unified Core v0 Subsystems (`phase_f_core.py`, `< 2 MB` Persistent Footprint)

| Track / Subsystem | Real External Dataset(s) | Persistent Footprint | Confirmed Fresh-Seed Status (`656–690`) |
|---|---|---|---|
| **Open-World Pair-Masked `DynamicViews3Core` (`F1`, Tweaks 1 & 2)** | **CSLB (2014)** + **McRae (2005)** | **`1.88 MB`** (`≪ 5 MB`) | **`CONFIRMED` (`656–660`, `5/5`)**: **`0.9704`** held-out co-true recall (**`+0.415`** vs. closed-world's `0.5552`), **`0.0283`** false-poisoned (`13.6×` lower), **`0.9965`** AUROC, **`0.9948`** unseen noisy CSLB AUROC, **`0.9947`** cross-study McRae AUROC, **`1.000`** verbal `z = None` docking, **`0.0`** entity/logit drift |
| **Defeasible Taxonomic Inheritance + Track 1c Noisy CSP + Meta-Rules (`F2`, Tweak 3 & Components #1, #4)** | **CSLB (2014)** | **`< 16 KB`** rules + `0 B` persistent WM slate | **`CONFIRMED` (`656–660`, `5/5`)**: **`1.000`** taxonomy & **`1.000` `sometimes → U`** (vs. `0.458` / `0.000` flat-feature); **`1.000` (`0/120` spurious UNSAT)** SAT valid & **`0.000` (`0/60`)** genuine-UNSAT FA (vs. `0.000` hard AC-3); **`1.000`** zero-shot meta-rules (vs. `0.100` code-MLP) |
| **Emergent Typing, Reversible `eq` & De-Scaffolded Epistemic Control (`F3` → `F-F3`, Tweak 4 & Components #2, #3)** | **CSLB (2014)** (`whale/dolphin → fish` lures, homonyms) | **`< 32 KB`** | `F3` (`661–665`) caught `5%` parsimony over-pruning on `s665`; **`F-F3 CONFIRMED` (`666–670`, `5/5`)**: **`1.000`** cat-mistake recall, **`0.975`** valid acc, **`0.995`** unlabeled BOCPD (vs. `0.500` global), **`0.990`** drift switch, **`0.272`** misconception copy prob vs. **`1.000`** rare Sybil & uniform Dong, **`1.000`** homonym/C3 splits, **`1.000`** self-built EVOI |
| **Coupled Conceptual/Physical Play & `Core v1 → v2` Portability (`F4`, Tweak 5 & D+E)** | **CSLB** + 2D analytic containers/tools | **`4,780 B`** portable state; **`1.63 MB`** `Core v2` | **`CONFIRMED` (`661–665`, `5/5`)**: **`1.000`** physical fit (vs. `0.500` discrete-only), **`1.000`** STN, **`10.82×`** `SE(2)` drift reduction, **`1.000`** hazard EVOI, **`1.000`** Gate 2 retention (`0` `BeliefSetDiff` lost, `0.0` trust delta), **`1.000`** selective retraction, **`8/8`** injections blocked |
| **True Modality-Partitioned Cross-Sense Grounding (`F5a` → `F-F5a-MC`)** | **CSLB (2014)** (vision-only `z_vis` → held-out `made_of`/`tactile`, verbal targets) | **`< 2 MB`** | `F5a` (`671–675`) & `FF5a` (`681–685`) achieved `0.959–0.981` AUROC while isolating property base-rate bias & `N = 1` shuffle variance; **`F-F5a-MC CONFIRMED` (`686–690`, `5/5`)**: **`0.9731`** pooled AUROC, **`0.9434`** within-property AUROC, **`0.9299`** open-world recall (**`+0.374`** vs. closed-world's `0.5555`), **`0.5093`** 20-shuffle MC null within-prop AUROC (zero leakage!) |
| **Real Raw Human Crowd Truth Discovery (`F5b` → `F-F5b`)** | **Welinder et al. (2010) BlueBirds** (`39` MTurk humans × `108` real birds) | **`35,880 B`** (`35.0 KB <= 40 KB`) | `F5b` (`671–675`) exposed `39×` prior double-counting & ad-hoc `dep.pair_llr` bug on `s673`; replacing with exact Bayes likelihood ratios + `observe_round_with_lure` yielded **`F-F5b CONFIRMED` (`681–685`, `5/5`)**: **`0.9289`** unprobed acc (`90` birds, `18` probes) — **exact match to full-batch Dawid–Skene EM (`0.9289`) on `5/5` seeds**, **`+0.078` to `+0.100`** over majority vote (`0.8378` unp / `0.7593` full), **`0.9737`** selective-85% acc |
| **Real External 2D Physics Worlds (`F6a` → `F-F6a`)** | **Allen et al. (2020, PNAS) Virtual Tools** (`11` non-convex tools + `12` tool-dependent levels) | **`64 B`** K-branch SDF (`64×` < `4,096 B` grid) | `F6a` (`676–680`) caught `3/11` passively self-solving levels (`noop_ok=True`); filtering to strictly tool-dependent worlds yielded **`F-F6a CONFIRMED` (`681–685`, `5/5`)**: **`0.7720`** `64 B` K-branch IoU vs. **`0.5386`** convex hull & **`0.1801`** `4,096 B` grid; **`0.9667`** counterfactual active solve rate (`1.48` mean trials, `noop = 0.000`) vs. **`0.1667`** random placement & **`0.4167`** fixed-habit |
| **Continuous Empirical Developmental Timeline & Live Upgrade (`F6b`)** | **Kuperman et al. (2012) AoA** × **CSLB** (`4.0 → 5.4 → 7.5 yr`) | **`3,703 B`** portable state; **`1.80 MB`** `Core v2` | **`CONFIRMED` (`676–680`, `5/5`)**: strictly ordered AoA stages (`4.01 → 5.44 → 7.54 yr`), **`0.0`** Stage-2 entity drift, **`0.9990`** Stage-1 toddler retention AUROC (`0.9869` recall) *after* live incompatible `Core v1 (d=48, K=3) → Core v2 (d=64, K=4)` upgrade & Stage-3 learning (`0.9991` AUROC), **`1.000`** Gate 2 user retention (`0` `BeliefSetDiff` lost, `0.0` trust delta, `0` flushed transients) |

---

## 2. Complete Phase F Experiment & Contract Ledger (`[read]`)

| Study | Seeds | Compute (CPU, 1-thread BLAS/worker) | Verdict | Key Finding / Root Cause |
|---|---:|---|---|---|
| [Dev Pilot](phase-f-pilot.md) | `520` (dev) | `7.88 s` wall / `7.80 s` CPU (`327.6 MiB`) | Dev baseline (`bit_exact = True`) | Caught & fixed GLAD item-difficulty scaling on real CSLB `whale/dolphin → fish` lures (`0.954 → 0.256`). |
| [Contract Phase F.1](phase-f1-contract.md) | `656–660` | `31.12 s` wall / `105.25 s` CPU (`349.6 MiB`) | **`F1 CONFIRMED`**, **`F2 CONFIRMED`**, `DET1 PASS` | `0.9704` open-world recall vs. `0.5552` closed-world; `0.9948` unseen noisy CSLB & `0.9947` McRae AUROC; `1.000` `sometimes → U`, noisy CSPs & zero-shot meta-rules. |
| [Contract Phase F.2](phase-f2-contract.md) | `661–665` | `3.41 s` wall / `10.25 s` CPU (`320.7 MiB`) | **`F4 CONFIRMED`**, `F3 REJECTED (2/3)`, `DET2 PASS` | `F4` `5/5` PERFECT (`10.82×` `SE(2)` drift reduction, `0` `BeliefSetDiff` lost); `F3.1` exposed `5%` parsimony over-pruning on `s665`. |
| [Follow-Up 1 (`F-F3`)](phase-f-followup-contract.md) | `666–670` | `3.08 s` wall / `9.18 s` CPU (`316.7 MiB`) | **`F-F3 CONFIRMED`**, `DET_F PASS` | Confirmed-positive cluster retention (`cnt >= 1`) closed `F-F3` `3/3` PASS `5/5` (`0.975` valid acc, `0.995` unlabeled BOCPD). |
| [Contract Phase F.3](phase-f3-contract.md) | `671–675` | `11.71 s` wall / `37.00 s` CPU (`325.8 MiB`) | `F5a REJECTED (2/3)`, `F5b REJECTED`, `DET3 PASS` | `F5a` `0.959` AUROC exposed pooled property base-rate in null; `F5b` exposed `39×` prior double-counting & ad-hoc `dep.pair_llr` bug on `s673`. |
| [Contract Phase F.4](phase-f4-contract.md) | `676–680` | `30.49 s` wall / `96.73 s` CPU (`364.4 MiB`) | **`F6b CONFIRMED`**, `F6a REJECTED`, `DET4 PASS` | `F6b` `5/5` PERFECT across empirical Kuperman AoA + live `Core v1 → v2` upgrade; `F6a` exposed `3/11` passively self-solving levels (`noop_ok=True`). |
| [Follow-Up 2 (`F-F5a/5b/6a`)](phase-f-followup2-contract.md) | `681–685` | `27.40 s` wall / `82.88 s` CPU (`327.5 MiB`) | **`FF5b CONFIRMED`**, **`FF6a CONFIRMED`**, `FF5a REJECTED (low-tail)`, `DET_F2 PASS` | Exact Bayes LR + `observe_round_with_lure` matched batch Dawid–Skene EM (`0.9289` `5/5`); strictly tool-dependent Virtual Tools hit `0.9667` vs. `0.1667` random; `FF5a` `N=1` shuffle dipped below lower tail (`0.346`) on `s682` (real core `0.9809`). |
| [Follow-Up 3 (`F-F5a-MC`)](phase-f-followup3-contract.md) | `686–690` | `9.28 s` wall / `28.67 s` CPU (`324.2 MiB`) | **`FF5a_MC CONFIRMED`**, `DET_F3 PASS` | `20`-shuffle Monte Carlo within-property null centered cleanly at **`0.5093`** (`5/5` within `0.50 ± 0.05`) vs. real cross-modal **`0.9731`** pooled / **`0.9434`** within-prop AUROC (`+0.374` open-world recall). |

---

## 3. Honest Scope Limits & Next Horizons (Tier B / Phase G)

1. **Modalities grounded vs. remaining Tier B sensors:** Phase F verified true cross-sense transfer over real human empirical property modalities (`CSLB` vision-only → material/tactile, `McRae` cross-study), real raw human crowd voting (`BlueBirds`), real external 2D polygon/physics JSON worlds (`Virtual Tools`), and an empirical human Age-of-Acquisition timeline (`Kuperman AoA`). Raw RGB pixels / audio waveforms (frozen DINOv2/ViT sensory front-ends), real multi-turn child-caregiver natural language transcripts (**CHILDES**), and real physical robot embodiments remain **Tier B / Phase G** frontiers.
2. **Natural-language skin & dialogue:** Structured relational facts, defeasible defaults, and self-built EVOI probes are now verified end-to-end; coupling them to a calibrated natural-language parsing/generation skin (`read(write(f)) == f`, [direction §8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527)) over real conversational streams is the natural next phase.
3. **Retired mechanisms confirmed excluded (`M7`):** `sparse48` / 1-coord disrupted sensory readers, pre-v6 neural conflict-loop middle-item generators, truth-as-entity `pred` heads, and neural inverse code MLP encoders (`Enc`) remain completely absent from Unified Core v0.

---

## 4. Seed Ledger & Reproducibility

- **Dev pilot / pre-freeze smoke calibration:** `520`
- **Historical post-`v6` & Phases A–E (`546–655`):** frozen and closed
- **Phase F.1 (`F1`, `F2`):** `656–660`
- **Phase F.2 (`F3`, `F4`):** `661–665`
- **Phase F Follow-Up 1 (`F-F3`):** `666–670`
- **Phase F.3 (`F5a`, `F5b`):** `671–675`
- **Phase F.4 (`F6a`, `F6b`):** `676–680`
- **Phase F Follow-Up 2 (`F-F5a`, `F-F5b`, `F-F6a`):** `681–685`
- **Phase F Follow-Up 3 (`F-F5a-MC`):** `686–690`
- **Next fresh unused seed:** **`691`**.
