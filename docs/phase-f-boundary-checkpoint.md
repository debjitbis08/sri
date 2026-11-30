# Phase F Developmental Real-World ("Child World") Grounding & Unified Core v0 Boundary Checkpoint

2026-11-30. Closes the **Phase F / Unified Core v0** developmental real-world grounding line on genuine empirical human multimodal concept property norms (**CSLB**, Devereux et al. 2014, `599` concepts; **McRae**, McRae et al. 2005, `511` concepts, via `cardiffnlp/trait-concept-datasets`) under strict **zero-harness-crutch rules**.

Spans the primary-source literature review ([prior work §Phase F](prior-work.md#phase-f-developmental-real-world-child-world-grounding--unified-core-v0-2026-11-30)), pre-contract design ([phase-f-precontract-design.md](phase-f-precontract-design.md)), unit tests ([test_phase_f_core.py](../tests/test_phase_f_core.py), `7/7` PASS), dev pilot ([phase-f-pilot.md](phase-f-pilot.md), `seed = 520`), both 5-seed fresh confirmation contracts ([phase-f1-contract.md](phase-f1-contract.md), seeds `656–660`; [phase-f2-contract.md](phase-f2-contract.md), seeds `661–665`), and the targeted 5-seed fresh follow-up ([phase-f-followup-contract.md](phase-f-followup-contract.md), seeds `666–670`).

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[hypothesis]**.  
All confirmation and follow-up claims below come from **15 fresh, strictly disjoint seeds (`656–670`)** with zero overlap with dev pilot (`520`) or Phases A–E (`546–655`), single-thread pinned BLAS/PyTorch CPU execution, verified **`bit_exact = True`**, and canonical byte-for-byte SHA-256 readback verification across every report.

---

## 1. Verified Unified Core v0 Subsystems (`phase_f_core.py`, `< 2 MB` Total Persistent Footprint)

| Track / Subsystem | Architectural Role | Persistent Footprint | Fresh-Seed Status (`656–670`) |
|---|---|---|---|
| **Open-World Pair-Masked `DynamicViews3Core` (`F1`, Tweaks 1 & 2)** | Explicit `(pos_pairs, explicit_neg_pairs)` leaving unobserved in-type pairs strictly `U`; decoupled `E_table` (`H = 32, d = 64, K = 4`); Track 3 Frobenius-L2 sensory adapter + A3 anchor-outward verbal docking (`z = None`) + zero-drift dynamic relation appends | **`1.88 MB`** (`1,874,608–1,876,520 B`, `≪ 5 MB`) | **`CONFIRMED` (`F1.1–F1.3`, `656–660`, `5/5`)**: **`0.9704`** held-out co-true recall (**`+0.415`** vs. closed-world's `0.5552`), **`0.0283`** false-poisoned (`13.6×` lower than `0.3857`), **`0.9965`** AUROC, **`0.9948`** unseen noisy CSLB AUROC, **`0.9947`** cross-study **McRae (2005)** AUROC, **`1.000`** verbal `z = None` docking, **`0.0`** entity/logit drift |
| **Defeasible Taxonomic Inheritance + Track 1c Noisy CSP + Meta-Rules (`F2`, Tweak 3 & Components #1, #4)** | Specificity-ordered `is_a*` inheritance (`penguin ⊂ bird` preserves parent `bird → flies`), `SOMETIMES → U` EVOI escalation on verbal `dax`/`blicket`/`wug`, `hard_then_soft_bp` on noisy CSLB CSPs + genuine UNSAT rejection, and zero-shot fact/operator meta-rules | **`< 16 KB`** rules + ephemeral WM slate (`0 B` persistent) | **`CONFIRMED` (`F2.1–F2.3`, `656–660`, `5/5`)**: **`1.000`** taxonomy & **`1.000` `sometimes → U`** (vs. `0.458` / `0.000` flat-feature); **`1.000` (`0/120` spurious UNSAT)** SAT valid & **`0.000` (`0/60`)** genuine-UNSAT FA (vs. `0.000` hard AC-3); **`1.000`** zero-shot meta-rules (vs. `0.100` code-MLP) |
| **Emergent Typing, Reversible `eq` & De-Scaffolded Epistemic Control (`F3`, Tweak 4 & Components #2, #3)** | `resp-shared-parsimony` category-mistake rejection; unlabeled `EmergentDomainBOCPD` (zero external `domain_id`) + mid-stream staleness drift; GLAD lure-aware Sybil defense on real CSLB `whale/dolphin → fish` lures; provenance-tracked reversible `eq` quotients; zero-crutch `SelfBuiltEVOIController` | **`< 32 KB`** | `F3` (`661–665`) `2/3` (`F3.2/F3.3` PASS `5/5`; `F3.1` tripped on `s665` `0.750` valid acc due to `5%` parsimony over-pruning); **`F-F3 CONFIRMED` (`666–670`, `3/3` PASS `5/5`)**: **`1.000`** cat-mistake recall, **`0.975`** valid acc, **`0.995`** unlabeled BOCPD (vs. `0.500` global), **`0.990`** drift switch, **`0.272`** independent misconception copy prob vs. **`1.000`** rare Sybil & **`1.000`** uniform Dong, **`1.000`** homonym/C3 splits (vs. `0.000` irreversible), **`1.000`** self-built EVOI |
| **Coupled Conceptual/Physical Play & `Core v1 → v2` Portability (`F4`, Tweak 5 & D+E Integration)** | One `entity_id` carries discrete codes + `SE(2)` pose, `KBranchShape`, `SysIDBelief`, curried `Op(container, x)`; joint Horn `inside*`/`contains` + `KBranchShape` fit + STN/`SE(2)` loop closure + E2b hazard EVOI; multi-session Gate 2 bounded growth, firewall, selective retraction & tensor-free `Core v1 (d=48, K=3) → Core v2 (d=64, K=4)` upgrade | **`4,780 B`** portable state; **`1.63 MB`** `Core v2` | **`CONFIRMED` (`F4.1–F4.2`, `661–665`, `5/5`)**: **`1.000`** physical fit (vs. `0.500` discrete-only), **`1.000`** STN, **`10.82×`** `SE(2)` drift reduction, **`1.000`** hazard EVOI (vs. `0.500` collapsed), **`1.000`** Gate 2 retention (`0` `BeliefSetDiff` lost, `0.0` trust delta), **`1.000`** selective retraction, **`8/8`** injections blocked, **`0 B`** flushed transient |

---

## 2. Phase F Experiment & Contract Ledger (`[read]`)

| Study | Fresh seeds | Compute (CPU, 1-thread BLAS/worker) | Verdict | Verified Findings |
|---|---:|---|---|---|
| [Dev Pilot](phase-f-pilot.md) | `520` (dev) | `7.88 s` wall / `7.80 s` CPU (`327.60 MiB`) | Dev baseline (`bit_exact = True`) | Caught & fixed GLAD item-difficulty scaling in `LureAwareSourceDependenceTracker` on real CSLB `whale/dolphin → fish` lures (`0.954 → 0.256`). |
| [Contract Phase F.1](phase-f1-contract.md) | `656–660` | `31.12 s` wall / `105.25 s` worker CPU (`349.62 MiB`) | **`F1 CONFIRMED` (`3/3`)**, **`F2 CONFIRMED` (`3/3`)**, `DET1 PASS` | `0.9704` open-world recall vs. `0.5552` closed-world; `0.9948` unseen noisy CSLB AUROC; `0.9947` cross-study McRae AUROC; `1.000` `sometimes → U`, `1.000` noisy CSLB CSPs (`0` UNSAT FA), `1.000` zero-shot meta-rules. |
| [Contract Phase F.2](phase-f2-contract.md) | `661–665` | `3.41 s` wall / `10.25 s` worker CPU (`320.69 MiB`) | **`F4 CONFIRMED` (`2/2`)**, **`F3 REJECTED` (`2/3`)**, `DET2 PASS` | `F4` `5/5` PERFECT (`10.82×` `SE(2)` drift reduction, `0` `BeliefSetDiff` lost on `Core v1 → v2`); `F3.2/F3.3` `5/5` PERFECT; `F3.1` exposed `5%` parsimony over-pruning on `s665` (`0.750` valid acc). |
| [Targeted Follow-Up (`F-F3`)](phase-f-followup-contract.md) | `666–670` | `3.08 s` wall / `9.18 s` worker CPU (`316.68 MiB`) | **`F-F3 CONFIRMED` (`3/3`)**, `DET_F PASS` | Removing over-pruning of confirmed-positive clusters (`cnt >= 1`, `set-types-geometry-v1` Finding 2) closed `F-F3.1` (`1.000` cat-mistake, `0.975` valid acc, `0.995` unlabeled BOCPD, `0.990` drift switch) alongside `F-F3.2` & `F-F3.3` `5/5`. |

---

## 3. Honest Scope Limits & Next Horizons

1. **Modalities tested in Phase F:** Perceptual inputs in Phase F were real empirical human multimodal property production norms (**CSLB 2014** & **McRae 2005**, projected via empirical SVD without synthetic feature labels) coupled with deterministic 2D analytic shapes/poses for physical play (`F4`). Raw pixels/RGB images (frozen DINOv2 / audio / raw text parsers) and real physical robot hardware remain outside Phase F's scope.
2. **Taxonomic & dialog richness:** Phase F confirmed open-world pair training, cross-study McRae transfer, defeasible inheritance, noisy CSLB CSPs, GLAD lure-aware Sybil defense, reversible homonym splitting, and `Core v1 → v2` portability in structured developmental streams; natural-language parsing/generation skin (`read(write(f)) == f`, [direction §8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527)) and live multi-turn human-in-the-loop interaction (e.g., CHILDES transcripts / real user personal tools) are the natural next stage (`Phase G`).
3. **Retired mechanisms confirmed excluded (`M7`):** `sparse48` / 1-coord disrupted sensory readers, pre-v6 neural conflict-loop middle-item generators, truth-as-entity `pred` heads, and neural inverse code MLP encoders (`Enc`) remain completely absent from Unified Core v0.

---

## 4. Seed Ledger & Reproducibility

- **Dev pilot:** `520`
- **Historical post-`v6` & Phases A–E (`546–655`):** frozen and closed
- **Phase F.1 (`F1`, `F2`):** `656–660`
- **Phase F.2 (`F3`, `F4`):** `661–665`
- **Phase F targeted follow-up (`F-F3`):** `666–670`
- **Next fresh unused seed:** **`671`**.
