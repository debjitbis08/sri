# Phase F / Unified Core v0 Real-World Dev Pilot (`seed = 520`, CSLB Human Property Norms)

**Status:** Development/calibration baseline completed 2026-11-30 (`seed = 520` only; **never counted as confirmation evidence**). Fresh Phase F evaluation seeds (`656+`) remain strictly untouched; ready to review and freeze the Phase F confirmation contract.  
**Predecessor:** [Phase F / Unified Core v0 pre-contract design](phase-f-precontract-design.md), [prior work §Phase F](prior-work.md#phase-f-developmental-real-world-child-world-grounding--unified-core-v0-2026-11-30), and unit tests [test_phase_f_core.py](../tests/test_phase_f_core.py) (`7/7` PASS before pilot per Rule M9).  
**Code & Artifacts:** [phase_f_core.py](../experiments/phase_f_core.py), [phase_f_pilot.py](../experiments/phase_f_pilot.py), [phase-f-pilot.json.gz](../reports/phase-f-pilot.json.gz), [phase-f-pilot-runtime.json](../reports/phase-f-pilot-runtime.json).

---

## 1. Real-World Dataset Provenance, Determinism & Measured Compute

- **Empirical dataset:** **CSLB Concept Property Norms** (Devereux, Tyler, Geertzen & Randall 2014, *Behavior Research Methods* 46(4):1119–1127, via `cardiffnlp/trait-concept-datasets`, Anderson & Camacho-Collados *SEM 2022) cached locally in `data/phase_f/trait-concept-datasets/multi-label-trait-datasets/en-norms-multi-csv-files` (`599` raw human-normed concepts across `5` empirical attribute relations: `component`, `material`, `color`, `shape_and_size`, `tactile`; `78` everyday child-world concepts + `24`-D empirical production-frequency perceptual vectors `Z` computed directly from CSLB production frequencies, plus purely verbal `z = None` concepts).
- **Determinism:** **`bit_exact = True`** (repeated replay matched canonical UTF-8 JSON bytes bit-for-bit).
- **Canonical scientific SHA-256 (verified on readback):** `9f5fa70690e7220d6e51d9075abd75a963a0e6950cad48a7c9baa1b51919b3b1`.
- **Compute (CPU-only, `torch_num_threads = 1`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS = 1`, `peak_cuda_bytes: null`):**
  - **Wall:** `7.88 s` | **Process CPU:** `7.80 s` | **Peak RSS:** `327.60 MiB`.
  - Phase split: `F1 = 2.96 s`, `F2 = 0.83 s`, `F3 = 0.28 s`, `F4 = 0.10 s`, `det_replay = 3.70 s`.

---

## 2. Dev Pilot Results Summary (`seed = 520`, Zero Harness Crutches)

### Track `F1`: Real CSLB Open-World Multimodal Concept Learning & Zero-Drift Dynamic Growth

- **Setup:** `48` real CSLB concrete concepts + `36` recurring CSLB property entities + `7` purely verbal super-kind nodes (`z = None`). `30%` of co-true pairs on multi-property concepts (`85` pairs) are held out as unobserved co-trues (`201` observed positives + `32` held-out explicit refutations). Then dynamically appends purely verbal `"dax is_a bird"` (`z = None`, A3 docking) and new relation `"contains = inverse_of(inside)"` (`0` examples).

| Arm (all zero-stub) | Held-Out Co-True AUROC | Held-Out Co-True Recall | False-Poisoned Rate (`≤ -0.6`) | Explicit Refut. Rej. | Mean Co-True Logit | Verbal `dax` Dock | Zero-Shot Inv. Err | Old Entity / Logit Drift | Persistent Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`unified_core_v0_open_world`** | **`0.9974`** | **`0.9647`** | **`0.0353`** | **`1.0000`** | **`+21.94`** | **`True` (`+9.11`)** | **`0.0`** | **`0.0` / `2.4e-7`** | **`1.72 MB` (`1,719,672 B`)** |
| `closed_world_row_bce_core` (`phase_a_core` bug) | `0.9478` | **`0.2000`** | **`0.6706`** | `1.0000` | **`-2.16`** | `True` (`+14.82`) | `0.0` | `0.0` / `0.0` | `1.72 MB` |
| `fixed_catalog_frozen_slots` | — | — | — | — | — | **Unsupported (`False`)** | **Unsupported** | — | — |

- **Key finding (`[read]`):** On genuine sparse multi-valued human CSLB property norms, the hidden closed-world row bug (`avail[a, s]` in `phase_a_core.py:210-240`) actively poisons **`67.1%`** of unobserved co-true properties negative (`0.200` recall, mean logit `-2.16`), whereas Tweak 1's open-world pair-masked `open_world_balanced_bce` lifts held-out co-true recall by **`+0.765`** to **`0.9647`** (`0.9974` AUROC, `1.000` explicit refutation rejection) while keeping `H = 32` persistent storage at **`1.72 MB`** (`≪ 5 MB`) and **`0.0`** entity drift on dynamic growth.

### Track `F2`: Defeasible Taxonomic Inheritance, Track 1c Noisy CSLB CSPs & Zero-Shot Meta-Rules

| Sub-Task | Unified Core v0 Metric | Real Comparator Baseline |
|---|---|---|
| **Defeasible Taxonomy (`20` cases: defaults, `penguin`/`ostrich`/`whale` exceptions, verbal `dax`/`blicket`, Nixon diamond)** | **`1.000`** overall (`1.000` parent retention, `1.000` exception override, **`1.000` `sometimes → U`**) | `flat_feature_pivot_only`: **`0.500`** overall (**`0.000` `sometimes → U`**) |
| **Track 1c Noisy CSLB Multi-Property CSPs (`16` queries with `-0.30` false-negative edge)** | `hard_then_soft_bp`: **`1.000` valid**, **`0/16` spurious UNSAT** (`3` ambiguous surviving domains forwarded to EVOI) | `hard_ac3_no_soft_bp`: **`0.000` valid**, **`16/16` spurious UNSAT** |
| **Zero-Shot Caregiver Meta-Relation (`contains = inverse_of(inside)`, `0` examples)** | `fact + operator transpose`: **`1.000`** | `code_mlp_meta_relation_baseline` (PyTorch `Enc`): **`0.4167`** |

### Track `F3`: Emergent Typing, Reversible `eq` Aliases & De-Scaffolded Epistemic Control

| Sub-Task | Unified Core v0 Metric | Real Comparator Baseline |
|---|---|---|
| **Emergent Operator-Response Typing (`resp-shared-parsimony`, category mistakes e.g. `"is happiness made_of wood?"`)** | **`1.000` category-mistake recall**, **`1.000` valid-query accept rate** | — |
| **Unlabeled Domain Reliability (zero external `domain_id`)** | `EmergentDomainBOCPD`: **`1.000` specialist routing acc** | `global_trust_no_type_buckets`: **`0.500`** |
| **Shared Human Misconceptions vs. Sybil Copying (real CSLB `whale/dolphin → fish` lure `0.7270` vs. rare `whale → hammer` `0.0098`)** | `LureAwareSourceDependenceTracker`: **`0.2556`** copy prob on independent misconceptions vs. **`0.99999`** on rare-error Sybil clones | `uniform_dong_no_lure_baseline`: **`0.99996`** on BOTH (falsely collapses independent humans as Sybils!) |
| **Reversible `eq` Alias & Homonym Splits (`bunny ~ rabbit`, `bat`/`mouse`/`crane` homonyms)** | `ReversibleQuotientManager`: **`1.000` synonyms kept**, **`1.000` (`3/3`) clean homonym splits (`0%` cross-contamination)** | `irreversible_alias_merge`: **`0.000` (`0/3`) clean** (permanent corruption) |
| **Self-Built EVOI (zero harness `belief`/`utilities`)** | `SelfBuiltEVOIController`: **`1.000`** (`act / probe / ask`), internal `C_fail = 37.0` from E2b hazard overlap | — |

- **Calibration lesson caught on `seed = 520` (`[read, derived]`):** On the first pilot pass, multiplying `p_lure` by `(1 - p_j)` without GLAD item-difficulty scaling (Whitehill et al. 2009) still pushed `copy_prob` to `0.954` on repeated shared misconceptions even though CSLB empirically placed `whale → fish` at `0.727` vs. `whale → hammer` at `0.0098`. Updating `LureAwareSourceDependenceTracker` to the GLAD item-difficulty error rate $p_{\text{err,item}} = (1 - p_j) + p_j \min(0.85, p_{\text{lure}})$ separated independent shared misconceptions (`0.256`) cleanly from rare-error Sybil clones (`0.99999`)—and re-verified `7/7` unit tests + `bit_exact = True`.

### Track `F4`: Coupled Conceptual + Physical Play on Unified Discrete + Continuous Handles

| Metric | Unified Core v0 | Real Comparator Baseline |
|---|---|---|
| **Horn `inside*` transitive + zero-shot `contains`** | **`True` / `True`** | — |
| **Joint `KBranchShape` physical containment fit (`10` trials)** | **`1.000`** | `discrete_only_no_physical_fiber`: **`0.500`** |
| **E1c STN consistency + negative-cycle + `SE(2)` loop closure** | **`True`**, RMSE `0.0534 → 0.0000` | — |
| **E2b Hazard-Gated Self-Built EVOI (`cup`/`bowl` vs. `box`/`ball`)** | **`1.000`** | `collapsed_hazard_no_evoi`: **`0.500`** |

---

## 3. Honest Scope Limits & Readiness to Freeze Phase F Contract (`656+`)

1. **Pilot scope (`seed = 520` only):** Numbers above are single-seed development/calibration results and do NOT constitute fresh-seed confirmation.
2. **Data breadth for the frozen `656+` Phase F contract:** The pilot ran on `78` CSLB concepts (`48` in `F1`) with `16` CSP queries and `3` homonym pairs for `< 8 s` CPU iteration. The frozen Phase F contract (`seeds 656–660` / `661–665`) should scale across:
   - full multi-hundred-concept CSLB + **McRae (2005)** cross-norm transfer (both already downloaded in `data/phase_f/trait-concept-datasets`!),
   - held-out **species-level** and **relation-level** splits (not just held-out edges on seen concepts),
   - real multi-session developmental streams with **interleaved noise, C3 retractions, Gate 1 skill compilation, Gate 2 deliberate memorization, and `Core v1 → Core v2` upgrades**, and
   - non-parametric/noisy perceptual norm perturbations (`z + noise`) and ambiguous multi-hop physical play.
3. **Next fresh unused seed:** **`656`**.
