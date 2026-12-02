# Phase I.1-v3 Contract — Full Core & Methodological Remediation for Continual Representation Expansion

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-02`).** All `31/31` Dev unit tests (`tests/test_general_core_dev.py` [10/10], `tests/test_phase_h1a_adapters_and_freeze.py` [3/3], `tests/test_phase_i_core_dev.py` [18/18], including upgraded `test_12`, `test_14`, `test_15`, `test_17` and new `test_18` mirroring shared `ch2`, dual `edge_add + pres_del`, always-available `drop`, `focal_entities=()` Stone-0 symmetry, continuous 45° 3D rotation + missing cube edges, `V3=False` zero-macro gating, and `D_perp` step-matching) passed `100%` (`243.21 s`) without reading or modifying `experiments/adapters/*`.
> **Seed Policy & Strict Stop-Gate:** Dev Smoke = **`seed 532`** ONLY (`reports/phase-i1-v3-smoke.json.gz` + `reports/phase-i1-v3-smoke-runtime.json`). Reserved confirmation seeds **`741, 742, 743, 744, 745`** remain strictly locked and **MUST NOT** be executed until `seed 532` receipts and invented vocabulary dumps (`V1`, `V2`, `V3`) are reviewed and approved.
> **Historical Freeze Integrity:** `README.md`, `src/general_core/` (`SHA-256 e3c3f115...`, `9` files), `src/trained_core/` (`SHA-256 16bc09a7...`, `7` files), all four `experiments/adapters/*` files, and all historical receipts (`reports/phase-h*`, `reports/phase-i1-smoke*`, `reports/phase-i1-v2-smoke*`) remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase I.1-v3 Core** | `src/phase_i_core/` | `10` `.py` files (`11,705` LOC) | `2e4bc17c261bbb44a394a98b5c935fab2dcc87eb96ea0e2360f94f0a3172aa5b` |
| **Frozen Phase H-Op-v5 Core** | `src/trained_core/` | `7` `.py` files (`10,257` LOC) | `16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/phase_i_core/` SHA-256 manifest:
- `__init__.py` (`71` LOC): `2068e081cb37b36cd50a199bd28e138ba17ea0ce8c1a8190cbc3f50c9203d48d`
- `agent.py` (`728` LOC): `6fcf86261d9f803c8d4417a773273f953aa71cb0e078bd7d0e86afc258c4376c`
- `concept_inventor.py` (`740` LOC): `fb3feb0b36c8d2d6ce506d254819c29c913641ca5110a0ea3ea282e660af9e2c`
- `explorer.py` (`1,051` LOC): `a0bf555490ce51dec7db2ab0a00748acdf6f7ebaba5e49fc50d541e1246243ad`
- `grounder.py` (`439` LOC): `11ad9e08d31780922c418d1f4926155705069f65b62909cfcae1d7a5722086e0`
- `latent_state_inventor.py` (`1,234` LOC): `86991cae3a50ef1051ebf32714fa3f67201d65401e0dd9cf027a080ae0c159ea`
- `planner.py` (`2,470` LOC): `e38211d5a46590450113182171d04a6603ffc47516a6c958ecab3dc134bc3db6`
- `role_aligner.py` (`1,126` LOC): `4cf19b78a4e95a9fc6a6785356fafa96ed1f0678923e72f4cfeaa4676e54fec9`
- `skill_library.py` (`544` LOC): `6fa35d09b2abe652f9e0a7b55151455e847d317cb8ac5acd5e0f87606fda3ed6`
- `substrate.py` (`3,302` LOC): `af65a2a377003665ad632847eeee93714986c485c51f5513fe59c55b76f817eb`

---

## 2. Prior Work, `seed 531` Root-Cause Remediations & Methodological Fixes

A full dated `Phase I.1-v3` pre-freeze literature and diagnostic review is recorded at the top of [`docs/prior-work.md`](prior-work.md) (referencing **Konidaris, Kaelbling & Lozano-Pérez 2018** `[search summary]`, **Silver et al. 2023** `[search summary]`, **Pearl 2009** `[familiar]`, **Brafman & Tennenholtz 2002** `[abstract]`, **Minton 1988** `[search summary, familiar]`, **Hoerl & Kennard 1970** `[familiar]`, and **Lawson & Hanson 1974** `[familiar]`).

### 2.1 Five Core / Harness Root-Cause Fixes (`seed 531`, `8/17` -> Remediation)
1. **Tier A `C1` (`VaultHeistWorld`) — Guarded Fresh `V1` Enumeration & Non-Locomotor `DiagnosticTestSplit`** (`concept_inventor.py`, `latent_state_inventor.py`):
   - Blocked `WitnessAttrMatch` and `NegatedRoleNeighbor` from attaching onto any `struct_edge` mode (`ACT_PICKUP`, `drop`, graph-move) in **both** the reuse loop and fresh enumeration loop, preventing key-swap witnesses from clobbering `WitnessAttrMatch` onto `ATTR_KIND` / `ACT_PICKUP`.
   - Excluded pure 1-entity focal locomotion (`trans:focal`, `EGO_TURN`) from `audit_aliased_mode` and excluded locomotor roles (`EGO_TURN`, `TRANS_SINGLE`, `TRANS_COUPLED`) from `DiagnosticTestSplit` candidate probes/repairs.
2. **Stage `B6` `CLUTRR` Retention — Stable Relation-ID Adapter Instance** (`experiments/phase_i1_contract.py`):
   - Reused Stage `B1`'s `ClutrrGraphAdapter` instance in Stage `B6` (`train=False`) without touching `experiments/adapters/clutrr_graph_adapter.py`, eliminating test-only relation-ID re-interning.
3. **Stage `B2` `AlchemyCraft` — `w != v` Witness Distinctness & Strict 3-Combinator `ComposeRel` Co-Location** (`concept_inventor.py`, `planner.py`, `agent.py`):
   - Added `w != u and w != v` in `_eval_candidate_on_snapshot` (`WitnessAttrMatch`), matching `planner.py:472` and unbricking always-available `drop(v)`.
   - Removed the undeclared 4th combinator (`AttachedAttrEq`), keeping `V1` strictly to `ComposeRel`, `WitnessAttrMatch`, and `NegatedRoleNeighbor`.
   - Triggered `audit_mode` on per-group impure BCE (`eff_bce`) while accounting for known consumed-operand requirements (`req_held_sigs`), and enabled same-action sibling propagation of `ComposeRel` / `WitnessAttrMatch` so both `infuse 0->1` and `infuse 1->2` enforce co-location cleanly.
4. **Stages `B3`/`B5a`/`B5b`/`B5c` (`BabyAI` / `MiniGrid`) — Shared `ch2` Channel Preservation, Dual `edge_add + pres_del` & Barrier Optimism** (`role_aligner.py`, `substrate.py`, `planner.py`):
   - Decoupled focal-mutated `EGO_CYCLIC` from non-focal-mutated `MUTABLE_STATE` in `get_ego_cyclic_attrs` / `get_mutable_attrs`, preserving `EGO_CYCLIC` after door toggles on shared `ch2`.
   - Captured and simulated simultaneous `edge_add + pres_del` / `edge_del + pres_add` independently (`pres_change = -1/+1` alongside `add_rels_local`/`del_rels_local`), exempted explicit `edge_present` goal targets from pickup type-narrowing (for multi-type `PickupLoc`), and added unrefuted-entry optimism (`v_score = None`) on newly-cleared cut-set barriers in `WA*`.
5. **Stage `B5d` (`SymbolicAlchemy`) — Empty `focal_entities=()` Symmetry, Non-Negative Constrained `HyperoctahedralBelief` & Missing Cube Edges** (`substrate.py`, `planner.py`, `explorer.py`, `agent.py`):
   - Eliminated `entities[0]` fallback when `focal_entities=()`, treating binary `(args[0], args[1])` and unary `(args[0], None)` actions symmetrically across all stone IDs (`0, 1, 2`).
   - Replaced unconstrained 5-parameter ridge regression with a two-stage non-negative canonical fit (`w >= 0`, `bonus >= 0`) gated on fitted orthogonal cube axes (`_subspace_axes_fitted >= 2`), added symmetric single-face bound snapping and `mean(lens)` 3rd-axis completion, tracked episodic blocked modifier vertices (`_ep_blocked_mod_verts`) with missing-edge detour relaxation, switched vertex keys to 1-decimal rounding (`round(x, 1)`), and added a general $R^2$-gated (`>= 0.80`) 1D auxiliary scalar fiber linear readout.

### 2.2 Four Methodological & Reporting Fixes
1. **Amortization Double-Counting Fixed** (`experiments/phase_i1_contract.py`): `total_wall_s(Q) = source_curriculum_wall_s + Q * marginal_target_wall_s` (disclosing `source_online_wall_s` and `sleep_invention_wall_s` as non-overlapping sub-components of `source_curriculum_wall_s`).
2. **Matched `D_perp` Interaction Steps** (`experiments/phase_i_curricula.py`): Upgraded `CyclicPaintWorld` with `min_steps` (`n_shades=6`) so `C1_incompat` runs `30` episodes / `300` source steps (`>=` `C1 continual_full` `~240`) and `C2_incompat` runs `20` episodes / `160` source steps (`>=` `C2 continual_full` `~105`).
3. **Real Expansion-Based Anti-Minton Audit & Full-Suite `PI01` Pass Bar** (`experiments/phase_i1_contract.py`): `minton_audit` now compares exact `WA*` node expansions (`skills ON` vs. `skills OFF`) on `6` held-out unrelated multi-step episodes on frozen `PI01` clones; `pi01_budget_and_roundtrip_sha_exact` now asserts `< 5 MiB` and exact SHA-256 round-trip across **all `26`** Tier A + Tier B runs.
4. **Strict `V3=False` Isolation, 3-Combinator Grammar & Tail-Latency Control** (`concept_inventor.py`, `planner.py`): Removed `AttachedAttrEq`, gated `_expand_gate1_skills` strictly on `self.skills.enabled`, removed un-admitted `dummy_sk = None` barrier rollouts, fixed `step_push`/`diagnose_and_repair` for multi-goal states, and bounded inner rollout expansions (`<= 192` per `plan()`, `macro_milestones < 4`).

---

## 3. Pre-Run Computation, Storage & Cumulative Tuning Cost Accounting (`docs/computation-reporting.md`)

### 3.1 Dimensions, Bounds & Theoretical Complexity

- **Backends:** `views3` (`V=3, d=64, K=4, H=32, F_dyn<=48, delta_dim=6, float32`, grouped zero-copy BLAS SGEMM + `(cf, cb)` transpose + RAM-only EWC `ewc_lambda=1.5`) vs. `simple_mlp` (`d=64`, 2-layer GELU MLPs, `float32`).
- **Caps:** `max_invented_predicates = 24`, `max_latent_vars = 16`, `max_skills = 16`, `max_stream_scopes = 12`, RAM-only `_rel_anchor_paths <= 32`.
- **Planner & sleep:** `WA*` (`w=1.35`, `N_max=384` [or `192` for `is_max_rew`], `C_TT=512`, `K^2` tube gate, inner macro rollout cap `<= 192` expansions/call, `< 0.05 ms` grid reachability pre-check), sleep consolidation (`<= 20` AdamW steps, capped replay batch `<= 88`).

| Phase | Time Complexity | Peak RAM Workspace |
|---|---|---|
| **Construction** | $O(V H d^2)$ (`views3`) / $O(d^2)$ (`mlp`) | `< 2.0 MiB` |
| **Online Step (`observe`)** | $O(V K H d^2 + |\mathcal{V}_{\text{pred}}| N)$ | `< 0.8 MiB` |
| **Sleep Consolidation (`V1+V2+V3`)** | $O(S V U K H d^2 + |\mathcal{R}|^2 |W| + |\tau| |\mathcal{O}|)$ | `~6.0 MiB` transient |
| **Inference (`select_action`)** | $O(G_{\text{grid}} + N_{\text{exp}} + U_{\text{uniq}} V K d^2)$ | `< 0.6 MiB` |

### 3.2 Persistent Byte Budget (`PI01`, `< 5,242,880 B` Cap)

| Component | `continual_full` (`views3`) | `matched_simple_transition_baseline` (`simple_mlp`) |
|---|---:|---:|
| Fresh uncompressed `PI01` checkpoint | **`1,785,353 B` (`1.7026 MiB`)** | **`374,452 B` (`0.3571 MiB`)** |
| Expected post-stream total (`< 5,242,880 B` cap) | **`<= 2.25 MiB`** | **`<= 0.55 MiB`** |
| Replay buffers / EWC Fisher / `_rel_anchor_paths` / `_ep_blocked_mod_verts` / optimizer state on disk | **`0 B`** (RAM only) | **`0 B`** (RAM only) |

### 3.3 Cumulative Selection / Tuning Compute (Explicitly Accounted)

Per [`docs/computation-reporting.md`](computation-reporting.md), all prior Phase I.1 smoke and Dev tuning compute is explicitly accounted and never hidden:
- **Phase I.1 v1 Smoke (`seed 530`, commit `f1f6888`, `reports/phase-i1-smoke-runtime.json`, `6/17` bars passed — HOLD):**
  - Wall time: **`390.5006 s`** (`--workers 3`, `1` thread/worker)
  - Aggregate worker CPU time: **`1,115.5302 s`** (`parent_cpu_seconds = 0.0631 s`)
  - Max worker peak RSS: **`576,952 KiB`** (`~563.4 MiB`)
- **Phase I.1-v2 Smoke (`seed 531`, commit `db49470`, `reports/phase-i1-v2-smoke-runtime.json`, `8/17` bars passed — HOLD):**
  - Wall time: **`243.7444 s`** (`--workers 3`, `1` thread/worker)
  - Aggregate worker CPU time: **`685.2374 s`** (`parent_cpu_seconds = 0.0601 s`)
  - Max worker peak RSS: **`579,952 KiB`** (`~566.4 MiB`)
- **Cumulative prior smoke tuning total (`seeds 530 + 531`):** **`634.2450 s` wall / `1,800.7676 s` aggregate worker CPU**.
- **Phase I.1-v3 Pre-Freeze Dev Unit Verification (`31/31` tests across `test_general_core_dev`, `test_phase_h1a_adapters_and_freeze`, `test_phase_i_core_dev`):** **`243.211 s`** single-process wall time.

---

## 4. Pre-Committed Pass Bars (`17` Checks) & Strict `seed 532` Stop-Gate

All 17 pass bars from [`docs/phase-i1-contract.md`](phase-i1-contract.md#L130-L147) remain strictly unchanged without relaxation (with `anti_minton_le_1_10x` upgraded to real `WA*` node-expansion measurement and `pi01_budget_and_roundtrip_sha_exact` upgraded to all `26` Tier A + Tier B runs):
1. **Tier A (`C1` & `C2`):** `continual_full` beats `cold_start_full`, `continual_weights_only_no_vocab`, and `incompatible_curriculum_control` (step-matched!) on early AULC (`Episodes 1–6`) by `>= +0.25`; reduces `steps_to_first_solve` by `>= 2.0×` vs. `cold_start_full` and `incompatible_curriculum_control`; late solve (`Episodes 9–16`) `>= 0.75` while `no_latent_var_invention` `<= 0.35`.
2. **Tier B & Retention:** `CLUTRR` `k=3..6 >= 0.85` with `views3 > simple_mlp` on `k=5..6`; `DoorKey-5x5` and `HiddenLock-DoorKey-5x5` early (`Episodes 1–4`) beats `cold_start_full` by `>= +0.20` with late `>= 0.70`; `AlchemyCraft >= 0.70`, `Unlock >= 0.70`, `BoxPush >= 0.60`, `PickupLoc >= 0.60`, `SymbolicAlchemy >= 165.0`; `Stage B6` frozen retention `>= 0.90` across `CLUTRR`, `AlchemyCraft`, `Unlock`, and `BoxPush`.
3. **Efficiency, Invariance & Honesty:** Real expansion-based Minton branching ratio `<= 1.10×`; `C1_recycled_ids >= 0.90 * C1_late`; single-thread CPU P50 latency `<= 8.0 ms/step` across ALL tracks (`--workers 3` max); `PI01` checkpoint `< 5,242,880 B` with `roundtrip_sha_exact == True` on **all `26` runs**; `untrained_random_weights_core` collapses by `>= +0.40` with `inference_calls > 0` on every track.
4. **Strict `seed 532` Stop-Gate:** Execute `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/phase_i1_contract.py --mode smoke --workers 3` on **`seed 532` ONLY**, write `reports/phase-i1-v3-smoke.json.gz` (`mtime=0`) and `reports/phase-i1-v3-smoke-runtime.json`, verify `git_at_start.dirty == false` and `git_at_end.dirty == false`, and **HALT IMMEDIATELY** for human review. **Do NOT execute confirmation seeds `741–745`.**
