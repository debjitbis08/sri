# Phase I.1-v5 Contract — Slot Capacity, Transition-Physics Scope Reuse, Dead-End Short-Circuit & Constructor Unification

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-03`).** All `33/33` Dev unit tests (`tests/test_general_core_dev.py` [10/10], `tests/test_phase_h1a_adapters_and_freeze.py` [3/3], `tests/test_phase_i_core_dev.py` [20/20], including new `test_20_v5_slot_cap_scope_reuse_pav_topcorner_deadend_cf` verifying `MAX_CORE_SLOTS=192`, transition-interface scope reuse + action-superset kinematic inheritance, top-corner canonical separation, `C1 no_v2 <= 8.0 ms` dead-end short-circuit, and genuine read-only `_SimState` counterfactual Gate-1 skill verification) passed `100%` (`365.684 s`) without reading or modifying `experiments/adapters/*`.
> **Seed Policy & Strict Stop-Gate:** Dev Smoke = **`seed 534`** ONLY (`reports/phase-i1-v5-smoke.json.gz` + `reports/phase-i1-v5-smoke-runtime.json`). Reserved confirmation seeds **`741, 742, 743, 744, 745`** remain strictly locked and **MUST NOT** be executed until `seed 534` receipts and invented vocabulary dumps (`V1`, `V2`, `V3`) are reviewed and approved.
> **Historical Freeze Integrity:** `README.md`, `src/general_core/` (`SHA-256 e3c3f115...`, `9` files), `src/trained_core/` (`SHA-256 16bc09a7...`, `7` files), all four `experiments/adapters/*` files, and all historical receipts (`reports/phase-h*`, `reports/phase-i1-smoke*`, `reports/phase-i1-v2-smoke*`, `reports/phase-i1-v3-smoke*`, `reports/phase-i1-v4-smoke*`) remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase I.1-v5 Core** | `src/phase_i_core/` | `10` `.py` files (`12,850` LOC) | `a5ebdb89158323b901cfb5b302a485c83108bf5712214d7a97ff020d35473bba` |
| **Frozen Phase H-Op-v5 Core** | `src/trained_core/` | `7` `.py` files (`10,257` LOC) | `16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/phase_i_core/` SHA-256 manifest:
- `__init__.py` (`71` LOC): `2068e081cb37b36cd50a199bd28e138ba17ea0ce8c1a8190cbc3f50c9203d48d`
- `agent.py` (`770` LOC): `f33191381cda2a4da8870676715f6e658299bc0120d0e42f9f5418cdefa58c36`
- `concept_inventor.py` (`883` LOC): `f3ae9ca0a43b2e63617bc277b4f790897935eaf86b5a87cef3ccde864f47d0e1`
- `explorer.py` (`1,208` LOC): `f31e288a16037ec4c9da46ccaac76070414728b057f3f14f2788cb4fef4f4d31`
- `grounder.py` (`441` LOC): `fb83a199b71036f3cbbde348adc1a8c68b077f848291e5075fe31909e4a9e061`
- `latent_state_inventor.py` (`1,281` LOC): `fc24e3f44559b070bfeebd952b076ff4303c7eae57952c8b50060c6bcafe9d1c`
- `planner.py` (`2,878` LOC): `dd297b5f851753b52f0b9eec3e04269bc708014e257b7f089312bf1bffce2cdb`
- `role_aligner.py` (`1,171` LOC): `06e63bd1c9161085c0d0f0399e8af75dc8cc6ffe1c3ead1d53825fd91e5b0b83`
- `skill_library.py` (`634` LOC): `1a65c662f9e4c7b989dc747ea46e7d8613962a294133da42a40d1ff95de761c5`
- `substrate.py` (`3,513` LOC): `280f2210ed4dde27c6e3c86a2ff718f13924f4354f2267ad4251631ad8a6ad11`

---

## 2. Prior Work, `seed 533` (`13/17`) Root-Cause Remediations & Constructor Unification

A dated `Phase I.1-v5` pre-freeze review is recorded at the top of [`docs/prior-work.md`](prior-work.md) (referencing **Kirkpatrick et al. 2017** `[familiar]`, **Adams & MacKay 2007** `[familiar]`, **Barlow et al. 1972** `[familiar]`, and **Pearl 2009** `[familiar]`).

1. **Slot Capacity, Transition-Physics Scope Reuse & `B6` Retention Isolation (`substrate.py`, `role_aligner.py`, `agent.py`, `skill_library.py`)**:
   - Raised `MAX_CORE_SLOTS` from `96` to `192` (`~2.55 MiB` `views3` post-stream `< 5.00 MiB` cap), eliminating slot exhaustion at `B5c`/`B5d`.
   - Detected `is_episodic_scope` directly from `"maximize_reward"` in `active_scope.goal_kinds` (not `bool(active_slots)`), and stratified `old_batch` in `consolidate()` to guarantee `>= 1` positive and `>= 1` negative sample per prior operator slot, eliminating `B4 BoxPush` drift during `B5d`.
   - Matched scopes in `detect_scope` by transition interface `(coord_dims, act_ids, act_arities, attr_ids, fiber_ids)` rather than rejecting on `goal_kinds` or `has_prompts`, allowing `B3_unlock`, `B5a_doorkey_5x5`, and `B5c_pickup_loc` to share one learned MiniGrid physics scope.
   - Added strict action-superset child-scope inheritance (`{0..6} > {0..5}` for `B5b` while isolating `B3_unlock`): copies `RoleSignature`s, 4-direction `facing_delta_by_ego`, and clones pure focal/attachment kinematic operator slots (`copy_slot_weights`, excluding non-focal doors). Suppressed false BOCPD splits when `w_change > 0.5` has no ego-matching established mode (first entry into right room) and raised `aliasing_split` threshold to `episodes_seen >= 6, n_pos >= 5`.
   - Exempted `NavAdjacentAndFace` from negative utility checks when `plan()` encounters cut-set barriers (`has_barriers=bool(self._cur_barriers)`).
2. **PAV + Canonical Top-Corner Separation (`substrate.py`, `explorer.py`, `planner.py`)**:
   - In `_fit_canonical_weights`, stopped folding `all(ta > 0.72)` top-corner samples into linear `w` even when `len(non_top) < 3` (fitting `w` on `non_top` with a stronger ridge prior `1.5` or gentle positive slope prior `1.5`, keeping `bonus` strictly separated).
   - Used calibrated PAV `predict_aux_reward` (`aux_r2 >= 0.90`, or `>= 0.80` under low polarity confidence) on unmodified stones in `WA*` and skipped forcing negative deposits on Episodes `>= 1` once `aux_r2 >= 0.85`.
3. **Proactive Held-Item `drop` Discovery & Dead-End Short-Circuit (`explorer.py`, `planner.py`)**:
   - Tracked 0-arg action probes conditioned on `bool(held_sig)` (`_scope_act_probes_held`) so `cold/B5c` probes `drop` (`act 4`) as soon as it holds a distractor facing an empty cell.
   - Short-circuited `_has_potentially_achieving_mode` (`< 0.3 ms`, `0` expansions, still invoking 1 batched neural forward pass for anti-bypass) when: (a) all achieving `disc_eq` modes on `g.src` are blocked in `_ep_failed_ops` with no `V2` latent spec or unheld alternative witness available (`C1 no_v2` / `C1 history_k`: `116.7 ms -> <= 2 ms`), or (b) an `edge_present` attachment goal has a full capacity-1 hand with no `ATTACH_DEL` / swap mode learned yet (`cold/B5c`: `47.7 ms -> <= 2 ms`).
4. **Lightweight Constructor Unification (`concept_inventor.py`, `skill_library.py`, `planner.py`, `agent.py`)**:
   - Unified `V1` predicate evaluation across witness snapshots and `WA*` `_SimState` under one shared typed `eval_v1_predicate` AST interpreter over `PredicateStateAccessor`.
   - Factored shared `_colocate_and_apply_macro` across `activate_enabler_open` and `acquire_witness_apply`, and replaced the `_verify_cf_sandbox` stub in `skill_library.py` with genuine read-only `_SimState` counterfactual replay (`planner.verify_cf_trace`, zero permanent state mutation, scope-aligned per example).

---

## 3. Pre-Run Computation, Storage & Cumulative Tuning Cost Accounting (`docs/computation-reporting.md`)

### 3.1 Dimensions, Bounds & Theoretical Complexity

- **Backends:** `views3` (`V=3, d=64, K=4, H=32, F_dyn<=48, delta_dim=6, float32`, `MAX_CORE_SLOTS=192`, grouped zero-copy BLAS SGEMM + `(cf, cb)` transpose + RAM-only EWC `ewc_lambda=1.5`) vs. `simple_mlp` (`d=64`, 2-layer GELU MLPs, `float32`).
- **Caps:** `max_invented_predicates = 24`, `max_latent_vars = 16`, `max_skills = 16`, `max_stream_scopes = 12`, RAM-only `_rel_anchor_paths <= 32`, PAV aux points `<= 64` (knots `<= 16`).
- **Planner & sleep:** `WA*` (`w=1.35`, `N_max=384` [or `192` for `is_max_rew`], `C_TT=512`, `K^2` tube gate, inner macro rollout cap `<= 192` expansions/call, `< 0.05 ms` grid reachability pre-check, dead-end short-circuit `< 0.3 ms`), sleep consolidation (`<= 20` AdamW steps, stratified replay batch `<= 64 + max(48, 2 * n_prior_slots)`, per-slot balanced weights `<= 2.5×`).

| Phase | Time Complexity | Peak RAM Workspace |
|---|---|---|
| **Construction** | $O(V H d^2)$ (`views3`) / $O(d^2)$ (`mlp`) | `< 2.0 MiB` |
| **Online Step (`observe`)** | $O(V K H d^2 + |\mathcal{V}_{\text{pred}}| N + n_{\text{aux}} \log n_{\text{aux}})$ | `< 0.8 MiB` |
| **Sleep Consolidation (`V1+V2+V3`)** | $O(S V U K H d^2 + |\mathcal{R}|^2 |W| + |\tau| |\mathcal{O}| + N_{\text{cf}} L_{\text{cf}})$ | `~6.5 MiB` transient |
| **Inference (`select_action`)** | $O(G_{\text{grid}} + N_{\text{exp}} + U_{\text{uniq}} V K d^2)$ | `< 0.6 MiB` |

### 3.2 Persistent Byte Budget (`PI01`, `< 5,242,880 B` Cap)

| Component | `continual_full` (`views3`) | `matched_simple_transition_baseline` (`simple_mlp`) |
|---|---:|---:|
| Fresh uncompressed `PI01` checkpoint | **`1,785,357 B` (`1.7026 MiB`)** | **`374,456 B` (`0.3571 MiB`)** |
| Post-`D1_GraphCatalyst` uncompressed `PI01` checkpoint | **`1,804,256 B` (`1.7207 MiB`)** | **`381,896 B` (`0.3642 MiB`)** |
| Expected post-stream total (`MAX_CORE_SLOTS=192`, `< 5,242,880 B` cap) | **`<= 2.65 MiB`** | **`<= 0.65 MiB`** |
| Replay buffers / EWC Fisher / `_rel_anchor_paths` / `_ep_blocked_mod_verts` / `_ep_failed_ops` / `_op_modes_cache` / `_cf_examples` / optimizer state on disk | **`0 B`** (RAM only) | **`0 B`** (RAM only) |

### 3.3 Cumulative Selection / Tuning Compute (Explicitly Accounted)

Per [`docs/computation-reporting.md`](computation-reporting.md), all prior Phase I.1 smoke and Dev tuning compute is carried forward transparently:
- **Phase I.1 v1 Smoke (`seed 530`, commit `f1f6888`, `reports/phase-i1-smoke-runtime.json`, `6/17` bars — HOLD):** `390.5006 s` wall | `1,115.5302 s` agg worker CPU (`parent_cpu = 0.0631 s`) | `576,952 KiB` max RSS.
- **Phase I.1-v2 Smoke (`seed 531`, commit `db49470`, `reports/phase-i1-v2-smoke-runtime.json`, `8/17` bars — HOLD):** `243.7444 s` wall | `685.2374 s` agg worker CPU (`parent_cpu = 0.0601 s`) | `579,952 KiB` max RSS.
- **Phase I.1-v3 Smoke (`seed 532`, commit `91927bf`, `reports/phase-i1-v3-smoke-runtime.json`, `12/17` bars — HOLD):** `286.7402 s` wall | `834.4518 s` agg worker CPU (`parent_cpu = 0.0574 s`) | `538,856 KiB` max RSS.
- **Phase I.1-v4 Smoke (`seed 533`, commit `13f98b5`, `reports/phase-i1-v4-smoke-runtime.json`, `13/17` bars — HOLD):** `230.9712 s` wall | `676.5580 s` agg worker CPU (`parent_cpu = 0.0610 s`) | `532,448 KiB` max RSS.
- **Cumulative prior smoke tuning total (`seeds 530 + 531 + 532 + 533`):** **`1,151.9564 s` wall / `3,311.7774 s` aggregate worker CPU**.
- **Phase I.1-v5 Pre-Freeze Dev Unit Verification (`33/33` tests across `test_general_core_dev`, `test_phase_h1a_adapters_and_freeze`, `test_phase_i_core_dev`):** **`365.684 s`** single-process wall time.

---

## 4. Pre-Committed Pass Bars (`17` Checks) & Strict `seed 534` Stop-Gate

All 17 pass bars remain strictly unchanged without relaxation:
1. **Tier A (`C1` & `C2`):** `continual_full` beats `cold_start_full`, `continual_weights_only_no_vocab`, and step-matched `incompatible_curriculum_control` on early AULC (`Episodes 1–6`) by `>= +0.25`; reduces `steps_to_first_solve` by `>= 2.0×` vs. `cold_start_full` and `incompatible_curriculum_control`; late solve (`Episodes 9–16`) `>= 0.75` while `no_latent_var_invention` `<= 0.35`.
2. **Tier B & Retention:** `CLUTRR` `k=3..6 >= 0.85` with `views3 > simple_mlp` on `k=5..6`; `DoorKey-5x5` and `HiddenLock-DoorKey-5x5` early (`Episodes 1–4`) beats `cold_start_full` by `>= +0.20` with late `>= 0.70`; `AlchemyCraft >= 0.70`, `Unlock >= 0.70`, `BoxPush >= 0.60`, `PickupLoc >= 0.60`, `SymbolicAlchemy >= 165.0`; `Stage B6` frozen retention `>= 0.90` across `CLUTRR`, `AlchemyCraft`, `Unlock`, and `BoxPush`.
3. **Efficiency, Invariance & Honesty:** Real expansion-based Minton branching ratio `<= 1.10×` (`exp_off > 0`); `C1_recycled_ids >= 0.90 * C1_late`; single-thread CPU P50 latency `<= 8.0 ms/step` across ALL tracks (`--workers 3` max); `PI01` checkpoint `< 5,242,880 B` with `roundtrip_sha_exact == True` on **all `26` runs**; `untrained_random_weights_core` collapses by `>= +0.40` with `inference_calls > 0` on every track.
4. **Strict `seed 534` Stop-Gate:** Execute `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/phase_i1_contract.py --mode smoke --workers 3` on **`seed 534` ONLY**, write `reports/phase-i1-v5-smoke.json.gz` (`mtime=0`) and `reports/phase-i1-v5-smoke-runtime.json`, verify `git_at_start.dirty == false` and `git_at_end.dirty == false`, and **HALT IMMEDIATELY** for human review. **Do NOT execute confirmation seeds `741–745`.**
