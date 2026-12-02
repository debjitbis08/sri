# Phase I.1-v4 Contract — Full Core & Harness Remediation Targeting 17/17 Smoke Pass Bars

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-03`).** All `32/32` Dev unit tests (`tests/test_general_core_dev.py` [10/10], `tests/test_phase_h1a_adapters_and_freeze.py` [3/3], `tests/test_phase_i_core_dev.py` [19/19], including new `test_19_v4_unlock_drop_deadbolt_pav_c2mlp_minton` covering PAV isotonic aux readout, `DevUnlock`, remote-switch `DevHiddenDeadbolt` `V2` vs. `no_v2` collapse, 0-arg spatial `drop` swap recovery, real expansion-based anti-Minton with aligned scrambler seed, and `C2 simple_mlp` non-regression) passed `100%` (`305.153 s`) without reading or modifying `experiments/adapters/*`.
> **Seed Policy & Strict Stop-Gate:** Dev Smoke = **`seed 533`** ONLY (`reports/phase-i1-v4-smoke.json.gz` + `reports/phase-i1-v4-smoke-runtime.json`). Reserved confirmation seeds **`741, 742, 743, 744, 745`** remain strictly locked and **MUST NOT** be executed until `seed 533` receipts and invented vocabulary dumps (`V1`, `V2`, `V3`) are reviewed and approved.
> **Historical Freeze Integrity:** `README.md`, `src/general_core/` (`SHA-256 e3c3f115...`, `9` files), `src/trained_core/` (`SHA-256 16bc09a7...`, `7` files), all four `experiments/adapters/*` files, and all historical receipts (`reports/phase-h*`, `reports/phase-i1-smoke*`, `reports/phase-i1-v2-smoke*`, `reports/phase-i1-v3-smoke*`) remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase I.1-v4 Core** | `src/phase_i_core/` | `10` `.py` files (`12,376` LOC) | `cbc2fa190fc26bce0330064fb92d9c7eaa38e436e55587959bed1f9a530d7219` |
| **Frozen Phase H-Op-v5 Core** | `src/trained_core/` | `7` `.py` files (`10,257` LOC) | `16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/phase_i_core/` SHA-256 manifest:
- `__init__.py` (`71` LOC): `2068e081cb37b36cd50a199bd28e138ba17ea0ce8c1a8190cbc3f50c9203d48d`
- `agent.py` (`767` LOC): `2dc0de9823a8345f28e3476bd0a4c70283da2b0765420b1c69b17bad2ac497b2`
- `concept_inventor.py` (`824` LOC): `a33d0d1c6c90b9e0e87a1007810d60ea6c2f3f3c857062b8b45204dc8ffccf58`
- `explorer.py` (`1,175` LOC): `f1113e016fbcb0f57e636e173534fcdfe342aa10d67ec857d9880eacdf4cc285`
- `grounder.py` (`441` LOC): `fb83a199b71036f3cbbde348adc1a8c68b077f848291e5075fe31909e4a9e061`
- `latent_state_inventor.py` (`1,281` LOC): `fc24e3f44559b070bfeebd952b076ff4303c7eae57952c8b50060c6bcafe9d1c`
- `planner.py` (`2,727` LOC): `cebf9090fa590f8e461726c752068a07160cbad3e6d68f84a0aeb0e9944d3067`
- `role_aligner.py` (`1,126` LOC): `4cf19b78a4e95a9fc6a6785356fafa96ed1f0678923e72f4cfeaa4676e54fec9`
- `skill_library.py` (`544` LOC): `6fa35d09b2abe652f9e0a7b55151455e847d317cb8ac5acd5e0f87606fda3ed6`
- `substrate.py` (`3,420` LOC): `7bf3a064ca8af3e4543808a2c1bc67da957e38c7107241bfcd9e9790842c444a`

---

## 2. Prior Work & `seed 532` (`12/17`) Root-Cause Remediations

A dated `Phase I.1-v4` pre-freeze review is recorded at the top of [`docs/prior-work.md`](prior-work.md) (citing **Barlow et al. 1972** PAV isotonic regression `[familiar]`, **Muggleton & De Raedt 1994** / **Silver et al. 2023** existential witness typing `[search summary, familiar]`, **Pearl 2009** `[familiar]`, and **Minton 1988** `[search summary, familiar]`).

### 2.1 Declared 4-Combinator `V1` Grammar (`concept_inventor.py`)
`Phase I.1-v4` formally declares four domain-agnostic `V1` depth-2 relational combinators (all persisted in `PI01`, zero benchmark names or raw IDs):
1. `ComposeRel(r1, r2)` (`cost_bits = 3.8 / 4.0`): two-hop relational composition (including `r o r^T` co-location).
2. `WitnessAttrMatch(r_attach, attr_role)` (`cost_bits = 3.5`): `exists w != u, v: r_attach(u, w) & attr(w) == attr(v)`.
3. `NegatedRoleNeighbor(r_dir, solid_mask)` (`cost_bits = 3.0 / 3.5`): spatial antipodal clearance.
4. `ExistsAttachedWithTag(r_attach, attr_role, val)` (`cost_bits = 3.8 > 3.5`): standard ILP existential witness typing `exists w != u, v: r_attach(u, w) & attr(w) == val` over non-spatial `ATTACHMENT_DEG1` roles (blocked on `struct_edge` modes; strictly higher MDL cost than `WitnessAttrMatch` so relational equality always wins on equal NLL).

Paired with exact 2-conjunct MDL checking across distinct predicate kinds (`<= 6` pairs) when mixed failure modes prevent a single predicate from clearing `DELTA_MDL_PROMOTE_NATS`, plus clearing stale pre-`V1` entries on `_refresh_mode_replay`, skipping structural capacity-1 hand-full negatives on pure `ATTACH_ADD`, and restricting `_find_graph_loc_rel` to relations shared by non-focal entities.

### 2.2 Six Targeted Remediations for the 5 Remaining `seed 532` Failures + `C2 simple_mlp` & Latency
1. **`anti_minton_le_1_10x` (`experiments/phase_i1_contract.py`, `experiments/phase_i_curricula.py`)**:
   - Added `episode_offset: int = 0` to `run_stage` so `minton_audit` warm-up (`episode_offset=0`, `4` episodes) and frozen held-out evaluation (`episode_offset=100`, `6` episodes) share the exact same `RelStateScrambler` seed (`seed + 777`), ensuring `exp_off > 0` and real `WA*` branching comparison.
2. **Stage `B5b` `HiddenLock-DoorKey-5x5` Genuine `V2` Causal Aliasing (`experiments/phase_i1_contract.py`, `explorer.py`, `planner.py`, `latent_state_inventor.py`)**:
   - Replaced trivial `2 -> 1` door bijection with runner-level `HiddenDeadboltWrapper` around untouched `BabyAIAdapter`: masks door `2 -> 1`, designates one outer-wall tile adjacent to the left room (never blocking walkable cells) as a remote silent deadbolt panel (`type=11`), and blocks `toggle (act 5)` even while holding the key until silent 0-arg `unlatch (act 6)` runs while facing that wall-panel (`0` visible state delta).
   - Added `setter` latent support on cut-set barriers in `planner.py`, per-`(local_act, entity)` post-remote-probe `STATE_TOGGLE` re-probing in `explorer.py`, and non-goal entity guard + non-excluded `other_static` filtering in `latent_state_inventor.py`.
3. **Stage `B3 Unlock` & `B6` Retention (`planner.py`, `agent.py`, `explorer.py`, `substrate.py`)**:
   - Fixed `_has_potentially_achieving_mode` to enforce `(sl.target_role == "focal") == (g.src == focal)` and `sl.disc_next_val_local == tgt_lv`, eliminating the `384`-expansion ego-turn false positive (`27.4 ms -> <= 8 ms` P50).
   - Added episode-persistent `_ep_failed_ops` keyed by `(scope_id, local_act, v_sig, held_sig, co_loc)` to break reversible-cycle `turn_left -> turn_right -> toggle(FAIL)` loops while immediately allowing simulated branches that acquire a witness or mutate a `V2` latent; conditioned `_scope_target_probes` on `held_sig`; added proactive rare-witness pickup in Priority 3a; and stopped outer-grid boundary bumps (`blocked_empty_cells`) from poisoning translation-invariant `g_dyn` on empty cells.
4. **Stage `B2 AlchemyCraft` (`concept_inventor.py`, `explorer.py`, `substrate.py`, `latent_state_inventor.py`)**:
   - Restored declared `ExistsAttachedWithTag` + 2-conjunct MDL + `_graph_probed_counts` (up to `4` probes when under-confirmed, eliminating the infinite `drop`/`gather` fallback loop), skipped capacity-1 hand-full negatives on `ATTACH_ADD`, and excluded observable `OP_ROLE_ATTACH_ADD` from `V2` `SetterSplit`.
5. **Stage `B5c PickupLoc` (`planner.py`, `grounder.py`)**:
   - Added dedicated 0-arg spatial `drop` (`v_m is None`, strictly guarded against swap-pickup `local_act`s having sibling `pres_change < 0`/`add_rels_local` modes) and `+2.0` wrong-held-item heuristic penalty on `edge_present` goals so `WA*` discards distractors in 1 step instead of hitting `384`-node timeouts; guarded contrastive negative `ego_dir_sum` updates in `grounder.py` until `total_terminals >= 2`.
6. **Stage `B5d SymbolicAlchemy`, `C2 simple_mlp` & P50 Latency (`substrate.py`, `planner.py`, `latent_state_inventor.py`)**:
   - Replaced OLS linear aux readout in `HyperoctahedralBelief` with monotone PAV isotonic piecewise-linear regression (`aux_knots`, `aux_r2`, `aux_obs_count` persisted in `PI01`), enabled aux-assisted posterior updates once `_subspace_axes_fitted >= 1` and $R^2 \ge 0.80$, and used `predict_aux_reward` in `WA*` when `top_polarity_confidence() < 0.75`.
   - Switched `consolidate()` from global batch-level inverse-frequency weighting (which inflated single crate-push negatives by `15–30×` across `12` deterministic turn/walk slots on `simple_mlp`) to per-slot balanced weighting (`<= 2.5×`), guarded `diagnostic_repair` refutation against blocked spatial clearance behind `v` even when `mode_obj is None`, and added `O(1)` `_op_modes_cache` in `substrate.py`.

---

## 3. Pre-Run Computation, Storage & Cumulative Tuning Cost Accounting (`docs/computation-reporting.md`)

### 3.1 Dimensions, Bounds & Theoretical Complexity

- **Backends:** `views3` (`V=3, d=64, K=4, H=32, F_dyn<=48, delta_dim=6, float32`, grouped zero-copy BLAS SGEMM + `(cf, cb)` transpose + RAM-only EWC `ewc_lambda=1.5`) vs. `simple_mlp` (`d=64`, 2-layer GELU MLPs, `float32`).
- **Caps:** `max_invented_predicates = 24`, `max_latent_vars = 16`, `max_skills = 16`, `max_stream_scopes = 12`, RAM-only `_rel_anchor_paths <= 32`, PAV aux points `<= 64` (knots `<= 16`).
- **Planner & sleep:** `WA*` (`w=1.35`, `N_max=384` [or `192` for `is_max_rew`], `C_TT=512`, `K^2` tube gate, inner macro rollout cap `<= 192` expansions/call, `< 0.05 ms` grid reachability pre-check, `O(1)` `_op_modes_cache`), sleep consolidation (`<= 20` AdamW steps, capped replay batch `<= 88`, per-slot balanced weights `<= 2.5×`).

| Phase | Time Complexity | Peak RAM Workspace |
|---|---|---|
| **Construction** | $O(V H d^2)$ (`views3`) / $O(d^2)$ (`mlp`) | `< 2.0 MiB` |
| **Online Step (`observe`)** | $O(V K H d^2 + |\mathcal{V}_{\text{pred}}| N + n_{\text{aux}} \log n_{\text{aux}})$ | `< 0.8 MiB` |
| **Sleep Consolidation (`V1+V2+V3`)** | $O(S V U K H d^2 + |\mathcal{R}|^2 |W| + |\tau| |\mathcal{O}|)$ | `~6.0 MiB` transient |
| **Inference (`select_action`)** | $O(G_{\text{grid}} + N_{\text{exp}} + U_{\text{uniq}} V K d^2)$ | `< 0.6 MiB` |

### 3.2 Persistent Byte Budget (`PI01`, `< 5,242,880 B` Cap)

| Component | `continual_full` (`views3`) | `matched_simple_transition_baseline` (`simple_mlp`) |
|---|---:|---:|
| Fresh uncompressed `PI01` checkpoint | **`1,785,357 B` (`1.7026 MiB`)** | **`374,456 B` (`0.3571 MiB`)** |
| Post-`D1_GraphCatalyst` uncompressed `PI01` checkpoint | **`1,804,258 B` (`1.7207 MiB`)** | **`381,901 B` (`0.3642 MiB`)** |
| Expected post-stream total (`< 5,242,880 B` cap) | **`<= 2.25 MiB`** | **`<= 0.55 MiB`** |
| Replay buffers / EWC Fisher / `_rel_anchor_paths` / `_ep_blocked_mod_verts` / `_ep_failed_ops` / `_op_modes_cache` / optimizer state on disk | **`0 B`** (RAM only) | **`0 B`** (RAM only) |

### 3.3 Cumulative Selection / Tuning Compute (Explicitly Accounted)

Per [`docs/computation-reporting.md`](computation-reporting.md), all prior Phase I.1 smoke and Dev tuning compute is carried forward transparently:
- **Phase I.1 v1 Smoke (`seed 530`, commit `f1f6888`, `reports/phase-i1-smoke-runtime.json`, `6/17` bars passed — HOLD):**
  - Wall: **`390.5006 s`** | Agg worker CPU: **`1,115.5302 s`** (`parent_cpu = 0.0631 s`) | Max RSS: **`576,952 KiB`**
- **Phase I.1-v2 Smoke (`seed 531`, commit `db49470`, `reports/phase-i1-v2-smoke-runtime.json`, `8/17` bars passed — HOLD):**
  - Wall: **`243.7444 s`** | Agg worker CPU: **`685.2374 s`** (`parent_cpu = 0.0601 s`) | Max RSS: **`579,952 KiB`**
- **Phase I.1-v3 Smoke (`seed 532`, commit `91927bf`, `reports/phase-i1-v3-smoke-runtime.json`, `12/17` bars passed — HOLD):**
  - Wall: **`286.7402 s`** | Agg worker CPU: **`834.4518 s`** (`parent_cpu = 0.0574 s`) | Max RSS: **`538,856 KiB`**
- **Cumulative prior smoke tuning total (`seeds 530 + 531 + 532`):** **`920.9852 s` wall / `2,635.2194 s` aggregate worker CPU**.
- **Phase I.1-v4 Pre-Freeze Dev Unit Verification (`32/32` tests across `test_general_core_dev`, `test_phase_h1a_adapters_and_freeze`, `test_phase_i_core_dev`):** **`305.153 s`** single-process wall time.

---

## 4. Pre-Committed Pass Bars (`17` Checks) & Strict `seed 533` Stop-Gate

All 17 pass bars from [`docs/phase-i1-contract.md`](phase-i1-contract.md#L130-L147) (with v3's real expansion-based anti-Minton audit and full `26/26` `PI01` round-trip check) remain strictly unchanged without relaxation:
1. **Tier A (`C1` & `C2`):** `continual_full` beats `cold_start_full`, `continual_weights_only_no_vocab`, and step-matched `incompatible_curriculum_control` on early AULC (`Episodes 1–6`) by `>= +0.25`; reduces `steps_to_first_solve` by `>= 2.0×` vs. `cold_start_full` and `incompatible_curriculum_control`; late solve (`Episodes 9–16`) `>= 0.75` while `no_latent_var_invention` `<= 0.35`.
2. **Tier B & Retention:** `CLUTRR` `k=3..6 >= 0.85` with `views3 > simple_mlp` on `k=5..6`; `DoorKey-5x5` and `HiddenLock-DoorKey-5x5` early (`Episodes 1–4`) beats `cold_start_full` by `>= +0.20` with late `>= 0.70`; `AlchemyCraft >= 0.70`, `Unlock >= 0.70`, `BoxPush >= 0.60`, `PickupLoc >= 0.60`, `SymbolicAlchemy >= 165.0`; `Stage B6` frozen retention `>= 0.90` across `CLUTRR`, `AlchemyCraft`, `Unlock`, and `BoxPush`.
3. **Efficiency, Invariance & Honesty:** Real expansion-based Minton branching ratio `<= 1.10×` (`exp_off > 0`); `C1_recycled_ids >= 0.90 * C1_late`; single-thread CPU P50 latency `<= 8.0 ms/step` across ALL tracks (`--workers 3` max); `PI01` checkpoint `< 5,242,880 B` with `roundtrip_sha_exact == True` on **all `26` runs**; `untrained_random_weights_core` collapses by `>= +0.40` with `inference_calls > 0` on every track.
4. **Strict `seed 533` Stop-Gate:** Execute `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/phase_i1_contract.py --mode smoke --workers 3` on **`seed 533` ONLY**, write `reports/phase-i1-v4-smoke.json.gz` (`mtime=0`) and `reports/phase-i1-v4-smoke-runtime.json`, and **HALT IMMEDIATELY** for human review. **Do NOT execute confirmation seeds `741–745`.**
