# Phase I.1-v2 Contract — Remediated Continual Representation Expansion, Latent-State Invention & Cross-Domain Competence Acquisition

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-02`).** All `30/30` Dev unit tests (`tests/test_general_core_dev.py` [10/10], `tests/test_phase_h1a_adapters_and_freeze.py` [3/3], `tests/test_phase_i_core_dev.py` [17/17], including `test_12`–`test_17` covering all 5 `seed 530` remediations) passed `100%` on Dev fixtures and Tier A curricula ONLY without reading or modifying `experiments/adapters/*` during core development.
> **Seed Policy & Strict Stop-Gate:** Dev Smoke = **`seed 531`** ONLY (`reports/phase-i1-v2-smoke.json.gz` + `reports/phase-i1-v2-smoke-runtime.json`). Reserved confirmation seeds **`741, 742, 743, 744, 745`** remain strictly locked and **MUST NOT** be executed until `seed 531` receipts and invented vocabulary dumps (`V1`, `V2`, `V3`) are reviewed and approved.
> **Historical Freeze Integrity:** `README.md`, `src/general_core/` (`SHA-256 e3c3f115...`, `9` files), `src/trained_core/` (`SHA-256 16bc09a7...`, `7` files), all four `experiments/adapters/*` files, and all historical receipts (`reports/phase-h*`, `reports/phase-i1-smoke.json.gz`, `reports/phase-i1-smoke-runtime.json`) remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase I.1-v2 Core** | `src/phase_i_core/` | `10` `.py` files (`11,502` LOC) | `e0a658b168d5cbd6eeea0e01e1ff2926d5a0ca267db1566abe0d20717f6c54f2` |
| **Frozen Phase H-Op-v5 Core** | `src/trained_core/` | `7` `.py` files (`10,257` LOC) | `16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/phase_i_core/` SHA-256 manifest:
- `__init__.py` (`71` LOC): `2068e081cb37b36cd50a199bd28e138ba17ea0ce8c1a8190cbc3f50c9203d48d`
- `agent.py` (`699` LOC): `42c0f92fea514bdb2f773ec75c0f49217e09fd9c20b2507c1edc0c8fce659a3c`
- `concept_inventor.py` (`776` LOC): `489e4e1425879cbd7683156c576c30085973f423d136932408055a973729771f`
- `explorer.py` (`1,013` LOC): `1dc020445b69011fc0d059a85a0afc45f392f42c1b7c60b0bb4b148121afdb33`
- `grounder.py` (`439` LOC): `11ad9e08d31780922c418d1f4926155705069f65b62909cfcae1d7a5722086e0`
- `latent_state_inventor.py` (`1,220` LOC): `8db6d681749775c0fb9a23ba4eecd392c6a557f4d54b134ec9be7d41a3d7c30b`
- `planner.py` (`2,445` LOC): `2b11c10bfe53b611ff1b548862e703340dbdd94a238868a4dccc9e562b5725d0`
- `role_aligner.py` (`1,116` LOC): `f1fb0aa2f1cc127f9e535b54dee8a56d14a638f9a20e5b314e2609b141697627`
- `skill_library.py` (`544` LOC): `6fa35d09b2abe652f9e0a7b55151455e847d317cb8ac5acd5e0f87606fda3ed6`
- `substrate.py` (`3,179` LOC): `209631fe2db0dc8547be6525f2519f9c2adb98676ae833ccd07f8fe5b93b3007`

---

## 2. Prior Work & `seed 530` Root-Cause Remediations

A full dated `Phase I.1-v2` pre-freeze literature and diagnostic review is recorded at the top of [`docs/prior-work.md`](prior-work.md) (referencing **Pearl (2009)** *Causality* `[familiar]`, **Minton (1988)** `[search summary, familiar]`, **Adams & MacKay (2007)** `[familiar]`, and **Kirkpatrick et al. (2017)** `[familiar]`). Summary of the five root-cause fixes remediating the `seed 530` HOLD (`6/17` pass bars, commit `f1f6888`):

1. **Atomic `Gate-1` Skill Utility Accounting, `V2` Causal Non-Confounding & `C2` Episode-1 Motif Activation** (`skill_library.py`, `planner.py`, `latent_state_inventor.py`, `explorer.py`):
   - Replaced split check/save updates with atomic `record_plan_skill_outcome(applicable_skills, used_skills, plan_len)` (never penalizing used skills or `< 3`-step primitive plans, and forbidding suspension while `saved_expansions > eval_checks`).
   - Enforced within-episode interventional `fail -> do(setter) -> succeed` flip evidence (`n_interv_flips >= 2`) in `SetterSplit`, excluding pure locomotor roles (`EGO_TURN`, `TRANS_SINGLE`) unless interventional flips occur at a distinct non-gated setter entity.
   - Added immediate PSR diagnostic-ping motif activation (`maybe_activate_motif_on_diag_zero`) and fast Episode-1 goal-entity diagnostic/push probing on `C2`.
2. **Domain-ID-Free Scope Non-Collision, Aliasing Child-Scope Inheritance & `Stage B6` Retention** (`role_aligner.py`, `substrate.py`):
   - Tightened `detect_scope` to require exact action-set, arity-map, and spatial attribute-channel agreement before reusing an interactive scope (preventing `BoxPush` vs. `DoorKey` collisions), and fixed `_recompute_attr_roles` (`f_mut > 0 and nf_mut == 0`) so shared focal-direction / non-focal-type attribute `0` is recognized as `EGO_CYCLIC`.
   - Added aliasing child-scope splitting (`split_child_scope_from_aliasing`) inheriting `RoleSignature` bindings and kinematics without corrupting parent scopes (`B5a`/`B3`/`B4`).
   - Fixed `consolidate_relational` return keys (`n_rules` + `n_comp_rules`), added a bounded RAM-only relational anchor buffer (`<= 32` paths, `0 B` on `PI01` disk), scaled EWC on both `B` and `sensory` (and excluded `msg_fc`/`rel_fc` from interactive `SimpleMLP` `AdamW`), and protected un-replayed / relational slot rows from weight decay.
3. **Graph-World Two-Part Epistemic Prefix & `AttachedAttrEq` `V1` Combinator** (`explorer.py`, `role_aligner.py`, `concept_inventor.py`, `substrate.py`, `planner.py`):
   - Separated many-to-one containment (`max_in >= 2`) from degree-1 attachment (`max_in <= 1`) in `_recompute_rel_roles` and added non-spatial graph-world 2-part `edge_present` prefixes via `UnifiedBeliefPlanner` (`_plan_graph_prep_to_entity`).
   - Added `ComposeRel(r1, r1^T)` co-location, depth-2 `AttachedAttrEq(attach, attr, val)` invention for non-matching attachment types (e.g., crafting reagents), fixed `audit_mode` to group strictly by `mode.required_pred_slots` (not unattached `self.specs`), prioritized `disc_c` over `struct_c` and focal edges in `_infer_mode_descriptor`, and added a learned discrete-chain `disc_eq` heuristic in `UnifiedBeliefPlanner`.
4. **Barrier-Clearing Subgoals in `WA*` & Single-Thread CPU Latency `<= 8.0 ms/step` P50** (`planner.py`, `explorer.py`):
   - Added `< 0.05 ms` grid reachability and cut-set barrier extraction (`compute_grid_reachability`), allowing `WA*` and `explorer` to clear blocking doors on `cont_target` / `edge_present` goals, using simulated `disc_ov` signatures (`_entity_local_sig_sim`), gating `pres_change < 0` (`pickup`) by non-witness object-type signature, and early-returning `< 0.3 ms` on unreachable unlearned goals.
   - Added `O(1)` root position/sig caches, allocation-free `_sim_g_key`, substrate-versioned `_ver_score_cache`, and single batched neural pre-warm at `plan()` entry.
5. **Multi-Trial `maximize_reward` (`SymbolicAlchemy`) & `100%` Exact `PI01` Round-Trip SHA** (`substrate.py`, `planner.py`, `explorer.py`, `agent.py`):
   - Fixed `trial_reset` detection under reused entity IDs (`len(add_ents) >= 2` or `len(cont_changes) >= 2`), guarded `SlotKalmanFilter._update_noise_est` against global respawn jumps (`vals[0] > 0.25`, preventing `sigma_obs_sq` blowup from swallowing `norm=2.0` shifts), guaranteed 0-arg `stop_trial` classification, and excluded `trial_reset` deltas from `HyperoctahedralBelief.fit_orthogonal_subspace`.
   - Fixed episodic modifier probing to require `ep_n_pos >= 1` (not potion-consumption `w_change == 1.0`) while selecting maximally distant vertices from boundary-clipped attempts; tightened `is_max_rew` `WA*` heuristics with remaining modifier budget, confident-belief non-improving shift pruning, and immediate positive-harvest plan tracking.
   - Persisted and restored all `PhaseICoreConfig` flags and canonicalized episodic slots identically in `export_persistent_state` / `import_persistent_state` for `100%` exact `PI01` round-trip SHA-256 across all arms.

---

## 3. Architectural Guardrails (Unchanged)

1. **Zero `z_ctx[0..47]` & Single `UnifiedBeliefPlanner`:** Zero hand-engineered domain features, zero task-family sub-planners, zero `agent.set_domain(...)` calls.
2. **Boundary-Free Sequential Persistence (`PI01`):** One persistent `PhaseICoreAgent` across domains, `< 5,242,880 B` uncompressed `PI01` checkpoint, exact round-trip SHA-256, `0 B` raw episode buffers / EWC Fisher / relational anchor paths / optimizer states on disk.
3. **Anti-Bypass & Fair Baselines:** `untrained_random_weights_core` runs genuine neural inference (`inference_calls > 0` on every track); `matched_simple_transition_baseline` (`simple_mlp`) and `history_k_baseline` run unhandicapped.

---

## 4. Pre-Run Computation, Storage & Cumulative Tuning Cost Accounting (`docs/computation-reporting.md`)

### 4.1 Dimensions, Bounds & Theoretical Complexity

- **Backends:** `views3` (`V=3, d=64, K=4, H=32, F_dyn<=48, delta_dim=6, float32`, grouped zero-copy BLAS SGEMM + `(cf, cb)` transpose + RAM-only EWC `ewc_lambda=1.5`) vs. `simple_mlp` (`d=64`, 2-layer GELU MLPs, `float32`).
- **Caps:** `max_invented_predicates = 24`, `max_latent_vars = 16`, `max_skills = 16`, `max_stream_scopes = 12`, RAM-only `_rel_anchor_paths <= 32`.
- **Planner & sleep:** `WA*` (`w=1.35`, `N_max=384` [or `192` for `is_max_rew`], `C_TT=512`, `K^2` tube gate, `< 0.05 ms` grid reachability pre-check), sleep consolidation (`<= 20` AdamW steps, capped replay batch `<= 88`).

| Phase | Time Complexity | Peak RAM Workspace |
|---|---|---|
| **Construction** | $O(V H d^2)$ (`views3`) / $O(d^2)$ (`mlp`) | `< 2.0 MiB` |
| **Online Step (`observe`)** | $O(V K H d^2 + |\mathcal{V}_{\text{pred}}| N)$ | `< 0.8 MiB` |
| **Sleep Consolidation (`V1+V2+V3`)** | $O(S V U K H d^2 + |\mathcal{R}|^2 |W| + |\tau| |\mathcal{O}|)$ | `~6.0 MiB` transient |
| **Inference (`select_action`)** | $O(G_{\text{grid}} + N_{\text{exp}} + U_{\text{uniq}} V K d^2)$ | `< 0.6 MiB` |

### 4.2 Persistent Byte Budget (`PI01`, `< 5,242,880 B` Cap)

| Component | `continual_full` (`views3`) | `matched_simple_transition_baseline` (`simple_mlp`) |
|---|---:|---:|
| Fresh uncompressed `PI01` checkpoint | **`1,785,353 B` (`1.7026 MiB`)** | **`374,452 B` (`0.3571 MiB`)** |
| Expected post-stream total (`< 5,242,880 B` cap) | **`<= 2.25 MiB`** | **`<= 0.55 MiB`** |
| Replay buffers / EWC Fisher / `_rel_anchor_paths` / optimizer state on disk | **`0 B`** (RAM only) | **`0 B`** (RAM only) |

### 4.3 Prior Cumulative Selection / Tuning Compute (Explicitly Accounted)

Per `docs/computation-reporting.md`, prior Phase I.1 smoke tuning compute is explicitly recorded and never hidden:
- **Phase I.1 v1 Smoke (`seed 530`, commit `f1f6888`, `reports/phase-i1-smoke-runtime.json`, `6/17` bars passed — HOLD):**
  - Wall time: **`390.5006 s`** (`--workers 3`, `1` thread/worker)
  - Aggregate worker CPU time: **`1,115.5302 s`** (`parent_cpu_seconds = 0.0631 s`)
  - Max worker peak RSS: **`576,952 KiB`** (`~563.4 MiB`)
- **Phase I.1-v2 Pre-Freeze Dev Unit Verification (`30/30` tests across `test_general_core_dev`, `test_phase_h1a_adapters_and_freeze`, `test_phase_i_core_dev`):** `208.54 s` single-process wall time.

---

## 5. Pre-Committed Pass Bars (`17` Checks) & Strict `seed 531` Stop-Gate

All 17 pass bars from [`docs/phase-i1-contract.md`](phase-i1-contract.md#L130-L147) remain strictly unchanged without relaxation:
1. **Tier A (`C1` & `C2`):** `continual_full` beats `cold_start_full`, `continual_weights_only_no_vocab`, and `incompatible_curriculum_control` on early AULC (`Episodes 1–6`) by `>= +0.25`; reduces `steps_to_first_solve` by `>= 2.0×` vs. `cold_start_full` and `incompatible_curriculum_control`; late solve (`Episodes 9–16`) `>= 0.75` while `no_latent_var_invention` `<= 0.35`.
2. **Tier B & Retention:** `CLUTRR` `k=3..6 >= 0.85` with `views3 > simple_mlp` on `k=5..6`; `DoorKey-5x5` and `HiddenLock-DoorKey-5x5` early (`Episodes 1–4`) beats `cold_start_full` by `>= +0.20` with late `>= 0.70`; `AlchemyCraft >= 0.70`, `Unlock >= 0.70`, `BoxPush >= 0.60`, `PickupLoc >= 0.60`, `SymbolicAlchemy >= 165.0`; `Stage B6` frozen retention `>= 0.90` across `CLUTRR`, `AlchemyCraft`, `Unlock`, and `BoxPush`.
3. **Efficiency, Invariance & Honesty:** Minton branching ratio `<= 1.10×`; `C1_recycled_ids >= 0.90 * C1_late`; single-thread CPU P50 latency `<= 8.0 ms/step` across ALL tracks (`--workers 3` max); `PI01` checkpoint `< 5,242,880 B` with `roundtrip_sha_exact == True` on every arm; `untrained_random_weights_core` collapses by `>= +0.40` with `inference_calls > 0` on every track.
4. **Strict `seed 531` Stop-Gate:** Execute `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/phase_i1_contract.py --mode smoke --workers 3` on **`seed 531` ONLY**, write `reports/phase-i1-v2-smoke.json.gz` (`mtime=0`) and `reports/phase-i1-v2-smoke-runtime.json`, verify `git_at_start.dirty == false` and `git_at_end.dirty == false`, and **HALT IMMEDIATELY** for human review. **Do NOT execute confirmation seeds `741–745`.**
