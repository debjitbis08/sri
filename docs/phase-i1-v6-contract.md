# Phase I.1-v6 Contract — Self-Setter Invariance, Two-Fiber Respawn Separation, Explorer Search Bounding & Swap-Attachment

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-03`).** All `34/34` Dev unit tests (`tests/test_general_core_dev.py` [10/10], `tests/test_phase_h1a_adapters_and_freeze.py` [3/3], `tests/test_phase_i_core_dev.py` [21/21], including new `test_21_v6_self_setter_guard_two_fiber_dip_swap_pickup_and_caching` verifying invariant self-setter blocking + color-invariant `V2` promotion, 2-fiber single-stone dip non-reset + respawn noise guard + 1-arg-first `maximize_reward` probing, swap-`ATTACH_ADD` vs. `ATTACH_DEL` blocking, `RoleAligner` cache coherence, and distance-independent dead-end short-circuiting) passed `100%` (`304.127 s`) without reading or modifying `experiments/adapters/*`.
> **Seed Policy & Strict Stop-Gate:** Dev Smoke = **`seed 535`** ONLY (`reports/phase-i1-v6-smoke.json.gz` + `reports/phase-i1-v6-smoke-runtime.json`). Reserved confirmation seeds **`741, 742, 743, 744, 745`** remain strictly locked and **MUST NOT** be executed until `seed 535` receipts and invented vocabulary dumps (`V1`, `V2`, `V3`) are reviewed and approved.
> **Historical Freeze Integrity:** `README.md`, `src/general_core/` (`SHA-256 e3c3f115...`, `9` files), `src/trained_core/` (`SHA-256 16bc09a7...`, `7` files), all four `experiments/adapters/*` files, and all historical receipts (`reports/phase-h*`, `reports/phase-i1-smoke*`, `reports/phase-i1-v2-smoke*`, `reports/phase-i1-v3-smoke*`, `reports/phase-i1-v4-smoke*`, `reports/phase-i1-v5-smoke*`) remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase I.1-v6 Core** | `src/phase_i_core/` | `10` `.py` files (`13,016` LOC) | `3410c31f7abcc448a98a03106e44ee078f8837bb57835a00b2bd16cda29a7d47` |
| **Frozen Phase H-Op-v5 Core** | `src/trained_core/` | `7` `.py` files (`10,257` LOC) | `16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/phase_i_core/` SHA-256 manifest:
- `__init__.py` (`71` LOC): `2068e081cb37b36cd50a199bd28e138ba17ea0ce8c1a8190cbc3f50c9203d48d`
- `agent.py` (`782` LOC): `44658bdcc93af9e6c9816f9d752dc8d4f5c997dcfd74b4ab9a33abde00b777cd`
- `concept_inventor.py` (`883` LOC): `f3ae9ca0a43b2e63617bc277b4f790897935eaf86b5a87cef3ccde864f47d0e1`
- `explorer.py` (`1,264` LOC): `a2d49b127ef82d6950ccf182993397c549b1937561f5afa174c7694445ed3b7c`
- `grounder.py` (`441` LOC): `fb83a199b71036f3cbbde348adc1a8c68b077f848291e5075fe31909e4a9e061`
- `latent_state_inventor.py` (`1,333` LOC): `2b5d5e69e67b8d832fd9c947c50426ce575cdb715eea11672fe67af01af39871`
- `planner.py` (`2,893` LOC): `324ff382aa4f0b77194e0a95c5f78dd8000334d8d75848f4abd29663c1464572`
- `role_aligner.py` (`1,198` LOC): `035081a360af48c2b59cdfb4bee18d2a7f5560cee703b28c949aeba8e09de1e0`
- `skill_library.py` (`634` LOC): `1a65c662f9e4c7b989dc747ea46e7d8613962a294133da42a40d1ff95de761c5`
- `substrate.py` (`3,517` LOC): `d53dd152b243b2baa5dbf102289c5ad366e304f0adbbf470bfc351174e087a38`

---

## 2. Prior Work & Targeted `seed 534` (`13/17`) Root-Cause Remediations

A dated `Phase I.1-v6` pre-freeze review is recorded at the top of [`docs/prior-work.md`](prior-work.md) (referencing **Pearl 2009** `[familiar]`, **Littman, Sutton & Singh 2001** `[familiar]`, and **Hart, Nilsson & Raphael 1968 / Pohl 1970** `[familiar]`).

1. **Invariant Self-Setter Guard & Unstarved `V2` Silent-Enabler Probing (`latent_state_inventor.py`, `agent.py`, `explorer.py`)**:
   - Computed invariant entity-class signatures (`_sig_class`) inside `audit_aliased_mode` by excluding mutable attributes, bound `WitnessAttrMatch` tag attributes (passed from `agent.py`), and any static attribute that varies across positive targets of `mode` while another static class attribute remains constant.
   - Blocked self-action `SetterSplit` (`s_act == la_gated`) unless `s_cls is not None`, `gated_cls is not None`, `s_cls != gated_cls`, non-wall rare abundance (`<= 3`), and `n_interv_flips >= 2`; promoted `gated_target_sig` and `setter_target_sig` using invariant `_sig_class`.
   - Raised the cross-episode `_scope_target_probes` cap from `3` to `8` (once per episode) specifically for silent `UNKNOWN`/`REMOTE_MUTATOR` probes when `latents.enabled` and no confirmed `V2` spec exists yet in the scope, preventing `V2` starvation before `n_pos >= 3`.
2. **Two-Fiber Entity-Count `trial_reset` & Harvest-Before-Stop (`substrate.py`, `planner.py`, `explorer.py`)**:
   - Required `bool(self.substrate.reward_local_acts.get(scope.scope_id))` (never `stop_trial` alone) in `_has_potentially_achieving_mode` for `maximize_reward`, and prioritized 1-arg actions over 0-arg `stop_trial` in `explorer` Priority 2 when `maximize_reward` is active.
   - Changed `extract_observed_delta` to count distinct moved entities (`len({e for e, *_ in cont_changes}) >= 2`) so 2-fiber single-stone potion dips (`fid=0` 3D coords + `fid=1` 1D scalar) are never discarded as `trial_reset = True`, and skipped `_update_noise_est` in non-spatial discrete trial-reset `maximize_reward` scopes so inter-trial respawns cannot inflate `sigma_obs_sq`.
3. **Latency Elimination Across All 50 Tracks (`role_aligner.py`, `planner.py`, `explorer.py`)**:
   - Version-cached `RoleAligner` role queries (`get_ego_cyclic_attrs`, `get_static_tag_attrs`, `get_mutable_attrs`, `get_attachment_rels`) per `(scope_id, id(scope), _roles_ver)`, invalidating automatically on `_recompute_attr_roles` / `_recompute_rel_roles` (`0 B` serialized).
   - Added `max_expansions` to `UnifiedBeliefPlanner.plan(...)` and bounded `explorer._run_prep_plan` to `max_expansions=64` with at most `1` failed expansion search (`<= 4` total calls) per exploration step.
   - Dropped `cur_coloc` from the non-focal `disc_eq` dead-end short-circuit in `_has_potentially_achieving_mode` so empirically refuted `V2=False` goals short-circuit from any cell (`< 1.8 ms`).
4. **Swap-`ATTACH_ADD` Support (`planner.py`)**:
   - In `_apply_mode_effect` (`struct_edge`), when `rel_max_outdeg <= 1` and focal already holds another entity on `rr`, replaced the existing functional edge (and restored its spatial presence if `pres_change < 0`) whenever the scope has no separate `ATTACH_DEL` operator mode, while preserving capacity-1 blocking whenever a separate `ATTACH_DEL` (`drop`) mode exists.

---

## 3. Pre-Run Computation, Storage & Cumulative Tuning Cost Accounting (`docs/computation-reporting.md`)

### 3.1 Dimensions, Bounds & Theoretical Complexity

- **Backends:** `views3` (`V=3, d=64, K=4, H=32, F_dyn<=48, delta_dim=6, float32`, `MAX_CORE_SLOTS=192`, grouped zero-copy BLAS SGEMM + `(cf, cb)` transpose + RAM-only EWC `ewc_lambda=1.5`) vs. `simple_mlp` (`d=64`, 2-layer GELU MLPs, `float32`).
- **Caps:** `max_invented_predicates = 24`, `max_latent_vars = 16`, `max_skills = 16`, `max_stream_scopes = 12`, RAM-only `_rel_anchor_paths <= 32`, PAV aux points `<= 64` (knots `<= 16`).
- **Planner & sleep:** `WA*` (`w=1.35`, `N_max=384` [or `192` for `is_max_rew`, `<= 64` for explorer prep prefixes with `<= 1` failed search/step], `C_TT=512`, `K^2` tube gate, inner macro rollout cap `<= 192` expansions/call, `< 0.05 ms` grid reachability pre-check, distance-independent dead-end short-circuit `< 0.3 ms`, `O(1)` version-cached role lookups), sleep consolidation (`<= 20` AdamW steps, stratified replay batch `<= 64 + max(48, 2 * n_prior_slots)`, per-slot balanced weights `<= 2.5×`).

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
| Post-`D1_GraphCatalyst` uncompressed `PI01` checkpoint | **`1,800,049 B` (`1.7167 MiB`)** | **`380,555 B` (`0.3629 MiB`)** |
| Expected post-stream total (`MAX_CORE_SLOTS=192`, `< 5,242,880 B` cap) | **`<= 2.65 MiB`** | **`<= 0.65 MiB`** |
| Replay buffers / EWC Fisher / role caches / `_rel_anchor_paths` / `_ep_failed_ops` / `_cf_examples` / optimizer state on disk | **`0 B`** (RAM only) | **`0 B`** (RAM only) |

### 3.3 Cumulative Selection / Tuning Compute (Explicitly Accounted)

Per [`docs/computation-reporting.md`](computation-reporting.md), all prior Phase I.1 smoke and Dev tuning compute is carried forward transparently:
- **Phase I.1 v1 Smoke (`seed 530`, commit `f1f6888`, `reports/phase-i1-smoke-runtime.json`, `6/17` bars — HOLD):** `390.5006 s` wall | `1,115.5302 s` agg worker CPU (`parent_cpu = 0.0631 s`) | `576,952 KiB` max RSS.
- **Phase I.1-v2 Smoke (`seed 531`, commit `db49470`, `reports/phase-i1-v2-smoke-runtime.json`, `8/17` bars — HOLD):** `243.7444 s` wall | `685.2374 s` agg worker CPU (`parent_cpu = 0.0601 s`) | `579,952 KiB` max RSS.
- **Phase I.1-v3 Smoke (`seed 532`, commit `91927bf`, `reports/phase-i1-v3-smoke-runtime.json`, `12/17` bars — HOLD):** `286.7402 s` wall | `834.4518 s` agg worker CPU (`parent_cpu = 0.0574 s`) | `538,856 KiB` max RSS.
- **Phase I.1-v4 Smoke (`seed 533`, commit `13f98b5`, `reports/phase-i1-v4-smoke-runtime.json`, `13/17` bars — HOLD):** `230.9712 s` wall | `676.5580 s` agg worker CPU (`parent_cpu = 0.0610 s`) | `532,448 KiB` max RSS.
- **Phase I.1-v5 Smoke (`seed 534`, commit `56d24de`, `reports/phase-i1-v5-smoke-runtime.json`, `13/17` bars — HOLD):** `397.3578 s` wall | `1,146.5078 s` agg worker CPU (`parent_cpu = 0.0589 s`) | `506,852 KiB` max RSS.
- **Cumulative prior smoke tuning total (`seeds 530 + 531 + 532 + 533 + 534`):** **`1,549.3142 s` wall / `4,458.2852 s` aggregate worker CPU**.
- **Phase I.1-v6 Pre-Freeze Dev Unit Verification (`34/34` tests across `test_general_core_dev`, `test_phase_h1a_adapters_and_freeze`, `test_phase_i_core_dev`):** **`304.127 s`** single-process wall time.

---

## 4. Pre-Committed Pass Bars (`17` Checks) & Strict `seed 535` Stop-Gate

All 17 pass bars remain strictly unchanged without relaxation:
1. **Tier A (`C1` & `C2`):** `continual_full` beats `cold_start_full`, `continual_weights_only_no_vocab`, and step-matched `incompatible_curriculum_control` on early AULC (`Episodes 1–6`) by `>= +0.25`; reduces `steps_to_first_solve` by `>= 2.0×` vs. `cold_start_full` and `incompatible_curriculum_control`; late solve (`Episodes 9–16`) `>= 0.75` while `no_latent_var_invention` `<= 0.35`.
2. **Tier B & Retention:** `CLUTRR` `k=3..6 >= 0.85` with `views3 > simple_mlp` on `k=5..6`; `DoorKey-5x5` and `HiddenLock-DoorKey-5x5` early (`Episodes 1–4`) beats `cold_start_full` by `>= +0.20` with late `>= 0.70`; `AlchemyCraft >= 0.70`, `Unlock >= 0.70`, `BoxPush >= 0.60`, `PickupLoc >= 0.60`, `SymbolicAlchemy >= 165.0`; `Stage B6` frozen retention `>= 0.90` across `CLUTRR`, `AlchemyCraft`, `Unlock`, and `BoxPush`.
3. **Efficiency, Invariance & Honesty:** Real expansion-based Minton branching ratio `<= 1.10×` (`exp_off > 0`); `C1_recycled_ids >= 0.90 * C1_late`; single-thread CPU P50 latency `<= 8.0 ms/step` across ALL tracks (`--workers 3` max); `PI01` checkpoint `< 5,242,880 B` with `roundtrip_sha_exact == True` on **all `26` runs**; `untrained_random_weights_core` collapses by `>= +0.40` with `inference_calls > 0` on every track.
4. **Strict `seed 535` Stop-Gate:** Execute `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/phase_i1_contract.py --mode smoke --workers 3` on **`seed 535` ONLY**, write `reports/phase-i1-v6-smoke.json.gz` (`mtime=0`) and `reports/phase-i1-v6-smoke-runtime.json`, verify `git_at_start.dirty == false` and `git_at_end.dirty == false`, and **HALT IMMEDIATELY** for human review. **Do NOT execute confirmation seeds `741–745`.**
