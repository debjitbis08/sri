# Phase I.1 Contract — Continual Representation Expansion, Latent-State Invention & Cross-Domain Competence Acquisition

> **Status:** **Pre-Smoke Freeze Gate Locked (`2026-12-02`).** All `24/24` Dev unit tests (`tests/test_general_core_dev.py` [10/10], `tests/test_phase_h1a_adapters_and_freeze.py` [3/3], `tests/test_phase_i_core_dev.py` [11/11]) passed `100%` on Dev fixtures and Tier A curricula ONLY without reading or modifying `experiments/adapters/*` during core development.
> **Seed Policy & Strict Stop-Gate:** Dev Smoke = **`seed 530`** ONLY (`reports/phase-i1-smoke.json.gz` + `reports/phase-i1-smoke-runtime.json`). Reserved confirmation seeds **`741, 742, 743, 744, 745`** are strictly locked and **MUST NOT** be executed until `seed 530` receipts and invented vocabulary dumps (`V1`, `V2`, `V3`) are reviewed and approved.
> **Historical Freeze Integrity:** `README.md`, `src/general_core/` (`SHA-256 e3c3f115...`, `9` files), `src/trained_core/` (`SHA-256 16bc09a7...`, `7` files), all four `experiments/adapters/*` files, and all historical `docs/` / `reports/` artifacts remain strictly untouched.

---

## 1. Frozen Core & Adapter Locks

| Artifact | Path | Files / LOC | SHA-256 / Audit |
|---|---|---:|---|
| **Frozen Phase I.1 Core** | `src/phase_i_core/` | `10` `.py` files (`9,612` LOC) | `f7750550d06ee2f3e6fba96acc78e858b4315e38b1c8f25c86df488c00b6b827` |
| **Frozen Phase H-Op-v5 Core** | `src/trained_core/` | `7` `.py` files (`10,257` LOC) | `16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4` |
| **Frozen H.1a-v2 Baseline** | `src/general_core/` | `9` `.py` files | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` |
| `Alien-H1a` Adapter | `experiments/adapters/alien_h1a_adapter.py` | `79 / 120` LOC | `passed=True`, `0` AST violations |
| `BabyAI / MiniGrid` Adapter | `experiments/adapters/babyai_adapter.py` | `109 / 120` LOC | `passed=True`, `0` AST violations |
| `SymbolicAlchemy` Adapter | `experiments/adapters/symbolic_alchemy_adapter.py` | `49 / 120` LOC | `passed=True`, `0` AST violations |
| `CLUTRR` Graph Adapter | `experiments/adapters/clutrr_graph_adapter.py` | `51 / 60` LOC | `passed=True`, `0` AST violations |

Per-file `src/phase_i_core/` SHA-256 manifest:
- `__init__.py` (`71` LOC): `2068e081cb37b36cd50a199bd28e138ba17ea0ce8c1a8190cbc3f50c9203d48d`
- `agent.py` (`671` LOC): `75dd064678a258cbf71ecf3cb041121dd215b9c2bc10ff472a811c4effb6992b`
- `concept_inventor.py` (`692` LOC): `b4b28dabe59bfcae5e44dbdff39f0a6d7115c10be07c7528f265d3e095fa59f1`
- `explorer.py` (`625` LOC): `61173580a670c2b77c3cca3479521672cd261c2b5889c90663239b3afaa2dd78`
- `grounder.py` (`439` LOC): `11ad9e08d31780922c418d1f4926155705069f65b62909cfcae1d7a5722086e0`
- `latent_state_inventor.py` (`1,030` LOC): `6cba5042f5b74c990b66dfd946ac3e4dfa83156af8d966ecc16c1dd7d8cbbc71`
- `planner.py` (`1,723` LOC): `4153b02fbf56700aa3c48ae836d2159fbaa53bf80d2a49bf488e92f339fe1b85`
- `role_aligner.py` (`1,031` LOC): `cbd1824c2fc63eca93c437187b57fd0cc20205d1586424377110058342801627`
- `skill_library.py` (`507` LOC): `8fdbe9edce63fe9399b5181a38efd20a4700fdecd638fa71511596a7c364f023`
- `substrate.py` (`2,823` LOC): `416055c03e8724248d6bd2f64d0f11eefb822eb8d1fdb2355f8e25322eb8a5b8`

---

## 2. Prior Work

A full dated literature review for Phase I.1 is recorded in [`docs/prior-work.md`](prior-work.md) under **Phase I.1 (2026-12-02)** and [`docs/phase-i1-design.md`](phase-i1-design.md). Key established correspondences, theoretical predictions, known failure modes, and cheaper alternatives:

- **Composite predicate invention (`V1`, `ConceptInventor`):** Corresponds to FOIL / ILP / MDL-gated relational predicate invention (Quinlan, 1990; Muggleton, 1995; Rissanen, 1978; Evans & Grefenstette, 2018). Replaces Phase H-Op's fixed `z_ctx[0..47]` hand-engineered features with depth-2 combinators (`ComposeRel`, `WitnessAttrMatch`, `NegatedRoleNeighbor`) promoted strictly on $\Delta\text{MDL} \ge 2.5$ nats and bound zero-shot across domains via `RoleSignature`. Known failure mode: negative-only correlation clobbering on attachment-creating (`pres_change < 0`) operators—prevented by enforcing positive-witness support and protecting exact attribute bindings.
- **Hidden-state invention (`V2`, `LatentStateInventor`):** Corresponds to Predictive State Representations (Littman et al., 2001), McCallum's U-Trees (1996), and Bayes-factor POMDP state splitting (`Beta(1,1)`-Binomial $\ln \text{BF}_{10} > 3.0$). Invents binary latent variables (`SetterSplit`, `DiagnosticTestSplit`) and lifted `LatentCausalMotif`s when observable `V1` predicates cannot separate aliased failures. Cheaper established alternative included unhandicapped: `history_k_baseline` ($k=4$ raw history concatenation, `V2=False`).
- **Utility-gated declarative skills (`V3`, `SkillLibrary`):** Corresponds to macro-operator learning / EBL with Minton's PRODIGY utility guard (Minton, 1988; Konidaris et al., 2018; Silver et al., 2022). Enforces Gate-1 admission (`recurrence >= 3`, `"cf"` sandbox agreement `>= 0.85`), strict `(goal_kind, target_role_sig)` O(1) indexing (preventing Minton branching blowup on unrelated domains), and EWMA/cumulative `NetUtil = SavedExpansions - Checks` suspension.
- **Boundary-free continual stream & retention (`StreamScopeDetector` + EWC):** Corresponds to Bayesian Online Changepoint Detection (Adams & MacKay, 2007) over residual surprise plus diagonal Elastic Weight Consolidation (Kirkpatrick et al., 2017) anchored in RAM on shared basis `B`. Zero `agent.set_domain(...)` calls permitted.
- **Honest simpler learned transition baseline:** `matched_simple_transition_baseline` (`core_backend="simple_mlp"`, matched width `d=64`, identical `V1+V2+V3` + `UnifiedBeliefPlanner` + `ResidualAndRoleExplorer`) tests whether `DynamicViews3Backend` shared bilinear composition + `(cf, cb)` transpose genuinely outperforms an unstructured MLP on multi-hop compositional generalization (`CLUTRR` `k=5..6`) without handicapping the MLP.

---

## 3. Architectural Summary & Non-Negotiable Guardrails

1. **Zero `z_ctx[0..47]` & Single `UnifiedBeliefPlanner`:** `src/phase_i_core/` contains zero hand-engineered feature slots (`key_match`, `blocked_move`, `door_is_locked`, `inv_has_item`, `box_push`, etc.), zero task-family sub-planners (`plan_navigation_wavefront`, `_plan_push_cont_target`, `_plan_clear_barrier_and_reach`, `_plan_maximize_reward`), and zero `agent.set_domain(...)` calls. The only non-learned spatial primitive is exact `derived_rel_{same_coord, adj_pos, adj_neg, adj_any}` on declared `coord_fibers`.
2. **Boundary-Free Sequential Persistence (`PI01`):** One persistent `PhaseICoreAgent` runs sequentially across domains (`< 5,242,880 B` uncompressed `PI01` binary checkpoint with exact SHA-256 round-trip, `0 B` raw episode buffers or optimizer states on disk).
3. **Anti-Bypass Honesty:** `untrained_random_weights_core` (`freeze_weights=True`, `V1=V2=V3=False`) executes full neural inference (`inference_calls > 0` on every track) with zero bypass shortcuts.

---

## 4. Pre-Run Computation & Storage Specification (`docs/computation-reporting.md`)

### 4.1 Dimensions, Vocabulary Caps & Solver Bounds

- **Core backends:**
  - `views3` (`DynamicViews3Backend`): `V = 3` views (`lin_0, nl_0, lin_1`), `d = 64`, `K = 4`, `H = 32`, `F_dyn <= 48`, `delta_dim = 6`, `float32`, grouped zero-copy BLAS SGEMM inference + `(cf, cb)` algebraic transpose + RAM-only diagonal EWC anchor (`ewc_lambda = 1.5`).
  - `simple_mlp` (`SimpleMLPBackend`): matched width `d = 64`, 2-layer GELU MLPs (`sens`, `app`, `rel`, `step`), `F_dyn <= 48`, `float32`, zero shared `d x d` bilinear basis `B_h` and zero algebraic transpose.
- **Vocabulary caps:** `max_invented_predicates = 24`, `max_latent_vars = 16`, `max_skills = 16`, `max_stream_scopes = 12`.
- **Planner & sleep bounds:** `UnifiedBeliefPlanner` `WA*` (`w = 1.35`, `N_max = 384` expansions, `C_TT = 512`, `K^2` correlated tube gate, milestone-gated Gate-1 skill expansion `<= 6` milestones), two-part explorer prefix `max_prep_steps = 14`, sleep consolidation `20` AdamW steps (`lr = 0.018`), `CLUTRR` `65` AdamW steps (`lr = 0.025`).

### 4.2 Theoretical Time & Storage Complexity

| Phase | Algorithm | Time Complexity | Peak RAM Workspace |
|---|---|---|---|
| **Construction** | Seeded init (`views3` or `simple_mlp` + `Pooler`/`DeltaHead`/`SnapHead`/`DAVI`) | $O(V H d^2)$ (`views3`) / $O(d^2)$ (`mlp`) | `< 2.0 MiB` |
| **Online Step (`observe`)** | Incremental `coord_fibers` $O(|\text{moved}|\cdot N)$ + active predicates $O(|\mathcal{V}_{\text{pred}}| N)$ + `V2` Bayes filter $O(|\mathcal{V}_{\text{lat}}|)$ + fast SGD | $O(V K H d^2 + |\mathcal{V}_{\text{pred}}| N)$ | `< 0.8 MiB` |
| **Sleep Consolidation (`V1+V2+V3`)** | `20` AdamW replay steps + conditional `V1` depth-2 combinator MDL scan + conditional `V2` trajectory BF scan + `V3` Gate-1 `"cf"` sandbox | $O(S V U K H d^2 + |\mathcal{R}|^2 |W| + |\tau| |\mathcal{O}|)$ | `~6.0 MiB` transient |
| **Inference (`select_action`)** | Goal-indexed `WA*` (`<= 384` nodes) + grouped zero-copy SGEMM / batched MLP scoring | $O(N_{\text{exp}} + U_{\text{uniq}} V K d^2)$ | `< 0.6 MiB` |

### 4.3 Persistent vs. Ephemeral Byte Budget & Amortization Accounting

Measured on fresh `PhaseICoreAgent` uncompressed `PI01` binary checkpoints (`float32`, cap `< 5,242,880 B` = `5 MiB`):

| Component | `continual_full` (`views3`) | `matched_simple_transition_baseline` (`simple_mlp`) |
|---|---:|---:|
| Fresh uncompressed `PI01` checkpoint | **`1,785,353 B` (`1.7026 MiB`)** | **`374,452 B` (`0.3571 MiB`)** |
| Active stream metadata (`<= 96` slots, `<= 12` scopes, `<= 24` V1, `<= 16` V2, `<= 16` V3) | `<= 350 KB` | `<= 120 KB` |
| Expected post-stream total (`< 5,242,880 B` cap) | **`<= 2.25 MiB`** | **`<= 0.55 MiB`** |
| Raw episode replay buffers / EWC Fisher / AdamW optimizer state on disk | **`0 B`** (ephemeral RAM only) | **`0 B`** (ephemeral RAM only) |

**Mandatory Two-Way Cost Reporting (`reports/phase-i1-*-runtime.json`):**
1. **Marginal Target Cost:** Episodes, environment steps, planner expansions, and wall/CPU seconds spent on $D_{\text{target}}$.
2. **Curriculum-Amortized Cost:**
   $$\text{total\_cost}(Q) = \text{source\_curriculum\_cost} + \text{sleep\_invention\_cost} + Q \cdot \text{marginal\_target\_cost}, \quad Q \in \{1, 3, 5\}.$$
   Dev/smoke tuning costs are tracked separately and never omitted.

---

## 5. Experimental Arms & Evaluation Suite

### 5.1 Eight Mandatory Arms (§3.1)

1. `continual_full` (`views3` + `V1` + `V2` + `V3`)
2. `continual_weights_only_no_vocab` (`views3`, `V1=V2=V3=False`)
3. `incompatible_curriculum_control` (`D_perp_1..k -> D_target`, matched episode & step counts)
4. `cold_start_full` (`Scratch -> D_target`, `views3` + `V1` + `V2` + `V3`)
5. `no_latent_var_invention` (`continual` with `V2=False`)
6. `matched_simple_transition_baseline` (`continual` with `core_backend="simple_mlp"` + `V1` + `V2` + `V3`)
7. `history_k_baseline` (`continual` with `enable_history_k=True`, `k=4`, `V2=False`)
8. `untrained_random_weights_core` (`freeze_weights=True`, `V1=V2=V3=False`, full inference `inference_calls > 0`)

### 5.2 Tier A — Controlled Cross-Domain Curricula (`experiments/phase_i_curricula.py`)

- **Curriculum `C1`:** `D1_GraphCatalyst` (`10` eps) $\to$ `D2_HiddenBeacon` (`10` eps) $\to$ `D3_OrientedCorridor` (`10` eps) $\to$ **`VaultHeistWorld`** (`16` eps, max `50` steps, masked master power switch).
- **Curriculum `C2`:** `D1_AntipodalSlider` (`10` eps) $\to$ `D2_DiagnosticStone` (`10` eps) $\to$ **`MagneticCratePushWorld`** (`16` eps, max `55` steps, 2 crates with balanced 50% masked magnetism per crate).
- **Controls:** `C1_incompat` (`30` eps `CyclicPaintWorld` $\to$ `VaultHeistWorld`), `C2_incompat` (`20` eps `CyclicPaintWorld` $\to$ `MagneticCratePushWorld`), and `C1_recycled_ids` (unannounced raw ID reuse in `{0..7}` across all `C1` stages).

### 5.3 Tier B — Continual External Benchmark Stream & Retention Audit (`experiments/phase_i1_contract.py`)

One persistent `PhaseICoreAgent` runs sequentially across untouched `< 120` LOC AST-audited adapters (`HiddenLockWrapper` wraps `RelState` inside `phase_i1_contract.py` to alias MiniGrid door `locked=2` $\to$ `closed=1` without editing `experiments/adapters/*`):

1. **`Stage B1` — `CLUTRR`:** `train k=2,3` (up to `500` each) $\to$ `eval k=3..6` (`200` stratified stories).
2. **`Stage B2` — `Alien-AlchemyCraft`:** `10` eps (max `30` steps).
3. **`Stage B3` — `MiniGrid-Unlock`:** `10` eps (max `60` steps).
4. **`Stage B4` — `Alien-BoxPush`:** `10` eps (max `40` steps).
5. **`Stage B5` — Held-Out External Targets (vs. `cold_start_full` & controls):**
   - `Target B5a`: Clean `MiniGrid-DoorKey-5x5` (`12` eps, max `60` steps).
   - `Target B5b`: `HiddenLock-DoorKey-5x5` (`12` eps, max `60` steps, door `locked` aliased to `closed`).
   - `Target B5c`: `BabyAI-PickupLoc` (`16` eps, max `60` steps).
   - `Target B5d`: Official `SymbolicAlchemy` (`6` eps $\times$ `10` trials, eval on eps `3–6`).
6. **`Stage B6` — Post-Stream Frozen Backward Retention Audit:**
   - Freeze weights & vocabulary (`set_frozen(True)`) after `Stage B5`, verify `< 5 MiB` `PI01` checkpoint & exact round-trip SHA-256, and re-evaluate held-out `CLUTRR` (`200` stories), `AlchemyCraft` (`4` eps), `Unlock` (`4` eps), and `BoxPush` (`4` eps), reporting `retention_ratio = post_stream_score / stage_end_score`.

---

## 6. Pre-Committed Pass Bars & Strict `seed 530` Stop-Gate

1. **Tier A Cross-Domain Competence Acquisition & Hidden-State Invention (`C1` & `C2`):**
   - `continual_full` beats `cold_start_full`, `continual_weights_only_no_vocab`, **and** `incompatible_curriculum_control` on early-episode AULC (`Episodes 1–6`) by **`>= +0.25`** on both `C1` and `C2`;
   - `continual_full` reduces `steps_to_first_solve` on $D_{\text{target}}$ by **`>= 2.0×`** relative to `cold_start_full` and `incompatible_curriculum_control`;
   - Late solve rate (`Episodes 9–16`) on `VaultHeistWorld` and `MagneticCratePushWorld` reaches **`>= 0.75`**, whereas `no_latent_var_invention` (`V2=False`) scores **`<= 0.35`**.
2. **Tier B Continual External Stream, Honest `Views3` vs. `SimpleMLP` Split & Backward Retention:**
   - `CLUTRR` unseen `k=3..6` **`>= 0.85`** AND `views3` beats `simple_mlp` on `k=5..6` compositional accuracy;
   - `DoorKey-5x5` and `HiddenLock-DoorKey-5x5` early acquisition (`Episodes 1–4`) beats `cold_start_full` by **`>= +0.20`**, with late solve **`>= 0.70`** (`AlchemyCraft >= 0.70`, `Unlock >= 0.70`, `BoxPush >= 0.60`, `PickupLoc >= 0.60`, `SymbolicAlchemy >= 165.0`);
   - `Stage B6` frozen post-stream retention **`>= 0.90`** across `CLUTRR`, `AlchemyCraft`, `Unlock`, and `BoxPush`.
3. **Anti-Minton, Stream-Shift Invariance, Latency, Footprint & Anti-Bypass:**
   - Unrelated-domain Minton branching ratio **`<= 1.10×`**;
   - `C1_recycled_ids` retains **`>= 90%`** of disjoint-ID `C1` target late solve rate;
   - Uncontended single-thread CPU P50 `select_action` latency **`<= 8.0 ms/step`** across all tracks (`--workers 3` max);
   - Post-stream uncompressed `PI01` checkpoint **`< 5,242,880 B`** with `roundtrip_sha_exact == True` for both `views3` and `simple_mlp`;
   - `untrained_random_weights_core` collapses by **`>= +0.40`** with `inference_calls > 0` on every track.
4. **Strict `seed 530` Stop-Gate:**
   - Execute `--mode smoke --workers 3` on **`seed 530` ONLY**, write `reports/phase-i1-smoke.json.gz` (`mtime=0`) and `reports/phase-i1-smoke-runtime.json`, verify `git_at_start.dirty == false` and `git_at_end.dirty == false`, and **HALT IMMEDIATELY** for human review of all §5 pass bars and full `V1`/`V2`/`V3` invented vocabulary dumps. **Do NOT touch reserved confirmation seeds `741–745`.**
