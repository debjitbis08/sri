# Phase K Program — Vertical-Cut Developmental Architecture (`K.1`–`K.4`, `src/phase_k_core/`)

> **Status:** Program architecture & `Cut 1 (K.1)` execution specification (`2026-12-03`), following the closure of `Phase J` in [phase-j-boundary-checkpoint.md](phase-j-boundary-checkpoint.md).
> **Governing Rules:** [language-independent-architecture.md](language-independent-architecture.md), [computation-reporting.md](computation-reporting.md), [literature-review.md](literature-review.md), and [prior-work.md](prior-work.md).
> **Historical Freeze Integrity:** `README.md`, `experiments/adapters/*`, `reports/phase-*`, `src/general_core/`, `src/trained_core/` (`736–740` unburned), `src/phase_i_core/` (`741–745` unburned), `src/phase_i2_core/` (`746–750` unburned), and `src/phase_j_core/` (`SHA-256 1ce694ec036d4982c324eda5ac06468082a8e095c347e71ade8f2f0def5c6b6a`, `756–760` unburned) are **permanently frozen and read-only**.

---

## 1. Why Vertical Cuts Instead of a Horizontal Waterfall

`Phase J` proved that a small (`~2.5k` LOC), strictly numerical relational-matrix core with raw binary persistence (`PI03 < 4.5 MB`, `max |Δθ| = 0.0` mid-stream resume) works cleanly, beats a matched continual MLP on multi-hop relational composition (`CLUTRR` `k=5,6`: `0.95` vs. `0.90`), and abstains on confounded setters (`C_confounded`). However, testing a partial architecture against a `46`-job monolithic suite (`998 s` wall) exposed four missing links ([phase-j-boundary-checkpoint.md](phase-j-boundary-checkpoint.md)):
1. Blind uniform-cost search ($h = 0$) calling `500`-node BFS per macro expansion (`821 ms` P50 on `C3`);
2. Omitted cross-scope analogical operator alignment (`0.00` early-episode transfer gain);
3. Missing numeric/order belief (`SymbolicAlchemy`) and prompt-to-goal binding (`PickupLoc`);
4. Overwritten EWC anchors + global calibration drift + frozen runtime plan blindness (`B6` retention collapse).

Rather than building *all* basic skills first, *all* analogy second, and *all* experience-override third (a horizontal waterfall that risks discovering representation mismatches late), **Phase K is organized as progressive Vertical Cuts**. Every cut $K.i$ is a complete end-to-end developmental loop:

$$\text{Cut } K.i \;=\; \underbrace{\text{(1) Teach & Anchor Skill } S_i}_{\text{canonical operators + fast } h_i} \;\longrightarrow\; \underbrace{\text{(2) Analogical Projection } A_i}_{\text{few-probe opaque-domain alignment}} \;\longrightarrow\; \underbrace{\text{(3) Experience Override } O_i}_{\text{1–2 surprise local override}} \;\longrightarrow\; \underbrace{\text{(4) Cumulative Retention } R_{\le i}}_{\text{frozen base } \ge 0.95,\text{ live runtime}}.$$

Each vertical cut runs on fast, dedicated diagnostic worlds (`<= 120 s` smoke wall, `<= 2.0 ms` P50 step latency) plus cumulative retention of all earlier cuts. Only after all three capability cuts (`K.1`–`K.3`) pass does `K.4` run the full legacy `Tier A + Tier B` regression suite.

### Seed Block Allocation (`761–831`)

| Stage | Vertical Slice | Dev Seeds | Smoke Seed | Confirmation Seeds (Human Gate) | Status |
|---|---|---|---|---|---|
| **`K.1` (v1)** | **Spatial Prototype (`src/phase_k_core/`)** | `761–764` | `765` (`6/10` hold) | `766–770` (unburned, closed) | Closed diagnostic prototype ([phase-k1-smoke-results.md](phase-k1-smoke-results.md)) |
| **`K.1-v2`** | **Domain-General Spatial & Group Slice (`src/phase_k_v2_core/`)** | `771–774` | `775` (`7/10` hold) | `776–780` (unburned, closed) | Closed domain-general spatial cut ([phase-k1-v2-smoke-results.md](phase-k1-v2-smoke-results.md)) |
| **`K.2`** | **Numeric, Strict Order & Value (`src/phase_k2_core/`)** (`+1/-1/+2` Hamiltonian chains vs. posets, protected reward prior $\to$ held-out-length analogy $\to$ wrap/cliff/cube-polarity overrides) | `781–784` | `785` (`5/10` amended, `4/10` orig hold) | `786–790` (unburned, closed) | Closed order & value cut ([phase-k2-smoke-results.md](phase-k2-smoke-results.md)) |
| **`K.3`** | **Relational Binding, Prompt Grounding & Causal Gating (`src/phase_k3_core/`)** (`K.2` gauge fix + possession, cross-situational prompts, `V1`/`V2`, `HER` slice $\to$ `ULTRA` analogy $\to$ coupled side-effect overrides & `C_confounded` abstention) | `791–794` | **`795`** | `796–800` (`PHASE_K3_CONFIRM_APPROVED=1`) | Closed at smoke 2/10 ([results](phase-k3-smoke-results.md)); 796–800 unburned |
| **`K-Dyna`** | **Table-Free Neural-Relational Dyna-2 & Entity Analogy (`src/phase_kdyna_core/`)** (sibling block before `K.4`) | `811–814` | `815` (unburned) | `816–820` (unburned) | Closed at pre-smoke dev hold ([closure](phase-kdyna-closure.md)); entity analogy carried forward to `K.4` |
| **`K.4`** | **Unified Integration & Legacy `Tier A/B` Suite** | `801–804` | `805` | `806–810` (`PHASE_K4_CONFIRM_APPROVED=1`) | Step (a) + K.5 closed on `5253f69` ([K.5 closure](phase-k5-closure.md)) |
| **`K.6`** | **Cross-World Counting & Compositional Transfer (`src/phase_k6_core/`)** (gate seed `821`; World A abstract tally $\to$ World B1 aliased map following & World B2 replenished opaque box) | `822–825` | `826` (passed once) | `827–831` (unburned) | Closed after smoke ([K.6 closure](phase-k6-closure.md)) |
| **`K.7`** | **Grounded Language Structure (`src/phase_k7_core/`)** (gate seed `832`; L1 actions/counts/sequence + frozen K.6 counter, L2 true negation/roles/L1$\times$L2 recombination, L3a shared-lexicon grammar flip, L3b counterbalanced fast-mapping) | `833–836` | `837` (unburned) | `838–842` (unburned) | Dev validated `5/5` ([dev results](phase-k7-development-validation-results.md)); awaiting smoke approval |

---

## 2. Shared Multi-Cut Numerical Architecture (`src/phase_k_v2_core/` $\to$ `src/phase_k2_core/`)

Each cut after a frozen checkpoint seeds the next versioned core package (`src/phase_k2_core/` for `K.2`, preserving `src/phase_k_core/` frozen at `e7f2b610…` and `src/phase_k_v2_core/` frozen at `6232f6a2…`) obeying **all four invariants** of [language-independent-architecture.md](language-independent-architecture.md) (fixed-rank `float32`/`float64`/`int64`/`int16`/`uint8` arrays, zero semantic string literals or string-keyed dicts outside a `<= 120`-LOC perimeter `interface.py`, shared relational-matrix coordinates $\{B_h\}$, and raw binary persistence `PI05 < 5.00 MiB` audited by `verify_language_independence` + mechanical anti-shortcut gates).

### 2.1 Four Architectural Pillars Shared Across `K.1`–`K.3`

1. **Pillar 1 — Protected Canonical Bank + Precision-Consolidated Continual Core (`relcore.py`):**
   - Retains `CalibratedRelMatrixCore` ($M_{s,k} = \sum_h [c_{f,skh}(g) B_h + c_{b,skh}(g) B_h^\top]$, $d = 32, H = 8, K = 2$) alongside parameter-matched `fair_adapted_mlp_numeric` (`±5%`).
   - **Fixes `Phase J` anchor overwrite ([prior-work.md](prior-work.md), Schwarz et al. 2018 Eq. 6 completed-square multi-penalty consolidation; cf. Huszár 2018 re-centered alternative):** At scope consolidation, update diagonal precision $F_{\text{tot}} \leftarrow F_{\text{tot}} + F_{\text{scope}}$ and precision-weighted anchor mean:
     $$\theta^*_{\text{tot}} \leftarrow \frac{F_{\text{tot}} \odot \theta^*_{\text{tot}} + F_{\text{scope}} \odot \theta_{\text{cur}}}{\max(F_{\text{tot}} + F_{\text{scope}},\, 10^{-8})},$$
     paired with **per-scope temperature & Laplace arrays** (`temp[scope]`, never global `temp[0]`) and **stratified cross-scope replay** (`>= 2` retained samples per active slot from every prior scope during consolidation).
   - **Canonical Schema Snapshots:** When a foundational skill stage (`S1` in `K.1`, `K.2`, `K.3`) completes, export its operator-signature tensor $(\sigma^{\text{canon}}, \mathcal{J}^{\text{canon}})$ and canonical transition/heuristic descriptors into a read-only numeric table (`canon_bank`, `<= 64 KB` in `PI04`).
   - **Strict Separation of `weights_frozen` vs. Runtime Working State:** When `weights_frozen == 1` (e.g., `S4` retention or zero-training probes), parameter updates, slot creation, and `canon_bank` writes are disabled, **but live episode state** (`ep_plan_valid`, `ep_pose_graph`, `ep_override_table`, `ep_sweep_values`) **always updates from observed transitions**.

2. **Pillar 2 — Label-Free Operator-Graph Analogy (`align.py`):**
   - Each scope accumulates a numerical **unary operator signature** $\sigma_a \in \mathbb{R}^{12}$ (arity, focal/partner support, empirical reversibility $\Pr(\exists b: \Delta_b = -\Delta_a)$, idempotence, discrete/ego cycle order $m \in \{1..6\}$, displacement norm stability, bilinear operator norms) and a **6-channel pairwise operator-interaction tensor** $\mathcal{J}_{ab} \in \mathbb{R}^6$:
     - Channel 0: Commutation $\Pr(g_a g_b = g_b g_a)$;
     - Channel 1: Inverse pairing $\Pr(g_b g_a = I)$;
     - Channel 2: Conjugation coupling $\max_c \Pr(g_a g_b g_a^{-1} = g_c)$;
     - Channels 3–5: Composition containment / `ULTRA` head-tail incidences (`ht, hh, tt`).
   - Continuous doubly-stochastic Frank–Wolfe / Sinkhorn matching (`<= 15` steps, $O(A^3)$ for $A \le 16$, `< 0.05 ms`; Vogelstein et al. 2015) maps $(\sigma^{\text{new}}, \mathcal{J}^{\text{new}})$ onto `canon_bank` schemas, using active disambiguation probes (`<= 4` steps) to break symmetry orbits (such as the $|D_4| = 8$ dihedral gauge of $C_4 \ltimes \mathbb{Z}^2$).

3. **Pillar 3 — Base Prior + High-Precision Scoped Residual Override (`override.py`):**
   - Effective transition and cost predictions blend the Stage-2 aligned canonical prior with a bounded **locus-indexed empirical override table** (`OVR_CAP = 1024`, flat `int64`/`float32` open-addressed hash table):
     $$w_{\text{prior}}(\ell) = \exp(-\alpha \, S_\ell) \cdot \frac{\tau_0}{\tau_0 + n_\ell}, \qquad \alpha = 2.0,\; \tau_0 = 1.0,$$
     where $\ell$ hashes the local exposure context (e.g., `(scope, cell_or_proto, act, ego)`), $n_\ell$ is local empirical count, and $S_\ell$ is cumulative transition/reward surprise at $\ell$.
   - At $n_\ell = 0, S_\ell = 0$, $w_{\text{prior}} = 1.0$ (instant zero-shot analogical execution). On **a single deterministic contradiction** ($S_\ell \ge 1$), $w_{\text{prior}}(\ell) \le 0.5 e^{-2} \approx 0.068$, immediately handing control at locus $\ell$ to the realized empirical transition $(\hat{s}'_\ell, \hat{r}_\ell)$ without altering the canonical skill or unviolated loci!

4. **Pillar 4 — Incremental Informed Search + Bounded Prioritized Backward Sweeping (`planner.py`):**
   - Replaces `Phase J`'s per-node `nav_reach` BFS and $h = 0$ UCS with:
     1. **Incremental Transition Graph:** Cached per-episode graph updated in $O(\text{deg})$ only when local occupancy or `override.py` changes at a cell/context;
     2. **Shortcut-Aware Composite Heuristic + Residual Value Table (`D* Lite` / `Prioritized Sweeping`):**
        $$h_{\text{eff}}(s, g) = \min\Bigl(h_{\text{canon}}(s, g),\; \min_{j \in \mathcal{O}_{\text{nonlocal}}} \bigl[h_{\text{canon}}(s, u_j) + c_j + \hat{d}(v_j, g)\bigr]\Bigr) + V_{\text{res}}(s, g),$$
        where $V_{\text{res}}$ is updated online by at most $B_{\text{sweep}} = 16$ prioritized backward Bellman/cost backups per environment step (`< 0.15 ms`), propagating both dead-end/slide penalties and non-Euclidean portal shortcuts backward along `LCB >= P_EXEC` or empirically verified predecessor edges.

---

### 2.2 Overview of Subsequent Vertical Cuts (`K.2` & `K.3`)

- **Vertical Cut 2 (`K.2` — Numeric, Strict Order & Value Slice, Seeds `781–790`; [phase-k2-spec.md](phase-k2-spec.md)):**
  - *(1) Basic Skill:* Induce total-order Hamiltonian chains ($n_{\text{fix}} = 1, |\operatorname{Im}(T_{a^*})| = M - 1$, distinguishing branching posets) and length-parametric rank steps $\delta_a \in \{+1, -1, +2, 0\}$ (`N1a`), plus explicit 3D `cv` stone-value regression (`N1b`); plan finite-horizon undiscounted return over policy-independent ridge reward priors (compared directly against `tabular_payout_only_ablation`, `off_policy_lstd_continuation_baseline`, and `symbolic_tabular_planner_baseline`).
  - *(2) Analogy:* Identify rank-shift operators locally on unseen opaque ladders across **held-out sizes $M_2 \in \{7, 10, 13, 16\}$** (`N2`), maintaining shift-interval uncertainty on visited states and ungrounded status on unvisited opaque IDs until clamped or visited.
  - *(3) Experience Override + `K.1-v2–K.2` Retention:* Override modular wrap-around (`N3a`), non-monotone toxicity cliffs (`N3b`, routing contradictions to `R_VALUE` with zero drift on frozen `canon_bank` safe-tier payouts), and 4-trial `SymbolicAlchemy`-class cube polarity permutations (`N3c`, preserving clamped no-op ambiguity and strict `begin_episode()` memory boundaries), verified by single-factor ablations and cumulative frozen retention (`N4`).

- **Vertical Cut 3 (`K.3` — Relational Binding, Containment & Causal Gating Slice, Seeds `791–800`; [phase-k3-spec.md](phase-k3-spec.md)):**
  - *(1) Basic Skill:* Teach functional possession (`acquire/drop`), relational prompt-to-goal binding (`o.prompt` $\to$ target entity/attribute descriptors, solving `PickupLoc`-class grounding), `V1`/`V2` causal precondition gating, and online hindsight `backward_slice` on salient non-locomotion primary deltas even when `ep_solved == 0` (`OP_SET` strictly gated on `IDENTIFIED`).
  - *(2) Analogy:* Full 6-channel operator-incidence + entity-role response norms (`‖M_s E‖`) aligning multi-entity key/catalyst/container schemas across opaque vocabularies (`C1`/`C2`-class early-episode transfer).
  - *(3) Experience Override + `K.1–K.3` Retention:* Override sabotaged side-effects (`C3`-class) and abstain on confounded decoys (`C_confounded`) within $1\text{–}2$ surprises via locus skill suspension + informed multi-step replanning (`<= 4 ms` P50), preserving `>= 0.95` frozen retention across `K.1-v2`, `K.2`, and `K.3` before `K.4` (`801–810`) runs the legacy `Tier A + Tier B` suite.

---

## 3. Complete Execution Specification for Vertical Cut 1 (`K.1` — Spatial & Group Geometry)

An execution agent assigned to `K.1` must execute the steps below in order, adhering strictly to all repository rules.

### 3.1 Pre-Contract Literature & Cost-Logging Gate (Before Freezing `docs/phase-k1-contract.md`)

1. **Primary-source verification ([literature-review.md](literature-review.md)):** Before freezing `docs/phase-k1-contract.md`, open and verify the primary equations/assumptions of the core `K.1` references recorded in [prior-work.md](prior-work.md) (Huszár 2018 `arXiv:1712.03847`; Schwarz et al. 2018 `arXiv:1805.06370`; Vogelstein et al. 2015 `arXiv:1112.5507`; Korf 1990 `LRTA*`; Koenig & Likhachev 2002 `D* Lite`; Moore & Atkeson 1993 *Prioritized Sweeping*; Hansen et al. 2018 `arXiv:1810.08163`), upgrading `[search summary]` tags in `docs/prior-work.md` to `[read: §§...]` where verified.
2. **Mandatory Automated Dev-Cost Ledger ([computation-reporting.md](computation-reporting.md)):**
   - **Before running any dev tuning**, implement a lightweight wrapper in `experiments/k1_cost_ledger.py` that appends every dev/test run's `(timestamp, git_rev, command, seeds, wall_s, user_sys_cpu_s, max_rss_kib, status)` to gitignored `runs/phase_k1_dev/dev_ledger.jsonl`.
   - When freezing `docs/phase-k1-contract.md`, aggregate `runs/phase_k1_dev/dev_ledger.jsonl` so total pre-freeze selection/tuning wall time, CPU seconds, and run count are **exact measured numbers** (eliminating `"unmeasured"` tuning costs).

### 3.2 Dedicated `K.1` Benchmark Stream (`experiments/phase_k1_worlds.py`)

Design four clean, deterministic, opaque-ID spatial stages (`S1 -> S2 -> S3 -> S4`) exposed through the exact numeric perimeter format `(ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags)` so zero environment labels leak into `src/phase_k_core/`:

1. **`S1_spatial_teach` (Foundational Skill Acquisition — `10` episodes, `7x7`–`9x9`):**
   - Oriented 2D navigation (`turn_left`, `turn_right`, `forward`, `backward` or `sidestep`, plus `noop`/interact; action IDs and 4 orientation attribute codes randomly permuted per seed) with walls and 1 movable obstacle (`push` on contact).
   - Completion snapshots the learned $C_4 \ltimes \mathbb{Z}^2$ kinematic/contact schema into `canon_bank[0]` and consolidates precision-weighted EWC anchors.

2. **`S2_opaque_analogy` (Cross-Domain Spatial Analogy — `12` episodes, `9x9`–`11x11` multi-room maze):**
   - Disjoint schema (`new` attribute IDs, freshly permuted action IDs, extra distractor static attributes so entity feature hashes differ from `S1`, multi-room corridors requiring `14–24` optimal steps).
   - **Two evaluation modes:**
     - `S2_online`: Measures **early-episode (`eps 1–4`) solve rate & steps-to-goal** after aligning the $C_4 \ltimes \mathbb{Z}^2$ structure in $\le 4$ active probes (`k1_relmatrix_full` vs. `cold_start_k1` and `no_analogy_ablation`).
     - `S2_zero_train_probe`: Runs `S2` with `weights_frozen = 1` (zero gradient steps in `S2`!), testing pure non-parametric operator-graph alignment + informed heuristic planning (`zero_train_analogy_probe` vs. `untrained_random_weights_core`).

3. **`S3_deceptive_override` (Experience Overriding Spatial Bias — `3` sub-worlds $\times$ `12` episodes, `9x9`–`11x11`):**
   - Each sub-world shares $85\text{–}90\%$ of `S1/S2`'s Euclidean $C_4 \ltimes \mathbb{Z}^2$ dynamics (so Stage-2 analogy fires strongly and guides initial approach), **paired with a structured local violation that traps rigid Euclidean priors**:
     - **`S3a_ice_corridor` (Multi-cell momentum override):** Stepping onto icy cells slides the focal entity along its movement vector until hitting a rough cell or wall; naive $+1$ Euclidean steps overshoot the doorway into a dead-end trap unless experience overrides the cell-class/locus delta within `1–2` slides.
     - **`S3b_nonlocal_portal` (Heuristic admissibility override):** A solid wall bisects the room; a pair of wormhole pads teleports `(x_in, y_in) -> (x_out, y_out)` across the wall, located *away* from the Euclidean greedy corner. Tests whether `override.py` + `planner.py` override the inadmissible Manhattan heuristic $h_0$ to route backward into `(x_in, y_in)` after `1` discovery.
     - **`S3c_chirality_zone` (Local group-action override):** Inside a sub-region (indicated by a cell attribute/prototype), `turn_left` and `turn_right` reverse chirality (`+90° <-> -90°`), trapping any agent that applies global scope kinematics without locus-conditioned residual override.

4. **`S4_frozen_retention` (Zero-Forgetting + Live Runtime Verification — `8` episodes each on `S1` & `S2`):**
   - Evaluates the post-`S3` agent on fresh unseen layouts of `S1_spatial_teach` (including movable crate obstacles) and `S2_opaque_analogy` with `weights_frozen = 1` (and `ep_override_table` cleared at episode reset, testing retained base skills + live runtime replanning).

### 3.3 Mandatory Arms & Orthogonal Controls (`experiments/phase_k1_contract.py`)

Keep total job count compact (`<= 14` jobs/seed, target smoke wall **`<= 120 s`** on `10–11` CPU workers):
1. **`k1_relmatrix_full`:** Full `src/phase_k_core/` (`CalibratedRelMatrixCore` + precision-weighted EWC + operator-graph analogy + scoped residual override + shortcut-aware prioritized backward sweep).
2. **`fair_adapted_mlp_numeric`:** Replaces only `CalibratedRelMatrixCore` with the matched continual MLP inside the identical `K.1` alignment, override, planner, and `PI04` engine.
3. **`cold_start_k1`:** Runs `S2` and `S3a/b/c` from scratch without `S1` training (isolates forward transfer gain in `S2` early and `S3` early).
4. **`no_analogy_ablation`:** Trained on `S1`, but disables `align.py` (`Layer 2`) in `S2`/`S3` (isolates whether operator alignment—not merely shared weights—drives `S2` early transfer).
5. **`zero_train_analogy_probe`:** Trained on `S1`, then runs `S2` with `weights_frozen = 1` (proves online unknown-domain execution *without neural training* in the target domain).
6. **`rigid_analogy_no_override`:** Keeps `S1` prior + `Layer 2` analogy, disables `override.py` + `V_res` (`w_prior == 1.0` everywhere; proves `S3a/b/c` genuinely require overriding earlier spatial biases).
7. **`no_backward_sweep_ablation`:** Keeps local transition overrides in `override.py`, sets `B_sweep = 0` and disables non-local shortcut heuristic term (isolates `Layer 4` backward value/shortcut propagation, especially on `S3b_nonlocal_portal`).
8. **`tabular_lrta_star_baseline`:** Classical Korf (1990) `LRTA*` baseline over `(cell, ego)` keys using empirical kinematics + local heuristic bumps (cheaper classical baseline per [literature-review.md](literature-review.md)).
9. **`destructive_global_update_ablation`:** Disables `override.py` and instead adapts to `S3` by unanchored global parameter/kinematic overwrites (isolates necessity of non-destructive scoped residuals on `S4` retention).
10. **`naive_ewc_overwrite_control`:** Reproduces `Phase J`'s `anchor = theta` overwrite without cross-scope replay (verifies `S4` detects anchor drift).
11. **`untrained_random_weights_core`:** `weights_frozen = 1` from random init, `canon_bank` empty (verifies non-triviality and `inference_calls > 0`).

### 3.4 Pre-Committed Pass-Bar Structure for `docs/phase-k1-contract.md`

1. **`B1` (`S1` Foundational Competence):** `k1_relmatrix_full` late solve `>= 0.95` on `S1_spatial_teach` (`untrained <= 0.20`).
2. **`B2` (`S2` Analogical Early Transfer):** On `S2_opaque_analogy`, `k1_relmatrix_full` early solve (`eps 1–4`) beats **both** `cold_start_k1` and `no_analogy_ablation` by `>= 0.30` (or hits `>= 0.90` early solve with `<= 0.60×` early steps-to-goal), with late solve `>= 0.95`.
3. **`B3` (`S2` Zero-Training Execution):** `zero_train_analogy_probe` (`weights_frozen = 1` throughout `S2`) achieves `>= 0.85` late solve on `S2_opaque_analogy` (`vs. untrained <= 0.15`).
4. **`B4` (`S3` Override Over Rigid Bias):** Across `S3a_ice_corridor`, `S3b_nonlocal_portal`, and `S3c_chirality_zone`, `k1_relmatrix_full` achieves `>= 0.85` late solve on **each** sub-world, beating `rigid_analogy_no_override` (`<= 0.35`) by `>= 0.50` on every sub-world.
5. **`B5` (`S3` Analogy + Override Synergy vs. Cold Start & `LRTA*`):** Mean total steps-to-solve across `S3a/b/c` (`eps 1–6`) for `k1_relmatrix_full` is strictly lower (`<= 0.75×`) than **both** `cold_start_k1` and `tabular_lrta_star_baseline`, and `k1_relmatrix_full` beats `no_backward_sweep_ablation` on `S3b_nonlocal_portal` by `>= 0.35` solve rate (or `<= 0.65×` steps).
6. **`B6` (`S4` Cumulative Retention):** Post-`S3` frozen retention on `S1` (with movable obstacles) and `S2` holds **`>= 0.95`** on both (`vs. destructive_global_update_ablation` degradation).
7. **`B7` (Fair MLP Parity):** `fair_adapted_mlp_numeric` minus `k1_relmatrix_full` late solve `<= 0.10` across `S1, S2, S3a/b/c` (plus multi-hop group-composition probe `k=4..6` where `relmatrix >= mlp`).
8. **`B8` (Fast Online Latency):** Single-thread CPU P50 step latency **`<= 2.0 ms`** and P95 **`<= 6.0 ms`** across **every** `K.1` track, and whole-smoke wall time **`<= 180 s`**.
9. **`B9` (`PI04` Budget & Mid-Stream Resume Equivalence):** Raw binary `PI04 < 5.00 MiB`, exact SHA-256 round-trip on all runs, and mid-`S3` save/reload continued-learning equivalence `max |Δθ| == 0.0` with identical final state SHA-256.
10. **`B10` (Language-Independence & Historical Freeze Locks):** `verify_language_independence` passes with `0` violations on `src/phase_k_core/`, all historical core SHA-256 locks hold, and `untrained_random_weights_core` records `inference_calls > 0` on all stages.

### 3.5 Agent Execution Checklist for `K.1`

1. Create `experiments/k1_cost_ledger.py` first and wrap all dev commands so every tuning run on `DEV_SEEDS = (761, 762, 763, 764)` is logged automatically to `runs/phase_k1_dev/dev_ledger.jsonl` (gitignored).
2. Implement `src/phase_k_core/` (`state.py`, `effects.py`, `relcore.py`, `align.py`, `override.py`, `planner.py`, `persist.py`, `interface.py`, `api.py`), `experiments/phase_k1_worlds.py`, and unit tests `tests/test_phase_k1_dev.py` verifying:
   - $C_4 \ltimes \mathbb{Z}^2$ conjugation alignment + $D_4$ gauge breaking in `<= 4` probes;
   - Single-surprise locus decay $w_{\text{prior}} < 0.10$ on ice, portal, and chirality reversal without mutating `canon_bank[0]`;
   - Portal landmark + prioritized backward sweep overriding Manhattan heuristic inadmissibility;
   - Precision-weighted EWC anchor consolidation + live runtime replanning when `weights_frozen == 1`;
   - `verify_language_independence` (`0` violations) and `PI04` mid-stream `max |Δθ| == 0.0`;
   - P50 step latency `<= 2.0 ms` on dev seeds `761–764` (test across **all 4** dev seeds `761–764`, never just 1–2 seeds, to prevent dev-seed overfitting).
3. Complete full-paper literature checks in [prior-work.md](prior-work.md), summarize exact measured dev tuning costs from `dev_ledger.jsonl`, record theoretical FLOP/MAC and byte complexities, and freeze `FROZEN_PHASE_K1_CORE_SHA256` in `docs/phase-k1-contract.md` + `experiments/phase_k1_contract.py` on a **clean git commit** (`git status` clean before smoke!).
4. Run **Smoke ONLY on `seed 765`**:
   ```bash
   .venv/bin/python experiments/phase_k1_contract.py --mode smoke --workers 11
   ```
   producing deterministic `reports/phase-k1-smoke.json.gz` (`mtime=0`) and separate `reports/phase-k1-smoke-runtime.json`, write `docs/phase-k1-smoke-results.md`, update `docs/experiment-index.md`, and **STOP for human review** (`766–770` untouched).
