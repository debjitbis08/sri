# Phase K.1-v2 Specification — Domain-General Numerical Core & Anti-Hardcoding Reset (`src/phase_k_v2_core/`)

> **Status:** Execution specification for `Vertical Cut 1 (K.1-v2)` (`2026-12-04`), superseding `K.1` v1's 2D-grid-specialized prototype (`src/phase_k_core/`, closed at `seed 765` smoke hold `6/10` with `766–770` unburned).
> **Governing Rules:** [language-independent-architecture.md](language-independent-architecture.md), [computation-reporting.md](computation-reporting.md), [literature-review.md](literature-review.md), [prior-work.md](prior-work.md), and [phase-k-program.md](phase-k-program.md).
> **Historical Freeze Integrity:** `README.md`, `experiments/adapters/*`, `reports/phase-*`, `src/general_core/`, `src/trained_core/` (`736–740` unburned), `src/phase_i_core/` (`741–745` unburned), `src/phase_i2_core/` (`746–750` unburned), `src/phase_j_core/` (`SHA-256 1ce694ec…`, `756–760` unburned), and `src/phase_k_core/` (`SHA-256 e7f2b610…`, `766–770` unburned, plus `experiments/phase_k1_contract.py`, `experiments/phase_k1_worlds.py`, `docs/phase-k1-contract.md`, `docs/phase-k1-smoke-results.md`, `reports/phase-k1-smoke*`) **must remain completely untouched**.
> **Seed Allocation (`771–780`):** `DEV_SEEDS = (771, 772, 773, 774)`, **`SMOKE_SEED = (775,)`**, `CONFIRM_SEEDS = (776, 777, 778, 779, 780)` (locked behind `PHASE_K1_V2_CONFIRM_APPROVED=1`; `K.2` shifts to `781–790`, `K.3` to `791–800`, `K.4` to `801–810`).

---

## 1. Why `K.1-v2` Resets `src/phase_k_core/`

`K.1` v1 (`seed 765`, [phase-k1-smoke-results.md](phase-k1-smoke-results.md)) validated fast numeric execution (`1.73 ms` max P50, `11.3 s` smoke wall) and `PI04` resumability (`max |Δθ| = 0.0`), but took five shortcuts that turned the core into a **bespoke 4-orientation 2D grid solver** incapable of carrying `K.2` (numeric/order) or `K.3` (relational/causal graphs):

1. **Hard-coded $D_4 \times S_4$ (`192`-frame) lookup table in `align.py`**, skipping alignment whenever `c_nact != s_nact`;
2. **Hard-coded `W × H × 4` grid planner in `planner.py`** with built-in 1-cell crate pushing (`bx = nx + dx`) and modulo-4 turn reversal (`(ec - d_pred) % 4`) instead of general `PState` effect learning;
3. **Sidelined `CalibratedRelMatrixCore` (`relcore.py`):** restricted to 2 unary slots with constant `e_0`, unmatched MLP parameters (`5,682` vs. `10,370`), and a **detached copy `self.pB = self.B.copy()`** so continual learning in `S2/S3` never tested `self.B` retention;
4. **Unbounded full-grid Bellman sweeps** instead of bounded `B_sweep <= 16` prioritized sweeping;
5. **Whole-room `layout` hashing (`hash_seq([W, H, cell_hash])`) in `override.py`**, invalidating learned overrides whenever a single object shifts.

Additionally, three benchmark/protocol flaws caused `B2, B3, B4, B5` to fail on `761–765`: (i) a single hazard-free `6 × 4` schema over 12 episodes with `3 × optimal` budget let tabular `cold_start` learn all 24 entries in Episode 1 (`3/4 = 0.75` early solve vs. `1.00`); (ii) `untrained_random_weights_core` was allowed to run online tabular kinematic learning inside each episode (`0.17 > 0.15`); and (iii) open-corridor turn reversal in `S3c` had no adjacent hazard, costing a replanner only `+2` steps (`rigid = 1.00`).

`K.1-v2` builds **`src/phase_k_v2_core/`** as the **genuine multi-cut relational substrate** (`K.1-v2 -> K.2 -> K.3 -> K.4`) and enforces **five mechanical anti-shortcut gates** in code and unit tests before any smoke run.

---

## 2. Five Mandatory Mechanical Anti-Shortcut Gates (`verify_k1_v2_architecture`)

`experiments/phase_k1_v2_contract.py` and `tests/test_phase_k1_v2_dev.py` must enforce all five gates automatically at startup (failing immediately on any violation):

1. **`G1` — Host-Language Independence (`verify_language_independence`):**
   - Static Python `ast` audit over `src/phase_k_v2_core/*.py`: zero `json`/`pickle`/`ast`/`importlib` imports, zero `isinstance`/`getattr`/`type` dispatch, zero string literals in comparisons/branches/match, zero string-keyed dicts, zero closures/lambdas, perimeter `interface.py <= 120` effective LOC, and raw binary `PI05 < 5.00 MiB`.

2. **`G2` — Zero Built-in Symmetry Groups, Fixed Ego Counts, or 2D Grid Indexing (`verify_dimension_and_arity_generality`):**
   - **Forbidden in `src/phase_k_v2_core/`:** No hard-coded planar rotation/reflection matrices (`D4`), no pre-enumerated permutation tables (`PERMS` / `S_4` / `192` frames), no fixed `E_MAX == 4` orientation modulo `% 4` logic, and no 2D grid flattening (`% W`, `// W`, `W * H` state arrays).
   - **Mechanical cross-dimensional unit test (`test_01_dimension_and_arity_generality`):** The **exact same `align.py` + `effects.py` + `planner.py` + `override.py`** must pass alignment and planning tests on:
     - *(a)* $d_c = 2$ oriented plane with $M = 4$ discrete states and **$A_2 = 8 > A_1 = 6$** (extra distractor actions);
     - *(b)* $d_c = 1$ signed numeric axis ($O(1) = \{\pm 1\}$, $M = 1$, $A_2 = 5 > A_1 = 3$ — pre-verifying `K.2` readiness);
     - *(c)* $d_c = 0$ pure 6-node directed relational/cyclic graph ($M = 6 \ne 4$, $A_2 = 5 > A_1 = 4$ — pre-verifying `K.3` readiness).

3. **`G3` — Single Live Shared Basis `B` & Parameter-Matched MLP (`verify_shared_basis_and_param_parity`):**
   - `CalibratedRelMatrixCore` (`backend = 0`) maintains **exactly one** basis tensor `self.B` (`float32` or `float64` `[H, d, d]`, $d = 32, H = 8, K = 2$) used **simultaneously** for:
     - **Role A binary relational feasibility scoring** $\ell_s(e_u, e_v, g)$ over true entity pairs `(focal/subject u, partner/patient v)` (`e_u != e_null` whenever focal exists!), across dynamic effect slots (`S_CAP = 64`), AND
     - **Role C multi-hop operator propagation** $h_{\tau+1} = \operatorname{sNorm}(M_{a_\tau} h_\tau)$ with $M_a = \sum_h (c^{\text{op}}_{f,ah} B_h + c^{\text{op}}_{b,ah} B_h^\top)$ over **the live `self.B`**.
   - **Zero detached copies (`pB`) allowed.** During `S2` and `S3`, `self.B` remains unfrozen and is protected strictly by Schwarz et al. (2018) Eq. 6 completed-square precision anchoring + stratified cross-scope replay (including Role C operator transitions). `S4` evaluates multi-hop operator composition ($k = 4, 5, 6$) **on the live post-`S3` `self.B`**.
   - `fair_adapted_mlp_numeric` (`backend = 1`) must have total trainable parameter count matched within **`±5%`** of `backend = 0` (asserted mechanically at initialization).

4. **`G4` — General Multi-Entity `PState` Planning + Learned Coupled Effects + Bounded `B_sweep <= 16` (`verify_general_pstate_and_sweep`):**
   - Planner states are general `PState` structs (`xd[n, A_ATTR]`, `pos[n, D_MAX]`, `haspos[n]`, `cv[n, C_MAX]`, `E[m, 3]`) hashed incrementally via 64-bit integer keys, tracking **all movable entities**.
   - **Zero hard-coded push physics in `planner.py`:** Coupled 2-entity translation (`focal` moves $+d$ AND `patient` moves $+d$ when `beyond_occupied == 0`) must be **discovered online** by `effects.py` from realized transitions and gated by Role A `CalibratedRelMatrixCore` + learned precondition descriptor `beyond_empty`.
   - Verified by **`test_02_two_crate_sequential_push`** (a corridor with 2 movable crates requiring pushing Crate A aside, then pushing Crate B, where static cell-prototype graphs fail).
   - Backward value/heuristic repair uses a bounded max-heap priority queue popping **at most `B_sweep = 16` states per environment step** (`stats[ST_MAX_SWEEPS_STEP] <= 16` asserted across every run).

5. **`G5` — Layout-Invariant Scoped Overrides (`verify_layout_invariant_overrides`):**
   - **Zero whole-map or `cell_hash` layout hashes in `override.py`.**
   - Verified by **`test_03_override_transfers_across_layout_shifts`**: after observing `1` ice slide or `1` mirrored-zone step in Room A, mutating wall positions, start/goal coordinates, and distractor entities in Room B (same scope) must yield `100%` immediate override prediction on the first encounter in Room B.

---

## 3. Core Mathematical Design (`src/phase_k_v2_core/`)

### 3.1 Dimension-General Alignment: Rectangular Sinkhorn/FAQ + Orthogonal Procrustes SVD (`align.py`)

A canonical skill entry $c$ in `canon_bank` (written when a foundational stage `S1` reaches clean empirical coverage) stores:
- Sizes `(n_act_c, n_disc_c, d_c)` with $A_c \le 16, M_c \le 16, d_c \in [0, D_{\max}]$;
- Discrete focal-state transition tensor $T^{\text{canon}} \in \{0, 1\}^{A_c \times M_c \times M_c}$ and continuous displacement tensor $\Delta^{\text{canon}} \in \mathbb{R}^{A_c \times M_c \times d_c}$;
- Frame-invariant unary operator signatures $\sigma^{\text{canon}} \in \mathbb{R}^{A_c \times 10}$ (arity, focal/partner mutation rates, mean $\|\Delta\|_2$, $\|\Delta\|_2$ variance, self-inverse rate, idempotence rate, inverse-in-set indicator, cycle length $1/m$, Role C operator norm) and 6-channel pairwise interaction tensor $\mathcal{J}^{\text{canon}} \in \mathbb{R}^{A_c \times A_c \times 6}$ (commutation, inverse pairing, conjugation $\max_d \Pr(a b a^{-1} = d)$, and 3 composition incidences).

When entering an unknown scope $s$ with $A_2$ raw actions (allowing $A_2 \ge A_c$, e.g. $A_2 = 8$ with distractors when $A_c = 6$), pad canonical operators to $\tilde{A} = \max(A_2, A_c)$ with $\tilde{A} - A_c$ null/distractor operators ($T = I, \Delta = 0$). From clean free-space observations $\mathcal{D}_s = \{(a_i, u_i \to v_i, \delta_i)\}$:

1. **Alternating Rectangular FAQ / Sinkhorn + Orthogonal Procrustes (`K_alt = 8` steps, `< 0.15 ms`):**
   - **Action assignment $P_A \in \mathbb{R}^{A_2 \times \tilde{A}}$:** Sinkhorn + rectangular linear assignment combining unary signature distance $\|\sigma^{\text{new}}_a - \sigma^{\text{pad}}_c\|_2^2$, FAQ quadratic gradient $-\sum_{k=0}^5 \mathcal{J}^{\text{new}}_{:,:,k} P_A (\mathcal{J}^{\text{pad}}_{:,:,k})^\top$, and observed transition mismatch under $(P_V, \hat{Q})$.
   - **State-node assignment $P_V \in \mathbb{R}^{M_2 \times M_c}$:** Coupled transition agreement $\sum_{(a, u \to v, \delta) \in \mathcal{D}_s} \sum_c P_A[a, c] \bigl[T^{\text{pad}}[c, \cdot, \cdot] P_V[v, \cdot] - \|\Pi_{\text{res}}(\delta - \hat{Q}\Delta^{\text{pad}}[c, \cdot])\|_2^2\bigr]$, projected via Sinkhorn + rectangular linear assignment $\hat{\pi}_V$.
   - **Orthogonal Procrustes SVD (Schönemann 1966, for $d_c \ge 1$):**
     $$C = \sum_{(a, u \to v, \delta) \in \mathcal{D}_s} \sum_{c, w} P_A[a, c] P_V[u, w]\, \delta \, (\Delta^{\text{pad}}[c, w])^\top = U \Sigma V^\top, \qquad \hat{Q} = U V^\top \in O(d_c),$$
     with **resolved coordinate projector** $\Pi_{\text{res}} = \sum_{j:\, \sigma_j > 10^{-3}} u_j u_j^\top \in \mathbb{R}^{d_c \times d_c}$ (vacuously $I_0$ when $d_c = 0$).
   - **Consistency check across multi-hypothesis gauges:** When $\operatorname{rank}(\Sigma) < d_c$ (e.g. only 1 axis seen in 2D, leaving a reflection/chirality tie between $C_4$ generators), evaluate candidate reflections $U \operatorname{diag}(1, \pm 1) V^\top$ paired with cyclic direction $\pm 1$ on $T^{\text{canon}}$ so only transitions invariant across all survivingobservation-consistent gauges—i.e., $\|(I - \Pi_{\text{res}})\hat{Q}\Delta^{\text{pad}}[c, w]\|_2 < 10^{-3}$ and unambiguous discrete target—are marked `known = True`.

2. **Information-Driven Active Probing (`<= A_2 + d_c` steps once per scope, e.g. `~9` steps for $A_2 = 8, d_c = 2$ vs. `32` pairs cold):**
   - Priority 1: Execute any untried action $a \in [0, A_2)$ once in free space (separating active operators from distractors).
   - Priority 2: If $\operatorname{rank}(\Pi_{\text{res}}) < d_c$ or discrete cycle direction is unpinned, execute shortest known rotation/transition to reach a state $u$ whose predicted displacement maximizes unresolved energy $\|(I - \Pi_{\text{res}})\hat{Q}\Delta\|_2$, then execute 1 step to lock $\Pi_{\text{res}} = I_{d_c}$.

### 3.2 Layout-Invariant Residual Overrides (`override.py`)

Maintain two flat numeric open-addressed tables (`OVR_CAP = 1024`, `w_prior = exp(-2 S) / (1 + n)`, active when `w_prior < 0.5`):
1. **Prototype Operator Residuals (Layout-Invariant across all maps in scope):**
   - Key: `mix64(scope, surface_or_locus_proto, canonical_op_slot)` (zero coordinates, zero map hash).
   - Modes learned from a single contradiction ($S \ge 1 \implies w_{\text{prior}} \le 0.068$):
     - `OVR_BLOCK`: predicted passable translation yields $\delta = 0$;
     - `OVR_SLIDE`: stepping onto prototype $\pi$ along $d \ne 0$ moves $k \cdot d$ ($k \ge 2$) stopping at the last cell before a non-$\pi$ or blocking entity $\implies$ simulates collinear continuation along $d$ on **any** map layout;
     - `OVR_LINEAR_FRAME`: stepping inside/onto zone prototype $\pi$ yields unit displacement $\delta_{\text{real}} \ne d$ with $\|\delta_{\text{real}}\|_1 = \|d\|_1 > 0$, stored in the predicted-motion local basis `(c_along, c_perp_sign)` or `2x2` scope-local operator delta $\implies$ predicts mirrored/deflected motion across **any** map layout;
     - `OVR_DISC_MAP`: discrete action $c$ at prototype $\pi$ maps canonical state $w \to w_{\text{real}} \ne w_{\text{pred}}$.
2. **Beacon / Pad Non-Local Edges (Portals):**
   - When stepping onto an entity $u$ with prototype/attribute hash `h_pad` produces a non-collinear jump $\|\delta\|_1 > v_{\max}$ landing on an entity $v$ with attribute hash `h_exit`, record `(scope, h_pad) -> h_exit` (finding the matching `h_exit` entity in the current `PState` on any layout; falling back to episode-local `ep_ovr` `(pos_in -> pos_out)` if landing on bare floor).

### 3.3 General `PState` Weighted $A^*$ + Bounded `B_sweep = 16` Sweeping (`planner.py`)

- Search runs Weighted $A^*$ ($w = 1.25$, `budget = 96` node expansions) over general `PState` transitions (including 2-entity coupled crate pushes predicted by `EffectBank` + `CalibratedRelMatrixCore`).
- Priority score $f(s) = g_{\text{cost}}(s) + 1.25 \, h_{\text{eff}}(s, g)$, with:
  $$h_{\text{eff}}(s, g) = \min\Bigl(h_{\text{canon}}(s, g),\; \min_{j \in \mathcal{O}_{\text{portal}}} \bigl[h_{\text{canon}}(s, u_j) + 1 + h_{\text{canon}}(v_j, g)\bigr]\Bigr) + V_{\text{res}}[k_{\text{abst}}(s)],$$
  where $h_{\text{canon}}(s, g) = \|x_{\text{focal}} - x_g\|_1 / v_{\max}$ for position goals (plus unmet discrete/edge goal count), and `V_res` (`CAP = 4096`) is updated online via a predecessor max-heap executing **at most `B_sweep = 16` Bellman residual backups per step**.

---

## 4. `K.1-v2` Benchmark Worlds (`experiments/phase_k1_v2_worlds.py`)

All observations pass exclusively through the `<= 120`-LOC numeric perimeter (`interface.py`).

1. **`S1_spatial_teach` (`12` episodes, `7x7`–`9x9`, budget `2.5 × optimal`):**
   - `6` actions (`turn_L, turn_R, fwd, back, noop, interact`), walls, and **`1–2` movable crates** (`>= 4` episodes require **2-crate sequential pushing** to clear a doorway). Teaches binary `CalibratedRelMatrixCore` feasibility (`PASS` vs. `PUSH` vs. `BLOCK` + `beyond_empty`), Role C operator basis `self.B`, and writes `canon_bank[0]`.

2. **`S2_multi_domain_analogy` (`4` independent unseen domains $\times$ `3` episodes = `12` episodes, `9x9`–`11x11` mazes, budget **`1.85 × optimal`**):**
   - Each of the 4 domains (`D0, D1, D2, D3`) draws a **brand-new opaque schema**: **$A_2 = 8$ actions** (`6` spatial + `2` no-op/distractor actions, so $A_2 > A_1$), fresh orientation attribute IDs, distractor entity attributes, and a random $O(2)$ coordinate rotation/reflection.
   - Because each domain lasts 3 episodes under a tight `1.85 × optimal` step budget (`~30–42` steps on `16–22`-step mazes), **4 independent Episode-1 unknown-domain encounters** are measured per seed.
   - `S2_zero_train_probe` runs the identical 4-domain stream with `weights_frozen = 1` (zero SGD updates after `S1`), while `untrained_random_weights_core` has **both** random frozen weights **and** `learn_transitions = 0` (no tabular model learning).

3. **`S3_deceptive_override` (`3` sub-worlds $\times$ `12` episodes, `9x9`–`11x11`, budget **`1.85 × optimal`**, **randomized room/corridor offsets & distractor positions every episode**):**
   - Each sub-world draws its own fresh $A_2 = 8$ opaque schema + $O(2)$ frame ($85\text{–}90\%$ Euclidean $C_4 \ltimes \mathbb{Z}^2$ dynamics):
     - **`S3a_ice_slide`:** Shifting-offset ice corridors that slide `focal` until hitting rough floor or wall; Euclidean $+1$ step prediction overshoots the exit into a reset pit (`episode reset to start` or terminal failure).
     - **`S3b_nonlocal_portal`:** Wall-bisected room with randomized start/goal/wall-y and a beacon-matched teleporter pad pair `(pad_in -> pad_out)` placed in the non-greedy corner.
     - **`S3c_hazard_mirror_bridge`:** Shifting-offset narrow bridge bordered by **reset/hazard pits** inside a zone prototype where **both turn direction and forward/backward polarity invert**—a `rigid_analogy_no_override` agent steps off the bridge or loops into the pit (`<= 0.15` solve), whereas `k1_v2_relmatrix_full` overrides the zone prototype after 1 surprise and generalizes across all shifted layouts.

4. **`S4_frozen_retention` (`8` episodes `S1` with 2-crate puzzles + `8` episodes `S2` across all 4 schemas + live-`self.B` multi-hop operator composition `k = 4, 5, 6`):**
   - Runs post-`S3` with `weights_frozen = 1`, testing **both** interactive competence retention **and** whether `self.B` preserved multi-hop composition accuracy after `S2 + S3` continual training (`vs. naive_ewc_overwrite_control` and `destructive_global_update_ablation`).

---

## 5. Mandatory Arms, Cost Ledger & Pre-Committed Pass Bars

### 5.1 Arms (`11` jobs + `PI05` mid-stream job; target smoke wall `<= 120 s` on `11` workers)
1. `k1_v2_relmatrix_full`
2. `fair_adapted_mlp_numeric` (parameter-matched within `±5%` of `backend = 0`)
3. `cold_start_k1_v2` (fresh agent per target domain `D0..D3` in `S2` and per sub-world in `S3`)
4. `no_analogy_ablation` (`S1`-trained, `use_align = 0` in `S2`/`S3`)
5. `zero_train_analogy_probe` (`S1`-trained, `weights_frozen = 1` throughout `S2`)
6. `rigid_analogy_no_override` (`use_override = 0, sweep = 0`)
7. `no_backward_sweep_ablation` (`B_sweep = 0`, portal landmark heuristic term disabled)
8. `tabular_lrta_star_baseline` (Korf 1990 `LRTA*` over pose keys)
9. `destructive_global_update_ablation` (`use_override = 0`, surprises overwrite `canon_bank` & unanchored `self.B`)
10. `naive_ewc_overwrite_control` (`anchor <- theta, F_tot <- F_scope`, no cross-scope replay — tested on live `self.B` in `S4`!)
11. `untrained_random_weights_core` (`weights_frozen = 1`, `learn_transitions = 0`, random `self.B`/`W_e`)

### 5.2 Complete Cost Accounting Rule ([computation-reporting.md](computation-reporting.md))
- **Every** dev, diagnostic, profiling, and unit-test command executed during `K.1-v2` development **must** run through `python -m experiments.k1_v2_cost_ledger <cmd...>` appending to `runs/phase_k1_v2_dev/dev_ledger.jsonl` (zero unledgered side runs, so pre-freeze selection/tuning cost is `100%` measured).

### 5.3 Pass Bars (`docs/phase-k1-v2-contract.md`, Smoke `seed 775`)

1. **`B1` (`S1` Multi-Crate Competence):** `k1_v2_relmatrix_full` `S1` late solve `>= 0.90` (including 2-crate episodes) and `untrained <= 0.15`.
2. **`B2` (`S2` First-Episode Multi-Domain Analogical Transfer):** Across the `4` unseen `S2` domains (`D0..D3`, $A_2 = 8$), mean **first-episode (`ep 1` of each domain) solve rate** of `k1_v2_relmatrix_full` is `>= 0.75` and beats **both** `cold_start_k1_v2` and `no_analogy_ablation` by **`>= 0.40`**, with overall `12`-episode mean steps `<= 0.70×` both controls and late solve `>= 0.95`.
3. **`B3` (`S2` Zero-Training Execution):** `zero_train_analogy_probe` achieves `>= 0.85` overall solve on `S2` (`0` gradient steps in `S2`), while `untrained_random_weights_core` scores **`<= 0.10`**.
4. **`B4` (`S3` Layout-Invariant Override vs. Rigid Prior):** On **each** of `S3a_ice_slide`, `S3b_nonlocal_portal`, and `S3c_hazard_mirror_bridge` (with per-episode shifted layouts), `k1_v2_relmatrix_full` achieves **`>= 0.85` late solve**, beating `rigid_analogy_no_override` (`<= 0.20`) by **`>= 0.60`** on **all three** sub-worlds.
5. **`B5` (`S3` Analogy + Override + Sweep Synergy):** Mean steps across `S3a/b/c` (`eps 1–4`) for `k1_v2_relmatrix_full` is **`<= 0.72×`** `cold_start_k1_v2` and **`<= 0.65×`** `tabular_lrta_star_baseline`; and on `S3b_nonlocal_portal`, `k1_v2_relmatrix_full` beats `no_backward_sweep_ablation` by `>= 0.35` solve rate (or `<= 0.65×` steps).
6. **`B6` (`S4` Interactive & Live-Basis Retention):** Post-`S3` frozen evaluation achieves **`>= 0.95`** on `S1` (with 2-crate puzzles) and **`>= 0.95`** on `S2`, **and** live post-`S3` `self.B` multi-hop operator composition (`k = 4..6`) retains **`>= 0.90`** (`vs. destructive_global_update_ablation <= 0.35` and measurable advantage over `naive_ewc_overwrite_control`).
7. **`B7` (Parameter-Matched Fair MLP Parity & Multi-Hop Advantage):** `fair_adapted_mlp_numeric` (within `±5%` params) minus `k1_v2_relmatrix_full` late solve `<= 0.10` across `S1, S2, S3a/b/c`, while `k1_v2_relmatrix_full` beats `fair_adapted_mlp_numeric` by **`>= 0.15`** on post-`S3` multi-hop operator composition (`k = 4..6`).
8. **`B8` (Fast Online Latency):** Single-thread CPU P50 step latency **`<= 2.0 ms`** and P95 **`<= 6.0 ms`** across every track, `max_sweeps_per_step <= 16`, and whole-smoke wall time **`<= 180 s`**.
9. **`B9` (`PI05` Budget & Mid-Stream Resume Equivalence):** Raw binary `PI05 < 5.00 MiB`, exact SHA-256 round trip on every run, and mid-`S3` save/reload continued-learning equivalence `max |Δθ| == 0.0` with identical final state SHA-256.
10. **`B10` (All 5 Architectural Anti-Shortcut Gates & Historical Locks):** `G1–G5` (`verify_k1_v2_architecture`) pass `100%`, all historical SHA-256 locks (`Phase I`, `I.2`, `J`, and `K.1` v1 `e7f2b610…`) hold untouched, and `untrained` makes `inference_calls > 0` on every stage.

---

## 6. Execution Sequence for the Agent

1. Implement `experiments/k1_v2_cost_ledger.py` **first** and run every dev test, benchmark, and profiling script through it into `runs/phase_k1_v2_dev/dev_ledger.jsonl`.
2. Implement `src/phase_k_v2_core/`, `experiments/phase_k1_v2_worlds.py`, and `tests/test_phase_k1_v2_dev.py` (including mechanical gates `G1–G5`: cross-dimensional $d_c \in \{2, 1, 0\}$ & $A_2 > A_1$ test, 2-crate sequential push test, layout-shift override transfer test, single live `self.B` + `±5%` MLP param parity check, and `B_sweep <= 16` bound).
3. Validate across **all four** `DEV_SEEDS = (771, 772, 773, 774)`. Do **not** freeze if a bar is structurally broken on dev—diagnose and fix before freezing (without touching `775` or `776–780`).
4. Complete primary-paper checks in [prior-work.md](prior-work.md) (Schönemann 1966 / SVD Procrustes & Fishkind et al. 2019 `arXiv:1209.0367`), aggregate exact total dev costs from `dev_ledger.jsonl`, freeze `FROZEN_PHASE_K1_V2_CORE_SHA256` in `docs/phase-k1-v2-contract.md` + `experiments/phase_k1_v2_contract.py` on a clean git tree, and commit.
5. Run **Smoke ONLY on `seed 775`**:
   ```bash
   .venv/bin/python experiments/phase_k1_v2_contract.py --mode smoke --workers 11
   ```
   producing `reports/phase-k1-v2-smoke.json.gz` (`mtime=0`) and `reports/phase-k1-v2-smoke-runtime.json`, write `docs/phase-k1-v2-smoke-results.md`, update `docs/experiment-index.md`, and **STOP for human review** (`776–780` untouched).
