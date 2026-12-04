# Phase K.2 Specification — Numeric, Strict Order & Value Slice (`src/phase_k2_core/`)

> **Status:** Revised execution specification (`v2`, `2026-12-04`) for `Vertical Cut 2 (K.2)`, addressing identifiability, total-order vs. branching-poset rank conditions, reward-regression vs. `LSTD(λ)` objectives, base-value protection under cliff overrides, `N3c` reward/memory boundaries, single-factor ablations + `symbolic_tabular_planner_baseline`, and out-of-support ladder-size generalization.
> **Governing Rules:** [language-independent-architecture.md](language-independent-architecture.md), [computation-reporting.md](computation-reporting.md), [literature-review.md](literature-review.md), [prior-work.md](prior-work.md), and [phase-k-program.md](phase-k-program.md).
> **Historical Freeze Integrity:** `README.md`, `experiments/adapters/*`, `reports/phase-*`, `src/general_core/`, `src/trained_core/` (`736–740` unburned), `src/phase_i_core/` (`741–745` unburned), `src/phase_i2_core/` (`746–750` unburned), `src/phase_j_core/` (`SHA-256 1ce694ec…`, `756–760` unburned), `src/phase_k_core/` (`SHA-256 e7f2b610…`, `766–770` unburned), and **`src/phase_k_v2_core/` (`SHA-256 6232f6a21c95285540984536015233c6b570fa9b4b06ff1c0c505155f7fcb326`, `776–780` unburned, plus `experiments/phase_k1_v2_contract.py`, `experiments/phase_k1_v2_worlds.py`, `docs/phase-k1-v2-*`, `reports/phase-k1-v2-*`) must remain completely untouched**.
> **Seed Allocation (`781–790`):** `DEV_SEEDS = (781, 782, 783, 784)`, **`SMOKE_SEED = (785,)`**, `CONFIRM_SEEDS = (786, 787, 788, 789, 790)` (locked behind `PHASE_K2_CONFIRM_APPROVED=1`; `K.3` uses `791–800`, `K.4` uses `801–810`).

---

## 1. Scientific Scope, Carry-Forward Fixes & Identifiability Discipline

`K.2` extends the closed `K.1-v2` spatial/group substrate ([phase-k1-v2-smoke-results.md](phase-k1-v2-smoke-results.md)) into `src/phase_k2_core/` to test **strict linear/partial order induction, length-generalizing rank-operator transfer across held-out ladder sizes, policy-independent reward estimation with protected base priors, and multi-trial episodic chemistry adaptation**—while retaining `K.1-v2` spatial competence (`S1, S2`) in the same `< 5.00 MiB` numerical checkpoint.

### 1.1 Carry-Forward Fixes from `K.1-v2`
1. **Context-Separated Contact Novelty (`fixes K.1-v2 B1`):** `p_seen[scope, proto, b]` and `ep_seen[proto, b]` are indexed by `(proto, beyond_empty)` (`b in {0, 1}`). Observing immovable `[0, 0]` under `b = 0` (partner blocked behind) **never** predicts `[0, 0]` for `b = 1` or marks `(proto, 1)` seen (`[0, 0]` under `b = 1` may imply `[0, 0]` under `b = 0`, never the converse).
2. **Pre-Committed `PAR-2` & Redundant-Call Elimination (`fixes K.1-v2 B2/B5/B8` friction):** `PAR-2` step scoring (`steps` if solved else `2 × max_steps`; Froleyks et al. 2021) is pre-committed alongside raw charged steps; `observe()` reuses a single cached 1-node successor check without altering `BATCH = 24` A\* expansion order; and `--workers 6` matches the 6 physical cores on host.

### 1.2 Explicit Identifiability Boundaries
To prevent claiming transfer that observations cannot information-theoretically support, `src/phase_k2_core/` and all pass bars distinguish four separate identification problems:
1. **Operator-Schema Identification ($\pi_A$):** Identifying *which raw actions* correspond to canonical rank-shift operators ($\delta_a \in \{+1, -1, +2, 0\}$, unary `arity = 1` in `Obs.acts`: `[act_id, -1, -1]`) vs. terminal receptacle-commit actions (`harvest`/`deposit`, binary `arity = 2` in `Obs.acts`: `[act_id, receptacle_rank, -1]`). Because `arity` (`1` vs. `2` participant slots in `Obs.acts`, zero strings) separates unary state transitions from terminal commits before execution, probing unary operators never prematurely ends an episode. On any interior window `[r, r+1, r+2]`, observing $T_b(T_a(u)) = u \ne T_a(u)$ and $T_a(T_a(u)) = T_c(u) \ne T_a(u)$ uniquely identifies `a = inc(+1)`, `b = dec(-1)`, and `c = jump2(+2)` locally without visiting all states or endpoints.
2. **Visited vs. Unvisited Opaque State Grounding ($\pi_V$):**
   - Visited states acquire relative integer coordinates $\tilde{r}(u) - \tilde{r}(s_0) \in \mathbb{Z}$ from $\pi_A$; observing the lower clamp $T_{\text{dec}}(v_\bot) = v_\bot$ pins absolute rank $\hat{r}(v_\bot) = 0$, and observing the upper clamp $T_{\text{inc}}(v_\top) = v_\top$ pins $\hat{r}(v_\top) = M_s - 1$ (revealing the scope's unknown ladder length $M_s$ online). Before a clamp is observed, **all shift-compatible rank offsets $[0, M_{\max} - \text{span}]$ are maintained explicitly in the hypothesis set**.
   - **Unvisited opaque state IDs:** When $d_c = 0, d_v = 0$ and relational edge array `E` is empty, unvisited opaque IDs are **permutation-interchangeable** under every observation. Finding a specific unvisited target ID $h_g$ (`GK_ATTR`) in Episode 1 when $E = \emptyset$ therefore requires sweeping the 1D chain via `dec`/`inc` ($O(M_s)$ steps after $\pi_A$ identification, vs. $O(M_s A_2)$ without alignment), whereas reaching the maximum rank (`GK_MAX_VAL` when reward is monotone in $+1$) requires only marching via `jump2`/`inc` until clamping at $v_\top$ ($O(M_s / 2)$ steps), and when `PState.E` provides opaque cover edges `(u, rel_lt, v)`, graph constraints ground unvisited IDs immediately.
3. **Transition Orientation vs. Reward Orientation:** Transition alignment identifies the $+1$ direction (via `jump2 = inc ∘ inc`) **only**; it predicts reward optimization zero-shot (`N2`) **only** when the domain preserves canonical reward monotonicity along $+1$. Independent reward reversals or toxicity cliffs (`N3b`) are **unidentifiable from transitions alone** and require $\ge 1$ reward observation.
4. **Clamped No-Op Ambiguity on Bounded Cubes (`N3c`):** On $\{-1, +1\}^3$, a non-zero move $z \to z' \ne z$ uniquely pins a potion's `(axis j, sign s)` globally across all 8 corners, whereas a clamped no-op $z \to z$ eliminates **only** pairs $(j, s)$ with $z_j = -s$, leaving pairs with $z_j = +s$ (and null) explicitly uncertain until tested at a discriminating corner.

---

## 2. Five Mandatory Mechanical Anti-Shortcut Gates (`verify_k2_architecture`)

`experiments/phase_k2_contract.py` and `tests/test_phase_k2_dev.py` must enforce all five gates at startup on `GATE_SEED = 781`:

1. **`G1` — Host-Language Independence (`verify_language_independence`):**
   - Static `ast` audit over `src/phase_k2_core/*.py`: zero `json`/`pickle`/`ast`/`importlib` imports, zero `isinstance`/`getattr`/`type` dispatch, zero string literals in comparisons/branches/match, zero string-keyed dicts, zero closures/lambdas, `interface.py <= 120` effective LOC, and raw binary `PI05 < 5.00 MiB`.

2. **`G2` — Dimension, Order, Poset-vs-Chain & Held-Out-Length Generality (`verify_dimension_order_and_length_generality`):**
   - **Static audit:** Zero hard-coded symmetry tables (`D4`/`PERMS`/`S4`), zero fixed state/ladder/cube counts (`% 4`, `% 10`, `== 10`, `== 8`), zero 2D grid flattening, and zero hard-coded reward formulas in `src/phase_k2_core/`.
   - **Mechanical unit tests (`test_01`):** Using the **exact same core**:
     - *(a)* $d_c = 2, M = 4$ oriented plane ($A_2 = 8 > A_1 = 6$, random $O(2)$ frame);
     - *(b)* $d_c = 1, M = 1$ signed axis ($A_2 = 5 > A_1 = 3$, sign flip $\pm 1$);
     - *(c)* **Out-of-support ladder lengths ($d_c = 0$):** Teach on $M_1 = 10$ ($A_1 = 5$), then align and solve on **held-out sizes $M_2 = 7$ and $M_2 = 14$** ($A_2 = 7$ with distractors, shuffled opaque state IDs), verifying operator identification $\pi_A$ in `<= A_2 + 3` probes and sound shift-interval tracking before/after endpoint clamping;
     - *(d)* $d_c = 0, M = 6$ directed cyclic graph ($A_2 = 5 > A_1 = 4$, `K.3` readiness);
     - *(e)* **Branching-poset safeguard:** Present a 7-state Y-shaped acyclic functional graph with a unique sink ($|\{u : T_a(u) = u\}| = 1$ but $|\operatorname{Im}(T_a)| = 5 < 6$); assert the core classifies it as a **partial order (poset DAG)** and **refuses** to assign total-order linear ranks (`c_is_linear_order == 0`).

3. **`G3` — Single Live Shared Basis `B` & `±5%` MLP Parameter Parity (`verify_shared_basis_and_param_parity`):**
   - `CalibratedRelMatrixCore` (`backend = 0`) has **exactly one** basis tensor `self.B` (`[H, d, d]`, $d = 32, H = 8, K = 2$, zero detached copies) contracted by both Role A entity-pair feasibility scoring (including unseen recombinant-attribute entities) and Role C multi-entry operator propagation (`E_c[c, :nst]`, `c_op[c, :nc, :2H]`).
   - `fair_adapted_mlp_numeric` (`backend = 1`) total trainable parameters matched within **`±5%`** of `backend = 0`.

4. **`G4` — Context-Separated Contact + Policy-Independent Reward Fit & `LSTD(λ)` Reference Check (`verify_contact_and_value`):**
   - **Blocked-First 2-Crate Regression (`test_02`):** Pre-bumping a crate with `beyond_empty = 0` must not block discovering `[1, 1]` under `beyond_empty = 1` or solving 2-crate sequential pushing (`immovable_control` still learns zero `[1, 1]`; `max_sweeps_per_step <= 16`).
   - **Reward Regression & Fixed-Policy `LSTD(λ)` Unit Check (`test_03`):** Verify (i) policy-independent ridge payout regression recovers `N1a` rank payouts and `N1b` 3-feature `cv` payouts (`R^2 >= 0.98`) regardless of exploratory action distribution, and (ii) the `LSTD(λ)` evaluator (`off_policy_lstd_continuation_baseline`) matches exact $(I - \gamma P^\pi)^{-1} r^\pi$ within `1e-5` on a fixed-policy Boyan (2002) Markov chain while demonstrating its expected policy-dependence shift when $\pi$ changes.

5. **`G5` — Protected Base Value Under Cliff Override & Strict `N3c` Memory Boundary (`verify_value_override_and_memory_boundary`):**
   - **Base-Value Protection (`test_04a/b`):** After teaching `N1a`, record immediate harvest predictions $\hat{r}_{\text{before}}(u)$ for safe tiers $u \in \{0..6\}$, then inject a `-12.0` toxicity-cliff observation at tier `8`. Assert **both**:
     1. **Exact safe-tier immediate-payout invariance:** $\max_{u \in \{0..6\}} |\hat{r}_{\text{after}}(u) - \hat{r}_{\text{before}}(u)| == 0.0$ (contradiction routed to `OverrideTable` `R_VALUE`, zero contamination of `canon_bank` reward weights);
     2. **Backward continuation-value propagation:** Planned optimal target shifts from tier `9` to safe tier `6` (and `0 -> 9` wrap override updates `Sweep` shortest paths across interior states).
   - **Complete `N3c` Memory Boundary & Clamped No-Op Ambiguity (`test_04c`):**
     1. After 1 non-zero move $z \to z' \ne z$ in Trial 1, assert `100%` exact transition prediction for that potion across **all 7 other unvisited corners** in Trial 2;
     2. After 1 clamped no-op $z \to z$ at $(+1, +1, -1)$ in Trial 1, assert `ep_chem_ok` eliminates the 3 contradicting signed axes and retains **all 3 compatible signed axes** (plus null if applicable) as uncertain (`> 1` surviving candidates);
     3. Assert `begin_episode()` leaves **zero** episode-specific chemistry information in persistent state (Episode $e+1$ Step 0 candidate masks and predictions are identical to a fresh post-`N1` agent), and assert `no_trial_memory_ablation` resets **every** episode-local table on `trial_reset = 1`.

---

## 3. Core Mathematical Design (`src/phase_k2_core/`)

### 3.1 Closed-Table Order Extraction vs. Online Partial-Scope Alignment (`align.py`)

1. **Closed-Table Invariants (Computed ONLY on Empirically Closed Scopes When Writing `canon_bank`):**
   For a closed scope with $M$ states and $A_1$ actions:
   - Fixed-point count $n_{\text{fix}}(a) = |\{u < M : T_a[u] = u \land \Delta_a[u] = 0\}|$ and image size $n_{\text{im}}(a) = |\{T_a[u] : u < M\}|$ (on a clamped $M$-ladder, $f_k(r) = \min(r + k, M - 1)$ has **$n_{\text{fix}}(f_k) = 1$** for every $1 \le k < M$, zero-indegree source deficit **$M - n_{\text{im}}(f_k) = k$**, and sink pre-image count **$|\{u : f_k(u) = M - 1\}| = k + 1$**).
   - **Total-Order Successor Chain Criterion:** Canonical entry $c$ is marked `c_is_linear_order[c] = 1` **iff** $d_c = 0$ and there exists a generator $a^*$ that is acyclic on $\{u : T_{a^*}[u] \ne u\}$ with **$n_{\text{fix}}(a^*) = 1$ AND $n_{\text{im}}(a^*) = M - 1$** (uniquely defining the unbranched Hamiltonian path $v_\bot \to T_{a^*}(v_\bot) \to \dots \to T_{a^*}^{M-1}(v_\bot) = v_\top$ with ranks $r_c(T_{a^*}^k(v_\bot)) = k$). If an acyclic operator has $n_{\text{im}}(a) < M - 1$ and no operator forms a Hamiltonian chain, record only its transitive reachability DAG `c_poset_lt[c, u, v]` (`c_is_linear_order[c] = 0`).
   - **Length-Parametric Rank-Shift Extraction:** When `c_is_linear_order[c] == 1`, check for each canonical action $a$ whether $\forall v \in \{0..M-1\},\; r_c(T_a[v]) = \operatorname{clip}(r_c(v) + \delta_a,\, 0,\, M - 1)$ for a constant integer step $\delta_a \in \mathbb{Z}$ (recording `c_is_rank_shift[c, a] = 1, c_rank_step[c, a] = δ_a`, e.g., `+1, -1, +2, 0`).

2. **Online Partial-Scope Alignment (`vs_extend` & `vs_model`, Supporting Any Unknown $M_s \ne M_c$):**
   - **Strict Observability Rule:** On an unclosed target scope $s$, global closure statistics ($n_{\text{fix}}/M, 1 - n_{\text{im}}/M$, global cycle rate) have **`msk_n = 0`** until all states are closed; online matching uses only observed transitions $\mathcal{D}_s = \{(a_i, u_i \to v_i, \delta_i)\}$ and observed edges `PState.E`.
   - When aligning a $d_c = 0$ scope $s$ to a `c_is_linear_order` bank entry $c$:
     - Maintain partial operator assignments `hA[h, a]` (enforcing class-capacity injectivity on active steps $\delta_c \ne 0$, unlimited on identity/null/distractors) and **relative integer rank coordinates** `hR_rel[h, u]` on visited states ($u_0 \mapsto 0$), together with feasible lower-endpoint offset bounds `[r_min_off[h], r_max_off[h]]`!
     - Any non-clamped observation $u \xrightarrow{a} v \ne u$ enforces `hR_rel[v] = hR_rel[u] + δ_{hA[a]}` (and injectivity: distinct visited states have distinct `hR_rel`).
     - Any clamped self-loop $u \xrightarrow{a} u$ under $\delta_c < 0$ pins `r_off + hR_rel[u] < -\delta_c` (for $\delta_c = -1$, pins absolute rank $\hat{r}(u) = 0$!); under $\delta_c > 0$, pins upper boundary $\hat{r}(u) \ge M_s - \delta_c$ (for $\delta_c = +1$, pins $\hat{r}(u) = M_s - 1$!).
     - If `PState.E` contains opaque strict-order / cover edges `(u, rel, v)`, consistent hypotheses enforce $\hat{r}(u) + 1 = \hat{r}(v)$ (or $\hat{r}(u) < \hat{r}(v)$), grounding unvisited endpoints immediately; when `PState.E` is empty, unvisited IDs remain unassigned (`hR_rel = UNSEEN`) until visited.

### 3.2 Undiscounted Finite-Horizon Objective, Protected Reward Priors & Controls (`value.py`, `override.py`, `planner.py`)

1. **Unified Planner Objective ($\gamma = 1.0$ Finite-Horizon Net Return):**
   - For `GK_MAX_VAL` with remaining episode/trial step budget $B_{\text{rem}}$, the planner maximizes exact undiscounted predicted return over reachable trajectories $(s_0, a_0, \dots, s_L, a_{\text{term}})$ ($L + 1 \le B_{\text{rem}}$):
     $$\hat{J}(\tau) = \sum_{t=0}^{L-1} \hat{r}_{\text{eff}}(s_t, a_t) + \hat{r}_{\text{eff}}(s_L, a_{\text{term}}),$$
     eliminating any discount mismatch between value estimation and search.

2. **Policy-Independent Ridge Reward Prior + Immutable Bank Protection:**
   - During foundational teaching (`N1a`, `N1b`), fit ridge regression $\hat{w}_r = (\Phi^\top \Phi + \epsilon I_m)^{-1} \Phi^\top r$ ($\epsilon = 10^{-2}, m = 12$) mapping normalized rank features `[1, r_norm, r_norm^2]` (where $r_{\text{norm}} = \hat{r}(u) / \max(\hat{M}_s - 1, 1)$) and continuous entity features `[1, cv_0, cv_1, cv_2, cv_3]` to immediate action reward $r(s, a)$ (separating non-terminal step cost from terminal commit/deposit action class).
   - When `N1a` / `N1b` closes cleanly, snapshot $\hat{w}^{\text{canon}}_c$ into `canon_bank[c]` as **read-only**.
   - **Protected Residual Routing (`N3b`):** In any aligned scope (`use_override = 1`), predicted reward is:
     $$\hat{r}_{\text{eff}}(s, u, a) = w_{\text{prior}}(\ell)\, \hat{r}_{\text{canon}}(c, u, a) + (1 - w_{\text{prior}}(\ell))\, r_{\text{ovr}}(\ell), \qquad w_{\text{prior}}(\ell) = \frac{e^{-2 S_\ell}}{1 + n_\ell}.$$
     Observations with $|r_{\text{real}} - \hat{r}_{\text{canon}}| > 1.0$ update **only** `OverrideTable` (`R_VALUE`, keyed by `(scope, state_or_proto_hash, canon_op)`) and are **never** added to `canon_bank` regression matrices—guaranteeing zero drift on unvisited/safe tiers!

3. **Episodic Bounded-Cube Chemistry Belief (`N3c`):**
   - For scopes with continuous `cv` ($d_v \ge 1$) where actions mutate `cv` across `[-1, +1]^{d_v}` and exhibit cross-episode nonstationarity (`emp_bad > 0` across episodes) or `trial_reset` structure, maintain episode-local candidate mask `ep_chem_ok[A_MAX, C_MAX, 2]` (`axis j`, `sign s in {-1, +1}`) + null/commit flags, cleared **strictly** at `begin_episode()` (preserved across `trial_reset = 1` unless `clear_ep_on_trial_reset == 1`).
   - In Trial 1–2, when optimal corner `argmax_z w_cv^T z` is not yet reachable via known singleton operators in `ep_chem_ok`, select the action maximizing expected candidate elimination (preferring untried potions on corners with mixed signs where fewer axes clamp), then plan exact shortest potion sequences to the highest-payout reachable corner and `deposit`!

---

## 4. `K.2` Benchmark Stream (`experiments/phase_k2_worlds.py`)

A full-stream agent runs `S1 -> N1a -> N1b -> S2 -> N2 -> N3a -> N3b -> N3c -> N4` sequentially in a single persistent `PhaseK2Agent` instance (`interface.py <= 120` LOC):

1. **`S1_spatial_teach` (`12` eps, `7x7`–`9x9`, budget `2.5 × optimal`):**
   - `K.1-v2` spatial teaching (`6` actions, walls, `1–2` crates; odd episodes require 2-crate sequential pushing), with Episode 0 placing a crate adjacent to a wall near start so blocked-first (`beyond_empty = 0`) contact occurs early. Writes `canon_bank[0]` ($d_c = 2, M = 4, A_1 = 6$).

2. **`N1a_ladder_teach` (`12` eps, $d_c = 0, M_1 = 10$ opaque shuffled tiers, $A_1 = 5$, `GK_MAX_VAL`, budget `20` steps):**
   - `5` opaque actions: `inc` ($\min(r+1, 9)$), `dec` ($\max(r-1, 0)$), `jump2` ($\min(r+2, 9)$), `noop` ($r$), and `harvest` (terminal payout $R(r) = -2.0 + 1.4\,r_{\text{norm}} \cdot 10 + 2.5\,r_{\text{norm}}^2$, step cost $-0.2$, where $r_{\text{norm}} = r / 9$). Verifies the Hamiltonian chain criterion on `inc`/`dec`, extracts length-parametric rank steps $\delta \in \{+1, -1, +2, 0\}$, and freezes `canon_bank[1]` + $\hat{w}^{\text{canon}}_1$.

3. **`N1b_cube_value_teach` (`8` eps $\times$ `4` trials/ep = `32` deposits, $d_c = 0, d_v = 3$, `cv` $\in \{-1, +1\}^3$):**
   - Directly teaches the persistent 3-feature stone `deposit` payout $R(z) = 3 z_1 + 3 z_2 + 6 z_3 - 2 \in \{-14, \dots, +10\}$ (step cost $-0.2$) with fixed reference axis operators across uniformly sampled initial corners ($\operatorname{rank}(\Phi_{\text{cv}}) = 4$ guaranteed by Episode 2), freezing `canon_bank[2]`'s `cv` reward weights $\hat{w}^{\text{canon}}_2$ so `N3c` has a clean, explicitly taught reward prior.

4. **`S2_spatial_analogy` (`12` eps = `4` unseen $O(2)$ domains $\times$ `3` eps, $A_2 = 8$, budget `1.85 × optimal`):**
   - Identical to `K.1-v2` `S2`, plus `1` unseen recombinant-attribute crate/obstacle variant (`familiar crate_attr + novel color_attr`) per domain to test Role A attribute generalization vs. `symbolic_tabular_planner_baseline`.

5. **`N2_heldout_length_order_analogy` (`12` eps = `4` unseen order domains `D0..D3` $\times$ `3` eps, $d_c = 0$, **$A_2 = 7$** with `2` distractors, **held-out ladder sizes $M_2 \in (7, 10, 13, 16)$**):**
   - Each domain `D0..D3` has a **distinct ladder length** ($7, 10, 13, 16$ — so `3` of `4` domains are out-of-support relative to $M_1 = 10$!), freshly shuffled opaque state IDs ($E = \emptyset$), and fresh opaque action IDs, preserving canonical reward monotonicity along the $+1$ (`jump2`-aligned) rank direction.
   - Within each 3-episode domain:
     - **Episode 1 (`GK_MAX_VAL`, $s_0 \in \{1, \dots, M_2 - 3\}$, budget `A_2 + M_2 + 6` steps):** `6` unary actions (`inc, dec, jump2, noop` + `2` distractors, `arity = 1`) and `1` binary `harvest` action (`arity = 2` on receptacle entity). `solved = 1` iff agent harvests the true top rank $M_2 - 1$. Tests whether local unary $\pi_A$ identification (`<= A_2 + 3` steps, zero premature termination) + transferred monotone payout orientation + `jump2`/`inc` march to upper clamp $v_\top$ solves Episode 1 zero-shot on unseen ladder lengths $M_2 \in \{7, 10, 13, 16\}$ (where unaligned controls see the same `arity = 2` commit action but have zero reward observations in `D_k`, facing a $1 / M_2$ blind tier guess).
     - **Episodes 2–3 (`GK_ATTR`, budget `ceil(1.75 × optimal) + M_2` steps):** Reach specific opaque target tier IDs $h_g$ (including interior tiers not yet clamped), testing relative/clamped rank grounding + deterministic 1D chain sweep ($O(M_2)$ when $h_g$ was unvisited) vs. unaligned $O(M_2 A_2)$ exploration.

6. **`N3_numeric_override` (`3` sub-worlds $\times$ `12` episodes, fresh opaque schemas):**
   - **`N3a_modulo_wrap` (`GK_ATTR`, $M = 12$ held-out length, $A_2 = 7$, Ep 1 budget `22`, Eps 2–12 budget `10` steps):**
     - Starts on interior ranks $s_0 \in \{2, 3\}$, target $g \in \{10, 11\}$, **impassable barrier at `6 -> 7`** (`inc(6)=6, jump2(5)=5, jump2(6)=6`), and **modular wrap `dec(0) = 11`**! Isolates `override.py` (`no_override_ablation` bangs into `6`) AND `Sweep` (`no_sweep_ablation` has `use_override = 1` so it knows `6` is blocked and `0 -> 11` wraps, but with `B_sweep = 0` its heuristic $|r - 11|$ pulls away from `0`, requiring bounded search/sweep to route `3 -> 2 -> 1 -> 0 -> 11`!).
   - **`N3b_toxicity_cliff` (`GK_MAX_VAL`, $M = 10, A_2 = 7$, budget `16` steps):**
     - Same ladder kinematics as `N1a` ($s_0 \in \{0..3\}$), monotone payouts on safe ranks $0..6$ peaking at $R(6) = +8.8$, **sharp toxicity cliff $R(7..9) = -12.0$** (`solved = 1` iff net return $\ge 0.80 \times R^*_{\text{ep}}$). Isolates protected `R_VALUE` override (`no_override_ablation` harvests tier `9` for `-12.0`; `destructive_global_update_ablation` corrupts `canon_bank[1]`'s safe-tier weights).
   - **`N3c_alchemy_polarity` (`GK_MAX_VAL`, 4-trial `trial_reset` cube on $\{-1, +1\}^3$, `12` episodes $\times$ `4` trials/ep, `5` steps/trial):**
     - Uses the `N1b`-taught stone payout $R(z) = 3 z_1 + 3 z_2 + 6 z_3 - 2$. Every episode samples a **fresh random bijection** mapping `6` opaque potion actions to $\{(\text{axis } j, \text{sign } s)\}_{j \in \{0,1,2\},\, s \in \{\pm 1\}}$ (`+ deposit + end_trial`). Trial 1 starts on one of the 4 corners with $\le 1$ positive coordinate; Trials 2–4 draw uniformly without replacement from $\{-1, +1\}^3 \setminus \{(+1, +1, +1)\}$.
     - Episode `solved = 1` iff mean net return across **Trials 3–4** is $\ge 0.75 \times R^*_{\text{oracle, trials 3–4}}$. Isolates within-episode `ep_chem_ok` across `trial_reset` (`no_trial_memory_ablation` resets episode tables on `trial_reset` ONLY, while keeping `use_override = 1` and `B_sweep = 16`).

7. **`N4_frozen_cumulative_retention_and_generalization` (`weights_frozen = 1` post-`N3c`):**
   - **Interactive Retention (`R_{<= 2}`):** `8` eps `N4_S1` (2-crate) + `8` eps `N4_S2` + `8` eps `N4_N1a` + `8` eps `N4_N2` (held-out lengths $7, 10, 13, 16$).
   - **Separated Operator Evaluations (Retention Stability vs. Out-of-Support Completion):**
     - *(i) Retention Rollout Diagnostic (`S1` $M=4$ and `N1a` $M=10$, $k = 4, 5, 6$):* Reported separately on **strictly interior targets ($r_T \in \{1..8\}$)** vs. **clamped boundary targets ($r_T \in \{0, 9\}$)**, alongside **exact table composition (`c_T` = `1.000` reference)**.
     - *(ii) Sparse-Pair Compositional Completion Probe ($M = 12$ ladder, held-out `(jump2, u)` and `(jump3, u)` on `6` even interior states):* Fits Role C operators on `100%` of `(inc, dec)` transitions + `50%` (odd states only) of `(jump2, jump3)` transitions using the post-`N3c` live `self.B` (vs. `fair_adapted_mlp_numeric` and symbolic relational closure `T_inc^2` / `T_inc^3`), measuring prediction accuracy strictly on the **held-out interior `(action, state)` pairs** where raw empirical lookup `emp_next` is missing (`-1`).

---

## 5. Single-Factor Arms, Cost Ledger & Pre-Committed Pass Bars

### 5.1 Arms (`14` jobs + `PI05` mid-stream job; `--workers 6`, target smoke wall `<= 150 s`)

Every ablation below alters **strictly one** architectural factor relative to `k2_relmatrix_full`:

1. **`k2_relmatrix_full`:** Full `src/phase_k2_core/` (`CalibratedRelMatrixCore` + protected `canon_bank` + order/group alignment + `override.py` + `B_sweep = 16` + trial memory + Schwarz Eq. 6 precision anchor + replay).
2. **`symbolic_tabular_planner_baseline` *(Strongest Non-Neural Equivalent)*:** Identical `canon_bank`, `align.py`, ridge payout regression, `override.py`, trial memory, and `planner.py`, replacing `CalibratedRelMatrixCore` with exact tabular `(ehash, b) -> slot` contact memory and exact table composition `c_T` (`0` neural parameters; directly tests where `self.B` adds value vs. surrounding algorithmic machinery).
3. **`fair_adapted_mlp_numeric`:** Replaces `backend = 0` with parameter-matched `backend = 1` (`±5%` params) inside the identical `K.2` engine.
4. **`cold_start_k2`:** Fresh agent per domain in `S2`/`N2` and per sub-world in `N3a/b/c`.
5. **`no_analogy_ablation`:** `use_align = 0` ONLY in `S2`, `N2`, `N3` (keeps `S1+N1` weights, overrides, sweep, trial memory).
6. **`zero_train_analogy_probe`:** `S1 + N1a + N1b` trained, then `weights_frozen = 1` throughout `N2` (`0` optimizer steps, `0` persistent writes).
7. **`no_override_ablation` *(Single-Factor)*:** `use_override = 0` ONLY (keeps `B_sweep = 16` and `trial_memory = 1`!).
8. **`no_sweep_ablation` *(Single-Factor)*:** `B_sweep = 0` ONLY (keeps `use_override = 1` and `trial_memory = 1`!).
9. **`no_trial_memory_ablation` *(Single-Factor)*:** `clear_ep_on_trial_reset = 1` ONLY (keeps `use_override = 1` and `B_sweep = 16`!).
10. **`tabular_payout_only_ablation` *(Single-Factor)*:** `use_rew_regression = 0` ONLY (uses per-state empirical mean payouts instead of rank/`cv` ridge regression, keeping `align`, `override`, `sweep`).
11. **`off_policy_lstd_continuation_baseline`:** Replaces immediate-reward regression + undiscounted return backup with direct Boyan (2002) `LSTD(λ)` ($\gamma = 0.98, \lambda = 0.5$) fitted on exploratory trajectory returns.
12. **`tabular_lrta_star_baseline`:** Classical Korf (1990) `LRTA*` + tabular state-reward mean (`use_align = 0`).
13. **`no_replay_ablation` *(Single-Factor)* / `naive_anchor_ablation` *(Single-Factor)* / `destructive_global_update_ablation`:** To keep job count compact (`15` total jobs = `14` arms + `PI05` mid-stream), run:
    - `naive_anchor_only_ablation` (`ewc_mode = 1`, **keeping `use_replay = 1`** — isolates precision-weighted anchor vs. naive overwrite),
    - `no_replay_only_ablation` (`ewc_mode = 0`, **`use_replay = 0`** — isolates cross-scope replay), and
    - `destructive_global_update_ablation` (`use_override = 0, overwrite_canon = 1, ewc_mode = 2` — tests destructive shared-prior mutation on `N4`).
*(Note: `untrained_random_weights_core` runs fast in `< 5 s` as Arm 15 alongside `PI05`, keeping 6-worker wall `< 90 s`.)*

### 5.2 Complete Cost & Quality–Cost Frontier Reporting ([computation-reporting.md](computation-reporting.md))
- Every dev, unit-test, trace, and profile command runs through `experiments/k2_cost_ledger.py` into `runs/phase_k2_dev/dev_ledger.jsonl`.
- Report a complete **quality–cost frontier table** comparing `k2_relmatrix_full`, `symbolic_tabular_planner_baseline`, `fair_adapted_mlp_numeric`, and `tabular_payout_only_ablation` on solve rate, CPU seconds, step latency, and persistent bytes (separating neural parameters, optimizer state, replay, overrides, and reward-regression matrices).

### 5.3 Pre-Committed Pass Bars (`docs/phase-k2-contract.md`, Smoke `seed 785`)

The [approved N3a scoring amendment](phase-k2-contract.md#approved-n3a-scoring-amendment) retains the full-arm competence floor in B4 and keeps both N3a ablation gaps as diagnostics. The clauses below record the original scoring rules. Reports include both scores.

Bars test positive capabilities and single-factor causal contributions without requiring competent baselines (`symbolic_tabular_planner_baseline`, `fair_adapted_mlp_numeric`) to artificially collapse:

1. **`B1` (`S1` + `N1a/b` Foundational Competence, incl. Blocked-First 2-Crate Fix):** `k2_relmatrix_full` achieves `>= 0.90` late solve on `S1` (with 2-crate late solve `>= 0.90`), `>= 0.90` on `N1a`, and `R^2 >= 0.95` stone-value fit on `N1b`.
2. **`B2` (`N2` Out-of-Support Ladder-Length Transfer, $M_2 \in \{7, 10, 13, 16\}$):** Across the `4` unseen `N2` domains (`3` of `4` having held-out lengths $M_2 \ne 10$), `k2_relmatrix_full` achieves **mean Episode-1 (`GK_MAX_VAL`) solve `>= 0.75`**, beating **both** `cold_start_k2` and `no_analogy_ablation` by **`>= 0.40`** on Episode-1 solve, with overall `12`-episode PAR-2 steps **`<= 0.65×`** both controls and Episodes 2–3 (`GK_ATTR`) solve **`>= 0.85`**.
3. **`B3` (`N2` Zero-Training Execution on Held-Out Lengths):** `zero_train_analogy_probe` (`0` optimizer steps and `0` persistent writes in `N2`) achieves **`>= 0.85` overall solve** across `N2` ($M_2 \in \{7, 10, 13, 16\}$).
4. **`B4` (`N3` Single-Factor Override Necessity — `full` vs. `no_override_ablation` with `sweep = 1` kept!):** On **each** of `N3a_modulo_wrap` and `N3b_toxicity_cliff`, `k2_relmatrix_full` achieves **`>= 0.85` late solve** and beats single-factor `no_override_ablation` by **`>= 0.55`**; on `N3c_alchemy_polarity`, `k2_relmatrix_full` achieves **`>= 0.80` late solve** (Trials 3–4 return $\ge 0.75 \times$ oracle).
5. **`B5` (`N3` Orthogonal Single-Factor Mechanism Isolation — Sweep, Trial Memory & Reward Regression):**
   - *Sweep (`B_sweep = 16` vs. `0`, both with `use_override = 1`):* On `N3a_modulo_wrap`, `k2_relmatrix_full` beats single-factor `no_sweep_ablation` by **`>= 0.30`** solve rate or **`<= 0.70×`** PAR-2 steps, and across `N3a/b` (`eps 1–4`) beats `tabular_lrta_star_baseline` (`<= 0.65×` PAR-2 steps);
   - *Trial Memory:* On `N3c_alchemy_polarity`, `k2_relmatrix_full` beats single-factor `no_trial_memory_ablation` by **`>= 0.35`** late solve;
   - *Value Estimation:* Report head-to-head comparison of `k2_relmatrix_full` (ridge reward model + undiscounted search) against both `tabular_payout_only_ablation` (testing reward interpolation value on unharvested tiers/corners) and `off_policy_lstd_continuation_baseline` (`k2_relmatrix_full` `>=` `off_policy_lstd_continuation_baseline` across `N1a + N2 + N3b`, and beats `tabular_payout_only_ablation` on early `N1b` / unharvested-tier value prediction).
6. **`B6` (`N4` Cumulative `K.1-v2 + K.2` Frozen Retention & Protected Priors):** Post-`N3c` frozen evaluation achieves **`>= 0.90`** on **each** of `N4_S1` (with 2-crate puzzles), `N4_S2`, `N4_N1a`, and `N4_N2` (**mean `>= 0.95`**), strictly beating `destructive_global_update_ablation` by **`>= 0.50`** mean `N4` solve; and post-`N3c` live-`self.B` **strictly interior** multi-hop retention ($k = 4..6$ on `N1a` interior targets) holds **`>= 0.90`** (reported alongside clamped-endpoint accuracy, exact table composition `1.000`, `no_replay_only_ablation`, and `naive_anchor_only_ablation`).
7. **`B7` (Honest Frontier vs. `symbolic_tabular_planner_baseline` & `fair_adapted_mlp_numeric`):**
   - `fair_adapted_mlp_numeric` minus `k2_relmatrix_full` late solve `<= 0.10` across `S1, N1a, N2, N3a/b/c`;
   - On recombinant-attribute unseen prototypes (Role A zero-contact generalization), `k2_relmatrix_full` beats `symbolic_tabular_planner_baseline` (`ehash` tabular lookup) on first-contact prediction accuracy by **`>= 0.25`**;
   - On the $M = 12$ held-out interior `(jump2, jump3)` completion probe (`50%` unobserved states), `k2_relmatrix_full` beats raw empirical lookup (`0.00` on unobserved pairs) and is reported head-to-head alongside `fair_adapted_mlp_numeric` and symbolic closure `T_inc^k` (requiring `k2_relmatrix_full >= fair_adapted_mlp_numeric` on held-out interior pairs, with exact gap reported rather than forcing an artificial MLP collapse threshold).
8. **`B8` (Online Step Latency & Bounded Sweeping on 6 Physical Workers):** Under `--workers 6` (`1` thread/worker), `k2_relmatrix_full`, `symbolic_tabular_planner_baseline`, and `fair_adapted_mlp_numeric` achieve **`P50 <= 3.5 ms`** and **`P95 <= 10.0 ms`** across every stage (`all arms P95 <= 15.0 ms`), `max_sweeps_per_step <= 16`, and whole-seed wall time **`<= 180 s`**.
9. **`B9` (`PI05` Budget & Mid-Stream Resume Equivalence):** Raw binary `PI05 < 5.00 MiB`, exact SHA-256 round trip on every stage, and mid-`N3` (`N3a` ep-6 boundary -> `N3a` 6–11 + `N3b`) save/reload continued-learning equivalence `max |Δθ| == 0.0` with identical final state SHA-256.
10. **`B10` (All 5 Architectural Gates & Historical Locks):** `G1–G5` (`verify_k2_architecture`) pass `100%`, all historical SHA-256 locks (`Phase I`, `I.2`, `J`, `K.1` v1 `e7f2b610…`, and **`K.1-v2` `6232f6a2…`**) hold untouched, and `untrained_random_weights_core` makes `inference_calls > 0` on all neural stages.

---

## 6. Execution Sequence for the Agent

1. Implement `experiments/k2_cost_ledger.py` **first** and log every dev, unit-test, trace, and profile command to `runs/phase_k2_dev/dev_ledger.jsonl`.
2. Seed `src/phase_k2_core/` from `src/phase_k_v2_core/` (leaving `src/phase_k_v2_core/` untouched at SHA `6232f6a2…`), implement the context-indexed contact fix, Hamiltonian chain vs. branching-poset order check, length-parametric rank-shift alignment, protected ridge reward model + `R_VALUE` / `ep_chem_ok` overrides, `symbolic_tabular_planner_baseline`, and all single-factor ablations; build `experiments/phase_k2_worlds.py` and `tests/test_phase_k2_dev.py` (`G1–G5`).
3. Validate across **all four** `DEV_SEEDS = (781, 782, 783, 784)` (`--workers 6`). Diagnose and fix structural bugs on dev **before** freezing (without touching `785` or `786–790`). Do **not** alter pre-committed bar formulas after seeing dev results; if any bar proves mathematically flawed, stop for human review before freezing.
4. Complete primary-paper checks in [prior-work.md](prior-work.md) (opening Boyan 2002 / Bradtke & Barto 1996 PDFs if accessible to upgrade `[abstract]`/`[familiar]` tags), aggregate exact dev costs and component byte breakdown from `dev_ledger.jsonl`, freeze `FROZEN_PHASE_K2_CORE_SHA256` in `docs/phase-k2-contract.md` + `experiments/phase_k2_contract.py` on a clean git tree, and commit.
5. Run **Smoke ONLY on `seed 785`**:
   ```bash
   .venv/bin/python experiments/phase_k2_contract.py --mode smoke --workers 6
   ```
   producing `reports/phase-k2-smoke.json.gz` (`mtime=0`) and `reports/phase-k2-smoke-runtime.json`, write `docs/phase-k2-smoke-results.md` (with the full quality–cost frontier including `symbolic_tabular_planner_baseline`), update `docs/experiment-index.md`, and **STOP for human review** (`786–790` untouched).
