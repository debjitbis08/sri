# Phase I.1 — Agent Handover Specification: Vocabulary Expansion & Sequential Competence Acquisition (`src/phase_i_core/`)

> **Document Purpose:** Self-contained, executable architectural & experimental specification (`2026-12-02`) ready to hand directly to an implementing agent.
> **Execution Status:** **Design frozen; no Phase I.1 code or seeds run yet (`smoke seed 530` and `confirm seeds 741–745` remain unused).**
> **Historical Freeze Integrity:** All frozen historical artifacts (`Phases A–G`, `H.1a-v2` `src/general_core/` SHA `e3c3f115...`, and `Phase H-Op` `src/trained_core/` SHA `16bc09a7...` closed in [phase-h-op-boundary-checkpoint.md](phase-h-op-boundary-checkpoint.md) with `seeds 736–740` unburned) remain strictly untouched.

---

## 0. Non-Negotiable Guardrails for the Implementing Agent (Read First)

1. **Zero Hand-Engineered `z_ctx` Features & Single Unified Planner (No Designer Task Partitioning):**
   - `Phase H-Op` (`src/trained_core/`) relied on 48 designer-authored context features (`same_loc`, `linked_loc_target`, `holds_target`, `behind_front_occ`, `same_attr_held_target`, co-located blocker hashes, modifier hashes) and four separate task-family planning procedures (`plan_navigation_wavefront`, `_plan_push_cont_target`, `_plan_clear_barrier_and_reach`, `_plan_maximize_reward`).
   - **`src/phase_i_core/` MUST strip ALL 48 hand-crafted `z_ctx` slots and ALL task-family sub-planners.**
   - The **only** innate non-learned structure permitted in `src/phase_i_core/` is the explicitly disclosed Euclidean unit-step spatial adjacency helper on `coord_fibers` (`derived_rel_same_coord`, `derived_rel_adj_pos`, `derived_rel_adj_neg` in `src/general_core/types.py`). Every higher-order relational concept (`MatchesHeldAttr`, `ClearInDir`, 2-hop compositions), every missing causal state variable, and every multi-step temporal routine (`NavAdjacentAndFace`, `StepPush`, `AcquireWitnessAndApply`, `ProbeAndRepair`) **must be invented online from experience** and executed by **one** `UnifiedBeliefPlanner`.
2. **Domain-ID-Free Continual Agent (No Per-Domain Core Resets, No `set_domain` Hint):**
   - In sequential curricula $D_1 \to D_2 \to \dots \to D_{\text{target}}$, **one unchanged `PhaseICoreAgent` instance** runs across the entire multi-domain episode stream using only `episode_reset()`, `select_action()`, and `observe()`.
   - Never call a harness hint like `agent.set_domain(d)`. Raw symbol namespaces are automatically isolated via `StreamScopeDetector` + `BoundedBOCPDTracker` while shared `Views3` basis geometry and role-lifted vocabulary $(\mathcal{V}_{\text{pred}}, \mathcal{V}_{\text{lat}}, \mathcal{V}_{\text{skill}})$ persist across domains inside a single `< 5 MiB` (`5,242,880 B`) uncompressed checkpoint.
3. **Honest Baselines & Anti-Bypass Discipline:**
   - Do **not** handicap `matched_simple_transition_baseline` (`core_backend="simple_mlp"`) or `history_k_baseline`: report honestly where `DynamicViews3Core` accelerates cross-domain role binding and relational composition vs. where a simpler learned transition model with the same planner and vocabulary-invention loop is competitive.
   - `untrained_random_weights_core` (`freeze_weights=True`, vocabulary invention disabled) must still run full neural inference (`inference_calls > 0` on every track) and collapse near chance, proving planner Python logic never solves tasks without learning.
4. **Strict Freeze Gate, Untouched Adapters & Seed Hygiene:**
   - **Never modify:** `README.md`, `src/general_core/`, `src/trained_core/`, `experiments/adapters/*`, or any historical `docs/` / `reports/` artifacts.
   - **Never read or tune against `experiments/adapters/*` while developing `src/phase_i_core/`** — build and debug exclusively on Dev fixtures in `tests/test_phase_i_core_dev.py` and Tier A worlds in `experiments/phase_i_curricula.py`.
   - Use `.venv/bin/python` with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)`.
   - Lock `src/phase_i_core/` SHA-256 in `docs/phase-i1-contract.md` and `experiments/phase_i1_contract.py`, run **Dev Smoke ONLY on `seed 530`**, and **STOP for review before touching reserved confirmation seeds `741, 742, 743, 744, 745`**.

---

## 1. Prior Work & Local Empirical Foundation (`docs/literature-review.md`)

Full search record and evidence tags (`[read]`, `[abstract]`, `[search summary]`, `[familiar]`, `[derived]`, `[hypothesis]`) are recorded in [prior-work.md](prior-work.md) and [phase-h-op-boundary-checkpoint.md](phase-h-op-boundary-checkpoint.md):

| Mechanism | Primary / Local Source | Established Finding & Known Failure Mode | Phase I.1 Architectural Requirement |
|---|---|---|---|
| **Competence-acquisition evaluation** | **Chollet (2019)** ([arXiv:1911.01547](https://arxiv.org/abs/1911.01547)) **[search summary, familiar]**; [abstraction-learning-principles.md](abstraction-learning-principles.md#L126-L146) **[read]** | Task skill can be bought via designer priors; true generality is skill-acquisition efficiency on novel tasks. Shared containers can fake transfer via block-diagonal partitioning $S = \operatorname{diag}(S_A, S_B)$. | Measure target-domain early-episode `AULC` & `steps_to_first_solve` across `continual_full`, `continual_weights_only_no_vocab`, `incompatible_curriculum_control`, and `cold_start_full`, charging full curriculum compute ([computation-reporting.md](computation-reporting.md)). |
| **Composite predicate invention (`V1`)** | **Konidaris, Kaelbling & Lozano-Pérez (2018)** (*JAIR* 61:215–289) **[search summary]**; **Silver et al. (2023)** ([arXiv:2203.09634](https://arxiv.org/abs/2203.09634)) **[search summary]** | Operator initiation/effect symbols suffice for sound planning; MDL surrogate search invents predicates (`Clear`, witness matching) without human engineering, but unguarded grammars explode combinatorially. | Trigger depth-2 typed combinator search (`ComposeRel`, `WitnessAttrMatch`, `NegatedRoleNeighbor`) **only** on operators with persistent precondition inseparability ($\mathcal{L}_{\text{BCE}} > 0.35$); require $\Delta\text{MDL} \ge 2.5\text{ nats}$, cap `<= 24`, lift over Yoneda roles. |
| **Hidden state-variable invention (`V2`)** | **Littman, Sutton & Singh (2001)** *PSRs* (NeurIPS-01) **[search summary, familiar]**; **McCallum (1996)** *U-Tree* (ICML-96) **[search summary, familiar]** | Hidden state under aliasing can be represented via action-observation *core tests* (PSRs) or history splitting (U-Tree), but naive suffix trees split spuriously on observation noise $\sigma > 0$. | Trigger latent-slot minting **only** when bimodal discrete/jump outcomes persist *after* `V1` spatial/relational search fails ($\max_P \Delta\text{MDL} < 1.0\text{ nat}$, Beta-Binomial log-BF $> 3.0$); bind each $z^{\text{lat}}_k$ to a verified setter or 1-step diagnostic probe; compare against `history_k_baseline`. |
| **Wake–sleep skill library (`V3`)** | **Ellis et al. (2021)** *DreamCoder* ([arXiv:2006.08381](https://arxiv.org/abs/2006.08381)) **[search summary, familiar]**; **Sutton et al. (1999)** *Options* **[familiar]**; **Minton (1988)** **[familiar]**; [phase-d-boundary-checkpoint.md](phase-d-boundary-checkpoint.md) **[read]** | Sleep compression grows reusable abstractions that cut search depth, but unindexed macros cause `5.47×–9.62×` Minton branching blowups. | Upgrade Phase D's confirmed **Gate-1 compiler** (`recurrence >= 3`, `"cf"`-sandbox rollout check, goal-signature indexing, $\text{NetUtil} = \text{SavedExpansions} - \text{Checks} > 0$, `max_skills = 16`, habit-suspension eviction) over Yoneda-role-typed trajectories. |
| **Bilinear `Views3` vs. `SimpleMLP`** | [phase-h-op-boundary-checkpoint.md](phase-h-op-boundary-checkpoint.md) (`seed 527`) **[read]**; **Nickel et al. (2011)** *RESCAL* **[familiar]**; **Dong et al. (2014)** *ER-MLP* **[search summary]** | On `seed 527`, `SimpleMLP` (`0.39 MiB`) matched `Views3` when `z_ctx`/sub-planners supplied structure (`SymbolicAlchemy 179.0 vs. 184.75`), while `Views3` won on `CLUTRR` (`0.980 vs. 0.830`) and conjunctive `(u, v)` preconditions (`DoorKey/BoxPush 1.00 vs. 0.50`). | Retain isomorphic `core_backend ∈ {"views3", "simple_mlp"}` inside `src/phase_i_core/` to test both backends under zero-`z_ctx` continual concept acquisition. |

---

## 2. Core Architecture (`src/phase_i_core/` — `< 5 MiB` Persistent State)

```mermaid
flowchart TD
    RS["Raw RelState (No z_ctx, Disjoint or Recycled IDs)"] --> SA["StreamScopeDetector & RoleSignature Aligner (role_aligner.py)"]
    SA --> BS["BeliefSlotState S_tilde = (S_obs, P_inv(S), b_lat)"]
    BS --> CORE["Dual-Backend Substrate: views3 OR simple_mlp (substrate.py)"]
    CORE --> PLAN["Single UnifiedBeliefPlanner (planner.py)"]
    CORE --> EXP["Residual & Role-Alignment Explorer (explorer.py)"]
    PLAN -->|"Primitive Ops + Goal-Indexed Gate-1 Skills"| ACT["ActionCall"]
    EXP -->|"Prep Prefix + Epistemic / PSR Diagnostic Probe"| ACT
    ACT --> OBS["Observe (S_t, a, S_{t+1}, r, done)"]
    OBS --> UPD["Online Parameter, RoleSignature & Latent Bayes Update"]
    UPD --> SLEEP{"Episode End / Surprise Consolidation"}
    SLEEP -->|"Precondition BCE > 0.35"| V1["V1: concept_inventor.py (Compose / WitnessEq / Clear)"]
    V1 -->|"Still Aliased (max ΔMDL < 1.0, Log-BF > 3.0)"| V2["V2: latent_state_inventor.py (Setter / Diagnostic PSR Var)"]
    SLEEP -->|"Solved Trajectories"| V3["V3: skill_library.py (Gate-1 Lifted Option Compiler)"]
    V1 & V2 & V3 --> LIB["Persistent Role-Typed Vocabulary (V_pred, V_lat, V_skill)"]
    LIB -->|"Zero-Shot Role Binding Across Domains"| BS
```

### 2.1 Continual Stream Isolation & Yoneda Role Alignment (`role_aligner.py`)

1. **`StreamScopeDetector` (Domain-ID-Free Symbol Isolation):**
   - Tracks active raw symbol sets `(act_ids, attr_ids, rel_ids, coord_dims)` at `episode_reset()` plus an online `BoundedBOCPDTracker` over transition surprise rates (`s_surprise`).
   - When the active raw symbol support is disjoint from the current stream scope—or when `BOCPD` detects a structural regime shift ($P(\text{changepoint}) > 0.80$ over $\ge 4$ consecutive surprises on recycled integer IDs)—allocates or re-activates a lightweight `StreamSymbolTable` (`<= 12` cached scopes, `~2 KB` each) mapping raw domain integers to local canonical indices without resetting the shared neural core or persistent concept library.
2. **Empirical `RoleSignature`s (ID-Scrambling-Invariant Structural Typing):**
   - Every local attribute, relation, entity cluster, and primitive operator mode accumulates a normalized empirical interaction signature $\psi \in \mathbb{R}^{16}$ from observed transitions:
     - **Attribute roles:** `EGO_CYCLIC` (focal-only discrete attribute mutated by 0-arg reversible actions), `STATIC_TAG` (per-entity discrete attribute invariant under movement with $|\text{vals}| \ge 2$), `MUTABLE_STATE` (non-focal discrete attribute flipped by interactive actions).
     - **Relation roles:** `SPATIAL_ADJ` (derived `coord_fibers` unit step), `ATTACHMENT_DEG1` (functional out-degree $\le 1$ edge added/deleted by inverse action pair), `CONTAINMENT` (many-to-one shared location node), `REL_GRAPH` (general binary relation).
     - **Operator roles:** `TRANS_SINGLE`, `TRANS_COUPLED`, `EGO_TURN`, `ATTACH_ADD`, `ATTACH_DEL`, `STATE_TOGGLE`, `REWARD_TERMINAL`.
   - Role alignment in a new domain requires only the first few exploratory transitions (`2–6` probes) to match new primitive symbols to existing `RoleSignature` slots via cosine / Hungarian matching (`sim >= 0.80`), immediately unlocking previously invented `RolePredicateSpec`s, `LatentCausalMotif`s, and `DeclarativeSkillSpec`s.

---

### 2.2 Zero-`z_ctx` Dual-Backend Substrate & Belief State (`substrate.py`)

1. **`BeliefSlotState`:**
   - Holds filtered observable state `(entities, focal_entities, alive, pres, disc, z_mean, z_var, base_edges, coord_adj_edges)` **plus**:
     - `active_predicates: frozenset[tuple[int, int, int]]` — materialized instances `(u, pred_slot, v)` of invented predicates $\mathcal{V}_{\text{pred}}(t)$;
     - `latent_beliefs: dict[tuple[int, int], float]` — posterior probabilities $b_t(z^{\text{lat}}_k(e) = 1) \in [0, 1]$ for active invented latent variables $\mathcal{V}_{\text{lat}}(t)$ (`e = -1` for episode-global latent variables);
     - `recent_history: tuple[tuple[int, int], ...]` — optional $k$-step `(canon_act, outcome_bin)` ring buffer ($k = 4$) used **exclusively** by the `history_k_baseline` comparator (`enabled=False` in `PhaseICoreAgent` by default).
2. **`RelationalNeighborhoodPooler` (Replacing `z_ctx[0..47]`):**
   - For any candidate operator mode $m$ evaluated on `(u, v)` (`v = None` for unary/0-arg focal actions; when `coord_fibers` exist and an ego-facing translation mode has already been learned, `v_front` is resolved strictly via that **learned** translation delta, never hardcoded compass math):
     - Builds a compact incidence vector $g(u, v; \tilde{S}_t) \in [0, 1]^{F_{\text{dyn}}}$ strictly from:
       1. Direct base + spatial-adjacency edges between `u` and `v`,
       2. Materialized **invented predicates** `active_predicates` incident on `u` and `(u, v)`,
       3. Active **invented latent beliefs** $b_t(z^{\text{lat}}_k(u)), b_t(z^{\text{lat}}_k(v)), b_t(z^{\text{lat}}_k(-1))$.
     - At $t = 0$ ($\mathcal{V}_{\text{pred}} = \emptyset, \mathcal{V}_{\text{lat}} = \emptyset$), $g(u, v; \tilde{S}_0)$ contains **zero** multi-hop, witness-attribute-equivalence, behind-occupancy, or hidden-state features—so conjunctive/aliased preconditions are genuinely unrepresentable until `V1`/`V2` invent them.
3. **Isomorphic Core Backends (`core_backend ∈ {"views3", "simple_mlp"}`):**
   - `"views3"`: Shared 3-view `DynamicViews3Core` (`d=64, K=4, H=32`, grouped zero-copy SGEMM inference, `(cf, cb)` transpose coupling strictly on binary `relation` slots, tropical 2-hop composition) + `RelationalNeighborhoodPooler` + `DeltaHead` / `SnapHead` + `DAVI` `DistanceMLP` + diagonal Laplace uncertainty.
   - `"simple_mlp"`: Matched-budget `SimpleMLPTransitionCore` (`d=64`, 2-layer GELU MLPs scoring `(E_u, E_v, E_pool, op_emb) -> logit` and `(E_u, E_v, rel_emb) -> logit`, zero shared `d x d` basis `B_h`, zero algebraic transpose $M_r^\top$) sharing the **exact same** `BeliefSlotState`, `RelationalNeighborhoodPooler`, `DeltaHead`/`SnapHead`/`DAVI`, `V1`/`V2`/`V3` engines, `UnifiedBeliefPlanner`, and `PI01` binary serializer.

---

### 2.3 Mechanism `V1` — Composite Relational Predicate Invention (`concept_inventor.py`)

1. **Inseparability Trigger:**
   - Audited during sleep/surprise consolidation for any operator mode $m$ with $n_+ \ge 3$ positive transitions and $n_- \ge 3$ explicit negative (no-op / blocked) transitions whose current precondition negative log-likelihood satisfies $\mathcal{L}_{\text{BCE}}(m \mid \mathcal{V}(t)) > 0.35$.
2. **Typed Depth-2 Combinator Grammar over Existing $\mathcal{V}(t)$:**
   - Candidate predicates $P(u, v)$ are enumerated strictly from relations/attributes already present in the current stream + $\mathcal{V}_{\text{pred}}(t)$:
     - **`ComposeRel(r1, r2)`:** $\exists w:\, r_1(u, w) \land r_2(w, v)$ — discovers 2-hop kinship/graph compositions (`CLUTRR`), location-containment bridges (`at ; contains`), and 2-step directional rays (`adj_dir ; adj_dir` = cell behind `v`!).
     - **`WitnessAttrMatch(r_attach, attr_role)`:** $\exists w:\, r_{\text{attach}}(u, w) \land (\text{disc}_c(w) == \text{disc}_c(v))$ for `STATIC_TAG` / `MUTABLE_STATE` attribute $c$ — discovers key-lock and catalyst-target attribute matching without `z_ctx[10..15]`.
     - **`NegatedRoleNeighbor(r_dir, solid_type_mask)`:** $\neg \exists w \in \tau_{\text{solid}}:\, r_{\text{dir}}(v, w)$ — discovers `Clear(v, dir)` for multi-entity pushing and barrier clearance without `z_ctx[6]`.
3. **MDL Gate & Role-Lifted Promotion:**
   - Computes exact empirical log-likelihood gain across $m$'s stored positive/negative transition witnesses:
     $$\Delta\text{MDL}(P) = \bigl(\text{NLL}(\mathcal{V}(t)) - \text{NLL}(\mathcal{V}(t) \cup \{P\})\bigr) - \lambda_{\text{pred}} \cdot \text{Cost}_{\text{bits}}(P), \qquad \lambda_{\text{pred}} = 0.5.$$
   - Promotes the top candidate $P^*$ iff $\Delta\text{MDL}(P^*) \ge 2.5\text{ nats}$ (`max_invented_predicates = 24`), allocates a predicate slot in `substrate`, and saves a **role-lifted `RolePredicateSpec`** indexed by `RoleSignature`s so $P^*$ binds automatically in subsequent domains once matching roles are observed.

---

### 2.4 Mechanism `V2` — Hidden State-Variable / Causal-Mode Invention (`latent_state_inventor.py`)

1. **Aliasing Trigger (After `V1` Fails):**
   - Fires when operator mode $m$ has persistent bimodal outcomes ($n_+ \ge 3, n_- \ge 3$, $\mathcal{L}_{\text{BCE}} > 0.35$) **AND** `concept_inventor` finds no observable spatial/relational predicate resolving the split ($\max_P \Delta\text{MDL}(P) < 1.0\text{ nat}$). This proves that **identical observable neighborhoods $\tilde{S}_{t_1} \cong \tilde{S}_{t_2}$ yield divergent outcomes** (missing state variable / partial observability).
2. **Operational PSR / U-Tree Hypothesis Search Over Episode Trajectories:**
   - Scans buffered episode trajectories (`<= 32` recent episodes, ephemeral RAM only) containing attempts of $m$:
     1. **`SetterSplit` (Remote / Prior Causal Enabler):** Tests whether prior execution of another operator mode $a_{\text{set}}$ (on an entity of role $\tau_s$, either monotone `executed >= 1` or parity `count mod 2 == 1`) splits $m$'s success probability ($p_{\text{on}} \ge 0.80$ vs. $p_{\text{off}} \le 0.20$) with Beta-Binomial log-Bayes-factor $\ln \text{BF}_{10} > 3.0$.
     2. **`DiagnosticTestSplit` (1-Step PSR Core Test):** Tests whether the outcome $o \in \{0, 1\}$ of a non-destructive probe action $a_{\text{diag}}(v)$ (including a 1-step attempt of $m(v)$ itself!) predicts repeated outcomes of $m(v)$—or whether a partner repair operator $a_{\text{repair}}(v)$ flips $0 \to 1$—within the same episode ($\ln \text{BF}_{10} > 3.0$).
3. **Belief Filtering, Planning Integration & Cross-Domain Motif Transfer:**
   - Mints `LatentVarSpec` $z^{\text{lat}}_k$ (`max_latent_vars = 16`) with prior $p_0 = \hat{P}(z^{\text{lat}}_k = 1 \text{ at } t = 0)$, transition table $T_k(b, a) \mapsto b'$, and observation likelihood $O_k(o \mid z^{\text{lat}}_k, a)$ updated via Bayes' rule on every `observe()`.
   - Exposes $z^{\text{lat}}_k := 1$ as an explicit **abstract effect** of $a_{\text{set}} / a_{\text{repair}}$ and $b(z^{\text{lat}}_k) \ge 0.75$ as an explicit **precondition** of $m$, so `UnifiedBeliefPlanner` chains `[reach(setter), apply(setter), reach(target), apply(m)]` or `[probe(target), conditional_repair(target), apply(m)]` seamlessly.
   - Saves a lifted **`LatentCausalMotif`** `(setter_op_role, setter_target_role, gated_op_role, is_parity_toggle, prior_p0)`: in a new domain $D_{\text{target}}$ with an omitted lock/power/magnetism attribute, a single aliased failure on `gated_op_role` immediately activates candidate `LatentVarSpec` instantiation against unexplored `STATE_TOGGLE` / `REMOTE_MUTATOR` operators in $1\text{–}2$ episodes rather than waiting for full cold-start statistics.

---

### 2.5 Mechanism `V3` — Wake–Sleep Lifted Skill Library (`skill_library.py`)

1. **Sleep-Phase Causal Sub-Trajectory Extraction:**
   - From successful goal/subgoal trajectories, extracts causal operator chains $\pi = (o_1, \dots, o_L)$ ($2 \le L \le 8$) where each step establishes a spatial/orientation/predicate/latent precondition consumed by a subsequent step (e.g., `NavAdjacentAndFace(?target)`, `StepPush(?obj, ?dir)`, `AcquireWitnessAndApply(?lock)`, `ActivateEnablerAndOpen(?door)`, `DiagnoseAndRepair(?obj)`).
   - Lifts entity arguments to `RoleSignature` slots (`?focal`, `?target`, `?witness`, `?enabler`) and computes initiation precondition $\text{Init}_{\mathcal{S}}(\tilde{S})$ and net abstract effect $\Delta_{\mathcal{S}}(\tilde{S})$ (Konidaris et al. 2018).
2. **Phase D `Gate-1` Utility Admission, `"cf"` Verification & Habit Suspension:**
   - Candidate skill $\mathcal{S}$ is admitted (`max_skills = 16`) **iff**:
     1. `recurrence_count >= 3` across distinct start states;
     2. Passes `"cf"`-tagged internal sandbox verification (`>= 0.85` rollout agreement on held-out replay states, zero permanent mutation of committed memory);
     3. Indexed strictly by `(goal_kind, target_role_sig)` so skills are expanded **only** when matching an open goal/subgoal literal;
     4. Maintains positive empirical search-utility EWMA:
        $$\text{NetUtil}(\mathcal{S}) = \text{PrimitiveExpansionsSaved} - \text{SkillEvaluationChecks} > 0,$$
        with automatic eviction/habit-suspension when $\text{NetUtil}_{\text{EWMA}} \le 0$.

---

### 2.6 Single `UnifiedBeliefPlanner` & Residual Explorer (`planner.py`, `explorer.py`, `grounder.py`, `agent.py`)

1. **`UnifiedBeliefPlanner` (`planner.py`):**
   - **One** bounded-memory confidence-priced `WA*` search (`w = 1.35`, expansion cap `N_max = 384`, transposition table cap `C_TT = 512`) handling `"disc_eq"`, `"cont_target"`, `"edge_present"`, and `"maximize_reward"` uniformly over `BeliefSlotState`:
     - **Applicable transitions:** Goal-indexed `Gate-1` abstract skills $\mathcal{O}_{\text{skill}}(t)$ + primitive operator modes $\mathcal{O}_{\text{prim}}(t)$ (`p_hat >= 0.35`, with optimistic unrefuted-goal-entry consistency built into both forward transitions and rollout verification).
     - **Fast incremental simulation:** Tuple/dict delta updates on `(disc, z_mean, base_edges, coord_adj_edges, active_predicates, latent_beliefs)` in $O(|\text{touched}|)$ with zero full-graph Python `deepcopy`.
     - **Epistemic branching for `V2` & continuous reward:** When a goal-relevant operator requires $b(z^{\text{lat}}_k) \ge 0.75$ and $b_t(z^{\text{lat}}_k) \in (0.15, 0.75)$, diagnostic probes transition belief to expected posteriors; for `"maximize_reward"`, search maximizes expected net terminal reward minus step cost over learned reward/displacement operators (`HyperoctahedralBelief` may remain as an optional internal continuous-frame estimator for `TRANS_SINGLE`/`REWARD_TERMINAL` families, or general ridge/belief reward readout, scored through the same `WA*` loop).
     - **Correlated $K^2$ tube gate:** Continuous coordinate plans are verified against shared parameter covariance $K^2 \Sigma_\theta + K \Sigma_{\text{aleat}}$ before execution.
2. **`ResidualAndRoleExplorer` (`explorer.py`):**
   - Plans `π_prep ∘ [a_probe]` (`max_prep_steps <= 14`) prioritizing:
     1. Unprobed primitive actions / unaligned `RoleSignature` slots on a newly entered stream scope (fast 2–5 step cross-domain role grounding);
     2. High-entropy / inseparable operator modes (`0.25 <= H_pred`) to supply clean positive/negative witnesses for `V1` and `V2`;
     3. Active `LatentCausalMotif` candidate setters when an operator exhibits aliased failures in a new domain.
3. **`CrossSituationalPromptGrounder` (`grounder.py`) & `PhaseICoreAgent` (`agent.py`):**
   - Prompt tokens are scoped per `StreamScopeDetector` table so disjoint/recycled token IDs across domains never collide, while resolving `GoalLiteral`s over both observed relations and invented predicates $\mathcal{V}_{\text{pred}}(t)$.
   - `export_persistent_state()` / `import_persistent_state()` (`PI01` uncompressed binary format, `< 5,242,880 B`, exact SHA-256 round-trip) serializes core weights (`views3` or `simple_mlp`), `RelationalNeighborhoodPooler`, `DeltaHead`/`SnapHead`/`DAVI`, stream symbol tables, `RoleSignature`s, and all invented `RolePredicateSpec`s, `LatentVarSpec`s, `LatentCausalMotif`s, and `DeclarativeSkillSpec`s, while flushing ephemeral episode trajectories and optimizer states (`0 B` disk).

---

## 3. Two-Tier Sequential Competence-Acquisition Benchmark

### 3.1 Mandatory Experimental Arms (Evaluated Identically Across Tier A & Tier B)

1. **`continual_full` (`views3` + `V1` + `V2` + `V3`):** Single persistent agent running sequentially $D_1 \to \dots \to D_{\text{target}}$.
2. **`continual_weights_only_no_vocab` (`views3`, `V1=V2=V3=False`):** Same sequential curriculum and parameter updates, **without** predicate, latent-variable, or skill-library invention — isolates explicit **vocabulary expansion** from generic neural warm-starting.
3. **`incompatible_curriculum_control` ($D^\perp_1 \to \dots \to D^\perp_k \to D_{\text{target}}$):** Full agent pre-trained for the **exact same number of episodes and interaction steps** on structurally orthogonal worlds lacking witness-matching, hidden causal enablers, and spatial clearance — rules out generic plasticity/hyperparameter effects ([abstraction-learning-principles.md](abstraction-learning-principles.md#L126-L146)).
4. **`cold_start_full` (`Scratch -> D_target`, `views3` + `V1` + `V2` + `V3`):** Fresh agent starting directly on $D_{\text{target}}$ — measures the exact cross-domain acquisition speedup ($\Delta\text{AULC}$ and `steps_to_first_solve` ratio).
5. **`no_latent_var_invention` (`continual` with `V2=False`):** Verifies that masked-state target tasks genuinely have inadequate initial representations that cannot be solved by observable predicates (`V1`) or macros (`V3`) alone.
6. **`matched_simple_transition_baseline` (`continual` with `core_backend="simple_mlp"` + `V1` + `V2` + `V3`):** Honest representation comparison holding planner, explorer, and `V1–V3` fixed.
7. **`history_k_baseline` (`cold_start` / `continual` with $k=4$ raw history concatenation, `V2=False`):** Cheaper established POMDP/memory alternative for hidden state.
8. **`untrained_random_weights_core` (`freeze_weights=True`, `V1=V2=V3=False`):** Mandatory anti-bypass check.

---

### 3.2 Tier A — Controlled Cross-Domain Curricula (`experiments/phase_i_curricula.py`)

Every stage applies an independent `RelStateScrambler` bijection with disjoint raw ID offsets (except `C1_recycled_ids`, which deliberately reuses overlapping raw IDs `{0..7}` across stages with zero boundary signal):

1. **Curriculum `C1` (`Relational Witness + Hidden Enabler -> VaultHeistWorld`):**
   - `Stage 1` (`D1_GraphCatalyst`, `10` eps, max `30` steps): Non-spatial node-and-edge crafting world where opening a chest requires holding an item matching an unlabelled static attribute (`induces V1: WitnessAttrMatch` + `V3: AcquireWitnessAndApply`).
   - `Stage 2` (`D2_HiddenBeacon`, `10` eps, max `30` steps): Graph/corridor world where the goal chest's `powered ∈ {0, 1}` state is **omitted from `RelState`** (`p_0 = 0.0`) and set to `1` only by activating a remote beacon node (`induces V2: SetterSplit` + `LatentCausalMotif`).
   - `Stage 3` (`D3_OrientedCorridor`, `10` eps, max `35` steps): 2D oriented grid navigation around walls (`induces V3: NavAdjacentAndFace`).
   - **`Target C1` (`VaultHeistWorld`, `16` eps, max `50` steps):** Genuinely new 2D multi-room oriented grid containing distractors, color-coded keys & vaults, **and a masked master power switch (`powered` bit omitted from `RelState`!)**, under completely fresh Alien IDs.
     - *Primary metrics:* Early-episode solve AULC (`Episodes 1–6`), `steps_to_first_solve`, late solve rate (`Episodes 9–16`), and mean planner node expansions per solved episode.
2. **Curriculum `C2` (`Spatial Clearance + Diagnostic PSR Probe -> MagneticCratePushWorld`):**
   - `Stage 1` (`D1_AntipodalSlider`, `10` eps, max `30` steps): 2D translation & obstacle world (`induces ρ_inv` + `V1: ClearInDir`).
   - `Stage 2` (`D2_DiagnosticStone`, `10` eps, max `30` steps): Non-spatial object-processing world where objects carry a **masked `anchored ∈ {0, 1}` bit** (`p_0 = 0.5`) revealed by a 1-step `inspect` probe (or failed `process` attempt) and cleared by `demagnetize` (`induces V2: DiagnosticTestSplit` + `V3: DiagnoseAndRepair`).
   - **`Target C2` (`MagneticCratePushWorld`, `16` eps, max `55` steps):** 2D oriented crate-pushing domain where crates must be pushed around obstacles to target coordinates (`ClearInDir` + `StepPush`), **and half the episodes initialize the crate secretly magnetized (`magnetized` bit omitted from `RelState`!)** until `demagnetize` is applied.
3. **Incompatible Controls (`C1_incompat`, `C2_incompat`) & Unannounced Recycled-ID Stress Test (`C1_recycled_ids`):**
   - `D_perp_1..3` (`30` eps / `950` steps matched to `C1`, `20` eps / `600` steps matched to `C2`): Multi-armed cyclic attribute-painting and random-graph reward worlds lacking witness matching, hidden causal setters, and spatial clearance.
   - `C1_recycled_ids`: Runs `C1` remapping every stage's raw `act_id`, `attr_id`, and `rel_id` back into `{0..7}` without notifying the agent, testing `StreamScopeDetector` + `BOCPD`.

---

### 3.3 Tier B — Continual External Benchmark Stream & Retention Audit (`experiments/phase_i1_contract.py`)

One persistent `PhaseICoreAgent` runs sequentially across existing `< 120` LOC AST-audited adapters (leaving all files in `experiments/adapters/` untouched; `HiddenLockWrapper` wraps the emitted `RelState` inside `phase_i1_contract.py` to alias MiniGrid door `locked` and `closed` values into a single `closed` code!):

1. **`Stage B1` — `CLUTRR` (`train k=2,3` up to `500` each $\to$ `eval k=3..6` `200` stories):** Induces 2-hop composition predicates (`V1`) and trains relational operators (`views3` vs. `simple_mlp`).
2. **`Stage B2` — `Alien-AlchemyCraft` (`10` eps):** Induces attachment/crafting operators and multi-step preparation (`V1 + V3`).
3. **`Stage B3` — `MiniGrid-Unlock` (`10` eps):** Induces oriented navigation + key-door attribute matching **with zero `z_ctx[10..15]`** (`V1 + V3`).
4. **`Stage B4` — `Alien-BoxPush` (`10` eps):** Induces `ClearInDir` + oriented `StepPush` **with zero `_plan_push_cont_target`** (`V1 + V3`).
5. **`Stage B5` — Held-Out External Target Tasks (Measuring Acquisition Speed vs. `cold_start_full` & Controls):**
   - **`Target B5a` — Clean `MiniGrid-DoorKey-5x5` (`12` eps):** Measures early acquisition (`Episodes 1–4` solve rate) and late solve (`Episodes 7–12`) without `z_ctx`.
   - **`Target B5b` — `HiddenLock-DoorKey-5x5` (`12` eps, door `locked` vs. `closed` masked in `RelState`):** Tests online `V2` hidden-lock invention combined with Stage B1–B4 skills (`pickup key -> unlock` vs. `open`).
   - **`Target B5c` — `BabyAI-PickupLoc` (`16` eps):** Tests scoped cross-situational grounding + spatial skill reuse.
   - **`Target B5d` — Official `SymbolicAlchemy` (`6` eps × `10` trials):** Evaluates reward across `Episodes 3–6` (`eval`) and early-episode learning (`Episodes 1–2`).
6. **`Stage B6` — Post-Stream Frozen Backward Retention Audit:**
   - Freeze weights and vocabulary (`freeze_weights=True`) at the end of `Stage B5` (`< 5 MiB` single checkpoint) and re-evaluate on held-out episodes of `CLUTRR` (`200` stories), `AlchemyCraft` (`4` eps), `Unlock` (`4` eps), and `BoxPush` (`4` eps), reporting `retention_ratio = post_stream_score / stage_end_score`.

---

## 4. Pre-Run Computation & Storage Specification (`docs/computation-reporting.md`)

### 4.1 Dimensions, Solver Caps & Theoretical Complexity

- **Core dimensions:** `d = 64`, `K = 4`, `H = 32` (`views3`, `V = 3` views) vs. `d = 64` 2-layer GELU MLPs (`simple_mlp`), `F_dyn <= 48` dynamic predicate/latent pooler inputs, `delta_dim = 6`, `float32`.
- **Vocabulary caps:** `max_invented_predicates = 24`, `max_latent_vars = 16`, `max_skills = 16`, `max_stream_scopes = 12`.
- **Planner & consolidation bounds:** `UnifiedBeliefPlanner` `WA*` (`w = 1.35`, `N_max = 384` expansions, `C_TT = 512`), consolidation `20` AdamW steps (`lr = 0.018`), `CLUTRR` `65` AdamW steps (`lr = 0.025`).

| Phase | Algorithm | Time Complexity | Peak RAM Workspace |
|---|---|---|---|
| **Construction** | Seeded init (`views3` or `simple_mlp` + `Pooler`/`Delta`/`Snap`/`DAVI`) | $O(V H d^2)$ (`views3`) / $O(d^2)$ (`mlp`) | `< 2.0 MiB` |
| **Online Step (`observe`)** | Incremental `coord_fibers` $O(|\text{moved}|\cdot N)$ + active predicates $O(|\mathcal{V}_{\text{pred}}| N)$ + `V2` Bayes update $O(|\mathcal{V}_{\text{lat}}|)$ + fast SGD | $O(V K H d^2 + |\mathcal{V}_{\text{pred}}| N)$ | `< 0.8 MiB` |
| **Sleep Consolidation (`V1+V2+V3`)** | `20` AdamW replay steps + conditional `V1` depth-2 combinator MDL scan + conditional `V2` trajectory BF scan + `V3` Gate-1 `"cf"` verification | $O(S V U K H d^2 + |\mathcal{R}|^2 |W| + |\tau| |\mathcal{O}|)$ | `~6.0 MiB` transient |
| **Inference (`select_action`)** | Goal-indexed `WA*` (`<= 384` nodes) + grouped zero-copy SGEMM / MLP batch scoring | $O(N_{\text{exp}} + U_{\text{uniq}} V K d^2)$ | `< 0.6 MiB` |

### 4.2 Persistent vs. Ephemeral Byte Budget & Amortization Accounting

- **Persistent `PI01` Uncompressed Binary Checkpoint (`< 5,242,880 B` cap across the ENTIRE sequential stream):**
  - `views3` core + `Pooler` + `DeltaHead`/`SnapHead` + `DAVI`: `~1.86 MiB` (`simple_mlp`: `~0.45 MiB`);
  - Active operator/predicate slot codes + Laplace diagonal covariances (`<= 96` total slots across stream): `<= 300 KB`;
  - `<= 12` `StreamSymbolTable`s + `RoleSignature`s (`<= 32 KB`) + `<= 24` `RolePredicateSpec`s (`<= 2 KB`) + `<= 16` `LatentVarSpec`/`LatentCausalMotif`s (`<= 3 KB`) + `<= 16` `DeclarativeSkillSpec`s (`<= 8 KB`);
  - **Total persistent footprint after full 5-stage sequential stream:** **`<= 2.25 MiB`** (`< 5.00 MiB`), `0 B` raw episode buffers or optimizer states retained on disk.
- **Mandatory Two-Way Cost Reporting (`reports/phase-i1-*-runtime.json`):**
  1. **Marginal Target Cost:** Episodes, environment steps, planner expansions, and wall/CPU seconds spent **on $D_{\text{target}}$**.
  2. **Curriculum-Amortized Cost:** `total_cost(Q) = source_curriculum_cost + sleep_invention_cost + Q * marginal_target_cost` across $Q \in \{1, 3, 5\}$ target deployments, alongside any dev/smoke tuning iterations.

---

## 5. Pre-Committed Pass Bars (`seed 530` Stop-Gate $\to$ `seeds 741–745` Confirmation)

1. **Tier A Cross-Domain Competence Acquisition & Hidden-State Invention (`VaultHeistWorld` & `MagneticCratePushWorld`):**
   - `continual_full` beats `cold_start_full`, `continual_weights_only_no_vocab`, **and** `incompatible_curriculum_control` on **early-episode AULC (`Episodes 1–6`) by `>= +0.25`** on both `C1` and `C2`;
   - `continual_full` reduces **`steps_to_first_solve` on $D_{\text{target}}$ by `>= 2.0×`** relative to `cold_start_full` and `incompatible_curriculum_control`;
   - Late solve rate (`Episodes 9–16`) on masked-state `VaultHeistWorld` and `MagneticCratePushWorld` reaches **`>= 0.75`**, whereas `no_latent_var_invention` (`V2=False`) scores **`<= 0.35`** (confirming genuine initial representation inadequacy).
2. **Tier B Continual External Stream, Honest `Views3` vs. `SimpleMLP` Split & Backward Retention:**
   - One persistent zero-`z_ctx` `PhaseICoreAgent` across `Stage B1–B5` achieves:
     - `CLUTRR` unseen `k=3..6` **`>= 0.85`** (and `views3` beats `simple_mlp` on `k=5..6` compositional accuracy);
     - `DoorKey-5x5` and `HiddenLock-DoorKey-5x5` early acquisition (`Episodes 1–4` solve rate) beats `cold_start_full` by **`>= +0.20`**, with late solve **`>= 0.70`** (`AlchemyCraft`, `Unlock >= 0.70`, `BoxPush`, `PickupLoc >= 0.60`, `SymbolicAlchemy >= 165.0`);
     - **`Stage B6` Backward Retention:** Frozen post-stream checkpoint retains **`>= 0.90`** of initial stage-end performance across `CLUTRR`, `AlchemyCraft`, `Unlock`, and `BoxPush`.
3. **Anti-Minton, Stream-Shift Invariance, Latency & Footprint Gates:**
   - Unrelated-domain Minton branching ratio **`<= 1.10×`** (`Gate-1` skill indexing);
   - Unannounced recycled-ID slice (`C1_recycled_ids`) retains **`>= 90%`** of disjoint-ID `C1` target solve rate;
   - Uncontended single-thread CPU P50 `select_action` latency **`<= 8.0 ms/step`** across all tracks (`--workers 3` max on 6 physical cores);
   - Total persistent state after full sequential curriculum **`< 5,242,880 B`** with `roundtrip_sha_exact == True`; `untrained_random_weights_core` collapses by **`>= +0.40`** with `inference_calls > 0` on every track.

---

## 6. Step-by-Step Implementation & Execution Checklist for the Agent

1. **Implement `src/phase_i_core/` (`__init__.py`, `role_aligner.py`, `substrate.py`, `concept_inventor.py`, `latent_state_inventor.py`, `skill_library.py`, `planner.py`, `explorer.py`, `grounder.py`, `agent.py`):**
   - Verify zero imports or edits of `experiments/adapters/*` during core development, zero `z_ctx` hardcoded features, and single `UnifiedBeliefPlanner`.
2. **Implement Tier A Curricula & Dev Mechanistic Suite (`experiments/phase_i_curricula.py`, `tests/test_phase_i_core_dev.py`):**
   - Test `V1` (`ComposeRel`, `WitnessAttrMatch`, `NegatedRoleNeighbor`), `V2` (`SetterSplit`, `DiagnosticTestSplit`), `V3` (`Gate-1` utility + `"cf"` sandbox + anti-Minton check), `StreamScopeDetector` on recycled IDs, `views3` vs. `simple_mlp`, `PI01` round-trip SHA-256, and `<= 8.0 ms` P50 latency.
   - Run `.venv/bin/python -m unittest tests/test_general_core_dev.py tests/test_phase_h1a_adapters_and_freeze.py tests/test_phase_i_core_dev.py` until `100%` green.
3. **Implement Contract Runner & Freeze Contract (`experiments/phase_i1_contract.py`, `docs/phase-i1-contract.md`):**
   - Lock `FROZEN_PHASE_I_CORE_SHA256`, `FROZEN_GENERAL_CORE_SHA256`, and `FROZEN_TRAINED_CORE_SHA256`, verify all four adapter AST/LOC audits pass untouched, and commit cleanly so `git_at_start.dirty == false`.
4. **Run Fresh Dev Smoke on `seed 530` ONLY:**
   - Execute `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/phase_i1_contract.py --mode smoke --workers 3`, producing `reports/phase-i1-smoke.json.gz` (`mtime=0`) and `reports/phase-i1-smoke-runtime.json`.
   - **STOP IMMEDIATELY after `seed 530` smoke for human review** — do **NOT** run confirmation seeds `741–745` until `seed 530` receipts and invented vocabulary dumps are reviewed and approved.
