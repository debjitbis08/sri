# Phase H — Architectural Reset Specification: Frozen-Core Small General Intelligence

> **Document Purpose:** Pre-implementation technical design & review specification (`2026-12-01`, rev. 3 closing the five planner, abstraction, scope/uncertainty, unrealizability, and instruction-grounding gaps).
> **Execution Status:** **No Phase H code or experiments have been run.** This specification resolves adversarial technical review findings *before* committing to Milestone H.1 implementation or freezing any new contract.
> **Historical Artifacts:** All frozen Phase A–G contracts, implementations, and reports (`seeds 706–735`) remain strictly untouched.

---

## 1. Executive Summary & Honest Diagnosis of Phase G

### 1.1 What Phase G Actually Achieved (and Where It Hit a Wall)
Across Phases A–G (`seeds 706–735`), this project built a clean, bit-exact, reproducible codebase with strong seed hygiene, verified `< 5 MiB` serialized deployment state (`3.64–3.65 MB`), real `ParseSlate` linguistic routing, preserved Horn meta-rules (`118` rules including 2/3-hop `is_a*`), and validated execution on official DeepMind `SymbolicAlchemy` (`86.5%–89.6%` of a proven exact optimal oracle).

However, independent audits ([independent review](phase-g-independent-review.md), [corrections review](phase-g-corrections-review.md), and a second line-by-line audit) plus our own adversarial review of Scope C-v2 (`e7eacf3`) expose a **fundamental architectural ceiling**:

1. **Per-benchmark solvers instead of one general learner:** Every external benchmark in Phase G received its own bespoke task-family solver:
   - `CLUTRR` → sparse perceptron + Kruskal MST + binary Horn inducer;
   - `StepGame` → separate sparse perceptron + `{-1, 0, +1}^d` sign-cone algebra solver;
   - `BabyAI` → separate sparse perceptron + MiniGrid-schema affordance learner (`(3,6)` carried slot, `(3,5)` front cell, mod-4 compass) + custom 2D A\* planner with 4 hand-coded subgoal executors;
   - `SymbolicAlchemy` → per-episode additive displacement + ridge estimator + custom Pareto/B&B DP solver.
2. **Passive neural core:** `DynamicViews3Core` (`~1.8 MB`, half the `< 5 MiB` budget) is **never queried** to solve CLUTRR, StepGame, BabyAI, or Alchemy.
3. **Specific Scope C-v2 (`e7eacf3`) weaknesses explicitly acknowledged (not patched into a Scope C-v3 whack-a-mole):**
   - Stage 2 & Stage 3 `DynamicViews3Core` continual-learning triples in `phase_g_unified_v2_agent.py` were synthetic block/grid templates rather than real CLUTRR/StepGame graphs, and the no-replay ablation ran at `lr=0.04` vs. `lr=0.025` for replay.
   - Alchemy's `matched_no_evoi_greedy` baseline (`~65` reward) skipped all probing on an empty transition table and therefore never dipped a single stone across 10 trials (making `matched_fixed_k_explore` at `205–235` the only truly matched comparator in `e7eacf3`).
   - `export_deployment_state()` omitted the nonlinear (`nl`) `SensoryFrobeniusAdapter`'s `W1, b1, W2, b2` weights (`~25 KB`), and `verify_serialization_roundtrip()` did not reload `DynamicViews3Core` to check `score_pair` bit-identity.
   - Four Scope C-v2 tracks honestly finished `REJECTED` (`U1_v2 1/5`, `U6_v2 3/5`, `U3_v2 4/5`, `U4_v2 4/5`).

### 1.2 Two Traps to Avoid in Phase H
1. **Trap 1 — Patching per-benchmark solvers (`Scope C-v3`):** Fixing the four Scope C-v2 defects would yield a cleaner modular benchmark suite, **not** a general intelligence.
2. **Trap 2 — Either brute-force `RelState` A\* OR unverified hand-wavy shortcuts:**
   - Primitive-tick state-space A\* blows up exponentially ($O(b^L)$) and stalls on CPU Python graph cloning ([conflict-search-v1](conflict-search-v1-results.md), [cpu-efficiency-design-constraint.md](cpu-efficiency-design-constraint.md), [architecture-and-next-directions.md §3.1](architecture-and-next-directions.md#31-choosing-what-rules-to-follow-given-an-objective)).
   - Conversely, naive domain contraction (`AC-3`) + position-only wavefronts **without** causal-link ordering/threat protection and **without** a formal mode-abstraction soundness & refinement criterion (`CG + CEGAR`) either fails to order supporting actions (`reach key ≺ pickup ≺ reach door ≺ unlock`) or plans impossible routes when orientation, inventory, switches, or movable obstacles matter.

### 1.3 The Phase H Reset Principle
> **Frozen-Core Zero-New-Solver Rule:** Build **ONE** compact core (`src/general_core/`, `< 5 MiB` total retained plastic state on CPU) converting learned transition rules into reliable plans via **(i) an orthogonal `Scope × Uncertainty` world model with explicit unrealizability recovery**, **(ii) `SNLP` causal-link partial-order planning + `CG/CEGAR`-verified mode wavefronts**, **(iii) version-space `EC²` active probing**, and **(iv) cross-situational prompt-to-goal grounding**. Develop it exclusively on minimal toy worlds, **SHA-256 freeze it before touching evaluation benchmarks**, and evaluate on structurally diverse **unseen domains** via dumb `< 120`-LOC stateless I/O adapters — **zero** per-benchmark solvers, **zero** affordance templates, **zero** reward formulas, and **zero** domain-conditioned branches.

---

## 2. Prior Work, Local Empirical Grounding & Theoretical Predictions

Literature review conducted `2026-12-01` per [literature-review.md](literature-review.md) and recorded in [prior-work.md](prior-work.md). Evidence tags follow repository convention (`[read]`, `[abstract]`, `[search summary]`, `[familiar]`, `[derived]`, `[hypothesis]`).

| Phase H Mechanism | Established Method & Primary / Local Source | What Theory / Prior Work Predicts | Known Failure Modes | Phase H Mitigation / Acceptance |
|---|---|---|---|---|
| **Operational generality protocol** | **Chollet (2019)**, *On the Measure of Intelligence* ([arXiv:1911.01547](https://arxiv.org/abs/1911.01547)) **[abstract, familiar]** | Skill bought via domain-specific priors ≠ intelligence; generality is skill-acquisition efficiency on unseen tasks under fixed, explicitly disclosed priors. | Hidden prior leakage inside adapters (e.g., filtering `empty` before scrambling) or core tuning on eval tasks. | Pre-eval **Freeze Gate** (SHA-256 lock on `src/general_core/`), `< 120` LOC AST-audited adapters (§3.2), and **raw-boundary Alien-ID scrambling**. |
| **Lifted transition learning, scope separation & unrealizability recovery** | **Pasula, Zettlemoyer & Kaelbling (2007)** (JAIR 29:309–352) **[abstract]**; **Chitnis et al. (2022)**, *NSRTs* ([arXiv:2105.14074](https://arxiv.org/abs/2105.14074)) **[abstract]**; **Cropper & Dumančić (2022)**, *Popper* (JAIR 74:765–850) **[abstract, familiar]** | Lifted `(precond -> Δ)` operators generalize across object counts; failure-driven specialization prunes over-general hypotheses rapidly. | (1) 1-literal greedy FOIL myopia misses existential chains (`∃?k: holds ∧ eq_col`); (2) fixed variable/hop bounds cause **unrealizability**, making normalized posteriors overconfident on the least-wrong rule; (3) mixing persistent rules with episodic bindings causes drift or amnesia. | Orthogonal **`{PERSISTENT, EPISODIC} × {COMMITTED, UNCERTAIN}`** matrix (§4.1.3); explicit **null model $h_0$** + 2-literal lookahead & local scope widening when $w_0 > \tau_{\text{null}}$ (§4.1.4). |
| **Causal-link ordering + `CG/CEGAR` mode wavefronts** | **McAllester & Rosenblitt (1991)**, *Systematic Nonlinear Planning (SNLP)* (AAAI-91:634–639) **[search summary]**; **Helmert (2006)**, *Fast Downward / Causal Graph* ([doi:10.1613/jair.1705](https://doi.org/10.1613/jair.1705)) **[search summary]**; **Seipp & Helmert (2018)**, *Cartesian CEGAR* ([doi:10.1613/jair.1.11217](https://doi.org/10.1613/jair.1.11217)) **[search summary]**; local **[read]**: [Track 1c](memory-interface-v6-track1c-contract.md), [Track 1b](memory-interface-v6-track1b-contract.md) | `AC-3` binds variables; `SNLP` selects supporting actions, orders steps, and resolves clobbering threats (`promote/demote`); Causal-Graph SCCs identify coupled mode tuples `(coord, dir)`; `CEGAR` refines abstractions only on concrete counterexamples. | (1) Omitted mode variables yield spurious paths or false `UNSAT`; (2) adding *all* omitted variables recreates full-state $O(b^L)$ blowup; (3) `SNLP` branches if low-level walks are planned as individual causal steps. | Delegate intra-SCC reachability to bit/tensor **Mode-Bridge wavefronts**; verify paths concretely (`O(|π|)`), routing blocked clamped guards to `SNLP` open conditions and co-mutated variables to `CEGAR` up to cap $M_{\max} = 1{,}024$ (§4.2). |
| **Cross-situational instruction-to-goal grounding** | **Siskind (1996)** (*Cognition* 61:39–91) **[search summary]**; **Fazly, Alishahi & Stevenson (2010)** ([doi:10.1111/j.1551-6709.2010.01104.x](https://doi.org/10.1111/j.1551-6709.2010.01104.x)) **[search summary]**; **Xu & Tenenbaum (2007)** **[abstract]** | Incremental probabilistic alignment across episodes maps tokens to unary properties, binary relations, and goal predicates under referential ambiguity without annotated parses. | (1) Delayed terminal reward obscures which step/object satisfied the prompt; (2) relational phrases (*"box left of blue key"*) are non-bag-of-words (`arg0` vs. `arg1` asymmetry). | Credit terminal event signature $\mathcal{E}_T$ at $r_T > 0$; align tokens to typed `{GoalPred, UnaryProp, RelMod}` schemas; split spans around `RelMod` pivot tokens to bind `?q0` vs. `?q1` (§4.1.5). |
| **Yoneda operator-response typing & Wake-Sleep guidance** | Local **[read]**: [types from geometry v1](set-types-geometry-v1-results.md), [Track 2a](memory-interface-v6-track2a-contract.md), [conflict-loop-v1](conflict-loop-v1-results.md); **Ellis et al. (2021)**, *DreamCoder* ([arXiv:2006.08381](https://arxiv.org/abs/2006.08381)) **[abstract, familiar]** | Empirical operator-response signatures recover latent entity/action types invariant to ID scrambling; Wake-Sleep compression + neural priors cut search depth. | Idle sidecars waste MiB budget (Phase G); unpruned macros cause `5.47×` Minton blowup ([Track 1b](memory-interface-v6-track1b-contract.md) **[read]**). | Use Yoneda response profiles inside variable/domain filtering; enforce MDL/utility pruning + mandatory **ON vs. OFF CPU/accuracy ablation** (§4.4). |
| **Active hypothesis-splitting probing** | **Golovin & Krause (2011)**, *Adaptive Submodularity / EC²* ([arXiv:1003.3967](https://arxiv.org/abs/1003.3967)) **[abstract, familiar]**; **Mitchell (1982)** Version Spaces **[familiar]** | Adaptive-greedy splitting of competing `XOR` hypotheses achieves logarithmic-factor query efficiency without hand-tuned `0.95/0.05` constants. | Confidently wrong probing when true rule lies outside $\mathcal{H}$ (unrealizability) or if `OR` modes are treated as `XOR`. | Probe strictly over `UNCERTAIN` `XOR` beams when $w_0 \le \tau_{\text{null}}$; halt `EC²` and trigger language-expansion / abstention recovery if $w_0 > \tau_{\text{null}}$ (§4.3). |

---

## 3. Universal Representation (`RelState`) & Anti-Smuggling Adapter Contract

### 3.1 Exact `RelState` & `GoalLiteral` Schema
Every environment, dataset, or task communicates with `src/general_core/` exclusively through one immutable, domain-agnostic attributed relational graph:

```python
@dataclass(frozen=True)
class ActionCall:
    act_id: int                   # opaque discrete action/operator ID
    args: tuple[int, ...] = ()    # optional opaque entity IDs targeted by the action

@dataclass(frozen=True)
class GoalLiteral:
    # Domain-agnostic goal constraint. Negative ent IDs (-1, -2, ...) denote
    # existential query variables (?q0, ?q1) bound jointly via AC-3 + SNLP!
    kind: str                     # "disc_eq" | "cont_target" | "edge_present" | "maximize_reward"
    src: int                      # concrete ent_id >= 0 or query var < 0
    key: int                      # opaque attr_id, fiber_id, or rel_id
    target: int | tuple[float, ...]
    dst_is_entity: bool = False   # True when `target` (int) is another entity / query var (for "edge_present")

@dataclass(frozen=True)
class RelState:
    entities: tuple[int, ...]                            # opaque entity IDs (stable within an episode)
    disc_attrs: dict[int, dict[int, int]]                # ent_id -> {opaque_attr_id: opaque_int_val}
    cont_attrs: dict[int, dict[int, tuple[float, ...]]]  # ent_id -> {opaque_fiber_id: R^m vector}
    edges: frozenset[tuple[int, int, int]]               # {(src_ent, opaque_rel_id, dst_ent)}
    coord_fibers: tuple[int, ...] = ()                   # which fiber_ids carry spatial/metric coords
    focal_entities: tuple[int, ...] = ()                 # controllable body IDs when unparameterized actions exist
    available_actions: tuple[ActionCall, ...] = ()       # legal primitive action calls in this state
    goal: tuple[GoalLiteral, ...] = ()                   # explicit structural goal or ("maximize_reward", ...)
    prompt_tokens: tuple[int, ...] = ()                  # ordered raw opaque token IDs (disjoint vocab from attrs!)
    goal_satisfied: bool | None = None                   # terminal goal indicator from env
```

**Design invariants:**
1. **Mental derived-relation closure (`coord_fibers`):** `src/general_core/` maintains derived axis-offset relations (`adj_axis_k_pos/neg`, `eq_axis_k`) for `coord_fibers` **inside both real ingestion and mental transition prediction**, so multi-step plans never see stale adjacency edges. This Euclidean axis-offset helper is explicitly disclosed as a **domain-general spatial core-knowledge prior** (Chollet 2019).
2. **Disjoint token vocabulary (`prompt_tokens`):** `prompt_tokens` live in an ordered sequence of opaque token IDs **strictly disjoint from `disc_attrs` IDs/values** — never compared by raw integer equality, and scrambled independently under `RelStateScrambler`.

### 3.2 The Dumb I/O Adapter Boundary (Auditable Bright Line)

| Allowed in an I/O Adapter (Pure Translation) | Strictly Forbidden in an I/O Adapter (Domain Smuggling) |
|---|---|
| Emit one `entity` per observable object/stone/potion/non-background cell, omitting at most a declared uniform background tuple *after* raw channel scrambling. | Tagging semantic roles (`is_key`, `is_door`, `is_wall`, `is_passable`, `is_pickupable`, `is_agent_goal`) or checking `OBJECT_TO_IDX['empty']`. |
| Attach raw observable discrete attributes and raw continuous numeric vectors (e.g., `(x, y)` from `FullyObsWrapper`, raw stone features, raw cell channels). | Pre-computing task features (`same_color`, `manhattan_dist_to_goal`, `is_unlocked`, `dot(v, dp)`, custom mod-4 compass math). |
| Mark `coord_fibers` and pass raw ordered `prompt_tokens` (whitespace-tokenized integer IDs) or `"maximize_reward"`. | Parsing `mission` strings into `GoalLiteral`s inside the adapter, or writing domain-specific spatial/locative predicates. |
| Translate `ActionCall(act_id, args)` directly into ONE primitive `env.step(...)` call and return raw `reward, done`. | Implementing macros, pathfinding, collision checks, action masking, or peeking at `env.unwrapped` / hidden simulator ASTs. |

**Enforced mechanical checks on every adapter:**
1. **LOC & AST budget:** `< 120` lines of pure translation code; static AST check forbids search loops, simulator internals, and benchmark enum constants.
2. **Raw-Boundary Alien-ID Scrambling (`RelStateScrambler`):** Applies independent random bijections to `act_id`, `attr_id`, raw discrete `attr_val` (**before** background omission!), `rel_id`, `prompt_tokens`, and signed coordinate axis permutations — requiring **`0.000` solve/reward delta**.

---

## 4. Core Architecture (`src/general_core/`): Four Integrated Engines

### 4.1 Engine 1 — `OrthogonalRuleAndGoalInducer`

Replaces all four Phase G bespoke learners with one unified transition, type, and prompt-goal learner addressing **multi-mode actions, orthogonal persistence vs. uncertainty, unrealizability recovery, and delayed-reward prompt grounding**:

#### 4.1.1 Outcome Clustering & Default-Compact Variable Lifting
Given `(S_t, a(args), S_{t+1}, r_{t+1}, done)`:
1. **Cluster Distinct Effect Modes First (`OR` separation):**
   - Extract `Δ_disc`, `Δ_edges`, `Δ_entities`, and `Δ_cont`.
   - Partition non-empty transitions of `act_id` by **discrete effect signature + clustered `Δ_cont` mode** (online thresholded clustering so North `(+0,-1)`, South `(+0,+1)`, East `(+1,0)`, West `(-1,0)` immediately form 4 distinct effect modes rather than averaging to `(0, 0)`). Discrete orientations (`dir`) are modeled as pure unordered state transitions (`dir == d_a -> dir := d_b`), requiring zero `mod 4` math.
   - Empty deltas (`Δ = ∅`) are recorded as **blocked/no-op counterexamples** against any active rule for `act_id` whose preconditions matched `S_t`.
2. **Yoneda Operator-Response Typing:** Each entity and `(attr_c, val_v)` pair maintains an empirical interaction signature $\psi$ (which `(act_id, mode)` transitions it undergoes, enables as an attachment, or blocks as a neighbor), grouping equivalent symbols into latent types ([set-types-geometry-v1](set-types-geometry-v1-results.md) **[read]**).
3. **Default Focused Lifting (`≤ 6` vars, `≤ 2` hops — expandable under §4.1.4!):**
   - Root variables: `V_core = list(args) ∪ touched_entities(Δ) ∪ focal_entities(S_t)` (guaranteeing bound variables even when `args = ()` and `Δ = ∅`).
   - Default neighborhood: up to **2-hop functional/sparse edges** from `V_core` (`?door ←adj— ?focal —holds→ ?tool`), capped at `6` variables and `32` Yoneda-ranked candidate literals (`disc(?vi, c)==v`, cross-entity `disc(?vi, c)==disc(?vj, c)`, `edge(?vi, r, ?vj)`, and continuous support box `cont(?vi, f) ∈ [lo, hi]`).

#### 4.1.2 Two-Literal Specialization (Solving FOIL Myopia)
Pure 1-literal greedy specialization fails when introducing a witness variable `?tool` (`edge(?focal, holds, ?tool)`) gives zero discrimination until paired with a constraint on `?tool` (`disc(?tool, col) == disc(?door, col)`). Whenever a rule matches a negative counterexample, Engine 1 evaluates **1-literal additions AND connected `(edge_intro(?vi, r, ?vk) ∧ prop(?vk, ...))` 2-literal pairs** that hold on positive witnesses and fail on the counterexample.

#### 4.1.3 Orthogonal `Scope × Epistemic Status` Knowledge Matrix ($2 \times 2$)
Persistence scope and epistemic certainty are represented as **two independent dimensions** (never conflating uncertain persistent laws with certain temporary episode facts):

| | **`COMMITTED`** *(Verified `OR` rule / deterministic fact; exploited directly by planner)* | **`UNCERTAIN`** *(Competing `XOR` Version Space $\mathcal{H}_+ = \{h_0, h_1, \dots, h_M\}$; target of `EC²` prober)* |
|---|---|---|
| **`PERSISTENT`** *(Cross-episode; retained across `episode_reset()` & serialized inside `< 5 MiB`)* | Confirmed universal domain mechanics, Yoneda types, cross-situational lexicon, & reward weights (e.g., 4 compass move rules, unlocked door toggle, Alchemy cube bounds & reward law). | Underdetermined cross-episode hypotheses whose disambiguation was incomplete when prior episodes ended (e.g., *"requires ANY held tool"* vs. *"requires `eq_col(?tool, ?door)`"*). **Serialized & carried forward across episodes!** |
| **`EPISODIC`** *(Within-episode working memory; `0` disk bytes; cleared on `episode_reset()`)* | Episode-specific bindings already verified in the *current* episode (e.g., *"in Episode 5, potion color `c=2` shifts `x += +1`"*). Exploited with **zero redundant re-probing** until episode end, then cleared. | Fresh episode-local unknowns initialized at `episode_reset()` from a `PERSISTENT` latent-parameter schema (e.g., unprobed potion-color $\to$ axis shifts at step 0 of Episode 5, or ambiguous prompt targets). |

**Explicit lifecycle transition laws:**
- **Promotion (`UNCERTAIN → COMMITTED`, preserving Scope):** Candidate $h^*$ promotes when $n_{\text{hit}} \ge n_{\min}$, $\text{MDL}(h^*) + \Delta_{\text{margin}} < \min_{j \neq *} \text{MDL}(h_j)$, and $w_0 < \tau_{\text{commit}}$ (strictly beating the null model $h_0$).
- **Reopening (`COMMITTED → UNCERTAIN`, same Episode):** An intra-episode counterexample demotes the violated `COMMITTED` clause back to `UNCERTAIN` and spawns specializations (§4.1.2) without discarding its positive witness history.
- **Scope Splitting (`PERSISTENT → PERSISTENT Schema + EPISODIC Binding`):** When a rule that was `(PERSISTENT, COMMITTED)` in Episode $k$ suffers immediate counterexamples in Episode $k+1$ on a specific conditioned attribute value `(attr_c == v)` while preserving the structural `(act_id, arg_types -> effect_space)` signature, `attr_c` is marked an **episodic latent parameter**: the operator schema & outcome domain remain `(PERSISTENT, COMMITTED)`, while per-value bindings `(attr_c == v -> Δ_v)` instantiate as `(EPISODIC, UNCERTAIN)` at each `episode_reset()`.

#### 4.1.4 Open-World Null Hypothesis $h_0$ & Unrealizability Recovery Ladder
To prevent the learner and prober from becoming **confidently wrong** when the true rule lies outside `(≤ 6 vars, ≤ 2 hops, ≤ 32 lits, M ≤ 16)`:
- Every `UNCERTAIN` beam $\mathcal{H}_+ = \{h_0, h_1, \dots, h_M\}$ includes an explicit **unstructured null hypothesis $h_0$** predicting empirical marginal outcome frequencies $P_{h_0}(\Delta)$ without rule structure:
  $$w_i = \frac{\exp(-\beta \cdot \text{MDL}(h_i))}{\sum_{j=0}^{M} \exp(-\beta \cdot \text{MDL}(h_j))}, \qquad i \in \{0, \dots, M\}.$$
- **Diagnostic separation:**
  - **Insufficient evidence ($w_0 \le \tau_{\text{null}}$ and $H(w_{1..M}) > \epsilon$):** At least one structured hypothesis beats $h_0$, and surviving candidates disagree $\implies$ **Active Probing (§4.3)** gathers discriminating evidence.
  - **Inadequate hypothesis language / Unrealizability ($w_0 > \tau_{\text{null}}$):** *None* of $h_1 \dots h_M$ explains the stored transitions better than unstructured chance! `EC²` probing over $h_1 \dots h_M$ is **suspended immediately**, triggering a three-stage recovery ladder *scoped solely to the failing `(act_id, mode)`*:
    1. **Stage R1 — Scoped Language Expansion:** Reopen stored transition witnesses for `(act_id, mode)` with widened bounds (`hops: 2 → 3`, `vars: 6 → 8`, `literals: 32 → all local diff literals`, `beam: 16 → 32`) and re-run §4.1.2 specialization.
    2. **Stage R2 — Empirical Stochastic Transition Fallback:** If Stage R1 still yields $w_0 > \tau_{\text{null}}$ (e.g., genuinely noisy dynamics or hidden state in H.1a prior to H.1b working memory), commit a **stochastic Pasula operator** storing the empirical categorical distribution $\hat{P}(\Delta \mid \text{best partition})$ so the planner weights steps by $p_{\text{succ}} < 1$ instead of hallucinating determinism.
    3. **Stage R3 — Epistemic Quarantine (`UNTRUSTED / U`):** If $\hat{p}_{\text{succ}}$ is low or yields net negative reward, flag `(act_id, context)` as **`UNTRUSTED (U)`**: the planner routes around it whenever a `COMMITTED` path exists (and in H.3 escalates to user clarification).

#### 4.1.5 `CrossSituationalGoalGrounder` (Prompt Tokens $\to$ Compositional `GoalLiteral`s)
Connects raw ordered `prompt_tokens = (t_1, \dots, t_L)` architecturally to `GoalLiteral`s under **delayed terminal reward** ($r_T > 0$ only at `done == True`):

1. **Delayed-Reward Terminal Event Attribution:**
   - Intermediate steps ($r_t \le 0, \text{done}=\text{False}$) carry zero positive prompt-grounding signal; terminal failures ($r_T \le 0, \text{done}=\text{True}$) provide weak negative evidence on the final state.
   - Whenever an episode terminates with **`r_T > 0` and `done == True`**, extract the **Terminal Achievement Signature** $\mathcal{E}_T$ from `(S_{T-1}, S_T)`:
     - **Candidate goal predicates $G(\text{focal}, e^*)$:** all newly true deltas in `diff(S_{T-1}, S_T)` touching an entity $e^*$ (e.g., `+edge(focal, holds, e^*)`, `disc(e^*, state) := v_open`) **plus** 1-hop post-state relations `edge(focal, r, e^*)` newly created by `focal` moving (e.g., `adj(focal, e^*)` for `GoTo`).
     - **Target unary contrast set $U(e^*)$:** discrete `(attr_c, val_v)` facts true of $e^*$ in $S_T$, weighted inversely by their prevalence across distractor entities in $S_T$ (implementing probabilistic mutual-exclusivity contrast; Fazly et al. 2010).
     - **Anchor relational context $R(e^*, e_{\text{anc}})$:** pairs `(rel_r, disc(e_anc, c)==v)` for 1-hop spatial/relational neighbors $e_{\text{anc}}$ of $e^*$ in $S_T$ (at step $T-1$ before pickup removes spatial coords!).
2. **Typed Cross-Situational Lexicon (`PERSISTENT`):**
   Maintains smoothed log-odds association scores $L(\text{tok}, \sigma)$ mapping tokens into three typed semantic roles:
   - `GoalPred`: `tok` $\mapsto$ terminal schema $G(\text{focal}, ?q_0)$;
   - `UnaryProp`: `tok` $\mapsto$ `(attr_c, val_v)` constraint on a query entity;
   - `RelMod`: `tok` $\mapsto$ binary relation `rel_r` linking target `?q0` to anchor `?q1` (`edge(?q0, rel_r, ?q1)`), learned specifically from episodes where `UnaryProp` constraints on `?q0` alone leave $\ge 2$ ambiguous entities in $S_0$ that are uniquely disambiguated by `(rel_r, e_anc)`!
3. **Ordered Span Compilation (`compile_prompt(prompt_tokens, S_0)`):**
   - Decode the highest-log-odds `GoalPred` token (`G(focal, ?q0)`) and check if any token $t_p$ has high posterior as a `RelMod` pivot (`rel_r`, e.g., `"left"`, `"next"`, `"behind"`):
     - **No `RelMod` pivot:** All high-confidence `UnaryProp` tokens attach to `?q0`, emitting `{G(focal, ?q0)} ∪ {GoalLiteral("disc_eq", ?q0, c, v)}`.
     - **With `RelMod` pivot at index $p$:** Ordered span splitting binds `UnaryProp` tokens **preceding** $t_p$ ($i < p$) to target `?q0` and `UnaryProp` tokens **following** $t_p$ ($i > p$) to anchor `?q1`, emitting:
       $$\{G(\text{focal}, ?q_0),\; \text{edge}(?q_0, \text{rel}_r, ?q_1)\} \cup \text{Unary}_{<p}(?q_0) \cup \text{Unary}_{>p}(?q_1).$$
   - **Cold-start exploration:** Before `L(tok, σ)` converges (`UNCERTAIN` lexicon entries), competing candidate entity bindings for `?q0` in $S_0$ enter an **`(EPISODIC, UNCERTAIN)` goal beam**: the planner visits/tests distinct candidate objects systematically within the episode until $r_T > 0$ fires and sharpens $L(\text{tok}, \sigma)$.

---

### 4.2 Engine 2 — `CausalLinkAndWavefrontPlanner` (Reliable Rule-to-Plan Conversion)

Directly closes the two core planning gaps: **(1) constructing ordered, clobber-safe multi-step action plans** (`reach key ≺ pickup ≺ reach door ≺ toggle`), and **(2) enforcing a provable soundness & refinement criterion (`CG + CEGAR`) on mode wavefronts** so omitted variables neither cause impossible routes nor recreate full-state combinatorics:

```mermaid
flowchart TD
    Goal["GoalLiteral Tuple (from Task or CrossSituationalGoalGrounder)"] --> AC3["1. AC-3 / MAC Variable Contraction\nBinds existential query vars (?q0, ?q1) to concrete candidate sets in S_t"]
    AC3 --> SNLP["2. SNLP Causal-Link Partial-Order Planner (<= 12 steps)\nSelects supporting operators, records causal links s_i --c--> s_j,\nand resolves delete/overwrite threats via Promotion / Demotion"]
    SNLP --> Bridge["3. CG-Projected Mode-Bridge Wavefronts (m <= M_max = 1,024)\nComputes coupled SCC reachability (e.g. coord x dir) at clamped context"]
    Bridge --> Verify["4. Concrete Forward Verification O(|π|) & Two-Way Refinement"]
    Verify -->|"Blocked Clamped Guard (UNSAT)"| SNLP
    Verify -->|"Co-Mutated Omitted Var (CEGAR)"| Bridge
    Verify -->|"Sound (Frame + Guard Valid)"| Exec["5. Execute O(1) Next Action & Replan on Surprise"]
```

#### 4.2.1 Step 1 & 2: `AC-3` Domain Contraction + `SNLP` Causal-Link Partial-Order Planning
Instead of expecting `AC-3` alone to sequence actions, Engine 2 maintains a compact **Partial-Order Causal-Link Plan** $\Pi = (\mathcal{S}, \prec, \mathcal{L}, \mathcal{O})$ (McAllester & Rosenblitt 1991; $|\mathcal{S}| \le 12$ abstract steps):
1. **Initialization:** $\mathcal{S} = \{s_{\text{start}}, s_{\text{goal}}\}$ with $s_{\text{start}} \prec s_{\text{goal}}$; `s_start` has effects equal to current `S_t`; open conditions $\mathcal{O}$ hold the `AC-3`-bound `GoalLiteral`s at $s_{\text{goal}}$ (or top-valued stone/item targets for `"maximize_reward"`).
2. **Supporting Action Selection (Regression):** Pop an unsupported open condition $(c, s_{\text{cons}}) \in \mathcal{O}$:
   - **Direct reuse:** Link an existing step $s_{\text{prod}} \in \mathcal{S}$ that establishes $c$ (consistent with $s_{\text{prod}} \prec s_{\text{cons}}$);
   - **Operator insertion:** Instantiate a `COMMITTED` operator rule $\rho$ whose `effect_schema` establishes $c$ (adding $s_{\text{prod}} \prec s_{\text{cons}}$, causal link $s_{\text{prod}} \xrightarrow{c} s_{\text{cons}} \in \mathcal{L}$, and pushing $\rho$'s preconditions to $\mathcal{O}$);
   - **Mode-Bridge insertion:** When $c$ is a reachability condition on variables inside a **Causal-Graph Mode SCC** $V_M$ (e.g., placing `focal.coord` adjacent to `key_red`), insert a single abstract step `Bridge(V_M, target=c)` rather than chaining 15 primitive walk steps inside `SNLP`!
3. **Clobbering / Threat Detection & Resolution (Sussman Protection):**
   - Whenever a step $s_{\text{threat}} \in \mathcal{S} \setminus \{s_{\text{prod}}, s_{\text{cons}}\}$ has an effect that **deletes or overwrites** a protected condition $c$ in $s_{\text{prod}} \xrightarrow{c} s_{\text{cons}} \in \mathcal{L}$ *(e.g., moving away from `key_red` overwrites `adj(focal, key_red)`, or picking up a second item overwrites functional `holds(focal, key_red)`)*, $s_{\text{threat}}$ threatens the link.
   - `SNLP` enforces either **Demotion** ($s_{\text{threat}} \prec s_{\text{prod}}$) or **Promotion** ($s_{\text{cons}} \prec s_{\text{threat}}$), verified cycle-free by incremental DAG transitive closure in $O(|\mathcal{S}|^2)$.
   - *Result on Lock-and-Key:* `Bridge(to key_red) --[adj]--> pickup(key_red) --[holds]--> toggle(door_3)` and `Bridge(to door_3) --[adj]--> toggle(door_3)`. Because `Bridge(to door_3)` deletes `adj(focal, key_red)`, threat resolution **automatically promotes** `pickup(key_red) ≺ Bridge(to door_3)`, uniquely deriving **`reach key_red → pickup → reach door_3 → toggle`** with zero hardcoded subgoal templates!

#### 4.2.2 Step 3 & 4: Causal-Graph Mode Wavefronts, Soundness Criterion, & `CEGAR` Refinement
How does `Bridge(V_M, target=c)` know **which variables belong in $V_M$** (e.g., why `(coord, dir)` rather than `coord` alone, and when switches, inventory, or movable boxes matter)?

1. **Initial Mode Selection via Variable Causal Graph (`CG`, Helmert 2006):**
   - Build directed graph $G_{\text{CG}} = (\mathcal{V}, E_{\text{CG}})$ over state components $u = (e, \text{key})$: add edge $u \to v$ if any rule mutating $v$ reads $u$ in `precond` or co-mutates $u$ in `effect`.
   - For any `Bridge` target variable $v^*$, initialize $V_M$ to the **Strongly Connected Component $\text{SCC}(v^*)$** under self-transition operators.
   - *Automatic orientation coupling:* Because `turn` mutates `(focal, dir)` and `forward` mutates `(focal, coord)` while reading `(focal, dir)` (and spatial goals constrain `coord`), `(focal, coord)` and `(focal, dir)` sit together in $V_M$ ($64 \times 4 = 256$ states — **never position-only when orientation gates movement!**), while `door.state`, `inventory`, `switches`, and other objects sit in $\bar{V}_M = \mathcal{V} \setminus V_M$ clamped to entry context $C = S_{\text{entry}}|_{\bar{V}_M}$.

2. **Formal Wavefront Soundness Criterion (Frame-Preserving Concrete Validity):**
   Let $\pi = (a_1, \dots, a_k)$ be a shortest path extracted from the parallel bit/tensor Bellman wavefront on $\mathcal{S}(V_M)|_C$. Before executing $a_1$, run the **$O(k)$ concrete forward check** $\hat{S}_0 = S_{\text{entry}}, \; \hat{S}_t = \text{predict}(\hat{S}_{t-1}, a_t)$. Path $\pi$ is **provably sound** iff for all $t \in \{1, \dots, k\}$:
   - **(C1) Frame Invariance:** $\text{changed\_vars}(\hat{S}_{t-1}, \hat{S}_t) \subseteq V_M$ (no action in $\pi$ silently mutates a clamped variable $w \in \bar{V}_M$);
   - **(C2) Guard Satisfaction:** Every precondition of $a_t$ (including guards reading $\bar{V}_M$, such as `door.state == open` or `box` collision) holds in concrete state $\hat{S}_{t-1}$;
   - **(C3) Bridge Target Hit:** $\hat{S}_k \models c$.

3. **Two-Way Abstraction Refinement (Complete Within Cap $M_{\max} = 1{,}024$, Zero Exponential Blowup):**
   Whenever the wavefront is `UNSAT` or fails `(C1)–(C3)`, Engine 2 diagnoses *why* an omitted variable in $\bar{V}_M$ mattered:
   - **Case A — Wavefront `UNSAT` Due to Clamped Guard (`Cut-Set Escalation to SNLP`):**
     Inspect wavefront boundary transitions $(u \in R, a) \to u' \notin R$ blocked solely by a violated guard literal $\neg g(w)$ on $w \in \bar{V}_M$ (e.g., `door_3.state != open`, or `switch_1 != on`). Do **not** add $w$ into the wavefront product; return $g(w)$ to `SNLP` (§4.2.1) as a **prerequisite open condition** ordered before `Bridge`!
   - **Case B — Concrete Check Fails `(C1)/(C2)` Due to Co-Mutated Variable (`CEGAR` Refinement, Seipp & Helmert 2018):**
     Suppose $a_{t^*}$ along $\pi$ co-mutates $w \in \bar{V}_M$ (e.g., stepping flips a floor toggle, depletes a charge, or pushes an adjacent movable block $w = \text{box}_1.\text{coord}$), causing a later step $t' > t^*$ to fail `(C2)` or clobber an active `SNLP` causal link:
     - **Augment $V_M$ if compact:** If $|\mathcal{S}(V_M \cup \{w\})| \le M_{\max}$ (`1,024`), set $V_M \leftarrow V_M \cup \{w\}$ and re-run the tensor/table Bellman wavefront immediately;
     - **Split into `SNLP` macro-steps if combinatorial:** If $|\mathcal{S}(V_M \cup \{w\})| > M_{\max}$ (e.g., multi-box `BoxPush`), promote the co-mutating operator (e.g., `push(?focal, ?box)`) out of the background walk set into an explicit `SNLP` causal-link step interleaved with single-agent `(coord, dir)` `Bridge` steps!

4. **Finite-Horizon Reward Allocation (`"maximize_reward"`):**
   For resource-bounded reward tasks (`SymbolicAlchemy`, `AlchemyCraft`), `SNLP`/bounded branch-and-bound (`≤ 64` macro evaluations) allocates scarce entity-consuming operators across objects, using exact $m = 8$ single-stone mode wavefronts for per-stone path evaluation.

---

### 4.3 Engine 3 — `VersionSpaceActiveProber` (`EC²` with Unrealizability Guard)

Operates strictly over **`UNCERTAIN` cells** (both `(PERSISTENT, UNCERTAIN)` and `(EPISODIC, UNCERTAIN)`, plus uncertain `CrossSituationalGoalGrounder` beams) with explicit protection against unrealizability:

1. **Unrealizability Gate First ($w_0$ check):** Before scoring probes on beam $\mathcal{H}_+ = \{h_0, h_1, \dots, h_M\}$, check $w_0$:
   - If $w_0 > \tau_{\text{null}}$, **do NOT run `EC²` binary search** over refuted candidates $h_1 \dots h_M$; invoke §4.1.4's Recovery Ladder (`R1 → R2 → R3`) first!
2. **Decision-Relevance Gate (`EC²`, Golovin & Krause 2011):** Compute Engine 2's first action $\pi_1(h_i)$ across top distinct modes of $\{h_1, \dots, h_M\}$. If agreeing hypotheses carry $\ge 1 - \epsilon$ mass (or remaining steps cannot exploit disambiguation), **execute $\pi_1$ immediately**.
3. **Expected Information Gain Minus Risk:** Otherwise score each legal action $a$ (or short `Bridge` + probe macro reaching an informative state!) by:
   $$\text{IG}(a \mid S_t, \mathcal{H}) = H(w_{1..M}) - \sum_o p_o\, H\!\left(\frac{w_{\cdot \in B_o}}{p_o}\right), \qquad \text{Score}(a) = V_{\text{horizon}} \cdot \text{IG}_{\text{dec-rel}}(a) - \text{Risk}(S_t, a).$$

---

### 4.4 Engine 4 — `InLoopOperatorAndGuidanceCore` (`< 2 MiB` Neural Substrate)

1. **Milestone H.1a:** Uses compact empirical Yoneda interaction signatures (`< 64 KB`) inside §4.1.1 literal ranking and `AC-3` domain ordering, keeping H.1a strictly deterministic and SGD-free while measuring exact `SNLP + CG/CEGAR` performance.
2. **Milestone H.2a:** Integrates learned bilinear operator embeddings (`views3` / `DistanceMLP` + `conflict-loop` arbiter, `< 2 MiB`) inside the solving loop to (i) score noisy/synonymous text & perceptual edges (`CLUTRR`, `CHILDES`, `CSLB`) and (ii) rank `SNLP` operator achievers & `CrossSituationalGoalGrounder` alignments.
3. **Earn-Its-Keep Ablation Rule:** Every learned neural module must beat its **OFF** ablation on unseen held-out tasks in either accuracy or measured CPU time; dead weight is removed.

---

## 5. Frozen-Core Experimental Protocol & Phased Milestones

### 5.1 Strict Development vs. Held-Out Split (With Explicit H.1a Core vs. Prompt Separation)

| Milestone | Development Worlds *(Core design & debugging ONLY)* | **FREEZE GATE** | Held-Out UNSEEN Evaluation Worlds *(ZERO core edits; dumb `< 120`-LOC adapters only)* |
|---|---|---|---|
| **Milestone H.1a** *(Causal World Model + `SNLP` + `CG/CEGAR` Wavefronts + `EC²` Prober + Prompt Grounder)* | **Dev-D1 (`LockSwitch`):** 6-node graph with switches, 1-slot tool clobbering, & colored locks.<br>**Dev-D2 (`VectorShift`):** 2D orientation-gated vector shifts, episodic switch bindings, & toy 2-token prompts. | Commit & SHA-256 lock `src/general_core/`! | **H.1a-Core *(Non-linguistic causal planning)*:**<br>1. **`Alien-H1a` (`BoxPush` & `AlchemyCraft`)** *(tests `CEGAR` co-mutated box splitting & multi-ingredient clobbering)*.<br>2. **Official Untouched `SymbolicAlchemy`** *(tests `(PERSISTENT, COMMITTED)` cube/reward laws + `(EPISODIC, UNCERTAIN→COMMITTED)` potion bindings)*.<br>3. **`BabyAI` Structural (`FullyObs` `Unlock` / `DoorKey`)** *(tests 2-hop tool chains, `(coord, dir)` `CG` coupling, & `SNLP` threat promotion)*.<br>**H.1a-Prompt *(Cross-situational instruction grounding)*:**<br>4. **`BabyAI` Prompt Suite (`FullyObs` `GoToObj`, `GoToLocal`, `PickupLoc`)** *(raw `prompt_tokens` only, delayed terminal reward $r_T$, including `"left of / next to"` span binding)*. |
| **Milestone H.1b** *(Partial Observability & Working Memory)* | **Dev-D1p (`OccludedGraph`):** 6-node ego-window graph with persistent object belief tracking. | Commit & SHA-256 lock! | **Egocentric `7×7` `BabyAI`** (no `FullyObsWrapper`) + **Partially Observed `Alien-H1b`**. |
| **Milestone H.2a** *(Relational/Algebraic Induction + In-Loop Neural Core)* | **Dev-D3a (`NoisyRelChain`):** noisy relational composition + group-shift toy graphs. | Commit & SHA-256 lock! | **1. `CLUTRR`** (`ParseSlate` + graph via `RelState`).<br>**2. `StepGame`** (via `RelState`, zero `GeneralAxisAlgebraCore`).<br>**3. Real `CHILDES Eng-UK` + `CSLB`** (noisy grounding & continual retention). |
| **Milestone H.2b** *(Few-Shot Graph Transformation + Wake-Sleep Library)* | **Dev-D3b (`MiniGridTransform`):** 1D/2D relational transform puzzles. | Commit & SHA-256 lock! | **`ARC-AGI-1` subset** + unseen structural analogy tasks (isolated from H.2a to prevent ARC-DSL creep). |
| **Milestone H.3** *(Unified `< 5 MiB` Agent + Active Question Asking)* | Connect `LanguageRealizerV1` to `(UNCERTAIN / Stage R3 UNTRUSTED)` escalation (`probe` vs. `ask` cost trade-off). | Commit & SHA-256 lock! | Sequential cross-domain run across all H.1 + H.2 suites in **one** `< 5 MiB` serialized core with exact round-trip verification. |

### 5.2 Mandatory Competent Baselines & Mechanism Ablations (Seeds `736–740`; Dev `522–530`)
1. **Random legal action policy** (lower bound);
2. **Matched `epsilon-greedy`** (same Engine 1 + Engine 2, replacing Engine 3 with `ε = 0.2` — **always acts on an empty table**);
3. **Matched `fixed-K-explore-then-plan`** (explores untested actions for fixed budget $K$ then exploits with continued online updates);
4. **Non-lifted ground/tabular ablation** (disables variable lifting & Yoneda typing — isolates novel-object & object-count transfer);
5. **Naive abstractions & search controls (directly testing Points 1–4!):**
   - `position_only_wavefront_no_cegar`: omits `CG` orientation coupling & `CEGAR` refinement (proving `CG + CEGAR` is required for soundness);
   - `ac3_no_snlp_threats`: omits `SNLP` causal-link threat promotion/demotion (isolating clobbering protection);
   - `no_null_h0_no_recovery`: disables $h_0$ & Stage R1 expansion (isolating unrealizability recovery on 2/3-hop tasks);
   - `naive_relstate_astar`: replaces `SNLP + Wavefront` with primitive-step `RelState` A\* (`<= 2,000` expansions/step) to measure **CPU latency & horizon scaling**;
6. **Domain oracle upper bound** (exact optimal solver per domain, strictly as a yardstick).

### 5.3 Honest Success Criteria for Milestone H.1a
Milestone H.1a succeeds if and only if **the EXACT SAME SHA-256-frozen `src/general_core/`**:
1. **Zero Alien-ID degradation:** `0.000` solve/reward delta under raw-boundary `RelStateScrambler` (scrambling `act_id`, `attr_val`, `rel_id`, and `prompt_tokens` independently);
2. **H.1a-Core cross-domain competence:** Solves substantially above random, non-lifted tabular, and `position_only_wavefront_no_cegar` ablations across **all three** non-linguistic unseen worlds (`Alien-H1a`, `Official SymbolicAlchemy`, `BabyAI Unlock/DoorKey`), with **zero concrete soundness violations** in executed wavefront bridges;
3. **H.1a-Prompt cross-situational grounding:** Learns unary & relational prompt-to-goal mappings online purely from terminal rewards `(r_T, done)` on `GoToObj`, `GoToLocal`, and `PickupLoc` (reported separately from H.1a-Core);
4. **CPU scalability & probing attribution:** Beats `naive_relstate_astar` by **`>= 5×` in per-step CPU latency** on multi-step tasks, and beats both `matched_epsilon_greedy` and `matched_fixed_k_explore` in sample efficiency / cumulative reward;
5. **Auditability & `< 5 MiB` persistence:** Verified uncompressed serialized artifact (`< 5,242,880 B`, retaining `(PERSISTENT, COMMITTED)` AND `(PERSISTENT, UNCERTAIN)` state while excluding `EPISODIC` working memory), `< 120` LOC AST-checked adapters, `git.dirty == false`, bit-exact replay, and separate `.json.gz` / `-runtime.json` receipts per [computation-reporting.md](computation-reporting.md).

---

## 6. Theoretical Complexity, Storage & CPU Budget (`docs/computation-reporting.md`)

- **Rule & Goal Induction (triggered on transition surprise or episode end $r_T > 0$, NOT every step):**
  - 2-literal witness specialization: $O(M \cdot B_{\text{lit}}^2 \cdot |D_{\text{hist}}|)$ with $B_{\text{lit}} \le 32$ (`≤ 64` only on Stage R1 escalation for a failing operator, $w_0 > \tau_{\text{null}}$), $|D_{\text{hist}}| \le 256$.
  - Cross-situational prompt update (once per episode on `done == True`): $O(|T_{\text{prompt}}| \cdot |\mathcal{E}_T|)$.
- **Planning & Wavefront Execution:**
  - `AC-3` + `SNLP` causal-link regression & DAG threat resolution: $|\mathcal{S}| \le 12$ abstract steps, $O(|\mathcal{S}|^2)$ order checks per step insertion (`< 0.5 ms` CPU).
  - `CG`-projected mode wavefront + $O(|\pi|)$ concrete verification: $O(L_{\text{mode}} \cdot |\mathcal{S}(V_M)|)$ bit/tensor ops with strict cap $|\mathcal{S}(V_M)| \le M_{\max} = 1{,}024$ (`CEGAR` splits into `SNLP` steps rather than exceeding $M_{\max}$); subsequent unsurprised steps run in **$O(1)$ lookup**.
- **Storage Accounting (`< 5 MiB` strict limit):**
  - `PERSISTENT` disk state: `(PERSISTENT, COMMITTED)` rules + `(PERSISTENT, UNCERTAIN)` version spaces + Yoneda profiles + `CrossSituationalGoalGrounder` log-odds table + reward weights + H.2 neural/library state.
  - `EPISODIC` transient workspace: `(EPISODIC, *)` bindings, `SNLP` plan DAG, $M_{\max}$ wavefront buffer (`<= 256 KB`), and counterexample window — explicitly zeroed on `episode_reset()` and reported alongside peak RSS and P50/P99 step latency.

---

## 7. Summary of Closed Review Gaps

| Review Point | Architectural Closure in Rev. 3 |
|---|---|
| **1. Contraction ≠ Plan** | Added **`SNLP` Causal-Link Partial-Order Planning** (§4.2.1) between `AC-3` and wavefronts to select supporting operators, enforce `s_prod ≺ s_cons`, and resolve delete/functional-overwrite clobbering via promotion/demotion. |
| **2. Wavefront Abstraction Soundness** | Added **Causal-Graph SCC mode initialization** (automatically coupling `(coord, dir)`), an explicit **3-part concrete validity check `(C1)–(C3)`**, **cut-set guard escalation to `SNLP`** on `UNSAT`, and **`CEGAR` blame-variable refinement / step splitting** capped at $M_{\max} = 1{,}024$ (§4.2.2). |
| **3. Scope vs. Uncertainty** | Replaced tiered conflation with an orthogonal **`{PERSISTENT, EPISODIC} × {COMMITTED, UNCERTAIN}`** $2 \times 2$ matrix with explicit promotion, reopening, reset, and cross-episode parameter-splitting laws (§4.1.3). |
| **4. Inadequate Hypothesis Language** | Added an explicit **unstructured null hypothesis $h_0$** inside every beam ($\mathcal{H}_+$) to separate *insufficient evidence* from *unrealizability* ($w_0 > \tau_{\text{null}}$), halting false-confidence probing and triggering **2-literal lookahead + Stage R1/R2/R3 recovery** (§4.1.4, §4.3). |
| **5. Unconnected Instruction Grounding** | Added **`CrossSituationalGoalGrounder`** (§4.1.5) with terminal-reward $\mathcal{E}_T$ credit assignment, disjoint `TokenVocab` mutual-exclusivity lexicon (`GoalPred`, `UnaryProp`, `RelMod`), and pivot-ordered span compilation for relational goals (`PickupLoc`), plus a clean **H.1a-Core vs. H.1a-Prompt** evaluation split (§5.1). |
