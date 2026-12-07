# Phase K-Dyna | Table-Free Neural-Relational Dyna-2 and Temporary-to-Permanent Entity Analogy

**Closed, 2026-12-07:** Phase K-Dyna closed at pre-smoke development hold; smoke seed `815` and confirmation seeds `816–820` are unburned. See [phase-kdyna-closure.md](phase-kdyna-closure.md).

**Revised joint design, 2026-12-06 (implemented 2026-12-06/07, not frozen; see the seed-use disclosure in [phase-kdyna-contract.md](phase-kdyna-contract.md)).** Seeded from frozen K.3 (`src/phase_k3_core/`, SHA-256 `3896dec7…`) on sibling seed block **811–820** before K.4 integration (801–810). Replaces **both**:
1. K.3's stateless weighted A*, hand-coded barrier heuristic `h_rel`, position-only `Sweep`, and open-loop plan caching, **and**
2. K.3's action-first operator-group aligner + ad-hoc partner matching (`R2a` smoke solve `0.50`, `R1a` `0.33`),

with one general-system loop: **temporary-to-permanent entity analogies** ($\tilde{\Phi}_E$) learned from visual and behavioral interactions, coupled to **table-free Neural-Relational Dyna-2** planning over predicted entity transitions.

---

## 1. Two General-System Architectural Decisions

### 1.1 No Q-Tables (Why Joint-State Tables and Monolithic DQN Both Fail at Scale)

1. **Flat persistent Q-tables (`v1` draft on dev seeds 811–814, `0.00` solve on `R1a/R2a/R3a`):** Hashing whole scene rows `(scope, mode, horizon, focal, entities)` into a `2,048`-row table gave zero reuse across procedural layouts, turned time-indexed episodes into zero-revisit DAGs, depressed visited `-1` steps below untried `Q = 0`, overflowed capacity in a single possession room, and polluted `PI06` with `831 KB` of room coordinates.
2. **Episodic joint-state Q-tables ($O(K^N)$):** Even an episode-local state table keyed on `(pos, v, carry, es[1..N], ep[1..N], v2)` grows exponentially ($K^N$) with the number of scene entities $N$, treats moving one irrelevant clutter object as an unseen world state, and breaks completely on continuous coordinates.
3. **Monolithic neural DQN ($Q_\theta(s, a_{\text{raw}})$):** Putting raw action values directly into a global TD neural network suffers off-policy bootstrapping instability, requires hundreds of gradient updates to propagate a single wall or trap, drifts across continual scopes, cannot flip behavior on `1` surprise (`R3a`), cannot run when `weights_frozen = 1` (`R2b`), and binds permanent parameters to raw action IDs that permute across interfaces/domains.

**Decision — Table-Free Neural-Relational Dyna-2 (Silver, Sutton & Müller 2008; Sutton et al. 2008):**
- Represent state desirability **without Q-tables and without raw action IDs** as the sum of a **permanent shared-basis neural-relational potential** $V_\theta(s, g)$ and **fixed-width fast transient STM weights** $w_{\text{fast}} \in \mathbb{R}^{F_{\text{fast}}}$ (`16 KiB` scratch, `0` `PI06` bytes) over **causal-delta multi-scale features** $\psi_{\text{causal}}(s, g)$:
  $$V(s, g) = V_\theta(s, g) + w_{\text{fast}}^\top \psi_{\text{causal}}(s, g).$$
- Evaluate any raw action $a$ dynamically via 1-step lookahead through the learned relational transition model $\hat{M}(s, a) \to (\hat{s}', \hat{r})$:
  $$Q(s, a, g) = \hat{r}(s, a, g) + V(\hat{s}', g).$$
- Memory is **$O(1)$ fixed-width numeric arrays** independent of total clutter count $N$ and works identically on discrete grids, graphs, and continuous coordinates $\mathbb{R}^d$.

### 1.2 Entity-First Analogies Only (No Internal-State Analogies)

- **Separate sensorimotor control calibration from entity analogy:** Learning how raw motor commands change the agent's own motion frame (`S1/S2` displacements/turns) or step along an observable ordered quantity (`N1/N2` rank shifts) is **sensorimotor / control calibration**, not cross-system analogy. Internal cognitive state (`w_fast`, `v2` bits, working buffers) never participates in analogy.
- **Analogy operates strictly over entities ($\tilde{\Phi}_E$):** When entering an unfamiliar system, the agent forms a **temporary correspondence** $\tilde{\Phi}_E$ associating unfamiliar scene entities with previously learned entity concepts (`key`, `locked_door`, `pushable_crate`, `true_switch`, `reagent`, `vessel`, `hazard`) from **visual similarity** and **behavioral interactions**.
- **Actions and behavior emerge from entity analogies:** Because $V_\theta(s, g)$ and $\hat{M}$ depend on entity concept codes rather than raw action labels, associating `item_X` $\leftrightarrow$ `key` and `barrier_Y` $\leftrightarrow$ `locked_door` immediately assigns high value $V_\theta$ to carrying `item_X` and opening `barrier_Y`, while grounding raw actions in the new system by whichever entity-state transition $(\Delta E)$ they empirically cause.
- **Temporary $\to$ permanent lifecycle:** Unconfirmed analogies live strictly in temporary memory $\tilde{\Phi}_E$ (immediately zeroed on behavioral contradiction without touching prior concepts). Once repeated behavioral outcomes confirm an entity's role (`weights_frozen == 0`), `RelCore` consolidates the new entity's visual projection $W_e$ into the shared relational subspace (protected by Schwarz precision EWC) and promotes its causal/transition rules into permanent memory—retiring the temporary analogy scaffold.

---

## 2. Mathematical Architecture (`src/phase_kdyna_core/`)

All state, concept, analogy, causal, and planning structures use fixed-rank numeric arrays (`float64`/`float32`/`int64`/`int32`/`uint8`) contracting one live shared relational basis `self.B` (`[H, D, D]`, $D = 32, H = 8$) with zero semantic strings and raw binary persistence `PI06 < 5.00 MiB`. [Architecture requirements](language-independent-architecture.md)

### 2.1 Permanent Entity Concept Bank and Temporary-to-Permanent Analogy (`analogy.py`, `relcore.py`)

1. **Permanent Entity Concept Bank (`R_CAP = 32`, `< 12 KiB` in `PI06`):**
   Each consolidated entity concept $r \in \{0..R-1\}$ stores numeric invariants learned from confirmed domain entities:
   - canonical entity code $e^*_r \in \mathbb{R}^D$ ($\|e^*_r\|_2 = 1$) in `RelCore`'s shared basis space;
   - behavioral response signature $\beta^*_r \in [0, 1]^{F_\beta}$ ($F_\beta = 8$: `[blocks_focal, moves_on_contact, acquirable_to_carry, droppable, mutable_state_target, satisfies_v1_guard, sets_v2_condition, terminal_value_source]`);
   - pairwise role-coupling matrix $C^*_{r_1, r_2} \in \mathbb{R}^3$ (`carry(r_1)` unlocks `r_2`, `set(r_1)` enables `r_2`, `act(r_1)` couples side-effect on `r_2`).

2. **Temporary Entity Analogy Posterior $\tilde{\Phi}_E[p, r]$ (Zero `PI06` bytes when ephemeral):**
   For each entity prototype $p$ in a new scope with raw perceptual code $e_p = \operatorname{sNorm}(\phi_p W_e)$ and confirmation gate $\gamma_p \in [0, 1]$ (initialized to `1.0` for unconfirmed prototypes in an unfamiliar scope, `0.0` for already consolidated prototypes):
   - **Visual + scene-affordance log-prior:**
     $$\ell^{\text{vis}}_{p, r} = \tau_{\text{vis}} \, \bigl(e_p^\top M_{\text{ana}}(B)\, e^*_r\bigr) + w_{\text{aff}}^\top s_{\text{scene}}(p, r),$$
     where $s_{\text{scene}}(p, r)$ compares observable pre-interaction structure (instance rarity vs. boundary structure, whether $p$ lies on a spatial/graph cut to $g$, arity-2 partner eligibility) against $\beta^*_r$.
   - **Behavioral interaction log-likelihood:** After $n_p$ real interactions with $p$ observing empirical behavioral counts $(k_{p, f}, n_{p, f})_{f=1}^{F_\beta}$ and surprise/contradiction count $S_{p, r}$:
     $$\ell^{\text{beh}}_{p, r} = \sum_{f=1}^{F_\beta} \Bigl[k_{p, f} \ln \hat{\beta}^*_{r, f} + (n_{p, f} - k_{p, f}) \ln(1 - \hat{\beta}^*_{r, f})\Bigr] - \alpha_{\text{contra}} S_{p, r}, \qquad \alpha_{\text{contra}} = 6.0.$$
     A single deterministic behavioral contradiction ($S_{p, r} \ge 1$, e.g., failing to pick up an entity hypothesized to be `acquirable`, or triggering a `SEALED` side-effect in `R3a`) suppresses $\tilde{\Phi}_E[p, r]$ by $e^{-6} < 0.0025$ immediately without altering $e^*_r$.
   - **Effective entity embedding fed to $\hat{M}_\theta$ and $V_\theta$:**
     $$\tilde{\Phi}_E[p, r] = \frac{\exp(\ell^{\text{vis}}_{p, r} + \ell^{\text{beh}}_{p, r})}{\sum_{r'} \exp(\ell^{\text{vis}}_{p, r'} + \ell^{\text{beh}}_{p, r'}) + \exp(\ell_{\text{null}})}, \qquad \tilde{e}_p = \operatorname{sNorm}\!\Bigl((1 - \gamma_p) e_p + \gamma_p \sum_{r=0}^{R-1} \tilde{\Phi}_E[p, r]\, e^*_r\Bigr).$$

3. **Confirmation $\to$ Permanent Consolidation (`end_episode`, `weights_frozen == 0`):**
   When prototype $p$ accumulates behavioral log Bayes factor $\ln \operatorname{BF}(r^* \text{ vs. null/next}) \ge 2.50$ with $S_{p, r^*} == 0$:
   - Add alignment pair $(\phi_p, e^*_{r^*})$ to `RelCore`'s EWC-anchored training batch so `snorm(phi_p W_e)` aligns directly with $e^*_{r^*}$ in shared operator coordinates $\{B_h\}$;
   - Promote $p$'s verified `V1`/`V2`/contact rules into permanent scope tables and decay $\gamma_p \to 0$, retiring the temporary analogy bridge for $p$. If $p$ exhibits consistent novel behavior matching no existing $r$ ($\max_r \tilde{\Phi}_E[p, r] < \tau_{\text{novel}}$ after closure), register a new concept slot $r_{\text{new}}$ in the permanent bank.

### 2.2 Action Grounding from Entity Transitions

Raw actions $a \in \{0..A-1\}$ are grounded by their observed primary entity deltas rather than abstract action-group isomorphism:
- **Sensorimotor / property-step channels:** Unary self-motion ($\Delta x \in \mathbb{R}^d$, ego-state transitions) and 1D ordered property shifts ($\Delta \text{rank} \in \mathbb{Z}$, bounded-cube `cv` flips) update direct scope calibration tables (`effects.py`, `chem.py`).
- **Entity-interaction channels:** Partner-directed or local actions bind to entity transition operators (`OP_ACQUIRE`, `OP_DROP`, `OP_SET`, `OP_PUSH`, `OP_COMMIT`) by matching observed $(\Delta \text{carry}, \Delta \text{ent\_st}, \Delta v_2)$ against the predicted transitions of $\tilde{e}_p$. Before an untried raw action $a$ is bound in a new scope, its optimistic affordance prior over candidate entity $p$ is marginalised over unmapped action slots consistent with $a$'s arity, driving targeted 1-step behavioral disambiguation probes toward high-value analogical entities.

### 2.3 Table-Free Neural-Relational Dyna-2 (`dyna.py`, `relcore.py`)

1. **Permanent Neural-Relational Potential $V_\theta(s, g)$ (`RelCore`, shared `self.B`):**
   Given state $s$ with arbitrary entity count $n$ and goal specification $g$:
   - Construct goal query vector $q_g \in \mathbb{R}^D$ (from goal entity $\tilde{e}_{g}$, prompt span projection `(q_tgt, q_anc)`, or normalized metric displacement) and focal state vector $z_{\text{self}}(s) \in \mathbb{R}^D$ (combining focal code and carried entity $\tilde{e}_{\text{carry}}$).
   - Score entity-relational progress via shared-basis bilinear contractions over causally active entities $i \in \mathcal{E}_{\text{rel}}(s)$ (ignoring passive clutter):
     $$V_\theta(s, g) = -\Bigl(d_0(s, g) + \operatorname{softplus}\bigl(w_{\text{self}}^\top \sigma_{\text{rel}}(z_{\text{self}}, q_g; B) + \max_{i \in \mathcal{E}_{\text{rel}}(s)} z_{\text{self}}^\top M_{V,1}(B)\, \tilde{e}_i + \min_{b \in \mathcal{B}_{\text{block}}(s, g)} c_{\text{unlock}}(s, b; B)\bigr)\Bigr),$$
     clamped to $0$ on `is_goal(s, g)`, where $d_0(s, g) \ge 0$ is the pure metric/rank step lower bound (`|x - x_g|_1 / v_max` or `|r - r_g| / v_max`, using **zero** hand-coded key/door rules `h_rel`), and $c_{\text{unlock}}(s, b; B) \ge 0$ is a learned bilinear subgoal cost gated by topological separation $\beta_{\text{sep}}(s, g) \in \{0, 1\}$ (`0` whenever an open path already connects `pos` to `goal_pos`, guaranteeing open-bypass admissibility).

2. **Fast Transient Causal-Delta Weights $w_{\text{fast}} \in \mathbb{R}^{F_{\text{fast}}}$ (`F_FAST = 4096` `float32` = `16 KiB`, `0` `PI06` bytes):**
   - Reset $w_{\text{fast}} \leftarrow 0$ at `begin_episode()` and intra-episode trial resets.
   - Map `(focal_coords, focal_v, carried_proto, mutated_causal_mask)`—**delta-coded** so only entities whose state changed from $t = 0$ or that block $g$ enter the key, leaving all $N_{\text{clutter}}$ untouched objects out—into $K_{\text{tile}} = 4$ multi-scale hashed coordinate indices $\mathcal{I}(s, g) \subset \{0..F_{\text{fast}}-1\}$ (`psi_k = 1 / K_tile`, handling both discrete cells and continuous $x \in \mathbb{R}^d$ via coarse-to-fine grid/radial quantization).
   - Fast value lookup costs $O(K_{\text{tile}}) = 4$ additions: $V_{\text{fast}}(s, g) = \frac{1}{K_{\text{tile}}} \sum_{idx \in \mathcal{I}(s, g)} w_{\text{fast}}[idx]$.

3. **Bounded Priority Transition Ring & Simulated Dyna Rollouts (`K_SIM = 256` transitions, `< 24 KiB` scratch):**
   - Instead of an unbounded state graph, maintain a fixed `256`-slot ring/max-heap of active transitions $(s_k, a_k, \hat{r}_k, \hat{s}'_k, \text{hit}_k, |\delta_k|)$ populated by real steps (`observe`) and short greedy/optimistic forward lookahead rollouts from $s_t$ (`select`).
   - On each step with planning budget $B$:
     1. Run bounded forward model lookahead from $s_t$ using $\hat{M}(s, a)$ (incorporating $\tilde{\Phi}_E$ and `OverrideTable`), pushing transitions with non-zero Bellman residual $|\delta|$ onto the `256`-slot priority heap;
     2. Perform up to $B$ prioritized semi-gradient Bellman backups on $w_{\text{fast}}$:
        $$y = \begin{cases} -1 & \text{if } \text{hit}, \\ -1 + \max_{a' \in \mathcal{A}_{\text{legal}}(\hat{s}')} Q(\hat{s}', a', g) & \text{otherwise,} \end{cases} \qquad \delta = y - Q(s, a, g), \qquad w_{\text{fast}}[\mathcal{I}(s, g)] \mathrel{+}= \alpha_{\text{fast}} \delta.$$
     Self-loops ($\hat{s}' = s$) immediately drop by $-1$ in one backup; coupled traps (`key_A` sealing `door_2` in `R3a`) hit the impassable cut in simulation and propagate negative $\delta$ backward across the `(carry = key_A)` tiles before the agent steps toward `key_A`.
   - **Episode-end permanent distillation (`weights_frozen == 0`):** Fit $V_\theta(s, g)$ in `RelCore` toward settled episode trajectory values $V_{\text{settled}}(s_t, g)$ with precision-weighted EWC anchoring—learning permanent cross-layout value geometry without online DQN bootstrapping divergence.

4. **Controller Arbitration:**
   - Preserve `GK_MAX_VAL` exact DP over scalar/cube scopes, matched-delay causal intervention waits (`_wait_action`), and targeted 1-step behavioral disambiguation probes when an adjacent/reachable entity has high value uncertainty under $\tilde{\Phi}_E$; otherwise execute $\arg\max_{a \in \mathcal{A}_{\text{legal}}(s_t)} Q(s_t, a, g)$ (with tie-breaking toward untried causal transitions).
   - Trap any call to `PL.astar`, `PL.Sweep`, `Search`, or `h_rel` across all Dyna arms.

---

## 3. Pre-Curriculum Verification Gates (Gate Seed 791, `< 10 s` Total)

Before running development seeds 811–814, all six deterministic gates must pass through the normal `begin_episode / select / observe / end_episode` perimeter:

1. **G-D1 (Visual + behavioral temporary entity analogy $\to$ permanent consolidation).** Teach `key + locked_door` in Domain A. Present Domain B with disjoint action IDs and disjoint entity attribute IDs (`1` valid key, `2` distractors, `1` door): verify $\tilde{\Phi}_E$ remains temporary during Episode 1 (`max |ΔE*| == 0` mid-episode), behavioral interaction eliminates distractors in `1` try, solves Domain B, and consolidates `W_e` alignment at `end_episode()` so a subsequent layout with `gamma_p = 0` predicts the key role directly from `W_e` (`>= 0.90` margin) while Domain A retention stays `1.00`.
2. **G-D2 (Bypass vs. locked route without `h_rel`).** On the `8`-step open bypass vs. `12`-step locked crossing pair, table-free Dyna-2 solves the open layout in `8` steps (`0` pickups) and the closed layout in `12` steps (`1` pickup).
3. **G-D3 (Single-surprise coupled override & temporary analogy rejection).** On the `R3a` coupled-key fixture (near `key_A` seals `door_2`, far `key_B` opens cleanly), after `1` observed surprise, $\tilde{\Phi}_E$ / `OverrideTable` suppresses `key_A` and Dyna-2 backups depress the `key_A` trajectory in $w_{\text{fast}}$, solving the next episode via `key_B` with `0` `key_A` pickups.
4. **G-D4 (Prioritized feature backups vs. $B = 0$ and uniform backups).** On a 15-step sparse-goal chain, $B = 16$ prioritized Dyna-2 backups propagate goal gradient to $s_0$ with zero extra environment steps, beating both $B = 0$ and $B = 16$ uniform draws.
5. **G-D5 (Clutter and continuous-coordinate scalability invariance).** Inject `32` movable/interactable clutter entities (yielding $> 2^{32}$ joint states that would overflow any joint-state Q-table) into a locked-door room, and run a continuous-coordinate $\mathbb{R}^2$ navigation-unlock fixture: verify `w_fast` memory stays strictly `16,384` bytes (`0` dropped/evicted state rows) and steps-to-goal stay within `1.10×` the clutter-free room.
6. **G-D6 (Language-independence, `PI06 < 5.00 MiB`, frozen isolation, and boundary resume).** `verify_language_independence` reports `0` violations; `astar`/`Sweep`/`Search`/`h_rel` traps record `0` calls; `PI06 < 5.00 MiB` round-trips bit-identically; frozen `R2b` and `R4` leave learned-state SHA-256 unchanged; and fresh-agent `PI06` restore at the `R3a` episode-6 boundary matches subsequent actions, outcomes, RNG states, and final `PI06` bytes (`max |Δθ| == 0`).

---

## 4. Paired Experiment, Arms, and Decision Rules

Run six paired arms across the full K.3 curriculum (`S1 → N1a → N2 → R1a → R1b → R1c → R2a → R2b → R3a → R3b → R3c`), the 12-episode frozen `R2b` reload probe, and the 44-episode seven-stage frozen `R4` retention schedule:

| Arm | Mechanism | Role |
| --- | --- | --- |
| `dyna2_entity_full` | Table-free Neural-Relational Dyna-2 ($V_\theta + w_{\text{fast}}$) + temporary-to-permanent entity analogy $\tilde{\Phi}_E$ | Primary architecture (`backend = 0`, shared `self.B`) |
| `astar_k3_parent` | Frozen K.3 weighted A* + `h_rel` + operator-first `align.py` | Historical parent baseline (must match frozen `k3_relmatrix_full` bit-for-bit) |
| `dyna2_no_entity_analogy` | Same table-free Dyna-2 planner, $\tilde{\Phi}_E$ disabled (`gamma_p = 0`, no cross-system entity mapping) | Isolates behavioral & transfer gain of entity analogies (`R2a`, `R3a/b`) |
| `dyna2_temp_only_no_consolidate` | Keeps temporary $\tilde{\Phi}_E$ online, disables permanent `W_e` / concept consolidation | Isolates value of permanent confirmation vs. perpetual temporary bridge |
| `dyna2_b0` | Same entity analogy + $V_\theta + w_{\text{fast}}$ with $B = 0$ (1-step real TD updates only) | Isolates multi-step simulated Dyna backups |
| `dyna2_mlp_comparator` | Parameter-matched (`±5%`) continual MLP replacing `self.B` inside the identical Dyna-2 + $\tilde{\Phi}_E$ loop | Tests shared relational-matrix basis vs. matched MLP on quality–compute–retention |

**Seed policy and historical cost accounting.** Smoke seed **815** and confirmation seeds **816–820** remain unburned. Development seeds **811–814** retain the `12` commands from the rejected `v1` Q-table draft (`runs/phase_kdyna_dev/dev_ledger.jsonl`: `1,602.3 s` summed wall, `10,322.2 s` child CPU, peak RSS `406,284 KiB`), included explicitly in total pre-freeze selection/tuning costs. On 811–814 (after G-D1–G-D6 pass on 791), select $B \in \{32, 96, 192\}$ by highest equal-stage mean late solve on `(R1a, R2a, R3a)`, then lowest mean PAR-2, then smallest CPU time, and freeze code SHA-256 and $B$ on a clean commit before running smoke seed 815.

| Smoke gate (paired seed 815) | Pass criterion |
| --- | --- |
| Joint improvement & replacement | `dyna2_entity_full` beats `astar_k3_parent` on equal-stage mean late solve across `(R1a, R2a, R3a)` with lower or equal mean PAR-2, reaching $\ge 0.75$ on `R2a` (vs. K.3's `0.50`). |
| Entity analogy & simulation isolation | `dyna2_entity_full` beats `dyna2_no_entity_analogy` on `R2a` early/overall solve by $\ge 0.30$, beats `dyna2_b0` on `(R1a, R2a, R3a)` late solve (or reduces PAR-2 by $\ge 15\%$), and matches or beats `dyna2_mlp_comparator` on `R4` retention and `R2b` zero-shot transfer. |
| Preservation | Frozen `R2b` reload solves `12/12` (`6/6` role-reversed). `R3c` has `0` false identified setters and `0` transfer decoy pulls. `S1` late and `N2` overall solve each match or exceed `astar_k3_parent`; `R4` mean solve $\ge 0.90$ (improving on K.3's `0.857`). |
| Integrity & scalability | Fork identity of `astar_k3_parent`, zero trapped `astar`/`Sweep`/`Search`/`h_rel` calls, G-D1–G-D6 (including 32-clutter constancy), `PI06 < 5.00 MiB` round-trips, frozen-state SHA-256 invariance, and `R3a` episode-6 fresh-agent `PI06` resume all pass. |

---

## 5. Complexity and Computation Reporting

Let $n$ be total scene entities, $n_{\text{rel}} \le 8$ causally active entities, $R \le 32$ permanent entity concepts, $D = 32$ embedding width, $H = 8$ basis rank, $A \le 16$ actions, $F_{\text{fast}} = 4{,}096$ fast weights ($K_{\text{tile}} = 4$), $K_{\text{sim}} = 256$ priority ring slots, and $B$ per-step simulated backups:

- **Storage (strictly independent of $K^n$ joint states).**
  - *Transient STM (`0` `PI06` bytes):* `w_fast` (`16 KiB` = `16,384 B`) plus fixed-rank preallocated scratch buffers (`priority_ring` ~`94 KiB`, `rollout_fringe` ~`68 KiB`, `search_workspace` ~`46 KiB`, `component_cache` ~`48 KiB`, `traj_buffer` ~`136 KiB`, `temp_analogy` ~`86 KiB`, total `~494 KiB` constant `O(1)` scratch reported verbatim by `_scratch_bytes()`) whether $n = 4$ or $n = 1{,}000$.
  - *Permanent (`PI06 < 5.00 MiB`):* Concept bank ($R \times (D + F_\beta) + R^2 \times 3 < 16\text{ KiB}$) + `V_theta` shared-basis coefficients (`< 2 KiB`) inside K.3's `3.89 MiB` envelope.
- **Time per step.**
  - *Entity analogy update (`observe`):* $O(R F_\beta)$ likelihood update per interacted entity; $O(n_{\text{rel}} R D + H D^2)$ visual prior on scope entry.
  - *Online `select` ($B$ Dyna-2 backups):* Evaluating $V_\theta + V_{\text{fast}}$ costs $O(n_{\text{rel}} D^2 + K_{\text{tile}})$ per candidate successor (**zero** dependence on passive clutter $n - n_{\text{rel}}$); $B$ heap pops and `K_tile`-sparse `w_fast` updates cost $O\bigl(B (A n_{\text{rel}} D + K_{\text{tile}} + \log K_{\text{sim}})\bigr)$.
  - *Episode-end consolidation (`weights_frozen == 0`):* EWC-anchored `RelCore` update over trajectory/replay batch $r \le 64$ costs $O(r H D^2 + P)$.

All dev, gate, and rejected-candidate commands append to `runs/phase_kdyna_dev/dev_ledger.jsonl`, keeping deterministic scientific JSON separate from hardware/timing JSON. [Reporting requirements](computation-reporting.md) · [Prior work survey](prior-work.md#dyna-q-as-a-phase-k-planner)
