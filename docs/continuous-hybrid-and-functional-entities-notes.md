# Continuous & Hybrid Relations and Entities as Functions / Operators

**Status:** Research design note, 2026-11-30. **Not a frozen contract or an implemented architecture; no runs executed.**  
**Scope:** Expands [personal small intelligence direction §2.8](personal-small-intelligence-direction.md#28-continuous-and-hybrid-relations-and-entities-as-functionsoperators) and connects it to §1.1, §2.1–§2.7, and the post-`v6` relational substrate ([architecture and next directions](architecture-and-next-directions.md)). Specifically addresses two coupled representational upgrades required when moving from static discrete worlds to interactive, physical, and tool-rich environments:
1. **Representing entities as probeable functions and gated operators** rather than dimensionless static points (the dual of [relations as objects](relations-as-objects-notes.md));
2. **Representing continuous and hybrid (piecewise-smooth) relations across space and time** without grid discretization or off-manifold latent rollout drift.

Evidence tags follow repository convention ([literature review](literature-review.md)):
- **[read]**: measured in a linked report, results file, or primary source note in this repository;
- **[derived]**: follows from definitions, algebra, or counting stated here;
- **[familiar]**: established result from control theory, robotics, temporal reasoning, or algebra (to be reviewed from primary sources in [prior work](prior-work.md) before freezing any contract that relies on it);
- **[hypothesis]**: an untested architectural mechanism or expected behavior.

---

## 1. The Core Architectural Tension

In the post-`v6` relational core (`views3` + `B2-inter` + Track 2b `BilinearPairNet`), each entity $a \in \{1, \dots, N\}$ is a static vector $E_a \in \mathbb{R}^d$, each relation $r \in \{1, \dots, R\}$ is a discrete operator $M_r$ over a shared basis bank $(B_h, B_h^\top)$, and reasoning hops between discrete entities one step at a time **[read]**.

Extending this directly to physical space, continuous time, and interactive tools hits three hard walls:

1. **Grid discretization blows up entity storage and verification `[derived]`:**
   Discretizing a $D$-dimensional continuous state (e.g., planar pose + velocity $(x, y, \theta, \dot{x}, \dot{y})$ plus continuous time $t$) at resolution $\epsilon$ creates $\Theta(\epsilon^{-D})$ grid entities, breaking CPU memory budgets and candidate-set verification (`B2-inter`).
2. **Unconstrained continuous rollouts drift off-manifold, and fixed-tick planning blows up search horizon `[read, derived]`:**
   Earlier studies showed that pure continuous latent rollouts drift off-manifold over multi-step chains even with rollout or cleanup penalties, whereas snapping intermediate predictions back to valid memory anchors held to depth 8+ ([set hierarchy v1](set-hierarchy-v1-results.md), [set stability v1](set-stability-v1-results.md)) **[read]**. Meanwhile, stepping a tree search at fixed time ticks $\delta t$ inflates horizon $L = T / \delta t$ into the regime where exponential branching and false-shortcut amplification dominate ([Track 1b contract](memory-interface-v6-track1b-contract.md)) **[read]**.
3. **Dimensionless point-entities lack shape, duration, action semantics, and partial-support tracking `[derived]`:**
   - In non-prehensile manipulation (e.g., Push-T), pushing a T-block on its stem vs. its crossbar produces qualitatively different motion because the object has **extended spatial geometry and lever arms**, not just a center point.
   - Tools, mechanisms, walls, jigs, and reference frames are entities in the world, yet when coupled to another entity they **act as operators** transforming its state.
   - A static point vector $E_a \in \mathbb{R}^d$ looks equally "defined" in every direction once assigned, giving no native representation for *"the left face of this block is known, while its back face and center of mass have never been probed"* or *"this tool's behavior is known on positive integers, but unprobed on edge cases."*

Resolving all three requires upgrading **what an entity can be** (§2) alongside **how continuous and hybrid relations compose** (§3).

---

## 2. Entities as Functions and Gated Operators

In [relations as objects](relations-as-objects-notes.md), relations were given a dual interface ($R_{\text{obj}} \mapsto R_{\text{op}}$) so a relation could sit passively as an argument of higher-order relations without flattening entities and relations into a single untyped table. Here we introduce the **symmetric dual** for entities: every entity retains a compact $O(d)$ handle $E_a \in \mathbb{R}^d$ when serving as an argument, while also supporting **functional evaluation** $f_a: \mathcal{Q} \to \mathcal{Y}$ and **gated operator action** $Op(a): \mathcal{X} \to \mathcal{X}$.

### 2.1 Four complementary functional/operator roles of an entity

#### A. Entities as curried state-transforming operators: $Op(a)$ and $Op(a, u)$ `[derived, hypothesis]`
Many entities in virtual and physical environments both *exist as objects* (can be located, compared, selected, or replaced) and *transform other entities* when applied:
- **Tools and software operators ([direction §2.1](personal-small-intelligence-direction.md#21-using-and-learning-multiple-tools)):** `grep`, `sort`, a cryptographic key, a parser, or an external calculator is an entity in the agent's inventory whose primary meaning is its input–output map $Op(a)(x) \mapsto y$.
- **Passive physical constraints and jigs (§3.3):** A wall, stop, corner fixture, or slot acts as an **idempotent projection operator** ($Op(a)^2 = Op(a)$): pushing an uncertain object $b$ into fixture $a$ projects out degrees of freedom, mechanically collapsing state uncertainty.
- **Active physical tools and couplings:** A lever, gear pair, ramp, optical lens, or a controlled pusher $Op(\text{pusher}, u)$ transforms input displacements, velocities, or poses into output states.
- **Entity-attached reference frames ([direction §1.1](personal-small-intelligence-direction.md#11-working-definition-of-intelligence)):** Every spatial object $a$ carries a local coordinate-frame operator $F_a \in \text{SE}(2)/\text{SE}(3)$ (*"view the world from $a$'s perspective"*). Relative pose between $a$ and $b$ is operator composition $g_{ab} = F_a^{-1} \circ F_b$.

**Compact parameterization via currying `[derived]`:**  
Track 2b's `BilinearPairNet` (`1.12 MB`, $O(1)$ in $N$; [Track 2b contract](memory-interface-v6-track2b-contract.md)) already learns ordered non-abelian ternary bindings $(a, b) \mapsto c$ **[read]**. Currying the first argument over `v6`'s shared basis bank $\{B_h\}_{h=1}^H$ turns an entity handle $E_a \in \mathbb{R}^d$ into an operator:
$$Op(a) = \sum_{h=1}^H \alpha_h(E_a)\, B_h \in \mathbb{R}^{d \times d}, \qquad Op(a, u) = \sum_{h=1}^H \alpha_h(E_a, u)\, B_h$$
with **$O(d)$ persistent parameters per entity** (never storing a dense $d \times d$ matrix per entity).

**Transfer of relation algebra to entities `[derived, hypothesis]`:**  
Once entities expose gated operators $Op(a)$, structural properties previously restricted to relations become discoverable on entities:
- **Idempotence** ($Op(a) ; Op(a) = Op(a)$): mechanical stops, alignment jigs, `sort`, `dedup`, clamping filters;
- **Inverses** ($Op(a_{\text{inv}}) ; Op(a) = \text{id}$): lock vs. unlock key, encode vs. decode tool, $+1$ vs. $-1$ actuator;
- **Commutativity vs. non-commutativity** ($Op(a) ; Op(b) \stackrel{?}{=} Op(b) ; Op(a)$): independent toggles vs. order-sensitive assembly or non-abelian rigid motions;
- **Compound entities / assemblies:** docking attachment $a$ onto tool $b$ forms a composite entity with operator $Op(b) \circ Op(a)$.

#### B. Entities as probe-response / implicit functions: $f_a: \mathcal{Q} \to \mathcal{Y}$ `[familiar, hypothesis]`
To represent extended geometry, temporal extent, and local material behavior without grids, an entity $a$ defines a conditioned function $f_a(q) = g(E_a, q)$ mapping a probe $q \in \mathcal{Q}$ to a predicted response $y \in \mathcal{Y}$ plus local epistemic uncertainty $\sigma_a(q)$:

1. **Extended spatial shape & contact mechanics:**
   In $a$'s local coordinate frame, $f_a: \mathbb{R}^2 \text{ (or } \mathbb{R}^3\text{)} \to \mathbb{R} \times \mathbb{R}^k$ maps a probe point $q$ to signed boundary distance $\phi_a(q)$ (an implicit Signed Distance / Support Function **[familiar]**) alongside surface normal $\nabla_q \phi_a(q)$ and local surface properties (e.g., friction/compliance).
   - *Connection to `views3` `[derived]`*: A $K$-branch `min`/`max` (`logsumexp`) combination of affine half-spaces—the continuous counterpart of `views3`'s $K$-branch soft-OR readout—represents convex polygons and non-convex unions of parts (such as a T-block = stem rectangle $\cup$ crossbar rectangle, slots, or L-brackets) in **dozens of floats** rather than pixel grids or dense point clouds.
   - *Functional contact check `[derived]`*: Contact between two extended entities $a, b$ at relative pose $g_{ab}$ is evaluated over their shape functions (e.g., clearance $\min_q [\phi_a(q) + \phi_b(g_{ab}^{-1} q)] = 0$, with contact normal and lever arm read directly from the minimizing witness $q^*$).
2. **Temporal trajectories & processes:**
   An ongoing motion or event is a function of continuous elapsed time $a: \tau \mapsto x_a(\tau)$ over a compact local basis (constant velocity, damped harmonic mode, exponential relaxation, or regime ODE flow). Temporal relations (`meets`, `overlaps`, `time_to_contact`, `phase_locked`) become functionals evaluated on pairs $(a(\cdot), b(\cdot))$.
3. **Partial knowledge of a single entity (per-probe support) `[derived, hypothesis]`:**
   Unlike a bare point embedding, a function representation $(f_a(q), \sigma_a(q))$ tracks **where in probe space $\mathcal{Q}$ entity $a$ has actually been observed**:
   - Probing the left stem of a T-block collapses $\sigma_a(q)$ locally on that face while leaving the unprobed back face or off-axis mass distribution high-uncertainty.
   - Calling a new tool on small inputs leaves $\sigma_{\text{tool}}(q)$ high outside the tested input domain.
   - This turns [direction §1.1](personal-small-intelligence-direction.md#11-working-definition-of-intelligence) (*"digesting input from different perspectives"*) into sequential function identification: **active probing (§2.2)** queries $q^* = \arg\max_q \text{VoI}(q; \sigma_a)$, **question asking (§2.3)** asks about $f_a(q^*)$ when probing is risky or private, and **habit suspension (§2.5)** deliberately probes $q \notin \mathcal{Q}_{\text{habit}}$.

#### C. Entities as Yoneda evaluation functionals over relations `[read, familiar, derived]`
By the **Yoneda perspective** **[familiar]**, an object is characterized up to isomorphism by how all morphisms map into and out of it. Two confirmed findings in this repository already instantiate the finite neural version of this principle:
- In [types from operator geometry v1](set-types-geometry-v1-results.md), raw entity vectors $E_a$ failed held-out type transfer (`0.29–0.67` false meaningless), whereas reading each entity **as a function of operators** ($r \mapsto \|M_r E_a\|$) transferred entity types at **`1.000`** **[read]**.
- In [Track 2a](memory-interface-v6-track2a-contract.md), entities from independently trained worlds with orthogonal point spaces (`|cos(E^A, E^B)| ≈ 0.08`) aligned at **`1.0000` zero-anchor accuracy** purely from their relational action structure **[read]**.

**[hypothesis]** Making this functional view explicit solves **online unknown-entity introduction** ([direction §4](personal-small-intelligence-direction.md#4-how-the-post-v6-core-bridges-into-the-north-star-system)): a newly encountered entity $a_{\text{new}}$ with no pre-existing feature vector starts as an underdetermined constraint functional $\{r_i \mapsto y_i\}$, narrowing onto a sharp code $E_{a_{\text{new}}}$ as interactions accumulate.

#### D. Unifying sharp entities, uncertain continuous beliefs, and concepts as projectors / region operators `[familiar, hypothesis]`
In operator and subspace algebras (**[familiar]** Birkhoff–von Neumann quantum logic; density / covariance operators; box/ellipsoid embeddings):
- a **fully localized entity** corresponds to a minimal rank-1 projector / point support;
- an **uncertain or partially observed entity** corresponds to a bounded positive operator / belief funnel;
- an **affordance class, type, or spatial goal zone** corresponds to a higher-rank subspace or region projector $P_C$ ($P_C^2 = P_C$).

Constraint contraction (Track 1c) and physical funnel execution (§3.3) then share the same semantics: **monotone volume/rank contraction** of an entity-state operator until it lands inside a goal projector $P_{\text{goal}}$.

---

### 2.2 Three guardrails from prior local negative results

1. **Never merge passive argument slots and operator slots into one untyped vector table `[read]`:**
   In `dual_route_truth v1` (recorded in [relations as objects](relations-as-objects-notes.md#what-relations-as-objects-means-here)) and `relation-codes-check-v1` ([architecture §1.2](architecture-and-next-directions.md#separate-core-spaces-for-relations-vs-entities)), conflating entity positions with relation operators degraded compositional inference (`1.00 → 0.53`). Maintain **role-separated readouts** $(E_a,\; Op(a) = \Gamma(E_a))$ guarded by a learned **applicability mask** ([types from geometry v1](set-types-geometry-v1-results.md)): inert entities have closed operator gates, while tools, frames, jigs, and contact bodies open typed domain/range gates.
2. **Enforce $O(d)$ per-entity storage via shared banks (Theorem B1 safeguard) `[derived]`:**
   Giving each entity an unconstrained $d \times d$ matrix costs $\Theta(N d^2)$ bytes and leaves $\ge \operatorname{rank}(E) - |S|$ unconstrained nullspace directions on few told examples ([architecture §4.1 B1](architecture-and-next-directions.md#b1--exact-source-span-nullspace-for-fixed-codes-p1-corrected-derived)). Both $Op(a)$ and $f_a(q)$ must factor through shared basis banks $\{B_h\}$ or low-rank conditioned adapters (`BilinearPairNet`).
3. **Check intermediate domain/funnel compatibility when composing entity-operators `[read, derived]`:**
   As established in [relation-algebra code space](relation-algebra-code-space-notes.md#composition-is-not-implied-by-correct-facts), raw matrix multiplication $M_s M_r$ does not equal entity-space relation composition unless intermediate states remain on the valid manifold. Chaining $Op(a_2) \circ Op(a_1)$ requires verifying that $Op(a_1)$'s image lies inside $Op(a_2)$'s applicability domain or physical precondition funnel.

---

## 3. Continuous and Hybrid Relations Across Space and Time

### 3.1 Stratified `(mode, fiber)` relational representation `[derived, hypothesis]`

Rather than choosing between purely discrete predicates (`left_of(a, b)`) and purely unstructured continuous vectors, represent any hybrid relation between entities $(a, b)$ as a **stratified pair** $(m, \theta_m)$:

- **Discrete base mode $m \in \mathcal{M}$:** Qualitative topological, contact, or temporal regime (e.g., `disjoint`, `point_contact_stem`, `line_contact_sticking`, `sliding_plus`, `inside`, `simultaneous`). Modes live natively in the post-`v6` discrete core (`views3`, Track 1c `mac_selective`, Track 1b `IDA*-TT`).
- **Mode-conditioned continuous fiber $\theta_m \in \Theta_m$:** Metric coordinates defined on the submanifold of mode $m$ (e.g., relative pose $g_{ab} \in \text{SE}(2)$ in `disjoint`; 1D edge offset $s \in [-L, L]$ plus relative angle $\phi$ in `point_contact`; offset $s$ alone in `line_contact_sticking`; relative rate $\dot{\theta}_m$ and elapsed duration $\Delta t$).

**Dimensionality reduction through contact `[derived, familiar]`:**  
Tighter physical constraints **shrink** the continuous fiber dimension ($\dim \Theta_{\text{free}} = 3 \to \dim \Theta_{\text{point}} = 2 \to \dim \Theta_{\text{line}} = 1 \to \dim \Theta_{\text{locked}} = 0$). Contact modes act as lower-dimensional submanifolds that simplify continuous prediction and control rather than complicating it.

**Qualitative predicates as signed guard projections `[derived]`:**  
Discrete spatial/temporal relations correspond to sign/level-set conditions $[\phi_r(\theta_m) \ge 0]$ or $[\|\phi_r(\theta_m)\| \le \epsilon]$ on continuous fibers—generalizing `v6`'s thresholded bilinear logits $[\ell_r > 0]$ so the pre-threshold scalar carries metric meaning as **signed distance to a regime boundary (guard)**.

---

### 3.2 Lie-generator operators for continuous space and event-driven time `[derived, familiar, hypothesis]`

Allocating a separate discrete relation index $r$ for every continuous displacement, angle, or duration is infeasible. Instead, `v6`'s shared basis bank extends to **continuously parameterized operator families** $G(\theta)$:

1. **Abelian / orthogonal continuous families via $O(d)$ block generators:**
   Parameterize infinitesimal generators $A_k$ in block-diagonal $2 \times 2$ Givens/Fourier/scaling blocks (or low-rank skew-symmetric combinations $B_h - B_h^\top$). Then $G(\theta) = \exp\bigl(\sum_k \theta_k A_k\bigr)$ costs $O(d)$ time and storage and satisfies by construction **[derived]**:
   - **Exact continuous converse:** $G(\theta)^{-1} = G(-\theta)$ (reducing to transpose $G(\theta)^\top$ for orthogonal generators, directly generalizing `v6`'s `(cf, cb)` swap);
   - **Exact additive composition:** $G(\theta_1) G(\theta_2) = G(\theta_1 + \theta_2)$ for commuting generators;
   - **Irreducibility & identifiability note `[read]`:** Per Schur's lemma in [geometric deep learning notes](geometric-deep-learning-notes.md#representations-intertwiners-and-schurs-lemma-31-standard-theory), a single planar rotation block has a 2D commutant ($\mathbb{C}$), whereas pairing rotation with reflection ($\text{O}(2)$ / dihedral action) acts absolutely irreducibly on $\mathbb{R}^2$, fixing basis alignment up to scalar scale.
2. **Non-abelian rigid transforms ($\text{SE}(2)/\text{SE}(3)$):**
   Because planar/spatial rotations and translations do not commute ($g_{AC} = g_{AB} \circ g_{BC} \ne g_{BC} \circ g_{AB}$), additive encodings fail—mirroring Track 2b's non-abelian dihedral $D_{512}$ benchmark where symmetric sum scored `0.3408` while ordered multiplicative `BilinearPairNet` scored `0.9815` **[read]** ([Track 2b contract](memory-interface-v6-track2b-contract.md)). Relative spatial transforms must compose via group-structured or ordered bilinear operators in object-centric frames.
3. **Event-driven (semi-Markov) continuous time `[familiar, hypothesis]`:**
   Rather than advancing the discrete planner on fixed $\delta t$ ticks, treat duration $\Delta t \in \mathbb{R}_{\ge 0}$ and control law parameters $u$ as continuous fibers on **mode-to-mode transitions** $(m_k, u_k, \Delta t_k) \to m_{k+1}$ (**[familiar]** Hybrid Automata, Henzinger 1996; Semi-Markov Options, Sutton et al. 1999). Inside mode $m_k$, smooth dynamics $\dot{\theta} = f_{m_k}(\theta, u; \psi)$ integrate to the next guard crossing $\phi_{m_k \to m_{k+1}}(\theta) = 0$. A multi-second manipulation sequence remains **$L = 4\text{–}8$ discrete mode hops**, staying squarely inside Track 1b's verified search horizon.

---

### 3.3 Replacing discrete entity `snap` with manifold/funnel snapping and continuous contraction `[familiar, derived, hypothesis]`

Without a finite $N$-entity table $\{E_1, \dots, E_n\}$ to snap continuous states onto, two mechanisms prevent continuous rollout drift:

1. **Algebraic loop closure and metric interval contraction on the working-memory slate:**
   On Track 1c's bounded working-memory slate ($m \approx 16\text{–}64$ active entities; [Track 1c contract](memory-interface-v6-track1c-contract.md)):
   - *Spatial cycle consistency:* enforce $g_{AB} \circ g_{BC} \circ g_{CA} = \text{id}$ across observed and predicted relative transforms via lightweight Gauss–Newton / Lie-algebra relaxation;
   - *Temporal & metric interval contraction:* propagate duration and rate bounds $t_j - t_i \in [l_{ij}, u_{ij}]$ via Simple Temporal Network (STN) shortest-path / arc-consistency updates $D_y \leftarrow D_y \cap (D_x + [l_{xy}, u_{xy}])$ (**[familiar]** Dechter, Meiri & Pearl 1991)—the exact continuous-interval counterpart of Track 1c's `mac_selective` domain contraction **[derived]**.
2. **Guarded control funnels and mechanical `snapping`:**
   In physical manipulation, uncertainty need not be fought purely by high-precision open-loop prediction: compliant contact modes and stabilizing feedback laws contract a wide tube of initial states onto a lower-dimensional goal manifold (**[familiar]** Mason 1985 mechanics of pushing; Lozano-Pérez, Mason & Taylor 1984 preimage backchaining; Burridge, Rizzi & Koditschek 1999 sequential composition of funnels). Deliberately sliding an object along a guide wall or into a stable pushing wedge acts as a **physical `snap`**, resetting continuous drift at mode boundaries.

---

### 3.4 Separating geometric guard distance from epistemic uncertainty `[derived, hypothesis]`

In discrete `v6`, pre-threshold logit margin (`v3_margin_pos`) serves directly as an epistemic confidence signal **[read]**. In continuous/hybrid environments, **two distinct quantities would collapse into one if left unseparated**:

1. **Signed geometric guard margin $\phi_m(\theta)$:** Physical proximity to a regime switch, contact break, obstacle, or slip cone boundary (which can be near zero even under perfect perception and a perfectly known model).
2. **Epistemic uncertainty $\Sigma_\psi$ (and per-probe $\sigma_a(q)$):** Model uncertainty over unobserved latent physical or tool parameters $\psi$ (e.g., hidden center of mass, mass ratio, friction coefficient $\mu$, restitution, deadzone, or tool delay) and unprobed object regions.

Maintaining $(\phi_m(\theta), \Sigma_\psi)$ separately sharpens both interactive exploration ([direction §2.2](personal-small-intelligence-direction.md#22-navigating-unknown-environments-virtual-and-real)) and question-asking ([direction §2.3](personal-small-intelligence-direction.md#23-asking-questions-beyond-internal-inconsistency-alone)):

- **1–2 touch active system-identification probes (§2.2):** When entering an episode with an unfamiliar object (e.g., a T-block with unknown off-center mass distribution), $\Sigma_\psi$ is high. Rather than executing a committed push that could spin out, the agent selects a gentle, reversible off-center tap probe whose observed angular/linear response collapses $\Sigma_\psi$ in 1–2 interactions.
- **All five question/epistemic triggers in space-time (§2.3):**
  1. *Contradiction:* Spatial loop closure fails ($g_{AB} g_{BC} \ne g_{AC}$) or observed motion violates every known mode's conserved invariants $\to$ unmodeled external force, hidden tether/joint, or sensor fault.
  2. *Epistemic unfamiliarity:* Residual error stays high across all rigid/piecewise-smooth modes $\to$ novel regime (e.g., deformable, magnetic, or non-stationary object).
  3. *Decision-relevant VoI:* Posterior spread $\Sigma_\psi$ straddles a bifurcation between two discrete mode plans (e.g., push stem vs. hook crossbar); self-probe via a gentle tap when reversible, or ask the user when probing is costly.
  4. *Underspecified user intent:* Continuous goal tolerances, speed-vs-gentleness trade-offs, or keep-out preferences private to the user.
  5. *Safety / irreversibility gate:* When reachability / Control-Barrier tube uncertainty $\Sigma_\psi$ overlaps an irreversible guard $\phi_{\text{hazard}}(\theta) \le 0$ (edge drop, fragile collision, irreversible actuator command), pause and request confirmation.

---

### 3.5 Integration with Consolidation (§2.4), Habit Suspension (§2.5), Practice (§2.6), and Upgradability (§2.7)

- **Two-Gate Consolidation ([direction §2.4](personal-small-intelligence-direction.md#24-continuous-learning-while-barely-growing-in-size-two-gate-consolidation)):**
  Raw high-rate sensory trajectories stay transient in bounded immediate/active-work buffers ([continuous sensory memory](continuous-sensory-memory-notes.md)). Gate 1 promotes only recurring, utility-positive **hybrid funnel skills**—not memorized trajectory tables—keeping long-term parameter growth $O(\text{compiled funnels})$, measured in kilobytes rather than $10\text{–}100\text{ MB}$ behavioral-cloning policies.
- **Habit suspension as homotopy / contact-face switching ([direction §2.5](personal-small-intelligence-direction.md#25-suspending-learned-behavior-to-try-a-new-perspective-breaking-local-consistency)):**
  In continuous control, the local-consistency trap manifests as **contact-face or homotopy-class lock-in**: repeatedly pushing from a habitual face works adequately in open space while blinding the agent to faster leverage on another face or an alternative topological path around obstacles. Suspending the habitual mode $m_{\text{habit}}$ forces the planner (`IDA*-TT`) to synthesize a trajectory through an excluded contact face or opposite winding class, reconciling discovered leverage/shortcuts with the baseline model.
- **Practice & continuous variation generators $\mathcal{G}$ ([direction §2.6](personal-small-intelligence-direction.md#26-practice-as-learning-the-generative-pattern-of-valid-variations)):**
  In space-time, §2.6's $(C, \mathcal{G})$ skill factorization takes an exact group-theoretic form:
  - *Invariant core $C$:* relative contact invariant and funnel convergence condition in object-centric coordinates;
  - *Variation generators $\mathcal{G}$:* continuous spatial frame equivariance ($\text{SE}(2)/\text{SE}(3)$), discrete mirror/shape symmetries ($\mathbb{Z}_2$: left-flank push $\leftrightarrow$ right-flank push), and quasi-static time-rescaling ($\tau \mapsto \alpha \tau$ within non-inertial slip bounds).
  Practicing a contact skill in one pose/speed immediately yields zero-storage variations across all workspace poses and orientations, and constrained optimization over $\mathcal{G}$ adapts smoothly when a new obstacle $B$ blocks the default approach angle.
- **Core upgradability ([direction §2.7](personal-small-intelligence-direction.md#27-upgradable-intelligence-core-without-losing-personal-knowledge)):**
  Each promoted hybrid skill exports a core-agnostic declarative spec $(\text{precondition region}, C, \mathcal{G}, \text{guard } \phi_{\text{post}}, \text{boundary rollouts})$ in Portable Personal State, while core-specific local feedback gains or residual dynamics heads remain rebuildable cache.

---

## 4. Failure Modes and Honest Scope Boundaries

1. **Zeno / chattering contact regimes `[familiar, derived]`:**
   Rapid impacts or stick-slip chatter near $\phi_m(\theta) \approx 0$ generate arbitrarily many mode switches in finite time, stalling event-level search unless absorbed via hysteresis bands or quotiented into a composite macro-mode (e.g., `resting_contact` or `chatter_sliding`, extending Track 1b quotient discovery).
2. **Minton-style mode over-segmentation vs. under-segmentation `[read, derived]`:**
   Approximating smooth nonlinear dynamics with too many piecewise-linear modes inflates discrete branching $b$ ([Track 1b Minton blowup](memory-interface-v6-track1b-contract.md) **[read]**), whereas merging sticking and sliding blurs opposite control responses. Mode splitting must be gated by persistent kink/residual surprise and compression utility ([continuous sensory memory](continuous-sensory-memory-notes.md#accumulating-surprises-before-changing-shared-knowledge)).
3. **Downward-refinement failure across sequential funnels `[familiar, derived]`:**
   An abstract mode edge $m_1 \to m_2$ is valid only when $m_1$'s exit set lands inside $m_2$'s backward reachable funnel (the hybrid analogue of [architecture §3.1](architecture-and-next-directions.md#scaling-beyond-uninformed-exponential-search-guided-backtracking-and-hierarchies-added-2026-11-29)'s coarse-abstraction caveat). Failed transitions require explicit funnel preimage guards and online `bump-and-replan` with nogoods ([Track 1b recovery](memory-interface-v6-track1b-recovery-followup.md) **[read]**).
4. **Rigid / piecewise-smooth scope boundary `[derived]`:**
   Low-dimensional entity frames + $K$-branch implicit shapes cleanly compress rigid, articulated, and piecewise-smooth mechanisms; continuum media (fluids, cloth, granular piles) lack finite rigid frames and require coarse keypoint/field reductions rather than pretending 3-DoF/6-DoF frames suffice.

---

## 5. Complexity Targets & Candidate CPU-Native Progression (Post-Phase D / Phase E)

Per [computation reporting](computation-reporting.md), any future hybrid contract must keep scientific accuracy and nondeterministic runtime separate, and hold strict CPU/byte budgets:

- **Target storage & time orders `[derived]`:**
  - *Per-entity state:* $O(d + k_{\text{shape}} + k_\psi)$ (`float32`, $\le 1\text{ KB}$/entity; zero $\Theta(\epsilon^{-D})$ spatial grids and zero $d \times d$ per-entity matrices).
  - *Shared continuous/hybrid operator bank:* $O(d H + d_{\text{in}} d_h)$ ($\sim 1\text{–}5\text{ MB}$ total core footprint on CPU, comparable to `views3` `3.40 MB` + `BilinearPairNet` `1.12 MB`).
  - *Working-memory constraint & STN/loop relaxation:* $O(I_{\text{relax}} m^3)$ on an $m \le 64$ active entity slate.
  - *Hybrid mode planning:* $O(b_{\text{modes}} L_{\text{modes}})$ stack memory via `IDA*-TT` over $L_{\text{modes}} \le 10$ event transitions, plus $O(K_{\text{ode}})$ local flow evaluations per candidate mode edge.

### Candidate 3-rung benchmark ladder (all fast, deterministic, CPU-native)

1. **Rung E1 — Continuous Lie-group, implicit-shape, and metric-temporal relations (static/kinematic):**
   - Learn $\text{SO}(2)$, $\text{SE}(2)$, $K$-branch implicit 2D shapes $f_a(q)$, and metric interval relations from sparse continuous examples.
   - *Tests:* Exact continuous converse $G(-\theta)$ and non-abelian pose composition $g_{AC} = g_{AB} \circ g_{BC}$; loop-closure contradiction detection; continuous STN/pose-tube domain contraction vs. grid-discretized baselines at matched byte/CPU budgets.
2. **Rung E2 — Unknown-parameter 1D/2D hybrid mechanisms & entities-as-operators:**
   - Interactive sliders, stops/jigs (idempotent projection entities), coupled levers/gears, and latches with hidden physical parameters $\psi$ (mass, friction, gear ratio, deadzone).
   - *Tests:* Event-driven mode discovery vs. fixed-$\delta t$ latent rollout drift; 1–2 probe active system identification of $\psi$; discovering and composing idempotent stop/jig entities as mechanical uncertainty-collapsing `snaps`.
3. **Rung E3 — Unknown-Physics Relational Push-T & Multi-Object Assembly (`pymunk` / analytic 2D rigid contact):**
   - Contrast a `< 5 MB` hybrid relational core against parameter- and compute-matched continuous MLP/RNN/behavioral-cloning baselines across four generalization axes that break trajectory memorization:
     1. **Hidden physics shifts:** episode-specific off-center mass (CoM) and friction $\mu$, solvable in 1–2 gentle tap probes before pushing;
     2. **Relational moving goals:** *"align T-block $A$'s stem flush against object $B$'s long face"* (relative frame invariant $C$) rather than a memorized absolute canvas coordinate;
     3. **Workspace obstacles & habit suspension:** blocking the habitual contact corridor so the agent must suspend its default push face and synthesize a valid symmetric/alternative contact sequence via $\mathcal{G}$ and `IDA*-TT`;
     4. **Tool-entity swap:** switching a point pusher for a wide paddle or L-pusher ($Op(\text{tool}, u)$ adaptation from a few contact probes).

---

## 6. Primary-Source Literature Checkpoints Before Any Phase E Contract

Per [literature review](literature-review.md), before freezing any Rung E1–E3 contract we must review primary sources and record shared findings, baselines, and setting differences in [prior work](prior-work.md) across:
1. **Mechanics of pushing, preimage backchaining, and sequential funnels** (Mason 1985; Lozano-Pérez, Mason & Taylor 1984; Erdmann & Mason 1988 sensorless manipulation; Burridge, Rizzi & Koditschek 1999; Tedrake LQR-Trees; Hogan & Rodriguez 2020 reactive planar manipulation with hybrid modes).
2. **Hybrid automata, mode identification, and TAMP** (Henzinger 1996 hybrid automata; Garrett et al. 2021 integrated Task and Motion Planning; Toussaint 2015 Logic-Geometric Programming; Zeno/chattering regularization).
3. **Temporal relation algebras and metric constraint networks** (Allen 1983 interval algebra; Dechter, Meiri & Pearl 1991 Simple Temporal Networks; Semi-Markov Decision Processes / Options).
4. **Lie-group / steerable representations and implicit shape functions** (Cohen & Welling 2016 steerable/group-equivariant representations; Park et al. 2019 DeepSDF / low-rank conditioned implicit fields; extending [geometric deep learning notes](geometric-deep-learning-notes.md)).
5. **Dual state-operator / functional object representations and interactive system identification** (Yoneda / algebra-of-observables formulations, hypernetworks / curried bilinear operators, and active physical probing / system-identification baselines alongside modern Push-T behavioral cloning such as Chi et al. 2023 Diffusion Policy as a paradigm reference).
