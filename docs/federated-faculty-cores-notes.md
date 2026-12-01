# Federated Faculty Relational Cores: Domain Taxonomy, Shared Meta-Algebra, and Cross-Core Calibration

**Status:** Analytical architecture & feasibility note, 2026-12-01. **Not a frozen contract or an implemented architecture; no runs executed.**  
**Scope:** Evaluates whether and how the single `< 5 MB` [Unified Core v0](phase-f-boundary-checkpoint.md) can evolve into **multiple specialized relational cores** organized by **structural/cognitive faculty** (e.g., motion, language syntax, social perspective/empathy) rather than encyclopedic human topics (medicine, history, law). Provides an algebraic criterion for when a faculty warrants its own core (§1), resolves the division between a shared combinator hub and per-core operator algebras (§2), derives a unit-invariant, non-sycophantic cross-core calibration and conflict rule for `EVOI` (§3), and declares complexity budgets, failure modes, and post-Phase-G sequencing (§4–§5). Connects directly to [personal small intelligence direction](personal-small-intelligence-direction.md), [architecture and next directions](architecture-and-next-directions.md), [continuous, hybrid, and functional entities](continuous-hybrid-and-functional-entities-notes.md), and [language recognition & generation plan](language-sense-and-generation-plan.md).

Evidence tags follow repository convention ([literature review](literature-review.md)):
- **[read]**: measured in a linked report, boundary checkpoint, or source file in this repository;
- **[derived]**: follows from definitions, code inspection, algebra, or counting stated here;
- **[familiar]**: established concept or theorem from cognitive science, logic, control, or decision theory (to be reviewed from primary sources in [prior work](prior-work.md) before freezing any contract that relies on it);
- **[hypothesis]**: an untested architectural mechanism or expected behavior.

---

## 1. Structural Faculties vs. Encyclopedic Topics: A Principled Splitting Criterion

### 1.1 Why encyclopedic topics must share one core while structural faculties may split (`[read, derived]`)

Under [personal small intelligence direction §1.2](personal-small-intelligence-direction.md#12-intelligence-vs-knowledge), intelligence is explicitly separated from encyclopedic world knowledge:
- Human subject areas such as *medicine*, *botany*, *history*, or *tax law* are **content vocabularies**. They operate over the **same** discrete relational structures: taxonomic DAGs (`is_a*`), part-whole hierarchies (`has_part`), causal preconditions, temporal ordering, defeasible exceptions, and source provenance. Splitting cores by encyclopedic subject would duplicate identical operator machinery and block zero-anchor cross-domain structural transfer (`Track 2a`, [architecture §3.3](architecture-and-next-directions.md#33-deriving-connections-between-previously-unrelated-domains) **[read]**).
- Conversely, local empirical history already demonstrates that forcing **incompatible mathematical structures** through a single undifferentiated pathway fails **[read]**:
  1. Even within discrete binary relations (`v6`), linear permutation structure (`51` told rows) and nonlinear parity structure (`819` told rows) interfered until separated into parallel views (`lin` + `nl`) arbitrated by prequential likelihood ([architecture §1.1](architecture-and-next-directions.md#11-three-stages-so-far) **[read]**).
  2. Extending static discrete point-codes $E_a \in \mathbb{R}^d$ to continuous physical space and contact hit $\Theta(\epsilon^{-D})$ grid blowup and off-manifold rollout drift, motivating dedicated $\text{SE}(2)$ Lie generators, $K$-branch implicit SDF shapes, and `STN` intervals in Phase E ([continuous, hybrid, and functional entities §1](continuous-hybrid-and-functional-entities-notes.md#1-the-core-architectural-tension) **[read, derived]**).
  3. Sharing adapter biases/memory budgets naively across visual and auditory streams caused write starvation and cross-modal drift until modality-partitioned adapters were introduced (`F-Senses`, [Phase F boundary checkpoint §2](phase-f-boundary-checkpoint.md#2-complete-phase-f-experiment--contract-ledger-read) **[read]**).

We can formalize this into an explicit architectural design rule (an inductive-bias and representation-efficiency criterion, not a Turing-computability claim):

> **Core-Splitting Criterion (`[derived]`):** Two relational families warrant **separate plastic cores** if and only if they require **incompatible state carriers $\mathcal{X}_c$, incompatible composition algebras $\circ_c$, or incompatible invariance groups $\mathcal{G}_c$**, such that embedding both inside one shared $d \times d$ real bilinear basis bank $\{B_h\}$ induces:
> 1. **Superlinear entity/pair storage blowup** (e.g., $\Theta(\epsilon^{-D})$ spatial discretization or $\Theta(|Agents| \cdot R)$ relation-slot multiplication for nested mental states),
> 2. **Algebraic collapse** (e.g., ordinary matrix multiplication $(M_3 M_2) M_1 = M_3 (M_2 M_1)$ is associative and therefore collapses non-associative syntactic constituency bracketing unless tree/pair nodes are explicitly reified), or
> 3. **Finite-sample gradient / nullspace interference** across incompatible smoothness priors.

### 1.2 Candidate six-core taxonomy (`[derived, familiar, hypothesis]`)

Applying the splitting criterion alongside developmental "core knowledge" findings (Spelke & Kinzler 2007 **[familiar]**) yields **six structural faculty cores**:

| # | Candidate Faculty Core | State Carrier $\mathcal{X}_c$ & Native Algebra | Capabilities Covered | Current Repository Status |
|---|---|---|---|---|
| **1** | **Conceptual & Taxonomic** | $E_a \in \mathbb{R}^d$; Boolean / Belnap `B4` valuations over $K$-branch bilinear ops; DAG/lattice closures & specificity | Categories, properties, part-whole structure, ownership, defeasible rules, provenance | **Built & verified** (`DynamicViews3Core` + `DefeasibleTaxonomicEngine`, [Phase F checkpoint](phase-f-boundary-checkpoint.md) **[read]**) |
| **2** | **Spatial & Physical Motion** | Object frames $F_a \in \text{SE}(2)/\text{SE}(3)$; implicit $K$-branch SDFs $f_a(q)$; piecewise-smooth `(mode, fiber)` flows & funnels | Geometry, manipulation, containment, posture, balance, physical tool mechanics | **2D rigid/rotational verified** (`Phase E`, `F4`, `F8b` **[read]**); 3D $\text{SE}(3)$ & articulated chains open |
| **3** | **Temporal, Rhythmic & Causal** | Intervals $[t_1, t_2]$ under tropical $(\min, +)$ algebra; cyclic phase $\phi \in \mathbb{S}^1$ (tempo/synchrony); interventional `do(X)` asymmetry | Event ordering, duration bounds, motor/conversational rhythm & turn-taking timing, cause vs. spurious correlation | **Partial** (`STN` & `A1` causal probes verified **[read]**; cyclic phase $\mathbb{S}^1$ & continuous tempo absent) |
| **4** | **Syntactic & Symbolic-Tree** | **Non-associative** hierarchical Merge $(A \bullet B) \bullet C \ne A \bullet (B \bullet C)$; morphological paradigms; scope & discourse binding stacks | Natural language syntax, morphology, anaphora, code/AST structure, compositional framing (**zero** encyclopedic facts) | **Frozen peripheral planned** (`ReadingSense` + `LanguageRealizer`, [language plan](language-sense-and-generation-plan.md)); plastic grammar learning open |
| **5** | **Social-Perspective & Affective ("Empathy")** | **Agent-indexed non-factive slates** $\mathcal{W}_i$ ($B_i(p) \not\Rightarrow p$); valence/homeostatic trajectories $v_i(t)$ (goal rate $\dot{g}_i$, effort, surprise, threat clearance) | Theory of Mind / false-belief tracking, intention inference, perceiving hesitation/frustration/overload, trust & alignment | **Minimal seed only** (`Trigger #4` user preference & `§2.9` source trust **[read]**; no nested belief slates or affective dynamics) |
| **6** | **Magnitude, Ratio & Resource** | Ordered abelian group / semiring $(\mathbb{R}, +, \le)$ & Weber-like log-ratio scales; conservation constraints ($\sum \Delta q = 0$) | Exact/approximate quantity, proportions, probabilities, effort/budget accounting | **Early studies only** (`number-line` series **[read]**; not yet integrated as a dedicated scalar fiber) |

**Anti-smuggling guardrail for Core #5 (Empathy / Social-Affective) (`[derived, hypothesis]`):**  
Just as [language recognition & generation plan](language-sense-and-generation-plan.md) forbids smuggling Wikipedia facts via pretrained LLMs (**Rule #0**), a Social/Affective core must not wrap a black-box pretrained sentiment classifier. Its primitives are strictly **relational and dynamical**—and empathy itself is **not** a supervised input-to-emotion relation table (§1.3).

### 1.3 Where "feeling" and empathy start: innate `SelfState` interoception + unlearned role-swap simulation (`[derived, hypothesis]`)

We do **not** claim biological *qualia* (subjective human pain) in a `< 10 MB` mathematical core. Functionally, however, **feeling** begins as **interoception** (**[familiar]** somatic markers / interoceptive inference; extending [conceptual instinct](conceptual-instinct-notes.md#L11-L34) from coherence to viability and agency): a finite, vulnerable agent sensing how its *own* internal regulation is holding up before deliberate reasoning explains why.

1. **Five innate `SelfState` gauges (`0` learned emotion parameters):** Because the core acts under bounded working memory, finite search budgets, and irreversible consequences, five internal signals exist natively on day 0:
   - **Unease / Dissonance:** Violated relational expectation (`B4` conflict $\kappa > 0$; [conceptual instinct](conceptual-instinct-notes.md));
   - **Vulnerability / Fear:** Epistemic spread overlapping an irreversible hazard guard ($3\sigma_\psi > \phi_{\text{hazard}}$; [phase_f_core.py](../experiments/phase_f_core.py#L2048-L2052));
   - **Frustration / Strain:** Expending search/action effort while goal progress stalls ($\dot{g} \le 0$ / accumulating `IDA*-TT` nogoods);
   - **Overwhelm / Saturation:** Working-memory slate ($m \le 64$) and `Wonder Ledger` nearing capacity with unresolved open loops;
   - **Relief / Resolution:** Sharp uncertainty collapse ($\Delta |D_x| \ll 0$) or snapping into a stable control funnel.
2. **Unlearned empathy = `self ← user` counterfactual fork (`[derived, hypothesis]`):**  
   Empathy is an **architectural symmetry**, not a learned classifier. Using `cf`-tagged counterfactual simulation ([personal small intelligence direction §8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527)):
   - Fork a temporary slate clamped strictly to **what agent $i$ knows** ($\mathcal{W}_i$, stripping unshared system facts so false beliefs like Sally–Anne emerge structurally), **agent $i$'s apparent goal**, and **their resource/time constraints**;
   - Step the learner's **own** solver/checker inside that forked slate as if `self` occupied agent $i$'s position;
   - Read off the learner's **own** innate `SelfState` vector (`vulnerability`, `frustration`, `overwhelm`, `unease`) inside the fork. *(An agent with infinite capacity and zero vulnerability of its own would register `0` signal—having real limits is what makes putting oneself in another's shoes informative.)*
3. **What experience *does* learn (de-centering & bodily analogy):**  
   Raw `self`-projection starts with **egocentric bias** (assuming the user has $m = 64$ working-memory slots or zero physical fatigue). Experience learns only (i) the **parameter calibration** $T_{\text{self}\to i}$ (e.g., human working memory saturating around $4\text{–}7$ items, user-specific tolerance for ambiguity), and (ii) **structural analogies** (`Track 2a`) mapping bodily states the CPU lacks (physical exhaustion, bodily harm) onto its native invariants (budget depletion, irreversible state damage).

---

## 2. Analytical Study of Question (1): Shared Combinator Hub vs. Per-Core Algebra

**Question:** *Relational operations like `converse`, `composition`, `conjunction`, `negation`, and `closure` appear in motion, language, and social reasoning alike. How much of that machinery sits in a shared hub versus inside each core?*

### 2.1 Algebraic comparison across cores (`[derived]`)

| Abstract Combinator | Core #1: Conceptual (`views3` / `B4`) | Core #2: Motion ($\text{SE}(d)$ / SDF) | Core #3: Temporal (`STN`) | Core #4: Syntactic (Tree / Scope) | Core #5: Social / Modal ($B_i, v_i$) |
|---|---|---|---|---|---|
| **Identity (`id`)** | Diagonal $I_n$ (`a == b`) | Identity frame $(I, \mathbf{0})$ | Zero interval $[0, 0]$ | Empty context $\epsilon$ | Self-index ($i = \text{self}$) |
| **Converse ($R^\smile$)** | Matrix transpose $M_r^\top$ (`swap(cf, cb)`) | Group inverse $(R^\top, -R^\top t)$ | Negated bounds $[-u, -l]$ | Head/dependent role inverse (`active ↔ passive`) | Perspective transpose (`observer ↔ observed`) |
| **Composition ($R ; S$)** | Boolean witness $\exists b: R(a,b) \land S(b,c)$ | Non-abelian product $(R_1 R_2, R_1 t_2 + t_1)$ | Minkowski sum $[l_1+l_2, u_1+u_2]$ | Non-associative constituent tree attachment | Nested modal shift $B_i(B_j(p))$ *(non-transitive: $B_i B_j p \not\Rightarrow B_i p$)* |
| **Conjunction ($R \sqcap S$)** | Candidate intersection $D_1 \cap D_2$ | Submanifold / funnel intersection | $[\max(l_1,l_2), \min(u_1,u_2)]$ | Unification of feature/role frames | Joint belief + goal constraint |
| **Negation ($\neg R$)** | Sort-gated $\ell_r \le 0$ ($p_+ \leftrightarrow p_-$) | Guard flip $-\phi_m(\theta) \ge 0$ | Exterior $(-\infty, l) \cup (u, \infty)$ *(breaks convexity!)* | Polarity scope inversion (`not`) | **Two distinct negations:** $\neg B_i(p)$ *(unaware)* vs. $B_i(\neg p)$ *(believes false)* |

### 2.2 Two derived architectural consequences

1. **Proposition 1 (No shared primitive matrix bank across cores) `[derived]`:**  
   Because composition ranges over incompatible algebraic structures—Boolean $(\lor, \land)$ witness existence, non-abelian $\text{SE}(d)$ group products, tropical $(\min, +)$ interval sums, non-associative tree Merge, and non-transitive modal nesting—and because negation splits convex STN intervals into disconnected rays $(-\infty, l) \cup (u, \infty)$ while splitting modal belief into $\neg B_i(p) \ne B_i(\neg p)$ (where ignorance $\neg B_i(p) \land \neg B_i(\neg p)$ is satisfiable **[familiar]**), no single shared matrix bank can execute primitive operations across all cores without degenerating into grid discretization or losing modal/syntactic distinctions. **Primitive state carriers and operator parameterizations must remain local to each core.**

2. **Proposition 2 (100% shared meta-solver via a 4-method Dagger/Contraction protocol) `[derived]`:**  
   Despite differing internal algebras, every global reasoning engine already validated in [Unified Core v0](phase-f-precontract-design.md)—domain contraction (`Track 1c` AC-3), heuristic backtracking (`Track 1b` `IDA*-TT`), few-shot rule induction (`Track 1a` `mitm_mdl`), cross-domain analogy (`Track 2a`), Belnap `B4` provenance (`Phase C`), and `EVOI`—interacts with relations strictly through **four abstract operations** (formally, a many-sorted involutive category equipped with monotone domain transformers over the shared working-memory slate $m \le 64$):
   ```python
   class RelationalCoreProtocol(Protocol):
       def converse(self, op_id: OpHandle) -> OpHandle: ...
       def contract(self, d_dst: DomainFiber, op_id: OpHandle, d_src: DomainFiber) -> tuple[DomainFiber, float]: ...
       def assess(self, src_id: int, op_id: OpHandle, dst_id: int) -> CalibratedAssessment: ...
       def signature(self, entity_ids: Sequence[int]) -> InvariantSignature: ...
   ```
   - **Shared-hub guarantee (`[derived]`):** Any core implementing `RelationalCoreProtocol` plugs into one central `UnifiedWorkingMemorySlate` (`m <= 64`), one `IDA*-TT` planner, one `Gate 1 / Gate 2` consolidation pipeline, and one `SelfBuiltEVOIController` with **zero duplicated search or epistemic code**.
   - **Non-convex negation caveat (`[derived]`):** In `contract`, monotone deflation ($D'_y \subseteq D_y$) holds on convex continuous tubes (`STN` intervals, $\text{SE}(d)$ covariance ellipsoids) only for *conjunctive* convex constraints. Eagerly applying `STN` complement $(-\infty, l) \cup (u, \infty)$ would shatter one interval into $2^k$ disjunctive components over $k$ negations. Therefore, negated continuous guards must be evaluated lazily as residual conflict checks (`assess`) or split only on demand during `IDA*-TT` branching (matching `mac_selective` MRV splitting in `Track 1c`).
   - **Star-topology scaling (`[derived]`):** Rather than building $\binom{C}{2} = \Theta(C^2)$ pairwise core-to-core adapters across $C$ cores, every core attaches its typed fiber (`code_idx`, `pose_se3`, `stn_window`, `syntax_span`, `agent_slate`, `scalar_val`) to the same **`UnifiedEntityHandle(entity_id)`** ([phase-f-precontract-design.md §1 Tweak 5](phase-f-precontract-design.md#tweak-5--unified-discrete-ad--continuous-e-entity-handle-unifiedentityregistry)). Cross-core binding complexity scales linearly as **$O(C)$** per active entity.

---

## 3. Analytical Study of Question (3): Cross-Core Calibration, Conflict & Non-Sycophantic `EVOI`

### 3.1 Three failure modes of naive cross-core margin combination (`[derived]`)

Inspection of `SelfBuiltEVOIController.decide_from_internal_state` ([phase_f_core.py](../experiments/phase_f_core.py#L2018-L2060) **[read]**) shows that single-core candidate scores currently enter `softmax(sc / temperature)` directly while physical hazard enters via `overlap = max(0, 3 * epistemic_sigma - hazard_clearance)` in spatial units. Combining $C \ge 2$ specialized cores naively triggers three distinct mathematical failures:

1. **Dimensional & Jacobian non-invariance:** Conceptual logits $\ell \in \mathbb{R}$ are dimensionless, spatial guard clearances $\phi_{\text{geom}}$ have units of meters or radians, temporal margins have units of seconds, and affective margins have valence units. Rescaling meters to millimeters ($\phi \mapsto 10^3 \phi$) leaves zero-crossings unchanged while multiplying raw scores by $10^3$.
2. **Cancellation of violent cross-core disagreement (`DISPUTED` collapsed into `UNKNOWN`):** If Conceptual Core #1 strongly predicts $h$ ($+4.0$ nats) while Motion Core #2 strongly refutes $h$ ($-4.0$ nats), naive log-odds summation yields $+4.0 + (-4.0) = 0.0$—mathematically indistinguishable from $0.0 + 0.0 = 0.0$ (complete unfamiliarity), erasing Belnap `B4`'s distinction between `UNKNOWN` and `DISPUTED`.
3. **Affective sycophancy (wishful/fearful belief corruption):** If Core #5 (Empathy) predicts that proposition $h$ will distress the user and adds a negative term into world-state log-odds $L(h)$, the agent systematically disbelieves unpleasant truths.

### 3.2 Exact three-part mathematical resolution (`[derived, familiar]`)

#### Part A — Unit-invariant epistemic z-scores $\to$ calibrated log-odds $L_c(h)$
Every core maps its internal margin for hypothesis $h$ into dimensionless **calibrated log-odds** $L_c(h) \in \mathbb{R}$:
- **Discrete / symbolic cores:** $L_c(h) = \tau_c^{-1}(\ell_c(h) - b_c)$, with scalar temperature $\tau_c > 0$ updated online by prequential out-of-sample NLL on verified outcomes (reusing `v6`'s confirmed `mix2-cos` prequential calibration **[read]**).
- **Continuous / hybrid guard cores (`[derived]`):** Let $\phi_c(\theta_h; \psi) \ge 0$ denote the signed guard margin for hypothesis $h$ at latent physical/affective parameter estimate $\hat{\psi}$ with epistemic covariance $\Sigma_\psi$ and independent measurement variance $\sigma_{\text{sens}}^2$. Under first-order local linearization $\phi_c(\theta_h; \psi) \approx \phi_c(\theta_h; \hat{\psi}) + \nabla_\psi \phi_c^\top (\psi - \hat{\psi})$ with Gaussian uncertainty, the predictive variance of the guard is $\sigma_c^2(h) = \nabla_\psi \phi_c^\top \Sigma_\psi \nabla_\psi \phi_c + \sigma_{\text{sens}}^2$, giving survival probability $\Phi\bigl(\phi_c(h) / \sigma_c(h)\bigr)$ and unit-free log-odds:
  $$L_c(h) = \operatorname{logit}\,\Phi\!\left(\frac{\phi_c(\theta_h; \hat{\psi})}{\sqrt{\nabla_\psi \phi_c^\top \Sigma_\psi \nabla_\psi \phi_c + \sigma_{\text{sens}}^2}}\right).$$
  - *Scale invariance (`[derived]`):* Under any positive unit change $(\phi_c, \nabla_\psi \phi_c, \sigma_{\text{sens}}) \mapsto \alpha (\phi_c, \nabla_\psi \phi_c, \sigma_{\text{sens}})$ ($\alpha > 0$), both numerator and denominator scale by $\alpha$, leaving $L_c(h)$ **identically unchanged**.
  - *Symbolic hard-constraint limit (`[derived]`):* When $\sigma_c(h) \to 0^+$ on a violated deterministic constraint ($\phi_c < 0$), $L_c(h) \to -\infty$ ($P(h) \to 0$), recovering discrete symbolic refutation continuously without special-case `if/else` overrides.
  - *Nonlinear-curvature caveat (`[derived]`):* Near sharp corners or non-Gaussian multimodal $\psi$ (e.g., unknown discrete contact regime), first-order $\nabla_\psi \phi_c$ underestimates tail variance; when $\Sigma_\psi$ spans a guard kink ($K$-branch SDF boundary), evaluate $L_c(h)$ via unscented sigma points or worst-case branch bounds across the $K$ affine faces.

#### Part B — BOCPD-bounded pooling, shared-sense deduplication, and Belnap conflict $\kappa(h)$
Let $r_c(d) \in (\tfrac{1}{2}, 1 - \epsilon_{\min}]$ be Core $c$'s empirical reliability on emergent domain bucket $d$ tracked by `EmergentDomainBOCPD` ([phase-f-precontract-design.md §1 Tweak 4](phase-f-precontract-design.md#tweak-4--de-scaffolded-bocpd-lure-aware-dong-sybil-and-self-built-evoi-descaffoldedepistemiclayer) **[read]**).
1. **Sensor-floor log-odds clamp (Dawid–Skene bound `[familiar, derived]`):** A channel with error rate $1 - r_c$ has maximum single-observation log-likelihood ratio $M_c(d) = \ln\frac{r_c(d)}{1 - r_c(d)}$. Clamping
   $$\tilde{L}_c(h) = \operatorname{clip}\bigl(L_c(h),\; -M_c(d),\; +M_c(d)\bigr)$$
   guarantees that an overconfident unlearned or drifted core ($r_c \to 0.51 \implies M_c \approx 0.04$ nats) cannot override a verified core ($r_{c'} = 0.99 \implies M_{c'} \approx 4.60$ nats).
2. **Shared-sense provenance discounting (`[derived]`):** Echoing Phase C's Dong dependence rule ([Phase C checkpoint](phase-c-boundary-checkpoint.md) **[read]**), two cores reading the *same* upstream sensory observation (e.g., Spatial Core #2 and Empathy Core #5 both reading one noisy video clip $s_0$) are conditionally dependent given $s_0$; group contributions by independent sensory/testimony origin or downweight co-sourced terms before summing:
   $$L_{\text{net}}(h) = L_0(h) + \sum_{g \in \text{Origins}} w_g \sum_{c \in g} \tilde{L}_c(h).$$
3. **Explicit Belnap `B4` cross-core conflict energy $\kappa(h)$ (`[derived]`):** Accumulate positive and negative evidence separately before subtraction:
   $$E_+(h) = \sum_{c} \max\bigl(0, \tilde{L}_c(h)\bigr), \qquad E_-(h) = \sum_{c} \max\bigl(0, -\tilde{L}_c(h)\bigr), \qquad \kappa(h) = \min\bigl(E_+(h),\, E_-(h)\bigr).$$
   - $E_+(h) < \tau_{\text{sup}} \land E_-(h) < \tau_{\text{sup}} \implies$ **`UNKNOWN (U)`** ($\kappa \approx 0$, unfamiliarity Trigger #2).
   - $\kappa(h) \ge \tau_{\text{conflict}} \implies$ **`DISPUTED (D)` across cores** (contradiction Trigger #1). Tempering the decision posterior via $P_{\text{dec}}(h) \propto \exp\bigl(L_{\text{net}}(h) / (1 + \alpha \kappa(h))\bigr)$ ($\alpha > 0$) prevents high-conflict cancellations or narrow wins ($+4.5$ vs. $-4.0$) from committing irreversible actions without first probing or asking.

#### Part C — Non-sycophantic routing of Empathy/Social signals into `EVOI` (`[derived]`)
In unified `NetVoI` ([phase_c_core.py](../experiments/phase_c_core.py) **[read]**):
$$\operatorname{NetVoI}(q) = \mathbb{E}_{o \mid q}\!\left[\max_{a \in \mathcal{A}} \sum_{h \in H} P_{\text{dec}}(h \mid o)\, U(a, h)\right] - \max_{a \in \mathcal{A}} \sum_{h \in H} P_{\text{dec}}(h)\, U(a, h) - C_{\text{epist}}(q).$$
To prevent sycophancy by construction, hypothesis variables are partitioned into **objective world states** $h_{\text{world}}$ and **agent mental/intent states** $h_{\text{agent}}$:
1. **Zero affective leakage into $P(h_{\text{world}})$:** Core #5 (Empathy) has structural weight **`0.0`** on non-agent physical/conceptual truth $h_{\text{world}}$. Whether a bridge holds weight or a medicine interacts with an enzyme is never shifted by user emotion.
2. **Pragmatic intent disambiguation on $P(h_{\text{agent}})$:** When Core #4 (`Language`: literal `"sure, delete it"`) and Core #5 (`Empathy`: hesitation/regret cue) disagree on *what the user actually intends*, $\kappa(h_{\text{intent}})$ rises, triggering a gentle clarifying confirmation (`Trigger #1 / #4`).
3. **Interpersonal harm stakes in $U(a, h)$:** Exactly mirroring how geometric hazard overlap raises physical `c_fail` in [phase_f_core.py:2048-2052](../experiments/phase_f_core.py#L2048-L2052), predicted distress/overload overlap $\max(0, 3\sigma_{\text{emp}} - \phi_{\text{comfort}}(a, h))$ increases `c_fail` in $U(a, h)$ (`Trigger #5` interpersonal safety gate).
4. **Load-sensitive asking cost $C_{\text{epist}}(\text{ask})$:** Replaces the static `ask_cost = 3.0` constant ([phase_f_core.py:2023](../experiments/phase_f_core.py#L2023)) with
   $$C_{\text{epist}}(\text{ask}) = c_{\text{base}} + \gamma\,\hat{\lambda}_{\text{load}},$$
   where $\hat{\lambda}_{\text{load}} \ge 0$ is Core #5's estimate of user urgency/cognitive load. When the user is relaxed and teaching, asking is cheap; when the user is busy or stressed, $C_{\text{epist}}(\text{ask})$ rises so the agent prefers silent self-probing or parks non-urgent `Wonder Ledger` items automatically.

---

## 4. Architecture Overview & Declared Theoretical Complexity Budgets

```mermaid
flowchart TB
    Senses["Peripheral Senses (Accounted Separately)<br/>dinov2-s | mel-spec-128 | ReadingSense (UD) | Proprioception/Timing"] --> Slate
    subgraph Hub["Shared Central Meta-Hub (< 256 KB code/state, O(C) Star Topology)"]
        Slate["UnifiedWorkingMemorySlate (m <= 64 Entities/Events)<br/>Shared entity_id + Typed Per-Core Fibers"]
        Meta["Shared Meta-Solver & Epistemic Controller<br/>AC-3 / Soft-BP Contraction | IDA*-TT | Track 2a Analogy<br/>BOCPD-Clamped Log-Odds + Belnap kappa(h) + Non-Sycophantic EVOI"]
        Port["Portable Personal State (Gate 1 Specs + Gate 2 B4 Store)"]
        Slate <--> Meta
        Meta <--> Port
    end
    Slate <--> C1["Core 1: Conceptual & Taxonomic<br/>views3 + Defeasible DAG (~2.2 MB)"]
    Slate <--> C2["Core 2: Spatial & Motion<br/>SE(2)/SE(3) + K-SDF + Funnels (~1.0 MB)"]
    Slate <--> C3["Core 3: Temporal & Causal<br/>STN + Cyclic Phase S1 + do(X) (~0.3 MB)"]
    Slate <--> C4["Core 4: Syntactic & Symbolic-Tree<br/>Non-Associative Merge + Binding (~1.5 MB)"]
    Slate <--> C5["Core 5: Social-Perspective & Affective<br/>Modal Slates W_i + Valence/Load (~0.8 MB)"]
    Slate <--> C6["Core 6: Magnitude & Proportion<br/>Ordered Group / Log-Ratio (~0.2 MB)"]
```

Per [computation reporting](computation-reporting.md), persistent plastic bytes, ephemeral workspace, and per-query CPU time orders are accounted separately (`float32` plastic tensors unless noted; frozen sensory peripherals accounted separately as in [Phase F Stage 2](phase-f-boundary-checkpoint.md)):

| Subsystem / Candidate Core | Persistent Plastic State | Transient Workspace ($m \le 64$) | Inference / Contraction Time Order (Active Only) |
|---|---|---|---|
| **Shared Hub (`Slate` + `IDA*-TT` + `BOCPD/B4/EVOI` + `Gate 2`)** | `≤ 256 KB` (`BOCPD`, `B4` store, `eq` quotients) | `≤ 96 KB` (`m <= 64` fiber pointers + search stack) | Pooling + EVOI: $O(C_{\text{act}} |H| + |Q||H||\mathcal{A}|)$ |
| **Core #1 — Conceptual & Taxonomic (`DynamicViews3Core`)** | `~2.20 MB` ($V=3, H=32, d=64, K=4$) **[read]** | `~32 KB` Boolean relation bitsets | Slate saturation: $O(R_{\text{act}} m^3 / 64)$ bit-ops |
| **Core #2 — Spatial & Physical Motion** | `~0.80–1.20 MB` (Lie generators, $K$-SDF & funnel banks, `64 B`/shape) | `~24 KB` pose/contact Jacobian buffer | Pose GN + $K$-SDF clearance: $O(I_{\text{gn}} m^3 + m K g^2)$ |
| **Core #3 — Temporal, Rhythmic & Causal** | `~0.20–0.35 MB` (`STN` operators + $\mathbb{S}^1$ phase oscillators) | `~16 KB` $m \times m$ distance matrix | Incremental STN / phase sync: $O(m^2)$ per edge update ($O(m^3)$ full) |
| **Core #4 — Syntactic & Symbolic-Tree (Plastic)** | `~1.00–1.80 MB` (rank-factored tensor/tree bilinear composition bank) | `~32 KB` chart / span stack ($L_{\text{tok}} \le 64$) | Dependency / span contraction: $O(L_{\text{tok}}^2 d)$–$O(L_{\text{tok}}^3)$ |
| **Core #5 — Social-Perspective & Affective** | `~0.50–0.90 MB` (agent-delta projection + valence/effort dynamics) | `~24 KB` ($k_{\text{ag}} \le 4$ sparse perspective overlays on $m \le 64$) | Perspective delta check: $O(k_{\text{ag}} |E_{\text{active}}|) $ (**sparse overlay**, never duplicating full world memory!) |
| **Core #6 — Magnitude, Ratio & Resource** | `~0.15–0.25 MB` (1D/log-scale operator & conservation heads) | `~8 KB` interval bounds | Bound propagation: $O(|E_{\text{quant}}|)$ |
| **Total Federated Plastic Budget (All 6 Cores)** | **`~5.1–7.0 MB` (`< 8 MB` total)** | **`< 256 KB` peak transient** | **Sparse CPU wake-up:** only the $C_{\text{act}} \in \{1, 2, 3\}$ task-relevant cores step per turn |

**Key memory-efficiency constraint on Core #5 (`[derived]`):**  
Representing agent $i$'s perspective $\mathcal{W}_i$ must **never** clone the $N$-entity world store. Instead, $\mathcal{W}_i$ is stored as a **copy-on-write diff overlay** `(observed_mask_i, overridden_claims_i)` over the active $m \le 64$ working-memory slate (`< 6 KB` per tracked agent for $k_{\text{ag}} \le 4$ active interlocutors).

---

## 5. Recommended Sequencing & Mandatory Literature Checkpoints

### 5.1 Strict sequencing rule (`[derived]`)

Do **not** split into 6 simultaneous plastic cores before closing **Phase G** ([personal small intelligence direction §5 Phase G](personal-small-intelligence-direction.md#phase-g--peripheral-language-sense-faithful-generation--external-agency-benchmarks-post-phase-f-next--seeds-706)):
1. **First — Complete Phase G (`Step L1` & `G.1–G.3`, `seeds 706+`) on `UnifiedCoreV0`:** Validate peripheral `ReadingSense v1` + `LanguageRealizer v1` (`CHILDES`, `CLUTRR`, `StepGame`, `BabyAI`, `ARC-AGI`) so external agency baselines are established cleanly without multi-core architectural churn.
2. **Second — Extract `RelationalCoreProtocol` + $(\tilde{L}_c, \kappa)$ Calibration Across Existing Subsystems (`0.0` Regression Gate):** Refactor the already-working Conceptual (`#1`), Spatial/Motion (`#2`), and `STN` (`#3`) modules in `UnifiedCoreV0` behind the formal 4-method interface and verify unit-scaling invariance ($\alpha = 10^{-3}, 1, 10^3$) plus `UNKNOWN` vs. `DISPUTED` separation in unit tests.
3. **Third — Introduce Core #5 (Social-Perspective & Affective) as the First New Faculty Core:** Test copy-on-write perspective overlays $\mathcal{W}_i$ + non-sycophantic `EVOI` ($P(h_{\text{world}})$ insulation, interpersonal `c_fail`, dynamic `ask_cost`) on false-belief (`Sally–Anne` / partial-observability coordination), goal-assistance, and user-load adaptation benchmarks.
4. **Fourth — Evaluate Plastic Syntactic Core (#4) & Cyclic Rhythm/Magnitude (#3b/#6):** Only promote syntax from a frozen `ReadingSense` peripheral to a plastic relational core if few-shot grammar/construction acquisition (e.g., learning a novel low-resource morphosyntax or user DSL from examples) hits concrete limits of the frozen UD sense.

### 5.2 Literature review checkpoints before any multi-core contract (`docs/literature-review.md`)

Before freezing any post-Phase-G contract implementing federated cores or Core #5, review primary sources and record shared findings, setting differences, and baselines in [prior work](prior-work.md) across:
1. **Developmental core knowledge & modular vs. global workspace architectures** (Spelke & Kinzler 2007 core knowledge systems; Baars 1988 / Dehaene et al. Global Neuronal Workspace; Fodor 1983 modularity limits vs. cross-modular binding).
2. **Epistemic modal logic, dynamic epistemic updates & Bayesian Theory of Mind** (Fagin, Halpern, Moses & Vardi 1995 *Reasoning About Knowledge*; Plaza / Baltag–Moss–Solecki dynamic epistemic logic; Premack & Woodruff 1978; Baron-Cohen, Leslie & Frith 1985 false-belief task; Baker, Saxe & Tenenbaum 2009/2017 Bayesian Theory of Mind / inverse planning).
3. **Interoceptive / homeostatic affective modeling & non-sycophantic assistance** (Seth 2013 / Barrett 2017 interoceptive predictive processing; Russell 1980 circumplex valence-arousal vs. appraisal/goal-congruence theories such as Scherer / Marsella & Gratch; CIRL, Hadfield-Menell et al. 2016 cooperative inverse reinforcement learning; anti-sycophancy / belief-utility separation in decision theory).
4. **Supra-Bayesian / logarithmic opinion pooling & calibrated sensor fusion** (Genest & Zidek 1986 logarithmic vs. linear pooling and external Bayesianity; Dawid–Skene / odds-bounded fusion; Dempster–Shafer / Subjective Logic conflict mass vs. Belnap `B4`).
5. **Non-associative algebraic syntax & categorical composition** (Lambek 1958/1961 non-associative syntactic calculus; Smolensky 1990 tensor-product variable binding; Coecke, Sadrzadeh & Clark 2010 categorical compositional distributional models — solely for syntactic/structural algebra, never pre-baked distributional word encyclopedias).
