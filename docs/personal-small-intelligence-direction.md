# Small, Knowledge-Light Personal Intelligence: North-Star Direction

**Status:** Research direction note, 2026-11-29 (updated 2026-11-30 with §2.8 expansion: [continuous, hybrid, and functional entities](continuous-hybrid-and-functional-entities-notes.md), §2.9 provenance/source trust, §8 uncommitted candidate suggestions from sibling repo `../relweblearner`, Phases A–E synthetic closures, §5.1 / Phase F sequencing decision: `D → E → Real Child World`, and [Phase F real-world integration & benchmark direction](phase-f-real-world-integration-direction.md); updated 2026-12-01 with [Phase F boundary checkpoint](phase-f-boundary-checkpoint.md) closure, [language recognition & generation plan](language-sense-and-generation-plan.md), and §2.10 [federated faculty relational cores](federated-faculty-cores-notes.md)). **Not a frozen contract or an implemented architecture.**  
**Scope:** Articulates the long-term target system, how it connects to the post-`v6` relational-core tracks in [architecture and next directions](architecture-and-next-directions.md), the controlled synthetic specification phases (`A–E`), and the subsequent transition into developmental, child-scale real-world grounding (`Phase F`).

Evidence tags follow repository convention ([literature review](literature-review.md)):
- **[read]**: measured in a linked report or results document in this repository;
- **[derived]**: follows from definitions, algebra or prior local findings stated here;
- **[familiar]**: established concept from ML, control, or cognitive literature (to be reviewed from primary sources under `docs/literature-review.md` before freezing any contract that relies on it);
- **[hypothesis]**: an untested expectation or proposed mechanism.

---

## 1. Core Thesis: Intelligence Without Baking In the World's Knowledge

### 1.1 Working definition of intelligence

> **Intelligence is learning and refining relations between entities of a world by digesting input from different perspectives.**

This premise makes a single assumption about the world itself: that any environment worth navigating has **some kind of structure**. If it has structure, then a fundamental **relational base** can work in any new environment by discovering how its entities relate, rather than memorizing surface appearances up front.

Under this definition, the system's capabilities are unified as **different ways of obtaining and digesting perspectives** to sharpen the same relational picture:
- **Senses and internal views** (e.g., multiple modalities, or `lin` vs. `nl` in `views3`) strip away surface encodings to expose invariant relations.
- **Tools and actions** generate active perspectives—probing how entities respond when acted upon.
- **Asking questions** brings in another agent's (the user's) perspective when internal perspectives disagree or leave a relation underdetermined.
- **Provenance and epistemic vigilance** keep perspectives attributed to their sources rather than blindly merged—learning which sources to trust (and where), checking independence, and reconciling conflicting claims before committing beliefs (§2.9).
- **Digesting rather than hoarding** keeps the system small: raw perspectives are compressed into sharper relations instead of stored wholesale.

### 1.2 Intelligence vs. knowledge

Frontier models today conflate **intelligence** with **knowledge**: they pour the world's facts into static parameters and treat the resulting scale as intelligence.

This project targets the opposite separation:

- **Small, knowledge-light base = intelligence.** A compact model that knows very little up front, yet is adept at exploring unknown environments, learning and composing tools, reasoning under uncertainty, asking targeted questions, suspending habits to try new perspectives, and deciding what is worth remembering.
- **Tools and environments = external knowledge.** Rather than memorizing encyclopedic facts, the system treats tools, files, APIs, sensors, and human interaction as its primary knowledge and action surface.
- **Slow, selective growth = personalization.** Every user starts from the same small base model. Over time, it diverges into that user's unique model—not by absorbing everything it encounters, but by **barely growing in size** and committing new long-term structure only when:
  1. repeated experience reveals a skill or pattern worth internalizing, or
  2. the system/user puts direct, deliberate effort into memorizing specific knowledge.

This sharpens the original product motivation in [research program §1](research-program.md#1-motivation) into five concrete operational pillars plus an explicit sequencing rule: **finish the post-`v6` relational-core line cleanly first, then bridge into interactive agency.**

---

## 2. Target Capabilities

### 2.1 Using and learning multiple tools

- **[hypothesis]** A tool (a calculator, shell command, database query, API, or physical actuator) is an initially unknown operator with preconditions, effects, costs, and failure modes—unified in §2.8 with physical mechanisms, jigs, and reference frames as an **entity with a gated operator readout** ($Op(a)$) rather than a separate module type ([continuous, hybrid, and functional entities §2](continuous-hybrid-and-functional-entities-notes.md#2-entities-as-functions-and-gated-operators)).
- Instead of hard-coding tool schemas or baking tool outputs into weights, the model should:
  1. probe a new tool to infer its input–output relational structure from a small number of interactions;
  2. compose multiple tools into multi-step plans (reusing relational composition, constraint satisfaction, and guided search);
  3. offload volatile or bulky knowledge to tools rather than expanding its own parameters.

### 2.2 Navigating unknown environments (virtual and real)

- Everything built through `v6` and Tracks 1–2 operates on static, given synthetic worlds **[read]**.
- Navigating an unknown environment requires closing the **perception → belief/model → action → observation** loop under partial observability:
  - taking actions specifically to *discover* how the environment behaves (active exploration), not just to exploit a known transition table;
  - updating an internal relational world model online as new entities, affordances, and constraints are encountered;
  - transferring structural patterns across unfamiliar environments via analogy (matching how Track 2a aligns worlds purely from relational structure without shared surface features **[read]**).

### 2.3 Asking questions (beyond internal inconsistency alone)

A small model that knows very little *must* know when and what to ask. Earlier work in this repository explored asking through **internal inconsistency**:
- [learned consistency critic](learned-consistency-critic-notes.md) and [consistency critic v1](consistency-critic-v1.md) used cross-operator contradictions to flag errors;
- [conflict loop v1](conflict-loop-v1-results.md) used disagreement between intuition and logic routes to trigger extra thinking or abstention (`U`);
- [Track 1](memory-interface-v6-track1-contract.md) and [Track 1c](memory-interface-v6-track1c-contract.md) surfaced margin-based abstention (`v3_margin_pos`), peer disagreement (`peer_u_max`), and CSP UNSAT detection **[read]**.

**[derived]** Internal inconsistency is a **strong trigger**, because it catches errors *within* domains the system thinks it understands—and it points to the specific pair or relation in conflict. However, **it is not the only way, and by itself it is insufficient** (as already noted in [learned consistency critic](learned-consistency-critic-notes.md) for untaught scripts like Thai and for "consistent wrong outputs").

A complete question-asking system needs **five distinct triggers** plus a cost-aware decision rule:

| # | Trigger | What it catches | Why inconsistency alone misses it | Local precedent / signal |
|---|---|---|---|---|
| 1 | **Internal inconsistency / source conflict** | Incompatible predictions across operators, routes, constraints, or competing sources (`disputed` claim under §2.9) | *(This is the inconsistency/conflict case; note that clear source-trust asymmetry can resolve external conflicts without asking—see §2.9)* | Consistency critic, dual-route conflict, `B2-inter` / AC-3 UNSAT **[read]**; `disputed` deferred from [taught truth v1](taught-truth-v1.md) |
| 2 | **Epistemic unfamiliarity / low support** | Novel entities, unseen tools, or unlearned relations where the model has no reliable basis to predict | An untaught domain produces no contradiction—just flat or low-margin uncertainty | `v3_margin_pos` abstention, `peer_u_max` disagreement, novelty of Thai in [critic notes](learned-consistency-critic-notes.md) **[read/derived]** |
| 3 | **Decision-relevant ambiguity (Value of Information)** | Multiple hypotheses or plans are *all* internally consistent, yet lead to different actions or goal outcomes | Consistency cannot distinguish two equally coherent world models; only expected impact on the current goal/plan does | **[familiar]** Active learning / POMDP VoI; Track 1c multiple surviving CSP solutions **[hypothesis]** |
| 4 | **Underspecified user intent / preferences** | World dynamics are known and consistent, but *what the user wants*, accepts, or prioritizes is private to the user | Not a world-model error at all—no amount of internal consistency checking can reveal user preference | **[hypothesis]** New requirement for a personal model |
| 5 | **Safety / irreversibility gate** | Actions with high or irreversible cost where residual uncertainty is non-zero | Even small uncertainty warrants confirmation before an irreversible step | **[familiar]** Safe exploration / human-in-the-loop control |

**[derived] Asking vs. probing (the epistemic action trade-off):**  
In an interactive environment with tools, asking the user is only one epistemic action among others. The model should weigh **asking the user** against **probing the environment or calling a tool**:
- Prefer **self-probing / tool lookup** when it is cheap, reversible, and informative (do not pester the user for things the model can check itself).
- Prefer **asking the user** when the information is user-private (intent, conventions, names), when probing is risky/irreversible, or when a single clarifying question collapses a large hypothesis space far more cheaply than trial-and-error.

### 2.4 Continuous learning while barely growing in size (Two-Gate Consolidation)

Most daily interaction should remain **transient** in bounded working / active-work memory (extending [continuous sensory memory](continuous-sensory-memory-notes.md) and [surprise lifecycle v1](surprise-lifecycle-v1-contract.md)). Long-term model state should grow slowly and selectively through **two distinct gates**:

1. **Gate 1 — Repetition & utility-driven skill compilation (implicit):**
   - The system notices that a multi-step reasoning chain, tool sequence, or relational pattern recurs across episodes and genuinely saves search/effort or prevents errors.
   - Only patterns that pass a **utility / compression bar** are compiled into compact long-term skills or operators; unhelpful shortcuts are pruned or never promoted.
   - **[read]** Track 1b already gave a concrete empirical warning here: naively adding symbolic macros caused a `5.47×` search blowup (the Minton utility problem), whereas utility pruning kept `0` harmful macros on `5/5` seeds ([Track 1b contract](memory-interface-v6-track1b-contract.md)). Gate 1 must be utility-gated by construction.

2. **Gate 2 — Deliberate memorization / direct effort (explicit):**
   - Some knowledge does *not* recur often enough for Gate 1, yet matters to the user (e.g., *"remember this convention"*, a personal workflow, a critical domain rule).
   - When the user explicitly teaches, rehearses, or directs retention—or when the system allocates deliberate consolidation effort—the model commits that item into bounded long-term storage/weights while protecting previously consolidated skills from drift and forgetting.
   - **Provenance-gated:** Gate 2 writes must preserve compact provenance metadata (source, warrant type, conditions) and enforce a privilege boundary so untrusted external text read from files, web pages, or third-party tools cannot self-promote into long-term personal knowledge or impersonate explicit user instruction (§2.9).

**[hypothesis] Bounded personalization:**  
Under this two-gate design, two users who start from the exact same small base model naturally diverge into distinct personal models. Model size stays close to the base size because:
- raw experience is not dumped into parameters;
- external facts stay in tools/environments unless deliberately memorized;
- promoted skills must earn their byte budget through reuse or explicit user priority.

### 2.5 Suspending learned behavior to try a new perspective (breaking local consistency)

**[derived]** Any system that compiles habits (Gate 1) or relies on internal consistency faces a structural trap: **local consistency**. Once a learned behavior works well enough on a narrow slice of experience, following it keeps generating confirming evidence, hiding blind spots and "consistent wrongness" (already flagged as an open limit in [learned consistency critic](learned-consistency-critic-notes.md)).

To keep refining relations rather than freezing into habits, the system must be able to **deliberately set aside its already-learned behavior for a world, try something different, and combine what it learns with its earlier understanding**:

1. **Non-destructive suspension:** Hold the working behavior/skill aside as a protected baseline rather than overwriting or forgetting it while exploring.
2. **Structured perspective-switching (not mere random jitter):** Deliberately probe the same entities or task via a different route, tool, or framing to test whether the existing relational picture holds outside the habitual path.
3. **Reconciliation and synthesis:** Integrate the new observation with the earlier understanding—either widening the confirmed scope of a relation, splitting it by context/precondition (*"the old rule holds under X, the new one under Y"*), or exposing a contradiction that triggers deeper refinement or a user question.

Habit compilation (Gate 1) makes the system fast and compact; non-destructive habit suspension keeps those habits from turning into permanent blind spots.

### 2.6 Practice as learning the generative pattern of valid variations

**[hypothesis]** Practice is not only about executing the same trajectory faster or more accurately; it also teaches the system to **recognize valid variations and invent them on demand**—bridging Gate 1 compilation (§2.4) and habit suspension (§2.5):

1. **Generative pattern, not stored variants:**
   - Rather than caching a lookup table of fallback paths (which would violate bounded size), practice factorizes a skill into an **invariant core** $C$ (the relational preconditions/postconditions that *must* hold) and a small set of **variation generators / rewrite symmetries** $\mathcal{G}$ (what *can* vary—commutations, algebraic equivalences, valid role or tool substitutions—without breaking $C$).
   - When the default path $\pi_0$ hits a new obstacle or constraint $B$, the system synthesizes a valid variation $\pi'$ on demand via constrained search over $\mathcal{G}$ satisfying $C \land \neg B$. Storage stays $O(\text{core} + \text{generators})$, not $O(\text{variations})$.
2. **What "practicing the base a lot" means (four measurable thresholds):**
   - Raw repetition of an identical trace produces rigidity (local consistency), not improvisation. The ability to invent valid variations emerges only after crossing four conditions:
     1. **Verifier sharpness (margin/reliability):** the internal validity boundary is sharp enough to separate a valid invention from an error (proxies: `v3_margin_pos`, low `peer_u_max`, near-zero `B2-inter` false accepts).
     2. **Automaticity / chunking:** compiling the base (Gate 1) reduces its search and working-memory footprint, freeing bounded capacity to hold extra constraints $B$ and search over $\mathcal{G}$.
     3. **Identifiability:** exposure across slightly varied contexts rules out accidental surface coincidences so the true invariant core $C$ is separated from free degrees of freedom (echoing the `51`-row vs. `819`-row identifiability transition seen in `v6` **[read]**).
     4. **Compression / representation snap (`[familiar]` grokking):** continued practice under a tight parameter/byte budget compresses episode-specific traces into the minimum-description-length relational generator.
3. **Failure modes to control:**
   - *Spurious equivalence* (accepting coincidental shortcuts as valid variations; requires relational verification and near-boundary negative probes), *combinatorial perturbation blowup* (requires factorized, uncertainty-guided single-axis probes), and *unsafe real-world practice* (simulate variations in the internal relational model before taking irreversible external actions).

### 2.7 Upgradable intelligence core without losing personal knowledge

**[hypothesis]** Because intelligence and knowledge are separated (§1.2), upgrading the base intelligence core (`Core v1` → `Core v2`) should **not** force the user to discard their personal knowledge or re-teach the system from scratch. To make core upgrades clean without dragging `Core v1`'s latent quirks or workaround blind spots (§2.5) into `Core v2`, personal state is split into two explicit tiers:

1. **Portable Personal State (the core-agnostic "source"):**
   - External tools, files, and environment interfaces (§2.1);
   - **Gate 2 knowledge & provenance** stored in a core-independent relational representation (explicit facts, conventions, preferences, and rules with stable entity/relation identifiers and compact provenance/ground tags rather than raw core-specific weight deltas), plus compact learned **source-reliability profiles** (§2.9);
   - **Gate 1 declarative skill specs** — each compiled skill retains a compact, core-independent specification of its invariant core $C$, variation generators $\mathcal{G}$ (§2.6), and a small set of canonical/boundary examples.
2. **Core-Specific Compiled Cache (the rebuildable "binary"):**
   - Fast-path weights, learned search heuristics (e.g., `DistanceMLP`), latent embeddings, and intuition routes tied to a specific core's internal geometry.
   - Treated strictly as an ephemeral acceleration layer, never as the sole copy of user-taught knowledge.

Under this split, upgrading `Core v1` → `Core v2` works like **recompiling the same source with a better compiler** rather than a painful human-style handoff:
- `Core v2` mounts external tools and Gate 2 relational knowledge immediately with zero loss.
- `Core v2` ingests the compact Gate 1 skill specs $(C, \mathcal{G})$ and boundary examples to compile its *own* native fast paths—avoiding both full re-experience and inheriting `Core v1`'s suboptimal workarounds.
- If any tacit edge cases remain where `Core v1` still outperforms `Core v2` during transition, `Core v1` can act briefly as an onboarding teacher while `Core v2` audits old habits via habit suspension (§2.5).

### 2.8 Continuous and hybrid relations, and entities as functions/operators

> Full design note: [Continuous & hybrid relations and entities as functions/operators](continuous-hybrid-and-functional-entities-notes.md).

**[read, derived]** Everything in the post-`v6` core models discrete relations over static point-entities ($E_a \in \mathbb{R}^d$) and discrete transition steps. Extending to physical space, continuous time, and interactive mechanisms exposes a dual bottleneck: grid discretization blows up storage as $\Theta(\epsilon^{-D})$, whereas unconstrained continuous rollouts drift off-manifold ([set stability v1](set-stability-v1-results.md) **[read]**) and fixed-$\delta t$ search inflates horizon $L = T/\delta t$ ([Track 1b](memory-interface-v6-track1b-contract.md) **[read]**). Moreover, physical objects and tools are not dimensionless points—they have extended geometry, temporal trajectories, operator effects, and partially unprobed regions.

1. **Entities as probeable functions and gated operators (`[derived, hypothesis]`, dual to [relations as objects](relations-as-objects-notes.md)):**
   - Every entity retains an $O(d)$ handle $E_a$ as a passive argument while supporting **gated operator action** $Op(a, u) = \sum_h \alpha_h(E_a, u) B_h$ (currying Track 2b's `BilinearPairNet` over shared basis banks at $O(d)$ per-entity storage, guarded by [types from geometry](set-types-geometry-v1-results.md) applicability masks so argument and operator slots are never naively flattened). Tools (§2.1), reference frames ($F_a \in \text{SE}(2)/\text{SE}(3)$), levers, and mechanical stops/jigs (idempotent projections $Op(a)^2 = Op(a)$) all become entities whose operators compose and invert algebraically.
   - Extended objects and processes also act as **conditioned probe-response functions** $f_a: \mathcal{Q} \to \mathcal{Y}$ with local uncertainty $\sigma_a(q)$—representing 2D/3D shapes via compact $K$-branch piecewise-linear signed distance/support functions (`views3` soft-OR in continuous space), ongoing trajectories $a(t)$, and *partial knowledge of a single entity* (knowing one probed face of a block or input range of a tool while flagging unprobed regions $\sigma_a(q') \gg 0$ for §2.2/§2.5).
2. **Stratified `(mode, fiber)` relations and Lie/event-driven operators `[derived, familiar, hypothesis]`:**
   - Factor spatial/temporal relations into a **discrete topological/contact mode** $m \in \mathcal{M}$ (`disjoint`, `point_contact`, `line_sticking`, `sliding`, `simultaneous`—handled natively by `views3` + AC-3 + `IDA*-TT`) and a **mode-conditioned continuous fiber** $\theta_m \in \Theta_m$ whose DoF *shrinks* as constraints tighten ($3 \to 2 \to 1 \to 0$).
   - Parameterize continuous transforms via $O(d)$ block/Lie generators $G(\theta) = \exp(\sum_k \theta_k A_k)$ (giving exact continuous converse $G(-\theta)$) and ordered non-abelian pose composition ($g_{AC} = g_{AB} \circ g_{BC}$, echoing Track 2b's $D_{512}$ result **[read]**), while treating duration $\Delta t$ as a semi-Markov fiber on mode transitions $(m_k, u_k, \Delta t_k) \to m_{k+1}$ so multi-second tasks (e.g., Push-T) remain $L = 4\text{–}8$ mode hops.
3. **Manifold/funnel snapping and separated margins `[familiar, derived, hypothesis]`:**
   - Replace finite-table `snap` with **working-memory loop closure** ($g_{AB} \circ g_{BC} \circ g_{CA} = \text{id}$), **Simple Temporal Network (STN)** interval contraction (the continuous counterpart of Track 1c `mac_selective`), and **guarded control funnels** (e.g., pushing against a wall/jig to mechanically collapse continuous variance).
   - Separate **signed geometric guard distance** $\phi_m(\theta)$ (physical proximity to slip/contact switch) from **epistemic latent uncertainty** $\Sigma_\psi$ (unknown center of mass, friction $\mu$, tool lag) so 1–2 gentle tap probes identify hidden physics (§2.2), continuous group symmetries $\mathcal{G} = \text{SE}(2) \rtimes \mathbb{Z}_2 \times \mathbb{R}_+$ drive zero-storage variations (§2.6), contact-face/homotopy switching breaks habitual lock-in (§2.5), and portable funnel specs stay `O(KB)` (§2.4, §2.7). Pre-registered failure modes (Zeno chatter, Minton mode over-segmentation, funnel downward-refinement misses) are detailed in [continuous, hybrid, and functional entities §4](continuous-hybrid-and-functional-entities-notes.md#4-failure-modes-and-honest-scope-boundaries).

### 2.9 Provenance, source trust, and conflict resolution

A small, knowledge-light system relies heavily on external reading, tools, sensors, and human interaction (§1.2). It therefore **cannot believe everything it is told or reads**. Before integrating a claim, it must know *where the information came from*, learn *how much to trust or distrust each source (and in which domain)*, and decide *which claim to trust more*—or when to verify—under conflict.

This builds directly on the repository's earlier epistemic framing in [shared-output brief](shared-output-brief.md) (*J supports p under C*, selective revision, and Mīmāṃsā *pramāṇas*) and [taught truth v1](taught-truth-v1.md) (which explicitly deferred the fourth Belnap truth value, **disputed**, alongside provenance).

1. **What is fundamental vs. what is derived (`[derived]`):**
   - **Fundamental (irreducible structural prerequisites):**
     1. *Non-erasure of provenance at ingestion:* Perspectives cannot be flattened immediately into bare facts `R(a, b)`. As shown by the selective-revision argument in [shared-output brief](shared-output-brief.md#continual-learning-as-selective-revision), if two histories collapse into identical internal state (e.g., direct observation vs. hearsay, or two independent sources vs. one source repeated), no downstream intelligence can selectively revise beliefs when a source is later discredited.
     2. *Claim-vs.-fact separation (and 4-valued truth):* Holding an *asserted claim* (`asserted(s, p, C)`) distinct from an *accepted belief* (`p`), with separate positive and negative support yielding **supported, opposed, unknown, disputed** (`[familiar]` Belnap B4), so merely reading a claim does not overwrite belief.
     3. *Channel / authority boundary:* A structural distinction between untrusted external data (files, web pages, third-party outputs), direct empirical probes, and explicit user teaching—preventing untrusted text from silently injecting Gate 2 knowledge or impersonating user intent (§2.4).
   - **Derived (learned by the same relational core once provenance is preserved):**
     1. *Who/what to trust and where:* Once each source $s$ (a user, sensor, tool, document, API, or agent) is itself represented as an **entity** (with handle $E_s$ and channel/operator behavior $Op(s)$ under §2.8), **source reliability is a learned relational pattern**—not a hard-coded trust table.
     2. *Conflict weighting and calibration:* Learning which source outranks another in a given domain, detecting echoed/dependent sources, and revising beliefs when a ground fails all emerge from relational reasoning over `(source, claim, condition, outcome)` episodes.

2. **Learning to trust and distrust sources (`[hypothesis, familiar]`):**
   - **Domain- and condition-conditioned reliability:** Trust is rarely global. The system learns how accurate source $s$ is *by domain and validity condition $C$* (e.g., a sensor is accurate in daylight and noisy in fog; a local cache is reliable for historical records and stale for live state; a colleague is authoritative on one codebase and unreliable on another) by cross-checking $s$'s past claims against direct environment probes, trusted tools, and user corrections.
   - **Four distinct failure dimensions of a source:**
     - *Competence / noise / scope:* honest but noisy, approximate, or speaking outside its domain.
     - *Staleness / drift:* accurate at time $t_0$ under condition $C_0$, invalid after state change (links to temporal intervals in §2.8).
     - *Lack of independence (echoing):* multiple sources `derived_from` the same upstream origin $s_0$ must not be counted as independent corroboration (`[familiar]` source-dependence / copying detection).
     - *Misalignment / adversariality:* sources that systematically bias, mislead, or attempt data-to-instruction injection (`[familiar]` epistemic vigilance: competence vs. benevolence).

3. **Resolving conflicting information & selective revision (`[derived, hypothesis]`):**
   - When claims conflict (`disputed`), the model weighs competing grounds by: (i) **warrant type** (direct verified probe / proof vs. user instruction vs. hearsay/unverified read), (ii) **learned domain-specific credibility** and validity conditions $C$ of each source, and (iii) **count of independent corroborating chains** (discounting shared ancestors in `derived_from`).
   - **Escalation to §2.3:** When one ground clearly dominates, conflict resolves internally without bothering the user; when competing sources have comparable or unknown reliability—or when a newly read/low-trust source contradicts a high-stakes belief—the system keeps the claim `disputed` and chooses the cheapest epistemic action (self-probe/tool verification first, or a targeted user question).
   - **Selective belief revision & trust auditing:** Retracting or downgrading a discredited source revises claims grounded solely in that source while preserving claims with independent grounds ([shared-output brief](shared-output-brief.md) Stage 3). Applying habit suspension (§2.5) to trust itself—occasionally spot-checking even high-trust sources against ground truth—prevents trust lock-in when a previously reliable source drifts or becomes stale.
   - **Bounded storage (§2.4, §2.7):** Raw claim-source traces remain transient in working memory; long-term Portable Personal State stores only compact per-source reliability profiles ($O(1)$ per known source entity, not $O(\text{messages})$) and compact provenance/ground tags on promoted Gate 2 facts.

### 2.10 Federated faculty relational cores (post-Phase-G analytical direction)

> Full analytical note: [Federated Faculty Relational Cores: Domain Taxonomy, Shared Meta-Algebra, and Cross-Core Calibration](federated-faculty-cores-notes.md).

**[derived, hypothesis]** Splitting relational cores by *encyclopedic human topic* (medicine, history, law) would violate §1.2 by duplicating identical DAG/causal machinery and breaking zero-anchor analogy. By contrast, splitting plastic cores only when faculties have **incompatible state carriers, composition algebras, or symmetry groups** yields up to six compact structural cores (`~5–8 MB` combined on 1 CPU thread)—**Conceptual/Taxonomic**, **Spatial/Motion**, **Temporal/Rhythmic/Causal**, **Syntactic/Symbolic-Tree**, **Social-Perspective/Affective ("Empathy")**, and **Magnitude/Ratio**—federated in an $O(C)$ star topology around shared `UnifiedEntityHandle`s:
1. **Local primitive algebras + 100% shared meta-solver:** Each core owns its native primitive parameterization (Boolean/`B4` matrices, $\text{SE}(d)$ Lie generators, tropical `STN` intervals, non-associative tree Merge, copy-on-write non-factive perspective overlays $\mathcal{W}_i$) while implementing a 4-method `RelationalCoreProtocol` (`converse`, `contract`, `assess`, `signature`) so one central hub runs AC-3 contraction, `IDA*-TT`, `Track 2a` analogy, and `Gate 1/2` consolidation without duplication.
2. **Unit-invariant, conflict-aware, non-sycophantic `EVOI`:** Continuous guard margins map via epistemic z-scores $\phi_c / \sigma_c$ into dimensionless `BOCPD`-clamped log-odds $\tilde{L}_c(h)$ with explicit Belnap conflict energy $\kappa(h) = \min(E_+, E_-)$ separating `UNKNOWN` from cross-core `DISPUTED`. Social/Affective signals carry `0.0` weight on objective world truth $P(h_{\text{world}})$ (preventing sycophancy) while governing pragmatic intent $P(h_{\text{intent}})$, interpersonal harm stakes `c_fail` in $U(a, h)$, and load-sensitive asking cost $C_{\text{epist}}(\text{ask}) = c_{\text{base}} + \gamma \hat{\lambda}_{\text{load}}$.
3. **Sequencing guard:** Finish **Phase G** on `UnifiedCoreV0` first before extracting `RelationalCoreProtocol` or introducing Core #5 (Social-Perspective & Affective).

---

## 3. Sequencing Rule: Complete Post-`v6` First *(Done — 2026-11-30)*

All three post-`v6` relational-core closure items are now complete, providing a clean verified handoff into Phase A:

1. **Confirm `v3_margin_pos` ($\tau = 2.71$) + `margin_bidir` on fresh seeds — done** (`576–580`, `1.92 h` GPU + `3.98 min` CPU; [f05 margin contract](memory-interface-v6-f05-margin-contract.md): `REJECTED` `9/18` under family-proxy bars due to `3/10` unlearned `views3` `perm/set` relations, while certifying `v3_margin_pos` at **`1.0000` empirical AUROC (`129/130`, `57/57` recall, `0` truly unlearned leaks)** alongside `d4` `margin_bidir`, `mitm_mdl`, `mitm_oe_tol80`, and `hard_then_soft_bp`).
2. **Complete Track 3 (multi-factor `sparse48` check) — done** (`566–570` confirmation + `571–575` frozen-core docking follow-up; [Track 3 contract](memory-interface-v6-track3-contract.md), [docking follow-up](memory-interface-v6-track3-docking-followup.md): retired `sparse48` from multi-factor boundaries and validated zero-SVD Frobenius L2 bilinear operators + zero-drift frozen docking).
3. **Write a post-`v6` boundary checkpoint — done** ([post-`v6` boundary checkpoint](post-v6-boundary-checkpoint.md): freezes the `3.40–5.18 MB` relational core, verified capabilities, retired mechanisms, and honest scope limits for the handoff into Phase A).

---

## 4. How the Post-`v6` Core Bridges into the North-Star System

The post-`v6` work is not a detour; most of its confirmed pieces map directly onto components of the small personal intelligence:

| Post-`v6` component (`[read]`) | Role in the personal intelligence architecture (`[hypothesis]`) | What must be added |
|---|---|---|
| `views3` (`3.40 MB`) + `B2-inter` exact candidate proposer | Compact, knowledge-light relational world/tool model | Online incremental updates as new entities & tools appear without full retraining |
| Track 1a combinator induction (`mitm_oe` / `mitm_mdl`) | Inducing new tool compositions or environment rules from a few observed examples | Active selection of *which* examples to probe next |
| Track 1b guided search (`DistanceMLP` + bounded `IDA*-TT` + margin step costs) | Multi-step planning over tools and environment actions under imperfect learned models | Partial observability, replanning on unexpected observations, action costs |
| Track 1c `mac_selective` + soft BP + working-memory slate | Fast constraint checking, belief narrowing, and bounded active working memory | Using remaining ambiguity in the CSP/belief slate to drive questions or probes; continuous STN/loop-closure relaxation (§2.8) |
| Track 2a feature-free structural alignment (`crst_full` + Sinkhorn/IsoRank) | Zero-anchor analogy when entering an unknown environment with familiar relational structure | Incremental/online partial-graph alignment as an unknown world is explored |
| Track 2b on-demand `BilinearPairNet` (`1.12 MB`) | Multi-argument tool calls `(tool, arg1, arg2) → result`, episodic events, provenance-tagged claims `(source, claim, condition)`, and curried **entities-as-operators / implicit functions** ($Op(a, u)$, $f_a(q)$) without $\Theta(N^2)$ tables | Dynamic event creation, applicability-gated entity operators, source-entity channel modeling (§2.9), and non-abelian $\text{SE}(2)/\text{SE}(3)$ frame composition (§2.8) |
| `v3_margin_pos` / `peer_u_max` / consistency critic / dual-route arbiter | Core uncertainty and contradiction signals for knowing when to abstain, probe, or ask | Decision-relevant Value of Information, user-intent ambiguity, ask-vs-probe policy, 4-valued `disputed` conflict resolution with learned source trust (§2.9), and separating geometric guard distance $\phi_m$ from epistemic $\Sigma_\psi$ (§2.8) |

---

## 5. Phased Roadmap After Post-`v6` Closure

Each phase should remain small, CPU-friendly, contract-driven, and accompanied by measured computation and byte-growth budgets per [computation reporting](computation-reporting.md).

### 5.1 Epistemic Scope & Sequencing Decision (`A–E` Synthetic Mechanistic Specs → `Phase F` Real Child World)

**[read, derived]** Phases A–C closed with high solve rates (`0.97–1.00`) on fresh seeds (`581–625`), raising a legitimate generalization concern: **synthetic phases test control and epistemic laws under idealized interfaces, not real-world grounding.** Specifically, the synthetic benchmark harnesses currently absorb five hard real-world translation problems before the core sees an input:
1. **Pre-packaged EVOI slates:** candidate hypotheses $H$, action utility/irreversibility matrices (`utilities`, `C_irrev`), and observation likelihoods are supplied by the task harness rather than constructed end-to-end from learned uncertainty and risk;
2. **Cleanly fingerprinted tool boundaries:** opaque tools return distinct status enums over integer handles rather than sparse structured schemas or ambiguous failure outputs;
3. **Uniform-error Sybil assumptions:** statistical copying detection (`Dong LLR` over $1/(V-1)$ uniform errors) has not yet faced correlated misconceptions among genuinely independent sources or paraphrased copies;
4. **Pre-labeled `domain_id`s & immediate binary feedback:** reliability trackers (`BOCPD`) receive discrete domain indices and clean boolean outcomes rather than discovering failure subspaces from features and delayed consequences;
5. **Pre-individuated entities & algebra-friendly graphs:** synthetic worlds favor balanced permutations, finite groups, and clean entity IDs, whereas performance already dipped whenever coverage grew sparse or non-algebraic (`51`-row `perm/set`, `A2` sparse $N = 1{,}024$, `C5` `R_alg = 0.8874`).

**Sequencing rule (`D → E → Real Child World`, recorded 2026-11-30):**
- **Do not redo Phases A–C piecemeal on real-world datasets.** Synthetic Phases A–E serve as controlled **"wind-tunnel" unit specifications** that isolate control/epistemic bugs and retire flawed mechanisms cleanly without dataset-noise confounds. Moreover, child-like learning across sessions cannot be tested coherently before **Phase D** (Two-Gate Consolidation) and **Phase E** (sensorimotor space, shape, and physical play) exist.
- **Complete `Phase D → Phase E` on controlled synthetic worlds first**, explicitly labeling all Phase A–E results as mechanistic unit verifications rather than claims of real-world generalization.
- **Immediately follow Phase E with `Phase F — Developmental Real-World ("Child World") Grounding`**, testing the full integrated `A–E` agent on simple, real-world child-learning data under strict anti-scaffolding rules (zero harness-supplied `belief`, `utilities`, `domain_id`, or custom error enums).

### Phase A — Minimal Unknown Environment & Active Probing *(Closed on synthetic unit benchmarks — 2026-11-30; [checkpoint](phase-a-boundary-checkpoint.md))*
- **Goal:** Move from passive tables to a small, partially observable interactive environment (e.g., an unknown relational graph / room-and-mechanism world where action effects and entity types are hidden at episode start).
- **Test:** Can the small core actively choose probes to identify unknown relations/transitions in far fewer steps than random exploration, reuse structural analogy (Track 2a) across unseen environments, and **temporarily set aside a working habit** to probe an alternative path and reconcile a hidden exception or shortcut with its earlier model?

### Phase B — Tools as Learnable Operators *(Closed on synthetic unit benchmarks — 2026-11-30; [checkpoint](phase-b-boundary-checkpoint.md))*
- **Goal:** Give the agent a small bank of initially undocumented tools (e.g., query tools, stateful transforms, calculators, external key–value stores—including noisy, domain-limited, or stale ones) alongside an environment.
- **Test:** Can the model learn each tool's relational interface and domain-specific reliability (§2.9) from a handful of calls, compose tools with environment actions to solve tasks it *cannot* solve from internal memory alone, and keep its own parameter size flat as external knowledge grows?

### Phase C — Question-Asking, Provenance & Epistemic Control (Ask vs. Probe) *(Closed on synthetic unit benchmarks — 2026-11-30; [checkpoint](phase-c-boundary-checkpoint.md))*
- **Goal:** Add an interactive user/oracle channel with an explicit cost per question, alongside reversible/risky environment probes and multiple external information sources of varying reliability, domain expertise, independence (echoed vs. independent), and trustworthiness (§2.9).
- **Test:**
  - Evaluate all five question triggers (contradiction/source conflict, unfamiliarity, decision-relevant ambiguity, user-private preference, irreversibility). Measure task success vs. *questions asked* and *unnecessary questions*—verifying that the agent self-probes when cheap and asks specific, high-information questions when needed.
  - Evaluate **provenance & conflict resolution**: can the agent learn which sources to trust or distrust per domain, detect echoed copies of a single upstream source, resolve conflicts in favor of the better-grounded source without over-querying, and mark unresolved conflicts `disputed` for probing or user clarification?

### Phase D — Two-Gate Consolidation & Bounded Personal Growth *(Closed on synthetic unit benchmarks — 2026-11-30; [checkpoint](phase-d-boundary-checkpoint.md))*
- **Goal:** Run multi-session personal streams containing (i) recurring workflows/skills, (ii) one-off noise, (iii) explicitly taught user facts/preferences, and (iv) untrusted external reads plus occasional source retractions/drift.
- **Test:** Measure:
  - **Skill compilation (Gate 1):** latency/search-step reduction on repeated tasks without Minton-style slowdown on unrelated tasks;
  - **Variation recognition & on-demand synthesis:** compare repetition-only Gate 1 compilation against variation-aware practice on (a) synthesizing a valid fallback when a primary edge/tool is blocked, (b) boundary calibration on held-out valid vs. subtly invalid variations, and (c) compactness of the compiled skill representation;
  - **Deliberate memorization (Gate 2) & provenance hygiene:** retention of explicitly taught user knowledge across intervening sessions without catastrophic forgetting, rejection of untrusted/adversarial read-only text attempting to overwrite Gate 2 beliefs, and **selective belief revision** (retracting a discredited source removes beliefs grounded solely in it while preserving independently supported beliefs, per [shared-output brief](shared-output-brief.md) Stage 3);
  - **Growth budget:** parameter/memory growth stays tightly bounded relative to stream length (`O(skills + deliberate facts + known sources)`, not `O(experience)`);
  - **Core upgradability:** mounting the exported Portable Personal State (Gate 2 relational store with compact provenance tags + source-reliability profiles + Gate 1 declarative specs) onto a fresh or upgraded intelligence core preserves Gate 2 knowledge and trust calibration with zero loss and recompiles Gate 1 skills in a small fraction of the original interaction cost.

### Phase E — Continuous/Hybrid Relations & Functional Entities (Space, Time, and Contact) *(Closed on synthetic unit benchmarks — 2026-11-30; [checkpoint](phase-e-boundary-checkpoint.md))*
- **Goal:** Extend the interactive relational core from discrete entities/steps to continuous space, event-driven continuous time, extended shapes $f_a(q)$, and physical/tool entities acting as gated operators $Op(a, u)$ ([continuous, hybrid, and functional entities §5](continuous-hybrid-and-functional-entities-notes.md#5-complexity-targets--candidate-cpu-native-progression-post-phase-d--phase-e)).
- **Test (3-rung CPU-native ladder):**
  1. **Rung E1 (Lie, shape & metric-temporal algebra):** exact continuous converse $G(-\theta)$, non-abelian $\text{SE}(2)$ composition, $K$-branch implicit shapes, and STN/loop-closure contraction vs. grid discretization;
  2. **Rung E2 (1D/2D unknown-parameter hybrid mechanisms):** event-driven mode discovery vs. fixed-$\delta t$ rollout drift, 1–2 touch active sys-id of hidden parameters $\psi$, and idempotent stop/jig entities used as mechanical `snaps`;
  3. **Rung E3 (Unknown-Physics Relational Push-T & assembly):** `< 5 MB` hybrid core vs. parameter-matched trajectory-cloning baselines across unseen off-center CoM/friction shifts, moving relational goals, obstacle-induced contact-face switching (§2.5/§2.6), and swapped pusher tools (§2.1).

### Phase F — Developmental Real-World ("Child World") Grounding *(Closed across Stage 1 norms/geometry & Stage 2 real senses/physics/CHILDES — 2026-12-01; [checkpoint](phase-f-boundary-checkpoint.md))*

> Full integration, anti-smuggling ingestion & benchmark note: [Phase F real-world integration & benchmark direction](phase-f-real-world-integration-direction.md).

- **Why child-scale real-world data first (`[derived, hypothesis]`):** Rather than jumping directly to adult enterprise APIs or encyclopedic web dumps—which conflate surface string conventions and encyclopedic scale with intelligence (§1.2)—real-world validation starts with **learning like a child**. A child's world stays small (`~300–1,000` everyday objects, properties, relations, and physical affordances) and CPU-native while breaking every synthetic crutch of Phases A–E:
  1. **Non-bijective hierarchies & asymmetric DAGs:** heavy hub fan-in (`100` objects $\to$ `animal`), taxonomic/part-whole trees (`is_a`, `has_part`), and transitive orders (`bigger_than`, `inside`) instead of balanced permutations or finite groups;
  2. **Pervasive exceptions & overgeneralization recovery:** learning broad defaults (*birds fly*, *four-legged animals are dogs*) and refining exceptions from direct play or caregiver correction (*penguins swim*, *bats are not birds*, *whales are not fish*), testing `A4` context-splitting, `C2` multi-valued testimony, and `D` Gate 2 updates on real categories;
  3. **Real correlated human perceptual/functional norms:** grounding multi-sense docking (`A3`) and `views3` on empirical human-elicited multimodal property norms (e.g., McRae / CSLB visual, tactile, auditory, and functional/action features) and developmental age-of-acquisition / caregiver interaction streams (WordBank / CHILDES) rather than orthogonal synthetic projections;
  4. **Correlated errors & unlabeled domains:** multi-source testimony where genuinely independent informants share human misconceptions (stress-testing `C2` copying detection beyond uniform $1/(V-1)$ errors) and where domain reliability boundaries must be inferred rather than read from an integer `domain_id` (`B3`/`C3`);
  5. **Coupled conceptual + physical play:** exercising discrete `A–D` alongside `E` (containers, sorting tools, block shapes, support/containment, and gentle physical probing) in one continuous developmental loop rather than siloed per-phase benchmarks.
- **Test & strict anti-scaffolding rules (`[derived]`):**
  - Run a multi-session **developmental curriculum** (`explore / play → use simple tools/containers → ask caregiver vs. test → consolidate across sessions`), never re-siloed into standalone A/B/C tasks.
  - **Zero harness crutches:** the evaluation harness is forbidden from passing pre-built `belief` distributions, oracle `utilities` / `C_irrev` matrices, ground-truth `domain_id` buckets, or custom role-identifying error enums; the agent must construct candidate hypotheses, confidence margins, risk estimates, domain partitions, and alias/entity resolution strictly from its own learned representations.

### Phase G — Peripheral Language Sense, Faithful Generation & External Agency Benchmarks *(Post-Phase F; next — `seeds 706+`)*

> Full language recognition/generation design & execution order: [Plan: Language Recognition (`ReadingSense`) and Faithful Language Generation](language-sense-and-generation-plan.md) and [Phase F integration note §5.2 Tier B](phase-f-real-world-integration-direction.md#52-tier-b--post-phase-f-head-to-head-interactive-agency-benchmarks).

- **Goal (`[derived, hypothesis]`):** Replace `F8c`'s regex-scoped `OneWayLexicalSkin` (`47` matched turns) with a reusable, licence-audited, zero-LLM **peripheral syntactic reading sense (`ReadingSense`)** emitting structured `ParseSlate`s (`0.0` memory drift on future parser swaps) paired with a **closed-loop faithful realizer (`LanguageRealizer`)** verified via `ReadingSense(Generate(F)) == F`, then evaluate `< 5 MB` Unified Core v0 head-to-head on established external agency benchmarks:
  1. **Step L1 (`CHILDES` Language Bridge):** Validate `ReadingSense v1` (frozen non-LLM UD parser) + compositional `LanguageRealizer v1` across the `27,701`-turn `CHILDES Eng-UK` corpus (`10×+` real turn coverage, round-trip faithfulness, and nonce-noun invariance) before adding planner confounds;
  2. **Step G.1 (`CLUTRR` + `StepGame`):** Multi-sentence narrative reading + coreference into `Track 1c` Horn saturation (`CLUTRR`, $k = 2, 3 \to 10$) and `E1c` `SE(2)`/STN loop closure (`StepGame`), reporting symbolic-graph upper bounds alongside raw-text and nonce-randomized relation arms;
  3. **Step G.2 (`BabyAI` + `DeepMind Alchemy`):** Language-conditioned NP filtering, `"after"/"then"` `STN` sequencing, active causal/tool probing (`A1`/`B1`), `C1` EVOI questions, and `D1`/`D2` Gate 1 skill compilation;
  4. **Step G.3 (`ARC-AGI-1` & `ARC-AGI-2`):** Pure `2–4` shot non-linguistic spatial/symmetry/operator abstraction (`E1a` + `E1b` + `Track 1a`/`D2`).

---

## 6. Literature Review Checkpoints Before Freezing New Contracts

Per [literature review](literature-review.md), before freezing any Phase A–G contract we must review primary sources and record shared findings in [prior work](prior-work.md) across:
1. **Active exploration & POMDP information gain** (Bayes-adaptive MDPs, active inference / expected free energy, curiosity-driven exploration, and cheap heuristics vs. exact VoI).
2. **Active learning & asking for help** (query-by-committee, expected model change, value of information, selective prediction / abstention, and interactive task learning).
3. **Tool learning & skill/option discovery** (options framework, macro-operator utility / Minton problem, library learning such as DreamCoder, and tool-use planning).
4. **Complementary learning systems & bounded continual learning** (fast/slow weights, surprise-gated consolidation, rehearsal vs. parameter isolation / tiny LoRA-like or operator deltas).
5. **Practice, variation & generalization phase transitions** (Schmidt's recall vs. recognition schema / variability of practice, version spaces & precondition learning, control funnels / quality-diversity, E-graphs / program equivalence, and grokking / MDL compression).
6. **Hybrid systems, manipulation funnels, temporal networks & functional entity models** (Mason pushing mechanics, preimage backchaining & sequential funnels; Henzinger hybrid automata & TAMP; Allen interval algebra & Dechter–Meiri–Pearl Simple Temporal Networks; steerable/Lie-group operators & conditioned implicit SDFs; Yoneda/observable-algebra and active system-identification baselines; see [continuous, hybrid, and functional entities §6](continuous-hybrid-and-functional-entities-notes.md#6-primary-source-literature-checkpoints-before-any-phase-e-contract)).
7. **Provenance, belief revision, multi-source truth discovery & epistemic vigilance** (Doyle TMS & de Kleer ATMS; Belnap 4-valued logic `B4`; AGM belief revision; Dawid–Skene & multi-source truth discovery with source-dependence/copying detection such as TruthFinder and Dong et al.; Jøsang Subjective Logic; semiring data provenance / W3C PROV; Sperber et al. epistemic vigilance; and data-vs.-instruction privilege separation / indirect prompt-injection defenses).
8. **Developmental concept learning, human multimodal norms & correlated-error truth discovery (before Phase F)** (Rosch basic-level/prototype categories; Carey conceptual change & bootstrapping; Gelman / Keil taxonomic vs. thematic relations & non-monotonic exceptions; Xu & Tenenbaum Bayesian word learning; McRae / Devereux CSLB empirical multimodal property norms; Frank et al. WordBank & MacWhinney CHILDES; and multi-annotator truth discovery under correlated errors / item difficulty such as Whitehill et al. GLAD and hierarchical copying/bias models).
9. **Syntactic/semantic reading senses & faithful data-to-text realization (before Step L1 / Phase G)** (Universal Dependencies, Nivre et al.; deep biaffine dependency parsing, Dozat & Manning; PropBank SRL & AMR semantic graphs, Palmer et al. / Banarescu et al.; deterministic realization via Grammatical Framework & `SimpleNLG`, Ranta / Gatt & Reiter; and structured data-to-text fidelity such as `WebNLG`, Gardent et al.; see [language recognition & generation plan §4](language-sense-and-generation-plan.md#4-mandatory-controls-anti-smuggling-audits--computation-accounting)).
10. **Federated core-knowledge modularity, epistemic modal Theory of Mind, interoceptive affect & calibrated opinion pooling (before any post-Phase-G multi-core contract)** (Spelke & Kinzler core knowledge & Baars/Dehaene Global Workspace; Fagin–Halpern–Moses–Vardi epistemic modal logic & Baker–Saxe–Tenenbaum Bayesian Theory of Mind; Seth/Barrett interoceptive predictive processing, appraisal theory & Hadfield-Menell CIRL; Genest & Zidek logarithmic pooling & odds-bounded fusion; Lambek non-associative syntactic calculus; see [federated faculty cores §5.2](federated-faculty-cores-notes.md#52-literature-review-checkpoints-before-any-multi-core-contract-docsliterature-reviewmd)).

---

## 7. Open Design Questions to Settle Before Phase A

1. **Interface modality for Phase A/B:** Stay purely symbolic-vector (entities + actions + tool tokens) for the first interactive contracts, or introduce a minimal sensory/text interface early?
2. **Representation of a compiled skill (Gate 1):** Given the core-upgradability requirement (§2.7), every promoted skill must maintain a core-agnostic declarative spec $(C, \mathcal{G}, \text{boundary examples})$ as its source of truth; the remaining design choice is how the rebuildable core-specific cache is realized (a composite operator/head in `views3`, a compressed search heuristic/policy prior, or a gated macro with explicit utility tracking).
3. **Representation of deliberately memorized knowledge (Gate 2):** Given the core-upgradability requirement (§2.7), explicit user-taught facts should live in a bounded, core-agnostic relational slot bank as the source of truth rather than direct core-specific weight updates—leaving open how the core indexes and queries that bank at low latency.
4. **Question language:** In Phase C, start with structured relational queries (e.g., *"what is `r(a, ?)`?"*, *"which of `{h1, h2}` do you prefer?"*, *"is action `a` safe?"*) before natural-language phrasing, so question specificity and information gain can be measured cleanly.
5. **Provenance granularity under bounded storage:** How many independent grounds per Gate 2 fact (e.g., top-$k$ independent ground tags vs. a compressed ATMS-style minimal-support summary) suffice to support selective revision when a source is discredited without growing memory linearly in stream length?

---

## 8. Candidate Mechanisms Suggested from `../relweblearner` (Suggestions Only)

> **[hypothesis / uncommitted]** The items below are **candidate suggestions** drawn from sibling project `../relweblearner` (a non-neural, fixed-algebra, event-sourced relational learner with pre-registered tests) to evaluate when designing Phase A–D contracts. They are recorded as options to test or adapt, **not** as committed architecture choices.

### 8.1 Suggestions for provenance, trust, and conflict resolution (§2.9)

- **Per-domain asymmetric trust weight + authority cliff** (`../relweblearner/src/relweblearner/trust.py`, `docs/theory.md §6`):
  - Track `(good, bad)` per `(source, relation class)` rather than as a global scalar, with witness weight $w = \frac{1 + \text{good}}{1 + \text{good} + p \cdot \text{bad}}$ ($p > 1$, e.g. `3.0`): fresh sources start at `1.0`, lies cost $p\times$ what truths earn (fast distrust, slow recovery).
  - Optional **earned authority with a hard cliff**: after `authority_k` clean corroborated facts (`bad == 0`) in one domain, a source earns sole-witness weight (`commit_k`) *in that domain only*—and a single caught lie forfeits authority outright.
  - **Protected fiat namespaces** (`act:*` for the learner's own committed acts, `correction*` for deliberate user corrections) sit outside reputation and cannot be spoofed by external reads.
- **Provisional vs. committed gate + "testimony never erases testimony"** (`../relweblearner/docs/theory.md §7`):
  - Single-source claims stay **provisional**; committing requires trust-weighted support $\ge \text{commit\_k}$ from independent sources (one source repeating a claim $1000\times$ counts once).
  - *Empirical scar to heed ("hen→bird"):* a majority-outvotes-minority rule deleted true multi-valued facts (`hen → bird` vs. `hen → female`). Consider letting only direct probes or user decrees retract testimony, keeping corroborated dissent visible as `disputed`, and judging whether a relation is single-valued on **raw testimony** rather than sparse committed facts.
- **Immutable origin sets & per-owner Sybil boundary** (`../relweblearner/docs/spec-society.md §4`):
  - Tag claims with an origin set keyed by *owner/origin* rather than relay/channel, left unchanged on retelling so echoed rumors accumulate zero extra citations (10 channels under one owner = 1 origin).
- **Name epistemic policies explicitly vs. internal contradiction** (`../relweblearner/docs/design-problem.md §2`):
  - Separate *coherent fresh-entity forgeries* (zero internal contradiction; rejected only by an explicit cross-source corroboration policy `P1`) from *overlap forgeries* (contradicting co-witnessed entities, which yield a genuine incompatibility residual), and name *absence-as-refutation* (`P2`) explicitly rather than smuggling it into geometry.
- **Separable per-source support maps (CRDT-style retraction)** (`../relweblearner/docs/theory.md §5`):
  - Store per-claim support as a separable `source → weight/count` map so a discredited source can be retracted by decrement without requiring an unbounded replay log.

### 8.2 Suggestions for curiosity, ambiguity, simulation, and upgrades (§2.3, §2.5–§2.7)

- **Wonder Ledger & curiosity as a policy layer (§2.3)** (`../relweblearner/docs/spec-curiosity.md`):
  - Rank open epistemic gaps as **`arbitrate`** (live conflicts) > **`confirm`** (provisional claims one witness short) > **`unknown`** (unanswerable parsed queries / failed tests).
  - Enforce hard caps (`wonder_cap`, `max_attempts` → **park** rather than loop), and route curiosity-fetched tool/oracle outputs through the exact same untrusted-testimony gate (1 oracle $\to$ `provisional` + spawns a `confirm` wonder).
- **Conditional commitments instead of averaging over ambiguity (§2.3, §2.5, §2.8)** (`../relweblearner/docs/g7-conditional-commitment-plan.md`):
  - When multiple consistent solutions survive (`|S| > 1`), avoid letting a continuous relaxation average/hedge between them; instead reify a minimal, hard-capped, scope-local **pivot condition** $C$ and emit conditional beliefs (`A if C, B if ¬C`), which also pinpoints the minimal bit to probe or ask.
- **Counterfactual simulation with `cf`-tagged provenance (§2.5, §2.6)** (`../relweblearner/src/relweblearner/simulate.py`):
  - Route consequential moves through *fork → simulate → score → commit or rehearsal-refuse*, stamping simulated traces `cf` so imagination stays auditable yet provably cannot leak into committed belief (`committed_has_no_cf`).
- **Error vs. content defects (§2.5)** (`../relweblearner/docs/spec-society.md §7`, `docs/theory.md §8`):
  - Distinguish a persistent structural mismatch that **violates observations** (error to localize/retract) from one that **contradicts zero observations** (e.g., $\mathbb{Z}/12\mathbb{Z}$ wrap-around—new structural content to bank/reify).
- **Belief-set diffs, bounded reflection, and one-way language skin (§2.7)** (`../relweblearner/README.md`, `src/relweblearner/reflection.py`, `docs/theory.md §11`):
  - Audit `Core v1` → `Core v2` upgrades via **belief-set diffs** (what was learned/unlearned) rather than raw weight diffs; bound self-monitoring via capped attention consumption; keep language as a deletable one-way skin over the relational core with `read(write(f)) == f` verification (expanded for general syntactic recognition and closed-loop realization in [language recognition & generation plan](language-sense-and-generation-plan.md)).
