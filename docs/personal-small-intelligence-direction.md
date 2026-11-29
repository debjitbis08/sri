# Small, Knowledge-Light Personal Intelligence: North-Star Direction

**Status:** Research direction note, 2026-11-29. **Not a frozen contract or an implemented architecture.**  
**Scope:** Articulates the long-term target system, how it connects to the nearly-complete post-`v6` relational-core tracks in [architecture and next directions](architecture-and-next-directions.md), and the phased path from static relational worlds to an interactive, tool-using, question-asking, continually consolidating personal model.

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

- **[hypothesis]** A tool (a calculator, shell command, database query, API, or physical actuator) is an initially unknown operator with preconditions, effects, costs, and failure modes.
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
| 1 | **Internal inconsistency (contradiction)** | Incompatible predictions across operators, routes, or constraints (e.g., `eq(a,b)` with `more(a,b)`, or CSP UNSAT) | *(This is the inconsistency case)* | Consistency critic, dual-route conflict, `B2-inter` / AC-3 UNSAT **[read]** |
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

---

## 3. Sequencing Rule: Complete Post-`v6` First

Before starting new interactive-environment contracts, we finish the post-`v6` relational-core work already in flight so none of its findings are left half-verified:

1. **Confirm `v3_margin_pos` ($\tau = 2.71$) + `margin_bidir` on fresh seeds** — currently recorded as an ablative follow-up on seeds `556–560` ([51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md)); needs an independent fresh-seed confirmation if we rely on it as the permanent few-shot abstention gate.
2. **Complete Track 3 (multi-factor `sparse48` check)** — settle whether disrupted sparse readers survive $F \ge 2$ independent factors at the sensory-to-core boundary ([architecture and next directions §5](architecture-and-next-directions.md#5-practical-sequence-once-interface-contract-finishes), [direction review §C1](direction-review.md#c1-settle-whether-the-pressure-survives-more-than-one-factor)).
3. **Write a post-`v6` boundary checkpoint** — freeze the relational core's verified capabilities, byte budgets, and known limits as the clean handoff into the interactive-agent phase.

---

## 4. How the Post-`v6` Core Bridges into the North-Star System

The post-`v6` work is not a detour; most of its confirmed pieces map directly onto components of the small personal intelligence:

| Post-`v6` component (`[read]`) | Role in the personal intelligence architecture (`[hypothesis]`) | What must be added |
|---|---|---|
| `views3` (`3.40 MB`) + `B2-inter` exact candidate proposer | Compact, knowledge-light relational world/tool model | Online incremental updates as new entities & tools appear without full retraining |
| Track 1a combinator induction (`mitm_oe` / `mitm_mdl`) | Inducing new tool compositions or environment rules from a few observed examples | Active selection of *which* examples to probe next |
| Track 1b guided search (`DistanceMLP` + bounded `IDA*-TT` + margin step costs) | Multi-step planning over tools and environment actions under imperfect learned models | Partial observability, replanning on unexpected observations, action costs |
| Track 1c `mac_selective` + soft BP + working-memory slate | Fast constraint checking, belief narrowing, and bounded active working memory | Using remaining ambiguity in the CSP/belief slate to drive questions or probes |
| Track 2a feature-free structural alignment (`crst_full` + Sinkhorn/IsoRank) | Zero-anchor analogy when entering an unknown environment with familiar relational structure | Incremental/online partial-graph alignment as an unknown world is explored |
| Track 2b on-demand `BilinearPairNet` (`1.12 MB`) | Representing multi-argument tool calls `(tool, arg1, arg2) → result` and episodic events without $\Theta(N^2)$ tables | Dynamic event creation during interaction and selective promotion |
| `v3_margin_pos` / `peer_u_max` / consistency critic / dual-route arbiter | Core uncertainty and contradiction signals for knowing when to abstain, probe, or ask | Decision-relevant Value of Information, user-intent ambiguity, and ask-vs-probe policy |

---

## 5. Phased Roadmap After Post-`v6` Closure

Each phase should remain small, CPU-friendly, contract-driven, and accompanied by measured computation and byte-growth budgets per [computation reporting](computation-reporting.md).

### Phase A — Minimal Unknown Environment & Active Probing
- **Goal:** Move from passive tables to a small, partially observable interactive environment (e.g., an unknown relational graph / room-and-mechanism world where action effects and entity types are hidden at episode start).
- **Test:** Can the small core actively choose probes to identify unknown relations/transitions in far fewer steps than random exploration, reuse structural analogy (Track 2a) across unseen environments, and **temporarily set aside a working habit** to probe an alternative path and reconcile a hidden exception or shortcut with its earlier model?

### Phase B — Tools as Learnable Operators
- **Goal:** Give the agent a small bank of initially undocumented tools (e.g., query tools, stateful transforms, calculators, external key–value stores) alongside an environment.
- **Test:** Can the model learn each tool's relational interface from a handful of calls, compose tools with environment actions to solve tasks it *cannot* solve from internal memory alone, and keep its own parameter size flat as external knowledge grows?

### Phase C — Question-Asking & Epistemic Control (Ask vs. Probe)
- **Goal:** Add an interactive user/oracle channel with an explicit cost per question, alongside reversible and risky environment probes.
- **Test:** Evaluate all five question triggers (contradiction, unfamiliarity, decision-relevant ambiguity, user-private preference, irreversibility). Measure task success vs. *questions asked* and *unnecessary questions*—verifying that the agent self-probes when cheap and asks specific, high-information questions when needed.

### Phase D — Two-Gate Consolidation & Bounded Personal Growth
- **Goal:** Run multi-session personal streams containing (i) recurring workflows/skills, (ii) one-off noise, and (iii) explicitly taught user facts/preferences.
- **Test:** Measure:
  - **Skill compilation (Gate 1):** latency/search-step reduction on repeated tasks without Minton-style slowdown on unrelated tasks;
  - **Variation recognition & on-demand synthesis:** compare repetition-only Gate 1 compilation against variation-aware practice on (a) synthesizing a valid fallback when a primary edge/tool is blocked, (b) boundary calibration on held-out valid vs. subtly invalid variations, and (c) compactness of the compiled skill representation;
  - **Deliberate memorization (Gate 2):** retention of explicitly taught user knowledge across intervening sessions without catastrophic forgetting of base capabilities;
  - **Growth budget:** parameter/memory growth stays tightly bounded relative to stream length (`O(skills + deliberate facts)`, not `O(experience)`).

---

## 6. Literature Review Checkpoints Before Freezing New Contracts

Per [literature review](literature-review.md), before freezing any Phase A–D contract we must review primary sources and record shared findings in [prior work](prior-work.md) across:
1. **Active exploration & POMDP information gain** (Bayes-adaptive MDPs, active inference / expected free energy, curiosity-driven exploration, and cheap heuristics vs. exact VoI).
2. **Active learning & asking for help** (query-by-committee, expected model change, value of information, selective prediction / abstention, and interactive task learning).
3. **Tool learning & skill/option discovery** (options framework, macro-operator utility / Minton problem, library learning such as DreamCoder, and tool-use planning).
4. **Complementary learning systems & bounded continual learning** (fast/slow weights, surprise-gated consolidation, rehearsal vs. parameter isolation / tiny LoRA-like or operator deltas).
5. **Practice, variation & generalization phase transitions** (Schmidt's recall vs. recognition schema / variability of practice, version spaces & precondition learning, control funnels / quality-diversity, E-graphs / program equivalence, and grokking / MDL compression).

---

## 7. Open Design Questions to Settle Before Phase A

1. **Interface modality for Phase A/B:** Stay purely symbolic-vector (entities + actions + tool tokens) for the first interactive contracts, or introduce a minimal sensory/text interface early?
2. **Representation of a compiled skill (Gate 1):** Should a consolidated skill be a learned composite operator/head in `views3`, a compressed search heuristic/policy prior, or a gated macro with explicit utility tracking?
3. **Representation of deliberately memorized knowledge (Gate 2):** Should explicit user-taught facts live in a bounded high-plasticity relational slot bank (with consolidation into operators only when generalized), or directly as constrained weight updates?
4. **Question language:** In Phase C, start with structured relational queries (e.g., *"what is `r(a, ?)`?"*, *"which of `{h1, h2}` do you prefer?"*, *"is action `a` safe?"*) before natural-language phrasing, so question specificity and information gain can be measured cleanly.
