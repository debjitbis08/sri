# Phase F Direction: Post-A–E Synthesis, Integrated System Tweaks & Real-World Developmental Grounding

**Status:** Research direction & pre-contract integration note, 2026-11-30. **Not a frozen contract or an implemented architecture; no runs executed.**  
**Scope:** Synthesizes what the closed `Phases A–E` synthetic specification ladder (`seeds 581–655`) demonstrated and exposed; specifies **five mandatory architectural tweaks** to the `A–E` codebase and **four verified historical components** to restore before touching real-world data; defines the **four-channel anti-smuggling data-ingestion interface**; and selects **external real-world datasets and benchmarks** for **Phase F ("Child World")** and post-Phase-F interactive agency. Connects directly to [personal small intelligence direction §5 Phase F](personal-small-intelligence-direction.md#phase-f--developmental-real-world-child-world-grounding-post-phase-e).

Evidence tags follow repository convention ([literature review](literature-review.md)):
- **[read]**: measured in a linked report, boundary checkpoint, or results file in this repository;
- **[derived]**: follows from definitions, code inspection, algebra, or counting stated here;
- **[familiar]**: established dataset, benchmark, or method from cognitive science, ML, or robotics (to be reviewed from primary sources in [prior work](prior-work.md) before freezing any Phase F contract);
- **[hypothesis]**: an untested architectural mechanism or expected real-world behavior.

---

## 1. Post-A–E Synthesis: Was the Synthetic Ladder a Success & What Did We Learn?

### 1.1 Verdict on Phases A–E (`[read, derived]`)

Across **75 fresh, strictly disjoint CPU seeds (`581–655`, `bit_exact = True`)** spanning [Phase A](phase-a-boundary-checkpoint.md), [Phase B](phase-b-boundary-checkpoint.md), [Phase C](phase-c-boundary-checkpoint.md), [Phase D](phase-d-boundary-checkpoint.md), and [Phase E](phase-e-boundary-checkpoint.md), the `A–E` ladder succeeded cleanly as a **controlled mechanistic "wind-tunnel" specification and falsification suite**—while intentionally claiming zero real-world generalization yet ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):

1. **Core North-Star invariants survived tight byte and compute budgets `[read]`:**
   - **Flat-size externalized knowledge (`B2`, `D3`):** `0 B` persistent core parameter growth across a `64×` increase in external volatile memory (`256 → 16,384` entries) and `1.000×` flat byte scaling across `4×` longer multi-session streams, with two users diverging to `1.000` personalization accuracy in **`1,184 B` (`0.139%` of core)**.
   - **Compiler-like core upgradability (`D4`):** Exporting a **`~9.0 KB` tensor-free `PortablePersonalState`** across incompatible cores (`Core v1: d=48, K=3` $\to$ `Core v2: d=64, K=4`) preserved `100%` of Gate 2 facts and trust profiles, recompiled Gate 1 skills in `0.139×` the original interactions, and shed `Core v1`'s suboptimal workaround quirks (`2.67 → 2.00` cost).
   - **Compact hybrid physical reasoning (`E3`):** A **`456 B`** hybrid relational Push-T core (`3`-tap limit-surface sys-id + $K=2$ implicit shape + relative $\text{SE}(2)$ contact-mode planner + obstacle habit suspension + `3`-probe tool operator $Op(\text{tool}, u)$) hit **`0.985`** across 4 OOD generalization axes (unseen CoM/friction, moving goals, obstacles, swapped pushers), where `42–44 KB` absolute and $\text{SE}(2)$-equivariant Behavioral Cloning collapsed to **`0.090`** and **`0.320`**.
2. **Pre-registered contracts actively falsified flawed mechanisms `[read]`:**
   - Nine initial sub-contracts (`A2`, `A3`, `B2`, `B3`, `C2`, `C3`, `D2`, `D4`, `E2`) tripped bars on fresh seeds—exposing aggressive docking LR basin ejection (`A3`), greedy CUSUM cold-start lock-outs (`B3`), cross-domain UCB step sharing (`C3`), unidirectional rewrite BFS horizon limits (`D2`), and narrow tap leverage (`E2`)—each diagnosed and confirmed on *fresh* follow-up seeds rather than tuned in-place.

### 1.2 Four Cross-Cutting Learnings (`[read, derived]`)

1. **Internal inconsistency and raw entropy cannot drive agency alone:**
   - Pure inconsistency missed Triggers 2–5 (`C1`: `4.8` catastrophic fails), while pure entropy wasted `100%` of probes on decision-irrelevant noise (`NC1`) and missed low-entropy high-stakes risks (`T5`). Myopic 1-step VoI starved reusable rule learning (`+2.52` vs. **`+241.08`** for amortized curiosity in `C5`).
   - Curiosity requires empirical determinism / prequential learning-progress parking (`A1`, `C5`)—**and** parking must run a **1-step reset-replay** check first so deterministic stateful cursors are not mistaken for random noise (`B4`: `5/5` cursors killed without replay).
   - Confident local habits are never broken by hard blocking or uncertainty gating (`A4`: `0/5`); breaking local consistency requires **soft corridor tabu + aspiration + surgical context-splitting** (`119.9 KB`, zero overwrite of `H_0`).
2. **Smooth Bayesian change-point tracking + statistical copying beat brittle trust heuristics:**
   - Hard 1-strike authority cliffs over-penalized cheap `80%`-accurate noisy tools (`3.29` vs. `2.00`), while hard-reset `CUSUM-UCB` suffered `3×` more high-stakes staleness failures (`8.0` vs. `2.6`). Smooth bounded-run-length **`BOCPD` with per-domain Bayes-UCB** (`232 B`) solved *both* regimes from one posterior (`C3`).
   - Metadata-only origin dedup failed against forged Sybils and Dawid–Skene collapsed (`0.625`); pairing origin sets with **Dong pairwise shared-error LLR** (`0.981`) and inferring relation multiplicity on **raw testimony before commitment** prevented the `hen→bird` multi-valued deletion scar (`1.000` vs. `0.000`, `C2`).
3. **Curried operators, minimal rewrite generators, and Lie/hybrid funnels beat grids and tables by `10×–200×`:**
   - Basis-curried entity/tool operators (`B1` `24.6 KB`, `E2c` `64 B`/entity) avoided Theorem B1 nullspace overfitting where dense $d \times d$ per-entity matrices failed at few-shot (`0.245` vs. `1.000`), while applicability masks stopped `100%` of untyped inert activations.
   - Goal-indexed `(C, G, boundary)` skill specs with cross-type negative probes and `"cf"`-quarantined MitM search (`D1`, `D2`) gave `22.7×` recurring speedup with **`1.000×` (zero) Minton blowup** (vs. `9.62×` naive) and `1.000` unseen multi-block fallback (`0.27×` bytes of lookup tables, which scored `0.000`).
   - Lie-$\text{SE}(2)$ operators (`112 B`), $K$-branch SDFs (`64 B`), STN/pose-graph slates, **Zeno-hysteresis** event modes (`0%` vs. `100%` stall), and **separating geometric clearance $\phi_m$ from epistemic $\Sigma_\psi$** (`1.000` vs. `0.000` on tight known-safe gaps) replaced `30×–185×`-larger grids (`E1`, `E2`).
4. **Exposed cracks & contract-bar hygiene to carry into Phase F:**
   - Whenever structure departed from balanced permutations/groups—passive `51`-row unions ([post-`v6` checkpoint](post-v6-boundary-checkpoint.md)), `A2` sparse `12.5%` $N=1{,}024$ non-algebraic graphs, `B1` basis-orthogonal $D_{128}$ (needing an `819 KB` `BilinearPairNet` fallback), and `C5` non-compositional `R_alg` (`0.8874` from `12–17` asks)—margins narrowed.
   - Several contract rejections (`F-A3.4`, `B2.4`, `C2.1`, `D4`, `F-D2.2`) stemmed from strict `>` ties at `1.0 == 1.0` or single-seed random baseline variance rather than agent defects; Phase F contracts must cap noisy baselines on 5-seed means paired with non-degenerate margin rules.

---

## 2. Five Mandatory Architectural Tweaks Before Real-World Data

Code inspection across [phase_a_core.py](../experiments/phase_a_core.py)–[phase_e_core.py](../experiments/phase_e_core.py) identifies five synthetic assumptions that will break immediately on real-world child data unless refactored first:

### 2.1 Open-World Pair Masks `(pos, explicit_neg)` Instead of Closed-Row `avail[a, s]` (`[derived]`)
- **Current synthetic defect:** In [phase_a_core.py](../experiments/phase_a_core.py) (`EpisodicTransitionStore.build_masks` + `balanced_bce`), observing `(s, a) -> outcome_set` sets `avail[a, s] = True`, training **every unobserved target $t \notin \text{outcome\_set}$ on that row as a confirmed `0.0` negative**. In real open-world learning (violating explicit policy `P2` in [direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29)), hearing *"dog has_part tail"* or *"robin is_a bird"* would actively train `OnlineViews3Core` that *"dog has_part ears = False"* and *"robin is_a animal = False"*.
- **Required tweak:** Replace row-dense `avail[a, s]` supervision with **sparse pair-level `(pos_pairs, explicit_neg_pairs)`** masks. Only verified refutations, failed probes, empirically confirmed `deg = 1` functional mutual exclusions, and out-of-type negatives enter `explicit_neg_pairs` (plus gentle margin-contrastive ranking over unconfirmed candidates); unobserved in-type pairs remain `Unknown (U)`.

### 2.2 Open-Ended Entity & Relation Slot Growth Decoupled from Fixed `(N, Pz)` Catalogs (`[derived, hypothesis]`)
- **Current synthetic defect:** `Views3SingleView` freezes `z` of shape `(N, Pz)` (`E = f(z)`) and `n_rel` at `__init__`, with reduced basis count `H = 16` (`854 KB`). In developmental streams, new concepts and relations arrive open-endedly: some arrive as unnamed perceptual encounters, while others (*"a dax is a bird"*, *"narwhal"*, *"mammal"*) arrive via testimony with **zero sensory features `z`**.
- **Required tweak:** Maintain an **expandable entity code bank $E \in \mathbb{R}^{N_{\text{cur}} \times d}$** decoupled from modality encoders (echoing [set-split-code v1](set-split-code-v1-results.md)):
  - Perceptually observed entities initialize via RMS-normalized Frobenius-L2 sensory adapters ([Track 3](memory-interface-v6-track3-contract.md), [senses.py](../src/senses.py));
  - Testimony-only / abstract entities spawn zero-sense handles docked relationally via `A3` anchor-outward docking;
  - Relation slots (`kcode`, `kbias`, Fixed Share `w`) append dynamically in $O(K H)$ bytes without disturbing learned relations, restoring `H = 32–64` for multi-factor real norms.

### 2.3 Defeasible Taxonomic Inheritance & Specificity Override (`[read, derived, hypothesis]`)
- **Current synthetic defect:** `A4`'s `HabitManager` splits contexts on 1-literal binary catalog bits, while earlier [taught truth v1](taught-truth-v1-results.md) showed neural readers fail the 2-step `individual → kind → default` chain on novel individuals (`sometimes → U` scored `0.00–0.03` on *"a dax"*).
- **Required tweak:** Generalize context-splitting pivots from raw feature bits to **relational/taxonomic predicates (`is_a*` sub-kinds)** with **specificity override**: direct observations or sub-kind rules (*penguin $\subset$ bird $\implies \neg$flies*) override broader defaults (*bird $\implies$ flies*) without overwriting the super-kind rule, and graded kind regularities (`always / usually / sometimes`) explicitly map `sometimes` to `U` (triggering `C1` ask/probe rather than defaulting to `False`).

### 2.4 End-to-End De-Scaffolding of `BOCPD`, `Dong Sybil`, and `EVOI` (`[derived, hypothesis]`)
- **Unlabeled domains (`C3`):** Replace external integer `domain_id` inputs in `BoundedBOCPDTracker` with **learned entity-type × relation-family buckets** so the agent discovers domain-specific source competence and staleness autonomously.
- **Correlated human misconceptions vs. Sybil copying (`C2`):** Upgrade `SourceDependenceTracker` (`Dong LLR`) from uniform $1/(V-1)$ error priors to an **item-difficulty / prototype-lure baseline** (`[familiar]` GLAD / hierarchical bias models) so independent informants sharing a common human misconception (*"whales are fish"*, *"bats are birds"*) are not falsely collapsed as Sybil clones, whereas rare arbitrary shared errors still flag copying.
- **Self-built EVOI slates (`C1`):** Construct candidate hypothesis sets $H$, belief weights, and irreversibility stakes directly from internal surviving candidates, `v3_margin_pos` / `BOCPD` posteriors, and `E2b` hazard margins—eliminating all harness-supplied `belief`, `utilities`, and `C_irrev` tensors.

### 2.5 Unifying Discrete (`A–D`) and Continuous/Functional (`E`) Under One Entity Handle (`[derived]`)
- Merge [phase_d_core.py](../experiments/phase_d_core.py) and [phase_e_core.py](../experiments/phase_e_core.py) so every `entity_id` carries both its discrete relational code $E_a$ (`is_a`, `has_part`, `used_for`, provenance) **and** optional continuous/functional fibers ($K$-branch shape $f_a(q)$, $\text{SE}(2)$ pose, and curried operator $Op(a, u)$ for containers, sorters, supports, and physical tools).

---

## 3. Restoring Proven Historical Components (and What Stays Retired)

Auditing earlier repository tracks against `phase_a_core.py`–`phase_d_core.py` shows four verified mechanisms were left out during the action-centric `A–D` synthetic sprints and should be restored into the unified system:

| Restored Component | Verified Repo Precedent (`[read]`) | Role in the Integrated Phase F System (`[derived, hypothesis]`) |
|---|---|---|
| **1. `mac_selective` + `hard_then_soft_bp` + Working-Memory Horn Saturation** | [Track 1c](post-v6-boundary-checkpoint.md) (`0.992` noisy CSP valid, `-91.3%` spurious UNSAT, `961×` slate speedup, `1.000` Horn precision) | Handles non-search conceptual reasoning: transitive `is_a*`/`part_of*`/`inside*` closure, multi-clue object identification (*"round + red + edible + grows on tree → ?"*), and passing surviving candidate domains $|D_x| > 1$ directly into `C1` EVOI questions—paired with `E1c`'s continuous STN/pose-graph slate. |
| **2. Operator-Response Emergent Entity Typing (`resp-shared-parsimony`)** | [types from geometry v1](set-types-geometry-v1-results.md) (`1.000` meaningless recall & zero-shot unseen-relation type reuse) | Replaces synthetic tool error enums: derives entity sorts and category-mistake masks (*"is happiness made of wood?"*) directly from *within-core* operator-response geometry (`‖M_r x‖`), feeding both `D2` rewrite preconditions and `C3` unlabeled `BOCPD` domain buckets. *(Never used for cross-seed alignment, per Track 2a.)* |
| **3. Provenance-Tracked `eq` & Reversible Quotient Merging ($V/\sim$)** | [equality v2](equality-relations-v2.md) & [Track 1b](post-v6-boundary-checkpoint.md) (`5/5` auto-discovered quotients) | Resolves real-world coreference without pre-individuated IDs: merges co-referring perceptual handles (`#42`), child words (`"doggy"`), and adult labels (`"dog"`) via a learned `eq` relation that remains **retractable** under `C3` selective revision when homonyms or false merges (*bat [animal]* vs. *bat [sport]*) are discovered. |
| **4. Fact/Operator-Level Meta-Relation Rules ("Told About a Relation")** | [amortized introduction v1](amortized-introduction-v1.md) (*apply rules to facts, not code MLPs*) | `amortized-introduction-v1` showed code-space MLPs fail unseen inverses (`0.50`), whereas operator/fact-level rules (`M_R1 ← M_R2ᵀ`, `R1 ⊆ R2` in Horn saturation) execute zero-shot (`k = 0` examples) when a caregiver defines a new word (*"contains is the opposite of inside"*). |

*(Optional standby: keep [Track 1b](post-v6-boundary-checkpoint.md)'s `DistanceMLP` on standby only if multi-step plans exceed horizon $L \ge 8$; for $L \le 6$ child-world horizons, `IDA*-TT` + Gate 1 compiled skills requires zero extra training.)*

### Explicitly Kept Retired (Do Not Re-Import) (`[read]`)
- **`sparse48` / 1-coord disrupted sensory readers** at multi-factor boundaries ([Track 3](post-v6-boundary-checkpoint.md): starves categorical factors `5/5`; superseded by Frobenius-L2 bilinear sensory docking).
- **Pre-`v6` neural `conflict-loop` middle-item generator** ([conflict loop v1](conflict-loop-v1-results.md): `0.00–0.04` true witness accuracy; superseded by `B2-inter` + Track 1c contraction, while fast-vs.-deliberate arbitration already lives in `Gate 1 cache` vs. `Track 1c / IDA*-TT`).
- **Truth-as-predicted-entity `pred` heads** ([taught truth v1](taught-truth-v1-results.md): `-0.15` to `-0.31` multi-hop penalty vs. operator heads + Belnap `B4` ledger), **co-trained `Snap`**, and **neural inverse code encoders (`Enc`)**.

---

## 4. Multi-Channel Data Ingestion & Anti-Smuggling Boundary

### 4.1 Rule #0: Zero LLM-Smuggled World Knowledge (`[derived]`)
To test genuine **small, knowledge-light intelligence** ([direction §1.2](personal-small-intelligence-direction.md#12-intelligence-vs-knowledge)), the ingestion pipeline is **strictly forbidden** from encoding words, categories, or statements through pretrained language or vision-language models (BERT, GPT, CLIP text) whose weights already store encyclopedic facts.
- **Words & utterances** enter through a thin, deletable **one-way lexical skin** ([direction §8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527)) that maps surface strings/frames to **opaque lexical IDs** with zero pretrained semantic embeddings.
- **Perceptual senses** enter either as empirical human sensory/motor feature vectors (modality-partitioned) or through strictly non-linguistic frozen perceptual encoders registered in [src/senses.py](../src/senses.py) (with verified `SHA256` and permissive license tracking).

### 4.2 Four Privilege-Tiered Developmental Channels (`[derived, hypothesis]`)

Data is fed chronologically in **Age-of-Acquisition multi-session streams** across four channels aligned with our Tier `3 > 2 > 1 > 0` privilege firewall:

| Channel | Privilege Tier | Input Payload | Internal Routing |
|---|---|---|---|
| **1. Perceptual Senses** | **Tier 3 (`direct_sense`)** | `(obs_handle, modality_dict={visual, tactile, auditory, shape_probes}, pose)` | Projects present modalities via Frobenius-L2 adapters + `E1b` SDF (`0`-masking unobserved senses per [senses.py](../src/senses.py) `Joint`). |
| **2. Active Sensorimotor & Tool Play** | **Tier 3 (`direct_probe`)** | Agent-chosen `(action/tool_id, target_handles, u)` $\to$ `(next_pose/mode, observed_effect, hazard)` | Updates `OnlineViews3Core` (open-world pair mask), `E2b` $(\phi_m, \Sigma_\psi)$ physics posterior, and `E2c`/`B1` curried operators **only on probed pairs**. |
| **3. Caregiver / User Interaction** | **Tier 2 (`user_caregiver`, costed)** | Naming (*"that's a puppy"*), generic defaults (*"birds fly"*), explicit corrections, meta-rules (*"contains = inside⁻¹"*), & answers to `C1`/`C5` EVOI questions | Binds co-attended handles via `eq`, writes explicit teachings/corrections to Gate 2 (`D3`), and triggers `A4` taxonomic exception splits. |
| **4. Multi-Source Testimony & External Reads** | **Tier 1 / Tier 0 (`testimony` / `untrusted_read`)** | `(source_id, claim_frame)` from crowd annotators, noisy peers, echoed copies, or external files | Routed strictly through `ProvenanceBeliefLedger` (`Belnap B4` + unlabeled `BOCPD` + lure-adjusted `Dong LLR`); blocked from Gate 2 self-promotion or instruction injection. |

Each session terminates with **Gate 1 utility-gated skill compilation + Gate 2 consolidation + transient working-memory flush**, testing retention and bounded byte growth across developmental stages.

---

## 5. External Real-World Datasets & Target Benchmarks

We separate **Tier A (Immediate Phase F "Child World" benchmarks)**—CPU-native, real human/physical datasets targeted directly in Phase F—from **Tier B (Post-Phase-F head-to-head agency benchmarks)** where a `< 5 MB` knowledge-light core can compete directly against frontier models (`[familiar]`, primary sources and licenses to be recorded in [prior work](prior-work.md) before freezing contracts).

### 5.1 Tier A — Immediate Phase F Developmental Benchmark Suite ("Child World")

1. **`F1` — Real Multimodal Concept Grounding & Exceptions (`CSLB` / `McRae` + `WordNet` Child Slice + Inductive Projection) `[familiar, hypothesis]`:**
   - **External sources:** **Centre for Speech, Language and the Brain (CSLB) Concept Property Norms** (Devereux et al., 2014: `638` everyday concrete concepts across `visual`, `tactile`, `auditory`, `motor/functional`, and `encyclopedic` features) / **McRae Norms** (McRae et al., 2005: `541` concepts), paired with the child-vocabulary taxonomic/meronymic DAG (`is_a`, `has_part`) and **Osherson/Gelman property-induction** test splits.
   - **Tests:** Open-world pair learning (Tweak 1), cross-sense `A3` docking (*predict tactile/functional affordances from vision alone*), `Track 1c` multi-clue CSP identification, operator-response typing (`set-types-geometry`), and `A4` default-plus-exception inheritance on real outliers (*penguin, bat, whale, ostrich, platypus*).
2. **`F2` — Developmental Caregiver Stream & Correlated-Error Testimony (`WordBank` + `CHILDES` + Real Crowd Datasets) `[familiar, hypothesis]`:**
   - **External sources:** **WordBank** MacArthur–Bates CDI Age-of-Acquisition norms (Frank et al., 2017: empirical `16–30` month child acquisition order across `~300–680` concepts), **CHILDES** caregiver-child interaction frames (MacWhinney, e.g., Brown/Providence naming, recasts, and Q&A), and **real multi-annotator crowd datasets** containing genuine correlated human misconceptions (**BlueBirds** Welinder et al. 2010; **CUB-200 / AwA2** human crowd attribute labels; **Snow et al. 2008**).
   - **Tests:** Open-ended entity/relation slot growth (Tweak 2), reversible `eq` alias/homonym resolution (*"doggy" ↔ "dog"*, *"bat"*), `C1`/`C5` caregiver question efficiency, unlabeled-domain `BOCPD`, lure-adjusted `Dong` copying vs. shared human misconceptions (Tweak 4), and selective belief retraction.
3. **`F3` — Coupled 2D Physical & Tool Play (`Virtual Tools` / `PHYRE` / Planar `Push-T`) `[familiar, hypothesis]`:**
   - **External sources:** **Virtual Tools** (Allen et al., 2020) / **PHYRE** (Bakhtin et al., 2019) 2D CPU physical tool-use & containment/support puzzles alongside **Planar Push-T** (Chi et al., 2023), linked to the *same* unified object handles (Tweak 5).
   - **Tests:** `E1b` shape probing, `E2b` 1–3 trial active physical sys-id, `E2c` functional container/tool operators $Op(a, u)$, and `A4`/`D2` habit suspension and fallback synthesis when a habitual physical action is blocked.
4. **`F4` — Longitudinal Multi-Age Consolidation & Live Core Upgrade `[derived, hypothesis]`:**
   - **Protocol:** Stream `F1–F3` across longitudinal age slices (`18m → 24m → 30m` AoA), enforcing bounded byte growth (`O(skills + Gate 2 facts + known sources)`), and execute a mid-development **`Core v1 → Core v2` incompatible dimension/branch upgrade** (`D4`) verifying zero Gate 2 / trust loss, habit-quirk auditing, and fast skill recompilation on real concepts.

### 5.2 Tier B — Post-Phase-F Head-to-Head Interactive Agency Benchmarks

Once Phase F closes on Tier A, three established external benchmarks test our exact `< 5 MB` knowledge-light thesis directly against large frontier models:
1. **ARC-AGI (`ARC-AGI-1` & `ARC-AGI-2`, Chollet 2019/2024) `[familiar]`:** Zero encyclopedic knowledge; pure `2–4` shot discovery of object individuation, `SE(2)`/$D_4$ symmetries (`E1a`), topology/containment (`E1b`), counting, and compositional operator synthesis (`Track 1a` + `D2`).
2. **DeepMind Alchemy (Wang et al., 2021) & BabyAI / MiniGrid `[familiar]`:** Multi-episode latent causal graph + undocumented tool discovery (`A1` + `B1`), cross-episode structural analogy (`A2`), EVOI probing (`C1`), and Gate 1 skill compilation (`D1`).
3. **CLUTRR (Sinha et al., 2019) & StepGame (Shi et al., 2022) *(zero-pretrained / symbol-randomized)* `[familiar]`:** Out-of-distribution relational composition (`k = 2 → 10` kinship hops via `Track 1c` Horn saturation) and multi-hop 2D metric-spatial loop closure (`E1c` STN + $\text{SE}(2)$ relaxation).

---

## 6. Execution Sequence & Pre-Contract Gates

Per [AGENTS.md](../AGENTS.md), [literature review](literature-review.md), and [computation reporting](computation-reporting.md), Phase F proceeds in four gated steps without touching fresh confirmation seeds (`656+`) prematurely:

1. **Literature & Data-License Gate ([prior work](prior-work.md)):** Review primary sources for [direction §6.8](personal-small-intelligence-direction.md#6-literature-review-checkpoints-before-freezing-new-contracts) (`CSLB`/`McRae`, `WordBank`/`CHILDES`, Rosch/Carey/Gelman/Xu–Tenenbaum, `GLAD`/correlated-error crowd truth discovery, `Virtual Tools`/`PHYRE`), verify dataset licenses and `SHA256` checksums, and record established baselines and known failure modes in [prior work](prior-work.md).
2. **Unified Agent Implementation & Unit Tests (`experiments/phase_f_core.py`, `tests/test_phase_f_core.py`):** Implement `UnifiedRelationalAgent` combining `A–E` + **§2's 5 tweaks** + **§3's 4 restored components** on single-thread deterministic CPU (`bit_exact = True`), specifying theoretical time/byte complexity up front.
3. **Zero-Crutch Dev Pilot (`seed = 520`):** Validate the 4-channel ingestion pipeline and Tier A (`F1–F4`) runners on `seed = 520`, auditing that zero harness crutches (`belief`, `utilities`, `domain_id`, custom error enums, or pretrained LLM embeddings) cross the agent boundary and calibrating non-degenerate baseline/margin bars.
4. **Frozen Phase F Confirmation Contracts (`seeds 656+`):** Freeze pre-registered Phase F contracts and run fresh disjoint multi-seed CPU confirmations with separated deterministic scientific reports and measured runtime/memory artifacts.
