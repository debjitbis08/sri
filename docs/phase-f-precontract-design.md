# Phase F / Unified Core v0 Pre-Contract Design Decisions: Open-World Developmental Grounding ("Child World")

**Status:** Pre-contract design decisions (2026-11-30; bridges the closed synthetic `A–E` ladder in [Phase E boundary checkpoint](phase-e-boundary-checkpoint.md) into [personal small intelligence direction §5 Phase F](personal-small-intelligence-direction.md#phase-f--developmental-real-world-child-world-grounding-post-phase-e); no fresh-seed confirmation contract frozen yet — seeds `656+` remain untouched until Unified Core v0 unit tests and the `seed = 520` dev pilot pass).  
**Scope:** Specifies **Unified Core v0 (`experiments/phase_f_core.py`)**, integrating all verified `A–E` mechanisms with **five concrete architectural fixes** surfaced by auditing `phase_a_core.py–phase_e_core.py` against real developmental data, plus **four proven earlier repository components** restored into the main core, while keeping three known-bad mechanisms explicitly retired. All primary-source literature findings are recorded in [prior work §Phase F](prior-work.md#phase-f-developmental-real-world-child-world-grounding--unified-core-v0-2026-11-30).

**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Phase F transitions from synthetic wind-tunnel unit specifications (`A–E`) to **child-scale real-world developmental grounding** (empirical human multimodal property norms, non-bijective taxonomic/part-whole DAGs with non-monotonic exceptions, correlated-error testimony without external `domain_id`s, reversible alias/homonym resolution, and coupled conceptual + physical play) under strict **zero-harness-crutch rules**.

Evidence tags follow [literature review](literature-review.md#search-record-and-honesty) and [prior work](prior-work.md): **[read]**, **[abstract]**, **[derived]**, **[familiar]**, **[hypothesis]**.

---

## 0. Hard Engineering & Zero-Crutch Invariants (`M1–M9`)

Locked by unit tests in `tests/test_phase_f_core.py` **before** running the `seed = 520` dev pilot or freezing any `656+` confirmation contract:

1. **M1 — Zero harness crutches (anti-scaffolding rule):** The evaluation harness NEVER passes pre-built `belief` distributions, oracle `utilities` / `C_irrev` matrices, ground-truth `domain_id` buckets, pre-deduplicated canonical entity IDs, or custom role-identifying error enums into the core. Candidate slates, uncertainty margins, failure risk estimates, emergent domain buckets, and alias quotients are constructed strictly inside Unified Core v0.
2. **M2 — Open-world epistemic hygiene (`P2: absence-as-refutation`):** Observing positive facts `(s, r, t)` on a multi-valued relation (`has_part`, `is_a`, `has_property`, `made_of`, `inside`) NEVER trains unobserved in-type pairs `(s, r, t')` as `0.0` negatives. Only explicit refutations, failed probes, inferred functional (`deg = 1`) exclusions, and emergent out-of-type pairs enter `explicit_neg_pairs`; unobserved in-type pairs remain `UNKNOWN (U)`.
3. **M3 — Zero-drift dynamic growth (`N_cur`, `R_cur`, `H ∈ [32, 64]`):** Appending new perceptually observed entities (via Track 3 Frobenius-L2 sensory adapter), purely verbal/abstract entities (`z = None`, via A3 anchor-outward docking), or new relation rows `(kcode, kbias, w)` produces `0.0` (`< 1e-6`) drift on all existing entity rows and previously compiled relation logits.
4. **M4 — Defeasible specificity without parent forgetting:** Adding a sub-kind exception (`penguin ⊂ bird` does not `fly`) overrides inheritance for `penguin` and its instances while keeping the parent default (`bird → flies`) intact (`0%` parent corruption). Kind properties marked `SOMETIMES` explicitly return `UNKNOWN (U)` with EVOI ask/probe escalation rather than defaulting to `False` (fixing `taught-truth-v1`'s `0.00–0.03` failure on `"a dax"` **[read]**).
5. **M5 — Reversible provenance-tracked `eq` quotients:** Raw assertions remain attributed to their original raw handle (never destructively merged). Retracting a discredited source (`C3`) or detecting a functional/taxonomic contradiction (`bat [mammal]` vs. `bat [sports_tool]`) retracts the `eq` edge in $O(1)$ and restores both handles cleanly with `0` cross-contamination.
6. **M6 — Unified Track 1c + E1c working-memory contraction & unified handle:** One `entity_id` carries both its discrete relational code $E_a \in \mathbb{R}^d$ and optional continuous/functional Phase E fibers (`SE(2)` pose, `KBranchShape`, `SysIDBelief`, curried `Op(a, u)`). Discrete Horn saturation + `mac_selective` / `hard_then_soft_bp` and continuous `STNLoopClosureSlate` + shape-clearance checks contract jointly over the same active entity slate.
7. **M7 — Retired-component exclusion invariant:** Unified Core v0 contains **zero** `sparse48` / 1-coord disrupted sensory readers, **zero** pre-v6 neural conflict-loop middle-item generators, **zero** truth-as-entity `pred` heads, and **zero** neural inverse code MLP encoders (`amortized-introduction` `Enc`).
8. **M8 — Canonical-bytes-exact SHA-256 verification & bit-exact CPU determinism:** Pure single-thread pinned CPU (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`), canonical JSON serialization via `phase_c_core.save_scientific_report`, verified `bit_exact == True`, separated scientific `.json.gz` and `-runtime.json`, and `< 5 MB` persistent core budget.
9. **M9 — Zero short-circuited baselines & tests-first gating:** Every comparator/ablation arm executes its real algorithm (`closed_world_row_bce_core`, `fixed_catalog_frozen_slots`, `flat_feature_pivot_only`, `uniform_dong_no_lure_baseline`, `global_trust_no_type_buckets`, `irreversible_alias_merge`, `hard_ac3_no_soft_bp`, `code_mlp_meta_relation_baseline`), and `tests/test_phase_f_core.py` passes `100%` before running `experiments/phase_f_pilot.py`.

---

## 1. Five Architectural Tweaks Incorporated into Unified Core v0

### Tweak 1 — Open-World Pair-Masked `OnlineViews3Core` (fixing `phase_a_core.py:210-240`)
- **Defect diagnosed (`[read, derived]`):** `EpisodicTransitionStore.build_masks` sets `avail[a, s] = True` for an entire row whenever `(s, a)` is observed, causing `balanced_bce` to treat every entity $t \notin \text{outcome\_set}$ as a confirmed `0.0` negative. On sparse, multi-valued real child concepts, hearing `"dog has_part tail"` actively trains `"dog has_part ears = False"`, violating `P2` ([direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29)) and PU-learning theory (Elkan & Noto 2008; Kiryo et al. 2017; Bekker & Davis 2020 **[abstract]**).
- **Fix in `OpenWorldTransitionStore` + `open_world_balanced_bce`:**
  - Replace row-dense `avail[a, s]` with explicit pair masks **`(pos_mask, neg_mask)`** of shape `(R, N, N)`:
    - `pos_mask[r, s, t] = True`: confirmed positive observations / corroborated claims.
    - `neg_mask[r, s, t] = True`: **only** (i) explicit verified refutations & failed probes, (ii) functional (`deg = 1`, inferred from raw testimony via Phase C multiplicity guard) exclusions, and (iii) emergent out-of-type pairs from Component #2 (`OperatorResponseTypeClusterer`).
    - All remaining unobserved in-type pairs `(s, r, t)` carry `pos_mask = neg_mask = False` (**`UNKNOWN (U)`**, zero negative gradient).
  - Loss computes balanced softplus BCE strictly over `pos_mask` and `neg_mask` (with graceful zero-safe normalization when either set is empty for a relation).

### Tweak 2 — Decoupled Dynamically Expandable Entity & Relation Slots (`DynamicViews3Core`, `H = 32–64`)
- **Defect diagnosed (`[read, derived]`):** `Views3SingleView` (`phase_a_core.py:264-293`) froze `z` of shape `(N, Pz)`, froze `n_rel`, forced `E = f(z)`, and shrank basis capacity to `H = 16`. Developmental streams introduce entities open-endedly—some perceptually before names (with empirical norm vectors `z`), others purely via caregiver testimony (`"a dax is a bird"`, `"mammal"`, `z = None`).
- **Fix in `DynamicViews3Core` (`d = 64, K = 4, H = 32` default, `32–64` configurable):**
  - Maintain a **decoupled expandable entity code table** $E \in \mathbb{R}^{N_{\text{cur}} \times d}$ per view (per [set-split-code-v1](set-split-code-v1-results.md) **[read]**).
  - **Perceptual initialization:** Track 3 zero-SVD **Frobenius-L2 bilinear sensory adapter** (`SensoryFrobeniusAdapter`, zero `sparse48`!) projects an incoming perceptual norm vector $z \in \mathbb{R}^{P_z}$ into $E[e_{\text{new}}]$ without modifying existing rows.
  - **Verbal/abstract initialization (`z = None`):** Uses **A3 anchor-outward K-branch multi-start docking** (`AnchorOutwardDocker` over current frozen operator bank $M_r$) to place $E[e_{\text{new}}]$ purely from relational testimony with `0.0` drift on old entities.
  - **Dynamic relation growth (`add_relation`):** Appends `(kcode[r_new], kbias[r_new])` and Fixed-Share routing weights `w[r_new]` in-place without resetting old slots (`0.0` logit drift on old relations).
  - **Restored multi-factor capacity (`H = 32`):** Basis bank across 3 views (`lin_0, nl_0, lin_1`) takes `3 × 32 × 64 × 64 × 4 B = 1.57 MB` (`float32`), comfortably inside the `< 5 MB` cap while doubling multi-factor relational rank over Phase A's `H = 16`.

### Tweak 3 — Defeasible Taxonomic Inheritance (`DefeasibleTaxonomicEngine`, upgrading A4)
- **Defect diagnosed (`[read, derived]`):** A4's `HabitManager` splits only on 1-literal binary catalog bits, and [taught truth v1](taught-truth-v1-results.md#L36-L48) **[read]** showed neural readers fail the 2-step `individual → kind → default` chain (`sometimes → U` scored `0.00–0.03` on `"a dax"`).
- **Fix (Reiter 1980; Touretzky 1986; Horty 1994 **[abstract]**):**
  - Generalize A4 context pivots to **taxonomic `is_a` sub-kinds** over Track 1c `is_a*` transitive closures.
  - Store kind-level defaults `(kind, prop_rel, prop_val, modality ∈ {ALWAYS, USUALLY, SOMETIMES, NEVER}, polarity ∈ {+1, -1})`.
  - **Specificity override:** Minimal ancestors under strict taxonomic subsumption (`k1 ≺ k2 ⇔ k1 is_a* k2 ∧ ¬(k2 is_a* k1)`) override more general ancestors (`penguin ⊂ bird` overrides `bird → flies` without modifying `bird`).
  - **Skeptical `U` & EVOI escalation:** `SOMETIMES` defaults and conflicting incomparable paths (**Nixon diamonds**) explicitly return `UNKNOWN (U)` / `DISPUTED` with `escalate_evoi = True` rather than defaulting to `False`.

### Tweak 4 — De-Scaffolded BOCPD, Lure-Aware Dong Sybil, and Self-Built EVOI (`DeScaffoldedEpistemicLayer`)
- **Unlabeled domains (`EmergentDomainBOCPD`):** Removes external integer `domain_id` from `BoundedBOCPDTracker`; routes every `(source, entity, rel)` observation to an internally discovered bucket key `(emergent_type_cluster(entity), rel_family(rel))` produced by `OperatorResponseTypeClusterer`.
- **Shared misconceptions vs. copying (`LureAwareSourceDependenceTracker`):** Replaces uniform `1 / (V - 1)` error probability in `SourceDependenceTracker` with an online **prototype/popular-lure background distribution** $p_{\text{lure}}(v \mid s, r)$ derived from internal entity-code cosine similarity $\operatorname{sim}(E_s, E_v)$ blended with observed non-majority answer frequency (Whitehill et al. 2009; Pochampally et al. 2014 **[abstract]**). Independent informants sharing a high-lure misconception (`"whale is_a fish"`) produce near-zero copying LLR, while Sybil clones copying rare idiosyncratic errors (`"whale is_a toaster"`) are strongly discounted.
- **Self-built EVOI slates (`SelfBuiltEVOIController`):** Constructs hypothesis slates `(H, belief, utilities, obs_likelihoods)` internally from (i) `DynamicViews3Core` top-$k$ candidate margins + Track 1c surviving CSP domains + `DefeasibleTaxonomicEngine` `U/DISPUTED` flags, (ii) `E2b` separated hazard clearance $(\phi_{\text{hazard}}, \Sigma_\psi)$ for internal consequence stakes `C_fail`, and (iii) `EmergentDomainBOCPD` empirical probe/caregiver reliability—zero harness-passed tensors!

### Tweak 5 — Unified Discrete A–D + Continuous E Entity Handle (`UnifiedEntityRegistry`)
- Unifies `phase_a_core`–`phase_d_core` and `phase_e_core` under one **`UnifiedEntityHandle(entity_id)`** carrying:
  - Discrete relational slot index `code_idx` ($E_a \in \mathbb{R}^d$), optional perceptual vector `sensory_z`, live reversible `eq` representative, and provenance/Gate-2 references;
  - Optional Phase E continuous/functional fibers: `pose_se2` ($\text{SE}(2)$), `shape_kbranch` ($K$-branch SDF $f_a(q)$), `sysid_belief` ($(\phi_m, \Sigma_\psi)$), and curried operator handle `Op(a, u)` (for containers, sorters, jigs, pushers).

---

## 2. Four Restored Past Components & Three Explicitly Retired Mechanisms

| Restored Component | Source in Repo (`[read]`) | Role in Unified Core v0 |
|---|---|---|
| **1. Track 1c `mac_selective` + `hard_then_soft_bp` + WM Horn Saturation** | [Track 1c contract](memory-interface-v6-track1c-contract.md) (`0.992` noisy CSP, `-91.3%` spurious UNSAT, `961×` slate speedup) | Runs $O(\log m)$ parallel Boolean squaring for `is_a*`/`inside*`/`bigger_than*` closures & Horn rules on an $m \le 64$ slate alongside `E1c` STN/SE(2) contraction; solves multi-property identification CSPs (`round ∧ red ∧ sweet → ?`) with automatic `hard_then_soft_bp` fallback and feeds surviving $|D_x| > 1$ domains to `SelfBuiltEVOIController`. |
| **2. Operator-Response Emergent Typing (`resp-shared-parsimony`)** | [set-types-geometry-v1](set-types-geometry-v1-results.md#L13-L21) (`1.000` meaningless recall & zero-shot unseen-rel reuse) | Computes per-entity response profiles $[\|M_r E_e\|, \|M_r^\top E_e\|]$ strictly within one core (never across seeds) with parsimony narrowness pressure to reject category mistakes (`"is happiness made_of wood?"`), supply out-of-type negatives to Tweak 1, supply unlabeled domain buckets to `EmergentDomainBOCPD`, and gate Phase D/E operators. |
| **3. Provenance-Tracked `eq` / Reversible Quotient Merging ($V / \sim$)** | [equality-relations-v2](equality-relations-v2.md) + Track 1b (`5/5` auto-discovered quotients) | Keeps raw handles separate (`visual_17`, `"bunny"`, `"rabbit"`, `"bat_1"`, `"bat_2"`) with provenance-tracked `eq` claims; reasons over live quotient $V / \sim_{\text{eq}}$ while enabling $O(1)$ C3 retraction or contradiction-triggered homonym un-merging with `0` cross-contamination. |
| **4. Fact-Level Meta-Relation Rules ("Told About a Relation")** | [amortized-introduction-v1](amortized-introduction-v1.md#L300-L313) (`Enc` failed at `0.50`; fact-level rules work zero-shot) | Compiles caregiver meta-definitions (`contains = inverse_of(inside)`, `sub_relation_of`, `synonym_of`, `transitive`, `symmetric`, `composed_of`) directly to operator-level transpose ($M_{R_1} \leftarrow M_{R_2}^\top$) + Horn slate rules in `0` instance examples. |

**Explicitly Retired (Never Re-Imported — Invariant M7):**
- `sparse48` / 1-coord disrupted sensory readers (Track 3 retired; replaced by Frobenius-L2 bilinear sensory docking).
- Pre-v6 neural conflict-loop middle-item generators (`0.00–0.04` witness accuracy; superseded by `B2-inter` + Track 1c contraction + Gate 1 fast cache vs. deliberate BP/search).
- Truth-as-entity `pred` heads (`-0.15` to `-0.31` cost vs. operator heads + Belnap `B4`) and neural inverse code MLP encoders (`amortized-introduction` `Enc`).

---

## 3. Architecture Diagram (`experiments/phase_f_core.py`)

```mermaid
flowchart TB
    Raw["Real Developmental Stream (Zero Harness Crutches)<br/>Perceptual Norms z (CSLB/McRae) + Verbal Testimony + Caregiver Meta-Rules + Physical Play"] --> Reg["UnifiedEntityRegistry + ReversibleQuotientManager (eq)<br/>One entity_id: discrete code_idx + optional SE(2), KBranchShape, SysID, Op(a,u)"]
    Reg --> Core["DynamicViews3Core (H=32-64, d=64, K=4)<br/>Open-World Pair Masks (pos_pairs, explicit_neg_pairs)<br/>Frobenius-L2 Sensory Adapter + A3 Anchor-Outward Verbal Docking"]
    Core --> Types["OperatorResponseTypeClusterer (resp-shared-parsimony)<br/>Category-Mistake Rejection + Out-of-Type Negs + Emergent Domain Buckets"]
    Types --> Core
    Core --> WM["UnifiedWorkingMemorySlate (Track 1c + E1c, m<=64)<br/>Horn Saturation (is_a*, inside*, Meta-Rules) + mac_selective/hard_then_soft_bp<br/>+ STN/SE(2) Loop Closure + KBranchShape Containment Check"]
    WM --> Tax["DefeasibleTaxonomicEngine (Upgraded A4)<br/>Specificity Override (penguin < bird) + SOMETIMES/Diamond -> U"]
    Types --> Epist["DeScaffoldedEpistemicLayer<br/>EmergentDomainBOCPD + LureAwareSourceDependenceTracker + Belnap B4<br/>+ SelfBuiltEVOIController (Margins + CSP Domains + E2b Hazard Gate)"]
    Tax --> Epist
    WM --> Epist
```

---

## 4. Minimal Pre-Phase-F Dev Pilot Suite (`seed = 520` Only)

Before freezing any fresh-seed (`656+`) Phase F confirmation contract, `experiments/phase_f_pilot.py` runs **Unified Core v0** on **`seed = 520` only** across a coupled child-scale real-world developmental curriculum sourced from empirical **McRae / CSLB human multimodal concept property norms** (cached locally under `data/phase_f/` with exact SHA-256 verification) + real developmental taxonomic hierarchy, exceptions, homonyms, correlated misconceptions, caregiver meta-rules, and physical container/sorter play—under strict **zero-crutch rules**:

| Module / Track in Pilot (`seed = 520`) | What Is Tested | Mandatory Real Baselines (Zero Stubs) |
|---|---|---|
| **F1 — Open-World Multimodal Concept & Dynamic Growth** | Real empirical human concept-property norms (`visual`, `parts`, `material`, `size_shape`, `tactile`) fed incrementally: perceptual items via Frobenius-L2 adapter, purely verbal items (`"a dax is a bird"`) via A3 docking, new relations appended online (`0.0` drift on old slots), partial positive-only observations + explicit refutations + emergent out-of-type negatives. | `closed_world_row_bce_core` (the `phase_a_core` row-dense `avail[a, s]` bug), `fixed_catalog_frozen_slots` |
| **F2 — Defeasible Taxonomic Inheritance, Track 1c CSP/Horn & Meta-Rules** | Transitive `is_a*` / `inside*` closure via WM Horn saturation; non-monotonic exceptions (`penguin ⊂ bird`, `ostrich ⊂ bird`, `whale ⊂ mammal`, `bat ⊂ mammal`) preserving parent defaults; `SOMETIMES → U` escalation on novel verbal `"dax"` (fixing `taught-truth-v1`); noisy multi-property identification CSPs (`mac_selective` + `hard_then_soft_bp` feeding surviving domains to EVOI); zero-shot caregiver meta-rules (`contains = inverse_of(inside)`, `sub_relation_of`). | `flat_feature_pivot_only`, `hard_ac3_no_soft_bp`, `code_mlp_meta_relation_baseline` |
| **F3 — Emergent Typing, Reversible `eq` Aliases & De-Scaffolded Epistemic Control** | Category-mistake rejection (`"is happiness made_of wood?"`) via `resp-shared-parsimony`; reversible `eq` alias merge (`bunny ~ rabbit`) + contradiction/retraction un-merge (`bat_animal` vs. `bat_baseball` with `0` cross-contamination); unlabeled `EmergentDomainBOCPD` discovering per-domain informant reliability without `domain_id`; `LureAwareSourceDependenceTracker` separating independent shared misconceptions (`whale → fish`) from rare-error Sybil clones (`whale → toaster`); `SelfBuiltEVOIController` deciding ask vs. probe vs. act strictly from internal margins + `E2b` hazard clearance. | `uniform_dong_no_lure_baseline`, `global_trust_no_type_buckets`, `irreversible_alias_merge` |
| **F4 — Coupled Conceptual + Physical Play (Unified Handle)** | Same `entity_id`s carry discrete taxonomy/properties (`box`, `ball`, `cup`, `block`, `heavy_vase`) AND Phase E `SE(2)` poses, `KBranchShape` fit clearances, `E2b` separated hazard uncertainty, and curried `Op(container/sorter, x)` operators: joint Track 1c (`inside*`, `bigger_than*`) + E1c (`STN` + `SE(2)` loop closure + shape-clearance fit) contraction + safe active probing of fragile/unknown objects. | `discrete_only_no_physical_fiber`, `collapsed_hazard_no_evoi` |

---

## 5. Declared Theoretical Complexity & Separated Memory Accounting

Per [computation reporting](computation-reporting.md):

| Component | Persistent State (`dtype`) | Time Order | Target Budget |
|---|---|---|---|
| **`DynamicViews3Core` ($V=3, H=32, K=4, d=64, N \le 512, R \le 32$)** | Basis $B$: `3 × 32 × 64 × 64 × 4 B = 1.57 MB`; `E_table`: `3 × N × 64 × 4 B` (`384 KB` at $N=512$); `kcode/kbias`: `~125 KB` (`float32`); `SensoryFrobeniusAdapter`: `~128 KB` | Pair-masked update: $O(V R_{\text{act}} K (H d^2 + |P_r \cup N_r| d))$; verbal A3 dock: $O(T_{\text{dock}} K |\text{anchors}| d)$ | **`~2.2 MB` (`≪ 5 MB`)** |
| **`OperatorResponseTypeClusterer` ($J \le 16$ type gates)** | Gate weights + prototypes: `~16 KB` (`float32`) | Profile build: $O(R N d^2)$; gate eval: $O(J R)$ | **`< 32 KB`** |
| **`UnifiedWorkingMemorySlate` (Track 1c + E1c, $m \le 64$)** | Ephemeral workspace only (`0 B` persistent; `~48 KB` transient) | Horn squaring: $O(R m^3 \log m)$ bit ops; `mac_selective`: $O(k e |D| \bar{d})$; `soft_bp`: $O(k T_{\text{bp}} e |C|^2)$; STN/GN: $O(I_{\text{gn}} m^3)$ | **`0 B` persistent** |
| **`DefeasibleTaxonomicEngine` + `FactLevelMetaRuleEngine`** | Compact rule dicts (~`48 B`/default, ~`40 B`/meta-rule) | Specificity query: $O(|A_{\text{anc}}|^2)$ over $is\_a^*$ ancestors | **`< 16 KB`** |
| **`ReversibleQuotientManager` (`eq`)** | Provenance-tagged `eq` edges (~`48 B`/edge) | Quotient rebuild: $O(|V_{\text{eq}}| + |E_{\text{eq}}|)$; retract: $O(1)$ | **`< 16 KB`** |
| **`DeScaffoldedEpistemicLayer` (BOCPD + Lure-Dong + B4 + EVOI)** | `232 B`/(src, emergent-bucket) + `24 B`/src-pair + `32 B`/support | BOCPD: $O(r_{\max})$; Lure-Dong: $O(|S|^2)$; EVOI: $O(|Q||H||A|)$ | **`< 64 KB`** |
| **`UnifiedEntityRegistry` (Phase E fibers)** | `64 B`/shape + `24 B`/pose + `56 B`/sysid + `64 B`/curried-op | Pose/converse: $O(d)$; clearance: $O(K g^2)$ | **`< 64 KB`** |

**Measured computation targets (`torch.set_num_threads(1)`, single-thread pinned CPU, zero GPU, `bit_exact = True`):**
- Total persistent Unified Core v0 footprint: **`< 3.0 MB` (`≪ 5 MB` cap)**.
- Unit tests (`tests/test_phase_f_core.py`): **`< 10 s` CPU**.
- Dev pilot (`seed = 520`, `F1–F4` with real human norms + all baselines + bit-exact replay): **`≤ 120 s` CPU**.
