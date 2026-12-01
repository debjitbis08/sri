# Confirmation Contract — Phase G Scope C: Single Retained `UnifiedPhaseGAgent` Across L1, G1, and G2

**Status:** Frozen pre-run contract, 2026-12-01 (dev smoke `seed = 520` verified: `6/6` tracks + `DET_UNIFIED = PASS`, cumulative `3.41 MB < 5 MB`, `0.000` retention drift; fresh confirmation seeds `726–730` pending clean-tree execution).  
**Fresh seeds:** `726, 727, 728, 729, 730` (5 strictly unused seeds, disjoint from dev smoke `520`, Phases A–F `546–705`, Step L1 `706–710`, Step G.1 `711–715`, Step G.2 `716–720`, and Step G.2-v2 `721–725`). Zero hyperparameter, architecture, or threshold changes permitted after running `726–730`.  
**Historical artifacts:** All frozen contracts and reports (`706–725`) remain strictly untouched.

**Scope (Completing Scope C from both Phase G independent audits):**
Runs **ONE single retained `UnifiedPhaseGAgent` instance** sequentially across all Phase G benchmarks without resetting or dropping prior readers/memories, with explicit thin adapter boundaries and **zero idle core**:
1. **`U1` (L1 CHILDES Grounding + Real `DynamicViews3Core` Consolidation):**
   - Populates `UnifiedCoreV0` (`d=64, k=4, h=32, pz=16`) via `ReadingSense v1` `ParseSlate`, saturates `is_a*` via `core.wm_slate` + `core.meta_rules`, runs defeasible overrides in `core.taxonomy` and reversible `eq` diminutives in `core.quotient`, and **genuinely consolidates and queries `core.core` (`DynamicViews3Core`)** for positive vs. negative relational triple AUC (eliminating the idle `DynamicViews3Core` critique).
2. **`U2` (G1a/G1b CLUTRR via `ParseSlateRelationReader` + Retained `core.meta_rules`):**
   - Reads full `CLUTRR` (`9,074` train, `1,146` test) **strictly through `ParseSlate`** (`tokens`, `mentions`, `frames`), eliminating G1's raw spaCy `Doc` bypass.
   - Induces binary Horn composition rules from opaque `k = 2, 3` graphs directly into the **same retained `UnifiedCoreV0.meta_rules`** under disjoint relation IDs (`offset = 6`, preserving L1's `is_a*` rule intact).
3. **`U3` (G1c Rectified StepGame via Shared `ParseSlateRelationReader` + Universal $d$-D `GeneralAxisAlgebraCore`):**
   - Reads rectified `StepGame` (`correct_clean` + `correct_noise`, `k = 1..10`) **strictly through the exact same `ParseSlateRelationReader` class** (zero `len(s)==1 and s.isupper()` hardcoding; entities come from general UD argument/mention projection).
   - Replaces G1c's hardcoded `n_rels == 9` Moore-neighborhood basis vectors with closed-form $O(R^2)$ minimal-absorption-degree $d$-dimensional axis discovery (`GeneralAxisAlgebraCore`), verified simultaneously on `1D (R=3)`, `2D (StepGame R=9)`, and `3D (R=27)` plus `PE.STNLoopClosureSlate` `SE(2)` noisy loop closure.
4. **`U4` (G2a/G2b Rule-Free BabyAI + Honest Egocentric EVOI via Shared `Gate1SkillCompiler` & `core.evoi`):**
   - Unsupervised `GridAffordanceLearner` verified via bijective ID-permutation invariance (`permuted_id_solve_delta <= 0.05`), `ParseSlateActionGrounder` with full `loc_hint` + precedence signature, `STN` vs. `Toposort` vs. `No-Order`, shared `PD.Gate1SkillCompiler` with optimal-length guard (strictly saving A\* expansions!), and strictly egocentric `G2b` EVOI (`16` ambiguous + `16` unambiguous, zero grid peeking, real grounded verbs `go_to`/`pick_up`).
5. **`U5` (G2c Official Untouched `SymbolicAlchemy` via Shared `core.evoi` & Shared `Gate1SkillCompiler`):**
   - Runs DeepMind's exact untouched `dm_alchemy.symbolic_alchemy.SymbolicAlchemy` (`40` eps × `10` trials/seed + `12` unseen `offset=2, bonus=30` alt-reward eps) directly through `agent.core.evoi.evoi` and `agent.skill_compiler` against proven exact optimal joint-allocation oracle, `explore_then_plan`, and official-style `random_bot`.
6. **`U6` (Zero-Forgetting Retention Audit & Single Cumulative `< 5 MB` Plastic Budget):**
   - Re-evaluates the **EXACT SAME retained `UnifiedPhaseGAgent` instance** (without resetting!) on L1 (both symbolic AND `DynamicViews3Core` AUC), CLUTRR (`Graph` + `Raw`), StepGame (`clean` + `noise`), and BabyAI (`28` probe episodes across all 7 levels), requiring exact **`0.000` retention delta** across every prior task.
   - Measures the **single cumulative plastic footprint** retaining ALL tasks simultaneously (`UnifiedCoreV0` + CLUTRR Horn & `ParseSlate` reader + StepGame axis algebra & `ParseSlate` reader + BabyAI grounder & induced mechanics + shared `Gate1SkillCompiler` + `CoreLanguageBridge` + Alchemy causal memory) under **`5,242,880 B` (`5 MiB`)**.
   - Captures `git` status **at process start** before writing reports so **`git.dirty == false`** is genuinely verified in `-runtime.json`.

**Code:** [experiments/phase_g_unified_agent.py](../experiments/phase_g_unified_agent.py), [experiments/phase_g_unified_contract.py](../experiments/phase_g_unified_contract.py), [tests/test_phase_g_unified.py](../tests/test_phase_g_unified.py).

---

## 1. Prior Work & Architectural Boundaries

Full audit history and primary-source citations are recorded in [prior work §Scope C](prior-work.md) and [independent Phase G evidence review](phase-g-independent-review.md):
- **Reusable cognitive architectures:** Soar (Laird 2012 **[read]**) provides longstanding precedent for combining shared memory, learning, symbolic reasoning, and task problem solving across domains.
- **Explicit adapter boundaries (honest disclosure):** One shared `UnifiedCoreV0`, one shared `ReadingSense v1` (`ParseSlate`), one shared `LanguageRealizerV1`, and one shared `PD.Gate1SkillCompiler` operate across all 5 benchmarks; thin domain-interface adapters (`ParseSlateRelationReader` instances for CLUTRR/StepGame, `GeneralAxisAlgebraCore`, `ParseSlateActionGrounder`, `InducedGridMechanics`, and per-episode Alchemy causal tables) are explicitly enumerated and counted inside the single cumulative `< 5 MB` plastic budget.

---

## 2. Frozen Design, Complexity & Separated Resource Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** `5` single-thread CPU workers (`torch.set_num_threads(1)`, `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), bit-exact replay on `seed = 726`.
- **Dev-smoke selection/tuning cost (measured on `seed = 520` before freeze):** `394.15 s` wall (`393.55 s` aggregate CPU including replay; earlier pre-regularization smoke diagnostic `423.51 s` wall / `422.89 s` CPU also logged for full transparency = `817.66 s` cumulative dev-smoke wall).
- **Separated peripheral vs. cumulative retained plastic vs. process memory (measured on dev smoke `seed = 520`):**
  - **Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `[0, 0]` vectors):** `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) active disk, `0` stored vectors in core.
  - **Stage 1 `LanguageRealizerV1`:** `0` neural params.
  - **Single cumulative retained plastic state (`< 5,242,880 B` cap, holding ALL 5 tasks simultaneously):**
    - Retained `UnifiedCoreV0` (incl. consolidated `DynamicViews3Core` `1.71 MB` + `117` `meta_rules` + `taxonomy` + `quotient`): `~1.71 MB`;
    - Retained CLUTRR `ParseSlateRelationReader` + Horn aux: `~1.54 MB`;
    - Retained StepGame `ParseSlateRelationReader` + `72 B` `GeneralAxisAlgebraCore`: `~0.13 MB`;
    - Retained BabyAI `ParseSlateActionGrounder` + `InducedGridMechanics` + shared `PD.Gate1SkillCompiler` + `CoreLanguageBridge` + Alchemy peak causal memory: `~0.02 MB`;
    - **Cumulative total plastic bytes (`seed = 520`):** **`3.41 MB` (`65.0%` of 5 MiB cap)**.
  - **Peak worker process RSS:** reported separately in `-runtime.json` (`~1.2–1.6 GiB` dominated by Python/PyTorch/spaCy runtime + batch `ParseSlate` objects during CLUTRR training).
- **Complexity orders:**
  - `UnifiedCoreV0` consolidation: $O(S \cdot |E_{\text{pos}}| \cdot d \cdot k)$ (`45` steps, `~1.3 s`);
  - `ParseSlateRelationReader`: $O(\text{epochs} \cdot N_{\text{ex}} \cdot \bar{f})$ sparse SGD + $O(|V|^2 \log |V|)$ Kruskal MST;
  - `GeneralAxisAlgebraCore`: $O(R^2)$ closed-form minimal-absorption-degree isomorphism (independent of dimension $d$);
  - `RuleFreeGridPlanner` + shared `Gate1SkillCompiler`: $O(E_{\text{exp}} \log E_{\text{exp}})$ A\* with $O(1)$ optimal-guarded macro lookup;
  - `RuleFreeAlchemyAgent` + exact optimal oracle: $O(N_{\text{obs}} d^2 + d^3)$ ridge fit + Pareto simple-path enumeration + branch-and-bound over `3` stones.

---

## 3. Pre-Committed Pass/Fail Bars (`5/5` Fresh Seeds `726–730`)

Global determinism bar **`DET_UNIFIED`: `bit_exact == True`** (repeating `seed = 726` bit-for-bit). Every track is evaluated strictly `5/5` across `726–730`.

| Track | Scope | Pre-Committed Bar (`5/5` fresh seeds `726–730`) |
|---|---|---|
| **`U1`** | L1 CHILDES grounding + real `DynamicViews3Core` consolidation | `l1_symbolic_acc == 1.0`, `l1_eq_diminutive_acc == 1.0`, `l1_views3_core_auc >= 0.95` |
| **`U2`** | G1a/G1b CLUTRR (`ParseSlate` + retained `core.meta_rules`) | `induced_horn_rules >= 100`, `graph_overall_acc >= 0.95`, `graph_unseen_k4_to_10_acc >= 0.95`, `raw_parseslate_overall_acc >= 0.60`, `parseslate_used_directly == True`, `registered_in_retained_core_meta_rules == True` |
| **`U3`** | G1c StepGame (`ParseSlate` + universal $d$-D `GeneralAxisAlgebraCore`) | `dim == 2`, `unique_points == 9`, `fit_accuracy >= 0.99`, `clean_overall_acc >= 0.90`, `noise_overall_acc >= 0.90`, `se2_loop_closure_contracted == True`, `universal_1d_3d_axis_discovery_ok == True`, `parseslate_used_directly == True` |
| **`U4`** | G2a/G2b Rule-free BabyAI + honest egocentric EVOI + shared `Gate1` | `discovered_direct_transforms >= 1`, `discovered_conditional_transforms >= 1`, `permuted_id_solve_delta <= 0.05`, `parse_en_exact_full_rate >= 0.90`, `raw_english_solve_rate >= 0.85`, `raw_vs_ast_gap <= 0.08`, `stn_gain_vs_no_order >= 0.35`, `shared_gate1_babyai_promoted >= 5`, `shared_gate1_babyai_hits >= 10`, `gate1_expansions_saved > 0`, `evoi_ask_rate_on_ambiguous == 1.0`, `evoi_ask_rate_on_unambiguous == 0.0`, `evoi_solved_ambiguous_rate >= 0.90`, `evoi_net_gain_vs_always_ask > 0.0`, `evoi_choice_round_trip_acc == 1.0`, `evoi_choice_corruption_reject_rate == 1.0`, `len(distinct_verbs_asked) >= 2` |
| **`U5`** | G2c Official untouched `SymbolicAlchemy` via shared `core.evoi` & `Gate1` | `agent_vs_exact_oracle_ratio >= 0.78`, `gain_vs_explore_then_plan >= 40.0`, `gain_vs_random_bot >= 60.0`, `alt_reward_agent_vs_oracle_ratio >= 0.70`, `discovered_potions_mean >= 5.0`, `evoi_probe_decisions_mean > 0.0`, `evoi_act_decisions_mean > 0.0`, `shared_gate1_alchemy_promoted_total >= 10` |
| **`U6`** | Zero-forgetting sequential retention & single cumulative `< 5 MB` plastic budget | `single_retained_core_instance == True`, all `7` retention deltas (`l1_sym`, `l1_views3_auc`, `clutrr_graph`, `clutrr_raw`, `stepgame_clean`, `stepgame_noise`, `babyai_probe`) `== 0.0`, `under_5mb_cumulative_budget == True`, `licence_status == "clear"`, `weights_verified == True`, `ner_disabled == True`, `vectors_shape == [0, 0]`, `stored_vectors_in_core == 0`, `realizer_neural_params == 0` |

---

## 4. Results (Pending Clean-Tree Confirmation Execution on Fresh Seeds `726–730`)

*To be populated strictly after committing a clean working tree (`git.dirty == false` captured at process start) and executing `experiments/phase_g_unified_contract.py --mode confirm --workers 5 --dev-smoke-wall-s 817.66 --dev-smoke-cpu-s 816.44`.*
