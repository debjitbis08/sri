# Phase G Scope C-v2 — Audited Single Retained `UnifiedPhaseGAgentV2` Contract (`seeds 731–735`)

> **Status:** `FROZEN PRE-RUN` (fresh confirmation seeds `731–735`, dev smoke `521` tracked in `reports/phase-g-unified-v2-dev-runtime.json`).
> **Frozen historical artifacts untouched:** All prior contracts and reports (`706–730`, including [phase-g-unified-contract.md](phase-g-unified-contract.md) and [phase-g2-v2-contract.md](phase-g2-v2-contract.md)) remain strictly unchanged per repository governance.

---

## 1. Purpose, Audit Closures & Calibrated Scope

This contract directly remediates **every remaining technical and scientific finding** from [phase-g-corrections-review.md](phase-g-corrections-review.md) (Reviewer 1) and the second independent technical audit (Reviewer 2) on `e3f3ea9`:

| Audit Finding on Scope C (`e3f3ea9`) | Scope C-v2 Remediation (Verified in Code & Fresh Seeds `731–735`) |
|---|---|
| **`U1` "CHILDES" was a 9-sentence toy fixture with in-sample AUC** | Stage 1 (`U1_v2`) executes the **real `27,701`-turn `CHILDES Eng-UK` corpus** extraction (`~813` extracted turns + `36`-utterance `AUDITED_CHILDES_GOLD` audit) and grounds real **`CSLB/McRae` `16`-d empirical perceptual norms** into `DynamicViews3Core`, evaluating **`l1_heldout_views3_auc` strictly on a disjoint `25%` held-out test split** (`zero` train/test overlap asserted). Caregiver `eq` diminutive links are explicitly labeled as **caregiver-taught reversible equivalence links** (verified with retraction split). |
| **Silent bug: `train_stage_clutrr` wiped L1's `(0, 0) -> 0` `is_a*` rule from `core.meta_rules`** | CLUTRR induces its `117` Horn rules with `meta_engine=None` and **non-destructively appends** them into `self.core.meta_rules` under disjoint offset IDs (`len >= 118`, `(0, 0, 0)` preserved intact). Stage 1 & Stage 6 explicitly test **`2-hop` and `3-hop` `is_a*` closure** (`robin -> bird -> animal -> living_thing`, `dog -> mammal -> animal -> living_thing`), which immediately fails if `(0, 0, 0)` is lost. |
| **Retention was partitioned storage & aggregate-only accuracy delta** | (1) **Genuine shared-weight + shared-entity continual learning in `DynamicViews3Core`:** Stages 2 (`CLUTRR`) and 3 (`StepGame`) update **BOTH** the shared bilinear basis `v.B` (`freeze_basis=False`, `||B_after - B_before||_2 > 0`) **AND** the actual shared L1 CSLB entity rows `v.E_table` with `OpenWorldTransitionStore` replay, compared against a **controlled no-replay interference ablation** proving real catastrophic forgetting without replay. (2) **Exact per-example prediction-identity retention** (`pred_match_rate == 1.0`, SHA-256 of per-item predictions) across all 6 deterministic modular evaluations. |
| **BabyAI EVOI created fresh `evoi`/`realizer`/`bridge`/`planner` & leaked `IDX_TO_OBJECT`** | `run_shared_babyai_evoi_suite` receives and executes through the retained agent's **ACTUAL** `core.evoi.evoi`, `realizer`, `bridge`, and `babyai_planner` (with `shared_gate1`), verified via Python `id()`. Observed cell types and user replies are decoded/encoded strictly via `AuditedParseSlateActionGrounder`'s learned `head_o1_type` weights (zero `IDX_TO_OBJECT`/`OBJECT_TO_IDX` in the agent's EVOI loop). Adds `ask_iff_multiple_candidates` baseline and reports egocentric `mean_egocentric_scan_steps` + net utility both excluding and including scan cost. |
| **Alchemy `explore_then_plan` was unmatched; Gate 1 used synthetic `expansions`; alt-reward kept `(1,1,1)`** | Adds **strictly matched-model ablations** (`matched_no_evoi_greedy`, `matched_fixed_k_explore`, `matched_no_gate1`) sharing the exact same displacement learner, ridge estimator, continual online learning, and exact Pareto/B&B DP planner. Feeds **real measured DP state-evaluation counts** (`solve_alchemy_trial_exact_counted`) into `Gate1SkillCompiler` and measures real DP states saved. Adds a **mixed-sign, asymmetric unseen reward shift** `RewardWeights((-1, 1, 2), offset=1, bonus=20)` alongside `(1, 1, 1), offset=2, bonus=30`. |
| **Memory accounting omitted `Skill.persistent_bytes()`, compiler candidates/indexes, and `inv_map`/`sig_to_val`** | `audited_memory_inventory()` uses exact `PD.DeclarativeSkillSpec.persistent_bytes()`, audits ALL retained structures (`inv_map`, `pt2rel`, `sig_to_val`, `potion_dval`, symbol tables), explicitly separates **persistent sufficient state** from **rebuildable indexes & candidate histories**, and cross-checks against an **actual uncompressed + gzip serialized deployment artifact** (losslessly packed contiguous arrays, both `< 5 MiB`) plus a full deserialization round-trip exact-prediction check. |
| **Dev-smoke compute passed manually via CLI** | Dev-smoke (`seed = 521`) runtime receipt is saved to git-tracked [phase-g-unified-v2-dev-runtime.json](../reports/phase-g-unified-v2-dev-runtime.json) and automatically loaded + SHA-256 verified by the confirmation runner. |

### Explicitly Calibrated Scientific Claims & Supplied Task-Family Priors

This system is a **compact, retained modular reasoning agent with a shared neural relational core (`DynamicViews3Core`), shared Horn meta-rule store (`core.meta_rules`), shared `ParseSlate` linguistic interface, shared heuristic EVOI controller (`core.evoi.evoi`), and shared utility-gated macro compiler (`PD.Gate1SkillCompiler`)** fitting inside `< 5 MiB` (uncompressed serialized deployment state) alongside a frozen `9.08 MB` `spacy-en-sm-syntax` peripheral (`MIT`, NER disabled, `0` word vectors).

We explicitly disclose the supplied task-family inductive assumptions (rather than claiming "zero priors from scratch"):
1. **L1 / `DynamicViews3Core`:** Bilinear multi-view factorization with `OpenWorldTransitionStore` replay; caregiver-taught reversible `eq` links.
2. **CLUTRR:** `ParseSlateRelationReader` trained with intermediate `proof_state` edge supervision and Kruskal tree reconstruction (MST), plus binary Horn composition induction.
3. **StepGame:** `GeneralAxisAlgebraCore` assumes a commutative `{-1, 0, +1}^d` sign-cone product algebra (`O(R^3)` worst-case identity verification, `O(R^2)` absorption-degree axis extraction; verified on `1D`/`2D`/`3D`); `SE(2)` pose-graph relaxation activates only on cyclic graphs.
4. **BabyAI:** MiniGrid's egocentric `7x7` observation geometry (`(3, 6)` carried slot, `(3, 5)` front cell, mod-4 compass, `(type, color, state)` channels), 4 action-template subgoal executors, egocentric half-plane location checks, and a bounded-length macro heuristic guard (`len(chain) <= manhattan`). Action/object/color/state integer IDs and affordance/unlock mechanics are genuinely induced via interventions (`0.000` delta under `PermutedGridEnvWrapper`).
5. **Official `SymbolicAlchemy`:** Executes DeepMind's untouched `dm_alchemy.symbolic_alchemy.SymbolicAlchemy` source (with a minimal pure-Python `dm_env` container shim); assumes additive state-independent displacements within empirical coordinate bounds and continuous stone-value observation; uses a **state-dependent heuristic information-value EVOI surrogate** (`0.95/0.05` likelihoods, pooled move-rate, heuristic risk/gain weights — NOT a calibrated Bayesian posterior over latent chemistry).

---

## 2. Theoretical & Measured Computation Reporting (`docs/computation-reporting.md`)

- **Complexity:**
  - `U1_v2`: $O(|D_{\text{CHILDES}}| \cdot L)$ single-pass UD parsing + $O(T_{\text{cons}} \cdot R_{\text{act}} \cdot N^2 \cdot d)$ open-world consolidation in `DynamicViews3Core`.
  - `U2_v2`: $O(R_{\text{cl}}^2 + E_{\text{tr}})$ Horn induction + $O(E_{\text{tr}} \cdot F)$ sparse perceptron training + $O(T_{\text{cons}} \cdot R_{\text{act}} \cdot N^2 \cdot d)$ shared-basis update.
  - `U3_v2`: $O(R^3)$ identity verification + $O(R^2)$ minimal-absorption-degree axis discovery + $O(T_{\text{cons}} \cdot R_{\text{act}} \cdot N^2 \cdot d)$ shared-basis update + no-replay clone ablation.
  - `U4_v2`: $O(K_{\text{disc}} \cdot S_{\text{disc}})$ affordance discovery + $O(E_{\text{tr}} \cdot F)$ `ParseSlate` grounding + bounded A\* with `Gate1` lookup ($O(|\text{skills}_{\text{sig}}|)$) + $O(V^3)$ Floyd-Warshall STN ($V \le 6$).
  - `U5_v2`: $O(\text{Pareto paths} + \text{B\&B states})$ per Alchemy trial (measured directly via `dp_states_evaluated`), with matched-model ablations on identical seeds.
  - **Storage:** `< 5,242,880 B` (`5 MiB`) verified BOTH by exhaustive structured inventory (persistent sufficient state + rebuildable indexes & candidate histories) AND by actual uncompressed `pickle` serialization of the complete deployment artifact. Frozen `spacy-en-sm-syntax` (`9,075,464 B`, `1,650,300` frozen params) and worker peak RSS are reported separately.

---

## 3. Pre-Committed Pass/Fail Bars (`5/5` Fresh Seeds `731–735`)

Global determinism bar: **`DET_UNIFIED_V2`: `bit_exact == True`** (repeating `seed = 731` bit-for-bit). Every track requires `5/5` across `731–735`.

| Track | Scope | Pre-Committed Bar (`5/5` fresh seeds `731–735`) |
|---|---|---|
| **`U1_v2`** | Real `27,701`-turn `CHILDES Eng-UK` + real `CSLB` norms + strictly held-out `DynamicViews3Core` + multi-hop `is_a*` | `childes_corpus_turns_total >= 27000`, `childes_extracted_turns >= 750`, `childes_gold_audit_f1 >= 0.90`, `l1_multihop_is_a_star_acc == 1.0`, `l1_multihop_symbolic_acc == 1.0`, `l1_caregiver_eq_diminutive_acc == 1.0`, `l1_eq_retraction_ok == True`, `l1_heldout_views3_auc >= 0.78` |
| **`U2_v2`** | CLUTRR (`100% ParseSlate` + non-destructive `core.meta_rules` + shared-weight `DynamicViews3Core` update) | `induced_horn_rules >= 100`, `core_meta_rules_total_after_clutrr >= 118`, `l1_is_a_rule_intact_after_clutrr == True`, `l1_multihop_is_a_star_after_clutrr == 1.0`, `graph_overall_acc >= 0.95`, `graph_unseen_k4_to_10_acc >= 0.95`, `raw_parseslate_overall_acc >= 0.60`, `parseslate_used_directly == True`, `shared_basis_B_l2_delta_l1_to_clutrr > 0.0`, `clutrr_heldout_views3_auc >= 0.85` |
| **`U3_v2`** | StepGame (`100% ParseSlate` + universal $d$-D sign-cone algebra + shared-weight `DynamicViews3Core` update) | `dim == 2`, `unique_points == 9`, `fit_accuracy >= 0.99`, `clean_overall_acc >= 0.90`, `noise_overall_acc >= 0.90`, `se2_loop_closure_contracted == True`, `universal_1d_3d_axis_discovery_ok == True`, `parseslate_used_directly == True`, `shared_basis_B_l2_delta_clutrr_to_stepgame > 0.0`, `stepgame_heldout_views3_auc >= 0.85` |
| **`U4_v2`** | BabyAI + truly shared-instance EVOI + learned grounder lexicon + shared `Gate1` | `discovered_direct_transforms >= 1`, `discovered_conditional_transforms >= 1`, `permuted_id_solve_delta <= 0.05`, `parse_en_exact_full_rate >= 0.90`, `raw_english_solve_rate >= 0.85`, `raw_vs_ast_gap <= 0.08`, `stn_gain_vs_no_order >= 0.35`, `shared_gate1_babyai_promoted >= 3`, `shared_gate1_babyai_hits >= 5`, `gate1_expansions_saved > 0`, `shared_instance_ids_verified == True`, `zero_idx_to_object_in_agent_evoi == True`, `evoi_ask_rate_on_ambiguous == 1.0`, `evoi_ask_rate_on_unambiguous == 0.0`, `evoi_solved_ambiguous_rate >= 0.90`, `evoi_net_gain_vs_always_ask > 0.0`, `evoi_net_delta_vs_ask_iff_multiple >= -0.001`, `evoi_choice_round_trip_acc == 1.0`, `evoi_choice_corruption_reject_rate == 1.0`, `len(distinct_verbs_asked) >= 2` |
| **`U5_v2`** | Official untouched `SymbolicAlchemy` + matched-model ablations + measured DP states + mixed-sign unseen rewards | `agent_vs_exact_oracle_ratio >= 0.78`, `gain_vs_matched_no_evoi_greedy >= 15.0`, `gain_vs_random_bot >= 60.0`, `alt_offset_bonus_vs_oracle_ratio >= 0.70`, `alt_mixed_sign_coeffs_vs_oracle_ratio >= 0.70`, `discovered_potions_mean >= 5.0`, `evoi_probe_decisions_mean > 0.0`, `evoi_act_decisions_mean > 0.0`, `shared_gate1_alchemy_promoted_total >= 10`, `gate1_dp_states_saved_vs_no_gate1 >= 0` |
| **`U6_v2`** | Prediction-level retention + shared-weight continual learning + audited memory & serialized round-trip | `single_retained_core_instance == True`, `core_meta_rules_preserved_l1_is_a == True`, `core_meta_rules_total_final >= 118`, ALL 6 per-example `pred_match_rate == 1.0`, `shared_basis_B_total_l2_delta > 0.0`, `l1_heldout_views3_auc_after_all >= 0.75`, `l1_heldout_views3_forgetting_with_replay <= 0.06`, `clutrr_heldout_views3_auc_after_all >= 0.80`, `noreplay_ablation_forgetting_exceeds_replay == True`, `under_5mb_structured_and_serialized == True`, `serialization_roundtrip_all_exact == True`, all Rule #0 / peripheral invariants (`clear`, `weights_verified`, `ner_disabled`, `[0, 0]`, `0` stored vectors, `0` realizer neural params) |

---

## 4. Results (`PENDING — Executed on Clean Committed Revision Only`)

*To be populated strictly after executing fresh confirmation seeds `731–735` from the clean pre-run frozen commit (`git.dirty == false`).*
