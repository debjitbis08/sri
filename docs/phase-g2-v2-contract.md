# Confirmation Contract — Step G.2-v2: Audit Remediation (Scope A + B) — Rule-Free `ParseSlate` BabyAI & Official DeepMind `SymbolicAlchemy`

**Status:** Frozen pre-run contract, 2026-12-01 (dev smoke `seed = 520` verified; fresh confirmation seeds `721–725` pending clean-tree execution).  
**Fresh seeds:** `721, 722, 723, 724, 725` (5 strictly unused seeds, disjoint from dev smoke `520`, Phases A–F `546–705`, Step L1 `706–710`, Step G.1 `711–715`, and historical Step G.2 `716–720`). Zero hyperparameter, architecture, or threshold changes permitted after running `721–725`.  
**Historical artifacts:** Frozen historical contracts and reports (`706–720`) remain strictly untouched per repository policy.

**Scope (Remediation of Scope A + B from both Phase G independent audits):**
1. **True `ParseSlate`-Driven BabyAI Grounding + Complete Parsing Metric (`G2v2a`):**
   - Routes 100% of instruction parsing through `ReadingSense v1` (`spacy-en-sm-syntax`, `MIT`, `clear`, `ner` disabled, `vocab.vectors.shape == [0, 0]`, `0` vectors stored in plastic state) -> `ParseSlate` (`frames`, `mentions`, `discourse_edges`), eliminating raw spaCy token-splitting hacks (`next to`, determiner lists, relative-location stripping).
   - Learns **all 6 subgoal fields** including egocentric `loc_hint` (`front`/`behind`/`left`/`right`) strictly from single-clause exposure using opaque `uint64` hashes and `float32` weights (`0` English strings stored).
   - Fixes the parsing signature metric (`plan_exact_signature`) to verify **all 6 subgoal fields (`loc_hint` included) AND `precedence_edges`**.
   - Extracts temporal precedence from `ParseSlate.discourse_edges`, comparing `PE.STNLoopClosureSlate.solve_stn` against a **Kahn topological-sort baseline** and `no-order`, plus an explicit **cyclic-inconsistency detection** check.
2. **Zero Hardcoded MiniGrid Mechanics + Real `Gate1SkillCompiler` (`G2v2a`):**
   - `GridAffordanceLearner` empirically induces motor actions (`left`, `right`, `forward`), passable `(type, state)` pairs, `pickup`/`drop` actions, unconditional state transforms, and conditional matching-attribute tool preconditions purely from live egocentric `(obs, a, obs')` transitions (discovery step count explicitly reported).
   - Verified by an **opaque ID-permutation control** (`PermutedGridEnvWrapper`), which applies a random bijection to all action IDs, object-type IDs, color IDs, and state IDs and requires matched solve performance (`permuted_id_solve_delta <= 0.05`).
   - Replaces G2 v1's mock 5-key skill counter dict (`320 B`) with real **`PD.Gate1SkillCompiler(mode="utility_gated")`** and measures genuine A\* search expansion reduction (`use_macros=True` vs. `use_macros=False`).
3. **Honest Egocentric `C1` EVOI Clarification Suite (`G2v2b`):**
   - Strictly egocentric room exploration via `egocentric_scan_room` (**zero `env.unwrapped.grid` peeking**).
   - Evaluates **both** `16` ambiguous rooms (`m >= 2` matching object kinds seen in working memory) AND `16` unambiguous negative-control rooms (`m == 1`), proving `PC.EVOIController` asks on ambiguous rooms (`1.0`) and acts directly on unambiguous rooms (`0.0`), beating both `random_guess` and `always_ask` on net utility.
   - Uses a general UD `or`-coordination fix in `ReadingSense v1` + `LanguageRealizerV1` so questions carry the **actual grounded action verb** (`go_to`, `pick_up`, not hardcoded `"open"`), with zero AST `action_id` substitution and `1.000` round-trip & option+verb corruption rejection.
4. **Official Untouched DeepMind `SymbolicAlchemy` + Rule-Free Causal Discovery + Exact Optimal Oracle (`G2v2c`):**
   - Runs DeepMind's exact untouched `dm_alchemy.symbolic_alchemy.SymbolicAlchemy` (`max_steps_per_trial = 20`, official `symbolic_obs` float32 vector, explicit cauldron deposits, differential parity verified against `get_symbolic_alchemy_level`).
   - `RuleFreeAlchemyAgent` removes **all** hardcoded Alchemy laws (zero cube-face `dot(vu, dp) < -0.5` rule, zero `{+2, 1 -> 15}` reward formula, zero `>= 15` stopping threshold, zero fixed `[0.5, 0.5]` EVOI constants). Instead uses empirical transitions + translation-invariant displacement generalization within observed feature bounds + empirical ridge-regression value estimation + state-dependent posterior `PC.EVOIController` + real `PD.Gate1SkillCompiler` + joint-allocation planning.
   - Verified on an **unseen non-standard reward function** (`RewardWeights((1,1,1), offset=2, bonus=30)`) with zero code changes.
   - Compared against a **mathematically proven exact optimal joint-allocation oracle** (not a greedy depth-4 heuristic), a competent **`explore_then_plan`** baseline, `no_evoi_passive`, and an official-style **`random_bot`** (~`145` rew/ep, matching Wang et al. 2021 Table 1).
5. **Transparent Active-Only Resource & Computation Accounting (`G2v2d`):**
   - Explicitly labeled as **`standalone_task_modules_sharing_parseslate_stn_evoi_gate1_primitives`** (Scope C single-retained-`UnifiedCoreV0` integration across L1+G1+G2 is explicitly deferred, NOT faked by counting an idle `1.57 MB` `UnifiedCoreV0`).
   - Reports active plastic state bytes, `9.08 MB` frozen peripheral disk footprint, worker peak RSS (`MiB`), dev-smoke selection cost (`seed = 520`), and clean `git.dirty == false` confirmation receipts.

**Code:** [experiments/phase_g2_v2_envs.py](../experiments/phase_g2_v2_envs.py), [experiments/phase_g2_v2_core.py](../experiments/phase_g2_v2_core.py), [experiments/phase_g2_v2_contract.py](../experiments/phase_g2_v2_contract.py), [tests/test_phase_g2_v2.py](../tests/test_phase_g2_v2.py).

---

## 1. Prior Work & Mandatory Controls

Full primary-source citations, audit findings, and comparison limits are recorded in [prior work §Step G.2-v2](prior-work.md) and [independent Phase G evidence review](phase-g-independent-review.md):
- **BabyAI** (Chevalier-Boisvert et al., ICLR 2019, `arXiv:1810.08272`; `minigrid==3.2.0`, Apache-2.0): original platform supplies a heuristic teacher bot; our goal here is not beating a full-observability bot, but demonstrating zero hardcoded MiniGrid constants (via bijective ID permutation), full `ParseSlate` grounding including `loc_hint`, and real `Gate1SkillCompiler` expansion savings under strict `7×7` partial observability.
- **Alchemy** (Wang et al., NeurIPS 2021, `arXiv:2102.02926`; `google-deepmind/dm_alchemy`, Apache-2.0): Table 1 context reports Oracle `288.5`, symbolic Ideal Observer `284.4` (with supplied task prior), and Random heuristic `145.7` over 1,000 episodes. Our agent operates on the official `SymbolicAlchemy` environment **without** the supplied cube-reward task prior, verified on unseen alternate reward weights.
- **STN vs. Topological Sort** (Dechter, Meiri & Pearl 1991; Kahn 1962): on consistent acyclic `AfterInstr` DAGs, Kahn's topological sort and Floyd-Warshall STN yield identical orderings (reported explicitly); STN additionally handles metric/cycle consistency checks.
- **Utility-Gated Macro Compilation** (Minton 1988; `PD.Gate1SkillCompiler`): evaluated directly against `use_macros=False` on actual A\* search expansions saved.

---

## 2. Frozen Design, Complexity & Separated Resource Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** All 5 confirmation workers (`721–725`) and the bit-exact determinism replay (`seed = 721`) run CPU-only with `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside `ProcessPoolExecutor(max_workers=5)`.
- **Dev-smoke selection/tuning cost (measured on `seed = 520` before freeze, committed in `reports/phase-g2-v2-smoke-runtime.json`):** `80.15 s` wall (`80.09 s` aggregate CPU including `40.80 s` determinism replay, `400.17 MiB` peak RSS).
- **Per-seed confirmation workload:**
  - `BabyAI`: `18` unsupervised interventional discovery episodes/world (`~700–800` steps) × 2 worlds (identity & permuted) + `450` single-clause grounding episodes (`5` levels × `90`) $\to$ `140` live evaluation episodes (`7` levels × `20`, run across `AST`, `Raw English`, `No-Macros`, `Bijective Nonce`, `Greedy 1-step`) + `30` live permuted-ID invariance episodes + `15` live `AfterInstr` episodes (`STN`, `Toposort`, `No-Order`) + `32` live EVOI episodes (`16` ambiguous + `16` unambiguous).
  - `Alchemy`: `40` official `SymbolicAlchemy` episodes (`400` trials/seed, `2,000` trials across `721–725`) across `5` arms (`Exact Optimal Oracle`, `Rule-Free Agent`, `Explore-Then-Plan`, `No-EVOI Passive`, `Random Bot`) + `12` unseen alternate-reward episodes (`offset=2, bonus=30`).
- **Separated peripheral vs. active plastic vs. process memory (measured on dev smoke `seed = 520`):**
  - **Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `vectors_shape = [0, 0]`):** `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) active disk, `0` vectors stored in plastic state.
  - **Stage 1 `LanguageRealizerV1`:** `0` neural params, `96 B` `CoreLanguageBridge`.
  - **Active plastic task modules (`idle UnifiedCoreV0 excluded`, `< 1 MB` cap):**
    - `ParseSlateActionGrounder` (`uint64` hashes + `float32` weights + hashed role counts, `0` English strings): `~18.2 KB`;
    - `InducedGridMechanics` + `PD.Gate1SkillCompiler` declarative skills: `~1.36 KB`;
    - `RuleFreeAlchemyAgent` max per-episode causal memory + `PD.Gate1SkillCompiler` skills: `~1.45 KB`;
    - **Total active plastic state:** **`~21.1 KB`** (`21,072 B` on `seed = 520`).
  - **Worker peak process RSS (Python + PyTorch + spaCy + MiniGrid runtime):** `~400 MiB` (reported separately in `-runtime.json`; never conflated with persistent plastic payload).
- **Complexity orders:**
  - `ParseSlateActionGrounder` + `STN`: $O(T)$ UD parsing + $O(M^3)$ Floyd-Warshall ($M \le 8$ clauses);
  - `GridAffordanceLearner`: $O(N_{\text{disc}} \cdot S_{\text{max}})$ active frontier probing;
  - `RuleFreeGridPlanner`: $O(E_{\text{exp}} \log E_{\text{exp}})$ A\* ($E_{\text{exp}} \le 5000$) over $4WH$ states with $O(1)$ `Gate1SkillCompiler` indexed lookup;
  - `RuleFreeAlchemyAgent` + `solve_alchemy_trial_exact_optimal`: $O(N_{\text{obs}} d^2 + d^3)$ ridge fit ($d=3$), $O(8 \cdot 6)$ simple-path Pareto enumeration + exact branch-and-bound over `3` stones (`< 1 ms/trial`), $O(|A|\cdot|H|\cdot|O|)$ `EVOIController`.
- **Separate byte-exact reports:** `reports/phase-g2-v2-contract.json.gz` and `reports/phase-g2-v2-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts, Fresh Seeds `721–725`)

All tracks require global determinism bar **`DET_G2V2`: `bit_exact == True`** (repeating `seed = 721` bit-for-bit). Every track is evaluated strictly `5/5` across `721–725`.

| Track | Scope | Pre-Committed Bar (`5/5` fresh seeds `721–725`) |
|---|---|---|
| **`G2v2a`** | Rule-free BabyAI (`ParseSlate` + complete `loc_hint`/precedence metric + `GridAffordanceLearner` + permuted-ID invariance + real `Gate1SkillCompiler` + `STN` vs. `Toposort`) | `discovered_direct_transforms >= 1`, `discovered_conditional_transforms >= 1`, `permuted_discovered_direct_transforms >= 1`, `permuted_discovered_conditional_transforms >= 1`, `permuted_id_solve_delta <= 0.05`, `parse_en_exact_full_rate >= 0.90`, `parse_nonce_exact_full_rate >= 0.85`, `raw_english_solve_rate >= 0.85`, `nonce_lexicon_solve_rate >= 0.80`, `raw_vs_ast_gap <= 0.08`, `raw_vs_nonce_delta <= 0.08`, `gain_vs_greedy_1step >= 0.35`, `after_stn_consistent_rate == 1.0`, `after_stn_solve_rate >= 0.85`, `stn_gain_vs_no_order >= 0.35`, `stn_cycle_detected == True`, `gate1_promoted_skills >= 10`, `gate1_macro_hits >= 20`, `gate1_expansions_saved > 0`, `parseslate_used_directly == True`, `zero_english_strings_in_grounder == True`, `strictly_egocentric_partial_obs == True` |
| **`G2v2b`** | Honest egocentric `C1` EVOI clarification (`16` ambiguous + `16` unambiguous negative controls, zero grid peeking, real grounded verbs) | `n_ambiguous_episodes == 16`, `n_unambiguous_episodes == 16`, `evoi_ask_rate_on_ambiguous == 1.0`, `evoi_ask_rate_on_unambiguous == 0.0`, `evoi_solved_ambiguous_rate >= 0.90`, `evoi_solved_unambiguous_rate >= 0.90`, `evoi_gain_vs_random_guess_ambig >= 0.25`, `evoi_net_gain_vs_always_ask > 0.0`, `evoi_choice_round_trip_acc == 1.0`, `evoi_choice_corruption_reject_rate == 1.0`, `len(distinct_verbs_asked) >= 2`, `strictly_egocentric_ambiguity_detection == True` |
| **`G2v2c`** | Official untouched `dm_alchemy.symbolic_alchemy.SymbolicAlchemy` (`40` eps × `10` trials/seed + `12` unseen alt-reward eps) vs. exact optimal oracle & competent baselines | `official_symbolic_alchemy_parity_ok == True`, `agent_vs_exact_oracle_ratio >= 0.78`, `gain_vs_explore_then_plan >= 40.0`, `gain_vs_passive_no_evoi >= 120.0`, `gain_vs_random_bot >= 60.0`, `alt_reward_agent_vs_oracle_ratio >= 0.70`, `discovered_potions_mean >= 5.0`, `evoi_probe_decisions_mean > 0.0`, `evoi_act_decisions_mean > 0.0`, `gate1_promoted_skills_mean >= 0.5`, `gate1_macro_hits_mean >= 0.25`, `max_episode_plastic_bytes <= 8192` |
| **`G2v2d`** | Transparent active-only plastic footprint (idle `UnifiedCoreV0` excluded), peripheral governance, & realizer faithfulness | `licence_status == "clear"`, `weights_verified == True`, `ner_disabled == True`, `vectors_shape == [0, 0]`, `stored_vectors_in_core == 0`, `idle_unified_core_excluded == True`, `under_active_plastic_budget == True`, `evoi_choice_round_trip_acc == 1.0`, `evoi_choice_corruption_reject_rate == 1.0`, `realizer_neural_params == 0` |

---

## 4. Results (Pending Clean-Tree Confirmation Execution on Fresh Seeds `721–725`)

*To be populated strictly after committing a clean working tree (`git.dirty == false`) and executing `experiments/phase_g2_v2_contract.py --mode confirm --workers 5 --dev-smoke-wall-s 80.1525 --dev-smoke-cpu-s 80.0878`.*
