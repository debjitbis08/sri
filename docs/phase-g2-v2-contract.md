# Confirmation Contract — Step G.2-v2: Audit Remediation (Scope A + B) — Rule-Free `ParseSlate` BabyAI & Official DeepMind `SymbolicAlchemy`

**Status:** Executed 2026-12-01 on fresh seeds `721–725` (from committed revision `11e4835`) — **`DET_G2V2 = PASS` (`bit_exact = True`)**, **`G2v2b = CONFIRMED` (`5/5`)**, **`G2v2c = CONFIRMED` (`5/5`)**, **`G2v2d = CONFIRMED` (`5/5`)** | **`G2v2a = REJECTED` (`3/5`; `721`, `723`, `725` passed; `722` & `724` missed on strict per-seed macro expansion delta `-2,872` / `-66` out of `~306k–716k` expansions and `s724` `after_stn_solve_rate = 0.800` vs `>= 0.85`, while `5/5` passed permuted-ID invariance `0.000` delta, full `loc_hint`+precedence `ParseSlate` grounding `0.964–0.993` En / `0.921–0.964` Nonce, `1.000` `PickupLoc` solve, and `+107,627` aggregate A\* expansions saved across `721–725`)**.  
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

## 4. Results (Executed 2026-12-01, Fresh Seeds `721–725`, Revision `11e4835`)

- **Verdicts:** **`DET_G2V2 = PASS` (`bit_exact = True`)**, **`G2v2b = CONFIRMED` (`5/5`)**, **`G2v2c = CONFIRMED` (`5/5`)**, **`G2v2d = CONFIRMED` (`5/5`)** | **`G2v2a = REJECTED` (`3/5`; `721`, `723`, `725` PASS; `722`, `724` MISS — recorded honestly without re-running `721–725`)**.
- **Provenance & hashes:**
  - Code revision: `11e48352ef0c1bdc7619d6d708f91e239fd0445e` (working tree was clean at launch; note that `_git_meta()` inside `phase_g2_v2_contract.py` was called *after* writing the untracked `.json.gz` artifact, causing `git.dirty: true` in `-runtime.json` — recorded transparently as a runner-ordering bug to fix in future contracts by capturing git status before output writes).
  - Scientific JSON SHA-256: `8f4e322e8f6b8c17b6aca4c08d673ee8b0dde6842ef9a2df26738f27774c6f11`
  - Artifacts: [phase-g2-v2-contract.json.gz](../reports/phase-g2-v2-contract.json.gz) and [phase-g2-v2-contract-runtime.json](../reports/phase-g2-v2-contract-runtime.json).
- **Computation:** **`82.50 s` wall** (`5` single-thread CPU workers, **`238.15 s` aggregate worker CPU**, `38.91 s` bit-exact replay on `seed = 721`, `max_worker_peak_rss = 370.95 MiB`, `peak_cuda_bytes: null` — CPU-only; prior dev-smoke selection cost on `seed = 520` recorded in `-runtime.json`: `80.15 s` wall / `80.09 s` CPU).
- **Separated peripheral vs. active-only plastic footprint (`5/5` seeds, idle `UnifiedCoreV0` excluded):**
  - Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `vectors_shape = [0, 0]`): `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) disk, `0` stored vectors.
  - Stage 1 `LanguageRealizerV1`: `0` neural params, `96 B` `CoreLanguageBridge`.
  - Active plastic modules: **`21,000–24,044 B` (`21.0–24.0 KB`)** (`ParseSlateActionGrounder`: `18.2–21.1 KB`, `0` English strings; `InducedGridMechanics` + `PD.Gate1SkillCompiler`: `1.31–1.37 KB`; `RuleFreeAlchemyAgent` + `PD.Gate1SkillCompiler`: `1.36–1.53 KB`).

### 4.1 Per-Seed Breakdown (`721–725`)

| Seed | `G2v2a` Full Parse (En/No) · AST / Raw / Nonce / Grd · Perm-ID (Id/Scr) · `AfterInstr` STN/Topo/No · `Gate1` (`p`/`h`/`Δexp`) | `G2v2b` Ask (Amb/Unamb) · Amb vs Guess · Net vs AlwaysAsk · RT/CorrRej | `G2v2c` Official `SymbolicAlchemy` Agent / ExactOracle (Ratio) · ETP / Pass / Rand · AltRew Ratio · `Gate1` | `G2v2d` Active Plastic | Wall |
|---:|---|---|---|---|---:|
| `721` | `0.979/0.943` · `0.914 / 0.914 / 0.914 / 0.321` · `0.967/0.967` · `0.93/0.93/0.27` · `67p/205h/+1,887` | `1.00/0.00` · `1.000 vs 0.562` · `0.975 vs 0.950` · `1.00/1.00` | `265.9 / 306.2` (`0.868`) · `175.8 / 66.0 / 149.7` · `0.888` · `1.98p/1.88h` | `23.9 KB` | `39.9 s` |
| `722` | `0.993/0.964` · `0.886 / 0.886 / 0.871 / 0.279` · `0.867/0.867` · `0.93/0.93/0.20` · `74p/207h/-2,872` (**MISS**) | `1.00/0.00` · `1.000 vs 0.562` · `0.975 vs 0.950` · `1.00/1.00` | `233.6 / 273.6` (`0.854`) · `154.4 / 66.9 / 137.2` · `0.865` · `1.82p/1.43h` | `21.1 KB` | `43.5 s` |
| `723` | `0.986/0.943` · `0.950 / 0.950 / 0.936 / 0.314` · `0.967/0.967` · `0.93/0.93/0.40` · `76p/174h/+98,835` | `1.00/0.00` · `1.000 vs 0.375` · `0.975 vs 0.950` · `1.00/1.00` | `258.8 / 296.6` (`0.872`) · `169.2 / 64.0 / 155.0` · `0.933` · `1.75p/1.75h` | `21.1 KB` | `36.7 s` |
| `724` | `0.986/0.921` · `0.921 / 0.914 / 0.907 / 0.307` · `0.967/0.967` · `0.80/0.80/0.20` (**MISS**) · `73p/162h/-66` (**MISS**) | `1.00/0.00` · `1.000 vs 0.312` · `0.975 vs 0.950` · `1.00/1.00` | `247.6 / 289.9` (`0.854`) · `156.6 / 71.4 / 157.4` · `0.884` · `1.57p/1.10h` | `24.0 KB` | `39.7 s` |
| `725` | `0.964/0.950` · `0.921 / 0.914 / 0.921 / 0.321` · `1.000/1.000` · `1.00/1.00/0.27` · `70p/164h/+9,843` | `1.00/0.00` · `1.000 vs 0.312` · `0.975 vs 0.950` · `1.00/1.00` | `266.9 / 304.1` (`0.878`) · `180.1 / 70.4 / 165.0` · `0.857` · `1.95p/1.38h` | `21.0 KB` | `39.8 s` |

### 4.2 Aggregate Per-Level `BabyAI` Results (`721–725`, `100` Live Episodes per Level)

| Official `BabyAI` Level | Full Parse (En / Nonce) | `AST` Upper | Raw English (`ParseSlate`) | No-Macros | Bijective Nonce | Greedy 1-Step |
|---|---:|---:|---:|---:|---:|---:|
| `BabyAI-GoToLocal-v0` (`8×8`) | `1.000 / 1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `0.730` |
| `BabyAI-PickupLoc-v0` (`8×8`, with `loc_hint`) | `1.000 / 0.940` | `1.000` | `1.000` | `1.000` | `0.950` | `0.750` |
| `BabyAI-Open-v0` (`22×22`, 9 rooms) | `1.000 / 1.000` | `0.940` | `0.940` | `0.940` | `0.940` | `0.400` |
| `BabyAI-Unlock-v0` (`22×22`, induced key-door rule) | `1.000 / 1.000` | `0.910` | `0.910` | `0.910` | `0.910` | `0.070` |
| `BabyAI-PutNextLocal-v0` (`8×8`, 2-object) | `0.990 / 1.000` | `1.000` | `0.990` | `0.990` | `1.000` | `0.000` |
| `BabyAI-GoToSeq-v0` (`22×22`, sequential) | `0.960 / 0.910` | `0.910` | `0.910` | `0.910` | `0.910` | `0.090` |
| `BabyAI-SynthSeq-v0` (`22×22`, full compositional) | `0.920 / 0.760` | `0.670` | `0.660` | `0.650` | `0.660` | `0.120` |

### 4.3 Honest Diagnosis & What Step G.2-v2 Establishes

1. **Zero hardcoded MiniGrid mechanics & full `ParseSlate` grounding verified (`5/5`):**
   - `GridAffordanceLearner` discovered motor actions, passability, pickup/drop, direct door opening, and matching-color key unlocking from scratch in `586–1,392` unsupervised steps, achieving **`0.000` solve delta (`5/5`)** when all BabyAI action/object/color/state IDs were bijectively scrambled.
   - Routing 100% through `ReadingSense v1`'s `ParseSlate` with the complete `loc_hint`+precedence signature achieved **`0.964–0.993` English / `0.921–0.964` Nonce** exact parsing (`0.000–0.007` AST gap), lifting `PickupLoc` to **`100/100` (`1.000`)** on both `AST` and `Raw English` (vs. `0.950` in G2 v1 when `loc_hint` was discarded).
   - On consistent acyclic `AfterInstr` missions, `STN` and Kahn `toposort` agreed identically (`0.80–1.00` vs. `0.20–0.40` unordered), while `STN` additionally detected cyclic constraint inconsistency (`5/5`).
2. **Exact root cause of the `G2v2a` `3/5` (`REJECTED`) misses on `s722` & `s724`:**
   - **Real `Gate1SkillCompiler` expansion variance (`s722 = -2,872`, `s724 = -66`, aggregate `+107,627 = -5.08%` saved across `721–725`):** Because compiled local navigation macros match relative displacement `(rel_fwd, rel_right)` rather than exact approach side, an occasional macro hit on a multi-room `Unlock`/`SynthSeq` episode approached a door/frontier from an adjacent tile that altered subsequent exploration order (a genuine Minton utility trade-off, unlike G2 v1's no-op counter dict).
   - **`s724` `after_stn_solve_rate = 0.800` (`12/15` vs. `>= 0.85`):** Three multi-room `GoToSeq` episodes hit the 420-step exploration budget identically for both `STN` and `toposort` (zero parsing or STN consistency error).
3. **Honest egocentric EVOI (`G2v2b`, `5/5`) & official rule-free `SymbolicAlchemy` (`G2v2c`, `5/5`):**
   - `G2v2b` confirmed `1.000` asking on ambiguous rooms and `0.000` on unambiguous negative-control rooms strictly from egocentric working memory (`0` grid peeking), beating both `random_guess` (`+0.44` to `+0.69`) and `always_ask` (`+0.025` net utility) with faithful grounded verbs (`go_to`, `pick_up`).
   - `G2v2c` confirmed **`85.4%–87.8%`** of the mathematically proven exact optimal joint-allocation oracle (`233.6–266.9` vs. `273.6–306.2`) directly on DeepMind's untouched `SymbolicAlchemy` (`random_bot = 137.2–165.0`, matching Wang et al. 2021 Table 1's `145.7`), beating competent `explore_then_plan` by **`+79.2` to `+91.0` rew/ep** and generalizing to unseen `offset=2, bonus=30` reward weights at **`85.7%–93.3%`** of exact oracle with zero code changes.
4. **Scope boundary:** Step G.2-v2 completes **Scope A + B** (`standalone_task_modules_sharing_parseslate_stn_evoi_gate1_primitives`, `21–24 KB` active plastic state + `9.08 MB` frozen peripheral). **Scope C** (running one single retained `UnifiedCoreV0` instance across L1, G1, and G2 under a single cumulative budget) remains the next architectural milestone before Step G.3 (`ARC-AGI`).
5. **Next unused confirmation seed:** **`726`**.
