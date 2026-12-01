# Confirmation Contract — Step G.2: Language-Guided Interactive Agency (`BabyAI`) & Latent-Chemistry Tool Discovery (`Alchemy`)

**Status:** Executed 2026-12-01 on fresh seeds `716–720` — **CLEAN SWEEP (`5/5` on all 4 tracks + `DET_G2 = PASS`)**: **`DET_G2 = PASS` (`bit_exact = True`)**, **`G2a = CONFIRMED` (`5/5`, `700/700 = 1.000` exact English & Nonce parsing, `0.929–0.979` live solve across 7 official BabyAI levels with `0.000` `AST` gap and `0.000` nonce delta, `1.000` vs. `0.133–0.400` `AfterInstr` STN temporal gain, `0` English strings in `12.6 KB` grounder)**, **`G2b = CONFIRMED` (`5/5`, `0.900–1.000` EVOI ambiguity solve vs. `0.400–0.600` random guess, `1.000` closed-loop `EVOI_CHOICE` round-trip & corruption rejection)**, **`G2c = CONFIRMED` (`5/5`, `239.0–263.1` vs. `272.2–294.9` oracle = `83.6%–89.5%` on `2,000` official DeepMind `dm_alchemy` trials, `+177–193` over passive no-EVOI, `+128–148` over greedy 1-step, `+190–205` over random, `< 1.6 KB` causal memory)**, and **`G2d = CONFIRMED` (`5/5`, `1.59 MB < 5 MB` integrated plastic core + peripheral governance + `0` realizer neural params)**.  
**Fresh seeds:** `716, 717, 718, 719, 720` (5 strictly unused seeds, disjoint from dev smoke `520`, Phases A–E `546–655`, Phase F `656–705`, Step L1 `706–710`, and Step G.1 `711–715`). Zero hyperparameter, architecture, or threshold changes permitted after running `716–720`.  
**Scope:** Executes **Step G.2** of [language sense & generation plan](language-sense-and-generation-plan.md#5-recommended-execution-order-seeds-706-dev-smoke-on-520) under **strict Rule #0 & zero hardcoded domain rules**:
1. **Official `BabyAI` (`minigrid==3.2.0`, Apache-2.0) — Zero Hardcoded Color/Object/Action Rules + Strictly Egocentric Partial Observability:**
   - Frozen `ReadingSense v1` (`spacy-en-sm-syntax`, `MIT`, `clear`, `ner` disabled, `vocab.vectors.shape == [0, 0]`, `0` stored vectors in core) segments multi-clause BabyAI instructions (`after`/`before`/`then`/`and`) and feeds temporal precedence constraints directly into **`PE.STNLoopClosureSlate.solve_stn`** (`E1c` Floyd-Warshall STN).
   - `BabyAIParseSlateGrounder` (`~12.6 KB`, opaque `uint64` blake2b hashes + `float32` weights, **zero English strings stored in plastic state**) trains strictly on single-clause exposure (`5` basic levels) and generalizes zero-shot to **`7` official BabyAI curriculum levels** including multi-room `Open`, `Unlock`, `PutNextLocal`, `GoToSeq`, and `SynthSeq`.
   - `BabyAIIterativePlannerAgent` operates strictly under **`7×7` egocentric partial observability** (`obs['image']` and `obs['direction']`, zero access to `env.unwrapped.grid` or `agent_pos`), running `IDA*-TT`/A\* search over `(x, y, dir)` states with frontier exploration, automatic matching-key acquisition for locked doors, and `Gate 1` compiled macro-skills (`nav_to_adjacent`, `explore_frontier`, `unlock_and_open_door`, `pickup_object`, `put_next_to`).
2. **`C1` EVOI Clarifying Questions on Live Ambiguous `BabyAI` Rooms:**
   - `PC.EVOIController` computes exact Value of Information (`ask` vs. `act`) when an underspecified instruction matches $\ge 2$ visible objects in a live `BabyAI` room, emitting a closed-loop-verified `EVOI_CHOICE` clarifying question via `LanguageRealizerV1` (`0` neural params, verified by `ReadingSense(write(q)) == q`), parsing the natural-language answer via `ReadingSense v1`, and solving the live room — compared against `no_evoi_random_guess_baseline`.
3. **Official DeepMind `Alchemy` (`dm_alchemy`, Apache-2.0) — Active Causal Discovery, EVOI & Tool Use:**
   - Uses DeepMind's exact official `dm_alchemy.types.{stones_and_potions, graphs}` randomized chemistry distribution (`48` `PotionMap`s, `8` `StoneMap`s, `4` rotations, all `109` official bottleneck topologies, `RewardWeights(1,1,1, offset=0, bonus=12)` yielding `{-3, -1, +1, +15}`, `10` trials/episode, `3` stones + `12` potions/trial).
   - `AlchemyCausalAgent` (`< 2 KB` per-episode plastic causal memory, zero hardcoded chemistry tables) induces 3D perceived potion displacement vectors strictly from live interventional dips (`A1/B1`), triggers active probing via **`PC.EVOIController`** over remaining trials (`C1`), plans multi-potion shortest paths around discovered bottlenecks, and caches verified `+15` recipes in `Gate 1` macros for Trials 2–10 — compared against `oracle_known_chemistry`, `no_evoi_passive`, `greedy_1step`, and `random`.

**Code:** [experiments/phase_g2_envs.py](../experiments/phase_g2_envs.py), [experiments/phase_g2_core.py](../experiments/phase_g2_core.py), [experiments/phase_g2_contract.py](../experiments/phase_g2_contract.py), [tests/test_phase_g2.py](../tests/test_phase_g2.py).

---

## 1. Prior Work & Mandatory Controls

Full primary-source citations, arXiv IDs, licences, established classical counterparts (`STN`, `IDA*-TT`, `EVOI`, `Options`), and known failure modes are recorded in [prior work §Step G.2](prior-work.md). Summary:
- **BabyAI** (Chevalier-Boisvert et al., ICLR 2019, `arXiv:1810.08272`; `Farama-Foundation/Minigrid`, Apache-2.0).
- **Alchemy** (Wang et al., NeurIPS 2021, `arXiv:2102.02926`; `google-deepmind/dm_alchemy`, Apache-2.0).
- **Mandatory controls & cheaper baselines run on every seed:**
  - `AST-BabyAI` pre-parsed symbolic upper bound (`env.unwrapped.instrs` directly into planner, isolating reading vs. planning errors via `raw_vs_ast_gap`);
  - Bijective `BabyAI` **nonce-vocabulary randomization** (replacing all 6 colors, 4 object kinds, and 4 action verbs with unseen nonce words across both grounding exposure and 7-level multi-room evaluation, measuring `raw_vs_nonce_delta`);
  - `after_no_stn_solve_rate` ablation (executing `AfterInstr` multi-room missions left-to-right without `PE.STNLoopClosureSlate`);
  - `greedy_1step_solve_rate` baseline (no `IDA*-TT` search, frontier exploration, or unlocking);
  - `no_evoi_random_guess_rate` baseline on live ambiguous `BabyAI` rooms + `EVOI_CHOICE` corruption rejection;
  - `oracle_known_chemistry_upper_bound`, `no_evoi_passive`, `greedy_1step`, and `random` baselines on the exact same `40` official DeepMind `dm_alchemy` episodes (`400` trials/seed).

---

## 2. Frozen Design, Complexity & Separated Peripheral vs. Plastic Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** All 5 confirmation workers (`716–720`) and the deterministic replay (`seed = 716`) run CPU-only with `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside `ProcessPoolExecutor(max_workers=5)`.
- **Per-seed workload:**
  - `BabyAI`: `400` single-clause grounding episodes (`5` levels × `80`) $\to$ `140` zero-shot live episodes (`7` levels × `20`, run across 4 arms: `AST`, `Raw English`, `Bijective Nonce`, `Greedy 1-step`) + `15` live multi-room `AfterInstr` episodes (`STN` vs. `no-STN`) + `20` live ambiguous rooms (`EVOI` vs. `random guess`).
  - `Alchemy`: `40` official `dm_alchemy` episodes (`400` trials/seed, `2,000` trials across `716–720`) across all 5 arms (`Oracle`, `EVOI+Causal+Gate1`, `No-EVOI Passive`, `Greedy 1-step`, `Random`).
- **Separated frozen peripheral vs. plastic core accounting (measured on dev smoke `seed = 520`):**
  - **Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `vectors_shape = [0, 0]`):** `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) active disk, manifest SHA-256 `174331f967419293800f6f97ce1c7b738f688e5dcdbfa18e40acf50d85c15c19`, `0` vectors stored in core.
  - **Stage 1 `LanguageRealizerV1`:** `0` neural params, `120 B` EVOI choice bridge.
  - **Integrated plastic core + readers + causal memory (`< 5,242,880 B` cap):**
    - `UnifiedCoreV0`: `1,572,976 B` (`1.57 MB`);
    - `BabyAIParseSlateGrounder` (`uint64` blake2b hashes + `float32` weights, `0` English strings): `12,640 B` (`12.6 KB`);
    - `BabyAIIterativePlannerAgent` `Gate 1` skill cache: `320 B`;
    - `AlchemyCausalAgent` per-episode causal displacement/graph + `Gate 1` recipe cache: `1,564 B` (`1.56 KB`);
    - **Total integrated plastic bytes:** **`1,587,620 B` (`1.59 MB` `< 5 MB`, `30.3%` of cap)**.
- **Complexity orders:**
  - `BabyAIParseSlateGrounder` + `PE.STNLoopClosureSlate`: $O(T)$ parsing + $O(M^3)$ Floyd-Warshall STN ($M \le 8$ clauses);
  - `BabyAIIterativePlannerAgent`: bounded A\*/IDA\*-TT search $O(E_{\text{exp}} \log E_{\text{exp}})$ ($E_{\text{exp}} \le 6000$) over $4WH$ states;
  - `AlchemyCausalAgent`: $O(8 \cdot 6)$ BFS over the 8-corner perceived cube per trial + $O(1)$ `Gate 1` macro-recipe lookup;
  - `PC.EVOIController`: $O(|A| \cdot |H| \cdot |O|)$ exact 1-step VoI over bounded hypothesis slates.
- **Separate byte-exact reports:** `reports/phase-g2-contract.json.gz` (canonical UTF-8 SHA-256 verified + `DET_G2` bit-exact replay on `seed = 716`) and `reports/phase-g2-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts, Fresh Seeds `716–720`)

All tracks require global determinism bar **`DET_G2`: `bit_exact == True`** (repeating `seed = 716` bit-for-bit). Every track is evaluated strictly `5/5` across `716–720`.

| Track | Scope | Pre-Committed Bar (`5/5` fresh seeds `716–720`) |
|---|---|---|
| **`G2a`** | Official `BabyAI` 7-level curriculum (`ReadingSense v1` + rule-free grounder + `E1c` `STN` + egocentric `IDA*-TT` + `Gate 1` macros) | `parse_en_exact_rate >= 0.95`, `parse_nonce_exact_rate >= 0.95`, `raw_english_solve_rate >= 0.90`, `nonce_lexicon_solve_rate >= 0.90`, `raw_vs_ast_gap <= 0.05`, `raw_vs_nonce_delta <= 0.05`, `gain_vs_greedy_1step >= 0.40`, `after_stn_consistent_rate == 1.0`, `after_with_stn_solve_rate >= 0.85`, `stn_temporal_gain >= 0.40`, `total_gate1_macro_calls >= 100`, `zero_english_strings_in_grounder == True`, `strictly_egocentric_partial_obs == True` |
| **`G2b`** | `C1` EVOI clarifying questions (`PC.EVOIController` + `LanguageRealizerV1` `EVOI_CHOICE` + `ReadingSense v1`) on live ambiguous `BabyAI` rooms | `n_ambiguous_episodes == 20`, `evoi_ask_rate == 1.0`, `evoi_choice_round_trip_acc == 1.0`, `evoi_choice_corruption_reject_rate == 1.0`, `evoi_solved_rate >= 0.90`, `evoi_gain_vs_random_guess >= 0.25` |
| **`G2c`** | Official DeepMind `dm_alchemy` (`40` eps × `10` trials/seed): rule-free 3D displacement induction + EVOI probing + multi-hop planner + `Gate 1` recipes | `agent_vs_oracle_ratio >= 0.78`, `discovered_potions_mean >= 5.0`, `gate1_macro_hits_mean >= 3.0`, `gain_vs_passive_no_evoi >= 120.0`, `gain_vs_greedy_1step >= 80.0`, `gain_vs_random >= 120.0`, `max_episode_plastic_bytes <= 8192` |
| **`G2d`** | Integrated `< 5 MB` plastic core budget, frozen peripheral governance, & closed-loop `LanguageRealizerV1` faithfulness | `licence_status == "clear"`, `weights_verified == True`, `ner_disabled == True`, `vectors_shape == [0, 0]`, `stored_vectors_in_core == 0`, `under_5mb_budget == True`, `evoi_choice_round_trip_acc == 1.0`, `evoi_choice_corruption_reject_rate == 1.0`, `realizer_neural_params == 0` |

---

## 4. Results (Executed 2026-12-01, Fresh Seeds `716–720`)

- **Verdicts:** **`DET_G2 = PASS` (`bit_exact = True`)**, **`G2a = CONFIRMED` (`5/5`)**, **`G2b = CONFIRMED` (`5/5`)**, **`G2c = CONFIRMED` (`5/5`)**, **`G2d = CONFIRMED` (`5/5`)**.
- **Provenance & hashes:**
  - Scientific JSON SHA-256: `8f0ee16618a5340ab1d8234be67f1e246e731d50b3f9d1c12f3bbc83223a002c`
  - Artifacts: [phase-g2-contract.json.gz](../reports/phase-g2-contract.json.gz) and [phase-g2-contract-runtime.json](../reports/phase-g2-contract-runtime.json).
- **Computation:** **`27.29 s` wall** (`5` single-thread CPU workers, **`67.81 s` aggregate worker CPU**, `12.31 s` bit-exact replay on `seed = 716`, `max_worker_peak_rss = 315.1 MiB`, `peak_cuda_bytes: null` — CPU-only).
- **Separated peripheral vs. integrated plastic footprint (`5/5` seeds):**
  - Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `vectors_shape = [0, 0]`): `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) disk, `0` parser vectors stored in `UnifiedCoreV0`.
  - Stage 1 `LanguageRealizerV1`: `0` neural params, `120 B` EVOI choice bridge.
  - Integrated plastic core + grounder + causal memory (`< 5,242,880 B` cap): **`1,587,512–1,587,668 B` (`1.59 MB`, `30.3%` of cap)** (`UnifiedCoreV0`: `1.57 MB`; `BabyAIParseSlateGrounder`: `12.6 KB`, `0` English strings stored; `BabyAI` `Gate 1` skill cache: `320 B`; `AlchemyCausalAgent` max per-episode causal memory + `Gate 1` recipes: `1,456–1,612 B`).

### 4.1 Per-Seed Breakdown (`716–720`)

| Seed | `G2a` BabyAI Parse (En/Nonce) · AST / Raw / Nonce / Greedy · `AfterInstr` STN vs No-STN · `Gate 1` Calls | `G2b` Live Ambiguous EVOI vs Guess · RT / CorrRej | `G2c` Official `dm_alchemy` Agent / Oracle (Ratio) · No-EVOI / Greedy / Random · DiscP · Macros | `G2d` Plastic | Wall |
|---:|---|---|---|---|---:|
| `716` | `1.00/1.00` · `0.964 / 0.964 / 0.964 / 0.293` · `1.000 vs 0.133` · `1,695` | `1.000 vs 0.400` · `1.00 / 1.00` | `243.6 / 272.2` (`0.895`) · `58.4 / 103.3 / 50.2` · `5.95/6` · `6.75` | `1.59 MB` | `12.8 s` |
| `717` | `1.00/1.00` · `0.936 / 0.936 / 0.936 / 0.293` · `1.000 vs 0.133` · `2,197` | `0.900 vs 0.600` · `1.00 / 1.00` | `250.5 / 288.1` (`0.869`) · `69.2 / 118.9 / 60.1` · `5.75/6` · `6.58` | `1.59 MB` | `14.9 s` |
| `718` | `1.00/1.00` · `0.929 / 0.929 / 0.929 / 0.371` · `1.000 vs 0.200` · `1,612` | `1.000 vs 0.500` · `1.00 / 1.00` | `239.0 / 285.8` (`0.836`) · `61.6 / 110.8 / 48.4` · `5.80/6` · `6.55` | `1.59 MB` | `13.8 s` |
| `719` | `1.00/1.00` · `0.950 / 0.950 / 0.950 / 0.371` · `1.000 vs 0.400` · `1,699` | `1.000 vs 0.600` · `1.00 / 1.00` | `263.1 / 294.9` (`0.892`) · `69.8 / 115.2 / 57.7` · `5.63/6` · `7.58` | `1.59 MB` | `14.5 s` |
| `720` | `1.00/1.00` · `0.979 / 0.979 / 0.979 / 0.371` · `1.000 vs 0.267` · `1,118` | `0.950 vs 0.600` · `1.00 / 1.00` | `250.8 / 282.9` (`0.886`) · `72.1 / 117.5 / 57.0` · `5.80/6` · `6.30` | `1.59 MB` | `12.1 s` |

### 4.2 Aggregate Per-Level `BabyAI` Solve Rates (`716–720`, `100` Live Episodes per Level)

| Official `BabyAI` Level | Parse Exact (En & Nonce) | `AST-BabyAI` Upper | Raw English (`ReadingSense v1`) | Bijective Nonce | Greedy 1-Step |
|---|---:|---:|---:|---:|---:|
| `BabyAI-GoToLocal-v0` (`8×8`) | `1.000` | `1.000` | `1.000` | `1.000` | `0.770` |
| `BabyAI-PickupLoc-v0` (`8×8`) | `1.000` | `0.950` | `0.950` | `0.950` | `0.810` |
| `BabyAI-Open-v0` (`22×22`, 9 rooms) | `1.000` | `1.000` | `1.000` | `1.000` | `0.420` |
| `BabyAI-Unlock-v0` (`22×22`, locked door + key) | `1.000` | `0.960` | `0.960` | `0.960` | `0.150` |
| `BabyAI-PutNextLocal-v0` (`8×8`, 2-object) | `1.000` | `1.000` | `1.000` | `1.000` | `0.000` |
| `BabyAI-GoToSeq-v0` (`22×22`, sequential) | `1.000` | `1.000` | `1.000` | `1.000` | `0.120` |
| `BabyAI-SynthSeq-v0` (`22×22`, full compositional) | `1.000` | `0.750` | `0.750` | `0.750` | `0.110` |

### 4.3 Honest Notes & Remaining Ceiling

1. **Zero reading/grounding gap (`0.000`) across all 7 BabyAI levels (`700/700` episodes):** Both raw English and 100% bijective nonce vocabulary matched `AST-BabyAI` identically (`0.000` gap, `0.000` nonce delta) inside `12.6 KB` (`0` English strings stored).
2. **Remaining planner ceiling on `BabyAI-SynthSeq-v0` (`0.750` on `AST`, Raw, and Nonce) and `BabyAI-PickupLoc-v0` (`0.950`):**
   - On `PickupLoc`, `5%` of rooms place two identical-color/kind objects requiring egocentric relative-location disambiguation (`"behind you"` / `"on your left"`), which is intentionally not hardcoded.
   - On `SynthSeq` (`22×22` 9-room multi-object `PutNext` + `AfterInstr`), `25%` of long-horizon episodes hit the per-subgoal exploration/blocking ceiling under strict `7×7` partial observability (equally on `AST-BabyAI`).
3. **Official DeepMind `dm_alchemy` (`83.6%–89.5%` of omniscient Oracle):** The `~11–16%` gap below the omniscient Oracle is the genuine information-acquisition cost of discovering 6 randomized potion effects and hidden bottleneck edges online during Trials 1–2 (`~13` active probes/episode), while beating passive no-EVOI by `+177–193` rew/ep (`~4×`) and greedy 1-step by `+128–148` rew/ep (`~2.2×`).
4. **Next unused confirmation seed:** **`721`** (for **Step G.3 — `ARC-AGI-1` & `ARC-AGI-2`**).
