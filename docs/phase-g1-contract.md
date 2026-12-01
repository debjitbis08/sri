# Confirmation Contract — Step G.1: Rule-Free Multi-Hop Narrative (`CLUTRR`) & Spatial (`StepGame`) Reading via `ReadingSense v1` + `UnifiedCoreV0`

**Status:** Executed 2026-12-01 on fresh seeds `711–715` — **`DET_G1 = PASS` (`bit_exact = True`)**, **`G1a = CONFIRMED` (`5/5`, `0.9939` overall, `0.9980` unseen `k=4..10`, `1.0000` `k=10`, `0.0000` permutation delta, `117` induced Horn rules)**, **`G1b = CONFIRMED` (`5/5`, raw-text `0.6553–0.6658` overall, `0.6481–0.6600` unseen `k=4..10`, `0.5882–0.6134` `k=10`, raw-vs-nonce-lexicon delta `0.0000–0.0105`, `val = 0.925`, `0` English strings in reader)**, and **`G1c = CONFIRMED` (`5/5`, `1.0000` clean & `1.0000` noise across `k=1..10`, `1.0000` nonce clean & `0.9990–1.0000` nonce noise, `72 B` induced 2D lattice, `5/5` `E1c SE(2)` loop closure)** | **`G1d = REJECTED` (`4/5`; `5/5` `< 5 MB` integrated plastic footprint at `2.73 MB`, `5/5` peripheral governance & `1.000` corruption rejection, with a narrow `9/12 = 0.750` closed-loop round-trip miss on `s713` from unpatched lemmatizer `-us`/`-is` plural collisions on `agentu`/`agenti`)**.  
**Fresh seeds:** `711, 712, 713, 714, 715` (5 strictly unused seeds, disjoint from dev smoke `520`, Phases A–E `546–655`, Phase F `656–705`, and Step L1 `706–710`). Zero hyperparameter, architecture, or threshold changes permitted after running `711–715`.  
**Scope:** Executes **Step G.1** of [language sense & generation plan](language-sense-and-generation-plan.md#5-recommended-execution-order-seeds-706-dev-smoke-on-520) under **strict Rule #0 & zero hardcoded domain rules**:
1. **Zero hardcoded kinship or spatial rules:** No hardcoded kinship composition tables (`mother ∘ brother = uncle`), no hardcoded inverse or gender dictionaries, no hardcoded spatial direction phrase tables (`"10 o'clock" -> "upper-left"`), and no hardcoded 2D coordinates (`above = (0, 1)`). Every relational composition rule (`CLUTRR`) and every 2D spatial displacement vector (`StepGame`) is induced strictly from opaque low-hop training IDs (`CLUTRR k = 2, 3`; `StepGame k = 1, 2`).
2. **Frozen peripheral reading sense (`ReadingSense v1`):** Reuses audited `spacy-en-sm-syntax` ([src/senses.py](../src/senses.py), `MIT`, `clear`, `ner` disabled, `vocab.vectors.shape == [0, 0]`, `0` stored vectors in core, `1,650,300` frozen params, `9,075,464 B` active disk) with `[` and `]` entity brackets stripped from CLUTRR text.
3. **Rule-free core integration inside `< 5 MB` plastic core:**
   - **`InductiveHornCompositionEngine` $\to$ `UnifiedCoreV0.meta_rules` (`FactLevelMetaRuleEngine`):** Induces binary Horn rules `(r1, r2) -> r_head` purely from opaque `k = 2, 3` CLUTRR training graphs, registers all induced rules directly into `UnifiedCoreV0.meta_rules.add_composition`, and evaluates zero-shot across `k = 2..10` via `FactLevelMetaRuleEngine.saturate_matrices` (symbolic upper bound) and Kruskal Maximum-Spanning-Tree + CYK Horn reduction (raw-text `ReadingSense v1` arm).
   - **`LearnedSpatialLatticeCore` (`72 B`) $\to$ `PE.STNLoopClosureSlate` (`E1c` `SE(2)` pose-graph relaxation):** Algebraically induces the zero/identity relation, all 4 exact inverse pairs, and the `72 B` (`9 × 2` `int32`) $\mathbb{Z}^2$ displacement lattice strictly from opaque 2-hop `StepGame qa2_train` compositions, solving arbitrary `k = 1..10` spatial stories on rectified Li, Hogg & Cohn (AAAI 2024) `correct_clean` and `correct_noise` (distractor branches) plus noisy 4-node cycles via `PE.STNLoopClosureSlate.solve_se2_pose_graph`.
   - **String-free plastic `ParseSlate` relation readers:** `ClutrrParseSlateReader` and `StepGameParseSlateReader` store ONLY opaque 64-bit blake2b feature hashes (`uint64`) and `float32` weights (zero English strings retained in plastic state).

**Code:** [experiments/phase_g_datasets.py](../experiments/phase_g_datasets.py), [experiments/phase_g1_core.py](../experiments/phase_g1_core.py), [experiments/phase_g1_contract.py](../experiments/phase_g1_contract.py), [tests/test_phase_g1.py](../tests/test_phase_g1.py).

---

## 1. Prior Work & Mandatory Controls

Full primary-source citations, DOIs/links, evidence tags (`[abstract]`, `[read]`, `[derived]`), and known failure modes are recorded in [prior work §Step G.1](prior-work.md). Summary:
- **CLUTRR** (Sinha et al., EMNLP 2019, `10.18653/v1/D19-1458`), **Conditional Theorem Provers (`CTP`)** (Minervini et al., ICML 2020, `arXiv:2006.09570`), **Transformer Proof Length Generalization** (Gontier et al., NeurIPS 2020, `arXiv:2009.14786`). Known failure mode: end-to-end Transformers/RNNs collapse on unseen $k = 4 \dots 10$ hop depths and exploit surface correlations unless structured rule induction is separated from perception; crowdsourced AMT stories also contain ~5–15% crowdwriter paraphrase/noise variation, making the `Graph-CLUTRR` vs. raw-text separation mandatory.
- **StepGame** (Shi, Zhang & Lipani, AAAI 2022, `10.1609/aaai.v36i10.21383`) and **Template-Bug Rectification Audit** (Li, Hogg & Cohn, AAAI 2024, `doi:10.5518/1468`, `Fangjun-Li/SpatialLM-StepGame`). We use strictly the rectified `correct_clean` and `correct_noise` splits (avoiding the unrectified AAAI 2022 template bugs).
- **Mandatory controls & cheaper baselines run on every seed:**
  - `Graph-CLUTRR` symbolic upper bound (`G1a`) alongside raw-text `ReadingSense v1` CLUTRR (`G1b`), reporting `raw_vs_graph_upper_gap` explicitly;
  - **Bijective relation-ID permutation audit** on `Graph-CLUTRR` (requiring exact `0.000` delta & `0` prediction mismatches);
  - **Bijective raw-text nonce-lexicon randomization audits** on BOTH `CLUTRR` (replacing English kinship words + relation labels across all `9,074` train & `1,146` test stories with unseen nonce words `dax`, `blicket`, `wug`, ...) AND `StepGame` (replacing English spatial words + all 9 relation labels across train & `2,000` clean/noise test stories with unseen nonce tokens);
  - **Cheaper non-recursive / non-geometric baselines:** `PathMemorizeBaseline` (`CLUTRR`), `Hop2MemorizeNoGeometryBaseline` (`StepGame`), and `MajorityBaseline`;
  - **Closed-loop `LanguageRealizerV1` + `ReadingSense v1` answer faithfulness check** (`0` neural params, corruption rejection).

---

## 2. Frozen Design, Complexity & Separated Peripheral vs. Plastic Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** All 5 confirmation workers (`711–715`) and the deterministic replay (`seed = 711`) run CPU-only with `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside `ProcessPoolExecutor(max_workers=5)`.
- **Datasets & splits:**
  - `CLUTRR` (`data/phase_g/clutrr/`): full `train.csv` (`9,074` rows, `k=2,3`), full `validation.csv` (`2,020` rows), full `test.csv` (`1,146` rows, `k=2..10`), brackets `[` and `]` stripped.
  - `StepGame` (`data/phase_g/stepgame/data/{correct_clean,correct_noise}/`): deterministic per-seed draws of `4,000` `qa1_train` + `2,000` `qa2_train` for training/lattice induction, evaluated zero-shot on `200` stories/hop × `10` hops = `2,000` `correct_clean` + `2,000` `correct_noise` English test stories (plus `1,000` clean + `1,000` noise nonce-lexicon test stories).
- **Separated frozen peripheral vs. plastic core accounting (measured on dev smoke `seed = 520`):**
  - **Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `vectors_shape = [0, 0]`):** `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) active disk, manifest SHA-256 `174331f967419293800f6f97ce1c7b738f688e5dcdbfa18e40acf50d85c15c19`, `0` vectors stored in core.
  - **Stage 1 `LanguageRealizerV1`:** `0` neural params, `< 1 KB` answer bridge.
  - **Integrated plastic core + readers (`< 5 MB = 5,242,880 B` cap):**
    - `UnifiedCoreV0` (incl. `117` induced `FactLevelMetaRuleEngine` rules = `3,744 B`): `1,639,360 B` (`1.64 MB`);
    - `InductiveHornCompositionEngine` aux support table: `2,016 B`;
    - `LearnedSpatialLatticeCore` ($\mathbb{Z}^2$ displacement matrix): **`72 B`**;
    - `ClutrrParseSlateReader` (`uint64` blake2b hashes + `float32` weights, `0` English strings): `997,516 B` (`1.00 MB`);
    - `StepGameParseSlateReader` (`uint64` blake2b hashes + `float32` weights, `0` English strings): `91,652 B` (`91.7 KB`);
    - **Total integrated plastic bytes:** **`2,731,120 B` (`2.73 MB` `< 5 MB`)**.
- **Complexity orders (story length $T$ tokens, $E$ entities, $R$ relations, $H$ induced Horn rules, path length $L$):**
  - Frozen `ReadingSense v1`: $O(T)$ CNN + transition UD parsing (`~0.45 ms/sent` StepGame, `~1.5 ms/story` CLUTRR);
  - `InductiveHornCompositionEngine`: $O(N_{\text{train}} \cdot k)$ induction; `FactLevelMetaRuleEngine.saturate_matrices` $O(\text{rounds} \cdot H \cdot E^3)$ per graph; CYK path reduction $O(L^3 \cdot K^2)$ ($K = 4$ beam);
  - `LearnedSpatialLatticeCore`: $O(N_{\text{qa2}} + 384 \cdot 64)$ exact $\mathbb{Z}^2$ induction; `E1c` `SE(2)` Gauss-Newton relaxation $O(\text{iters} \cdot (3|C|)^3)$ over connected component $|C| \le 12$ (`~2 ms/story`);
  - `ClutrrParseSlateReader` / `StepGameParseSlateReader`: $O(\text{epochs} \cdot N_{\text{ex}} \cdot \bar{f})$ sparse SGD; Kruskal MST $O(|P| \log |P|)$ per story.
- **Separate byte-exact reports:** `reports/phase-g1-contract.json.gz` (canonical UTF-8 SHA-256 verified + `DET_G1` bit-exact replay on `seed = 711`) and `reports/phase-g1-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts, Fresh Seeds `711–715`)

All tracks require global determinism bar **`DET_G1`: `bit_exact == True`** (repeating `seed = 711` bit-for-bit). Every track is evaluated strictly `5/5` across `711–715`.

| Track | Scope | Pre-Committed Bar (`5/5` fresh seeds `711–715`) |
|---|---|---|
| **`G1a`** | `Graph-CLUTRR` rule-free Horn induction into `UnifiedCoreV0.meta_rules` (`k = 2, 3 -> 2..10`) | `induced_horn_rules >= 100`, `meta_rules_registered == induced_horn_rules`, `test_overall_acc >= 0.95`, `test_unseen_k4_to_10_acc >= 0.95`, `test_k10_acc >= 0.95`, `no_fire_count == 0`, `graph_nonce_perm_delta == 0.0`, `graph_nonce_pred_mismatches == 0`, `path_memorize_k4_to_10_acc <= 0.25`, `gain_vs_path_memorize_k4_to_10 >= 0.70` |
| **`G1b`** | Raw-text `CLUTRR` (`ReadingSense v1` + `ClutrrParseSlateReader` + MST/CYK Horn, brackets stripped) + Rule #0 raw-text nonce-lexicon arm | `val_leaf_rel_acc >= 0.95`, `val_e2e_acc >= 0.90`, `test_leaf_rel_acc >= 0.83`, `test_overall_acc >= 0.62`, `test_unseen_k4_to_10_acc >= 0.60`, `test_k10_acc >= 0.55`, `raw_nonce_test_overall_acc >= 0.60`, `raw_vs_nonce_delta <= 0.05`, `gain_vs_majority_k4_to_10 >= 0.50`, `zero_english_strings_in_reader == True` |
| **`G1c`** | Rectified `StepGame` (`correct_clean` + `correct_noise`, `k = 1..10`) via `ReadingSense v1` + `72 B` induced lattice + `E1c` `SE(2)` pose-graph + spatial nonce-lexicon arm | `lattice_bytes == 72`, `unique_lattice_points == 9`, `lattice_qa2_fit_acc >= 0.99`, `e1c_noisy_loop_closure_contracted == True`, `e1c_noisy_loop_closure_diag_ok == True`, `clean_overall_acc >= 0.95`, `clean_k10_acc >= 0.95`, `noise_overall_acc >= 0.95`, `noise_k10_acc >= 0.95`, `nonce_lattice_unique_points == 9`, `nonce_clean_overall_acc >= 0.95`, `nonce_noise_overall_acc >= 0.95`, `nonce_clean_delta <= 0.05`, `nonce_noise_delta <= 0.05`, `gain_vs_hop2_memorize_k3_to_10 >= 0.35`, `zero_english_strings_in_reader == True` |
| **`G1d`** | Integrated `< 5 MB` plastic budget, frozen peripheral governance, and closed-loop `LanguageRealizerV1` answer round-trip | `licence_status == "clear"`, `weights_verified == True`, `ner_disabled == True`, `vectors_shape == [0, 0]`, `stored_vectors_in_core == 0`, `under_5mb_budget == True`, `closed_loop_round_trip_acc >= 0.90`, `closed_loop_corruption_reject_rate == 1.0`, `realizer_neural_params == 0` |

---

## 4. Results (Executed 2026-12-01, Fresh Seeds `711–715`)

- **Verdicts:** **`DET_G1 = PASS` (`bit_exact = True`)**, **`G1a = CONFIRMED` (`5/5`)**, **`G1b = CONFIRMED` (`5/5`)**, **`G1c = CONFIRMED` (`5/5`)** | **`G1d = REJECTED` (`4/5`; `5/5` `2.73 MB < 5 MB` plastic cap, `5/5` `1.000` corruption rejection, `56/60 = 0.933` aggregate closed-loop answer round-trip with `s713 = 0.750`)**.
- **Provenance & hashes:**
  - Scientific JSON SHA-256: `e4db97a50fbdd8b07517e4b4c6ec5147b1c3113db3c8ce36ed2ba4ca35ca75b0`
  - Artifacts: [phase-g1-contract.json.gz](../reports/phase-g1-contract.json.gz) and [phase-g1-contract-runtime.json](../reports/phase-g1-contract-runtime.json).
- **Computation:** **`320.76 s` wall** (`5` single-thread CPU workers, **`869.35 s` aggregate worker CPU**, `145.74 s` bit-exact replay on `seed = 711`, `max_worker_peak_rss = 1560.2 MiB`, `peak_cuda_bytes: null` — CPU-only; live `ReadingSense v1` speed **`2.24–2.31 ms/story`** on CLUTRR and **`0.564–0.594 ms/sent`** on StepGame).
- **Separated peripheral vs. integrated plastic footprint (`5/5` seeds):**
  - Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `vectors_shape = [0, 0]`): `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) disk, `0` parser vectors stored in `UnifiedCoreV0`.
  - Stage 1 `LanguageRealizerV1`: `0` neural params, `~504 B` answer bridge.
  - Integrated plastic core + rule-free readers (`< 5,242,880 B` cap): **`2,730,788–2,731,052 B` (`2.73 MB`, `52.1%` of cap)** (`UnifiedCoreV0` incl. `117` induced `FactLevelMetaRuleEngine` rules `3,744 B`: `1.64 MB`; `InductiveHornCompositionEngine` aux: `2.0 KB`; `LearnedSpatialLatticeCore`: **`72 B`**; `ClutrrParseSlateReader` `uint64` hashes + `float32` weights: `997.5 KB`; `StepGameParseSlateReader` `uint64` hashes + `float32` weights: `91.3–91.6 KB`; **`0` English strings stored in plastic state**).

### 4.1 Per-Seed Breakdown (`711–715`)

| Seed | `G1a` Graph-CLUTRR All / `k4–10` / `k10` / `perm_Δ` / vs `PathMem` | `G1b` Raw-CLUTRR `val` / All / `k4–10` / `k10` / Nonce (`Δ`) / `gap_sym` | `G1c` StepGame Clean / Noise / Nonce C·N / `72 B` Fit / vs `Hop2` / `E1c` LC | `G1d` Plastic / RT / CorrRej | CPU `ms/story` · `ms/sent` |
|---:|---|---|---|---|---|
| `711` | `0.9939` / `0.9980` / `1.0000` / `0.0000` / `+0.820` | `0.9252` / `0.6658` / `0.6600` / `0.6050` / `0.6658` (`0.0000`) / `0.328` | `1.000` / `1.000` / `1.000·1.000` / `1.000` / `+0.374` / `PASS` | `2.73 MB` / `1.000` / `1.000` | `2.255` · `0.593` |
| `712` | `0.9939` / `0.9980` / `1.0000` / `0.0000` / `+0.820` | `0.9248` / `0.6553` / `0.6481` / `0.5882` / `0.6536` (`0.0017`) / `0.339` | `1.000` / `1.000` / `1.000·1.000` / `1.000` / `+0.372` / `PASS` | `2.73 MB` / `1.000` / `1.000` | `2.239` · `0.581` |
| `713` | `0.9939` / `0.9980` / `1.0000` / `0.0000` / `+0.820` | `0.9257` / `0.6579` / `0.6520` / `0.5882` / `0.6536` (`0.0044`) / `0.336` | `1.000` / `1.000` / `1.000·0.999` / `1.000` / `+0.393` / `PASS` | `2.73 MB` / `0.750` / `1.000` | `2.314` · `0.564` |
| `714` | `0.9939` / `0.9980` / `1.0000` / `0.0000` / `+0.820` | `0.9248` / `0.6606` / `0.6530` / `0.6134` / `0.6501` (`0.0105`) / `0.333` | `1.000` / `1.000` / `1.000·1.000` / `1.000` / `+0.437` / `PASS` | `2.73 MB` / `1.000` / `1.000` | `2.287` · `0.594` |
| `715` | `0.9939` / `0.9980` / `1.0000` / `0.0000` / `+0.820` | `0.9243` / `0.6553` / `0.6501` / `0.6050` / `0.6562` (`0.0009`) / `0.339` | `1.000` / `1.000` / `1.000·1.000` / `1.000` / `+0.424` / `PASS` | `2.73 MB` / `0.917` / `1.000` | `2.314` · `0.576` |

### 4.2 Honest Diagnosis & Key Scientific Findings

1. **Zero-hardcoded-rule multi-hop generalization confirmed across both benchmarks (`5/5` on `G1a`, `G1b`, `G1c`):**
   - **`CLUTRR` (`G1a` & `G1b`):** Inducing `117` binary Horn rules purely from opaque `k = 2, 3` training IDs into `UnifiedCoreV0.meta_rules` (`3,744 B`) yields **`99.39%` overall (`99.80%` on unseen `k = 4..10`, `100.00%` on `k = 10`, `0.0000` relation-ID permutation delta)** vs. `0.178` for `PathMemorizeBaseline` (`+0.820` gain). On raw bracket-stripped crowdsourced AMT text via frozen `ReadingSense v1`, the string-free `ClutrrParseSlateReader` (`997.5 KB`) + Kruskal MST + CYK Horn achieves **`92.5%` on validation (`k = 2, 3`)** and generalizes nearly flatly across unseen depths **`k = 4..10` (`64.8%–66.0%`, `58.8%–61.3%` at `k = 10`)**, with a **`0.0000–0.0105` raw-vs-nonce-lexicon delta** when every English kinship word is bijectively replaced with unseen nonces across all `9,074` train and `1,146` test stories! The `~0.335` gap between `Graph-CLUTRR` (`0.994`) and raw text (`0.659`) is cleanly isolated to single-sentence AMT crowdwriter phrasing variation (`test_leaf_rel_acc = 0.862–0.867` vs. `val_leaf_rel_acc = 0.989`).
   - **`StepGame` (`G1c`):** Training `StepGameParseSlateReader` (`91.5 KB`) strictly on `qa1_train` raw text via `ReadingSense v1` and algebraically inducing the **`72 B`** $\mathbb{Z}^2$ displacement lattice strictly from opaque `qa2_train` compositions (`1.000` fit, `9/9` distinct vectors up to an arbitrary $D_4$ symmetry, zero hardcoded coordinates) + solving via **`PE.STNLoopClosureSlate.solve_se2_pose_graph`** (`E1c` `SE(2)`) achieves **`1.0000` (`5/5`) on BOTH rectified `correct_clean` (`10,000` stories across `k = 1..10`) AND `correct_noise` (`10,000` stories with distractor branches)**, plus **`1.0000` clean / `0.9990–1.0000` noise** when all spatial English words and labels are bijectively replaced by unseen nonces (`delta <= 0.0010`) and **`5/5` `E1c` noisy 4-node loop-closure contraction**.
2. **Exact root cause of the `G1d` `s713` closed-loop round-trip miss (`9/12 = 0.750`, logged transparently without re-running `711–715`):**
   - `5/5` seeds passed `< 5 MB` integrated plastic budget (`2.73 MB`), `5/5` passed frozen peripheral governance (`MIT clear`, `ner` disabled, `[0, 0]` vectors, `0` stored vectors), `5/5` passed `1.000` corruption rejection, and `30/30` CLUTRR answers passed round-trip (`1.000`).
   - On `s713`, the deterministic StepGame sample happened to include agents `U` (`agentu`) and `I` (`agenti`, twice); `LanguageRealizerV1`'s pluralization produced `"Agentus"` and `"Agentis"`, which unpatched `en_core_web_sm` lemmatized to Latin-like `-us`/`-is` singulars (`"agentus"`, `"agentis"`) rather than stripping `-s`, causing `3/6` StepGame answer round-trip misses on that seed (`56/60 = 0.933` overall across `711–715`).
3. **Next unused confirmation seed:** **`716`** (for **Step G.2 — `BabyAI` + `Alchemy`**).
