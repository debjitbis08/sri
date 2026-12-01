# Confirmation Contract — Step L1: Frozen Peripheral `ReadingSense v1` (`spacy-en-sm-syntax`) + Faithful Compositional `LanguageRealizerV1` on Real `CHILDES Eng-UK` (`Phase F → G` Language Bridge)

**Status:** Executed 2026-12-01 on fresh seeds `706–710` — **`DET_L1 = PASS` (`bit_exact = True`)**, **`L1a = CONFIRMED` (`5/5`, `812` real CHILDES turns = `17.28×` vs. `F8c`, audit `P/R/F1 = 1.000/0.939/0.969`, `0.000` distractor FP, `1.000` `eq` diminutive resolution vs. `0.000` ablation)**, and **`L1d = CONFIRMED` (`5/5`, all 4 Phase G readiness probes)**; **`L1b = REJECTED` (`1/5` at strict `1.000` bar; actual `347/350 = 0.991` English & `349/350 = 0.997` Nonce round-trip with `5/5` `1.000` corruption rejection, lifted from `0.917` / `0.871` raw unpatched)** and **`L1c = REJECTED` (`3/5`; `5/5` `1.000` & `0.000` symbolic gap on raw English, with narrow single-recast nonce misses on `s707 = 0.050` & `s710 = 0.100`)**.  
**Fresh seeds:** `706, 707, 708, 709, 710` (5 strictly unused seeds, disjoint from dev pilot `520`, Phases A–E `546–655`, Phase F Stage 1 `656–690`, and Phase F Stage 2 `691–705`). Zero hyperparameter, architecture, or threshold changes permitted after running `706–710`.  
**Scope:** Executes **Step L1** of [language sense & generation plan](language-sense-and-generation-plan.md#5-recommended-execution-order-seeds-706-dev-smoke-on-520), upgrading Phase F Stage 2 `F8c`'s 7-regex/static-dict `OneWayLexicalSkin` (`47` matched turns) into:
1. A licence-audited, Rule-#0-compliant, replaceable frozen peripheral **`ReadingSense v1`** (`spacy-en-sm-syntax` in [src/senses.py](../src/senses.py), [ud_reading_frozen.py](../experiments/ud_reading_frozen.py)) wrapping `en_core_web_sm-3.8.0` (`MIT`, `ner` explicitly disabled, `vocab.vectors.shape == (0, 0)`, zero transformer/MLM pretraining, zero stored parser vectors in `UnifiedCoreV0`), emitting core-agnostic structured `ParseSlate`s (`mentions`, `frames`, `discourse_edges`, `uncertainty`);
2. A Stage 1 deterministic compositional **`LanguageRealizerV1`** (`< 50 KB`, `0` neural parameters, `bit_exact = True`) and deletable **`CoreLanguageBridge`** ([language_realizer.py](../experiments/language_realizer.py)) using **parser-agnostic** uncertainty-triggered syntactic delexicalization + closed-loop reafferent paraphrase fallback (`ReadingSense(Realizer.write(F)) == F`) — with zero `en_core_web_sm`-specific OOV mis-parse patches (per-parser-patch baseline preserved for comparison at git commit `f25ebb0`);
3. General morphological lemmatization from the frozen syntactic sense + **zero static diminutive dictionary**, delegating child-directed diminutives (`doggie`, `doggy`, `puppy`, `kitty`, `birdie`, `bunny`, `horsie`, `piggy`, `duckie`) to `UnifiedCoreV0.quotient` (`ReversibleQuotientManager` `eq`).

**Code:** [src/senses.py](../src/senses.py), [experiments/ud_reading_frozen.py](../experiments/ud_reading_frozen.py), [experiments/language_realizer.py](../experiments/language_realizer.py), [experiments/phase_g_l1_contract.py](../experiments/phase_g_l1_contract.py), [tests/test_senses.py](../tests/test_senses.py), [tests/test_reading_and_realizer.py](../tests/test_reading_and_realizer.py).

---

## 1. Prior Work & Mandatory Controls

Full primary-source citations, search queries, licence comparisons (`Stanza en_ewt_nocharlm` vs. `SuPar` vs. `spaCy en_core_web_sm-3.8.0`), and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Step L1](prior-work.md). Summary:
- **Established methods:** Universal Dependencies v1/v2 (Nivre et al. 2016/2020), deep biaffine & transition syntactic dependency parsing (Dozat & Manning 2017; Qi et al. 2020; Choi & Palmer 2012 ClearNLP; Explosion `en_core_web_sm-3.8.0` MIT), PropBank/AMR semantic parsing reference ceiling (Palmer et al. 2005; Banarescu et al. 2013), deterministic compositional NLG (`SimpleNLG`, Gatt & Reiter 2009; Grammatical Framework, Ranta 2004), and structured data-to-text faithfulness (`WebNLG`, Gardent et al. 2017; `DART`, Nan et al. 2021).
- **Mandatory controls & cheaper baselines included in every seed:**
  - `f8c_regex_skin_baseline` (`OneWayLexicalSkin` 7-regex baseline on the exact same `27,701`-turn `CHILDES Eng-UK` corpus);
  - `preparsed_symbolic_upper_bound` (feeds exact `SpeechActFrame`s directly into `UnifiedCoreV0`, isolating reading errors from core reasoning errors);
  - `nonce_word_invariance_arm` (bijectively replaces all domain nouns/parts/materials/places with unseen pronounceable nonce words `dax`, `blicket`, `wug`, `zorp`, `toma`, ...);
  - `raw_no_delex_acc` alongside `delex_used_count` & `paraphrase_fallback_count` (transparent accounting of parser-agnostic uncertainty recovery vs. raw single-pass accuracy);
  - `reafferent_corruption_reject_rate` (dropped negation, swapped arguments, hallucinated material/part, inverted recast, flipped answer polarity — tested WITH delexicalization enabled);
  - `no_eq_diminutive_ablation`, `no_recast_overgeneralize_baseline`, and `flat_overwrite_parent_baseline`.

---

## 2. Frozen Design, Complexity & Separate Peripheral vs. Plastic Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** All 5 confirmation workers (`706–710`) and the deterministic replay (`seed = 706`) run CPU-only with `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside `ProcessPoolExecutor(max_workers=5)`.
- **Separate frozen peripheral sense vs. plastic core accounting:**
  - **Frozen peripheral reading sense (`spacy-en-sm-syntax`, MIT `clear`, read-only, `0` vectors stored in core):**
    - `1,650,300` frozen params (`tok2vec` HashEmbed CNN: `1,565,664`; `tagger`: `4,850`; `parser`: `79,786`; `ner` disabled);
    - Active disk footprint (excl. disabled `ner`): `9,075,464 B` (`9.08 MB`), manifest SHA-256 `174331f967419293800f6f97ce1c7b738f688e5dcdbfa18e40acf50d85c15c19`, wheel SHA-256 `1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85`;
    - `vocab.vectors.shape == [0, 0]` (zero static word vectors, zero transformer/MLM pretraining);
    - Live single-thread CPU latency on `55,402` real CHILDES utterances: `~0.48 ms/utterance` (dev smoke `seed = 520`).
  - **Stage 1 realizer & deletable peripheral bridge (`< 50 KB`, `0` neural params):**
    - `LanguageRealizerV1`: `0` neural parameters, deterministic compositional Python;
    - `CoreLanguageBridge`: `~3.1 KB` (focused core vocab) to `~18 KB` (full CSLB+CHILDES vocab), deletable with `0.0` core state loss.
  - **Plastic core (`UnifiedCoreV0`, `< 5 MB` cap):** `~1.70 MB` persistent plastic bytes, zero English strings or parser vectors retained inside the core.
- **Complexity orders (per utterance of length $T$ tokens, corpus of $N = 27,701$ pairs, $E$ core entities):**
  - Frozen `ReadingSense v1` inference: $O(T \cdot d_{\text{cnn}})$ CNN + linear-time $O(T)$ arc-eager transition parsing + $O(T)$ deterministic UD-to-`ParseSlate` projection (plus at most $1$ delexicalized re-parse when `min_tag_margin < 0.85` or `0` frames);
  - `LanguageRealizerV1` + reafferent check: $O(|\mathcal{F}| + T)$ per intent ($O(1)$ candidates);
  - `UnifiedCoreV0` transitive `is_a*` saturation: $O(E^3)$ (`FactLevelMetaRuleEngine`) + $O(1)$ amortized `ReversibleQuotientManager` (`eq`) & `DefeasibleTaxonomicEngine` lookups.
- **Separate byte-exact reports:** `reports/phase-g-l1-contract.json.gz` (canonical UTF-8 SHA-256 verified + `DET_L1` bit-exact replay on `seed = 706`) and `reports/phase-g-l1-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts, Fresh Seeds `706–710`)

All tracks require global determinism bar **`DET_L1`: `bit_exact == True`** (repeating `seed = 706` bit-for-bit). Every track is evaluated strictly `5/5` across `706–710`.

| Track | Scope | Pre-Committed Bar (`5/5` fresh seeds `706–710`) |
|---|---|---|
| **`L1a`** | Full `27,701`-turn real `CHILDES Eng-UK` coverage, audited gold precision/recall & zero-static-dict `eq` diminutives | `licence_status == "clear"`, `weights_verified == True`, `ner_disabled == True`, `vectors_shape == [0, 0]`, `stored_vectors_in_core == 0`, `childes_parsed_turns >= 500`, `yield_ratio_vs_f8c_47 >= 10.0`, `childes_generic_turns >= 15`, `childes_recast_turns >= 35`, `audited_sample_precision >= 0.90`, `audited_sample_recall >= 0.90`, `audited_distractor_fp_rate == 0.0`, `bridge_zero_static_alias_dict == True`, `eq_diminutive_resolution_acc == 1.0`, `no_eq_diminutive_ablation_acc == 0.0`, `reversible_bad_alias_retraction_acc == 1.0` |
| **`L1b`** | Closed-loop `LanguageRealizerV1` + `ReadingSense v1` reafferent faithfulness (`English` + unseen `Nonce` + corruption rejection) | `english_intents_tested >= 70`, `english_round_trip_acc == 1.0`, `nonce_intents_tested >= 70`, `nonce_round_trip_acc == 1.0`, `reafferent_corruption_reject_rate == 1.0`, `realizer_neural_params == 0` |
| **`L1c`** | End-to-end `UnifiedCoreV0` learning on real CHILDES + co-attended real sight/audio + mandatory controls (`preparsed_symbolic_upper_bound`, `nonce_word_invariance_arm`, baselines) | `n_naming >= 35`, `n_generic >= 12`, `n_recast >= 15`, `coattended_senses >= 5`, `stream_round_trip_acc == 1.0`, `naming_acc == 1.0`, `generic_acc == 1.0`, `recast_repair_acc == 1.0`, `tax_acc == 1.0`, `evoi_acc == 1.0`, `spoof_blocked == True`, `raw_vs_symbolic_upper_gap == 0.0`, `raw_vs_nonce_invariance_delta == 0.0`, `recast_gain_vs_no_recast >= 0.80`, `tax_gain_vs_flat_overwrite >= 0.20`, `core_plastic_bytes < 5,242,880 B`, `bridge_persistent_bytes <= 32,768 B` |
| **`L1d`** | Phase G (`Step G.1`/`G.2`) readiness probes (variable binding, temporal `STN`, possessive kinship nonce, parse-uncertainty $\to$ EVOI) | `nested_modifier_variable_binding_ok == True`, `temporal_advcl_stn_ok == True`, `possessive_kinship_nonce_ok == True`, `uncertainty_evoi_escalation_ok == True` |

---

## 4. Results (Executed 2026-12-01, Fresh Seeds `706–710`)

- **Verdicts:** **`DET_L1 = PASS` (`bit_exact = True`)**, **`L1a = CONFIRMED` (`5/5`)**, **`L1d = CONFIRMED` (`5/5`)** | **`L1b = REJECTED` (`1/5` at strict `1.000`; `347/350 = 0.991` English, `349/350 = 0.997` Nonce, `5/5` `1.000` corruption rejection)**, **`L1c = REJECTED` (`3/5`; `5/5` `0.000` raw-English vs. symbolic upper-bound gap)**.
- **Provenance & hashes:**
  - Scientific JSON SHA-256: `40eafb876f573def4b028962af96e2077b8291feca2c1baa336a6135e1a18039`
  - Artifacts: [phase-g-l1-contract.json.gz](../reports/phase-g-l1-contract.json.gz) and [phase-g-l1-contract-runtime.json](../reports/phase-g-l1-contract-runtime.json).
- **Computation:** **`73.62 s` wall** (`5` single-thread CPU workers, **`202.85 s` aggregate worker CPU**, `32.07 s` bit-exact replay on `seed = 706`, `max_worker_peak_rss = 893.6 MiB`, `peak_cuda_bytes: null` — CPU-only; live `ReadingSense v1` speed **`0.577–0.601 ms/utterance`** across `55,402` real CHILDES utterances per seed).
- **Separated peripheral vs. plastic footprint:**
  - Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `vectors_shape = [0, 0]`): `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) disk, `0` parser vectors stored in `UnifiedCoreV0`.
  - Stage 1 `LanguageRealizerV1` + deletable `CoreLanguageBridge`: `0` neural params, `3,144 B` core bridge (`18,120 B` full CSLB+CHILDES bridge).
  - Plastic `UnifiedCoreV0`: **`1,697,644 B` (`1.70 MB` `< 5 MB`)**.

### 4.1 Per-Seed Breakdown (`706–710`)

| Seed | `L1a` Turns (`×F8c`) / Audit P·R·F1 (Dist FP) / `eq` vs `no_eq` | `L1b` Eng Raw $\to$ RT (Delex/Para) / Nonce Raw $\to$ RT (Delex/Para) / CorrRej | `L1c` Eng All Acc / `gap_sym` / `nonce_Δ` / RecastGain / TaxGain / Plastic | `L1d` Probes | CPU `ms/utt` |
|---:|---|---|---|---|---:|
| `706` | `812` (`17.28×`) / `1.000·0.939·0.969` (`0.000`) / `1.00` vs `0.00` | `0.929 → 1.000` (`24/2`) / `0.871 → 0.986` (`36/2`) / `1.000` | `1.000` / `0.000` / `0.000` / `+1.000` / `+0.250` / `1.70 MB` | `4/4` | `0.598` |
| `707` | `812` (`17.28×`) / `1.000·0.939·0.969` (`0.000`) / `1.00` vs `0.00` | `0.914 → 0.986` (`22/3`) / `0.857 → 1.000` (`41/2`) / `1.000` | `1.000` / `0.000` / `0.050` / `+1.000` / `+0.250` / `1.70 MB` | `4/4` | `0.601` |
| `708` | `812` (`17.28×`) / `1.000·0.939·0.969` (`0.000`) / `1.00` vs `0.00` | `0.900 → 0.986` (`20/3`) / `0.857 → 1.000` (`42/2`) / `1.000` | `1.000` / `0.000` / `0.000` / `+1.000` / `+0.250` / `1.70 MB` | `4/4` | `0.577` |
| `709` | `812` (`17.28×`) / `1.000·0.939·0.969` (`0.000`) / `1.00` vs `0.00` | `0.929 → 1.000` (`19/2`) / `0.900 → 1.000` (`43/2`) / `1.000` | `1.000` / `0.000` / `0.000` / `+1.000` / `+0.250` / `1.70 MB` | `4/4` | `0.587` |
| `710` | `812` (`17.28×`) / `1.000·0.939·0.969` (`0.000`) / `1.00` vs `0.00` | `0.914 → 0.986` (`23/3`) / `0.871 → 1.000` (`43/1`) / `1.000` | `1.000` / `0.000` / `0.100` / `+1.000` / `+0.250` / `1.70 MB` | `4/4` | `0.591` |

### 4.2 Honest Root-Cause Diagnosis of the Narrow Single-Case Misses (`3/350` English, `1/350` Nonce)

1. **What Step L1 solidly established (`5/5`):**
   - Replacing `F8c`'s 7-regex/static-dict skin with frozen `ReadingSense v1` (`spacy-en-sm-syntax`, `ner` disabled, `0` word vectors) lifted real `CHILDES Eng-UK` coverage **`17.28×`** (`812` clean turns vs. `F8c`'s `47`), with **`1.000` audit precision / `0.939` recall / `0.000` distractor FP**, **`1.000` reversible `eq` diminutive resolution** (zero static alias dict), **`5/5` `0.000` raw-English vs. symbolic upper-bound gap** inside `1.70 MB` plastic core, and **`5/5` `4/4` Phase G readiness probes** (`variable binding`, `temporal STN`, `possessive kinship nonce`, `uncertainty → EVOI`).
   - Stripping all `274` lines of `en_core_web_sm`-specific OOV patches (preserved at commit `f25ebb0`) and replacing them with parser-agnostic **uncertainty-triggered syntactic delexicalization + reafferent paraphrase fallback** lifted closed-loop round-trip fidelity from **`0.917 → 0.991` (`347/350`)** on English and **`0.871 → 0.997` (`349/350`, `4/5` perfect `70/70`)** on unseen nonce words while rejecting **`100%` (`30/30`)** of corrupted hallucinations!
2. **Exact root causes of the remaining `1/70` misses (logged transparently without re-running `706–710`):**
   - **`L1b` English `AGGREGATE = 0.9` on `s707/s708/s710` (`3/350` intents):** When a 3-item Oxford-comma list had a confident-margin partial parse (`min_tag_margin >= 0.85` and `len(raw_frames) == 1` instead of `3`), `parse_utterance`'s delexicalization trigger (`min_tag_margin < 0.85 or len(raw_frames) == 0`) did not fire; because `LanguageRealizerV1` knows `len(intent.frames) == 3`, allowing the reafferent check to trigger delexicalization on a count mismatch (or multi-clause fallback) would cleanly close `3/3` without any parser-specific patch.
   - **`L1b` Nonce `s706 RECAST_KIND = 0.8` (`1/350`) & `L1c` Nonce `RECAST` on `s707/s710` (`1–2/20`):** Occasional procedurally generated nonce words produced a tokenization/surface mismatch under `delex` (`len(delex_raw.tokens) != len(raw_slate.tokens)` or a `RECAST` plural/singular inflection collision), leaving the raw parse active.
3. **Next unused seed:** **`711`** (for an optional tiny Step L1 follow-up or direct progression into **Step G.1 — `CLUTRR` + `StepGame`**).
