# Plan: Language Recognition (`ReadingSense`) and Faithful Language Generation

**Status:** Plan, 2026-12-01. **Not a frozen contract or an implemented architecture; no runs executed.**  
**Scope:** Extends [sense integration plan](sense-integration-plan.md) (`src/senses.py`) and upgrades Phase F Stage 2's [OneWayLexicalSkin](../experiments/phase_f_stage2_core.py) (`F8c`, [Phase F boundary checkpoint](phase-f-boundary-checkpoint.md)) into (1) a reusable, replaceable, zero-LLM **peripheral reading sense (`ReadingSense`)** for natural-language recognition, and (2) a **closed-loop faithful language generator (`LanguageRealizer`)** acting strictly as an output interface over `UnifiedCoreV0`. Bridges closed Phase F ("Child World", `seeds 656–705`) into real conversational **CHILDES** coverage and **Phase G (Tier B)** external agency benchmarks (`CLUTRR`, `StepGame`, `BabyAI`). Connects to [personal small intelligence direction §1.2, §5 & §8.2](personal-small-intelligence-direction.md) and [completed core vs. language models](completed-core-versus-language-models.md).

Evidence tags follow repository convention ([literature review](literature-review.md)):
- **[read]**: measured in a linked report, boundary checkpoint, or results file in this repository;
- **[derived]**: follows from definitions, code inspection, algebra, or counting stated here;
- **[familiar]**: established method or benchmark from computational linguistics / NLG (to be reviewed from primary sources in [prior work](prior-work.md) before freezing any contract);
- **[hypothesis]**: an untested architectural mechanism or expected behavior.

---

## 1. Motivation & Honest Gap After Phase F (`F8c`)

In Phase F Stage 2 (`F8c`, `seeds 696–700`), `OneWayLexicalSkin` confirmed the core architectural firewall on real **CHILDES Eng-UK** transcripts **[read]** ([phase-f-stage2-closure-contract.md](phase-f-stage2-closure-contract.md)):
- Only string-free `SpeechActFrame` structs (`subj_id, rel_id, obj_id, polarity, modality, speaker_tier`) enter `UnifiedCoreV0`;
- Round-trip serialization `read(write(f)) == f` achieved `1.000` (`5/5` seeds) with `0.0` skin-deletion / nonce-symbol invariance delta inside `2,184 B`.

However, code inspection of `OneWayLexicalSkin` ([phase_f_stage2_core.py](../experiments/phase_f_stage2_core.py)) shows four deliberate simplifications that block unrestricted **CHILDES** dialogues and **Phase G** (`CLUTRR`, `StepGame`, `BabyAI`) **[derived]**:
1. **Regex-bound surface coverage:** `parse_natural_childes_turn` relies on 7 hand-written English regexes and caller-supplied relation IDs, matching `47 / 27,701` (`0.17%`) real CHILDES turns.
2. **Static alias/plural lookup:** Diminutives (`doggy -> dog`) and plurals (`birds -> bird`) sit in a static Python dictionary rather than coming from general morphological lemmatization + `ReversibleQuotientManager` (`eq`).
3. **No nested modifiers or multi-clause temporal/coref structure:** Bag-of-nouns tail scanning cannot separate `"put the red ball next to the blue box"` from `"put the blue ball next to the red box"`, parse `"open X after you pick up Y"` (`BabyAI`), or extract multi-sentence narrative chains with possessive pronouns (`"Alice went to the park with her son Bob"`, `CLUTRR`).
4. **Template-only output:** `write(f)` uses 5 single-clause format strings (`"usually bird can fly."`), lacking agreement, pronominal anaphora, clause coordination, or natural contrastive phrasing.

Per [sense integration plan](sense-integration-plan.md) (*"Senses are not this project's differentiator. Where other projects have solved perception, reuse their solution"*), we solve recognition by wrapping an established **structural syntactic/frame parser** behind a replaceable sense interface—while strictly enforcing **Rule #0 (zero LLM world-knowledge smuggling)** ([Phase F direction §4.1](phase-f-real-world-integration-direction.md#41-rule-0-zero-llm-smuggled-world-knowledge-derived)).

---

## 2. Part 1 — Language Recognition (`ReadingSense`)

### 2.1 Interface Distinction: `ParseSlate` Instead of a Single Vector (`[derived]`)

In [src/senses.py](../src/senses.py), object-level senses (`dinov2-s` for sight, `mel-spec-128` for hearing) map one image or audio clip to one fixed-width `float32` vector inside `Joint`. A sentence is already a **composite scene of multiple entities, modifiers, predicates, and temporal/logical operators**: squashing a whole sentence into one dense `384`-d sentence embedding destroys variable binding (`red ball in blue box` vs. `blue ball in red box`), drops multi-hop narrative edges, and (if backed by BERT/MiniLM) smuggles Wikipedia world facts into vector geometry **[derived]**.

`ReadingSense` therefore shares `SenseModel`'s governance metadata (`name`, `licence`, `WEIGHTS`, `SHA256`, CPU seconds/input) while emitting a structured, core-agnostic **`ParseSlate`** per utterance or multi-sentence passage:
- **`mentions`:** Surface entity spans with morphological lemmas, determiner/number tags, unary modifier tokens (`amod`, `compound` $\to$ `Track 1c` domain filters like `color="red" ∧ kind="key"`), and local coreference cluster candidates (`"her"`, `"it"`, `"they"`).
- **`frames`:** Candidate predicate-argument tuples `(pred_lemma, arg0_mention, arg1_mention, prep_or_role, polarity, modality)` attributed to the speaker's privilege tier (`Tier 0/1/2`).
- **`discourse_edges`:** Inter-clause temporal/logical relations (`mark="after" | "before" | "then"` $\to$ `E1c` `STN` constraints $t_a < t_b$; `conj`; conditional `"if"`).
- **`parse_uncertainty`:** Parser arc/label margin + alternative attachments when syntactic ambiguity is high (e.g., prepositional-phrase attachment), allowing `UnifiedCoreV0` (`Track 1c` + `C1` EVOI) to disambiguate against visual context or ask a clarifying question rather than silently picking a wrong parse.

Content lemmas (`"whale"`, `"son"`, `"open"`, `"dax"`) cross the boundary as **uninterpreted lexical tokens** mapped to `UnifiedCoreV0` handles: all taxonomic inheritance, kinship composition (`mother ∘ brother = uncle`), belief revision, and action planning execute 100% inside the `< 5 MB` plastic core.

### 2.2 `ReadingSense v1` Selection & Pure-PyTorch Wrapping (`[familiar, hypothesis]`)

| Candidate Family | Licence & Footprint | Pros / Cons for `ReadingSense v1` | Decision |
|---|---|---|---|
| **Pretrained MLM Sentence Embedders** (`BERT`, `MiniLM`) | Apache-2.0, `90–440 MB` | Loses variable binding; bakes encyclopedic facts into weights (violates Rule #0). | **Reject** |
| **LM-Backed Seq2Seq AMR / SRL** (`AMRBart`, RoBERTa-SRL) | Apache-2.0 / MIT, `~500 MB` | Strong semantic roles, but heavy on single-thread CPU and carries MLM factual priors. | **Defer (`v2` candidate only with strict nonce audit)** |
| **Non-LLM Char/Morph + Biaffine Universal Dependencies (UD) Parser** (`[familiar]` Dozat & Manning 2017; Stanford `Stanza` UD `Apache-2.0` or `spaCy` `en_core_web_sm` `MIT`) | **Apache-2.0 / MIT (`clear`)**, `~12–35 MB` frozen peripheral, `< 2 ms/sent` on 1 CPU thread | Trained strictly on treebank syntax (~12k UD sentences), **zero factual QA or LM pretraining**; outputs lemmas, POS, `nsubj`/`obj`/`obl`/`nmod:poss`, negation, `conj`, and `advcl`/`mark` (`"after"`). Parses `"Alice went with her dax Bob"` identically to `"Alice went with her son Bob"`. | **Adopt for `v1`** |

Following [dinov2_frozen.py](../experiments/dinov2_frozen.py):
- Implement the inference network in pure PyTorch (`experiments/ud_reading_frozen.py`), loading official Apache-2.0 / MIT checkpoint tensors with `weights_only=True` and pinned `SHA256` verification in [src/senses.py](../src/senses.py) (zero heavy third-party NLP framework required at runtime, or explicitly isolated behind the `SenseModel` wrapper with audited `Licence(status='clear')`).
- Pair the frozen UD graph with a compact, deterministic **UD-to-`ParseSlate` converter** (~150–200 lines) covering active/passive voice (`nsubj` vs. `nsubj:pass` + `obl:agent`), copular generics, prepositional nominals (`obl` + `case`), possessives + appositives (`"her son Bob"`), negation (`advmod="not"`), and temporal clauses (`mark="after"/"before"`).

### 2.3 Generalization Scope & Zero-Drift Upgrade Path (`ReadingSense v1 → v2`) (`[derived, hypothesis]`)

- **Where `v1` (UD + deterministic projector) generalizes without retuning:** Arbitrary open/nonce vocabulary, morphological inflections, nested noun-phrase modifiers, prepositional chains, passives, negation, and temporal subordinators across clean English (`CHILDES`, `BabyAI`, `CLUTRR`, `StepGame`).
- **Known ceiling requiring a future `v2` swap:**
  1. *Syntax-to-event-role divergence:* Converses and nominalizations (`"Alice bought X from Bob"` vs. `"Bob sold Alice X"` vs. `"Alice's purchase of X"`) have distinct UD trees despite shared event roles *(note: `FactLevelMetaRuleEngine` can still align `buy` and `sell` inside the core via `inverse_of`, while complex nominalizations/light verbs motivate semantic role labeling)*;
  2. *Pragmatic ellipsis & world-coupled coreference:* Conversational fragments (`"Not the red one — behind the door"`) and Winograd-style pronouns (`"Drop the glass on the tile and it'll break"`, which requires `ParseSlate` to pass both candidate referents to `UnifiedCoreV0`'s `fragile(glass)` knowledge);
  3. *Noisy unpunctuated speech/OCR.*
- **Zero-drift `v1 → v2` upgrade property `[derived]`:** Unlike upgrading a visual vector encoder (`dinov2-s → dinov2-b` in [sense integration plan Step 6](sense-integration-plan.md), where stored `384`-d keys drift when the backbone changes), **`ReadingSense` stores zero parser hidden vectors in memory**. Because `UnifiedCoreV0` and `Gate 2` store symbolic entity/relation handles and provenance-tagged beliefs, swapping `ReadingSense v1` (UD) for a stronger `ReadingSense v2` (e.g., an Apache-2.0 AMR / PropBank SRL model) later produces **`0.0` backward-compatibility drift** on existing memories.

---

## 3. Part 2 — Faithful Language Generation (`LanguageRealizer`)

Per [completed core vs. language models](completed-core-versus-language-models.md) (*"A text generator could then be one output interface"*), generation is an **output actuator**, not a world model. `UnifiedCoreV0` determines *what* is true, false, `UNKNOWN`, `DISPUTED`, cited, or asked (`CommunicativeIntent` = ordered `SpeechActFrame`s / plan steps + discourse relation) *before* surface realization begins.

### 3.1 Two-Stage Realizer Progression (`[familiar, hypothesis]`)

1. **Stage 1 (`v1`, Immediate — Phase F/G): Deterministic Compositional Grammar Realizer (`< 50 KB`, `0` neural params):**
   - Upgrades `OneWayLexicalSkin.write` into a compact morphological + clause-combining realizer (`[familiar]` `SimpleNLG` / Grammatical Framework style, ~250 lines of deterministic Python):
     - Morphological inflection (singular/plural nouns, 3rd-person/plural verb agreement, `a` vs. `an`, auxiliary `do/does not`);
     - Aggregation & coordination (`"elephants have ears, legs, and a trunk"` from 3 `has_part` frames);
     - Contrastive realization (`"birds usually fly, but penguins never fly"` from default + override frames);
     - Pronominal anaphora (`"it"` / `"they"` on repeated subject handles within a turn);
     - Targeted EVOI questions (`"Does a dax swim?"`, `"Which red object should I open: the box or the door?"`).
   - **Guarantee:** Zero hallucination by construction, microsecond CPU latency, `bit_exact = True`.

2. **Stage 2 (`v2`, Optional Future Interface Polish): Small Frozen Data-to-Text Model + Reafferent Self-Check:**
   - When fluid multi-sentence prose is needed for human-facing dialogue, reuse a compact, permissively licensed (`Apache-2.0`) **structured-triples-to-text** model (`[familiar]` `WebNLG` / `DART` data-to-text architecture, e.g., quantized CPU `T5-small`, `~60–120 MB` frozen peripheral).
   - **Closed-loop reafferent faithfulness gate (`[derived, hypothesis]`):** Before emitting any neural candidate utterance $u = \text{Generate}(\mathcal{F})$, pass $u$ back through `ReadingSense(u)` and compute the frame belief-set diff against intent $\mathcal{F}$:
     $$\text{Frames}\bigl(\text{ReadingSense}(u)\bigr) == \mathcal{F}$$
     If $u$ introduces any ungrounded claim, swaps arguments, or drops negation/modality (`not`, `sometimes`, `disputed`), $u$ is rejected and the realizer falls back deterministically to Stage 1—combining fluent surface phrasing with hard symbolic faithfulness.
   - User-specific phrasing/terminology preferences (`"use 'workspace' instead of 'repo'"`, conciseness) live in **Gate 2** (`< 5 KB`), requiring zero generator fine-tuning.

---

## 4. Mandatory Controls, Anti-Smuggling Audits & Computation Accounting

Every contract using `ReadingSense` and `LanguageRealizer` must follow [computation reporting](computation-reporting.md) and [literature review](literature-review.md):

1. **Literature gate before contract freeze:** Record primary sources, licences, and known failure modes in [prior work](prior-work.md) covering Universal Dependencies (Nivre et al. 2016/2020), deep biaffine dependency parsing (Dozat & Manning 2017), PropBank/AMR semantic parsing (Palmer et al. 2005; Banarescu et al. 2013), deterministic realization (`SimpleNLG`, Gatt & Reiter 2009; Grammatical Framework, Ranta 2004), and structured data-to-text fidelity (`WebNLG`, Gardent et al. 2017).
2. **Three mandatory experimental controls:**
   - **Pre-parsed symbolic upper bound** (e.g., `Graph-CLUTRR` / `AST-BabyAI` alongside raw-text `ReadingSense` runs, isolating reading errors from core reasoning errors per [completed core vs. language models](completed-core-versus-language-models.md));
   - **Nonce-word / bijective content-symbol randomization** (`"son" → "dax"`, `"sister" → "blicket"`, or novel compound nouns) verifying that relational induction and multi-hop accuracy come from `UnifiedCoreV0`, not pretrained lexical associations;
   - **Closed-loop round-trip check:** `ReadingSense(LanguageRealizer.write(F)) == F` across generated statements, contrastive explanations, and EVOI questions.
3. **Separated peripheral vs. plastic accounting:**
   - Report frozen `ReadingSense` parameter count, disk bytes, `SHA256`, `Licence`, and CPU `ms/sentence` separately from `UnifiedCoreV0`'s `< 5 MB` plastic budget, with deterministic `.json.gz` scientific outputs and separate `-runtime.json` receipts on single-thread pinned CPU workers (`bit_exact = True`).

---

## 5. Recommended Execution Order (`Seeds 706+`, Dev Smoke on `520`)

With Phase F closed through `seed = 705` ([Phase F boundary checkpoint](phase-f-boundary-checkpoint.md)), execute in four clean steps so each new failure surface is isolated before combining with the next:

1. **Step L1 — `ReadingSense v1` + `LanguageRealizer v1` on Real `CHILDES Eng-UK` (`Phase F → G` Language Bridge):**
   - Wrap and licence-audit the frozen UD reading sense + Stage 1 compositional realizer; test on the full `27,701`-turn `CHILDES Eng-UK` corpus (`data/phase_f/childes-enguk`), measuring parsed turn yield (`10×+` over `F8c`'s `47` regex turns), parse precision on audited samples, lemmatized + `eq` alias/recast resolution, `ReadingSense(write(F)) == F` round-trip fidelity, and nonce-noun invariance—with zero RL/gridworld confounds.
2. **Step G.1 — Multi-Hop Narrative & Spatial Reading (`CLUTRR` + `StepGame`):**
   - Stress-test multi-sentence `ReadingSense` + pronoun coreference directly into `Track 1c` Horn saturation + `FactLevelMetaRuleEngine` (`CLUTRR`, training on $k = 2, 3$ hops $\to$ testing zero-shot on $k = 4 \dots 10$) and `E1c` `SE(2)`/STN loop closure (`StepGame`, $k = 1 \dots 10$ spatial hops), reporting both raw-text and nonce-randomized relation arms against `Graph-CLUTRR`.
3. **Step G.2 — Language-Guided Interactive Agency & Tool Discovery (`BabyAI` + `Alchemy`):**
   - Connect `ReadingSense` noun-phrase CSP filters, action frames, and `"after"/"then"` `STN` constraints to `IDA*-TT` planning, `A1/B1` causal/tool probing, `C1` EVOI clarifying questions, and `D1/D2` Gate 1 skill compilation across `BabyAI` curriculum levels and latent-chemistry tool worlds.
4. **Step G.3 — Non-Linguistic Few-Shot Abstraction Capstone (`ARC-AGI-1` & `ARC-AGI-2`):**
   - Test pure `2–4` shot visual/spatial object individuation, $D_4/\text{SE}(2)$ symmetries (`E1a`), containment/topology (`E1b`), and compositional operator synthesis (`Track 1a` + `D2`) under `< 5 MB` plastic core storage.
