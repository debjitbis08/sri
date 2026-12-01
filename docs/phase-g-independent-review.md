# Phase G evidence review — 2026-12-01

Review of repository revision `b866857`, covering L1, G1 and G2. This is a
retrospective audit, not a new confirmation contract. Frozen reports and contracts
are unchanged. Evidence labels below distinguish inspected code/results from
interpretation and external literature.

## Assessment

The work demonstrates useful small specialist solvers and learned language
interfaces. It does not yet demonstrate one small, domain-rule-free learning
system responsible for all the benchmark performance. Several G2 descriptions
overstate what the implementation measures. Reproducibility is evidence that the
scores are real under this harness; it does not validate the scientific claims.

## Findings from code inspection [read]

1. **G2 does not exercise the UnifiedCoreV0 instance in solving tasks.**
   `phase_g2_contract.py` constructs `agent_core` at line 128 and subsequently
   uses it only for `persistent_bytes_breakdown` at line 377. BabyAI and Alchemy
   run separate specialized agents. Reuse of STN and EVOI utilities is real, but
   this is not evidence of integrated learning or transfer through that core.

2. **Zero hardcoded domain rules is too broad.**
   `phase_g2_core.py` explicitly handles before/after ordering, `next to`,
   walkable object types, and matching-color keys for locked doors. Alchemy's
   inferred model explicitly encodes reward progression by 2 and the 1-to-15
   bonus transition, plus cube-transition geometry. Learning word-to-ID mappings
   and episode-specific potion displacements does not remove these supplied
   semantics. Hashing lexical features changes representation, not information.

3. **BabyAI exact parsing excludes location semantics.**
   `_subgoal_sig` compares five action/object/color fields and omits `loc_hint`
   and precedence edges. The grounder trims relative-location phrases. The
   planner never reads `loc_hint`, even in the AST arm. Consequently 100% on
   this metric and zero AST performance gap do not establish complete parsing.
   The contract itself reports failures on location-dependent PickupLoc tasks.

4. **BabyAI macro counts do not demonstrate learned compilation.**
   Five skill names are initialized in the constructor. The `use_macros`
   branches increment counters; their underlying procedures still execute with
   the flag disabled. On seed 520, GoToLocal, Unlock and PutNextLocal each solved
   with identical step counts with the flag on/off (2, 13, 15 respectively),
   while macro counts changed to zero. This is a smoke diagnostic, not a new
   benchmark estimate. Alchemy has a separate, actual recipe cache; this finding
   should not be generalized to that implementation.

5. **The Alchemy evaluation is a custom simulator using official types.**
   `OfficialAlchemyEpisode` imports official chemistry types, builds its own
   transition tables, samples trial contents and exposes perceived coordinates
   and rewards. It does not execute the official SymbolicAlchemy environment.
   Equivalence of distributions, observations, actions and reward accounting
   requires differential testing before labeling scores official benchmark
   results. This is not evidence that its chemistry is necessarily incorrect.

6. **The Alchemy oracle is a known-model heuristic, not a proven upper bound.**
   `eval_alchemy_oracle` uses `_plan_alchemy_trial`, which limits path depth to
   four and repeatedly chooses the largest single-stone improvement. It does
   not exhaustively optimize joint allocation of potions. Percentage of this
   oracle is not percentage of optimal performance. The attribution of the
   entire residual gap to information acquisition is unsupported without an
   analysis separating planning and learning errors.

7. **Ablations do not isolate several advertised mechanisms.**
   BabyAI's greedy arm removes exploration, unlocking and search together.
   The temporal ablation executes left-to-right; a simple topological sort is
   absent. Alchemy's passive arm starts with no learned transitions and cannot
   actively discover them. Its EVOI inputs are a fixed two-hypothesis model with
   hand-set costs and future gains, not a posterior over actual chemistries.
   Compare with simple explore-then-plan and always-ask policies before crediting
   sophisticated decision mechanisms for their gains.

8. **Clarification is a scaffolded test.**
   The ambiguity suite inspects the full grid to construct options, obtains
   the intended target from the AST, and supplies a simulated truthful answer.
   Its question frame always uses `open`, even for go-to/pickup tasks. Round-trip
   agreement with that frame does not establish faithfulness to the task action.
   The main navigation planner's partial-observation boundary is a separate issue.

9. **Resource claims refer to selected persistent payloads.**
   The reports disclose a 9.08 MB frozen parser and worker peak RSS of 315 MiB
   (G2) and 1560 MiB (G1). The 1.59/2.73 MB figures are not total process memory.
   For example, BabyAI skill bytes are estimated as five headers times 64 bytes;
   Alchemy uses packed-size arithmetic for Python containers. G2 does not retain
   G1 readers in its integrated budget. Confirmation runtime files do not contain
   total development/selection/tuning cost, so end-to-end efficiency is unproven.

## What remains valuable [read, derived]

- G1 distinguishes graph CLUTRR (99.39%) from raw text (65.53–66.58%); the latter
  is the relevant language result, with a substantial remaining error rate.
- StepGame's reported perfect performance on sampled rectified clean/noisy tasks
  supports low-hop learning plus structural extrapolation in this task family.
- L1 improves selected CHILDES extraction to 812 of 27,701 turns (about 2.9%);
  its precision/recall audit uses 36 gold utterances, not the whole corpus.
- L1b, L1c and G1d failures are explicitly preserved. This is useful evidence of
  reporting discipline, despite overstated interpretation elsewhere.
- Fresh seeds and nonce retraining are useful controls within a fixed task
  family. They do not establish transfer to new task families or removal of
  structural priors. CLUTRR seeds also reuse the same fixed test stories.

## Prior work and comparison boundaries

Search date: 2026-12-01. Queries included `BabyAI bot expert planner benchmark
2019`, `Alchemy benchmark symbolic ideal observer bot Wang 2021`, `StepGame
symbolic reasoning 100% ASP Li Hogg Cohn 2024`, and targeted Soar/CTP searches.

- **BabyAI [abstract]:** the original platform already supplies a heuristic
  expert to simulate a teacher. A programmed planner's high success is not an
  unprecedented result. The original expert's information access must be matched
  before a quantitative comparison.
  <https://arxiv.org/abs/1810.08272>
- **Alchemy [read: table 1 and section 3.4 excerpts]:** the original paper reports
  ideal observer 284.4, oracle 288.5, and random heuristic 145.7 over 1,000
  episodes. Thus strong symbolic inference is established prior work. These
  numbers cannot be directly ranked against this custom harness, whose random
  arm is also materially different. The ideal observer uses a supplied task
  prior; it is not evidence for assumption-free learning or equal resource cost.
  <https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/a3f390d88e4c41f2747bfa2f1b5f87db-Paper-round2.pdf>
- **CTP [abstract]:** Conditional Theorem Provers demonstrated CLUTRR
  generalization from smaller to larger graphs. The setting does not establish
  equivalent raw-text accuracy or resource use for this project.
  <https://proceedings.mlr.press/v119/minervini20a.html>
- **Soar [read: official overview]:** reusable cognitive architectures combining
  memory, learning, symbolic representations and problem solving across tasks
  have a long history. This supplies architectural precedent, not evidence of
  matching all these benchmarks under a 5 MB budget.
  <https://soar.eecs.umich.edu/home/About/>

## Verification and next evidence needed

Eight existing G1/G2 unit tests passed (unittest reported 2.057 seconds).
An in-memory replay of G2 seed 716 matched the entire stored scientific result
exactly (12.382 seconds including this invocation's setup); no report was
overwritten. The location-signature omission was independently demonstrated
using two plans differing only in `loc_hint`. These are narrow audit checks;
L1 and the complete G1/G2 confirmation suites were not rerun.

Before expanding claims, correct the metric and naming issues in a new audit
contract; differentially test Alchemy against the official environment; measure
simple competent symbolic baselines under matched information and costs; and
run a single retained agent across all tasks with explicit adapter boundaries.
Freeze it before evaluating a genuinely new task family. Existing results
justify further engineering, not a claim of demonstrated general intelligence.
