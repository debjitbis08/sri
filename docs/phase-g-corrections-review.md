# Phase G corrections review — 2026-12-01

Reviewed revision `e3f3ea9`, following the [original review](phase-g-independent-review.md).
Scope: G2-v2 (A+B) and the subsequent unified-agent Scope C. This is a retrospective
code/evidence audit; existing implementations, contracts and results are unchanged.
Local findings below are based on inspected code and reports, with interpretation
explicitly distinguished from empirical verification. No new novelty claim is made.

## Assessment

Substantial implementation corrections address several original findings. In
particular, the BabyAI parsing metric, official Alchemy execution, oracle search,
and actual macro use are materially better. The evidence now supports a retained
modular agent with learned task-specific components and some shared facilities.
It still does not demonstrate a common learned representation responsible for
general competence across these benchmarks. Some Scope C descriptions introduce
new overclaims, especially around CHILDES and continual learning.

## Corrections verified by inspection and tests

- `plan_exact_signature` includes `loc_hint` and precedence. The grounder predicts
  location and the planner applies it. The old location-metric counterexample is
  now covered by a regression test. Full English parsing is reported below 100%.
- Grid action IDs, passability and conditional tool transforms are induced from
  interventions. ID permutation is a useful additional control. This fixes the
  previous direct lookup of key-door mechanics; it does not remove all structural
  assumptions about a grid world or its observation schema.
- Macro chains are learned, looked up and executed. The evaluation compares actual
  search expansions. Negative per-seed expansion savings are retained as failures.
- Alchemy executes the local official `SymbolicAlchemy` source, with a cached
  level construction path tested against the official factory. Compatibility shims
  are present, so "untouched" describes the environment source rather than an
  entirely unmodified dependency stack. Existing differential tests compare
  initial observations/chemistry plus a dip and a deposit on three seeds; they do
  not exhaustively verify every transition or episode.
- The oracle now enumerates simple paths, prunes resource-dominated plans, and
  jointly allocates potions and a step budget across stones. Removing cycles is
  justified for static deterministic chemistry with nonnegative resource costs
  and reward at deposit. An independent exhaustive search agreed on 36 reduced
  trial/budget cases (12 seeds; budgets 3, 5, 7; first five available potions).
- Clarification now uses egocentrically collected candidates, actual grounded
  verbs, verb-corruption tests and unambiguous negative controls. Topological-sort
  and explore-then-plan comparisons were added.
- Scope C retains readers and learned mechanics together, genuinely uses the
  core's meta-rules, and genuinely trains/scores DynamicViews3Core on its L1
  fixture. The old completely idle-core criticism no longer applies literally.
- Pre-run code/contract commits exist. All listed executable source hashes match
  the current files. Failures remain explicitly rejected: G2v2a 3/5, U3 4/5,
  U4 3/5. Separate RSS, frozen parser size and dev-smoke timing are reported.

## Remaining findings

### High: Scope C's CHILDES stage is a hand-authored fixture, with training-set AUC

`UnifiedPhaseGAgent.train_stage_l1_childes` (line 823) does not load the CHILDES
corpus or the previous L1 retained state. It constructs 22 named concepts, random
perceptual vectors, nine explicit taxonomy edges, nine authored utterances and
explicit negative examples. Four diminutive pairs are directly supplied to
`propose_eq`, despite a nearby comment saying "zero static alias dict". Encoding
those pairs in a loop still supplies the answers.

`eval_stage_l1_childes` scores exactly the positive/negative triples just used in
training (lines 969–970). AUC 1.000 establishes fitting those examples, not held-out
generalization or real CHILDES competence. The symbolic inference checks can be
useful integration tests; the stage should be named accordingly. Scope C does not
yet substantiate its claim of carrying the actual L1 CHILDES benchmark through
the retained agent.

### High: Sharing and retention are narrower than claimed

There is a real retained container, shared rule storage, and a shared compiler.
However, CLUTRR and StepGame have separately fitted readers; BabyAI has its own
grounder and mechanics; Alchemy learns per-episode tables. DynamicViews3Core is
consolidated only in the initial fixture. Later tasks do not train their knowledge
into it or query its learned scores to solve their benchmarks. Domain relation
IDs and macro signatures are explicitly separated. This is a modular integration
result, not a demonstration of cross-domain transfer through shared learned
parameters.

The seven retention deltas compare aggregate accuracies/AUC, not per-example
predictions or state equality. Equal accuracy can conceal exchanged errors.
Moreover, preserving separately stored models that later tasks do not update is
not a strong catastrophic-forgetting test. Rename the current result as
"no measured aggregate regression after sequential modular integration" and
test interference under updates to shared learned state before making the
stronger continual-learning claim.

A concrete wiring discrepancy remains: Scope C's runner calls
`run_honest_babyai_evoi_suite` (line 336), which creates its own bridge, realizer,
EVOI controller and planner (`phase_g2_v2_core.py`, lines 1938–1945). It does not
use `agent.core.evoi`, `agent.realizer` or the shared compiler. Alchemy really
does receive the shared controller/compiler. Thus the statement that all BabyAI
clarification and Alchemy run through those same retained instances is false.

### Medium: Stronger baselines still do not isolate the advertised mechanisms

The Alchemy explore-then-plan baseline probes only in trials 1–2, lacks displacement
generalization, lacks ridge value estimation, and does not update its transition
table from later planned actions. The full agent differs on several dimensions
at once. Its reported gain cannot be attributed specifically to EVOI or macro
compilation. Use a matched learned world model and planner with a simple probing
policy, plus compiler on/off, for that attribution.

The revised EVOI inputs are state-dependent, but remain a heuristic surrogate:
fixed 0.95/0.05 observation likelihoods, a pooled move-rate estimate and hand-set
future-gain/risk multipliers. This is not a posterior over the actual chemistry.
The alternate reward experiment is useful but changes offset and bonus while
retaining coefficients `(1,1,1)` and the underlying transition family.

The clarification suite scans a room, resets, then executes each arm from the
initial state. It charges question cost but does not incorporate the scan cost
into net utility. Its gain over always-ask is expected from avoiding unnecessary
questions on the constructed negative controls. An ask-iff-multiple-candidates
baseline is still absent. This remains a useful bounded interface test, not an
open-ended dialogue or calibrated information-value benchmark.

### Medium: Cumulative memory accounting remains incomplete

`cumulative_plastic_bytes_breakdown` counts compiler skills using
`16 + 4 * chain_length`. The skill class's own `persistent_bytes()` counts
`64 + 8 * chain_length`, plus boundary examples and variation rules. The cumulative
counter also omits compiler candidate history and indexes. The algebra counter
returns only vector bytes while retaining `inv_map` and `pt2rel`. Alchemy's local
counter omits `sig_to_val`, `potion_dval` and other state. The retained L1 triple
lists and mapping metadata are not explicitly accounted for either.

These omissions do not establish that a complete packed representation exceeds
5 MiB; substantial margin may remain. They do mean 3.54–3.55 MB is not a verified
complete retained-state size. Provide a complete state inventory and actual
serialized deployment artifact, separating rebuildable indexes and scratch
workspace from sufficient statistics/history. Process memory is already honestly
reported separately (maximum worker RSS about 1,232 MiB).

Dev-smoke totals are now present but manually passed through command arguments.
The G2-v2 contract says its smoke runtime receipt is committed, whereas that file
is absent from the tracked files in this revision. The totals are reported costs,
not independently reconstructable evidence of all selection/tuning attempts.

### Lower priority: several technical descriptions are still too strong

- `GeneralAxisAlgebraCore` is generalized within product sign-lattices, not
  arbitrary relation algebras. Its identity search nests loops over `z`, `r`, and
  `ri`: worst-case O(R^3), not the advertised O(R^2), plus reading input triples.
- The shared grid planner's "exact optimal-length guard" accepts chains of length
  at most Manhattan distance plus one. That inequality is not a proof of shortest
  action length with orientation and obstacles. It is a bounded-length heuristic.
- Alchemy feeds synthetic `expansions=max(8, len(executed)*5)` into the utility-gated
  compiler, rather than measured search savings. Actual recipe use is real; its
  promotion utility should be labeled as a heuristic estimate.
- "Zero hardcoded rules" remains too broad. Fixed compass conventions, egocentric
  location half-planes, displacement-based transition models and sign-lattice
  structure are supplied inductive assumptions. Learning their labels or parameters
  is valuable, but does not amount to learning those structures from scratch.

## Verification

- Nine new G2-v2/Scope C tests passed (20.565 seconds, unittest timing).
- Nineteen related reading/realizer and original G1/G2 tests passed (2.840 seconds).
- Thirty-six independent exhaustive oracle comparisons passed (0.398 seconds
  excluding interpreter/import startup).
- A full in-memory replay of Scope C seed 726 matched the entire stored scientific
  result exactly, without overwriting reports. Invocation wall time was 201.763
  seconds; runner CPU time was 201.487 seconds and peak RSS was 1,250.61 MiB.

These checks validate selected implementation behavior, not the scientific
interpretation of every passing contract. The remaining confirmation seeds were
not independently rerun. This review does not reopen or retune frozen results.

## Required next evidence

First correct the CHILDES/AUC labels, shared-instance wiring claims and complete
state accounting. Then run the actual L1 retained corpus workload, matched
mechanism ablations, and a test in which learning on later tasks changes a
shared representation while earlier held-out performance is retained. The
current corrections justify greater confidence in the specialist engineering;
they do not yet close the generality and continual-learning questions.
