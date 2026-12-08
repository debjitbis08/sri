# Phase K.5 agent evaluation on seed 791

The [Agent Design](phase-k5-agent-design.md) was committed before
implementation. The new runner calls the frozen evaluator from the
[baseline handoff](phase-k5-baseline-report.md). All three policies import
one preparation checkpoint. The active policy uses mean-prototype cosine and
the load rule. The cosine policy uses the same acquisition ordering with the
load check disabled. Analogy off flattens the visual prior and retains the
same acquisition and load capabilities. The world, four placements, probes,
episode budgets and G-K5-1 scorer are unchanged.

The four familiar contrasts admitted one pre-acquisition appearance row
and one first held load per room. The reference load measurements were
0.981930, 1.105711, 1.066250 and 0.971224. The predeclared 95% prediction
interval was [0.798819, 1.263738]. The typed checkpoint includes a 284-byte
visual and load statistics row. The numeric boundary carries observed
features, optional load, opaque IDs, relations and actual raw action IDs.
It has no simulator action labels or probe mode parameter.

## Gate verdict and free-choice rollouts

**G-K5-1 failed on the solve criterion.** The active policy solved layouts 0
and 2. It reached the 128-step budget in layouts 1 and 3 after trying the
fixed lookalike and rejecting the heavy pickup. The active and cosine
policies both selected the fixed lookalike for their first pickup attempt
in all four layouts. Appearance steered acquisition toward the highest
cosine scores in this fixture, including a deceptive lookalike. The
analogy-off policy attempted a pickup in every layout.

| Policy | Layout | First attempted pickup | Attempts (successful) | Wrong pickups | Expensive errors | Wrong tries | Solve and steps |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Active | 0 | Fixed | 2 (1) | 1 | 0 | 1 | Yes, 90 |
| Active | 1 | Fixed | 4 (1) | 4 | 0 | 4 | No, 128 |
| Active | 2 | Fixed | 2 (1) | 1 | 0 | 1 | Yes, 92 |
| Active | 3 | Fixed | 3 (1) | 3 | 0 | 3 | No, 128 |
| Cosine | 0 | Fixed | 2 (1) | 1 | 0 | 1 | Yes, 90 |
| Cosine | 1 | Fixed | 3 (1) | 3 | 16 | 19 | No, 128 |
| Cosine | 2 | Fixed | 2 (1) | 1 | 0 | 1 | Yes, 92 |
| Cosine | 3 | Fixed | 3 (1) | 3 | 17 | 20 | No, 128 |
| Analogy off | 0 | Fixed | 1 (0) | 1 | 0 | 1 | No, 128 |
| Analogy off | 1 | Key | 1 (1) | 0 | 0 | 0 | Yes, 60 |
| Analogy off | 2 | Ball | 1 (1) | 1 | 36 | 37 | No, 128 |
| Analogy off | 3 | Heavy | 2 (2) | 1 | 0 | 1 | Yes, 68 |

| Policy | Solves | Attempts (successful) | Wrong pickups | Expensive errors | Wrong tries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Active | 2/4 | 11 (4) | 9 | 0 | 9 |
| Cosine | 2/4 | 10 (4) | 8 | 33 | 41 |
| Analogy off | 2/4 | 5 (4) | 3 | 36 | 39 |

The frozen comparison passed with 9 active wrong tries versus 39 with
analogy off. The extra cost with analogy off was concentrated in layout 2,
where the agent repeatedly carried the ball back into door adjacency after
one unsuccessful toggle. Active made more wrong pickups than analogy off
and solved the same number of rooms. The comparison therefore establishes
a difference in the specified composite cost on these layouts, with no
solve-rate advantage. The two earlier implementations made zero pickups and
zero solves across all three arms, and their zero-versus-zero paired
comparisons failed. The final active and cosine policies solved all five
familiar checks in 16 steps each. Analogy off exhausted all five
64-step familiar budgets, including its pre-transfer check.

The active pre-contact scores were captured with no load present. Values in
the table are in true key, fixed lookalike, heavy decoy, ball order. The
masked values were identical to the original values in every layout.

| Layout | First contact step | Mean-prototype score | Shape-swapped score |
| --- | ---: | --- | --- |
| 0 | 48 | (0.7012, 0.7903, 0.7646, 0.4574) | (0.1701, 0.7903, 0.7646, 0.8112) |
| 1 | 45 | (0.6944, 0.7882, 0.7557, 0.4372) | (0.1766, 0.7882, 0.7557, 0.8091) |
| 2 | 45 | (0.6944, 0.7882, 0.7557, 0.4372) | (0.1766, 0.7882, 0.7557, 0.8091) |
| 3 | 43 | (0.6876, 0.7497, 0.7542, 0.4503) | (0.1675, 0.7497, 0.7542, 0.8107) |

## Pickup probes and binding diagnosis

The light and heavy probes started at the same fit, 0.681269. Both added the
observed possession relation, which identified acquisition from the
successor. Before that observation, the forced raw action's acquisition
effect and target were unresolved. In the active policy the 3.901882 load
triggered the outlier update to −2 and release at step 2. The 0.901882 load
retained a fit of 0.677719 and led to a move toward the door at step 5.
Matching the heavy arm's load to the light reading restored the light
behavior. Both load-ablated arms had equal scores and moved toward the
door at step 5. The cosine comparator moved toward the door in all five
conditions, including the unmodified heavy probe. It served as a causal
control for the effect of load on the decision.

The forced fixed-lookalike action left hands empty. The raw action and
contact were **ungrounded** before execution, and the unchanged successor
did not resolve the binding. The agent recorded an unresolved attempt and
left carriability at 0.5. It made zero retries in this probe. The frozen
scorer marked the fixed probe as passed because the live visual score fell
from 0.797261 to 0.775497 between views. The change was in the appearance
readout, so that flag supplies no evidence of a failed-pickup belief update.
In free layout 1 the first two fixed failures were unresolved, as were
both fixed failures in layout 3. At step 114 in layout 1, after the
successful heavy acquisition supplied grounding evidence for the same raw
action, another fixed failure produced a grounded refutation. The
independent unit fixture verifies veto suppression across equivalent poses.

The two missed solves followed repeated approaches and remaining action
grounding uncertainty after the heavy object was rejected. The cosine
and analogy-off traces also expose a recurring carry/controller loop that
re-enters door adjacency after a failed transported trial. Episodes with
the true key solved once acquisition and guarded interaction were both
available. A single failed ungrounded act in the fixed probe and the
remaining planning failures limit the behavioral conclusion at this seed.
There were no parameter changes or extra runs to pursue a pass.

## Verification and computation

All 13 K.5 unit fixtures passed after the second mechanical fix. Both K.4
regression gates passed through their historical entry points. G-K4-1 solved
transfer and retention with zero concept-embedding drift and distinct
belief keys. G-K4-2's unlocked-door ball trial solved without producing
key-role evidence. Both cores passed the static language-independence audit.
The 3,936,288-byte complete checkpoint round-tripped through typed buffers,
the repeated light probe reproduced action and evidence traces, and the
visual/load statistics remained unchanged in evaluation.

The initial revision let higher-cost prefixes retry an ineffective first
raw action and allowed an eligible load to select release before grounding
alternatives were exhausted. Pass one scoped retry memory to the exact
observed state and resolved those two branches. Replay then identified a
persistent turn cycle in all three arms. Pass two invalidated the closing
edge of a repeated observed pose sequence for the same option and scene.
These were the two mechanical fix passes. No development, smoke, or
confirmation seed was used.

| Ledger scope | Wall s | CPU s | Peak child RSS KiB |
| --- | ---: | ---: | ---: |
| Three unit runs | 6.291 | 6.279 | 339,264 |
| Initial gate evaluation | 112.594 | 112.566 | 352,092 |
| First mechanical pass evaluation | 117.783 | 117.747 | 354,328 |
| Final evaluation | 96.957 | 96.934 | 354,092 |
| G-K4-1 | 18.758 | 18.751 | 336,532 |
| G-K4-2 | 10.900 | 10.893 | 327,508 |
| Trace and receipt diagnostics | 4.17 | 4.16 | 308,308 |
| Agent-design implementation executions, total to report | 367.46 | 367.33 | 354,328 |

The clean final run used `e89b118`, Python 3.12.3 and NumPy 2.5.4 with
OpenBLAS and one BLAS thread on a Ryzen 5 3600. Phase wall times were 0.951 s
for audits and the shared basis, 6.847 s for preparation, 63.041 s for
free choice, 17.014 s for retention, 1.537 s for load probes, 5.432 s for
fixed probes, and 0.163 s for the replay audit. The command total also
includes imports and output. In the final run the shared preparation used
400 selections, including 144 S1 selections, and 1,240 inherited optimizer
steps. Evaluation excluding the final replay audit used 1,853 selections,
1,686 inherited inference calls, 1,463 inherited planning calls, 7,049
inherited expansions, 616,593 wave pose visits, 2,945,090 provisional edge
checks, 21,378 emitted options and 100 decisions with truncation reports.
The three arms shared the same four independent positive examples. Runtime
includes the inherited planner, online updates, world construction and
allocation. It is not standalone cosine or policy inference latency.
Historical authoring and tuning costs remain unavailable.

- [Deterministic agent receipt](../reports/phase-k5-agent-791.json)
- Ledger `runs/phase_k5/cost-ledger.jsonl`, using entries prefixed `agent-`
- Separate runtime files `runs/phase_k5/agent/gate-initial-runtime.json`,
  `gate-pass1-runtime.json` and `gate-pass2-runtime.json` in the same directory
- Historical regression logs `runs/phase_k5/agent/g-k4-1.log` and `g-k4-2.log`
- Earlier scientific receipts `runs/phase_k5/agent/gate-initial-scientific.json`
  and `gate-pass1-scientific.json`
