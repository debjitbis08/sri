# Phase K.7 Milestone 1 — World L1 Stage 0 Oracle & Stage 1 Baseline Report

Gate seed `832`, 2026-12-09. Scope is the frozen [K.7 Milestone 1 World L1 and Gate Contract](phase-k7-l1-world-gate-contract.md).
All runs executed single-threaded on CPU through [k7_cost_ledger.py](../experiments/k7_cost_ledger.py) and are logged in
[cost-ledger.jsonl](../runs/phase_k7/cost-ledger.jsonl).

- **Deterministic scientific receipt:** [l1-baseline-832.json](../runs/phase_k7/l1-baseline-832.json)
- **Separate runtime receipt:** [l1-baseline-832-runtime.json](../runs/phase_k7/l1-baseline-832-runtime.json)

---

## 1. Unit-Test Verification (Gate Seed `832`)

All `7/7` unit tests in [test_phase_k7_l1_world.py](../tests/test_phase_k7_l1_world.py) passed (`0.033 s` test runtime, `2.125 s` ledger wall), verifying:
- Run-scoped shared opaque lexicon (`16` tokens from `101..116`, `0` = pad) is identical within a seed and freshly permuted across seeds;
- Zero absolute spatial coordinates (`dims == [0]`, `cont.shape == (1, 0)`);
- Strict T1 teaching-channel isolation (`ctrl_goal` available to the embodied controller only when `goal_visible == 1`, zeroed when `goal_visible == 0`, never exposed in `LearnerEpisodeFeedback`);
- Ordered-event scoring rejects wrong-order executions of identical event multisets (`[FWD, FWD, TL]` fails `[TL, FWD, FWD]`);
- Timeouts and omitted `L1_DONE` actions always count as failures;
- **Identical initial observations** (`disc`, `cont`, `acts`, hidden `(x, y, ori)`) and **disjoint accepted event traces** with identical token multisets on all `8/8` minimal-contrast pairs *(note: the initial test run caught and replaced a degenerate same-verb pair `FWD 2 then FWD 1` vs. `FWD 1 then FWD 2` whose traces both expanded to `[FWD, FWD, FWD]`)*;
- Strict T1 exclusion of held-out `(verb × 3)` combinations and cross-context clause slots (`BWD` absent from 2-clause, `TL` absent from clause 2, `TR` absent from clause 1).

---

## 2. Stage 0 Oracle Executor Validation (Gate Seed `832`)

The frozen embodied executor (`execute_opaque_clauses`, using a K.6-style clause-local additive counter with reset on clause boundary) was driven directly by evaluator-generated numeric `ctrl_goal` on all `36` T1 episodes and all `4` evaluation strata:

| Stratum | `n` | Solved | Solve Rate | Timeouts |
|---|---:|---:|---:|---:|
| T1 controller trajectories | 36 | 36 | `1.000` | 0 |
| `grounding` | 12 | 12 | `1.000` | 0 |
| `minimal_pairs` (both-correct / single-member) | 8 pairs (16 eps) | 8 / 16 | `1.000` / `1.000` | 0 |
| `heldout_verb_count` | 6 | 6 | `1.000` | 0 |
| `cross_context_holdout` | 8 | 8 | `1.000` | 0 |

**Conclusion:** The L1 skill interface (clause-local counter reset, turn counting, ordered event-trace scoring) is `100%` executable by the frozen controller across every planned fixture.

---

## 3. Stage 1 Shortcut-Baseline Results (Gate Seed `832`)

All Stage 1 baselines were trained strictly on the `36` T1 `LearnerEpisodeFeedback(tokens, realized_event_trace, solved)` records (zero access to `ctrl_goal`) and evaluated language-only (`goal_visible = 0`).

For `minimal_pairs`, both **both-correct pair accuracy** and **single-member accuracy** are reported separately. Under identical initial observations and disjoint accepted traces, any deterministic order-blind policy has `0.000` both-correct pair accuracy; stochastic uniform choice between the two disjoint executions has `0.500` single-member / `0.250` both-correct chance.

| Baseline | `grounding` (`n=12`) | `minimal_pairs` both-correct (`n=8`) | `minimal_pairs` single-member (`n=16`) | Seq / Count pairs (`4` / `4`) | `heldout_verb_count` (`n=6`) | `cross_context_holdout` (`n=8`) |
|---|---:|---:|---:|---:|---:|---:|
| **`bag_of_words_l1`** | `1.000` (12/12) | **`0.000`** (0/8) | `0.0625` (1/16) | 0 / 0 | `0.000` (0/6) | `0.000` (0/8) |
| **`phrase_memorizer_l1`** | `1.000` (12/12) | **`0.000`** (0/8) | `0.0625` (1/16) | 0 / 0 | `0.000` (0/6) | `0.000` (0/8) |
| **`ordered_template_joint_l1`** | `0.833` (10/12) | `0.250` (2/8) | `0.500` (8/16) | 0 / 2 | `0.000` (0/6) | **`0.000`** (0/8) |
| **`ordered_template_factored_l1`** | `1.000` (12/12) | `0.375` (3/8) | `0.625` (10/16) | 0 / 3 | `1.000` (6/6) | **`0.000`** (0/8) |

### Diagnostic Findings
1. **Order-blind & lookup baselines defeated:** Both `bag_of_words_l1` and `phrase_memorizer_l1` score **`0.000`** both-correct on `minimal_pairs`, `0.000` on `heldout_verb_count`, and `0.000` on `cross_context_holdout`.
2. **Strong factored ordered-template baseline cleanly isolated:** `ordered_template_factored_l1` (keyed on `(seq_len, conn_pos, offset)` with independent verb and count heads) is genuinely strong—achieving `1.000` on `grounding`, `1.000` on 1-clause `heldout_verb_count`, and `3/4` on count-attachment pairs where both verbs appeared in those slots in T1—yet collapses to **`0.000` (0/8)** on `cross_context_holdout` and **`0/4`** on sequence-order minimal pairs. Passing `G-K7-1` therefore requires sharing learned lexical bindings across 1-clause, clause-1, and clause-2 structural positions.
3. **Same-verb 2-clause trace-merging note:** In T1, `[(FWD, 2), (FWD, 1)]` produces a single contiguous run of `3` `FWD` events, so run-length trace compression merges it into 1 run `(FWD, 3)`. That explains why `ordered_template_joint_l1` dropped `2/12` on `grounding` (missing clause 2 on same-verb `FWD then FWD` pairs). A compositional learner (or explicit clause-boundary event / distinct-verb T1 templates) should account for this cleanly.

---

## 4. Measured Computation (Cost Ledger)

All Milestone 1 runs executed single-threaded on CPU (`OPENBLAS_NUM_THREADS=1`, `workers=1`, `threads=1`) and are recorded in [cost-ledger.jsonl](../runs/phase_k7/cost-ledger.jsonl):

| Label | Status | Wall s | CPU s | Peak child RSS KiB |
|---|---:|---:|---:|---:|
| `k7-l1-world-units` (caught degenerate pair 8) | 1 | `2.104` | `1.934` | `291,116` |
| `k7-l1-world-units` (7/7 pass) | 0 | `2.125` | `1.951` | `290,688` |
| `k7-l1-stage1-baseline` (gate seed 832) | 0 | `2.052` | `1.881` | `290,696` |
| **Total (3 ledgered runs)** | — | **`6.281`** | **`5.766`** | **`291,116`** |

**Next handoff:** Extend the frozen world contract to **Milestone 2 (World L2 & World L3)** with Stage 0 oracle positive controls over all 4 `(shape × load)` targets and Stage 1 baselines, or proceed directly to L1 agent design first if preferred.
