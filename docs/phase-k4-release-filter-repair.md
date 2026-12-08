# Phase K.4 | release-probe filter repair (predicted releases stay probeable)

> **Not adopted (2026-12-08).** The user rejected this candidate. It was replaced by layout-keyed tried bookkeeping:
> [phase-k4-layout-keyed-tried.md](phase-k4-layout-keyed-tried.md). The code changes described below were discarded.

**Date:** 2026-12-08. **Base:** `d4d1da9` (core identical to `a2e7267`, SHA-256 `42bad6c2…`). **Repaired core:** SHA-256
`7ed37432677355f8c440878e1cfe4a53ed13b05f0a4d0c59c3b8efe9b1bd35df` (concatenated `src/phase_k4_core/*.py`).

This is one targeted repair, within the repository's fix-pass limit. Its evidence comes from gate seed 791 and the unit
fixtures only. **No seed in 801–810 was run.** The 804 R1a losses, the adapted-MLP gains and the R2a/R3b declines remain
open. The defect being repaired was diagnosed in [phase-k4-r1a-regression-diagnosis.md](phase-k4-r1a-regression-diagnosis.md).

## 1. Where the release labels came from

Script: `experiments/k4_release_label_trace.py`. It replays the 791 R1a fixture (S1 teaching, R1a episode 0, then
episode 1) through the normal entry point. At every step where the agent carries an item, it prints the evidence behind
each `EF_DROP` label on the carried prototype.

The decisive step is **step 11 of episode 1**: the agent holds the key (prototype 6) and faces the locked door.

| action (canonical verb) | label | evidence source | applies to | local context (action, key) | action ever observed releasing in this scope |
| --- | --- | --- | --- | --- | --- |
| a0 (drop) | `EF_DROP` | entity-analogy prediction in `_analogy_ix_rules`, case 0 | (a0, partner = carried key) | none | no |
| a1 (toggle) | `EF_DROP` | the same prediction | (a1, carried key) | none | no |
| a2 (no-op) | `EF_DROP` | the same prediction | (a2, carried key) | none | no |

All three labels come from one rule. The prediction is made for every *unbound unary verb*, provided all of these hold:

- a unary verb is already bound to acquire (a3 = pick);
- no unary verb is yet bound to release;
- `expected_beta[B_ACQ] ≥ 0.45` (here B_ACQ = 1.000; B_DROP = 0.001);
- `need_drop_k` holds (B_V1 = 0.001).

This is the documented behaviour: the release affordance is spread over the unmapped verb slots until a real state change
binds one verb. **No release by any verb had been observed.** In the post-fix trace, a0 becomes locally bound only after
the step-13 floor drop: its context counts become (1 success, 1 failure) with effect `EF_DROP`. The predictions on a1 and
a2 then disappear, because `bound_u[EF_DROP]` now holds.

**Assigning the label is not the defect.** The prediction is a deliberate planning hypothesis, and once an observation
binds a verb it is withdrawn. The defect is in the R3a filter in `PL.ix_untried`: it treated *any* `EF_DROP` type as a
verb "already bound as the release". A predicted-only label therefore excluded a1 (toggle), the door-opening probe, while
the agent still had no evidence that a1 releases anything.

## 2. Change

- **`planner.Ctx.ix_pred`**, a new array of shape (raw action, prototype). It marks `EF_DROP` types that are predictions
  only. The default is all-false, so a context that sets `ix_type` directly keeps the previous meaning.
- **`api._release_observed`.** It flags the raw actions of scope `s` that have a causal context with at least one success
  and an `EF_DROP` effect. This is the same evidence `_analogy_ix_rules` uses to bind a verb (`a_eff`).
- **`_build_ctx`** sets `ix_pred = (ix_type == EF_DROP) & ~release_observed`. `ix_pred` is included in the context
  fingerprint.
- **`PL.ix_untried`.** The release term becomes
  `releases = carrying & (ix_type[a, carried] == EF_DROP) & ~ix_pred[a, carried]`. A verb observed to release stays
  excluded from entity-directed probes, which protects against the doorway trap. A verb whose release type is only
  predicted is probed like any other untried verb.

The change adds no threshold and no verb, object or seed rule. Label assignment, the filter's floor and purposeful
passes, pair exclusions and every other path are unchanged. Persistent state is unchanged too: `ix_pred` is per context,
so checkpoints stay byte-compatible.

**New test:** `test_predicted_release_is_still_probed_onto_an_entity`.

1. An observed release (`ix_pred` false) is not untried against the passage.
2. With `ix_pred` set for the same action and partner, the verb is untried.
3. Once tried, it is no longer untried.

The test fails on the unrepaired core (`d4d1da9`, `AssertionError: False is not true` on the predicted case) and passes
after the repair.

## 3. Verification (normal agent entry point)

### 3.1 Decisive 791 fixture: R1a episode 1 with the budget cut

Script: `experiments/k4_r1a_release_budget.py`. Every run uses the same agent state: S1 teaching, then R1a episode 0.

| budget | pre-fix (`58cb675`) | post-fix (`a2e7267`) | repaired |
| --- | --- | --- | --- |
| 37 (native) | solved, 18 steps, 1 pickup | solved, 26 steps, 2 pickups | **solved, 18 steps, 1 pickup** |
| **18** | solved, 18 | timeout | **solved, 18** |
| 19–25 | solved, 18 | timeout | solved, 18 |
| 26–30 | solved, 18 | solved, 26 | solved, 18 |

**The decision at step 11 is restored.** The repaired trace (`experiments/k4_r1a_gate_trace.py`) shows the agent holding
the key and facing the locked door:

- The untried set is {0, 1, 2, 3}; a0, a1 and a2 still carry predicted `EF_DROP` types.
- Step 11: the agent probes a0 (drop onto the door; no effect).
- Step 12: it probes a1 (toggle), and the door opens.
- Step 13: it follows the goal plan.

The drop-and-pick-up-again detour of the post-fix code (drop at 13, pick up again at 18) is gone. Every traced R1a
fixture episode (0, 1, 2, 4) is now step-for-step identical to the pre-fix trace.

### 3.2 Doorway trap

`test_bound_release_is_not_probed_onto_a_passable_entity` is unchanged and passes. A release that has been observed is
still not probed into an open passage, other verbs still probe it, and purposeful placement onto free floor still works.

### 3.3 G-K4-3

- **Gate result:** passed. Solved with `keys_picked = [1]` (key_B only) and 0 wrong-key pickups. The receipt of the
  previous fix pass had [1, 1].
- **Episode 2 action sequence:** identical, step for step, to the pre-fix trace. Shown as step:canonical action:
  - 0–3: forward, while searching for an untried interaction;
  - 4: turn;
  - **5: pick up key_B**;
  - 6–8: turn, forward, turn, while searching;
  - **9: toggle door 0 with the key** (it opens at step 10);
  - 10–18: navigate;
  - **19: toggle door 1** (it opens at step 20);
  - 20–27: goal plan to the goal.
- **Episode 1** (the coupled episode) is also identical to pre-fix. The coupled seal happens, and the episode fails by
  design.

### 3.4 G-K4-4

- **Gate result:** passed, with `beats_primitive = true`. The options arm is unchanged: certified, 22 steps, 1 pickup.
- **Primitive arm:** it still times out (64 steps, 11 pickups), with the same trajectory as the post-fix code.
  - At step 32 it holds an item and faces another. The release verb a0 there *has* an observed release in this scope
    (`ix_pred` false), so it remains excluded from the entity-directed probe, as intended.
  - That saves one wasted drop onto an occupied cell. The rest of the timed-out episode then shifts by a step and fits
    two more pick/drop cycles.
- The historical pickup count (9) is not an acceptance criterion.

### 3.5 Suite, audit, gates

| check | result |
| --- | --- |
| `tests.test_phase_k4_dev` (80 tests: 79 existing + 1 new) | OK |
| `experiments/k4_static_check.py` | 0 problems |
| six startup gates on 791 (`k4_fix_gates release-filter-repair`) | G-K4-1 … G-K4-6 all pass |

- **Gate receipt.** The new receipt is `runs/phase_k4_dev/gates-791-release-filter-repair{,-runtime}.json`. The only
  field that differs from `gates-791-r3a-r1c-fix.json` is `G-K4-3.keys_picked`, which goes from [1, 1] to [1].
- **Gate runner.** `experiments/k4_fix_gates.py` now takes an optional receipt tag. Without a tag it writes the same
  files as before.
- **Existing receipts.** `gates-791.json`, `gates-791-r3a-r1c-fix.json` and `unit-tests.json` were checked by SHA-256
  and are unchanged.
- **Tests and thresholds.** No existing test or threshold was changed.

## 4. Cost (nondeterministic)

All commands went through the K.4 cost ledger, labels `relfix-*`.

| label | commands | wall s | CPU s | peak RSS KiB |
| --- | --- | --- | --- | --- |
| `relfix-label-trace` | 2 | 8.9 | 10.4 | 315,228 |
| `relfix-tests-targeted` | 1 | 3.6 | 4.4 | 409,452 |
| `relfix-release-budget` | 1 | 21.7 | 22.2 | 319,640 |
| `relfix-gate-trace` | 1 | 104.1 | 104.4 | 345,284 |
| `relfix-compare` | 1 | < 0.1 | < 0.1 | 14,000 |
| `relfix-unit-tests` | 1 | 12.1 | 12.9 | 410,576 |
| `relfix-static-check` | 1 | 1.8 | 3.4 | 97,580 |
| `relfix-gates` (791) | 1 | 239.6 | 246.6 | 451,132 |
| `relfix-mutation-check` | 1 | 4.2 | 5.0 | 412,228 |
| **total** | **10** | **396.1** | **409.3** | |

## 5. Remaining uncertainty

- **A predicted release can still be probed into an open doorway.** If no verb has ever been observed to release in the
  scope, the predicted release verbs are probed against entities, and that includes an open doorway. This is the
  intended distinction (the agent does not yet have evidence about the release action), but it reopens the doorway trap
  in that case. Whether the 803 R3a trap occurred with an observed or a predicted release was never measured.
- **Planning still uses predicted releases.** Label assignment is unchanged, so the planner still models predicted
  releases as drops onto free loci until a verb is bound. Only the exploration predicate changed.
- **No development seed was run.** The effect on 802–804, including R3a, where the original filter helped, is unknown.
- **Still open, regardless of this result:** the 804 R1a losses (episodes 8, 10, 11), the adapted-MLP R1a gains, and
  the R2a/R3b declines. The fixture shows a mechanism, not the 804 cause.
