# Phase K.4 Step (a) | `R3a` / `R1c` mechanical fix pass

**Date:** 2026-12-08
**Base commit:** `58cb675` (core unchanged since `9bbc6a1`)
**Inputs:** [phase-k4-step-a-r3a-r1c-diagnosis.md](phase-k4-step-a-r3a-r1c-diagnosis.md) (treated as hypotheses),
saved receipts `runs/phase_k4_dev/step-a-80{2,3,4}.json.gz`
**Governing rules:** [AGENTS.md](../AGENTS.md), [computation-reporting.md](computation-reporting.md),
[language-independent-architecture.md](language-independent-architecture.md)

The R3a and R1c failure mechanisms were reproduced and fixed on small deterministic fixtures (synthetic seed `12345`) and
checked with the K.4 unit suite, the static audits and the six startup gates on seed `791`. **No development seed
(`801–804`) was run. Smoke and confirmation seeds (`805–810`) were not touched.** This document makes no claim that
development-seed results improve. The receipts were only read.

Sha-256 of the concatenated `src/phase_k4_core/*.py` (sorted by name): before `e54ef874…133c`, after `42bad6c2…b880`.
The Step-(a) artifacts are unchanged: receipts, `gates-791.json`, `unit-tests.json`, the diagnosis and the results
document. The new gate receipts are in separate files (§6).

---

## 1. Receipt corrections (read-only check)

`experiments/k4_fix_receipt_check.py` prints per-episode solves, belief expansions and fallback steps from the saved
receipts.

| Diagnosis claim | Receipt | Correction |
| --- | --- | --- |
| 804 `K.4 full` R3a: after the first solve, episodes 2–11 expand exactly one belief node per step | `belief = [1172, 2019, 55, 57, 68, 57, 62, 64, 62, 1796, 55, 55]`, `budget = [55, 55, 55, 57, 68, 57, 62, 64, 62, 72, 55, 55]` | 9 of the 10 episodes collapse to one node per step. **Episode 9 expanded 1,796 nodes and still failed.** It had 19 fallback steps, against 43–56 in the others. |
| 803: "every `use_entity_analogy = 1` arm" produces the same collapse | 11 arms have R3a results, all `0/12` | **All 11 failed, including `no_entity_analogy_ablation`.** Entity-analogy dilution therefore cannot be the common cause on 803. The belief sequences also differ: `K.4 full` reads `313, 340, …` and `Physical only` reads `313, 288, …`. |

Other receipt facts the fixes rely on:
- On 802, the `K.4 full` R1c control episodes 7–9 each have `ctl = [0, 1, 15, …, 2 at Q_GOAL]`: 15 wait steps, 1 probe and 2 goal steps.
- On 803, `K.4 full` R1c episode 9 has 0 goal supplies.

## 2. Mechanisms reproduced, and the fixes

A fixture "fails before" when it was run on an unmodified `HEAD` worktree with only the new test file copied in (ledger
label `fix-repro-pre-fix-head`). All six new regressions failed there.

### 2.1 R3a causal screening: two carriers on one target (diagnosis Bug R3a‑1, part 1)

- **Reproduced.** A context with an empty-handed failure, a success carrying `h_A` and a success carrying `h_B`:
  `Causal.separable()` tested only single-literal guards, so it returned `False` and `unexplained()` returned `True`.
  `_local_rule` already plans this context with the carried-prototype set {`h_A`, `h_B`}, so the two functions disagreed.
  The `True` result triggered V2 latent-setter screening.
- **Fix** (`causal.py`). `separable()` now also accepts the carried-prototype set of the successes as a guard. The set
  guard applies when every success carried something and no failure carried a prototype that ever succeeded. This is the
  explanation the planner already uses.
- **Test** `test_two_carriers_explain_target_until_a_carrier_fails`:
  - Two carriers make the context separable.
  - A later failure carrying `h_A` reopens screening (`unexplained = True`).
  - It stays closed when an entity-state guard still separates the outcomes.
  - A successful empty-handed attempt keeps the set guard out.

### 2.2 R3a trial exclusions (diagnosis Bug R3a‑1, part 2)

- **Reproduced.** In `_controller`, a competing PROVISIONAL row (`G_PICK`, door) set `forbid[G_PICK] = True`. That flag
  banned the verb on every partner, keys included. The fixture saw `_forbid.any() == True`. Confounded unary rows were
  never excluded at all, because they only matched a named partner. The planner's `forbid` mask is applied per action at
  every node, so a node-dependent target could not be expressed.
- **Fix** (`api.py`, `planner.py`). Trial and confounded exclusions are now (raw action, partner prototype) pairs
  (`_forbid_pair`, `ctx.forbid_pair`).
  - `planner.partner_proto` gives the partner an action reaches from a node, using the same rule as `_observe_ix`:
    the named partner, else the entity at the locus, else the carried entity for a known release onto a free locus.
  - `successors` invalidates excluded pairs per node, so a unary verb is blocked only at nodes whose locus holds the
    excluded partner.
  - `ix_untried` skips excluded pairs.
  - Real-step selectors (`_probe_action`, `_local_gen_probe`, `_move_to_unknown`, `_explore_kin`, `_random_known`,
    `_dyna_legal`, `_wait_action`, `_ix_novel_here`) use `_fb(ctx)`, the same test evaluated at the real node.
  - The pairs are part of `_ctx_version` and `_dyna_model_ver`, so cached contexts and Option-BRTDP memos change when
    trial restrictions change.
- **Tests.**
  - `test_excluded_pair_blocks_only_that_partner_at_each_node`: `pick` stays valid on prototype 3. After one planner
    move whose locus holds prototype 5 it is invalid. `ix_untried` agrees. Partner attribution is checked with an empty
    hand, with a carried release, and for a non-release verb.
  - `test_controller_scopes_trial_exclusions_to_pairs_and_invalidates_caches`, on a grid scope:
    - there is no action-wide ban;
    - (`pick`, B) is excluded and (`pick`, A) is not;
    - the target pair and the scheduled candidate pair stay allowed;
    - lifting the trial rebuilds the context and changes the model-version key.

### 2.3 R1c control attempt and recovery (diagnosis Bug R1c‑2)

- **Reproduced.** The fixture has a kinematic prefix, then `take`, a failed `process`, `act(sw_inert)`, `act(sw_true)`
  and a successful `process`. `sw_true` is set IDENTIFIED (3, 3, 0, 3). `sw_inert` is set PROVISIONAL at (3, 3, 0, 0),
  meaning its active trials succeeded because the identified setter was also executed. On the original code
  (`experiments/k4_fix_r1c_trace.py`, label `fix-r1c-trace-head`):
  - the control withholds both setters while `ix_need(process)` still requires the IDENTIFIED bit;
  - the planner supplies **0** goal actions;
  - all 18 steps are probes, the episode is unsolved, and no control outcome is recorded.

  This matches the shape of 803 episode 9.
- **Fix** (`api.py` `_build_ctx`). While an unfinished control trial is pending, only the scheduled event (target
  action, target partner prototype) drops its V2 `need` bits. Its carry guard (`ix_ok`) and its locus or partner
  conditions are unchanged. Ordinary planning gets the learned bits back as soon as `trial_done` is set, because the
  context version includes the trial state.
- **Post-trial recovery** (`select`). Once this episode's trial attempt is done, a feasible `XT_GOAL` plan is consulted
  before the generalisation probe and the optional kinematic-closure probes. If no plan exists, ordinary selection runs
  unchanged. This addresses the "exploit flip" of 803 episode 6 and 802 episodes 7–9.
- **Test** `test_control_attempt_runs_without_withheld_identified_setter_then_recovers`, through the normal `select`
  path. Fixed trace: `take`, 10 waits, `process` at `t = t_ref = 11` holding the reagent (fails), then `act(sw_inert)`,
  `act(sw_true)`, `process`.
  - The episode is solved in 15 steps.
  - The candidate's counts go from (3, 3, 0, 0) to (3, 3, 0, 1): counted once.
  - The IDENTIFIED row collects no outcome.

### 2.4 R1c timing (diagnosis Bug R1c‑1)

- **Trace.** `t_ref` is the step index of a target success. It is registered in `_end_causal` → `add_candidate` and is
  the minimum over a ring of 8. The same 0-based index is used in:
  - `_wait_action`, which holds the target while `EP_STEPS < t_ref`;
  - `_observe_ix` → `_trial_outcome`, which counts the first matched attempt at `t ≥ t_ref` once per episode via
    `trial_seen`, with the carry condition `success_carry` held;
  - trial completion (`trial_done`).

  **There is no off-by-one or unit inconsistency.** The defect is that nothing checks the budget. Seed 802 registered
  `t_ref = 16` in an 18-step episode, leaving 1 step after the control attempt for a 2-step recovery.
- **Rule kept.** Active and control attempts are both matched at `t ≥ t_ref`, where `t_ref` is the earliest observed
  target success. This preserves matching for clock-driven effects: the R3c lever regression (`gate_t = 6`) still
  becomes CONFOUNDED.
- **Fix** (`_trial_feasible`, `_schedule_trial`). A trial is scheduled only if its matched attempt fits the budget,
  `t_ref + 1 ≤ budget`. A control must also leave room for the shortest recovery the causal rows imply: one step per
  withheld setter that ordinary planning will need (IDENTIFIED setters plus PROVISIONAL candidates, at least 1), plus
  the target. If no trial is feasible, the episode runs ordinarily.
  - An attempt with `t < t_ref`, or without the carry condition, counts no evidence.
  - An ordinary success is still screened, and its earlier step joins the candidate's `t_ref` ring. That lowers
    `t_ref`, so a later control becomes feasible.
- **Checkpoint compatibility.** The timing representation (`st_tref`, `st_tn`) is unchanged, and no persistent array
  was added. The new fields (`_forbid_pair`, `_fbn`) are episode-local, so checkpoints are byte-compatible and the
  persistence and round-trip tests pass.
- **Test** `test_control_trial_timing_feasible_and_insufficient_budget`:
  - `t_ref = 11`, budget 18: a control is scheduled; `process` is first attempted at exactly 11; n0 rises by 1; the
    episode is solved within `t_ref + 3`.
  - `t_ref = 16`, budget 18: no control is scheduled. The ordinary success at `t < 16` adds no trial evidence and lowers
    `t_ref`. The next episode schedules the control, solves, and counts n0 once.
  - In both cases an attempt without the carry condition at `t ≥ t_ref` counts nothing.

### 2.5 R3a seed‑803 exploration

- **Reproduced at the exploration-predicate level** (`PL.ix_untried`, used by both `_explore_ix` and the `XT_IX`
  breadth-first query). Carrying an item while facing a passable entity (an open doorway), the verb already bound as
  the item's release counted as an untried entity-directed probe. The world accepts a drop onto an open doorway, which
  blocks the passage, while the planner models releases onto free loci only.
- **Fix** (`ix_untried`). A verb bound as the release of the carried prototype is not an entity-directed probe.
  Releases stay with the floor and purposeful passes.
  - An unbound verb is still probed against entities, and other verbs (e.g. `pick`) still probe the passage.
  - Purposeful placement onto free floor still works.
  - `test_planner_relocates_carryable_doorway_obstacle` (obstacle relocation) still passes.
- **Retry handling: confirmed, not changed.** A successful pickup key stays "tried" (`_retry_mask` keeps successes), so
  exploration never re-picks an item it left in a passage. Retrieval belongs to the goal planner's obstacle
  relocation. The test pins this behaviour.
- **Not shown:** that this trap causes the 803 collapse. The `no_entity_analogy` arm also fails 0/12 (§1), and the full
  803 trajectory was not replayed.
- **Alignment ranking (`_align_to_bank`, `kin_scene`)** was not changed. The code defines a pure-kinematic scene as
  "no arity-2 action", so every unary grid scene ranks interactive bank entries last. No isolated fixture was built to
  show that this ordering produces a wrong alignment or plan, so it stays a hypothesis.
- **Analogy scoring: an isolated fixture shows the concept-count dependence; not changed.**
  `experiments/k4_fix_analogy_dilution.py` places one mutable concept among R − 1 non-matching ones, with the prototype
  matching it at visual logit L. E[`B_MUT`] falls with R:
  - L = 4: 0.586 at R = 4, 0.474 at R = 7, **0.398 at R = 10** (fails the 0.45 cutoff);
  - L ≥ 5 passes at every R tested.

  This is the documented uniform-concept-prior behaviour (`l_null = L_NULL + ln R`). The concept-count normalisation
  regression (equal logits) is preserved and passes. Changing it would mean retuning a prior or a threshold, which
  [AGENTS.md](../AGENTS.md) reserves for an explicit decision. The 803 logits of `door_2` were not measured.

### 2.6 Pre-commit verification of the regressions

**Pre-fix failures.** The final test file was re-run on a fresh `HEAD` worktree (`58cb675`, core unmodified; ledger
label `fix-repro-pre-fix-head`, second run). All six tests fail with `AssertionError` at the assertion that encodes
their mechanism. None fails on a missing attribute or name.

| Test | Failing assertion on the original code | Mechanism it shows |
| --- | --- | --- |
| `test_two_carriers_…` | `separable(i)` is `False` with two successful carriers | single-literal guards only (§2.1) |
| `test_excluded_pair_…` | `valid2[pick]` stays `True` at the node whose locus holds the excluded partner | no node-level pair check (§2.2) |
| `test_controller_scopes_…` | `_forbid.any()` is `True` | action-wide ban (§2.2) |
| `test_bound_release_…` | `ix_untried(only=drop)` is `True` facing the passage while carrying | release probed onto an entity (§2.5) |
| `test_control_attempt_…` | the first `process` is attempted with an empty hand | no goal supply during the control, so probes reach `process` first. The trace (`fix-r1c-trace-head`) shows 0 goal supplies and 18 probes (§2.3). This assertion detects the deadlock indirectly. |
| `test_control_trial_timing_…` (`t_ref = 16`) | the episode is not solved | the control is scheduled at 16 with no room to recover (§2.4). The feasible `t_ref = 11` subtest passes on the original code, as expected. |

**The two corrected assertions.** The script `experiments/k4_fix_mutation_check.sh` (label `fix-mutation-check`) applies
one mutation at a time to a copy of the fixed core. Every mutation must make its test fail.

| Mutation | Caught by |
| --- | --- |
| M1: every verb is excluded from entity probes while carrying (over-broad release filter) | the corrected assertion `ix_untried(only=pick)` is `True` at the passage (line 1402) |
| M2: any verb, not only a known release, reaches the carried entity | the corrected release-attribution assertions (line 1354) |
| M3: the carried fallback ignores both the carry and the release conditions | line 1354 |
| M4: no carried fallback at all | line 1353 (a release while carrying reaches the carried prototype) |

The unmutated core passes both tests. The empty-hand assertion (`partner_proto = −1`) cannot be broken by M3, because an
empty hand has no entity index to fall back to. It documents the case and is not a mutation detector.

### 2.7 G-K4-3 and G-K4-4 pickup changes (gate evidence only)

What the receipts record: `gates-791.json` (Step (a), `9bbc6a1`) against `gates-791-r3a-r1c-fix.json` (this pass).
Neither run has a step-level trace, and the older trace logs in `runs/phase_k4_dev/` predate both.

- **G-K4-3.** `keys_picked` is the list of item indices picked in the second R3a episode after the coupled override. It
  changed from `[1]` to `[1, 1]`.
  - Established: `key_B` (index 1) was picked twice, so it was released or relocated once in between. `key_A` was never
    picked (`wrong_key_pickups = 0`). The coupled effect still happened, and the episode was still solved.
  - Every other G-K4-3 field is unchanged: V2 key separation, the three setter regimes, and the prompt role reversal.
  - Not established: the step count, the reason for the release, or which controller chose it. The gate does not
    record steps.
- **G-K4-4.** Only the *primitive* comparison arm changed: `pickups` went from 9 to 11. It is unsolved at 64/64 steps in
  both runs, and its `first_plan_info`, `bare_door_toggles` and `first_root_options` are identical. The options arm is
  identical: solved in 22 steps with 1 pickup and certified. `beats_primitive` is still `True`.
  - Established: the change appears after the first plan, inside an arm that fails either way.
  - Not established: which steps differ.

**Flag: both changes are unexplained.** They come from this pass's behaviour changes, because the gate code and seed
are unchanged and the core hash differs only by these edits. Candidate paths are not verified:
- the pair-scoped exclusions, which allow `pick` on partners other than the excluded one;
- the release-probe filter, which changes which exploration probes are available;
- the R3a separability change, which alters V2 screening after the first episode.

Attributing the extra pickups would need a step-level trace of G-K4-3 and the G-K4-4 primitive arm on seed 791, on both
cores. That was not run in this pass.

## 3. Generality and tuning discipline

All changes are domain-independent array operations on contexts, prototypes and loci. No threshold, gate or existing
test was relaxed, and no world-specific step count was added: the recovery bound is computed from causal rows. Two
assertions in the new tests were corrected before they first passed. Both had stated wrong facts about the fixture: an
untried `pick` on the passage, and an entity at the `drop` locus.

**Fix-pass accounting:**
- Initial implementation.
- Bug-fix pass 1: the language-independence audit flagged a nested helper in `_controller`, now the method
  `_exclude_pair`.
- During reproduction, before the first test run: the R1c fixtures gained a kinematic prefix. Without one, no wait action
  is known and the matched delay cannot hold. The control recovery bound was corrected to include the PROVISIONAL bits
  that ordinary planning re-requires.

No second pass was needed.

## 4. Theoretical cost of the changes

Notation: `na ≤ A_MAX` actions, `PC = 64` prototypes, `N = B·na` successor rows, `ne ≤ NE_ACT` active entities,
`S` static cells, `R ≤ ROW_CAP = 24` rows per context.

- `separable`: one additional `isin` guard, O(R log R) per call, no storage.
- `successors`: when any pair is excluded, one partner attribution over the non-moving valid rows, O(N·ne + N log S)
  (`act_at` plus a static binary search). Unchanged when nothing is excluded.
- `ix_untried`: O(1) extra per evaluated row.
- `_forbid_at` per step: O(na·ne + na log S).
- `_trial_feasible`: O(SET_CAP) per candidate at episode start.
- Recovery priority: at most one extra `XT_GOAL` consult per post-trial step. It is cached per step, so later consults in
  the same step are free.
- Storage: `ctx.forbid_pair` and `_forbid_pair` are `na × 64` booleans (≤ `A_MAX·64` bytes), episode-local. Persistent
  learned state and checkpoint size are unchanged.

## 5. Validation results (deterministic)

| Check | Result |
| --- | --- |
| New regressions (`TestPhaseK4R3aR1cFixes`, 6 tests) | 6/6 pass (all 6 fail on unmodified `HEAD`) |
| Full K.4 unit suite `tests.test_phase_k4_dev` (includes language-independence and anti-shortcut audits, persistence and round-trip tests) | 79/79 pass (73 prior + 6 new) |
| `experiments/k4_static_check.py` | 0 problems |
| Startup gates, seed 791 (`experiments/k4_fix_gates.py`) | G-K4-1 … G-K4-6 all pass |

Against the Step-(a) receipt `gates-791.json`, the new gate receipt (`gates-791-r3a-r1c-fix.json`) differs in 2 of 248
leaf fields: G-K4-3 `keys_picked` `[1] → [1, 1]` and G-K4-4 primitive `pickups` `9 → 11`.

## 6. Measured cost (nondeterministic; `runs/phase_k4_dev/dev_ledger.jsonl`, labels `fix-*`)

Every test, gate and diagnostic command of this pass ran through `experiments/k4_cost_ledger.py`, including the first
one. Diagnostic scripts are versioned in `experiments/`.

| Label | Runs | Failed | Wall s | CPU s | Max RSS KiB |
| --- | --- | --- | --- | --- | --- |
| fix-receipt-check | 2 | 1 (output piped into `head`, broken pipe) | 0.1 | 0.1 | 20,884 |
| fix-repro-pre-fix-head | 2 | 0 (wrapper exit status; the 6 tests failed as intended) | 7.2 | 8.7 | 416,936 |
| fix-r1c-trace-head | 2 | 0 | 1.6 | 3.1 | 167,180 |
| fix-r1c-trace | 3 | 0 | 2.2 | 4.6 | 181,220 |
| fix-unit-targeted | 3 | 1 | 10.8 | 13.3 | 410,096 |
| fix-unit-tests-full | 4 | 1 | 49.5 | 52.6 | 418,640 |
| fix-static-check | 2 | 0 | 3.6 | 6.9 | 97,728 |
| fix-gates (seed 791) | 1 | 0 | 264.8 | 271.8 | 451,200 |
| fix-analogy-dilution | 1 | 0 | 0.5 | 1.9 | 78,156 |
| fix-mutation-check | 1 | 0 | 12.0 | 16.9 | 318,488 |
| **Total** | **21** | **3** | **352.3** | **379.9** | 451,200 |

Gate timing is in `runs/phase_k4_dev/gates-791-r3a-r1c-fix-runtime.json`. The Step-(a) gate run took 237.1 s wall.

## 7. Unresolved hypotheses

1. **804 R3a episode 9** (1,796 belief expansions, failed) has no identified cause.
2. **803 R3a common cause.** All 11 arms fail, including the arm with entity analogy disabled. The doorway-release trap
   (§2.5) is a plausible contributor but was not shown on the 803 trajectory. Analogy dilution can explain only the
   analogy arms.
3. **Alignment ranking.** The `kin_scene` classification of unary-only grid scenes is unverified as a defect.
4. **Concept-count prior.** Dilution is real (§2.5). Whether the 0.45 mutability cutoff should be read against a
   count-independent mass is a design decision.
5. **Physical-only R3a advantage** on 801/802/804. The diagnosis attributes it to fewer contrast rows. If §2.1 is the
   cause, the gap should shrink, but no development seed was run to check.

6. **G-K4-3 / G-K4-4 extra pickups** (§2.7) are unexplained. Both gates still pass, but no step-level trace attributes the extra `key_B` pickup or the 2 extra primitive-arm pickups.

**Development-seed status:** no claim. A check on 802–804 would be a disclosed, single, clean-commit run. It needs your
approval and must be recorded in the pre-freeze selection ledger alongside `9bbc6a1`.
