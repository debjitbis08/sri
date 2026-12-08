# Phase K.4 | "tried" keyed on the world layout (replaces the release-probe filter)

**Date:** 2026-12-08.

**Code base.**

| | commit or state | core SHA-256 (concatenated `src/phase_k4_core/*.py`) |
| --- | --- | --- |
| base | `d4d1da9` (core identical to `a2e7267`) | `42bad6c2…` |
| new core | uncommitted | `7399a0c004fb7f7aa4f6de85427882d4fa65434f58e0090c7a4d63d13777082c` |

**Scope of this pass.** The user directed it. The release-filter repair candidate (R,
[phase-k4-release-filter-repair.md](phase-k4-release-filter-repair.md)) was discarded and not adopted. The only seed
used was gate seed 791. No seed in 801–810 was run.

## 1. Principle

"Already tried in some other state does not mean already tried in the current state." Before this change, the
exploration bookkeeping recorded an interaction attempt as (action, partner prototype, carried prototype). It ignored
the world it happened in:

- A successful attempt stayed "tried" for the rest of the episode.
- A failed attempt became retryable after any later interaction. This was a time-based guess that the world might
  have changed.

The 803 doorway trap followed from that bookkeeping:

1. The agent picked up the key and later dropped it in an open doorway.
2. "Pick up the key" was still marked tried.
3. Exploration never chose to pick the key up again.

The a2e7267 fix kept the agent from probing a bound release verb against any entity. That cured the symptom, but it
also blocked the door-opening probe whenever toggle was mistyped as the release
([phase-k4-r1a-regression-diagnosis.md](phase-k4-r1a-regression-diagnosis.md)).

## 2. Change

**`planner.lay_key(nd, d, ne)`.** This is the world layout of a node, leaving out the agent's own position and facing.
It covers the carried entity, each active entity's prototype and position, and the V2 bits. A carried entity has no
position. It reuses the planner's existing `ent_key`, so the layout is computed the same way for real states and for
planner nodes. Walking alone does not change the layout.

**`planner.tried_key(key, lay)`.** This combines an attempt key with a layout. `ctx.ix_tried` now holds these
combined keys. `ix_untried` looks up each candidate attempt in the layout of its own node row (`_tried_in`).

**Hazard keys.** `ctx.ix_haz_keys` hold in every layout. They are now checked separately, and sorted.

**Agent bookkeeping.**

- `ix_lay` stores the layout each tried entry was recorded in. `_ep_lay` stores the layout before the interaction at
  each step, which is used for marks made after the fact.
- All record sites in `_observe_ix` and `_mark_tried` go through `_tried_slot` / `_tried_set`, keyed on
  (attempt, layout).
- The planning vetoes (`ix_tri`) and the failure-step bookkeeping are unchanged.

**Retry of failures.** This is kept. A failure still becomes retryable after a later interaction, because some changes
do not show in the layout (latent bits).

**Release-probe filter (`releases` in `ix_untried`).** It is removed. A drop that ends in a doorway can now be undone,
because picking the item up again is a new experiment in the new layout.

No threshold changed. No door, key, verb or seed rule was added.

## 3. Test changes (flagged: an existing test was rewritten)

**`test_bound_release_is_not_probed_onto_a_passable_entity` → `test_tried_is_keyed_on_the_world_layout`.**

- The old test asserted the removed filter: no release probe into a passage.
- It also asserted, explicitly, the behaviour the user rejected: "a successful pickup key stays tried, so exploration
  never re-picks an item it left in a passage".

The new test asserts that:

1. other verbs still probe the passage;
2. purposeful placement onto free floor is preserved;
3. a pickup tried in the earlier layout is untried once the item lies in the passage;
4. the same pickup tried in the current layout stays tried;
5. moving the agent alone leaves the layout unchanged;
6. a hazard key holds in every layout.

**`test_release_predicate_requires_empty_floor`.** Only the key format changed: the tried key is now combined with
each row's layout. The assertions are unchanged.

**Results.** `tests.test_phase_k4_dev`: 79/79 OK. `k4_static_check`: 0 problems. The language-independence audit
passes; a nested helper was moved to module level for this.

## 4. Gates on 791 (`k4_fix_gates layout-keyed-tried`)

G-K4-1 … G-K4-6 all pass. Compared with `gates-791-r3a-r1c-fix.json`, the receipt differs in three fields:

| field | `r3a-r1c-fix` | new |
| --- | --- | --- |
| `G-K4-3.keys_picked` | [1, 1] | [1] (as before `a2e7267`) |
| `G-K4-4.primitive.pickups` | 11 | 10 (the arm still times out; pickups are not an acceptance criterion) |
| `G-K4-4.primitive.bare_door_toggles` | 1 | 0 |

## 5. Doorway-recovery fixture: the change alone does not recover; a separate defect found

**Fixture.** `experiments/k4_doorway_recovery_fixture.py`.

1. The agent is the gate-seed 791 agent after S1 teaching and R1a episode 0, in the R1a grid schema.
2. The world is the two-room locked-door room.
3. A scripted prefix picks up the key, opens the door with it, and drops the key into the open doorway.
4. The agent then acts on its own, with a budget of 60 steps.

`K4_NODROP=1` is the control: the agent keeps the key.

| run | base `d4d1da9` | new core |
| --- | --- | --- |
| control (key kept) | solved, 14 steps | solved, 14 steps |
| key dropped in doorway | timeout: "forward" into the doorway 48 times | timeout: identical |

**Exploration never runs, so the tried list never comes into play.** The goal planner keeps executing "forward" into
the doorway (controller 11 at every step).

**Diagnosis** (`K4_DIAG=1`). The doorway cell holds two entities: the open door (prototype 10) and the key
(prototype 6). Learning and planning each look at a different one:

1. **Learning blames the door.** `_contact` blames a failed move on the first entity it finds on the target cell. In
   perception order that is the open door, so the open door is learned as blocking (`ep_eff[10]` set, `kfp[10]` =
   blocked). This lesson is wrong: the door is open.
2. **The key keeps its old belief.** Its prediction is still "passable" (`kfp[6]` = (known, no push)), and no contact
   is ever attributed to it.
3. **The planner reads the key.** `act_at` takes the first active entity in node slot order, which is the key. It
   therefore believes the cell can be entered and replans "forward" after every failure.

**Classification.** This is a mechanical defect in how co-located entities are handled, not an architectural limit.
It is outside this pass's approved change and was not repaired.

**General options, none implemented:**

- The planner treats a cell as enterable only if every entity on it can be entered.
- A failed move into a cell with several entities is ambiguous evidence. It should not teach any single entity "blocks",
  or it should be split by contrast with single-entity contacts.

The same "a planned action fails and is repeated" pattern appeared in the 804 R3b episode-2 loss
([phase-k4-804-paired-diagnosis.md](phase-k4-804-paired-diagnosis.md) §3.2). Whether it has the same cause there is
unknown.

## 6. World rule: one entity per cell (user directive, added the same day)

**Ruling.** The user rejected repairing the co-located-entity handling in §5. Instead, the world never puts more
than one entity in a cell. A drop needs an empty floor cell.

**Change.** `GridWorld.step` in `experiments/phase_k3_worlds.py` now refuses a drop onto a cell that holds a door in
any state (`door_at(front) < 0`). Drops onto items, walls, closed doors, objects and the goal were already refused.
No other step creates a shared cell: walking needs a passable cell, and pickup removes the item's position. The agent
core is unchanged; the agent learns from experience that a drop onto a door does nothing.

**Shared module.** K.3 and K-Dyna (both closed) use the same world module. Their recorded results stand. To reproduce
them, use their frozen commits, not this tree.

**New test.** `test_world_holds_one_entity_per_cell`: a drop is refused onto the open doorway and accepted onto free
floor.

**Results on 791.**

- `tests.test_phase_k4_dev`: 80/80 OK.
- `k4_static_check`: 0 problems.
- Gates (`k4_fix_gates one-entity-per-cell`): G-K4-1 … G-K4-6 pass. The receipt is identical to
  `gates-791-layout-keyed-tried.json`; no drop onto a door happened in the gate runs.
- Doorway fixture: the scripted drop into the open doorway is refused, the agent keeps the key and solves in 15 steps
  (the control solved in 14; the extra step is the refused drop).

The co-located-entity defect of §5 is now unreachable in G worlds. It is not repaired in the core.

## 7. Remaining uncertainty

- **No development seed was run.** The effect on 802–804 is unknown. That includes R3a, where the removed filter had
  helped, and the 804 history effects.
- **Pick-and-drop cycles.** Every drop makes a new layout, so cycles are possible. Only the step budget limits them;
  no cycle test exists yet.
- **Recovery is unverified end to end.** Layout keying can let exploration re-pick an item, but with the §6 world rule
  the doorway fixture no longer exercises it.

## 8. Cost (nondeterministic; K.4 cost ledger, labels `laytried-*`)

| label | commands | wall s | CPU s | peak RSS KiB | notes |
| --- | --- | --- | --- | --- | --- |
| `laytried-unit-tests` | 2 | 24.2 | 25.8 | 419,408 | first run: 3 failures (key format, closure audit, see §3) |
| `laytried-doorway-fixture` | 15 | 50.5 | 55.8 | 337,604 | 5 status-1 runs: indentation error while editing the fixture |
| `laytried-static-check` | 1 | 1.8 | 3.5 | 98,068 | |
| `laytried-gates` (791) | 2 | 240.2 | 247.1 | 452,152 | the first run failed at import: wrong invocation |
| `onecell-unit-tests` | 1 | 12.3 | 13.1 | | §6 |
| `onecell-doorway-fixture` | 1 | 6.1 | 6.9 | | §6 |
| `onecell-static-check` | 1 | 1.7 | 3.4 | | §6 |
| `onecell-gates` (791) | 1 | 237.5 | 244.4 | | §6 |
| **total** | **24** | **574.3** | **600.0** | | |

Four early fixture runs (fresh untrained agent, about 5 s each) were not recorded. The ledger rejected the seed
argument `none` after each run had completed. Those runs led to replacing the untrained agent with the gate-seed agent.
