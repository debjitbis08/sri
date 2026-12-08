# Phase K.4 | development comparison on 802–804 at e18e6df (layout-keyed tried + one entity per cell)

**Date:** 2026-12-08.

**Code states compared.**

| state | what it is | receipts |
| --- | --- | --- |
| `9bbc6a1` | original Step (a) | `runs/phase_k4_dev/step-a-80{2,3,4}.json.gz` |
| `a2e7267` | R3a/R1c fix pass, with the release-probe filter | `runs/phase_k4_dev/postfix-a2e7267/` |
| `e18e6df` | "tried" keyed on the world layout, release-probe filter removed, world refuses a drop onto a door ([report](phase-k4-layout-keyed-tried.md)) | `runs/phase_k4_dev/onecell-e18e6df/` |

**Status of the evidence.** 802–804 have been used to diagnose and repair the code. These numbers are development
results, not independent evidence. Seed 801 and seeds 805–810 were not run. The contract is not frozen.

## Run

- **Authorization.** The user asked for the commit and then the 802–804 runs.
- **Runner.** The standard `experiments.phase_k4_step_a --mode dev --workers 6`, once per seed in the order 802, 803,
  804, in a clean detached worktree at `e18e6df` (the runner recorded `dirty: false`). Nothing was edited between
  seeds. The worktree's gitignored `runs/` held the prerequisite receipts, so the historical receipts were not
  overwritten:
  - a fresh unit-test receipt at `e18e6df` (80/80 pass);
  - the 791 gate receipt `gates-791-one-entity-per-cell.json` (all six pass), produced this morning on the same source
    that was committed.
- **Comparison.** `experiments/k4_onecell_compare.py` only reads receipts.
- **Integrity.** R3c transfer rate is 1.0 and the full-arm resume check passes on all three seeds in all three states.

## K.4 full arm

Solved episodes per stage; only stages that differ in any state are listed. All R4 stages, N1a, N2 and S1 are
identical in all three states on every seed, except 804 R2b and R3c (below).

| seed | stage | 9bbc6a1 | a2e7267 | e18e6df |
| --- | --- | --- | --- | --- |
| 802 | R1b | 13/18 | 16/18 | 13/18 |
| 802 | R1c | 5/10 | 9/10 | 8/10 |
| 802 | R2a | 4/12 | 2/12 | 4/12 |
| 802 | R3a | 10/12 | 12/12 | 10/12 |
| 802 | R3b | 9/12 | 7/12 | 9/12 |
| 803 | R1c | 8/10 | 10/10 | 10/10 |
| 803 | R2a | 7/12 | 8/12 | 5/12 |
| 803 | R3a | 0/12 | 0/12 | 0/12 |
| 803 | R3b | 11/12 | 10/12 | 10/12 |
| 803 | R3c | 15/16 | 16/16 | 15/16 |
| 804 | R1a | 7/12 | 4/12 | 7/12 |
| 804 | R1b | 14/18 | 12/18 | 11/18 |
| 804 | R2a | 7/12 | 4/12 | 4/12 |
| 804 | R2b | 11/12 | 12/12 | 11/12 |
| 804 | R3a | 1/12 | 9/12 | 8/12 |
| 804 | R3b | 10/12 | 8/12 | 10/12 |
| 804 | R3c | 15/16 | 16/16 | 15/16 |

**Totals.**

| seed | scope | 9bbc6a1 | a2e7267 | e18e6df |
| --- | --- | --- | --- | --- |
| 802 | K.4 full (of 176) | 144 | 149 | 147 |
| 803 | K.4 full (of 176) | 143 | 146 | 142 |
| 804 | K.4 full (of 176) | 135 | 135 | 136 |
| **all** | **K.4 full (of 528)** | **422** | **430** | **425** |
| **all** | **all 14 arms (of 5,640)** | **3,951** | **4,041** | **3,939** |

## Reading

- **R1c keeps most of the a2e7267 gain:** 20 → 26 → 25 of 30. The layout change did not undo the R1c fixes.
- **804 R1a recovers to the original 7/12.** The 804 paired diagnosis traced the a2e7267 loss to one release-filter
  decision ([phase-k4-804-paired-diagnosis.md](phase-k4-804-paired-diagnosis.md)); the filter is now removed. 804
  R2a does not recover (4/12), so that loss has another cause, or the history now diverges elsewhere.
- **802 R3b returns to 9/12** and 804 R3b to 10/12, the original values.
- **R3a gain is mostly kept on 804 (9 → 8 of 12), lost on 802 (12 → 10, the original value).** 803 R3a stays 0/12 in
  every state.
- **R1b returns to or below the original** (802 13/18; 804 11/18, below the original 14/18). 803 R2a falls to 5/12.
- **Other arms move a lot**, in both directions. Examples:
  - The symbolic tabular baseline's R3a returns to its original level (802: 1 → 10 → 0; 804: 1 → 9 → 0). The
    a2e7267 gain on R3a for this baseline goes away with the a2e7267 → e18e6df change; which part of that change
    is responsible was not checked.
  - Destructive-update ablation on 803 collapses on R1b (14 → 1) and R2b (11 → 0).
  - The observational ablation on 804 R3c drops to 8/16.
  - The no-analogy ablation on 804 R3a drops 10 → 0.

  The full table is printed by the comparison script.

**Attribution is not possible from these receipts.** `e18e6df` changes two things against `a2e7267`: the tried key
(and the filter's removal) and the world rule. The receipts hold no trajectories, so whether any drop onto a door
was even attempted, and which change moved which stage, is unknown. On 791 the gate receipt did not change with the
world rule, which suggests the tried-key change carries most of the effect; that is not verified on these seeds.

**Overall.** K.4 full is 425/528, between the original (422) and `a2e7267` (430). The net change is small against
stage-to-stage swings of several episodes. There is no clear improvement or regression to report.

## Step traces of the main arm on 803 and 804

**Recorder.** `experiments/phase_k4_step_a.py --trace` (dev mode) writes `step-a-<seed>-trace.json.gz`. It holds
every main-stream episode of `k4_relmatrix_full`: the world's starting state, and for each step the raw and canonical
action, the agent's controller (`agent.ctl`) and the world state after the step. It only reads public world fields,
so the science receipt is unchanged.

- **Check on 791** (`experiments/k4_trace_check.py`, S1–R1a): results identical with and without tracing.
- **The runs.** 803 and 804, main arm only (`--jobs arm/k4_relmatrix_full --workers 1`), in a worktree at `e18e6df`
  with the patched runner (so `git dirty: true` in the trace header).
- **Reproduction.** The main-arm results are identical to the full runs above, and every traced episode matches the
  receipt's solved flag and step count.
- **Size.** 803: 176 episodes, 2,721 steps, 40 KB gzipped. 804: 176 episodes, 2,454 steps, 39 KB.
- **Stored in** `runs/phase_k4_dev/onecell-e18e6df/` (`step-a-80{3,4}-trace.json.gz`, plus
  `step-a-80{3,4}-fullarm-traced.json.gz`).

**Summary tool.** `experiments/k4_trace_summary.py` is read-only.

### Finding 1: pick/drop cycles in unsolved episodes

An episode is counted as cycling when it has at least four pickups and four drops. Every cycling episode is unsolved.

| seed | R1a | R2a (grid) | R3a |
| --- | --- | --- | --- |
| 803 | 0/12 | 1/6 | 11/12 |
| 804 | 4/12 | 0/6 | 4/12 |

**Pattern.** The exploration probe (controller 8, `ix_probe`) and the walk to the probe target (15, `bfs_ix`)
alternate. The agent picks the item up, drops it on the same cell, and repeats (`PDPDPD…`) until the budget runs out.
The goal planner (11) does not run during the cycle.

**804.** In R1a episodes 1, 3, 4 and 5, and in R3a episodes 1, 4 and 9, the door was never opened. The episode was
still solvable when the cycle started.

**Cause unknown.** The cycle moves between only two layouts: item on the cell, and item carried. After one round,
both the pickup and the drop should already be tried in their own layout, so the layout-keyed list should stop the
repeat. Something in the key or its bookkeeping changes between rounds. This is likely a mechanical defect of the
layout-keyed tried list (§6 of [phase-k4-layout-keyed-tried.md](phase-k4-layout-keyed-tried.md) flagged that no cycle
test exists). Older commits have no traces, so it is unknown whether cycles also happened before.

### Finding 2: 803 R3a picks the sabotaging key every episode

- In episodes 1–11 the agent takes the near key (key colour 4) first. In the traced episodes where it then toggles
  the first door, the door opens and the second door becomes SEALED at once, so the goal is unreachable.
- The cycles in 803 R3a happen after that point, in episodes that were already lost.
- The underlying failure is that the agent does not learn across episodes that this key seals the second door. This
  matches 803 R3a being 0/12 in every code state.

## Measured cost (nondeterministic; K.4 cost ledger)

| item | wall s | CPU s | peak RSS |
| --- | --- | --- | --- |
| unit-test prerequisite at `e18e6df` (`onecell-dev-unit-tests`) | 12.7 | 13.4 | 422,388 KiB |
| dev run 802 (`onecell-dev-run`) | 418.0 | 2,054.7 | 304,544 KiB (largest child) |
| dev run 803 | 424.8 | 2,067.1 | 304,924 KiB |
| dev run 804 | 490.4 | 2,412.6 | 305,192 KiB |
| comparison read (`onecell-compare`) | 0.2 | 0.2 | — |
| trace check on 791 (`trace-check`) | 33.8 | 33.8 | — |
| traced main-arm runs 803, 804 (`trace-dev-run`) | 365.5 | 365.5 | — |
| trace summaries (`trace-summary`) | 0.2 | 0.9 | — |
| **total** | **1,745.6** | **6,948.2** | |

The ledger records `git_dirty: true` because the main checkout holds unrelated outreach edits; the runs themselves
executed in the clean worktree. Runner totals (wall / aggregate worker CPU): 802 416.2 / 2,049.4 s; 803 423.0 /
2,062.0 s; 804 488.6 / 2,407.5 s.
