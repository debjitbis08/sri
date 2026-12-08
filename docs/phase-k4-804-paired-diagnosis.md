# Phase K.4 | 804 paired-counterfactual diagnosis (R1a losses, adapted-MLP gains, R2a/R3b declines)

**Date:** 2026-12-08. **Diagnosis only:** the candidate source was not changed in this pass.

**Seeds.** Only seed 804, plus gate seed 791 for the fixture. Seeds 801–803 and 805–810 were not run.

**Versions.**

| tag | commit | core SHA-256 | notes |
| --- | --- | --- | --- |
| O, original | `58cb675` | `e54ef874…` | |
| A | `a2e7267` | `42bad6c2…` | the R3a/R1c fix |
| R | uncommitted working tree | `7ed37432…` | the release-filter repair, [phase-k4-release-filter-repair.md](phase-k4-release-filter-repair.md) |

The runner, `phase_k3_contract` and `phase_k3_worlds` are byte-identical across all three versions.

**Scripts.** All are in `experiments/`:

- `k4_804_paired.py` (`stream`, `run`, `resume`);
- `k4_804_verify.py`;
- `k4_804_pair_diff.py`;
- `k4_release_learning_fixture.py`.

**Outputs.** In `runs/phase_k4_dev/p804/`, which is gitignored.

## 0. Method and reproduction

- **Stage-entry checkpoints.** `stream` replays `run_arm` for seed 804 under one checkout. At each stage entry it saves
  `export_persistent_state()`. A fresh `make_agent(arm, 804)` plus an imported blob is the stage-entry state.
  - `run` loops over the stage's episodes from such a state and traces every decision.
  - `resume` runs whole stages with the runner's `run_stage`.
- **Crossed runs.** Code is selected with `K4_ROOT`, either a clean worktree at O or A, or the main tree for R. The
  history is selected with the blob. Episode worlds and RNG come from the runner's per-episode seeding, so they are
  shared across cells.
- **Receipt reproduction.** This was checked before any crossed run was interpreted.
  - **Streams vs receipts:** solved, steps and controllers match exactly for both arms (full, adapted MLP) under both O
    and A through R2a. Beyond R2a, the full arm differs only in the `belief_expansions` counter. The MLP stream skips
    the `r2b_frozen` clone and so diverges at R2b under A; no MLP claim here depends on R2b or later stages.
  - **R1a entry state:** byte-identical across versions (same SHA).
  - **R1a from entry:** running from the R1a entry blob reproduces both receipts exactly, for both arms.
  - **Four-cell diagonals:** the R2a and R3b diagonal cells (history X × code X) reproduce the receipts. See §3.

## 1. R1a, full arm (lost episodes 8, 10, 11)

### 1.1 Results from the shared R1a entry state

| code | solved | per episode |
| --- | --- | --- |
| O | 7 | 0 0 1 0 0 0 1 1 1 1 1 1 |
| A | 4 | 0 0 1 0 0 0 1 1 **0** 1 **0** **0** |
| R | 7 | episodes 8, 10, 11 restored |

### 1.2 First decision where the filter changes the action: ep0, t=32

The state is the same under A and R:

- the agent carries key item 1 (prototype 3) and faces the locked door (`front_door` = 0);
- the release type is on a0, a1 and a3, and all three are predictions (`ix_pred`);
- no release has been observed in the scope.

| | eligible probes | chosen | observed outcome | learning update this episode |
| --- | --- | --- | --- | --- |
| A | {a2} | a2 (pick) | no effect | no door context with a carried key |
| R | {a0, a1, a2, a3} | a0, a1, a2, a3 at t=32–35 | all fail: wrong key on the locked door | failure contexts (a1, door) and (a3, door) with carry = key prototype 3 |

R then drops the key at t=38, which is the first observed release. It picks item 0 at t=43 and probes the door at
t=46–47.

### 1.3 Episodes 1–7: the filter no longer differs

From ep1 a release is observed under both codes, so the filter no longer differs. The histories still diverge:

- **ep2:** A opens the closed door empty-handed (t=9). R opens it while carrying the key (t=16).
- **After ep7:** the closed-door toggle context (a3, partner hash `8644…`) holds 2 successes in both histories.
  - Under A, both successes are with carry = empty.
  - Under R, both are with carry = key.
  - The locked-door contexts are failures only, in both histories.

### 1.4 Door mutability (analogy `expected_beta[B_MUT]` of door prototype 5, after each episode)

| episode | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | .007 | 0 | 0 | 0 | 0 | .005 | 0 | .004 | 0 | 0 |
| R | 0 | 0 | .007 | **.435** | .321 | .317 | .336 | .487 | 1.0 | .763 | 1.0 | 1.0 |

- `_analogy_ix_rules` types an EF_SET rule for the door only when `B_MUT ≥ 0.45`. This is the existing threshold
  (`mut_ok`), and it is unchanged.
- **ep8, t=9 under R:** `B_MUT` = .464, so the rule (a3, door) → set, with carry allowed, exists. The agent plans with
  `brtdp_goal`, picks item 0 (prototype 4), opens the door at t=22 and solves in 29 steps.
- **ep8 under A:** `B_MUT` = 0, so there is no door rule. The agent loops picking and dropping item 1 and times out at
  48 steps.

### 1.5 Crosses inside R1a (code A/R × history A/R)

Starting at either the ep1 entry or the ep8 entry, the outcome follows the history and not the code:

| code | history | result |
| --- | --- | --- |
| A | R | trajectories identical to R's own run (ep8 solved in 29) |
| R | A | trajectories identical to A's own run (ep8 fails at 48) |

**Direct effect.** The filter changes behaviour directly only at ep0. The losses are inherited through what ep0 taught
about carrying items at doors.

## 2. R1a, adapted-MLP arm (gains at episodes 4, 5, 8, 10, 11)

| code | solved |
| --- | --- |
| O | 4 |
| A | 9 |
| R | 4 |

**The repair removes the gain.**

### 2.1 Episodes 0–3

Under A, the MLP and full-arm trajectories are identical for eps 0–3, including the same ep0 t=32 decision. The
backend changes only what the analogy generalizes from them. Door `B_MUT` after ep3:

| arm | A | R |
| --- | --- | --- |
| MLP | **.447** | .192 |
| full | .000 | .435 |

### 2.2 First newly solved episode: ep4

| run | door `B_MUT` at t=0 | door rule (a3, door) → set | controller at t=0 | outcome |
| --- | --- | --- | --- | --- |
| MLP, A | .483 | yes | `brtdp_goal` | key picked t=7, door open t=11, solved in 13 |
| MLP, R | .200 | no | `ix_probe` / `bfs_ix` | fails in 35 |
| full, A | .005 | no | `bfs_ix` | fails |

**Crosses at ep4.**

| code | history | result |
| --- | --- | --- |
| A | R | fails in 35 |
| R | A | solved in 13 |

**The MLP gain follows the history too.** Toggling the filter alone does not remove the gain. The gain comes from the
learning that the A-filtered ep0 produced. So the original implementation (O) is the comparator: O and R give the same
4/12.

### 2.3 Which backend gains

The same ep0 decision raises door mutability above the existing 0.45 gate under a different backend in each version:

| version | backend whose door mutability crosses 0.45 |
| --- | --- |
| A history | MLP |
| R or O history | full (relation matrix) |

This is a history × backend interaction in how the analogy generalizes one early exploratory choice. It is not a
defect in a single predicate.

## 3. R2a and R3b, full arm (four-cell comparisons)

Selected lost solves:

- **R2a:** ep1, the first lost episode (lost episodes 1, 2, 5, 7).
- **R3b:** ep2, the first lost episode (lost episodes 2, 3, 4).

### 3.1 Stage-entry crosses, through the selected episode

| stage | history \ code | O | A |
| --- | --- | --- | --- |
| R2a eps 0–1 | O | **0 1** (receipt reproduced) | 0 1 |
| | A | 0 0 | **0 0** (receipt reproduced) |
| R3b eps 0–2 | O | **0 0 1** (receipt reproduced) | 0 0 1 |
| | A | 0 1 0 | **0 1 0** (receipt reproduced) |

**Both outcomes follow the checkpoint.**

- **R3b:** traces are step-identical across codes for either history.
- **R2a:** under history A, code A changes ep1 at t=23. This is the release filter: the agent carries item 0 and no
  release has been observed. The outcome is unchanged.

### 3.2 Where the inherited state comes from (crosses at earlier stage entries)

| entry | history × code | R1b | R2a eps 0–1 | R3a | R3b eps 0–2 |
| --- | --- | --- | --- | --- | --- |
| R1b | O × A | 14 (= O) | 0 1 (= O) | 10/12 | 0 0 1 (= O) |
| R1b | A × O | 12 (= A) | 0 0 (= A) | 3/12 | 0 1 1 |
| R3a | O × O | | | 1/12 | 0 0 1 |
| R3a | O × A | | | 10/12 | 0 0 1 |
| R3a | A × O | | | 1/12 | 0 1 1 |
| R3a | A × A | | | 9/12 | **0 1 0** |

**R2a ep1 loss.** It is inherited from R1a: it follows the R1b-entry history whichever code runs R1b onward. The R1a
entry state is shared, and inside R1a code changes behaviour directly only at ep0 (§1.5). The R2a loss therefore
traces back to the same ep0 release-filter decision, through the learned door and carry beliefs.

- At the R2a ep0 history divergence (t=35, same code A), the two histories type different (action, prototype) rules
  from analogy, and `expected_beta` differs on every prototype.
- **Remaining uncertainty:** which single belief changes the ep1 outcome was not isolated.

**R3a gain.** It follows the code (1/12 → 9–10/12 under either history). This is the intended R3a fix.

**R3b ep2 loss.** It needs history A *and* code A in R3a, so it is an interaction.

| R3a entry history | code in R3a | R3b ep2 |
| --- | --- | --- |
| O | A | solved |
| A | O | solved |
| A | A | lost |

Traced mechanism under A × A:

1. R3b ep1 is solved quickly: 3 steps, a7 → a1 → a3, all `brtdp_goal`. The original history fails ep1 after 20 steps of
   broad probing.
2. That success leaves the rule (a3, prototype 5) → EF_SET, target 7.
3. At ep2 the prototype table differs. The planner executes a1, then a3 nineteen times in a row (`brtdp_goal` every
   step) and times out.
4. Under the original history, ep1's broad probing leaves rules that let ep2 solve in 6 probe steps.

The repeated planned a3 that never succeeds is a candidate mechanical issue. It looks like in-episode failures are not
discounting a planned rule, but this was **not** verified. It is reported, not repaired.

## 4. Step 3: regression fixture for the first demonstrated cause

Script: `experiments/k4_release_learning_fixture.py`, on gate seed 791.

- **Setup.** S1 teaching, then R1a ep0, then ep1 through the normal entry point.
- **Comparison.** The same state is run under A and R, which differ only in the release filter.

| | first carried-item-at-entity decision (t=11; key prototype 6, locked door) | outcome | learning update (new causal rows) |
| --- | --- | --- | --- |
| A | release typed on a0, a1, a2, all predicted; eligible {a3}; probes a3 | solved, 26 steps, 2 pickups | 6 contexts, including the key-hash contexts from the drop and re-pick detour |
| R | same labels, `ix_pred` = {0, 1, 2}; eligible {0, 1, 2, 3}; probes a0 | solved, 18 steps, 1 pickup | 4 contexts: door contexts with carry = key (a0 fail, a1 success) |

Changing only the filter flips the decision, the outcome (steps and pickups) and the learning update. The script records
all three as JSON; it is not yet a unit test.

**Proposed unit test (not added; the source was frozen for this pass).** Assert three things from this state:

1. the t=11 eligible set includes the predicted-release verbs;
2. the episode adds a door context whose success row carries the key hash;
3. no drop and re-pick of the key occurs.

**Whether to repair.** This is not proposed as a repair decision. The evidence shows an **exploration tradeoff**, not
a mechanical defect that hurts in every case. Same ep0 decision, opposite downstream effects by backend:

| version | full arm, R1a | adapted MLP, R1a | full arm, R2a eps 0–1 | full arm, R3b eps 0–2 |
| --- | --- | --- | --- | --- |
| O or R | 7 (8, 10, 11 solved) | 4 | 0 1 | 0 0 1 |
| A | 4 (8, 10, 11 lost) | 9 (4, 5, 8, 10, 11 gained) | 0 0 | 0 1 0 (ep1 gained, ep2 lost) |

**Behaviour any change must preserve:**

- the R3a code gain (1/12 → 9–10/12; it follows the code, not the history);
- the doorway-trap protection for observed releases.

**Mechanism to look at for the MLP gain.** The MLP gain does not come from the filter as such. It comes from door
mutability crossing the fixed 0.45 gate after empty-handed door opens. A general way to keep it would make the door
mutability evidence less dependent on which carry state the first successful toggle happened in, so that both backends
generalize the same toggle successes. This is a direction, not a tested change. Thresholds stay fixed.

## 5. Pending review findings on the release-filter repair (not addressed; source frozen for this pass)

1. **Mixed effects resolved two ways.** `_release_observed()` flags a raw action if *any* successful context shows
   EF_DROP. `_analogy_ix_rules` binds `a_eff[ca]` per context, so the last context wins. The intended semantics for
   mixed effects should be made explicit and tested with reversed context insertion order.
2. **`ix_pred` set by hand in the test.** The new regression sets `ctx.ix_pred` by hand. An end-to-end test should:
   1. build the context with a predicted drop;
   2. record the first local release;
   3. rebuild through `_ensure_ctx()`;
   4. assert the probe goes from eligible to excluded.

## 6. Remaining uncertainty

- **R2a ep1.** The specific inherited belief behind the loss was not isolated (§3.2).
- **R3b repeated failing planned action.** Hypothesized: in-episode failures do not discount a planned rule. Not
  verified.
- **MLP stream after R2a.** It diverges from the receipts at R2b because the `r2b_frozen` clone was skipped. MLP
  conclusions are limited to R1a.
- **Other seeds.** Only 804 was examined. Whether 802 and 803 show the same pattern is unknown.

## 7. Cost (nondeterministic; K.4 cost ledger, labels `p804-*`)

| label | commands | wall s | CPU s | peak RSS KiB |
| --- | --- | --- | --- | --- |
| `p804-stream` | 4 | 944.8 | 2,095.2 | 227,212 |
| `p804-verify` | 4 | 0.2 | 0.2 | 15,776 |
| `p804-r1a-run` | 6 | 265.0 | 265.5 | 113,012 |
| `p804-diff` | 2 | < 0.1 | < 0.1 | 14,000 |
| `p804-r1a-detail` | 2 | 75.5 | 76.2 | 112,732 |
| `p804-r1a-blobs` | 4 | 164.6 | 165.2 | 113,080 |
| `p804-r1a-cross` | 6 | 95.4 | 96.8 | 112,376 |
| `p804-ctxdump` | 9 | 39.8 | 52.8 | 184,988 |
| `p804-eb-trace` | 4 | 164.0 | 164.5 | 112,828 |
| `p804-4cell` | 8 | 68.4 | 86.8 | 185,060 |
| `p804-r1b-cross` | 2 | 253.6 | 471.1 | 205,532 |
| `p804-r3a-cross` | 4 | 264.5 | 356.3 | 203,472 |
| `p804-fixture` (791) | 2 | 16.4 | 17.1 | 336,052 |
| **total** | **57** | **2,352.1** | **3,847.8** | |

All 57 commands exited 0.
