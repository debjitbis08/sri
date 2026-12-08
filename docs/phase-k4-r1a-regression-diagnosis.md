# Phase K.4 | R1a regression after the R3a/R1c fixes: diagnosis only

**Date:** 2026-12-08. **Scope:** a diagnosis pass, with no fix, tuning or parameter change. Commit `a2e7267` is unchanged.
No seed in 801–810 was run. Evidence comes from two places:

- the saved 802–804 receipts, both the original (`9bbc6a1`) and the post-fix ones (`runs/phase_k4_dev/postfix-a2e7267/`);
- new step traces on gate seed 791.

The comparison being diagnosed is [phase-k4-r3a-r1c-postfix-dev-comparison.md](phase-k4-r3a-r1c-postfix-dev-comparison.md).
The fixes are described in [phase-k4-r3a-r1c-fix.md](phase-k4-r3a-r1c-fix.md).

## Result in brief

- **Cause in the gate-seed traces.** Every step difference between the pre-fix code (`58cb675`, core `e54ef874…`) and
  the post-fix code (`a2e7267`, core `42bad6c2…`) comes from one change: the release-probe filter in `PL.ix_untried`.
  This is the R3a fix of §2.4 in the fix report. The filter skips an entity-directed probe whenever the action is
  already typed as the *release* of the carried prototype (`ix_type[a, carried] == EF_DROP`).
- **The filter can block the real action.** The agent's release typing can cover more actions than the true release.
  On the gate-seed R1a fixture the key's release type also covered *toggle*. Toggle, used while holding the key, is the
  action that opens the door, so the filter blocked the probe that would have opened it. The agent first had to drop
  the key on free floor, probe there, pick the key up again, and come back. That cost +8 steps and one extra pickup.
- **It can turn a solve into a timeout.** With the step budget cut to 18–25 on that same fixture, the post-fix agent
  times out. The pre-fix code, and the post-fix code with only `ix_untried` reverted, solve in 18 steps at every budget.
- **The G-K4-3 and G-K4-4 extra pickups have the same cause:**
  - In G-K4-3 the agent makes a detour: it drops key_B and later picks it up again. The episode is still solved, but
    takes 28 → 43 steps.
  - In the G-K4-4 primitive arm the agent *skips* one wasted release probe. Every later step shifts, which fits two
    more pickups into the timed-out episode. This one is harmless.
- **804 R1a cause: provisional.** The receipts are consistent with the same filter: the release-probe count drops in
  episode 0 in every arm, and an arm with no trials or exclusions shows the identical signature. But no 804 trace was
  allowed, so the lost solves in episodes 8, 10 and 11 cannot be tied to the filter. Their signature is "no goal plan
  in the whole episode", which is more than the +8-step detour seen on the fixture. The R1a cause is still open.

## 1. 804 R1a from the receipts

Script: `experiments/k4_r1a_receipt_diag.py`, which only reads receipts.

The **earliest differing episode is episode 0**, in every arm checked. It fails in both versions at 48/48 steps. The
controller counts change from `ix_probe = 13, bfs_ix = 8` to `ix_probe = 9, bfs_ix = 12`, and belief expansions go
from 355 to 313. All seven arms examined show this same change, including `physical only` and `adapted MLP`.

The **earliest previously solved episode that now fails is episode 8.** Episodes 10 and 11 follow the same pattern:

| ep | orig (solved, steps / budget, controller) | post-fix |
| --- | --- | --- |
| 8 | 1, 29/48, ix_probe 3 · goal 20 · bfs_ix 6 | 0, 48/48, ix_probe 26 · bfs_ix 22 · **goal 0** |
| 10 | 1, 13/35, goal 13 | 0, 35/35, ix_probe 18 · bfs_ix 17 · **goal 0** |
| 11 | 1, 16/42, goal 16 | 0, 42/42, ix_probe 23 · bfs_ix 19 · **goal 0** |

- **Which arms share which signature:**
  - **Lost-solve signature (episodes 8, 10, 11).** Five arms share it, and their R1a receipts are identical episode
    for episode: `K.4 full`, `no operator align`, `zero-train transfer`, `no override`, `observational no confirm`.
  - **Episode-0 signature only.** `Physical only` has it but loses nothing: its original run already failed episodes
    8, 10 and 11 with exactly the post-fix signature (exploration only, goal 0).
  - **Reversed.** `Adapted MLP` goes from 4/12 to 9/12. Episodes 4, 5, 8, 10 and 11 move from the exploration-only
    signature to goal-supplied solves.
- **Which changed code paths those five arms run:**
  - **Same configuration at R1a.** `no operator align` turns alignment off only in N2/R2a/R3a/R3b, and
    `zero-train transfer` freezes only from R2b. At R1a both run the full configuration.
  - **Trial machinery is excluded.** `Observational no confirm` sets `require_intervention = 0`. With that setting the
    controller never schedules a trial and never builds a CONFOUNDED exclusion. That arm still has the identical R1a
    receipt, so none of these changes can be behind it:
    - pair exclusions (`forbid_pair`, `_forbid_at`, `_fb`);
    - budget-feasible scheduling;
    - control-attempt `ix_need`;
    - the post-trial recovery consult.
  - **Override is excluded.** `No override` (`use_override = 0`) shares the signature too, so the override path is not
    involved.
  - **What remains** are the always-on changes: the release term in `PL.ix_untried`, and the multi-carrier set guard in
    `Causal.separable`.

## 2. Gate seed 791: pre-fix against post-fix, same starting state

- **Script:** `experiments/k4_r1a_gate_trace.py`.
- **Code under test:** each version runs from its own clean worktree, chosen with `K4_ROOT`.
- **Fixtures:** rebuilt exactly as `run_all_gates` builds them: S1 teaching, the R1a fixture episodes 0, 1, 2 and 4,
  then G-K4-3 episodes 1–2 from the R1a blob, then G-K4-4 options and primitive from the HER blob.
- **Receipts match:** both runs reproduce the gate receipts (G-K4-3 `keys_picked` [1] vs [1, 1]; primitive pickups 9
  vs 11).
- **Every traced step** records position, orientation, carried item, the item or door in front, the controller, the
  action, the untried-interaction set the explorers use, the actions the release term excludes, the trial state, the
  exclusion masks, and per-context separability.
- **No trial or exclusion was ever active.** In every traced step of every episode, in both versions:
  - `trial_mode = 0`;
  - no causal setter row exists;
  - `forbid` and `forbid_pair` are empty.

  So only `separable` and the release term in `ix_untried` could act.

### 2.1 Counterfactual attribution

Same post-fix code, with one function replaced in the diagnostic process by its pre-fix version (`K4_REVERT`; no
file edited). Each cell shows solved / steps / pickups, with the first step at which actions differ from the pre-fix
run.

| episode | pre-fix | post-fix | post, pre-fix `separable` | post, pre-fix `ix_untried` |
| --- | --- | --- | --- | --- |
| R1a fixture ep 1 | 1/18/1 | 1/26/2 (t 11) | 1/26/2 (t 11) | **1/18/1 (identical)** |
| G-K4-3 ep 1 (coupled) | 0/68/2 | 0/68/2 (t 19) | 0/68/2 (t 19) | **identical** |
| G-K4-3 ep 2 | 1/28/1 | 1/43/2 (t 6) | 1/43/2 (t 6) | **1/28/1 (identical)** |
| G-K4-4 primitive | 0/64/9 | 0/64/11 (t 32) | 0/64/11 (t 32) | **0/64/9 (identical)** |
| R1a eps 0, 2, 4; G-K4-4 options | — | same actions | same | identical |

- **`ix_untried` is the whole difference.** Reverting it restores the pre-fix trajectory exactly in every traced
  episode. The `forbid_pair` term inside it is empty throughout, so the release term alone is responsible.
- **`separable` moves no action.** The multi-carrier guard does change some readings: contexts 3 and 6 become
  separable instead of context 4, and the first plan bound of G-K4-3 episode 2 changes (−25.86 → −18.0). None of this
  changes an action on these fixtures.

### 2.2 First differing decision: R1a fixture episode 1

| t | version | held | facing | untried set | release-excluded | controller → action |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | pre | key (proto 6) | locked door | {0, 1, 2, 3} | — | ix_probe → a0 (drop onto door; no effect) |
| 11 | post | key (proto 6) | locked door | **{3}** | {0, 1, 2} | ix_probe → a3 (pick; no effect) |
| 12 | pre | key | door | {1, 2, 3} | — | ix_probe → **a1 = toggle: door opens** |
| 12 | post | key | door | ∅ | {0, 1, 2} | bfs_ix → walk away |

Before trying them in this episode, the agent's `ctx.ix_type` types three raw actions as releases of the key: a0
(drop, which is correct), a1 (toggle) and a2 (no-op). The post-fix filter therefore skips toggle on the door.

The root expansion (`_probe`, step 11) confirms the cause: the untried set after every move-free successor is
{0, 1, 2, 3} before the fix and {3} after it.

After step 12 the post-fix agent goes on as follows:

1. It turns away and, at step 13, drops the key on free floor.
2. Empty-handed, it probes drop, toggle and no-op against the key lying there. After these probes the release typing
   shrinks to a0 alone.
3. It picks the key up again at step 18. This is the extra pickup.
4. It returns and toggles the door at step 20.

The detour gains nothing and costs 8 steps. Where the extra release typing of a1 and a2 comes from (a transferred rule
or propagation in `_ix_rules`) was not traced.

### 2.3 G-K4-3 and G-K4-4

- **G-K4-3, episode 2.**
  - **Step 6.** The agent has just picked up key_B (proto 4). The root expansion is identical in both versions: the
    only successor with an untried interaction is "drop here". The pre-fix code turns toward the door anyway; the
    post-fix code drops key_B (`bfs_ix → a4`).
  - **Why the choices differ.** The root expansion can't explain it, so the difference lies deeper in the XT_IX search.
    At the door, the pre-fix untried set *while carrying the key* includes release a4 onto the door; post-fix it does
    not. Reverting `ix_untried` restores the pre-fix choice.
  - **What the extra pickup does.** It is a detour with no benefit:
    - the agent probes key_B empty-handed (no-op, drop, toggle);
    - it walks to door 0 and probes it empty-handed (steps 13–16);
    - it picks key_B up again at step 19;
    - the door opens at step 25 instead of 10, and the goal is reached at step 43 instead of 28.

  The gate still passes: the episode is solved with no wrong-key pickup.
- **G-K4-3, episode 1.** Post-fix, the agent toggles the door with key_A directly at step 19. Pre-fix spends three
  probes first (no-op, drop, pick). The coupled seal happens in both. Step count and outcome are the same (68 steps,
  failed by design).
- **G-K4-4, primitive arm.**
  - **Step 32.** Holding an item and facing the key, the pre-fix code probes a0, a release onto an occupied cell, which
    has no effect. The post-fix code skips it.
  - **The shift.** From step 32 to step 40, post-fix step *t* is identical to pre-fix step *t* + 1. After that, the end
    of the timed-out episode is a pick/drop loop, and the step saved fits more of those cycles in: 11 pickups instead
    of 9.
  - **Harmless.** Both versions time out, the options arm is identical, and the gate passes.

## 3. Key/door budget test (normal agent entry point)

- **Script:** `experiments/k4_r1a_release_budget.py`.
- **Fixture:** the gate-seed R1a episode 1 world (key, locked door, goal; optimum 14, native budget 37).
- **Starting state:** the same agent state in both versions: S1 teaching, then R1a episode 0, whose trace is identical
  in both.
- **Budgets:** the world is rerun with the step budget cut. The agent sees the cut through its goal row.

| budget | pre-fix | post-fix | post-fix, pre-fix `ix_untried` |
| --- | --- | --- | --- |
| 37 (native) | solved, 18 steps, 1 pickup | solved, 26, 2 | solved, 18, 1 |
| 18 · 19 · 20 · 22 · 24 · 25 | solved, 18 | **timeout** (all six) | solved, 18 |
| 26 · 28 · 30 | solved, 18 | solved, 26 | solved, 18 |

- **The mechanism does turn a solve into a timeout.** It happens whenever the budget leaves less than 8 steps of slack
  over the pre-fix path. At the native budget the fixture still passes.
- **804 does not match this pattern.** Its lost episodes (8, 10, 11) run out the whole budget without any goal plan,
  which is not the +8-step detour seen here. Whether the release filter produces that stronger signature, for example
  through what the agent learns or fails to learn about the key and door in episodes 0–7, is **provisional and
  untested**: 804 cannot be traced in this pass.

## 4. R2a and R3b: first differences (receipts only)

**Provisional.** Every stage after R1a inherits agent state that already differs, so none of these changes can be
assigned to a mechanism. Each could equally come from different upstream learning.

| seed | stage | `K.4 full`: first differing ep, lost / gained | `physical only`: first differing ep, lost / gained |
| --- | --- | --- | --- |
| 802 | R2a | ep 0; lost 2, 7, 10; gained 8 | ep 0; lost 7, 9, 10, 11 |
| 803 | R2a | ep 0; gained 7 | ep 5; no solve change |
| 804 | R2a | ep 0; lost 1, 2, 5, 7; gained 4 | ep 0; lost 2, 7; gained 4, 10 |
| 802 | R3b | ep 0; lost 1, 4, 5; gained 2 | ep 0; lost 1; gained 2 |
| 803 | R3b | ep 0; lost 1 | identical |
| 804 | R3b | ep 0; lost 2, 3, 4; gained 1 | ep 0; no solve change |

- **Earliest lost solve** in the full arm:
  - R2a: 802 episode 2, 804 episode 1.
  - R3b: 802 episode 1, 803 episode 1, 804 episode 2.
- **Episode-0 controller shifts.** Several stages show the same kind of shift seen in R1a:
  - 802 R3b episode 0: 20 probes → 10 probes + 10 ix_probes.
  - 802 R2a episode 1: goal-supplied steps fall from 10 to 3.
  - 804 R2a episode 1: goal-supplied steps fall from 9 to 0 (a lost solve).

  This is consistent with a change in exploration, but the receipts cannot separate it from upstream effects.

## 5. Cost (nondeterministic)

All commands ran through the K.4 cost ledger (`runs/phase_k4_dev/dev_ledger.jsonl`, labels `r1a-diag-*`), and all
exited with status 0.

| label | commands | wall s (sum) | CPU s | peak RSS KiB |
| --- | --- | --- | --- | --- |
| `r1a-diag-receipts` | 7 | 0.4 | 0.4 | 19,312 |
| `r1a-diag-gate-trace` (pre, post) | 2 | 219.7 | 220.5 | 351,908 |
| `r1a-diag-gate-compare` | 1 | 0.1 | 0.8 | 28,176 |
| `r1a-diag-gate-probe` (root-expansion probes) | 2 | 218.7 | 219.4 | 345,856 |
| `r1a-diag-counterfactual` (reverts) | 2 | 218.7 | 219.4 | 348,640 |
| `r1a-diag-release-budget` | 3 | 71.6 | 72.8 | 321,700 |
| **total** | **17** | **729.2** | **733.3** | |

- Pre/post pairs ran concurrently, so elapsed time was about half the wall-clock sum.
- Traces and budget results: `runs/phase_k4_dev/r1a-diag/` (gitignored).
- The worktrees were detached checkouts of `58cb675` and `a2e7267`, removed afterwards.

## 6. Open

- **The 804 R1a cause.** The release filter is the leading candidate but unconfirmed. Settling it needs an 804 trace,
  which needs approval.
- **The source of over-broad release typing.** Why toggle and no-op carry the key's `EF_DROP` type before they are
  tried was not traced.
- **The adapted MLP's R1a gains** on 804 (4 → 9): unexplained.
- **The R2a and R3b declines:** first differences located; attribution open.

No fix is proposed or made here. A fix would change exploration behaviour and would need a decision first.
