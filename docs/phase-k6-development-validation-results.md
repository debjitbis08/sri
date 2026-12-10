# Phase K.6 development validation results

**The bounded retry restored delivery discovery on seed 825.** Gate 821 and development seeds 822–824 passed all three gates. Seed 825 still missed G-K6-3 because calibration left two event hypotheses tied.

Each seed 822–825 ran once on clean commit `902a0f1eea35f27fcb482f8859310c5e26723b60` in the isolated checkout on branch `phase-k6-development-validation`. The 821 startup checks ran on the same commit. All 21 unit tests, the zero-violation static audit, and the full 821 gate passed.

The development runner used the 821 scoring criteria. A seed that misses the direct A-to-B pre-transfer requirement still reports World A evaluation. Its World B arms are blocked by the frozen contract. Pooled rows include only executed episodes, and a dash denotes a stage that did not execute. No policy tuning, smoke seeds, or confirmation seeds ran.

## Curiosity retry and 821 verification

The default curiosity allowance is 32 steps. An unsuccessful proposal with no grounded task options can retry with a remaining allowance of `min(remaining episode budget // 2, 80)`, if that raises its available budget. The retry uses the same option filters and ranking. Existing plan prefixes and comparison traces are preserved when their buffers grow. This adds at most one proposal per decision. For an initial episode budget of `B`, retained prefix storage is `O(B × L)`, where `L` is the largest allocated prefix width and is at most 80 with the default controller. The six-candidate shortlist and 24-step counterfactual horizon remain in force.

The revised 821 gate passed G-K6-1, G-K6-2, and G-K6-3. Frozen B2 solved 28/28 post-calibration episodes and passed all three matched transitions, with zero expensive errors and zero decoy deliveries. It recorded 48 wrong tries against 66 with appearance off. The frozen arm received one 64-step grant during calibration and used no extra budget post-calibration. [821 scientific receipt](../runs/phase_k6/gate-821.json)

## Gate outcomes

| Seed | Direct | G-K6-1 | G-K6-2 | G-K6-3 | Run status |
|---|---|---|---|---|---|
| 822 | 21/21 | Pass | Pass | Pass | Passed |
| 823 | 21/21 | Pass | Pass | Pass | Passed |
| 824 | 21/21 | Pass | Pass | Pass | Passed |
| 825 | 21/21 | Pass | Pass | Fail | Gate miss |

Episode cells show **solved/total · timeout/under/over counts**. Divide each count by the cell's total for its rate. Pair scores require both paired histories and their first stop decisions to be correct.

## World A

| Seed | Grounding | Extrapolation | Interleaved | Paired episodes | Pairs | Direct |
|---|---|---|---|---|---|---|
| 822 | 6/6 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 21/21 |
| 823 | 6/6 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 21/21 |
| 824 | 6/6 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 21/21 |
| 825 | 6/6 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 21/21 |
| Pooled | 24/24 · 0/0/0 | 16/16 · 0/0/0 | 32/32 · 0/0/0 | 32/32 · 0/0/0 | 16/16 | 84/84 |

## World B1

| Seed | Arm | Online | Grounding | Transfer ±3 | Extrapolation ±4, ±5 | Interleaved | Paired episodes | Pairs |
|---|---|---|---|---|---|---|---|---|
| 822 | Frozen | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| 823 | Frozen | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| 824 | Frozen | 3/4 · 0/0/1 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| 825 | Frozen | 3/4 · 0/0/1 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| Pooled | Frozen | 14/16 · 0/0/2 | 16/16 · 0/0/0 | 8/8 · 0/0/0 | 16/16 · 0/0/0 | 16/16 · 0/0/0 | 32/32 · 0/0/0 | 16/16 |
| 822 | Plastic | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| 823 | Plastic | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| 824 | Plastic | 3/4 · 0/0/1 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| 825 | Plastic | 3/4 · 0/0/1 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| Pooled | Plastic | 14/16 · 0/0/2 | 16/16 · 0/0/0 | 8/8 · 0/0/0 | 16/16 · 0/0/0 | 16/16 · 0/0/0 | 32/32 · 0/0/0 | 16/16 |
| 822 | Reset | 0/4 · 0/1/3 | 0/4 · 3/1/0 | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 2/4 · 1/1/0 | 0/8 · 8/0/0 | 0/4 |
| 823 | Reset | 0/4 · 0/2/2 | 0/4 · 3/1/0 | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 2/4 · 1/1/0 | 0/8 · 8/0/0 | 0/4 |
| 824 | Reset | 0/4 · 0/2/2 | 0/4 · 3/1/0 | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 2/4 · 1/1/0 | 0/8 · 8/0/0 | 0/4 |
| 825 | Reset | 0/4 · 0/0/4 | 0/4 · 4/0/0 | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 2/4 · 2/0/0 | 0/8 · 8/0/0 | 0/4 |
| Pooled | Reset | 0/16 · 0/5/11 | 0/16 · 13/3/0 | 0/8 · 8/0/0 | 0/16 · 16/0/0 | 8/16 · 5/3/0 | 0/32 · 32/0/0 | 0/16 |

## World B2

| Seed | Arm | Online | Grounding | Transfer 3 | Extrapolation 4, 5 | Paired episodes | Pairs | Matched |
|---|---|---|---|---|---|---|---|---|
| 822 | Frozen | 1/4 · 0/3/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| 823 | Frozen | 1/4 · 0/3/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| 824 | Frozen | 1/4 · 0/3/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| 825 | Frozen | 2/4 · 0/2/0 | 0/8 · 8/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 0/3 |
| Pooled | Frozen | 5/16 · 0/11/0 | 24/32 · 8/0/0 | 12/16 · 4/0/0 | 24/32 · 8/0/0 | 24/32 · 8/0/0 | 12/16 | 9/12 |
| 822 | Plastic | 1/4 · 0/3/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| 823 | Plastic | 1/4 · 0/3/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| 824 | Plastic | 1/4 · 0/3/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| 825 | Plastic | 2/4 · 0/2/0 | 0/8 · 8/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 0/3 |
| Pooled | Plastic | 5/16 · 0/11/0 | 24/32 · 8/0/0 | 12/16 · 4/0/0 | 24/32 · 8/0/0 | 24/32 · 8/0/0 | 12/16 | 9/12 |
| 822 | Reset | 0/4 · 0/0/4 | 0/8 · 8/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 0/3 |
| 823 | Reset | 0/4 · 0/0/4 | 0/8 · 8/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 0/3 |
| 824 | Reset | 0/4 · 0/0/4 | 0/8 · 8/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 0/3 |
| 825 | Reset | 0/4 · 0/1/3 | 0/8 · 8/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 0/3 |
| Pooled | Reset | 0/16 · 0/1/15 | 0/32 · 32/0/0 | 0/16 · 16/0/0 | 0/32 · 32/0/0 | 0/32 · 32/0/0 | 0/16 | 0/12 |
| 822 | Appearance off | 0/4 · 0/4/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| 823 | Appearance off | 0/4 · 0/4/0 | 0/8 · 8/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 0/3 |
| 824 | Appearance off | 0/4 · 0/4/0 | 0/8 · 8/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 0/3 |
| 825 | Appearance off | 1/4 · 0/3/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| Pooled | Appearance off | 1/16 · 0/15/0 | 16/32 · 16/0/0 | 8/16 · 8/0/0 | 16/32 · 16/0/0 | 16/32 · 16/0/0 | 8/16 | 6/12 |

Error tuples give **expensive errors/decoy deliveries/wrong tries**. The selection and elimination counts in pooled rows give the number of seeds for that result.

| Seed | Arm | Online errors | Post-calibration errors | Selected event | Eliminated |
|---|---|---|---|---|---|
| 822 | Frozen | 0/0/7 | 0/0/48 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| 823 | Frozen | 0/0/3 | 0/0/7 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| 824 | Frozen | 0/0/6 | 0/0/39 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| 825 | Frozen | 0/0/3 | 0/0/35 | unbound × 1 | any_hand_empty × 1, valid_pickup × 1 |
| Pooled | Frozen | 0/0/19 | 0/0/129 | consumed_deposit × 3, unbound × 1 | any_hand_empty × 4, any_toggle_at_box × 3, valid_pickup × 4 |
| 822 | Plastic | 0/0/7 | 0/0/48 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| 823 | Plastic | 0/0/3 | 0/0/7 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| 824 | Plastic | 0/0/6 | 0/0/39 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| 825 | Plastic | 0/0/3 | 0/0/35 | unbound × 1 | any_hand_empty × 1, valid_pickup × 1 |
| Pooled | Plastic | 0/0/19 | 0/0/129 | consumed_deposit × 3, unbound × 1 | any_hand_empty × 4, any_toggle_at_box × 3, valid_pickup × 4 |
| 822 | Reset | 0/0/9 | 0/0/70 | unbound × 1 | — |
| 823 | Reset | 0/0/2 | 0/0/25 | unbound × 1 | — |
| 824 | Reset | 0/0/9 | 1/0/60 | unbound × 1 | — |
| 825 | Reset | 4/0/5 | 0/0/35 | unbound × 1 | — |
| Pooled | Reset | 4/0/25 | 1/0/190 | unbound × 4 | — |
| 822 | Appearance off | 65/0/5 | 36/0/74 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| 823 | Appearance off | 10/0/5 | 97/0/96 | unbound × 1 | any_hand_empty × 1, valid_pickup × 1 |
| 824 | Appearance off | 3/0/5 | 28/0/87 | unbound × 1 | any_hand_empty × 1, valid_pickup × 1 |
| 825 | Appearance off | 0/0/4 | 20/0/66 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| Pooled | Appearance off | 78/0/19 | 181/0/323 | consumed_deposit × 2, unbound × 2 | any_hand_empty × 4, any_toggle_at_box × 2, valid_pickup × 4 |

The extra-budget tuples give **curiosity retries / steps granted**. A grant extends the current search allowance and does not measure how many of those steps were spent.

| Seed | Arm | Online extra-budget work | Post-calibration extra-budget work |
|---|---|---|---|
| 822 | Frozen | 0/0 | 0/0 |
| 823 | Frozen | 0/0 | 0/0 |
| 824 | Frozen | 0/0 | 0/0 |
| 825 | Frozen | 1/59 | 0/0 |
| Pooled | Frozen | 1/59 | 0/0 |
| 822 | Plastic | 0/0 | 0/0 |
| 823 | Plastic | 0/0 | 0/0 |
| 824 | Plastic | 0/0 | 0/0 |
| 825 | Plastic | 1/59 | 0/0 |
| Pooled | Plastic | 1/59 | 0/0 |
| 822 | Reset | 1/62 | 0/0 |
| 823 | Reset | 1/61 | 0/0 |
| 824 | Reset | 0/0 | 0/0 |
| 825 | Reset | 4/159 | 0/0 |
| Pooled | Reset | 6/282 | 0/0 |
| 822 | Appearance off | 3/124 | 0/0 |
| 823 | Appearance off | 5/143 | 20/685 |
| 824 | Appearance off | 3/130 | 0/0 |
| 825 | Appearance off | 1/60 | 0/0 |
| Pooled | Appearance off | 12/457 | 20/685 |

## Same-history diagnostic

Each reset counter and its frozen comparator received the same recorded calibration histories with the reference event mapping. The B2 error tuple uses the same order as above.

| Seed | World | Counter | Transfer | Extrapolation | Paired episodes | Pairs | Coordinate candidates | B2 errors |
|---|---|---|---|---|---|---|---|---|
| 822 | B1 | Frozen | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | — |
| 823 | B1 | Frozen | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | — |
| 824 | B1 | Frozen | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | — |
| 825 | B1 | Frozen | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | — |
| Pooled | B1 | Frozen | 8/8 · 0/0/0 | 16/16 · 0/0/0 | 32/32 · 0/0/0 | 16/16 | 0 | — |
| 822 | B1 | Reset | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/4 | 0 | — |
| 823 | B1 | Reset | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/4 | 0 | — |
| 824 | B1 | Reset | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/4 | 31 | — |
| 825 | B1 | Reset | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/4 | 31 | — |
| Pooled | B1 | Reset | 0/8 · 8/0/0 | 0/16 · 16/0/0 | 0/32 · 32/0/0 | 0/16 | 62 | — |
| 822 | B2 | Frozen | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | 0/0/32 |
| 823 | B2 | Frozen | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | 0/0/5 |
| 824 | B2 | Frozen | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | 0/0/27 |
| 825 | B2 | Frozen | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | 0/0/16 |
| Pooled | B2 | Frozen | 16/16 · 0/0/0 | 32/32 · 0/0/0 | 32/32 · 0/0/0 | 16/16 | 0 | 0/0/80 |
| 822 | B2 | Reset | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 93 | 0/0/50 |
| 823 | B2 | Reset | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 93 | 0/0/20 |
| 824 | B2 | Reset | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 93 | 1/0/41 |
| 825 | B2 | Reset | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 62 | 0/0/25 |
| Pooled | B2 | Reset | 0/16 · 16/0/0 | 0/32 · 32/0/0 | 0/32 · 32/0/0 | 0/16 | 341 | 1/0/136 |

## Seed 825 diagnosis and comparison

In the pre-fix run, frozen 825 B2 calibration observed zero valid deposits and ended without a delivery operator. The reported starvation occurred in episode key 301. In the revised run, the retry granted 59 steps in that episode and the arm made its first valid deposit. Episode 301 ended after 58 steps instead of 160. The frozen and plastic arms each finished calibration with four valid deposits and solved the last two calibration episodes. [Pre-fix 825 receipt](../runs/phase_k6/validation-9e0b727/dev-825.json) · [Revised 825 receipt](../runs/phase_k6/dev-825.json)

The frozen arm eliminated both `valid_pickup` and `any_hand_empty`. Every observed recipient toggle during calibration accompanied consumption, leaving `consumed_deposit` and `any_toggle_at_box` with identical event signatures. The controller left the counting event unbound. Both the frozen and plastic arms timed out in all 28 post-calibration episodes. With the same histories and the reference event mapping, the frozen 825 diagnostic solved all four transfer, eight extrapolation, and eight paired episodes. Before the fix, reference mapping recovered its paired episodes while all ordinary transfer and extrapolation episodes still timed out. The revised result separates the recovered ability to find and perform delivery from the remaining ambiguity about which transitions to count. [Pre-fix 825 receipt](../runs/phase_k6/validation-9e0b727/dev-825.json) · [Revised 825 receipt](../runs/phase_k6/dev-825.json)

The appearance-off arm selected consumption on 822 and 825 and solved all 28 post-calibration episodes on each. Both incurred expensive errors, including 20 on 825. It timed out on every post-calibration episode on 823 and 824. The frozen arm still recorded fewer wrong tries than appearance-off on each seed. Across the four seeds it solved 84/112 B2 post-calibration episodes, with zero expensive errors and zero decoy deliveries. [822 receipt](../runs/phase_k6/dev-822.json) · [823 receipt](../runs/phase_k6/dev-823.json) · [824 receipt](../runs/phase_k6/dev-824.json) · [825 receipt](../runs/phase_k6/dev-825.json)

## Checkpoints

A recorded checkpoint has passed an exact SHA-256 export/import/export round trip. The last two columns report the maximum absolute frozen-counter parameter drift.

| Seed | Bytes | SHA-256 | Round-trip max Δθ | Frozen B1 max Δθ | Frozen B2 max Δθ |
|---|---|---|---|---|---|
| 822 | 3936901 | `e9fe9363c2f7843dd37feef048a155954094ef208e6bbcefc0702eab6f01d907` | 0.0 | 0.0 | 0.0 |
| 823 | 3936901 | `eaa33ac94f7c44b67dd6dd748bce645fc58ca6332a6b5bd496afa953cd270fe6` | 0.0 | 0.0 | 0.0 |
| 824 | 3936901 | `df29555bb22a5fe7510e0fdd24380a7a980f70b1d005d29a4cb1ba8c5f36394b` | 0.0 | 0.0 | 0.0 |
| 825 | 3936901 | `88cf75a529a19b406052ebc615a3ef95892b50dfabcf811cc443bcb49c912195` | 0.0 | 0.0 | 0.0 |

4/4 seeds produced exact SHA-256 round trips. Checkpoint sizes ranged from 3,936,901 to 3,936,901 bytes. Maximum round-trip parameter drift across seeds was 0.0.

## Computation

Each run used one CPU worker and one BLAS thread. The following wall and CPU totals include setup, calibration, selection, and evaluation in the child process. Peak RSS uses Linux child `ru_maxrss` in KiB.

| Scope | Wall s | CPU s | Peak child RSS KiB | Exit status |
|---|---|---|---|---|
| k6-starvation-policy-freeze-audit | 0.012 | 0.017 | 22,376 | 0 |
| k6-starvation-startup-static | 2.239 | 2.235 | 294,324 | 0 |
| k6-starvation-startup-units | 57.342 | 57.310 | 349,404 | 0 |
| k6-starvation-gate-821 | 811.070 | 810.832 | 359,232 | 0 |
| k6-starvation-822 | 738.389 | 738.216 | 358,292 | 0 |
| k6-starvation-823 | 890.737 | 890.521 | 358,976 | 0 |
| k6-starvation-824 | 874.035 | 873.783 | 359,196 | 0 |
| k6-starvation-825 | 684.208 | 684.019 | 360,048 | 1 |
| Pooled development | 890.746 span | 3186.538 | 360,048 max child | — |

Summed development wall time is 3187.370 s. Pooled wall span covers overlapping runs. Concurrent aggregate RSS was unavailable because the wrapper records individual child peaks. Accelerator memory is inapplicable. Per-phase times and NumPy and BLAS configuration are in the runtime files. The process receipts and ledger contain revision, source hashes, CPU, package versions, command, and thread configuration.

Phase cells give **wall seconds / CPU seconds**. The shared checkpoint phase includes familiar-room preparation, so the nested preparation entry is omitted.

| Seed | A training | Shared checkpoint | B online calibration | B post-calibration evaluation | Same history |
|---|---|---|---|---|---|
| 822 | 1.571 / 1.571 | 8.747 / 8.746 | 71.010 / 70.999 | 386.112 / 386.013 | 268.546 / 268.488 |
| 823 | 1.386 / 1.386 | 5.979 / 5.977 | 85.508 / 85.479 | 547.180 / 547.071 | 248.326 / 248.255 |
| 824 | 1.424 / 1.424 | 6.548 / 6.548 | 67.999 / 67.982 | 533.438 / 533.272 | 262.198 / 262.129 |
| 825 | 1.236 / 1.236 | 10.161 / 10.159 | 56.246 / 56.227 | 452.250 / 452.139 | 161.901 / 161.845 |
| Pooled | 5.617 / 5.617 | 31.435 / 31.430 | 280.763 / 280.686 | 1918.980 / 1918.495 | 940.970 / 940.718 |

| Seed | A action probes | A visual labels | A counter examples | A solver iterations | A objective calls | A non-success fits | B online coordinate candidates | B online + post-cal steps | B2 measured curiosity edges |
|---|---|---|---|---|---|---|---|---|---|
| 822 | 10 | 30 | 80 | 133 | 2403 | 62 | 155 | 10200 | 1645696 |
| 823 | 10 | 30 | 80 | 116 | 2042 | 55 | 155 | 13206 | 5585600 |
| 824 | 10 | 30 | 80 | 198 | 2025 | 33 | 186 | 13670 | 1183824 |
| 825 | 10 | 30 | 80 | 153 | 2241 | 50 | 155 | 16841 | 1569760 |
| Pooled | 40 | 120 | 320 | 600 | 8711 | 200 | 651 | 53917 | 9984880 |

B steps count recorded transitions, including algorithm-selected, forced-prefix, and terminal steps. Separate neural inference call totals were unavailable from the evaluator. Same-history coordinate candidates are reported in their own table. There was no cross-seed selection or tuning. The frozen algorithm's dimensions and complexity are documented in the agent design and gate report. [Agent design](phase-k6-agent-design.md) · [Gate computation](phase-k6-gate-results.md)

## Receipts

- 822 [scientific](../runs/phase_k6/dev-822.json) · [runtime](../runs/phase_k6/dev-822-runtime.json) · [process](../runs/phase_k6/dev-822-process.json)
- 823 [scientific](../runs/phase_k6/dev-823.json) · [runtime](../runs/phase_k6/dev-823-runtime.json) · [process](../runs/phase_k6/dev-823-process.json)
- 824 [scientific](../runs/phase_k6/dev-824.json) · [runtime](../runs/phase_k6/dev-824-runtime.json) · [process](../runs/phase_k6/dev-824-process.json)
- 825 [scientific](../runs/phase_k6/dev-825.json) · [runtime](../runs/phase_k6/dev-825-runtime.json) · [process](../runs/phase_k6/dev-825-process.json)
- 821 [scientific](../runs/phase_k6/gate-821.json) · [runtime](../runs/phase_k6/gate-821-runtime.json)
- [Pre-fix validation receipts](../runs/phase_k6/validation-9e0b727/)
- [Execution ledger](../runs/phase_k6/cost-ledger.jsonl)

