# Phase K.6 smoke results

**Smoke seed 826 passed the full matrix.** It ran once on clean commit `037617c2c44bed12fbcd41768689dcb800ba28e0`, with the policy from `902a0f1eea35f27fcb482f8859310c5e26723b60`. The two runner changes authorized 826 and routed its receipts to smoke-specific files. All 21 startup unit tests passed and the separate static audit found zero violations. No development or confirmation seed was run in this smoke evaluation.

## Source lock and startup

The source lock compared the SHA-256 of all 8 tracked K.6 core files with the baseline commit. The K.4 and K.5 cores, numeric runtime, world generator, agent design, and world gate contract also matched the baseline.

| Core file | SHA-256 |
|---|---|
| src/phase_k6_core/__init__.py | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| src/phase_k6_core/agent.py | `9c2f0d8498678cf4d1c4ba4aabe3c79cd022dec6a8d369baff0a7613be748c0a` |
| src/phase_k6_core/counter.py | `72942a7fca033dfb8f5463f1979161106de9fbeea9350735a9e932bf14a8cd14` |
| src/phase_k6_core/evidence.py | `497baf036cd1f6440fc38a0db42a0fede05f452ef4ef894421dcd9ac9e550581` |
| src/phase_k6_core/grounding.py | `bb500d666c1d3ecd8cb2d15a729464092b692b10691a7d3f121c488a4b722005` |
| src/phase_k6_core/interface.py | `af406b8c659ccd72499856f16c98da739d6ef8f52b1d16b4232ac8dd563e9893` |
| src/phase_k6_core/outcome_curiosity.py | `f71dc9d3ab4d92bdfb8cec13da83eb160c0cd0a5c9330a196f5703aa90799dc0` |
| src/phase_k6_core/persist.py | `a390b7239a0fc6392beab89b9ced97b3fd34062f8dc99f5f7f3d4895b8fb5a93` |

| Gate | Result |
|---|---|
| G-K6-1 | Pass |
| G-K6-2 | Pass |
| G-K6-3 | Pass |

Episode cells show **solved/total · timeout/under/over counts**. A dash denotes an unexecuted or inapplicable measurement. Online calibration is separate from evaluation. Pair scores require both paired histories and their first stop decisions to be correct.

## World A

| Grounding | Extrapolation | Interleaved | Paired episodes | Pairs | Direct one-hot |
|---|---|---|---|---|---|
| 6/6 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 21/21 |

## World B1

| Arm | Online | Grounding | Transfer ±3 | Extrapolation ±4, ±5 | Interleaved | Paired episodes | Pairs |
|---|---|---|---|---|---|---|---|
| Frozen | 3/4 · 0/0/1 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| Plastic | 3/4 · 0/0/1 | 4/4 · 0/0/0 | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 |
| Reset | 0/4 · 0/2/2 | 0/4 · 3/1/0 | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 2/4 · 1/1/0 | 0/8 · 8/0/0 | 0/4 |

## World B2

| Arm | Online | Grounding | Transfer 3 | Extrapolation 4, 5 | Paired episodes | Pairs | Matched |
|---|---|---|---|---|---|---|---|
| Frozen | 0/4 · 0/4/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| Plastic | 0/4 · 0/4/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |
| Reset | 0/4 · 0/0/4 | 0/8 · 8/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 0/3 |
| Appearance off | 1/4 · 0/3/0 | 8/8 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 3/3 |

Error tuples give **expensive errors/decoy deliveries/wrong tries**. The hypothesis tables summarize the final calibration outcome for each arm.

| Arm | Online errors | Post-calibration errors | Selected event | Eliminated |
|---|---|---|---|---|
| Frozen | 0/0/4 | 0/0/24 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| Plastic | 0/0/4 | 0/0/24 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |
| Reset | 0/0/4 | 0/0/32 | unbound × 1 | — |
| Appearance off | 2/0/6 | 32/0/68 | consumed_deposit × 1 | any_hand_empty × 1, any_toggle_at_box × 1, valid_pickup × 1 |

Extra-budget tuples give **curiosity retries / steps granted**.

| Arm | Online extra-budget work | Post-calibration extra-budget work |
|---|---|---|
| Frozen | 1/58 | 0/0 |
| Plastic | 1/58 | 0/0 |
| Reset | 1/61 | 0/0 |
| Appearance off | 1/64 | 0/0 |

## Same-history diagnostic

Frozen and reset counters received the same calibration histories with the reference event mapping.

| World | Counter | Transfer | Extrapolation | Paired episodes | Pairs | Coordinate candidates | B2 errors |
|---|---|---|---|---|---|---|---|
| B1 | Frozen | 2/2 · 0/0/0 | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | — |
| B1 | Reset | 0/2 · 2/0/0 | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/4 | 31 | — |
| B2 | Frozen | 4/4 · 0/0/0 | 8/8 · 0/0/0 | 8/8 · 0/0/0 | 4/4 | 0 | 0/0/16 |
| B2 | Reset | 0/4 · 4/0/0 | 0/8 · 8/0/0 | 0/8 · 8/0/0 | 0/4 | 124 | 0/0/24 |

## Checkpoint

The 3,936,901-byte K601 checkpoint passed export/import/export SHA-256 equality. Its digest is `057d201c336a799c91178671ecaca856c6e28231094ca6a5ceb73217bb94a897`. The round-trip result was `max |Δθ| = 0.0`. Frozen parameter drift was 0.0 in B1 and B2.

## Computation

One CPU worker and one BLAS thread ran the smoke matrix. The child peak below is Linux `ru_maxrss` in KiB. The process receipt contains the clean revision, file hashes, command, package versions, device, and thread configuration. The separate runtime receipt contains NumPy and BLAS configuration and per-phase times.

| Ledger label | Wall s | CPU s | Peak child RSS KiB | Exit status |
|---|---|---|---|---|
| k6-smoke-source-lock | 0.059 | 0.080 | 22,688 | 0 |
| k6-smoke-startup-units | 57.339 | 57.299 | 349,096 | 0 |
| k6-smoke-startup-static | 2.158 | 2.156 | 294,436 | 0 |
| k6-smoke-826 | 602.370 | 602.185 | 359,272 | 0 |

| Phase | Wall s | CPU s |
|---|---|---|
| k6_appearance_off_b2_b2_calibration | 14.504 | 14.496 |
| k6_appearance_off_b2_b2_evaluation | 56.316 | 56.300 |
| k6_counter_reset_b1_calibration | 0.075 | 0.075 |
| k6_counter_reset_b1_evaluation | 0.040 | 0.040 |
| k6_counter_reset_b2_calibration | 35.878 | 35.871 |
| k6_counter_reset_b2_evaluation | 214.510 | 214.444 |
| k6_full_frozen_cnt_b1_calibration | 0.025 | 0.025 |
| k6_full_frozen_cnt_b1_evaluation | 0.010 | 0.010 |
| k6_full_frozen_cnt_b2_calibration | 21.363 | 21.355 |
| k6_full_frozen_cnt_b2_evaluation | 31.726 | 31.717 |
| k6_full_plastic_cnt_b1_calibration | 0.061 | 0.061 |
| k6_full_plastic_cnt_b1_evaluation | 0.010 | 0.010 |
| k6_full_plastic_cnt_b2_calibration | 22.332 | 22.322 |
| k6_full_plastic_cnt_b2_evaluation | 32.098 | 32.087 |
| preparation | 7.131 | 7.121 |
| same_history | 162.401 | 162.359 |
| shared_checkpoint | 7.210 | 7.200 |
| world_a_evaluation | 0.017 | 0.017 |
| world_a_training | 1.664 | 1.664 |

World A used 10 action probes, 30 visual labels, and 80 counter episodes. The optimizer logged 131 iterations, 2218 objective calls, and 48 non-success fits.

B1 and B2 online calibration evaluated 186 coordinate candidates. Online and post-calibration arms recorded 9,985 transition steps and 3,144,928 measured B2 curiosity edge checks. These counts exclude the separately reported same-history diagnostic. Transition steps include forced prefixes and terminal actions. Separate inference-call totals were unavailable.

The smoke used the established algorithm and evaluation budget. No selection or tuning used the smoke outcome. The original algorithm and complexity are recorded in the frozen agent design. [Agent design](phase-k6-agent-design.md)

## Receipts

- [Deterministic smoke receipt](../runs/phase_k6/smoke-826.json)
- [Smoke runtime](../runs/phase_k6/smoke-826-runtime.json) · [Process receipt](../runs/phase_k6/smoke-826-process.json)
- [SHA-256 lock](../runs/phase_k6/smoke-826-source-lock.sha256)
- [Startup units](../runs/phase_k6/k6-smoke-startup-units.json) · [Static audit](../runs/phase_k6/k6-smoke-startup-static.json)
- [Execution ledger](../runs/phase_k6/cost-ledger.jsonl)
