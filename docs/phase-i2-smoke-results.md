# Phase I.2 smoke results (seed 660)

2026-12-03. Contract: [phase-i2-contract.md](phase-i2-contract.md), frozen at commit `dac0d14`
(branch `phase-i2-freeze`, core SHA-256 `4bbf760b…`). One run on seed 660. The working tree was
clean at start and at end. Receipts: `reports/phase-i2-smoke.json.gz` and
`reports/phase-i2-smoke-runtime.json`. **Confirmation seeds 746–750 were not run.**

**Verdict: hold. 10 of 22 bars pass.** The full agent fails continual acquisition on all three
Tier A curricula. On C1 and C2, the `simple_mlp` baseline does better than the full agent. On C3,
several mechanism ablations do better too. Development seeds 31–37 gave a much better picture, so
the development work appears to have overfitted those seeds.

## Pass bars

| Check | Result | Values |
| --- | --- | --- |
| C1 late ≥ 0.80, no-V2 ≤ 0.35 | FAIL | full 0.625, no-V2 0.00 |
| C1 early beats controls by 0.25 | FAIL | +0.50 cold, +0.33 no-vocab, +0.17 incompatible |
| C1 untrained collapse | PASS | untrained 0.00 |
| C2 late ≥ 0.80, no-V2 ≤ 0.35 | FAIL | full 0.125, no-V2 0.25 |
| C2 early beats controls | PASS | +0.33 against each |
| C2 untrained collapse | FAIL | full is only 0.125 above untrained |
| C3 late ≥ 0.80, no-V2 ≤ 0.35 | FAIL | full 0.375, no-V2 0.00 |
| C3 early beats controls | FAIL | +0.17 against each |
| C3 untrained collapse | FAIL | full is only 0.375 above untrained |
| H1a full beats no-pruning | FAIL | no-pruning higher: overall −0.44, early −0.33 |
| H2a synthesis beats fixed families | FAIL | expansion ratio 1.33, solve −0.31 |
| H2b hierarchy used in ≥ 8/16 | FAIL | DAG admitted; used in 6 of 16 target episodes |
| CLUTRR | PASS | 0.92 (views3 k5–6 0.94 vs mlp 0.82) |
| Tier B external competence | FAIL | B4 BoxPush 0.40, B5c PickupLoc 0.25 (B2, B3 1.00; B5d 227.5) |
| B5a DoorKey | PASS | late 1.00, early +0.75 |
| B5b HiddenLock | PASS | late 0.83, early +0.75 (cold 0.00) |
| B6 retention | PASS | all ≥ 1.00 |
| Anti-Minton | PASS | ratio 1.00, no unrelated programs |
| C1 recycled ids | PASS | late 1.00 |
| Latency ≤ 8 ms, all tracks | FAIL | 9 of 64 tracks above; worst 84.9 ms (C1 history-k), full arm C1 29.9 ms, B5c 42.1 ms |
| PI02 budget and round-trip | PASS | 40 runs, max 2,120,386 B |
| Untrained makes inference calls | PASS | all Tier B stages |

## Tier A target results (late solve rate; early AULC in brackets)

| Arm | C1 | C2 | C3 |
| --- | --- | --- | --- |
| full (`causal_constructor_full`) | 0.625 (0.50) | 0.125 (0.33) | 0.375 (0.17) |
| `matched_simple_transition_baseline` | **1.00 (1.00)** | **1.00 (0.67)** | not run |
| `cold_start_full` | 0.00 | 0.125 | 0.00 |
| `continual_weights_only_no_vocab` | 0.125 | 0.25 | 0.00 |
| `incompatible_curriculum_control` | 0.00 | 0.25 | 0.00 |
| `no_latent_var_invention` | 0.00 | 0.25 | 0.00 |
| `no_cf_pruning_stitch_ablation` | | | **0.875 (0.50)** |
| `no_l2_setter_confirm_ablation` | | | **1.00 (0.33)** |
| `fixed_skill_families_i1_baseline` | | | **0.625 (0.50)** |
| `backward_relevance_slicing_ablation` | | | 0.375 (0.17) |
| `flat_synthesized_constructor_ablation` | | | 0.375 (0.17) |
| `interpreted_constructor_ablation` | | | 0.375 (0.17) |
| `no_transport_s_nodes_ablation` | | | 0.25 (0.17) |
| `l1_observational_system_baseline` | | | 0.00 |

Every arm that ran the source stages solved them all at 1.00, with these exceptions:
- C3 D2: 0.75 for no-vocab and no-pruning.
- C3 D3: 0.00 for no-vocab and the L1 baseline.
- C2 D1: 0.50 for `simple_mlp`.

The target failures are therefore transfer failures, not failures to learn the sources.

Tier B, full arm: B1 0.92, B2 1.00, B3 1.00, B4 0.40, B5a 1.00, B5b 0.83, B5c 0.25, B5d 227.5.
`simple_mlp` arm: B4 1.00, B5b 0.67, B5c 0.25, but B5d only 5.5. Cold starts: B5c 0.875,
B5b 0.00.

## What this shows, and what it does not

- **Development generalised poorly.** On development seeds the full agent reached C2 and C3 target
  late 1.00 on all four seeds, and C1 0.88–1.00. On seed 660 it reaches 0.125–0.625. The fixes in
  [phase-i2-remediation.md](phase-i2-remediation.md) were chosen by looking at seeds 31–37, so
  those seeds no longer give an unbiased estimate. This is one held-out seed; the size of the gap
  is not estimated.
- **The constructor's added mechanisms did not help on seed 660.**
  - On C3, removing pruning or removing L2 setter confirmation gave *higher* target solve rates than
    the full agent. Fixed skill families also beat full synthesis, with fewer expansions.
  - Hypotheses H1a, H2a and H2b are not supported on this seed.
  - On seed 31 in development, the no-pruning and fixed-families arms also matched or beat full
    (contract §6). So this was expected, not a surprise.
- **The simpler transition model transferred better on C1 and C2.** Why is not known; nothing was
  run after the smoke to look into it.
- **B5c is weak in the continual stream (0.25) but not from cold (0.875).** This matches
  development (contract §6) and stays undiagnosed. B4 BoxPush (0.40) is a new failure not seen in
  development.
- **Latency remains a defect:** the full arm's C1 target runs at 29.9 ms P50, against a target of
  8 ms.
- **B5b passes**, and the B5b fix from development is consistent with that. But this receipt does not
  record whether a setter was confirmed, so the pass is not evidence that the hidden lock was
  identified.

## Computation

The smoke used 582.1 s wall and 1,723.5 s aggregate worker CPU (3 workers, spawn,
single-threaded torch/BLAS). Per-job times, peak RSS, latencies and sleep-phase times are in the
runtime receipt; peak RSS is per worker, not for the whole job. For selection cost before the smoke,
see [contract §7](phase-i2-contract.md).

## Next step

This step is the user's to decide. Per the contract, no confirmation seeds were run and nothing was
changed after the smoke.
