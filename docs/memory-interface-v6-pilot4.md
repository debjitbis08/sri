# Memory interface v6 pilot 4: closed-biased learned gates (plan)

2026-11-26. The user approved the next step proposed after [pilot 3](memory-interface-v6-pilot3.md) ("yes run it").
The design is mine. Probe seed 520, heads only, v5's world; `experiments/memory_interface_v6_pilot4.py`. It reuses
pilot 3's training code: an optional fixed-gate argument was added to `train` in
`experiments/memory_interface_v6_pilot3.py`, and pilot 3's own behaviour is unchanged.

## Fits (3)

| arm | gates | fractions |
|---|---|---|
| `learned-c` | pilot 3's learned priced gates, with logits initialised so P(gate > 0) = 0.1 (pilot 3: 0.5) | 0.05, 0.8 |
| `force13` | fixed: relation 13 (the parity set pilot 3 opened at 51 rows) open, all others closed; all told rows | 0.05 |

The references are pilot 3's `closed-all` and `learned` and pilot 2's `routed`, all with the same seed and schedule.

## Readings (fixed before the run)

Heads exact on untold rows.

- **`closed on perm at 51`**: no perm relation open at the end of `learned-c` f0.05.
- **`learned-c matches closed-all at 51`**: perm map exact ≥ pilot 3 `closed-all`'s − 0.02 (≥ 0.935).
- **`opens parity at 819`**: at least 4 of 7 parity relations open at the end of `learned-c` f0.8.
- **`learned-c approaches routed at 819`**: parity map exact ≥ pilot 2 `routed`'s − 0.10 (≥ 0.90) and ≥ `closed-all`'s
  + 0.10.
- **`one open relation harms 51-row perm`**: `force13` perm map exact ≤ `closed-all`'s − 0.05. If it passes, pilot 3's
  51-row loss comes at least partly from one memorising relation sharing the bases; if not, from the half-open start.

**Expected [hypothesis]**: with fewer sampled openings early, perm at 51 moves toward `closed-all`, and parity at 819
moves toward `routed`, since parity's large NLL should still pay for opening. Risk: parity gates open late or not at
all, because E_nl learns little while they are mostly closed.

## Computation

`reports/memory-interface-v6-pilot4-runtime.json`. 3 fits on 3 workers, about 40 minutes wall.
