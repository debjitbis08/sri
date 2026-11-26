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

## Results (ran 2026-11-26)

Heads exact on untold rows, seed 520. 32 min wall for 3 fits.

| fit | gates open at end | perm map | perm set | parity map | parity set | cond map | cond set |
|---|---|---|---|---|---|---|---|
| `learned-c` f0.8 | none | 1.000 | 1.000 | 0.000 | 0.000 | 0.750 | 0.667 |
| `learned-c` f0.05 | none | 0.890 | 0.683 | 0.000 | 0.000 | 0.044 | 0.000 |
| `force13` f0.05 | 13 (forced) | 0.917 | 0.841 | 0.001 | 0.000 | 0.078 | 0.000 |
| pilot 3 `learned` f0.8 | 7 parity, 2 cond | 1.000 | 1.000 | 0.866 | 0.688 | 1.000 | 0.857 |
| pilot 3 `learned` f0.05 | 13 | 0.798 | 0.220 | 0.000 | 0.000 | 0.174 | 0.000 |
| pilot 3 `closed-all` f0.05 | none | 0.955 | 0.802 | 0.002 | 0.000 | 0.044 | 0.002 |

Readings:

- **`closed on perm at 51`: pass**, but every gate closed, at both sizes.
- **`opens parity at 819`: fails.** No gate opened. Parity's P(open) fell steadily from 0.1 to 0.001 while its NLL
  stayed at 35 nats per row: 819 rows × 35 nats ≈ 28,700 nats of possible gain, against a 1,730-nat price.
- **`learned-c approaches routed at 819`: fails** (parity 0.000).
- **`learned-c matches closed-all at 51`: fails narrowly.** Perm maps 0.890 against 0.955; well above pilot 3's 0.798.
- **`one open relation harms 51-row perm`: fails** (0.917 against 0.955, −0.038; bar −0.05). One memorising
  relation sharing the bases costs little, so pilot 3's 51-row loss came mainly from its half-open start.

What it shows:

- **The gate's gradient sees only the current gain, not the potential one.** With the gate rarely open, E_nl barely
  trains. Opening then gains nothing at the margin, the price pushes the gate shut, and E_nl never gets the training
  that would make opening pay. Pilot 3 escaped this only because its half-open start trained E_nl, and that start is
  what cost accuracy. This is the exploration problem of gradient-trained gates: a route has to be trained before it
  can be judged.
- **The likely repair is a shadow route.** Train the nonlinear route all the time on a parallel shadow head per
  relation that never feeds the output. The gate then compares the main route with an already trained alternative,
  and the main heads are never exposed to E_nl before their gate opens. The cost is about twice the head compute. The
  price still has to stop memorisation at 51 rows: parity at 51 (51 × 35 ≈ 1,800 nats against 1,014) would open.
- **Single-run noise is unmeasured.** Runs that differ only in sampled gates, or in one forced relation, give 51-row
  perm maps from 0.890 to 0.955. Differences of a few hundredths at 51 rows may be within training noise on one seed;
  repeats with different batch orders would measure it.

One seed, the selection seed; nothing confirmed. Next step is the user's.
