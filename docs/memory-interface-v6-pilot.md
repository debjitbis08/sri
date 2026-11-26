# Memory interface v6 pilot: escalation on the probe seed (plan)

2026-11-26. The user asked for a smaller run than [v6](memory-interface-v6.md)'s 45 fits ("Can't we do any smaller
run???"). This pilot runs the frozen `escalate` heads unchanged (`experiments/memory_interface_v6.py`) on probe seed
520 only, heads only (no predictor, no chains), at f = 0.05 (51 told rows) and 0.8 (819), with one control:

- **`fixed`**: the same residual sense, 80/20 fit/check split and store; λ held at λ₀ = 0.64, no trials. It separates
  the escalation rule from the sense, which v6 cannot.

4 fits, `experiments/memory_interface_v6_pilot.py`, about 40 minutes wall on one GPU. Seed 520 is the selection seed
(general probe, diagnostic, the adaptive rule's check), so this is a pilot, not confirmation; v6's fresh seeds stay
unread. If the pilot leads to changing `escalate`, that is a v6 amendment before its main run.

## Readings (fixed before the run)

Heads at threshold 0, per family (perm, parity, cond) and kind (map, set), on untold rows unless stated.

- **Mechanics**: λ at the end, trials started and kept, with the families of their relations; store rows; combined
  told exact.
- **`holds at 51`**: at f = 0.05 no perm relation kept a trial.
- **`relaxes for parity at 819`**: at f = 0.8 some parity relation kept a trial.
- **`escalation helps parity`**: `escalate` parity map exact at 0.8 ≥ `fixed`'s + 0.10.
- **`escalation costs nothing at 51`**: `escalate` perm map exact at 0.05 ≥ `fixed`'s − 0.02.
- Context, not a mark: the adaptive rule on the same seed and world (reports `memory-interface-v6-lambda-check-f*`;
  heads told map exact 0.55 at 51 rows, 0.70 at 819, all relations together).

**Expected [hypothesis]**: `holds at 51` and `escalation costs nothing at 51` pass; at 819 the outcome is open. The
likeliest failure is that halving from 0.64 moves parity's check rows too little within two checks, so trials are
reverted and `escalate` equals `fixed`.

## Computation

Runtime in `reports/memory-interface-v6-pilot-runtime.json` (heads wall and check wall per fit).

## Results (ran 2026-11-26)

Heads exact on untold rows (F1 in brackets), seed 520:

| fit | λ end | trials started / kept | perm map | perm set | parity map | parity set | cond map | cond set |
|---|---|---|---|---|---|---|---|---|
| `escalate` f0.05 | 0.64 | 5 / 0 | 0.622 | 0.212 (0.34) | 0.004 | 0.000 | 0.013 | 0.000 |
| `fixed` f0.05 | 0.64 | — | 0.643 | 0.244 (0.33) | 0.000 | 0.000 | 0.011 | 0.000 |
| `escalate` f0.8 | 0.08 | 4 / 3 | 1.000 | 1.000 | 0.134 (0.64) | 0.003 (0.50) | 0.821 | 0.148 (0.60) |
| `fixed` f0.8 | 0.64 | — | 1.000 | 1.000 | 0.000 (0.34) | 0.000 (0.30) | 0.751 | 0.026 (0.41) |

Readings:

- **`holds at 51`: pass.** No trial was kept at 51 rows. Trials started five times, all for parity or cond relations
  (persistent failure with failing check rows), and each was reverted because check rows did not improve. Perm
  relations never started one.
- **`relaxes for parity at 819`: pass.** Trials kept at 34,000, 42,000 and 48,000 updates; the kept relations were
  parity (4, 5, 7, 15, 18) and cond (16, 19).
- **`escalation helps parity`: pass, narrowly.** Parity map exact 0.134 against 0.000 (+0.134; bar +0.10).
- **`escalation costs nothing at 51`: fails narrowly.** Perm map exact 0.622 against 0.643 (−0.021; bar −0.02).
  Reverted trials leave the nonlinear part slightly larger (|u| / |lin| 0.052 against 0.047); the gap is within what
  one seed can show.

What it shows:

- **The guard does what it was for.** At 51 rows the rule tried to relax for relations it could not fit (parity, cond)
  and backed off each time because held-out told rows did not improve. At 819 the same test let the change through.
- **Escalation is too slow for the budget.** At 819 rows the first kept trial came at 34,000 of 48,000 updates; λ was
  still falling when training ended (0.08, every trial after the first kept). Parity's fit rows (0.126) are no
  better than its check rows (0.120): parity is underfitted, not memorised. The general probe needed the equivalent of
  about 0.01 for parity to fit.
- **51 rows stays partial on this sense.** Perm maps 0.62 and sets 0.21 with or without escalation, below the
  diagnostic's linear-encoder K = 2 readout (1.000 from 51 rows); the readout here trains on 41 rows.
- **The store is too small at 819.** Combined told map exact 0.68 (readout alone about 0.63) because thousands of
  told rows fail and the store holds 1,024.

One seed, the selection seed; nothing confirmed. The pace (P, TRIAL, halving) and the training length are the
evident levers; changing them is a v6 amendment and the user's decision.

Computation: 1,630 s wall for the 4 fits run together on one GPU (heads 1,623 s each; escalation checks 8.2–8.6 s
per fit).

Review (2026-11-26): [escalation analysis](escalation-analysis.md) traces the slow escalation to a hidden stall (parity
is partly linear, so its loss keeps falling), an 8,000-update cost per kept halving, and a cosine schedule with 8% of
its budget left at the first parity trial. It also lists what breaks at scale.
