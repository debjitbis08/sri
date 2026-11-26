# Memory interface v6 pilot 2: per-relation routes with rollback (plan)

2026-11-26. The user approved the design proposed after the [escalation analysis](escalation-analysis.md) ("yes run
it"). It keeps pilot 1's held-out check-row guard and changes what failed there. The design and constants are mine.
Probe seed 520, heads only, v5's world; `experiments/memory_interface_v6_pilot2.py`.

## Design

- **Two senses, gated per relation.** E_lin = normalize(zW + w₀) (linear) and E_nl = v4's two-layer encoder.
  Relation r reads E_r = normalize(E_lin + g_r E_nl) with a hard gate g_r ∈ {0, 1}. Heads are v6's K = 4 soft-OR
  bilinear heads. E_nl is trained only by relations whose gate is open. There is no penalty; the gates are the
  capacity control.
- **Escalation per relation, with rollback (`routed`).** Every 2,000 updates the readout is read in full on fit and
  check rows (the 80/20 split of v6). A relation qualifies for a trial when its fit error is above 0.01 and fell by
  less than 10% over 4 checks, and its check error is above 0.01. A trial opens its gate. One trial runs at a time,
  shared by the relations that qualify at the same check. After 2 checks the gate is kept if the relation's check
  miss (1 − F1) fell to at most 0.9 of its value at the trial's start. Otherwise the relation is rolled back: its
  gate closes, and its head weights and their Adam state are restored to the trial start; E_nl and its Adam state are
  restored too if no gate is left open. A kept gate stays open with no further steps, so there is no extra wait.
- **Schedule.** Learning rate 3e-3, constant for 90% of training and then cosine to 0. No trial starts unless it can
  be judged before the decay.
- The trigger is the fit error, not the loss, so partly linear rules cannot hide a stall.
- The episodic store is left out. It affects only told-row reads, which pilot 1 reported.

## Fits (7)

| arm | gates | fractions |
|---|---|---|
| `routed` | closed, opened per relation by escalation | 0.05, 0.8 |
| `closed` | never open | 0.05, 0.8 |
| `open` | open from the start | 0.05, 0.8 |
| `closed-permonly` | never open; trained on the 6 perm relations only | 0.05 |

## Readings (fixed before the run)

Heads exact on untold rows.

- **`holds at 51`**: no perm relation's gate is open at the end of `routed` f0.05.
- **`opens parity at 819`**: at least 4 of the 7 parity relations are open at the end of `routed` f0.8.
- **`routed matches closed at 51`**: perm map exact ≥ `closed`'s − 0.02.
- **`routed approaches open at 819`**: parity map exact ≥ `open`'s − 0.10 and ≥ `closed`'s + 0.10.
- **`perm-only lifts 51-row perm`**: `closed-permonly` perm map exact ≥ `closed`'s + 0.10. If it passes, sharing
  capacity with unfittable relations is a cause of pilot 1's weak 51-row perm; if not, row count is the likelier one.
- **Context**: `open` at 51 shows whether the nonlinear sense memorises in this setup. Pilot 1's `fixed` and
  `escalate` used a different schedule and sense, so they are not directly comparable.

**Expected [hypothesis]**: `holds at 51` passes because rejected trials roll back. At 819, parity's gates open early,
since its fit error is stuck, and are kept. `routed` lands near `open` on parity and near `closed` on perm. Open
risks: E_nl starts untrained when a gate first opens, so two checks may be too short to show a check-row gain; and a
kept gate also lets that relation's gradient reshape E_nl for the other open relations.

## Scaling

- The per-relation codes cost O(R · n · d) memory for each read, against O(n · d) for a shared code.
- The decisions are per relation, so a spurious keep affects only its own relation.
- The full check reads cost as in v6. They are cheap at n = 1,024 and would need sampling at larger n.

## Computation

`reports/memory-interface-v6-pilot2-runtime.json`: train and check wall time per fit. 7 fits on 4 workers (GPU
memory 3.6 GB), about an hour wall.
