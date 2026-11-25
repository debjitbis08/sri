# Memory interface v3: stabilisation probe (plan)

2026-11-25. A probe, not a frozen contract: it chooses training settings for a v4 contract. Runner
`experiments/memory_interface_v3_stabilisation_probe.py`. Requested by the user after two reviews of the
[heads-only diagnostic](memory-interface-v3-heads-diagnostic.md). The variants are mine, following the first review.

## Why

The diagnostic found the v3 heads under-regularised and unstable: they generalise early and then overfit, collapse in
most runs, and reach 0.94 of untold rows only with weight decay on every parameter and 4× updates, a value selected on
the untold rows themselves. The predictor got no tuning at all. Before v4 compares the two learners, both get the same
chance at good settings, chosen without touching the untold rows.

## Setup

v3 at n = 1,024, probe seed 520 only. Of each relation's 819 told rows, 82 (10%, own generator) are held out as
**validation** and never trained on. v3's 205 untold rows are read for reporting only. Each run reads train,
validation and untold rows 12 times during training.

Heads (AdamW; decay "BC" = only the bilinear forms B and the relation codes, so not the encoder before normalisation,
the biases or the gain):

| Variant | lr | decay | on | updates | gain |
|---|---|---|---|---|---|
| `h-base` (v3) | 1e-2 | 0 | — | 48,000 | learned |
| `h-lr3e-3` | 3e-3 | 0 | — | 48,000 | learned |
| `h-wdBC` | 1e-2 | 0.1 | BC | 48,000 | learned |
| `h-wdBC-lr3e-3` | 3e-3 | 0.1 | BC | 48,000 | learned |
| `h-wdBC-lr3e-3-g1` | 3e-3 | 0.1 | BC | 48,000 | fixed at 1 |
| `h-wdall-lr3e-3` | 3e-3 | 0.1 | all | 48,000 | learned |
| `h-wdBC-x4` | 1e-2 | 0.1 | BC | 192,000 | learned |
| `h-wdBC-lr3e-3-x4` | 3e-3 | 0.1 | BC | 192,000 | learned |

Predictor (AdamW lr 3e-3, decay on weight matrices and relation codes, not biases), trained on the codes of `h-base`
so that only the predictor's training changes: `p-base` (v3), `p-wd0.1`, `p-wd1`, `p-wd0.1-x4` (192,000 updates).

## Selection rule (fixed before the run)

Per learner, the variant whose **end state** has the highest validation map exact; ties go to validation set F1, then
fewer updates. Untold rows are never used to choose. The best validation point within each run is also reported, as
the value early stopping would give, but it is not the selection. Collapses (train map exact falling by more than
0.2 between reads) are counted per run.

## What it can and cannot show

It can show whether a lower learning rate or targeted decay removes the collapses, and whether the predictor gains
from decay as the heads did. It cannot establish anything across seeds. The chosen settings go into a v4 contract on
fresh seeds at every n, with chains and the critic arms.

## Computation

12 fits at n = 1,024 on one GTX 1650, three at a time. Estimate from the diagnostic: about 1,250 s per 48,000-update
heads fit and 4,500 s per 192,000-update fit; predictor fits not yet timed. Each report holds its own runtime. This
whole probe is selection cost for v4.

The queue script `runs/memory-interface-v3-stabilisation-probe/queue.sh [pid to wait for]` runs heads variants, then
predictor variants, then the summary, skipping variants whose report exists.
