# Memory interface v3: v2 with unit-norm sense codes (contract)

2026-11-25. Frozen when committed with `experiments/memory_interface_v3.py` (a wrapper over v2's wrapper over v1's
runner). Part of the overnight exploration the user delegated on 2026-11-24. Design choices are mine.

## Why

[Memory interface v2](memory-interface-v2.md) asked whether the critic adds correctness when untold facts follow a rule
and codes come from a sense encoder. It answered only at n = 64. At n = 256 and 1,024 neither the heads nor the
predictor fitted even told rows (single-hop exact 0.00 in every seed). The encoder's codes grew to median norms of
430–530 (n = 256) and 1,340–1,650 (n = 1,024), against 16 at n = 64. The codes became nearly collinear (median cosine
to the nearest other code 0.93–0.99), which saturates the heads' sigmoid gates.

A heads-only diagnostic on probe seed 520 (`experiments/memory_interface_v2_fit_diagnostic.py`,
`reports/memory-interface-v2-fit-diagnostic-*.json`) tried three variants at n = 256 / 1,024.

| Variant | told map exact | untold map exact | told set exact |
|---|---|---|---|
| v2 as frozen | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| learning rate 3e-3 | 0.36 / 0.24 | 0.12 / 0.09 | 0.04 / 0.05 |
| unit-norm codes × one learned gain | 1.00 / 0.92 | 0.42 / 0.29 | 1.00 / 0.82 |

v3 adopts the unit-norm codes. That is a selection on the probe seed's told and untold single-hop reads, recorded
here. The main seeds are fresh.

## Questions

As v1 and v2: hop interfaces, validity against correctness, the critic and scale, on facts that can be inferred, now
at every n.

## Prior work

As [v1](memory-interface-v1.md#prior-work) and [v2](memory-interface-v2.md#prior-work). Normalizing embeddings to the
unit sphere with a learned scale is standard in metric and retrieval learning (e.g. NormFace, Wang et al. 2017; the
temperature in contrastive dual encoders) **[familiar]**. Its known effect is the one seen here: it bounds the logit
scale, so norm growth cannot saturate the score. A known failure mode is a fixed scale that is too small for a sharp
softmax. The gain is therefore learned.

## Setup

v2 exactly (world, relations, untold rows, encoder, heads, predictor, training budgets, chains, arms and measures),
except entity codes are E = g · enc(z) / ‖enc(z)‖ with one learned scalar g (init 1), trained with the heads. The
memory's keys and the predictor's inputs are these codes, frozen after the heads are trained. Seeds 533–536 (fresh);
smoke on seed 528.

## Readings (fixed before the run)

As [v1](memory-interface-v1.md#readings-fixed-before-the-run).

**Expected [hypothesis].** The heads fit told rows at every n (≥ 0.90 single-hop map exact), with untold map exact
0.25–0.45 at every n (probe values). The `critic adds` reading is the open one: the critic can only help where the
heads are right on an untold row and the predictor's snap is wrong. Whether that set is large enough for +0.05 at
map depth 8 is not predicted. Since every chain has untold rows with probability 1 − 0.8^t, no arm `holds` (as in v1).

## Post hoc reads planned

Told-row walks to depth 64 and the critic retry budget (`experiments/memory_interface_walk_posthoc.py v3`,
`experiments/memory_interface_budget_posthoc.py v3`), as for v1.

## Scaling

As v1. Normalization adds O(n · d) per code refresh.

## Computation

`reports/memory-interface-v3-runtime.json`, as v1. Selection costs: the v2 fit diagnostic (6 heads-only fits on seed
520; wall times in each report's `runtime`).
