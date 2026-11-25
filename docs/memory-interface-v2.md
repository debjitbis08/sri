# Memory interface v2: the same interfaces with sense-derived entity codes on a world where untold facts follow a rule (contract)

2026-11-25. Frozen when committed with `experiments/memory_interface_v2.py` (a thin wrapper that replaces the world and the
heads' entity codes of `experiments/memory_interface.py`; everything else is v1's runner at its frozen state). Part of the overnight
exploration the user delegated on 2026-11-24. Design choices are mine.

## Why a second fixture

In [memory interface v1](memory-interface-v1.md) the relations are functions of hidden features, but a map is a
global assignment (the best permutation under a bilinear score), so the answer for one source depends on all the
others. The smoke run already showed both components at 0.00 on untold map rows even where told rows fitted
exactly. If that holds in the main run, the critic only ever meets proposals that no component could know. The
question of whether it separates *plausible* wrong answers from right ones then cannot arise.

Here every relation is an exact rule over entity features, which both components can represent:
- the heads' bilinear form scores z_jᵀ (S Π) z_i, which is maximal (= P) exactly at the answer and at most P − 2
  elsewhere **[derived]**;
- the predictor's query can be the linear image S Π z_i in a feature-linear code **[derived]**.

So untold facts can be inferred in principle, **provided an entity's code depends on its features**. v1's entity
codes are free vectors, one per entity, so nothing links a code to the features and told rows can be memorized
without the rule. A v2 smoke run with free codes (200 updates) answered no untold row at n = 64 (0.00–0.01).
In the target architecture entity codes come from the senses (values are sensory traces, user 2026-11-02), so v2
computes them from observed features through a learned encoder. Whether training on 80% of rows then finds the rule
is measured.

## Questions

As v1 (interface, validity against correctness, critic, scale), on facts that can be inferred.

## Prior work

As [v1](memory-interface-v1.md#prior-work). Learning a group action (signed permutations of the hypercube) from
examples and applying it to unseen elements is a generalization test of the kind used for algebraic tasks (e.g.
modular arithmetic and "grokking", Power et al. 2022) **[familiar]**. With 80% of rows told, every map's rule is
determined by far fewer rows than given **[derived]**, so failure would be a failure of the learner, not of the data.

## Setup

**World** (seed, n): entities are all 2^P sign vectors, P = 6, 8, 10 for n = 64, 256, 1024, in random order (entity
index unrelated to features). 12 `map` relations: z_j = S Π z_i for a random permutation Π of the P features and
random signs S (a bijection of the cube). 8 `set` relations: the union of two such maps (two answers per source,
rarely one). The features are observed.

**Entity codes (the change from v1):** E = enc(z), a 2-layer ReLU encoder (P → 128 → d = 64), trained jointly with
the heads by the heads' loss; after training it is frozen and its codes are the memory's keys and the predictor's
inputs. This is a sense in the architecture's terms: codes computed from input, not stored per entity.

Untold rows (20% per relation), chains, starts, predictor, training, arms, measures and every reading: exactly as v1.
Seeds 529–532 (fresh).

## Readings (fixed before the run)

As [v1](memory-interface-v1.md#readings-fixed-before-the-run).

**Expected [hypothesis].** Both components fit told rows at every n. Untold single-hop accuracy well above v1 and
higher for the heads than for the predictor, since the heads' bilinear form matches the rule. Where the predictor
misses an untold row, its snap is valid but wrong, and the heads reject it more often than not: `critic adds` at
every n. `shortlist-source` still fails. `shortlist-query` matches `heads-all`.

## Selection record

No probe of settings. Components and settings are v1's frozen choices, plus the encoder. A first smoke run with v1's
free entity codes (seed 528, 200 updates) gave untold exact 0.00–0.01 at n = 64; that motivated the encoder (a design
change on a read of untold rows at an untrained-budget smoke state, recorded here). A second smoke run with the
encoder checks the pipeline. Its reads chose nothing.

## Scaling

As v1. In this world the rule has O(P) = O(log n) parameters per relation, so the told rows needed to determine it
do not grow with n **[derived]**. Whether learning uses that is the measurement.

## Computation

`reports/memory-interface-v2-runtime.json`, as v1 (its runner hash is v1's file; this wrapper's hash is recorded in
the results).
