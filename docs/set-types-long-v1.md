# Learned relation types, longer budget (extension contract)

2026-11-10. Frozen when committed with `experiments/set_types_long.py`.

An extension of [learned relation types v1](set-types-v1.md), run at the user's request (2026-11-10, "run 1 first").
In v1, every learned arm failed criterion A at 2,000 updates while the loss was still falling
([results](set-types-v1-results.md)).

## Question

Was v1's failure a budget limit? With 10 times the updates, do the learned gates reach A, and then B and C?

## What changes

**Only the number of updates: 2,000 → 20,000.** The loss is logged every 1,000 updates. Everything else is v1's
frozen design, run by the same code: `experiments/set_types_long.py` imports `experiments/set_types.py` unchanged and
overrides the budget, output names and cap. That covers:
- arms, J check and the probe;
- supervision, copies split and streams (training `[2080, seed]`, evaluation 2081), so each fit's training stream
  starts the same as v1's;
- strict semantics, the suite and the decision rule.

The v1 records stay as they are.

## Reads added

- **Convergence:** relative change in total loss over the last 20% of training (updates 16,000 → 20,000). A fit counts
  as converged if the loss fell by less than 5% over that span.
- **The criterion values,** reported against v1's, arm by arm.

## Expectations recorded before the run

- **[hypothesis] A.** It is reached by the arms whose v1 misses were underfitting: taught types, mostly people and
  objects.
- **[hypothesis] B and the held-out relations.** They improve less. Their over-wide gates come from having no negative
  examples, not from too few updates. With longer training, gate mass may narrow them further in the parsimony arms.
- **[hypothesis] C** follows A and B. Where gates converge to the true types, the oracle's result (0.99 / 0.97)
  bounds what is possible.

## Prior work

There is no new component; see v1's prior-work section. Testing a longer budget before changing the method is the
standard check that separates underfitting from a limit of the design.

## Computation

- **Per update:** unchanged from v1, about 15 ms at d = 384 and 12.5 ms at d = 256. Each update recomputes the gates
  over all n entities (J n d) and runs 128 gated hops.
- **Per fit:** about 5 minutes at d = 384 and 4 minutes at d = 256.
- **Run:** 40 fits plus 8 fixed tasks. The fixed tasks are identical to v1's and are recomputed for completeness. About
  45 minutes on 5 workers with 1 thread each; cap 3 hours.
- **Storage:** as v1, with gate checkpoints of 2,000–6,500 parameters each.
- **Runtime JSON** kept separate.

## Scaling

As v1. The budget scales training time linearly, and evaluation is unchanged.

## Outputs

- Reports: `reports/set-types-long-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Durable records: `runs/set-types-long-v1/done/`.
