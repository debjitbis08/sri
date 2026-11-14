# Upward-hop checkpoint diagnostic

2026-11-09. Post hoc, descriptive follow-up to
[balanced exposure](set-operators-balanced-grown8-v1-results.md), not a frozen
experiment or a new gate result. No training or threshold selection.

## Finding

At copies8 d = 256, every child's correct parent ranks first in every seed,
but 77.7% of queries return nothing at the trained threshold. This localizes
the observed singleton failure to insufficient positive score, rather than
choosing the wrong parent. It does not establish the training cause.

Four original-sampling, standard-loss checkpoints per condition, 16,000 updates;
all 16 hashes checked against their durable records. Reads cover every person
with a parent. All scores are over all entities, not restricted to people.
Numbers below are means over seeds.

| Read | copies8 d256 | copies8 d384 | grown8 d256 | grown8 d384 |
|---|---:|---:|---:|---:|
| Singleton upward F1 | 0.223 | 0.951 | 0.297 | 0.903 |
| Correct parent ranked first | 1.000 | 1.000 | 0.952 | 0.952 |
| Empty prediction fraction | 0.777 | 0.049 | 0.703 | 0.097 |
| Mean false positives per singleton | 0 | 0 | 0 | 0 |
| Canonical parent code decoded F1 | 0.786 | 1.000 | 0.839 | 0.952 |
| Both siblings as input: upward F1 | 0.996 | 1.000 | 0.946 | 0.952 |
| Singleton output projection onto target code | 0.809 | 0.851 | 0.776 | 0.818 |
| Singleton output cosine with target code | 0.960 | 0.994 | 0.913 | 0.945 |

Canonical decoding supplies the exact learned parent embedding directly to
the membership decoder, with no hop. It repeats each parent for its two
children, matching the singleton read. Sibling pairs have one deduplicated
parent as their target. Projection gain is (output dot target)/(target dot
target); it is not output norm or a fitted calibration parameter.

The copies8 d256 result shows two issues: even canonical parent codes sometimes
fail the threshold, and the learned upward outputs have weaker target-aligned
components on average. Both siblings together provide enough signal in almost
every case. The d384 checkpoints have larger positive margins. These reads
reproduce the published copies8 singleton F1 and grown8 d384 F1 to rounding.
The grown8 d256 read pools all people with parents; it is not the earlier
"other people" subgroup statistic.

## Prior work and interpretation

**[read: local source]** The [original review](set-operators-v1-review.md),
finding 1, already identified conflicting linear mapping targets on merges.
Finding 2 called for canonical-code decoding to separate readout and hop
failures. This is an internal diagnostic, not a new method. No external search
or new contract freeze was performed.

**[derived]** If siblings a and b have parent p, exact singleton mapping asks
for M x_a = x_p and M x_b = x_p. Linearity then gives
M(x_a + x_b) = 2 x_p, whereas the deduplicated set mapping loss targets x_p.
For nonzero x_p these targets cannot all be satisfied exactly. This conflict
exists at smaller scales too, so it alone does not explain the scale effect.
Boolean membership decoding can succeed despite this mapping conflict.

**[hypothesis]** A compromise between singleton and merged-set targets may
attenuate singleton output; learned code norms and the shared decoder bias
may then make singleton answers fall below threshold. The reads are consistent
with this but do not isolate mapping-loss pressure from optimization, code
geometry, or membership-loss weighting.

Top-1 decoding is a diagnostic, not a proposed replacement: it assumes an answer
exists and cannot handle empty or multi-answer queries. Likewise, changing the
threshold on these evaluated answers would be oracle-assisted, not a validated
repair. No conclusion about a fundamental dimension limit follows.

## Next diagnostic

Before new training, inspect positive and negative score distributions on
existing checkpoints, including empty inputs, root starts, other relations,
multi-member sets and chains. Determine whether any scalar threshold could
separate them; report this as an oracle diagnostic. A deployable calibration
would need separate calibration and evaluation examples. If margins overlap,
threshold adjustment alone cannot make all queried memberships correct.

Copies8 is the clean first setting because it has no missing-input coverage.
If a training intervention is subsequently needed, the mapping-loss conflict
is a candidate to isolate, with matched examples and compute, rather than
another coverage or dimension sweep. No new training run is launched here.

## Computation and artifacts

Runner: `experiments/set_upward_posthoc.py`. Deterministic per-seed output:
`reports/set-operators-upward-posthoc.json`. Separate measurements:
`reports/set-operators-upward-posthoc-runtime.json`.

One worker, one Torch thread, float32 CPU; 16 existing checkpoints, zero new
fits, optimizer updates, or tuning candidates. The recorded analysis took
0.83 s excluding interpreter/import startup, including fixture construction,
hash verification, loading and reads. A development run before adding runtime
metadata also took 0.83 s; total measured analysis time was about 1.66 s.
No inference speed comparison is claimed. Runtime metadata records source
hashes, revision/dirty status, build information, CPU time and process peak RSS.

For each checkpoint, operator formation is O(R K d²), the diagnostic hops are
O(n d²), and scoring is O(n² d). Dense fixture/oracle construction uses the
existing runner (fixed path types and depth; dense products up to O(n³)) and
is timed separately. Persistent model storage is O(n d + K d² + R K), with no
optimizer state. Dense graph/oracle storage and score temporaries are O(R n²)
for fixed path counts; diagnostic codes are O(n d), materialized operators
O(R d²). No new checkpoints or training samples are retained; outputs contain
scalar summaries and checkpoint identities only.
