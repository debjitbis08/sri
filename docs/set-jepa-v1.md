# Set-space JEPA v1: does an additive set embedding give a latent predictor composition and discovery? (contract)

2026-11-24. Frozen when committed with `experiments/set_jepa.py`. Asked by the user on 2026-11-24 ("Ok design and run
the experiment") after the [JEPA reading notes](jepa-prior-work.md), whose last section proposed this test of the
user's view that JEPA lacks "a different kind of space for embedding that helps abstraction". Design choices are mine.

## Question

Train a JEPA-style predictor by masked-object prediction in latent space: from a relation code and a source entity's
embedding, predict the embedding of the source's answer set. No decoder is trained with the model.

1. **Composition.** Does a two-hop chain of trained relations, never trained as a chain, come out right when the
   prediction stays in latent space (the first hop's predicted embedding goes into the second hop), and does a
   structured set space do this where an unstructured one of the same dimension does not?
2. **Cleanup.** How much does returning to a discrete set between hops (decode, threshold, re-embed) add over
   staying in latent space? This tests "work in abstract space as much as possible" directly.
3. **Discovery.** Is a held-out converse, intersection or union of trained relations found by a new relation code
   fitted from 12 rows in latent loss, better than a matched control relation, and does the structured space help?

## Prior work

Shared survey: [JEPA reading notes](jepa-prior-work.md) and the
[relation overlap section](prior-work.md#relation-overlap-and-relation-patterns-2026-11-22).

- **Objective.** Prediction of a target embedding from a context embedding by a conditioned predictor is the JEPA
  objective (I-JEPA, V-JEPA 2-AC with an action in place of the relation) **[abstract]**. Collapse is prevented by
  VICReg's variance and covariance terms on the embeddings with its published weights 25 / 25 / 1 **[abstract]**,
  without stop-gradient or an EMA target, as LeJEPA also drops them (with a different regulariser) **[abstract]**.
  This is a JEPA-style objective inspired by those methods, not a test of I-JEPA or V-JEPA.
- **`struct` space** is the additive set code of the set-operator line (c(S) = Σ_{j∈S} E_j); with a linear predictor
  it is the line's set operator (TuckER-style bank, M_r = Σ_k ρ_k B_k) trained with a latent mapping loss instead of
  a decoder loss **[read: local]**. **`free` space** is DeepSets (Zaheer et al. 2017) with a nonlinear readout
  ρ(Σ φ(x)) **[familiar]**: permutation invariant, not additive.
- **What theory predicts [derived].**
  - `struct-lin`: P(ρ, Σ_j E_j) = Σ_j P(ρ, E_j) exactly, so a latent second hop applies the trained single-hop map to
    each member of the first hop's set and adds. The result counts an answer once per path (a multiset sum), while
    the target counts it once; the error grows with the number of repeated answers (the multiplicity finding of the
    [score post hoc](set-operators-score-posthoc.md)). Expected: composes in latent space, small gain from cleanup.
  - `struct-mlp`: the predictor only ever sees singleton embeddings as input in training; a set's embedding is a sum
    of several, off that distribution, and an MLP need not be additive. Expected: latent chains fail; cleanup does
    not help because the cleaned set is also a sum.
  - `free-lin` and `free-mlp`: set embeddings are not sums of singleton embeddings; the predictor is applied off its
    training distribution in both. Expected: latent chains fail.
  - The `oracle` read (true intermediate set, embedded) separates second-hop error from first-hop error; it has the
    same distribution problem as the latent rollout for every arm except `struct-lin`.
- **Discovery.** Code fitting with shared parameters frozen is an auto-decoder (DeepSDF) and MetaR's gradient step
  **[familiar/abstract]**, as in relation overlap v1, here in latent loss.
- **Known failure modes accepted.** Collapse (guarded by VICReg; norms recorded). Without a decoder, reading is
  through (a) latent retrieval among candidate sets and (b) an MLP membership probe fitted afterwards on training
  embeddings only; the probe is part of the measurement and is the same family for every arm. Predictions are
  read by the probe off its training distribution when they are imperfect; retrieval does not depend on it.
- **Cheaper alternative.** The decoder-trained set operators of the line already compose untaught chains
  ([set operators v1](set-operators-v1.md)); this study does not compete with them. It asks whether the latent
  objective, which needs no decoder, keeps that property, and whether the space's structure is what provides it.
- **What the study adds.** A matched comparison of an additive and a non-additive set space under one latent
  objective and the same two predictors, on chains and few-row discovery. Nothing new as a method.

## Setup

**World** (from the seed): relation overlap v1's `meta` family world (n = 48 entities with hidden ±1 features; 16 base
relations at density 0.2; converses of base 0–7; 8 intersections and 8 unions of base pairs) plus 8 sparse family
relations S0–S7 at density 0.05: 48 training relations. Held-out targets and controls, and support rows, as relation
overlap v1 (converses of base 8–11, 4 intersections, 4 unions, 12 matched controls). Chains: 16 ordered pairs (a, b)
of distinct sparse relations, answer set of i = {k : ∃ j, a(i, j) ∧ b(j, k)}; never trained.

**Arms** (d = 32, relation code K = 48, hidden width 128):

| Arm | Set embedding f(x), x multi-hot | Predictor P(ρ, h) |
|---|---|---|
| `struct-lin` | x E | (Σ_k ρ_k B_k) h |
| `struct-mlp` | x E | MLP([ρ; h]), 2 hidden ReLU layers |
| `free-lin` | g(x E), g a 2-layer ReLU MLP | (Σ_k ρ_k B_k) h |
| `free-mlp` | g(x E) | MLP([ρ; h]) |

**Training.** Full batch over all 48 × 48 rows. Context = the source as a singleton set; target = its answer set.
Loss = 25 · invariance + 25 · variance + 1 · covariance. Invariance = squared error of P(ρ_r, f({i})) against
f(R_r[i]), averaged over dimensions, rows weighted by 1 / (|R_r[i]| + 1) (normalized); variance and covariance as
VICReg over the stacked target and singleton embeddings. Gradients flow into both branches. Adam 3 · 10⁻³, cosine
decay over 4,000 updates. Final state only.

**Probe.** After training, everything frozen. MLP d → 128 → n, balanced BCE on (f(S), S) for every training row's
answer set and every singleton, Adam 3 · 10⁻³, 2,000 updates. Membership = probe logit > 0.

**Reads.**
- *Retrieval*: the nearest (L2) among the embeddings of the candidate sets (all 48 rows of the same relation or chain)
  has the query's true set. Chance about 1/48.
- *F1*: micro F1 of the probe's membership on the predicted embedding.
- *Training*: both reads per training relation, means over relations.
- *Chains*: `latent` (second hop on the first hop's predicted embedding), `cleanup` (second hop on f(probe(first hop)
  > 0)), `oracle` (second hop on f(true intermediate set)); means over the 16 chains.
- *Held-out codes*: initial codes = 48 trained codes and zero; the 4 with lowest support loss fitted with Adam at 0.05
  for 200 updates in invariance loss on the support rows; lowest final loss kept. All rows (`full`) and k ∈ {4, 12}
  (read on the other rows).

Seeds 508–511 (fresh). 16 fits.

## Readings (fixed before the run)

Per arm:

- `fits`: training retrieval ≥ 0.95 and training F1 ≥ 0.90 in 3 of 4 seeds. Later readings need `fits`.
- `composes`: latent chain retrieval ≥ 0.80 and latent chain F1 ≥ 0.80 (seed means).
- `cleanup needed`: cleanup chain F1 − latent chain F1 ≥ 0.10 (seed mean).
- per type, as relation overlap v1 on probe F1 at k = 12: `discovered` (F1 ≥ 0.80, gain over control ≥ 0.20, gain
  > 0.10 in 3 of 4 seeds), `partial` (gain ≥ 0.10, not discovered), `representable` (`full` F1 ≥ 0.95).

Per predictor (`lin`, `mlp`):

- `structure helps composition`: `struct` composes, `free` does not, and struct − free latent chain F1 ≥ 0.20 (seed
  mean) and > 0.10 in 3 of 4 seeds.
- `structure helps <type>`: `struct` discovers it and `free` does not.

**Expected [hypothesis]:** `struct-lin` composes and is the only arm that does; cleanup needed in no arm that
composes; `structure helps composition` for `lin` only. Discovery: union and intersection partial or discovered in
the `lin` arms, converse not discovered (as `linear` in relation overlap v1); no prediction for the structure effect
on discovery.

## Selection record (before freezing; training reads only, seed 508)

No chain, held-out or control read was looked at except in the smoke run (300 updates), which chose nothing.

1. Learning rate 10⁻² against 3 · 10⁻³ at d = 32, K = 24: 3 · 10⁻³ fits better (`struct-mlp`, `free-mlp`).
2. d ∈ {32, 48, 64} and 4,000 against 8,000 updates at K = 24: the `lin` arms stay at training F1 0.69–0.80 at every
   width and length. Per relation, they fit no sparse relation (F1 0.00).
3. Row weighting 1 / (|S| + 1) at d = 32, 64, K = 24: the sparse relations are still not fitted.
4. K = 48 (one code coordinate per training relation), with and without row weighting: every arm fits the sparse
   relations; with weighting all four arms meet `fits` levels (training F1 0.90–0.98), without it `free-mlp` does
   not (0.83). Chosen: K = 48, weighted, d = 32, 4,000 updates.

**Consequence of K = 48 [derived].** The bank has as many operators as training relations, so the `lin` arms are not
forced to share operators across relations; a held-out code still lives in the span of the 48 learned operators.
Pressure to share is therefore weaker than in relation overlap v1 (m = 24 for 40 relations).

Probe and smoke costs: `reports/set-jepa-v1-probe-*-runtime.json`, `reports/set-jepa-v1-smoke-runtime.json`; about
4,700 CPU seconds in total.

## Scaling

- **Storage.** E: n d; `lin` bank K d²; MLPs O(h(d + K) + h²); one code of K per relation. With K tied to the number
  of relations (as chosen here) the bank grows as R d², which does not scale; a scalable version needs K ≪ R, which
  failed to fit the sparse relations at K = 24 (selection step 2).
- **Compute.** One prediction O(K d² ) for `lin` (bank contraction; O(d²) with the operator cached), O(h(K + d) + h²)
  for `mlp`. A `struct` set embedding is O(|S| d); a `free` one adds O(h d). A latent chain of L hops is L predictions,
  independent of set sizes; cleanup adds a probe call O(h(d + n)) and a re-embedding per hop, linear in n.
- **What would not survive scale-up.** Full-batch training over all n² pairs per relation; retrieval among all n
  candidate rows; one synthetic family world; the probe's n-way output.

## Computation

`reports/set-jepa-v1-runtime.json`: wall and CPU seconds by phase (training, probe, reads), optimizer, probe and
code-fit updates, peak RSS, workers.
