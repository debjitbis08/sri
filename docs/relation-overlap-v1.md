# Relation overlap v1: can a shared relation code space represent and discover converse, intersection and union? (contract)

2026-11-22. Frozen when committed with `experiments/relation_overlap.py`. Asked by the user on 2026-11-22: "I want a
structure capable of representing any relation. And a model should be able to learn such representations. There
should be relation level 'overlap' happening internally", and "We should not hard code meta relations such as
transpose. It should be representable, let the training discover it." The user delegated the design overnight
("Do whatever you can"); every design choice below is mine and can be reversed.

## Background

- **[read]** In the split code line a relation is a row of K = 4 mixing weights over a shared bank of operators
  (score `E_jᵀ (Σ_k α_{r,k} B_k) E_i + β`). A `child` taught in some contexts is ranked right and only partly
  answered in others (threshold rule v1: 0.75); its operator is not the transpose of `parent`'s.
- **[read, 2026-11-22, post hoc on the threshold-rule states, no training]** Even where everything is taught, the
  learned operators do not hold the fixture's overlaps: `child` scores against `parent`'s transposed scores
  R² 0.17–0.48 over whole contexts; `near` is fitted as 0.74–0.94 × `step` and 0.03–0.32 × `step` reversed; `flip`'s
  scores correlate with their own transpose at 0.32–0.68. The answers are right; the structure is not kept.
- **[derived]** In a linear code space (operator = Σ ρ_k B_k) the converse of every relation is representable only
  if the span of the bank is closed under transpose, and the intersection of two relations is not a linear function
  of their codes at all. Union is approximately a sum.

## Questions

1. **Representability.** With every shared parameter frozen after training, can a held-out relation that is the
   converse, intersection or union of trained relations be given a code that reproduces it? (Code fitted on all
   rows.)
2. **Discovery.** Can that code be found from a few complete rows, so that the remaining rows come out right, better
   than a random relation of the same density fitted the same way? That is the sense in which the overlap is used:
   nothing tells the model which relation the target overlaps with or how.
3. **Learned from overlap.** Is discovery present when the training relations contained other converses,
   intersections and unions (`meta`) and absent when they were replaced by random relations of the same density
   (`plain`)?

## Prior work

Shared survey: [prior work, relation overlap section](prior-work.md#relation-overlap-and-relation-patterns-2026-11-22).

- **`linear`** is TuckER (Balažević, Allen and Hospedales 2019) with the entity and relation embeddings learned and
  the core tensor as the bank: fully expressive at sufficient dimensions, with RESCAL, DistMult, ComplEx and SimplE
  as special cases **[abstract]**. Inversion is representable in TuckER without being built in; it is built in by
  geometry in ComplEx and RotatE **[familiar]**, and SimplE adds an explicit inverse **[familiar]**.
- **`heads`** is a two-layer relation network over shared bilinear features, close to the neural tensor network
  (Socher et al. 2013: a bilinear tensor layer followed by a nonlinearity, there per relation) **[familiar]**; here
  the bilinear heads are shared by all relations and a relation is a learned combination of them.
- **`mlp`** is ER-MLP (Dong et al. 2014) with the relation code as an input **[familiar]**.
- **`roles`** passes each argument through one shared token network with a role vector taken from the relation code,
  and pools the two tokens by sum: role–filler binding (Smolensky 1990, tensor product representations) and a
  two-element DeepSets encoder (Zaheer et al. 2017) **[familiar]**. **[derived]** Its scores are invariant to swapping
  the arguments together with the two role vectors, so the converse of any relation is one point of its code space.
  No operation called converse exists in it and none is given; whether a few rows find that point is the question.
- **Fitting a new code with the network frozen** is the auto-decoder (DeepSDF, Park et al. 2019) **[familiar]** and
  the gradient step of MetaR (Chen et al. 2019: few-shot relations from relation meta and gradient meta)
  **[abstract]** without MetaR's learned encoder from the support set.
- **Intersection after a link predictor**: CQD (Arakelyan et al. 2021) combines atom scores from a frozen link
  predictor with a t-norm **[abstract]**; GQE, Query2Box and BetaE learn intersection operators on query embeddings
  **[familiar]**. Here no t-norm or intersection operator is given; the relation code must reach the intersection.
- **The reversal curse** (Berglund et al. 2023): language models taught "A is B" do not answer "B is A"
  **[familiar]**.

**What theory predicts without running.**
- **[derived]** `roles` represents the converse of every trained relation exactly (swap of role vectors). Whether
  its code fit finds it is untested.
- **[derived]** `linear` represents the converse of a relation only through closure of its bank's span under
  transpose, which nothing in training asks for outside the trained converse pairs.
- **[hypothesis]** `heads` represents intersection and union of relations that have their own heads; the converse
  of a relation whose transpose has no head is not representable.
- **[derived]** A new family relation has 64 + 1 degrees of freedom; with a relation code of m = 24 the `linear`
  arm reaches only a 24-dimensional slice of them, so controls are generally not representable there and fix the
  level reached without overlap.

**Known failure modes accepted.** Code fits from few rows are underdetermined when the code has more coordinates
than the rows constrain (k·n = 192 or 576 labels against 24 coordinates, so not the case here). Multi-start from the
trained relations' codes is a generic choice that favours targets close to a trained relation; the `copy` read (the
best starting code, not fitted) separates that from fitting. Entity features are shared by all relations, so a control can
also be partly found from few rows through what the entity codes learned; the matched control measures that.

**Cheaper alternative not run.** Matching the support rows against the trained relations, their transposes and their
pairwise intersections and unions would find every target exactly. It is a symbolic search over given meta
relations, which the user excluded from the system (purely neural; meta relations not given).

**What the study adds.** A direct test, on one fixture, of which of four standard relation representations make
converse, intersection and union reachable and discoverable from a frozen shared space, with a control world.
Nothing here is new as a method.

## Setup

**World** (from the seed). n = 48 entities, each with P = 8 hidden features z_i ∈ {±1}⁸ that the model never sees.
A **family relation** is {(i, j) : z_iᵀ W z_j > t} with W ∈ ℝ^{8×8} standard normal and t the quantile that gives the
wanted density. Relations are therefore compressible (64 numbers each), as real relations are, and the converse of a
family relation is again a family relation (Wᵀ). 16 base relations are family relations at density 0.2.
- `meta` training relations (40): the 16 base; the converses of base 0–7; the intersections of 8 random pairs of
  base relations; the unions of 8 other random pairs.
- `plain` training relations (40): the 16 base; 24 new family relations, each at the density of the `meta` relation
  it replaces. Same count and densities, no overlap.
- Targets (12, never trained, the same in both worlds): converses of base 8–11 (relations whose converse is not
  trained anywhere); intersections of 4 new pairs; unions of 4 new pairs.
- Controls (12): for each target, a new family relation at the target's density. A control is as compressible as a
  target and overlaps no trained relation, so `target − control` is the gain from overlap.
- Support rows: per target, a fixed random order of the 48 sources; the first k are given (complete rows).

**Arms.** Entity codes E ∈ ℝ^{48×48}, learned. Relation code size m = 24 in every arm.

| Arm | Score of j as an answer to i under code ρ | Shared parameters |
|---|---|---|
| `linear` | `E_jᵀ (Σ_k ρ_k B_k) E_i + ρ_bias`, k = 1..24 | E, B ∈ ℝ^{24×48×48} |
| `heads` | `Σ_h ρ_h σ(E_jᵀ B_h E_i + b_h) + ρ_bias`, h = 1..24 | E, B, b |
| `mlp` | 2-hidden-layer ReLU MLP of [ρ; E_i; E_j], width 64 | E, MLP |
| `roles` | ρ = (c ∈ ℝ⁸, a ∈ ℝ⁸, b ∈ ℝ⁸); t(e, u) = ReLU(W_e e + W_r u + b₁); score = w·ReLU(W_p (t(E_i, a) + t(E_j, b)) + W_c c + b₂) , width 64 | E, W_e, W_r, W_p, W_c, w, b |

`linear` and `heads` have 55,344 and 55,368 shared parameters; `mlp` and `roles` about 13,000 and 9,000 (counts are
recorded in the report). The smaller MLP widths are set by CPU cost; this is a limit, not a matched comparison.

**Training.** Full batch over all 40 × 48 × 48 pairs, loss per relation = (mean loss on true pairs + mean loss on false
pairs) / 2 (balanced binary cross-entropy), Adam at 10⁻² with cosine decay to zero over 4,000 updates. Final state
only.

**Code fits** (every shared parameter frozen). Initial codes: the 40 trained codes and zero. The 4 with the lowest
support loss are fitted with Adam at 0.05 for 200 updates; the one with the lowest final support loss is kept. Run
once with all 48 rows (`full`, representability) and once for each k ∈ {4, 12} (discovery, read on the other rows).

## Evaluation

Threshold 0 on the logit. Micro F1 over the pairs read, and average precision (threshold-free) beside it. For each
target type, the mean over its 4 targets; for each control type, the mean over its 4 controls. `copy` is the F1 of
the best starting code, not fitted.

## Readings (fixed before the run)

Seeds 472–475, per arm and world:

- `fits`: training micro F1 (mean over relations) ≥ 0.98 in 3 of 4 seeds. Discovery is read only where it fits.
- `representable` (per type): `full` F1 ≥ 0.95, seed mean.
- `discovered` (per type, k = 12): held-out F1 ≥ 0.80 and gain over the matched control ≥ 0.20 (seed means), with
  gain > 0.10 in 3 of 4 seeds. `partial`: gain ≥ 0.10 (seed mean) and not `discovered`.
- `learned from overlap` (per type): `discovered` in `meta` and not in `plain`.

Expected **[hypothesis]**: intersection and union discovered by `heads` in both worlds; union partial in `linear`;
converse discovered by no arm except possibly `roles`, and there only in `meta` if at all.

## Selection record

Before freezing, on seed 472 (`meta`, m = 24): training probes of each arm, reading only the training F1, to choose
the learning rate (10⁻² against 3 × 10⁻³), the MLP width (64 against 128) and the update count; a first world of
independent random relations was replaced by the family world because `mlp` and `roles` could not fit it
(training F1 0.74 and 0.59 after 1,500 updates: 9–13k parameters against 92k random bits). One smoke run of the
whole pipeline (300 updates, 60 code-fit updates) read targets on seed 472 at an untrained state; nothing was chosen
from those reads except the cost of the code fits (restarts cut from 8 to 4, updates from 300 to 200, m = 48
dropped). Costs are in the results document.

## Scaling

- **Storage.** Shared parameters O(m d²) for `linear` and `heads`, O(h(d + m) + h²) for `mlp` and `roles`; one code of
  m numbers per relation. Relations are added at cost m each, independent of entities.
- **Compute.** Scoring all candidates for one query: O(m d² + n d) for `linear`, O(m n d² ) worst case for `heads`
  without caching the heads (O(m n d) with the source's head vectors cached), O(n h²) for `mlp` and `roles`.
- **Code fit**: restarts × updates × (k n) scores; with a learned encoder (MetaR) it would be one forward pass.
- **What would not survive scale-up.** Full-batch training over all pairs (n² per relation); multi-start from every
  trained code (linear in relations); one family of synthetic relations. Singleton queries only: sets and
  chains of the split code line are not read.

## Computation

Reported in `reports/relation-overlap-v1-runtime.json`: wall and CPU seconds by phase (training, code fits),
optimizer updates and code-fit updates, peak RSS, probes before freezing.
