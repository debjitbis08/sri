# Set operators v1

**Draft 2026-11-09. Not frozen.** Follows [relation operator space v1](relation-operator-space-v1-results.md)
on the user's direction (2026-11-09): investigate a reusable intermediate representation first. Each operator is
taught to act on **sets of possible entities** and return the next set in the same format, from targets generated
from known single facts. No combination of relations is taught in the main arms. Dense testbed only; no truth
routes, walker or rule discovery.

## Background

Relation operator space v1, all edges taught:

- every operator arm fits single edges (F1 1.00);
- composing operators in the code space fails: held-out 2-hop F1 0.04–0.09 after edge training, 0.16–0.47 after
  path training, which fits only its trained combinations;
- the unit-norm arm ranks held-out answers well (average precision 0.90–0.97) but predicts far too many;
- hopping through scored entity sets composes exactly (1.00 at every length), MLP reader included.

The working route succeeds because each hop's input is something the next hop was trained on (an entity). The
failing route feeds `M_r a`, which no operator was trained to accept. This study asks whether a **learned set
representation** can keep the working route's behaviour without enumerating entities at every hop, and whether it
generalizes to combinations excluded from training.

Two things are kept apart (user's framing):

- **following a new chain** ("Alice's children, then their birthplaces") needs each step to produce what the
  next accepts; that is tested here;
- **discovering a rule** ("parent;parent means grandparent") also needs evidence about the named relation; that is
  a later contract.

## Questions

1. **Stage 0 (no training).** On the v1 checkpoints, is the latent failure mostly calibration (ranking intact,
   cutoff wrong) or loss of ranking, and how far does `M_r a` land from the code of its answer set?
2. **Stage 1.** Does training operators on set inputs, with or without a format-matching objective, give latent
   composition on held-out combination types and longer chains, **with no combinations taught**?
3. Does it hold **below the entity count** (d < n), where sets must be stored in superposition, or only where
   d ≥ n, where theory already makes it exact (below)?
4. Does it hold for sets larger than any trained?

## What theory already predicts [derived]

- **d ≥ n with orthonormal entity codes.** Let the code of a set be the sum of its members' codes,
  `c(S) = Σ_{b∈S} x_b`. The linear operator `M_r = Σ_{(a,b)∈r} x_b x_aᵀ` maps `c(S)` to `Σ_b m_b x_b`, where
  `m_b` counts the members of S related to b. Membership read as `x_bᵀ v ≥ ½` is then exact at every hop
  (counts are ≥ 1 or 0). This is the count semantics of TensorLog over one-hot entities, in a rotated basis.
  A pass in this regime is **expected and uninformative**: it is entity enumeration in disguise.
- **d < n.** Codes cannot be orthogonal; superposed members interfere, crosstalk grows with set size, counts and
  hops. The question of this study is whether learning can exploit the fixture's structure to keep sets readable
  here. n = 86; the declared d sweep spans both regimes.
- **Mapping with merges needs a nonlinearity.** If two members map to the same entity, a linear operator gives
  `2 x_b`, while the set target is `x_b`. A linear operator cannot meet the mapping target exactly on merging
  relations; a nonlinear cleanup can in principle.
- **Supplying set targets supplies semantics.** Targets are images of sets under single relations, computed
  from known facts. This assumes the set meaning of composition through the training procedure; it is not
  discovery from no assumptions (user's caveat). No combination's answers are used.

## Fixture and test sets

Identical to [relation operator space v1](relation-operator-space-v1.md): 86 entities in four classes, eight
relations (branching, merging, symmetric, the non-commuting dihedral pair `step`/`flip`, arbitrary `likes`),
split seed 2031, every edge taught. Held-out combination types, the length-3/4 strata (trained adjacencies /
novel adjacencies), order and identity eligibility, empty-query handling and the boolean oracle are unchanged.
`TRAIN2` (v1's seven path-training pairs) is used only by the `set-self` arm below.

**Test inputs.**

- *Singleton chains:* every start of every composable type, lengths 1–4, exactly as v1. Primary.
- *Set chains:* for each held-out length-2 type and every length-3 type, 30 input sets per type drawn uniformly
  from the first relation's domain class, sizes uniform in 2–8 (in range) and 9–16 (larger than trained,
  where the class allows). Exact counts reported.

## Stage 0: diagnostic on v1 checkpoints

No training. All v1 bank and `rescal` checkpoints (16 arms × 4 seeds), latent readout:

- **Distance to the set code.** After one hop from a singleton, cosine between `M_r a` and `c(r(a))`
  (using the arm's own scoring codes), and the norm ratio `‖M_r a‖ / ‖c(r(a))‖`; after two hops the same
  against `c(r;s(a))`.
- **Separability.** Per nonempty query, the fraction where the lowest-scoring answer outscores the
  highest-scoring non-answer, at lengths 1–4.
- **Cutoff rescue.** Set F1 on the v1 test strata under two cutoffs: *oracle size* (top |answer set|; an upper
  bound, not a component) and a fixed *relative* cutoff (score > ½ · the query's maximum score). Compare with v1's
  zero cutoff.

Reads only; no gate. They say whether calibration alone closes part of the gap, before Stage 1 is read.

## Stage 1: arms

Model: entity table `X` (n × d), a dense shared bank (K = 4, as v1's primary), a readout bias `β`, and a
**hop** `h_r(v) = g(M_r v)`. Membership score of entity b in set code v: `x_bᵀ v + β`, threshold 0.
Input code of a set: `c(S) = Σ_{b∈S} x_b`.

| Factor | Levels |
|---|---|
| format | `edge`: singleton inputs, scoring loss (v1-like control) · `set-score`: set inputs, scoring loss · `set-map`: set inputs, scoring + mapping loss · `set-self`: set inputs plus self-produced inputs on `TRAIN2` pairs, scoring loss |
| cleanup g | `linear`: g = identity · `mlp`: shared residual MLP, `g(u) = u + W₂ ReLU(W₁ u)`, hidden 2d, one network shared by all relations |
| d | 16, 32, 64, 128 (n = 86) |

32 arms × seeds 450–453 = 128 fits.

- **Scoring loss:** for input set S and relation r, binary cross-entropy over all n candidates of
  `x_bᵀ h_r(c(S)) + β` against membership in r(S). Empty r(S) gives all-zero targets.
- **Mapping loss (`set-map`):** `‖h_r(c(S)) − sg(c(r(S)))‖² / d`, weight 1, with stop-gradient on the target
  code. Collapse of codes to zero is resisted only by the scoring loss; code norms are reported.
- **Self-produced inputs (`set-self`):** half the batch takes (s, r) ∈ `TRAIN2`, S in s's domain class, input
  `h_s(c(S))` with gradient through both hops, target r(s(S)). This is behaviour-only format pressure; it uses
  exactly v1's seven trained pairs, so held-out types stay unseen. The other half are single hops on sets.
- `edge`, `set-score` and `set-map` see **no combination of relations**.

**Readouts.** Latent: `h_{r_k}(… h_{r_1}(c(S)))` scored against all candidates. Entity-set (diagnostic, as v1):
threshold after each hop on single-hop scores from singleton inputs. The entity-set readout is not a component.

**Not included.** Learned set embeddings trained on generated multi-hop queries (Query2Box, BetaE): they teach
combination types, which this study excludes by design. `rescal` and the MLP reader: v1 controls, unchanged; the
MLP has no set input.

## Training

Adam, lr 1e-3, no weight decay, batch 64 queries, 4,000 updates, final checkpoint only. The learning rate is
inherited from v1, whose selection did not discriminate (all candidates tied); no new selection is run, so the
recipe is untuned and declared as such. Set sizes in training: uniform in 1–8, drawn from the relation's domain
class (class smaller than the size: the whole class). Relation uniform; `set-self` pair uniform over `TRAIN2`.
Initialization as v1 (entity entries N(0, 1/d), basis N(0, 1/d), coefficients N(0, 1/K)); `W₂` initialized to
zero so `g` starts as the identity; `β` starts at 0. Within a seed, entity tables come from one initialization
stream shared across arms; parameters are independent per arm.

## Measures

As v1 (macro over starts, then types; nonempty and empty strata separate; structured relations and `likes`
separate; fixed threshold; average precision alongside), for singleton chains, plus:

- set chains: nonempty F1 and empty rejection, sizes 2–8 and 9–16 separately;
- mapping residual `‖h_r(c(S)) − c(r(S))‖ / ‖c(r(S))‖` at hops 1–3 (all arms, for comparison);
- entity code norms and the off-diagonal mass of `XXᵀ` (how close codes are to orthogonal);
- separability and the two Stage 0 cutoffs on the Stage 1 checkpoints.

## Predictions

**[hypothesis]** unless tagged.

- Stage 0: separability stays high at length 2 in the unit-norm arm and falls in the others; the oracle-size
  cutoff recovers much of the unit arm's F1; the relative cutoff recovers less.
- d = 128 `linear` passes in the formats with set inputs, since near-orthogonal codes are reachable
  **[derived, conditional on codes becoming near-orthogonal]**.
- At d ≤ 32, `edge` fails as in v1. `set-score` improves held-out 2-hop F1 over `edge` but degrades with length.
- `set-map` with `mlp` cleanup is the strongest arm below n; whether it reaches the gate is the open question.
- `set-self` does about as well as `set-map` on trained adjacencies and worse on novel ones.
- Sets of 9–16 degrade at d < n.

## Decision rule

The same fit precondition and composition gate as v1 (latent, structured, singleton chains: held-out length-2 F1
≥ 0.90; lengths 3 and 4 ≥ 0.80 in each stratum; order ≥ 0.95; identity ≥ 0.90; empty rejection ≥ 0.95), mean over
seeds, worst seed reported.

| Outcome | Next step proposed to the user |
|---|---|
| An arm passes at d ≤ 32 without combinations (`set-score` or `set-map`) | Set operators as the intermediate representation; then integration into the dual-route testbed, and the rule-discovery contract |
| Passes only at d ≥ 64 | Capacity-bound; measure how d must grow with n before integration |
| Passes only in `set-self` | Combinations still needed; composition is not reusable from single facts |
| No arm passes; Stage 0 shows calibration is the gap | A per-hop cutoff or calibration study |
| No arm passes otherwise | Keep entity-level hops; return to the logic line (local-step critic diagnostic) |

Set-chain and similarity reads are descriptive. A pass at d = 128 alone is not counted as success (theory above).

## Relation to the intuition + logic thread

- If set operators pass below n, chains in the logic route can carry a set code between hops instead of a beam
  of entities, and the walker's per-hop enumeration becomes a diagnostic.
- A set code is also the natural input for "unknown": a set with several members is an answer the system cannot
  yet narrow. Whether logic's for/against support can be read from set codes is not tested here.
- The parked local-step critic diagnostic waits for this result, as before.

## Prior work

Searches 2026-11-09: "Complex Query Answering with Neural Link Predictors Arakelyan 2021 CQD"; "TensorLog Cohen
differentiable deductive database"; "Neural-Symbolic Models for Logical Queries GNN-QE fuzzy sets"; "BetaE beta
embeddings multi-hop logical reasoning". Earlier sources in [relation operator space v1](relation-operator-space-v1.md).

- **[abstract]** [TensorLog](https://arxiv.org/abs/1605.06523): differentiable logic by unrolling message passing,
  inference linear in database size. Relation matrices over one-hot entities. The d ≥ n regime here corresponds to
  it in a rotated basis (derived above).
- **[abstract]** [CQD](https://arxiv.org/abs/2011.03459): a link predictor trained only on single facts answers
  complex queries by beam search or continuous optimization over entities, beating methods trained on millions of
  generated queries. This is the established form of v1's entity-set result. It is the cheaper alternative this
  study must justify departing from: it composes at the entity level, which this study tries to avoid.
- **[abstract]** [GNN-QE](https://arxiv.org/abs/2205.10128): intermediate variables as fuzzy sets over all
  entities (n-dimensional), relation projection by a GNN, product fuzzy logic. An n-dimensional set code; ours is
  d-dimensional with d < n as the question.
- **[abstract]** [Query2Box](https://arxiv.org/abs/2002.05969), [BetaE](https://arxiv.org/abs/2010.11465): learned
  set embeddings (boxes, Beta distributions) trained on generated multi-hop query types. Not run: they teach
  combinations, which this study excludes.
- **[read: primary source, abstract and §§1–2, via earlier review]** [Guu et al. 2015](https://aclanthology.org/D15-1038.pdf):
  intermediate traversal vectors as entity sets; cascading errors without compositional training. Here the set
  format is trained from single hops rather than from paths.
- **[abstract]** [Neural LP](https://arxiv.org/abs/1702.08367): learned rule composition with an entity-based
  inference mechanism; relevant to the later rule-discovery contract.
- **[familiar]** Superposition capacity of distributed codes (Plate's holographic reduced representations,
  linear associative memory): crosstalk grows with the number of superposed items relative to d. Not re-read.
- **Known failure modes:** crosstalk at d < n; count growth over merges; collapse under a mapping loss
  (stop-gradient and scoring loss used, norms reported); a d ≥ n pass that only re-implements enumeration.
- **What this adds:** whether set-trained operators compose on combinations never taught, below the entity
  count, on a fixture with branching, merging and order. No knowledge-graph benchmark claim.

## Scaling

The set code has fixed size d whatever the set's size; a hop costs `d²` plus the cleanup `4d²`, independent of
n and of the set. Reading membership costs `nd` and is needed only at the end of a chain, not at each hop, which
is the point of the study against entity-level hops (`|S|·(d² + nd)` per hop). Capacity is the limit: if d must
grow in proportion to n for sets to stay readable, the method has no scaling advantage over enumeration.

## Computation contract

n = 86, R = 8, K = 4, d ∈ {16, 32, 64, 128}, B = 64, T = 4,000, hops h ≤ 4, set size ≤ 8 in training and ≤ 16 in
tests, float32, CPU.

| Item | Storage | Forward time |
|---|---|---|
| entities, bank, coefficients, β | n·d, K·d², R·K, 1 | forming M_r: R·K·d² per update |
| cleanup (`mlp`) | 4d² + 3d | 4d² per hop per query |
| set code input | | |S|·d per query |
| hop | | d² (+ 4d²) per query |
| scoring | | n·d per query |
| mapping loss | | d per query plus target |r(S)|·d |
| `set-self` second hop | | doubles hop cost for half the batch |
| Adam | 2× parameters; gradients 1× | |
| Stage 0 | no training | per checkpoint: R·n·d² + test queries × h·(d² + n·d) |
| oracle | n² bits per relation | set images by bitset, n²/64 words per query hop |

Per fit about T·B·(h·5d² + n·d) multiply-adds plus R·K·d² per update: about 10⁹ at d = 32 and 2·10¹⁰ at d = 128
(estimates). 128 fits plus Stage 0 (64 checkpoint reads). Estimated 15–40 minutes wall on 3 workers, peak under
1 GiB per worker. Estimates, not speed claims.

Runtime JSON separate from the deterministic scientific JSON, with the same fields as v1: hashes (contract,
runner, v1 runner and checkpoints read in Stage 0), revision and dirty status, command, seeds, hardware and
library versions, BLAS and threads, wall and CPU by phase (Stage 0, generation, training, evaluation per readout,
set chains, report), total worker CPU, peak RSS, updates, distinct supervised queries and exposures, candidates
scored, parameter, optimizer and checkpoint bytes. Unavailable values null with a reason. No tuning cost: none run.

## Before freezing

- One external review; user approval.
- Runner `experiments/set_operators.py`, reusing v1's fixture code; smoke (seed 450, all arms, 200 updates,
  Stage 0 on one v1 checkpoint) checks mechanics only.

Commands (after freezing):

    EV_SMOKE=1 EV_WORKERS=3 .venv/bin/python -m experiments.set_operators
    EV_WORKERS=3 .venv/bin/python -m experiments.set_operators

Results go in `docs/set-operators-v1-results.md` to keep this contract's hash.
