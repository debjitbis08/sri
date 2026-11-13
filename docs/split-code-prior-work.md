# Split code: position and identity bound in memory (prior work)

2026-11-13. Reading notes for suggestion B1 of the [direction review](direction-review.md), and for B2 where it
bears on B1. Written under [literature review](literature-review.md) at the user's request, before any contract.
No training was run. One read of the fixture code was made (see [Computation](#computation)). The section
"Implications" is a set of hypotheses for the user. None of it is a decision.

Evidence tags are those of [prior work](prior-work.md): **[read]** (the named sections were read in the source),
**[abstract]** (abstract, proceedings page or search summary only), **[familiar]**, **[derived]**, **[analogy]**,
plus **[computed here]** and **[hypothesis]**.

## Summary

1. **B1 is the Tolman–Eichenbaum Machine's factorization.** Its action matrices are this project's relation
   operators, its structural code is the position code, and its Hebbian memory holds the conjunction of position
   and sensory code, reset for each environment. As a mechanism B1 adds nothing to it.
2. **Three things differ, and each is a design problem the source does not solve:** relations with several
   answers (sets), facts that are told instead of walked, and arbitrary facts such as `likes`.
3. **In the copies fixture a position is mostly not a property of structure.** Without `likes`, the 86 entities of
   a copy fall into 14 groups that structure can tell apart. Which of two children takes which slot is an arbitrary
   choice that must be made at binding time and kept in memory. The source avoids the problem by numbering the
   relations ("child 1", "child 2").
4. **A learned position code needs many instances.** The source trained on hundreds of environments. Eight fixed
   copies are unlikely to be enough, so the learned arm of B1 and the fresh-instance stream of B2 are probably one
   experiment.
5. **Established baselines exist for "a new instance of a known structure" with no entity codes at all:**
   message passing over the told facts (NBFNet, ULTRA). B1 has to be compared with one of them.

## Search record

2026-11-13, standard web searches:

- "Tolman-Eichenbaum Machine structural code g sensory code x conjunctive hippocampal memory Hebbian fast weights
  generalization new environments Whittington 2020 Cell"
- "Swaminathan Schema-learning and rebinding as mechanisms of in-context learning and emergence clone-structured
  causal graphs"
- "Chan Data distributional properties drive emergent in-context learning in transformers in-weights versus
  in-context burstiness rare classes"
- "ULTRA Towards Foundation Models for Knowledge Graph Reasoning relative relation representations inductive unseen
  entities relations; double equivariance"
- "Chandra Sharma Chaudhuri Fiete Episodic and associative memory from spatial scaffolds in the hippocampus
  Vector-HaSH scaffold heteroassociation"
- "Srinivasan Ribeiro On the Equivalence between Positional Node Embeddings and Structural Graph Representations"
- "Schlag Schmidhuber Learning to Reason with Third-Order Tensor Products TPR-RNN bAbI systematic generalization"
- "Frady Kleyko Sommer A theory of sequence indexing and working memory in recurrent neural networks capacity"
- "Lake Baroni 2023 Nature Human-like systematic generalization through a meta-learning neural network MLC"
- "Doumas Puebla Martin Hummel 2022 A theory of relation learning and cross-domain generalization DORA"
- "Greff van Steenkiste Schmidhuber On the Binding Problem in Artificial Neural Networks"
- "Yin Tucker Zhou Levine Finn Meta-Learning without Memorization mutually exclusive tasks"
- "Tolman-Eichenbaum machine knowledge graph one-to-many relations set-valued structural code entity binding"

Full texts downloaded and read in part (sections named at each entry): the Tolman–Eichenbaum Machine (bioRxiv
preprint v2 of 2019, not the Cell version), its transformer form, schema rebinding, ESBN. Abstracts read in the
source: Abstractors, the relational bottleneck review, double equivariance, positional and structural
representations, data distributional properties. Everything else is a search summary.

## A clash of terms

The review's **position code** means the place a thing holds in a relational structure, shared across instances.
In graph learning the words run the other way **[abstract]**
([Srinivasan and Ribeiro 2020](https://arxiv.org/abs/1910.00452)): a *positional node embedding* is tied to one
graph's node identities, and a *structural representation* is the same for nodes that the graph's symmetries
exchange. The review's position code is a structural representation in their sense, and the review's identity code
is closer to their positional embedding. Below, "position" keeps the review's meaning.

## Sources

### Structure learned once, content bound in memory

**Tolman–Eichenbaum Machine** ([Whittington et al. 2020](https://www.biorxiv.org/content/10.1101/770495v2.full.pdf)).
**[read: main text "The Tolman Eichenbaum machine" and "Model training"; supplement §2.5–2.9 and §4]**

- **Shown.**
  - Two latent codes: an abstract location g that generalizes across environments, and a grounded location p
    specific to one environment.
  - g moves by a learned weight matrix per action: g_t = D_a g_{t−1}. "D_a is a set of learnable weights for each
    available action."
  - p is the conjunction of g and the sensory code x. An element-wise product of tiled copies is used, which the
    supplement states is equivalent to an outer product.
  - p is stored by Hebbian learning in a matrix M and retrieved by attractor dynamics. Indexing M with g predicts
    the sensory code. Indexing it with x returns candidate locations, which correct path integration.
  - M is set to zero each time the agent enters a new environment. All other weights are kept.
  - Training is prediction of the next sensory input across many environments, by backpropagation through time
    truncated at 25 steps. For two-dimensional worlds "typically after 200–300 environments, the agent has fully
    learned the structure", each environment lasting about 2,000–5,000 steps.
  - Non-spatial tasks: transitive inference on lines of 4–6 items, and a family tree of 15 or 31 people with ten
    relations as actions: "sibling, parent, grandparent, child 1, child 2, aunt/uncle, niece/nephew 1,
    niece/nephew 2, cousin 1, cousin 2". After training, a new node seen through one relation supports inference
    of its other relations.
- **Differs.**
  - Every relation is a function: one action leads to one node. Relations with several answers are split by
    numbering. This project's `child` returns a set.
  - Experience is a walk, so the agent always holds exactly one current location and gets its next one by one
    transition. Here facts are told in any order and queries start from sets.
  - All structure is shared. There are no arbitrary facts inside an environment.
  - Sensory codes are one-hot (compressed to two-hot).
- **Hypothesis [analogy].** The operator bank is D_a. The review's B1 is this model with set codes in place of a
  single location.

**The same model as a transformer** ([Whittington, Warren and Behrens 2022](https://arxiv.org/abs/2112.04035)).
**[read: §3–5]**

- **Shown.** One attractor step of the Hebbian memory equals attention over the stored (g, x) pairs, with g as
  the key. g then plays the part of a position encoding that is computed by path integration instead of fixed.
  The transformer form learned with fewer samples and less time per step. The paper says the comparison is not
  a fair one, since the original code was not tuned, and that the original paper reports "up to 50,000 gradient
  updates for full training".
- **Not shown.** The claim that the transformer form stores and retrieves many more memories is stated as
  "not shown here".
- **Hypothesis [analogy].** A key-value memory with one slot per (position, identity) pair is the practical form
  of the binding. This matches the review's A2 and the project's kept-centre memory.

**Schema rebinding in clone-structured graphs**
([Swaminathan et al. 2023](https://arxiv.org/abs/2307.01201)). **[read: abstract, §2]**

- **Shown.** A latent transition graph (the schema) is learned once. A new environment with the same structure
  and different observations is learned by keeping the graph and re-learning only the emission matrix, with
  expectation–maximization. A fast variant updates only the entries that the prompt made surprising.
- **Differs.** A discrete probabilistic model fitted by EM, so it is a comparator under the purely-neural rule,
  not a component. One action per step and one observation per state.
- **Hypothesis [analogy].** Rebinding gated by surprise is close to the project's surprise as an experience type.

**Fixed scaffold with heteroassociation** ([Chandra, Sharma, Chaudhuri and Fiete 2025](https://www.biorxiv.org/content/10.1101/2023.11.28.568960.full.pdf)).
**[abstract]** Content is stored by association to a pre-structured scaffold of states, which separates the
stable states from the content. Capacity degrades gradually in recall detail instead of failing at a cliff.
Context only: the scaffold there is fixed grid states, not a learned relational structure.

### Binding mechanisms

**Emergent Symbol Binding Network** ([Webb, Sinha and Cohen 2021](https://arxiv.org/abs/2012.14601)).
**[read: abstract, §3, §5, §6.1]**

- **Shown.** A controller writes keys, and an encoder writes values (image embeddings) to a key-value memory. The
  controller never sees the embeddings. It receives only keys retrieved by matching the current embedding to
  stored values. Rules learned this way generalized almost perfectly to new entities. Temporal context
  normalization helped every model.
- **Their stated limit.** "One open question is whether the strict division between the two information
  processing streams in the ESBN is necessary, and whether it limits the sorts of relations and rules that it
  can learn." The tasks use at most 9 items.
- **Differs.** Keys are per-episode slots produced by a recurrent controller. They carry no learned structure
  that operators act on.

**Abstractors and the relational bottleneck** ([Altabaa et al. 2024](https://arxiv.org/abs/2304.00195),
[Webb et al. 2024](https://arxiv.org/abs/2309.06629)). **[abstract]** Relational processing is kept apart from
object features, with gains in sample efficiency on relational and mathematical tasks. Already recorded in prior
work under "Relation codes, relational bottleneck and context normalization".

**Tensor products and holographic binding.**
- **[familiar]** A tensor product binds a role vector to a filler vector, and a sum of bindings holds a structure
  (Smolensky 1990). With orthonormal roles the fillers are recovered exactly. The dimension is the product of
  the two. Holographic reduced representations keep the dimension and pay in noise (Plate 1995).
- **[abstract]** [Schlag and Schmidhuber 2018](https://papers.nips.cc/paper/2018/hash/a274315e1abede44d63005826249d1df-Abstract.html):
  a recurrent network that learns to write and read third-order tensor-product bindings, trained end to end,
  reached about 1.3% mean error on bAbI with all tasks trained together and generalized better on
  systematically different test data.
- **[abstract]** [Frady, Kleyko and Sommer 2018](https://arxiv.org/abs/1803.00412): crosstalk limits retrieval
  from superposed bindings; the capacity of the published vector-symbolic models follows one theory. The
  formulas were not read.
- **[abstract]** [Greff, van Steenkiste and Schmidhuber 2020](https://arxiv.org/abs/2012.05208): the binding
  problem as segregation, representation and composition. A framing, with no numerical results.
- **[derived, direction review]** Sums of concatenated (context, position) codes cannot tell
  {(c₁, p₁), (c₂, p₂)} from {(c₁, p₂), (c₂, p₁)}. This is the classical superposition problem **[familiar]**, and
  the tensor product is its standard answer.

**Role binding by synchrony** ([Doumas, Puebla, Martin and Hummel 2022](https://arxiv.org/abs/1910.05065)).
**[abstract]** Cross-domain generalization as analogical inference over structured relational representations,
learned from non-relational inputs, with transfer between two video games. The binding mechanism was not read.

### Reasoning over a new graph with no entity codes

- **[abstract]** [Srinivasan and Ribeiro 2020](https://arxiv.org/abs/1910.00452): every task done with node
  embeddings can be done with structural representations and the reverse; the two relate as samples to a
  distribution.
- **[read: §3–4 in part; abstract]** [Galkin et al. 2024, ULTRA](https://arxiv.org/abs/2310.04562): no entity or
  relation embeddings are learned. Representations are computed from the graph, conditioned on the query (the
  labelling trick), so the model runs on a new graph with new entities and new relations without fitting. The
  abstract reports zero-shot link prediction on 57 graphs often on par with trained baselines.
- **[abstract]** [Zhou et al. 2023, double equivariance](https://arxiv.org/abs/2302.01313): equivariance to
  permutations of both node and relation identities is necessary for such transfer and is not sufficient.
- **Already in prior work:** NBFNet, Edge Transformer and CLUTRR (facts given at question time).
- **Differs.** These compute an answer from the told facts at query time, at a cost that grows with the number of
  facts per query. They hold no persistent code for an entity and no memory.
- **Bearing on B1.** They are the established solution to "a new instance of a known structure". A structural
  representation is, by construction, the same for entities the structure cannot tell apart, which is the limit
  measured on the fixture below.

### Training so that the weights cannot hold particulars (B2)

- **[read: abstract]** [Chan et al. 2022](https://arxiv.org/abs/2205.05055): a transformer learned from context
  instead of from weights when the training data were bursty and had many rarely occurring classes, and more
  strongly when item meanings changed between sequences. In their first experiments the two kinds of learning
  traded off. A Zipfian distribution let them coexist. Recurrent models did not show it on the same data.
- **[abstract]** [Yin et al. 2020](https://arxiv.org/abs/1912.03820): when one function can solve every training
  task, a meta-learner memorizes that function and ignores the task's data. Tasks must be mutually exclusive, or
  the weights' information must be penalized. Already cited in prior work.
- **[abstract]** [Lake and Baroni 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10620072): training over a stream
  of episodes, each a small compositional task, gave systematic generalization that matched people. Whether
  word meanings are re-drawn per episode was not confirmed from the source.
- **[read: local]** [Amortized introduction v1](amortized-introduction-v1.md): behaviour that had to come from
  what was said generalized for copying and was memorized for reversal.
- **[read: local]** [Extensible base v1](set-extensible-base-v1-results.md): a reset copy was re-acquired within
  a few hundred updates while the operators trained.

## The fixture: what structure can and cannot tell apart

**[computed here]** Colour refinement on one copy (the base fixture, 86 entities), starting from the entity class
and refining by the classes of neighbours under each relation in both directions. This is the partition a
message-passing network can reach.

| Relations used | People (30) | Objects (32) | Places (8) | Positions (16) | Total classes |
|---|---|---|---|---|---|
| All but `likes` | 4 | 1 | 1 | 1 | 7 |
| All eight | 30 | 32 | 8 | 1 | 71 |

**[derived]** from the generator's symmetries, without `likes`: the two trees can be exchanged, and so can the two
subtrees under any person, together with their objects and places. People therefore fall into 4 orbits (the tree
levels), and objects and places into one each. On the cycle, the rotations that keep both `step` and `flip` are
by 0 and by 8, so the 16 positions fall into 8 antipodal pairs. That is 14 orbits. Colour refinement finds fewer
on the cycle because it does not see the two fixed points of `flip`.

Readings:

- **A position in the review's sense is not determined by structure here.** Structure gives a person's level. It
  does not say which of the 16 leaves a leaf is. An operator that answers "the children of this person" needs a
  code that separates the 30 people, and the remaining separation is an arbitrary labelling.
- **The labelling has to be chosen per instance and kept.** If Ann's children are Bo and Cy, either may take the
  first child slot, but every later fact about Bo must use the slot he was given. That choice is made at binding
  time and stored in memory. It is not computed by a feed-forward function of the structure.
- **The Tolman–Eichenbaum Machine gets the labelling from its inputs:** numbered relations, and one current
  location carried along a walk from an arbitrary start.
- **`likes` separates everything, and differs in every copy.** It cannot define a position shared across copies.
  It is the arbitrary fact that the review's A2 sends to memory.
- **[read: local]** This matches the [geometry post hoc](set-types-geometry-posthoc.md): the operator-response
  profile carries type (0.97–1.00) and no copy identity. A structure-only position code would be about that
  coarse.
- **Fixtures with rigid positions exist.** A chain has no symmetry, so a position is a rank. That is transitive
  inference in the source, and the orders and counting rung of the review's B5.

## What the literature already predicts for the B1 test

- **[derived]** With positions told and exact copies, the dimension the operators need stops depending on the
  number of copies by construction: the operators see one copy's structure. That arm is a sanity check and an
  upper bound, as the review says. It needs no literature.
- **[read]** Learning a structural code from prediction across instances works, for functional relations and
  walked experience, given hundreds of instances.
- **[hypothesis]** Eight fixed copies will not train a position code. The learned arm needs generated instances.
- **[abstract]** Where one function fits every training instance, the weights will hold it. With eight fixed
  copies, a table of 688 positions is such a function.
- **Not predicted by anything read:** whether set-valued hops compose in a position space as they did in the flat
  space, and whether a slot assignment can be learned for told facts.

## Known failure modes

| Failure | Source | How a B1 design can meet it |
|---|---|---|
| Positions exchanged by a symmetry get one code | derived above; structural representations | Assign slots at binding time and store them; or use a fixture with rigid positions first |
| The core memorizes instances | Yin et al.; Chan et al.; amortized introduction v1 | Fresh identities per episode, many rarely seen identities, varied instances |
| Sets that mix contexts lose their pairing | superposition problem; the review's derivation | Conjunctive keys, or one set code per context |
| Memory crosstalk grows with stored bindings | Frady et al. (formulas not read); Hopfield capacity **[familiar]** | Slot memory with attention retrieval, as in the transformer form |
| A strict split limits what relations can be learned | ESBN's own limit | Keep a control where the operators also see identity |
| Slow, fragile training of the structural code | "up to 50,000 gradient updates" for the original model | Told-position arm first; measure updates and instances needed |
| Context boundaries unknown | the source resets memory at each boundary | Tell the context first, as the review proposes |

## Established baselines and cheaper alternatives

1. **Message passing over the told facts** (NBFNet-style, conditioned on the query). No entity codes, and no
   fitting for a new instance. This is the comparison that says whether a persistent position code earns anything
   on this fixture. It costs work per query in proportion to the facts.
2. **The copy-factored tensor-product code** already derived in the [scaling draft](set-operators-scaling-v1.md):
   entity code = copy key ⊗ local code, with operators I ⊗ R_r acting on the local factor. With orthonormal copy
   keys it is exact at d = copies × local dimension. With superposed keys the copy factor can be smaller, at the
   price of readout crosstalk between copies. Either way the copy factor multiplies the dimension the operators
   work in. It is the closed-form version of "positions told" inside one flat space, and it shows that the saving
   in B1 comes from moving the copy factor out of the operator space into memory.
3. **The transformer form of the source model**, whose code is public, on the same fixture with numbered
   relations. This reproduces the source before changing it.
4. **Facts as memory writes alone** (the review's A2), with no position code. On a fixture where structure gives
   only 14 classes, this may be most of what B1 can show.

## Implications for the B1 design

All **[hypothesis]**, for the user.

1. **Name the design accurately:** the Tolman–Eichenbaum factorization with set-valued relation operators and
   told facts. Report it as inspired by that model, not as a test of it.
2. **Run the learned arm on generated instances, not on eight copies.** This merges B1's learned arm with B2.
   Identities should be re-drawn for every instance.
3. **Decide how slots are assigned.** Three options: numbered relations as in the source (simple, and it changes
   the fixture's `child` into `child 1` and `child 2`); an arbitrary assignment made at write time by the memory
   (keeps set-valued relations, and is the new part); or positions kept only up to what structure determines,
   with members resolved by fact memory.
4. **Start where positions are rigid.** A fixture of orders (chains of different lengths, the number line) has no
   symmetry problem and is the review's second target task. The family world could follow once slot assignment
   works.
5. **Keep `likes` and cross-copy `made-in` out of the position code.** They need the fact memory of A2, so B1
   and A2 meet in one design.
6. **Mixed-context sets:** hold a set as one code per context in the first test, and say so as a limit.
7. **Comparison arms:** the current flat code, positions told, positions learned, and message passing over told
   facts. Read the number of instances and updates the learned arm needs.

## What B1 would add beyond prior work

As a mechanism, nothing found here: structure learned once with content bound in memory is the source model, and
key-value binding with a controller kept away from content is ESBN. Three parts were not found in these searches:
relation operators that return sets in the structural space, slot assignment for told facts where structure
leaves positions exchangeable, and arbitrary facts held beside the structural code. "Not found" means only that
these thirteen searches did not find them. The one search aimed at set-valued extensions of the source model
returned none.

## Not read

- The Cell version of the source paper (the 2019 preprint was read), and its code.
- Capacity formulas in Frady et al.; the binding mechanism of DORA; the methods of Lake and Baroni, Yin et al.,
  Chan et al. beyond the abstract; NBFNet and ULTRA beyond the passages on inputs.
- Latent-cause and context-inference models, for the case where the context is not told.
- Follow-up work on the source model (for example on learning the structural code faster) was not searched.

## Reproduce and computation

```bash
.venv/bin/python - <<'EOF'
import sys; sys.argv = ['x']
import numpy as np
from experiments import set_scaling as S
fx = S.get_fixture('base')
cls = np.repeat(np.array(S.CLASSES, dtype=object), S.SIZES1)
def refine(rels):
    cur = np.unique(cls, return_inverse=True)[1]
    while True:
        sig = [(cur[i],) + tuple(tuple(sorted(cur[np.flatnonzero(v)])) for r in rels
                                 for v in (fx.A[r][i], fx.A[r][:, i])) for i in range(fx.n)]
        ids = {}
        new = np.array([ids.setdefault(s, len(ids)) for s in sig])
        if len(set(new)) == len(set(cur)):
            return new
        cur = new
for rels in ([r for r in S.RELS if r != 'likes'], list(S.RELS)):
    c = refine(rels)
    print(len(rels), 'relations:', {k: len(set(c[cls == k])) for k in S.CLASSES}, 'total', len(set(c)))
EOF
```

One process, one fixture construction, about 6 s wall including the library import (one timing, not repeated).
No fits and no selection.
Nine PDFs were downloaded for reading and are not stored in the repository.
