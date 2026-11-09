# Multi-hop processing and hop control: prior work

2026-11-09. Shared survey for the [shared between-hop processor v1](set-processor-v1.md) and
[hop controller v1](set-controller-v1.md) contracts. Evidence tags as in [prior work](prior-work.md).

**Searches.** Standard web searches on 2026-11-09:
- GNN-QE neural-symbolic fuzzy sets complex logical query answering;
- CQD complex query answering with neural link predictors;
- Bansal 2022 logical extrapolation without overthinking;
- MINERVA reinforcement learning knowledge base NO_OP.

Other entries are **[familiar]** from earlier project notes or general knowledge, and are marked so.

## Between-hop processing of set states

**Complex query answering, entity-space methods.**
- **CQD** — [Arakelyan et al. 2021](https://arxiv.org/abs/2011.03459) **[abstract]**:
  - Shown: queries are decomposed into atoms scored by a pretrained link predictor and combined with t-norms. CQD-Beam
    keeps the top-k entities per intermediate variable. It reports better Hits@3 than query-embedding methods with
    far less training data.
  - Differs from here: the link predictors are learned on incomplete graphs.
  - Hypothesis for us: an explicit entity set between hops beats a purely latent state.
- **GNN-QE** — [Zhu et al. 2022](https://arxiv.org/abs/2205.10128) **[abstract]**:
  - Shown: every intermediate variable is a fuzzy set over all entities. Projections are GNNs and logic is product
    fuzzy logic. Strong results, plus readable intermediate sets and answer-count estimates.
  - Differs from here: per-hop cost is O(entities), the same scaling as our gated cleanup.
  - Hypothesis for us: the soft cleanup is the closest established counterpart.
- **Query-embedding methods** (GQE, Query2Box, BetaE) **[familiar]** keep the query in a latent space, like our
  `latent` chain and the MLP processors.

**Neural algorithmic reasoning.** [Veličković & Blundell 2021](https://arxiv.org/abs/2105.02761) **[familiar]**
proposes encode–process–decode with a shared learned processor iterated on a latent state. It motivates the MLP
processor but guarantees no generalization in our setting.

**Extrapolation and iteration.**
- [Xu et al. 2021](https://arxiv.org/abs/2009.11848) **[familiar]**: ReLU MLPs extrapolate roughly linearly outside
  the training range.
- [Bansal et al. 2022](https://arxiv.org/abs/2202.05826) **[abstract]**:
  - Shown: recurrent networks deteriorate when iterated past their training depth ("overthinking"). Recall (input
    re-injection) and progressive training that discourages behaviour specific to the iteration count help them
    extrapolate.
  - Hypothesis for us: processors trained with at most two applications may drift at five.
- [Bengio et al. 2015](https://arxiv.org/abs/1506.03099) **[familiar]**: scheduled sampling trains on the model's own
  predicted inputs to reduce exposure bias. Rollout training on the processor's own outputs is the same idea.

**Cleanup and associative memory.**
- Vector-symbolic cleanup memories usually return the single nearest stored item **[familiar]**.
- Modern Hopfield networks and attention ([Ramsauer et al. 2020](https://arxiv.org/abs/2008.02217)) **[abstract]**
  use a softmax update whose weights sum to one. That is not the independent multi-member gate used here; the external
  review of 2026-11-09 stressed that their guarantees do not transfer.

## Choosing relations and deciding when to stop

**Path-walking agents.** MINERVA — [Das et al. 2018](https://arxiv.org/abs/1711.05851) **[abstract]**:
- Shown: an agent trained by reinforcement learning walks a knowledge graph from the start entity to the answer. It
  conditions on the query relation and its path history. A NO-OP self-loop lets it stop early on easy queries and walk
  longer on harder ones.
- Differs from here: the agent walks single entities, not sets, and its answer is the node it ends on.
- Hypothesis for us: a policy over relations plus a stop action, trained from answer reward, is a standard design.
  Set-valued closure answers are not covered.

**Learned halting.**
- Adaptive Computation Time — [Graves 2016](https://arxiv.org/abs/1603.08983) **[familiar]**: learns a halting
  distribution with a ponder cost. It sets how long to compute, not which operation to apply.
- PonderNet ([Banino et al. 2021](https://arxiv.org/abs/2107.05407)) **[familiar]** puts the halting step on a
  probabilistic footing.
- Known failure mode **[derived]**: a step penalty can reward stopping too early, so premature stops and budget
  exhaustion must be reported apart.

**Program induction with policy gradients.** Neural Symbolic Machines (Liang et al. 2017) **[familiar]**: REINFORCE
over discrete programs from answer reward suffers high variance and spurious programs.
- Mitigations: baselines and supervised pretraining.
- Here, supervised action sequences are a told-script reference only, per the project's rule that told scripts are
  comparisons.

**Fixed-point closure.** Reachability ("all descendants") is the least fixed point of repeated projection, as in
Datalog semi-naive evaluation **[familiar]**: stop when no new facts appear. Hard-coding that test is a built-in
procedure. The controller study uses it only as a reference, and asks whether a learned stop output can reproduce it
from the state.

## Program implications (hypotheses, not results)

- Calibrated canonicalization is a strong baseline; latent processors must beat it on held-out compositions, not
  merely fit training chains.
- A controller should see a state from which "nothing new" is readable. The executor's accumulated and frontier sets
  give that only if they are exposed to it.
