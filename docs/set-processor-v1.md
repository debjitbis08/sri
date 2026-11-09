# Shared between-hop processor v1 (contract)

2026-11-09. Frozen when committed with `experiments/set_processor.py`.

Follows:
- the [re-encoding note](set-operators-reencode-posthoc.md) and its external review;
- the [norm-decoder re-encoding note](set-operators-reencode-norm-posthoc.md);
- the user's direction (2026-11-09) to test a shared nonlinear processor trained through short rollouts, with
  calibrated hard re-encoding as the established baseline.

## Question

Can a learned continuous processor outperform calibrated canonicalization on held-out compositions? The processor
is applied between relational hops, with entity codes and relation operators frozen. Two secondary questions:
- does rollout training add anything over single-step training;
- does a second hidden layer add anything at matched arithmetic?

The number of hops is given by the query, as before; choosing hops is a separate study.

## Setup

**Base checkpoints.** copies8 (n = 688), four seeds each (450–453); hashes are verified on load.

| Condition | Role | Checkpoints | Decoder |
|---|---|---|---|
| d = 256, count targets | **main** | count-target v1 | norm-relative |
| d = 256, standard loss | secondary | scaling v1 | norm-relative |
| d = 384, standard loss | control | scaling v1 | bias |

- **Frozen:** entity codes E, the K = 4 operator bank, β.
- **Decoder:** fixed per condition by the rule in the norm-decoder note (higher mean re-encoded F1 over seven
  families).
- **Thresholds:** τ_r are calibrated per relation by the norm-decoder procedure (calibration v1 stream, 100 batches,
  single steps only).

**Chain.** v₀ = c(S) = S E. For each hop h, apply v ← M_{r_h} v. After every hop but the last, apply v ← P(v, r_h).
The final state is read by the decoder: member if s(v) > τ_{r_last}. Every arm uses the same final read, so arms
differ only in what happens between hops.

**Relation identity.** Every processor receives the relation of the hop it follows: a threshold τ_r in the gated
arms, a hidden bias b_r in the MLPs.

## Arms

| Arm | Processor P(v, r) | Trained parameters | Multiply-adds per call |
|---|---|---|---|
| `latent` | identity (the published chain) | 0 | 0 |
| `hard` (baseline) | Eᵀ 1[s(v) > τ_r] | 0 | 2 n d |
| `soft-init` | Eᵀ σ(k (s(v) − τ_r)), k₀ = 40 (norm) or 4 (bias), τ = calibrated | 0 | 2 n d |
| `soft-step` | the same; k and τ_r trained on single steps | 9 | 2 n d |
| `soft-roll` | the same; trained on single steps plus rollouts | 9 | 2 n d |
| `mlp1-step` | v + W_o relu(W₁ v + b_r), width h = n; W_o initialized to 0 | 2 d n + 8 n | 2 d n |
| `mlp1-roll` | the same, single steps plus rollouts | 2 d n + 8 n | 2 d n |
| `mlp2-roll` | v + W_o relu(W₂ relu(W₁ v + b_r) + b₂); h with 2 d h + h² = 2 d n (h = 390 at d = 256, 438 at d = 384) | ≈ 2 d n | 2 d n |
| `forced` | reference: the last hop starts from c(true intermediate set) | — | — |

- The MLPs start as the identity, so at initialization they equal `latent`.
- The gated arms reuse E, so their trainable parameter count is tiny. Arithmetic is matched across processors;
  parameter count is not.

## Training

| Setting | Value |
|---|---|
| Optimizer | Adam, lr 10⁻³, 4,000 updates, no tuning: every trained arm uses these fixed values |
| Stream | `[2050, seed]` |
| Start sets | windowed, sizes 0–8, as in scaling v1 |

- **Single-step loss** (both kinds of arm): relation r uniform; start set S from the window of r's domain.
  - P sees M_r c(S); target c(R(S)).
  - Loss ‖P − c(R(S))‖² / d.
  - Step arms use 128 queries per update.
- **Rollout loss** (roll arms only; 64 single-step queries plus 64 rollout queries per update): 4 sequences per
  update, 16 start sets each.
  - Sequences are drawn uniformly from the **trained-adjacency** types of length 2 and 3. Every adjacent pair is in
    scaling v1's TRAIN2: 7 types of length 2 and 9 of length 3.
  - The processor runs on its own outputs.
  - Loss: mapping loss at each intermediate state against c(true intermediate set), plus binary cross-entropy of the
    final calibrated read.
- **No composition outside TRAIN2 adjacencies is ever trained.** `child` never precedes a processor call in
  training, and neither do `flip`, `made-in` or `likes`. The step arms see no composition at all.

## Evaluation

All arms are evaluated on the same fixed suite (stream 2051):
- **Lengths 2–4:** all composable types, read from every member of the start domain (singletons).
- **Sets:** held-out 2-hop and all length-3 types use the windowed evaluation sets (2–8 and 9–16).
- **Lengths 4–6:** 10 windowed sets per type and size band.
- **Lengths 5 and 6:** 20 sampled trained-adjacency types and 20 sampled novel-adjacency types each; `likes`
  excluded.

Strata: start (singleton, 2–8, 9–16) × length band (2–3, 4–6) × adjacency (trained, novel). Chains containing `likes`
are reported apart.

Reads per stratum:
- nonempty F1;
- empty-answer rejection;
- exact answers;
- **intermediate support**: whether every intermediate gate (gated arms), or every decoded processed state (other
  arms), equals the true set.

Recovery: on structured chains of length 4–6, count the queries `hard` gets wrong and the arm gets exactly right, and
the reverse.

## Decision rule

Each arm is compared with `hard`, per condition.

- **Primary value:** mean nonempty F1 over the three novel-adjacency, length 4–6 strata (singleton, 2–8, 9–16).
- **Gain:** the primary value minus `hard`'s, per seed.

| Verdict | Condition |
|---|---|
| **outperforms** | mean gain ≥ 0.02, positive in ≥ 3/4 seeds, and both guards pass |
| **outperforms with cost** | gain as above, but a guard fails |
| **matches** | \|mean gain\| < 0.02 |
| **worse** | mean gain ≤ −0.02 |
| **mixed** | anything else |

Guards:
- no other structured stratum loses more than 0.02 F1 against `hard` in any seed;
- no stratum loses more than 0.02 empty rejection.

Secondary reads, no verdict:
- roll minus step, per block (`soft`, `mlp1`);
- `mlp2-roll` minus `mlp1-roll`;
- the recovery counts;
- the learned k and τ.

The main condition decides the headline. The d = 384 control is where `hard` is already near ceiling, so it mainly
shows harm.

Expectations recorded before the run:
- Untrained `soft-init` will trail `hard`, because at these k the gates leak.
- Training may or may not fix that.
- The MLPs start from the latent chain, which is far below `hard` (smoke run, poorly calibrated: 0.76 against 0.93).
  4,000 updates may not close that gap.

## Prior work

Search 2026-11-09. Standard web searches:
- "GNN-QE neural-symbolic fuzzy sets complex logical query answering";
- "Complex Query Answering with Neural Link Predictors CQD beam";
- "Bansal 2022 logical extrapolation without overthinking";
- "MINERVA reinforcement learning knowledge base NO_OP".

Evidence tags as defined in [prior work](prior-work.md). The shared survey is in
[multi-hop processing prior work](multi-hop-processing-prior-work.md).

**Established methods each component corresponds to.**
- **Relation operators on set vectors:** TensorLog / Neural LP style projection.
- **Hard re-encoding:** projection to a crisp entity set between hops. This is entity-space query answering, as in
  CQD-Beam's top-k entities per hop [abstract] ([Arakelyan et al. 2021](https://arxiv.org/abs/2011.03459)).
- **Soft cleanup:** a fuzzy set over all entities between hops, as in GNN-QE [abstract]
  ([Zhu et al. 2022](https://arxiv.org/abs/2205.10128)). There the projection is a GNN and the logic is product
  fuzzy logic.
- **The MLP processors:** the encode–process–decode processor of neural algorithmic reasoning [familiar]
  ([Veličković & Blundell 2021](https://arxiv.org/abs/2105.02761)).
- **Rollout training on the model's own outputs:** related to scheduled sampling [familiar]
  ([Bengio et al. 2015](https://arxiv.org/abs/1506.03099)).

**What prior results predict.**
- [abstract] In complex query answering on knowledge graphs, methods that keep an explicit (fuzzy) entity set per
  intermediate variable (CQD, GNN-QE) report better multi-hop accuracy than query-embedding methods that stay in a
  latent space. **[analogy]** That predicts `hard` and `soft` ≥ the MLPs here. The settings differ: their projections
  are learned link predictors on incomplete graphs, ours frozen linear operators on a complete synthetic graph.
- [familiar] ReLU MLPs extrapolate roughly linearly outside the training range
  ([Xu et al. 2021](https://arxiv.org/abs/2009.11848)). **[derived]** The latent state's norm grows with path
  multiplicity, so the MLPs will meet out-of-range inputs on 9–16 sets and long chains.
- [abstract] Recurrent "thinking" networks deteriorate when iterated past their training depth unless the input is
  re-injected and training discourages behaviour specific to the iteration count
  ([Bansal et al. 2022](https://arxiv.org/abs/2202.05826)). Here the processor is applied at most twice in training
  and up to five times at test.
- [abstract] The guarantees of modern-Hopfield and attention updates
  ([Ramsauer et al. 2020](https://arxiv.org/abs/2008.02217)) do not carry over to independent sigmoid gates
  (external review).

**Known failure modes, and how the design handles them.**
- **Overthinking or drift past the training depth.** Lengths 4–6 are tested, with the intermediate support read.
- **Gains from supervision rather than architecture.** Step and roll arms are compared for the same block.
- **Gains from capacity.** Arithmetic is matched; parameter counts are stated, not matched.
- **Leaky soft gates.** `soft-init` is reported as an untrained reference.

**Cheaper alternatives included.** `hard` (no training) and `latent`.

**What this adds.** Nothing new as a method. It is the needed internal test of whether learned continuous between-hop
processing beats calibrated canonicalization on these frozen operators.

## Computation

Per query and hop, ahead of the processor call, the hop costs d² and the final read n d.

| Processor | Time per call | Persistent state |
|---|---|---|
| gated arms | 2 n d | 9 floats |
| `mlp1` | 2 d n | 2 d n + 8 n floats |
| `mlp2` | 2 d h + h² ≈ 2 d n | ≈ 2 d n floats |

- **Training:** 4,000 updates with 128 queries (step arms) or 64 + 64 (roll arms). Each rollout has up to 2
  processor calls and 3 hops. Adam keeps 2 extra floats per parameter.
- **Fits:** 5 trained arms × 3 conditions × 4 seeds = 60. Plus 12 fixed-arm evaluation tasks.
- **Calibration:** O(B n d) with B ≈ 5,500 queries per checkpoint.
- **Evaluation:** O(Q L (d² + 2 n d) + Q n d) for Q queries of length L.
- **Limits:** 5 worker processes, 1 thread each, 4-hour cap.

**Timing.** Per arm, the processor's forward time on a batch of 256 hop outputs is measured after 5 warm-ups: the
median and quartiles of 30 repeats, beside the hop's own time. Runtime JSON is kept separate. From the smoke run,
about 75 ms per update is expected (≈ 5 minutes per fit).

**Retained data.** Processor checkpoints. Raw training examples are not retained.

## Scaling

The gated processors cost O(n d) per hop, linear in the number of entities. The MLPs at matched arithmetic cost the
same. A latent processor saves compute only if its width can stay below n as n grows; this study does not test that.
If entity-space canonicalization wins, its O(n) per-hop cost is the price at scale. Sparse or top-k variants such as
CQD-Beam are the known way to bound it.

## Outputs

- `reports/set-processor-v1.json.gz` (all results), `reports/set-processor-v1-summary.json`,
  `reports/set-processor-v1-runtime.json`.
- Durable records in `runs/set-processor-v1/done/`; rerunning the command resumes.
- Smoke: `EV_SMOKE=1` runs seed 450, the main condition, 200 updates, with smoke-mode calibration (10 batches). It
  checks mechanics only.
