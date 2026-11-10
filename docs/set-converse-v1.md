# Relation converse v1 (draft contract)

2026-11-10. **Draft for review, not frozen.** No runner yet.

## Background

This follows the user's decision (2026-11-10) to keep relation algebra as the core. Composition and closure now run
exactly at the entity-set level, using hard re-encoding between hops
([processor results](set-processor-v1-results.md), [controller results](set-controller-v1-results.md)). The part of
the [relation-algebra design note](relation-algebra-code-space-notes.md) still untested is relations as objects:
operations that take a relation and return a relation. Converse, R⁻¹, is the first such operation in relation
algebra, and [relation operator space v1](relation-operator-space-v1-results.md) found that it does not appear from
data: operators did not become transposes of each other.

## Question

Can the converse of a relation, learned in one direction only, be obtained by an operation on that relation, and
then answer the converse's queries without any converse facts? We compare:
- the fixed algebraic operation, transpose of the operator;
- learned converse operations, including MLPs of depth 1, 2 and 4.

The answer decides whether converse belongs in the core as a fixed operation, like hard re-encoding, or can be
learned content.

## Setup

**Base checkpoints.** No new base training. copies8 (n = 688), seeds 450–453, with hashes verified on load.

| Condition | Role | Checkpoints | Decoder |
|---|---|---|---|
| d = 384, standard loss | **main** | scaling v1, T = 16,000 | bias, calibrated per relation |
| d = 256, count targets | secondary | count-target v1 | norm-relative (normwide), calibrated |

The decoders are those fixed for these conditions in the processor study. Hard re-encoding between hops follows the
processor study's `hard` arm.

**Relation representation.** Each operator is M_r = Σ_k α_rk B_k: a code α_r ∈ ℝ⁴ over a shared bank of four d × d
matrices. A hop is v = M_r c(S), and a candidate b is scored as s_b = x_bᵀ v + β (bias decoder).

**Relations and their converses in the fixture.**

| Relation | Domain → range | Converse in the fixture | Use |
|---|---|---|---|
| `parent` | people → people | `child` | training pair |
| `child` | people → people | `parent` | training pair |
| `flip` | positions → positions | itself (symmetric) | training pair |
| `near` | positions → positions | itself (symmetric) | training pair |
| `step` | positions → positions | none (step back) | **held out** |
| `owns` | people → objects | none (owned by) | **held out** |
| `made-in` | objects → places | none (origin of) | **held out** |
| `likes` | people → objects | none | held out, reported apart (random relation) |

Truth for each converse is the transpose of the fixture's adjacency. **No arm uses facts of a held-out converse**,
except the `transpose-cal` reference, which is labelled as such.

## Arms

Each arm defines an operator, or a map, that is applied in place of M_{r⁻¹}.

| Arm | Converse of r | Trained parameters | Role |
|---|---|---|---|
| `learned` | the trained operator of the fixture's converse, where one exists (`child` for `parent`⁻¹, and so on) | 0 | reference, training pairs only |
| `transpose` | M_rᵀ = Σ_k α_rk B_kᵀ: the same code over the transposed bank; threshold τ_r reused | 0 | **fixed algebraic operation** (candidate core primitive) |
| `transpose-domain` | transpose, with candidates limited to dom(r) as found by the executor (a ∈ dom(r) iff the hop of r from {a} is nonempty) | 0 | diagnostic: built-in domain test |
| `transpose-cal` | transpose, with τ calibrated on the converse's own single-step stream | 0 | reference that uses converse facts |
| `sandwich` | P M_rᵀ Q, with P and Q initialized to I (so it starts at `transpose`) | 2 d² | learned correction of transpose |
| `net-1`, `net-2`, `net-4` | an MLP g([c(T); α_r]) that outputs a code; 1, 2 or 4 hidden layers of width n, ReLU; no transpose in its form | 2 d n + 4 n, plus n² per extra layer | learned converse, no built-in form |

`transpose` and its variants use no training and no converse facts. Whether a fixed transpose fits the project's
"no built-in form" rule is the user's decision. This study measures whether it is sufficient, and whether learned
arms reach it.

## Training (learned arms only)

**Data.** Only the four training pairs. The target for "converse of r applied to T" is c(r⁻¹(T)), where r⁻¹ is
`child`, `parent`, `flip` or `near`. T is a windowed set over r's range, of size 0–8, with relation chosen
uniformly.

**Loss.** Mapping loss ‖ĉ − c(r⁻¹(T))‖² / d, plus binary cross-entropy of the calibrated read. The read uses τ_r,
reused as in `transpose`.

**Schedule.** Adam, lr 10⁻³, 4,000 updates of 128 queries, stream `[2070, seed]`. No tuning: every learned arm uses
these values.

**Derived limitation, recorded in advance.**
- The learned arms see four relation codes in a 4-dimensional α space, and two of them are their own converses.
- Nothing in the training data determines the map at the held-out codes.
- A failure here therefore shows only that converse is **not learnable from this world's pairs**, not that it is
  unlearnable.
- A fair test of a learned converse needs a world with many relation pairs. That would be stage 2, a separate
  contract, and it is warranted only if the user wants converse learned rather than fixed.

## Evaluation

The suite uses stream 2071; every arm is evaluated on the same suite.

1. **Single converse hops**, for every relation:
   - from every member of r's range (singletons);
   - from 10 windowed sets over the range in each of the bands 2–8 and 9–16.
2. **Chains containing one converse**, with hard re-encoding between hops:
   - all composable length-2 types r⁻¹;s and s;r⁻¹;
   - 20 sampled length-3 types with one converse;
   - all from singletons and 2–8 sets.
3. **Reads:**
   - nonempty F1, empty-answer rejection, exact answers;
   - **false positives split by domain**: in dom(r), or outside it. This tests the prediction below that transpose
     fails through candidates the forward relation never scored.

## Decision rule

The rule applies to the main condition, per arm, over 4 seeds.

- **Primary value:** mean nonempty F1 of single converse hops over the held-out relations `step`, `owns` and
  `made-in`, averaged over singleton, 2–8 and 9–16 starts.
- **Chain value:** mean nonempty F1 over chains containing a held-out converse.

| Verdict | Condition, in ≥ 3/4 seeds |
|---|---|
| **derived** | primary ≥ 0.95, chain value ≥ 0.90, empty rejection ≥ 0.95 in every stratum |
| **partial** | primary ≥ 0.80 |
| **not derived** | otherwise |

Flags and comparisons:
- **domain-limited**: `transpose-domain` is derived and `transpose` is not.
- **Learned arms against `transpose`:** gain in primary value per seed. Thresholds as in the processor study: ±0.02,
  positive in ≥ 3/4 seeds.
- **Depth:** `net-2` and `net-4` against `net-1`, a secondary read.
- **Checks on the training pairs:** each arm's single-hop F1 on the training pairs' converses beside `learned`. For
  the learned arms this measures fit; for `transpose` it is a check.

## Expectations recorded before the run

- **[derived] Transpose is exact on scored pairs.** Under the bias decoder, x_aᵀ M_rᵀ x_b + β = x_bᵀ M_r x_a + β. So
  for a ∈ dom(r), `transpose` gives exactly the forward relation's pair decisions. At d = 384 those are ≥ 0.99 on
  single hops.
- **[derived] Transpose is unconstrained off domain.** r was never applied to entities outside its domain, and the
  [alias read](set-controller-v1-results.md) shows that off-domain outputs are not near zero. `transpose` may
  therefore admit false positives outside dom(r). Expect `transpose` partial or derived, and `transpose-domain`
  derived.
- **[derived] The norm decoder breaks score identity.** It divides by the candidate's squared norm, so transposed
  scores differ from forward scores by ‖x_b‖²/‖x_a‖². Expect `transpose` to be weaker in the secondary condition.
- **[derived] The learned nets are underdetermined at held-out codes**, as recorded above. Expect them not derived
  on held-out relations, while fitting the training pairs.
- **[familiar] Depth will not fix this.** ReLU MLPs extrapolate roughly linearly (Xu et al. 2021). In the processor
  study, a second layer did not help transfer.

## Prior work

The searches were run on 2026-11-10 (standard web search):
- "RotatE relation patterns inversion composition knowledge graph embedding";
- "RESCAL bilinear tensor factorization relation matrix inverse relation transpose";
- "Tarski Givant relation algebra three-variable first-order logic equivalence".

Evidence tags follow [prior work](prior-work.md).

**Established methods each component corresponds to.**
- **The operator scorer** x_bᵀ M_r x_a is the RESCAL bilinear model **[abstract]**
  ([Nickel et al. 2011](https://www.dbs.ifi.lmu.de/~tresp/papers/ICML2011-final.pdf)). In a bilinear model the
  inverse relation is the transposed relation matrix. That follows from the form **[derived]**; these searches found
  no source that discusses it.
- **Converse as a property of the relation representation:**
  - RotatE ([Sun et al. 2019](https://arxiv.org/abs/1902.10197)) **[abstract]** represents relations as rotations
    and shows inversion as complex conjugation.
  - The same paper tabulates which embedding families can express inversion: TransE and ComplEx can, DistMult cannot
    **[abstract]**.
  - In those models inversion is a fixed operation of the representation, and it is not learned. That matches the
    `transpose` arm.
- **Relation algebra:** converse is one of its basic operations. By Tarski and Givant, relation algebra is as
  expressive as three-variable first-order logic **[familiar, with
  [summary](https://en.wikipedia.org/wiki/Relation_algebra) as pointer]**.

**What prior results predict.** The form of the model already predicts that transpose is exact on scored pairs; this
study does not need to discover that. The open, empirical questions:
- the off-domain behaviour of operators trained only on their domains;
- whether learned maps reach transpose from few pairs.

**Known failure modes.**
- **Off-domain false positives:** measured directly through the domain split.
- **Threshold mismatch when the converse changes multiplicity** (for example, `made-in`⁻¹ branches where `made-in`
  merges): measured through the 9–16 sets and `transpose-cal`.
- **Underdetermined learned maps:** stated above.

**Cheaper alternatives included.**
- `transpose`, at no cost;
- `learned`, where a trained converse exists.

**What this adds.** No new method. It is the internal test of whether the program's learned operators support the
algebra's converse operation, by transpose, without converse data, and whether learned alternatives reach that.

A survey entry for `docs/prior-work.md` is to be added at freeze time. That file currently carries another session's
uncommitted edit.

## Computation

**Transpose arms.**
- No training.
- Storage: K = 4 transposed bank matrices, 4 d² floats, shared by every relation's converse.
- Per hop: O(d²) plus O(n d) for the read, as for a forward hop.
- Domain test (diagnostic): n singleton hops per relation, O(n d² + n² d), computed once. It stores n bits per
  relation.

**Learned arms.**

| Arm | Parameters |
|---|---|
| `sandwich` | 2 d² (295k at d = 384) |
| `net-1` | about 2 d n (0.53M) |
| `net-2` | about 2 d n + n² (1.0M) |
| `net-4` | about 2 d n + 3 n² (1.95M) |

- Per call: O(d n + (L − 1) n²).
- Training: 4,000 × 128 queries; Adam keeps 2 extra floats per parameter.

**Run size.**
- 4 learned arms × 2 conditions × 4 seeds = 32 fits, plus 8 fixed-arm evaluations.
- Expected time: 3–8 minutes per fit, based on the processor study; under 1 hour on 5 workers with 1 thread each.
  Cap: 2 hours.
- Timing is measured as in the processor study (forward time per call, batch 256) and kept in a separate runtime
  JSON.

## Scaling

- **Transpose:** converse costs nothing extra per relation. Transposing the bank once gives the converse of every
  relation expressed in it, including relations added later. Its cost grows with the bank (K d²), not with the
  number of relations.
- **Domain test:** O(n) storage per relation, plus a one-off O(n) hops to build it. A learned domain code would avoid
  the hops; that is not tested here.
- **Learned converse nets:** cost independent of the number of relations, but they need many relation pairs to train.
  That is stage 2.

## Outputs (planned)

- Runner: `experiments/set_converse.py`.
- Reports: `reports/set-converse-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Durable records: `runs/set-converse-v1/done/`.
- Smoke run: `EV_SMOKE=1`, seed 450, main condition, 200 updates; mechanics only.
