# Hop controller v1 (contract)

2026-11-09. Frozen when committed with `experiments/set_controller.py`.

Follows the user's question (2026-11-09), "Is the number of hops currently fixed?", and the external answer: a
controller that chooses the next relation or STOP, with cleanup keeping the intermediate set usable. Explicit chains,
recursive closure and implicit procedures need different stopping tests. This study takes the first two.

Constraints:
- The system stays purely neural: the stop decision is a learned output.
- Told action sequences are a comparison only, not the main route.
- The built-in "stop when nothing new" rule is a reference, not part of the system.

## Question

From the answer alone, can a learned controller learn which relation to apply and when to stop? Then three tests:
- **Depth.** Does stopping extend to closures one level deeper than any trained closure?
- **Composition.** Does it transfer to closure over relations never trained in closure mode? There it must run up to
  17 hops.
- **Novelty input.** Does exposing the code of newly reached members matter?

## Executor (fixed, not trained)

**Base.** copies8, d = 384, standard loss (scaling v1), seeds 450–453; one executor per controller seed.

**Hop.** Hard re-encoding with the bias decoder, calibrated per relation by the norm-decoder procedure on the
calibration v1 stream. This is the processor study's baseline at d = 384. Each hop computes S ← 1[s(M_a c(S)) > τ_a].

**State.**
- The current set S, starting from the singleton start entity.
- The accumulated set A: the union of the sets reached after each hop, starting empty.
- The newly reached members N = S ∧ ¬A_before.

This bookkeeping is fixed elementwise logic in the executor, disclosed as built in, like the hard cleanup.

**Readout.** S for `repeat` questions, A for `closure` questions. The question supplies the readout.

## Questions

A question is (mode, relation r, k), plus a start entity.

**Training families** (12 repeat and 2 closure):
- `repeat/r/1` for the seven structured relations.
- `repeat/r/2` for the five whose range equals their domain (`parent`, `child`, `step`, `flip`, `near`).
- `closure/child` (ancestors) from tree levels 0–2; it needs 1–3 hops including the final hop that finds nothing new.
- `closure/parent` (descendants) from levels 1–3; it needs 1–3 hops.

Every start in each family is used, from its domain or level.

**Test families.**

| Test | Family | Hops needed |
|---|---|---|
| Depth | `closure/child` from level 3 | 4 |
| Depth | `closure/parent` from level 0 | 4 |
| Composition | `closure/step` | 17 |
| Composition | `closure/near` | 9 |
| Composition | `closure/flip` | 2–3 |
| Composition | `closure/owns` | 1–2 |
| Composition | `closure/made-in` | 2 |

The composition relations are trained only in `repeat` mode. Required hops are counted on the true graph up to the
first hop that adds nothing.

## Controller

A GRU cell (hidden 64). Its input at each step:
- question embeddings: mode 8, relation 16, k 8;
- tanh(linear(c(S))) and tanh(linear(c(N))), 32 each; c(N) is omitted in `answer-nonovelty`;
- an embedding of the previous action.

The output is logits over the 8 relations plus STOP. There is no step counter. The budget is 24 hops; reaching it is
a separate outcome, **budget exhausted**.

## Arms

| Arm | Training | Role |
|---|---|---|
| `answer` | REINFORCE. Reward = answer score − 0.01 × hops; answer score is F1, or 1 for an empty answer to an empty truth. Baseline: running mean per family; entropy bonus 0.01. | main |
| `answer-nonovelty` | the same, without the c(N) input | ablation |
| `told` | cross-entropy on oracle action sequences, teacher-forced through the executor | told-script reference |
| `oracle-program` | true relation and true stop | reference for executor errors |
| `stop-rule` | built in: the question's relation k times, or until N is empty | reference |

Trained arms: Adam, lr 10⁻³, 3,000 updates of 64 episodes, stream `[2060, seed]`. No tuning.

## Reads

Per family, evaluated with greedy actions:
- nonempty F1;
- empty rejection;
- exact answer;
- **correct stop**: hops equal to the hops needed on the true graph;
- premature stop, extra hops, budget exhausted;
- wrong relation: any applied relation other than the question's;
- **agrees with rule**: hops equal to `stop-rule`'s on the same executor, with no wrong relation and no budget
  exhaustion. This separates control errors from executor errors.

## Decision rule

Per trained arm, with 4 seeds:

| Verdict | Condition |
|---|---|
| **competent** | mean exact over training families within 0.05 of `oracle-program`, in ≥ 3/4 seeds |
| **extends depth** | mean agreement with the rule over the two depth families ≥ 0.80, in ≥ 3/4 seeds |
| **transfers** | mean agreement with the rule over the five composition families ≥ 0.80, in ≥ 3/4 seeds |

Per-family values are reported beside each verdict.

Expectations recorded before the run:
- `told` will be competent. Teacher forcing never shows it its own mistakes, and its smoke run stopped after one hop
  on `step` and `near`.
- `answer` may not reach competence in 3,000 updates. Policy gradients over 9 actions with long episodes are slow.
- On held-out closures, novelty-based stopping must count up to 17 hops, against at most 3 in training. Counting
  inside the GRU (see the overthinking literature) would fail there; reading c(N) would not.

## Prior work

See [multi-hop processing prior work](multi-hop-processing-prior-work.md), section "Choosing relations and deciding
when to stop".

**Established methods each component corresponds to.**
- **The controller:** a policy over relation hops with a stop action trained by REINFORCE from answer reward, as in
  MINERVA's walker with NO-OP [abstract]. Here the agent walks sets, not single entities.
- **The `stop-rule`:** semi-naive fixed-point evaluation from Datalog [familiar].
- **Learned halting** with a step cost relates to ACT and PonderNet [familiar].

**What prior results predict.**
- [familiar] Policy gradient from answer reward is high-variance and can settle on degenerate programs (Neural
  Symbolic Machines). That predicts `answer` < `told` on training families at this budget.
- [abstract] Iterated networks extrapolate poorly past the iteration counts they were trained on (Bansal et al. 2022).
  A GRU that counts will fail the 9- and 17-hop closures.
- [derived] With a step cost, premature stopping is rewarded wherever the answer is mostly complete. Premature stops
  are therefore reported apart.

**Cheaper alternative included.** The built-in `stop-rule`.

**What this adds.** No new method. It is an internal test of whether this program's set operators, under a learned
controller, can decide hop count from answers alone, and of what the novelty input contributes.

**Relation to the walker** (component-structure rule). The dense dual-route testbed's walker chooses relation hops for
entity proofs. This controller is the set-operator line's counterpart. It is a separate study, not a replacement for
the walker; integrating the two is not attempted.

## Computation

Per episode step:
- controller: O(d · 64 + 64²);
- executor hop: O(d²) + O(n d) for decoding;
- bookkeeping: O(n).

Training: 3,000 × 64 episodes of up to 24 steps (in practice 1–4). Persistent state is the controller (58,113
parameters) plus Adam moments. Evaluation: every start of every family (3,584 queries per arm and seed) under
greedy actions, plus `stop-rule` rollouts for agreement.

Fits: 3 trained arms × 4 seeds = 12, plus 4 reference evaluations. 4 workers, 1 thread each, 3-hour cap. The smoke
run took 0.1–0.23 s per update while another study ran beside it. Runtime JSON is kept separately.

## Scaling

Controller cost is independent of n except through its d-dimensional inputs. Executor cost is O(d² + n d) per hop,
and the number of hops is set by the graph: closure depth, or cycle length for cycles. Long closures (the 17-hop
`step`) are linear in depth. The bookkeeping of A and N is O(n) per hop, the same order as the cleanup.

## Outputs

- `reports/set-controller-v1.json.gz`, `reports/set-controller-v1-summary.json`, `reports/set-controller-v1-runtime.json`.
- Durable records in `runs/set-controller-v1/done/`.
- Smoke: `EV_SMOKE=1`, seed 450, 150 updates and smoke-mode calibration; mechanics only.
