# Hop controller v1 (results)

2026-11-10. Results for the [contract](set-controller-v1.md); runner `experiments/set_controller.py` at ae4fd2d.
Reports:
- `reports/set-controller-v1.json.gz`;
- `reports/set-controller-v1-summary.json`;
- `reports/set-controller-v1-runtime.json`.

The run covered 4 seeds, 3 trained arms and 2 references, 16 tasks in all. Every task completed.

## Headline

**No learned controller stops by novelty.**
- The told-script reference is **competent** on the training families.
- The answer-reward arms are **not competent**.
- **No arm extends depth or transfers.**
- On closures over relations trained only in `repeat` mode, every learned arm stops after one or two hops. Those
  closures need 2–17. The built-in "stop when nothing new" rule gets them exactly right on the same executor.
- Removing the novelty input changes nothing measurable: the controllers were not using it.

The executor is not the limit. Calibrated hard re-encoding at d = 384 runs the 17-hop `step` closure and the 9-hop
`near` closure with exact answers under both the true program and the stop rule.

## Verdicts

| Arm | competent (exact − oracle, per seed) | extends depth (agreement on depth families, per seed) | transfers (agreement on composition families, per seed) |
|---|---|---|---|
| `told` | **yes**: 0, 0, 0, 0 | no: 0.98, 1.00, 0.49, 0.55 | no: 0.03, 0.14, 0.11, 0.02 |
| `answer` | no: −0.10, −0.11, −0.06, −0.01 | no: 0.00, 0.13, 0.00, 0.00 | no: 0.00, 0.00, 0.25, 0.03 |
| `answer-nonovelty` | no: −0.06, −0.14, −0.06, −0.06 | no: 0.00 in every seed | no: 0.09, 0.04, 0.10, 0.08 |

The thresholds were 0.05 for competence and 0.80 in at least 3 of 4 seeds for depth and transfer.

## Held-out closures

Means over 4 seeds. Hops are the mean number applied; each exact cell is the arm's exact answer rate.

| Family (hops needed) | stop-rule hops / exact | told hops / exact | answer hops / exact | nonovelty hops / exact |
|---|---|---|---|---|
| `closure/child` from level 3 (4) | 3.98 / 0.98 | 3.74 / 0.96 | 2.02 / 0.02 | 2.00 / 0.00 |
| `closure/parent` from level 0 (4) | 4.00 / 1.00 | 3.34 / 0.75 | 2.14 / 0.11 | 2.03 / 0.03 |
| `closure/step` (17) | 17.0 / 1.00 | 1.00 / 0.00 | 2.00 / 0.00 | 2.00 / 0.00 |
| `closure/near` (9) | 9.0 / 1.00 | 1.07 / 0.00 | 1.75 / 0.00 | 1.74 / 0.00 |
| `closure/flip` (2–3) | 2.88 / 1.00 | 1.00 / 0.13 | 0.75 / 0.28 | 0.25 / 0.03 |
| `closure/owns` (1–2) | 1.85 / 0.73 | 1.34 / 0.91 | 8.13 / 0.50 | 1.65 / 0.86 |
| `closure/made-in` (2) | 2.00 / 1.00 | 1.07 / 1.00 | 1.56 / 0.79 | 1.55 / 0.97 |

**1. Depth.** `told` extends one level deeper in two seeds: 0.98 and 1.00 agreement with the rule. In the other two
it reaches 0.49 and 0.55. In seed 452 it stops after about 1.4 of the 4 hops on every `closure/parent` question from
level 0. In seed 453 it agrees with the rule on only 11% of `closure/child` questions from level 3. The answer-reward arms stop at about two hops on every
deeper closure.

**2. Composition.** Every learned arm treats closure over a new relation as about one hop.
- That includes `told`, which runs closures perfectly on its two training relations.
- What the controllers learned is when closure stops for `child` and `parent`, not a general test of nothing new.
- This was the expected failure for counting inside the GRU, but it is stronger: there is no counting past the
  first hop at all.
- The `told` smoke run had already shown it on `step` and `near`.

**3. Novelty input.** No contribution was detected.
- Neither answer arm reads novelty for stopping.
- Without the novelty input, the arm is *better* on `owns` and `made-in` closures (exact 0.86 and 0.97, against
  0.50 and 0.79).
- The difference comes from single seeds in `answer`: one loops on `owns` until the budget runs out (25% budget
  exhaustion), and one maps `made-in` differently. It is not a novelty effect.

## Why the answer-reward controller fails in-distribution

Every one of its departures from the rule is rewarded or nearly free under the contract's reward (answer score minus
0.01 per hop):

- **The last closure hop earns nothing.**
  - The rule's final hop only confirms that nothing new is reached, so it never changes the answer.
  - Stopping one hop early on training closures gives the same exact answer (0.98 and 1.00) with one hop less cost.
  - Premature stops are therefore 0.55 on `closure/child` and 0.18 on `closure/parent`.
  - The agreement read counts these as disagreements, by design.
- **`flip` is its own inverse.** On `repeat/flip/2`, stopping at zero hops returns the start, which is the exact
  answer. All four seeds learned this: 0 hops, exact 1.00.
- **Operators alias outside their domain.** Each relation was trained only on its own domain, so off-domain a
  relation's operator often reproduces another relation's in-domain result. One-hop exactness when relation a is
  applied to relation q's domain, d = 384 (post hoc, `experiments/set_controller_alias_posthoc.py`, under a
  minute):

  | q (domain) | aliases with exact ≥ 0.95 |
  |---|---|
  | `made-in` | `owns` (seeds 450, 453); `parent` (450: 0.96, 451); `child` (452) |
  | `step` | `parent` (450) |
  | `child` | `made-in`, `step` (452) |
  | `flip` | `likes` (450, 452); `owns` (453) |
  | `near` | `owns` (452); `parent` (453) |

  The answer arm uses these aliases: wrong-relation rates are 0.77 on `repeat/made-in/1` and 0.36 on
  `repeat/child/1`, with exact answers of 0.99 and 0.98. Aliases are invisible to the answer reward, so they are not
  errors under it. They do make the agreement read stricter than the answer.
- **Seed-level collapses on single families.** These produce most of the competence shortfall:

  | Family | answer exact | Cause |
  |---|---|---|
  | `repeat/flip/1` | 0.56 | 0 hops in two seeds |
  | `repeat/near/2` | 0.75 | 0 hops in one seed |
  | `repeat/owns/1` | 0.73 | one seed applies an extra hop |

  The per-family running baseline did not prevent these local optima within 3,000 updates.

These are the degenerate programs the prior-work section predicted for policy gradient from answer reward (Neural
Symbolic Machines). Two of the shortcuts, the skipped confirming hop and the self-inverse, are correct under the
answer reward; the contract's reward does not ask for the rule's behaviour.

## References

- **`oracle-program`, true actions and true stop.** Exact on every test family except `owns` closure (0.73).
- **`stop-rule`.** Agrees with itself by construction, and is exact on 6 of 7 test families.
- **`owns` closure is an executor case.** `owns` maps people to products. The second `owns` hop is applied off
  domain, and that hop's output is not always empty. So the rule sometimes continues (27% extra hops) and the oracle
  answer, which stops at the true depth, includes spurious members in some seeds (exact 0.47 in seeds 450 and 453,
  0.98–1.00 in the others).

## Expectations recorded before the run

| Expectation | Outcome |
|---|---|
| `told` competent; stops after one hop on `step` and `near` | Both held. |
| `answer` may not reach competence in 3,000 updates | It did not, by 0.01–0.11. |
| Counting inside the GRU would fail at 9 and 17 hops; reading c(N) would not | No arm counted or read c(N). All stop at 1–2 hops. |

## A reading (not tested)

In training, the stop is predictable from cues simpler than novelty:
- the question's k;
- the question's relation;
- the start's tree level, which is readable from c(S).

Novelty is available but unnecessary, so neither supervision nor reward selects for it. For a learned stop to be a
novelty test, training would have to decorrelate depth from those cues. Ways to do that, none tried here:
- closures over several relations with varied depths;
- graphs whose depth is not readable from the start code;
- a stop target defined by the state, not by the depth.

A reward that values the confirming hop would also be needed for the answer arm, because the answer alone never pays
for it. Any of these is a new contract.

## Computation

**Run.**
- 16 tasks: 12 fits and 4 reference evaluations.
- 3,170 s CPU and 3,172 s wall on one worker with one thread. It ran beside the processor study's five workers.
- Peak RSS 0.54 GB.

**Fits.**

| Arm | Mean wall | Per update (64 episodes) |
|---|---|---|
| `answer` | 251 s | 79 ms |
| `answer-nonovelty` | 226 s | 71 ms |
| `told` | 293 s | 93 ms |

Evaluation took 10–12 s per fit, and loading plus calibration about 1 s.

**Size.**
- Parameters: 58,113, or 39,649 without the novelty input.
- Adam moments: twice the parameter bytes, 0.3–0.5 MB.
- Training: 192,000 episodes per fit.
- Reference evaluations: 23 s per seed.

**Scaling.** As in the contract. The 17-hop `step` closure cost 17 executor hops, O(d² + n d) each, under the rule.
Controller cost per step is independent of n.

## What this settles

With this design, the hop count is not learned as a stopping test.
- Told action sequences give a controller that replays the training closures.
- Answer reward gives one that exploits the reward's indifference to the confirming hop and to operator aliases.
- Neither generalizes to closures of new relations, where the executor itself is exact out to 17 hops.

Next step is the user's.
