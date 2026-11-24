# Set hierarchy v1: results

Ran 2026-11-24 under the [frozen contract](set-hierarchy-v1.md) (contract and runner at c7347ec; clean tree). Seeds
512–515, 8 fits. Reports: `reports/set-hierarchy-v1.json`, `-summary.json`, `-runtime.json`.

**Outcome: no. The coarse level does not help, in either space. Only discrete cleanup between hops keeps long chains.**
Both level-1 arms fit, so the readings can be read. `flat holds`, `hierarchy helps`, `own space matters`,
`reaches cleanup` and `macro generalizes` fail for both. `macro fits` holds for `mlp` (3 of 4 seeds; seed 515's own
space collapsed, retrieval 0.04) and not for `lin` (0.86–0.95).

Against my prediction, flat latent rollout fails even where every single hop is exact.

## Chains (F1, seed means; seen pairs; unseen in the last column)

| Level 1 | Mode | d2 | d4 | d6 | d8 | d8 unseen |
|---|---|---|---|---|---|---|
| `mlp` (maps 1.00) | `flat` | 0.44 | 0.04 | 0.04 | 0.04 | 0.04 |
| | `flat-cleanup` | **0.98** | **0.96** | **0.93** | **0.91** | **0.92** |
| | `macro-shared` | 0.25 | 0.02 | 0.01 | 0.01 | 0.02 |
| | `macro-own` | 0.19 | 0.02 | 0.01 | 0.02 | 0.02 |
| `lin` (maps 0.90) | `flat` | 0.71 | 0.12 | 0.01 | 0.00 | 0.00 |
| | `flat-cleanup` | **0.82** | **0.67** | **0.56** | **0.47** | **0.47** |
| | `macro-shared` | 0.33 | 0.03 | 0.01 | 0.02 | 0.02 |
| | `macro-own` | 0.12 | 0.02 | 0.02 | 0.02 | 0.02 |

Retrieval agrees in ordering (for example `mlp` d8: cleanup 0.94, flat 0.02, macro 0.02; chance 1/48).

## What happened

1. **A latent prediction is not a valid input.** With `mlp` every map is fitted exactly (training F1 1.00), and the
   intermediate of every chain is a single entity, so the set-jepa v1 explanation (set-valued inputs) does not
   apply. Yet two latent hops give 0.44, and four give 0.04. The first hop's prediction is close enough to be decoded
   (cleanup gives 0.98) but not close enough to be used: it lies off the set of embeddings the predictor was trained
   on, and the predictor does not tolerate that. **[derived]** Being decodable and being on the input distribution
   are different conditions. Only the first is trained here.
2. **Cleanup is the whole repair.** Decoding to a set and re-embedding after each hop keeps `mlp` chains at 0.91 at
   depth 8, on held-out pairs as well. `lin` degrades with its per-hop accuracy (0.90 per map hop; 0.47 at depth 8).
3. **The coarse level inherits the problem one level up.** On seen pairs a single macro step from a singleton
   lands near the right target (retrieval 0.72–0.95 for `macro-own`, `mlp`), but its prediction decodes badly
   (F1 0.19–0.29): it is again off the distribution the second probe was fitted on. Two macro steps are at chance.
   Its own space makes no difference (gain −0.02 to 0.02).
4. **No generalization to unseen pairs.** One macro step on a held-out pair is at chance (retrieval 0.02–0.03). The
   macro predictor memorized its 108 pairs and did not learn to compose relation codes.
5. **Self-generated targets were good for `mlp`** (exact 0.97–1.00 against the true composition). They were not for
   `lin` (0.61–0.82), so `lin`'s coarse level learned from a weaker teacher.

## Reading for the program

**[read]** On this fixture the obstacle to long chains is not the horizon. It is that the predictor's outputs are not
valid inputs to the predictor. A hierarchy adds levels that each have the same defect, so it does not help. A coarse
level that predicts whole jumps would need its macro predictor to compose relation codes. Here it memorized pairs
instead.

**[hypothesis]** What works is a projection back onto the set of valid embeddings after each step. Here that is a
discrete decode and re-embed. Two learned alternatives within the user's preference for staying abstract:
- a learned cleanup or attractor (an autoassociative map trained on f(S)) that returns a prediction to the
  embedding manifold without decoding;
- training the predictor to accept its own outputs. Train-short-test-long allows one- and two-step training, which
  is exactly where the failure is: two hops.

The latent-planning world models in the JEPA notes need fresh observations at each MPC step. That suggests the same
thing: their rollouts also do not stay usable for long without grounding.

**Limits.** One fixture (feature-structured permutations, n = 48, d = 32); stride two only; MLP macro predictor; no
multi-step training of level 1; seed 515's coarse space collapsed despite the VICReg terms.

## Computation

850 s wall with 6 workers; 3,915 worker CPU seconds (level 1 181, level 2 3,730, reads 4); 32,000 level-1 and 64,000
level-2 updates; largest worker peak RSS 326 MiB. Level 2 dominates: it trains two MLPs on 5,184 rows each. Per chain
of depth L, `flat` uses L predictor calls, `flat-cleanup` L calls plus L − 1 probe calls and re-embeddings, `macro-*`
L/2 calls. Before freezing: 100 CPU seconds (probe and smoke).
