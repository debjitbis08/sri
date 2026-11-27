# Memory interface v6: expanded set world probe (plan)

2026-11-27. The user chose the reviewer's plan: build a richer set world first (option 4), then test annealed
branch-score noise (option 3) against baseline `kb4`, with unit-norm caps as a comparison foil. Constants and
readings are mine. `experiments/memory_interface_v6_sets_world.py`; probe seed 520, heads only.

## Why

The [readout refit](memory-interface-v6-readout-refit.md) and checkpoint reads located the parity-set failures in
the K = 4 logsumexp readout. One branch captures both maps of a two-map union and memorises the told rows. Two kinds
of fix are open:
- **Readouts with a built-in form:**
  - Noisy-OR pointers: each branch has at most one target, which matches how the world builds its sets.
  - Unit-norm caps: each branch is a region of fixed size per relation.
- **Training fixes that leave the readout general:** annealed noise on branch scores, so losing branches are not
  starved early on.

v5's world cannot tell these apart. Every set in it is a union of two maps with two answers, so a readout that only
matches the generator would pass. Checked on the checkpoints, the reviewer's decay account does not hold: squared L2
on the effective operators costs the same whether two maps share a branch or are split. That leaves the training
dynamics as the likely cause of capture.

Two of the reviewer's points were adopted without being tested:
- **Branch dropout is left out.** In an OR readout, dropping the branch that covers T₁ on a row trains the others to
  cover it too, which pushes towards capture.
- **Load balancing is left out.** It would force one-branch relations (maps, half-spaces, orderings) to spread over
  all branches.

## World

v5's world unchanged (12 maps, 8 two-map unions; same relations, told masks and seeds), plus 6 set relations drawn
from a separate generator. The added relations use answer-set sizes of 512, 11, 56 and 0–1,023.

| family | relation | answers of source i | size |
|---|---|---|---|
| `class` | lin | j with z_j[c] = s·z_i[c′] | 512 |
| `class` | par | j with z_j[a]·z_j[b] = s·z_i[c′] | 512 |
| `ball` | r1 | j within Hamming distance 1 of T(z_i), T a signed permutation | 11 |
| `ball` | r2 | within distance 2 | 56 |
| `order` | bin | j with f(z_j) > f(z_i), f the binary value of the bits in a seeded order | 0–1,023 (mean 511.5) |
| `order` | gauss | j with w·z_j > w·z_i, w Gaussian | 0–1,023 |

**Why these relations:**
- `class` is a half-space or equivalence class, with one branch per relation enough in principle.
- `ball` is a structured neighbourhood with more than K answers that one branch can still represent.
- `order` has a size that varies with the source, which constant-radius caps should not represent.
- Following the reviewer's caution, there are no unions of more than 4 independent maps: at K = 4 those would test
  K, not the readout.

## Arms

All arms use stage B's `mix2-cos`: views `lin` and `nl`, prequential Fixed Share mixture, cosine from update 0,
told rows streamed over the first half. Each arm applies its readout in both views.

| arm | readout |
|---|---|
| `base` | `kb4` as is |
| `noise` | `kb4`, plus Gaussian noise σ(t)·ε on each branch score before the logsumexp, in training forwards only. One draw per relation, branch and source row, shared over candidates, so it shifts whole branches per row. σ(t) = 2.0 × a cosine from 1 to 0 over the first half of training, then 0 |
| `caps` | gated unit-norm queries: s_rk = γ_rk σ(u_rk·E_i + c_rk) normalize(M_rk E_i)·E_j + b_rk; γ starts at 10, gate bias at 2. **Comparison foil** |

Prequential scoring and every read are noise-free. f = 0.05 (51 told rows) and 0.8 (819): 6 fits. Checkpoint
reads every 2,000 updates per view.

## Readings (fixed before the run)

Untold rows. Maps and v5's sets are read by exact; the new set families by F1 (exact is also reported). Per arm:
- **`unions ≥ 0.95 at 819`:** how many of v5's 8 two-map unions reach exact ≥ 0.95.
- **`old general`:** v5's maps at 819 (told ≥ 0.99, untold ≥ 0.90 for perm, parity and cond), and perm at 51 (map
  exact ≥ 0.50, set F1 ≥ 0.50).
- **`new families learned at 819`:** F1 ≥ 0.90 per family.

Comparisons:
- **`noise repairs unions`:** `noise` has more unions ≥ 0.95 than `base`, or both have all 8.
- **`noise costs nothing`:** every family/kind cell at both fractions ≥ `base` − 0.02.
- **`caps fail on orderings`:** `caps` order F1 < `base`'s − 0.10 at 819.
- **`caps hold constant-size sets`:** `caps` class and ball F1 ≥ `base`'s − 0.02 at 819.

Diagnostics with no pass mark:
- live branches per relation and view (code norm > 5; for `caps`, γ × mean gate > 1);
- the mixture's weights and the per-view, per-relation reads;
- the trajectory of each view's reads.

**Interpretation, fixed now:**
- `noise` repairs the unions at no cost and `caps` fail on orderings: noise is the general fix to carry forward, and
  caps are a generator-shaped prior.
- `noise` does not repair the unions: capture is not (only) early starvation. Look at the branch logs before
  choosing anything else.
- `base` gets all 8 unions: the capture did not recur in this world, and the comparison of the fixes rests on the
  new families and the 51-row cells.
- New families that no arm learns are limits of this model or of the told rows, not of the readouts. They are
  reported.

**Expected [hypothesis]:**
- `base` captures at least one union at 819 (seed 520 did before, on relation 13).
- `noise` repairs it.
- `class/lin` and `ball` are learned by `lin` at 819. `class/par` goes to `nl`.
- `order` is the hardest. A bilinear readout needs a constant component in the codes to compare f(z_j) with
  f(z_i), so `base` may learn it only partly. `caps` cannot represent sizes that vary with the source, and fall
  further.

Seed 520 is the probe seed, and these constants are mine. A pass needs a frozen contract on 546–547 plus new seeds.

## Prior work

- **Noise on routing scores** is noisy top-k gating (Shazeer et al. 2017), used there to spread load over experts
  **[familiar]**. Annealed noise or temperature to split mixture components is deterministic annealing (Rose 1998):
  components split as the temperature falls **[familiar]**.
- **Set-valued and ranking relations:**
  - Multi-label prediction separates ranking from thresholding (Fan and Lin 2007) **[familiar]**.
  - Orderings are the pairwise-comparison problem of learning to rank (RankNet, Burges et al. 2005) **[familiar]**.
    A bilinear score with a per-source offset is the standard comparator form.
- **Cosine scoring with a learned scale** is CosFace-style (Wang et al. 2018) **[familiar]**. Fixed-radius caps are
  its multi-answer reading.
- **Known failure modes:** the noise may delay convergence; σ = 2 may be too small against grown scores (around 10
  by mid-training) to unstick a captured relation; and the caps' fixed radius excludes sizes that vary with the
  source.
- **Cheaper alternatives:** none for testing generality. The world additions cost nothing to build.

## Scaling

- The world adds 6 relations (26 in all), and training cost grows linearly in R.
- Noise costs O(R · K · S) per update. Caps add O(R · K · S · D) for normalisation and gates.
- Readout costs are otherwise those of `kb4`.

## Computation

- 6 fits on 4 workers (6 do not fit in the GTX 1650's 4 GB next to process overhead: smoke peak 0.32–0.49 GB per fit plus about 0.25 GB per process), 48,000 updates each, batch 64, d = 64, H = 64, K = 4, float32 on a GTX 1650.
- Estimate: stage B's mix fits took 2,700–3,000 s at 4 workers. 30% more relations and two waves of 4 suggest about
  100–120 min wall.
- Runtime JSON: `reports/memory-interface-v6-sets-world-runtime.json`.

## Results (ran 2026-11-27)

6 fits, 5,801 s wall with 4 workers (`reports/memory-interface-v6-sets-world.json` and `-runtime.json`). Train wall
per fit: `base` and `noise` 3,337 s at 51 and 4,154 s at 819; `caps` 2,242 s and 2,440 s. 19,746 worker CPU s;
peak CUDA 0.32 GB per fit. Seed 520, untold, mixture read.

Untold exact; F1 in brackets where the readings use it:

| arm | f | perm map | perm set | parity map | parity set | cond map | cond set | class | ball | order |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 51 | 0.871 | 0.888 (0.950) | 0.013 | 0.000 | 0.099 | 0.000 | 0.990 (1.000) | 1.000 (1.000) | 0.022 (0.986) |
| `noise` | 51 | 0.965 | **0.715 (0.854)** | 0.010 | 0.000 | 0.082 | 0.000 | 0.993 (1.000) | 1.000 (1.000) | 0.054 (0.987) |
| `caps` | 51 | **0.994** | 0.959 (0.974) | 0.020 | 0.000 | 0.420 | 0.000 | 0.990 (1.000) | 1.000 (1.000) | 0.073 (0.993) |
| `base` | 819 | 1.000 | 1.000 | 1.000 | 0.956 (0.985) | 1.000 | 0.993 | 1.000 | 1.000 | 0.973 (1.000) |
| `noise` | 819 | 1.000 | 1.000 | 1.000 | **1.000** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 (1.000) |
| `caps` | 819 | 1.000 | 1.000 | 0.996 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.978 (1.000) |

**Readings:**

| reading | `base` | `noise` | `caps` |
|---|---|---|---|
| unions ≥ 0.95 at 819 (of 8) | 7 | 8 | 8 |
| `old general` | yes | yes | yes |
| new families learned at 819 (F1 ≥ 0.90) | all three | all three | all three |

- **`noise repairs unions`: yes.** `base` misses relation 15, a parity union, at 0.873. `noise` and `caps` read
  1.000 on it.
- **`noise costs nothing`: no.** One cell fails: perm sets at 51 (0.715 against 0.888). The miss is relation 17,
  0.449 against 0.810. `noise` does not fit relation 17's told rows either (0.902 against 1.000), so the noise
  still interferes at 51 rows. Every other cell is within 0.02, at both fractions.
- **`caps fail on orderings`: no.** Order F1 is 1.000 at 819, and exact is 0.978 against `base`'s 0.973.
- **`caps hold constant-size sets`: yes** (class and ball 1.000).

**Diagnostics:**
- **`base`'s miss on relation 15 is not single-branch capture.** It sits in the `nl` view (mixture weight 0.96),
  which fits the told rows (0.994) but reads 0.873 untold, with 4 live branches (code norms 13.8–16.0). Under
  `noise` the same view uses 3 live branches (16.3 / 1.3 / 16.1 / 18.0) and reads 1.000. So here memorisation is
  spread across branches, not concentrated in one.
- **The new families:**
  - Class and ball relations are exact at 51 rows in every arm.
  - Orderings at 51 have F1 0.99 but exact 0.02–0.07. With sets of about 512 answers, the cut is placed nearly
    right on each row but not exactly. F1 overstates how well orderings are learned at 51.
  - At 819, orderings are carried by `nl` (argmax), though the weights are near ties (0.51–0.54).
- **`lin` learns `class/par` exactly.** The relation j : z_j[a]·z_j[b] = s·z_i[c′] is not linear in z_j, but
  `lin` reads it exact at 51 and holds most of the weight on it in `caps` and `noise`. This contradicts the
  expectation that `class/par` goes to `nl`, and is unexplained.
- `caps` has the best 51-row reads (perm maps 0.994, sets 0.959, cond maps 0.420), and its fits are about 40% faster.

**Interpretation (by the rules fixed before the run):**
- `noise` repaired the union, but it is not free at 51. The fixed reading "noise repairs the unions at no cost
  and caps fail on orderings" does not apply: both halves miss.
- What the run shows instead:
  - **`caps` did not show the weakness built in to expose it.** On this world and seed, the generator-shaped prior
    passes every reading and has the best 51-row cells.
  - The ordering test did not separate the arms. In this world the threshold for an ordering varies with the
    source, but it can be absorbed into a per-source score offset: the gate σ(u·E_i + c) and the bias. So caps
    can represent varying sizes after all. This is a design gap in the test. A test that defeats caps would need
    sets whose answers lie in more than one region at once.
- **Capture recurred once in `base` (relation 15), so the fixes are compared on one failing relation.** This is
  thin evidence.

**Prediction check:**
- `base` capturing a union: held, though on relation 15 rather than 13, and spread over branches rather than in a
  single one.
- `noise` repairing it: held.
- `class/par` on `nl`: wrong (both views learn it).
- `order` hardest: held at 51 by exact, not at 819.
- `caps` falling on orderings: wrong.

Seed 520 is the probe seed, so nothing here is confirmed. Selection cost of this line so far (wall): stage A 3,968 s, stage B 3,004 s, the parity-set
diagnostic 1,599 s, the refit's second launch 3,095 s (the first launch's wall is not recorded) and this probe
5,801 s.

Next step is the user's. The options:
1. **Freeze a contract** on seeds 546–547 plus new seeds, with `base`, `noise` and `caps`. The aim is to see
   whether capture recurs often enough to compare the fixes, and whether `noise`'s 51-row cost is seed noise.
2. **Change the noise schedule first:** smaller σ, or a shorter anneal at small told counts. The 51-row cost
   points to the noise outlasting the fit of the told rows.
3. **Fix the test of caps:** add a family whose sets cannot be represented as one cap per branch, for example
   sets in two disjoint regions or XOR-shaped sets, so that caps' built-in form is actually tested.
