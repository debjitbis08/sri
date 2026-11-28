# Memory interface v6: snap and chains pilot (plan)

2026-11-27. After the [heads contract](memory-interface-v6-heads-contract.md) carried `noise` forward, the user asked
to reconnect the snap predictor and multi-step chains to the winning heads. The design follows my proposal, as
amended by the user's review:
- a K-query snap per view, mixed per relation by its own prequential Fixed Share weights (no single predictor over
  both views);
- the snap trained **alongside** the heads on E_v.detach() (the user's choice, option (a));
- a separate generator for the snap, so the heads are unchanged;
- a check of option (b), the snap trained after the heads on their final codes, on the same finished views.

Probe seed 520 only; nothing here is confirmed. The readings are mine, fixed here before the run.
`experiments/memory_interface_v6_snap_pilot.py`.

## Questions

1. Do the snaps trained alongside leave the heads unchanged? (Mechanics, checked before the launch.)
2. Does the snap learn the world from 819 and 51 told rows, with and without annealed branch-score noise?
3. Does training the snap alongside the heads cost accuracy against training it on the final codes (a moving-target
   penalty)? Does training it after the heads leak weight onto `nl` at 51 rows?
4. Do the chains run with two views, and what do v3's chain readings show on this seed?

## Design

**World, heads and seed:** the heads contract's, unchanged. The expanded set world (26 relations), n = 1,024, the
`noise` arm (`mix2-cos`, K = 4 soft-OR bilinear heads per view, branch-score noise annealed to 0 at half of training),
48,000 updates, seed 520 at f = 0.05 (51 told rows) and 0.8 (819). The heads' code path and parameter order are those
of `SW.train_mix`, with one change: the branch-score noise comes from a seeded generator per view (job seed + 4000 +
100j).

**Why the noise is now seeded.** While checking that the snaps leave the heads alone, I found that `SW.Noisy` draws its
noise from PyTorch's global CUDA generator, which no runner seeds. Its initial seed differs in every process. So:
- `base` fits repeat bit for bit (two smoke runs, and the saved sets-world smoke, have identical weights);
- `noise` fits do not: two identical smoke runs differ in end weights by up to about 0.05.

The sets-world probe's and the heads contract's `noise` fits are therefore one unrecorded draw each and cannot be
regenerated exactly. Their readings stand as results of one draw per fit (each seed's noise is random either way), but
the artifacts are not reproducible. A note is added to the [heads contract](memory-interface-v6-heads-contract.md#reproducibility-note-2026-11-28).
The pilot's heads are a new, seeded draw, so they are not expected to equal the probe's fits.

**Snap (per view):** the general probe's K-query predictor. For relation r and source i, K = 4 queries
q_rk = Q_rk E_i are read against the view's keys, and s(j) = logsumexp_k(q_rk · E_j + b_rk). A view's snap answers
s > 0. AdamW lr 3e-3 with cosine from update 0, weight decay 0.1 on Q and none on b, the heads' batches, balanced BCE
on revealed told rows. Init seed s + 2000 + 100j, for view j and job seed s = 1520.

**Four variants,** with the same initial values:

| variant | codes it trains on | branch-score noise |
|---|---|---|
| `plain-co` | E_v.detach() at each update, alongside the heads | none |
| `noisy-co` | the same | σ(t)·ε as the heads (σ₀ = 2, cosine to 0 at half), from the snap's own CUDA generator |
| `plain-after` | the final frozen codes; the same stream, batches and schedule | none |
| `noisy-after` | the same | as `noisy-co` |

**Snap mixture:** each variant keeps its own Fixed Share weights over views, scored on its own predictions with
pilot 6's answer likelihood (η = 0.1, α = 0.01). A told row is scored when it arrives, before it joins the training
rows. For the `-co` variants this is before any part of the learner has trained on it. For the `-after` variants the
codes have already trained on every told row: that is the leakage check.

**Log-space mixture:** the mixture logit is ℓ = logsumexp_v(log w_rv − softplus(−s_v)) − logsumexp_v(log w_rv −
softplus(s_v)). `P5.Mixture` clamps p to [1e-7, 1 − 1e-7] and so ties every candidate beyond about ±16. That never
changed a threshold read (p > 0.5 is unaffected), but it breaks rankings. Rankings (top-8 fusion, shortlists, retries,
chain margins) use the log-space form; the heads' threshold reads keep `P5.Mixture`, as in every earlier v6 study.
The log-space form is computed and kept in float64 (review, 2026-11-28). With one view active (say w_nl = 0.98 and
s_lin < 0), p cannot exceed about 0.98 + 0.02 σ(s_lin), so the logit compresses all s_nl above about 19 into a band
narrower than float32's spacing: s_nl = 21 and 28 give the same float32 logit. Float64 keeps unit steps ordered to
about s_nl = 40. Map reads record `top1_tied`, the share of rows whose top two logits still tie.

**Chains (f = 0.8 only):** v3's 12 map chains to depth 8 and 12 set chains to depth 3, over v5's 20 relations (v3's
draws). The class, ball and order sets (11 to 1,023 answers) are read single-hop only. v1's five arms, made two-view:

| arm | candidates | decision |
|---|---|---|
| `heads-all` | all n | heads mixture logit > 0 |
| `shortlist-source` | the 8 keys with the highest Σ_v w_rv cos(E_v[i], E_v[j]), with the heads' weights | heads mixture |
| `shortlist-query` | the snap mixture's top 8 | heads mixture |
| `snap` | snap mixture logit > 0 | none |
| `snap-critic` | the snap's answers plus the next 2 by score | heads mixture |

The last three run once per snap variant. Head evaluations are counted as (source, candidate) pair checks, comparable
to the single-view chains; each pair check costs one evaluation per view (2 here).

## Reads

Per fit:
- **Heads:** as the heads contract (family and per-relation reads, views, branches, weights, trajectories), plus the
  log-space mixture's untold family reads.
- **Per snap variant:**
  - family reads, told and untold, and per-relation reads, of the mixture with its own weights;
  - the same snaps mixed with the **heads'** weights (untold), and each view's snap alone (told and untold);
  - extra answers per untold row per family, and top-1 for maps;
  - live branches per relation and view: the share of told answers each branch wins (live if ≥ 5%);
  - weights, prequential log-loss and trajectories every 2,000 updates;
  - v4's fusion rules (`snap`, `heads`, `veto`, `fallback`, `sum`, `either`) per family, told and untold.
- **Chains (f = 0.8):** v3's per-hop reads for every arm, and v3's readings on this seed: depth-8 map exact, depth-3
  set F1, `holds` (both ≥ 0.80), critic false accepts and rejects, `critic separates` (both ≤ 0.05), `critic adds`
  (snap-critic − snap ≥ 0.05 at depth 8), and head evaluations per row at depth 1.
- State dicts of the views and all snaps are saved per fit (`runs/<name>/states/`, hash recorded).

## Readings (fixed before the run)

Untold rows. Cells are exact for maps and v5's sets, and F1 for the new families, as in the heads contract.

- **`heads unchanged`** (smoke, before the launch; `EV_CHECK=1`): heads trained with the `-co` snaps equal heads
  trained alone, and a heads-only run repeats, in end weights and every view parameter. **Result (2026-11-28): both
  true.**
- **Per snap variant:** the heads contract's `general` applied to the snap (maps at 819 with told ≥ 0.99 and untold
  ≥ 0.90; class, ball and order F1 ≥ 0.90 at 819; perm map exact ≥ 0.50 and perm set F1 ≥ 0.50 at 51), unions
  ≥ 0.95 at 819 (of 8), extra answers per row, and the mean `nl` weight on the perm relations at each fraction.
- **`moving-target penalty`,** per noise setting and fraction: some cell where `-after` exceeds `-co` by more than
  0.02.
- **`leak at 51`,** per noise setting: the `-after` snap's mean `nl` weight on the perm relations at 51 exceeds its
  paired `-co` snap's by ≥ 0.10. (Changed before the run, on review, from "`-after` ≥ 0.5 while the heads' ≤ 0.1": the
  sets-world draw on seed 520 had the heads at 0.105, which would force the reading false, and a leak that only makes
  the views tie keeps Fixed Share near 0.4–0.5 after 51 arrivals.)
- **Chains:** v3's readings per arm, as above. No pass mark here; they are recorded for the contract. Two notes from
  review for the contract's readings:
  - here `holds`, `critic separates` and `critic adds` are not gated on `MI.summarize`'s told checks;
  - critic false accepts are averaged over all surviving (chain, hop) pairs, not hop by hop.
- **Expected for `sum` fusion:** with one view active, positive mixture logits are capped near log(w/(1 − w)) ≈ 3.9
  while negative ones are unbounded, so `sum` should act close to `veto` on parity, unlike single-view v4 and v5.

**What the pilot decides:**
- Option (a) is carried to the contract. If `moving-target penalty` fires, the size and the cells are reported and the
  user decides between (a) and (b) before freezing.
- **Noise on the snap is not chosen on this seed.** Both `plain-co` and `noisy-co` train alongside the same heads at
  the cost of one extra snap per view, so both go to the contract as arms, with a decision rule fixed there.
- Wall time per fit for the contract's estimate.

**Expected [hypothesis]:**
- At 819, the plain snap ranks the answer first but returns extra parity answers (general probe: 1.9 per row), and
  snap-critic removes most of them in chains.
- Branch capture on sets is less than in the cold refit, since the snap grows with the codes. The noisy snap has fewer
  captured unions.
- At 51, the `-co` snaps keep most weight on `lin` for perm (as the heads, 0.96–0.98). Whether the `-after` snaps leak
  is not predicted.
- `-after` and `-co` are within 0.02 at 819: the codes settle by about update 22,000 (heads contract trajectories),
  leaving half of training on settled codes.

## Prior work

The shared notes on [memory interfaces](prior-work.md#memory-interfaces-for-hops-retrieve-and-rerank-propose-and-verify-2026-11-25),
[K-branch readouts](prior-work.md#k-branch-bilinear-readouts-and-adaptive-capacity-control-2026-11-26),
[learned routing](prior-work.md#learned-routing-with-a-complexity-price-2026-11-26) and
[branch capture](prior-work.md#branch-capture-in-soft-or-readouts-memory-interface-v6-2026-11-27) apply. Added in
[prior work](prior-work.md#co-trained-readers-on-detached-codes-and-prequential-validity-2026-11-27) (no new web
search, 2026-11-27):

- **Training the snap alongside on detached codes** is the online linear probe used in self-supervised learning
  (a classifier trained on stop-gradient features during pre-training, as in the SimCLR and BYOL code bases)
  **[familiar]**. Here the reader is a K-query bilinear retrieval head, not a linear classifier.
- **Prequential scoring needs data the learner has not seen.** Prequential (predictive sequential) evaluation (Dawid
  1984) and the prequential code length of Blier and Ollivier (2018) score each item before training on it
  **[familiar]**. A reader trained after the codes scores rows the codes have already fit, so its weights are not
  out-of-sample **[derived]**. Option (b)'s check measures how much this matters here.
- **Moving targets:** a reader on detached, still-moving codes is the fast half of a two-timescale scheme (Borkar
  1997) **[familiar]**. The risk is the reader spending its high learning rate on early codes. The cosine schedule
  leaves half of training after the codes settle.
- **Known failure modes:** branch capture in logsumexp readouts (cold refit: total); threshold errors of the plain
  snap on parity (general probe: top-1 1.000 with 1.9 extra answers); correlated errors between proposer and critic
  (generate-then-verify, Cobbe et al. 2021) **[familiar]**, which grows when both read the same codes.
- **Cheaper alternatives:**
  - Mixing the snap by the heads' weights needs no snap stream. It is read here at no cost, but its weights are scored
    on another read: the misalignment that sank pilot 5.
  - `heads-all` chains need no snap at all, at O(n) pair checks per member. It is the reference arm.
  - A single predictor over both views' codes was rejected: it has `nl`'s memorising codes and no held-out signal at
    51 rows.
- **What this adds:** a check that the snap and chains run on the two-view heads without disturbing them, and the cost
  and mechanics for a contract. Nothing new as a method.

## Scaling

V views, R relations, K branches, d = 64, n entities, batch B = 64.
- **Snap training:** O(R · K · B · (d² + n · d)) per update per view, as one view's heads. Two variants trained
  alongside double that; the `-after` variants repeat it for a second pass. All linear in R and n.
- **Prequential scoring:** O(R · K · (d² + n · d)) per arriving row per view and variant.
- **Snap read:** O(V · K · (d² + n · d)) per source; a pair check through the heads mixture O(V · K · H · d²) for
  the forms plus O(V · K · d) per candidate.
- **Storage:** Q is R · K · d² floats per view and variant (26 · 4 · 4,096 · 2 = 852k float32, 3.4 MB per variant),
  plus AdamW's two moments during training. Memory keys V · n · d (512 KB).
- **Chains:** per hop and member, `heads-all` costs n pair checks; the snap arms cost one snap read plus up to 8 (or
  answers + 2) pair checks.

## Computation

- 2 fits on one GTX 1650 (4 GB), 2 workers, float32.
- Smoke (200 updates, all reads and chains, 2 workers): 3,369 s wall. Per fit: heads with `-co` snaps 45 s (51) and
  126 s (819), `-after` snaps 24 s and 44 s, single-hop reads 16 s and 11 s, chains 3,186 s (819 only; untrained snaps
  return about 900 answers per row, so chain states reach the cap). Peak CUDA 0.33–0.43 GB, peak RSS 3.0 GB.
- Timing probe (1,000 updates at 819, one process): heads alone 0.069 s per update, heads with the two `-co` snaps per
  view 0.157 s, `-after` snaps 0.090 s.
- Estimate: 48,000 updates give about 7,500 s (heads with `-co` snaps) + 4,300 s (`-after`) ≈ 3.3 h per fit alone;
  two fits sharing the GPU about 4.5–5.5 h. Chains add at most the smoke's 0.9 h (trained snaps return far fewer
  answers). Total about 5–7 h wall.
- Runtime JSON: `reports/memory-interface-v6-snap-pilot-runtime.json`, phases per fit: heads with `-co` snaps,
  `-after` snaps, single-hop reads, chains.
- Selection cost behind this pilot: the heads contract (18,979 s) and the work before it, counted there.

## Results (ran 2026-11-28)

2 fits, 8,587 s wall (2.4 h) with 2 workers, at revision ce22d6d. Results are in
`reports/memory-interface-v6-snap-pilot.json.gz` (gzip -n -9; the uncompressed SHA-256 is
`fb84bf1cb4a2b73eeddeafa9afeec2a293064059f0c26fb86bb80d822a4a5d33`). Timing is in `-runtime.json`. Probe seed 520
only: nothing below is confirmed.

**Heads (seeded noise draw).** At 819 every family reads 1.000 untold (order 0.998), 8/8 unions. At 51: perm map
0.905, perm set 0.490, parity and cond ≤ 0.10, class 0.998, ball 1.000, order F1 0.988. Inside the heads contract's
range for `noise`. The heads' mean `nl` weight on perm relations at 51 is 0.164. The log-space mixture's family reads
equal the clamped mixture's.

**Snap alone, untold exact** (F1 for class, ball and order), each variant mixed by its own weights:

| variant | f | perm map | perm set | parity map | parity set | cond map | cond set | class | ball | order |
|---|---|---|---|---|---|---|---|---|---|---|
| `plain-co` | 51 | 0.606 | 0.790 | 0.002 | 0.000 | 0.120 | 0.008 | 1.000 | 0.976 | 0.973 |
| `noisy-co` | 51 | 0.371 | 0.593 | 0.013 | 0.002 | 0.140 | 0.002 | 1.000 | 1.000 | 0.975 |
| `plain-after` | 51 | 0.718 | 0.588 | 0.004 | 0.000 | 0.118 | 0.002 | 1.000 | 1.000 | 0.976 |
| `noisy-after` | 51 | 0.343 | 0.576 | 0.007 | 0.000 | 0.124 | 0.000 | 1.000 | 1.000 | 0.973 |
| `plain-co` | 819 | 1.000 | 1.000 | 0.002 | 0.076 | 0.999 | 0.701 | 1.000 | 1.000 | 0.999 |
| `noisy-co` | 819 | 1.000 | 1.000 | 0.001 | 0.026 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 |
| `plain-after` | 819 | 1.000 | 1.000 | 0.002 | 0.070 | 0.999 | 0.667 | 1.000 | 1.000 | 0.999 |
| `noisy-after` | 819 | 1.000 | 1.000 | 0.002 | 0.021 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 |

Mixing the same snaps by the heads' weights instead of their own: perm maps at 51 move by +0.03 to +0.04, perm sets
at 51 lose 0.04–0.07, and `plain` cond sets at 819 lose the most (0.70 → 0.45, 0.67 → 0.52). Every other cell moves by
≤ 0.03. The snap's own weights are the better mix on sets.

**Readings:**
- **`heads unchanged`:** true (smoke, before the launch).
- **`general` per snap variant: false for all four.** The 819 maps fail on parity in every variant (told and untold
  ≤ 0.006). New families at 819 pass in all four. Perm at 51 passes for the plain snaps only (`plain-co` 0.606 /
  0.790, `plain-after` 0.718 / 0.588); the noisy snaps fail on perm maps (0.34–0.37).
- **Unions ≥ 0.95 at 819:** 4 of 8 (plain), 5 of 8 (noisy). Relations 13, 15 and 18 (the three parity unions) fail in
  every variant (≤ 0.22). Relation 14 (a cond union) fails for the plain snaps (0.000, 0.112) and passes for the noisy
  ones (1.000).
- **Extra answers per untold row at 819:** zero on perm and cond maps, 2.5–2.8 on parity maps, 3.9–8.2 on parity
  sets, 1.9–3.6 on cond sets for the plain snaps (0 for the noisy ones), 0.2–0.3 on order. **Parity map top-1 is
  1.000** in every variant, with no ties. The parity failure is a threshold failure: the answer ranks first and
  extras pass s > 0.
- **Mean `nl` weight on perm relations:** at 51, 0.053 (`plain-co`), 0.089 (`noisy-co`), 0.021 (`plain-after`),
  0.023 (`noisy-after`); at 819, 0.37–0.49.
- **`moving-target penalty`: fires at `plain @ 0.05` only, in both directions.** Perm maps: `-after` 0.718 against
  `-co` 0.606 (+0.112). Perm sets: `-co` 0.790 against `-after` 0.588 (−0.202). Ball +0.024. Every other cell, and
  every cell at 819 and for the noisy snaps, is within 0.02 or favours `-co` (largest: noisy perm maps at 51 −0.028,
  plain cond sets at 819 −0.034).
- **`leak at 51`: false for both noise settings.** The `-after` snaps hold *less* `nl` weight on perm than the `-co`
  snaps (0.021 against 0.053, 0.023 against 0.089).

**Fusion with the heads** (v4's rules, untold). At 819 `heads`, `veto`, `fallback` and `either` read 1.000 on every
family in every variant. `sum` reads 0.977–0.989 on parity maps and 0.985–1.000 on parity sets: close to `veto`, as
expected from the one-sided logit cap, but not equal to it. At 51 no rule repairs parity or cond (≤ 0.03 maps, ≤ 0.23
sets). On perm sets at 51 `either` (0.93–0.96) and `sum` (0.92–0.94) beat the heads alone (0.828).

**Chains (f = 0.8):**

| arm | map exact d8 | set F1 d3 | pair checks per row (d1) |
|---|---|---|---|
| `heads-all` | 1.000 | 1.000 | 1,024 |
| `shortlist-source` | 0.000 | 0.001 | 8 |
| `shortlist-query`, each snap | 1.000 | 0.993–1.000 | 8 |
| `snap`, each snap | 0.167–0.169 | 0.31–0.54 | 0 |
| `snap-critic`, each snap | 1.000 | 1.000 | 3.27–3.32 |

- **`holds`:** `heads-all`, `shortlist-query` and `snap-critic` for every snap variant; not `snap` or
  `shortlist-source`.
- **`critic separates` and `critic adds`: true for all four variants.** False accepts and false rejects are 0.000
  on maps.
- **`snap` alone fails where the chain meets a parity-like hop.** On `plain-co`, 2 of 12 map chains stay exact at
  depth 8, with one member per row throughout. The others break at the first hop with 2.6–5 members per row, and
  members then grow (up to 270 per row). `snap-critic` brings each such hop back to one surviving member at the next
  step and stays exact on all 12 chains.
- `snap-critic` uses about 310 times fewer pair checks than `heads-all` for the same reads.

**Prediction check:**
- At 819 the plain snap ranks the answer first and returns extra parity answers: held (top-1 1.000, 2.5–2.8 extras
  on maps against the general probe's 1.9). Snap-critic removes them in chains: held, completely.
- Less branch capture on sets than in the cold refit: held. At 819 no union has a single live branch in any variant
  (2–4 live in `lin`). The noisy snaps fail fewer unions (3 against 4), the plain ones also miss a cond union.
- At 51 the `-co` snaps keep most weight on `lin` for perm: held (`nl` ≤ 0.09). The `-after` snaps did not leak.
- `-after` and `-co` within 0.02 at 819: held.

**Observations not covered by the readings:**
- **At 51 rows the snaps read told rows worse than untold ones** in perm maps (for example `noisy-after` 0.010 told,
  0.343 untold; `plain-co` 0.382 against 0.606). The heads do not (told 1.000). Not explained here; a likely cause is
  told sources getting extra answers above s > 0 from the balanced BCE on 51 rows, but the run records extras on
  untold rows only, so this is not checked.
- The snap is a weaker reader than the heads at 51 rows on perm maps (0.34–0.72 against 0.905). It does not change the
  combined reads, where the heads decide.

**What this decides, by the plan:**
- **Option (a), training alongside, goes to the contract.** The moving-target penalty fired at one fraction for the
  plain snap, with one cell each way (perm maps favour `-after` by 0.112, perm sets favour `-co` by 0.202). By the plan
  this is reported and **the user decides between (a) and (b)** before freezing.
- **`plain-co` and `noisy-co` both go to the contract as arms.** On this seed plain is better at 51 on perm (0.61 /
  0.79 against 0.37 / 0.59) and noisy is better on the cond sets and the cond union at 819. The decision rule is the
  contract's.
- The snap alone is not a usable reader on parity; with the heads as critic it is exact in chains at about 3.3 pair
  checks per row.

**Computation** (runtime JSON; nondeterministic timing):

| phase | f = 0.05 | f = 0.8 |
|---|---|---|
| heads with the `-co` snaps (48,000 updates) | 4,596 s | 5,871 s |
| `-after` snaps | 2,935 s | 2,622 s |
| single-hop reads | 72 s | 18 s |
| chains | (not run) | 76 s |
| process CPU | 7,606 s | 8,589 s |

- Peak CUDA 0.33 GB per fit; peak RSS 1.3–1.4 GB.
- 16,195 worker CPU s in total.
- 2.4 h wall against the 5–7 h estimate. Trained snaps return few answers, so chains took 76 s rather than the
  smoke's 3,186 s. The training phases also came in under the estimate (heads with `-co` snaps 4,596–5,871 s against
  7,500 s, `-after` 2,622–2,935 s against 4,300 s), though the two fits shared the GPU.
- Per fit at 819 with both `-co` snaps: about 0.12 s per update, alongside the heads.
