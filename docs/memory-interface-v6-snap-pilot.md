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
