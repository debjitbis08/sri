# Memory interface v6: interface and chains contract (frozen)

2026-11-28. After the [snap and chains pilot](memory-interface-v6-snap-pilot.md), the user chose option (a): the
snaps are trained alongside the heads on E_v.detach(), and `-after` is dropped. The user's reasons:
- `-co`'s prequential weights are out-of-sample by construction;
- read through the heads, `-co` matches `-after` within 0.005 on 51-row perm maps (fallback 0.933 against 0.938) and
  beats it on perm sets (fallback 0.615 against 0.539), and it saves about 45 minutes per fit.

The seeds, arms, budget, the three primary readings and the decision rule's outline are the user's. I fixed the
numeric details marked *(mine)* below. Everything here was fixed before the run.
`experiments/memory_interface_v6_interface_contract.py`.

## Question

Does the combined interface (seeded `noise` heads plus a K-query snap trained alongside, read through the heads)
hold on fresh seeds? Which snap arm, `plain-co` or `noisy-co`, goes forward? The reads that count are those of
the combined interface. The snap alone is a diagnostic.

## Frozen design

- **World and heads:** the pilot's, unchanged. The expanded set world (26 relations), n = 1,024, the `noise` heads
  (`mix2-cos`, K = 4 soft-OR bilinear heads per view, branch-score noise annealed to 0 at half of training) with
  noise from seeded per-view generators, 48,000 updates.
- **Arms:** `plain-co` and `noisy-co`, as in the pilot. Both are trained in the same fit alongside the same heads. The
  pilot showed the snaps leave the heads bit-for-bit unchanged.
- **Seeds:** 551–555, fresh. Seeds 543–545 were used in [v6](memory-interface-v6.md), 546–550 in the
  [heads contract](memory-interface-v6-heads-contract.md); nothing has read 551–555.
- **Fractions:** f = 0.05 (51 told rows) and 0.8 (819). 10 fits.
- **Chains:** at f = 0.8 only, as in the pilot (v3's 12 map chains to depth 8 and 12 set chains to depth 3, v1's five
  arms made two-view). The optional perm-only chains at 51 rows are not included.
- **Runner:** imports the pilot's learners, mixtures, fusion rules and chains unchanged. Two changes: seeds per job,
  and snap extras also recorded on told rows (to check the pilot's told-below-untold observation).
- **Fit seeds:** for a fit seed s, world seed·10 + n. With s′ = s + 1000:

  | draw | seed |
  |---|---|
  | views | s′ + 100j |
  | batches | s′ + 7 |
  | snap init | s′ + 2000 + 100j |
  | snap noise | s′ + 3000 + 100j |
  | heads noise | s′ + 4000 + 100j |

  Every generator is seeded, so the fits repeat bit for bit. This also gives a reproducible 5-seed replication of
  the `noise` heads, closing the heads contract's
  [reproducibility note](memory-interface-v6-heads-contract.md#reproducibility-note-2026-11-28).

## Readings (fixed before the run)

Untold rows. Cells are exact for maps and v5's sets, and F1 for class, ball and order, as in the heads contract.

1. **`heads replicate`:** the heads contract's `general` (maps at 819 with told ≥ 0.99 and untold ≥ 0.90; class,
   ball and order F1 ≥ 0.90 at 819; perm map exact ≥ 0.50 and perm set F1 ≥ 0.50 at 51) on ≥ 4 of 5 seeds.
2. **`chains pass`,** per arm and seed, for `snap-critic` at f = 0.8. All of the following must hold:
   - `holds`: map exact at depth 8 ≥ 0.80 and set F1 at depth 3 ≥ 0.80;
   - `critic separates`: critic false accepts and false rejects ≤ 0.05 (averaged over all surviving hops, as the
     pilot computed it);
   - `critic adds`: snap-critic exceeds snap alone by ≥ 0.05 on depth-8 map exact;
   - within 0.02 of `heads-all` on both depth-8 map exact and depth-3 set F1;
   - at a small fraction of the pair checks: pair checks per row at depth 1 ≤ 5% of `heads-all`'s *(mine; the pilot
     used 0.3%)*.

   An arm's chains pass if this holds on ≥ 4 of 5 seeds.
3. **`single-hop non-inferior`,** per arm. For `veto` and for `fallback`, the mean over seeds of (fused − heads
   alone) is ≥ −0.02 in every cell: all 9 families at f = 0.8, and perm maps and perm sets at f = 0.05. Class, ball
   and order are included at 0.8. On seed 520 `veto` read 1.000 on them, which a top-8 shortlist cannot reach on
   sets with 11 to 1,023 answers.

An arm's **interface passes** if readings 2 and 3 both hold.

**Decision rule** (which snap arm goes forward):
1. If both arms pass, compare the mean over seeds of `fallback` at 51 rows, averaging perm map exact and perm set
   exact *(mine: the user's "51-row fused perm accuracy", made one number)*. `noisy-co` is chosen only if it leads
   by more than 0.02. Otherwise **`plain-co`**, the simpler arm.
2. If only one arm passes: **that arm**.
3. If neither passes: **no interface arm is confirmed.**

If `heads replicate` fails, the decision is still reported, but the interface is not confirmed on these heads.

Pair checks are reported per arm but do not decide: in the pilot the two arms differed by 0.03 checks per row.

**Diagnostics with no pass mark:**
- the snap alone (`general`, extras on told and untold rows, top-1);
- `shortlist-query` and `shortlist-source` chains;
- `sum` and `either` fusion;
- live branches and mixture weights;
- whether parity's threshold failure and relation 14 (the cond union) recur.

**Expected [hypothesis]:**
- The heads replicate on 5 of 5 seeds (the heads contract's `noise` was `general` on 5 of 5).
- `snap-critic` passes on every seed for both arms; parity's extra answers recur and the critic removes them.
- Single hops are non-inferior for both rules. At 51 rows `fallback` gains on perm.
- The decision goes to `plain-co`: on seed 520 `noisy-co`'s weaker 51-row ranking cost `veto` on perm maps (0.876
  against 0.924), and its gain on cond sets at 819 disappeared once the heads verified (both 1.000).

## Prior work

The pilot's notes apply unchanged. See its [prior work](memory-interface-v6-snap-pilot.md#prior-work) and
[co-trained readers](prior-work.md#co-trained-readers-on-detached-codes-and-prequential-validity-2026-11-27).

Added in [prior work](prior-work.md#non-inferiority-readings-for-a-proposer-plus-verifier-2026-11-28):
- **Reading 3 is a non-inferiority reading with a margin fixed in advance [familiar].** With 5 seeds it is a decision
  threshold, not a test.
- **The snap plus heads is retrieve-and-rerank, or propose-then-verify [familiar].** Its known failure is answers the
  proposer never surfaces. The pilot did not show it.

Nothing here is new as a method. The contract checks that the pilot's seed-520 results replicate.

## Scaling

As in the pilot, without the `-after` pass. For V views, R relations, K branches, d = 64, n entities, batch B = 64:
- **Snap training:** O(R · K · B · (d² + n · d)) per update per view and arm.
- **Single-hop read:** a snap read is O(V · K · (d² + n · d)) per source. A pair check through the heads is
  O(V · K · d) per candidate, once the source's forms are computed.
- **Chains:** `heads-all` costs n pair checks per member and hop. `snap-critic` costs one snap read plus the snap's
  positives + 2 checks.

The interface's cost per hop grows with the answer count, not with n. Only the snap read touches all n keys, as one
matrix product: a nearest-neighbour index could replace that product at larger n. That replacement is not tested
here.

## Computation

- 10 fits on one GTX 1650 (4 GB), 2 workers, float32.
- **Pilot measurements** (seed 520, 2 workers, heads with both `-co` snaps):
  - training: 4,596 s at 51 and 5,871 s at 819;
  - single-hop reads: 18–72 s;
  - chains: 76 s.
- **Estimate:** about 5,900 s per pair of fits, 5 waves, so about 8–8.5 h wall. This is above the user's 6–6.5 h,
  because the pilot's two fits ran together on the GPU.
- **Smoke** (200 updates, seed 551, 2 workers, 2026-11-28): 1,892 s wall. Per fit: training 45 s (51) and 108 s
  (819); reads 11–12 s; chains 1,773 s (819 only; untrained snaps pass about 970 of 1,024 candidates to the critic).
  Every reading is computed, and told-row extras are recorded. The readings fail, as they should at 200 updates. The
  chain told-mask check passes on seed 551.
- **Runtime JSON:** `reports/memory-interface-v6-interface-contract-runtime.json`, with phases per fit (heads and
  snaps, single-hop reads, chains).
- **Selection cost behind this contract:**
  - the snap pilot: 8,587 s wall, 16,195 worker CPU s;
  - the heads contract and the work before it, counted there.
