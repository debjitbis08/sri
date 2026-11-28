# Memory interface v6: interface and chains contract (frozen; results below)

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

## Results (ran 2026-11-28)

10 fits, 26,570 s wall (7.4 h) with 2 workers, at revision 081aff7. Results are in
`reports/memory-interface-v6-interface-contract.json.gz` (gzip -n -9; the uncompressed SHA-256 is
`df4feb24c39ae1b4be3ab55576f9ff86d2653c52c5f2ac4e7c6e56579efcde85`). Timing is in `-runtime.json`.

**Decision: `plain-co` (rule 2, the only arm that passes).** `noisy-co` fails single-hop non-inferiority on `veto` at
51 rows.

**Readings:**

| reading | `plain-co` | `noisy-co` |
|---|---|---|
| heads replicate (`general`, shared heads) | 5 of 5 | 5 of 5 |
| chains pass | 5 of 5 | 5 of 5 |
| single-hop non-inferior | yes | **no** (`veto` perm maps at 51: mean −0.040, min −0.083) |
| interface passes | **yes** | no |
| fallback perm at 51 (mean of map and set exact) | 0.745 | 0.769 |
| snap-critic pair checks per row (d1) | 3.79 | 3.63 |

`noisy-co` leads the tie-break by 0.024, which is more than 0.02. Had it passed reading 3, rule 1 would have chosen it.
The decision stands. `noisy-co` is not confirmed by this contract, and it is not rejected as a candidate. The
post hoc comparison of the two arms (not a reading) is under **Arm comparison** below.

**Heads (untold, mean [min–max] over seeds 551–555):**

| f | perm map | perm set | parity map | parity set | cond map | cond set | class | ball | order |
|---|---|---|---|---|---|---|---|---|---|
| 51 | 0.868 [0.74–0.98] | 0.531 [0.38–0.75] | 0.029 | 0.000 | 0.190 | 0.003 | 1.000 | 1.000 | 0.991 |
| 819 | 1.000 | 1.000 | 1.000 | 0.993 [0.97–1.00] | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- `general` holds on all 5 seeds. Unions: 8 of 8 on four seeds, 7 of 8 on seed 554 (relation 18, a parity union,
  0.907).
- These are within the heads contract's `noise` range (51: perm map 0.921, perm set 0.599). Because every
  generator is now seeded, they repeat bit for bit. The heads contract's reproducibility gap is closed for these
  seeds.
- `nl` weight on perm at 51 rows, per-seed mean: 0.05–0.20 on perm maps (0.05–0.25 across all perm relations,
  including perm sets). Single relations reach 0.57 (perm map, seed 551) and 0.91 (perm set, seed 552).

**Combined reads (untold, mean over seeds):**

| arm, rule | f | perm map | perm set | parity map | parity set | cond map | cond set | class | ball | order |
|---|---|---|---|---|---|---|---|---|---|---|
| `plain-co`, veto | 51 | 0.899 | 0.576 | 0.045 | 0.000 | 0.241 | 0.007 | 1.000 | 1.000 | 0.980 |
| `plain-co`, fallback | 51 | 0.913 | 0.577 | 0.054 | 0.000 | 0.270 | 0.007 | 1.000 | 1.000 | 0.980 |
| `noisy-co`, veto | 51 | 0.829 | 0.629 | 0.051 | 0.000 | 0.235 | 0.003 | 1.000 | 1.000 | 0.978 |
| `noisy-co`, fallback | 51 | 0.908 | 0.629 | 0.065 | 0.000 | 0.281 | 0.004 | 1.000 | 1.000 | 0.978 |
| both arms, both rules | 819 | 1.000 | 1.000 | 1.000 | 0.995–0.996 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- **Gains and losses against the heads alone, 51 rows:**
  - `plain-co`: +0.03 to +0.05 on perm, under both rules.
  - `noisy-co` with `fallback`: +0.040 on perm maps and +0.098 on perm sets.
  - `noisy-co` with `veto`: loses on perm maps. Its snap misses answers the heads have (snap alone 0.37), and `veto`
    keeps only answers both accept.
- **At 819:** every fused cell matches or beats the heads alone to three decimals (`order` F1 is −0.0001 to −0.0003
  below heads, rounding to 1.000; largest gain +0.003 on parity sets).

**Chains (f = 0.8), every seed and both arms:**
- **`snap-critic`:**
  - depth-8 map exact 1.000;
  - depth-3 set F1 0.999–1.000, the same as `heads-all` (0.998–1.000);
  - critic false accepts and false rejects 0.000;
  - pair checks 0.29–0.48% of `heads-all`'s.
- **`shortlist-query`:** also exact (sets 0.997–1.000).
- **Snap alone:** depth-8 maps 0.00–0.22, depth-3 sets 0.21–0.64.

**Snap alone (diagnostic):**
- **Parity is a threshold failure:**
  - untold exact at 819: 0.142 (`plain-co`) and 0.164 (`noisy-co`) on maps; 0.03 and 0.07 on sets;
  - extra answers per row on parity maps: 2.8 and 2.2;
  - top-1 on parity maps is 0.75–1.00, below seed 520's 1.000 on three of five seeds for both arms (`plain-co`: 0.751,
    0.930, 0.946; `noisy-co`: 0.912, 0.916, 0.949).

  The heads remove the extras in every fused read and chain.
- **Unions:** the three parity unions (13, 15, 18) fail in `plain-co` on every seed (≤ 0.43), and in `noisy-co` on every
  seed except relation 15 on seed 554 (0.971). `plain-co` fails one cond union on three of five seeds:
  relation 16 on seed 552 (0.073), relation 14 on seed 553 (0.180) and relation 19 on seed 555 (0.156). Each failure
  has a dead linear-view branch (`live = 3`). Dead branches also occur on unions that pass (relation 16 on seeds 551
  and 554, 0.971), in the `nl` view, and once for `noisy-co` (`nl`, relation 16, seed 552, 0.990). `noisy-co` passes
  all three cond unions on all five seeds (0.990–1.000).
  Cond sets at 819: 0.822 (`plain-co`, 1.92 fp/row) against 0.999 (`noisy-co`, 0.00 fp/row). Both read 1.000 once the
  heads verify. On the three seeds with a failed union, `plain-co`'s depth-1 set chains use 0.5–1.6 more pair checks per
  row than `noisy-co`'s. Elsewhere the two are within 0.06.
- **Told rows read worse than untold at 51 rows,** as on seed 520: perm map exact told 0.17–0.42 against untold
  0.54–0.64 (`plain-co`). The new told-row extras are consistent with that. The snap gives more extra answers on told
  sources than on untold ones at 51 (perm maps 2.22 against 1.29, cond maps 6.0 against 2.4), and the two are equal at
  819. A likely cause [hypothesis] is the snap's balanced BCE on 51 rows widening the positive region around told
  sources.

**Arm comparison (post hoc, not a reading; seed 520 is the pilot seed the design was chosen on):**
- **`plain-co` is ahead on `veto`, 51-row perm maps,** on 551–555 (5/5) and on 520.
- **`noisy-co` is ahead on unions:** cond unions 15/15 against 12/15 on 551–555, and 3/3 against 2/3 on 520. Cond-set
  false positives from the snap alone at 819: 0.00 against 1.92 per row.
- **On 51-row perm sets, fused,** `noisy-co` is +0.052. On perm maps under `fallback`, `plain-co` is slightly ahead
  (+0.045 against +0.040). Of `noisy-co`'s 0.024 tie-break lead, seed 555 gives most (+0.089); it is ahead on four
  seeds and behind on 554.
- **[hypothesis]** `noisy-co`'s `veto` loss: branch noise spreads 1-branch perm maps over more live branches at 51 rows
  (mostly 3–4 against `plain-co`'s 1–3), and the snap misses answers the heads have. Branch counts and the misses
  were measured; the link between them was not tested.

Whether `noisy-co` does better in harder worlds is a question for a new contract, frozen in advance and run on fresh
seeds.

**Prediction check:**
- Heads replicate on 5 of 5: held.
- `snap-critic` passes on every seed for both arms, and parity's extras recur and are removed: held.
- Both arms non-inferior: **failed** for `noisy-co` (`veto` at 51). `fallback` gains at 51: held.
- The decision goes to `plain-co`: held, but by rule 2, not rule 1. On the tie-break `noisy-co` was ahead.

**Limits:**
- Parity and cond rules are still not learned at 51 rows, by the heads or the interface (≤ 0.28 exact).
- The chains are v3's draws over v5's relations at 819 only. Chains at 51 rows were not run.
- One world family, n = 1,024, d = 64. The snap read is O(n) per source, and no index was tested.

**Computation** (runtime JSON; nondeterministic timing):

| phase | f = 0.05 | f = 0.8 |
|---|---|---|
| heads with both snaps (48,000 updates) | 3,987–4,767 s | 2,645–5,846 s |
| single-hop reads | 11–60 s | 11–67 s |
| chains | (not run) | 90–1,301 s |

- 51,262 worker CPU s in total; peak CUDA 0.33 GB per fit.
- 7.4 h wall against the 8–8.5 h estimate. The last fit (seed 555 at 819) ran alone: 2,645 s of training and 90 s of
  chains. That gives the cost of a fit without GPU sharing.
- Chain times on shared fits (727–1,301 s) are well above the pilot's 76 s and seed 555's 90 s alone. GPU contention
  with a training fit is the likely cause; this was not measured separately.
