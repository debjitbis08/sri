# Memory interface: checkpoint after v1–v6 (2026-11-28)

A short boundary note after the [interface and chains contract](memory-interface-v6-interface-contract.md), as the
user asked. It summarises what the memory-interface line (v1–v6, 2026-11-25 to 2026-11-28) has settled and what it
has not, before the next research line is chosen. Details and numbers are in the linked studies and in
[the experiment index](experiment-index.md).

## The interface as it stands

For a hop r(i) → answer set, over n entities with observed features:

1. **Senses, two views:** a linear view `lin` and a nonlinear view `nl` of the entity features. Each view has its own
   heads: K = 4 soft-OR bilinear branches per relation, with branch-score noise annealed to 0 at half of training
   ([heads contract](memory-interface-v6-heads-contract.md)).
2. **View routing, learned per relation:** Fixed Share weights on prequential answer likelihood. Each told row is
   scored before anything trains on it ([pilot 6](memory-interface-v6-pilot6.md),
   [mix2-cos](memory-interface-v6-mix-cos.md)). No rule-set gates and no told routes.
3. **Proposer:** a K-query snap per view, trained alongside the heads on detached codes and mixed by its own
   prequential weights (`plain-co`).
4. **Verifier:** the heads check the snap's positives plus 2 retries (`snap-critic`). For single hops, `fallback`
   (heads on the snap's top 8 when the veto is empty) or `veto`.

## What is settled (5 fresh seeds per contract)

| claim | evidence |
|---|---|
| The two-view heads learn perm, parity and cond maps, two-map unions and class, ball and order sets from 819 told rows, and infer untold rows | `general` 5/5 in the heads contract (546–550) and in the interface contract (551–555); all families ≥ 0.993 untold at 819 |
| Routing keeps 51-row perm on the linear view | perm maps 0.87–0.92 untold at 51 rows; per-seed mean `nl` weight 0.05–0.20 on perm maps (0.05–0.25 across all perm relations); single relations reach 0.57 (a perm map) and 0.91 (a perm set) |
| Annealed branch noise repairs union capture at no average cost | 40/40 unions against 36/40 for `base` |
| Snap plus heads chains are exact and cheap | `snap-critic` depth-8 maps 1.000 and depth-3 sets ≥ 0.999 on 5/5 seeds, critic errors 0, at 0.3–0.5% of full scoring's pair checks (about 3.8 against 1,024 per row) |
| Fusing the `plain-co` snap does not hurt single hops | `veto` and `fallback` within 0.0003 of or above heads in every cell at 819 (`order` −0.0002, rounding to 1.000); `fallback` +0.045 on perm at 51. `noisy-co` with `veto` loses 0.040 on 51-row perm maps |
| Fits are reproducible | every generator seeded since the snap pilot; the 551–555 fits repeat bit for bit |

## What is not settled

- **Rules from few examples.** At 51 told rows parity and cond stay unlearned (exact ≤ 0.28 even fused). Perm sets
  reach only 0.58. The routing guards against memorising; it does not supply the missing inference.
- **The snap alone is not a reader.** It fails parity by threshold (2.2–2.8 extra answers per row at 819). At 51 rows
  it widens around told sources. It is useful only as a proposer that the heads verify.
- **Chains at small told counts** were not run: all chain results are at 819 told rows, on v3's draws.
- **Scale.** One world family, n = 1,024, d = 64. The snap read is O(n) per source, and no index was tested. Chains
  are cheap in pair checks, not in snap reads.
- **Single-seed probes behind the design.** The views, routing, schedule and noise were chosen on seed 520 (counted
  in each study's computation section). Only the end designs were confirmed on fresh seeds.
- **Sum fusion** was not taken forward.
- **`noisy-co` is not confirmed, and not rejected as a candidate.** The decision stands: `plain-co`, by rule 2,
  because `noisy-co` failed single-hop non-inferiority (`veto`, 51-row perm maps, mean −0.040). Post hoc, from this
  run and not a reading:
  - its failure is confined to `veto` at 51 rows. Under `fallback` it is non-inferior in every cell, and its chains
    pass on 5/5 seeds.
  - it passes every cond union: 15/15 on 551–555 against 12/15 for `plain-co`, and 3/3 against 2/3 on pilot seed 520.
    Each of `plain-co`'s failures comes with a dead branch, but dead branches also occur on unions that pass.
  - it is ahead on 51-row perm sets (+0.052 fused), but slightly behind on perm maps even under `fallback` (+0.040
    against +0.045). Seed 555 accounts for most of its 0.024 tie-break lead; it is ahead on four seeds and behind
    on 554.
  - [hypothesis] branch noise spreads 1-branch perm maps over more live branches at 51 rows, so the snap misses
    answers the heads have (snap alone 0.37). This was not tested.

  Whether `noisy-co` is the better arm in harder worlds is a question for a new contract, frozen in advance and run
  on fresh seeds.
- **Consolidation, sleep and attention** (the target architecture's later parts; see the
  [architecture audit](architecture-audit.md)) are not touched by this line.

## Boundary

The discrete, feature-rule memory interface is at a stable point:
- learned prequential view routing;
- K-branch soft-OR heads with annealed noise;
- a co-trained K-query proposer verified by the heads;
- exact multi-hop chains at about 300 times fewer checks than full scoring.

The next research line is the user's choice. Open directions this line leaves behind, in no order:
- inference from few examples (the 51-row gap);
- chains at small told counts;
- an index for the snap read at larger n;
- connecting the interface to the relational testbed or to the consolidation work.
