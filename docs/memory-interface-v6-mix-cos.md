# Memory interface v6: mix2 with cosine, stage B of the nl stability probe (plan)

2026-11-27. Follows [stage A](memory-interface-v6-nl-stability.md), which found that the constant-lr schedule
inherited from pilot 2 makes the `nl` view cycle through spike–collapse–refit, and that cosine from update 0 is
enough to stop it. The user approved stage B ("Yes go ahead with stage B"). The weighting rule, its floor and the
readings are mine. `experiments/memory_interface_v6_mix_cos.py`; probe seed 520, heads only, v5's world.

## Arms

Both are the amended v6 run's `mix2`: views `lin` and `nl` (compound code), each with its own sense and K = 4 heads.
Told rows are streamed over the first half, with pilot 6's answer likelihood and Fixed Share weights (η = 0.1,
α = 0.01). The mixture is read with the weights at the end of the stream. Same init, stream and batch seeds as the
mix run's `mix2` on seed 520.

| arm | change from `mix2` |
|---|---|
| `mix2-cos` | lr cosine from update 0 (was constant to 90%) |
| `mix2-cos-resp` | as `mix2-cos`, and view v's loss on relation r is scaled by c_rv = max(w_rv, φ) / max over views of max(w_rv', φ), with φ = 0.1 and no gradient through c |

The responsibility rule:
- The leading view on a relation trains at full weight. A losing view trains at its weight ratio, but never below
  φ = 0.1 of the leader.
- Uniform weights give c = 1, so the start is unchanged.
- The weights stop moving when the stream ends (24k). From then on the scaling is fixed.

Fractions f = 0.05 (51 told rows) and 0.8 (819): 4 fits. Each fit records per-view told and untold reads every
2,000 updates.

## Readings (fixed before the run)

Untold exact unless stated. The bars are those of the amended v6 run.
- **`handles every family at 819`:** told map exact ≥ 0.99 and untold ≥ 0.90 for perm, parity and cond.
- **`perm learns at 51`:** perm untold map exact ≥ 0.50 and perm set F1 ≥ 0.50.
- **`general`:** both of the above.
- **`resp improves parity sets at 819`:** `mix2-cos-resp` parity set exact ≥ `mix2-cos`'s + 0.05.
- **`resp costs perm maps at 51`:** `mix2-cos-resp` perm maps more than 0.02 below `mix2-cos`'s.
- **Diagnostics, no pass mark:**
  - whether the `nl` view collapses (stage A's rule on its told parity maps);
  - `matches lin view at 51` and `no nl weight on perm at 51`, as in the amended run;
  - weights per relation, and the per-view reads.
- **Check:** with no weighting, views train independently. So `mix2-cos`'s `nl` view at 819 should reproduce stage
  A's `nl-cos` on seed 520 (parity maps 0.993) up to GPU nondeterminism.

Seed 520 is the selection seed, and the fix was chosen on it and on 544. So a pass here is not a confirmation: that
needs a frozen contract on seeds 546–547 plus new fresh seeds.

**Expected [hypothesis]:**
- `mix2-cos` passes `general` on seed 520. At 819 parity goes to `nl` (stage A: 0.993). At 51 perm stays on `lin`,
  as in every earlier mixture run.
- Responsibility weighting raises parity sets at 819: `nl` stops spending capacity on the 12 relations `lin` already
  owns. The parity-only reference in stage A reached 1.000 against 0.793.
- At 51 the weighting costs little, since perm's leader is `lin` either way.
- Its likeliest failure: `nl`'s own perm and cond reads get worse, since it now trains on them at about 0.1 weight.
  That would not matter to the mixture while the weights stay on `lin`.

## Prior work

- Responsibility-weighted expert training is the mixture-of-experts gradient (Jacobs, Jordan, Nowlan and Hinton
  1991; hierarchical form: Jordan and Jacobs 1994) **[familiar]**. Here the responsibilities come from prequential
  weights, not a learned gate.
- Known failure mode: rich get richer. A view that loses early gets less gradient and cannot catch up. This is why
  sparse mixtures add load-balancing terms (Shazeer et al. 2017) **[familiar]**. The floor φ is the minimal guard.
  The tempered weights move slowly (η = 0.1), so early flips are unlikely.
- Cheaper alternative: none. The weighting adds O(R · V) per update.

## Scaling

- Training is unchanged: V views × one `kb4` learner.
- The weighting is O(R · V) per update and needs no extra memory beyond the weights.
- Per-view checkpoint reads cost 2V full reads, O(R · n² · K · D), every 2,000 updates.

## Computation

- 4 fits, 48,000 updates each, batch 64, d = 64, H = 64, K = 4, float32 on a GTX 1650 with 4 workers.
- Estimate: about 45–60 min wall. Stage A's one-view fits took about 1,580 s at 4 workers; two views plus
  per-view reads cost roughly twice that.
- Runtime JSON: `reports/memory-interface-v6-mix-cos-runtime.json`.
- Selection cost so far: stage A (10 fits, 3,968 s wall).
