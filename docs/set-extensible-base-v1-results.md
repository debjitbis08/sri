# Training the core for extension: partial code resets v1 (results)

2026-11-10. Results of the [frozen contract](set-extensible-base-v1.md) at `a1f7377`. Reports:
`reports/set-extensible-base-v1.json.gz`, `-summary.json`, `-runtime.json`; durable records in
`runs/set-extensible-base-v1/done/`.

## Checks

- **Reproduction:** plain seed 450, retrained through the new trainer, equals the saved checkpoint in every tensor.
- **Evaluator:** for all four plain arms, every seed and every snapshot, the oracle-only P1, P2 and R_oracle equal the
  oracle values stored by new entities v1 (16/16 records).
- **Criterion B** passes in every seed of every base. Forget bases read pooled single-hop F1 0.997–0.999 and chain F1
  0.989–0.993, against plain 0.997–0.999 and 0.989–0.993. Per copy, single-hop F1 is 0.985–0.999 everywhere. The lowest
  values (0.985–0.987, chain 0.967–0.971) are copy 0 of seed 453 on `plain` and `forget-random-1000`. The last
  reset copy (copy 7) is not below the others in any base.

## Headline

**No gain, on all three reset bases.** Fold-in from random starts is as far from placed as on the plain base:

| Base | `fold-in` P1 at 2,250 (per seed) | Δ vs plain (mean) | P2 | R_oracle changed | Outcome |
|---|---|---:|---|---|---|
| `plain` | 0.713, 0.714, 0.720, 0.691 | — | 0.59–0.65 | 1.6–2.0% | (reference) |
| `forget-copy-1000` | 0.705, 0.729, 0.723, 0.697 | +0.004 | 0.62–0.66 | 1.6–2.1% | **no gain** |
| `forget-copy-500` | 0.717, 0.715, 0.693, 0.709 | −0.001 | 0.62–0.64 | 1.7–1.9% | **no gain** |
| `forget-random-1000` | 0.705, 0.723, 0.724, 0.706 | +0.005 | 0.63–0.65 | 1.6–1.9% | **no gain** |

At 9,000 updates every forget base is again within 0.03 of plain per seed (P1 0.69–0.72), and R_oracle grows to
2.5–3.2%, as on plain.

The other arms show the same:

| Arm | plain | forget bases | Outcome (descriptive) |
|---|---|---|---|
| `fold-in-bce` P1 | 0.980–0.994 | 0.989–0.995 | placed and composing, with interference (R_oracle 1.5–2.0% on every base) |
| `refit-copy7` P1 | 0.856–0.866 | 0.838–0.865 | no gain (R_oracle about 5% on every base) |
| `random-code` P1 | 0 | 0 | floor |

## The resets mostly fell before the base had formed

The plain base's training loss stays between 0.4 and 1.7 until about update 6,000 and falls below 0.05 only at
6,100–6,600 updates (in the forget bases, 5,600–6,600). The last reset was placed at 8,000 to give every reset
entity at least 8,000 updates of recovery. As a result, most resets hit a base that had not yet formed:

- `forget-copy-1000`: 2 of 8 resets (after updates 7,000 and 8,000) came after the loss first fell below 0.05;
- `forget-copy-500`: about 5 of 16;
- `forget-random-1000`: 2 of 8.

A reset before about update 6,000 re-initializes codes that are themselves still unformed. It is close to what
ordinary early training already does. So this run tested mostly early resets and only a few late ones. This was not
foreseen when the schedule was set; the plain base's convergence time was available in the scaling logs and was not
checked.

## Late resets recover in a few hundred updates when operators train

The reset after update 8,000 (copy 7 in `forget-copy-1000`) hits a converged base. In all four seeds the training
loss rises from 0.015–0.016 to 0.020–0.029 at update 8,050, and is back within the pre-reset range by about 8,150–
8,300. By the end, copy 7's base-world F1 is 0.996–0.997, the same as the other copies.

Under fold-in, operators, β and old codes are frozen, and a random-start copy is not placed even after 9,000 updates
(about 512,000 new-copy queries). In base training, with the operators still learning, a converged base re-acquires
a random-start copy fully, at about 1/8 of the queries per copy. **[read: training-loss curve; placement after
recovery from B per copy]** The loss returns to its range within a few hundred updates. Whether placement itself
returns that fast is not measured here, because only the final base is evaluated.

**[hypothesis]** What fold-in lacks is not a better-prepared fixed base but co-adaptation: the operators (or the
rest of the system) moving with the new codes. This is consistent with the background read that BCE and mapping
gradients agree at jointly trained codes and oppose at codes fitted against frozen operators. It is not shown
here. The base-training recovery also changed old codes and operators, so it is not "fold-in with old knowledge
kept"; B shows that old answers were kept in this case.

## Supporting reads

- **Gradient cosine** (BCE against mapping part, fold-in gradient): at trained copy-7 codes +0.25 to +0.34 on every
  base (plain +0.27 to +0.33); at `fold-in` codes −0.48 to −0.67 on every base, the same as plain (−0.54 to −0.61).
  The reset bases did not change the geometry seen by a newcomer.
- **Scores and calibration:** β is −8.35 to −8.42 on every base (plain −8.32 to −8.37); score quantiles of true and
  false pairs match plain closely. Under `fold-in`, 70% of true new-copy pairs are above τ on both plain and
  forget-copy-1000 (seed 450), with the same median margin (1.9–2.0).
- **Type profile (descriptive):** nearest-class-centroid accuracy of new codes in z space is 0.29–0.73 for `fold-in`,
  0.52–0.92 for `fold-in-bce`, and 0.13–0.36 for random codes, on every base, with no systematic difference from
  plain.
- **Distinctness:** `fold-in` codes sit at 0.95–0.98 of their class's median norm, with median nearest-other cosine
  0.48–0.49. `fold-in-bce` codes sit at 1.10, with cosine 0.33–0.35 (seed 450, plain and forget-copy-1000 alike).
- **Old-chain interference** (seed 450, `fold-in-bce` and `fold-in`, plain and forget-copy-1000): 2.3–2.7% of
  unaffected old chains change. **In every changed chain, the first divergent intermediate set contains a new
  entity.** The first divergence is at hop 1 or 2 in 93–96% of them. Along unaffected old chains, the best in-type new
  entity passes τ at 0.1–0.3% of first hops, 1.9–2.2% of second hops and 7.5–8.6% of third hops. On unaffected old
  single hops it passes τ at 0.5–0.9%, and 0.3–0.6% of single-hop answers change. Retention fails because new entities leak into intermediate sets and then carry their own large scores
  forward, not because old single answers move.

## Interpretation within the contract's scope

- These reset schedules, ending at update 8,000, do not change v1's fold-in on this base. This holds for whole-copy
  and random-subset resets alike, and at both rates. Since the bases end up indistinguishable from `plain` in every
  read, the run cannot say whether resets would help if more of them fell after convergence.
- Per the contract, this does not show that the core cannot support consolidation, and it does not place the cause
  in the loss rather than the base.
- Retention's mechanism is now localized to chains, through new entities entering intermediate sets. That holds on
  every base.

## Next step

The user's. Options the reads point to:
1. **Late resets:** the same design with every reset after convergence (for example every 1,000 from update 7,000
   to 14,000, with the final base at 22,000). This is the test this run did not deliver.
2. **Co-adaptation at fold-in:** let the operators (and β) move during fold-in, under old-query rehearsal, with B-style
   reads of old answers. Base training suggests re-acquisition is easy that way. The cost is that the core changes
   with each new entity, which is what consolidation in complementary-learning-systems terms implies anyway.
3. **Episodic resets with frozen operators:** during base training, freeze the operators for the reset copy's
   queries during its recovery window, so the base is trained against the test's actual condition (closer to MAML).
4. **Chain retention:** target the measured site: new entities in intermediate sets (for example, rehearsal mined
   from old chains whose intermediate hops admit new entities).

## Computation

- 2,714 s wall on 5 workers, with a summed worker CPU of 12,645 s, against an estimate of about 7,500 CPU s.
- **Base training:** 13 fits of 16,000 updates (12 forget bases and the plain reproduction), 8,398 CPU s, at 29–45
  ms per update with 5 workers sharing the CPU (13 ms alone in the smoke run). This is where the estimate was low.
- **Fold-ins:** 36 fits on forget bases (162,000 updates), 3,802 CPU s including evaluation, at 15–21 ms per update.
- **Plain re-reads:** 16 records, 239 CPU s. **Base reads:** 16, 206 CPU s.
- **Evaluation:** 7–18 s per fit. Calibration: about 0.3 s per base.
- Peak RSS per worker: 0.69 GB.
- **Storage:** 12 forget-base checkpoints plus the reproduction, about 3.5 MB each, and fold-in codes at 132 KB per
  snapshot, all in `runs/`.
- No selection or tuning.
