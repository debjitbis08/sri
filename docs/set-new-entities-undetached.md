# Fold-in with an undetached mapping target (follow-up)

2026-11-10. Follow-up to the [mapping-loss post hoc](set-new-entities-mapping-posthoc.md), option 1, as the user
asked. This is a descriptive follow-up fit on new entities v1's setting, not a frozen contract. Outcome labels use v1's
criteria and precedence and are descriptive only. The plan below was fixed before the run; results are added after.

## Question

The post hoc found that the base loss's update field causes the fold-in failure. That field follows a semi-gradient:
the mapping target code(Y) is detached. Does fold-in place the new copy when the mapping term is differentiated
through its target as well, so that the update is the gradient of the evaluated base loss?

## Change

`fold-in-full` keeps every part of v1's `fold-in` (stream codes, optimizer, batch, 1/9 replay, sizes 0–8) except one:

    mapping = ‖M_r code(S) − code(Y)‖² / d          (target not detached)

The only fitted codes are the new copy's, so the target gradient reaches only fitted answer codes. Frozen old codes
receive no update, as in v1. Every other piece (operators, decoder, τ_r, gates) stays frozen.

## Runs

d = 384, std, every fact told, seeds 450–453. Initial codes come from v1's init stream with arm index 4 (a new
stream, so they differ from v1's `fold-in`).

| Task | Problem | Updates (snapshots) |
|---|---|---|
| `detached` | copy 8, detached world | 9,000 (2,250, 9,000) |
| `attached` | copy 8, outgoing-attached world | 9,000 (2,250, 9,000) |
| `refit-copy7` | copy 7 of the base world | 9,000 (2,250, 9,000) |
| `warm-from-bce` | copy 8 detached, starting from v1's `fold-in-bce` codes | 2,250 |

## Reads

- **v1's reads** at every snapshot, through the runner's own `evaluate`: P1, P2, T, C′, R and J, with v1's outcome
  precedence over the same ≥ 3 of 4 seeds.
- **The post hoc's reads:** score margins (true-pair fraction above τ, projection gain, people norms) and the base-loss
  value split into BCE and mapping.

## What would count

- **Placement repaired:** P1 passes in ≥ 3 of 4 seeds at 2,250 updates, and `warm-from-bce` keeps the true-pair
  fraction near 1.00. Then the detach is what blocked fold-in.
- **Collapse:** with the target undetached, shrinking all new codes lowers the mapping term on both sides. Collapse
  shows as falling people norms and P1 at or below `fold-in`'s 0.69–0.72. This is the known failure of symmetric
  objectives without a stop-gradient (BYOL, SimSiam), where the detach exists to prevent it. Here BCE is the only
  counterweight.
- **Neither:** a P1 between the two, read per relation.

R, T and J are read as in v1. A repair of placement says nothing about types or retention unless those pass too.

## Computation

- 12 fits of 9,000 updates and 4 of 2,250. Measured v1 cost was 17–19 ms per update, so about 12 × 170 s + 4 × 45 s
  ≈ 37 CPU minutes, run on 5 workers.
- An undetached target adds one backward path through code(Y), about 2 · B · n′ · d multiply-adds per batch: less
  than 1% of the hop and decoder cost.
- Storage: codes at each snapshot (≤ 86 × 384 floats) in `runs/` (ignored by git), with hashes in the report.
- Costs go in `reports/set-new-entities-undetached-runtime.json`.

## Results

Run 2026-11-10: 16 fits, 551 s wall on 5 workers. Report `reports/set-new-entities-undetached.json.gz` (results and
summary). Ranges are over seeds; "above τ" is the post hoc's single-start true-pair fraction (structural relations).
The runtime file's `doc_sha256_at_run` is this doc before this section was added.

### Headline

**Undetaching collapses the codes; placement gets worse.** `fold-in-full` is "not placed" in every task and snapshot.
- New-copy P1 is 0.34–0.58, below detached `fold-in`'s 0.66–0.72.
- The mapping term is now nearly satisfied: its value is 10–20 times lower and projection gain is back to 0.8–0.9.
  It gets there by shrinking the new codes (people 0.50–0.69 of the trained norm, objects 0.49–0.77).
- With the bias decoder, the smaller codes push true scores below τ in almost every relation, not only
  `parent`/`child`.
- A warm start from the placed bce codes collapses the same way.

This is the "collapse" case set out in the plan.

| Read (2,250 updates unless noted) | detached `fold-in` (v1) | `fold-in-full` detached | at 9,000 | attached | `warm-from-bce` | `refit-copy7` full |
|---|---|---|---|---|---|---|
| P1 single-hop F1 | 0.69–0.72 | 0.34–0.43 | 0.46–0.54 | 0.44–0.47 | 0.38–0.45 | 0.76–0.83 (0.80–0.89 at 9,000) |
| P2 chain F1 | 0.59–0.65 | 0.20–0.29 | 0.27–0.41 | 0.24–0.27 | 0.22–0.27 | 0.56–0.69 |
| True pairs above τ (singles) | 0.65–0.70 | 0.00–0.09 | 0.13–0.17 | 0.12–0.17 | 0.00–0.09 | 0.52–0.63 |
| `parent` / `owns` / `made-in` above τ | 0 / 1 / 1 | 0 / 0 / 0 | 0 / 0.06–0.31 / 0 | 0 / 0 / 0.75–1.00 | 0 / 0 / 0 | 1 / 1 / 0–0.19 |
| `parent` projection gain | 0.49–0.54 | 0.83–0.86 | 0.89–0.90 | 0.78–0.81 | 0.79–0.84 | 1.00–1.01 |
| People / objects norm (× trained) | 0.71–0.72 / 1.16–1.19 | 0.50–0.56 / 0.49–0.57 | 0.64–0.69 / 0.68–0.74 | 0.54–0.57 / 0.62–0.63 | 0.59–0.62 / 0.65–0.67 | 0.92–0.93 / 0.75–0.78 |
| Mapping loss, fitted-copy queries | 0.15–0.20 | 0.007–0.008 | 0.009–0.010 | 0.017–0.018 | 0.010–0.011 | 0.005–0.006 |
| Weighted base-loss value | 0.14–0.18 | 0.014–0.017 | 0.013–0.016 | 0.023–0.024 | 0.015–0.017 | 0.007 |
| T false meaningless | 0.47–0.61 | 0.00–0.17 | 0.00–0.14 | 0.00–0.29 | 0.00–0.14 | 0.00 |
| R changed fraction (oracle) | 0.016–0.019 | 0.003–0.019 | 0.006–0.027 | 0.016–0.021 | 0.003–0.008 | 0.029–0.041 |

v1's bce codes, for reference: base-loss value 0.17–0.23 and above τ 1.00. J in the attached world gives hop
0.94–0.98 and chain 0.93–0.995, but J is read only on changed old queries; new-copy placement fails there.

### Findings

1. **The detach was not the only block.** Once the mapping term is a true gradient, the update field minimizes the
   base loss value well, to 0.013–0.017 on the new copy (trained copy 7: 0.009). It does so with almost nothing
   placed.
2. **The base loss, with operators frozen, has low-value minima below threshold.** Collapsed codes have a 10× lower
   value than the placed bce codes (0.17–0.23). So for a new copy the value itself prefers sub-threshold codes. This
   is the "objective conflict" the post hoc could not settle from the detached runs.
   - BCE is the only counterweight to shrinkage, and at its scale (~10⁻³ per entry, averaged over all n′
     candidates) it does not hold the code norms.
   - Under the bias decoder a true score needs absolute norm. So a mapping that is right in direction and gain but
     small in scale gives nothing above τ.
3. **The refit of copy 7 partly benefits.**
   - `parent` is fully repaired (above τ 1.00, gain 1.00), people norms stay at 0.92–0.95, and `child` reaches
     0.64–1.00.
   - Objects shrink (0.75–0.86), and `made-in` and `near` fall below τ.
   - P1 0.76–0.89 is about the same as the detached refit's 0.86–0.87.
   - With old copies' structure available as replay for the same operators, collapse is milder, but placement is
     not repaired.
4. **Type transfer looks better on collapsed codes** *(descriptive)*. False meaningless on new in-type starts falls
   to 0.00–0.29 (v1: 0.30–0.57), and T passes in 4/4 refit seeds and 0–2 of 4 new-copy seeds.
   - The response profile is scale-free (‖M_r x‖ / ‖x‖), so codes that satisfy the mapping term are closer to
     trained profiles even while unplaced.
   - This suggests the profile mismatch in v1 came from the semi-gradient's mapping violation, but it was not
     tested further.
5. **Retention is not better.** R fails in most seeds (0.3–4% of unaffected old queries change). The warm start,
   whose codes sit lowest, changes least (0.3–0.8%).

### What this means

- **Neither form of the mapping term places new codes with the operators frozen.**
  - With the detach, the update field settles off-target at about half gain.
  - Without it, the codes satisfy the mapping by shrinking, and the bias decoder rejects their scores.
  - The placed point (BCE only) breaks the mapping term badly.
- **Under the bias decoder, the obstacle is scale.** Matching the mapping in direction and gain (undetached) is not
  enough; scores need absolute norm, which nothing in the frozen-operator loss holds for new codes. In base
  training, old codes and operators were fitted together, which also fixed the scale.
- **The good T read is a side finding.** Profile-matching may come from satisfying the mapping, independently of
  scale.

### Options (the user's choice)

1. **Hold the scale and keep the undetached mapping:** a norm constraint or norm prior for new codes at the trained
   class median. This targets finding 2 directly, and finding 4 suggests it may also help T.
2. **The norm-relative decoder** (scale-free scores). Its d = 256 count condition was not placed in v1, but it was
   not tried with an undetached mapping.
3. **BCE first, mapping later or weaker** (the post hoc's option 2).

### Computation

- 551 s wall on 5 workers; 2,563 worker CPU seconds; peak RSS 0.77 GB per worker.
- 15–20 ms per update.
- Codes at each snapshot are in `runs/set-new-entities-undetached/` (ignored by git; hashes in the report).
- No selection or calibration.
