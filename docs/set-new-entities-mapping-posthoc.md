# Why the mapping loss blocks fold-in placement (post hoc)

2026-11-10. A post hoc, descriptive follow-up to [new entities v1](set-new-entities-v1-results.md). It is not a
frozen experiment and gives no gate result. There is no threshold selection. The reads below were fixed before the
script ran. Findings are added under **Results** after the run.

## Question

Under the base loss (BCE plus the mapping term), fold-in at d = 384 ranks new copies' answers correctly but scores
them below the frozen thresholds, mainly on `parent` and `child`. `refit-copy7` fails the same way. Without the mapping
term (`fold-in-bce`), the codes are placed. Which of these is it?

- **(a) Objective conflict.** With operators and decoder frozen, the base loss prefers sub-threshold codes: it is lower
  at the fold-in codes than at placed codes.
- **(b) Optimization.** Placed codes are at least as good under the base loss, and fitting from a random start does not
  reach them.

There is a complication. The mapping target code(Y) is detached, as in base training, so the updates follow a
semi-gradient: they are not the gradient of the loss value we evaluate. Placed codes can have the lower loss value
without being where the updates settle. The reads therefore look at the loss value and at the update field (the
semi-gradient) separately.

## Material

- Main condition only: d = 384, std, `detached`, every fact told, seeds 450–453.
- Saved v1 codes, each hash checked against its durable record: `fold-in` at T = 2,250 and 9,000, `fold-in-bce` at
  2,250, and `refit-copy7` at 2,250.
- Two reference points with placed codes:
  - **trained copy 7:** the base checkpoint's own copy-7 codes, which `refit-copy7` was trying to re-fit;
  - **bce codes:** `fold-in-bce`'s copy-8 codes, as a placed point for the new copy.

## Reads

For each code set:

1. **Score margins.** Single starts from the fitted copy, each structural relation, both directions; τ_r is fixed.
   - The fraction of true (start, answer) pairs that score above τ_r.
   - The median true score minus τ_r, and the highest false score minus τ_r.
   - For the hop output v: the projection gain onto the target code, (v·t)/(t·t), the cosine with t, and ‖v‖/‖t‖.
   - Fitted-code norm by class and, for people, by tree level, relative to the median trained norm.
   - Single-hop F1 with oracle types, as a cross-check against v1's P1.
2. **Loss value.** The base loss on a fixed sample of 64 batches of 64 (stream 2094), using v1's query distribution.
   New-copy and replay queries are scored apart, and BCE and mapping are reported apart.
3. **Update field.** The semi-gradient the fit follows (detached target), as RMS per fitted entity on the same sample,
   split into its BCE and mapping parts. Also its component along a common rescaling of the fitted codes (d/ds at
   s = 1 for X → sX), split the same way.
4. **Linear path.** Loss value and the true-pair fraction above τ at α ∈ {0, 0.25, 0.5, 0.75, 1}:
   - for the new copy, from `fold-in` codes (α = 0) to bce codes (α = 1);
   - for copy 7, from `refit-copy7` codes to the trained copy-7 codes.
5. **Warm starts** (a diagnostic fit, labelled as such). 2,250 updates of the base loss, with v1's optimizer, batch and
   replay and query stream 2095, starting from:
   - the trained copy-7 codes, in the `refit-copy7` problem;
   - the bce codes, in the new-copy problem.

   Reads 1 and 2 are repeated at the end.

## Reading the outcome

- **Warm starts stay placed** (true-pair fraction stays near its start): placed codes are stable under the base loss's
  updates. The failure is then where the fit settles from a random start; read 2 says whether that point also has the
  lower loss value.
- **Warm starts fall below τ:** the base loss's updates themselves move placed codes to sub-threshold scores. Then (a)
  holds for the update field, whatever the loss value says, and read 3's split names which term does it.
- **Rescaling component:** if the mapping part pulls the scale down and BCE pushes it up, the shortfall is a
  tug-of-war over scale. If the rescaling component is near zero at the fold-in codes, the shortfall is in direction,
  not scale.

## Related findings

- **Semi-gradient (stop-gradient) objectives** are not gradients of a fixed function. Their fixed points depend on the
  dynamics. This is known from TD learning and from stop-gradient self-supervised methods (BYOL, SimSiam). It is why
  read 3 is separate from read 2.
- **[Upward-hop checkpoint diagnostic](set-operators-upward-posthoc.md):** the same right-rank, below-threshold pattern
  in trained copies8 at d = 256, there with weaker target-aligned projection.
- **[Count-target mapping](set-operator-count-target-v1-results.md):** the mapping target can shrink codes. Shrinkage
  was removed there by count targets at d = 256.

## Computation

- No training except read 5: 8 warm-start fits of 2,250 updates (~17–19 ms per update in v1, so ~45 s each).
- Reads 1–4 are forward and backward passes over 4,096 queries per code set, with n ≤ 774 and d = 384: about
  4,096 · (2 n d + K d²) ≈ 2.7 × 10⁹ multiply-adds per pass.
- Storage: one gzipped report; warm-start codes are saved (86 × 384 floats each).
- Measured costs go in `reports/set-new-entities-mapping-posthoc-runtime.json`.

## Results

Run 2026-11-10: 4 seeds, 107 s wall on 4 workers. Report `reports/set-new-entities-mapping-posthoc.json.gz`. Ranges
are over seeds. The runtime file's `doc_sha256_at_run` is this doc before this section was added.

### Headline

**Updates of the base loss move placed codes below threshold.** A warm start from the placed `fold-in-bce` codes ends
exactly where `fold-in` from a random start ends: true-pair fraction above τ 0.696, single-hop F1 0.714, `parent` and
`child` at 0.00, in all 4 seeds. So it is not where the fit starts, and it is not too little exposure: the updates
of the base loss carry codes to this level.

**The loss value does not explain it.** The fit follows a semi-gradient, not the gradient of the loss we can evaluate.
- Neither new-copy point comes close to the mapping residual trained codes have.
- The midpoint between them has a lower value than either end, and nothing placed.
- From 2,250 to 9,000 updates the value rises.

**For copy 7 the loss value favours the trained codes, and refitting does not hold it.** A warm start from the
trained copy-7 codes stays placed, but it moves them 50–64% and raises the loss value 6–8 times, to the level the
refit settles at.

### Reads

| Read | trained copy 7 | warm from it | `refit-copy7` | bce codes (copy 8) | warm from them | `fold-in` T2250 | `fold-in` T9000 |
|---|---|---|---|---|---|---|---|
| True pairs above τ (structural) | 1.00 | 1.00 | 0.82–0.85 | 1.00 | **0.696** | 0.65–0.70 | 0.696 |
| `parent` / `child` above τ | 1.00 / 1.00 | 1.00 / 1.00 | 0.57–0.71 / 0.25–0.36 | 1.00 / 1.00 | **0 / 0** | 0 / 0 | 0 / 0 |
| `parent` median true − τ | 4.4–5.0 | 4.9–6.3 | 1.2–2.2 | 3.0–3.6 | −3.0 to −2.5 | −4.4 to −3.8 | −2.3 to −1.9 |
| `parent` projection gain / cosine | 1.00 / 1.00 | 0.97 / 0.98–0.99 | 0.84–0.89 / 0.86–0.87 | 0.81–0.86 / 0.75–0.79 | 0.56–0.57 / 0.69–0.73 | 0.49–0.54 / 0.65–0.69 | 0.47–0.53 / 0.64–0.69 |
| `child` projection gain | 0.84–0.87 | 0.84–0.87 | 0.66–0.68 | 0.60–0.65 | 0.51–0.60 | 0.49–0.55 | 0.45–0.52 |
| People norm (× trained median) | 0.99–1.00 | 1.03–1.06 | 0.92–0.93 | 0.91–0.95 | 0.79–0.81 | 0.71–0.72 | 0.88–0.91 |
| Mapping loss, fitted-copy queries | 0.008–0.010 | 0.059–0.080 | 0.050–0.075 | 0.19–0.25 | 0.19–0.30 | 0.15–0.20 | 0.41–0.57 |
| BCE, fitted-copy queries (×10⁻³) | 0.49–0.52 | 1.5–2.0 | 1.9–2.4 | 0.91–1.02 | 3.9–4.5 | 5.1–5.4 | 6.6–7.8 |
| Weighted base-loss value | 0.009–0.010 | 0.056–0.075 | 0.049–0.070 | 0.17–0.23 | 0.17–0.27 | 0.14–0.18 | 0.37–0.51 |
| Semi-gradient RMS per entity (×10⁻⁴), BCE / mapping | 0.1 / 1.5–2.0 | 1.8–2.5 / 2.9–3.3 | 1.5–2.2 / 2.4–2.8 | 0.1 / 21–28 | 2.0–2.4 / 3.2–4.1 | 2.2–2.4 / 3.3–3.8 | 2.6–3.6 / 4.5–5.9 |
| cos(BCE part, mapping part) | 0.27–0.33 | −0.85 to −0.73 | −0.77 to −0.63 | −0.36 to 0.11 | −0.57 to −0.48 | −0.61 to −0.54 | −0.67 to −0.52 |

The other structural relations stay above τ in every column except `near` at `fold-in` T2250 (0.75–1.00).

**Linear paths** (weighted base-loss value; true-pair fraction above τ):

| α | new copy: `fold-in` → bce | copy 7: refit → trained |
|---|---|---|
| 0 | 0.14–0.18; 0.65–0.70 | 0.049–0.070; 0.82–0.85 |
| 0.25 | 0.095–0.12; 0.03–0.09 | 0.030–0.042; 0.51–0.59 |
| 0.5 | **0.091–0.113; 0.00** | 0.020–0.025; 0.42–0.46 |
| 0.75 | 0.11–0.14; 0.01–0.05 | 0.011–0.012; 0.63–0.82 |
| 1 | 0.17–0.23; 1.00 | **0.009–0.010; 1.00** |

### Findings

1. **The failure is in the update field, not the starting point.** Warm starts from placed bce codes reach `fold-in`'s
   sub-threshold point in every seed (structural fraction 0.696, single-hop F1 0.714, identical to 3 decimals). At the
   bce codes the update is almost all mapping term (RMS 21–28 × 10⁻⁴ against BCE 0.1 × 10⁻⁴), and those codes break
   the mapping term badly (0.19–0.25 against 0.009 for trained codes).
2. **It sinks `parent` and `child` through low projection gain on small people codes.** Under `fold-in`, hop outputs
   on new people carry about half the target (gain 0.47–0.57) against 1.00 for trained codes, and people codes are
   0.71–0.81 of the trained norm.
   - Under the bias decoder, a true score is β plus gain times the squared target norm, plus whatever is off-target.
     A relation from people to people loses on both factors.
   - `owns` and `made-in` have similar or lower gains (0.4–0.6), but target large codes (objects 1.2–1.6 and places
     1.4–1.6 × trained). They stay above τ.
   - This is an account of the scores, not of why the fit chooses these gains.
3. **The loss value is not what the fit minimizes.**
   - On the new copy, the base-loss value is not lowest at either end: the path's midpoint is lower than both, and
     nothing is placed there.
   - From T2250 to T9000 the value rises from 0.14–0.18 to 0.37–0.51, while code norms grow (positions to 2.2–2.4 ×
     trained). The `step` and `near` margins grow to +18–50, and `parent` and `child` stay below τ.
   - The detached mapping target lets codes chase targets that move with them. That is consistent with
     semi-gradient dynamics. It is not shown to be the cause.
4. **Trained codes are a low-value point that fold-in dynamics do not hold.**
   - For copy 7 the trained codes have the lowest base-loss value (0.009), and the path from the refit to them falls
     steadily.
   - A warm start from them stays placed, with large margins at the start (`parent` +4.4–5.0). But it moves the codes
     50–64% and lands at the refit's loss level (0.056–0.075). The BCE and mapping parts turn opposed (cos −0.85 to
     −0.73, against +0.27 to +0.33 at the trained point).
   - So, with the operators frozen, the zero-residual solution exists (copy 7's own codes) but is not where the
     updates rest. In joint training the operators also move; frozen here, they do not.
5. **There is no simple tug-of-war over scale.** The rescaling component flips sign between points:
   - at bce codes, the mapping part pulls toward smaller codes and BCE is flat;
   - at `fold-in` codes, the mapping part pulls toward larger codes and BCE toward smaller.

   The earlier one-seed reading ("mapping shrinks the codes") held only at the bce point.

### What this means

- Fold-in under the base loss fails because of the update field of the detached mapping term with the operators
  frozen. It is not a matter of initialization, exposure or code count.
  - The field drives new people codes to outputs at about half gain, and parent/child scores fall below τ.
  - The field does not hold trained codes still either.
- The loss value cannot be used to choose a fold-in objective here: lower values come with worse placement (the path's
  midpoint) and higher values with stable `parent` failure (T9000).
- Open, not established: why the frozen-operator semi-gradient avoids the zero-residual solution that copy 7 shows
  exists. One hypothesis is the non-symmetric linear part of the detached mapping update, ΣM_rᵀ(M_r x_s − x_t) with
  x_t held: its fixed points need not be stable. It is untested.

### Options (the user's choice)

1. **Mapping without the detach** in fold-in, so the update is the gradient of the value being evaluated. The trivial
   zero solution must be held off by BCE, as it is in `fold-in-bce`.
2. **BCE first, mapping later or weaker**: place with BCE, then add the mapping term at a small weight. Findings 1
   and 4 suggest the full-weight term moves codes off the placed point within 2,250 updates.
3. **A stability read of the linear mapping update** with frozen M (eigenvalues on the copy's fact graph), testing the
   hypothesis without training.

### Computation

- 107 s wall on 4 workers; 421 worker CPU seconds; peak RSS 0.40 GB per worker.
- Per seed:
  - reads 26–27 s (5 points, 10 path points, 2 warm-end points; each 4,096 queries, forward plus two backward
    passes);
  - two warm-start fits of 2,250 updates: 32–40 s each, 14–18 ms per update.
- No selection or calibration. Warm-start codes are saved in `runs/set-new-entities-mapping-posthoc/` (ignored by git;
  hashes in the report).
