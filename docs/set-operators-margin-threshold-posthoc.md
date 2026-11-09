# Upward-hop margins and decision threshold (post hoc)

2026-11-09. Read-only diagnostics on existing scaling v1 checkpoints, 4 seeds each, with hashes verified. This
follows the [balanced exposure results](set-operators-balanced-grown8-v1-results.md) and an external checkpoint
inspection pasted by the user. There is no contract and no training. Every threshold below was chosen by looking at
evaluation data, so any pass is an oracle upper bound, not a result.

- Scripts: `experiments/set_margin_posthoc.py` and `experiments/set_threshold_posthoc.py`.
- Output: `reports/set-operators-margin-posthoc.json` and `reports/set-operators-threshold-posthoc.json`.

## What was found

**At s = 8 and d = 256, the upward hop keeps the right parent ranked first but scores it below the decision
threshold. A lower threshold recovers most of those answers without breaking empty answers. No single global
threshold passes the full gate there.**

The external inspection's numbers reproduce exactly at copies8, d = 256:

| Read | Value |
|---|---|
| True parent ranked above every other entity | 1.000 |
| Singleton returns nothing | 0.777 |
| Sibling pair gives exactly the parent | 0.996 |
| The parent's own exact code decodes to exactly itself | 0.786 |

## Margins

The upward output scale is the true parent's score from a singleton input, divided by the parent's own squared
norm, before the bias β.

| Fixture, d | Gate passes | Upward output scale, singleton / sibling pair | True parent score (median) | Strongest non-member (median) | Parents' squared code norm (median) | −β |
|---|---|---|---|---|---|---|
| base, 64 | 4/4 | 0.86 / 1.72 | +1.55 | −5.73 | 10.2 | 7.16 |
| copies4, 256 | 4/4 | 0.86 / 1.72 | +1.78 | −6.61 | 11.5 | 8.12 |
| copies4, 192 | 0/4 | 0.86 / 1.73 | +0.60 | −6.24 | | 8.09 |
| copies8, 384 | 4/4 | 0.85 / 1.70 | +1.22 | −6.54 | 11.3 | 8.36 |
| **copies8, 256** | 0/4 | 0.81 / 1.62 | **−0.77** | −5.78 | **9.3** | 8.28 |
| **grown8, 256** | 0/4 | 0.81 / 1.63 | **−0.54** | −5.57 | 9.6 | 8.26 |

- **The output scale is about the same at every scale, and it is consistent with a compromise in the mapping
  loss.** A child maps to about 0.81–0.86 of its parent's code, and the sibling pair to about twice that. A linear
  hop cannot map each sibling and their sum to the same parent code **[derived]**, and the observed scale lies in
  between. **[hypothesis]**: that the conflict sets this scale is not shown; an intervention is needed.
  - `made-in` (4 objects to 1 place) is compressed further, to about 0.62. It survives because places have large
    codes (squared norm about 20 or more).
  - The fan-out hops are above 1: `parent` 1.2–1.5, `owns` about 1.45.
- **What changes with scale is the parents' code norm, against a bias that does not move.** At fixed d = 256,
  going from s = 4 to s = 8 lowers the parents' median squared norm from 11.5 to 9.3. Meanwhile −β stays at about
  8.3. Then 0.81 × 9.3 falls below 8.3, and the parent's score goes negative.
  - 21% of parents at copies8 d = 256 have codes too weak to decode even when given exactly.
  - Leaf people and objects also fall below −β (52–54%). They are reached through fan-out hops, whose scale above
    1 keeps them above threshold.

This is consistent with the external review's candidate, the mapping-loss conflict. The reads add that the
observed output scale is about constant across scale, and that what varies with scale is the code norms relative to
a fixed bias. **[hypothesis]**: neither the conflict as the cause of the scale nor the causal chain to the failure
is established; that needs an intervention.

## Threshold shift (oracle)

The full original evaluation (scaling v1 gate, windowed sets) was rerun with the decision threshold moved from 0
to τ, which is the same as replacing β with β − τ. Results are seed means; the passing-seed count is after the
semicolon.

| Fixture, d | τ = 0 | −1 | −2 | −3 | −4 |
|---|---|---|---|---|---|
| copies8, 256: upward F1 | 0.22 | 0.57 | 0.88 | 0.97 | 0.99 |
| copies8, 256: gate | fail; 0 | fail; 0 | **fail (held-out 2-hop 0.897 < 0.90); 1** | fail; 1 | fail; 0 |
| grown8, 256: upward F1 | 0.30 | 0.65 | 0.91 | 0.95 | 0.95 |
| grown8, 256: gate | fail; 0 | fail; 0 | fail (L4 trained-adjacent 0.73); 0 | fail; 0 | fail; 0 |
| copies8, 384 (control) | pass; 4 | pass; 4 | pass; 4 | pass; 4 | fail; 1 |
| copies4, 256 (control) | pass; 4 | pass; 4 | pass; 4 | pass; 4 | pass; 4 |
| base, 64 (control) | pass; 4 | pass; 4 | pass; 4 | pass; 4 | pass; 4 |

- **Empty answers survive.** Single-hop and edge empty rejection stay at 0.99–1.00 down to τ = −3 everywhere.
  Chain empty rejection stays at 0.98 or above.
- **A lower threshold recovers the upward answers** (copies8: 0.22 → 0.88 at τ = −2, 0.97 at τ = −3). The
  passing controls keep passing down to τ = −3.
- **Below τ = −2 other reads pay.** Single-hop set F1 and length-4 trained-adjacent F1 fall (copies8 at τ = −4:
  0.90 and 0.71) as non-members cross the lower threshold.
- **The best single threshold leaves copies8 at d = 256 just short:** held-out 2-hop F1 0.897 against 0.90 at
  τ = −2, with 1 of 4 seeds passing.
- **grown8 at d = 256 stays short on length-4 trained-adjacent chains** at every τ. That is consistent with the
  coverage reads there.

So most of the s = 8, d = 256 failure is the upward hop's answers sitting just below a fixed threshold, not lost
information. The remaining shortfall is small in copies8, and larger in grown8, where coverage also contributes.

## Limits and scope

- These are oracle thresholds and post hoc reads. A threshold chosen on evaluation data is not a decoder the
  system has.
- Picking the top-scoring entity is not an alternative, as the external review notes: it always returns
  something.
- No intervention tests the mechanism.
- Possible directions, any of which is the user's decision and would be contracted:
  - a per-relation or learned threshold;
  - normalised codes;
  - a mapping target that does not conflict on merges.

## Computation

- Margin read: 28 checkpoints in 38 s on 4 workers.
- Threshold sweep: 20 checkpoints × 5 thresholds, full evaluation each, in about 4 minutes on 6 single-threaded
  workers.
