# Co-adaptive fold-in v1 (contract)

2026-11-10. Frozen when committed with `experiments/set_coadaptive_fold_in.py`. Follows
[multi-step fold-in v1](set-multistep-fold-in-v1-results.md) and
[partial code resets v1](set-extensible-base-v1-results.md). The user chose this direction ("let's try the
co-adaptive fold-in"). The design decisions below were made without a further review round, and the contract says
where.

## Background

- With the operators, β and old codes frozen, fold-in of a ninth copy from random codes is not placed under v1's
  loss (P1 0.69–0.72) or under chain training (0.72–0.74). The binding quantity is gain × norm² on new people codes.
- In base training a converged base re-acquired a copy reset to random codes. With everything still training, the
  loss returned to its range within a few hundred updates, and the copy ended as accurate as the others.
- So placement may need the rest of the system to move with the new codes. The cost is that old answers can now
  change through the shared operators and β, not only through new rows of E.

## Question

If the operators (bases B and weights α) and β train together with the new codes, under rehearsal of old queries,
is the new copy placed and joined? And are old answers kept within v1's retention criterion?

## Setup

v1's main condition: the plain copies8 base (seeds 450–453, d = 384, std loss, bias decoder, the base's calibrated
τ_r), the `detached` ninth copy (86 entities), told all, the frozen geometry-v1 gates, v1's loss (BCE plus the
detached mapping term), and v1's initial new codes (stream `[2090, seed, 0, 0, 0]`).

**Arms.**

| Arm | Trainable | Queries | Updates (verdict / extended) | Role |
|---|---|---|---|---|
| `ops-interleaved` | new codes, B, α, β | uniform over all 9 copies (base training's distribution) | 18,000 / — (2,250 read too) | **main** |
| `ops-v1replay` | new codes, B, α, β | v1's: 8/9 new copy, 1/9 old | 2,250 / 9,000 | does v1's light rehearsal suffice? |
| `all-interleaved` | every parameter, old codes included | uniform over all 9 copies | 18,000 (2,250 read too) | reference: the base continues training with the copy added |
| v1 `fold-in` | new codes | v1's | v1's records | frozen reference, reused |

- **Exposure:** the verdict budget is matched on new-copy queries, 128,000 in every arm (v1's exposure). Under
  uniform copies the new copy receives 1/9 of queries, so it needs 18,000 updates for the same exposure. Old
  queries outnumber new ones 8 to 1, as in base training.
- **Optimizer:** Adam, lr 10⁻³ for every parameter (the base recipe), with fresh moments. The base's optimizer
  state was not saved. **Decision without review:** no smaller rate for shared parameters. The early updates of a
  fresh Adam move each operator entry by about lr regardless of gradient size, which can disturb old answers at
  the start. The 2,250 read in the interleaved arms shows that.
- **Thresholds** τ_r stay as calibrated on the base. β trains and can absorb a global shift.
- **Query stream:** `[2099, seed, arm index]`.

## Evaluation

v1's `evaluate`, with the system as it is after the fit: new operators, new β and new codes, plus old codes where
they moved. The pre-introduction predictions come from the original base, as in v1. So:
- **R** counts every change to unaffected old answers, whether it comes through new rows or through moved
  operators, β and old codes;
- **T and C′** read the frozen gates on response profiles computed with the moved operators, standardized by the
  moved system's own statistics over old entities. This tests whether type transfer survives operator movement.

The outcome function is v1's: **not placed**, **placed, with interference**, **placed singly**, **placed, not
typed**, **new entities join**. The same ≥ 3 of 4 seeds must pass jointly. Verdicts are named for `ops-interleaved`
(at 18,000) and `ops-v1replay` (at 2,250). `all-interleaved` and the extra snapshots are described with the same
function.

Added reads:
- **Change split:** among changed unaffected old queries, those whose new answer contains a new entity
  (intrusion) and those that do not (drift).
- **Chain interference** (from the extensible-base study).
- **Projection gain and margins** for new people (from the mapping post hoc).
- **Parameter movement:** relative change in the materialized M_r per relation, ‖M′ − M‖ / ‖M‖; the change in β;
  and, in `all-interleaved`, the median relative change of old codes.

## Expectations recorded before the run

- **[familiar] Complementary learning systems** (McClelland, McNaughton and O'Reilly 1995). Focused training on new
  items in a distributed network causes catastrophic interference, and interleaving with old items avoids it. This
  predicts that `ops-v1replay` damages old answers more than `ops-interleaved`.
- **[abstract and secondary] McClelland, McNaughton and Lampinen 2020.** New items consistent with known structure
  can be integrated quickly. Interleaving only similar old items (similarity-weighted interleaved learning) can
  suffice. Not used here; uniform interleaving is the simpler form.
- **[abstract] Chaudhry et al. 2019.** Joint training on new data plus a small replay memory is a strong continual
  learning baseline. Here the replay is exact and generated from the stored graph (oracle memory), not a small
  memory.
- **[hypothesis]** Placement follows the base-training recovery: P1 passes in the interleaved arms. Retention is the
  open question. Uniform rehearsal covers single hops on sets of up to 8, and the operators can drift on the chain
  inputs that are not rehearsed.
- **[derived]** In `ops-*`, old codes are fixed, so an old single hop can change only through M_r, β or new rows.
  In `all-interleaved`, every route is open.

## Prior work

Searches 2026-11-10, standard web search: "McClelland McNaughton Lampinen 2020 integration of new information
complementary learning systems similarity-weighted interleaved learning"; "Experience replay for continual
learning Rolnick 2019 tiny episodic memories Chaudhry". Shared notes are in [prior work](prior-work.md).

- **Interleaved training** is the standard continual-learning remedy (rehearsal or experience replay). Fine-tuning
  shared parameters with joint replay is the established baseline. This design is that baseline, applied to
  entity introduction with exact oracle replay. As a method it adds nothing new.
- **SWIL** ([McClelland et al. 2020](https://escholarship.org/uc/item/51d2044x)) **[secondary: later papers'
  summaries]**: interleaving only old items similar to the new ones needed about 40% fewer old-item presentations
  in a small setting. This is a cheaper alternative, left for later.
- **Tiny episodic memories** ([Chaudhry et al. 2019](https://arxiv.org/abs/1902.10486)) **[abstract]**: experience
  replay beats specialized continual-learning methods at small cost.
- **Internal:** rehearsal handled forgetting across languages on the number line (Part D). In the reset study, a
  copy reset in a converged base recovered quickly with everything training.

**What this adds.** As a method, nothing new. It is the needed internal comparison: whether the core can absorb a
new copy when it is allowed to move, and what that costs old answers under oracle rehearsal.

**Known failure modes:**
- Catastrophic interference under focused training (`ops-v1replay` shows it).
- Drift on unrehearsed inputs (chains and large sets): read by R and the change split.
- Fresh-optimizer shock: read at 2,250.

## Computation

**Per update:** v1's forward cost plus gradients for the bank (K d² = 0.59 M parameters, R × K weights) and β. In
`all-interleaved` the gradient also covers the full table E (774 × 384). Base training measured 13 ms per update
alone and 29–45 ms with 5 workers sharing the CPU. This study is estimated at about 35 ms with 4 workers.

**Fits:** 4 seeds × (18,000 + 9,000 + 18,000) = 180,000 updates, about 6,300 CPU s, plus evaluation at about 15 s
per snapshot for 24 snapshots. In all, about **6,700 CPU s, roughly 30 minutes on 4 workers**. Cap 2 hours.

**Storage per snapshot:** new codes (132 KB), the bank and α (2.4 MB), β, and in `all-interleaved` the old codes
(1.1 MB). 24 snapshots come to about 70 MB, in `runs/`.

**Selection:** none.

## Scaling

- Co-adaptation costs a full-model update per introduction step, O(q (n d + d²)) per query, the same as base
  training. Rehearsal holds 8 old queries for each new one, so the cost of each introduction grows with the amount
  of old knowledge that must be rehearsed. This is the CLS cost that SWIL-style selective rehearsal would reduce.
- Repeated introductions are not tested here (one step).

## Limits

- Oracle rehearsal (exact, generated from the stored graph); one introduction step; detached, told-all only.
- Fresh Adam moments, and one learning rate.
- τ is not recalibrated.

## Outputs (planned)

- Runner: `experiments/set_coadaptive_fold_in.py`.
- Reports: `reports/set-coadaptive-fold-in-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Records: `runs/set-coadaptive-fold-in-v1/done/`; rerun to resume.
- Smoke run (`EV_SMOKE=1`, seed 450, short budgets) before the freeze: mechanics and timing. The evaluation of the
  unmoved system must reproduce v1's stored random-code read.
- **Smoke result (2026-11-10):** with v1's random-code codes and the unmoved operators, the evaluator reproduces
  v1's stored P1, T and both retention fractions exactly. The first attempt compared against the fold-in
  initialization, which is a different stream from v1's random-code arm; that was a bug in the check, and it was
  fixed. Measured 55–60 ms per update with 3 workers sharing the CPU, against the 35 ms estimate. Evaluation takes
  about 12 s per snapshot, and peak RSS is 0.76 GB. The revised total is about 180,000 × 0.055 ≈ 9,900 CPU s,
  roughly 45 minutes on 4 workers. The cap was raised to 3 hours.
