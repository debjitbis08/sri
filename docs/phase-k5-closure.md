# Phase K.5 closure

Closed 2026-12-09 on clean evaluation revision `5253f69` in `experiment/k5-perception`.
All executions are recorded in [cost-ledger.jsonl](../runs/phase_k5/cost-ledger.jsonl).
Full tables, per-policy work, and receipt links are in
[phase-k5-closure-validation-results.md](phase-k5-closure-validation-results.md).

## Summary of verified results (`5253f69`)

- **Startup & structural gates:** 109/109 K.4/K.5 unit tests, both static
  language-independence audits (`phase_k4_core`, `phase_k5_core`), and historical
  `G-K4-1` and `G-K4-2` passed.
- **Gate seed 791:** Outcome-ranked (`4/4` solves, `7` wrong tries, `0` expensive
  errors) and action-level frontier (`4/4`, `8`, `0`) both passed full `G-K5-1`.
  All three policies passed `load`, `matched`, `ablated`, and grounded `fixed`
  (`carry: 0.5 → 0.0`).
- **Development seeds 801–804 (once each on `5253f69`, zero structural regressions):**
  - **Outcome-ranked:** `14/16` solves, `59` wrong tries, `44` expensive errors,
    **2/4 full `G-K5-1` passes** (seeds 801 and 804), `1108.8 s` pooled wall time.
  - **Previous plan:** `11/16` solves, `156` wrong tries, `136` expensive errors,
    0/4 full passes, `192.9 s` pooled wall time (`5.7×` faster than outcome-ranked).
  - **Action-level frontier:** `13/16` solves, `105` wrong tries, `94` expensive
    errors, **1/4 full `G-K5-1` pass** (seed 804), `133.8 s` pooled wall time
    (`8.3×` faster than outcome-ranked).
  - **Probes (Option A calibrated transfer checkpoint):** `load` (`toward`/`drop`),
    `matched`, `ablated`, and grounded `fixed` (`carry: 0.5 → 0.0`, `post_fit = -2.0`,
    `0` retries) passed **4/4** on all three policies (12/12 dev + 3/3 on 791).

## Deferred findings for later stages

1. **Seed 803 Layout 3 (`0/3/0`, 128-step timeout — exploration-budget allocation limit):**
   Visual ranking passed (`fixed = 0.736`, `key = 0.714`, `heavy = 0.580`, `ball = 0.156`).
   Both outcome-ranked and previous plan curiosity spent 21 of 25 plans (exhausting the
   32-step curiosity budget) on inconclusive acquisition probes at `(3,4)` and `(3,5)` before
   completing basic kinematic calibration across all 4 headings. After witnessing `EF_ACQUIRE`
   (step 84 on `heavy`) and `EF_DROP` (step 89), the controller spent the remaining 38 steps
   chasing `fixed` (`0.736 > 0.714`, unrefuted because earlier attempts at steps 56 and 77
   preceded witnessing `EF_ACQUIRE`) while spinning on uncalibrated headings. By contrast,
   action-level frontier calibrated room kinematics first and solved `803 L3` in 48 steps
   with `0` wrong tries. Addressing this requires changing curiosity's balance between
   kinematic calibration and interaction probing, deferred to a later phase.
2. **Seed 802 Layout 2 (`0/45/44`, missed by all 3 policies — unrecorded barrier trial before `EF_SET` is witnessed):**
   Visual ranking passed (`ball = -0.002` vs key shapes `0.642–0.684`), but curiosity probed
   pickup on the ball at step 37 (the nearest unprobed slot). Once carrying the light ball
   to the door before `EF_SET` had ever been witnessed (`target < 0`), `evidence.py:149`
   (`elif changed.any() or cp >= 0: return` in `role_trials`) skipped recording the failed
   carried barrier trials in `self.ep.outcomes`. Consequently `exhausted` remained `False`
   even with the sticky `ROLE_REFUTED` persistence fix in `agent.py`, leaving the agent in a
   2-step door oscillation (`44` expensive errors). Recording ungrounded carried-barrier
   exhaustion cleanly without false positives is deferred to the next phase.
3. **Quality–cost tradeoff:** Outcome-ranked curiosity improves solves (`14/16` vs `13/16`
   frontier and `11/16` plan) and reduces expensive errors (`44` vs `94` and `136`), at
   `~5.7×` the wall time of previous plan and `~8.3×` that of action-level frontier due to
   counterfactual continuation search (`~52.2M` outcome motion-edge checks across 801–804).
