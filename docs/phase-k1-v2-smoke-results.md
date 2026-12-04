# Phase K.1-v2 smoke results (seed 775)

Contract: [phase-k1-v2-contract.md](phase-k1-v2-contract.md), core `6232f6a2…`, frozen at commit `06efab0`. Run
2026-12-04: `.venv/bin/python experiments/phase_k1_v2_contract.py --mode smoke --workers 6`. Receipts:
`reports/phase-k1-v2-smoke.json.gz` (mtime=0) and `reports/phase-k1-v2-smoke-runtime.json`. Architecture gates
G1–G5 pass (14.7 s). Confirmation seeds 776–780 not run.

**Result: 7/10 bars. Verdict: hold.**

| Bar | Result | Smoke value | Pre-registered |
|---|---|---|---|
| B1 S1 multi-crate | **FAIL** | full S1 late 0.67 (two-crate late 0.33); untrained 0.00 | likely pass |
| B2 S2 first-episode transfer | PASS | first 0.75 vs cold 0.00 / no-analogy 0.00; PAR-2 ratio 0.57 / 0.64; late 1.00 | likely pass |
| B3 zero-train | PASS | 0.92, 0 optimizer steps; untrained 0.00 | likely pass |
| B4 S3 overrides vs rigid | PASS | full late 1.00 / 1.00 / 1.00; rigid 0.00 on all | likely pass |
| B5 S3 synergy | PASS | PAR-2 ratio 0.59 vs cold, 0.50 vs LRTA*; S3b no-sweep solve 0.33 vs full 0.92 | coin flip |
| B6 S4 retention | PASS | full S4 1.00 / 1.00; composition 1.00 vs naive-EWC 0.54; destructive S4 0.00 | likely pass |
| B7 MLP parity + composition | **FAIL** | late-solve gaps 0.00 on all stages; composition full 1.00 vs MLP 0.88 (gap 0.12 < 0.15) | coin flip |
| B8 latency | **FAIL** | max P50 6.9 ms, max P95 13.9 ms; sweeps ≤ 16; seed wall 28.6 s | expected fail |
| B9 PI05 | PASS | max 2,294,776 bytes; exact round trips; mid-stream max |Δθ| = 0 | pass |
| B10 gates and locks | PASS | G1–G5 pass, locks hold, untrained inference > 0 | pass |

## Notes

- **B1.** Full-arm S1 solved [0,0,1,0,1,0,1,0,1,0,1,1]: every two-crate episode (odd index) fails except the
  last. The MLP arm has the identical pattern, so the failure is in the shared kinematics and planning, not the
  scorer. On dev, S1 late was 1.00 on 771, 772 and 774 and 0.83 on 773. The cause was not investigated on this
  seed.
- **B7.** The parity half passes. The composition gap matches the dev spread (MLP 0.71–0.94).
- **B8.** As pre-registered. Steps are dominated by 96-expansion NumPy A* searches and alignment updates (see
  the dev notes).

## Cost

Total wall 43.5 s (gates 14.7 s, 12 jobs 28.6 s), aggregate worker CPU 149.1 s.

Next step is the user's (776–780 untouched).

## Closure (2026-12-04)

K.1-v2 is closed at the smoke hold. Confirmation seeds 776–780 stay unused, following the program rule (I.2, J
and K.1 v1 also closed at a smoke hold without confirmation). B8 is deterministic, and B7's composition gap
matches the dev spread.

**B1, likely cause (read from the code, not traced on any seed).** When no contact has been seen with
`beyond_empty = 1`, `_effect_pattern` (`src/phase_k_v2_core/api.py`) reuses an observed contact from
`beyond_empty = 0` whose partner did not move. One bump into a crate standing against a wall therefore predicts
every crate as immovable. The prototype is then marked seen, so novelty exploration does not retry it. This fits
the S1 pattern (two-crate episodes fail until episode 11) and S4_S1 = 1.00 after a push effect had been
observed. A fix belongs in the next core, not in the frozen one.

What K.1-v2 established out of sample: G1–G5 pass, including alignment on a signed axis (d = 1) and on a
relational graph (d = 0); B2–B6 and B9 pass on seed 775; the K.1 v1 failures B2–B5 now pass.
