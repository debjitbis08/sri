# Phase J smoke results (seed 755)

2026-12-03. Contract: [phase-j-contract.md](phase-j-contract.md); core `src/phase_j_core/` frozen at
SHA-256 `1ce694ec036d…` (commit `59e1890`). One run on seed 755. Receipts:
`reports/phase-j-smoke.json.gz` and `reports/phase-j-smoke-runtime.json`.
**Confirmation seeds 756–760 were not run.**

Tree state: `git_at_start.dirty = true` because another session's uncommitted edit to
`docs/prior-work.md` was present when the run started (removed during the run;
`git_at_end.dirty = false`). The core SHA lock and the language-independence audit passed at start, so
the code under test is the frozen core.

**Verdict: hold. 12 of 23 bars pass.**

## Pass bars

| Check | Result | Values |
| --- | --- | --- |
| C1 late ≥ 0.80, no-V2 ≤ 0.35 | PASS | full 1.00, no-V2 0.00 |
| C1 early beats controls by 0.25 | FAIL | full early 0.17 = cold, no-vocab, incompatible |
| C1 untrained collapse | PASS | untrained 0.00 |
| C2 late ≥ 0.80, no-V2 ≤ 0.35 | PASS | full 1.00, no-V2 0.125 |
| C2 early beats controls | FAIL | full 0.33; cold 0.50, incompatible 0.50, no-vocab 0.00 |
| C2 untrained collapse | PASS | untrained 0.00 |
| C3 late ≥ 0.80 | FAIL | every arm 0.00 on AlchemicalVault |
| C3 early beats controls | FAIL | all 0.00 |
| C3 untrained collapse | FAIL | full 0.00 |
| Fair MLP not better by > 0.125 (C1–3, B4, B5d) | PASS | MLP − full: C1 −0.625, C2 −0.375, C3 0, B4 0, B5d ≈0 |
| CLUTRR ≥ 0.85, full > MLP on k5–6 | PASS | k3–6 0.96; k5–6 full 0.95 vs MLP 0.90 |
| Online ECE full ≤ uncentred/uncalibrated (C1, C2) | FAIL | C1 0.0175 vs 0.0155; C2 0.0294 vs 0.0303 |
| C_confounded: full abstains, observational commits | PASS | full: decoy not identified, 0 SET rows; observational: 1 SET row |
| C_confounded target late full ≥ observational | PASS | both 1.00 (early 0.83 vs 1.00) |
| Tier B competence | FAIL | B2 1.00, B3 1.00, B4 1.00; B5c 0.125, B5d 55.5 (< 165) |
| B5a DoorKey late ≥ 0.70 + early gain | FAIL | stream 0.00, cold 0.00 |
| B5b HiddenLock late ≥ 0.70 + early gain | FAIL | stream 0.00, cold 0.00 |
| B6 retention ≥ 0.90 | FAIL | unlock 1.00; CLUTRR 0.12, AlchemyCraft 0.00, BoxPush 0.00 |
| C1 recycled ids late ≥ 0.875 | PASS | |
| P50 latency ≤ 8 ms, all tracks | FAIL | 26 tracks over; worst C3 full 821 ms |
| PI03 budget + exact round trip | PASS | max 4.19 MB |
| PI03 mid-stream continued-learning equivalence | PASS | max |Δθ| = 0.0, equal state SHA, equal episodes |
| Untrained makes inference calls | PASS | |

## Main readings

- **What held on a fresh seed:** late transfer on C1 and C2 (1.00 each, with the no-V2 ablation at
  0.00/0.125), CLUTRR composition advantage of the shared bilinear algebra over the MLP (0.95 vs 0.90 on
  k5–6), causal abstention on the confounded decoy, BoxPush/Unlock/AlchemyCraft in the stream, the
  language-independence audit, and an exact resumable checkpoint.
- **Scorer comparison:** on single-hop interactive targets the relational core matched or beat the fair
  MLP (C1 1.00 vs 0.375, C2 1.00 vs 0.625, B4 equal). Because slots whose parents separate outcomes are
  scored on parents only (both backends), this mostly reflects the shared engine plus the cases where
  entity codes still matter, not a pure scorer contest.
- **What failed:** no early-episode transfer advantage on C1/C2 (cold start learns these targets within
  16 episodes); C3's AlchemicalVault target is unsolved by every arm and is far too slow; DoorKey and
  HiddenLock scored 0 on this seed (DoorKey reached 1.00 from cold start on dev seeds 751–752);
  PickupLoc has no prompt-to-goal mechanism; SymbolicAlchemy's per-episode chemistry defeats persistent
  effect maps; B6 retention collapses for most stages when learning is frozen; calibration ECE is
  already low for both arms and the bar margin is noise-level.
- Development used seeds 751–752 only; the gap between dev (DoorKey 1.00) and smoke (0.00) is another
  sign of dev-seed sensitivity.

## Computation

Smoke: 46 jobs, 11 spawn workers, single-thread torch, float32. Wall 998.4 s, aggregate worker CPU
9,013.9 s, max worker peak RSS 439,108 KiB (per-process getrusage). C3 jobs dominate (≈ 370–630 s each).
Per-job wall/CPU, latencies and amortization are in the runtime receipt. Development tuning cost is
unmeasured (see contract §5).

Next step is the user's.
