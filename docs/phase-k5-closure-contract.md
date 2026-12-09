# Phase K.5 closure contract addendum

Frozen before code modification, 2026-12-09. Addresses the four blockers
diagnosed from the frozen `fc60fde` development validation receipts
([validation results](phase-k5-development-validation-results.md)) using
domain-independent mechanisms and calibrated probe evaluation.

## Scope and seed hygiene

Debug and verify all changes exclusively on unit fixtures, both static
language-independence audits, historical `G-K4-1` and `G-K4-2`, and gate
seed 791. Do not run development seeds 801–804 or smoke/confirmation seeds
until seed 791 and all unit/audit/K.4 gates pass cleanly and are approved
on a clean commit. Record every execution in `runs/phase_k5/cost-ledger.jsonl`.

## Core mechanisms (1)

1. **Scale-relative dispersion floor for small-sample load intervals (`evidence.py`):**
   In `Model.interval()`, replace the unregularized sample standard deviation
   `s = sqrt(M2 / (n - 1))` with `s_eff = max(s, 0.05 * max(|mu|, 1e-6))`.
   This is a domain-independent 5% relative dispersion floor that prevents
   small-sample (`n = 4`) variance collapse from falsely vetoing in-distribution
   light items (e.g. seed 803's `[0.9772, 1.0182]` interval), while preserving
   exact outlier rejection for heavy decoys and adding zero extra state,
   checkpoint bytes, or asymptotic cost (`O(1)`).
2. **Decouple barrier-exhaustion release from full kinematic identification and persist exhaustion (`agent.py`):**
   Set `exhausted` when `held >= 0 and not truncated and barrier.any() and self.ep.trials.size > 0 and np.any(self.ep.outcomes[:, 0] == E.held_id(p))`
   without requiring `ag.kin.identified(s)`. When `exhausted` holds and no
   `MUTATE` option remains in the full reachable option table, record
   `ROLE_REFUTED` for the held entity under the current guard so stepping
   away from a blocked barrier cell to find a free drop cell does not
   re-enter `MUTATE` on the same barrier. Also route `exhausted` (not only
   `rejected`) to `release_calibration` when no witnessed `RELEASE` option
   exists.
3. **Restrict provisional `RELEASE` options to witnessed drop operators (`planning.py`):**
   In `provisional_options()`, emit `RELEASE` options only when
   `bound[a] == PL.EF_DROP` rather than for every unbound `bound[a] == 0`
   action. Uncalibrated release discovery stays in `release_calibration()`,
   preventing tie-breaking on raw action index `0` from executing translations
   as provisional drops.

## Calibrated transfer checkpoint for probes (Option A)

Free-choice transfer episodes (all 4 layouts) and retention episodes remain
unchanged and start from the uncalibrated post-preparation checkpoint `blob`.
Only the load probe (all 5 arms), the fixed probe, and `checkpoint_trace_audit`
start from a calibrated transfer checkpoint `probe_blob` produced once per
seed from `blob`:

- Construct a neutral 9 × 9 calibration room in `PerceptionRun.transfer_calibration()`
  using `transfer_schema`, an independent RNG substream (`domain = 5`), no door
  or goal, one neutral dummy item, and `load_mode = 1` (ablated load, zero load
  readings).
- Run a deterministic scripted calibration trajectory `calibrate_transfer_schema()`
  through the ordinary observation interface with `train = False` (verifying
  `numeric_stats_unchanged` for `model.values` and `model.index`), witnessing
  all 4 headings, forward/backward motion, and dummy pickup/drop (`EF_ACQUIRE`,
  `EF_DROP`) in the transfer schema.
- Export `probe_blob` via the existing numeric serializer and restore those
  exact bytes for every load/fixed probe arm and `checkpoint_trace_audit`.

## Computation

Core changes (1a–1c) add `O(1)` time and `0` persistent bytes. Option A adds
one fixed ~28-step calibration episode per seed (`O(1)` relative to the 128-step
free-choice episodes), recorded as its own named phase `probe_calibration` in
the separate runtime JSON.
