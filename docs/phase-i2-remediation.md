# Phase I.2 remediation of the C2, B5b and C3 seed 35 failures

2026-12-03. Development work on the untracked Phase I.2 core, following
[phase-i2-regression-diagnosis.md](phase-i2-regression-diagnosis.md). This is not a
frozen contract or a confirmation result. Development seeds only (31, 33, 35, 37);
smoke seed 660 and confirmation seeds 746–750 were not used.

## Changes

All three replace the diagnosis doc's process-local interventions with general rules.

| Failure | Cause (from the diagnosis) | Change |
| --- | --- | --- |
| C2 target | A diagnostic probe on a wall refuted DEMAG for the whole scope | Repair refutations are stored with the signature of the entity they failed on, and only rule an action out for entities of the same class (`CausalLatentSCM._refute_repair`, `_refuted_repairs_for` in `scm.py`). |
| B5b | V2 discovery gated on absolute residual BCE > 0.35; 3 successes among 58 failures give BCE ≈ 0.2 even when V1 explains nothing | `v2_audit_triggered` (`scm.py`): discovery also starts when V1 leaves at least half of the mode's outcome entropy unexplained (needs ≥ 2 successes and ≥ 3 failures). Used by sleep (`agent.py`) and `audit_aliased_mode`. |
| C3 seed 35 target | `_class_sig` fell back to the full signature, colour included, when an unrefined plural witness binding claimed every static attribute; failures on a different-coloured altar never refuted the wrong setter | `_class_sig` now falls back to the universal entity-kind attribute(s): those seen on ≥ 90% as many non-focal entities as the most frequent attribute. |

test_09 (`tests/test_phase_i2_core_dev.py`) now also runs C2 at seed 31 (all
source stages and the target at late ≥ 0.75), as its name already claimed.

**Tried and removed: expiring provisional setters.** The diagnosis also blamed the
one-provisional-setter rule. Expiring an unconfirmed setter after two episode
boundaries, alone or combined with the class fix, broke C3 seed 31: it removed the
correct setter one episode before it would have been confirmed (target late
1.00 → 0.25). Counting only episodes where the setter was used and the gated
action then failed still removed it, because its first tests fail on unmet
held-ore preconditions. With the class fix alone, the wrong setter on seed 35 is
refuted through the ordinary path, so expiry is not needed. It is not in the code.

## Results (final code; logs in `reports/phase-i2-diagnosis/remediation/final/`)

Late solve rate on the target, with early AULC (episodes 1–6) in brackets.

| Curriculum | Seed 31 | Seed 33 | Seed 35 | Seed 37 |
| --- | --- | --- | --- | --- |
| C3 | 1.00 (0.33) | 1.00 (0.50) | 1.00 (0.50) | 1.00 (0.50) |
| C2 | 1.00 (0.67) | 1.00 (0.17) | 1.00 (0.83) | 1.00 (0.67) |
| C1 | 0.88 (1.00) | — | 1.00 (0.83) | — |
| C1 recycled ids | 0.88 (1.00) | — | 1.00 (0.50) | — |

Before these changes: C3 seed 35 target 0.00; C2 seeds 31 and 33 target 0.25.

Tier B continual stream, seed 37: B2–B5a 1.00, B5b late 0.83 (was 0.33),
B5c late 0.875 (was 1.00; early 0.50, was 1.00).
Unit tests: 9/9 pass (`final/unittest.txt`).

Source stages below 1.00, both present before these changes (identical on the
pre-change code in `ablations/prefix_*`):
- C3 D2_SealedAltar at seed 31: 0.50 (also in the as-handed-over run).
- C2 D1_AntipodalSlider at seed 35: 0.00.

## Ablations (one change removed at a time, C3 seed 31)

Removing the class-bound refutation or the relative V2 trigger left C3 seed 31
unchanged. Removing either
the class fallback or expiry restored seed 31, which is how the expiry
interaction was found. Logs: `remediation/ablations/`.

## B5b and B5c: effect of the relative V2 trigger

Tier B continual stream, seed 37, one change removed at a time
(`remediation/tierb-ablations/`):

| Code | B5b episodes (late) | B5c episodes (early 1–4 / late) |
| --- | --- | --- |
| All three changes removed | `[0,0,0,0,0,0,1,1,0,0,0,0]` (0.33) | 1.00 / 1.00 |
| Relative trigger removed | same as above | same as above |
| Class-bound refutation removed | `[0,0,0,0,0,0,1,1,1,1,0,1]` (0.83) | 0.50 / 0.875 |
| Class fallback removed | same as above | same as above |
| Final code | `[0,0,0,0,0,0,1,1,1,1,0,1]` (0.83) | 0.50 / 0.875 |

On seeds 31, 33 and 35 the trigger changes nothing: with and without it, B5c late is 0.375, 0.50
and 0.875, and B5b is 0.50, 0.33 and 0.83. B5c is therefore weak in the continual stream
independently of this change; the seed 37 drop is the only effect found.

At seed 37, the relative trigger causes the whole Tier B change. It lifts B5b
from 0.33 to 0.83 and costs B5c (early 1.00 → 0.50, late 1.00 → 0.875). B5c's
cause has not been investigated.

Under the diagnosis harness (`b5b-docharness/`), the trigger does what it was
meant to:

| Code | Provisional candidates | L2 trials | Rejected | Confirmed setters |
| --- | ---: | ---: | ---: | ---: |
| Before | 0 | 0 | 0 | 0 |
| After | 4 | 5 | 1 | 0 |

No setter is confirmed: as the diagnosis found, TOGGLE candidates come before the
real UNLATCH candidate and use up the trial budget. The higher B5b solve rate is
therefore not evidence of completed causal identification.

**Harness note (no memory-layout dependence).** An earlier version of this note
reported that B5b depended on memory layout. That was wrong. Runs are
deterministic. `experiments/phase_i1_contract.py:51-53` inserts its *resolved*
repository root at the front of `sys.path`. In an ablation copy whose
`experiments/` was a symlink, any script that imported that module before `src`
silently ran the repository's `src/`. This affected the Tier B ablations only;
the C1–C3 runners never import it. Those Tier B runs were redone on copies with
`experiments/` copied, and `scripts/tierb.py` now asserts which `src` it loaded.
The frozen I.1 runner was not changed.

## Computation

- Class-bound refutation: O(R·|σ|) per repair choice, for R stored refutations
  (at most actions × entity classes per scope) and signature length |σ|; O(R)
  extra RAM-only state, not persisted.
- Class fallback: O(|σ|) per call, only when witness filtering empties a signature.
- Relative V2 trigger: O(W) per mode per sleep, for W retained witnesses
  (≤ 64). When it fires it runs the existing V2 screening and L2 trials, which
  cost what they cost in `phase-i2-design.md`; at B5b it added 5 trials.

No timings are claimed here. The archived logs carry per-run expansion and
latency figures, which are nondeterministic and separate from the solve results.
Development selection cost: about 40 full curriculum or stream runs (≈ 2–10 CPU
minutes each, single-threaded), not individually timed.

## Open before freezing

1. B5c regression from the relative V2 trigger (early 1.00 → 0.50, late 1.00 → 0.875).
2. B5b setter confirmation: candidate ordering and trial budget.
3. C3 D2 at seed 31 and C2 D1 at seed 35, both pre-existing.
4. C3 early transfer is 0.33–0.50, not immediate.
