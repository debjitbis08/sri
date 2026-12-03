# Phase I.2 regression diagnosis

2026-12-03. Diagnostic investigation of the untracked working implementation;
not a frozen experiment or confirmation result. Core code was not changed.
The interventions below are process-local overrides, retained with the evidence.

## Findings

| Case | Reproduced late solve | Isolated intervention | Late solve after intervention |
| --- | ---: | --- | ---: |
| C2, seed 31 | 0.25 | Do not activate a diagnostic motif on a non-goal entity | 1.00 |
| B5b, seed 37, after the original preceding Tier B stages | 0.333333 | Permit latent auditing of sufficiently observed non-focal discrete modes despite low residual BCE | 0.833333 |
| C3 target, seed 35 | 0.00 | Expire an unconfirmed setter after two episode boundaries | 1.00 |

These establish causal contributions to the observed failures. They are not
production fixes: the C2 restriction is narrower than a general applicability
test, the B5b override does not complete setter confirmation, and the C3 expiry
bound is a diagnostic choice rather than a validated search policy.

## C2: a wall poisons repair identification

`CausalLatentSCM.maybe_activate_motif_on_diag_zero()` in
`src/phase_i2_core/scm.py:1831` recognizes the diagnostic action, resolves the
front entity, and transfers the source diagnostic motif. It does **not** check
whether that entity belongs to the gated operator's applicable target class.
Unlike the adjacent aliased-failure path, it has no goal/learned-effect target
check.

In seed 31, target episode 1, zero-based steps 36–40:

1. INSPECT faces the wall at `(2,2)` from `(2,3)`. A zero return activates a
   diagnostic-repair hypothesis on wall entity 4.
2. WAIT is tried as a repair; the wall still gives no diagnostic ping.
3. DEMAG is tried next; the wall still gives no diagnostic ping.
4. The filter rejects both actions into the **scope-wide** `_refuted_repairs`
   set (local actions 3 and 5). Local action 5 is the real DEMAG action.

The diagnostic filter's rejection at `scm.py:1564` is valid only for an
applicable diagnostic target. Here, failure on a wall permanently disqualifies
the real repair for crates. The final target scope has no latent specifications.
Later episodes plan pushes without a magnetism guard. Late successes are
exactly episodes 12 and 16, the two late episodes with both crates initially
unmagnetized. The other six late episodes jam.

The `diag_target` intervention changes only the diagnostic-motif activation
entry point, refusing non-goal targets. It preserves the two source result
sequences and produces 14/16 target solves, with all eight late episodes solved.
A safer general remedy is to bind diagnostics and repair rejection to the
learned target class and evidence stratum; a failed probe on an inapplicable
object must not refute the action globally.

The initially suspected cached-plan invalidation issue is **not the cause of
this reproduction**: an override clearing plans on decreasing latent beliefs
leaves the episode results unchanged. There are no target latents left during
the late jams.

## B5b: imbalance suppresses discovery before L2 can run

The complete preceding sequence B1 → B2 → B3 → B4 → B5a was run with the I.2
agent substituted into the existing I.1 runner. B5b reproduces
`[0,0,0,0,0,0,1,1,0,0,0,0]`. B3 and B5a both solve every episode.

The non-focal door-overwrite mode is slot 63, local action 4 (raw TOGGLE=5).
Its final counters are `n_pos=3`, `n_neg=88`; its retained witness set contains
3 positives and 58 negatives. All 61 retained witnesses satisfy the required
V1 witness predicate. `ConceptInventor.audit_mode()` returns residual
`BCE=0.1961452800` and `delta_MDL=0`.

`PhaseI2CoreAgent._run_sleep_consolidation()` at `agent.py:808` invokes V2
discovery only when `BCE > 0.35`. The same threshold is checked again in
`scm.py:2249`. The early door audit occurs with only one positive and exits at
`scm.py:2287`; once more positive evidence arrives, the failure-heavy sample
has too little average entropy to pass the outer gate. Repeated failures make
the mostly-failing predictor look good, even though the hidden condition is
necessary for solving the task.

Observed consequence: **zero provisional candidates, zero trials, zero
setters** across B5b. This is not a failed Bayes-factor confirmation test: the
test never starts. On the exact saved end state, forcing the V2 audit's input
BCE to 0.7 immediately produces four candidates, including raw UNLATCH=6.

Replaying B5b from its saved pre-stage state with a BCE floor of 0.351 for
non-focal discrete modes with at least two positives and three negatives
changes the sequence to `[0,0,0,0,0,0,1,1,1,1,0,1]` (late 5/6). It starts five
trials and rejects one wrong candidate. It still confirms no setter: two
TOGGLE-based candidates precede the real UNLATCH candidates, which receive no
trials within this budget. Thus low-entropy suppression is a demonstrated
bottleneck, with candidate ordering/duplicate parity hypotheses a remaining
confirmation limitation. Raising solve rate here is not evidence of completed
causal identification.

A general remedy should audit persistent conditional failure on task-relevant
operators independently of prevalence-weighted BCE, while preserving V1
conditioning, contact checks, and randomized confirmation. Candidate scheduling
also needs explicit accounting for budget spent on wrong alternatives.

## Seed 35 C3: a stale reversed setter monopolizes exploration

All three source stages reproduce late solve 1.00; the target times out in
all 16 episodes. D3's overall source solve rate is only 0.40, so its late
1.00 must not be read as perfect source acquisition throughout training.

At target episode 2, step 46, TOGGLE is tried against the altar while holding
purified matching ore. This produces the wrong transferred hypothesis:

- gated action = TOGGLE (local 0), gated entity = altar;
- setter action = INFUSE (local 5), setter entity = seal switch;
- `gated_slot_id=-1`, `provisional=True`.

The actual environment requires TOGGLE at the switch and INFUSE at the altar.
Executing INFUSE at the switch is silent and ineffective, but the provisional
filter raises its hidden-state belief to 0.98. No target episode actually
unseals the altar in the baseline trace.

Two defects keep the wrong hypothesis alive:

1. **Target class falls back to a color-specific full signature.**
   `_class_sig()` (`scm.py:1348`) removes mutable and witness attributes, then
   returns the original signature when nothing remains. Here the transferred
   plural witness binding includes `{0,3,4,5}`, including the type and color
   channels. The stored altar class becomes
   `((0,6),(3,1),(5,0))`; episode 3's otherwise eligible failed probe becomes
   `((0,6),(3,0),(5,0))`. Contact is true and predicates `{0,1}` hold, but the
   changed color prevents `is_same_target` from reaching the refutation branch.
   Episode 5 similarly has color 2. Later matching-color attempts have raw ore
   or tools, so V1/held-mutation checks prevent refutation there.
2. **One provisional setter blocks replacement.** The exclusivity rule at
   `scm.py:1993` permits replacement only after the new gated action is already
   classified `STATE_TOGGLE`. INFUSE has never succeeded, so remains UNKNOWN.
   The incorrect provisional specification survives all 16 target episodes.

The `expire_provisional` intervention removes still-provisional setters after
two episode boundaries, clears their belief/slot references, and retains the
tried-candidate history. All source episode outcomes and step counts remain
identical. Target results become `[0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1]`: late
1.00, early 0.00. This isolates the stale-hypothesis trap; it does not establish
the desired early-transfer result.

There is also a concrete preparation defect. In target episode 4, the agent
holds correct ore 4, but a route to basin 7 begins with PICKUP, exchanging it
for tool 6. Subsequent DIP attempts therefore cannot purify the witness. The
position-only prep goal does not preserve the selected held resource
(`explorer.py:580`, calls at approximately 1102/1118). Restricting prep search to
locomotion raises late solve only to 0.25, so this is a contributing problem,
not a sufficient explanation of the complete failure. The fallback pickup
penalty at `explorer.py:1655` does not constrain these generated prep routes.

The user's historical ablation shows removing that penalty restored seed 35
to late 0.875. This is consistent with changing the discovery trajectory into
or out of the trap; it does not show that pickup suppression itself is the only
defect. Repair should address stable class identification, bounded/fair
provisional-hypothesis search, and preservation of acquired witnesses in prep.

## Evidence, scope, and cost

Evidence is under [reports/phase-i2-diagnosis](../reports/phase-i2-diagnosis/).
`mechanistic-checks.json` records the checkpoint queries above; compressed
step traces retain actions, explorer branches, and latent changes.
`historical-scratchpad/` preserves all provided text logs and Python runners.
Those historical logs lack complete runtime/source receipts. The reported
handoff baselines 1.00/0.833 have no logs and remain unverified. The shadow
reconstruction is not proven byte-identical to the handoff. Consequently this
report diagnoses current failures, not a proven regression against a frozen
I.2 baseline.

No core files, README, contracts, or historical frozen artifacts were edited.
No confirmation seeds were used. The current test named
`test_09_tier_a_c1_c2_c3_dev_competence` actually executes C1 and C3, not C2;
the historical test pass does not cover this C2 failure.

Reproduction from the repository root, with `PYTHONPATH=.`,
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `.venv/bin/python`:

```text
reports/phase-i2-diagnosis/scripts/i2_diag.py c2 31
reports/phase-i2-diagnosis/scripts/i2_diag.py c2 31 diag_target
reports/phase-i2-diagnosis/scripts/i2_diag.py c3 35
reports/phase-i2-diagnosis/scripts/i2_diag.py c3 35 expire_provisional
reports/phase-i2-diagnosis/scripts/i2_baudit.py b5b 37
reports/phase-i2-diagnosis/scripts/i2_breplay.py
reports/phase-i2-diagnosis/scripts/check_i2.py
```

These are archived diagnostic scripts, not benchmark runners. They write
temporary checkpoints in `/tmp`; run `i2_baudit.py` before `i2_breplay.py`, and
both base `i2_diag.py` runs before `check_i2.py`. The trace runner's full Tier B
attempt stopped at B5d because its instrumentation assumed a focal entity;
B5b had already completed and its result was independently reproduced by the
audit run, which intentionally stops immediately after B5b.

For T transitions, tracing adds O(T S) storage for serialized state size S;
branch profiling adds work proportional to executed Python calls. Diagnostic
target filtering costs O(G) per activation for G goals. Provisional expiry
costs O(L + L_e(M+B)) per boundary for L specifications, L_e expirations, M
operator slots and B belief entries, with O(L) additional age state. The BCE
override adds O(1) eligibility work per mode but can trigger the existing
trajectory/candidate scans and extra trials; it does not make those free.
Core training, synthesis, and search retain the bounds in `phase-i2-design.md`.

`runtime.json` separates nondeterministic timing from scientific outputs and
records source hashes, revision/dirty status, environment, and all 15 run
attempts, including rejected hypotheses and exploratory seeds. Captured
whole-run measurements sum to at least **589.88 process-run wall seconds /
589.66 CPU seconds**. This is a lower bound on investigation cost: target-only
profile timings are listed separately, one aborted trace has no elapsed-time
receipt, and manual checkpoint inspection was not comprehensively timed.
Concurrent process wall times are not elapsed session time. Peak RSS is Linux
per-process KiB, not whole-job peak. No inference speed claim is made.

Additional exploratory data: C2 seed 32 reached late 0.75; C1 seed 35 reached
1.00; cold B5b seed 35 reached 1.00. These are separate conditions and do not
substitute for the requested C2 seed 31 / continual B5b seed 37 reproductions.
The tested spatial-contact override leaves C2 seed 32 outcomes unchanged and
is not supported as the cause here.
