# Phase K.5 Agent Design

**Design for review.** Baseline revision `1a82236b86f915a508a102d38d4166a980330aa0`.
Implementation and execution follow review of this document. The
[world and gate contract](phase-k5-world-gate-contract.md), world generator,
familiar trajectories, transfer layouts, probes, budgets, evaluator, scoring
criteria and [baseline receipt](../reports/phase-k5-baseline.json) are frozen.
Use a new agent and separate runner. The historical runner remains reproducible.
The first question is whether a visual ranking changes what the agent tries, and
whether interaction then changes what it carries to a goal-relevant target.

## Prior work and prediction

Mean-prototype cosine is a fixed-metric prototype classifier with one positive
role prototype. This phase uses a shared planner to turn its ranking into a
policy. The contrast and load probes are applications of interactive perception.
Retain cheaper comparisons with a flat prior and with cosine plus the same
planner but without the load check. Nearest-exemplar cosine remains a
historical readout. The earlier result already predicts useful shape ordering
and visual confusion among same-shape candidates. It gives no prediction that
the planner can ground a scrambled actuator quickly enough for either probe.
Mean cosine can also fail under view or domain shift. A small-sample load
interval can reject legitimate outliers or accept incompatible objects when
familiar loads vary widely. The shared notes record the literature and the
limits of these transfers. [Prior work](prior-work.md#2026-12-09--k5-agent-design)

## Observations and fitting

The agent receives opaque numeric entity IDs, discrete attributes, positions,
relations, focal row, raw action rows, goals, flags, reward, unit appearance
rows, and the optional load array. It observes the raw action actually executed,
including when an intervention overrides its choice. The evaluator keeps
canonical operations, object roles, door labels, fixation, actual mass,
layout indices, and probe modes. A forced transition uses the existing
`select → force(raw) → observe` path. Its raw ID carries the same information as
a raw ID selected by the agent.

Use the existing S1 preparation and four 64-step familiar trajectories, each
once per checkpoint. Learn a load and appearance model for the numeric
carried-role coordinate associated with the observed contrast:

1. Match an empty-handed trial and a carried trial by episode, executed raw
   action, observation-grounded target identity, and the target's pre-action
   opaque state signature. An unchanged empty-handed outcome paired with a
   changed carried outcome establishes positive evidence for that carried
   entity. Detect the target change in the observed attribute rows or
   relational effects. Match pose and contact applicability so a failed
   action elsewhere supplies zero contrast evidence. Once established,
   unchanged outcomes with another carried object in the same context can
   refute its local role assignment. An empty-handed success invalidates the
   carry requirement for that context.
2. Buffer the appearance at the first successful acquisition of that entity,
   immediately before execution, and the first finite load in the corresponding
   post-acquisition observation if present. Identify acquisition by adding
   a focal-to-entity possession relation consistent with the observed position
   change. Admit each buffer only after its positive contrast. Count at most
   one appearance and one load per confirmed entity per familiar episode.
   Repeated pickups, repeated views, and carry-only observations contribute
   zero additional independent examples. Discard unresolved buffers after
   preparation. Use the same four appearance examples as the frozen cosine
   readouts, and verify provenance by comparing example rows and steps at the
   evaluator. Model fitting consumes the observed history, with evaluator
   annotations used only to check the match.
3. For each positive unit feature vector \(f\), accumulate \(S\gets S+f\)
   and \(n_f\gets n_f+1\). Set \(u=S/\lVert S\rVert_2\) when the sum has a
   nonzero norm. Define \(v_i=\operatorname{clip}(u^\top f_i,-1,1)\).
   If the prototype is undefined, report that status and use a constant zero
   prior. The fit uses all \(D\) coordinates directly.
4. For the admitted first load reading \(x\), use the one-pass sample
   mean and centered sum of squares
   \[
   m\gets m+1,\quad \delta=x-\mu,\quad
   \mu\gets\mu+\delta/m,\quad M_2\gets M_2+\delta(x-\mu).
   \]
   For \(m\ge 2\), use a two-sided 95% Student-t prediction interval for one
   new reading,
   \[
   [\mu-h,\mu+h],\qquad
   h=t_{0.975,m-1}\sqrt{\max(0,M_2)/(m-1)}\sqrt{1+1/m}.
   \]
   Fix 95% before execution as a conventional prediction level, with
   critical values for degrees of freedom 1, 2 and 3 of approximately
   12.706204736, 4.302652730 and 3.182446305. Use these constants for this
   preparation budget. With fewer than two readings, leave load unresolved.
   A zero-width interval is uninformative for this finite-sample design and
   disables load rejection with a logged reason. The interval models the
   variability of a single held-object observation, under independent,
   approximately normal familiar measurements. Its purpose is a decision
   rule, with empirical coverage unestablished. Use the same rule for all arms
   that consume load.

Freeze the learned visual and load statistics after the four familiar rooms.
Transfer observations can update episode-local evidence and ground operators
but contribute zero prototype or load-model updates. Use the same
post-preparation checkpoint for all arms and counterbalanced layouts.

## Episode evidence and score updates

Obtain the potential target of an executed action from the pre-action
relational applicability and contact model. Update the scene only after
receiving its actual successor. Record whether the executed raw action's
current relational interpretation is grounded. Changes in pose, opaque
attributes and observed relations are distinct effects.

- **Acquisition success.** Empty possession becomes possession of the
  pre-action target. Set confirmed carriability for that target in this
  observed context. Associate the first finite load reading in this carry
  segment with that entity. If the first post-acquisition observation has
  no reading, leave the load unresolved for the immediate decision and
  accept the first finite reading if one arrives later. Hold the first
  reading for the segment so per-view noise cannot undo a decision on the
  next turn. Missing readings contribute zero evidence and use a separate
  presence bit.
- **Load contradiction.** With the load rule enabled, a first reading
  outside the frozen interval refutes role compatibility in this episode
  for that entity and its current observed intrinsic state. The refutation
  survives release and position changes. Clear it on a relevant observed
  intrinsic state change or episode reset. A compatible reading leaves the
  visual score in effect. Carrying, compatible load and releasing supply
  zero positive causal role evidence.
- **Grounded failed acquisition.** Require empty hands, a unique visible
  target at the predicted contact, a valid contact and other modeled
  preconditions, an observed execution of a grounded acquisition operator,
  and unchanged empty possession with unchanged target state. Store a local
  veto keyed by entity ID, acquisition operator coordinate, intrinsic target
  state and applicability context, using exact numeric equality. Equivalent
  supporting poses with the same contact and preconditions share the veto.
  A changed target state, a changed applicability fact or a newly observed
  successful acquisition can supersede it. Motion into an occupied cell,
  wrong target, full hands, and an unresolved raw action stay out of this
  update.
- **Unresolved attempt.** If binding or target is ambiguous, record the
  raw action and its unchanged outcome in the operator calibration history.
  Suppress exact replay of that uninformative state/action during exploration.
  Keep the candidate's carriability unresolved. A raw action with several
  surviving interpretations can only produce a candidate-level failure when
  all surviving applicable interpretations identify acquisition of the same
  target. Do not use the evaluator's force call to resolve ambiguity.
- **Role trial.** An observed unsuccessful transported trial becomes local
  context evidence against the carried role only after the same target/action
  contrast has established the carry requirement. Prevent identical failed
  commits from repeating via the same tried-context mechanism in all arms.
  A trial remains unresolved when its context lacks a valid contrast.

The numeric carriability readout is 0 after a grounded veto, 1 after confirmed
acquisition in the applicable context, and 0.5 while unresolved. Define the
planner/readout score \(s_i=v_i\) with appearance on, or \(s_i=0\) with it off,
unless applicable failure, load or role-refutation evidence rejects the
candidate. For a rejected candidate, return \(s_i=-2\), outside the cosine
range, and make the corresponding option ineligible. The score is ordinal. Other candidates retain their own
scores and eligibility. Expose scores by observation row. Readouts neither
execute actions nor mutate evidence. An outlying heavy load and a compatible
light load thus produce different immediate scores if the interval separates
them. The two mass conditions have identical pre-pickup scores within each
visual policy.

## Planner integration and shared action capabilities

Use the frozen K.4 numeric percept interface, relational effect and kinematic
alignment machinery and its bounded option wave as the common grounding and
navigation substrate. Set historical opaque cross-world entity analogy off
in all new arms. Use the same underlying learned dynamics, causal tables,
bounded search limits and adaptation settings. K.5 supplies an explicit root
selection rule for candidate-directed options, including provisional
acquisition options. This lets the prior order real actions even when the
historical entity-analogy path emits no preferred target. Use model-predicted
contact partners, observed occupancy, possession relations and grounded or
still-plausible operator responses to enumerate options. Use scope evidence
and reachable blocking interactions in the goal-directed option model to
propose the interaction after acquisition. Do not use world-side path or
target helpers.

Represent applicability, effects and action correspondence by numeric
operator indices and relation matrices. Generate candidate bindings from
reachable target rows with applicable acquisition effects, including
two-outcome hypotheses when grounding remains ambiguous. Generate these
options before applying the appearance score. Keep both the candidate
and operator hypothesis explicit in the option row. When the action binding
is ambiguous, use the K.4 shared calibration machinery and its tried-context
memory. Order equally valid probes by predicted information gain from the
current alignment hypotheses, then shortest legal prefix and raw action
row. If needed to expose a candidate-directed ambiguous acquisition, retain
a legal untried trial with a plausible acquisition effect. One mechanically
failed trial alone supplies no confirmed fixation without a grounded
binding.

Execute one primitive per decision and revalidate any prefix against the
observed successor. Within the frozen horizon:

1. Prefer a certified direct goal path when the numeric model provides one
   without a transport or role trial. Otherwise, with empty hands, select an
   eligible reachable acquisition by decreasing \(s_i\), then increasing
   primitive prefix length through the acquisition, then observation entity
   ID and raw action ID only as deterministic tie-breakers. Resolve duplicate
   rows for the same candidate by the same order, preferring a grounded
   operator to an ambiguous one for equal prefixes. Advance the prefix, then
   execute or probe the contact. An infeasible prefix drops out. A truncated
   wave is logged as incomplete, and its omitted options supply zero negative
   evidence.
2. With a carried, rejected candidate, immediately cancel the transport
   prefix and choose the shortest valid release option. Prefer a release
   at the current pose, then a grounded shortest reposition within the modeled
   accessible component. Use the closest known feasible release locus, with
   the ordinary numeric tie order. Consider release-applicable calibration
   if grounding is incomplete. While rejection holds, prohibit a goal-targeted
   carry or role trial. A missing release binding can cause a timeout or
   missed probe. It cannot be filled in by simulator labels.
3. With a carried candidate whose score remains eligible, follow the
   shortest legal modeled option prefix for the goal-relevant guarded
   interaction, re-evaluating after each primitive. Use grounded goal
   continuations after state change. Release after a refutation or after
   admissible local commit alternatives are exhausted and no goal continuation
   is available. When no grounded prefix is available, use shared
   goal-directed operator calibration and untried feasible contact options
   under the same remaining budget. Mark unresolved or exhausted search
   explicitly. Use a modeled no-effect action if one is known and all
   admissible actions are exhausted.

The control retains the same candidate set, acquisition generation,
grounding, reachable prefixes, budget, local evidence, release and transport
choices. In particular, a constant appearance score still selects a feasible
candidate by least acquisition cost and the documented ties. Neither
condition receives additional intervention steps or an externally supplied
action map. All terminal, boundary and search-limit behavior is shared.

## Arms and evaluation

| Arm | Appearance in acquisition and score | Load rule | Local failed-action memory |
| --- | --- | --- | --- |
| Active | Mean-prototype cosine | Enabled | Enabled |
| Cosine policy comparator | Mean-prototype cosine | Disabled, leave load unresolved | Enabled |
| Analogy off | Constant zero prior | Enabled | Enabled |

Here analogy off disables **visual cross-room transfer only**. It retains the
role-conditioned load rule and the same grounded and provisional acquisition
options, with no dependency on the prior for whether an option exists. The
historical K.4 analogy-off result is a separate reference. The cosine policy
comparator retains the common physical record of pickup success/failure
and ordinary causal feedback, isolating the added influence of load on
carry/drop. Its readout now drives candidate acquisition.

Measure free choice and before/after familiar retention for all three arms.
For active and cosine policy, run the same matched pre-pickup light/heavy,
matched-load, ablated-light/heavy and fixed probes. Matched and ablated
conditions use the frozen evaluator's input interventions. Their model,
initial state and planner are otherwise identical. Additionally, the
fixed-lookalike probe's actual receipt must distinguish an ambiguous binding
from a grounded failure with or without an update. Use the same captured
pre-contact step and past evidence for the shape-permuted score. Mask only
opaque-code contribution to score and verify invariance. Opaque pose,
action, contact, and state data remain available for planning in every arm.
There is no independent learned appearance projection in this experiment.

Before measuring, verify with unit fixtures that the role contrast admits
one appearance and load per object, that an always-openable context admits
zero positives, and that both absent and matched load leave a compatible
candidate eligible. Test immediate release selection after an incompatible
reading, one grounded failure suppressing all equivalent retry poses, and
a changed applicability context reopening the trial. Include a reachable
flat-prior fixture where the tied candidates still yield a pickup choice.
Test ambiguous null outcomes separately so a raw-action retry record cannot
silently become an entity veto.

Run the frozen G-K5-1 scorer against active versus analogy off. The comparison
remains a strict increase in wrong targeted pickups plus expensive errors
with appearance disabled. Publish per layout and aggregate solves, pickup
attempts (including failed and repeated attempts), wrong pickups, expensive
events, wrong tries, no-pickup episodes, consumed steps, and ranked scores.
Place activity and solves next to wrong tries, especially when an arm
abstains or times out. Report ties and lower off-arm error totals as gate
failures, even if increased activity accounts for them. Do not condition the
gate on matched pickup counts or solved episodes. Counterbalancing removes
privilege from any single slot across rotations, while a common deterministic
order can still produce fewer wrong tries than following a prototype that
prefers lookalikes. No policy is entitled to a strict win.

## Numeric state and audit

The durable state is the existing typed K.4 checkpoint plus one numeric
model row per fitted acquisition/role operator coordinate. Store that row as
an `int32[R,3]` index and count table (operator coordinate, appearance count,
load count) and a `float64[R,D+2]` table (feature sum, load mean, centered
sum of squares). Here \(R=1\) for the frozen task. Derive the normalized
prototype and interval from the row on restore. Store configuration as a
fixed-order numeric vector and the underlying random generator in raw
numeric state. Agent mode overrides are fixed per cloned arm and recorded.
Use the existing typed-buffer serialization format or a versioned numeric
outer header around its bytes. Validate dimensions, counts, version and
payload length. No new durable knowledge is written during evaluation.

The episode state contains a row-indexed entity table with opaque identity,
load presence/value and eligibility evidence, exact integer context records
with offsets into flat numeric precondition/effect buffers, and the active
option as a row of primitive operator indices, target rows, guards and
remaining prefix offsets. Represent operator response maps and bindings
in the existing numerical relational coordinate system. Scope names, object
kinds, simulator action enums, strings as semantic tags, host ASTs and
serialized object graphs do not enter the core. Begin each rollout with
clean episode-local state. End it before cloning for another arm. Post-run
retention uses the same arm's post-transfer persistent state and a reset
episode. Audit the K.5 core and the inherited K.4 core with the existing AST
rules. Verify exact typed-buffer round trip, no learned-prototype drift,
independent episode resets, and identical action/evidence traces when
restoring the same preparation checkpoint, input history and mode.
During runtime, `force(raw)` sets the executed raw action only. Audit the
learner boundary with tests that permute opaque IDs and raw action IDs
and show that no simulator labeling channel is available.

## Computation and run limits

Let \(D\) be feature width, \(E\) independent confirmed examples, \(N\) visible
rows, \(C\) reachable candidate rows, \(R\) fitted role coordinates, \(Q\) the
wave state cap, \(A\) raw action count, \(B\) the largest numeric context width
(including represented exact relation coordinates), and \(T\) the episode
budget. In this fixture \(D=32,E\le4,R=1,C\le N\), with four transfer candidates
expected from the scene, \(A=8\) familiar and 10 transfer, and \(T=64/128\).
Use batch size one, the K.4 option wave cap of 512 visited poses and existing
24-option emission cap. Retain inherited K.4 planner budgets and tolerance
where its value solver applies. Record visited/expanded counts, truncations
and any inherited iterative failures. There is no new iterative optimizer,
projection, training sweep or solver tolerance.

| Scope | Additional time | Additional storage |
| --- | --- | --- |
| Contrast bookkeeping across \(H\) observed preparation transitions | \(O(HB)\) to read the applicable target and record contrast keys, plus \(O(H^2 B)\) worst case with exact linear scans over prior contexts | \(O(HB+ND)\) for history keys and first acquisition witnesses |
| Prototype and load fitting from admitted examples | \(O(ED)\), one update per example | \(O(RD)\) persistent sufficient statistics, no retained examples or optimizer state |
| Score one decision and pick best admissible root | \(O(ND+QAB+CTB)\) upper bound using an exact bounded wave and a linear scan of local records for each candidate | \(O(Q(A+B)+ND+TB)\), including observed features and wave scratch |
| Consume one successor and append or replace exact evidence | \(O(TB)\) worst case with linear context scans | \(O(TB)\) episode evidence, released on reset |

The table excludes frozen world construction and K.4 relational model fit
and search internals. Report those layers separately under the existing
[computation rules](computation-reporting.md). Where the inherited successor
expander performs additional per-edge work on entities or relation rows,
report its counts and times separately from the wave bookkeeping bound.
A single readout is at most \(ND\) multiply-accumulates. At four candidates
and width 32 this is 128 candidate dot-product components, or 6,144 at
width 1,536. This is a scaling estimate. The single model row uses
\(12+8(D+2)=284\) bytes at width 32 before its numeric header and the arm
configuration. Report checkpoint, learned-state, replay and scratch bytes
separately, including the inherited K.4 allocation. Feature normalization,
scoring and stats use float64. Store counts, row indices and evidence as
numeric integer arrays. Include inference scratch and allocations in peak
memory.

One preparation checkpoint is shared by all conditions. The planned gate-seed
evaluation includes 12 free-choice rollouts, 15 retention rollouts
(one before and four after for each arm), and 12 probe rollouts (five load
and one fixed for each of the two visual policies). Those budgets imply at
most 2,652 evaluation decisions, counting the forced first actions in the
probes. Gates, audits, fixtures and regressions are charged separately.
For every test, audit, diagnostic, gate, measurement and failed attempt,
use `python -m experiments.k5_cost_ledger --label LABEL --seed 791 -- COMMAND`
before the first execution. The phase ledger records source hashes, including
this design, and the frozen world contract. Publish runtime JSON with both
contract hashes, revision and environment, wall and process CPU by phase,
peak RSS, examples and exposures, scores, option and probe work, retained
bytes and failures. Keep timing separate from the deterministic receipt.
Report total selection cost including rejected engineering attempts. Compute
comparison at matched preparation examples using both deployment and
end-to-end time. Historical bespoke authoring/tuning costs remain unavailable.

Use unit fixtures and then gate seed 791. Run G-K4-1 and G-K4-2 through their
existing entry points. Record failures after the initial implementation and
at most two targeted mechanical fix passes per repository rules. An unresolved
operator mapping within a frozen probe, an incompatible load model or a
failed paired comparison is a result, with a diagnosis and no parameter
search. Additional seeds require separate authorization under the project
rules.

## Pre-implementation review

- **Visual and behavioral hypotheses are separable.** The cosine policy uses
  the same candidate generator and actual action prefixes as the active
  policy. Its load check alone is disabled. Analogy off instead flattens
  appearance while preserving acquisition and physical updates.
- **A single ungrounded null transition is insufficient evidence about
  fixation.** Scrambled raw actions can make a failed acquisition, no-effect
  action or inapplicable manipulation observationally identical. The forced
  fixed probe may present this ambiguity on its first action. A successful
  forced acquisition can ground that particular raw ID, but it need not
  identify the raw release action inside eight decisions. Report these as
  possible limits of the frozen interface and budget. The results must
  distinguish them from a failed update with a grounded operator or from a
  mechanical integration error.
- **The strict paired comparison remains a real risk.** Shared acquisition
  generation addresses the historical no-pickup failure mode, but a timeout
  or shorter neutral ordering can still lower the off-arm's wrong tries.
  The unchanged gate and joint reporting preserve that distinction.
- **The fit has no load threshold tuned to 791.** The prediction level is
  fixed before implementation. The observed number of usable familiar
  readings, fitted interval boundaries and probe branch predicates belong
  in the receipt, along with any interval or operator ambiguity that
  prevents a conclusion.
