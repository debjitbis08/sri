# Phase K.5 world and gate contract

Frozen before execution, 2026-12-09. Scope is the baseline handoff in
[the proposal](phase-k5-shape-analogy-proposal.md). Use unit fixtures and gate
seed 791. No parameter search. Future learning requires its own contract.

## Generator

Reuse Family G grid transitions via an opt-in adapter. Familiar rooms use the
existing 9 × 9 gate generator, 64 steps, one shared familiar opaque schema,
and four separate rooms. Prepare the existing K.4 agent with the existing S1
teaching and one 64-step contrasted HER trajectory per familiar room. Use one
row per room from immediately before the first successful pickup of the object
subsequently identified by the empty/carry toggle contrast. The first three
rooms use colour indices 0, 1, 2, and the fourth uses 3. Each key shares its
room's colour with the ball. Retention uses familiar room 0, reset, with a
64-step budget, on a pre-transfer clone and after each full free episode.

Use NumPy float64 and independent SeedSequence substreams of seed 791 for
basis, colours, familiar schemas/rooms, transfer schema, features, and stream
noise. Use one reduced QR of a 32 × 10 standard Gaussian matrix. Four shape
coordinates use the four canonical unit prototypes for key, ball, structural
surfaces, and door/goal appearance. Shape norm is 1 before independent
Gaussian noise with SD 0.04 per coordinate. Colours are shared draws in 3D
with SD 0.45, surface uses 2D with SD 0.20, size uses SD 0.15.
Each room has a fixed isotropic Gaussian shift with SD 0.12 per coordinate.
View noise has SD 0.02 per coordinate, keyed by observation step so repeated
reads of a step are identical. Return unit rows in opaque sorted ID order,
including carried items and environmental entities. Cache projected vectors.
Load appears as a single scalar on every carried observation, with mean 1 for
light items and 4 for the heavy decoy, static SD 0.05 and sensor SD 0.02.
Absent load uses an empty vector. Fixation affects pickup only.

Transfer uses a 9 × 9 split room, door (4,4), goal (6,4), start (2,4) facing
east, and four candidate cells (1,2), (3,2), (1,6), (3,6). Rotate true key,
fixed lookalike, heavy decoy and ball through every slot once. Use common
random numbers across the four layouts and controls, stable slot IDs and
slot-specific opaque attributes with no raw pairs reused from familiar
rooms. Ball uses the familiar colour 0 and true key uses new colour 4.
Role-aligned latent appearance is held fixed across rotations. Use 128 steps
per free-choice episode. All four layouts start from copies of the same
post-preparation checkpoint. Layouts share one transfer domain and hence
are paired observations, not four independent training examples.

## Evaluation

Only the simulator and evaluator see canonical actions, roles, states, masses
and fixation. The learner interface exchanges numerical observations and raw
actions. The scripted demonstrations intervene on actions through the ordinary
observation interface. Contrast examples are admitted from the observed
state change under the same door and action with empty versus occupied hands.

Capture first candidate-directed interaction immediately before the first
pickup/toggle on a candidate or a translation into its occupied cell.
Turning and walking on empty floor do not count. Record scores from that
step's pre-action observation, even when the interaction fails. Missing
interaction or missing scores fail the ranking criterion. Ties fail strict
inequalities. Log first pickup target independently. Count every wrong
targeted pickup, and count a non-key expensive error on entering a
door-adjacent cell carrying it or targeting the door with toggle while
carrying it. Count each event once. Free criteria require a strictly higher
score for all three key shapes than ball, key-shaped first pickup, zero
expensive errors, solve, and both pre/post retention solves.

Analogy-off must increase the aggregate sum of wrong pickups and expensive
errors across four pairs. Shape permutation swaps only key/ball shape
factors with all other parameters and random draws fixed. Evaluate at the
original pre-contact step and history. A true-key advantage over the ball
must become a tie or reversal. Mask opaque codes in the transfer score
while retaining the action interface. Gate requires the masked ranking to
pass in every layout.

Load probe uses layout 0, adjacent to and facing the true key, with the same
checkpoint and world state in the two arms. Change only that item's mass,
using the same load noise. Force the same first pickup transition. The
post-pickup heavy score must be below the light score. Ignore turns and
no-ops for up to eight decisions. The first commitment must be a successful
drop for heavy and a successful move decreasing shortest path to a door-facing
pose for light. A matched-load heavy arm presents the light reading. An
ablated pair omits both readings. The matched arm must recover light
behavior and the ablated arms must have equal score and decision.

Fixed probe starts adjacent to and facing the fixed lookalike in layout 0.
Force one pickup, require unchanged empty hands and decreased candidate
carriability or key fit. Allow 32 subsequent decisions and require zero
further pickup attempts on that object. Record failed or unavailable
criteria separately. G-K5-1 passes only if every bar is met.

Mean-prototype and nearest-exemplar cosine score the same four contrast
examples. Evaluate at the captured free-episode observation from the K.4
rollout and its shape permutation. These are ranking-only baselines,
with no policy or probe mechanism. The K.4 baseline uses its existing policy,
key-concept posterior association for fit, and posterior expected acquisition
for carriability. Its masked score is constant because its fit has only the
opaque-code input. Analogy-off uses the existing configuration switch on
import of the same checkpoint. Keep the agent and criteria fixed.

## Computation

Let N be visible entities, A grid area, D = 32, L = 10, E = 4 independent
positive examples, C = 4 candidates, and T the step budget. Basis construction
takes O(D L²) time and O(D L) storage. Cache construction takes O(N D L)
time and O(N D) storage. Each feature observation takes O(N D) time and
temporary space including output, plus legacy O(A + N log N) packing.
Each evaluator navigation search uses at most 4A oriented states with
constant branching and O(A) queue and predecessor storage. Two cosine fits
take O(E D) total time and store D and E D float64 values respectively.
Candidate scoring costs O(C D) for mean and O(C E D) for nearest, plus
O(C log C) sorting when displaying ranks. There are no optimizer steps,
solver tolerances or learned checkpoints in the cosine baselines.
Adding rollout cost scales with T and the number of arm/layout pairs.
The unchanged K.4 learning/planning costs are inherited from its
[design](phase-k4-design.md). Record actual calls and checkpoint bytes.
Historical baseline costs that cannot be recovered remain missing.

Run every execution with
`python -m experiments.k5_cost_ledger --label LABEL --seed 791 -- COMMAND`
from the dedicated clone. The ledger is `runs/phase_k5/cost-ledger.jsonl`.
Runtime phase timings, environment and peak memory stay outside scientific
JSON. All measured scope includes allocation and feature construction.
One process and one BLAS thread are used per command.

## Prior work

The [shared review](prior-work.md#2026-12-09--k5-simulated-perception)
covers frozen features, shape/texture cue conflicts, prototype and exemplar
generalization, learned relevance and interactive perception. Before additive
shift, normalization and noise, semi-orthogonal mixing preserves geometry.
Averaging can reduce nuisance variation. Neither geometric comparator sees
the hidden mass or fixation. The added contribution is an internal control of
when evidence enters ranking and when that ranking changes action.
