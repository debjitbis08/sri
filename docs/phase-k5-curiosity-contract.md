# Phase K.5 curiosity fallback contract

Frozen 2026-12-09 before implementation and execution, from agent evaluation
`1f3ebcf`. The [world contract](phase-k5-world-gate-contract.md),
[agent design](phase-k5-agent-design.md), preparation, evaluator, scorer,
episode budgets and historical receipts are fixed.

## Prior work and prediction

This is episodic state–action counting (Thrun) with shortest directed
frontier routing (analogous to Yamauchi). Exact counting avoids treating
view noise as novelty. BFS can reach fresh trials over recorded edges and
provides no coverage guarantee under missing or changing edges. Partial
binding can make a null trial ambiguous and counts can favor irrelevant
interventions. Compare the cheaper local least-tried policy and the existing
agent. The experiment tests whether this combination helps K.5 recover
grounded control within its existing budget. See the
[prior-work review](prior-work.md#2026-12-09--k5-directed-exploration).

## Intervention

Both enabled arms get **32 curiosity steps per episode**. Zero runs the
original controller. Enter on lack of an admissible grounded option or on an
observed closing edge of the existing prefix-cycle detector without new
grounding or task progress. Suspend the unchanged stalled option in its
observed scene and guard. A verified goal route may preempt exploration.
Otherwise resume grounded control when an observed transition supplies new
evidence supporting an admissible grounded option. Record the supporting
transition and selected option. Preserve the rejected-carry release policy.

Count the raw action row actually executed in a numeric observation-context
table shared by both controllers. Include focal pose, scene, possession,
guard, and observable contact applicability, and omit appearance and load
noise. Frontier chooses the nearest observed reachable context with a fresh
admissible interaction, ordered by distance and numeric coordinates. Retain
its destination across verified route steps. Invalidate a mismatch and
recheck admissibility on arrival. Use only observed directed motion edges.
Without a viable frontier or interaction, use the least-attempted local
admissible primitive with numeric ties. Apply inherited forbid, retry and
grounded evidence checks. A null attempt changes the count. The existing
evidence rule determines whether it refutes an effect. Every executed
fallback primitive, including navigation, spends both budgets.

## Verification and computation

Use one frozen preparation checkpoint to compare zero, local and frontier on
the same four layouts on seed 791. Test disabled trace equality, cycle
escape without a grounded plan, persistent verified routing, evidence-based
handback and confirmed retry suppression. Run the full G-K5-1 with the
frontier configuration for active and its analogy-off control, and run the
historical G-K4-1 and G-K4-2. Publish all gate criteria, per-layout solve,
first pickup, wrong tries, expensive errors, fallback steps, unique probes
and evidence for each handback. Report fixed-probe carriability and visual
fit separately. Audit both cores and the unchanged typed checkpoint.

Let T be the inherited step budget (64/128), A the raw operator count
(8/10), B the width of the exact numerical snapshot, and V ≤ T+1 the number
of reachable recorded contexts. Numeric snapshot lookup by linear exact
comparison costs O(VB), with O(VB) retained keys. Dense attempt and directed
successor tables take O(TA) space. Local selection costs O(A) after lookup
and applicability masking. BFS scans at most A outgoing coordinates per
context, O(VA) time and O(V) queue and predecessor space. A selected route
has at most T steps. No additional optimizer, example, learned parameter or
durable bytes are needed. Report actual work, episode bytes and costs
separately from deterministic results. Use the phase cost ledger for every
execution, including rejected attempts. Historical unrecorded costs remain
unavailable. Run unit fixtures and seed 791 only. Stop after at most two
targeted mechanical fixes for a failing gate, with reachability, grounding
or budget diagnosis. No budget or parameter search.
