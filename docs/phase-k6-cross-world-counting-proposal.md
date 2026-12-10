# Phase K.6 | Cross-World Counting and Compositional Transfer

**Proposed** 2026-12-09. **Revised** 2026-12-09 (after external review). **Status** Proposal for a new experiment following the closure of Phase K.5 on `5253f69` ([phase-k5-closure.md](phase-k5-closure.md)). The first deliverable is the cost-ledger wrapper, worlds, gates, and world-validation baseline report (using shortcut-checking baselines before any agent design runs).

---

## 1. Motivation: From Within-Family Analogy to Cross-World Concept Composition

Phase K.2 proved that the relational core can learn abstract order/successor chains (`+1`, `-1`, held-out lengths) in a non-spatial domain. Phase K.4 and Phase K.5 proved that the agent can navigate grids, learn role-relevant visual structure from entangled DINOv2-like embeddings across world shifts (`b_world`), and falsify decoys via cheap physical probes (`load`, failed pickup) before committing to expensive actions.

Those two capabilities have never been bridged. Everything in K.4/K.5 remains a single-family, single-dependency grid task ("find one valid key, bring it to one door").

**Phase K.6 tests whether an internal counting mechanism learned in a completely non-spatial world can be reused in an embodied grid world and composed with perception and planning:**

1. Learn **bidirectional counting (`+1`, `-1`, `+0`, cancellation including return-to-zero, and stopping at `target_n`)** in **World A**, a pure abstract tally/sorting world with no grid, no coordinates, and no external count readout.
2. Reuse that counting mechanism in **World B1 (Map Following)**: walk `+n` or `-n` steps (including interleaved reversals) in a locally aliased corridor with **no absolute position and no step counter**, and emit `done` when the internal count matches the target.
3. Compose that counting mechanism with K.5's visual/physical object analogy in **World B2 (Opaque Box Filling)**: *"put $n$ valid items of type $X$ into an opaque box and say `done`"*—where the box never reports its count, out-of-view candidate replenishment prevents inferring progress from room depletion, and K.5 visual/physical probes filter out decoys.

---

## 2. Principle, Primary Claim, and Scope

**Core principle:** Abstract relational structure (bidirectional counting / cancellation / stopping at `count == target_n`) is domain-independent; what changes across worlds is *which observable event or transition triggers `+1`, `-1`, or `+0`*, and *which opaque action signals `done`*.

**Primary B2 claim (scoping):**
- The primary claim in World B2 is **counting composed with an embodied K.5 policy**—where the K.5 policy executes candidate selection, physical verification (`load`), navigation, and delivery, while the transferred counter updates on the qualifying deposit event (distinguished from ordinary floor drops and rejected/invalid deliveries).
- Whether the agent also learns the entire multi-step delivery sequence as a reusable option is *not* conflated with counting composition; instead, matched hand-emptying probes explicitly test whether earlier verification evidence and box context gate the counter update rather than a naive "hand became empty $\to +1$" rule.

**Key design invariants:**
- **Memory is strictly necessary in every world:** Neither World A, World B1, nor World B2 exposes the running count, absolute displacement coordinates (B1), or room-depletion inventory clues (B2). Paired probe histories that end in the **exact same observable state and target** but differ in prior qualifying events require different next actions (`continue` vs. `done`).
- **Cancellation is explicitly tested:** Interleaved `+1`, `-1`, and `+0` trajectories (including returns to zero) are scored in both World A and World B1, ruling out separate forward-only and backward-only routines.
- **Transfer and extrapolation are measured separately:**
  - *Grounding stratum:* $|n| \in \{1, 2\}$ (seen during brief World B grounding).
  - *Cross-world transfer stratum:* $|n| = 3$ (familiar from World A, unseen in World B grounding).
  - *Cross-world extrapolation stratum:* $|n| \in \{4, 5\}$ (unseen in both World A and World B; wider range or direct mechanism probes required for any stronger claim beyond $\{4, 5\}$).
- **Independent transfer topology:** By default, **World B1 and World B2 start from independent copies of the same `World A + K.5` checkpoint** (B2 does *not* inherit B1 training). An optional sequential arm (`A + K.5 -> B1 -> B2`) may be reported separately, never pooled with direct `A + K.5 -> B2`.
- **Strict language independence:** All three worlds communicate exclusively through the numeric observation perimeter `(ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags, feat, load)` defined by [language-independent-architecture.md](language-independent-architecture.md). Action IDs, object IDs, and state codes are opaque and freshly permuted per world.
- **K.5 lingering fixes folded into K.6:** Phase K.5 remains closed on `5253f69`. K.6's agent design will incorporate three deferred K.5 fixes:
  1. Cleanly recording ungrounded carried-barrier exhaustion (`802 L2` oscillation fix);
  2. Completing basic kinematic calibration before spending the curiosity budget on inconclusive interaction probes (`803 L3` budget-allocation fix);
  3. Bounding or pre-filtering outcome-ranked curiosity's counterfactual lookahead to eliminate K.5's `~52M` edge-check compute overhead (`5.7×–8.3×` wall-time penalty) before running multi-item rooms.

**Out of scope for K.6 (deferred to later phases):**
- Real pretrained vision encoders (frozen DINOv2 on rendered/real images);
- Nested stacks / hierarchical grammars (`Dyck-2`);
- Multi-agent or continuous-physics environments.

---

## 3. World Specifications

### 3.1 World A — Pure Abstract Tally / Sorting World (Non-Spatial)

World A has **no spatial dimensions** (`dims = 0`), no grid, no navigation, and no box.

- **Hidden tally state:** Initialized to `tally = 0` at episode start (signed integer $\mathbb{Z}$).
- **Observation:** At each step, the agent sees one abstract item drawn from a stream, characterized by an opaque ID and an entangled continuous feature vector `feat` (using K.5's semi-orthogonal projection `W` over latent factors, with a World-A visual shift `b_world`), plus a numeric target specification in `prompt`/`goals`:
  - `target_n`: signed integer target count (training: $|n| \in \{0, 1, 2, 3\}$ including `0` after non-empty interleaved prefixes; held-out extrapolation test: $|n| \in \{4, 5\}$);
  - `target_cue`: target category cue identifying which stream items match.
- **Actions (opaque permuted IDs):**
  - `accept`: if the current item matches `target_cue`, `tally <- tally + 1` and the stream advances; if non-matching, `tally` is unchanged (`+0`) and the stream advances.
  - `remove` (decrement): **legal at all tally values including `0`** (`tally <- tally - 1`, signed $\mathbb{Z}$), and the stream advances. This makes `+1` and `-1` exact inverses on $\mathbb{Z}$ without a zero-clamping asymmetry.
  - `skip`: advances the stream without changing `tally` (`+0`).
  - `done`: terminates the episode; succeeds iff `tally == target_n`.
- **Feedback and observability:**
  - The running `tally` is **never** observed.
  - During **World A training episodes**, emitting `done` returns terminal success/failure plus a 1D coarse mismatch sign (`-1` under-count, `0` exact, `+1` over-count). During **all evaluation and probe episodes**, only terminal success/failure is scored (no mismatch hint).
  - Timeouts (hitting step budget without emitting `done`) count as failures.
- **Interleaved cancellation & forced-prefix probes:**
  - World A evaluation includes **forced-prefix probes**: the simulator executes a fixed observable prefix containing interleaved matching `accept` (`+1`), `remove` (`-1`), and `skip`/non-match (`+0`) events—including prefixes that **return to zero** (e.g., `+1, +1, -1, -1 -> 0`) and **paired histories** ending with identical current item and `target_n` but different hidden tallies—before handing control to the agent to continue or emit `done`.

### 3.2 World B1 — Grid Transfer I: Locally Aliased Map Following (`+n` / `-n` Steps)

World B1 isolates **cross-world counting reuse on primitive motion** while eliminating any coordinate-subtraction shortcut.

- **Environment:** A 1D corridor (or locally aliased 2D track) with **locally identical floor observations**, **no absolute position coordinates** in `cont`/`pos`, and **no step counter**.
- **Observable transition feedback:** At each step, the agent observes a binary **motion-success flag** (`moved = 1` vs. `bumped_wall = 0`) and local wall/turn indicator, but cannot read its global coordinate.
- **Target & actions:** Freshly permuted opaque actions (`step_pos`, `step_neg`, `turn`/`noop`, `done`). The numeric `prompt`/`goals` specifies a signed displacement target `target_n`.
  - Successful `step_pos` updates hidden displacement by `+1`;
  - Successful `step_neg` updates hidden displacement by `-1`;
  - Wall bumps (`moved = 0`), turns, and `noop` update displacement by `+0`.
  - Emitting `done` succeeds iff `hidden_displacement == target_n`. Timeouts and omitted `done` count as failures.
- **Interleaved trajectories & paired memory probes:**
  - Includes forced-prefix / perturbation episodes with mid-route wall bumps (`+0`), reversals (`+1` followed by `-1`, including return-to-zero), and **paired histories** that end in identical local observations and `target_n` while requiring different next actions (`step` vs. `done`).
- **Frozen grounding & evaluation strata:**
  - Grounding budget: frozen at `K_B1` small-count calibration episodes ($|n| \in \{1, 2\}$, exact `K_B1` frozen in the World & Gate Contract) to bind opaque `done` and `step_pos`/`step_neg`.
  - Evaluation reported separately by stratum: grounding ($|n| \in \{1, 2\}$), **transfer** ($|n| = 3$), and **extrapolation** ($|n| \in \{4, 5\}$), each tested for both `+n` and `-n` plus interleaved cancellation probes.

### 3.3 World B2 — Grid Transfer II: Opaque Box Filling with Replenishment ("Put $n$ Items of Type $X$ in the Box")

World B2 composes **World A's internal counter** with **K.5's entangled visual perception and physical probes**, while eliminating room-depletion shortcuts.

- **Room setup:** A `9 × 9` (or `11 × 11`) room with a freshly permuted opaque schema, per-world visual shift `b_world`, an **opaque box** entity, and candidate items:
  - Valid items of target type $X$ (key-shaped, light `load`, novel colours);
  - K.5 decoys: fixed lookalikes (pickup fails), heavy decoys (key-shaped, heavy `load` felt on pickup), and wrong-shape balls (sharing familiar colours).
- **Out-of-view replenishment (eliminating inventory-difference shortcuts):**
  - Whenever a valid item is deposited into the box, a replacement candidate spawns at a designated off-view / replenishment slot (or the visible valid-candidate count is held constant across deposits) so the agent **cannot** infer how many items have been deposited by counting how many items remain in the room.
  - Paired probe histories end with the **exact same observable room layout, visible candidates, and `target_n`**, differing only in how many valid deposits occurred earlier in the episode, and therefore requiring different next actions (deliver another item vs. emit `done`).
- **Opaque box dynamics & matched hand-emptying cases:**
  - **The box emits NO count readout:** its observable state code and appearance remain identical for `0, 1, 2, ..., n` deposited items.
  - Three distinct hand-emptying transitions are explicitly modeled and tested:
    1. **Valid delivery at box (`+1`):** Acting on the box while carrying a valid item consumes the item (`carry` becomes empty) and increments the hidden box count by `+1`. The agent observes `carry` transitioning from occupied to empty at the box with **no rejection signal**.
    2. **Ordinary floor drop (`+0`):** Dropping any carried item away from the box (e.g., dropping a heavy decoy after feeling its `load`) empties `carry` and places the item on the floor; hidden box count is unchanged (`+0`).
    3. **Rejected / invalid delivery at box (`+0`):** Attempting to deposit a non-valid item (heavy decoy or wrong-shape ball) at the box is **rejected**:
       - *What the agent observes:* the item is **not** accepted into the box (it either remains in `carry` or drops onto the floor adjacent to the box, matching a clean observable non-consumption / rejection transition—exact mechanic frozen in the World & Gate Contract), and hidden box count is unchanged (`+0`).
       - *What only the evaluator records:* every attempted delivery of a non-valid item at the box (or carrying a non-valid item to a box-adjacent cell, matching K.5's definition) is logged as an **expensive error**.
- **Termination:** The agent must emit the opaque `done` action when `hidden_box_count == target_n`. Timeouts and omitted `done` actions count as **failures** (never as `0` under-/over-fills).
- **Frozen grounding & evaluation strata:**
  - Starts from an independent clone of **`World A + K.5` preparation** (no B1 inheritance by default).
  - Grounding budget: frozen at `K_B2` episodes ($n \in \{1, 2\}$, exact `K_B2` frozen in the World & Gate Contract) to bind opaque `done` and the box-deposit event.
  - Evaluation reported separately by stratum: grounding ($n \in \{1, 2\}$), **transfer** ($n = 3$), and **extrapolation** ($n \in \{4, 5\}$), across counterbalanced layouts with visual shift `b_world` and decoys.

---

## 4. Agent Requirements and Training-Signal Contract (Mechanism Left Open)

This proposal specifies the worlds, evidence, and gates. A separate **Phase K.6 Agent Design** document will specify the learning and planning mechanism before any agent code runs.

1. **Maintain a domain-independent internal count state:** Learn a reusable bidirectional counting state/update mechanism (`+1`, `-1`, `+0`, cancellation, and equality test against `target_n`) in World A with clearly identifiable count-state parameters (so they can be selectively reset or frozen in transfer controls).
2. **Ground the counter in new-world transitions without external count readouts:**
   - In World B1, bind primitive signed motion transitions (`moved == 1` on `step_pos`/`step_neg`) to `+1`/`-1` and `bumped_wall`/turns/`noop` to `+0`.
   - In World B2, compose the counter with K.5's embodied policy so only **qualifying valid deposits at the box** increment `+1`, while ordinary floor drops, rejected deliveries, failed pickups, heavy-decoy drops, and locomotion remain `+0`.
3. **Preserve K.5 visual/tactile role discrimination:** Consume entangled `feat` + carried `load` (absent when not carrying), rank valid-shaped candidates ahead of wrong-shape distractors before contact, drop heavy decoys without carrying them to the box, and do not retry fixed lookalikes.
4. **Stop via `done` at exact `target_n`:** Trigger the new world's opaque `done` action when internal `count == target_n`.
5. **Preserve prior capabilities and strict language independence:** Pass static language-independence audit (`0` violations) and raw numeric checkpoint persistence, with zero regression on K.4/K.5 structural invariants.

---

## 5. Gates, Controls, and Baselines

### 5.1 Gate Hierarchy (Stratified Reporting)

Every gate reports **solve rate, timeout/no-`done` rate, under-count rate, over-count rate, and paired probe accuracy** separately by stratum (`grounding`, `transfer`, `extrapolation`). Timeouts and omitted `done` actions always count as failures.

| Gate | World | Core Criteria |
|---|---|---|
| **`G-K6-1`** | **World A** (Abstract Tally) | Solves training counts ($|n| \in \{0, 1, 2, 3\}$), interleaved `+1/-1/+0` cancellation + return-to-zero probes, paired identical-observation memory probes, and held-out extrapolation ($|n| \in \{4, 5\}$) with exact `done`. |
| **`G-K6-2`** | **World B1** (Map Following) | Starting from `A + K.5` with frozen grounding budget `K_B1`, passes paired memory probes, interleaved reversal/return-to-zero probes, wall-bump `+0` invariance, **transfer** ($|n| = 3$, `±`), and **extrapolation** ($|n| \in \{4, 5\}$, `±`), including a **frozen-counter reuse arm**; beats the counter-parameter-reset control on paired layouts. |
| **`G-K6-3`** | **World B2** (Opaque Box Filling) | Starting from an independent `A + K.5` clone with frozen grounding budget `K_B2`, passes paired replenishment memory probes, matched hand-emptying probes (valid deposit `+1` vs. floor drop `+0` vs. rejected delivery `+0`), K.5 visual ranking & zero decoy deliveries, **transfer** ($n = 3$), and **extrapolation** ($n \in \{4, 5\}$), including a **frozen-counter reuse arm**; beats the counter-parameter-reset and appearance-off controls on paired layouts. |
| **Regressions** | **K.4 / K.5** | Historical `G-K4-1`, `G-K4-2`, and `G-K5-1` probes (load, matched, ablated, fixed) pass on `791`, plus verification of the folded-in K.5 fixes (`802 L2` barrier exhaustion, `803 L3` kinematic calibration ordering, and bounded curiosity compute). |

### 5.2 Two-Stage Baselines and Paired Controls

**Stage 1 — World-Validation Baselines (run *before* Agent Design, proving the worlds cannot be shortcutted):**
1. **Coordinate-displacement baseline (World B1):** Attempts to track displacement from observable spatial coordinates; **must fail** `G-K6-2` paired probes and locally aliased corridors, verifying that absolute position is genuinely absent.
2. **Inventory-difference baseline (World B2):** Attempts to infer deposit count from remaining visible room items; **must fail** `G-K6-3` paired probes and replenished rooms, verifying that room depletion cannot reveal progress.
3. **Open-loop / fixed-horizon baseline (World A, B1, B2):** Emits `done` after a fixed step count per `target_n`; **must fail** under variable distractor streams, wall bumps, and decoy detours.

**Stage 2 — Same-Architecture Transfer Controls (run *after* K.6 Agent Design exists):**
1. **Counter-parameter-reset control (primary transfer test):** Takes the exact intact `World A + K.5` checkpoint and resets *only* the learned count-state/update parameters (preserving prompt parsing, `done` familiarity, feature matching, and K.5 preparation), then runs the identical World B grounding budget and paired layouts. Isolates reuse of the learned counter specifically.
2. **Frozen-counter evaluation arm:** Freezes World A's learned count-update parameters during World B evaluation (allowing only B-side event grounding), directly measuring reuse rather than re-learning.
3. **World-A-ablated control (secondary):** Full cold-start without World A, reported alongside the counter-parameter-reset control for completeness.
4. **Appearance-off control (World B2):** Disables the K.5 visual prior on paired layouts to verify visual analogy still drives candidate selection.

---

## 6. Seed Allocation, Cost Accounting, and Execution Order

Because `816–820` are already reserved as unburned `K-Dyna` confirmation seeds ([phase-k-program.md](phase-k-program.md#L31)), **Phase K.6 uses fresh seed block `821–831`**:

- **Gate seed:** `821` (for K.6 world/unit/gate checks; `791` remains for historical K.4/K.5 regressions).
- **Development seeds:** `822–825` (used only after unit tests and gate seed `821` pass cleanly).
- **Smoke seed:** `826` (unburned; requires frozen contract on a clean git commit + user approval).
- **Confirmation seeds:** `827–831` (unburned; human gate).

**Execution sequence (per `AGENTS.md` and [computation-reporting.md](computation-reporting.md)):**
1. Set up `experiments/k6_cost_ledger.py` before running the very first test, gate, or diagnostic command (`runs/phase_k6/cost-ledger.jsonl`).
2. Freeze the **K.6 World & Gate Contract** (`docs/phase-k6-world-gate-contract.md`), implement World A, World B1, and World B2 with unit tests, and run the **Stage 1 world-validation baseline report** (coordinate-displacement, inventory-difference, and open-loop policies) on gate seed `821`.
3. Write the **K.6 Agent Design** (`docs/phase-k6-agent-design.md`) specifying the domain-independent counter (with identifiable resettable/freezable parameters), event grounding, and folded-in K.5 curiosity/exhaustion fixes.
4. Implement `src/phase_k6_core/`, pass unit tests + static language-independence audit + gate seed `821` + K.4/K.5 regressions, run **Stage 2 same-architecture transfer controls** (intact vs. counter-parameter-reset vs. frozen-counter vs. appearance-off), and validate on dev seeds `822–825`.

---

## 7. Prior Work Summary

Detailed search records, primary links, and evidence tags are recorded in [prior-work.md](prior-work.md) under *Phase K.6 pre-design (2026-12-09)*.

- **Finite-precision neural counters (`Weiss et al. 2018`; `Suzgun et al. 2019`) [abstract]:** Additive state updates (e.g., LSTM cell / linear register) can maintain unbounded counters under finite precision where squashed RNNs/GRUs fail; standard single-domain recognizers do not transfer counters across unrelated worlds.
- **Exact arithmetic extrapolation (`Madsen & Johansen 2020`, `NAU`/`NMU`) [abstract]:** Extrapolation to held-out $n$ requires length-invariant `+1`/`-1` transitions and relative equality/zero-crossing tests rather than flat count embeddings.
- **Latent Reward Machines for POMDPs (`Toro Icarte et al. 2019`, `2022`) [abstract]:** Non-Markovian tasks (like opaque-box counting) require latent discrete memory; unlike per-domain finite-state RMs, K.6 requires a parameterized successor counter transferable across domains and held-out $n$.
- **Portable high-level representations (`James, Rosman & Konidaris 2020`) [abstract]:** Separating abstract operators from domain-specific grounding enables portable planning; K.6 extends this across non-spatial $\to$ spatial domains while distinguishing counting composition with an embodied policy from option learning.
- **Developmental abstraction principle (`Gelman & Gallistel 1978`) [familiar]:** Transferring one bidirectional successor procedure from abstract item tallying (World A) to locally aliased action counting (World B1) and replenished opaque-box deposits (World B2) directly tests one-to-one correspondence, cancellation, and domain-independent abstraction.
