# Phase K-Dyna closure | Pre-smoke development hold

**Status:** closed at pre-smoke development hold on 2026-12-07, as a bounded, negative planner result. The core was
never frozen. Smoke seed **815** and confirmation seeds **816–820** are unburned. The replacement planner
architecture will be designed separately in Phase K.4 (seeds 801–810).

- Design: [phase-k-dyna-q-design.md](phase-k-dyna-q-design.md)
- Draft contract: [phase-kdyna-contract.md](phase-kdyna-contract.md)
- Remediation checklist: [phase-kdyna-remediation.md](phase-kdyna-remediation.md)
- Prior work: [Dyna-Q as a Phase K planner](prior-work.md#dyna-q-as-a-phase-k-planner)

## 1. Summary and seed status

| Seeds | Role | Use |
| --- | --- | --- |
| 791 | gate seed (`--mode gates`, unit tests) | used throughout `v2` development (2026-12-06/07) |
| 811 | development | used by the rejected `v1` draft (2026-12-05) and for `v2` diagnosis (2026-12-07) |
| 812–814 | development | run once each, only by the rejected `v1` draft (2026-12-05); untouched in `v2` |
| 815 | smoke | **unburned** |
| 816–820 | confirmation | **unburned** |

Seed 811 was used for structural debugging and is not a clean selection seed. Seed 791 is the K.3 gate seed reused
as the K-Dyna gate seed; it is likewise a development seed.

**Final core:** `src/phase_kdyna_core/` at the `fix27` state, unmodified since the `fix27` gate run, directory
SHA-256 `6ea117fbc34694fd505a20eb44889302eeb18696084ff61a625ddb13d7def8d2` (16 files, computed with
`src.general_core.compute_core_sha256`, `__pycache__` excluded). The last dev run on 811 used the `fix26` core
(`13b3290102c0d44cac25ce8df2c5b3e2e3e20bda81bf4a6d02f94f5a71d12f1c`); the `fix25` dev run used
`543681d785d771ac331e49ec382387662fdc26fa90b29f4f418cfc9408536544`. No dev run exists for the `fix27` core.

## 2. Rejected `v1` draft (2026-12-05)

`v1` was a flat persistent Q-table planner run on dev seeds 811–814. It solved `0.00` of late `R1a/R2a/R3a`
episodes. Rows hashed whole scenes, so procedural rooms gave zero cross-layout state-hash reuse; rows also carried
the remaining horizon, which made each episode a time-indexed DAG with no revisits; and the table added `831 KB` of
room coordinates to `PI06`. A row-horizon ablation on 811 raised Q-executed steps but left late solves at 0/16. The
design was revised to `v2`.

## 3. Revised `v2` architecture (2026-12-06 to 2026-12-07)

`v2` combined table-free Neural-Relational Dyna-2 (permanent shared-basis potential `V_theta(s, g)`, transient
16 KiB `w_fast` tile weights, a 256-slot prioritized transition ring and `B`-budgeted simulated rollouts) with
temporary-to-permanent entity analogy (`TempEntityAnalogy` posterior $\tilde{\Phi}_E$, `EntityConceptBank`,
EWC-anchored `W_e` alignment and shared-basis `c_ana` consolidation).

### 3.1 Generality audit

Early `v2` iterations (`fix1`–`fix24`) appeared to pass only because iterative debugging against 791/811 had
introduced disguised search and domain heuristics. The audit found:

- a two-leg waypoint heuristic `|pos - e|_1 + |e - goal|_1`;
- `TILE_W = [0.94, 0.04, 0.015, 0.005]`, in effect an exact-cell value table;
- a 256-node fringe graph with pointer-chased `_ring_greedy_settled`;
- `-64.0` grid dead-end injection;
- a symbolic `_dyna_goal_reachable` pre-solver;
- `s_exog` attribute blacklisting;
- within-scope singleton explaining-away.

These were removed. Only the post-audit results below (`fix25`–`fix27`) are scientific results of this phase.

### 3.2 Post-audit results (deterministic)

Strict gates on seed 791 (G-D6 checks language independence, trap calls, `PI06` round trip, isolation and resume):

| Gate | `fix25` | `fix26` | `fix27` (final) |
| --- | --- | --- | --- |
| G-D1 entity analogy | fail | fail | fail |
| G-D2 bypass vs locked route | fail | fail | fail |
| G-D3 coupled override | fail | fail | fail |
| G-D4 prioritized chain | pass* | fail | fail |
| G-D5 clutter and continuous R² | pass | fail | fail |
| G-D6 integrity | pass | pass | pass |
| **Total** | 3/6 | 1/6 | **1/6** |
| Unit tests | full suite not run | 20/29 | **23/29** |

\* In `fix25`, G-D4 passed only because the check was `<=`: uniform and prioritized replay executed identical code
(`abs_err_s0 = 2.963616` both), since rollouts spent the whole budget before `run_backups` was called. `fix26`
restored the strict `<`.

Final gate values (`fix27`, `runs/phase_kdyna_dev/v2_fix27/791/gates.json`):

| Gate | Values |
| --- | --- |
| G-D1 | Domain A pre, Domain B, Domain A post all solved; `max_delta_estar_mid = 0.0`; `best_r_b = key_r = 2`; `we_cos = 0.9722`; `we_margin_over_door = 1.0232`; 3 concepts; distractor never probed (`distractor_post_min = 1.0`) |
| G-D2 | open bypass solved in 10 steps (optimal 8, 0 pickups); locked route solved in 32 steps (optimal 12, 1 pickup) |
| G-D3 | coupled effect happened; not solved in 68 steps; `keys_picked = [0, 1]` (near `key_A` first); 1 wrong-key selection |
| G-D4 | `v* = -10`; `abs_err_s0` B0 5.894, B16 uniform 4.753, B16 prioritized 5.410; B16 episode solved in 14 steps (optimal 10) |
| G-D5 | clean and 32-clutter two-room layouts not solved within 64 steps; continuous R² solved in 29 steps; `w_fast = 16,384` bytes |
| G-D6 | pass: 0 language-independence violations, 0 trapped `astar`/`Sweep`/`Search`/`h_rel` calls, `PI06 = 3,926,904` bytes (< 5.00 MiB) with exact round trip, frozen isolation unchanged, bit-identical `R3a` episode-6 resume |

Dev seed 811, late episodes of `R1a/R2a/R3a` (16 in total): solved count, mean of the three per-stage late solve
rates, and mean of the three per-stage late PAR-2 values.

| Arm | `fix25` solved | `fix25` rate | `fix25` PAR-2 | `fix26` solved | `fix26` rate | `fix26` PAR-2 |
| --- | --- | --- | --- | --- | --- | --- |
| `astar_k3_parent` (frozen K.3) | 12/16 | 0.750 | 37.75 | 12/16 | 0.750 | 37.75 |
| `dyna2_entity_full` B192 | 7/16 | 0.417 | 61.25 | 0/16 | 0.000 | 80.39 |
| `dyna2_entity_full` B96 | 6/16 | 0.361 | 58.42 | 0/16 | 0.000 | 80.39 |
| `dyna2_entity_full` B32 | 5/16 | 0.306 | 67.31 | 0/16 | 0.000 | 80.39 |
| `dyna2_b0` | 1/16 | 0.083 | 78.5 | 0/16 | 0.000 | 80.39 |
| `dyna2_mlp_comparator` | 7/16 | 0.417 | 61.4 | 0/16 | 0.000 | 80.39 |
| `dyna2_no_entity_analogy` | 5/16 | 0.306 | 66.8 | 0/16 | 0.000 | 80.39 |
| `dyna2_temp_only_no_consolidate` | 5/16 | 0.306 | 66.8 | 0/16 | 0.000 | 80.39 |

In `fix26` every Dyna arm also failed preservation (`R2b` 0/12 for B192, 8 `R3c` decoy pulls). The `fix26` regression
was traced to the epistemic-arbitration rule vetoing goal execution on every step; `fix27` replaced it but was not
run on 811. In `fix25` the `dyna2_no_entity_analogy` and `dyna2_temp_only_no_consolidate` arms were bit-identical
(the second never built a concept bank), so `fix25` gives no clean analogy ablation.

### 3.3 What succeeded (carried forward to K.4)

**Temporary-to-permanent entity analogy.** In `fix27` G-D1 the agent solved Domain A, then Domain B with disjoint
action IDs and attributes, then Domain A again, end to end through `begin_episode / select / observe / end_episode`.
The permanent bank did not move mid-episode (`max_delta_estar_mid = 0.0`); after consolidation Domain B's key
embedded onto Domain A's key concept (`best_r_b = key_r`, `we_cos = 0.9722`, margin over the door concept
`1.0232`); and in `fix26`, where the deceptive distractor was probed, the posterior suppressed it to
`distractor_post_min = 0.0`. G-D6 passed in every post-audit round. The gate is a single-seed development check,
not a confirmed result.

### 3.4 What failed and why flat linear-tile Dyna-2 is retired

1. **Undiscounted SSP cyclic pocket depression, $O(|C| \cdot \Delta V) \gg B$.** Correct values are reached only by
   depressing whole pockets of mutually bootstrapping `(pos, ori, carry)` states. G-D2 needed 10 steps for an
   8-step bypass and 32 for a 12-step locked route; G-D4 needed 14 for 10; G-D3 picked the near `key_A` first; G-D5
   timed out on the two-room layouts while solving continuous R². Depressing 56–80 such states by 10–15 units each
   needs hundreds of backups, more than `B = 192`. Raising the coarse tiles' share does not help: uniform tile
   weights with $\alpha = 1.0$ (`fix25`) drove off-policy $\gamma = 1$ semi-gradient updates to the `-128` clamp.
2. **Euclidean coarse-tile wall aliasing.** Coarse tiles in ambient $\mathbb{R}^d$ hash states on opposite sides
   of a one-cell wall into shared buckets, so value transfers across walls instead of along transitions.
3. **Geometry-blind `V_theta(s, g)`.** The set-pooled entity and blocker potentials receive identical inputs in
   G-D2's open-bypass and closed-cut rooms and have no entity-to-entity or multi-hop relations.
4. **Physical-state-only planning.** Planning states hash only `(pos, v, carry, mut_hash, v2)`, not belief state
   ($\tilde{\Phi}_E$, `ix_tried`, unknown action loci), so epistemic and goal value cannot be planned together; a
   separate arbitration rule has to choose between them. In `fix27` G-D1 the goal controller took the opened
   route and the distractor was never probed.

Two mechanical test interactions were left unpatched at closure:

- `test_deceptive_lookalike_decoy_discarded_online` drives the agent through `K3R.inject`, which bypasses
  `select()` and `_sync_analogy`, so the concept bank stays at one concept (`bank.count() = 1`).
- In G-D4, rollouts with zero backups during simulation leave `s_0` at priority 0 behind 16 leaves at priority
  1.0, so prioritized replay spends its 16 backups on the leaves.

## 4. Computation and ledger accounting

### 4.1 Theoretical costs (per decision, `B` = planning budget)

- `w_fast` lookup and backup: `O(K_TILE) = 4` operations; storage fixed at 4,096 float32 (16 KiB), independent of
  clutter count and coordinates.
- Planning: at most `B` `V_theta` expansions and at most `B` counted backups; each prioritized backup scans the
  256-slot ring (`O(K_SIM)`) and its at most 16 predecessors.
- Entity analogy: `O(P · R · D)` for `P` prototypes, `R ≤ 32` concepts and `D`-dimensional codes per sync.

### 4.2 Measured memory (deterministic, from the `fix26` dev JSON; unchanged by `fix27` except as noted)

| Item | `backend 0` (bilinear) | `backend 1` (MLP comparator) |
| --- | --- | --- |
| `RelCore` parameters | 21,820 float64 (174,560 B) | 22,693 float64 (181,544 B) |
| Optimizer and EWC anchor state | 872,800 B | 907,720 B |
| Total persistent `PI06` | 3,926,904 B | 3,970,104 B |

`PI06` breakdown (backend 0): kinematic tables and bank 1,625,056 B; optimizer and anchor 872,800 B; causal
contexts and setters 438,176 B; replay 286,848 B; neural parameters 174,560 B; prompt and V1 replay 163,856 B;
prompt statistics 105,000 B; reward regression 99,584 B; overrides 98,320 B; entity concept bank 27,688 B; LSTD
trajectories 640 B. The frozen K.3 parent is 3,894,440 B.

Transient scratch per agent (not persisted): `w_fast` 16,384 B; priority ring 121,664 B; rollout fringe 576 B
(816 B in `fix27`, which moved 240 B of continuous-coordinate offsets here from the search-workspace slot);
component cache 196,848 B; trajectory buffer 153,408 B; temporary analogy 108,544 B; total 597,664 B.

### 4.3 Development and selection cost (nondeterministic timing)

All entries of `runs/phase_kdyna_dev/dev_ledger.jsonl` (2026-12-05 11:33 to 2026-12-07 08:53 +0530; CPU 12 threads,
`user_sys_cpu_s` is child CPU including workers; RSS is the largest single process). Every entry counts as
pre-freeze selection and tuning cost.

| Group | Commands | Summed wall (s) | Summed CPU (s) | Max RSS (KiB) | Non-zero exit |
| --- | --- | --- | --- | --- | --- |
| `v1`, 2026-12-05 (seeds 811–814) | 12 | 1,602.3 | 10,122.2 | 406,284 | 0 |
| `v2`, 2026-12-06 (seed 791) | 414 | 8,155.1 | 8,303.4 | 446,244 | 181 |
| `v2`, 2026-12-07 (seeds 791 and 811) | 153 | 7,987.3 | 28,489.7 | 444,744 | 41 |
| **All** | **579** | **17,744.6** | **46,915.3** | **446,244** | 222 |

By seed: 791 — 486 commands, 10,401.3 s wall, 10,563.6 s CPU; 811 — 90 commands (9 `v1`, 81 `v2`), 6,600.7 s
wall, 30,417.0 s CPU; 812, 813, 814 — one `v1` dev run each (280.4, 274.3 and 187.9 s wall); 815–820 — none.
Non-zero exits are mostly failing unit-test and gate runs during development.

The final rounds: `fix26` unit tests 163.4 s, gates 90.1 s, dev 811 359.9 s wall / 2,128.8 s CPU (runtime JSON:
2,002.8 s aggregate worker CPU over 10 jobs, 10 workers, numpy 2.5.4, scipy-openblas); `fix27` unit tests 141.3 s,
gates 55.7 s.

### 4.4 Missing or incomplete cost data

- The initial 2026-12-06 `v2` implementation runs before the `review-gates-check` entry (2026-12-06 12:17 +0530)
  were not wrapped in `kdyna_cost_ledger`; their cost is unrecorded.
- Some `v2` diagnostic scripts were run from outside the repository (an external scratch directory); they are
  ledgered, but the scripts are not in the repository.
- Dev seed 811 was run during `v2` diagnosis (`fix1`–`fix26`), so its results include selection effects. Seeds
  815–820 were never touched.
- The `fix27` core has no dev run, no per-step latency measurement and no runtime JSON.

## 5. Closure rationale

The flat linear-tile Dyna-2 planner failed for structural reasons (sections 3.4.1–3.4.4) that bounded budget
increases or weight changes do not remove, and after the shortcut audit it never matched the frozen K.3 A*
parent on late `R1a/R2a/R3a` (best 7/16 against 12/16, `fix25`). Running smoke 815 on this core would only measure a known failure, so
the phase closes at the development hold. The entity-analogy components are carried forward to K.4; the planner is
to be redesigned there, with the four failure modes above as requirements.
