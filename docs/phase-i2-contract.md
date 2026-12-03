# Phase I.2 contract: Causal Compositional Constructor

Frozen 2026-12-03, before the smoke run. Design: [phase-i2-design.md](phase-i2-design.md).
Development history: [phase-i2-regression-diagnosis.md](phase-i2-regression-diagnosis.md) and
[phase-i2-remediation.md](phase-i2-remediation.md).

**Seed policy.** Development used seeds 31, 33, 35 and 37 only. The smoke run uses **seed 660
only**, and then stops for human review. Confirmation seeds **746–750** stay unused until a human
approves them; the runner refuses `--mode confirm` unless `PHASE_I2_CONFIRM_APPROVED=1` is set.

## 1. Frozen artifacts

| Artifact | Lock |
| --- | --- |
| `src/phase_i2_core/` (10 files, 17,484 lines) | SHA-256 `4bbf760b90f4097d0a340267a92405303be8c1e2863998bffbeb2c54309e921e` (`FROZEN_PHASE_I2_CORE_SHA256`) |
| `src/phase_i_core/`, `src/trained_core/`, `src/general_core/`, `experiments/adapters/*` | Unchanged; checked by the Phase I.1 runner's `verify_freeze_and_adapters`, which this runner calls |
| `src/phase_i2_core/planner.py` | AST audit: zero `skill_kind` references (checked at run start) |
| Runner | `experiments/phase_i2_contract.py` |
| Curricula | `experiments/phase_i2_curricula.py` (C3 plus re-exported C1/C2) |
| Unit tests | `tests/test_phase_i2_core_dev.py`, 9/9 passing at freeze |

Per-file hashes are recorded in the scientific receipt (`freeze_audit`).

The runner reuses the Tier B code in `experiments/phase_i1_contract.py` without editing it. At import
time it rebinds that module's agent factory and agent classes to the Phase I.2 agent, and it does
this again in each spawned worker.

## 2. Changes made after the design

These changes come from development on seeds 31–37; each document above gives the evidence.
1. Sleep at episode boundaries, timeouts included (`sleep_on_episode_timeout`). Without it, D3
   never ran its audits.
2. A repair refutation applies only to the entity class it failed on.
3. When unrefined witness bindings cover every static attribute, the entity class falls back to the
   entity-kind attribute.
4. V2 discovery also starts when V1 leaves at least half of a mode's outcome entropy unexplained.
5. In the explorer's undirected fallback, attach and detach actions are penalised while the agent is
   holding something, to stop pickup/drop ping-pong.

Expiring provisional setters was tried and removed, because it deleted correct setters.

## 3. Prior work

See the dated 2026-12-03 entries at the top of [prior-work.md](prior-work.md). One covers the design
(§1 of the design); a second covers the changes above. In short:
- The episode-boundary update and object-type abstraction are standard methods (episodic updates;
  object-oriented MDPs).
- Class-bound refutation follows context-specific hypothesis elimination.
- The relative trigger is one minus Theil's uncertainty coefficient. It addresses the
  class-prevalence dependence of a log-loss threshold.

The study adds nothing methodologically new beyond the design. These changes are defect repairs.

## 4. Protocol

Per seed, 40 jobs:
- **Tier B:** the continual stream B1→B6 for three arms (`causal_constructor_full`,
  `matched_simple_transition_baseline`, `untrained_random_weights_core`); four cold-start targets
  (B5a–B5d); and two HiddenLock controls (`no_latent_var_invention`, `history_k_baseline`).
- **C1 and C2:** the eight retained arms (full, `continual_weights_only_no_vocab`,
  `incompatible_curriculum_control`, `cold_start_full`, `no_latent_var_invention`,
  `matched_simple_transition_baseline`, `history_k_baseline`, `untrained_random_weights_core`).
- **C1 with recycled ids:** full arm only.
- **C3:** 14 arms. These are the six retained arms (`matched_simple_transition_baseline` and
  `history_k_baseline` left out to bound cost) plus the eight §3.1 mechanism arms:
  `no_cf_pruning_stitch_ablation`, `backward_relevance_slicing_ablation`,
  `no_l2_setter_confirm_ablation`, `no_transport_s_nodes_ablation`,
  `flat_synthesized_constructor_ablation`, `fixed_skill_families_i1_baseline`,
  `interpreted_constructor_ablation` and `l1_observational_system_baseline`.

Each arm is a `PhaseI2CoreConfig` setting (`_ARM_CONFIG` in the runner). The cold-start and untrained
arms skip the source stages.

Command (from a clean checkout of the freeze commit):

```text
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/phase_i2_contract.py --mode smoke --workers 3
```

Outputs: `reports/phase-i2-smoke.json.gz` (deterministic, `mtime=0`) and
`reports/phase-i2-smoke-runtime.json` (timing, hardware, git state at start and end).

## 5. Pass bars (22 checks)

These are the bars of design §5, made operational as follows.

**Tier A, for each of C1, C2 and C3 (9 checks):**
- Full-arm target late solve ≥ 0.80, and `no_latent_var_invention` ≤ 0.35.
- The full arm beats `cold_start_full`, `continual_weights_only_no_vocab` and
  `incompatible_curriculum_control` on early AULC (episodes 1–6) by ≥ 0.25. Alternatively it passes
  with full early ≥ 0.90 and mean steps over episodes 1–4 ≤ 0.60 × the control's.
- `untrained_random_weights_core` scores ≥ 0.40 below full on late solve, with inference calls > 0.
  This makes "collapses near chance" operational, as in Phase I.1.

**C3 mechanism checks (3 checks):**
- **H1a:** full beats `no_cf_pruning_stitch_ablation` by ≥ 0.25 on overall solve, or on early AULC.
- **H2a:** full has ≤ 0.35 × the outer WA* expansions per solved target episode of
  `fixed_skill_families_i1_baseline`, and beats it by ≥ 0.20 on overall solve. Alternatively it beats
  it by ≥ 0.20 early AULC while that baseline reaches ≥ 0.80 late.
- **H2b:** a hierarchical DAG is admitted (call depth ≥ 2 with ≥ 2 distinct submodules), and ≥ 8 of
  16 target episodes use a hierarchical program.

The design also asks for H1b (`backward_relevance_slicing_ablation`) and the flat-versus-hierarchical
comparison. Both are *reported* (`c3_reported_comparisons`: solve rates, expansions, library size),
not barred, as the design specifies.

**Tier B (5 checks):**
- CLUTRR k=3..6 ≥ 0.85, with views3 above simple_mlp on k=5,6.
- B2, B3, B4 and B5c late ≥ 0.70, and B5d ≥ 165.
- B5a and B5b each: late ≥ 0.70, and either early (episodes 1–4) ≥ 0.20 above cold start, or
  continual early ≥ 0.95 with steps to first solve ≤ 0.65 × cold.
- B6 retention ≥ 0.90 on all four retained stages.

**Integrity (5 checks):**
- **Anti-Minton:** on an unrelated task, the expansion ratio with the program library on versus off
  is ≤ 1.10, with no programs indexed for an unrelated role.
- **C1 recycled ids:** late ≥ 0.875 and ≥ 0.875 × C1 late.
- **Latency:** single-thread P50 `select_action` latency ≤ 8.0 ms on every track.
- **PI02:** persistent state < 5,242,880 B with an exact SHA round-trip on every audited run.
- **Untrained inference:** the untrained core makes inference calls on every Tier B track.

## 6. Expected outcome, from development evidence

A dry run of this runner on development seed 31 (12 workers, so latency is inflated) passed
**17/22**. Logs are in `reports/phase-i2-diagnosis/remediation/dev-dryrun-seed31/`. Based on that and
the Tier B streams on seeds 31, 33, 35 and 37, these bars are expected to be at risk on seed 660:

| Bar | Development evidence |
| --- | --- |
| H1a | Fails at seed 31: the unpruned ablation scored *higher* (overall 0.875 vs 0.75, early 0.67 vs 0.33). |
| H2a | Fails at seed 31: the expansion ratio passes (0.24), but fixed families solve as often (0.75) and start faster. |
| Tier B external competence | B5c late is 0.375 / 0.50 / 0.875 / 0.875 on seeds 31 / 33 / 35 / 37 (cold start 1.00). On seeds 31–35 this does not depend on the V2 trigger change. |
| B5b HiddenLock | Late 0.33–0.83 across development seeds, and no early gain over cold start. No setter is confirmed (candidate-ordering limit). |
| Latency | Several tracks above 8 ms at seed 31: the simple_mlp arm, controls without vocabulary, and B5b/B5c in the stream. |

Also known: C3 D2 at seed 31 (0.50) and C2 D1 at seed 35 (0.00) are below 1.00 as source stages.
These are not bars.

## 7. Computation

The dimensions, budgets and complexity orders are design §4.1–4.3, unchanged. The development changes
add:
- O(R·|σ|) per repair choice, for R stored refutations and signature length |σ|;
- O(|σ|) per class fallback;
- O(W) per mode per sleep for the trigger, with W ≤ 64 witnesses.

Persistent state: the largest PI02 checkpoint in the dry run was 2,133,797 B, under the 5 MiB cap.

Measured cost before the smoke run:
- **This runner on seed 31:** 372.9 s wall and 3,733.7 s aggregate worker CPU, with 12 workers; peak
  worker RSS 714,556 KiB.
- **Diagnosis investigation:** at least 589.9 s wall (`reports/phase-i2-diagnosis/runtime.json`).
- **Remediation development:** about 60 single-threaded curriculum or stream runs of roughly 1–10 CPU
  minutes each. These were not timed individually, so this is an estimate.

Timing is nondeterministic and is kept in the runtime receipt, separate from the scientific receipt.

## 8. Stop gate

Run the smoke command above once, on seed 660, from a clean working tree (`git_at_start.dirty` must
be false). Write the report, then **stop for human review**. Do not run seeds 746–750.
