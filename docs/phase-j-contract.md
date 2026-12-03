# Phase J contract — numeric relational-matrix core (`src/phase_j_core/`)

2026-12-03. Design: [phase-j-design.md](phase-j-design.md). Rules:
[language-independent-architecture.md](language-independent-architecture.md),
[computation-reporting.md](computation-reporting.md), [literature-review.md](literature-review.md).
Runner: `experiments/phase_j_contract.py`. Dev tests: `tests/test_phase_j_core_dev.py`.

**Frozen core:** `FROZEN_PHASE_J_CORE_SHA256` is recorded in the runner and in the freeze section at the
end of this file. Seeds: dev `751–754` (output outside `reports/`), smoke `755` only, confirmation
`756–760` need explicit human approval (`PHASE_J_CONFIRM_APPROVED=1`) and are **not** run under this
contract. Frozen historical code (`src/general_core`, `src/trained_core`, `src/phase_i_core`,
`src/phase_i2_core`, `experiments/adapters/*`, `reports/phase-*`, `README.md`) is untouched; the runner
re-verifies the historical locks and the adapter audits.

## 1. What was built (and how it differs from the design)

| Design element | Implementation | Status |
|---|---|---|
| Numeric state, primary vs derived geometry | `state.py`, `effects.py`: scopes keyed by an integer schema hash; `X_disc`, positions, continuous values, `R_obs` edge arrays; derived occupancy/front cell never part of a delta | as designed |
| Pre-action contexts κ = (a, locus occupancy, partner prototype) | κ table; occupancy 0/1 plus 2 = locus undefined (kinematics of that orientation not yet seen, or ego-only action); failures with no success stay in their own κ | as designed (+ code 2) |
| Role A `CalibratedRelMatrixCore` | `relcore.py`: shared basis `B_h` (H=8, d=32), K=2 branches, centred LSE, smooth norm, learned null role, parent-masked context gating, per-slot additive parent log-odds, class-weight correction, temperature scaling, Laplace moderation, UCB/LCB | as designed; **added** additive parent term and Markov-blanket masking (below) |
| Role B delta maps | slot signatures over roles (focal, patient, arg1, inventory), value maps, edge ops, continuous maps | as designed |
| Role C composition | `composition.py`: Boolean max-product composition; CLUTRR hop-by-hop `h ← sNorm(h M_r)` on the shared basis with `M_r^T` for reverse hops, multi-hop path loss | as designed |
| V1 predicates | integer descriptor rows `[type, a, b, c]`; greedy conjunctive cover with description-length preferences and evidence minima; recomputed from scratch | as designed |
| V2 setters, UNRESOLVED/PROVISIONAL/IDENTIFIED | `causal.py`: intersection screening (necessary group) or sufficiency screening (stochastic latent); randomized treatment vs matched-delay control probes (≤ 4 per scope); ln BF ≥ 2.5, control rate ≤ 0.2, no co-candidates | as designed |
| V3 skills | `skills.py`: O(T) backward slice → `int16[8,4]` microcode (ACT_GOAL, ACQUIRE, SET, TRANSFORM); SET rows compiled only for IDENTIFIED setters; Role A initiation slot per skill | as designed |
| Cross-scope alignment (ULTRA incidence + Sinkhorn) | **not implemented**. Transfer uses scope-free skill opcodes (template re-weights exploration) and recurring predicate types | deviation |
| `rollout_deletion_pruning_ablation` | **not implemented** (no rollout-deletion slicer exists) | deviation, listed in receipt |
| `legacy_views3_all_defects_control` | re-implementation of the I.2 defect set inside this engine (3 stacked `eps=1e-8` normalisations with zero partners, uncentred LSE, no calibration, pose leak) — not the I.2 code | labelled control |
| `PI03` checkpoint | `persist.py`/`state_io.py`: raw typed buffers behind an int64 header; parameters, EWC anchors, empirical Fisher (pending + accumulated), calibration, sample memory, tables, PRNG counter | as designed |
| Language-independence audit | `verify_language_independence` in the runner (AST): no json/pickle/ast/importlib, no reflection or isinstance dispatch, no string literals in comparisons/branches/match, no string-keyed dicts or subscripts, no lambdas/closures; perimeter `interface.py` ≤ 120 LOC | as designed |

**Two engine choices not in the design, applied identically to every backend:** (1) when a slot's
parent literals separate all retained outcomes, the slot is scored on parent-masked context only
(entity codes replaced by the null role); codes return if separation breaks. Consequence: on many
single-hop interactive decisions the bilinear core and the MLP see the same inputs, so their
difference shows mainly where outcomes are not separated by parents and on composition (CLUTRR).
(2) A parent added by invention warm-starts the slot as a soft AND gate (`+4` per parent).

## 2. Arms

`numeric_relmatrix_full`, `fair_adapted_mlp_numeric` (MLP scorer, same EWC/fast parent terms, neutral
init), `legacy_views3_all_defects_control`, `overflow_fixed_only_views3_ablation`,
`pose_leaky_relmatrix_ablation`, `uncentered_lse_uncalibrated_ablation`,
`observational_no_confirm_ablation`, `no_skill_operator_slot_ablation`, `flat_microcode_no_call_ablation`,
`no_transport_s_nodes_ablation`, `continual_weights_only_no_vocab`, `incompatible_curriculum_control`,
`cold_start_full`, `no_latent_var_invention`, `history_k_baseline`, `untrained_random_weights_core`.
Job list: `build_jobs` in the runner (46 jobs per seed).

## 3. Pass bars (seed 755)

1–3. For each of C1, C2, C3: full late ≥ 0.80 and no-V2 late ≤ 0.35; full early AULC (eps 1–6) beats
cold start, no-vocab and incompatible by ≥ 0.25 (or ≥ 0.90 with ≤ 60 % of early steps); full − untrained
late ≥ 0.40 with untrained inference calls > 0. (9 bars)
10. Fair MLP late minus full ≤ 0.125 on C1, C2, C3, B4 and (scaled by 250) B5d.
11. CLUTRR k3–6 ≥ 0.85 and full > MLP on k5–6.
12. Online pre-update ECE of full ≤ uncentred/uncalibrated ablation on C1 and C2.
13. C_confounded: full does not identify the decoy and compiles no SET row from it; the observational
    ablation compiles one. 14. Full target late ≥ observational target late.
15. Tier B competence: B2, B3, B4, B5c late ≥ 0.70 and B5d ≥ 165. 16–17. B5a / B5b late ≥ 0.70 and
    early gain ≥ 0.20 over cold start (or ceiling clause). 18. B6 retention ≥ 0.90 on all four.
19. C1 recycled ids late ≥ 0.875. 20. P50 step latency ≤ 8.0 ms on every track.
21. PI03 < 5 MiB and exact round-trip SHA on every audited run. 22. Mid-stream save/reload continued
    learning: max |Δθ| == 0 and equal state SHA. 23. Untrained makes inference calls on every Tier B stage.

Verdict: all 23 pass → request confirmation; otherwise HOLD. Either way the run stops for human review.

## 4. Prior work

Shared survey: [prior-work.md](prior-work.md) (Phase J entry, 2026-12-03). Components map to: bilinear
relational scoring with a shared basis (RESCAL/DistMult-style bilinear forms; R-GCN basis decomposition,
Schlichtkrull et al. 2018) **[familiar]**; compositional path training (Guu et al. 2015) **[read via
review]**; temperature scaling (Guo et al. 2017) and probit/Laplace moderation (MacKay 1992)
**[search summary]**; EWC with empirical Fisher (Kirkpatrick et al. 2017) **[familiar]**; greedy
conjunctive covering for V1 (FOIL/elimination-style concept learning) **[familiar]**; setter
identification by randomized intervention with Bayes-factor acceptance (Pearl; Kass & Raftery)
**[familiar]**; optimism-driven exploration (R-max family) **[familiar]**; backward program slicing for
skills (Weiser 1981) **[familiar]**; STRIPS-like relative effect models / object-oriented MDPs **[familiar]**.
What theory already predicts: CLUTRR composition favours the shared bilinear algebra over an MLP (I.2
saw 0.94 vs 0.82); with Markov-blanket masking, single-hop interactive tasks should show little scorer
difference. Known failure modes accepted: one-positive conjunction overfitting (mitigated by evidence
minima, recomputation, censoring); exploration cost on large grids; per-episode re-randomised dynamics
(SymbolicAlchemy chemistry) defeat persistent effect maps. Nothing here claims novelty.

## 5. Computation

Dimensions: entity features 53, d = 32, H = 8, K = 2, 256 core slots (224 effect + 32 skill), 8 parents
per slot, 192 descriptors and 16 history codes per scope, 64 latents, 32 skills × 8 rows, sample memory
3,072 (≤ 64 per κ), novelty table 8,192, CLUTRR 64 relations × 8 anchors. Training: Adam, lr 0.03
(parent/bias terms ×3), 40 steps per episode-end consolidation, 20 per surprise, batch ≤ 256, L2 0.05 on
interaction terms, EWC λ = 1. Planner: macro budget 30 (×4 for non-spatial), navigation BFS ≤ 500 poses.

Orders (per call): Role A score O(F·d + H·d²) ≈ 10⁴ MACs (memoised); training step O(B(F·d + H·d²));
navigation O(cells · orientations · locomotion actions); macro search O(budget · candidates) scores,
candidates deduplicated by context; invention O(samples_κ · descriptors · parents); Role C step
O(paths · hops · anchors · d²). Storage: PI03 ≈ 3.7 MB, of which inference subset ≈ 2.6 MB
(parameters ×4 copies for anchor/Fisher, sample memory ≈ 1.8 MB). Raw samples are retained as descriptor
bits and entity features, not observations.

Selection/tuning cost: development ran on dev seeds 751–752 only, as many short single-thread stage runs
(each 2–500 s) and two full dev passes (751: 46 jobs, 10 workers; 752: 46 jobs, 11 workers). Wall/CPU of
the individual tuning runs were not logged and are **unmeasured**; the full-pass runtime receipts are in
the dev output directories (not committed). Smoke cost is in `reports/phase-j-smoke-runtime.json`.

## 6. Freeze

Recorded at freeze time below and in `experiments/phase_j_contract.py`.

- `FROZEN_PHASE_J_CORE_SHA256 = 1ce694ec036d4982c324eda5ac06468082a8e095c347e71ade8f2f0def5c6b6a` (13 files in `src/phase_j_core/`), frozen 2026-12-03.
- Dev evidence before freezing (seeds 751–752, not results): C1 late 1.00 / 0.75, C2 late 0.75 / 0.875,
  C3 target 0.00 on both, CLUTRR full 0.92–0.94 vs MLP 0.86–0.87, Tier B stream BoxPush 1.00 (752),
  mid-stream PI03 gate exact. C3's final task and its latency are known weak points going into the smoke.
