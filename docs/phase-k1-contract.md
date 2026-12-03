# Phase K.1 Contract — Spatial & Group Geometry Vertical Cut (`src/phase_k_core/`)

> **Status:** frozen before smoke (`2026-12-04`). Program: [phase-k-program.md](phase-k-program.md) §3.
> **Core lock:** `FROZEN_PHASE_K1_CORE_SHA256 = e7f2b610534dfe597c69c8f43338f5a736ca8814813a21f4b401fc1917d64ca9`
> (10 files, 1,600 effective LOC). Also locked: Phase J `1ce694ec…`, Phase I.2 `4bbf760b…`, and the earlier cores and
> adapters through the Phase J audit, reused read-only.
> **Seeds:** dev `761–764` (used), smoke **`765` only**, confirmation `766–770` require `PHASE_K1_CONFIRM_APPROVED=1`.
> **Runner:** `experiments/phase_k1_contract.py` · worlds `experiments/phase_k1_worlds.py` · dev ledger
> `experiments/k1_cost_ledger.py` · dev tests `tests/test_phase_k1_dev.py` (10 tests, all pass on 761–764).

---

## 1. What K.1 tests

One complete loop on opaque-ID oriented grid worlds: learn C_4 ⋉ Z² kinematics (S1), reuse them on a schema with new
action IDs, ego codes, attribute IDs and a hidden D_4 coordinate frame (S2), override local violations without touching
the reused skill (S3a ice, S3b portal, S3c chirality zone), and keep S1/S2 competence with frozen weights (S4).

## 2. Implementation, and where it departs from the program

| Program element | As implemented | Departure |
|---|---|---|
| Pillar 1 `CalibratedRelMatrixCore` (d=32, H=8, K=2) + matched MLP | Role A contact scorer, slots PASS/PUSH, numpy float64 with manual gradients, Adam (lr 0.02, 40 steps per episode end) | The scorer only predicts contact classes. MLP scorer has 5,682 parameters vs 10,370 for the relmatrix (not parameter-matched). |
| Precision-weighted anchor, `F_tot += F_scope` | Implemented exactly as the program writes it, applied at scope switches, with stratified replay (4 rows per prior scope and slot) and per-scope temperature/Laplace | The program cites Huszár (2018) for this rule. Huszár's rule is the opposite: one penalty anchored at the *latest* parameters. The implemented rule is the completed square of the per-task penalty sum (Schwarz et al. 2018 Eq. 6). See [prior-work.md](prior-work.md). |
| `canon_bank` snapshot at S1 completion | Written automatically when a scope's empirical table covers all actions × 4 egos with no contradictions; stores next-ego/displacement tables + σ (8 dims) + J (channels 0–2) | σ has 8 dimensions, not 12. J channels 3–5 (ULTRA incidences, K.3) stay 0. |
| Pillar 2: Frank–Wolfe/Sinkhorn matching, ≤ 4 probes | Exact version space over 192 frames (24 ego bijections × 8 D_4 elements) with per-action canonical-candidate masks; probes choose the action with the most distinct surviving predictions | No Frank–Wolfe. Sinkhorn (15 iterations) is only a bank-entry ranker, unused with a single entry. Unit test: ≤ 4 probes after each action has run once (8 random gauges × 4 dev seeds). |
| Pillar 3: locus override, `w_prior = exp(-2S)/(1+n)` | Exact level (scope, layout hash, state, action) → realized next state; class level (scope, prototype, translate/rotate) → effect in the predicted-motion frame; non-local or inconsistent classes become *unreliable* (uncertainty cost W·H) | As specified. A live episode pose graph (observed state-action → next state) is added and used where the kinematics are still unknown. |
| Pillar 4: incremental graph + `B_sweep = 16` prioritized sweeping | Graph over (cell, ego slot) rebuilt vectorized on model change; **full Bellman re-solve** on every change; exploration value toward novel transitions; LRTA* fallback | Bounded prioritized sweeping is **not** implemented: the re-solve is unbounded (median 0.53 ms, 21 sweeps on 11×11×4). The `no_backward_sweep_ablation` solves once per episode with non-local edges dropped and then applies only the LRTA* backup. |
| Weights frozen vs live state | Frozen: no scorer training, no bank writes, no persistent scope or override writes; an unknown scope becomes an *ephemeral* scope re-aligned every episode | As specified. |
| Free-space assumption | Never-entered prototypes are treated as passable (D* Lite) and become exploration targets when the goal is unreachable | Not in the program; needed for opaque attribute IDs. |

Group-composition probe (B7): each probe model has its own embeddings. The operator model uses a trainable copy of the
shared basis (8,320 parameters); the MLP is width 114 (8,322 parameters). Both are trained on one-step canonical ego
transitions (1,000 Adam steps) when the bank entry is first written, and **evaluated immediately after S1**. The end of
stream is reported separately, because later scorer training moves the shared basis.

## 3. Worlds (`experiments/phase_k1_worlds.py`)

Ground truth: 6 actions (turn left/right, forward, backward, noop, interact), 4 orientations, forward pushes a crate if
the cell beyond is free, walls block. Each schema draws fresh opaque action IDs, ego codes, attribute keys and values.
S2/S3 report coordinates through a random D_4 element plus an offset. S2 walls also carry a 2-valued distractor colour,
and the focal entity an extra static attribute. Episode budget = **3 × optimal steps** (BFS over true dynamics including
the crate). "Late" = second half of a stage's episodes.

| Stage | Episodes | Layout |
|---|---|---|
| S1 | 10 | 7–9² room, 1–2 wall segments, 1 crate, S1 schema (identity frame) |
| S2 | 12 | 9–11² three-room maze with doors, 1–3 decor cells, optimal 14–24 steps, S2 schema |
| S3a ice | 12 | fixed 11² map: the Euclidean route crosses an ice corridor that slides past the doorway into a dead end; the true route is a longer rough corridor |
| S3b portal | 12 | fixed 11² map split by a full wall; one pad in the far corner teleports across |
| S3c chirality | 12 | fixed 11² map: the route turns twice inside a zone where left/right turns are reversed |
| S4 | 8 + 8 | fresh S1 layouts (S1 schema, crates) and fresh S2 layouts (S2 schema), weights frozen |

## 4. Arms (11 jobs + PI04 mid-stream job)

`k1_relmatrix_full`, `fair_adapted_mlp_numeric` (backend 1), `cold_start_k1` (fresh agent per stage, S2 and each
S3), `no_analogy_ablation` (no alignment), `zero_train_analogy_probe` (S1, then S2 frozen), `rigid_analogy_no_override`
(no override tables), `no_backward_sweep_ablation`, `tabular_lrta_star_baseline` (fresh per stage, LRTA* on a
Manhattan table, empirical kinematics), `destructive_global_update_ablation` (no overrides; surprises overwrite the
canonical bank; no EWC/replay), `naive_ewc_overwrite_control` (anchor ← θ, F ← F_scope, no replay),
`untrained_random_weights_core` (frozen from init, empty bank, all stages). Mid-stream: save at the S3a episode-6
boundary, continue S3a 6–11 + S3b uninterrupted vs from a reload into a fresh agent.

## 5. Pass bars (as coded in `evaluate_pass_bars`)

- **B1** full S1 late ≥ 0.95 and untrained S1 late ≤ 0.20.
- **B2** S2 early (eps 1–4) solve beats `cold_start_k1` and `no_analogy_ablation` by ≥ 0.30, or full early ≥ 0.90 with
  early mean steps ≤ 0.60× the control's; and full S2 late ≥ 0.95.
- **B3** zero-train S2 late ≥ 0.85 and untrained S2 late ≤ 0.15.
- **B4** on each of S3a/b/c: full late ≥ 0.85, rigid late ≤ 0.35, difference ≥ 0.50.
- **B5** mean steps over S3a/b/c eps 1–6: full ≤ 0.75× cold and ≤ 0.75× LRTA*; and on S3b full beats no-sweep by ≥ 0.35
  overall solve rate or ≤ 0.65× mean steps.
- **B6** full S4 overall solve ≥ 0.95 on both S1 and S2 layouts (destructive and naive-EWC reported).
- **B7** MLP − full late solve ≤ 0.10 on S1, S2, S3a/b/c, and operator ≥ MLP composition accuracy at k = 4, 5, 6.
- **B8** every arm × stage track P50 ≤ 2.0 ms and P95 ≤ 6.0 ms per step (select + observe, measured inside the parallel
  run), and seed wall ≤ 180 s.
- **B9** every PI04 checkpoint < 5.00 MiB with exact SHA round trip, and the mid-stream gate passes (max |Δθ| = 0, equal
  state SHA, equal episodes).
- **B10** language-independence audit with 0 violations, and untrained inference calls > 0 on every stage.

## 6. Pre-registered expectations from the dev seeds

All four dev seeds give the same **6/10** (B1, B6, B7, B8, B9, B10 pass). Smoke is expected to fail the same four bars
for these reasons, which follow from the worlds rather than from tuning:

| Bar | 761 | 762 | 763 | 764 | Why |
|---|---|---|---|---|---|
| B2 early mean steps, full / cold | 18.25 / 22.75 | 19.0 / 22.5 | 19.75 / 23.25 | 19.0 / 24.0 | A cold learner pays about 25–30 steps once to fill a 6 × 4 table, and the 3 × optimal budget absorbs that in episode 1. Transfer is real but about 0.8×, not ≤ 0.6×. |
| B3 zero-train / untrained S2 late | 1.00 / 0.17 | 1.00 / 0.33 | 1.00 / 0.33 | 0.83 / 0.17 | Untrained still learns kinematics *within* an episode (ephemeral scope = live state) and sometimes finishes. |
| B4 rigid late S3a / S3b / S3c | 0 / 0 / 1.0 | 0 / 0 / 1.0 | 0 / 0 / 1.0 | 0 / 0 / 1.0 | S3c does not trap a closed-loop replanner: a reversed turn is seen and the next turn corrects it (about 2 extra steps). The program's premise for S3c does not hold. |
| B5 S3 mean steps full / cold / LRTA* | 22.4 / 25.9 / 58.0 | 24.2 / 27.0 / 60.2 | 22.5 / 26.8 / 54.3 | 22.6 / 25.6 / 58.0 | Same cause as B2: cold start costs one expensive episode per sub-world. The LRTA* and no-sweep clauses pass. |

Theory-predicted outcomes: B7 composition (linear operators that represent a group action compose exactly; an
unconstrained MLP accumulates error; dev: operator 1.00 at k = 4–6 vs MLP 0.50–0.93). B6 destructive collapse (dev:
0.00 on both S4 sets, because the shared bank is overwritten by S3 surprises). Naive EWC shows no S4 difference
(dev: 1.00), because the scorer is not what carries S4 competence; the S1 scorer accuracy diagnostic is reported.

## 7. Prior work (summary; details in [prior-work.md](prior-work.md), K.1 section)

Diagonal-Laplace / EWC consolidation (the implemented rule is the completed-square multi-penalty form, *not* Huszár's
recursion); seeded graph matching and FAQ (not implemented; an exact version space suffices at A = 6); query-by-committee
probes; EVA-style blending of parametric and episodic estimates (analogy only); D* Lite free-space assumption; LRTA* as
the cheaper classical baseline (included); prioritized sweeping (not implemented; full re-solve used). Known failure
modes accepted: the empirical Fisher is a weak curvature proxy; the version space and full re-solve do not scale like
FAQ / D* Lite; exact-locus overrides are layout-specific (keyed by a layout hash). New beyond prior work: nothing
algorithmic. K.1 is an integration test of these pieces as numeric arrays under opaque IDs.

## 8. Complexity and storage

Per environment step (N = W·H·4 ≤ 484 states, A = 6 actions, n_e ≤ ~130 entities):
- perception O(n_e · P) with P ≤ 16 attribute pairs: measured median **0.58 ms** (S2 11², 200 repeats);
- graph rebuild O(N·A + protos + exact overrides), on model change only: **0.67 ms**;
- value solve O(N·A·I) with I ≤ N synchronous sweeps (21 on the benchmark map), on model change only: **0.53 ms**;
- version-space prediction O(A · 192 · A_c · E log): **0.13 ms**; observation update O(192 · A_c);
- override lookups O(1) expected (open addressing, capacity 1,024).

Per episode end: scorer training 40 Adam steps × (episode + replay rows), O(rows · (F_IN·d + H·d²)) for the relmatrix
backend. One-off: probe training 1,000 steps on 24 transitions (~0.8 s).

Persistent state (PI04, raw typed buffers, float64/int64/uint8): **1,741,040 bytes** after S3 on seed 761. Of this,
kinematics, bank and version spaces are 379,576; the scorer is 1,227,280 (parameters of both backends, Adam m/v, F_tot,
anchors, F accumulators, probe models, and a replay buffer of 548,864 bytes = up to 64 raw contact rows per scope);
overrides 106,512; config/stats/RNG/cache 24,808. Inference needs about 586 KB. Raw contact samples **are** retained (the
replay buffer).

## 9. Measured pre-freeze selection and tuning cost

From `runs/phase_k1_dev/dev_ledger.jsonl` (gitignored), aggregated at freeze: **11 ledgered runs, 0 failed, 237.0 s
wall, 1,366.7 s user+sys CPU** (9 dev-seed runs of the full runner: 170.6 s wall / 1,299.5 s CPU; 1 unit-test run:
63.8 s / 63.8 s; 1 profiling benchmark: 2.6 s / 3.4 s); max child RSS 269,732 KiB.

**Not in the ledger (cost unmeasured):** about 20 short single-process diagnostic runs during development, made before
or alongside the ledgered runs: stream traces, cProfile runs, probe-training sweeps (300–3,000 steps), and a hash
bit-equality check. Each ran for roughly 1–60 s. These selected the fixes recorded in the git history of `8a532c7` and
of this freeze: episode pose graph, curiosity turns, vectorized perception, the bank-version guard, the vectorized graph
build, and the probe's basis copy and step count. Literature retrieval and the writing of the docs are not counted.

## 10. Commands

```bash
.venv/bin/python experiments/phase_k1_contract.py --mode smoke --workers 11
# -> reports/phase-k1-smoke.json.gz (mtime=0), reports/phase-k1-smoke-runtime.json
```
