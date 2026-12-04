# Phase K.1-v2 Contract — Domain-General Numerical Core (`src/phase_k_v2_core/`)

> **Status:** frozen before smoke (`2026-12-04`). Specification: [phase-k1-v2-spec.md](phase-k1-v2-spec.md). Dev
> record: [phase-k1-v2-dev-notes.md](phase-k1-v2-dev-notes.md).
> **Core lock:** `FROZEN_PHASE_K1_V2_CORE_SHA256 = 6232f6a21c95285540984536015233c6b570fa9b4b06ff1c0c505155f7fcb326`
> (10 files, 2,868 effective LOC). Also locked: K.1 v1 `e7f2b610…`, Phase J `1ce694ec…`, Phase I.2 `4bbf760b…` and the
> earlier cores, all through `verify_freeze`.
> **Seeds:** dev `771–774` (used for every selection below), smoke **`775` only**, confirmation `776–780` need
> `PHASE_K1_V2_CONFIRM_APPROVED=1`.
> **Runner:** `experiments/phase_k1_v2_contract.py` · worlds `experiments/phase_k1_v2_worlds.py` · dev ledger
> `experiments/k1_v2_cost_ledger.py` · dev tests `tests/test_phase_k1_v2_dev.py` (10 tests, pass).

---

## 1. What K.1-v2 tests

The same loop as K.1 (learn oriented-plane kinematics in S1, reuse them on unseen opaque schemas in S2, override
local violations in S3, retain with frozen weights in S4). This time the core has no built-in symmetry group, grid
or push rule. Five mechanical gates enforce that (G1–G5, spec §2), and all pass on the gate seed 771.

## 2. Departures from the specification (all decided on dev seeds 771–774)

| Spec element | As frozen | Why |
|---|---|---|
| S2 start cell | Start cell and its 4 neighbours are free | Free-space probing needs one clean neighbourhood (dev round 1) |
| G2 probe bound `≤ A₂ + d_c` | `≤ A₂ + d_c + 2` | The 6-cycle graph keeps 12 consistent labellings after A₂ probes |
| Exact consistency filter | Each active canonical action class absorbs at most its S1 size; identity and null unlimited | The spec says the assignments are injective; the code was not (round 3) |
| Backward sweep `B_sweep ≤ 16` | Pops up to 16 positions per step across distance layers; restarts only when its inputs change; INF heuristic for unsettled positions once finished | Two bugs: one distance layer per step, and a restart on every model rebuild (rounds 2, 4) |
| Planner fallback | Navigable scopes follow partial goal paths before probing more. While the sweep runs, one step toward the min g + h frontier node comes before novelty exploration | Rounds 2, 4 |
| Frozen (zero-train) S2 | The ephemeral scope and its contact table carry over between consecutive frozen episodes with the same raw action set. No persistent writes, no optimizer steps | It was wiped every episode, so the agent re-probed each time (round 2) |
| Destructive ablation | A surprise that changes a canonical *state* transition also rewrites the Role C target and refits `B` unanchored | The spec asks for overwrites to reach `self.B`. On dev, no overwrite changes a state transition (surprises are displacements), so this path is inert |
| Composition scoring | Scored against the S1 canonical table captured by the runner, uniform over all canonical operators | Overwritten targets must count as errors. Sampling only turn operators was tried and rejected (round 3) |
| B2/B5 step ratios | **PAR-2** steps: an unsolved episode costs 2 × its step budget | Censoring at 1.85 × optimal set a floor of about 0.85 on any ratio (round 3) |
| B6 destructive clause | Destructive mean S4 solve (S4_S1, S4_S2) ≤ 0.35, instead of destructive composition ≤ 0.35 | Composition cannot be broken by displacement surprises (round 3) |
| Workers | `--workers 6` (physical cores) | 11 workers on 6 cores measured hyperthread contention (round 3) |

The bar formulas for B2, B5 and B6 were changed **after** seeing dev results. That is disclosed here. Seeds
775–780 played no part in any choice.

## 3. Worlds, arms, budgets

As in spec §4 and §5.1, with the S2 start-cell rule above. Budgets: S1 and S4_S1 2.5 × optimal; S2, S3a/b/c and
S4_S2 1.85 × optimal. Eleven arm jobs plus the PI05 mid-S3a resume job.

## 4. Pass bars (as coded in `evaluate_pass_bars`)

- **B1** full S1 late ≥ 0.90; untrained S1 late ≤ 0.15.
- **B2** full S2 first-episode solve ≥ 0.75, beating cold start and no-analogy by ≥ 0.40 each. Full PAR-2 mean
  steps ≤ 0.70 × each control's. Full S2 late ≥ 0.95.
- **B3** zero-train S2 overall ≥ 0.85; untrained S2 overall ≤ 0.10.
- **B4** on each of S3a/b/c: full late ≥ 0.85, rigid late ≤ 0.20, difference ≥ 0.60.
- **B5** S3a/b/c episodes 1–4 PAR-2 mean steps: full ≤ 0.72 × cold and ≤ 0.65 × LRTA*. On S3b, full beats no-sweep by
  ≥ 0.35 solve, or ≤ 0.65 × PAR-2 mean steps.
- **B6** full S4 overall ≥ 0.95 on S4_S1 and S4_S2. Full post-S3 composition (k = 4–6) ≥ 0.90 and > naive-EWC.
  Destructive mean S4 solve ≤ 0.35.
- **B7** MLP − full late solve ≤ 0.10 on S1, S2, S3a/b/c. Full − MLP composition ≥ 0.15.
- **B8** every arm × stage track: P50 ≤ 2.0 ms and P95 ≤ 6.0 ms per step; max sweeps per step ≤ 16; seed wall ≤ 180 s.
- **B9** every PI05 checkpoint < 5.00 MiB with exact SHA round trip; mid-stream resume gives max |Δθ| = 0 and equal
  state SHA.
- **B10** G1–G5 pass, historical locks hold, untrained inference calls > 0 on every stage.

## 5. Pre-registered expectations from the dev seeds

Dev totals (B10 counted for all seeds): 771 **3**, 772 **8**, 773 **7**, 774 **8** of 10. Expected on smoke 775:

| Bar | Dev (771 / 772 / 773 / 774) | Expectation |
|---|---|---|
| B1 | pass / pass / fail (0.83) / pass | Likely pass; one missed late S1 episode fails it |
| B2 | fail / pass / pass / pass | Likely pass. First-episode S2 solve is 0.50–1.00 and depends on whether a first wall contact leaves room in a 1.85× budget |
| B3 | fail (0.83) / pass / pass / pass | Likely pass; same cause as B2 |
| B4 | fail (S3b 0.83) / pass / pass / pass | Likely pass |
| B5 | fail / fail / pass / pass | **Coin flip.** Ratio vs cold 0.67–0.84 against ≤ 0.72. Cold start learns each S3 sub-world in one or two episodes |
| B6 | fail (S4_S2 0.75) / pass / pass / fail (destructive 0.38) | Likely pass, seed-dependent |
| B7 | fail / pass / fail / pass | **Coin flip.** MLP composition varies by seed (0.71–0.94); the full core is 1.00 on all four |
| B8 | fail on all | **Expected fail.** Full-arm P50 0.7–4.4 ms, P95 5.6–12.0 ms. A 96-expansion A* costs about 5 ms in NumPy. Left as is at the user's direction (2026-12-04) |
| B9 | pass on all | Pass |
| B10 | pass | Pass |

## 6. Prior work (details in [prior-work.md](prior-work.md), K.1-v2 sections)

Orthogonal Procrustes (Schönemann 1966, abstract only) and seeded graph matching / FAQ (Fishkind et al., read)
for alignment. The exact filter is a consistency filter over injective partial assignments; Sinkhorn/FAQ only
ranks hypotheses. Other components: prioritized sweeping (Moore & Atkeson 1993); a weighted A* with an RTAA*-style
frontier step (Koenig & Likhachev; familiar, not re-read); D* Lite free-space assumption; LRTA* (Korf 1990) as the
cheaper baseline (included); completed-square multi-penalty EWC (Schwarz et al. 2018 Eq. 6); PAR-2 scoring (SAT
Competition; familiar). Nothing algorithmically new.

## 7. Complexity and storage

Per step: perception O(n_e · P); context rebuild only on model change, O(protos + entities). Sweep: at most 16 pops,
O(16 · |disp|) relaxations. A*: at most 96 expansions × A₂ successors. Alignment update: O(rows × candidates) for the
filter, plus Sinkhorn/FAQ re-ranking O(K_alt · n_obs · A · M) when a new action appears.

Measured on dev (full arm, single thread per worker, 6 workers): P50 0.7–4.4 ms, P95 5.6–12.0 ms. Seed wall
26.7–28.1 s; 135–146 s worker CPU per seed. Persistent state (PI05, raw typed buffers): at most **2,294,776 bytes**,
under the 5 MiB budget.

## 8. Measured pre-freeze selection and tuning cost

From `runs/phase_k1_v2_dev/dev_ledger.jsonl` (gitignored), at freeze: **169 ledgered runs, 3 failed, 2,589.8 s wall,
9,615.1 s user+sys CPU**, max child RSS 311,628 KiB. By label: dev runs 34 (1,067.8 s wall / 6,417.9 s CPU, one of them a
6-worker trial); diagnostics, traces and variant sweeps 92 runs (829.7 s / 2,469.0 s); latency/profile 27 runs (339.1 s / 373.5 s);
unit tests and gates 14 runs (353.1 s / 354.6 s); analysis 2 runs.

**Not in the ledger:** short JSON-summary scripts that only read finished dev receipts (each under 1 s). Literature
retrieval and the writing of docs are not counted.

## 9. Commands

```bash
.venv/bin/python experiments/phase_k1_v2_contract.py --mode smoke --workers 6
# -> reports/phase-k1-v2-smoke.json.gz (mtime=0), reports/phase-k1-v2-smoke-runtime.json
```
