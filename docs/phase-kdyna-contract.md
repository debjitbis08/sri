# Phase K-Dyna Contract | Table-Free Neural-Relational Dyna-2 & Entity Analogy (Pre-Freeze Draft)

**Status, 2026-12-07:** Closed at pre-smoke development hold; never frozen. Smoke seed `815` and confirmation seeds `816–820` are unburned. See [phase-kdyna-closure.md](phase-kdyna-closure.md).

**Seed-use disclosure (2026-12-07):** `v2` is implemented (not frozen). Before the 2026-12-07 generality fix pass, `runs/phase_kdyna_dev/dev_ledger.jsonl` held `571` entries (`16,384.3 s` summed wall, `41,684.8 s` child CPU, peak RSS `446,244 KiB`). `89` of them touched development seed `811` (`5,804.9 s` wall, `25,753.5 s` CPU), including roughly two dozen iterative fix/inspect cycles on `R2a`/`R2b`/`R3a`, so `811` has been used for structural debugging and is no longer a clean selection seed. Seeds `812–814` have one entry each (rejected `v1` draft, 2026-12-05); smoke `815` and confirmation `816–820` have none. All of these entries count toward pre-freeze selection/tuning cost.

- **Governing design:** [phase-k-dyna-q-design.md](phase-k-dyna-q-design.md)
- **Remediation checklist:** [phase-kdyna-remediation.md](phase-kdyna-remediation.md)
- **Prior work:** [Dyna-Q as a Phase K planner](prior-work.md#dyna-q-as-a-phase-k-planner)
- **Architecture & reporting rules:** [language-independent-architecture.md](language-independent-architecture.md), [computation-reporting.md](computation-reporting.md)

## Code Layout

| Path | Role |
| --- | --- |
| `src/phase_kdyna_core/` | Fork of frozen K.3 core (`3896dec7…`) adding `analogy.py` (`EntityConceptBank`, `TempEntityAnalogy`) and `dyna.py` (`Dyna2Planner`, table-free Neural-Relational Dyna-2), extending `relcore.py` with shared-basis $V_\theta(s, g)$ and EWC-anchored `W_e` alignment, preserving continuous coordinates in `state.py`, and arming call traps on `PL.astar`, `PL.Sweep`, `PL.Search`, and `PL.h_rel` in `planner.py`. |
| `experiments/phase_kdyna_gates.py` | Six deterministic pre-curriculum verification gates (`G-D1–G-D6`) on Gate Seed `791` through the normal `begin_episode / select / observe / end_episode` perimeter. |
| `experiments/phase_kdyna_contract.py` | Paired six-arm curriculum runner (`--mode gates`, `--mode select`, `--mode smoke`, `--mode confirm`). |
| `experiments/kdyna_cost_ledger.py` | Mandatory command ledger appending wall time, child CPU, and peak RSS to `runs/phase_kdyna_dev/dev_ledger.jsonl`. |
| `tests/test_phase_kdyna_dev.py` | Unit tests covering language-independence audit, parameter parity, `PI06` round-trip, `w_fast` fixed memory & clutter invariance, `V_theta` gradient flow, entity analogy contradiction suppression, and `G-D1–G-D6`. |

## Paired Arms

All six arms run on paired `(seed, stage, episode)` worlds across `S1 → N1a → N2 → R1a → R1b → R1c → R2a → R2b → R3a → R3b → R3c`, the 12-episode frozen `R2b` reload probe, and the 44-episode seven-stage frozen `R4` retention schedule:

1. `dyna2_entity_full`: `PM_DYNA2`, `backend = 0` (shared `self.B`), `use_entity_analogy = 1`, `consolidate_analogy = 1`, `dyna_b = B`.
2. `astar_k3_parent`: `PM_ASTAR` (frozen K.3 parent baseline; must match `k3_relmatrix_full` bit-for-bit).
3. `dyna2_no_entity_analogy`: `PM_DYNA2`, `use_entity_analogy = 0` (`gamma_p = 0`, zero fallback to K.3's `ix_ent`).
4. `dyna2_temp_only_no_consolidate`: `PM_DYNA2`, `use_entity_analogy = 1`, `consolidate_analogy = 0`.
5. `dyna2_b0`: `PM_DYNA2`, `dyna_b = 0` (identical controller arbitration to `dyna2_entity_full`, differing only in `B = 0`).
6. `dyna2_mlp_comparator`: `PM_DYNA2`, `backend = 1` (parameter-matched `±5%` continual MLP replacing `self.B`).

## Cost Accounting Note

- The rejected `2026-12-05` `v1` Q-table draft recorded `12` commands on development seeds `811–814` in `runs/phase_kdyna_dev/dev_ledger.jsonl` (`1,602.3 s` summed wall, `10,322.2 s` child CPU, peak RSS `406,284 KiB`).
- **Missing ledger note:** Initial `2026-12-06` `v2` implementation iterations prior to `review-gates-check` were not wrapped in `experiments.kdyna_cost_ledger`. Every subsequent gate check, unit test, profiling script, and dev run is wrapped via `.venv/bin/python -m experiments.kdyna_cost_ledger --label <label> --seeds <seeds> -- <command>`.
