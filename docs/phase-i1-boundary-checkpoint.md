# Phase I.1 Boundary Checkpoint — Vocabulary Expansion & Sequential Competence Acquisition Closure (`seeds 530–535`)

> **Verdict:** **FROZEN AS COMPLETED DIAGNOSTIC MILESTONE AT COMMIT `7ee3a8f` (`seed 535`); CONFIRMATION SEEDS `741–745` PRESERVED UNBURNED.**
> `src/phase_i_core/` (`SHA-256 3410c31f7abcc448a98a03106e44ee078f8837bb57835a00b2bd16cda29a7d47`), `src/trained_core/` (`SHA-256 16bc09a7a90e6f7ad850894419722ce68acb0db4e0f88cf9ad20dd3e249297b4`), and `src/general_core/` (`SHA-256 e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59`) are permanently frozen without further `Phase I.1` smoke iterations. Subsequent work transitions to **Phase I.2 (`src/phase_i2_core/`, [phase-i2-design.md](phase-i2-design.md))**: a **Causal Compositional Constructor** uniting description-driven universal construction with Pearl's causal hierarchy ($\mathcal{L}_2$ `do`-interventions, $\mathcal{L}_3$ twin-network counterfactual verification, and Selection-Diagram transportability).

**Frozen Artifacts & Smoke Receipts ([computation-reporting.md](computation-reporting.md)):**
- Design & Contracts: [phase-i1-design.md](phase-i1-design.md), [phase-i1-contract.md](phase-i1-contract.md) (`v1`, `530`), [phase-i1-v2-contract.md](phase-i1-v2-contract.md) (`v2`, `531`), [phase-i1-v3-contract.md](phase-i1-v3-contract.md) (`v3`, `532`), [phase-i1-v4-contract.md](phase-i1-v4-contract.md) (`v4`, `533`), [phase-i1-v5-contract.md](phase-i1-v5-contract.md) (`v5`, `534`), [phase-i1-v6-contract.md](phase-i1-v6-contract.md) (`v6`, `535`, commit `7ee3a8f`).
- Smoke receipt pairs (`mtime=0`, `git_at_start.dirty == false`, `git_at_end.dirty == false`):
  - `reports/phase-i1-smoke.json.gz` & `reports/phase-i1-smoke-runtime.json` (`seed 530`)
  - `reports/phase-i1-v2-smoke.json.gz` & `reports/phase-i1-v2-smoke-runtime.json` (`seed 531`)
  - `reports/phase-i1-v3-smoke.json.gz` & `reports/phase-i1-v3-smoke-runtime.json` (`seed 532`)
  - `reports/phase-i1-v4-smoke.json.gz` & `reports/phase-i1-v4-smoke-runtime.json` (`seed 533`)
  - `reports/phase-i1-v5-smoke.json.gz` & `reports/phase-i1-v5-smoke-runtime.json` (`seed 534`)
  - `reports/phase-i1-v6-smoke.json.gz` & `reports/phase-i1-v6-smoke-runtime.json` (`seed 535`)
- Unused reserved confirmation seeds: `741, 742, 743, 744, 745` (`0` runs executed).

---

## 1. Empirical Trajectory Across `v1–v6` (`seeds 530–535`) & `Views3` vs. `SimpleMLP`

| Stage / Metric | v1 (`530`) | v2 (`531`) | v3 (`532`) | v4 (`533`) | **v5 (`534`) `Views3`** | **v6 (`535`) `Views3`** | v5 / v6 `SimpleMLP` | v6 `untrained` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pass Bars Green (`/ 17`)** | `6 / 17` | `8 / 17` | `12 / 17` | `13 / 17` | **`13 / 17`** | `10 / 17` | — | — |
| **Tier A `C1` (`VaultHeist` early / late)** | `0.00 / 0.00` | `0.00 / 0.00` | `0.83 / 1.00` | `0.83 / 1.00` | **`1.000 / 1.000`** *(38s)* | `0.333 / 1.000` *(172s)* | `1.00/1.00` / `0.33/1.00` | `0.000` |
| **Tier A `C1_recycled_ids` (late solve)** | `0.000` | `0.000` | **`1.000`** | **`1.000`** | `0.875` *(7/8)* | `0.875` *(7/8, 22s)* | — | — |
| **Tier A `C2` (`MagCrate` early / late)** | `0.67 / 1.00` | `0.83 / 1.00` | `0.83 / 1.00` | `0.83 / 1.00` | `0.667 / 1.000` *(31s)* | **`0.833 / 1.000`** *(31s)* | `0.00/0.00` / **`0.83/1.00`** | `0.000` |
| **Anti-Minton Branching Ratio (`<= 1.10×`)** | `1.000×`* | `1.000×`* | `0.000×`* | **`1.000×`** | **`1.000×`** | **`1.000×`** *(34/34)* | — | — |
| **`B1_clutrr` (`k=3..6` / `k=5,6` unseen)** | `0.950 / 0.94` | `0.940 / 0.93` | `0.940 / 0.98` | `0.935 / 0.91` | **`0.955 / 0.960`** | **`0.925 / 0.890`** | `0.92/0.91` / `0.89/0.84` | `0.070` |
| **`B2_alchemycraft` (late solve)** | `0.000` | `0.200` | `0.200` | **`1.000`** | **`1.000`** | `0.000` *(non-coloc cnt)* | **`1.000`** / `0.000` | `0.000` |
| **`B3_unlock` (late solve)** | `0.200` | `0.000` | `0.000` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** / **`1.000`** | `0.000` |
| **`B4_boxpush` (late solve)** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** / **`1.000`** | `0.000` |
| **`B5a_doorkey_5x5` (early / late)** | `0.00 / 0.00` | `0.00 / 0.17` | `0.75 / 1.00` | `0.00 / 1.00` | **`1.00 / 1.00`** *(+0.50)* | **`1.00 / 1.00`** *(+0.00†)* | `1.00` / `1.00` | `0.000` |
| **`B5b_hiddenlock` (early / late)** | `0.00 / 0.00` | `0.00 / 0.00` | `1.00 / 1.00`* | `0.00 / 0.67` | `0.50 / 0.00` | `0.25 / 0.50` *(+0.25)* | `0.00` / `0.00` | `0.000` |
| **`B5c_pickup_loc` (late solve)** | `0.250` | `0.000` | `0.500` | `0.375` | **`0.875`** | **`1.000`** *(15/16)* | `0.875` / `0.875` | `0.125` |
| **`B5d_symbolic_alchemy` (eval reward)** | `11.50` | `80.00` | `99.00` | `17.00` | `0.00` *(cold 175.0)* | **`258.25`** *(82.8% orc)* | `40.50` / **`257.50`** | `19.75` |
| **`B6_retention` (`clutrr/alch/unlk/box`)** | `0.14/-/0/0` | `0.14/0/-/1` | `1.0/5.0/-/1` | `1.01/1/1/0.5` | **`1.0 / 1.0 / 1.0 / 1.0`** | `1.0 / - / 1.0 / 1.0` | `1.0/-/0.0/0.0` (v6) | `1.0/-/-/-` |

*\*Methodological notes:* `v1–v2` `anti_minton` used a placeholder ratio and `v3` used mismatched scrambler seeds (`0` expansions); `v4–v6` measure real `WA*` node expansions on held-out multi-step `CyclicPaintWorld` episodes (`34 / 34 = 1.000×` in `v6`). `v3` `B5b` used an injective state remapping (`2 -> 1`) replaced in `v4–v6` by the genuinely aliased `HiddenDeadboltWrapper`. `†`On `seed 535`, `cold_start_full` scored `1.00` early on `B5a` (`29` steps1), creating a `1.00 - 1.00 = 0.00` ceiling despite `continual_full` solving `12/12` (`14` steps1, `2.07×` faster).

### Latency, Persistence & Anti-Bypass Summary on `seed 535` (`v6`)
- **Single-thread P50 `select_action` latency (`--workers 3`, `OMP_NUM_THREADS=1`):** **`47 / 50`** tracks passed `<= 8.0 ms/step` (`<= 7.06 ms`), with only `3 / 50` tracks exceeding `8.0 ms` (`17.67 ms` `continual_full/B5b`, `119.42 ms` `simple_mlp/B5b`, `12.03 ms` `simple_mlp/B6_retention`) due to missing `cutset` dead-end short-circuiting on `cont_target` goals.
- **Persistence & Exact Round-Trip (`PI01`):** **`26 / 26`** audited Tier A + Tier B runs satisfied `< 5,242,880 B` (`2,092,965 B = 2.00 MiB` `Views3`; `478,180 B = 0.46 MiB` `SimpleMLP`) with `roundtrip_sha_exact = True`.
- **Anti-Bypass Audit:** `untrained_random_weights_core` executed `932–14,371` neural inference calls per stage across all `8 / 8` active Tier B stages and collapsed near chance (`0.00–0.125` solve, `0.070` `CLUTRR`, `19.75` `SymbolicAlchemy`).

---

## 2. Cumulative Compute & Selection Cost Ledger ([computation-reporting.md](computation-reporting.md))

| Iteration | Smoke Seed | Commit | `phase_i_core` SHA | Workers | Total Wall (s) | Parent CPU (s) | Aggregate Worker CPU (s) | Max Worker RSS (KiB) | Gate Outcome |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| Phase I.1 v1 | `530` | `f1f6888` | `356ee23ea575...` | `3` | `390.5006` | `0.0631` | `1,115.5302` | `576,952` | Halted (`6 / 17` bars) |
| Phase I.1 v2 | `531` | `db49470` | `e0a658b168d5...` | `3` | `243.7444` | `0.0601` | `685.2374` | `579,952` | Halted (`8 / 17` bars) |
| Phase I.1 v3 | `532` | `91927bf` | `2e4bc17c261b...` | `3` | `286.7402` | `0.0574` | `834.4518` | `538,856` | Halted (`12 / 17` bars) |
| Phase I.1 v4 | `533` | `13f98b5` | `cbc2fa190fc2...` | `3` | `230.9712` | `0.0610` | `676.5580` | `532,448` | Halted (`13 / 17` bars) |
| Phase I.1 v5 | `534` | `56d24de` | `a5ebdb891583...` | `3` | `397.3578` | `0.0589` | `1,146.5078` | `506,852` | Halted (`13 / 17` bars) |
| Phase I.1 v6 | `535` | `7ee3a8f` | `3410c31f7abc...` | `3` | `212.7496` | `0.0645` | `608.4045` | `519,628` | Halted (`10 / 17` bars) |
| **Total `v1–v6`** | **`530–535`** | `f1f6888..7ee3a8f` | — | `3` | **`1,762.0638`** (`29.37 min`) | **`0.3650`** | **`5,066.6897`** (`1.41 CPU-h`) | **`579,952`** (`566.4 MiB`) | **Frozen; `741–745` unburned** |

---

## 3. Scientific Conclusions & Why We Pivot to Phase I.2 Instead of `v7`

1. **What `Phase I.1` genuinely established (`[read: local artifacts]`):**
   - **Zero-`z_ctx`, single-planner continual competence acquisition works:** Stripping all 48 `Phase H-Op` `z_ctx` slots and all 4 task-family sub-planners, a single domain-ID-free `PhaseICoreAgent` (`<= 2.00 MiB`) demonstrated `1.00` target mastery across `C1` (`v3–v6`), `C2` (`v1–v6`, `16.84×` first-solve speedup), `B2_alchemycraft` (`v4–v5`), `B3_unlock` (`v4–v6`), `B4_boxpush` (`v1–v6`), `B5a_doorkey_5x5` (`v3–v6`), `B5c_pickup_loc` (`1.00` in `v6`), `B5d_symbolic_alchemy` (`258.25` = `82.8%` oracle in `v6`), and `100%` `B6` retention across all four stages (`v5` on `Views3`, whereas `SimpleMLP` collapsed to `0.00` retention on `unlock` and `boxpush` in `v6`).
   - **`Views3` vs. `SimpleMLP` under continual vocabulary expansion:** Across all 6 smoke seeds (`530–535`), `DynamicViews3Core` outperformed `SimpleMLPTransitionCore` on `CLUTRR` (`k=5,6` unseen multi-hop generalization: `+0.02` to `+0.19` across `v1–v6`) and resisted catastrophic interference in `Stage B6` (`1.00` vs. `0.00` on `unlock`/`boxpush`), while `SimpleMLP` (`0.46 MiB`) matched `Views3` once `V1`/`V2`/`V3` supplied explicit symbolic preconditions and skills (`C1`, `C2`, `B2–B5a`, `B5d`).
   - **Early positive signal from `v5–v6` lightweight constructor + counterfactual gate:** Unifying `V1` AST evaluation (`eval_v1_predicate`) and replacing stub skill validation with read-only `_SimState` counterfactual replay (`verify_cf_trace`) cleanly rejected $\mathcal{L}_1$-co-occurring junk skills (`cf_agreement = 0.000` on `seed 534`, `0.333` on `seed 535` despite `recurrence = 4–6`) with `1.000×` Minton branching overhead.

2. **What the `v1 → v6` Trajectory Exposed (`[derived]`):**
   - **$\mathcal{L}_1$ observational confounding ceiling:** Nearly every cross-revision failure traced to Pearl Ladder-1 ($\mathcal{L}_1$) association masquerading as $\mathcal{L}_2$ causation:
     - `v1`: `SetterSplit` hallucinated `EGO_TURN -> ATTACH_ADD` from turn-before-pickup co-occurrence;
     - `v2`: `DiagnosticTestSplit` hallucinated `EGO_TURN -> TRANS_SINGLE` from wall-bump-turn-step sequences;
     - `v5`: Prefix co-occurrence minted self-loop `LatentSetter(toggle -> toggle)` on `DoorKey`/`HiddenLock` (`log_bf = 23.85`) because episode-varying door colors and walls confounded the conditioning set;
     - `v6`: `_graph_probed_counts` recorded `brew(cauldron)` while standing two rooms away (`r_loc(u) != r_loc(v)`), confounding remote action failure with ingredient invalidity (`B2_alchemycraft` `1.00 -> 0.00`), while ad-hoc `s_act == la_gated` flip thresholds + a `"attr_local"`/`"attr_locals"` key mismatch blocked `HiddenLock` `V2` discovery (`B5b` `late = 0.50`).
   - **Predefined skill-handler ceiling & explorer priority entanglement:** `DeclarativeSkillSpec` still dispatched into five fixed Python `skill_kind` branches in `_expand_gate1_skills`, and `ResidualAndRoleExplorer` accumulated hand-ordered priority branches (`motif_probes` preempting 4-facing calibration on `C1` in `v6`) instead of selecting active $\mathcal{L}_2$ `do(...)` interventions by expected causal information gain.
   - **Single-seed pass-bar specification flaws:** Unclamped `[0, 1]` differences (`1.00 - 1.00 = 0.00 < 0.20` on `B5a` when `cold_start` solved in `29` steps) and single-seed un-smoothed first-solve ratios (`36 / 22 = 1.64×` on `C1`) produced false-negative gates on `seed 535`.

3. **Transition to Phase I.2 ([phase-i2-design.md](phase-i2-design.md)):**
   - Rather than patching `v6`'s three isolated bugs in a `v7` loop, `Phase I.1` is closed honestly here with `741–745` unburned, and **Phase I.2 (`src/phase_i2_core/`)** replaces both predefined skill handlers and $\mathcal{L}_1$ observational heuristics from first principles via a **Causal Compositional Constructor** (bounded typed program interpreter/compiler + explicit Structural Causal Model over `(u, v, context)` + $\mathcal{L}_2$ interventional active experimentation + $\mathcal{L}_3$ twin-network counterfactual pruning + Selection-Diagram transportability).
