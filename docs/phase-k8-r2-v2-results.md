# Phase K.8 Milestone 2 — World R2 (`v2`, Path A + Option 1.3A) Gate & Development Validation Results

**Date:** 2026-12-10
**Frozen Amendment:** [phase-k8-r2-v2-contract-amendment.md](phase-k8-r2-v2-contract-amendment.md) (Path A + Option 1.3A)
**Original `v1` Closure Reference:** [phase-k8-r2-v1-closure-report.md](phase-k8-r2-v1-closure-report.md) (`v1` closed as failed `16/19` on `843`)
**Receipts:**
- Scientific receipts: [r2-v2-gate-843.json](../runs/phase_k8/r2-v2-gate-843.json), [r2-v2-gate-844.json](../runs/phase_k8/r2-v2-gate-844.json), [r2-v2-gate-845.json](../runs/phase_k8/r2-v2-gate-845.json), [r2-v2-gate-846.json](../runs/phase_k8/r2-v2-gate-846.json), [r2-v2-gate-847.json](../runs/phase_k8/r2-v2-gate-847.json)
- Runtime receipts: `runs/phase_k8/r2-v2-gate-{843..847}-runtime.json`
- Process ledger: [cost-ledger.jsonl](../runs/phase_k8/cost-ledger.jsonl) (`r2-v2-unit-tests-843`, `r2-v2-gate-843`, `r2-v2-dev-844` .. `r2-v2-dev-847`; seeds `848–853` remain reserved).

---

## 1. Per-Seed `G-K8-2-v2` Fidelity Results (`843` Gate + `844–847` Dev)

**`5/5` seeds PASSED all `15/15` `G-K8-2-v2` gates (`75/75` checks)** with `0` static audit violations, `5,008 B` `K801` checkpoint, `max |Δθ_k5| = 0.0`, `max |Δθ_cnt| = 0.0`, and `0` live-vs-replay K.6 discrepancies:

| Seed | `G-K8-2-v2` | Actuator Cal (witness `/25` + `COMMIT`) | Reg `136` Solves / Exp Err / Core–Gold Diff | Pro `64` Solves / Exp Err / Core–Gold Diff | Invariance `/200` (`rel`/`perm`/`ren`) | K.5 Active vs. Masked Wrong-Shape Probes | English E2E (`/24`, cov `23`) | Nonce (`/12`, `24` fixt.) | Original `v1` Thresholds |
|---:|---|---|---|---|---|---|---|---|---|
| **`843` (gate)** | **PASS** | `13/25` + `[1,0]` (`5/5`) | `128/136` / `5` / **`0/0`** | `62/64` / `2` / **`0/0`** | **`0` / `0` / `0`** | `1` vs. `36` | `22/24` (`0` ren) | `11/12` (`30` att) | `4/7` |
| **`844` (dev)** | **PASS** | `19/25` + `[1,0]` (`5/5`) | `124/136` / `4` / **`0/0`** | `57/64` / `5` / **`0/0`** | **`0` / `0` / `0`** | `0` vs. `36` | `21/24` (`0` ren) | `11/12` (`42` att) | `4/7` |
| **`845` (dev)** | **PASS** | `19/25` + `[1,0]` (`5/5`) | `124/136` / `4` / **`0/0`** | `59/64` / `3` / **`0/0`** | **`0` / `0` / `0`** | `1` vs. `46` | `21/24` (`0` ren) | `11/12` (`30` att) | `3/7` |
| **`846` (dev)** | **PASS** | `15/25` + `[1,0]` (`5/5`) | `131/136` / `0` / **`0/0`** | `60/64` / `3` / **`0/0`** | **`0` / `0` / `0`** | `3` vs. `37` | `23/24` (`0` ren) | `11/12` (`67` att) | `5/7` |
| **`847` (dev)** | **PASS** | `17/25` + `[1,0]` (`5/5`) | `124/136` / `8` / **`0/0`** | `60/64` / `1` / **`0/0`** | **`0` / `0` / `0`** | `1` vs. `38` | `21/24` (`0` ren) | `11/12` (`30` att) | `4/7` |
| **Dev Pooled (`844–847`)** | **4/4 PASS** | **`15–19/25` (`5/5`)** | **`503/544` (`92.5%`) / `16` / `0/0`** | **`236/256` (`92.2%`) / `12` / `0/0`** | **`0` / `0` / `0` (`/800`)** | **`5` vs. `157` (`31.4×`)** | **`86/96` (`89.6%`)** | **`44/48` (`169` att)** | `16/28` |

---

## 2. Key Verified Findings (`v2` Path A)

1. **Zero language-grounding loss on top of observation-limited frozen K.5 + K.6:** Once both privileged leaks are removed (`away_code` from reset `obs_0.disc[1, 2]`, all 5 non-`DONE`/non-pick actuators calibrated via Option 1.3A in `13–19` witness transitions + `2` paired `COMMIT` confirmations, and live K.6 `advance` on every transition verified `0`-diff vs. independent rollout), the learned `5,008 B` `K801` decoder matches the gold decoder on **`1,000/1,000` fixtures** (`680` regression + `320` prospective holdout across `843–847`: **`0` decoded-clause mismatches, `0` emitted-action mismatches**).
2. **Transparent perception ceiling (zero visual tuning):** With the `v1` largest-gap visual rule held fixed, `843` regression matches `v1` identically (`128/136`, `5` expensive errors). Across fresh dev seeds `844–847`, absolute solves are `92.5%` (`503/544`, `16` expensive errors) on regression and `92.2%` (`236/256`, `12` expensive errors) on the prospective `substream = 300` holdout—confirming the ~`92–94%` single-prototype K.5 visual ceiling documented in `v1` (`ep=53`).
3. **Strong K.5 visual contribution beyond tactile history:** Toggling only `Model.visual(..., enabled=False)` on the exact same trained `K801` policy increases wrong-shape pickup probes by **`31.4×`** across `844–847` (`5` active vs. `157` masked; `1` vs. `36` on `843`).
4. **Raw-trace event encoder & K.6 counter:** `E1–E4` refutes `H1/H2/H3` and selects `H4` on `5/5` seeds, achieving **`1.000` 2-class `{EVT_INC, EVT_NULL}` macro-F1**, **`200/200` exact deposit counts** (`40` counting episodes/seed), and **`0/200` live-vs-replay K.6 discrepancies** with `max |Δθ_cnt| = 0.0`.
5. **Negative controls & real `ReadingSense v1` bridge:** `landmark_blind` (`0/12` reg, `0/4` pro) and `polarity_blind` (`0/12` reg, `0/4` pro) score strictly `0` on `5/5` seeds. Real `ReadingSense v1` achieves `23/24` complete grounded coverage on every seed (`22/24` e2e on `843`, `86/96` e2e on `844–847`, `0` renaming mismatches), and controlled nonce acquisition achieves `11/12` on every seed (`44/48` dev, `169` teaching attempts across `96` teaching fixtures).
