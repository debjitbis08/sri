# Phase K.8 Closure

**Closed:** 2026-12-10
**Scope:** Milestone 1 (`World R1` frozen contract) + Milestone 2 (`World R2` `v1` closed as failed on `843`; `v2` Path A + Option 1.3A validated on `843` and `844–847`).
**Seed Hygiene:** Gate `843` and development seeds `844–847` executed once per validated stage under [cost-ledger.jsonl](../runs/phase_k8/cost-ledger.jsonl). Smoke seed **`848`** and confirmation seeds **`849–853`** remain **unburned / reserved**.

---

## 1. Summary of Verified Results

### 1.1 `Numeric ParseSlate` Perimeter & Pre-Freeze `ReadingSense v1` Probe
- Fixed-rank zero-string perimeter (`K_ALT=2, M_MAX=8, F_MAX=8, E_MAX=8`, `2,210 B` per slate) with rooted binary-tree structural validation (`validate_numeric_parseslate` in [k8_numeric_parseslate.py](../experiments/k8_numeric_parseslate.py)).
- Pre-freeze adapter check ([pre-freeze-projection-probe.json](../runs/phase_k8/pre-freeze-projection-probe.json)): `9/9` per-item structural validation, `7/8` discourse topology exact, `3/8` passing listed lexical probes, `1/1` expected rejection of cross-clause pronoun re-entrancy (`UNSUPPORTED_CONSTRUCTION`), unrepresentable PP alternatives marked invalid and counted as coverage misses.

### 1.2 Milestone 1 — World R1 (`G-K8-1`, Gate `843` + Dev `844–847`)
- **Full reports:** [phase-k8-r1-baseline-report.md](phase-k8-r1-baseline-report.md), [phase-k8-r1-gate-results.md](phase-k8-r1-gate-results.md), [phase-k8-r1-development-validation-results.md](phase-k8-r1-development-validation-results.md).
- **`5/5` seeds PASSED all `15/15` `G-K8-1` gates** (`7,392 B` `K801` raw binary, `0` static audit violations, `max |Δθ_cnt| = 0.0`, **`0/725` per-fixture action-trace mismatches** under `K801` reload, bijective lemma-ID renaming, and `obs_acts` row permutation):
  - `feedback_ordered` pooled `844–847`: **`96/96`** grounding, **`36/36`** held-out numeral-`3` transfer, **`192/192`** `k = 3, 4` balanced/skewed length & shape extrapolation, **`64/64`** nested precedence pairs, **`64/64`** syntactic ambiguity both-worlds-correct (`128/128` first-choice, `0` wall bumps) in `234` attempts / `774` steps.
  - **Curriculum ablation (`844–847`):** `feedback_ordered` (`234` att / `774` st) and `feedback_shuffled` (`308` att / `1,044` st) both reach `100%` final accuracy, while `feedback_reversed` (`1,386` att / `6,353` st — `8.21×` more steps) collapsed to `0/64` nested pairs and `0/64` ambiguity, establishing strong sensitivity to curriculum order in pure feedback-only learning.

### 1.3 Milestone 2 — World R2 (`v1` Closure + `v2` Path A + Option 1.3A on `843` & `844–847`)
- **Full reports:** [phase-k8-r2-v1-closure-report.md](phase-k8-r2-v1-closure-report.md), [phase-k8-r2-v2-results.md](phase-k8-r2-v2-results.md).
- **`v1` outcome:** Closed as **FAILED (`16/19`)** on `843` (`128/136` solves, `5` expensive errors), disclosing two perimeter leaks and identifying a concrete frozen K.5 visual counterexample (`ep=53`: `light_key = 0.7084 < light_ball = 0.7561`; privileged shape replay cleared `8/8` misses).
- **`v2` (Path A + Option 1.3A) outcome:** **`5/5` seeds (`843` + `844–847`) PASSED all `15/15` `G-K8-2-v2` gates** (`5,008 B` `K801` binary, `0` static audit violations, `max |Δθ_k5| = 0.0`, `max |Δθ_cnt| = 0.0`):
  - **Zero-privilege opaque actuator calibration:** `13–19/25` witness transitions + `2` paired `COMMIT` confirmation executions (`[1, 0]`), `5/5` ground-truth actuator match on `5/5` seeds.
  - **Core–gold fidelity:** **`0/1,000` decoded-clause mismatches and `0/1,000` emitted-action-trace mismatches** across `680` regression + `320` prospective holdout fixtures (`843–847`).
  - **Observed perception ceiling (fixed `v1` visual rule):** `128/136` (`94.1%`) reg & `62/64` (`96.9%`) pro on `843`; `503/544` (`92.5%`, `16` exp err) reg & `236/256` (`92.2%`, `12` exp err) pro on `844–847`.
  - **Raw-trace event encoder & K.6 counter:** `E1–E4` selects `H4` on `5/5` seeds (`1.000` 2-class macro-F1, `200/200` exact deposit counts, `0/200` live-vs-replay K.6 discrepancies).
  - **Controls, invariance, bridge & masking:** `0/1,000` reload/perm/renaming trace mismatches; `0` on all `landmark_blind` & `polarity_blind` controls; `31.4×` wrong-shape probe reduction (`5` active vs. `157` masked on `844–847`); `23/24` real `ReadingSense v1` grounded coverage (`86/96` e2e on `844–847`); `11/12` controlled nonce acquisition on every seed (`44/48` dev, `169` teaching attempts).

---

## 2. Documented Limits & Next Research Direction

1. **Frozen K.5 single-prototype visual tail (~`6–8%` room-level error in multi-object rooms):** Because K.5 `5253f69` (`Model.visual`) computes an un-normalized dot product against a 4-shot prototype retaining colour nuisance, occasional rooms exhibit `min(key_vis) < max(ball_vis)` (`ep=53`).
2. **Next phase target (active perception / selective probing):** Rather than adding an unconditional shape test to every object, the next phase should test whether an agent can **recognize when a perceptual decision warrants a reversible probe, choose it selectively, and reduce expensive errors at a measured interaction cost**.
