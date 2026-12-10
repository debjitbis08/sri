# Phase K.7 Milestone 2 — Worlds L2 & L3 Stage 0 Oracle & Stage 1 Baseline Report

Gate seed `832`, 2026-12-10. Scope is the frozen [K.7 Milestone 2 Contract](phase-k7-m2-world-gate-contract.md).
All runs executed single-threaded on CPU through [k7_cost_ledger.py](../experiments/k7_cost_ledger.py) and are logged in [cost-ledger.jsonl](../runs/phase_k7/cost-ledger.jsonl).

- **Deterministic scientific receipt:** [m2-baseline-832.json](../runs/phase_k7/m2-baseline-832.json)
- **Separate runtime receipt:** [m2-baseline-832-runtime.json](../runs/phase_k7/m2-baseline-832-runtime.json)

---

## 1. Unit-Test Verification (Gate Seed `832`)

All `6/6` unit tests in [test_phase_k7_m2_world.py](../tests/test_phase_k7_m2_world.py) passed (`1.342 s` test runtime, `3.435 s` ledger wall), verifying:
- Exact run-scoped shared opaque lexicon equality between `K7Run(832)` and `K7M2Run(832)`;
- Identical initial observations (`disc`, `cont`, `feat`) and disjoint valid targets with identical 4-token multisets on all `4/4` L2 negation minimal pairs (and dropping `not` selects a third distinct object);
- Out-of-view candidate replenishment (`4` floor items maintained) and rejected invalid box delivery (`carry` retained, `hidden_box_count` unchanged, `expensive_errors += 1`);
- L3a flipped-order tokens share the exact same L1 token multiset with reversed order;
- L3b builds `4` counterbalanced fast-mapping folds covering all `4` familiar L1 actions.

---

## 2. World L2 — Stage 0 Oracle Positive Control & Stage 1 Baselines (`832`)

Stage 0 oracle runs the frozen K.5 familiar-room linear visual shape classifier (tested across L2's `b_world` shift), tactile `load` discrimination (`< 2.5` vs. `>= 2.5`), and the **frozen K.6 World A counter (`821`, `21/21` direct probes, `max |Δθ_cnt| = 0.0`)**.

- **Positive control across all `4` `(shape × load)` targets (`light key`, `heavy key`, `light ball`, `heavy ball`):** **`4/4` (`1.000`, `0` expensive errors)**.
- **T1 controller trajectories:** `24/24` solved.

| Policy | `l2_grounding` (`8`) | `l2_negation_pairs` both / single (`4` / `8`) | `l2_cross_task_recomb` (`4`) | `l2_heldout_neg_put` (`4`) | Expensive Errors |
|---|---:|---:|---:|---:|---:|
| **`stage0_oracle` (K.5 vis + load + K.6 counter)** | **`1.000`** (8) | **`1.000`** (4) / **`1.000`** (8) | **`1.000`** (4) | **`1.000`** (4) | `0` |
| `bag_of_words_l2` | `0.750` (6) | **`0.000`** (0) / `0.250` (2) | **`0.000`** (0) | **`0.000`** (0) | `0` |
| `phrase_memorizer_l2` | `1.000` (8) | `0.500` (2) / `0.500` (4) | **`0.000`** (0) | **`0.000`** (0) | `0` |
| `ordered_template_factored_l2` | `1.000` (8) | `0.500` (2) / `0.500` (4) | **`0.000`** (0) | **`0.000`** (0) | `0` |

*Diagnostic note:* `bag_of_words_l2` scores **`0.000`** both-correct on all `4` negation pairs. Both `phrase_memorizer_l2` and `ordered_template_factored_l2` pass the `2` `heavy` negation pairs seen in T1 (`0.500`), fail both held-out `light` negation pairs (`[pick, light, not, key]` vs. `[pick, not, light, key]` and `[pick, light, not, ball]` vs. `[pick, not, light, ball]`), and score **`0.000`** on both `l2_cross_task_recomb` (`put 3 ...`) and `l2_heldout_neg_put` (`put + not`, `len = 5`).

---

## 3. World L3a — Stage 0 Oracle & Stage 1 Baselines (`832`)

| Policy | `grounding` (`12`) | `minimal_pairs` both / single (`8` / `16`) | `heldout_verb_count` (`6`) | `cross_context_holdout` (`8`) |
|---|---:|---:|---:|---:|
| **`stage0_oracle`** | **`1.000`** (12) | **`1.000`** (8) / **`1.000`** (16) | **`1.000`** (6) | **`1.000`** (8) |
| `bag_of_words_l3a` | `1.000` (12) | **`0.000`** (0) / `0.0625` (1) | `0.000` (0) | `0.000` (0) |
| `phrase_memorizer_l3a` | `1.000` (12) | **`0.000`** (0) / `0.0625` (1) | `0.000` (0) | `0.000` (0) |
| `ordered_template_factored_l3a` | `0.083` (1) | **`0.000`** (0) / `0.0625` (1) | `0.000` (0) | **`0.000`** (0) |

---

## 4. Measured Computation (Cost Ledger)

| Label | Status | Wall s | CPU s | Peak child RSS KiB |
|---|---:|---:|---:|---:|
| `k7-m2-world-units` (`6/6` pass) | 0 | `3.435` | `3.265` | `311,416` |
| `k7-m2-stage1-baseline` (gate seed `832`) | 0 | `3.358` | `3.182` | `309,592` |
| **Milestone 2 subtotal (2 runs)** | — | **`6.793`** | **`6.447`** | **`311,416`** |

**Next handoff:** Extend `src/phase_k7_core/` to handle L2's unified `(MOD, ROLE, NEG)` composition + L1$\times$L2 shared numeral recombination + L3a shared-lexicon grammar flip + L3b counterbalanced 1–2 shot fast-mapping (with zero-shot control, familiar-word retention, and structure-reset control) and evaluate `G-K7-2` and `G-K7-3` on gate seed `832`.
