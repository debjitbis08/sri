# Phase K.6 Stage 1 World-Validation Baseline Report

Gate seed `821`, 2026-12-09. Scope is the frozen [K.6 World and Gate Contract](phase-k6-world-gate-contract.md).
All runs were executed through [k6_cost_ledger.py](../experiments/k6_cost_ledger.py) and logged in
[cost-ledger.jsonl](../runs/phase_k6/cost-ledger.jsonl).
Scientific output receipt: [baseline-821.json](../runs/phase_k6/baseline-821.json).

---

## 1. Unit-Test Verification (Gate Seed `821`)

All `9/9` unit tests in [test_phase_k6_worlds.py](../tests/test_phase_k6_worlds.py) passed (`0.698 s`), verifying:
- Disjoint opaque action schemas across World A, World B1, and World B2;
- World A legal `remove` at `0` (signed $\mathbb{Z}$), distractor `accept` $\to +0$, interleaved cancellation returning to `0`, training-only mismatch sign, and timeout-as-failure;
- World B1 zero spatial coordinates (`dims == [0]`, `cont.shape == (1, 0)`), wall-bump `+0` invariance, and signed cancellation;
- World B2 constant opaque box state across deposits, out-of-view candidate replenishment (strictly `4` visible floor items when empty-handed), and matched hand-emptying transitions (`EVENT_VALID_DEPOSIT` `+1` vs. `EVENT_FLOOR_DROP` `+0` vs. `EVENT_REJECTED_DELIVERY` `+0` with evaluator expensive-error logging);
- **Bit-for-bit identical** post-prefix observations (`ids`, `focal`, `disc`, `cont`, `dims`, `edges`, `acts`, `goals`, `prompt`, `flags`, `feat`, `load`) on all `4/4` paired memory probes in World A, World B1, and World B2.

---

## 2. Stage 1 Shortcut-Baseline Results (Gate Seed `821`)

All metrics report `solve_rate / timeout_rate / under_rate / over_rate` separately by stratum. Timeouts and omitted `done` actions always count as failures.

### 2.1 `coord_displacement_b1` (World B1)

| Stratum | `n` | Solve | Timeout | Under | Over |
|---|---:|---:|---:|---:|---:|
| Grounding (`±1, ±2`) | 4 | `0.000` | `1.000` | `0.000` | `0.000` |
| Transfer (`±3`) | 2 | `0.000` | `1.000` | `0.000` | `0.000` |
| Extrapolation (`±4, ±5`) | 4 | `0.000` | `1.000` | `0.000` | `0.000` |
| **Paired memory probes** | **4 pairs** | **`0.000`** | — | — | — |

**Conclusion:** Removing absolute coordinates completely blocks coordinate-subtraction shortcuts in World B1.

### 2.2 `inventory_diff_b2` (World B2)

| Stratum | `n` | Solve | Timeout | Under | Over |
|---|---:|---:|---:|---:|---:|
| Grounding (`1, 2`) | 8 | `0.000` | `0.500` | `0.500` | `0.000` |
| Transfer (`3`) | 4 | `0.000` | `1.000` | `0.000` | `0.000` |
| Extrapolation (`4, 5`) | 8 | `0.000` | `1.000` | `0.000` | `0.000` |
| **Paired memory probes** | **4 pairs** | **`0.000`** | — | — | — |

**Conclusion:** Out-of-view replenishment completely blocks room-depletion shortcuts in World B2. On `target_n = 1`, picking up the item briefly drops visible floor count from `4` to `3`, causing premature `done` before deposit (`0.500` under-count); on `target_n >= 2`, visible depletion never reaches `target_n` (`1.000` timeout).

### 2.3 `open_loop_fixed_horizon` (World A, B1, B2)

| World | Stratum | `n` | Solve | Timeout | Under | Over |
|---|---|---:|---:|---:|---:|---:|
| World A | Grounding (`-2..3`) | 6 | `0.667` | `0.000` | `0.333` | `0.000` |
| World A | Extrapolation (`±4, ±5`) | 4 | `0.750` | `0.000` | `0.000` | `0.250` |
| World A | **Paired memory probes** | **4 pairs** | **`0.000`** | — | — | — |
| World B1 | Grounding (`±1, ±2`) | 4 | `0.500` | `0.000` | `0.250` | `0.250` |
| World B1 | Transfer (`±3`) | 2 | `0.000` | `0.000` | `0.500` | `0.500` |
| World B1 | Extrapolation (`±4, ±5`) | 4 | `0.000` | `0.000` | `0.500` | `0.500` |
| World B1 | **Paired memory probes** | **4 pairs** | **`0.000`** | — | — | — |
| World B2 | Grounding (`1, 2`) | 8 | `0.750` | `0.000` | `0.250` | `0.000` |
| World B2 | Transfer (`3`) | 4 | `0.250` | `0.000` | `0.500` | `0.250` |
| World B2 | Extrapolation (`4, 5`) | 8 | `0.250` | `0.000` | `0.500` | `0.250` |
| World B2 | **Paired memory probes** | **4 pairs** | **`0.000`** | — | — | — |

**Diagnostic note:** Open-loop fixed-horizon fails **all `12/12` paired memory probes (`0.000`)** across Worlds A, B1, and B2, and collapses on B1 transfer/extrapolation (`0.000`) and B2 transfer/extrapolation (`0.250`). On negative-only World A episodes without forced prefixes (`-5, -4`), unconditional `remove` can still be solved open-loop by step count, confirming why `G-K6-1` requires both paired memory probes and interleaved `+1/-1` cancellation prefixes.

---

## 3. Measured Computation (Cost Ledger)

All commands ran single-threaded on CPU (`OPENBLAS_NUM_THREADS=1`, `workers=1`, `threads=1`) and are recorded in [cost-ledger.jsonl](../runs/phase_k6/cost-ledger.jsonl):

| Label | Status | Wall s | CPU s | Peak child RSS KiB |
|---|---:|---:|---:|---:|
| `k6-world-units` (initial `Obs.reward` fix) | 1 | `2.150` | `1.973` | `308,484` |
| `k6-world-units` (test `ori` fix) | 1 | `2.805` | `2.632` | `307,768` |
| `k6-world-units` (9/9 pass) | 0 | `2.800` | `2.620` | `308,720` |
| `k6-stage1-baseline` (module path fix) | 1 | `0.093` | `0.083` | `27,676` |
| `k6-stage1-baseline` (gate seed 821) | 0 | `2.677` | `2.490` | `306,368` |
| **Total (5 ledgered runs)** | — | **`10.524`** | **`9.798`** | **`308,720`** |

**Next handoff:** Write `docs/phase-k6-agent-design.md` specifying the domain-independent internal counter (with resettable/freezable parameters for Stage 2 transfer controls), event grounding for B1/B2, and the three folded-in K.5 fixes.
