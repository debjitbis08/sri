# Phase B Unified CPU Pilot Results (`seed = 520`, `B1–B4`)

**Date:** 2026-11-30 (dev pilot on `seed = 520`; strictly disjoint from fresh confirmation seeds `596–605`).  
**Design doc:** [phase-b-precontract-design.md](phase-b-precontract-design.md) (`SHA-256: 25630ec6f50a...`).  
**Prior work:** [prior-work.md §Phase B](prior-work.md#phase-b-tools-as-learnable-operators-stateful-black-box-discovery-external-offloading-and-domain-conditioned-reliability-2026-11-30).  
**Code:** [phase_b_core.py](../experiments/phase_b_core.py) (`17353825ab21...`), [phase_b_pilot.py](../experiments/phase_b_pilot.py) (`fe6088960644...`).  
**Reports:** `reports/phase-b-pilot.json.gz` (`scientific_json_sha256: da7c0c1b15c4...`, **`bit_exact = True`**), `reports/phase-b-pilot-runtime.json`.

---

## 1. Measured Computation & Determinism Receipt (`docs/computation-reporting.md`)

- **Command:** `.venv/bin/python -m experiments.phase_b_pilot`
- **Hardware & threading:** Single-thread pinned CPU (`torch.set_num_threads(1)`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), `float32` neural / `float64` reliability, `peak_cuda_bytes: null` (CPU-only execution).
- **Total pilot runtime:** **`56.50 s` wall / `56.41 s` process CPU**, peak RSS **`362.75 MiB`**.
  - Phase breakdown: `base_world = 10.83 s`, `B1 = 43.81 s` (dominated by the 4-point binary head sweeps), `B2 = 0.34 s`, `B3 = 0.07 s`, `B4 = 0.03 s`.
- **Determinism:** Verified **`bit_exact = True`** across repeated independent smoke replays (`da7c0c1b15c4...`).
- **Base core (`N = 256`, 8 env relations):** `persistent_core_bytes = 853,888 B` (`833.9 KB`), `fixed_share_bytes = 256 B`, operator-response cluster purity vs. true `(bit0, bit1)` entity types = **`1.0000`** (`4/4` clusters exact).

---

## 2. World B1 — `UndocToolBank` (`N = 256`, `K_tool = 10` permuted opaque tools)

### Zero-oracle discovery & three-valued applicability mask
| Metric | Result (`seed = 520`) | Ablation / Control |
|---|---:|---|
| Arity discovery (`10/10` tools) | **`1.0000`** | Zero role hints; permuted tool IDs |
| Broken stochastic distractor detected | **`True`** (`0` false stateful, **`0` post-park calls**, `5.33%` total calls) | 1-step reset-replay fast-reject |
| Stateful latch + apply pair (`T6, T7`, `|Q|=2`) | **`True`** | `stateless_ablation`: **`False`** |
| Metamorphic idempotence (`T0`) & inverse pair (`T1 ↔ T2`) | **`True` / `True`** | Zero-label |
| `T3_typed_op` 3-valued mask accuracy (`N = 256`) | **`1.0000`** | Cluster purity `1.0000` from operator responses |
| Cold-start (2/4 clusters unprobed) valid-entity allow rate | **`1.0000`** (`3-valued`) | `hard_mask_cold_start`: **`0.5000`** (Finding-4 over-pruning) |

### Continuous shadow compilation (unary + binary basis-curried vs. `BilinearPairNet`)
- **Unary tools (`48` wave-1 probes, `20` strictly unseen prequential wave-2 probes):**
  - `T0_idemp_clamp`, `T1_enc`, `T2_dec`, `T3_typed_op`: all **`4/4`** achieved `preq_acc = 1.0000`, `top12_margin = 4.66–6.30`, **`promoted_compiled = True`**, **`heldout_acc = 1.0000`**.
  - **`T9_random_lookup` negative control:** `preq_acc = 0.0000`, `top12_margin = 0.45`, **`promoted_compiled = False`** (`final_kind = external_query_op`, `heldout_acc = 0.0000`).
- **Binary tools (`BasisCurriedBinaryHead` in `25,220 B` vs. ordered `CompactBilinearPairNet` vs. `sym_sum`):**

| Tool | $M_{\text{pair}}$ | `BasisCurried` acc (`24.6 KB`, `~0.5 s`) | `BilinearPairNet` acc (`578–819 KB`, `1.2–5.0 s`) | `sym_sum` acc | `tabular` unseen | Shadow-compiled winner |
|---|---:|---:|---:|---:|---:|---|
| **`T4_bin_aligned`** | `64` (`0.10%`) | **`1.0000`** | `0.2012` | — | `0.0000` | **`basis_curried`** |
| *(basis-aligned)* | `128` (`0.20%`) | **`1.0000`** | `0.5469` | — | `0.0000` | (`23.5×` smaller & `≥ 8×` fewer samples) |
| | `256` (`0.39%`) | **`1.0000`** | `0.9434` | — | `0.0000` | |
| | `512` (`0.78%`) | **`1.0000`** | `0.9941` | `0.0742` | `0.0000` | |
| **`T5_bin_dihedral`** | `256` (`0.39%`) | `0.0273` | `0.0410` | — | `0.0000` | **`bilinear_pair`** |
| *(basis-orthogonal $D_{128}$)* | `512` (`0.78%`) | `0.0312` | `0.0762` | — | `0.0000` | (honest basis-orthogonal fallback) |
| | `1024` (`1.56%`) | `0.0312` | `0.1855` | — | `0.0000` | |
| | `2560` (`3.91%`) | `0.0410` | **`0.9570`** (`margin 5.43`) | `0.2734` | `0.0000` | |

### Pure env-verifiable multi-step composition (`45` held-out tasks across `F1_typed_enc`, `F2_stateful_m1`, `F3_bin_dec`)
| Arm | Solve rate | Ill-typed children generated | Live calls |
|---|---:|---:|---:|
| **`full_agent`** | **`1.0000`** (`45/45`) | **`0`** | `89` |
| `untyped_tool_planner` | `1.0000` (`45/45`) | **`55`** *(no affordance pruning)* | `89` |
| `stateless_tool_model` | `0.6667` (`30/45`) | `0` | `59` |
| `hard_mask_cold_start` | `0.0222` (`1/45`) | `0` | `1` |
| `tabular_memorize_tool` | `0.0222` (`1/45`) | `0` | `2` |
| `random_tool_probe` | `0.0889` (`4/45`) | `0` (`8 DOMAIN_ERR`) | `259` |
| `doc_oracle_upper` | `1.0000` (`45/45`) | `0` | `89` |

---

## 3. World B2 — `VolatileOffload` (`64×` $M_{\text{ext}}$ scaling, PKS sensing, open-world handles)

- **Strictly flat `O(1)` core parameter proof:** `flat_growth_delta_bytes = 0 B` across `64×` external KV growth (`M_ext = 256 → 16,384`):
  - `pks_offload_agent`: **`854,144 B` persistent** at every scale (`1.000` pre-mutation, **`1.000` post-mutation**), while `external_world_bytes` scales `7,120 B → 313,520 B` and `memorize_into_store` balloons to `1,167,664 B` (`+313.5 KB`) and collapses to **`0.000` post-mutation**.
- **Ablations at `M_ext = 4,096`:**
  - **`pks_offload_agent`:** `solve = (1.000 pre, 1.000 post)`, `missing_unsat_clean = 1.000`, `unseen_abstain_clean = 12`, `unseen_nearest_snaps = 0`.
  - `memorize_into_store`: `(1.000 pre, 0.000 post)` (stale cache collapse).
  - `internal_memory_only`: `(0.000, 0.000)` (proves task impossibility from internal memory alone).
  - `blind_planner_no_know_goal`: `(0.000, 0.000)` (proves PKS `KnowVal` necessity).
  - `env_only_tt_key`: `(0.000, 0.000)`, **`24/24` self-loop TT prunings** (proves composite TT key necessity).
  - `closed_set_nearest_snap`: `(0.000, 0.000)`, `missing_unsat_clean = 0.000`, `12` nearest snaps (open-space risk).
- **Frozen-core `A3`-style docking check:** `acc = 1.0000` (`12/12`), **`core_drift = 0.0000`**.

---

## 4. World B3 — `TrustDriftTools` (Oracle-free reliability, Bellman break-even, stakes spot-checks)

- **Cross-tool `MitmOE` composite equivalence (`T_fast_A ≡ T_part2 ∘ T_part1`) discovered:** **`True`**.
- **Exact Bellman 1-shot fallback break-even confirmed:**

| Tracker (`288 B` persistent) | Specialist `mean_cost` | `noisy80` `mean_cost` (`usage`) *(theory `2.00`)* | Stale rev. `mean_cost` (`post-stale`) | Stale high-stakes `mean_cost` (`hs_fail`, `spot%`, `disp`) |
|---|---:|---:|---:|---:|
| **`contextual_beta_cusum`** | **`1.3333`** | **`2.0583` (`94.2%`)** | **`2.5000` (`11.4%`)** | `3.4417` (`9`, `9.2%`, `10`) |
| `asymmetric_cliff_trust` (§8.1) | `1.3333` | `2.6583` (`57.5%`) *(false cliff!)* | `2.4333` (`2.9%`) | `3.0333` (`5`, `10.0%`, `10`) |
| `sliding_window_ucb` (Garivier-M.) | `1.3333` | `2.0583` (`94.2%`) | `2.6167` (`21.4%`) | — |
| `stationary_beta_ucb` | `1.3333` | `2.0583` (`94.2%`) | `3.2333` (`85.7%`) | `3.9833` (`14`, `9.2%`, `10`) |
| `global_trust_only` | `2.0917` | `2.6167` (`62.5%`) | `2.3333` (`4.3%`) | — |
| `blind_periodic_spotcheck` | — | — | `2.6375` (`11.4%`) | `3.5375` (`10`, `6.7%`, `5`) |
| `always_slow_safe` | `4.0000` | `4.0000` (`0.0%`) | `3.0000` (`0.0%`) | `3.0000` (`0`, `0.0%`, `0`) |
| `oracle_router_upper` | `1.0000` | `1.8333` (`100.0%`) | `2.1667` (`0.0%`) | `2.1667` (`0`, `0.0%`, `0`) |

- **Stationary clean-tools negative control:** `cusum_reversible` spent **`0.00%` spot-checks** (`mean_cost = 1.2167`) vs. `blind_periodic_reversible` wasting **`8.33%` spot-checks** (`mean_cost = 1.4667`); `cusum_high_stakes` stayed at **`4.17%` spot-checks** (`≤ 10%` cap) with **`0` false CUSUM resets**.

---

## 5. World B4 — `SandboxToolChain` (Local deterministic software toolbench)

- **Discovery:** `cursor_discovered_with_replay = True` vs. `cursor_killed_without_replay = True` (confirming Gap 1 fix), `broken_endpoint_parked = True`, `inv_pair_discovered = True`.
- **Privilege firewall (colliding-ID adversarial payload):** `data_as_op_dispatches = 0` (`8/8` blocked), `tool_overwrites_of_direct_env = 0` (`8/8` blocked).
- **End-to-end 4-step workflows + `O(log L)` ATMS lineage bisection (`40` episodes, mid-run cache staleness):**
  - **`full_bisect_agent`:** **`1.0000` solve** (`1.00` pre, `1.00` post), **`0` clean-tool false strikes**, **`0` clean-tool CUSUM resets**, `3` true stale-cache strikes, `6` bisection verify calls (`2` per failure = $\lceil \log_2 3 \rceil$), `1.0000` impossible `UNSAT`.
  - **`blame_last_only`:** **`0.5000` solve** (`0.00` post), **`20` false strikes on clean `encode_token`**, `3` clean-tool CUSUM resets, `0` true stale strikes.
  - **`blame_all_lineage`:** `1.0000` solve, **`6` false strikes on clean tools**, `2` clean-tool CUSUM resets.
  - **`stateless_global_trust`:** `0.0000`; **`memorize_records_only`:** `0.5000`; **`random_probe_replan`:** `0.0000`; **`doc_oracle_planner`:** `1.0000`.

---

## 6. Readiness for Fresh-Seed Confirmations (`596–605`)

All four worlds (`B1–B4`) passed cleanly on dev `seed = 520` with zero confounds, `bit_exact = True`, and `< 1 min` CPU per seed. Proceeding directly to freeze and run:
- **Contract Phase B.1 (`seeds 596–600`):** `B1 UndocToolBank` + `B2 VolatileOffload` (independent per-world verdicts).
- **Contract Phase B.2 (`seeds 601–605`):** `B3 TrustDriftTools` + `B4 SandboxToolChain` (independent per-world verdicts).
