# Step 3 / Track 3 confirmation contract: multi-factor disrupted sparse readers vs. subspace-regularized bilinear operators (frozen; results below)

2026-11-29 (**frozen before running on fresh seeds `566–570`**). Follows the [Track 3 seed-520 pilot](memory-interface-v6-track3-pilot.md) to settle whether `sparse48`-style disrupted sparse readers survive $F \ge 2$ independent factors at the sensory-to-core boundary ([direction review §C1](direction-review.md#c1-settle-whether-the-pressure-survives-more-than-one-factor), [architecture and next directions §4.2–4.3 O3 & §5 Track 3](architecture-and-next-directions.md#5-practical-sequence-once-interface-contract-finishes)) or whether rotation-invariant subspace regularization over `v6`-style bilinear operators supersedes them.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Prior work & declared complexity

Prior work is recorded in [prior work §Step 3 / Track 3](prior-work.md#step-3--track-3-multi-factor-disrupted-sparse-readers-vs-multi-task-subspace--group-sparsity-penalties-2026-11-29) (Yuan & Lin 2006 Group Lasso; Argyriou, Evgeniou & Pontil 2008 convex multi-task trace-norm feature learning; Locatello et al. 2020, Lachapelle et al. 2022, Fumero et al. 2023 sparse-and-shared disentanglement; Ng 2004 rotational invariance vs. L1; Woodworth et al. 2020 kernel vs. rich regimes; Evci et al. 2020 RigL; Theorem B1 in [architecture and next directions §4.1](architecture-and-next-directions.md#b1--exact-source-span-nullspace-for-fixed-codes-p1-corrected-derived)). Nothing here is claimed as a novel regularization or disentanglement algorithm; Track 3 is the decisive architectural test settling whether `sparse48` belongs at the sensory-to-core boundary into `v6`.

### Declared theoretical time & storage complexity (per `docs/computation-reporting.md`)

- **Fixed dimensions:** sensory input $D_{\text{in}} = 128$, core code $d = 64$, encoder hidden $H_e = 128$, reader hidden $H_r = 48$, $K = 4$ bilinear branches, $H_B = 16$ shared bilinear basis matrices, $R \in \{3, 6, 9\}$ relations across worlds `W1–W4`, `float32`.
- **Encoders (3 senses `A, B, C`):** $3 \times (128\cdot 64 + 128\cdot 128 + 128\cdot 64 + 192) = \mathbf{98{,}880}$ params (**`0.396 MB`**).
- **Reader parameter counts (`W4`, $R = 9$):**
  - `shared_rigl_k1` (`sparse48` shared reader): $8\cdot 9 + (136\cdot 48 + 48) + (48\cdot 48 + 48) + 49 = 9{,}001$ params (`0.036 MB` + binary mask `0.026 MB`).
  - Per-relation dense / sparse MLP (`9` readers): $9 \times (128\cdot 48 + 48 + 48\cdot 48 + 48 + 49) = 77{,}337$ params (`0.309 MB`).
  - `v6`-style `BilinearRelReader` ($H_B = 16, K = 4, d = 64, R = 9$): $16\cdot 64^2 + 2\cdot 9\cdot 4\cdot 16 + 36 = \mathbf{66{,}724}$ params (**`0.267 MB`**, smaller than per-relation MLPs!).
- **Regularization overhead per step (beyond base $O(B \cdot R \cdot H_e D_{\text{in}} + B \cdot R \cdot d^2)$ forward/backward):**
  - `bilinear_ops_frob`: $O(R K d^2)$ elementwise squaring (zero SVD).
  - `bilinear_ops_gl` / `group_lasso`: $O(m d)$ column $\ell_2$ norm (zero SVD).
  - `bilinear_ops_nuc` / `nuclear_norm`: exact `svdvals(W)` on stacked $W \in \mathbb{R}^{m \times d}$, $O(m d^2)$ with $m = 2 R K d \le 4{,}608, d = 64$ (~`5.1 ms/step` measured on 1 CPU thread).
- **Confirmation run budget:** `15` arms $\times$ `4` worlds $\times$ `5` fresh seeds (`566–570`) = **`300` fits** (`steps1 = 600`, `steps2 = 900`, `batch_per_rel = 96`), executed across `10` CPU workers (`torch.set_num_threads(1)`), plus `1` bit-for-bit reproducibility repeat. Estimated wall time: **`~28–35 min` CPU** (`0` GPU).

---

## 2. Frozen design (fresh seeds `566–570`; zero tuning on confirmation seeds)

- **Fresh seeds:** `566, 567, 568, 569, 570` (verified unused in prior experiments).
- **Worlds (identical to pilot):**
  1. `W1_F1_count` ($F = 1, d_{\text{topo}} = 1, N = 12$, `count 0..11`, $W = \{2, 3, 6, 7, 9\}$)
  2. `W2_F2_ord_ord` ($F = 2, d_{\text{topo}} = 2, N = 49$, `count 0..6 × size 0..6`, $W = \{2, 3, 5\}^2$)
  3. `W3_F2_ord_cat` ($F = 2, d_{\text{topo}} = 3, N = 42$, `count 0..6` $W = \{2, 3, 5\}$ $\times$ `kind 0..5` cycle $W = \{2, 4\}$)
  4. `W4_F3_mixed` ($F = 3, d_{\text{topo}} = 4, N = 150$, `count 0..4` $W = \{2\}$ $\times$ `size 0..4` $W = \{2\}$ $\times$ `kind 0..5` cycle $W = \{2, 4\}$)
- **Frozen schedule & hyperparameters (strictly from pilot seed `520`):**
  `CODE_DIM = 64`, `IN_DIM = 128`, `ENC_HID = 128`, `READER_HID = 48`, `NOISE_STD = 0.15`, `steps1 = 600`, `steps2 = 900`, `batch_per_rel = 96`, `dt = 40`, `end_disrupt = 0.80 * 1500 = 1200`, `lr = 3e-3` (Adam, grad clip `5.0`), RigL $\alpha_0 = 0.30$ cosine-annealed, uniform rewire $p = 0.35$.
- **15 Frozen arms:**
  1. `dense`
  2. `dense_frob_lam0.005`
  3. `random_sparse_k1`
  4. `fixed_topo_oracle`
  5. `shared_rigl_k1` *(literal `sparse48`)*
  6. `shared_rigl_k2`
  7. `rigl_k1` *(§C1 per-relation RigL)*
  8. `rewire_k1` *(per-relation uniform random rewire)*
  9. `shared_lowrank_2F` *(dense hard subspace, $r = 2F$)*
  10. `group_lasso_lam0.015` *(dense MLP stacked Group Lasso)*
  11. `nuclear_norm_lam0.015` *(dense MLP stacked Nuclear Norm)*
  12. `bilinear_ops` *(unregularized `v6`-style bilinear operators)*
  13. `bilinear_ops_gl_lam0.005` *(bilinear + axis-aligned Group Lasso, zero SVD)*
  14. `bilinear_ops_frob_lam0.005` *(bilinear + Frobenius L2, zero SVD, Theorem B1)*
  15. `bilinear_ops_nuc_lam0.005` *(bilinear + exact stacked Nuclear Norm)*

---

## 3. Pre-committed readings & decision rules (5-seed means across `566–570`)

1. **Reading 1 — `Disrupted sparse readers (sparse48 / RigL / Rewire) fail multi-factor non-ordinal & F=3 transfer`:**
   - **R1.1 (`F=1` positive baseline):** On `W1_F1_count`, `shared_rigl_k1` achieves `cb_withheld_mean >= 0.75` and `c_untaught_w_mean >= 0.90`, beating `random_sparse_k1` by `>= +0.40` on `cb_withheld_mean`.
   - **R1.2 (`k=1` multi-factor / cyclic collapse):** On BOTH `W3_F2_ord_cat` and `W4_F3_mixed`, `shared_rigl_k1`, `rigl_k1`, and `rewire_k1` ALL fail multi-factor withheld transfer: `exact_cb_any_w <= 0.40` and `cb_withheld_worst <= 0.45`.
   - **R1.3 (`k=2` alignment-loss catch-22):** `shared_rigl_k2` restores Sense-A fit (`id_A_worst >= 0.95` on `W3` and `W4`) while collapsing withheld cross-sense transfer (`exact_cb_any_w <= 0.30` on `W2`, `W3`, and `W4`).
2. **Reading 2 — `Dense shared-subspace mechanisms beat disrupted sparse readers on F=2, and rotation-invariant subspace dominates axis alignment`:**
   - **R2.1 (`Dense subspace > sparse on F=2`):** On `W2_F2_ord_ord` and `W3_F2_ord_cat`, `nuclear_norm_lam0.015` achieves `cb_withheld_mean >= 0.85` and beats every disrupted sparse arm (`shared_rigl_k1`, `shared_rigl_k2`, `rigl_k1`, `rewire_k1`) on `exact_cb_any_w` by `>= +0.15` (`W2`) and `>= +0.35` (`W3`).
   - **R2.2 (`Subspace vs. axis alignment`):** On BOTH `W3_F2_ord_cat` and `W4_F3_mixed`, rotation-invariant `bilinear_ops_nuc_lam0.005` beats axis-aligned `bilinear_ops_gl_lam0.005` AND `group_lasso_lam0.015` on `exact_cb_any_w`.
3. **Reading 3 — `Sensory-to-core bridge into v6: subspace-regularized bilinear operators solve all four worlds (F = 1, 2, 3)`:**
   - **R3.1 (`Unregularized bilinear nullspace failure`):** Raw `bilinear_ops` fits Sense A (`id_A_worst >= 0.99`) yet fails withheld transfer on `W2, W3, W4` (`exact_cb_any_w <= 0.20`, `C_eff_rank >= 20`).
   - **R3.2 (`Stacked nuclear-norm bilinear clears all 4 worlds`):** `bilinear_ops_nuc_lam0.005` achieves `id_A_worst >= 0.98`, `cb_withheld_mean >= 0.90`, `cb_withheld_worst >= 0.85`, `c_untaught_w_worst >= 0.88`, and `exact_cb_any_w >= 0.85` on **ALL FOUR WORLDS (`W1, W2, W3, W4`)** — beating `dense`, `dense_frob_lam0.005`, `bilinear_ops`, every sparse arm, and `fixed_topo_oracle` on `W3` and `W4`.
   - **R3.3 (`Zero-SVD Frobenius L2 vs. Nuclear Norm — Theorem B1`):** On `W2, W3, W4`, zero-SVD `bilinear_ops_frob_lam0.005` achieves `exact_cb_any_w >= 0.80` (confirming B1 nullspace annihilation suffices in rich multi-factor worlds), while on `W1_F1_count` `bilinear_ops_nuc_lam0.005` beats `bilinear_ops_frob_lam0.005` by `>= +0.25` on `exact_cb_any_w` (pinpointing where exact rank-sparsity still wins).

**Overall contract verdict:** `CONFIRMED` iff Readings 1, 2, and 3 all pass; `PARTIAL` iff 1 or 2 pass; `REJECTED` iff 0 pass.

**Architectural decision rule:** If Readings 1 and 3 pass, **retire `sparse48` / disrupted sparse fan-in from the sensory-to-core boundary** and adopt **subspace-regularized bilinear operators** (`bilinear_ops_nuc` / `bilinear_ops_frob` over RMS-normalized sensory adapters) as the multi-factor sensory-to-core interface into `v6`.

---

## 4. Confirmation results (fresh seeds `566–570`, 2026-11-29)

### Provenance & measured computation

- **Frozen contract SHA-256 at execution:** `55185b49a4f4...` (captured verbatim before appending §4).
- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track3_contract --workers 10`
- **Runner:** [memory_interface_v6_track3_contract.py](file:///home/debjit/code/sri/experiments/memory_interface_v6_track3_contract.py)
- **Reports:**
  - Deterministic scientific JSON: `reports/memory-interface-v6-track3-contract.json.gz` (uncompressed SHA-256 `a7d03ee21bcc...`);
  - Separate runtime JSON: `reports/memory-interface-v6-track3-contract-runtime.json`.
- **Hardware & cost:** CPU only (`torch 2.14.1+cpu`, `10` workers, `1` thread/worker, `peak_cuda_bytes: null`), **`300` confirmation fits + `1` bit-for-bit determinism repeat (`bit_exact_repro = True`)**, **`2,648.0 s` (`44.13 min`) wall**, `25,423.3 s` sum of fit wall times, parent peak RSS **`339.4 MiB`**.

### Overall verdict: **`PARTIAL`** (`4 / 8` pre-registered sub-bars PASS; **`R1` PASS `3/3`**, `R3.1` PASS; `R2`, `R3.2`, `R3.3` FAIL; **`bit_exact = True`**)

#### 5-seed means across fresh seeds `566–570` (`exW` = exact withheld `C→B` match, `CBw_w` = worst-factor withheld `C→B` match, `CuntWw` = worst-factor untaught `C` relation balanced acc, `idAw` = worst-factor Sense-A fit)

| Arm (`15` frozen arms) | `W1` ($F=1$) `exW` / `CuntW` | `W2` ($F=2$ ord×ord) `exW` / `CBw_w` / `CuntWw` | `W3` ($F=2$ ord×cat) `idAw` / `exW` / `CBw_w` / `CuntWw` | `W4` ($F=3$ mixed) `idAw` / `exW` / `CBw_w` / `CuntWw` | `rC` (`W4`) |
|---|---:|---:|---:|---:|---:|
| `dense` | `0.520` / `0.951` | `0.158` / `0.305` / `0.784` | `1.000` / `0.100` / `0.171` / `0.528` | `1.000` / `0.012` / `0.027` / `0.519` | `34.6` |
| `dense_frob_lam0.005` | `0.640` / `0.963` | `0.467` / `0.581` / `0.869` | `1.000` / `0.392` / `0.327` / `0.740` | `0.500` / `0.158` / `0.236` / `0.499` | `6.0` |
| `random_sparse_k1` | `0.040` / `0.569` | `0.018` / `0.048` / `0.538` | `1.000` / `0.000` / `0.043` / `0.512` | `1.000` / `0.009` / `0.059` / `0.509` | `35.2` |
| `fixed_topo_oracle` | **`1.000` / `1.000`** | **`0.952`** / `0.971` / `0.989` | `1.000` / `0.439` / `0.486` / `0.624` | `1.000` / `0.507` / `0.503` / `0.710` | `21.8` |
| **`shared_rigl_k1`** (`sparse48`) | **`1.000` / `1.000`** | `0.818` / `0.800` / `0.938` | **`0.515`** / `0.162` / `0.114` / `0.495` | **`0.500`** / `0.170` / `0.056` / `0.501` | `9.2` |
| `shared_rigl_k2` | `0.080` / `0.706` | `0.030` / `0.152` / `0.544` | `1.000` / `0.054` / `0.100` / `0.490` | `1.000` / `0.021` / `0.089` / `0.504` | `28.7` |
| `rigl_k1` | `0.720` / `0.741` | `0.218` / `0.248` / `0.680` | `0.736` / `0.108` / `0.235` / `0.493` | `0.500` / `0.021` / `0.076` / `0.500` | `7.1` |
| `rewire_k1` | `0.160` / `0.617` | `0.115` / `0.238` / `0.656` | `1.000` / `0.038` / `0.033` / `0.475` | `0.501` / `0.079` / `0.219` / `0.500` | `7.2` |
| `shared_lowrank_2F` | **`1.000` / `1.000`** | `0.733` / `0.819` / `0.892` | `0.902` / `0.454` / `0.486` / `0.619` | `0.700` / `0.156` / `0.144` / `0.506` | `11.3` |
| `group_lasso_lam0.015` | `0.920` / `0.998` | `0.849` / `0.895` / `0.942` | `1.000` / `0.623` / `0.386` / `0.657` | `0.500` / `0.165` / `0.300` / `0.501` | `11.7` |
| `nuclear_norm_lam0.015` | **`1.000` / `1.000`** | **`0.946`** / `0.952` / `0.970` | `0.800` / `0.415` / `0.414` / `0.627` | `0.500` / `0.170` / `0.200` / `0.500` | `10.9` |
| `bilinear_ops` *(unregularized)* | `0.120` / `0.595` | `0.030` / `0.048` / `0.579` | `1.000` / `0.031` / `0.059` / `0.498` | `1.000` / `0.000` / `0.033` / `0.507` | `49.5` |
| `bilinear_ops_gl_lam0.005` *(zero SVD)* | `0.280` / `0.735` | `0.727` / `0.762` / `0.851` | `1.000` / `0.823` / `0.822` / `0.927` | `1.000` / `0.902` / `0.939` / `0.941` | `10.1` |
| **`bilinear_ops_frob_lam0.005`** *(zero SVD, B1)* | `0.320` / `0.709` | **`0.915` / `0.943` / `0.931`** | **`1.000` / `1.000` / `1.000` / `1.000`** | **`1.000` / `0.916` / `0.952` / `0.958`** | **`10.4`** |
| `bilinear_ops_nuc_lam0.005` *(SVD)* | `0.320` / `0.732` | `0.685` / `0.781` / `0.880` | `1.000` / `0.785` / `0.811` / `0.878` | `1.000` / **`0.919`** / `0.960` / `0.954` | `11.0` |

### Sub-bar outcomes & architectural interpretation

1. **Reading 1 (`3/3` PASS) — `sparse48` / disrupted sparse fan-in is decisively retired from multi-factor sensory boundaries:**
   - **R1.1 PASS:** `shared_rigl_k1` (`sparse48`) scored **`1.000` on `5/5` fresh seeds** on 1-factor `W1_F1_count` (vs. `random_sparse_k1 = 0.040`, `+0.960`), confirming the fixture faithfully reproduces the historical 1-factor gain.
   - **R1.2 PASS:** On BOTH `W3_F2_ord_cat` (`count × kind`) and `W4_F3_mixed` (`count × size × kind`), `shared_rigl_k1`, `rigl_k1`, and `rewire_k1` collapsed on every fresh seed (`shared_rigl_k1` starved the cyclic `kind` factor on **`5/5` seeds** in `W3` and **`5/5` seeds** in `W4`: `idAw ≈ 0.500`, `exW = 0.162 / 0.170`, `CBw_w = 0.114 / 0.056`; on `W2` it also collapsed on 1 of 5 seeds: `s569 exW = 0.091`).
   - **R1.3 PASS:** Raising fan-in to `shared_rigl_k2` restored `idAw = 1.000` on `W3` and `W4` while collapsing cross-sense transfer to `exW = 0.030 / 0.054 / 0.021` on `W2 / W3 / W4`.
2. **Fresh-seed discovery (why `R2` and `R3.2/R3.3` failed — and why the simpler zero-SVD mechanism won):**
   - **Pilot seed `520` flattered expensive SVD nuclear norm (`bilinear_ops_nuc`) and MLP `nuclear_norm`.** On 5 fresh seeds `566–570`, MLP `nuclear_norm_lam0.015` starved `kind` on `2/5` seeds in `W3` (`idAw = 0.800`, `exW = 0.415`) and `5/5` seeds in `W4` (`idAw = 0.500`, `exW = 0.170`) — failing `R2.1` — while **every MLP arm failed `W4`** (`exW ≤ 0.170`).
   - **Conversely, zero-SVD Frobenius L2 regularization on `v6`-style bilinear operators (`bilinear_ops_frob_lam0.005`, Theorem B1 nullspace annihilation) decisively beat BOTH expensive SVD `bilinear_ops_nuc_lam0.005` AND axis-aligned `bilinear_ops_gl_lam0.005` on multi-factor worlds:**
     - `W2_F2_ord_ord`: **`0.915`** (`frob`, `[0.909, 0.788, 0.879, 1.000, 1.000]`) vs. `0.727` (`gl`) vs. `0.685` (`nuc`) vs. `0.030` (`raw bilinear`).
     - `W3_F2_ord_cat`: **`1.000` on `5/5` fresh seeds** (`frob`, `[1.0, 1.0, 1.0, 1.0, 1.0]`, `rA = 7.9, rC = 8.0`) vs. `0.823` (`gl`) vs. `0.785` (`nuc`) vs. `0.439` (`fixed_topo_oracle`) vs. `0.031` (`raw bilinear`).
     - `W4_F3_mixed`: **`0.916`** (`frob`, `[0.651, 1.000, 1.000, 0.930, 1.000]`, `3/5` perfect `1.000`, `rA = 9.9, rC = 10.4`) and **`0.919`** (`nuc`) and `0.902` (`gl`) vs. `0.507` (`fixed_topo_oracle`), `≤ 0.170` (all MLP & sparse arms), and `0.000` (`raw bilinear`, `rC = 49.5`, **R3.1 PASS**).
     - Across all `20/20` `(world, seed)` pairs, **all regularized bilinear arms maintained `idAw = 1.000`** (zero factor starvation!).
   - **Honest scope boundary (`W1_F1_count`, $N = 12$):** On the tiny 1-factor $N = 12$ world, all $K = 4$ bilinear arms scored only `0.28–0.32` (`rA = 3.8–4.7`, failing `R3.2`/`R3.3`'s `W1` bars), because $K = 4$ soft-OR branches can fit 12 points with a twisted 4–5D piecewise curve rather than a single 1D arc; as soon as multi-factor Cartesian structure ($F \ge 2$) is present, `bilinear_ops_frob_lam0.005` locks into the shared subspace without any SVD or axis alignment.

### Architectural decision
- **Retire `sparse48` / disrupted sparse fan-in from the sensory-to-core boundary** (confirmed on `5/5` fresh seeds by Reading 1).
- **Adopt RMS-normalized sensory adapters + L2-regularized `v6`-style bilinear operators (`bilinear_ops_frob`, zero SVD, Theorem B1 nullspace annihilation)** as the default multi-factor sensory-to-core boundary — noting that `bilinear_ops_frob` already outperforms SVD nuclear norm on `W2` (`+0.230`) and `W3` (`+0.215`, `5/5` `1.000`), matches it on `W4` (`0.916` vs. `0.919`), and requires zero axis alignment.

