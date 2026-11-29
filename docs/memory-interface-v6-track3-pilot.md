# Step 3 / Track 3 pilot: multi-factor disrupted sparse readers vs. dense subspace & bilinear controls (seed `520`)

2026-11-29 (pilot only; **not** a confirmation). Investigates [direction review §C1](direction-review.md#c1-settle-whether-the-pressure-survives-more-than-one-factor), [architecture and next directions §4.2–4.3 O3 & §5 Track 3](architecture-and-next-directions.md#5-practical-sequence-once-interface-contract-finishes), and the parked dense alternatives in [sparse fan-in vs. overparametrization](sparse-fan-in-versus-overparametrization-notes.md) on pilot seed `520`.

Prior work is surveyed in [prior work §Step 3 / Track 3](prior-work.md#step-3--track-3-multi-factor-disrupted-sparse-readers-vs-multi-task-subspace--group-sparsity-penalties-2026-11-29) (Yuan & Lin 2006; Argyriou, Evgeniou & Pontil 2008; Locatello et al. 2020; Lachapelle et al. 2022; Fumero et al. 2023; Ng 2004; Woodworth et al. 2020).

---

## 1. Fixture & calibration (why the $F = 1$ control matches `fan_in_pilot`)

- **Core code space:** $d = 64$ (matching `v6` / `views3`), sensory input $D_{\text{in}} = 128$, 3 unaligned senses (`A`, `B`, `C`), observation noise $\sigma = 0.15$.
- **Realistic sensory-to-core adapter:** `ResidualSenseEncoder` (orthogonal linear projection `128 → 64` + zero-initialized residual MLP `128 → 128 → 64`, RMS-normalized to $\|c\|_2 = \sqrt{64} = 8$ to close the code-rescaling loophole for norm penalties). Senses `A` and `B` have unaligned random Fourier/harmonic sensory features; Sense `C` ("symbolic script") assigns an independent random unit prototype to every entity (zero surface structure).
- **Sequential arrival (mirroring `fan_in_pilot` / `limited_memory`):**
  - **Phase 1 (`600` steps):** Senses `A` and `B` trained on all relations + `A ↔ B` cross-sense matching (`same_f`).
  - **Phase 2 (`900` steps):** New symbolic Sense `C` arrives alongside `A, B` replay. `C ↔ A` is paired (`same_f`) **only** on non-withheld entities ($z_f \notin W_f$ for all $f$). Within-`C` training uses **only** single-factor local step anchors (`succ_f` / `next_f`, holding other factors fixed). Untaught global relations (`more_f` / `opp_f`) are **never** trained on Sense `C`, and Sense `B` **never** meets Sense `C`.
- **Four worlds:**
  - `W1_F1_count` ($F = 1, d_{\text{topo}} = 1, N = 12$): `count 0..11`, $W = \{2, 3, 6, 7, 9\}$ (`5` withheld).
  - `W2_F2_ord_ord` ($F = 2, d_{\text{topo}} = 2, N = 49$): `count 0..6 × size 0..6`, $W = \{2, 3, 5\} \times \{2, 3, 5\}$ (`33` withheld entities, `9` both-withheld).
  - `W3_F2_ord_cat` ($F = 2, d_{\text{topo}} = 3, N = 42$): `count 0..6` ($W = \{2, 3, 5\}$) $\times$ `kind 0..5` 6-cycle ($W = \{2, 4\}$; `26` withheld entities, `6` both-withheld).
  - `W4_F3_mixed` ($F = 3, d_{\text{topo}} = 4, N = 150$): `count 0..4` ($W = \{2\}$) $\times$ `size 0..4` ($W = \{2\}$) $\times$ `kind 0..5` cycle ($W = \{2, 4\}$; `86` withheld entities, `22` multi-withheld).

---

## 2. Main pilot results (seed `520`, 104 fits) & Frobenius/Group-Lasso refinement (24 fits)

- **Main pilot command:** `.venv/bin/python -m experiments.memory_interface_v6_track3_pilot --seed 520 --steps1 600 --steps2 900 --batch 96 --workers 8`
- **Artifacts:** `reports/memory-interface-v6-track3-pilot.json.gz` (SHA-256 `3506c0ac4a17...`), `reports/memory-interface-v6-track3-pilot-runtime.json`.
- **Measured computation (selection cost):**
  - Main pilot (`104` fits, 8 CPU workers, `torch 2.14.1+cpu`, `1` thread/worker): **`801.7 s` (`13.36 min`) wall**, `6,092.0 s` sum of fit walls, parent peak RSS `216.6 MiB`.
  - Earlier calibration probes + smoke (`~50` fits) + 24-fit Frobenius/Group-Lasso refinement control (`~220 s` wall, 8 workers): total pilot selection cost **`~18 min` wall CPU** (`0` GPU).

### Summary table across all 4 worlds (seed `520`; `exW` = exact withheld `C→B` entity match, `CBw_w` = worst-factor withheld `C→B` match, `CuntWw` = worst-factor untaught `C` relation balanced acc, `idAw` = worst-factor Sense-A fit)

| Arm | `W1` ($F=1$) `exW` / `CuntW` | `W2` ($F=2$ ord×ord) `exW` / `CBw_w` / `CuntWw` | `W3` ($F=2$ ord×cat) `idAw` / `exW` / `CBw_w` / `CuntWw` | `W4` ($F=3$ mixed) `idAw` / `exW` / `CBw_w` / `CuntWw` | `rC` (`W4`) |
|---|---:|---:|---:|---:|---:|
| `dense` | `1.000` / `0.967` | `0.394` / `0.619` / `0.912` | `1.000` / `0.077` / `0.222` / `0.583` | `1.000` / `0.070` / `0.020` / `0.523` | `24.2` |
| `dense_frob_lam0.005` *(refinement)* | `0.200` / `0.894` | `0.636` / `0.762` / `0.941` | `1.000` / `0.615` / `0.500` / `0.794` | `0.500` / `0.174` / `0.000` / `0.502` | `5.2` |
| `random_sparse_k1` | `0.000` / `0.609` | `0.061` / `0.000` / `0.596` | `1.000` / `0.000` / `0.000` / `0.494` | `1.000` / `0.000` / `0.000` / `0.497` | `34.5` |
| `fixed_scalar_oracle` | `0.800` / `1.000` | `0.849` / `0.857` / `0.964` | `1.000` / `0.154` / `0.286` / `0.492` | `0.998` / `0.093` / `0.180` / `0.626` | `20.4` |
| `fixed_topo_oracle` | `1.000` / `1.000` | `0.636` / `0.762` / `0.771` | `1.000` / `0.615` / `0.643` / `0.494` | `1.000` / `0.570` / `0.560` / `0.815` | `21.5` |
| **`shared_rigl_k1`** (`sparse48`) | **`1.000` / `1.000`** | `0.697` / `0.667` / `0.847` | **`0.499`** / `0.077` / `0.000` / `0.498` | **`0.500`** / `0.186` / `0.180` / `0.502` | `11.1` |
| `shared_rigl_k2` | `0.400` / `0.697` | `0.091` / `0.238` / `0.637` | `1.000` / `0.038` / `0.278` / `0.515` | `1.000` / `0.023` / `0.140` / `0.503` | `30.2` |
| `shared_rigl_k4` | `0.400` / `0.604` | `0.091` / `0.191` / `0.530` | `1.000` / `0.115` / `0.214` / `0.506` | `1.000` / `0.081` / `0.133` / `0.501` | `21.6` |
| `shared_rewire_k1` | `0.200` / `0.914` | `0.636` / `0.667` / `0.704` | `0.500` / `0.269` / `0.429` / `0.504` | `0.500` / `0.093` / `0.060` / `0.499` | `7.2` |
| `rigl_k1` *(per-rel §C1)* | `1.000` / `0.919` | `0.182` / `0.286` / `0.597` | `0.500` / `0.115` / `0.000` / `0.496` | `0.500` / `0.000` / `0.000` / `0.502` | `4.3` |
| `rigl_k2` / `rigl_k4` | `0.000` / `0.566–0.659` | `0.000` / `0.000–0.191` / `0.55–0.68` | `1.000` / `0.000–0.077` / `0.00–0.06` / `0.52–0.54` | `1.000` / `0.035–0.046` / `0.07–0.24` / `0.50–0.52` | `31–34` |
| `rewire_k1` / `inplace_k1` | `0.000–0.400` / `0.54–0.94` | `0.091` / `0.05–0.14` / `0.50–0.67` | `1.000` / `0.077–0.154` / `0.00–0.39` / `0.54–0.57` | `0.500–0.526` / `0.035–0.093` / `0.000` / `0.50` | `9.4–9.6` |
| `shared_lowrank_F` / `2F` | `1.000` / `1.000` | `1.000` / `1.000` / `0.999` (`F`) | `1.000` / `0.692` / `0.786` / `0.806` (`2F`) | `0.500` / `0.163–0.256` / `0.32–0.48` / `0.50` | `8.5–10.6` |
| `per_rel_rank1` | `0.000` / `1.000` | `0.091` / `0.143` / `0.977` | `1.000` / `0.000` / `0.143` / `0.529` | `1.000` / `0.035` / `0.000` / `0.459` | `20.3` |
| `group_lasso_lam0.015` | `1.000` / `1.000` | `0.758` / `0.809` / `0.954` | `1.000` / `0.615` / `0.500` / `0.715` | `0.500` / `0.221` / `0.440` / `0.500` | `11.6` |
| `nuclear_norm_lam0.015` | `1.000` / `1.000` | `1.000` / `1.000` / `1.000` | `1.000` / `0.923` / `1.000` / `0.940` | `0.500` / `0.186` / `0.500` / `0.500` | `12.0` |
| `bilinear_ops` *(raw `v6` ops)* | `0.200` / `0.727` | `0.000` / `0.048` / `0.574` | `1.000` / `0.038` / `0.056` / `0.504` | `1.000` / `0.012` / `0.100` / `0.498` | `49.5` |
| `bilinear_ops_gl_lam0.005` *(refinement)* | `0.400` / `0.788` | `0.576` / `0.714` / `0.875` | `1.000` / `0.885` / `0.944` / `0.873` | `1.000` / `0.861` / `0.920` / `0.923` | `10.1` |
| **`bilinear_ops_frob_lam0.005`** *(refinement, zero SVD)* | `0.000` / `0.794` | `0.909` / `0.952` / `0.946` | **`1.000` / `1.000` / `1.000` / `1.000`** | **`1.000` / `0.930` / `0.960` / `0.960`** | `10.4` |
| **`bilinear_ops_nuc_lam0.005`** | **`1.000` / `0.903`** | **`1.000` / `1.000` / `1.000`** | **`1.000` / `1.000` / `1.000` / `1.000`** | **`1.000` / `0.930` / `0.960` / `0.959`** | **`10.9`** |

---

## 3. Pilot takeaways feeding the frozen confirmation contract

1. **Disrupted sparse readers (`sparse48` / RigL / Rewire) suffer an unresolvable multi-factor catch-22:**
   - At `k = 1`, `shared_rigl_k1` works at $F = 1$ (`1.000`) and partially at $F = 2$ ordinal (`0.697`), but **starves the cyclic `kind` factor** on `W3` and `W4` (`idAw = 0.499–0.500`, `exW = 0.077–0.186`). Per-relation `rigl_k1` / `rewire_k1` / `inplace_k1` fail even worse (`0.000–0.182` on `W2–W4`).
   - Raising fan-in to `k = 2, 4` fixes Sense-A fit (`idAw = 1.000`) but **destroys cross-sense alignment** (`actC = 54–63`, `exW = 0.000–0.115`).
2. **Rotation-invariant subspace compression beats axis alignment — and synergizes with `v6`'s bilinear operators:**
   - Raw `bilinear_ops` fails completely (`exW = 0.000–0.038`, `rC = 31–50`) because unpenalized operators retain random nullspace directions $U_{AB}^\perp$ that absorb withheld Sense-C entities.
   - Adding **stacked nuclear norm** (`bilinear_ops_nuc_lam0.005`) compresses `rC` onto the exact shared relational subspace (`rA ≈ rC`: `6.9 / 7.1` on `W3`, `9.9 / 10.9` on `W4`) and solves **all four worlds** (`1.000 / 1.000 / 1.000 / 0.930` exact withheld, `0.960–1.000` worst-factor), outperforming axis-aligned `bilinear_ops_gl_lam0.005`, every MLP arm, every sparse arm, and `fixed_topo_oracle`.
   - Crucially, the cheaper **zero-SVD Frobenius L2 control** (`bilinear_ops_frob_lam0.005`, reflecting Theorem B1 nullspace annihilation) matches `bilinear_ops_nuc` on `W2–W4` (`0.909–1.000`, even `1.000` at `lam=0.002` on `W4`) while failing `W1_F1_count` (`0.000`, `rA=5.0, rC=8.1` because squared singular-value decay leaves small tail directions alive in low-entity regimes).
3. **Frozen for 5-seed fresh confirmation (`566–570`):** 15 decisive arms spanning baselines, oracle, `sparse48` (`shared_rigl_k1/k2`, `rigl_k1`, `rewire_k1`), parked dense MLP arms (`dense_frob`, `shared_lowrank_2F`, `group_lasso`, `nuclear_norm`), and the `v6` bilinear operator family (`bilinear_ops`, `bilinear_ops_gl`, `bilinear_ops_frob`, `bilinear_ops_nuc`).
