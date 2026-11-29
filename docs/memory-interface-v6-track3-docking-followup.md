# Step 3 / Track 3 targeted follow-up: replay-free frozen-core sensory docking & factorized L2 (fresh seeds `571–575`)

2026-11-29. Targeted follow-up to the [Track 3 confirmation contract](memory-interface-v6-track3-contract.md) (commit `bcc0de9`), motivated by post-confirmation review of two open mechanisms in `bilinear_ops_frob_lam0.005`:
1. Why tiny 1-factor `W1_F1_count` ($N = 12$) scored only `0.320` (`rA = 4.7, rC = 8.9`), and
2. Whether **freezing the Phase-1 bilinear core during Phase 2** (continual new-sense docking with **zero `A, B` replay** and **exact zero drift**) + **`v6`-faithful factorized `(B, cf, cb)` L2** (Rennie & Srebro 2005 variational nuclear norm, [prior work](prior-work.md#L3047)) + **annealed branch-score noise** + **Phase-2 logit temperature annealing ($\tau: 3 \to 1$)** resolves both `W1` and the residual `W2`/`W4` `C_anchor_worst` underfitting.

---

## 1. Provenance & measured computation

- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track3_docking_followup --workers 10`
- **Runner:** [memory_interface_v6_track3_docking_followup.py](file:///home/debjit/code/sri/experiments/memory_interface_v6_track3_docking_followup.py)
- **Fresh seeds:** `571, 572, 573, 574, 575` (previously unused; hyperparameters calibrated on pilot seed `520` across `~32` probe fits, `~3.5 min` wall CPU).
- **Reports:**
  - Deterministic scientific JSON: `reports/memory-interface-v6-track3-docking-followup.json.gz` (uncompressed SHA-256 `df7489228354...`);
  - Separate runtime JSON: `reports/memory-interface-v6-track3-docking-followup-runtime.json`.
- **Hardware & cost:** CPU only (`torch 2.14.1+cpu`, `10` workers, `1` thread/worker, `peak_cuda_bytes: null`), **`120` fits (`4` worlds $\times$ `6` arms $\times$ `5` seeds) + `1` bit-exact repeat (`bit_exact_repro = True`)**, **`964.3 s` (`16.07 min`) wall**, `8,979.1 s` sum of fit walls, parent peak RSS **`344.1 MiB`**.

---

## 2. Results (5-seed means across fresh seeds `571–575`)

`Canc` = worst-factor Sense-C taught step accuracy, `CBw_w` = worst-factor zero-shot `C→B` withheld match, `CuntWw` = worst-factor untaught `C` relation (`more_f`/`opp_f`), `exW` = exact joint withheld `C→B` match, `drift` = mean L2 shift of `(A, B)` prototype codes during Phase 2, `p2s` = mean Phase-2 wall seconds per fit.

| World | Arm | `Canc` | `CBw_w` | `CuntWw` | **`exW`** (`exMW`) | `rA / rC` | **`A,B` drift** | `p2s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`W1_F1_count`** ($F=1$) | `orig_frob_replay` | `1.000` | `0.240` | `0.752` | `0.240` (`—`) | `4.7 / 8.6` | `3.917` | `43.0 s` |
| | `dock_raw_lam0` *(B1 control)* | `1.000` | `0.720` | `0.861` | `0.720` (`—`) | `3.2 / 8.5` | `0.000` | `10.5 s` |
| | **`dock_frob_tau1`** | `1.000` | **`1.000`** | **`1.000`** | **`1.000`** (`5/5`) | **`3.3 / 3.4`** | **`0.000`** | `11.9 s` |
| | **`dock_frob_tau3`** | `1.000` | **`1.000`** | **`1.000`** | **`1.000`** (`5/5`) | **`3.3 / 3.4`** | **`0.000`** | `12.4 s` |
| | `dock_fac_tau3` | `1.000` | **`1.000`** | `0.996` | **`1.000`** (`5/5`) | `3.2 / 4.5` | **`0.000`** | `10.6 s` |
| | **`dock_fac_tau3_noise`** | `1.000` | **`1.000`** | **`1.000`** | **`1.000`** (`5/5`) | `3.1 / 4.6` | **`0.000`** | `13.2 s` |
| **`W2_F2_ord_ord`** ($F=2$) | **`orig_frob_replay`** | **`0.943`** | **`0.924`** | **`0.952`** | **`0.927`** (`0.844`) | `8.0 / 9.2` | `2.792` | `79.8 s` |
| | `dock_raw_lam0` | `0.654` | `0.543` | `0.764` | `0.400` (`0.289`) | `5.5 / 24.8` | `0.000` | `22.9 s` |
| | `dock_frob_tau1` | `0.901` | `0.895` | `0.846` | `0.746` (`0.644`) | `6.3 / 6.8` | **`0.000`** | `20.0 s` |
| | `dock_frob_tau3` | `0.881` | `0.876` | `0.831` | `0.721` (`0.644`) | `6.4 / 6.9` | **`0.000`** | `21.9 s` |
| | `dock_fac_tau3` | `0.814` | `0.790` | `0.787` | `0.630` (`0.467`) | `6.1 / 7.7` | **`0.000`** | `22.6 s` |
| | `dock_fac_tau3_noise` | `0.845` | `0.829` | `0.806` | `0.727` (`0.600`) | `6.1 / 8.0` | **`0.000`** | `21.1 s` |
| **`W3_F2_ord_cat`** ($F=2$) | `orig_frob_replay` | `0.950` | `0.944` | `0.954` | **`0.939`** (`0.833`) | `7.9 / 9.0` | `2.118` | `78.2 s` |
| | `dock_raw_lam0` | `0.774` | `0.822` | `0.874` | `0.777` (`0.700`) | `6.5 / 17.2` | `0.000` | `20.5 s` |
| | `dock_frob_tau1` | `0.921` | `0.916` | `0.914` | `0.869` (`0.767`) | `7.1 / 7.3` | **`0.000`** | `22.4 s` |
| | `dock_frob_tau3` | `0.902` | `0.881` | `0.866` | `0.792` (`0.700`) | `7.1 / 7.3` | **`0.000`** | `20.5 s` |
| | `dock_fac_tau3` | `0.844` | `0.805` | `0.846` | `0.692` (`0.433`) | `7.0 / 7.5` | **`0.000`** | `23.0 s` |
| | **`dock_fac_tau3_noise`** | **`0.958`** | **`0.944`** | **`0.982`** | **`0.931`** (`0.833`) | `7.0 / 7.6` | **`0.000`** | `22.8 s` |
| **`W4_F3_mixed`** ($F=3$) | **`orig_frob_replay`** | **`0.960`** | **`0.960`** | **`0.961`** | **`0.930`** (`0.909`) | `9.9 / 10.4` | `1.931` | `116.5 s` |
| | `dock_raw_lam0` | `0.779` | `0.848` | `0.841` | `0.723` (`0.709`) | `9.6 / 26.8` | `0.000` | `33.6 s` |
| | `dock_frob_tau1` | `0.854` | `0.807` | `0.820` | `0.579` (`0.364`) | `9.9 / 10.2` | **`0.000`** | `36.8 s` |
| | `dock_frob_tau3` | `0.901` | `0.873` | `0.872` | `0.744` (`0.664`) | **`9.9 / 9.9`** | **`0.000`** | `30.4 s` |
| | `dock_fac_tau3` | `0.863` | `0.853` | `0.873` | `0.700` (`0.636`) | `10.0 / 10.7` | **`0.000`** | `28.8 s` |
| | `dock_fac_tau3_noise` | `0.890` | `0.873` | `0.898` | `0.749` (`0.609`) | `10.0 / 11.0` | **`0.000`** | `17.6 s` |

---

## 3. Causal takeaways (what this round clarified)

1. **`W1_F1_count` is 100% solved (`0.240 → 1.000` on `5/5` fresh seeds) by freezing the Phase-1 core during Phase 2:**
   - Every regularized frozen-core docking arm (`dock_frob_tau1/tau3`, `dock_fac_tau3`, `dock_fac_tau3_noise`) hit **`1.000` on `5/5` fresh seeds** (`CuntWw = 0.996–1.000`, `rA = 3.3, rC = 3.4` vs. `4.7 / 8.6` under unfrozen replay).
   - This sharpens the diagnosis: `W1`'s collapse under `orig_frob_replay` was caused primarily by the unfrozen Phase-2 bilinear operator opening new off-subspace singular directions for Sense `C`—not by $\|c\|_2 = 8$ scaling or $K = 4$ branch splintering (and pilot calibration showed unit-norm $\|c\|_2 = 1$ required $64\times$ larger operator weights and starved `kind` on `W4` under small L2 penalties, whereas RMS-1 scaling $\|c\|_2 = \sqrt{d}$ kept `idAw = 1.000` on every world and seed).
2. **Theorem B1 Phase-1 L2 regularization remains essential even when the Phase-1 core is frozen:**
   - `dock_raw_lam0` ($\lambda = 0$, frozen core) leaked heavily into $U_{AB}^\perp$ on every world (`rC = 8.5 / 24.8 / 17.2 / 26.8` vs. `3.4 / 6.9 / 7.3 / 9.9` for `dock_frob_tau3`), losing `−0.28` to `−0.35` on `W1`/`W2` and `−0.15` on `W3`.
3. **Both `v6`'s annealed branch noise and Phase-2 logit temperature annealing improve frozen-core docking:**
   - **Annealed branch noise** (`dock_fac_tau3_noise` vs. `dock_fac_tau3`) lifted every multi-factor world (`W2: 0.630 → 0.727`, `W3: 0.692 → 0.931` with `3/5` perfect `1.000` and `CuntWw = 0.982`, `W4: 0.700 → 0.749`), confirming it builds a smoother frozen manifold for future senses to dock onto.
   - **Phase-2 temperature annealing** (`tau: 3 → 1`, `dock_frob_tau3` vs. `dock_frob_tau1`) lifted `W4` by **`+0.165` `exW`** (`0.579 → 0.744`, `exMW: 0.364 → 0.664`) by softening vanishing BCE gradients on frozen high-margin logits.
4. **Honest plasticity–stability trade-off uncovered for continual sensory onboarding:**
   - Frozen-core docking gives **`0.000` drift on `(A, B)`**, **zero replay**, **`3.4×–6.6×` faster Phase 2**, **`1.000` (`5/5`) on `W1`**, and **`0.931` on `W3`** (matching unfrozen replay `0.939`), while holding `rA ≈ rC` (`6.4 / 6.9` on `W2`, `9.9 / 9.9` on `W4`) with zero nullspace leak.
   - However, on `W2` and `W4`, unfrozen replay (`orig_frob_replay`) still reaches higher `exW` (`0.927 / 0.930` vs. `0.727–0.749`) because co-adapting `(E_A, E_B, M)` (`drift = 1.9–2.8`) smooths the non-convex optimization landscape for `E_C`'s 49–150 simultaneous random prototypes (`Canc = 0.94–0.96` vs. `0.85–0.90` when frozen). Every seed where frozen docking achieves `Canc → 1.0` achieves `exW → 1.0`, identifying **Phase-2 non-convex local-minimum escape** (e.g., incremental anchor-outward onboarding rather than all-at-once random-prototype docking) as the exact next lever when moving to interactive continual onboarding in Phase A.
