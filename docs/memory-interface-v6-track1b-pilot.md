# Step 3 / Track 1b seed-520 pilot: guided bounded-space backtracking, zero-shot operators, macros, quotient hierarchies, and intensional/noisy planning

2026-11-29. Pilot study on `seed = 520` (`RoomsGrid-1024` W1 + `ModAdd-Rewrite-1024` W2a + `v6-Perm-Expander` W2b), keeping all fresh confirmation seeds (`561–565` for W1; `556–560` for W2a/W2b) untouched.
Follows the revised draft contract ([draft rev 2](memory-interface-v6-track1b-contract-draft.md)) and literature survey ([prior work](prior-work.md)).

- **Code:** [memory_interface_v6_track1b_world.py](../experiments/memory_interface_v6_track1b_world.py), [memory_interface_v6_track1b_core.py](../experiments/memory_interface_v6_track1b_core.py), [memory_interface_v6_track1b_pilot.py](../experiments/memory_interface_v6_track1b_pilot.py)
- **Deterministic artifact:** [memory-interface-v6-track1b-pilot.json.gz](../reports/memory-interface-v6-track1b-pilot.json.gz) (`sha256: 408bb6d35d56...`)
- **Runtime artifact:** [memory-interface-v6-track1b-pilot-runtime.json](../reports/memory-interface-v6-track1b-pilot-runtime.json)

---

## 1. W1 (`RoomsGrid-1024`) neural substrate gate (`seed 520`)

Trained canonical `views3` (`lin_0, nl_0, lin_1`, 3-way Fixed Share, `linPoE-mix`, exact `B2-inter`) on `RoomsGrid-1024` ($32 \times 32 = 1{,}024$, $P = 14$ features `[5-bit x, 5-bit y, 4 local NSEW passability bits]`, $R = 14$ relations, 4 bisected split rooms, 8 U-trap rooms; base diameter `48`, augmented `+jump2` diameter `32`) on GTX 1650 GPU:

| Regime | GPU wall | `B2-inter` misses | `north/south/east/west` untold F1 | `diag_ne / diag_nw` untold F1 | `jump2_e / jump2_n` untold F1 | `same_room / quad / north_of / east_of / dist_perm` |
|---|---:|---:|---:|---:|---:|---:|
| `f = 0.8` (`819` rows) | `782.7 s` (`13.0 m`) | **`0`** | `1.0000 / 1.0000 / 1.0000 / 1.0000` | `0.9960 / 1.0000` | `1.0000 / 0.9926` | `1.0000` on all 6 |
| `f = 0.20` (`205` rows) | `778.9 s` (`13.0 m`) | **`0`** | `0.9905 / 0.9897 / 0.9884 / 0.9870` | `0.9853 / 0.9767` | `0.9464 / 0.9159` | `0.9982–1.0000` |

**Audit gate takeaway:** Local passability affordance bits cleanly resolved doorway unlearnability (`1.0000` on all 4 cardinal moves at `f = 0.8`, `0.9986` mean spatial untold F1, `0` `B2-inter` misses). Because `diag_ne` had `1` untold FP edge (`0.9960` F1), `weighted_a_star_1.5` saw `1/80 = 0.013` invalid rate on W1 `L = 16–20` while `ida_tt*_w1.5` and `bidir_pohl` saw `0.000`; the frozen confirmation contract therefore sets W1 clean invalid bar to `<= 0.02`.

---

## 2. Pilot algorithmic diagnostics & calibration lessons (strictly on `seed 520`)

1. **Why symmetric Bellman DAVI + ordered bilinear `DistanceMLP` was essential:**
   - An initial pilot attempt put asymmetric quantile loss (`alpha = 0.35`) *inside* 14 recursive Bellman rounds, which compounded a downward bias to `-12.29` (collapsing $\hat{d}$ to ~3–5).
   - Switching `DistanceMLP` to ordered bilinear interactions `U(E_u) ⊙ V(E_b)` (`165,377` float32 params = **`0.662 MB`**, `262,400` FLOPs/pair, zero action-ID inputs) and running **pure symmetric DeepCubeA 1-step Bellman DAVI from `0` across `28` rounds** (`alpha = 0.50`, capped at `D_max = 32`, raw rollout buffer explicitly discarded after training) slashed MAE vs. HER by **`62.8%` on W1**, **`88.9%` on `Z_1024`**, and **`83.4%` on `D_512`**.
2. **Weighted `IDA*-TT` (`w = 1.5`) vs. unweighted `IDA*-TT` (`w = 1.0`) vs. `WA*`:**
   - On 2D planar `RoomsGrid-1024` with dense transpositions (`8×8` rooms), unweighted `w = 1.0` `IDA*-TT` (`C_TT = 64`) suffered classic failed-iteration re-expansion blowup (`384.1` exp, `2,389.7` checks) when $\hat{d}$ slightly underestimated (`bias = -0.81`).
   - Weighted `IDA*-TT` (`w = 1.5`, `delta_f = 1.0`, per-iteration TT clear) cut `IDA*-TT` checks by **`2.26×`** on W1 (`2,389.7 → 1,056.3` at `C_TT = 64`; `798.7` at `C_TT = 128`, `valid = 1.000`, `mem = 47.6`) and **`2.02×`** on `Z_1024` (`39.5 → 19.6` exp, `mem = 37.0`).
   - **Honest frontier:** On `RoomsGrid-1024` (`N = 1,024` planar grid), `weighted_a_star_1.5 / 2.0` dominates expansions (`30.3–35.0` exp = **`6–7×`** vs. `bidir_pohl`), while `ida_tt{64,128}_w1.5` dominates strictly bounded working memory (`46.0–47.6` entries = **`5.7×`** < `bidir_pohl`, `1.8×` < `WA*`, **`6.8–8.6×`** fewer expansions than `C_TT = 0` `ida_path`/`RBFS`). On non-planar `Z_1024`, `ida_tt64_w1.5` matches `WA*1.5` on expansions (`19.6` vs. `18.8`, **`25.8×`** vs. `bidir_pohl`) while using **`3.46×` less RAM than `WA*1.5`** and **`15.8×` less RAM than `bidir_pohl`**.
3. **Group-theory catch on `W2a D_512` involutions:**
   - Bidirectional inverse-consistency (`argmax res(x, g) == z` $\land$ `argmax res(z, g⁻¹) == x`) eliminated **`100%`** of `BilinearPairNet` false positives on `Z_1024` (`invchk_fp = 0`, `rej_fn = 50`), but left `16` symmetric false swaps on $D_{512}$'s self-inverse reflection generators `s, r·s` (`g⁻¹ = g`).
   - Adding a clean margin threshold `min_margin = 1.0` on `D_512` (swept over `{0.0, 0.3, 0.6, 1.0, 1.5}` on seed `520`) eliminated all `16` involution FPs (`invchk_fp = 0`, `rej_fn = 490`).
4. **Smooth margin step cost (`Q4b`):**
   - Because predicted edges always have positive margin `m > 0`, `softplus(-m)` was bounded above by `0.693`. Shifting to **`1 + beta * softplus(tau_cost - m)`** (`tau_cost = 3.0` on `BilinearPairNet`, `tau_cost = 5.0` on `W1 f = 0.20` where `95.6%` of TPs exceed `5.0` and `94.6%` of FPs fall below `5.0`) slashed false proofs by **`88.3–91.7%`** on `D_512` raw (`valid 0.000 → 0.883–0.917`) and **`86.5–89.1%`** on `W1 f = 0.20` (`inv 0.617 → 0.067`, though missing 1-cell doorways physically cap reachability on `RoomsGrid` at `~0.25`).
5. **Honest Minton utility result on `Q3a`:**
   - Unpruned macros (`64`) inflated `B2-inter` checks **`5.49×`** (`1,056.3 → 5,798.1`). Greedy MDL/utility pruning on self-supervised rollout validation pairs rejected `63/64` macros (keeping only `['west', 'west']`, `1,133.6` checks — **`5.1×`** better than unpruned, within `1.07×` of `macros_none`), demonstrating honestly that same-space macros do not deliver a `≥ 20%` speedup over a well-guided `d_hat` heuristic on 8-op `RoomsGrid-1024`.
6. **Single-pass intra-room BFS in `Q3b`:**
   - Auto-discovery identified `r8 (same_room, 16 classes)` with zero hardcoded relation ID. Upgrading `hier_bt_verified` to one intra-room BFS per entry state with sound `(entry_state, target_class)` nogoods lifted split-room recovery from `0.533` (`hier_naive_no_bt`) to **`1.000`** (`L/L* = 1.017`) with zero $\hat{d}_\theta$ training (while flat $\hat{d}$-guided `WA*`/`IDA*-TT` uses fewer checks than uninformed intra-room BFS).

---

## 3. Seed-520 quantitative summary

### Heuristic quality (`MAE` on `L = 1..20`, zero GT training labels)

| World | `h_l2` MAE | `d_hat_her` MAE | `d_hat_davi` MAE | Reduction vs. HER | `L = 12..20` MAE (bias) |
|---|---:|---:|---:|---:|---:|
| W1 `RoomsGrid-1024` | `9.57` | `4.73` | **`1.76`** | **`-62.8%`** | `2.23` (`-0.81`) |
| W2a `Z_1024` | `7.67` | `6.84` | **`0.76`** | **`-88.9%`** | `0.92` (`-0.38`) |
| W2a `D_512` (`min_m=1.0`) | `7.57` | `5.71` | **`0.95`** | **`-83.4%`** | `1.29` (`+0.91`) |

### Q1 frontier at `L = 16–20` (`W1`: `80` pairs, `B2-inter` checks; `W2a`: `60` pairs/group, `pair_net` passes)

| Solver | W1 valid (inv) | W1 checks | W1 `L/L*` (P90) | W1 mem | `Z_1024` valid | `Z_1024` pnet | `Z_1024` `L/L*` (P90) | `Z_1024` mem | `D_512` valid | `D_512` pnet | `D_512` mem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bidir_pohl` | `1.000` (`0.000`) | `1,314.0` | `1.003` (`1.000`) | `270.6` | `1.000` | `8,105.9` | `1.000` (`1.000`) | `582.8` | `1.000` | `9,378.1` | `675.6` |
| `hill_climb_davi` | `0.300` (`0.000`) | `68.2` | `1.022` (`1.089`) | `10.2` | `0.950` | `276.3` | `1.010` (`1.000`) | `17.3` | `0.583` | `208.8` | `13.1` |
| `ida_tt64_l2` | `0.000` (`0.000`) | `24,416` | — | `74.9` | `0.000` | `48,000` | — | `71.7` | `0.000` | `48,000` | `71.9` |
| `ida_tt64_her` | `0.150` (`0.000`) | `21,901` | `1.104` (`1.244`) | `80.4` | `0.000` | `48,000` | — | `81.3` | `0.000` | `48,000` | `81.7` |
| `weighted_a_star_1.5` | `0.988` (`0.013`) | **`223.5`** | `1.019` (`1.070`) | `84.1` | `1.000` | **`300.5`** | `1.002` (`1.000`) | `128.0` | **`1.000`** | **`669.3`** | `161.1` |
| `weighted_a_star_2.0` | **`1.000`** (`0.000`) | **`195.0`** | `1.033` (`1.125`) | `80.5` | `1.000` | — | — | — | `1.000` | — | — |
| `beam_W16` | `0.988` (`0.013`) | `1,336.9` | `1.000` (`1.000`) | `247.7` | `1.000` | `3,999.7` | `1.000` (`1.000`) | `281.0` | `1.000` | `4,485.1` | `311.3` |
| `bi_wa_star_1.5` | `0.975` (`0.025`) | `745.8` | `1.012` (`1.050`) | `162.2` | `1.000` | `3,442.4` | `1.002` (`1.000`) | `299.3` | `1.000` | `5,064.5` | `394.2` |
| `ida_path_tt0` | `0.637` (`0.000`) | `11,088` | `1.013` (`1.062`) | `16.1` | `0.967` | `3,068.3` | `1.002` (`1.000`) | `18.0` | `0.950` | `6,492.3` | `18.4` |
| `rbfs_w1.0` | `0.412` (`0.013`) | `16,624` | `1.103` (`1.198`) | `83.8` | `0.817` | `12,477` | `1.014` (`1.100`) | `123.5` | `0.700` | `17,921` | `114.8` |
| `ida_tt64_w1.5` | `0.975` (`0.000`) | `1,056.3` | `1.047` (`1.188`) | **`46.0`** | **`1.000`** | **`312.8`** | **`1.008`** (`1.000`) | **`37.0`** | `0.950` | `3,672.8` | **`46.6`** |
| `ida_tt128_w1.5` | **`1.000`** (`0.000`) | `798.7` | `1.047` (`1.188`) | **`47.6`** | **`1.000`** | **`312.8`** | **`1.008`** (`1.000`) | **`37.0`** | `0.967` | `2,682.1` | **`54.7`** |

### Q2, Q3a, Q3b, Q4a, Q4b, and Q5 (`seed 520`)

- **Q2 zero-shot shortcuts (`L_old >= 16, L_new in {10, 12, 14}`):**
  - W1 (`+jump2`): `bidir_pohl` `0.933` valid, `1,760.2` checks vs. `ida_tt64_w1.5` (frozen $\hat{d}$) **`0.950` valid, `1,044.1` checks (`1.69×`), `L/L_old = 0.740`, `L/L_new = 1.156`**.
  - `Z_1024` (`+±37`): `bidir_pohl` `10,006.2` pnet vs. `ida_tt64_w1.5` **`0.956` valid, `4,827.1` pnet (`2.07×`), `L/L_old = 0.582`, `L/L_new = 1.022`** and `WA*1.5` **`1.000` valid, `748.0` pnet (`13.4×`), `L/L_new = 1.014`**.
  - `D_512` (`+±25`): `bidir_pohl` `11,252.0` pnet vs. `ida_tt64_w1.5` **`0.933` valid, `4,670.7` pnet (`2.41×`), `L/L_old = 0.538`, `L/L_new = 1.084`** and `WA*1.5` **`1.000` valid, `818.0` pnet (`13.8×`), `L/L_new = 1.066`**.
- **Q3a macros (`W1 L = 16–20`):** `none` `1,056.3` checks; `unpruned (64)` `5,798.1` (`5.49×` worse); `mdl_pruned (1)` `1,133.6` (`5.11×` better than unpruned).
- **Q3b quotient (`same_room`, `16` classes auto-discovered):** split-room slice `hier_naive_no_bt = 0.533` → **`hier_bt_verified = 1.000`** (`L/L* = 1.017`); general `L = 16–20`: `0.600 → 0.963`.
- **Q4a intensional goals (`W1 L = 12–16`):** `ac3_guided` **`0.983` valid_gt, `325.8` total checks (`0.00` dense mats)** vs. `uninformed_pred` `2,087.1` (**`6.41×`**) and `naive_dense_guided` `1,216.7` (`2.00` dense mats, **`3.73×`**).
- **Q4b noisy-hop safety (`L = 12`):**
  - `W2a D_512 raw`: `bidir_pohl` `valid = 0.000, inv = 1.000` → `dfbnb_beta4` **`valid = 0.883, inv = 0.117`** (`-88.3%` false proofs), `dfbnb_beta8` **`valid = 0.917, inv = 0.083`** (`-91.7%`), `ida_tt64_b4` **`valid = 0.833, inv = 0.167`** (`57.9` exp, `L/L* = 1.152`).
  - `W1 f = 0.20`: `bidir_pohl` `valid = 0.150, inv = 0.617` → `ida_tt64_b8_t5` **`inv = 0.067`** (`-89.1%` false proofs, `valid = 0.183`; missing 1-cell doorways physically sever ~60%+ of true paths).
- **Q5 expander control (`W2b v6-Perm`, `L = 4–6`):** `bidir_pohl` `120.4` checks vs. `ida_tt64` `200.4` (`0.60×`) and `WA*1.5` `136.6` (`0.88×`).

---

## 4. Measured compute, memory & live CPU latency (`seed 520`)

- **Persistent state:** `DistanceMLP` = `165,377` float32 params = **`661,508 B` (`0.662 MB`)** (`262,400` FLOPs/pair); `BilinearPairNet` = `279,425` params = **`1.118 MB`**; auto-discovered quotient = **`4,840 B`**.
- **Discarded temporary training state:** AdamW optimizer state = `1,323,016 B` (`1.32 MB`); raw HER rollout buffer (`70,385` pairs) = `5.91 MB` (explicitly discarded after training).
- **Live `CompiledView` verification:** `0` discrepancies vs. cached `OpBank` across `16` verified nodes; `3.717 ms` / live 8-op `B2-inter` node expansion, `0.189 ms` / 8-child `DistanceMLP` batch on single-threaded CPU.
- **Amortization break-even $Q^*$ (W1 `L = 16–20`):** strict uncached DAVI Bellman checks `9,048,095` → `Q* = 8,297` queries (`WA*1.5`) / `17,559` (`ida_tt128_w1.5`); live CPU wall-clock amortization (`46.6 s` DAVI training / `0.67 s` saved per `L = 16–20` query) → **`Q*_wall ≈ 70` queries**.
- **Total seed-`520` pilot & tuning compute:** `26.0 min` GPU (`2 × 13.0 min` for `f = 0.8` + `f = 0.20`) + `~40 min` total CPU across initial diagnostics and the final `16.7 min` (`1,001.1 s`) full pilot pass.
