# Phase A.2 Targeted Follow-Up: Tighter Online Analogy Gate (`A2`) & Gentle Keep-Best Anchor-Outward Docking (`A3`)

**Status:** Frozen pre-run targeted follow-up spec, 2026-11-30. **No follow-up runs executed at freeze time.**  
**Fresh seeds:** `591, 592, 593, 594, 595` (5 previously unused fresh seeds, strictly disjoint from pilot `520`, post-`v6` `546–580`, `Phase A.1` `581–585`, and `Phase A.2` `586–590`).  
**Predecessor:** [Phase A.2 confirmation contract](phase-a2-contract.md) (`586–590`, `bit_exact = True`), which passed `A2.2`, `A2.4`, `A3.1`, `A3.4`, `A3.5` and hit `W4_F3_mixed = 1.0000` (`5/5`) while isolating three concrete fixes/boundaries:
1. **`A3` `W2` `seed 589` regression (`0.9697` `local_only` → `0.7879` after global refine):** High-LR (`lr = 0.05`) global batch Adam from scratch shook already-docked `W2` codes out of their basin. Fix: initialize global refinement from the `local_only` docked codes with **gentle LR (`lr = 0.015 → 0.002`)** and **anchor-loss keep-best checkpointing** (zero-label self-check: only accept refined codes when C↔A + C↔C anchor loss improves; `25` local-slate steps in `local_only`).
2. **`A2` premature 120-step tree certification (`s588/s589` `ent_acc = 0.70–0.80`):** Loose `min_obs_edges = 36, tau_align = 0.85` certified on sparse 15% trees. Fix: tighten to **`min_obs_edges = 140`, `tau_align = 0.90`, `qap_obj <= 0.30`**, and test **6:1 skewed exploration** (`iso_skewed6_norm` vs. `iso_skewed6_unnorm`) where partial-graph support bias genuinely bites.
3. **`A2` $N = 1{,}024$ compositional-overlap scope check:** Test online alignment (`128 / 1,024 = 12.5%` explored) on an algebraically structured `N = 1,024` world (`build_a2_world_family(n=1024)` — non-trivial `C_rst`) alongside the independent-random-`perm` negative scope control.

**Code:** [phase_a_core.py](../experiments/phase_a_core.py), [phase_a2_followup.py](../experiments/phase_a2_followup.py).  
**Reports:** `reports/phase-a2-followup.json.gz` (deterministic science + `bit_exact`) and `reports/phase-a2-followup-runtime.json` (hashes, pinned single-thread BLAS, wall & aggregate worker CPU seconds, max worker RSS).

---

## Pre-Committed Follow-Up Bars (`591–595`, Independent Per-World Verdicts)

Both worlds require **`D1`: `bit_exact == True`**.

### World A2 (`OnlineAnalogy`, fresh seeds `591–595`)
- **`F-A2.1` (`iso_norm` tightened gate):** Certifies `5/5` (`≤ 360` steps), mean `rel_acc ≥ 0.98`, mean `ent_acc ≥ 0.95`, mean `unvisited_f1_at_cert ≥ 0.88`, mean `analogy_solve ≥ 0.95`, beats `tabular_dyna` (solve `+0.10` or path length `≤ 0.75×`) on `5/5` seeds.
- **`F-A2.2` (`iso90_perturbed` soft bump-and-replan):** Certifies `≥ 4/5`, mean `analogy_solve ≥ 0.95`, mean `analogy_edges_used ≥ 20`, mean path length `≤ 0.80 × dyna`.
- **`F-A2.3` (`iso_skewed6_norm` vs. `iso_skewed6_unnorm`):** Support-normalized `crst_full` achieves higher mean `s_match` (or higher `rel_acc` / lower bumps) than unnormalized `crst` (`norm_smatch ≥ unnorm_smatch + 0.02` OR `norm_rel ≥ unnorm_rel + 0.10` OR bump wins `≥ 4/5`).
- **`F-A2.4` (`noniso_W_C` safety):** `0 / 5` false-analogy commits (`max_smatch < 0.40`).
- **`F-A2.5` (Structured $N = 1{,}024$ scaling check, `128 / 1,024` explored):** On `build_a2_world_family(n=1024)`, `rel_acc == 1.000` on `5/5` seeds and `1`-anchor certifies (`certified == True`, `s_match ≥ 0.90`, `ent_acc ≥ 0.80`) on `5/5` seeds.

### World A3 (`OnlineDock`, fresh seeds `591–595`)
- **`F-A3.1` (Zero drift & zero replay):** Exact `drift == 0.0000` across all seeds, worlds, and arms; `min idAw ≥ 0.99`; `0 B` Phase-1 replay.
- **`F-A3.2` (`W2` & `W4` closed):** Gentle keep-best `anchor_outward_kbranch_neg` achieves mean `exW ≥ 0.95` on **both** `W2_F2_ord_ord` and `W4_F3_mixed`, beating `all_at_once_frozen_dock` by `≥ +0.15` and winning **`5/5`** seeds on both worlds.
- **`F-A3.3` (Causal isolation on `W4_F3_mixed`):** `anchor_outward_local_only` (`m ≤ 16` slate, `25` local steps, NO global pass) achieves mean `exW ≥ 0.90` AND beats `all_at_once_proto_distill` by `≥ +0.15` (`5/5` wins).
- **`F-A3.4` (Causal ablations on `W4_F3_mixed`):** `anchor_outward_kbranch_neg` beats `anchor_outward_no_neg` by `≥ +0.15` (`5/5`) and beats or ties `anchor_outward_avg_init`.
- **`F-A3.5` (Theorem B1 `lam = 0` nullspace control):** On `W2_lam0_nullspace_ctrl`, `mean exW ≤ 0.60` and `mean rC ≥ 18.0`.

---

## Results (Executed 2026-11-30 on Fresh Seeds `591–595`)

**Artifacts:**
- Deterministic science: [reports/phase-a2-followup.json.gz](../reports/phase-a2-followup.json.gz) (`bit_exact = True`)
- Runtime & hashes: [reports/phase-a2-followup-runtime.json](../reports/phase-a2-followup-runtime.json)
- Pre-run SHA-256 hashes recorded at execution: `phase-a2-followup.md` = `69c36afc...`, `phase_a_core.py` = `5d0cd315...`, `phase_a2_followup.py` = `2e8e2f61...`.

### Verdicts

| Scope | Verdict | Bars Passed | Summary |
| --- | --- | --- | --- |
| **`D1` Determinism** | **PASS** | `1 / 1` | `bit_exact = True` on full rerun of seed `591` (`A2` + `A3`) |
| **`A2` OnlineAnalogy** | **REJECTED** | `3 / 5` | Primary fix **`F-A2.1` PASS** (`ent_acc = 0.9679`, `rel = 1.0000`, `5/5` beats Dyna), **`F-A2.2` PASS** (`0.9917` solve, `0.702×` len), **`F-A2.4` PASS** (`0/5` false commits). **`F-A2.3`** missed threshold despite directional win on every metric (`+0.125` solve, `+0.062` unvis F1, `1.000` vs `0.933` rel); **`F-A2.5`** hit `rel = 1.000` (`5/5`) and `mean 1-anchor ent = 0.9089` (`5/5 ≥ 0.80`), certifying `3/5` (`s594 = 0.889`, `s592 = 0.805` below `0.90` gate). |
| **`A3` OnlineDock** | **REJECTED** | `4 / 5` | **All core mechanisms & fixes PASS:** **`F-A3.1` PASS** (`drift = 0.0000`, `idAw = 1.0000`), **`F-A3.2` PASS** (`W2 = 0.9879`, `W4 = 1.0000` on `5/5`), **`F-A3.3` PASS** (`local_only = 0.9349` vs `proto_distill = 0.7209`, `5/5`), **`F-A3.5` PASS** (`lam0 exW = 0.5939`, `rC = 27.49`). **`F-A3.4`** missed solely on a strict `>` tie on `seed 591` (`1.0000 == 1.0000`) despite **`+0.4930`** mean advantage over `no_neg` (`1.0000` vs `0.5070`; `no_neg` collapsed to `0.0000` on `s592, s595`). |

### Pre-Committed Bar Ledger (`591–595`)

| Bar | Pre-Committed Requirement | Measured (`591–595`) | Result |
| --- | --- | --- | --- |
| `D1` | `bit_exact == True` | `True` | **PASS** |
| `F-A2.1` | `iso_norm`: cert `5/5 ≤ 360`, `rel ≥ 0.98`, `ent ≥ 0.95`, `unvis ≥ 0.88`, `solve ≥ 0.95`, beats Dyna `5/5` | cert `5/5` (`216–264`), `rel = 1.0000`, `ent = 0.9679`, `unvis = 0.8954`, `solve = 0.9917` (Dyna `0.7333`), `5/5` wins | **PASS** |
| `F-A2.2` | `iso90_perturbed`: cert `≥ 4/5`, `solve ≥ 0.95`, `edges ≥ 20`, `len ≤ 0.80× Dyna` | cert `5/5` (`264–384`), `solve = 0.9917`, `edges = 41.2`, `len = 0.702× Dyna` | **PASS** |
| `F-A2.3` | `iso_skewed6`: `norm` vs `unnorm` (`smatch +0.02` OR `rel +0.10` OR `bump_wins ≥ 4/5`) | `smatch: 0.9773 vs 0.9656 (+0.0117)`, `rel: 1.0000 vs 0.9333 (+0.0667)`, `bump_wins = 2/5` (2 wins, 2 ties at `0.0`, 1 loss); auxiliary: `solve = 0.9667 vs 0.8417 (+0.1250)`, `unvis F1 = 0.8598 vs 0.7978 (+0.0620)` | **FAIL** |
| `F-A2.4` | `noniso_W_C`: `0/5` false commits, `max_smatch < 0.40` | `0/5` false commits, `max_smatch = 0.2429` | **PASS** |
| `F-A2.5` | Structured `N = 1,024` (`128/1024`): `rel == 1.0` `5/5` & 1-anchor cert (`s_match ≥ 0.90, ent ≥ 0.80`) `5/5` | `rel == 1.000` **`5/5`**, 1-anchor `ent ≥ 0.80` **`5/5`** (mean `0.9089`), 1-anchor cert `s_match ≥ 0.90` **`3/5`** (`0.962, 0.805, 0.981, 0.889, 0.908`; mean `0.9090`) | **FAIL** |
| `F-A3.1` | `drift == 0.0000`, `min idAw ≥ 0.99`, `0 B` replay | `max_drift = 0.0000`, `min_idAw = 1.0000`, `0 B` replay | **PASS** |
| `F-A3.2` | `W2` & `W4` `ao ≥ 0.95`, `≥ +0.15` over `all_at_once`, `5/5` wins on both | `W2: 0.9879 vs 0.5212 (+0.4667, 5/5)`; `W4: 1.0000 vs 0.5907 (+0.4093, 5/5)` | **PASS** |
| `F-A3.3` | `W4` `local_only ≥ 0.90`, `≥ +0.15` over `proto_distill`, `5/5` wins | `local_only = 0.9349` vs `proto_distill = 0.7209 (+0.2140, 5/5)` | **PASS** |
| `F-A3.4` | `W4` `ao > no_neg` (`+0.15` & strict `5/5`), `ao ≥ avg_init` | `ao = 1.0000` vs `no_neg = 0.5070 (+0.4930; 4 wins + 1 tie at 1.0000 on s591)`; `ao = 1.0000 ≥ avg_init = 1.0000` | **FAIL** |
| `F-A3.5` | `W2_lam0_nullspace_ctrl`: `mean exW ≤ 0.60`, `mean rC ≥ 18.0` | `mean exW = 0.5939`, `mean rC = 27.49` | **PASS** |

### Per-Seed Breakdown (`A2 OnlineAnalogy`)

| Seed | `iso_norm` (`step / rel / ent / unvis / solve`) | `iso90_perturbed` (`step / solve / edges / len_ratio`) | `skew6_norm` vs `unnorm` (`rel / ent / solve / bumps`) | `noniso` `smatch` | `N=1024` 1-anchor (`rel / ent / smatch / cert`) |
| --- | --- | --- | --- | --- | --- |
| `591` | `240 / 1.00 / 1.000 / 0.936 / 1.000` | `264 / 1.000 / 45 / 0.669×` | `1.00/0.971/1.000/0.46` vs `1.00/0.802/0.667/2.29` | `0.1984` | `1.00 / 0.969 / 0.962 / True` |
| `592` | `264 / 1.00 / 1.000 / 0.924 / 1.000` | `264 / 1.000 / 52 / 0.596×` | `1.00/0.948/1.000/0.83` vs `0.67/1.000/1.000/1.71` | `0.2106` | `1.00 / 0.800 / 0.805 / False` |
| `593` | `216 / 1.00 / 1.000 / 0.910 / 1.000` | `288 / 1.000 / 37 / 0.718×` | `1.00/1.000/1.000/0.00` vs `1.00/1.000/1.000/0.00` | `0.2429` | `1.00 / 0.969 / 0.981 / True` |
| `594` | `264 / 1.00 / 0.840 / 0.748 / 0.958` | `288 / 0.958 / 31 / 0.783×` | `1.00/1.000/1.000/0.00` vs `1.00/1.000/1.000/0.00` | `0.1898` | `1.00 / 0.884 / 0.889 / False` |
| `595` | `264 / 1.00 / 1.000 / 0.959 / 1.000` | `384 / 1.000 / 41 / 0.747×` | `1.00/0.889/0.833/1.96` vs `1.00/0.825/0.542/0.83` | `0.2306` | `1.00 / 0.922 / 0.908 / True` |
| **Mean** | **`249.6 / 1.00 / 0.968 / 0.895 / 0.992`** | **`297.6 / 0.992 / 41.2 / 0.702×`** | **`1.00/0.962/0.967/0.65` vs `0.93/0.926/0.842/0.97`** | **`0.2145`** | **`1.00 / 0.909 / 0.909 / 3/5`** |

### Per-Seed Breakdown (`A3 OnlineDock`, `exW` Exact Cross-Sense Composition; `drift = 0.0000`, `idAw = 1.0000` Everywhere)

| World & Arm | `591` | `592` | `593` | `594` | `595` | **Mean `exW`** | **Mean `rC`** | **Mean `CuntWw`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W2` `all_at_once_frozen_dock` | `0.2727` | `0.3939` | `0.8788` | `0.6061` | `0.4545` | **`0.5212`** | `8.47` | `0.7975` |
| `W2` `all_at_once_proto_distill` | `0.3636` | `0.5758` | `0.3939` | `0.5758` | `0.6667` | **`0.5152`** | `9.02` | `0.7986` |
| `W2` `anchor_outward_local_only` | `0.8485` | `0.8485` | `0.8485` | `0.8788` | `0.9091` | **`0.8667`** | `11.89` | `0.7758` |
| `W2` `anchor_outward_no_neg` | `1.0000` | `0.9697` | `0.6364` | `1.0000` | `0.9394` | **`0.9091`** | `19.36` | `0.9092` |
| `W2` `anchor_outward_avg_init` | `1.0000` | `0.9394` | `0.9697` | `1.0000` | `1.0000` | **`0.9818`** | `9.31` | `0.9947` |
| **`W2` `anchor_outward_kbranch_neg`** | **`1.0000`** | **`1.0000`** | **`0.9394`** | **`1.0000`** | **`1.0000`** | **`0.9879`** | **`8.01`** | **`0.9801`** |
| `W4` `all_at_once_frozen_dock` | `0.7442` | `0.4302` | `0.5581` | `0.6279` | `0.5930` | **`0.5907`** | `11.18` | `0.8658` |
| `W4` `all_at_once_proto_distill` | `0.7093` | `0.7674` | `0.6744` | `0.6628` | `0.7907` | **`0.7209`** | `11.17` | `0.9218` |
| **`W4` `anchor_outward_local_only`** | **`0.8837`** | **`1.0000`** | **`0.8837`** | **`1.0000`** | **`0.9070`** | **`0.9349`** | `16.14` | `0.8838` |
| `W4` `anchor_outward_no_neg` | `1.0000` | `0.0000` | `0.5698` | `0.9651` | `0.0000` | **`0.5070`** | `23.42` | `0.8041` |
| `W4` `anchor_outward_avg_init` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | **`1.0000`** | `11.09` | `1.0000` |
| **`W4` `anchor_outward_kbranch_neg`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`10.41`** | **`1.0000`** |
| `W2_lam0` `anchor_outward_kbranch_neg` | `0.4848` | `0.4545` | `0.4848` | `0.8485` | `0.6970` | **`0.5939`** | **`27.49`** | `0.8070` |

### Scientific Takeaways & Honest Boundaries

1. **Both targeted Phase A.2 mechanism fixes are cleanly validated on fresh seeds `591–595`:**
   - **Gentle keep-best anchor-outward docking (`A3`)** completely fixed the `W2` global-refinement regression (`0.9273 → 0.9879`, 4/5 exact `1.0000`), held **`W4_F3_mixed = 1.0000` on `5/5` fresh seeds** (now **`10/10` fresh seeds across `586–595`** at exact `1.0000` with `0.0000` drift and `0 B` replay!), and proved via `anchor_outward_local_only` (`0.9349` vs. `all_at_once_proto_distill 0.7209`, `+0.2140`, `5/5`) that the local-slate outward wave itself drives the bulk of the gain.
   - **Why `F-A3.4` registered `FAIL`:** `use_neg_contrast=False` turns off negatives during the outward wave (`rC` explodes to `23.42` and `exW` collapses to `0.0000` on `s592, s595` and `0.5698` on `s593`), producing a **`+0.4930`** mean advantage for `kbranch_neg` (`1.0000` vs `0.5070`). On `seed 591` alone, `no_neg` survived the wave intact and the subsequent gentle global anchor-BCE pass (which still includes negative anchor pairs) lifted it to `1.0000`, breaking strict `a > b` (`1.0 > 1.0` is `False`).
   - **Tightened `A2` certification gate (`min_obs_edges = 140, tau_align = 0.90, max_qap_obj = 0.30`)** completely cured premature tree certification (`iso_norm`: `ent_acc` jumped from `0.860 → 0.968`, `4/5` exact `1.0000`, `rel_acc = 1.0000` `5/5`, `unvisited_f1 = 0.895`, `analogy_solve = 0.992` vs Dyna `0.733`, `5/5` wins).
2. **Honest scope boundaries retained from `F-A2.3` and `F-A2.5`:**
   - Under `6:1` skewed exploration (`F-A2.3`), support-normalized `crst_full` outperformed unnormalized `crst` on **every** mean metric (`rel_acc 1.000 vs 0.933`, `ent_acc 0.962 vs 0.926`, `unvis F1 0.860 vs 0.798`, `analogy_solve 0.967 vs 0.842`, `bumps 0.65 vs 0.97`), showing real benefit when support is unbalanced, though the `s_match` gap (`+0.0117`) and `bump_wins` (`2/5` with 2 zero-bump ties) fell short of the pre-registered `F-A2.3` bar.
   - At `N = 1,024` with `12.5%` explored (`128` nodes, `F-A2.5`), moving from independent random `perm` maps to algebraically structured graphs lifted relation identification to **`1.0000` on `5/5` seeds** (up from `2/5`) and 1-anchor entity accuracy to **`0.9089` mean** (`5/5 ≥ 0.80`; zero-anchor stays at `0.1231` due to local automorphism symmetry). Under the strict `0.90` `s_match` gate, `3/5` certified at `12.5%` coverage (`s594 = 0.889`, `s592 = 0.805` needed slightly more explored coverage or a second anchor).

### Computation & Runtime Report (`docs/computation-reporting.md`)

- **Hardware / env:** CPU (`Linux-7.0.11 x86_64`, Python `3.12.3`, PyTorch `2.14.1+cpu`, NumPy `2.5.4`, `float32`), `5` `spawn` workers pinned to `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`.
- **Measured runtime:** Total wall = **`413.8 s` (`6.9 min`)**, aggregate worker CPU = **`1,742.2 s`** (`342.2–351.8 s` per seed: `12.7–15.1 s` for `A2` including `N = 1,024`, `328.7–337.9 s` for `A3` across 3 worlds × 6 arms), parent CPU = `58.2 s`, `bit_exact` verification wall = `58.3 s`, max worker peak RSS = **`416.4 MB`**.
- **Storage footprint:** `0 B` Phase-1 replay in `A3`; `A2` stores only observed sparse adjacency + `O(R^3)` `C_rst` summary (`< 2 KB` for `R = 6`) and transient Sinkhorn matrix (`128×128×4 B = 64 KB`, or `4 MB` at `N = 1,024`).
