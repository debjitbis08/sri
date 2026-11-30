# Confirmation Contract Phase E.2: Unknown-Physics Relational Push-T & Multi-Object Assembly (`E3`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `646, 647, 648, 649, 650` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` `546–580`, Phase A `581–595`, Phase B `596–610`, Phase C `611–625`, Phase D `626–640`, and Phase E.1 `641–645`). Zero hyperparameter or threshold tuning permitted on `646–650`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Controlled synthetic mechanistic unit verification on a deterministic analytic 2D ellipsoidal limit-surface Push-T & assembly world (`K = 2` T-block SDF, hidden CoM/gyration/friction, moving target block $B$, obstacles, swappable pusher tools). Real-world developmental grounding follows in `Phase F`.  
**Predecessor:** [Phase E pre-contract design](phase-e-precontract-design.md), unit tests [test_phase_e_core.py](../tests/test_phase_e_core.py) (`5/5` PASS), and [Phase E unified pilot](phase-e-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_e_core.py](../experiments/phase_e_core.py), [phase_e_pilot.py](../experiments/phase_e_pilot.py), [phase_e2_contract.py](../experiments/phase_e2_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase E](prior-work.md#phase-e-continuoushybrid-relations-functional-entities-event-driven-contact--unknown-physics-manipulation-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - Exact quasi-static planar pushing mechanics follow Mason (1986), Goyal, Ruina & Papadopoulos (1991) ellipsoidal limit-surface wrench-to-twist equations, and Hogan, Grau & Rodriguez (2020) hybrid sticking/sliding modes.
  - Gentle tap active system identification of hidden CoM & gyration radius follows Lynch, Maekawa & Tanie (1992).
  - Contact-mode search with geometric feasibility checks and obstacle-triggered face switching relates to Logic-Geometric Programming (Toussaint 2015) and integrated TAMP (Garrett et al. 2021).
  - Push-T behavioral cloning comparators follow the visuomotor BC paradigm (Chi et al. 2023 Diffusion Policy), evaluated here via two real PyTorch MLPs: world-frame `bc_mlp_trajectory_policy` AND an $\text{SE}(2)$-equivariant `bc_relative_frame_mlp` that genuinely solves Axis 2 while isolating Axes 1, 3, and 4.
- **Mandatory zero-stub baselines & mechanistic ablations included:**
  - `bc_mlp_trajectory_policy` (world-frame PyTorch BC MLP, `43.8 KB`),
  - `bc_relative_frame_mlp` ($\text{SE}(2)$-equivariant relative-frame PyTorch BC MLP, `42.3 KB`),
  - `hybrid_no_sysid_ablation` (ablates Axis 1 active CoM/gyration sys-id),
  - `hybrid_no_habit_suspension_ablation` (ablates Axis 3 contact-face habit suspension),
  - `hybrid_no_tool_op_adaptation_ablation` (ablates Axis 4 functional tool operator identification $Op(\text{tool}, u)$),
  - `oracle_known_physics_planner` (upper bound with true hidden physics & tool geometry).
- **Contribution beyond prior work:** No novel limit-surface equation or TAMP solver is claimed; this contract confirms on 5 fresh CPU seeds that a `< 1 KB` (`456 B`, $\ll 5\text{ MB}$ budget and `~93×` smaller than `~43 KB` BC MLPs) hybrid relational Push-T core achieves near-oracle OOD generalization across all four axes (hidden physics shift, moving relational assembly goal, obstacle-forced habit suspension, and swappable pusher tools) while two genuinely strong in-distribution BC baselines and each targeted mechanistic ablation collapse on their respective OOD axes.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds recorded separately from wall seconds in `reports/phase-e2-contract-runtime.json`.
- **World `E3` (`UnknownPhysicsRelationalPushT`):** `180` expert closed-loop in-distribution demonstration episodes (`~600–750` state-action pairs) train BOTH `bc_mlp_trajectory_policy` (`43,808 B`, `180` epochs Adam) and `bc_relative_frame_mlp` (`42,272 B`, `180` epochs Adam) per seed. Evaluated across `20` episodes $\times$ `5` regimes = `100` eval episodes per arm per seed (`7` arms = `700` episodes/seed, `max_pushes = 6`, `pos_tol = 0.072`, `ang_tol = 0.14 rad`):
  1. `in_dist`: nominal CoM `(0,0)`, `c_ls = 0.22`, target `(0,0,0)`, open space, `point_pusher`;
  2. `axis1_physics_shift`: hidden off-center `com_x in ±[0.075, 0.115]`, `com_y in ±[0.09, 0.15]`, `c_ls in [0.11, 0.15]`;
  3. `axis2_relational_moving_goal`: unseen target block $B$ pose far from origin (`|x_B|, |y_B| in [1.4, 2.8]`, arbitrary $\theta_B \in [-\pi, \pi]$);
  4. `axis3_obstacle_habit_suspension`: inverted approach + workspace obstacle pillar `(0.0, -0.60, r=0.12)` blocking habitual `stem_bottom` corridor, requiring habit suspension to crossbar faces `(3, 4, 5)`;
  5. `axis4_tool_swap`: unseen swappable pusher tools (`wide_paddle` & `L_pusher` alternating) identified via `3` gentle contact probes (`d = 0.025`).
- **Separate byte-exact reports (Rule M4):** `reports/phase-e2-contract.json.gz` (canonical UTF-8 SHA-256 verified on readback + `DET2` bit-exact check) and `reports/phase-e2-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars

Requires global determinism bar **`DET2`: `bit_exact == True`** (repeating `seed = 646` smoke pass bit-for-bit). Verdict is scored as **`E3_VERDICT`**.

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`E3.1`** | Non-strawman BC calibration & compact hybrid footprint (`< 5 MB`) | On `in_dist`, `bc_mlp_trajectory_policy` achieves mean solve rate `>= 0.80` (`5/5 >= 0.70`), `bc_relative_frame_mlp` achieves mean solve rate `>= 0.88` (`5/5 >= 0.80`) AND `axis2_relational_moving_goal` mean `>= 0.75` (`5/5 >= 0.65`), while `hybrid_relational_pusht` achieves `in_dist >= 0.95` (`5/5`) at `persistent_bytes <= 2048` (`<= 0.05 × bc_relative_frame_mlp` bytes `5/5`, and `< 5 MB`) |
| **`E3.2`** | Full 4-axis OOD generalization vs. absolute & equivariant BC baselines | `hybrid_relational_pusht` achieves `ood_4axis_mean_solve_rate >= 0.90` (`5/5`, mean `>= 0.92`) with every individual OOD axis mean `>= 0.85` (`axis1 >= 0.85`, `axis2 >= 0.95`, `axis3 >= 0.95`, `axis4 >= 0.90`), beating `bc_mlp_trajectory_policy` (`mean OOD margin >= +0.70`, `5/5`) and beating $\text{SE}(2)$-equivariant `bc_relative_frame_mlp` (`mean OOD margin >= +0.55`, `5/5`) |
| **`E3.3`** | Exact mechanistic ablation isolation across Axes 1, 3 & 4 | `hybrid_relational_pusht` strictly beats each targeted ablation on its exact axis on `5/5` seeds: (i) vs. `hybrid_no_sysid_ablation` on `axis1_physics_shift` (`mean margin >= +0.60`, `5/5`), (ii) vs. `hybrid_no_habit_suspension_ablation` on `axis3_obstacle_habit_suspension` (`mean margin >= +0.85`, `5/5`), and (iii) vs. `hybrid_no_tool_op_adaptation_ablation` on `axis4_tool_swap` (`mean margin >= +0.40`, `5/5`), with `mean_probes <= 3.0` on probed axes and `mean_collisions <= 0.15` across all axes (`5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `646–650`)

- **Verdict:** **`E3_VERDICT = CONFIRMED` (`3/3` bars PASS)** | **`DET2_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `30fb43058e10dc6addf1f4d63105cbd5b3a519efb759429aac0318b5647bfd50`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `77475ebb57b6d2db84f7a2106006a9b6e64abc1962f27a21525c64d685fb8d4d`
  - Artifacts: [phase-e2-contract.json.gz](../reports/phase-e2-contract.json.gz) and [phase-e2-contract-runtime.json](../reports/phase-e2-contract-runtime.json).
- **Computation:** **`63.66 s` wall** across `5` parallel single-thread CPU workers (**`167.78 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`306.47 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`646–650`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET2`** | **PASS** | `bit_exact = True` on repeated `seed = 646` smoke replay |
| **`E3.1`** | **PASS** | Strong non-strawman BC calibration (`bc_mlp_trajectory_policy` `in_dist = 0.910`, `5/5 >= 0.80`; `bc_relative_frame_mlp` `in_dist = 0.920` & `axis2 = 0.910`, `5/5 >= 0.80`); `hybrid_relational_pusht` hit **`0.990` `in_dist` (`5/5 >= 0.95`)** in **`456 B`** (`0.011×` of `42,272 B` BC MLP, `≪ 5 MB`) |
| **`E3.2`** | **PASS** | `hybrid_relational_pusht` hit **`0.985` 4-axis OOD mean** (`0.950–1.000`, vs. `0.998` oracle; `Axis 1 = 0.970`, `Axis 2 = 1.000`, `Axis 3 = 0.970`, `Axis 4 = 1.000`), beating `bc_mlp_trajectory_policy` (`0.090` OOD, **`+0.895` margin `5/5`**) and beating $\text{SE}(2)$-equivariant `bc_relative_frame_mlp` (`0.320` OOD, **`+0.665` margin `5/5`**) |
| **`E3.3`** | **PASS** | Exact ablation isolation `5/5`: Axis 1 **`0.970` vs. `0.110` `no_sysid` (`+0.860`)**, Axis 3 **`0.970` vs. `0.000` `no_habit_suspension` (`+0.970`)**, Axis 4 **`1.000` vs. `0.440` `no_tool_op` (`+0.560`)**, `3.0` gentle taps on probed axes, `0.00` collisions (`5/5`) |

### 4.2 Per-Seed Breakdown (`646–650`)

| Seed | `hyb in_dist` | `Axis 1 (hyb / no_sys)` | `Axis 2 (hyb / bc_rel / bc_abs)` | `Axis 3 (hyb / no_hab)` | `Axis 4 (hyb / no_tool)` | `4-Axis OOD (hyb / bc_rel / bc_abs / oracle)` |
|---:|---:|---|---|---|---|---|
| `646` | `1.00` | `1.00 / 0.05` | `1.00 / 0.80 / 0.00` | `1.00 / 0.00` | `1.00 / 0.50` | **`1.000`** / `0.287` / `0.087` / `1.000` |
| `647` | `0.95` | `1.00 / 0.05` | `1.00 / 0.90 / 0.00` | `1.00 / 0.00` | `1.00 / 0.40` | **`1.000`** / `0.350` / `0.112` / `1.000` |
| `648` | `1.00` | `1.00 / 0.05` | `1.00 / 1.00 / 0.00` | `0.95 / 0.00` | `1.00 / 0.50` | **`0.988`** / `0.312` / `0.062` / `1.000` |
| `649` | `1.00` | `1.00 / 0.15` | `1.00 / 0.85 / 0.00` | `0.95 / 0.00` | `1.00 / 0.45` | **`0.988`** / `0.325` / `0.100` / `1.000` |
| `650` | `1.00` | `0.85 / 0.25` | `1.00 / 1.00 / 0.00` | `0.95 / 0.00` | `1.00 / 0.35` | **`0.950`** / `0.325` / `0.087` / `0.988` |

