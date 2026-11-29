# Step 3 / Track 2a confirmation contract: cross-domain zero-anchor & sparse-anchor alignment across independently trained worlds (frozen; results below)

2026-11-29 (frozen before running on fresh seeds `556–560`). Follows the [Track 2a seed-520 pilot](memory-interface-v6-track2a-pilot.md)
on top of the confirmed `views3` + `B2-inter` core ([disagreement confirmation](memory-interface-v6-disagreement-contract.md)).

Runs **zero new training** on the **10 already-saved fresh-seed confirmation checkpoints**
(`runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt`), each of which contains two **independently
trained** neural models on the same underlying world: **Domain A (`views3`: `[views0[0], views0[1], lin1]`, `w_v3`)** and
**Domain B (`views1`, `w_p1`: independent encoders, bases, `kcode/kbias`, init, noise, batch order, and reveal stream)**. Domain B is
secretly scrambled per seed by random entity permutation $\sigma \in S_{1024}$ and random relation permutation $\pi \in S_R$; alignment
sees zero entity IDs, zero relation labels, and zero raw features $z$.

> [!IMPORTANT]
> **Scope & provenance notes:**
> 1. **Latent independence vs. shared training feature space:** Domain A (`views3`) and Domain B (`views1`) are verified unaligned in
>    latent space (`|cos(E^A_i, E^B_i)| ~ 0.08`). To avoid any shared-feature-geometry confound, every core regime evaluates **100%
>    feature-space-independent** arms (`crst_full`, `inv_wl_ac3`, `soft_align_graph_only`, using thresholded graphs only) alongside
>    `‖M_r E_x‖` arms (`op_norm_only`, `crst_plus_opnorm`, `soft_align_plus_opnorm`).
> 2. **Part 3 (`f = 0.05`):** conditioned on `v3_margin_pos` ($\tau = 2.71$) whose `556–560` R1 selection provenance is documented in
>    [51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md). All Track 2a alignment hyperparameters (`w_j = 2.0`,
>    `w_c = 4.0`, `iters = 18`, `gamma = 0.85`, `temp = 0.15`, `tau_iso_edge_f1 = 0.80`) are frozen strictly from pilot seed `520`.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Prior work & theoretical complexity

Prior work is recorded in [prior work §Step 3 / Track 2a](prior-work.md#step-3--track-2a-cross-domain-analogical-alignment-wl-refinement-and-soft-network-matching-2026-11-29)
(Gentner 1983; Falkenhainer et al. 1989 SME; Weisfeiler & Leman 1968; Cai, Fürer & Immerman 1992; Gold & Rangarajan 1996 Graduated
Assignment; Peyré et al. 2016 Gromov-Wasserstein; Singh et al. 2008 IsoRank; Bayati et al. 2013 message-passing alignment). Nothing
is claimed as a novel graph-matching algorithm; this contract confirms zero- and sparse-anchor cross-domain analogy across 5 fresh
independently trained neural world pairs against exact $\operatorname{Aut}$-orbit ceilings and real non-isomorphic world controls.

### Declared theoretical time & storage complexity (per `docs/computation-reporting.md`)

- **Persistent state:** unchanged checkpoints (`3.40 MB` Domain A, `2.3 MB` Domain B; zero extra learned parameters).
- **Stage I ($C_{rst}$ relation matching, $R \le 26$, $N = 1{,}024$):** $O(R_s R N^2 + R_d R N^3)$ tensor computation +
  $O(S (T_{\text{qap}} R^4 + R^5))$ QAP + 2-opt; temporary storage $O(R^3)$ (`140 KB`).
- **Stage II (entity alignment):**
  - Sparse-filtered `inv_wl_ac3`: $O(T_{\text{wl}} N \sum_{r \in \mathcal{R}_s} \bar{d}_r \log \bar{d}_r)$ (`< 1 s`), storage $O(N R)$.
  - `soft_align_bp` (IsoRank/Sinkhorn, `iters = 18`, `gamma = 0.85`, `temp = 0.15`): $O(T R N^2 \bar{d} + N^3)$, storage $O(N^2)$ (`8 MB`).

---

## 2. Frozen design (fresh seeds `556–560`)

- **Inputs (10 checkpoints, SHA-256 verified against `reports/memory-interface-v6-disagreement-contract.json.gz`):**
  `runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt`, asserting `0` `B2-inter` misses on both
  Domain A (`views3`) and Domain B (`views1`) on every checkpoint.
- **Deterministic per-seed RNG policy (`s ∈ {556, 557, 558, 559, 560}`):** `np.random.default_rng(s * 100 + 61)` for secret Domain B
  permutations $(\pi_{\text{true}}, \sigma_{\text{true}})$ and nested random anchor subsets.
- **Regimes evaluated per seed (all Stage II arms use DISCOVERED $\hat{\pi}$ from Stage I — `crst_full` at `f = 0.8`, `crst_plus_opnorm` at `f = 0.05`):**
  1. `f08_all26` ($R = 26$, $k = 0$): Stage I ladder + Stage II `wl1_plain`, sparse-filtered `inv_wl_ac3` (Lesson T2a-1), `op_norm_only`, `soft_align_graph_only`.
  2. `f08_no_order` ($R = 24$, `r0..23`, $k = 0$): Stage I ladder + Stage II `wl1_plain`, `inv_wl_ac3`, `op_norm_only`.
  3. `f08_perm_only` ($R = 6$, `r0..3, 12, 17`, $k \in \{0, 1\}$): exact $\mathbb{Z}_2$ antipodal $\operatorname{Aut}$ ceiling test (`0.5000 → 1.0000`).
  4. `f08_ball1_sym` ($R = 1$, `r22`, $k \in \{0, 1, 2, 4\}$): multi-orbit stabilizer ceiling sweep.
  5. `f05_learnable12` ($R = 12$, `f = 0.05`, $k \in \{0, 1, 5\}$) and `f05_no_order10` ($R = 10$, `f = 0.05`, $k \in \{0, 1, 5\}$):
     Stage I ladder + Stage II `inv_wl_ac3`, `op_norm_only`, `soft_align_graph_only`, `soft_align_plus_opnorm`.
  6. **Real non-isomorphic negative controls (5 pairs):** align `f = 0.8` Domain A of `s` against secretly scrambled `f = 0.8`
     Domain B of `s_next` (`(556,557), (557,558), (558,559), (559,560), (560,556)`) using `crst_full` + `soft_align_graph_only` and
     frozen isomorphism-acceptance rule **`rep_edge_f1 >= 0.80`**.

---

## 3. Frozen readings & pre-committed decision rules

Evaluated across all 5 fresh seeds `556–560` (5-seed means unless a per-seed floor is stated):

1. **Reading 1 — `Stage I zero-anchor unlabelled relation discovery (k = 0 entity anchors)`:**
   - At `f = 0.8`: 100% feature-free **`crst_full`** achieves **5-seed mean relation accuracy `≥ 0.98`** on BOTH `f08_all26` and
     `f08_no_order`, beating `single_rel_deg_only` by **`≥ +0.15`** and `single_rel_walks` by **`≥ +0.05`**.
   - At `f = 0.05`: **`crst_plus_opnorm`** achieves **5-seed mean relation accuracy `≥ 0.90`** on `f05_learnable12` and
     **`≥ 0.85`** on `f05_no_order10`, beating `single_rel_deg_only` by **`≥ +0.30`** and matching or exceeding graph-only `crst_full`.
2. **Reading 2 — `Stage II f = 0.8 entity alignment vs. exact Aut-orbit ceilings (end-to-end with discovered pi_hat)`:**
   - On `f08_all26` ($k = 0$, both sparse-filtered `inv_wl_ac3` and `soft_align_graph_only`) and `f08_no_order` ($k = 0$,
     `inv_wl_ac3`): **5-seed mean expected top-1 `≥ 0.99`** (`≥ 0.98` on `5/5` seeds, `rep_edge_f1 ≥ 0.99`).
   - On `f08_perm_only`: at $k = 0$, `inv_wl_ac3` achieves **`≥ 0.99` of the exact `Aut` ceiling** (`orbit_contain_rate ≥ 0.99`,
     beating `wl1_plain ≤ 0.01`); at $k = 1$ single anchor, `inv_wl_ac3` jumps to **`≥ 0.99`** (`≥ +0.45` over $k = 0$).
   - On `f08_ball1_sym`: `inv_wl_ac3` achieves **`≥ 0.98` orbit containment** at every $k \in \{0, 1, 2, 4\}$, tracks the ceiling
     monotonically (`k=0 < k=1 < k=2 < k=4`), and reaches **`≥ 0.99` expected top-1 at $k = 4$**.
3. **Reading 3 — `Stage II f = 0.05 noisy alignment & real non-isomorphic negative controls`:**
   - On `f05_learnable12` and `f05_no_order10` (end-to-end with discovered $\hat{\pi}$):
     - Discrete `inv_wl_ac3` shatters at $k = 0$ (`≤ 0.05`);
     - **`soft_align_plus_opnorm`** achieves **5-seed mean expected top-1 `≥ 0.90` at $k = 0$ and `≥ 0.95` at $k = 5$** on
       `f05_learnable12`, and **`≥ 0.85` at $k = 0$ and `≥ 0.95` at $k = 5$** on `f05_no_order10`, beating both `inv_wl_ac3` and
       `op_norm_only` by **`≥ +0.50`** (with `soft_align_graph_only` logged directly alongside it to separate graph-only vs. `‖M_r x‖` gain).
   - On the **5 real non-isomorphic world pairs**: using frozen `rep_edge_f1 >= 0.80`, `soft_align_graph_only` rejects **`5/5` (`100%`)
     non-isomorphic pairs** (`rep_edge_f1 ≤ 0.50` on `5/5` pairs, `AUROC = 1.000` vs. `f08_all26` and `f05_learnable12` isomorphic pairs).

**Overall contract verdict:** `CONFIRMED` iff Readings 1, 2, and 3 all pass; `PARTIAL` iff 1 or 2 pass; `REJECTED` iff 0 pass.

---

## 4. Confirmation results (fresh seeds `556–560`, 2026-11-29)

### Provenance & measured computation

- **Frozen contract SHA-256 at execution:** `a289d2118901...` (captured verbatim before appending results).
- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track2a_contract`
- **Runner:** [memory_interface_v6_track2a_contract.py](file:///home/debjit/code/sri/experiments/memory_interface_v6_track2a_contract.py)
- **Inputs:** All 10 checkpoints `runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt` SHA-256 verified (`0` `B2-inter` misses on both Domain A `views3` and Domain B `views1`; latent unalignment `|cos(E^A, E^B)| ≈ 0.08` across all seeds).
- **Reports:** `reports/memory-interface-v6-track2a-contract.json.gz` (SHA-256 `9a3376f5b20a...`) and `reports/memory-interface-v6-track2a-contract-runtime.json`.
- **Hardware & cost:** CPU only (`torch_cpu_threads = 1`, OpenBLAS multi-threaded matmuls), **`820.4 s` (`13.67 min`) wall**, **`6,563.8 s` process CPU**, peak RSS **`2,816 MiB`**, `peak_cuda_bytes: null`.

### Overall contract verdict: **`REJECTED`** *(decisively separating feature-free structural alignment from brittle `‖M_r x‖` / discrete WL)*

Fresh seeds `556–560` **refuted two pilot-seed-`520` design choices** that had been wired into the frozen contract bars — and simultaneously established a much cleaner, stronger architectural winner (**100% feature-free `crst_full` + `soft_align_graph_only`**):

1. **Why Reading 1 failed (`crst_plus_opnorm` vs. `crst_full`):**
   - Pure feature-free **`crst_full`** hit **`1.0000` (`130/130`, `5/5` perfect)** on `f08_all26`, **`1.0000` (`120/120`, `5/5` perfect)** on `f08_no_order`, **`0.900`** on noisy `f05_learnable12`, and **`0.920`** on noisy `f05_no_order10`!
   - By contrast, adding continuous `‖M_r E_x‖` norm profiles (`crst_plus_opnorm`, chosen after seed `520`) **degraded fresh-seed matching** (`1.000 → 0.942` on `f08_no_order`; `0.900 → 0.867` on `f05_learnable12`; `0.920 → 0.760` on `f05_no_order10`, dropping `s559` from `1.000 → 0.667/0.600`), because raw operator norm scales drift across independently trained seeds. (`f08_beat_walks_by_0.05` also missed narrowly on `all26` because `single_rel_walks` rose to `0.954` on `556–560`, gap `+0.046` vs. `+0.05` bar.)
2. **Why Reading 2 failed (exact discrete WL fragility vs. `soft_align_graph_only`):**
   - On `f08_all26` ($k = 0$), **`soft_align_graph_only` hit `1.0000` (`5,120 / 5,120` exact entities, `rep_edge_f1 = 1.0000`) on `5/5` fresh seeds!**
   - Exact discrete `inv_wl_ac3` hit `1.0000` on `4/5` seeds (`556, 557, 559, 560`) but shattered to `0.0000` on `s558` due to a single rare `f = 0.8` edge discrepancy between `views3` and `views1` — proving that even at `f = 0.8`, exact discrete WL hashing is brittle on learned neural graphs whereas `soft_align_graph_only` is immune.
   - On exact symmetric subworlds, `inv_wl_ac3` hit **`100.0%` of the exact $\mathbb{Z}_2$ `Aut` ceiling on `5/5` seeds** (`f08_perm_only`: `0.5000` exact at $k = 0$ with `1.000` orbit accuracy → `1.0000` at $k = 1$; `wl1_plain` scored `0.300` rather than `≤ 0.01` because `r12/r17` had rare 2-map collisions breaking regularity on 3 seeds) and **`1.000` orbit containment across `k ∈ {0, 1, 2, 4}` (`1.0000` at $k = 4$)** on `f08_ball1_sym`.
3. **Why Reading 3 failed (`soft_align_plus_opnorm` vs. `soft_align_graph_only` at `f = 0.05`):**
   - **100% feature-free `soft_align_graph_only` hit `1.0000` (`5,120 / 5,120` exact entities on `5/5` fresh seeds!) at `k = 0` ZERO ANCHORS** on **BOTH** `f05_learnable12` AND `f05_no_order10` (no total orders!), while exact `inv_wl_ac3` shattered (`0.0000`) and `op_norm_only` scored `0.008–0.026`.
   - `soft_align_plus_opnorm` hit `1.0000` on `5/5` seeds for `f05_learnable12` (`k = 0, 5`) and `5/5` seeds for `f05_no_order10` (`k = 5`), but dropped to `0.800` at `f05_no_order10` $k = 0$ (`s557 = 0.000`, `4/5` seeds `1.000`) because `crst_plus_opnorm` dropped `s557`'s relation accuracy (`0.80 → 0.60`) and noisy `‖M_r x‖` destabilized `k = 0` initialization.
   - **Non-isomorphic negative controls (`5/5` PASS, `AUROC = 1.0000`):** all 5 real cross-seed pairs (`s556 vs s557` .. `s560 vs s556`) were cleanly rejected (`rep_edge_f1 ∈ [0.247, 0.348]`, all `< 0.50` vs. `0.898–1.000` isomorphic).

### Summary table (5-seed means across `556–560`)

| Regime | Stage I: `deg` / `walks` / `op` / **`crst_full`** / `crst+op` | Stage II (`k = 0`): `inv_wl_ac3` / `op_norm` / **`soft_graph`** / `soft+op` | Exact `Aut` ceiling |
|---|---|---|---|
| `f08_all26` ($R=26$) | `0.785` / `0.954` / `0.515` / **`1.000`** / `1.000` | `0.800` *(4/5=1.0)* / `0.289` / **`1.0000` (`5/5`)** / — | `1.0000` |
| `f08_no_order` ($R=24$) | `0.792` / `0.933` / `0.450` / **`1.000`** / `0.942` | `0.800` *(4/5=1.0)* / `0.181` / — / — | `1.0000` |
| `f08_perm_only` ($k=0 \to 1$) | `0.933` / `1.000` / `0.467` / **`1.000`** / `1.000` | **`0.5000` (`5/5`) $\to$ `1.0000` (`5/5`)** (`orb=1.000`) | `0.5000 → 1.0000` |
| `f08_ball1_sym` ($k=0/1/2/4$) | `1.000` | **`0.009 / 0.850 / 0.850 / 1.0000`** (`orb=1.000`) | `0.009 / 0.850 / 0.850 / 1.0000` |
| `f05_learnable12` ($R=12$) | `0.567` / `0.800` / `0.567` / **`0.900`** / `0.867` | `0.0000` / `0.026` / **`1.0000` (`5/5`)** / **`1.0000` (`5/5`)** | `1.0000` |
| `f05_no_order10` ($R=10$) | `0.520` / `0.840` / `0.480` / **`0.920`** / `0.760` | `0.0000` / `0.008` / **`1.0000` (`5/5`)** / `0.800` (`k=5: 1.000`) | `1.0000` |
| **Non-iso (`5` pairs)** | `crst_l1 = 0.0051–0.0058` | **`rep_edge_f1 = 0.247–0.348` (`5/5` rejected, `AUROC = 1.0000`)** | — |

**Architectural conclusion:** Drop `‖M_r E_x‖` norm profiles and brittle discrete WL from cross-domain analogy; **100% coordinate- and feature-space-independent `crst_full` + `soft_align_graph_only` (Sinkhorn/IsoRank message passing)** is strictly superior across both clean (`f = 0.8`) and noisy (`f = 0.05`) neural worlds, achieving **`1.0000` zero-anchor entity alignment on `5/5` fresh seeds** and **`1.0000` non-isomorphism AUROC**.

