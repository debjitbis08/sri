# Step 3 / Track 2b confirmation contract: sparse/on-demand event & pair nodes for non-decomposable ternary relations (frozen; results below)

2026-11-29 (frozen before running on fresh seeds `556–560`). Follows the [Track 2b seed-520 pilot](memory-interface-v6-track2b-pilot.md)
on top of the confirmed `views3` + `B2-inter` core ([disagreement confirmation](memory-interface-v6-disagreement-contract.md)).

Evaluates sparse/on-demand event & pair nodes with functional projections $(\pi_1, \pi_2, \text{res})$ over the **5 fresh `f = 0.8`
`views3` entity code banks** (`runs/memory-interface-v6-disagreement-contract/states/f0.8-s{556..560}.pt`, frozen entity codes
$E = [E_{\text{lin}}, E_{\text{nl}}] \in \mathbb{R}^{1024 \times 128}$, zero retraining of `views3`), with all Track 2b hyperparameters
frozen strictly from pilot seed `520`.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Prior work & theoretical complexity

Prior work is recorded in [prior work §Step 3 / Track 2b](prior-work.md#step-3--track-2b-eventpair-reification-and-compositional-binding-for-higher-arity-relations-2026-11-29)
(Davidson 1967; Wen et al. 2016 m-TransH; Fatemi et al. 2020 HSimplE/HypE; Smolensky 1990 TPR; Plate 1995 HRR). Nothing is claimed
as a novel binding architecture; this contract confirms the computational, generalization, and functional-projection boundaries of
on-demand pair nodes vs. $\Theta(N^2)$ pair tables, sparse observed-only event storage, binary projections, and orderless binding on
5 fresh `views3` entity banks.

### Declared theoretical time & storage complexity (per `docs/computation-reporting.md`)

- **Full pair table ($\Theta(N^2)$):** $1{,}048{,}576 \times 128 \times 4\text{ B} = \mathbf{536.9\text{ MB}}$ (`float32` pair codes).
- **Sparse observed events ($O(M)$):** $M = 8{,}192$ (`0.78%` of $N^2$) $= \mathbf{4.19\text{ MB}}$ (`128×` smaller).
- **On-demand `BilinearPairNet` ($O(d_{\text{in}} d_h + d_h^2)$, $O(1)$ in $N$):** `279,745` `float32` params $= \mathbf{1.12\text{ MB}}$
  (`480×` smaller than full table at $N = 1{,}024$); `1,200` AdamW steps $\times$ batch `256` (`~10 s` CPU/fit); `1` pair node per
  lookup, `2` per 2-step composition, `1,024` per unconstrained inverse, `~121` per Track 1c+2b conjunctive ternary CSP (`8,666×`
  fewer than $N^2$).

---

## 2. Frozen design (fresh seeds `556–560`)

- **Inputs:** 5 SHA-256 verified `f = 0.8` confirmation checkpoints `f0.8-s{556..560}.pt` (`0` `B2-inter` misses asserted per seed).
- **Frozen hyperparameters (fixed from pilot seed `520`; zero tuning on `556–560`):**
  - `M_OBS = 8192` (`0.78%` of $N^2$), `N_STEPS = 1200`, `BATCH_SIZE = 256`, `lr = 3e-3` flat through `75%` then linear decay to `3e-4`, `weight_decay = 1e-4`, `d_in = 128`, `d_p = 128`, `d_h = 256`;
  - Evaluation counts per seed: `N_TEST_PAIRS = 2048`, `N_CHAIN2 = 1024`, `N_INV = 256`, `N_CSP = 128`.
- **5 regimes per seed:** `T1_xor` ($\mathbb{F}_2^{10}$), `T2_mod_add` ($\mathbb{Z}_{1024}$), `T3_dihedral` (non-abelian $D_{512}$),
  `T4_decomposable` ($R_0(x, y) \land R_1(y, z)$), and `T5_episodic_random` ($M = 8{,}192$ arbitrary non-algebraic triples).
- **Arms:** `binary_proj_baseline`, `sparse_observed_events`, `sym_sum_pair`, and `on_demand_pair_net` (plus exact storage scaling
  across $N \in \{64, 128, 256, 512, 1024\}$).

---

## 3. Frozen readings & pre-committed decision rules

Evaluated across all 5 fresh seeds `556–560` (5-seed means):

1. **Reading 1 — `Non-decomposability, ordered functional projections (pi_1, pi_2), and unobserved generalization`:**
   - `binary_proj_baseline` F1 `≤ 0.01` and `sparse_observed_events` `unseen_fwd = 0.000` on `T1_xor`, `T2_mod_add`, `T3_dihedral`;
   - **`on_demand_pair_net`** achieves **`pi1 >= 0.99` and `pi2 >= 0.99`** on all three regimes (beating `sym_sum_pair` by `≥ +0.45`),
     and **`unseen_fwd_acc`**: **`≥ 0.99`** (`T1_xor`), **`≥ 0.98`** (`T2_mod_add`), **`≥ 0.92`** (`T3_dihedral`, beating
     `sym_sum_pair` by **`≥ +0.50`**).
2. **Reading 2 — `On-demand unobserved witnesses: 2-step composition, inverse queries, and Track 1c+2b ternary CSPs`:**
   - **`chain2_unseen_acc`**: **`≥ 0.98`** (`T1_xor`), **`≥ 0.96`** (`T2_mod_add`), **`≥ 0.88`** (`T3_dihedral`, beating `sym_sum_pair`
     by **`≥ +0.55`** and `sparse_observed_events = 0.000`);
   - **`unseen_inv_acc`**: **`≥ 0.98`** (`T1_xor`), **`≥ 0.88`** (`T2_mod_add`), **`≥ 0.80`** (`T3_dihedral`);
   - **Track 1c AC-3 + Track 2b `ternary_csp`:** **`≥ 0.98` valid rate** on ALL three regimes (`T1, T2, T3`, beating
     `sparse_observed_events` by **`≥ +0.55`**) while synthesizing **`≤ 150` pair nodes/query (`≥ 7,000×` fewer than $N^2$)** at
     **`≥ 400×` smaller persistent storage**.
3. **Reading 3 — `Honest scope boundaries (decomposable & unstructured episodic controls)`:**
   - `T4_decomposable`: `binary_proj_baseline` achieves **`≥ 0.99` F1** with `0` pair nodes;
   - `T5_episodic_random`: `on_demand_pair_net` unseen accuracy stays at chance (**`≤ 0.01`**), while `sparse_observed_events` retains
     **`1.000`** on observed events (`O(M)` storage = `128×` smaller than full $N^2$).

**Overall contract verdict:** `CONFIRMED` iff Readings 1, 2, and 3 all pass; `PARTIAL` iff 1 or 2 pass; `REJECTED` iff 0 pass.

---

## 4. Confirmation results (fresh seeds `556–560`, 2026-11-29)

### Provenance & measured computation

- **Frozen contract SHA-256 at execution:** `9b62d9bca708...` (captured verbatim before appending results).
- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track2b_contract`
- **Runner:** [memory_interface_v6_track2b_contract.py](file:///home/debjit/code/sri/experiments/memory_interface_v6_track2b_contract.py)
- **Inputs:** All 5 fresh `f = 0.8` checkpoints `runs/memory-interface-v6-disagreement-contract/states/f0.8-s{556..560}.pt` SHA-256 verified (`0` `B2-inter` misses on all 5 seeds; `views3` entity codes frozen).
- **Reports:** `reports/memory-interface-v6-track2b-contract.json.gz` (SHA-256 `e41f955c404d...`) and `reports/memory-interface-v6-track2b-contract-runtime.json`.
- **Hardware & cost:** CPU only (`4` threads, `peak_cuda_bytes: null`), **`368.8 s` (`6.15 min`) wall**, **`1,468.5 s` process CPU**, peak RSS **`1,871 MiB`**.

### Overall verdict: **`CONFIRMED`** (`17 / 17` pre-registered bars PASS across Readings 1–3 on `5 / 5` fresh seeds)

| Regime (5-seed mean, trained on `0.78%` of $N^2$) | Arm | $\pi_1 / \pi_2$ unseen | **`unseen_fwd`** | **`chain2_unseen`** | `unseen_inv` | **`ternary_csp`** (pairs vs. $N^2$) |
|---|---|---:|---:|---:|---:|---|
| **`T1_xor`** ($\mathbb{F}_2^{10}$) | `binary_proj` / `sparse_obs` | — | `0.0020` / `0.0000` | `—` / `0.0000` | `—` / `0.0000` | `—` / `0.3656` |
| | `sym_sum_pair` | `0.446 / 0.446` | `1.0000` | `1.0000` | — | `1.0000` |
| | **`on_demand_pair_net`** | **`1.000 / 1.000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** (`121` = `8,666×` less) |
| **`T2_mod_add`** ($\mathbb{Z}_{1024}$) | `binary_proj` / `sparse_obs` | — | `0.0020` / `0.0000` | `—` / `0.0000` | `—` / `0.0000` | `—` / `0.3063` |
| | `sym_sum_pair` | `0.414 / 0.409` | `0.9937` | `0.9883` | — | `0.9984` |
| | **`on_demand_pair_net`** | **`1.000 / 1.000`** | **`0.9981`** | **`0.9959`** | **`0.9422`** | **`1.0000`** (`121` = `8,666×` less) |
| **`T3_dihedral`** (non-abelian $D_{512}$) | `binary_proj` / `sparse_obs` | — | `0.0020` / `0.0000` | `—` / `0.0000` | `—` / `0.0000` | `—` / `0.3250` |
| | `sym_sum_pair` | `0.407 / 0.416` | **`0.3408`** *(collapses)* | **`0.1680`** | — | `0.7375` |
| | **`on_demand_pair_net`** | **`1.000 / 1.000`** | **`0.9815`** (`+0.641`) | **`0.9652`** (`+0.797`) | **`0.8539`** | **`0.9984`** (`121` = `8,666×` less) |
| **`T4_decomposable`** | `binary_proj` | — | **`1.0000`** *(F1, 0 pair nodes)* | — | — | — |
| **`T5_episodic_random`** | `sparse_obs` vs. `on_demand` | — | `0.0000` vs. **`0.0011`** *(chance)* | — | — | `obs: 1.000 vs. 0.417` |

- **Storage scaling (`float32`, $d_p = 128$):** full $\Theta(N^2)$ pair table grows `2.1 MB (N=64) → 8.4 MB (128) → 33.6 MB (256) → 134.2 MB (512) → 536.9 MB (1,024)`, whereas `on_demand_pair_net` stays constant at **`1.12 MB` (`480.3×` smaller at $N = 1{,}024$)** and `sparse_observed_events` ($M = 8{,}192$) takes `4.19 MB` (`128×` smaller).

