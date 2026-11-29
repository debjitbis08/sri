# Step 3 / Track 2b pilot: sparse/on-demand event & pair nodes for non-decomposable ternary relations (seed `520`)

2026-11-29. Pilot on seed `520` (`views3-f0.8.pt` frozen entity codes $E = [E_{\text{lin}}, E_{\text{nl}}] \in \mathbb{R}^{1024 \times 128}$)
evaluating Track 2b of [architecture and next directions §4.2 & §5](architecture-and-next-directions.md): testing functional projections
$(\pi_1, \pi_2, \text{res})$ on sparse/on-demand reified pair nodes for non-decomposable ternary relations ($x \circ y = z$) vs.
$\Theta(N^2)$ full pair tables, binary-only projections, sparse observed-only event storage, and orderless symmetric binding. Fresh
confirmation seeds **`556–560` remain untouched**.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Prior work & theoretical complexity

Prior work is surveyed in [prior work §Step 3 / Track 2b](prior-work.md#step-3--track-2b-eventpair-reification-and-compositional-binding-for-higher-arity-relations-2026-11-29)
(Davidson 1967 event reification; Wen et al. 2016 m-TransH; Fatemi et al. 2020 HSimplE/HypE; Smolensky 1990 TPR; Plate 1995 HRR).
On any quasigroup operation $x \circ y = z$ over $|U| = N = 1{,}024$, every 2-way binary projection ($R_{12}, R_{13}, R_{23}$) equals the
universal graph $U \times U$, giving exact F1 $= 2/(N+1) = 0.0020$ **[derived]**.

### Declared theoretical time & storage complexity (per `docs/computation-reporting.md`)

- **Full pair table ($\Theta(N^2)$):** $N^2 = 1{,}048{,}576$ pair nodes $\times d_p = 128 \times 4\text{ B} = \mathbf{536.9\text{ MB}}$
  (`float32` codes alone; grows quadratically with $N$).
- **Sparse observed events ($O(M)$):** $M = 8{,}192$ (`0.78%` of $N^2$) stored event nodes $= \mathbf{4.19\text{ MB}}$ (`128×` smaller),
  but incurs `1 - M/N^2 = 99.22%` missing-witness failure on unseen pairs and chained compositions.
- **On-demand pair synthesis (`BilinearPairNet`, $O(d_{\text{in}} d_h + d_h^2)$):** `279,745` `float32` parameters = **`1.12 MB`**
  (**`480×` smaller** than the full $N = 1{,}024$ pair table; **constant in $N$**). Training: `1,200` AdamW steps $\times$ batch `256`
  (`~9.5 s` CPU). Inference: $O(1)$ pair node per lookup, `2` pair nodes per 2-step composition, `N = 1,024` on-demand pairs per
  unconstrained inverse, and $|D_x||D_y| \approx 121$ on-demand pair nodes per Track 1c+2b conjunctive ternary CSP (**`8,666×` fewer**
  than $N^2$).

---

## 2. Provenance & measured computation

- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track2b_pilot`
- **Runner:** [memory_interface_v6_track2b_pilot.py](file:///home/debjit/code/sri/experiments/memory_interface_v6_track2b_pilot.py)
- **Input:** `runs/memory-interface-v6-disagreement-pilot/states/views3-f0.8.pt` (SHA-256 verified).
- **Reports:** `reports/memory-interface-v6-track2b-pilot.json.gz` (SHA-256 `b3b099cfae3f...`) and `reports/memory-interface-v6-track2b-pilot-runtime.json`.
- **Cost:** CPU only (`4` threads, `peak_cuda_bytes: null`), **`82.9 s` wall**, **`330.3 s` process CPU**, peak RSS **`3,221 MiB`**
  (`~9.5 s` per trained `BilinearPairNet`). Note: an initial cosine-LR run (`1,000` steps) decayed LR too early on non-abelian
  $D_{512}$ (`0.718`); holding `lr = 3e-3` for `75%` of `1,200` steps before linear decay to `3e-4` resolved it cleanly (`0.965`), and
  this schedule is frozen for confirmation.

---

## 3. Results (seed `520`, trained on $M = 8{,}192 = 0.78\%$ of $N^2$)

| Regime | Arm | $\pi_1 / \pi_2$ unseen | `obs_fwd` | **`unseen_fwd`** | **`chain2_unseen`** | `unseen_inv` | **`ternary_csp`** (pairs vs. $N^2$) |
|---|---|---:|---:|---:|---:|---:|---|
| **`T1_xor`** | `binary_proj` | — | — | `0.0020` *(F1)* | — | — | — |
| | `sparse_obs` | — | `1.000` | `0.0000` | `0.0000` | `0.0000` | `0.312` *(obs hits only)* |
| | `sym_sum_pair` | `0.421 / 0.444` | `1.000` | `1.0000` | `1.0000` | — | `1.000` |
| | **`on_demand_net`** | **`1.000 / 1.000`** | **`1.000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.000`** (`121` = `8,666×` less) |
| **`T2_mod_add`** | `sparse_obs` | — | `1.000` | `0.0000` | `0.0000` | `0.0000` | `0.289` |
| | `sym_sum_pair` | `0.400 / 0.423` | `1.000` | `0.9883` | `0.9805` | — | `1.000` |
| | **`on_demand_net`** | **`1.000 / 1.000`** | **`1.000`** | **`0.9971`** | **`0.9902`** | **`0.9336`** | **`1.000`** (`121` = `8,666×` less) |
| **`T3_dihedral`** *(non-abelian)* | `sparse_obs` | — | `1.000` | `0.0000` | `0.0000` | `0.0000` | `0.352` |
| | `sym_sum_pair` | `0.411 / 0.406` | — | **`0.3145`** *(fails)* | **`0.1709`** | — | `0.789` |
| | **`on_demand_net`** | **`1.000 / 1.000`** | **`1.000`** | **`0.9648`** | **`0.9424`** | **`0.8750`** | **`1.000`** (`121` = `8,666×` less) |
| **`T4_decomposable`** | `binary_proj` | — | — | **`1.0000`** *(F1, 0 pair nodes)* | — | — | — |
| **`T5_episodic_random`** | `sparse_obs` vs. `on_demand` | `0.925` | **`1.000`** vs. `0.508` | `0.0000` vs. **`0.0005`** *(honest limit)* | — | — | — |

**Key pilot takeaways (frozen for confirmation on `556–560`):**
1. Ordered multiplicative pair binding (`BilinearPairNet`) over frozen `views3` entity codes solves all three non-decomposable
   quasigroup operations from **`0.78%` of $N^2$** (`480×` smaller storage), achieves **`1.000 / 1.000` $\pi_1 / \pi_2$ projection
   recovery**, solves 2-step unobserved witness compositions (`0.942–1.000`), and integrates directly with Track 1c's AC-3 to solve
   conjunctive ternary CSPs at **`1.000` using `121` on-demand pair nodes (`8,666×` fewer than $N^2$)**.
2. Cheaper orderless `sym_sum_pair` fails $\pi_1 / \pi_2$ unbinding (`~0.41`) and collapses on non-abelian $D_{512}$ (`0.315` unseen,
   `0.171` chain-2).
3. Both honest scope controls behave exactly as §4.2 predicts: `T4_decomposable` needs `0` pair nodes (`1.000` binary F1), and
   `T5_episodic_random` requires sparse observed-event storage (`1.000` vs. `0.0005` on-demand extrapolation).
