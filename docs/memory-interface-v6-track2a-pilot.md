# Step 3 / Track 2a zero-training pilot: cross-domain zero-anchor & sparse-anchor alignment (seed `520`)

2026-11-29. Zero-training Track 2a pilot on seed `520` evaluating cross-domain analogical alignment between two **independently
trained** neural worlds whose latent spaces are unaligned (`|cos(E^A_i, E^B_i)| ≈ 0.083`, indistinguishable from random vectors in
$\mathbb{R}^{64}$): Domain A = `views3` (`views3-f{0.8, 0.05}.pt`) and Domain B = `peer-ind views1` (`peer-ind-f{0.8, 0.05}.pt`,
independent initialization, encoders, bases, `kcode/kbias`, branch noise, batch order, and reveal stream), with **secret random
entity permutation $\sigma \in S_{1024}$ and secret random relation permutation $\pi \in S_R$** applied to Domain B. Alignment sees
zero entity IDs, zero relation labels, and zero raw input features $z$. All 5 fresh confirmation seeds **`556–560` remain untouched**.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Prior work & theoretical complexity

Prior work is surveyed in [prior work §Step 3 / Track 2a](prior-work.md#step-3--track-2a-cross-domain-analogical-alignment-wl-refinement-and-soft-network-matching-2026-11-29)
(Gentner 1983; Falkenhainer, Forbus & Gentner 1989 SME; Weisfeiler & Leman 1968; Cai, Fürer & Immerman 1992; Gold & Rangarajan 1996
Graduated Assignment; Peyré, Cuturi & Solomon 2016 Gromov-Wasserstein; Singh et al. 2008 IsoRank; Bayati et al. 2013 message-passing
alignment). Exact automorphism orbit ceilings $\le 1 / |\operatorname{Orbit}_{\operatorname{Aut}}(x)|$ follow
[architecture and next directions §3.3](architecture-and-next-directions.md). Nothing here is claimed as a novel graph-matching
algorithm.

### Declared theoretical time & storage complexity (per `docs/computation-reporting.md`)

- **Persistent learned state:** unchanged checkpoints (`3.40 MB` Domain A, `2.3 MB` Domain B; zero new learned parameters).
- **Stage I (unlabelled relation matching, $R \le 26$, $N = 1{,}024$):**
  - Exact 3-way composition containment tensor $C_{rst}$: $O(R_s R N^2 + R_d R N^3)$ (`~1.5 s` CPU using sparse lookup for
    $\deg \le 2$ relations and `float32` matmul for dense relations); storage $O(R^3)$ (`140 KB` `float64`).
  - Multi-start QAP + Hungarian + exact 2-opt swap descent: $O(S \cdot (T_{\text{qap}} R^4 + R^5))$ (`< 0.3 s` for $R \le 26$).
- **Stage II (entity alignment, $N = 1{,}024$):**
  - Invariant-seeded WL + Track 1c AC-3: $O(T_{\text{wl}} N \sum_{r \in \mathcal{R}_s} \bar{d}_r \log \bar{d}_r)$ (`< 1 s` CPU),
    temporary storage $O(N R)$.
  - Noise-tolerant IsoRank / Sinkhorn soft alignment (`iters = 18`, graduated sharpening): $O(T \cdot R \cdot N^2 \cdot \bar{d})$
    sparse/dense matmuls (`~6 s` CPU per call at $N = 1{,}024$) + $O(N^3)$ Hungarian projection; temporary storage $O(N^2)$ (`8 MB` `float64`).
- **Scope note on `‖M_r E_x‖` profiles:** a pre-pilot confound check verified `corr(‖E^A‖, ‖E^B‖) = 0.017` (`lin`) / `-0.101` (`nl`)
  and `corr(‖M_r x‖, told[r]) ∈ [-0.05, +0.01]` (identical on untold-only rows), while noting that `‖M_r x‖` correlation on regular
  relations (`~0.50`) partly reflects shared 10-bit feature geometry whereas **`crst_full`, `inv_wl_ac3`, and `soft_align_graph_only`
  are 100% feature-space-independent** (using thresholded relational graphs only).

---

## 2. Provenance & measured computation

- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track2a_pilot`
- **Runner:** [memory_interface_v6_track2a_pilot.py](file:///home/debjit/code/sri/experiments/memory_interface_v6_track2a_pilot.py) (`sha256` in runtime JSON)
- **Inputs (seed `520`, SHA-256 verified, `0` `B2-inter` misses):** `views3-f{0.8, 0.05}.pt` (Domain A) vs. `peer-ind-f{0.8, 0.05}.pt` `views1` (Domain B).
- **Reports:** `reports/memory-interface-v6-track2a-pilot.json.gz` (SHA-256 `159360684a19...`) and `reports/memory-interface-v6-track2a-pilot-runtime.json`.
- **Cost:** CPU only (`torch.set_num_threads(1)`, default OpenBLAS threads inside NumPy matmuls), **`213.3 s` wall**, **`1,413.6 s` process CPU**, peak RSS **`3,804 MiB`**, `peak_cuda_bytes: null`.

---

## 3. Results (seed `520`)

### Stage I — Zero-anchor unlabelled relation matching (`k = 0` entity anchors)

| Regime | $R$ | `deg_only` | `op_norm_only` | `walks` | **`crst_full`** (100% feature-free) | **`crst_plus_opnorm`** | `crst_l1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `f08_all26` | 26 | `0.769` | `0.346` | `0.923` | **`1.000`** (`26/26`) | **`1.000`** (`26/26`) | `0.0000` |
| `f08_no_order` | 24 | `0.792` | `0.333` | `0.917` | **`1.000`** (`24/24`) | **`1.000`** (`24/24`) | `0.0000` |
| `f08_perm_only` | 6 | `1.000` | `0.333` | `1.000` | **`1.000`** (`6/6`) | **`1.000`** (`6/6`) | `0.0000` |
| `f05_learnable12` *(noisy)* | 12 | `0.417` | `0.667` | `0.667` | `0.833` (`10/12`) | **`1.000`** (`12/12`) | `0.0052` |
| `f05_no_order10` *(noisy)* | 10 | `0.300` | `0.600` | `0.400` | `0.800` (`8/10`) | **`1.000`** (`10/10`) | `0.0045` |

- At `f = 0.8`, pure feature-free `crst_full` recovers **`100%` of unlabelled relations** (`26/26`, `24/24`), resolving symmetric pairs
  (`r20/r21`, `r24/r25`) that degree and single-relation walk traces miss (`0.769 / 0.923`).
- At noisy `f = 0.05`, adding continuous `‖M_r E_x‖` profiles (`crst_plus_opnorm`) lifts relation discovery from `0.800–0.833` to **`1.000` (`12/12` and `10/10`)**.

### Stage II — Entity alignment vs. exact $\operatorname{Aut}$-orbit ceilings (using discovered $\hat{\pi}$)

| Regime & anchors | Exact $\operatorname{Aut}$ ceiling | `wl1_plain` | `inv_wl_ac3` (expected top-1 / orbit) | `op_norm_only` | **`soft_align_graph_only` / `+opnorm`** |
|---|---:|---:|---:|---:|---:|
| `f08_all26` ($k=0$) | `1.0000` *(proved)* | `0.0000` | `0.0000` *(all-rel)* → **`1.0000` *(sparse-WL)*** | `0.3389` | **`1.0000`** *(graph-only, f1=1.000)* |
| `f08_no_order` ($k=0$) | `1.0000` *(proved)* | `1.0000` | **`1.0000` / `1.000`** | `0.2207` | — |
| `f08_perm_only` ($k=0$) | **`0.5000`** *(proved $\mathbb{Z}_2$)* | `0.0010` | **`0.5000` / `1.000`** *(exact ceiling!)* | `0.0342` | — |
| `f08_perm_only` ($k=1$) | **`1.0000`** *(proved)* | `1.0000` | **`1.0000` / `1.000`** | `0.0352` | — |
| `f08_ball1_sym` ($k=0/1/2/4$) | `0.0059 / 0.5625 / 0.7500 / 1.0000` | `0.001 / 0.313 / 0.500 / 1.000` | **`0.0059 / 0.5625 / 0.7500 / 1.0000`** (`orb=1.000`) | — | — |
| `f05_learnable12` ($k=0/1/5/10$) | `1.0000` *(proved)* | `0.000–0.010` | `0.000–0.010` *(shatters)* | `0.051–0.061` | **`1.0000` / `1.0000`** (`f1=0.967`) |
| `f05_no_order10` ($k=0/1/5/10$) | `1.0000` *(proved)* | `0.000–0.010` | `0.000–0.010` *(shatters)* | `0.024–0.032` | **`1.0000` / `1.0000`** (`f1=0.967`) |
| **Non-iso control (`s520` vs `s521`)** | — | — | `empty_dom = 1.000`, `f1 = 0.034` | — | **`f1 = 0.341`** (`crst_l1 = 0.0055`, rejected) |

---

## 4. Pilot lessons frozen into the confirmation contract (`556–560`)

1. **Lesson T2a-1 (dense-boundary WL shattering):** On `f08_all26`, ~30 boundary edge flips out of 523,776 in `r24/r25` (`order`)
   shattered exact all-relation WL hashing (`0.0000`). Restricting discrete `inv_wl_ac3` to **sparse relations ($\deg \le 64$)** —
   or running `soft_align_graph_only` on all 26 relations — immediately restores **`1.0000` exact (`1,024/1,024`)**.
2. **Lesson T2a-2 (1-WL blindness vs. exact $\operatorname{Aut}$ ceilings):** Plain 1-WL collapsed to `0.0010` on regular `perm_only`
   at $k = 0$, while cycle-length + self-loop seeded `inv_wl_ac3` hit **`100.0%` of the exact $\mathbb{Z}_2$ ceiling (`0.5000`,
   `1.000` orbit accuracy)** at $k = 0$, jumped to **`1.0000` from `k = 1` single anchor**, and matched `ball1`'s stabilizer ceiling at
   every $k \in \{0, 1, 2, 4\}$.
3. **Lesson T2a-3 (51-row noise & non-isomorphic rejection):** At `f = 0.05`, hard discrete WL shattered (`0.0000`), while
   IsoRank/Sinkhorn `soft_align_bp` hit **`1.0000`** (`f1 = 0.967`) even at $k = 0$ anchors without total orders. On non-isomorphic
   `s520` vs. `s521`, `soft_align` scored `rep_edge_f1 = 0.341`, freezing the isomorphism-acceptance threshold at **`rep_edge_f1 >= 0.80`**
   for confirmation on `556–560`.
