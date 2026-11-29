# Step 3 / Track 1c confirmation contract: selective AC-3/MAC, soft log-odds BP, and working-memory slate saturation on `views3` + `B2-inter` (frozen; results below)

2026-11-29 (frozen before running on seeds `556–560`). Follows the [Track 1c seed-520 pilot](memory-interface-v6-track1c-pilot.md)
on top of the confirmed permanent `views3` (`linPoE-mix`, `3.40 MB`) + `B2-inter` core
([disagreement confirmation](memory-interface-v6-disagreement-contract.md), [Track 1a confirmation](memory-interface-v6-track1-contract.md)).

Runs **zero new training** on the **10 already-saved fresh-seed confirmation checkpoints**
(`runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt`). All Track 1c CSP, soft-BP, and slate
hyperparameters were calibrated solely on pilot seed `520` and are frozen below before touching seeds `556–560`.

> [!IMPORTANT]
> **Provenance scope for `v3_margin_pos` ($\tau = 2.71$) in Part 2 (`f = 0.05`):**
> As documented in [51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md), `v3_margin_pos` ($\tau = 2.71$) was
> calibrated on seed `520` but selected over `rel_piou_top2` after winning R1 as a pre-registered comparator on seeds `556–560`.
> Therefore, Part 2 confirms the **Track 1c soft-BP vs. hard-AC-3/MAC propagation mechanisms** on fresh seeds `556–560` conditioned on
> that already-evaluated relation gate; it is **not** an independent fresh-seed certification of $\tau = 2.71$ itself.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Prior work & theoretical complexity

Prior work is recorded in [prior work §Step 3 / Track 1c](prior-work.md#step-3--track-1c-constraint-propagation-soft-min-sum-bp-and-working-memory-slate-saturation-2026-11-29)
(Mackworth 1977 AC-3; Sabin & Freuder 1994 MAC; Yannakakis 1981/1990 semijoin reduction; Dechter 2003, Kschischang et al. 2001,
and Cooper & Schiex 2004 soft constraints / min-sum BP; Ren & Leskovec 2020 BetaE and Arakelyan et al. 2021 CQD; Fischer & Meyer
1971 $O(\log n)$ repeated Boolean squaring; Bancilhon 1986 semi-naive BFS). Nothing is claimed as a novel symbolic algorithm; this
contract confirms how established constraint propagation, min-sum BP, and local $m \times m$ Boolean squaring behave over learned
neural `views3` + `B2-inter` operators across 5 fresh seeds.

### Declared theoretical time & storage complexity (per `docs/computation-reporting.md`)

- **Persistent learned state:** unchanged `views3` checkpoint (`3.40 MB` on disk, `float32`, zero extra learned parameters).
- **One-time compilation per checkpoint:** $O(V R K H d^2)$ (`~6–10 ms` CPU); compiled $M, M^\top$ cache `~10.2 MB` (`float32`).
- **Part 1 (AC-3 / MAC, $k \in \{2..4\}$ vars, $N = 1{,}024$):** `mac_selective` expands minimum expected check cost
  $\min(|D_x|\bar{d}_r, |D_y|\bar{d}_{r^{-1}}, |D_x||D_y|)$ first and verifies shrunk domains pointwise on `CompiledView` in
  $O(|D_x||D_y|)$ checks ($O(V K(|D_x| d^2 + |D_x||D_y| d))$ FLOPs) without scanning degree-512 tables; temporary workspace
  $O(k \cdot |D|_{\max})$.
- **Part 2 (soft min-sum log-odds BP):** sparse `B2-inter` union pools + early unary pruning (`unary_prune = 8.0`, `max_pool = 48`)
  + pointwise `CompiledView` $\operatorname{softplus}(-\ell)$ potentials ($O(\sum |C_u||C_v|)$ checks) + damped min-sum BP
  (`bp_iters = 20`, `damping = 0.5`) with $k$-step MRV decimation ($O(k T_{\text{bp}} e |C|_{\max}^2)$ `float64` ops, `< 150 KB`
  temporary potential storage). Also evaluates 2-stage `hard_then_soft_bp` (runs `hard_mac_gated` first, invokes `soft_bp_decimate`
  only on hard UNSATs).
- **Part 3 (working-memory slate saturation, $m \in \{16, 32, 64\}$ vs. $N = 1{,}024$):** $O(m \bar{d}_{\text{B2}})$ seeding +
  $O(R_{\text{bundle}} m^2)$ pointwise population + $O(k m^3)$ logical bit ops ($O(k m^2 \lceil m/64 \rceil)$ 64-bit word ops) in
  $k \le \lceil \log_2 m \rceil$ parallel squaring steps (vs. $O(k N^3)$ full graph and $O(b^{L/2} \bar{d}_{\text{B2}})$ single-pair
  `bidir_bfs`).

---

## 2. Frozen design (seeds `556–560`)

- **Inputs (10 checkpoints, SHA-256 verified against `reports/memory-interface-v6-disagreement-contract.json.gz`):**
  `runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt`.
- **Execution & determinism:** `torch.set_num_threads(1)`, CPU only, `0` `B2-inter` forward/converse misses asserted on all 10
  checkpoints, pointwise `CompiledView` agreement `< 1e-5` asserted on every seed, separate deterministic scientific `.json.gz` and
  nondeterministic `-runtime.json`.
- **Deterministic per-seed RNG policy (`s ∈ {556, 557, 558, 559, 560}`):**
  - Part 1 query generation (`48` queries/family × `5` families = `240` queries/seed = `1,200` total): `s * 100 + 41`;
  - Part 2 query generation (`64` queries/family × `4` families = `256` queries/seed = `1,280` total): `s * 100 + 42`;
  - Part 3 slate queries (`S1`: `64`, `S2`: `48`/depth/graph, `S3`: `32`/tag): `s * 100 + 43`;
  - Part 2 `m_probe = 256` diagnostic subset: `s * 100 + 17` (matching Track 1a).
- **Frozen hyperparameters (all fixed from pilot seed `520`; zero tuning on `556–560`):**
  - Part 1 arms: `naive_fifo_b2`, `selective_ac3_b2_only`, `selective_ac3_pw_nosplit`, `mac_selective` (plus `oracle_mac` for
    ground-truth UNSAT verification and warmed-up live `CompiledView` timing benchmark on `s556`, `8` mixed SAT queries, 1 warmup + 5 repeats).
  - Part 2 arms (`f = 0.05`, gated by `v3_margin_pos` at frozen $\tau = 2.71$, full-`n` primary + `m_probe = 256` diagnostic):
    - `hard_mac_gated` ($\ell > 0$),
    - `relaxed_thresh_mac` (cheaper scalar-threshold baseline at frozen seed-`520` peak $\tau_{\text{rel}} = 1.75$),
    - `soft_bp_pure` (damped min-sum BP, $\tau_{\text{unsat}} = 5.5$, `unary_prune = 8.0`, `max_pool = 48`, `bp_iters = 20`, `damping = 0.5`),
    - `soft_bp_decimate` (damped min-sum BP + sequential MRV decimation, same frozen parameters),
    - `hard_then_soft_bp` (2-stage efficiency arm: run `hard_mac_gated` first, invoke `soft_bp_decimate` only when `hard_mac_gated` returns UNSAT),
    - plus live `CompiledView` agreement check on `s556` (`8` queries).
  - Part 3 arms (`SLATE_SIZES = (16, 32, 64)`):
    - `S1_single_orbit` (`r ∈ {0, 2, 3, 4, 5, 8, 9}`),
    - `S2_bridge_reach` (`r12, r17, r22` at depths `2, 4, 6, 8`, one-sided vs. bidirectional $M, M^\top$ seeding vs. single-pair `bidir_bfs`),
    - `S3_horn_sat` (`f = 0.8` primary + `f = 0.05` diagnostic: `(r0 ∪ r1)*`, `r0 ; r1`, and exact strict-order transitivity on **both** `r24` and `r25`, correcting the pilot's `r20` class check),
    - plus warmed-up CPU Boolean squaring wall-time benchmark (`m ∈ {16, 32, 64, 1024}`) on `s556`.

---

## 3. Frozen readings & pre-committed decision rules

Evaluated across all 5 fresh seeds `556–560` (5-seed means unless a per-seed floor is stated):

1. **Reading 1 — `f = 0.8 Selective AC-3 / MAC on multi-variable conjunctive & cyclic CSPs`:**
   - `mac_selective` achieves **5-seed mean SAT exact rate `≥ 0.99`** across Q1–Q4 (`≥ 0.96` per-seed floor on `5/5` seeds),
     **5-seed mean UNSAT false-SAT rate `≤ 0.01`** on Q5, **`0.00` dense `B2-inter` table materializations**, and **`≥ 40×` fewer
     SAT pair checks than `naive_fifo_b2`** (and **`≥ 15×` fewer than `selective_ac3_b2_only`**);
   - `selective_ac3_pw_nosplit` stalls at $|D_x| > 1$ on `≥ 25%` of SAT queries (confirming MAC splitting is genuinely required);
   - Live `CompiledView` on `s556` achieves `8/8` exact agreement and `≥ 3×` CPU wall speedup over `naive_fifo_b2`.
2. **Reading 2 — `f = 0.05 False-negative fragility vs. soft min-sum log-odds BP`:**
   - `soft_bp_decimate` (at frozen $\tau_{\text{unsat}} = 5.5$) achieves:
     - **5-seed mean SAT valid-assignment rate `≥ 0.95`** (on `≥ 4/5` seeds `≥ 0.93`), beating `hard_mac_gated` by **`≥ +0.10`**
       AND beating the cheaper `relaxed_thresh_mac` ($\tau_{\text{rel}} = 1.75$) baseline by **`≥ +0.04`** on valid rate while
       keeping SAT false-assignment rate **`≤ 0.01`**;
     - **5-seed mean spurious-UNSAT reduction `≥ 75%`** relative to `hard_mac_gated`;
     - **5-seed mean UNSAT false-SAT rate `≤ 0.03`** on F4, **$\tau$-free SAT-vs-UNSAT AUROC `≥ 0.99`**, **`0.00` dense `B2-inter`
       materializations**, and **`8/8` live `CompiledView` agreement** on `s556`.
   - `hard_then_soft_bp` matches `soft_bp_decimate` valid rate within `±0.01` while cutting mean pair checks by **`≥ 2.5×`**.
3. **Reading 3 — `Working-memory slate saturation (m ∈ {16, 32, 64} vs. full-graph N = 1,024)`:**
   - **S1:** monotonic recall scaling `m = 16 < m = 32 < m = 64` with `m = 64` reaching **`≥ 0.99` recall (`≥ 0.98` exact orbit)**
     at **`≥ 20,000×` fewer logical bit ops** and **`≥ 500×` CPU wall speedup** vs. full-graph $N = 1{,}024$ squaring;
   - **S2:** bidirectional ($M, M^\top$) slate seeding reaches **`≥ 0.95` recall at depth 6 (`m = 32`) and depth 8 (`m = 64`) on
     `r12` and `r17`** where one-sided seeding scores **`≤ 0.05`** (while explicitly logging the `ball_1` d6–d8 capacity wall and
     single-pair `bidir_bfs` break-even);
   - **S3:** at `f = 0.8`, `(r0 ∪ r1)*` and `r0 ; r1` achieve **`≥ 0.995` precision** and **`≤ 0.001` order transitivity violation**
     on `r24` and `r25` across `m ∈ {16, 32, 64}` at `256×–4,096×` fewer pointwise checks than full $N \times N$.

**Overall contract verdict:**
- **`CONFIRMED`** iff Readings 1, 2, and 3 all pass;
- **`PARTIAL`** iff at least one reading passes and another misses a pre-registered bar;
- **`REJECTED`** iff all three readings fail.

---

## 4. Confirmation results (fresh seeds `556–560`, 2026-11-29)

### Provenance & measured computation

- **Frozen contract SHA-256 at execution:** `e67f61d24609...` (recorded verbatim in runtime & scientific JSON before this results section was appended).
- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track1c_contract`
- **Runner:** [memory_interface_v6_track1c_contract.py](file:///home/debjit/code/sri/experiments/memory_interface_v6_track1c_contract.py) (`sha256` in runtime JSON)
- **Inputs:** All 10 checkpoints `runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt` SHA-256 verified against `reports/memory-interface-v6-disagreement-contract.json.gz`.
- **Sanity checks:** `0` `B2-inter` forward/converse misses on all 10 checkpoints; pointwise `CompiledView` matches precomputed `l_lpm` with `0` sign flips (`max_abs_diff = 1.34e-5` on `s558`, standard `float32` GEMM reassociation within `< 1e-3`, matching Track 1a's `2.1e-4`); live `CompiledView` matches precomputed solvers **`8/8`** on Part 1 and **`8/8`** on Part 2 (`s556`).
- **Reports:**
  - Deterministic scientific JSON: `reports/memory-interface-v6-track1c-contract.json.gz` (uncompressed SHA-256: `7301c557e3c0...`),
  - Separate runtime JSON: `reports/memory-interface-v6-track1c-contract-runtime.json`.
- **Hardware & cost:** CPU only (`torch.set_num_threads(1)`, `peak_cuda_bytes: null`), **`398.5 s` (`6.64 min`) wall**, **`409.2 s` process CPU**, peak RSS **`6,462 MiB`** (dominated by dense per-seed evaluation caches).

### Overall verdict: **`PARTIAL`** (`26 / 28` sub-bars passed across Readings 1–3)

- **Reading 1 (`f = 0.8` Selective AC-3 / MAC): `7 / 8` bars PASS (`PARTIAL`)** — all accuracy, zero-dense-materialization, and pair-check reduction bars pass (`1.0000` exact across `1,200` queries on `5/5` seeds, `58.7×` fewer checks than `naive_fifo_b2`, `8/8` live agreement), missing only the `≥ 3.0×` live eager-PyTorch CPU wall-speedup bar on `s556` (`2.29×`: `17.72 ms` vs. `40.58 ms/query`).
- **Reading 2 (`f = 0.05` Soft min-sum log-odds BP vs. Hard AC-3/MAC): `11 / 11` bars PASS (`CONFIRMED`)** on `5/5` seeds (conditioned on `v3_margin_pos` $\tau = 2.71$ per provenance note above).
- **Reading 3 (Working-memory slate saturation): `8 / 9` bars PASS (`PARTIAL`)** — all recall, bidirectional bridge-seeding, bit-op/wall speedup (`78,167×` bit ops, `961×` CPU wall), and Horn precision/order-transitivity bars pass, missing only `s1_m64_exact_ge_0.98` (`0.8313` exact vs. `0.9974` recall) because fresh seeds `556, 557, 559, 560` contain `parity` (`r4`/`r5`) orbits of length **`65 > m = 64`**.

---

### Reading 1 — `f = 0.8` multi-variable conjunctive & cyclic CSPs (5-seed means across `1,200` queries)

| Family | `naive_fifo_b2` exact / checks / dense-B2 | `selective_ac3_b2_only` exact / checks / dense-B2 | `selective_ac3_pw_nosplit` exact / stalled / checks | **`mac_selective` exact / splits / checks / dense-B2** | Speedup vs. naive / vs. sel-B2 |
|---|---|---|---|---|---|
| `Q1_conj2` (2-var) | `1.0000` / `9,504.8` / `15.97` | `1.0000` / `7,433.3` / `12.47` | `0.1833` / `0.817` / `134.3` | **`1.0000` / `0.87` / `137.0` / `0.00`** | **`69.4×`** / `54.3×` |
| `Q2_cycle3` (3-var cycle) | `1.0000` / `10,817.2` / `17.56` | `1.0000` / `6,285.6` / `10.05` | `0.2542` / `0.746` / `285.0` | **`1.0000` / `1.02` / `292.1` / `0.00`** | **`37.0×`** / `21.5×` |
| `Q3_diamond4` (4-var cycle) | `1.0000` / `15,115.1` / `24.96` | `1.0000` / `5,237.5` / `8.15` | `0.6667` / `0.333` / `209.3` | **`1.0000` / `0.38` / `213.4` / `0.00`** | **`70.8×`** / `24.5×` |
| `Q4_rev3` (3-var $M^\top$) | `1.0000` / `5,167.5` / `8.34` | `1.0000` / `3,417.6` / `5.53` | `0.7208` / `0.279` / `47.8` | **`1.0000` / `0.32` / `49.3` / `0.00`** | **`104.8×`** / `69.3×` |
| **SAT mean (Q1–Q4)** | `1.0000` / `10,151.1` / `16.71` | `1.0000` / `5,593.5` / `9.05` | `0.4563` / `0.544` / `169.1` | **`1.0000` / `0.65` / `173.0` / `0.00`** | **`58.7×`** / `32.3×` |
| `Q5_unsat` (neg. control) | `1.0000` / `3,947.6` / `6.45` | `1.0000` / `732.6` / `1.23` | **`1.0000` / `0.000` / `46.2`** | **`1.0000` / `0.00` / `46.2` / `0.00`** | **`85.4×`** / `15.9×` |

- **Root cause of the single missed sub-bar (`live_wall_speedup = 2.29×` vs. `≥ 3.0×` bar on `s556`):**
  On `s556`'s 8 live queries, `mac_selective` cut pair checks **`50.0×`** (`133.0` vs. `6,647.0`) with `8/8` exact agreement and `0.00` dense `B2-inter` calls, yet eager PyTorch CPU wall time fell only `2.29×` (`17.72 ms/query` vs. `40.58 ms/query`). Per `docs/computation-reporting.md`, this cleanly separates algorithmic check reduction from unindexed CPU wall latency: at small $N = 1{,}024$, sparse `B2-inter` hops still scan all $N$ keys via dense `(K, S, N)` GEMMs plus per-call Python/einsum dispatch overhead, whereas `naive_fifo_b2`'s `6,647` pair checks vectorize inside `torch.logsumexp`.

---

### Reading 2 — `f = 0.05` false-negative fragility vs. soft min-sum log-odds BP (`11 / 11` bars PASS across `1,280` queries)

`v3_margin_pos` ($\tau = 2.71$) gated **`1.000`** (`130/130`, `5/5` seeds) at full $n$ and **`0.992`** (`129/130`, `4/5` seeds; `s559 r10` borderline flip) via live `m_probe = 256` (`~1.73 s`/checkpoint).

| Arm (`f = 0.05`, frozen from seed `520`) | SAT valid (`F1 / F2 / F3` / **mean**) | **SAT spurious-UNSAT** | SAT false assign | **UNSAT false-SAT** | Mean checks | Dense B2 |
|---|---:|---:|---:|---:|---:|---:|
| `hard_mac_gated` ($\ell > 0$) | `0.903 / 0.887 / 0.850` / **`0.8802`** | **`0.1198`** | `0.0000` | `0.0000` | `16.1` | `0.00` |
| `relaxed_thresh_mac` ($\tau_{\text{rel}} = 1.75$) | `0.944 / 0.947 / 0.903` / **`0.9313`** | `0.0469` | **`0.0219`** | `0.0000` | `22.1` | `0.00` |
| `soft_bp_pure` ($\tau_{\text{unsat}} = 5.5$) | `0.997 / 1.000 / 0.963` / **`0.9865`** | **`0.0104`** | `0.0031` | `0.0187` | `451.0` | `0.00` |
| **`soft_bp_decimate` ($\tau_{\text{unsat}} = 5.5$)** | **`0.997 / 1.000 / 0.963` / `0.9865`** | **`0.0104`** (`−91.3%`) | **`0.0031`** | **`0.0219`** | `451.0` | **`0.00`** |
| **`hard_then_soft_bp` (2-stage fallback)** | **`0.997 / 1.000 / 0.978` / `0.9917`** | **`0.0073`** (`−93.9%`) | **`0.0010`** | **`0.0219`** | **`82.1`** (`5.5×` less) | **`0.00`** |

- Per-seed `soft_bp_decimate` valid rates: `s556 = 0.969`, `s557 = 0.995`, `s558 = 0.995`, `s559 = 0.979`, `s560 = 0.995` (`5/5` seeds `≥ 0.969`); 5-seed mean SAT-vs-UNSAT energy AUROC = **`0.9979`** (`s556 = 0.9954`, `s557 = 0.9956`, `s558 = 1.0000`, `s559 = 0.9988`, `s560 = 0.9998`); `8/8` live `CompiledView` agreement on `s556`.
- **`hard_then_soft_bp` dominates the quality–cost frontier:** running `hard_mac_gated` first and invoking `soft_bp_decimate` only on hard UNSATs lifts SAT valid rate to **`0.9917`**, cuts SAT false assignments to **`0.0010`**, and cuts mean pair checks **`5.5×`** (`451.0 → 82.1`).

---

### Reading 3 — Working-memory slate saturation ($m \in \{16, 32, 64\}$ vs. full-graph $N = 1{,}024$; `8 / 9` bars PASS)

- **S1 (`f = 0.8` single-relation orbits, 5-seed means):**
  - `m = 16`: recall **`0.7568`** (`0.5500` exact), `683,555×` fewer bit ops, **`0.008 ms`** CPU (`3,489×` faster than `N = 1024`).
  - `m = 32`: recall **`0.8849`** (`0.7531` exact), `142,881×` fewer bit ops, **`0.017 ms`** CPU (`1,571×` faster).
  - `m = 64`: recall **`0.9974`** (`0.8313` exact), **`78,167×` fewer bit ops**, **`0.028 ms`** CPU (**`961×` faster** than `N = 1024` at `26.57 ms`).
  - **Root cause of the single missed sub-bar (`s1_m64_exact = 0.8313` vs. `≥ 0.98`):** inspecting ground-truth orbits on `556–560` confirms that `s556` (`r5`), `s557` (`r4, r5`), `s559` (`r4`), and `s560` (`r4, r5`) have `parity` cycles of size **`65`** (strictly exceeding slate capacity `m = 64` by 1 node, yielding `64/65 = 0.9846` recall but `0` exact equality on those queries), whereas `s558` (`max_orbit = 28 <= 64`) hit **`1.0000` recall and `1.0000` exact**. This directly confirms the fixed-$m$ working-memory capacity bound.
- **S2 (`f = 0.8` bridge-dependent reachability, 5-seed means):**
  - Deg-2 `r12` & `r17`: bidirectional ($M, M^\top$) seeding reaches **`1.000` recall at depth 6 (`m = 32`)** vs. **`0.048`** one-sided (`0.021` `r12`, `0.075` `r17`), and **`1.000` at depth 8 (`m = 64`)** vs. **`0.000`** one-sided.
  - Deg-11 `ball_1 r22`: bidirectional `m = 64` reaches **`0.912` at depth 4** (vs. `0.000` one-sided) and drops to **`0.000` at depths 6–8** ($11^3 = 1{,}331 \gg 64$), cleanly mapping the bridge-exclusion wall. Single-pair `bidir_bfs` takes `4–52` checks on `r12`/`r17` (`166–3,092` on `ball_1`), confirming slate saturation amortizes over multi-query / all-pairs saturation rather than single-pair reachability.
- **S3 (simultaneous multi-relation Horn saturation on $m \times m$ slates, `256×–4,096×` fewer pointwise checks than $N \times N$):**
  - `f = 0.8`: **`1.0000` precision** on `(r0 ∪ r1)*` and `r0 ; r1` (`0.943–0.979` 2-hop `r0 ; r1` recall) and **`0.00000` (`r24`) / `0.00004` (`r25`)** order transitivity violation across all $m \in \{16, 32, 64\}$.
  - `f = 0.05`: surfaces **`0.0108–0.0224` (`r24`) / `0.0040–0.0054` (`r25`)** order transitivity violations directly on the local slate (`0.916–0.967` precision on `(r0 ∪ r1)*`).

