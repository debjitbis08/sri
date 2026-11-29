# Step 3 / Track 1 zero-training pilot on `views3` + `B2-inter` (seed `520`)

2026-11-29. First Step 3 study on top of the confirmed permanent `views3` (`linPoE-mix`, `3.40 MB`) + `B2-inter` core
([disagreement confirmation](memory-interface-v6-disagreement-contract.md),
[memory-interface checkpoint](memory-interface-checkpoint.md)), following Track 1 of
[architecture and next directions §5](architecture-and-next-directions.md#5-practical-sequence-once-interface-contract-finishes)
and §2.1's relational combinator toolkit. Runs **zero new training** on the two saved seed-`520` pilot checkpoints
(`views3-f0.05.pt` and `views3-f0.8.pt`), keeping all 5 fresh confirmation seeds **`556–560` completely untouched** for
the [Track 1 confirmation contract](memory-interface-v6-track1-contract.md).

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**,
**[familiar]**, **[hypothesis]**.

---

## 1. Scope & questions

On the saved seed-`520` `views3` + `B2-inter` checkpoints ($n = 1{,}024$, $R = 26$, $d = 64$, $K = 4$, $V = 3$), we
prototype and measure three linked Track 1 components:

1. **Part A — Relation-level epistemic reliability gating (Step 3 safety prerequisite):**
   In the disagreement confirmation, per-row candidate IoU ($\tau = 0.35$) cut mixed 51-row chain FPs `94.0%` but lost
   multi-hop `perm` retention (`47.2%`) through hop compounding. Does aggregating `views3`'s zero-label
   **verified-prediction IoU between the top-2 active views** ($\overline{\operatorname{IoU}}_{\text{top2}}(r) \ge
   0.45 \lor w_{\text{nl}}(r) \ge 0.75$) at the **relation level** separate all 12 learned vs. 14 unlearned relations
   at `f = 0.05`, resolve Reading 3 (`≥ 70%` FP reduction AND `≥ 85%` `perm` retention), keep `0%` false abstention at
   `f = 0.8`, and beat cheaper single-head baselines (`margin_min`, `margin_pos`)?
2. **Part B — Goal-directed bidirectional meet-in-the-middle search (`a → … → b`):**
   Using `CompiledView` + exact `B2-inter` forward ($M$) and zero-shot converse ($M^\top$) hops, compare
   `forward_bfs`, `bidir_alt`, Pohl's smaller-frontier `bidir_pohl`, degree-cost-ordered search on mixed sparse+dense
   banks, and ground-truth oracle search across:
   - **B1** (`f = 0.8`, wide sparse bank `rels 0..19`, 40 ops, depths 2–3),
   - **B2** (`f = 0.8`, narrow `perm` maps `rels 0..3`, 8 ops, depths 2–5),
   - **B3** (`f = 0.8`, all 26 rels / 52 ops including degree-512 `class`/`order`),
   - **B4** (`f = 0.05`, `conflict-search-v1` regression test: `perm` targets searched over all 40 sparse ops — ungated
     vs. per-row IoU vs. relation-level gated),
   - **B5** (`f = 0.8`, unreachable-pair negative control), plus a warmed-up live `CompiledView` + `B2-inter` timing
     benchmark.
3. **Part C — Few-example combinator program induction over $\{\text{id}, \cdot^{-1}, ;, \cup, \cap, \setminus, (\cdot)^*\}$:**
   Given $m$ examples of an unseen composite relation $H$ across 7 classes (`comp2`, `comp3`, `inter`, `union`, `diff`,
   `closure`, and unrepresentable negative controls `unrep`), compare **meet-in-the-middle + algebraic subset/superset
   + observational-equivalence synthesis (`mitm_oe`)** against `naive_enum`, `single_primitive`, and ground-truth
   `oracle_mitm_oe` under both:
   - the `v6` **told-row interface** ($m \in \{1, 2, 3, 5, 10\}$ rows `(a_i, H(a_i))`), and
   - the open-world **positive-only pair MDL interface** ($m \in \{2, 3, 5, 10\}$ pairs `(a_i, b_i)` scored by exact
     size-principle cost $\sum_i \log_2 |P(a_i)| + 0.5 \operatorname{size}(P)$).

---

## 2. Prior work & theoretical complexity

Prior work is recorded in [prior work §Step 3 / Track 1](prior-work.md#step-3--track-1-bidirectional-search-combinator-induction-and-relation-level-gating-2026-11-29):
Pohl (1971) and Kaindl & Kainz (1997) for cardinality-aware bidirectional search; Udupa et al. (2013), Albarghouthi
et al. (2013), and Lee (2021) for bottom-up observational-equivalence and bidirectional synthesis; Lao & Cohen (2010),
Galárraga et al. (2013, AMIE), Meilicke et al. (2019, AnyBURL), and Cropper & Morel (2021, Popper) for relational rule
mining under incomplete evidence; Geifman & El-Yaniv (2017) for selective prediction. Nothing here is claimed as a
novel symbolic algorithm; this pilot tests their integration directly over learned neural `views3` + `B2-inter`
operators and surfaces neural-noise failure modes before freezing the confirmation contract.

### Theoretical time & storage complexity (declared per `docs/computation-reporting.md`)

- **Persistent learned state:** unchanged `views3` checkpoint (`3.40 MB` on disk, `float32` parameters; zero extra
  learned parameters for Parts A, B, or C).
- **One-time compilation (`compile_M` + transpose):** $O(V R K H d^2)$ (`~6–10 ms` CPU); materialized $M, M^\top$
  storage $2 V R K d^2 \times 4\text{ B} \approx 10.2\text{ MB}$ (`float32`). Pilot evaluation also caches $(R, N, N)$
  boolean adjacencies (`~3.4 MB` per direction) for bulk sweep parity, verified against live `CompiledView` + `B2-inter`
  execution.
- **Part A (relation reliability probe):** for $m_{\text{probe}}$ unlabelled probe sources, $O(V R m_{\text{probe}} K
  d (d + n))$ dense scan (or $O(m_{\text{probe}} |C|)$ verification when indexed) with $O(R)$ persistent trust bits.
- **Part B (bidirectional search over $|\mathcal{O}|$ directed ops, branching $b_+, b_-$, depth $L$):**
  - Forward BFS: $O(b_+^L)$ node expansions and frontier memory, $O(|\mathcal{O}| b_+^{L-1} \overline{|C|})$ `B2-inter`
    pair checks.
  - Pohl bidirectional BFS: $O(b_+^{\lceil L/2 \rceil} + b_-^{\lfloor L/2 \rfloor})$ expansions and frontier memory
    ($O(b^{L/2})$ when $b_+ \approx b_- \approx b$), with exact `B2-inter` verification per expanded `(u, op)`.
- **Part C (combinator induction on $m$ examples, $A$ active atoms, $A_s$ sparse directed atoms):**
  - Naive enumeration (Boolean + 2-hop only): $O(A^2 m n + A_s^2 m \bar{d} n)$; cannot reach 3-hop ($O(A_s^3)$).
  - `mitm_oe`: $O(A m n)$ atom evaluation + OE hashing; Boolean ops restricted to compatible subsets/supersets/disjoints
    ($k_{\text{sup}}, k_{\text{sub}}, k_{\text{disj}} \ll A$); 2-hop MITM intersects forward $F_1(a_1)$ with inverted
    backward $B_1(b_1)$ in $O(A_s \bar{d})$ anchor lookups; 3-hop MITM intersects $F_2(a_1)$ with $B_1(b_1)$ in
    $O(A_s^2 \bar{d}^2)$ anchor lookups, then evaluates only surviving candidates on all $m$ rows.
  - Induced macro storage: $O(1)$ AST tuple (`< 128 B` per macro-relation).

---

## 3. Provenance & measured computation

- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track1_pilot`
- **Runner:** `experiments/memory_interface_v6_track1_pilot.py` (`sha256: a4d789acf372...`)
- **Inputs (verified SHA-256):**
  - `runs/memory-interface-v6-disagreement-pilot/states/views3-f0.05.pt` (`3.48 MB`, `1268e13be244...`), plus
    `base-f0.05.pt` (`e01bdfba444a...`) for Reading-3 FP baseline;
  - `runs/memory-interface-v6-disagreement-pilot/states/views3-f0.8.pt` (`3.48 MB`, `ba584a4118fd...`).
- **Reports:**
  - Scientific JSON (deterministic): `reports/memory-interface-v6-track1-pilot.json.gz` (uncompressed SHA-256:
    `adebb8ec7a39db23806ccf9b8da3dd74de0513782f202870aab1dd407028b837`);
  - Runtime JSON (separate): `reports/memory-interface-v6-track1-pilot-runtime.json`.
- **Environment & whole-run cost:** Python `3.12`, PyTorch `2.14.1+cpu`, 1 thread, CPU only (`peak_cuda_bytes: null`).
  - Total wall: **`128.30 s`**, process CPU: **`130.10 s`**, peak RSS: **`5,976 MiB`** (dominated by dense full-matrix
    `float64` caches for bulk evaluation).
  - Phase wall breakdown: `load_f0.05 = 24.26 s`, `load_f0.8 = 22.04 s`, `part_a = 8.07 s`, `part_b = 5.47 s`,
    `part_c = 67.68 s`.
- **Sanity checks (fixed by construction):** `0` `B2-inter` forward misses and `0` `B2-inter` converse (`Mᵀ`) misses on
  both `f = 0.05` and `f = 0.8`; `0` transpose prediction mismatches (`max_logit_diff = 6.1e-5` / `2.1e-4` float32 GEMM
  reassociation). Live `CompiledView` + `B2-inter` depth-4 bidirectional search matched ground truth on `8/8` queries
  at **`31.97 ms/query`** median (`[31.51, 34.49]` ms across 1 warmup + 5 repeats, `101.0` mean pair checks, 1 CPU
  thread).

---

## 4. Results

### Part A — Relation-level epistemic reliability gating (`f = 0.05` and `f = 0.8`)

**Per-relation separation of 12 learned (`perm, class, ball, order`) vs. 14 unlearned (`parity, cond`) relations at `f = 0.05`:**

| Zero-label relation signal | AUROC | min learned | max unlearned | separation gap | 26-rel accuracy (`f=0.05` / `f=0.8` acc) |
|---|---:|---:|---:|---:|---|
| **`p_iou_top2` (+ `w_nl ≥ 0.75`, $\tau = 0.45$)** | **`1.000`** | **`0.517`** | **`0.409`** | **`+0.108`** | **`26/26 (100%)`** (`12/12, 14/14`) / `26/26` |
| `p_iou_lin` (+ `w_nl ≥ 0.50`, $\tau = 0.45$) | `1.000` | `0.517` | `0.409` | `+0.108` | `25/26 (96.2%)` (`r18` has `w_nl = 0.500`) / `26/26` |
| `c_iou_lin` (+ `w_nl ≥ 0.50`, $\tau = 0.35$) | `1.000` | `0.333` | `0.321` | `+0.011` | `24/26 (92.3%)` (`r17` dips to `0.333`) / `26/26` |
| `-u_max_lin` (+ `w_nl ≥ 0.50`, $\tau = 0.55$) | `0.976` | `-0.702` | `-0.621` | `-0.080` | `23/26 (88.5%)` / `26/26` |
| `single_head_margin_min` *(cheaper baseline)* | `0.792` | `0.083` | `2.016` | `-1.932` | fails (`order` near boundary) |
| **`single_head_margin_pos`** *(cheaper baseline)* | **`1.000`** | **`2.847`** | **`2.577`** | **`+0.270`** | **unthresholded; mandatory confirmation baseline** |
| `p_iou_top2` at `m_probe = 64` | `1.000` | `0.469` | `0.453` | `+0.017` | `25/26` agreement (`max_abs_diff = 0.080`) |

**Reading-3 multi-hop chain comparison (seed `520`):**

| Gate | 51-row mixed FP/row (map / set) | Mixed FP reduction (vs. `base`) | 51-row pure-`perm` (map d4 ex / set d2 F1) | Pure-`perm` retention | 819-row false abstain |
|---|---:|---:|---:|---:|---:|
| `base` ungated | `7.556 / 32.833` | — | — | — | — |
| `views3` ungated | `7.985 / 35.905` | — | `0.796 / 0.856` | `100.0%` | `0.0000` |
| `views3` per-row `c_iou` ($\tau = 0.35$) | `0.102 / 0.653` | `98.3%` | `0.367 / 0.286` | `39.7%` *(fail)* | `0.0000` |
| **`views3` rel-level `p_iou_top2` (full & `p64`)** | **`0.000 / 0.000`** | **`100.0%`** | **`0.796 / 0.856`** | **`100.0%`** | **`0.0000`** |

**Key findings for Part A:**
1. Replacing raw `B2` candidate IoU (`c_iou`, slack-inflated gap `+0.011`) with **verified-prediction IoU (`p_iou_top2`)**
   widens the learned/unlearned gap **`9.6×`** to `+0.108` and solves Reading 3 cleanly (`100.0%` FP reduction AND
   `100.0%` multi-hop `perm` retention, `0.0000` 819-row false abstention).
2. **Pilot lesson A1 (cheaper single-head baseline):** `single_head_margin_pos` (mean logit on predicted positives)
   surprisingly also hit `1.000` AUROC (`+0.270` gap) on seed `520`. Because logit scale can vary across seeds while
   `p_iou_top2` is bounded in `[0, 1]`, the confirmation contract (`556–560`) must compare both directly.
3. **Pilot lesson A2 (probe sample size):** `m_probe = 64` has sampling error up to `0.080` (1 borderline flip on `r11`
   at `0.453`), so the confirmation contract should test `m_probe = 256` alongside full $n = 1{,}024$.

---

### Part B — Goal-directed bidirectional meet-in-the-middle search

**B1 (`f = 0.8`, wide sparse bank `rels 0..19`, 40 directed ops, 64 queries/depth):**
- Depth 2: `1.000` valid / `0.000` false proof for all arms; `forward_bfs` `911.8` pair checks (`461.9` frontier) vs.
  `bidir_pohl` **`72.6` pair checks (`12.6×` fewer)**, `69.6` frontier (`6.6×` smaller).
- Depth 3: `1.000` valid / `0.000` false proof; `forward_bfs` `4,156.0` pair checks (`918.5` frontier) vs. `bidir_pohl`
  **`135.0` pair checks (`30.8×` fewer)**, `109.3` frontier (`8.4×` smaller).

**B2 (`f = 0.8`, narrow `perm`-map bank `rels 0..3`, 8 directed ops, 64 queries/depth):**

| Depth | `forward_bfs` valid / checks / frontier | `bidir_alt` valid / checks / frontier | **`bidir_pohl` valid / checks / frontier** | Check speedup (`fwd / pohl`) |
|---:|---|---|---|---:|
| 2 | `1.000` / `42.3` / `29.3` | `1.000` / `12.4` / `11.4` | **`1.000` / `12.4` / `11.4`** | **`3.4×`** |
| 3 | `1.000` / `266.1` / `127.6` | `1.000` / `45.7` / `32.3` | **`1.000` / `45.7` / `32.3`** | **`5.8×`** |
| 4 | `1.000` / `954.7` / `232.1` | `1.000` / `90.8` / `62.7` | **`1.000` / `90.4` / `62.3`** | **`10.6×`** |
| 5 | `1.000` / `2,554.7` / `235.3` | `1.000` / `154.0` / `100.3` | **`1.000` / `152.4` / `100.1`** | **`16.8×`** |

`bidir_pohl` matched `oracle_pohl` identically at every depth (`0.000` false proofs). On **B5 (unreachable control,
budget 3 on distance-5 pairs)**, both arms returned `0.000` false proofs, with `bidir_pohl` using **`6.4×` fewer checks**
(`75.8` vs. `482.0`) and `4.1×` smaller frontier (`56.2` vs. `231.8`).

**B3 (`f = 0.8`, mixed sparse + dense bank, all 26 rels / 52 ops, 32 queries):**
- `uniform_bidir_pohl_all26`: took degree-512 `class`/`order` shortcuts on `91%` of queries (`len = 1.00`, `1,054.6`
  checks, `555.5` frontier).
- `cost_ordered_bidir_all26`: found **`100%` sparse specific paths (`uses_dense_rel_rate = 0.00`, `len = 1.97`)**,
  but node-popped Dijkstra eagerly expanded all 52 ops of the root before meeting (`805.7` expansions, `2,251.3` checks,
  `1,384.8` frontier).
- **Pilot lesson B1:** Replace node-popped Dijkstra with **op-lazy cost-ordered bidirectional search** (pushing
  `(cost, depth, side, u, op_idx)` one operator at a time in increasing degree-cost order) so degree-512 ops are never
  queried when a cheaper sparse path exists.

**B4 (`f = 0.05` 51-row search safety — `conflict-search-v1` regression test, 64 queries/depth over all 40 sparse ops):**

| Depth | Arm | Found | **Valid proof** | **False proof** | Mean len | Pair checks | Frontier |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | `ungated_bidir_pohl` | `1.000` | `0.234` | **`0.766`** | `1.91` | `793.6` | `168.8` |
| 2 | `per_row_iou_bidir_pohl` | `0.688` | `0.328` | **`0.359`** | `1.98` | `1,160.4` | `44.3` |
| 2 | **`rel_gated_bidir_pohl`** | `0.891` | **`0.891`** | **`0.000`** | `2.00` | **`55.9`** | **`23.8`** |
| 3 | `ungated_bidir_pohl` | `1.000` | `0.078` | **`0.922`** | `1.92` | `831.7` | `175.4` |
| 3 | `per_row_iou_bidir_pohl` | `1.000` | `0.156` | **`0.844`** | `2.53` | `1,760.9` | `61.2` |
| 3 | **`rel_gated_bidir_pohl`** | `0.984` | **`0.859`** | **`0.125`** | `3.00` | **`210.3`** | **`68.8`** |
| 3 | `rel_gated_forward_bfs` | `0.984` | `0.875` | `0.109` | `3.00` | `3,078.5` | `436.4` |
| 4 | `ungated_bidir_pohl` | `1.000` | `0.047` | **`0.953`** | `1.89` | `813.5` | `171.7` |
| 4 | `per_row_iou_bidir_pohl` | `1.000` | `0.156` | **`0.844`** | `2.58` | `2,133.3` | `70.8` |
| 4 | **`rel_gated_bidir_pohl`** | `1.000` | **`0.547`** | **`0.453`** | `3.58` | **`505.6`** | **`163.9`** |

- **Pilot lesson B2 (noisy-BFS shortcut bias):** Relation-level gating eliminates `conflict-search-v1`'s `76.6–95.3%`
  unlearned-edge collapse (`0.0%` false proofs at d2, `12.5%` at d3, and `14.6×` fewer checks than `rel_gated_forward_bfs`).
  At depth 4, however, rare false-positive edges inside imperfect 51-row `perm` relations (`r17` F1 `0.893`, `r2` F1
  `0.914`) create spurious 3-hop shortcuts (`mean_len = 3.58 < 4.0`, raising false proofs to `45.3%`). The confirmation
  contract should add a **relation-gated + edge-margin-ordered** arm (`-log σ(logit)` edge cost) to test whether
  preferring high-confidence edges suppresses those depth-4 `perm` shortcuts.

---

### Part C — Few-example combinator program induction

**`f = 0.8` told-row interface (42 unseen composite targets across 7 classes; 256 held-out test rows/target):**

| Method | $m=1$ F1 (`unrep` FA) | $m=2$ F1 (`unrep` FA) | $m=3$ F1 (`unrep` FA) | $m=5$ F1 (`unrep` FA) | $m=10$ F1 (`unrep` FA) | $m=5$ cands (`ms/target`) |
|---|---:|---:|---:|---:|---:|---:|
| **`mitm_oe` (`views3`)** | `0.775` (`0.500`) | **`1.000`** (`0.000`) | **`1.000`** (`0.000`) | **`1.000`** (`0.000`) | **`1.000`** (`0.000`) | **`95.5`** (`5.36 ms`) |
| `oracle_mitm_oe` *(GT)* | `0.775` (`0.500`) | `1.000` (`0.000`) | `1.000` (`0.000`) | `1.000` (`0.000`) | `1.000` (`0.000`) | `95.5` (`7.08 ms`) |
| `naive_enum` *(no MITM/3-hop)* | `0.747` (`0.167`) | `0.833` (`0.000`) | `0.833` (`0.000`) | `0.833` (`0.000`) | `0.833` (`0.000`) | `7,532.7` (`202.1 ms`) |
| `single_primitive` | `0.027` (`0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `66.0` (`2.77 ms`) |

- At **$m \ge 2$ told rows**, `mitm_oe` on `views3` recovers **`1.000` held-out F1 (`0.995–0.998` exact)** across **all
  6 combinator classes** (`comp2`, `comp3`, `inter`, `union`, `diff`, `closure`) with **`0.000` false accepts on
  unrepresentable targets**, matching `oracle_mitm_oe` identically while scoring **`78.9×` fewer candidates (`37.7×`
  faster)** than `naive_enum` (which misses `comp3` completely).
- The `m = 1` gap (`0.775` F1, `0.500` `unrep` FA) is identical to `oracle_mitm_oe`, proving it is a **mathematical
  identifiability limit at 1 example**, not a `views3` error.

**`f = 0.8` open-world positive-only pair MDL interface (`comp2`, `comp3`, sparse `inter`, `unrep`):**
- `mitm_mdl` (`views3`): $m = 2 \to 0.668$ F1 (`unrep` FA `0.500`); **$m = 3 \to 0.958$ F1 (`0.000` `unrep` FA)**;
  **$m = 5, 10 \to 1.000$ F1 (`1.000` exact, `0.000` `unrep` FA)**, matching `oracle_mdl` identically at $m \ge 3$.

**`f = 0.05` (51-row regime, 40 targets built from the 12 learned relations; noise-tolerant mode):**
- **Relation-level gating** cuts scored candidates `~3.2×` (`51.9` vs. `166.5` at $m = 5$), halves `m = 1` `unrep` FA
  (`0.167` vs. `0.333`), and lifts `m = 1` `comp3` F1 (`0.46` vs. `0.16`).
- On `f05_rel_gated_ntol`, told-row `mitm_oe` peaks at $m = 2$ (`0.838` macro F1: `comp2 0.92`, `comp3 0.90`, `inter
  0.94`, `union 0.97`, `diff 0.94`, `closure 0.35`; `unrep` FA `0.000`) and positive-only MDL peaks at $m = 2, 3$
  (`0.938` macro F1: `comp2 0.92`, `comp3 0.90`, `inter 0.99`; `unrep` FA `0.000`).
- **Pilot lesson C1 (why `f = 0.05` degraded slightly at $m = 5, 10$):**
  1. In `told_row` noise-tolerant mode, exact-row inclusion (`~(target & ~rows).any()`) breaks on dense noisy `order`
     relations (`512` bits/row, `99.1%` F1, `0%` exact row match), pruning `ord0 ∩ ord1` and `ord0 \ ord1` as $m$ grows;
  2. In `pos_pair` MDL mode, requiring `100%` hard pair coverage rejected true noisy `perm` compositions once $m = 10$
     hit a single imperfect row ($0.95^{10} \approx 0.60$).
  **Fix for confirmation contract:** use **bit-level recall/precision algebraic filters** (`>= 0.90` recall for
  supersets, `>= 0.90` precision for subsets, `<= 0.10` overlap for disjoints) and **soft pair coverage** ($\ge \lceil
  0.8 m \rceil$ covered pairs) in `noise_tol` mode.
- **Pilot lesson C2 (unbounded `R*` closure under imperfect 51-row hops):**
  `closure` (`R*`) dropped to `0.24–0.35` F1 at `f = 0.05` (while `oracle_mitm_oe` hit `1.00`) because iterating a
  `~91–94%`-F1 permutation map to fixed point breaks or merges cycles — directly confirming the open `f = 0.05` caveat
  flagged in Step 2 ([checkpoint diagnostics Block D](memory-interface-v6-checkpoint-diagnostics.md#block-d--monotone-fixed-point-closure-r-f--08)).
  The confirmation contract therefore reports **non-closure combinators (`comp2, comp3, inter, union, diff`)** and
  **unbounded `closure (R*)`** separately at `f = 0.05`.
