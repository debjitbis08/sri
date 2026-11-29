# Step 3 / Track 1c zero-training pilot: selective AC-3/MAC, soft log-odds BP, and working-memory slate saturation (seed `520`)

2026-11-29. Focused zero-training pilot on top of the confirmed permanent `views3` (`linPoE-mix`, `3.40 MB`) + `B2-inter` core
([disagreement confirmation](memory-interface-v6-disagreement-contract.md), [Track 1a confirmation](memory-interface-v6-track1-contract.md)),
evaluating Track 1c of [architecture and next directions §5](architecture-and-next-directions.md) on the two saved seed-`520`
pilot checkpoints (`views3-f0.8.pt` and `views3-f0.05.pt`). All 5 fresh confirmation seeds **`556–560` remain completely untouched**
during this pilot.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Questions (non-tautological relative to Track 1a)

Track 1a already established point-to-point bidirectional path search (`a → … → b`) and combinator induction. Track 1c tests three
distinct non-search relational reasoning questions that bidirectional path search cannot express or settle:

1. **Part 1 — `f = 0.8` multi-variable conjunctive & cyclic CSP selectivity (AC-3 / MAC):**
   On 2–4 unknown-variable queries simultaneously constrained by sparse (`perm`/`parity`/`cond`/`ball`) and dense degree-512
   (`class`/`order`) relations — including cyclic triangles/diamonds, converse-anchored chains ($M^\top$), and genuine `UNSAT`
   negative controls — does domain-cardinality + degree-cost-ordered AC-3 over `CompiledView` + `B2-inter` ($M, M^\top$) with
   direct pointwise `CompiledView` verification on shrunk $D_x \times D_y$ avoid materializing degree-512 `class`/`order` tables,
   cut pair checks by `~50–100×` vs. FIFO `B2-inter` evaluation, and solve cyclic/multi-solution stalls via MRV splitting (MAC)
   only when $|D_x| > 1$?
2. **Part 2 — `f = 0.05` false-negative fragility vs. soft min-sum log-odds belief propagation:**
   On 51-row checkpoints gated by `v3_margin_pos` at frozen $\tau = 2.71$ (explicit provenance: midpoint calibrated on seed `520`,
   selected after winning R1 on `556–560` in [51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md)), how severe is
   hard AC-3/MAC's **spurious-UNSAT rate** across multi-constraint CSPs? Does damped min-sum log-odds belief propagation over
   compact sparse `B2-inter` candidate pools + pointwise `CompiledView` $\operatorname{softplus}(-\ell)$ potentials rescue
   spurious UNSATs while rejecting genuine UNSAT controls — and how does it compare against the cheaper baseline of simply lowering
   hard MAC's scalar threshold (`relaxed_thresh_mac`, $\ell > -\tau_{\text{rel}}$)?
3. **Part 3 — Working-memory slate saturation ($m \in \{16, 32, 64\}$ parallel Boolean squaring vs. full-graph $N = 1{,}024$ closure):**
   How do slate capacity ($m \in \{16, 32, 64\}$) and slate seeding (one-sided forward BFS vs. bidirectional $M, M^\top$ BFS) trade
   recall, bit-op / CPU wall cost, and multi-relation Horn saturation accuracy against full-graph $N = 1{,}024$ Boolean squaring
   and single-pair semi-naive bidirectional BFS?

---

## 2. Prior work & theoretical complexity

Prior work is surveyed in [prior work §Step 3 / Track 1c](prior-work.md#step-3--track-1c-constraint-propagation-soft-min-sum-bp-and-working-memory-slate-saturation-2026-11-29):
Mackworth (1977) for AC-3; Sabin & Freuder (1994) for MAC; Yannakakis (1981, 1990) for conjunctive-query semijoin reduction;
Dechter (2003), Kschischang et al. (2001), and Cooper & Schiex (2004) for weighted CSPs and min-sum BP; Ren & Leskovec (2020)
and Arakelyan et al. (2021, CQD) for neural complex query answering; Fischer & Meyer (1971) for $O(\log n)$ repeated Boolean
squaring; Bancilhon (1986) for semi-naive BFS closure. Nothing here is claimed as a novel symbolic algorithm.

### Theoretical time & storage complexity (declared per `docs/computation-reporting.md`)

- **Persistent learned state:** unchanged `views3` checkpoint (`3.40 MB` on disk, `float32` parameters; zero extra learned
  parameters for Parts 1–3).
- **One-time compiled operator cache:** $M, M^\top \in \mathbb{R}^{V \times R \times K \times d \times d}$ (`~10.2 MB` `float32`).
- **Part 1 (AC-3 / MAC on $k \in \{2..4\}$ variables, $e$ constraints, $|V| = N = 1{,}024$):**
  - `naive_fifo_b2`: up to $O(e \cdot N \cdot \bar{d}_{\max})$ pair checks (`~5,000–20,000+` when degree-512 `class`/`order`
    constraints run before sparse contraction).
  - `mac_selective`: pops minimum expected cost $\min(|D_x|\bar{d}_r, |D_y|\bar{d}_{r^{-1}}, |D_x||D_y|)$ first; once sparse
    constraints contract $|D_x|, |D_y| \le d_s \ll N$ (`1–11`), dense binary/unary checks run pointwise on `CompiledView` in
    $O(|D_x||D_y|)$ pair checks ($O(V K (|D_x| d^2 + |D_x||D_y| d))$ FLOPs) with zero full-$N$ scans; MRV splits only when
    $\max_x |D_x| > 1$ (temporary workspace $O(k \cdot d_s)$).
- **Part 2 (soft min-sum log-odds BP over `B2-inter` pools):**
  - Sparse `B2-inter` union pools + unary pruning (`unary_prune = 8.0`, `max_pool = 48`): $O(e_s \cdot \bar{d}_{\text{B2}})$
    pool construction + $O(\sum_{(u,v)} |C_u||C_v|)$ pointwise `CompiledView` scoring;
  - Damped min-sum BP (`T_bp = 20`, damping `0.5`, optional $k$-step MRV decimation): $O(k \cdot T_{\text{bp}} \cdot e \cdot |C|_{\max}^2)$
    arithmetic ops in `float64` (`< 1 ms` for $|C| \le 48$), $O(e |C|_{\max}^2)$ temporary potential storage (`< 150 KB`).
- **Part 3 (working-memory slate saturation, $m \in \{16, 32, 64\}$ vs. $N = 1{,}024$):**
  - Slate seeding: $O(m \cdot \bar{d}_{\text{B2}})$ `B2-inter` checks; pointwise population of $R_{\text{bundle}}$ relations:
    $O(R_{\text{bundle}} m^2)$ checks (vs. $O(R_{\text{bundle}} N^2)$ full graph);
  - Parallel Boolean squaring ($k \le \lceil \log_2 m \rceil$ steps): $O(k m^3)$ logical bit ops ($O(k m^2 \lceil m/64 \rceil)$
    64-bit word ops) vs. $O(k N^3)$ full graph — a $(N/m)^3$ (`4,096×–262,144×`) theoretical bit-op reduction, at $O(\log m)$
    parallel depth. Single-pair semi-naive bidirectional BFS costs $O(b^{L/2} \bar{d}_{\text{B2}})$ checks (cheaper for 1 query;
    slate saturation amortizes once $Q \ge Q^*$ all-pairs/Horn queries share the slate).

---

## 3. Provenance & measured computation

- **Command:** `.venv/bin/python -m experiments.memory_interface_v6_track1c_pilot`
- **Runner:** [memory_interface_v6_track1c_pilot.py](file:///home/debjit/code/sri/experiments/memory_interface_v6_track1c_pilot.py) (`sha256` recorded in runtime JSON)
- **Inputs (seed `520` only, SHA-256 verified):**
  - `runs/memory-interface-v6-disagreement-pilot/states/views3-f0.8.pt` (`ba584a4118fd...`),
  - `runs/memory-interface-v6-disagreement-pilot/states/views3-f0.05.pt` (`1268e13be244...`).
- **Reports:**
  - Deterministic scientific JSON: `reports/memory-interface-v6-track1c-pilot.json.gz` (uncompressed SHA-256: `397b7b795337...`),
  - Separate runtime JSON: `reports/memory-interface-v6-track1c-pilot-runtime.json`.
- **Environment & whole-run cost:** CPU only (`torch.set_num_threads(1)`, `peak_cuda_bytes: null`), **`82.5 s` wall**,
  **`85.7 s` process CPU**, peak RSS **`6,259 MiB`** (dominated by dense precomputed evaluation caches). Phase breakdown:
  `load_f0.8 = 22.5 s`, `load_f0.05 = 25.3 s`, `part1 = 4.4 s`, `part2 = 5.3 s`, `part3 = 24.2 s`.
- **Sanity checks:** `0` `B2-inter` forward/converse misses on both checkpoints; pointwise `CompiledView` matches precomputed
  `l_lpm` to `< 1e-5`; live `CompiledView` execution matches precomputed solver **`8/8`** on Part 1 and **`8/8`** on Part 2.

---

## 4. Results (seed `520`)

### Part 1 — `f = 0.8` multi-variable conjunctive & cyclic CSPs (`48` queries/family = `240` queries)

| Family | `naive_fifo_b2` exact / checks / dense-B2 | `selective_ac3_b2_only` exact / checks / dense-B2 | `selective_ac3_pw_nosplit` exact / stalled / checks | **`mac_selective` exact / splits / checks / dense-B2** | Speedup vs. naive / vs. sel-B2 |
|---|---|---|---|---|---|
| `Q1_conj2` (2-var) | `1.000` / `8,311.0` / `13.92` | `1.000` / `6,905.1` / `11.42` | `0.208` / `0.792` / `121.5` | **`1.000` / `0.83` / `123.8` / `0.00`** | **`67.1×`** / `55.8×` |
| `Q2_cycle3` (3-var cycle) | `1.000` / `12,464.9` / `20.00` | `1.000` / `6,751.0` / `10.79` | `0.250` / `0.750` / `290.7` | **`1.000` / `1.17` / `298.7` / `0.00`** | **`41.7×`** / `22.6×` |
| `Q3_diamond4` (4-var cycle) | `1.000` / `16,493.9` / `26.52` | `1.000` / `5,574.9` / `8.48` | `0.708` / `0.292` / `209.1` | **`1.000` / `0.31` / `211.9` / `0.00`** | **`77.8×`** / `26.3×` |
| `Q4_rev3` (3-var $M^\top$) | `1.000` / `5,337.0` / `7.88` | `1.000` / `3,397.1` / `5.23` | `0.646` / `0.354` / `42.5` | **`1.000` / `0.38` / `44.1` / `0.00`** | **`121.1×`** / `77.1×` |
| **SAT mean (Q1–Q4)** | `1.000` / `10,651.7` / `17.08` | `1.000` / `5,657.1` / `8.98` | `0.453` / `0.547` / `166.0` | **`1.000` / `0.67` / `169.6` / `0.00`** | **`62.8×`** / `33.4×` |
| `Q5_unsat` (neg. control) | `1.000` / `4,290.2` / `6.31` | `1.000` / `521.5` / `0.83` | **`1.000` / `0.000` / `45.2`** | **`1.000` / `0.00` / `45.2` / `0.00`** | **`94.9×`** / `11.5×` |

- **Live `CompiledView` CPU timing (8 mixed SAT queries, 1 warmup + 5 repeats, 1 thread):** `mac_selective` **`22.62 ms/query`** vs.
  `naive_fifo_b2` **`95.83 ms/query`** (**`4.2×` real CPU wall speedup**, `8/8` exact agreement, `0.00` dense `B2-inter` calls).
- **Ablation insight:** Ordering alone (`selective_ac3_b2_only`) saves `1.9×` on SAT (`8.2×` on UNSAT), because `B2-inter` on
  dense `class`/`order` still scans ~512 targets per source; combining selectivity ordering with **direct pointwise `CompiledView`
  verification on shrunk $D_x \times D_y$** eliminates **100%** of dense `B2-inter` table materializations (`17.08 → 0.00`) and
  delivers the full **`62.8×`** (`41.7×–121.1×`) check reduction. Pure AC-3 stalls on `54.7%` of SAT queries (and proves `100%` of
  UNSAT in `45.2` checks without branching); MAC resolves `100%` of stalls with `0.67` mean splits (`0.000` false-SAT).

---

### Part 2 — `f = 0.05` false-negative fragility vs. soft min-sum log-odds BP (`64` queries/family = `256` queries)

`v3_margin_pos` ($\tau = 2.71$) gated `26/26` relations (`1.000` acc; all 12 learnable relations accepted).

| Solver (`f = 0.05`) | SAT valid (`F1 / F2 / F3` / **mean**) | **SAT spurious-UNSAT** | SAT false assign | **UNSAT false-SAT** | Mean checks | Dense B2 |
|---|---:|---:|---:|---:|---:|---:|
| `hard_mac_gated` ($\ell > 0$) | `0.859 / 0.781 / 0.703` / **`0.781`** | **`0.219`** | `0.000` | `0.000` | `15.2` | `0.00` |
| `relaxed_thresh_mac` ($\tau_{\text{rel}} = 0.75$) | **`0.875`** | `0.120` | `0.005` | `0.000` | `16.6` | `0.00` |
| `relaxed_thresh_mac` ($\tau_{\text{rel}} = 1.25$) | **`0.901`** | `0.083` | `0.016` | `0.000` | `18.7` | `0.00` |
| `relaxed_thresh_mac` ($\tau_{\text{rel}} = 1.75$, *peak*) | **`0.906`** | `0.068` | **`0.026`** | `0.000` | `22.2` | `0.00` |
| `relaxed_thresh_mac` ($\tau_{\text{rel}} = 2.25$) | `0.859` *(degrades)* | `0.062` | **`0.078`** | `0.000` | `25.6` | `0.00` |
| `soft_bp_decimate` ($\tau_{\text{unsat}} = 4.5$) | `1.000 / 0.984 / 0.953` / **`0.979`** | **`0.021`** | **`0.000`** | **`0.000`** | `428.3` | `0.00` |
| **`soft_bp_decimate` ($\tau_{\text{unsat}} = 5.5$)** | **`1.000 / 0.984 / 0.969` / `0.984`** | **`0.016`** | **`0.000`** | **`0.000`** | `428.3` | **`0.00`** |
| `soft_bp_decimate` ($\tau_{\text{unsat}} = 7.0$) | `0.990` | `0.010` | `0.000` | `0.016` | `428.3` | `0.00` |

- **SAT-vs-UNSAT energy separation ($\tau$-free):** `soft_bp` AUROC = **`0.9992`** (`pure = decimate = 0.9992`; SAT energy quantiles
  `q50 = 0.31, q90 = 1.62, q95 = 3.71, q99 = 5.68` vs. UNSAT `q01 = 6.78, q05 = 9.27, q50 = 19.65`).
- **Pilot lesson P2 (why soft log-odds beats scalar threshold relaxation):** Lowering hard MAC's scalar threshold peaks at
  `0.906` ($\tau_{\text{rel}} = 1.75$) and then **collapses to `0.859`** at $\tau_{\text{rel}} = 2.25$ as false assignments climb
  to `7.8%` (unweighted hard AC-3 cannot distinguish a `-1.8` FP from a `+5.0` TP). Soft min-sum log-odds BP weights every edge
  by $\operatorname{softplus}(-\ell)$, lifting valid recovery to **`0.984`** (`+0.203` vs. `hard_mac_gated`, `+0.078` vs. peak
  `relaxed_thresh_mac`), cutting spurious-UNSAT **`13.7×` (`0.219 → 0.016`, `92.9%` reduction)** with **`0.000` false assignments**
  and **`0.000` UNSAT false-SAT** at frozen $\tau_{\text{unsat}} = 5.5$.
- **Pilot lesson P2b (2-stage efficiency fallback):** Because `hard_mac_gated` has `0.000` false assignments at `15.2` checks on the
  `78.1%` of queries it solves directly, the confirmation contract will also evaluate **`hard_then_soft_bp`** (run `hard_mac_gated`
  first, invoke `soft_bp_decimate` only on hard UNSATs — projected `~109` mean checks at identical `0.984` accuracy).

---

### Part 3 — Working-memory slate saturation ($m \in \{16, 32, 64\}$ parallel Boolean squaring vs. full-graph $N = 1{,}024$)

1. **S1 (`f = 0.8` single-relation orbits, `r ∈ {0,2,3,4,5,8,9}`, mean orbit size `~22`, max depth `32`):**
   - `m = 16`: recall **`0.741`**, exact orbit **`0.391`**, `544,679×` fewer logical bit ops, **`0.008 ms`** CPU (`3,632×` faster than `N = 1024`).
   - `m = 32`: recall **`0.944`**, exact orbit **`0.766`**, `97,908×` fewer logical bit ops, **`0.017 ms`** CPU (`1,656×` faster).
   - `m = 64`: recall **`1.000`**, exact orbit **`1.000`**, **`48,960×` fewer bit ops**, **`0.027 ms`** CPU (**`1,015×` faster** than `N = 1024` at `27.4 ms`).
2. **S2 (`f = 0.8` bridge-dependent reachability on expanding deg-2 `r12, r17` and deg-11 `ball_1 r22`):**
   - **Bidirectional ($M, M^\top$) vs. one-sided slate seeding is decisive:** on deg-2 `r12`/`r17` at **depth 6**, one-sided `m = 32`
     gets **`0.000–0.021`** recall while **bidirectional `m = 32` hits `1.000`**; at **depth 8**, one-sided `m = 64` gets **`0.000`**
     while **bidirectional `m = 64` hits `1.000`**!
   - **Measured bridge-exclusion boundary:** on deg-11 `ball_1 r22`, bidirectional `m = 64` reaches **`0.917` at depth 4** (vs. `0.000`
     one-sided), then drops to **`0.000` at depths 6–8** ($11^3 = 1{,}331 \gg 64$), directly measuring the finite-slate capacity wall.
   - **Honest baseline comparison (single-pair `bidir_bfs`):** single-pair `bidir_bfs` takes `4–52` `B2-inter` checks on `r12`/`r17`
     (and `165–2,921` on `ball_1`), so $m \times m$ slate saturation (`m^2 = 256–4,096` pointwise checks) is **not** cheaper for a single
     pair query — its advantage is $O(\log m)$ parallel all-pairs closure / simultaneous Horn checking across the active $m$-entity slate.
3. **S3 (simultaneous multi-relation Horn saturation on $m$-entity slates):**
   - `f = 0.8`: **`1.000` precision** on both `(r0 ∪ r1)*` and `r0 ; r1` (`0.915–0.973` slate recall for 2-hop `r0 ; r1`), **`0.0000`
     order transitivity violation** on `r24`, at **`256×–4,096×`** fewer pointwise checks than full $N \times N$.
   - `f = 0.05`: surfaces nonzero order transitivity violations (`0.0011–0.0086`) directly on the slate (`0.901–0.956` precision on `(r0 ∪ r1)*`).
   - **Pilot lesson P3 (algebraic correction):** inspecting ground-truth `r20`/`r21` (`class`) showed `refl = 0.500, sym = 0.500,
     trans_viol = 0.5000, uniq_rows = 2` — `v6`'s `class` relations are cross-feature mappings, **not** transitive equivalences,
     whereas `r24`/`r25` (`order`) are exact strict total orders (`trans_viol = 0.0000`). The confirmation contract therefore tracks
     transitivity on `r24` and `r25` (both true orders) and drops the invalid `class` transitivity check.

---

## 5. Frozen settings carried to the confirmation contract (`556–560`)

All Track 1c solver hyperparameters are frozen strictly from seed `520` before reading seeds `556–560`:
- `TAU_V3_MARGIN_POS = 2.71` *(with explicit provenance note from `f05-margin-followup.md`)*, `M_PROBE = 256`;
- `TAU_UNSAT = 5.5` (soft BP SAT/UNSAT energy threshold), `UNARY_PRUNE = 8.0`, `MAX_POOL = 48`, `BP_ITERS = 20`, `DAMPING = 0.5`;
- `TAU_REL_BASELINE = 1.75` (peak seed-`520` threshold for cheaper `relaxed_thresh_mac` baseline);
- `SLATE_SIZES = (16, 32, 64)`.
