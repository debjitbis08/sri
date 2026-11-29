# Step 3 / Track 1 confirmation contract: relation-level gating, bidirectional search, and combinator induction on `views3` + `B2-inter` (frozen; results below)

2026-11-29 (revised and frozen 2026-11-29 after external review). Follows the
[Track 1 zero-training pilot](memory-interface-v6-track1-pilot.md) (seed `520`) on top of the confirmed permanent
`views3` (`linPoE-mix`, `3.40 MB`) + `B2-inter` core
([disagreement confirmation](memory-interface-v6-disagreement-contract.md),
[memory-interface checkpoint](memory-interface-checkpoint.md)).

Runs **zero new training** on the **10 already-saved fresh-seed confirmation checkpoints**
(`runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt`, never read by any Track 1 pilot or
diagnostic). Everything below is fixed before running on seeds `556–560`.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[abstract]**, **[search summary]**,
**[familiar]**, **[derived]**, **[hypothesis]**.

---

## 1. Questions

On **5 fresh seeds (`556–560`)** of the confirmed `views3` + `B2-inter` core (zero new training, zero extra learned
parameters):

1. **Part A — Relation-level epistemic reliability gating:**
   Does zero-label relation-level verified-prediction IoU (`rel_piou_top2` with $\tau_{\text{rel}} = 0.45$, plus
   prequential `nl`-dominance bypass $w_{\text{nl}} \ge 0.75$) cleanly separate the 12 learnable-family relations
   (`perm, class, ball, order`) from the 14 unlearned-family relations (`parity, cond`) at `f = 0.05`, solve Reading 3
   (`≥ 85%` mixed-chain FP reduction AND `≥ 95%` pure-`perm` chain retention jointly), keep `≤ 0.01` false abstention
   at `f = 0.8` (including `s557`'s `r5`/`r14` dead-`lin_1` edge case), hold at unlabelled probe size $m_{\text{probe}}
   = 256$, and how does it compare against readout-margin gating without explicit cross-view IoU (`v3_margin_pos` on
   `views3`'s `linPoE-mix` logits calibrated on seed `520` at $\tau = 2.71$, plus genuine 2-view `base_margin_pos`
   recorded as a $\tau$-free AUROC and seed-`520`-calibrated $\tau = 2.145$ diagnostic)?
2. **Part B — Goal-directed bidirectional meet-in-the-middle search (`a → … → b`):**
   - At `f = 0.8`, does Pohl smaller-frontier bidirectional search over `CompiledView` + exact `B2-inter` forward ($M$)
     and zero-shot converse ($M^\top$) hops achieve `≥ 0.99` 5-seed mean valid proofs (`≤ 0.01` mean false proofs,
     `≥ 0.96` per-seed floor on `5/5` seeds) with `≥ 10×` fewer pair checks than `forward_bfs` on wide depth-3 and
     `≥ 8×` on narrow depth 4–5, while **op-lazy first-meet cost-ordered** bidirectional search (`op_lazy_cost_bidir_all26`)
     avoids degree-512 `class`/`order` shortcuts on all 26 relations in `≤ 150` pair checks?
   - At `f = 0.05` (`conflict-search-v1` regression test over all 40 sparse ops), does relation-level gating cut
     false-proof rates sharply vs. ungated and per-row IoU search at **both d2 and d3 individually**, and does adding
     exact two-queue **edge-margin-ordered** expansion (`rel_gated_margin_bidir`, edge cost `1.0 + 4.0 * softplus(-logit)`)
     further suppress depth-4 false-proof shortcuts inside imperfect `perm` relations?
3. **Part C — Few-example combinator program induction over $\{\text{id}, \cdot^{-1}, ;, \cup, \cap, \setminus, (\cdot)^*\}$:**
   - At `f = 0.8`, does `mitm_oe` recover unseen composite macro-relations (`comp2, comp3, inter, union, diff, closure`)
     to `≥ 0.98` held-out F1 from $m = 3$ told rows and `≥ 0.95` from $m = 5$ positive-only pairs (MDL), with `≤ 0.02`
     unrepresentable false accepts, matching ground-truth `oracle_mitm_oe` while scoring `≥ 20×` fewer candidates than
     `naive_enum`?
   - At `f = 0.05` with **bit-level recall/precision filtering** (`0/0 → False` guard) and **pigeonhole soft-coverage
     MITM candidate generation** ($\ge \lceil 0.8 m \rceil$ pairs), does relation-level gated `mitm_oe` / `mitm_mdl`
     maintain `≥ 0.85` held-out F1 monotonically across $m \in \{3, 5, 10\}$ on the 5 non-closure combinators
     (`comp2, comp3, inter, union, diff`) with `≤ 0.05` unrepresentable false accepts, while separately reporting
     unbounded `closure (R*)` sensitivity to imperfect 51-row maps?

---

## 2. Frozen design (incorporating seed-`520` pilot & external-review fixes)

- **Inputs (10 already-saved checkpoints, SHA-256 verified against `reports/memory-interface-v6-disagreement-contract.json.gz`):**
  `runs/memory-interface-v6-disagreement-contract/states/f{0.05,0.8}-s{556..560}.pt` (`views3`: `views0=[lin_0, nl_0]`,
  `lin1`, `w_v3`; plus `views0, w_base` for the `base` Reading-3 FP denominator and `base_margin_pos` diagnostic).
- **Fixed dimensions & determinism:** $n = 1{,}024$, $R = 26$, $d = 64$, $K = 4$, $H = 64$, $V = 3$ (`lin_0, nl_0,
  lin_1`), `float32` parameters, `float64` `linPoE-mix` readout, exact `B2-inter` (`eps = 1e-4`; sanity-asserted `0`
  forward and `0` converse misses on all 10 checkpoints). The runner enforces `torch.set_num_threads(1)` and captures
  `git` status + `contract_sha256` before writing report outputs.
- **Deterministic per-seed RNG policy (`s ∈ {556, 557, 558, 559, 560}`):**
  - Part A unlabelled probe subset (`m_probe = 256`): `np.random.default_rng(s * 100 + 17)`;
  - Part B query sampling: `B1` `s * 100 + 21`, `B2`/`B3`/`B5` `s * 100 + 22`, `B4` `s * 100 + 24`;
  - Part C target generation & train/test splits: `f = 0.8` `s * 100 + 31`, `f = 0.05` `s * 100 + 32`.
  - Pure-`perm` 51-row chains use `DC.perm51_chains(s, told)` (`s * 10 + 1024 + 71`), identical to the disagreement
    confirmation.

### Part A — Relation-level gates & comparators (all thresholds frozen from seed `520`, zero tuning on `556–560`)

Binary ground-truth labels at `f = 0.05` are the **12 learnable-family relations** (`perm` 0–3, 12, 17; `class` 20–21;
`ball` 22–23; `order` 24–25) vs. the **14 unlearned-family relations** (`parity` 4–7, 13, 15, 18; `cond` 8–11, 14, 16, 19).

1. **`rel_piou_top2` (primary):**
   $$\text{trusted}(r) \iff \bigl(w_{\text{nl}}(r) \ge 0.75\bigr) \;\lor\; \bigl(\overline{\operatorname{IoU}}_{\text{top2}}(r) \ge 0.45\bigr),$$
   evaluated at full $n = 1{,}024$ AND at unlabelled probe size **`m_probe = 256`**. Continuous score for R1's gate-consistent
   AUROC is
   $$s_{\text{gate}}(r) = \max\bigl(\overline{\operatorname{IoU}}_{\text{top2}}(r),\, \mathbb{I}[w_{\text{nl}}(r) \ge 0.75]\bigr)$$
   (raw $\overline{\operatorname{IoU}}_{\text{top2}}(r)$ AUROC is also logged alongside it).
2. **`v3_margin_pos` (readout-margin comparator on `views3` without explicit cross-view IoU):**
   mean `linPoE-mix` logit over predicted positives $\overline{m}^+_{\text{v3}}(r) \ge 2.71$ (midpoint of seed-520's
   `[2.577, 2.847]` separation gap; $\tau$-free AUROC also logged).
3. **`base_margin_pos` (genuine 2-view single-peer diagnostic):**
   mean `base` (`mix` on `[lin_0, nl_0]`) logit over predicted positives $\overline{m}^+_{\text{base}}(r)$ ($\tau$-free
   AUROC plus seed-520 calibrated midpoint $\tau = 2.145$, separating genuine 2-view margin calibration from `views3`'s
   peer-pooled `linPoE-mix` margin; on seed `520`, `base_margin_pos` had `AUROC = 1.000`, `[2.081, 2.210]`, gap `+0.128`).
4. **`per_row_ciou` (prior baseline):** per-row `B2` candidate IoU ($\tau = 0.35$, applied when $w_{\text{nl}} < 0.5$).
5. **`rel_piou_lin` ($\tau = 0.45$, $w_{\text{nl}} \ge 0.50$) and `rel_ciou_lin` ($\tau = 0.35$, $w_{\text{nl}} \ge 0.50$):**
   logged as diagnostics.

Chains evaluated identically to [disagreement confirmation §2](memory-interface-v6-disagreement-contract.md#multi-hop-chains--51-row-iou-gated-abstention):
819-row `v3` chains (map d8, set d3), 51-row pure-`perm` chains (map d4, set d2), and 51-row mixed `v3` chains
(map d4, set d2; FP reduction measured against each seed's `base` ungated mixed chains).

### Part B — Bidirectional search suite (64 queries/depth/seed = 320 queries/depth across 5 seeds)

- **B1 (`f = 0.8`, wide sparse `rels 0..19`, 40 ops, depths 2–3):** `oracle_pohl`, `forward_bfs`, `bidir_alt`, `bidir_pohl`.
- **B2 (`f = 0.8`, narrow `perm` maps `rels 0..3`, 8 ops, depths 2–5):** `oracle_pohl`, `forward_bfs`, `bidir_alt`, `bidir_pohl`.
- **B3 (`f = 0.8`, all 26 rels / 52 ops, 32 queries/seed = 160 total):** `uniform_bidir_pohl_all26` vs.
  **`op_lazy_cost_bidir_all26` (first-meet in tentative outgoing-cost order)**:
  - Operator cost `op_cost(op) = 1.0 + log2(1.0 + max(mean_deg(op), 1.0))`, sorted by `(op_cost(op), op)`, where
    `mean_deg(op)` is read from the checkpoint's one-time compilation/probe profile (so live and precomputed runs break
    ties identically).
  - Heap entries are **`(g(u) + op_cost(sops[op_rank]), frontier_size_tie, side, u, dep, op_rank)`** (tentative
    outgoing total cost, NOT `g(u)`). Popping an entry lazily pushes `(g(u) + op_cost(sops[op_rank + 1]), ...)` for the
    same `(side, u, dep)`.
  - **Stopping rule:** terminates immediately on the **first valid frontier meeting** within `max_depth = 3` (not a
    global-optimum Dijkstra claim; every 2–3 hop sparse path has cost `4.0–7.76 < 10.0`, so degree-512 `class`/`order`
    ops at cost `~10.0` are never popped; verified on seed `520`: `valid = 1.000`, `dense = 0.00`, `55.6` pair checks,
    `55.1` peak frontier vs. `2,251` eager checks).
- **B4 (`f = 0.05`, `perm` targets over all 40 sparse ops, depths 2–4):** `oracle_perm_pohl`, `ungated_forward_bfs`,
  `ungated_bidir_pohl`, `per_row_iou_bidir_pohl`, `rel_gated_forward_bfs`, `rel_gated_bidir_pohl`, plus
  **`rel_gated_margin_bidir` (exact two-queue bidirectional Dijkstra on edge confidence)**:
  - Edge cost **`1.0 + 4.0 * softplus(-logit)`** (`beta = 4.0` > `1 / ln 2`, so 4 confident true hops at `logit ≈ 3`
    cost `~4.78` while 2 true hops + 1 weak `logit = 0.1` FP shortcut cost `~5.96`).
  - State distances indexed by **`(node, depth)`** (`depth <= max_depth`), preventing a longer low-cost arrival from
    pruning a shorter arrival needed to stay within `max_depth`.
  - Two-queue exact stopping condition: **`pq_f[0][0] + pq_b[0][0] >= best_cost`**, expanding the smaller-top-cost queue
    at each step (verified on seed `520`: d2 `0.891` valid / `0.000` fp; d3 `0.969` valid / `0.016` fp; d4 `0.969`
    valid / `0.031` fp at `2,746` pair checks — down from `0.453` fp for unweighted `rel_gated_bidir_pohl`).
- **B5 (`f = 0.8`, unreachable negative control, 32 distance-5 queries/seed at budget 3):** `forward_bfs` vs. `bidir_pohl`.
- **Live timing microbenchmark:** on seed `556` `f = 0.8`, warmed-up repeated (1 warmup + 5 repeats, 1 CPU thread) live
  `CompiledView` + `B2-inter` execution of `bidir_pohl` (depth 4, 8 queries) and `op_lazy_cost_bidir_all26` (depth 3,
  8 queries, using the same compiled `mean_deg` profile), asserting `100%` path-validity agreement with precomputed
  adjacency.

### Part C — Few-example combinator program induction (42 targets/seed at `f = 0.8`, 40 at `f = 0.05`, 256 held-out rows/target)

- Exact same 7 target classes (`comp2, comp3, inter, union, diff, closure, unrep`), deterministically generated per seed
  and asserted strictly distinct from every single base primitive $R_r, R_r^{-1}$.
- Interfaces: told-row $m \in \{1, 2, 3, 5, 10\}$ (`mitm_oe`, `oracle_mitm_oe`, `single_primitive`, plus `naive_enum` at
  `f = 0.8`); positive-only pair MDL $m \in \{2, 3, 5, 10\}$ (`mitm_mdl`, `oracle_mdl`).
- **Noise-tolerant upgrades frozen for `f = 0.05`:**
  1. **Pooled bit-level algebraic filters (`told_row`, `noise_tol=True`) with `0/0 → False` guard:**
     across the $m$ told rows with total target positives $|H|$ and candidate positives $|A|$:
     - superset: $|H| > 0 \land |H \cap A| / |H| \ge 0.90$;
     - subset: $|A| > 0 \land |H \cap A| / |A| \ge 0.90$;
     - disjoint: $|H| > 0 \land |H \cap A| / |H| \le 0.10$.
     Training acceptance bar: `F1 >= 0.85`.
  2. **Exact pigeonhole soft-coverage MITM (`pos_pair` MDL, `noise_tol=True`):**
     with $k_{\text{req}} = \lceil 0.8 m \rceil$ required hits and $k_{\text{miss}} = m - k_{\text{req}}$ allowed misses:
     - admit `covering_atoms` covering $\ge k_{\text{req}}$ pairs (for atoms and `inter`);
     - union 2-hop and 3-hop MITM candidate sets over anchors `pairs[:k_miss + 1]` (by pigeonhole, any program covering
       $\ge k_{\text{req}}$ pairs must hit at least one of the first $k_{\text{miss}} + 1$ pairs) with NO hard filter on
       `pair[1]` in `noise_tol` mode;
     - score surviving programs by $\sum_{i:\, b_i \in P(a_i)} \log_2 |P(a_i)| + 10.0 \cdot \#\text{misses} + 0.5 \operatorname{size}(P)$
       subject to $\ge k_{\text{req}}$ hits and mean predicted image size $\le 64.0$.
  3. **Separate reporting at `f = 0.05`:** primary 5 non-closure combinators (`comp2, comp3, inter, union, diff`) vs.
     unbounded `closure (R*)` diagnostic.

---

## 3. Frozen readings & pre-committed decision rules

Evaluated across the 5 fresh seeds `556–560` (all metrics 5-seed means unless a per-seed bar is stated):

1. **Reading 1 — `Relation-level epistemic gating (resolves disagreement Reading 3)`:**
   - `rel_piou_top2` (full $n = 1{,}024$) achieves:
     - `f = 0.05` 26-relation classification accuracy **`≥ 0.92`** (5-seed mean) and gate-consistent AUROC (`s_gate`)
       **`≥ 0.98`** (raw `p_iou_top2` AUROC also logged);
     - 51-row mixed-chain FP reduction **`≥ 85%`** vs. `base` AND 51-row pure-`perm` chain retention **`≥ 95%`**, with
       **both chain bars holding jointly on the same seed on ≥ 4 of 5 seeds**;
     - `f = 0.8` 819-row chain false-abstention rate **`≤ 0.01`** (specifically checking `s557`'s `r5`/`r14`).
   - Record direct paired comparisons against `v3_margin_pos` ($\tau = 2.71$ and AUROC), `base_margin_pos` ($\tau = 2.145$
     and AUROC), and `rel_piou_top2` at `m_probe = 256` (`decision_agreement ≥ 25/26` mean).
2. **Reading 2 — `f = 0.8 bidirectional search efficiency & exactness`:**
   - `bidir_pohl` achieves **5-seed mean** valid-proof rate **`≥ 0.99`** and **5-seed mean** false-proof rate **`≤ 0.01`**
     on every depth of **B1 (d2–d3)** and **B2 (d2–d5)**, with a **`≥ 0.96`** per-seed valid-proof floor on **`5/5`
     seeds** (`≥ 62/64` per depth/seed) and **`0`** `B2-inter` forward/converse misses across all 10 checkpoints;
   - `bidir_pohl` reduces mean pair checks by **`≥ 10×`** vs. `forward_bfs` on **B1 d3** and **`≥ 8×`** on **B2 d4–d5**,
     and achieves **`0.000`** false proofs on **B5**;
   - `op_lazy_cost_bidir_all26` on **B3** achieves **5-seed mean** valid-proof rate **`≥ 0.99`** (`≥ 0.96` per-seed
     floor = `≥ 31/32` on `5/5` seeds), **`≤ 0.05`** dense-relation usage, and **`≤ 150`** mean pair checks.
3. **Reading 3 — `f = 0.05 search safety (conflict-search-v1 repair)`:**
   - On **both B4 d2 and B4 d3 individually** (51-row `perm` targets searched over all 40 sparse ops):
     - `rel_gated_bidir_pohl` cuts 5-seed mean false-proof rate by **`≥ 70%`** relative to `ungated_bidir_pohl` AND
       achieves valid-proof rate **`≥ 0.75`** on **`≥ 4 of 5` seeds** (evaluated separately at d2 and at d3);
     - `rel_gated_bidir_pohl` beats `per_row_iou_bidir_pohl` on 5-seed mean valid-proof rate by **`≥ +0.30`** at d3.
   - Diagnostic (recorded, does not fail R3): whether exact two-queue `rel_gated_margin_bidir` (`beta = 4.0`) reduces
     **B4 d4** 5-seed mean false-proof rate by `≥ 0.15` relative to `rel_gated_bidir_pohl` without lowering valid-proof
     rate.
4. **Reading 4 — `Few-example combinator program induction`:**
   - At `f = 0.8`:
     - Told-row `mitm_oe` at $m = 3$ achieves **`≥ 0.98`** macro held-out F1 across all 6 representable classes,
       **`≤ 0.02`** unrepresentable false-accept rate, and **`≥ 20×`** fewer candidates scored than `naive_enum`
       (which misses `comp3`), while `single_primitive` stays **`≤ 0.05`** F1;
     - Positive-only pair `mitm_mdl` at $m = 5$ achieves **`≥ 0.95`** macro held-out F1 and **`≤ 0.02`** unrepresentable
       false-accept rate.
   - At `f = 0.05` (relation-level gated, noise-tolerant):
     - Told-row `mitm_oe` at $m = 5$ achieves **`≥ 0.85`** macro held-out F1 across the **5 non-closure combinators**
       (`comp2, comp3, inter, union, diff`) with **`≤ 0.05`** unrepresentable false-accept rate, and stays non-degrading
       from $m = 3 \to 10$ (difference `≥ −0.03`);
     - Positive-only pair `mitm_mdl` at $m = 5$ achieves **`≥ 0.85`** macro held-out F1 across `comp2, comp3, inter`
       with **`≤ 0.05`** unrepresentable false-accept rate.

**Decision rules:**
- **Track 1 confirmed on `views3` + `B2-inter`** if **all 4 readings (R1–R4)** hold across fresh seeds `556–560`.
- **Gate selection (R1 comparator):** Adopt `rel_piou_top2` as the default Step 3 relation-reliability gate unless
  `v3_margin_pos` (or `base_margin_pos`) matches or beats it on all R1 bars at fixed seed-`520` thresholds (in which
  case adopt whichever has the higher 5-seed minimum separation margin / lower worst-seed error, or report equivalence
  honestly).
- **Partial confirmation:** If `f = 0.8` readings (R2, R4-`f0.8`) hold while a `f = 0.05` reading (R1, R3, or
  R4-`f0.05`) misses, adopt the confirmed `f = 0.8` Track 1 engine and record the exact 51-row failure mode as the
  targeted follow-up before moving to Track 2.

**Expected [hypothesis]:**
- R2 and R4 (`f = 0.8`) pass on `5/5` seeds (`~1.000` valid proofs / `~1.000` F1 at $m \ge 2$–3 told rows and $m = 5$
  pairs, `op_lazy_cost_bidir_all26` at `~55–80` pair checks and `0.00` dense-rel usage).
- R1 passes on `4/5` or `5/5` seeds (`rel_piou_top2` fixing `s557`'s `r5`/`r14` 819-row false abstention to `0.0000`;
  main risk is `s556`'s weaker 51-row `perm/set` near `0.45`, and cross-seed threshold drift on `v3_margin_pos` /
  `base_margin_pos`).
- R3 passes on `5/5` seeds at d2 and d3 individually, and exact two-queue `rel_gated_margin_bidir` cuts d4 false proofs
  substantially (seed-`520` check: `0.453 → 0.031`).
- R4 (`f = 0.05`) passes cleanly with bit-level filters and pigeonhole soft coverage, while `closure (R*)` at `f = 0.05`
  stays low (`~0.30–0.60`) due to cycle error amplification.

---

## 4. Prior work

Summarized from [prior work §Step 3 / Track 1](prior-work.md#step-3--track-1-bidirectional-search-combinator-induction-and-relation-level-gating-2026-11-29)
(full queries and primary DOIs/URLs recorded there):
- **Standard methods used:** Pohl (1971) / Kaindl & Kainz (1997) cardinality-aware bidirectional search **[search summary]**;
  Udupa et al. (2013, *TRANSIT*) / Albarghouthi et al. (2013, *Escher*) bottom-up observational-equivalence synthesis
  and Lee (2021, *Duet*) bidirectional propagation **[search summary]**; Galárraga et al. (2013, AMIE) / Meilicke et al.
  (2019, AnyBURL) / Lao & Cohen (2010, PRA) / Cropper & Morel (2021, Popper) relational rule mining under incomplete
  evidence **[search summary]**; Geifman & El-Yaniv (2017) selective prediction **[search summary]**; MDL size principle
  (Tenenbaum 1999) and Tarski Relation Algebra **[familiar]**.
- **What theory/literature already predicts:** $O(b^{L/2})$ bidirectional search speedup over $O(b^L)$ forward BFS
  **[familiar, derived]**; exponential candidate reduction from OE + MITM synthesis **[search summary, derived]**;
  single-example identifiability collisions **[derived]**; over-generalization of dense relations under positive-only
  scoring without a size penalty **[search summary, derived]**; multi-hop compounding of per-row abstention **[derived]**.
- **Known failure modes addressed or measured:** Noisy-BFS false-proof shortcuts (`B4`, addressed via relation-level
  gating + `beta = 4.0` margin-ordered Dijkstra), eager dense-operator expansion (`B3`, addressed via op-lazy first-meet
  cost ordering), overfitting out-of-grammar targets (`unrep` controls), exact-set brittleness on noisy 51-row
  relations (`Part C` bit-level filters + pigeonhole soft coverage), and cycle-closure error amplification (`R*`
  diagnostic).
- **Established / cheaper baselines included:** `v3_margin_pos` (readout-margin gate on `views3` without explicit
  cross-view IoU), `base_margin_pos` (genuine 2-view single-peer readout-margin diagnostic), `per_row_ciou`,
  `forward_bfs`, `uniform_bidir_pohl_all26`, `single_primitive`, `naive_enum`, and ground-truth `oracle` graph
  baselines.
- **Contribution beyond prior work:** No new symbolic search or synthesis algorithm is claimed; this study tests
  whether combining these established methods directly on top of the learned neural `views3` + `B2-inter` operator core
  delivers reliable multi-hop goal search and few-example relational macro induction across both dense (`f = 0.8`) and
  low-data (`f = 0.05`) regimes.

---

## 5. Computation & reporting

- **Execution scope:** Zero training; CPU only (`torch.set_num_threads(1)` enforced in code), evaluating all `5 seeds ×
  2 fractions = 10` already-saved checkpoints sequentially, freeing per-seed temporary caches between seeds.
- **Storage accounting (persistent deployment state vs. runner temporary workspace):**
  - **Persistent deployment state (zero optimizer state, zero replay, zero raw training samples retained):**
    - `views3` parameters: `3.40 MB` (`float32`, unchanged);
    - Fixed Share routing weights `w_v3`: `26 × 3 × 8 B = 624 B` (`float64`, or `312 B` `float32`);
    - Relation-level reliability mask: `26 bits` (`4 B`);
    - Compiled directed operator mean-degree profile (`52 × 4 B`): `208 B` (`float32`);
    - Induced macro-relations: `< 128 B` per named AST tuple;
    - Optional compiled operators `(M, Mᵀ)` if cached in RAM: `2 × 3 × 26 × 4 × 64 × 64 × 4 B = 10.22 MB` (`float32`,
      reconstructible in `~6–10 ms` from `3.40 MB` parameters).
  - **Runner temporary bulk-evaluation workspace (freed per seed, not part of deployment state):**
    - Precomputed `float64` full logit matrices `(26, 1024, 1024)` for forward and converse bulk verification:
      `2 × 26 × 1024² × 8 B ≈ 436 MB` peak while active (plus boolean masks `~27 MB`), yielding `~2–3 GiB` peak RSS
      when freed between seeds (vs. `5.98 GiB` in the pilot when both fractions stayed resident simultaneously).
- **Theoretical time complexity & amortization:**
  - Same asymptotic orders as [pilot §2](memory-interface-v6-track1-pilot.md#theoretical-time--storage-complexity-declared-per-docscomputation-reportingmd),
    plus `op_lazy_cost_bidir_all26` ($O(b_{\text{sparse}}^{L/2} \log |\mathcal{O}|)$ heap ops, avoiding dense ops) and
    two-queue `rel_gated_margin_bidir` ($O(b_{\text{trusted}}^{\lceil L/2 \rceil} \log(b_{\text{trusted}}^{L/2}))$).
  - **Deployment amortization (`docs/computation-reporting.md`):**
    $$\text{total\_cost}(Q) = \underbrace{T_{\text{train}}}_{\text{23,527 s GPU (5 seeds)}} +
      \underbrace{T_{\text{select}}}_{\text{pilot 128 s CPU + prior v6}} +
      \underbrace{T_{\text{compile + probe}}}_{\text{one-time/checkpoint, } O(m_{\text{probe}})} +
      Q \cdot T_{\text{live\_query}},$$
    where $T_{\text{compile + probe}}$ (one-time `compile_M` + `m_probe = 256` reliability probe + `mean_deg` profile)
    and $T_{\text{live\_query}}$ (median + min–max over 1 warmup + 5 repeats on `s556`) are measured explicitly in the
    runtime JSON.
- **Estimated confirmation run time (from seed-`520` pilot `128.3 s`/seed on 1 CPU thread):**
  - 5 seeds sequentially: **`~10–13 min` wall CPU** (including exact two-queue `rel_gated_margin_bidir`), zero GPU usage.
- **Reports (separate deterministic scientific JSON and runtime JSON; `git` status & `contract_sha256` captured before
  writing outputs):**
  - Scientific JSON: `reports/memory-interface-v6-track1-contract.json.gz`
  - Runtime JSON: `reports/memory-interface-v6-track1-contract-runtime.json`
- **Inherited selection cost:** `memory-interface-v6-track1-pilot` (`128.3 s` wall, `130.1 s` CPU on seed `520`, plus
  `~40 s` pre-freeze verification of B3/B4 upgrades on seed `520`), plus the underlying `views3` training cost
  (`23,526.6 s` wall / `6.54 h` GPU in [disagreement confirmation](memory-interface-v6-disagreement-contract.md)) and
  earlier `v1–v6` costs recorded in their reports.

---

## Results (ran 2026-11-29)

- **Run:** `.venv/bin/python -m experiments.memory_interface_v6_track1_contract`
- **Hardware & timing:** CPU only (`torch 2.14.1+cpu`, `torch.set_num_threads(1)` enforced), **`627.5 s` wall (`10.46
  min`)**, **`636.1 s` process CPU**, peak RSS **`6,278 MiB`**, `peak_cuda_bytes: null`.
- **Provenance:**
  - Frozen contract SHA-256 (pre-results): `e8b5eb39820b5e1bcd7703aaf51e5882734c68ddd7a409bdd6d236c1beb6634e`
    (appending this `## Results` section updates the file hash relative to the recorded pre-run value).
  - Runner SHA-256 (`experiments/memory_interface_v6_track1_contract.py`):
    `b81f1f156ee3f73820fc180802847b8697b7c3d17800936530d6e76cc86f68ab`.
  - Git revision: `b02d10c` (`dirty_including_untracked: true` — run inside sandbox where `.git` was read-only, so
    pilot and contract files were uncommitted at run time; exact pre-run `contract_sha256` and `runner_sha256` were
    captured before writing outputs).
  - Uncompressed scientific JSON SHA-256: `100a066b059f82291ac2dd09a16b548537bcbdfbb1aa31825de84bcbbbf1845c`.
  - All 10/10 checkpoints (`f{0.05,0.8}-s{556..560}.pt`) verified against their recorded SHA-256s in
    `reports/memory-interface-v6-disagreement-contract.json.gz`; **`0` `B2-inter` forward misses and `0` converse
    (`Mᵀ`) misses** across all 10 checkpoints.
- **Reports:** [scientific JSON](../reports/memory-interface-v6-track1-contract.json.gz),
  [runtime JSON](../reports/memory-interface-v6-track1-contract-runtime.json).

### Decision

**`PARTIAL_F08_CONFIRMED`** (Partial confirmation rule: **`R2` = PASS, `R4-f0.8` = PASS** on `5/5` fresh seeds;
**`R1` = FAIL, `R3` = FAIL, `R4-f0.05` = FAIL** under the frozen primary gate `rel_piou_top2`).

1. **The `f = 0.8` Track 1 engine is confirmed cleanly on `5/5` fresh seeds** with `0` `B2-inter` misses, `1.0000`
   valid / `0.0000` false proofs across every depth of B1, B2, B3, and B5, `30.7×` / `20.9×` check speedups over
   `forward_bfs`, `60.8` pair checks (`0.0000` dense-rel usage) on all 26 relations via `op_lazy_cost_bidir_all26`,
   `0.9999` macro held-out F1 across all 6 combinator classes at $m = 3$ told rows (`61.1×` fewer candidates than
   `naive_enum`, `0.0000` unrepresentable false accepts), and `0.9916` F1 at $m = 5$ positive-only MDL pairs.
2. **All three `f = 0.05` failures trace to one sharp mechanism in the frozen primary gate `rel_piou_top2` — while
   pre-registered comparator `v3_margin_pos` ($\tau = 2.71$, fixed solely from seed `520`) passed every R1 bar with
   `260/260 (100.0%)` accuracy across `5/5` fresh seeds:**
   - Under `rel_piou_top2`, (a) the `w_nl >= 0.75` bypass falsely accepted 1–2 unlearned relations on `4/5` seeds
     (`s556 r10/r15`, `s557 r18`, `s558 r18`, `s559 r6`, with `w_nl ∈ [0.750, 0.902]` despite `p_iou_top2 ∈
     [0.029, 0.311]`), poisoning B4 search in R3; and (b) unweighted `p_iou_top2` falsely rejected `perm/set` relations
     rescued by a single winning linear view (`s556 r12` at `p_iou = 0.281`, `s559 r17` at `p_iou = 0.157`), cutting
     R1 retention to `84.2%` and R4-`f0.05` `m = 5` non-closure F1 to `0.814` (while `s557, s558, s560` all reached
     `0.905–0.910`).
   - By contrast, **`v3_margin_pos`** (`linPoE-mix` mean positive logit $\ge 2.71$, fixed from seed `520`) achieved
     **`1.0000` AUROC and `26/26` (`100.0%`) accuracy on `5/5` fresh seeds** at `f = 0.05` (`max_unlearned = 2.683`,
     `min_learned = 2.837` across all 130 relations) AND **`26/26` at `f = 0.8`** (`min = 7.344`, `0.0000` false
     abstention), giving **`99.87%` mixed FP reduction and `100.0%` pure-`perm` retention on `5/5` seeds** (winning
     under the pre-committed Gate Selection Rule). Genuine 2-view **`base_margin_pos`** failed R1 (`0.862` acc,
     `0.974` AUROC, negative gaps on `3/5` seeds), demonstrating that `v3_margin_pos`'s clean separation is an emergent
     property of `views3`'s weight-routed `linPoE-mix` readout rather than generic single-peer confidence.

### Frozen readings summary (fresh seeds `556–560`)

#### Reading 1 — Relation-level epistemic gating (`f = 0.05` and `f = 0.8`)

| Gate (thresholds frozen from seed `520`) | `f=0.05` 26-rel acc | AUROC (`s_gate` / raw) | 51-row mixed FP red | 51-row `perm` ret | Joint chain pass (`/5`) | `f=0.8` false abstain | R1 bars |
|---|---:|---:|---:|---:|---:|---:|---|
| `rel_piou_top2` *(frozen primary, full)* | `0.931` | `0.929 / 0.988` | `99.23%` | `84.21%` | `3/5` (`557,558,560`) | **`0.0000`** (`s557 r5/r14` fixed!) | **FAIL** |
| `rel_piou_top2` (`m_probe = 256`) | `0.931` (`26.0/26` agree) | — | `99.23%` | `84.21%` | `3/5` | `0.0000` | — |
| **`v3_margin_pos` ($\tau = 2.71$, comparator)** | **`1.000` (`130/130`)** | **`1.000`** | **`99.87%`** | **`100.00%`** | **`5/5`** | **`0.0000`** (`min = 7.344`) | **ALL PASS** |
| `base_margin_pos` ($\tau = 2.145$, 2-view diag) | `0.862` | `0.974` | `94.96%` | `92.49%` | `4/5` | — | **FAIL** |

- **`m_probe = 256` stability:** `26/26` (`100.0%`) exact decision agreement with full $n = 1{,}024$ on **all `5/5` seeds** (`0.73 s` one-time CPU probe on `s556`).
- **`s557` `f = 0.8` edge case resolved:** `r5` (`w = [0.490, 0.451, 0.059]`, `p_iou_top2 = 1.000`) and `r14` (`w = [0.875, 0.115, 0.010]`, `p_iou_top2 = 0.968`) both pass cleanly (`0.0000` 819-row false abstention across all 5 seeds).
- **Per-seed `v3_margin_pos` vs. `base_margin_pos` separation `[max_unlearned, min_learned]` (`gap`) at `f = 0.05`:**
  - `s556`: `v3` `[2.555, 3.514]` (`+0.959`) vs. `base` `[3.014, 2.511]` (`−0.503`)
  - `s557`: `v3` `[2.445, 4.200]` (`+1.755`) vs. `base` `[2.243, 3.958]` (`+1.715`)
  - `s558`: `v3` `[2.518, 3.469]` (`+0.951`) vs. `base` `[2.927, 2.189]` (`−0.738`)
  - `s559`: `v3` `[2.683, 2.837]` (`+0.154`) vs. `base` `[2.539, 0.840]` (`−1.699`)
  - `s560`: `v3` `[2.519, 3.783]` (`+1.264`) vs. `base` `[2.385, 2.570]` (`+0.186`)

#### Reading 2 — `f = 0.8` bidirectional search (**PASS**, `5/5` seeds, `0` `B2-inter` misses)

| Sub-benchmark & depth | `bidir_pohl` / `op_lazy` valid (`min` seed) | False proof | Pair checks (bidir vs. baseline) | Speedup / dense-rel rate |
|---|---:|---:|---:|---|
| **B1 wide sparse (40 ops) d2** | **`1.0000`** (`1.000`) | `0.0000` | **`75.9`** vs. `960.8` (`forward_bfs`) | **`12.7×`** fewer checks |
| **B1 wide sparse (40 ops) d3** | **`1.0000`** (`1.000`) | `0.0000` | **`139.4`** vs. `4,276.1` (`forward_bfs`) | **`30.7×`** fewer checks (bar `≥ 10×`) |
| **B2 narrow `perm` (8 ops) d2** | **`1.0000`** (`1.000`) | `0.0000` | **`12.4`** vs. `40.0` (`forward_bfs`) | `3.2×` |
| **B2 narrow `perm` (8 ops) d3** | **`1.0000`** (`1.000`) | `0.0000` | **`46.0`** vs. `275.2` (`forward_bfs`) | `6.0×` |
| **B2 narrow `perm` (8 ops) d4** | **`1.0000`** (`1.000`) | `0.0000` | **`97.8`** vs. `1,290.6` (`forward_bfs`) | **`13.2×`** (bar `≥ 8×`) |
| **B2 narrow `perm` (8 ops) d5** | **`1.0000`** (`1.000`) | `0.0000` | **`165.4`** vs. `3,452.1` (`forward_bfs`) | **`20.9×`** (bar `≥ 8×`) |
| **B3 all 26 rels (`op_lazy_cost`)** | **`1.0000`** (`1.000`) | `0.0000` | **`60.8`** vs. `1,074.1` (`uniform_pohl`) | **`0.0000`** dense-rel (vs. `0.969`), `≤ 150` pass |
| **B5 unreachable control (d3)** | — | **`0.0000`** | **`78.4`** vs. `493.4` (`forward_bfs`) | **`6.3×`** fewer checks (`60.1` vs. `288.4` frontier) |

#### Reading 3 — `f = 0.05` search safety (`B4`, `perm` targets over all 40 sparse ops; **FAIL** under `rel_piou_top2`)

| Depth | `ungated_bidir_pohl` valid / fp | `per_row_iou` valid / fp | `rel_gated_bidir_pohl` valid / fp (`chks`) | **`rel_gated_margin_bidir` (`beta=4`) valid / fp (`chks`)** |
|---:|---|---|---|---|
| **2** | `0.350 / 0.650` | `0.484 / 0.266` | `0.747 / 0.072` (`58.5`; `88.9%` fp red, `3/5` seeds `≥ 0.75`) | **`0.778 / 0.041`** (`766.3`) |
| **3** | `0.084 / 0.916` | `0.172 / 0.822` | `0.572 / 0.406` (`183.1`; `55.6%` fp red, `+0.400` vs. per-row) | **`0.797 / 0.181`** (`1,694.1`) |
| **4** | `0.069 / 0.931` | `0.109 / 0.891` | `0.228 / 0.772` (`284.2`) | **`0.547 / 0.453`** (`1,717.0`; **diag PASS: `−0.319` fp drop**) |

- Every single seed had 1–2 leaked unlearned relations in `trusted_sparse_rels` (`s556: [10,15]`, `s557: [18]`, `s558: [18]`, `s559: [6,10]`, `s560: [10]`), directly explaining why `rel_gated_bidir_pohl` missed R3's d3 bar (`55.6%` vs. `≥ 70%`) and `s556`/`s559` lost `r12`/`r17` (causing d2 to miss `≥ 4/5` seeds at `≥ 0.75`). Even with those leaks, exact two-queue `rel_gated_margin_bidir` (`beta = 4.0`) passed its d4 diagnostic bar decisively (`−0.319` fp drop, `2.4×` higher valid proofs).

#### Reading 4 — Few-example combinator program induction (**`f = 0.8` PASS**, **`f = 0.05` FAIL** on `m = 5` non-closure bar)

| Regime & method | $m=1$ F1 (`fa`) | $m=2$ F1 (`fa`) | $m=3$ F1 (`fa`) | $m=5$ F1 (`fa`) | $m=10$ F1 (`fa`) | $m=3$ cands |
|---|---:|---:|---:|---:|---:|---:|
| **`f = 0.8` told / `mitm_oe`** *(6 classes)* | `0.803` (`0.500`) | **`1.000`** (`0.000`) | **`1.000`** (`0.000`) | **`1.000`** (`0.000`) | **`1.000`** (`0.000`) | **`119`** (`61.1×` < naive) |
| `f = 0.8` told / `oracle_mitm_oe` | `0.803` (`0.500`) | `1.000` (`0.000`) | `1.000` (`0.000`) | `1.000` (`0.000`) | `1.000` (`0.000`) | `119` |
| `f = 0.8` told / `naive_enum` | `0.793` (`0.233`) | `0.833` (`0.000`) | `0.833` (`0.000`) | `0.833` (`0.000`) | `0.833` (`0.000`) | `7,269` |
| `f = 0.8` told / `single_primitive` | `0.017` (`0.000`) | `0.017` (`0.000`) | `0.017` (`0.000`) | `0.011` (`0.000`) | `0.006` (`0.000`) | `65` |
| **`f = 0.8` pair MDL / `mitm_mdl`** | — | `0.852` (`0.433`) | `0.953` (`0.000`) | **`0.992`** (`0.000`) | **`1.000`** (`0.000`) | — |
| **`f = 0.05` gated told / `mitm_oe`** *(5 non-closure)* | `0.803` (`0.133`) | `0.846` (`0.000`) | `0.846` (`0.000`) | `0.814` (`0.000`) | `0.846` (`0.000`) | **`59`** (`2.5×` < ungated) |
| `f = 0.05` ungated told / `mitm_oe` *(5 non-closure)* | `0.770` (`0.367`) | `0.852` (`0.000`) | `0.859` (`0.000`) | `0.826` (`0.000`) | `0.852` (`0.000`) | `145` |
| **`f = 0.05` gated pair MDL / `mitm_mdl`** | — | `0.744` (`0.000`) | `0.791` (`0.000`) | **`0.883`** (`0.000`) | **`0.905`** (`0.000`) | — |

- **Lesson C1 upgrades validated cleanly:** at `f = 0.05`, bit-level algebraic filtering eliminated the $m = 3 \to 10$ degradation (`monotonic_diff_3_to_10 = −0.0001 ≥ −0.03` PASS!), and pigeonhole soft-coverage MDL rose monotonically across $m = 2 \to 10$ (`0.744 → 0.791 → 0.883 → 0.905`, PASS `≥ 0.85` at $m = 5$, `0.000` unrep FA!). The sole R4-`f0.05` miss (`told_m5_non_closure_f1 = 0.814` vs. `≥ 0.85`) was driven directly by `rel_piou_top2` dropping `r12` on `s556` (`0.654`) and `r17` on `s559` (`0.695`), while the three seeds without dropped `perm/set` (`s557, s558, s560`) all scored **`0.905–0.910`**! Unbounded `closure (R*)` at `f = 0.05` averaged `0.349` as predicted.

### Measured live latency & deployment amortization (`s556`, 1 CPU thread, 1 warmup + 5 repeats)

- **One-time compilation (`compile_M` + transpose):** `11.7 ms` (`f = 0.05`) / `10.1 ms` (`f = 0.8`) wall.
- **One-time `m_probe = 256` live reliability probe + `mean_deg` profile:** `0.732 s` wall CPU.
- **Live `CompiledView` + `B2-inter` queries (zero precomputed adjacency, `8/8` valid):**
  - `bidir_pohl` d4 (8 ops): **`34.39 ms/query`** median (`[34.20, 37.20]` ms), `112.0` mean pair checks;
  - `op_lazy_cost_d3` (all 26 rels / 52 ops): **`27.83 ms/query`** median (`[25.64, 28.28]` ms), `55.0` mean pair
    checks, `0` dense ops queried.
- **Amortized deployment cost:**
  `total_cost(Q) = 23,527 s GPU (5-seed views3 training) + 128 s CPU (Track 1 pilot) + 0.74 s CPU (compile + probe) + Q × ~28–34 ms CPU (live query)`,
  retaining **`3.40 MB`** persistent parameters (`+ 624 B w_v3 + 4 B trust mask + 208 B op degrees + < 128 B/macro AST`,
  zero optimizer or replay state).

### Targeted 51-row follow-up identified by this confirmation

Under the Partial Confirmation rule, the **`f = 0.8` Track 1 engine** (`B2-inter` forward/converse bidirectional search,
`op_lazy_cost_bidir_all26`, and `mitm_oe`/`mitm_mdl` combinator induction) is confirmed on `5/5` fresh seeds and ready
for use. For the `f = 0.05` regime, this run cleanly isolated the exact gate failure (`rel_piou_top2`'s `w_nl >= 0.75`
bypass + unweighted-IoU rejection of rescued `perm/set` relations) and revealed that pre-registered comparator
**`v3_margin_pos`** (`linPoE-mix` mean positive logit $\ge 2.71$) achieves `260/260 (100.0%)` separation across all 5
fresh seeds. Wiring `B4` (with `margin_bidir`) and `C5` to `v3_margin_pos` — verified on fresh unseen seeds or as an
explicit follow-up contract — is the targeted 51-row follow-up before (or in parallel with) Step 3 / Track 2.

