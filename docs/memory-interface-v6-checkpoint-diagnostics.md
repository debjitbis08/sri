# Memory interface v6: zero-training checkpoint diagnostics (Step 2 design)

Status: **Frozen and run (2026-11-28; results below).**

Follows Step 2 of [architecture and next directions §5](architecture-and-next-directions.md#5-practical-sequence-once-interface-contract-finishes)
(adopted by the user as the post-`v6` diagnostic sequence)
and [memory interface checkpoint](memory-interface-checkpoint.md), after the completion of the
[interface and chains contract](memory-interface-v6-interface-contract.md) (seeds 551–555). Runs **zero new
training**: every measurement is evaluated on the 10 frozen `.pt` checkpoints already saved by the interface contract.

Evidence tags follow repository convention ([literature review](literature-review.md)): **[read]**, **[derived]**,
**[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Questions and scope

This is a **zero-training diagnostic** on the 10 saved `v6` states, not a model-selection contract and not an
architecture decision. It measures five things that cannot be read off the interface contract's JSON:

1. **Block A — Head-query proposer candidate counts and cost (B2 / B2-major) vs. `Snap`:**
   The heads' own operators $M_{v,r,k}$ induce an exact-recall threshold proposer. Because the heads verify every
   candidate, accuracy equals `heads-all` by construction; the empirical quantities are **candidate count $|C(i)|$**
   and **wall cost** compared with `plain-co` and `noisy-co` `Snap`.
2. **Block B — Code ranks, told-source nullspaces, and code-restricted operator spectra (B1, B4):**
   Measures $\operatorname{rank}(E_{\text{lin}})$ and $\operatorname{rank}(E_{\text{nl}})$, checks whether any
   told-source nullspace exists at 51 rows (only possible in `nl` if $\operatorname{rank}(E_{\text{nl}}) > 51$), and
   compares both raw ($64 \times 64$) and entity-subspace-restricted ($U_v^\top A U_v$) operator spectra and basis
   alignment against exact chance baselines.
3. **Block C — Column reads of the forward relation (`Mᵀ` / `Qᵀ`) and propose-then-verify combinator cost (B3a):**
   Because swapping `(cf, cb)` gives $L_r^{\text{swap}} = L_r^\top$ identically, column-read accuracy tests no converse
   generalisation; the empirical quantities are **backward proposer candidate counts ($b_-$)**, **backward
   `Snap`-verifier recall**, **reversed multi-hop chains**, and **propose-then-verify cost/recall** for readout
   intersections, cross-family unions, and relative differences.
4. **Block D — Monotone fixed-point closure (`R*`) on learned `v6` graphs (B3b):**
   First computes the ground-truth closure size distribution $|R_r^*(i)|$ to flag trivial full-graph closures
   ($|R_r^*| \approx n$), then evaluates semi-naive frontier BFS on the informative families (especially bijective maps
   and transitive `order`) and diagnoses any edges missed by `snap-critic` relative to `heads-all`.
5. **Block E — Direct check of the `noisy-co` 51-row branch-spreading hypothesis:**
   Tests the hypothesis recorded in the interface contract on the exact `f = 0.05` `perm/map` answers that `noisy-co`
   with `veto` misses while `heads` accept, comparing branch ownership, win shares, and live-branch counts against
   `plain-co`.

Every block separates **sanity checks fixed by construction** (whose failure signals a bug or float32 rounding edge
case) from **empirical measurements**.

---

## 2. Inputs, frozen checkpoints, and exact dimensions

- **Checkpoints (10 files, already saved):** `runs/memory-interface-v6-interface-contract/states/f{0.05,0.8}-s{551..555}.pt`
  (`9.16 MB` each, `float32`). Before running any block, the runner verifies every checkpoint's SHA-256 against
  `reports/memory-interface-v6-interface-contract.json.gz`.
- **World & masks:** Reconstructed deterministically via `MI.world(seed, 1024)` and `TF.masks(seed, 1024, float(tag), 26)`,
  including the `f = 0.8` told-mask equality assertion against `told_world[:20]`.
- **Fixed dimensions:**
  - $n = 1{,}024$ entities ($P = 10$, $z \in \{-1, +1\}^{1024 \times 10}$ — all $2^{10}$ sign vectors in a seeded
    permutation);
  - $R = 26$ relations: 12 bijective maps (`perm` 0–3, `parity` 4–7, `cond` 8–11), 8 two-map unions (`perm` 12, 17;
    `parity` 13, 15, 18; `cond` 14, 16, 19), 6 non-union sets (`class` 20–21, `ball` 22–23, `order` 24–25);
  - $V = 2$ views (`lin`, `nl`), $K = 4$ branches, $H = 64$ shared basis matrices per view, $d = 64$.
- **Exact eval-mode forward equations** (`experiments/memory_interface_v6_snap_pilot.py`):
  - Entity codes $E_v \in \mathbb{R}^{n \times d}$ with unit-norm rows ($\|E_{v,i}\|_2 = 1$);
  - Head operators $M_{v,r,k} = \sum_{h=1}^H (c_{v,r,k,h} B_{v,h} + c_{v,r,k,H+h} B_{v,h}^\top) \in \mathbb{R}^{d \times d}$;
  - Branch scores $s_{v,r,k}(i, j) = \langle M_{v,r,k} E_{v,i},\, E_{v,j} \rangle + b_{v,r,k}$ (`float32`), view logits
    $\ell_{v,r}(i, j) = \operatorname{logsumexp}_{k=1}^K s_{v,r,k}(i, j)$ (`float32`), mixture logits
    $\ell_r(i, j) = \operatorname{logit}(\sum_{v=1}^V w_{rv} \sigma(\ell_{v,r}(i, j)))$ (`LogMixture`, `float64`);
  - Snap scores $s^{\text{snap}}_{v,r,k}(i, j) = \langle Q_{v,r,k} E_{v,i},\, E_{v,j} \rangle + b^{\text{snap}}_{v,r,k}$,
    combined by each snap arm's own Fixed Share weights $w^{\text{snap}}_{rv}$ in `LogMixture` (`float64`).
- **Numeric dtypes:** Checkpoint parameters remain `float32`; `LogMixture` and all SVD/spectral calculations run in
  `float64`.

---

## 3. Diagnostic specifications

### Block A — Head-query threshold proposer (`B2-union`, `B2-major`, `B2-inter`) vs. `Snap`

#### Exact-recall proposer variants **[derived]**

Suppose $(i, j)$ is accepted by `heads-all`, i.e., $\sum_{v=1}^V w_{rv} \sigma(\ell_{v,r}(i, j)) > \frac{1}{2}$ with
$w_{rv} \ge 0$ and $\sum_v w_{rv} = 1$. Since $\ell_{v,r}(i, j) = \operatorname{logsumexp}_{k=1}^K s_{v,r,k}(i, j) \le
\max_{k} s_{v,r,k}(i, j) + \log K$, three zero-parameter threshold proposers guarantee **100% recall** relative to
`heads-all` in exact arithmetic:

1. **`B2-union` (§4.1 B2):** At least one view has $\ell_{v,r}(i, j) > 0$, so return all keys $j$ such that
   $$\exists (v, k) \in \{1, \dots, V\} \times \{1, \dots, K\}:\quad
     \langle q^{\text{head}}_{v,r,k}(i),\, E_{v,j} \rangle > -b_{v,r,k} - \log K - \varepsilon,$$
   where $q^{\text{head}}_{v,r,k}(i) := M_{v,r,k} E_{v,i}$.
2. **`B2-major` (view-weight-aware necessary bound, valid for any $V \ge 2$):** Whenever one view dominates with
   $w_{r, v^*} > \frac{1}{2}$, even if all other views output probability $1$, the dominant view must satisfy
   $$w_{r, v^*} \sigma(\ell_{v^*, r}(i, j)) + (1 - w_{r, v^*}) > \frac{1}{2}
     \iff \ell_{v^*, r}(i, j) > \log(2 w_{r, v^*} - 1).$$
   Query **only** the dominant view $v^*$ at threshold
   $$\exists k \in \{1, \dots, K\}:\quad
     \langle q^{\text{head}}_{v^*, r, k}(i),\, E_{v^*, j} \rangle > -b_{v^*, r, k} + \log(2 w_{r, v^*} - 1) - \log K - \varepsilon.$$
   If $\max_v w_{rv} \le \frac{1}{2}$, fall back to `B2-union`.
3. **`B2-inter`:** $C_{\text{union}}(i) \cap C_{\text{major}}(i)$ (when both views are scanned), separating threshold
   looseness near $w_{r, v^*} \approx \frac{1}{2}$ from inactive-view leakage.

#### Float32 rounding margin & sanity checks (fixed by construction)

- Because `View.logits` computes `logsumexp` in `float32`, a `float32` `logsumexp` can sit slightly above
  $\max_k s_{v,r,k} + \log K$ by floating-point rounding. Evaluate **both** $\varepsilon = 0$ and $\varepsilon = 10^{-4}$
  and report misses relative to `heads-all` and $|C(i)|$ for both.
- **Fixed by construction (sanity checks, not empirical findings):** Given full recall, verified single-hop accuracy,
  chain accuracy, and closure accuracy of `B2-union`, `B2-major`, and `B2-inter` equal `heads-all` identically. They
  are checked purely to verify implementation correctness.

#### Empirical measurements (all 10 checkpoints: $f \in \{0.05, 0.8\}$, seeds 551–555)

- **Single-hop candidate counts and proposer recall (untold rows, per family and macro average):**
  Compare `B2-union`, `B2-major`, `B2-inter`, `plain-co` (`sc > 0`, `sc > 0 + 2 retries`, `shortlist-query` top-8), and
  `noisy-co` (`sc > 0`, `sc > 0 + 2 retries`, `shortlist-query` top-8) on:
  - candidate set size $|C(i)|$: mean, median, p95, and max per row;
  - proposer recall relative to `heads-all` positives (empirical for `Snap`; sanity check for `B2`).
- **Chain pair-check counts ($f = 0.8$ only, `v3`'s 12 map chains to d8 and 12 set chains to d3):**
  Run `MI.run_chain` with `B2-union` and `B2-major` (0 retries; verifier evaluates `heads.mix.logits(r, m, cand)` on
  $C(i)$) against `snap-critic/plain-co`, `snap-critic/noisy-co`, and `heads-all`. Report d1 pair checks/row (maps and
  sets separately), plus sanity-check that depth-8 map exact and depth-3 set F1 match `heads-all`.

#### Dense-scan cost disclosure

On an **exhaustive dense scan**, computing $\langle q^{\text{head}}_{v,r,k}(i), E_{v,j} \rangle$ over all $n$ keys
already evaluates the exact view logits for the scanned view(s), so dense `B2-union` + verify does **not** beat
`heads-all` in dense-scan FLOPs (while `B2-major` halves scan views from $2$ to $1$ and verifies $|C(i)|$ candidates on
the minor view). Measuring $|C(i)|$ quantifies verifier load under a future threshold/range index and compares retrieval
selectivity of pre-materialized $M_{v,r,k}$ against co-trained `Snap`. Wall-time measurements (§6) separate one-time
$M$ materialization, dense scan, candidate gathering, and verifier scoring.

---

### Block B — Code ranks, told-source nullspaces, and code-restricted operator spectra (B1, B4)

Evaluated on all 10 checkpoints ($f \in \{0.05, 0.8\}$, seeds 551–555) via full `float64` SVD.

1. **Code geometry & pre-run prediction for told-source nullspaces (B1):**
   - **Algebraic sanity check [derived]:** `E_lin = normalize(z @ l1 + lb)` scales each row by a positive scalar,
     preserving row-span membership, so $\operatorname{rank}(E_{\text{lin}}) \le P + 1 = 11$ even after normalisation.
   - **Pre-run prediction [derived, hypothesis]:** For `lin`, 51 random sign vectors in $\{\pm 1\}^{10}$ almost surely
     already span all $\le 11$ dimensions of $E_{\text{lin}}$, so the told-row nullspace gap
     $\operatorname{rank}(E_{\text{lin}}) - \operatorname{rank}(E_{\text{lin}, S_r})$ is predicted to be **0** at 51
     rows. Uncovered directions at 51 rows are possible **only in `nl`**, and **only if $\operatorname{rank}(E_{\text{nl}}) > 51$**.
   - Compute full `float64` SVD of $E_v \in \mathbb{R}^{1024 \times 64}$ and of each relation's told-source submatrix
     $E_{v, S_r} \in \mathbb{R}^{|S_r| \times 64}$ ($|S_r| = 51$ or $819$) and told-target submatrix
     $E_{v, T_r}$ (distinct positive targets appearing in told rows of relation $r$). Report:
     - numerical rank at `tol = 1e-5 * s_max` and `1e-3 * s_max`, effective rank $\operatorname{erank}$
       (Roy & Vetterli 2007 **[search summary]**), and stable rank $\|A\|_F^2 / \|A\|_2^2$;
     - told-source nullspace gap $\operatorname{rank}(E_v) - \operatorname{rank}(E_{v, S_r})$ and untold-code orthogonal
       energy fraction $\|E_{v, \bar{S}_r} P_{\perp, S_r}\|_F^2 / \|E_{v, \bar{S}_r}\|_F^2$.
2. **Unreachable entity directions & dual-sided nullspace energy (B1, B4):**
   - Because `E_lin` occupies at most 11 of 64 dimensions on **both** the source and target sides, most entries of the
     raw $64 \times 64$ operators $M_{v,r,k}$ and $Q_{v,r,k}$ are unconstrained by entity data and shaped only by
     initialisation plus `V4.WD` (which applies to both `Q` and `B`/`kcode`).
   - Let $U_v \in \mathbb{R}^{64 \times r_v}$ be an orthonormal basis for $\operatorname{rowspan}(E_v)$ (at `1e-5 * s_max`;
     also checked at `1e-3 * s_max`), with orthogonal complement projector $P_{\perp, E_v} = I - U_v U_v^\top$.
   - For $A \in \{M_{v,r,k}, Q^{\text{plain}}_{v,r,k}, Q^{\text{noisy}}_{v,r,k}\}$, measure **both source and target sides**:
     - energy outside the full entity span: source-side $\|A P_{\perp, E_v}\|_F^2 / \|A\|_F^2$ and target-side
       $\|P_{\perp, E_v} A\|_F^2 / \|A\|_F^2$;
     - energy inside the entity span but outside told rows/targets: source-side
       $\|\tilde{A} \tilde{P}_{\perp, S_r}\|_F^2 / \|\tilde{A}\|_F^2$ and target-side
       $\|\tilde{P}_{\perp, T_r} \tilde{A}\|_F^2 / \|\tilde{A}\|_F^2$, where $\tilde{A} := U_v^\top A U_v \in \mathbb{R}^{r_v \times r_v}$
       is the operator restricted to the reachable entity code subspace.
3. **Per-operator vs. stacked-operator spectra & basis alignment with chance baselines (B4):**
   - Report all spectral metrics ($\operatorname{erank}$, stable rank, $\|A\|_F$, $\|A\|_*$, numerical ranks) on **both**:
     1. **Code-restricted operators** $\tilde{A} = U_v^\top A U_v \in \mathbb{R}^{r_v \times r_v}$ (primary, stripping out
        unreachable dimensions), and
     2. **Raw $64 \times 64$ operators** $A$ (for completeness).
   - Break down by view, family, and live vs. dead branches (`LIVE_SHARE = 0.05`).
   - Compute stacked vectorized-operator spectra for $X \in \mathbb{R}^{d^2 \times 104}$ (raw) and
     $\tilde{X} \in \mathbb{R}^{r_v^2 \times 104}$ (code-restricted).
   - **Subspace alignment & chance baselines:** Project $\operatorname{vec}(Q_{v,r,k})$ onto the heads' basis span
     $\mathcal{B}_v = \operatorname{span}\{\operatorname{vec}(B_{v,h}), \operatorname{vec}(B_{v,h}^\top)\}_{h=1}^H$
     (raw) and project $\operatorname{vec}(\tilde{Q}_{v,r,k})$ onto the restricted basis span
     $\tilde{\mathcal{B}}_v = \operatorname{span}\{\operatorname{vec}(U_v^\top B_{v,h} U_v), \operatorname{vec}(U_v^\top B_{v,h}^\top U_v)\}$
     (restricted). Always report the exact **random-direction chance baseline**:
     - raw: $\dim(\mathcal{B}_v) / d^2 \le 128 / 4096 \approx 3.125\%$;
     - restricted: $\dim(\tilde{\mathcal{B}}_v) / r_v^2$ (note that for `lin`, $r_{\text{lin}}^2 \le 121 < 128$, so
       $\tilde{\mathcal{B}}_{\text{lin}}$ can span the entire restricted operator space — report $\dim(\tilde{\mathcal{B}}_v)$
       and $r_v^2$ explicitly).
   - *Interpretive guard (per [architecture math review](architecture-math-review.md)):* descriptive measurements of
     AdamW-trained states, not a test of an explicit nuclear-norm objective.

---

### Block C — Column reads of the forward relation (`Mᵀ` / `Qᵀ`) and combinator proposer cost (B3a)

#### C1. Column reads of the forward relation (`cf ↔ cb` swap and `Qᵀ`)

- **Fixed by construction (sanity check, not converse generalisation) [derived]:** Swapping the forward and backward
  halves of `View.kcode` ($c_f \leftrightarrow c_b$) maps $M_{v,r,k} \mapsto M_{v,r,k}^\top$, so
  $L_r^{\text{swap}}(j, i) = L_r(i, j)$ identically (and $S_r^{\text{swap}} = S_r^\top$ for `Snap.Qᵀ`). Therefore
  `heads-all` column-read accuracy is simply the forward predictions read by column instead of row and tests **no
  converse generalisation**. Verify $\max_{r, i, j} |L_r^{\text{swap}}(j, i) - L_r(i, j)| < 10^{-5}$ (and same for
  `Snap`) as a sanity check.
- **What is empirical here (all 10 checkpoints, all 26 relations):**
  1. **Backward proposer selectivity ($b_-$) and recall:** Using `B2-major` on $M_{v,r,k}^\top$ and transposed
     `Snap.Qᵀ` (`plain-co`, `noisy-co`) with `sc > 0` and `sc > 0 + 2 retries`, measure **backward candidate count
     $|C^{-1}(j)|$** (mean/median/p95/max per family), backward `Snap` recall relative to backward `heads-all`, and
     column-read `veto` / `fallback` / `snap-critic` accuracy — reported on both the full graph and restricted to
     strictly untold forward entries ($i \notin S_r$), highlighting asymmetric relations (`class/par`, `order/bin`,
     `order/gauss`).
  2. **Reversed multi-hop chains ($f = 0.8$):** Evaluate reversed sequences $(r_L^\top, \dots, r_1^\top)$ using
     `heads-all`, `B2-major` (on $M^\top$), and transposed `snap-critic` (`plain-co`, `noisy-co`), with **explicit
     ground truth**:
     - **Reversed map chains ($L = 8$):** Start from the ground-truth forward endpoints $s_8 = (R_{r_8} \circ \dots
       \circ R_{r_1})(s_0)$; since every map is a bijection, the ground-truth image at depth $L$ under
       $(R_{r_1}^\top \circ \dots \circ R_{r_8}^\top)(s_8)$ equals $s_0$ identically at every intermediate hop.
     - **Reversed set chains ($L = 3$):** Start from `starts['set']` (the same singleton start entities used by `v3`)
       and evaluate the reversed relation sequence $(R_{r_3}^\top, R_{r_2}^\top, R_{r_1}^\top)$, with ground truth at
       each hop $t \in \{1, 2, 3\}$ defined explicitly as the **image under the composed relational converse**
       $(R_{r_{4-t}}^\top \circ \dots \circ R_{r_3}^\top)(i)$ (note: for two-map unions, the composed converse image
       from $s_3$ is a superset of $s_0$, not equal to $s_0$, so defining ground truth directly as the composed converse
       image gives an exact hop-by-hop target mirroring `MI.run_chain`).
     - Report backward depth-8 map exact, depth-3 set F1, critic FA/FR, and d1 backward pair checks/row.

#### C2. Propose-then-verify combinator cost check (`∩`, `∪`, `T \ R`)

- **Fixed by construction (cut from empirical accuracy claims):** Full complement $\neg R$ ($\ell_r \le 0$) is exact on
  a row iff $R$ is exact (record the count of exact $\ell_r(i, j) = 0$ ties in `float64` as a one-line sanity check
  only). On `heads-all`, $\min(\ell_{r_1}, \ell_{r_2}) > 0$ and $\max(\ell_{r_1}, \ell_{r_2}) > 0$ are completely
  determined by the base relations' errors on the same rows.
- **Empirical measurement (proposer cost & recall under combinators, $f = 0.8$ on seeds 551–555):**
  Compare `B2-major`, `plain-co` (`sc > 0 + 2 retries`), and `noisy-co` (`sc > 0 + 2 retries`) against `heads-all` on a
  fixed suite of relation pairs (untold rows $i \in \bar{S}_{r_1} \cap \bar{S}_{r_2}$), reporting **verifier pair
  checks per row** and **any recall/exact gap vs. `heads-all`**:
  - **Intersections (`R₁ ∩ R₂`):** `(20, 21)` (`class/lin ∩ class/par`), `(24, 25)` (`order/bin ∩ order/gauss`),
    `(22, 20)` (`ball/r1 ∩ class/lin`), `(23, 24)` (`ball/r2 ∩ order/bin`), `(0, 23)` (`perm/map ∩ ball/r2`),
    `(4, 24)` (`parity/map ∩ order/bin`), `(12, 17)` (`perm` unions), `(13, 15)` (`parity` unions), `(14, 16)` (`cond`
    unions). Propose from $\arg\min(|C_1(i)|, |C_2(i)|)$ and also from fixed first operand $C_1(i)$; verify
    $\min(\ell_{r_1}, \ell_{r_2}) > 0$.
  - **Cross-family unions (`R₁ ∪ R₂`):** `(0, 4)`, `(0, 8)`, `(4, 8)`, `(22, 0)`, `(20, 21)`. Propose
    $C_1(i) \cup C_2(i)$; verify $\max(\ell_{r_1}, \ell_{r_2}) > 0$.
  - **Relative / sort-restricted difference (`T \ R`):** `(24, 25)`, `(20, 21)`, `(23, 22)`, `(23, 0)`. Propose
    $C_T(i)$; verify $\ell_T > 0 \land \ell_R \le 0$.

---

### Block D — Monotone fixed-point closure (`R*`) audit (B3b)

#### Algorithm & structural properties **[derived]**

For any fixed deterministic per-node hop operator $\operatorname{Hop}_r$, naive monotone iteration
$S_{t+1} = S_t \cup \operatorname{Hop}_r(S_t)$ is algebraically identical to **semi-naive frontier BFS** (Bancilhon
1986 **[search summary]**):

$$S_0 = \{i\},\quad \Delta_0 = \{i\}; \qquad
  \Delta_{t+1} = \Bigl(\bigcup_{u \in \Delta_t} \operatorname{Hop}_r(u)\Bigr) \setminus S_t,\quad
  S_{t+1} = S_t \cup \Delta_{t+1},$$

stopping at $\Delta_{t+1} = \emptyset$.

- **Fixed by construction (sanity checks):**
  1. Termination is guaranteed in $\le n - 1$ strict expansions plus one certifying step ($\Delta_{t+1} = \emptyset$).
  2. `B2-major`'s closures equal `heads-all`'s closures identically.
  3. Because the heads verify every `snap-critic` candidate, `snap-critic` closures can **only lose edges** relative to
     `heads-all`, never add them; closure F1 of `snap-critic` against `heads-all` therefore measures only edges missed
     by `Snap` (while against ground truth $R_r^*$, both `heads-all` and `snap-critic` can inherit false-positive or
     false-negative edges from the heads).

#### Measurements ($f = 0.8$, seeds 551–555)

1. **Ground-truth closure triviality screen (computed and reported first):**
   Compute the true $|R_r^*(i)|$ and true closure depth distribution across all $n$ starts for all 26 relations.
   Flag relations whose true closure is nearly trivial ($|R_r^*(i)| \ge 0.95 n$ — expected for `class`, `ball`, and
   most two-map unions). Highlight the **informative families**: **bijective maps (`rels 0–11`)** (finite permutation
   cycles, where a single dropped edge breaks the cycle) and **`order` (`rels 24–25`)** (strict transitive orders, where
   true closure depth is 1 and any depth $> 1$ diagnoses a transitivity-breaking error edge).
2. **Full untold-start closure audit (all 205 untold starts × 26 relations × 5 seeds):**
   Using the exact per-node adjacency lists already evaluated across all $n = 1{,}024$ nodes for `heads-all`,
   `B2-major`, `snap-critic/plain-co`, and `snap-critic/noisy-co`, run frontier BFS from every untold source and report
   per family (separating informative vs. near-full-graph relations):
   - termination rate (100% sanity check) and iteration depth distribution;
   - exact closure match & F1 against ground truth $R_r^*(i)$ and missed-edge gap against `heads-all`;
   - on bijective maps (`rels 0–11`): broken-cycle rate ($S_\infty \subsetneq R_r^*(i)$) vs. cycle-merge rate
     ($S_\infty \not\subseteq R_r^*(i)$);
   - total node expansions and verifier pair checks per closure.
3. **Live-execution timing check:** Time live frontier BFS (calling the hop operator on $\Delta_t$ directly, no
   precomputed adjacency table) on 16 deterministic untold starts across 6 informative relations (`0, 4, 8, 12, 24, 25` —
   maps, a union, and orders; 1 warmup + 3 timed repeats).

---

### Block E — Testing the `noisy-co` 51-row branch-spreading hypothesis

Evaluated on the 5 `f = 0.05` checkpoints (`seeds 551–555`), untold `perm/map` rows (`rels 0–3`), directly testing the
`[hypothesis]` recorded in [memory-interface-v6-interface-contract.md](memory-interface-v6-interface-contract.md):

- Identify every untold `perm/map` ground-truth answer $(i, j^*)$ that the **heads accept** ($\ell_r(i, j^*) > 0$) but
  **`noisy-co` with `veto` misses** ($s^{\text{noisy}}_r(i, j^*) \le 0$).
- For each such missed answer (and, for comparison, on `noisy-co` hits and on `plain-co` on the same rows plus
  `plain-co`'s own `veto` misses):
  - record the winning snap branch $k^* = \arg\max_k s^{\text{snap}}_{\text{lin}, r, k}(i, j^*)$ on the linear view;
  - record that branch's told-row answer share, total live branches (`LIVE_SHARE = 0.05`) for relation $r$, and branch
    entropy $-\sum_k p_k \log p_k$;
  - record the snap logit $s^{\text{snap}}_r(i, j^*)$, winning branch score $s^{\text{snap}}_{\text{lin}, r, k^*}(i, j^*)$,
    and rank of $j^*$ (whether $j^*$ is top-1 or within top-8, explaining recovery under `fallback`);
  - check whether `noisy-co` misses concentrate specifically on relations/branches with fragmented win shares (3–4 live
    branches) relative to `plain-co` (1–2 live branches).

---

## 4. How the measurements will be used (no automatic architecture decisions)

This diagnostic records measurements to **inform the user's decisions**; it does **not** trigger any architecture swap
or adopt any symbolic mechanism:

- **Proposer comparison (Block A):** Reports $|C(i)|$ and measured wall cost of `B2-union`, `B2-major`, `B2-inter`,
  `plain-co`, and `noisy-co` side by side. Whether to keep a co-trained `Snap` or compile $M_{v,r,k}$ directly is the
  user's decision. *(Note: any training-time savings from dropping `Snap` are unmeasured here, because the interface
  contract timed heads and both snaps together.)*
- **Combinators & closure (Blocks C, D):** Script-applied `min`/`max` readouts and the novelty-stopped frontier BFS
  loop are **external readout diagnostics** over the saved neural weights, not proposed system components. Whether any
  readout combinator or stopping mechanism belongs inside the target architecture (versus requiring a purely neural /
  learned mechanism, as sought in earlier controller studies) remains the user's ruling.
- **`noisy-co` diagnosis (Block E):** Reports whether branch fragmentation accounts for `noisy-co`'s 51-row `veto`
  losses, informing whether `noisy-co` (e.g., with smaller or data-scaled noise) should stay in active study.

---

## 5. Prior work

Shared entries are recorded in
[prior work](prior-work.md#zero-training-head-query-proposers-effective-rank-and-semi-naive-closure-2026-11-28).
Summary for this design:

- **Head-query threshold proposer (B2 / B2-major):** Safe threshold pruning — established precedents are **Fagin's
  Threshold Algorithm** and **WAND / MaxScore** **[familiar]**. Theory **[derived]** guarantees 100% recall relative to
  `heads-all`, but does **not** bound $|C(i)|$. The most obvious **cheaper / direct baseline** on a dense scan is
  **`heads-all` itself**, which evaluates the same $O(V K n d)$ inner products without candidate gathering (while
  `B2-major` cuts dense scan views from 2 to 1 when $\max_v w_{rv} > \frac{1}{2}$). Known failure mode: loose biases
  or near-0.5 view weights inflating $|C(i)| \to n$.
- **Effective rank & variational nuclear norm (B1, B4):** Effective rank $\operatorname{erank}$ (Roy & Vetterli 2007
  **[search summary]**), stable rank **[familiar]**, and variational nuclear norm for matrix factorisations (Rennie &
  Srebro 2005 **[read, via math review]**). Per [architecture math review](architecture-math-review.md), the variational
  identity applies to explicit L2 minimisation of stacked vectorised operators, **not** to AdamW with decoupled weight
  decay (Loshchilov & Hutter 2019 **[abstract, via math review]**).
- **Transpose-tied column reads & Boolean combinators (B3a):** **RESCAL-style bilinear models** read inverse relations
  as $M^\top$ **[familiar]**, as do transpose-tied bilinear embeddings (SimplE, Kazemi & Poole 2018 **[familiar, prior
  work]**); relational algebra combinators follow Tarski & Givant 1987 **[familiar]**. Exact score transposition
  $L_r^{\text{swap}} = L_r^\top$ is algebraic; only backward proposer cost/recall and reversed chain execution are
  empirical.
- **Monotone fixed-point closure (B3b):** Knaster–Tarski least fixed point on finite powersets **[familiar]** executed
  via semi-naive differential evaluation / BFS frontier expansion (Bancilhon 1986 **[search summary]**). Guaranteed to
  terminate on any fixed per-node graph; known failure mode is single-edge errors breaking cycles or merging components
  relative to ground truth.
- **Novelty:** Nothing new as a method; this is an internal checkpoint audit verifying algebraic bounds B1–B4 and
  proposer/branch diagnostics on saved `v6` states.

---

## 6. Theoretical complexity, storage, and computation reporting

Per [computation reporting](computation-reporting.md), scientific outputs and nondeterministic timings are written to
separate files:
- Scientific JSON (deterministic): `reports/memory-interface-v6-checkpoint-diagnostics.json.gz`
- Runtime JSON (nondeterministic timing): `reports/memory-interface-v6-checkpoint-diagnostics-runtime.json`

### 6.1 Theoretical time complexity (per checkpoint; $n=1024, R=26, V=2, K=4, H=64, d=64$)

| Phase | Algorithm | Asymptotic time | Estimated MACs / ops (per checkpoint) |
|---|---|---|---|
| **Compile $M_{v,r,k}$** | Exact contraction $\sum_h (c_f B_h + c_b B_h^\top)$ | $O(V R K H d^2)$ once | $\approx 1.09 \times 10^8$ MACs (one-time) |
| **Block A — dense proposer scan** | Exact GEMM $q = M E_{\text{src}}$, $s = q E^\top$ | $O(V_{\text{act}} K (d^2 + n d))$ per source | $\approx 5.6 \times 10^5$ MACs/source ($V_{\text{act}} = 2$), half for `B2-major` |
| **Block A — verifier scoring** | Pair checks on $C(i)$ via `View.logits(r, src, cand)` | $O(V K d |C(i)|)$ per source (with compiled $M$) | $\approx 512 \cdot |C(i)|$ MACs/source |
| **Block B — code SVDs** | Full `float64` SVD of $E_v$ ($1024 \times 64$) + told source/target submatrices | $O(V n d^2 + V R \min(|S|, d) |S| d)$ | $\approx 4 \times 10^8$ FLOPs |
| **Block B — operator SVDs** | Full `float64` SVD of $624$ raw ($64 \times 64$) + $624$ restricted ($r_v \times r_v$) + stacked $X, \tilde{X}$ + basis QR/SVD | $O(V R K d^3 + V d^2 (R K)^2 + V d^2 (2H)^2)$ | $\approx 4.5 \times 10^9$ FLOPs |
| **Block C — column reads, reversed chains & combinators** | Full-matrix sanity check + backward proposer hops + reversed chains (3 proposers) + combinator cost pass | $O(R n^2)$ + chain hops + combinator queries | Dominated by forward + reversed chains |
| **Block D — closure (exact audit + live timing)** | Exact frontier BFS on precomputed $n$-node adjacency + live BFS timing (16 starts × 6 rels × 3 repeats) | $O(R \cdot 205 \cdot (n + |E_r|))$ + live hop cost | Exact BFS < 1 s/checkpoint; live timing ~10–30 s |
| **Block E — `noisy-co` 51-row audit** | Branch-score lookup on `perm/map` untold rows (4 rels × 5 checkpoints) | $O(4 K n d)$ per checkpoint | Negligible (< 1 s total) |

### 6.2 Storage accounting

- **Persistent checkpoint on disk (retained input):** `9.16 MB` per checkpoint (`91.6 MB` total for 10 checkpoints),
  `float32`:
  - Heads (`lin` + `nl`): $B$ (`2.10 MB`), `kcode` (`0.11 MB`), encoders + `kbias` + `w` (`0.05 MB`), `z` buffer
    (`0.08 MB`) $\implies$ **`2.34 MB`**.
  - One `Snap` arm (`plain-co` or `noisy-co`): $Q$ (`3.41 MB`) + `b` + `w` $\implies$ **`3.41 MB`** per arm (`6.82 MB`
    for both arms stored in the checkpoint).
- **Compiled head operators (derived state):** Pre-materialising $M_{v,r,k}$ takes **`3.41 MB`** (`float32`), matching
  one `Snap` arm, with zero extra training parameters or optimiser state.
- **Peak temporary workspace:** Per-relation `float64` score tensor ($1024 \times 1024 \times 8\text{ B} = 8.4\text{ MB}$)
  plus stacked SVD workspace ($4096 \times 104 \times 8\text{ B} = 3.4\text{ MB}$). Peak GPU VRAM $< 0.5\text{ GB}$;
  peak CPU RSS $< 1.5\text{ GB}$.
- **No raw training samples or replay buffers** are stored beyond the deterministic world seed and `z` buffer.

### 6.3 Timing protocol, revised runtime estimate, and inherited costs

- **Short inference / live-closure timings** (Block A single-hop scan+verify latency and Block D live frontier BFS):
  1 warmup pass followed by `R_rep = 5` (Block A) / `R_rep = 3` (Block D) timed repeats with explicit
  `torch.cuda.synchronize()` when on CUDA, reporting median and min–max/IQR, disclosing whether $M$ materialisation,
  candidate gathering, and host transfers are included.
- **Whole-run phase timings:** Wall seconds, process CPU seconds, peak RSS (KiB), peak CUDA bytes, device, dtype,
  PyTorch/BLAS/thread counts, git revision, dirty status, and runner + checkpoint SHA-256s in `-runtime.json`.
- **Expected total runtime (revised estimate):** **~15–40 minutes wall on one GTX 1650** (single unshared worker). One
  unshared `interface-contract` chain pass took `76–90 s` on GPU, and this diagnostic runs 2 new `B2` chain arms
  (`B2-union`, `B2-major`) plus reversed chains for 3 proposers (`B2-major`, `plain-co`, `noisy-co`) plus `heads-all`
  across 5 `f = 0.8` checkpoints, in addition to SVDs, combinators, and live closure repeats. *(Using pre-materialised
  $M_{v,r,k}$ in chain candidate scoring can speed up the verifier path; measured wall times will be reported directly,
  not extrapolated.)* An `EV_SMOKE=1` mode (1 checkpoint `f0.8-s551` + `f0.05-s551`, reduced chains/repeats) verifies
  mechanics before the full run.
- **Inherited training/selection cost (not re-incurred here):** `memory-interface-v6-interface-contract` took `26,570 s`
  wall (`51,262` worker CPU s) on GTX 1650 to produce these 10 checkpoints (plus upstream pilot/heads-contract costs
  recorded there).

---

## 7. User decisions (confirmed 2026-11-28) & layout

1. **Sequence:** Adopted [architecture and next directions §5](architecture-and-next-directions.md#5-practical-sequence-once-interface-contract-finishes)
   as the post-`v6` sequence.
2. **Scope of Blocks C2 and D:** Confirmed strictly as external diagnostics over the saved neural weights (not as
   proposed symbolic system components).
3. **Block E (`noisy-co` 51-row branch-spreading check):** Confirmed included in this run.

- Runner: `experiments/memory_interface_v6_checkpoint_diagnostics.py` (verified in `EV_SMOKE=1` before the full
  10-checkpoint run).
- Reports: `reports/memory-interface-v6-checkpoint-diagnostics.json.gz` and
  `reports/memory-interface-v6-checkpoint-diagnostics-runtime.json`.

---

## Results (ran 2026-11-28)

All 10 frozen checkpoints (`f0.05` and `f0.8`, seeds 551–555; every checkpoint SHA-256 verified against the interface
contract report; `CompiledView` matched `SP.View` to `0.0e+00` on all 10 checkpoints). Ran on CPU (`torch 2.14.1+cpu`,
1 thread) in **667.5 s wall** (**676.2 s CPU**, peak RSS `1,832 MiB`) at revision `c5e8ffd` (dirty: untracked smoke
reports and new runner).
- Scientific JSON: `reports/memory-interface-v6-checkpoint-diagnostics.json.gz` (uncompressed SHA-256:
  `9785b8eed8f52558d1f6bdcdfaba16c613edb92300f6a10d6b13d43610fbf5a9`).
- Runtime JSON: `reports/memory-interface-v6-checkpoint-diagnostics-runtime.json`.

### Block A — Head-query threshold proposers (`B2`) vs. `Snap`

- **Sanity checks (fixed by construction):** Across all 10 checkpoints and all 26 relations, **`0` missed `heads-all`
  positives** for `B2-union`, `B2-major`, and `B2-inter` — even at **$\varepsilon = 0$** (identical results at
  $\varepsilon = 10^{-4}$; zero float32 rounding misses). Verified single-hop accuracy and `f = 0.8` chain accuracy
  matched `heads-all` with `0.0` discrepancy.
- **Single-hop candidate counts $|C(i)|$ (untold rows, 5-seed mean):**
  `/crit` adds 2 retries per row to the snap's positives, so `/pos` is the like-for-like selectivity comparison against
  `B2`; `/crit` is included alongside it because the chain and combinator checks use `/crit`.

| family | f=0.05 `B2-union` | `B2-major` | `B2-inter` | `plain/pos` | `noisy/pos` | `plain/crit` | `noisy/crit` | f=0.8 `B2-union` | `B2-major` | `B2-inter` | `plain/pos` | `noisy/pos` | `plain/crit` | `noisy/crit` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `perm/map` | 2.19 | 1.68 | 1.57 | 2.27 | 2.73 | 4.27 | 4.73 | 1.00 | 9.74 | 1.00 | 1.00 | 1.00 | 3.00 | 3.00 |
| `perm/set` | 8.66 | 3.35 | 3.21 | 5.61 | 3.30 | 7.61 | 5.30 | 2.00 | 15.08 | 2.00 | 2.00 | 2.00 | 4.00 | 4.00 |
| `parity/map` | 7.69 | 7.36 | 5.33 | 4.90 | 3.29 | 6.90 | 5.29 | 4.44 | 1.50 | 1.00 | 3.80 | 3.21 | 5.80 | 5.21 |
| `parity/set` | 39.81 | 23.08 | 19.28 | 9.11 | 11.34 | 11.11 | 13.34 | 16.40 | 2.02 | 2.02 | 7.62 | 6.86 | 9.62 | 8.86 |
| `cond/map` | 5.13 | 4.67 | 4.00 | 3.10 | 3.07 | 5.10 | 5.07 | 1.00 | 9.88 | 1.00 | 1.01 | 1.01 | 3.01 | 3.01 |
| `cond/set` | 30.48 | 18.89 | 14.38 | 10.07 | 9.48 | 12.07 | 11.48 | 2.76 | 10.88 | 2.00 | 3.92 | 2.00 | 5.92 | 4.00 |
| `class/set` | 524.03 | 512.22 | 512.11 | 511.97 | 512.00 | 513.97 | 514.00 | 512.00 | 512.05 | 512.00 | 512.00 | 512.00 | 514.00 | 514.00 |
| `ball/set` | 38.29 | 33.50 | 33.50 | 33.56 | 33.53 | 35.56 | 35.53 | 33.50 | 42.19 | 33.50 | 33.50 | 33.50 | 35.50 | 35.50 |
| `order/set` | 528.86 | 530.75 | 522.07 | 506.20 | 504.38 | 508.20 | 506.38 | 515.18 | 515.29 | 514.14 | 513.46 | 513.49 | 515.46 | 515.49 |
| **overall** *(dominated by class/order)* | 95.02 | 90.02 | 87.94 | 85.13 | 84.82 | 87.13 | 86.82 | 84.95 | 88.17 | 82.59 | 83.84 | 83.44 | 85.84 | 85.44 |
| **recall vs heads** | 1.0000 | 1.0000 | 1.0000 | 0.9601 | 0.9576 | 0.9627 | 0.9603 | 1.0000 | 1.0000 | 1.0000 | 0.9998 (364 miss) | ≥ 0.9999 (271 miss) | ≥ 0.9999 (37 miss) | ≥ 0.9999 (26 miss) |

- **Like-for-like selectivity (`/pos`) vs. full recall:**
  - At `f = 0.8`, `B2-inter` **ties** `Snap /pos` on `perm/map` (`1.00`), `perm/set` (`2.00`), `cond/map` (`1.00` vs.
    `1.01`), `class` (`512.0`), `ball` (`33.5`), and `order` (`514.1` vs. `513.5`), and is tighter specifically on
    **`parity`** (`1.00` vs. `3.21–3.80` maps; `2.02` vs. `6.86–7.62` sets) and on `plain-co`'s collapsed **`cond/set`**
    (`2.00` vs. `3.92`; `noisy-co /pos` ties at `2.00`).
  - At `f = 0.05`, **`Snap /pos` is more selective than `B2-inter`** on `parity` (`3.29–4.90` vs. `5.33` maps;
    `9.11–11.34` vs. `19.28` sets), `cond` (`3.07–3.10` vs. `4.00` maps; `9.48–10.07` vs. `14.38` sets), and `order`
    (`504.4–506.2` vs. `522.1`), while `B2-inter` is tighter on `perm/map` (`1.57` vs. `2.27–2.73`) and `perm/set`
    (`3.21` vs. `3.30–5.61`).
  - What `B2` primarily gains over `Snap` is **full recall** (avoiding `Snap`'s `0.96` recall at 51 rows and eliminating
    the 2-retry overhead per row), not uniform selectivity dominance.
  - Between the `B2` variants at `f = 0.8`: `B2-union` leaks on `parity` (`4.44` / `16.40`) via the inactive `lin` view
    ($w_{\text{lin}} \approx 0.01$); `B2-major` suppresses `lin` on `parity` (`1.50` / `2.02`) but loosens on
    `perm`/`cond` (`9.74–15.08`) where both views succeed and $w_{\text{maj}} \approx 0.5\text{–}0.6$ makes
    $\log(2 w_{\text{maj}} - 1)$ negative; `B2-inter` takes the tighter bound on every relation.
- **Forward chains at `f = 0.8` (5-seed mean [min–max]):**
  *(Note: `snap-critic` adds 2 retries per row, which accounts for most of the `1.98` vs. `3.63–3.79` map d1 difference.)*

| arm | map d8 exact *(sanity for B2)* | set d3 F1 *(sanity for B2)* | map d1 checks/row | set d1 checks/row |
|---|---:|---:|---:|---:|
| `heads-all` | 1.0000 | 0.9995 | 1024.00 | 1024.00 |
| `b2-union` | 1.0000 | 0.9995 | 1.98 [1.00–3.71] | 7.37 [4.49–11.26] |
| `b2-major` | 1.0000 | 0.9995 | 7.33 [5.25–9.81] | 9.32 [4.52–14.55] |
| `snap-critic/plain-co` | 1.0000 | 0.9997 | 3.79 [3.01–4.92] | 6.46 [4.34–9.32] |
| `snap-critic/noisy-co` | 1.0000 | 0.9997 | 3.63 [3.01–4.78] | 5.78 [4.40–7.74] |

  *(Note: `b2-inter` was not wired as a separate chain arm; based on single-hop counts, its parity set count is `2.02`
  vs. `b2-union`'s `16.40` and `snap-critic`'s `8.86–9.62`.)*
- **Measured CPU latency (`f0.8-s551`, 1 thread) — no wall-time win at $n = 1{,}024$:**
  - *Single-hop microbenchmark* (128 untold sources × 26 rels, 1 warmup + 5 repeats): one-time `compile_M` = `6.2 ms`;
    `b2-major` scan+verify `0.273 s` (`[0.258–0.276]`), `b2-union` scan+verify `0.323 s` (`[0.322–0.325]`),
    `heads-all_compiled` `0.389 s` (`[0.387–0.396]`), `snap-critic/plain-co` scan+verify `0.532 s` (`[0.505–0.548]`).
    This gap reflects an **implementation asymmetry**, not a dense-scan algorithmic win: `heads-all_compiled` runs
    `float64` `LogMixture` softplus over all $n$ keys, whereas `B2` thresholds in `float32` and mixes only the
    filtered candidates (and `B2-major` skips the second view's scan).
  - *Live closure timing* (Block D, 6 informative rels × 16 starts, 1 warmup + 3 repeats): **`heads-all` is fastest**
    at `73.4 ms/closure` against `b2-major` (`115.7 ms`), `b2-union` (`130.2 ms`), and `snap-critic/plain-co`
    (`191.8 ms`). At $n = 1{,}024$, neither proposer establishes a dense-scan wall-time gain over `heads-all`.

### Block B — Code ranks, told-source nullspaces, and operator spectra (5-seed means)

- **Code ranks & told-source nullspace (B1):**
  - `lin`: `rank_1e5 = 11` on all 10 checkpoints (`erank = 10.90` at 51, `10.83` at 819). Told-source nullspace gap is
    `0.00` (max `0`) at both 51 and 819 rows (`untold_orth_energy = 0.0000`), matching the pre-run prediction.
  - `nl`: `rank_1e5 = 64` on all 10 checkpoints (`erank = 39.95` at 51, `36.76` at 819). Once $\operatorname{rank}(E_{\text{nl}}) = 64$,
    the `13`-dim told-source gap at 51 rows is fixed by dimension counting ($64 - 51$; `0.00` at 819). Empirically,
    untold code energy outside the 51 told rows is small (`0.83%`), and operators place `0.8–1.2%` (source) /
    `0.4–0.7%` (target) of Frobenius energy on that complement.
- **Unreachable entity directions (`lin`, 53 of 64 dims):** Descriptively, trained heads retain `0.2–0.3%` of Frobenius
  energy outside the final 11-dim `lin` code span on both source and target sides (`Snap`: `1.1–4.5%`). Because the
  `lin` code span moves during training and no weight-decay ablation was run, this is reported descriptively rather
  than attributed to weight decay alone.
- **Operator spectra & basis alignment (`f = 0.8`, 5-seed means; restricted $\tilde{A} = U_v^\top A U_v$):**
  - `lin` (restricted `11 × 11`, basis dim `119/121 = 98.35%`; raw ambient `128/4096 = 3.12%`):
    - heads: `op_res` (`erank = 6.11`, `srank = 1.51`, `fro = 284.9`), `stacked_res` (`erank = 42.4`);
    - `plain-co` / `noisy-co`: `op_res` (`erank = 5.25 / 5.58`, `srank = 3.80 / 3.67`, `fro = 83.3 / 93.1`),
      `stacked_res` (`erank = 48.9 / 51.7`); basis alignment `95.9–96.3%` raw / `99.8–99.9%` restricted (trivial in
      restricted space given `119/121 = 98.35%`).
  - `nl` (full `64 × 64`, basis ambient ratio `128/4096 = 3.12%`):
    - heads: `op_res` (`erank = 18.96`, `srank = 1.85`, `fro = 445.2`), `stacked_res` (`erank = 42.2`);
    - `plain-co` / `noisy-co`: `op_res` (`erank = 14.14 / 14.60`, `srank = 4.27 / 4.47`, `fro = 95.9 / 101.7`),
      `stacked_res` (`erank = 52.8 / 55.4`); basis alignment is `85.5%` / `85.9%` at `f = 0.8` (`54.0%` / `50.7%` at
      `f = 0.05`). *Caveat:* the `3.12%` figure is an isotropic random-subspace ratio, not a data-matched null; any two
      operators trained on the same entity codes $E_{\text{nl}}$ share data directions, so a data-matched null (e.g.,
      128 random outer products $E_j E_i^\top$) would be needed to quantify alignment beyond shared data geometry.

### Block C — Column reads (`Mᵀ` / `Qᵀ`), reversed chains, and combinator cost

- **Sanity checks (fixed by construction):**
  - `kcode` swap matches $M^\top$ to `0.00e+00`; $L^{\text{swap}}$ matches $L^\top$ within float32 GEMM reassociation
    (`max = 2.44e-4` heads, `3.43e-5` snaps); exact `float64` zero-ties = `0` across all 5 seeds (~136M entries).
  - Strictly-untold-column `perm/map`, `class/par`, and `order/bin` at `f = 0.8` (`1.000`), reversed `f = 0.8` chain
    accuracy for `heads-all` and `B2` (`1.0000` map d8, `0.9995` set d3), and `B2-union`'s `0.0000` combinator exact
    gap all follow directly from exact `f = 0.8` forward heads plus `B2` full recall.
- **Empirical backward proposer counts (`b_-`) and reversed chains at `f = 0.8`:**
  - Overall `b_-`: `heads-all = 82.38`, `b2-union = 84.76`, `b2-major = 88.02`, `plain-co/crit = 85.70`,
    `noisy-co/crit = 85.32` (recall `≥ 0.99999`).
  - Reversed `f = 0.8` chains (composed-converse ground truth): `snap-critic` holds `1.0000` map d8 / `0.9997–0.9998`
    set d3; d1 backward checks/row are `2.06` (`b2-union`), `3.83` (`plain-co/crit`), `3.74` (`noisy-co/crit`), `6.86`
    (`b2-major`) on maps, and `8.93` / `7.85` / `6.36` / `7.79` on sets (again, `Snap` counts include 2 retries/row).
- **Combinator proposer cost (C2 at `f = 0.8`, `min_card` / `union_cand` / `sort_T`):**
  - `B2-union` runs `2–22` pair checks/row on sparse/mixed pairs against `heads-all`'s `2,048` (e.g.,
    `perm_map ∩ ball2`: `2.0` vs. `Snap /crit`'s `6.0`, where 4 of the 6 come from 2 retries × 2 relations;
    `cond_u1 ∩ cond_u2`: `4.0` vs. `8.0`; `ball1 ∩ class_lin`: `22.0` vs. `26.0`; `perm ∪ cond` map: `4.0` vs. `12.0`).
  - `Snap /crit` matches `heads-all` (`+0.0000`) on 17/18 pairs, losing `−0.0045` on `order_bin ∩ order_gauss`.

### Block D — Monotone fixed-point closure (`R*`, `f = 0.8`)

- **Ground-truth triviality screen (`|R*| ≥ 0.95 n`):**
  - Always trivial (5/5 seeds): unions `12, 13, 15, 18`, `class/par` (`21`), `ball` (`22, 23`).
  - Trivial on 4/5 seeds: unions `14, 16, 17, 19`, `class/lin` (`20`).
  - Always non-trivial (0/5 trivial): all 12 bijective maps (`0–11`; mean cycle depth `16.8` for `perm`, `11.9` for
    `cond`, `166.4` for `parity` with max `503`) and both strict `order` relations (`24, 25`; true depth `1.0`).
- **Sanity checks vs. empirical closure gaps (`f = 0.8`, 26,650 closures/operator across 5 seeds):**
  - **100% termination** across all operators; `B2-union` and `B2-major` match `heads-all` `1.0000` identically.
  - **All 12 bijective maps (`perm`, `parity`, `cond`):** `1.0000` exact closure (`0.0000` broken/merged cycles) across
    all 5 seeds and all verified operators. *Sanity check only:* because every per-node map hop is already exact at
    `f = 0.8`, every cycle closes exactly by construction (regardless of cycle length). Testing closure robustness
    under imperfect hops requires `f = 0.05`, which was not run here.
  - **`order/set` (transitive, true depth = 1):** `heads-all`/`B2` gets `0.9902` exact closure (`1.0000` F1), with
    `0.44%` of starts exceeding depth 1; `snap-critic` drops to `0.9859` (`plain-co`, `0.93%` depth $> 1$, `0.9946` vs.
    `heads-all`) and `0.9873` (`noisy-co`, `0.88%` depth $> 1$, `0.9956` vs. `heads-all`) from rare missed `order`
    edges.
- **Live BFS wall time (`f0.8-s551`, 6 informative rels × 16 starts, 1 warmup + 3 repeats, CPU):** `heads-all`
  **`73.4 ms/closure`** (fastest), `b2-major` `115.7 ms`, `b2-union` `130.2 ms`, `snap-critic/plain-co` `191.8 ms`.

### Block E — `noisy-co` 51-row branch-spreading check (`f = 0.05`, untold `perm/map`)

Because live-branch count is a property of a relation rather than a row, the primary table groups all 20
`(seed, perm/map relation)` instances across seeds 551–555 by their linear-view live-branch count:

| `lin` live branches | `noisy-co` rels | `noisy-co` veto miss rate | `plain-co` rels | `plain-co` veto miss rate |
|---:|---:|---:|---:|---:|
| 1 | 3 | **0 / 612 (0.00%)** | 9 | **0 / 1,821 (0.00%)** |
| 2 | 1 | 1 / 175 (0.57%) | 7 | 22 / 1,260 (1.75%) |
| 3 | 8 | 168 / 1,617 (10.39%) | 4 | 44 / 759 (5.80%) |
| 4 | 8 | 172 / 1,436 (11.98%) | 0 | n/a |

Pooled row-level diagnostics on untold `perm/map` ground-truth answers accepted by the heads:

| group | count [per seed] | winning `lin` branch share | rel live branches | branch entropy | mean snap logit | top-1 | top-8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `noisy-co` on `noisy-co` veto **misses** | 341 [76, 92, 59, 82, 32] | 0.441 | 3.50 | 1.08 | −1.00 | 0.707 | 0.994 |
| `noisy-co` on `noisy-co` veto **hits** | 3,499 [605, 717, 697, 738, 742] | 0.600 | 2.96 | 0.86 | +2.43 | 0.964 | 1.000 |
| `plain-co` on `noisy-co`'s 341 misses | 341 [76, 92, 59, 82, 32] | 0.876 | 1.61 | 0.32 | +2.37 | 0.982 | 1.000 |
| `plain-co` on `plain-co` veto **misses** | 66 [4, 43, 5, 1, 13] | 0.496 | 2.67 | 0.86 | −0.80 | 0.848 | 1.000 |
| `plain-co` on `plain-co` veto **hits** | 3,774 [677, 766, 751, 819, 761] | 0.827 | 1.71 | 0.37 | +3.19 | 0.992 | 1.000 |

- **Assessment:** **Consistent with the branch-spreading hypothesis at the relation level; causal link untested.**
  Relations that keep 1 live branch never miss in either arm (`0/612` in `noisy-co`, `0/1,821` in `plain-co`), and
  `99.4%` of `noisy-co`'s misses remain inside top-8 (explaining recovery under `fallback`). However, spreading is not
  the whole story — at 3 live branches `noisy-co` still misses nearly twice as often as `plain-co` (`10.39%` vs.
  `5.80%`) — and without an intervention, harder-to-fit relations at 51 rows could both split and miss. Testing a
  training-side remedy (e.g., earlier noise annealing or applying noise only where a relation needs multiple branches)
  remains the user's call.
