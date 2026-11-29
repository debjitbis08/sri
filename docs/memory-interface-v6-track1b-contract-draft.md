# Step 3 / Track 1b contract draft (rev 2): guided backtracking, utility-pruned macros, and hierarchical abstractions at $L \approx 8\text{–}20$ (REVISED AFTER AUDIT — ready for seed-520 pilot before freezing)

2026-11-29 (rev 2, revised after pre-pilot mathematical & architectural audit; **not yet frozen for confirmation**).
Follows Track 1a ([confirmation](memory-interface-v6-track1-contract.md), [51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md)),
Track 1c ([confirmation](memory-interface-v6-track1c-contract.md)), and Track 2a/2b ([Track 2a](memory-interface-v6-track2a-contract.md),
[Track 2b](memory-interface-v6-track2b-contract.md)) on top of the confirmed `views3` + `B2-inter` substrate, addressing
[architecture and next directions §3.1 & §5](architecture-and-next-directions.md).

> [!NOTE]
> **Audit revisions applied in rev 2:**
> 1. **W2a Cayley diameter fixed (verified):** base generators shrunk to `{±1, ±3, ±9, ±19}` on $\mathbb{Z}_{1024}$ (exact diameter `29`, `499` states/source at $L \ge 16$, `347` at $L \ge 20$; held-out shortcut `±37` gives augmented diameter `17`, `459` Q2 pairs with $L^*_{\text{old}} \ge 16 \land L^*_{\text{new}} \ge 10$) and `{±1, ±4, ±11, s, r·s}` on $D_{512}$ (exact diameter `25`, `415` states at $L \ge 16$, `239` at $L \ge 20$; held-out `±25` gives `275` Q2 pairs with $L^*_{\text{old}} \ge 16 \land L^*_{\text{new}} \ge 10$).
> 2. **W1 untold-row doorway learnability fixed:** entity features set to $P = 14$ (`[5-bit x, 5-bit y, 4 local NSEW passability bits]`, permuted per seed — exposing 1-step local passability only, zero global maze or split-room topology) with a mandatory seed-`520` pilot gate verifying `views3` untold F1 $\ge 0.995$ on every spatial operator at `f = 0.8`.
> 3. **Bounded memory & RBFS fixed:** replaced `C_TT ∈ {256, 512}` with `C_TT ∈ {0, 32, 64, 128}` (`3–12%` of $N$; `64` covers an entire $8 \times 8$ room), added pure $O(bL)$ **`RBFS` (`C_TT = 0`)**, and deferred the exact peak-RAM ratio bar to pilot seed `520` measurement (`|stack| + |TT|` vs. `|Open ∪ Closed|`).
> 4. **W2a bidirectional inverse-consistency & separate cost unit:** clean W2a enforces bidirectional group-inverse check (`argmax res(x, g) == z` $\land$ `argmax res(z, g⁻¹) == x`), separates W1 (`0.000` invalid) from W2a (`≤ 0.01` invalid), turns unchecked `T3_dihedral` into a free zero-retraining noisy-hop test for Q4, and logs W2a's exact expansion cost unit (`pair_net` forward passes + candidate readout inner products) separately from W1/W2b's `B2-inter` pair checks.
> 5. **Algorithmic & rule-compliance fixes:** split `greedy_l2_code` into `hill_climb` (no backtracking) + `ida_star_tt(h_l2_code)` (backtracking on raw code distance); added minimum IDA* threshold step $\delta_f \in \{0.5, 1.0\}$ and per-iteration TT clearing for soundness; capped DAVI backups at $D_{\max} = 32$ and explicitly discarded raw hindsight tables after training; added auto-selected equivalence quotient discovery (zero hardcoded relation ID) with `(entry_state, target_class)` nogoods; tightened suboptimality bars to **mean $L / L^* \le 1.15\times$** AND **$P_{90}\; L / L^* \le 1.35\times$** (plus Q2 $L_{\text{found}}/L^*_{\text{old}} < 1.0 \land L_{\text{found}}/L^*_{\text{new}} \le 1.20$); attached inline evidence tags throughout §§1–5 and primary DOIs in `docs/prior-work.md`.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Scientific questions (why Track 1b is needed and what is NOT tautological)

Track 1a confirmed uninformed bidirectional search (`bidir_pohl`) up to depth $L = 5$ **[read]**, and Track 1c confirmed non-search
AC-3/MAC, soft log-odds BP, and working-memory slates ($m \le 64$) **[read]**. Together they leave **five open scaling questions**
at horizons $L \approx 8\text{–}20$:

1. **Q1 — Exponential frontier vs. guided linear/bounded-space backtracking (and transpositions) [hypothesis]:**
   At $L \in \{8, 12, 16, 20\}$ over learned `views3` + `B2-inter` operators (W1) and Track 2b `BilinearPairNet` operators (W2a),
   how do self-supervised **operator-general distance heuristics $\hat{d}(E_u, E_b)$** (loop-erased HER vs. 1-step Bellman/DAVI
   targets) paired with **linear/bounded-space backtracking** (`ida_star_path`, `RBFS`, `ida_star_tt`, `dfbnb_tt` with
   $C_{\text{TT}} \in \{0, 32, 64, 128\}$) compare on the **quality–cost–memory–wall-time frontier** against uninformed `bidir_pohl`,
   irrevocable `hill_climb`, `ida_star_tt(h_l2_code)`, `weighted_a_star`, `beam_search`, and `bi_wa_star / MM`?
2. **Q2 — Zero-shot operator-generality without action-binding lock-in (§3.1) [hypothesis]:**
   Because $\hat{d}(E_u, E_b)$ reads **only entity codes $(E_u, E_b)$** (zero action-index inputs) **[derived]**, does it guide
   search **zero-shot** when held-out shortcut operators (`jump2_e, jump2_n` on W1; `±37` on W2a-$\mathbb{Z}_{1024}$ and `±25` on
   W2a-$D_{512}$) are revealed ONLY at test time on hard pairs whose augmented optimal length is still $L^*_{\text{new}} \in \{10, 12, 14\}$
   (from $L^*_{\text{old}} \in \{16, 20, 24\}$), beating uninformed `bidir_pohl` on the **same** augmented operator set while exploiting
   the unseen shortcuts ($L_{\text{found}}/L^*_{\text{old}} < 1.0$, $L_{\text{found}}/L^*_{\text{new}} \le 1.20$)?
3. **Q3 — Macro-operators (Minton's utility problem) vs. coarse quotient hierarchies (downward-refinement failure) [hypothesis]:**
   - *Same-space macros (Q3a):* Does dumping unpruned macros (`+64`) degrade net `B2-inter` checks via branching blowup (Minton
     1988/1990 **[search summary]**), while **per-seed MDL / empirical-utility pruning** (`≤ 12` symbolic tuples executed live via
     `B2-inter` with early-stopping on the first blocked step, selected strictly on self-supervised rollout validation pairs) cuts
     both effective depth and total `B2-inter` checks?
   - *Coarse state abstractions (Q3b):* Auto-selecting the finest non-trivial equivalence relation from the $R = 14$ bank via
     reflexivity/symmetry/transitivity probes (`1 < |V / ~| << N`, zero hardcoded relation ID), does naive top-down refinement
     (`hier_naive_no_bt`) fail on **4 deliberate split rooms** lacking the downward-refinement property (Knoblock 1994
     **[search summary]**), while **backtracking hierarchical refinement (`hier_bt_verified`, with `(entry_state, target_class)`
     nogoods)** recovers `≥ 0.98` valid solve rate at far lower cost than flat search?
4. **Q4 — Track 1c+1b intensional goal planning & noisy-hop safety [hypothesis]:**
   - *Track 1c + 1b (Q4a):* When the goal is specified **intensionally** (`same_room(c, g) ∧ north_of(d, g) ∧ east_of(e, g)`),
     $\hat{d}(E_u, E_g)$ cannot even be evaluated until Track 1c's AC-3 contracts the conjunctive goal predicate into explicit
     target codes $\{E_g : g \in D_b\}$ **[derived]**. How does `ac3_contract + guided_search` compare against
     `uninformed_goal_predicate_search` (no $E_g$ available) and `naive_dense_materialization + guided`?
   - *Noisy-hop safety (Q4b):* Tested both on W1's low-data `f_low` regime (margin-filtered $\hat{d}$ rollouts + additive margin
     step costs `1 + β softplus(-logit)`) AND on **unchecked W2a `T3_dihedral`** (free zero-`views3`-retraining noisy-hop test
     where `BilinearPairNet` has ~1.85% single-step error **[read]**), comparing unweighted `bidir_pohl` vs. margin-cost `dfbnb_tt`.
5. **Q5 — Honest negative control (expander/scrambled graph limit, §3.1) [derived, hypothesis]:**
   On `v6`'s already-saved scrambled `perm` Schreier graph (`r0..r3`, where entity codes carry negligible mutual information with
   shortest-path distance **[derived]**), verify honestly that compact state-only $\hat{d}(E_u, E_b)$ does **not** beat uninformed
   `bidir_pohl`.

---

## 2. Prior work & mandatory baselines

Prior work is surveyed in [prior work §Step 3 / Track 1b](prior-work.md#step-3--track-1b-guided-linear-space-backtracking-hindsight-distance-heuristics-macro-operators-and-coarse-abstractions-2026-11-29)
(all primary DOIs/arXiv links recorded there):
- **Linear-space backtracking:** Korf (1985, IDA*), Korf (1993, RBFS & §6 DFBnB), Zhang & Korf (1995, linear-space search performance) **[search summary]**.
- **Self-supervised distance learning:** Andrychowicz et al. (2017, HER) and Agostinelli et al. (2019, DeepCubeA / DAVI) **[search summary]**.
- **Mandatory baselines:** uninformed `bidir_pohl` (Pohl 1971), `weighted_a_star` (Pohl 1970, $w \in \{1.5, 2.0\}$), bounded-width
  `beam_search` ($W \in \{8, 16, 32\}$), bidirectional heuristic search `bi_wa_star` / `MM` (Holte et al. 2016) **[search summary]**,
  irrevocable `hill_climb` (on both $\hat{d}_\theta$ and $\|E_u - E_b\|_2$), and zero-training `ida_star_tt(h_l2_code)`.
- **Macros & hierarchies:** Minton (1988/1990), Knoblock (1994, ALPINE), Sutton, Precup & Singh (1999, Options), Ellis et al. (2021, DreamCoder) **[search summary]**.
- **Novelty statement:** Nothing in Track 1b is claimed as a novel search algorithm; this study evaluates their integration,
  failure modes, and quality–cost–memory frontiers over learned `views3` + `B2-inter` + Track 1c/2b substrates.

---

## 3. Three-world benchmark design ($L \approx 8\text{–}20$ + expander negative control)

All three worlds use $N = 1{,}024$ entities (entity IDs randomly permuted per seed) on the `views3` + `B2-inter` interface.

### World W1 — `RoomsGrid-1024` (spatial 16-room maze with dead-ends, split rooms, local affordances, and dense distractors)
- **Entity features ($P = 14$, permuted per seed):** `[5-bit x, 5-bit y, 4 local NSEW passability bits]` $\in \{\pm 1\}^{14}$.
  Reveals **only 1-step local passability** (zero global maze topology, zero doorway-to-goal layout, zero split-room identity)
  **[derived]**, ensuring untold rows at `f = 0.8` do not suffer contingent-doorway unlearnability **[read, derived]**.
  - **Mandatory seed-520 pilot gate:** verify `views3` untold F1 $\ge 0.995$ on every spatial operator at `f = 0.8` before freezing.
- **Geometry:** $32 \times 32 = 1{,}024$ grid partitioned into $4 \times 4 = 16$ rooms ($8 \times 8$ cells each) separated by walls
  with narrow doorways, PLUS:
  - **Dead-end U-shaped trap corridors** (so irrevocable `hill_climb` traps in local minima, proving backtracking is required);
  - **4 deliberate split rooms** (bisected by an internal wall with no internal passage while sharing one `same_room` class —
    breaking the downward-refinement property **[derived]**).
- **Relations ($R = 14$, `28` directed ops via `M, Mᵀ`):**
  - *Sparse spatial ops (`8` rels):* `north, south, east, west`, `diag_ne, diag_nw` (open room interiors), `jump2_e, jump2_n`
    (**held out during $\hat{d}$ training for Q2**).
  - *Abstract & constraint relations (`4` rels):* `same_room` (16-class equivalence, `deg = 64`), `same_quadrant` (4-class equivalence,
    `deg = 256`), `north_of` & `east_of` (strict orders, `deg ~ 500`, for Q4a intensional goal queries & dense-distractor selectivity).
  - *Distractor sparse ops (`2` rels):* 2 non-spatial `perm` maps (excluded in W1a spatial planning; included in W1b branching stress test).
- **Neural training (`views3` + `B2-inter`, `0` misses asserted):**
  - Clean `f = 0.8` (pilot `520` + 5 fresh confirmation seeds `561–565`);
  - Noisy `f_low` (calibrated on seed `520` to `~88–95%` single-hop F1; confirmation runs 5 seeds if wall budget $\le 2\text{ h}$,
    else 3 seeds supplemented by W2a unchecked `T3_dihedral` noisy-hop confirmation across all 5 seeds `556–560`).

### World W2a — `ModAdd-Rewrite-1024` (non-spatial algebraic rewriting on ALREADY-SAVED `views3` codes + Track 2b `BilinearPairNet`)
- **Zero `views3` retraining:** reuses saved `f = 0.8` `views3` entity code banks (`s520` pilot; `s556–560` confirmation) and Track 2b's
  `BilinearPairNet` (`T2_mod_add` on $\mathbb{Z}_{1024}$ and `T3_dihedral` on $D_{512}$, `~10 s` CPU/seed) **[read]**.
- **Verified high-diameter generator sets [derived]:**
  - **Abelian $\mathbb{Z}_{1024}$:** base `{±1, ±3, ±9, ±19}` (exact diameter **`29`**, `499` states/source at $L \ge 16$, `347` at
    $L \ge 20$); Q2 held-out shortcut **`±37`** (augmented diameter `17`, **`459`** Q2 targets/source with $L^*_{\text{old}} \ge 16 \land L^*_{\text{new}} \ge 10$).
  - **Non-abelian $D_{512}$:** base `{±1, ±4, ±11, s, r·s}` (exact diameter **`25`**, `591` states at $L \ge 12$, `415` at $L \ge 16$,
    `239` at $L \ge 20$); Q2 held-out shortcut **`±25`** (augmented diameter `13`, **`275`** Q2 targets/source with $L^*_{\text{old}} \ge 16 \land L^*_{\text{new}} \ge 10$).
- **Step verification & cost unit:**
  - *Clean W2a:* enforces **bidirectional group-inverse consistency** (`argmax res(x, g) == z` $\land$ `argmax res(z, g⁻¹) == x`),
    eliminating asymmetric `BilinearPairNet` false positives **[derived]**;
  - *Noisy W2a (Q4b free control):* runs `T3_dihedral` **without** inverse-check (`~1.85%` hop error **[read]**), comparing
    unweighted `bidir_pohl` vs. margin-cost `dfbnb_tt` (`1 + β softplus(-margin)`);
  - *Cost unit (separate from `B2-inter`):* counts `pair_net` forward passes + candidate readout inner products per expansion.

### World W2b — `v6-Perm-Expander` (honest negative control on ALREADY-SAVED `v6` `f = 0.8` checkpoints)
- Uses saved `v6` `perm` maps (`r0..r3`, 8 directed ops, $L \in \{4, 5, 6\}$) on `s520` pilot and `s556–560` confirmation to verify
  that compact state-only $\hat{d}(E_u, E_b)$ does **not** beat uninformed `bidir_pohl` on scrambled expanders **[derived, hypothesis]**.

---

## 4. Track 1b algorithms & soundness safeguards (calibrated strictly on pilot seed `520`)

### A. Self-supervised operator-general heuristic $\hat{d}_\theta(E_u, E_b)$
- **Architecture:** compact MLP on frozen normalized `[E_lin, E_nl]` codes (`[E_u, E_b, |E_u - E_b|, E_u ⊙ E_b]`, zero action-ID inputs,
  `~0.25 MB` `float32`; exact layer widths & optimizer bytes recorded after pilot).
- **Training (zero ground-truth shortest-path labels):**
  1. `d_hat_her`: $M_{\text{walk}}$ forward/converse (`M, Mᵀ`) hindsight rollouts of length `24` (margin-filtered at `logit >= tau_rollout`
     in noisy regimes), loop-erased to upper-bound targets; **raw `(u, v)` rollout tables are discarded immediately after training**
     (never retained as an $O(N^2)$ distance table).
  2. `d_hat_davi` *(primary)*: $T_{\text{davi}}$ target-network 1-step Bellman refinement rounds using ONLY `B2-inter` / `BilinearPairNet`
     1-step neighbors, **capped at $D_{\max} = 32$** (`y(u, v) = min(D_max, y_her, 1 + min_{u'} d_hat_target(u', v))`, `y(u, u) = 0`)
     so unreachable split-room / noisy pairs cannot diverge **[derived]**, testing conservative quantile loss $\alpha \in (0, 0.5)$
     in pilot to curb inadmissibility.

### B. Search & backtracking suite
1. `bidir_pohl` *(uninformed Track 1a baseline)*;
2. `hill_climb(d_hat)` & `hill_climb(h_l2_code)` *(irrevocable greedy, zero backtracking — proves dead-ends require backtracking)*;
3. `ida_star_tt(h_l2_code)` *(scaled $\|E_u - E_b\|_2$ inside the exact same backtracking engine — isolates learned HER+DAVI vs. raw code geometry)*;
4. `weighted_a_star` ($w \in \{1.5, 2.0\}$), `beam_search` ($W \in \{8, 16, 32\}$), and `bi_wa_star` / `MM` *(established best-first / beam / bidirectional heuristic baselines)*;
5. `ida_star_path` ($O(L)$ stack, `C_TT = 0`) & `RBFS` ($O(bL)$ stack, `C_TT = 0`) *(pure linear-space baselines exposing transposition re-expansions)*;
6. **`ida_star_tt`** (`C_TT ∈ {32, 64, 128}` LRU cache, **cleared at the start of every IDA* threshold iteration** for cross-iteration soundness, with **minimum threshold step `bound <- max(min_exceeded_f, bound + delta_f)`**, $\delta_f \in \{0.5, 1.0\}$, preventing continuous-$f$ thrashing **[derived]**);
7. **`dfbnb_tt`** (`C_TT ∈ {32, 64, 128}`, child ordering by $g + \hat{d}$, supporting additive margin step cost $1 + \beta \operatorname{softplus}(-\ell)$ with completeness within budget $C_{\max}$).

### C. Macros (Q3a) & auto-discovered backtracking quotient hierarchies (Q3b)
- **Q3a (Macros):** symbolic tuples `(r_{i_1}, …, r_{i_k})` ($k \in \{2..4\}$) extracted from hindsight walks, executed live via `B2-inter`
  (early-stopping on the first blocked step) counting every internal `B2-inter` step and $\hat{d}_\theta$ evaluation. Compares
  `macros_none` ($0$), `macros_unpruned` (`64`), and `macros_mdl_pruned` (`≤ 12`, greedily selected per seed strictly on self-supervised
  rollout validation pairs by positive net check reduction; selection cost included in $Q^*$).
- **Q3b (Auto-discovered quotient + backtracking):** automatically selects the finest non-trivial equivalence relation from $R = 14$
  by probing reflexivity ($\ge 0.99$), symmetry ($\ge 0.99$), transitivity ($\ge 0.99$), and $1 < |V / \sim| \ll N$ (identifying
  16-room `same_room` over 4-class `same_quadrant` and asymmetric `north_of` with zero hardcoded relation ID). Compares
  `hier_naive_no_bt` against `hier_bt_verified` (which backtracks across abstract room paths and records **`(entry_state, target_class)`**
  nogoods — never unsound `(source_class, target_class)` nogoods **[derived]**).

---

## 5. Computation reporting & amortization plan (per `docs/computation-reporting.md`)

- **Persistent state vs. temporary workspace (exact figures to be populated from pilot seed `520` before freezing):**
  - Persistent learned state: W1 `views3` (`~1.9 MB` `float32`, $R = 14$), $\hat{d}_\theta$ (`~0.25 MB` `float32`, $O(1)$ in $N$;
    exact architecture & parameter count filled post-pilot), pruned macro tuples (`< 2 KB`), quotient graph (`< 4 KB`).
  - Training-only temporary state (discarded after training): AdamW optimizer state (`2×` $\hat{d}_\theta$ params), raw hindsight
    `(u, v)` rollout buffer (explicitly discarded — exact peak bytes logged post-pilot).
  - Inference workspace: exact peak state-entry count `|stack| + |TT|` vs. `|Open ∪ Closed|` (`|TT| ≤ 128` $\implies < 8\text{ KB}$).
- **Separate cost units & FLOPs:** W1/W2b report `B2-inter` pair checks + $\hat{d}_\theta$ evals; W2a reports `pair_net` forward
  passes + readout inner products + $\hat{d}_\theta$ evals; exact per-expansion FLOP formulas and warmed-up repeated live CPU latency
  recorded in separate `-runtime.json` alongside deterministic `.json.gz`.
- **Amortization & total tuning accounting:** report `total_cost(Q) = views3_train + rollout_gen + d_hat_train + macro_select + quotient_build + Q * query_cost`,
  explicit break-even $Q^*$ vs. zero-training `bidir_pohl`, and total pilot seed-`520` selection/tuning compute.

---

## 6. Candidate pre-committed readings (to finalize after seed-520 pilot before freezing)

1. **Reading 1 — `Guided linear/bounded-space backtracking at L = 8..20 (W1 & W2a)`:**
   - `d_hat_davi` cuts heuristic MAE by `≥ 15%` vs. `d_hat_her`.
   - On W1 ($L \in \{12, 16, 20\}$) and W2a ($L \in \{12, 16, 20\}$, with inverse-consistency):
     - **`ida_star_tt` / `dfbnb_tt`** achieves **`≥ 0.98` valid solve rate** (`0.000` invalid on W1; `≤ 0.01` invalid on W2a),
       **mean $L / L^* \le 1.15\times$** AND **$P_{90}\; L / L^* \le 1.35\times$**, cuts expansion cost by **`≥ 5×`** at $L = 16\text{–}20$
       vs. uninformed `bidir_pohl`, beats `ida_star_path` by **`≥ 3×`** on expansions (transposition isolation), beats `ida_star_tt(h_l2_code)`
       cleanly (learned heuristic vs. raw code geometry), and beats irrevocable `hill_climb` (`≤ 0.50` solve rate on dead-ends);
     - Peak state-entry memory ratio vs. `weighted_a_star` / `bidir_pohl` (calibrated to realistic bar from seed-`520` pilot for
       $C_{\text{TT}} \in \{32, 64, 128\}$) + full quality–cost–RAM comparison against `RBFS`, `weighted_a_star`, `beam_search`, and `bi_wa_star / MM`.
2. **Reading 2 — `Zero-shot operator-generality (Q2), Minton macro utility (Q3a), and backtracking hierarchy (Q3b)`:**
   - *Q2:* On pairs with $L^*_{\text{old}} \ge 16$ and $L^*_{\text{new}} \in \{10, 12, 14\}$, frozen $\hat{d}(E_u, E_b)$ achieves
     `≥ 0.95` solve rate, beats `bidir_pohl` on the **same** augmented operator bank, and exploits unseen shortcuts
     (**$L_{\text{found}}/L^*_{\text{old}} < 1.0$** and **mean $L_{\text{found}}/L^*_{\text{new}} \le 1.20$**).
   - *Q3a:* `macros_mdl_pruned` cuts total `B2-inter` checks vs. `macros_none` by `≥ 20%` at $L = 16\text{–}20$ and strictly beats
     `macros_unpruned` (Minton utility effect).
   - *Q3b:* Auto-discovered quotient (`same_room`, `16` classes) causes `hier_naive_no_bt` to fail on split rooms (`solve ≤ 0.60`),
     while **`hier_bt_verified`** recovers `≥ 0.98` valid solve rate and cuts checks `≥ 3×` vs. flat guided search at $L = 16\text{–}20$.
3. **Reading 3 — `Track 1c+1b intensional goals (Q4a), noisy-hop safety (Q4b), and expander negative control (Q5)`:**
   - *Q4a:* `ac3_contract + guided_search` solves `≥ 0.98` of intensional conjunctive goal-region queries at $L = 12\text{–}16$ with
     `0.00` dense `B2-inter` materializations, beating both `uninformed_goal_predicate_search` and `naive_dense_materialization + guided`.
   - *Q4b:* Margin-filtered $\hat{d}$ + additive margin step-cost `dfbnb_tt` cuts false proofs `≥ 70%` vs. unweighted `bidir_pohl` at
     $L = 12$ with `≥ 0.85` valid proofs (on W1 `f_low` and unchecked W2a `T3_dihedral`).
   - *Q5:* On `v6-Perm-Expander`, compact $\hat{d}(E_u, E_b)$ does **not** beat `bidir_pohl` (`speedup ≤ 1.2×`).
