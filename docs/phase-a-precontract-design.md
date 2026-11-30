# Phase A Pre-Contract Design Decisions: Minimal Unknown Environment & Active Probing

**Status:** Pre-contract design decisions (revised after external review, 2026-11-30; single-seed CPU pilot v2 completed on `seed = 520` — see [phase-a-pilot.md](phase-a-pilot.md)). **Not a frozen confirmation contract; ready to freeze Contracts Phase A.1 (`581–585`) and Phase A.2 (`586–590`).**  
**Scope:** Resolves the pre-Phase-A literature review checkpoint and open design questions from [post-`v6` boundary checkpoint §5](post-v6-boundary-checkpoint.md#5-handoff-to-the-interactive-personal-intelligence-line) and [personal small intelligence direction §5–§7](personal-small-intelligence-direction.md#5-phased-roadmap-after-post-v6-closure). All primary-source literature findings are recorded in [prior work §Phase A](prior-work.md#phase-a-minimal-unknown-environments-active-probing-online-relational-updates-and-habit-suspension-2026-11-30).

Evidence tags follow [literature review](literature-review.md#search-record-and-honesty) and [prior work](prior-work.md): **[read]**, **[abstract]** (abstract/proceedings/search-summary scope), **[derived]**, **[familiar]**, **[hypothesis]**.

---

## 1. Literature Synthesis: What Prior Work Predicts & Mandates for Phase A

Our 13-search primary-source review ([prior work §Phase A](prior-work.md#phase-a-minimal-unknown-environments-active-probing-online-relational-updates-and-habit-suspension-2026-11-30)) establishes five hard architectural constraints:

1. **`R-max` / Frontier BFS is already near-optimal on unstructured graphs `[abstract, derived]`:**
   Optimism-under-uncertainty algorithms (`R-max`, Brafman & Tennenholtz 2002; $E^3$, Kearns & Singh 2002; Yamauchi 1997; Deng & Papadimitriou 1999) explore arbitrary unknown tabular graphs in near-linear steps with zero neural machinery. Therefore:
   - **Benchmark rule:** Phase A environments *must* contain generalizable cross-state relational structure (global/typed action operators, composite relations, recurring schemas, algebraic invariants, or structural isomorphism to a known world) where probing one informative `(s, a)` resolves many unvisited `(s', a')` pairs simultaneously.
   - **Mandatory baselines:** `random_walk`, `frontier_bfs / R-max`, `tabular_dyna`, and an **unstructured random-graph negative control** verifying honest parity when no transferable structure exists.
2. **Committee disagreement (BALD / QBC) beats prediction-error curiosity on the Noisy-TV trap — and `views3` already has a built-in committee `[abstract, read, derived]`:**
   BALD (Houlsby et al. 2011), QBC (Seung et al. 1992), and ensemble disagreement (Shyam et al. 2019 MAX; Pathak et al. 2019; Sekar et al. 2020 Plan2Explore) separate reducible *epistemic* disagreement from irreducible *aleatoric* noise (the **Noisy-TV trap**, Burda et al. 2019). Millidge et al. (2021) further show that Active Inference's Expected Free Energy (EFE) does not arise automatically from future Variational Free Energy; its epistemic drive is mathematically equivalent to Bayesian optimal experimental design (BALD / information gain) plus pragmatic goal utility.
   - **Architecture win:** `views3` (`lin_0, nl_0, lin_1`) already provides a zero-extra-network heterogeneous 3-view committee with certified `v3_margin_pos` (`1.0000` empirical AUROC on fresh `576–580` **[read]**) and row-level `peer_u_max` disagreement (`0.929` AUROC **[read]**).
   - **Mandatory negative control:** Include an explicit **noisy-TV distractor transition** to verify our epistemic gate + repeat-cap saturates instead of stalling on irreducible stochasticity.
3. **Interactive exploration without free teleportation must price navigation cost and respect connectivity `[abstract, derived]`:**
   Unlike pool-based active learning, inferring an unknown finite-state world without reset (Angluin 1987; Rivest & Schapire 1993) requires physically navigating from $s_{\text{curr}}$ to the probe state $s_{\text{probe}}$. Candidate probes must be scored by amortized **information gain per total step**, evaluation must report **total interactive environment steps** alongside raw probe count, and worlds must guarantee strong connectivity (bounded homing diameter) except in explicit reversible-vs.-sink safety subtests.
4. **Fast episodic overlay + slow neural consolidation beats per-step SGD `[abstract, read, derived]`:**
   Per-step gradient updates suffer slow 1-shot absorption, prediction churn, and early-neighborhood warm-start inertia (Cormier et al. 2016; Ash & Adams 2020; Chaudhry et al. 2019; Blundell et al. 2016 MFEC; Sutton 1990 Dyna; Moore & Atkeson 1993 Prioritized Sweeping). Separating an $O(1)$-write exact episodic overlay from periodic/batched `views3` updates (explicitly comparing warm-start, Shrink-and-Perturb, and micro-refits at matched CPU seconds) and incremental anchor-outward docking gives immediate Dyna-style replanning with zero core drift.
5. **Uncertainty-only habit arbitration cannot escape the local-consistency trap `[abstract, derived]`:**
   Uncertainty- and VoI-based habit arbitration (Daw et al. 2005; Keramati et al. 2011) relies on prediction error or uncertainty to override habits. Once a habit works reliably on its familiar corridor, both signals drop to **zero**, locking out hidden shortcuts and out-of-corridor exceptions. Breaking local consistency non-destructively requires **Glover-style soft tabu masking with aspiration** (Glover 1989) over a read-only baseline habit paired with **Gershman-style inferred latent-cause / context-split reconciliation** (Gershman et al. 2010), benchmarked against `uncertainty_only_arbitration`, `epsilon_greedy_jitter`, and `destructive_retrain`.

---

## 2. Locked-In Pre-Phase-A Design Decisions

### Decision 1 — Interface Modality, Action Semantics, & Catalog Regime
*(Resolves [direction §7 Q1](personal-small-intelligence-direction.md#7-open-design-questions-to-settle-before-phase-a) and [checkpoint §5](post-v6-boundary-checkpoint.md#5-handoff-to-the-interactive-personal-intelligence-line).)*

- **Modality:** Symbolic-vector relational interface (`entity_handle`, optional `feat_vec` $\in \mathbb{R}^{d_{\text{in}}}$, `action_id`) behind a narrow one-way `ObservationAdapter` seam. Sensory/text encoders (already validated at the Track 3 boundary **[read]**) remain pluggable without confounding perception noise with exploration or online updates.
- **Two observation regimes under the same interface:**
  1. *Known entity catalog (`A1`)*: The agent receives the entity feature catalog $\{x_i\}_{i=1}^N$ at $t = 0$, while all transition/relation operators are initially unknown. This isolates active rule learning cleanly and ensures `CompiledView` + `B2-inter` index all $N$ candidate targets without open-world missing-target distortion when $|V_{\text{seen}}(t)| \ll N$.
  2. *Opaque / frontier-discovered entities (`A2`, `A3`)*: Entities have no pre-aligned surface features (`feat_vec = None` in `A2` online structural analogy; incremental novel-sense entities discovered outward from a small anchor seed in `A3` anchor-outward docking).
- **Exact Action & Observation Semantics (resolving the 2-branch union vs. Noisy-TV collision):**
  - **Movement actions (`deg ≤ 1`):** Deterministic partial functions (e.g., `perm`, `cond`, `parity`, room doors, composite chains) executed from current state $s$; transition the agent to $s'$ (or return `blocked` if no outgoing edge exists).
  - **Local set-valued inspection actions (`deg ≥ 2`, e.g., 2-branch `union`, `ball`):** Deterministic relational queries executed *at* current state $s$ (agent stays at $s$ at 1 step cost) that return the **full closed target set** $H_r(s) \subseteq \{1, \dots, N\}$, matching `v6`'s closed-row supervision cleanly with zero false negatives on unvisited branches.
  - **Noisy-TV distractor:** A stochastic action/inspection that returns a fresh random target (or random subset) across repeated calls from identical $(s, a)$. Consequently, the distinct-outcome counter $k_{\text{out}}(s, a)$ (counting distinct *full returned outcomes/sets* at identical $(s, a)$) stays `1` for every deterministic movement *and* every deterministic 2-branch union inspection, and exceeds `1` **only** on genuine stochastic distractors.
  - *(Future note for stochastic-sampling multi-target environments: if a later phase samples single elements $s' \sim H_r(s)$ rather than returning $H_r(s)$, switch to positive-unlabeled updates and trigger `aleatoric_parked` on unbounded growth / flat cross-view logits rather than `k_out > 1`.)*
- **Strong connectivity & safety subtest:** Primary `A1`/`A2`/`A4` world generators enforce **strong connectivity with bounded homing diameter** so no-reset exploration is not confounded by accidental dead-end sinks. A dedicated **reversible-vs.-sink subtest** in `A1` verifies that when unverified potentially one-way transitions exist, the prober exhausts high-VoI reversible probes in its current strongly connected component before risking an unverified jump.

---

### Decision 2 — Online Incremental Update Mechanics for `views3` + `B2-inter`
*(Resolves [checkpoint §5](post-v6-boundary-checkpoint.md#5-handoff-to-the-interactive-personal-intelligence-line).)*

Phase A adopts a **Two-Timescale Unified Episodic Store + Slow `views3` Consolidation** architecture:

```mermaid
flowchart LR
    Obs["Interactive Transition / Inspection<br/>(s, a -> outcome / blocked)"] --> Store["Unified EpisodicTransitionStore (O(1) write, 0 drift)<br/>ObservedOutcome + NogoodSet + ProvenanceTag<br/>(single store; capped at C_store)"]
    Store --> Fuse["Unified Transition Readout<br/>1. Direct Verified Observation (cost = 1.0)<br/>2. Soft Gated Track 2a Analogy Prior (margin-priced)<br/>3. CompiledView + B2-inter (margin-priced)"]
    Store --> Slow["Periodic / Surprise-Triggered Slow Update<br/>Regime A: views3 burst (warm / shrink-perturb / refit) + Fixed Share<br/>Regime B: K-branch multi-start anchor-outward E_v docking"]
    Slow --> CV["Incremental CompiledView Recompile<br/>(updated relations only, ~1-6 ms CPU)"]
    CV --> Fuse
    Fuse --> Plan["IDA*-TT / Margin-Priced Planner & Active Prober"]
```

#### Layer 2A: Unified `EpisodicTransitionStore` (`O(1)` write, `0` neural drift)
- **Single unified store (no hidden duplicate `M_buf`):** Both fast Dyna-style lookup and slow `views3` consolidation read from the **same** bounded `EpisodicTransitionStore` (counted once in byte budgets, capped at $C_{\text{store}}$ active `(s, a)` records — scaled proportionally to $N \times R$ so bounded-eviction regimes are genuinely binding when tested, alongside an episode-retained upper-bound diagnostic).
- Each record stores `(s, a) -> (outcome_set, count, k_out, provenance_tag, inferred_context_pred)` plus persistent `NogoodSet` entries (Track 1b recovery **[read]**).
- **Unified query semantics for `(s, a)`:**
  1. If `(s, a)` has a verified **`direct_probe`** record matching the current inferred context (and is not `aleatoric_parked`), return the exact observed outcome at `cost = 1.0`.
  2. Else if an **`analogy_prior`** from certified online Track 2a alignment exists, treat it as a **soft margin-priced prediction** (`cost = 1 + β_analogy · (1 - s_match)`, *never* `cost = 1.0` truth) so perturbations in 90%-isomorphic worlds trigger Track 1b `bump-and-replan` into `NogoodSet` cleanly.
  3. Else query `CompiledView` + `B2-inter` (`linPoE-mix` logits), priced by Track 1b's margin cost `1 + β softplus(τ - m)` and masking `NogoodSet`.

#### Layer 2B: Slow Incremental `views3` Consolidation (two clean regimes)
1. **Regime 2B-1 — Active relation learning on known-catalog entities (`World A1`, $N = 256$):**
   - **Leak-free prequential routing & online reliability check:** Every newly observed `(r, s)` is scored by all 3 views (`lin_0, nl_0, lin_1`) **before** any gradient step touches it, updating Fixed Share weights `w_v3` (`24 R` bytes) AND an exponentially weighted **online prequential hit rate** `p_preq(r)` (free empirical cross-check alongside margin).
   - **Pilot-calibrated $\tau(N, \text{schedule})$:** Do **not** blindly reuse $\tau = 2.71$ (calibrated at $N = 1{,}024$ after $48{,}000$ passive cosine steps **[read]**) on short $N = 256$ active bursts. Calibrate $\tau_{\text{A1}}$ on the pilot seed and cross-check it against online prequential accuracy `p_preq(r)`; reserve $\tau = 2.71$ strictly for frozen $N = 1{,}024$ `v6` checkpoints.
   - **Three matched-CPU update comparators in the `A1` pilot:**
     1. **`warm_start_burst`:** Short AdamW burst (`K_burst` steps) continuing from current weights every `B_upd` new observations (or on high-surprise error).
     2. **`shrink_and_perturb_burst` (Ash & Adams 2020 **[abstract]**):** Apply $\theta \leftarrow \alpha \theta + (1 - \alpha)\theta_{\text{init}}$ (or partial branch reset, linking to Chen et al. 2023 / Dohare et al. 2024 **[read/abstract]**) before each burst to escape early localized-neighborhood local minima while retaining warm-start speed.
     3. **`periodic_micro_refit`:** Short from-scratch refit on `EpisodicTransitionStore` at identical total CPU wall/process seconds.
   - Recompile `CompiledView` $M_{r,k}$ incrementally (`~1–6 ms` CPU) after each burst; discard AdamW moment buffers between episodes (`0 B` persistent optimizer state).
2. **Regime 2B-2 — Incremental anchor-outward entity docking on frozen `views3` operators (`World A3`):**
   - Directly tests the open hypothesis from [Track 3 docking follow-up](memory-interface-v6-track3-docking-followup.md) (`0.000` core drift, zero Phase-1 replay, `RMS = 1` codes with $\|E_v\|_2 = \sqrt{d} = 8$).
   - Keep `views3` operators `(B_h, c_f, c_b, kbias)` **strictly frozen**.
   - When stepping from an already-anchored entity $u$ via known action $a$ to a newly discovered entity $v$:
     - **`K`-branch multi-start initialization (`< 0.05 ms`):** Rather than averaging `M_{a,k} E_u` across all $K = 4$ branches (which can land between branches), evaluate all $K = 4$ single-branch projections $\{M_{a,k} E_u\}_{k=1}^K$ (RMS-normalized to `1.0`) against $v$'s observed incident anchor edges and warm-start $E_v^{(0)}$ from the lowest-loss branch.
     - **Negative-anchor contrast during local fit:** Run `15–40` local gradient steps optimizing *only* $E_v \in \mathbb{R}^d$ (`RMS = 1`) using both observed positive edges *and* **known non-edges to already-docked anchors**, preventing $E_v$ from collapsing onto existing neighbor codes.
     - **Loop-closure refinement:** When a new edge closes a cycle between two previously docked entities $(v_1, v_2)$, run a tiny local refinement on the local Working-Memory Slate ($m \le 16$).

---

### Decision 3 — Active Probing Policy, Algebraic Surprise, & Online Track 2a Analogy

#### 3.1 Epistemic Utility $U(s, a)$ (Four Composable Signals)
1. **Committee & Margin Uncertainty (`v3_qbc_bald`):** Cross-view disagreement `peer_u_max(s, a)` across `(lin_0, nl_0, lin_1)` plus low-margin bonus scaled by relation-level unlearnedness (pilot-calibrated `v3_margin_pos` + online prequential error `1 - p_preq(r)`).
2. **Zero-Label "Algebraic Surprise" Term (closing correlated 3-view blind spots):**
   Flags unvisited `(s, a)` where `B2-inter` violates empirically established structural invariants even when all 3 views agree confidently (catching `s580 r7`-style correlated errors where `pred_deg = 1.86` on a degree-1 map **[read]**):
   - *Functionality violation:* $|C(s, a)| \ne 1$ on an action empirically observed to be `deg = 1` across `≥ 5` verified probes;
   - *Converse round-trip violation:* $a^{-1}(a(s)) \ne s$ on an action empirically verified to be bijective.
3. **Active Track 1a Combinator Version-Space Halving (`struct_leverage_probe`, zero extra parameters):**
   When `A1` includes `2–3` composite/derived actions (e.g., $r_{\text{new}} = r_a ; r_b$ or $r_a \cup r_b$) alongside base relations, maintain the surviving `mitm_oe` candidate program set $\mathcal{H}_r$ and score `(s, a)` by **version-space disagreement entropy** (fraction of candidate pairs in $\mathcal{H}_r$ predicting distinct outputs at $s$). Identifies composite actions in `2–4` active probes rather than waiting `~50` rows for neural SGD—directly bridging to Phase B tool composition.
4. **Noisy-TV Guardrail (`aleatoric_parked`):**
   If $n_{\text{obs}}(s, a) \ge 2$ and $k_{\text{out}}(s, a) > 1$ (stochastic outcome mismatch under deterministic action/set-inspection semantics), or $n_{\text{obs}}(s, a) \ge n_{\max} = 3$ with zero surprise reduction, mark `(s, a)` `aleatoric_parked` and set $U(s, a) = 0$.

#### 3.2 Cluster / Opportunistic-Path Navigation Scoring (Fixing Greedy Ping-Pong)
Pure myopic 1-probe selection $\arg\max_{(s,a)} U(s, a) / (1 + d(s_{\text{curr}}, s))$ ping-pongs when a mediocre nearby probe beats a rich unvisited frontier cluster a few steps away. Instead:
1. **Top-$k$ Cluster Amortization ($k \in \{2, 3\}$):** Score every reachable state $s$ by its top-$k$ unprobed local actions amortized over transit plus probe steps:
   $$s^* = \arg\max_{s \in \mathcal{V}_{\text{reach}}} \frac{\sum_{j=1}^{k} U(s, a_{(j)})}{k + \alpha_{\text{nav}}\, d_{\text{known}}(s_{\text{curr}}, s)}$$
   (comparing against myopic $k = 1$ as an explicit ablation in the pilot).
2. **Opportunistic Zero-Detour Probing:** While executing the shortest verified path $s_{\text{curr}} \to \dots \to s^*$, if an intermediate state $s_t$ along the walk has a high-$U$ **local inspection** or **verified-reversible** unprobed action (`U ≥ τ_opp`), probe it in passing (`0` extra transit steps).

#### 3.3 Online Incremental Track 2a Structural Analogy (Support-Normalized `crst_full`)
When dropped into an unknown, scrambled world $W_B$ while holding a frozen prior world $W_A$:
- **Verified-support conditional `crst_full` (fixing partial-graph sampling bias):**
  Do **not** compute raw 2-hop inner products $\langle A_r^{\text{obs}} A_s^{\text{obs}}, A_t^{\text{obs}} \rangle$ over unprobed zeros. Normalize every $C_{rst}$ entry strictly as a **conditional rate over verified-closed triples** — counting only pairs $(x, y)$ where `(x, r)` is verified-closed with $y \in A_r^{\text{obs}}(x)$, `(y, s)` is verified-closed, and `(x, t)` is verified-closed — against the matching degree-conditioned rate in $W_A$.
- **Anti-false-analogy certification gate + symmetry-breaking probe:**
  Activate `analogy_prior` (always **soft margin-priced**, never `cost = 1.0`) only after minimum skeleton coverage (`|V_obs| ≥ V_min` + at least one cycle/multi-action motif) and observed-edge agreement $s_{\text{match}} \ge \tau_{\text{align}}$ (calibrated to hit `0%` false-analogy commits on non-isomorphic $W_C$). When relations match but entities remain in symmetric $\operatorname{Aut}$-orbits, prioritize probes that collapse alignment-orbit entropy $H(\text{col}_s(S_{\text{align}}))$ in `1–2` steps.

---

### Decision 4 — Non-Destructive Habit Suspension & Inferred Context-Split Reconciliation
*(Resolves [checkpoint §5](post-v6-boundary-checkpoint.md#5-handoff-to-the-interactive-personal-intelligence-line) and [direction §2.5](personal-small-intelligence-direction.md#25-suspending-learned-behavior-to-try-a-new-perspective-breaking-local-consistency).)*

1. **Concrete Habit Representation (`H_0`):**
   A compiled, core-agnostic declarative habit record `(id, precondition_pred, op_seq_or_corridor, mean_cost, reliability=1.0, protected=True)` learned during familiarization where it hits `100%` success and `0.0` prediction error (exact local-consistency trap).
2. **Two Mandatory Hidden-World Scenarios (plus Clean-Corridor Control):**
   - **Scenario S1 — Hidden Shortcut (including shared-prefix bottleneck case):** A newly accessible or unprobed branch reduces path length by `≥ 40%` (e.g., `12 → 4` steps), including cases where `H_0` and the shortcut share an initial mandatory doorway `s_0 -> s_1` before diverging.
   - **Scenario S2 — Hidden Context-Dependent Exception (no oracle `context_id`):** Every state exposes observable attributes (e.g., zone/color/parity bits or a 1-step local probe), *without* handing an oracle `context_id` key to the overlay. An operator obeys rule $r_0$ on habitual context $C_0$ and $r_1 \ne r_0$ on context $C_1$.
   - **Clean-Corridor Control:** No shortcut and no exception exist; verifies `< 10%` autonomous overhead and `0.000` habit degradation.
3. **3-Stage Non-Destructive Protocol:**
   - **Stage 1 — Dual Trigger Modes (both evaluated):**
     - *Mode A (Directed Suspension):* Explicit request *"try an alternative to `H_0`"* (isolates mechanism validity from trigger scheduling; carries forward to Phase C user directives).
     - *Mode B (Autonomous Budgeted Curiosity):* Capped low-frequency suspension on `0`-error habits when spare budget permits (`≤ 10%` clean-world overhead).
   - **Stage 2 — Soft Tabu Mask with Glover Aspiration + `cf_suspension` Tag:**
     - Hold `H_0` **strictly read-only**.
     - Apply a **soft corridor step penalty** (`cost = 1 + λ_tabu` on `H_0` edges, plus requiring `≥ 1` off-corridor edge) with **Glover's aspiration criterion**: mandatory bottleneck prefixes/suffixes (like `s_0 -> s_1`) can still be traversed when no alternative exists, while `IDA*-TT` naturally diverges at the first viable branch point instead of returning spurious `UNSAT`.
     - Stamp exploratory traces `provenance = cf_suspension` (`committed_has_no_cf`).
   - **Stage 3 — Reconciliation:**
     - *No gain / dead end:* Drop tabu mask; `H_0` stays bit-for-bit intact (`0.000` degradation) and marks `confirmed_after_suspension += 1`.
     - *Verified shortcut (S1):* Pass Minton utility bar (`Δsteps > 0`, non-increasing net search cost); promote `H_shortcut` while retaining `H_0` as `bump-and-replan` fallback.
     - *Verified exception (S2):* Run **minimal 1-literal pivot inference** (`§8.2`) over observable state/probe predicates separating the contradicting observations ($C_1$) from the baseline `H_0` observations ($C_0$). Perform a **Gershman non-destructive context split** (`r_0 if C_0`, `r_1 if C_1`) and verify held-out accuracy on **both** $C_0$ (`≥ 0.99`, `0.000` forgetting) and $C_1$ (`≥ 0.95`).

---

## 3. Minimal Phase A Benchmark Suite & Staged Confirmation Plan

- **Unified Pilot (`≤ 5 min` CPU):** Build **one shared `InteractiveRelationalAgent`** and run all 4 worlds (**A1–A4**) in a single pilot so no world bakes in hidden assumptions that break another.
- **Two Focused Confirmation Contracts (avoiding monolithic conjunction rejections seen in Track 1b/2a/f05):**
  - **Contract Phase A.1:** `A1 ActiveStruct` ($N = 256$) + `A4 HabitTrap` ($N = 128\text{–}256$ + $N = 1{,}024$ frozen-core check), with **independent per-world verdicts**.
  - **Contract Phase A.2:** `A2 OnlineAnalogy` ($N = 128\text{–}256$ + $N = 1{,}024$ frozen-core check) + `A3 OnlineDock` (Track 3 `W2/W4` multi-factor worlds), with **independent per-world verdicts**.

| World | Scale ($N, R$) | Hidden Structure | Mandatory Baselines | Negative Controls |
|---|---|---|---|---|
| **A1 `ActiveStruct`** | $N = 256$, $R = 10$ (7 base: `perm`, `union` insp., `cond`, `parity`, doors + 3 composite `mitm_oe` ops) | Known entity catalog; unknown transition/inspection rules + 2–3 derived composite actions; strongly connected | `random_walk`, `frontier_bfs / R-max`, `tabular_dyna`, `passive_views3`, `oracle_voi`; update triad: `warm_start` vs `shrink_perturb` vs `micro_refit`; probe ablation: myopic `k=1` vs cluster `k=3` + algebraic surprise | (1) **Noisy-TV** stochastic distractor (`≤ 5%` steps); (2) **Unstructured random graph** (honest parity with `R-max`); (3) **One-way sink safety subtest** |
| **A2 `OnlineAnalogy`** | $N = 128\text{–}256$ (+ $N = 1{,}024$ frozen check) | Frozen prior `views3` world $W_A$ $\to$ opaque-ID, relation-scrambled $W_B$ (100%-iso & 90%-iso perturbed) | `views3_scratch`, `R-max`, `offline_full_track2a` (upper bound), `unnormalized_crst` (ablation) | **Non-isomorphic $W_C$** (`0.000` false-analogy commits) |
| **A3 `OnlineDock`** | Track 3 `W2_F2_ord_ord`, `W4_F3_mixed` ($d = 64$) | Frozen Phase-1 L2 core; `49–150` new-sense entities encountered incrementally outward from small anchor seed | `all_at_once_frozen_dock` (`0.73–0.75` **[read]**), `avg_branch_init` (ablation vs `K`-branch multi-start + neg contrast), `unfrozen_replay` (`0.93` **[read]**) | Strict `0.000` core drift, zero Phase-1 replay, `lam = 0` nullspace-leak control |
| **A4 `HabitTrap`** | $N = 128\text{–}256$ (+ $N = 1{,}024$ frozen check) | `100%`-reliable habitual corridor `H_0` + **(S1)** shared-prefix hidden shortcut + **(S2)** inferred-predicate exception ($C_0$ vs $C_1$) | `uncertainty_only_arbitration` (Daw/Keramati), `epsilon_greedy_jitter`, `hard_first_edge_tabu` (ablation), `destructive_retrain` | **Clean-corridor control** (`≤ 10%` Mode-B overhead, `0.000` habit retention loss) |

---

## 4. Complexity Orders, Full Memory Accounting & Computation Reporting Targets

Per [computation reporting](computation-reporting.md), persistent learned state, retained raw-sample replay, and transient peak workspace are accounted for **separately** (with units and dtype), and deterministic scientific JSON stays strictly separate from nondeterministic runtime JSON:

| Component | Category | Size (`dtype`) | Time Order per Step / Burst | Notes |
|---|---|---|---|---|
| **Frozen / Online `views3` core** | Persistent learned params | `~1.1 MB` at $N = 256, R = 10$; `3.40 MB` at $N = 1{,}024, R = 26$ (`float32`) | Hop: $O(K d^2 + K N d)$; Burst: $O(K_{\text{burst}} B d (K d + N))$ | Reuses `CompiledView` + `B2-inter` |
| **Fixed Share weights `w_v3` + `p_preq`** | Persistent learned state | `32 R` bytes (`float64`, `320 B` at $R = 10$; `832 B` at $R = 26$) | $O(R)$ per new observation | Scored strictly before gradient update |
| **Unified `EpisodicTransitionStore`** | **Retained raw-sample replay** (bounded) | `C_store × ~32 B` (e.g., `8 KB` at binding cap `C_store = 256` rows; `≤ 64 KB` at `2,048`) | $O(1)$ hash write/read | Single store shared by fast lookup and slow bursts (no separate `M_buf`); binding cap scaled to $N \times R$; cleared after episode unless promoted |
| **AdamW optimizer moments `(m, v)`** | **Transient peak update workspace** | `2 × core_bytes` (`~2.2 MB` at $N = 256$; `6.8 MB` at $N = 1{,}024$, `float32`) | Allocated only during bursts | **`0 B` retained at deployment / between episodes** |
| **Cluster Active Prober + `mitm_oe` VS** | Transient workspace (`0 B` persistent) | `< 64 KB` | $O(|E_{\text{obs}}| + |\mathcal{V}_{\text{reach}}| k + |\mathcal{H}_r|)$ per probe | Single BFS from $s_{\text{curr}}$ computes all $d_{\text{known}}$ at once |
| **Online Track 2a Alignment (`A2`)** | Transient workspace (`0 B` persistent) | $O(N_{\text{obs}}^2)$ (`~256 KB` at $N_{\text{obs}} = 256$, `float32`) | $O(I_{\text{sink}} |R_{\text{obs}}| N_{\text{obs}}^2 + |R_{\text{obs}}|^3)$ every `B_align` steps | Support-normalized `crst_full`; skipped once certified or rejected |
| **Anchor-Outward Docking (`A3`)** | Persistent entity codes (`O(d)`/entity) | `256 B`/entity (`d = 64, float32`); `~16–38 KB` for `64–150` entities | $O(K_{\text{dock}} (\deg_{\text{obs}} + m_{\text{neg}}) K d^2)$ per entity | `K`-branch multi-start + negative-anchor contrast; `0 B` Phase-1 replay |
| **Habit Spec & Soft Tabu Mask (`A4`)** | Persistent declarative spec | `≤ 256 B` per habit spec (core-agnostic JSON/dict) | $O(b L_{\text{plan}})$ during `IDA*-TT` suspension | Baseline habit frozen read-only during suspension |

**Compute budget targets (`torch.set_num_threads(1)` on CPU):**
- Unified single-seed pilot (`A1–A4`): **`≤ 5 min` CPU** (zero GPU).
- Each 5-seed fresh confirmation contract (`Phase A.1` and `Phase A.2`): **`≤ 15–25 min` CPU** each.

---

## 5. Forward-Compatibility Seams for Phases B–D ([direction §7 Q2–Q5](personal-small-intelligence-direction.md#7-open-design-questions-to-settle-before-phase-a))

1. **Core-agnostic Habit / Skill Spec (`§7 Q2`, `§2.7`):** Store compiled habits as portable declarative records `(id, precondition_pred, op_seq, utility_stats, protected)` separate from rebuildable core weights.
2. **Minimal Provenance Tag (`§7 Q3/Q5`, `§2.9`, `§8.2`):** Stamp every `EpisodicTransitionStore` entry with `(source_channel ∈ {'direct_probe', 'analogy_prior', 'cf_suspension'}, inferred_context_pred)` — enforcing `committed_has_no_cf` in Phase A and preparing directly for Phase C source trust and Phase D selective belief revision.
3. **Structured Epistemic Query Schema (`§7 Q4`):** Represent internal gaps as typed tuples (`('edge', s, a)`, `('program_split', r, s)`, `('orbit_break', u, v)`, `('context_split', s, a, C0, C1)`) so Phase C's ask-vs-probe policy adds a user-oracle action over the exact same query objects.
4. **Unified `Operator` Signature (`§2.1`, `§2.8`):** Route all actions and local inspections through `step(state, op_id, arg=None)` so Phase B's undocumented tools plug in alongside environment actions with zero planner changes.

---

## 6. Pre-Registered Failure Modes & Risk Controls

1. **Warm-start local minima on localized early probes (`A1`):** Early interactive transitions come from a tight neighborhood around $s_0$. *Mitigation:* Pilot explicitly compares `warm_start_burst`, `shrink_and_perturb_burst` (Ash & Adams 2020), and `periodic_micro_refit` at matched CPU seconds.
2. **Correlated 3-view blind spots (`A1`, `A4`):** All 3 views can agree confidently on an unvisited error (`s580 r7` **[read]**). *Mitigation:* Zero-label algebraic-surprise probe term (`deg=1` functionality & converse round-trip checks) + `A4` budgeted habit suspension.
3. **2-branch union vs. Noisy-TV collision (`A1`):** Resolved by construction via deterministic set-valued inspection semantics (`k_out == 1` on deterministic unions, `k_out > 1` only on stochastic Noisy-TV) plus `n_max = 3 → aleatoric_parked`.
4. **Out-of-regime margin threshold (`A1`):** Pilot-calibrate $\tau(N, \text{schedule})$ and cross-check with leak-free prequential accuracy `p_preq(r)` instead of blindly copying `2.71`.
5. **Partial-graph `crst_full` bias & premature false analogy (`A2`):** Support-normalized conditional `crst_full` + strict `τ_align` gate verified on non-isomorphic $W_C$, with `analogy_prior` strictly soft margin-priced so 90%-isomorphic perturbations trigger `bump-and-replan`.
6. **Shared-prefix tabu deadlock & oracle-key cheating (`A4`):** Soft corridor penalty + Glover aspiration handles mandatory doorway prefixes; minimal 1-literal pivot inference replaces oracle `context_id`.
7. **Minton-style habit-suspension overhead (`A4`):** Capped Mode-B budget (`≤ 10%` on clean-corridor negative control) + `confirmed_after_suspension` audit counter.
