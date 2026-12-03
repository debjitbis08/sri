# Phase J — Architectural Design: Language-Independent Numerical Relational-Matrix Core (`src/phase_j_core/`)

> **Status:** Pre-implementation architectural & experimental design (`2026-12-03`). Settles core representation, operator semantics, causal identification limits, and experimental controls before coding. Exact tuned dimensions, operation counts, and frozen SHA-256 hashes belong in the pre-run contract (`docs/phase-j-contract.md`) per [computation-reporting.md](computation-reporting.md).
> **Historical Freeze Integrity:** `README.md`, `experiments/adapters/*`, historical `reports/phase-*` receipts, `src/general_core/`, `src/trained_core/` (`736–740` unburned), `src/phase_i_core/` (`741–745` unburned), and `src/phase_i2_core/` (`746–750` unburned, [phase-i2-boundary-checkpoint.md](phase-i2-boundary-checkpoint.md)) remain untouched. Fresh unused seeds `751–760` (`dev: 751–754`, `smoke: 755`, `confirm: 756–760`) are reserved for `Phase J`.

---

## 1. Core Architectural Commitments

Following [language-independent-architecture.md](language-independent-architecture.md), [phase-i2-views3-vs-mlp-diagnosis.md](phase-i2-views3-vs-mlp-diagnosis.md), and [prior-work.md](prior-work.md), `src/phase_j_core/` replaces `Phase I.2`'s `17,484`-LOC Python AST/string engine with fixed-rank numerical arrays (`float32`, `int32`, `int16`, `uint8`) and settles four foundational design choices upfront:

### 1.1 Effect Signatures & Pre-Action Interaction Contexts (Walking vs. Pushing)

1. **Primary mutable state vs. read-only derived geometry:**
   - World and search states $\mathcal{X}_t$ separate **mutable primary state** (`X_disc`, `X_cont`, explicitly observed environment relations `R_obs`, and entity presence `m_alive`) from **read-only derived geometric incidence planes** `R_geom = Φ_geom(X_cont, X_disc)` (colocation, cardinal adjacency, oriented front-cell occupancy).
   - Intrinsic entity mutation counts **only** changes to an entity's own `(X_disc[i], X_cont[i], m_alive[i])` coordinates—**never** changes to `R_geom` and **never** untouched endpoint nodes of functional pointer reassignments (`R_obs[r_loc, focal, a -> b]`).
   - Consequently, walking past or away from a stationary crate mutates **only** `focal` (`1`-entity intrinsic translation, even though `R_geom` proximity changes for both), whereas pushing a crate mutates **both** `focal` and `crate` (`2`-entity coupled translation), and `pickup`/`room-move` registers as a primary `ΔR_obs` update.
2. **Pre-action interaction partitioning for failed actions (including before any push succeeds):**
   - Because failed actions yield zero state delta (`ΔX_primary = 0`), failed attempts are **never** classified by post-action deltas or merged into whatever slot for action $a$ was created first.
   - Instead, transitions are partitioned by **observable pre-action interaction context** $\kappa_t = (a_t, \text{locus\_occupied}_t, \text{partner\_prototype}_t)$. Free-space locomotion (`locus_occupied = 0`) and obstructed/contact attempts (`locus_occupied = 1`) remain strictly separate:
     - While an occupied cell `(a, 1, π)` has **zero** observed successes (`n_+ = 0, n_- > 0`), it is observationally indistinguishable from a static obstacle and remains an **unresolved barrier** (`0` latent variables minted; `0` contamination of free-space locomotion).
     - Once `(a, 1, π)` observes at least one positive transition (`n_+ >= 1`) revealing its primary effect signature (e.g., `2`-entity coupled push), prior and subsequent failures in `(a, 1, π)` attach exclusively to that coupled-push slot.

---

### 1.2 Operator Semantics: What Sharing `{B_h}` Guarantees—and Does Not Guarantee

`CalibratedRelMatrixCore` parameterizes slot matrices $M_{s,k}^{(v)} = \sum_h (\tilde{c}_{f,skh}^{(v)} B_h^{(v)} + \tilde{c}_{b,skh}^{(v)} (B_h^{(v)})^\top)$ over translation-invariant entity codes $e_u^{(v)}$ (excluding global `(x, y)` coordinates, using a learned unit-norm null/self role $e_\varnothing^{(v)}$ for unary slots and a single smooth normalization $x / \sqrt{\|x\|_2^2 + \varepsilon^2}$ to prevent the `(10^8)^3` `float32` `inf` gradient-clipping overflow diagnosed on `C2`).

Sharing $\{B_h\}$ **guarantees only**:
- Low-rank parameter sharing across bilinear forms in a common operator subspace; and
- Exact algebraic converse scoring ($e_u^\top M e_v = e_v^\top M^\top e_u$) by swapping `(c_f, c_b)`.

Sharing $\{B_h\}$ **does not guarantee**:
1. **Automatic operator-product composition:** $\operatorname{span}\{B_h, B_h^\top\}$ is not closed under matrix multiplication; bilinear score composition $A_s A_r = X^\top M_s (X X^\top) M_r X$ contains the finite-scene Gram projector $X X^\top = \sum_{w=1}^N e_w e_w^\top$ (which has rank $\le N < d$ whenever $N < d$, so $X X^\top \propto I_d$ is impossible on small graphs); and real matrix products sum signed paths rather than computing Boolean $\exists w$ ([architecture-math-review.md](architecture-math-review.md)).
2. **Identity between feasibility scoring and state transitions:** Scoring whether an action or skill applies is a binary conditional log-odds prediction, not a state-transition map.

Accordingly, `src/phase_j_core/` keeps three operations distinct and tests their consistency explicitly:
- **Role A — Calibrated Feasibility / Truth Scoring:** Bilinear log-odds $\ell_s(u, v, g_{\text{eff}})$ (with `- log K` branch centering, class-weight log-odds correction, post-consolidation temperature scaling, and Laplace epistemic moderation; **Guo et al. 2017**; **MacKay 1992**) used for primitive applicability, binary relation truth, `V1` predicate truth, and **skill initiation/subgoal compatibility** (`skill_slot[k]`). Planner pruning uses optimistic epistemic UCB; transport revocation uses conservative epistemic LCB; online pre-update ECE, Brier score, and NLL are reported directly.
- **Role B — Primary State Transformation:** Explicit numerical delta maps $(\mathcal{X}_t, m, u, v) \mapsto \hat{\mathcal{X}}_{t+1}$ over primary state (`X_disc`, `X_cont`, `R_obs`, `z_lat`) for primitives, and sequential execution of fixed-width numerical microcode rows (`U_prog: int16`) over Role B for multi-step skills.
- **Role C — Relational Composition:** Exact coordinate-invariant **Boolean / max-product witness composition** over present entities on observed scene graphs (`V1` predicates and spatial/containment graphs), vs. **hop-by-hop query propagation** $h_{\tau+1} = \operatorname{sNorm}(M_{r_\tau} h_\tau)$ trained directly with multi-hop path loss (**Guu et al. 2015**) on latent relational graphs (`CLUTRR`), auditing empirical converse error $\|M_{r^{-1}} - M_r^\top\|_F / \|M_r\|_F$ and observed-vs.-operator path agreement.

---

### 1.3 Causal Setter Identification: Retaining Unresolved Hypotheses Under Finite Budgets

Observational `fail -> a_c -> succeed` sequences conditioned on contact, step count, or probe count do **not** eliminate confounding by unobserved episode state, policy-induced decoy visits, or co-executed actions, and a bounded probe budget cannot always separate multiple candidate setters.

- **Three epistemic setter states (`UNRESOLVED`, `PROVISIONAL`, `IDENTIFIED`):**
  - Candidate setters screened from bimodal exposure cells enter an explicit candidate hypothesis set as `PROVISIONAL` (multi-action windows record group disjunction rather than single-action credit).
  - Promotion to `IDENTIFIED` occurs **only** when bounded randomized `do(A_set=1)` vs. matched-delay `do(A_set=0)` interventions establish sufficient single-candidate contrast (`ln BF_+0 >= 2.50`, low control unlock rate, zero collinear co-executed candidates) within the stage's probe cap.
  - **Explicit `UNRESOLVED` retention (abstention from commitment):** Whenever the probe budget cannot distinguish competing setters or separate a candidate from an exogenous unlock process, the hypothesis set **remains `UNRESOLVED`**. During an episode, the explorer/planner may still try `PROVISIONAL`/`UNRESOLVED` candidates locally under an uncertainty cost, but **no unresolved candidate is committed as a causal setter law or compiled/transported into reusable library skills**.

---

### 1.4 Resumable Numeric Persistence (`PI03`) & Mechanical Language-Independence Gate

- **Zero strings / zero host ASTs (`verify_language_independence`):** Cross-scope alignment uses numerical operator signatures + 4-channel `ULTRA` operator-incidence matrices (**Galkin et al. 2024**), `V1` predicates use integer matrix-contraction descriptors, and `V3` skills use `skill_slot[k]` (Role A initiation scorer) + fixed-width integer microcode extracted via $O(T)$ tensor backward dependency slicing. A startup Python `ast` audit rejects `json`/`pickle`/`ast` imports, semantic string-literal branches, and host-AST skill classes across `src/phase_j_core/` (outside `< 120` LOC perimeter integer-ID mapping in `interface.py`).
- **Resumable continual-learner checkpoint (`PI03 < 5.00 MiB`):** `PI03` is explicitly a **resumable learner checkpoint**, persisting raw binary arrays for parameters $\theta$, EWC anchors $\theta^*_{\text{anchor}}$, empirical diagonal Fisher $F_\theta$ (computed strictly from realized squared gradients, so `F_sensory == 0` after relational-only `CLUTRR`), Laplace variances, calibration scalars, bounded replay tensors, library tables, and PRNG states—verified by a **mid-stream save/reload continued-learning equivalence gate** (`max |θ_resumed - θ_uninterrupted| == 0.0`, reporting inference-only subset bytes alongside total resumable bytes).

---

## 2. Experimental Controls & What the Study Can Establish

To ensure every architectural claim is isolated against a fair, unhandicapped comparator:

1. **Fairly Adapted Continual MLP Baseline (`fair_adapted_mlp_numeric`):**
   - Replaces **only** `CalibratedRelMatrixCore` with a matched-width MLP inside the identical numerical state, exposure-cell, `V1`/`V2`, microcode, calibration, and `PI03` engine—**equipped with a viable continual retention & fast episodic adaptation mechanism** (empirical-Fisher EWC + neutral `0.50` slot init + lightweight fast episodic modulation, given comparable dev tuning effort on `DEV_SEEDS = 751–754`).
   - **Pass bars never depend on beating `Phase I.2`'s frozen-hidden MLP.** Comparing `numeric_relmatrix_full` against `fair_adapted_mlp_numeric` tests cleanly whether shared-basis relational matrices match a well-adapted MLP on single-hop interactive tasks (`C1, C2, C3, B4, B5d`) while outperforming it where hop-by-hop algebraic composition and converse structure (`B1_clutrr` `k=5,6`) apply.
2. **Separated Recovery, Calibration, Causal Abstention & Library Controls:**
   - *Numerical overflow vs. geometric/calibration fixes:* Compare `numeric_relmatrix_full` against (a) `legacy_views3_all_defects_control`, (b) `overflow_fixed_only_views3_ablation` (fixing only `sNorm` + `e_null` gradient overflow so learning proceeds on `C2`, isolating what translation invariance, empirical Fisher, and calibration add beyond finite gradients), (c) `pose_leaky_relmatrix_ablation` (`B4`), and (d) `uncentered_lse_uncalibrated_ablation` (`C1`/`C2`, evaluated on ECE/Brier as well as solve rate).
   - *Causal abstention under confounding (`C_confounded`):* Add a confounded-decoy curriculum where an exogenous unlock process correlates observationally with a path-adjacent decoy action (`p_ctrl` high at matched delay) that later causes target sabotage—verifying that `numeric_relmatrix_full` retains `UNRESOLVED` and abstains from compiling the decoy, whereas `observational_no_confirm_ablation` commits a false setter.
   - *Skill representation & curriculum transfer:* Isolate `no_skill_operator_slot_ablation` (microcode without `skill_slot[k]`), `flat_microcode_no_call_ablation`, `rollout_deletion_pruning_ablation` (vs. $O(T)$ tensor backward slicing), `continual_weights_only_no_vocab`, `incompatible_curriculum_control`, `cold_start_full`, `no_latent_var_invention`, `no_transport_s_nodes_ablation`, `history_k_baseline`, and `untrained_random_weights_core`.

---

## 3. Execution Plan

1. Implement `src/phase_j_core/` and unit/dev verification (`tests/test_phase_j_core_dev.py`) covering: walking (`1`-entity) vs. pushing (`2`-entity) & pre-success `locus_occupied` isolation, Role A/B/C consistency, ECE/Brier calibration & UCB/LCB gating, `UNRESOLVED` abstention on `C_confounded`, fair MLP continual adaptation on `B5d`, `< 8.0 ms/step` single-thread CPU P50 latency over flat `memcpy` states, `verify_language_independence`, and mid-stream `PI03` save/reload continued-learning equivalence.
2. Profile dimensions, operation counts, memory traffic, and logged `DEV_SEEDS = (751–754)` selection costs, then freeze exact specifications and `FROZEN_PHASE_J_CORE_SHA256` in `docs/phase-j-contract.md` + `experiments/phase_j_contract.py` ([computation-reporting.md](computation-reporting.md)).
3. Run **Smoke ONLY on `seed 755`** and **STOP for human review** before confirmation seeds `756–760`.
