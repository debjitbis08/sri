# Phase H-Op — Agent Handover Specification: Trained Operator Core, Meta-Relation Discovery & Uncertain Composition

> **Document Purpose:** Self-contained, executable architectural specification (`2026-12-01`) ready to hand directly to an implementation agent.
> **Execution Status:** **Specification only (`seeds 736–740` remain unused).** All frozen historical artifacts (`Phases A–G`, plus `H.1a-v2` commit `6f873de` / `src/general_core/` SHA `e3c3f115...`) remain strictly untouched.

---

## 0. Non-Negotiable Guardrails for the Implementing Agent (Read First)

1. **You MUST Genuinely Train the Neural Operator Model (Zero Untrained Heuristic Bypass):**
   - Every entity/state representation $E$, shared bilinear basis $\{B_h\}$, relation/action operator code $(c_f, c_b)$, sensory adapter, and value/distance head **must be trained via gradient/recursive updates on observed transitions and relational triples** (building directly on `DynamicViews3Core` in [phase_f_core.py](../experiments/phase_f_core.py)).
   - **Anti-bypass invariant:** Every transition prediction, applicability score, entity match, and meta-relation inference **must execute through the trained neural operators**. A mandatory ablation (`untrained_random_weights_core`, freezing random initial weights with learning disabled) **must drop to near-chance**, proving that hand-written Python planner logic is not secretly solving the tasks without training!
2. **Do NOT Re-Build Known Failures Already Tested in This Repository:**
   - **No symbolic PDDL/ILP engines** (`Popper` + `SNLP` scored `0.0%` on `DoorKey`, `Unlock`, and `AlchemyCraft` in [phase-h1a-smoke-results.md](phase-h1a-smoke-results.md) and shatters under continuous sensor noise).
   - **No retired code-to-code MLP inverse encoders (`Enc`)** ([relations-as-objects-v1.md](relations-as-objects-v1.md) scored `0.52` at `k=0`, and [amortized-introduction-v1.md](amortized-introduction-v1.md) scored `0.50` on held-out inverses because an unstructured MLP has no built-in argument-swap symmetry — use `views3`'s exact algebraic `(cf, cb)` transpose symmetry + fact/slate-level meta-relation discovery per [phase-f-precontract-design.md](phase-f-precontract-design.md) Invariant M7!).
   - **No primitive-step `RelState` A\* search** ([conflict-search-v1-results.md](conflict-search-v1-results.md), [cpu-efficiency-design-constraint.md](cpu-efficiency-design-constraint.md)).
3. **Strict Freeze Gate, Adapter Reuse, & Seed Hygiene:**
   - Implement the new core in **`src/trained_core/`** (leaving `src/general_core/` untouched as the frozen `H.1a-v2` neuro-symbolic baseline).
   - Reuse the **exact same `< 120` LOC AST-audited evaluation adapters** (`experiments/adapters/`) **without reading or tuning against them during core development**.
   - Develop and debug **exclusively** on Dev worlds (`Dev-M1`, `Dev-D1`, `Dev-D2`), commit & SHA-256 lock `src/trained_core/`, run Dev Smoke on **`seed 523`**, and **STOP (do NOT burn confirmation seeds `736–740`)** unless all smoke pass bars in §4.3 succeed.

---

## 1. Prior Work & Local Empirical Foundation (`docs/literature-review.md`)

Recorded in [prior-work.md](prior-work.md). Evidence tags: `[read]`, `[abstract]`, `[search summary]`, `[familiar]`, `[derived]`, `[hypothesis]`.

| Component | Primary / Local Source | Established Result & Failure Mode | Design Requirement in `src/trained_core/` |
|---|---|---|---|
| **Trained shared-basis bilinear operator core** | Local **[read]**: `DynamicViews3Core` ([phase-f-precontract-design.md](phase-f-precontract-design.md), `d=64, K=4, H=32`), [heads contract](memory-interface-v6-heads-contract.md), [snap-pilot](memory-interface-v6-snap-pilot.md) | Prequential `lin + nl` bilinear operators generalize from 51 & 819 examples; swapping `(cf, cb)` transposes $M_r \mapsto M_r^\top$ (`0.94–1.00` zero-shot converse); discrete `snap-critic` prevents rollout drift. | Train `DynamicViews3Core` online + via replay consolidation on **both** relational triples `(u, r, v)` and state-action transitions `(s_t, a(ctx), s_{t+1})` (§2.1). |
| **Meta-relation discovery (relations among relations/actions)** | Local **[read]**: [relations-as-objects-notes.md](relations-as-objects-notes.md), [relations-as-objects-v1.md](relations-as-objects-v1.md), [amortized-introduction-v1.md](amortized-introduction-v1.md), [set-types-geometry-v1.md](set-types-geometry-v1-results.md); **Doumas et al. (2008)** *DORA* **[familiar]** | Stating `R1 ρ R2` into an MLP fails to generalize reversal (`0.50`), whereas algebraic operator comparison on entity slates (`M_1 ≈ M_2^T`, `A_1 ⊆ A_2`, `A_1 ⊙ A_2 ⊆ A_3`) + Yoneda profiles `[‖M_r E‖, ‖M_r^T E‖]` transfer zero-shot (`1.000`). | Discover inverse/symmetric pairs, subsumption, 2-hop compositions, and domain/range types **directly from trained operator matrices $\{M_k\}$** without a fixed verbal vocabulary, compiling discovered meta-laws into operator coupling & slate closure (§2.2). |
| **Closed pre-image composition & correlated uncertainty** | **Lozano-Pérez, Mason & Taylor (1984)** *LMT* (*IJRR* 3:3–29) **[familiar]**; **McAllester & Rosenblitt (1991)** *SNLP* **[search summary]**; **Abbasi-Yadkori et al. (2011)** *OFUL* ([NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2011/file/e1d5be1c7f2f456670de3d53c7b54f4a-Paper.pdf)) **[read: theorem scope]** | Affine pre-images pull linear half-spaces back cleanly; shared operator-parameter error grows as $K^2 \Sigma_\theta$ across $K$ uses while i.i.d. noise grows as $K \Sigma_{\text{aleat}}$. | Use closed Linear-Pin & Simplex bundles $\mathcal{L}_{\text{pin}}$ with Hölder-robust margins, protected `s_start` links, conservative reset-then-shift threat triggers + internal ordering, mandatory neural rollout gating, and Boole union-bound floors (§2.3). |
| **Two-part epistemic exploration & `DAVI` guidance** | **Chitnis et al. (2021)** *GLIB* ([arXiv:2001.08299](https://arxiv.org/abs/2001.08299)) **[search summary]**; local **[read]**: [Track 1b](memory-interface-v6-track1b-contract.md) (`DAVI`), [Track 1c](memory-interface-v6-track1c-contract.md) | Local random walks miss rare conjunctive operators (`0.0%` `DoorKey`/`AlchemyCraft` in `H.1a-v2`); `DAVI` + bit-parallel slate wavefronts guide reachability in `< 1 ms` CPU. | Plan `π_exp = π_prep ∘ [a_probe]` where `π_prep` satisfies conservative feasibility (allowing provisional capacity relaxation) and `a_probe` uses a separate probe risk budget + 0-step cold-start fallback (§2.4). |

---

## 2. Core Architecture (`src/trained_core/` — Strictly `< 5 MiB` Persistent State)

### 2.1 Trained Neural Substrate & Perceptual Three-Signal Filter (`substrate.py`)

1. **Typed Slot State & Bias-Corrected `(w_change, q_assign, s_surprise)` Perceptual Filter:**
   - Embed incoming `RelState` into fixed-capacity entity slots ($N_{\max} = 64$) partitioned into:
     - **Total Structural Variables** $\mathcal{B}_{\text{struct}} = \{\text{alive}, \text{pres}_b, \text{edge}_r\} \in [0, 1]$ (always readable at `0` or `1` with **no** implicit `>= 0.8` self-guards, so consumption `alive <= 0.2` and pickup `pres_coord <= 0.2` are non-contradictory);
     - **Guarded Value Variables** $\mathcal{B}_{\text{val}}$ (continuous fibers + sensory vectors).
   - Estimate observation noise $\hat{\sigma}_{\text{obs},b}^2 = \operatorname{EMA}(\operatorname{Quantile}_{0.25}(\{\|\Delta \tilde{z}_i^{(b)}\|^2 / 2\}) / F_{\chi^2_{d_b}}^{-1}(0.25))$ (initializing step-0 belief variance to $\hat{\sigma}_{\text{obs},b}^2$ once estimated) and compute **three strictly separated signals**:
     1. `w_change ∈ [0, 1]`: jump posterior vs. pre-step $\hat{z}_{i,t}^{(b)}$ (measures actual physical change; used for reversible readout-folding checks);
     2. `q_assign[m] ∈ [0, 1]`: posterior likelihood across active trained operator predictions $\hat{T}_m(\hat{Z}_t)$ + `noop` (routes ordinary predicted executions to continue training active operators!);
     3. `s_surprise ∈ [0, 1]`: unexplained residual when neither `noop` nor any active operator fits (triggers probationary operator slot allocation and online consolidation).

2. **Trained Neural Core (`DynamicViews3Core` + Conditioned State-Transition Head, `~2.4 MiB` total):**
   - **Shared Relational & Entity Core:** Instantiate `DynamicViews3Core(d=64, k=4, h=32)` (`lin_0, nl_0, lin_1` views with prequential routing weights, `SensoryFrobeniusAdapter` projecting entity value blocks $\hat{z}_i \mapsto E_i \in \mathbb{R}^{64}$, and `OpenWorldTransitionStore` replay buffer).
   - **Unified Operator Slots $k \in \{1, \dots, K_{\text{cur}}\}$:** Every observed relation $r$, primitive action mode $m = (\text{act\_id}, \text{role\_sig})$, AND discovered meta-relation $\rho$ occupies an operator slot `(cf[k], cb[k], kbias[k])` generating $M_k = \sum_{h=1}^{32} (c_{f,kh} B_h + c_{b,kh} B_h^\top)$!
   - **Trained Applicability & Transition Readouts:**
     - **Applicability probability $\hat{p}_k(E_u, E_v, E_{\text{ctx}}) \in [0, 1]$:** Computed directly from `DynamicViews3Core`'s bilinear operator score $\sigma(\ell_k(E_u, g_\phi(E_v, E_{\text{ctx}})))$ paired with a recursive diagonal/low-rank Laplace-ridge covariance $\Sigma_k$ over the last-layer operator response features for calibrated `[0, 1]` uncertainty $\underline{p}_k$.
     - **Affine block delta / target decoder:** Conditioned on operator code $[c_{f,k}, c_{b,k}]$, predicts `Overwrite` ($z' = d_k$), `Translation` ($z' = z + d_k$), or `Copy` ($z' = z_{\text{src}}$) with separated epistemic parameter variance $\Sigma_{\theta,k}$ and aleatoric variance $\Sigma_{\text{aleat},k}$, snapping discrete/entity targets to valid memory anchors via `v6` `snap-critic`.
   - **Real Training Schedule (Fast Online + Consolidation Replay):**
     - **Online step (on every `observe`):** Update fast per-operator weights (`cf[k], cb[k], kbias[k]`, $\Sigma_k$, affine head) in $O(H d + F^2)$ (`< 0.3 ms` CPU) on arriving `(pos_pairs, explicit_neg_pairs)` (respecting Open-World `M2`: failed probes and functional `deg=1` exclusions provide explicit negatives; unobserved pairs stay `UNKNOWN`).
     - **Episode-end / surprise consolidation (`15–30` mini-batch AdamW steps with `OpenWorldTransitionStore` replay):** Jointly trains shared basis bank `B_h`, `SensoryFrobeniusAdapter`, entity table `E`, and `DAVI` `DistanceMLP` ($\hat{d}_\psi(E_s, E_g)$, `< 0.5 MB`), asserting strictly decreasing training loss and zero forgetting on replay anchors!

---

### 2.2 Unsupervised Meta-Relation Discovery Engine (`meta_relations.py`)

Without any hardcoded vocabulary of relation names, `meta_relations.py` periodically audits the **trained** operator bank $\{M_k\}$ and active $m \times m$ working-memory truth slates $\hat{A}_k = [\hat{p}_k(E_u, E_v) \ge \tau] \in \{0, 1\}^{m \times m}$ ($m \le 64$, `Track 1c`) to discover **four classes of meta-relations** and feed them back into training & planning:

1. **Converse / Inverse & Symmetry Meta-Relation ($\rho_{\text{inv}}(k_1, k_2)$):**
   - Detected when **both** operator-space transpose cosine $\operatorname{cos}([c_{f,k_1}, c_{b,k_1}], [c_{b,k_2}, c_{f,k_2}])$ (or empirical displacement sum $\|\hat{\delta}_{k_1} + \hat{\delta}_{k_2}\|_2 \approx 0$) AND slate reversal agreement $\hat{A}_{k_1} \approx \hat{A}_{k_2}^\top$ hold across $\ge n_{\min}$ verified pairs ($k_1 = k_2$ discovers **symmetry**!).
   - *Active behavioral consequence:* Ties $(c_{f,k_1}, c_{b,k_1}) \leftrightarrow (c_{b,k_2}, c_{f,k_2})$ via a soft coupling regularizer during consolidation, immediately transfers negative/positive evidence across inverse actions (`turn_left ↔ turn_right`, `pickup ↔ drop`, `parent ↔ child`, opposite Alchemy potions), and lets the planner invert $k_1$ via $k_2$!
2. **Subsumption & Equivalence Meta-Relation ($\rho_{\text{sub}}(k_1, k_2)$):**
   - Detected when $\hat{A}_{k_1} \subseteq \hat{A}_{k_2}$ (`precision >= 0.95` on verified support, `n >= n_min`). Mutual subsumption merges alias relations reversibly; strict subsumption propagates positive assertions $k_1(u, v) \implies k_2(u, v)$ and contrapositive negatives $\neg k_2(u, v) \implies \neg k_1(u, v)$.
3. **Compositional & Transitive Meta-Relations ($\rho_{\text{comp}}(k_1, k_2, k_3)$):**
   - Using `Track 1c` bit-packed Boolean/tropical matrix multiplication $(\hat{A}_{k_1} \odot \hat{A}_{k_2})$ on the $m \times m$ slate ($O(K_{\text{cur}}^2 m^3 / 64)$ bit ops, `< 0.5 ms` CPU), discovers `k_1 ; k_2 ⊆ k_3` (including **transitivity** when $k_1 = k_2 = k_3$, `CLUTRR` multi-hop kinship rules, `is_a*` taxonomic inheritance, and `StepGame` vector-offset sums!).
   - Also promotes recurring 2–3 step **action compositions** $a_1 ; a_2$ that pass Phase D's **MDL / net-utility savings gate** (`Gate 1`, preventing Minton blowup!).
4. **Yoneda Domain/Range Typing & Rotated-Frame Canonicalization:**
   - Computes operator-response profiles $[\|M_k E_x\|_2, \|M_k^\top E_x\|_2]_{k=1}^{K_{\text{cur}}}$ ([set-types-geometry-v1](set-types-geometry-v1-results.md) **[read]**) to cluster entities into emergent types $\tau(x)$ (supplying out-of-type negatives and filtering `snap-critic` candidate domains).
   - For continuous rotated operator families (`SymbolicAlchemy`), uses discovered $\rho_{\text{inv}}$ antipodal pairs and orthogonal operator subspaces $U_{\text{ep}}$, evaluating persistent value weights in `[0, 1]`-reflected hyperoctahedral coordinates $\tilde{t}_r(s_r) = \frac{1 - s_r}{2} + s_r t_r$ weighted over the 48-element posterior $(\pi, s) \in B_3$, while retaining explicit episodic uncertainty over unassigned action correspondence, $\pm 1$ polarity, and uncentered stop intervals $[L_r^{\min}, L_r^{\max}]$.

---

### 2.3 Closed $\mathcal{L}_{\text{pin}}$ Pre-Image Composition & Correlated Tube Verification (`planner.py`)

Converts trained operators and discovered meta-relations into reliable plans using all validated composition invariants:

1. **Closed Constraint Grammar $\mathcal{L}_{\text{pin}}$:**
   - `(L1)` Single-slot linear half-spaces $\langle c, Z_i^{(b)} \rangle \ge \gamma$ (**no** implicit `>= 0.8` self-guards on $\mathcal{B}_{\text{struct}}$; conjoins `alive >= 0.8 ∧ pres_b >= 0.8` on $\mathcal{B}_{\text{val}}$);
   - `(L2)` $L_\infty$ difference boxes $\| (Z_j^{(b)} - Z_i^{(b)}) - \delta \|_\infty \le \epsilon$;
   - `(L3)` Tolerance pins $\operatorname{Pin}(v, b, v_0, \tau_{\text{pin}})$ paired with **Hölder-robust `(L1)` margin** $\langle M v_0, Z_u^{(b)} \rangle \ge \tau + \tau_{\text{pin}} R_{u,b}$ ($R_{u,b} = \sup_{z \in \mathcal{D}_{u,b}} \|M^\top z\|_1$);
   - `(L4)` Coupled simplex bounds $\sum_j E_{r,i,j} \le \hat{C}_r^+$ (**distinguishing confirmed bounds from provisional capacity hypotheses** inferred from max observed degree + blocked attempts!).
2. **Pre-Image Regression, Protected `s_start` Links, & Conservative Threat Resolution:**
   - Pulls goal bundles back via exact affine substitution $T_m^{-1}(\mathcal{C})$, ranking concrete entity bindings via `DynamicViews3Core` + `DAVI` scores while **retaining all feasible alternatives $D_q$** for backtracking.
   - Keeps initially satisfied conditions protected as $s_{\text{start}} \xrightarrow{H_m} s_m$ and checks connected-component `(L4)` feasibility.
   - Flags candidate interval threats via the conservative lower envelope $\min_{v \in \{Z_A\} \cup \mathcal{R}} \langle c, v \rangle + \sum_{T: \langle c, d_T \rangle < 0} \langle c, d_T \rangle < \gamma$ (using reachable bounds on `Copy` sources), branching on **internal `shift ≺ reset` orderings** as well as external `promote`/`demote`.
   - Routes coupled single-entity navigation (`coord ⊕ dir` or graph `at`) through fast zero-clone wavefront bridges guided by trained `DAVI` $\hat{d}_\psi(E_s, E_g)$.
3. **Mandatory Neural Rollout Gate & Correlated $K^2$ Sensitivity Tubes:**
   - Every candidate total plan $\pi = (m_1, \dots, m_K)$ **must** pass forward simulation through the **trained** operators, propagating shared parameter sensitivity $L_{k,m} = J_{z,m_k} L_{k-1,m} + \mathbb{I}[m_k=m] J_{\theta,m_k}$ ($K^2 \Sigma_{\theta,m}$) separately from i.i.d. $\Upsilon_k^{\text{aleat}}$ ($K \Sigma_{\text{aleat}}$) and checking the **Boole union-bound floor** $\underline{P}_{\text{joint}}(\pi) \ge \tau_{\text{exec}}$.

---

### 2.4 Two-Part Epistemic Exploration & Pre-Action Prompt Grounding (`explorer.py`, `grounder.py`)

1. **Two-Part Experiment $\pi_{\text{exp}} = \pi_{\text{prep}} \circ (a_{\text{probe}})$ & Cold-Start Fallback:**
   - Ranks under-probed operator/prototype cells $\mathcal{C}_{\text{epist}}(a_{\text{probe}}, \alpha) \in \mathcal{L}_{\text{pin}}$ by `DynamicViews3Core` view-disagreement (`peer_u_max` across the 3 views!) + applicability/parameter covariance + incomplete-preimage / cut-set relevance.
   - Plans **only the preparation prefix $\pi_{\text{prep}}$** under conservative floor $\tau_{\text{prep}}$ (explicitly allowing $\hat{C}_r^+ \mapsto \hat{C}_r^+ + 1$ to challenge provisional capacity hypotheses!), and appends the **exempt terminal probe $a_{\text{probe}}$** governed by a separate **probe risk budget** $\text{Risk}(\hat{\mu}_{K-1}, a_{\text{probe}}) \le B_{\text{probe}}$.
   - **Cold-start fallback ($\pi_{\text{prep}} = ()$):** When no $\pi_{\text{prep}}$ meets $\tau_{\text{prep}}$, selects the highest-disagreement/least-tried immediate legal action within $B_{\text{probe}}$.
2. **Pre-Action Prompt Grounding:**
   - On terminal $r_T > 0$, aligns `prompt_tokens` with `DynamicViews3Core` embeddings of **pre-action target state $\hat{Z}_{T-1}$** (preserving pre-pickup coordinates!) and relative spatial offset $\hat{z}_{e^*}^{(\text{coord})}(T-1) - \hat{z}_{\text{anc}}^{(\text{coord})}(T-1)$ around relational pivot tokens (`"left of"`).

---

## 3. Step-by-Step Execution Plan for the Handover Agent

Carry out these six milestones in strict order (do **not** skip ahead):

1. **Step 1 — Core Package (`src/trained_core/`):**
   Implement `substrate.py`, `meta_relations.py`, `planner.py`, `explorer.py`, `grounder.py`, and `agent.py` (`TrainedOperatorAgent` exposing `episode_reset()`, `select_action()`, `observe()`, `export_persistent_state()`, `import_persistent_state()`, strictly `< 5,242,880 B` including all trained PyTorch tensors).
2. **Step 2 — Dev-Only Verification Suite (`tests/test_trained_core_dev.py`):**
   Before touching any evaluation adapter or benchmark, pass **100%** of unit tests on minimal Dev worlds ONLY:
   - `test_training_is_real_and_non_idle`: verify loss decreases, `||ΔB||_2 > 0`, `||ΔE||_2 > 0`, and `untrained_random_weights_core` fails (`<= 0.25`) where `trained_core_full` succeeds (`>= 0.85`);
   - `test_meta_relation_discovery`: on a synthetic `Dev-M1` relation/action toy world, verify unsupervised discovery of **inverse** (`left ↔ right`, `pickup ↔ drop`), **symmetry**, **transitivity** (`is_a*`), and **2-hop composition** (`r1 ; r2 -> r3`) with zero hardcoded relation names;
   - `test_formal_composition_invariants`: verify Hölder-padded pins, unguarded structural `alive <= 0.2` / `pres <= 0.2`, provisional `(L4)` capacity challenge (`1 -> 2`), mixed reset-then-shift internal ordering (`x=10, x-=2 ≺ x:=1`), $1-t$ $B_m$ reflection, $K^2$ sensitivity tubes, and bias-corrected `(w, q, s)` separation;
   - `test_unscripted_dev_d1_d2`: unscripted cold-start solve rate `>= 0.80` on `LockSwitchWorld` (wrong-key + switch), `VectorShiftGridWorld` (2D DoorKey + `NoisySensoryScrambler(sigma=0.15)`), rotated `VectorShiftEpisodicWorld`, and `VectorShiftPromptWorld` (relational `"left of"`).
3. **Step 3 — Freeze Gate Commit:**
   Verify `src/general_core/` SHA `e3c3f115...` is untouched, audit all adapters (`< 120` LOC, `0` AST violations), compute `compute_core_sha256(Path("src/trained_core"))`, and commit `src/trained_core/` + `docs/phase-h-op-contract.md` (`git.dirty == false`).
4. **Step 4 — Dev Smoke (`seed 523`) & Mandatory Stop-Gate:**
   Run the full unseen suite + ablations (§4) on **`seed 523`**, writing deterministic `reports/phase-h-op-smoke.json.gz` (`mtime=0`) and `reports/phase-h-op-smoke-runtime.json`.
   - **STOP-GATE:** If *any* primary smoke bar in §4.3 fails on `seed 523`, **HALT and report the diagnosis — do NOT run confirmation seeds `736–740`!**
5. **Step 5 — Fresh 5-Seed Confirmation (`seeds 736–740`, ONLY if Step 4 Passes):**
   Run `seeds 736–740` with SHA-locked `src/trained_core/` (`git.dirty == false`) + bit-exact replay check on `seed 736`, recording deterministic `.json.gz` and `-runtime.json` receipts per [computation-reporting.md](computation-reporting.md).

---

## 4. Unseen Evaluation Suite, Mandatory Ablations & Pass Bars

### 4.1 Unseen Benchmarks (Via Untouched `< 120` LOC Adapters + New Relational/Meta Track)
1. **`Alien-H1a` (`BoxPush` 6×6 & `AlchemyCraft`)** (`alien_h1a_adapter.py`, `79` LOC);
2. **Official Untouched `SymbolicAlchemy`** (`symbolic_alchemy_adapter.py`, `49` LOC — $O(3)$ per-episode rotations + `+12` bonus + $\rho_{\text{inv}}$ opposite-potion discovery);
3. **`MiniGrid/BabyAI` Structural (`DoorKey-5x5`, `Unlock`)** & **Prompt Suite (`GoToObj`, `GoToLocal`, `PickupLoc`)** (`babyai_adapter.py`, `109` LOC);
4. **Relational Meta-Induction Slice (`CLUTRR` clean graph `k=2..6` via `< 60` LOC `RelState` graph adapter):** directly tests unsupervised 2-hop/multi-hop meta-relation composition ($\rho_{\text{comp}}$ & $\rho_{\text{inv}}$) in the **exact same frozen `src/trained_core/`**!
5. **`NoisySensoryScrambler` ($\sigma = 0.15$) Track** across `DoorKey-5x5`, `BoxPush`, and `GoToObj`.

### 4.2 Mandatory Comparators & Mechanism Ablations
1. `trained_core_full`: Complete `src/trained_core/`.
2. `untrained_random_weights_core`: **Critical training proof** — freezes random initial neural weights (`DynamicViews3Core` + `DAVI` + adapters) with training disabled.
3. `no_meta_relation_discovery`: Disables §2.2 ($\rho_{\text{inv}}, \rho_{\text{sub}}, \rho_{\text{comp}}$ discovery & coupling).
4. `h1a_v2_neurosymbolic_baseline`: Frozen `src/general_core/` (`SHA e3c3f115...`).
5. `no_epistemic_prefix_1step_only`: Replaces §2.4 `checked_prefix ∘ probe` with 1-step novelty.
6. `iid_tube_no_reset_envelope`: Disables $K^2$ parameter sensitivity & reset-then-shift envelope.
7. `random_legal` & Domain Oracles.

### 4.3 Pre-Committed Pass Bars (Smoke `523` Gate & `5/5` Confirmation `736–740`)
1. **Training & Meta-Relation Proof:**
   - `trained_core_full` beats `untrained_random_weights_core` by **`>= +0.40`** solve/accuracy margin across tasks;
   - `CLUTRR` unseen `k=3..6` relational composition accuracy **`>= 0.85`**, beating `no_meta_relation_discovery` by **`>= +0.25`**;
   - Discovers `>= 2` verified inverse/antipodal operator pairs ($\rho_{\text{inv}}$) online on `SymbolicAlchemy` / `MiniGrid`.
2. **Unseen Interactive Competence (Closing `H.1a-v2`'s `0%` Gaps):**
   - `DoorKey-5x5`, `Unlock`, & `AlchemyCraft` late solve **`>= 0.70`** (vs. `0.00` in `H.1a-v2`);
   - `BoxPush` late solve **`>= 0.60`** (vs. `0.25`); `SymbolicAlchemy` eval reward **`>= 165.0` (`>= 60%` oracle)**;
   - `PickupLoc` late solve **`>= 0.60`**, `GoToObj`/`GoToLocal` **`>= 0.75`**.
3. **Noise Resilience, Scrambling Invariance, Speed, & `< 5 MiB` Budget:**
   - `NoisySensoryScrambler` ($\sigma = 0.15$) retains **`>= 80%`** of clean solve rate; discrete `RelStateScrambler` delta **`<= 0.02`** (exact `0.00` up to seeded init);
   - Late surprise rate **`<= 0.05`**, P50 inference latency **`<= 8.0 ms/step`** on single-thread CPU (with online/consolidation training CPU time reported transparently and separately per [cpu-efficiency-design-constraint.md](cpu-efficiency-design-constraint.md) & [computation-reporting.md](computation-reporting.md)), and complete uncompressed serialized checkpoint **`< 5,242,880 B`** (`~2.5–3.0 MiB` incl. `DynamicViews3Core` + `DAVI` weights) with exact round-trip prediction match.
