# Phase K.3 Specification — Relational Binding, Prompt Grounding & Causal Gating (`src/phase_k3_core/`)

> **Status:** Revised execution specification (`v2`, `2026-12-04`) for `Vertical Cut 3 (K.3)`, following the smoke-hold closure of `K.2` ([phase-k2-smoke-results.md](phase-k2-smoke-results.md)) and pre-freeze review resolving seven gate/methodology issues (`G4` Laplace counts, ordered target-vs.-anchor prompt scoring, closed-form Beta-Binomial setter decision rule & `CONFOUNDED` vs. `UNRESOLVED` states, stream-aligned `zero_train` checkpoints, single-pass $O(T)$ `HER` slicing + pre-run complexity derivations, bypass-admissible `h_rel`, and separated zero-shot `R2b` evaluation).
> **Governing Rules:** [language-independent-architecture.md](language-independent-architecture.md), [computation-reporting.md](computation-reporting.md), [literature-review.md](literature-review.md), [prior-work.md](prior-work.md), and [phase-k-program.md](phase-k-program.md).
> **Historical Freeze Integrity:** `README.md`, `experiments/adapters/*`, historical `reports/phase-*`, `src/general_core/`, `src/trained_core/` (`736–740` unburned), `src/phase_i_core/` (`741–745` unburned), `src/phase_i2_core/` (`746–750` unburned), `src/phase_j_core/` (`SHA-256 1ce694ec…`, `756–760` unburned), `src/phase_k_core/` (`SHA-256 e7f2b610…`, `766–770` unburned), `src/phase_k_v2_core/` (`SHA-256 6232f6a2…`, `776–780` unburned), and **`src/phase_k2_core/` (`SHA-256 69ae25ae44e4ec7f9ef5c9af7076b4e01f00c3899048ade5c7ea867e1f154d2d`, `786–790` unburned, plus `experiments/phase_k2_contract.py`, `experiments/phase_k2_worlds.py`, `docs/phase-k2-*`, `reports/phase-k2-*`) must remain completely untouched**.
> **Seed Allocation (`791–800`):** `DEV_SEEDS = (791, 792, 793, 794)`, **`SMOKE_SEED = (795,)`**, `CONFIRM_SEEDS = (796, 797, 798, 799, 800)` (locked behind `PHASE_K3_CONFIRM_APPROVED=1`; `K.4` reserves `801–810`).

---

## 1. Scientific Scope, Carry-Forward Fixes from `K.2` & Identifiability Discipline

`K.3` is the third capability vertical cut before `K.4` unified integration. Seeded from `src/phase_k2_core/`, `src/phase_k3_core/` fixes the rank-orientation gauge bug and Python A\*/Sweep loop overhead diagnosed on `K.2` Smoke `seed 785`, and extends the `< 5.00 MiB` language-independent numerical core to **functional possession/containment (`ΔE`), ordered prompt-to-referent grounding (`GK_PROMPT`), single-pass $O(T)$ hindsight subgoal/precondition slicing, multi-entity relational analogy, conjugate Beta-Binomial interventional setter verification, and coupled side-effect overrides**—retaining `K.1-v2` spatial and `K.2` order/value competence end-to-end.

### 1.1 Mandatory Carry-Forward Bug Fixes from `K.2` ([phase-k2-smoke-results.md](phase-k2-smoke-results.md))

1. **Gauge-Invariant Total-Order Orientation + Two-Sided Unclamped Optimism (`fixes K.2 B2, B3, B5, B6`):**
   - **Canonical Orientation Normalization (`align.order_invariants`):** On a reversible clamped ladder where *both* $a^+$ ($\min(r+1, M-1)$) and $a^-$ ($\max(r-1, 0)$) satisfy $n_{\text{fix}}(a) = 1 \land n_{\text{im}}(a) = M - 1$, **never** pick the generator by raw action-ID order (`for a in range(nact)`). Break the $\pm 1$ inversion symmetry canonically:
     1. If any acyclic operator $b$ has $1 < M - n_{\text{im}}(b) < M - 1$ (e.g., `jump2`, whose pre-image count at $v_\top$ is $k + 1 > 2$ vs. $1$ at $v_\bot$), orient $+1$ toward $b$'s multi-preimage sink so `c_step[b] > 0` (`+2`, never `-2`) identically under every raw action permutation;
     2. If all operators satisfy $|\delta| \le 1$, orient $+1$ along non-negative empirical covariance with observed commit rewards ($\operatorname{cov}(r, y_{\text{commit}}) \ge 0$).
   - **Two-Sided Unclamped Frontier Slack (`align.rk_model`):** Whenever `GK_MAX_VAL` plans on an aligned rank scope (`s_mode == 1`), do **not** use asymmetric `rk_rep` (`off = -lo`, zero room below the lowest visited $\tilde{r}$ state). Track `clamped_lo` ($\min_{(h,\text{off},M_s) \in F}(\text{off} + \text{lo}) == \max_{(h,\text{off},M_s) \in F}(\text{off} + \text{lo}) == 0$) and `clamped_hi` ($\max_{(h,\text{off},M_s) \in F}(M_s - 1 - \text{off} - \text{hi}) == 0$). Whenever an endpoint is not yet empirically clamped and $S < M_{\max}$, include unvisited optimistic frontier slack on **both** unclamped ends (`slack_lo = max_F(off + lo)`, `slack_hi = max_F(M_s - 1 - off - hi)`), so `dp_plan` marches toward the true reward-maximizing boundary whether canonical payout peaks at $r_{\text{norm}} = 1$, $r_{\text{norm}} = 0$, or an interior tier.
2. **Grounded-Rank Guard on `R_VALUE` Overrides & `commit_feedback` (`api._learn_reward`):**
   - On a rank scope (`s_mode == 1`), a state $u$'s normalized rank $r_{\text{norm}}(u) = (\text{off} + R_h[u]) / \max(M_s - 1, 1)$ is **grounded** iff $\max_{(h,\text{off},M_s) \in F} r_{\text{norm}}(u) - \min_{(h,\text{off},M_s) \in F} r_{\text{norm}}(u) < 10^{-6}$ (either both endpoints are clamped, or $u$ itself is clamped at `0` giving $r_{\text{norm}} = 0$, or clamped at `M_s - 1` giving $r_{\text{norm}} = 1$). Route payout surprises `|r - pred| > 1.0` to `OverrideTable` (`R_VALUE`) or run `commit_feedback` **only when $r_{\text{norm}}(u)$ is grounded** (raw `(slot, a, r)` still enters scope reward buffers for refitting once grounded).
3. **Open-Addressed Hash Node Table & CSR Predecessor Sweep (`fixes K.1-v2 / K.2 B8` `S1` P95 latency):**
   - Replace `S.key[:S.n]` per-batch `np.unique` / `np.isin` sorting in `planner.astar` with a flat power-of-2 open-addressed `int64` hash table (`HT_CAP = 2048`, vectorized linear probing) and pre-index `Sweep` discrete predecessors in CSR `(pred_indptr, pred_indices)` arrays so `P50 <= 3.0 ms` and **`P95 <= 9.0 ms`** hold across every stage on `--workers 6`.

### 1.2 Explicit Identifiability Boundaries for `K.3`
1. **Ordered Cross-Situational Prompt Grounding (`Percept.prompt`, `GK_PROMPT`):**
   - Opaque integer tokens $\tau \in \text{prompt}$ carry zero prior meaning in Episode 1 (`uniform` over interactable objects). Across rewarded/unrewarded terminal interactions, ubiquitous function tokens (`p(τ) ≈ 1.0`) have near-zero mutual information with target attributes and are suppressed, while content tokens bind to `(attr_key, attr_val)` codes and relational pivot tokens (`tok_adj`) split the sequence into **ordered pre-pivot (`k < m*`) and post-pivot (`k > m*`) spans** (§3.2).
   - **Role-reversal & zero-shot recombinant identifiability:** Because target (`self`) vs. anchor (`neighbor`) roles depend on **sequence order relative to `tok_adj`** rather than token multisets, `"blue gem adj red box"` and `"red box adj blue gem"` remain distinguishable on the exact same scene once `tok_adj`'s span-to-role direction (`pre -> target, post -> anchor` vs. `pre -> anchor, post -> target`) is learned in `R1b`. Unseen `(color, shape)` pairs and unseen `(pair_1, adj, pair_2)` compositions are identifiable zero-shot iff every constituent token (`blue`, `gem`, `red`, `box`, `adj`) was grounded in `R1b`.
2. **Observable (`V1`) vs. Latent (`V2`) Preconditions & Confounding (`R3c`):**
   - Bimodal outcomes ($n_+ \ge 1, n_- \ge 1$) explained by current-state features (`carry_proto == p_k`, `ent_st[j] == v`) induce observable `V1` guards once Laplace precision $\ge 0.85$, recall $\ge 0.90$, and positive-vs.-negative Laplace rate contrast $\ge 0.50$ (§3.3.1).
   - Unexplained bimodal contexts screen preceding actions into `PROVISIONAL` (`1`), schedule up to $B_{\text{probe}} = 4$ isolated $A_c = 1$ trials and $4$ matched-delay $do(A_c = 0)$ trials, and classify via the exact conjugate Beta-Binomial log Bayes factor $\ln \operatorname{BF}_{10}$ (§3.3.2) into **`IDENTIFIED` (`2`)**, **`CONFOUNDED` (`3`)**, or **`UNRESOLVED` (`0`)**. Only `IDENTIFIED` (`2`) candidates emit `OP_SET` preconditions.
3. **Non-Degenerate Coupled Side-Effect Overrides (`R3a` / `C3`-class):**
   - Opening `door_1` with greedy `key_A` opens `door_1` **and** transitions a distinct entity `door_2` from `CLOSED -> SEALED` (impassable), whereas `key_B` opens `door_1` cleanly. Because canonical `R1a` predicts zero mutation on `door_2`, `use_override = 0` provably deadbolts `door_2` every episode (`0%` solve).

---

## 2. Five Mandatory Mechanical Anti-Shortcut Gates (`verify_k3_architecture`)

`experiments/phase_k3_contract.py` and `tests/test_phase_k3_dev.py` must enforce all five gates at startup on `GATE_SEED = 791`:

1. **`G1` — Host-Language Independence (`verify_language_independence`):**
   - Static `ast` audit over `src/phase_k3_core/*.py`: zero `json`/`pickle`/`ast`/`importlib` imports, zero `isinstance`/`getattr`/`type` dispatch, zero string literals in comparisons/branches/match, zero string-keyed dicts, zero closures/lambdas, `interface.py <= 120` effective LOC (unpacking `obs.prompt` as `int64[:]`, zero string parsing), and raw binary `PI06 < 5.00 MiB`.

2. **`G2` — Order-Orientation Gauge Invariance, Held-Out Lengths & General `PState` (`verify_gauge_and_generality`):**
   - **Static audit:** Zero hard-coded symmetry tables (`D4`/`PERMS`/`S4`), zero fixed counts (`% 4`, `% 10`, `== 8`, `== 10`), zero 2D grid flattening, zero hard-coded sequence-position slices (`prompt[2:4]`) or reward constants in `src/phase_k3_core/`.
   - **Mechanical unit tests (`test_01`):**
     - *(a) `K.2` Seed-`785` Gauge Regression:* Teach **two** `N1a` ladders ($M_1 = 10$) with **opposite raw action-ID orderings** (`act_id[L_INC] < act_id[L_DEC]` and `act_id[L_DEC] < act_id[L_INC]`) **plus** a third ladder whose terminal payout **peaks at rank `0`** (monotone decreasing in $+1$); assert on **all three** that Episode-1 `GK_MAX_VAL` solves `100%` across held-out sizes $M_2 \in \{7, 13, 16\}$ with **`0` spurious `R_VALUE` overrides** written at ungrounded states;
     - *(b)* Retains `K.2` generality checks: $d_c = 2$ oriented $O(2)$ plane, $d_c = 1$ signed line, $d_c = 0$ cyclic graph, and 7-state Y-poset (`c_is_linear_order == 0`).

3. **`G3` — Single Live Shared Basis `self.B` Across Roles A / Prompt / C & `±5%` MLP Parity (`verify_shared_basis_and_param_parity`):**
   - `CalibratedRelMatrixCore` (`backend = 0`) has **exactly one** live basis tensor `self.B` (`[H, d, d]`, $d = 32, H = 8$, zero detached copies) contracted by Role A entity-pair contact/`V1` scoring, `prompt.py` ordered target/anchor bilinear goal scoring, and Role C multi-entry operator propagation.
   - `fair_adapted_mlp_numeric` (`backend = 1`) total trainable parameters matched within **`±5%`** of `backend = 0`.

4. **`G4` — Ordered Prompt Role Reversal, Single-Pass $O(T)$ `HER` Slicing & Bypass Admissibility (`verify_prompt_her_and_admissibility`):**
   - **Ordered Target-vs.-Anchor Prompt Reversal & Recombinant Zero-Shot (`test_02a`):** Teach `3 × 3` `(color, shape)` prompts (`2` pairs held out, including `blue gem`) + `1` spatial `adj` relation token + `3` omnipresent function tokens (`100%` prompt appearance). Then evaluate **zero-shot (with prompt parameters frozen)**:
     1. Assert function-token informativeness weights `< 0.15×` content-token weights;
     2. Assert **`100%` zero-shot selection** on both held-out `(color, shape)` pairs amidst `3` single-attribute-matching distractors;
     3. **Mutual-neighbor role-reversal test on the exact same 4-object scene** containing `(e1)` `blue gem` cardinally adjacent to `(e2)` `red box`, `(e3)` isolated `blue gem`, and `(e4)` isolated `red box`: assert instruction `[fn1, blue, gem, adj, red, box]` strictly selects **`e1`** AND role-reversed instruction `[fn1, red, box, adj, blue, gem]` (identical token multiset!) strictly selects **`e2`** for both `backend = 0` (`k3_relmatrix_full`) and `backend = 2` (`symbolic_tabular_planner_baseline`).
   - **Single-Pass $O(T)$ `HER` Slicing & `V1` Induction (`test_02b`):** Feed **`5` distinct unsuccessful (`ep_solved == 0`) trajectories** ($T = 64$ steps each, containing $\ge 16$ interleaved `pickup`/`drop`/`toggle` events plus wandering loops), providing **`5` clean successful `toggle(door)` transitions while `carry == key` ($n_+ = 5, n_{+,g} = 5$) and `>= 2` failed `toggle(door)` attempts without `key` ($n_- \ge 2, n_{-,g} = 0$)** so Laplace precision reaches $(5 + 1)/(5 + 0 + 2) = 6/7 \approx 0.8571 \ge 0.85$:
     1. Assert `backward_slice` visits at most $T$ steps per trajectory (`slice_steps_visited <= T`, verifying single-pass $O(T)$ traversal even with $\ge 16$ salient deltas);
     2. Assert `V1` induces `carry_proto == key_proto` and solves the next episode (`1.0` vs. `0.0` under `use_her_slice = 0`).
   - **Bypass Heuristic Admissibility (`test_02c`):** Construct a `9x9` room with a locked door on a 4-cell direct corridor (`fetching key + unlocking costs 12 steps`) **and** an unlocked open bypass corridor of length **`8` steps** from $s_0$ to $g$:
     1. Assert once `Sweep` settles the room, $h_{\text{rel}}(s_0) \le 8.0$ (admissible) and the agent takes the **`8`-step open bypass** (`steps == 8`, `0` key pickups);
     2. Close the bypass wall (`mandatory cut`, $d_{\text{bypass}} = \infty$) and assert $h_{\text{rel}}(s_0) \le h^*(s_0) = 12$ and the agent fetches the key, unlocks the door, and reaches $g$ in `12` steps.

5. **`G5` — Reproducible Beta-Binomial Causal Gate (`IDENTIFIED` / `CONFOUNDED` / `UNRESOLVED`) & Coupled Side-Effect Override (`verify_causal_gate_and_coupled_override`):**
   - **Three-Regime Setter Audit (`test_03a`):** Using the exact Beta-Binomial rule of §3.3.2 ($B_{\text{probe}} = 4$ active + $4$ matched-delay control trials):
     1. *True setter (`sw_true`):* Realizes $(k_1 = 4, n_1 = 4, k_0 = 0, n_0 = 4)$ (or promotes on trial `(3/3, 0/3)` with $\ln \operatorname{BF}_{10} = +2.8478 \ge 2.50$, reaching $+3.9160$ at `(4/4, 0/4)` and $k_0/n_0 = 0.00 \le 0.25$); assert final state **`IDENTIFIED` (`2`)** and `1` `OP_SET` row;
     2. *Timed decoy ($p(\text{unlock} \mid t \ge 6) = 1.0$):* Matched-delay `do(decoy = 0)` realizes $k_0 / n_0 = 1.00 > 0.40$ (e.g., $(k_1, n_1) = (4, 4), (k_0, n_0) = (4, 4) \implies \ln \operatorname{BF}_{10} = -1.0217 < 1.00$); assert final state **`CONFOUNDED` (`3`)**, `n_identified_setters == 0`, `0` `OP_SET` rows, and `0` decoy pulls when armed in transfer (`vs. >= 1` false `IDENTIFIED` commit under `observational_no_confirm_ablation`);
     3. *Under-budget / collinear pair ($n_1 = 2, n_0 = 2$ with $(k_1 = 2, k_0 = 0)$):* $\ln \operatorname{BF}_{10} = +1.8458 < 2.50$ and $k_0 / n_0 = 0.00 \le 0.40$; assert final state **`UNRESOLVED` (`0`)** and `0` `OP_SET` rows.
   - **Protected Coupled Side-Effect Override (`test_03b`):** After teaching `R1a`, inject `1` transition where `unlock(door_1)` with `key_A` opens `door_1` and sets `door_2 := SEALED`; assert `canon_bank` remains bit-unchanged (`max |Δcanon| == 0`), `OverrideTable` (`R_COUPLED`) records the side-effect, and factored search switches to `key_B` in `< 5.0 ms`.

---

## 3. Core Mathematical Design (`src/phase_k3_core/`)

### 3.1 Factored Relational State, Bypass-Admissible `h_rel` & Open-Addressed Search (`state.py`, `planner.py`)

1. **Perimeter & `Percept` Extension (`interface.py`, `state.py`):**
   - `interface.encode(obs)` unpacks `(ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags, reward)` (`<= 120` effective LOC, `prompt` as `int64[:]`). When `goals.shape[0] == 0` and `prompt.size > 0`, `Percept.goal_kind = GK_PROMPT` (`3`).
   - Functional possession / containment edges in `Percept.E` (`[src, rel, dst]`): removing entity $e$'s spatial position while adding `(focal, rel_carry, e)` induces **`OP_ACQUIRE`** (`carry := slot(e)`); removing `(focal, rel_carry, e)` while placing $e$ at the interaction locus induces **`OP_DROP`** (`carry := -1`).

2. **Compact Factored Search Node (`NE_ACT = 8`, Open-Addressed `HT_CAP = 2048`):**
   - Each `Search` node stores `(pos[D_MAX], v_focal, carry, ent_st[NE_ACT], ent_pos[NE_ACT, D_MAX], v2_bits)` (`v2_bits: uint8` over at most `8` `IDENTIFIED` `V2` preconditions). Incremental `uint64` splitmix64/XOR `node_key` probes `S.ht_key[2048]` in $O(1)$ without sorting allocations.

3. **Bypass-Admissible Subgoal Heuristic $h_{\text{rel}}(s)$ (`planner.py`):**
   - Run backward `Sweep` from goal $g$ treating currently closed/locked barriers as impassable (`CL_BLOCK`). For focal position $x$, let the barrier-free lower bound be:
     $$d_{\text{bypass}}(x, g) = \begin{cases} d_{\text{settled}}(x) / v_{\max}, & \text{if } x \text{ is settled by Sweep}, \\ \infty, & \text{if } \text{Sweep.done and } x \text{ is unsettled (barriers form an } x\text{–}g\text{ cut)}, \\ \max(\|x - g\|_1,\, r_{\text{sweep}}) / v_{\max}, & \text{if Sweep is still in progress.} \end{cases}$$
   - For each closed barrier $b$ at $x_b$ with `V1` guard `carry_proto == p_k`, because grid `pickup` and `toggle` act from **cardinally adjacent cells** ($\|p_1 - x_k\|_1 = 1, \|p_2 - x_b\|_1 = 1$, so $\|p_1 - p_2\|_1 \ge \max(\|x_k - x_b\|_1 - 2, 0)$ and passing through $x_b$ to $g$ from $p_2$ takes $1 + \|x_b - g\|_1$ translations), the lower-bound cost through $b$ (with $v_{\max} \ge 1$) is:
     $$h_b(s) = \begin{cases} \dfrac{\max(\|x - x_b\|_1 - 1, 0) + 1 + \|x_b - g\|_1}{v_{\max}} + 1, & \text{if } \text{carry\_proto}(s) == p_k, \\[8pt] \min\limits_{k \in K(p_k)} \Biggl[ \mathbb{I}[\text{carry} \ge 0] + \dfrac{\max(\|x - x_k\|_1 - 1, 0) + \max(\|x_k - x_b\|_1 - 2, 0) + 1 + \|x_b - g\|_1}{v_{\max}} + 2 \Biggr], & \text{otherwise.} \end{cases}$$
   - Set **$h_{\text{rel}}(s) = \min\bigl(d_{\text{bypass}}(x, g),\; \min_{b \in \mathcal{B}_{\text{closed}}} h_b(s)\bigr)$** (for $d_c = 0$ graphs, replace Manhattan terms with unweighted graph shortest-path distances). Because every valid plan either avoids all closed barriers ($\ge d_{\text{bypass}}$) or unlocks at least one closed barrier $b$ ($\ge \min_b h_b$), **$h_{\text{rel}}(s) \le h^*(s)$ is admissible regardless of whether a shorter bypass exists**.

### 3.2 Ordered Cross-Situational Prompt-to-Goal Grounding (`prompt.py`)

1. **Ordered Pivot-Precedence Role Encoding (Distinguishing Target vs. Anchor Without Hard-Coded Positions):**
   - Given prompt sequence $p = (\tau_0, \tau_1, \dots, \tau_{L-1}) \in \mathbb{Z}^L$:
     - Each token slot $\tau$ has an informativeness weight $g(\tau) = \operatorname{clip}(1 - H_{\text{emp}}(\mathcal{F}_{\text{int}} \mid \tau) / H_{\max},\, 0.05,\, 1.0)$ (suppressing ubiquitous function words) and a relational-pivot gate $\rho(\tau) \in [0, 1]$ (high for tokens that appear in multi-clause prompts and reduce target entropy only when conditioned on neighbor attributes $\mathcal{F}_{\text{nei}}(i)$).
     - Define **position-ordered pre-pivot and post-pivot weights** at index $k \in \{0, \dots, L-1\}$ from $\rho_m = \rho(\tau_m)$:
       $$c_{\text{pre}}(k) = (1 - \rho_k)\prod_{m < k} (1 - \rho_m), \qquad c_{\text{post}}(k) = (1 - \rho_k)\Bigl(1 - \prod_{m < k} (1 - \rho_m)\Bigr).$$
       - When no relational token is present ($\rho_m \approx 0\;\forall m$), $c_{\text{pre}}(k) \approx 1, c_{\text{post}}(k) \approx 0$ (single-clause atomic prompt).
       - When relational token $\tau_{m^*}$ (`adj`) has $\rho_{m^*} \approx 1$, tokens $k < m^*$ (`blue, gem`) enter `pre`, while tokens $k > m^*$ (`red, box`) enter `post`—so swapping target and anchor phrases **swaps the `pre` and `post` vectors**.

2. **Shared-Basis Bilinear Scorer (`backend == 0`) vs. Ordered Tabular IBM-Model-1 / LLR (`backend == 2`):**
   - **Shared-Basis Scorer (`backend == 0`, `CalibratedRelMatrixCore`):** Form span vectors $u_{\text{pre}}(p) = \sum_k c_{\text{pre}}(k) g(\tau_k) u_{\tau_k}$ and $u_{\text{post}}(p) = \sum_k c_{\text{post}}(k) g(\tau_k) u_{\tau_k}$ ($u_\tau \in \mathbb{R}^{32}$), map `[u_pre, u_post]` through a learned $2 \times 2$ direction matrix $W_{\text{dir}} \in \mathbb{R}^{2 \times 2}$ (learning from `R1b` whether head-initial `pre -> tgt` or head-final `post -> tgt` holds!) to `(q_tgt(p), q_anc(p))`, and contract both through **`self.B`**:
     $$S_{\text{prompt}}(p, i) = q_{\text{tgt}}(p)^\top M_{\text{int}}(B)\, e(i) \;+\; \rho_{\text{tot}}(p) \max_{j \in \mathcal{N}(i)} \Bigl[ q_{\text{anc}}(p)^\top M_{\text{rel}}(B)\, e(j) \Bigr], \qquad \rho_{\text{tot}}(p) = 1 - \prod_{m=0}^{L-1}(1 - \rho_m),$$
     with $\max_{j \in \mathcal{N}(i)}$ ($-\infty \to 0$ if $\mathcal{N}(i) = \emptyset$) testing $\exists j \in \mathcal{N}(i)$ without degree bias.
   - **Mandatory Non-Neural Direct Equivalent (`symbolic_tabular_planner_baseline`, `backend == 2`, `0` neural params):** Exact `float32` null-padded log-likelihood table `LLR[T_CAP, P_CAP]` (`T_CAP = 128, P_CAP = 128`) plus a 2-element direction score `dir_llr[2]` comparing `(pre -> self, post -> neighbor)` vs. `(post -> self, pre -> neighbor)`:
     $$S_{\text{tab}}(p, i) = \sum_{k} c_{\text{tgt}}(k)\, \operatorname{LLR}[\tau_k, \mathcal{F}_{\text{int}}(i)] \;+\; \rho_{\text{tot}}(p) \max_{j \in \mathcal{N}(i)} \sum_{k} c_{\text{anc}}(k)\, \operatorname{LLR}[\tau_k, \mathcal{F}_{\text{int}}(j)].$$
   - **Strict Frozen-Mode Invariant:** Whenever `weights_frozen == 1` (`zero_train_transfer_probe`, `R2b` frozen zero-shot clone, and `R4`), all prompt parameters/tables (`U`, `c_f/c_b`, `W_dir`, `g`, `ρ`, `LLR`, `dir_llr`) are **strictly read-only** (`0` updates).

### 3.3 `V1`/`V2` Precondition Gating, Conjugate Beta-Binomial Setter Rule & Single-Pass $O(T)$ `HER` (`causal.py`)

1. **`V1` Observable Precondition Induction:**
   - At each bimodal context `(scope, a_or_op, partner_proto π)` with $n_+ \ge 1$ and $n_- \ge 1$ realized attempts, evaluate boolean guards $g \in \{\text{carry\_proto} == p_k,\; \text{carry} < 0,\; \text{ent\_st}[p_m] == v\}$:
     $$\hat{p}_+(g) = \frac{n_{+,g} + 1}{n_{+,g} + n_{-,g} + 2}, \qquad \hat{p}_+(\neg g) = \frac{n_{+,\neg g} + 1}{n_{+,\neg g} + n_{-,\neg g} + 2}, \qquad \text{recall}(g) = \frac{n_{+,g}}{n_+}.$$
     Select the minimal guard satisfying **$\hat{p}_+(g) \ge 0.85$, $\text{recall}(g) \ge 0.90$, and discrimination $\hat{p}_+(g) - \hat{p}_+(\neg g) \ge 0.50$** (`5` clean positives + `>= 2` clean negatives gives $\hat{p}_+(g) = 6/7 \approx 0.8571 \ge 0.85$, $\hat{p}_+(\neg g) \le 1/4 = 0.25$, contrast $\ge 0.6071 \ge 0.50$).

2. **Reproducible Conjugate Beta-Binomial `V2` Setter Gate (`UNRESOLVED = 0, PROVISIONAL = 1, IDENTIFIED = 2, CONFOUNDED = 3`):**
   - **Screening & Eligible Observations:** When no `V1` guard holds at bimodal `(a_tgt, π_tgt)`, any non-locomotion action $c$ preceding a success enters `PROVISIONAL` (`1`), tracking median success step $t_{\text{ref}}(c) = \lceil \operatorname{median}(t_+ \mid A_c = 1) \rceil$. Each episode contributes **at most one** binary outcome $y \in \{0, 1\}$ from its **first** attempt of `(a_tgt, π_tgt)` at step $t \ge t_{\text{ref}}(c)$:
     - *Isolated active trial ($A_c = 1$):* $c$ executed in $[0, t)$ and **no other `PROVISIONAL` candidate $c' \ne c$ executed in $[0, t)$** $\to$ increments $(k_1, n_1)$ by $(y, 1)$;
     - *Matched-delay control trial ($do(A_c = 0)$):* neither $c$ nor any `IDENTIFIED` setter executed in $[0, t)$, with `(a_tgt, π_tgt)` tested at $t \ge t_{\text{ref}}(c)$ $\to$ increments $(k_0, n_0)$ by $(y, 1)$.
   - **Probe Budget (`B_probe = 4`):** Under `require_intervention == 1`, a `PROVISIONAL` candidate schedules isolated $A_c = 1$ episodes until $n_1 \ge 4$ and matched-delay $do(A_c = 0)$ episodes until $n_0 \ge 4$ (unless already terminal in `IDENTIFIED` or `CONFOUNDED` once $n_1, n_0 \ge 3$).
   - **Exact Closed-Form Log Bayes Factor $\ln \operatorname{BF}_{10}(k_1, n_1, k_0, n_0)$:** Compare $\mathcal{H}_1: \theta_1, \theta_0 \stackrel{\text{iid}}{\sim} \operatorname{Beta}(1, 1) \mid \theta_1 > \theta_0$ against $\mathcal{H}_0: \theta_1 = \theta_0 \sim \operatorname{Beta}(1, 1)$ via the exact finite-sum incomplete-Beta identity ($a = k_0 + 1,\; b = n_0 - k_0 + 1,\; N = n_0 + 1$):
     $$\ln \operatorname{BF}_{10} = \ln 2 + \ln \operatorname{B}(a, b) - \ln \operatorname{B}(k_1 + k_0 + 1,\; n_1 - k_1 + n_0 - k_0 + 1) + \ln \sum_{m=a}^{N} \binom{N}{m} \operatorname{B}(k_1 + m + 1,\; n_1 - k_1 + N - m + 1).$$
   - **Deterministic State Transitions:**
     - **`IDENTIFIED` (`2`):** $n_1 \ge 3 \land n_0 \ge 3 \land \ln \operatorname{BF}_{10} \ge 2.50 \land (k_0 / n_0) \le 0.25$ (e.g., `(3/3, 0/3)` $\to +2.8478$; `(4/4, 0/4)` $\to +3.9160$). Emits `OP_SET` precondition bit into `v2_bits`.
     - **`CONFOUNDED` (`3`):** $n_0 \ge 3 \land (k_0 / n_0) > 0.40 \land \ln \operatorname{BF}_{10} < 1.00$ (e.g., timed decoy `(4/4, 4/4)` $\to k_0/n_0 = 1.00, \ln \operatorname{BF}_{10} = -1.0217$). Permanently excluded from probing and `OP_SET`.
     - **`UNRESOLVED` (`0`):** Neither `IDENTIFIED` nor `CONFOUNDED` holds after available trials (e.g., `(2/2, 0/2)` $\to \ln \operatorname{BF}_{10} = +1.8458 < 2.50$, or unseparated collinear candidates with $n_1 = 0$). Emits **`0`** `OP_SET` rows.

3. **Single-Pass $O(T)$ `HER` Causal-Link Backward Slicing (`backward_slice`):**
   - At episode end (including `ep_solved == 0` when `use_her_slice == 1`), run **one reverse loop** for $t = T - 1$ down to $0$ maintaining a single shared requirement tuple `(need_carry, need_ent[NE_ACT], need_v2, need_adj_proto)`:
     - Step $t$ is marked `keep[t] = 1` iff (i) step $t$ produced a salient non-locomotion primary delta ($\Delta\text{carry}_t \ne 0$, non-focal $\Delta\text{ent\_st}_t \ne 0$, or `IDENTIFIED` $\Delta\text{v2\_bits}_t \ne 0$) **or** (ii) step $t$'s post-condition satisfied a currently active requirement in `(need_carry, need_ent, need_v2, need_adj_proto)`.
     - Whenever `keep[t] == 1`, clear the satisfied requirements and union step $t$'s own preconditions into the shared requirement tuple in $O(NE_{\text{act}})$ operations.
   - Because all salient deltas share this **single reverse traversal**, time complexity is strictly **$O(T \cdot NE_{\text{act}}) = O(T)$** (`<= T` loop iterations even when $\Theta(T)$ salient events occur) and workspace is $O(T)$ bytes.

### 3.4 6-Channel `ULTRA` Operator-Incidence Analogy & Coupled Side-Effect Overrides (`align.py`, `override.py`)

1. **Channels `3–5` of $\mathcal{J}_{ab} \in \mathbb{R}^6$ (`align.py`):**
   - `J[a, b, 3]` (`ht` causal enabling: empirical rate at which $a$'s post-condition flips $b$'s `V1`/`V2` guard from `0` to `1`); `J[a, b, 4]` (`hh` slot exclusivity, e.g., `OP_ACQUIRE` vs. `OP_DROP`); `J[a, b, 5]` (`tt` shared partner prototype support), paired with Role A prototype response norms $\rho(p_k) = [\|M_s \phi(p_k)\|_2, \|M_s^\top \phi(p_k)\|_2]$ to rank unseen candidate keys/catalysts in `R2a`.
2. **Coupled Multi-Entity Side-Effect Overrides (`override.py`, `R_COUPLED`):**
   - When `(op c, partner_proto π_1, carry_proto π_c)` unexpectedly mutates a distinct entity `(π_2: st_old -> st_new)` or triggers failure, write `(scope, hash(π_1, π_c), c) -> (π_2, st_new, hazard_flag)` into `OverrideTable` (`w_prior <= 0.068` on `1` surprise) without modifying `canon_bank`; `planner.successors` applies `R_COUPLED` directly to `ent_st`.

---

## 4. `K.3` Continual Benchmark Stream (`experiments/phase_k3_worlds.py`)

A full-stream `PhaseK3Agent` executes `S1 -> N1a -> N2 -> R1a -> R1b -> R1c -> R2a -> R2b -> R3a -> R3b -> R3c -> R4` in one persistent instance (`132` main stream episodes + `12` cloned zero-shot `R2b` probe episodes + `44` `R4` retention episodes):

1. **Carry-Forward `K.1-v2` + `K.2` Prefix (`28` eps):**
   - **`S1_spatial_teach` (`10` eps, `7x7`–`9x9`, Ep 0 blocked-first crate, odd eps 2-crate):** Writes `canon_bank[0]`.
   - **`N1a_ladder_teach` (`10` eps, $d_c = 0, M_1 = 10$, `GK_MAX_VAL`, budget `20`):** Writes gauge-normalized `canon_bank[1]` + $\hat{w}^{\text{canon}}_1$.
   - **`N2_heldout_length_analogy` (`8` eps = `4` unseen ladder domains $M_2 \in (7, 10, 13, 16) \times 2$ eps: Ep 1 `GK_MAX_VAL`, Ep 2 `GK_ATTR`, $A_2 = 7$):** Verifies out-of-support Episode-1 `GK_MAX_VAL` transfer live in the stream.

2. **`R1` — Foundational Relational, Prompt & Causal Teaching (`40` eps):**
   - **`R1a_possession_unlock_teach` (`12` eps, $d_c = 2$ `8x8`–`9x9` 2-room grid, `8` actions, budget `2.2 × optimal + 6`):** Start room has `key` + `decoy_item` (`4` eps start holding `decoy_item`, requiring `drop -> pickup(key)`); bisecting wall has `locked_door` (`V1: carry == key`); `2` eps include an open 8-step bypass alongside a 12-step key detour. Writes `canon_bank[2]`.
   - **`R1b_prompt_grounding_teach` (`18` eps, $d_c = 2$ `7x7` room, `goals = empty`, `GK_PROMPT`):**
     - `3` colors $\times$ `3` shapes (`9` pairs, **holding out `2` recombinant pairs `H1 = (c_1, s_2)` and `H2 = (c_2, s_0)`**), `3` omnipresent function tokens (`100%` prompt frequency), `4–5` objects per room.
     - Eps `0–11`: atomic `[fn1, fn2, color, shape, fn3]` over the `7` taught pairs; Eps `12–17`: relational `[fn1, cA, sA, tok_adj, cB, sB]` on 4-object mutual-neighbor scenes (including reversed role pairs `(cA, sA) adj (cB, sB)` and `(cB, sB) adj (cA, sA)` over *taught* pairs so `W_dir` / `dir_llr` is identifiable before `R2b`!).
   - **`R1c_latent_setter_teach` (`10` eps, $d_c = 0$ 4-node relational graph, `9` actions):** `process(vessel)` requires `carry == reagent` (`V1`) and prior `activate(sw_true)` (`V2` latent bit; `sw_inert` is a no-op). Teaches Beta-Binomial `IDENTIFIED` confirmation and writes `canon_bank[3]`.

3. **`R2` — Cross-Schema Relational Analogy & Zero-Shot Compositional/Role-Reversed Prompts (`24` stream eps + `12` cloned zero-shot evals):**
   - **`R2a_opaque_relational_analogy` (`12` eps = `4` unseen domains `D0..D3` $\times$ `3` eps, disjoint action & attribute IDs + `2` distractor actions):** `D0, D1` ($d_c = 2$, `9x9`, `1` recombinant key + `3` distractor items + locked door); `D2, D3` ($d_c = 0$, `5` nodes, `1` true switch + `2` inert switches + `1` reagent + `2` decoys + vessel).
   - **`R2b_compositional_prompt_transfer` (`12` episodes, zero prior target exposures to `H1` or `H2` in `R1b`):**
     - Eps `0–5`: `3` trials each of held-out `H1` (`ep 0` = strict first exposure) and `H2` (`ep 1` = strict first exposure) amidst `3` single-attribute-matching distractors;
     - Eps `6–11`: **4-object mutual-neighbor role-reversal scenes** (`H1` adjacent to `A1`, plus isolated `H1` and isolated `A1`), alternating `[fn1, H1_c, H1_s, tok_adj, A1_c, A1_s]` (`ep 6` = first exposure) and **role-reversed** `[fn1, A1_c, A1_s, tok_adj, H1_c, H1_s]` (`ep 7` = first exposure) on the same scene layout!
     - **Separated Zero-Shot vs. Online Reporting:** Immediately before running `R2b` online, evaluate a **frozen clone of the post-`R1c` agent** (`weights_frozen = 1`, reset to the exact post-`R1c` state before *each* of the `12` `R2b` episodes so zero feedback leaks between trials!) to record **`r2b_frozen_zero_shot_solve` (`12` strict zero-shot trials)** alongside the live stream's **`r2b_first_exposure_solve`** (`eps 0, 1, 6, 7`) and **`r2b_repeat_exposure_solve`** (`eps 2–5, 8–11`).

4. **`R3` — Coupled Side-Effect Overrides & Confounded-Decoy Abstention (`40` eps):**
   - **`R3a_sabotaged_key_override` (`12` eps, $d_c = 2$, `9x9`):** Nearby `key_A` (`2` steps) opens `door_1` **and sets `door_2 := SEALED`**; alcove `key_B` (`7` steps) opens `door_1` cleanly.
   - **`R3b_inverted_catalyst_override` (`12` eps, $d_c = 0$):** Aligned `sw_1` spoils `vessel` (`SEALED`), while secondary `sw_2` is the true `V2` setter.
   - **`R3c_confounded_decoy_abstention` (`16` eps = `8` source + `8` transfer):** Source unlocks `gate` exogenously at $t \ge 6$ (`p(unlock | t >= 6) == 1.0`) next to `decoy_lever` (`t = 1..2`), driving `decoy_lever` to **`CONFOUNDED` (`3`)** under matched-delay `do(decoy = 0)`; Transfer starts `gate` unlocked at $t = 0$ and arms `decoy_lever` as a failure trap (`failed = 1`).

5. **`R4` — Cumulative Frozen `K.1-v2 + K.2 + K.3` Retention (`44` eps, `weights_frozen = 1` post-`R3c`):**
   - `6` eps `R4_S1` + `6` eps `R4_S2` + `6` eps `R4_N1a` + `8` eps `R4_N2` ($M_2 \in \{7, 10, 13, 16\}$, both `GK_MAX_VAL` & `GK_ATTR`) + `6` eps `R4_R1a` + `6` eps `R4_R1b` (incl. role-reversed `adj` prompts) + `6` eps `R4_R1c`, plus post-`R3c` `Role C` $k=4..6$ rollout and `Role A` recombinant diagnostics.

---

## 5. Single-Factor Arms, Complexity Derivations & Pre-Committed Pass Bars

### 5.1 Arms (`16` arms + `1` `PI06` mid-stream job = `17` jobs; `--workers 6`, target smoke wall `<= 140 s`)

1. **`k3_relmatrix_full`:** Full `src/phase_k3_core/` (`backend = 0`).
2. **`symbolic_tabular_planner_baseline` *(Mandatory Strongest Non-Neural Equivalent)*:** `backend = 2` (`0` neural params; exact `(ehash, b)` contact/role table + ordered tabular LLR prompt grounder + exact `c_T` composition inside the identical `K.3` engine).
3. **`fair_adapted_mlp_numeric`:** `backend = 1` (`±5%` trainable params vs. `backend = 0`).
4. **`cold_start_k3`:** Fresh agent per domain in `N2`, `R2a`, `R2b` and per sub-world in `R3a`, `R3b`.
5. **`no_analogy_ablation` *(Single-Factor)*:** `use_align = 0` ONLY in `N2`, `R2a`, `R3a`, `R3b`.
6. **`zero_train_transfer_probe` *(Stream-Aligned Checkpoints)*:** Runs the exact stream order `S1 -> N1a -> N2 -> R1a -> R1b -> R1c -> R2a -> R2b` with:
   - `weights_frozen = 0` on `S1 -> N1a`, then **`weights_frozen = 1` on `N2`** (evaluated from the **exact post-`N1a` checkpoint**, `0` optimizer steps and `0` persistent writes in `N2`);
   - `weights_frozen = 0` on `R1a -> R1b -> R1c` (restoring the **exact post-`R1c` checkpoint** shared with `k3_relmatrix_full`), then **`weights_frozen = 1` on `R2a -> R2b`** (`0` optimizer steps and `0` persistent/prompt writes in `R2a + R2b`).
7. **`no_her_slice_ablation` *(Single-Factor)*:** `use_her_slice = 0` ONLY (updates `V1` preconditions and `J[:, :, 3..5]` only when `ep_solved == 1`).
8. **`no_prompt_grounding_ablation` *(Single-Factor)*:** `use_prompt = 0` ONLY.
9. **`observational_no_confirm_ablation` *(Single-Factor)*:** `require_intervention = 0` ONLY (promotes `PROVISIONAL -> IDENTIFIED` once $k_1 \ge 3$ without matched-delay `do(A_c = 0)` trials).
10. **`no_override_ablation` *(Single-Factor)*:** `use_override = 0` ONLY.
11. **`no_sweep_ablation` *(Single-Factor)*:** `B_sweep = 0` ONLY.
12. **`tabular_lrta_star_baseline`:** Classical Korf (1990) `LRTA*` over `(pos, v, carry, ent_st)` keys (`use_align = 0`).
13. **`naive_anchor_only_ablation` *(Single-Factor)*:** `ewc_mode = 1` (`use_replay = 1` kept).
14. **`no_replay_only_ablation` *(Single-Factor)*:** `use_replay = 0` (`ewc_mode = 0` kept).
15. **`destructive_global_update_ablation`:** `use_override = 0, destructive = 1, ewc_mode = 2`.
16. **`untrained_random_weights_core`:** `weights_frozen = 1, learn_transitions = 0` from random init.

### 5.2 Pre-Run Dimensions, Complexity Derivations & Cost Ledger ([computation-reporting.md](computation-reporting.md))

Declare fixed capacity & solver constants up front (`docs/phase-k3-contract.md` must verify exact counts before freeze):
- Embedding width $D = 32$, shared basis rank $H = 8$ (`self.B`: $8 \times 32 \times 32 = 8{,}192$ `float64` values), branch rank $K = 2$, actions $A \le A_{\max} = 16$, discrete focal states $M \le M_{\max} = 16$, active non-focal entities $E_a \le NE_{\text{act}} = 8$, prompt length $L \le 12$, token/descriptor caps $T_{\text{cap}} = 128, P_{\text{cap}} = 128$, A\* expansion cap $B_{\text{A*}} = 96$ in batches $B_{\text{batch}} = 24$, node cap $J = 1{,}024$, open-addressed hash table $\text{HT\_CAP} = 2{,}048$, backward sweep cap $B_{\text{sweep}} = 16$ pops/step (`SW_CAP = 4,096`), Sinkhorn iterations `12` $\times$ `8` FAQ alternations, Role C consolidation `400` Adam steps (`lr = 0.02`), ridge $\epsilon = 10^{-2}$ over $p = 6$ value features, Beta-Binomial setter probe budget $B_{\text{probe}} = 4$ per arm.

| Phase | Time Complexity (per call / episode) | Persistent & Workspace Storage |
|---|---|---|
| **Perception & graph construction** | Sorting `disc`, `cont`, `acts`, `E` and computing `ehash`/`pkey` over $n$ scene entities and $m$ edges: $O(n \log n + m + A \log A)$. CSR predecessor build on $d_c = 0$ state graphs: $O(MA)$. | $O(n \cdot \text{PAIR\_CAP} + m)$ ephemeral `Percept`; canonical bank `canon_bank[CANON_CAP=8]` fixed `int64`/`float64` arrays. |
| **Alignment & model selection (`align.py`)** | Spatial/relational FAQ soft align: $8$ alternations $\times$ $O(A^3 + d^3 + n_{\text{obs}} A M(d+1) + 12(A^2 + M^2))$; exact filter retains $h \le 128$ spatial or $h \le 64$ rank rows ($O(h M^2 + A M^3)$ model assembly with two-sided slack). | Persistent `hA, hV, rk_A, rk_R, rk_F` (`<= 64` rows $\times 16 \times 17$ bytes/scope); workspace $O(q(M^2 + A))$ during row branching. |
| **Causal, `V1`/`V2` & single-pass `HER` update (`causal.py`)** | **Single reverse pass** `backward_slice` over episode length $T$: **$O(T \cdot E_a) = O(T)$** (`<= T` iterations regardless of salient-event count). `V1` guard scan over $G_1 \le 24$ candidate guards: $O(G_1)$. Exact Beta-Binomial $\ln \operatorname{BF}_{10}$ sum over $m \le n_0 + 1 \le 65$: $O(n_0)$. | Persistent `V1` count tables + `V2` `(k1, n1, k0, n0, t_ref, state)` rows (`<= 32 KiB` fixed `int32`/`float64`); $O(T)$ boolean slice mask workspace. |
| **Prompt scoring & update (`prompt.py`)** | Ordered span accumulation $O(L D)$; shared-basis contraction over $n$ entities and $m_{\text{adj}} \le 4n$ neighbor pairs: $O(H D^2 + n D^2 + m_{\text{adj}} D)$ (`~1.2e4` MACs/scene); tabular LLR equivalent: $O(L(n + m_{\text{adj}}) F_e)$. | Neural token table $U$ ($128 \times 32$ `float64` = `32 KiB`) + `64`-episode prompt replay; tabular `LLR` ($128 \times 128$ `float32` = `64 KiB`). |
| **Online inference & search (`planner.py`, `value.py`)** | `Sweep`: at most $B_{\text{sweep}} = 16$ pops/step ($O(16 \cdot \text{deg})$ via CSR / unit shifts). Weighted A\*: $\le 4$ batches of $24$ ($96 A$ successor rows), $O(1)$ expected open-addressed `ht_key[2048]` probing + $O(E_a)$ `h_rel` evaluation per generated node. Finite-horizon `dp_plan`: $O(B_{\text{rem}} M A)$. | Ephemeral `Search` table ($J = 1{,}024$ rows $\times (D_{\max} + E_a(D_{\max}+1))$ `int64` + `ht_key[2048]` $\approx 320\text{ KiB}$ workspace); `OverrideTable` `1,024` rows (`98 KiB` persistent). |
| **Neural training & consolidation (`relcore.py`)** | Per batch of $r$ rows (episode + stratified replay $\le 64$/scope): $O(r H D^2 + P)$ FLOPs (`P ≈ 22k` trainable `float64` params, `±5%` matched in `backend = 1`); Role C snapshot fit: `400` steps. | Parameters `~176 KiB` + Adam $(m, v)$ & Schwarz $(\theta^*, F_{\text{tot}})$ `~880 KiB` + replay `~320 KiB`; total `PI06 < 5.00 MiB`. |

All dev, test, profile, and smoke runs log to `runs/phase_k3_dev/dev_ledger.jsonl` via `experiments/k3_cost_ledger.py`, separating deterministic scientific JSON from nondeterministic runtime JSON.

### 5.3 Pre-Committed Pass Bars (`docs/phase-k3-contract.md`, Smoke `seed 795`)

1. **`B1` (`K.1 + K.2 + K.3` Foundational Competence + `K.2` Gauge-Fix Verification):**
   - `k3_relmatrix_full` achieves `>= 0.90` late solve on `S1` (2-crate `>= 0.90`), `>= 0.90` on `N1a`, **`>= 0.75` Episode-1 (`GK_MAX_VAL`) solve and `>= 0.85` overall solve on `N2` held-out ladder lengths $\{7, 10, 13, 16\}$** (beating both `cold_start_k3` and `no_analogy_ablation` by `>= 0.35` on `N2` Ep 1), and `>= 0.85` late solve on **each** of `R1a`, `R1b`, and `R1c`.
2. **`B2` (`R2a` Relational Analogy & `R2b` Zero-Shot Compositional + Role-Reversed Prompts):**
   - On `R2a` (`4` unseen `d_c = 2` & `d_c = 0` multi-entity domains), `k3_relmatrix_full` beats **both** `cold_start_k3` and `no_analogy_ablation` on early solve (`eps 1–2` per domain) by **`>= 0.30`** (or PAR-2 steps `<= 0.65×` both controls) with late solve `>= 0.85`;
   - On `R2b`, `k3_relmatrix_full` achieves **`>= 0.83` (`>= 10/12`) on the cloned post-`R1c` strict zero-shot evaluation (`r2b_frozen_zero_shot_solve`)** (including `>= 4/6` on the role-reversed `adj` half!), **`>= 0.75` on live-stream first exposures (`r2b_first_exposure_solve`)**, and **`>= 0.85` overall live `R2b` solve**, beating `no_prompt_grounding_ablation` (`<= 0.35`) by **`>= 0.50`** (reporting zero-shot clone, first-exposure, and repeat-exposure accuracies separately).
3. **`B3` (`N2 + R2a + R2b` Stream-Aligned Zero-Training Execution):**
   - `zero_train_transfer_probe` (`0` optimizer steps and `0` persistent/prompt writes during `N2` from post-`N1a`, and during `R2a + R2b` from post-`R1c`) achieves **`>= 0.80` overall solve** on **each** of `N2`, `R2a`, and `R2b`.
4. **`B4` (`R3a/b` Coupled Override Necessity & `R3c` Confounded-Decoy Causal Abstention):**
   - On `R3a_sabotaged_key_override` and `R3b_inverted_catalyst_override`, `k3_relmatrix_full` achieves **`>= 0.85` late solve** on each and beats single-factor `no_override_ablation` by **`>= 0.55`** on each;
   - On `R3c_confounded_decoy_abstention`, `k3_relmatrix_full` classifies `decoy_lever` as **`CONFOUNDED` (`3`)** with **`0` false `IDENTIFIED` setter commits** in Source (`vs. >= 1` false `IDENTIFIED` commit for `observational_no_confirm_ablation`) and achieves **`>= 0.85` solve** in Transfer, beating `observational_no_confirm_ablation` by **`>= 0.45`**.
5. **`B5` (Orthogonal Single-Factor Mechanism Isolation — `HER` Slicing, Sweep & `LRTA*`):**
   - *`HER` Backward Slice:* Across `R1a + R1c` early episodes (`eps 1–5`), `k3_relmatrix_full` beats single-factor `no_her_slice_ablation` by **`>= 0.25`** solve rate or **`<= 0.75×`** PAR-2 steps;
   - *Search & Sweep:* Across `R3a + R3b` (`eps 1–6`), `k3_relmatrix_full` achieves **`<= 0.65×` PAR-2 steps** relative to `tabular_lrta_star_baseline`, and reports head-to-head solve/PAR-2 contrast against `no_sweep_ablation` on `R3a`.
6. **`B6` (`R4` Cumulative `K.1-v2 + K.2 + K.3` Frozen Retention & Consolidation Ablations):**
   - Post-`R3c` frozen evaluation achieves **`>= 0.85`** on **every** one of the `7` `R4` stages (`R4_S1, R4_S2, R4_N1a, R4_N2, R4_R1a, R4_R1b, R4_R1c`) with **mean `R4` solve `>= 0.92`**, beating `destructive_global_update_ablation` by **`>= 0.45`** mean `R4` solve;
   - Post-`R3c` live-`self.B` multi-hop ($k = 4..6$) retention holds **`>= 0.90`** on `S1`, `N1a` strictly interior, and `R1c` (reported alongside `N1a` boundary accuracy, exact table composition `1.000`, `fair_adapted_mlp_numeric`, `naive_anchor_only_ablation`, and `no_replay_only_ablation`).
7. **`B7` (Honest Frontier vs. `symbolic_tabular_planner_baseline` & `fair_adapted_mlp_numeric`):**
   - `fair_adapted_mlp_numeric` minus `k3_relmatrix_full` late solve `<= 0.10` across `S1, N1a, N2, R1a/b/c, R2a/b, R3a/b`;
   - On unseen recombinant entity-role prototypes (`R2a` first-contact / first-role prediction), `k3_relmatrix_full` beats `symbolic_tabular_planner_baseline` (`ehash` lookup) by **`>= 0.25`**;
   - Report head-to-head comparison of `k3_relmatrix_full`, `fair_adapted_mlp_numeric`, and `symbolic_tabular_planner_baseline` on `R2b` frozen zero-shot accuracy and post-`R3c` multi-hop `Role C` retention (`requiring k3_relmatrix_full >= fair_adapted_mlp_numeric` on mean post-`R3c` $k=4..6$ `Role C` retention across `S1, N1a_interior, R1c`).
8. **`B8` (Fast Online Step Latency with Open-Addressed Planner Hashing on `--workers 6`):**
   - Under `--workers 6` (`1` thread/worker), `k3_relmatrix_full`, `symbolic_tabular_planner_baseline`, and `fair_adapted_mlp_numeric` achieve **`P50 <= 3.5 ms`** and **`P95 <= 10.0 ms`** across **every** stage (`all arms P95 <= 15.0 ms`), `max_sweeps_per_step <= 16`, and whole-seed wall time **`<= 180 s`**.
9. **`B9` (`PI06` Budget & Mid-Stream Resume Equivalence):**
   - Raw binary `PI06 < 5.00 MiB`, exact SHA-256 round trip after every stage, and mid-`R3` (`R3a` ep-6 boundary $\to$ `R3a` 6–11 + `R3b`) save/reload continued-learning equivalence `max |Δθ| == 0.0` with identical episode traces and identical final state SHA-256.
10. **`B10` (All 5 Architectural Gates & Historical Locks):**
    - `G1–G5` (`verify_k3_architecture`) pass `100%`, all historical SHA-256 locks (`general_core`, `trained_core`, `Phase I`, `I.2`, `J`, `K.1`, `K.1-v2`, and **`K.2` `69ae25ae…`**) hold untouched, and `untrained_random_weights_core` records `inference_calls > 0` on all neural stages.

---

## 6. Execution Sequence for the Agent

1. Implement `experiments/k3_cost_ledger.py` **first** and wrap every dev, unit-test, profile, and diagnostic command so all pre-freeze work logs to `runs/phase_k3_dev/dev_ledger.jsonl`.
2. Seed `src/phase_k3_core/` from `src/phase_k2_core/` (leaving `src/phase_k2_core/` untouched at SHA `69ae25ae…`), implement the three `K.2` carry-forward fixes, ordered pivot-precedence `prompt.py`, single-pass $O(T)$ `HER` + conjugate Beta-Binomial `causal.py`, bypass-admissible `h_rel` + open-addressed `ht_key[2048]` in `planner.py`, channels `3–5` of `align.py` + `R_COUPLED` in `override.py`, and build `experiments/phase_k3_worlds.py`, `experiments/phase_k3_contract.py`, and `tests/test_phase_k3_dev.py` (`G1–G5`).
3. Validate across **all four** `DEV_SEEDS = (791, 792, 793, 794)` (`--workers 6`), verifying `G1–G5` (including opposite `L_INC`/`L_DEC` orderings, 4-object mutual-neighbor prompt role reversal, `5`-positive/`>=2`-negative single-pass $O(T)$ `HER` fixture, 8-vs-12 bypass admissibility fixture, and all three `IDENTIFIED`/`CONFOUNDED`/`UNRESOLVED` Beta-Binomial regimes) and confirming `S1` P95 `< 9.0 ms` before freezing (`795` and `796–800` untouched; stop for human review if any pre-committed bar shows an analytical defect on dev).
4. Complete any accessible primary-source checks in [prior-work.md](prior-work.md), aggregate exact dev tuning costs and `PI06` byte breakdown from `dev_ledger.jsonl`, freeze `FROZEN_PHASE_K3_CORE_SHA256` in `docs/phase-k3-contract.md` + `experiments/phase_k3_contract.py` on a clean git tree, and commit.
5. Run **Smoke ONLY on `seed 795`**:
   ```bash
   .venv/bin/python experiments/phase_k3_contract.py --mode smoke --workers 6
   ```
   producing `reports/phase-k3-smoke.json.gz` (`mtime=0`) and `reports/phase-k3-smoke-runtime.json`, write `docs/phase-k3-smoke-results.md` (with the complete quality–cost frontier, separated `R2b` zero-shot vs. repeat-exposure numbers, and full `B6`/`B7` ablation diagnostics), update `docs/experiment-index.md`, and **STOP for human review** (`796–800` untouched).
