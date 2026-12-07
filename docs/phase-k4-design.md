# Phase K.4 Design (`v3`, Step a) — Two-Level Bounded Belief-DAG Option Search (`src/phase_k4_core/`)

> **Status:** Pre-implementation specification (`v3`, `2026-12-07`, Step `a`: K.3 + K-Dyna planner replacement & root-cause remediation prior to Legacy `Tier A + Tier B` wiring).
> **Governing Rules:** [language-independent-architecture.md](language-independent-architecture.md), [computation-reporting.md](computation-reporting.md), [literature-review.md](literature-review.md), [prior-work.md](prior-work.md), and [phase-k-program.md](phase-k-program.md).
> **Historical Freeze Integrity:** `README.md`, `experiments/adapters/*`, historical `reports/phase-*`, `src/general_core/`, `src/trained_core/` (`736–740` unburned), `src/phase_i_core/` (`741–745` unburned), `src/phase_i2_core/` (`746–750` unburned), `src/phase_j_core/` (`1ce694ec…`, `756–760` unburned), `src/phase_k_core/` (`e7f2b610…`, `766–770` unburned), `src/phase_k_v2_core/` (`6232f6a2…`, `776–780` unburned), `src/phase_k2_core/` (`69ae25ae…`, `786–790` unburned), `src/phase_k3_core/` (`3896dec7…`, `796–800` unburned), and closed `src/phase_kdyna_core/` (`6ea117fb…`, `815–820` unburned) remain **untouched and read-only**.
> **Seed Allocation (`801–810`):** Gate seed `791` (structural unit/gate checks only), `DEV_SEEDS = (801, 802, 803, 804)`, **`SMOKE_SEED = (805,)`**, `CONFIRM_SEEDS = (806, 807, 808, 809, 810)` (`PHASE_K4_CONFIRM_APPROVED=1`).

---

## 1. Problem Statement & Exact Diagnostics from K.3 and K-Dyna

Phase K.4 (`src/phase_k4_core/`) addresses **both** the four structural planner failure modes documented in [phase-kdyna-closure.md](phase-kdyna-closure.md#L120-L136) **and** the five failure modes of frozen `src/phase_k3_core/` diagnosed from [reports/phase-k3-smoke.json.gz](../reports/phase-k3-smoke.json.gz) (`seed 795`, `2/10` bars in [phase-k3-smoke-results.md](phase-k3-smoke-results.md)):

1. **`R1a` (`0.167` overall, `0.333` late; `no_her_slice` `0.667` > `full` `0.333`):** `src/phase_k3_core/api.py:3214–3245` ignored `backward_slice`'s `keep[t]` mask when committing attempts, fabricated negative `V1` rows `(pn, pph) -> 0` for uncarried prototypes, and recorded positive `V1` carry-guard rows on unlocked `CLOSED` doors (`ep 2`, `ball + door_CLOSED -> opened`) despite zero failures without `ball`.
2. **`R2a` (`0.500`: `0/6` on $d_c = 2$ `D0, D1`; `6/6` on $d_c = 0$ `D2, D3`):** Cascaded from `R1a`'s poisoned `canon_bank[2]`, slow `18–29`-step kinematic alignment on `10`-action `D0/D1`, and K.3 lacking entity-level analogy (`EntityConceptBank` + `TempEntityAnalogy`).
3. **`R1c` (`0.800` late across every trained arm: `ep_solved = [1,1,1,1,1,1,1, 0, 1, 1]`):** Once `sw_true` became `IDENTIFIED`, `need_kc` (`api.py:1468, 2286`) hijacked Episode `7` (`14` kinematic-closure probes out of `18` steps) instead of reserving budget for the known `3`-step goal plan.
4. **`R4_S2` (`0.500` overall identically across all retaining arms including `0`-param `symbolic`):** `R4_S2` switched unseen `7`-action domains every episode (`ep % 4`), wiping `EPH` each episode, while `_align_to_bank` ranked `8`-action `R1a` ahead of `5`-action `S1` by `|c_nact - na|` and `_local_gen_probe` (`api.py:2248`) picked `untried[0]` blindly (`6–10` probes) rather than maximum-entropy hypothesis-splitting probes (`<= 4` probes).
5. **Disguised `h_rel` Shortcut & `B8` Step Latency (`6.29–10.75 ms` P50):** `src/phase_k3_core/planner.py:28–30` hard-coded a 2-leg cardinal-grid key-barrier-goal Manhattan formula (`|x - x_k|_1 + |x_k - x_b|_1 + |x_b - g|_1`), and ran multiple `96`-expansion primitive A\* searches per step.

---

## 2. Core Planner Architecture: `KinWave` + `Option-BRTDP` (`planner_brtdp.py`)

Kinematic alignment (`align.py`, max-entropy `<= 4`-probe disambiguation) and 4-trial cube chemistry elimination (`chem.py`) remain in the scope calibration controllers ahead of planning. Conditional on the current kinematic model, the planner separates **intra-option kinematic reachability (Level 0: `KinWave`)** from **finite-horizon belief-DAG interval search over causal & entity hypotheses (Level 1: `Option-BRTDP`)** via a fixed-width numerical `OptionRow` contract.

### 2.1 Belief State, Guard- & `V2`-Indexed Evidence, and Exact Acyclicity

1. **Uncertain Interaction Hypothesis Table (`Q_CAP = 32` per replan):**
   - Up to `Q_CAP = 32` active unconfirmed interaction contexts in the current scene are indexed as fixed-width tuples:
     $$q \leftrightarrow \bigl(a,\; k_{\text{partner}},\; k_{\text{carry\_plus1}},\; v2_{\text{bits}},\; m\bigr), \qquad m \in \{\text{EF\_ACQ}, \text{EF\_DROP}, \text{EF\_SET\_PASS}, \text{EF\_SET\_GOAL}, \text{EF\_SET\_V2}\}.$$
   - Including **`k_carry_plus1` and `v2_bits`** ensures that failing `toggle(door)` empty-handed (`k_c = 0`) never refutes `toggle(door)` with `key` (`k_c = k_key + 1`), and failing `process(vessel)` before a `V2` setter fires (`v2_bits = 0`) never refutes `process(vessel)` after the setter fires (`v2_bits > 0`).

2. **Belief Node Representation (`BG_CAP = 256`, `HT_BG = 512`, `0` `PI07` bytes):**
   Each node $b = (s_{\text{phys}}, \text{conf\_mask}, \text{ref\_mask}, h)$ stores:
   - **`s_phys`:** `pos[D_MAX]` (`float32`), `v` (`int16` focal state), `carry` (`int16` active slot or `-1`), `ent_st[NE_ACT]` (`int16` current state prototype per active entity), `ent_pos[NE_ACT, D_MAX]` (`float32`), `v2_bits` (`uint8` set `V2` preconditions);
   - **`conf_mask: uint32` and `ref_mask: uint32`:** Distinct bitmasks of hypotheses **confirmed** (`p = 1.0` downstream) vs. **refuted** (`p = 0.0` downstream) along the branch, preventing `pickup(j) -> drop(j)` ($b^+$, `conf_mask != 0`) from colliding with `failed_pickup(j)` ($b^-$, `ref_mask != 0`);
   - **`h: int16`:** Remaining primitive step budget $h \in \{0, \dots, H_{\max}\}$ (`h_0 = p.budget` when observed `p.budget > 0`, else `H_DEFAULT = 64` when `goals` omits budget as in `GK_PROMPT`). Because every non-absorbing option outcome has $\tau_o(z) \ge 1$, child horizon $h' = h - \min(\tau_o(z), h) < h$ **strictly decreases on every edge**, making the Level-1 value graph a **strict finite DAG**.
   - **Collision-free lookup & `KinWave` memoization:** `HT_BG = 512` verifies exact field equality `(s_phys, conf_mask, ref_mask, h)` on hash hit; `KinWave(s_phys)` reachability is memoized by `s_phys` (`0` duplicate wavefronts across unequal-duration transpositions $h_1 \ne h_2$).

3. **Branch-Conditioned Evidence Propagation (`e_b = (conf_mask, ref_mask)`):**
   - *Prototype sharing & concept posterior:* Confirming/refuting $q$ updates all twin entities of prototype $k_p$ and updates $\tilde{\Phi}_E^{(e_b)}(r \mid k_p)$ via Bernoulli log-likelihood / `ALPHA_CONTRA = 6.0`.
   - *Polymorphism-safe action binding:* Confirming `(a, k_1, *, *, m*)` zeroes out $m' \neq m^*$ **only** when aligned to a canonical schema with disjoint operator columns (preserving polymorphic single-`INTERACT` verbs for Legacy Tier A/B in Step `b`).

---

### 2.2 Level 0 (`KinWave`) & the `Level 0 -> Level 1` `OptionRow` Contract

1. **Discrete Exactness vs. Continuous Spatial Abstraction (`KW_CAP = 512`, `HT_KW = 1024`):**
   - **Discrete scopes ($d = 0$ graphs/ladders and $d \ge 1$ integer lattices):** Pose keys `(pos, v)` are exact. `[L_h, U_h]` bounds and root optimality certificates are **exact with respect to the current learned model**.
   - **Continuous $\mathbb{R}^d$ scopes:** `KinWave` uses empirical step-norm $\hat{\ell}_{\text{step}}$ bins as candidate buckets and merges poses iff $\|x_1 - x_2\|_\infty \le 0.15\hat{\ell}_{\text{step}}$ and 1-step collision/locus masks $\sigma_{\text{loc}}(x, v)$ match. Because finite-radius merging does not establish multi-step continuous bisimulation, search on continuous $\mathbb{R}^d$ is explicitly reported as **bounded approximate planning** rather than an exact certificate.

2. **Completeness & Truncation Bound (`enum_complete` & `u_trunc`):**
   - `KinWave(b, h)` checks direct goal arrival up to $\tau_g \le h$ (`OPT_GOAL` needs no extra post-move step, so a 1-step goal at $h = 1$ is detected!) and interaction/push/commit loci up to $\tau_{\text{kin}} \le h - 1$.
   - **`enum_complete = 1`** iff `KinWave` empties its queue without hitting `KW_CAP = 512` and emitted options fit within `K_OPT_MAX = 24`.
   - Otherwise **`enum_complete = 0`**, and **`u_trunc`** records $\max(u_{\text{frontier}}, u_{\text{dropped}})$, where $u_{\text{frontier}} = -\tau_{\text{min\_unsettled}}$ (if $\tau_{\text{min\_unsettled}} \le h$, else $V_{\text{fail}}(0)$ on goal tasks; $U_h^{(0)}(b)$ on value tasks) and $u_{\text{dropped}}$ is the maximum $Q_h^U$ of any generated option discarded by `K_OPT_MAX` (`-\infty` if none).

3. **Fixed-Width `OptionRow` Types ($\hat{r}_{\text{step}} \le 0$ scope invariant):**
   Each option $o \in \mathcal{O}(b)$ specifies `opt_kind`, `first_act`, `pref_off/len`, `n_out` $\in \{1, 2\}$, `prob[2]`, `tau[2]` ($\ge 1$), `rew_L[2], rew_U[2]`, `term[2]` $\in \{\text{NONE}, \text{DONE}, \text{FAIL}\}$, `end_phys[2]`, and `d_conf[2], d_ref[2]`:
   - **`OPT_GOAL`** ($\tau_g \le h$): $p_0 = 1, \tau_0 = \tau_g, r_0^L = r_0^U = -\tau_g, \text{term}_0 = \text{DONE}$.
   - **`OPT_NAV_COMMIT(v', a_c)`** (`GK_MAX_VAL`, shortest path $\tau(v \to v') + 1 \le h$ under $\hat{r}_{\text{step}} \le 0$): $p_0 = 1, \tau_0 = \tau(v \to v') + 1, \text{term}_0 = \text{DONE}$, $r_0^{L/U} = \tau\,\hat{r}_{\text{step}} + \hat{R}_{\min/\max}(v', a_c)$.
   - **`OPT_WAIT`** (`GK_MAX_VAL` when a safe non-commit unary step exists, allowing the agent to run out remaining $h$ steps without taking a negative commit, e.g. `N3b` cliffs): $p_0 = 1, \tau_0 = h, r_0^L = r_0^U = h\,\hat{r}_{\text{step}}, \text{term}_0 = \text{DONE}$.
   - **`OPT_PUSH(j, dir)`** ($\tau_{\text{kin}} + 1 \le h$, `(k_f, k_p) == (1, 1)` with free `beyond`): deterministic push, $r_0 = -(\tau_{\text{kin}} + 1)$.
   - **`OPT_DROP(a)`** (`carry >= 0`, empty drop locus, $\tau_{\text{kin}} + 1 \le h$): deterministic if `(a, EF_DROP)` is empirically confirmed, else 2-outcome hypothesis $q$.
   - **`OPT_IX(j, a)`** ($\tau_{\text{kin}} + 1 \le h$):
     - **Context-specific empirical certainty:** Deterministic ($p_0 = 1$) **only** if the **exact tested context `(a, k_j, k_carry_plus1, v2_bits)`** succeeded empirically in this scope or has `(conf_mask >> q) & 1 == 1` (applying `EF_ACQUIRE`, `EF_SET`, `V2` bits, and `OverrideTable` `R_COUPLED`). Untested carry/setter contexts (such as `carry = None` after observing only `key + door -> OPEN`) **remain 2-outcome uncertain hypotheses** until tested, preventing false empty-handed plans to locked doors!
     - Suppressed if `(a, k_j, k_carry_plus1, v2_bits)` failed empirically or has `(ref_mask >> q) & 1 == 1`.

---

### 2.3 Unified Finite-Horizon Bellman Interval Backup & `B*` Certification

1. **Terminal & Leaf Bounds $[L_h^{(0)}(b), U_h^{(0)}(b)]$ (Never Inverted, Zero `-∞` States):**
   - **Terminal (`TERM_DONE`):** $L = U = 0.0$.
   - **Failure / Goal Timeout (`TERM_FAIL` at $h'$, or $h = 0$ without goal):** $V_{\text{fail}}(h') = -(h' + B_{\text{ep}})$ (finite; every failed/timed-out trajectory from $(b_0, h_0)$ returns $-(h_0 + B_{\text{ep}})$). On `GK_MAX_VAL` at $h = 0$: $L_0 = U_0 = 0.0$.
   - **Unexpanded non-goal leaf ($h \ge 1$):**
     - *Goal tasks:* $L_h^{(0)}(b) = -(h + B_{\text{ep}})$. Let `metric_valid` hold iff all unary moves have verified bound $v_{\max} > 0$ and zero portal/slide/locus/exact overrides exist; set $\underline{d}(b)$ to $\max(1, \lceil(\|b.\text{pos} - g\|_2 - r_{\text{goal}})/v_{\max}\rceil)$ (`GK_POS`/`GK_PROMPT`, $d \ge 1$, `metric_valid`), $\max(1, \lceil\min_{r_g}|r(b) - r_g|/s_{\max}\rceil)$ ($d = 0$ / `GK_FOCAL_ATTR`, `rank_h`, no `R_STATE` override), $1 + \max(0, \lceil(\|b.\text{pos} - x_{j_g}\|_2 - v_{\max})/v_{\max}\rceil)$ (`GK_ENT`, `metric_valid`, arity-1), and **$1$** otherwise. Then $U_h^{(0)}(b) = -\underline{d}(b)$ if $\underline{d}(b) \le h$, else $-(h + B_{\text{ep}})$.
     - *Value tasks (`GK_MAX_VAL`, $\hat{r}_{\text{step}} \le 0$):* Let $R_{\text{wait}}(b, h) = h\,\hat{r}_{\text{step}}$ if a safe unary move exists else $-\infty$. Both bounds include the no-commit return so $L_h^{(0)}(b) \le U_h^{(0)}(b)$ always holds:
       $$L_h^{(0)}(b) = \max\Bigl(R_{\text{wait}}(b, h),\; \max_{a \in A_{\text{commit}}} \hat{R}_{\min}(b.v, a)\Bigr), \qquad U_h^{(0)}(b) = \max\Bigl(R_{\text{wait}}(b, h),\; \max_{0 \le \tau \le h - 1} [\tau\,\hat{r}_{\text{step}} + R_{\text{ceil}}]\Bigr).$$

2. **Interval Backup (`BRTDP` / `HSVI`):**
   With $\tilde{\tau}_z = \min(\tau_o(z), h)$ and $h_z = h - \tilde{\tau}_z < h$:
   $$Q_h^L(b, o) = \sum_{z=0}^{Z_o - 1} p(z \mid b, o)\,\bigl[ r_o^L(z, h) + L_{h_z}(b_z) \bigr], \qquad Q_h^U(b, o) = \sum_{z=0}^{Z_o - 1} p(z \mid b, o)\,\bigl[ r_o^U(z, h) + U_{h_z}(b_z) \bigr].$$
   At expanded node $b$:
   - If `enum_complete(b) == 1`: $L_h(b) = \max_{o \in \mathcal{O}(b)} Q_h^L(b, o)$ and $U_h(b) = \max_{o \in \mathcal{O}(b)} Q_h^U(b, o)$ (with $\max \emptyset := -(h + B_{\text{ep}})$ on goal tasks).
   - If `enum_complete(b) == 0`: $L_h(b) = \max\bigl(L_h^{(0)}(b),\, \max_{o \in \mathcal{O}(b)} Q_h^L(b, o)\bigr)$ and $U_h(b) = \max\bigl(u_{\text{trunc}}(b),\, \max_{o \in \mathcal{O}(b)} Q_h^U(b, o)\bigr)$.

3. **Corrected `B*` Stopping Equation & Fallback Selection (`Berliner 1979` / `McMahan et al. 2005`):**
   - Let $o^* = \arg\max_{o \in \mathcal{O}(b_0)} Q_{h_0}^L(b_0, o)$, and define competitor upper bound ($\max \emptyset := -\infty$):
     $$U_{\text{comp}}(b_0, o^*) = \max_{o \in \mathcal{O}(b_0) \setminus \{o^*\}} Q_{h_0}^U(b_0, o), \qquad U_{\text{chal}}(b_0, o^*) = \begin{cases} U_{\text{comp}}(b_0, o^*), & \text{if } \text{enum\_complete}(b_0) == 1, \\ \max\bigl(u_{\text{trunc}}(b_0),\, U_{\text{comp}}(b_0, o^*)\bigr), & \text{if } \text{enum\_complete}(b_0) == 0. \end{cases}$$
   - **Certification Rule (on discrete scopes):** Search halts with certified $\epsilon$-optimal root option $o^*$ iff $Q_{h_0}^L(b_0, o^*) \ge U_{\text{chal}}(b_0, o^*) - \epsilon$ ($\epsilon = 10^{-5}$).
     - *Check on `G-K4-2` (`8`-step open bypass vs. `12`-step key route, `enum_complete == 1`):* $Q^L(\text{OPT\_GOAL}) = -8.0$, $U_{\text{chal}} = U_{\text{comp}} = -12.0 \implies -8.0 \ge -12.0 - \epsilon$ **holds after 1 root expansion**; a sole option under `enum_complete == 1` has $U_{\text{chal}} = -\infty$ and certifies vacuously.
   - **Trial Rollout & Uncertified Fallback:** Trials (`< N_BRTDP = 64`) follow $\arg\max_o Q_h^U(b, o)$ and gap-weighted outcome $\arg\max_z p_z[U_{h_z}(b_z) - L_{h_z}(b_z)]$; if `N_BRTDP` expires first, execute **lexicographic $\arg\max_o (Q_{h_0}^L(b_0, o),\, Q_{h_0}^U(b_0, o))$**.

---

### 2.4 Contrast-Gated Beta-Binomial Coupling & Convex Outcome Mixture

1. **Defined Denominator for `C_k / C_n` & Contrast-Gated Carry Evidence (`analogy.py`):**
   - Context `(s, a, k_p)` qualifies as **contrast-verified carry-guarded** iff it has at least one success with $k_c > 0$ ($n_{+, k_c} \ge 1$) **and** at least one failure on `(s, a, k_p)` without $k_c$ ($n_{-, \neg k_c} \ge 1$). Only contrast-verified contexts emit training rows to `RelCore.add_v1` and increment `EntityConceptBank` `B_V1` (`ball + door_CLOSED -> opened` with $n_- = 0$ writes **`0`** `V1` / `C_CARRY_UNLOCK` counts).
   - For any consolidated concept $r_2$ of a contrast-verified carry-guarded target and carried concept $r_1$, `C_n[r1, r2, C_CARRY_UNLOCK]` counts episodes/attempts where $r_2$ was tested while carrying $r_1$, and `C_k[r1, r2, C_CARRY_UNLOCK]` counts successes, yielding $\hat{C}^*_{r_1, r_2, c} = (C_k + \pi_0)/(C_n + 1.0) \in (0, 1)$ ($\pi_0 = 0.05$).

2. **Convex Probability Mixture $p(z \mid b, o) \in (0, 1)$ (Zero Clipping Distortion):**
   - Under the factored prototype-concept posterior $\tilde{\Phi}_E^{(e_b)}(r \mid k)$ and polymorphism-safe action weight $p_{\text{act}}(m \mid a, e_b) \in [0, 1]$, for an untested `OPT_IX(j, a)` on target state $k_j$ with carried prototype $k_c$:
     - **Acquire ($m = \text{EF\_ACQ}$, $k_c = 0$):**
       $$p(\text{succ}_{\text{ACQ}} \mid b, o) = p_{\text{act}}(\text{ACQ} \mid a, e_b)\,\Bigl[(1 - \gamma_{\text{bank}}(k_j))\,\epsilon_{\text{nov}} + \gamma_{\text{bank}}(k_j)\sum_{r=0}^{R-1}\tilde{\Phi}_E^{(e_b)}(r \mid k_j)\,\hat{\beta}^*_{r, \text{ACQ}}\Bigr].$$
     - **Mutate / Unlock ($m = \text{EF\_SET}$ on $k_j$):** For concept $r_2$, let $m_{r_2} = \hat{\beta}^*_{r_2, \text{MUT}} \in (0, 1)$ be mutability and $g_{r_2} = \hat{\beta}^*_{r_2, \text{V1}} \in (0, 1)$ be conditional guard probability. Given carried compatibility $\bar{c}(k_c, r_2) = \mathbb{I}[k_c > 0 \land k_c \neq k_j] \sum_{r_1} \tilde{\Phi}_E^{(e_b)}(r_1 \mid k_c)\,\hat{C}^*_{r_1, r_2, \text{CARRY\_UNLOCK}} \in [0, 1)$, the exact convex mixture $(1 - g_{r_2}) + g_{r_2}\bar{c}(k_c, r_2) \in (0, 1)$ stays strictly in $(0, 1)$ without clipping:
       $$p_{\text{set\_bank}}(k_c, k_j) = \sum_{r_2=0}^{R-1} \tilde{\Phi}_E^{(e_b)}(r_2 \mid k_j)\,m_{r_2}\Bigl[(1 - g_{r_2}) + g_{r_2}\,\bar{c}(k_c, r_2)\Bigr],$$
       $$p(\text{succ}_{\text{SET}} \mid b, o) = p_{\text{act}}(\text{SET} \mid a, e_b)\,\Bigl[(1 - \gamma_{\text{bank}}(k_j))\,\epsilon_{\text{nov}} + \gamma_{\text{bank}}(k_j)\,p_{\text{set\_bank}}(k_c, k_j)\Bigr],$$
       with $\epsilon_{\text{nov}} = 0.50$ when $R = 0$ (cold-start `R1a/R1c`) and $\epsilon_{\text{nov}} = 0.15$ once $R > 0$.

---

## 3. Additional Non-Planner Fixes Carried into `src/phase_k4_core/`

1. **Contrast-Gated `V1` + `backward_slice` Filtering (`fixes K.3 R1a`):** Delete fabricated negative `V1` rows (`api.py:3235–3245`), gate `V1`/`C_CARRY_UNLOCK` updates on $n_{-, \neg k_c} \ge 1$, and filter unsolved-episode attempt noise via `keep[t]` from single-pass $O(T)$ `backward_slice`.
2. **Goal-Plan Budget Reservation Before Kinematic-Closure Probing (`fixes K.3 R1c`):** Allow optional pre-snapshot kinematic-closure probes (`need_kc`) **only while $h_0 - \hat{\tau}^* \ge 5$** beyond a known goal plan.
3. **Scene-Matched Bank Ordering + Maximum-Entropy Symmetry-Breaking Probes (`fixes K.3 R4_S2` & `R2a` `D0/D1`):** Pure-kinematic scenes match pure-kinematic canonical entries (`S1`) ahead of interactive entries (`R1a`), and kinematic disambiguation selects the clean action maximizing outcome Shannon entropy across surviving alignment hypotheses $\mathcal{H}_s$ (`<= 4` probes).

---

## 4. Pre-Run Dimensions, Theoretical Complexity & Memory Budget ([computation-reporting.md](computation-reporting.md))

- **Constants:** Shared basis `self.B` ($H = 8, D = 32$); trainable params $P \approx 21.8\text{k}$ (`backend = 0`), `±5%` matched (`backend = 1`), `0` (`backend = 2`); $A_{\max} = 16$, $M_{\max} = 16$, $E_a \le NE_{\text{act}} = 8$, $R_{\text{cap}} = 32$; `KW_CAP = 512`, `HT_KW = 1024`; `BG_CAP = 256`, `HT_BG = 512`, `K_OPT_MAX = 24`, `EDG_CAP = 1536`, `Q_CAP = 32`, `N_BRTDP = 64`, $\epsilon = 10^{-5}$.
- **Orders & Storage:**
  - `KinWave`: $O(\min(\text{KW\_CAP}, |S_{\text{reach}}|) \cdot A_{\text{move}})$ (`< 0.12 ms`, `~48 KiB` scratch);
  - `Option-BRTDP`: $\le 64$ DAG trials, $U \le 64$ expanded nodes (`1` node on certified open bypass; `10–28` on `R1a/R2a/R3a`; `< 1.3 ms`/replan, `~136 KiB` scratch, `0` `PI07` bytes);
  - Persistent checkpoint: **`PI07 <= 3.98 MiB < 5.00 MiB`** (`EntityConceptBank` with `C_k, C_n`: `~39.9 KiB`).

---

## 5. Step-(a) Verification Gates (`seed 791`) & Single-Factor Arms (`DEV_SEEDS = 801–804`)

All development, unit-test, and gate executions run through `experiments/k4_cost_ledger.py` (`runs/phase_k4_dev/dev_ledger.jsonl`) before touching `SMOKE_SEED = 805`.

### 5.1 Six Strict Startup Gates (`experiments/phase_k4_gates.py`, `seed 791`)
1. **`G-K4-1` (Entity Analogy, Lookalike Refutation & Pickup-Drop-Reacquire Non-Aliasing):** Domain A $\to$ opaque Domain B (disjoint actions/attributes + deceptive lookalike) $\to$ Domain A retention (`max_delta_estar_mid == 0.0`, `best_r_b == key_r`, `we_margin_over_door >= 0.35`, 1-try distractor suppression), plus `pickup -> drop` ($b^+$) vs. `failed_pickup` ($b^-$) key non-aliasing.
2. **`G-K4-2` (Certified Bypass vs. Locked Route Without `h_rel`, `ball + CLOSED door` Contrast & Untested-Carry Uncertainty):** Certifies `8`-step open bypass (`steps == 8, pickups == 0`, zero `h_rel`), solves `12`-step locked route (`steps == 12, pickups == 1`) without falsely certifying empty-handed `toggle(door)` after `key + door -> OPEN`, prunes `12`-step route at $h_0 = 9$, and records `0` `V1`/`C_CARRY_UNLOCK` credits for `ball` on `ball + door_CLOSED -> opened`.
3. **`G-K4-3` (Coupled Side-Effect Override, `V2` Pre/Post-Setter Key Separation & Prompt Role Reversal):** 1-surprise `R_COUPLED` (`key_A` sealing `door_2`) certifies `key_B` (`0` wrong-key pickups); pre-setter `process(vessel)` failure (`v2_bits = 0`) does not veto post-setter execution (`v2_bits > 0`); all 3 `IDENTIFIED` / `CONFOUNDED` / `UNRESOLVED` Beta-Binomial regimes and 4-object prompt role reversal pass.
4. **`G-K4-4` (Option-BRTDP vs. Primitive-BRTDP Scaling, Truncation Safety & `GK_MAX_VAL` Negative-Commit Bounds):** Certifies 3-subgoal `22`-step detour within `N_BRTDP <= 32` (beating `primitive_brtdp_no_options`); keeps `U_h > L_h` open under `KW_CAP = 8` truncation; and preserves $L_h \le U_h$ via `OPT_WAIT` when all commits are negative (`-1` vs. `0` timeout).
5. **`G-K4-5` (`32`-Clutter Invariance, Continuous $\mathbb{R}^2$ Approximate Search & `<= 4`-Probe Calibration):** Identical option counts on clean vs. `32`-clutter rooms; solves continuous $\mathbb{R}^2$ at `coord_scale = 1/3` (reported as approximate spatial abstraction); calibrates $D_4 + 2$-distractor `S2` (each of the `3` independent trials solved with `<= 6` generator probes, i.e. columns neither null nor identity, and `<= 8` probes: the online worst-case bound, approved by the user 2026-12-07); and on held-out `N2` ladders ($M_2 \in \{7, 13, 16\}$) solves Episode 1 with `0` ungrounded value overrides and solves Episode 2 with step counts matching exactly across opposite action-ID permutations from the same start rank. *(Episode-1 pigeonhole criteria approved by the user, 2026-12-07.)*
6. **`G-K4-6` (Language-Independence, Anti-Shortcut Audit, `PI07 < 5.00 MiB` & Mid-Stream Resume):** `0` AST violations, `0` `h_rel` / 2D-grid / synthetic-negative-`V1` constructs, exact `PI07` round-trip, frozen locks intact, and bit-identical mid-stream resume (`max |Δθ| == 0.0`).

### 5.2 Mandatory Single-Factor & Baseline Arms (`S1..R4`, `DEV_SEEDS = 801–804`)
1. `k4_relmatrix_full` (`backend = 0`) · 2. `fair_adapted_mlp_numeric` (`backend = 1`, `±5%` params) · 3. `symbolic_tabular_planner_baseline` (`backend = 2`, `0` neural params) · 4. `primitive_brtdp_no_options_ablation` · 5. `physical_only_no_belief_ablation` · 6. `no_entity_analogy_ablation` · 7. `no_operator_align_ablation` · 8. `zero_train_transfer_probe` · 9. `no_her_slice_ablation` · 10. `no_override_ablation` · 11. `observational_no_confirm_ablation` · 12. `tabular_lrta_star_baseline` · 13. `destructive_global_update_ablation` · 14. `untrained_random_weights_core`.


---

## 6. Step-(a) Execution Sequence & Hard Stop Conditions

1. **Cost ledger first:** Create `experiments/k4_cost_ledger.py` (modeled on `experiments/kdyna_cost_ledger.py`, writing to `runs/phase_k4_dev/dev_ledger.jsonl`) **before** running any Python test, gate, diagnostic, or dev command, and wrap every execution in it.
2. **Core package (`src/phase_k4_core/`):** Seed from `src/phase_k3_core/` + `src/phase_kdyna_core/analogy.py` (leaving all historical packages and `src/phase_kdyna_core/` untouched). Remove `dyna.py` and `h_rel` / primitive `astar` search, implement `KinWave` + `Option-BRTDP` (`planner_brtdp.py`), Beta-Binomial `C_k / C_n` + contrast-gated `V1` (`analogy.py`, `causal.py`), and the three §3 fixes (`api.py`, `align.py`).
3. **Unit tests & startup gates on `seed 791`:** Implement `experiments/phase_k4_gates.py` (`G-K4-1`–`G-K4-6`), `tests/test_phase_k4_dev.py`, and `experiments/phase_k4_step_a.py` (running the `S1..R4` stream from `experiments/phase_k3_worlds.py` across the §5.2 arms). Run unit tests and `--mode gates --seed 791` under `k4_cost_ledger.py`.
   - **Hard stop rule (`AGENTS.md`):** Do not weaken any gate or test, and do not tune hyperparameters in a loop. Allow at most **two** targeted mechanical bug-fix passes on `seed 791`. If any unit test or gate still fails, **STOP** without touching `801–804` and report the exact failure diagnosis.
4. **Dev validation (`801–804`, only if 100% of unit tests and all 6 gates on `791` pass):** Run `experiments/phase_k4_step_a.py` once on `seed 801` (and `802–804` only if `801` completes without structural regressions, zero post-run tuning), write deterministic scientific JSON and separate runtime JSON under `runs/phase_k4_dev/`, and **STOP** for human review before Legacy `Tier A/B` wiring (`Step b`) or any contract freeze. Never touch `805–810`.
