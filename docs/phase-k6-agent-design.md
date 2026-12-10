# Phase K.6 Agent Design — Transferable Additive Counter, Event Grounding, and K.5 Remediation (`src/phase_k6_core/`)

**Proposed** 2026-12-09. **Revised** 2026-12-09 (after external review). **Status** Pre-implementation design specification following the Stage 1 world-validation report ([phase-k6-baseline-report.md](phase-k6-baseline-report.md)) and frozen [K.6 World and Gate Contract](phase-k6-world-gate-contract.md).
**Governing Rules:** [language-independent-architecture.md](language-independent-architecture.md), [computation-reporting.md](computation-reporting.md), [literature-review.md](literature-review.md), and [prior-work.md](prior-work.md).
**Historical Freeze Integrity:** `src/phase_k4_core/` and `src/phase_k5_core/` remain untouched and read-only; Phase K.6 lives in a new package `src/phase_k6_core/` with its own static language-independence audit.

---

## 1. What Crosses the A $\to$ B Boundary

Before describing individual modules, this section specifies the exact numeric state transferred across domains:

- **Shared A $\to$ B1 / B2 counter artifact:** A single `float64` vector `counter_params[5] = [α, u+, u-, u0, β_stop]` (40 bytes) together with the fixed stopping threshold `τ_stop = 0.45`.
- **Unified event interface across A, B1, and B2:** Every world's grounder emits **discrete one-hot events** $\mathbf{e}_t \in \{(1,0,0), (0,1,0), (0,0,1)\}$ corresponding to `(EVT_INC, EVT_DEC, EVT_NULL)`. No soft event probabilities ever enter the counter in any world, eliminating the $u_+ \cdot p_{t,+}$ scale degeneracy between World A and World B.
- **Shared K.5 $\to$ B2 perception artifact:** The K.5 familiar-room preparation checkpoint supplies the 32D visual role model `E.Model` (key-shape vs. ball-shape across `b_world` shifts), the light `load` prototype (`~1.0` vs. heavy `~4.0`), and K.4 kinematic/possession grounding (`PICK`, `DROP`, `TOG`).
- **Independent transfer topology:** World B1 and World B2 start from **independent clones** of the same `World A + K.5` checkpoint (`B2` does not inherit `B1` training).
- **What does NOT cross:** World A's action IDs, World A's visual scorer, and World B1's motion-attribute bindings stay local to their own world.

All internal state, parameters, event signatures, and checkpoints are fixed-rank `float64`/`float32`/`int64` arrays persisted as raw binary buffers (`K601` format, `< 5.00 MiB`, exact SHA-256 round-trip). Zero semantic string literals or string-keyed dicts exist inside `src/phase_k6_core/`.

---

## 2. Domain-Independent Learned Counter (`counter.py`)

### 2.1 Parameterization and Recurrence

Motivated by `Weiss et al. (2018)` (additive state updates for finite-precision counting) and `Madsen & Johansen (2020)` (`NAU` additive extrapolation), the counter maintains a per-episode scalar accumulator $c_t \in \mathbb{R}$ initialized to $c_0 = 0.0$ at `begin_episode()`.

At each step $t$, given a **one-hot event vector** $\mathbf{e}_t \in \{0, 1\}^3$ ($\sum_k e_{t,k} = 1$) from `grounding.py`:
$$c_{t+1} = \alpha \, c_t + \mathbf{u}_{\text{step}}^\top \mathbf{e}_t, \qquad \mathbf{u}_{\text{step}} = (u_+, u_-, u_0) \in \mathbb{R}^3.$$

Given numeric target $n^* = \text{obs.prompt}[0] \in \mathbb{Z}$ and **fixed** threshold $\tau_{\text{stop}} = 0.45$:
$$r_t = \beta_{\text{stop}} \, c_t - n^*, \qquad \text{should\_stop}(c_t, n^*) \iff |r_t| \le \tau_{\text{stop}}.$$

### 2.2 Explicit Parameter Block $\theta_{\text{cnt}}$ (Resettable & Freezable)

All learned counting parameters live in `counter_params[5]`:
$$\theta_{\text{cnt}} = \bigl[\alpha,\; u_+,\; u_-,\; u_0,\; \beta_{\text{stop}}\bigr].$$

- **Initialization (untrained / post-reset):** Seeded deterministically away from the exact solution: $\alpha \sim \mathcal{U}(0.45, 0.70)$, $u_+ \sim \mathcal{U}(0.30, 0.70)$, $u_- \sim \mathcal{U}(-0.70, -0.30)$ (asymmetric, $u_+ + u_- \ne 0$), $u_0 \sim \mathcal{U}(-0.15, 0.15)$, $\beta_{\text{stop}} \sim \mathcal{U}(0.50, 0.80)$.
- **Stage 2 control handles:**
  - `reset_counter_params(seed)`: re-initializes *only* `counter_params[5]` on an intact `World A + K.5` checkpoint.
  - `freeze_counter = 1`: locks `counter_params[5]` bit-for-bit (`max |Δθ_cnt| == 0.0`) during World B1/B2 grounding and evaluation.

### 2.3 Direct A $\to$ B Interface Verification (Pre-Transfer Gate)

Before running any World B transfer, the frozen `counter_params[5]` learned in World A is tested directly on raw one-hot event sequences over the target operating range ($|n^*| \le 8$, horizon $T \le 32$):
1. **Single-channel sequences:** `[EVT_INC] * k` and `[EVT_DEC] * k` for $k \in \{1..8\}$ must decode $\operatorname{round}(\beta_{\text{stop}} c_T) = \pm k$ with $|r_T| \le \tau_{\text{stop}}$.
2. **Mixed-sign cancellation:** Interleaved `+1/-1` sequences including return-to-zero (`[+1, +1, -1, -1] -> 0`, `[+1, -1, +1, +1, -1] -> +1`, `[-1, -1, +1] -> -1`) must decode exact net count.
3. **Long null delays:** `[+1] + [0]*20 + [+1] -> +2` and `[-1] + [0]*20 + [+1] -> 0` must remain within $\tau_{\text{stop}}$ (verifying $\alpha \approx 1.0$ and $u_0 \approx 0.0$ over the measured operating range $T \le 32$, $|n^*| \le 8$).

---

## 3. World A Training Loop (`grounding.py` + `counter.py`)

World A training uses a fixed budget of **`N_A_TRAIN = 120` episodes** (episode keys `0..119`, strictly disjoint from evaluation keys `>= 700` and paired-probe keys `>= 9000`) split into two explicit phases so visual credit assignment never requires differentiating through hard decisions and training never starves on timeouts:

### 3.1 Phase A1 — Action-Role and Visual-Cue Calibration (Episodes `0..39`)
- **Action discovery (`episodes 0..9`, 1-step probes):** Execute 1 non-terminal action followed immediately by `done` (`acts[:, 2] == 1`) on `target_n = 1` and `target_n = -1`.
  - On `target_n = -1`, the unique non-terminal action yielding `solved == 1` (`s_err == 0`) after 1 step is `remove` (`EVT_DEC`).
  - On `target_n = 1`, any non-terminal action yielding `solved == 1` after 1 step is `accept`, and the presented item `obs.feat[1]` is a clean positive visual example (`label = +1`).
  - The remaining non-terminal action that yields `s_err == -1` on `target_n = 1` and `s_err == +1` on `target_n = -1` is `skip` (`EVT_NULL`).
- **Visual scorer calibration (`episodes 10..39`, 1-step `accept -> done` probes on `target_n = 1`):**
  - Execute `accept` on the single presented item $x_0 = \text{obs.feat}[1]$, then immediately emit `done`.
  - If `solved == 1` (`s_err == 0`), add $(x_0, +1)$ to the regularized 32D linear scorer `vis_model_a`; if `s_err == -1`, add $(x_0, -1)$ to `vis_model_a`.
  - Result: 30 clean, unambiguous item-level visual examples with zero credit-assignment ambiguity; `vis_model_a` then produces discrete match predictions $m_t = \mathbb{I}[\text{score}(x_t) > 0]$ for Phase A2.

### 3.2 Phase A2 — Counter Parameter Training (Episodes `40..119`)
- **Targets & training prefixes:** `80` episodes cycling `target_n in (-2, -1, 0, 1, 2, 3)`, including training-only interleaved `+1/-1/+0` action sequences (keys `40..119`, strictly separate from evaluation and paired-probe keys).
- **Action selection & guaranteed `done` elicitation:**
  - At step $t$, map the executed `(action, m_t)` to one-hot $\mathbf{e}_t \in \{0,1\}^3$ (`(accept, 1) -> EVT_INC`, `remove -> EVT_DEC`, `(accept, 0)` or `skip -> EVT_NULL`).
  - During training, if `should_stop(c_t, n*)` holds (after at least 1 step on non-zero targets, or after a training prefix), emit `done`. Otherwise take an exploratory step moving toward $n^*$ (with `20%` interleaved `skip`/`remove` perturbations). If `done` has not fired by a sampled/capped step `t_force <= max_steps - 1`, **force `done`** so every training episode produces a terminal observation and gradient update (zero timeout starvation).
- **BPTT update on `counter_params[5]`:**
  - Unroll $c_T = \sum_{k=0}^{T-1} \alpha^{T-1-k} (\mathbf{u}_{\text{step}}^\top \mathbf{e}_k)$.
  - When `s_err == 0` (`solved == 1`), minimize $\mathcal{L}_{\text{eq}} = \tfrac{1}{2}(\beta_{\text{stop}} c_T - n^*)^2$.
  - When `s_err in {-1, +1}`, minimize directional margin loss $\mathcal{L}_{\text{sign}} = \max(0, 1.0 - s_{\text{err}} (\beta_{\text{stop}} c_T - n^*))$ (note: `s_err = -1` means true `tally < n*`, so if `done` fired prematurely at $\beta_{\text{stop}} c_T \approx n^*$, pushing $\beta_{\text{stop}} c_T$ downward in the direction of `s_err` moves the estimate toward the true tally!).
  - Apply weak L1 regularization on $u_0$ toward `0` and clip $\alpha \in [0.1, 1.05]$.

---

## 4. Exact Calibration Procedures in World B1 and World B2

### 4.1 World B1 Calibration (`K_B1 = 4` Online Episodes: `target_n in (+1, -1, +2, -2)`)

- **Opaque motion-attribute identification (`k_moved`, `no_move_code`):**
  - At $t = 0$ of episode 0 (before any step), record the two opaque `(key, value)` pairs on the focal entity in `obs.disc`.
  - Across the first few steps of episode 0, whichever key transitions between its $t = 0$ code (always emitted on `noop` or wall bump) and a second distinct code on movement is identified as `k_moved`, with its $t = 0$ value designated `no_move_code`. Every step with `val(k_moved) == no_move_code` maps deterministically to `EVT_NULL`.
- **Candidate hypothesis set $\mathcal{H}_{B1}$:** All `6` ordered pairs `(a_inc, a_dec)` over the 3 non-terminal opaque actions (the 3rd action and all `moved == 0` steps map to `EVT_NULL`).
- **Probe-selection policy (per calibration episode $k \in \{0, 1, 2, 3\}$):**
  1. Select the lowest-index hypothesis $h = (a_{\text{inc}}, a_{\text{dec}})$ with maximum consistency score over prior calibration episodes.
  2. Execute a **single-sign probe**: if $n^* > 0$, repeatedly execute $a_{\text{inc}}$ until `should_stop(c_t, n*)` fires (or `max_steps - 1`), then emit `done`; if $n^* < 0$, repeatedly execute $a_{\text{dec}}$ until `should_stop` fires, then emit `done`.
  3. After terminal feedback (`solved in {0, 1}`), roll out the recorded trajectory `(action_t, moved_t)` through every hypothesis $h' \in \mathcal{H}_{B1}$ under the current counter $\theta_{\text{cnt}}$:
     - Increment `score[h']` if `h'` predicts `should_stop == bool(solved)` at termination; otherwise decrement/mark contradiction.
  4. **Tie-breaking & empty-set fallback:** If multiple hypotheses tie for max score after 4 episodes, select the lowest-index leader; if every hypothesis has a contradiction (possible under a miscalibrated reset counter), select the highest-score hypothesis rather than failing on an empty set.
- **Expected elimination:** Episode 0 (`target_n = +1`) eliminates 2 or 4 hypotheses immediately; Episode 1 (`target_n = -1`) uniquely pins down `(a_inc, a_dec)`; Episodes 2–3 (`+2, -2`) confirm multi-step consistency.
- **Reporting separation:** Online outcomes during the 4 discovery episodes (`K_B1 = 4`) are logged separately as **calibration outcomes**; `G-K6-2` grounding accuracy (`±1, ±2`) is measured on **fresh post-calibration evaluation episodes**.

### 4.2 World B2 Calibration (`K_B2 = 4` Online Episodes: `target_n in (1, 2, 1, 2)`)

- **What K.5 preparation supplies:** Visual role model `E.Model` (separating key-shaped items from balls across `b_world`) and light `load` prototype (`~1.0` vs. `~4.0`), plus K.4 kinematic/possession grounding.
- **How the embodied controller discovers box delivery:** When carrying a light valid-shaped item (`fit > 0`, `load` matches light prototype), K.5's option planner (`reachable_options` + bounded curiosity) probes `TOG` on the non-wall, non-item stationary interior entity (the opaque box). Observing `carry` transition from occupied to empty while the item does *not* appear on the front floor cell identifies the delivery pair `(TOG, box_id)`.
- **Candidate B2 counting-event hypotheses $\mathcal{H}_{B2}$ (`4` observable predicates):**
  - $h_0$ (`valid_pickup`): `carry_before < 0` and `carry_after >= 0` with light `load` match;
  - $h_1$ (`any_hand_empty`): `carry_before >= 0` and `carry_after < 0` (conflates floor drop with box deposit);
  - $h_2$ (`consumed_deposit`): `carry_before >= 0` and `carry_after < 0` AND carried item did *not* land on the front floor cell;
  - $h_3$ (`any_toggle_at_box`): action is `TOG` facing the box entity (conflates rejected/empty-handed toggle with valid deposit).
- **Discriminator during `K_B2 = 4` calibration:**
  - On calibration episode 0 (`target_n = 1`), before delivering the first valid item, the controller executes **one deliberate floor-drop-and-repick** on a valid item (or naturally encounters a heavy-decoy pickup + floor drop) and observes one empty-handed `TOG` at the box during exploration.
  - Rolling out the recorded calibration trajectories through all 4 hypotheses $h \in \mathcal{H}_{B2}$ under $\theta_{\text{cnt}}$:
    - The floor drop eliminates $h_0$ (`valid_pickup` predicts count `2` when true count is `1`) and $h_1$ (`any_hand_empty` predicts count `2`);
    - Any empty-handed or rejected box `TOG` eliminates $h_3$ (`any_toggle_at_box`);
    - Only $h_2$ (`consumed_deposit`) remains consistent!
  - **Audit reporting:** Every B2 evaluation logs which hypotheses in $\mathcal{H}_{B2}$ were eliminated by the `K_B2 = 4` calibration data.

---

## 5. B-Side Plastic Update Rule & Controlled Reset-Counter Diagnostic

Because World B1 and World B2 provide **binary terminal feedback only** (`solved in {0, 1}`, mismatch sign `0`), both `k6_full_plastic_cnt` and `k6_counter_reset` use the same explicit B-side binary-feedback update during the `K_B1 = 4` / `K_B2 = 4` calibration episodes:

- **On `solved == 1` (`done` succeeded):** Exact-hit BPTT MSE step on `counter_params[5]`: $\mathcal{L}_{\text{eq}} = \tfrac{1}{2}(\beta_{\text{stop}} c_T - n^*)^2$.
- **On `solved == 0` (`done` failed with no sign):** Repulsive margin step pushing $|\beta_{\text{stop}} c_T - n^*|$ outside $\tau_{\text{stop}}$: $\mathcal{L}_{\text{rep}} = \max(0, (\tau_{\text{stop}} + 0.35) - |\beta_{\text{stop}} c_T - n^*|)$, plus bounded coordinate search over the `<= 4` recorded calibration trajectories minimizing binary consistency error.
- **Controlled same-history diagnostic (separating counter error from grounding failure):**
  Alongside the end-to-end comparison (`k6_full_frozen_cnt` vs. `k6_full_plastic_cnt` vs. `k6_counter_reset`), we run a **same-history diagnostic**: feed the *exact same recorded `K_B1 = 4` / `K_B2 = 4` calibration histories* (with the ground-truth event map fixed) to both the intact counter and the plastic reset counter, and compare their post-calibration transfer (`|n| = 3`) and extrapolation (`|n| in {4, 5}`) accuracy. This cleanly isolates counter-parameter reuse from event-grounding discovery.

---

## 6. Three Folded-In K.5 Fixes (General Mechanisms)

1. **Fix 1 — Ungrounded carried-barrier exhaustion (`802 L2` oscillation fix, `evidence.py`):**
   - When carrying (`cp >= 0`) and executing a stationary non-acquiring action facing an impassable structural blocker (`barrier` / `self.ep.blockers`), record the failed trial on that faced blocker in `self.ep.outcomes` even before `EF_SET` is witnessed (`target < 0`). Cross-episode model learning (`model.add`) remains strictly gated by K.4's contrast rule (`bare_fail and not bare_success`).
2. **Fix 2 — Kinematic calibration before interaction probing (`803 L3` budget-allocation fix, `outcome_curiosity.py`):**
   - Prioritize cheap `PC.KINEMATIC` calibration rows (`cost <= 2`) ahead of interaction probes whenever uncalibrated primitive motion/turn headings remain in the current scope; once basic room kinematics are calibrated, restore interaction-probe priority.
3. **Fix 3 — Bounded outcome-ranked curiosity (`52M` edge-check compute fix, `outcome_curiosity.py`):**
   - Apply **only the two sound, stateless caps first** (no unsound pose-only cache!):
     - Cap shortlisted candidates to `K_CUR_SHORT = 6` (highest-fit, lowest-cost leader per `(question, target)` group);
     - Cap counterfactual lookahead horizon at `H_CUR_CAP = 24` steps.
   - Measure edge-check reduction and solve impact independently on `791` (and K.5 regression fixtures). Only if additional speedup is needed later would memoization be added, keyed on the full planning state `(end_pose, carry, room, ent_state_hash, barrier_hash, blocked_action)`.

---

## 7. Stage 2 Evaluation Matrix (Gate Seed `821` First, Then Dev `822–825`)

All runs execute through [k6_cost_ledger.py](../experiments/k6_cost_ledger.py) on single-threaded CPU (`OPENBLAS_NUM_THREADS=1`):

1. **Startup & structural gates:**
   - All K.6 unit tests (counter convergence, direct A $\to$ B one-hot interface test over $T \le 32, |n^*| \le 8$, raw binary persistence `max |Δθ| == 0.0`, B1/B2 grounding, K.5 fix fixtures);
   - Static language-independence audit (`0` violations on `src/phase_k6_core/`);
   - Historical K.4/K.5 regressions (`G-K4-1`, `G-K4-2`, `G-K5-1` probes on `791`).
2. **Gate seed `821` Stage 2 arms (independent `A + K.5` clones for B1 and B2):**
   - `k6_full_frozen_cnt` (primary reuse arm, `freeze_counter = 1`);
   - `k6_full_plastic_cnt` (`freeze_counter = 0`, B-side binary update);
   - `k6_counter_reset` (primary transfer control: only `counter_params[5]` reset, plastic during B calibration);
   - `k6_same_history_diag` (controlled diagnostic: intact vs. plastic reset counter on identical recorded calibration histories);
   - `k6_appearance_off_b2` (visual prior disabled in World B2 on paired layouts).
3. **Pass criteria on gate seed `821` (before touching dev seeds `822–825`):**
   - **Pre-transfer interface test:** `100%` on single-channel (`±1..±8`), mixed-sign cancellation, and 20-step null-delay tests.
   - **`G-K6-1` (World A):** `100%` on grounding (`-2..3`), extrapolation (`±4, ±5`), interleaved cancellation/return-to-zero, and paired memory probes (`4/4`).
   - **`G-K6-2` (World B1):** `k6_full_frozen_cnt` solves `100%` on post-calibration grounding (`±1, ±2`), transfer (`±3`), extrapolation (`±4, ±5`), wall-bump/cancellation probes, and paired memory probes (`4/4`), strictly beating `k6_counter_reset` on transfer, extrapolation, and paired probes (both end-to-end and on `k6_same_history_diag`).
   - **`G-K6-3` (World B2):** `k6_full_frozen_cnt` solves `100%` on post-calibration grounding (`1, 2`), transfer (`3`), extrapolation (`4, 5`), paired replenishment probes (`4/4`), and matched hand-emptying probes (`3/3`), with `0` decoy deliveries/expensive errors, strictly beating `k6_counter_reset` on transfer/extrapolation/paired probes and `k6_appearance_off_b2` on wrong tries.

---

## 8. Theoretical Time and Storage Complexity

- **Counter step:** $O(1)$ (`5` FLOPs per step; `40` bytes for `counter_params[5]`).
- **World A training (`N_A_TRAIN = 120` episodes, $T \le 32$):** $O(N_A \cdot T)$ (`< 20 ms` total on 1 CPU thread).
- **World B1 calibration (`K_B1 = 4` episodes, `6` hypotheses):** $O(6 \cdot K_{B1} \cdot T)$ (`< 1 ms` total).
- **World B2 planning + bounded curiosity:** $O(K_{\text{CUR\_SHORT}} \cdot \text{KinWave}(H_{\text{CUR\_CAP}}))$ per exploratory replan (`~4×–8×` fewer edge checks than K.5's `K_OPT_MAX = 24` un-capped lookahead); total checkpoint `< 4.5 MiB`.
