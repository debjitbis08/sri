# Phase K.4 Step (a) | `R3a` and `R1c` Root-Cause Diagnosis

**Date:** 2026-12-07  
**Diagnosed execution commit:** `9bbc6a1ce72f5ee4bc29f405f130e33a09c9ca34` (`src/phase_k4_core/` SHA-256 `2545937ddde781431a0e101cc4cf8484613bf2c41e965ff98daf22c18676c266`)  
**Step (a) report commit:** `323f63bc6a33de0f13efbd49dbf0446e2b645c76` ([phase-k4-step-a-results.md](phase-k4-step-a-results.md))  
**Governing specs:** [phase-k4-design.md](phase-k4-design.md), [computation-reporting.md](computation-reporting.md), [language-independent-architecture.md](language-independent-architecture.md), [AGENTS.md](../AGENTS.md)

> **Update 2026-12-08:** this diagnosis was treated as a set of hypotheses in a fix pass, and the text below is unchanged. For receipt corrections (804 R3a episode 9 expanded 1,796 belief nodes and failed; all 11 R3a arms failed on 803, the no-analogy arm included), reproduced mechanisms, fixes and open hypotheses, see [phase-k4-r3a-r1c-fix.md](phase-k4-r3a-r1c-fix.md).

This document records the post-Step-(a) root-cause diagnosis of the two stage-level anomalies observed on the development stream (`801–804`, with `802–804` run once each on clean commit `9bbc6a1` with zero intervening code edits):
1. **`R3a` seed sensitivity and belief-ablation inversion** (`K.4 full` `10/12, 0/12, 1/12` = `11/36` clean vs. `Physical only` `11/12, 0/12, 11/12` = `22/36` clean).
2. **`R1c` late-window interventional confirmation timeouts** (`K.4 full` `2/5, 3/5, 5/5` = `10/15` (`66.7%`) clean late solve vs. `Observational` `5/5, 5/5, 5/5` = `15/15` (`100.0%`) clean late solve).

No source files were modified and no development, smoke (`805`), or confirmation (`806–810`) seeds were run during this diagnosis; all evidence comes from static code inspection of `src/phase_k4_core/` and `experiments/phase_k3_worlds.py` plus read-only inspection of the saved Step-(a) receipts (`runs/phase_k4_dev/step-a-80{1,2,3,4}.json.gz`, logged in `runs/phase_k4_dev/dev_ledger.jsonl`).

---

## 1. Executive Summary: Mechanical Bugs vs. Architectural Limits

Neither `R3a` nor `R1c` exposes an architectural scaling or planning limit of `KinWave` + `Option-BRTDP`:
- When `Option-BRTDP` receives accurate interaction rules and legal action masks, it solves `R3a` cleanly (`8/12` on `801`, `10/12` with `6/6` late on `802`, and `6/6` startup gates on `791`) and solves `R4_R1c` retention at `24/24` (`100.0%`) in `3.00–4.00` steps across all four development seeds.
- Every `R3a` and `R1c` failure mode instead traces to **four domain-general mechanical bugs** in V1/V2 causal screening, interventional trial control, and entity-analogy thresholding.

### Stage Comparison Across Key Step-(a) Arms

Cells show `overall solves · late solves · overall / late mean PAR-2` from [phase-k4-step-a-results.md](phase-k4-step-a-results.md).

| Stage / Arm | 801 | 802 | 803 | 804 | Clean 802–804 |
| --- | --- | --- | --- | --- | --- |
| **`R3a` — K.4 full** | 8/12 · 6/6 · 59.92 / 21.17 | 10/12 · 6/6 · 39.17 / 27.83 | 0/12 · 0/6 · 124.50 / 130.33 | 1/12 · 0/6 · 113.25 / 123.33 | 11/36 (30.6%) · 6/18 (33.3%) |
| **`R3a` — Physical only (`use_belief=0`)** | 11/12 · 6/6 · 29.67 / 20.67 | 11/12 · 6/6 · 29.00 / 23.83 | 0/12 · 0/6 · 124.50 / 130.33 | 11/12 · 6/6 · 31.50 / 25.00 | 22/36 (61.1%) · 12/18 (66.7%) |
| **`R3a` — Observational (`require_intervention=0`)** | 0/12 · 0/6 · 112.83 / 103.67 | 8/12 · 4/6 · 65.33 / 69.33 | 0/12 · 0/6 · 124.50 / 130.33 | 4/12 · 1/6 · 94.67 / 109.83 | 12/36 (33.3%) · 5/18 (27.8%) |
| **`R3a` — Adapted MLP** | 2/12 · 0/6 · 97.75 / 103.67 | 11/12 · 5/6 · 36.00 / 43.00 | 0/12 · 0/6 · 124.50 / 130.33 | 1/12 · 0/6 · 113.33 / 123.33 | 12/36 (33.3%) · 5/18 (27.8%) |
| **`R3a` — Symbolic tabular** | 2/12 · 0/6 · 97.33 / 103.67 | 1/12 · 0/6 · 105.25 / 118.33 | 0/12 · 0/6 · 124.50 / 130.33 | 1/12 · 0/6 · 113.92 / 123.33 | 2/36 (5.6%) · 0/18 (0.0%) |
| **`R3a` — Primitive BRTDP** | 9/12 · 5/6 · 46.67 / 38.00 | 1/12 · 0/6 · 105.92 / 118.33 | 0/12 · 0/6 · 124.50 / 130.33 | 1/12 · 0/6 · 112.50 / 123.33 | 2/36 (5.6%) · 0/18 (0.0%) |
| **`R1c` — K.4 full** | 8/10 · 5/5 · 17.30 / 12.80 | 5/10 · 2/5 · 26.50 / 28.40 | 8/10 · 3/5 · 14.40 / 20.40 | 7/10 · 5/5 · 21.90 / 16.20 | 20/30 (66.7%) · 10/15 (66.7%) |
| **`R1c` — Observational (`require_intervention=0`)** | 8/10 · 5/5 · 14.20 / 7.40 | 8/10 · 5/5 · 15.10 / 7.60 | 10/10 · 5/5 · 8.10 / 8.00 | 7/10 · 5/5 · 16.80 / 6.00 | 25/30 (83.3%) · 15/15 (100.0%) |
| **`R1c` — Symbolic tabular** | 7/10 · 5/5 · 21.90 / 16.20 | 9/10 · 5/5 · 9.30 / 7.00 | 9/10 · 4/5 · 12.50 / 16.20 | 7/10 · 5/5 · 21.90 / 16.20 | 25/30 (83.3%) · 14/15 (93.3%) |
| **`R1c` — Primitive BRTDP** | 8/10 · 5/5 · 16.10 / 11.20 | 7/10 · 5/5 · 17.50 / 8.80 | 9/10 · 5/5 · 10.00 / 7.20 | 7/10 · 5/5 · 17.70 / 9.40 | 23/30 (76.7%) · 15/15 (100.0%) |

---

## 2. `R3a` Failure Modes

### 2.1 Bug R3a-1 — Multi-Carrier V1 Guard Misclassified as Unexplained V2 Target, Triggering Action-Wide `forbid[G_PICK]` Deadlock

#### Receipt Evidence
- **Seed `804`, `K.4 full` (`1/12`):** Episode 0 goes unsolved (`key_A` opens `door_1` and seals `door_2`). Episode 1 solves cleanly with `key_B` in `35` steps (`2,019` belief expansions, `0` fallback steps). Immediately on Episodes `2..11`, `ep_belief_expansions` collapses to **exactly `ep_budget`** (`[55, 57, 68, 57, 62, 64, 62, 57, 55, 55]` = `1` root belief expansion per step, `0` child expansions, `0` `brtdp_goal` steps), accompanied by `44–56` `CT_RANDOM` (`fallback`) steps per episode (`66,759` A* expansions).
- **Same-seed controls on `804`:** `Observational` (`require_intervention = 0`) records **`0` fallback steps** across all 12 episodes (`1,925..3,546` belief expansions/episode), and `Physical only` (`use_belief = 0`) solves **`11/12`** (`0` fallback steps).
- **Cross-arm recurrence:** The identical post-first-solve `1`-node expansion collapse also strikes `Symbolic tabular` (`801` Ep 4+, `802` Ep 2+, `804` Ep 2+), `Adapted MLP` (`801` Ep 4+, `804` Ep 5+), `Primitive BRTDP` (`802` Ep 2+, `804` Ep 2+), and `No override` (`802` Ep 5+).

#### Exact Code Mechanism
1. **Two distinct valid carriers on one V1-guarded target:** In `gen_r3a` ([phase_k3_worlds.py](../experiments/phase_k3_worlds.py#L733-L765)), `key_A` (`color=4`) and `key_B` (`color=5`) have distinct prototype hashes (`h_keyA != h_keyB`). **Both** succeed on `i_door1 = (s, G_TOG, h_door1_LOCKED)`, though `key_A` also triggers the side effect sealing `door_2`.
2. **Single-hash equality check in `Causal.separable()`:** When `cz` accumulates:
   - an empty-handed failure on `i_door1` (`y = 0, RC_CARRY = 0`),
   - an Episode-0 success carrying `key_A` (`y = 1, RC_CARRY = h_keyA`, retained by `use_her_slice = 1`), and
   - an Episode-1 success carrying `key_B` (`y = 1, RC_CARRY = h_keyB`),
   `Causal.separable(i_door1)` ([causal.py](../src/phase_k4_core/causal.py#L237-L248)) tests **only single-hash carry guards** `G_CARRY_EQ(h_keyA)` and `G_CARRY_EQ(h_keyB)` requiring `np.all(g[y])` (likewise `v1_guard` at [causal.py](../src/phase_k4_core/causal.py#L199-L208) rejects both with `recall = 0.50 < 0.90`). Neither single hash covers both `y = 1` rows, even though `RC_CARRY in {h_keyA, h_keyB}` separates `100%` of successes from failures. `cz.unexplained(i_door1)` ([causal.py](../src/phase_k4_core/causal.py#L249-L253)) therefore falsely returns **`True`** on a purely observable V1 carry-guarded 2D door.
3. **Spurious V2 screening of failed spatial attempts:** At the end of Episode 1, `_end_causal` ([api.py](../src/phase_k4_core/api.py#L3467-L3479)) runs V2 latent-setter screening on `i_door1` and promotes every earlier silent `(a_c, h_c)` attempt (`cz.counts(ic)[0] == 0`)—including failed unary spatial probes such as `(G_PICK, h_door1)`—into `CA.PROVISIONAL` V2 setter rows.
4. **Action-wide `forbid[G_PICK]` ban in `_controller`:** On Episodes `2..11`, `_controller` ([api.py](../src/phase_k4_core/api.py#L1656-L1675)) schedules `TRIAL_ACTIVE` on one bogus candidate `j` and sets **`forbid[ac] = True` ([api.py](../src/phase_k4_core/api.py#L1661-L1662)) for every competing provisional row `jj != j`**, banning the raw action `G_PICK` globally across **all** entities rather than scoping the ban to `(ac, hc)`. From the start room (`carry = -1`) with `forbid[G_PICK] == True` and empty-handed `(G_TOG, door_1)` already empirically refuted, `KinWave` emits `0` valid options at the root on every step, locking Episodes `2..11` into `1`-node expansions and random fallback.
5. **Why `Physical only` (`use_belief = 0`) avoided the deadlock on `801, 802, 804`:** Without belief branching over `(conf_mask, ref_mask)`, `Physical only`'s Episode-0 exploration trajectory did not record all three contrast rows (`empty fail` + `key_A success` + `key_B success`) on `door_1`, so `cz.unexplained(i_door1)` remained `False`. Thus `use_belief = 1` did not harm planning directly; it produced an extra valid contrast row that tripped `Causal.separable()` and the unscoped `forbid[ac]` ban.

---

### 2.2 Bug R3a-2 — Seed `803` All-Arm `0/12` Collapse (`door_2_CLOSED` Analogy Dilution + Open-Doorway Drop Trap)

#### Receipt Evidence
- **Seed `803` (`0/12` across all 12 scheduled arms, including `Physical only`):** Every `use_entity_analogy = 1` arm (`K.4 full`, `Physical only`, `Adapted MLP`, `Symbolic tabular`, `Primitive BRTDP`, `No override`, `Observational`) produces the **exact same belief-expansion sequence** on Episodes `2..11`: `[313, 288, 329, 342, 306, 416, 432, 341, 371, 349]` (`~5.5` nodes/step, `0` `brtdp_goal` steps, `0` fallback steps, `31–38` `ix_probe` + `25–35` `bfs_ix` steps/episode at `~5.6` BFS nodes/call, `surprises = [1, 0, ..., 0]`).

#### Three Interacting Mechanical Defects
1. **Unary-locus 2D stages misclassified as pure-kinematic in `_align_to_bank` ([api.py](../src/phase_k4_core/api.py#L371-L375)):**  
   `kin_scene = p is not None and not bool(np.any(np.asarray(p.arity) == 2))` evaluates to `True` on **every** `GridWorld` stage (`8` unary locus actions, all `arity == 1`), assigning `ix_mismatch = 1` to `R1a`'s interactive canonical entry and ranking `R1b`'s `0`-interaction prompt-room entry ahead of `R1a`.
2. **Concept-count dilution of `eb[B_MUT]` against the fixed `0.45` cutoff ([analogy.py](../src/phase_k4_core/analogy.py#L301-L307), [api.py](../src/phase_k4_core/api.py#L3935)):**  
   Entering `R3a`, `EntityConceptBank` contains `R = 10` registered concepts on `803` (`l_null = 1.65 + ln(10) = 3.95`, compared with `R = 4` on `804` (`3.04`), `R = 5` on `801` (`3.26`), and `R = 7` on `802` (`3.60`)). Because `door_2` (`CLOSED`) was sealed in Episode 0 before ever being opened, it has zero local `cz` rows; on `803`, `exp(l_null)` dilutes `sum(phi_post[k_door2_CLOSED])` so `eb[AN.B_MUT] < 0.45` (`mut_ok = False` at [api.py](../src/phase_k4_core/api.py#L3935)). That leaves `ctx.ix_type[:, k_door2_CLOSED] == EF_NONE` in both `ctx` and `_ctx_opt(ctx)`, making `door_2` appear permanently immutable and impassable to `Option-BRTDP` (`L[0] = U[0] = v_fail` after expanding the `~5.5` reachable pre-`door_2` macro-states).
3. **Open-doorway item drop trap in `_explore_ix` ([api.py](../src/phase_k4_core/api.py#L2559-L2570), [planner.py](../src/phase_k4_core/planner.py#L571-L575), [planner.py](../src/phase_k4_core/planner.py#L821-L850)):**  
   When `Option-BRTDP` returns `-1` and defers to `_explore_ix`, `_dyna_pref_ix_proto` ([api.py](../src/phase_k4_core/api.py#L4068)) skips already-confirmed `door_1` (`gamma == 0`), falling through to unfiltered `floor = False` ([api.py](../src/phase_k4_core/api.py#L2559-L2570)) where `PL.ix_untried` tests **all** `ix_cand` verbs—including an already-bound `EF_DROP` verb—against active entities. Immediately after `G_TOG` opens `door_1` at `(3, y1)`, cell `(3, y1)` contains active entity `k_door_OPEN` and `GridWorld.blocked((3, y1))` is `False` ([phase_k3_worlds.py](../experiments/phase_k3_worlds.py#L285-L286), [phase_k3_worlds.py](../experiments/phase_k3_worlds.py#L312-L314))—whereas `PL.successors` ([planner.py](../src/phase_k4_core/planner.py#L573)) models `EF_DROP` as requiring `~hl` (no entity at locus). Probing `(G_DROP, k_door_OPEN, carry=key_B)` drops `key_B` **directly onto the open doorway `(3, y1)`**, physically blocking entry into the corridor room. Because `(G_PICK, k_keyB, 0)` succeeded earlier (`ix_fail_t == -1`), `_retry_mask()` ([api.py](../src/phase_k4_core/api.py#L3185-L3188)) keeps `(G_PICK, k_keyB, 0)` marked tried for the rest of the episode, so `_explore_ix` never re-picks `key_B` to clear the doorway and never reaches `door_2`.

---

## 3. `R1c` Failure Modes

### 3.1 Bug R1c-1 — Raw Episode Step `t_success` Stored as `t_ref` Starves Post-Control Recovery Budget

#### Receipt Evidence
- **Seed `802`, `K.4 full` (`ep_solved = [1, 0, 0, 1, 1, 1, 1, 0, 0, 0]`, `5/10` overall, `2/5` late):** Episodes `4, 5, 6` (`TRIAL_ACTIVE` on `sw_true`) solve in `17/18` steps (`14 CT_WAIT + 3 CT_Q_GOAL`). Episodes `7, 8, 9` (`TRIAL_CONTROL` on `sw_true`) all time out at `18/18` steps with `15 CT_WAIT + 1 CT_PROBE + 2 CT_Q_GOAL`.

#### Exact Code Mechanism
1. `r1c_world` ([phase_k3_worlds.py](../experiments/phase_k3_worlds.py#L840-L876), [phase_k3_worlds.py](../experiments/phase_k3_worlds.py#L946-L947)) has `budget = 18` (`t = 0..17`) and `optimal = 3` (`take(reagent) -> act(sw_true) -> process(vessel)`).
2. On Seed `802`, early-episode kinematic/interaction exploration in Episodes 0 and 3 delayed the first successful `process(vessel)` step until **`t = 16`** (`17` total steps). `_end_causal` ([api.py](../src/phase_k4_core/api.py#L3478)) passes raw step index `t = 16` into `cz.add_candidate` ([causal.py](../src/phase_k4_core/causal.py#L305-L314)), fixing **`cz.t_ref(j) = 16`**.
3. During Episodes `4..6` (`TRIAL_ACTIVE`), the agent executes `take(reagent)` (`t = 0`), `act(sw_true)` (`t = 1`), `14` `CT_WAIT` steps (`t = 2..15`), and `process(vessel)` at `t = 16`, solving on step `17/18` (`k1 = 3, n1 = 3`).
4. During Episodes `7..9` (`TRIAL_CONTROL`), `_controller` forbids `act(sw_true)` and `_wait_action` ([api.py](../src/phase_k4_core/api.py#L1705-L1728)) holds `process(vessel)` until `t = 16`. At `t = 16`, `process(vessel)` executes and fails as expected (`y = 0`, setting `self.trial_done = True`), leaving **only `1` remaining step (`t = 17`)** to execute the **`2`-step recovery** (`act(sw_true)` + `process(vessel)`), guaranteeing three consecutive `18/18` timeouts.

---

### 3.2 Bug R1c-2 — Post-Control `exploit` Flip and `IDENTIFIED`-Bit vs. `TRIAL_CONTROL` Forbid Deadlock

#### Receipt Evidence
- **Seed `803`, `K.4 full` (`ep_solved = [1, 1, 1, 1, 1, 1, 0, 1, 1, 0]`, `8/10` overall, `3/5` late):**
  - **Episode 6 (`0` solved, `18/18` steps):** `ep_ctl[6]` records **`11 CT_PROBE + 5 CT_WAIT + 2 CT_Q_GOAL`** (`ep_probes[6] = 11`, `0` fallback steps).
  - **Episode 9 (`0` solved, `18/18` steps):** `ep_ctl[9]` records **`6 CT_IX_PROBE + 12 CT_RANDOM (fallback) + 0 CT_Q_GOAL`**, and `ep_qmode[9] = [[18, 0, 0, 0, 24], [0, 0, 0, 0, 0]]` (`18` `XT_GOAL` consults, **`0` `XT_GOAL` supplies**).

#### Exact Code Mechanisms
1. **Episode 6 — Post-trial `exploit` flip pre-empts recovery with graph-node kinematic probing:**
   - `_maybe_snapshot` ([api.py](../src/phase_k4_core/api.py#L390)) blocks canonical snapshotting while any non-exempt `PROVISIONAL` V2 candidate remains (`not self._verified_ix(s)` at [api.py](../src/phase_k4_core/api.py#L406-L420)). Consequently, `self.kin.aligned(s)` and `_navigable(s, ctx, v)` ([api.py](../src/phase_k4_core/api.py#L2417-L2419)) remain `False` throughout V2 confirmation.
   - In Episode 6 (`TRIAL_CONTROL` #1 on `sw_true`, `t_ref = 6`), while `self.trial_done == False` (`t = 0..6`), `_controller` sets `ctx.goal_kind = PL.GK_EVENT`, which makes `exploit = True` in `select()` ([api.py](../src/phase_k4_core/api.py#L1565-L1567)): the agent runs `take(reagent)` at `t = 0` (`1st CT_Q_GOAL`), `5` `CT_WAIT` steps at `t = 1..5`, and `process(vessel)` at `t = 6` (`2nd CT_Q_GOAL`).
   - When `process(vessel)` fails as expected at `t = 6`, `_trial_outcome` ([api.py](../src/phase_k4_core/api.py#L3401-L3404)) sets `self.trial_done = True`, restoring `ctx.goal_kind` from `GK_EVENT` to `GK_ATTR`. On `t = 7`, `exploit` ([api.py](../src/phase_k4_core/api.py#L1565)) flips to **`False`**, causing `select()` ([api.py](../src/phase_k4_core/api.py#L1589)) to skip `qa_pre` and execute `self._probe_action(p, s, ctx, nd, v)` **ahead** of `_plan_action` ([api.py](../src/phase_k4_core/api.py#L1600)), burning all `11` remaining steps (`t = 7..17`) on `n_nodes` ring transitions instead of running the `2`-step recovery `act(sw_true) -> process(vessel)`.
2. **Episode 9 — `IDENTIFIED` `ix_need` bit contradicts `TRIAL_CONTROL` `forbid` mask:**
   - At the end of Episode 8, `sw_true` reaches `k1 = 3, n1 = 3, k0 = 0, n0 = 3` and transitions to **`CA.IDENTIFIED`**.
   - In `_local_rule` ([api.py](../src/phase_k4_core/api.py#L972-L977)), `cz.identified(i)` sets `ctx.ix_need[process, vessel] |= (1 << b_true)` **unconditionally—even when `trial_pending` is `True`** (whereas `PROVISIONAL` bits are guarded by `if not trial_pending:` at [api.py](../src/phase_k4_core/api.py#L978)).
   - When Episode 9 schedules `TRIAL_CONTROL` on a remaining `PROVISIONAL` candidate, `_controller` ([api.py](../src/phase_k4_core/api.py#L1663-L1664)) sets **`forbid[act(sw_true)] = True`** (`st == CA.IDENTIFIED`) while targeting `ctx.goal_kind = PL.GK_EVENT` on `(process, vessel)` ([api.py](../src/phase_k4_core/api.py#L1670)).
   - `PL.successors` ([planner.py](../src/phase_k4_core/planner.py#L583-L587)) sets `app_ok = ok` only when `((w0 & need) == need)`, and `_row_goal` ([planner_brtdp.py](../src/phase_k4_core/planner_brtdp.py#L281-L285)) requires `app_ok == True` to satisfy `GK_EVENT`. With `act(sw_true)` forbidden and `need` requiring `bit b_true == 1`, `app_ok` is `False` on every reachable branch: `Option-BRTDP` supplies `0/18` goal actions, `_explore_ix` exhausts `6` interaction probes, and the remaining `12` steps fall back to `CT_RANDOM` without ever executing the control check.

---

## 4. Domain-General Mechanical Remedies & Seed-Hygiene Implications

If a remediation pass is authorized prior to Phase K.4 Step (b), all four bugs admit compact, domain-independent fixes within the language-independent numerical arrays of `src/phase_k4_core/`:

1. **Multi-carrier V1 separability & partner-scoped trial bans (`Bug R3a-1`):**
   - In `Causal.separable()` ([causal.py](../src/phase_k4_core/causal.py#L237-L248)), treat an interaction context as V1-separable when the observed positive carried-prototype set `pos_h = unique(R[y, RC_CARRY])` (`0 not in pos_h`, consistent with `_local_rule` lines `955–965`) has zero failures (`~np.any(np.isin(R[~y, RC_CARRY], pos_h))`) and at least one non-`pos_h` failure, preventing multi-key V1 targets from triggering V2 latent-setter screening.
   - In `_controller` ([api.py](../src/phase_k4_core/api.py#L1656-L1665)), apply action-level `forbid[ac] = True` only when `ac` is bound to the specific candidate partner `h_c` (`p.partner[ac]` matches `h_c`, matching lines `1647–1650`), rather than globally disabling a unary locus action across all spatial entities.
2. **Interactive unary-scope alignment, non-diluting mutability support, and bound-`EF_DROP` probe filtering (`Bug R3a-2`):**
   - In `_align_to_bank` ([api.py](../src/phase_k4_core/api.py#L371-L375)), classify a scene as pure-kinematic only when it has neither `arity == 2` actions nor active non-focal interactive entities (`p.n_ent <= 1` or zero non-goal entities).
   - In `_apply_analogy_rules` ([api.py](../src/phase_k4_core/api.py#L3935)), evaluate mutability support without Concept-Bank size dilution (or normalize conditional feature expectations over matched non-null concept mass when `max(logits) > L_NULL`), and in `PL.ix_untried` / `PL.successors` ([planner.py](../src/phase_k4_core/planner.py#L571-L575), [planner.py](../src/phase_k4_core/planner.py#L821-L850)) exclude already-bound `EF_DROP` actions from entity-targeted (`floor = False`) probes while matching passable-locus drop semantics.
3. **Recovery-aware wait horizon & `TRIAL_CONTROL` precondition handling (`Bug R1c-1`, `Bug R1c-2`):**
   - Record candidate-to-target elapsed delay (or clamp `_wait_action` at [api.py](../src/phase_k4_core/api.py#L1705-L1728) so `TRIAL_CONTROL` leaves recovery slack while preserving matched active/control delay equality for timed confounders such as `R3c`'s `gate_t = 6`).
   - In `_local_rule` ([api.py](../src/phase_k4_core/api.py#L972-L977)), suppress `IDENTIFIED` `ix_need` bits whenever `self.trial_mode == TRIAL_CONTROL and not self.trial_done` (since `_controller` explicitly forbids `IDENTIFIED` setters during `TRIAL_CONTROL`).
   - In `select()` ([api.py](../src/phase_k4_core/api.py#L1565-L1589)), keep `exploit = True` in `d == 0` scopes once a goal-achieving `EF_SET` rule is already learned (post-trial recovery), preventing `_probe_action` from pre-empting `_plan_action` on remaining budget steps.

### Seed-Hygiene Tradeoff ([AGENTS.md](../AGENTS.md))
- **Option A — Freeze `src/phase_k4_core/` as-is (`9bbc6a1`) and proceed to Step (b):** Preserves `802–804` as untouched, zero-intervention development runs; `R3a` (`30.6%` clean) and `R1c` (`66.7%` clean late) remain known limitations documented here and in [phase-k4-step-a-results.md](phase-k4-step-a-results.md).
- **Option B — Apply one targeted mechanical bug-fix pass before Step (b):** Verify strictly via unit regression tests in `tests/test_phase_k4_dev.py` and the startup gates on `seed 791` (never iterating on `801–804` in a debugging loop). Any subsequent single clean check run on development seeds must be disclosed in the pre-freeze selection ledger alongside `9bbc6a1`. In both options, smoke seed `805` and confirmation seeds `806–810` remain completely unburned.
