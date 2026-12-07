# Phase K-Dyna | Pre-Dev Generality & Architecture Remediation Checklist

**Closed, 2026-12-07:** Phase K-Dyna closed at pre-smoke development hold; smoke seed `815` and confirmation seeds `816–820` are unburned. See [phase-kdyna-closure.md](phase-kdyna-closure.md). The checklist below is kept as the historical record; it was not completed.

**Date:** 2026-12-06  
**Target package:** `src/phase_kdyna_core/`, `experiments/phase_kdyna_gates.py`, `experiments/phase_kdyna_contract.py`, `tests/test_phase_kdyna_dev.py`  
**Governing spec:** [phase-k-dyna-q-design.md](phase-k-dyna-q-design.md), [language-independent-architecture.md](language-independent-architecture.md), [computation-reporting.md](computation-reporting.md)

Do **not** run smoke seed `815` or confirmation seeds `816–820` until every item below is resolved and verified.

**Seed-use disclosure (2026-12-07):** `v2` is implemented (not frozen). Before the 2026-12-07 generality fix pass, `runs/phase_kdyna_dev/dev_ledger.jsonl` held `571` entries (`16,384.3 s` summed wall, `41,684.8 s` child CPU, peak RSS `446,244 KiB`). `89` of them touched development seed `811` (`5,804.9 s` wall, `25,753.5 s` CPU), including roughly two dozen iterative fix/inspect cycles on `R2a`/`R2b`/`R3a`, so `811` has been used for structural debugging and is no longer a clean selection seed. Seeds `812–814` have one entry each (rejected `v1` draft, 2026-12-05); smoke `815` and confirmation `816–820` have none. All of these entries count toward pre-freeze selection/tuning cost.

---

## 0. Mandatory Execution & Cost-Accounting Rules

- [ ] **Wrap every command in the cost ledger:** Every gate check, unit test, profiling script, or dev run **must** execute via:
  ```bash
  .venv/bin/python -m experiments.kdyna_cost_ledger --label <label> --seeds <seeds> -- <command>
  ```
  so `runs/phase_kdyna_dev/dev_ledger.jsonl` records all wall time, child CPU, and peak RSS. Explicitly note in pre-freeze documentation that initial `2026-12-06` implementation iterations prior to `review-gates-check` were not wrapped in the ledger.
- [ ] **Zero magic-constant tweaking for gate fixtures:** Do not introduce hand-crafted key/door Manhattan bonuses, stage-specific penalties, or threshold hacks to coax Gate Seed `791` into passing. If a gate fails, fix the underlying representation, gradient flow, or Bellman backup math.
- [ ] **Gate runtime budget (`< 30 s` wall at `GATE_B = 192`):** `experiments/phase_kdyna_contract.py --mode gates` currently takes `260.05 s`. All six gates (including full R3a episode-6 resume) must pass in `< 30 s` total before running `811–814`.
- [ ] **Clean up stale `v1` leftovers:** Remove `src/phase_kdyna_core/__pycache__/qstore.*.pyc` and either delete or rewrite the stale `2026-12-05` `qstore` draft in `docs/phase-kdyna-contract.md` so no conflicting `v1` documentation remains.

---

## 1. P0 — Wire Entity Analogy (`analogy.py`) Into Transitions, Action Grounding & Probes

**Current defect:** `api.py` still delegates cross-domain alignment to K.3's operator-first `align.py` (`_align_to_bank`, `ix_ent`, `map_partner_roles`, `_canon_match`, `_sim`), while `TempEntityAnalogy.expected_beta()`, `TempEntityAnalogy.uncertainty()`, and `EntityConceptBank.C_star` in `src/phase_kdyna_core/analogy.py` have **zero callers** anywhere in the agent. `use_entity_analogy = 0` (`api.py:1501–1509`) merely toggles K.3's old `ix_ent` flag.

- [ ] **Disable K.3 cross-scope action-group/partner matching for entity interactions in `PM_DYNA2`:** Keep `effects.py` / `chem.py` strictly for self-motion (`S1/S2`) and scalar/cube control calibration (`N1/N2`), and do not fall back to `_scene_matches_canon`, `map_partner_roles`, or `_canon_match` raw attribute intersection when `qm == PM_DYNA2`.
- [ ] **Drive interaction rules (`_ix_rules`) from `TempEntityAnalogy` + `EntityConceptBank.C_star`:**
  - Use `TempEntityAnalogy.phi_post[p, :R]`, `TempEntityAnalogy.expected_beta(p, bank)`, and `EntityConceptBank.C_star` (`C_CARRY_UNLOCK`, `C_SET_ENABLE`, `C_COUPLED_SIDE`) to predict unseen-entity affordances (`EF_ACQUIRE`, `EF_DROP`, `EF_SET`, `V1` carry guard satisfaction, `V2` setter enablement).
  - For unmapped arity-compatible raw actions in a new domain, marginalize predicted entity effects over candidate unmapped action slots until real entity-state deltas $(\Delta \text{carry}, \Delta \text{ent\_st}, \Delta v_2)$ bind each raw action to the transition it causes.
- [ ] **Record full multi-role behavioral observations (`F_BETA`):** Update `B_BLOCKS` (entity blocked focal movement), `B_MOVES` (entity displaced on contact), `B_ACQ`, `B_DROP`, `B_MUT`, `B_V1`, `B_V2` (identified setter), and `B_TERM` so `EntityConceptBank` registers **distinct concepts** for keys, doors/barriers, pushable crates, switches, and vessels (never collapsing a domain to a single concept slot).
- [ ] **Use `TempEntityAnalogy.uncertainty(p, bank)` for targeted disambiguation:** Prioritize 1-step behavioral probes toward reachable entities with high posterior entropy under $\tilde{\Phi}_E$ that have non-zero expected causal relevance.
- [ ] **Clean `use_entity_analogy = 0` ablation:** When `use_entity_analogy == 0`, set `gamma_p = 0` and zero `phi_post` with zero fallback to K.3's `ix_ent`.

---

## 2. P0 — Remove Hand-Coded `prog` Heuristic & 384-Node Search Tree from `dyna.py`

**Current defect:** `src/phase_kdyna_core/dyna.py:455–629` allocates a 512-node explicit graph-search table (`f_pos..f_parent`), runs up to `384` best-first expansions per step, computes hand-engineered Manhattan key/door/trap progress shaping `prog` (`dyna.py:538–586`, re-implementing `h_rel` outside `PL.TRAP`), and walks `f_parent` injecting a synthetic `R_GOAL = 64.0` bonus (`best_cached > 16.0` threshold).

- [ ] **Delete `prog` (`dyna.py:538–583`), the 512-node frontier search arrays (`f_pos..f_parent`), and `R_GOAL = 64.0` / `best_cached > 16.0`:** No hand-coded key-distance, door-distance, or stage-specific magic constants may appear in `dyna.py`.
- [ ] **Use true undiscounted SSP Bellman equations:** Step reward $-1$ (`0` absorbing at goal), $V(s, g) = V_\theta(s, g) + V_{\text{fast}}(s, g)$, and 1-step model lookahead $Q(s, a, g) = -1 + (0 \text{ if hit else } V(\hat{s}', g))$.
- [ ] **Implement genuine multi-scale coarse-to-fine `tile_indices` (`dyna.py:67–78`):** Replace the 4 identical-resolution hashes of `rint(pos * 2.0)` with `K_TILE = 4` genuinely distinct spatial scales / shifted grids (e.g., fine unit cell, $2\times$ coarse cell, $4\times$ coarse cell, and half-cell shifted grid for $d > 0$; distinct `(v, carry, causal_delta)` projections for $d = 0$) so nearby continuous states share coarse tiles while adjacent discrete cells remain distinguishable.
- [ ] **Run genuine `B`-budgeted Dyna-2 rollouts + prioritized backups:** Spend `budget = cfg.dyna_b` (respecting `B` strictly—never overriding with `min(max(budget*4, 128), 384)` or `max(budget, 48)`) on short simulated rollouts from $s_t$ interleaved with highest-$|\delta|$ backups in the `256`-slot transition ring.
- [ ] **Cache `goal_open_component` across steps by `(ctx_ver, barrier_sig)`** and vectorize batch successor scoring so per-step `select` runs in `< 2 ms` P50 and `--mode gates` completes in `< 15 s`.

---

## 3. P1 — Fix Zero-Gradient Heads in $V_\theta$ & Replay-Anchor `W_e` Consolidation

**Current defect:** `_dyna_end_episode` (`api.py:3898–3912`) passes all-zero `z_zero` and `m_zero = False` to `RelCore.train_v_theta`, so `c_v_ent`, `c_v_blk`, `Wv_ent`, `Wv_blk`, `w_v[1]`, `w_v[2]`, and `b_blk` receive identically zero gradient across all episodes; meanwhile `train_align_we` runs `100` unbuffered Adam steps at `lr = 0.06` on `W_e`.

- [ ] **Log real `(e_rel, rel_mask, e_blk, blk_mask)` in `Dyna2Planner.record_traj`** and pass them into `RelCore.train_v_theta` at episode end against settled trajectory values (including trajectories with settled subgoal/barrier backups, not just open-corridor walks).
- [ ] **Add a gradient unit test** in `tests/test_phase_kdyna_dev.py` asserting non-zero parameter updates (`||Δc_v_ent||_2 > 0` and `||Δc_v_blk||_2 > 0` for `backend = 0`; `||ΔWv_ent||_2 > 0` and `||ΔWv_blk||_2 > 0` for `backend = 1`) after a locked-door training episode.
- [ ] **Anchor `train_align_we` with replay:** Moderate `train_align_we` (`<= 25` steps, `lr <= 0.02`), mix in stored attribute-pair exemplars of previously consolidated concepts (`EntityConceptBank` / `rb_pairs`) so older concept projections do not drift when new concepts consolidate, and verify `consolidate_scope()` updates `F_tot` and `anchor` over all `use_dyna_v` parameters.

---

## 4. P1 — True In-Room Clutter Invariance & Perimeter Continuous Coordinates

**Current defect:** Up to `8` rare clutter entities inside a room closer to `focal` than the key/door can evict the key/door from `NE_ACT = 8` (`api.py:600–615`), `delta_mut_hash` (`dyna.py:42–64`) hashes mutations of non-causal active entities, and `state.py` discards continuous fractional coordinates before they reach `Dyna2Planner`.

- [ ] **Causal/analogical priority in active-entity selection (`api.py:600–615`):** Rank entities with positive expected causal relevance ($\max_r \tilde{\Phi}_E[p, r]$ over `B_ACQ / B_MUT / B_V1 / B_V2` concepts, spatial-cut blockers, and prompt/goal candidates) **above** unknown passive rare objects regardless of raw L1 proximity.
- [ ] **Restrict `delta_mut_hash` strictly to causally active entities:** Only hash state/position changes of entities that block paths, can be acquired/mutated, set `V2` bits, or are goal targets—so arbitrary state/position mutations of passive clutter inside `NE_ACT` leave `delta_mut_hash` unchanged.
- [ ] **Preserve continuous coordinates through `Percept` (`state.py`):** Retain float positions `fpos[n, D_MAX]` from `obs.cont` alongside integer-packed grid keys when coordinates are non-integer, and use continuous displacements + multi-scale `tile_indices` in `PM_DYNA2` so `PhaseKDynaAgent` natively executes continuous $\mathbb{R}^d$ episodes through `select` / `observe`.

---

## 5. P1 — Fix `dyna2_b0` Parity & Tighten Gates `G-D1` and `G-D5`

**Current defect:** `api.py:3819` skips goal abstention when `dyna_b == 0` (preventing `dyna2_b0` from ever falling through to `_explore_ix`), `gate_gd1` manually mutates `ag.ana` outside the episode loop and passes with `n_concepts == 1`, and `gate_gd5` places homogeneous clutter outside the room and runs a standalone oracle loop for continuous $\mathbb{R}^2$.

- [ ] **`dyna2_b0` controller parity (`api.py`):** Use the exact same reachability/epistemic-probe arbitration rule for `B = 0` and `B > 0` so `dyna2_b0` differs from `dyna2_entity_full` **only** in setting simulated backup budget `B = 0`.
- [ ] **Strict perimeter `G-D1` (`experiments/phase_kdyna_gates.py`):**
  - Zero direct calls to `ag.ana.*` outside `begin_episode / select / observe / end_episode`.
  - Assert `ag.bank.count() >= 2` after Domain A (distinct concepts for `key` and `locked_door`).
  - Place `2` interactable non-key distractor objects inside Domain B's start room; assert live agent interaction suppresses a tried distractor's `phi_post[p, key_r] < 0.05` and solves Domain B.
  - After `end_episode()` consolidation, with `gamma_p = 0`, assert `best_concept_by_embedding` maps Domain B's key prototype to `key_r` (not `door_r`) with cosine margin `>= 0.25` over `door_r`, while Domain A retention remains `1.00`.
- [ ] **Strict perimeter `G-D5` (`experiments/phase_kdyna_gates.py`):**
  - Place `32` clutter entities **with rare distinct attribute codes (`<= 2` instances per code) inside and around the room** (including closer to `focal` than the key) with per-step random clutter mutations; assert `w_fast.nbytes == 16384` and `step_ratio <= 1.15`.
  - Run the continuous $\mathbb{R}^2$ navigation-unlock fixture **end-to-end through `PhaseKDynaAgent.begin_episode / select / observe / end_episode`** with zero external subgoal or heuristic oracle.
