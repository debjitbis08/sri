# Milestone H.1a Experiment Contract — Frozen-Core Unseen-Domain Evaluation

> **Freeze Gate History:**
> - **H.1a-v1 (`514228a`, `a07ac598...`):** Initial smoke (`seed 522`) hit `80%` late solve rate on unseen `BabyAI-GoToObj-v0` and `62.5%` on `BabyAI-GoToLocal-v0` (`0` soundness violations, `34 KB`), but exposed two domain-general core bugs: (1) missing `n_effect_vars <= default_max_vars` guard against 15-entity global scene resets (`end_trial`), and (2) repeated `(state, action)` probing loops freezing unscripted online exploration.
> - **H.1a-v2 (current freeze lock):** Fixed only those two domain-general defects (reproduced first via 2 new Dev-D1/D2 unit tests; 10/10 Dev tests pass) before locking SHA-256 `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59`.
> **Frozen Core SHA-256 (`src/general_core/`):** `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` (`9` files, strictly locked; runner aborts on any SHA mismatch).
> **Prior Work:** Reviewed `2026-12-01` per [literature-review.md](literature-review.md) and recorded in [prior-work.md](prior-work.md) and [phase-h-general-core-reset.md §2](phase-h-general-core-reset.md#2-prior-work-local-empirical-grounding--theoretical-predictions).

## 1. Scientific Scope & Zero-New-Solver Rule
Evaluate **ONE** SHA-256-frozen compact core (`src/general_core/`, `< 5 MiB` uncompressed persistent JSON state on CPU) on four structurally diverse **unseen** evaluation domains via stateless `< 120`-LOC AST-audited I/O adapters (`experiments/adapters/`), with **zero** per-benchmark solvers, **zero** core edits after commit `514228a`, and **zero** hidden priors.

## 2. Unseen Evaluation Tracks (Explicit Core vs. Prompt Separation)
- **H.1a-Core (Non-linguistic causal planning & active probing):**
  1. **`Alien-H1a` (`BoxPushEnv` 6×6 & `AlchemyCraftEnv`)** via `experiments/adapters/alien_h1a_adapter.py` (79 LOC): 10 online episodes each (`BoxPush` max 40 steps, `AlchemyCraft` max 30 steps).
  2. **Official Untouched DeepMind `SymbolicAlchemy`** (`OfficialSymbolicAlchemySession`, 10 trials × 20 steps/trial, official `symbolic_obs` float32 + `SlotBasedAction`) via `experiments/adapters/symbolic_alchemy_adapter.py` (49 LOC): 10 episodes/seed (first 2 episodes bootstrap persistent schema & Scope Splitting, episodes 3–10 evaluate cross-episode episodic adaptation vs. exact optimal oracle).
  3. **`MiniGrid/BabyAI` Structural (`MiniGrid-DoorKey-5x5-v0` & `MiniGrid-Unlock-v0` via `FullyObsWrapper`)** via `experiments/adapters/babyai_adapter.py` (109 LOC): 10 online episodes each (max 60 steps).
- **H.1a-Prompt (Delayed-reward cross-situational instruction grounding):**
  4. **`BabyAI` Prompt Suite (`BabyAI-GoToObj-v0`, `BabyAI-GoToLocal-v0`, `BabyAI-PickupLoc-v0` via `FullyObsWrapper`, raw whitespace `prompt_tokens` ONLY, zero mission parsing)** via `experiments/adapters/babyai_adapter.py`: 20 online episodes per level (eval reported on episodes 11–20 after online grounding from terminal reward $r_T > 0$).

## 3. Mandatory Baselines, Mechanism Ablations & Invariance Audits
All comparators share the exact same frozen `src/general_core/` codebase (`CoreConfig` switches only):
1. `general_core_full`: Full Phase H.1a core (Engines 1–4).
2. `random_legal`: Uniform random legal action policy (lower bound).
3. `matched_epsilon_greedy`: Same Engines 1–2, replacing Engine 3 with `ε = 0.2`.
4. `matched_fixed_k_explore`: Same Engines 1–2, fixed `K = 8` exploration then exploit.
5. `non_lifted_tabular`: Disables variable lifting & Yoneda typing.
6. `position_only_wavefront_no_cegar`: Disables CG orientation coupling & CEGAR refinement.
7. `ac3_no_snlp_threats`: Disables SNLP causal-link threat promotion/demotion.
8. `no_null_h0_no_recovery`: Disables $h_0$ unrealizability gate & Stage R1/R2/R3 recovery.
9. `naive_relstate_astar`: Replaces SNLP + Wavefront with primitive-step `RelState` A\* (`<= 250` expansions/step, within the `<= 2,000` cap) to measure CPU latency scaling.
10. **Domain Oracle Upper Bound** (yardstick only, e.g., exact optimal `solve_alchemy_trial_exact_optimal` for `SymbolicAlchemy`).
11. **Raw-Boundary `RelStateScrambler` Audit:** Independent bijections on `act_id`, `attr_id`, `attr_val`, `rel_id`, `prompt_tokens`, and signed coordinate axis permutations — verifying `0.000` solve/reward delta.
12. **Persistence & Round-Trip Audit:** Uncompressed serialized persistent artifact `< 5,242,880 B` (excluding `EPISODIC` working memory) with exact SHA-256 round-trip identity.

## 4. Seed Policy & Computation Reporting (`docs/computation-reporting.md`)
- **Dev smoke seed:** `522` (saved to `reports/phase-h1a-smoke.json.gz` & `reports/phase-h1a-smoke-runtime.json`).
- **Confirmation seeds:** `736, 737, 738, 739, 740` (5 independent fresh seeds, saved to `reports/phase-h1a-confirm.json.gz` & `reports/phase-h1a-confirm-runtime.json`).
- **Theoretical complexity:**
  - Rule specialization (on surprise only): $O(M \cdot B_{\text{lit}}^2 \cdot |D_{\text{hist}}|)$ with $B_{\text{lit}} \le 32$, $|D_{\text{hist}}| \le 256$.
  - Prompt lexicon update (on episode end $r_T > 0$ only): $O(|T_{\text{prompt}}| \cdot |\mathcal{E}_T|)$.
  - `AC-3 + SNLP` regression: $|\mathcal{S}| \le 12$, DAG cycle checks $O(|\mathcal{S}|^2)$, max 384 nodes.
  - Zero-clone `CG`-projected mode wavefront + $O(|\pi|)$ concrete verifier: $O(L_{\text{mode}} \cdot |\mathcal{S}(V_M)|)$ with $|\mathcal{S}(V_M)| \le 1{,}024$; cached unsurprised steps $O(1)$.
  - `"maximize_reward"` B&B allocator: $\le 64$ macro evaluations over per-stone wavefronts ($m \le 16$).
- **Measured computation:** Deterministic scientific metrics stored separately in `.json.gz`; wall seconds, CPU seconds, peak RSS, P50/P99 step latency, SNLP/wavefront/A\* expansion counts, and persistent bytes stored in `-runtime.json`.
