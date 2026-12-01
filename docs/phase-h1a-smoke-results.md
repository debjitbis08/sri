# Milestone H.1a-v2 Smoke Results (`seed 522`) — Honest Negative Result & Diagnosis

> **Verdict:** **STOPPED AFTER SMOKE (`seed 522`); CONFIRMATION (`seeds 736–740`) NOT RUN.**
> The frozen H.1a-v2 design (`src/general_core/`, SHA-256 `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59`, commit `3ff60e1`, `git.dirty = false`) passes all mechanical, invariance, serialization, and CPU-scaling gates and shows real online prompt grounding on unseen `BabyAI-GoToObj` / `GoToLocal`, **but fails Milestone H.1a-Core cross-domain competence on unseen non-linguistic worlds** (`Alien-H1a`, `Official SymbolicAlchemy`, `MiniGrid DoorKey/Unlock`).

**Receipts (`docs/computation-reporting.md`):**
- Deterministic scientific JSON: [phase-h1a-smoke.json.gz](../reports/phase-h1a-smoke.json.gz)
- Nondeterministic runtime JSON: [phase-h1a-smoke-runtime.json](../reports/phase-h1a-smoke-runtime.json)
- Contract: [phase-h1a-contract.md](phase-h1a-contract.md)
- Pre-freeze Dev-D1/D2 test suite: `13/13` unit tests passed (`tests/test_general_core_dev.py`, `tests/test_phase_h1a_adapters_and_freeze.py`).

---

## 1. Mechanical, Invariance & Resource Audits (All Passed)

| Check | Result | Measured Value |
|---|---|---|
| Frozen core SHA-256 lock | **PASS** | `e3c3f115b7096502a8f4da4d229beb4df0df687a79df4c7032296a2250972b59` (`9` files, `git.dirty = false`) |
| Adapter LOC & AST audits (`< 120` LOC, zero smuggling) | **PASS (3/3)** | `alien_h1a_adapter.py` (`79` LOC), `symbolic_alchemy_adapter.py` (`49` LOC), `babyai_adapter.py` (`109` LOC), `0` violations |
| Raw-boundary `RelStateScrambler` delta | **PASS** | `0.000` delta across `BoxPush`, `SymbolicAlchemy`, `DoorKey-5x5`, and `BabyAI-GoToObj` |
| Persistent `< 5 MiB` budget & exact roundtrip | **PASS** | `3.9–51.8 KB` across domains (`< 5,242,880 B`), `roundtrip_sha_exact = True`, `episodic_bindings_zero_after_import = True` |
| Whole-run smoke computation | Recorded | Wall `415.70 s`, Process CPU `415.59 s`, Peak RSS `144,160 KB` (`~140.8 MiB`) |

---

## 2. Unseen Evaluation Results (`seed 522`)

### 2.1 H.1a-Core (Non-Linguistic Causal Planning & Active Probing)

| Unseen World | `general_core_full` | `random_legal` | `matched_epsilon_greedy` | `matched_fixed_k` | `non_lifted_tabular` | `pos_only_no_cegar` | `ac3_no_threats` | `naive_relstate_astar` | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Alien-H1a BoxPush`** *(late solve, 8 eps)* | `0.25` | `0.25` | `0.25` | — | `0.00` | `0.25` | `0.25` | `0.25` | `1.00` |
| **`Alien-H1a AlchemyCraft`** *(late solve, 8 eps)* | `0.00` | `0.00` | `0.00` | — | `0.00` | `0.00` | `0.00` | `0.00` | `1.00` |
| **`MiniGrid-DoorKey-5x5`** *(late solve, 8 eps)* | `0.00` | `0.00` | `0.00` | — | `0.00` | `0.00` | `0.00` | `0.00` | `1.00` |
| **`MiniGrid-Unlock`** *(late solve, 8 eps)* | `0.00` | `0.25` | `0.25` | — | `0.00` | `0.00` | `0.00` | `0.00` | `1.00` |
| **Official `SymbolicAlchemy`** *(eval rew, eps 3–6)* | **`80.75`** (`29.4%`) | `12.25` | `0.00` | `34.75` | **`94.50`** (`34.4%`) | — | — | — | `275.00` |

*Note:* On `SymbolicAlchemy`, `no_null_h0_no_recovery` scored identically to `general_core_full` (`80.75`).

### 2.2 H.1a-Prompt (Delayed-Reward Cross-Situational Prompt Grounding, 16 eps)

| Unseen `BabyAI` Level *(raw `prompt_tokens` only)* | `general_core_full` *(all / late)* | `random_legal` *(all / late)* | Steps (`full` vs `random`) | Persistent Bytes |
|---|---:|---:|---:|---:|
| **`BabyAI-GoToObj-v0`** | **`0.688 / 0.750`** (`11/16`) | `0.313 / 0.500` (`5/16`) | `444` vs `772` | `33,306 B` |
| **`BabyAI-GoToLocal-v0`** | **`0.750 / 0.750`** (`12/16`) | `0.500 / 0.250` (`8/16`) | `428` vs `657` | `46,940 B` |
| **`BabyAI-PickupLoc-v0`** | `0.250 / 0.375` (`4/16`) | `0.250 / 0.375` (`4/16`) | `796` vs `838` | `47,510 B` |

### 2.3 Per-Step CPU Latency & `SNLP + Wavefront` vs. `naive_relstate_astar` Scaling

| Domain | `general_core_full` P50 / Mean (`ms/step`) | `naive_relstate_astar` (`<=250` exp) P50 / Mean (`ms/step`) | Speedup (P50 / Mean) |
|---|---:|---:|---:|
| `MiniGrid-Unlock` | `0.85 / 1.01` | `209.78 / 188.94` | **`246.6× / 186.9×`** |
| `MiniGrid-DoorKey-5x5` | `2.08 / 2.23` | `49.96 / 65.03` | **`24.0× / 29.1×`** |
| `Alien-H1a BoxPush` | `2.54 / 35.14` | `96.31 / 100.85` | **`38.0× / 2.9×`** |
| `BabyAI-GoToLocal` | `2.70 / 2.62` | — | — |
| `SymbolicAlchemy` | `4.90 / 63.94` *(P99 `1082.9 ms`)* | — | — |

---

## 3. Root-Cause Diagnosis: Why This Design Is Not Working

Even though `src/general_core/` solves scripted/dev tasks (`10/10` Dev-D1/D2 tests) and demonstrates fast zero-clone wavefront execution (`0.85–2.7 ms` P50) plus strong `GoToObj`/`GoToLocal` prompt grounding (`75%`), **three fundamental architectural failure modes emerged immediately on unseen online domains**:

1. **Sparse Multi-Stage Rare-Operator Discovery Failure (`DoorKey`, `Unlock`, `AlchemyCraft`, `BoxPush`, `PickupLoc`):**
   - `SNLP` can only regress over operators that have **already produced at least one positive transition witness**.
   - In `MiniGrid-DoorKey-5x5`, `MiniGrid-Unlock`, `AlchemyCraft` (stage 2: `infuse` with crystal while `vessel.state == 1`), and `BabyAI-PickupLoc`, discovering the key rare operator requires an exact multi-way coincidence *(e.g. holding key ∧ facing locked door ∧ pressing `toggle`)* within 30–60 steps on randomly reset maps.
   - Local 1-step frontier curiosity (`prober.py`) explores visited states without **object-directed / subgoal-directed exploration** (never systematically carrying every pickupable object to every interactable object to discover latent affordances), so `toggle` (DoorKey/Unlock) and `infuse(1->2)` (AlchemyCraft) are almost never witnessed once, leaving `SNLP` with an empty operator library for the goal (`0%` solve rate, even though `DoorKey` fired `425` wavefront cut-set escalations asking `SNLP` how to open the door!).
2. **Persistent vs. Episodic Continuous Geometry Confusion Under 3D Rotation (`SymbolicAlchemy`):**
   - Scope Splitting (`scope_splits = 1`) and `EC²` probing (`6/6` potion bindings committed per episode) both triggered cleanly on untouched DeepMind `SymbolicAlchemy`, beating `random_legal` (`12.25`), `matched_epsilon_greedy` (`0.00`), and `matched_fixed_k_explore` (`34.75`).
   - However, `general_core_full` (`80.75`, `29.4%` of `275.0` oracle) **lost to `non_lifted_tabular` (`94.50`)** because:
     1. `EpisodicParamSchema.observed_cont_points` persisted 3D cube vertices across episodes even though official `SymbolicAlchemy` applies a **fresh random 3D rotation every episode**, causing `inducer.predict()` to misclassify valid rotated shifts in Episodes 2+ as out-of-bounds no-ops;
     2. `EffectSchema.cont_deltas` coupled `(x, y, z)` displacement with scalar `norm_val` delta (which varies across vertices due to the nonlinear `+12` bonus), fragmenting 6 potion directions into 18+ distinct effect modes and causing `P99 = 1,082.9 ms` latency spikes.
3. **Concrete Soundness Violations Under Incomplete Online Rules (`BabyAI-GoToObj`):**
   - `BabyAI-GoToObj-v0` recorded `42` concrete verification failures (`soundness_violations = 42` in `planner.py`) when optimistic `UNCERTAIN` rules matched inside the fast spatial table wavefront before wall/object blocking preconditions were finalized.

**Decision:** Halt Milestone H.1a-v2 here without running 5-seed confirmation (`736–740`). Any future reset must solve (a) **active affordance/subgoal-directed discovery** for unlearned multi-step operators and (b) **strict separation of episodic continuous geometry / factorized continuous fibers** before re-entering the Freeze Gate.
