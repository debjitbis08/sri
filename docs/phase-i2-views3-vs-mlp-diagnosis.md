# Phase I.2 `Views3` vs. `SimpleMLP` Interactive Applicability Diagnosis (`seed 660`)

**Scope & Status:** Post-smoke analytical diagnosis of [phase-i2-smoke-results.md](phase-i2-smoke-results.md) and [phase-i2-boundary-checkpoint.md](phase-i2-boundary-checkpoint.md) on held-out `seed 660` (`src/phase_i2_core/` frozen at `SHA-256 4bbf760b90f4097d0a340267a92405303be8c1e2863998bffbeb2c54309e921e`, commit `dac0d14`; confirmation seeds `746–750` unburned). No frozen source files, contracts, or receipts were modified.

---

## 1. Controlled Comparison & Summary Table

In `experiments/phase_i2_contract.py:108`, `_ARM_CONFIG["matched_simple_transition_baseline"] = {"core_backend": "simple_mlp"}`. Every planner, explorer, SCM, `V1`/`V2`/`V3` constructor, and `SelectionDiagram` transport module is **identical** between `causal_constructor_full` (`DynamicViews3Backend`, `2.02 MiB` checkpoint) and `matched_simple_transition_baseline` (`SimpleMLPBackend`, `< 0.60 MiB` checkpoint).

Every performance gap on `seed 660` therefore originates strictly from how the two backends initialize, score, and update mode applicability $\hat{p}_m(z_u, z_v, g_{\text{dyn}}) = \sigma(\ell_m)$, and how small shifts in $\hat{p}_m$ interact with three downstream discrete gates:
1. Planner pruning gate: `MIN_MODE_PROB = 0.35` (`src/phase_i2_core/planner.py:2175`);
2. Exploration surprise gate: `s_surprise = 1.0` when a failed action had `max_pred_p > 0.55` (`src/phase_i2_core/substrate.py:2486`);
3. Online transport revocation gate: `SelectionDiagram.revoke_on_surprise` when `max_q >= 0.90` and `nll > 2.5` (`src/phase_i2_core/agent.py:588`).

| Track (`seed 660`) | `Views3` (`causal_constructor_full`) | `SimpleMLP` (`matched_simple_transition_baseline`) | Primary Mechanism Isolating the Gap |
|---|---:|---:|---|
| **`C2` (`MagneticCratePush`)** | `0.125` late (`0.333` early) | **`1.000` late (`0.667` early)** | Triple-`F.normalize` `0/0` gradient overflow (`inf` in `clip_grad_norm_` $\implies$ `0.0` updates across all `23` consolidations) + uncalibrated $+\log K$ prior (`0.80 > 0.55`) $\implies$ wrong `V2` mode binding (`trans:focal` instead of coupled `trans:focal+front`) |
| **`B4_boxpush` (Tier B)** | `0.400` late | **`1.000` late** | Absolute `(x, y)` + facing leakage into `z_u, z_v` + untrained `vw.sensory` locked by `B1` EWC anchor (`ewc_lambda = 1.5`) + unaligned shared `pool_fc` $\implies$ valid push scored `0.3004 < 0.35` (`MIN_MODE_PROB`) |
| **`C1` (`VaultHeistWorld`)** | `0.625` late (`0.500` early) | **`1.000` late (`1.000` early)** | $+\log K$ prior (`0.80`) drives rapid `p_hat = 1.000` saturation (`max_q >= 0.90`), triggering false `SelectionDiagram` suspension of `prog:0` (`AcquireWitnessApply_0`, callee of hierarchical `prog:6`) on `EP 2 step 5` |
| **`B5d_symbolic_alchemy` (continual)** | **`227.50`** | `5.50` *(cold: **`227.50`**)* | Freezing `SimpleMLP`'s `fc1..fc3` in episodic scopes after ~`100` interactive slots strands newly initialized `op_emb` rows in negative regions (`< 0.35`), whereas cold-start `SimpleMLP` ties `Views3` at `227.50` |
| **`B1_clutrr` (`k=5,6` unseen)** | **`0.940`** (`0.920` overall) | `0.820` | `SimpleMLP` lacks shared bilinear composition $M_{r_1} M_{r_2}$ and algebraic transpose $M_r^\top$ |

---

## 2. Four Exact Root-Cause Mechanisms

### 2.1 `C2` (`0.125` vs. `1.000`): Triple-`F.normalize` Singularity (`grad_norm = inf`) + $+\log K$ Prior Bias + Wrong `V2` Mode Binding

1. **Exact `0.0` parameter updates across all `23` consolidations (`460` AdamW steps) on `C2`:**
   - In `SensoryAdapter.forward` (`src/phase_i2_core/substrate.py:970–975`) and `DynamicViews3Backend.score_batch_torch` (`substrate.py:1086–1089`), biases `sensory.b`, `sensory.b1`, `sensory.b2`, `pool_fc1.bias`, and `pool_fc2.bias` are initialized to **exact zero**.
   - On any 1-body operator (`z_v = 0`) evaluated in a state with zero dynamic context (`g_dyn = 0`)—which holds on **every** transition of `C2` Stage 1 (`D1_AntipodalSlider`) and is then stratified via `old_must` into **every** subsequent `C2` consolidation batch (`substrate.py:2983–2991`)—the partner branch passes exact zero vectors through **three nested `F.normalize(..., eps=1e-8)` operations**:
     1. `lin = F.normalize(z_v @ W + b, eps=1e-8)` (`0 / 1e-8`, Jacobian scale $10^8$),
     2. `ev = F.normalize(lin + nl, eps=1e-8)` (`0 / 1e-8`, chained Jacobian scale $10^{16}$),
     3. `ev_eff = F.normalize(ev + dv, eps=1e-8)` where `dv = pool_fc2(gelu(pool_fc1([0, 0]))) = 0` (`0 / 1e-8`, chained Jacobian scale $10^{24}$).
   - Multiplying by upstream loss derivatives ($\sim 3 \times 10^{-3}$) yields pre-clip $\left\|\nabla_b \mathcal{L}\right\|_2 = 3.64 \times 10^{21}$. Inside `torch.nn.utils.clip_grad_norm_(params, 5.0)` (`substrate.py:3205`), computing the global norm squares this value:
     $$(3.64 \times 10^{21})^2 = 1.32 \times 10^{43} > 3.40 \times 10^{38} = \text{float32}_{\max} \implies \text{total\_norm} = \infty.$$
   - Scaling all `41` parameter tensors by `5.0 / inf = 0.0` sets **every gradient in `DynamicViews3Backend` to `±0.0`**, while `AdamW` decoupled `weight_decay` on `0.0` biases leaves them at exact `0.0`. Across `seed 660`, end-of-curriculum norms confirm:
     - `C1` (`24` consolidations, `g_dyn != 0` in Stage 1): `||sens.b|| = 3.129352`, `||kbias|| = 2.918128`, `||slot_pool_b|| = 3.093636`;
     - **`C2` (`23` consolidations, `z_v = 0, g_dyn = 0` in Stage 1): `||sens.b|| = 0.000000`, `||kbias|| = 0.000000`, `||slot_pool_b|| = 0.000000`**;
     - `C3` (`32` consolidations, `g_dyn != 0` in Stage 1): `||sens.b|| = 4.140113`, `||kbias|| = 7.949523`, `||slot_pool_b|| = 9.006529`.
   - **Why `SimpleMLPBackend` did not overflow:** `SimpleMLPBackend.score_batch_torch` (`substrate.py:1170–1174`) omits the third `F.normalize(ev + dv)`. With only two nested `eps=1e-8` normalizations, its Step-1 gradient norm is $\sim 10^{13}$, whose square $\sim 10^{26} < 3.40 \times 10^{38}$ stays finite in `float32`, immediately moving `sensory.b` off `0.0` on Step 1 so Steps `2..20` train normally.

2. **Uncalibrated $+\log K$ branch-aggregation prior (`p_0 = 0.800` vs. `0.500`):**
   - `DynamicViews3Backend` aggregates $K = 4$ bilinear branches via uncentered `torch.logsumexp(s, dim=-1)` (`substrate.py:1100`). With `kbias = 0` and $s_k \approx 0$, every new slot starts at $\ell_0 \approx \log 4 = +1.3863 \implies \hat{p}_0 = \sigma(\log 4) = 0.8000$, permanently above `s_surprise`'s `0.55` threshold (`SimpleMLP` starts at $\ell_0 \approx 0 \implies \hat{p}_0 \approx 0.50 < 0.55$).

3. **Downstream `V2` latent mode-binding race on `MagneticCratePushWorld`:**
   - Stuck at $\hat{p} \approx 0.800$ on every mode, `Views3` triggered `s_surprise = 1.0` early on `ACT_FWD` (`local_act = 2`), activating `LatentMotif_Repair` when `ACT_FWD` only had **1-body free walking** (`slot 9`, `trans:focal:e0=1`), locking `gated_slot_id = 9` (`src/phase_i2_core/agent.py:540–555`).
   - When **2-body coupled crate pushing** (`slot 18`, `trans:focal+front:ego_aligned`) was discovered later on the same `ACT_FWD`, `gated_slot_id = 9` blocked `reqL = [1]` from binding to `slot 18`. `Views3` therefore treated uninspected crate pushes as unconditionally safe (`reqL = []`), jamming magnetized crates across target episodes (`0.125` late), whereas `SimpleMLP` bound `reqL = [1]` cleanly to `slot 18` (`trans:focal+front:ego_aligned`), admitted `DiagnoseAndRepair_4`, and achieved `1.000` late.

---

### 2.2 `B4_boxpush` (`0.400` vs. `1.000`): Coordinate/Pose Leakage + Premature `B1` EWC Anchor + Unaligned Shared Pooler

Exact zero-observer-effect replay of `Tier B` (`B1..B4`) on `seed 660` shows that `Views3`'s coupled box-push mode (`slot 49`, `trans:focal+front:ego_aligned`, `pos = 13, neg = 1`) scored its five retained positive replay transitions at:
$$\hat{p}_{\text{pos}} = [0.9744,\; 0.9803,\; \mathbf{0.3004},\; 0.9744,\; 0.9803].$$
Because **`0.3004 < MIN_MODE_PROB (0.35)`** (`planner.py:2175`), `WA*` rejected valid pushes from that coordinate/orientation as inapplicable, failing Episodes `0, 5, 7, 8` (`[0, 1, 1, 1, 1, 0, 1, 0, 0, 1]`, `0.400` late vs. `SimpleMLP` `slot 50`'s `[1.0, 1.0, 1.0, 1.0, 1.0]` and `1.000` late). Three structural flaws in `Views3` caused that drop:

1. **Raw absolute coordinates and facing leak into `z_u, z_v`:** `encode_entity_z` (`substrate.py:1654–1656`) writes `z[34:36] = tanh(pos * 0.25)` and focal orientation one-hots directly into local entity vectors `z_u, z_v`. Translating a translation-invariant `(agent, box)` pair across the grid rotates `(e_u, e_v)` on $S^{63}$. A single boundary-blocked negative push (`neg = 1`, class-balanced up to `2.5×` at `substrate.py:3026–3028`) carves out a bilinear half-space on $e_u^\top M e_v$ that spills onto nearby valid grid cells.
2. **Untrained `vw.sensory` locked by `B1_clutrr`'s EWC anchor:** `consolidate_relational()` (`substrate.py:3461`) calls `snapshot_ewc_anchor()` immediately after `B1_clutrr`. Relational training uses random entity `anchors` and **never updates `vw.sensory`**, yet `snapshot_ewc_anchor()` (`substrate.py:2915–2926`) locks untrained random `v0..v2.sensory` with unit Fisher weight (`ewc_lambda = 1.5`) alongside `vw.B` (plus `0.50 * rel_loss` co-replay on `vw0.B`), restricting `Views3` from projecting nuisance coordinate channels out of `e_u, e_v` while `SimpleMLP`'s `fc1..fc3` remain completely un-anchored (`substrate.py:3187–3200`).
3. **Single shared `pool_fc` across three unaligned random view frames + unmasked `G32`:** `DynamicViews3Backend` (`substrate.py:1035–1089`) applies one shared `pool_fc1/pool_fc2` to `cat([ev, g_dyn])` and adds `dv` into three views whose `SensoryAdapter` projections (`seed+1, +2, +3`) live in independent random bases, and `predict_modes_batch` (`substrate.py:1899`) feeds unmasked `G32` into `pool_fc1` even when `PA(m)` masked `g_eff` (`substrate.py:1882–1885`).

---

### 2.3 `C1` (`0.625` vs. `1.000`): Overconfident Saturation (`max_q >= 0.90`) Triggering False Skill Suspension

- On `C1` (`VaultHeistWorld`, `scope 3`), `Views3` trained (`||sens.b|| = 3.13`), but starting at $+\log 4 = +1.386$ (`p_0 = 0.80`) caused positive mode scores to saturate rapidly to $\hat{p} = 1.000$ (`max_q >= 0.90`) before negative boundary contexts were encountered.
- On `EP 2 step 5`, an expected precondition failure during macro execution crossed the `max_q >= 0.90, nll > 2.5` threshold (`agent.py:588`), firing `SelectionDiagram.revoke_on_surprise` on `l6_op_side_effect_law` (`scope_rollout_ok = 4/6 = 0.667 < 0.75`) and **suspending `prog:0` (`AcquireWitnessApply_0`, callee of hierarchical `prog:6` `UnsealWitnessApply_6`) in `scope 3`**.
- Without `prog:0` / `prog:6`, 16-step `VaultHeistWorld` instances (`EP 3, 4, 8, 9, 15`) exceeded primitive `WA*`'s search budget (`plan = None`), whereas `SimpleMLP` (`suspended_scopes = []` on `prog:0`) executed hierarchical `prog:5` (`16` steps) to solve `16 / 16` episodes (`1.000` late).

---

### 2.4 Reverse Failure (`B5d` `5.50` vs. `227.50` & `B1` `0.82` vs. `0.94`): Why `SimpleMLP` Fails Continual Episodic Fast-Weight Adaptation

- **Cold-start parity vs. continual collapse on `B5d_symbolic_alchemy`:** Evaluated from cold start on `seed 660`, `SimpleMLP` scored **`227.50`** (`[233, 171, 164, 240, 280, 226]`), **identical** to `Views3` (`227.50`). `SimpleMLP` collapsed to **`5.50`** (`[14, 2, 2, 2, 16, 2]`) **only** after continual training on `B1..B5c`: in episodic `maximize_reward` scopes (`substrate.py:3065–3072`), freezing shared `fc1..fc3` to protect `B2..B5c` leaves newly minted `op_emb` rows in negative regions of `fc1..fc3` (`p_hat < MIN_MODE_PROB = 0.35`), preventing `WA*` from planning potion/harvest sequences within 20 fast-weight steps.
- **Multi-hop relational composition (`B1_clutrr` `k=5,6`):** Without a shared $d \times d$ operator algebra supporting matrix composition $M_{r_1} M_{r_2}$ and transpose $M_r^\top$, `SimpleMLP` trailed `Views3` (`0.820` vs. `0.940`).

---

## 3. Design Requirements for the Next Numerical Relational-Matrix Core

Under [language-independent-architecture.md](language-independent-architecture.md), the next core keeps relational matrices as the unified substrate for transitions, relations, and composed skills while eliminating all five failure modes above:

1. **Singularity-free code geometry (zero `0/0` `F.normalize` chains):**
   - Never represent unary/absent partner operands as raw zero vectors fed into stacked `x / max(||x||_2, 1e-8)` layers with zero biases. Bind unary operators to an explicit unit-norm self/null role vector $e_{\varnothing} \in \mathbb{R}^d$ (or diagonal quadratic form $e_u^\top M_m e_u$), and apply smooth normalization $x / \sqrt{\|x\|_2^2 + \varepsilon^2}$ ($\varepsilon \ge 10^{-3}$) at most once per code.
2. **Centered log-mean-exp branch scoring (`logsumexp - log K`):**
   - Aggregate $K$ operator branches via $\ell_m = \operatorname{logsumexp}_{k=1}^K(s_{m,k}) - \log K$ so zero-mean initialization gives $\ell_0 = 0 \implies \hat{p}_0 = 0.50$ for every $K \ge 1$, eliminating both `0.80 > 0.55` false surprise cascades and premature `max_q >= 0.90` revocations.
3. **Translation-invariant entity codes + explicit relative spatial relation matrices:**
   - Exclude raw global coordinates `(x, y)` from local entity feature codes $E_u, E_v$; represent spatial incidence, adjacency, and relative displacement strictly through relational matrices $R_{\Delta}[u, v]$ so learned operator applicability generalizes zero-shot across grid locations.
4. **Per-view / coefficient-space context gating & uniform parent masking:**
   - Modulate operator coefficients $c_m(g_{\text{eff}}) \in \mathbb{R}^{2H}$ (or per-view projections inside each view's own frame) using **only** parent-masked context $g_{\text{eff}} = M_{\text{PA}(m)} \odot g$, never adding a single shared `pool_fc` residual across unaligned random view bases or leaking unmasked `G32`.
5. **Empirical-gradient-gated Fisher anchoring + numerical multi-body effect disambiguation:**
   - Anchor EWC/Fisher penalties **only** on parameters with non-zero empirical squared gradients in the consolidated stage (`vw.sensory` stays un-anchored after relational-only graph stages), and bind invented latent state dimensions $z^{\text{lat}} \in [0, 1]^{d_L}$ to operator slots via numerical transition-delta support rank ($\|\Delta X_{\text{row}}\|_0$: 1-body vs. coupled 2-body tensor updates) rather than raw action IDs, string tags, or slot-creation order.

---

## 4. Analytical Probe Compute Note ([computation-reporting.md](computation-reporting.md))

One-off post-hoc single-thread (`torch_num_threads = 1`, `float32`, CPU) analytical replay and mechanism-isolation probes on `seed 660` (stored in conversation scratch outside `reports/`; zero confirmation seeds run):
- Zero-observer-effect bit-for-bit replay of `C1`, `C2`, and `Tier B` `B1..B4` (`exact_smoke_replay_inspect.py`): `127.06 s` wall, `126.96 s` CPU, `514,200 KiB` peak RSS (`100%` episode-by-episode match to `reports/phase-i2-smoke.json.gz`).
- Initial exploratory replay (`views3_vs_mlp_diag_runtime.json`, which revealed that calling `detect_scope(..., freeze=True)` mid-episode alters `_episode_scope_locked`): `644.59 s` wall, `644.36 s` CPU, `745,620 KiB` peak RSS.
- Targeted mechanism checks (cold-start `B5d` `SimpleMLP` parity check, `C1` suspension trace, and `C1`/`C2`/`C3` pre-clip gradient/bias norm audit): `~213 s` wall / CPU.
