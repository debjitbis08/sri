# Phase B Tools-as-Learnable-Operators Boundary Checkpoint

2026-11-30. Closes the **Phase B (Tools as Learnable Operators: Active Zero-Oracle Tool Discovery, Basis-Curried vs. `BilinearPairNet` Multi-Arg Operators, External Volatile KV Offloading with Flat `O(1)` Core Parameters, Open-World Abstention + Privilege Firewall, Oracle-Free Domain-Conditioned Reliability, and Deterministic Local Software Toolbench)** experimental line, spanning the primary-source literature review ([prior work §Phase B](prior-work.md#phase-b-tools-as-learnable-operators-stateful-black-box-discovery-external-offloading-and-domain-conditioned-reliability-2026-11-30)), the revised pre-contract design ([phase-b-precontract-design.md](phase-b-precontract-design.md)), the unified CPU pilot ([phase-b-pilot.md](phase-b-pilot.md), dev `seed = 520`), both 5-seed fresh confirmation contracts ([phase-b1-contract.md](phase-b1-contract.md), seeds `596–600`; [phase-b2-contract.md](phase-b2-contract.md), seeds `601–605`), and the targeted 5-seed fresh `B3` `CUSUM-UCB` follow-up ([phase-b3-followup.md](phase-b3-followup.md), seeds `606–610`).

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[hypothesis]**.  
All confirmation and follow-up claims below come from **15 fresh, strictly disjoint seeds (`596–610`)** with zero overlap with dev pilot (`520`), post-`v6` (`546–580`), or Phase A (`581–595`), single-thread pinned BLAS/PyTorch CPU execution, and verified **`bit_exact = True`** across every report.

---

## 1. Verified Tool-Using Architecture (`ToolUsingRelationalAgent`)

Built directly on the frozen `views3` + `B2-inter` + `phase_a_core.py` substrate inside [phase_b_core.py](../experiments/phase_b_core.py) **[read, derived]**:

| Subsystem | Role in Phase B | Storage / Footprint | Fresh-Seed Status (`596–610`) |
|---|---|---|---|
| **Active Zero-Oracle Tool Prober + Shadow Compiler (`B1`)** | Arity + 3-valued operator-response mask (`VALID`/`DOMAIN_ERR`/`UNPROBED`) + reset-replay stateful/cursor disambiguation + metamorphic & `MitmOE` laws + continuous shadow compilation (`OnlineViews3Core`, **`BasisCurriedBinaryHead`**, ordered `CompactBilinearPairNet`) | `854.1 KB` base core; **`24.6 KB`** `BasisCurried` (`23.5×` smaller than `BilinearPairNet`); `578–819 KB` `BilinearPairNet` fallback for orthogonal ops | **`CONFIRMED` (`5/5 + D1`)** on `596–600` (`full_agent = 1.000`, `BasisCurried@64 = 1.000`, `D128@2560 = 0.9438`, `T9_random = 0.000` uncompiled) |
| **PKS Offloading + Open-World Slate (`B2`)** | Symbolic `KnowVal(slot)` sensing plans + composite TT key `(env_state, tool_fsm_modes, bound_slate)` + open-world `ungrounded` `DataHandle` abstention (`ABSTAIN (U)`) + zero-drift `A3` frozen docking | **`854,144 B` strictly flat (`0 B` delta across `64×` `M_ext`: `256 → 16,384`)**; `≤ 16 KB` transient slate (`0 B` persistent) | **Mechanically closed** on `596–600` (`3/4 + D1`: `pks_offload_agent = 1.000` on every metric `5/5`, `0 B` growth, `0.000` docking drift; `B2.4` missed solely on baseline `closed_set_nearest_snap` hitting `3/24 = 0.125` vs. `≤ 0.10` on `s599`, 5-seed mean `0.033`) |
| **Oracle-Free `CUSUM-UCB` Reliability Router (`B3`)** | Per-`(tool, domain)` Beta + Page CUSUM (`h = 2.3`) + UCB (`c = 0.03`) + exact Bellman 1-shot fallback routing + stakes-weighted spot-checks + zero-oracle `disputed` arbitration via cross-tool `MitmOE` | **`288 B`** (`48 B` per `(tool, domain)`, `float64`) | **`CONFIRMED` (`4/4 + D1`)** on `606–610` (`spec = 1.332` vs. `global = 2.077`; `noisy80 = 2.258 / 94.2%` vs. `cliff = 3.097`; `stale = 2.497 / 9.1%` vs. `sw = 21.7%`, `stat = 85.7%`; `0.0%` rev / `4.5%` hs clean spot-checks) |
| **Local Software Toolbench + ATMS Bisection + Privilege Firewall (`B4`)** | Reset-replay cursor discovery (`set_filter + cursor_next > 3` records) + `DataHandle` vs. `OpId` / `direct_env` privilege firewall + ATMS minimal lineage supports + `O(log L)` Active Relational Bisection | `0 B` persistent volatile records; `2` bisection checks/failure ($\lceil \log_2 3 \rceil$) | **`CONFIRMED` (`4/4 + D1`)** on `601–605` (`full_bisect = 1.000` solve, `0` clean false strikes, `0` firewall breaches, `cursor_with_replay = 5/5` vs. `without_replay = 0/5`) |

---

## 2. Phase B Experiment & Contract Ledger (`[read]`)

| Study | Fresh seeds | Compute (CPU, 1-thread BLAS/worker) | Verdict | Verified Findings |
|---|---:|---|---|---|
| [Unified Pilot](phase-b-pilot.md) | `520` (dev) | `56.5 s` wall / `56.4 s` CPU (`362.8 MiB`) | Dev baseline (`bit_exact = True`) | Validated all 4 worlds (`B1–B4`), 1-step reset-replay fast-reject, `act_p` response-profile clustering (`1.000` purity), stakes-weighted spot-check counter, and `23.5×` `BasisCurried` win. |
| [Contract Phase B.1](phase-b1-contract.md) | `596–600` | `135.6 s` wall / `467.5 s` worker CPU (`356.2 MiB`) | **`B1 CONFIRMED` (`5/5`)**, **`B2 REJECTED` (`3/4`)**, `D1 PASS` | **`B1`:** `1.000` arity, `5/5` stateful latch & metamorphic laws, `1.000` mask acc (`3-val` cold-start `1.000` vs. `hard = 0.500`), `4/4` algebraic unary compiled (`1.000`), `T9_random = 0.000` uncompiled, **`T4 BasisCurried@64 = 1.000` (`24.6 KB`) vs. `Pair@64 = 0.245` (`578 KB`)**, **`T5 D128 Pair@2560 = 0.9438` (`5/5 ≥ 0.90`)**, `full_agent = 1.000` (`0` ill-typed children vs. `untyped = 71.8`). **`B2`:** **`0 B` flat growth across `64×` `M_ext`**, `1.000` pre/post-mutation solve vs. `memorize` post-mut `0.000` (`+306.7 KB`), `internal = 0.000`, `env_only_tt_key = 0.000`, `frozen_dock = 1.000` (`0.0` drift); `B2.4` missed solely on baseline `closed_set_nearest_snap` scoring `0.125` vs. `≤ 0.10` on `s599` (mean `0.033`). |
| [Contract Phase B.2](phase-b2-contract.md) | `601–605` | `33.4 s` wall / `104.3 s` worker CPU (`349.5 MiB`) | **`B3 REJECTED` (`3/4`)**, **`B4 CONFIRMED` (`4/4`)**, `D1 PASS` | **`B4`:** `cursor_with_replay = 5/5` vs. `without_replay = 0/5`, `0` firewall breaches (`8/8` exec & overwrite blocked `5/5`), **`full_bisect = 1.000` solve, `0` clean false strikes** vs. `blame_last = (0.500, 20)` and `blame_all = (1.000, 6)`. **`B3`:** passed `B3.1, B3.3, B3.4`, beat `asymmetric_cliff` on `5/5` seeds (`-0.7233`), isolated greedy cold-start CUSUM false-reset lock-out on `s604` (`h = 1.9, ucb_c = 0.0`). |
| [Phase B.2 Follow-Up (`B3`)](phase-b3-followup.md) | `606–610` | `32.5 s` wall / `104.3 s` worker CPU (`346.4 MiB`) | **`B3 CONFIRMED` (`4/4`)**, `D1 PASS` | **Validated `CUSUM-UCB` fix (`cusum_h = 2.3, ucb_c = 0.03`):** `0` cold-start lock-outs (`noisy80_usage = 0.9417` across `5/5`, `mean_cost = 2.2583` vs. `cliff = 3.0966` `-0.8383` on `5/5`!), sharper reversible staleness (`9.14%` post-shift stale vs. `sliding_window = 21.7%`, `stationary = 85.7%`), `0.0%` rev / `4.5%` hs clean spot-checks (`0` false resets). |

---

## 3. Retired / Rejected Patterns from Phase B (Do Not Carry Forward)

1. **Immediate `k_out_immediate >= 3` stochastic parking without reset-replay:** Kills deterministic advancing cursors (`cursor_killed_without_replay = 5/5` in `B4`). Always run self-periodicity + 1-step-fast-reject reset-replay checks before parking as `broken_stochastic`.
2. **Greedy CUSUM without UCB optimism or with overly tight `h = 1.9` on noisy tools:** A 3-failure burst on stationary `80%` noise triggers a false reset (`1.95 > 1.9`) and locks out greedy routing (`s604`). Always pair `cusum_h ≥ 2.3` with light UCB exploration (`CUSUM-UCB`, `ucb_c = 0.03`).
3. **1-strike authority cliff (§8.1) as a universal router across mixed noisy/stale tools:** Excels on abrupt `100% → 15%` high-stakes staleness (`5.8` vs. `9.8` failures), **but** severely over-penalizes stationary `80%` noisy tools (`mean_cost = 3.10` vs. `CUSUM-UCB = 2.26` across `10/10` fresh seeds `601–610`). Reserve hard cliffs strictly for verified `0`-error high-stakes authorities or combine with CUSUM.
4. **Hard cold-start applicability masks, `env_state`-only TT keys, and `blame_last` / `blame_all` credit assignment:** Hard-masking unprobed clusters collapses cold-start composition (`0.013` vs. `1.000`); `env_only_tt_key` prunes `100%` of PKS sensing plans as self-loops (`0.000`); `blame_last` fails recovery (`0.500`, `20` clean strikes) and `blame_all` corrupts clean downstream tools (`6` clean strikes).

---

## 4. Honest Scope Limits Carried into Phase C

1. **Workflow-skeleton scope in `B2` / `B4` vs. blind search in `B1` (`[read]`):** While `B1` (`eval_composition_arm`) genuinely planned blindly over discovered opaque `ToolSpec`s using pure `env_state == target` goals, `B2` (`expand_pks`) and `B4` (`eval_b4_arm`) evaluated `64×` flat-byte scaling, composite TT keys, privilege firewalls, zero-oracle cursor discovery, and `O(log L)` lineage bisection over known multi-step workflow skeletons (with short-circuited `blind_planner_no_know_goal` / `stateless_global_trust` baselines). Blind multi-KV / multi-DB schema search over newly discovered query tools belongs to Phase C.
2. **High-stakes staleness regret gap & `B3` tie-breaker accounting (`[read, derived]`):**
   - At `C_fail = 12.0` vs. `c_live = 3.0`, exact Bellman break-even rises from $p^* = 0.50$ to **$p^* = 0.867$** ($1 + 15(1 - p) < 3$). Because fixed-threshold `CUSUM-UCB` (`cusum_h = 2.3, ucb_c = 0.03`) requires 3 failures before flushing pre-shift history and adds post-reset UCB optimism, it trailed `always_slow_safe` (`3.000`, `0` failures) and `asymmetric_cliff_trust` (`3.123`, `5.8` failures) on `606–610` high-stakes staleness (`3.511`, `9.8` failures). Phase C should replace hard threshold resets with **change-point mixture routing** $\hat{p}_{\text{eff}}(S_t) = (1 - \pi_{\text{shift}}(S_t))\hat{p}_{\text{pre}} + \pi_{\text{shift}}(S_t)\hat{p}_{\text{recent}}$ ($\pi_{\text{shift}}(S_t) = \sigma(\gamma(S_t - \tau_0))$), uniting stationary `80%`-noise retention ($p^* = 0.40$) and 1-strike high-stakes suspension ($p^* = 0.867$) from a single posterior.
   - Inside `B3`'s `eval_tracker_stream`, `disputed` tie-breaking called `T_part1`/`T_part2` directly at `0.5` cost rather than reading `prober0.equiv_composites` at full `3.0` (`1.5 + 1.5`) cost. Recomputing from the stored `606–610` `disputed_resolved` counts at full `3.0` cost shifts `CUSUM-UCB` `3.511 → 3.607` and `stationary_beta_ucb` `4.005 → 4.188`, widening `CUSUM-UCB`'s win (`-0.494 → -0.581`, still `5/5` seeds, verdict unchanged); Phase C will wire tie-breaking strictly through discovered `equiv_composites` at full `call_cost`.
3. **Deterministic local toolbench & discrete handles:** `B4` validated undocumented software-tool discovery, cursors, staleness, bisection, and privilege firewalls on a deterministic local pure-Python sandbox (`N_rec = 1,024`, discrete integer handles). Subprocess/OS shell tools and natural-language/string argument parsing remain future surface adapters.
4. **Basis-curried binary head scope (`T4` vs. `T5`):** `BasisCurriedBinaryHead` (`24.6 KB`, `1.000` at `m = 64`) requires the binary operator's action to lie in the span of the frozen `views3` basis bank $B_h$; basis-orthogonal operations ($D_{128}$) fall back cleanly to standalone ordered `CompactBilinearPairNet` (`819 KB`, `m = 2,560`).
5. **Single-source verification & contract-bar hygiene:**
   - Phase B verified tool reliability via environment consequences, metamorphic invariants, and cross-tool `MitmOE` equivalence—it has **not yet** introduced a **costed interactive user/oracle channel (ask vs. probe)**, **echoed/dependent multi-source testimony (Sybil/copying detection)**, or **user-private preferences / irreversibility gates** — the exact target of **Phase C** ([personal small intelligence direction §5 Phase C](personal-small-intelligence-direction.md#phase-c--question-asking-provenance--epistemic-control-ask-vs-probe)).
   - `B2.4`'s `s599` miss (`closed_set_nearest_snap = 3/24 = 0.125 > 0.10`) followed the exact `Binomial(12, 256/4096)` `16.0%` 5-seed tail (mean `0.0333` vs. `0.03125` theory); Phase C contracts should cap noisy baselines on 5-seed means paired with strict per-seed agent-minus-baseline margins. (Minor historical note: `phase_b_pilot.py` hashed compact JSON while gzipping indented JSON; all three fresh confirmation runners hash the exact written bytes byte-for-byte.)

---

## 5. Seed Ledger & Reproducibility

- **Dev pilot:** `520`
- **Post-`v6` confirmations (historical):** `546–580`
- **Phase A confirmations & follow-up:** `581–595`
- **Phase B.1 confirmation (`B1`, `B2`):** `596–600`
- **Phase B.2 confirmation (`B3`, `B4`):** `601–605`
- **Phase B.2 targeted follow-up (`B3` `CUSUM-UCB`):** `606–610`
- **Next fresh unused seed:** **`611`** (Phase C confirmations).
