# Phase B Pre-Contract Design Decisions: Tools as Learnable Operators

**Status:** Pre-contract design decisions (revised after external review, 2026-11-30; unified CPU pilot completed on dev `seed = 520` — see [phase-b-pilot.md](phase-b-pilot.md)). **Ready to freeze Contracts Phase B.1 (`596–600`) and Phase B.2 (`601–605`).**  
**Scope:** Resolves the pre-Phase-B literature review checkpoint and design decisions bridging [Phase A boundary checkpoint §4](phase-a-boundary-checkpoint.md#4-honest-scope-limits-carried-into-phase-b) into [personal small intelligence direction §5 Phase B](personal-small-intelligence-direction.md#phase-b--tools-as-learnable-operators), incorporating [continuous, hybrid, and functional entities §2](continuous-hybrid-and-functional-entities-notes.md#2-entities-as-functions-and-gated-operators) (gated entity-operators and basis currying), [direction §2.9](personal-small-intelligence-direction.md#29-provenance-source-trust-and-conflict-resolution) (domain-conditioned reliability, staleness, and channel privilege boundaries), and [direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29) (asymmetric trust / authority-cliff candidate comparison). All primary-source literature findings are recorded in [prior work §Phase B](prior-work.md#phase-b-tools-as-learnable-operators-stateful-black-box-discovery-external-offloading-and-domain-conditioned-reliability-2026-11-30).

Evidence tags follow [literature review](literature-review.md#search-record-and-honesty) and [prior work](prior-work.md): **[read]**, **[abstract]** (abstract/proceedings/search-summary scope), **[derived]**, **[familiar]**, **[hypothesis]**.

---

## 1. Literature Synthesis: What Prior Work Predicts & Mandates for Phase B

Our 12-search primary-source review ([prior work §Phase B](prior-work.md#phase-b-tools-as-learnable-operators-stateful-black-box-discovery-external-offloading-and-domain-conditioned-reliability-2026-11-30)) establishes five hard architectural constraints—plus one exact closed-form theoretical routing prediction—for learning and composing initially undocumented tools on top of the frozen `views3` + `B2-inter` + `BilinearPairNet` core:

1. **Tool learning without documentation = three-valued precondition/affordance learning + metamorphic active probing (not LLM doc-reading) `[abstract, read, derived]`:**
   - Action-model learning (Pasula, Zettlemoyer & Kaelbling 2007; Mourão et al. 2012; Konidaris, Kaelbling & Lozano-Pérez 2018; Chitnis/Silver et al. 2022 NSRT) and RL affordance theory (Khetarpal et al. 2020) establish that sound, fast planning requires separating **applicability domains / initiation sets** from **effects**—pruning ill-typed tool calls before search. Meanwhile, LLM tool frameworks (Toolformer, Schick et al. 2023; ReAct, Yao et al. 2023) rely on pre-supplied API documentation/prompts, fail to chain single-shot Toolformer calls, ignore API cost, and suffer observation-induced hallucination and error compounding across multi-step chains.
   - **Local precedent (`[read]`):** [types from geometry v1](set-types-geometry-v1-results.md) proved that applicability gates read from **operator-response geometry** transfer held-out entity types at `1.000` (vs. `0.29–0.67` from raw entity codes), **but Finding 4 warned** that types untouched by already-taught operators are not separated by operator-response norms alone and gate-mass parsimony shrinks unprobed regions toward `0`. Hence applicability masks must be **three-valued (`VALID`, `DOMAIN_ERR`, `UNPROBED`)**—never hard-pruning unprobed clusters into spurious `UNSAT`. Meanwhile [continuous, hybrid, and functional entities §2.2](continuous-hybrid-and-functional-entities-notes.md#22-three-guardrails-from-prior-local-negative-results) established that passive argument slots and operator slots must stay role-separated.
   - **Zero-oracle probing:** Metamorphic testing (Chen et al. 2018) tests relational invariants across calls—idempotence ($T(T(x)) = T(x)$), inverses ($T_2(T_1(x)) = x$), commutativity ($T_1(T_2(x)) = T_2(T_1(x))$), and cross-tool equivalence ($T_a \equiv T_b$ or $T_a \equiv T_c \circ T_d$)—identifying undocumented tool structure in a handful of probes without any ground-truth oracle.
2. **Stateful tools (including multi-step iterators/cursors) are Mealy / Register Automata—control state must be separated from data payloads and disambiguated via reset-replay `[abstract, derived]`:**
   - Black-box active model learning (Shahbaz & Groz 2009; Cassel et al. 2016 EFSM/Register Automata; Vaandrager 2017) shows that stateful APIs (registers, mode switches, cursors, caches, locks) suffer **state explosion** if data entities ($N$ values) are merged with finite control modes ($|\mathcal{Q}| \ll N$), and lack a free equivalence oracle in interactive worlds.
   - **Critical separation `[derived]`:** Factor every stateful tool into a **small finite control mode** $q \in \mathcal{Q}_{\text{tool}}$ plus **parametric entity operators** over `views3` / `BasisCurried` / `BilinearPairNet`. Disambiguate stateful mode tools AND advancing cursors (`rec_0 → rec_1 → rec_2 → rec_3`) from genuinely broken stochastic distractors via **reset/mutator replay checks** before ever parking a tool as `broken_stochastic`.
3. **Volatile external knowledge offloading requires knowledge-level sensing plans (`PKS`/`XII`) + composite TT keys + continuous shadow compilation `[abstract, derived]`:**
   - External non-parametric memory (DNC, Graves et al. 2016; RAG, Lewis et al. 2020) decouples parameter count from external knowledge size, **but** RAG suffers **index-generator staleness** and **parametric-vs.-external contradiction** when external facts mutate asynchronously.
   - Calling an external key–value tool `kv_get(k)` returns a value unknown at plan time. Classical planning with sensing (XII, Golden, Etzioni & Weld 1994; PKS, Petrick & Bacchus 2002; FF-Replan, Yoon, Fern & Givan 2007) resolves this without belief-state blowup by tracking explicit **`KnowVal(slot)`** preconditions/effects, executing sensing calls to bind unknown values into working memory, and replanning online.
   - **Continuous shadow compilation (`[derived]`):** Hard-classifying a tool as "algebraic vs. KV" after a fixed tiny probe count misclassifies under-sampled non-abelian operators (whose prequential accuracy starts near `0` until reaching identifiability, e.g., Track 2b `D_512` **[read]**). Treating every deterministic tool initially as `external_query_op` (`0` cached volatile facts) and compiling it into an internal zero-call simulator *only* once shadow prequential accuracy and margin cross $\tau_{\text{cert}}$ removes brittle sample cutoffs completely.
4. **Domain-limited, noisy, and abruptly stale tools expose an exact Bellman break-even and a sharp CUSUM vs. cliff vs. window trade-off `[abstract, derived]`:**
   - Source/tool error rates are **domain-conditioned** (Dawid & Skene 1979; TruthFinder, Yin et al. 2008; Dong et al. 2009; Subjective Logic, Jøsang 2016; LinUCB, Li et al. 2010). Under abrupt mid-episode staleness (`100% → 15%`), passive discounting/sliding windows (Garivier & Moulines 2011, D-UCB / SW-UCB) pay continuous stationary efficiency loss and tuning fragility, whereas **explicit change-point detection** (Page 1954 CUSUM; Liu, Lee & Shroff 2018 CUSUM-UCB) detects regime shifts sharply while preserving stationary precision.
   - **Exact closed-form routing prediction (`[derived]`):** Under 1-shot `bump-and-replan` fallback to $t_{\text{fb}}$, trying tool $t$ once in domain $d$ has exact expected step cost:
     $$\mathbb{E}[\text{cost}(t, d)] = c_t + \bigl(1 - \hat{p}_{t,d}\bigr)\bigl(C_{\text{detect}} + V_{\text{fallback}}(d)\bigr).$$
     With $c_{\text{fast}} = 1$, $V_{\text{fallback}} = c_{\text{safe}} = 4$, $C_{\text{detect}} = 1$, the exact theoretical break-even reliability is **$p^* = 0.40$** (and $p^* = 0.50$ against $c_{\text{live}} = 3$): optimal routing **keeps using** stationary `T_noisy` ($p = 0.80 \implies \mathbb{E}[\text{cost}] = 2.00 < 4.00$ with fallback), while **abandoning** stale `T_cache_stale` ($p = 0.15 \implies \mathbb{E}[\text{cost}] = 5.25 > 4.00$ vs. $4.00$, or $4.40 > 3.00$ vs. `T_live`).
   - **Direct prediction on [direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29) `[derived]`:** Cumulative asymmetric trust $w = \frac{1+g}{1+g+p\cdot b}$ without reset reacts sluggishly after `g = 100` clean calls; adding a 1-strike authority cliff catches `100% → 15%` staleness immediately, but **risks false cliffs on stationary `80%` noise**, where optimal routing should retain `T_noisy` at `2.00 < 4.00` expected cost! Phase B benchmarks all five trackers (`global_trust_only`, `stationary_beta_ucb`, `sliding_window_ucb`, `asymmetric_cliff_trust`, and `contextual_beta_cusum`) **strictly without an oracle**.
5. **Open-world unseen entities require strict open-set abstention & data-vs.-operator privilege separation `[abstract, read, derived]`:**
   - Open-set recognition theory (Scheirer et al. 2013; Bendale & Boult 2016 OpenMax) shows that closed-set models suffer unbounded **open space risk** when silently snapping unknown objects onto nearest catalog embeddings. Whenever an external tool or frontier returns an unseen handle $u_{\text{new}} \notin \mathcal{V}_{\text{known}}$, the agent must allocate a typed transient `ungrounded` slate handle, abstain (`U`) on unprobed relations, enforce a **data-vs.-operator privilege firewall** (returned data handles can never execute as `op_id`s or overwrite `direct_env` records), and ground $u_{\text{new}}$ via frozen-core `A3` docking (`0.000` drift) only if persistent structural edges accumulate.

---

## 2. Locked-In Pre-Phase-B Design Decisions

### Decision 1 — Uniform Opaque Tool Interface, Pure-Environment Goals, Open-World Handles & Privilege Firewall
*(Extends [Phase A Decision 1](phase-a-precontract-design.md#decision-1--interface-modality-action-semantics--catalog-regime) and closes [Phase A checkpoint §4.1](phase-a-boundary-checkpoint.md#4-honest-scope-limits-carried-into-phase-b).)*

- **Zero documentation & zero role leakage:** Every tool $t \in \{0, \dots, K_{\text{tool}}-1\}$ enters the episode behind an identical opaque interface—with tool IDs **randomly permuted per seed** and **zero metadata hints** regarding arity, pure vs. stateful vs. cursor, algebraic vs. external KV lookup, specialist vs. general, noisy vs. stale, authoritative vs. slow-broken, or broken distractor:
  ```python
  call(op_id: int, args: tuple[DataHandle, ...]) -> ToolResult(
      status: Literal["OK", "ARITY_ERR", "DOMAIN_ERR", "MISSING_KEY", "BLOCKED"],
      values: frozenset[DataHandle], # typed data handles; empty on error/missing
      call_cost: float,              # observable execution cost (e.g., 1.0 vs 3.0-4.0; NOT a truth proxy)
      env_next_state: int | None,    # set only if environment movement occurred
  )
  ```
  - Environment actions (`env_move`, `env_inspect`, `env_submit/unlock`) and external tools share the exact same `Operator` dispatch seam (`phase_a_core.py` §1).
  - **`call_cost` is never treated as a reliability proxy:** `B3` / `B4` explicitly test that the agent relies on empirical equivalence + zero-oracle tie-breaking rather than assuming higher `call_cost` implies higher accuracy.
- **Pure environment/relational goal specifications (zero tool-ID leakage):**
  - No task goal in `B1–B4` ever names an opaque `op_id` or tool nesting order (never `reach(door_of(calc(kv_get(k0), a1)))`).
  - Every task specifies strictly `(start_env_state, seed_handles, env_goal_predicate)` — e.g., reaching a target environment room or passing an environment-verifiable acceptance check (`env_unlock(token) == OK` / `env_verify_target(x) == OK`) — so the planner must genuinely discover which tools to query, compose, and chain.
- **Open-world handles & data-vs.-operator privilege firewall (`direction §2.9`):**
  - Known catalog entities hold frozen `views3` codes $E_v \in \mathbb{R}^d$. Unseen external entities $u_{\text{new}} \notin \mathcal{V}_{\text{known}}$ receive typed transient slate handles `DataHandle(id=u_new, namespace="ext_data", grounded=False, volatile=True)` inside a bounded working-memory slate (`m_slate ≤ 32`, `0 B` persistent core growth).
  - **Strict open-set abstention:** Never snap `u_new` to $\arg\max_v \cos(\cdot, E_v)$; any unprobed neural query on an `ungrounded` handle returns `ABSTAIN (U)`. Persistent structural entities accumulating `≥ 2` relational anchor edges can dock on demand via Phase A3 frozen docking (`0.000` core drift, `0 B` replay); volatile KV handles are evicted at episode end.
  - **Privilege firewall invariant (`committed_env_immutable_by_tool` & `data_cannot_exec`):** Integer IDs inside `ToolResult.values` live in a strictly separated `DataHandle` namespace. Even when an adversarial/corrupted external DB record returns an integer numerically colliding with an `op_id` or a catalog entity ID from another namespace (`B4`), the runtime asserts that `DataHandle` values can **never** be dispatched as executable `op_id`s and unverified tool outputs can **never** overwrite committed `direct_env` records.

---

### Decision 2 — Active Undocumented Tool Discovery, Reset-Replay Statefulness, Three-Valued Masks & Shadow Compilation

Phase B extends `InteractiveRelationalAgent` (`experiments/phase_a_core.py`) into `ToolUsingRelationalAgent`:

```mermaid
flowchart LR
    Bank["Opaque Tool Bank + Env<br/>(permuted IDs, zero docs, env-only goals)"] --> Probe["Active Zero-Oracle Tool Prober<br/>1. Arity & 3-Valued Domain Mask (VALID / DOMAIN_ERR / UNPROBED)<br/>2. Reset-Replay Disambiguation (Pure vs. Latch/Cursor vs. Broken)<br/>3. Metamorphic & Cross-Tool MitmOE Equivalence (T_a == T_c o T_d)"]
    Probe --> Shadow["Continuous Shadow-Compilation Lifecycle (O(1) in M_ext)<br/>• Start all deterministic tools as external_query_op (0 cached volatile facts)<br/>• Shadow-fit Unary views3 / Basis-Curried Op(t,x) / BilinearPairNet<br/>• Compile to internal mental sim ONLY when mature p_preq & margin >= tau_cert"]
    Probe --> Trust["Oracle-Free Reliability & Lineage Attribution<br/>• Per-(tool, inferred_domain) Beta/SL + Page CUSUM<br/>• ATMS Slate Lineage + O(log L) Active Relational Bisection<br/>• Disputed-Slot Arbitration + Stakes-Weighted Spot-Checks"]
    Shadow --> Plan["PKS-Extended IDA*-TT + mac_selective Planner<br/>• Composite TT key: (env_state, tool_fsm_modes, bound_slate)<br/>• 3-valued affordance pruning + KnowVal(slot) sensing + replanning<br/>• Exact Bellman 1-shot fallback pricing"]
    Trust --> Plan
    Plan --> Slate["Bounded Working-Memory Slate (m <= 32)<br/>Typed DataHandles + ATMS lineage + privilege firewall"]
    Slate --> Bank
```

#### 2.1 Four-Stage Zero-Oracle Tool Discovery Protocol
1. **Arity & Three-Valued Applicability Mask $\Gamma_t$ (`~2–4` initial probes/tool + ongoing boundary probes):**
   - Probe `(t, (x,))` and `(t, (x, y))` on diverse catalog entities to infer legal arity (`ARITY_ERR` prunes invalid arity immediately).
   - Fit $\Gamma_t(\psi(x))$ over entity operator-response profiles $r \mapsto \|M_r E_x\|$ ([types from geometry v1](set-types-geometry-v1-results.md)) as a **three-valued gate (`VALID`, `DOMAIN_ERR`, `UNPROBED`)**:
     - Confirmed `DOMAIN_ERR` clusters are hard-pruned during planning (Khetarpal affordance speedup);
     - `VALID` clusters incur `0` mask penalty;
     - **`UNPROBED`** clusters are **never** hard-pruned (avoiding `types from geometry` Finding 4 spurious `UNSAT`); they carry a small epistemic caution penalty `+λ_unprobed` during exploitation and receive priority during active boundary probing!
2. **Reset-Replay Disambiguation: Pure vs. Stateful Latch / Cursor vs. Broken Stochastic (Resolving the Cursor vs. Noisy-TV Contradiction):**
   - Call `t(x)` twice consecutively with zero intervening calls:
     - **Case A (`k_out_immediate == 1`):** Deterministic under repetition. Run **differential canary checks**: hold canary $x_c$ with verified baseline $y_0 = t(x_c)$, call candidate mutator $t_m(\cdot)$, then re-call $t(x_c)$ twice. If output shifts reproducibly to $y_1 \ne y_0$ and stays deterministic at $y_1$, classify $(t_m, t)$ as a **coupled mode-stateful pair** and learn the small control FSM $\delta(q, t_m) \to q'$ (`|Q| ≤ 4`, Shahbaz & Groz 2009 / Rivest & Schapire 1993) over parametric entity operators.
     - **Case B (`k_out_immediate > 1`):** Do **not** park immediately as `broken_stochastic`!
       1. First check short self-periodicity (`2–4` repeats, e.g., toggle `a → b → a`);
       2. Next run a **reset/mutator replay check**: for each candidate tool $t_r$, invoke `t_r(f)` then read `seq_A = [t(), t()]`, invoke `t_r(f)` again and read `seq_B = [t(), t()]`. If `seq_A == seq_B` across `≥ 2` replay trials, classify `(t_r, t)` as a **deterministic stateful iterator/cursor pair** (e.g., `B4`'s `set_filter` + `cursor_next` advancing across `> 3` records!).
       3. Only if *neither* self-periodicity *nor* any candidate reset $t_r$ restores repeatable outputs across replay trials do we park $t$ as **`broken_stochastic`** (`U = 0`).
3. **Zero-Label Metamorphic Laws & Cross-Tool `MitmOE` Equivalence Discovery:**
   - Check single-tool/pair metamorphic invariants (Chen et al. 2018): idempotence ($t(t(x)) = t(x)$), inverse pairs ($t_b(t_a(x)) = x$), and commutativity ($t_b(t_a(x)) = t_a(t_b(x))$).
   - **Cross-tool `MitmOE` equivalence (extending `phase_a_core.py`'s leak-free `MitmOEVersionSpace` over `env_rels ∪ tools`):** Empirically detect both direct equivalences ($t_a \equiv_D t_b$) and composite equivalences ($t_{\text{fast}} \equiv_D t_2 \circ t_1$) across `≥ 3` shared valid probes on domain $D$. This yields:
     1. an **oracle-free cross-check channel** without pre-tagged clone tools;
     2. **automatic multi-step fallback synthesis** ($t_2 \circ t_1$) when $t_{\text{fast}}$ goes stale or hits a domain restriction (previewing [direction §2.6](personal-small-intelligence-direction.md#26-practice-as-learning-the-generative-pattern-of-valid-variations)).
4. **Continuous Shadow-Compilation Lifecycle & Basis-Curried vs. `BilinearPairNet` Binary Heads:**
   - **No brittle binary "algebraic vs. KV" cutoff:** Every deterministic tool starts safely as an **`external_query_op`** (executes via PKS sensing; `0` volatile facts cached in core weights).
   - As probes and task calls arrive, lightweight shadow models score each call **prequentially before updating**:
     - *Unary tools:* `MitmOEVersionSpace` + `OnlineViews3Core` (`periodic_micro_refit`, `32–64` probes at $N = 256$, `120` burst steps, batch `64`, `~0.3 s` CPU).
     - *Binary / 2-arg tools ($N = 256$):* Pilot explicitly compares two role-separated heads across matched probe budgets $M_{\text{pair}} \in \{128, 256, 512, 1{,}024\}$ (`0.2%–1.6%` of $N^2 = 65{,}536$) on both a **basis-aligned** binary tool and a **basis-orthogonal non-abelian $D_{128}$** tool:
       1. **Basis-Curried Binary Head ([continuous, hybrid, and functional entities §2.1](continuous-hybrid-and-functional-entities-notes.md#a-entities-as-curried-state-transforming-operators-opa-and-opa-u-derived-hypothesis)):**
          $$Op(t, x) = \sum_{h=1}^{H} \bigl(\alpha_{f,h}(e_t, E_x)\, B_h + \alpha_{b,h}(e_t, E_x)\, B_h^\top\bigr)$$
          (`~25–45 KB`, `~8–14×` fewer params than `BilinearPairNet`; tests whether currying over frozen `views3` basis banks slashes sample complexity when geometry is shared);
       2. **Standalone Ordered `BilinearPairNet` (Track 2b **[read]**):** $[E_x, E_y, U(E_x) \odot V(E_y)]$ (`~0.35 MB` at $d = 64, d_h = 128$, `600` AdamW steps, batch `128`, `~1.5 s` CPU/fit; handles arbitrary basis-orthogonal non-abelian operations cleanly).
   - **Maturity-gated compilation:** A shadow model promotes to **`compiled_op`** (zero-call internal mental simulator inside `IDA*-TT`) **iff** it achieves mature prequential accuracy (`p_preq ≥ 0.95` over `≥ 16` held-out calls) AND certified margin (`v3_margin_pos ≥ τ_cert`). Volatile KV stores (`B2`), record DBs (`B4`), and unrepresentable random-lookup negative controls (`B1`) naturally never cross this bar and remain `external_query_op` forever—directly embodying [direction §1.2](personal-small-intelligence-direction.md#12-intelligence-vs-knowledge).

---

### Decision 3 — External Offloading, Knowledge-Level Sensing (`PKS`) & Composite `IDA*-TT` Transposition Keys

1. **Knowledge-level sensing plans (`PKS` / `XII` + `FF-Replan`):**
   - Any tool currently in `external_query_op` status exposes a knowledge-level schema `pre: KnowVal(key) ∧ (Γ_t(key) ≠ DOMAIN_ERR) → eff: KnowVal(val_slot)` priced by the exact Bellman fallback cost below.
   - During pre-execution planning, unknown return values are represented by symbolic slot markers `KNOWN(slot_i)` (preventing branching over $N$ possible unknown KV returns). `IDA*-TT` plans to the first required sensing call, executes it, binds the returned `DataHandle` into the bounded working-memory slate (`volatile = True`, `provenance = lineage`), and replans downstream calculator/environment steps.
2. **Composite `IDA*-TT` Transposition Key (fixing the self-loop pruning bug):**
   - Because pure, sensing, and stateful tool calls return `env_next_state = None` while changing tool control modes or working-memory bindings, `IDA*-TT`'s transposition table is keyed strictly on:
     $$\text{TT\_key} = \bigl(\text{env\_state},\; \text{tool\_fsm\_modes},\; \text{canonical\_bound\_slate\_tuple}\bigr)$$
     preventing unsound self-loop pruning of post-tool states while preserving transposition collapse across commuting tool orders.
3. **Volatile mutation recovery & flat $O(1)$ scaling proof:**
   - Volatile slate bindings are never persisted across episodes (`0 B` core growth across `64×` $M_{\text{ext}} \in \{256, 1{,}024, 4{,}096, 16{,}384\}$).
   - On a mid-episode external KV mutation, downstream failure triggers `bump-and-replan` invalidation of the volatile slate entry and re-querying (or rerouting around a stale cache via Decision 4) with `0` weight updates.

---

### Decision 4 — Oracle-Free Domain-Conditioned Reliability, Exact Bellman Pricing, Active Lineage Bisection & Stakes-Weighted Spot-Checking
*(Implements [direction §2.9](personal-small-intelligence-direction.md#29-provenance-source-trust-and-conflict-resolution) and benchmarks [direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29) against bandit/change-point literature.)*

1. **Exact Bellman 1-Shot Fallback Pricing (Theoretical Break-Even Derivation `[derived]`):**
   - For domain $d$ (inferred strictly from observable attributes / response-profile clusters via minimal 1-literal pivot inference—zero oracle `domain_id`), trying tool $t$ once and falling back to best alternative $t_{\text{fb}}$ upon detected failure has exact expected cost:
     $$\mathbb{E}[\text{cost}(t, d)] = c_t + \bigl(1 - \hat{p}_{t,d}\bigr)\bigl(C_{\text{detect}} + V_{\text{fallback}}(d)\bigr).$$
   - With $c_{\text{fast}} = 1$, $V_{\text{fallback}} = c_{\text{safe}} = 4$, $C_{\text{detect}} = 1$, exact break-even is $p^* = 0.40$ (and $p^* = 0.50$ against $c_{\text{live}} = 3$): stationary `T_noisy` ($p = 0.80$) yields $\mathbb{E}[\text{cost}] = 2.00 < 4.00$ (retained with fallback), whereas stale `T_cache_stale` ($p = 0.15$) yields $\mathbb{E}[\text{cost}] = 5.25 > 4.00$ (abandoned cleanly).
2. **ATMS Minimal Lineage Supports & $O(\log L)$ Active Relational Bisection (Fixing Multi-Tool Credit Assignment):**
   - Every working-memory slate entry carries its bounded ATMS-style lineage list `lineage = [(step_k, tool_id, inferred_domain, args, out_val), ...]` ($L \le 6$).
   - When a multi-step workflow fails downstream (`BLOCKED` / goal mismatch):
     - **Single unverified suspect:** Attribute `r = 0` immediately to that `(tool_id, domain)`.
     - **$\ge 2$ unverified tools in lineage:** Do **not** blame only the last tool or apply guilt-by-association to all tools! Run **Active Relational Bisection** (`⌈log₂ L⌉` calls) starting at the midpoint binding $v_m$ (verifying via discovered inverse $t_m^{-1}(v_m) \stackrel{?}{=} v_{m-1}$ or an empirically equivalent alternate path/tool $t_{\text{alt}}$ / $t_c \circ t_d$). This isolates the exact stale/noisy `(tool_id, domain)`, spares clean tools from false CUSUM/cliff strikes, and replans **only the broken suffix** from the last verified prefix value!
3. **Zero-Oracle Disputed-Slot Arbitration & Stakes-Weighted Spot-Checks (Fixing Authority-Role Leakage):**
   - **Stakes-weighted Signal 3:** Rather than blind periodic polling, trigger a cross-check against an empirically equivalent tool (or `MitmOE` composite $t_c \circ t_d$) when estimated drift hazard $\times$ downstream failure cost exceeds check cost: $\hat{\lambda}_{\text{drift}}\,\Delta n \cdot C_{\text{fail}} > c_{\text{check}}$ (subject to a hard cap `≤ 10%` on stationary clean worlds). When downstream verification is cheap and reversible ($C_{\text{fail}} \approx 1$), optimal spot-check overhead drops to **`0%`** (letting Signal 2 verify for free!); spot-checks focus specifically on silent-corruption / high-penalty steps ($C_{\text{fail}} \gg c_{\text{check}}$).
   - **Zero-oracle tie-breaking on mismatch (`disputed`):** When equivalent tools disagree ($T_a(x) = y_1 \ne y_2 = T_b(x)$), **never** trust the higher-`call_cost` tool automatically. Mark the binding **`disputed({y_1, y_2})`** and arbitrate via Signal 1 metamorphic check, a third independent equivalent path, or a 1-step downstream execution probe before feeding `r = 0` into CUSUM for the refuted tool.
4. **Mandatory 5-Way Reliability Tracker Benchmark:**
   - **`global_trust_only`** (fails domain-limited specialist pair);
   - **`stationary_beta_ucb`** (sluggish after `T_shift` abrupt staleness);
   - **`sliding_window_ucb`** (Garivier & Moulines 2011);
   - **`asymmetric_cliff_trust`** ([direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29): $w = \frac{1+g}{1+g+3b}$ + 1-strike authority cliff — tested explicitly on whether it over-penalizes stationary `80%` `T_noisy` below the `p^* = 0.40` break-even);
   - **`contextual_beta_cusum`** (Proposed primary arm: per-`(tool, domain)` Beta/Subjective-Logic + Page/Liu-Lee-Shroff CUSUM reset + exact Bellman fallback routing).

---

## 3. Minimal Phase B Benchmark Suite & Staged Confirmation Plan

Following Phase A's validated contract methodology ([phase-a-boundary-checkpoint.md](phase-a-boundary-checkpoint.md)):
- **Seed policy (harmonized with [Phase A checkpoint §5](phase-a-boundary-checkpoint.md#5-seed-ledger--reproducibility)):**
  - **Dev pilot:** `seed = 520` (reused strictly for development/calibration; never counted as confirmation evidence), running one shared `ToolUsingRelationalAgent` across `B1–B4` in `≤ 10 min` CPU.
  - **Fresh unused confirmation seeds:** **`596–605`** (strictly disjoint from all historical and Phase A runs), split into two focused 5-seed contracts with **independent per-world verdicts** and `>=` per-seed bars where `1.000 == 1.000` ceiling ties occur (paired with strict margin thresholds on 5-seed means, carrying forward the `F-A3.4` lesson **[read]**):
    - **Contract Phase B.1 (`seeds 596–600`):** `B1 UndocToolBank` + `B2 VolatileOffload`.
    - **Contract Phase B.2 (`seeds 601–605`):** `B3 TrustDriftTools` + `B4 SandboxToolChain`.

| World | Scale ($N, K_{\text{tool}}, M_{\text{ext}}$) | Hidden Structure & Env-Only Tasks (Zero Docs, Permuted Tool IDs) | Mandatory Cheaper Baselines | Negative Controls |
|---|---|---|---|---|
| **B1 `UndocToolBank`** | $N = 256$, $K_{\text{tool}} = 10$ opaque tools + env | Unary pure algebra (idempotent clamp, inverse pair, type-restricted domain tool), 2-arg **basis-aligned** + **basis-orthogonal non-abelian $D_{128}$** calculators (comparing `BasisCurried` vs. `BilinearPairNet` across $M_{\text{pair}} \in \{128, 256, 512, 1024\}$), 2-mode stateful latch + apply pair, broken stochastic distractor. Pure env-verifiable composition goals. | `random_tool_probe`, `tabular_memorize_tool`, `untyped_tool_planner` (3-valued mask ablation), `hard_mask_cold_start` (Finding-4 ablation), `stateless_tool_model`, `tabular_mealy_flat`, `sym_sum_tool_arg`, `doc_oracle_upper` | (1) **Broken stochastic tool** (`≤ 5%` probe waste, `0` false stateful promotions); (2) **Unrepresentable random-lookup tool** (stays `external_query_op` forever under shadow compilation; `0` hallucinated extrapolations) |
| **B2 `VolatileOffload`** | $N_{\text{core}} = 256$, $M_{\text{ext}} \in \{256, 1024, 4096, 16384\}$ (`64×` scale) | Volatile external KV stores regenerated per episode + mid-episode mutation + 2-hop indirection + calculator + env actions; `20%` open-world unseen `DataHandle`s returned by KV. Pure env-verifiable goals. Proves internal impossibility & strictly flat `0 B` persistent core growth across `64×` $M_{\text{ext}}$. | `internal_memory_only` (`≈ 0%` solve), `memorize_into_store` ($\Theta(M_{\text{ext}})$ bytes + fails mid-episode mutation), `blind_planner_no_know_goal`, `env_only_tt_key` (TT self-loop ablation), `closed_set_nearest_snap` (open-space risk), `doc_oracle_upper` | **Missing-key / unsolvable queries** (`100%` clean `UNSAT/abstain`, `0` hallucinated nearest-entity snaps) |
| **B3 `TrustDriftTools`** | $N = 256$, $K_{\text{tool}} = 7$ overlapping tools (`call_cost` `1.0–4.0`, incl. slow decoy) | Domain-limited specialist pair (`T_fast_A` on $D_0$, `T_fast_B` on $D_1$, `T_slow_safe` everywhere), composite `MitmOE` fallback pair (`T_fast_comp ≡ T_2 ∘ T_1`), stationary `80%` noisy tool (`T_noisy`, theoretically retained at `p = 0.80 > p* = 0.40`), `T_cache_stale` (`100% → 15%` abrupt shift at $T_{\text{shift}}$ incl. high-$C_{\text{fail}}$ silent-staleness variant) vs. `T_live`, plus a `cost = 4.0` slow-broken decoy (verifying zero cost-as-authority leak). | `global_trust_only`, `stationary_beta_ucb`, `sliding_window_ucb` (Garivier-Moulines), `asymmetric_cliff_trust` (§8.1 candidate), `blind_periodic_spotcheck` (ablation vs. stakes-weighted), `always_slow_safe`, `oracle_router_upper` | **Stationary clean-tools control** (no shift occurs; verifies low false-alarm rate, `0%` spot-checks on cheap reversible steps, and `≤ 10%` overhead on high-stakes steps) |
| **B4 `SandboxToolChain`** | Deterministic pure-Python local software toolbench (`N_rec = 256–4,096`, `K_tool = 8`) | Realistic undocumented local utilities: indexed record DB lookup/filter, arithmetic/canonicalizer/encode-decode inverse pair, **stateful filter cursor** (`set_filter` + `cursor_next` advancing `> 3` records — directly testing reset-replay disambiguation!), domain-restricted fast endpoint, and mid-run stale cache + **adversarial colliding-ID payload** (privilege firewall). End-to-end `3–5`-step workflows exercising ATMS lineage bisection (`⌈log₂ L⌉` localization). | `random_probe_replan`, `memorize_records_only`, `stateless_global_trust`, `blame_all_lineage` & `blame_last_only` (credit-assignment ablations vs. bisection), `doc_oracle_planner` | (1) **Out-of-domain / impossible workflows** (`0` hallucinated chains; clean `UNSAT/abstain`); (2) **Privilege firewall test** (`0` data-as-op dispatches, `0` overwrites of `direct_env` records) |

---

## 4. Complexity Orders, Full Separated Memory Accounting & Computation Reporting Targets

Per [computation reporting](computation-reporting.md), every memory category (persistent neural parameters, persistent tool/reliability metadata, bounded episodic replay, transient working-memory slate, transient update workspace, and **external world storage**) is accounted for **separately** with explicit units, dtype, and exact training/probe schedules; deterministic scientific JSON stays strictly separate from nondeterministic runtime JSON:

| Component | Category | Size (`dtype`) | Scaling in $M_{\text{ext}}$ | Declared Schedule & Time Order |
|---|---|---|---|---|
| **Frozen / Online `views3` core** | Persistent learned params | `~1.1 MB` ($N = 256, d = 64$, `float32`) | **$O(1)$ (strictly flat)** | Unary burst: `32–64` probes, `120` AdamW steps, batch `64` (`~0.3 s` CPU); Hop: $O(K d^2 + K N d)$ |
| **Basis-Curried Binary Head $Op(t, x)$** | Persistent learned params (candidate) | `~35 KB` ($d = 64, H = 32$, `float32`) | **$O(1)$ (strictly flat)** | $M_{\text{pair}} \in \{128, 256, 512, 1024\}$, `400` AdamW steps, batch `128` (`~0.6 s` CPU/fit); Call: $O(H d^2 + N d)$ |
| **Track 2b `BilinearPairNet` (2-arg)** | Persistent learned params (fallback/orthogonal) | `~0.35 MB` ($d = 64, d_h = 128$, `float32`) | **$O(1)$ (strictly flat)** | $M_{\text{pair}} \in \{128, 256, 512, 1024\}$, `600` AdamW steps, batch `128` (`~1.5 s` CPU/fit); Call: $O(d_h^2 + N d)$ |
| **3-Valued Masks $\Gamma_t$ + Control FSMs** | Persistent tool specs | `≤ 4 KB` ($K_{\text{tool}} \le 12, |Q| \le 4$, `float32`) | **$O(1)$ (strictly flat)** | Mask check: $O(R)$ (`< 0.01 ms`) |
| **Contextual Reliability & CUSUM Profiles** | Persistent learned state | `48 B` per `(tool, domain)` (`~1–2 KB`, `float64`) | **$O(1)$ (strictly flat)** | Bellman route + CUSUM update: $O(K_{\text{tool}})$ (`< 0.01 ms`) |
| **Unified `EpisodicTransitionStore`** | **Retained raw-sample replay** (capped) | `8.0 KB` (`cap = 256` $\times 32\text{ B}$; volatile KV excluded) | **$O(1)$ (strictly flat)** | $O(1)$ hash read/write |
| **Working-Memory Slate (`m_slate ≤ 32`)** | **Transient episode workspace** (`0 B` persistent) | `≤ 16 KB` (`DataHandle`s, volatile bindings, ATMS lineages) | **$O(1)$ (cleared per episode)** | Bisection: $O(\log L)$ probes ($L \le 6$); lookup $O(m_{\text{slate}})$ |
| **AdamW Update Moments `(m, v)`** | **Transient peak update workspace** | `2 × updated_params` (`~2.9 MB` peak; **`0 B` retained**) | **$O(1)$** | Allocated only during shadow-compile bursts |
| **External Volatile KV Store / Sandbox DB** | **External world storage (not in agent)** | `16 KB` ($256$) $\to$ `1.05 MB+` ($16{,}384$) | $\Theta(M_{\text{ext}})$ *(external)* | Agent pays $O(1)$ per tool call; **`0 B` agent growth** |

**Measured computation targets (`torch.set_num_threads(1)`, single-thread pinned BLAS/PyTorch CPU, zero GPU, `bit_exact = True`):**
- Unified single-seed pilot (`seed = 520`, `B1–B4`): **`≤ 10 min` CPU**.
- Contract Phase B.1 (`seeds 596–600`, `B1 + B2` across `64×` $M_{\text{ext}}$ scaling): **`≤ 20–30 min` CPU**.
- Contract Phase B.2 (`seeds 601–605`, `B3 + B4`): **`≤ 20–30 min` CPU**.
- All runs report a **quality × tool-calls × CPU-seconds × persistent-agent-bytes** Pareto frontier, explicitly separating discovery/shadow-compilation cost from deployment solving cost (`total_cost(Q) = discovery + Q * solve`).

---

## 5. Forward-Compatibility Seams for Phases C–E

1. **ATMS Lineage + `disputed` Arbitration + Privilege Firewall $\to$ Phase C Multi-Source Trust (`§2.9`, `§8.1`):**
   Working-memory bindings already store ATMS minimal lineage supports `[(tool_id, domain_pred, epoch)]`, emit Belnap `disputed({y_1, y_2})` states on tool conflict, and enforce the `DataHandle` vs. `op_id` / `direct_env` privilege firewall. Phase C layers external testimony, Sybil origin-set deduplication, and user-oracle arbitration directly onto this exact schema.
2. **Stakes-Weighted Epistemic Routing $\to$ Phase C Ask-vs.-Probe (`§2.3`):**
   Phase B already prices `probe_tool`, `bisect_lineage`, and `spot_check_equivalent_tool` against expected failure cost (`λ_drift Δn C_fail > c_check`). Phase C inserts `ask_user(structured_query)` with explicit `question_cost` into the same decision rule.
3. **Portable Declarative `ToolSpec` + Shadow-Compilation Thresholds $\to$ Phase D Consolidation & Core Upgradability (`§2.4`, `§2.7`):**
   Discovered tool interfaces `(tool_id, arity, compilation_state, 3-valued mask, metamorphic/MitmOE laws, control_fsm, reliability_profile)` are stored as compact core-agnostic records separate from rebuildable `views3` / `BasisCurried` / `BilinearPairNet` caches.
4. **Basis-Curried Gated Operator $Op(t, x)$ $\to$ Phase E Functional Physical Entities (`§2.8`):**
   Evaluating `BasisCurried` vs. `BilinearPairNet` in `B1` directly tests §2.8's $O(d)$-per-entity currying hypothesis two phases early, preparing the exact parameterization for physical pushers, alignment jigs, and coordinate frames.

---

## 6. Pre-Registered Failure Modes, Anti-Confound Checklist & Risk Controls

1. **Stateful iterator/cursor falsely parked as `broken_stochastic` (`B1`, `B4`):**
   *Control:* Never park on `k_out_immediate >= 3` alone; run self-periodicity + **reset/mutator replay checks** (`seq_A == seq_B` across `≥ 2` trials) first, verifying `B4`'s `set_filter + cursor_next` (`> 3` records) is classified as deterministic stateful while true stochastic distractors park at `≤ 5%` probe waste.
2. **Authority-role leak via `call_cost` or pre-paired clone tools (`B3`, `B4`):**
   *Control:* Discover equivalence classes empirically (`T_a ≡ T_b` and `MitmOE` `T_fast ≡ T_2 ∘ T_1`), include a `cost = 4.0` slow-broken decoy in `B3`, and resolve spot-check disagreements via **`disputed` zero-oracle arbitration** rather than assuming higher cost = ground truth.
3. **Multi-tool lineage misattribution causing false CUSUM/cliff strikes (`B2`, `B4`):**
   *Control:* Maintain ATMS minimal lineage supports on every slate entry and run **$O(\log L)$ Active Relational Bisection** whenever `≥ 2` unverified tools sit in a failed chain, explicitly ablated against `blame_last_only` and `blame_all_lineage`.
4. **Premature `external_query_op` lock on under-sampled binary algebraic tools (`B1`):**
   *Control:* Continuous **shadow-compilation lifecycle** (all deterministic tools start callable as `external_query_op`; promote to `compiled_op` only on mature `p_preq ≥ 0.95` & certified margin) with explicitly declared $M_{\text{pair}} \in \{128, 256, 512, 1024\}$ budgets.
5. **Goal-specification leakage & `IDA*-TT` self-loop pruning (`B1–B4`):**
   *Control:* Specify all task goals strictly as pure environment/relational predicates (zero opaque `op_id`s in goals) and key `IDA*-TT` transposition tables on **`(env_state, tool_fsm_modes, canonical_bound_slate_tuple)`** (explicitly ablated against `env_only_tt_key`).
6. **Applicability mask cold-start spurious `UNSAT` (`types from geometry` Finding 4, `B1`, `B4`):**
   *Control:* Three-valued mask (`VALID`, `DOMAIN_ERR`, `UNPROBED`), pruning only confirmed `DOMAIN_ERR` clusters while pricing `UNPROBED` with bounded epistemic caution (explicitly ablated against `hard_mask_cold_start`).
7. **Stationary `80%` noise vs. abrupt `100% → 15%` staleness & silent-staleness lock-in (`B3`):**
   *Control:* Exact Bellman 1-shot fallback pricing ($p^* = 0.40$ vs. `c_safe = 4`; $p^* = 0.50$ vs. `c_live = 3`) + stakes-weighted spot-checks (`0%` overhead on cheap reversible steps, `≤ 10%` cap on high-stakes clean controls), benchmarking `contextual_beta_cusum` against `asymmetric_cliff_trust`, `sliding_window_ucb`, `stationary_beta_ucb`, and `global_trust_only`.
8. **Hidden KV caching, open-world snapping, & data-as-operator injection (`B2`, `B4`):**
   *Control:* Assert `persistent_bytes(M=16384) == persistent_bytes(M=256)` (`0 B` delta), enforce strict `ABSTAIN (U)` on ungrounded `DataHandle`s (`0` nearest-entity snaps), and assert `0` data-as-op dispatches and `0` overwrites of `direct_env` records under `B4`'s colliding-ID adversarial payload.
