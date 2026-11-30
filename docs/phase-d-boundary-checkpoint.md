# Phase D Two-Gate Consolidation, Variation-Aware Skill Compilation, Bounded Personal Growth & Upgradable Core Portability Boundary Checkpoint

2026-11-30. Closes the **Phase D (Gate 1 Utility-Gated Skill Compilation with Minton Anti-Blowup, Practice as Generative Pattern of Valid Variations `(C, G, boundary)` with `cf`-Tagged Counterfactual Isolation, Gate 2 Deliberate Memorization with Provenance Hygiene / Selective Revision / Flat `4×` Growth / Two-User Personalization Divergence, and Genuinely Incompatible `Core v1 (d=48, K=3) → Core v2 (d=64, K=4)` Zero-Loss Portability + Habit-Suspension Quirk Shedding + `BeliefSetDiff`)** synthetic unit-verification line, spanning the primary-source literature review ([prior work §Phase D](prior-work.md#phase-d-two-gate-consolidation-variation-aware-skill-compilation-bounded-personal-growth--upgradable-core-portability-2026-11-30)), pre-contract design ([phase-d-precontract-design.md](phase-d-precontract-design.md)), unit tests ([test_phase_d_core.py](../tests/test_phase_d_core.py)), unified CPU dev pilot ([phase-d-pilot.md](phase-d-pilot.md), `seed = 520`), both 5-seed fresh confirmation contracts ([phase-d1-contract.md](phase-d1-contract.md), seeds `626–630`; [phase-d2-contract.md](phase-d2-contract.md), seeds `631–635`), and the targeted 5-seed fresh follow-up ([phase-d-followup-contract.md](phase-d-followup-contract.md), seeds `636–640`).

**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** All Phase D results are **controlled synthetic mechanistic unit verifications** over discrete relational worlds (`views3` + `IDA*-TT` + `ThreeValuedMask` + `ProvenanceBeliefLedger`), not claims of real-world generalization. Real-world developmental grounding follows `Phase D → Phase E` in `Phase F`.

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[hypothesis]**.  
All confirmation and follow-up claims below come from **15 fresh, strictly disjoint seeds (`626–640`)** with zero overlap with dev pilot (`520`), post-`v6` (`546–580`), Phase A (`581–595`), Phase B (`596–610`), or Phase C (`611–625`), single-thread pinned BLAS/PyTorch CPU execution, verified **`bit_exact = True`**, and canonical byte-for-byte SHA-256 readback verification across every report.

---

## 1. Verified Two-Gate Consolidation & Portability Architecture (`TwoGatePersonalAgent`)

Built directly on frozen `views3` (`PA.OnlineViews3Core`), `PB.ThreeValuedMask`, and `PC` (`BoundedBOCPDTracker`, `SourceDependenceTracker`, `ProvenanceBeliefLedger`, `UserPreferencePosterior`) inside [phase_d_core.py](../experiments/phase_d_core.py) **[read, derived]**:

| Subsystem | Role in Phase D | Storage / Footprint | Fresh-Seed Status (`626–640`) |
|---|---|---|---|
| **Gate 1 Utility-Gated Skill Compiler (`D1`)** | Recurrence (`>= 3`), length (`>= 2`), empirical net-utility admission, goal-signature indexing (zero Minton branching blowup), `max_skills = 16` eviction, transient session flushing, & rebuildable `CoreCompiledSkillCache` | `552 B` portable specs (`3` skills; `≤ 10.4 KB` at cap); `0 B` persistent on one-off noise; rebuildable `16 KB`/skill cache | **`CONFIRMED` (`3/3 + DET1`)** on `626–630` (**`22.71×` recurring speedup**, **`1.000×` unrelated blowup** vs. `9.62×` naive & `4.96×` freq-only, **`0` one-off promotions**, **`1.000` native `views3` fast-path acc** `5/5`) |
| **Generative Variation Engine & `cf` Sandbox (`D2`)** | Compact declarative specs `(C, G, boundary)` with `compact_minimal_basis` + cross-type near-boundary negative probing + bidirectional Meet-in-the-Middle rewrite verification + `cf`-tagged internal `views3` verification (`committed_has_no_cf`) | **`2,752 B`** ($O(|C| + |\mathcal{G}|)$ vs. `10,112 B` explicit lookup table = **`0.272×`**) | **All agent metrics `1.000 / 0.000` on `5/5`** (`636–640`: **`1.000` single & unseen compositional multi-block**, **`1.000` `bnd_acc`**, **`0.000` `FAR`**, **`1.000` `AUROC`**, **`0` unsafe fails**, `committed_has_no_cf = True`; `F-D2.2` tripped solely on `naive` baseline tie-breaking `unsafe = 0` on `s636` while still failing `FAR = 0.500` `5/5`) |
| **Gate 2 Deliberate Store & Bounded Growth (`D3`)** | Tier `3 > 2 > 1 > 0` privilege firewall, `top_k = 4` separable provenance grounds, $O(|\text{claims}(s)|)$ selective revision, flushed transient working memory, and bounded personal delta over frozen `views3` core | **`3,400 B`** flat across `1× → 2× → 4×` transient scaling (`1.000×` ratio); **`1,184 B` (`0.139%` of core)** user divergence delta | **`CONFIRMED` (`3/3 + DET2`)** on `631–635` (**`1.000` Gate 2 retention** at `1×` & `4×` vs. `0.042` SGD & `0.000` FIFO, **`0` injection breaches**, **`0.000` sole poison / `1.000` corroborated**, **`1.000×` scaling** vs. `2.622×` raw log, **`1.000` two-user divergence** `5/5`) |
| **`PortablePersonalState` & `Core v1 → v2` Upgrade (`D4`)** | Tensor-free canonical JSON bundle separating portable personal source from rebuildable core cache; incompatible `Core v1 (d=48, K=3)` $\to$ `Core v2 (d=64, K=4)` zero-loss mount, native recompilation, habit-suspension quirk audit & `BeliefSetDiff` | **`~9.0 KB`** tensor-free `PortablePersonalState` (`382 KB v1 → 854 KB v2`, `48 != 64`) | **`CONFIRMED` (`3/3 + DET_F`)** on `636–640` (**`1.000` Gate 2 / `0` `BeliefSetDiff` lost / `0.0000` trust $\Delta$ / `1.000` Sybil**, **`0.139×` recompilation interactions**, **`2/2` quirks shed** cutting cost `2.67 → 2.00` `5/5`, **`1.000` native fast-path acc** vs. `0.687` `v1`, **`1.000` blocked-shortcut fallback** vs. `0.000` cold start `5/5`) |

---

## 2. Phase D Experiment & Contract Ledger (`[read]`)

| Study | Fresh seeds | Compute (CPU, 1-thread BLAS/worker) | Verdict | Verified Findings |
|---|---:|---|---|---|
| [Unified Pilot](phase-d-pilot.md) | `520` (dev) | `33.32 s` wall / `33.25 s` CPU (`364.05 MiB`) | Dev baseline (`bit_exact = True`) | Validated all 4 worlds (`D1–D4`) with zero stub baselines, real Minton accounting, minimal generator compression, `E_nl` unit-sphere margin calibration (`0.05`), and byte-exact SHA-256 readback. |
| [Contract Phase D.1](phase-d1-contract.md) | `626–630` | `34.49 s` wall / `97.44 s` worker CPU (`347.19 MiB`) | **`D1 CONFIRMED` (`3/3`)**, **`D2 REJECTED` (`2/3`)**, `DET1 PASS` | **`D1`:** `22.71×` speedup, `1.000×` unrelated blowup vs. `9.62×` naive & `4.96×` freq-only, `0` one-offs, `552 B`, `1.000` fast-path (`5/5`). **`D2`:** `1.000` single & multi-block, `0.000` FAR, `1.000` AUROC, `0` unsafe fails, `2,752 B` vs. `10,112 B` (`5/5`); isolated `s629` `0.9333` `bnd_acc` (`4` conservative rejects from unidirectional BFS `max_states = 192` on 4-rewrite `(AB, CD) → (A2, B, C, D)`). |
| [Contract Phase D.2](phase-d2-contract.md) | `631–635` | `44.93 s` wall / `128.44 s` worker CPU (`346.87 MiB`) | **`D3 CONFIRMED` (`3/3`)**, **`D4 REJECTED` (`2/3`)**, `DET2 PASS` | **`D3`:** `1.000` Gate 2 retention (`1×` & `4×`) vs. `0.042` SGD & `0.000` FIFO, `0` breaches, `0.000` poison / `1.000` corroborated, `1.000×` vs. `2.622×` byte scaling, `1.000` two-user divergence in `0.139%` core (`5/5`). **`D4`:** `1.000` zero-loss transfer (`48 → 64`), `0.139×` recomp, `2/2` quirks shed (`2.00 vs 2.67`), `1.000` fast-path & `1.000` fallback (`5/5`); tripped solely on strict `>` vs. `>=` at `1.000 == 1.000` ceiling tie on `4/5` seeds (`s633`: `1.000 vs 0.333`). |
| [Targeted Follow-Up (`F-D2/F-D4`)](phase-d-followup-contract.md) | `636–640` | `47.83 s` wall / `132.70 s` worker CPU (`346.33 MiB`) | **`D4 CONFIRMED` (`3/3`)**, **`D2 REJECTED` (`2/3`, agent `1.000` `5/5`)**, `DET_F PASS` | **`D4`:** `3/3` PASS `5/5` (`1.000` Gate 2/trust/Sybil, `0.139×` recomp, `2/2` quirks shed `2.00 vs 2.67`, `1.000` fast-path vs. `0.687` `v1`, `1.000` fallback vs. `0.000` cold start). **`D2`:** bidirectional MitM closed `s629` completely — `variation_generator_skill` achieved **`1.000` single, `1.000` multi, `1.000` `bnd_acc`, `0.000` `FAR`, `1.000` `AUROC`, `0` unsafe fails (`5/5`)**, with `F-D2.2` tripped solely by `naive` baseline random-ID BFS tie-break (`0` unsafe on `s636`, still `0.500` FAR `5/5`). |

---

## 3. Retired / Rejected Patterns from Phase D (Do Not Carry Forward)

1. **Unindexed global macro compilation (`naive_compile_all_macros` & `frequency_only_no_utility_gate`):** Triggers massive real Minton branching blowups (`9.62×` and `4.96×` on unrelated tasks) and promotes one-off noise. Gate 1 must enforce recurrence, length $\ge 2$, positive empirical net utility, goal-signature indexing, and transient candidate flushing between sessions.
2. **Raw `(start, goal) -> plan` episodic caching (`unbounded_episodic_cache`) & raw experience logs (`unbounded_raw_experience_log`):** Fail to generalize across unseen entity starts (`1.00×` speedup) and grow linearly (`2.62×` on `4×` scaling, `10.9×` skill-bank bloat).
3. **Unverified single-context substitutions & explicit variant lookup tables:** Single-context substitution falls straight into type-conditional spurious-equivalence traps (`0.500` FAR, `8–27` unsafe external failures); explicit fallback lookup tables bloat `3.67×` in bytes (`10,112 B` vs. `2,752 B`) and score `0.000` on unseen compositional multi-blocks. Always store minimal verified rewrite bases `(C, G, boundary)` with cross-type negative checks and bidirectional MitM + `"cf"`-tagged verification.
4. **Unprotected weight-only continual learning & FIFO caches for Gate 2 facts:** Online SGD fine-tuning suffers catastrophic forgetting (`0.042` retention) and cannot selectively retract a discredited source; unprotected FIFO caches evict early user teachings (`0.000` retention) and fail indirect injection firewalls.
5. **Weight-only transfer or blind trace replay across core upgrades:** Weight-only transfer is architecturally impossible across dimension/geometry upgrades (`d = 48 != 64`), losing `100%` of Gate 2 and trust state; blind trace replay inherits `Core v1`'s suboptimal workaround quirks (`2.67` vs. `2.00`). Always separate tensor-free `PortablePersonalState` from rebuildable `CoreCompiledSkillCache` and run habit-suspension auditing + `BeliefSetDiff`.

---

## 4. Honest Scope Limits & Handoff to Phase E → Phase F

1. **Discrete synthetic algebraic substrate:** Phase D validated Two-Gate Consolidation, generative variations, bounded growth, and cross-core upgrade portability on discrete finite relational worlds (`N = 256`, algebraic XOR/shift operators, cleanly typed entity clusters).
2. **Next phase — Phase E (`Continuous/Hybrid Relations & Functional Entities`, [direction §5 Phase E](personal-small-intelligence-direction.md#phase-e--continuoushybrid-relations--functional-entities-space-time-and-contact)):** Extends the core to continuous Lie/$\text{SE}(2)$ transforms, $K$-branch implicit shapes, STN/loop-closure temporal-spatial contraction, event-driven hybrid contact modes, and gated functional entities $Op(a, u)$ across Rungs `E1–E3` before entering **Phase F (`Developmental Real-World "Child World" Grounding`)** with zero harness crutches.

---

## 5. Seed Ledger & Reproducibility

- **Dev pilot:** `520`
- **Post-`v6` confirmations (historical):** `546–580`
- **Phase A confirmations & follow-up:** `581–595`
- **Phase B confirmations & follow-up:** `596–610`
- **Phase C confirmations & follow-up:** `611–625`
- **Phase D.1 confirmation (`D1`, `D2`):** `626–630`
- **Phase D.2 confirmation (`D3`, `D4`):** `631–635`
- **Phase D targeted follow-up (`F-D2`, `F-D4`):** `636–640`
- **Next fresh unused seed:** **`641`** (Phase E confirmations).
