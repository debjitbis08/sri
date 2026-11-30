# Phase A Interactive Relational Intelligence Boundary Checkpoint

2026-11-30. Closes the **Phase A (Minimal Unknown Environments, Active Probing, Online Relational Updates, Zero-Drift Docking, and Non-Destructive Habit Suspension)** experimental line, spanning the primary-source literature review ([prior work §Phase A](prior-work.md#phase-a-minimal-unknown-environments-active-probing-online-relational-updates-and-habit-suspension-2026-11-30)), the pre-contract design ([phase-a-precontract-design.md](phase-a-precontract-design.md)), the unconfounded unified pilot ([phase-a-pilot.md](phase-a-pilot.md), seed `520`), both 5-seed fresh confirmation contracts ([phase-a1-contract.md](phase-a1-contract.md), seeds `581–585`; [phase-a2-contract.md](phase-a2-contract.md), seeds `586–590`), and the targeted 5-seed fresh Phase A.2 follow-up ([phase-a2-followup.md](phase-a2-followup.md), seeds `591–595`).

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[hypothesis]**.
All confirmation and follow-up claims below come from **15 fresh, strictly disjoint seeds (`581–595`)** with zero overlap with pilot (`520`) or post-`v6` seeds (`546–580`), single-thread pinned BLAS/PyTorch CPU execution, and verified **`bit_exact = True`** across every report.

---

## 1. Verified Interactive Architecture (`InteractiveRelationalAgent`)

Built directly on the frozen post-`v6` core (`views3` + `B2-inter` + `v3_margin_pos` + feature-free `crst_full`/Sinkhorn + Frobenius-L2 frozen-core docking) inside [phase_a_core.py](../experiments/phase_a_core.py) **[read, derived]**:

| Subsystem | Role in Phase A | Storage / Footprint | Fresh-Seed Status |
|---|---|---|---|
| **Active Structural Prober (`A1`)** | Leak-free `OnlineViews3Core` (`periodic_micro_refit`) + `v3_margin_pos` ($\tau_{A1} = 4.0$) + empirical Noisy-TV parking (`k_out >= 3` or repeat-shift) + leak-free `MitmOEVersionSpace` + `BoundedFactStore` (`cap = 256` with prototype eviction) | **`8.0 KB`** bounded fact store (zero unbounded raw history) | **`CONFIRMED` (`6/6 + D1`)** on `581–585` |
| **Non-Destructive Habit Suspension (`A4`)** | Soft-tabu exploration with aspiration (`Mode A` directed & `Mode B` autonomous budgeted curiosity) + `S2` neural `OnlineViews3Core` surgical pivot detection + scoped context-split branch (`slot0` bit-exact) | **`119.9 KB`** scoped branch (`0` overwrite of `H_0`) | **`CONFIRMED` (`3/3 + D1`)** on `581–585` |
| **Zero-Drift Anchor-Outward Docking (`A3`)** | Frozen Phase-1 L2 core (`0.0000` drift, `0 B` replay) + BFS anchor-outward wave (`k`-branch multistart + local negatives + `m ≤ 16` local slate) + gentle keep-best refinement (`lr = 0.015 → 0.002`, zero-label anchor-loss gate) | **`0 B`** Phase-1 replay; `m ≤ 16` local slate | **Mechanically closed** on `591–595` (`4/5 + D1`: `W2 = 0.988`, `W4 = 1.000` on `10/10` fresh seeds `586–595`, `local_only = 0.935`; strict `>` tie on `F-A3.4` despite `+0.493` over `no_neg`) |
| **Online Structural Analogy (`A2`)** | Support-normalized `crst_full` + Sinkhorn/IsoRank with tightened certification gate (`min_obs_edges = 140`, `tau_align = 0.90`, `max_qap_obj = 0.30`) + soft analogy-prior planning with online bump-and-replan | **`< 2 KB`** `C_rst` summary (`R = 6`); transient `64 KB` (`N = 128`) or `4 MB` (`N = 1,024`) Sinkhorn matrix | **Core transfer & safety closed** on `591–595` (`3/5 + D1`: `F-A2.1, F-A2.2, F-A2.4` PASS; honest scope limits on `6:1` skew margin & `12.5%`-coverage `N = 1,024` cert) |

---

## 2. Phase A Experiment & Contract Ledger (`[read]`)

| Study | Fresh seeds | Compute (CPU, 1-thread BLAS/worker) | Verdict | Verified Findings |
|---|---:|---|---|---|
| [Pilot v2](phase-a-pilot.md) | `520` (dev) | `910.2 s` wall / `910.0 s` CPU | Dev baseline (`bit_exact = True`) | Unified leak-free `A1–A4` testbed after resolving 6 Pilot-v1 confounds (random action tie-break + per-seed action permutation, 0-obs empty prediction, uniform Noisy-TV/composite slots, online `A4` partial observability + neural `S2`, `A3` `proto_distill`/`local_only` controls). |
| [Contract Phase A.1](phase-a1-contract.md) | `581–585` | `1,569.7 s` wall / `7,571.1 s` worker CPU (`436.3 MB` max RSS) | **`A1 CONFIRMED` (`6/6`)**, **`A4 CONFIRMED` (`3/3`)**, `D1 PASS` | **`A1`:** `active_v3_cluster_full` hits `0.9693` micro / `0.9603` macro F1 (`min 0.9626`), beating `walk_views3` (`0.9484`, `5/5`) and 0-transit `passive_views3` (`0.9445`, `5/5`), cleanly under `oracle_voi` (`0.9796`); parks Noisy-TV empirically `5/5` at `0.83%` (`4/480` probes, `10.3×` less waste); leak-free `MitmOEVersionSpace` hits `1.0000` composite F1 (`5/5`); `bounded_store (cap = 256, 8.0 KB)` holds `0.9628` across `145–172` evictions; unstructured neg `≤ 0.0057`, sink safety `5/5`. **`A4`:** partial-obs `S1` shortcut (`12 → 5`) found `5/5` in both Mode A and Mode B (`hard = 0/5`, `unc = 0/5`, `eps_greedy = 1%`); neural `S2` exact pivot `[0, 1]` `5/5`, `slot0_bit_exact` `5/5`, `split = (1.000, 1.000)` `5/5` (`119.9 KB`) vs. `destructive_retrain` (`C_0 = 0.0636`); real-step clean-corridor overhead `3.33%` (`5/5`); $N = 1{,}024$ shorter alt `5/5`. |
| [Contract Phase A.2](phase-a2-contract.md) | `586–590` | `1,127.7 s` wall / `4,707.6 s` worker CPU (`474.0 MB` max RSS) | **`A2 REJECTED` (`2/5`)**, **`A3 REJECTED` (`3/5`)**, `D1 PASS` | Passed `A2.2` (`iso90_perturbed`: `5/5`, `0.975` solve, `0.70×` len), `A2.4` (`0/5` false commits), `A3.1` (`0.0000` drift), `A3.4`, `A3.5` (`lam = 0` nullspace control), and hit **`W4_F3_mixed = 1.0000` (`5/5`)** vs. `all_at_once = 0.5279`. Isolated three concrete issues: premature 120-step `A2` certification (`ent_acc = 0.860`), aggressive `lr = 0.05` `A3` global-refine regression on `W2 s589` (`0.9697 → 0.7879`), and near-zero `C_rst` overlap on independent random `deg = 1` `v6` maps at `12.5%` of $N = 1{,}024$. |
| [Phase A.2 Follow-Up](phase-a2-followup.md) | `591–595` | `413.8 s` wall / `1,742.2 s` worker CPU (`416.4 MB` max RSS) | **`A2 REJECTED` (`3/5`)**, **`A3 REJECTED` (`4/5`)**, `D1 PASS` | **Validated both targeted fixes:** **`F-A3.2` PASS** (`W2 = 0.9879`, `4/5` exact `1.0000`; `W4 = 1.0000` `5/5`, now **`10/10` fresh seeds at `1.0000`** with `0.0000` drift), **`F-A3.3` PASS** (`local_only = 0.9349` vs. `proto_distill = 0.7209`, `+0.2140`, `5/5`), **`F-A3.1`/`F-A3.5` PASS**; `F-A3.4` missed only on a `seed 591` strict `>` tie (`1.0 == 1.0`) despite **`+0.4930`** over `no_neg` (`1.0000` vs. `0.5070`, `rC = 23.42`). **`F-A2.1` PASS** (tightened gate lifted `iso_norm` `ent_acc` `0.860 → 0.9679`, `4/5` exact `1.0000`, `rel = 1.0000`, `unvis = 0.8954`, `solve = 0.9917`, `5/5` beats Dyna), **`F-A2.2`/`F-A2.4` PASS**; `F-A2.3` beat unnorm on every mean (`+0.125` solve, `+0.062` unvis F1, `1.000` vs. `0.933` rel) below the `+0.02` `s_match` bar; `F-A2.5` structured $N = 1{,}024$ (`12.5%` explored) hit `rel = 1.000` (`5/5`) and 1-anchor `ent = 0.9089` (`5/5 ≥ 0.80`), clearing `s_match ≥ 0.90` on `3/5` seeds. |

---

## 3. Retired / Rejected Patterns from Phase A (Do Not Carry Forward)

1. **`alg_surprise` gated solely on stale `p_preq` or unlearnable-relation `1 - fit_acc`:** `p_preq` freezes near `0.0` on relations learned early (which stop being queried), while unlearnable relations pin `1 - fit_acc ≈ 1.0` and hijack active probing. Always pair `v3_margin_pos` with empirical parking of non-deterministic / high-entropy actions.
2. **Aggressive `lr = 0.05` global refinement from scratch after anchor-outward docking (`A3`):** Can shake already-docked `W2` codes out of their basin (`s589: 0.9697 → 0.7879`). Always refine from the local-slate codes with gentle LR (`0.015 → 0.002`) and zero-label anchor-loss keep-best checkpointing.
3. **Loose early analogy certification (`min_obs_edges = 36, tau_align = 0.85`):** Certifies prematurely on sparse `~15%` trees (`ent_acc = 0.70–0.80`). Require `min_obs_edges ≥ 140`, `tau_align ≥ 0.90`, `max_qap_obj ≤ 0.30`.
4. **Hard-blocking or pure-uncertainty arbitration for habit suspension (`A4`):** `hard_habit` (`0/5`) and `uncertainty_only` (`0/5`) cannot discover hidden shortcuts once `H_0` is confident, and `destructive_retrain` destroys `C_0` (`0.0636`). Always use soft tabu with aspiration + surgical context split.

---

## 4. Honest Scope Limits Carried into Phase B

1. **Known entity catalog in `A1`:** `A1` tested active transition/rule learning over a known feature catalog (`N = 256`); open-world frontier discovery of previously unseen entities/tools (with abstention on unknown objects) belongs to Phase B.
2. **`A2` compositional-overlap & coverage requirement:** Feature-free `crst_full` + Sinkhorn requires non-trivial 2-hop compositional overlap (`C_rst` fails on sparse `12.5%` subgraphs of independent random `deg = 1` permutations at $N = 1{,}024$), and on algebraically structured $N = 1{,}024$ worlds at `12.5%` coverage it achieves `1.000` relation accuracy (`5/5`) and `0.909` 1-anchor entity accuracy (`5/5 ≥ 0.80`), needing slightly more than `12.5%` coverage or a second anchor to clear `s_match ≥ 0.90` on `5/5` seeds (`3/5` at `12.5%`).
3. **Support-normalized `crst_full` under skewed exploration (`F-A2.3`):** Consistently outperformed unnormalized `crst` across every mean metric under `6:1` skew (`+0.125` solve, `+0.062` unvisited F1, `1.000` vs. `0.933` relation accuracy), but the gap on raw `s_match` (`+0.0117`) is modest when `tau_align = 0.90` forces both arms to gather enough balanced edges before certifying.
4. **Synthetic graph/symbolic environments:** Phase A validated interactive probing, online updates, zero-drift docking, and habit suspension on controlled CPU worlds (`N = 128–1,024`). It has not yet tested **undocumented software tools / real command-API sandboxes, compositional tool chaining, or multi-step ask-vs-probe policies** — the exact target of **Phase B** ([personal small intelligence direction §5](personal-small-intelligence-direction.md)).

---

## 5. Seed Ledger & Reproducibility

- **Pilot (dev):** `520`
- **Post-`v6` confirmations (historical):** `546–580`
- **Phase A.1 confirmation (`A1`, `A4`):** `581–585`
- **Phase A.2 confirmation (`A2`, `A3`):** `586–590`
- **Phase A.2 follow-up (`A2`, `A3`):** `591–595`
- **Next fresh unused seed:** **`596`** (Phase B pilot / confirmations).
