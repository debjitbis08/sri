# Post-`v6` relational-core boundary checkpoint

2026-11-30. Closes the post-`v6` relational-core experimental line (2026-11-29 to 2026-11-30), spanning the core upgrade
([disagreement confirmation](memory-interface-v6-disagreement-contract.md)), all Step 3 tracks (`1a`, `1b`, `1c`, `2a`,
`2b`, `3`, plus their targeted follow-ups), and the independent fresh-seed 51-row closure confirmation
([f05 margin contract](memory-interface-v6-f05-margin-contract.md)). Freezes the relational core's verified
capabilities, persistent byte budgets, retired mechanisms, and honest scope limits as the handoff into the interactive
personal-intelligence roadmap ([personal small intelligence direction](personal-small-intelligence-direction.md)).

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[hypothesis]**.
All claims below come from frozen contracts or explicitly scoped follow-ups across **25 fresh seeds** with zero
cross-contract seed overlap (`556–560` disagreement / Track 1a / 1c / 2a / 2b; `561–565` Track 1b `W1`; `566–570`
Track 3; `571–575` Track 3 frozen docking; `576–580` `f = 0.05` margin closure).

---

## 1. Frozen Relational Core & Persistent Byte Budget

Everything below operates with **zero retained optimizer state, zero replay buffers, and zero raw training samples**
at deployment time **[read, derived]**:

| Component | Role | Persistent size (`dtype`) | Status |
|---|---|---:|---|
| **`views3` (`lin_0, nl_0, lin_1`)** | 3-view asymmetric entity/relation core ($d = 64, K = 4, H = 64$, annealed branch-score noise, `linPoE-mix` readout) | **`3.40 MB`** (`float32`) | **Permanent core** (`5/5` confirmed on `556–560`, `10/10` beats `base` on `perm51`) |
| **Fixed Share weights `w_v3`** | Per-relation leak-free prequential view routing | **`624 B`** (`float64`, `26 × 3`) | **Permanent core** |
| **`CompiledView` + `B2-inter`** | Exact zero-parameter forward ($M$) & zero-shot converse ($M^\top$) candidate proposer (retires `Snap`) | **`0 B`** persistent *(reconstructible in `~6–10 ms`; optional `10.22 MB` RAM cache)* | **Permanent core** (`0` misses across all `15` evaluated checkpoints) |
| **`v3_margin_pos` ($\tau = 2.71$)** | Zero-label relation-level epistemic reliability gate via live `m_probe = 256` (`~1.73 s` CPU/ckpt) | **`4 B`** (`26`-bit mask) | **Adopted 51-row gate** (`1.0000` empirical AUROC, `129/130` on fresh `576–580`) |
| **`BilinearPairNet` *(optional)*** | On-demand ordered multiplicative pair/event reification ($\pi_1, \pi_2$ + non-decomposable ternary/quasigroup ops) | **`1.12 MB`** (`float32`; `480×` smaller than `536.9 MB` $\Theta(N^2)$ table) | **Confirmed** (`17/17` bars PASS on `556–560`) |
| **`DistanceMLP` *(optional)*** | State-only symmetric bilinear heuristic trained via 28-round DeepCubeA DAVI (rollout buffer discarded) | **`0.662 MB`** (`float32`) | **Confirmed mechanism** (`11.7×–16.2×` speedup, `5.8×–15.3×` RAM cut; must pair with margin costs / nogoods) |
| **Sensory docking boundary** | Rotation-invariant Frobenius L2 on `v6`-style bilinear operators + annealed branch noise over RMS-1 sensory adapters | Same operator family (`0` extra reader network) | **Supersedes `sparse48`** (`W3: 1.000`, `W2/W4: 0.915–0.916`; frozen docking `W1: 1.000`, `W3: 0.931`, `0.000` drift) |

**Total persistent core footprint:** **`3.40 MB`** base relational engine (up to **`5.18 MB`** with both optional
on-demand pair reification and learned distance heuristic).

---

## 2. Verified Capabilities & Contract Ledger (`[read]`)

| Study | Fresh seeds | Compute | Verdict | What is verified |
|---|---:|---|---|---|
| [Disagreement confirmation](memory-interface-v6-disagreement-contract.md) | `556–560` | `6.54 h` GPU | **`views3` CONFIRMED** (`R1 ∧ R2`; `R3` FAIL) | `views3` (`3.40 MB`) hits `5/5` `general`, `40/40` unions, `1.0000` depth-8 map / depth-3 set `B2-inter` chains (`0 / 4.39M` misses), and lifts 51-row `perm` `0.771 → 0.920` (`5/5` wins). Per-row IoU gating fails multi-hop retention (`47.2%`). |
| [Track 1a](memory-interface-v6-track1-contract.md) + [51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md) | `556–560` | `10.46 + 2.92 min` CPU | **`PARTIAL_F08_CONFIRMED`** | `f = 0.8` `5/5` confirmed (`1.0000` valid proofs up to d5, `13×–31×` fewer checks; `op_lazy_cost_bidir_all26` `60.8` checks / `0.00` dense shortcuts; `mitm_oe` `1.000` F1 at $m \ge 2$, `61×` fewer candidates; `mitm_mdl` `0.992` at $m = 5$, `0.000` `unrep` FA). Exposed `rel_piou_top2` failure and surfaced `v3_margin_pos` (`260/260`) + two-queue `margin_bidir` (`d3: 0.963`, `d4: 0.869`). |
| [Track 1b](memory-interface-v6-track1b-contract.md) + [recovery follow-up](memory-interface-v6-track1b-recovery-followup.md) | `561–565` (`W1`), `556–560` (`W2`) | `1.73 h` GPU + `61.8 + 32.5 min` CPU | **`REJECTED`** (`9/14` bars; fixed in follow-up) | DAVI (`−65%` to `−89%` MAE vs. HER) gives `11.7×–16.2×` speedups and `5.8×–15.3×` less RAM on `L = 8–20`, zero-shot held-out op transfer, Minton macro blowup (`5.47×`) + pruning (`0` kept), `5/5` auto-discovered `same_room` quotient, and `0.33×` expander negative control. Exposed adversarial amplification of `0.05%` ghost edges (`13%` invalid `bidir_pohl` at `L = 16–20`); follow-up proved cross-head self-checks (`28/30` rejected, `0` true lost), confidence-priced `WA*` (`1.000` first-try valid), and online bump-and-replan nogoods (`1.000` on `W1` and noisy `D_512 raw`). |
| [Track 1c](memory-interface-v6-track1c-contract.md) | `556–560` | `6.64 min` CPU | **`PARTIAL`** (`26/28` bars) | `f = 0.8` `mac_selective` `1.0000` exact across `1,200` 2–4 var cyclic CSPs (`0.0000` false-SAT, `0.00` dense B2, `58.7×` fewer checks; eager CPU wall `2.29×` vs. `3.0×` bar). `f = 0.05` `soft_bp_decimate` (`0.987`, `−91.3%` spurious-UNSAT) & 2-stage `hard_then_soft_bp` (`0.992`, `5.5×` fewer checks). Working-memory slate saturation ($m = 64$: `0.997` recall, `961×` wall speedup vs. $N = 1{,}024$, `1.000` Horn precision; capacity wall hit on length-65 orbits). |
| [Track 2a](memory-interface-v6-track2a-contract.md) | `556–560` | `13.67 min` CPU | **`REJECTED`** on pilot bars (`crst+soft` wins `5/5`) | Refuted `‖M_r x‖` profiles and brittle discrete WL on fresh seeds. Established **100% feature-free `crst_full` + `soft_align_graph_only` (Sinkhorn/IsoRank)**: `1.000` rel acc (`f = 0.8`), `0.90–0.92` (`f = 0.05`), **`1.0000` zero-anchor entity alignment on `5/5` seeds** (`f = 0.8`, `f = 0.05`, and order-free `f = 0.05`), `100%` of exact `Aut`-orbit ceilings, and `5/5` non-isomorphic world rejection (`AUROC = 1.0000`). |
| [Track 2b](memory-interface-v6-track2b-contract.md) | `556–560` | `6.15 min` CPU | **`CONFIRMED`** (`17/17` bars) | Ordered `BilinearPairNet` (`1.12 MB`, trained on `0.78%` of $N^2$): `1.000 / 1.000` $\pi_1/\pi_2$, `1.0000` XOR, `0.9981` mod-add, `0.9815` non-abelian $D_{512}$ (vs. `0.341` orderless), `0.965–1.000` 2-step unobserved witness composition, `0.998–1.000` ternary CSPs using `121` on-demand pair nodes (`8,666×` fewer than $N^2$). |
| [Track 3](memory-interface-v6-track3-contract.md) + [docking follow-up](memory-interface-v6-track3-docking-followup.md) | `566–570`, `571–575` | `44.13 + 16.07 min` CPU | **`PARTIAL`** (`4/8`; `R1` `3/3` PASS) | **Retired `sparse48`** from multi-factor sensory boundaries (`shared_rigl_k1` starved `kind` `5/5` on `W3/W4`; `k = 2` destroyed transfer `0.02–0.05`). Zero-SVD Frobenius L2 on bilinear operators won multi-factor transfer (`W2: 0.915`, `W3: 1.000` `5/5`, `W4: 0.916`); frozen-core Phase-2 docking (`0.000` drift, zero replay) closed `W1` (`1.000` `5/5`) and matched replay on `W3` (`0.931`), isolating remaining `W2/W4` drops (`0.73–0.75`) strictly to Phase-2 `E_C` local minima rather than nullspace leakage. |
| [Post-`v6` `f = 0.05` closure](memory-interface-v6-f05-margin-contract.md) | `576–580` | `1.92 h` GPU + `3.98 min` CPU | **`REJECTED`** (`9/18` family-proxy bars) | Exposed `views3` passive 51-row `perm/set` variance (`3/10` unlearned on `576–580`; `views3` still beat `base` `5/5`: `0.812` vs. `0.675`, `10/10` overall). Simultaneously certified **`v3_margin_pos` ($\tau = 2.71$, live `p256`) at exact `1.0000` empirical AUROC (`129/130`, `57/57` recall, `0` truly unlearned leaks — sole apparent FP `s580 r7` had 9/10 linear bits and `0.868` recall / `0.607` F1)**, plus fresh-seed confirmation of `d4` `margin_bidir` (`0.806` valid, `−0.291` fp), `mitm_mdl` (`0.852` F1), `mitm_oe_tol80` (`0.854` F1 at $m = 5$, `0.000` FA), and `hard_then_soft_bp` (`0.954` valid at `2.26×` fewer checks). |

---

## 3. Retired Mechanisms (Do Not Carry Forward)

1. **Co-trained `Snap` proposer:** superseded by zero-parameter `CompiledView` + exact `B2-inter` (`0` misses across every checkpoint, `3.40 MB` vs. `5.75 MB`, zero retries).
2. **`sparse48` / disrupted sparse fan-in (`k = 1, 2`) at multi-factor sensory boundaries:** fails non-ordinal multi-factor worlds (`W3/W4`); superseded by rotation-invariant Frobenius L2 on `v6`-style bilinear operators (Theorem B1 nullspace annihilation).
3. **`rel_piou_top2` (`w_nl ≥ 0.75` bypass + unweighted top-2 IoU):** leaks unlearned `nl`-routed relations and rejects single-linear-view `perm/set` rescues; superseded by `v3_margin_pos` ($\tau = 2.71$, live `m_probe = 256`).
4. **Per-row candidate IoU gating in multi-hop chains (`per_row_ciou`):** compounds false abstentions over depth (`47.2%` retention, `0.113` `B4 d3` valid).
5. **Continuous `‖M_r x‖` profiles and exact discrete WL/AC-3 for cross-domain alignment:** fragile to cross-seed drift and single neural edge flips; superseded by 100% feature-free `crst_full` + Sinkhorn/IsoRank (`soft_align_graph_only`).
6. **Unweighted shortest-path neural search at long horizons ($L \ge 16$) and unpruned symbolic macros:** unweighted search adversarially amplifies `0.05%` ghost edges (`13%` invalid proofs) and unpruned macros cause `5.47×` Minton blowups; always require margin-weighted step costs + online nogoods and utility pruning.

---

## 4. Honest Scope Limits & Gaps Carried into the Next Line

These are verified boundaries of the current core — **not** bugs to over-tune on static synthetic tables, but concrete
design requirements for the interactive phases:

1. **Passive 51-row union variance (`~15%` on `perm/set`, `3/20` across 10 fresh seeds; `parity`/`cond` unlearned at 51 rows):**
   Passive random sampling of 51 rows sits at the optimization/sample boundary for 2-branch unions, and `v3_margin_pos`
   reliably flags unlearned or partially learned relations (`1.0000` empirical AUROC). Closing this belongs to **active
   probing and targeted questioning (Phases A & C)** rather than static passive table tuning.
2. **No static threshold eliminates every partial/ghost edge (`s580 r7`, Track 1b `0.05%` diagonal walls):**
   `s580 r7` (9/10 linear bits, `pred_deg = 1.86` vs. `1.00`) and Track 1b's `2–4` ghost edges prove that **online
   execution feedback (bump-and-replan nogoods, degree/consistency self-checks, and margin-priced search)** must stay
   active even with `0.998` single-hop F1.
3. **Unindexed $O(N)$ `B2-inter` key scan:**
   All confirmations ran at $N = 1{,}024, d = 64$. Pair-check counts scale as $O(|C(i)|)$ (`30×–300×` fewer than full
   scoring), but raw CPU wall speedup lags (`2.29×` in Track 1c) because `CompiledView` still scans all $N$ keys with
   dense GEMMs; an ANN/MIPS index is needed only when scaling $N \gg 10^4$.
4. **Frozen-core continual docking local minima on multi-factor worlds (`W2/W4`):**
   Freezing the Phase-1 L2 core gives `0.000` drift and `1.000` (`W1`) / `0.931` (`W3`), but simultaneous random-prototype
   docking of `49–150` new-sense items hits Phase-2 `E_C` local minima (`0.73–0.75` vs. `0.93` replay). Incremental
   anchor-outward onboarding (online interaction) is the next natural lever.
5. **Static, fully-specified passive worlds:**
   Every result through this checkpoint operates on fixed offline tables with given entity sets and fixed relation banks.
   Nothing yet tests **partial observability, active exploration, online incremental model updates, undocumented tool
   learning, ask-vs-probe policies, non-destructive habit suspension, or two-gate bounded continual consolidation**.

---

## 5. Handoff to the Interactive Personal-Intelligence Line

All three sequencing items in [personal small intelligence direction §3](personal-small-intelligence-direction.md#3-sequencing-rule-complete-post-v6-first)
are now complete. Before freezing the **Phase A (Minimal Unknown Environment & Active Probing)** contract:

1. **Literature review checkpoint ([§6](personal-small-intelligence-direction.md#6-literature-review-checkpoints-before-freezing-new-contracts)):**
   Review primary sources on active exploration / POMDP information gain, Bayes-adaptive MDPs, curiosity/epistemic-bonus
   baselines, and cheap uncertainty-guided probing heuristics, recording shared findings in [prior work](prior-work.md).
2. **Settle open pre-Phase-A design choices ([§7](personal-small-intelligence-direction.md#7-open-design-questions-to-settle-before-phase-a)):**
   Confirm the Phase A/B interface modality (symbolic-vector vs. minimal sensory/text), online update mechanics for
   `views3` + `B2-inter` as new entities/edges arrive incrementally, and how non-destructive habit suspension will be
   measured against a hidden environment exception or shortcut.
