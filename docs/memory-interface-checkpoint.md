# Memory interface: checkpoint after v1–v6 (2026-11-28)

A short boundary note after the [interface and chains contract](memory-interface-v6-interface-contract.md), as the
user asked. It summarises what the memory-interface line (v1–v6, 2026-11-25 to 2026-11-28) has settled and what it
has not, before the next research line is chosen. Details and numbers are in the linked studies and in
[the experiment index](experiment-index.md).

## The interface as it stands

For a hop r(i) → answer set, over n entities with observed features:

1. **Senses, two views:** a linear view `lin` and a nonlinear view `nl` of the entity features. Each view has its own
   heads: K = 4 soft-OR bilinear branches per relation, with branch-score noise annealed to 0 at half of training
   ([heads contract](memory-interface-v6-heads-contract.md)).
2. **View routing, learned per relation:** Fixed Share weights on prequential answer likelihood. Each told row is
   scored before anything trains on it ([pilot 6](memory-interface-v6-pilot6.md),
   [mix2-cos](memory-interface-v6-mix-cos.md)). No rule-set gates and no told routes.
3. **Proposer:** a K-query snap per view, trained alongside the heads on detached codes and mixed by its own
   prequential weights (`plain-co`).
4. **Verifier:** the heads check the snap's positives plus 2 retries (`snap-critic`). For single hops, `fallback`
   (heads on the snap's top 8 when the veto is empty) or `veto`.

## What is settled (5 fresh seeds per contract)

| claim | evidence |
|---|---|
| The two-view heads learn perm, parity and cond maps, two-map unions and class, ball and order sets from 819 told rows, and infer untold rows | `general` 5/5 in the heads contract (546–550) and in the interface contract (551–555); all families ≥ 0.993 untold at 819 |
| Routing keeps 51-row perm on the linear view | perm maps 0.87–0.92 untold at 51 rows; per-seed mean `nl` weight 0.05–0.20 on perm maps (0.05–0.25 across all perm relations); single relations reach 0.57 (a perm map) and 0.91 (a perm set) |
| Annealed branch noise repairs union capture at no average cost | 40/40 unions against 36/40 for `base` |
| Snap plus heads chains are exact and cheap | `snap-critic` depth-8 maps 1.000 and depth-3 sets ≥ 0.999 on 5/5 seeds, critic errors 0, at 0.3–0.5% of full scoring's pair checks (about 3.8 against 1,024 per row) |
| Fusing the `plain-co` snap does not hurt single hops | `veto` and `fallback` within 0.0003 of or above heads in every cell at 819 (`order` −0.0002, rounding to 1.000); `fallback` +0.045 on perm at 51. `noisy-co` with `veto` loses 0.040 on 51-row perm maps |
| Fits are reproducible | every generator seeded since the snap pilot; the 551–555 fits repeat bit for bit |

## What is not settled

- **Rules from few examples.** At 51 told rows parity and cond stay unlearned (exact ≤ 0.28 even fused). Perm sets
  reach only 0.58. The routing guards against memorising; it does not supply the missing inference.
- **The snap alone is not a reader.** It fails parity by threshold (2.2–2.8 extra answers per row at 819). At 51 rows
  it widens around told sources. It is useful only as a proposer that the heads verify.
- **Chains at small told counts** were not run: all chain results are at 819 told rows, on v3's draws.
- **Scale.** One world family, n = 1,024, d = 64. The snap read is O(n) per source, and no index was tested. Chains
  are cheap in pair checks, not in snap reads.
- **Single-seed probes behind the design.** The views, routing, schedule and noise were chosen on seed 520 (counted
  in each study's computation section). Only the end designs were confirmed on fresh seeds.
- **Sum fusion** was not taken forward.
- **`noisy-co` is not confirmed, and not rejected as a candidate.** The decision stands: `plain-co`, by rule 2,
  because `noisy-co` failed single-hop non-inferiority (`veto`, 51-row perm maps, mean −0.040). Post hoc, from this
  run and not a reading:
  - its failure is confined to `veto` at 51 rows. Under `fallback` it is non-inferior in every cell, and its chains
    pass on 5/5 seeds.
  - it passes every cond union: 15/15 on 551–555 against 12/15 for `plain-co`, and 3/3 against 2/3 on pilot seed 520.
    Each of `plain-co`'s failures comes with a dead branch, but dead branches also occur on unions that pass.
  - it is ahead on 51-row perm sets (+0.052 fused), but slightly behind on perm maps even under `fallback` (+0.040
    against +0.045). Seed 555 accounts for most of its 0.024 tie-break lead; it is ahead on four seeds and behind
    on 554.
  - [hypothesis] branch noise spreads 1-branch perm maps over more live branches at 51 rows, so the snap misses
    answers the heads have (snap alone 0.37). This was not tested.

  Whether `noisy-co` is the better arm in harder worlds is a question for a new contract, frozen in advance and run
  on fresh seeds.
- **Consolidation, sleep and attention** (the target architecture's later parts; see the
  [architecture audit](architecture-audit.md)) are not touched by this line.

## Boundary

The discrete, feature-rule memory interface is at a stable point:
- learned prequential view routing;
- K-branch soft-OR heads with annealed noise;
- a co-trained K-query proposer verified by the heads;
- exact multi-hop chains at about 300 times fewer checks than full scoring.

The next research line is the user's choice. Open directions this line leaves behind, in no order:
- inference from few examples (the 51-row gap);
- chains at small told counts;
- an index for the snap read at larger n;
- connecting the interface to the relational testbed or to the consolidation work.

---

## Addendum — post-v6 architecture upgrade (2026-11-29)

Following the [zero-training checkpoint diagnostics](memory-interface-v6-checkpoint-diagnostics.md), the
[built-in peer disagreement pilot](memory-interface-v6-disagreement-pilot.md), and the 5-seed
[built-in peer disagreement confirmation contract](memory-interface-v6-disagreement-contract.md) (fresh seeds
`556–560`, `6.54 h` GPU), the core memory-interface architecture is upgraded and simplified before Step 3:

- **Co-trained `Snap` retired; `CompiledView` + `B2-inter` adopted.** Every head already exposes its own exact
  candidate proposer via `CompiledView` (`B2-inter`), achieving **`0` misses** across all `4.39M` positives on seeds
  `556–560`, `1.0000` depth-8 map and depth-3 set chains at `f = 0.8`, and `1.02 / 2.12` d1 pair checks/row with zero
  retries and no separate proposer network.
- **`views3` (`lin_0, nl, lin_1` with 3-way Fixed Share and exact-`B2-inter` `linPoE-mix`, `3.40 MB`) confirmed as the
  permanent core** (smaller than `base + 1 Snap` at `5.75 MB`, cheaper than `peer-ind` at `4.59 MB`). On fresh seeds
  `556–560`:
  - `5/5` `general` (vs. `base` `4/5`), `40/40` unions at `f = 0.8`, `0.0000` regression at `f = 0.8`;
  - 51-row `perm` mean lifted **`0.7709 → 0.9204`** (`+0.1495`, winning **`5/5`** seeds; `perm/map 0.943`, `perm/set
    0.898`), eliminating the `lin → nl` routing collapse (`w_nl ≤ 0.047` on `10/10` `perm/set` pairs);
  - 51-row ungated pure-`perm` chains lifted **`0.561 → 0.785`** (map d4 exact) and **`0.700 → 0.929`** (set d2 F1).
- **Open for Step 3:** 51-row mixed-chain abstention remains unsolved (per-row IoU gating at $\tau = 0.35$ cut mixed
  FPs `94.0%` at the cost of `47.2%` pure-`perm` multi-hop retention; family-mean candidate IoU is separated
  `0.56–1.00` vs. `0.13–0.24` with per-seed `perm/set` down to `0.364` and `cond/map` up to `0.310`, and row-level
  probability-disagreement `peer_u_max` AUROC is `0.929` — relation-level gating is an untested hypothesis requiring
  per-relation overlap and gated-chain checks), plus the three Step 3 tracks in
  [architecture and next directions §5](architecture-and-next-directions.md).
- **Step 3 / Track 1 confirmation update (2026-11-29):** Zero-training confirmation on the 5 fresh `views3` + `B2-inter`
  seeds `556–560` ([pilot](memory-interface-v6-track1-pilot.md), [contract and results](memory-interface-v6-track1-contract.md),
  `10.46 min` CPU) returned **`PARTIAL_F08_CONFIRMED`**:
  - **`f = 0.8` Track 1 engine confirmed on `5/5` seeds (`0` `B2-inter` forward/converse misses):** Pohl bidirectional
    search (`1.0000` valid / `0.0000` false proofs, `13×–31×` fewer checks than forward BFS), op-lazy cost-ordered
    search on all 26 relations (`1.0000` valid, `0.0000` dense-rel shortcuts, `60.8` pair checks, `27.8 ms/query` live
    CPU), and `mitm_oe` / `mitm_mdl` combinator induction (`1.000` F1 across all 6 combinator classes at $m \ge 2$ told
    rows and `0.992` at $m = 5$ positive-only pairs, `0.000` unrepresentable false accepts, `61×` fewer candidates than
    naive enumeration).
  - **`f = 0.05` gating finding & follow-up:** the frozen primary gate `rel_piou_top2` failed R1/R3/R4-`f0.05` (its `w_nl ≥ 0.75`
    bypass leaked 1–2 unlearned relations/seed while unweighted IoU rejected `perm/set` relations rescued by one linear
    view on `s556`/`s559`), whereas pre-registered comparator **`v3_margin_pos`** (`linPoE-mix` mean positive logit
    $\ge 2.71$, frozen from seed `520`) passed **all R1 bars on `5/5` seeds (`260/260` = `100.0%` separation across
    `f = 0.05` and `f = 0.8`, `99.87%` mixed FP reduction, `100.0%` pure-`perm` retention, `0.0000` 819-row false
    abstention)** while 2-view `base_margin_pos` failed (`0.862` acc). In a targeted ablative follow-up on `556–560`
    ([51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md), `2.92 min` CPU; not an independent
    fresh-seed confirmation of $\tau = 2.71$), wiring `B4`/`C5` to `v3_margin_pos` (`129/130` at `f = 0.05`, `130/130`
    at `f = 0.8` via `1.73 s` live `m_probe = 256` probe) closed R3 on `5/5` seeds — reaching **`0.963` valid / `0.028`
    fp at d3** and **`0.869` valid / `0.131` fp at d4** with exact two-queue `margin_bidir` ($\beta = 4.0$) — and lifted
    C5 to **`0.903` F1** ($m = 5$ pair MDL) and `0.859 / 0.852` ($m = 3 / 10$ told rows, `0.826` at $m = 5$ due to
    `4/5 = 0.80` quantization abstention, `0.000` unrepresentable false accepts).
- **Step 3 / Track 1c confirmation update (2026-11-29):** Zero-training non-search relational reasoning confirmation on the 5 fresh `views3` + `B2-inter` seeds `556–560` ([pilot](memory-interface-v6-track1c-pilot.md), [contract and results](memory-interface-v6-track1c-contract.md), `6.64 min` CPU, `0` GPU) returned **`PARTIAL`** (`26/28` sub-bars passed):
  - **Reading 1 (`f = 0.8` multi-variable conjunctive & cyclic CSPs, `1,200` queries):** `mac_selective` (domain-cardinality + degree-ordered AC-3 over `CompiledView` + `B2-inter` $M, M^\top$ + pointwise $D_x \times D_y$ verification + MRV split only when $|D_x| > 1$) hit **`1.0000` exact across `5/5` seeds (`0.0000` UNSAT false-SAT, `0.00` dense `B2-inter` materializations, `58.7×` fewer checks than `naive_fifo_b2`, `32.3×` fewer than `selective_ac3_b2_only`, `8/8` live agreement)** while pure AC-3 stalled on `54.4%` of SAT queries; only the eager-PyTorch live CPU wall-speedup bar missed (`2.29×` vs. `≥ 3.0×` on `s556`, reflecting unindexed sparse `B2-inter` scan + dispatch overhead at $N = 1{,}024$).
  - **Reading 2 (`f = 0.05` false-negative fragility vs. soft log-odds BP, `1,280` queries, `11/11` bars PASS):** conditioned on `v3_margin_pos` ($\tau = 2.71$, noting its `556–560` R1 provenance), `hard_mac_gated` suffered `11.98%` spurious-UNSAT (`0.8802` valid), scalar `relaxed_thresh_mac` ($\tau_{\text{rel}} = 1.75$) peaked at `0.9313` valid with `2.19%` false assignments, and **`soft_bp_decimate` ($\tau_{\text{unsat}} = 5.5$) lifted valid recovery to `0.9865` (`−91.3%` spurious-UNSAT, `0.0031` false assign, `0.0219` UNSAT false-SAT, `0.9979` AUROC, `0.00` dense B2)**; 2-stage **`hard_then_soft_bp`** reached **`0.9917` valid at `82.1` checks (`5.5×` cheaper)**.
  - **Reading 3 (working-memory slate saturation, $m \in \{16, 32, 64\}$):** monotonic S1 orbit recall `0.757 < 0.885 < 0.9974` (`78,167×` fewer bit ops, `961×` CPU wall speedup vs. $N = 1{,}024$; `0.8313` exact vs. `≥ 0.98` bar because `556, 557, 559, 560` have `parity` orbits of length `65 > 64`), bidirectional ($M, M^\top$) seeding **`1.000` vs. `0.048`/`0.000`** one-sided at d6 (`m=32`) and d8 (`m=64`) on `r12/r17`, and `1.0000` Horn precision with `≤ 0.00004` order transitivity violations on `r24/r25` at `f = 0.8` (`0.004–0.022` detected at `f = 0.05`).
- **Step 3 / Track 2a confirmation update (2026-11-29):** Zero-training cross-domain alignment across independently trained, secretly entity- and relation-permuted neural worlds (`views3` vs. `views1`, `|cos(E^A, E^B)| ≈ 0.08`, fresh seeds `556–560`, `13.67 min` CPU, `0` GPU; [pilot](memory-interface-v6-track2a-pilot.md), [contract and results](memory-interface-v6-track2a-contract.md)) returned **`REJECTED`** under its pilot-frozen bars—decisively refuting two pilot-`520` choices (`‖M_r x‖` profiles hurt fresh-seed relation matching `0.900 → 0.867` / `0.920 → 0.760` and destabilized `s557` `k = 0`; exact discrete `inv_wl_ac3` shattered `1.0 → 0.0` on a single `s558` `f = 0.8` edge discrepancy) while establishing that **100% feature-free `crst_full` + `soft_align_graph_only` (Sinkhorn/IsoRank)** hits **`1.000` relation accuracy at `f = 0.8` (`250/250`), `0.900–0.920` at noisy `f = 0.05`, `1.0000` zero-anchor entity alignment on `5/5` seeds across `f08_all26`, `f05_learnable12`, and order-free `f05_no_order10`, `100%` of exact `Aut`-orbit ceilings on `perm_only` (`0.500 → 1.000` from 1 anchor) and `ball1`, and `5/5` rejection (`AUROC = 1.0000`) on real non-isomorphic world pairs**.
- **Step 3 / Track 2b confirmation update (2026-11-29):** Sparse/on-demand event & pair nodes over the 5 fresh `f = 0.8` `views3` entity code banks (`556–560`, `6.15 min` CPU, `0` GPU; [pilot](memory-interface-v6-track2b-pilot.md), [contract and results](memory-interface-v6-track2b-contract.md)) returned **`CONFIRMED`** (`17/17` bars PASS): ordered `BilinearPairNet` (`1.12 MB`, `480×` smaller than the `536.9 MB` $\Theta(N^2)$ pair table) trained on `0.78%` of $N^2$ (`8,192` pairs) achieved **`1.000 / 1.000` $\pi_1 / \pi_2$ recovery** across all 3 non-decomposable quasigroups, **`1.0000` (`T1_xor`), `0.9981` (`T2_mod_add`), and `0.9815` (`T3_dihedral`, non-abelian $D_{512}$)** on unseen pairs (beating orderless `sym_sum_pair` `0.3408` and binary projections `0.0020`), **`0.965–1.000` on 2-step unobserved witness compositions**, **`0.854–1.000` on inverse queries**, and **`0.998–1.000` on Track 1c+2b conjunctive ternary CSPs** using only `121` on-demand pair nodes (**`8,666×` fewer** than $N^2$), while confirming both honest boundaries (`T4_decomposable`: `1.000` binary F1 with `0` pair nodes; `T5_episodic_random`: `0.001` unseen extrapolation vs. `1.000` sparse observed-event storage).
- **Step 3 / Track 1b confirmation update (2026-11-29):** Guided bounded-space backtracking, zero-shot held-out operators, Minton utility macros, auto-discovered quotient hierarchies, Track 1c+1b intensional goals, and noisy-hop safety at $L = 8\text{–}20$ across fresh W1 `RoomsGrid-1024` (`561–565`, `1.73 h` GPU) and fresh W2a/W2b (`556–560`, `61.8 min` CPU total; [pilot](memory-interface-v6-track1b-pilot.md), [contract and results](memory-interface-v6-track1b-contract.md)) returned **`REJECTED`** (`9/14` pre-committed sub-bars passed), uncovering a critical long-horizon architectural lesson: self-supervised DeepCubeA DAVI (`0.662 MB`, `−65%` to `−89%` MAE vs. HER) powered **`11.7×`–`16.2×` speedups** and **`5.8×`–`15.3×` peak-RAM reductions** over uninformed `bidir_pohl` (plus `0.00` dense materializations & `6.38×` speedup on Track 1c+1b intensional goals, `5/5` auto-discovered `same_room` quotient with split-room backtracking recovery `0.420 → 0.920`, textbook Minton macro pruning, and `0.33×` expander negative control), **but** at $L = 16\text{–}20$ shortest-path search adversarially amplified just `2–4` false `f = 0.8` diagonal wall-crossing edges (`0.05%` FP at `0.9979` F1) into `13.0%` invalid paths for uninformed `bidir_pohl` and `5.3–8.0%` for guided/hierarchical search (`R1.6`, `R2.4`, `R3.1`). Meanwhile, the Q4b margin-cost penalty (`1 + β softplus(τ − m)`) proved the exact cure on even noisier graphs—slashing false proofs **`92.7%`** on unchecked `D_512` (`valid 0.012 → 0.912`) and **`95.1%`** on `W1 f = 0.20` (`inv 0.547 → 0.027`)—establishing that long-horizon neural planning requires margin-weighted costs even at `0.998` single-hop F1. A targeted zero-retraining [recovery follow-up](memory-interface-v6-track1b-recovery-followup.md) (`32.5 min` CPU on the saved checkpoints) confirmed both fixes: cross-head self-checks rejected `28/30` (`93.3%`) ghost edges with `0` true edges lost (lifting `Q3b` split-room recovery to `0.984`), confidence-priced `WA*` hit **`1.000` first-try valid (`0` bumps)** on `W1 f = 0.8`, online bump-and-replan with blocked-edge nogoods hit **`1.000` (`300/300`)** for both `WA*` and `IDA*-TT` at `+1–3%` checks (`0.037` bumps/query persistent), and combining margin costs + persistent nogoods hit **`1.000` (`250/250`)** even on noisy unchecked `D_512 raw` (`0.176` bumps/query).
- **Step 3 / Track 3 confirmation update (2026-11-29):** Multi-factor sensory-to-core boundary test across 4 unaligned 3-sense worlds (`W1_F1_count`, `W2_F2_ord_ord`, `W3_F2_ord_cat`, `W4_F3_mixed`, $d = 64$, `15` frozen arms $\times$ `5` fresh seeds `566–570` = `300` fits + bit-exact repeat, `44.13 min` CPU, `0` GPU; [pilot](memory-interface-v6-track3-pilot.md), [contract and results](memory-interface-v6-track3-contract.md)) returned **`PARTIAL`** (`4/8` sub-bars PASS; **`R1` PASS `3/3`**, `R3.1` PASS, `bit_exact = True`), decisively retiring `sparse48` from multi-factor sensory boundaries while revealing a simpler zero-SVD winner:
  - **`sparse48` / disrupted sparse fan-in fails multi-factor non-ordinal & $F = 3$ transfer (`R1` `3/3` PASS):** `shared_rigl_k1` hit `1.000` on `5/5` seeds at $F = 1$ (`W1`), but starved the cyclic `kind` factor on **`5/5` fresh seeds** in `W3` and `W4` (`idAw ≈ 0.500`, `exW = 0.162 / 0.170`), while `shared_rigl_k2` restored fit (`1.000`) at the cost of destroying cross-sense transfer (`exW = 0.021–0.054`).
  - **Zero-SVD Frobenius L2 on `v6`-style bilinear operators (`bilinear_ops_frob_lam0.005`, Theorem B1 nullspace annihilation) wins multi-factor transfer:** raw `bilinear_ops` collapsed (`exW = 0.000–0.031`, `rC = 29–50`, `R3.1` PASS) and all MLP arms collapsed on `W4` (`exW ≤ 0.170`), whereas `bilinear_ops_frob_lam0.005` beat both SVD `bilinear_ops_nuc_lam0.005` and axis-aligned `bilinear_ops_gl_lam0.005` on multi-factor worlds—achieving **`0.915`** (`W2`), **`1.000` on `5/5` fresh seeds (`W3`)**, and **`0.916`** (`W4`, `3/5` perfect `1.000`, `idAw = 1.000` on `20/20` world-seed pairs vs. `0.507` for `fixed_topo_oracle`); only tiny 1-factor $N = 12$ `W1` exposed a $K = 4$ piecewise-curve limit (`exW = 0.320`, failing `R3.2`/`R3.3`).
  - **Replay-free frozen-core docking follow-up (`571–575`, `16.07 min` CPU, `bit_exact = True`; [report](memory-interface-v6-track3-docking-followup.md)):** freezing the L2-regularized Phase-1 core during Phase 2 (`0.000` `(A, B)` drift, zero replay, `3.4×–6.6×` faster Phase 2) completely closed `W1_F1_count` (`0.240 → 1.000` on `5/5` seeds, `rA = 3.3 / rC = 3.4`), confirmed Phase-1 L2 is still required when frozen (`dock_raw_lam0` leaked `rC = 17–27`), showed `v6`-faithful factorized `(B, cf, cb)` L2 + annealed branch noise (`dock_fac_tau3_noise`) matched replay on `W3` (`0.931` vs. `0.939`, `CuntWw = 0.982`), and isolated the remaining frozen-docking gap on `W2`/`W4` (`0.73–0.75` vs. `0.93` replay) strictly to Phase-2 non-convex `E_C` local minima (`Canc = 0.85–0.90`, `rA ≈ rC`) rather than nullspace leak.

- **Post-`v6` closure confirmation (`v3_margin_pos` + `margin_bidir` + `C5` + `Track 1c` soft BP on fresh seeds `576–580`, `f = 0.05`; 2026-11-30):** Trained 5 fresh `f = 0.05` `views3` + `base` checkpoints (`1.92 h` GPU on GTX 1650 + `3.98 min` CPU eval; [contract and results](memory-interface-v6-f05-margin-contract.md)). Strictly under the pre-committed family-label bars, the contract returned **`REJECTED` (`9/18` sub-bars)**—uncovering a crucial 51-row `views3` variance limit alongside a `1.0000`-AUROC gate confirmation: while `views3` again beat `base` on **`5/5` seeds** (`0.812` vs. `0.675`, `10/10` total across `556–560` & `576–580`), it failed to learn `3/10` `perm/set` union relations (`s576 r12: 0.410`, `s578 r17: 0.171`, `s580 r12: 0.146`), which pulled down family-proxy `perm` retention (`R1.3`), `B4 d2/d3` solvability (`R2.1/R2.2`), `mitm_oe_orig` (`R3.2`: `0.831`), and `Track 1c` soft BP on `s578/s580` (`R4`: `0.927` `soft_bp_decimate` / `0.954` `hard_then_soft_bp`). Crucially, **`v3_margin_pos` ($\tau = 2.71$, live `m_probe = 256`, `1.73 s`/ckpt, `0` `B2-inter` misses)** still passed **R1.1/R1.2/R1.4/R1.5** on family labels (`0.969` vs. `0.862` `base_margin_pos` / `0.892` `rel_piou_top2`, `99.88%` mixed FP red) and achieved **exact `1.0000` empirical AUROC (`129/130` = `99.23%`, `57/57` recall)** against actual per-relation learnedness (`≥ 0.60`), **correctly abstaining on all `3/3` unlearned `perm/set` relations** with only `1/73` genuine FP (`s580 r7`, `mpos = 3.082`). Downstream, **`margin_bidir` (`R2.4`: `d4` `0.806` valid, `−0.291` fp, `4/5` seeds `≥ 0.75`)**, **`mitm_mdl` (`R3.1`: `0.852` F1, `0.000` FA)**, and the pre-registered **`mitm_oe_tol80` quantization fix (`R3.3`: `0.854` F1 at $m=5$, `0.000` FA)** all confirmed on fresh seeds `576–580`.

> **Line closed (2026-11-30):** See [post-`v6` boundary checkpoint](post-v6-boundary-checkpoint.md) for the frozen relational-core specification, persistent byte budgets, retired mechanisms, honest scope limits, and handoff into the interactive-agent phases ([personal small intelligence direction](personal-small-intelligence-direction.md)).
