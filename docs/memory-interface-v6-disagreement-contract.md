# Memory interface v6: built-in peer disagreement confirmation contract (frozen; not yet run)

2026-11-29. Follows the [built-in peer disagreement pilot](memory-interface-v6-disagreement-pilot.md) (seed 520,
where both `views3` and `peer-ind` passed screening at `0.867` 51-row perm mean vs. `0.698` for `base` and `0.774 /
0.852` for historical `plain-co fallback / sum`, with `0.000` drop at `f = 0.8`) and its external review (which
identified the unbounded-logit `B2-inter` gap on `views3/poe3` and proposed the exact-`B2-inter` `linPoE-mix` readout).

The user approved running the **3-arm confirmation** (`base`, `views3`, `peer-ind`) on fresh seeds **`556–560`**
(retiring the co-trained `Snap` module and standardising on `CompiledView` + `B2-inter`) to settle the permanent core
architecture before Step 3 ([architecture and next directions §5](architecture-and-next-directions.md#5-practical-sequence-once-interface-contract-finishes)).
Everything below is fixed before running.

Evidence tags follow repository convention ([literature review](literature-review.md)): **[read]**, **[derived]**,
**[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Question

On **5 fresh seeds (`556–560`)**, does built-in neural peer disagreement (`views3` or `peer-ind`, using compiled
`B2-inter` queries with zero `Snap` module and zero retries) confirm:
1. a systematic 51-row `perm` gain over `base` without regressing `f = 0.8` single-hop or chain accuracy, and
2. usable 51-row epistemic abstention (suppressing hallucinated edges on unlearned `parity` and `cond` relations in
   mixed 51-row chains via candidate-set IoU)?

Which arm — **`views3` (`linPoE-mix`, `3.40 MB`)**, **`peer-ind` (`peer-PoE`, `4.59 MB`)**, or **`base` (`2.30 MB`)** —
becomes the permanent Step 3 core?

---

## 2. Frozen design

- **World:** `v6` expanded set world ($n = 1{,}024$, $R = 26$, $d = 64$, $K = 4$ soft-OR bilinear branches with seeded
  annealed branch-score noise, `48,000` updates, AdamW with cosine schedule), unchanged from the pilot.
- **Fresh seeds:** **`556, 557, 558, 559, 560`**. None of these seeds has ever been read by any prior study (`543–545`
  were `v6`, `546–550` heads contract, `551–555` interface contract, `520` pilots).
- **Fractions:** `f = 0.05` (51 told rows) and `f = 0.8` (819 told rows).
- **Three arms (exact mathematical equivalence via coupled per-job execution):**
  1. **`base` (`2.30 MB`):** 1 `(lin_0, nl_0)` view pair with `LogMixture` readout (exact `v6` seeded `noise` heads).
  2. **`views3` (`3.40 MB`):** asymmetric `(lin_0, nl_0, lin_1)` routed by 3-way Fixed Share `w_3` on shared reveal
     stream `s'` (zero prequential leakage; `lin_1` has independent encoder, basis, init, noise, optimizer, and batch
     order).
     - **Primary readout (`linPoE-mix`, exact `B2-inter` 100% recall by theorem [derived]):**
       $$\ell_{\text{lin}} = \frac{w_0 \ell_{\text{lin}_0} + w_2 \ell_{\text{lin}_1}}{w_0 + w_2}, \qquad
         \ell_{\text{linPoE-mix}} = \operatorname{logit}\!\bigl((w_0 + w_2)\sigma(\ell_{\text{lin}}) + w_1 \sigma(\ell_{\text{nl}})\bigr).$$
       Exact `B2-inter` candidate set: intersect `B2-union` ($\max_{v \in \{0,1,2\}} \max_k s_{v,k} > -\log K - \varepsilon$)
       with the bounded dominant-group necessary bound (if $w_1 > \frac{1}{2}$, `nl` alone at $\log(2w_1 - 1) - \log K - \varepsilon$;
       if $w_0 + w_2 > \frac{1}{2}$, `lin_0 ∪ lin_1` at $\log(2(w_0 + w_2) - 1) - \log K - \varepsilon$).
     - **Secondary diagnostic readouts:** `poe3` ($\sum_{v=0}^2 w_{rv} \ell_v > 0$, exact via `B2-union`) and `mix3`.
  3. **`peer-ind` (`4.59 MB`):** two completely independent `(lin, nl)` peers — Peer 0 (`lin_0, nl_0`) and Peer 1
     (`lin_p1, nl_p1`, own encoders, bases, `kcode`/`kbias`, noise, optimizer, batch order, reveal-stream order, and
     own Fixed Share weights $w^{(1)}$).
     - **Primary readout (`peer-PoE`, exact `B2-inter` 100% recall by theorem [derived]):**
       $\frac{1}{2}(\ell_0 + \ell_1) > 0$, with exact candidate set $C_0(i) \cup C_1(i)$.
     - **Secondary diagnostic readouts:** `peer-veto` ($\ell_0 > 0 \land \ell_1 > 0$, exact via $C_0 \cap C_1$) and
       `peer-fallback`.
- **Coupled bit-for-bit job layout (10 GPU jobs covering all 30 arm-fits):**
  Because Peer 0 of `peer-ind` and `(lin_0, nl_0)` of `views3` are bit-for-bit identical to `base` (verified in the
  pilot smoke and full run), each `(seed, frac)` job trains:
  1. `base` (`lin_0, nl_0`, timed separately as `base_train_seconds`) alongside `views3`'s `lin_1` (updating 3-way
     `w_3` on `events0`, timed separately as `lin1_train_seconds`; `views3` cost = `base + lin1`), then
  2. Peer 1 (`lin_p1, nl_p1`, own loop, timed separately as `peer1_train_seconds`; `peer-ind` cost = `base + peer1`).
  Smoke check explicitly asserts `torch.equal` bit-for-bit identity against standalone `base`, `views3`, and `peer-ind`
  from `memory_interface_v6_disagreement_pilot.py`.
- **Seed policy:** For seed $s \in \{556..560\}$, $s' = s + 1000$:
  - `base` / Peer 0 / `views3` `(lin_0, nl_0)`: init $s' + 100j$, noise $s' + 4000 + 100j$, batch $s' + 7$, reveal $s'$;
  - `views3` `lin_1`: init $s' + 5000$, noise $s' + 9000$, batch $s' + 5007$, shared reveal $s'$;
  - `peer-ind` Peer 1: init $s' + 5000 + 100j$, noise $s' + 9000 + 100j$, batch $s' + 5007$, reveal $s' + 5000$.
  Every generator is seeded (`torch.use_deterministic_algorithms(True, warn_only=True)` on CUDA).

### Multi-hop chains & 51-row IoU-gated abstention

1. **819-row chains (`f = 0.8`):** `v3`'s 12 map chains to depth 8 and 12 set chains to depth 3, executed with
   `CompiledView` + exact `B2-inter` (0 retries, no `Snap`). Verifies depth-8 map exact, depth-3 set F1, and d1
   candidate pair checks/row.
2. **51-row pure-`perm` chains (`f = 0.05`):** 12 deterministic map chains over `perm/map` (`rels 0..3`, depth 4) and
   12 set chains over `perm/set` (`rels 12, 17`, depth 2), 128 untold starts per chain (seeded from `seed * 10 + n + 71`).
   Measures whether `views3` and `peer-ind` improve multi-hop reasoning on learned 51-row relations.
3. **51-row mixed chains with runtime IoU-gated abstention (`f = 0.05`, Step 3 safety test):** `v3`'s 12 map chains
   truncated to depth 4 and 12 set chains truncated to depth 2 (mixing learned `perm` with unlearned `parity` and `cond`
   relations; 128 starts per chain).
   - **Runtime IoU gate (zero labels, purely self-supervised from the model's own two candidate sets):**
     For any hop `(r, u)` in `views3` (`C_{lin0}(u)` vs. `C_{lin1}(u)`, applied when $w_{\text{nl}} < 0.5$) or
     `peer-ind` (`C_0(u)` vs. `C_1(u)`), compute per-hop candidate agreement
     $$\operatorname{IoU}(r, u) = \frac{|C_a(u) \cap C_b(u)|}{|C_a(u) \cup C_b(u)|}$$
     (1.0 if both empty). If $\operatorname{IoU}(r, u) < \tau_{\text{IoU}}$ with fixed pre-committed threshold
     **$\tau_{\text{IoU}} = 0.35$** *(fixed from pilot seed 520, where all unlearned families lay in `0.12–0.27` and all
     learned families lay in `0.50–1.00`)*, the hop **abstains** (returns empty set $\emptyset$ instead of emitting
     hallucinated entities).
   - Measure: (a) **hallucinated (false-positive) entities per start row** at final depth vs. `base`; (b) **abstention
     rate** on unlearned (`parity`/`cond`) vs. learned (`perm`) hops at 51 rows; (c) **false-abstention rate** at
     `f = 0.8` (checked on 819-row chains; expected near `0%`).

---

## 3. Frozen readings & pre-committed decision rule

Untold rows; cells are exact for maps and `v5` sets, F1 for `class`, `ball`, `order`.

1. **Reading 1 — `819-row non-regression & B2 exactness` (per arm):**
   - `general` holds on **≥ 4 of 5 seeds**;
   - mean over 5 seeds of `(arm − base)` is **`≥ −0.01`** in every 819-row cell (all 9 families);
   - `819`-row `B2-inter` chains achieve depth-8 map exact **`≥ 0.95`** and depth-3 set F1 **`≥ 0.95`** on **≥ 4 of 5
     seeds**, with **`0` `B2-inter` misses** (`100%` recall verified across all 5 seeds);
   - false-abstention rate of the $\tau_{\text{IoU}} = 0.35$ gate on 819-row chains is **`≤ 0.02`** (note: for
     `views3`, the `lin_0`/`lin_1` gate applies only when $w_{\text{nl}} < 0.5$, so 819-row `parity` on `nl` is never
     falsely gated).
2. **Reading 2 — `51-row perm gain` (per arm):**
   - paired mean over seeds `556–560` of `(arm − base)` on 51-row `perm` mean (`(perm/map + perm/set) / 2`) is
     **`≥ +0.03`**;
   - `arm > base` on **≥ 4 of 5 seeds**.
3. **Reading 3 — `51-row epistemic abstention` (Step 3 safety reading, per arm):**
   - IoU-gated ($\tau_{\text{IoU}} = 0.35$) mixed 51-row chains reduce mean false-positive entities per start row by
     **`≥ 70%`** relative to `base` (average of map depth-4 and set depth-2 FP reduction);
   - IoU-gated pure-`perm` 51-row chains retain **`≥ 85%`** of the arm's ungated pure-`perm` chain accuracy (average of
     map depth-4 exact and set depth-2 F1).

An arm (`views3` under **`linPoE-mix`**, or `peer-ind` under **`peer-PoE`**) is **confirmed** if Readings 1 and 2 both
hold.

**Decision rule (permanent Step 3 core):**
1. **If both `views3` and `peer-ind` are confirmed:**
   - Choose **`peer-ind`** if it passes Reading 3 AND EITHER:
     (a) leads `views3` (`linPoE-mix`) on 51-row `perm` mean by **`> +0.02`**, OR
     (b) cuts ungated unlearned 51-row `parity`/`cond` fp/row by **`> 2×`** relative to `views3` (`linPoE-mix`) while
         staying within `0.01` of `views3` on 51-row `perm` mean.
   - Otherwise choose **`views3` (`linPoE-mix`)**, the cheaper arm (`3.40 MB` vs. `4.59 MB`).
2. **If only one arm is confirmed:** choose that arm.
3. **If neither is confirmed:** keep **`base`** (`CompiledView` + `B2-inter`, `2.30 MB`) as the Step 3 core.

**Diagnostics (recorded, do not decide):**
- `views3/poe3` and `views3/mix3`; `peer-ind/peer-veto` and `peer-ind/peer-fallback`;
- per-relation `w_nl` on `perm/set` (`rels 12, 17`) at 51 rows (checking how often `base` collapses onto `nl` vs.
  `views3` and `peer-ind`);
- within-`perm` row-level error-detection AUROC (`U_max` vs. single-head margin/entropy);
- `B2-inter` candidate counts $|C(i)|$ at both `f = 0.05` and `f = 0.8`.

**Expected [hypothesis]:**
- Reading 1 holds on 5/5 seeds for all three arms (`0` `B2-inter` misses, `1.000` maps / `2.00` unions at 819).
- Both `views3` (`linPoE-mix`) and `peer-ind` (`peer-PoE`) confirm Reading 2 (`+0.05` to `+0.12` mean gain on 51-row
  `perm`, narrower than seed 520's `+0.170` because not every seed has a `base` routing collapse, but still clearly
  above `+0.03` on ≥ 4/5 seeds).
- `peer-ind` passes Reading 3 cleanly AND cuts ungated unlearned 51-row fp/row by `~3×` relative to `views3/linPoE-mix`
  (on seed 520: `2.07` vs. `6.54`, ratio `3.16×`), which under Decision Rule 1(b) would select **`peer-ind`** if their
  51-row `perm` accuracies stay within `0.01`; if `views3/linPoE-mix` leads `peer-ind` by `> 0.01` on `perm` (or if
  their ungated unlearned FP ratio is `≤ 2×`), **`views3` (`linPoE-mix`)** wins as the cheaper arm.

---

## 4. Prior work & scaling

Prior work is identical to the [disagreement pilot](memory-interface-v6-disagreement-pilot.md#4-prior-work) and
[prior work](prior-work.md#principled-peer-disagreement-poe-bagging-and-unlabelled-diversity-2026-11-28) (Hinton 2002
PoE, Lakshminarayanan et al. 2017 Deep Ensembles, Fagin's TA / WAND safe threshold pruning for `B2-inter`). The
runtime candidate-IoU abstention gate is selective prediction / rejection via ensemble agreement (Chow 1970; Geifman &
El-Yaniv 2017 **[familiar]**). Nothing here is new as a method; this contract confirms seed-520 pilot results on 5
fresh seeds.

Scaling is unchanged from [pilot §5](memory-interface-v6-disagreement-pilot.md#5-scaling): `base` `2.30 MB` (`1.0×`),
`views3` `3.40 MB` (`1.48×`), `peer-ind` `4.59 MB` (`1.99×`); `B2-inter` candidate verification and runtime IoU gating
scale with candidate count $|C(i)|$ rather than $n$ when paired with an index at larger $n$.

---

## 5. Computation

- **10 coupled GPU jobs** (covering all 3 arms × 2 fractions × 5 seeds = 30 arm-fits), 2 workers on GTX 1650 (4 GB),
  `float32` parameters, `float64` `LogMixture` / `PoE`.
- **Pilot timing measurements (GTX 1650, 2 workers, seed 520):**
  - `base`: `1,636 s` (`f = 0.05`) / `2,135 s` (`f = 0.8`);
  - `views3`: `2,669 s` (`f = 0.05`) / `3,240 s` (`f = 0.8`);
  - `peer-ind` Peer 1 (same as `base`): `1,636 s` / `2,135 s`.
- **Estimate:** ~`4,300 s` per `f = 0.05` coupled job and ~`5,400 s` per `f = 0.8` coupled job across 5 waves of 2
  workers → **~6.5–7.0 hours wall** (saving ~5–6 hours vs. training 30 uncoupled fits, with bit-for-bit identical
  parameters and separate per-subfit timing).
- **Reports:**
  - Scientific JSON: `reports/memory-interface-v6-disagreement-contract.json.gz`
  - Runtime JSON: `reports/memory-interface-v6-disagreement-contract-runtime.json`
- **Inherited selection cost:** `memory-interface-v6-disagreement-pilot` (`12,880 s` wall, `24,223` worker CPU s),
  `memory-interface-v6-checkpoint-diagnostics` (`668 s` CPU), `memory-interface-v6-51row-decomp` (`9.6 s` CPU), plus
  earlier `v1–v6` costs recorded in their reports.
