# Memory interface v6: built-in peer disagreement confirmation contract (frozen; results below)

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

---

## Results (ran 2026-11-29)

- **Run:** `NFI_DEVICE=cuda EV_WORKERS=2 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_disagreement_contract`
- **Hardware & timing:** NVIDIA GeForce GTX 1650 (4 GB), 2 workers, **`23,526.6 s` wall (`6.54 h`)**, `45,203.9` worker
  CPU s (`304–306 MiB` peak CUDA memory per worker, `4.25–4.28 GiB` peak RSS).
- **Provenance:** executed on frozen revision `6e4c8c2846ae49c466f3f802bb34c808b9c771f4`. `runner_sha256` matches
  `experiments/memory_interface_v6_disagreement_contract.py` at `6e4c8c2`, and `contract_sha256` matches the frozen
  pre-run `docs/memory-interface-v6-disagreement-contract.md` at `6e4c8c2` (appending this `## Results` section in
  subsequent commits changes the document's hash relative to `6e4c8c2`). Note on `dirty_including_untracked: true`
  in `-runtime.json`: the runner writes `reports/memory-interface-v6-disagreement-contract.json.gz` before invoking
  `git status --porcelain`, which guarantees `true` even on a clean checkout; however, the recorded boolean alone
  cannot retrospectively prove that no other untracked or modified files were present during the run. Uncompressed
  scientific JSON SHA-256: `8b4c920400d567c8546953ba511cbb7aa51f310d2023a3cabc492791432b207a`. All 10/10 checkpoints
  in `runs/memory-interface-v6-disagreement-contract/states/` verified against their recorded SHA-256s.
- **Reports:** [scientific JSON](../reports/memory-interface-v6-disagreement-contract.json.gz),
  [runtime JSON](../reports/memory-interface-v6-disagreement-contract-runtime.json).

### Decision

**`views3` (`linPoE-mix`, `3.40 MB`) — only arm confirmed** (Decision Rule 2).

`views3` passes Readings 1 and 2 decisively: `5/5` seeds `general`, `40/40` unions at `f = 0.8`, `1.0000` depth-8 map
and depth-3 set `B2-inter` chains with `0` misses across all `4.39M` positives, and a **`+0.1495`** paired gain over
`base` on 51-row `perm` (`0.7709 → 0.9204`), winning **`5/5` fresh seeds** (`+0.056` to `+0.244`). `peer-ind`
(`peer-PoE`, `4.59 MB`) passes Reading 1 cleanly (`5/5` `general`, `40/40` unions, `0` false abstentions at `f = 0.8`)
but **fails Reading 2** (`+0.0246` paired mean gain `< +0.03`, winning only `3/5` seeds). Neither arm passes Reading 3
because per-row IoU gating ($\tau_{\text{IoU}} = 0.35$) over-abstains across multi-hop `perm` chains.

`views3` (`lin_0, nl, lin_1` with 3-way Fixed Share and exact-`B2-inter` `linPoE-mix` readout, `3.40 MB`, zero `Snap`)
becomes the permanent Step 3 core.

### Frozen readings summary (fresh seeds `556–560`)

| Reading | `base` (`mix`, `2.30 MB`) | **`views3` (`linPoE-mix`, `3.40 MB`)** | `peer-ind` (`peer-PoE`, `4.59 MB`) |
|---|---:|---:|---:|
| **R1: `general` seeds** (bar `≥ 4/5`) | `4/5` (`s559` fails: `perm/set` F1 `0.454`) | **`5/5`** | **`5/5`** |
| **R1: 819 chains pass** (bar `≥ 4/5`) | `5/5` (`1.0000 / 1.0000`) | **`5/5`** (`1.0000 / 1.0000`) | **`5/5`** (`1.0000 / 1.0000`) |
| **R1: min 819 mean diff vs. `base`** (bar `≥ −0.01`) | `0.0000` | **`−2.5e-8`** (`0.0000`) | **`0.0000`** |
| **R1: `B2-inter` misses (`f = 0.05 + 0.8`)** (bar `0`) | `0 / 4,387,288` | **`0 / 4,385,858`** | **`0 / 4,360,177`** |
| **R1: 819 false-abstain rate ($\tau = 0.35$)** (bar `≤ 0.02`) | `0.0000` | **`0.0128`** (`0.0000` on `4/5` seeds) | **`0.0000`** |
| **R1 pass** | yes | **yes** | **yes** |
| **R2: 51-row `perm` mean** | `0.7709` | **`0.9204`** | `0.7955` |
| **R2: per-seed `556–560`** | `0.645, 0.880, 0.829, 0.670, 0.830` | **`0.879, 0.936, 0.960, 0.914, 0.913`** | `0.812, 0.910, 0.908, 0.548, 0.799` |
| **R2: gain vs. `base` (wins/5)** (bar `≥ +0.03`, `≥ 4/5`) | `0.0000` (`0/5`) | **`+0.1495`** (`5/5`: `+0.234, +0.056, +0.130, +0.244, +0.083`) | `+0.0246` (`3/5`: `+0.167, +0.030, +0.079, −0.122, −0.031`) |
| **R2 pass** | — | **yes** | **no** |
| **Confirmed (R1 ∧ R2)** | — | **YES** | **no** |
| **R3: mixed 51-row chain FP reduction** (bar `≥ 70%`) | — | **`94.0%`** (pass) | **`99.2%`** (pass) |
| **R3: pure-`perm` 51-row chain retention** (bar `≥ 85%`) | — | `47.2%` (fail) | `40.3%` (fail) |
| **R3 pass** | — | **no** | **no** |
| **Ungated unlearned 51-row fp/row** | `4.75` | `4.61` (`linPoE-mix`) / `2.51` (`poe3`) | `1.48` (`peer-PoE`) / `0.63` (`peer-veto`) |

### Per-family 5-seed means (untold rows)

At **`f = 0.05` (51 told rows)**:

| Arm / readout | `perm/m` | `perm/s` | `perm` mean | `par/m` | `par/s` | `cond/m` | `cond/s` | `class` | `ball` | `order` | unl fp/row |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` / `mix` *(primary)* | `0.861` | `0.680` | `0.7709` | `0.017` | `0.000` | `0.168` | `0.003` | `0.989` | `1.000` | `0.991` | `4.75` |
| `base` / `poe_views` *(diag)* | `0.874` | `0.689` | `0.7813` | `0.022` | `0.001` | `0.177` | `0.004` | `0.990` | `1.000` | `0.992` | `1.91` |
| **`views3` / `linPoE-mix`** *(primary)* | **`0.943`** | **`0.898`** | **`0.9204`** | `0.025` | `0.000` | **`0.266`** | `0.006` | `0.989` | `1.000` | `0.994` | `4.61` |
| `views3` / `mix3` *(diag)* | `0.938` | `0.899` | `0.9182` | `0.023` | `0.000` | `0.258` | `0.006` | `0.989` | `1.000` | `0.993` | `4.98` |
| `views3` / `poe3` *(diag)* | `0.946` | `0.911` | `0.9284` | `0.030` | `0.001` | `0.268` | `0.007` | `0.989` | `1.000` | `0.993` | `2.51` |
| `peer-ind` / `peer-PoE` *(primary)* | `0.955` | `0.636` | `0.7955` | `0.028` | `0.001` | `0.234` | `0.003` | `1.000` | `1.000` | `0.994` | `1.48` |
| `peer-ind` / `peer-fallback` *(diag)* | `0.971` | `0.560` | `0.7652` | `0.038` | `0.001` | `0.292` | `0.004` | `0.990` | `1.000` | `0.989` | `0.96` |
| `peer-ind` / `peer-veto` *(diag)* | `0.917` | `0.530` | `0.7234` | `0.022` | `0.001` | `0.205` | `0.004` | `0.990` | `1.000` | `0.989` | `0.63` |
| `peer-ind` / `peer1` *(diag, alone)* | `0.910` | `0.457` | `0.6832` | `0.018` | `0.000` | `0.206` | `0.002` | `1.000` | `1.000` | `0.990` | `6.29` |

At **`f = 0.8` (819 told rows)**: every arm reads `1.000` across all 9 families except `parity/set` `0.999` on `base`
and `views3` (`1.000` on `peer-ind`); all three arms pass **`40/40` unions** (`≥ 0.95`, minimum union exact `0.990` on
`s558 rel 15` for `base`/`views3`, `1.000` for `peer-ind`).

### Why `views3` won all 5 seeds while `peer-ind` failed Reading 2

The mechanism is visible in the per-seed `perm/set` (`rels 12, 17`) routing weights at 51 rows:

| Seed | `base` `perm/m / perm/s` | `base` `w_nl[12, 17]` | `views3` `linPoE-mix` | `views3` `w_nl[12, 17]` | `peer-ind` `peer-PoE` | `peer1` alone (`p1 w_nl[12, 17]`) |
|---|---|---|---|---|---|---|
| `556` | `0.812 / 0.478` | `0.932, 0.056` | **`0.932 / 0.827`** | `0.027, 0.047` | `0.929 / 0.695` | `0.893 / 0.698` (`0.012, 0.022`) |
| `557` | `0.940 / 0.820` | `0.040, 0.013` | **`0.948 / 0.924`** | `0.027, 0.009` | `0.987 / 0.834` | `0.976 / 0.502` (`0.243, 0.030`) |
| `558` | `0.795 / 0.863` | `0.024, 0.022` | **`0.959 / 0.961`** | `0.016, 0.015` | `0.928 / 0.888` | `0.824 / 0.559` (`0.025, 0.112`) |
| `559` | `0.874 / 0.466` *(F1 `0.454`)* | `0.053, 0.310` | **`0.899 / 0.929`** | `0.036, 0.013` | `0.957 / 0.139` | `0.911 / 0.088` (`0.972, 0.032`) |
| `560` | `0.884 / 0.776` | `0.049, 0.028` | **`0.977 / 0.849`** | `0.011, 0.020` | `0.973 / 0.624` | `0.945 / 0.437` (`0.035, 0.062`) |

1. **`views3` eliminates the `lin → nl` routing collapse completely:** across all `10/10` `(seed, perm/set)` pairs,
   `views3` held `w_nl ≤ 0.047` (vs. `base` collapsing to `w_nl = 0.932` on `s556 rel 12` and `0.310` on `s559 rel 17`).
   Because two independent linear views (`lin_0, lin_1`) compete alongside `nl` inside a **single 3-way prequential
   Fixed Share router**, whenever one linear view stumbles early on a 2-branch `perm/set`, Fixed Share shifts weight to
   the *other* linear view rather than panicking into `nl`. Even on seeds where `base` did *not* collapse (`557, 558,
   560`), `views3` gained `+0.056` to `+0.130` by combining the two linear views in logit space.
2. **Equal-weight `peer-PoE` is vulnerable to a collapsed peer:** `peer-ind` combines Peer 0 and Peer 1 with fixed
   `0.5 / 0.5` weights. When Peer 1 collapsed onto `nl` on `s559` (`p1 w_nl[12] = 0.972`, `perm/set = 0.088`) or
   stumbled on `s560` (`perm/set = 0.437`), fixed 50/50 averaging let Peer 1 veto Peer 0's true positives (`s559`
   `perm/set` dropped from `0.466` to `0.139`, pulling `peer-ind` `−0.122` below `base`). On `perm/map` alone — where
   neither peer collapsed — `peer-ind` actually edged out `views3` (`0.955` vs. `0.943`).

### Multi-hop chains, `B2-inter`, and Reading 3 diagnosis

**819-row chains (`f = 0.8`, 5-seed mean, zero retries, no `Snap`):**

| Arm (`B2-inter` readout) | map d8 exact | set d3 F1 | d1 checks (map / set) | `B2` `parity` cand (map / set) | 819 IoU-gated abstain |
|---|---:|---:|---:|---:|---:|
| `base` (`mix`) | `1.0000` | `1.0000` | `1.00 / 2.00` | `1.00 / 2.00` | — |
| **`views3` (`linPoE-mix`)** | **`1.0000`** | **`1.0000`** | **`1.02 / 2.12`** | **`1.08 / 2.00`** | `0.0128` (`0.0000` on `4/5` seeds) |
| `peer-ind` (`peer-PoE`) | `1.0000` | `1.0000` | `1.00 / 2.00` | `1.00 / 2.01` | `0.0000` |

Note on `views3`'s `0.0128` 819-row false abstention: `4/5` seeds had `0.0000`; all false abstentions occurred on
`s557` (`0.051` map / `0.077` set), specifically on `r5` (`w = [0.490, 0.451, 0.059]`) and `r14`
(`w = [0.875, 0.115, 0.010]`), where `lin_0` solved the relation while `lin_1` had near-zero Fixed Share weight yet
still participated unweighted in `IoU(C_{lin0}, C_{lin1})`.

**51-row chains (`f = 0.05`, 5-seed mean):**

| Arm & mode | pure-`perm` map d4 exact (fp) | pure-`perm` set d2 F1 (fp) | mixed map d4 fp (ab_l / ab_u) | mixed set d2 fp (ab_l / ab_u) |
|---|---:|---:|---:|---:|
| `base` ungated | `0.561` (`0.82`) | `0.700` (`2.95`) | `5.05` (`0.00 / 0.00`) | `18.88` (`0.00 / 0.00`) |
| **`views3` ungated** | **`0.785`** (`0.25`) | **`0.929`** (`0.48`) | `3.98` (`0.00 / 0.00`) | `19.98` (`0.00 / 0.00`) |
| `views3` IoU-gated ($\tau=0.35$) | `0.283` (`0.05`) | `0.554` (`0.09`) | **`0.06`** (`0.27 / 0.75`) | **`1.10`** (`0.29 / 0.72`) |
| `peer-ind` ungated | `0.819` (`0.13`) | `0.713` (`1.11`) | `0.75` (`0.00 / 0.00`) | `4.88` (`0.00 / 0.00`) |
| `peer-ind` IoU-gated ($\tau=0.35$) | `0.302` (`0.04`) | `0.371` (`0.11`) | **`0.05`** (`0.25 / 0.75`) | **`0.04`** (`0.55 / 0.95`) |

Two clear findings for Step 3:
1. **Huge ungated 51-row multi-hop gain for `views3`:** without any gating, `views3` lifts 51-row pure-`perm` chains
   from `0.561 → 0.785` (`+0.224`, map depth 4) and `0.700 → 0.929` (`+0.229`, set depth 2 F1), cutting pure-`perm`
   chain FPs `3.3×` (`0.82 → 0.25`) and `6.1×` (`2.95 → 0.48`).
2. **Why Reading 3 failed (per-row hop compounding):** Per-row IoU gating at $\tau = 0.35$ slashed mixed 51-row chain
   FPs by **`94.0%`** (`views3`) and **`99.2%`** (`peer-ind`), passing the `≥ 70%` FP bar easily. However, per-row
   candidate IoU abstained on `26–37%` of individual learned `perm` hops (`views3`), and compounding
   `(1 − 0.26)^4 ≈ 0.30` across 4 hops reduced pure-`perm` retention to `47.2%` (`peer-ind`: `40.3%`, bar `≥ 85%`).
   - **Family-averaged candidate IoU (`views3` `candidate_iou_lin`, 5-seed mean `[per-seed min, max]`):** learned
     families `perm/map = 0.693 [0.648, 0.768]`, `perm/set = 0.561 [0.364, 0.759]`, `class = 0.981 [0.922, 1.000]`,
     `ball = 1.000 [1.000, 1.000]`, `order = 0.957 [0.937, 0.968]` vs. unlearned families `parity/map = 0.146
     [0.105, 0.184]`, `parity/set = 0.133 [0.123, 0.140]`, `cond/map = 0.240 [0.176, 0.310]`, `cond/set = 0.128
     [0.101, 0.153]`. Note that these are **family averages**, not per-relation values: `perm/set` dips to `0.364` on
     `s556` while `cond/map` reaches `0.310` on `s559`, so individual relations can overlap even though family means
     are separated.
   - **Row-level probability disagreement AUROC (`peer_u_max` vs. single-head negative margin, 5-seed mean):**
     separating unlearned vs. learned rows (`unlearned_vs_learned_auroc_diagnostic`, row-level probability
     disagreement — *not* relation-level candidate IoU) reaches **`0.929`** on `views3` (vs. `0.871` single-head
     negative margin; `peer-ind`: `0.845` vs. `0.819`). Within-`perm` row-level error-detection AUROC: `views3`
     `0.810 / 0.779` (margin `0.805 / 0.893`); `peer-ind` `0.898 / 0.811` (margin `0.525 / 0.547`).
   - **[hypothesis] Untested Step 3 follow-up:** aggregating disagreement at the **relation level** (e.g., per-relation
     mean candidate IoU or mean `U_max`) might avoid multi-hop compounding while preserving FP suppression, but this is
     **untested**: per-relation overlap across seeds and gated-chain accuracy/retention would need to be evaluated
     explicitly before adopting relation-level gating as a remedy.

### Prediction check vs. frozen hypotheses

- **Reading 1 (`5/5` seeds, `0` `B2-inter` misses, `1.000` 819-row chains):** confirmed for `views3` and `peer-ind`
  (`base` unexpectedly missed `general` on `s559` with `perm/set` F1 `0.454`, scoring `4/5` rather than `5/5`).
- **Reading 2:** `views3` **exceeded** the predicted `+0.05` to `+0.12` band (`+0.1495`, `5/5` wins). `peer-ind`
  **refuted** the hypothesis that equal-weight `peer-PoE` would confirm reliably (`+0.0246`, `3/5` wins) because a
  single collapsed peer vetoes the good peer under fixed 50/50 averaging.
- **Reading 3:** the FP-reduction prediction held (`94.0%` / `99.2%`), while per-row hop retention failed (`47.2%` /
  `40.3%` vs. `≥ 85%`) due to multi-hop compounding of per-row abstentions.

### Measured computation breakdown

10 coupled GPU jobs on NVIDIA GeForce GTX 1650 (2 workers, `48,000` updates per subfit):

| Fraction | `views3` stage (`base + lin1`, combined) wall | `peer1` stage (standalone 2-view fit) wall | `eval` wall | Coupled job total wall |
|---|---:|---:|---:|---:|
| `f = 0.05` (5 seeds) | `2,474 s` (`2,324–2,651 s`) | `1,633 s` (`1,490–1,706 s`) | `11.2 s` | `4,118 s` (`4,042–4,274 s`) |
| `f = 0.8` (5 seeds) | `3,124 s` (`2,027–3,417 s`*) | `1,783 s` (`894–2,111 s`*) | `11.3 s` | `4,919 s` (`2,931–5,532 s`*) |

\*Seed `560` at `f = 0.8` ran unshared at the tail of the 2-worker queue (`2,027 s` `views3`, `894 s` `peer1`, `2,931 s`
total). **Measured confirmation cost:** total wall **`23,526.6 s` (`6.54 h`)**, `45,203.9` worker CPU s, matching the
`6.5–7.0 h` pre-run estimate.

**Comparative arm-cost estimates (not directly measured as standalone runs here):** This confirmation run timed the
combined `views3` stage (`base + lin1`) and a separate 2-view `peer1` stage under varying 2-worker GPU contention; it
did not time `base` separately inside `views3_stage` or run standalone uncoupled `views3` / `peer-ind` arms. Treating
`peer1_stage` as a proxy for standalone `base` (assuming equal GPU contention across stages, which does not hold
strictly on the tail job `s560 f = 0.8`) gives stage ratios of `1.51×` (`f = 0.05`) and `1.75×` (`f = 0.8`; `1.69×` on
the four shared `f = 0.8` seeds `556–559`), consistent with the 1-seed pilot's standalone `views3 / base` ratios
(`1.63×` / `1.52×`). Under the same equal-contention assumption (`peer-ind ≈ 2 × peer1_stage`), standalone `views3`
would save an estimated `~1.0–1.5 h` per 5-seed 2-worker run relative to standalone `peer-ind` (state size is exact:
`views3` `3.40 MB` vs. `base` `2.30 MB`, `peer-ind` `4.59 MB`, and `base + 1 Snap` `5.75 MB`).
