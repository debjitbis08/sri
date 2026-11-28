# Memory interface v6: built-in peer disagreement pilot (Option A design)

Status: **Frozen and run (2026-11-28; results below).**

Follows the [Step 2 checkpoint diagnostics](memory-interface-v6-checkpoint-diagnostics.md) and the user's decision
to take a focused detour (Option A) testing **principled, purely neural disagreement mechanisms built into `v6`** before
starting Step 3 ([architecture and next directions §5](architecture-and-next-directions.md#5-practical-sequence-once-interface-contract-finishes)).
Probes seed **520** first; fresh seeds (`556–560`) are held back for a confirmation contract only if a mechanism meets
the promotion rule below.

Evidence tags follow repository convention ([literature review](literature-review.md)): **[read]**, **[derived]**,
**[search summary]**, **[familiar]**, **[hypothesis]**.

---

## 1. Motivation: recorded 51-row decomposition, root cause, and Step 3 abstention

Before designing any new training arm, we ran a recorded zero-training diagnostic on the 5 frozen `f = 0.05` contract
checkpoints (`seeds 551–555`; script: `experiments/memory_interface_v6_51row_decomp.py`; report:
`reports/memory-interface-v6-51row-decomp.json`, runtime: `-runtime.json`, `9.60 s` wall / `13.97 s` CPU) to test
whether cheaper zero-training fixes — **view-level Product of Experts (`poe_views`)**, **`lin`-only reads**, or
**scalar threshold calibration (`l > tau`, both leave-one-seed-out LOSO and per-seed oracle)** — already close the
gap to `plain-co` and `noisy-co` **[read]**:

| method (5-seed mean at `f = 0.05`, untold) | `perm/map` exact | `perm/map` fp / fn | `perm/set` exact | `perm/set` fp / fn | `cond/map` exact | `cond/map` fp / fn |
|---|---:|---:|---:|---:|---:|---:|
| `heads_mix` (`LogMixture`, $\tau = 0$) | 0.8683 | 0.120 / 0.063 | 0.5312 | 0.703 / 0.496 | 0.1895 | 1.836 / 0.551 |
| `heads_lin` (`lin` view alone, $\tau = 0$) | 0.8783 | 0.148 / 0.042 | 0.5176 | 3.440 / 0.344 | 0.1863 | 2.530 / 0.516 |
| `poe_views` (`w_lin l_lin + w_nl l_nl > 0`) | 0.8841 | 0.073 / 0.069 | 0.5395 | 0.572 / 0.492 | 0.2051 | 1.072 / 0.589 |
| `heads_mix` **LOSO threshold** (`l > tau`) | 0.8859 | 0.047 / 0.082 | 0.5400 | 0.360 / 0.573 | 0.2163 | 0.728 / 0.650 |
| `heads_mix` **per-seed oracle** `tau` | 0.8927 | — | 0.5541 | — | 0.2229 | — |
| `heads_lin` **LOSO threshold** (`l > tau`) | 0.9029 | 0.050 / 0.061 | 0.5400 | 2.708 / 0.393 | 0.2195 | 1.113 / 0.634 |
| `plain_veto` (`heads_mix > 0 & snap > 0`) | 0.8988 | 0.033 / 0.080 | 0.5761 | 0.219 / 0.540 | 0.2415 | 0.373 / 0.626 |
| `plain_fallback` | **0.9134** | 0.035 / 0.063 | 0.5766 | 0.234 / 0.531 | 0.2702 | 0.526 / 0.583 |
| `noisy_fallback` | 0.9083 | 0.038 / 0.064 | **0.6288** | 0.130 / 0.503 | **0.2807** | 0.467 / 0.573 |
| `lin_veto_plain` (`heads_lin & snap_lin`) | 0.9156 | 0.040 / 0.058 | 0.5927 | 0.592 / 0.388 | 0.2498 | 0.624 / 0.584 |
| `lin_veto_noisy` (`heads_lin & snap_lin`) | 0.8498 | 0.045 / 0.120 | **0.6615** | 0.174 / 0.360 | 0.2427 | 0.464 / 0.595 |

*(`heads_mix` top-1 on `perm/map` is `0.9915`; `heads_lin` `0.9922`; `poe_views` `0.9934`.)*

**Three findings that shape this design:**
1. **Post-hoc scalar threshold calibration does not close the gap.** Even per-seed oracle thresholds cap at `0.554` on
   `perm/set` (`+0.023`) and `0.223` on `cond/map`, well below `plain_veto`/`plain_fallback` (`0.576–0.577` and
   `0.242–0.270`). *(Note: `plain_veto` `fn = 0.540` and `noisy_fallback` `fn = 0.503` have fewer FNs than LOSO
   threshold calibration `0.573`, not fewer than `heads_mix` at $\tau = 0$ `fn = 0.496`; by construction, `veto` and
   `fallback` can never reduce `heads_mix`'s FNs.)*
2. **Root cause of `heads_mix`'s 51-row `perm/set` failure (`fn = 0.496` vs. `heads_lin` `0.344`):** On 3 of 5 contract
   seeds (`s551 r=17`, `s552 r=12`, `s553 r=17`), `lin` developed high FPs (~6/row) on one `perm/set` union, which
   spiked prequential `answer_nll` and caused Fixed Share to dump weight onto memorising `nl` (`w_nl = 0.677, 0.912,
   0.715`), collapsing untold exactness on those relations to `0.010, 0.098, 0.010` **[read, contract JSON]**.
   Meanwhile Step 2 Block E showed that `sigma_0 = 2.0` branch noise at 51 rows is associated with splitting 1–2 branch
   `perm` relations across 3–4 live branches.
3. **Why disagreement matters for Step 3 beyond +0.04 on 51-row `perm`:** In `conflict-search-v1`, `97%` of search
   proofs were poisoned by hallucinated edges on untaught/unlearned relations. At 51 rows, `base` emits **`1.84`
   fp/row on unlearned `cond/map`** (and higher on `parity/set` and `cond/set`). If built-in disagreement suppresses
   false positives on unlearned 51-row relations (epistemic abstention) while keeping learned relations (`perm`,
   `class`, `ball`, `order`) accurate — at **less than `2×` cost** — it earns a permanent architectural role in Step 3.

---

## 2. Design: cost-ordered ladder of five leak-free arms on probe seed 520

All arms use the exact `v6` expanded set world ($n = 1{,}024$, $R = 26$, $d = 64$, $K = 4$ soft-OR bilinear branches,
`48,000` updates, AdamW with cosine schedule) at **`f = 0.05` (51 told rows)** and **`f = 0.8` (819 told rows)** on
probe seed **520**. **No arm uses untold source rows during training** and **no arm starves any peer below 51 told
rows** (`peer-boot` is dropped to avoid both Fixed Share label leakage and the 40-row learning cliff; `base-prec` is
dropped because $\alpha = 0.25$ BCE is asymptotically a scalar threshold shift of $\tau = \log 3 \approx 1.10$).

| Arm | Structure | Persistent state (`float32`) | Est. compute vs. `base` | What it tests |
|---|---|---:|---:|---|
| **`base`** | 1 `(lin, nl)` — exact `v6` seeded `noise` heads (`σ₀ = 2.0`, `NOISE_END = 0.5`) | `2.34 MB` (`1.00×`) | `1.0×` | Control + exact heads-only training wall/CPU time. |
| **`base-dnoise`** | `base` with **data-scaled branch noise**: $\sigma(t, r) = \sigma_{\cos}(t)\sqrt{\min(1, m_r / 819)}$ (`σ₀ = 0.50` at `m = 51`; identical to `base` at `m = 819` → **only `f = 0.05` fit needed!**) | `2.34 MB` (`1.00×`) | `1.0×` | **Cheaper `1.0×` single-peer fix:** tests whether reducing 51-row branch noise stops `lin`'s 51-row FP blow-up and `lin → nl` routing collapse without any second peer. |
| **`dual-kcode`** | Shared `(E_v, B_v)` + **second `(kcode_1, kbias_1)`** trained on `(E_v.detach(), B_v.detach())` with independent init, branch-noise seed, batch order, stream order, and own Fixed Share `w^{(1)}` | `2.45 MB` (`1.05×`, `+0.11 MB`) | `~1.25×` | **Ultra-cheap committee (`< 5%` storage):** tests whether branch-coefficient diversity on shared `(E, B)` captures 51-row FP vetoing and unlearned-relation abstention without duplicating `E` or `B`. Peer 0 is bit-for-bit identical to `base`. |
| **`views3`** | Asymmetric **$V = 3$ views: `(lin_0, lin_1, nl)`** — two fully independent `lin` views (own encoders, bases, noise, batch & stream orders) + one `nl` view, routed by 3-way Fixed Share `w` | `3.46 MB` (`1.48×`) | `~1.45×` | **Asymmetric linear committee:** fixes the `lin → nl` routing panic (Fixed Share can shift from noisy `lin_0` to generalising `lin_1` instead of memorising `nl`) and supplies two independent linear peers without paying to duplicate `nl`. |
| **`peer-ind`** | Two full independent `(lin, nl)` peers — own encoders, bases, `kcode`, `kbias`, noise, **own batch permutation & reveal-stream order**, and own Fixed Share `w^{(p)}` | `4.60 MB` (`1.97×`) | `~2.0×` | **Full symmetric benchmark:** Peer 0 is bit-for-bit identical to `base`. Tests whether duplicating `nl` as well buys extra 51-row unlearned-relation abstention (`parity`/`cond`) or accuracy beyond `dual-kcode` and `views3`. |

*(Total: **9 fits** instead of 10, because `base-dnoise` at `f = 0.8` is mathematically identical to `base` at `f = 0.8`.
Every arm retains `v6`'s exact bilinear query-key form and **100% `B2-inter` recall**: $C_0 \cap C_1$ for `veto`,
$C_0 \cup C_1$ for `PoE`/`mean`/`fallback` **[derived]**.)*

### Readouts per arm (purely neural, no symbolic rules)

- **Single-peer arms (`base`, `base-dnoise`):** `LogMixture` (standard) and view-level `PoE` (`w_lin l_lin + w_nl l_nl > 0`).
- **Two-peer arms (`dual-kcode`, `peer-ind`):**
  - `peer-mean`: $\frac{1}{2}(p_0 + p_1) > 0.5$ (additive mixture control);
  - `peer-PoE` **(primary continuous readout)**: $\frac{1}{2}(\ell_0 + \ell_1) > 0$ (Product of Experts, Hinton 2002 — can repair single-peer FNs as well as veto FPs);
  - `peer-veto`: $(\ell_0 > 0) \land (\ell_1 > 0)$ (strict conjunctive agreement);
  - `peer-fallback`: `peer-veto` where non-empty, else top-8 of `peer-PoE` accepted by `peer-PoE > 0`.
- **Asymmetric 3-view arm (`views3`: `lin_0, lin_1, nl`):**
  - `mix3`: standard 3-way `LogMixture` ($\sum_{v=0}^2 w_{rv} \sigma(\ell_v) > 0.5$);
  - `poe3` **(primary continuous readout)**: 3-way weighted `PoE` ($\sum_{v=0}^2 w_{rv} \ell_v > 0$);
  - `lin-veto-gated`: where $w_{\text{nl}} < 0.5$, require $(\ell_{\text{lin}_0} > 0) \land (\ell_{\text{lin}_1} > 0)$ (linear-committee veto), else `mix3` (for 819-row `parity` where `nl` dominates).

---

## 3. Readings, expected outcomes, and pre-committed promotion rule (seed 520)

Single-seed pilot (`seed = 520`): screens mechanisms on the probe seed; fresh seeds `556–560` are held back for
confirmation. Historical seed-520 `Snap` baselines from [snap pilot](memory-interface-v6-snap-pilot.md) (reported
like-for-like):
- `base` heads alone: `51`-row perm `0.905` map / `0.490` set (mean **`0.698`**);
- `plain-co fallback` (cannot repair head FNs): `0.933` map / `0.615` set (mean **`0.774`**);
- `plain-co sum` (top-8 log-pooling analogue of `peer-PoE`, can repair head FNs): `0.932` map / `0.773` set (mean **`0.852`**).

### Primary readings (untold rows)

1. **51-row learned-family accuracy & FP/FN:** 51-row perm mean (`(perm/map + perm/set) / 2`), individual `perm/map`,
   `perm/set`, `class`, `ball`, `order` exact/F1, and per-relation `w_nl` on `perm/set` (`rels 12, 17`).
2. **51-row epistemic abstention on unlearned relations (Step 3 safety reading):** mean fp/row on unlearned
   `parity/map`, `parity/set`, `cond/map`, `cond/set`, plus per-relation candidate IoU
   $\operatorname{IoU}(r, i) = |C_0(i) \cap C_1(i)| / |C_0(i) \cup C_1(i)|$ (for `views3`: IoU between `lin_0` and
   `lin_1`) separating learned relations (`perm`, `class`, `ball`, `order`) from unlearned ones (`parity`, `cond`).
3. **819-row generalisation (`general`):** all 9 families, all 8 unions ≥ 0.95, every cell within `0.01` of `base`.
4. **Exact compute–quality frontier:** measured training wall/CPU seconds per arm, persistent bytes, and `B2-inter`
   candidate counts $|C(i)|$.

### Secondary diagnostics (not promotion gates)

- Row-level error-detection AUROC within 51-row `perm/map` and `perm/set` using $U_{\max}(r, i) = \max_j |p_0 - p_1|$
  against `base`'s single-head margin/entropy baseline.
- `f = 0.8` disagreement calibration (sanity check) and Peer 0 vs. `base` bit-for-bit equality check.

### Expected **[hypothesis]**

- `base-dnoise` cuts 51-row `perm` FPs and reduces `lin → nl` routing collapses at `1.0×` cost, improving 51-row `perm`
  without helping unlearned-relation abstention (`parity`/`cond` FPs remain high).
- `views3` fixes the `lin → nl` routing panic on `perm/set` (including seed 520's `rel 17`, where `base` had
  `w_nl = 0.476`) at `~1.45×` compute, while matching `base` at `819`.
- `dual-kcode` tests whether `0.11 MB` of branch-coefficient diversity on shared `(E, B)` is enough to veto 51-row FPs;
  shared `(E, B)` may correlate errors more than `views3` / `peer-ind`.
- `peer-ind` gives the cleanest 51-row abstention on unlearned `parity` and `cond` (including `nl` disagreements) and
  strongest `peer-PoE` 51-row `perm` recovery, at `~2.0×` compute.

### Pre-committed promotion & winner-selection rule

An arm passes pilot screening on seed 520 if **all three** hold:
1. **819-row non-regression:** passes `general`, all 8 unions ≥ 0.95, and every 819-row cell within `0.01` of `base`;
2. **51-row gain:** improves 51-row perm mean by **≥ +0.03** over `base` (target `≥ 0.728`), AND — for multi-peer /
   `views3` arms — either cuts unlearned 51-row `parity`/`cond` mean fp/row by **≥ 50%** relative to `base` OR reaches
   within `0.01` of historical `plain-co fallback` (`0.774`; also reporting against like-for-like `plain-co sum` `0.852`).
3. **Readout selection (fixed before running):** for `dual-kcode` and `peer-ind`, use `peer-PoE` unless `peer-veto`
   leads on 51-row perm mean by `> 0.01` (or cuts unlearned `parity`/`cond` fp/row by `> 2×` at ≤ `0.01` perm cost);
   for `views3`, use `poe3` unless `lin-veto-gated` leads by `> 0.01`.
4. **Winner selection among passing arms (cheapest-first):** order by cost `base-dnoise < dual-kcode < views3 < peer-ind`.
   A pricier arm replaces a cheaper passing arm only if it leads on 51-row perm mean by **`> 0.02`** OR cuts unlearned
   `parity`/`cond` fp/row by **`> 2×`** at equal-or-better perm accuracy.

If no arm passes, drop the disagreement detour and proceed to Step 3 on `CompiledView` + `B2-inter`.

---

## 4. Prior work

Shared entries are in
[prior work](prior-work.md#principled-peer-disagreement-poe-bagging-and-unlabelled-diversity-2026-11-28).
Summary: Products of Experts (Hinton 2002 **[search summary]**), Deep Ensembles (Lakshminarayanan et al. 2017
**[familiar]**; shared-encoder correlation failure mode directly tested by `dual-kcode` vs. `views3`/`peer-ind`),
deterministic annealing / noisy gating (Rose 1998; Shazeer et al. 2017 **[familiar, prior work]**; motivating
`base-dnoise`), and cheaper baselines already checked (`memory_interface_v6_51row_decomp.py`: post-hoc LOSO/oracle
threshold calibration and view-level `PoE`). Nothing here is new as a standalone ML method; it tests cost-ordered
neural disagreement mechanisms inside `v6` while preserving exact `B2` recall.

---

## 5. Scaling

For $P$ peers (or $V$ views), $R$ relations, $K$ branches, $H$ basis matrices, dimension $d$, batch size $B$, and $n$
entities:
- **Training & storage:**
  - `base` / `base-dnoise`: `1.0×` (`2.34 MB`);
  - `dual-kcode`: `1.05×` storage (`2.45 MB`, `O(V R K H)` extra params; reuses `E_v, B_v`), `~1.25×` head compute;
  - `views3`: `1.48×` storage (`3.46 MB`), `~1.45×` training compute (3 views instead of 2);
  - `peer-ind`: linear in $P$ (`2.0×` compute, `4.60 MB` for $P = 2$).
- **Inference & abstention:** Dense scoring and per-row disagreement / IoU scale as $O(P V K n d)$ per source; under
  `B2-inter` threshold/MIPS indexing at larger $n$, verification and $|C_0 \cap C_1|/|C_0 \cup C_1|$ scale with
  candidate count $|C(i)|$ rather than $n$ (not benchmarked at large $n$ here).

---

## 6. Computation and reporting

Per [computation reporting](computation-reporting.md), deterministic scientific outputs and nondeterministic timings
are written separately:
- Scientific JSON: `reports/memory-interface-v6-disagreement-pilot.json.gz`
- Runtime JSON: `reports/memory-interface-v6-disagreement-pilot-runtime.json`

- **Hardware & budget:** **9 fits** on probe seed `520` (`base`, `dual-kcode`, `views3`, `peer-ind` × `{0.05, 0.8}` +
  `base-dnoise` × `{0.05}`), 2 workers on GTX 1650 (4 GB), `float32` parameters, `float64` `LogMixture` / `PoE`.
- **Realistic wall-time estimate:**
  - `base` (2 fits) + `base-dnoise` (1 fit): ~`3,300–4,200 s` per wave;
  - `dual-kcode` (2 fits): ~`4,200–4,800 s` per shared wave;
  - `views3` (2 fits): ~`4,800–5,500 s` per shared wave;
  - `peer-ind` (2 fits): ~`6,000–7,000 s` per shared wave;
  - **Total: ~5.5–6.5 hours wall** across 5 waves (last single fit unshared).
- **Smoke check (`EV_SMOKE=1`):** 200 updates across all 9 fits, verifying:
  - Peer 0 of `dual-kcode` and `peer-ind`, and `lin_0` of `views3`, match `base` (or `lin` of `base`) bit-for-bit;
  - `base-dnoise` uses $\sigma_0 = 2.0 \sqrt{51/819} \approx 0.499$ at `f = 0.05` and matches `base` at `f = 0.8`;
  - `dual-kcode` Peer 1 leaves `(E_v, B_v)` gradients zero (`detach` verified);
  - `B2-inter` achieves `1.000` recall (`0` misses) for `peer-veto` ($C_0 \cap C_1$) and `peer-PoE` ($C_0 \cup C_1$).
- **Seed policy:** For seed $s = 520$, $s' = s + 1000$:
  - Peer 0 (all arms) & `lin_0`/`nl` of `views3`: exact snap-pilot seeds (views $s' + 100j$, batches $s' + 7$, stream
    seed $s'$, heads noise $s' + 4000 + 100j$);
  - Peer 1 (`dual-kcode`, `peer-ind`) & `lin_1` (`views3`): independent init $s' + 5000 + 100j$, independent branch
    noise $s' + 9000 + 100j$, and **independent batch order** $s' + 5007$. For `peer-ind` (where Peer 1 shares no
    parameters or Fixed Share weights with Peer 0), Peer 1 also uses an **independent reveal-stream order** $s' + 5000$.
    For `dual-kcode` (Peer 1 reads `(E_v.detach(), B_v.detach())`) and `views3` (`lin_1` shares 3-way Fixed Share `w`),
    the reveal schedule is shared ($s'$) so every arriving row is strictly unseen by all shared parameters/views when
    scored prequentially (zero prequential leakage).

---

## Results (ran 2026-11-28)

9 fits on probe seed **520**, **12,880 s wall (3.58 h)** and `24,223` worker CPU s with 2 workers on GTX 1650 (peak
CUDA `298–306 MB`/worker), at revision `db8bd2a` (dirty: untracked smoke JSONs). Probe seed 520 only: nothing here
is confirmed until tested on fresh seeds (`556–560`).
- Scientific JSON: `reports/memory-interface-v6-disagreement-pilot.json.gz` (uncompressed SHA-256:
  `2ce71219149cf277bababdf6a7fb2194285db259db4f4ae91728f4d0caadcc8b`).
- Runtime JSON: `reports/memory-interface-v6-disagreement-pilot-runtime.json`.

### Sanity checks (all passed)

- **Bit-for-bit Peer 0 control:** `dual-kcode` Peer 0 and `peer-ind` Peer 0 matched `base` with `0.0` max discrepancy
  at both `f = 0.05` and `f = 0.8`. `base` matched the snap pilot's seed-520 seeded `noise` heads (`0.905 / 0.490` at
  51 rows; `1.000` and `8/8` unions at 819).
- **`B2-inter` recall:** `0` missed positives (`1.0000` recall) for `base` (`mix`), `base-dnoise` (`mix`),
  `dual-kcode` (`peer-veto` $C_0 \cap C_1$ and `peer-PoE` $C_0 \cup C_1$), `peer-ind` (`peer-veto` and `peer-PoE`),
  and `views3` verified against **`mix3`**. *Scope correction (2026-11-29):* `views3`'s runner checked `B2-inter`
  against `mix3`, not against `poe3`. Because `poe3` sums unbounded logits ($\sum_v w_{rv} \ell_v > 0$), `B2-major`
  does not hold as an unconditional theorem for `poe3`: checked directly on the saved `views3` checkpoints, `B2-inter`
  misses `0 / 430,375` `poe3 > 0` positives at `f = 0.8` and `16 / 434,699` at `f = 0.05` (`0.999963` recall; all 16
  on unlearned `parity`/`cond`, `0` on learned families), while `B2-union` misses `0` at both fractions. By contrast,
  `peer-ind`'s `peer-PoE` averages bounded `LogMixture` logits, so `b2_0 | b2_1` holds by theorem. For a fresh-seed
  contract, pooling `lin_0` and `lin_1` via PoE inside a bounded 2-way `LogMixture` with `nl` (`linPoE-mix`) restores
  exact `B2-inter` 100% recall by theorem (post-hoc check on `views3-f0.05`: `0 / 443,092` misses, `perm = 0.929 / 0.824`,
  `unlearn_fp = 6.54`; at `f = 0.8`: `0 / 430,375`, `1.000`). At `f = 0.8`, every arm's `B2-inter` hits exact
  ground-truth cardinality on maps (`1.00`), unions (`2.00`), `class` (`512.0`), and `ball` (`33.5`).
- **Algebraic note (`peer-mean ≡ peer-PoE` for 2 equal-weight binary peers) [derived]:** For two equal-weight
  sigmoids, $\frac{1}{2}(\sigma(\ell_0) + \sigma(\ell_1)) > \frac{1}{2} \iff \sigma(\ell_0) > \sigma(-\ell_1) \iff
  \ell_0 + \ell_1 > 0$, so `peer-mean` and `peer-PoE` give identical thresholded predictions in `dual-kcode` and
  `peer-ind`. They diverge for 3 unequal-weight views in `views3`, where `poe3` cuts `mix3`'s unlearned FPs more than
  in half (`7.65 → 3.42`) at the same `perm` accuracy.

### Primary readings (seed 520, untold rows)

| arm (chosen readout) | size | train wall `0.05 / 0.8` | 51 `perm` map | 51 `perm` set | **51 `perm` mean** | 51 `unlearn` fp/row (ratio vs `base`) | 819 `general` / unions / max drop | passes screening? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`base`** (`mix`) | `2.30 MB` | `1,636 / 2,135 s` | 0.905 | 0.490 | **0.698** | 5.89 (1.00×) | yes / 8/8 / 0.000 | control |
| **`base-dnoise`** (`mix`) | `2.30 MB` | `1,849 s` / *(same)* | **0.959** | 0.439 | 0.699 (+0.001) | 4.28 (0.73×) | yes / 8/8 / 0.000 | no |
| **`dual-kcode`** (`peer-PoE`) | `2.40 MB` | `3,208 / 3,953 s` | 0.921 | 0.537 | 0.729 (+0.031) | 5.31 (0.90×) | yes / 8/8 / 0.000 | no |
| **`views3`** (`poe3`) | `3.40 MB` | `2,669 / 3,240 s` | 0.927 | **0.807** | **0.867 (+0.170)** | 3.42 (0.58×) | yes / 8/8 / 0.000 | **yes (winner)** |
| **`peer-ind`** (`peer-PoE`) | `4.59 MB` | `3,303 / 2,181 s`* | 0.941 | 0.793 | **0.867 (+0.170)** | **2.07 (0.35×)** | yes / 8/8 / 0.000 | **yes** |
| *hist. `plain-co` (`fallback`)* | *`5.75 MB`* | *(coupled)* | *0.933* | *0.615* | *0.774 (+0.076)* | *—* | *yes / 8/8* | *reference* |
| *hist. `plain-co` (`sum`)* | *`5.75 MB`* | *(coupled)* | *0.932* | *0.773* | *0.852 (+0.155)* | *—* | *yes / 8/8* | *reference* |

*(\*`peer-ind-f0.8` ran unshared as the 9th fit, so its `2,181 s` is unshared GPU time while the other 8 fits shared the
GPU in pairs.)*

**Pre-committed decision:** Both **`views3` (`poe3`)** and **`peer-ind` (`peer-PoE`)** pass all screening gates —
beating `base` by `+0.170`, historical `plain-co fallback` (`0.774`) by `+0.093`, and like-for-like historical
`plain-co sum` (`0.852`) by `+0.015`, with `0.000` drop at `f = 0.8`. Under the cheapest-first winner rule,
**`views3` (`poe3`) is the recommended winner** (`3.40 MB`, exact tie on 51-row `perm` mean `0.8671` vs. `0.8671`;
`peer-ind`'s `1.66×` lower unlearned FPs is below the `2.0×` bar required to override a cheaper passing arm).

### Mechanistic breakdown by arm

1. **`base-dnoise` (`1.0×` compute):** Cutting 51-row branch noise (`σ₀ = 0.50`) lifted `perm/map` sharply (`0.905 →
   0.959`, `fn = 0.005`; `poe_views = 0.967`), consistent with Step 2 Block E — but hurt `perm/set` (`0.490 → 0.439`) as
   `rel 17` still collapsed onto `nl` (`w_nl = 0.877`).
2. **`dual-kcode` (`+0.11 MB`):** Shared `(E_v, B_v)` correlated errors as predicted: both peers stuck on `w_nl =
   0.46–0.48` on `rel 17`, `perm` rose only `+0.031` (`0.729`), `unlearn_fp` barely moved (`5.89 → 5.31`), and
   wall time (`3,208–3,953 s`) was actually slower than `views3` (`2,669–3,240 s`).
3. **`views3` (`lin_0, nl, lin_1`, `3.40 MB`):** Fixed the `lin → nl` routing panic directly: on `rel 17`, weights
   shifted to `[0.170, 0.165, 0.666]` (routing onto generalising `lin_1` instead of `nl`). Importantly, `poe3`
   (`0.927 / 0.807 = 0.867`, `perm/map fp = 0.015`, `cond/map = 0.215`) beat **both** individual linear views
   (`lin_0 = 0.683`, `lin_1 = 0.810`) by `+0.057` over the stronger view, and cut `mix3`'s unlearned FPs more than in
   half (`7.65 → 3.42`; `lin-veto-gated` reached `2.39` at `perm = 0.779`).
4. **`peer-ind` (`2 × (lin, nl)`, `4.59 MB`):** Matched `views3` on 51-row `perm` (`0.941 / 0.793 = 0.867`, `perm/map
   fp = 0.018`, `perm/set fp = 0.034`) while delivering the strongest epistemic abstention: `peer-PoE` cut unlearned
   51-row FPs **65%** (`5.89 → 2.07`, `cond/map fp = 0.36` vs. `1.57`), and `peer-veto` cut them **82%** (`1.08`,
   `cond/map fp = 0.16`, at `perm = 0.763`; `peer-fallback = 0.792` with `perm/map = 0.951`, `fp = 0.005`). Duplicating
   `nl` gives extra abstention on unlearned `parity`/`cond` because the two `nl` views memorise different spurious
   patterns.

### Secondary diagnostics: IoU abstention and error-detection AUROC (`f = 0.05`)

- **Candidate IoU (`B2-inter`) cleanly separates learned vs. unlearned families at 51 rows:**
  - `views3` (`lin_0` vs. `lin_1`): learned `ball = 1.000`, `class = 0.976`, `order = 0.953`, `perm/map = 0.707`,
    `perm/set = 0.500` vs. unlearned `cond/set = 0.115`, `parity/set = 0.148`, `parity/map = 0.178`, `cond/map = 0.269`.
  - `peer-ind` (`Peer 0` vs. `Peer 1`): learned `ball = 1.000`, `class = 1.000`, `order = 0.925`, `perm/map = 0.710`,
    `perm/set = 0.539` vs. unlearned `parity/set = 0.127`, `cond/set = 0.129`, `parity/map = 0.132`, `cond/map = 0.219`.
  - At `f = 0.8`, `peer-ind` `pred_iou` is `1.0000` on every single family (sanity check).
- **Within-`perm` error-detection AUROC at `f = 0.05` (`peer_u_max`):**
  - `peer-ind`: `perm/map = 0.8765`, `perm/set = 0.8590` (against `base`'s single-head margin/entropy `0.6853 / 0.7146`
    on `base`'s own errors). *(Note: the JSON's `single_neg_margin` inside `peer-ind` scored Peer 0's margin against
    `peer-PoE` errors, giving `0.461 / 0.562`, whereas inside `views3` it scored `l_mix3`'s margin — which already
    pools all 3 views — giving `0.852 / 0.834` vs. `peer_u_max = 0.802 / 0.802`.)*
  - Family-level unlearned-vs.-learned AUROC (diagnostic): `views3 = 0.9162`, `peer-ind = 0.8975` (vs. `base` `0.8049`).

### Single-seed caveats

- Probe seed **520** only. On seed 520, Peer 1 (`0.892`) and `lin_1` (`0.810`) happened to avoid Peer 0's `rel 17`
  routing stumble (`0.490`), so part of the `+0.170` gain reflects variance reduction across two independent runs on a
  bad seed for `base`; confirming the true mean gain across seeds (and deciding between **`views3` (`3.40 MB`)** and
  **`peer-ind` (`4.59 MB`, stronger abstention)**) requires a fresh-seed contract (`seeds 556–560`).
