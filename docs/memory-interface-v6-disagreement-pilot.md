# Memory interface v6: built-in peer disagreement pilot (Option A design)

Status: **Frozen (2026-11-28, user approved revision 3). Not yet run.**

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
