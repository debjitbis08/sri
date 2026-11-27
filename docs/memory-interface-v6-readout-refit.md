# Memory interface v6: readout refit on frozen codes (plan)

2026-11-27. Follows the [parity-set diagnostic](memory-interface-v6-parity-sets.md). A reviewer read its saved
checkpoints and proposed a readout cause and two readout fixes. The user passed the review on, with its suggested
next step: refit only the readout on the frozen codes. The implementation details and readings are mine.
`experiments/memory_interface_v6_readout_refit.py`.

## The reviewer's account, checked on the checkpoints

The world's set relations are each the union of two maps of one family (v5). So a parity-set row has two answers,
T₁(i) and T₂(i).

- **The codes already carry both maps** **[read]**. On `nl-cos` seed 520, a ridge probe from the saved codes E to
  the features of T₁(i) and T₂(i) of relation 13, fitted on told rows, gets untold exact 0.990 and 1.000. On
  relation 15 of `nl-cos-par` 544 it gets 1.000 and 1.000.
- **The failures are branch collapse in the K = 4 logsumexp readout** **[read]**. Relation 13 on `nl-cos` 520 has
  branch-code norms [1.64, 1.85, 1.63, 20.33]: one live branch. Every exact parity set has two or more live branches
  (norms 14–20) and the rest near 1.6–2.2. Relation 15 on `nl-cos-par` 544 has two live branches of unequal norm
  (20.49 and 16.12).
- **The row-dependent false positives follow the distance between the two answers** **[read]**. On relation 13
  (seed 520, untold rows), the median top non-answer logit rises as the Hamming distance between T₁(i) and T₂(i)
  falls: −3.7 at 7, −2.0 at 6, 0.4 at 4, 2.9 at 3, 4.8 at 2. Exact falls with it. This fits one unnormalised query
  covering both answers by aiming between them: close answer pairs pull near neighbours above the cut. That
  mechanism is the reviewer's **[hypothesis]**. The check here shows only the pattern.

## Readouts

The saved codes E (from `runs/memory-interface-v6-parity-sets/`, 4 checkpoints) are frozen. Only the readout is
refitted, from a fresh init, on the same told rows and relations as the original arm. All readouts use K = 4
branches over the shared bilinear bank (M_rk from B and the branch codes, as `kb4`).

| readout | branch score and read |
|---|---|
| `kb4` | **control.** The current readout: s_rk(i, j) = (M_rk E_i)·E_j + b_rk, logit = logsumexp over k |
| `unit` | gated unit-norm queries: s_rk = γ_rk σ(g_rk(i)) normalize(M_rk E_i)·E_j + b_rk, logsumexp over k; g_rk(i) = u_rk·E_i + c_rk; γ initialised at 10, gate bias at 2 (open) |
| `noisy-or` | per-branch pointers: p_rk(j given i) = σ(g_rk(i)) softmax over j of (M_rk E_i)·E_j; P(j) = 1 − ∏_k (1 − p_rk); trained by row-summed binary cross-entropy; read P > 0.5 |

**How the two fixes differ:**
- `unit` takes away the query's free length, so one branch can no longer fit two answers by scaling its query row
  by row.
- `noisy-or` lets each branch put at most total probability 1 on the candidates, so one branch cannot give both
  answers more than 0.5 each.

**Confound:** `noisy-or` also changes the loss (row-summed cross-entropy against the balanced loss). A gain cannot
be split between the readout and the loss here.

**Universality note.** The world builds every set as the union of two single-valued maps, and `noisy-or` builds its
read the same way: a union of pointers, each choosing about one candidate. It has no K = 2 and no rule-set
assumption, but its form matches the world's generator, and that form is not neutral. `unit` imposes less.

Shared settings: lr 3e-3, cosine from update 0, 48,000 updates, batch 64, decay 0.1 on B and the branch codes, all
told rows from the start (no stream). 4 checkpoints × 3 readouts = 12 fits.

## Readings

The readings were written into the runner before a mechanics check. That check (3,000 updates on `nl-cos` 520) was
a look at results, and is recorded here: untold parity sets `kb4` 0.021, `unit` 0.046, `noisy-or` 0.954.

- **`control reproduces`:** `kb4` refit, relation 13 on `nl-cos` 520 < 0.80, and relation 15 on `nl-cos-par` 544
  < 0.95. If not, the original failure depends on the path codes and readout took together, and a frozen-code refit
  is not a fair test of the readout.
- **`<readout> repairs both loci`:** relation 13 (`nl-cos` 520) and relation 15 (`nl-cos-par` 544) both ≥ 0.95.
- **`<readout> every parity set ≥ 0.95 on every checkpoint`.**
- **`<readout> costs nothing elsewhere`:** on the two `nl-cos` checkpoints, every family's maps and sets other than
  parity sets ≥ `kb4` refit − 0.02.
- **Diagnostics:** live branches per relation (code norm > 5), mean gates, and the miss split of the parity-set
  diagnostic.

**Expected [hypothesis]:** the control reproduces both failures. `noisy-or` repairs both and costs nothing. `unit`
repairs both, but learns more slowly.

## Prior work

- Soft-OR over branches is a logsumexp mixture. Collapse of mixture components, where one expert takes everything
  and the others starve, is the known failure of mixtures and mixture-of-experts (Shazeer et al. 2017) **[familiar]**.
- Noisy-OR is the classic combination of independent causes (Pearl 1988) **[familiar]**. Per-branch softmax
  pointers are pointer networks (Vinyals et al. 2015) and slot-style competition (slot attention, Locatello et al.
  2020) **[familiar]**.
- Unit-norm queries with a learned scale are cosine classifiers (e.g. Wang et al. 2018, CosFace) **[familiar]**.
- In this repo: the 51-row diagnostic found that K = 2 branches matched the world's two maps per set. The
  norm-relative decoder studies found scale tied to multiplicity.

## Scaling

The readouts cost the same as `kb4`: O(R · K · S · n · D) per update. `unit` adds O(R · K · S · D) for the
normalisation and gates. `noisy-or` adds a softmax over the n candidates per branch, O(R · K · S · n).

## Computation

- 12 fits on 6 workers. The mechanics check took 68–72 s per 3,000 updates with 3 in parallel, so the estimate is
  about 45–75 min wall.
- Runtime JSON: `reports/memory-interface-v6-readout-refit-runtime.json`.

## Results (ran 2026-11-27)

12 fits, `reports/memory-interface-v6-readout-refit.json` and `-runtime.json`. Train wall per fit: `kb4` and `unit`
2,157 s on `nl-cos` and 1,354–1,413 s on `nl-cos-par`; `noisy-or` 1,417–1,670 s; peak CUDA under 0.3 GB per fit.
The runtime JSON's wall (3,095 s, 4 workers) covers the second launch only. The first launch finished four fits
(`kb4` and `unit` on both `nl-cos` checkpoints) before it stopped, so the total wall is not recorded.

Untold exact on the parity-set relations 13 / 15 / 18:

| readout | `nl-cos` 520 | `nl-cos` 544 | `nl-cos-par` 520 | `nl-cos-par` 544 |
|---|---|---|---|---|
| `kb4` (control) | 0.366 / 0.302 / 0.307 | 0.302 / 0.449 / 0.502 | 0.190 / 0.220 / 0.341 | 0.229 / 0.410 / 0.405 |
| `unit` | 0.376 / 0.371 / 0.322 | 0.346 / 0.449 / 0.585 | 0.190 / 0.302 / 1.000 | 0.990 / 0.522 / 1.000 |
| `noisy-or` | **0.937** / 1.000 / 1.000 | 0.985 / 1.000 / 1.000 | **0.946** / 1.000 / 1.000 | 1.000 / 0.985 / 1.000 |

The other families on the `nl-cos` checkpoints (untold exact, 520 / 544):

| readout | perm sets | cond maps | cond sets | parity maps |
|---|---|---|---|---|
| `kb4` | 0.720 / 0.883 | 0.955 / 0.996 | 0.385 / 0.332 | 0.980 / 0.998 |
| `unit` | 0.920 / 0.871 | 0.961 / 0.994 | 0.636 / 0.577 | 0.980 / 0.994 |
| `noisy-or` | 1.000 / 1.000 | 1.000 / 1.000 | 0.990 / 0.998 | 1.000 / 1.000 |

Perm maps are 1.000 for every readout.

**Readings:**
- **`control reproduces`: yes on both loci** (relation 13 on 520: 0.366; relation 15 on `par` 544: 0.410). But the
  refitted `kb4` is much worse than the jointly trained readout it replaces. Every set family falls, for example
  parity sets 0.325 against 0.793 and cond sets 0.385 against 0.945 on 520. So the control reproduces more than the
  original failure.
- **`noisy-or repairs both loci`: no, narrowly.** Relation 15 on `par` 544 reaches 0.985, but relation 13 on 520
  stays at 0.937. Every parity set ≥ 0.95: no, with the same miss, plus 0.946 on `par` 520. Costs nothing elsewhere:
  yes. It is the best readout on every cell.
- **`unit`: fails all three repair readings,** apart from two relations on the `par` checkpoints (18 on both, 13 on
  544). It costs nothing elsewhere and beats `kb4` on perm and cond sets.
- **Live branches:**
  - The refitted `kb4` has **exactly one live branch on every set relation** on every checkpoint: total capture.
    On relation 13 (520) the branch code norms are [2.7, 2.7, 2.7, 33.4].
  - `noisy-or` uses 2–4 branches per set.
  - The live rule (code norm > 5) does not apply to `unit`, whose codes are normalised. It reports 0 there, so
    `unit`'s branch use is unread.
- **Told fit:** the refitted `kb4` does not even fit the told parity sets (0.871 on 520; `unit` 0.984, `noisy-or`
  1.000). Capture here is underfitting, not only memorisation.

**What it shows:**
- **The codes are not the limit.** On frozen codes, a readout with one target per branch reaches 0.94–1.00 on every
  parity set where `kb4` reads 0.19–0.50.
- **`kb4`'s failure is capture, and fitting from cold makes it worse.** With all told rows from the start and a
  fresh head, a single branch takes every set relation. In joint training it took only some. This supports the
  account that capture is a matter of the training dynamics: the starting conditions change how much of it there
  is.
- **Caps alone do not stop capture.** One unit-norm query per branch still lets one branch cover both maps, as long
  as a single cap can hold both targets.
- `noisy-or` is a reference: its one-target-per-branch form matches how v5 builds its sets. So these results do not
  make it the fix. They locate the failure.
- **Prediction check:** the control reproduced the failure, as expected. `noisy-or` repaired almost everything but
  missed the bar on seed 520's relation 13. `unit` did not repair the loci, against the hypothesis.

The [sets-world probe](memory-interface-v6-sets-world.md) tests whether a general training fix gives the same
effect.
