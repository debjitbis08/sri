# Memory interface v6: K-branch interface and escalating sense on fresh seeds (contract)

2026-11-26. Frozen when committed with `experiments/memory_interface_v6.py`. The user asked for this contract with all
three arms ("yes, draft the v6 contract with all three arms") after the [general probe](memory-interface-general-probe.md)
and a review proposing it. Before freezing, the user replaced the third arm: difficulty should first trigger extra
checking or reasoning, and only persistent failure should justify changing the underlying representation ("replace
adaptive with it, go ahead"). The `escalate` arm is that idea; its levels, signals and constants are mine and were not
run on any seed before freezing (smoke runs check mechanics only). The replaced adaptive rule was run twice on seed
520 (see Computation).

## Amendment (2026-11-27): the run tests the view mixture

The frozen design below was never run on a fresh seed. Six pilots on probe seed 520
([1](memory-interface-v6-pilot.md)–[6](memory-interface-v6-pilot6.md)) replaced it. The user ruled that routing must be
learned, not set by a rule. Pilot 6's prequential view mixture is the first design to pass both halves of the bar on
seed 520. The user chose the cheaper of two proposed runs ("yes go ahead"). Everything from **Why** onward is kept as
history. It is superseded where this section differs. Seeds 543–547 are still unread.

**Arms** (`experiments/memory_interface_v6_mix.py`). Both arms are heads only; no predictor, snap or chains.

| arm | views |
|---|---|
| `mix3` | pilot 6 exactly: `lin`, `nl` (pilot 2's open code), `quad` (pairwise products, 55 features) |
| `mix2` | `lin` and `nl` only. `quad` is a designed feature map, in tension with the [universality](prior-work.md) rule, so `mix2` asks whether the design works without it. |

**Shared design:**
- Each view has its own sense and its own K = 4 soft-OR bilinear heads, and trains all the time on the told rows
  revealed so far.
- Told rows are streamed over the first half of training.
- Every view scores each arriving row before training on it, with pilot 6's answer likelihood.
- Each relation has Fixed Share weights over the views (η = 0.1, α = 0.01). The read is the weighted mixture of the
  views' probabilities.
- AdamW lr 3e-3 and 48,000 updates as in pilot 6, held constant until 90% of training, then cosine.

All constants are pilot 6's and were chosen on seed 520 (see Computation).

**Fractions and seeds.** f = 0.05 (51 told rows) and 0.8 (819) on seeds 543–545: 2 arms × 2 fractions × 3 seeds =
12 fits. f = 0.2 is dropped. Seeds 546–547 are held back as the follow-up named below.

**Readings (fixed before the run).** Untold map exact unless stated. Each reading is per arm and per seed.
- **`handles every family at 819`:** told map exact ≥ 0.99 and untold ≥ 0.90 for perm, parity and cond.
- **`perm learns at 51`:** perm untold map exact ≥ 0.50 and perm set F1 ≥ 0.50.
- **`general`:** both of the above. This is the original contract's `general` bar.
- **Diagnostics, reported with no pass mark:**
  - `matches lin view at 51`: the mixture's perm maps are ≥ its own `lin` view's − 0.02. The `lin` view alone is
    the in-run stand-in for `closed-all`. It trains on streamed rows, so it is a slightly weaker reference than
    pilot 3's.
  - `no nl weight on perm at 51`.
  - `parity off lin at 819`.
  - Set F1 per family.
  - The mixture's weights over the views.

**Verdict per arm:**
- **pass** if `general` holds on 3 of 3 seeds.
- **fail** if it holds on none.
- **mixed** (1 or 2 seeds): run seeds 546–547 with the same code (`EV_SEEDS=546,547`). The arm passes if `general`
  holds on at least 4 of the 5 seeds.

`mix2` is judged on its own. If `mix3` passes and `mix2` fails, the result rests on the designed view.

**Expected [hypothesis].**
- `mix3` passes. Its likeliest failure is a fresh seed where streamed `lin` at 51 rows falls under 0.50 perm set F1.
  On seed 520 it got 0.798 exact, against 0.810 for the mixture.
- `mix2` holds 51-row perm, since `nl` never won there. At 819 its parity maps follow the `nl` view, which reached
  only 0.798 alone on seed 520, so `mix2` likely fails `handles every family at 819` on parity.

**Prior work.** As in [escalation analysis §4](escalation-analysis.md#4-why-the-learned-gate-cannot-recognise-failure-review-of-pilot-4)
and [prior work](prior-work.md#learned-routing-with-a-complexity-price-2026-11-26):
- The design is exponential weights (Bayesian model averaging) over prequential code lengths, with a Fixed Share
  floor (Herbster and Warmuth 1998) and tempering (Grünwald 2012) **[familiar]**.
- Known failure modes:
  - The mixture cannot beat its best view.
  - At 51 rows the views memorise or fit linearly; nothing else is available.
  - Tempering slows switching when a view improves late.

**Scaling.**
- Training costs V views × one `kb4` learner. Each arriving row costs one forward pass per view.
- The weights are O(R · V).
- `quad` grows as P²/2 features, which is the scaling limit noted in escalation analysis §2B. That is a further
  reason to test `mix2`.

**Computation.**
- Pilot 6 took 1,866 s and 2,134 s per fit with 2 workers.
- Estimate: 12 fits with 4 workers, about 2.5–3 hours wall.
- Peak CUDA memory in the smoke run was 0.25–0.37 GB per fit.
- Runtime JSON: `reports/memory-interface-v6-mix-runtime.json`.
- Selection cost on seed 520: pilots 1–6 (24 fits, about 4 hours wall, counted in each pilot doc) plus the earlier
  lambda checks.

## Why

The [51-row diagnostic](memory-interface-small-told-diagnostic.md) and the general probe (both on probe seed 520 only)
suggest two things, neither confirmed:

1. **K-branch interface.** K = 4 soft-OR bilinear heads with a K = 4 bilinear-query predictor, on v4's sense, handle
   all three of v5's rule families at 819 told rows about as well as v5's gated heads (perm 1.000, parity 0.999, cond
   0.939 against v5's 1.000 / 1.000 / 0.959). The plain K-query snap ranks the answer first but returns extra answers
   on parity and cond, which the critic is built to remove; that has not been measured.
2. **Sense.** No fixed penalty on the nonlinear part of a residual sense served both 51 rows (where the encoder warps
   and memorises) and parity at 819 rows (which needs the nonlinear part). The best combined arm had a penalty that
   could be escaped, and in effect relaxed only where told rows did not fit. A rule that relaxes the penalty whenever
told rows stall did the wrong thing on seed 520: it relaxed at 51 rows while told rows were still unfitted. The
`escalate` arm asks for more before the representation changes: the failure must persist while memory holds the
failing rows, and the change must help told rows the readout never trained on.

v5's interface was tested only at 819 told rows and on three seeds; v6 also gives it 205 and 51 rows on its own world.

## Questions

1. Does the K-branch interface (`kb4`) match v5's (`control`) at 819 told rows, per family, on fresh seeds?
2. Does it, or the escalating sense, learn from 205 and 51 told rows where `control` memorises?
3. Does the snap-critic remove the K-query snap's extra answers in chains?
4. Does one arm (`escalate`) handle every family at 819 rows and learn perm maps and sets at 51 rows?
5. Does escalation change the representation only where it helps held-out told rows: never at 51 rows on perm maps,
   and for parity at 819?

## Arms

All arms keep v4's settings: AdamW lr 3e-3, decay 0.1 on the bilinear forms `B` and relation or branch codes and on
the predictor's matrices, none on biases or the encoder; 48,000 updates per learner, cosine schedule, batch 64,
balanced BCE; heads trained first, the predictor then on the heads' frozen codes; d = 64, H = 64.

| arm | sense | heads | predictor (snap) |
|---|---|---|---|
| `control` | v4's (v3 sense encoder P → 128 → 64, unit-norm codes, gain fixed) | v5's gated heads (H = 64 forms) | v5's MLP over relation code and source code; query read by dot product against memory |
| `kb4` | v4's | K = 4 branches per relation: τ·logsumexp_k(E_jᵀ M_rk E_i + b_rk), M_rk = Σ_h (cf_rkh B_h + cb_rkh B_hᵀ), τ = 1 (diagnostic wave 5 `kb4`) | K = 4 queries per relation, q_rk = Q_rk E_i, score logsumexp_k(q_rk · E_j + b_rk) (general probe) |
| `escalate` | E = normalize(lin / rms(lin) + u(z)), lin = zW + w₀, rms over all n entities (one scalar), u = v4's two-layer encoder with its last layer zero at init; penalty λ · mean_i \|u(z_i)\|² | as `kb4` | as `kb4` |

**The escalation rule (fixed before the run).** 20% of each relation's told rows (round(0.2 × told), drawn by seed)
are **check rows**: told to the system and held in memory when they fail, but never trained on by the readout. The
rest are **fit rows**. Every W = 2,000 updates the readout alone (heads at threshold 0) is read in full on every fit
and check row, giving per relation the fit error (fraction of fit rows not exact), the fit loss (balanced BCE), the
check error and the check miss (1 − F1 on check rows). λ starts at λ₀ = 0.64.

1. **Normal.** A relation whose fit error is at most ε = 0.01. If every relation is normal, λ ← min(λ₀, 1.25 λ).
2. **Difficult: memory and checking, no representation change.** A relation whose fit error is above ε. Its failing
   told rows (fit and check) go to a limited episodic store of 1,024 rows, first in, first out (rows arriving at one
   check enter round robin over relations); rows leave when the readout gets them right. In the combined read a query (r, E_i) takes the stored row of relation r whose source
   code has the highest cosine with E_i; at cosine ≥ 0.95 the stored answer codes, decoded to their nearest entities,
   answer it, otherwise the readout answers. The veto and snap-critic reads apply as in every arm.
3. **Persistent: trial change of the representation.** A relation that has been difficult for P = 4 checks (8,000
   updates), whose fit loss fell by less than 10% over those checks, and whose check error is also above ε starts a
   trial: λ ← max(10⁻⁴, λ / 2). One trial runs at a time; relations that qualify at the same check share it. After
   TRIAL = 2 checks it is judged per relation: **kept** if the relation's check miss fell to at most 0.9 of its value
   at the trial's start, otherwise not. If no relation kept it, λ is restored (× 2, capped at λ₀). A relation that
   kept a trial may start another after TRIAL checks (continuation); one that did not needs P checks again. No trial
   starts in the last TRIAL checks of training.

After training the store is written once more with the final codes. The predictor is trained on all told rows, as in
the other arms.

Why these choices:

- **The signal is the readout with memory removed.** With memory answering told rows, combined told error would be
  near zero and never justify a change; the readout's own fit error is what stays high.
- **The guard is generalisation, not fit.** The diagnostic's failure at 51 rows was an encoder that fits told rows and
  fails untold ones; a relaxation that only improves fit rows is that failure, so it is reverted.
- **ε = 0.01** is the contracts' told bar. **λ₀ = 0.64** equals the general probe's wave-1 `res-l0.01` at init
  against a unit-scale linear path, the best combined arm on seed 520, so it is selected, not neutral. **P = 4, TRIAL =
  2, the 10% ratios, the 20% check fraction, the store size (n rows) and the 0.95 key match** are mine and untuned.
- **Full reads, not batch averages**, so the decision at 51 rows (10 check rows, 41 fit rows per relation) is not
  batch noise; the cost is counted below.
- **Population rms and zero-init last layer** as in the general probe's repair: the linear path cannot shrink to
  make the penalty free, and the sense starts linear.

## Prior work

The shared notes on [memory interfaces](prior-work.md#memory-interfaces-for-hops-retrieve-and-rerank-propose-and-verify-2026-11-25),
[nonlinear feature rules](prior-work.md#nonlinear-feature-rules-parities-and-conditional-rules-2026-11-26) and
[memorisation at small data](prior-work.md#memorisation-in-learned-encoders-at-small-data-2026-11-26) apply. Added
in [prior work](prior-work.md#k-branch-bilinear-readouts-and-adaptive-capacity-control-2026-11-26) (no new web
search) and [escalation](prior-work.md#escalating-difficulty-before-changing-a-representation-2026-11-26) (three
standard searches, 2026-11-26, result pages only); tags per claim there:

- **K-branch bilinear readout.** This is a bilinear relational model (RESCAL-style) whose relation matrices come from
  a shared basis (as in R-GCN's basis decomposition), combined by a smooth maximum over K components. Combining
  several low-rank scorers to escape one scorer's bottleneck is the idea of mixture-of-softmaxes **[familiar]**. A
  single bilinear form ties the top score across a set's sub-cube **[derived; diagnostic]**, which a soft OR of K
  forms avoids when K is at least the number of maps in the union.
- **Escalation.** The order (search what exists, then change the representation only when that fails) is adaptive
  resonance theory's search before committing a new category **[abstract; analogy]**. The store taking failing rows
  at once is the fast system of complementary learning systems (McClelland, McNaughton and O'Reilly 1995)
  **[abstract]**, without its replay. Growing capacity only on demand is the idea of dynamically expandable networks
  (Yoon et al. 2018) **[abstract]**. The trial with an acceptance test on held-out rows is validation-based selection
  applied to a penalty schedule **[familiar]**. The penalty itself is a constrained-optimisation idea (GECO, Rezende
  and Viola 2018) implemented as a plateau schedule, not a test of GECO; zero-init of the residual branch follows
  ReZero and Fixup **[familiar]**. The arm is inspired by these, not a test of any.
- **Predicted without running.** At 819 rows `kb4` should be close to `control`; the probe's seed-520 fit was. At 51
  rows on v4's sense `kb4` should memorise as `control` does: the diagnostic found the warp in the encoder, and it
  warped under every readout tried.
- **Known failure modes.**
  - Ten check rows per relation at 51 told rows may be too few to show a real gain, so useful trials are reverted
    and the arm behaves like a fixed λ₀.
  - A representation change may need longer than two checks to move check rows; the same result.
  - Restoring λ does not undo encoder movement made during a trial.
  - The readout trains on 80% of the told rows, so at 51 rows it has 41: a cost against `kb4` that the arm pays for
    its guard.
  - The store can answer an untold query wrongly when its source code nearly matches a stored source of the same
    relation (counted).
  - Soft-OR branches can collapse onto one map; seen once in the diagnostic, where one of 8 set relations did not fit.
- **Cheaper alternatives.** More data per relation (no architecture change) is the cheapest repair of the 51-row
  failure; the 205-row cell measures how much data alone helps `control`. A fixed λ₀ on the same sense with no
  escalation would separate the sense from the rule; it is not included (the user asked for a replacement, not a
  fourth arm), so an `escalate` result cannot by itself credit the rule over the sense. Replaying stored rows to the
  readout (rehearsal) is left out: it adds training signal on hard rows, a different remedy.
- **What this adds.** A fresh-seed test of the probe's interface on three told fractions, and one pre-registered
  escalation arm. Nothing here is new as a method.

## Setup

v5's world (n = 1,024, P = 10; 12 maps, 4 per family; 8 set relations, unions of two maps of one family; v3's chains).
The told-fraction masks of v4: v3's 205 untold rows per relation are the evaluation set, the next round(f · 1,024)
rows are told.

| f | told rows per relation | chains |
|---|---|---|
| 0.8 | 819 | v3's: 12 map chains to depth 8, 12 set chains to depth 3, five arms (heads-all, shortlist-source, shortlist-query, snap, snap-critic) |
| 0.2 | 205 | none (most rows are neither told nor scored, as v4) |
| 0.05 | 51 | none |

**Seeds 543–547**, fresh (never read by any run). World seed·10 + n, heads seed + 1000, predictor seed + 2000. 3 arms
× 3 fractions × 5 seeds = 45 fits. Jobs run three at a time in the order f = 0.8, 0.05, 0.2, arms interleaved, so the
f = 0.2 wave can be cancelled without losing the others.

**Reads per fit:** single-hop told and untold map exact and F1 for heads and snap; v4's fusion rules (`veto`,
`fallback`, `sum`, `either`), per family and on the whole world; codes' nearest-neighbour cosine; the ridge linear-map
reader on the codes (untold perm maps). `escalate` adds, every check, λ, per-relation fit and check error, fit loss,
check miss, store size and trial events; at the end, readout fusion reads on fit and check rows separately, the
combined (store plus readout) reads on told and untold rows, store matches to other sources, and |u| / |lin / rms|. At f = 0.8, v3's chains and summary readings.

## Readings (fixed before the run)

Untold map exact unless stated. "3 of 5" means at least three of the five seeds. Per arm, fraction, family and
learner (heads, snap):

- **`handles`**: told map exact ≥ 0.99 and untold ≥ 0.90 in 3 of 5.
- **`reading`** on the seed mean: `learns` if untold ≥ 0.50; `memorises` if told ≥ 0.99 and untold ≤ 0.10;
  otherwise `partial`. **`sets learn`**: seed-mean untold set F1 ≥ 0.50.
- **`kb4 matches control at 819`** per family and learner: `kb4`'s seed mean ≥ `control`'s − 0.02.
- **`<arm> lifts f<0.05 | 0.2>`** per family and learner: the arm's seed mean ≥ `control`'s + 0.10.
- **`<arm> general`** per learner: `handles` every family at f = 0.8, and at f = 0.05 perm `learns` with
  `sets learn`. This is the probe's "passes both", moved to fresh seeds and v5's world.
- **Chains (f = 0.8)**: v3's readings per arm (`critic_separates`, `critic_adds`, each chain arm's `holds`, depth-8 map
  exact, depth-3 set F1, head evaluations per row).
- **`escalate` mechanics**, reported per cell, no pass mark: λ at the end, trials started and kept, store rows,
  combined told map exact and set F1 (the combined system, judged with memory present) and store matches to other
  sources on untold rows. **`changes only where it helps`**: at f = 0.05 no perm relation kept a trial in 3 of 5
  seeds, and at f = 0.8 some parity relation kept one in 3 of 5.

**Expected [hypothesis].**

- `kb4 matches control at 819` on perm and parity for the heads, possibly not on cond (probe 0.939 against 0.959).
- The `kb4` snap is below `control`'s on parity and cond at 819 (extra answers), and the snap-critic recovers most of
  that in chains.
- At 51 rows `control` and `kb4` both memorise, since the encoder warps.
- `escalate`: at 51 rows trials start (told rows fit slowly under λ₀) but are mostly not kept, so λ stays near λ₀;
  combined told exact is near 1.0 there because the store holds what the readout misses. At 819 rows parity trials
  are kept and λ falls.
- `escalate general` is a live outcome, not the expected one; its likeliest failures are trials reverted at 819 (the
  change too slow for a two-check window) or the 41-row readout underfitting perm sets at 51.

## Scaling

Per source and relation, as v4 plus K:

- **Heads:** scoring all n candidates costs O(K · d² + K · n · d) once M_rk is formed (O(K · H · d²) per relation per
  update in training). Scoring a shortlist costs O(K · (d² + C · d)).
- **K-query read:** O(K · d² + K · n · d) per source, K times the single query's.
- **Escalation:** the penalty evaluates u on all n entities each update, which E needs anyway, so it adds only
  O(n · d). Each check reads every told row: O(n_rel · f · n · K · (d² + n · d)) every W updates, so its cost grows
  with the number of told rows, unlike a batch average; at larger n it would be read on a sample. The store holds at
  most 1,024 rows (key d, values d per answer); a lookup is O(S_r · d) for the S_r stored rows of the relation, which
  a learned index would replace at scale.

No arm changes how entity codes are stored; `escalate` adds a row store beside them. K is fixed at 4 here; if a relation's answer set is a union of more than K maps,
the readout cannot represent it, so K must grow with the largest union expected. Transfer to other n is untested.

## Computation

Runtime JSON `reports/memory-interface-v6-runtime.json`, phases per fit (heads, predictor, single-hop reads, chains).
Estimate from the probe and v5 (three fits sharing the GPU): `control` about 1,230 s heads + 670 s predictor; `kb4` and
`escalate` about 1,200 s + 920 s, plus `escalate`'s checks (24 full reads per fit, timed separately as
`escalation_check_wall_seconds`; in the smoke run 0.10 s per check at 51 told rows and 0.26 s at 819, so about 6 s
per fit); chains about 60–400 s at f = 0.8. In all about 45 × 2,100 s / 3 ≈ 9 hours wall.

Selection cost: the arms and constants come from the 51-row diagnostic (21 fits) and the general probe (10 fits), all
on seed 520 and counted there. Before the replacement, the adaptive rule was run on seed 520 at f = 0.05 and 0.8
(heads only, about 1,690 s wall each; `runs/memory-interface-v6-lambda-check`, reports
`memory-interface-v6-lambda-check-f*.json`). It informed dropping that rule, not any `escalate` constant. The
`escalate` rule was not run on any seed before freezing.

## Results of the amended run (2026-11-27)

Seeds 543–545, 12 fits, 10,749 s wall with 4 workers (2,447–4,681 s per fit; `reports/memory-interface-v6-mix.json`
and `-runtime.json`). Untold exact, with F1 in brackets for sets.

| arm, seed | 51 perm map | 51 perm set | 819 parity map | 819 parity set | 819 cond map | `general` |
|---|---|---|---|---|---|---|
| `mix3` 543 | 0.873 | 0.861 (0.943) | 1.000 | 0.998 | 1.000 | yes |
| `mix3` 544 | 0.894 | 0.866 (0.949) | 1.000 | 0.502 | 0.991 | yes |
| `mix3` 545 | 0.876 | 0.739 (0.879) | 1.000 | 0.704 | 1.000 | yes |
| `mix2` 543 | 0.870 | 0.859 (0.943) | 0.999 | 0.998 | 1.000 | yes |
| `mix2` 544 | 0.891 | 0.861 (0.946) | 0.124 | 0.132 | 1.000 | no |
| `mix2` 545 | 0.876 | 0.737 (0.879) | 0.929 (told 0.954) | 0.506 | 1.000 | no |

Perm maps and sets at 819 are 1.000 in every fit.

**Verdicts:**
- **`mix3`: pass.** `general` held on 3 of 3 seeds.
- **`mix2`: fail.** `general` held on 1 of 3 seeds. The rule names a follow-up on seeds 546–547 for a mixed result,
  with a pass at ≥ 4 of 5. With two failures already, 4 of 5 is out of reach, so the follow-up was not run. Seeds
  546–547 stay unread.

**Reading:**
- **At 51 rows the mixture matches its linear view on every seed:**
  - Mixture perm maps are 0.003–0.011 above the `lin` view's (0.863–0.883).
  - No perm relation's top weight is `nl`.
  - Perm maps are lower than on seed 520 (0.87–0.89 against 0.959). The `lin` view alone falls by the same amount,
    so the drop belongs to the seeds' worlds, not to the mixing.
- **At 819 rows parity's weight leaves `lin` in every fit:**
  - Exception: `mix3` and `mix2` on seed 545, where the diagnostic `parity off lin` is false. There, parity maps 4
    and 7 keep near-uniform weights (`lin` 0.34 and 0.35 in `mix3`). The `lin` view alone gets 0.500 parity maps on
    that seed, consistent with these two maps being linear in that world (v5's parity rule can be). All views then
    predict them, and the weights have no reason to move. The other parity relations moved to `quad` or `nl`.
  - In `mix3` the parity maps go to `quad`, which is exact (1.000) alone on every seed.
- **`mix2` fails because its nonlinear view is unreliable, not because of the weighting:**
  - Alone, the `nl` view gets parity maps 0.999, 0.123 and 0.882 on the three seeds. On seed 544 it is poor even on
    perm (0.787).
  - The mixture followed the best view each time. It cannot exceed that view.
- **Parity sets at 819 remain the weak cell:** `mix3` gets 0.998, 0.502 and 0.704 (seed mean 0.735). These scores
  are no pass mark, but they are well below `routed`'s 1.000 on seed 520. No single view gets them reliably either.
- **Prediction check:** the hypothesis (`mix3` passes; `mix2` fails on parity at 819) held. The universality
  question stays open: the design that passes needs the designed pairwise-product view.
