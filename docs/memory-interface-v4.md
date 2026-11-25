# Memory interface v4: tuned settings on fresh seeds (contract)

2026-11-25. Frozen when committed with `experiments/memory_interface_v4.py` (a wrapper over v3 and the told-fraction
masks). The user asked for a minimal v4 ("yes draft and run it") after the
[stabilisation probe](memory-interface-v3-stabilisation-probe-results.md), at n = 1,024 only with three fresh seeds
and the predictor without 4× updates, to keep cost down. The readings and thresholds are mine.

## Why

The probe (seed 520, settings chosen on validation rows) found both learners near-exact on untold rows at
n = 1,024 once tuned: heads 1.00, predictor 0.97 (v3 settings 0.17 and 0.74). v3's comparisons were made with heads
that collapse and overfit. Three questions remain, all at n = 1,024:

1. Do the selected settings hold on fresh seeds?
2. With them, do the learners still need many told rows? Under v3's settings both answered about 1% of untold rows
   from 51 told rows per relation, although 51 rows fix each rule many times over.
3. With accurate heads, does the critic's veto still remove correct answers, and does score-sum fusion still beat
   both components?

## Prior work

The shared notes on [training-fraction sweeps](prior-work.md#training-fraction-sweeps-for-rule-learning-2026-11-25)
and [memory interfaces](prior-work.md#memory-interfaces-for-hops-retrieve-and-rerank-propose-and-verify-2026-11-25)
apply. Added for the settings (no new search; [familiar]):

- **Decoupled weight decay** (AdamW, Loshchilov and Hutter 2019) is what both selected settings use. Decay on weights
  before a normalisation raises their effective learning rate (van Laarhoven 2017); the selected heads therefore decay
  only the bilinear forms and relation codes, not the encoder.
- **Learning-rate instability.** Full-batch and Adam training at too high a rate oscillates or collapses (Cohen et al.
  2021, edge of stability). The probe's collapses at lr 1e-2 and their absence at 3e-3 fit this.
- **Predicted by earlier results.** Grokking studies find weight decay lowers the training fraction needed to
  generalise (Power et al. 2022). So tuning may lift the f = 0.05 cell; how far is not predicted.
- **Known failure modes.** Settings chosen on one seed may not transfer (the probe's margin over the runner-up was
  0.005 for the heads). The 4× variant at lr 3e-3 collapsed late; v4 uses 48,000 updates.
- **Cheaper alternative.** Rerunning v3's full grid (three sizes, four seeds) was rejected on cost; n = 64 and 256
  are not tested here.

## Setup

v3 at n = 1,024 (world, sense encoder with unit-norm codes, heads H = 64, predictor, batch 64, 48,000 updates per
learner, cosine schedule), with the told-fraction study's masks: v3's 205 untold rows per relation are the evaluation
set, the next round(f · 1,024) rows are told, the rest unused. Visits per told row are equal across f (3,000).

| f | told rows per relation | reference (v3 settings, seeds 533–536) |
|---|---|---|
| 0.8 | 819 | v3 n = 1,024 |
| 0.05 | 51 | told-fraction f = 0.05 |
| 0.2 | 205 | told-fraction f = 0.2 |

Changed from v3 (the probe's selected settings, fixed before this contract):

- **Heads:** AdamW lr 3e-3; weight decay 0.1 on the bilinear forms `B` and relation codes `code` only; code gain fixed
  at 1 (not trained); no decay on the encoder or head biases.
- **Predictor:** AdamW lr 3e-3; weight decay 0.1 on `code`, `w1`–`w3` (not biases); 48,000 updates (the probe's
  0.94 setting, not the 4× 0.97 one).

**Seeds 537, 538, 539**, fresh (never read by any run). World seed·10 + n, heads seed + 1000, predictor seed + 2000,
as v3. 9 fits. Jobs run three at a time in the order f = 0.8, 0.05, 0.2, so the last wave can be cancelled without
losing the first two.

**Reads per fit:** single-hop told and untold map exact and F1 for the heads (logit > 0) and the snap; the fixed
fusion rules of v3's post hoc read on the untold and told rows (`veto`, `fallback`, `sum` over the read's top 8,
`either` as oracle; definitions in `experiments/memory_interface_arbiter_posthoc.py`). At f = 0.8 only, v3's chains
(12 map chains to depth 8, 12 set chains to depth 3, five arms) and v3's summary readings. Chains at f < 0.8 are not
run: most rows there are neither told nor scored, so chain results would mix three kinds of row.

## Readings (fixed before the run)

Untold map exact unless stated; "2 of 3" means at least two of the three seeds.

- **`heads confirm`** (f = 0.8): heads told map exact ≥ 0.99 and untold ≥ 0.90 in 2 of 3. **`predictor confirm`**:
  the same for the snap.
- Per learner at f = 0.05 and f = 0.2, on the seed mean: **`learns`** if untold ≥ 0.50; **`memorises`** if told
  ≥ 0.99 and untold ≤ 0.10; otherwise **`partial`**. **`tuning helps`** if the seed mean exceeds the told-fraction
  study's v3-settings value (snap 0.005 / 0.14, heads 0.014 / 0.12) by ≥ 0.10.
- Fusion (f = 0.8): **`sum beats both`** if `sum` ≥ max(snap, heads) + 0.02 in 2 of 3; **`veto costs`** if `veto` <
  snap − 0.02 in 2 of 3 (v3's finding at n ≥ 256).
- v3's own readings at n = 1,024 (`heads_fit`, `predictor_fit`, `critic_separates`, `critic_adds`, per-arm `holds`),
  computed by v3's summary code; with three seeds they require all three.

**Expected [hypothesis].** Both confirm at f = 0.8. At f = 0.05 not predicted; `tuning helps` for both. The veto no
longer costs (accurate heads), and `sum beats both` only narrowly, since there is little left to gain.

## Scaling

As v1: a memory read costs O(n · d) per source after the predictor's query; full head scoring O(H · d² + H · n · d);
`sum` and `fallback` score the read's top 8 with the heads, O(8 · H · d). Weight decay changes no per-update cost.
This contract measures only n = 1,024; transfer to other n is untested.

## Computation

Runtime JSON `reports/memory-interface-v4-runtime.json`, phases per fit (heads, predictor, reads). Estimate from the
probe: about 1,340 s heads + 950 s predictor per fit with three sharing the GPU, about 100–400 s of chain reads at
f = 0.8; about 2 hours wall in total. Selection cost: the stabilisation probe (26,398 s summed fit time), counted
there.

## Amendment before any result (2026-11-26)

The first launch of cd9dde5 ran out of GPU memory in the fusion read (head logits for all of a relation's told rows
at once, about 200 MB per tensor, while another job shared the GPU) before any fit was saved. The fusion read now
scores sources in chunks of 128. This changes memory use only, not any value. No fit result had been produced.
