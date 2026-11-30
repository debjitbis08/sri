# Confirmation Contract Phase F.3: True Modality-Partitioned Cross-Sense CSLB (`F5a`) & Real Raw Human Crowd Truth Discovery on BlueBirds (`F5b`)

**Status:** Executed 2026-11-30 on fresh seeds `671–675` — **`F5a_VERDICT = REJECTED`** (`2/3` bars PASS `5/5`, `F5a.3` missed on `s673`/`s675` due to property base-rate marginal prevalence in uncentered null AUROC), **`F5b_VERDICT = REJECTED`** (`4/5` seeds hit `0.911–0.922`, `s673` collapsed to `0.744` due to cold-start single-class warmup trap in greedy uncertainty sampling), **`DET3 = PASS` (`bit_exact = True`)**.  
**Fresh seeds:** `671, 672, 673, 674, 675` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` `546–580`, Phases A–E `581–655`, Phase F.1/F.2/F-F3 `656–670`, and Phase F.4 `676–680`). Zero hyperparameter or threshold tuning permitted on `671–675`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Developmental real-world child-scale grounding on (i) **true sensory modality-partitioned CSLB** (Devereux et al. 2014: strictly visual-only `has_color` + `size_shape` + `has_part` sensory vectors `z_vis` predicting completely held-out `made_of` + `tactile` properties on unseen concepts, zero cross-modality leakage) and (ii) **genuine raw human crowd annotations** (**BlueBirds**, Welinder et al. 2010: `39` real MTurk annotators × `108` real bird photographs, `4,212` unedited human votes, `0.636` mean individual human accuracy, `0.759` majority-vote accuracy).  
**Predecessor:** [Phase F.1 contract](phase-f1-contract.md), [Phase F.2 contract](phase-f2-contract.md), [Phase F targeted follow-up F-F3](phase-f-followup-contract.md), and pre-freeze `seed = 520` smoke calibration (`F5a` & `F5b` CONFIRMED, `bit_exact = True`).  
**Code:** [phase_f_core.py](../experiments/phase_f_core.py), [phase_f_datasets.py](../experiments/phase_f_datasets.py), [phase_f3_contract.py](../experiments/phase_f3_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase F](prior-work.md#phase-f-developmental-real-world-child-world-grounding--unified-core-v0-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `F5a` corresponds to cross-modal sensory-to-material/tactile zero-shot grounding over empirical human semantic norms (Devereux et al. 2014 CSLB) using zero-SVD Frobenius-L2 bilinear sensory docking (`Track 3`) and open-world pair-masked PU relational consolidation (Elkan & Noto 2008; Kiryo et al. 2017; Bekker & Davis 2020), verified against an explicit visual-permutation null control.
  - `F5b` corresponds to online crowdsourced truth discovery from noisy, biased, and correlated real human annotators (Welinder et al. 2010 BlueBirds; Dawid & Skene 1979; Whitehill et al. 2009 GLAD; Snow et al. 2008) combining class-conditional `BoundedBOCPDTracker` (partitioned strictly by each human's own observable vote `0`/`1`, zero external `domain_id`), empirical crowd-lure pairwise dependence discounting (`LureAwareSourceDependenceTracker`), and self-built EVOI margin-guided active probing (`18/108` probe budget).
- **Mandatory zero-stub baselines included:**
  - `F5a`: `closed_world_row_bce_core` (the `phase_a_core.py:210-240` row-dense closed-world bug) and `shuffled_visual_null_control` (unseen `z_vis` randomly permuted across unseen concepts — must collapse to `~0.50` AUROC to rule out any leakage).
  - `F5b`: `majority_vote_unprobed_acc` / `majority_vote_full_acc`, `single_random_annotator_acc`, real unsupervised `dawid_skene_em_unprobed_acc` / `dawid_skene_em_full_acc` (Dawid & Skene 1979 EM reference), and `random_probe_global_bocpd_acc` (same `18`-probe budget selected uniformly at random with global non-class-conditional BOCPD).
- **Contribution beyond prior work:** No new PU estimator or Dawid–Skene EM algorithm is claimed; this contract tests whether Unified Core v0's exact zero-SVD sensory adapter + open-world pair-masked core transfers across truly disjoint sensory modalities (`vision → made_of/tactile`) on unseen concepts without leakage, and whether its online bounded-memory BOCPD + lure-aware correlation discount + self-built EVOI controller matches batch Dawid–Skene EM on real noisy human MTurk data using `<= 40 KB` persistent state.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds and max worker peak RSS recorded separately in `reports/phase-f3-contract-runtime.json`.
- **Track `F5a` (`ModalityPartitionedCSLB`):**
  - **Hard anti-leakage partition:** `load_modality_partitioned_cslb(pz_vis=24)` builds `z_vis` strictly from visual-only CSLB feature rows (`has_color`, `size_shape`, `has_part` = `60` features, runtime assertion enforces zero overlap with `made_of`/`tactile`). Target material/tactile property nodes (`16` recurring `made_of` + `tactile` traits) are inserted as **purely verbal entities (`z = None`)**, ensuring zero target signal enters `z_vis`.
  - Per seed, samples `160` concepts (`120` eligible concepts with both visual & target traits + `40` living animals with visual traits and verified non-artifact material exclusions), split `75%` seen (`120`) / `25%` completely unseen (`40`). Trains open-world `UnifiedCoreV0(d=64, K=4, H=32, pz=24)` strictly on seen concepts (`60` steps, `O(S · E_seen · d)` time), fits the Frobenius-L2 visual adapter strictly on seen concepts (`O(N_seen · P_z · d)`), then docks the `40` unseen concepts purely from `z_vis` (`O(N_unseen · P_z · d)`).
- **Track `F5b` (`RealBlueBirdsCrowd`):**
  - Loads all `39` real MTurk annotators × `108` real bird photos from `data/phase_f/cubam/demo/bluebirds/{gt.yaml,labels.yaml}` in per-seed shuffled stream order.
  - Cold-starts `BoundedBOCPDTracker(prior_alpha=2.0, prior_beta=1.0, hazard=0.01)` across `2` self-observable vote buckets (`v ∈ {0, 1}`) per annotator (`78` bounded slots) + `LureAwareSourceDependenceTracker` over all `C(39, 2) = 741` human pairs.
  - Uses a strict active-probing budget of `18 / 108` (`16.7%`) birds (`4` warmup + `14` minimum internal `|log_odds|` EVOI margin probes), then evaluates strictly on the remaining `90` unprobed birds (both full `100%` coverage and `85%` selective-abstention accuracy).
  - **Theoretical storage & complexity:** `O(A)` BOCPD slots (`78` slots) + `O(A^2)` pairwise LLR entries (`741` pairs) → `35,880 B` (`~35.0 KB <= 40,960 B`); online inference per bird is `O(A^2)` (`~1,500` ops).
- **Separate byte-exact reports (Rule M8):** `reports/phase-f3-contract.json.gz` (canonical UTF-8 SHA-256 verified on readback + `DET3` bit-exact replay on `seed = 671`) and `reports/phase-f3-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts)

Both tracks require global determinism bar **`DET3`: `bit_exact == True`** (repeating `seed = 671` bit-for-bit). Verdicts are scored **independently** as `F5a_VERDICT` and `F5b_VERDICT`.

### Track `F5a` (`ModalityPartitionedCSLB`, fresh seeds `671–675`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F5a.1`** | Zero-shot cross-modality transfer (`z_vis → made_of/tactile`) on `25%` completely unseen CSLB concepts | `unified_core_v0_cross_modal.unseen_cross_modality_auroc >= 0.84` (`5/5`) AND 5-seed mean `>= 0.87` |
| **`F5a.2`** | Open-world pair-masking recall advantage over row-dense closed-world bug | `unified_core_v0_cross_modal.unseen_pos_recall - closed_world_row_bce_core.unseen_pos_recall >= +0.10` (`5/5`) |
| **`F5a.3`** | Anti-leakage visual-permutation null control | `|shuffled_visual_null_control.unseen_cross_modality_auroc - 0.50| <= 0.12` (`5/5`) |

### Track `F5b` (`RealBlueBirdsCrowd`, fresh seeds `671–675`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F5b.1`** | Unprobed accuracy on the `90` held-out real BlueBirds (`18`-probe EVOI budget) | `bocpd_sybil_evoi_unprobed_acc >= 0.84` (`5/5`) AND 5-seed mean `>= 0.87` |
| **`F5b.2`** | Margin over real human crowd majority vote on the same `90` unprobed birds | `bocpd_sybil_evoi_unprobed_acc - majority_vote_unprobed_acc >= +0.06` (`5/5`) |
| **`F5b.3`** | EVOI selective-abstention accuracy (`85%` coverage) & bounded persistent memory | 5-seed mean `bocpd_sybil_evoi_selective85_acc >= 0.90` AND `bocpd_and_dep_bytes <= 40,960 B` (`5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `671–675`)

- **Verdicts:** **`F5a_VERDICT = REJECTED`** (`F5a.1` PASS `5/5`, `F5a.2` PASS `5/5`, `F5a.3` FAIL on `s673` & `s675`) | **`F5b_VERDICT = REJECTED`** (`4/5` seeds `0.911–0.922`, `s673` collapsed to `0.7444`) | **`DET3_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `a676c248a7400561dbe2694971ae25cbe25c48fab4a113febc8b34c247739875`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `0c05b86db60a37d9a22f71997cad28bb67fa6de0d6caf870c4895a2ac5480ff6`
  - Artifacts: [phase-f3-contract.json.gz](../reports/phase-f3-contract.json.gz) and [phase-f3-contract-runtime.json](../reports/phase-f3-contract-runtime.json).
- **Computation:** **`11.71 s` wall** across `5` parallel single-thread CPU workers (**`37.00 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`325.84 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`671–675`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`DET3`** | **PASS** | `bit_exact = True` on repeated `seed = 671` replay |
| **`F5a.1`** | **PASS** | `unified_core_v0_cross_modal` zero-shot vision → material/tactile AUROC: **`0.9590` mean** (`0.9352–0.9899`, `5/5 >= 0.84`) |
| **`F5a.2`** | **PASS** | Open-world recall **`0.8991` mean** (`0.8421–0.9667`) vs. `closed_world_row_bce_core` **`0.5387` mean** (`+0.284` to `+0.533` every seed, `5/5 >= +0.10`) |
| **`F5a.3`** | **FAIL (`3/5`)** | `shuffled_visual_null_control` raw pooled AUROC: `0.5873, 0.4544, 0.6267, 0.5982, 0.6287` (`s673` & `s675` exceeded `0.62` by `+0.0067` / `+0.0087`) |
| **`F5b.1`** | **FAIL (`4/5`)** | Unprobed BlueBirds acc: `0.9111, 0.9111, 0.7444, 0.9111, 0.9222` (`0.8800` mean; `4/5 >= 0.911`, `s673` dropped to `0.7444`) |
| **`F5b.2`** | **FAIL (`4/5`)** | Margin over majority vote (`0.8067` mean): `+0.111, +0.100, -0.078, +0.100, +0.133` (`s673` missed) |
| **`F5b.3`** | **PASS (`bytes`) / PASS (`mean sel85`)** | Mean selective-85% acc **`0.9237`** (`>= 0.90`, with `0.934–0.974` on `4/5` seeds, `0.776` on `s673`); persistent bytes **`35,880 B <= 40,960 B`** (`5/5`) |

### 4.2 Per-Seed Breakdown (`671–675`)

| Seed | `F5a` OW AUROC (Rec) | `F5a` CW AUROC (Rec) | `F5a` Null AUROC | `F5b` Core Unp (Sel85) | `F5b` MV Unp | `F5b` DS-EM Unp | `F5b` RandProbe |
|---:|---|---|---|---|---|---|---|
| `671` | `0.9352 (0.9667)` | `0.8375 (0.4333)` | `0.5873` | `0.9111 (0.9342)` | `0.8000` | `0.9111` | `0.9000` |
| `672` | `0.9646 (0.8421)` | `0.8738 (0.5439)` | `0.4544` | `0.9111 (0.9605)` | `0.8111` | `0.9222` | `0.8444` |
| `673` | `0.9616 (0.8507)` | `0.8986 (0.4627)` | **`0.6267` (FAIL)** | **`0.7444 (0.7763)` (FAIL)** | `0.8222` | `0.9222` | `0.7667` |
| `674` | `0.9899 (0.9403)` | `0.9480 (0.6567)` | `0.5982` | `0.9111 (0.9737)` | `0.8111` | `0.9111` | `0.8333` |
| `675` | `0.9438 (0.8955)` | `0.9134 (0.5970)` | **`0.6287` (FAIL)** | `0.9222 (0.9737)` | `0.7889` | `0.9111` | `0.8111` |

### 4.3 Post-Run Root-Cause Diagnosis (No Retroactive Retuning)

1. **`F5a.3` (`0.6267` on `s673`, `0.6287` on `s675`, vs. real `0.9590` mean AUROC):** Shuffling `z_vis` across unseen concepts destroys all concept-specific visual information (`-0.380` AUROC drop), leaving only **target-property marginal base-rate prevalence** (`P(y=1 | property)`): frequent properties (`tactile:is_hard`, `made_of_metal`) appear disproportionately in `unseen_pos`, whereas rare artifact materials (`made_of_ceramic`, `made_of_leather`, `made_of_cotton`) appear disproportionately in `unseen_neg` (animals). Computing pooled AUROC without within-property centering mixes property base rate (`~0.58` even with completely zeroed/random `z_vis`) with concept-level cross-modal signal.
2. **`F5b` (`0.7444` on `s673` vs. `0.9111–0.9222` on `4/5` seeds):** Classic cold-start sampling bias in greedy uncertainty sampling (Dasgupta & Hsu 2008). When the first `4` blind warmup probes (`order[0:4]`) are class-imbalanced, one vote bucket (`v = 0` or `v = 1`) in `BoundedBOCPDTracker` starts starved of observations, skewing `predict_log_odds` and trapping subsequent greedy `min |log_odds|` queries in a single-side feedback loop instead of balancing evidence across both consensus-leaning and disputed items. Both findings will be addressed cleanly in a fresh-seed follow-up contract (`681–685`) without altering this frozen Phase F.3 record.
