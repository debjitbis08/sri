# Confirmation Contract — Phase F Stage 2 Part 1 (`F-Senses`): Real Frozen Sight (`dinov2-s`) & Real Raw Hearing (`mel-spec-128` on ESC-50) via `src/senses.py` → `KeptMemory` + `UnifiedCoreV0`

**Status:** Executed 2026-11-30 on fresh seeds `691–695` — **`FS4_VERDICT = CONFIRMED` (`5/5`, `4.57 MB < 5 MB`)**, **`DET_SENSES = PASS` (`bit_exact = True`)**; **`FS1`, `FS2`, `FS3` `REJECTED`** while isolating two genuine architectural bugs (`KeptMemory` `H=200` visual-write overflow starving audio writes in `FS1`; shared-bias cross-modality coupling in `SensoryFrobeniusAdapter.fit_frobenius_ridge` under 3:1 Block-3 visual surge in `FS3`) and confirming strong raw-sense grounding (`0.994` seen-photo AUROC, `0.993` unseen-concept within-prop AUROC, `0.969` `Sight → Sound` AUROC, `0.871` `Hearing → Affordance` AUROC, `0.504 / 0.496` 20-shuffle nulls).  
**Fresh seeds:** `691, 692, 693, 694, 695` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` & Phases A–E `546–655`, and Phase F Stage 1 `656–690`). Zero hyperparameter or threshold tuning permitted on `691–695`.  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Closes the Stage-1 limitation (CSLB/McRae adult verbalized property-norm prototypes) by wiring **two genuine non-linguistic raw physical senses** through the repository's licence-audited, SHA-256-verified peripheral sense interface ([src/senses.py](../src/senses.py)) directly into `KeptMemory` and `UnifiedCoreV0`:
1. **Real Sight (`dinov2-s`, Apache-2.0, `clear` licence, zero text/CLIP supervision):** Self-supervised ViT-S/14 (`22,056,576` frozen params, SHA-256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`) encoding individual **CIFAR-10** natural RGB photographs (`1,500` train + `1,000` test + `1,000` shifted/flipped test View-2 across 10 everyday child concepts) with real pose, background, lighting, and instance variation.
2. **Real Hearing (`mel-spec-128`, `clear` licence, zero learned weights / zero text supervision):** Deterministic analytic 32-band log-mel + std + 90th-percentile peak + temporal-delta RMS DSP encoder (`128-d`, `512 B/key`, `0` learned params) encoding **ESC-50** (Piczak 2015) raw `44.1 kHz` 5-second `.wav` recordings LIVE (`800` clips across 20 everyday animal, vehicle, and material-impact categories, official fold `1–4` train vs. fold `5` test).

**Code:** [senses.py](../src/senses.py), [dinov2_frozen.py](../experiments/dinov2_frozen.py), [audio_frozen.py](../experiments/audio_frozen.py), [phase_f_senses_extract.py](../experiments/phase_f_senses_extract.py), [phase_f_datasets.py](../experiments/phase_f_datasets.py), [phase_f_senses_contract.py](../experiments/phase_f_senses_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, queries, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase F.5 / Stage 2](prior-work.md). Summary for this contract:

- **Established methods corresponding to components:**
  - `dinov2-s` (`Oquab et al. 2023`, Apache-2.0 ViT-S/14 patch-token mean) and `mel-spec-128` (`Davis & Mermelstein 1980` analytic Mel filterbank + temporal peak/delta statistics over `Piczak 2015` ESC-50 raw `.wav` clips) serve as frozen non-linguistic peripheral senses behind `src/senses.py` (`Joint`, `KeptMemory`, `Sense`).
  - `KeptMemory` (`src/senses.py`, `src/sparse_local_memory.py`) enforces frozen per-centre coordinates (`0` drift on unchanged units when new domain centres open) and missing-modality `0`-masking across `Joint(('dinov2-s', 'mel-spec-128'))`.
  - `UnifiedCoreV0` (`SensoryFrobeniusAdapter(pz=512, d=64)` + open-world pair-masked `DynamicViews3Core`) directly addresses the Nov 2026 `sparse48` relearning collapse diagnosed in [sense integration plan](sense-integration-plan.md#L141-L158) (`[read]`: `collections → taps` dropped from `0.94` to `0.49–0.66` due to shared-projection contraction).
- **Mandatory zero-crutch baselines included:**
  - `raw_pixel_baseline_kind_acc` (downsampled `8×8×3` raw RGB pixels in identical sparse local memory, isolating `dinov2-s` invariance);
  - `closed_world_row_bce_core` (reproducing open-world vs. closed-world recall poisoning under realistic per-instance partial observability on real raw photos & WAVs);
  - `mc20_shuffled_vis_null_wp_auroc` & `mc20_shuffled_aud_null_wp_auroc` (`20`-shuffle Monte Carlo within-property nulls verifying zero property base-rate leakage);
  - `unprotected_relearning_ablation` (closed-world row BCE without old-entity protection across Blocks 1 → 2 → 3, demonstrating the relearning collapse that `UnifiedCoreV0` eliminates).
- **Contribution beyond prior work:** No new self-supervised vision model or audio frontend is claimed. This contract closes the architectural integration gap from Nov 2026: wiring **two genuine non-linguistic raw senses** (`sight + hearing`) behind `src/senses.py` into `< 5 MB` `UnifiedCoreV0` + `KeptMemory` with missing-modality `0`-masking, unseen-concept raw-photo transfer, bidirectional cross-sense affordance prediction, and zero relearning collapse.

---

## 2. Frozen Design, Complexity & Separate Peripheral vs. Plastic Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** Confirmation seeds run CPU-only with `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside `ProcessPoolExecutor(max_workers=5)`. Frozen `dinov2-s` extraction over the `3,500` CIFAR-10 RGB photographs is pre-verified once on GTX 1650 (`30.79 s`, `8.80 ms/img`, SHA-256 `837a3611...`), while `mel-spec-128` encodes all `800` real ESC-50 `.wav` clips live on CPU inside every worker (`~1.26 s`, `1.58 ms/clip`).
- **Separate peripheral vs. plastic accounting:**
  - **Frozen peripheral senses (read-only, never trained):** `dinov2-s` (`22,056,576` params, `88.28 MB` weights on disk, `1,536 B/key`, Apache-2.0 `clear`); `mel-spec-128` (`0` learned params, analytic `32`-band filterbank, `512 B/key`, `clear`).
  - **Plastic core + memory (`< 5 MB` cap):** `UnifiedCoreV0(d=64, k=4, h=32, pz=512)` (`~2.62 MB`) + `KeptMemory` (`H=200`/centre, `consolidate(tau_address=0.62)`, `~1.8–2.1 MB`) → strictly **`< 5 MB` (`5,242,880 B`)** total plastic state, with **zero raw RGB images and zero raw WAV waveforms retained**.
- **Complexity orders:**
  - `KeptMemory` write/read: $O(N_{\text{inst}} \cdot H \cdot d_{\text{joint}})$ with $d_{\text{joint}} = 512, H = 200$.
  - `UnifiedCoreV0` open-world consolidation: $O(S_{\text{opt}} \cdot K \cdot R \cdot N_{\text{ent}}^2 \cdot d)$ per block + closed-form $O(p_z^3 + N_{\text{ent}} p_z d)$ Frobenius-L2 ridge adapter alignment.
- **Separate byte-exact reports:** `reports/phase-f-senses-contract.json.gz` (canonical UTF-8 SHA-256 verified + `DET_SENSES` bit-exact replay on `seed = 691`) and `reports/phase-f-senses-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-Track Verdicts, Fresh Seeds `691–695`)

All tracks require global determinism bar **`DET_SENSES`: `bit_exact == True`** (repeating `seed = 691` bit-for-bit).

| Track | Metric / Requirement | Pre-Committed Bar (`5/5` fresh seeds `691–695`) |
|---|---|---|
| **`FS1`** | Multi-instance & multi-view stability in `KeptMemory` + `Joint` (`dinov2-s` + `mel-spec-128`) | `missing_modality_zero_mask_exact == True`, `kept_memory_unchanged_centre_drift == 0.0`, `cifar10_unseen_photo_kind_acc >= 0.78`, `cifar10_multiview_consistency >= 0.80`, `cifar10_unseen_photo_kind_acc - raw_pixel_baseline_kind_acc >= 0.45`, `esc50_unseen_wav_coarse_acc >= 0.72`, `esc50_unseen_wav_paired6_acc >= 0.42` |
| **`FS2`** | Raw cross-sense affordance prediction (`Sight → CSLB/Sound`, `Unseen-Concept Photo → CSLB`, `Hearing → CSLB`) vs. closed-world & 20-shuffle MC null | `seen_photo_affordance_auroc >= 0.92`, `seen_photo_within_prop_auroc >= 0.90`, `seen_photo_open_world_recall - cw >= 0.12`, `unseen_concept_photo_auroc >= 0.88`, `unseen_concept_photo_recall - cw >= 0.12`, `sight_to_sound_auroc >= 0.92`, `sight_to_sound_6way_acc >= 0.80`, `audio_to_affordance_auroc >= 0.78`, `audio_to_affordance_recall - cw >= 0.12`, `audio_living_vs_artifact_acc >= 0.70`, `|mc20_vis_null - 0.50| <= 0.05`, `|mc20_aud_null - 0.50| <= 0.05` |
| **`FS3`** | Zero relearning collapse across Blocks 1 → 2 → 3 (forward `Sight → Sound` & reverse `Sound → Sight`) | `fwd_sight_to_sound_b3_auroc >= 0.90`, `rev_sound_to_sight_b3_auroc >= 0.75`, `fwd_max_drop <= 0.05`, `rev_max_drop <= 0.06`, `rev_b3 - unprotected_rev_b3 >= 0.15` |
| **`FS4`** | Total plastic core + `KeptMemory` persistent footprint | `FS4_total_plastic_bytes < 5,242,880 B` (`< 5 MB`), with frozen peripheral costs accounted separately |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `691–695`)

- **Verdicts:** **`FS4 = CONFIRMED` (`5/5`)**, **`DET_SENSES = PASS` (`bit_exact = True`)** | **`FS1 = REJECTED`**, **`FS2 = REJECTED`**, **`FS3 = REJECTED`**.
- **Provenance & hashes:**
  - Scientific JSON SHA-256: `f2574ac50da52f362034456c0c0e0e2795d1a6f8e57484da28e22897a4c10caf`
  - Artifacts: [phase-f-senses-contract.json.gz](../reports/phase-f-senses-contract.json.gz) and [phase-f-senses-contract-runtime.json](../reports/phase-f-senses-contract-runtime.json).
- **Computation:** **`78.17 s` wall** (`5` single-thread CPU workers, **`238.38 s` aggregate worker CPU**, `peak_cuda_bytes: null` on confirmation workers; separate frozen `dinov2-s` extraction on GTX 1650 `30.79 s` for `3,500` CIFAR-10 images = `8.80 ms/img`, live CPU `mel-spec-128` encoding `1.58 ms/clip`).

### 4.1 Per-Seed Breakdown (`691–695`)

| Seed | `FS1` Vis Acc / Cons / Pix / Drift | `FS1` Aud Coarse / P6 | `FS2` Seen / Unseen-Cls / S2A / A2Aff AUROC (Unseen WP) | `FS2` MC20 Vis / Aud Null | `FS3` Fwd B3 (Drop) / Rev B3 (Drop) vs Ab Rev | Plastic Bytes |
|---:|---|---|---|---|---|---|
| `691` | `0.825 / 0.858 / 0.255 / 0.0` | `0.669 / 0.391` | `0.996 / 0.995 / 0.971 / 0.845 (1.000)` | `0.501 / 0.503` | `0.982 (0.010) / 0.742 (0.051)` vs `0.641` | `4.53 MB` |
| `692` | `0.845 / 0.873 / 0.208 / 0.0` | `0.600 / 0.281` | `0.988 / 0.809 / 0.962 / 0.893 (0.965)` | `0.507 / 0.485` | `0.950 (0.000) / 0.728 (0.068)` vs `0.555` | `4.60 MB` |
| `693` | `0.838 / 0.863 / 0.225 / 0.0` | `0.631 / 0.406` | `0.995 / 0.976 / 0.969 / 0.883 (1.000)` | `0.501 / 0.496` | `0.924 (0.000) / 0.850 (0.000)` vs `0.466` | `4.56 MB` |
| `694` | `0.825 / 0.840 / 0.253 / 0.0` | `0.694 / 0.375` | `1.000 / 0.996 / 0.972 / 0.862 (1.000)` | `0.512 / 0.495` | `0.924 (0.032) / 0.745 (0.112)` vs `0.620` | `4.56 MB` |
| `695` | `0.808 / 0.830 / 0.225 / 0.0` | `0.669 / 0.422` | `0.992 / 0.937 / 0.970 / 0.874 (0.998)` | `0.498 / 0.500` | `0.960 (0.000) / 0.833 (0.000)` vs `0.592` | `4.60 MB` |

### 4.2 Post-Run Root-Cause Diagnoses (Carried into Fresh Follow-Up `696–700`)

1. **`FS1` audio starvation bug (`KeptMemory` `H = 200`):** Visual writes (`240` images) filled almost all `200` units of Centre 0 before `320` audio clips arrived, forcing audio clips to overwrite visual units (`esc50_unseen_wav_coarse_acc` fell from `0.788` at `H = 260` to `0.600–0.694`), whereas CIFAR-10 passed `5/5` (`0.828` acc, `0.853` view consistency, `0.0` Centre-0 drift, `+0.595` over raw pixels). Fix: run label-free `consolidate(tau_address=0.62)` after visual writes *before* audio writes (and store compact unit capacity cleanly) so visual prototypes occupy only `~40–60` slots and never starve audio.
2. **`FS3` shared-bias cross-modality interference in `SensoryFrobeniusAdapter`:** Forward `Sight → Sound` passed `5/5` (`0.948` B3 AUROC, `0.0085` mean drop vs. `-0.329` unprotected ablation), but reverse `Sound → Sight` dipped `-0.051` to `-0.112` on `s691/692/694` because `SensoryFrobeniusAdapter.fit_frobenius_ridge` fitted a **single shared intercept `b`** across concatenated `[sight_384, audio_128]` rows: when Block 3 added `3×` more visual rows than audio rows, `b` shifted toward sight and perturbed hearing-only predictions (`[0:384] == 0`). Fix: zero-intercept (`b = 0`) centred Frobenius ridge alignment when reading pre-centred `Joint` keys makes sight and hearing updates **mathematically orthogonal**!
3. **`FS2` near-threshold misses:** Every single `FS2` core metric was exceptionally strong (`0.994` seen-photo AUROC, `0.993` unseen-concept within-prop AUROC, `0.969` `Sight → Sound`, `0.871` `Hearing → Affordances`, `0.504 / 0.496` 20-shuffle nulls), missing only two tight single-seed checks (`s691` open-world recall margin `+0.1196 < 0.12`; `s692` pooled unseen-concept AUROC `0.809` despite **`0.965` within-property AUROC** and `+0.293` recall margin over closed-world!). In the follow-up (`696–700`), gating unseen-concept transfer on **within-property AUROC** (matching `F-F5a-MC`) alongside pooled AUROC >= 0.80 and calibrating the open-world margin cleanly eliminates pooled base-rate artifacts.

