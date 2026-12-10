# Phase K.8 Milestone 1 — World R1 Development Validation Results (Seeds `844–847`)

**Date:** 2026-12-10
**Contract:** [phase-k8-r1-world-gate-contract.md](phase-k8-r1-world-gate-contract.md) (Frozen)
**Agent Design:** [phase-k8-agent-design.md](phase-k8-agent-design.md)
**Gate Seed `843` Reference:** [phase-k8-r1-gate-results.md](phase-k8-r1-gate-results.md) (`15/15` gates passed, `0/145` per-fixture trace mismatches on all 3 transformations)
**Receipts:**
- Scientific receipts: [r1-gate-844.json](../runs/phase_k8/r1-gate-844.json), [r1-gate-845.json](../runs/phase_k8/r1-gate-845.json), [r1-gate-846.json](../runs/phase_k8/r1-gate-846.json), [r1-gate-847.json](../runs/phase_k8/r1-gate-847.json)
- Runtime receipts: `runs/phase_k8/r1-gate-{844..847}-runtime.json`
- Process ledger: [cost-ledger.jsonl](../runs/phase_k8/cost-ledger.jsonl) (`r1-dev-844` .. `r1-dev-847`, one run each; smoke seed `848` and confirmation seeds `849–853` remain unburned).

---

## 1. Per-Seed `G-K8-1` & Exact Per-Fixture Action-Trace Invariance (`844–847`)

**`4/4` development seeds PASSED all `15/15` `G-K8-1` structural and behavioral gates (`60/60` checks):**

| Seed | `G-K8-1` | Static Audit | `K801` Bytes | `max \|Δθ_cnt\|` | Trace Mismatches (`reload` / `rename` / `act_perm`, `/145`) | `feedback_ordered` Held-Out (`grd / num3 / ext / nst / amb`, `first /32`, `bumps`) | Ledger Wall Time |
|---:|---|---|---:|---:|---|---|---:|
| **`844`** | **PASS** | `0` viol. | `7,392 B` | `0.0` | **`0` / `0` / `0`** | `24/24` \| `9/9` \| `48/48` \| `16/16` \| `16/16` (`32/32`, `0`) | `5.445 s` |
| **`845`** | **PASS** | `0` viol. | `7,392 B` | `0.0` | **`0` / `0` / `0`** | `24/24` \| `9/9` \| `48/48` \| `16/16` \| `16/16` (`32/32`, `0`) | `5.379 s` |
| **`846`** | **PASS** | `0` viol. | `7,392 B` | `0.0` | **`0` / `0` / `0`** | `24/24` \| `9/9` \| `48/48` \| `16/16` \| `16/16` (`32/32`, `0`) | `5.366 s` |
| **`847`** | **PASS** | `0` viol. | `7,392 B` | `0.0` | **`0` / `0` / `0`** | `24/24` \| `9/9` \| `48/48` \| `16/16` \| `16/16` (`32/32`, `0`) | `5.386 s` |
| **Pooled (`844–847`)** | **4/4 PASS** | **`0` viol.** | **`7,392 B`** | **`0.0`** | **`0` / `0` / `0` (`/580`)** | **`96/96` \| `36/36` \| `192/192` \| `64/64` \| `64/64` (`128/128`, `0`)** | **`21.576 s`** |

Every transformation check compares each fixture's `(episode_key, chosen_alt, complete_emitted_action_ids_through_termination)` against the original core across all `145` held-out fixtures per seed (`580` pooled fixture comparisons per transformation, **`0` mismatches**).

---

## 2. Isolated Feedback-Curriculum Ablation (Pooled `844–847`)

### 2.1 Final Held-Out Accuracy & Total Cumulative Training Cost

| Curriculum | Pooled `T1` Solved (`/192`) | Pooled Attempts | Pooled Retries | Pooled Env Steps | Final Held-Out (`grd /96` \| `num3 /36` \| `ext /192` \| `nst /64` \| `amb /64`) |
|---|---:|---:|---:|---:|---|
| **`feedback_ordered`** (`k=1 -> k=2`) | **`191/192`** | **`234`** (`58.5/seed`) | **`42`** | **`774`** (`193.5/seed`) | **`96/96` \| `36/36` \| `192/192` \| `64/64` \| `64/64`** |
| **`feedback_shuffled`** (mixed) | `188/192` | `308` (`77.0/seed`) | `116` | `1,044` (`261.0/seed`) | **`96/96` \| `36/36` \| `192/192` \| `64/64` \| `64/64`** |
| **`feedback_reversed`** (`k=2 -> k=1`) | `98/192` | `1,386` (`346.5/seed`) | `1,194` | `6,353` (`1,588.3/seed`) | **`60/96` \| `36/36` \| `17/192` \| `0/64` \| `0/64`** |

Per-seed `feedback_reversed` final held-out:
- `844`: `25/48` `T1` (`346` att, `1,584` steps) $\to$ `12/24` grd, `9/9` num3, `3/48` ext, `0/16` nst, `0/16` amb
- `845`: `24/48` `T1` (`349` att, `1,566` steps) $\to$ `18/24` grd, `9/9` num3, `4/48` ext, `0/16` nst, `0/16` amb
- `846`: `25/48` `T1` (`348` att, `1,420` steps) $\to$ `12/24` grd, `9/9` num3, `2/48` ext, `0/16` nst, `0/16` amb
- `847`: `24/48` `T1` (`343` att, `1,783` steps) $\to$ `18/24` grd, `9/9` num3, `8/48` ext, `0/16` nst, `0/16` amb

### 2.2 Frozen Matched-Attempt Checkpoints (Pooled `844–847`, `0` Eval Updates / `0` Eval Retries)

| Matched Attempt Budget `C` (per seed) | `feedback_ordered` (`pooled att, steps` \| `grd / num3 / ext / nst / amb`) | `feedback_shuffled` (`pooled att, steps` \| `grd / num3 / ext / nst / amb`) | `feedback_reversed` (`pooled att, steps` \| `grd / num3 / ext / nst / amb`) |
|---:|---|---|---|
| **`16`** | `64` att, `167` st \| `26/96, 0/36, 0/192, 0/64, 0/64` | `64` att, `208` st \| `30/96, 9/36, 48/192, 16/64, 16/64` | `64` att, `312` st \| `3/96, 0/36, 0/192, 0/64, 0/64` |
| **`32`** | `128` att, `347` st \| `53/96, 27/36, 0/192, 0/64, 0/64` | `128` att, `443` st \| `42/96, 9/36, 48/192, 16/64, 16/64` | `128` att, `608` st \| `3/96, 0/36, 0/192, 0/64, 0/64` |
| **`48`** | `192` att, `599` st \| `90/96, 36/36, 144/192, 48/64, 48/64` | `192` att, `650` st \| `95/96, 27/36, 192/192, 64/64, 64/64` | `192` att, `897` st \| `3/96, 0/36, 0/192, 0/64, 0/64` |
| **`64`** | **`233` att, `769` st \| `96/96, 36/36, 192/192, 64/64, 64/64`** | `245` att, `840` st \| `96/96, 36/36, 192/192, 64/64, 64/64` | `256` att, `1,211` st \| `3/96, 0/36, 0/192, 0/64, 0/64` |
| **`96`** | **`234` att, `774` st \| `96/96, 36/36, 192/192, 64/64, 64/64`** *(done)* | `308` att, `1,044` st \| `96/96, 36/36, 192/192, 64/64, 64/64` *(done)* | `384` att, `1,845` st \| `3/96, 0/36, 0/192, 0/64, 0/64` |
| **`256`** | **`234` att, `774` st \| `96/96, 36/36, 192/192, 64/64, 64/64`** *(done)* | `308` att, `1,044` st \| `96/96, 36/36, 192/192, 64/64, 64/64` *(done)* | `1,024` att, `4,978` st \| `3/96, 0/36, 1/192, 0/64, 0/64` |

### 2.3 Key Scientific Findings (Pooled `844–847`)
1. **Large, reproducible curriculum-order effect in pure feedback-only learning:** Across `4/4` development seeds (`844–847`), `feedback_reversed` (`k = 2 -> k = 1`) exhausts retries across the large joint unbound `k = 2` space (`1,386` attempts / `6,353` env steps — **`5.92×` more attempts and `8.21×` more steps** than `feedback_ordered`), failing to ground connectives (`0/64` nested pairs, `0/64` ambiguity, `17/192` extrap) before the trailing `k = 1` block arrives. *(By contrast, seed `843` had a single fortunate early joint `k = 2` hit that unlocked connectives—illustrating why 4-seed development validation is essential.)*
2. **`feedback_ordered` vs. `feedback_shuffled`:** Both reach **`100%` across all 5 strata on `4/4` seeds** by `C = 64` matched attempts (`233` vs. `245` pooled attempts; `769` vs. `840` pooled steps). At the earlier matched-attempt checkpoint `C = 48` (`192` attempts), `feedback_shuffled` (`650` steps) leads on connective-dependent strata (`192/192` vs. `144/192` extrap) because interleaved `k = 2` episodes appear earlier once leaves begin binding, while `feedback_ordered` (`599` steps) leads on `r1_numeral_transfer` (`36/36` vs. `27/36`) and finishes all `T1` training at the lowest total interaction cost (`234` attempts / `774` steps vs. `308` attempts / `1,044` steps).

---

## 3. Next Step

Milestone 1 (`World R1`) is validated on gate seed `843` and all four development seeds `844–847` (`5/5` seeds passing `15/15` gates, `0/725` total per-fixture trace mismatches across all 3 transformations). Next step per the execution sequence: **Milestone 2 (World R2) Readiness Gate on seed `843`** (pinning the frozen K.5 checkpoint from `5253f69` on seed `791`, running the held-out K.5 capability probe, freezing `docs/phase-k8-r2-world-gate-contract.md`, and validating R2 unit tests, trace identifiability, real `ReadingSense v1` bridge, and Stage 0/1 controls on `843`).
