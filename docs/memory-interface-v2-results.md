# Memory interface v2: results

Ran 2026-11-25 under the [frozen contract](memory-interface-v2.md) (contract and wrapper at 29c9090; v1's runner).
Seeds 529–532, 12 fits, GPU. Reports: `reports/memory-interface-v2.json`, `-summary.json`, `-runtime.json`.

**Outcome: at n = 64 the sense encoder lets both components infer untold facts (heads 0.31, snap 0.22 of untold map
rows, against 0.00 in v1). At n = 256 and 1,024 neither component fitted even told rows, so the contract's questions
are not answered there. A diagnostic traced the failure to the encoder's code norms, and
[v3](memory-interface-v3.md) repeats the study with unit-norm codes.**

## Readings

| Reading | n = 64 | n = 256 | n = 1,024 |
|---|---|---|---|
| `heads fit`, `predictor fit` | yes | **no** | **no** |
| `<arm> holds` | no arm | no arm | no arm |
| `snap`, `snap-critic`, `shortlist-query` match full | yes | — (no fit) | — (no fit) |
| `critic separates` | no (false rejects 0.11) | no | no |
| `critic adds` | no (gain 0.01 / 0.09 / −0.05 / 0.02) | no | no |

## n = 64: rules are inferred, partly

| Single hop, untold rows (seed means) | heads | snap |
|---|---|---|
| map exact | 0.31 | 0.22 |
| set F1 | 0.28 | 0.30 |

Told rows were exact for both. The snap on untold map rows was valid but wrong in 51% of its members (v1: 98–99%).
The critic accepted 2.5% of wrong candidates there but rejected 11% of right ones, so it fails `critic separates` and
its gain over the snap is inconsistent across seeds. Told-row walks to depth 64 were exact for `heads-all`, `snap` and
`snap-critic` in every seed (console output kept in `reports/memory-interface-v2-walk-posthoc-n64-console.txt`; the
read was stopped at n = 256, where the components had not fitted).

## n ≥ 256: no fit

Single-hop exact was 0.00 on told rows for both components in every seed (F1 0.004–0.04, chance level). The heads' loss
stayed at 0.36–0.65 throughout training (n = 64: 0.001). The encoder's codes grew to median norms of 430–530 at
n = 256 and 1,340–1,650 at n = 1,024 (16 at n = 64). They became nearly collinear: the median cosine to the nearest
other code was 0.93–0.99 (0.71 at n = 64). The heads' gates are sigmoids of bilinear forms in these codes, so they
saturate.

**Diagnostic** (`experiments/memory_interface_v2_fit_diagnostic.py`, probe seed 520, heads only, full update budgets,
not part of the contract):

| Variant | told map exact, n = 256 / 1,024 | untold map exact | told set exact |
|---|---|---|---|
| v2 as frozen | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| learning rate 3e-3 | 0.36 / 0.24 | 0.12 / 0.09 | 0.04 / 0.05 |
| unit-norm codes × learned gain | 1.00 / 0.92 | 0.42 / 0.29 | 1.00 / 0.82 |

**[read]** Free per-entity codes (v1) did not show this, because each code only receives its own gradient. An encoder
shares parameters across entities, and without a norm bound the shared direction grows. Bounding the norm is enough.

## Computation

9,890 s wall with 4 GPU workers; 39,528 worker CPU seconds (heads 7,023, predictor 4,103, reads 28,401). Reads were
expensive at n ≥ 256 because the unfitted heads accepted many candidates (`snap-critic` 519 head evaluations per row
at n = 1,024). Diagnostic: 6 heads-only fits, 260 s (n = 256) and 1,325 s (n = 1,024) wall each, run in parallel.
Before freezing: two smoke runs on seed 528 (`reports/memory-interface-v2-smoke*.json`).
