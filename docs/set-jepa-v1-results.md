# Set-space JEPA v1: results

Ran 2026-11-24 under the [frozen contract](set-jepa-v1.md) (runner and contract at f212602; clean tree). Seeds
508–511, 16 fits. Reports: `reports/set-jepa-v1.json`, `-summary.json`, `-runtime.json`.

**Outcome: as predicted. Structure in the space gives composition only together with a predictor that respects
it.** The additive set space with a linear predictor (`struct-lin`) is the only arm whose untaught two-hop chains come
out right with the prediction kept in latent space (retrieval 0.89, F1 0.84, against 0.38–0.60 and 0.25–0.54).
`structure helps composition` holds for the linear predictor (gain 0.26–0.31 in every seed) and not for the MLP
predictor (0.06–0.15). Cleanup between hops is not needed by the reading (+0.06 F1). No arm reaches converse; union is
discovered by both linear arms, intersection is partial in both.

## Readings

| Arm | `fits` | `composes` | `cleanup needed` | converse | intersection | union | union `representable` |
|---|---|---|---|---|---|---|---|
| `struct-lin` | yes | **yes** | no | no | partial | **discovered** | yes |
| `struct-mlp` | yes | no | no | no | no | partial | no |
| `free-lin` | yes | no | no | no | partial | **discovered** | no |
| `free-mlp` | yes | no | no | no | no | partial | no |

`structure helps composition`: `lin` **yes**, `mlp` no. `structure helps <type>`: no for every type and predictor
(union is discovered in both linear arms).

## Chains (16 untaught two-hop chains of sparse relations, answer density 0.08; seed means)

| Arm | training F1 | first hop F1 | `latent` retrieval / F1 | `cleanup` retrieval / F1 | `oracle` retrieval / F1 |
|---|---|---|---|---|---|
| `struct-lin` | 0.98 | 0.97 | **0.89 / 0.84** | 0.94 / 0.90 | 0.97 / 0.91 |
| `struct-mlp` | 0.96 | 0.95 | 0.49 / 0.35 | 0.51 / 0.38 | 0.53 / 0.39 |
| `free-lin` | 0.96 | 0.94 | 0.60 / 0.54 | 0.62 / 0.56 | 0.64 / 0.57 |
| `free-mlp` | 0.91 | 0.84 | 0.38 / 0.25 | 0.39 / 0.25 | 0.45 / 0.30 |

Retrieval chance is about 1/48.

- **Every arm fits single hops; only `struct-lin` carries them into a second.** In the other arms even the true
  intermediate set (`oracle`) gives 0.30–0.57. Their second hop fails because a set's embedding is not something their
  predictor was trained on, whether or not the first hop was right. This follows from the design **[derived]**:
  training contexts are singletons, and only an additive space with a linear predictor turns a set into a sum of
  singleton predictions.
- **The structured space alone does not do it.** `struct-mlp` has the same additive space as `struct-lin` and
  composes no better than the free arms (`oracle` 0.39). The structure that matters is shared by the space and the
  operator: a predictor that is linear on an additive set code maps a union to the union of its images (a
  homomorphism of the set algebra).
- **Staying in latent space costs `struct-lin` 0.06 F1 against cleanup** (0.84 against 0.90), below the reading's
  0.10. Cleanup recovers nearly all of what the true intermediate set gives (0.90 against 0.91), so the remaining
  error is in the second hop. Whether it is the multiset sum (an answer reached by two paths counted twice) was not
  measured.

## Held-out relations (new code fitted in latent loss, shared parameters frozen; probe F1, seed means)

| Arm | converse: all rows / 12 rows / control | intersection: all / 12 / control | union: all / 12 / control |
|---|---|---|---|
| `struct-lin` | 0.41 / 0.33 / 0.27 | 0.62 / 0.43 / 0.02 | **0.96 / 0.95 / 0.47** |
| `struct-mlp` | 0.33 / 0.25 / 0.21 | 0.27 / 0.12 / 0.05 | 0.71 / 0.62 / 0.40 |
| `free-lin` | 0.35 / 0.30 / 0.23 | 0.46 / 0.36 / 0.03 | 0.85 / 0.81 / 0.40 |
| `free-mlp` | 0.35 / 0.26 / 0.26 | 0.24 / 0.09 / 0.05 | 0.69 / 0.61 / 0.42 |

- **Union is reached most easily in the additive space** (`struct-lin` 0.95 from 12 rows, 0.88 from 4, retrieval
  0.99), as a sum. `free-lin` also passes the reading (0.81), so `structure helps union` is not met.
- **Intersection has a large gain over control and low F1** (`struct-lin` 0.43 against 0.02, gain ≥ 0.32 in every
  seed). It is not representable with all rows either (0.62): an intersection is not a linear function of the codes
  in a sum space. Retrieval does not separate intersections from controls (0.36 against 0.38), because these sets
  are small (density about 0.04) and many rows share nearly empty sets.
- **Converse is not representable in any arm** (all rows 0.33–0.41), as `linear` in relation overlap v1. Nothing in
  a forward-only latent objective makes the transpose of a relation reachable.

## What this says about the user's view

**[read]** On this fixture, a space built for abstraction gives untaught composition only when the operators acting
on it keep its structure; the same space with a general-purpose predictor does not. **[hypothesis]** The useful notion
is an algebra (a space plus operators that respect its operations), not a geometry alone. That matches what the line
already had with decoder-trained set operators. This study shows the latent objective, with no decoder in training,
keeps the property. Converse needs something the sum space and forward prediction do not supply. Two-way heads did
supply it, in a scoring rather than a latent form.

**Limits.** One synthetic family world at n = 48, d = 32. K = 48 operators for 48 training relations, so the bank was
not forced to share (selection showed K = 24 fails the sparse relations in the `lin` arms). Two-hop chains only. Reads
go through a probe fitted afterwards (retrieval agrees on chains). No EMA or SIGReg variants.

## Computation

Main run: 194 s wall with 6 workers, 1,031 worker CPU seconds (training 699, probe 225, reads 107); 64,000 optimizer,
32,000 probe and 921,600 code-fit updates; largest worker peak RSS 292 MiB (Linux ru_maxrss, KiB). Pre-freeze probes
and smoke run: about 4,700 CPU seconds (`reports/set-jepa-v1-probe-*-runtime.json`, `-smoke-runtime.json`).
