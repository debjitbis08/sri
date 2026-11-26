# Memory interface v6 pilot 3: learned routes with a description-length price (plan)

2026-11-26. After [pilot 2](memory-interface-v6-pilot2.md) the user ruled that routing must be learned ("Routing
can't be fixed. It has to be learned.") and chose the complexity-price option ("ya lets go with option 2"). The
design and constants are mine. Probe seed 520, heads only, v5's world; `experiments/memory_interface_v6_pilot3.py`.
Prior work: [learned routing with a complexity price](prior-work.md#learned-routing-with-a-complexity-price-2026-11-26).

## Design

- **Senses and heads** as pilot 2: relation r reads E_r = normalize(E_lin + s_r E_nl), with K = 4 soft-OR bilinear
  heads.
- **Learned gate.** s_r is a hard-concrete gate with a learned logit a_r. During training it is sampled; at the end
  the deterministic test-time value is used. "Open" means that value is above 0.5. The logits start where
  P(s_r > 0) = 0.5.
- **Weights** train on the balanced BCE of all told rows with sampled gates. There are no check rows.
- **Gate objective**, a two-part code length per relation:
  m_r · nll_r + PRICE_r · P(s_r > 0), summed and divided by Σ m_r.
  - nll_r is the batch estimate of the mean per-row negative log-likelihood of r's told rows: independent Bernoulli
    over all n candidates, unbalanced, so it is a proper likelihood.
  - **PRICE_r = (k/2) log m_r**, a BIC-style price with k = the relation's own head parameters (2KH + K = 516):
    1,014 nats at 51 told rows and 1,730 at 819.
  - The price is derived, not tuned: no run informed it. It does not charge for E_nl's shared parameters.
- **Schedule** as pilot 2: constant learning rate 3e-3 to 90%, then cosine.

## Fits (4)

| arm | gates | fractions |
|---|---|---|
| `learned` | learned as above | 0.05, 0.8 |
| `closed-all` | fixed at 0; all told rows | 0.05, 0.8 |

Pilot 2's `routed`, `open` and `closed` (same seed and schedule, trained on 80% of told rows) are the references
for the rule-set gate and for opening everything.

## Readings (fixed before the run)

Heads exact on untold rows.

- **`closed on perm at 51`**: no perm relation open at the end of `learned` f0.05.
- **`opens parity at 819`**: at least 4 of the 7 parity relations open at the end of `learned` f0.8.
- **`learned matches closed at 51`**: perm map exact ≥ `closed-all`'s − 0.02.
- **`learned approaches routed at 819`**: parity map exact ≥ pilot 2 `routed`'s − 0.10 (that is, ≥ 0.90) and ≥
  `closed-all`'s + 0.10.
- Also reported: gate trajectories (logit, P(open), test-time value) and per-row NLL, every 2,000 updates.

**Expected [hypothesis]**:
- At 819, parity's NLL gain from E_nl (819 rows times several nats each) far exceeds its 1,730-nat price, so its gates
  open.
- At 51 rows the price and the possible gain from memorising are of the same order, so the outcome there is open.
  Perm, which fits linearly, gains little and should close.
- Risks: a gate that closes early never lets E_nl learn, so it may never reopen (most likely for parity if E_nl
  learns slowly); and BIC's raw parameter count may misprice either way.

## Computation

`reports/memory-interface-v6-pilot3-runtime.json`. 4 fits on 4 workers, about 35 minutes wall.

## Results (ran 2026-11-26)

Heads exact on untold rows (F1 in brackets), seed 520. 40 min wall for 4 fits.

| fit | gates open at end | perm map | perm set | parity map | parity set | cond map | cond set |
|---|---|---|---|---|---|---|---|
| `learned` f0.8 | all 7 parity; cond sets 14, 19 | 1.000 | 1.000 | 0.866 | 0.688 | 1.000 | 0.857 |
| `closed-all` f0.8 | none | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.667 |
| pilot 2 `routed` f0.8 | 7 parity; cond set 14 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pilot 2 `open` f0.8 | all | 0.999 | 0.539 | 0.861 | 0.649 | 0.704 | 0.431 |
| `learned` f0.05 | parity set 13 only | 0.798 | 0.220 | 0.000 | 0.000 | 0.174 | 0.000 |
| `closed-all` f0.05 | none | **0.955** | **0.802** | 0.002 | 0.000 | 0.044 | 0.002 |

Readings:

- **`closed on perm at 51`: pass.** Every perm gate closed by 8,000 updates (P(open) 0.01). Only parity set 13 opened:
  its per-row NLL started at 281 nats, so the gain from opening exceeded the 1,014-nat price early.
- **`opens parity at 819`: pass.** All 7 parity gates opened (P(open) 0.96 by 8,000 updates), plus cond sets 14 and 19.
  This is the same pattern as pilot 2's rule-set gates, now learned.
- **`learned matches closed at 51`: fails.** Perm maps 0.798 against 0.955; sets 0.220 against 0.802.
- **`learned approaches routed at 819`: fails.** Parity maps 0.866 against `routed`'s 1.000 (bar 0.90); parity told
  rows 0.956, so it underfits.

What it shows:

- **The learned gates choose the right routes.** At 819 rows the price-based gates open exactly where the linear code
  cannot fit, and stay closed for perm and cond maps. At 51 rows they keep perm closed with no check rows. The route
  decision itself works.
- **The early exploratory phase costs accuracy.** Gates start at P(open) = 0.5 and take about 8,000 updates to decide.
  Meanwhile every relation sometimes reads the nonlinear code, so the shared bases and E_nl are shaped as in `open`.
  At 819, parity (0.866) lands where pilot 2's `open` did (0.861), not where `routed` did (1.000); `routed` trained
  linearly first and opened parity at 10,000. At 51 rows, perm loses against `closed-all` although its gates were
  closed for the last 40,000 updates. Two causes are possible and not separated: the first 8,000 updates with
  sampled gates, and relation 13 memorising through the shared bases.
- **Holding out check rows was expensive.** `closed-all` at 51 rows (all 51 told rows) reaches perm maps 0.955 and
  sets 0.802, against pilot 2's `closed` (41 rows) at 0.750 and 0.302. Pilot 2's 51-row comparisons were all made
  with this handicap. The price-based gate needs no held-out rows.

One seed, the selection seed; nothing confirmed. The evident lever is how the gates start: closed-biased (small
P(open) at init) so the nonlinear code is explored gently, at the risk that a gate never opens. Choosing it is the
user's decision.
