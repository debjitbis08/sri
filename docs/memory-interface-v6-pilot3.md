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
