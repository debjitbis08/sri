# Escalation: why the v6 pilot starved, and what breaks at scale (analysis)

2026-11-26. An external review of the [v6 pilot](memory-interface-v6-pilot.md) (commit 240b360), pasted by the user
and checked here against the code and run logs. Claims are tagged as in [prior work](prior-work.md): **[read:
local]** means checked against this repository's code or reports; **[derived]** means an argument, not a
measurement. Corrections to the review are marked. Nothing here was run as an experiment; it informs the next
contract.

## 1. Why escalation was slow at 819 rows

- **Partial linearity hides the stall [read: local].** In v5's parity rule each output coordinate except the last
  multiplies in a second feature with probability 1/2 (`experiments/memory_interface_v5.py`, `rule`), so about half
  of the 10 output bits are linear. While relation 4's fit error stayed at 1.000, its fit loss kept falling
  (0.025 → 0.0146 → 0.0094 → 0.0066 at 0, 8k, 16k and 24k updates: 30–42% per 8,000 updates), so the 10% stall test
  could not fire. The first parity trial came at 30,000 updates (loss 0.0070 against 0.0067 at 22,000).
  *Correction:* the review attributed part of this delay to the cond trial at 20,000–24,000 resetting baselines. That
  trial resets only relation 11's window. Relation 4 was not stalled at 24k–28k (ratios 0.70–0.84), so the delay came
  from the loss itself still falling.
- **A kept step costs 8,000 updates [read: local].** After a kept trial `since[r] = c` and the next trial needs
  TRIAL = 2 more checks, then runs for 2 checks: 4 checks per halving. Going from 0.64 to 0.01 takes 6 halvings, so
  48,000 updates even if the first trial started at 0.
- **Cosine schedule starvation [derived, arithmetic checked].** With lr ∝ ½(1 + cos(πt/T)) and T = 48,000, the
  full-rate equivalent budget is T/2 = 24,000 updates. The share left after t₁ is
  ½[(T − t₁) − (T/π) sin(πt₁/T)]: 1,942 updates after 30k (8.1% of the budget) and 22.7 after 44k. The adaptive rule's
  check (`reports/memory-interface-v6-lambda-check-f0.8.json`) reached λ = 0.01 at 36k, leaving about 600 full-rate
  updates, and ended at all-map exact 0.704. **Any plateau-triggered change inside a decaying schedule is late by
  construction.** Remedies: a schedule that does not decay before the decision (constant, or a warm restart per
  kept trial), or a trigger that does not depend on loss plateaus.
- **Reverting λ is not rollback [read: local; derived].** Restoring λ restores pressure, not weights. With the
  learning rate near zero the penalty cannot shrink u back (|u| / |lin| 0.052 against `fixed`'s 0.047 at 51 rows,
  and perm maps 0.622 against 0.643). This was already listed as a known failure mode in the v6 contract. The repair
  is a weight checkpoint at trial start, restored on rejection.
- **51-row perm is starved by the mixed world [read: local; derived].** v5 has 6 perm relations (indices 0–3, 12,
  17) of 20. With 41 fit rows each, that gives 246 perm rows, against 1,020 in v4's 51-row world, where all 20
  relations are perm-type. All of them share the bases B and the linear path with 14 relations the linear sense
  cannot fit. This plausibly explains `fixed` at 0.643 perm maps and 0.33 set F1, against the probe's 0.97–0.99 and
  0.65–0.83 on v4 at 51 rows. The two causes, fewer rows and shared capacity, have not been separated.
- **Implication [hypothesis].** As frozen, v6's `escalate general` is unlikely to pass on fresh seeds: parity at 819
  starves and perm sets at 51 are low. The run would mainly measure the schedule's failure.

## 2. What breaks at scale

Notation: n entities, P features (n = 2^P here), R relations, s interaction degree, K branches, m_r told rows.

- **A. One global λ for heterogeneous relations [derived].** λ and u are shared, and a trial is kept if any one
  relation's check rows improve (`Escalator.check`). With many relations:
  - λ is driven to roughly the smallest any relation needs.
  - Once u is large, data-poor linear relations read a code with up to d nonlinear directions instead of P linear
    ones, and can overfit along them.
  - Check-miss noise is O(1/√m_chk) per relation, so with "any of R keeps" a spurious keep becomes likely as R
    grows, unless gating is per relation or corrected for multiplicity.

  The repair is per-relation control: each relation mixes a linear and a nonlinear code with its own gate, relaxed
  only when that relation's check rows improve. This is the separate-routes design again
  ([two routes to truth](dual-route-truth-v1-results.md)): shared codes damage the route that needs to stay simple.
- **B. A static code must precompute the features rules need [derived; heuristic bound].** The readout
  E_jᵀ M_r E_i is bilinear in a relation-independent code. The natural way to rank j = f(i) first is
  M_r E(z_i) ≈ E(f(z_i)), which needs E's coordinates to span f's output monomials linearly. Degree ≤ 2 monomials of
  P = 10 features number 10 + 45 = 55 ≤ d = 64, consistent with v5's unpenalised nonlinear sense fitting parity. At
  P = 64 there are 2,016 pairwise and 41,664 triple products. The requirement is sufficient, not proved necessary,
  but the trend is the point: a fixed-width static code cannot precompute every interaction for every relation.
  Relation-conditioned computation, such as multi-hop or relation-specific feature maps, is the alternative.
  Likewise, K-branch soft-OR covers unions of at most K maps (already stated in the v6 contract).
- **C. The episodic store [read: local; derived].**
  - *Key collisions.* For ±1 features and a near-isometric linear sense, Hamming-h neighbours have cosine
    ≈ 1 − 2h/P. Measured on the escalate sense at init (P = 10), Hamming-1 neighbours have mean 0.798 (predicted
    0.80) and max 0.871. At P ≥ 40 the mean reaches KEY_COS = 0.95, so stored told rows would answer neighbouring
    untold queries with their own targets. A fixed cosine threshold does not scale with P. It needs a margin test
    (best against second-best) or a learned key.
  - *Capacity.* Failing told rows at 819 ranged from 7,972 to 16,380 (the review said 8,957; the final count was
    7,972), against a 1,024-row store. The store caps combined told map exact at 0.68. Its capacity must scale with
    active failures, Σ m_r over difficult relations, with an indexed lookup in place of the O(S_r d) scan.
- **D. Check cost [derived].** The full read is O(R f n² K d) every W updates. That is cheap at n = 1,024 (about 8.5 s
  per fit) and prohibitive at n ≥ 10⁵. Bounded check samples and candidate shortlists are needed (the v6 contract
  says the same).

## 3. Design lessons for the next contract

1. Keep the held-out check-row guard. It is the part that worked: at 51 rows it rejected 5 of 5 trials, and at 819
   it accepted the parity-bearing ones.
2. Restore weights, not just λ, when a trial is rejected.
3. Decouple the decision from a decaying learning rate (constant or restarted rate per trial), and make the stall
   trigger robust to partly linear rules (error or margin, not only BCE).
4. Remove the extra wait after a kept trial.
5. Control capacity per relation (gated linear and nonlinear routes), not with one global λ.
6. At larger P, use margin-based or learned store keys and a store sized to active failures.

## 4. Why the learned gate cannot recognise failure (review of pilot 4)

A second external review, pasted by the user after [pilot 4](memory-interface-v6-pilot4.md) (c7072ff), checked here.
At the end of pilot 4 the per-row NLL was 0.07–0.31 nats for perm and 35–179 for parity at 819 rows, and 1.3–2.7
against 23–83 at 51 rows **[read: local]**. Parity's failure was plain, yet its P(open) fell from 0.10 to 0.001.

- **The gradient erases the size of the failure [derived].** For L = m_r nll_r(s_r) + PRICE_r P_open(a_r), we have
  ∂L/∂a_r = m_r (∂nll_r/∂s_r)(∂s_r/∂a_r) + PRICE_r ∂P_open/∂a_r. nll_r itself does not appear, only its slope in s_r.
  A relation at 140 nats per row gets no more push to open than one at 0.1, unless nudging the gate lowers the loss
  right now.
- **Changing views crosses a valley [derived; plausible, not measured].** The heads adapt to E_lin first and fit the
  linear half of a parity rule. Mixing in a still-random E_nl disturbs what they got right, so the slope locally
  favours closing, and the price adds to it.
- **Closure is absorbing [derived; consistent with pilot 4].** A hard-concrete gate clamped at 0 has ∂s/∂a = 0: no data
  gradient reaches a_r or E_nl, while the price pushes a_r down on every batch. Once P_open is near 0 the gate cannot
  reopen, whatever data arrive later.
- **Small m limits trust, not detection [derived].** 51 rows are enough to falsify the linear view (about
  51 × 30 ≈ 1,500 nats unexplained, against about 80 for perm). They are not enough to trust a 9,664-parameter
  alternative that can memorise them.
- **A shadow route plus the BIC price fixes only half [derived; agrees with the pilot 4 notes].** The shadow removes
  the valley. An in-sample price would still let a shadow E_nl memorise 51 parity rows (about 1,800 nats saved,
  against 1,014) and commit to a view that does not generalise.
- **The review's three requirements:**
  - **Error-driven openness.** Exploration of alternatives is driven by residual surprise (nll_r), not by its
    derivative, so a failing view can never become absorbing.
  - **Decoupled candidate views.** Separate readouts per view, so incubating one does not damage another.
  - **Commitment by predictive compression.** Score each view by its prequential (online) log-loss, predicting rows
    before training on them, not by in-sample fit plus a parameter count. A memorising view gains nothing
    prequentially, so at 51 rows neither view would win and the learner stays uncommitted, holding exceptions in
    memory. At 819, the nonlinear view starts predicting unseen rows once it finds the features, and wins.
- **Caveat on "prequential" here [derived].** The training loop revisits every told row thousands of times, so the loss
  on a batch before stepping on it is training loss, not prequential loss. A true prequential score needs each row
  predicted before it is ever trained on. That means either:
  - told rows that arrive as a stream, with each row's first-exposure loss counted; or
  - blockwise retraining (Blier and Ollivier 2018), which costs one training per block.

  The stream fits the project's direction (experience arriving over time, limited memory). It gives m_r first-exposure
  terms per relation and view (51 at f = 0.05), against pilot 2's 10 check rows, with no rows permanently held out.
- **Established methods this corresponds to [familiar].**
  - Weighting views by cumulative online log-loss is Bayesian model averaging, or exponential weights in prediction
    with expert advice (Vovk; Cesa-Bianchi and Lugosi 2006). Its weights are exactly prequential code lengths.
  - Keeping a floor on every view's weight, so a view that was bad early can take over when it improves, is Fixed
    Share (Herbster and Warmuth 1998). It answers "closure is absorbing" directly.
  - Surprise that should trigger a change of model, rather than more fine-tuning, is "unexpected uncertainty" (Yu and
    Dayan 2005).
- **A cheaper alternative view [derived; untested].** The review suggests the alternative need not be a dense MLP. A
  structured view, such as pairwise feature products (55 features at P = 10, each parity bit a signed product of at
  most two), may predict unseen rows within 51 samples and win prequentially even at small data.
