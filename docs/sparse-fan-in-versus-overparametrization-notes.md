# Sparse fan-in versus dropout and overparametrization

2026-11-07. Discussion notes, not a contract. No new runs. Parked for later; the
user will return to it.

Question (user): is the sparse first layer in the readers just a kind of dropout
(regularization)? If readers had a dense first layer and relied on double descent
through overparametrization instead, what would give similar results?

Evidence tags follow the project convention: **[familiar]** = recalled, primary
source not reopened for this note; **[derived]**; **[read: local results]**.

## 1. Sparse fan-in is not dropout

| | Dropout / DropConnect | Sparse fan-in (fixed, RigL) |
| --- | --- | --- |
| Mask | random, resampled every step | persistent (fixed or slowly rewired) |
| At test time | full dense network | same restricted network |
| Typical effect | information spread redundantly so any subset works | information concentrated into the read coordinates |
| Function class | unchanged | restricted: reader is blind to unread coordinates |

**[derived]** A dense first layer trained by gradient descent from an isotropic
initialization is rotation-equivariant in code space: it has no preference for
"read coordinate d". Ng (2004) **[familiar]** shows rotation-invariant learners
(e.g. L2-regularized) can need sample complexity linear in the number of
irrelevant dimensions where L1/sparse learners need logarithmic. A sparse first
layer breaks that symmetry; dropout roughly acts as an adaptive L2 penalty
(Wager et al. 2013 **[familiar]**) and keeps it.

**[read: local results]** Fan-in pilot (see
[fan-in-memory-analysis.md](fan-in-memory-analysis.md)), taps → withheld
Chinese: dense .13, random sparse .12, RigL .66, fixed .76. Random persistent
sparsity, the arm closest to "pure regularization", did nothing. The gain
appears when readers are forced through a shared, chosen coordinate, which
forces alignment across scripts. That is pressure, not variance reduction.

## 2. Why double descent is not a substitute

**[derived / familiar]**

1. Large width with standard init sits in the lazy (kernel) regime, where
   gradient descent finds roughly the minimum-L2-norm interpolant: the
   rotation-invariant solution. A withheld item whose code has a new component
   gets near-zero response along it. More width moves away from sparsity.
2. Double descent / benign overfitting improves in-distribution test error. The
   project's tests are systematic (untaught item–relation combinations).
   Proposition 1 in [fan-in-memory-theory.md](fan-in-memory-theory.md): the data
   leave those outputs undetermined; min-norm picks one, with no reason for it to
   be the transferable one.

## 3. Dense routes that could supply the same pressure

Ordered by how directly they replace the constraint.

1. **Shared learned rank-k projection before all readers (start k = 1).** With a
   trainable encoder, "all readers read coordinate d" equals, up to rotation,
   "all readers read wᵀ·code" for one shared w. Dense counterpart of `fixed`;
   separates "shared narrow channel" from "axis alignment" (the latter may still
   matter when readers choose different coordinates, as under RigL).
2. **Overparametrization in the rich regime:** product reparametrization
   w = u⊙u − v⊙v with small init gives implicit L1 (Woodworth et al. 2020,
   kernel vs rich regimes **[familiar]**). The honest overparametrized analogue
   of sparse fan-in.
3. **Group lasso on first-layer input columns.** Soft; the model can pay to keep
   connections. Already a stage-2 control in
   [fan-in-pressure-proposal.md](fan-in-pressure-proposal.md).
4. **Weight decay plus long training (grokking-style).** Known on algorithmic
   tasks; slow, unreliable.
5. **Train dense then prune (lottery ticket).** Ends sparse; changes only how the
   mask is found.

Control: a plain width sweep (double descent), expected to fail on
withheld-combination transfer.

## 4. Other considerations

- **Forgetting:** sparse wiring limits interference in the limited-memory setting;
  dense readers share every weight across experiences. Wide networks are reported
  to forget somewhat less (Mirzadeh et al. 2021 **[familiar]**), but by a
  different mechanism.
- **Cost / scaling:** dense first layer O(d·h) per read versus O(k·h) for fan-in k.

## 5. Possible next step (not started)

A small contract with arms: shared rank-1 projection, product reparametrization
with small init, width sweep, against existing dense and fixed results. Needs the
literature review (`docs/literature-review.md`) and computation section
(`docs/computation-reporting.md`) before freezing; primary sources above should be
opened then.
