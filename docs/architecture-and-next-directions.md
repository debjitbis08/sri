# Architecture status, universal relational operations, and analytical next steps

2026-11-28 (revised 2026-11-28 after [mathematical review](architecture-math-review.md); updated 2026-11-29 after
[disagreement confirmation](memory-interface-v6-disagreement-contract.md),
[Track 1 confirmation](memory-interface-v6-track1-contract.md), and
[51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md)). Architecture checkpoint and
research-direction note; no training was run. Updates the picture from
[research program](research-program.md) (2026-10-23), [architecture audit](architecture-audit.md) (2026-10-29),
[direction review](direction-review.md) (2026-11-12) and [set-operator checkpoint](set-operator-checkpoint.md)
(2026-11-14) through the `memory-interface` `v1–v6` series ([heads contract](memory-interface-v6-heads-contract.md),
[snap pilot](memory-interface-v6-snap-pilot.md), [interface contract](memory-interface-v6-interface-contract.md)).

Evidence tags follow repository convention ([literature review](literature-review.md)):
- **[read]**: measured in a linked report or results document in this repository;
- **[derived]**: follows from definitions, algebra or counting stated here;
- **[familiar]**: established result from logic, mathematics or ML literature, recalled without reopening the primary
  source (to be reviewed under `literature-review.md` before freezing any contract that relies on it);
- **[hypothesis]**: an untested expectation or proposed mechanism.

---

## 1. Where we are in the journey (Oct 23 – Nov 28)

### 1.1 Three stages so far

1. **Shared structure vs. memorisation and drift (Oct – early Nov) [read].**
   - Across the graded-cellular/linear studies ([linear-line checkpoint](linear-line-checkpoint.md)) and the multi-sense
     number studies ([number-line checkpoint](number-line-checkpoint.md), [memory kinds](memory-kinds-notes.md)),
     shared relational constraints aligned unlabelled items across modalities, provided unconstrained pathways did not
     memorise surface correlations or overwrite old mappings during sequential teaching
     ([moving-representation notes](moving-representation-notes.md), [drift remedies v1](drift-remedies-v1.md)).
2. **Relational operators and discrete-entity hops (Nov 8 – Nov 24) [read].**
   - Representing relations as operators over a shared bilinear basis gave untaught multi-hop composition, zero-shot
     typed converse, and entity types readable from operator geometry ([set-operator checkpoint](set-operator-checkpoint.md),
     [two-way heads confirm](relation-twoway-family-confirm-v1-results.md)).
   - Two empirical negative results in those setups shaped the `memory-interface` design:
     - **Compositions did not fit as single static relation codes in the tested sparse-relation banks**
       ([relation compose v1](relation-compose-v1-results.md): target equal to control at all rows and 12 rows on
       density-`0.05` graphs), motivating explicit step-by-step hops (a finding for those sparse relations and banks,
       not a universal impossibility for every structured family; see §4.2).
     - **Pure latent rollouts drifted off-manifold** over multi-step chains even with rollout or cleanup losses, whereas
       snapping intermediate states back to discrete entities in memory held to depth 8+
       ([set hierarchy v1](set-hierarchy-v1-results.md), [set stability v1](set-stability-v1-results.md)).
3. **A general two-view propose-and-verify memory interface (`v1–v6`, Nov 25 – Nov 28) [read].**
   - `v1–v5` showed that fast candidate retrieval plus pair-head verification (`snap-critic`) scales multi-step hops
     without checking all $n$ entities, but exposed a sharp empirical conflict under the $K = 4$ bilinear-head setup:
     the linear encoder (`lin`) learned permutations and sets from **51 told rows** while failing `v5`'s 10-bit parity
     maps (`0.000–0.03` untold, though `lin` did fit the single-parity equivalence relation `class/par`;
     [heads contract](memory-interface-v6-heads-contract.md)), whereas the unconstrained nonlinear encoder (`nl`) learned
     parity at **819 rows** yet memorised (`0.000–0.01` untold) at 51 rows
     ([51-row diagnostic](memory-interface-small-told-diagnostic.md),
     [general probe](memory-interface-general-probe.md)).
   - `v6` resolved that conflict on the tested fixtures without hand-coded task rules:
     - **Prequential view routing** (`mix2-cos`, [pilot 6](memory-interface-v6-pilot6.md),
       [stage B](memory-interface-v6-mix-cos.md)): parallel linear (`lin`) and nonlinear (`nl`) views weighted per
       relation by out-of-sample answer likelihood on arriving told rows automatically keep 51-row permutations on `lin`
       and route 819-row parity to `nl`.
     - **Annealed branch-score noise** ([heads contract](memory-interface-v6-heads-contract.md), confirmed on fresh
       seeds 546–550): prevents single-branch capture in $K = 4$ soft-OR bilinear readouts (`40/40` unions exact at 819,
       `5/5` seeds `general` across 26 relations including equivalence classes, Hamming balls and strict orderings).
     - **Co-trained proposer + head critic** ([snap pilot](memory-interface-v6-snap-pilot.md), seed 520; fresh-seed
       confirmation running in [interface contract](memory-interface-v6-interface-contract.md), seeds 551–555): on seed
       520, standalone K-query snaps fail parity's `s > 0` cutoff (`2.5–2.8` extra answers/row despite `1.000` top-1),
       while `snap-critic` removes the map extras (`0.000` false accepts/rejects), holding `1.000` depth-8 map exact and
       `1.000` depth-3 set F1 at `~3.3` pair checks/row (`~310×` fewer than `heads-all`'s `1,024`).

### 1.2 Audit of two foundational ideas

#### Separate core spaces for relations vs. entities

We tested two distinct meanings of "separate spaces", with opposite outcomes:

- **Relations as points computed from entity pairs (`q = G([a, b])`) — mostly negative [read].**
  - Putting relations as vector offsets inside entity space (`one`) was worse than separating them (`two`, `two-ctx`),
    confirming that conflating relations with entity positions hurts under sequential interference
    ([relation codes check v1](relation-codes-check-v1.md): Chinese `0.26` vs. `0.50–0.62`).
  - However, computing a relation vector from pairs of bent entity codes neither beat plain count-identity teaching
    (`0.62` vs. `0.69`) nor generalized transitivity, symmetry or inverses when passed into MLP readers
    ([everyday relations v1](everyday-relations-v1-results.md)). **[derived]** A point vector has no built-in
    composition or converse operation, and inherits any distortion of the entity encoder it reads
    ([relation-algebra notes](relation-algebra-code-space-notes.md)).
- **Entities as vectors ($E_v \in \mathbb{R}^d$), relations as operator coefficients over a shared basis
  ($M_{rk} = \sum_h (c_{f,rkh} B_h + c_{b,rkh} B_h^\top)$) — core backbone of `v6` [read].**
  - Removing structured relational operators for a generic comparator collapsed untaught transfer from `0.79` to `0.04`
    ([generic relations v1](generic-relations-v1-results.md)); at 51 rows, gated/MLP heads memorised (`~0.22`) where
    shared bilinear operators generalised (`0.97–1.00`, [51-row diagnostic](memory-interface-small-told-diagnostic.md)).
  - Operations correspond to algebraic transformations of the relation code: swapping `(cf, cb)` transposes each branch
    matrix ($M_{rk} \mapsto M_{rk}^\top$, reversing argument order in the score; empirical converse `0.94–1.00` in
    [two-way confirm](relation-twoway-family-confirm-v1-results.md)), $K$ soft-OR branches express unions, and
    operator-response profiles (`‖M_r x‖`) expose entity types (`0.97–1.00`) absent from raw entity vectors
    ([types from geometry v1](set-types-geometry-v1-results.md)).
- **Splitting entity codes into structural position vs. sensory identity ([split code v1](set-split-code-v1-results.md))
  — partially validated, parked [read].** Cut required dimension `~3–4×` across multiple contexts (`d = 64–96` matching
  flat `d = 256`), though context tables did not align to one canonical arrangement without additional pressure. This
  split remains relevant when returning to dynamic entity introduction and cross-domain analogy (§3).

#### Early sparse reader findings (`fan-in` / `sparse48`)

- **What held up [read]:** Restricting reader fan-in to 1 coordinate per operand *plus* periodic connection disruption
  (RigL, random rewiring or in-place resets) raised untaught cross-sense transfer from `0.05–0.13` to `0.66–0.76`
  ([erasure results](fan-in-pilot-v1-erasure-results.md)), and `sparse48` on frozen DINOv2+TrOCR reached `0.95` on
  withheld Devanagari vs. `0.32` ([sense core pilot](sense-core-v1-pilot.md)).
- **Actual mechanism [read]:** Post-hoc inspection ([count-coordinate analysis](count-coordinate-analysis.md)) overturned
  the "single dedicated coordinate" story: disrupted sparse readers forced *almost all* coordinates (`13–16` of `16`) to
  carry the count redundantly in a cross-sense aligned direction, because no reader could rely on a fixed subset.
- **Why `v6` does not use 1-coordinate sparse entity readers [read]:** Every positive sparse-reader result was in a
  one-factor world (count `1–9`). Where fine identity mattered, 1-coordinate readers collapsed `88–93%` of variance onto
  one axis ([sense relational pilot](sense-relational-v1-pilot.md)); on multi-relation operators at `d = 96`, narrow
  fan-in failed to fit ([split pressure v1](set-split-pressure-v1-results.md)). `v6` instead preserves 10 independent
  features and 26 relations simultaneously via dense (`d = 64`) linear + nonlinear views with constrained bilinear heads
  and prequential routing.
- **Where the finding remains useful:**
  1. As the general principle that **disrupting a readout prevents lazy capture**, already echoed in `v6`'s annealed
     branch-score noise;
  2. At the **sensory-to-core projection boundary** (`sparse48`) only after testing whether multi-factor representations
     survive reader disruption (see §4.2, P4 note);
  3. As **sparse selection over operator responses or basis forms** rather than raw entity coordinates
     ([direction review §C2–C3](direction-review.md#c2-read-operator-responses-not-raw-coordinates)).

---

## 2. Universal minimal relations vs. universal relational combinators

**Question:** *Is there a minimal set of relations that, once taught, lets the system understand any real-world or
mathematical relation?*

### 2.1 Domain primitives vs. relational combinators

Mathematics and logic draw a hard line between **base primitives** and **combining operations** **[familiar, derived]**:

1. **Combinators alone cannot supply unobserved contingent world facts.**
   - Empirical base relations (*conducts-electricity*, *mother-of*, *tastes-sweet*) carry contingent world content that
     must enter through senses or told memory writes (unlike pure mathematics, where a single formal primitive such as
     set membership `∈` suffices over an unbounded universe).
   - Even in a fixed synthetic family, scaling training breadth from `40` to `160` to `640` relations did not make a
     single frozen relation-code vector able to represent arbitrary new relations (`never general`,
     [relation breadth v1](relation-breadth-v1-results.md)), and multi-step compositions were not reached as single
     static codes in that bank ([relation compose v1](relation-compose-v1-results.md)).
2. **A small toolkit of *relational combinators* is expressive over whatever primitives a domain supplies [familiar].**
   - In Tarski's **Relation Algebra** (Peirce; Tarski & Givant 1987 **[familiar]**), **identity (`=`)** (constant) plus
     operations **converse (`R⁻¹`)**, **composition (`R ; S`)**, **union (`R ∪ S`)**, **intersection (`R ∩ S`, definable
     from `∪` and `¬`)**, and **complement (`¬R` relative to the full universe square $U \times U$, or relative to
     explicitly specified sort-product rectangles $U_\sigma \times U_\tau$ in a many-sorted signature)** express the
     three-variable fragment of first-order logic ($\text{FO}^3$; [mathematical review](architecture-math-review.md)).
     Learned approximate per-relation applicability masks restrict negation to a predicted domain/range and do not
     automatically supply full unrestricted $\text{FO}^3$ negation.
   - Extending $\text{FO}^3$ toward broader mathematical and multi-step relations motivates two further mechanisms
     (each carrying explicit representation and storage trade-offs; see §4.2):
     7. **Monotone / goal-controlled iteration (`R*`)** — extends $\text{FO}^3$ with transitive closure (`+1` $\to$
        reachability, `parent` $\to$ `ancestor`);
     8. **Typed pair / event nodes with functional projections** — under Tarski & Givant's quasi-projective pairing
        axioms (requiring functional projections $\pi_1, \pi_2$ and existence of all required pair witnesses; adding a
        dedicated sort of all pairs over $N$ base entities costs $N^2$ pair nodes), binary relations can encode
        higher-arity non-decomposable relations and functions ($x + y = z$, *A transferred B to C*).

### 2.2 Status of the combinator toolkit in `v6`

| Element | Status in `v6` / repository | What remains |
|---|---|---|
| Grounded primitives | **Working** (`lin` + `nl` views, 51 & 819 rows) **[read]** | Reconnect frozen sensory encoders (`DINOv2`/`TrOCR`) and dynamic episodic writes |
| Identity (`=`) | **Tested earlier** (`cosine` / `eq` operator, [equality v2](equality-relations-v2.md)) **[read]** | Include explicit identity/self-loop constant in multi-hop programs |
| Converse (`R⁻¹`) | **Substrate built into `v6`** (`(cf, cb)` over `(B, Bᵀ)`); confirmed on `twoway` (`0.94–1.00`) **[read]** | Verify zero-shot `(cf, cb)` swap on `v6` states (§5); expose as selectable operation |
| Union (`R ∪ S`) | **Working natively** (`K = 4` soft-OR branches + `noise`, `40/40` unions) **[read]** | Compose unions across distinct learned relations at readout/program level |
| Composition (`R ; S`) | **Working** (`snap-critic` discrete-entity hops to depth 8, `1.000` exact on seed 520) **[read]** | Program selection (choosing *which* `R, S` to compose; §3.1) |
| Intersection (`R ∩ S`) | **Partial as static code** (`0.74–0.82`, [relation overlap v1](relation-overlap-v1-results.md)); **exact per scored pair at readout** (`min(ℓ_1, ℓ_2) > 0`) **[read, derived]** | Add explicit candidate-set intersection across relation reads |
| Complement (`¬R` / `¬_T R`) | **Full-square negation is `ℓ ≤ 0`** per scored pair; **type gates proven on response geometry** (`1.000` agreement, [types geometry v1](set-types-geometry-v1-results.md)) **[read, derived]** | Distinguish full complement (`ℓ ≤ 0`) from sort-restricted complement (`T ∧ (ℓ ≤ 0)`) |
| Iteration (`R*`) | **Fixed-depth chains working**; learned stopping failed under reward-only training ([controller v1](set-controller-v1-results.md)) **[read]** | Exact per-member union accumulation (`S_{t+1} = S_t ∪ Hop_r(S_t)`, stopping at `S_{t+1} = S_t`; §4.1 B3) |
| Event / pair nodes | **Tested only in finite binding fixtures** ([mediation example](mediation-example.md)) **[read]** | Decide between full sort products ($\Theta(N^2)$) vs. sparse/on-demand event storage (§4.2) |

---

## 3. Goal-directed rule selection, analogy, and cross-domain discovery

### 3.1 Choosing what rules to follow given an objective

`v6` currently executes a *supplied* chain $(r_1, \dots, r_L)$. Earlier attempts to let the system choose the rules
itself hit three specific obstacles **[read]**:

1. **Corrupted hop graphs:** In [conflict search v1](conflict-search-v1-results.md) and
   [composition critic check v1](composition-critic-check-v1.md), `97%` of confirmed graph edges were untaught cross-type
   nonsense, drowning search in false proofs.
2. **Shortcut credit assignment:** In [set controller v1](set-controller-v1-results.md), training a recurrent policy from
   end-answer reward alone collapsed to 1–2 hop shortcuts (`flip ∘ flip = id`) instead of 9–17 hop closures.
3. **Unseen-relation variable binding:** In [rule critic diagnostic v1](rule-critic-diagnostic-v1.md) and
   [binding v1](rule-critic-binding-v1-results.md), step-supervised critics generalized from length 1–2 to length 12
   (`0.88`) on known relations, but accepted `38.9%` of wrong relation substitutions on held-out relations.

**Why `v6` changes this:** `v6` provides clean, near-zero-false-accept single hops (`0.000` map false accepts in the
pilot) at `~3.3` pair checks per step, plus an algebraic converse (`(cf, cb)` swap). That enables two concrete forms of
goal-driven rule selection without reward-hacked RNN policies **[hypothesis]**:
- **Bidirectional meet-in-the-middle search** for point-to-point objectives *"connect entity $a$ to target $b$"*: expand
  $t$ steps forward from $a$ along $\{R_r\}$ and $L - t$ steps backward from $b$ along $\{R_r^{-1}\}$, giving tree-style
  state expansion $O(b_+^t + b_-^{L-t})$ (before per-candidate verification costs, with frontier memory of the same
  order)—reducing to $O(b^{L/2})$ time and frontier memory when reverse edges are available, hop costs are uniform, and
  forward/reverse branching are balanced ($b_+ \approx b_- \approx b$).
- **Few-example program induction** for relational objectives *"understand a new relation $H$ from $m$ example pairs
  $\{(a_i, b_i)\}$"*: search/score short combinator expressions (converses, intersections, 2–3 hop compositions) whose
  induced mapping matches the examples, then store the winning expression as a named macro-relation.

#### Scaling beyond uninformed exponential search: guided backtracking and hierarchies (added 2026-11-29)

Track 1 ([confirmation](memory-interface-v6-track1-contract.md), [51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md))
confirmed the shallow verified substrate at `f = 0.8` (`5/5` fresh seeds, `1.000` valid proofs up to depth 5,
`0.992–1.000` combinator induction from 2–5 examples), while an ablative follow-up on the same seeds showed that
`v3_margin_pos` ($\tau = 2.71$, fresh-seed confirmation still open) + two-queue edge-margin Dijkstra (`margin_bidir`)
lifts 51-row valid proofs to `0.963` (d3) and `0.869` (d4)—at the cost of `1,331–2,653` pair checks (`5.1–6.5×`
unweighted `bidir_pohl`) **[read]**. Together, those runs expose two limits of uninformed search **[read, derived]**:
1. **Exponential time and frontier memory:** even bidirectional $O(b_+^t + b_-^{L-t})$ ($O(b^{L/2})$ when balanced)
   blows up in both pair checks and frontier RAM once the operator bank grows ($b \gg 10^2$) or derivations deepen
   ($L \ge 10$).
2. **Shortest-path shortcut bias under noisy hops:** at `f = 0.05`, any residual false-positive edge creating a
   $\le 3$-hop bridge preempts true 4-hop paths (`49.1%` false proofs at depth 4 under unweighted `bidir_pohl` even with
   an exact `26/26` relation gate), and unguided margin-Dijkstra pays `> 5×` extra checks to suppress those shortcuts.

To scale rule selection beyond shallow horizons without reverting to reward-hacked RNN policies, Track 1's verified
`B2-inter` substrate can be paired with three established mechanisms **[hypothesis]**—self-supervised backward/hindsight
distance learning (HER, Andrychowicz et al. 2017; DeepCubeA, Agostinelli et al. 2019), linear-space heuristic
backtracking (IDA*, Korf 1985; RBFS, Korf 1993; depth-first branch-and-bound), and macro-operator / hierarchical
abstraction planning (Minton 1988; Knoblock 1994; Options, Sutton et al. 1999; DreamCoder, Ellis et al. 2021)
**[familiar]** (all to be reviewed with primary links and baselines—including bounded-width beam / weighted A* and
bidirectional heuristic search—under [literature review](literature-review.md) before freezing a contract):

- **Operator-general hindsight guidance + applicability filtering:** learn a lightweight distance/progress estimator
  $\hat{d}(E_u, E_b)$ (or an operator prior $p(o \mid E_u, E_b, \phi(o))$ conditioned on operator features $\phi(o)$ so
  newly induced macros and unseen relations can be scored without a fixed-$R$ classifier, avoiding §3.1's binding
  lock-in) from self-supervised rollouts over trusted operators, gated by `‖M_r x‖` applicability masks.
  - *Known failure modes to control:* raw random walks overestimate geodesic distance (e.g. `r ; r⁻¹ = id`), requiring
    loop-erased / shortest-seen or Bellman targets; at `f = 0.05`, rollouts must restrict to high-margin hops to avoid
    training $\hat{d}$ toward hallucinated shortcuts.
- **Linear-space backtracking search ($O(L)$ / $O(bL)$ stack memory):** unlike standard best-first / A* (whose open and
  closed sets still take exponential memory), IDA*, RBFS, and depth-first branch-and-bound keep only the active path
  (plus per-depth sibling bounds), ordering children by $g + \hat{d}$ and **backtracking** on dead ends, failed
  `B2-inter` checks, cycle hits on the active path, or cost/depth thresholds.
  - *Scope & failure modes **[derived, familiar]**:* encoding low hop confidence as a positive additive step cost
    ($\ge \epsilon > 0$, e.g. `1 + β softplus(-logit)`) preserves **completeness** over all paths within cost budget
    $C_{\max}$ (whereas hard per-hop confidence pruning only preserves completeness on the pruned subgraph); **cost
    optimality** is *not* guaranteed when learned $\hat{d}$ is inadmissible unless branch-and-bound exhausts remaining
    bounds; and on graphs with many reconvergent paths, $O(L)$ path-only cycle checks re-expand **transpositions** unless
    paired with a fixed-budget transposition cache.
- **Utility-pruned macro-operators vs. abstract subgoal hierarchies:** separate two distinct mechanisms and their
  failure modes **[familiar, derived]**:
  1. *Same-space macro-operators:* promoting induced depth 2–3 combinator programs into single search actions shortens
     horizon $L$ with every internal step already `B2-inter`-verified, but inflates branching $b \mapsto b + |\mathcal{M}|$
     (**Minton's utility problem**)—requiring MDL / empirical-compression pruning so $b_{\text{eff}}^{L_{\text{eff}}}$
     decreases rather than grows.
  2. *Coarse state abstractions:* planning in a quotient/cluster space $\pi: V \to V_{\text{abs}}$ (e.g. equivalence
     classes or subgoal landmarks) lacks the **downward refinement property** in general ($[u] \to [v]$ guarantees *some*
     $u' \in [u]$ reaches $[v]$, not the current entity $u$), so failed low-level `B2-inter` refinements must backtrack
     to alternative abstract transitions.
- **Benchmark & structural scope limits [derived]:**
  1. `v6` ($n = 1{,}024$ with $8\text{–}40$ sparse ops) already has graph diameter $\approx \log_b n \approx 2\text{–}6$,
     saturating before $L \approx 8\text{–}20$ can be tested (`v5`'s parity maps are invertible $\mathbb{F}_2^P$ affine
     bijections—not uniform random permutations—but still generate low-diameter expander-like Schreier graphs without
     smooth Euclidean/Hamming distance gradients on raw codes).
  2. On expander-like or combinatorially scrambled graphs where entity codes $(E_u, E_b)$ carry negligible mutual
     information with shortest-path distance $d_G(u, b)$ and subpaths do not recur, no compact state-only heuristic can
     beat uninformed bidirectional search without $\Omega(n^2)$ pairwise distance storage. Testing guided backtracking
     and hierarchy therefore requires a **higher-diameter structured benchmark** ($L \approx 8\text{–}20$, e.g.
     multi-step lattice/grid routing, algebraic/arithmetic term rewriting, or multi-room/taxonomic subgoal worlds).

#### Non-search relational reasoning: contraction, saturation, and global relaxation (added 2026-11-29)

Tree search treats reasoning as finding a path through action sequences. Six qualitatively different modes of relational
reasoning instead eliminate impossibilities, compute parallel fixed points, transport whole structures, or relax
globally—plugging directly into the confirmed `views3` + `B2-inter` substrate so branching search becomes a last-resort
tie-breaker rather than the default engine **[derived, familiar, hypothesis]** (standard methods to be formally reviewed
under [literature review](literature-review.md) before freezing any contract):

1. **Constraint propagation / domain contraction (Arc & Path Consistency, AC-3; Mackworth 1977 [familiar]):**
   - Represent unknown entities as candidate domains $D_x \subseteq V$ and iteratively intersect relational constraints
     forward and backward until fixed point:
     $$D_y \leftarrow D_y \cap \operatorname{Hop}_r(D_x), \qquad D_x \leftarrow D_x \cap \operatorname{Hop}_{r^{-1}}(D_y).$$
   - *Fit to `views3` + `B2-inter` **[derived]**:* exact **monotone deflationary** dual to §4.1 B3's inflationary
     closure—guaranteed to terminate in $\le k n$ domain contractions ($k$ variables, $|V| = n$) with zero learned
     controller parameters, propagating from the smaller domain side via $M_r$ or $M_r^\top$ (and verifying directly via
     `CompiledView` once $|D_x| |D_y|$ is small). Solves multi-constraint queries (*"find $x \in \text{ball}_1(a)$ above
     $b$ in $\text{ord}_0$ linked via $r$ to $y \in \text{class}_0(c)$"*), CSP deduction, and type narrowing without
     branching.
   - *Limits & `f = 0.05` caveat **[derived, hypothesis]**:* cannot break symmetric ambiguity alone (falls back to a
     single MRV split + Track 1b backtracking when contraction stalls at $|D_x| > 1$, i.e. Maintaining Arc Consistency);
     and under noisy 51-row hops, a single false negative in hard intersection permanently deletes the true entity
     (spurious `UNSAT`), motivating **soft max-product / log-odds propagation** over `B2-inter` candidate domains or
     margin-guided relaxation (#4).
2. **Attentional working-memory saturation ($O(\log L)$ parallel squaring / triangular updates):**
   - Pull a task-relevant working-memory slate of $m \ll n$ entities ($m \approx 16\text{–}64$; seeded by query entities
     plus 1–2 hop sparse `B2-inter` neighborhoods or PPR #5), populate the induced $m \times m$ subgraph once, and run
     parallel Boolean/tropical matrix squaring ($R^{(t+1)} = R^{(t)} \lor (R^{(t)} ; R^{(t)})$) or Horn-axiom
     triangular saturation ($R_k \leftarrow R_k \lor (R_i ; R_j)$; [prior work](prior-work.md#L180-L186)) **[derived,
     familiar]**.
   - *Fit & limit:* $k = 4$ squaring steps cover depth $2^4 = 16$ at $m^3 \approx 3 \times 10^4$ bit ops, yielding
     simultaneous consistency checking, ordering/equivalence completion, and unasked-for consequences—but works only if
     the relevant bridge entities enter the $m$-entity slate (motivating demand-driven slate expansion on open
     constraint boundaries).
3. **Analogical structure transport (1-shot relational projection; §3.2–3.3):**
   - Match a target domain's local relational neighborhood to a solved source schema via iterative signature/role
     alignment (WL / Sinkhorn / belief propagation over `‖M_r x‖` profiles and composition containment $C_{rst}$),
     transport the solution in $O(\text{passes})$ regardless of derivation depth $L$, and verify with `B2-inter`.
     Bounded by $\operatorname{Aut}$ orbits and vulnerable to structural exceptions in the target domain.
4. **Abductive tension repair & counterfactual delta-propagation ([prior work](prior-work.md#L201-L210)):**
   - Monitor induced algebraic/Horn invariants (e.g. $R_1 ; R_2 \subseteq R_3$, transitivity, symmetry, functionality)
     for violations: *abduction* searches for minimal missing/corrupted edges resolving downstream surprises (revising
     low-margin `views3` beliefs before high-margin told facts); *counterfactuals* clamp or delete an edge and run
     semi-naive delta propagation ($\Delta_{t+1}$) to read off downstream flips. Requires an explicit constraint bank.
5. **Spectral / algebraic operator calculus (global graded geometry):**
   - Run sparse power iteration (~10–20 matvecs over `B2-inter` edges) for personalized PageRank / heat diffusion
     $(I - \alpha D^{-1} A)^{-1} e_a$ (hub-discounted relational proximity and slate seeding) and operator commutators
     $\|A_r A_s - A_s A_r\|_F$ (detecting independent/commuting factors without search). Because real matrix products
     sum path weights rather than computing Boolean $\exists$ ([math review](architecture-math-review.md)), spectral
     scores supply graded intuition/ranking that still requires discrete `B2-inter` verification.
6. **Quotienting / problem reduction ($V / \sim$):**
   - Before searching, collapse learned equivalence relations (`class`, mutual reachability $R^* \cap (R^{-1})^*$, or
     identical operator-response signatures) into a small quotient graph $V / \sim$ (often $2\text{–}16$ states from
     $n = 1{,}024$), solve on the quotient, and lift back—connecting directly to Track 1b's coarse abstractions (with
     the same downward-refinement caveat).

*Immediate practical complement:* **#1 (arc/path-consistent domain contraction)** and **#2 (working-memory slate
saturation)** are 100% training-free, deterministic, and directly testable on the already-saved `views3` + `B2-inter`
checkpoints (`f = 0.8` and `f = 0.05`) without waiting for a new high-diameter world.

### 3.2 Understanding new entity relations by analogy

Analogy maps a relational structure from a familiar domain onto new entities whose surface features may be completely
different (Gentner 1983; Whittington et al. 2020, TEM **[familiar]**; [split-code prior work](split-code-prior-work.md)).

- **What already works [read]:** When a new context's entity table is fitted against frozen two-way operators using a
  subset of relations, never-told relations (`child`, `near`) are ranked first immediately (`0.96–1.00`,
  [two-way bind v1](relation-twoway-bind-v1-results.md),
  [two-way family confirm](relation-twoway-family-confirm-v1-results.md)).
- **What `v6` lacks for cross-domain entity analogy [derived]:** In `v6`, entity codes $E_v = f_v(z)$ are functions of a
  fixed 10-bit feature space $z$. Entities from an unrelated domain (different feature space or pure episodic tokens)
  cannot enter $f_v(z)$ directly.
- **Architectural bridge [hypothesis]:** Combine `v6`'s operator bank with the **position/role vs. sensory-identity
  split** ([direction review §B1](direction-review.md#b1-split-the-code-into-position-and-identity-and-bind-them-in-memory)):
  an entity in a new domain gets its structural code from **how available relations act on it relative to its
  neighbours** (extending the `‖M_r x‖` operator-response geometry that transferred at `1.000` in
  [types from geometry v1](set-types-geometry-v1-results.md)), while memory binds that structural code to the entity's
  sensory/episodic identity.

### 3.3 Deriving connections between previously unrelated domains

Two distinct regimes must be separated **[derived]**:

1. **Sparse-bridge regime ($k \ge 1$ shared anchors or shared actions):**
   - A few cross-domain equivalences plus internal relational structure align the unlinked entities of both domains.
   - **Already demonstrated in miniature [read]:** 3 anchor pairs (`{1, 3, 5}`) aligned `{2, 4, 6}` at `1.00` across
     modalities where an unstructured judge scored `0.00` ([number cross-relation pilot](number-cross-relation-pilot.md)).
2. **Zero-anchor regime ($k = 0$ shared entities: pure structural isomorphism discovery):**
   - Example: discovering that clock arithmetic, planar rotations, and cyclic musical intervals obey the same group
     structure, or that two causal/ordering systems obey the same transitive lattice—with no shared objects.
   - **Mechanism [derived, hypothesis]:** Even when Domain A (entities $E^A$, relations $\{R_r^A\}$) and Domain B
     (entities $E^B$, relations $\{S_s^B\}$) share *zero* entities and *zero* feature dimensions, each domain's
     thresholded relation graphs induce **node-permutation-invariant relational signatures**:
     - single-relation graph invariants: in/out-degree distributions, conditional symmetry and transitivity violation
       rates, closed-walk counts $\operatorname{tr}((A_r)^m)$;
     - multi-relation composition containment on the thresholded entity graphs:
       $C_{rst} = |\{(a, c): a (R_r ; R_s) c \land a R_t c\}| / |R_r ; R_s|$ (for nonempty $R_r ; R_s$, with
       $|R_r ; R_s| = 0$ recorded separately so vacuous inclusions are distinguished; for $R_r ; R_s \ne \emptyset$,
       $C_{rst} = 1 \iff R_r ; R_s \subseteq R_t$). Note that raw bilinear score matrices $S_r = E^\top M_r E$
       transform by congruence $M'_r = A^{-\top} M_r A^{-1}$ under invertible basis changes $E' = A E$: while real score
       products contract via $G = E E^\top$ as $S_s S_r = E^\top (M_s G M_r) E$, real matrix multiplication does not
       commute with thresholding and Boolean composition ($\exists$ vs. path-count sum), so containment invariants
       should be evaluated directly on the thresholded entity relations $R_r$
       ([mathematical review](architecture-math-review.md)).
     Matching $C^A_{rst}$ to $C^B_{\pi(r)\pi(s)\pi(t)}$ proposes candidate cross-domain relation correspondences $\pi$
     without shared entities (candidate evidence, not a complete isomorphism proof; see §4.3, O2).
   - **Fundamental mathematical limit (automorphism bound) [derived]:** Under invariant tie-breaking or a uniform prior
     over symmetry-equivalent alignments, expected top-1 accuracy on matching a relation or entity $x$ satisfies
     $\le 1 / |\operatorname{Orbit}_{\operatorname{Aut}}(x)|$ (attainable) under the relevant automorphism group
     (entity-only $\operatorname{Aut}_V$ if relation labels are fixed; joint $\operatorname{Aut}_{V,\mathcal{R}}$ if
     relations are unlabelled). Information-theoretic bounds ($\log_2 G$ binary queries, $\log_{|V_B|} G$ entity anchors)
     are necessary lower bounds assuming identification is possible, not sufficient in general (e.g. $S_n$ requires
     $n - 1$ fixed entities, and pure relation symmetries fixing $V_B$ are not broken by entity anchors).

---

## 4. Mathematical foundations: surviving bounds, corrected claims, and open proof targets

Following the [mathematical review](architecture-math-review.md) of the initial draft of this section, we separate:
1. **Verified algebraic identities and bounds (§4.1)** that hold under stated assumptions;
2. **Corrected non-theorems (§4.2)** where the first draft over-extrapolated from valid observations to blanket
   impossibility claims;
3. **Sharpened open proof targets (§4.3)** to investigate analytically before designing new architectures.

### 4.1 Verified algebraic bounds

#### B1 — Exact source-span nullspace for fixed codes (**P1**, corrected) **[derived]**

- **Statement:** For a fixed code matrix $E \in \mathbb{R}^{d \times n}$ with $U = \operatorname{colspan}(E)$ and told
  source set $S \subset \{1, \dots, n\}$,
  $$\dim\bigl(U \cap \ker(E_S^\top)\bigr) = \operatorname{rank}(E) - \operatorname{rank}(E_S) \ge \operatorname{rank}(E) - |S|.$$
  For unrestricted branch matrices $Q_{rk} \in \mathbb{R}^{d \times d}$ and fixed $E$, adding $u v^\top$ with
  $v \in U \cap \ker(E_S^\top)$ leaves all told-row scores $E_j^\top Q_{rk} E_i$ ($i \in S$) unchanged. For any
  objective of the form $\mathcal{L}_{\text{told}}(Q) + \lambda \|Q\|_F^2$ ($\lambda > 0$), right-projecting $Q$ onto
  $\operatorname{span}(E_S)$ preserves $\mathcal{L}_{\text{told}}$ and strictly lowers $\|Q\|_F^2$ whenever
  $Q|_{\operatorname{span}(E_S)^\perp} \ne 0$; hence **every global minimiser annihilates $\operatorname{span}(E_S)^\perp$**
  (minimisers need not be unique because $\mathcal{L}_{\text{told}}$ is nonconvex and branch-permutation symmetric).
- **Scope and limits:** Explains why unrestricted per-relation matrices on fixed high-rank codes leave
  $\operatorname{rank}(E) - \operatorname{rank}(E_S)$ directions unconstrained by told rows. It does **not** prove
  impossibility of learning restricted target families (such as parity under shared operator banks, jointly trained $E$,
  finite-step AdamW trajectories, or structural priors), and $\operatorname{rank}(E_{\text{nl}})$ must be measured on
  checkpoints rather than assumed equal to width $64$.

#### B2 — Exhaustive head-query threshold has 100% recall relative to `heads-all` (**P3**, corrected) **[derived]**

- **Statement:** In evaluation mode for `View.logits` and `LogMixture` (`experiments/memory_interface_v6_snap_pilot.py`),
  define $q^{\text{head}}_{v,r,k}(i) := M_{v,r,k} E_{v,i} \in \mathbb{R}^d$. Whenever the convex view mixture accepts
  $(i, j)$ ($\sum_{v=1}^V w_{rv} \sigma(\ell_{v,r}(i, j)) > \tfrac{1}{2}$), at least one view has $\ell_{v,r}(i, j) > 0$.
  Since $\operatorname{logsumexp}_{k=1}^K x_k \le \max_{k=1..K} x_k + \log K$, **every `heads-all` positive satisfies**
  $$\langle q^{\text{head}}_{v,r,k}(i),\, E_{v,j}\rangle > -b_{v,r,k} - \log K
    \quad\text{for at least one }(v, k) \in \{1, \dots, V\} \times \{1, \dots, K\}.$$
- **Scope and limits:**
  1. Exhaustively returning all keys $j$ above this branch threshold guarantees **100% recall** relative to `heads-all`,
     making it a zero-parameter proposer baseline to measure on saved `.pt` checkpoints (recording recall, candidate
     count $|C(i)|$, and wall cost).
  2. It does **not** bound $|C(i)|$ a priori (which could be all $n$ keys if $-b_{v,r,k} - \log K$ is loose), does not
     apply without separate error analysis to approximate ANN or top-$k$ truncation, and does not prove `Snap` redundant
     or inferior (relative to a *fixed* shared bank $B$—or jointly across $R K > 2H$ branches—unrestricted
     $Q_{rk} \in \mathbb{R}^{d \times d}$ has more degrees of freedom than bank-constrained $M_{rk}$, and optimises
     retrieval selectivity directly).

#### B3 — Exact readout Boolean algebra and monotone graph-closure termination (**P2/P6** parts, corrected) **[derived]**

- **Boolean readout combinators:** For predicates $P_r(i, j) := [\ell_r(i, j) > 0]$ over already-scored pairs $(i, j)$:
  - $P_{r_1} \land P_{r_2} \iff \min(\ell_{r_1}, \ell_{r_2}) > 0$,
  - $P_{r_1} \lor P_{r_2} \iff \max(\ell_{r_1}, \ell_{r_2}) > 0$,
  - $\neg P_r \iff \ell_r \le 0$ (note $-\ell_r > 0$ misses exact $\ell_r = 0$ ties),
  each costing $O(1)$ per scored candidate pair.
- **Monotone finite closure:** For a fixed deterministic relation operator $\operatorname{Hop}_r: 2^V \to 2^V$ defined
  by elementwise union of exact per-node hop images over $|V| = n$ entities, $F_r(S) = S \cup \operatorname{Hop}_r(S)$
  is monotone and inflationary ($S \subseteq F_r(S)$). Iterating $S_{t+1} = F_r(S_t)$ reaches the **least fixed point
  containing $S_0$** in at most $n - |S_0|$ strict expansions (bounded by the maximum finite directed shortest-path
  distance from $S_0$ on the implemented graph) plus one check $S_{t+1} = S_t$, with zero learned stopping parameters.
  - *Scope distinctions:* Fixed per-node hop errors (or fixed per-node truncated outgoing lists) still define a fixed
    directed graph, so iteration terminates at that implemented graph's closure (which may differ from ground truth). By
    contrast, **truncating or re-selecting the accumulated multi-entity state set $S_t$ across steps** violates
    inflationarity/monotonicity itself, invalidating the fixed-point premise.

#### B4 — Explicit L2 factorisation penalties: cross-operator vs. per-operator nuclear norm (**O3**, corrected) **[derived]**

- **Statement ([mathematical review](architecture-math-review.md); Rennie & Srebro 2005, Lemma 1 [read, there]):**
  For an explicit squared-Frobenius penalty on untied basis factorisation $M_{rk} = \sum_{h=1}^H c_{rkh} B_h$, let
  $X \in \mathbb{R}^{d^2 \times RK}$ stack $\operatorname{vec}(M_{rk})$ as columns and $D \in \mathbb{R}^{d^2 \times H}$
  stack $\operatorname{vec}(B_h)$. When $H \ge \operatorname{rank}(X)$ and factors are unrestricted,
  $$\inf_{D C = X} \frac{\lambda}{2}\bigl(\|D\|_F^2 + \|C\|_F^2\bigr) = \lambda \|X\|_*,$$
  the **nuclear norm of the stacked vectorized-operator matrix $X$**—*not* the nuclear norm of each individual $d \times d$
  matrix $M_{rk}$ (for $RK = 1$ and $M = I_d$, $\|X\|_* = \|\operatorname{vec}(I_d)\|_2 = \sqrt{d} \ne d = \|I_d\|_*$).
  By contrast, factoring each operator separately as $Q_{rk} = U_{rk} V_{rk}^\top$ ($U_{rk}, V_{rk} \in \mathbb{R}^{d \times d}$)
  under explicit penalty $\frac{\lambda}{2}\sum_{r,k}(\|U_{rk}\|_F^2 + \|V_{rk}\|_F^2)$ has infimum
  $\lambda \sum_{r,k} \|Q_{rk}\|_*$ (sum of per-operator nuclear norms; both parameterisations can represent full-rank
  $d \times d$ operators).
- **Scope and caveats:**
  1. `View` additionally ties $(B, B^\top)$, modifying the factorisation constraint set.
  2. Both `View` and `fsnap` ([general probe wave 2](memory-interface-general-probe.md)) use **AdamW** decoupled weight
     decay with adaptive preconditioners and a cosine schedule, which is *not* equivalent to minimising an explicit L2
     or nuclear-norm objective (Loshchilov & Hutter 2019 **[abstract, via review]**).
  3. Thus `fsnap`'s observed underfitting on `cond` and 51-row sets in wave 2 is an empirical finding; whether spectral
     shrinkage caused that underfitting—or whether cross-operator sharing explains `View`'s tighter parity margins over
     `Snap`—remains an untested hypothesis.

---

### 4.2 Corrected non-theorems (what NOT to claim as proved)

1. **Cardinality of permutations does NOT prove static composition impossible (correcting draft P2) [derived]:**
   - A low-dimensional linear space of real matrices can realise exponentially many thresholded boolean matrices.
     *Counterexample ([mathematical review](architecture-math-review.md)):* with $E_z = z/\sqrt{P} \in \mathbb{S}^{P-1}$
     ($z \in \{\pm 1\}^P$) and a $P^2$-element basis bank ($P^2 = 100$ at $P = 10$), $s_T(z, y) = P E_y^\top T E_z -
     (P - 1) = y^\top T z - (P - 1)$ represents **all $2^P P! \approx 3.7 \times 10^9$ signed coordinate permutations
     and all their compositions** with a single branch! Thus [relation compose v1](relation-compose-v1-results.md)'s
     failure to represent compositions as static codes is specific to general/sparse thresholded relations and the
     learned bank, not proved by counting $2^P P!$. Likewise, `logsumexp` differs from hard `max` by up to $\log K$, so
     continuous spherical-cap geometry does not automatically lower-bound $K$ on finite point sets.
2. **$S_d$ permutation invariance does NOT imply coordinate collapse (correcting draft P4) [derived]:**
   - If reader sampling and regularisation are coordinate-symmetric, the expected objective $J(E)$ satisfies
     $J(P E) = J(E)$ and equivariant gradients $\nabla J(P E) = P \nabla J(E)$, **not** identical coordinates at minima:
     for example, $(a^2 - 1)^2 + (b^2 - 1)^2 + (a + b)^2$ is $S_2$-symmetric with asymmetric minima $(1, -1)$ and
     $(-1, 1)$, and whitening/covariance penalties are themselves $S_d$-invariant. The one-axis collapse observed in
     [sense relational pilot](sense-relational-v1-pilot.md) is therefore an empirical property of that task/loss
     setup, so the multi-factor sparse-reader test ([direction review §C1](direction-review.md#c1-settle-whether-the-pressure-survives-more-than-one-factor))
     remains an open empirical question, not settled negatively by symmetry.
3. **Higher-arity encodings, finite pairing costs, and $\text{FO}^3 + \text{closure}$ (correcting draft P5) [derived]:**
   - Adding transitive closure strictly extends $\text{FO}^3$ (unrolling only at fixed finite diameter), and 2-WL
     corresponds to 3-variable logic *with counting quantifiers* ($C^3$), whereas plain $\text{FO}^3$ without counting
     cannot count degree $\ge 3$.
   - Decomposable higher-arity relations (e.g. $A(a, b, c, d) \iff R(a, b) \land R(c, d)$) need no tuple nodes.
   - For general higher-arity relations, $N^2 > N$ only forbids injecting all of $U \times U$ into the *same* fixed
     $N$-element set $U$; adding a dedicated sort of $N^2$ pair nodes is mathematically valid at $\Theta(N^2)$ storage
     ($\Theta(N^k)$ for $k$-tuples). Preferring **sparse / on-demand** event or pair storage is a **computational cost
     choice**, not a mathematical necessity—and storing *only* observed events does not automatically supply the
     unobserved intermediate pair witnesses required for full quantification over $U \times U$ unless the execution
     semantics constructs required witnesses on demand.

---

### 4.3 Sharpened open proof targets

1. **O1 — Sign-rank / branch lower bounds for `v5` parity maps & sparse compositions:**
   - For non-bijective all-even maps ($f(-z) = f(z)$ on $\{\pm 1\}^P$) on antipodal codes $E_{-z} = -E_z$ ($w_0 = 0$,
     $z W \ne 0$) with $b_1 \le 0$, a shared target $j = f(z) = f(-z)$ satisfies $s_1(z, j) + s_1(-z, j) = 2b_1 \le 0$,
     ruling out $K = 1$ **[derived]**. Note, however, that `v5`'s *invertible* $\mathbb{F}_2$ parity maps cannot have all
     output rows of even weight (even-weight vectors form a $(P-1)$-dimensional subspace of $\mathbb{F}_2^P$), so
     $f(-z) \ne f(z)$ there. Establishing a genuine representation lower bound on $K$ (including $w_0 \ne 0$) for
     invertible parity maps on `lin`—and sign-rank lower bounds for boolean compositions where §4.2's $P^2$ permutation
     construction does not apply—remains an open proof target.
2. **O2 — Distinguishing power of walk/composition invariants vs. minimal counterexamples:**
   - Degree + 3-step self-overlap fails already on $C_8$ vs. $C_4 \sqcup C_4$ (both 2-regular on 8 nodes with
     $\operatorname{tr}(A^3) = 0$; [mathematical review](architecture-math-review.md)). Characterise what finite walk
     length $m$ and multi-relation boolean containment tensor $C_{rst} = |(R_r ; R_s) \cap R_t| / |R_r ; R_s|$ (for
     $R_r ; R_s \ne \emptyset$, with emptiness tracked separately) suffice for our target relation families (orders,
     equivalence classes, permutations, trees, small groups) up to $\operatorname{Aut}$.
3. **O3 — Dynamics of multi-factor disrupted sparse readers:**
   - Under what loss and encoder assumptions does coordinate-wise reader reset cause rank-1 collapse vs. spontaneous
     symmetry-breaking across $F \ge 2$ independent factors?

---

## 5. Practical sequence once `interface-contract` finishes

1. **Finish and record `memory-interface-v6-interface-contract`** (seeds 551–555) — **done**
   ([interface contract](memory-interface-v6-interface-contract.md), `7.4 h` GPU).
2. **Run cheap checkpoint diagnostics on the saved `v6` `.pt` states** — **done**
   ([checkpoint diagnostics](memory-interface-v6-checkpoint-diagnostics.md), `667.5 s` CPU), followed by the
   `views3` (`linPoE-mix`, `3.40 MB`) + `B2-inter` core upgrade retiring `Snap`
   ([disagreement confirmation](memory-interface-v6-disagreement-contract.md), seeds 556–560, `6.54 h` GPU).
3. **Step 3 experimental tracks on top of the confirmed `views3` + `B2-inter` core:**
   - **Track 1a — Shallow verified combinators, gating & bidirectional search (`done`, `PARTIAL_F08_CONFIRMED`):**
     confirmed at `f = 0.8` on `5/5` fresh seeds (`556–560`, `10.46 min` CPU; [Track 1 contract](memory-interface-v6-track1-contract.md))
     for bidirectional forward/converse search (`B2-inter`), op-lazy mixed sparse+dense search, and few-example
     combinator induction over $\{\text{id}, \cdot^{-1}, ;, \cup, \cap, \setminus, (\cdot)^*\}$; targeted 51-row
     `v3_margin_pos` + `margin_bidir` follow-up recorded in [51-row follow-up](memory-interface-v6-track1-f05-margin-followup.md)
     (`2.92 min` CPU); independent fresh-seed confirmation on `576–580` (`f = 0.05`, `1.92 h` GPU + `3.98 min` CPU;
     [f05 margin contract](memory-interface-v6-f05-margin-contract.md)) returned `REJECTED` (`9/18`) under family-label
     bars because `views3` failed to learn `3/10` 51-row `perm/set` relations (`s576 r12`, `s578 r17`, `s580 r12`; `views3`
     still beat `base` `5/5`: `0.812` vs. `0.675`), while **`v3_margin_pos` ($\tau = 2.71$, live `m_probe = 256`)** passed
     R1.1/R1.2/R1.4/R1.5 (`0.969` family acc vs. `0.862` `base_margin_pos` / `0.892` `rel_piou_top2`), hit **`1.0000`
     empirical AUROC (`129/130`, `57/57` recall)** by catching all `3/3` unlearned `perm/set` relations (`1/73` genuine FP),
     and confirmed `d4` `margin_bidir` (`0.806` valid, `−0.291` fp), `mitm_mdl` (`0.852` F1), and `mitm_oe_tol80` (`0.854`
     F1 at $m=5$, `0.000` FA).
   - **Track 1b — Guided backtracking, zero-shot operators, macros & hierarchies at $L = 8\text{–}20$ (`done`, `REJECTED` — `9/14` sub-bars passed; `1.73 h` GPU + `61.8 min` CPU across fresh `W1 561–565` & `W2a/W2b 556–560`):**
     [pilot](memory-interface-v6-track1b-pilot.md) and [confirmation contract](memory-interface-v6-track1b-contract.md) evaluated
     state-only bilinear `DistanceMLP` (`0.662 MB`, pure symmetric 28-round DeepCubeA DAVI, raw rollout buffer discarded)
     paired with bounded-memory `IDA*-TT` (`C_TT ∈ {32, 64, 128}`), `WA*`, `RBFS`, `DFBnB`, symbolic macros, auto-discovered
     quotients, and Track 1c+1b intensional goals. Confirmed (`9/14`): `−65%` to `−89%` DAVI MAE reduction vs. HER; `Z_1024`
     `ida_tt64_w1.5` (`0.996` valid, `0.000` inv, `11.7×` speedup & `15.3×` less RAM vs. `bidir_pohl`, `3.49×` less RAM than
     `WA*`); zero-shot held-out shortcut transfer (`W1` `1.76×`/`7.89×`; `Z_1024` `WA*` `16.2×`); Minton macro blowup (`5.47×`)
     and utility pruning (`0` macros kept on `5/5` seeds); `5/5` auto-discovered `same_room (16)` quotient; `−92.7%` false proofs
     on noisy `D_512` raw (`valid 0.012 → 0.912`) and `−95.1%` on `W1 f = 0.20` via margin step costs `1 + β softplus(τ − m)`;
     and `0.33×` expander negative control (`W2b`). Crucially, the 3 W1 validity misses (`R1.6`, `R2.4`, `R3.1`) revealed
     **adversarial false-shortcut amplification at $L = 16\text{–}20$**: just `2–4` false `f = 0.8` diagonal edges (`0.05%` FP
     at `0.9979` F1) poisoned `13.0%` of uninformed `bidir_pohl` paths and `5.3–8.0%` of guided/hierarchical paths—proving
     margin-weighted step costs are required for long-horizon neural search even at `0.998` single-hop F1 (while `D_512` `IDA*`
     missed `R1.5`/`R2.2` speedups on `s556`'s `0.9737` `PairNet` even as `WA*1.5` hit `1.000` valid on `5/5` seeds). A targeted
     zero-retraining [recovery follow-up](memory-interface-v6-track1b-recovery-followup.md) (`32.5 min` CPU) confirmed both fixes:
     cross-head self-checks rejected `28/30` (`93.3%`) ghost edges (`0` true lost), confidence-priced `WA*` hit `1.000` first-try valid,
     and online bump-and-replan with persistent nogoods hit `1.000` on both `W1 f = 0.8` (`300/300`) and noisy `D_512 raw` (`250/250`).
   - **Track 1c — Non-search constraint contraction & working-memory saturation (`done`, `PARTIAL` — `26/28` sub-bars passed; `6.64 min` CPU on fresh seeds `556–560`):**
     [pilot](memory-interface-v6-track1c-pilot.md) and [confirmation contract](memory-interface-v6-track1c-contract.md) confirmed
     (i) `f = 0.8` selectivity-ordered AC-3 + pointwise `CompiledView` + MRV split (`mac_selective`): `1.0000` exact across `1,200`
     2–4 variable conjunctive/cyclic queries on `5/5` seeds, `0.0000` UNSAT false-SAT, `0.00` dense `B2-inter` materializations,
     `58.7×` fewer pair checks than FIFO `B2-inter` (`2.29×` eager-PyTorch live wall speedup on `s556`, missing `3.0×` due to
     unindexed sparse `B2-inter` scan overhead at $N = 1{,}024$);
     (ii) `f = 0.05` soft min-sum log-odds BP over `B2-inter` pools (`11/11` bars PASS, conditioned on `v3_margin_pos` $\tau = 2.71$):
     slashes hard AC-3/MAC's `11.98%` spurious-UNSAT rate by `91.3%` (`0.8802 → 0.9865` valid, `0.9979` SAT-vs-UNSAT AUROC, beating
     scalar threshold relaxation `0.9313`), while 2-stage `hard_then_soft_bp` reaches `0.9917` valid at `82.1` checks (`5.5×` cheaper);
     (iii) working-memory slate saturation ($m \in \{16, 32, 64\}$): `0.9974` S1 orbit recall at `78,167×` fewer bit ops / `961×` CPU wall
     speedup vs. $N = 1{,}024$ (`0.8313` exact where `parity` orbits hit length `65 > 64`), `1.000` vs. `0.048`/`0.000` bidirectional
     vs. one-sided seeding at d6/d8 on `r12/r17`, and `1.0000` Horn precision with `≤ 0.00004` order transitivity violations on `r24/r25`.
   - **Track 2 — Event/pair reification & cross-domain analogy:**
     - **Track 2a (`done`, `REJECTED` on pilot-frozen `‖M_r x‖`/WL bars — `crst_full` + `soft_align_graph_only` wins `5/5`; `13.67 min` CPU on `556–560`):**
       [pilot](memory-interface-v6-track2a-pilot.md) and [confirmation contract](memory-interface-v6-track2a-contract.md) tested
       unlabelled relation + entity alignment across independently trained, secretly permuted `views3` vs. `views1` worlds
       (`|cos(E^A, E^B)| ≈ 0.08`). Fresh seeds refuted adding `‖M_r x‖` profiles (which drifted across seeds and hurt relation
       matching `0.900 → 0.867` / `0.920 → 0.760`) and brittle discrete WL (shattered on a single `s558` `f = 0.8` edge flip),
       while showing **100% feature-free `crst_full` + `soft_align_graph_only` (Sinkhorn/IsoRank)** achieves `1.000` relation
       matching at `f = 0.8` (`0.900–0.920` at `f = 0.05`), **`1.0000` zero-anchor entity alignment on `5/5` seeds** across both
       `f = 0.8` and noisy order-free `f = 0.05`, `100%` of exact `Aut`-orbit ceilings on symmetric `perm_only` (`0.500 → 1.000`
       from 1 anchor) and `ball1`, and **`5/5` non-isomorphic world rejection (`AUROC = 1.0000`)**.
     - **Track 2b (`done`, `CONFIRMED` — `17/17` bars PASS on `5/5` fresh seeds `556–560`; `6.15 min` CPU):**
       [pilot](memory-interface-v6-track2b-pilot.md) and [confirmation contract](memory-interface-v6-track2b-contract.md) confirmed
       ordered multiplicative pair binding (`BilinearPairNet`, `1.12 MB` = `480×` smaller than `536.9 MB` $\Theta(N^2)$ pair table)
       over frozen `views3` entity codes trained on `0.78%` of $N^2$: `1.000 / 1.000` $\pi_1 / \pi_2$ projection recovery,
       `1.0000` (`XOR`), `0.9981` (`mod-1024 add`), `0.9815` (non-abelian $D_{512}$, beating orderless `sym_sum_pair` `0.3408`),
       `0.965–1.000` 2-step unobserved composition, `0.854–1.000` inverse queries, and `0.998–1.000` Track 1c+2b conjunctive
       ternary CSPs using `121` on-demand pair nodes (`8,666×` fewer than $N^2$), while confirming both §4.2 scope boundaries
       (`T4_decomposable`: `1.000` binary F1 with `0` pair nodes; `T5_episodic_random`: `0.001` on-demand unseen vs. `1.000` sparse
       observed-event storage).
   - **Track 3 — Multi-factor sparse-reader check (`done`, `PARTIAL` — `4/8` sub-bars, `R1` PASS `3/3`, `R3.1` PASS; `44.13 min` CPU across `300` fits on fresh seeds `566–570`, `bit_exact = True`):**
     [pilot](memory-interface-v6-track3-pilot.md) and [confirmation contract](memory-interface-v6-track3-contract.md) tested disrupted
     sparse readers (`shared_rigl_k1`/`sparse48`, `shared_rigl_k2`, `rigl_k1`, `rewire_k1`), parked dense MLP controls (`dense_frob`,
     `shared_lowrank_2F`, `group_lasso`, `nuclear_norm`), and `v6`-style bilinear operators (`bilinear_ops`, `_gl`, `_frob`, `_nuc`) across
     4 unaligned 3-sense worlds (`W1_F1_count`, `W2_F2_ord_ord`, `W3_F2_ord_cat`, `W4_F3_mixed`, $d = 64$). Fresh seeds decisively
     settled [direction review §C1](direction-review.md#c1-settle-whether-the-pressure-survives-more-than-one-factor) and O3:
     (i) **`sparse48` is retired from multi-factor sensory boundaries (`R1` `3/3` PASS):** `shared_rigl_k1` hit `1.000` on `5/5` seeds
     at $F = 1$ (`W1`), but starved the cyclic `kind` factor on **`5/5` fresh seeds** in `W3` and `W4` (`idAw ≈ 0.500`, `exW = 0.162 /
     0.170`), while `k = 2` restored fit (`1.000`) at the cost of collapsing cross-sense transfer (`exW = 0.021–0.054`);
     (ii) **raw `bilinear_ops` failed completely (`R3.1` PASS: `exW = 0.000–0.031`, `rC = 29–50`), whereas zero-SVD Frobenius L2
     regularization on `v6`-style bilinear operators (`bilinear_ops_frob_lam0.005`, Theorem B1 nullspace annihilation) beat both SVD
     `bilinear_ops_nuc` and axis-aligned `bilinear_ops_gl` on multi-factor worlds** — scoring **`0.915`** (`W2`), **`1.000` on `5/5`
     fresh seeds (`W3`)**, and **`0.916`** (`W4`, `3/5` perfect `1.000`, `idAw = 1.000` on `20/20` world-seed pairs vs. `≤ 0.170` for
     every MLP/sparse arm and `0.507` for `fixed_topo_oracle`); only tiny 1-factor $N = 12$ `W1` exposed a $K = 4$ piecewise-curve
     limit (`exW = 0.320`, causing `R3.2`/`R3.3` to fail). **Architectural outcome:** rotation-invariant L2-regularized bilinear
     operators over RMS-normalized sensory adapters supersede `sparse48` at the multi-factor sensory-to-core boundary. A 5-fresh-seed
     (`571–575`, `16.07 min` CPU) [docking follow-up](memory-interface-v6-track3-docking-followup.md) further showed that freezing the
     L2-regularized Phase-1 core during Phase 2 (`0.000` drift, zero replay, `3.4×–6.6×` faster Phase 2) closes `W1` (`0.240 → 1.000`
     on `5/5` seeds, `rC = 3.4`), `v6`-faithful factorized `(B, cf, cb)` L2 + annealed branch noise matches replay on `W3` (`0.931`),
     and remaining `W2`/`W4` frozen-docking drops (`0.73–0.75` vs. `0.93` replay) are purely Phase-2 `E_C` local minima (`Canc = 0.85–0.90`,
     `rA ≈ rC`) rather than nullspace leakage.
