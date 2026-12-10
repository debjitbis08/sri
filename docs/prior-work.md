# Prior work

Living survey of established methods related to this project, maintained under
[literature review for contracts](literature-review.md). It covers the
continuous three-module line: the three-module, graded, local consolidation and
local contrastive studies. The discrete core-mediation and graph-reachability
studies are not yet reviewed.

## Search record and evidence levels

### 2026-12-09 | K.5 directed exploration

Search topics were Thrun counter-based directed exploration and Bellemare
count-based exploration with intrinsic motivation. The starting point is the
[seed 791 evaluation](phase-k5-agent-results.md).

- **[read]** Thrun (1992), *Efficient Exploration in Reinforcement Learning*,
  §5.2.1 and Theorems 1–2. Exploration counts can direct behavior with or
  without a complete action model. The bounds apply to finite, deterministic,
  ergodic tasks under the paper's policies. K.5 has partial action grounding
  and a tight episode budget. [Technical report](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/thrun_sebastian_1992_1/thrun_sebastian_1992_1.pdf)
- **[abstract]** Bellemare et al. (2016), *Unifying Count-Based Exploration and
  Intrinsic Motivation*. The study uses density-model pseudo-counts to
  generalize exploration bonuses beyond exact states and evaluates them on
  Atari. K.5 supplies numeric relational state for a simpler episodic trial
  count. A learned density model would introduce extra computation and another
  representation choice. [NeurIPS paper](https://proceedings.neurips.cc/paper/2016/hash/afda332245e2af431fb7b672a68b659d-Abstract.html)
- **[derived, hypothesis]** Route a stalled controller over observed directed
  transitions to a reachable untried intervention. Use numeric scene and
  action context for retry control, excluding view jitter, and preserve
  grounded refutations. Counts can prioritize irrelevant states or miss useful
  interactions behind an unobserved path. Compare frontier routing against
  local least-tried action selection and the existing agent at matched
  preparation and episode budgets.

### 2026-12-09 | K.5 simulated perception

Searches covered “DINO DINOv2 emergent properties”, “Landau Smith Jones shape
bias”, “Geirhos ImageNet texture shape”, “Shepard generalization”, “Nosofsky
attention similarity”, “Kruschke ALCOVE”, “Bohg interactive perception” and
“Wu Galileo object mass”.

- **Frozen visual features.** DINO and DINOv2 **[read: abstracts and
  introductions]** report semantic structure and transfer from frozen visual
  features. Their results concern images and learned encoders. K.5 uses
  synthetic factors mixed by a fixed semi-orthogonal projection with an additive
  domain shift. The experiment isolates how to use features of this form.
  [Caron et al.](https://arxiv.org/abs/2104.14294)
  [Oquab et al.](https://arxiv.org/abs/2304.07193)
- **Shape bias and texture confounds.** Landau et al. **[abstract]** report a
  shape preference in novel object-word extension. Geirhos et al.
  **[read: cue-conflict experiment]** find a texture preference in the tested
  ImageNet classifiers when cues conflict. These studies concern labels and
  recognition. K.5 assigns functional evidence through intervention and
  deliberately reuses colours across functional roles.
  [Landau et al.](https://www.sciencedirect.com/science/article/pii/0885201488900147)
  [Geirhos et al.](https://arxiv.org/abs/1811.12231)
- **Similarity and relevance.** Shepard **[abstract]** links generalization
  to distance in a fitted psychological space. Nosofsky **[read: model]**
  extends exemplar comparison with dimensional attention. ALCOVE
  **[read: model and simulations]** learns coordinate relevance from errors.
  Dense K.5 mixing puts relevance across observed coordinates. **[Derived]**
  Orthogonal mixing preserves latent dot products before offsets and noise.
  Averaging varied positive colours can reduce nuisance variation even without
  relevance learning. A shared offset can distort cross-room cosine comparisons
  after normalization. Measure both prototype and nearest-exemplar cosine before
  fitting a relevance metric. Identical visual distributions cannot identify
  hidden functional differences without additional evidence.
  [Shepard](https://pubmed.ncbi.nlm.nih.gov/3629243/)
  [Nosofsky](https://cseweb.ucsd.edu/~gary/PAPER-SUGGESTIONS/nosofsky-JEP-Gen-1986.pdf)
  [Kruschke](https://sites.socsci.uci.edu/~lpearl/courses/readings/Kruschke1992.pdf)
- **Interactive perception.** Bohg et al. **[read: introduction and taxonomy]**
  distinguish creating new sensory signals from exploiting regularities in
  action and perception. Galileo **[read: abstract and model]** infers
  properties from videos with inverse simulation, including mass under contact.
  K.5 supplies a simple contact-conditioned measurement directly. Its
  matched-load and missing-load controls isolate whether that measurement
  affects the next decision.
  [Bohg et al.](https://arxiv.org/abs/1604.03670)
  [Wu et al.](https://papers.nips.cc/paper_files/paper/2015/file/d09bf41544a3365a46c9077ebb5e35c3-Paper.pdf)


### 2026-12-09 | K.5 Agent Design

Targeted queries covered “Snell Swersky Zemel prototypical networks”,
“Bohg interactive perception”, “Sutton Precup Singh options initiation
termination”, and “NIST prediction limits for one new observation”.
The [agent design](phase-k5-agent-design.md) also builds on the K.5
world-contract review above.

- **Prototype classification.** Snell et al. **[abstract]** report few-shot
  classification by distances to prototypes in a learned metric space.
  K.5 uses fixed features and one positive role prototype. The empirical
  question is the effect of this ranking on action. **[Derived]** On the
  unit sphere, maximizing cosine is equivalent to minimizing squared
  Euclidean distance to the normalized mean. It preserves the same ordering
  as distance to the unnormalized mean when that mean is nonzero and fixed.
  Equal or similar appearance can still rank a counterexample first.
  [Snell et al.](https://arxiv.org/abs/1703.05175)
- **Single-observation prediction.** The Student-t prediction interval
  **[read: NIST formula and assumptions]** covers one future normal
  observation at its nominal level under independent reference samples.
  K.5 uses one reading per role-confirmed object to avoid counting correlated
  within-carry sensor samples as extra independent evidence. Applying a
  fixed conventional prediction level is cheaper than fitting class
  likelihoods from heavy negatives or tuning a fusion weight. The small
  support and dependence on the model assumptions make the interval and
  its decisions empirical review items.
  [NIST Dataplot prediction limits](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/predlimi.htm)
- **Temporally extended options and active sensing.** Sutton et al.
  **[abstract]** formalize temporally extended actions with initiation,
  policy and termination. Bohg et al. **[read: taxonomy]** identify
  interaction-generated measurements and exploitation of action/perception
  regularities. K.5 reuses existing short options and terminates a carry
  prefix when an observed contraindication arrives. **[Derived]** A single
  null transition under an unbound actuator can be consistent with multiple
  operator meanings. The intervention supplies a raw action and an
  observation, leaving grounding ambiguous in that case.
  [Sutton et al.](https://doi.org/10.1016/S0004-3702(99)00052-1)
  [Bohg et al.](https://arxiv.org/abs/1604.03670)

2026-12-04: [Phase K.1-v2 Specification — Domain-General Numerical Core & Anti-Hardcoding Reset (`src/phase_k_core/`)](phase-k1-v2-spec.md)
(post-smoke architectural audit of [phase-k1-contract.md](phase-k1-contract.md) & [phase-k1-smoke-results.md](phase-k1-smoke-results.md) on `seed 765` at commits `f1b13b8`..`4897668` **[read: `src/phase_k_core/*`, `reports/phase-k1-smoke.json.gz`]** — `11.3 s` wall / `78.9 s` worker CPU, `6/10` bars, `766–770` preserved unburned; fresh seeds `771–780` allocated to `K.1-v2`; literature search conducted 2026-12-04 via `"A generalized solution of the orthogonal Procrustes problem" Schonemann 1966 "Seeded graph matching" Fishkind 2019 arxiv`):
- **Architectural audit of `K.1` v1 (`seed 765`)** **[read: `src/phase_k_core/*`]**:
  - While `K.1` v1 passed language-independence (`0` string/AST violations), latency (`1.73 ms` max P50), and `PI04` mid-stream equivalence (`max |Δθ| = 0.0`), five implementation shortcuts specialized `src/phase_k_core/` to 4-orientation 2D grids rather than a multi-cut relational core: (1) `align.py` hard-coded the `8` planar $D_4$ matrices and `24` $S_4$ permutations (`192` frames) and skipped alignment whenever `c_nact != s_nact`; (2) `planner.py` indexed states as `W * H * 4` cells and hard-coded 1-cell crate pushing (`bx = nx + dx`) and modulo-4 turn reversal (`(ec - d_pred) % 4`) instead of learning multi-entity `PState` effects; (3) `relcore.py` restricted scoring to 2 unary slots (`e_u = e_0` constant), left the MLP parameter-unmatched (`5,682` vs. `10,370`), and copied `self.pB = self.B.copy()` so `S2/S3` continual updates never tested basis retention; (4) `planner.py` ran unbounded full-grid Bellman sweeps rather than `B_sweep <= 16` prioritized sweeping; and (5) `override.py` keyed exact overrides on a whole-room `layout` hash (`hash_seq([W, H, cell_hash])`).
  - Benchmark & protocol lessons **[read, derived]**: (i) testing 12 episodes on a single hazard-free `6 × 4` schema with `3 × optimal` steps allowed tabular `cold_start` to fill all 24 entries in Episode 1 (`0.85×` mean steps, `3/4 = 0.75` early solve vs. `1.00`, missing `B2`/`B5`); (ii) allowing `untrained_random_weights_core` to run online tabular kinematic learning inside each episode yielded `0.17 > 0.15` (`B3`); and (iii) open-corridor turn reversal without adjacent hazards or tight step caps cost a replanner only `+2` steps (`rigid = 1.00` on `S3c`, `B4`).
- **Dimension-general frame alignment via Orthogonal Procrustes SVD + Rectangular Seeded Graph Matching (`align.py`)**:
  - **Schönemann (1966)**, *A generalized solution of the orthogonal Procrustes problem* (*Psychometrika* 31(1):1–10) **[search summary, familiar]** & **Fishkind et al. (2019)**, *Seeded graph matching* (*Pattern Recognition* 87:203–215, [arXiv:1209.0367](https://arxiv.org/abs/1209.0367)) **[search summary]**: *what theory establishes:* for any coordinate dimension $d_c \ge 1$ ($d_c = 1$ signed line, $d_c = 2$ plane, $d_c = 3$ space), $\arg\min_{Q \in O(d_c)} \sum_i w_i \|\delta_i - Q \Delta_i\|_2^2$ has exact closed-form solution $\hat{Q} = U V^\top$ from SVD $C = \sum_i w_i \delta_i \Delta_i^\top = U \Sigma V^\top$, and the singular values $\Sigma = \operatorname{diag}(\sigma_1, \dots, \sigma_{d_c})$ identify the exact resolved subspace $\Pi_{\text{res}} = U_{\sigma > \varepsilon} U_{\sigma > \varepsilon}^\top$ vs. unresolved reflection/rotation nullspace $I_{d_c} - \Pi_{\text{res}}$ without enumerating $D_4$ **[derived]**; meanwhile, padding canonical adjacency/interaction tensors with $A_{\text{new}} - A_{\text{canon}}$ null/slack operators reduces unequal-size operator alignment ($A_{\text{new}} \ge A_{\text{canon}}$ with distractors) to rectangular Sinkhorn/FAQ + Hungarian assignment; *known failure mode:* noisy or collinear displacements leave $\operatorname{rank}(\Sigma) < d_c$, which must gate predictions via $\|(I - \Pi_{\text{res}})\hat{Q}\Delta\|_2$ rather than trusting arbitrary SVD nullspace basis vectors **[derived]**; *project design **[derived, hypothesis]**:* replace `D4`/`PERMS` with alternating rectangular Sinkhorn/FAQ (actions $A_2 \times A_1$ and discrete nodes $M_2 \times M_1$) + Orthogonal Procrustes SVD ($\mathbb{R}^{d_c \times d_c}$), verified mechanically on $d_c \in \{0, 1, 2\}$ and $A_2 > A_1$.

2026-12-03: [Phase J Closure (`seed 755` Smoke HOLD, `12/23` Bars)](phase-j-boundary-checkpoint.md) & [Phase K Vertical-Cut Program (`K.1–K.3`, `src/phase_k_core/`)](phase-k-program.md)
(post-smoke closure of [phase-j-contract.md](phase-j-contract.md) at commits `59e1890`..`fced745` **[read: `reports/phase-j-smoke.json.gz`, `reports/phase-j-smoke-runtime.json`, [phase-j-smoke-results.md](phase-j-smoke-results.md), `src/phase_j_core/*`]** — `998.40 s` wall / `9,013.90 s` worker CPU, confirmation seeds `756–760` preserved unburned; pre-design literature searches conducted 2026-12-03 via `"Note on the quadratic penalties in elastic weight consolidation" Huszar 2018 arxiv "Progress & Compress" Schwarz 2018 arxiv`, `"Real-time heuristic search" Korf 1990 Artificial Intelligence "D* Lite" Koenig Likhachev 2002 AAAI`, `"Prioritized sweeping: Reinforcement learning with less data and less time" Moore Atkeson 1993 Machine Learning`, `"What Learning Systems do Intelligent Agents Need? Complementary Learning Systems Theory Updated" Kumaran Hassabis McClelland 2016`, `"Neural Episodic Control" Pritzel 2017 arxiv "Fast deep reinforcement learning using online adjustments from the past" Hansen 2018 arxiv`, and `"Fast Approximate Quadratic Programming for Graph Matching" Vogelstein 2015 arxiv "Towards a Definition of Disentangled Representations" Higgins 2018 arxiv`; full-paper checks remain required before freezing each cut's contract):
- **Empirical lessons from `Phase J` (`seed 755`) motivating vertical cuts** **[read: local receipt & code]**:
  - Strict numerical arrays (`src/phase_j_core/`, `~2.5k` LOC, `PI03 <= 4.49 MB`, `max |Δθ| == 0.0` mid-stream resume) passed static language-independence checks, restored `B4_boxpush` from `0.400` (`pose_leaky_relmatrix_ablation`) to `1.000`, beat `fair_adapted_mlp_numeric` on `CLUTRR` `k=5,6` (`0.950` vs. `0.900`) and `C1`/`C2` late (`1.000` vs. `0.375`/`0.625`), and abstained on `C_confounded` (`0` vs. `1` decoy `SET` row).
  - Four concrete architectural omissions caused the `11/23` misses: (i) uninformed uniform-cost search ($h = 0$) calling `500`-node `nav_reach` BFS per macro expansion (`6.63M` expansions, `820.8 ms` P50 on `C3`; `0.00` on `DoorKey`/`HiddenLock`); (ii) omitted cross-scope operator alignment (`0.00` early-transfer gain on `C1`/`C2`); (iii) missing signed/monotone numeric order belief (`B5d` `55.5`) and prompt-to-goal binding (`B5c` `0.125`); and (iv) `RelCore.snapshot_anchor()` overwriting `self.anchor` with drifted weights without cross-scope replay or per-scope `temp` (`CLUTRR` `0.96 -> 0.12`, `AlchemyCraft` `1.00 -> 0.00` in `B6`) plus `learning_frozen` returning before runtime plan invalidation (`BoxPush` `1.00 -> 0.00` in `B6`).
- **Multi-task EWC anchor drift vs. Laplace/Gaussian precision consolidation (`Layer 1`)**:
  - **Huszár (2018)**, *Note on the quadratic penalties in elastic weight consolidation* (*PNAS* 115(11):2496–2497, [arXiv:1712.03847](https://arxiv.org/abs/1712.03847)) **[search summary]** & **Schwarz et al. (2018)**, *Progress & Compress: A scalable framework for continual learning* (ICML 2018, [arXiv:1805.06370](https://arxiv.org/abs/1805.06370)) **[search summary]**: *what they established:* sequentially re-centering a single quadratic penalty at drifted $\theta_t$ without combining prior quadratic modes loses the earlier task optimum, while summing unnormalized penalties misweights shared parameters; under diagonal Laplace/Gaussian approximation, multiplying $\mathcal{N}(\theta; \theta^*_{\text{old}}, F_{\text{old}}^{-1})$ by $\mathcal{N}(\theta; \theta_{\text{new}}, F_{\text{new}}^{-1})$ yields exact precision $F_{\text{tot}} = F_{\text{old}} + F_{\text{new}}$ and precision-weighted mean $\theta^*_{\text{tot}} = F_{\text{tot}}^{-1}(F_{\text{old}}\theta^*_{\text{old}} + F_{\text{new}}\theta_{\text{new}})$ **[derived]**; *setting difference & known failure mode:* diagonal Laplace breaks when $\theta_{\text{new}}$ leaves the local quadratic basin of task 1; *project design **[derived, hypothesis]**:* combine precision-weighted $\theta^*_{\text{tot}}$ updates, per-scope calibration `temp[scope]`, and bounded stratified replay (`>= 2` rows per active slot across all prior scopes), alongside separating `weights_frozen` from live runtime episode state.
- **Symmetry-group operator alignment & dihedral gauge bounds (`Layer 2`, `K.1` Analogy)**:
  - **Higgins et al. (2018)**, *Towards a Definition of Disentangled Representations* ([arXiv:1812.02230](https://arxiv.org/abs/1812.02230)) **[search summary]**, **Vogelstein et al. (2015)**, *Fast Approximate Quadratic Programming for Graph Matching (FAQ)* (*PLOS ONE* 10(4):e0121002, [arXiv:1112.5507](https://arxiv.org/abs/1112.5507)) **[search summary]**, & **Galkin et al. (2024)**, *ULTRA* ([arXiv:2310.04562](https://arxiv.org/abs/2310.04562)) **[search summary]**: *what they demonstrated:* Higgins et al. formalize spatial/factor structure via group actions ($G = G_1 \times \dots \times G_k$) acting on subspaces; FAQ solves graph/operator alignment via continuous doubly-stochastic Frank–Wolfe/Sinkhorn relaxation followed by linear assignment in $O(A^3)$ per step; *algebraic limit **[derived]**:* the 2D grid group $C_4 \ltimes \mathbb{Z}^2$ (cyclic turns + commuting translations conjugated by $R T_x R^{-1} = T_y$) has outer automorphism group isomorphic to the dihedral group $D_4$ of order $8$ ($4$ compass rotations $\times 2$ chiral reflections), so ungrounded operator-interaction tensors alone identify actions only up to an $8$-element orbit ($\le 1/8$ exact label match without coordinate grounding); *project hypothesis **[derived, hypothesis]**:* matching operator cycle/commutator/conjugation tensors via FAQ/Sinkhorn narrows $A!$ permutations to the $D_4$ orbit immediately, and $1\text{–}2$ observed coordinate displacements break the $D_4$ gauge to transfer the full `(act, ego)` kinematic map in $\le 4$ probes (`vs. cold_start` and `no_analogy_ablation`).
- **Complementary fast-slow override & real-time heuristic / prioritized repair (`Layer 3`, `K.1` Override)**:
  - **Kumaran, Hassabis & McClelland (2016)**, *What Learning Systems do Intelligent Agents Need? Complementary Learning Systems Theory Updated* (*Trends Cogn. Sci.* 20(7):512–534) **[search summary]**, **Pritzel et al. (2017)**, *Neural Episodic Control* (ICML 2017, [arXiv:1703.01988](https://arxiv.org/abs/1703.01988)) **[search summary]**, & **Hansen et al. (2018)**, *Fast deep reinforcement learning using online adjustments from the past (EVA)* (NeurIPS 2018, [arXiv:1810.08163](https://arxiv.org/abs/1810.08163)) **[search summary]**: *what they demonstrated:* pairing slow parametric structure (neocortical schema) with a high-precision non-parametric episodic lookup/trajectory adjustment allows $1\text{–}2$ local surprises to override parametric predictions immediately without destructive gradient updates to the schema; *setting difference:* NEC/EVA adjust scalar Q-values in fixed-action Atari domains rather than overriding relational transition/kinematic priors across scopes.
  - **Korf (1990)**, *Real-Time Heuristic Search (`LRTA*`)* (*Artificial Intelligence* 42(2–3):189–211) **[search summary]**, **Koenig & Likhachev (2002)**, *`D* Lite`* (AAAI 2002, pp. 476–483) **[search summary]**, & **Moore & Atkeson (1993)**, *Prioritized Sweeping* (*Machine Learning* 13:103–130) **[search summary]**: *what theory & literature establish:* in partially known or locally deceptive graphs (where default geometric heuristic $h_0(s, g)$ is violated by obstacles, slides, or non-local edges), `LRTA*` guarantees completeness by updating state heuristics locally upon bumps (slow $O(N^2)$ worst-case trial convergence on dead-end corridors), whereas incremental backward search (`D* Lite`) and `Prioritized Sweeping` propagate edge-cost/transition surprises backward along predecessors in $O(B \log N)$ per surprise; *known failure modes & cheaper baseline **[derived]**:* (i) if non-local shortcuts (e.g. teleporters/portals) make $h_0$ **inadmissible** ($h_0(s, g) > d^*(s, g)$), standard $A^*$ with $h_0$ fails to route through the shortcut unless discovered portal entrances act as backward-swept subgoal landmarks $h_{\text{eff}}(s, g) = \min\bigl(h_0(s, g),\, h_0(s, p_{\text{in}}) + c_{\text{portal}} + \hat{d}(p_{\text{out}}, g)\bigr)$ **[derived]**; and (ii) tabular `LRTA*` over pose keys is a mandatory cheaper classical baseline (`tabular_lrta_star_baseline`) that any operator-prior + backward-sweep architecture must beat on steps-to-solve and P50 latency at matched budgets.

2026-12-03: [Phase J Design — Language-Independent Numerical Relational-Matrix Core (`src/phase_j_core/`)](phase-j-design.md)
(revised after methodological & mathematical review; pre-contract literature review following the `seed 660` closure of `Phase I.2` in [phase-i2-boundary-checkpoint.md](phase-i2-boundary-checkpoint.md), the strict numerical architecture rule in [language-independent-architecture.md](language-independent-architecture.md), and the post-smoke applicability diagnosis in [phase-i2-views3-vs-mlp-diagnosis.md](phase-i2-views3-vs-mlp-diagnosis.md) **[read: local receipts & code]**; confirmation seeds `736–740`, `741–745`, and `746–750` remain unburned; fresh seeds `751–760` allocated to `Phase J`; literature searches conducted 2026-12-03 via `"Towards Foundation Models for Knowledge Graph Reasoning" Galkin Yuan Mostafa Tang Zhu ULTRA relation graph arxiv`, `"Differentiable Learning of Logical Rules for Knowledge Base Reasoning" Yang Cohen NeuralLP "DRUM" Sadeghian arxiv`, `"Neural Logic Machines" Dong Mao Lin Wang Li Zhou 2019 relational tensor arxiv`, `"Neural Programmer-Interpreters" Reed de Freitas program embedding key value arxiv`, `"Contrastive Learning of Structured World Models" Kipf van der Pol Welling arxiv`, `"TuckER: Tensor Factorization for Knowledge Graph Completion" Balazevic arxiv "Modeling Relational Data with Graph Convolutional Networks" Schlichtkrull`, `"Value Iteration Networks" Tamar Wu Thomas Levine Abbeel arxiv "The Option-Critic Architecture" Bacon Harb Precup arxiv`, `"Loss of plasticity in deep continual learning" Dohare Hernandez-Garcia Lan Mahmood Sutton Nature 2024`, `"On Calibration of Modern Neural Networks" Guo Pleiss Sun Weinberger 2017 arxiv`, and `"The Evidence Framework Applied to Classification Networks" MacKay 1992 probit approximation pi/8`):
- **What sharing `{B_h}` guarantees vs. separation of score prediction, state transformation, and composition (`CalibratedRelMatrixCore`)**:
  - **Balažević, Allen & Hospedales (2019)**, *TuckER* (EMNLP 2019, [arXiv:1901.09590](https://arxiv.org/abs/1901.09590)) **[read via [relation-algebra-code-space-notes.md](relation-algebra-code-space-notes.md)]**, **Schlichtkrull et al. (2018)**, *R-GCN* ([arXiv:1703.06103](https://arxiv.org/abs/1703.06103)) **[search summary]**, **Guu, Miller & Liang (2015)**, *Traversing Knowledge Graphs in Vector Space* ([read: §§1–2 via review]), & **Kipf, van der Pol & Welling (2020)**, *C-SWM* ([arXiv:1911.12247](https://arxiv.org/abs/1911.12247)) **[search summary]**: *what theory & literature establish:* sharing a $d \times d$ basis $\{B_h\}$ guarantees **only** shared bilinear subspace parameterization and exact converse scoring ($e_u^\top M e_v = e_v^\top M^\top e_u$ via swapping $(c_f, c_b)$) **[derived]**; as shown in [architecture-math-review.md](architecture-math-review.md) **[derived]**, it does **not** guarantee composition because (i) $\operatorname{span}\{B_h, B_h^\top\}$ is not closed under matrix multiplication, (ii) $A_s A_r = X^\top M_s (X X^\top) M_r X$ contains the finite-scene projector $X X^\top = \sum_{w=1}^N e_w e_w^\top$ (which has rank $\le N < d$ whenever $N < d$ and cannot equal $\propto I_d$ on small graphs), (iii) real matrix products sum signed paths rather than Boolean $\exists w$, and (iv) binary feasibility log-odds are distinct from state-transition maps $\mathcal{X}_t \mapsto \hat{\mathcal{X}}_{t+1}$; *project design **[derived, hypothesis]**:* separate (A) bilinear feasibility/truth scoring, (B) primary-state transition deltas (excluding derived geometry), and (C) exact Boolean/max-product composition on observed entity graphs vs. empirically path-trained hop-by-hop propagation $h_{\tau+1} = \operatorname{sNorm}(M_{r_\tau} h_\tau)$ on latent relational graphs, tested against a fairly adapted continual MLP (`fair_adapted_mlp_numeric`) and factorized `Views3` defect controls.
- **Post-training probability calibration & epistemic moderation vs. initialization centering**:
  - **Guo, Pleiss, Sun & Weinberger (2017)**, *On Calibration of Modern Neural Networks* (ICML 2017, [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)) **[search summary]** & **MacKay (1992)**, *The Evidence Framework Applied to Classification Networks* (*Neural Computation* 4(5):720–736) **[search summary]**: *what they demonstrated:* subtracting $\log K$ centers $\operatorname{logsumexp}(s) - \log K$ at zero only when all $s_k = 0$ (by Jensen's inequality, non-zero zero-mean $s_k$ still have positive expectation $\approx \frac{K-1}{2K}\sigma^2$ **[derived]**), and post-training logits become overconfident under class-balanced replay or covariate shift regardless of initialization; Guo et al. calibrate trained logits via held-out NLL **temperature scaling** $\ell / T_{\text{cal}}$ and measure **ECE**, while MacKay's **probit-Laplace moderation** $\sigma\bigl(\mu / \sqrt{T_{\text{cal}}^2 + \frac{\pi}{8}\sigma_{\text{epist}}^2}\bigr)$ shrinks predictions toward `0.50` when feature-space epistemic variance $\sigma_{\text{epist}}^2 = \phi^\top \Sigma \phi$ is large; *project implication **[derived, hypothesis]**:* Undo per-slot class-weight log-odds shifts $\log(w_+/w_-)$, fit post-consolidation $T_{\text{cal}}$, evaluate online pre-update ECE/Brier/NLL across all arms, and separate optimistic planning UCB ($p_{\text{UCB}} \ge \tau_{\text{plan}}$) from conservative skill-revocation LCB ($p_{\text{LCB}} \ge 0.90$).
- **Zero-shot cross-vocabulary alignment via numerical relation-interaction graphs (`aligner.py`)**:
  - **Galkin et al. (2024)**, *Towards Foundation Models for Knowledge Graph Reasoning (ULTRA)* (ICLR 2024, [arXiv:2310.04562](https://arxiv.org/abs/2310.04562)) **[search summary]** & local Yoneda response geometry ([set-types-geometry-v1-results.md](set-types-geometry-v1-results.md)) **[read]**: *what ULTRA demonstrated:* representing relations strictly through a numerical **graph of relations** with four structural edge-to-edge incidences (head-to-head, tail-to-tail, head-to-tail, tail-to-head) enables zero-shot inductive transfer across unseen relation vocabularies with zero string names; *known failure mode:* exact graph automorphisms remain indistinguishable without active local probes ($\le 1/|\text{Aut}|$, [architecture-math-review.md](architecture-math-review.md) §P6); *project hypothesis **[derived, hypothesis]**:* combining intrinsic physical operator signatures (`n_phys_moved`, contact locus, reversibility, $\|M_s E\|_F, \|M_s^\top E\|_F$) with a 4-channel operator-interaction tensor $\mathcal{J}_\pi \in \mathbb{R}^{S \times S \times 4}$ via Sinkhorn/Hungarian assignment aligns scrambled/recycled domains without string role enums.
- **Matrix-algebraic predicate invention (`V1`), pre-action exposure cells & conditional setter identification vs. abstention (`V2`)**:
  - **Yang, Yang & Cohen (2017)**, *NeuralLP* ([arXiv:1702.08367](https://arxiv.org/abs/1702.08367)) **[search summary]**, **Sadeghian et al. (2019)**, *DRUM* ([arXiv:1911.00055](https://arxiv.org/abs/1911.00055)) **[search summary]**, **Dong et al. (2019)**, *NLM* ([arXiv:1904.11694](https://arxiv.org/abs/1904.11694)) **[search summary]**, & **Pearl (2009)** / **Bareinboim et al. (2022)** **[familiar/abstract]**: *setting & identification limits **[derived]**:* (i) observational `fail -> a_c -> succeed` contrasts conditioned only on `(Contact, step_count, probe_count)` do **not** eliminate confounding by unobserved episode state $U_{\text{ep}}$, policy-induced decoy visits, or co-executed candidate actions; and (ii) before any push succeeds ($n_+ = 0$), a blocked push has $\Delta X = 0$ and is observationally indistinguishable from a static wall; *project design **[derived, hypothesis]**:* partition transitions by **pre-action exposure cells** $\kappa_t = (a_t, c_{\text{locus}, t}, \hat{\pi}(v_t))$ so front-occupied failures stay isolated from free-space locomotion ($c_{\text{locus}}=0$) and re-index to the `n_phys = 2` coupled-push slot once $n_+ \ge 1$; allow local uncertain use of `PROVISIONAL` setters within budget, promote to `IDENTIFIED` **only** under isolated randomized `do(A_set=1)` vs. matched `do(A_set=0)` overlap ($n_{\text{treat}}, n_{\text{ctrl}} \ge 3$, $\ln\text{BF}_{+0} \ge 2.50$, zero co-executed confounders), retain **`UNKNOWN` (abstain)** when budget expires or confounders persist, and verify abstention on an explicit **confounded-setter decoy benchmark (`C_confounded`)**.
- **Initiation-scorer operator slots + fixed-width numerical microcode (`constructor_tables.py`)**:
  - **Reed & de Freitas (2016)**, *NPI* ([arXiv:1511.06279](https://arxiv.org/abs/1511.06279)) **[search summary]**, **Sutton, Precup & Singh (1999)**, *Options* **[familiar]**, **Tamar et al. (2016)**, *VIN* ([arXiv:1602.02867](https://arxiv.org/abs/1602.02867)) **[search summary]**, & **Bacon, Harb & Precup (2017)**, *Option-Critic* ([arXiv:1609.05140](https://arxiv.org/abs/1609.05140)) **[search summary]**: *project hypothesis **[derived, hypothesis]**:* represent each constructed skill $k$ via (1) an **initiation-feasibility scorer slot** $s_{\text{skill}}(k)$ in `CalibratedRelMatrixCore` (explicitly modeling Sutton's initiation/subgoal compatibility $\hat{I}_k(u, v, g_{\text{eff}})$, **not** a single-matrix state map, isolated via `no_skill_operator_slot_ablation`) and (2) a **fixed-width numerical microcode block `int16[L_steps, 8]`** defining multi-step state transformations over `memcpy`-able flat array states (`flat_microcode_no_call_ablation`, `rollout_deletion_pruning_ablation`).
- **Fairly adapted continual MLP comparator & resumable empirical-Fisher persistence (`PI03`)**:
  - **Kirkpatrick et al. (2017)**, *EWC* ([arXiv:1612.00796](https://arxiv.org/abs/1612.00796)) **[familiar]** & **Dohare et al. (2024)**, *Loss of plasticity in deep continual learning* (*Nature* 632:768–774) **[search summary]**: *methodological requirement **[derived]**:* comparing `CalibratedRelMatrixCore` only against `Phase I.2`'s frozen-hidden MLP on `B5d` would reward removing a self-inflicted MLP freezing handicap rather than demonstrating a relational-matrix advantage; `Phase J` therefore upgrades the primary comparator **`fair_adapted_mlp_numeric`** to use the **same** empirical-Fisher EWC + per-slot low-rank fast context/episodic modulation and neutral `0.50` initialization (retaining `frozen_hidden_mlp_legacy_ref` strictly as a non-bar diagnostic reference), and persists $\theta$, $\theta^*_{\text{anchor}}$, $F_\theta$, Laplace variances $\Sigma_s$, calibration $(T_{\text{cal}}, \Delta\ell_{\text{bal}})$, bounded `float32` replay tensors, and PRNG state inside raw binary `PI03` (`<= 4.38 MiB` worst-case at `H=20, S_max=192`), verified by a **mid-stream save/reload continued-learning equivalence gate** (`max |Δθ| == 0`).

2026-12-03: [Phase I.2 Boundary Closure (`seed 660` Smoke HOLD, `10/22` Bars)](phase-i2-boundary-checkpoint.md) & [Host-Language Independence Requirement](language-independent-architecture.md)
(post-smoke closure of [phase-i2-contract.md](phase-i2-contract.md) at commits `dac0d14`..`f27bd34` **[read: `reports/phase-i2-smoke.json.gz`, `reports/phase-i2-smoke-runtime.json`, [phase-i2-smoke-results.md](phase-i2-smoke-results.md)]**, `582.08 s` wall / `1,723.47 s` worker CPU, leaving confirmation seeds `746–750` unburned):
- **Empirical falsifications from `Phase I.2`'s orthogonal controls (`seed 660`)** **[read: local receipt, derived]**:
  - Contact gating restored `B2 AlchemyCraft` (`0.00 -> 1.00`), relative-entropy `V2` triggering lifted `B5b HiddenLock` (`0.50 -> 0.833` late, `+0.75` early), `B6` retention held `>= 1.00` across all 4 stages, and `Views3` beat `SimpleMLP` on `CLUTRR` `k=5,6` (`0.94` vs. `0.82`) and `B5d` (`227.5` vs. `5.5`).
  - However, growing a `17,484`-LOC symbolic Python AST/SCM layer overfitted dev seeds `31–37` (`1.00` dev $\to$ `0.625` `C1`, `0.125` `C2`, `0.375` `C3` on `seed 660`) and pushed P50 latency to `29.9–84.9 ms`: (i) on `C3`, `no_cf_pruning_stitch_ablation` (`0.875` late, `1,307` exp/solve) and `no_l2_setter_confirm_ablation` (`1.000` late) both beat `causal_constructor_full` (`0.375` late, `12,713` exp/solve), showing Stitch's arity penalty already avoided bundling the 5th `?aux` bell parameter without rollout deletion while multi-episode randomized setter trials starved 16-episode target budgets; (ii) deletion-rollout-free `backward_relevance_slicing_ablation` (`0.029 s` slice, `0.183 s` total synthesis) matched `causal_constructor_full` (`3.374 s`, **`18.4×` slower**) at `0.167` early / `0.375` late; (iii) `flat_synthesized_constructor_ablation` (`0.375` late, `0.3125` overall) and `interpreted_constructor_ablation` (`0.375` late, `43.36 s` vs. `43.59 s` bytecode inference) tied `causal_constructor_full`, while `fixed_skill_families_i1_baseline` (`0.625`) beat all three; and (iv) `SimpleMLP` beat `Views3` on interactive target transfer (`C1` `1.00` vs. `0.625`, `C2` `1.00` vs. `0.125`, `B4 BoxPush` `1.00` vs. `0.40`).
  - *Program implication **[derived]**:* Close `Phase I.2` with `746–750` unburned rather than patching symbolic Python AST rules, enforce [language-independent-architecture.md](language-independent-architecture.md) (all states, concepts, roles, and skills represented strictly as numerical tensors and relational-matrix coordinates, zero string tags/ASTs), and incorporate the post-smoke `Views3` vs. `SimpleMLP` interactive applicability diagnosis ([phase-i2-views3-vs-mlp-diagnosis.md](phase-i2-views3-vs-mlp-diagnosis.md)) before designing the next core.

2026-12-03: [Phase I.2 Contract](phase-i2-contract.md), review of the four development changes made after
the design review above ([phase-i2-regression-diagnosis.md](phase-i2-regression-diagnosis.md),
[phase-i2-remediation.md](phase-i2-remediation.md)). No new literature search was run for these changes;
every source below is cited from memory **[familiar]**, so none of this is a novelty claim. Local evidence
is **[read: local logs]** under `reports/phase-i2-diagnosis/`.
- **Sleep at episode boundaries (timeouts included).** Corresponds to updating at the end of every
  episode, as in episodic Monte Carlo and Dyna-style planning updates (Sutton & Barto 2018) **[familiar]**.
  Nothing new; it removes a defect where consolidation ran only on success or on enough surprises, so
  failures absorbed by a latent flip were never audited **[read: local logs]**.
- **Repair refutation bound to the target's entity class.** Corresponds to keeping hypothesis
  elimination conditional on its context: context-specific independence (Boutilier et al. 1996)
  **[familiar]**, and object-class abstraction in object-oriented MDPs (Diuk, Cohen & Littman 2008)
  **[familiar]**. Known failure mode: a wrong class key splits one class or merges two; here the key is the
  same `_class_sig` used everywhere else in the SCM. Cheaper alternative considered: refusing diagnostics
  on non-goal entities (the diagnosis doc's intervention) is narrower and needs goal access.
- **Kind-attribute fallback for entity classes.** When unrefined witness bindings claim every static
  attribute, the class falls back to the attribute(s) seen on almost all non-focal entities, i.e. the
  entity type. This is the object-type abstraction of relational and object-oriented RL (Diuk et al. 2008;
  Džeroski, De Raedt & Driessens 2001) **[familiar]**. Known failure: a domain whose type attribute is not
  the most frequent one; the fallback then keeps too much or too little.
- **Relative-entropy trigger for latent (V2) discovery.** The trigger compares V1's residual NLL with the
  unconditional outcome entropy, i.e. the fraction of outcome entropy left unexplained (one minus Theil's
  uncertainty coefficient) **[familiar]**. An absolute log-loss threshold depends on class prevalence (the
  class-imbalance problem; He & Garcia 2009) **[familiar]**, which is exactly the B5b failure. Known
  failure modes: noisy estimates at small counts (minimum 2 successes / 3 failures), and more audits that
  can start spurious candidate trials. That cost was observed: B5c fell from 1.00 to 0.875 late
  **[read: local logs]**. A cheaper or standard alternative is a Fisher exact or Beta-binomial test of
  failure dependence on candidate preconditions; not used, because the existing L2 confirmation already
  supplies the Bayes-factor test downstream.

2026-12-03: [Phase I.2 Design — Causal Compositional Constructor (`UC` × Structural Causal World Models, `src/phase_i2_core/`)](phase-i2-design.md) & [Phase I.1 Boundary Closure (`seeds 530–535`)](phase-i1-boundary-checkpoint.md)
(revised after external methodological review; post-smoke closure of [phase-i1-v6-contract.md](phase-i1-v6-contract.md) on `seed 535` at commit `7ee3a8f` **[read: local artifacts & code]**, leaving confirmation seeds `741–745` unburned; pre-contract literature review for `Phase I.2` conducted 2026-12-03 via `"On Pearl's Hierarchy and the Foundations of Causal Inference" Bareinboim Correa Ibeling Icard`, `"Top-Down Synthesis for Library Learning" Bowers Olausson Wong Grand Tenenbaum Ellis Stitch POPL 2023`, `"Transportability of Causal and Statistical Relations" Bareinboim Pearl selection diagrams`, `"Causal inference and the data-fusion problem" Bareinboim Pearl PNAS doi`, `"Woulda, Coulda, Shoulda: Counterfactually-Guided Policy Search" Buesing arxiv`, `"Causal Curiosity" Sontakke arxiv OR "Causal Influence Detection" Seitzer arxiv OR "Robust agents learn causal world models" Richens Everitt arxiv`, plus [universal-constructor-abstraction-notes.md](universal-constructor-abstraction-notes.md) **[read]**):
- **Post-run empirical outcome of `Phase I.1-v6` (`seed 535`, `reports/phase-i1-v6-smoke.json.gz`) & `v1–v6` synthesis** **[read: local receipt, derived]**:
  - `v6` (`212.75 s` wall / `608.40 s` worker CPU, `-46.5%` wall vs. `v5`; `47/50` tracks `<= 7.06 ms` P50) solved `B5d SymbolicAlchemy` (`258.25` eval on both `continual_full` and `cold`, `82.8%` of `311.75` oracle; `257.50` on `simple_mlp`) and `B5c PickupLoc` (`1.000` late, `15/16`), alongside `B1 CLUTRR` (`0.925`, `k5,6 = 0.89 > 0.84` MLP), `B3 Unlock` (`1.00`), `B4 BoxPush` (`1.00`), `C2` (`0.833/1.00`, `16.84×` speedup), `anti_minton = 1.00×`, and `26/26` `PI01` round-trips (`<= 2.00 MiB`), while `10/17` bars passed overall (`all_passed == False`).
  - Crucially, the remaining failures exposed the exact architectural boundary of `Phase I.1`: (i) `_graph_probed_counts` incremented on non-colocated `brew(cauldron)` (`r_loc(focal) != r_loc(cauldron)`), a missing-contact applicability bug (`B2` `1.00 -> 0.00`); (ii) explorer Priority 1 (`motif_probes`) preempted 4-direction `EGO_CYCLIC` calibration on `C1` (`1.00 -> 0.333` early); (iii) missing `cutset` dead-end propagation on `cont_target` goals + `"attr_local"`/`"attr_locals"` key mismatch left `B5b` at `0.50` late (`17.67 ms` / `119.42 ms` P50); and (iv) two pass-bar formulas (`1.00 - 1.00 = 0.00 < 0.20` ceiling on `B5a`; single-seed un-smoothed `steps1` ratio on `C1`) created artificial false negatives. Meanwhile, `verify_cf_trace` (`Gate-1` counterfactual replay) cleanly rejected `recurrence=6` spurious `ActivateEnablerAndOpen` (`cf_agreement = 0.333 < 0.90`). `Phase I.1` is frozen at `7ee3a8f` (`1,762.06 s` cumulative `v1–v6` wall, `5,066.69 s` worker CPU) with `741–745` preserved unburned.
- **Description-driven compositional construction vs. corpus-compression library learning**:
  - **von Neumann (1951)**, *The General and Logical Theory of Automata* ([Collected Works pp. 315–317](https://www.cs.jhu.edu/~basu/Papers/VonNeumann1951.pdf)) **[read: relevant passage via [universal-constructor-abstraction-notes.md](universal-constructor-abstraction-notes.md)]**, **Ellis et al. (2021)**, *DreamCoder* ([arXiv:2006.08381](https://arxiv.org/abs/2006.08381)) **[abstract]**, & **Bowers et al. (2023)**, *Top-Down Synthesis for Library Learning (Stitch)* (POPL 2023, [arXiv:2211.16605](https://arxiv.org/abs/2211.16605), [doi:10.1145/3571234](https://doi.org/10.1145/3571234)) **[abstract]**: *what they demonstrated:* von Neumann separates description-driven construction $A(I_M) \mapsto M$ from instruction copying/reproduction; DreamCoder and Stitch discover reusable typed subprograms by MDL/syntactic corpus compression, with Stitch's branch-and-bound top-down abstraction search running $10^3\text{–}10^4\times$ faster than deductive refactoring; *setting difference & known failure mode:* both DreamCoder and Stitch operate on deterministic functional corpora where syntactic frequency implies utility—in interactive worlds with bundled conjunctive source goals or exploratory detours, unpruned trace compression risks absorbing co-executed source actions into narrower subgoal skills (depending on MDL arity vs. prefix compression utility), while comparing a hierarchical constructor only against `Phase I.1`'s 5 fixed handlers conflates open-ended sequence synthesis with hierarchical submodule reuse; *cheaper & matched comparators:* (a) generic AST interpreter vs. compiled `uint16` bytecode (`interpreted_constructor_ablation`), (b) learned flat-program synthesis disabling only `InvokeModule` (`flat_synthesized_constructor_ablation`, separating sequence discovery from hierarchical reuse), (c) `Phase I.1` fixed-family handlers (`fixed_skill_families_i1_baseline`), (d) unpruned Stitch compression keeping `Contact` SCM, controlled $\mathcal{L}_2$ setters, 3-state transport, `max_arity = 5`, `Seq <= 8`, and `bind_program_params` fixed (`no_cf_pruning_stitch_ablation`), and (e) complete-system observational baseline (`l1_observational_system_baseline`); *project hypothesis **[analogy; untested]**:* a single `BoundedCausalConstructor` (`N_bind_max=64, N_vm_max=256, N_inner_max=192`) enables open-ended multi-step synthesis beyond predefined handlers (`vs. fixed_skill_families_i1_baseline`), while hierarchical `InvokeModule` calls specifically target AST/candidate compression, $>16$-step depth, and submodule-scoped transport (`vs. flat_synthesized_constructor_ablation`).
- **Pearl's Causal Hierarchy ($\mathcal{L}_1 \prec \mathcal{L}_2 \prec \mathcal{L}_3$), goal-/continuation-relative trace pruning & classical backward relevance**:
  - **Pearl (2009)**, *Causality* (2nd ed., Chs. 3, 7, 9) **[familiar]**, **Bareinboim, Correa, Ibeling & Icard (2022)**, *On Pearl's Hierarchy and the Foundations of Causal Inference* (ACM Books / [CausalAI R-60](https://causalai.net/r60.pdf)) **[abstract]**, **Buesing et al. (2019)**, *Woulda, Coulda, Shoulda: Counterfactually-Guided Policy Search* (ICLR 2019, [arXiv:1811.06272](https://arxiv.org/abs/1811.06272)) **[abstract]**, **Weiser (1981)**, *Program Slicing* (ICSE 1981 / IEEE TSE) **[familiar]**, **Knoblock (1994)**, *Automatically Generating Abstractions for Planning (ALPINE)* (*AIJ* 68:243–302) **[familiar]**, **Sontakke et al. (2021)**, *Causal Curiosity* (ICML 2021, [arXiv:2010.03110](https://arxiv.org/abs/2010.03110)) **[abstract]**, **Seitzer, Schölkopf & Martius (2021)**, *Causal Influence Detection (CID)* (NeurIPS 2021, [arXiv:2106.03443](https://arxiv.org/abs/2106.03443)) **[abstract]**, & **Richens & Everitt (2024)**, *Robust agents learn causal world models* (ICML 2024, [arXiv:2402.10877](https://arxiv.org/abs/2402.10877)) **[abstract]**: *what they demonstrated:* the Causal Hierarchy Theorem separates observational, interventional, and counterfactual layers and distinguishes exogenous context $\mathbf{U}$ from endogenous structural transitions; CID and Causal Curiosity use contact/controllability and active experiments for parent discovery; and classical program/plan slicing (Weiser; Knoblock) isolates goal-relevant steps in $O(|\tau|)$ via backward precondition/effect dependencies without forward rollouts; *setting difference & scope limits:* (i) observational `fail -> setter -> succeed` prefixes still permit time, repeat-probe count, and unobserved state confounding; (ii) deleting steps in a learned rollout establishes **necessity only relative to the learned deterministic model $\hat{\mathcal{M}}$, the selected `post_goal` $g$, and the retained continuation** ($\widehat{\text{PN}}^{\text{cont}}_{\hat{\mathcal{M}}}$)—neither proving plan-space necessity (an alternative plan may exist) nor guaranteeing global harmlessness for unindexed conjuncts/invariants (requiring full-state `_SimState` evaluation in `WA*` and abstention on stochastic/`is_episodic` scopes); and (iii) on bundled conjunctive source tasks (`C3`), stripping a co-executed bell goal tests **goal-relative subgoal extraction** rather than observational confounding, where $O(|\tau|)$ backward relevance slicing already removes disconnected side-actions; *project hypothesis **[derived, hypothesis]**:* (1) gating applicability tallies on `Contact(u, v)` plus seeded block-randomized, delay- and probe-count-matched $\operatorname{do}(A_{\text{set}}=1)$ vs. $\operatorname{do}(A_{\text{set}}=0)$ confirmation trials (`<= 1` trial/ep, all-outcome overlap $n_{\text{treat}}, n_{\text{ctrl}} \ge 3$, one-sided $\ln\text{BF}_{+0} \ge 2.50$, vs. `no_l2_setter_confirm_ablation`) identifies single-latch setters conditional on randomized ignorability and locomotor non-interference; and (2) deterministic initial-state abduction $P_{\hat{\mathcal{M}}}(Z^{\text{lat}}_0 = z_0 \mid \tau)$ + endogenous $(\hat{f}_Z, \hat{f}_S)$ rollout deletion (at both extraction and per-statement admission) extracts reusable subgoal programs while preserving continuation-required setters (`vs. no_cf_pruning_stitch_ablation`), and is benchmarked directly on quality and deletion-rollout compute against `backward_relevance_slicing_ablation` (which replaces **both** extraction and per-statement admission deletion rollouts with symbolic $O(|\tau|\cdot|\text{Pa}|)$ / $O(L\cdot|\text{Pa}|)$ backward dependency checks while retaining the shared forward Gate-1 sufficiency rollout $\widehat{\text{PS}}_{\hat{\mathcal{M}}} \ge 0.90$, making it deletion-rollout-free rather than wholly rollout-free).
- **Selection Diagrams & three-state empirical transportability across sequential domains**:
  - **Bareinboim & Pearl (2016)**, *Causal inference and the data-fusion problem* (*PNAS* 113(27):7345–7352, [doi:10.1073/pnas.1510507113](https://doi.org/10.1073/pnas.1510507113)) **[abstract]** & **Pearl & Bareinboim (2011)**, *Transportability of Causal and Statistical Relations* (AAAI 2011) **[abstract]**: *what they demonstrated:* Selection Diagrams augment a causal DAG with selection nodes $S \to V$ marking mechanisms whose conditional laws may shift between source $\pi$ and target $\pi^*$, establishing sound/complete transportability **conditional on a prior qualitative selection diagram**; *setting difference & known failure mode:* without a human-supplied selection diagram, absence of observed cross-scope disagreement is `UNKNOWN` rather than established invariance; *project hypothesis **[derived, hypothesis]**:* tracking three epistemic states (`UNKNOWN`, `EMPIRICALLY_INVARIANT` after $\ge 2$ agreeing scopes with online surprise revocation, and `HETEROGENEOUS` $S \to \ell$) across six loci (`prior_p0`, `setter_binding`, `attach_release_mode`, `witness_channel`, `op_precondition_set`, `op_side_effect_law`) with a 3-tier calibration/scope-local-suspension fallback (`1–2` probes $\to$ `<= 8` active interventions $\to$ scope-local suspension, isolated against `no_transport_s_nodes_ablation`) avoids blind negative transfer on unseen shifts such as `C3`'s `S -> SideEffect` sabotage.

2026-12-03: [Phase I.1-v6 Contract — Self-Setter Invariance, Two-Fiber Respawn Separation, Explorer Search Bounding & Swap-Attachment](phase-i1-v6-contract.md)
(pre-freeze review following the `seed 534` smoke audit of [phase-i1-v5-contract.md](phase-i1-v5-contract.md) and
`reports/phase-i1-v5-smoke.json.gz` / `reports/phase-i1-v5-smoke-runtime.json` at commit `56d24de` **[read: local artifacts & code]**;
on `seed 534`, `13/17` bars passed — unlocking `100%` `Stage B6` retention across all four stages (`clutrr: 1.00`, `alchemycraft: 1.00`, `unlock: 1.00`, `boxpush: 1.00`), `B5a DoorKey` (`+0.50` early delta, `1.00` late, `0.206 ms` P50), `B5c PickupLoc` (`0.875` late on both `continual_full` and `cold`, `0.74–1.13 ms` P50), `0` BOCPD splits (`6` consolidated scopes), all `8/8` Tier A `C1`/`C2` bars, real `anti_minton = 1.00×`, `26/26` `PI01` round-trips, and `8/8` `untrained` inference — while 4 clean isolated bugs caused the remaining `4/17` failures; confirmation seeds `741–745` remain strictly locked and untouched; fresh smoke assigned to **`seed 535`**):
- **Invariant entity-class non-aliasing in `V2` `SetterSplit` (`B5b HiddenLock-DoorKey-5x5`)**:
  - **Pearl (2009)** *Causality* **[familiar]** & **Littman, Sutton & Singh (2001)** *PSRs* **[familiar]**: *empirical `seed 534` diagnosis **[read: local receipt, derived]**:* `B5b` solved Episodes 0 and 2 (`+0.50` early delta), then collapsed to `0.00` late (`256–473 ms` P50) because `SetterSplit` compared raw `target_sig` including episode-varying door colors and walls, promoting self-gated `LatentSetter(set_act=4 -> gate_act=4)` (`log_bf = 23.849`) instead of the deadbolt unlatch action (`act 6`); additionally, `_scope_target_probes` capped silent `UNKNOWN`/`REMOTE_MUTATOR` entity probes at `cnt < 3` across episodes, starving `V2` of the `n_pos >= 3` positive flips required to confirm a setter. *Remediation **[derived]**:* derive invariant entity-class signatures (`_sig_class`) in `audit_aliased_mode` by stripping mutable attributes, bound `WitnessAttrMatch` tag attributes, and static attributes that vary across positive targets of `mode` while another class attribute stays constant; when `s_act == la_gated`, require `s_cls is not None`, `s_cls != gated_cls`, non-wall rare abundance (`<= 3`), and `n_interv_flips >= 2`; and allow up to `8` cross-episode probes (once per episode) for silent `UNKNOWN`/`REMOTE_MUTATOR` candidates while no confirmed `V2` spec exists in the scope.
- **Multi-fiber entity-count trial-reset detection & harvest-before-stop ordering (`B5d SymbolicAlchemy`)**:
  - *Empirical `seed 534` diagnosis **[read: local receipt, derived]**:* (i) `continual_full` probed 0-arg `ACT_END_TRIAL` (`stop_trial`) before 1-arg `ACT_DEPOSIT`, leaving `reward_local_acts` empty while `_has_potentially_achieving_mode` accepted `stop_trial` alone (`0.0` reward in `61` total steps across `60` trials); (ii) `extract_observed_delta` checked `len(cont_changes) >= 2` rather than distinct moved entities, so every 2-fiber (`fid=0` 3D coords + `fid=1` 1D scalar) single-stone potion dip triggered `trial_reset = True` and discarded the shift (`axes == 0` on `cold` Episodes 1, 3, 4), while inter-trial respawns inflated `sigma_obs_sq[1]`. *Remediation **[derived]**:* require `bool(reward_local_acts.get(scope_id))` in `_has_potentially_achieving_mode`, probe 1-arg actions before 0-arg `stop_trial` in `explorer` Priority 2 for `maximize_reward` goals, count distinct moved entities `len({e for e, *_ in cont_changes}) >= 2` for `trial_reset`, and skip `_update_noise_est` in non-spatial discrete trial-reset `maximize_reward` scopes.
- **Role-lookup caching, bounded explorer prep-prefix fan-out & swap-`ATTACH_ADD` (`<= 8.0 ms` P50 & `C1_recycled_ids`)**:
  - **Hart, Nilsson & Raphael (1968)** / **Pohl (1970)** *Weighted A\** **[familiar]**: *empirical `seed 534` `cProfile` diagnosis **[read: local receipt, derived]**:* (i) `RoleAligner.get_ego_cyclic_attrs` ran `258,141` `align_role` / `np.linalg.norm` calls inside `WA*`; (ii) `explorer._plan_prep_to_entity` fanned out multiple full `n_max=384` `plan()` calls per step on failures (`256–473 ms` on `B5b`, `94.8 ms` on `C2 simple_mlp`, `23.9 ms` on `B4`); (iii) requiring `cur_coloc == True` in the `V2=False` dead-end check burned `384` expansions when `>= 2` cells from the refuted vault (`15.6 ms` on `C1 no_v2`); and (iv) `WA*` rejected `ATTACH_ADD` while holding a distractor key even in swap-pickup scopes lacking a separate `ATTACH_DEL` operator (`C1_recycled_ids` Ep 13 hit 50-step cap 2 steps short of `8/8`). *Remediation **[derived]**:* version-cache `RoleAligner` role queries per scope (`_attr_roles_ver` / `_rel_roles_ver`, `0 B` serialized), cap explorer prep-prefix `WA*` to `max_expansions=64` with at most `1` failed expansion search (`<= 4` total calls) per step, drop `cur_coloc` from the non-focal `disc_eq` dead-end short-circuit, and allow functional-edge replacement on `ATTACH_ADD` when `rel_max_outdeg <= 1` and no separate `ATTACH_DEL` operator mode exists in the scope.

2026-12-03: [Phase I.1-v5 Contract — Remediation of `seed 533` Smoke HOLD (`13/17` Pass Bars) & Constructor Unification](phase-i1-v5-contract.md)
(pre-freeze review following the `seed 533` smoke audit of [phase-i1-v4-contract.md](phase-i1-v4-contract.md) and
`reports/phase-i1-v4-smoke.json.gz` / `reports/phase-i1-v4-smoke-runtime.json` at commit `13f98b5` **[read: local artifacts & code]**;
on `seed 533`, all `9/9` Tier A checks (`C1` `1.000`, `C1_recycled` `1.000`, `C2` `1.000` on both `views3` and `simple_mlp`), `B1 CLUTRR` (`0.935` vs. `0.890`), `B2 AlchemyCraft` (`1.000`, `B6` `1.000`), `B3 Unlock` (`1.000`, `B6` `1.000`), `B4 BoxPush` (`1.000`), real expansion-based `anti_minton` (`61 / 61 = 1.00×`), full `26/26` `PI01` round-trips, `untrained` inference (`8/8`), and `<= 6.23 ms` P50 across EVERY `continual_full` & `simple_mlp` stage passed while 3 tightly linked root causes blocked the remaining `4/17` bars; confirmation seeds `741–745` remain strictly locked and untouched; fresh smoke assigned to **`seed 534`**):
- **Continual slot-capacity exhaustion, stratified replay retention & goal-invariant physics scope reuse (`B5a`/`B5b`/`B5c`/`B5d`/`B6`)**:
  - **Kirkpatrick et al. (2017)** *EWC* **[familiar]** & **Adams & MacKay (2007)** *BOCPD* **[familiar]**: *empirical `seed 533` diagnosis **[read: local receipt, derived]**:* `MAX_CORE_SLOTS = 96` exhausted across the 8-stage Tier B stream (`20 -> 25 -> 37 -> 49 -> 65 -> 91 -> 96` at `B5c`), capping `B5c` at `5/14` modes (`0.375`), minting `0` slots in `B5d` (`17.0` eval), and causing `is_episodic_scope` (`bool(active_slots)`) to evaluate `False` across all 60 `B5d` trials (running 1,200 AdamW updates with `old_batch` subsampled to 24 and drifting `B4 BoxPush` to `0.50` in `B6`); separately, `detect_scope` split `B3_unlock`, `B5a_doorkey`, and `B5c_pickup_loc` solely on `goal_kinds`/`has_prompts` despite identical MiniGrid transition physics, throwing away learned 4-direction `facing_delta_by_ego` (causing a `1x3`-corridor horizontal deadlock on `B5a`/`B5b`) and triggering a spurious BOCPD split upon first entering the right room. *Remediation **[derived]**:* raise `MAX_CORE_SLOTS` `96 -> 192` (`~2.5 MiB < 5 MiB`), detect `is_episodic_scope` from `maximize_reward` goal kind, stratify `old_batch` (`>= 1` pos/neg per prior operator slot), match scopes by transition interface `(coord_dims, act_ids, act_arities, attr_ids, fiber_ids)`, clone pure focal/attach kinematic slots (`copy_slot_weights`, excluding non-focal doors) onto strict action-superset child scopes (`{0..6} > {0..5}`), suppress false BOCPD splits when no ego-matching established mode exists, and exempt `NavAdjacentAndFace` from negative utility checks on barrier-blocked plans.
- **Top-corner canonical separation (`B5d`), held-item `drop` discovery & `WA*` dead-end short-circuiting (`<= 8 ms` P50 across all 50 tracks)**:
  - **Barlow et al. (1972)** *PAV isotonic regression* **[familiar]** & **Pearl (2009)** **[familiar]**: *empirical `seed 533` diagnosis **[read: local receipt, derived]**:* `_fit_canonical_weights` folded `+15` top-corner stones into linear `w` when `len(non_top) < 3` (`w=[12.1,10.8,8.5], bonus=0`), mispredicting `[1,1,0]` as `+8.1`; `cold/B5c` probed `drop` once empty-handed and never re-probed while holding a distractor; and `_has_potentially_achieving_mode` still returned `True` when `_ep_failed_ops` blocked all `disc_eq` modes (`V2=False` C1 `116.7 ms` P50) or when a capacity-1 hand was full with no learned `drop` mode (`cold/B5c` `47.7 ms` P50). *Remediation **[derived]**:* never fold `all(ta > 0.72)` top-corner samples into linear `w` when any non-top sample exists, use calibrated PAV `predict_aux_reward` (`R^2 >= 0.90`) on unmodified stones, track 0-arg probes conditioned on `bool(held_sig)` to discover `drop` immediately when holding a distractor facing an empty cell, and short-circuit both dead-ends in `_has_potentially_achieving_mode` (`< 0.3 ms`, `0` expansions).
- **Lightweight constructor unification (`V1` AST & `V3` read-only counterfactual replay)**:
  - Unified `concept_inventor.py` snapshot evaluation and `planner.py` `_SimState` evaluation under one shared typed `eval_v1_predicate` AST interpreter over a `PredicateStateAccessor` protocol, factored shared `CoLocate -> Apply` macro execution (`_colocate_and_apply_macro`), and replaced the `_verify_cf_sandbox` stub in `skill_library.py` with genuine read-only `_SimState` counterfactual replay (`planner.verify_cf_trace`, zero permanent state mutation) aligned with each example's origin `scope_id`.

2026-12-03: [Phase I.1-v4 Contract — Remediation of `seed 532` Smoke HOLD (`12/17` Pass Bars)](phase-i1-v4-contract.md)
(pre-freeze review following the `seed 532` smoke audit of [phase-i1-v3-contract.md](phase-i1-v3-contract.md) and
`reports/phase-i1-v3-smoke.json.gz` / `reports/phase-i1-v3-smoke-runtime.json` at commit `91927bf` **[read: local artifacts & code]**;
on `seed 532`, all `9/9` Tier A checks (`C1` `1.000` late, `C1_recycled_ids` `1.000`, `C2` `1.000` late, `10.1×`–`24.8×` speedups, `0.000` `no_v2`), `B1 CLUTRR` (`0.940` `views3` vs. `0.895` `simple_mlp`), `B4 BoxPush` (`1.000`), `B5a DoorKey` (`+0.75` early delta, `1.000` late), `B6` retention on all learned stages (`1.00`–`5.00`), full `26/26` `PI01` round-trips, and `untrained` collapse passed while 5 remaining root causes blocked `5/17` bars; confirmation seeds `741–745` remain strictly locked and untouched; fresh smoke assigned to **`seed 533`**):
- **Monotone isotonic regression for nonlinear 1D reward readouts (`B5d SymbolicAlchemy`)**:
  - **Barlow, Bartholomew, Bremner & Brunk (1972)** *Statistical Inference under Order Restrictions* (Pool-Adjacent-Violators, PAV isotonic regression) **[familiar]**: *what it established:* PAV computes the exact $O(n \log n)$ $L_2$-optimal non-decreasing (or non-increasing) step/piecewise-linear fit over arbitrary monotone nonlinearities without assuming linearity or fixed parametric family; *empirical `seed 532` diagnosis **[read: local receipt, derived]**:* `SymbolicAlchemy`'s scalar auxiliary fiber maps monotonically yet nonlinearly to stone rewards `{-3, -1, +1, +15}`, yielding OLS linear $R^2 \approx 0.58 < 0.80$ so `WA*` skipped positive stones and called `ACT_END_TRIAL` (`99.0` vs. `>= 165.0`); *remediation **[derived]**:* replace OLS linear aux regression in `HyperoctahedralBelief` with monotone PAV isotonic piecewise-linear readout (persisted in `PI01`), enable aux-assisted posterior updates once `_subspace_axes_fitted >= 1` and $R^2 \ge 0.80$, and use `predict_aux_reward` in `WA*` on unpolarized trials.
- **Existential witness typing & 2-conjunct MDL precondition discovery (`V1`, `B2 AlchemyCraft`)**:
  - **Muggleton & De Raedt (1994)** / **Silver et al. (2023)** (ILP existential witness typing over relational predicates) **[search summary, familiar]**: *empirical `seed 532` diagnosis **[read: local receipt, derived]**:* removing `AttachedAttrEq` left `RelationalNeighborhoodPooler.pool(u, v)` blind to held-item identity on non-matching cauldron infusions (`v_type != item_type`), so `g_dyn` could not separate `infuse(cauldron)` by held ingredient (`0.20` late on `views3`); additionally, when a mode failed for two simultaneous reasons (not co-located AND wrong held item), neither single predicate cleared `2.0 nats` alone. *Remediation **[derived]**:* formally declare a 4th domain-agnostic `V1` combinator `ExistsAttachedWithTag(r_attach, attr, val)` (`cost_bits = 3.8 > 3.5` so relational `WitnessAttrMatch` always wins on equal NLL), add exact 2-conjunct MDL checking across distinct predicate kinds (`<= 6` pairs), skip recording capacity-1 hand-full conflicts on pure `ATTACH_ADD` (`gather`/`pickup`) as negative applicability samples, and exclude observable `OP_ROLE_ATTACH_ADD` from `V2` `SetterSplit`.
- **Causal identifiability of `B5b HiddenLock`, scrambler alignment in `minton_audit`, spatial `drop` & `B3 Unlock` achievability**:
  - **Pearl (2009)** **[familiar]** & **Minton (1988)** **[search summary, familiar]**: *empirical `seed 532` diagnosis **[read: local receipt, derived]**:* (i) `minton_audit` used disjoint scrambler seeds (`seed + 777` vs. `seed + 779`), yielding `0` expansions under `freeze=True`; (ii) `mask_hidden_door_lock` (`2 -> 1`) was a deterministic bijection with zero `V2` aliasing (`no_v2` solved `12/12`); (iii) `_has_potentially_achieving_mode` matched focal ego-turns onto non-focal door `disc_eq` on `B3 Unlock`, burning `384` `WA*` expansions/step (`27.4 ms` P50), while unconditioned `_scope_target_probes` and reversible-cycle `turn_left -> turn_right -> toggle(FAIL)` loops locked out key-holding probes; (iv) `B5c PickupLoc` lacked 0-arg spatial `drop` (`v_m is None`) to discard wrong distractors and updated contrastive negative `ego_dir_sum` before `total_terminals >= 2`; (v) global batch-level inverse-frequency replay weighting inflated a single negative on `C2` crate-push by `15–30×` relative to `12` zero-negative turn/walk slots, crushing `simple_mlp` applicability below `0.35`, while outer-boundary bumps poisoned translation-invariant `g_dyn` on empty cells. *Remediation **[derived]**:* align scrambler seed with `episode_offset=100` in `minton_audit`; wrap untouched `BabyAIAdapter` in runner-level `HiddenDeadboltWrapper` with a remote wall-mounted silent deadbolt switch (`type=11`, `act 6`); enforce focal-role and target-value matching in `_has_potentially_achieving_mode`, episode-persistent `_ep_failed_ops`, `held_sig`-conditioned probes, and post-remote-probe `toggle` re-probing; add dedicated 0-arg spatial `drop` (`v_m is None`) and `total_terminals >= 2` grounder guard; switch `consolidate()` to per-slot balanced weighting (`<= 2.5×`), skip poisoning `g_dyn` on outer-grid boundary bumps (`blocked_empty_cells`), guard `V2` `setter` motif activation on non-goal entities, and add `O(1)` `_op_modes_cache` in `substrate.py`.

2026-12-02: [Phase I.1-v3 Contract — Remediation of `seed 531` Smoke HOLD (`8/17` Pass Bars) & Methodological Audit Fixes](phase-i1-v3-contract.md)
(pre-freeze review following the `seed 531` smoke audit of [phase-i1-v2-contract.md](phase-i1-v2-contract.md) and
`reports/phase-i1-v2-smoke.json.gz` / `reports/phase-i1-v2-smoke-runtime.json` at commit `db49470` **[read: local artifacts & code]**;
on `seed 531`, `C2` (`continual_full`: `0.833` early AULC, `1.000` late, `7.4×`/`23.8×` speedup vs. controls), `B1 CLUTRR` (`0.940` `views3` vs. `0.895` `simple_mlp`), `B4 BoxPush` (`1.000` late, `1.000` B6 retention), and `PI01` round-trip passed while 5 core/harness root causes and 4 methodological defects blocked `9/17` bars; confirmation seeds `741–745` remain strictly locked and untouched; fresh smoke assigned to **`seed 532`**):
- **Grammar soundness, witness distinctness & locomotor non-confounding (`V1`/`V2`, Tier A `C1` & `B2 AlchemyCraft`)**:
  - **Konidaris, Kaelbling & Lozano-Pérez (2018)** (*JAIR* 61:215–289) **[search summary]**, **Silver et al. (2023)** ([arXiv:2203.09634](https://arxiv.org/abs/2203.09634)) **[search summary]**, & **Pearl (2009)** *Causality* **[familiar]**: *empirical `seed 531` diagnosis **[read: local receipt, derived]**:* fresh `V1` enumeration lacked the `struct_edge` guard that existed only in the reuse loop, allowing `VaultHeist` key-swap witnesses to overwrite `WitnessAttrMatch` onto `ATTR_KIND` and attach it to `ACT_PICKUP`; `WitnessAttrMatch` evaluation lacked `w != v` (mismatching `planner.py:472`), bricking always-available `drop(v)` on `AlchemyCraft`; an undeclared 4th combinator (`AttachedAttrEq`) pre-empted `ComposeRel(r_loc, r_loc^T)` co-location on `infuse`; and `DiagnosticTestSplit` did not exclude pure locomotor roles (`EGO_TURN`, `TRANS_SINGLE`), hallucinating `LatentPSR(EGO_TURN -> TRANS_SINGLE)` from wall-bump-turn-move sequences. *Remediation **[derived]**:* restrict `V1` strictly to the 3 declared §2.3 combinators (`ComposeRel`, `WitnessAttrMatch`, `NegatedRoleNeighbor`), enforce `w != u and w != v` in `WitnessAttrMatch`, block `WitnessAttrMatch` and `NegatedRoleNeighbor` on `struct_edge` modes across both reuse and fresh loops, trigger `V1` on per-group impure BCE (`eff_bce`) accounting for known consumed operands (`req_held_sigs`), propagate same-action sibling `ComposeRel`/`WitnessAttrMatch` preconditions, and exclude pure focal locomotion and locomotor repair/diagnostic roles from `DiagnosticTestSplit`.
- **Shared attribute channels, dual `edge_add + pres_del` semantics & barrier optimism (`B3 Unlock`, `B5a/b DoorKey`, `B5c PickupLoc`)**:
  - **Brafman & Tennenholtz (2002)** *R-max* **[abstract]**: *empirical `seed 531` diagnosis **[read: local receipt, derived]**:* `BabyAIAdapter` shares `raw_attr=2` between focal `agent_dir` and non-focal `door_state`, so the first door toggle incremented `nf_mut[2]` and erased `EGO_CYCLIC`, blinding `resolve_front_entity` and spiking `B3` to `16.07 ms` P50; simultaneous `edge_add + pres_del` pickup forced `pres_change = 0`, leaving carried keys blocking their cell in `WA*` and failing `grounder` `pres_del` checks on `PickupLoc`; and stepping onto a newly-unlocked door without prior passability experience was rejected by `Views3`. *Remediation **[derived]**:* decouple focal-mutated `EGO_CYCLIC` from non-focal-mutated `MUTABLE_STATE` on shared channels, record and simulate `pres_change` and base-edge updates independently, exempt explicit `edge_present` goal targets from pickup type-narrowing, and apply unrefuted-entry optimism (`v_score = None`) to newly-cleared cut-set barriers in `WA*`.
- **Empty `focal_entities=()` symmetry, non-negative constrained hyperoctahedral regression & missing cube edges (`B5d SymbolicAlchemy`)**:
  - **Lawson & Hanson (1974)** *Solving Least Squares Problems* (non-negative constrained least squares) **[familiar]** & **Hoerl & Kennard (1970)** ridge regression **[familiar]**: *empirical `seed 531` diagnosis **[read: local receipt, derived]**:* falling back to `entities[0]` when `focal_entities=()` broke symmetry between Stone `0` (`args[0] == focal`) and Stones `1, 2`; unconstrained 5-parameter ridge regression on 3–4 early deposits overfit `persistent_bonus = -11.28`, making `WA*` avoid the `+15` top corner; and continuous 45° rotations + missing cube edges collided `int`-rounded vertices and blocked detours. *Remediation **[derived]**:* treat empty `focal_entities=()` binary/unary actions symmetrically via `(args[0], args[1])` / `(args[0], None)`, fit `HyperoctahedralBelief` via two-stage non-negative canonical regression (`w >= 0`, `bonus >= 0`) gated on fitted orthogonal subspace (`_subspace_axes_fitted >= 2`), snap single-face centered-cube bounds, track episodic blocked modifier vertices for missing-edge detours, and add a general $R^2$-gated (`>= 0.80`) 1D auxiliary scalar fiber linear readout.
- **Methodological & evaluation harness integrity (`B6 CLUTRR`, amortization, `D_perp`, Minton audit, `V3=False` ablation, full `PI01`)**:
  - **Minton (1988)** **[search summary, familiar]** & local [computation-reporting.md](computation-reporting.md) **[read]**: reused `B1`'s `ClutrrGraphAdapter` in `B6` (eliminating test-only relation-ID scrambling); removed double-counted `sleep_inv_s` from `_amortized_costs` (disclosing `source_online_wall_s + sleep_invention_wall_s == source_curriculum_wall_s`); upgraded `CyclicPaintWorld` (`D_perp`) with `min_steps` so `C1_incompat` (`300` steps) and `C2_incompat` (`160` steps) match/exceed `continual_full` source steps; replaced the mocked `minton_audit` with exact `WA*` node-expansion measurement (skills ON vs. OFF on held-out unrelated multi-step episodes); strictly gated `_expand_gate1_skills` on `self.skills.enabled` with no un-admitted `dummy_sk=None` rollouts and a bounded `192`-expansion inner rollout cap (cutting C1/C2 tail latency spikes); and expanded `PI01` pass-bar assertions across all `26` Tier A + Tier B runs.

2026-12-02: [Phase I.1-v2 Contract — Remediation of `seed 530` Smoke HOLD (`6/17` Pass Bars)](phase-i1-v2-contract.md)
(pre-freeze review following the `seed 530` smoke audit of [phase-i1-contract.md](phase-i1-contract.md) and
`reports/phase-i1-smoke.json.gz` / `reports/phase-i1-smoke-runtime.json` at commit `f1f6888` **[read: local artifacts & code]**;
on `seed 530`, `C2` (`continual_full`: `0.667` early AULC, `1.000` late vs. `0.167/0.250` controls), `C1` on `simple_mlp` (`0.833` early, `0.750` late, `13/16` solved vs. `0.000` controls), `B1 CLUTRR` (`0.950` `views3` vs. `0.890` `simple_mlp`), and `B4 BoxPush` (`1.000` late) passed while five specific mechanisms caused the `11/17` misses; confirmation seeds `741–745` remain strictly locked and untouched; fresh smoke assigned to **`seed 531`**):
- **Interventional causal identifiability vs. observational temporal confounding (`V2` `SetterSplit`)**:
  - **Pearl (2009)**, *Causality: Models, Reasoning, and Inference* (2nd ed., Cambridge University Press) **[familiar]**: *what it established:* observational temporal precedence $P(Y \mid X)$ is confounded by common causes and navigation prerequisites—e.g. turning to face an object always precedes picking it up—whereas causal effect requires interventional contrast $P(Y \mid \operatorname{do}(X))$ holding target context fixed; *setting difference:* Pearl formalizes structural causal models over static DAGs, whereas `Phase I.1` infers hidden binary state-setters online inside episodic trajectories; *empirical `seed 530` diagnosis **[read: local receipt, derived]**:* on `C1` `cold_start_full`, `SetterSplit` hallucinated `LatentSetter(EGO_TURN -> ATTACH_ADD)` from observational turn-before-pickup co-occurrence; *remediation **[derived, hypothesis]**:* restrict entity-targeted setter attempts to matching target signatures, require within-episode interventional `fail -> do(setter) -> succeed` flip evidence (`n_interv_flips >= 2`) before promoting `SetterSplit` on `ATTACH_ADD`, and exclude pure locomotor roles (`EGO_TURN`, `TRANS_SINGLE`) unless interventional flips hold at a distinct non-gated setter entity.
- **Atomic Gate-1 skill utility accounting (`V3`) & `C2` Episode-1 PSR motif activation**:
  - **Minton (1988)**, *Utility Problem* **[search summary, familiar]** & local [phase-d-boundary-checkpoint.md](phase-d-boundary-checkpoint.md) **[read]**: *empirical `seed 530` diagnosis **[read: local receipt, derived]**:* on `C1` (`continual_full`), `NavAdjacentAndFace` had `71` saved expansions across `56` checks (`cum_net = +15 > 0`), yet non-atomic `record_skill_check` ran before `record_skill_saved` and incremented `_consec_neg_checks` on short primitive paths, falsely suspending `NavAdjacentAndFace` mid-curriculum so `views3` failed to reach the vault door with the key (`0.00` vs. `simple_mlp` `0.75`); on `C2`, transferred `DiagnosticTestSplit` did not trigger immediately on a zero-reward PSR ping in Episode 1 (`steps_to_first_solve` missed `>= 2.0×`). Updating check/save accounting atomically per `plan()` call (exempting used skills and `< 3`-step plans, and forbidding suspension while `saved_expansions > eval_checks`) plus immediate diagnostic-ping motif activation resolves both failures on Dev `C1`/`C2` (`15.1×` `C2` speedup, `1.00` late `C1`).
- **Domain-ID-free scope non-collision, aliasing child-scope inheritance & cross-stage retention (`Stage B6`)**:
  - **Adams & MacKay (2007)** *BOCPD* **[familiar]** & **Kirkpatrick et al. (2017)** *EWC* **[familiar]**: *empirical `seed 530` diagnosis **[read: local receipt, derived]**:* `detect_scope` merged `B5a/b` (`DoorKey-5x5`, `acts={0..5}, attrs={0,1,2}`) into `B4` (`BoxPush`, `acts={0..4}, attrs={0,1}`) because both had 2D `coord_fibers` and partial action overlap, corrupting both `DoorKey` (`0.00`) and `B6` `BoxPush` (`1.00 -> 0.00`); `EGO_CYCLIC` detection required `nf_seen == 0` instead of `nf_mut == 0` (breaking MiniGrid worlds where raw attr `0` is shared by focal `dir` and non-focal `obj_type`); `consolidate_relational` returned `n_comp_rules` rather than `n_rules`, and `.mean()` EWC on `131,072` `B` entries produced `~1e-5` regularization under AdamW weight decay without anchoring `sensory` weights or replaying relational triples (`CLUTRR` `0.95 -> 0.13`). Requiring exact action-set, arity-map, and spatial attribute-channel agreement for scope reuse, adding aliasing child-scope splitting with inherited `RoleSignature`s + kinematics, protecting non-replayed slot rows from weight decay, scaling EWC on `B` + `sensory`, and retaining a bounded RAM-only relational anchor buffer (`<= 32` paths, `0 B` on `PI01` disk) restores `>= 0.90` cross-stage retention.
- **Graph-world two-part epistemic prefix, attachment-type `V1` combinator, barrier-blocked `cont_target` & CPU latency (`<= 8.0 ms` P50)**:
  - *Empirical `seed 530` diagnosis **[read: local receipt, derived]**:* `_plan_prep_to_entity` returned `None` whenever `not slot.coord_fibers` (`AlchemyCraft` `0.00`), `_recompute_rel_roles` misclassified many-to-one containment (`max_in >= 2`) as degree-1 attachment, `ConceptInventor.audit_mode` leaked unattached `self.specs` into `base_groups` and lacked a depth-2 `AttachedAttrEq` (`exists w: r_attach(u, w) & attr(w) == c`) combinator for non-matching reagent types, `WA*` never expanded barrier-clearing subgoals on `cont_target` goals (burning `384` expansions per step at `68 ms` P50) and used `root` instead of simulated `disc_ov` for opened doors, and `pickup` (`pres_change < 0`) lacked object-type signature gating. Adding graph `edge_present` 2-part prefixes via `UnifiedBeliefPlanner`, `AttachedAttrEq` `V1` invention + learned discrete-chain `disc_eq` heuristic, `< 0.05 ms` grid reachability/cut-set barrier subgoals + substrate-versioned score caching + batched pre-warm resolves all five issues within `<= 8.0 ms/step` P50.
- **Multi-trial `maximize_reward` (`SymbolicAlchemy`) & `100%` exact `PI01` round-trip SHA**:
  - *Empirical `seed 530` diagnosis **[read: local receipt, derived]**:* inter-trial entity-ID reuse missed `trial_reset` detection (`len(del_ents) == 0`), which both corrupted `SlotKalmanFilter.sigma_obs_sq` up to `0.33` (`3.6 * sqrt(0.33) = 2.07 > 2.0`, silently swallowing all potion shifts as sensor noise!) and misclassified `STOP_TRIAL`/`DEPOSIT` as episodic translations; boundary-clipped potion dips had `w_change == 1.0` (from potion consumption `alive_del`) and marked unshifted potions as probed; `WA*`'s `is_max_rew` heuristic gave `STOP_TRIAL` higher `f` than non-improving dip cycles; and `import_persistent_state` failed to restore all `PhaseICoreConfig` flags and canonicalized episodic slots (`roundtrip_sha_exact == False`). Guarding `_update_noise_est` against global respawn jumps (`vals[0] > 0.25`), fixing `trial_reset` and 0-arg `stop_trial` detection, verifying `ep_n_pos >= 1` before retiring episodic modifier probes (picking maximally distant vertices), pruning non-improving shifts under confident `HyperoctahedralBelief` with tight modifier-budgeted heuristics, and persisting/canonicalizing all config flags and episodic slots resolves both `DevRotatedCube` (`eval > 120`, `<= 8 ms` P50) and `100%` exact `PI01` round-trip SHA across every arm.

2026-12-02: [Phase I.1 Design — Vocabulary Expansion & Sequential Competence Acquisition (`src/phase_i_core/`)](phase-i1-design.md) & [Phase H-Op Boundary Closure (`seeds 523–527`)](phase-h-op-boundary-checkpoint.md)
(post-smoke closure of [phase-h-op-v5-contract.md](phase-h-op-v5-contract.md) on `seed 527` at commit `866e337` **[read: local artifacts & code]**, leaving confirmation seeds `736–740` unburned; pre-contract literature review for `Phase I.1` conducted 2026-12-02 via `"DreamCoder" Ellis Wong Nye Sablé-Meyer Cary Morales Hewitt Solar-Lezama Tenenbaum wake-sleep compression arXiv 2006.08381`, `"On the Measure of Intelligence" Francois Chollet 1911.01547 skill-acquisition efficiency priors experience`, `"Predictive Representations of State" Littman Sutton Singh 2001 AND McCallum "U-Tree" hidden state splitting reinforcement learning`, `"From Skills to Symbols" Konidaris Kaelbling Lozano-Perez 2018 JAIR AND "Predicate Invention for Bilevel Planning" Silver Chitnis Tenenbaum 2023`, and `"Between MDPs and semi-MDPs" Sutton Precup Singh 1999 options AND Minton 1988 "Quantitative results concerning the utility of explanation-based learning"`):
- **Post-run empirical outcome of `Phase H-Op-v5` (`seed 527`, `reports/phase-h-op-v5-smoke.json.gz`)** **[read: local receipt, derived]**:
  - Clean `DoorKey-5x5` (`0.00 -> 1.00` late, `0.000` surprise, `3.95 ms` P50), `BoxPush` (`1.00` late, `4.93 ms` P50), `Unlock` (`1.00`), `AlchemyCraft` (`1.00`), `GoToObj/GoToLocal` (`1.00/1.00`), `SymbolicAlchemy` (`184.75`, `62.9%` oracle, `inverse_pairs = 3`), `CLUTRR` (`0.980`), and 12/12 P50 latencies (`0.33–6.56 ms <= 8.0 ms`) passed, while `PickupLoc` (`trained_core_full`) regressed `0.75 -> 0.00` (`Unlock` surprise `0.128`), halting before `736–740`.
  - Crucially, `simple_learned_transition_baseline` (`SimpleMLPTransitionCore`, `0.39 MiB`) confirmed both predictions: where designer `z_ctx[0..47]`, `HyperoctahedralBelief`, and task-family sub-planners supplied reasoning structure, `SimpleMLP` nearly tied `Views3` (`AlchemyCraft 1.00`, `GoToObj 1.00`, `GoToLocal 0.875`, `SymbolicAlchemy 179.0 vs. 184.75`, `PickupLoc 0.625`); where multi-hop relational composition and conjunctive `(u, v)` preconditions were required, `Views3` won clearly (`CLUTRR 0.980 vs. 0.830`, `k=5: 0.98 vs. 0.72`, `k=6: 1.00 vs. 0.80`; `DoorKey 1.00 vs. 0.50`; `BoxPush 1.00 vs. 0.50`; `Unlock 1.00 vs. 0.75`). `Phase H-Op` is frozen at `866e337` (`2,135.52 s` cumulative `v1–v5` wall, `9,427.48 s` worker CPU) rather than continuing single-domain planner patching.
- **Sequential competence-acquisition protocol**:
  - **Chollet (2019)**, *On the Measure of Intelligence* ([arXiv:1911.01547](https://arxiv.org/abs/1911.01547)) **[search summary, familiar]** & local [abstraction-learning-principles.md](abstraction-learning-principles.md#L126-L146) **[read]**: *what it demonstrated/argued:* static task competence can be bought via designer priors or data, whereas general intelligence is skill-acquisition efficiency over a scope of novel tasks relative to disclosed priors, prior experience, and generalization difficulty; *setting difference:* Chollet evaluates static few-shot grid transduction (ARC), whereas `Phase I.1` evaluates interactive sequential continual learning across distinct domains $D_1 \to \dots \to D_{\text{target}}$ with scrambled symbol namespaces and masked state variables; *project implication **[derived, hypothesis]**:* testing genuine abstraction reuse requires one unchanged persistent agent (no domain-boundary core resets, zero hardcoded `z_ctx`, single planner) compared against `continual_weights_only_no_vocab`, `incompatible_curriculum_control` (ruling out block-diagonal subspace partitioning $S = \operatorname{diag}(S_A, S_B)$ and generic warm-starting), and `cold_start_full`, reporting both marginal target AULC and curriculum-amortized compute.
- **Wake–sleep library invention & utility-gated options (`Mechanism V3`)**:
  - **Ellis et al. (2021)**, *DreamCoder* ([arXiv:2006.08381](https://arxiv.org/abs/2006.08381)) **[search summary, familiar]**, **Sutton, Precup & Singh (1999)**, *Between MDPs and Semi-MDPs (Options)* (*AIJ* 112:181–211) **[search summary, familiar]**, & **Minton (1988)**, *Utility Problem* (AAAI-88) **[search summary, familiar]**: *what they demonstrated:* DreamCoder alternates wake search (neural-guided program search) with sleep refactoring (MDL library compression) and sleep dreaming/replay to expand its DSL and accelerate later tasks; Options formalize temporally extended actions $(I, \pi, \beta)$; Minton showed unpruned learned macros degrade search when branching overhead exceeds depth savings; *setting difference:* DreamCoder synthesizes deterministic functional programs offline over fixed primitives, whereas `Phase I.1` compiles online sensorimotor/relational operator chains under noisy/partial observations and disjoint Alien IDs; *cheaper alternative:* frequency-only action bigrams (`Phase H-Op` telemetry macros); *project hypothesis:* combining DreamCoder-style sleep compression with [phase-d-boundary-checkpoint.md](phase-d-boundary-checkpoint.md)'s confirmed **Gate-1 compiler** **[read]** (goal-signature indexing, `"cf"`-sandbox verification, $\text{NetUtil} = \text{SavedExpansions} - \text{Checks} > 0$, `max_skills = 16`, habit-suspension eviction) lifted over Yoneda operator roles accelerates unseen multi-step target domains (`BoxPush` / `DoorKey` / `VaultHeist`) without Minton blowup (`<= 1.10x` on unrelated tasks).
- **Predicate invention for planning (`Mechanism V1`)**:
  - **Konidaris, Kaelbling & Lozano-Pérez (2018)**, *From Skills to Symbols* (*JAIR* 61:215–289) **[search summary]** & **Silver et al. (2023)**, *Predicate Invention for Bilevel Planning* (AAAI 2023, [arXiv:2203.09634](https://arxiv.org/abs/2203.09634)) **[search summary]**: *what they demonstrated:* symbols representing option initiation preconditions and effects are necessary and sufficient for sound abstract planning, and searching a compact grammar under a planning-oriented surrogate MDL objective invents missing relational predicates (such as `Clear` or attribute-matching) without human predicate engineering; *setting difference:* Silver et al. learn offline from expert demonstrations in known object schemas, whereas `Phase I.1` invents predicates online from exploratory failures (`BCE > 0.35` precondition inseparability) and lifts them over empirical Yoneda role types so they bind zero-shot in scrambled-ID target domains; *known failure mode & cheaper alternative:* grammar blowup over irrelevant relations vs. L1-regularized 1-hop bag-of-features classifier (controlled by depth-2 typed combinators `ComposeRel`, `WitnessAttrMatch`, `NegatedRoleNeighbor`, $\Delta\text{MDL} \ge 2.5\text{ nats}$, cap `<= 24`).
- **Hidden state-variable / causal-mode invention (`Mechanism V2`)**:
  - **Littman, Sutton & Singh (2001)**, *Predictive Representations of State (PSRs)* (NeurIPS 2001) **[search summary, familiar]** & **McCallum (1996)**, *U-Tree* (ICML 1996) **[search summary, familiar]**: *what they demonstrated:* hidden state under perceptual aliasing can be represented without hand-authored POMDP state spaces either via action-observation *core tests* (PSRs) or by statistically splitting aliased state-histories when outcome/value distributions diverge (U-Tree); *setting difference & failure mode:* raw suffix trees split spuriously on observation noise ($\sigma > 0$) and do not transfer across domains; *cheaper alternative:* fixed $k$-step action-observation history concatenation (`history_k_baseline`, included as an explicit comparator); *project hypothesis:* triggering latent-slot minting **only** when bimodal discrete/jump outcomes persist *after* `V1` spatial/relational predicate search fails ($\max_P \Delta\text{MDL}(P) < 1.0\text{ nat}$, Beta-Binomial log-Bayes-factor $> 3.0$), and binding each minted latent variable $z^{\text{lat}}_k \in [0, 1]$ to a verified **causal setter operator** or **1-step diagnostic core test**, allows a single belief-space planner to solve masked-state domains (`VaultHeistWorld`, `MagneticCratePushWorld`, `HiddenLock-DoorKey`) and transfer the latent-enabler motif across sequential domains.

2026-12-02: [Phase H-Op-v5 Contract — Single-Domain Trained-Operator Close-Out & Matched MLP Baseline](phase-h-op-v5-contract.md)
(pre-freeze review following the `seed 526` HOLD audit of [phase-h-op-v4-contract.md](phase-h-op-v4-contract.md) and
`reports/phase-h-op-v4-smoke.json.gz` / `reports/phase-h-op-v4-smoke-runtime.json` at commit `2f3af3d` **[read: local artifacts & code]**;
v4 passed `CLUTRR` (`0.965`), `SymbolicAlchemy` (`186.50`, `67.1%` oracle), `AlchemyCraft` (`1.00`), `Unlock` (`1.00`), `BoxPush` (`0.75` clean / `1.00` noisy), `GoToObj` (`1.00`), `GoToLocal` (`0.875`), `PickupLoc` (`0.75`), and Noisy `DoorKey-5x5` (`1.00` late); confirmation seeds `736–740` remain strictly reserved pending `seed 527` smoke pass; literature searches conducted 2026-12-02 via `"A Three-Way Model for Collective Learning on Multi-Relational Data" Nickel Tresp Kriegel 2011 RESCAL ICML`, `"Embedding Entities and Relations for Learning and Inference in Knowledge Bases" Yang Yih He Gao Deng 2015 DistMult ICLR`, `"Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models" Chua Calandra McAllister Levine 2018 NeurIPS`, and `"Knowledge Vault: A Web-Scale Approach to Probabilistic Knowledge Fusion" Dong Gabrilovich 2014 ER-MLP KDD`):
- **Planner–verifier optimism mismatch (`seed 526` Clean `MiniGrid-DoorKey-5x5` `0.00` solve / `0.154` late surprise)** **[read: local code & smoke receipt; derived]**:
  - *What happened:* On Clean `DoorKey-5x5`, the agent learned every operator, unlocked the door, and `_wavefront_coord_grid` returned the exact 5-step path onto the goal tile. Steps `0..3` (including stepping onto the open door) passed `verify_plan_neural_rollout` with `p_hat >= 0.9998`, but the final step onto the never-before-visited Goal tile (`sig not in blocked_move_sigs` and `sig not in passable_move_sigs`) scored `p_hat = 0.022 < 0.35` because `move` accumulated negative updates whenever `front_ent != None` (`z_ctx[5] = 1.0`, walls/closed doors), causing `587` rollout rejections and door re-toggling.
  - *Established principle & design fix:* Optimism in the face of uncertainty (**Brafman & Tennenholtz 2002** *R-max* **[abstract]**) and model-based planning consistency (**Sutton 1990** *Dyna* **[abstract, familiar]**) require the search graph and plan verifier to share the same optimistic prior on unrefuted goal states. Evaluating a 0-arg translation step onto an unrefuted entity at a `cont_target` goal coordinate under the unblocked/empty-front context inside `verify_plan_neural_rollout` aligns verifier optimism with `_wavefront_coord_grid` without bypassing `Views3` (free-space translation modes are still scored through `Views3`, so `untrained_random_weights_core` still fails near chance).
- **Episodic meta-relation telemetry & CPU memory-bandwidth contention** **[read: local code & runtime receipt; derived]**:
  - *Episodic `inverse_pairs` overwrite:* On `SymbolicAlchemy` (`seed 526`), per-episode verified antipodal pairs reached `[3, 2, 2, 3, 2, 1]`, but end-of-run `meta_counts["inverse_pairs"]` reported `0` because `episode_reset()` clears episodic `theta_mean` and final `discover_all()` overwrites `self.inverse_pairs`. Preserving peak verified `inverse_pairs` across resets while keeping active per-episode `HyperoctahedralBelief` pairings strictly isolated fixes telemetry without cross-episode leakage.
  - *Memory-bandwidth & worker contention:* Running `--workers 6` on 6 physical cores caused shared-L3/OpenBLAS contention (`Clean DoorKey` `3.36 ms` at `--workers 1` vs `11.76 ms` at `--workers 6`), compounded by `vd["M_T"][sids]` allocating and copying `N * 64 KB` per `predict_modes_batch` call and redundant rollout/pre-image evaluations in `Unlock` / `BoxPush`. Grouping `predict_modes_batch` by unique `slot_id` (zero-copy `(m, D) @ (D, K*D)` BLAS SGEMM per unique slot), caching rollout steps in pre-image verification, and capping default workers (`--workers 3` + uncontended single-thread latency measurement) removes both algorithmic waste and physical-core oversubscription.
- **Matched MLP transition/relation baseline vs. bilinear shared-basis operators (`simple_learned_transition_baseline` vs. `DynamicViews3Core`)**:
  - **Chua, Calandra, McAllister & Levine (2018)**, *PETS* (NeurIPS 2018, [arXiv:1805.12114](https://arxiv.org/abs/1805.12114)) **[search summary]** & **Sutton (1990)** *Dyna* **[abstract, familiar]**: demonstrated that standard feedforward MLP dynamics models paired with uncertainty-aware planning achieve strong sample efficiency on interactive control tasks; *setting difference:* PETS uses ensembles of probabilistic continuous-state MLPs with MPC, whereas our `simple_learned_transition_baseline` (`core_type="simple_mlp"`) replaces only `DynamicViews3Core`'s 3-view bilinear operator bank with a matched-width 2-layer MLP (`d=64`) while holding the perceptual filter, `DeltaHead`/`SnapHead`/`DAVI`, `TwoPartEpistemicExplorer`, `MetaRelationEngine`, and `TrainedOperatorPlanner` strictly identical.
  - **Dong et al. (2014)**, *Knowledge Vault (ER-MLP)* (KDD 2014, [doi:10.1145/2623330.2623623](https://doi.org/10.1145/2623330.2623623)) **[search summary]**: introduced `ER-MLP`, a 2-layer MLP scoring concatenated `(e_u, e_v, r)` embeddings for link prediction without bilinear relation matrices; *known failure mode:* lacks native algebraic composition (`M_{r1} M_{r2}`) and converse transpose (`M_r^T`).
  - **Nickel, Tresp & Kriegel (2011)**, *RESCAL* (ICML 2011) **[search summary]** & **Yang et al. (2015)**, *DistMult* (ICLR 2015, [arXiv:1412.6575](https://arxiv.org/abs/1412.6575)) **[search summary]**: demonstrated that bilinear relation matrices `e_u^T M_r e_v` support collective multi-relational learning and express logical composition as matrix multiplication; *project hypothesis:* paired with the identical planner and explorer, `simple_learned_transition_baseline` should already be competitive on single-step interactive grid/prompt tasks (showing how much competence comes from the operator-native planner + perceptual filter + exploration vs. the bilinear core), whereas `DynamicViews3Core`'s shared bilinear `{B_h}` basis and `(cf, cb)` algebraic transpose should strongly outperform `simple_mlp` on compositional multi-hop relational generalization (`CLUTRR` $k=3..6$). *What this study adds:* an isomorphic internal model ablation isolating `Views3` bilinear structure from planner/explorer scaffolding at matched training budget (`< 5 MiB`).

2026-12-02: [Phase H-Op-v4 Contract — Remediation of Phase H-Op-v3 Smoke HOLD (`seed 525`)](phase-h-op-v4-contract.md)
(pre-freeze review following the `seed 525` HOLD audit of [phase-h-op-v3-contract.md](phase-h-op-v3-contract.md) and
`reports/phase-h-op-v3-smoke.json.gz` **[read: local artifacts & code]**; 8/9 primary competence tracks and 3/3 noisy tracks passed on `seed 525`; confirmation seeds `736–740` remain unused; fresh smoke assigned to **`seed 526`**):
- **Root-cause diagnosis of the two remaining Phase H-Op-v3 blockers (`seed 525`)** **[read: local code & smoke receipt]**:
  1. *Cross-modifier mutual-exclusion poisoning, stale cross-episode `DeltaHead` aliasing & missing early-trial consolidation (`SymbolicAlchemy` `103.25` / `38.4%` oracle vs. `>= 165.0` bar):* In `observe_transition`, all 6 parameterized potion slots shared `canon_act`, so a positive dip into Potion A sent negative updates (`ep_neg += 1`) to disjoint `token_sig` slots B–F, crushing their `Views3` applicability below `0.35` by Trial 2; `episode_reset()` re-seeded episodic `kcode[sid]` to the same fixed seed across episodes while leaving `DeltaHead` weights fitted to Episode $e-1$'s rotation (and concatenating stone-vertex `eu` caused 1-shot overfitting to starting corners); and `is_trial_reset` suppressed consolidation until Trial 9 ended. Guarding the positive mutual-exclusion loop on `other_sl.token_sig != sl.token_sig`, re-seeding episodic `kcode` per episode (and `DeltaHead` cleanly in pure episodic-rotation worlds), zeroing `eu` for episodic translation slots (translation-invariant `DeltaHead(op_code, 0)`), and triggering consolidation inside `observe()` on early `trial_reset` / completed episodic probes resolves `RotatedCubeStopWorld` (`6` modifiers, `eval > 95`, `DeltaHead` err `<= 0.40`, `max_ep_neg <= 4`).
  2. *3-attribute static wall regression explosion, asymmetric `(cf, cb)` action-mode corruption & single-thread CPU latency (`MiniGrid-DoorKey-5x5` `114.1 ms` P50 / `197,520` inf calls / `0.061` surprise; `Unlock` `22.6 ms`, `BoxPush` `13.6 ms`):* `_plan_clear_barrier_and_reach` launched recursive pre-image planning over every 3-attribute static wall tile in the cut-set (`12+` static walls); `_apply_inverse_coupling` / consolidation `(cf, cb)` transpose regularization swapped operands on asymmetric `(focal, context)` action modes instead of binary `relation` slots only; `_plan_preimage_recursive` ran counterfactual tool wavefronts on capacity-1 `edge_present` goals; and zero-surprise late episode-end consolidations drifted learned `Views3` boundaries. Deduplicating cut-set barriers by signature and batch-screening `(b_ent, non_focal_disc_op)` through `Views3` (`p >= 0.25`) before recursion, restricting `(cf, cb)` transpose coupling strictly to `kind == "relation"` slots, enforcing exact `(L4)` `cap <= 1` pruning on `edge_present` tool search, skipping redundant zero-surprise consolidations after `consolidations >= 2`, soft inverse-sqrt per-operator `DeltaHead` balancing, exact per-rollout cache in `verify_plan_neural_rollout`, batched `decode_snap_vals_batch`, cached `_push_ops_cache`, and squared-distance `_find_entity_at_delta` cut `UniformWall DoorKey` inference by `> 10x` and bring all `20/20` Dev-v1/v2/v3/v4 tests cleanly within `<= 8.0 ms/step` P50 and `<= 0.05` late surprise.

2026-12-02: [Phase H-Op-v3 Contract — Remediation of Phase H-Op-v2 Smoke HOLD (`seed 524`)](phase-h-op-v3-contract.md)
(pre-freeze review following the `seed 524` HOLD audit of [phase-h-op-v2-contract.md](phase-h-op-v2-contract.md) and
`reports/phase-h-op-v2-smoke.json.gz` **[read: local artifacts & code]**; confirmation seeds `736–740` remain unused;
fresh smoke assigned to **`seed 525`**):
- **Root-cause diagnosis of the four remaining Phase H-Op-v2 failure modes (`seed 524`)** **[read: local code & smoke receipt]**:
  1. *Multi-trial continuous-episode boundaries, `probe_risk_budget` deadlock & permutation-symmetric $B_m$ confidence:* In `SymbolicAlchemy`, a single `-1.0` initial harvest drove `_estimated_probe_risk(DEPOSIT) = 1.0 > 0.35`, permanently banning `DEPOSIT` before `HyperoctahedralBelief` reached `persistent_obs_count >= 2` (`0.00` eval reward); inter-trial respawns (`done=False` across trials) corrupted `stop_canon_acts` and trained spurious modes; `select_unprobed_episodic_modifier`'s early return bypassed `Views3` on `untrained` (`inf=0`); and `max(probs) >= 0.45` locked out `persistent_bonus` refinement on permutation-symmetric cubes (`max(probs) <= 1/3! = 1/6`). Exempting `maximize_reward` from `probe_risk_budget`, detecting multi-entity inter-trial resets cleanly, using permutation-invariant top-corner polarity-class confidence, deduplicating 2-arg cold-start queries, and routing cold-start through `Views3` resolves all four issues.
  2. *Pose-aware compound push planning & probing (oriented grids):* `_plan_push_cont_target` only decoded push/move operators at initial facing `z_u_f` and ignored `turn_actions`; `substrate.py` marked co-pushed entities as `passable_move_sigs`; `explorer.py` stopped probing after the first push direction; and 1-entity free-move modes outranked low-count `trans_multi` push modes during rollout verification (`BoxPush` `0.000`). Compiling cached orientation-aware kinematics `_compile_grid_kinematics`, searching over `(o_pos, f_pos, f_dir)` with multi-goal pose BFS, restricting `passable_move_sigs` strictly to 1-entity translations (`len(translation_roles) <= 1`), confirming multi-direction push slots to `n_pos >= 2`, and disambiguating `trans_multi` vs. free-move modes resolves oriented pushing under both clean and `sigma=0.15` noise.
  3. *Cell occlusion vs. argument consumption (`MiniGrid-DoorKey-5x5` `0.000`, `late_surprise = 0.263`):* Stepping onto an open door in a 1-cell-wide room occluded the door entity (`alive_del`), causing `_infer_effect_descriptor` to set `consumes_arg = True`, which triggered the noop skip in `observe_transition` (never recording `blocked_move_sigs` or negative `Views3` updates) and penalized `_delta_log_likelihood` by `-3.0` on every step over the door. Distinguishing 0-arg spatial coordinate translations from parameterized modifier consumption (`token_sig is not None`), filtering sub-grid Gaussian jitter `< 0.60`, and gating `nav_to`'s `require_facing=False` fallback on a fast reachability flood-fill resolves both competence and surprise (`0.000` on Dev-v3).
  4. *0-arg `drop` context poisoning, cell-ID re-indexing, correlated applicability union bound & facing-gated `"adjacent"` goals (`PickupLoc` `0.125`, noisy `GoToObj` `0.75`):* Binding `v_override` to the held item (`pres == 0`) poisoned `Views3` on 0-arg `drop` (`p_hat = 0.001` on empty front cells); cell-indexed re-indexing (`alive_del` held + `alive_add` spatial) spawned duplicate slots; summing `1 - p_lcb` linearly across `L` repetitions of the same operator mode over-penalized 8×8 plans; and `"adjacent"` prompt checks accepted diagonal cells (`sqrt(2) <= 1.45`) without facing. Restricting `v_override` to spatially present entities (`pres > 0.5`), unifying cell-ID re-indexed drops into `pres_add=True`, deduplicating applicability failure per unique mode `mid` (`sum_m max_{t: m_t=m}(1 - p_lcb_t)`) while preserving the $K^2$ epistemic tube variance, planning `"adjacent"` with `require_facing=True` and cardinal+facing satisfaction, and optimizing CPU caching/batching (`_compile_grid_kinematics` orientation-free key, fused `3N` view projection, hoisted `encode_action_context` & Stage-B pre-filtering) restores `100%` Dev-v3 competence at `<= 8.0 ms/step` P50.

2026-12-02: [Phase H-Op-v2 Contract — Remediation of Phase H-Op v1 Smoke HOLD (`seed 523`)](phase-h-op-v2-contract.md)
(pre-freeze review following the `seed 523` HOLD audit of [phase-h-op-contract.md](phase-h-op-contract.md) and
`reports/phase-h-op-smoke.json.gz` **[read: local artifacts & code]**; confirmation seeds `736–740` remain unused;
fresh smoke assigned to **`seed 524`**):
- **Root-cause diagnosis of Phase H-Op v1 failure modes (`seed 523`, 6/9 primary bars + latency failed)** **[read: local code & smoke receipt]**:
  1. *Anti-bypass & dead-code audit:* v1 branched on `if freeze_weights:` to return random actions/empty plans (explaining `0.01 ms` untrained latency), left `SnapHead` untrained, and left formal $\mathcal{L}_{\text{pin}}$ / threat-envelope classes test-only while bypassing `res.passed` in `verify_plan_neural_rollout` (making `iid_tube_no_reset_envelope` a no-op).
  2. *Multi-entity, multi-step & reversible-toggle gaps:* v1 extracted only one moving entity (breaking `BoxPush` `0.25` clean / `0.00` noisy), used a fixed 1-tool template (breaking 2-step `AlchemyCraft` `0.00`), hashed discrete values `cv % 2` (aliasing 3-state MiniGrid doors and 6 colors, breaking `DoorKey-5x5` `0.00`), and evaluated `DistanceMLP(s_start, s_start)` in the wavefront inner loop.
  3. *Arity-hardcoded reward planning & Episode-0 gauge inversion:* v1 bypassed `DynamicViews3Core` and $\rho_{\text{inv}}$ via `len(args) == 2` / `< 4` color caps (`SymbolicAlchemy` `0.00`), ignored 0-arg `STOP_TRIAL`, and left `HyperoctahedralBelief` without canonical Episode-0 sign alignment.
  4. *Cross-situational word grounding & compositional generalization* (**Siskind 1996** / **Markman 1990** Mutual Exclusivity **[familiar]**; **Rayleigh directional concentration** **[derived]**): v1's `len(ctoks) >= 5` and `sig_freq > 4` heuristics corrupted 5-token BabyAI prompts (`PickupLoc` `0.125`). Replacing them with per-token max attribute coverage, lift-gated allocentric pivot detection, and Rayleigh-concentrated egocentric vectors in initial pose $Z_0$ (with contrastive negative directional updates on failed identical-twin pickups) recovers zero-shot compositional grounding and egocentric disambiguation without fixed verb lists.
  5. *Episodic relational graphs vs. persistent `E_table` aliasing* (local **[read]**: `DynamicViews3Core` in `phase_f_core.py`, **Guu et al. 2015** path composition **[abstract]**): v1 aliased 30 stories into `next_ent % 60` rows of `E_table` and evaluated test stories by looking up unrelated training entity indices (`CLUTRR` `0.040`). Isolating each story as a local episodic graph, training shared `{B, kcode, kbias}` over 1–3 hop paths, restricting base `DynamicViews3Core` scoring to local $\le 2$-hop neighborhoods, and extracting Views3-gated oriented 2-hop compositions (`M_r` / `M_r^T`) into tropical fixed-point closure in `MetaRelationEngine` restores systematic $k = 3..6$ generalization with clear separation from `no_meta_relation_discovery`.
  6. *CPU inference latency (`50–525 ms` -> `<= 8.0 ms/step`):* pre-compiling float32 NumPy BLAS caches inside `observe()`/`consolidate()`, replacing 4-index `np.einsum` with batched `np.matmul` and `eu @ B_flat_T`, caching per-`(update_ver, held_sig)` wavefront transitions/passability and `DAVI` heuristics, and batching Stage-A exploration and graph-wavefront `Views3` calls eliminates PyTorch eager overhead from `select_action()`.

2026-12-01: [Phase H-Op — Agent Handover Specification: Trained Operator Core, Meta-Relation Discovery & Uncertain Composition](phase-h-operator-native-design.md)
(handover specification following the halted `H.1a-v2` smoke run [phase-h1a-smoke-results.md](phase-h1a-smoke-results.md) on `seed 522`,
where confirmation `736–740` was halted after neuro-symbolic `ILP + SNLP` achieved `24×–246×` P50 wavefront speedup and `75%`
`GoToObj`/`GoToLocal` grounding **[read]** but scored `0.0%` on `DoorKey-5x5`, `Unlock`, and `AlchemyCraft`, lost to `non_lifted_tabular`
on rotated `SymbolicAlchemy` (`80.75` vs `94.50`), and logged `42` soundness violations **[read]**; literature searches conducted
2026-12-01 via `"Improved Algorithms for Linear Stochastic Bandits" Abbasi-Yadkori Pal Szepesvari 2011 NeurIPS` and `"GLIB: Efficient
Exploration for Relational Model-Based Reinforcement Learning" Chitnis Silver Tenenbaum Kaelbling Lozano-Perez 2021` + `arxiv`):
- **Trained shared-basis operator substrate & meta-relation discovery** (local **[read]**:
  [phase-f-precontract-design.md](phase-f-precontract-design.md) `DynamicViews3Core`,
  [relations-as-objects-notes.md](relations-as-objects-notes.md),
  [relations-as-objects-v1.md](relations-as-objects-v1.md),
  [amortized-introduction-v1.md](amortized-introduction-v1.md),
  [set-types-geometry-v1-results.md](set-types-geometry-v1-results.md),
  [memory-interface-v6-track1b-contract.md](memory-interface-v6-track1b-contract.md) `DAVI`,
  [memory-interface-v6-track1c-contract.md](memory-interface-v6-track1c-contract.md); **Doumas et al. 2008** *DORA* **[familiar]**):
  mandates real gradient/online training of `DynamicViews3Core` (`d=64, K=4, H=32`, verified against an `untrained_random_weights_core`
  ablation), avoids retired `Enc` MLP inverse encoders (`0.50` on held-out inverses in `amortized-introduction-v1`), and discovers
  inverse/symmetry ($\rho_{\text{inv}}$ via `(cf, cb)` transpose & slate reversal), subsumption ($\rho_{\text{sub}}$), 2-hop
  composition ($\rho_{\text{comp}}$ via `Track 1c` bit-slate multiplication), and Yoneda types directly over trained operators $\{M_k\}$.
- **Lozano-Pérez, Mason & Taylor (1984)**, *LMT Pre-Image Backchaining* (*IJRR* 3(1):3–29) **[familiar]** &
  **McAllester & Rosenblitt (1991)** *SNLP* **[search summary]**: closed **Linear-Pin & Simplex grammar $\mathcal{L}_{\text{pin}}$**
  (Hölder-robust `Pin` padding $\tau_{\text{pin}} R_{u,b}$, unguarded total structural blocks vs. guarded value blocks, provisional
  vs. confirmed `(L4)` capacity bounds, protected $s_{\text{start}} \xrightarrow{H_m} s_m$ links, conservative reset-then-shift
  threat checks with internal `shift ≺ reset` ordering, and a mandatory neural-rollout gate).
- **Abbasi-Yadkori, Pál & Szepesvári (2011)**, *OFUL*
  ([NeurIPS 2011 PDF](https://proceedings.neurips.cc/paper_files/paper/2011/file/e1d5be1c7f2f456670de3d53c7b54f4a-Paper.pdf))
  **[read: theorem scope; search summary]** & **Chitnis et al. (2021)** *GLIB* ([arXiv:2001.08299](https://arxiv.org/abs/2001.08299))
  **[search summary]**: separates correlated parameter sensitivity $L_{k,m}$ ($K^2 \Sigma_\theta$) from i.i.d. $\Upsilon_k^{\text{aleat}}$
  under a Boole union-bound floor, separates $1/\chi^2_{d_b,q}$-calibrated `(w_change, q_assign, s_surprise)` signals, and defines
  two-part exploration $\pi_{\text{exp}} = \pi_{\text{prep}} \circ [a_{\text{probe}}]$ with a separate probe risk budget and
  0-step cold-start fallback.

2026-12-01: [Phase H Architectural Reset — Frozen-Core Small General Intelligence](phase-h-general-core-reset.md)
(rev. 3; literature searches conducted 2026-12-01 via targeted queries on Chollet 2019, Pasula/Zettlemoyer/Kaelbling 2007,
Chitnis et al. 2022 NSRT, Cropper & Dumančić 2022 ILP/Popper, Ellis et al. 2021 DreamCoder, Golovin & Krause 2011 Adaptive
Submodularity, `"Systematic Nonlinear Planning" McAllester Rosenblitt 1991 AAAI`, `Helmert 2006 "Fast Downward" causal graph
JAIR Seipp Helmert 2018 "Counterexample-Guided Cartesian Abstraction Refinement" JAIR`, and `Fazly Alishahi Stevenson 2010
"probabilistic incremental model of word learning" Siskind 1996 cross-situational`, integrated with local empirical findings
from `conflict-search-v1`, `conflict-loop-v1`, `set-types-geometry-v1`, `Track 1b`, and `Track 1c`):
- **Chollet (2019)**, *On the Measure of Intelligence* ([arXiv:1911.01547](https://arxiv.org/abs/1911.01547)) **[abstract, familiar]**:
  separates skill (bought via domain priors/data) from general intelligence (skill-acquisition efficiency on unseen tasks
  under fixed, explicitly disclosed priors); motivates Phase H's strict **Freeze Gate**, AST-audited `< 120` LOC adapters,
  and raw-boundary Alien-ID scrambling.
- **Pasula, Zettlemoyer & Kaelbling (2007)**, *Learning Symbolic Models of Stochastic Domains* (JAIR 29:309–352) **[abstract]**,
  **Chitnis et al. (2022)**, *Learning Neuro-Symbolic Relational Transition Models for Bilevel Planning*
  ([arXiv:2105.14074](https://arxiv.org/abs/2105.14074)) **[abstract]**, & **Cropper & Dumančić (2022)**, *Inductive Logic
  Programming at 30* (JAIR 74:765–850; Popper) **[abstract, familiar]**: lifted `(precond -> Δ)` operators and failure-driven
  specialization scale rule learning across object counts; Phase H separates **Temporal Scope (`{PERSISTENT, EPISODIC}`)**
  orthogonally from **Epistemic Status (`{COMMITTED, UNCERTAIN}`)**, adds 2-literal specialization to overcome FOIL myopia on
  existential witness chains, and embeds an explicit **unstructured null model $h_0$** to separate insufficient evidence from
  unrealizability ($w_0 > \tau_{\text{null}}$, triggering scoped language expansion / Pasula stochastic fallback / abstention).
- **McAllester & Rosenblitt (1991)**, *Systematic Nonlinear Planning (SNLP)* (AAAI-91, pp. 634–639) **[search summary]**,
  **Helmert (2006)**, *The Fast Downward Planning System* (JAIR 26:191–246, [doi:10.1613/jair.1705](https://doi.org/10.1613/jair.1705),
  [arXiv:1109.6051](https://arxiv.org/abs/1109.6051)) **[search summary]**, & **Seipp & Helmert (2018)**, *Counterexample-Guided
  Cartesian Abstraction Refinement for Classical Planning* (JAIR 62:535–577, [doi:10.1613/jair.1.11217](https://doi.org/10.1613/jair.1.11217))
  **[search summary]** (paired with Mackworth 1977 AC-3 & Fischer & Meyer 1971 Boolean squaring from [Track 1c](memory-interface-v6-track1c-contract.md)
  **[read]**): `AC-3` binds variables while `SNLP` selects supporting actions, orders steps, and resolves clobbering threats
  (`promote/demote`); Causal-Graph SCCs initialize coupled mode tuples (e.g., `(coord, dir)`), and `O(|π|)` concrete forward
  verification enforces frame/guard soundness — routing blocked clamped guards to `SNLP` open conditions and co-mutated omitted
  variables to `CEGAR` refinement (or `SNLP` step splitting above $M_{\max} = 1{,}024$).
- **Siskind (1996)**, *A Computational Study of Cross-Situational Techniques for Learning Word-to-Meaning Mappings* (*Cognition*
  61:39–91) **[search summary]** & **Fazly, Alishahi & Stevenson (2010)**, *A Probabilistic Computational Model of Cross-Situational
  Word Learning* (*Cognitive Science* 34(6):1017–1063, [doi:10.1111/j.1551-6709.2010.01104.x](https://doi.org/10.1111/j.1551-6709.2010.01104.x))
  **[search summary]**: incremental probabilistic alignment under referential ambiguity grounds raw `prompt_tokens` into typed
  `{GoalPred, UnaryProp, RelMod}` schemas via delayed terminal-reward event attribution $\mathcal{E}_T$ and `RelMod`-pivoted
  span splitting (`PickupLoc`).
- **Ellis et al. (2021)**, *DreamCoder* ([arXiv:2006.08381](https://arxiv.org/abs/2006.08381)) **[abstract, familiar]** & local
  Yoneda typing ([set-types-geometry-v1](set-types-geometry-v1-results.md) **[read]**): empirical operator-response profiles rank
  candidate variables/domains in H.1a, and Wake-Sleep compression + in-loop neural priors enter H.2a/H.2b under a mandatory
  ON/OFF CPU & accuracy gate.
- **Golovin & Krause (2011)**, *Adaptive Submodularity* ([arXiv:1003.3967](https://arxiv.org/abs/1003.3967), JAIR 42:427–486) **[abstract, familiar]**:
  `EC²` hypothesis splitting gated by $w_0 \le \tau_{\text{null}}$ over `UNCERTAIN` `XOR` beams (both `PERSISTENT` and `EPISODIC`).

2026-12-01: [Scope C-v2 — Audited Single Retained `UnifiedPhaseGAgentV2` Contract (`seeds 731–735`, dev smoke `521`)](phase-g-unified-v2-contract.md)
(executed on clean committed revision `ba7df62`, `git.dirty = false`, closing every remaining technical & scientific
critique in [Phase G corrections review](phase-g-corrections-review.md) and the second technical audit):
`DET_UNIFIED_V2 = PASS`, `U2_v2 = CONFIRMED (5/5)`, `U5_v2 = CONFIRMED (5/5)` | honest narrow misses preserved without
re-running `731–735`: `U3_v2 = REJECTED (4/5)` (`s732` clean `0.890`), `U4_v2 = REJECTED (4/5)` (`s733` `cond=0` during
discovery while all solve/EVOI/Gate1 metrics passed `5/5`), `U6_v2 = REJECTED (3/5)` (`5/5` exact `1.000` per-example
prediction match across all 6 modular checks, `5/5` `118` preserved `core.meta_rules` incl. 2/3-hop `is_a*`, `5/5`
`3.64–3.65 MB < 5 MiB` uncompressed serialized deployment artifact with exact round-trip, and `2.7×` lower mean
shared-weight `DynamicViews3Core` forgetting with replay vs. no-replay: `0.017` vs `0.046`), `U1_v2 = REJECTED (1/5)`
(`813` real `CHILDES Eng-UK` turns, `F1 = 0.969`, `1.00` multi-hop `is_a*`, strictly held-out CSLB `DynamicViews3Core`
AUC `0.745–0.863`, mean `0.782` vs `>= 0.78` bar). Next unused confirmation seed: `736`.

2026-12-01: [Phase G corrections review](phase-g-corrections-review.md) audits
G2-v2 and Scope C against the original review. It records substantive fixes,
remaining CHILDES/retention/shared-instance and accounting limitations, and
independent reduced-case oracle checks. This is local code/evidence analysis;
external historical context remains as sourced in the original review.

2026-12-01: [Scope C — Single Retained `UnifiedPhaseGAgent` Contract (`seeds 726–730`, dev smoke `520`)](phase-g-unified-contract.md)
(completing Scope C from [Independent Phase G evidence review](phase-g-independent-review.md)
and the second technical audit): runs **ONE single persistent `UnifiedPhaseGAgent` instance**
sequentially across L1 (`CHILDES`), G1 (`CLUTRR` + `StepGame`), and G2 (`BabyAI` + official
untouched `dm_alchemy.symbolic_alchemy.SymbolicAlchemy`) without resetting or dropping prior
readers/memories, then audits zero catastrophic forgetting (`0.000` retention drift across all
prior tasks) under ONE cumulative `< 5 MB` plastic footprint (`~3.41 MB` on dev smoke `520`,
including consolidated `DynamicViews3Core` queried for relational triple AUC — eliminating the
idle-core bypass). Replaces G1's raw spaCy bypass with one unified `ParseSlateRelationReader`
shared by CLUTRR and StepGame, replaces StepGame's hardcoded `n_rels == 9` Moore lattice with
closed-form $O(R^2)$ minimal-absorption-degree $d$-D axis discovery (`GeneralAxisAlgebraCore`,
verified on 1D/2D/3D/4D), shares one `PD.Gate1SkillCompiler` (with optimal-length guard) across
BabyAI and Alchemy, and captures `git` status at process start so `git.dirty == false` is
genuinely verified in `-runtime.json`. Prior-work context: reusable cognitive architectures
combining shared symbolic/episodic memory, learning, and problem solving across tasks (Soar,
Laird 2012 **[read]**; continual zero-forgetting modular retention **[familiar]**).

2026-12-01: [Step G.2-v2 audit remediation contract (Scope A + B)](phase-g2-v2-contract.md)
(pre-contract record for fresh seeds `721–725`, dev smoke `520`, addressing both
[Independent Phase G evidence review](phase-g-independent-review.md) and the
second technical audit covering L1/G1/G2 architectural bypasses, hardcoded
benchmark structure, and computation-reporting hygiene):
- **Recorded audit corrections for historical frozen contracts (`706–720`, left untouched):**
  (i) L1's `17.28×` CHILDES yield (`812 / 47`) conflated vocabulary expansion with
  syntactic parsing (`812 / 546 = 1.49×` at equal vocabulary, `2.93%` of corpus; `36`-turn
  gold audit is in-sample); (ii) G1b/G1c/G2a bypassed `ParseSlate` (`project_doc_to_slate`)
  for raw spaCy token extractors, and G1c hardcoded StepGame's `n_rels == 9` Moore antipodes
  and signum projection (`SE(2)` relaxation was a no-op on tree stories); (iii) G2 instantiated
  `UnifiedCoreV0` only to count its bytes, used a mock 5-key skill counter dict (`320 B`),
  omitted `loc_hint` and `precedence_edges` from `_subgoal_sig`, peeked at `env.unwrapped.grid`
  and forced `action_lemma="open"` in G2b, wrapped `dm_alchemy.types` in a custom simulator
  with hardcoded cube-face `dot < -0.5` and `1 -> 15` / `+2` reward rules, used a greedy
  depth-4 single-stone Alchemy oracle, and recorded `git.dirty = true` without dev-smoke
  selection timings in historical `-runtime.json` receipts **[read, derived]**.
- **Step G.2-v2 design & primary-source baselines:** Routes BabyAI grounding directly through
  `ReadingSense v1` `ParseSlate` (learning `loc_hint` + precedence with complete exact
  signature verification), replaces hardcoded MiniGrid constants with unsupervised
  interventional `GridAffordanceLearner` verified by bijective ID-permutation invariance,
  integrates real utility-gated `PD.Gate1SkillCompiler` (Minton 1988 **[familiar]**) with
  measured A\* expansion savings, compares `STN` (Dechter, Meiri & Pearl 1991 **[familiar]**)
  against Kahn topological sort plus cyclic-inconsistency detection, fixes G2b to strictly
  egocentric ambiguity detection with unambiguous negative controls (`EVOI` vs `random_guess`
  and `always_ask`) and real grounded verbs, and runs DeepMind's exact untouched
  `dm_alchemy.symbolic_alchemy.SymbolicAlchemy` (Wang et al. 2021 **[read]** Table 1 context:
  Oracle `288.5`, Ideal Observer `284.4`, Random heuristic `145.7`) with a mathematically exact
  joint-allocation single-trial oracle, competent `explore_then_plan` and official-style
  `random_bot` baselines, zero hardcoded cube/reward laws (verified on unseen `offset=2, bonus=30`
  reward weights), state-dependent posterior EVOI, transparent active-only plastic byte
  accounting (excluding idle `UnifiedCoreV0`), and clean `git.dirty == false` confirmation runs.

2026-12-01: [Independent Phase G evidence review](phase-g-independent-review.md)
records implementation/claim discrepancies in G2, successful replay of seed 716,
and primary-source context from BabyAI's heuristic expert, Alchemy's ideal
observer, CLUTRR Conditional Theorem Provers, and Soar. Evidence levels and
comparison limits are stated in that review; frozen contracts remain unchanged.

2026-12-01: [Step G.1 — Multi-Hop Narrative & Spatial Reading (`CLUTRR` + `StepGame`, zero hardcoded rules)](language-sense-and-generation-plan.md#5-recommended-execution-order-seeds-706-dev-smoke-on-520) (pre-contract literature review for `seeds 711+`, dev smoke on `520`: rule-free iterative binary Horn composition induction over opaque relation IDs in `FactLevelMetaRuleEngine` on `CLUTRR` $k=2,3 \to k=4\dots 10$, paired with `ReadingSense v1` syntactic dependency-path relation reading; and rule-free `72 B` 2D displacement generator induction + `E1c` pose-graph relaxation on Li, Hogg & Cohn 2024 rectified `StepGame` `correct_clean` & `correct_noise` $k=1,2 \to k=1\dots 10$, paired with an entity-delexicalized learned `ParseSlate` spatial reader). Four targeted primary-source searches covering CLUTRR (Sinha et al. 2019 EMNLP), Conditional Theorem Provers & Transformer proof length generalization on CLUTRR (Minervini et al. 2020 ICML; Gontier et al. 2020 NeurIPS), StepGame (Shi, Zhang & Lipani 2022 AAAI), and the StepGame template-error rectification audit (Li, Hogg & Cohn 2024 AAAI) — all **[abstract]** (abstract/proceedings/DOI/repository scope), paired with local dataset/graph inspection (**[read]**) and algebraic derivations (**[derived]**). Section at the bottom records queries, primary links, differences, known failure modes, and mandatory zero-crutch baselines (`Graph-CLUTRR` / `Graph-StepGame` symbolic upper bounds, bijective `nonce_relation_invariance` arms, `path_memorize_no_recursion`, `majority_relation_baseline`, and `discrete_memorize_no_2d_geometry`).

2026-12-01: [Language Sense & Generation Plan — Step L1 (`ReadingSense v1` + `LanguageRealizer v1` on Real CHILDES Eng-UK)](language-sense-and-generation-plan.md) (pre-contract literature gate and peripheral reading/realization design bridging closed Phase F `seeds 656–705` into Phase G `seeds 706+`: wrapping MIT-licensed `en_core_web_sm-3.8.0` with `ner` disabled and `0` static word vectors behind `src/senses.py` emitting structured `ParseSlate`s, paired with Stage 1 `< 50 KB` zero-neural-param `LanguageRealizerV1` and closed-loop reafferent faithfulness `ReadingSense(write(F)) == F`). Eight targeted web searches covering Universal Dependencies (Nivre et al. 2016/2020), deep biaffine & transition-based syntactic dependency parsing (Dozat & Manning 2017; Qi et al. 2020 Stanza; Choi & Palmer 2012 ClearNLP; spaCy `en_core_web_sm-3.8.0` MIT), PropBank & AMR semantic parsing (Palmer, Gildea & Kingsbury 2005; Banarescu et al. 2013), deterministic compositional NLG (`SimpleNLG`, Gatt & Reiter 2009; Grammatical Framework, Ranta 2004), and structured data-to-text fidelity (`WebNLG`, Gardent et al. 2017; `DART`, Nan et al. 2021) — all **[abstract]** (abstract/proceedings/DOI/repository-metadata scope), paired with local code & licence inspection (**[read]**: `src/senses.py`, `experiments/phase_f_stage2_core.py`, `en_core_web_sm-3.8.0` manifest/params/vectors audit) and architectural derivations (**[derived]**). Section at the bottom records queries, primary links, licence comparisons, differences, known failure modes, and mandatory controls (`f8c_regex_skin_baseline`, `preparsed_symbolic_upper_bound`, `nonce_word_invariance_arm`, `static_alias_dict_removed_eq_arm`, and `reafferent_round_trip_gate`).

2026-11-30: [Phase F.5 closure contract](phase-f5-contract.md) (closing the three remaining Tier A architectural gaps on fresh seeds `691–695`: `F7a` truly replay-free `Core v1 → Core v2` upgrade with deleted Stage 1–2 raw buffers, non-empty Gate 1 skill recompilation & `enable_habit_audit=True`; `F7b` coupled `64 B` `KBranchShape` perception directly driving a deterministic 2D sequential-impulse rotational rigid-body solver with torque/friction/compound levers on real Allen et al. 2020 Virtual Tools worlds; `F7c` zero-LLM deletable one-way lexical skin with `read(write(f)) == f` and symbol-randomized invariance grounded on real CHILDES Eng-UK caregiver-child conversational pairs). Six targeted web searches covering exemplar-free/replay-free continual distillation & incompatible model upgrades (Li & Hoiem 2017 LwF; Hinton et al. 2015 KD; Lenc & Vedaldi 2015 representation stitching), 2D rigid-body sequential-impulse contact solvers with torque & SDF collision (Catto 2006/2014 Box2D; Macklin et al. 2020 SDF local optimization), CHILDES caregiver generics & contrastive recasts (Gelman 2003/2004; Saxton 1997/2000; Chouinard & Clark 2003; MacWhinney 2000; Shah 2026 CHILDES Eng-UK pairs), and bidirectional controlled natural language grammars (Ranta 2004/2011 Grammatical Framework; Fuchs et al. 2008 Attempto ACE) — all **[abstract]** (abstract/proceedings/DOI/search-summary scope), paired with local code inspection (**[read]**: `phase_f4_contract.py`, `phase_d_core.py`, `phase_e_core.py`, `phase_f_core.py`) and architectural derivations (**[derived]**). Section at the bottom records queries, primary links, differences, known failure modes, and mandatory zero-crutch baselines (`cold_upgrade_no_anchor_export`, `oracle_exact_poly_cf`, `convex_hull_k1_cf`, `random_tool_placement`, `fixed_habit`, `no_recast_overgeneralize`, `flat_overwrite_parent`, and `nonce_symbol_skin_invariance`).

2026-11-30: [Phase F / Unified Core v0 pre-contract design decisions](phase-f-precontract-design.md) (pre-contract primary-source literature review and Unified Core v0 architecture bridging the closed synthetic `A–E` ladder into developmental child-scale real-world grounding; no fresh-seed contract frozen yet — open-world pair-masked `views3` consolidation, decoupled dynamically expandable entity/relation slots with `H = 32–64`, defeasible taxonomic inheritance with specificity override & `sometimes -> U` EVOI escalation, de-scaffolded BOCPD/Dong-lure/EVOI, unified discrete+continuous entity handles, plus restored Track 1c `mac_selective`/`hard_then_soft_bp`/Horn saturation, emergent operator-response typing, reversible provenance-tracked `eq` quotients, and fact-level meta-relation rules). Eleven targeted web searches covering developmental concept learning & prototypes (Rosch et al. 1976; Carey 2009), taxonomic induction & natural-kind/artifact distinction (Gelman & Markman 1986; Markman 1989; Keil 1989), Bayesian word learning & mutual exclusivity (Markman & Wachtel 1988; Xu & Tenenbaum 2007), human multimodal property norms & developmental vocabulary corpora (McRae et al. 2005; Devereux et al. 2014 CSLB; Frank et al. 2017 Wordbank; MacWhinney 2000 CHILDES), open-world positive-unlabeled (PU) learning (Elkan & Noto 2008; Kiryo et al. 2017 nnPU; Bekker & Davis 2020), defeasible non-monotonic taxonomic inheritance (Reiter 1980; Touretzky 1986; Horty 1994), collective/reversible entity resolution (Bhattacharya & Getoor 2007; Getoor & Machanavajjhala 2012), and correlated-error multi-annotator truth discovery (Whitehill et al. 2009 GLAD; Pochampally et al. 2014) — all **[abstract]** (abstract/proceedings/DOI verification scope), combined with local repository measurements (**[read]**: `taught-truth-v1`, `set-types-geometry-v1`, `set-split-code-v1`, `equality-relations-v2`, `amortized-introduction-v1`, `Track 1c`, `Track 3` docking) and architectural derivations (**[derived]**). Section at the bottom records queries, primary links, differences, known failure modes, and mandatory zero-crutch baselines (`closed_world_row_bce_core`, `fixed_catalog_frozen_slots`, `flat_feature_pivot_only`, `uniform_dong_no_lure_baseline`, `global_trust_no_type_buckets`, `irreversible_alias_merge`, `hard_ac3_no_soft_bp`, and `code_mlp_meta_relation_baseline`).

2026-11-30: [Phase B pre-contract design decisions](phase-b-precontract-design.md) (pre-contract literature review and design decisions, revised after external review; no contract frozen, no runs executed — initially undocumented tools as learnable operators, active metamorphic/reset-replay stateful discovery, continuous shadow compilation, external KV offloading with flat $O(1)$ core parameters, open-world unseen-entity abstention + privilege firewall, and oracle-free domain-conditioned tool reliability with staleness detection). Twelve web searches covering relational operator/affordance learning (Pasula, Zettlemoyer & Kaelbling 2007; Mourão et al. 2012; Konidaris, Kaelbling & Lozano-Pérez 2018; Chitnis/Silver et al. 2022 NSRT; Khetarpal et al. 2020 Affordances), active black-box automata & metamorphic probing (Shahbaz & Groz 2009 Mealy machines; Cassel et al. 2016 EFSM/Register Automata; Vaandrager 2017 Model Learning; Chen et al. 2018 Metamorphic Testing), knowledge-level planning with sensing & runtime replanning (Golden, Etzioni & Weld 1994 XII; Petrick & Bacchus 2002 PKS; Yoon, Fern & Givan 2007 FF-Replan), neural tool use & external non-parametric memory offloading (Graves et al. 2016 DNC; Lewis et al. 2020 RAG; Schick et al. 2023 Toolformer; Yao et al. 2023 ReAct), contextual & non-stationary change-detection bandits (Li et al. 2010 LinUCB; Garivier & Moulines 2011 D-UCB/SW-UCB; Page 1954 CUSUM; Liu, Lee & Shroff 2018 CUSUM-UCB), multi-source reliability / truth discovery / subjective logic (Dawid & Skene 1979; Yin, Han & Yu 2008 TruthFinder; Dong, Berti-Equille & Srivastava 2009; Jøsang 2016), and open-set recognition (Scheirer et al. 2013; Bendale & Boult 2016 OpenMax) — all **[abstract]** (abstract/proceedings/search-summary scope), plus three-valued applicability masks (`types from geometry` Finding 4), basis-curried $Op(t, x)$ vs. `BilinearPairNet`, reset-replay cursor disambiguation, composite `IDA*-TT` TT keys, continuous shadow compilation, ATMS lineage + $O(\log L)$ relational bisection, and exact Bellman 1-shot fallback break-even ($p^* = 0.40$ at $c_{\text{safe}}=4$, $p^*=0.50$ at $c_{\text{live}}=3$) vs. CUSUM / asymmetric-cliff / sliding-window staleness trade-offs **[derived]**. Section at the bottom records queries, primary links, differences, known failure modes, and mandatory cheaper baselines (`random_tool_probe`, `tabular_memorize_tool`, `untyped_tool_planner`, `hard_mask_cold_start`, `stateless_tool_model`, `sym_sum_tool_arg`, `internal_memory_only`, `memorize_into_store`, `blind_planner_no_know_goal`, `env_only_tt_key`, `closed_set_nearest_snap`, `global_trust_only`, `stationary_beta_ucb`, `sliding_window_ucb`, `asymmetric_cliff_trust`, `blind_periodic_spotcheck`, `blame_all_lineage`, `blame_last_only`, `always_slow_safe`, and `doc_oracle_upper`).

2026-11-30: [Phase A pre-contract design decisions](phase-a-precontract-design.md) (pre-contract literature review and design decisions, revised after external review; no contract frozen, no runs executed — minimal unknown environments, active probing, online relational updates over `views3` + `B2-inter`, online partial-graph analogy, and non-destructive habit suspension). Thirteen web searches covering Bayes-Adaptive MDPs/POMDPs and information-directed exploration (Duff 2002; Ross, Chaib-draa & Pineau 2008; Guez, Silver & Dayan 2012/2013 BAMCP; Russo & Van Roy 2014/2018 IDS), optimism under uncertainty & unknown-graph exploration (Brafman & Tennenholtz 2002 R-max; Kearns & Singh 2002 $E^3$; Jaksch, Ortner & Auer 2010 UCRL2; Yamauchi 1997; Deng & Papadimitriou 1999; Panaite & Pelc 1999), Query-by-Committee / BALD / ensemble-disagreement exploration / Active Inference EFE and the noisy-TV trap (Seung, Opper & Sompolinsky 1992; Freund et al. 1997; Houlsby et al. 2011 BALD; Pathak, Gandhi & Gupta 2019; Shyam et al. 2019 MAX; Sekar et al. 2020 Plan2Explore; Friston et al. 2015; Millidge, Tschantz & Buckley 2021; Burda et al. 2019 RND), active finite-automaton inference without reset (Angluin 1987 $L^*$; Rivest & Schapire 1993 homing sequences), Dyna / Prioritized Sweeping / episodic fast memory & seeded graph matching (Sutton 1990; Moore & Atkeson 1993; Blundell et al. 2016 MFEC; Fishkind et al. 2019), and dual-process habit arbitration / latent-cause non-destructive extinction / tabu search with aspiration (Daw, Niv & Dayan 2005; Keramati, Dezfouli & Piray 2011; Gershman, Blei & Niv 2010; Glover 1989) — all **[abstract]** (abstract/proceedings/search-summary scope, plus Ash & Adams 2020 Shrink-and-Perturb already recorded below), plus unstructured-tabular `R-max` optimality bounds, noisy-TV / local-consistency-trap failure analyses, support-normalized partial-graph `crst_full`, and online `views3` fast-overlay vs. slow-core trade-offs **[derived]**. Section at the bottom records queries, primary links, differences, known failure modes, and mandatory cheaper baselines (`random_walk`, `frontier_bfs / R-max`, `greedy_margin_probe`, `oracle_voi_upper`, `tabular_dyna`, `shrink_and_perturb_burst`, `uncertainty_only_arbitration`, and `epsilon_greedy_jitter`).

2026-11-29: [Track 1b contract draft](memory-interface-v6-track1b-contract-draft.md) (draft for external review; no run yet — guided backtracking, utility-pruned macro-operators, and coarse state abstractions at $L \approx 8\text{–}20$). Five web searches covering linear-space heuristic backtracking (IDA*, Korf 1985; RBFS, Korf 1993), self-supervised hindsight & Bellman distance learning (HER, Andrychowicz et al. 2017; DeepCubeA, Agostinelli et al. 2019), macro-operator utility and abstraction hierarchies (Minton 1988/1990; Knoblock 1994 ALPINE), weighted and bidirectional heuristic search baselines (Pohl 1970; MM, Holte et al. 2016), and temporal/library abstractions (Options, Sutton, Precup & Singh 1999; DreamCoder, Ellis et al. 2021) — all **[search summary]**, plus transposition re-expansion, downward-refinement failure, inadmissible-heuristic optimality caveats, and expander-graph negative-control bounds **[derived]**. Section at the bottom records queries, primary links, differences, known failure modes, and mandatory cheaper baselines (`bidir_pohl`, `weighted_a_star`, `beam_search`, `bi_wa_star / MM`, path-only `ida_star` vs. transposition-cached `ida_star_tt` / `dfbnb_tt`).

2026-11-29: [Track 2b pilot](memory-interface-v6-track2b-pilot.md) and [Track 2b confirmation contract](memory-interface-v6-track2b-contract.md) (sparse/on-demand event & pair nodes for non-decomposable ternary relations over frozen `views3` codes). Three web searches covering Davidsonian event reification and RDF/n-ary reification (Davidson 1967), knowledge hypergraph embeddings (m-TransH, Wen et al. 2016; HSimplE / HypE, Fatemi et al. 2020), and role-filler compositional binding (Tensor Product Representations, Smolensky 1990; Holographic Reduced Representations, Plate 1995) — all **[search summary]**, plus quasigroup binary-projection non-decomposability and $\Theta(N^2)$ vs. missing-witness trade-offs **[derived]** in [architecture and next directions §4.2](architecture-and-next-directions.md). Section at the bottom records queries, primary links, differences, known failure modes (orderless binding collapse on non-abelian operations & $\pi_1/\pi_2$ unbinding; sparse observed-event missing-witness failure on unobserved compositions; on-demand inability to extrapolate arbitrary unstructured episodic triples), and cheaper baselines (`binary_proj_baseline`, `sparse_observed_events`, `sym_sum_pair`).

2026-11-29: [Track 2a pilot](memory-interface-v6-track2a-pilot.md) and [Track 2a confirmation contract](memory-interface-v6-track2a-contract.md) (cross-domain zero-anchor & sparse-anchor relational alignment on `views3` vs. independently trained `views1`). Four web searches covering Structure-Mapping Theory / SME (Gentner 1983; Falkenhainer, Forbus & Gentner 1989), Weisfeiler-Leman color refinement and regular-graph lower bounds (Weisfeiler & Leman 1968; Cai, Fürer & Immerman 1992), Graduated Assignment and entropic Gromov-Wasserstein / Sinkhorn graph matching (Gold & Rangarajan 1996; Peyré, Cuturi & Solomon 2016), and IsoRank / message-passing network alignment (Singh, Xu & Berger 2008; Bayati et al. 2013) — all **[search summary]**, plus exact automorphism orbit ceilings **[derived]** in [architecture and next directions §3.3](architecture-and-next-directions.md). Section at the bottom records queries, primary links, differences, known failure modes (1-WL blindness on regular graphs; exact discrete WL shattering under tiny dense-order or 51-row edge noise; non-isomorphic false alignment), and cheaper baselines (`single_rel_deg_only`, `single_rel_walks`, `op_norm_profile_only`, `wl1_plain`).

2026-11-29: [Track 1c pilot](memory-interface-v6-track1c-pilot.md) and [Track 1c confirmation contract](memory-interface-v6-track1c-contract.md) (non-search relational reasoning on top of `views3` + `B2-inter`). Seven web searches covering Arc Consistency (AC-3, Mackworth 1977), Maintaining Arc Consistency (MAC, Sabin & Freuder 1994), Weighted CSPs / soft arc consistency / min-sum belief propagation (Dechter 2003; Cooper & Schiex 2004; Kschischang, Frey & Loeliger 2001), database conjunctive-query selectivity and semijoin reduction (Yannakakis 1981, 1990), neural complex query answering (BetaE, Ren & Leskovec 2020; CQD, Arakelyan et al. 2021), and parallel $O(\log n)$ Boolean matrix squaring for transitive closure (Fischer & Meyer 1971) — all **[search summary]**, plus semi-naive BFS closure (Bancilhon 1986, already recorded below). Section at the bottom records queries, primary links, differences, known failure modes (hard-AC-3 spurious-UNSAT fragility under neural false negatives; scalar threshold-relaxation false-assignment cliff; cyclic AC-3 stalls requiring MRV split; fixed-$m$ slate bridge-exclusion limit when $b^{L/2} > m/2$), and cheaper baselines (`naive_fifo_b2`, `selective_ac3_b2_only`, `relaxed_thresh_mac`, single-pair `bidir_bfs`).

2026-11-29: [Track 1 pilot](memory-interface-v6-track1-pilot.md) and [Track 1 confirmation contract](memory-interface-v6-track1-contract.md) (Step 3 on top of the confirmed `views3` + `B2-inter` core). Eight web searches covering bidirectional cardinality-aware search (Pohl 1971; Kaindl & Kainz 1997), bottom-up observational-equivalence synthesis (Udupa et al. 2013; Albarghouthi et al. 2013), combined top-down/bottom-up synthesis (Duet, Lee 2021), relational rule mining under incomplete evidence (AMIE PCA confidence, Galárraga et al. 2013; AnyBURL, Meilicke et al. 2019; Path Ranking Algorithm, Lao & Cohen 2010), learning logic programs from failures (Popper, Cropper & Morel 2021), and selective classification (Geifman & El-Yaniv 2017) — all **[search summary]**, with Bayesian size-principle / MDL scoring (Tenenbaum 1999) and Tarski Relation Algebra **[familiar]**. Section at the bottom records queries, primary links, differences, known failure modes (false-proof shortcut bias in noisy BFS; positive-only over-generalization; single-example identifiability collisions; multi-hop compounding of per-row abstention), and cheaper baselines (`forward_bfs`, `single_primitive`, `naive_enum`, `v3_margin_pos` / `base_margin_pos`, and ground-truth oracle graph).

2026-11-28: [architecture mathematical review](architecture-math-review.md). Review of the
P1–P6/O1–O3 claims, with algebraic counterexamples and corrected assumptions **[derived]**.
**[read: Rennie–Srebro 2005, §2.2, Lemma 1]** Frobenius-regularized factorization induces
a nuclear norm on the matrix being factorized; for shared operator dictionaries this is
the stacked vectorized-operator matrix, not each individual operator. **[abstract]**
Brogni–Joosten FO³ translation; pairing source available only as search abstract.
Source links and queries are in the review. Implication: retain the head-query recall
bound, but do not treat the note's composition, collapse or margin claims as established
impossibility theorems. No experiment or new contract.
Second pass on the revised note: **[derived]** the proposed inverse-Gram contraction
has the wrong basis transformation; score composition uses M_s(EE^T)M_r and still
does not implement Boolean composition. **[abstract: Loshchilov–Hutter]** adaptive
weight decay is not an explicit L2 objective, so the fsnap nuclear-norm interpretation
remains conditional. Details, remaining scope issues and source links are in the review.

2026-11-14: [split code v1 contract](set-split-code-v1.md). No new search; it draws on the 2026-11-13 reading notes
below. Per-context tables of position codes with shared relation operators and decoding over one context's entities
are the Tolman–Eichenbaum factorization with the memory reset per environment **[read, there]**, here with set-valued
relations, told facts and positions fitted by gradient (inspired by, not a test of, that model). Binding a new context
by fitting its table with frozen operators is the line's membership-only fold-in in a private space. Sending a code to
its nearest stored position is a vector-symbolic cleanup memory **[familiar]**. **[derived]** Positions told on exact
copies cannot depend on the number of copies. Message passing over told facts is exact by construction on this world,
so the study cannot separate the split code from it; that needs untold facts on varied instances.

2026-11-13: [split code prior work](split-code-prior-work.md), reading notes for the direction review's B1 (position
and identity codes bound in memory) and B2, at the user's request; thirteen standard web searches, queries in the
note. **[read: preprint main text, supplement §2.5–2.9, §4]** Tolman–Eichenbaum Machine: abstract location moved by
one learned matrix per action, conjunction with the sensory code stored by Hebbian learning in a memory reset per
environment, trained by prediction over hundreds of environments; relations are functions (children numbered).
**[read: §3–5]** its transformer form: memory retrieval as attention over stored (g, x) pairs. **[read: abstract, §2]**
schema rebinding in clone-structured graphs. **[read: abstract, §3, §5, §6.1]** ESBN. **[abstract]** Abstractors,
double equivariance, ULTRA, structural against positional representations, Chan et al. 2022 (in-context against
in-weights learning), Yin et al. 2020, Lake and Baroni 2023, tensor-product recurrent networks, Frady et al. 2018,
Vector-HaSH, DORA. **[computed]** Without `likes`, colour refinement separates one fixture copy into 7 classes (14
orbits **[derived]**), so a position there is mostly an arbitrary labelling chosen at binding time. Implications
**[hypothesis]**: B1 is the Tolman–Eichenbaum factorization with set-valued operators and told facts; the learned arm
needs generated instances (merging with B2); slot assignment must be designed; a fixture of orders has rigid
positions; message passing over told facts is the baseline. No contract and no run.

2026-11-13: [fold-in headroom and continuation control v1 contract](set-fold-in-headroom-v1.md). Standard web
searches on prediction churn, width and forgetting, and warm starts. **[abstract]** Cormier, Milani Fard, Canini and
Gupta 2016: a retrained classifier changes many individual predictions at unchanged accuracy (churn); remedy is
regularizing towards the previous classifier. **[secondary: search summary]** Bahri and Jiang 2021: churn between
retrainings of one network from initialization and mini-batch order alone. **[abstract]** Mirzadeh et al. 2022: width
strongly reduces catastrophic forgetting (sequential tasks, mostly no rehearsal, nonlinear classifiers); explanations
studied are gradient orthogonality, sparsity and the lazy regime. **[abstract]** Ash and Adams 2020: warm starts hurt
generalization; about generalization, not stability of old predictions, so context only. Implication: change of old
answers against a base's predictions conflates churn with introduction and needs a continuation control; lower drift
at larger d is predicted but would not separate the width explanations.

2026-11-10: [co-adaptive fold-in v1 contract](set-coadaptive-fold-in-v1.md). Standard web searches on CLS
integration of new information and on experience replay. **[secondary]** McClelland, McNaughton and Lampinen 2020:
schema-consistent items integrate quickly, and similarity-weighted interleaving (SWIL) needed about 40% fewer old-item
presentations in a small setting (from later papers' summaries). **[abstract]** Chaudhry et al. 2019: joint training
with a tiny replay memory beats specialized continual-learning methods. Implication: co-adaptive fold-in is the
standard rehearsal baseline applied to entity introduction, and SWIL is the cheaper alternative left for later.

2026-11-10: [multi-step fold-in v1 contract draft](set-multistep-fold-in-v1.md). Standard web searches on
compositional training of KB embeddings and query embeddings. **[abstract]** Guu, Miller and Liang 2015: training
bilinear and other embeddings on paths of varying length reduces cascading errors on path queries and also improves
single-edge completion (up to 43% fewer errors). Hamilton et al. 2018 (GQE): multi-hop query training beats edge-only
training (about 13% AUC). **[read: internal]** the number line's multi-step objective repaired short successor steps.
Implication **[hypothesis]**: fold-in's half-gain hop outputs are a single-hop optimum that chain training penalizes;
old-chain rehearsal places negatives where retention fails. Exposure bias (latent training, re-encoded evaluation) is
named, not addressed. No run.

2026-11-10: [extensible base v1](set-extensible-base-v1.md) revised after its review: retitled to partial code
resets; exhaustive joint-seed outcomes with B; oracle facts stated as a fixed procedure, not an upper bound; claims
kept to the complete trained base; per-copy exposure since reset recorded; oracle-only evaluator (R_oracle) checked
against v1's stored values; old-chain interference reads added; active-forgetting differences listed. No run.

2026-11-10: [extensible-base draft review](set-extensible-base-v1-review.md).
Active forgetting **[read: primary §3/Algorithm 1/§4.1/tables]** also restarts
embedding LR and selects checkpoints by validation perplexity; partial resets
here are an inspired variant. GEN **[abstract]** reopened. **[derived]** Oracle
labels do not upper-bound replay policies, reset exposure differs from fold-in,
and frozen old codes affect the adaptation problem. Outcome and evaluator gaps
recorded; no contract change or run.

2026-11-10: [extensible base v1 contract draft](set-extensible-base-v1.md). Standard web searches on active
forgetting, simulated unseen entities in KG meta-learning, loss of plasticity, and new-word embeddings in frozen
models. **[read, §3–4 via fetched summary; verified in the review]** Chen et al. 2023 (NeurIPS) reset RoBERTa's token embeddings every 1,000
updates (optimizer state too); embedding-only adaptation then converges faster and transfers better in low data
(XNLI 62.7 vs 53.3), at about 1% English cost; both too-frequent and too-rare resets hurt. **[abstract]** Dohare et
al. 2024 (Nature): re-initializing a small fraction of units maintains plasticity. GEN (Baek et al. 2020) simulates
unseen entities by holding out seen ones during meta-training. **[secondary]** Lampinen and McClelland 2017 and
Nonce2Vec fit a new word's vector with the rest frozen, the established form of gradient fold-in; Nonce2Vec does not
beat an additive initialization on realistic data. Implication **[analogy]**: try partial code resets in base
training before episodic or amortized acquisition. No run.

2026-11-10: [broader ML lessons for fold-in](fold-in-ml-lessons.md), following the
scale-long result. ResNet **[read: introduction/§3.1]** distinguishes representable
solutions from trainable ones; SimCLR, VICReg, MAML and inductive KG embeddings
**[abstract]** motivate separating representation roles, preventing collapse, and
training for future acquisition. Project implications are **[analogy/hypothesis]**,
not validated repairs. MIR, GEM, RotatE and DAgger inform narrower diagnostics;
source scope, queries and limitations are in the note. No run or contract freeze.

2026-11-10: [new entities v1 contract](set-new-entities-v1.md). Standard web searches on out-of-knowledge-base
entities, inductive KG embedding and LSI folding-in. **[abstract]** Hamaguchi et al. 2017 (IJCAI) embed test-time
entities with a GNN over auxiliary triples, without retraining; NodePiece (Galkin et al. 2021) and MorsE (Chen et al.
2021) build representations of unseen entities from anchors or entity-independent meta-knowledge. **[familiar;
secondary sources]** LSI folding-in (Berry, Dumais and O'Brien 1995) places new items in a fixed space cheaply,
leaving old items untouched, at a cost in accuracy. **[hypothesis]** With frozen operators and a bias decoder, a new
target b of an old source a can be added by its new row alone only if B ‖M_r x_a‖ ≥ τ_r − β for its norm bound B.
Whether this fails at normal code norms is unmeasured, so incoming attachment is deferred for scope, not shown
impossible. Revised after the user's review the same day. No run.

2026-11-09: [upward-hop checkpoint diagnostic](set-operators-upward-posthoc.md)
applies the original set-operator review's canonical-code read and merge-target
inconsistency analysis. **[read: local checkpoints]** At copies8 d256 the correct
parent ranks first for every singleton, but 77.7% return empty at the trained
threshold; canonical parent decoding also sometimes fails. **[derived]** Exact
linear singleton and deduplicated sibling-pair mapping targets conflict.
**[hypothesis]** Mapping-loss compromise and decoder margins may explain the
scale-dependent failure; causality is not established. No external search,
training, or contract freeze; details and computation in the linked note.

2026-11-09: [set operators v1 review](set-operators-v1-review.md) distinguishes
the free-matrix orthogonal construction from the K=4 learned bank, calls for
canonical-set decoding and single-hop set diagnostics, and corrects oracle-size
top-k's claimed F1 bound **[derived]**. CQD and TensorLog primary abstracts
reopened; their relationship to the local diagnostics is qualified. No run or
contract edit.

2026-11-09: [relation operator space v1 review](relation-operator-space-v1-review.md)
identifies held-out-label ambiguity, taught/full-graph target conflicts,
diagnostic eligibility, unsupported completion gates, whitening scale and
remaining coefficient gauge freedom **[derived]**. Query2Box's abstract reopened;
its disjunction result does not justify an unrestricted impossibility claim.
No experiment or contract change.

2026-11-09: [relation-algebra code-space review](relation-algebra-code-space-review.md)
checks the shared-basis proposal. TuckER's score parametrization and Guu et al.'s
path-training motivation **[read: primary-source sections]**; gaps between
bilinear scoring, semantic composition, clustering and meta-only introduction
**[derived]**. Source scope and searches recorded in the review. No experiment
or contract change.

2026-11-07: [rule-guided search v1 review](rule-guided-search-v1-review.md) checks `ce96295`.
MINERVA and TensorLog **[abstract]**; target-hop leakage and earlier absent-witness failures **[read: local sources]**;
path-versus-proof expressivity, proof-depth/candidate mismatch, product-score length penalties and incomplete
beam search **[derived]**. These limit what the proposed component integration would establish. No run or contract edit.

2026-11-07: [rule application v1 interpretation](rule-application-v1-interpretation.md) follows `ac74065`:
acquisition failed before depth generalization could be isolated **[read: local results/code]**. Missing iteration
pressure is unconfirmed **[derived]**; staged one-step acquisition and intermediate-consequence teaching are
**[proposal]**. Fan et al. provide stopping-count supervision, not intermediate-state targets **[read: §4.1–4.2]**.
No new experiment or contract.

2026-11-07: [rule application v1 review](rule-application-v1-review.md) checks draft `3105e68`.
**[read: primary-source sections]** Edge Transformer ties weights by default; Fan et al. train with supplied
stopping counts and input injection. These correct/qualify the earlier abstract-level account below.
**[read: local source; derived]** `kind-of` already contains the category closure; **[derived]** triangular
network depth need not equal proof depth, and reader-input closure is needed to isolate application errors.
No contract changes or experiments run.

2026-11-07: [learning to apply relations](relations-application-notes.md) follows relations-as-objects v1:
fresh-code introduction episodes, query-conditioned use of partner evidence, and counterfactual application
checks. Local diagnosis **[read: local code and results]**; design arguments **[derived]** and proposed reader
**[analogy]**; MAML and Neural LP **[abstract]**, with searches and limits recorded in the note. No new run or contract.

2026-11-07: [rule-guided search v1](rule-guided-search-v1.md) (draft, revised after one external review) builds on our components (frozen readers, conflict
search's committed walk and hop check, the pairwise composition critic) and adopts small established pieces: MINERVA's
test-time beam, rule execution as relation-sequence following (TensorLog, Neural LP), type constraints on arguments
(Krompaß et al. 2015), all **[familiar]**. The critic's context becomes the told rules.

2026-11-07: [rule application v1](rule-application-v1.md) (draft, revised after one external review: Edge Transformer ties weights by default; Fan et al. supply step counts and inject the input, §§ read) maps the design to the Edge Transformer (pair states,
triangular attention; [Bergen et al. 2021](https://arxiv.org/abs/2112.00578)) looped with shared weights ([Looped
Transformers, Fan et al. 2024](https://arxiv.org/abs/2409.15647)), with rules told as formulas as in RuleTaker
([Clark et al. 2020](https://arxiv.org/abs/2002.05867)) and size generalization as in [Neural Logic
Machines](https://arxiv.org/abs/1904.11694) (all **[abstract]**). ∂ILP, NTP and Neural LP **[familiar]** are the
excluded alternative with modus ponens built in. Queries recorded in the contract.

2026-11-07: [amortized introduction v1](amortized-introduction-v1.md) (draft) maps the introduction encoder to
amortized inference and the Conditional Neural Process (set encoder with attention pooling, Set Transformer PMA)
**[familiar]**; zero-shot KG relations from an ontological schema, [OntoZSL](https://arxiv.org/abs/2102.07339)
**[abstract]**, as the established counterpart (named axioms with text there, arbitrary learned tokens here);
regression onto stored codes as [Attentive Mimicking](https://arxiv.org/abs/1904.01617) **[abstract]**; and the
meta-learning memorization failure ([Yin et al. 2020](https://arxiv.org/abs/1912.03820) **[abstract]**: a task
identifiable without its data is solved without adapting), answered by virtual relations (task augmentation,
**[familiar]**) and a held-out partner split. Queries recorded in the contract.

2026-11-05: [drift remedies v1](drift-remedies-v1.md) (draft) maps the moving-representation remedies onto the continual
learning taxonomy (replay, regularization, parameter isolation): EWC and synaptic intelligence, latent and generative
replay, residual adapters; plus drift compensation, relative representations, shift detection, hubness and savings.
Sources **[abstract]** or search excerpts; section below.

2026-11-05: [moving-representation notes](moving-representation-notes.md) separate coherent relabelling (the one shift internal checks cannot see) from unconstrained movement of kinds far from the loss, and place every remedy in one of three families: stop the movement, keep evidence, or make consumers coordinate-independent. Reviewed twice the same day: senses are frozen and memory keyed on them does not drift, so the problem sits in the core's object encoder; within-kind resolution survives in the codes but comes mostly from the frozen senses; context normalization half helps and the rest of the bend is not affine; routing by sense code is partly tested, with known failures on blended streams. Local results **[read: local results]**; representational-drift, penalty and adapter sources **[familiar]**, no search run; the three-family argument, the savings test, the core frame with per-kind registration and the population-level drift signal **[derived]**; the collision check **[proposal]**. Section below. No experiment run.

2026-11-05: [consistency critic v1](consistency-critic-v1.md) maps the critic to dependency networks and masked
prediction, probe selection to top-k gating and active feature acquisition, repair to BeliefBank/ConCoRD (symbolic
solvers, given relations), self-training and Learning without Forgetting, and asking to active learning and its sampling
bias. Sources **[abstract]** from searches recorded in the section below; implications **[derived]**.

2026-11-05: [learned consistency critic](learned-consistency-critic-notes.md)
records the proposed operator-output monitor and offline encoder repair.
SPEN and confidence calibration are **[abstract]** analogues; limits of pair-only
inputs, anchor preservation and positive-only energy training are **[derived]**.
Masked conditional prediction is an untested alternative. No experiment run.

2026-11-05: [equality goal analysis](equality-goal-analysis.md) separates learned
pair classification from geometric alignment and numerical substitutability.
Implementation implications are **[derived]**, v2 observations **[read: local
results]**, and Khosla et al.'s supervised contrastive learning **[abstract]**.
Reader diagnostics and alignment controls are proposals, not tested remedies.
No new contract or training run.

2026-11-04: [shared output v1 contract](shared-output-v1-contract.md) (draft) maps a query
encoder with one shared candidate scorer to 1-N knowledge-graph scoring (ConvE), cross-encoders
and energy-based scoring, next-item scoring to contrastive predictive coding, abstention to
selective classification and open-set rejection, and naming-only transfer to acquired
equivalence and SCAN's add-primitive split. All sources are **[familiar]**; no new search was
run. The prediction that a shared scorer alone does not make a name substitutable is
**[derived]**. Section below.

2026-11-04: [shared relational expression interface](relational-expression-core-design.md)
maps the existing tasks to relational queries and distinguishes learned grounding
from supplied inverse/composition rules. miniKanren's project introduction is
**[read]**; λProlog's project search summary and the LTN, Neural Theorem Provers,
and TensorLog abstracts are **[abstract]**. Finite-query semantics and cost bounds
are **[derived]**; improved transfer/retention through shared scoring is
**[analogy]**, not an established result. The note proposes an unchanged-comparator
baseline before a naming-only transfer contract. No training was run.

2026-11-04: [mathematical analysis of the relearning loss](relearning-loss-analysis-v1.md)
derives the distance-loss gradients, tests scale invariance counterexamples, and
proposes a local geometry-constrained update. NormFace is **[abstract]** and OGD
is **[read: abstract and section 3 excerpt]**; transfer to this architecture is
**[analogy]**, not an established remedy. Deterministic toy checks and their
separate computation receipt accompany the derivations. No training was run.

2026-11-03: [general frozen encoder](general-frozen-encoder.md) records Baradad et al. 2021, Asano et al. 2019, Yosinski et al. 2014 and DINOv2 at **[abstract]** level on which training images give general features; a pretrained general encoder is named there as a cheaper alternative to test.

2026-11-03: [reading notes on memory through a learning encoder](natural-memory-prior-work.md) cover MoCo and SDC at **[read]** level, self-healing codes through a summarizing tool, and Expert Gate, Progressive Networks and REMIND at **[abstract]** level, for the [natural-image memory pilot](natural-memory-v1-pilot.md).

2026-11-01: [completed core versus language models](completed-core-versus-language-models.md)
compares the proposed system with documented dense, MoE and test-time-memory
model families. Llama 3, DeepSeek-V3, Titans and ATLAS are reviewed at
**[abstract]** level. Feature-level sparsity is distinguished from expert routing;
stable continual learning and modular reuse remain hypotheses, not established
advantages or novelty claims.

2026-11-01: [core generality, context and sensory features](core-generality-context-and-perception.md)
consolidates the exploratory discussion of code spaces, sparse readers,
counting specialization, grammar, geometric relations and perception. It links
the topic-specific theory and source reviews, records the user's context/memory
and feature-extraction observations, and distinguishes architectural possibility
from learned capability. Geometry and perception claims are task-sufficiency
arguments (**[derived]**), not a survey establishing solved perception. No new
experiment or architecture decision is recorded.

On 2026-10-29, [two-module graded expressivity analysis](two-module-graded-expressivity-analysis.md)
compared reciprocal quadratic modules with linear bottleneck networks, and
nonlinear block recurrence with ordinary RNNs and deep equilibrium models.
The affine compilation, equilibrium communication-rank bound, and finite-step
unrolling equivalence are **[derived]**. Hopfield (1984), abstract and model
introduction **[read]**, and Bai et al. (2019) **[abstract]** provide architectural
context; neither source establishes a benefit from inward-graded coupling.
The note records assumptions, proofs, primary links, cheaper alternatives and
theoretical costs; it makes no measured speed or learning claim.

On 2026-10-29, [conceptual instinct notes](conceptual-instinct-notes.md)
reviewed predictive-coding novelty detection, compatibility-energy learning,
amortized inference and BALD for the number-construction discussion. The notes
separate learned inconsistency detection from answer reliability and question
selection; the proposed mechanism is untested and is not a novelty claim.

On 2026-10-27, user-supplied readings by Rudra (2022), Morton (2012), and
Abbott–Zardini (2026) were reviewed in selected sections for the edge-algebra
discussion. [Detailed notes and reading scope](edge-algebra-notes.md) record
their complementary roles: efficient structured linear maps, compositional
tensor diagrams, and algebraic model construction/compilation. The notes
separate source findings from SRI-specific stateful-operator proposals.

Searches on 2026-10-26 covered GLOM, multi-view and multimodal predictive
coding, prospective configuration, equilibrium-propagation bias, predictive
coding as associative memory, coupled dictionary learning, representation
alignment and stitching, and critiques of importance-based continual learning.
No search found a published model combining all this project's ingredients,
which is not evidence of novelty.

A second round on 2026-10-26, for [correlated nuisance v1](correlated-nuisance-v1-contract.md),
covered early versus late fusion in multimodal learning, reduced-rank
regression under distribution shift, and spurious correlations in linear
regression, and re-checked Kamai et al. 2026 at its arXiv page.

Each claim below carries a tag:

- **[read]**: the cited section was read in the source;
- **[abstract]**: abstract, proceedings page or search summary only;
- **[familiar]**: a standard result stated from prior knowledge, not re-read
  for this survey;
- **[derived]**: derived for this project's model, not taken from a source;
- **[analogy]**: a structural resemblance, not an established result about
  this model.

Entries separate **shown** (what the source demonstrated), **differs** (how
this architecture differs) and **hypothesis** (what the project infers, still
untested).

## Fan-in pressure

2026-11-01: [grammar learning extension notes](grammar-learning-extension-notes.md)
derive the two-item history obstruction and a distinguishable-prefix memory lower
bound for typed brackets (**[derived]**). Primary abstracts on finite-precision
RNNs, self-attention limits, differentiable stacks, BLiMP and COGS are recorded
as **[abstract]**, with architecture differences explicit. Contextual state and
appropriate outputs are distinguished from optional structured memory and the
untested sparse-disruption hypothesis. No scaling or grammar-learning result
is claimed.

2026-11-01: [sparse-reader hypothesis properties](sparse-reader-hypothesis-properties.md)
derives the exact first-layer-sparse/two-ReLU reader form, dense containment,
nullspace and mask-matching rank tests, finite line-region bounds, a realizable
three-cycle, coordinate reparameterizations, parameter/mask counts and conditional
Lipschitz bounds (**[derived]**). Bartlett et al. (2019), Theorem 7 statement,
was **[read]** for general capacity upper bounds; Montufar et al. (2014) was
reviewed at **[abstract]** level. The note distinguishes fixed codes from learned
encoders and representability from optimizer preference; no checkpoint audit or
generalization certificate is claimed.

2026-11-01: [counting specialization and generalization](counting-specialization-generalization.md)
audits earlier ordinal heads versus current generic codes and counting-specific
evidence. It records **[abstract]** reviews of capacity bounds, PAC-Bayes,
multi-task bias learning, domain adaptation and random-label fitting. A finite
class bound, evidence-ambiguity test, code-collision obstruction and scalar-order
counterexample are **[derived]** with explicit assumptions. Proposed whole-task
holdouts are unrun; no generalization certificate is claimed.

2026-11-01: [code space versus sparse readers](code-space-reader-analysis.md)
separates representation accessibility from reader effects and their interaction.
Orthogonal-basis invariance of dense readouts and basis dependence of sparse
readouts are **[derived]**. Primary abstracts of dropout, disentanglement limits
and random features were reviewed (**[abstract]**); their relevance to this
network remains **[analogy]**. The note proposes frozen-code reader refits and
rotations before new code-family training, and records alternatives, confounds
and computation requirements. No new results or contract are claimed.

2026-10-30 user-supplied reading: [forget-and-relearn and iterated learning](forget-relearn-iterated-learning-notes.md)
records selected primary-source sections of Zhou et al. (2022), Kirby et al.
(2008), Ren et al. (2020), and Li and Bowling (2019). This supplies established
context missing from the reset interpretation. Immediate robustness, recovery
speed and retained-encoder adaptation are distinct hypotheses. A simple
attenuation/recovery recurrence is **[derived]** under fixed-mode assumptions;
neither it nor the cited papers guarantees this network's transfer. Reading
scope, differences, cheaper controls and the limit of old-task relearning
during a form-free delay are recorded in the note.

2026-10-30 after reset controls: [code accessibility under changing readers](rigl-after-reset-analysis.md)
withdraws the P-centered explanation and distinguishes distributed scalar codes
from coordinate-concentrated wiring. The single-coordinate affine-risk identity
is **[derived]**; faster readout relearning is an untested hypothesis. Random
rewiring's substantial transfer does not establish equivalence to RigL, and
static unit-removal failure does not rule out dynamic attrition interactions.

2026-10-30 after timing: [RigL resets and predictor attrition](rigl-after-timing-analysis.md)
revises the coordinate-choice explanation following the failed timing controls.
It derives k=1's gradient-conditioned resets and a condition for global ReLU
inactivity, and audits all ten final RigL checkpoints. Selective forgetting and
predictor simplification remain hypotheses; final structural inactivity does
not identify the cause of transfer. Proposed locus/reset controls are not yet
frozen contracts or new runs.

2026-10-30 revision review: [decaying-reader theory](decaying-readers-theory.md)
supersedes external-store critiques for proposal revision `217701a`. It derives
the decay filter, a positive slow/fast handoff result and its timescale,
functional-forgetting conditions, a shared-ReLU rescaling loophole, and a
conditional-expectation limit for proposed internal replay. Fast-weight,
L2-SP and decoupled-decay abstracts were checked. It also corrects fixed75's
residual units: they were randomly sparse, not dense. Proofs are conditional,
with separate fixed-fixture checks and computation receipts; no neural
consolidation or transfer improvement is newly established.

2026-10-30 mathematical follow-up: [transfer and retention theory](fan-in-memory-theory.md)
gives conditional proofs for grounded-graph identifiability and sharp resistance
bounds, functional-bypass margins, scale-invariant quadratic growth, optimal-design
memory scores, quadratic interference and finite binding information. All are
**[derived]**, with numerical identity checks and separate computation receipts.
Graph Gaussian fields (Zhu et al.), optimal design (Lu and Pong), and GEM provide
established context; reading scopes and limits are recorded in the note. The
grounded scalar model is a stronger assumption than the pilot's generic readers,
not an established description of their learned dynamics.

2026-10-30 follow-up: [fan-in and limited-memory analytical review](fan-in-memory-analysis.md)
records the fixed-coordinate replication and reviews the planned decaying store.
The reader derivative restriction, k=1's constant full reconsideration rate,
FIFO replay-age law and retrieval/training separation are **[derived]** from
local code and stated assumptions. Adaptive alignment is a hypothesis, not an
identified mechanism. RigL, tiny replay, kNN-LM and grokking abstracts were
checked; selected sections of Kumaran et al. (2016) were read. The note separates
their findings from predictions for this network and identifies replay-refresh,
withheld-label and delay-protocol ambiguities before a memory contract is frozen.

2026-10-29: design review for the
[fan-in pressure proposal](fan-in-pressure-proposal.md), which replaced a
bounded learnable locality proposal the same day. Sources opened directly:
the Conv1d operator documentation and the four paper abstracts below. This
is a targeted component review, not a novelty search. The first number-network
study uses fixed random fan-in limits; the locality entries below bear on its
deferred ordered-input variant.

- **Fan-in limit as pressure [hypothesis].** A fan-in-limited network is a
  special case of the dense one **[derived]**, so the claim is about what
  training finds, not what can be represented. A dense layer can set weights
  to zero but has no reason to. Pruning, sparse-training and random-sparsity
  results **[familiar; not read today]** show sparse networks matching dense
  accuracy at moderate sparsity; none known to us shows better systematic
  transfer. The expected outcome is therefore no gain, with reader limits the
  likeliest exception. DropConnect, L1 and prune-after-training are the
  stage-2 controls for random, soft and late pressure.

- **Convolution and local connectivity.**
  [PyTorch Conv1d](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Conv1d.html)
  **[read: operator definition]** applies a shared kernel across positions.
  Untied local weights are a locally connected layer **[familiar]**. The
  proposal instead learns static per-unit sampling positions within hard
  intervals. Locality alone is not convolution **[derived]**. Ordinary
  convolution and full-window untied local weights are required controls.
- **Learned kernel positions.**
  [Khalfaoui-Hassani, Pellegrini and Masquelier, DCLS: beyond bilinear interpolation (2023)](https://arxiv.org/abs/2306.00817)
  **[abstract]** learns the positions of a convolution kernel's nonzero
  elements by interpolation; the original bilinear version sees only the
  nearest sites, and longer-range (Gaussian) interpolation improves
  ImageNet-1k classification. This is the closest established mechanism.
  It differs in tied weights and 2D tasks. With linear interpolation,
  position gradients see only adjacent sites **[derived]**, so small
  learned displacements are the expected outcome.
- **Learned sparse connectivity.**
  [Evci et al., Rigging the Lottery (ICML 2020)](https://arxiv.org/abs/1911.11134)
  **[abstract]** trains sparse networks at fixed density, updating topology
  by magnitude and occasional gradients, and reports better accuracy per
  training cost than earlier sparse methods. Magnitude pruning with
  fine-tuning and sparse evolutionary training are established
  alternatives **[familiar]**. At an equal edge budget the candidate and a
  pruned full window have the same compiled family **[derived]**, so the
  pruned window is the decisive control.
- **One shared coordinate read by every relation** (added 2026-10-30, for the
  fan-in pilot's fixed-coordinate arm). This is the accumulator or mental-number-line
  account of magnitude (Gallistel and Gelman; Dehaene) **[familiar]**, and in learning
  terms a one-dimensional bottleneck or ordinal latent score **[familiar]**. Predicts
  alignment of the code on one axis, at a cost to tasks that need other axes. It is
  also the form of the linear `larger` head the project removed **[derived]**.
- **Gradual constraints** (added 2026-10-30, for the timing arms). Curriculum and
  continuation methods (Bengio et al. 2009) and gradual pruning schedules (Zhu and Gupta
  2017) **[familiar]** impose a constraint progressively. They predict that what is learned
  early is kept better than under a constraint present from the start. Neither speaks to
  transfer.
- **Learned sampling.**
  [Dai et al., Deformable Convolutional Networks (2017)](https://arxiv.org/abs/1703.06211)
  **[abstract]** learns sampling offsets from task supervision and reports
  improved detection/segmentation. The proposed bounded static sampling is
  related **[analogy]**, but differs in bounds, unit-specific parameters and
  scalar shrinking layers. Those vision results do not predict a gain here.
- **Differentiable spatial transformation.**
  [Jaderberg et al., Spatial Transformer Networks (2015)](https://arxiv.org/abs/1506.02025)
  **[abstract]** learns input-conditioned transformations and reports
  invariance to several transformation families. The proposal uses static
  positions shared across examples, so it cannot claim that per-example
  adaptation **[derived]**. Differentiable sampling is the connection
  **[analogy]**, not equivalent inference or an equivalent estimator.
- **Earlier project evidence [read: local analysis/results].**
  [Locality adaptation analysis](locality-adaptation-analysis.md) proves
  linear approximation gaps and limits of phase adaptation.
  [V2](locality-adaptation-v2-results.md) recovered shifted structure but
  missed its joint criterion through aligned reconstruction noninferiority,
  with substantial selection cost. This motivates explicit sample-budget
  and cost comparisons; it does not validate nonlinear learned neighborhoods.
- **Predictions and failure modes [derived].** Fixed learned interpolation
  can be compiled into sparse weighted edges. A linear stack remains affine;
  bounded paths cannot access excluded information. Smaller dimensionality
  alone neither bounds information in bits nor ensures nuisance removal.
  Meaningful ordering, predictive supervision, nonlinear responses and
  transfer measurements are distinct obligations. Saturated location
  parameters, coincident samples and boundary loss require diagnostics.

The proposed contribution is an internal test of whether limiting how many
units each unit combines arranges the shared code.
No novelty or efficiency advantage is established. Pruned full local
windows, ordinary CNNs, fixed local layers, dynamic sparse training and
dense bottlenecks are cheaper or simpler alternatives whose costs must be
measured rather than assumed.

2026-11-15, for [split code pressure v1](set-split-pressure-v1.md) (fan-in limits on shared relation operators).
Three standard searches: sparse and block-structured relation matrices in knowledge-graph embedding; RigL's
schedule; memory reset and mechanism sparsity.

- **[search summary]** Structured relation operators are used to save parameters, not to press on entity codes:
  block-diagonal orthogonal relations with matrix entities
  ([Zhu and Shimodaira 2024](https://arxiv.org/abs/2401.05967)), block-circulant relation matrices
  ([BlockHolE, 2019](https://arxiv.org/abs/1909.01567)), and diagonal relations (DistMult, ComplEx). No source
  was found that limits operator fan-in so that codes of separate graphs come to agree. Differs: single graphs,
  link prediction, no per-context tables. "Not found" is a statement about these searches.
- **[abstract and search summary]** RigL ([Evci et al. 2020](https://arxiv.org/abs/1911.11134)): at fixed
  intervals drop a share of live connections by magnitude and open as many closed ones by gradient magnitude;
  a decaying share works best. The stopping point at 75% of training is from a secondary summary and from this
  project's earlier settings, not confirmed in the paper's text.
- **[familiar]** Mechanism sparsity as a route to identifying latent factors up to permutation (Lachapelle et
  al. 2022). Not read; the search returned nothing on it.
- **Hypothesis the project draws [analogy]:** narrow operators that are also moved may favour axis-aligned codes
  shared across contexts, as narrow moved readers did for one scalar factor. Untested before the run.

## Where this project sits

- The energy is a positive-definite quadratic in the activities. It defines a
  Gaussian over activities given parameters, and exact masked completion is
  that Gaussian's conditional mean [derived].
- The clamped-energy update has the same local form as the predictive coding
  learning rule [familiar]. That is a similarity of update equations, not an
  equivalence of statistical estimators. The normalized negative
  log-likelihood is E − ½ log det Q up to constants, and Q depends on the
  parameters, so minimizing clamped E is not maximum likelihood. Marginal
  likelihood over latents would add further terms [derived].
- The fixture is not Gaussian: it has discrete structure identities and
  uniform amplitudes [derived].
- **Hypothesis:** the combination of role-free modules, learned translations at
  several levels and purely local learning is less explored than each part.
  GLOM is the nearest conceptual neighbour [analogy].

## Energy, inference and learning rules

- **Predictive coding networks.**
  - Shown: hierarchical generative models whose activities settle by
    descending summed squared prediction errors, with local error × activity
    weight updates. Rao & Ballard 1999; Whittington & Bogacz 2017 [familiar].
    A 2024 [tutorial and survey](https://arxiv.org/pdf/2407.04117) frames them
    as latent-variable models trained by EM-like alternation [abstract]. See
    also [Millidge et al., IJCAI 2022](https://www.ijcai.org/proceedings/2022/0774.pdf)
    [abstract].
  - Differs: those models are usually single-stream, directed and generative.
    Here the energy also has symmetric translation terms between modules, and
    learning uses the clamped energy rather than a normalized likelihood.
- **Factor analysis, probabilistic PCA and probabilistic CCA.**
  - Shown: maximum-likelihood linear Gaussian latent models with closed-form or
    EM solutions for one view ([Tipping & Bishop 1999](https://www.microsoft.com/en-us/research/publication/probabilistic-principal-component-analysis/)
    [abstract]) and two views ([Bach & Jordan 2005](https://people.eecs.berkeley.edu/~jordan/papers/688.pdf)
    [familiar]). Latents are identified only up to an invertible transform, or
    a rotation under an isotropic prior [familiar].
  - Differs: these are statistical estimators. This project's training
    procedure is not shown to be equivalent to any of them.
  - Use: relevant **comparators** for multi-view linear data, not equivalents.
- **Prospective configuration.**
  - Shown: settling activities before plasticity is argued to reduce
    interference and help in online, few-shot and continual settings
    (Song et al., *Nature Neuroscience* 2024: [author manuscript](https://www.mrcbndu.ox.ac.uk/sites/default/files/uploads/PMC7615830.pdf),
    [Oxford summary](https://www.ox.ac.uk/news/2024-01-03-new-research-shows-way-brain-learns-different-and-better-way-artificial-intelligence);
    [Millidge et al., ICLR 2023](https://arxiv.org/pdf/2207.12316)) [abstract].
  - Differs: those comparisons are with backpropagation on supervised tasks,
    not with an equilibrium-propagation masked loss on module completion.
  - Hypothesis: the clamped-energy rule's advantage in local contrastive v1 may
    be related. That is context, not an established explanation. The classic
    generative-versus-discriminative small-sample result (Ng & Jordan 2002)
    [familiar] is likewise context only.
- **Equilibrium propagation.**
  - Shown: the two-phase rule is EP (Scellier & Bengio 2017), a descendant of
    contrastive Hebbian learning (Movellan 1991) [familiar]. Finite nudging
    biases the gradient estimate, and symmetric ± nudging reduces the bias
    ([Laborieux et al. 2021](https://arxiv.org/pdf/2006.03824)) [abstract].
    Holomorphic EP removes finite-nudge bias in principle, while weight
    asymmetry remains a separate obstacle ([Zenke lab, ICLR 2024](https://zenkelab.org/?p=1864))
    [abstract]. EP has trained predictive coding networks on ImageNet
    ([2026 preprint](https://arxiv.org/pdf/2606.03584)) [abstract; not verified].
  - Differs: none material. Local contrastive v1 used symmetric EP.
  - Note: the finite-β deviation in local contrastive v1's verification is
    consistent with this known bias [derived from that run].
- **Bidirectional predictive coding.**
  - Shown: one energy supporting generative and discriminative inference,
    with reported gains on multimodal learning and inference with missing
    information ([Oliviers, Tang & Bogacz, ICLR 2026](https://arxiv.org/abs/2505.23415))
    [abstract].
  - Hypothesis: a candidate established alternative for the energy versus
    masked-prediction objective question.
- **Associative memory by predictive coding.**
  - Shown: retrieval of stored items from partial or corrupted inputs by
    energy minimization; the fully connected version is reported not to
    generalize to unseen complex images ([Salvatori et al., NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/1fb36c4ccf88f7e67ead155496f02338-Abstract.html))
    [abstract].
  - Differs: single network and memorization of items. Here, whole-module
    masks on held-out variations.

## Modules, coupling and translations

- **GLOM** ([Hinton 2021](https://arxiv.org/pdf/2102.12627)).
  - Shown, as a proposal: columns with several levels, and attention-weighted
    averaging between columns at the same level to form "islands of agreement"
    [abstract]. Implementations struggle to obtain reliable agreement, and a
    contrastive agreement term is proposed in response ([Zeng et al., ICCV 2025](https://mlanthology.org/iccv/2025/zeng2025iccv-agreement/))
    [abstract]. See also [testing GLOM on ambiguous parts](https://arxiv.org/pdf/2211.16564)
    and an [unofficial implementation](https://github.com/lucidrains/glom-pytorch).
  - Differs: GLOM columns share weights and interact by near-identity
    averaging over spatial positions. Here, modules have private codes and
    learned translations per edge and layer, with quadratic coupling.
  - Hypothesis: agreement between independently coded modules may not emerge
    under identity coupling. GLOM's difficulty does not predict this project's
    F/O/L ranking; it motivates testing it.
- **Coupled and semi-coupled dictionary learning.**
  - Shown: coupled dictionary pairs for two domains. Early versions force
    identical codes (Yang et al. 2010) [familiar]. Semi-coupled versions learn
    a linear map between codes (Wang et al., CVPR 2012) [familiar], motivated by
    the limits of identical codes. Later versions learn map and dictionaries
    jointly ([cross-domain example](https://arxiv.org/pdf/2101.02362);
    [Huang & Wang, ICCV 2013](https://openaccess.thecvf.com/content_iccv_2013/papers/Huang_Coupled_Dictionary_and_2013_ICCV_paper.pdf))
    [abstract].
  - Differs: two domains, sparse codes, non-local alternating optimization.
  - Hypothesis: the closest established analogue of fixed versus learned
    translations [analogy].
- **Representation alignment and model stitching.**
  - Shown: orthogonal (Procrustes) and affine maps between learned
    representations are compared routinely. Orthogonal maps preserve geometry;
    unconstrained maps fit better but can distort it; CCA-like maps can beat
    strict isometry for retrieval ([multi-way alignment, ICML 2026](https://arxiv.org/pdf/2602.06205);
    [stitcher families, 2026](https://arxiv.org/pdf/2601.21568)) [abstract].
    Hyperalignment aligns brain representations with Procrustes rotations
    (Haxby et al. 2011) [familiar].
  - Differs: post-hoc alignment of trained networks, fitted globally. Here the
    map is learned locally, online, while the modules learn.
  - Hypothesis: the rotation-only (O) mode is a local, online analogue of
    Procrustes alignment [analogy].
- **Multimodal predictive coding and shared latents.**
  - Shown: a shared top layer predicting visual and tactile hierarchies
    ([MuPNet, 2019](https://arxiv.org/pdf/1909.07201)) [abstract]. Shared and
    private latents in multimodal VAEs ([2024](https://arxiv.org/pdf/2403.06338))
    [abstract]. Multimodal deep Boltzmann machines (Srivastava & Salakhutdinov
    2012) and cross-stitch networks (Misra et al. 2016) [familiar].
  - Differs: designated modalities with a shared latent or learned mixing,
    trained non-locally, except MuPNet's predictive-coding updates.
  - Hypothesis: inner-only coupling resembles a shared top latent [analogy].
- **Cross-prediction versus alignment.**
  - Shown: in a linear spiked model, cross-modal alignment fails under strongly
    correlated cross-modal nuisance, and cross-prediction depends on
    source-modality quality. The paper gives a phase diagram of regimes where
    alignment, prediction, both or neither recover the signal, and reports
    support in nonlinear experiments ([Kamai et al. 2026](https://arxiv.org/abs/2606.11190))
    [abstract].
  - Differs: objectives for learned encoders, not local energy learning.
  - Hypothesis: the current fixture's nuisance is independent across modules,
    so a correlated-nuisance fixture is a cheap, theory-guided way to make
    objectives differ.
- **Early, intermediate and late fusion.**
  - Shown: multimodal surveys classify fusion as early (feature level), late
    (decision level) or hybrid and intermediate, and report trade-offs
    rather than a general ranking. Early fusion captures low-level
    interactions; late fusion tolerates missing modalities
    ([Baltrušaitis et al. 2017](https://arxiv.org/pdf/1705.09406);
    [Zhang et al. 2019](https://arxiv.org/pdf/1911.03977);
    [biomedical intermediate-fusion review, 2024](https://arxiv.org/abs/2408.02686))
    [abstract].
  - Differs: designated modalities trained end to end, and fusion is a
    combination step, not symmetric coupling at several layers.
  - Hypothesis: uniform versus inner coupling resembles early versus late
    fusion [analogy]. The surveys do not predict which wins here.
- **Rank constraints and spurious correlation.**
  - Shown: reduced-rank regression constrains a multivariate predictor's rank
    (Izenman 1975) [familiar]. Anchor regularization has been added to it for
    out-of-distribution robustness ([Durand et al., AISTATS 2025](https://proceedings.mlr.press/v258/durand25a.html))
    [abstract]. Invariant risk minimization (Arjovsky et al. 2019) and anchor
    regression (Rothenhäusler et al. 2021) target correlations that do not
    persist across environments [familiar]. In high-dimensional ridge
    regression, learned spurious correlation and in-distribution loss trade
    off, and the loss-minimizing regularization lies where learned spurious
    correlation is increasing ([Bombari & Mondelli 2025](https://arxiv.org/abs/2502.01347))
    [abstract].
  - Differs: estimators with explicit targets and, for invariance methods,
    environment labels. Here, local energy learning without environment
    labels.
  - Hypothesis: inner-only coupling acts like a rank-2 channel per module.
    It should filter nuisance only while signal dominates predictable
    variance [derived]; tested in correlated nuisance v1.
- **Thousand Brains / Monty.**
  - Shown: learning modules vote laterally on object identity and pose to
    reach consensus without a strict hierarchy ([Thousand-Brains systems, 2025](https://arxiv.org/pdf/2507.04494);
    [project overview](https://arxiv.org/pdf/2412.18354)) [abstract].
  - Differs: votes are discrete hypotheses with evidence, not continuous
    learned translations.

## Continual learning and consolidation

The [continuous-learning notes](continuous-learning-notes.md) record the
2026-10-27 reading on representation sharing versus interference (Holton et al.),
hybrid predictive coding, wake–sleep, generative replay, eligibility traces and
streaming learning components. Each entry separates reading depth, published
evidence, differences from SRI and untested program implications. The central
distinction is between making inference cheap and deciding which knowledge
to share or preserve; neither mechanism supplies the other automatically.

- **Synaptic Intelligence** ([Zenke, Poole & Ganguli 2017](https://arxiv.org/pdf/1703.04200)).
  - Shown [read, Section 3]: importance ω_k accumulates −g_k θ'_k along the
    trajectory. Ω_k = Σ ω_k / ((Δ_k)² + ξ) is updated at task ends. Protection
    is a **quadratic surrogate penalty** c Σ_k Ω_k (θ̃_k − θ_k)², which anchors
    parameters to their values at the end of the previous task.
  - Differs: local contrastive v1's arm 8 used an SI-**inspired** importance
    estimate to **scale post-Adam updates** by 1/(1 + λΩ). It has no anchor
    penalty, so it reduces plasticity rather than pulling parameters back.
    These are materially different protection mechanisms, and arm 8 was not a
    test of SI.
- **Evidence on importance regularizers.**
  - Shown [read, Appendix G.1 of [Bricken et al., ICLR 2023](https://arxiv.org/html/2303.11934v1)]:
    Hsu et al. 2018 reported that EWC, MAS and SI catastrophically forget
    class-incremental Split MNIST, and tuning the loss coefficient alone did not
    help EWC or SI. Bricken et al. traced this to models reaching 100% accuracy
    per split, which leaves no gradient for importance estimation. Scaling
    logits by β < 1 when estimating importance raised validation accuracy
    from 19.8% to 63.2% for EWC and from 19.7% to 35.8% for SI (L2 baseline
    36.8%). Their Split CIFAR10 results show the same pattern.
  - Shown: SI's link to the Fisher information, and its performance, are
    attributed to a previously unrecognized bias ([Benzing, AISTATS 2022](https://proceedings.mlr.press/v151/benzing22a.html))
    [abstract]. Training regimes that widen minima, through learning-rate
    decay, dropout and batch size, are reported to outperform other baselines
    ([Mirzadeh et al., NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/file/518a38cc9a0173d0b2dc088166981cf8-Paper.pdf))
    [abstract].
  - Hypothesis: importance estimates can fail for identifiable reasons, such as
    vanishing gradients, and can be repaired. Simple slowing is a strong
    baseline. Local contrastive v1's result, where uniform slowing beat
    importance-scaled updates, is consistent with this, but its variant
    differs from SI. Further work should implement the anchor-penalty form,
    check whether importance estimates are starved of gradient, and use
    movement-matched controls.
- **Replay and sleep.** Complementary learning systems (McClelland et al.
  1995), wake-sleep (Hinton et al. 1995) and generative replay [familiar].
  [Foundations](foundations.md) commits to dreaming without a replay store,
  which places it in the generative-replay family. That family is not yet
  reviewed here.
- **Limited, decaying memory** (2026-10-30). The [limited-memory proposal](limited-memory-proposal.md#prior-work-and-expected-limits)
  places memory in the network's dense reader units, with weights that decay. It
  reviews fast and slow weights (Hinton and Plaut 1987; Ba et al. 2016, familiar),
  complementary learning systems, small episodic replay memories
  ([Chaudhry et al. 2019](https://arxiv.org/abs/1902.10486), abstract), nearest-neighbour
  memory beside a network ([Khandelwal et al. 2020](https://arxiv.org/abs/1911.00172),
  abstract) and generalization after memorization
  ([Power et al. 2022](https://arxiv.org/abs/2201.02177), abstract).

## Results that bear on this survey

- [Clamped-energy ablation v1](clamped-energy-ablation-v1-results.md):
  - The [derived] gauge prediction held. Inner-family fixed and rotation-only
    translations were indistinguishable, with no W/V clipping in that family.
  - The project hypothesis drawn from coupled dictionary learning and GLOM,
    that fixed identity coupling fails where codes are private, was
    consistent with the result. Uniform coupling with fixed identity
    translations failed at every budget, but that condition fixes all
    coupled layers, so the outer layer was not isolated.
  - Rotation-only alignment came within 1.31× of free translations, in line
    with the stitching literature's finding that isometries do much of the
    work [analogy]. The free translations kept unit gain on the pattern span
    and contracted nuisance directions, which resembles the regression-like
    maps of semi-coupled dictionary learning more than a pure rotation
    [analogy; post-hoc].

- [Correlated nuisance v1](correlated-nuisance-v1-results.md):
  - Inner-only coupling filtered weak correlated nuisance. In the strong
    regime its nuisance gain rose, the direction the variance-ranking
    hypothesis expects, but those conditions did not learn, so this is
    descriptive only. The inner channel did not behave like rank-2
    regression, which transmitted in the weak regime. A derived post-hoc
    explanation accounts for the comparator (it ranks centered variance);
    it does not establish how the energy objective selects directions.
  - Consistent with the fusion surveys' "trade-offs, not a ranking": the
    late-fusion-like inner channel was robust to the correlation shift but
    lost signal; the early-fusion-like surface channel was accurate in
    distribution and transmitted the shifted correlation [analogy].
  - As in the spurious-correlation literature, the learners that fit best
    in distribution absorbed the most non-persistent correlation.

- [Inner-channel diagnostic v1](inner-channel-diagnostic-v1-results.md):
  uncentered reduced-rank regression filtered weak correlated nuisance and
  kept the signal, as derived from second-moment ranking, while the
  centered version transmitted. The rank constraint itself is therefore not
  what costs inner coupling its signal. As in local contrastive v1, the
  exact masked-completion objective did not beat clamped energy.

- [Prior-strength training v1](prior-strength-training-v1-results.md):
  the activity priors play the role of the latent prior in factor analysis
  and probabilistic PCA, and their shrinkage behaved as ridge-like
  posterior shrinkage would predict. Weakening them restored completion
  gain without the weights drifting in scale, with weight decay as the
  remaining scale anchor.

## Relational abstraction and cross-domain transfer

Search record, 2026-10-26: searched MDP homomorphisms (Ravindran/Barto),
learning abstract models for transfer, Tolman-Eichenbaum structural
generalization, and bisimulation representations. Sources below inform the
[learning proposal](relational-abstraction-learning-proposal.md); this is a
targeted starting review, not a novelty survey.

- **MDP homomorphisms and learned abstraction.**
  - Shown: the [originator's research overview](https://www.cse.iitm.ac.in/~ravi/research-themes/mdp-homomorphisms/)
    describes homomorphisms as a framework for abstraction and transfer
    [read, overview]. [Online Abstraction with MDP Homomorphisms](https://arxiv.org/abs/1811.12929)
    reports a learned abstraction approach [abstract].
  - Differs: our initial fixture is a deterministic transition system with
    observable outcomes, without policy optimization or a claim of full MDP
    homomorphism learning.
  - Hypothesis: state/action mappings that preserve outcomes and transitions
    provide an operational target for SRI abstraction [analogy].
- **Tolman-Eichenbaum Machine (TEM).**
  - Shown: [Whittington et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/)
    learns shared graph structure across sensory remappings and uses it for
    prediction of unseen relationships [read, Results: Spatial and Relational
    Inferences; high-level algorithmic description].
  - Differs: TEM has architectural factorization of structural and sensory
    variables; it is not this project's local quotient learner. Its relation
    types have consistent meanings, whereas the proposal also tests learning
    action correspondence.
  - Hypothesis: separate structure from sensory bindings as a strong comparator
    [analogy]. This source also shows why prediction versus understanding is
    too strong a dichotomy: predictive training can support structural transfer
    [read, same sections].
- **Bisimulation and its limits.**
  - Shown: [Zhang et al. 2021](https://arxiv.org/abs/2006.10742) reports control
    representations invariant to distractors without pixel reconstruction
    [abstract]. [Zang et al. 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5a1667459d0cdeb2fe6b2f0dffc5cb9d-Abstract-Conference.html)
    identifies missing transitions as harmful for offline bisimulation
    estimation [abstract].
  - Differs: reward-based continuous control versus small observable transition
    systems with a declared outcome-query family.
  - Hypothesis: preserve distinguishing outcomes and audit coverage rather than
    treating unobserved transitions as agreement [analogy]. A constant map
    satisfies composition alone; observable consequences must rule it out
    [derived].
- **Cheaper alternatives and predictable results.**
  - Finite-state partition refinement and MDL/state merging are established
    reference families [familiar; implementation-specific primary-source review
    remains required before freezing]. Complete exact tables can be checked
    directly; doing so is a feasibility control, not evidence of learned
    abstraction [derived].
  - Arbitrary renaming can leave several equally valid alignments. Without
    calibration evidence distinguishing them, unique named-output transfer is
    unidentifiable [derived]. Evaluate modulo those symmetries or supply measured
    calibration equally to every arm.
  - The proposed contribution is an internal test of discovered behavioral
    reduction and transfer. Novelty, sleep-specific benefit, and an advantage
    over ordinary predictive model transfer remain unestablished.

## Linear action-conditioned dynamics and transfer

Search record, 2026-10-26, for the linear fixture of the revised
[relational proposal](relational-abstraction-learning-proposal.md): searched
joint learning of multiple linear systems, switched linear system
identification, Ho-Kalman/subspace identification finite-sample analysis, DMD
with control, Embed to Control, multi-step prediction training, provable
multi-task linear representation learning, and transfer across observation
spaces with shared latent dynamics. Targeted starting review, not a novelty
survey. Derived checks for the rotation-and-reflection pair were run as short
numerical scripts during this review and are not stored.

- **Linear system identification up to similarity.**
  - Shown: Ho-Kalman and subspace methods recover a state-space realization
    only up to an invertible state transformation [familiar]. Recent
    finite-sample analyses state their realization bounds up to similarity,
    and [He et al. 2025](https://arxiv.org/abs/2501.16639) bound open-loop
    MOESP/CVA-type estimates [abstract]. [Finite Sample Analysis of System Poles for Ho-Kalman Algorithm](https://arxiv.org/abs/2503.16331)
    reports that accurate pole estimation from Ho-Kalman can need sample sizes
    growing super-polynomially in the state-to-output dimension ratio
    [abstract].
  - Differs: single systems with known inputs, not several renderings of
    shared dynamics.
  - Hypothesis: evaluate learned dynamics only modulo one basis change shared
    by all actions, as the proposal already requires [familiar]. A target-only
    subspace method is a cheap direct baseline [familiar].
- **Joint learning of systems with shared structure.**
  - Shown: [Modi et al. 2024](https://arxiv.org/abs/2112.10955) model fully
    observed VAR(1) transition matrices as system-specific combinations of
    shared unknown basis matrices and prove that pooling improves estimation
    when the basis count is small relative to both d² and the number of
    systems. Misspecification erodes the gain, sharply so for unit-eigenvalue
    systems, and in their simulations the joint estimator does worse than
    individual ones when every system is misspecified [read, Sections 2-5].
  - Differs: the shared object there is the transition operator in fixed,
    observed coordinates. Here each domain has its own rendering and nuisance,
    so the target must also learn an encoder.
  - Hypothesis: broken-structure targets are the misspecified case; expect
    negative transfer there, worst with norm-preserving operators [analogy].
- **Provable representation transfer.**
  - Shown: with a shared k-dimensional linear representation,
    [Du et al. 2021](https://arxiv.org/abs/2002.09434) bound target risk by
    O(dk/(n₁T) + k/n₂), against O(d/n₂) without source tasks [abstract].
    [Tripuraneni et al. 2021](https://arxiv.org/abs/2002.11684) give
    estimators, lower bounds and a bias-variance analysis of transferring an
    imperfect representation [abstract].
  - Differs: there the representation is shared and the task head is new.
    Here the dynamics are shared and the encoder is new, so the roles are
    reversed.
  - Hypothesis: source benefit scales with the target parameters that
    transfer removes, and shrinks as the calibration budget grows [analogy;
    see the derived count below].
- **Action-conditioned linear latent models.**
  - Shown: [DMD with control](https://arxiv.org/abs/1409.6358) fits
    x' = Ax + Bu, separating unforced dynamics from additive actuation
    [abstract]. [Embed to Control](https://arxiv.org/abs/1506.07365) learns an
    encoder into a latent space with locally linear, action-conditioned
    dynamics and reports long-horizon prediction from images [abstract].
    Switched-linear identification alternates between per-mode models and
    mode assignment, for example [Lopes et al. 2023](https://repositorio.unb.br/handle/10482/47430),
    which keeps submodels in a common state basis [abstract].
  - Differs: modes are inferred there; here action identity is supplied.
    E2C is nonlinear and variational.
  - Hypothesis: additive control cannot make the transition matrix depend on
    the action. That matches the proposal's statement that an action
    indicator appended to a fixed linear map is insufficient, and it supports
    a bank of per-action operators in one shared coordinate system [derived].
- **Transfer across observation spaces.**
  - Shown: [Sun et al. 2022](https://arxiv.org/abs/2201.00248) transfer a
    latent dynamics model learned in a source task to a target task with a
    different observation space, as a regularizer on target representation
    learning, without an inter-task mapping [abstract].
  - Differs: reinforcement learning with a nonlinear encoder and reward.
  - Hypothesis: the closest published analogue of the proposal's frozen
    shared dynamics plus learned target binding; a strong conceptual
    comparator rather than one to implement [analogy].
- **Multi-step objectives.**
  - Shown: [Venkatraman et al. 2015](https://ojs.aaai.org/index.php/AAAI/article/view/9590)
    note that one-step training lets errors compound in rollout and shift the
    input distribution. Their DaD reuses training trajectories to correct
    multi-step errors, with a bound relating training to multi-step error
    [abstract]. Equation-error versus simulation-error fitting is the
    corresponding distinction in system identification [familiar].
  - Differs: their models are fitted predictors, not equilibrium modules.
  - Hypothesis: the proposal's multi-step predictive training control
    corresponds to simulation-error or DaD-style training. A structural
    consolidation rule that selects on multi-step error must beat it to claim
    anything beyond the objective [analogy].
- **What follows without running, for the direct linear references.**
  - With a rotation R (angle not 0 or π) and a reflection Q fixed, the target
    binding constraint E x' = F_a E x determines the encoder on the excited
    observation span up to a single scalar; with one rotation alone, a
    rotation-and-scale ambiguity remains (commutant dimension 1 against 2)
    [derived, numerically checked]. The outcome probe fixes the scalar.
  - R and Q have determinants +1 and −1, so no basis change maps one onto the
    other: swapping them is a behaviorally detectable scramble. Two rotations
    commute, so cannot test order [derived].
  - Effective target parameter counts, for 2-D latent state, 8-D observations
    and two actions: a target-only shared-encoder latent model has about 16 +
    8 − 4 = 20 (encoder, operators, minus the GL(2) gauge); frozen-dynamics
    transfer has about 16 − 1 = 15. Per-action reduced-rank and full linear
    maps have about 56 and 128. The source benefit over the best target-only
    latent model should therefore be modest at large budgets [derived,
    counting heuristic].
  - Norm-preserving operators do not damp errors. A perturbation ε in an
    estimated operator gives rollout error growing roughly linearly in
    horizon (about 1.1×10⁻³ at L = 1 and 8.6×10⁻² at L = 128 for ε = 10⁻³)
    [derived, numerically checked]. Transfer of exact source operators should
    therefore help most at small budgets and long horizons; choose budgets
    and horizons where the direct references predict a measurable gap.
  - Composing the population-optimal one-step map R F_a K, with
    Kx = E[z | x], inserts KR between transitions, while the oracle applies
    K once; on a draft world it keeps 0.73 of the oracle's gain at
    L = 128. One-step fitting is therefore not a long-horizon capacity test
    [derived, numerically checked].
  - For the three-module SRI window at prior 0.001 and κ = 1, each two-step
    window keeps about 0.983 of gain (about 0.34 after 128 steps), which a
    scalar rescaling of the translations removes. A constructed encoder
    rejects nuisance only with nuisance weights beyond the ±2 clip (relative
    leakage 0.14 at the clip) [derived, numerically checked; see the
    [relational linear preflight](relational-linear-preflight-v1-contract.md)
    and its draft-check script].

## Post-preflight originality review and GDL corrections

Search/review date: 2026-10-27. See the
[detailed review](relational-originality-review.md) for reading scope,
derivations, corrections to the GDL notes, and the revised research decision.
Searches covered multi-step prediction, latent-dynamics transfer, NRI,
time-warping gates, unitary recurrence, switching state-space models,
multiplicative transformation learning, Augerino, equilibrium models, and
local temporal credit assignment. This is a targeted overlap review, not
proof that no original SRI contribution is possible.

- **GDL representation theory** [read, current book Chapter 3, §3.6.10].
  [The authors' chapter](https://geometricdeeplearning.com/book/algebraicpriors.html)
  explains irreducible decomposition and Schur's lemma, including the real
  1/2/4-dimensional possibilities. Our joint alignment constraints are an
  application. This does not establish noisy finite-sample encoder recovery.
  Domain coarsening in [Chapter 4](https://geometricdeeplearning.com/book/geometricpriors.html)
  is distinct from reducing channel width [read, §4.4.4].
- **Multi-step prediction and latent transfer** [read, selected sections].
  [Venkatraman et al.](https://cdn.aaai.org/ojs/9590/9590-13-13118-1-2-20201228.pdf)
  explicitly contrast linear one-step and simulation objectives. [Sun et al.](https://arxiv.org/pdf/2201.00248)
  give a transferable-dynamics result under deterministic-transition and
  sufficient-representation assumptions (Theorem 8). These explain why the
  broad objectives are established, but do not prove success of our noisy
  fixture's estimator or local learning rule.
- **Inferred relation types** [read, NRI §§3–3.4].
  [Kipf et al.](https://proceedings.mlr.press/v80/kipf18a/kipf18a.pdf)
  infer latent edge types and use type-specific prediction functions. They
  train over multiple steps specifically to discourage ignoring relations.
  SRI's proposed equilibrium edge state differs in inference and objective;
  it is not a new relation-discovery capability merely because it is an
  energy variable. Switching linear regimes are also established:
  [Ghahramani and Hinton](https://www.cs.utoronto.ca/~hinton/absps/switch.html)
  [abstract].
- **Multiplicative transformation codes** [read, opening only].
  [Memisevic and Hinton 2010](https://www.cs.toronto.edu/~rfm/pubs/factored.pdf)
  use factored higher-order Boltzmann machines to represent transformations
  and demonstrate visual analogy. This is a close conceptual predecessor of
  content-independent relation codes. Their probabilistic estimator is not
  equated with SRI's quadratic-residual construction.
- **Gating** [read, §1].
  [Tallec and Ollivier](https://arxiv.org/pdf/1804.11188) derive gates from
  time transformations through a continuous-time model and discretization.
  Our two-quadratic weighted-average identity is elementary [derived], not
  an independent gating invention or an exact discrete time-warp theorem.
- **Local temporal learning is also an active established area.**
  The main text of both papers was later read for the
  [fixture assessment](relational-linear-fixture-assessment.md).
  - [Williams et al. 2026](https://proceedings.mlr.press/v306/williams26a.html)
    [read, main text]. In data-aligned linear RNNs, one-step tBPTT shares
    BPTT's fixed-point structure. RFLO's weight changes have rank at most
    the output dimension, and it converges more slowly.
  - [Potter and Rhodes 2026](https://arxiv.org/abs/2602.18131)
    [read, main text; preprint, appendix proofs not audited]. Standard tPC
    has one-step truncated credit. tPC-RTRL is local in space and time and
    matches BPTT on four tasks. Propagating inferred states during training
    worsens open-loop rollout.
  - Differs: tPC-RTRL's exactness is for a single-layer element-wise
    recurrence; its multilayer extension is layer-local and approximate
    (§5.5). Williams et al. study a single linear recurrence with no
    energy-based inference.
  - Hypothesis: they supply machinery and controls for local long-horizon
    learning. Neither is equivalent to SRI's procedure, and neither shows
    that SRI's coupled-module combination is redundant.
- **Cheap deductions** [derived, detailed in the review]: implicit-Euler
  errors equal (I+hH)^−t e_0; product errors telescope and can accumulate
  with horizon; one-step conditional prediction repeatedly inserts KR;
  the Sylvester residual inherits local singular-value stability away from
  zero normalization. None needs an experimental mechanism-discovery study.

**Research decision:** the preflight adds implementation-specific feasibility
and cost evidence. Before a further substantive run, specify a concrete
advantage over the closest established method, its constraints, and a minimal
falsifying test. The detailed review supersedes treating the GDL notes'
follow-up list as an originality-ranked research agenda.

## Number concept network

Search date: 2026-10-28. Starting point: the user-supplied *Number concept
network: design doc* (2026-10-28). Queries: “Trabelsi Deep Complex Networks
2018 arxiv”, “Wang Isola Understanding Contrastive Representation Learning
Alignment Uniformity 2020”, and “Locatello unsupervised disentanglement
impossible inductive biases 2019”; also opened Khosla et al. directly.
The [implementation specification](number-concept-network-v1-spec.md) records
the architecture, loss changes, data boundaries, controls and computation plan.
No experiment has been implemented or run for this entry.

- **Complex network components.** [Trabelsi et al., 2018,
  §§3.4, 3.6 and reported activation comparisons](https://arxiv.org/html/1705.09792v4)
  [read, selected sections]. Shown: complex network building blocks and
  initialization constructions; modReLU was not consistently competitive in
  their feed-forward experiments. Differs: no digit-to-dice one-anchor transfer
  experiment. Hypothesis: these components may implement a useful phase-coded
  succession representation here; feasibility must be measured. The spec uses
  the Rayleigh/uniform-phase construction described in §3.6, not the
  semi-unitary initialization used in that paper's experiments.
- **Supervised contrastive learning.** [Khosla et al., 2020](https://arxiv.org/abs/2004.11362)
  [abstract]. Shown: class labels support multiple positives and class-based
  contrastive training. Differs: here a query is transformed by a learned
  successor operator and positives belong to its assigned *target* class.
  Hypothesis: a successor-conditioned multi-positive variant avoids the
  original PDF's same-number false negatives [analogy; not a reproduction of
  the published method]. The PDF's prose says negatives are other numbers,
  but its single-positive batch formula does not enforce that [derived].
- **Alignment and uniformity.** [Wang & Isola, 2020](https://proceedings.mlr.press/v119/wang20k.html)
  [abstract]. Shown: an asymptotic analysis connects contrastive objectives
  with positive alignment and distributional uniformity. Differs: no theorem
  identifying a common coordinate system for independently trained modalities
  sharing a frozen successor. Hypothesis: contrastive separation can help
  prevent a useful solution from collapsing, but it does not prove semantic
  alignment or guarantee optimization avoids collapse [derived limitation].
- **Identifiability context.** [Locatello et al., 2019](https://proceedings.mlr.press/v97/locatello19a.html)
  [abstract]. Shown: unsupervised disentanglement requires assumptions about
  models/data; their empirical study also questions unsupervised model selection.
  Differs: this proposal has within-modality relation supervision and an anchor.
  Do not apply their impossibility result directly. The relevant warning about
  unacknowledged inductive biases is an analogy, not a proof for this model.

Project-specific deductions [derived, no experimental evidence]:

1. A diagonal unitary successor preserves each coordinate magnitude, so an
   exact orbit can encode distinct numbers entirely in phase. A magnitude-only
   probe is an inappropriate primary feasibility requirement.
2. Every diagonal unitary Q commutes with the successor R. Transforming dice
   codes by Q and precomposing their decoder with Q inverse preserves cosine
   succession scores and reconstruction. This symmetry is available within
   the proposed architecture by changing its final encoder affine map and first
   decoder affine map. It permits ambiguities beyond an integer count offset.
   Equal frequencies allow additional complex-unitary mixing. For the real
   orthogonal commutant relevant to cosine, opposite frequencies also allow
   swaps with conjugation, and frequencies 0 or pi allow reflections within
   their real 2×2 blocks. Those conjugate-linear maps are not generally
   absorbable into the architecture's complex-linear boundary layers, so
   relation-score symmetry need not be full-objective symmetry. Independently,
   every orbit start defines an exact recurrence, including different
   coordinate magnitudes; this does not imply equal contrastive/reconstruction
   losses but rules out a recurrence-only preference for integer offsets.
3. One exact anchor plus exact shared recurrence identifies a finite orbit,
   but neither a contrastive ordering loss nor one anchored image guarantees
   those equalities at class level. Approximate alignment is the experiment.
4. A ten-centroid readout has a 10% uniform-guess baseline even when scoring
   only true counts 2–6. A 20% baseline requires a different, restricted
   candidate set. Empirical controls are more informative than either nominal
   chance rate because predictions may be strongly nonuniform.
5. New random layouts and new counts change two factors simultaneously.
   Random layouts of already trained counts are required to interpret an
   unseen-count failure. Even a success leaves possible area-based shortcuts.
6. Contradictory-pair and no-pair controls do not isolate compatibility of the
   frozen operator with the recipient digit representation. The revised spec
   therefore includes a fixed cyclic donor-seed operator swap, holding the
   recipient anchor and readout fixed. This probes operator/representation
   compatibility; it is not proof of a unique semantic operator. Donor fit and
   within-dice recurrence diagnostics are needed to interpret a negative result,
   and cyclic reuse makes the five seed differences statistically dependent.
7. Rejecting a whole dice configuration, including its newly drawn radius,
   changes the accepted radius density to a distribution proportional to
   `p(radius) * P(valid placement | radius, count)`. Thus count-independent
   proposal radii do not imply count-independent rendered radii. The corrected
   sampler preassigns immutable radii and resamples positions only, for both
   standard and random layouts. Exhaustion aborts pool construction rather than
   replacing the sample. Per-ID metadata invariants and rejection-rate audits
   are required. This removes radius-selection bias, not geometry/radius
   dependence or total-area counting shortcuts [derived; no simulation run].

Cheaper alternatives: an exact known-code orbit is an algebraic sanity check,
not an image-learning baseline; reconstruction plus the same single anchor is
the included learned baseline. Explicit pip counting, real-valued encoders and
decoder-free learning are sensible follow-ups, but this v1 claims neither
general counting nor architectural/computational superiority. Its contribution
would be controlled practical evidence for or against one-anchor relation
transfer, not a novelty claim.

## Number cross-relation pilot: originality assessment

Search date: 2026-10-28, after reading
[the pilot](number-cross-relation-pilot.md). Targeted queries included
“knowledge graph entity alignment seed alignment TransE”, “MNIST dice successor
shared representation alignment”, “On the Transferability of VAE Embeddings”,
and “Coherent and Consistent Relational Transfer Learning”. This is a targeted
assessment, not an exhaustive novelty search. No experimental artifacts changed.

- [Strömfelt et al., NeurIPS 2022, *Formalizing Consistency and Coherence of
  Representation Learning*](https://proceedings.neurips.cc/paper_files/paper/2022/file/2d95270d763751439626d91f57e9a750-Paper-Conference.pdf)
  [read: introduction, decoder description, §§6–7]. Shown: MNIST-to-BlockStacks
  partial relation transfer, training a target autoencoder through frozen
  successor judgments and evaluating other relations; decoder consistency
  relates to transfer performance. Differs: separate autoencoders, staged
  transfer and within-target relation evaluation, rather than joint digit/dice
  training with sparse cross-modal equality pairs. Implication: coherent
  relation geometry aiding visual cross-domain transfer already has direct
  precedent; the pilot is not a reproduction of their method [analogy].
- [Strömfelt et al., 2020, *On the Transferability of VAE Embeddings using
  Relational Knowledge with Semi-Supervision*](https://arxiv.org/pdf/2011.07137)
  [read: abstract and main-text experiment description]. Shown: MNIST equality,
  ordering and successor supervision, comparing structured and higher-capacity
  relation decoders, including equality transfer to excluded classes. Differs:
  a VAE and within-MNIST transfer rather than digit/dice correspondence.
  Implication: even the structured-versus-flexible relation-decoder contrast
  and held-out equality evaluation have close precedent [analogy].
- [Zhu et al., IJCAI 2017, *Iterative Entity Alignment via Joint Knowledge
  Embeddings*](https://www.ijcai.org/Proceedings/2017/0595.pdf)
  [read: abstract, introduction and joint-embedding description]. Shown:
  shared relations and seed correspondences support further entity alignment
  across knowledge graphs. Differs: symbolic entity embeddings and iterative
  alignment, not learned image encodings. Implication: extending sparse
  correspondences using relational structure is established [analogy].
- [Bordes et al., 2013, TransE](https://proceedings.neurips.cc/paper/2013/hash/1cecc7a77928ca8133fa24680a88d2f9-Abstract.html)
  [abstract]. Shown: relational scoring through translations in embedding
  space. Differs: the pilot uses a nonlinear residual successor and binary
  judgments, not TransE's fixed relation-vector model. A shared translation
  is therefore a simpler comparator, not an equivalent implemented method.

Assessment [inference from these sources and the pilot]: the general principle
is established; the particular MNIST/dice ablation is useful local evidence,
but no new algorithm or scientific principle has been established. These
searches did not establish whether the exact fixture/protocol already exists;
absence of an exact match would not itself establish a substantive contribution.
The strong numerical result supports feasibility, not originality. Before
claiming novelty, compare against a simpler translation-based relational model
and the closest structured-decoder approach, and identify a new capability,
efficiency advantage or demonstrated limitation of those approaches. Merely
adding seeds would strengthen reliability without resolving originality.

## Number core network

Search date: 2026-10-28, for the [number core network v1 specification](number-core-network-v1-spec.md).
Queries: “Deep Supervised Cross-modal Retrieval Zhen CVPR 2019”, “Mind the Gap
modality gap Liang 2022”, “Papyan Han Donoho neural collapse”, “Srivastava
Salakhutdinov multimodal deep Boltzmann machines”, “Piantadosi Tenenbaum Goodman
bootstrapping language of thought”, “Sarnecka Carey 2008 how counting represents
number”, “Stoianov Zorzi visual number sense”, “Nasr Viswanathan Nieder number
detectors”. Builds on the two preceding number entries and on
[modules, coupling and translations](#modules-coupling-and-translations).
This is a targeted contract review, not a novelty search.

- **Shared label space versus explicit invariance across modalities.**
  [Zhen et al., CVPR 2019, DSCMR](https://openaccess.thecvf.com/content_CVPR_2019/html/Zhen_Deep_Supervised_Cross-Modal_Retrieval_CVPR_2019_paper.html)
  [read: §3 losses, §4.4.3 ablation, Tables 6–7]. Shown: image and text
  sub-networks with a shared second layer and one shared linear classifier.
  Label loss alone (their DSCMR4) gives cross-modal retrieval mAP 0.685 against
  0.716 for the full model on Pascal Sentence, and 0.524 against 0.613 on
  NUS-WIDE-10K. Removing only the explicit invariance loss `‖U − V‖` gives 0.694
  and 0.538. Differs: dense labels for every class in both modalities, retrieval
  rather than coincidence of codes, pretrained features, no relation structure.
  Implication: shared labels through a shared classifier align modalities
  substantially but not fully, and explicit invariance adds alignment even with
  dense labels [analogy]. This supports the spec's framing of label-only alignment
  as a hypothesis, and its equivalence-loss control arms.
- **Modality gap.** [Liang et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/702f4db7543a7432431df588d57bc7c9-Abstract.html)
  [abstract]. Shown: in CLIP-style models, image and text embeddings occupy
  separate regions, arising from initialization cones and kept by contrastive
  training, and the gap affects downstream results. Differs: contrastive
  image–text pretraining, not classification into shared labels or energy
  coupling. Implication: even objectives that explicitly match pairs can leave
  modalities in offset regions, so coincidence must be measured directly, not
  inferred from readout accuracy [analogy].
- **Neural collapse.** [Papyan, Han and Donoho, PNAS 2020](https://arxiv.org/abs/2008.08186)
  [abstract]. Shown: late in classification training, last-layer features
  collapse to class means that align with the classifier, and classification
  becomes nearest class mean. Differs: one modality, a learned classifier,
  training to zero error. Implication: shared fixed label codes push labelled
  classes of both input kinds toward the same *output* activity [analogy]. Whether
  that reaches the core is a separate question (deduction 1 below).
- **Multimodal models with a shared latent layer.**
  [Srivastava and Salakhutdinov, NIPS 2012; JMLR 2014](https://jmlr.org/papers/v15/srivastava14b.html)
  [abstract]. Shown: a multimodal deep Boltzmann machine with a joint top layer
  over modality-specific pathways learns a fused representation that helps
  classification and retrieval, including when only one modality is present at
  test. Differs: generative, sampled training on paired image–text data; no
  sparse labels or relation structure. Implication: the image ↔ core ↔ Morse
  layout is a standard shared-latent multimodal design, here as a quadratic
  energy with learned translations [analogy]. MuPNet (above) is the
  predictive-coding version.
- **Relations as translations and relation transfer.** Covered in the
  [cross-relation originality assessment](#number-cross-relation-pilot-originality-assessment):
  TransE (relation vectors), seed-based entity alignment (Zhu et al. 2017) and
  structured relation decoders for MNIST successor relations (Strömfelt et al.
  2020, 2022). The affine core successor `S(c) = A c + t` generalizes TransE's
  fixed translation; with A = I it is TransE's form [derived].
- **Numerosity in networks.** [Stoianov and Zorzi, Nature Neuroscience 2012](https://doi.org/10.1038/nn.2996)
  [abstract]: numerosity detectors emerge in a deep generative model of dot
  images. [Nasr, Viswanathan and Nieder, Science Advances 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6506249)
  [abstract]: number-tuned units emerge in a CNN trained only for object
  recognition. Differs: approximate numerosity of dot arrays, not exact counts
  or symbol grounding. Implication: dice cardinality may be partly available to
  a generic image encoder; the spec's dice still use fixed face layouts, so face
  recognition can stand in for counting. Set-function encoders (Deep Sets,
  Zaheer et al. 2017) [familiar] remain the structural alternative for a later
  random-layout study.
- **Children's number-word learning.** [Sarnecka and Carey, Cognition 2008](https://doi.org/10.1016/j.cognition.2008.05.007)
  [abstract and secondary citations]: cardinal-principle knowers judge that
  adding one item moves one step in the count list better than subset knowers,
  though modestly (about 67% for sets of 4 and 5 against 50% chance), and later
  work disputes the direction of dependence. [Piantadosi, Tenenbaum and
  Goodman, Cognition 2012](https://dspace.mit.edu/handle/1721.1/98844)
  [abstract]: a Bayesian program-learning model reproduces the subset-knower to
  cardinal-principle transition from Carey's bootstrapping account, arguing that
  co-occurrence learners cannot. Carey (2009) and Gelman and Gallistel (1978)
  [familiar]. Differs: these describe children and symbolic program induction,
  not learned image encoders. Implication: "exact meanings for a few small
  numbers plus a successor rule" is a documented developmental pattern, which
  the sparse-label design resembles [analogy]. It is motivation, not a
  prediction for this architecture.
- **Training through exact equilibria.** Backpropagation through the exact
  equilibrium of a quadratic energy is implicit differentiation of a linear
  solve, as in differentiable optimization layers (OptNet, Amos and Kolter 2017)
  and deep equilibrium models (Bai et al. 2019) [familiar]. With clamped
  inputs, the equilibrium is the conditional mean of the corresponding
  linear-Gaussian model [derived]. It is not a test of the program's local
  learning rule, which the spec defers to a later stage.

Project-specific deductions [derived, no experimental evidence]:

1. **Labels constrain the core only through what the output sees.** The label
   depends on the core's equilibrium state through the linear core → output path.
   Two core states that differ only in directions that path does not pass to the
   output give the same label. With a 28-unit core and a 16-unit output layer,
   those directions always exist. So label supervision cannot by itself force
   same-number core codes to coincide. Coincidence must come from the
   within-modality relations, the coupling geometry or the training dynamics,
   and must be measured. This sharpens the reviewer's point.
2. **Succession transfers labels only through the core inner layer.** The
   successor and judge act on the core inner layer. If labelled codes coincide
   there (dice 1 with digit 1, and so on), then `S` carries the coincidence to
   unlabelled counts, as in the pilot. If they coincide only in the part the
   output sees, nothing ties unlabelled counts across input kinds. The S-X
   versus S-X-E contrast measures which happens.
3. **Chance.** A ten-way readout has a 1/10 uniform baseline on any subset of
   true classes (as in the number concept entry, deduction 4).
4. **Standard Morse partly encodes number on its surface.** Codes 1–5 are n
   dots then dashes, and 6–9 are n − 5 dashes then dots. An encoder could
   interpolate unlabelled Morse counts from the surface alone. Scrambled codes
   remove that; the comparison of N-M with N-X measures it.

Cheaper alternatives: a shared encoder with a structured judge (the cross-relation
pilot) already answers whether succession extends sparse equivalents, for two image
kinds. A DSCMR-style late-fusion model (two encoders, shared classifier, optional
invariance loss) is the standard baseline for the label-versus-invariance question
and could be added at small cost. The spec includes its two ingredients (label
loss, equivalence loss) inside the SRI architecture, not the DSCMR model itself.

Contribution: no new general principle. Sparse-correspondence extension through
relational structure and shared-label multimodal alignment are both established.
The study tests whether the program's coupled-module architecture supports them,
whether shared labels suffice as the bridge, and how coupling topology affects it.

## Abstraction learning beyond coordinate alignment

2026-10-28 follow-up to number-core pilot 2: see
[learning reusable structure](abstraction-learning-principles.md) for the
source/search record and claim-level evidence tags. The note distinguishes
shared parameters from reused mechanisms, and predictive sufficiency from
compression. It connects multi-view information bottleneck, predictive state
representations, and DreamCoder's library refactoring to an untested SRI
consolidation hypothesis. It also records the limits of importing
identifiability results from unsupervised disentanglement. No new method,
contract, or successful abstraction result is claimed.

User-supplied follow-up: [An et al., 2023, v1](https://arxiv.org/html/2302.11978v1)
is discussed in the same note, including a revision of research priority toward
transfer dynamics and training history. Explicit consolidation remains a
hypothesis rather than an established missing ingredient.

## Training for learning efficiency (number systems meta)

Search date: 2026-10-28, for the [number systems meta v1 specification](number-systems-meta-v1-spec.md).

Sources:
- abstract pages fetched for MAML (arXiv 1703.03400), first-order meta-learning and
  Reptile (1803.02999), OML (1905.12588), ANML (2002.09571), ANIL (1909.09157) and
  Chollet (1911.01547);
- the others are stated from memory.

This is a targeted contract review, not a novelty search.

- **Value of an abstraction as learning cost.**
  [Chollet 2019, *On the Measure of Intelligence*](https://arxiv.org/abs/1911.01547)
  [abstract].
  - *Shown (an argument, not an experiment):* skill alone can be bought with priors or
    experience. Intelligence is skill-acquisition efficiency over a scope, accounting
    for priors, experience and generalization difficulty.
  - *Differs:* a definition and benchmark proposal (ARC), not a training method.
  - *Implication:* Stage A's accounting (source cost reported beside reuse benefit) and
    the external review's "reuse benefit" are this definition applied to one study
    [analogy].
- **Optimizing for performance after bounded adaptation.**
  [Finn, Abbeel and Levine, ICML 2017, MAML](https://arxiv.org/abs/1703.03400)
  [abstract]. First-order MAML and Reptile:
  [Nichol, Achiam and Schulman 2018](https://arxiv.org/abs/1803.02999) [abstract].
  - *Shown:* initial parameters trained so that a few gradient steps on a new task work
    well. First-order variants that drop second derivatives perform well on few-shot
    benchmarks.
  - *Differs:* tasks there are new classes for one input space. Here the new task is a
    new *input representation* of known numbers. Here the adapted part is the input
    satellite, and the outer gradient reaches a core and output that the inner loop never
    changes [derived].
  - *Implication:* the episode in the spec is first-order MAML with a preservation term.
    Known difficulties: sensitivity to the inner learning rate and step count, and
    instability of the outer loop [familiar].
- **Meta-learning against forgetting.**
  [Javed and White, NeurIPS 2019, OML](https://arxiv.org/abs/1905.12588) [abstract].
  [Beaulieu et al. 2020, ANML](https://arxiv.org/abs/2002.09571) [abstract].
  Related: MER (Riemer et al., ICLR 2019) and La-MAML (Gupta et al., NeurIPS 2020)
  [familiar].
  - *Shown:* representations meta-trained for fast online learning *and* low
    interference. OML reports naturally sparse representations, with plain online
    updating competitive with rehearsal methods. ANML meta-learns a gating network that
    controls where learning happens, and learns 600 classes sequentially.
  - *Differs:* OML adapts a head on a fixed meta-learned representation. Here the input
    interface adapts in front of a meta-trained core, the reverse placement [derived].
  - *Implication:* the preservation term λ L_preservation is the same idea as OML's
    interference objective. ANML is the established form of "a learned signal decides
    which connections learn", the reviewer's credit-assignment remark [analogy].
- **Rapid learning or feature reuse.**
  [Raghu et al., ICLR 2020, ANIL](https://arxiv.org/abs/1909.09157) [abstract].
  - *Shown:* MAML's gains come mainly from reusing features. Adapting only the head
    (ANIL) matches MAML.
  - *Related:* strong multi-task or supervised pretraining often matches meta-learning on
    few-shot benchmarks (Tian et al., ECCV 2020) [familiar].
  - *Implication, a prediction for this study:* meta may help mainly by improving generic
    features. That would show up as meta ≈ ordinary + dev, the data-matched control,
    which the spec includes for this reason.

**Failure modes to watch [derived].**
- **Meta-overfitting:** only three development representations drive the outer loop.
  The final representations are reserved to detect this.
- **Bias of the first-order gradient:** gradients taken at adapted satellite values are
  applied to the pre-adaptation values.
- **Unequal budgets:** episode encodings are counted, and CPU time is measured
  separately.
- **Hand:** the sequence medium has no episodes, so Hand tests transfer to an
  untrained medium.

**Cheaper alternatives.**
- ANIL-style episodes that adapt only part of the satellite.
- Reptile, which needs no outer loss.
- The ordinary + dev multi-task control, already an arm.

Contribution: no new method. The study tests whether the established
learning-efficiency objective, applied to the SRI number network, turns structure that
is visible to probes into lower learning cost.

## Senses, varied contexts, rehearsal and imagery (number construction Part D)

Search date: 2026-10-29, for the Part D protocol and imagery probe in the
[number construction v1 specification](number-construction-v1-spec.md).

Sources:
- search-result summaries checked for Rolnick et al. 2019, Dosovitskiy and Brox 2016,
  Izard et al. 2009 and Hinton et al. 1995;
- the others are stated from memory.

This is a targeted contract review, not a novelty search.

- **Rehearsal against forgetting.** Ratcliff 1990 and Robins 1995 (rehearsal and
  pseudo-rehearsal) [memory];
  [Rolnick et al. 2019, *Experience Replay for Continual Learning*](https://arxiv.org/abs/1811.11682)
  [search summary].
  - *Shown:* replaying stored earlier experience greatly reduces catastrophic forgetting.
    A small buffer with random discarding does almost as well as an unbounded one.
  - *Predicts:* D-rehearsal should retain Chinese and English far better than D-base.
    This is a standard component, the "standard solution" side of problem 1, not a
    contribution.
- **One quantity across senses.**
  [Izard, Sann, Spelke and Streri 2009, *Newborn infants perceive abstract numbers*](https://pubmed.ncbi.nlm.nih.gov/19520833/)
  [search summary].
  - *Shown:* newborns familiarized with auditory sequences of a number look longer at
    visual arrays with the matching number (4–18).
  - *Differs:* innate approximate number, not learned exact counts; a behavioural
    result, not a mechanism.
  - *Implication:* taps–collection pairing as a second sense is a natural context, and
    taps → form matching without any taps–form pairing is the cross-sense composition
    to test.
- **Varied versus repeated practice.** Shea and Morgan 1979 (contextual interference);
  interleaving studies [memory].
  - *Predicts:* varied practice can slow acquisition and improve transfer and
    retention; acquisition speed is not the criterion.
- **Multi-view and multi-task learning.** Shared representations trained on several
  views or tasks generalize better when the tasks share structure (Caruana 1997;
  multi-view contrastive learning) [memory].
  - *Differs:* those set the views and tasks in advance with shared labels or paired
    views; here the compositions are untaught pairs.
- **Imagery by reverse inference.** A clamped quadratic energy is a Gaussian model:
  clamping a core layer and solving the rest gives the conditional mean of every other
  state [derived]. Generative top-down passes are the Helmholtz machine's sleep phase
  ([Hinton, Dayan, Frey and Neal 1995](https://www.cs.toronto.edu/~hinton/absps/ws.htm),
  [search summary]) and the predictive-coding generative direction (Rao and Ballard
  1999).
  - *Predicts:* the conditional mean shrinks toward zero, so solved features have small
    norm. Rescaling is a readout convenience, not part of the model.
- **Reading features as images.**
  [Dosovitskiy and Brox 2016, *Inverting Visual Representations with Convolutional Networks*](https://arxiv.org/abs/1506.02753)
  [search summary]; Mahendran and Vedaldi 2015 (optimization-based inversion) [memory].
  - *Shown:* a trained decoder predicts the average of the images that could have
    produced a feature vector.
  - *Predicts (confirmed in a smoke check):* features invariant to dot positions decode
    to blurred collections, so connected-component counting fails on reconstructions. A
    count reader trained on reconstructions of real inputs, and nearest real inputs in
    feature space, are the usable readouts.
  - *Known failure:* a decoder can produce plausible inputs from its own training prior
    regardless of the clamped state. A random-state control is needed.
- **Hidden-outcome arithmetic.** Wynn 1992 (infants shown objects added behind a screen
  look longer at impossible outcomes) [memory].
  - *Differs:* the outcome is shown, so it tests expectation of a single operation (the
    composition test's level 1), not a comparison of a hidden result with a reference.
- **Systematic composition in neural networks.** Lake and Baroni 2018 (SCAN): sequence
  models often fail to compose learned primitives in new combinations [memory].
  - *Predicts:* composed relations may work on familiar step counts and fail on new
    crossings, so composition must be tested on strata where shortcuts fail.
- **Coherence detection from successor residuals.** Prediction-error novelty detection
  (Rao and Ballard; Li, Tang and Bogacz 2025, in
  [conceptual instinct notes](conceptual-instinct-notes.md)).
  - *Implication:* Part D records the untrained residual detector as a baseline only.

## Memorization, interference and sparse representations (arbitrary-pairings design)

Search and read date: 2026-10-30. Abstracts or arXiv listing summaries of the four arXiv
papers below were read; the older interference literature is from memory. Written for the
[arbitrary-pairings contract](arbitrary-pairings-v1-contract.md) before freezing.

- **Networks can memorize arbitrary pairings.** [Zhang et al. 2017](https://arxiv.org/abs/1611.03530)
  **[abstract]**: large convolutional networks trained by stochastic gradient methods fit
  random labelings, and random-noise inputs, and removing regularization does not change
  this qualitatively; a depth-two network can fit any finite sample once parameters exceed
  samples. Differs: their setting is image classification at scale with one head. Hypothesis:
  capacity to memorize unstructured pairs is not in doubt here; what varies across arms is
  how fast and at what cost to structure.
- **Memorization can be needed for accuracy.** [Feldman 2020](https://arxiv.org/abs/1906.05271)
  **[abstract]**: on a long-tailed mixture of subpopulations, memorizing rare examples is
  required for near-optimal generalization, and limiting memorization (compression,
  privacy) costs some subgroups more than others. Differs: a theoretical model plus
  supporting experiments, not a number task. Hypothesis: a network with a memory part may
  hold specific associations that a structure-only network cannot, so a deficit of
  `sparse48` on arbitrary pairs is the expected sign.
- **Compression forgets the rare, atypical cases first.** [Hooker et al. 2019](https://arxiv.org/abs/1911.05248)
  **[abstract]**: pruned and quantized networks keep aggregate accuracy while losing
  disproportionately on a small set of atypical or noisy exemplars (PIEs). Differs: post
  hoc compression of a trained model; here sparsity is built in. Hypothesis: a sparse
  reader will show the same pattern on pairings with no shared structure.
- **Sparse representations are more robust to interference.** [Ahmad and Scheinkman 2019](https://arxiv.org/abs/1903.11257)
  **[abstract]**: highly sparse weights and activations were more robust to noise and
  interference than dense ones with competitive accuracy on MNIST and Google Speech Commands.
  Differs: the interference there is input noise, not the learning of later tasks. Hypothesis:
  the sparse part may suffer less interference between pairings; the memory part more.
- **Catastrophic interference and its remedies.** McCloskey and Cohen (1989), Ratcliff
  (1990) and French (1999, a review that includes semi-distributed representations)
  **[familiar]**: learning new associations in a shared distributed network overwrites
  old ones, and less overlapping representations reduce this. Complementary learning
  systems and fast weights are in the [limited-memory proposal](limited-memory-proposal.md#prior-work-and-expected-limits).

**What the literature does and does not support (corrected after external review).**
Zhang et al. establish that large networks fit random labels, not that dense networks
memorize better than sparse ones; Ahmad and Scheinkman study robustness of sparse
high-dimensional representations to noise and interference in image and speech classifiers,
not sequential interference between learned pairings in readers like these. Feldman and
Hooker support asking whether limiting capacity costs rare, specific cases. So three things
are **hypotheses**, none a prediction from the literature: that dense-with-memory arms
acquire arbitrary pairs faster than `sparse48`; that sparse arms interfere less; that decay
costs retention unless rehearsal restores it (Hinton and Plaut 1987 **[abstract]** describe
rehearsal restoring fast-weight associations). The size and direction of each effect here
are open.

**What the pairings design adds.** The earlier arms differ in connectivity and decay but
were scored on structured relations only. Scoring arbitrary pairings in the same curriculum
tests the memory/structure trade directly; it is an internal control for the limited-memory
study, not a new method.

## Memorized facts and relational inference

2026-10-30 targeted search: [memory and relational prior work](memory-relational-prior-work.md)
records TEM, complementary structure-learning, DNC, Memory Networks, Go-CLS,
Wide & Deep and shared/routed experts, with evidence levels and architecture differences.
The central distinction is coexistence of recall and reasoning versus inference that
actually uses newly memorized facts; connectivity sparsity must also be distinguished
from sparse representations and expert routing. These are reading notes, not a new contract.

## Established remedies after the forgetting-mechanism study

2026-10-31: [forgetting remedies](forgetting-remedies-prior-work.md) records the
representation/readout distinction, Dark Experience Replay, Learning without Forgetting,
and REMIND, with reading depth, storage requirements, and limits of transfer to our task.
The proposed next emphasis is established retention baselines, not assuming the observed
failure needs a new architectural solution.

## Implications for contracts

- Use standard names where the mechanism is the same: EP for the two-phase
  rule; "SI-inspired update scaling" rather than SI for arm 8. Describe the
  clamped-energy rule as having predictive-coding form, not as factor analysis.
- Declare activity-prior strength as a design choice. Topology rankings in
  this project changed when it changed.
- On the current linear fixture, avoidable error can be measured exactly
  against the noiseless mean
  ([floor analysis](local-contrastive-consolidation-v1-floor-analysis.md)).
  Declare criteria on it.
- Directions with documented difficulties: identity-style consensus between
  modules (GLOM agreement); importance estimation without gradient signal (SI
  and EWC on saturated tasks); finite-β EP (use symmetric or holomorphic
  nudging).
- For the linear relational fixture: evaluate dynamics modulo one shared
  basis change; use noncommuting operators of different determinant so action
  order and scrambles are detectable; compare against a target-only
  shared-encoder latent model, not only per-action regressions; and include
  simulation-error (DaD-style) multi-step training as the objective control.
- Established alternatives to consider before inventing new mechanisms:
  - bidirectional predictive coding for the objective question;
  - correlated-nuisance fixtures to separate prediction from alignment;
  - anchor-penalty SI and training-regime controls for forgetting.
- For forgetting-as-pressure designs (2026-10-30): the established counterparts are
  forget-and-relearn (Zhou et al. 2022), warm starting and its fix (Ash and Adams 2019),
  DropConnect (Wan et al. 2013) and neural iterated learning (Ren et al. 2020); abstracts
  read 2026-10-30, full texts not read.
  In this project disrupting sparse reader connections helps, dense readers do not gain,
  and the count sits on most code coordinates, so measure transfer on the average
  coordinate ([analysis](count-coordinate-analysis.md),
  [limited-memory proposal](limited-memory-proposal.md)).

## Forgetting mechanism (design for the forgetting-mechanism contract)

Search and read date: 2026-10-31. Abstracts of the arXiv papers below were read via their arXiv listing pages; Hinton and Plaut
(1987) from a web-search summary of the paper and a later reproduction, not the full text. Written for the
[forgetting-mechanism contract](forgetting-mechanism-v1-contract.md) before freezing.

- **Forgetting concentrates in deeper layers.** [Ramasesh, Dyer and Raghu 2020](https://arxiv.org/abs/2007.07400) **[abstract]**: deeper layers are
  disproportionately the source of forgetting; mitigation methods work by stabilizing them; forgetting peaks at intermediate task similarity.
  Differs: image classification across tasks, not a matching reader after a pairing block. Hypothesis: the reader-side freeze should prevent
  more of the loss than the encoder-side freeze; this is an expectation the branches can contradict.
- **Representation can change without losing the knowledge.** [Davari et al. 2022](https://arxiv.org/abs/2203.13381) **[abstract]**: forgetting measured by
  the drop in task performance conflates head change with feature change; an optimal linear probe on the features measures representation forgetting
  separately and often shows it to be small even without anti-forgetting methods. Differs: supervised and unsupervised task sequences, not arbitrary pairs.
  Hypothesis: the item code stays separable (the 1-NN result so far) while the readout fails; the contract's frozen-bank decoder and component swap
  are aimed at the same distinction, and a linear probe trained on the current code is a cheaper established form worth adding as a descriptive measure.
- **Regime matters for forgetting.** [Mirzadeh et al. 2020](https://arxiv.org/abs/2006.06958) **[abstract]**: learning-rate decay, batch size and dropout widen
  minima and reduce forgetting; the optimizer is not named in the abstract. Differs: task sequences with a classifier. Hypothesis: lowering the step size
  would reduce the loss, which is why the earlier draft's learning-rate branch was dropped as a confound of gradient and momentum effects, not because it is uninformative.
- **Protecting important weights.** [Kirkpatrick et al. 2017](https://arxiv.org/abs/1612.00796) **[abstract]**: elastic weight consolidation slows learning on weights
  important to earlier tasks. Differs: needs a task boundary and an importance estimate. It is the non-rehearsal alternative to `rehearse-10`; not included, since the question here is
  where the loss arises, not a remedy.
- **Fast weights and recovery by rehearsing a subset.** Hinton and Plaut (1987) **[secondary]**: a slow and a fast weight per connection; after set B degrades set A, brief
  rehearsal of a subset of A restores the whole set. This is the nearest published form of a savings test; it motivates the relearning branches, and in the original rehearsal
  hits a subset, which the contract's relearning does not (it retrains all of A).
- **Catastrophic interference, rehearsal, complementary learning systems.** McCloskey and Cohen (1989), French (1999), Robins (1995) and McClelland, McNaughton and
  O'Reilly (1995) **[familiar]**: not re-read for this entry; the contract treats them as context only and draws no prediction from them.

**What this supports and does not.** The literature leads to expecting forgetting in the deeper, reader-side parameters and recoverability of representations; both are
hypotheses for this setting (a matching reader, arbitrary pairs, Adam, a small network). None of it predicts the early 25-update drop or the role of inherited Adam moments, which the
`zero-grad` branch tests directly. Nothing here is a ranking of the arms.

**External note on remedies (2026-10-31):** [forgetting-remedies-prior-work.md](forgetting-remedies-prior-work.md) compares the forgetting-mechanism findings with established remedies
(representation-versus-readout forgetting, Dark Experience Replay, Learning without Forgetting, REMIND). It is a targeted comparison, not a survey; its program implication is to
prioritize established retention baselines and their retention–new-learning–compute–storage tradeoffs before another broad diagnosis, with a first-moment reset kept as a focused
mechanistic diagnostic.

## Retention remedies and consolidation (added 2026-10-31, for retention remedies v1)

Search date 2026-10-31; sources were abstract pages and search summaries unless tagged otherwise. Full texts unread.

- **Rehearsal and pseudorehearsal.** Robins (1995, Connection Science 7) **[abstract: search summary]**: rehearsal of earlier items sharply reduces forgetting; pseudorehearsal replays
  internally generated pseudo-patterns, giving rehearsal's benefit without stored old data. Differs: small feed-forward nets and generic pattern sets, not matched arbitrary pairs.
  Hypothesis: the random-latent cue arm is a pseudorehearsal control; whether random cues land on the stored pairs is exactly what is open.
- **Deep generative replay.** [Shin et al. 2017](https://arxiv.org/abs/1705.08690) **[abstract]**: a generative model supplies synthetic old-task data mixed with new data, avoiding storage of past
  data. Differs: image classification tasks and a trained generator. Hypothesis: a cue cache (stored codes) is the storage-based counterpart of a generator; a learned generator is not tested here.
- **Distillation.** [Hinton, Vinyals and Dean 2015](https://arxiv.org/abs/1503.02531) **[abstract]**: transfers a model's learned behavior into another by training on its outputs. Differs: ensemble to
  single model, not recent memory to protected store. Hypothesis: destination training on the recent memory's soft outputs; the destination cannot exceed the teacher's fidelity.
- **Complementary learning systems.** McClelland, McNaughton and O'Reilly (1995, Psychological Review 102) **[abstract: search summary]**: fast sparse learning plus slow interleaved consolidation to avoid interference
  in overlapping distributed representations. Differs: a theory with partial empirical support, not a specification for this network. Hypothesis [analogy]: the project's second protected store follows this
  division; the evidence here can neither confirm nor refute the theory.
- **Dark Experience Replay, REMIND, Learning without Forgetting, representation versus readout forgetting:** see [forgetting-remedies-prior-work.md](forgetting-remedies-prior-work.md).
- **Not found / unverified:** an identifier I had in mind for a "brain-inspired replay" paper (van de Ven et al.) resolved to an unrelated paper and is not cited; its claims are unverified.

## Addressed memory and writing facts into weights (added 2026-10-31, for the translation-memory draft)

Search date 2026-10-31; abstract pages only.
- **Product-key memory layers.** [Lample et al. 2019](https://arxiv.org/abs/1907.05242) **[abstract]**: a structured memory layer with fast exact nearest-neighbor lookup adds up to about a billion parameters at small compute; a 12-layer transformer with it beat a 24-layer one and ran about twice as fast at inference. Differs: trained end to end, not written by consolidation. Hypothesis: addressing and retrieval cost for a bounded protected store.
- **Fast weights.** [Ba et al. 2016](https://arxiv.org/abs/1610.06258) **[abstract]**: weights on a time scale between activities and slow weights hold temporary memories of recent inputs without storing activity copies. Hypothesis: a source of replay cues with no separate buffer.
- **Mass-editing memory (MEMIT).** [Meng et al. 2022](https://arxiv.org/abs/2210.07229) **[abstract]**: thousands of associations written directly into GPT-J and GPT-NeoX weights. Differs: large pretrained models and known subject representations. Hypothesis: closed-form writes into existing weights as the alternative to a separate store.

Review follow-up, 2026-10-31: opened the linked primary sources for the
translation-memory draft review; no new experiment or contract.

- **Product-key constraints [read: sections 3.1–3.2].**
  [Lample et al.](https://arxiv.org/html/1907.05242) use a Cartesian product of
  two shared sub-key codebooks; fast exact lookup depends on that structure.
  **[derived]** Independently stored observed codes do not automatically obtain
  this lookup bound. Changing shared sub-keys can change multiple addresses;
  touching one value slot does not guarantee preservation of other retrievals.
  **[hypothesis]** Use exhaustive lookup as the small-scale reference before
  testing structured addressing and its collision/allocation policy.
- **Fast-weight accounting [abstract].**
  [Ba et al.](https://arxiv.org/abs/1610.06258) describe temporary memory without
  explicit copies of activity patterns. **[derived]** This replaces a storage
  representation, not the need to count retained state. **[hypothesis]** Using
  it to generate consolidation cues requires a separate retrieval/generation
  mechanism; autonomous enumeration is not established by the abstract.

### Neuroscience hints for translation-memory addressing

Search date 2026-10-31. Queries covered hippocampal pattern separation and
completion, memory indexing/cortical reinstatement, representational drift,
Tse schema consolidation, and Girardeau ripple suppression. Selected evidence,
not an exhaustive survey or a frozen design:

- [Neunuebel and Knierim, 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC3904133/)
  **[read: summary]**: simultaneous rat DG/CA3 recordings under conflicting spatial
  cues showed separated DG representations and coherent CA3 completion.
  Difference: spatial population activity, not arbitrary visual translations.
  **[analogy]** Separate similar cues before associative storage, then recover
  an established pattern from degraded cues. **[hypothesis]** Sparse encoding
  plus recurrent retrieval may reduce interference; measure capacity and
  convergence rather than assuming sublinear lookup.
- [Horner et al., 2015](https://www.nature.com/articles/ncomms8462)
  **[read: indexed results excerpts; full page inaccessible]**: human event
  recall linked hippocampal activity to reinstatement of associated cortical
  elements. Difference: multi-element episodic recollection, not a software
  address table. **[analogy]** An associative index can reinstate content used
  by another subsystem; this does not establish a particular indexing algorithm.
- [Girardeau et al., 2009](https://pubmed.ncbi.nlm.nih.gov/19749750/)
  **[abstract]**: suppressing hippocampal ripples impaired spatial memory in rats.
  Difference: physiological intervention, not a specified replay algorithm.
  **[hypothesis]** Test internally generated replay and its causal contribution;
  the result does not establish replay as a solution to encoder drift.
- [Tse et al., 2007](https://pubmed.ncbi.nlm.nih.gov/17412951/)
  **[abstract]**: established flavor-place schemas supported rapid assimilation
  of new paired associates in rats. Difference: structured prior knowledge,
  not mere familiarity with an output symbol. **[hypothesis]** Distinguish
  schema-compatible bindings from familiar-target bindings in future tasks.

**[derived]** These findings motivate sparse associative retrieval and replay,
not an O(1) lookup guarantee. Parallel neural activity must not be equated
with constant total computational work. Software evaluation must count
encoding, active connections, settling iterations, retained synapses and replay.

Revised-draft review, 2026-10-31. Searches: Willshaw sparse capacity and
winner-take-all retrieval; modern Hopfield attention; PackNet iterative pruning.

- [Graham and Willshaw, 1994](https://papers.neurips.cc/paper_files/paper/1994/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html)
  **[abstract]** analyze partial connectivity, noisy cues and winner-take-all
  recall; modifying dendritic sums using activity and unit usage changes
  capacity. Difference: not the draft's specified joint source/target dynamics
  (which remain undecided). **[derived]** A capacity estimate must name the
  retrieval rule, coding distribution and error criterion before it is used to
  size this experiment. **[hypothesis]** Compare one-step associative readout
  with recurrent settling to isolate the benefit of completion.
- [Ramsauer et al., 2020](https://arxiv.org/abs/2008.02217)
  **[abstract: search excerpt]** identify their update rule with transformer
  attention. **[derived]** This does not equate the draft's nearest-key lookup
  and duplicate/eviction policy with their full method; an attention reference
  needs its own specified read operation.
- [Mallya and Lazebnik, 2018](https://arxiv.org/abs/1711.05769)
  **[read: indexed paper excerpts]** use iterative pruning and retraining to
  allocate parameters. **[derived]** Newly allocated blocks without pruning
  should be called a parameter-isolation baseline inspired by that literature,
  not a reproduction of PackNet.

### Translation-memory pilot: identity objective follow-up

Search date 2026-10-31. Queries: supervised contrastive learning; continual
representation learning and forgetting. Prompted by the failed storage gate
in [the translation-memory pilot](translation-memory-v1-pilot.md).

- [Khosla et al., 2020](https://arxiv.org/abs/2004.11362)
  **[abstract: search excerpt]** study supervised contrastive representation
  learning for image classification. Difference: not this sequential symbol
  stream, anchored interface or associative store. **[hypothesis]** Train
  keys to identify symbols across renderings using known source identity;
  assess retention of this identity across subsequent batches. This is
  supervised identity learning when same-symbol labels define positives,
  not automatically instance discrimination or a remedy for forgetting.
- **Pilot interpretation [derived].** Nearest-prototype accuracy is the
  performance of one decoder, not an upper bound on information in a code.
  Concentration of variance in three directions does not alone establish
  that identity is absent. The post-hoc diagnosis uses current prototypes
  from eight training renderings at batch 6; it does not directly evaluate
  the historical single-rendering keys used by the deployed memory.
  **[hypothesis]** Separate current-code identity, historical-key matching,
  one-step storage recovery and recurrent recovery before attributing all
  failure to perception. Independent random source codes with controlled
  corruption provide a diagnostic of the memory rule without visual encoding.

Stable-key follow-up, 2026-10-31. Search: prototypical networks for few-shot
learning; primary abstract below.

- [Snell et al., 2017](https://arxiv.org/abs/1703.05175)
  **[abstract: search excerpt]** learn a metric for classification of classes
  absent from training using a small support set. Difference: this does not
  establish 120-way recognition from single rendered-symbol keys, nor lifelong
  adaptability. **[hypothesis]** A separate encoder pretrained on disjoint
  background symbols and then fully frozen can provide stable memory keys
  while the host continues learning. Test unseen-symbol recognition before
  integrating with the host; count pretraining and model selection costs.
- **[derived]** Freezing one independent key pathway has constant model
  storage, unlike retaining a snapshot per batch. Its preprocessing,
  normalization statistics and projection must also be fixed to guarantee
  identical codes for identical inputs. Slowing updates does not provide this
  guarantee. Stable keys can still be confused as more competing keys arrive;
  evaluate candidate-set growth separately from time with candidates fixed.

### Input-driven retrieval (Betteti et al., 2025)

Reading date 2026-10-31. User supplied DOI 10.1126/sciadv.adu6991;
publisher PDF denied access, so read the
[primary full text on PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12017325/).
**[read: main text including equations and methods; supplement not read]**.
Input continually modulates retrieval couplings using squared overlaps with
stored patterns. Simulations examine ambiguity, noise and transient glitches;
long-term learning remains future work. Inputs are constructed mixtures of
stored patterns. The general sensory-to-memory mapping is left open.

**[derived]** Our unclamped synchronous completion rule is not this model;
its failure does not test input-driven retrieval. Conversely, successful
tracking is not evidence of continual acquisition, bounded retention or
compatibility with changing encoders. For P patterns of width D, the explicit
factorization requires O(PD) pattern storage and dense matrix-vector work per
dynamics step; forming a D-by-D input-dependent matrix directly costs
O(PD²). These are implementation orders, not measured speed results.

**[hypothesis]** Persistent sensory evidence could stabilize retrieval under
brief corruption while permitting genuine changes. A small diagnostic should
compare input-driven dynamics with independent nearest-memory retrieval and
temporal smoothing/hysteresis on the same similarities. Measure false switches,
switch delay, failure to reject unfamiliar inputs and compute at matched
latency. Test image/audio evidence and conflicting cues only as an extension,
not a reproduction. No new contract or run is established by this note.

### LSTM gates for continuous sensory memory

Search date 2026-10-31: original LSTM and Learning to Forget.
[Gers, Schmidhuber and Cummins, 2000](https://pubmed.ncbi.nlm.nih.gov/11032042/)
**[abstract]** introduce adaptive forget gates for continuous streams without
externally marked resets, demonstrating benefits on their continual prediction
benchmarks. Difference: retention in recurrent state, not a demonstration of
lifelong multimodal storage or preservation during online parameter updates.
**[derived]** Persistent state and persistent learned parameters are different
memory mechanisms; gating the former does not automatically protect the latter.
**[hypothesis]** Test an ordinary LSTM receiving sensory embeddings as a bounded
memory baseline, before building a custom store controller. Teach delayed
cross-modal recall, distractor resistance and revisions through sensory
experience; measure old/new recall and interference at fixed state size.
Separate state-only adaptation with fixed parameters from continual parameter
learning. A gated associative matrix is a possible later extension, not an
LSTM reproduction. Count state, parameters and training workspace separately.

### Retrieval as a memory-changing experience

Search date 2026-10-31: Roediger/Karpicke testing effect and Anderson/Bjork
retrieval-induced forgetting.
- [Roediger and Karpicke, 2006](https://pubmed.ncbi.nlm.nih.gov/16507066/)
  **[abstract/search record]** report improved long-term retention from testing.
  Difference: human learning, not evidence that an LSTM automatically implements
  retrieval-dependent strengthening. **[hypothesis]** Sensory queries and the
  resulting retrieval activity should be allowed to alter persistent state.
- [Anderson, Bjork and Bjork, 1994](https://bjorklab.psych.ucla.edu/wp-content/uploads/sites/13/2016/07/Anderson_RBjork_EBjork_1994.pdf)
  **[abstract: indexed excerpt]** find impaired delayed recall for unpracticed
  related items after selective retrieval practice. **[derived]** Human evidence
  does not imply every retrieval preserves its item or all unused items simply
  decay independently; competitive effects matter.

**[derived]** LSTM state can change through recurrent feedback without parameter
updates, but output gating alone is not a rule that reinforces the retrieved
association. **[hypothesis]** Train/test use-dependent retention at fixed state
capacity, separating query-only retrieval from sensory feedback/re-exposure.
Do not use evaluator correctness to select updates. Compare identical initial
states exposed to retrieval practice, matched re-exposure, or distractors;
measure delayed retention and incorrect-answer persistence. Natural queries
may update state; audit evaluations use discarded copies to avoid secretly
rehearsing memories through repeated measurement. Earlier frozen results keep
their original state-preserving evaluation protocol.

Streaming retrieval review, 2026-10-31, for
[streaming retrieval v1](streaming-retrieval-v1-contract.md). Searches: Betteti
preprint parameters; leaky competing accumulators and multi-alternative
sequential tests; quickest change detection; temporal smoothing and hysteresis
for online recognition; open-set rejection in streams.

- [Betteti et al., preprint](https://arxiv.org/abs/2411.05849)
  **[read: HTML, first 100,000 characters]** gives dt = 0.01, x(0) ~ N(0, I)
  and orthogonal or large-N i.i.d. binary patterns, and gives no capacity result
  for the input-driven model. It differs from the published version: weight
  linear in overlap, ψ = tanh(z), σ = 8. **[derived]** A contract must name the
  version it follows.
- [Xie et al., 2021](https://arxiv.org/abs/2104.04186)
  **[read: sections II–III.C]**: with known distributions CUSUM and the Shiryaev
  procedure are optimal in their senses; first-order delay is |log α|/D; EWMA is
  a simple alternative that needs no knowledge of the distributions. Transient
  dynamics change the problem. Difference: detecting one change between known
  distributions, not retrieval among P items with unfamiliar input.
  **[derived]** Delay and false alarms trade off; any comparison has to hold one
  fixed. A forward filter is the reference for independent frames.
- [Usher and McClelland, 2001](https://pubmed.ncbi.nlm.nih.gov/11488378/)
  **[abstract]**: leaky, competing nonlinear accumulators for perceptual choice.
  Difference: fits behaviour, one decision at a time, additive input.
  **[derived]** Input-driven dynamics in overlap coordinates also leak, but input
  multiplies the state; the two are not equated.
- Bogacz and Gurney, 2007 (Neural Computation)
  **[search excerpt only]**: the multihypothesis sequential
  probability ratio test as a multi-alternative decision benchmark. Context for
  using a filter as the reference.
- [Zhao and Krähenbühl, 2022](https://arxiv.org/abs/2209.09236)
  **[search excerpt]**: temporal smoothing kernels with constant-time updates for
  online video detection. Difference: learned features with supervision.
  **[derived]** Constant-time smoothing is established practice, so a recurrent
  mechanism has to beat it, not merely per-frame classification.
- **No match found** in these searches for hysteresis or open-set rejection
  evaluated together on a stream of retrievals from memory. Not a novelty claim;
  the searches were few.

2026-10-31: [Test-time neural memory: Titans, MIRAS and ATLAS](test-time-memory-prior-work.md)
records a mechanism-level reading prompted by the sensory-memory discussion.
It distinguishes online neural-memory updates, retention and windowed rehearsal
from retrieval-induced strengthening and lifelong adaptation of perception.

2026-10-31: [Continuous sensory memory: research direction](continuous-sensory-memory-notes.md)
records the user's sensory-only multimodal requirements, imperfect/use-dependent
retention, and the proposed intermediate memory for ongoing work across days.
It separates immediate context, active work and durable memory as hypotheses
and lists interruption/resumption and retrieval-practice tests before a contract.

Follow-up in that note: assimilation versus reorganization, linked back to
the sparse-reader transfer/acquisition/retention tradeoff and Go-CLS selective
consolidation. Surprise and gradient conflict are not sufficient criteria for
reorganizing shared representations; the proposed criterion is future
predictive benefit with measured retention and resource costs.

Further discussion records the user's [accumulated-surprise proposal](continuous-sensory-memory-notes.md#accumulating-surprises-before-changing-shared-knowledge):
temporary sensory traces gain support from related independent experiences,
drive association or representation updates, and otherwise fade. It separates
retrieval strengthening from independent confirmation, connects the hypothesis
to sparse-network retention, and identifies bounded replay and immediate
surprise-weighted updates as comparisons. This is not a novelty claim or a
frozen experiment contract.

### Surprise lifecycle: unresolved experience as evidence

Search date 2026-11-01, for the [surprise lifecycle draft](surprise-lifecycle-v1-contract.md).
Queries: MINAS novelty detection in streams; latent-cause memory modification;
Anderson and Schooler 1991; semantic drift compensation; storage and retrieval
strength; coherent gradients; noisy TV and learning progress. Sources also
read: Titans Eqs. 11–15, ATLAS Eq. 9 and its memorization note.

- [MINAS, de Faria, Carvalho and Gama, 2016](https://repositorio.inesctec.pt/handle/123456789/5309)
  **[abstract/search record]**: stream examples the model cannot explain are marked
  unknown, and groups of them become new patterns. **[familiar, full text not
  obtained]** a short-term memory holds the unknowns and they age out. Difference:
  clusters unlabeled examples to find classes; no durable-update routing.
  **[hypothesis]** The closest stream-mining relative of the accumulated-surprise
  proposal. Read in full before freezing.
- [Gershman et al., 2017](https://elifesciences.org/articles/23763) **[read: model
  section]**: a time-sensitive Chinese restaurant process, with a power-law
  temporal kernel, decides whether a trial shares a latent cause with old trials;
  delta-rule updates are scaled by the posterior. Longer gaps make assignment to
  an old cause less likely. Difference: Pavlovian conditioning model with few
  stimuli. **[hypothesis]** Far-apart recurrence is inherently ambiguous between
  "same cause" and "new cause", and its theory treats that as inference.
- [Titans](https://arxiv.org/html/2501.00663v1) **[read: Eqs. 11–15]**:
  `M_t = (1 − α_t)M_{t−1} + S_t`, `S_t = η_t S_{t−1} − θ_t∇‖M(k_t) − v_t‖²`, with
  α, η, θ data-dependent. [ATLAS](https://arxiv.org/pdf/2505.23735) **[read: Eq. 9,
  arXiv v1]**: minimizes `Σ γ_i‖M(k_i) − v_i‖²` over the last c tokens, c = 1 being
  the delta rule. Its γ are input-dependent gates that can prune inside the window,
  so selection there is learned, within a window fixed by recency. **[read]** The
  authors state that no persistent learning typically carries over once the memory
  is cleared. Difference from our use: constants replace learned controls.
  [Proceedings version](https://raw.githubusercontent.com/mlresearch/v306/main/assets/behrouz26b/behrouz26b.pdf)
  **[read: pp. 5-6, Appendix G]**: the same rule is Eq. 5 there, and OmegaNet's update
  is `M_t = alpha_t M_{t-1} - grad sum gamma_i ||M(phi(k_i)) - v_i||^2` with phi a
  polynomial kernel. So `omega` in the lifecycle contract is this update with
  gamma = 1, phi the identity and constant alpha and rate; it lacks the gates and the
  kernel, and ATLAS's Muon optimizer. Appendix G: with c = 1 and gamma = 1 plus momentum
  this is the Titans memory; with a linear memory, gamma = 1 and c the whole context it
  is least squares, which the authors expect to suffer from having no pruning.
- [Anderson and Schooler, 1991](https://www.psychologicalscience.org/journals/psychological-science/j.1467-9280.1991.tb00174.x/)
  **[abstract/search record]**: memory availability relates to frequency, recency
  and pattern of exposure, and environmental need falls as a power of the retention
  interval. **[hypothesis]** A single store with such a priority is the baseline any
  intermediate level must beat.
- [Semantic drift compensation, Yu et al., 2020](https://arxiv.org/abs/2004.00440)
  **[search record]**: estimates old prototypes' drift from current data, without
  exemplars. **[hypothesis]** Baseline for retrieval-driven key refresh.
- [Coherent gradients, Chatterjee, 2020](https://arxiv.org/abs/2002.10657) and
  [Chatterjee and Zielinski, 2020](https://deepai.org/publication/making-coherence-out-of-nothing-at-all-measuring-the-evolution-of-gradient-alignment)
  **[abstract]**: gradients from similar examples reinforce; per-example coherence
  also reaches high values on random labels. **[derived]** Alignment alone does not
  separate shared structure from memorization.
- [Learning progress against irreducible noise](https://arxiv.org/abs/2509.25438)
  **[abstract]**: unlearnable transitions give prediction error but no progress.
  Difference: exploration reward, not memory consolidation. **[hypothesis]** Scoring
  candidate updates on later experience should reject repeating noise.
- [Bjork's new theory of disuse](https://bjorklab.psych.ucla.edu/wp-content/uploads/sites/13/2021/01/RABjorkELBjorkJARMAC2020ForPostingSingleSpaced.pdf)
  **[search record]**: storage and retrieval strength are separate; unused memories
  lose accessibility rather than storage.

**[derived]** Under FIFO eviction a singleton's reach is traces held / surprise
rate, and any online rule must treat a cause's first occurrence like a one-off. No
match was found in these searches for residual grouping with prequentially scored
shadow updates routed to binding or shared stores. Not a novelty claim; the
searches were few and MINAS's full text is unread.

### Sleep: consolidation into persistent parameters

Reading date 2026-11-01. User supplied the
[Google Research overview](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/);
followed its link to [Language Models Need Sleep](https://arxiv.org/pdf/2606.03979)
(v2). **[read: introduction, sections 3.1–3.4 excerpts, section 4 results
excerpts; not a full proof, implementation or compute audit]**.

**Source evidence [read].** Sleep transfers fast memory into slower parameters
through distillation and imitation learning, activates additional low-rank
experts, and rehearses synthetic examples. Faster experts are reset after
transfer. Expansion can use preallocated masked parameters. The paper reports
retention improvements in sequential language learning and long-context tasks.

**Difference [derived from the read mechanism and our contract].** This is
direct prior work for temporary-to-durable consolidation. It does not by itself
establish our narrower claim: that independent later sensory outcomes can
validate unresolved surprises under a fixed total byte budget. Synthetic
rehearsal can transfer an existing belief without supplying independent
evidence that it is correct. Neither observation is a claim that Sleep fails.

**Program implication [hypothesis].** Before freezing the lifecycle contract,
consider a periodic consolidation control using the same bounded buffer,
reader, observations and total update allowance. Compare scheduled replay or
distillation with evidence-triggered consolidation, so a gain cannot be
attributed solely to delaying updates. This would be a small control inspired
by consolidation, not a reproduction or test of Sleep. Count dormant capacity,
teacher state, synthetic generation and consolidation compute if implementing
a closer variant. Record quality versus total cost, including offline work.

**Open reading.** Audit the paper's capacity trajectory, consolidation schedule,
training budgets and controls before making any quantitative comparison. The
broad consolidation motivation is established prior work; any contribution
claim here must concern the specific evidence-selection mechanism and fixture.

### Sleep: scheduled consolidation and dreaming

Reading date 2026-11-01. [Behrouz et al., "Language Models Need Sleep", arXiv
2606.03979v2](https://arxiv.org/abs/2606.03979) **[read: introduction, §3.2–3.4,
§4 tables, §4.2, appendix on self-distillation; appendix B and figure values not
read]**, from the [Google Research post](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/).

- **Shown.** A chain of memory blocks with ordered update frequencies. At step
  multiples of chunk sizes, a new low-rank expert is added to the slower block, all
  other parameters are frozen, the faster block is distilled into it (on-policy
  distillation plus imitation reward), and the sender's experts are reset. Then
  dreaming: generate synthetic samples with a randomly added expert, keep top-k by
  a gradient-based score plus b random, fine-tune an isolated copy on each, and
  reward generation if downstream measure τ improves (Eq. 5). Reports on sequential
  Manchu and Kalamang translation that performance rises with consolidation stages
  (Figure 5, values not read). No-context SQuAD: base 31.9, SEAL 46.7/43.2, Sleep
  48.9/46.2 (n = 1 / n = 200); no dreaming 35.7/36.2; without gradient selection
  47.1/45.2; without the random expert 48.0/44.7. ARC: 80% on 8 held-out tasks after
  filtering unsolvable ones. Math reasoning gains of 1–3 points. The tables read show
  no intervals.
- **Differs.** LLMs with task measures; a text world without bounded total memory;
  trigger is a fixed schedule. Selection applies to dreams, not to which experience
  is consolidated. No exhaustion behaviour is given for the pre-allocated experts.
  It frames forgetting as "insufficient capacity". Whether τ uses labels is not
  stated in the sections read, and it follows SEAL (not yet read).
- **[derived]** In the SQuAD ablation, nearly all gain comes from dreaming, and little
  from gradient selection or memory levels, on one benchmark without intervals. So
  it does not establish that the consolidation hierarchy causes retention there.
  Upward distillation into frozen-protected new parameters resembles our
  [retention remedies](retention-remedies-v1-results.md) destination. There, on M,
  `consolidate-cache` 0.459 against `rehearse-M` 0.471 and `frozen-snapshot` 0.502,
  and `consolidate-random` 0.273: uninformative cues transferred far less. Different
  scale and task, so context only. **[hypothesis]** Dream quality may matter for the
  same reason.
- **[hypothesis]** Scheduled unselective consolidation is the alternative the
  accumulated-surprise proposal must beat. Resetting the fast block at each sleep
  also ends any evidence that has not resolved yet, so it should struggle with
  evidence spanning sleeps, unless the slow block accumulates it. Its frequency chain
  is an established form of the intermediate level in the
  [notes](continuous-sensory-memory-notes.md), and should be a matched-resources
  comparator in any test of whether a middle level earns its place.

**Sleep against merging units (2026-11-02, §§2.2–3.4 reread).** **[read]** Sleep's
consolidation moves knowledge between time scales: it adds a low-rank expert to the
slower block, freezes all else, distills from samples the teacher generates, not raw
data, then resets the sender's experts. Capacity grows at each sleep. **[derived]** It
never asks whether two stored things are the same. The
[consolidation pilot](sense-consolidation-v1-pilot.md) asks only that, in one store,
at fixed capacity, keeping raw traces. So the two are complementary, and the word
covers both. **[hypothesis]** Merging could prepare a store for transfer to a long-term
network, which this project has not combined. Generated cues in place of stored traces
would cut the pilot's main storage cost, but `consolidate-random` above warns that
uninformative cues transfer poorly.

### Relevant update: several experiences together

Search date 2026-11-01, for the [relevant update draft](relevant-update-v1-contract.md). Sources: arXiv pages of the works below; ATLAS proceedings pp. 5-6 and Appendix G, recorded above.

- [Maximally interfered retrieval, Aljundi et al., 2019](https://arxiv.org/abs/1908.04742) **[abstract]**: replays stored samples whose predictions a coming update would most worsen, with less forgetting than random replay reported. Difference: it chooses memories to protect from an update. **[hypothesis]** A candidate for what to rehearse, and a contrast with choosing experiences to form an update.
- [A-GEM, Chaudhry et al., 2018](https://arxiv.org/abs/1812.00420) **[abstract]**: an efficient form of GEM, reported about as cheap as EWC. The constraint itself was not on the page read. **[hypothesis]** Baseline family for protecting old knowledge; read before use.
- [Orthogonal weight modification, Zeng et al., 2018](https://arxiv.org/abs/1810.01256) **[abstract]**: learns context-dependent mapping rules online from about ten samples per rule without catastrophic forgetting. Difference: the setting and networks differ, and a context module supplies context. **[hypothesis]** Directly relevant to few-example rules; a low-rank form suits a bounded budget. Read before use.
- [von Oswald et al., 2022](https://arxiv.org/abs/2212.07677) **[abstract]**: linear self-attention can implement gradient descent on a regression loss. ATLAS Appendix G attributes a recursive least-squares memory to them; the abstract does not describe one, so this is **secondary**.

**[derived]** Omega's window, Titans' single step and least squares on a whole context are one family in ATLAS Appendix G, varying c and optimizer. So an update-rule test can vary them inside one rule, with γ the published slot for experience selection.

### Long-term memory: a network beside sparse relations

Reading date 2026-11-01, for the [long-term memory draft](long-term-memory-v1-contract.md).

- [Nested Learning and Hope, Behrouz et al., 2025](https://arxiv.org/abs/2512.24695) **[abstract; §7 through a page reader, not the full paper]**: memory as a chain of blocks with a spectrum of update frequencies. Block l updates every C(l) steps, gradients summed over the chunk (Eq. 71), with blocks nested, sequential or independent and aggregated (Eqs. 72-74). §7.1 argues that forgetting in one block is mitigated because older knowledge persists in lower-frequency blocks. No forgetting numbers were in the part read. Difference: Transformers on language tasks, and blocks in one gradient flow; ours is detached and trained on residuals. **[hypothesis]** A low update frequency may slow interference in a long-term network.
- **[derived]** Detaching memory and training it on the readers' errors leaves the host's weights bitwise unchanged, which removes the transfer cost seen with dense units inside the host, and leaves only the combined answer at risk.
- **[familiar; read before use]** Momentum encoders (MoCo) for stable keys; sparse distributed activation and k-winners for limiting interference.

No match found in these few searches for a neural memory trained on sparse readers' residuals beside a relational core. Not a novelty claim.

### Interference protection after the long-term-memory pilot

Reading date 2026-11-01. Revisited primary sources for retaining A while
learning B: Sleep §§2.2, 3.2–3.3; Hope §7.1; and the OGD proceedings abstract.
No new experiment is frozen by these notes.

- **[read]** [Sleep](https://arxiv.org/html/2606.03979v1#S3.S2)
  allocates a new low-rank expert to avoid interference with previously
  consolidated knowledge. Knowledge seeding updates expanded parameters;
  fast experts are subsequently reset. Preallocated masked capacity is an
  implementation option. **[derived]** This is protection and allocation,
  not merely a larger fully plastic MLP. It consumes capacity and does not
  establish indefinite retention at fixed bytes. Protected weights also need
  a preserved input representation and retrieval path.
- **[read]** [Hope §7.1](https://arxiv.org/html/2512.24695v1#S7.SS1)
  uses multiple memory blocks with distinct frequencies and knowledge transfer;
  its retention argument depends on knowledge surviving in other blocks.
  **[derived]** Sweeping C for one memory does not test that mechanism. Sleep
  §2.2 notes that multiple timescales can still forget when blocks update,
  motivating additional consolidation.
- **[abstract]** [Orthogonal Gradient Descent, Farajtabar et al. 2020](https://proceedings.mlr.press/v108/farajtabar20a.html)
  projects new-task gradients into directions intended to preserve old-task
  outputs without retaining old raw examples. **[derived]** This is a direct
  alternative to parameter isolation; retained gradient-subspace state must
  count toward memory. **[open]** Read the full algorithm and approximation
  limits before specifying it for this nonlinear network.
- **[derived from implementation]** Top-k activation does not reserve disjoint
  parameters for earlier associations: units can be reused, and learned
  key/value projections and output bias/scale remain shared. Zero explicit
  decay does not constrain B's gradient to preserve A. **[hypothesis]** Compare
  protected allocation and constrained updates on old recall during new
  acquisition, with replay as a reference, rather than another width/frequency
  sweep. This targets interference directly.

### Interference in a long-term network

Search date 2026-11-01, after the [long-term memory pilot](long-term-memory-v1-pilot.md), where pairs in a network fell from 0.52-0.59 to 0.16-0.23 after a second set. Search records and abstracts only, unless stated; read before use.

- **Sparse local memory.** [Bricken et al., 2023, SDMLP](https://arxiv.org/abs/2303.11934) **[search record]**: Top-K activation, no bias terms, L2 normalization and non-negativity give continual learning with no task labels, boundaries or replay; momentum optimizers go stale with high sparsity; ablation finds each component necessary. [Shen, Dasgupta and Navlakha, 2021](https://arxiv.org/abs/2107.07617) **[search record]**: fly circuit: sparse high-dimensional random expansion, then only synapses from active neurons to the associated output change, without backpropagation. [Lan and Mahmood, 2023](https://arxiv.org/abs/2310.01365) **[search record]**: sparse gradients matter beside sparse representations. **[derived]** Our `k-sparse` had biases, signed tanh units, no normalization, momentum 0.9 and moving learned projections, so it was not a test of these. Translation memory's one-step associative memory, a random sparse expansion with local writes, kept 0.907 of old words at 1,024 units, 41 active, and lost 0.02 on batch 1 over the schedule, on frozen keys: project evidence for this family.
- **Gating to non-overlapping units.** [Masse, Grant and Freedman, 2018](https://arxiv.org/abs/1802.01569) **[search record]**: mostly non-overlapping units per task; gating alone only partly helps across 100 tasks; with synaptic stabilization, little forgetting. [Iyer et al., 2021](https://arxiv.org/abs/2201.00042) **[abstract]**: active dendrites and sparsity route by context. Difference: context signals are given or inferred at task level. **[hypothesis]** A frozen key could serve as context per item.
- **Protecting allocated units.** [Serra et al., 2018, HAT](https://arxiv.org/abs/1801.01423) **[abstract]**: learned hard masks conditioned on previous tasks' masks. Task-based. **[familiar]** PackNet, SupSup. Difference: task identity and boundaries; a stream has neither.
- **Importance of weights.** [Kirkpatrick et al., 2016, EWC](https://arxiv.org/abs/1612.00796) **[abstract]**: slows learning on weights important for earlier tasks. **[familiar]** Synaptic intelligence and memory aware synapses estimate importance online, and task-free variants exist. Bricken et al. report combining SDMLP with EWC on CIFAR-10.
- **Multi-timescale synapses.** [Benna and Fusi, 2016](https://www.nature.com/articles/nn.4401) **[search record]**: synapses with several internal variables store many memories over long timescales, capacity roughly linear in synapses. **[hypothesis]** Hope's low-frequency blocks are a coarser relative.
- **Replay.** [Shin et al., 2017](https://arxiv.org/abs/1705.08690) **[abstract]**: a generator interleaves synthetic past data, storing none. Retention remedies found bounded rehearsal effective here, on marked pairs.

Follow-up reading, 2026-11-01: [sparse local memory notes](sparse-local-memory-notes.md)
records primary-paper excerpts for SDMLP, FlyModel and Elephant, and maps the
user's unit-vector routing proposal to address/content memory. Distinguishes
sparse activation from local parameter updates, records static-manifold and
optimizer limitations, and states the conditions under which disjoint writes
protect old reads. No experiment frozen.

The [shared-core sparse memory draft](shared-core-sparse-memory-v1-contract.md)
first asks whether one core can hold both relations and the identity of new
symbols, since a code trained only on relations read 0.11 and 0.14 on 90-way
identity on existing caches (seeds 392, 393; exploratory). It then tests local
content writes with learned addresses on an address code that passes: units are
allocated on mismatch by a vigilance threshold, and addresses follow the cues
they take. Protection of old reads is derived and conditional. Associative
retrieval is deferred to its own contract. The closest established methods are
adaptive resonance theory and leader clustering for the addresses and Kanerva's
sparse distributed memory for the fixed-address reference, all **[familiar; read
before use]**.

## Shared output scorer and naming-only transfer

Added 2026-11-04, for the [shared output v1 contract](shared-output-v1-contract.md). Every
source is **[familiar]** (recalled, not re-read for this entry).

**What the sources showed.**
- **1-N scoring in knowledge-graph completion.** ConvE (Dettmers et al. 2018) encodes
  (head, relation) once and scores every entity through one scorer. TransE (Bordes et al. 2013)
  and NTN (Socher et al. 2013) define other shared scoring functions over triples.
- **Cross-encoders** (Humeau et al. 2020) score a query and a candidate jointly. They are more
  accurate than separate embeddings and cost one pass per candidate, hence retrieve-then-rerank.
- **Contrastive predictive coding** (van den Oord et al. 2018) scores candidates for the next
  item instead of regressing its embedding.
- **Selective classification** (Chow 1970; Geifman and El-Yaniv 2017) and **open-set rejection**
  (Scheirer et al. 2013): abstention at a threshold. Softmax scores are overconfident off the
  training distribution (Hendrycks and Gimpel 2017).
- **Acquired equivalence** (Honey and Hall 1989) and **stimulus equivalence** (Sidman and Tailby
  1982): stimuli trained to a common outcome come to share other associations.
- **SCAN add-primitive** (Lake and Baroni 2018): sequence models taught a primitive in isolation
  failed to compose it. Meta-learning across many such episodes succeeded (Lake and Baroni
  2023).
- **Inductive entity embedding** from a few links (Hamaguchi et al. 2017).
- **Key–value memory reading** (Sukhbaatar et al. 2015; Miller et al. 2016) and **modern Hopfield networks** (Ramsauer et al. 2020):
  a read returns a weighted stored value in the space of the stored patterns, which can feed the next hop. Entity linking resolves a
  mention to an entity before querying its relations.
- **Representation-mediated learning** (Holland 1981): a stimulus that evokes another's representation inherits its associations,
  the proposed mechanism of acquired equivalence.

**How the setting differs.** These are symbolic entities or text tokens, not perceptual codes
through a sparse core. There is no continual relearning in these sources. The equivalence
studies are behavioural.

**Program implications.**
- **[derived]** A shared scorer gives recall and verification one logit, so their agreement
  holds by construction. It does not tie the slot a name was taught in (the `same` source) to the
  slot it is tested in (the history's current item). Transfer therefore still depends on the
  name's code being substitutable. The contract measures this with a substitution bound and a
  nearest-count diagnostic.
- **[derived]** A scorer removes the squared-distance pull of candidates toward a predicted
  point, which is the relearning contraction route identified locally. It may move
  interference into the shared scorer.
- **[derived]** Routing every relational slot through identification (a grounded participant state) holds substitutivity by
  structure: a name inherits relations to the degree it is identified. Stage 0 supports this as local evidence: grounded 0.56 / 0.50
  against raw 0.39 / 0.27 ([stage 0](shared-output-v1-stage0.md)).
- **[analogy]** Acquired equivalence suggests that equality training can carry other
  associations to the new item. Whether it does in this core is the open question.

### Pilot follow-up: preserve identification before redesigning training

Discussion 2026-11-04; proposals, not a frozen contract or authorization to run.

- **[read: local pilot write-up]** The [pilot](shared-output-v1-pilot.md) reports
  that replacing names with recalled participants at evaluation raises block-3
  `gp` N1 from 0.47 to 0.77. Grounding throughout training damages familiar
  continuation. Gradient starvation and soft-read blurring remain confounded.
- **[derived]** First compare direct, learned-participant and harness-supplied
  correct-participant reads on the same existing checkpoints at every read point.
  The last is a diagnostic control, not an available model capability. This can
  separate identification failures from failures downstream without retraining.
- **[abstract]** Chaudhry et al., [On Tiny Episodic Memories in Continual
  Learning](https://arxiv.org/abs/1902.10486), studies replay from small episodic
  memories. Search on 2026-11-04: `site.arxiv.org continual learning experience
  replay tiny episodic memories 2019`; abstract-level search result reviewed.
  This is a standard retention baseline, not evidence that replay solves this
  core's naming problem or rejection of unfamiliar symbols.
- **[analogy / untested]** Compare raw training with and without replay of
  naming-only matching evidence, using frozen sensory traces rather than images.
  Evaluate both direct and grounded reads; keep names out of relational teaching.
  Match total update and row budgets, disclose replay exposures and retained bytes,
  and report selection/training/read costs separately under the computation rules.
  Diagnose grounded-training failures separately if that architecture remains a
  research objective. No confirmation criteria are set by this discussion.

**Added 2026-11-04 for the [K arms](shared-output-v1-k-arms.md)** (all **[familiar]**).
- **Bi-encoders** (DSSM, Huang et al. 2013; dense passage retrieval, Karpukhin et al. 2020) score ⟨Q(query), K(candidate)⟩:
  cheaper over many candidates than cross-encoders and less accurate (Humeau et al. 2020).
- **Shared embeddings across positions.** Siamese verification (Bromley et al. 1993) and contrastive metric learning (Chopra,
  Hadsell and LeCun 2005) use one encoder on both sides of a sameness judgment. TransE, DistMult (Yang et al. 2015) and ComplEx
  (Trouillon et al. 2016) share an entity's embedding across head, tail and candidate positions, which is how evidence about an
  entity in one position reaches a query in another.
- **[derived]** A key tower over candidates alone does not reach the query slot a name is tested in. One K applied to slots
  and candidates does: the sameness loss then acts in the space every relation reads.
- **Known failures:** collapse of a shared encoder under sameness alone; symmetric scores when the query ignores slot order; a
  dot product accepts one half-space per query, which limits relations with separated valid fillers.

## Relation codes, relational bottleneck and context normalization

Added 2026-11-05 for [relation codes check v1](relation-codes-check-v1.md). [familiar] sources, recalled.
- **Relations as offsets in entity space:** TransE (Bordes et al. 2013), word2vec analogies. A relation code computed from two
  entity codes inherits any distortion of those codes; part A measured this (pair relation reads equal identity reads).
- **Separate relational processing:** Relation Networks (Santoro et al. 2017); ESBN (Webb, Sinha and Cohen 2021) keeps a key
  pathway that never sees object features; CoRelNet (Kerg et al. 2022) and the relational bottleneck (Webb et al. 2023) pass on
  only similarities between objects; Abstractors (Altabaa et al. 2023). All report out-of-distribution generalization of
  relational rules to new objects.
- **Temporal context normalization** (Webb et al. 2020): standardizing embeddings over a task context lets relational rules
  extrapolate. It removes a per-context shift and scale, which matches the bend measured in the two-script reads.
- **One space or two:** tensor product representations (Smolensky 1990) bind roles and fillers from separate spaces; holographic
  reduced representations (Plate 1995) bind in one. The Tolman–Eichenbaum Machine (Whittington et al. 2020) learns a structural
  code once and binds new sensory objects to it.
- **[program implication, measured]** what survives interference in the pilot is order within a kind's set, not pair relations;
  context-level structure is the candidate to store.

## Consistency critic, probe selection and asking

Added 2026-11-05 for [consistency critic v1](consistency-critic-v1.md); design notes in
[learned consistency critic](learned-consistency-critic-notes.md). Searches 2026-11-05: `Settles active learning literature
survey 2009 query by committee`; `Seung Opper Sompolinsky 1992 query by committee COLT`; `Dasgupta "Two faces of active
learning" sampling bias`; `Arazo pseudo-labeling confirmation bias`; `Li Hoiem Learning without Forgetting`; `Shazeer sparsely-gated
mixture-of-experts`; `Shim joint active feature acquisition`; `Heckerman dependency networks JMLR 2000`; `BeliefBank Kassner`;
`ConCoRD Mitchell 2022`; `Set Transformer Lee`; `Neural LP Yang Cohen 2017`. Abstracts and search excerpts inspected; no full
texts read.

- **Critic as masked conditional prediction = a dependency network.** **[abstract]** [Heckerman et al.
  2000](https://jmlr.org/papers/v1/heckerman00a.html) learn one conditional distribution per variable given the others (graph
  possibly cyclic) instead of a joint model, and extract joint predictions by Gibbs sampling. The critic is that estimator
  over operator outputs. **[familiar]** It is also pseudo-likelihood (Besag 1975) and BERT-style masked prediction. **[derived]**
  Conditionals learned this way need not be consistent with one joint distribution; a critic used only to flag one masked
  output at a time does not need them to be.
- **Repair from consistency = BeliefBank and ConCoRD, with the constraints learned.** **[abstract]** [BeliefBank (Kassner et
  al. 2021)](https://arxiv.org/abs/2109.14723) keeps a language model's answers in a memory, revises clashing beliefs with
  weighted MaxSAT over given constraints, and re-queries with known beliefs as context; it reports better accuracy and
  consistency. [ConCoRD (Mitchell et al. 2022)](https://arxiv.org/abs/2211.11875) scores pairwise compatibility of candidate
  answers with an NLI model and solves weighted MaxSAT, with no retraining. **[derived] Differences:** both use a symbolic
  solver and hand-given or NLI-given relations; here the dependencies are learned from examples and repair stays neural (the
  user's purely-neural requirement). Their improvement is context, not a prediction for this system.
- **Probe selection = active feature acquisition and sparse routing.** **[abstract]** [Shim, Hwang and Yang
  (NeurIPS 2018)](https://papers.neurips.cc/paper/2018/hash/e5841df2166dd424a57127423d276bbe-Abstract.html) choose features
  one at a time at test time, trading accuracy against acquisition cost, with an order-invariant set encoding of acquired
  features and a reinforcement-learned policy. [Shazeer et al. 2017](https://arxiv.org/abs/1701.06538) route each input to a
  sparse top-k of experts with a learned gate, for capacity without proportional compute. **[derived]** The v1 selector is a
  one-shot top-k gate distilled from leave-one-out influence, not a sequential policy; a sequential acquisition policy is the
  stronger known alternative and is deferred.
- **Set input for the critic.** **[abstract]** [Set Transformer (Lee et al. 2019)](https://arxiv.org/abs/1810.00825) models
  interactions among set elements with attention, in time linear in set size via inducing points. v1 uses the simpler
  DeepSets mean pool (**[familiar]**, Zaheer et al. 2017); interactions across units then come only through the head.
- **Learned rules over relations.** **[abstract]** [Neural LP (Yang, Yang and Cohen 2017)](https://arxiv.org/abs/1702.08367)
  learns first-order rules end to end, with attention as rule confidences, compiled from a differentiable logic (TensorLog).
  **[derived]** It builds in the chain-rule form; the critic builds in only which outputs are grouped into one unit.
- **Asking = active learning.** **[abstract]** [Seung, Opper and Sompolinsky
  (1992)](https://www.sciweavers.org/node/177772) query where a committee trained on the same data disagrees most; in their toy
  models error falls exponentially in the number of queries, against an inverse power law for random sampling.
  [Settles (2009)](https://minds.wisconsin.edu/handle/1793/60660) surveys query strategies (uncertainty sampling,
  query-by-committee, expected model change). [Dasgupta (2009/2011)](https://mlanthology.org/alt/2009/dasgupta2009alt-two)
  treats sampling bias as the basic obstacle: adaptive querying can converge to a worse classifier even with unlimited labels;
  remedies are importance weighting or managing sampling regions. **[derived]** Here the disagreement is among one system's
  operator outputs, not among models; uncertainty sampling (the reader's own margin) is the cheaper established baseline.
- **Repair towards critic predictions = self-training.** **[abstract]** [Arazo et al.](https://arxiv.org/abs/1908.02983) find
  naive pseudo-labelling fits its own wrong predictions (confirmation bias); mixup, label noise and a minimum number of
  labelled samples per batch reduce it. **[derived]** Repair needs retained teaching evidence in every update.
- **Output preservation = Learning without Forgetting.** **[abstract]** [Li and Hoiem](https://arxiv.org/abs/1606.09282) keep
  old-task outputs by distillation on new-task data while fine-tuning. It is the standard form of the anchor-preservation loss.
- **Confidence.** **[abstract]** Guo et al. 2017 (above, critic notes): neural confidence is poorly calibrated; this does not
  make margin a weak error detector on in-distribution data. **[derived]** v1 therefore reads whether conflict adds to margin.
- **Error detection baselines.** **[abstract]** [Hendrycks and Gimpel 2017](https://arxiv.org/abs/1610.02136): the maximum
  softmax probability separates misclassified from correct examples (AUROC, AUPR) across vision, language and speech, though
  poorly calibrated; it is the baseline the critic's margin comparison stands for. [Jiang et al. 2018, trust
  score](https://arxiv.org/abs/1805.11783): agreement with a modified nearest-neighbour classifier flags errors with higher
  precision than the classifier's confidence in their tests. [Lakkaraju et al. 2017](https://arxiv.org/abs/1610.09064):
  high-confidence errors ("unknown unknowns") arise from systematic training bias and cannot be found by confidence-based
  active learning; they search data partitions with a bandit under an oracle budget. Searches 2026-11-05: `Hendrycks Gimpel
  baseline detecting misclassified`; `Lakkaraju unknown unknowns AAAI 2017`; `Jiang Kim Guan Gupta To Trust Or Not To Trust`.
  For [consistency critic v1 follow-up](consistency-critic-v1-confident.md).

## Moving representations, representational drift and registration (added 2026-11-05)

For the [moving-representation notes](moving-representation-notes.md). All sources **[familiar]**, recalled and not
re-read; read before a contract cites them.

- **Representational drift with stable behaviour.** Driscoll et al. 2017 (parietal cortex, Cell), Schoonover et al. 2021
  (piriform, Nature), Deitch, Rubin and Ziv 2021 (visual cortex, Current Biology) and Marks and Goard 2021 (visual cortex,
  Nature Communications) report single-unit tuning changing over days to weeks while the animal's behaviour is stable.
  Rule et al. 2020 (eLife) show the drift concentrates in directions orthogonal to a stable linear readout, so task
  information survives in a changing population. Masset, Qin and Zavatone-Veth 2022 review proposed functions.
  **[derived]** The analogue here: relations learned on a slow core frame are the readout, and what moves is the core's
  own object encoder on frozen sense codes. Locally the [two-script reads](two-script-reads-v1.md) and
  [relation codes check](relation-codes-check-v1.md) show the reading against collections failing while the codes
  stay separable, and order surviving one block back only, so the analogue is partial.
- **Drift as implicit regularization.** Ratzon, Derdikman and Barak 2024 (eLife): noise in learning walks the solution
  along flat directions of the loss, so pinned directions are those the loss constrains. **[derived]** Kinds far from
  the present loss are flat; near kinds are partly pinned through shared features, which matches the
  [drift measurement](sense-drift-structure-v1.md) (near-family maps predict 0.52–0.86 of movement after a change, far
  ones none) and the [natural-image pilot](natural-memory-v1-pilot.md).
- **Self-healing codes.** Rule and O'Leary 2022: a Hebbian and homeostatic readout tracks drift if the coarse geometry of
  the variable is preserved (in [reading notes](natural-memory-prior-work.md)). **[derived]** Coarse geometry is kept
  one block back and not two in the relation codes check.
- **Weight-importance against output-distillation penalties.** Kirkpatrick et al. 2017 (EWC) and Zenke, Poole and
  Ganguli 2017 (SI) act on weights; Li and Hoiem 2016 (LwF) distils outputs on present data. **[derived]** They should be
  predicted differently here: a weight penalty can pin a far absent kind, output distillation only where present data
  shares its features. Not run in this program; the [retention remedies contract](retention-remedies-v1-contract.md)
  excluded them. Known failure: protection degrades as the number of tasks grows, and importance estimates assume the
  old data distribution. The target is the core's object encoder, since the senses are frozen.
- **Adapters and routing.** Rebuffi, Bilen and Vedaldi 2017 (residual adapters) and Aljundi et al. 2017 (Expert Gate,
  in reading notes): per-domain parameters on a shared trunk avoid forgetting but need the domain at test time, chosen
  by a gate. **[read: local results]** Routing by frozen sense code is partly tested here: label-free centres read like
  told ones on streams where kinds arrive in runs ([adapt pilot](sense-adapt-v1-pilot.md)), and no growth rule matches
  one centre per kind on all four stress streams, with batch-mean rules failing on interleaved and gradual streams
  ([growth pilot](sense-growth-v1-pilot.md)). **[derived]** A registration per kind is this family and inherits that
  cost.
- **Registration of embedding spaces.** Conneau et al. 2018 (Procrustes alignment of word-embedding spaces, with a small
  seed dictionary or none); Mikolov, Le and Sutskever 2013 (linear maps between languages); Webb et al. 2020 (context
  normalization, the unsupervised per-kind affine case already in `src/relation_codes.py`); Shen et al. 2020 (backward
  compatibility as a training objective, in reading notes). **[read: local results]** Context normalization half helps
  in the relation codes check (`two-ctx` 0.62 against `two` 0.50; `count-ctx` 0.46 against `count` 0.69), which says the
  rest of the bend is not affine; codes stay 0.99 separable with labels, and 0.84–0.87 for untaught Thai
  ([equality diagnostics v2](equality-diagnostics-v2.md)). **[derived]** The informative test is savings: labels needed
  by a per-kind map for a taught, drifted script against an untaught one, from core and from sense codes.
- **Unmatched versus stale.** **[derived]** For one item, novelty and staleness give the same internal signal (nothing
  matches well); open-set rejection baselines (Hendrycks and Gimpel 2017, in the critic section) detect the signal but
  cannot name its cause. At the population level they separate: many once well-matched readings losing margin together
  is drift. With memory keyed on frozen senses ([sense stable pilot](sense-stable-v1-pilot.md): 0 of 5,400 reads drift),
  the place to measure it is the core's readings. The single case needs outside evidence: a second sense, rehearsal, or
  asking.

## Drift remedies: regularization, rehearsal and per-kind adapters

Added 2026-11-05 for [drift remedies v1](drift-remedies-v1.md), from the [moving-representation notes](moving-representation-notes.md).
Searches 2026-11-05: `Kirkpatrick 2017 PNAS elastic weight consolidation Fisher diagonal`; `Zenke Poole Ganguli synaptic
intelligence`; `Pellegrini latent replay 1912.01100`; `van de Ven Siegelmann Tolias brain-inspired replay`; `van de Ven Tolias
three scenarios 1904.07734`; `Rebuffi Bilen Vedaldi residual adapters`; `De Lange continual learning survey`; `Yu semantic drift
compensation`; `Moschella relative representations`; `Rabanser Failing Loudly`; `hubness CSLS cross-lingual`; `savings relearning
catastrophic forgetting`. Abstracts and search excerpts inspected; no full texts read.

- **Taxonomy.** **[abstract]** [De Lange et al. 2021](https://arxiv.org/abs/1909.08383) group continual-learning methods into
  replay, regularization and parameter isolation, and compare them on memory, computation and storage. The notes' three
  remedy places are this taxonomy.
- **EWC.** **[abstract / search excerpts]** [Kirkpatrick et al. 2017](https://core.ac.uk/download/81116384.pdf) add a quadratic
  penalty anchoring parameters to the previous task's solution, weighted by a diagonal Fisher estimate. Summaries report the
  constraints accumulate and performance degrades over many tasks. **Synaptic intelligence** ([Zenke, Poole and Ganguli
  2017](https://arxiv.org/abs/1703.04200)) estimates importance online along the training path instead of from a Fisher at the
  end. **[derived]** Storage is constant in the number of kinds but proportional to parameters: here about 2 × 105,610 floats
  (anchor and importance), 845 KB, more than rehearsal stores at small scale.
- **Regularization fails when task identity must be inferred.** **[abstract]** [van de Ven and Tolias
  2019](https://arxiv.org/abs/1904.07734): in class-incremental learning EWC-type methods fail and replay of previous
  experiences seems required; only replay does well in all three scenarios. **[derived]** Here the relation readers are shared
  and are not told the kind; only context normalization uses the kind. This is closer to domain-incremental learning, so the
  literature predicts partial protection from EWC at best.
- **Latent replay.** **[abstract]** [Pellegrini et al. 2020](https://arxiv.org/abs/1912.01100) store activations at an
  intermediate layer instead of inputs; with frozen lower layers this is equivalent to rehearsal from the input, with storage
  and compute savings. If the layers below keep training, stored activations age, which is not disruptive when they train
  slowly. **[derived]** A buffer of frozen sense codes is exactly the frozen-lower-layers case: no aging. It is rehearsal.
- **Generative replay without stored data.** **[abstract]** [van de Ven, Siegelmann and Tolias
  2020](https://doi.org/10.1038/s41467-020-17866-2) replay internal representations generated by the network's own
  context-modulated feedback connections, with no stored data, and report state-of-the-art class-incremental results on
  CIFAR-100. The stronger storage-free alternative; deferred.
- **Residual adapters.** **[abstract]** [Rebuffi, Bilen and Vedaldi 2017](https://arxiv.org/abs/1705.08045) switch one
  network between visual domains with small residual adapter modules, under 10% of the parameters per domain. The domain is
  given. **[read: local results]** Routing without a given domain is the cost measured by the sense growth pilot.
- **Near inputs predict an absent kind's drift.** **[abstract]** [Semantic drift compensation (Yu et al.
  2020)](https://arxiv.org/abs/2004.00440) estimates the drift of old class prototypes from the drift of current-task
  embeddings, exemplar-free. That is the notes' "near present inputs carry partial information".
- **Invariance by anchors.** **[abstract]** [Relative representations (Moschella et al.
  2023)](https://arxiv.org/abs/2209.15430) code each sample by its similarity to a fixed set of anchors, which gives invariance
  to latent isometries and rescalings. **[derived]** That cancels a movement shared by all items, not drift specific to one
  kind while the anchors stay pinned, which is the drift measured here.
- **Detection.** **[abstract]** [Rabanser, Günnemann and Lipton 2019](https://proceedings.neurips.cc/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html):
  two-sample tests on representations from a pretrained classifier detect dataset shift best in their study. The
  population-level drift signal of the notes is this family, applied to the core's own margins.
- **Collisions = hubness.** **[search excerpts]** In cross-lingual embedding mapping a few targets become nearest neighbours of
  many sources (hubness); CSLS ([Conneau et al. 2018](https://arxiv.org/abs/1710.04087)) penalizes hubs. The collision check
  (two forms judged equal to one count) is a hubness signal.
- **Savings.** **[search excerpts]** The relearning savings measure (Hetherington and Seidenberg, in [French
  1999](https://lead.ube.fr/wp-content/uploads/2023/09/000282-catastrophic-forgetting-in-connectionist-networks.pdf)) asks how
  quickly forgotten associations are retrained. French notes not all forgetting is "shallow" in this sense.

## Everyday relations: knowledge-base completion and semantic development (added 2026-11-05)

Survey for [everyday relations v1](everyday-relations-v1.md); the sources and evidence tags are in that contract's prior work
section. In short: the study is small closed-world knowledge-base completion (Hinton's family trees; Socher et al. 2013;
ComplEx). Progressive differentiation and overgeneralization of exceptions are predicted by Rogers and McClelland (2004) and,
exactly for deep linear networks, by Saxe, McClelland and Ganguli (2019). Kemp and Tenenbaum (2008) is the built-in-form
alternative the program excludes. Composition (CLUTRR) is the expected weak point of single-hop scorers. Locally, generic
relations v1 predicts weak fast mapping through a generic reader.

## Backtracking search over middle things (added 2026-11-06, for the conflict search v1 draft)

No search run on 2026-11-06; sources **[familiar]**, local results **[read: local results]**, implications **[derived]**.

- **Conflict loop v1's defects [read: local code]:** the loop's step used the same G_L, S_L and E_L as step 0 with
  gradients on, so the loss on withheld rows trained the one-pass reader; the trigger was recomputed from step 0's
  disagreement each training step and fired on 6% of withheld rows by the end; rows were withheld at random across
  relations, so the relation code was still taught one-pass. Implication: readers must be detached inside any loop or
  search, and whole relations withheld, before a loop can be said to have had to reason.
- **MINERVA** (Das et al. 2018) and **DeepPath** (Xiong et al. 2017): a learned agent walks a knowledge graph
  choosing a relation and next entity per step, trained by reinforcement on reaching the answer, with a readable path.
  Known failures: sparse reward and a beam needed at test. Implication: the forward walk is MINERVA's shape; the draft
  adds backtracking with a trace, two learned routes checking each hop, and a ranking loss from the search's own checks
  as reward shaping. (Added on external review of the first draft, which had missed both.)
- **Neural Theorem Provers** (Rocktäschel and Riedel 2017) and **Conditional Theorem Provers** (Minervini et al. 2020):
  differentiable backward chaining with soft unification and learned goal reformulation; exponential without k-max
  pruning. **Neural LP** (Yang et al. 2017) and **DRUM** (Sadeghian et al. 2019): learned sequences of base relations
  as matrix products over all entities. Difference from the draft: one committed middle at a time, a trace of failures,
  a universal learned reader as the scorer, no rule templates.
- **Expert iteration** (Anthony et al. 2017) and AlphaZero-style training: a proposal network improved from its own
  search's outcomes. Known failure: the evaluator's errors become the proposer's labels. The draft keeps the final truth
  label as the only ground truth and reads whether found paths are true paths.
- **Language-model reasoning [familiar]:** one pass is pattern completion over trained closures; the compositionality
  gap (Press et al. 2022) and out-of-distribution failure of grokked composition (Wang et al. 2024) predict that a
  one-pass reader does not compose beyond what it saw. Chain of thought works because the intermediate is discrete,
  committed, fed back through fixed weights and checkable; Tree of Thoughts (Yao et al. 2023) and
  reinforcement-learned backtracking (DeepSeek-R1, 2025) add search and revision on a frozen base. Unfaithful chains
  (Turpin et al. 2023) motivate reading the path, not only the answer. Implication: freeze the readers, train the
  controller on outcomes, commit the middle, read the program.
- **Negation as failure** (Prolog): exhaustion treated as false. The draft learns what exhaustion means, since the
  world has unknowns.
- **Neural stacks** (Grefenstette et al. 2015; Joulin and Mikolov 2015) and **inhibition of return** (Posner and Cohen
  1984): a fixed stack discipline with learned contents, and exclusion of tried candidates.
- **CLUTRR** (Sinha et al. 2019): facts given at question time force composition; lookup-table models fail on held-out
  chain lengths. Not the draft; the study after it, where the search step becomes a memory hop.
- **Path Ranking Algorithm** (Lao and Cohen 2010) **[familiar]** and the learned-walker literature's exhaustive
  baselines: unguided path enumeration between two entities finds many spurious paths, and with a known rule and a
  correct graph a bounded exhaustive search finds every proof within its depth. **[read: local results]** Conflict
  search diagnostics v1 confirms both on the frozen v1 reader graph: unguided BFS within 5 hops connects 0.97 of false
  pairs; the right program with exhaustive search finds valid proofs for 0.77 of true withheld rows, against 0.13–0.36
  for the trained walkers. Implication: separate learning the program from executing it, and measure the reader graph
  before judging a controller.

## Rule critic binding (2026-11-07)

Reviewed before freezing [rule critic binding v1](rule-critic-binding-v1.md). Sources opened directly: arXiv
1705.11040, 1506.03134, 2209.15430, 1703.06114; abstracts inspected, not full papers.

- **[abstract]** [Rocktäschel and Riedel, NTP](https://arxiv.org/abs/1705.11040) replaces symbolic unification
  with a radial-basis kernel on symbol vectors inside backward chaining. **[analogy]** Explicit cosine comparisons
  between rule atoms and steps borrow soft symbol matching, not the full prover or its guarantees.
- **[abstract]** [Moschella et al., relative representations](https://arxiv.org/abs/2209.15430) uses similarities
  to anchors to support latent-space invariances and communication. **[analogy]** Here anchors are the current rule's
  atoms; the transfer to held-out relation binding is a hypothesis, not a published result.
- **[abstract]** [Zaheer et al., Deep Sets](https://arxiv.org/abs/1703.06114) characterizes permutation-invariant
  set functions and provides a network construction. **[derived]** Summing encoded rules provides order invariance;
  it does not guarantee that logical dependencies survive pooling.
- **[abstract]** [Vinyals et al., Pointer Networks](https://arxiv.org/abs/1506.03134) uses attention to select
  input positions. The proposed cosine-feature critic does not select positions and should not be called a pointer net.
- **[derived]** Alpha-normalization by head-first occurrence preserves variable equality and eliminates sensitivity
  to consistent variable renaming in the present ordered-body rules. This is syntax normalization, not learned
  invariance or proof execution. Exact equality plus the three allowed transitions is the cheaper symbolic reference.
- **[read: local results]** Diagnostic v1's direct arm reaches 0.88 acceptance on held-out instances but 0.54 on
  held-out relations, with 0.154 variable-renaming verdict changes. This motivates a representation control before MIL.
  **[hypothesis]** Relative comparison plus canonical roles repairs binding; this experiment cannot establish
  answer-only learning, multiple-derived-symbol binding, or general logic.

### Binding v1 result and a qualification to the short-string argument

**[read: local results]** [Rule critic binding v1](rule-critic-binding-v1-results.md) reproduces the earlier direct
baseline exactly. Canonicalization alone yields 44.9% held-out-relation valid acceptance; relative matching yields
100% in all four seeds, but accepts 38.9% single-relation and 57.3% nearest-code substitutions. The full criterion
fails in every seed. This supports improving the representation but not deploying this checker.

**[derived, post hoc]** Representability as a pairwise language does not imply identifiability from length≤2
sequence labels. R* and the endpoint-only language R·Σ*·R (plus the one-step R case) agree on all strings of
length 1–2, yet disagree on R S R. Even exhaustive direct short-program supervision cannot force every wrong
internal transition to fail. This qualifies earlier grammatical-inference motivation without changing frozen
historical reports. A local-transition supervision control, or longer distinguishing negative strings, is needed
before assuming that more question/proof labels will identify the desired local checker. The analytical control
is recorded separately from the experiment; it is not a claim about the networks' exact learned mechanism.

## Everyday evidence transfer (2026-11-07)

Before freezing [everyday evidence transfer v1](everyday-evidence-transfer-v1.md), opened primary abstracts:
Garnelo et al. CNP, Vinyals et al. Matching Networks, Kim et al. ANP. No full-paper replication claim.

- **[abstract]** [Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html) learn a shared
  predictor conditioned on small observation sets and demonstrate regression, classification and image completion.
  **[analogy]** Here a context describes a fresh property by examples over frozen everyday knowledge profiles.
- **[abstract]** [Attentive Neural Processes](https://arxiv.org/abs/1901.05761) identify underfitting of observed
  context points and use attention to improve predictions. **[hypothesis]** Query-dependent attention may permit
  explicit exception uptake here. The proposed deterministic classifier is not their full latent NP.
- **[abstract]** [Matching Networks](https://arxiv.org/abs/1606.04080) conditions a prediction on labelled supports
  without fine-tuning. The current component shares that use of context memory but is not a reproduction.
- **[derived]** Retaining frozen readers and separate supports guarantees structural retention; it does not solve
  interference during shared-weight consolidation. Few examples can leave multiple plausible concepts, so evaluate
  prediction, Brier scores and evidence sensitivity rather than demand a unique formal derivation.
- **[derived]** Holding out a generating formula is inadequate if its extension or complement occurs in training.
  Deduplicate extensions before splits; hold out target entities from every adapter-training context/target too.
- **[read: local results]** Everyday v3's threshold-shift failure motivates reporting false alarms with balanced
  accuracy. Rule-critic binding's endpoint shortcut motivates tests of actual application, but its proof-training
  framework is not the architecture target. The user explicitly centers a real-world learner.

### Everyday evidence transfer v1 outcome

**[read: local results]** [Everyday evidence transfer v1](everyday-evidence-transfer-v1-results.md) tested a
support-conditioned classifier over frozen knowledge, without rule/proof inputs. With eight examples it reached
70.1% BA on held-out groupings/entities, against 50.0% without examples and 50.2% with shuffled labels. Entity codes
alone reached 65.2%, oracle profiles 74.2%. No arm met the 75% acquisition gate. These are controlled-fixture results,
not general real-world learning claims.

**[read: local results]** Ridge on the same learned profiles reached 70.9%, and 99.3% explicitly taught exception
accuracy versus 44.0% for the neural adapter. The neural adapter was better with noisy labels (63.8% versus 58.4%)
and missing profile entries (64.3% versus 53.3%); neither mechanism dominates all conditions. A post hoc no-fit audit
found only 57.3% neural exception accuracy at eight examples on fresh practice-distribution episodes as well.

**[derived]** The problem is not confined to new entities, but the run does not distinguish context underfitting,
loss allocation and retrieval geometry. ANP's published context-underfitting motivation remains relevant; this
attention-inspired classifier is not a full ANP reproduction. Generic local adaptation/example memory is a cheaper
established comparison before adding architecture. Frozen-reader retention here is guaranteed by isolation and
must not be described as a solution to interference during consolidation.

## Sparse fan-in versus dropout and overparametrization (2026-11-07)

Discussion note, parked: [sparse-fan-in-versus-overparametrization-notes.md](sparse-fan-in-versus-overparametrization-notes.md).
**[derived]** Sparse fan-in restricts the reader's function class and breaks the rotation symmetry of a dense first
layer; dropout does neither. **[read: local results]** random sparse readers matched dense on withheld transfer
(.12 vs .13) while fixed/RigL reached .76/.66, so the effect is not generic regularization. **[familiar]** Ng (2004)
L1 vs L2 rotational invariance; Woodworth et al. (2020) kernel vs rich regimes: width in the lazy regime gives
min-L2 interpolants, while product reparametrization with small init gives implicit L1. Candidate dense arms
(shared rank-1 projection, product reparametrization, width sweep) are listed, plus explicit norms (group lasso
and nuclear norm on stacked reader first layers, Jacobian penalties, L0 relaxations) with their implicit
counterparts and the code-rescaling loophole; no contract yet.

## Relation-algebra code space (2026-11-08)

Design note, no runs: [relation-algebra-code-space-notes.md](relation-algebra-code-space-notes.md).
**[read: local results]** Generic relations v1 showed transfer came from geometry the heads forced on the code; a
generic comparator over relation points learns taught judgments without arranging the space. **[derived]** The
proposal makes relations operators: entities in ℝᵈ, relations as coefficients α_r over a shared bank of K basis
operators (M_r = Σ α_{r,k} Bₖ), so composition, converse and identity come from the space. Pair codes
c(a,b)ₖ = bᵀBₖa live in the relation space with s = α_r · c(a,b); relation clustering needs K below the number of
relations and relation negatives; entities cluster per relation (M_r a ≈ M_r a′). Meta-relations are K×K operators
on relation codes, so meta-facts change entity-level behaviour by construction. Sparse readers need the applied
vector M_r a and basis-preserving operators. **[familiar]** Corresponding methods: RESCAL, TuckER, R-GCN basis
decomposition, Guu et al. (2015) path composition, DistMult/ComplEx/RotatE pattern limits, TensorLog/Neural
LP/DRUM, tensor product representations and binary spatter codes, box embeddings, Edge Transformer, NBFNet, ULTRA;
Tarski–Givant three-variable limit and sign-rank capacity bounds. Primary sources still to be read before a contract.
**Revised 2026-11-09** after the [review](relation-algebra-code-space-review.md): operations are expressible, not
guaranteed; composition needs path training or whitened codes; applied operators are answer sets; dot-product
scores fix no geometry (behavioural similarity first, cosine only under unit norm); meta-facts give coupling, not
meaning; learned banks are not closed, so operator converse error replaces the permutation diagnostic; ComplEx and
RotatE commute.

**Relation operator space v1 draft (2026-11-09).** [Contract draft](relation-operator-space-v1.md), the first check
from the review. **[abstract]** R-GCN basis decomposition (shared bases for rare relations; block-diagonal
alternative), RESCAL (full matrix per relation, the unshared control), Query2Box (multi-hop queries as answer sets;
disjunction needs dimension proportional to the number of entities), Neural LP (learned composition of relation
matrices over entity indices; the entity-set readout resembles it and therefore stays diagnostic). **[derived]**
ComplEx/RotatE products commute, so they are not run on the order fixture.
**Revised 2026-11-09** after the [draft review](relation-operator-space-v1-review.md): all edges taught (no completion;
held-out positives would otherwise be training negatives), path types and lengths held out; fit precondition instead
of an edge-completion gate; order and identity eligibility; whitening normalized to YYᵀ ≈ I; coefficient cosine
dropped (not identified); type-only similarity comparator; Query2Box disjunction bound stated with its setting.

**Set operators v1 draft (2026-11-09).** [Contract draft](set-operators-v1.md), after relation operator space v1
(latent composition failed; entity-set hops exact). **[abstract]** CQD (single-fact link predictor composed by beam
search or optimization over entities, no generated complex queries; the established form of v1's entity-set result),
TensorLog (one-hot relation matrices; the d ≥ n regime with sum-of-codes sets is it in a rotated basis **[derived]**),
GNN-QE (n-dimensional fuzzy sets), BetaE and Query2Box (set embeddings trained on generated query types; excluded,
since they teach combinations). **[familiar]** superposition capacity of distributed codes (HRR, linear associative
memory).

**Set operator scaling v1 draft (2026-11-09).** [Contract draft](set-operators-scaling-v1.md), after set operators
v1 (linear set codes compose untaught chains at d = 64 < n = 86, with codes near the Welch bound). **[read: abstract and introduction]**
Bouchard, Singh and Trouillon 2015 (sign rank, not rank, governs low-dimensional relational embeddings; low for
transitive, permutation and sequential relations, so dimension can grow sublinearly in entities). **[abstract]** Badreddine, van
Krieken and Serafini 2025 (rank bottleneck of a linear output layer; necessary bounds grow with graph size and
connectivity); Lee, Zhang and Kondor 2024 (sign-rank limits of inner-product graph decoders); Elhage et al. 2022
(superposition in small ReLU networks). **[search excerpt; not read]** Badreddine et al.'s sufficient dimension
2c⁺ + 1 in maximum out-degree; Plate's HRR capacity (superposition width grows with item count, vocabulary
exponential in dimension). **[derived]** k·log n readout scaling for superposed random codes; an exact
copy-factored (tensor-product) code for repeated structure with superposed copy keys; no such construction for
arbitrary relations. These are single-edge or storage results; the set hop with a mapping loss asks for more, so
they are context.
**Revised 2026-11-09** after the [draft review](set-operators-scaling-v1-review.md): windowed set sampling matched
to s = 1 (merge rates otherwise fall with n), mixed sets reported separately; gate-level learning curves and
boundary extension at every scale; fixed-share loss and exposure-matched controls; matched grids and seeds with
bracket and censoring rules; geometry compared on RMS and maximum cosine against the frame and Welch bounds
(**[derived]**; v1 d = 64 codes: RMS 0.085 against bound 0.064 and random 0.127, max 0.80–0.90, highest pairs
behaviourally twin siblings); verdict on empirical growth intervals only, no mechanism claims.

**Set operator coverage repair v1 draft (2026-11-09).** [Contract draft](set-operators-coverage-v1.md), after scaling v1 found grown-family windows leave the top tree levels out of training inputs. **[abstract]** Land and Bartolo 2024 ("Fishing for Magikarp", arXiv 2405.05417): tokens rarely or never seen as inputs stay under-trained; with tied embeddings the shared matrix still gets output-side gradient, so the input-side gap is hidden from the loss. Our codes and scores share `E` in the same way. **[search excerpt; not read]** Mohamed et al. 2020 (popularity-biased KG evaluation; stratified metrics) and a survey of imbalanced learning on graphs (arXiv 2308.13821): read results by entity group, not pooled. **[familiar]** Covariate shift: no expectation of correctness outside the training-input support; the question is whether singleton coverage suffices for chains.

## Relation overlap and relation patterns (2026-11-22)

For the [relation overlap v1 contract](relation-overlap-v1.md). Standard web searches on 2026-11-22: "TuckER tensor
factorization knowledge graph fully expressive relation patterns Balažević 2019", "MetaR few-shot knowledge graph
relation meta learning Chen 2019", "Complex Query Decomposition CQD t-norm intersection neural link predictor
Arakelyan 2021". Only abstracts and search excerpts were read.

- **[abstract]** TuckER ([Balažević, Allen and Hospedales 2019](https://arxiv.org/abs/1901.09590)): Tucker decomposition
  of the binary triple tensor; fully expressive with stated bounds on the embedding dimensions; RESCAL, DistMult,
  ComplEx and SimplE are special cases. Setting: link prediction on large KGs, scored by ranking. **[derived]** The
  line's bank (operator = Σ α_k B_k, score E_jᵀ M E_i) is TuckER with the core's relation mode of size K. Expressive
  enough to hold any relation at sufficient sizes; nothing makes the span of the core's slices closed under
  transpose, so the converse of a relation is not guaranteed to be reachable from its code.
- **[familiar]** Relation patterns (symmetry, antisymmetry, inversion, composition): DistMult is symmetric only;
  ComplEx (Trouillon et al. 2016) and RotatE (Sun et al. 2019) build inversion into the geometry (conjugate, inverse
  rotation); SimplE (Kazemi and Poole 2018) adds an explicit inverse embedding. These give inversion by built-in
  form, which the user excluded on 2026-11-22.
- **[abstract]** MetaR ([Chen et al. 2019](https://aclanthology.org/D19-1431/)): few-shot link prediction for a new
  relation from a handful of triples, through relation meta (from the support triples) and a gradient step on it;
  compared with GMatching (Xiong et al. 2018), it needs no background graph. **[hypothesis]** Fitting a new relation
  code with the network frozen is the gradient part of MetaR without its learned encoder; a learned encoder is the
  scalable form.
- **[abstract]** CQD ([Arakelyan et al. 2021](https://github.com/uclnlp/cqd)): complex queries answered by combining a
  frozen link predictor's atom scores with t-norms (Gödel min, product) and t-conorms; follow-up CQDA adapts score
  calibration. Intersection is supplied as a t-norm there, not learned as a relation.
- **[familiar]** Neural tensor network (Socher et al. 2013): bilinear tensor layer and a nonlinearity per relation;
  ER-MLP (Dong et al. 2014): an MLP on concatenated embeddings; GQE, Query2Box and BetaE: learned intersection on
  query embeddings trained on generated query types; tensor product representations (Smolensky 1990) and DeepSets
  (Zaheer et al. 2017) for role-tagged, permutation-invariant pooling of arguments; auto-decoder code fitting (DeepSDF,
  Park et al. 2019); reversal curse in language models (Berglund et al. 2023).
- **Implications [hypothesis].** A representation where converse is reachable without being given needs argument
  roles that the relation code can exchange (a role-tagged, permutation-invariant scorer) or a bank whose span
  happens to be transpose-closed. Intersection needs a nonlinearity after per-feature scores (shared heads) or a
  nonlinear scorer. Whether either is *found* from a few rows is the question the contract asks.

## JEPA and joint-embedding prediction (2026-11-24)

Reading notes, no contract: [jepa-prior-work.md](jepa-prior-work.md). Eight standard web searches; abstracts and
summaries only. **[abstract]** I-JEPA, V-JEPA 2 (action-conditioned latent prediction and MPC planning), BYOL, VICReg,
LeJEPA (SIGReg), Littwin et al. 2024 (JEPA's bias towards influential features), C-JEPA (object-level masking).
**[secondary]** LeCun 2022 position paper (critic, world model, H-JEPA). Correspondences **[derived/analogy]**:
relation operators are conditioned latent predictors with a relation in place of an action; code shrinkage in
fold-in is a weak form of collapse; operator drift in co-adaptive fold-in matches a moving target; re-encoding
between hops matches replanning from fresh observations. Cheaper alternatives named: VICReg variance term or SIGReg
instead of norm targets, EMA target operators (with the natural-memory caution on slow averages), masked-argument
prediction as a self-supervised arm. Nothing found predicts relation composition. No JEPA with an explicitly
relational or algebraic latent space was found (search result only). Records the user's view that abstraction needs a
different kind of embedding space, with two local qualifications.

## Memory interfaces for hops: retrieve-and-rerank, propose-and-verify (2026-11-25)

For [memory interface v1](memory-interface-v1.md) and [v2](memory-interface-v2.md). No new web search; standard
methods from familiarity, to be read before a further contract builds on them.

- **[familiar]** Retrieve-and-rerank: a cheap first stage proposes candidates and a costly scorer reranks them (dense
  retrieval with cross-encoder reranking, e.g. Nogueira and Cho 2019). Known failure: first-stage recall bounds the
  pipeline, and a fixed candidate count cuts large answer sets. **[read: local]** v1 found both: memory addressed by
  the source's own code has recall 8/n; a fixed top-8 loses told answers on large sets.
- **[familiar]** Dual-encoder retrieval trained with a classification loss over the stored keys: here the predictor
  plus memory read. **[read: local]** Squared-error regression onto crowded entity codes failed at n ≥ 256 (v1
  selection), retrieval training fitted exactly at every n.
- **[familiar]** Generate-then-verify (verifiers for math reasoning, Cobbe et al. 2021): a separate scorer checks
  proposals. Known failure: correlated errors between generator and verifier. **[read: local]** In v1 the critic
  rejected 99%+ of wrong snaps on untold facts and kept 99.7% of right candidates.
- **[familiar]** Knowledge-graph completion with free entity embeddings generalizes to held-out edges only through
  low-rank structure in the graph. **[read: local]** v1's global-assignment maps gave none (untold exact 0.00).
- **Implication [hypothesis].** Hop execution and validity are solved by a snap to stored states; correctness on
  unknown facts needs a component that can infer them, and a critic's value at depth is in triggering search or
  abstention.

## Training-fraction sweeps for rule learning (2026-11-25)

For [memory interface v3, told fraction](memory-interface-v3-told-fraction.md). No new web search. Power et al. 2022
("Grokking") train networks on a fraction of a finite group's operation table. Below a task-dependent fraction they
memorize without generalizing; above it they generalize, sooner as the fraction grows. Weight decay was the most
effective intervention for generalization **[familiar]**. Liu et al. 2022 ("Omnigrok") tie the memorize-then-generalize
transition to weight norm **[familiar]**. Program implication: v3's heads reach a training loss of about 4e-7 on told
rows with no weight decay while answering about 0.42 of untold rows. That fits the memorization regime, and a sweep
over the told fraction is the standard way to separate data amount from other sizes **[hypothesis]**.

## Optimiser settings for small relational learners (2026-11-25)

For [memory interface v4](memory-interface-v4.md). No new web search. Decoupled weight decay (AdamW, Loshchilov and
Hutter 2019) regularises independently of the adaptive step **[familiar]**. Weight decay on parameters followed by a
normalisation is scale-invariant in the loss and acts as a learning-rate increase (van Laarhoven 2017) **[familiar]**.
Training at too high a rate leaves the stable region and oscillates or collapses (Cohen et al. 2021, edge of
stability) **[familiar]**. **[read: local]** The v3 stabilisation probe found the heads' collapses at lr 1e-2 gone at
3e-3, and the best untold inference with decay restricted to the bilinear forms and relation codes and the code gain
fixed.

## Nonlinear feature rules: parities and conditional rules (2026-11-26)

For [memory interface v5](memory-interface-v5.md). No new web search. Learning k-sparse parities with SGD takes
about n^k steps, so products of two known features are within reach while high-order parities are not (Barak et al.
2022) **[familiar]**. A rule chosen by one feature is a two-expert mixture (mixture-of-experts gating) **[familiar]**.
Both families are linear in the answer's features and quadratic in the source's, so a bilinear score over codes can
represent them only when the shared encoder supplies source feature products **[derived]**.

## Memorisation in learned encoders at small data (2026-11-26)

For the [51-told-row diagnostic](memory-interface-small-told-diagnostic.md). No new web search. Networks trained far
from initialisation ("rich" regime) learn features; near it ("lazy" regime) they act as a fixed kernel (Chizat et al.
2019) **[familiar]**. Grokking has been described as a lazy-to-rich transition (Kumar et al. 2024) and tied to weight
norm (Liu et al. 2022) **[familiar]**. Auxiliary reconstruction losses are a standard way to keep a representation
informative about its input under a narrow supervised signal (autoencoder regularisation; multi-task
self-supervision) **[familiar]**. **[read: local]** In memory interface v4 the random encoder's codes start linear in
the entity features, and training on 51 told rows per relation leaves them nonlinear (ridge map from codes 0.02–0.03
of untold rows; from raw features 1.000).

## K-branch bilinear readouts and adaptive capacity control (2026-11-26)

For [memory interface v6](memory-interface-v6.md). No new web search; from the general probe's and diagnostic's
reading.

- **Bilinear relational scoring.** Scoring a pair by E_jᵀ M_r E_i is RESCAL (Nickel, Tresp and Kriegel 2011); building
  each M_r from shared bases is R-GCN's basis decomposition (Schlichtkrull et al. 2018) **[familiar]**.
- **Mixtures of low-rank scorers.** A single low-rank softmax has a rank bottleneck; a mixture of K softmaxes
  removes it (Yang et al. 2018, "Breaking the softmax bottleneck") **[familiar]**. The K-branch readout's logsumexp
  over K bilinear forms is a soft OR in the same spirit; a single form cannot rank a union of maps without ties
  (diagnostic wave 3) **[derived; read: local]**.
- **Factorised decay.** L2 decay on both factors of a product UVᵀ is equivalent at the optimum to a nuclear-norm
  penalty on the product (Srebro, Rennie and Jaakkola 2005) **[familiar]**. **[read: local]** On seed 520 the
  factorised snap lifted v5 parity (0.70 against 0.00) but underfit cond and sets.
- **Constrained capacity control.** GECO (Rezende and Viola 2018) turns a weighted penalty into a constraint on
  reconstruction error with a Lagrange multiplier updated during training **[familiar]**. Plateau-triggered schedules
  (ReduceLROnPlateau) change a scalar when a monitored loss stops improving **[familiar]**. Zero-initialising a
  residual branch so a network starts as its skip path is ReZero (Bachlechner et al. 2020) and Fixup (Zhang et al.
  2019) **[familiar]**.
- **Scale escape [derived; read: local].** A penalty on one summand inside a normalisation can be escaped by
  shrinking all summands together: normalize(a + b) is unchanged under (a, b) → (ca, cb) while |cb|² → 0. Seen in the
  general probe (linear path 8 → 0.26).

## Escalating difficulty before changing a representation (2026-11-26)

For [memory interface v6](memory-interface-v6.md)'s `escalate` arm, which replaced the adaptive penalty arm at the
user's request: difficulty first gets an episodic store and checking, and only persistent failure, confirmed on
held-out told rows, relaxes the penalty on the sense's nonlinear part. Searches 2026-11-26 (standard web search):
"dynamically expandable network expand capacity only when loss above threshold", "adaptive resonance theory
vigilance mismatch search before recruiting new category", "complementary learning systems McClelland McNaughton
O'Reilly 1995". Only search result pages were seen; no full texts were read.

- **Search before recruiting (ART).** In adaptive resonance theory a mismatch below the vigilance level resets the
  active category and searches the others; a new category is committed only if none matches (Carpenter and Grossberg,
  ART patents and Boston University technical reports in the search results) **[abstract]**. That is the same order
  as here: try what exists, change the representation only when the search fails. ART's change is a new category,
  committed at once; here it is a weaker penalty on shared codes, kept only if held-out rows improve. Analogy, not an
  implementation **[analogy]**.
- **Fast store first, slow structure later (CLS).** [McClelland, McNaughton and O'Reilly
  1995](https://pubmed.ncbi.nlm.nih.gov/7624455/): a hippocampal system learns new items quickly without disturbing
  neocortical structure, and the neocortex learns gradually from interleaved reinstatement **[abstract]**. The
  episodic store here takes failing told rows at once, as the fast system does. It does not replay them, so it is not
  a test of interleaved consolidation; the readout keeps training on its own fit rows **[derived]**.
- **Capacity grown on demand (DEN).** [Yoon et al. 2018, Dynamically Expandable
  Networks](https://arxiv.org/abs/1708.01547): a network for task sequences retrains selectively and adds units only
  when needed, matching a batch model with fewer parameters **[abstract]**. The trigger detail was not read. DEN adds
  capacity per task; here capacity is a global penalty weight, released per check.
- **Validation-gated changes.** Keeping a change only if held-out rows improve is early stopping or validation-based
  model selection applied to a schedule, close to a plateau schedule with an acceptance test **[familiar]**. Holding
  out check rows costs the readout 20% of its told rows **[derived]**.
- **Escalation without representation change.** Adaptive computation time (Graves 2016) and PonderNet spend more
  inference on hard inputs with fixed weights **[familiar]**. Here the extra effort is retrieval and the existing
  veto and snap-critic reads; no extra inference steps are added.
- **Known failure modes [derived].** A trial cannot show generalisation if the check rows are few (10 per relation at
  51 told rows) or noisy; a slow representation change may not move check rows within the trial window, so a useful
  relaxation is reverted; reverting λ does not undo encoder movement already made; the store answers an untold query
  wrongly if its source code nearly matches a stored source of the same relation.
- **[read: local]** The replaced adaptive rule, run on seed 520 before it was replaced, halved λ to 0.01 at 51 rows
  and to 1.6 × 10⁻⁴ at 819 while told rows were still unfitted (told map exact 0.55 and 0.70).
- **Follow-up (2026-11-26).** After the [v6 pilot](memory-interface-v6-pilot.md), the
  [escalation analysis](escalation-analysis.md) records why escalation starved under a cosine schedule **[derived]**,
  that reverting λ is not rollback **[read: local]**, the limits of a fixed store key threshold (cos ≈ 1 − 2h/P for ±1
  features; 0.798 measured at P = 10) **[read: local; derived]**, and why one global λ fails with heterogeneous
  relations **[derived]**.

## Learned routing with a complexity price (2026-11-26)

For [v6 pilot 3](memory-interface-v6-pilot3.md). The user ruled that routing must be learned, not set by a rule, and
chose a complexity price over training the router on held-out rows. No new web search; from familiar sources.

- **Hard-concrete gates.** Louizos, Welling and Kingma (2018), "Learning sparse neural networks through L0
  regularization": a stretched, clipped binary-concrete gate with a differentiable expected-L0 cost
  P(gate > 0) **[familiar]**. Used here per relation, with their constants β = 2/3, γ = −0.1, ζ = 1.1 and their
  test-time gate.
- **Two-part codes and BIC.** Minimum description length (Rissanen 1978; Grünwald 2007) compares data code length
  plus model code length. BIC (Schwarz 1978) approximates the model part as (k/2) log m **[familiar]**. The price
  grows with log m and the data gain with m, so the same price that blocks a change at small data allows it at large
  data **[derived]**. BIC counts raw parameters; with shared or over-parametrised networks the effective number is
  smaller and unknown, so (k/2) log m is a crude price, not a calibrated one **[familiar]**.
- **Bayesian Occam's razor.** The marginal likelihood penalises flexible models automatically (MacKay 1992)
  **[familiar]**. Variational weight posteriors (Graves 2011; Blundell et al. 2015) measure effective complexity
  better than BIC but cost more; not used.
- **Prequential MDL.** Blier and Ollivier (2018) measure a network's description length by online prediction, which
  needs no parameter count but is a held-out measurement, so it has the noise problem of pilot 2 **[familiar]**.
- **Held-out routing (not chosen).** DARTS (Liu, Simonyan and Yang 2019) trains architecture weights on validation
  data; known to collapse onto cheap operations and to be unstable with little validation data **[familiar]**.
- **Input-dependent routing (later).** Mixture-of-experts gating (Jacobs et al. 1991; Shazeer et al. 2017) routes
  per input **[familiar]**; this pilot routes per relation only.
- **Follow-up (2026-11-26, after pilot 4).** Section 4 of the [escalation analysis](escalation-analysis.md) records why
  a gradient-trained gate cannot act on failure (the derivative removes the size of the loss; a closed hard-concrete
  gate gets no gradient) **[derived]**. It also maps the alternative to established methods: exponential weights over
  views by cumulative online log-loss (prediction with expert advice; Bayesian model averaging, which equals
  prequential MDL), Fixed Share (Herbster and Warmuth 1998) so no view's weight becomes absorbing, and unexpected
  uncertainty (Yu and Dayan 2005) **[familiar]**.

## Branch capture in soft-OR readouts (memory interface v6, 2026-11-27)

- A K-branch logsumexp readout trained on two-map unions can let one branch take both maps and memorise the told rows.
  This is the expert-collapse failure of mixtures (Shazeer et al. 2017) **[familiar]**. Squared L2 decay does not
  favour it (equal cost split or shared) **[derived]**. Fitting a fresh `kb4` head on frozen codes makes capture total,
  while one-target-per-branch Noisy-OR pointers avoid it ([readout refit](memory-interface-v6-readout-refit.md)).
- The general fix under test is annealed branch-score noise: noisy gating (Shazeer et al. 2017) and deterministic
  annealing (Rose 1998) **[familiar]**. On the probe seed it repaired a union and cost one 51-row relation
  ([sets world](memory-interface-v6-sets-world.md)); the fresh-seed test is the
  [heads contract](memory-interface-v6-heads-contract.md).

## Co-trained readers on detached codes and prequential validity (2026-11-27)

For the [snap and chains pilot](memory-interface-v6-snap-pilot.md). No new web search; familiar sources, to be read
before a contract rests on them.

- **[familiar]** Online linear probes: self-supervised code bases (SimCLR, BYOL) train a classifier on stop-gradient
  features during pre-training, to track how good the features are without changing them. The pilot's `-co` snaps
  are this pattern with a K-query retrieval head in place of the classifier.
- **[familiar]** Prequential evaluation (Dawid 1984) and prequential code length (Blier and Ollivier 2018, "The
  description length of deep learning models") score each item before the model trains on it. Fixed Share weights
  scored this way are an online model-selection estimator.
- **[derived]** A reader trained after its codes, on codes already fit to every told row, scores rows those codes have
  seen. Its prequential weights are then not out-of-sample for the whole learner and can favour a view that memorises.
  Training the reader alongside on detached codes keeps every arriving row unseen by both.
- **[familiar]** A reader on still-moving detached codes is the fast half of two-timescale stochastic approximation
  (Borkar 1997). It converges when the slower process settles; the cost is fitting early, transient codes.
- **Implication [hypothesis].** In this program, `-co` keeps the snap's weights honest at 51 rows at little cost,
  since the codes settle well before the cosine schedule ends. The pilot measures both halves.

## Non-inferiority readings for a proposer plus verifier (2026-11-28)

For the [interface and chains contract](memory-interface-v6-interface-contract.md). No new web search; familiar sources.

- **[familiar]** Non-inferiority designs (CONSORT extension, Piaggio et al. 2006/2012) fix a margin before the run
  and ask whether the new procedure is worse than the reference by less than the margin, not whether it is better.
  The contract's single-hop reading is of this form: fused reads against the heads alone, margin 0.02 on the paired
  mean. With 5 seeds there is no test statistic; the margin is a decision threshold, not a confidence bound.
- **[familiar]** Retrieve-and-rerank (a cheap first-stage retriever, then an expensive cross-encoder on its top-k)
  and propose-then-verify (Cobbe et al. 2021) trade recall of the first stage for cost. Their known failure is
  answers the first stage never proposes, which no verifier can recover. In the snap pilot that failure did not show:
  the snap ranked every answer first on seed 520, and its errors were extra answers that the heads removed.
- **[derived, from the snap pilot]** With the heads as verifier, the snap's threshold errors cost pair checks, not
  accuracy, as long as the answer is among the snap's positives plus the retries. Correlated errors (both read the
  same codes) would show as critic false accepts; the pilot had none.

## Zero-training head-query proposers, effective rank, and semi-naive closure (2026-11-28)

For the [Step 2 checkpoint diagnostics design](memory-interface-v6-checkpoint-diagnostics.md). Search date 2026-11-28.

- **Safe threshold pruning for log-sum-exp queries (B2 / B2-major).**
  - **[familiar]** Safe threshold pruning in top-k / thresholded retrieval: Fagin's Threshold Algorithm (Fagin, Lotem
    and Naor 2001/2003) and WAND / MaxScore (Broder et al. 2003; Turtle and Flood 1995), which use exact upper bounds on
    partial scores to prune candidates without losing recall.
  - **[derived]** For a convex mixture $\sum_v w_{rv} \sigma(\operatorname{logsumexp}_k s_{v,r,k}) > \frac{1}{2}$,
    both the union bound ($\exists (v, k): s_{v,r,k} > -\log K$) and the dominant-view bound (for $w_{r,v^*} > \frac{1}{2}$,
    $\exists k: s_{v^*,r,k} > \log(2 w_{r,v^*} - 1) - \log K$) guarantee 100% recall relative to `heads-all`. Neither
    bounds $|C(i)|$ a priori. On a dense scan, the most obvious cheaper/direct alternative is **`heads-all` itself**
    (which evaluates the same $O(V K n d)$ inner products directly, while `B2-major` cuts dense scan views from 2 to 1);
    the candidate count $|C(i)|$ matters for indexed retrieval and verifier-load comparison against co-trained `Snap`.
- **Transpose-tied inverse relations (Block C1).**
  - **[familiar]** RESCAL-style bilinear relational models (Nickel, Tresp and Kriegel 2011) read inverse relations via
    $M^\top$ (alongside SimplE, Kazemi and Poole 2018, already noted above). Swapping `(cf, cb)` in `v6` gives
    $L_r^{\text{swap}} = L_r^\top$ identically, so column-read accuracy is fixed by the forward score matrix and tests
    no converse generalisation; only backward proposer selectivity and reversed-chain execution are empirical.
- **Effective rank (B1, B4).**
  - **[search summary]** Roy and Vetterli (2007), "The effective rank: A measure of effective dimensionality"
    (EUSIPCO 2007; search query `"The effective rank: A measure of effective dimensionality" Roy Vetterli 2007 EUSIPCO`).
    Defines continuous $\operatorname{erank}(A) = \exp(H(p))$ from normalized singular values $p_k = \sigma_k / \|\sigma\|_1$.
  - **Program use:** Pairs with numerical rank and stable rank to measure actual dimensionality of $E_{\text{lin}},
    E_{\text{nl}}$ and operator matrices $M, Q$ without relying solely on a thresholded rank cutoff. Variational
    nuclear-norm caveats for AdamW follow [architecture math review](architecture-math-review.md) (Rennie & Srebro
    2005 **[read, there]**; Loshchilov & Hutter 2019 **[abstract, there]**).
- **Semi-naive fixed-point closure (B3b).**
  - **[search summary]** Bancilhon (1986), "Naive evaluation of recursively defined relations" (*On Knowledge Base
    Management Systems*; search query `"Naive evaluation of recursively defined relations" Bancilhon 1986 semi-naive
    datalog`). Expanding only newly discovered tuples $\Delta_t$ avoids redundant re-evaluation of already-reached
    elements while reaching the same least fixed point as naive monotone iteration.
  - **[derived]** Because `v6`'s hop operators (`heads-all`, `snap-critic`, `B2-major`) compute each node's outgoing
    set independently of the accumulated set $S_t$, frontier BFS $\Delta_{t+1} = \operatorname{Hop}_r(\Delta_t)
    \setminus S_t$ is algebraically identical to $S_{t+1} = S_t \cup \operatorname{Hop}_r(S_t)$ and terminates in at
    most $n - |S_0|$ strict expansions plus one certifying step.

## Principled peer disagreement: PoE, bagging, and unlabelled diversity (2026-11-28)

For the [built-in peer disagreement pilot](memory-interface-v6-disagreement-pilot.md). Search date 2026-11-28.

- **Products of Experts (PoE).**
  - **[search summary]** Hinton (2002), "Training Products of Experts by Minimizing Contrastive Divergence" (*Neural
    Computation*; search query `"Training Products of Experts by Minimizing Contrastive Divergence" Hinton 2002 veto
    false positives`). Combining experts multiplicatively (summing logits / log-linear pooling) gives every expert veto
    power to suppress false positives, unlike additive mixtures where one expert can pass a false positive. Known
    failure mode: an overconfident expert causes false negatives (directly matching `noisy-co`'s 51-row `veto` failure).
- **Deep Ensembles & Bagging / Query-by-Committee (QBC).**
  - **[familiar]** Deep Ensembles (Lakshminarayanan, Pritzel and Blundell 2017) use independent initialisation and
    training stochasticity for both accuracy and epistemic uncertainty; shared-encoder ensembles are a known failure
    mode (correlated errors across heads), motivating independent encoders per peer. Bagging (Breiman 1996) and
    Bootstrapped DQN (Osband et al. 2016) subsample data per member to decorrelate finite-sample errors.
  - **[search summary]** Seung, Opper and Sompolinsky (1992), "Query by Committee" (COLT 1992; search query `"Query by
    Committee" Seung Opper Sompolinsky 1992 version space disagreement`). Connects committee disagreement on unlabelled
    inputs directly to the geometry of the version space consistent with the labelled examples.
- **Active disagreement on unlabelled inputs (context; not used in rev 2 of the pilot).**
  - **[search summary]** Lee, Yao and Finn (2023), "Diversify and Disambiguate: Out-of-Distribution Robustness via
    Disagreement" (DivDis, ICLR 2023; search query `"Diversify and Disambiguate" Lee 2023 ICLR disagreement unlabelled
    data`) minimises mutual information between heads' predictions on a separate unlabelled target pool (distinct from
    co-positivity penalties, which also suppress true positives on sparse 1-answer relations and introduce transductive
    leakage if run on evaluation rows). Negative Correlation Learning (Liu and Yao 1999) and Deep Mutual Learning
    (Zhang et al. 2018) manage inter-peer correlation during training.
- **Cheaper single-head baselines.**
  - Post-hoc threshold calibration (`threshold calibration v1`; checked in `memory_interface_v6_51row_decomp.py` on
    seeds 551–555: LOSO and per-seed oracle scalar thresholds still fall well short of peer veto on 51-row `perm/set`
    and `cond/map`), view-level `PoE` (`w_lin l_lin + w_nl l_nl`), and training-time positive-weight adjustment on
    balanced BCE (`base-prec`).

## Step 3 / Track 1: bidirectional search, combinator induction, and relation-level gating (2026-11-29)

For the [Track 1 pilot](memory-interface-v6-track1-pilot.md) and [Track 1 confirmation contract](memory-interface-v6-track1-contract.md). Search date 2026-11-29 (8 web searches).

- **Bidirectional search and cardinality-aware frontier balancing.**
  - **[search summary]** Pohl (1971), "Bi-directional Search" (*Machine Intelligence 6*, pp. 127–140; PhD thesis SLAC-104, 1969), and Kaindl & Kainz (1997), "Bidirectional Heuristic Search Reconsidered" (*JAIR* 7:283–317; [arXiv:cs/9712102](https://arxiv.org/abs/cs/9712102), [doi:10.1613/jair.460](https://doi.org/10.1613/jair.460); query `"bidirectional" shortest path search "smaller frontier" OR "cardinality" Pohl 1971 arxiv OR doi`).
  - *Shown:* Expanding the smaller frontier (`|F_fwd| <= |F_bwd|`, Pohl's cardinality criterion) balances forward and backward search trees and cuts node expansions and memory from $O(b^L)$ toward $O(b^{L/2})$ when reverse edges are available.
  - *Differs:* Classic bidirectional search runs on exact symbolic graphs with uniform edge cost. Here every hop is a learned neural `views3` + `B2-inter` forward ($M$) or zero-shot transpose ($M^\top$) operator over a heterogeneous bank mixing degree-1 maps, degree-2 unions, degree-11/56 balls, and degree-512 classes/orders, plus unlearned operators at `f = 0.05` that inject spurious shortcuts.
  - *Implications & failure modes **[derived, hypothesis]**:* (1) Uniform BFS over mixed sparse+dense operators jumps immediately through degree-512 relations; op-lazy degree-cost-ordered bidirectional search (`1 + log2(1 + deg)`) avoids expanding dense ops when a sparse path exists. (2) Under noisy operators (`f = 0.05`), unweighted shortest-path BFS is systematically biased toward *shorter false-proof shortcuts* created by false-positive edges — requiring relation-level reliability gating (and optionally margin-ordered expansion).
- **Bottom-up observational-equivalence and meet-in-the-middle program synthesis.**
  - **[search summary]** Udupa et al. (2013), "TRANSIT: Specifying Protocols with Concolic Snippets" (*PLDI '13*, pp. 287–296; [doi:10.1145/2491956.2462174](https://doi.org/10.1145/2491956.2462174)); Albarghouthi, Gulwani & Kincaid (2013), "Recursive Program Synthesis" (*CAV 2013*, LNCS 8044, pp. 934–950; [doi:10.1007/978-3-642-39799-8_67](https://doi.org/10.1007/978-3-642-39799-8_67); query `"bottom-up" enumerative program synthesis "observational equivalence" Udupa Albarghouthi 2013`); Lee (2021), "Combining the Top-Down Propagation and Bottom-Up Enumeration for Inductive Program Synthesis" (*POPL 2021*, PACMPL 5, Article 54; [doi:10.1145/3434335](https://doi.org/10.1145/3434335); query `"Duet" "Combining Top-down Propagation and Bottom-up Enumeration" OR "meet-in-the-middle" program synthesis Lee 2021`).
  - *Shown:* Bottom-up dynamic programming deduplicates candidate programs that produce identical outputs on the given examples (observational equivalence), while combining bottom-up subexpressions with top-down / bidirectional propagation avoids combinatorial explosion.
  - *Differs:* SyGuS/Escher/Duet synthesize functional expressions over standard programming grammars against exact evaluators. Here the grammar is Tarski's Relation Algebra combinators $\{\text{id}, \cdot^{-1}, ;, \cup, \cap, \setminus, (\cdot)^*\}$ **[familiar]** evaluated over neural `views3` operators with exact converse ($M^\top$), enabling both algebraic superset/subset/disjoint pruning for Boolean ops and 1-step backward-image meet-in-the-middle indexing for 2- and 3-hop compositions **[derived]**.
- **Relational rule learning and incomplete-evidence scoring (ILP / KG rule mining).**
  - **[search summary]** Lao & Cohen (2010), "Relational Retrieval Using a Combination of Path-Constrained Random Walks" (*Machine Learning* 81(1):53–67; [doi:10.1007/s10994-010-5205-8](https://doi.org/10.1007/s10994-010-5205-8); query `"Path Ranking Algorithm" "Lao" "Cohen" 2010 relational retrieval knowledge graph`); Galárraga et al. (2013), "AMIE: Association Rule Mining under Incomplete Evidence in Ontological Knowledge Bases" (*WWW '13*, pp. 413–422; [doi:10.1145/2488388.2488425](https://doi.org/10.1145/2488388.2488425); query `"AMIE" "Association Rule Mining under Incomplete Evidence" Galarraga 2013 PCA confidence`); Meilicke et al. (2019), "Anytime Bottom-Up Rule Learning for Knowledge Graph Completion" (*IJCAI 2019*, AnyBURL, [doi:10.24963/ijcai.2019/435](https://doi.org/10.24963/ijcai.2019/435); query `"AnyBURL" Meilicke "Anytime Bottom-Up Rule Learning for Knowledge Graph Completion" IJCAI 2019`); Cropper & Morel (2021), "Learning programs by learning from failures" (*Machine Learning*, Popper; follow-up [arXiv:2102.12551](https://arxiv.org/abs/2102.12551); query `"Popper" "Learning programs by learning from failures" Cropper Morel 2021 arxiv`).
  - *Shown:* AMIE shows why closed-world vs. open-world positive-only scoring differs sharply (PCA confidence); AnyBURL learns Horn path rules bottom-up from sampled graph paths; Popper prunes hypothesis spaces from counterexample failures; PRA weights path-constrained walks over a fixed KB.
  - *Differs & program use:* Rather than learning rules over static symbolic triples, Track 1 induces combinator programs directly over learned neural operators (`views3`). Under the open-world positive-only pair interface `{(a_i, b_i)}`, we use exact MDL / size-principle log-likelihood $\sum_i \log_2 |P(a_i)| + \lambda \operatorname{size}(P)$ (Tenenbaum 1999 **[familiar]**) to penalize over-general dense relations (`class`/`order`) without needing explicit negative pairs, alongside the closed-row `v6` told-row interface `(a_i, H(a_i))`.
  - *Known failure modes:* Small-$m$ identifiability collisions (multiple short programs agree on $m = 1$ example; measured via ground-truth oracle graph baseline), overfitting out-of-grammar relations (checked via explicit unrepresentable negative controls), and brittle exact-set filtering under noisy `f = 0.05` operators (motivating bit-level recall/precision filtering and soft coverage).
- **Selective prediction and relation-level reliability gating.**
  - **[search summary]** Geifman & El-Yaniv (2017), "Selective Classification for Deep Neural Networks" (*NIPS 2017*, [arXiv:1705.08500](https://arxiv.org/abs/1705.08500); query `"Selective Classification for Deep Neural Networks" Geifman El-Yaniv 2017 arxiv`).
  - *Shown:* Post-hoc confidence thresholding trades coverage for guaranteed risk bounds on single-step predictions.
  - *Differs:* In multi-hop chains and graph search, independent per-row rejection compounds exponentially with depth ($(1 - p)^L$, causing `views3`'s `47.2%` pure-`perm` retention in the disagreement contract). Aggregating `views3`'s zero-label verified-prediction IoU (`p_iou_top2`) at the **relation level** avoids multi-hop retention decay on learned relations while completely removing unlearned relations from search and induction.
  - *Cheaper baselines:* Margin-based gates without explicit cross-view IoU (`v3_margin_pos` on `views3`'s `linPoE-mix` logits and genuine 2-view `base_margin_pos` on `base`'s `mix` logits — both reached `1.000` AUROC on seed `520`, making them mandatory comparators on fresh confirmation seeds `556–560`), `forward_bfs`, `naive_enum`, `single_primitive`, and ground-truth oracle baselines. Nothing in Track 1 is claimed as a novel symbolic algorithm; the contribution is integrating established bidirectional search, OE/MITM combinator synthesis, and relation-level selective gating directly on top of the learned neural `views3` + `B2-inter` operator core and measuring where neural hop noise helps or breaks them.

## Step 3 / Track 1c: constraint propagation, soft min-sum BP, and working-memory slate saturation (2026-11-29)

For the [Track 1c pilot](memory-interface-v6-track1c-pilot.md) and [Track 1c confirmation contract](memory-interface-v6-track1c-contract.md). Search date 2026-11-29 (7 web searches).

- **Arc consistency (AC-3) and Maintaining Arc Consistency (MAC).**
  - **[search summary]** Mackworth (1977), "Consistency in Networks of Relations" (*Artificial Intelligence* 8(1):99–118; [doi:10.1016/0004-3702(77)90007-8](https://doi.org/10.1016/0004-3702(77)90007-8); query `"Consistency in networks of relations" Mackworth 1977 doi OR "Contradicting conventional wisdom in constraint satisfaction" Sabin Freuder 1994 doi`); Sabin & Freuder (1994), "Contradicting Conventional Wisdom in Constraint Satisfaction" (*ECAI 1994*, pp. 125–129; query `Mackworth 1977 Consistency in Networks of Relations AC-3 Sabin Freuder 1994 MAC maintaining arc consistency`).
  - *Shown:* AC-3 enforces arc consistency in polynomial time by iteratively pruning unsupported domain values, and MAC (re-running AC-3 after each MRV variable split) solves cyclic CSPs where AC-3 alone stalls at $|D_x| > 1$.
  - *Differs:* Classical CSP solvers assume materialized symbolic constraint tables. Here constraints are learned neural bilinear operators (`views3` `CompiledView` + exact `B2-inter` forward $M$ and converse $M^\top$) spanning three orders of magnitude in degree (`1` to `512`).
  - *Implications & failure modes **[derived]**:* (1) Ordering arcs by minimum expected pair-check cost $\min(|D_x| \bar{d}_r, |D_y| \bar{d}_{r^{-1}}, |D_x| |D_y|)$ and switching to direct pointwise `CompiledView` scoring once $|D_x| |D_y|$ is small shrinks domains via sparse constraints (`perm`, `ball`) first and avoids ever materializing degree-512 `class`/`order` tables. (2) Pure AC-3 is incomplete on cycles and multi-solution queries, requiring MRV splitting (MAC).
- **Conjunctive query selectivity and semijoin reduction.**
  - **[search summary]** Yannakakis (1981; invited survey *ACM PODS 1990*, "Graph-Theoretic Methods in Database Theory"; query `Yannakakis 1990 graph-theoretic methods database theory conjunctive query selectivity join ordering relational algebra`).
  - *Shown:* Bottom-up/top-down semijoin reductions eliminate dangling tuples on acyclic conjunctive queries in $O(\text{input} + \text{output})$ without Cartesian blowups; cyclic queries require splitting/join-tree decomposition.
  - *Differs:* Relational database engines operate on stored exact tables; `views3` exposes implicit neural operators where `B2-inter` hops play the role of indexed lookups and pointwise `CompiledView` plays the role of nested-loop filter verification on small intermediate domains.
- **Weighted CSPs, soft arc consistency, and min-sum / max-product belief propagation.**
  - **[search summary]** Dechter (2003), *Constraint Processing* (Morgan Kaufmann, Ch. 14–15; query `Dechter 2003 Constraint Processing min-sum max-product belief propagation weighted CSP soft arc consistency`); Kschischang, Frey & Loeliger (2001), "Factor Graphs and the Sum-Product Algorithm" (*IEEE Trans. Inf. Theory* 47(2):498–519; [doi:10.1109/18.910572](https://doi.org/10.1109/18.910572)); Cooper & Schiex (2004), "Arc Consistency for Soft Constraints" (*Artificial Intelligence* 154(1–2):199–227; [doi:10.1016/j.artint.2003.12.003](https://doi.org/10.1016/j.artint.2003.12.003); query `"Boolean matrix multiplication and transitive closure" Fischer Meyer 1971 doi AND "Factor graphs and the sum-product algorithm" Kschischang 2001 doi AND "Arc consistency for soft constraints" Cooper Schiex 2004 doi`).
  - *Shown:* Replacing binary $\{0, 1\}$ constraints with additive negative log-likelihood costs ($\operatorname{softplus}(-\ell)$) converts satisfaction into MPE/MAP energy minimization solvable by min-sum message passing (exact on trees, damped/decimated on loopy graphs).
  - *Differs & failure modes **[derived]**:* At `f = 0.05` (51 told rows), hard AC-3 deletes the true entity irrevocably whenever any constraint has a single false negative (spurious `UNSAT`). Because `67–100%` of 51-row `perm` false negatives remain inside `B2-inter` candidate sets (with borderline logits `-0.5` to `-1.8`), building compact sparse `B2-inter` union pools and running damped min-sum log-odds BP with an energy rejection threshold $\tau_{\text{unsat}}$ rescues spurious UNSATs while still rejecting genuine UNSATs. Mandatory cheaper baseline: **`relaxed_thresh_mac`** (hard MAC at lowered scalar logit threshold $\ell > -\tau_{\text{rel}}$), whose known failure mode is trading spurious UNSAT for false assignments when low-margin FPs are weighted identically to high-margin TPs.
- **Complex logical query answering over neural link predictors (context).**
  - **[search summary]** Ren & Leskovec (2020), "Beta Embeddings for Multi-Hop Logical Reasoning in Knowledge Graphs" (*NeurIPS 2020*; BetaE); Arakelyan et al. (2021), "Complex Query Answering with Neural Link Predictors" (*ICLR 2021*; CQD; query `Ren Leskovec 2020 BetaE Arakelyan 2021 CQD complex logical query answering knowledge graphs continuous query decomposition`).
  - *Shown:* CQD decomposes multi-hop conjunctive queries directly over pre-trained 1-hop neural link predictors using fuzzy t-norms without training query-specific embeddings (unlike BetaE).
  - *Differs:* CQD evaluates EPFO queries on incomplete KGs without explicit UNSAT rejection or mixed degree-1/degree-512 selectivity ordering; Track 1c combines exact `B2-inter` sparse candidate narrowing, pointwise `CompiledView` verification, explicit UNSAT negative controls, and min-sum log-odds energy calibration.
- **Parallel $O(\log n)$ Boolean matrix squaring for transitive closure vs. semi-naive BFS.**
  - **[search summary]** Fischer & Meyer (1971), "Boolean Matrix Multiplication and Transitive Closure" (*SWAT 1971*, pp. 129–131; [doi:10.1109/SWAT.1971.4](https://doi.org/10.1109/SWAT.1971.4); query `Boolean matrix multiplication transitive closure repeated squaring parallel depth O(log n) Fischer Meyer 1971`).
  - *Shown:* Repeated Boolean squaring $R^{(t+1)} = R^{(t)} \lor (R^{(t)} ; R^{(t)})$ computes full transitive closure in $\lceil \log_2 n \rceil$ parallel matrix steps ($O(n^3 \log n)$ bit ops naively).
  - *Differs & failure modes **[derived]**:* Running squaring on an $m \ll N$ task-relevant working-memory slate ($m \in \{16, 32, 64\}$ vs. $N = 1{,}024$) cuts bit-ops by $\sim (N/m)^3$ (`4,096×` to `262,144×`) and computes all-pairs reachability and Horn consistency in $O(\log m)$ parallel depth, **provided** the relevant bridge entities enter the slate (which fails once $b^{L/2} > m/2$). Mandatory cheaper baseline for *single-pair* reachability: **semi-naive / bidirectional BFS** (Bancilhon 1986; Pohl 1971, recorded above), establishing an explicit multi-query amortization break-even $Q^*$.
- **Contribution note:** Nothing in Track 1c is claimed as a novel symbolic algorithm; the study tests how classical AC-3/MAC, min-sum BP, and local $m \times m$ Boolean squaring interact with the learned `views3` + `B2-inter` neural substrate, quantifying selectivity speedups, 51-row false-negative fragility, and slate-saturation limits.

## Step 3 / Track 2a: cross-domain analogical alignment, WL refinement, and soft network matching (2026-11-29)

For the [Track 2a pilot](memory-interface-v6-track2a-pilot.md) and [Track 2a confirmation contract](memory-interface-v6-track2a-contract.md). Search date 2026-11-29 (4 web searches).

- **Structure-Mapping Theory and SME (analogical relational alignment).**
  - **[search summary]** Gentner (1983), "Structure-Mapping: A Theoretical Framework for Analogy" (*Cognitive Science* 7(2):155–170; [doi:10.1207/s15516709cog0702_3](https://doi.org/10.1207/s15516709cog0702_3)); Falkenhainer, Forbus & Gentner (1989), "The Structure-Mapping Engine: Algorithm and Examples" (*Artificial Intelligence* 41(1):1–63; [doi:10.1016/0004-3702(89)90077-5](https://doi.org/10.1016/0004-3702(89)90077-5); query `Gentner 1983 Structure-Mapping Falkenhainer Forbus Gentner 1989 Structure-Mapping Engine doi`).
  - *Shown:* Analogical mapping aligns relational systems by matching higher-order relational structure rather than surface object attributes, obeying one-to-one correspondence and parallel connectivity.
  - *Differs:* SME aligns symbolic predicate-calculus descriptions with known predicate labels. Here both entity identities AND relation labels are hidden across two independently trained neural `views3` / `views1` models with unaligned latent spaces (`|cos(E^A, E^B)| ~ 0.08`), requiring zero-anchor relation discovery ($C_{rst}$ + `‖M_r x‖`) before entity alignment.
- **Weisfeiler-Leman (1-WL) color refinement and regular-graph lower bounds.**
  - **[search summary]** Weisfeiler & Leman (1968), "The reduction of a graph to canonical form and the algebra which appears therein"; Cai, Fürer & Immerman (1992), "An optimal lower bound on the number of variables for graph identification" (*Combinatorica* 12(4):389–410; [doi:10.1007/BF01305232](https://doi.org/10.1007/BF01305232); query `Weisfeiler Leman 1968 graph isomorphism color refinement Cai Furer Immerman 1992 regular graphs doi`).
  - *Shown:* 1-WL color refinement efficiently partitions asymmetric graphs into canonical roles, but is blind to regular graphs (assigning 1 single color class to any collection of regular graphs, regardless of cycle spectra).
  - *Differs & failure modes **[derived]**:* (1) In `v6`, pure `perm` relations (`r0..3, 12, 17`) are all regular (`deg = 1, 2`), so plain 1-WL collapses to `1/1024` accuracy even though cycle-length invariants + WL + AC-3 hit the exact $\mathbb{Z}_2$ automorphism ceiling (`0.500` at $k = 0$, `1.000` at $k = 1$). (2) On learned neural graphs, even tiny edge-error rates (`0.006%` on degree-512 `order` at `f = 0.8`, or `5–12%` on `perm` at `f = 0.05`) shatter exact discrete WL color hashes completely (`0.0000` accuracy), motivating sparse-only WL at `f = 0.8` and soft message-passing alignment at `f = 0.05`.
- **Graduated Assignment, Sinkhorn / Gromov-Wasserstein, and IsoRank / BP network alignment.**
  - **[search summary]** Gold & Rangarajan (1996), "A Graduated Assignment Algorithm for Graph Matching" (*IEEE TPAMI* 18(4):377–388; [doi:10.1109/34.491619](https://doi.org/10.1109/34.491619)); Peyré, Cuturi & Solomon (2016), "Gromov-Wasserstein Averaging of Kernel and Distance Matrices" (*ICML 2016*, PMLR 48:2664–2672; query `Gold Rangarajan 1996 Graduated Assignment graph matching Sinkhorn Peyre Cuturi Solomon 2016 Gromov-Wasserstein doi`); Singh, Xu & Berger (2008), "Global alignment of multiple protein interaction network with application to functional orthology detection" (*PNAS* 105(35):12763–12768; [doi:10.1073/pnas.0806626105](https://doi.org/10.1073/pnas.0806626105)); Bayati, Gleich, Saberi & Wang (2013), "Message-Passing Algorithms for Sparse Network Alignment" (*ACM TKDD* 7(1):Art. 3; [doi:10.1145/2435209.2435212](https://doi.org/10.1145/2435209.2435212); query `Bayati Gerritsen Gleich Saberi Wang 2013 message-passing belief propagation network alignment IsoRank Singh 2008 doi`).
  - *Shown:* Continuous doubly-stochastic relaxations (Sinkhorn-normalized IsoRank / graduated-assignment message passing $S^{(t+1)} \propto \sum_r (A_r S^{(t)} B_r^\top + A_r^\top S^{(t)} B_r)$) recover cross-network alignments under substantial edge noise where discrete isomorphism checkers fail.
  - *Program use & baselines:* Track 2a applies 3-way $C_{rst}$ QAP + 2-opt for unlabelled relation discovery and graduated-assignment Sinkhorn/IsoRank propagation for noisy 51-row entity alignment, compared against exact $\operatorname{Aut}$-orbit ceilings, cheaper single-relation baselines (`single_rel_deg_only`, `single_rel_walks`, `op_norm_profile_only`, `wl1_plain`), and non-isomorphic world negative controls. Nothing in Track 2a is claimed as a novel graph-matching algorithm; the study tests zero- and sparse-anchor cross-domain analogy directly across independently trained neural `views3` / `views1` worlds.

## Step 3 / Track 2b: event/pair reification and compositional binding for higher-arity relations (2026-11-29)

For the [Track 2b pilot](memory-interface-v6-track2b-pilot.md) and [Track 2b confirmation contract](memory-interface-v6-track2b-contract.md). Search date 2026-11-29 (3 web searches).

- **Davidsonian event semantics and RDF/knowledge-graph reification.**
  - **[search summary]** Davidson (1967), "The Logical Form of Action Sentences" (query `Davidson 1967 Logical Form of Action Sentences event reification RDF reification n-ary relations knowledge graphs`).
  - *Shown:* Higher-arity predicates can be reduced to binary relations by introducing explicit event/pair nodes $e$ linked to their participants via functional role projections ($\pi_1(e, x), \pi_2(e, y), \text{res}(e, z)$).
  - *Differs:* Symbolic reification stores observed facts only, leaving unobserved intermediate pair witnesses unavailable for quantification or chained composition $(x \circ y) \circ w = z$ unless constructed on demand ([architecture and next directions §4.2](architecture-and-next-directions.md)).
- **Knowledge hypergraphs and higher-arity KG embeddings.**
  - **[search summary]** Wen et al. (2016), "On the representation and embedding of knowledge bases beyond binary relations" (*IJCAI 2016*, m-TransH); Fatemi, Taslakian, Vázquez & Poole (2020), "Knowledge Hypergraphs: Prediction Beyond Binary Relations" (*IJCAI 2020*; [doi:10.24963/ijcai.2020/303](https://doi.org/10.24963/ijcai.2020/303), HSimplE / HypE; query `Fatemi Taslakian Vazquez Poole 2020 Knowledge Hypergraphs HSimplE HypE AAAI Wen 2016 m-TransH higher-arity relations doi`).
  - *Shown:* Binary-only projections lose higher-arity interactions; position-aware hypergraph scoring (HSimplE/HypE) handles $n$-ary tuples directly.
  - *Differs:* Rather than replacing the binary operator substrate, Track 2b tests whether a compact compositional pair encoder $\phi_{\text{pair}}(E_x, E_y)$ operating directly over frozen `views3` entity codes preserves binary functional projections $(\pi_1, \pi_2, \text{res})$ and plugs into Track 1c's selective AC-3 to materialize only $|D_x||D_y| \ll N^2$ pair nodes on demand.
- **Role-filler compositional binding (TPR / HRR).**
  - **[search summary]** Smolensky (1990), "Tensor Product Variable Binding and the Representation of Symbolic Structures in Connectionist Systems" (*Artificial Intelligence*; [doi:10.1016/0004-3702(90)90007-M](https://doi.org/10.1016/0004-3702(90)90007-M)); Plate (1995), "Holographic Reduced Representations" (*IEEE Trans. Neural Networks*; [doi:10.1109/72.377968](https://doi.org/10.1109/72.377968); query `Smolensky 1990 Tensor product variable binding Plate 1995 Holographic reduced representations doi`).
  - *Shown:* Multiplicative role-filler binding encodes ordered pairs in a fixed-dimensional vector space while allowing linear/bilinear unbinding of individual roles ($\pi_1, \pi_2$).
  - *Program use, failure modes & baselines:* Track 2b uses an ordered multiplicative pair encoder (`BilinearPairNet`: $[E_x, E_y, U(E_x) \odot V(E_y)]$) with bilinear readouts $(\pi_1, \pi_2, \text{res})$, explicitly ablated against (1) `binary_proj_baseline` (demonstrating quasigroup non-decomposability vs. `T4_decomposable`), (2) `sparse_observed_events` (exposing missing-witness failure on unseen compositions vs. exact retrieval on `T5_episodic_random`), (3) `sym_sum_pair` (cheaper orderless baseline that collapses on $\pi_1/\pi_2$ unbinding and non-abelian $D_{512}$), and (4) analytical $\Theta(N^2)$ full pair-table storage. Nothing here is claimed as a novel binding architecture; the study establishes the exact computational and generalization boundaries of on-demand pair nodes on top of `views3`.

## Step 3 / Track 1b: guided linear-space backtracking, hindsight distance heuristics, macro-operators, and coarse abstractions (2026-11-29)

For the [Track 1b contract draft](memory-interface-v6-track1b-contract-draft.md) (draft for external review; no run yet). Search date 2026-11-29 (5 web searches).

- **Linear-space heuristic backtracking (IDA*, RBFS, DFBnB).**
  - **[search summary]** Korf (1985), "Depth-First Iterative-Deepening: An Optimal Admissible Tree Search" (*Artificial Intelligence* 27(1):97–109; [doi:10.1016/0004-3702(85)90084-0](https://doi.org/10.1016/0004-3702(85)90084-0)); Korf (1993), "Linear-space best-first search" (*Artificial Intelligence* 62(1):41–78, §6 comparing linear-space DFBnB vs. IDA*/RBFS; [doi:10.1016/0004-3702(93)90054-4](https://doi.org/10.1016/0004-3702(93)90054-4); query `Korf 1985 Iterative-Deepening A* IDA* Korf 1993 Linear-space best-first search RBFS doi`); Zhang & Korf (1995), "Performance of linear-space search algorithms" (*Artificial Intelligence* 79(2):241–292; [doi:10.1016/0004-3702(95)00062-3](https://doi.org/10.1016/0004-3702(95)00062-3); query `"Performance of linear-space search algorithms" Zhang Korf 1995 Artificial Intelligence doi`).
  - *Shown:* IDA*, RBFS ($O(bL)$ stack), and linear-space DFBnB avoid $A^*$'s exponential open/closed-set RAM by keeping only the active recursion stack (or sibling bounds) while expanding nodes ordered by $f = g + h$.
  - *Differs & failure modes **[derived]**:* (1) On graphs with many reconvergent paths (e.g., 2D grids or commuting generators where $r_1 ; r_2 = r_2 ; r_1$), path-only cycle checks re-expand exponentially many **transpositions** unless paired with a bounded transposition cache ($O(C_{\text{TT}})$ RAM, cleared per IDA* bound or storing `(best_g, min_subtree_f)` to prevent unsound cross-iteration pruning). (2) With continuous `float32` heuristics $\hat{d}$, naive `next_bound = min(f > bound)` thrashes in $\sim 10^{-3}$ increments ($O(N_{\text{exp}}^2)$ restarts), requiring a minimum threshold step $\delta_f > 0$. (3) Learned neural heuristics $\hat{d}$ are generally **inadmissible**, so IDA* / DFBnB cannot claim cost-optimality without exhaustive branch-and-bound; mean and $P_{90}$ suboptimality ($L / L^*$) must be reported alongside solve rate and expansions.
- **Self-supervised hindsight & Bellman distance learning (HER, DeepCubeA).**
  - **[search summary]** Andrychowicz et al. (2017), "Hindsight Experience Replay" ([arXiv:1707.01495](https://arxiv.org/abs/1707.01495), [doi:10.48550/arXiv.1707.01495](https://doi.org/10.48550/arXiv.1707.01495)); Agostinelli, McAleer, Shmakov & Baldi (2019), "Solving the Rubik's Cube with Deep Reinforcement Learning and Search" (*Nature Machine Intelligence*, DeepCubeA; [arXiv:1805.07470](https://arxiv.org/abs/1805.07470), [doi:10.1038/s42256-019-0069-7](https://doi.org/10.1038/s42256-019-0069-7); query `Andrychowicz 2017 Hindsight Experience Replay HER Agostinelli 2019 DeepCubeA Solving the Rubik's Cube doi arxiv`).
  - *Shown:* Backward/hindsight rollouts generate goal-conditioned training pairs without task rewards, and 1-step Bellman / Deep Approximate Value Iteration (DAVI) sharpens raw walk-length upper bounds toward true shortest-path distances, guiding Weighted A* / batch search on high-diameter combinatorial puzzles.
  - *Differs & failure modes **[derived]**:* (1) Raw random walks systematically overestimate geodesic distance (e.g., `r ; r^{-1} = id`), requiring loop-erasure and/or 1-step Bellman targets. (2) Under noisy low-data neural hops, unguarded rollouts traverse false-positive shortcut edges and corrupt $\hat{d}$, requiring margin-filtered rollouts. (3) Unlike fixed-action-set policies, a state-only estimator $\hat{d}(E_u, E_b)$ is **operator-general** (surviving held-out or newly induced macro-operators without retraining), but **cannot beat uninformed `bidir_pohl`** on scrambled expander graphs where entity codes carry negligible mutual information with graph distance.
- **Weighted A*, bounded-width beam search, and bidirectional heuristic search (mandatory cheaper baselines).**
  - **[search summary]** Pohl (1970), "Heuristic search viewed as path finding in a graph" (*Artificial Intelligence* 1(3–4):193–204; [doi:10.1016/0004-3702(70)90007-X](https://doi.org/10.1016/0004-3702(70)90007-X)); Holte, Felner, Sharon & Sturtevant (2016), "Bidirectional Search That Is Guaranteed to Meet in the Middle" (*AAAI 2016*, MM; [doi:10.1609/aaai.v30i1.10436](https://doi.org/10.1609/aaai.v30i1.10436); query `Holte Felner Sharon Sturtevant 2016 Bidirectional Search That Is Guaranteed to Meet in the Middle MM AAAI Pohl 1970 Weighted A*`).
  - *Shown:* Weighted A* ($g + w h$, $w > 1$) and bidirectional heuristic search (MM / Bi-WA*) frequently expand far fewer nodes than IDA* on graphs with transpositions, at the cost of $O(\text{expansions})$ open/closed-set memory; bounded-width beam search caps memory at $O(W)$ at the cost of losing completeness.
  - *Program use:* All three (`weighted_a_star`, `beam_search`, `bi_wa_star` / `MM`, plus uninformed `bidir_pohl`) are mandatory baselines on the quality–time–memory Pareto frontier alongside `ida_star`, `ida_star_tt`, and `dfbnb_tt`.
- **Macro-operators, Minton's utility problem, and hierarchical abstractions.**
  - **[search summary]** Minton (1988, *AAAI-88*; expanded *Artificial Intelligence* 42(2–3):363–391, 1990; [doi:10.1016/0004-3702(90)90059-9](https://doi.org/10.1016/0004-3702(90)90059-9)); Knoblock (1994), "Automatically Generating Abstractions for Planning" (*Artificial Intelligence* 68(2):243–302, ALPINE; [doi:10.1016/0004-3702(94)90069-8](https://doi.org/10.1016/0004-3702(94)90069-8); query `Minton 1988 Quantitative results concerning the utility of explanation-based learning Knoblock 1994 Automatically generating abstractions for planning doi`); Sutton, Precup & Singh (1999), "Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning" (*Artificial Intelligence* 112(1–2):181–211, Options; [doi:10.1016/S0004-3702(99)00052-1](https://doi.org/10.1016/S0004-3702(99)00052-1)); Ellis et al. (2021), "DreamCoder: Bootstrapping inductive program synthesis with wake-sleep library learning" (*PLDI '21*; [arXiv:2006.08381](https://arxiv.org/abs/2006.08381), [doi:10.1145/3453483.3454080](https://doi.org/10.1145/3453483.3454080); query `Sutton Precup Singh 1999 Between MDPs and semi-MDPs Options Ellis 2021 DreamCoder PLDI doi arxiv`).
  - *Shown:* Adding macro-operators shortens effective horizon $L_{\text{eff}}$ but inflates branching $b \mapsto b + |\mathcal{M}|$ (**Minton's utility problem**), degrading net search cost unless pruned by empirical compression/utility (as in DreamCoder's MDL library selection). Coarse quotient abstractions shrink state space drastically, but only avoid backtracking when the **ordered monotonicity / downward refinement property** (Knoblock 1994) holds.
  - *Program use:* Track 1b tests (i) unpruned vs. MDL/utility-pruned same-space macros and (ii) learned equivalence-quotient abstractions on a benchmark containing **explicit broken-downward-refinement split rooms**, comparing naive top-down refinement vs. backtracking abstract refinement. Nothing in Track 1b is claimed as a novel search algorithm; the study establishes how these mechanisms integrate over learned `views3` + `B2-inter` + Track 1c/2b substrates at $L \approx 8\text{–}20$.

## Step 3 / Track 3: multi-factor disrupted sparse readers vs. multi-task subspace & group-sparsity penalties (2026-11-29)

For the [Track 3 pilot](memory-interface-v6-track3-pilot.md) and Track 3 confirmation contract (settling [direction review §C1](direction-review.md#c1-settle-whether-the-pressure-survives-more-than-one-factor), [architecture and next directions §4.2–4.3 O3 & §5](architecture-and-next-directions.md#5-practical-sequence-once-interface-contract-finishes), and the parked dense comparisons in [sparse fan-in vs. overparametrization](sparse-fan-in-versus-overparametrization-notes.md)). Search date 2026-11-29 (7 web searches).

- **Convex multi-task feature learning: stacked Group Lasso ($\ell_{2,1}$) vs. Trace / Nuclear Norm.**
  - **[search summary]** Yuan & Lin (2006), "Model selection and estimation in regression with grouped variables" (*JRSS-B* 68(1):49–67; query `"Model selection and estimation in regression with grouped variables" Yuan Lin 2006 group lasso`); Argyriou, Evgeniou & Pontil (2008), "Convex Multi-Task Feature Learning" (*Machine Learning* 73(3):243–272; earlier *NeurIPS 2006*; query `"Convex Multi-Task Feature Learning" Argyriou Evgeniou Pontil 2008 group lasso trace norm`).
  - *Shown:* Stacking task readouts $W = [W_1; \dots; W_T]$ and penalizing column $\ell_2$-norms ($\sum_j \|W[:, j]\|_2$, Group Lasso) selects a **shared axis-aligned coordinate subset** across tasks, whereas penalizing the trace/nuclear norm $\|W\|_*$ selects a **shared low-dimensional subspace** (invariant to orthogonal rotations of the code).
  - *Differs & failure modes **[derived]**:* (1) Classical MTL fixes the input features; here the sensory encoders $E_m(x)$ are jointly trained, creating a **code-rescaling loophole** (shrinking $W$ while scaling $E_m(x)$ upward), which must be closed by normalizing the code (e.g., unit sphere / RMS normalization with fixed scale) before reader input. (2) Both penalties are soft and require tuning $\lambda$ (counted as selection cost). (3) For factorized bilinear operator dictionaries $M_{rk} = \sum_h (c_{f,rkh} B_h + c_{b,rkh} B_h^\top)$, explicit L2 decay on the factors $(B, c_f, c_b)$ corresponds at the unconstrained optimum to a **variational nuclear norm** over the stacked vectorized operator matrix (Rennie & Srebro 2005, Lemma 1; see [architecture and next directions §4.1 B4](architecture-and-next-directions.md#b4--explicit-l2-factorisation-penalties-cross-operator-vs-per-operator-nuclear-norm-o3-corrected-derived)), whereas explicit L2 on expanded $M_{rk}$ annihilates the orthogonal nullspace $\operatorname{span}(E_{A,B})^\perp$ directly (Theorem B1) with zero SVD.
  - *Program use:* Direct dense controls alongside hard **shared rank-$r$ projection** ($\mathbb{R}^d \to \mathbb{R}^r$, testing whether a narrow shared subspace suffices without axis alignment so it can coexist with coordinate-mixing `views3` operators).
- **Mechanism sparsity & multi-task sparse-and-shared disentanglement.**
  - **[search summary]** Locatello et al. (2020), "Weakly-Supervised Disentanglement Without Compromises" (*ICML 2020*, PMLR 119; [arXiv:2002.02886](https://arxiv.org/abs/2002.02886); query `"Weakly-Supervised Disentanglement Without Compromises" Locatello 2020 arxiv`); Lachapelle et al. (2022), "Disentanglement via Mechanism Sparsity Regularization: A New Principle for Nonlinear ICA" (*CLeaR 2022*; [arXiv:2107.10098](https://arxiv.org/abs/2107.10098)) and "Partial Disentanglement via Mechanism Sparsity" ([arXiv:2207.07732](https://arxiv.org/abs/2207.07732); query `"Disentanglement via Mechanism Sparsity" Lachapelle 2022 arxiv sparse readout identifiability`); Fumero et al. (2023), "Leveraging Sparse and Shared Feature Activations for Disentangled Representation Learning" (*NeurIPS 2023*; [arXiv:2304.07939](https://arxiv.org/abs/2304.07939); query `"Leveraging Sparse and Shared Feature Activations for Disentangled Representation Learning" Fumero 2023 NeurIPS arxiv`).
  - *Shown:* Unsupervised disentanglement is unidentifiable, but pairing **sparse sufficiency** (each task/mechanism depends on only a small subset of latent coordinates) with **minimality / sharing** (related tasks reuse the same coordinates) identifies multi-factor representations up to permutation and coordinate-wise transforms and improves OOD transfer.
  - *Differs & theoretical prediction **[derived]**:* Our historical 1-factor `sparse48` / `random_rewire` mechanism (`k = 1`, uniform random rewiring; [count-coordinate analysis](count-coordinate-analysis.md)) achieved transfer by forcing *every* coordinate to carry the single factor redundantly—the exact opposite of factor-disjoint sparsity. For $F \ge 2$ independent factors:
    1. **Uniform random rewiring at $k = 1$** forces every factor's reader to jump uniformly across all $d$ coordinates, creating a **structural non-invertibility obstruction**: either coordinates specialize (breaking rewired units that land on the wrong factor's coordinate) or every coordinate mixes all $F$ factors (unreadable from a single scalar $k = 1$).
    2. **Gradient-guided RigL (`k = 1`) with per-relation readers** breaks that symmetry: each relation grows toward the coordinate(s) with largest gradient for *its own* factor, allowing spontaneous factor-coordinate specialization—unless rich-get-richer scale feedback collapses all readers onto one factor.
    3. **Higher fan-in (`k = 2, 4`)** permits linear demixing of $F = 2$ factors within a shared subspace, but may weaken cross-sense alignment pressure relative to `k = 1` or a tight rank-$r$ bottleneck.
- **Rotational invariance vs. sparsity and kernel vs. rich regimes.**
  - **[search summary]** Ng (2004), "Feature selection, L1 vs. L2 regularization, and rotational invariance" (*ICML 2004*; query `"Feature selection, L1 vs. L2 regularization, and rotational invariance" Ng 2004 ICML`); Woodworth et al. (2020), "Kernel and Rich Regimes in Overparametrized Models" (*COLT 2020*, PMLR 125:3635–3673; [arXiv:2002.09277](https://arxiv.org/abs/2002.09277); query `"Kernel and Rich Regimes in Overparametrized Models" Woodworth 2020 arxiv`).
  - *Shown:* Rotation-invariant learners (L2, standard dense nets in the lazy/kernel regime) pay $\Omega(d)$ sample complexity against irrelevant dimensions and find min-L2 interpolants that do not align ungrounded OOD subspaces, whereas axis-aligned sparse learners (L1) scale as $O(\log d)$ and small-initialization rich-regime factorizations exhibit low-rank / sparse implicit bias.
  - *Program use:* Explains why plain `dense` and persistent `random_sparse` fail withheld cross-sense transfer in our setup, and motivates testing `shared_lowrank`, `group_lasso`, `nuclear_norm`, and per-relation `RigL` / `random_rewire` / `inplace_reset` across $k \in \{1, 2, 4\}$ and $F \in \{1, 2, 3\}$ factors. Nothing here is claimed as a novel disentanglement or multi-task method; Track 3 is the decisive architectural test of whether `sparse48`-style disrupted sparse readers survive $F \ge 2$ independent factors or whether a dense subspace bottleneck / penalty supersedes them at the sensory-to-core boundary.

## Phase A: minimal unknown environments, active probing, online relational updates, and habit suspension (2026-11-30)

For the [Phase A pre-contract design decisions](phase-a-precontract-design.md) bridging the [post-`v6` boundary checkpoint](post-v6-boundary-checkpoint.md) into [personal small intelligence direction §5 Phase A](personal-small-intelligence-direction.md#phase-a--minimal-unknown-environment--active-probing) (pre-contract review, revised after external review; no contract frozen, no runs executed). Search date 2026-11-30 (13 web searches; evidence tags follow `[abstract]` = abstract/proceedings/search-summary scope).

- **Bayes-Adaptive MDPs/POMDPs and Information-Directed Sampling (exact VoI vs. tractable surrogates).**
  - **[abstract]** Duff (2002), *Optimal Learning: Computational Procedures for Bayes-Adaptive Markov Decision Processes* (PhD dissertation, UMass Amherst); Ross, Chaib-draa & Pineau (2007/2008), "Bayes-Adaptive POMDPs" (*NIPS 2007*); Guez, Silver & Dayan (2012/2013), "Efficient Bayes-Adaptive Reinforcement Learning using Sample-Based Search" (*NIPS 2012*; *JAIR* 48:841–883, 2013, BAMCP; [doi:10.1613/jair.4117](https://doi.org/10.1613/jair.4117); query `"Bayes-Adaptive" MDP Duff 2002 Guez Silver Dayan 2012 BAMCP Ross Chaib-draa Pineau 2008 BAPOMDP doi arxiv`); Russo & Van Roy (2014/2018), "Learning to Optimize via Information-Directed Sampling" (*NIPS 2014*; *Operations Research* 66(1):230–252, 2018; [arXiv:1403.5556](https://arxiv.org/abs/1403.5556), [doi:10.1287/opre.2017.1663](https://doi.org/10.1287/opre.2017.1663); query `"Information-Directed Sampling" Russo Van Roy 2014 2018 AND "Bayesian Active Learning by Disagreement" Houlsby 2011 BALD AND "Query by Committee" Seung 1992 doi arxiv`).
  - *Shown:* Augmenting physical state with posterior model belief casts exploration–exploitation as exact Bayes-optimal planning (BAMDP/BAPOMDP), but exact belief-tree search is computationally intractable outside tiny domains; BAMCP approximates it via root sampling inside MCTS, and IDS balances squared expected regret against 1-step information gain.
  - *Differs:* Classical BAMDPs/BAPOMDPs maintain explicit parametric Dirichlet/tabular posteriors over transition matrices. Here the relational model is a compact neural `views3` + `B2-inter` core (`3.40 MB`) augmented by a bounded episodic overlay and optional structural-analogy hypotheses (Track 2a).
  - *Implications & baselines **[derived, hypothesis]**:* On small discrete Phase A relational worlds ($N \approx 128\text{–}256$), a tractable **exact hypothesis-elimination / finite-family Bayesian VoI oracle (`oracle_voi`)** can be computed over the ground-truth structural hypothesis class as an upper-bound reference, measuring how closely cheap `views3` / `mitm_oe` version-space probing approaches Bayes-optimal sample efficiency at a fraction of the compute.
- **Optimism under uncertainty and unknown-graph exploration (mandatory cheaper baselines & structural-generalization requirement).**
  - **[abstract]** Kearns & Singh (2002), "Near-Optimal Reinforcement Learning in Polynomial Time" (*Machine Learning* 49(2–3):209–232, $E^3$; [doi:10.1023/A:1017984413808](https://doi.org/10.1023/A:1017984413808)); Brafman & Tennenholtz (2002/2003), "R-MAX — A General Polynomial Time Algorithm for Near-Optimal Reinforcement Learning" (*JMLR* 3:213–231; [doi:10.1162/153244303765208377](https://doi.org/10.1162/153244303765208377)); Jaksch, Ortner & Auer (2010), "Near-optimal Regret Bounds for Reinforcement Learning" (*JMLR* 11:1563–1600, UCRL2; query `"R-max" Brafman Tennenholtz 2002 "E3" Kearns Singh 2002 "UCRL2" Jaksch Ortner Auer 2010 exploration MDP doi`); Yamauchi (1997), "A Frontier-Based Approach for Autonomous Exploration" (*IEEE CIRA '97*, pp. 146–151; [doi:10.1109/CIRA.1997.613851](https://doi.org/10.1109/CIRA.1997.613851); query `"A Frontier-Based Approach for Autonomous Exploration" Yamauchi 1997 AND "active" "graph exploration" unknown graph deterministic finite automaton competitive ratio doi`); Deng & Papadimitriou (1999), "Exploring an unknown graph" (*J. Graph Theory* 32(3):265–297; [doi:10.1002/(SICI)1097-0118(199911)32:3<265::AID-JGT6>3.0.CO;2-8](https://doi.org/10.1002/(SICI)1097-0118(199911)32:3%3C265::AID-JGT6%3E3.0.CO;2-8)); Panaite & Pelc (1999), "Exploring unknown undirected graphs" (*J. Algorithms* 33(2):281–295; [doi:10.1006/jagm.1999.1043](https://doi.org/10.1006/jagm.1999.1043); query `"Exploring an Unknown Graph" Deng Papadimitriou 1999 AND "Exploring Unknown Undirected Graphs" Panaite Pelc 1999 doi`).
  - *Shown:* Simply treating unvisited `(s, a)` transitions as maximally informative/optimistic (`R-max` / `frontier_bfs`) explores arbitrary tabular MDPs and unknown graphs in polynomial / near-linear steps with zero neural machinery.
  - *Decisive benchmark implication **[derived]**:* In an unstructured random graph where transitions share no cross-state regularity, `R-max` / nearest-unexplored-frontier is already near-optimal; no neural uncertainty estimator can beat it. For Phase A active probing to demonstrate a genuine win over `R-max` / `frontier_bfs`, the environment **must contain generalizable relational structure** (global/typed action operators, composite relations, recurring room/mechanism schemas, algebraic invariants, or structural isomorphism to a known world) where probing one informative `(s, a)` resolves many unvisited `(s', a')` pairs simultaneously. Both `random_walk` and `frontier_bfs / R-max` are mandatory cheaper baselines (plus an unstructured-graph negative control verifying honest parity when no transferable structure exists).
- **Query-by-Committee, BALD, Ensemble Disagreement, Active Inference (EFE), and the Noisy-TV failure mode.**
  - **[abstract]** Seung, Opper & Sompolinsky (1992), "Query by Committee" (*COLT '92*, pp. 287–294; [doi:10.1145/130385.130417](https://doi.org/10.1145/130385.130417)); Freund, Seung, Shamir & Tishby (1997), "Selective Sampling Using the Query by Committee Algorithm" (*Machine Learning* 28(2–3):133–168; [doi:10.1023/A:1007330508534](https://doi.org/10.1023/a:1007330508534)); Houlsby, Huszár, Ghahramani & Lengyel (2011), "Bayesian Active Learning for Classification and Preference Learning" (BALD; [arXiv:1112.5745](https://arxiv.org/abs/1112.5745)); Shyam, Jaśkowski & Gomez (2019), "Model-Based Active Exploration" (*ICML 2019*, MAX; [arXiv:1810.12162](https://arxiv.org/abs/1810.12162)); Pathak, Gandhi & Gupta (2019), "Self-Supervised Exploration via Disagreement" (*ICML 2019*; [arXiv:1906.04161](https://arxiv.org/abs/1906.04161)); Sekar et al. (2020), "Planning to Explore via Self-Supervised World Models" (*ICML 2020*, Plan2Explore; [arXiv:2005.05960](https://arxiv.org/abs/2005.05960); query `"Self-Supervised Exploration via Disagreement" Pathak Gandhi Gupta 2019 AND "Plan2Explore" Sekar 2020 AND "Model-Based Active Exploration" Shyam 2019 MAX doi arxiv`); Friston et al. (2015), "Active inference and epistemic value" (*Cognitive Neuroscience* 6(4):187–214; [doi:10.1080/17588928.2015.1020053](https://doi.org/10.1080/17588928.2015.1020053)); Millidge, Tschantz & Buckley (2021), "Whence the Expected Free Energy?" (*Neural Computation* 33(2):447–482; [arXiv:2004.08128](https://arxiv.org/abs/2004.08128), [doi:10.1162/neco_a_01354](https://doi.org/10.1162/neco_a_01354)); Burda et al. (2019), "Exploration by Random Network Distillation" (*ICLR 2019*, RND; [arXiv:1810.12894](https://arxiv.org/abs/1810.12894); queries `"Active inference and epistemic value" Friston 2015 AND "Whence the Expected Free Energy" Millidge Tschantz Buckley 2021 AND "Exploration by Random Network Distillation" Burda 2019 noisy TV doi arxiv` and `"Millidge" "Whence the Expected Free Energy" "epistemic" "Bayes-optimal" OR "information gain" AND "Burda" "noisy TV" aleatoric epistemic curiosity failure mode`).
  - *Shown:* BALD / QBC / ensemble disagreement estimates epistemic mutual information $I(y; \theta \mid x, \mathcal{D})$ — distinguishing reducible **epistemic** disagreement across plausible models from irreducible **aleatoric** noise, which traps naive prediction-error curiosity on a **"noisy TV"** (Burda et al. 2019). Millidge et al. (2021) clarify that Active Inference's Expected Free Energy (EFE) does not arise automatically from future Variational Free Energy; its epistemic term is mathematically equivalent to Bayesian optimal experimental design (BALD / information gain) paired with pragmatic goal utility.
  - *Differs & program use **[read, derived, hypothesis]**:* `views3` (`lin_0, nl_0, lin_1`) already provides a zero-extra-network heterogeneous 3-view committee with certified `v3_margin_pos` (`1.0000` empirical AUROC on fresh `576–580`; threshold $\tau$ pilot-calibrated for short $N = 256$ online bursts and cross-checked with online prequential accuracy) and cross-view disagreement `peer_u_max` (`0.929` row-level AUROC **[read]**). Phase A uses these exact existing signals (plus Track 1a `mitm_oe` version-space disagreement and Track 2a alignment entropy) rather than bolting on an RND network, **while including an explicit stochastic noisy-TV distractor arm** under clean deterministic-movement / set-valued-inspection semantics so deterministic 2-branch unions never collide with the `k_out > 1` stochastic detector.
  - *Known failure mode **[derived]**:* A 3-view neural committee can still suffer **correlated blind-spot collapse** (all 3 views agree confidently on an unvisited or systematically biased region, as seen on `s580 r7`), proving that committee disagreement alone cannot catch every error — motivating both a zero-label **algebraic surprise** invariant check (`deg=1` functionality / converse round-trip violations) and explicit habit suspension below.
- **Active finite-automaton identification without free reset ($L^*$ and homing sequences).**
  - **[abstract]** Angluin (1987), "Learning Regular Sets from Queries and Counterexamples" (*Information and Computation* 75(2):87–106, $L^*$; [doi:10.1016/0890-5401(87)90052-6](https://doi.org/10.1016/0890-5401(87)90052-6)); Rivest & Schapire (1993), "Inference of Finite Automata Using Homing Sequences" (*Information and Computation* 103(2):299–347; [doi:10.1006/inco.1993.1026](https://doi.org/10.1006/inco.1993.1026); query `"Inference of Finite Automata Using Homing Sequences" Rivest Schapire 1993 AND "Learning Regular Sets from Queries and Counterexamples" Angluin 1987 doi`).
  - *Shown:* Exact active identification of an unknown finite-state transition world without a free teleport/reset oracle requires navigating from the current state to informative test states and applying distinguishing/homing sequences to separate aliased states.
  - *Differs & program use **[derived]**:* Pool-based active learning assumes $O(1)$ access to any `(s, a)` query. In interactive Phase A environments without free teleportation, the real cost of a probe is **`travel_steps(s_curr → s_probe) + 1`**. Phase A therefore scores destination states via **cluster-amortized VoI** (`sum top-k U(s, a) / (k + d_known(s_curr, s))`) plus opportunistic zero-detour probes along transit walks (preventing myopic 1-probe ping-pong), enforces strong connectivity on primary worlds, and adds a reversible-vs.-sink safety subtest.
- **Dyna / Prioritized Sweeping, fast episodic memory, warm-start remedies, and online seeded graph matching.**
  - **[abstract]** Sutton (1990), "Integrated Architectures for Learning, Planning, and Reacting Based on Approximating Dynamic Programming" (*ICML 1990*, pp. 216–224, Dyna; [doi:10.5555/93126.93153](https://doi.org/10.5555/93126.93153)); Moore & Atkeson (1993), "Prioritized sweeping: Reinforcement learning with less data and less time" (*Machine Learning* 13:103–130; [doi:10.1007/BF00993104](https://doi.org/10.1007/BF00993104); query `"Prioritized Sweeping" Moore Atkeson 1993 AND "Dyna" Sutton 1990 "Integrated Architectures for Learning, Planning, and Reacting" doi`); Blundell et al. (2016), "Model-Free Episodic Control" (MFEC; [arXiv:1606.04460](https://arxiv.org/abs/1606.04460)); Fishkind et al. (2019), "Seeded Graph Matching" (*Pattern Recognition* 87:203–215; [arXiv:1209.0367](https://arxiv.org/abs/1209.0367), [doi:10.1016/j.patcog.2018.09.038](https://doi.org/10.1016/j.patcog.2018.09.038); query `"Seeded graph matching" Fishkind Adali Patsolic Meng Lyzinski Vogelstein 2019 AND "Tabu Search" Glover 1989 AND "Model-Free Episodic Control" Blundell 2016 doi arxiv`); alongside Ash & Adams (2020) Shrink-and-Perturb (`**[abstract]**`, already recorded above).
  - *Shown:* Fast episodic tables absorb single-shot transitions immediately without gradient churn; Dyna / Prioritized Sweeping propagate surprising transitions into planning immediately; Shrink-and-Perturb mitigates warm-start generalization loss under incremental data arrival; Seeded Graph Matching propagates partial node/edge correspondences across graphs via doubly-stochastic relaxation.
  - *Differs & program use **[read, derived, hypothesis]**:* Directly updating `views3` weights on every 1-step observation causes gradient churn, slow 1-shot absorption, and localized-neighborhood local minima (consistent with Cormier et al. 2016, Ash & Adams 2020, Chaudhry et al. 2019, and our Track 3 docking follow-up **[read]**). Phase A therefore unifies fast Dyna lookup and slow `views3` consolidation over one single bounded `EpisodicTransitionStore` (explicitly comparing `warm_start_burst`, `shrink_and_perturb_burst`, and `periodic_micro_refit` at matched CPU seconds), tests `K`-branch multi-start + negative-anchor contrast for incremental anchor-outward docking (`A3`), and runs **verified-support-normalized online `crst_full` + Sinkhorn/IsoRank** (`A2`, treating `analogy_prior` strictly as soft margin-priced edges and gating against non-isomorphic $W_C$). Mandatory cheaper baseline: **`tabular_dyna`**.
- **Dual-process habit arbitration, non-destructive latent-cause extinction, and Tabu-based habit suspension.**
  - **[abstract]** Daw, Niv & Dayan (2005), "Uncertainty-based competition between prefrontal and dorsolateral striatal systems for behavioral control" (*Nature Neuroscience* 8:1704–1711; [doi:10.1038/nn1560](https://doi.org/10.1038/nn1560)); Keramati, Dezfouli & Piray (2011), "Speed/accuracy trade-off between the habitual and the goal-directed processes" (*PLoS Computational Biology* 7(5):e1002055; [doi:10.1371/journal.pcbi.1002055](https://doi.org/10.1371/journal.pcbi.1002055)); Gershman, Blei & Niv (2010), "Context, learning, and extinction" (*Psychological Review* 117(1):197–209; [doi:10.1037/a0017808](https://doi.org/10.1037/a0017808); queries `"Uncertainty-based competition between prefrontal and dorsolateral striatal" Daw Niv Dayan 2005 AND "Speed/accuracy trade-off between the habitual and the goal-directed" Keramati 2011 AND "Context, learning, and extinction" Gershman Blei Niv 2010 doi` and `"Keramati" 2011 "value of information" habit goal-directed arbitration AND "Gershman" 2010 "latent cause" extinction renewal non-destructive`); Glover (1989), "Tabu Search — Part I" (*ORSA J. Computing* 1(3):190–206; [doi:10.1287/ijoc.1.3.190](https://doi.org/10.1287/ijoc.1.3.190)).
  - *Shown:* Daw et al. (2005) and Keramati et al. (2011) arbitrate between fast habits and slow model-based planning using relative uncertainty and compute-cost/accuracy trade-offs. Gershman et al. (2010) show that non-destructive behavioral adaptation under changed contingencies works by inferring a new latent context/cause rather than overwriting prior associations. Glover (1989) uses short-term tabu masks paired with an aspiration criterion to push structured search out of local optima without deadlocking on mandatory bottlenecks.
  - *Differs & critical insight **[derived, hypothesis]**:* Pure uncertainty/prediction-error arbitration (Daw 2005; Keramati 2011) **fails the local-consistency trap**: once a working habit reliably succeeds on its narrow corridor, its uncertainty and prediction error are both near zero, so it is never overridden to discover a hidden faster shortcut or an out-of-corridor context exception. Phase A therefore implements **non-destructive habit suspension** by combining (i) Glover-style **soft corridor tabu penalty + aspiration criterion** (holding the working habit read-only and intact while allowing shared mandatory bottleneck prefixes and forcing `IDA*-TT` to diverge at viable branch points), (ii) explicit `cf_suspension` provenance tagging, and (iii) Gershman-style **inferred minimal-pivot context-split reconciliation** (no oracle `context_id`; inferring a 1-literal observable predicate splitting $C_0$ vs. $C_1$ so old habit retention stays `0.000` forgetting). Mandatory cheaper baselines: **`uncertainty_only_arbitration`** (expected to stay trapped in local consistency), **`epsilon_greedy_jitter`** (unstructured noise), **`hard_first_edge_tabu`** (expected to fail shared-prefix shortcuts), and **`destructive_retrain`** (expected to forget $C_0$).
- **Contribution note:** Nothing in Phase A claims a novel bandit, BAMDP, or tabu-search algorithm. The contribution is integrating active relational probing, unified fast-episodic + slow-`views3` online updates, verified-support online Track 2a analogy, anchor-outward frozen docking, and non-destructive habit suspension directly over the frozen `3.40 MB` `views3` + `B2-inter` substrate, and measuring the exact sample-efficiency, compute, and byte-growth Pareto frontier against classical tabular (`R-max` / `tabular_dyna`), unstructured-noise (`epsilon_greedy`), and exact-oracle (`oracle_voi`) baselines.

## Phase B: tools as learnable operators, stateful black-box discovery, external offloading, and domain-conditioned reliability (2026-11-30)

For the [Phase B pre-contract design decisions](phase-b-precontract-design.md) bridging the [Phase A boundary checkpoint](phase-a-boundary-checkpoint.md) into [personal small intelligence direction §5 Phase B](personal-small-intelligence-direction.md#phase-b--tools-as-learnable-operators) (pre-contract review, revised after external review; no contract frozen, no runs executed). Search date 2026-11-30 (12 web searches; evidence tags follow `[abstract]` = abstract/proceedings/search-summary scope).

- **Relational action-model learning, operator preconditions, and affordances.**
  - **[abstract]** Pasula, Zettlemoyer & Kaelbling (2007), "Learning Symbolic Models of Stochastic Domains" (*JAIR* 29:309–352; [doi:10.1613/jair.2113](https://doi.org/10.1613/jair.2113)); Konidaris, Kaelbling & Lozano-Pérez (2018), "From Skills to Symbols: Learning Symbolic Representations for Abstract High-Level Planning" (*JAIR* 61:215–289; [doi:10.1613/jair.5575](https://doi.org/10.1613/jair.5575); query `"Learning Symbolic Models of Stochastic Domains" Pasula Zettlemoyer Kaelbling 2007 JAIR AND "From Skills to Symbols" Konidaris Kaelbling Lozano-Perez 2018 JAIR doi`); Mourão, Zettlemoyer, Petrick & Steedman (2012), "Learning STRIPS Operators from Noisy and Incomplete Observations" (*UAI 2012*, pp. 614–623; [arXiv:1210.4889](https://arxiv.org/abs/1210.4889); query `"Toward Open Set Recognition" Scheirer de Rezende Rocha Sapkota Boult 2013 TPAMI AND "Learning STRIPS Operators from Noisy and Incomplete Observations" Mourao Zettlemoyer Petrick Steedman 2012 UAI AND "Subjective Logic" Josang 2016 doi`); Chitnis, Silver, Tenenbaum, Lozano-Pérez & Kaelbling (2022), "Learning Neuro-Symbolic Relational Transition Models for Bilevel Planning" (*IROS 2022*; [arXiv:2105.14074](https://arxiv.org/abs/2105.14074)); Khetarpal, Ahmed, Comanici, Abel & Precup (2020), "What can I do here? A Theory of Affordances in Reinforcement Learning" (*ICML 2020*; [arXiv:2006.15085](https://arxiv.org/abs/2006.15085); queries `"Learning Neuro-Symbolic Relational Transition Models for Bilevel Planning" Chitnis Silver Tenenbaum Lozano-Perez Kaelbling 2022 AND "What can I do here? A Theory of Affordances in Reinforcement Learning" Khetarpal 2020 ICML doi arxiv`, `"Konidaris" "From Skills to Symbols" precondition initiation set failure mode AND "Vaandrager" "Model Learning" equivalence query counterexample state explosion AND "Petrick Bacchus" PKS sensing runtime knowledge-level planning`, and `"OpenMax" Bendale Boult 2016 CVPR doi AND "Scheirer" 2013 open space risk open set recognition AND "Khetarpal" 2020 affordances intent partial models planning speedup`).
  - *Shown:* Planning soundly with learned skills/tools requires learning both **precondition / initiation sets** (affordances) and **effect models**; affordance-informed partial models prune irrelevant state–action pairs and sharply cut search branching factor (Khetarpal et al. 2020), while mismatched preconditions/image sets break high-level plan soundness (Konidaris et al. 2018).
  - *Differs & program use **[read, derived, hypothesis]**:* Rather than inducing symbolic PDDL schemas over fixed predicate libraries, Phase B models initially undocumented tools over the frozen `views3` + `B2-inter` substrate—explicitly comparing **basis-curried binary heads** $Op(t, x) = \sum_h (\alpha_{f,h}(e_t, E_x) B_h + \alpha_{b,h}(e_t, E_x) B_h^\top)$ ([continuous, hybrid, and functional entities §2.1](continuous-hybrid-and-functional-entities-notes.md#a-entities-as-curried-state-transforming-operators-opa-and-opa-u-derived-hypothesis)) against standalone Track 2b `BilinearPairNet` on basis-aligned vs. basis-orthogonal binary tools—paired with **three-valued (`VALID`, `DOMAIN_ERR`, `UNPROBED`) operator-response applicability masks** grounded in [types from geometry v1](set-types-geometry-v1-results.md) (`1.000` held-out transfer, while avoiding Finding 4's cold-start over-pruning of uncovered types **[read]**).
  - *Known failure modes & baselines:* Conflating passive argument slots with tool-operator slots degrades compositional inference (`1.00 → 0.53` **[read]**); skipping applicability masks inflates planner branching, whereas hard-masking unprobed clusters risks spurious `UNSAT`. Mandatory cheaper baselines: **`untyped_tool_planner`**, **`hard_mask_cold_start`**, **`tabular_memorize_tool`**, **`sym_sum_tool_arg`** (collapses on non-abelian 2-arg tools), **`random_tool_probe`**, and **`doc_oracle_upper`**.
- **Active black-box automata learning (Mealy / Register Automata) and metamorphic probing.**
  - **[abstract]** Shahbaz & Groz (2009), "Inferring Mealy Machines" (*FM 2009*, LNCS 5850, pp. 207–222; [doi:10.1007/978-3-642-05089-3_14](https://doi.org/10.1007/978-3-642-05089-3_14)); Cassel, Howar, Jonsson & Steffen (2016), "Active Learning for Extended Finite State Machines" (*Formal Aspects of Computing* 28(2):233–263; [doi:10.1007/s00165-016-0355-5](https://doi.org/10.1007/s00165-016-0355-5)); Vaandrager (2017), "Model Learning" (*Communications of the ACM* 60(2):86–95; [doi:10.1145/3015571](https://doi.org/10.1145/3015571); query `"Model Learning" Vaandrager 2017 Communications of the ACM AND "Inferring Mealy Machines" Shahbaz Groz 2009 AND "Active Learning for Extended Finite State Machines" Cassel Howar Jonsson Steffen 2016 doi`); Chen, Kuo, Liu, Poon, Towey, Tse & Zhou (2018), "Metamorphic Testing: A Review of Challenges and Opportunities" (*ACM Computing Surveys* 51(1):Art. 4; [doi:10.1145/3143561](https://doi.org/10.1145/3143561); query `"Metamorphic Testing: A Review of Challenges and Opportunities" Chen Kuo Liu Poon Towey Tse Zhou 2018 ACM Computing Surveys doi`).
  - *Shown:* Black-box stateful software APIs (caches, locks, cursors, mode registers) correspond to Mealy / Extended Finite State Machines (Register Automata); active model learning identifies control states via distinguishing sequences, while **metamorphic testing** checks algebraic relations across multiple inputs/outputs without needing a ground-truth test oracle.
  - *Differs & failure modes **[derived]**:* (1) Classical MAT model learning assumes a free equivalence oracle and suffers **state explosion** when data payloads (entity IDs) are merged with finite control states. Phase B separates **small finite tool control modes** $q \in \mathcal{Q}_{\text{tool}}$ from **parametric entity payloads** handled by `views3`/`BasisCurried`/`BilinearPairNet`. (2) Parking on `k_out_immediate >= 3` alone falsely kills advancing deterministic cursors (`rec_0 → rec_1 → rec_2 → rec_3`), so Phase B runs **self-periodicity + reset/mutator replay checks** (verifying whether a candidate reset tool $t_r$ restores repeatable prefix sequences `seq_A == seq_B`) alongside differential canary probes before classifying a tool as `broken_stochastic`. (3) Metamorphic probes plus cross-tool `MitmOE` equivalence discovery ($T_a \equiv T_b$, $T_{\text{fast}} \equiv T_2 \circ T_1$) provide zero-oracle self-verification and multi-step fallback synthesis. Mandatory cheaper baselines: **`stateless_tool_model`** (expected to misclassify stateful tools as Noisy-TV noise) and **`tabular_mealy_flat`** (state-explosion baseline).
- **Knowledge-level planning with sensing / information-gathering tools and runtime replanning.**
  - **[abstract]** Golden, Etzioni & Weld (1994), "Omnipotence without Omniscience: Efficient Sensor Management for Planning" (*AAAI 1994*, XII; [aaai94-162](https://www.aaai.org/Library/AAAI/1994/aaai94-162.php)); Petrick & Bacchus (2002), "A Knowledge-Based Approach to Planning with Incomplete Information and Sensing" (*AIPS 2002*, PKS; [aips02-022](https://www.aaai.org/Library/AIPS/2002/aips02-022.php)); Yoon, Fern & Givan (2007), "FF-Replan: A Baseline for Probabilistic Planning" (*ICAPS 2007*; [icaps07-046](https://www.aaai.org/Library/ICAPS/2007/icaps07-046.php); query `"A Knowledge-Based Approach to Planning with Incomplete Information and Sensing" Petrick Bacchus 2002 PKS AND "Omnipotence without Omniscience" Golden Etzioni Weld 1994 XII AND "FF-Replan" Yoon Fern Givan 2007 ICAPS doi`).
  - *Shown:* Querying an external store or sensor returns a value unknown at plan time; tracking full belief sets over possible worlds explodes, whereas **knowledge-level planning** (PKS/XII) tracks `KnowVal(k)` preconditions/effects explicitly, plans sensing calls to acquire missing bindings, and replans online once runtime observations arrive (FF-Replan).
  - *Differs & program use **[derived, hypothesis]**:* External KV tools in Phase B hold volatile facts unknown before execution, and all task goals are specified purely in environment/relational terms (never leaking tool IDs). Extending `IDA*-TT` / `mac_selective` with symbolic `KnowVal(slot)` tags and a **composite transposition key `(env_state, tool_fsm_modes, canonical_bound_slate_tuple)`** prevents post-tool self-loop pruning (`env_only_tt_key` ablation) while letting the planner synthesize sensing + transform + environment chains and replan upon runtime observation. Under a **continuous shadow-compilation lifecycle**, every deterministic tool starts callable as an `external_query_op` and compiles to an internal zero-call simulator only upon mature prequential accuracy (`p_preq >= 0.95`) and margin—avoiding premature locking on under-sampled binary algebraic ops. Mandatory cheaper baselines: **`blind_planner_no_know_goal`** and **`env_only_tt_key`**.
- **Neural tool use and external non-parametric memory offloading (Toolformer, ReAct, RAG, DNC).**
  - **[abstract]** Graves et al. (2016), "Hybrid computing using a neural network with dynamic external memory" (*Nature* 538:471–476, DNC; [doi:10.1038/nature20101](https://doi.org/10.1038/nature20101)); Lewis et al. (2020), "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (*NeurIPS 2020*, RAG; [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)); Schick et al. (2023), "Toolformer: Language Models Can Teach Themselves to Use Tools" ([arXiv:2302.04761](https://arxiv.org/abs/2302.04761)); Yao et al. (2023), "ReAct: Synergizing Reasoning and Acting in Language Models" (*ICLR 2023*; [arXiv:2210.03629](https://arxiv.org/abs/2210.03629); queries `"Toolformer: Language Models Can Teach Themselves to Use Tools" Schick 2023 AND "ReAct: Synergizing Reasoning and Acting" Yao 2023 AND "Retrieval-Augmented Generation" Lewis 2020 AND "Hybrid computing using a neural network with dynamic external memory" Graves 2016 DNC doi arxiv` and `"Toolformer" Schick 2023 self-supervised API call documentation limitations AND "ReAct" Yao 2023 hallucination tool composition AND "RAG" Lewis 2020 non-parametric external memory staleness`).
  - *Shown:* Offloading volatile/large knowledge to non-parametric external memory (DNC, RAG) decouples model parameter size from external corpus size; Toolformer inserts single-shot API calls from self-supervised loss filtering; ReAct interleaves reasoning and tool calls.
  - *Known failure modes & diffs **[abstract, derived]**:* (1) Toolformer cannot chain tool outputs into downstream tool inputs, is non-interactive, ignores API cost, and requires massive pretraining text + pre-specified API syntax. (2) ReAct suffers observation-induced hallucination and error compounding across multi-step tool chains. (3) RAG suffers **index-generator staleness** and **parametric-vs.-external conflict** when external stores mutate while parametric weights retain stale facts. Phase B explicitly tests **strictly flat $O(1)$ core parameter size** across `64×` external KV scaling ($M_{\text{ext}} \in \{256, 1{,}024, 4{,}096, 16{,}384\}$) plus **mid-episode external KV mutation**, contrasting against **`internal_memory_only`** (proving task impossibility without offloading) and **`memorize_into_store`** ($\Theta(M_{\text{ext}})$ byte growth + stale-cache failure on mutation).
- **Contextual & non-stationary bandits, CUSUM change-point detection, and multi-source reliability.**
  - **[abstract]** Li, Chu, Langford & Schapire (2010), "A Contextual-Bandit Approach to Personalized News Article Recommendation" (*WWW '10*, LinUCB; [doi:10.1145/1772690.1772758](https://doi.org/10.1145/1772690.1772758), [arXiv:1003.0146](https://arxiv.org/abs/1003.0146)); Garivier & Moulines (2011), "On Upper-Confidence Bound Policies for Switching Bandit Problems" (*ALT 2011*; [doi:10.1007/978-3-642-24412-4_16](https://doi.org/10.1007/978-3-642-24412-4_16), [arXiv:0805.3415](https://arxiv.org/abs/0805.3415)); Page (1954), "Continuous Inspection Schemes" (*Biometrika* 41(1–2):100–115, CUSUM; [doi:10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100)); Liu, Lee & Shroff (2018), "A Change-Detection Based Framework for Piecewise-Stationary Multi-Armed Bandit Problem" (*AAAI 2018*, CUSUM-UCB; [doi:10.1609/aaai.v32i1.11677](https://doi.org/10.1609/aaai.v32i1.11677), [arXiv:1711.03539](https://arxiv.org/abs/1711.03539); queries `"A Contextual-Bandit Approach to Personalized News Article Recommendation" Li Chu Langford Schapire 2010 LinUCB AND "On Upper-Confidence Bound Policies for Switching Bandit Problems" Garivier Moulines 2011 AND "A Change-Detection Based Framework for Piecewise-Stationary Multi-Armed Bandit" Liu Lee Shroff 2018 doi arxiv` and `"Continuous Inspection Schemes" Page 1954 Biometrika CUSUM doi AND "Garivier Moulines" discounted UCB sliding window non-stationary bandit failure mode AND "Liu Lee Shroff" CUSUM-UCB change detection false alarm`); Dawid & Skene (1979), "Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm" (*JRSS-C* 28(1):20–28; [doi:10.2307/2346806](https://doi.org/10.2307/2346806)); Yin, Han & Yu (2008), "Truth Discovery with Multiple Conflicting Information Providers on the Web" (*IEEE TKDE* 20(6):796–808, TruthFinder; [doi:10.1109/TKDE.2007.190745](https://doi.org/10.1109/TKDE.2007.190745)); Dong, Berti-Equille & Srivastava (2009), "Integrating Conflicting Data: The Role of Source Dependence" (*PVLDB* 2(1):550–561; [doi:10.14778/1687627.1687689](https://doi.org/10.14778/1687627.1687689); query `"Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm" Dawid Skene 1979 AND "Truth Discovery with Multiple Conflicting Information Providers on the Web" Yin Han Yu 2008 AND "Integrating Conflicting Data: The Role of Source Dependence" Dong Berti-Equille Srivastava 2009 VLDB doi`); Jøsang (2016), *Subjective Logic: A Formalism for Reasoning Under Uncertainty* (Springer; [doi:10.1007/978-3-319-42337-1](https://doi.org/10.1007/978-3-319-42337-1)).
  - *Shown:* Reliability is domain- and context-conditioned (Dawid–Skene, TruthFinder, LinUCB, Subjective Logic); non-stationary staleness exposes a sharp trade-off between passive discounting/sliding windows (D-UCB / SW-UCB: continuous data loss on stationary phases and variance-vs.-delay tuning sensitivity) and explicit change-point detection (CUSUM / CUSUM-UCB: fast shift reaction trading off detection delay vs. false-alarm rate).
  - *Differs & closed-form theoretical predictions **[derived, hypothesis]**:* Under 1-shot `bump-and-replan` fallback to $t_{\text{fb}}$, trying tool $t$ once in domain $d$ has exact expected step cost $\mathbb{E}[\text{cost}(t, d)] = c_t + (1 - \hat{p}_{t,d})(C_{\text{detect}} + V_{\text{fallback}}(d))$. At $c_{\text{fast}} = 1, C_{\text{detect}} = 1$, exact break-even reliability is **$p^* = 0.40$** against $c_{\text{safe}} = 4$ (and **$p^* = 0.50$** against $c_{\text{live}} = 3$): optimal routing retains stationary `T_noisy` ($p = 0.80 \implies \mathbb{E}[\text{cost}] = 2.00 < 4.00$) with fallback while abandoning stale `T_cache_stale` ($p = 0.15 \implies \mathbb{E}[\text{cost}] = 5.25 > 4.00$). Phase B benchmarks five compact $O(1)$-per-`(tool, domain)` reliability trackers **strictly without an oracle** (using metamorphic checks, ATMS lineage + $O(\log L)$ active relational bisection to prevent multi-tool credit-assignment strikes, `disputed` zero-oracle arbitration on mismatches, and stakes-weighted spot-checks $\hat{\lambda}_{\text{drift}}\Delta n \cdot C_{\text{fail}} > c_{\text{check}}$): (1) `global_trust_only` (fails specialist pair), (2) `stationary_beta_ucb` (sluggish after `T_shift` staleness), (3) `sliding_window_ucb` (Garivier & Moulines 2011), (4) `asymmetric_cliff_trust` ([direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29) $w = \frac{1+g}{1+g+3b}$ + 1-strike cliff — predicted **[derived]** to catch `100% → 15%` staleness fast while risking false cliffs below $p^* = 0.40$ on stationary `80%` noise), and (5) **contextual Beta/Subjective-Logic + CUSUM** (predicted to retain stationary `80%` `T_noisy` while rapidly abandoning stale `15%` `T_cache_stale`).
- **Open-set recognition, unknown-object abstention, and data-vs.-operator privilege separation.**
  - **[abstract]** Scheirer, de Rezende Rocha, Sapkota & Boult (2013), "Toward Open Set Recognition" (*IEEE TPAMI* 35(7):1757–1772; [doi:10.1109/TPAMI.2012.256](https://doi.org/10.1109/TPAMI.2012.256)); Bendale & Boult (2016), "Towards Open Set Deep Networks" (*CVPR 2016*, pp. 1563–1572, OpenMax; [doi:10.1109/CVPR.2016.173](https://doi.org/10.1109/CVPR.2016.173)).
  - *Shown:* Closed-set neural models suffer unbounded **open space risk**, confidently misclassifying unseen out-of-set entities into known classes unless open-set rejection is explicitly enforced.
  - *Differs & program use **[read, derived, hypothesis]**:* Closes Phase A `A1`'s known-catalog scope limit ([Phase A checkpoint §4.1](phase-a-boundary-checkpoint.md#4-honest-scope-limits-carried-into-phase-b)): when an external KV store or tool returns a previously unseen entity handle $u_{\text{new}}$, the agent never snaps it to a nearest catalog code (`closed_set_nearest_snap` baseline); it allocates a typed `ungrounded` `DataHandle` in the bounded working-memory slate, enforces a **data-vs.-operator privilege firewall** (data handles can never execute as `op_id`s or overwrite `direct_env` records), abstains (`U`) on unprobed relations, and grounds $u_{\text{new}}$ via frozen-core `A3` docking (`0.000` drift) only if persistent structural edges accumulate.
- **Contribution note:** Nothing in Phase B claims a novel automata-learning, planning-with-sensing, or change-detection bandit algorithm. The contribution is unifying active undocumented tool discovery (basis-curried vs. `BilinearPairNet` binary heads, three-valued geometry-based applicability masks, metamorphic + cross-tool `MitmOE` equivalence, reset-replay stateful/cursor probing, and continuous shadow compilation), PKS-style external KV offloading with composite TT keys and strictly flat $O(1)$ core parameters across `64×` external-knowledge growth, open-world unseen-entity abstention + privilege firewall, and oracle-free domain-conditioned reliability (exact Bellman 1-shot fallback pricing, ATMS lineage bisection, `disputed` arbitration, and stakes-weighted spot-checks) inside one compact `ToolUsingRelationalAgent` built on the frozen `views3` + `B2-inter` substrate, evaluated on controlled synthetic toolbanks and a deterministic local software-tool sandbox.

## Phase C: Question-Asking, Provenance, Echo/Copying Detection, Belnap B4 Revision, and Smooth Change-Point Epistemic Control (2026-11-30)

For the [Phase C pre-contract design](phase-c-precontract-design.md) and Phase C pilot / confirmation contracts. Search date 2026-11-30 (11 web searches).

- **Value of Information (VoI), costed active learning, and POMDP asking-for-help (Ask vs. Probe).**
  - **[abstract]** Howard (1966), "Information Value Theory" (*IEEE Trans. Systems Science and Cybernetics* SSC-2(1):22–26; [doi:10.1109/tssc.1966.300074](https://doi.org/10.1109/tssc.1966.300074)); Krause & Guestrin (2009), "Optimal Value of Information in Graphical Models" (*JAIR* 35:557–591; [doi:10.1613/jair.2737](https://doi.org/10.1613/jair.2737); query `"Information Value Theory" Howard 1966 AND "Optimal Value of Information in Graphical Models" Krause Guestrin 2009 JAIR doi`); Settles (2009), "Active Learning Literature Survey" (UW–Madison CS TR 1648); Doshi-Velez, Pineau & Roy (2012), "Reinforcement Learning with Limited Reinforcement: Using Bayes Risk for Active Learning in POMDPs" (*Artificial Intelligence* 187:115–132; earlier ICML 2008); Rosenthal & Veloso (2011/2012), "Modeling Humans as Observation Providers using POMDPs" (*RO-MAN 2011*) & "Mobile Robot Planning to Seek Help with Spatially-Situated Tasks" (*AAAI 2012*; query `"Active Learning Literature Survey" Settles 2009 AND "POMDP" "asking for help" OR "querying" costed oracle Rosenthal Veloso Doshi-Velez doi`).
  - *Shown:* An epistemic action (asking a human oracle or running a physical/tool probe) has net utility $\text{NetVoI}(q) = \mathbb{E}_{o \sim p(\cdot \mid b, q)}[\max_a \mathbb{E}[U(a) \mid b, q, o]] - \max_a \mathbb{E}[U(a) \mid b] - c(q)$. Optimal selection chooses an epistemic action iff $\max_q \text{NetVoI}(q) > 0$, choosing self-probing over asking whenever $\text{NetVoI}(\text{probe}) \ge \text{NetVoI}(\text{ask})$ (e.g., cheap reversible self-probes beat costly human interruptions), while choosing a targeted question when asking resolves decision-relevant uncertainty that probing cannot cheaply or safely resolve.
  - *Known failure modes & diffs **[abstract, derived]**:* Pure uncertainty- or inconsistency-only asking (`always_ask_on_uncertainty`, `inconsistency_only_asker`) either over-asks on decision-irrelevant ambiguity (wasting question budget when all consistent hypotheses lead to the same optimal action, $\text{VoI} = 0$) or under-asks on coherent-but-ambiguous hypotheses (decision-relevant VoI, user-private preference, and untaught unfamiliarity where internal contradiction is zero). Exact multi-step POMDP VoI is NP-hard in general graphical models (Krause & Guestrin 2009); Phase C operates over compact bounded hypothesis slates ($|\mathcal{H}| \le 16$) where myopic 1-step exact Expected Value of Information (EVOI) is exact in $O(|\mathcal{Q}| \cdot |\mathcal{H}| \cdot |\mathcal{A}|)$ microseconds on CPU.
- **Active preference elicitation & minimax regret (User-Private Preferences — Trigger 4).**
  - **[abstract]** Boutilier (2002), "A POMDP Formulation of Preference Elicitation Problems" (*AAAI-02*, pp. 239–246; [PDF](https://cdn.aaai.org/AAAI/2002/AAAI02-037.pdf)); Boutilier, Patrascu, Poupart & Schuurmans (2006), "Constraint-Based Optimization and Utility Elicitation" (*Artificial Intelligence* 170(8–9):686–713; [doi:10.1016/j.artint.2006.02.003](https://doi.org/10.1016/j.artint.2006.02.003)); Braziunas & Boutilier (2007), "Minimax Regret Based Elicitation of Generalized Additive Utilities" (*UAI-07*, pp. 25–32; [arXiv:1206.5255](https://doi.org/10.48550/arXiv.1206.5255); query `"A POMDP Formulation of Preference Elicitation" Boutilier 2002 AAAI AND "minimax regret" preference elicitation Braziunas Boutilier doi`).
  - *Shown:* User-private preferences cannot be inferred from world physics alone; querying only when expected decision regret / minimax regret exceeds question cost—and selecting the maximally discriminative pairwise/pivot comparison—minimizes user burden while avoiding bad commitments.
  - *Differs & program use **[derived, hypothesis]**:* Links directly to [direction §2.3 Trigger 4](personal-small-intelligence-direction.md#23-asking-questions-beyond-internal-inconsistency-alone) and [direction §8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527) (conditional commitments instead of averaging over surviving hypotheses). Crucially, if one candidate dominates under *every* plausible user preference (zero minimax regret / $\text{VoI} = 0$), the agent must act without asking!
- **Safe exploration, irreversibility, and human-in-the-loop confirmation (Trigger 5).**
  - **[abstract]** Moldovan & Abbeel (2012), "Safe Exploration in Markov Decision Processes" (*ICML 2012*, pp. 1711–1718; [arXiv:1205.4810](https://arxiv.org/abs/1205.4810)); García & Fernández (2015), "A Comprehensive Survey on Safe Reinforcement Learning" (*JMLR* 16(42):1437–1480; [PDF](http://www.jmlr.org/papers/volume16/garcia15a/garcia15a.pdf); query `"Safe Exploration in Markov Decision Processes" Moldovan Abbeel 2012 ICML AND "Comprehensive Survey on Safe Reinforcement Learning" Garcia Fernandez 2015 JMLR doi`); Saunders, Sastry, Stuhlmüller & Evans (2018), "Trial without Error: Towards Safe Reinforcement Learning via Human Intervention" (*AAMAS 2018*; [arXiv:1707.05173](https://doi.org/10.48550/arXiv.1707.05173); query `"Trial without Error: Towards Safe Reinforcement Learning via Human Intervention" Saunders Sastry Stuhlmuller Evans 2018 AAMAS AND "A Survey on Truth Discovery" Li Gao Meng Li Su Zhao Fan Han 2016 SIGKDD doi`).
  - *Shown:* When an action is irreversible or carries catastrophic penalty $C_{\text{irrev}} \gg c_{\text{ask}}$, standard exploration causes unacceptable failures even at small residual uncertainty $p_{\text{err}}$; exact risk-bounded decision theory requires querying a human blocker/oracle whenever $p_{\text{err}} \cdot C_{\text{irrev}} > c_{\text{ask}}$ (and conversely skipping confirmation when an action is reversible and cheap to self-probe, $C_{\text{rev}} < c_{\text{ask}}$).
  - *Differs & program use **[derived, hypothesis]**:* Rather than hard-coding an ad-hoc safety threshold separate from VoI, Phase C derives Trigger 5 directly from the exact same $\text{NetVoI}$ calculus: when $C_{\text{fail}}$ is large ($C_{\text{irrev}} = 40.0$, $c_{\text{ask}} = 3.0$), even residual uncertainty $p_{\text{err}} = 0.10$ yields $\text{NetVoI}(\text{ask}) = 0.10 \times 40 - 3 = +1.0 > 0$, triggering confirmation automatically, whereas at $C_{\text{rev}} = 1.0$, $\text{NetVoI}(\text{ask}) < 0$ so the agent self-probes instead of nagging!
- **Multi-source truth discovery, source-dependence / copying detection, and Sybil/echoing defense.**
  - **[abstract]** Dong, Berti-Equille & Srivastava (2009), "Integrating Conflicting Data: The Role of Source Dependence" (*PVLDB* 2(1):550–561; [doi:10.14778/1687627.1687689](https://doi.org/10.14778/1687627.1687689)); Pochampally, Das Sarma, Dong, Meliou & Srivastava (2014), "Fusing Data with Correlations" (*SIGMOD 2014*; [doi:10.1145/2588555.2593764](https://doi.org/10.1145/2588555.2593764); query `"Integrating Conflicting Data: The Role of Source Dependence" Dong Berti-Equille Srivastava 2009 VLDB AND "Fusing Data with Correlations" Pochampally Das Sarma Dong Meliou Srivastava 2014 SIGMOD doi`); Li, Gao, Meng, Li, Su, Zhao, Fan & Han (2016), "A Survey on Truth Discovery" (*ACM SIGKDD Explorations* 17(2):1–16; [doi:10.1145/2897350.2897352](https://doi.org/10.1145/2897350.2897352); query `"A Truth Maintenance System" Doyle 1979 Artificial Intelligence doi AND "copying detection" "shared false values" Dong Berti-Equille Srivastava 2009 VLDB`).
  - *Shown:* Naive majority voting and independence-assuming truth discovery (Dawid–Skene, TruthFinder) catastrophically fail when multiple sources copy from one upstream origin (echo/Sybil amplification): $M$ copies of one wrong source outvote $1$–$2$ accurate independent sources! Dong et al. (2009) prove that **shared false values** (two sources agreeing on the *same* specific wrong value out of $V \gg 1$ alternatives) provide exponential Bayesian likelihood evidence of copying ($P(\text{same false} \mid \text{indep}) \propto 1/V$ vs. $P(\text{same false} \mid \text{copy}) \approx c$), enabling **unsupervised statistical copying detection even when provenance tags are absent or forged**; Pochampally et al. (2014) extend this to arbitrary positive/negative source correlations.
  - *Differs & program use **[derived, hypothesis]**:* Phase C tests **both** layers of echo defense: (1) **explicit immutable origin-set deduplication** when provenance metadata is present (`origin_id`, [direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29)), AND (2) **statistical shared-error copying detection** (Dong et al. 2009 log-likelihood ratio over shared non-majority / refuted outputs) when an adversary strips or spoofs origin IDs across $M = 5$ opaque Sybil channels! This prevents a trivial "read the `origin_id` field" shortcut while directly testing real source-dependence inference.
- **Four-valued Belnap logic (`B4`), TMS/ATMS, AGM selective belief revision, provenance semirings, epistemic vigilance, and privilege hierarchy.**
  - **[abstract]** Belnap (1977), "A Useful Four-Valued Logic" (*Modern Uses of Multiple-Valued Logic*, pp. 5–37; [doi:10.1007/978-94-010-1161-7_2](https://doi.org/10.1007/978-94-010-1161-7_2)); Doyle (1979), "A Truth Maintenance System" (*Artificial Intelligence* 12(3):231–272; [doi:10.1016/0004-3702(79)90008-0](https://doi.org/10.1016/0004-3702(79)90008-0)); de Kleer (1986), "An Assumption-based TMS" (*Artificial Intelligence* 28(2):127–162; [doi:10.1016/0004-3702(86)90080-9](https://doi.org/10.1016/0004-3702(86)90080-9)); Alchourrón, Gärdenfors & Makinson (1985), "On the Logic of Theory Change" (*J. Symbolic Logic* 50(2):510–530; [doi:10.2307/2274239](https://doi.org/10.2307/2274239); query `"A Useful Four-Valued Logic" Belnap 1977 AND "An Assumption-based TMS" de Kleer 1986 Artificial Intelligence AND "On the Logic of Theory Change" Alchourron Gardenfors Makinson 1985 doi`); Green, Karvounarakis & Tannen (2007), "Provenance Semirings" (*PODS 2007*, pp. 31–40; [doi:10.1145/1265530.1265535](https://doi.org/10.1145/1265530.1265535)); Sperber, Clément, Heintz, Mascaro, Mercier, Origgi & Wilson (2010), "Epistemic Vigilance" (*Mind & Language* 25(4):359–393; [doi:10.1111/j.1468-0017.2010.01394.x](https://doi.org/10.1111/j.1468-0017.2010.01394.x); query `"Provenance Semirings" Green Karvounarakis Tannen 2007 PODS AND "Epistemic Vigilance" Sperber Clement Heintz Mascaro Mercier Origgi Wilson 2010 Mind and Language doi`); Greshake et al. (2023), "Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection" (*AISec@CCS 2023*; [doi:10.1145/3605764.3623985](https://doi.org/10.1145/3605764.3623985)); Wallace et al. (2024), "The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions" ([arXiv:2404.13208](https://arxiv.org/abs/2404.13208); query `"Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection" Greshake 2023 AND "The Instruction Hierarchy" Wallace 2024 arXiv doi`).
  - *Shown:* Belnap's 4-valued logic (`SUPPORTED`, `OPPOSED`, `UNKNOWN`, `DISPUTED`) prevents logical explosion under conflicting testimony; ATMS minimal assumption supports and provenance semirings enable exact **selective belief revision** (retracting a discredited source removes beliefs supported *solely* by it while retaining beliefs with remaining independent support); epistemic vigilance separates source **competence** from **benevolence/adversariality**; indirect prompt injection arises when untrusted third-party data crosses into privileged instruction/belief channels.
  - *Differs & program use **[read, derived, hypothesis]**:* Directly closes the deferred `disputed` fourth truth value from [taught truth v1](taught-truth-v1.md) and Stage 3 selective revision from [shared-output brief](shared-output-brief.md). Also explicitly tests the **"hen→bird" multi-valued relation scar** ([direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29)): a relation inferred from raw testimony to be multi-valued (`set` / many-to-many) must **not** treat two distinct co-true targets as mutually exclusive contradictions, whereas a functional (`deg = 1`) relation marks distinct competing values as `DISPUTED`.
- **Bayesian Online Changepoint Detection (BOCPD) & smooth change-point mixture routing (Closing Phase B's High-Stakes Staleness Gap).**
  - **[abstract]** Adams & MacKay (2007), "Bayesian Online Changepoint Detection" ([arXiv:0710.3742](https://arxiv.org/abs/0710.3742)); Fearnhead & Liu (2007), "On-Line Inference for Multiple Changepoint Problems" (*JRSS-B* 69(4):589–605; [doi:10.1111/j.1467-9868.2007.00601.x](https://doi.org/10.1111/j.1467-9868.2007.00601.x); query `"Bayesian Online Changepoint Detection" Adams MacKay 2007 arXiv AND "On-Line Inference for Multiple Changepoint Problems" Fearnhead Liu 2007 JRSS-B doi`).
  - *Shown:* Exact run-length filtering maintains a posterior distribution over time since the last changepoint, yielding a **smooth predictive mixture** over pre-shift and post-shift regimes rather than a brittle binary hard-reset threshold.
  - *Differs & exact theoretical fix for [Phase B checkpoint §4.2](phase-b-boundary-checkpoint.md#4-honest-scope-limits-carried-into-phase-c) **[read, derived]**:* In Phase B `B3`, fixed hard-reset `CUSUM-UCB` (`h = 2.3`) retained stationary `80%` noise (`p* = 0.40`) cleanly (`94.2%` usage), **but** required 3 consecutive failures before flushing pre-shift history—causing `9.8` failures (`3.511` cost) on high-stakes staleness where exact Bellman break-even is **$p^* = 0.867$** (`C_fail = 12.0` vs. `c_live = 3.0`). Replacing hard-reset CUSUM with a compact **$O(1)$-memory bounded-run-length BOCPD / 2-regime Beta-Bernoulli changepoint filter** (`64 B` per `(source, domain)`):
    - After `50` clean calls and `1` failure on a `100%`-reliable source, the posterior shift weight rises smoothly enough that $\hat{p}_{\text{eff}}$ drops from `~0.98` to **`~0.76–0.82`**:
      - **Under low stakes ($p^* = 0.40$, stationary `80%` noise):** `0.78 > 0.40`, so the router **still retains** the noisy-but-cheap source with near-zero false lock-outs!
      - **Under high stakes ($p^* = 0.867$, abrupt `100% → 15%` staleness):** `0.78 < 0.867`, so the router **suspends immediately after 1 strike** (or spot-checks/asks before risking another `C_fail = 12` blowup), closing Phase B's high-stakes regret gap from a single principled Bayesian posterior without hand-tuned cliff heuristics!
- **Non-myopic / amortized curiosity-driven asking to learn & learning-progress parking (Phase C Follow-Up, 2026-11-30).**
  - **[abstract]** Golovin & Krause (2011), "Adaptive Submodularity: Theory and Applications in Active Learning and Stochastic Optimization" (*JAIR* 42:427–486; [doi:10.1613/jair.3278](https://doi.org/10.1613/jair.3278)); Oudeyer, Kaplan & Hafner (2007), "Intrinsic Motivation Systems for Autonomous Mental Development" (*IEEE Trans. Evolutionary Computation* 11(2):265–286; [doi:10.1109/TEVC.2006.890271](https://doi.org/10.1109/TEVC.2006.890271); query `"Adaptive Submodularity: Theory and Applications in Active Learning" Golovin Krause 2011 JAIR doi AND "Intrinsic Motivation Systems for Autonomous Mental Development" Oudeyer Kaplan Hafner 2007 IEEE doi`); Cakmak & Thomaz (2012), "Designing Robot Learners that Ask Good Questions" (*HRI 2012*; [doi:10.1145/2157689.2157693](https://doi.org/10.1145/2157689.2157693)); Laird, Gluck, Anderson et al. (2017), "Interactive Task Learning" (*IEEE Intelligent Systems*; [doi:10.1109/MIS.2017.3121552](https://doi.org/10.1109/MIS.2017.3121552); query `"Designing Robot Learners that Ask Good Questions" Cakmak Thomaz 2012 HRI doi AND "Interactive Task Learning" Laird Gluck Anderson 2017 IEEE Intelligent Systems doi`).
  - *Shown:* Myopic 1-step VoI only queries when a single immediate decision pays back the query cost, missing high-value rule-learning questions whose payoff amortizes across many future episodes (Golovin & Krause 2011; Laird et al. 2017). Cakmak & Thomaz (2012) show human teachers strongly dislike redundant/uninformative queries, while Oudeyer et al. (2007) show that intrinsic curiosity must track **empirical learning progress** (derivative of predictive accuracy) to abandon unlearnable random noise rather than stalling on it.
  - *Differs & program use **[derived, hypothesis]**:* Phase C Follow-Up (`World C5: CuriosityAskToLearn`) adds an **Amortized Curiosity Controller** scoring $\text{NetVoI}_{\text{curious}}(r) = H_{\text{rem}}(r) \cdot \hat{g}_{\text{gen}}(r) \cdot \Delta U_{\text{task}} + \Delta U_{\text{now}} - c_{\text{ask}}$ with recurrence gating (`seen >= 2`, suppressing one-off queries) and prequential learning-progress parking (via `MitmOEVersionSpace` + `OnlineViews3Core`, parking unlearnable `R_random` once `p_preq` fails to rise), explicitly benchmarked against `myopic_evoi_only`, `naive_always_curious`, and `passive_memorize_user_answers`.
- **Contribution note:** Nothing in Phase C claims a novel VoI formula, truth-discovery algorithm, or changepoint filter. The contribution is unifying (1) exact myopic EVOI **Ask-vs.-Probe** control across all five question triggers (`contradiction/disputed`, `unfamiliarity`, `decision-relevant ambiguity`, `user-private preference`, `irreversibility`) plus amortized learning-progress **curiosity-to-learn** (`C5`), (2) 4-valued Belnap `B4` provenance-preserving belief revision with separable supports, explicit origin-set + statistical shared-error copying/Sybil defense, multi-valued relation protection, and channel privilege boundaries, and (3) $O(1)$-memory bounded-run-length BOCPD smooth change-point routing inside one compact `EpistemicRelationalAgent` on top of the frozen `views3` + `B2-inter` + `phase_b_core.py` substrate, with strict zero-leakage opaque-ID interfaces and zero short-circuited baselines.

---

### Phase D: Two-Gate Consolidation, Variation-Aware Skill Compilation, Bounded Personal Growth & Upgradable Core Portability (2026-11-30)

Search date: `2026-11-30` (seven targeted primary-source searches building on the earlier Minton / DreamCoder / Options / CLS / Grokking notes above). All external citations below are tagged **[abstract]** (abstract/proceedings/DOI verification scope) and separated from local measurements (**[read]**) and architectural deductions (**[derived, hypothesis]**).

- **Macro-operator utility, chunking, and semantic library compression (Gate 1 Skill Compilation).**
  - **[abstract]** Fikes, Hart & Nilsson (1972), "Learning and Executing Generalized Robot Plans" (*Artificial Intelligence* 3:251–288, MACROPS / triangle tables; [doi:10.1016/0004-3702(72)90051-3](https://doi.org/10.1016/0004-3702(72)90051-3)); Laird, Rosenbloom & Newell (1986), "Towards Chunking as a General Learning Mechanism" (*AAAI-86*; [AAAI PDF](https://www.aaai.org/AAAI/1986/aaai86-034.pdf); CMU report [doi:10.1184/R1/6616880](https://doi.org/10.1184/R1/6616880)); Minton (1988/1990), "Quantitative Results Concerning the Utility of Explanation-Based Learning" (*Artificial Intelligence* 42(2–3):363–391; [doi:10.1016/0004-3702(90)90059-9](https://doi.org/10.1016/0004-3702(90)90059-9)); Botea, Enzenberger, Müller & Schaeffer (2005), "Macro-FF: Improving AI Planning with Automatically Learned Macro-Operators" (*JAIR* 24:581–621; [doi:10.1613/jair.1696](https://doi.org/10.1613/jair.1696); query `"Learning and executing generalized robot plans" Fikes Hart Nilsson 1972 MACROPS AND "Macro-FF" Botea 2005 JAIR doi`); Ellis et al. (2021), "DreamCoder" (*PLDI '21*; [doi:10.1145/3453483.3454080](https://doi.org/10.1145/3453483.3454080)); Bowers et al. (2023), "Top-Down Synthesis for Library Learning" (*POPL 2023*, Stitch; [arXiv:2211.16605](https://arxiv.org/abs/2211.16605), [doi:10.1145/3571234](https://doi.org/10.1145/3571234); query `"egg: Fast and extensible equality saturation" Willsey 2021 POPL AND "Stitch: Corpus-Guided Semantic Compression" Bowers 2023 POPL doi arxiv`).
  - *Shown:* Generalizing concrete solution traces into reusable macro-operators or chunks (MACROPS, Soar, Macro-FF, DreamCoder, Stitch) reduces search depth $L \to L_{\text{eff}}$ on recurring tasks, **but** naive accumulation triggers **Minton's utility problem**: branching factor expands ($b \mapsto b + |\mathcal{M}|$) and matching/expansion overhead degrades performance on unrelated tasks unless candidates are filtered by strict empirical net utility (compression minus branching/match cost) and bounded capacity.
  - *Differs & program use **[read, derived, hypothesis]**:* Track 1b already reproduced a `5.47×` search blowup under unfiltered symbolic macros (`[read]`, [Track 1b contract](memory-interface-v6-track1b-contract.md)). Phase D Gate 1 therefore enforces (i) **recurrence + positive net-utility admission** (compiled only when repeated across distinct instances AND measured savings exceed branching/match overhead over the base `IDA*-TT` planner), (ii) **capped skill bank with online utility eviction** (zero promotion on one-off noise streams), and (iii) **applicability/goal-relevance gating** so unrelated tasks incur zero branching blowup. Mandatory zero-stub baselines: `no_compilation_base_planner`, `naive_compile_all_macros`, `frequency_only_no_utility_gate`, and `unbounded_episodic_cache`.
- **Variability of practice, version spaces, equality saturation (E-graphs), quality-diversity & MDL compression (Practice as Generative Pattern of Valid Variations).**
  - **[abstract]** Schmidt (1975), "A schema theory of discrete motor skill learning" (*Psychological Review* 82(4):225–260; [doi:10.1037/h0076770](https://doi.org/10.1037/h0076770)); Mitchell (1982), "Generalization as Search" (*Artificial Intelligence* 18(2):203–226, Version Spaces; [doi:10.1016/0004-3702(82)90040-6](https://doi.org/10.1016/0004-3702(82)90040-6); query `"Schema theory of discrete motor learning" Schmidt 1975 "variability of practice" AND "Version spaces" Mitchell 1982 "Generalization as Search" doi`); Willsey et al. (2021), "egg: Fast and Extensible Equality Saturation" (*POPL 2021*; [arXiv:2004.03082](https://arxiv.org/abs/2004.03082), [doi:10.1145/3434304](https://doi.org/10.1145/3434304)); Mouret & Clune (2015), "Illuminating Search Spaces by Mapping Elites" (MAP-Elites; [arXiv:1504.04909](https://arxiv.org/abs/1504.04909)); Power et al. (2022), "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets" ([arXiv:2201.02177](https://arxiv.org/abs/2201.02177); query `"Continual lifelong learning with neural networks: A review" Parisi 2019 AND "Illuminating search spaces by mapping elites" Mouret Clune 2015 AND "Grokking: Generalization beyond overfitting" Power 2022 doi arxiv`).
  - *Shown:* Schmidt's variability-of-practice theory distinguishes rigid trace repetition from learning a **recall/recognition schema** (invariant relational rule + validity boundary) across varied contexts. Mitchell's version spaces show that both positive and **near-boundary negative examples** are required to prevent over-generalization (spurious equivalence). E-graphs (`egg`) demonstrate that storing a compact set of **verified local rewrite equivalences** $\mathcal{G}$ represents exponentially many valid alternative derivations in $O(|\mathcal{G}|)$ space rather than enumerating an $O(|\text{variants}|)$ lookup table (or MAP-Elites grid).
  - *Differs & program use **[derived, hypothesis]**:* Directly instantiates [direction §2.6](personal-small-intelligence-direction.md#26-practice-as-learning-the-generative-pattern-of-valid-variations): a Gate 1 skill stores a compact declarative spec $(C, \mathcal{G}, \text{boundary\_examples})$—an invariant relational core $C$, verified rewrite generators $\mathcal{G}$ (commutativity $a \circ b \equiv b \circ a$, operator equivalence $t_1 \equiv t_2$, 2-step algebraic identities verified against `views3` + near-boundary negative probes), and a bounded set of positive/negative boundary examples. When a primary path $\pi_0$ hits novel single or compositional blocks $B$, constrained rewrite search over $\mathcal{G}$ + counterfactual `cf`-tagged internal verification (`committed_has_no_cf`, [§8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527)) synthesizes valid fallbacks $C \land \neg B$ on demand at $O(|C| + |\mathcal{G}|)$ storage without unsafe external trials. Mandatory zero-stub baselines: `repetition_only_rigid_macro`, `naive_unverified_substitution`, and `lookup_table_variant_cache`.
- **Complementary Learning Systems, bounded continual learning, parameter isolation vs. explicit relational memory (Gate 2 Deliberate Memorization & Bounded Growth).**
  - **[abstract]** Kumaran, Hassabis & McClelland (2016), "What learning systems do intelligent agents need? Complementary learning systems theory updated" (*Trends in Cognitive Sciences* 20(7):512–534; [doi:10.1016/j.tics.2016.05.004](https://doi.org/10.1016/j.tics.2016.05.004)); Parisi et al. (2019), "Continual Lifelong Learning with Neural Networks: A Review" (*Neural Networks* 113:54–71; [arXiv:1802.07569](https://arxiv.org/abs/1802.07569), [doi:10.1016/j.neunet.2019.01.012](https://doi.org/10.1016/j.neunet.2019.01.012)); Kirkpatrick et al. (2017), "Overcoming catastrophic forgetting in neural networks" (EWC; *PNAS* 114(13):3521–3526; [doi:10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114)); Mallya & Lazebnik (2018), "PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning" (*CVPR 2018*; [doi:10.1109/CVPR.2018.00810](https://doi.org/10.1109/CVPR.2018.00810)); Rusu et al. (2016), "Progressive Neural Networks" ([arXiv:1606.04671](https://arxiv.org/abs/1606.04671); query `"Overcoming catastrophic forgetting in neural networks" Kirkpatrick 2017 EWC AND "PackNet" Mallya Lazebnik 2018 AND "Progressive Neural Networks" Rusu 2016 doi arxiv`); Hu et al. (2022), "LoRA: Low-Rank Adaptation of Large Language Models" (*ICLR 2022*; [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)); Meng et al. (2023), "Mass-Editing Memory in a Transformer" (MEMIT; *ICLR 2023*; [arXiv:2210.07229](https://arxiv.org/abs/2210.07229); query `"LoRA: Low-Rank Adaptation" Hu 2022 ICLR AND "Mass-Editing Memory in a Transformer" Meng 2023 MEMIT AND "Chunking in Soar" Laird Rosenbloom Newell 1986 doi arxiv`).
  - *Shown:* Weight-regularization continual learning (EWC) mitigates but does not eliminate interference across long sequential streams and provides zero source-level selective retraction; progressive/adapter expansion (Progressive Nets, per-task LoRA) grows with tasks and locks personal knowledge tightly to one base model's weight geometry; direct weight editing (MEMIT) cannot cleanly separate provenance tiers or retract one discredited source without side-effects; raw episodic buffers grow $\Theta(T)$ with stream length.
  - *Differs & program use **[read, derived, hypothesis]**:* Phase D separates **transient working memory** (evicted after each session, `0 B` persistent growth on noise) from a **bounded, provenance-tagged, core-agnostic Gate 2 Relational Store** (built directly on Phase C's `ProvenanceBeliefLedger` + Tier `3 > 2 > 1 > 0` firewall + `BoundedBOCPDTracker` + `SourceDependenceTracker`). Persistent bytes scale strictly as $O(|\text{skills}| + |\text{Gate 2 facts}| + |\text{sources}|)$, independent of transient stream length $T$, while supporting `0%` forgetting of explicit user-taught facts, `0` indirect injection breaches, and `100%` exact selective belief revision upon source discreditation. Mandatory zero-stub baselines: `weight_finetune_no_gate2`, `unprotected_sliding_cache`, `no_provenance_flat_store`, `coarse_wipe_all_touched`, and `unbounded_raw_experience_log`.
- **Knowledge compilation, declarative source-of-truth vs. rebuildable compiled caches, and cross-core upgrade portability (`Core v1 → Core v2`).**
  - **[abstract]** Darwiche & Marquis (2002), "A Knowledge Compilation Map" (*JAIR* 17:229–264; [doi:10.1613/jair.989](https://doi.org/10.1613/jair.989); query `"A knowledge compilation map" Darwiche Marquis 2002 JAIR AND "What learning systems do intelligent agents need" Kumaran Hassabis McClelland 2016 Trends Cognitive Sciences doi`).
  - *Shown:* Knowledge compilation formalizes separating a compact **declarative knowledge base (source theory)** from **compiled tractable representations (target binaries)** optimized for fast queries under a specific inference engine; changing the inference engine recompiles the same declarative source without losing logical content.
  - *Differs & program use **[derived, hypothesis]**:* Directly instantiates [direction §2.7](personal-small-intelligence-direction.md#27-upgradable-intelligence-core-without-losing-personal-knowledge) and [§8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527) (`belief-set diffs`): personal state is serialized as `PortablePersonalState` (canonical JSON/bytes containing zero neural tensors: Gate 2 relational facts + compact `top_k` provenance grounds + `UserPreferencePosterior` + `BoundedBOCPDTracker`/`SourceDependenceTracker` trust profiles + Gate 1 declarative skill specs $(C, \mathcal{G}, \text{boundary\_examples})$). Upgrading from **`Core v1` (`OnlineViews3Core`, `d = 48, K = 3, h = 12`)** to an incompatible **`Core v2` (`OnlineViews3Core`, `d = 64, K = 4, h = 16`, distinct seed)** mounts Gate 2 + trust profiles with `0%` loss (audited by explicit `belief_set_diff(v1, v2)`), recompiles native `Core v2` Gate 1 fast paths & verifiers in a small fraction of cold-start interaction cost, and uses **habit suspension auditing** (§2.5) to shed a suboptimal `Core v1` workaround quirk rather than blindly copying it! Mandatory zero-stub baselines: `cold_start_core_v2_no_transfer`, `frozen_core_v1_no_upgrade`, `blind_trace_replay_transfer`, and `weight_only_no_portable_gate2`.
- **Contribution note:** Nothing in Phase D claims a novel macro-pruning rule, E-graph algorithm, or continual-learning regularizer. The contribution is unifying (1) utility-gated Gate 1 skill compilation with Minton anti-blowup, (2) variation-aware generative skill specs $(C, \mathcal{G}, \text{boundary\_examples})$ with `cf`-tagged internal verification, (3) provenance-protected Gate 2 deliberate memorization with bounded $O(\text{skills} + \text{facts} + \text{sources})$ personal growth & user divergence, and (4) genuinely incompatible neural `Core v1 (d = 48) → Core v2 (d = 64)` zero-loss portability, native recompilation, quirk shedding, and belief-set diff auditing on top of the frozen `views3` + `phase_b/c_core.py` substrate.

---

### Phase E: Continuous/Hybrid Relations, Functional Entities, Event-Driven Contact & Unknown-Physics Manipulation (2026-11-30)

Search date: `2026-11-30` (six targeted primary-source searches covering all five checkpoints in [continuous, hybrid, and functional entities §6](continuous-hybrid-and-functional-entities-notes.md#6-primary-source-literature-checkpoints-before-any-phase-e-contract)). All external citations below are tagged **[abstract]** (abstract/proceedings/DOI verification scope) and separated from local measurements (**[read]**) and architectural deductions (**[derived, hypothesis]**).

- **Planar pushing mechanics, ellipsoidal limit surface, preimage backchaining & sequential funnels (Rungs `E2–E3`).**
  - **[abstract]** Lozano-Pérez, Mason & Taylor (1984), "Automatic synthesis of fine-motion strategies for robots" (*IJRR* 3(1):3–24; [doi:10.1177/027836498400300101](https://doi.org/10.1177/027836498400300101)); Mason (1986), "Mechanics and planning of manipulator pushing operations" (*IJRR* 5(3):53–71; [doi:10.1177/027836498600500305](https://doi.org/10.1177/027836498600500305)); Erdmann & Mason (1988), "An exploration of sensorless manipulation" (*IEEE J. Robotics and Automation* 4(4):369–379; [doi:10.1109/56.800](https://doi.org/10.1109/56.800)); Goyal, Ruina & Papadopoulos (1991), "Planar sliding with dry friction, Part 1: Limit surface and moment function" (*Wear* 143(2):307–330; [doi:10.1016/0043-1648(91)90104-3](https://doi.org/10.1016/0043-1648(91)90104-3)); Lynch, Maekawa & Tanie (1992), "Manipulation and active sensing by pushing using tactile feedback" (*IROS 1992*; [doi:10.1109/IROS.1992.587370](https://doi.org/10.1109/IROS.1992.587370)); Burridge, Rizzi & Koditschek (1999), "Sequential composition of dynamically dexterous robot behaviors" (*IJRR* 18(6):534–555; [doi:10.1177/027836499901800603](https://doi.org/10.1177/027836499901800603)); Tedrake, Manchester, Tobenkin & Roberts (2010), "LQR-Trees: Feedback Motion Planning via Sums-of-Squares Verification" (*IJRR* 29(8):1038–1052; [doi:10.1177/0278364910369849](https://doi.org/10.1177/0278364910369849)); Hogan, Grau & Rodriguez (2020), "Reactive planar manipulation with convex hybrid MPC" (*IJRR* 39(7):755–773; [arXiv:1710.05724](https://arxiv.org/abs/1710.05724), [doi:10.1177/0278364920913938](https://doi.org/10.1177/0278364920913938); queries `"Mechanics and planning of manipulator pushing operations" Mason 1986 IJRR AND "Automatic synthesis of fine-motion strategies for robots" Lozano-Perez Mason Taylor 1984 AND "Sequential composition of dynamically dexterous robot behaviors" Burridge Rizzi Koditschek 1999 doi`; `"Reactive planar manipulation with convex hybrid MPC" Hogan Rodriguez 2020 IJRR AND "An exploration of sensorless manipulation" Erdmann Mason 1988 AND "LQR-Trees" Tedrake 2010 IJRR doi arxiv`; `"Planar sliding with dry friction" Goyal Ruina Papadopoulos 1991 Wear AND "Manipulation and active sensing by pushing using tactile feedback" Lynch Maekawa Tanie 1992 IROS`).
  - *Shown:* Under quasi-static dry friction, planar pushing motion obeys the convex limit-surface wrench-to-twist law (Goyal et al. 1991; Mason 1986), where sticking vs. left/right sliding modes form a finite hybrid mode structure (Hogan & Rodriguez 2020). Compliant contact against mechanical stops/fences acts as a passive uncertainty-collapsing funnel (`sensorless manipulation`, Erdmann & Mason 1988; preimage backchaining, Lozano-Pérez et al. 1984; sequential funnel composition, Burridge et al. 1999; LQR-Trees, Tedrake et al. 2010), and brief exploratory pushes identify unknown center-of-mass / pressure-distribution parameters online (Lynch et al. 1992).
  - *Differs & program use **[derived, hypothesis]**:* Phase E uses an exact deterministic analytic 2D ellipsoidal limit-surface pushing engine (no external C-physics nondeterminism) so `E2` tests idempotent mechanical stop/jig entities ($Op(\text{jig})^2 = Op(\text{jig})$) as physical `snaps` and `E3` tests 1–2 tap active sys-id of hidden $(\mathbf{c}_{\text{CoM}}, c_{\text{ls}}^2, \mu_c)$ alongside hybrid contact-mode `IDA*-TT` planning and contact-face habit suspension.
- **Hybrid automata, Zeno regularization, and integrated Task and Motion Planning (TAMP) (Rungs `E2–E3`).**
  - **[abstract]** Henzinger (1996), "The Theory of Hybrid Automata" (*LICS 1996*; [doi:10.1109/LICS.1996.561342](https://doi.org/10.1109/LICS.1996.561342)); Toussaint (2015), "Logic-Geometric Programming: An Optimization-Based Approach to Combined Task and Motion Planning" (*IJCAI 2015*, pp. 1930–1936; [IJCAI PDF](https://www.ijcai.org/Proceedings/2015/Papers/273.pdf)); Garrett et al. (2021), "Integrated Task and Motion Planning" (*Annual Review of Control, Robotics, and Autonomous Systems* 4:265–293; [arXiv:2010.01083](https://arxiv.org/abs/2010.01083), [doi:10.1146/annurev-control-091420-084139](https://doi.org/10.1146/annurev-control-091420-084139); query `"The theory of hybrid automata" Henzinger 1996 LICS AND "Integrated task and motion planning" Garrett 2021 Annual Review AND "Logic-Geometric Programming" Toussaint 2015 IJCAI doi arxiv`).
  - *Shown:* Hybrid automata formalize mixed discrete-mode / continuous-flow dynamics with guard transitions $\phi_{m \to m'}(\theta) = 0$ and expose **Zeno/chattering execution** near sliding guards unless regularized by hysteresis or sliding-mode quotienting. TAMP and Logic-Geometric Programming show that discrete symbolic mode skeletons fail downward refinement unless geometric feasibility/preimages are checked jointly with mode transitions.
  - *Differs & program use **[read, derived, hypothesis]**:* Directly avoids the fixed-$\delta t$ horizon blowup predicted by [Track 1b](memory-interface-v6-track1b-contract.md) and off-manifold rollout drift seen in [set stability v1](set-stability-v1-results.md) **[read]**: Phase E plans over $L \le 6$ event-driven mode transitions with explicit hysteresis chatter absorption (`chatter_sliding` macro-mode), `cf`-tagged geometric feasibility verification, and mandatory zero-stub baselines `fixed_dt_unconstrained_mlp`, `naive_event_no_hysteresis`, and `mode_blind_smooth_ode`.
- **Temporal relation algebras, Simple Temporal Networks, Pose-Graph Loop Closure & Semi-Markov Options (Rungs `E1–E2`).**
  - **[abstract]** Allen (1983), "Maintaining knowledge about temporal intervals" (*CACM* 26(11):832–843; [doi:10.1145/182.358434](https://doi.org/10.1145/182.358434)); Dechter, Meiri & Pearl (1991), "Temporal constraint networks" (*Artificial Intelligence* 49(1–3):61–95; [doi:10.1016/0004-3702(91)90006-6](https://doi.org/10.1016/0004-3702(91)90006-6)); Sutton, Precup & Singh (1999), "Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning" (*Artificial Intelligence* 112(1–2):181–211; [doi:10.1016/S0004-3702(99)00052-1](https://doi.org/10.1016/S0004-3702(99)00052-1)); Grisetti, Kümmerle, Stachniss & Burgard (2010), "A tutorial on graph-based SLAM" (*IEEE Intelligent Transportation Systems Magazine* 2(4):31–43; [doi:10.1109/MITS.2010.939925](https://doi.org/10.1109/MITS.2010.939925); queries `"Maintaining knowledge about temporal intervals" Allen 1983 CACM AND "Temporal constraint networks" Dechter Meiri Pearl 1991 AIJ AND "Between MDPs and semi-MDPs" Sutton Precup Singh 1999 AIJ doi`; `"A tutorial on graph-based SLAM" Grisetti Kummerle Stachniss Burgard 2010 IEEE ITS doi`).
  - *Shown:* Simple Temporal Networks (STNs) solve metric difference constraints $t_j - t_i \in [l_{ij}, u_{ij}]$ exactly in $O(m^3)$ via all-pairs shortest-path contraction (negative cycles iff globally inconsistent), without discretizing time into grids. Graph-based SLAM solves $\text{SE}(2)$ cycle-consistency ($g_{AB} \circ g_{BC} \circ g_{CA} = \text{id}$) via Lie-algebra Gauss–Newton relaxation, reducing open-loop chain drift and detecting corrupted loop-closure measurements. Semi-Markov Options decouple discrete decision steps from variable continuous duration $\Delta t$.
  - *Differs & program use **[derived, hypothesis]**:* Instantiates the continuous working-memory slate (`E1c`) replacing discrete entity `snap` with STN interval contraction + $\text{SE}(2)$ Gauss–Newton loop closure on $m = 16$ active entities, benchmarked against `uncontracted_open_loop_chain` and `grid_discrete_ac3_time`.
- **Group-equivariant / Lie-group operators, conditioned implicit SDFs, hypernetwork-curried entity operators & visuomotor BC reference (Rungs `E1–E3`).**
  - **[abstract]** Cohen & Welling (2016), "Group Equivariant Convolutional Networks" (*ICML 2016*; [arXiv:1602.07576](https://arxiv.org/abs/1602.07576)); Ha, Dai & Le (2017), "HyperNetworks" (*ICLR 2017*; [arXiv:1609.09106](https://arxiv.org/abs/1609.09106)); Park, Florence, Straub, Newcombe & Lovegrove (2019), "DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation" (*CVPR 2019*; [arXiv:1901.05103](https://arxiv.org/abs/1901.05103), [doi:10.1109/CVPR.2019.00025](https://doi.org/10.1109/CVPR.2019.00025)); Chi, Feng, Du, Xu, Cousineau, Burchfiel, Tedrake & Song (2023/2024), "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion" (*RSS 2023* / *IJRR 2024*; [arXiv:2303.04137](https://arxiv.org/abs/2303.04137), [doi:10.1177/02783649241273668](https://doi.org/10.1177/02783649241273668); query `"Group equivariant convolutional networks" Cohen Welling 2016 ICML AND "DeepSDF" Park Florence Straub Newcombe Lovegrove 2019 CVPR AND "Diffusion Policy" Chi 2023 RSS IJRR AND "HyperNetworks" Ha Dai Le 2017 ICLR doi arxiv`).
  - *Shown:* Group-equivariant operators bake symmetry transformations directly into algebraic composition; DeepSDF represents continuous 2D/3D shapes via compact conditioned implicit signed-distance functions rather than $\Theta(\epsilon^{-D})$ grids; HyperNetworks generate linear operators from compact $O(d)$ entity embeddings over shared parameter banks; Diffusion Policy popularizes planar Push-T as a multimodal non-prehensile benchmark while relying on behavioral cloning over fixed physics, fixed absolute/workspace distributions, and fixed pusher geometry.
  - *Differs & program use **[read, derived, hypothesis]**:* Directly tests (i) $O(d)$ block-diagonal Lie-$\text{SE}(2)$ operators with exact converse $G(-\theta)$ and non-abelian composition vs. `additive_se2_baseline`, `grid_discretized_se2`, and `unstructured_mlp_se2` (`E1a`); (ii) $K$-branch piecewise-linear implicit shapes $f_a(q)$ with per-probe epistemic uncertainty $\sigma_a(q)$ driving active probe queries vs. `grid_occupancy_baseline`, `single_convex_hull_baseline`, and `random_probe_implicit_shape` (`E1b`); (iii) curried applicability-gated entity operators $Op(a, u) = \sum_h \alpha_h(E_a, u) B_h$ ($O(d)$ per entity, honoring the `dual_route_truth` slot-separation guardrail and Theorem B1 safeguard) vs. `untyped_flattened_slot_baseline`, `open_loop_no_jig_snap`, and `per_entity_dense_matrix_baseline` (`E2c`); and (iv) `< 50 KB` hybrid relational Push-T vs. real PyTorch behavioral-cloning policies (`bc_mlp_trajectory_policy` AND an $\text{SE}(2)$-equivariant `bc_relative_frame_mlp` baseline) plus three strict ablations (`hybrid_no_sysid_ablation`, `hybrid_no_habit_suspension_ablation`, `hybrid_no_tool_op_adaptation_ablation`) across all four generalization axes (`E3`).
- **Contribution note:** Nothing in Phase E claims a novel Lie-group theorem, STN algorithm, limit-surface derivation, or TAMP solver. The contribution is unifying continuous Lie-$\text{SE}(2)$ relations, $K$-branch implicit shapes with per-probe $\sigma_a(q)$, STN/loop-closure working-memory contraction, event-driven hybrid modes with Zeno hysteresis, separated $(\phi_m, \Sigma_\psi)$ active sys-id, applicability-gated curried entity operators $Op(a, u)$ with idempotent jig `snaps`, and `< 50 KB` unknown-physics relational Push-T (with habit suspension and tool swapping) inside one compact, deterministic, CPU-native hybrid relational core—completing the `A–E` synthetic mechanistic specification ladder before real-world `Phase F`.

---

### Phase F: Developmental Real-World ("Child World") Grounding & Unified Core v0 (2026-11-30)

Search date: `2026-11-30` (eleven targeted primary-source searches covering all items in [personal small intelligence direction §6.8](personal-small-intelligence-direction.md#6-literature-review-checkpoints-before-freezing-new-contracts) plus open-world positive-unlabeled learning, defeasible taxonomic inheritance, and collective/reversible entity resolution). All external citations below are tagged **[abstract]** (abstract/proceedings/DOI verification scope) and separated from local measurements (**[read]**) and architectural deductions (**[derived, hypothesis]**).

- **Basic-level categories, conceptual bootstrapping, taxonomic induction & natural-kind/artifact structure.**
  - **[abstract]** Rosch, Mervis, Gray, Johnson & Boyes-Braem (1976), "Basic objects in natural categories" (*Cognitive Psychology* 8(3):382–439; [doi:10.1016/0010-0285(76)90013-X](https://doi.org/10.1016/0010-0285(76)90013-X)); Carey (2009), *The Origin of Concepts* (Oxford University Press; query `Rosch 1976 basic objects natural categories Carey 2009 Origin of Concepts bootstrapping primary citation`); Gelman & Markman (1986), "Categories and induction in young children" (*Cognition* 23(3):183–209; [doi:10.1016/0010-0277(86)90034-X](https://doi.org/10.1016/0010-0277(86)90034-X)); Markman (1989), *Categorization and Naming in Children: Problems of Induction* (MIT Press); Keil (1989), *Concepts, Kinds, and Cognitive Development* (MIT Press; queries `Gelman Markman 1986 categories induction children Keil 1989 Concepts Kinds Cognitive Development taxonomic thematic` and `doi "Basic objects in natural categories" Rosch 1976 AND "Categories and induction in young children" Gelman Markman 1986 AND "Word learning as Bayesian inference" Xu Tenenbaum 2007 AND "Semantic feature production norms for a large set of living and nonliving things" McRae 2005`).
  - *Shown:* Human concrete concepts organize around basic-level categories maximizing cue validity and shared perceptual/motor structure (Rosch et al. 1976); preschoolers already project non-obvious properties along **taxonomic kinds** (`is_a`) even when category membership conflicts with surface visual similarity (Gelman & Markman 1986, e.g., shark vs. dolphin); natural kinds vs. artifacts obey distinct functional/internal-property patterns (Keil 1989); and children bootstrap genuinely new conceptual structures out of partial relational placeholders (Carey 2009).
  - *Differs & program use **[read, derived, hypothesis]**:* Directly explains why synthetic `A–E` fixed-catalog feature encoders (`E = f(z)`) and 1-literal feature-bit splits (`A4`) fail developmental concepts: entities arrive either perceptually (sensory norms `z` before names) or purely verbally (`"a dax is a bird"`, zero sensory vector `z`), and novel-individual property projection must follow explicit relational/taxonomic `is_a` hops rather than raw surface-vector similarity (fixing the `0.00–0.03` `sometimes -> U` failure in [taught truth v1](taught-truth-v1-results.md#L36-L48) **[read]**).
- **Bayesian word learning, mutual exclusivity, empirical human multimodal property norms & developmental corpora.**
  - **[abstract]** Markman & Wachtel (1988), "Children's use of mutual exclusivity to constrain the meanings of words" (*Cognitive Psychology* 20(2):121–157); Xu & Tenenbaum (2007), "Word learning as Bayesian inference" (*Psychological Review* 114(2):245–272; [doi:10.1037/0033-295X.114.2.245](https://doi.org/10.1037/0033-295X.114.2.245); query `Xu Tenenbaum 2007 word learning Bayesian inference Psychological Review Markman Wachtel 1988 mutual exclusivity`); McRae, Cree, Seidenberg & McNorgan (2005), "Semantic feature production norms for a large set of living and nonliving things" (*Behavior Research Methods* 37(4):547–559; [doi:10.3758/bf03192726](https://doi.org/10.3758/bf03192726)); Devereux, Tyler, Geertzen & Randall (2014), "The Centre for Speech, Language and the Brain (CSLB) concept property norms" (*Behavior Research Methods* 46(4):1119–1127; [doi:10.3758/s13428-013-0420-4](https://doi.org/10.3758/s13428-013-0420-4); queries `McRae 2005 semantic feature production norms Devereux 2014 CSLB concept property norms Behavior Research Methods dataset download`, `"norms.dat" OR "CSLB" "Devereux" github raw csv OR tsv concept property norms download`, `"norms.dat" "cslb" OR "CONCS_FEATS" OR "mcrae" site:github.com`, and `"CSLB" "norms.dat" OR "feature_matrix.dat" cambridge apollo OR osf.io`); Frank, Braginsky, Yurovsky & Marchman (2017), "Wordbank: An open repository for developmental vocabulary data" (*Journal of Child Language* 44(3):677–694; [doi:10.1017/S0305000916000209](https://doi.org/10.1017/S0305000916000209)); MacWhinney (2000), *The CHILDES Project: Tools for Analyzing Talk* (3rd ed., Lawrence Erlbaum; query `Frank Braginsky Yurovsky Marchman 2017 Wordbank MacWhinney 2000 CHILDES primary citations`).
  - *Shown:* Children infer word extensions from 1–3 examples via taxonomic priors and the Bayesian size principle (Xu & Tenenbaum 2007), use mutual exclusivity as a soft defeasible bias when mapping novel labels (Markman & Wachtel 1988), and acquire correlated visual/tactile/auditory/functional features over ~500–650 concrete concepts (McRae et al. 2005; Devereux et al. 2014 CSLB) along structured developmental age-of-acquisition curricula (Frank et al. 2017 Wordbank; MacWhinney 2000 CHILDES).
  - *Differs & program use **[derived, hypothesis]**:* Real human property norms are **sparse, multi-valued, non-bijective, and heavily correlated** across modalities—directly breaking the closed-world `avail[a, s]` row assumption in `phase_a_core.py:210-240`, exposing non-uniform popular lures (*whale → fish*, *bat → bird*), and demanding decoupled dynamic entity/relation growth (`E ∈ R^{N_cur × d}`, Track 3 Frobenius-L2 sensory adapters for perceptual entries, A3 anchor-outward docking for purely verbal entries, dynamic relation row appends, and restored basis capacity `H = 32–64`).
- **Open-World Assumption (OWA) & Positive-Unlabeled (PU) relational learning (Tweak 1).**
  - **[abstract]** Elkan & Noto (2008), "Learning classifiers from only positive and unlabeled data" (*KDD 2008*, pp. 213–220; [doi:10.1145/1401890.1401920](https://doi.org/10.1145/1401890.1401920)); Kiryo, Niu, du Plessis & Sugiyama (2017), "Positive-Unlabeled Learning with Non-Negative Risk Estimator" (*NeurIPS 2017*; [doi:10.48550/arXiv.1703.00593](https://doi.org/10.48550/arXiv.1703.00593)); Bekker & Davis (2020), "Learning from positive and unlabeled data: a survey" (*Machine Learning* 109:719–760; [doi:10.1007/s10994-020-05877-5](https://doi.org/10.1007/s10994-020-05877-5); queries `Elkan Noto 2008 positive unlabeled learning Kiryo 2017 nnPU Bekker Davis 2020 PU survey open world knowledge graph negative sampling` and `doi "Learning classifiers from only positive and unlabeled data" Elkan Noto 2008 AND "Positive-Unlabeled Learning with Non-Negative Risk Estimator" Kiryo 2017 AND "Learning from positive and unlabeled data: a survey" Bekker Davis 2020 AND "A logic for default reasoning" Reiter 1980`).
  - *Shown:* Treating unlabeled pairs as confirmed negatives (Closed-World Assumption, CWA) severely corrupts recall on open-world knowledge bases by actively training true-but-unmentioned facts to `0.0` (violating epistemic policy `P2: absence-as-refutation` in [direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29)). Open-world / PU learning separates confirmed positives (`pos_pairs`) and reliable/explicit negatives (`explicit_neg_pairs`: direct refutations, failed probes, functional `deg = 1` mutual exclusions, and out-of-type pairs) from unobserved in-type pairs (`U`), avoiding false-negative poisoning while preventing trivial all-positive collapse.
  - *Differs & program use **[read, derived]**:* `OnlineViews3Core` in `phase_a_core.py:210-240` currently uses row-dense `avail[a, s]` masks in `balanced_bce`, which silently turns `"dog has_part tail"` into `"dog has_part ears = False"`. Unified Core v0 replaces `avail[a, s]` with explicit **open-world pair masks `(pos_pairs, explicit_neg_pairs)`** plus emergent operator-response out-of-type negatives (from [types from geometry v1](set-types-geometry-v1-results.md) **[read]**), leaving unobserved in-type pairs strictly `UNKNOWN (U)`. Mandatory cheaper baseline: **`closed_world_row_bce_core`**.
- **Defeasible non-monotonic taxonomic inheritance & specificity override (Tweak 3).**
  - **[abstract]** Reiter (1980), "A logic for default reasoning" (*Artificial Intelligence* 13(1–2):81–132; [doi:10.1016/0004-3702(80)90014-4](https://doi.org/10.1016/0004-3702(80)90014-4)); Touretzky (1986), *The Mathematics of Inheritance Systems* (Morgan Kaufmann); Horty (1994), "Some Direct Theories of Nonmonotonic Inheritance" (*Handbook of Logic in AI and Logic Programming* 3:111–187; query `Touretzky 1986 Mathematics of Inheritance Systems Horty 1994 defeasible inheritance specificity Reiter 1980 default logic`).
  - *Shown:* Default inheritance in real taxonomies is non-monotonic and governed by **specificity** (Touretzky 1986; Horty 1994): more specific sub-kinds (`penguin ⊂ bird`) override super-kind defaults (`bird → flies`) without deleting or corrupting the parent default, while equally specific conflicting inheritance paths (Nixon diamond) or polymorphic/variable kind properties (`sometimes`) require **skeptical abstention (`U`)** rather than arbitrary guessing.
  - *Differs & program use **[read, derived, hypothesis]**:* Upgrades Phase A `A4`'s 1-literal catalog-bit `HabitManager` into **Defeasible Taxonomic Inheritance** over `is_a*` closures (computed by Track 1c Horn saturation), storing kind defaults with explicit modality (`ALWAYS`, `USUALLY`, `SOMETIMES`, `NEVER`), specificity-ordered sub-kind exception overrides (`penguin ⊂ bird`), skeptical `DISPUTED/U` resolution on Nixon diamonds, and explicit `SOMETIMES -> U` escalation to EVOI ask/probe—solving the 2-step `individual → kind → default` failure of [taught truth v1](taught-truth-v1-results.md#L36-L48) **[read]** without re-importing retired truth-as-entity `pred` heads. Mandatory cheaper baseline: **`flat_feature_pivot_only`** and **`naive_nearest_neighbor_inheritance`**.
- **Correlated-error multi-annotator truth discovery & popular-lure bias vs. copying (Tweak 4).**
  - **[abstract]** Whitehill, Ruvolo, Wu, Bergsma & Movellan (2009), "Whose Vote Should Count More: Optimal Integration of Labels from Labelers of Unknown Expertise" (*NeurIPS 2009*, GLAD, pp. 2035–2043); Pochampally, Das Sarma, Dong, Meliou & Srivastava (2014), "Fusing Data with Correlations" (*SIGMOD 2014*, pp. 433–444; [doi:10.1145/2588555.2593764](https://doi.org/10.1145/2588555.2593764); query `Whitehill Ruvolo Wu Bergsma Movellan 2009 GLAD Pochampally 2014 f-measures correlated sources truth discovery primary citations`).
  - *Shown:* Real human informants exhibit **item difficulty and shared misconceptions / prototype lures** (e.g., two genuinely independent people both calling a whale a fish or a bat a bird). Uniform $1/(V-1)$ error models (Dong et al. 2009 basic formula) vastly overestimate the copying Bayes factor on high-lure items and falsely collapse independent people into Sybil clones; separating item-level lure/prototype probability $q_{\text{lure}}(v \mid x)$ from idiosyncratic rare-error agreement distinguishes genuine copying from shared human misconceptions (Pochampally et al. 2014; Whitehill et al. 2009).
  - *Differs & program use **[derived, hypothesis]**:* Replaces uniform $1/(V-1)$ in `SourceDependenceTracker` with a **lure-aware / prototype-similarity background error distribution** $p_{\text{bg}}(v \mid x, r)$ estimated online from perceptual/prototype similarity and empirical wrong-value frequency: agreement on a high-lure prototype error yields near-zero copying LLR, whereas agreement on rare/idiosyncratic wrong values still triggers strong Sybil discounting! Simultaneously replaces external `domain_id` integers in `BoundedBOCPDTracker` with **learned emergent operator-response type / relation-family buckets** (`resp-shared-parsimony`), and builds **EVOI candidate slates `(H, belief, utilities)` internally** from model candidate margins + `E2b` hazard gates rather than harness-supplied tensors. Mandatory cheaper baselines: **`uniform_dong_no_lure_baseline`**, **`global_trust_no_type_buckets`**.
- **Collective & reversible entity resolution / provenance-tracked equivalence (`eq`, Past Component #3).**
  - **[abstract]** Bhattacharya & Getoor (2007), "Collective entity resolution in relational data" (*ACM TKDD* 1(1):Art. 5; [doi:10.1145/1217299.1217304](https://doi.org/10.1145/1217299.1217304)); Getoor & Machanavajjhala (2012), "Entity resolution: Theory, practice & open challenges" (*PVLDB* 5(12):2018–2019; [doi:10.14778/2367502.2367564](https://doi.org/10.14778/2367502.2367564); query `Bhattacharya Getoor 2007 collective entity resolution Getoor Machanavajjhala 2012 entity resolution primary citation`).
  - *Shown:* Real-world entities arrive under multiple surface handles (visual object, child synonym `"bunny"`, adult term `"rabbit"`, or homonymous collisions like `"bat"` [animal] vs. `"bat"` [baseball]) without pre-deduplicated integer IDs; collective entity resolution merges handles using both perceptual/attribute similarity and shared relational neighborhoods, and requires **non-destructive / reversible splitting** when downstream functional or taxonomic contradictions expose a false merge.
  - *Differs & program use **[read, derived, hypothesis]**:* Restores [equality relations v2](equality-relations-v2.md) + Track 1b quotienting as a **provenance-tracked, reversible equivalence layer (`eq`)** over raw entity handles: raw per-handle assertions remain attributed to their original handle (never destructively overwritten upon merge), while query/CSP/Horn reasoning operates over the live quotient $V / \sim_{\text{eq}}$. When a source is retracted (`C3`) or a functional/taxonomic contradiction hits (e.g., `bat_1 is_a mammal` vs. `bat_2 is_a sports_tool`), the false `eq` edge retracts cleanly in $O(1)$ and restores each handle's separate belief/property profile with `0` cross-contamination! Mandatory cheaper baseline: **`irreversible_alias_merge`**.
- **Contribution note:** Nothing in Unified Core v0 / Phase F claims a novel PU risk estimator, defeasible inheritance logic, entity-resolution algorithm, or truth-discovery model. The contribution is resolving the five concrete real-world failure modes exposed across `phase_a_core.py–phase_e_core.py` (open-world pair training, dynamic entity/relation slots with `H = 32–64`, defeasible taxonomic inheritance, de-scaffolded BOCPD/Dong/EVOI, and unified discrete+continuous entity handles) while restoring four proven earlier repository components (Track 1c `mac_selective`/`hard_then_soft_bp`/Horn saturation, emergent operator-response typing, reversible provenance-tracked `eq` quotients, and fact-level meta-relation rules) into a single `< 5 MB` CPU-native core evaluated under strict zero-harness-crutch developmental grounding.

- **Phase F Tier A external real-world datasets (added 2026-11-30, 6 additional searches):**
  - **[abstract]** Welinder, Branson, Belongie & Perona (2010), "The Multidimensional Wisdom of Crowds" (*NeurIPS 2010*, BlueBirds dataset: 39 real MTurk human annotators labeling 108 real bird images with correlated human misconceptions; official repo `github.com/welinder/cubam`); Snow, O'Connor, Jurafsky & Ng (2008), "Cheap and Fast – But is it Good? Evaluating Non-Expert Annotations for Natural Language Tasks" (*EMNLP 2008*; [doi:10.3115/1613715.1613751](https://doi.org/10.3115/1613715.1613751); query `doi "The Multidimensional Wisdom of Crowds" Welinder Branson Belongie Perona 2010 AND "Cheap and Fast" Snow O'Connor Jurafsky Ng 2008 AND "PHYRE" Bakhtin 2019`); Kuperman, Stadthagen-Gonzalez & Brysbaert (2012), "Age-of-acquisition ratings for 30,000 English words" (*Behavior Research Methods* 44(4):978–990; [doi:10.3758/s13428-012-0210-4](https://doi.org/10.3758/s13428-012-0210-4); query `doi "Age-of-acquisition ratings for 30,000 English words" Kuperman 2012 AND "AoA_51715_words" OR "Kuperman" csv site:github.com`); Allen, Smith & Tenenbaum (2020), "Rapid trial-and-error learning with simulation supports flexible tool use and physical reasoning" (*PNAS* 117(47):29302–29310, Virtual Tools; [doi:10.1073/pnas.1912341117](https://doi.org/10.1073/pnas.1912341117); official repo `github.com/k-r-allen/tool-games`); Bakhtin, van der Maaten, Johnson, Gustafson & Girshick (2019), "PHYRE: A New Benchmark for Physical Reasoning" ([doi:10.48550/arXiv.1908.05656](https://doi.org/10.48550/arXiv.1908.05656); query `"Allen" 2020 "Rapid trial-and-error learning with simulation supports flexible tool use" "Virtual Tools" github OR doi`).
  - *Shown & program use **[derived, hypothesis]**:* Enables Phase F.3 / F.4 (`seeds 671+`) to evaluate (i) **true modality-partitioned CSLB/McRae cross-sense docking** (vision-only input predicting held-out tactile/material norms), (ii) **real raw human crowd annotators** (`BlueBirds`, testing `BoundedBOCPDTracker` + `LureAwareSourceDependenceTracker` + Belnap `B4` directly on real human annotator matrices vs. majority vote & Dawid–Skene, without simulated informants!), (iii) **real empirical Age-of-Acquisition longitudinal developmental streams** (Kuperman et al. 2012 AoA ordering real CSLB/McRae concepts from early childhood `~2–4 yr` through `~10+ yr` in one continuous multi-session stream with Gate 1 skill compilation, Gate 2 consolidation, and mid-stream `Core v1 → Core v2` upgrade), and (iv) **real external 2D physics puzzle geometries** from Allen et al. (2020) `Virtual Tools` JSON levels coupled to Unified Core v0's `entity_id` handles + `KBranchShape` + `E2b` active trial-and-error simulation!

---

### Phase F.5: Tier A Architectural Closure — Replay-Free Core Upgrade (`F7a`), Coupled 64 B SDF → Rotational Rigid-Body Virtual Tools (`F7b`), and Zero-LLM One-Way Lexical Skin on Real CHILDES (`F7c`) (2026-11-30)

Search date: `2026-11-30` (six targeted searches covering replay-free continual distillation / model upgrades, Erin Catto sequential-impulse 2D rigid-body torque physics + Macklin SDF collision, CHILDES caregiver generics & contrastive recasts, and bidirectional Controlled Natural Language round-tripping). External citations below are tagged **[abstract]** (abstract/proceedings/search-summary scope), local inspections **[read]**, and architectural deductions **[derived, hypothesis]**.

- **Replay-free / exemplar-free continual learning & incompatible model upgrade (`F7a`).**
  - **[abstract]** Hinton, Vinyals & Dean (2015), "Distilling the Knowledge in a Neural Network" ([arXiv:1503.02531](https://arxiv.org/abs/1503.02531)); Li & Hoiem (2017), "Learning without Forgetting" (LwF, *IEEE TPAMI* 40(12):2935–2947; [arXiv:1606.09282](https://arxiv.org/abs/1606.09282)); Lenc & Vedaldi (2015), "Understanding image representations by measuring their equivariance and equivalence" (*CVPR 2015*, representation stitching; [arXiv:1411.5908](https://arxiv.org/abs/1411.5908); query `"continual learning" "replay-free" model upgrade OR "knowledge distillation" OR "representation stitching" OR "model surgery" relational`).
  - *Shown:* Exemplar-free continual learning transfers prior knowledge without keeping raw training buffers by distilling soft/symbolic teacher predictions (LwF / KD), while incompatible architectural upgrades (`d = 48, K = 3 → d = 64, K = 4`) cannot copy weight matrices directly and require either representation stitching or core-agnostic declarative distillation.
  - *Differs & program use **[read, derived, hypothesis]**:* Code audit of `experiments/phase_f4_contract.py:590-616` (`[read]`) exposed that `F6b` re-ingested raw `cslb_z[c]`, `s1_tr + s2_tr`, and `s1_neg + s2_neg` into `Core v2` and passed `gate1_specs=[], enable_habit_audit=False`. `F7a` closes this crutch strictly: after Stage 2 consolidation on `Core v1`, raw Stage 1–2 episodic buffers (`s1_tr`, `s2_tr`, `s1_neg`, `s2_neg`, `core_v1.store`, `core_v1._sensory_registry`, and Stage 1–2 `cslb_z` arrays) are **deleted before export**; `Core v1` exports ONLY a tensor-free `<= 16 KB` `PortablePersonalState` containing Gate 2 ledger + trust + **non-empty Gate 1 `DeclarativeSkillSpec`s** (with a `Core v1` 3-step workaround quirk) + **compact teacher-distilled symbolic concept/type anchor summaries** (`top-k` high-margin predicted relations & emergent type clusters). `Core v2 (d = 64, K = 4, H = 32)` reconstructs Stage 1–2 entities purely relationally (`z = None`) from `PortablePersonalState`, recompiles all Gate 1 skills with `enable_habit_audit=True` (shedding `Core v1`'s workaround quirk), learns Stage 3 (`50` school-age concepts), and is compared directly against `cold_upgrade_no_anchor_export`. Known failure mode: over-sparse anchor distillation can lose low-margin co-true properties; bounded by exporting top-margin positive anchors + emergent type-cluster negative summaries within the strict `16 KB` cap.
- **2D sequential-impulse rotational rigid-body physics & signed-distance contact (`F7b`).**
  - **[abstract]** Catto (2006), "Fast and Simple Physics using Sequential Impulses" (*GDC 2006*; Box2D reference implementation); Catto (2014), "Modeling and Solving Constraints" (*GDC 2014*; query `"Catto" OR "Erin Catto" sequential impulse 2D rigid body physics contact solver torque restitution`); Macklin, Erleben, Müller, Chentanez, Jeschke & Corse (2020), "Local Optimization for Robust Signed Distance Field Collision" (*Proc. ACM Comput. Graph. Interact. Tech.* 3(1), May 2020; query `"Local Optimization for Robust Signed Distance Field Collision" Macklin 2020 OR SDF rigid body collision contact torque`).
  - *Shown:* Erin Catto's Sequential Impulse (Projected Gauss–Seidel) solver handles 2D rigid-body contact with full rotational coupling ($r_A \times n$, $r_B \times n$, effective mass $m_{\text{eff}} = (\mathbf{J}\mathbf{M}^{-1}\mathbf{J}^T)^{-1}$, restitution bias, Coulomb friction clamping, and positional stabilization) cleanly across multi-body stacks, levers, and compound polygons. Macklin et al. (2020) show that evaluating accurate closest contact points and normals $\nabla\phi$ on implicit SDFs yields physically faithful torques $\tau = (r - x_{\text{com}}) \times j$ without mesh discretization blowup.
  - *Differs & program use **[read, derived, hypothesis]**:* Code audit of `experiments/phase_f4_contract.py:108-411` (`[read]`) showed `_VirtualToolsSim` was purely translational (AABB single-hit impulse, ignoring torque/rotation/dynamic levers like `Catapult`, `SeeSaw`, `Table_A`, `Unbox`) and decoupled from `KBranchImplicitShapeModel`. `F7b` implements a pure-NumPy deterministic (`bit_exact = True`) 2D Sequential-Impulse Rotational Rigid-Body engine (`RigidBody2DSim`) supporting dynamic circles, dynamic polygons & compound levers, static polygon/container obstacles, AND `64 B` `KBranchShape` rotated-box-union tools. Part 1 (`KBranchImplicitShapeModel`, `64 B`, `24` active SDF probes) feeds its learned `KBranchShape` directly into Part 2's internal `cf` counterfactual planner (zero access to ground-truth JSON tool vertices!), then executes in the exact multi-polygon ground-truth rigid-body environment—directly measuring the perception-to-physics gap against `oracle_exact_poly_cf`, `convex_hull_k1_cf`, `random_tool_placement`, and `single_tool_fixed_habit`. Known failure mode: coarse `K = 2` SDF approximation of thin/concave hooks can shift contact lever arms and CoM slightly, degrading tight-clearance torque shots; we explicitly measure and report the `64 B` vs. exact-polygon solve gap.
- **CHILDES caregiver generics, contrastive recasts & bidirectional Controlled Natural Language lexical skin (`F7c`).**
  - **[abstract]** Gelman (2004), "Learning words for kinds: Generic noun phrases in acquisition" (*Weaving a Lexicon*, MIT Press; see also Gelman et al. CHILDES studies); Saxton (1997/2000), "The contrast theory of negative input" (*Journal of Child Language* 24(1):139–161; negative evidence via immediate contrastive recasts); Chouinard & Clark (2003), "Adult reformulations of child errors as negative evidence" (*Journal of Child Language* 30(3):637–669; query `CHILDES caregiver recasts generic statements "Gelman" "Saxton" "Clark" "MacWhinney" language acquisition`); Ranta (2004/2011), *Grammatical Framework: Programming with Multilingual Grammars* (CSLI; bidirectional abstract/concrete syntax trees); Fuchs, Kaljurand & Kuhn (2008), "Attempto Controlled English for Knowledge Representation" (*Reasoning Web 2008*, bidirectional CNL-to-DRS mapping; query `"Controlled Natural Language" bidirectional parser generator round-trip "read(write" OR "Attempto" OR "Grammatical Framework" Ranta`); Shah (2026), *CHILDES Eng-UK Conversational Pairs* (curated naturalistic parent-child turns from CHILDES Eng-UK, MacWhinney 2000, CC-BY-NC-4.0; `huggingface.co/datasets/nshah-fbcs/childes-engUK-conversational-pairs`).
  - *Shown:* Naturalistic CHILDES caregiver speech systematically supplies co-attended naming, kind-level generic statements (`"windows are made out of glass"`, `"elephants have ears"`, `"pigs don't swim"` — Gelman), and immediate contrastive recasts (`"that a plum"` → `"no that's an apple darling"`, `"that the apple"` → `"no that's a lemon"` — Saxton; Chouinard & Clark). Bidirectional abstract/concrete CNL grammars (Grammatical Framework, Attempto ACE) demonstrate lossless round-tripping (`read(write(f)) == f`) between structured semantic frames and surface strings without pretrained statistical language weights.
  - *Differs & program use **[derived, hypothesis]**:* Directly instantiates [direction §8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527) and the 4-channel anti-smuggling boundary (`docs/phase-f-real-world-integration-direction.md:97-113`): implements a tiny, zero-pretrained-weight, deletable `OneWayLexicalSkin` over **real CHILDES Eng-UK caregiver-child pairs** (`data/phase_f/childes-enguk/{validation,test}.jsonl`, `27,701` real pairs, pinned commit + SHA-256) covering naming, generic defaults, caregiver contrastive recasts, and self-built child EVOI questions. Verifies (i) `100%` exact `read(write(f)) == f` round-trip fidelity across all frame types, (ii) `100%` **skin-deletion / nonce-symbol invariance** (swapping English words for random opaque symbols yields `0.0` change in internal beliefs, taxonomy, `eq` quotients, or EVOI choices), (iii) genuine learning from real CHILDES naming/generic/recast turns vs. `no_recast_overgeneralize` and `flat_overwrite_parent` baselines, and (iv) Tier-0 untrusted peer spoof rejection. Known failure mode: deterministic finite-state patterns have lower coverage on elliptical or ungrammatical child speech than an LLM parser — intentionally accepted under Rule #0 because the skin is strictly a thin deletable boundary, not a world-knowledge encoder.
- **Frozen non-linguistic raw sight & hearing integration (`F-Senses`, Stage 2 real perceptual grounding).**
  - **[abstract]** Oquab et al. (2023), "DINOv2: Learning Robust Visual Features without Supervision" (*TMLR 2024*, Apache-2.0 ViT-S/14 self-supervised visual encoder with zero text/CLIP supervision; [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)); Piczak (2015), "ESC: Dataset for Environmental Sound Classification" (*ACM MM '15*, ESC-50: 2,000 real 5-second environmental, animal, vehicle, and material-impact WAV recordings; [doi:10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390); query `"ESC: Dataset for Environmental Sound Classification" Piczak 2015 ACM MM doi AND "DINOv2: Learning Robust Visual Features without Supervision" Oquab 2023 arxiv`); Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images* (CIFAR-10 natural RGB photographs across 10 everyday animal/vehicle categories; **[familiar]**); Davis & Mermelstein (1980), "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences" (*IEEE TASSP* 28(4):357–366, analytic Mel-frequency spectral filterbanks; **[familiar]**).
  - **[read]** Local repository diagnosis in [sense integration plan](sense-integration-plan.md#L110-L165) (`src/senses.py`, `KeptMemory`, `dinov2-s`): `src/senses.py` already verified Apache-2.0 `dinov2-s` (`22.1 M` frozen params, `0.020 s/input` on GTX 1650, `1,536 B/key`) and `0/5,400` read drift in `KeptMemory` when centres open, **but** integration stalled because (i) wiring `senses.py` into the now-retired `sparse48` core triggered a 3× image-projection collapse during relearning (`collections → taps` dropped from `0.94` to `0.49–0.66`), and (ii) senses other than sight (`hearing` / audio) were never tested in `Joint`.
  - *Differs & program use **[derived, hypothesis]**:* Stage 1 (`656–690`) grounded only pre-averaged adult property-norm tables (CSLB/McRae), not raw multi-instance RGB photographs or raw audio waveforms. Stage 2 (`F-Senses`, seeds `691–695`) registers a second zero-text-supervision raw modality (`mel-spec-128`, analytic 32-band log-mel + peak/delta modulation DSP over real ESC-50 `.wav` files, `0` learned params, `clear` licence) inside `src/senses.py` alongside `dinov2-s` (`384-d` over real CIFAR-10 RGB photographs), combines them in `src.senses.Joint(('dinov2-s', 'mel-spec-128'))` + `KeptMemory` (with exact missing-modality `0`-masking), and connects them to `UnifiedCoreV0` (`SensoryFrobeniusAdapter` + open-world `DynamicViews3Core`, `< 5 MB` plastic core, peripheral costs reported separately per [computation reporting](computation-reporting.md)). Explicitly tests (1) multi-instance / multi-view instance-to-kind stability across variable real photographs and WAV clips, (2) zero-shot cross-sense prediction from unseen raw photographs → sound/material/tactile affordances and unseen raw WAVs → visual-kind/material/tactile affordances (including held-out unseen concepts!), (3) **zero relearning collapse** across a 3-block sequential sensory curriculum + relearning surge (closing `docs/sense-integration-plan.md:141-158`), and (4) enforcement of the **no-raw-image retention rule** (`docs/sense-integration-plan.md:98-103`) across replay-free `Core v1 → Core v2` upgrades (`F8a`). Mandatory zero-crutch baselines: `closed_world_row_bce_core`, `shuffled_raw_sense_mc_null`, `unimodal_blind_ablation`, and `raw_pixels_no_dinov2` / `naive_unfrozen_relearning_ablation`.

---

### Step L1: Peripheral `ReadingSense v1` & Faithful Compositional `LanguageRealizer v1` (2026-12-01)

Search date: `2026-12-01` (eight targeted primary-source searches covering all items in [language sense & generation plan §4](language-sense-and-generation-plan.md#4-mandatory-controls-anti-smuggling-audits--computation-accounting) plus candidate checkpoint licence/architecture audits). External citations below are tagged **[abstract]** (abstract/proceedings/DOI/repository-metadata scope), local code & checkpoint inspections **[read]**, and architectural deductions **[derived, hypothesis]**.

- **Universal Dependencies, Deep Biaffine & Transition-Based Syntactic Dependency Parsing (`ReadingSense v1`).**
  - **[abstract]** Nivre et al. (2016), "Universal Dependencies v1: A Multilingual Treebank Collection" (*LREC 2016*, pp. 1659–1666; [ACL Anthology L16-1262](https://aclanthology.org/L16-1262/)); Nivre et al. (2020), "Universal Dependencies v2: An Evergrowing Multilingual Treebank Collection" (*LREC 2020*, pp. 4034–4043; [ACL Anthology 2020.lrec-1.497](https://aclanthology.org/2020.lrec-1.497/), [arXiv:2004.10643](https://arxiv.org/abs/2004.10643); query `"Universal Dependencies v1" Nivre 2016 LREC AND "Universal Dependencies v2" Nivre 2020 LREC doi aclanthology`); Dozat & Manning (2017), "Deep Biaffine Attention for Neural Dependency Parsing" (*ICLR 2017*; [arXiv:1611.01734](https://arxiv.org/abs/1611.01734)); Qi, Zhang, Zhang, Bolton & Manning (2020), "Stanza: A Python Natural Language Processing Toolkit for Many Human Languages" (*ACL 2020 System Demonstrations*; [doi:10.18653/v1/2020.acl-demos.14](https://doi.org/10.18653/v1/2020.acl-demos.14), [arXiv:2003.07082](https://arxiv.org/abs/2003.07082); query `"Deep Biaffine Attention for Neural Dependency Parsing" Dozat Manning 2017 ICLR AND "Stanza: A Python Natural Language Processing Toolkit" Qi 2020 ACL doi arxiv`); Choi & Palmer (2012), *Guidelines for the CLEAR Style Constituent to Dependency Conversion* (CU Boulder Tech Report; ClearNLP dependency standard used by spaCy English pipelines; query `"DART: Open-Domain Structured Data Record to Text Generation" Nan 2021 NAACL doi aclanthology AND "ClearNLP" Choi Palmer 2012 dependency parsing`).
  - **Candidate peripheral checkpoint & Rule #0 audit (`[abstract, read]`):**
    - *Stanford Stanza `en_ewt_nocharlm`* (`stanfordnlp/stanza-en`, Hugging Face, Apache-2.0 code/weights trained on CC-BY-SA-4.0 UD-EWT + NLM SPECIALIST lexicon): `models/depparse/ewt_nocharlm.pt` (`106–159 MB`) + `models/pos/ewt_nocharlm.pt` (`22.9 MB`) + `models/pretrain/` (static FastText/Word2Vec Wikipedia vectors) — heavier on CPU (`~15–30 ms/sent`) and introduces Wikipedia static word vectors (Rule #0 risk).
    - *SuPar `biaffine-dep-en`* (`yzhangcs/parser`, MIT code): trained on LDC Penn Treebank with GloVe static vectors and lacks POS/lemmatizer.
    - *Explosion spaCy `en_core_web_sm-3.8.0`* (`github.com/explosion/spacy-models`, wheel SHA-256 `1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85`, **MIT** `clear` licence; **[read]** local checkpoint audit): with `ner` explicitly disabled (`exclude=["ner"]`), active frozen peripheral is strictly **`1,650,300` params** (`9.08 MB` on disk, manifest SHA-256 `174331f9...`), **`vocab.vectors.shape == (0, 0)` (ZERO static word embeddings, ZERO Wikipedia/GloVe/FastText vectors, ZERO transformer/MLM pretraining)**, running purely via `HashEmbed` CNN (`norm`, `prefix`, `suffix`, `shape`) + tagger + transition-based dependency parser + rule lemmatizer at **`~0.63 ms/sent` on 1 CPU thread (`bit_exact = True`)**.
  - *Shown & program use **[derived, hypothesis]**:* Wraps `en_core_web_sm-3.8.0` (`ner` disabled) as `spacy-en-sm-syntax` inside `src/senses.py` (`experiments/ud_reading_frozen.py`) emitting core-agnostic `ParseSlate`s (`mentions`, `frames`, `discourse_edges`, `parse_uncertainty` from neural `tagger.model` softmax margins + structural PP-attachment alternatives + multi-candidate pronoun lists). Stores **zero** parser hidden vectors in `UnifiedCoreV0` (guaranteeing `0.0` backward-compatibility drift on future `v1 → v2` swaps). Known failure modes: (i) OOV nonce words can trigger occasional POS/attachment mis-parses (e.g. `have` as `aux` before OOV plural `-s`, or `Does a dax swim?` attaching `dax` as `compound/amod` of `swim`) — handled deterministically in the syntactic projector and surfaced via low `min_tag_margin`; (ii) transition parser scores are not calibrated global tree probabilities (so uncertainty combines genuine tagger softmax margins with structural ambiguity detection); (iii) noisy spoken fragments and syntax-to-event-role divergences (`buy` vs. `sell`, nominalizations) remain `v2` frontiers.
- **PropBank & Abstract Meaning Representation (AMR) Semantic Parsing (`v2` Reference Ceiling).**
  - **[abstract]** Palmer, Gildea & Kingsbury (2005), "The Proposition Bank: An Annotated Corpus of Semantic Roles" (*Computational Linguistics* 31(1):71–106; [doi:10.1162/0891201053630264](https://doi.org/10.1162/0891201053630264), [ACL Anthology J05-1004](https://aclanthology.org/J05-1004/)); Banarescu et al. (2013), "Abstract Meaning Representation for Sembanking" (*LAW VII / ACL 2013*; [ACL Anthology W13-2322](https://aclanthology.org/W13-2322/); query `"The Proposition Bank: An Annotated Corpus of Semantic Roles" Palmer Gildea Kingsbury 2005 AND "Abstract Meaning Representation for Sembanking" Banarescu 2013 doi aclanthology`).
  - *Shown & program use **[derived]**:* PropBank unifies predicate-argument roles (`ARG0`/`ARG1`) across active/passive diathesis alternations, while AMR abstracts away from syntax to canonical semantic graphs (handling nominalizations and light verbs). Most neural AMR/SRL parsers rely on `~500 MB` RoBERTa/BART backbones (carrying MLM factual priors that conflict with Rule #0 on single-thread CPU); therefore deferred to `v2` only behind a strict nonce audit, while `ReadingSense v1`'s deterministic projector recovers active/passive/copular/prepositional/possessive argument roles cleanly from frozen syntactic trees.
- **Deterministic Compositional Realization & Structured Data-to-Text Faithfulness (`LanguageRealizer v1` & future `v2`).**
  - **[abstract]** Gatt & Reiter (2009), "SimpleNLG: A Realisation Engine for Practical Applications" (*ENLG 2009*, pp. 90–93; [ACL Anthology W09-0613](https://aclanthology.org/W09-0613/)); Ranta (2004), "Grammatical Framework: A Type-Theoretical Grammar Formalism" (*J. Functional Programming* 14(2):145–189; [doi:10.1017/S0956796803004738](https://doi.org/10.1017/S0956796803004738)); Gardent, Shimorina, Narayan & Perez-Beltrachini (2017), "Creating Training Corpora for NLG Micro-Planners" (*ACL 2017*, WebNLG, pp. 179–188; [doi:10.18653/v1/P17-1017](https://doi.org/10.18653/v1/P17-1017), [ACL Anthology P17-1017](https://aclanthology.org/P17-1017/); query `"SimpleNLG: A Realisation Engine for Practical Applications" Gatt Reiter 2009 ENLG AND "Grammatical Framework" Ranta 2004 JFP AND "Creating Training Corpora for NLG Micro-Planners" Gardent 2017 WebNLG doi aclanthology`); Nan, Radev, Zhang et al. (2021), "DART: Open-Domain Structured Data Record to Text Generation" (*NAACL 2021*; [doi:10.18653/v1/2021.naacl-main.37](https://doi.org/10.18653/v1/2021.naacl-main.37), [ACL Anthology 2021.naacl-main.37](https://aclanthology.org/2021.naacl-main.37/)).
  - *Shown:* SimpleNLG and Grammatical Framework show that deterministic morphological inflection, agreement, clause aggregation, pronominalization, and contrastive coordination can be realized from structured semantic frames with zero neural parameters and zero hallucination; WebNLG and DART establish that neural data-to-text generators achieve higher surface fluency at the risk of hallucinating or omitting triples/negations unless gated by semantic faithfulness checks.
  - *Differs & program use **[derived, hypothesis]**:* `LanguageRealizerV1` (`experiments/language_realizer.py`, `< 50 KB`, `0` neural params, `bit_exact = True`) implements Stage 1 deterministic compositional realization (morphology, Oxford-comma aggregation, contrastive `"X, but Y"`, pronominal anaphora `"it"`/`"they"`, and targeted EVOI polar/choice questions) strictly as a deletable output interface over `UnifiedCoreV0`, audited end-to-end by the **reafferent faithfulness gate** `Bridge(ReadingSense(Realizer.write(F))) == F` (which also serves as the hard rejection gate if a future Stage 2 neural realizer is ever added). Mandatory controls/baselines: `f8c_regex_skin_baseline` (`47` regex turns), `preparsed_symbolic_upper_bound`, `nonce_word_invariance_arm`, `no_recast_overgeneralize`, `flat_overwrite_parent`, and `no_eq_diminutive_ablation` (verifying that child diminutives `doggie`/`kitty` resolve via `UnifiedCoreV0.quotient` rather than a static skin synonym table).
- **Contribution note:** Nothing in Step L1 claims a novel parser architecture or NLG formalism. The contribution is replacing `F8c`'s 7-regex/static-dict lexical skin with a licence-audited, Rule-#0-compliant (`0` word vectors, `ner` disabled), replaceable frozen peripheral `ReadingSense v1` emitting `ParseSlate`s plus a `< 50 KB` compositional `LanguageRealizerV1` verified via closed-loop `ReadingSense(write(F)) == F` on both real `CHILDES Eng-UK` (`27,701` turns) and unseen nonce words, while moving diminutive alias resolution out of static dicts into `UnifiedCoreV0`'s reversible `eq` quotient.

---

### Step G.1: Multi-Hop Narrative & Spatial Reading — `CLUTRR` & `StepGame` Without Hardcoded Rules (2026-12-01)

Search date: `2026-12-01` (four targeted primary-source searches covering CLUTRR, neuro-symbolic theorem proving on CLUTRR, StepGame, and the AAAI 2024 StepGame template-error audit). External citations below are tagged **[abstract]** (abstract/proceedings/DOI/repo scope), local dataset inspections **[read]**, and architectural deductions **[derived, hypothesis]**.

- **Compositional multi-hop kinship induction (`CLUTRR`, `gen_train23_test2to10`).**
  - **[abstract]** Sinha, Sodhani, Dong, Pineau & Hamilton (2019), "CLUTRR: A Diagnostic Benchmark for Inductive Reasoning from Text" (*EMNLP-IJCNLP 2019*, pp. 4506–4515; [doi:10.18653/v1/D19-1458](https://doi.org/10.18653/v1/D19-1458), [ACL Anthology D19-1458](https://aclanthology.org/D19-1458/), [arXiv:1908.06177](https://arxiv.org/abs/1908.06177); official repo `facebookresearch/clutrr`, dataset `CLUTRR/v1` CC-BY-NC-4.0; query `"CLUTRR: A Diagnostic Benchmark for Inductive Reasoning from Text" Sinha 2019 EMNLP doi aclanthology github huggingface`); Minervini, Riedel, Stenetorp, Grefenstette & Rocktäschel (2020), "Learning Reasoning Strategies in End-to-End Differentiable Proving" (*ICML 2020*, Conditional Theorem Provers; [arXiv:2006.09570](https://arxiv.org/abs/2006.09570)); Gontier, Sinha, Reddy & Pal (2020), "Measuring Systematic Generalization in Neural Proof Generation with Transformers" (*NeurIPS 2020*; [arXiv:2009.14786](https://arxiv.org/abs/2009.14786); query `"Conditional Theorem Provers" Minervini 2020 ICML CLUTRR AND "Measuring Systematic Generalization in Neural Proof Generation" Gontier 2020 NeurIPS CLUTRR doi arxiv`).
  - *Shown:* End-to-end neural text encoders (BiLSTMs, BERT, GPT/Transformers) fit $k = 2, 3$ kinship stories but collapse sharply on out-of-distribution chain lengths $k = 4 \dots 10$ (systematic length generalization failure), whereas explicitly separating entity/relation extraction from recursive relational rule induction (ILP / CTP / symbolic backward chaining) preserves high accuracy through $k = 10$.
  - *Differs & program use **[read, derived, hypothesis]**:* Local inspection of official `CLUTRR/v1` `gen_train23_test2to10` (`9,074` train `k = 2, 3`; `1,146` test `k = 2 \dots 10`, `18` target relations, `14` edge relations) shows `10,220 / 10,220` gold `story_edges` contain a directed forward path from `query_edge[0]` to `query_edge[1]` and `62/62` $k = 2$ training pairs are strictly unambiguous. Rather than hardcoding any kinship table (`mother ∘ brother = uncle`), `UnifiedCoreV0` induces binary Horn composition rules $(r_1, r_2) \to r_3$ iteratively from $k = 2, 3$ opaque integer IDs (`117` induced Horn rules = `< 2 KB`) and runs associative CYK-style Horn reduction zero-shot on $k = 4 \dots 10$. On raw text (with `[Name]` brackets stripped), `ReadingSense v1` extracts general syntactic features & dependency paths between character mentions (zero kinship-word hardcoding) and learns directional edge/inverse extraction strictly from `train`, compared directly against `Graph-CLUTRR` symbolic upper bound, bijective `nonce_relation_invariance`, and `path_memorize_no_recursion`.
- **Multi-hop spatial reasoning & benchmark template rectification (`StepGame`, `correct_clean` & `correct_noise`).**
  - **[abstract]** Shi, Zhang & Lipani (2022), "StepGame: A New Benchmark for Robust Multi-Hop Spatial Reasoning in Texts" (*AAAI 2022*, 36(10); [doi:10.1609/aaai.v36i10.21383](https://doi.org/10.1609/aaai.v36i10.21383), [arXiv:2204.08292](https://arxiv.org/abs/2204.08292); official repo `ZhengxiangShi/StepGame`; query `"StepGame: A New Benchmark for Robust Multi-Hop Spatial Reasoning in Texts" Shi Zhang Lipani 2022 AAAI doi github`); Li, Hogg & Cohn (2024), "Advancing Spatial Reasoning in Large Language Models: An In-Depth Evaluation and Enhancement Using the StepGame Benchmark" (*AAAI 2024*; [doi:10.5518/1468](https://doi.org/10.5518/1468); official repo `Fangjun-Li/SpatialLM-StepGame`; query `"StepGame" "Li" "Hogg" "Cohn" 2024 AAAI "Advancing Spatial Reasoning" noisy templates clean dataset github`).
  - *Shown:* Shi et al. (2022) demonstrated severe multi-hop degradation ($k = 1 \to 10$) and distractor-noise collapse in neural language models on `StepGame`. Crucially, Li, Hogg & Cohn (2024) audited the original 2022 `StepGame` release and uncovered **buggy text templates** (inverted directions/offsets in the generator) that artificially capped even exact solvers; they published the rectified `correct_clean` and `correct_noise` splits (`qa1–qa10`) and showed that decoupling text-to-relation mapping from formal spatial reasoning (ASP with hardcoded 2D coordinates) solves the rectified benchmark near-flawlessly.
  - *Differs & program use **[derived, hypothesis]**:* Unlike Li et al.'s hardcoded ASP coordinate table (`above = (0, 1)`, `left = (-1, 0)`) and hardcoded template regexes, Step G.1 uses **zero hardcoded spatial phrases and zero hardcoded 2D coordinates**: (1) a tiny plastic linear relation reader (`< 100 KB`) trained strictly on `qa1_train` entity-delexicalized `ParseSlate` features learns to map arbitrary spatial phrasing (`"10 o'clock"`, `"south west"`, `"on top of"`, `"parallel"`) to opaque relation IDs `{0..8}`; and (2) `UnifiedCoreV0` induces `72 B` (`9 × 2` floats) continuous 2D displacement generators $\mathbf{v}_r \in \mathbb{R}^2$ strictly from `qa1_train + qa2_train` opaque compositions, then runs `E1c` 2D pose-graph solving zero-shot across `qa1..qa10` on both `correct_clean` and `correct_noise` (naturally ignoring irrelevant distractor branches). Mandatory controls: `nonce_spatial_relation_invariance`, `discrete_memorize_no_2d_geometry` (collapses on $k \ge 3$), and `majority_relation_baseline`. Known failure mode: compounding single-hop reading errors across $k = 10$ hops ($p^{10}$) if the learned `qa1` reader drops below `~98%` accuracy, making the raw-text vs. symbolic/oracle comparison essential.
- **Contribution note:** Nothing in Step G.1 claims a novel Horn-clause or pose-graph algorithm. The contribution is demonstrating **zero-hardcoded-rule** systematic length generalization ($k = 2, 3 \to 10$ on `CLUTRR`; $k = 1, 2 \to 10$ on rectified `StepGame` clean & noise) directly from raw English text through our frozen `ReadingSense v1` + `< 5 MB` `UnifiedCoreV0`, audited by strict bijective nonce-relation randomization proving neither kinship tables nor 2D coordinates were hardcoded or smuggled.

---

### Step G.2: Language-Guided Interactive Agency & Latent-Chemistry Tool Discovery — `BabyAI` & `Alchemy` (2026-12-01)

Search date: `2026-12-01` (four targeted primary-source searches covering BabyAI, Farama-Foundation Minigrid licence, DeepMind Alchemy `dm_alchemy` NeurIPS 2021, and classical planning/options/STN/EVOI counterparts). External citations below are tagged **[abstract]** (abstract/proceedings/DOI/repo metadata scope), local inspections **[read]**, and architectural deductions **[derived, hypothesis]**.

- **Language-guided grounded interactive gridworld (`BabyAI` / `Minigrid`, Apache-2.0).**
  - **[abstract]** Chevalier-Boisvert, Bahdanau, Lahlou, Willems, Saharia, Nguyen & Bengio (2019), "BabyAI: A Platform to Study the Sample Efficiency of Grounded Language Learning" (*ICLR 2019*; [arXiv:1810.08272](https://arxiv.org/abs/1810.08272)); Farama-Foundation `Minigrid` (`github.com/Farama-Foundation/Minigrid`, **Apache-2.0** `clear` licence, housing the official 19-level BabyAI curriculum including `GoToObj`, `GoToRedBall`, `GoToLocal`, `PickupLoc`, `Open`, `Unlock`, `PutNextLocal`, `GoToSeq`, `SynthSeq`, and `BossLevel`).
  - *Shown:* End-to-end deep RL and imitation learning (behavioral cloning) require $10^5$–$10^7$ episodes/demonstrations to master compositional BabyAI instructions (`"open the red door after you pick up the blue key"`, `"put the grey box next to the green key"`) because dense CNN/RNN policies struggle to bind noun-phrase modifiers (`color ∧ kind`), enforce temporal subgoal order (`after`/`before`/`then`), and transfer sub-skills across room layouts without catastrophic interference.
  - *Established classical counterparts & program use **[familiar, derived, hypothesis]**:* Corresponds to structured syntactic instruction grounding + Simple Temporal Networks (`STN`, Dechter, Meiri & Pearl 1991 **[familiar]**), `IDA*`/shortest-path heuristic search (`IDA*-TT` / `PB.pks_ida_star_plan`), Value of Information clarifying queries (`EVOI`, Howard 1966 **[familiar]**, `PC.EVOIController` + `LanguageRealizerV1` `EVOI_CHOICE`), and macro-option compilation (`Options`, Sutton, Precup & Singh 1999 **[familiar]**, `PD.Gate1SkillCompiler`). Rather than writing regex instruction parsers or hardcoded color/object word tables, `ReadingSense v1` (`spacy-en-sm-syntax`) extracts `ParseSlate` noun-phrase modifier graphs (`amod`/`compound`), verb-argument frames, and `advcl`/`mark` (`after`/`before`/`then`) discourse edges into `PE.STNLoopClosureSlate` (`STN` ordering) + a learned zero-hardcoded-rule lexical grounder (trained strictly on low-complexity single-clause observations and audited via bijective nonce-vocabulary randomization!), executing multi-room/multi-object plans via `IDA*-TT` with `Gate 1` skill compilation (`nav_to`, `unlock_door`, `pickup_obj`, `put_next`) and `C1` EVOI clarifying questions when an instruction is genuinely ambiguous across multiple matching objects (`"open the red object"` when both a red box and red door are present). Mandatory controls: `AST-BabyAI` pre-parsed symbolic upper bound (official BabyAI `instrs` AST directly into planner), bijective nonce-lexicon randomization, `greedy_1step_no_planner`, `no_stn_unordered_ablation`, `no_evoi_random_guess_ablation`, and `no_gate1_macro_ablation`. Known failure mode: partial observability (`7×7` egocentric view) requires frontier exploration when target objects or keys lie behind closed/locked doors in unvisited rooms, so the planner must maintain an explicit visited/frontier map inside working memory.
- **Latent-chemistry active experimentation & meta-RL tool discovery (`Alchemy` / `dm_alchemy`, Apache-2.0).**
  - **[abstract]** Wang, King, Porcel, Kurth-Nelson, Zhu, Deck, Choy, Cassin, Reynolds, Song, Buttimore, Reichert, Rabinowitz, Matthey, Hassabis, Lerchner & Botvinick (2021), "Alchemy: A benchmark and analysis toolkit for meta-reinforcement learning agents" (*NeurIPS 2021 Datasets and Benchmarks Track*; [arXiv:2102.02926](https://arxiv.org/abs/2102.02926); official repo `google-deepmind/dm_alchemy`, **Apache-2.0** `clear` licence, including the exact symbolic latent-chemistry generator & Bayes-optimal reference analysis).
  - *Shown:* Every Alchemy episode resamples a hidden causal chemistry graph over a 3D stone-feature cube ($\{-1, +1\}^3$, 8 latent stone states with unobserved partial-order bottleneck edges and latent stone-value mapping) plus 6 potion colors mapped to latent axis-directed transitions ($\pm x, \pm y, \pm z$). Wang et al. (2021) demonstrated that strong deep meta-RL agents (VMPO, IMPALA) earn non-trivial reward yet **fail to perform genuine online causal structure discovery or Bayes-optimal experimentation**, leaving large gaps relative to an ideal observer.
  - *Established counterparts & program use **[familiar, derived, hypothesis]**:* Corresponds to active experimental design / hypothesis elimination (`A1/B1` `ActiveProber` / `ToolDiscoveryProber`), expected value of information (`C1` `EVOIController`), exact shortest-path planning over the inferred chemistry graph (`IDA*-TT`), and within-episode macro-skill compilation (`D1/D2` `Gate1SkillCompiler` caching discovered high-value multi-potion recipes for subsequent trials in the same episode!). Because every episode randomizes the potion-to-axis permutation, bottleneck graph edges, and latent stone coordinate rotation, **hardcoding chemistry rules is mathematically impossible**: the agent must maintain a version space over candidate latent causal graphs inside `< 5 MB` plastic core, select maximally informative potion probes via `C1` EVOI, update the causal belief state strictly from observed stone feature transitions, and plan optimal potion sequences to maximize cauldron reward across trials. Mandatory controls: `oracle_known_chemistry_upper_bound` (knows true episode chemistry upfront), `random_potion_baseline`, `greedy_1step_no_planning_baseline`, and `no_evoi_passive_probe_baseline`. Known failure mode: over-probing consumes scarce potions that could have transformed high-value stones on trial 1, creating a classic explore-exploit tradeoff governed by EVOI over remaining trials.
- **Contribution note:** Nothing in Step G.2 claims a new search, STN, or Bayesian experimental-design algorithm. The contribution is connecting our frozen `ReadingSense v1` + `LanguageRealizerV1` + `< 5 MB` `UnifiedCoreV0` (`IDA*-TT` + `STN` + `C1` EVOI + `A1/B1` active probing + `D1/D2` Gate 1 skills) end-to-end onto two official external interactive benchmarks (`BabyAI` and `Alchemy`) with zero hardcoded instruction regexes or chemistry tables, directly measuring raw-text vs. AST/oracle gaps, nonce-word invariance, EVOI ambiguity resolution, and active causal discovery efficiency.










## Phase K.1: precision-consolidated anchors, operator alignment, locus overrides and incremental planning (2026-12-04)

Search date `2026-12-04`. Primary PDFs were fetched from arXiv / the authors' site and their text extracted locally
(`pdftotext`); tags below say what was actually opened. Moore & Atkeson (1993) (Springer login wall) and Korf (1990)
(publisher 403) could **not** be opened; they stay **[familiar]**.

- **EWC multi-task penalties: Huszár (2018) vs. the program's anchor rule.**
  - **[read: Eqs. 8–11, "Contrasting with EWC penalties"]** Huszár, "On Quadratic Penalties in Elastic Weight Consolidation"
    ([arXiv:1712.03847](https://arxiv.org/abs/1712.03847)). Shown: recursive diagonal Laplace keeps **one** penalty with
    accumulated precision `sum_t lambda_t F_t + lambda_prior`, anchored at the **latest** optimum `theta*_S` (Eq. 11);
    keeping one penalty per task (Kirkpatrick et al. 2017) "double-counts" earlier data and biases toward early tasks.
  - **[read: §4, Eqs. 6–9]** Schwarz et al., "Progress & Compress" ([arXiv:1805.06370](https://arxiv.org/abs/1805.06370)).
    Shown: Eq. 6 is the per-task sum of penalties; "completing the square" makes its cost constant; Eq. 7 is Huszár's
    re-centred form; online EWC is `||theta - theta*_{i-1}||^2_{gamma F*_{i-1}}` with `F*_i = gamma F*_{i-1} + F_i` (Eqs. 8–9),
    Fisher normalised per task. They note re-centring means "older tasks will be remembered less well".
  - *Program implication **[derived]**:* the Phase K program's anchor rule
    `theta* <- (F_tot theta* + F_scope theta)/(F_tot + F_scope)`, `F_tot <- F_tot + F_scope` is exactly the completed square
    of the **sum of per-scope penalties** (Schwarz Eq. 6, i.e. original multi-penalty EWC in constant memory), **not**
    Huszár's recursion, which the program cites for it. `src/phase_k_core/` implements the program's rule as written and
    records the corrected attribution; Huszár's form (accumulated precision, anchor = latest parameters) and online EWC
    are the named alternatives. The empirical Fisher used here (squared minibatch gradients) is itself a known weak
    curvature proxy (Kunstner, Hennig & Balles 2019, [arXiv:1905.12558](https://arxiv.org/abs/1905.12558) **[familiar]**).
- **Graph matching for operator alignment.**
  - **[read: Alg. 1, Eqs. 3–11, §"Cubic scaling"]** Vogelstein et al., "Fast Approximate Quadratic Programming for Large
    (Brain) Graph Matching" ([arXiv:1112.5507](https://arxiv.org/abs/1112.5507)). Shown: FAQ relaxes QAP
    `min -trace(A P B^T P^T)` to doubly stochastic `P`, runs Frank–Wolfe (gradient `-A P B^T - A^T P B`, LAP direction by
    the Hungarian algorithm, exact quadratic line search) from the barycentre `11^T/n`, then projects to a permutation by
    one more LAP; O(n^3) per run, leading constant ~1e-9 s.
  - *Program use **[derived]**:* K.1 does **not** implement FAQ. With A = 6 actions and the C_4 x Z^2 gauge, alignment is an
    exact version space over 192 frames (24 ego bijections x |D_4| = 8) with per-action canonical-candidate masks; a
    Sinkhorn soft assignment on unary signatures (Cuturi 2013 **[familiar]**) only ranks bank entries and is reported.
    FAQ / seeded graph matching (Fishkind et al. 2019, recorded above) is the scalable replacement once action sets or
    banks grow; version spaces are Mitchell (1982) **[familiar]**; disagreement-driven probes are query-by-committee
    (Seung et al. 1992, recorded above).
- **Prior + episodic value mixing.**
  - **[read: §3, Eq. 1, Alg. 1, §4]** Hansen et al., "Fast deep reinforcement learning using online adjustments from the
    past" (EVA, [arXiv:1810.08163](https://arxiv.org/abs/1810.08163)). Shown: `Q = lambda Q_theta + (1 - lambda) Q_NP` with
    `Q_NP` from trajectory-centric planning over replay neighbours; the adjustment is not stored ("ephemeral");
    `lambda = 0.4` was best across their tasks.
  - *Program use **[analogy]**:* `w_prior = exp(-alpha S) tau0/(tau0 + n)` is a per-locus, surprise-driven version of the
    same parametric/non-parametric blend, applied to transitions rather than values, with a fixed formula instead of a
    tuned constant. No claim of equivalence.
- **Incremental and real-time search.**
  - **[read: "Motivation", "Lifelong Planning A*: The Variables"]** Koenig & Likhachev (2002), "D* Lite" (AAAI-02,
    idm-lab.org PDF). Shown: the free-space assumption (cells of unknown blockage status are treated as traversable; replan
    when an untraversable cell is observed); g/rhs local consistency; only locally inconsistent vertices are re-expanded.
  - **[familiar]** Moore & Atkeson (1993), Prioritized Sweeping (*Machine Learning* 13:103–130): predecessor priority queue
    with a per-step backup budget. **[familiar]** Korf (1990), LRTA* (*AIJ* 42:189–211): `h(x) <- max(h(x), min_y k(x,y)+h(y))`
    style update, complete in finite spaces with a reachable goal.
  - *Program use **[derived]**:* K.1 uses the free-space assumption for never-entered prototypes, but replaces both D* Lite's
    incremental repair and bounded prioritized sweeping by a **full vectorized Bellman re-solve** whenever the model
    changes (graphs here have N <= 484 states; measured re-solve cost is in the contract). This is the simple direct
    equivalent at this size and does not scale like D* Lite; the `no_backward_sweep_ablation` removes re-solves and
    non-local edges, keeping only the LRTA*-style backup at the current state.
- **Contribution note:** nothing here is a new consolidation, matching or search algorithm. K.1 tests whether these known
  pieces, expressed as numeric arrays, combine into fast cross-schema transfer and non-destructive local adaptation on
  opaque-ID grid worlds.

## Phase K.1-v2: primary-source checks for Procrustes alignment and seeded graph matching (2026-12-04)

Search date `2026-12-04`; sources opened through a fetch agent.

- **[read: §§2.1–2.5, Eqs. 1–4, 8, Algs. 1–2]** Fishkind, Adali, Patsolic, Meng, Singh, Lyzinski & Priebe, "Seeded graph
  matching" ([arXiv:1209.0367](https://arxiv.org/abs/1209.0367), v4 HTML). Shown: seeds enter as a fixed identity block
  `I_m ⊕ P` (Eq. 1); relaxation to doubly stochastic matrices (Eq. 4) solved by Frank–Wolfe with Hungarian linear
  assignment steps, exact quadratic line search and a final LAP projection (Alg. 1, 20 iterations in their examples);
  O(n³) time, O(n²) space (§2.3). Graphs of different orders (§2.5, Alg. 2): naive zero padding matches to the best
  *subgraph* and attracts padding to sparse regions; the adopted scheme maps edges to ±1 (`2A − J`) before zero padding so
  padding is neutral (matches to the best *induced* subgraph). Journal reference not shown on the fetched pages; the
  "Pattern Recognition 87 (2019)" citation stays unconfirmed.
  - *Program use **[derived]**:* K.1-v2 pads canonical operators with one identity (null) column, the analogue of padding
    with neutral elements. Its exact assignment step is a consistency filter over partial assignments, not FAQ; the
    Sinkhorn/FAQ soft assignment (`align.soft_align`) only ranks bank entries and hypotheses.
- **[abstract]** Schönemann (1966), "A generalized solution of the orthogonal Procrustes problem", *Psychometrika*
  31(1):1–10. Only the abstract could be opened (publisher paywall): least squares `AT = B + E` with `T'T = I`, applicable
  to `A`, `B` of less than full column rank. The SVD form `Q = UVᵀ` and the resolved-subspace projector used in
  `align.procrustes` are therefore **[familiar]** for this source, not read from it.


## Phase K.1-v2 round 3: scoring and matching choices before freeze (2026-12-04)

No new search; recorded from general knowledge, so every item below is **[familiar]**, not checked against a source in
this session.

- **PAR-2 (penalized average runtime, factor 2).** The SAT Competition ranking score: an unsolved instance is charged
  twice the time limit. K.1-v2 uses it for step ratios (B2, B5): an unsolved episode costs 2 × its step budget. *Why:*
  charging a failure at the budget censors the control's cost at 1.85 × optimal, which puts a floor of about 0.85 on any
  agent/control step ratio on these worlds (dev seeds 771–774; derivation in
  [phase-k1-v2-dev-notes.md](phase-k1-v2-dev-notes.md)). *Known failure mode:* the factor is arbitrary. PAR-2 makes the ratio
  mostly a solve-rate contrast, so B2/B5 now reward solving more than saving steps. Raw charged steps stay in the receipts.
- **Injective assignment in matching.** Graph matching and Procrustes analysis assume a bijection (or an injection into a
  padded set). The K.1-v2 consistency filter now holds each active canonical action class to its S1 size, so two raw
  actions cannot both be "forward"; identity and null columns stay unlimited because distractors map there. This is the
  standard constraint, previously missing from the implementation, not a new method.

## Phase K.2: reward regression vs. `LSTD(λ)` policy evaluation, Hamiltonian chain vs. poset invariants, RTAA* and PAR-2 (2026-12-04)

Search date `2026-12-04` (queries: `"Linear least-squares algorithms for temporal difference learning" Bradtke Barto 1996 "Least-Squares Temporal Difference Learning" Boyan 2002 doi`; `"Real-Time Adaptive A*" Koenig Likhachev 2006 AAMAS doi`; `"PAR-2" "SAT Competition" Froleyks Heule Iser Jarvisalo Suda 2021 "Artificial Intelligence" doi`). Bibliographic/abstract metadata verified via search (**[abstract]**); equations not re-opened from full PDFs in this session are tagged **[familiar]**, and architectural mappings **[derived]**.

- **`LSTD(λ)` policy evaluation vs. policy-independent reward regression + model-based search.**
  - **[read]** Bradtke & Barto (1996), "Linear Least-Squares Algorithms for Temporal Difference Learning", *Machine Learning* 22:33–57. Section 2 defines the fixed-policy objective, and §5.2 derives LS TD using instrumental variables. Boyan (2002), "Technical Update: Least-Squares Temporal Difference Learning", *Machine Learning* 49:233–246. Section 2 gives the eligibility-trace system and shows that the zero-trace case recovers LS TD. Section 4 gives the 13-state chain with four features and exactly representable continuation values. Boyan's equation (2) uses the undiscounted episodic form. K.2 uses the discounted feature difference and adds regularization in its reference evaluator. [Bradtke & Barto PDF](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/BradtkeBarto-lstd-1996#page=1) · [Boyan PDF](https://aima.cs.berkeley.edu/~russell/classes/cs294/s11/readings/Boyan%3A2002.pdf)
  - *Shown & critical distinction **[familiar, derived]**:* Boyan's `LSTD(λ)` accumulates $A_T = \sum_{t=1}^T z_t (\psi_t - \gamma \psi_{t+1})^\top$ and $b_T = \sum_{t=1}^T z_t r_t$ to solve $(A_T + \epsilon I_m)^{-1} b_T$ for the **continuation value $V^\pi$ of a fixed data-generating policy $\pi$**—it does **not** estimate immediate action payout $r(s, a)$ or optimal finite-horizon control return $V^*$ when trajectories come from changing exploratory/planning policies.
  - *Known failure modes & `K.2` design **[familiar, derived]**:* (i) Fitting `LSTD(λ)` directly to off-policy exploratory trajectories conflates behavior-policy inefficiencies with state value and mismatches undiscounted finite-horizon planning; `K.2` therefore uses **policy-independent ridge immediate-reward regression** $\hat{w}_r = (\Phi^\top \Phi + \epsilon I_m)^{-1}\Phi^\top r$ paired with exact undiscounted ($\gamma = 1.0$) finite-horizon search over the learned transition model, and explicitly includes both `off_policy_lstd_continuation_baseline` (demonstrating the $V^\pi$ vs. $V^*$ mismatch) and `tabular_payout_only_ablation` (testing whether basis interpolation improves over per-state reward averages); (ii) folding sharp local contradictions (`N3b` `-12.0` toxicity cliff) into shared polynomial regression statistics corrupts safe-tier predictions globally, so `K.2` freezes canonical reward weights $\hat{w}^{\text{canon}}_c$ after teaching and routes contradictions exclusively to `OverrideTable` (`R_VALUE`); and (iii) retained regression/sufficient-statistic matrices are learned history and accounted for in `PI05` bytes per [computation-reporting.md](computation-reporting.md).
- **Real-Time Adaptive A\* (`RTAA*`) & SAT Competition `PAR-2` citation confirmation.**
  - **[abstract]** Koenig & Likhachev (2006), "Real-Time Adaptive A\*", *Proc. AAMAS 2006*, pp. 281–288 ([doi:10.1145/1160633.1160682](https://doi.org/10.1145/1160633.1160682)): proves lookahead search that steps toward the open-list node minimizing $g(s) + h(s)$ avoids trapping in local heuristic depressions where greedy $h$-descent stalls (`K.1-v2` Round 4 frontier rule).
  - **[abstract]** Froleyks, Heule, Iser, Järvisalo & Suda (2021), "SAT Competition 2020", *Artificial Intelligence* 301:103572 ([doi:10.1016/j.artint.2021.103572](https://doi.org/10.1016/j.artint.103572)): primary reference for `PAR-2` (`steps` if solved else $2 \times \text{budget}$), pre-committed in `K.2` `B2`/`B5` alongside raw charged steps.
- **Total-order Hamiltonian chains vs. branching posets, observability & `symbolic_tabular_planner_baseline` (`K.2` design **[derived]**).**
  - On a closed $M$-state ladder, $f_k(r) = \min(r + k, M - 1)$ ($1 \le k < M$) has **one** fixed point ($n_{\text{fix}} = 1$, NOT $k$), image deficit $M - |\operatorname{Im}(f_k)| = k$, and sink pre-image size $k + 1$; furthermore, an acyclic functional map defines a **total order** iff $n_{\text{fix}} = 1$ **and** $|\operatorname{Im}(T_a)| = M - 1$ (Hamiltonian chain), whereas $|\operatorname{Im}(T_a)| < M - 1$ yields a branching **partial order (poset)**. Online in unclosed target scopes ($M_2 \ne M_1$), global graph-closure rates are unobservable (`msk = 0`); local observations $T_b(T_a(u)) = u \ne T_a(u)$ and $T_a^2(u) = T_c(u) \ne T_a(u)$ identify operator steps $\delta_a \in \{+1, -1, +2\}$ while keeping unvisited opaque state IDs ungrounded until visited or linked by `PState.E`. Per [computation-reporting.md](computation-reporting.md) ("a direct equivalent is mandatory when available"), `K.2` includes `symbolic_tabular_planner_baseline` (same `canon_bank`, alignment, payout regression, overrides, and planner with exact tabular contact/transition memory and `0` neural parameters) to isolate where `CalibratedRelMatrixCore`'s shared basis `self.B` contributes beyond the surrounding algorithmic machinery.
- **Contribution note:** Nothing in `K.2` claims a new regression, matching, or search algorithm. `K.2` tests out-of-support ladder-length transfer ($M_2 \in \{7, 10, 13, 16\}$ from $M_1 = 10$), protected base-value priors under cliff overrides, multi-trial bounded-cube chemistry belief (including clamped no-op ambiguity), and single-factor mechanism isolation inside a `< 5 MiB` language-independent numerical core.

## Phase K.3: cross-situational prompt grounding, hindsight causal-link slicing, ULTRA operator-incidence alignment, and interventional setter identification (2026-12-04)

Search date `2026-12-04` (queries: `"Hindsight Experience Replay" Andrychowicz 2017 arXiv 1707.01495`; `"Towards Foundation Models for Knowledge Graph Reasoning" Galkin 2024 ULTRA arXiv 2310.04562`; `"Rapid word learning under uncertainty via cross-situational statistics" Yu Smith 2007 Psychological Science doi`; `"The mathematics of statistical machine translation: Parameter estimation" Brown Pietra Mercer 1993 Computational Linguistics`; `"Inferring causal networks from observations and interventions" Steyvers Tenenbaum Wagenmakers Blum 2003 Cognitive Science doi`; `"Learning and executing generalized robot plans" Fikes Hart Nilsson 1972 Artificial Intelligence doi`). Bibliographic/abstract metadata verified via search (**[abstract]**); equations not re-opened from full PDFs in this session are tagged **[familiar]**, and architectural mappings **[derived]**.

- **Cross-situational prompt-to-referent grounding (`o.prompt` $\to$ entity attribute/relation goals, `PickupLoc`-class tasks).**
  - **[abstract, familiar]** Yu & Smith (2007), "Rapid Word Learning Under Uncertainty via Cross-Situational Statistics", *Psychological Science* 18(5):414–420 ([doi:10.1111/j.1467-9280.2007.01915.x](https://doi.org/10.1111/j.1467-9280.2007.01915.x)): shows learners resolve individually ambiguous multi-word, multi-object trials by aggregating co-occurrence across episodes.
  - **[abstract, familiar]** Brown, Della Pietra, Della Pietra & Mercer (1993), "The Mathematics of Statistical Machine Translation: Parameter Estimation", *Computational Linguistics* 19(2):263–311 ([ACL Anthology J93-2003](https://aclanthology.org/J93-2003/)): IBM Model 1 estimates hidden lexical alignments with a null/background fertility slot via concave EM (global optimum, no local traps).
  - *Known failure modes, cheaper direct alternative & `K.3` design **[familiar, derived]**:* (i) Unnormalized co-occurrence counts fail when ubiquitous function tokens (`"pick"`, `"up"`, `"the"`) appear in every prompt; (ii) **bag-of-tokens scoring (including plain IBM Model 1 without positional distortion) is invariant under target–anchor role swap** (`"blue gem adj red box"` vs. `"red box adj blue gem"` share the exact same token multiset!), so `K.3` splits token contributions around learned relational-pivot gates $\rho(\tau)$ into ordered pre-pivot ($k < m^*$) and post-pivot ($k > m^*$) spans mapped via a learned $2 \times 2$ direction matrix $W_{\text{dir}}$ (and 2-state `dir_llr` in the mandatory `0`-parameter **ordered tabular LLR / IBM-Model-1 baseline** inside `symbolic_tabular_planner_baseline`), verified on 4-object mutual-neighbor role-reversal scenes.
- **Hindsight subgoal relabeling (`HER`) and STRIPS causal-link backward slicing.**
  - **[abstract, familiar]** Andrychowicz et al. (2017), "Hindsight Experience Replay", *NeurIPS* 30 ([arXiv:1707.01495](https://arxiv.org/abs/1707.01495)): relabels realized state achievements from unsuccessful sparse-reward trajectories (`ep_solved == 0`) as counterfactual achieved goals so multi-stage manipulation tasks yield dense transition/precondition supervision before full task completion.
  - **[abstract, familiar]** Fikes, Hart & Nilsson (1972), "Learning and Executing Generalized Robot Plans", *Artificial Intelligence* 3(1–3):251–288 ([doi:10.1016/0004-3702(72)90051-3](https://doi.org/10.1016/0004-3702(72)90051-3)): triangle-table / add-delete causal-link regression extracts the minimal action subsequence whose post-conditions establish a target state delta.
  - *Known failure modes & `K.3` design **[familiar, derived]**:* (i) Indiscriminate macro recording causes Minton's (1988) utility problem, and restarting a backward slice independently from $K = \Theta(T)$ salient events takes $O(T^2)$ time; `K.3` runs **one shared single-pass $O(T)$ reverse traversal** over `(need_carry, need_ent, need_v2, need_adj_proto)` on salient non-locomotion primary deltas (`ep_solved == 0` included) to extract atomic `V1` preconditions rather than trajectory macros; and (ii) setter promotion (`OP_SET`) is **strictly gated on interventional `IDENTIFIED` status**.
- **Label-free operator-incidence graph alignment (`ULTRA`).**
  - **[abstract, familiar]** Galkin, Yuan, Mostafa, Tang & Zhu (2024), "Towards Foundation Models for Knowledge Graph Reasoning" (`ULTRA`), *ICLR 2024* ([arXiv:2310.04562](https://arxiv.org/abs/2310.04562)): represents unseen relations via their 4-channel binary incidence graph (`head-to-head`, `tail-to-tail`, `head-to-tail`, `tail-to-head`), enabling zero-shot transfer across disjoint entity and relation vocabularies.
  - *Setting difference & `K.3` mapping **[derived]**:* ULTRA operates on static KGs, whereas `K.3` aligns interactive multi-entity operators (`acquire`, `drop`, `unlock/toggle`, `catalyze`) across opaque schemas (`C1/C2`-class worlds) by populating channels `3–5` of `align.py`'s 6-channel interaction tensor $\mathcal{J}_{ab}$ with **empirical causal-enabling (`ht`: $a$'s post-condition unlocks $b$'s precondition), actor/partner exclusivity (`hh`, e.g., single-slot inventory `carry`), and target-state convergence (`tt`)**, paired with entity-role operator-response norms (`[‖M_s e‖_2, ‖M_s^T e‖_2]`).
- **Interventional causal precondition testing vs. confounded decoys (`C_confounded`) and side-effect overrides (`C3`).**
  - **[abstract, familiar]** Steyvers, Tenenbaum, Wagenmakers & Blum (2003), "Inferring Causal Networks from Observations and Interventions", *Cognitive Science* 27(3):453–489 ([doi:10.1207/s15516709cog2703_6](https://doi.org/10.1207/s15516709cog2703_6)); Pearl (2009), *Causality* (2nd ed.): observational sequences (`fail -> a_c -> succeed`) cannot separate a genuine setter $do(A_c = 1)$ from an exogenous timer or common-cause confounder without matched-delay `do(A_c = 0)` control trials.
  - *Known failure modes & `K.3` design **[derived]**:* (i) Using an exact conjugate Beta-Binomial log Bayes factor $\ln \operatorname{BF}_{10}(k_1, n_1, k_0, n_0)$ ($\mathcal{H}_1: \theta_1 > \theta_0$ vs. $\mathcal{H}_0: \theta_1 = \theta_0$), `K.3` separates **`IDENTIFIED`** ($\ln \operatorname{BF}_{10} \ge 2.50, k_0/n_0 \le 0.25$), **`CONFOUNDED`** ($k_0/n_0 > 0.40, \ln \operatorname{BF}_{10} < 1.00$, e.g. timed decoys where matched-delay controls succeed), and **`UNRESOLVED`** (insufficient/collinear evidence), emitting `OP_SET` strictly for `IDENTIFIED`; (ii) coupled side-effect overrides (`R_COUPLED`) and bypass-admissible heuristics $h_{\text{rel}}(s) = \min(d_{\text{bypass}}, \min_b h_b)$ route around sabotaged switches (`C3`) without overestimating open bypasses.
- **Contribution note:** `K.3` claims no new word-alignment, graph-matching, or causal-discovery theorem; it tests whether ordered cross-situational prompt grounding, single-pass $O(T)$ `HER` slicing, 6-channel operator-incidence analogy, Beta-Binomial `IDENTIFIED`/`CONFOUNDED`/`UNRESOLVED` gating, and coupled side-effect overrides compose cleanly—together with the `K.2` rank-orientation gauge fix—inside one `< 5 MiB` language-independent numerical core while retaining `K.1-v2` and `K.2` skills.



## Phase K.3 alignment, grounding and interventional controls

Pre-freeze review, 2026-12-04. Searches covered “Andrychowicz Hindsight Experience Replay NeurIPS 2017”, “Vogelstein Fast Approximate Quadratic Programming Graph Matching FAQ PLOS ONE”, “Korf Real-time heuristic search LRTA 1990 artificial intelligence”, “Kass Raftery Bayes factors 1995 JASA”, and “Yu Smith 2007 Rapid word learning under uncertainty cross situational statistics”, and “Moore Atkeson Prioritized Sweeping reinforcement learning less time 1993 original paper”. The [K.3 contract draft](phase-k3-contract.md) records the resulting design implications.

- **Graph matching [read, abstract, derived].** FAQ relaxes a graph permutation to a doubly stochastic assignment and rounds to an approximate match. K.3 alternates matching of operator and state coordinates with a numerical frame fit. Its multi-channel incidences borrow from ULTRA's graph of relations. ULTRA demonstrated transfer in link prediction, while K.3 must predict action consequences during control. Automorphisms and exact support ties can persist after alignment. Probes supply distinguishing constraints. No-analogy and exact prototype lookup provide lower-cost comparisons. [FAQ](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0121002), [ULTRA](https://arxiv.org/abs/2310.04562).
- **Co-occurrence grounding [abstract, derived].** Yu and Smith observed learning of word–object mappings across individually ambiguous trials. K.3 uses opaque token and attribute codes with reward feedback, then tests two commands with the same token multiset and opposite target roles. A bag-of-tokens score cannot distinguish the two on an identical scene. Ordered context and a tabular log-likelihood-ratio comparator test whether role order and shared-basis scoring contribute independently. [Yu and Smith](https://pubmed.ncbi.nlm.nih.gov/17576281/).
- **Hindsight and causal evidence [abstract, read, derived].** HER relabels experienced transitions with achieved goals for off-policy learning under sparse rewards. K.3 instead slices a trajectory backward and uses achieved subgoals as evidence for preconditions. Temporal ordering yields candidate dependencies. Elapsed time can still explain the observed association. Matched-delay control trials compare marginal likelihoods under a shared Bernoulli rate and an ordered two-rate alternative. A Bayes factor quantifies evidence under those models, conditional on matched trials and their sampling assumptions. Successful-only updates and observational promotion are cheaper comparisons. [HER](https://papers.nips.cc/paper_files/paper/2017/file/453fadbd8a1a3af50a9df4df899537b5-Paper.pdf), [Kass and Raftery](https://sites.stat.washington.edu/courses/stat527/s14/readings/KassRaftery_jasa1995.pdf).
- **Real-time heuristic search [familiar, read, derived].** LRTA* updates a state heuristic from immediate successors, trading lookahead for repeated visits. Prioritized sweeping propagates model-based updates through predecessors under a fixed processing budget. K.3 combines capped A* with a bounded backward sweep over a changing learned model. An unconditional key-fetch term can overestimate when the goal has an open bypass. The gate tests an optional and a required crossing with exact path lengths. The sweep ablation and LRTA* comparison measure the cost of the extra lookahead. [Korf](https://doi.org/10.1016/0004-3702%2890%2990054-4), [Moore and Atkeson](https://proceedings.neurips.cc/paper_files/paper/1992/file/55743cc0393b1cb4b8b37d09ae48d097-Paper.pdf).
- **Lexical alignment [read, derived].** Brown et al., section 4, give IBM Model 1 a uniform positional alignment prior and sum over latent alignments. That symmetry makes word order uninformative under Model 1. K.3 uses centered evidence from rewarded and failed choices to train a token–attribute head. Its maximum over an object's attributes and its ordered neighbor score are additional modeling choices. Two attributes that always co-occur provide identical lexical evidence. Frozen trials containing objects that share only one attribute test whether the training data resolved that ambiguity. The tabular likelihood-ratio arm gives a cheaper comparator. [Brown et al. (1993), section 4](https://aclanthology.org/J93-2003.pdf).

### Dyna-Q as a Phase K planner

Review dated 2026-12-05 (revised 2026-12-06). Queries covered Sutton (1990) ICML Dyna (`"Integrated architectures for learning, planning, and reacting based on approximating dynamic programming" Sutton 1990 doi`), Sutton & Barto’s tabular Dyna-Q and shortcut maze, Watkins & Dayan’s Q-learning convergence, Moore & Atkeson (1993) Prioritized Sweeping, Barto, Bradtke & Singh (1995) RTDP (`"Learning to act using real-time dynamic programming" Barto Bradtke Singh 1995 doi`), Silver, Sutton & Müller (2008) Dyna-2 (`"Sample-based learning and search with permanent and transient memories" Silver Sutton Muller 2008`), Sutton, Szepesvári, Geramifard & Bowling (2008) function-approximation Dyna prioritized sweeping (`"Dyna-2: Integrated planning and learning based on linear value function approximation" Sutton Szepesvari Geramifard Bowling 2008`), Diuk, Cohen & Littman (2008) OO-MDPs (`"An object-oriented representation for efficient reinforcement learning" Diuk Cohen Littman 2008 doi "10.1145"`), and Gentner (1983) Structure-Mapping (`"Structure-mapping: A theoretical framework for analogy" Gentner 1983 doi "10.1207"`).

- **[abstract, read Ch. 8 §§8.2–8.4]** Sutton (1990) introduces Dyna as an architecture updating values from both real transitions and simulated transitions generated by the agent’s learned world model; Sutton & Barto (2nd ed., Ch. 8) present tabular Dyna-Q with a deterministic last-outcome table on a fixed maze, noting stale-model errors when layouts change and motivating prioritized sweeping. [Sutton (1990)](https://doi.org/10.1016/B978-1-55860-141-3.50030-4) · [Sutton and Barto, 2nd ed.](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf#page=220)
- **[read, familiar]** Moore & Atkeson (1993) store reverse predecessor links on the modeled transition graph and prioritize Bellman backups by $|\Delta V|$, propagating sparse goal or surprise changes along depth-$L$ paths in $O(L)$ backups instead of $O(S \cdot L)$ uniform Dyna draws; Korf (1990) `LRTA*` provides the $B = 0$ real-step-only optimistic update baseline. [Moore and Atkeson (1992/1993)](https://proceedings.neurips.cc/paper_files/paper/1992/file/55743cc0393b1cb4b8b37d09ae48d097-Paper.pdf) · [Korf (1990)](https://doi.org/10.1016/0004-3702%2890%2990054-4)
- **[abstract, familiar]** Barto, Bradtke & Singh (1995) formulate Real-Time Dynamic Programming (RTDP) for Stochastic Shortest Path problems: greedy simulated trials from the current state interleaved with Bellman backups under admissible optimistic initialization ($V_0 \ge V^*$) focus work on states reachable from the agent’s current state without enumerating the full state space, monotonically depressing dead-end and trap branches. [Barto, Bradtke & Singh (1995)](https://doi.org/10.1016/0004-3702(94)00011-O)
- **[abstract, derived]** Silver, Sutton & Müller (2008), *Sample-Based Learning and Search with Permanent and Transient Memories* (*ICML 2008*, *Dyna-2*) and Sutton, Szepesvári, Geramifard & Bowling (2008), *Dyna-Style Planning with Linear Function Approximation and Prioritized Sweeping* (*UAI 2008*) replace tabular Q-tables with function approximation: Sutton et al. prove linear Dyna converges to the LSTD fixed point and adapt prioritized sweeping to propagate Bellman residuals across preceding features rather than discrete state rows, while Silver et al. split value approximation into **permanent weights** (learned across episodes from real experience, generalizing across configurations) and **transient fast weights** (updated online from simulated rollouts around the current state, capturing local traps/obstacles without polluting permanent memory). Diuk, Cohen & Littman (2008), *An Object-Oriented Representation for Efficient Reinforcement Learning* (*ICML 2008*, *OO-MDPs*) show that factoring states and transitions over objects and pairwise relations avoids the $O(K^N)$ joint-state blow-up of flat tabular RL. **[derived]** Even an episode-local joint-state Q-table grows as $O(K^N)$ when $N$ movable/clutter entities are present and breaks on continuous coordinates, whereas monolithic neural DQN ($Q_\theta(s, a)$) suffers off-policy TD instability, continual drift, and cannot flip behavior on a single surprise or when `weights_frozen = 1`. [Silver, Sutton & Müller (2008)](https://doi.org/10.1145/1390156.1390278) · [Sutton et al. (2008)](https://arxiv.org/abs/1206.3285) · [Diuk, Cohen & Littman (2008)](https://doi.org/10.1145/1390156.1390187)
- **[abstract, familiar, derived]** Gentner (1983), *Structure-Mapping: A Theoretical Framework for Analogy* (*Cognitive Science* 7(2):155–170) formalizes analogy as an **entity-to-entity correspondence** between a target system and a learned base system—distinguishing literal similarity (shared perceptual attributes and relations) from pure relational analogy (disjoint surface attributes, shared higher-order causal relations), with candidate inferences about target behavior following from the entity mapping; Kumaran, Hassabis & McClelland (2016) (*Complementary Learning Systems*, reviewed above) separate fast provisional bindings from gradual consolidation into shared parametric structure once consistent across experience. **[derived]** Phase K.1–K.3’s `align.py` inverted this hierarchy by aligning raw action groups first (`R2a` smoke solve `0.50`) and conflated sensorimotor control calibration with entity analogy. [Gentner (1983)](https://doi.org/10.1207/s15516709cog0702_3)
- **[abstract, derived]** Watkins & Dayan (1992) prove asymptotic tabular Q-learning convergence under infinite state-action visitation in a stationary MDP, which gives no finite-budget guarantee on single-exposure procedural layouts or frozen zero-shot probes (`R2b`). **[derived, project hypothesis]** Combining (1) temporary-to-permanent **entity analogies** $\tilde{\Phi}_E$ learned from visual and behavioral interactions (strictly over entities, distinct from sensorimotor calibration) with (2) **table-free Neural-Relational Dyna-2**—evaluating $Q(s, a, g) = \hat{r}(s, a, g) + \bigl[V_\theta(\hat{s}', g) + w_{\text{fast}}^\top \psi_{\text{causal}}(\hat{s}', g)\bigr]$ over predicted entity transitions with shared-basis permanent potential $V_\theta$, fixed-width causal-delta fast weights $w_{\text{fast}} \in \mathbb{R}^{F_{\text{fast}}}$ (`0` `PI06` bytes, $O(1)$ in clutter count $N$), and $B$ prioritized simulated backups—eliminates both unscalable Q-tables and K.3’s hand-coded `h_rel` while letting target actions and behavior emerge directly from entity correspondence. [Watkins and Dayan (1992)](https://doi.org/10.1023/A:1022676722315) · [Phase K-Dyna design](phase-k-dyna-q-design.md)

**Post-closure note (2026-12-07, [phase-kdyna-closure.md](phase-kdyna-closure.md)).** No new search; the
literature claims below are **[familiar]** and were not re-read for this note.

- **Shown in this project [read: `runs/phase_kdyna_dev/v2_fix27/791/gates.json`, `v2_fix25/`, `v2_fix26/`]:**
  temporary-to-permanent entity analogy ($\tilde{\Phi}_E$ posterior, then EWC-anchored consolidation into the
  concept bank) solved G-D1 end to end on gate seed 791: Domain A, then Domain B with disjoint actions and
  attributes, then Domain A again, with the permanent bank unchanged mid-episode (`max_delta_estar_mid = 0.0`) and
  Domain B's key consolidated onto Domain A's key concept (cosine margin over the door concept `1.0232`). This
  matches the entity-first correspondence of Gentner (1983) and the fast-binding-then-consolidation split of
  Kumaran, Hassabis & McClelland (2016). It is one development seed, not a confirmed result. The planner did not
  work: after removing disguised search heuristics, flat linear-tile Dyna-2 passed 1/6 strict gates and solved at
  most 7/16 late `R1a/R2a/R3a` episodes on dev seed 811, against 12/16 for the frozen K.3 A* parent.
- **Derived: the four planner failures were predictable from known theory.**
  1. *Cyclic pocket depression.* Undiscounted RTDP from an optimistic start converges (Barto, Bradtke & Singh
     1995) but must depress every state of a mutually bootstrapping cycle before the greedy policy leaves it; with
     no solved-state labelling (Bonet & Geffner 2003, `LRTDP`) the work grows as $O(|C| \cdot \Delta V)$ for a
     pocket of $|C|$ states that must fall by $\Delta V$. Observed: 56–80 `(pos, ori, carry)` states needing 10–15
     units each exceeded `B = 192` backups, giving 10 steps for an 8-step bypass and 32 for a 12-step locked route.
  2. *Off-policy linear divergence.* Off-policy semi-gradient TD with linear features can diverge
     (Tsitsiklis & Van Roy 1997); with $\gamma = 1$ and heavily shared coarse tiles (uniform weights,
     $\alpha = 1.0$) the fast weights ran to the `-128` clamp.
  3. *Euclidean tile aliasing.* Coarse tiles in ambient coordinates share value across thin walls; a successor
     representation (Dayan 1993) generalizes along the transition structure instead, so states on either side of a
     wall stay apart.
  4. *Physical-state planning.* Planning over physical state alone cannot value information; belief-augmented
     planning (Duff 2002, Bayes-adaptive MDPs) or optimism over unknown transitions (Brafman & Tennenholtz 2002,
     R-max) plans exploration and goal pursuit together. Observed: a separate arbitration rule had to choose
     between them, and in G-D1 the goal controller took the opened route without probing the distractor.
- **Hypothesis for K.4:** keep the entity-analogy module; replace the planner with one that labels solved states or
  plans over a learned transition-respecting representation, and that plans over belief state rather than physical
  state alone.


## Phase K.4 pre-design: K.3 smoke root-cause audit and two-level bounded belief-DAG option search (`KinWave` + `BRTDP` / `HSVI` / `BAMCP`) (2026-12-07, revised after external review)

Search date `2026-12-07`. Queries: `"Trial-Based Heuristic Tree Search" Keller Helmert ICAPS 2013`; `"Labeled RTDP: Improving the Convergence of Real-Time Dynamic Programming" Bonet Geffner 2003`; `"Monte-Carlo Graph Search" Czech Korus Kersting 2021 arXiv`; `"Efficient Bayes-Adaptive Reinforcement Learning using Sample-Based Search" Guez Silver Dayan 2012 arXiv`; `"Compositional Planning Using Optimal Option Models" Silver Ciosek ICML 2012`; `"Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning" Sutton Precup Singh 1999 doi`; `"Bandit Algorithms for Tree Search" Coquelin Munos UAI 2007 arXiv`; `"Optimal Search for the Best Alternative" Weitzman Econometrica 1979 doi`; `"LAO*: A heuristic search algorithm that finds solutions with loops" Hansen Zilberstein 2001 doi`; `"From Skills to Symbols: Learning Symbolic Representations for Abstract High-Level Planning" Konidaris Kaelbling Lozano-Perez 2018 jair`; `"Bounded Real-Time Dynamic Programming: RTDP with Monotone Upper Bounds and Performance Guarantees" McMahan Likhachev Gordon 2005 doi`; `"Heuristic Search Value Iteration for POMDPs" Smith Simmons UAI 2004 arXiv`; `"The B* tree search algorithm: A best-first proof procedure" Berliner 1979 doi`. Bibliographic/abstract claims verified via search are tagged **[abstract]**; classical algorithmic properties not re-opened from full PDFs in this session are tagged **[familiar]**; local code/receipt diagnoses are **[read]**; and architectural implications are **[derived, hypothesis]**.

- **Post-hoc root-cause audit of frozen `Phase K.3` Smoke (`seed 795`, `2/10` bars) [read: `reports/phase-k3-smoke.json.gz`, `src/phase_k3_core/api.py`, `src/phase_k3_core/planner.py`, `experiments/phase_k3_worlds.py`]:**
  1. *`R1a` (`0.167` overall, `0.333` late; only open-bypass episodes `6, 9` solved; `no_her_slice` `0.667` > `full` `0.333`; `destructive` `0.833`):* In `src/phase_k3_core/api.py` lines `3214–3245`, `CA.backward_slice` computed `keep[t]` but `cz.commit_overlay` and `cz.record` ignored `keep[t]` and committed every raw attempt; worse, lines `3235–3245` synthesized artificial negative `V1` rows `(pn, pph) -> 0` for every uncarried scene prototype whenever *any* `EF_SET` succeeded while holding an item. On `R1a` Episode `2` (`R1A_CLOSED_EPS`, an unlocked `CLOSED` door that opens regardless of inventory), opening `door_CLOSED` while coincidentally holding decoy `ball` (`pickups: 1`, unsolved timeout at `28` steps) trained `RelCore.v1_prob(ball, door) -> 1` and fabricated `v1_prob(key, door) -> 0` across the shared `(k_kind, door)` feature, poisoning subsequent `LOCKED`-door planning (`no_her_slice` escaped Episode `2` only because `ep_solved == 0` suppressed `_end_causal`).
  2. *`R2a` (`0.500`: `0/6` on $d_c = 2$ grid domains `D0, D1`, `6/6` on $d_c = 0$ graph domains `D2, D3`):* Cascaded from `R1a`'s poisoned `canon_bank[2]` key-door export, slow `18–29`-step kinematic alignment on `10`-action `D0/D1` (`8` canonical + `2` distractors), and K.3's operator-first `align.py` lacking entity-level analogy (`EntityConceptBank` / `TempEntityAnalogy`).
  3. *`R1c` (`0.800` late identically across every trained arm: `ep_solved = [1,1,1,1,1,1,1, 0, 1, 1]`, `ep_probes = [4,1,0,0,1,0,0, 14, 6, 0]`):* In `api.py` lines `1468` and `2286`, `need_kc` stayed `False` during Episodes `0–6` while `V2` setter `sw_true` was still `PROVISIONAL` (`3`-step optimal solves); the moment `sw_true` became `IDENTIFIED` (`_verified_ix(s) == True`), `need_kc` activated whenever `budget > 6` and hijacked Episode `7` (`14` kinematic-closure probes out of `18` steps) instead of reserving budget for the known `3`-step goal plan.
  4. *`R4_S2` (`0.500` overall / `0.667` late identically across all retaining arms including `0`-parameter `symbolic_tabular_planner_baseline`: `ep_steps = [28, 30, 30, 30, 30, 28]` vs. `budget = 30, optimal = 16`):* `R4_S2` cycled unseen `7`-action domains every episode (`ep % 4`), resetting the single ephemeral scope `EPH` each episode, while `_align_to_bank` ranked `8`-action `R1a` ahead of `5`-action `S1` by `|c_nact - na|` and `_local_gen_probe` (`api.py:2248`) picked `untried[0]` blindly (`6–10` probes) rather than maximum-entropy hypothesis-splitting probes (`<= 4` probes).
  5. *Disguised `h_rel` shortcut & step latency (`6.29–10.75 ms` P50):* `src/phase_k3_core/planner.py` lines `28–30` hard-coded a 2-leg cardinal-grid key-barrier-goal Manhattan heuristic $h_b(s)$ (`|x - x_k|_1 + |x_k - x_b|_1 + |x_b - g|_1`), and called primitive-step A\* (`BUDGET = 96`) multiple times per step across separate goal/exploration controllers.

- **Why naive primitive-action tree MCTS (`UCT` / `PUCT`) fails on cyclic sparse-reward SSPs, and what `THTS`, `MCGS`, `BRTDP`, `HSVI`, and `B*` establish:**
  - **[abstract, familiar]** Coquelin & Munos (2007), "Bandit Algorithms for Tree Search", *UAI 2007* ([arXiv:1408.2028](https://arxiv.org/abs/1408.2028)): proves standard `UCT` suffers worst-case $\Omega(\exp(\exp(D)))$ regret on deceptive depth-$D$ trees and under-explores narrow optimal branches when sample-mean backups average exploratory child failures into a parent's $\bar{Q}(s, a)$.
  - **[abstract, familiar]** Czech, Korus & Kersting (2021), "Monte-Carlo Graph Search for AlphaZero", *ICAPS 2021* ([arXiv:2012.11045](https://arxiv.org/abs/2012.11045)): shows tree-structured MCTS duplicates work across transpositions (distinct move sequences reaching identical states) and generalizes search to a transposition DAG (`MCGS`) sharing state evaluations across paths.
  - **[abstract, familiar]** Keller & Helmert (2013), "Trial-Based Heuristic Tree Search for Finite Horizon MDPs" (`THTS`), *ICAPS 2013*, pp. 135–143 ([AAAI/ICAPS proceedings](https://ojs.aaai.org/index.php/ICAPS/article/view/13559)): unifies MCTS and heuristic DP for **finite-horizon MDPs** via modular heuristic initialization, Bellman `max` backups, action selection, outcome selection, and trial length—showing Bellman backups strictly dominate Monte-Carlo sample-mean returns when transition models are available, and indexing states by remaining horizon $h$ makes positive-duration transition graphs strictly acyclic.
  - **[abstract, familiar]** Bonet & Geffner (2003), "Labeled RTDP: Improving the Convergence of Real-Time Dynamic Programming" (`LRTDP`), *ICAPS 2003*, pp. 12–21, and Hansen & Zilberstein (2001), "`LAO*`: A heuristic search algorithm that finds solutions with loops", *Artificial Intelligence* 129(1–2):35–62 ([doi:10.1016/S0004-3702(01)00106-0](https://doi.org/10.1016/S0004-3702(01)00106-0)): show optimistic single-bound RTDP stalls on cyclic pockets without convergence certificates, **but** as noted in external review **[derived]**, testing $|V(b) - \max_o Q(b, o)| < \epsilon$ right after an assignment is tautological, and injecting $-\infty$ on unexpanded/truncated states breaks expected-value rationality under stochastic outcomes.
  - **[abstract, familiar]** McMahan, Likhachev & Gordon (2005), "Bounded Real-Time Dynamic Programming: RTDP with Monotone Upper Bounds and Performance Guarantees" (`BRTDP`), *ICML 2005*, pp. 569–576 ([doi:10.1145/1102351.1102423](https://doi.org/10.1145/1102351.1102423)); Smith & Simmons (2004), "Heuristic Search Value Iteration for POMDPs" (`HSVI`), *UAI 2004* ([arXiv:1207.4166](https://arxiv.org/abs/1207.4166)); and Berliner (1979), "The `B*` Tree Search Algorithm: A Best-First Proof Procedure", *Artificial Intelligence* 12(1):23–40 ([doi:10.1016/0004-3702(79)90003-1](https://doi.org/10.1016/0004-3702(79)90003-1)): maintain paired **monotone lower and upper value bounds** $[L_h(b), U_h(b)]$ ($L_h \le V^*_h \le U_h$), guide trials along optimistic challengers $\arg\max_o Q_h^U(b, o)$ and gap-weighted outcomes $\arg\max_z p(z \mid b, o)[U(b_z) - L(b_z)]$, and **certify root action optimality** via interval dominance $Q_{h_0}^L(b_0, o^*) \ge \max_{o \ne o^*} Q_{h_0}^U(b_0, o) - \epsilon$ (`B*` separation proof) using finite terminal timeout values rather than $-\infty$.

- **Temporal abstraction via learned kinematic options (`Options` / `Skills-to-Symbols`) & conditional continuous pose equivalence:**
  - **[abstract, familiar]** Sutton, Precup & Singh (1999), "Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning", *Artificial Intelligence* 112(1–2):181–211 ([doi:10.1016/S0004-3702(99)00052-1](https://doi.org/10.1016/S0004-3702(99)00052-1)); Silver & Ciosek (2012), "Compositional Planning Using Optimal Option Models", *ICML 2012* ([arXiv:1206.6473](https://arxiv.org/abs/1206.6473)); and Konidaris, Kaelbling & Lozano-Pérez (2018), "From Skills to Symbols: Learning Symbolic Representations for Abstract High-Level Planning", *JAIR* 61:215–289 ([doi:10.1613/jair.5557](https://doi.org/10.1613/jair.5557)): establish that multi-step options with explicit initiation conditions, outcome-specific durations $\tau_o(z) \ge 1$, accumulated rewards $r_o(z, h)$, and post-outcome states preserve exact finite-horizon semi-MDP Bellman optimality when intra-option transitions are optimal for the submodel.
  - *Known failure modes & `K.4` exactness conditions **[derived]**:* (i) In continuous $\mathbb{R}^d$, rounding two poses to the same hash cell can alias opposite sides of a contact/obstacle boundary; `KinWave` uses quantized cells only as bucket probes and merges continuous poses iff $\|x_1 - x_2\|_\infty \le 0.15\hat{\ell}_{\text{step}}$ **and** their 1-step collision/locus incidence bitmasks match (exact equality on discrete lattices/graphs); (ii) when `KinWave` hits `KW_CAP`, `enum_complete = 0` retains a frontier upper bound $U_h^{\text{trunc}}(b)$ so truncated nodes stay open rather than falsely dead-ending; and (iii) metric distance lower bounds require verified maximum displacement $v_{\max}$ with zero portal/slide/locus overrides, falling back to the unconditionally admissible $\underline{d}(b) = 1$ (`0` at goal) otherwise.

- **Unified epistemic + goal planning via separated `(conf_mask, ref_mask)` belief DAGs (`BAMCP` / Pandora's-Box) & contrast-gated coupling:**
  - **[abstract, familiar]** Guez, Silver & Dayan (2012), "Efficient Bayes-Adaptive Reinforcement Learning using Sample-Based Search" (`BAMCP`), *NeurIPS 25* ([arXiv:1205.3109](https://arxiv.org/abs/1205.3109)), and Weitzman (1979), "Optimal Search for the Best Alternative", *Econometrica* 47(3):641–654 ([doi:10.2307/1910412](https://doi.org/10.2307/1910412)): show history/belief-augmented search unifies information-gathering probes with goal/payout optimization under one finite-horizon objective.
  - *Review-identified failure modes & `K.4` fixes **[derived, hypothesis]**:* (i) Collapsing probe success and refutation into a single bit aliases `pickup-then-drop` ($b^+$) with `failed-pickup` ($b^-$); `K.4` keys nodes by `(s_phys, conf_mask, ref_mask, h)` over guard-specific tuples $q = (a, k_p, k_c, m)$ and derives branch-wide operator exclusivity and prototype posterior updates directly from `(conf_mask, ref_mask)`; (ii) `EntityConceptBank` replaces raw `C_star` weights with Beta-Binomial counts `(C_k, C_n)` ($\hat{C}^* = (C_k + \pi_0)/(C_n + 1)$), and records carry-guard (`V1` / `C_CARRY_UNLOCK`) evidence **only** on contrast-verified bimodal contexts ($n_{+, k_c} \ge 1 \land n_{-, \neg k_c} \ge 1$, so `ball + CLOSED door -> opened` never credits `ball` as an enabler), stating the factored prototype-concept independence approximation explicitly.
  - *Mandatory cheaper & single-factor comparators **[derived]**:* (1) `primitive_brtdp_no_options_ablation` (same `[L, U]` belief-DAG search over primitive actions without `KinWave` options, isolating temporal abstraction at matched CPU budget); (2) `physical_only_no_belief_ablation` (`conf_mask = ref_mask = 0`, isolating belief-state planning); (3) `no_entity_analogy_ablation` (disabling `EntityConceptBank` + $\tilde{\Phi}_E$ probabilities); (4) `symbolic_tabular_planner_baseline` (`0` neural parameters, exact hash/LLR equivalents inside the identical `KinWave + BRTDP` engine); (5) `fair_adapted_mlp_numeric` (`±5%` parameter-matched continual MLP); and (6) `tabular_lrta_star_baseline` (Korf 1990 `LRTA*`).

### 2026-12-09 | K.5 frontier routing follow-up

- **[read]** Search `Brian Yamauchi 1997 A frontier-based approach for autonomous
  exploration original paper frontier accessible`. Yamauchi navigates to
  accessible, unvisited occupancy frontiers and reports failures from
  spurious or inaccessible frontiers. K.5 substitutes untried relational
  interactions for occupancy boundaries. [Original paper](https://www.cs.cmu.edu/~motionplanning/papers/sbp_papers/integrated2/yamauchi_frontier_explor.pdf)
- **[derived]** BFS finds a shortest route in the recorded directed graph
  with equal step costs. A missing edge can hide a valid route, and an
  observation mismatch invalidates the selected edge. Local least-tried
  selection is the cheaper comparison. It avoids routing overhead and can
  spend its steps away from useful contact.

### 2026-12-09 | K.5 plan-selection curiosity

- **[read]** Search `Brafman Tennenholtz R-MAX model based reinforcement
  learning unknown state action JMLR exploration`. R-MAX optimizes an
  optimistic model in which unfamiliar transitions can reward exploration.
  Its guarantee assumes the specified finite model and learning regime.
  K.5 uses the existing real model for a prefix and asks one bounded
  question about a missing transition. [R-MAX paper](https://www.jmlr.org/papers/volume3/brafman02a/brafman02a.pdf)
- **[abstract]** Search `Kaelbling Littman Cassandra planning acting partially
  observable stochastic domains information gathering actions 1998`.
  POMDP planning optimizes actions given partial observations and a
  specified model. K.5 has a partial learned model, uses an ordinal
  relevance and cost comparison, and maintains a single selected prefix.
  [Primary paper](https://people.smp.uq.edu.au/YoniNazarathy/Control4406_2014/resources/KaelblingLittmanCassandra1998.pdf)
- **[derived, hypothesis]** Holding a compatible object changes which
  questions can enable progress. A calibration probe should resolve a
  missing movement or guarded-interaction transition. Repeated acquisition
  with occupied hands supplies no evidence for that prerequisite.
  [Action-level comparison](phase-k5-curiosity-results.md)

### 2026-12-09 | K.5 outcome-ranked curiosity

- **[abstract]** Search `Howard information value theory 1966 decision value
  primary paper value of information probability`. Howard's framework
  values information through the decision and its consequences. The K.5
  follow-up uses two bounded scenarios on the partial relational model
  without fitting outcome probabilities. [Information Value Theory](https://ieeexplore.ieee.org/document/4082064)
- **[derived, hypothesis]** An acquisition test can be feasible while its
  successful outcome offers an inferior path to the task. Measuring the
  remaining plan after success and the recovery cost after ambiguity can
  distinguish it from a useful acquisition or guarded prerequisite.
  Missing modeled successors and unknown scenario probabilities limit
  interpretation. The two prior K.5 curiosity policies are cheaper
  comparisons. [Plan-curiosity results](phase-k5-plan-curiosity-results.md)

## Phase K.6 pre-design: internal counting, length generalization, latent automata, and cross-domain operator-to-option transfer (2026-12-09)

Search date `2026-12-09`. Queries: `"On the Practical Computational Power of Finite Precision RNNs for Language Recognition" Weiss Goldberg Yahav 2018 arXiv`; `"LSTM Networks Can Perform Dynamic Counting" Suzgun Belinkov Shieber Gehrmann 2019 arXiv`; `"Neural Arithmetic Units" Madsen Johansen ICLR 2020 arXiv`; `"Reward Machines: Exploiting Reward Function Structure in Reinforcement Learning" Toro Icarte JAIR 2022 arXiv`; `"Learning Reward Machines for Partially Observable Reinforcement Learning" Toro Icarte NeurIPS 2019 arXiv`; `"Learning Portable Representations for High-Level Planning" James Rosman Konidaris ICML 2020 arXiv`. Claims verified from search-returned abstracts/bibliographic summaries are tagged **[abstract]**; classical principles not re-opened in this session are tagged **[familiar]**; architectural implications are **[derived, hypothesis]**.

- **Finite-precision neural counters and additive state updates (`Weiss, Goldberg & Yahav 2018`, `Suzgun et al. 2019`) [abstract]:**
  - *Demonstrated:* Under finite precision and linear time, LSTMs and ReLU-RNNs strictly surpass squashed RNNs and GRUs on counting languages because additive cell/state updates can maintain linear counters ([arXiv:1805.04908](https://arxiv.org/abs/1805.04908)). A minimal LSTM can emulate real-time $k$-counter machines on `Dyck-1` and shuffled `Dyck-1` languages, while failing stack-structured `Dyck-2` ([arXiv:1906.03648](https://arxiv.org/abs/1906.03648)).
  - *Setting difference:* Both papers train and test single-domain sequence recognizers on formal strings with direct symbol inputs; neither binds the counter to a new embodied domain's actions or multi-step options, nor tests zero-shot transfer of a learned counter across unrelated worlds.
  - *Project hypothesis [derived, hypothesis]:* An internal counter that must generalize to held-out target counts $n$ across domains requires an explicit additive/successor-step state mechanism (or discrete successor-chain register) rather than a squashed fixed-horizon state encoding. Squashed recurrent baselines are expected to saturate or fail extrapolation to unseen $n$.

- **Exact arithmetic extrapolation (`Madsen & Johansen 2020`, `NAU`/`NMU`) [abstract]:**
  - *Demonstrated:* Standard neural layers fail exact arithmetic extrapolation outside the training range; restricting parameter space and adding sparsity regularization in Neural Addition/Multiplication Units (`NAU`/`NMU`) stabilizes exact additive/subtractive extrapolation ([arXiv:2001.05016](https://arxiv.org/abs/2001.05016)).
  - *Setting difference:* `NAU`/`NMU` operate on explicit continuous numerical operands in supervised regression, whereas K.6 must infer discrete `+1`/`-1`/`+0` transitions from opaque actions, noisy object features, and delayed episode-end `done` feedback.
  - *Project hypothesis [derived, hypothesis]:* Extrapolating to held-out $n$ in K.6 depends on learning a length-invariant `+1`/`-1` transition operator and a relative zero-crossing or equality stopping test (`count == target_n`), rather than memorizing count-specific state embeddings.

- **Non-Markovian task memory and latent Reward Machines (`Toro Icarte et al. 2019`, `2022`) [abstract]:**
  - *Demonstrated:* Reward Machines (`RMs`) represent non-Markovian task structure (including counting up to a fixed finite bound) as finite-state automata over high-level event propositions, enabling task decomposition, reward shaping, and counterfactual off-policy updates ([arXiv:2010.03950](https://arxiv.org/abs/2010.03950), JAIR 2022). In partially observable domains, learning a latent RM from experience provides discrete external memory that outperforms memoryless and standard deep RL baselines (`A3C`, `PPO`, `ACER`) ([NeurIPS 2019](https://proceedings.neurips.cc/paper/2019), extended in [arXiv:2112.09477](https://arxiv.org/abs/2112.09477)).
  - *Setting difference:* RMs assume either a user-supplied labeling function mapping observations to high-level propositions or learn a finite-state automaton *per domain*; a fixed finite-state RM does not extrapolate to arbitrary held-out counts $n$ without parameterizing the counter, nor does it automatically align a proposition learned in an abstract non-spatial world to a multi-step embodied option in a new grid world.
  - *Project hypothesis [derived, hypothesis]:* K.6's opaque-box and map-following tasks are non-Markovian POMDPs where the missing state is an integer counter. Representing that latent memory as a *reusable successor-chain register* learned in World A—and binding World B's primitive steps or composite deposit options to its `+1`/`-1`/`+0` events—generalizes beyond per-domain finite-state RMs to held-out $n$ and cross-world transfer.

- **Portable high-level representations across environments (`James, Rosman & Konidaris 2020`) [abstract]:**
  - *Demonstrated:* Learning egocentric, task-independent symbolic vocabularies and operators enables portable high-level planning that transfers to new tasks with lower sample complexity ([ICML 2020 / arXiv:1905.12006](https://arxiv.org/abs/1905.12006); builds on `Konidaris et al. 2018` already surveyed under Phase K.4).
  - *Setting difference:* Portability in James et al. transfers across tasks sharing an underlying robotic/spatial egocentric sensorimotor interface, whereas K.6 transfers a purely non-spatial counting concept (World A) into a spatial grid world with entangled visual perception and physical decoys (World B), requiring alignment between World A's primitive `+1` and World B's multi-step pick-verify-deposit option.
  - *Project hypothesis [derived, hypothesis]:* Separating the abstract counting schema (successor/predecessor/zero-test) from domain-specific grounding (which event or option triggers `+1`/`-1`/`+0`) is the minimal portable structure needed for cross-world transfer.

- **Developmental abstraction principle for counting (`Gelman & Gallistel 1978`) [familiar]:**
  - *Classical principle:* Human counting obeys five principles—one-to-one correspondence, stable order, cardinality, order-irrelevance, and the *abstraction principle* (any collection of heterogeneous objects, physical actions, or mental events can be counted with the same successor procedure).
  - *Project hypothesis [derived, hypothesis]:* Testing transfer from abstract item tallying (World A) to both *action counting* (World B1 map following, `±n` steps) and *filtered multi-step object deposits* (World B2 opaque box filling) directly operationalizes the abstraction and one-to-one correspondence principles, while decoy interruptions (failed pickup, heavy-decoy drop, walking) test that non-qualifying events map cleanly to `+0`.

- **Baselines, cheaper alternatives, and known failure modes [derived]:**
  - *Stage 1 world-validation baselines (pre-agent-design):* (1) **Coordinate-displacement policy** in World B1 (must fail once absolute coordinates are removed); (2) **Inventory-difference policy** in World B2 (must fail once out-of-view candidate replenishment prevents room-depletion counting); (3) **Fixed-horizon / open-loop baseline** across A, B1, and B2.
  - *Stage 2 same-architecture transfer controls (post-agent-design):* (1) **Counter-parameter-reset ablation** (intact World-A checkpoint vs. copy with only the learned count-state/update parameters reset, isolating counting reuse from prompt/`done`/feature warm-start); (2) **Frozen-counter reuse arm** during World B evaluation; (3) **Appearance-off control** in World B2.
  - *Known failure modes:* (1) *Shortcut exploitation* (coordinate subtraction in B1 or room-depletion counting in B2); (2) *Length-generalization collapse* (memorizing $n \in \{1, 2, 3\}$ as flat categories instead of successor transitions, failing on $n \in \{4, 5\}$); (3) *No cancellation* (separate `+1`-only and `-1`-only routines that fail interleaved `+1/-1` return-to-zero trajectories); (4) *Double-counting / mis-counting distractors* (incrementing on floor drops, rejected deliveries, failed pickups, or heavy decoys); (5) *Omitted `done` / timeout masking* (declining to stop to avoid under-/over-fill counts); (6) *K.5 curiosity compute blowup* (`~52M` edge checks across 4 seeds in K.5) worsening in multi-item rooms if counterfactual search is not bounded or pre-filtered.


## Phase K.7 pre-design: cross-situational word learning, grounded compositional instruction following, and fast-mapping (2026-12-09)

Search date `2026-12-09`. Queries: `"cross-situational" word learning Siskind 1996 Yu Smith 2007 primary paper URL`; `gSCAN Ruis 2020 BabyAI Chevalier-Boisvert 2019 SCAN Lake Baroni 2018 arxiv URL`; `"Artzi" "Zettlemoyer" 2013 "Weakly Supervised Learning of Semantic Parsers" ACL URL`; `Hill Lampinen Schneider 2020 "Environmental Drivers of Systematicity" arxiv URL`. Claims verified from search-returned abstracts/bibliographic summaries are tagged **[abstract]**; architectural implications are **[derived, hypothesis]**.

- **Cross-situational word learning (`Siskind 1996`; `Yu & Smith 2007`) [abstract]:**
  - *Demonstrated:* `Siskind (1996)` formulated a computational framework for inferring word-to-meaning mappings from utterances paired with ambiguous sets of candidate conceptual representations across situations ([DOI: 10.1016/S0010-0277(96)00728-7](https://doi.org/10.1016/S0010-0277(96)00728-7)). `Yu & Smith (2007)` showed experimentally that human learners rapidly acquire word-referent mappings under high within-trial ambiguity by tracking cross-situational co-occurrence statistics ([DOI: 10.1111/j.1467-9280.2007.01915.x](https://doi.org/10.1111/j.1467-9280.2007.01915.x)).
  - *Setting difference:* Both focus primarily on lexical-referential ambiguity (word $\leftrightarrow$ concept) rather than jointly inducing order-sensitive syntactic composition (`then`, `after`, `not`, count attachment) on top of an embodied RL/planning agent with visual/tactile probes and internal counting.
  - *Project hypothesis [derived, hypothesis]:* Pairing opaque token sequences with goals the K.5/K.6 agent can already solve (joint-attention scaffolding) yields clean cross-situational `(tokens, realized_event_structure)` evidence, enabling lexical grounding without dictionaries and setting up structural composition learning.

- **Weakly supervised grounded semantic parsing (`Artzi & Zettlemoyer 2013`) [abstract]:**
  - *Demonstrated:* Showed that Combinatory Categorial Grammar (CCG) semantic parsers mapping natural-language navigation instructions to executable actions can be learned from weak execution-validation feedback (final world state / task completion) without gold parse trees ([ACL Anthology Q13-1005](https://aclanthology.org/Q13-1005/)).
  - *Setting difference:* Relies on English strings, a predefined CCG syntactic-category formalism, and seeded lexical/template priors, whereas K.7 enforces strict language independence (opaque `int64` token IDs, zero strings inside the core) and tests flipped phrase-order grammars (`World L3a`) without hardcoded grammar templates.
  - *Project hypothesis [derived, hypothesis]:* Combining joint-attention goal scaffolding (Phase T1) with weak execution feedback (Phase T2) avoids the cold-start credit-assignment bottleneck of pure sparse-reward instruction learning while keeping the core free of hand-engineered linguistic rules.

- **Systematic compositional generalization and grounded instruction benchmarks (`Lake & Baroni 2018`, `SCAN`; `Ruis et al. 2020`, `gSCAN`; `Chevalier-Boisvert et al. 2019`, `BabyAI`) [abstract]:**
  - *Demonstrated:* `SCAN` ([arXiv:1711.00350](https://arxiv.org/abs/1711.00350)) demonstrated that seq2seq RNNs fail systematic compositional generalization (e.g. composing a newly learned primitive `jump` with `twice` or `and`) despite near-perfect in-distribution accuracy. `gSCAN` ([arXiv:2003.05161](https://arxiv.org/abs/2003.05161)) extended systematic generalization testing to grounded 2D grid worlds with visual attributes and adverbial modifiers. `BabyAI` ([arXiv:1810.08272](https://arxiv.org/abs/1810.08272)) established a curriculum of grounded 2D instruction-following levels (including `then`/`after` sequencing, negation, and distractor objects) highlighting severe sample-inefficiency of standard deep RL learners.
  - *Setting difference:* `SCAN` is disembodied string-to-action transduction; `gSCAN` and `BabyAI` typically train end-to-end policies from scratch on English tokens over large demonstration/RL budgets (`10^5–10^7` steps) rather than grounding an opaque-token language sense onto pretrained, frozen visual/physical/counting skills (`K.5 + K.6`) in tens of episodes.
  - *Project hypothesis [derived, hypothesis]:* Separating the grounded language-structure module from already-acquired embodied skills (`K.5 + K.6`)—and evaluating on minimal-contrast order pairs, held-out `verb × count` / `L1 × L2` compositions, flipped-order grammars, and 1–2 shot fast-mapping—directly tests whether the relational core achieves systematicity where flat sequence-to-policy learners memorize.

- **Environmental drivers of systematicity in situated agents (`Hill et al. 2020`) [abstract]:**
  - *Demonstrated:* Situated embodiment, egocentric/rich perceptual context, and structured contrast across object-action episodes significantly improve compositional generalization and fast-mapping in grounded agents compared to disembodied or impoverished setups ([arXiv:1910.00571](https://arxiv.org/abs/1910.00571)).
  - *Setting difference:* Uses end-to-end neural agents in 3D Unity rooms with large-scale RL training rather than a `< 5 MB` language-independent relational core with explicit frozen-skill reuse and raw binary checkpoints.
  - *Project hypothesis [derived, hypothesis]:* Grounding opaque language tokens alongside K.5's active physical/visual probes and K.6's internal counter provides rich, low-ambiguity behavioral signatures that make compositional binding and 1–2 shot fast-mapping feasible on small episode budgets.

- **Baselines, cheaper alternatives, and known failure modes [derived]:**
  - *Stage 0 oracle validation (pre-parser):* Run the frozen K.5/K.6 executor with evaluator-generated numeric goals on all L1 ordered-event fixtures and all L2 `(shape × load)` targets (`light key`, `heavy key`, `light ball`, `heavy ball`) to separate controller limits from language failures.
  - *Stage 1 world-validation baselines (pre-agent-design):* (1) **Bag-of-words / multiset baseline** (must score `0.0` both-correct pair accuracy on deterministic minimal-contrast pairs with identical initial observations and disjoint accepted traces); (2) **Strong ordered template baseline** keyed on `(length, pad_mask, connective_position, token_at_offset)` (must fail cross-context constituent holdouts and `L1 × L2` recombination); (3) **Whole-phrase memorizer** (must fail held-out compositions and L3b fast-mapping).
  - *Stage 2 same-architecture controls (post-agent-design):* (1) **Frozen-K.5/K.6-skills arm** (verifies zero parameter drift on embodied skills); (2) **T1 supervision-regime comparison** (trajectory-grounded T1 vs. goal-spec-only T1 vs. no-scaffolding T1); (3) **Structure-reset control** before L3b fast-mapping (interpreted alongside familiar-command retention); (4) **Zero-shot pre-update and familiar-word retention checks** in L3b.
  - *Known failure modes:* (1) *Bag-of-words cheating* (when instruction classes are separable by token presence or when positive phrases already uniquely determine referents despite `not`); (2) *Ordered-template shortcutting* (keying on length, padding, and connective offset, defeated by cross-context constituent holdouts); (3) *Goal-graph leakage in T1* (passing `ctrl_goal` directly to the language learner instead of only to the controller); (4) *Coincidental final-state passing* (scoring L1 by final pose rather than ordered task events); (5) *Lexical-structural entanglement* (failing L3b counterbalanced 1–2 shot fast-mapping or overwriting familiar words); (6) *Conflating numeral recombination with numerical extrapolation* (`put 3` recombines a known numeral across tasks, whereas extrapolation requires testing beyond the trained counting range).


## Phase K.8 pre-design: replaceable syntactic frontends (`Numeric ParseSlate`), recursive discourse execution, and grounded ambiguity resolution (2026-12-10)

Search date `2026-12-10`. Queries: `"Universal Dependencies" Nivre 2020 LREC "Deep Biaffine Attention for Neural Dependency Parsing" Dozat Manning 2017 arxiv URL`; `"Abstract Meaning Representation for Sembanking" Banarescu 2013 ACL URL "Understanding Natural Language Commands for Robotic Navigation" Tellex 2011 AAAI URL`. Claims verified from search-returned abstracts/bibliographic summaries are tagged **[abstract]**; architectural implications are **[derived, hypothesis]**.

- **Deep biaffine dependency parsing (`Dozat & Manning 2017`) [abstract]:**
  - *Demonstrated:* Biaffine attention over recurrent representations yields accurate, compact syntactic dependency trees (heads and dependency relations) trained strictly on treebanks ([arXiv:1611.01734](https://arxiv.org/abs/1611.01734)).
  - *Setting difference:* Outputs surface dependency trees over strings; does not ground lemmas to embodied robot/grid actions, count registers, or physical affordances.
  - *Project hypothesis [derived, hypothesis]:* Wrapping a frozen non-LLM syntactic frontend (`ReadingSense v1`, `spacy-en-sm-syntax`) behind a fixed-rank `Numeric ParseSlate` perimeter (`mentions`, `frames`, `discourse_edges`, `parse_alts`) keeps zero parser hidden vectors in core memory, enabling zero-drift upgrades to stronger or custom-trained parsers while keeping all grounding and reasoning inside `src/phase_k8_core/`.

- **Abstract Meaning Representation (`Banarescu et al. 2013`) [abstract]:**
  - *Demonstrated:* Represents sentence meaning as rooted, directed, acyclic predicate-argument graphs abstracting away surface syntactic variations ([ACL Anthology W13-2322](https://aclanthology.org/W13-2322/)).
  - *Setting difference:* Standard AMR parsers use English PropBank rolesets and large pretrained sequence backbones; K.8 enforces opaque numeric lemma/role IDs and nonce-word invariance.
  - *Project hypothesis [derived, hypothesis]:* Reserving `role_id` on `frames` and `coref_group` on `mentions` inside `Numeric ParseSlate` (zeroed when unused by `v1`) ensures a future AMR/SRL or larger custom-trained frontend drops in with zero breaking schema changes and `0.0` drift on existing core memories.

- **Grounded hierarchical language for robotics (`Tellex et al. 2011`) [abstract]:**
  - *Demonstrated:* Generalized Grounding Graphs (`G^3`) dynamically instantiate a factor graph isomorphic to a command's hierarchical syntactic parse tree to ground spatial relations, objects, and multi-step actions in physical environments ([AAAI 2011](https://ojs.aaai.org/index.php/AAAI/article/view/7979)).
  - *Setting difference:* Assumes fixed English spatial-preposition lexicons and pre-built domain perception/planning pipelines; K.8 learns uninterpreted opaque lemma groundings from raw step traces over frozen K.5 + K.6 checkpoints, tests zero-shot `k = 1, 2 -> 3, 4` length extrapolation and nested `then`/`after` precedence, and isolates curriculum ordering under pure pass/fail feedback.
  - *Project hypothesis [derived, hypothesis]:* Recursive tree-structured execution over `Numeric ParseSlate`'s `discourse_edges` generalizes zero-shot to unseen chain lengths (`k = 3, 4`) and nested precedence where K.7's fixed `len = 2 / 5` frame parser fails, while `parse_alts` + embodied affordance checking resolves syntactic ambiguity that top-1-parse-blind baselines miss.

- **Baselines, cheaper alternatives, and known failure modes [derived]:**
  - *Stage 1 world-validation baselines (pre-agent-design):* (1) **`k7_fixed_frame_baseline`** (must fail `k = 3, 4` length extrapolation and nested precedence); (2) **`bag_of_frames_baseline`** (must score `0.000` both-correct on nested precedence pairs and relational pairs); (3) **`top1_parse_blind_baseline`** (must fail embodied `parse_alts` disambiguation).
  - *Stage 2 controls:* (1) Frozen K.5 + K.6 parameter drift checks (`max |Δθ_k5| = 0.0`, `max |Δθ_cnt| = 0.0`); (2) Isolated curriculum-order ablation (`feedback_ordered` vs. `feedback_shuffled` vs. `feedback_reversed` under identical retry budget and proposal ranking); (3) Raw-trace vs. structured-summary comparison on R2; (4) Real `ReadingSense v1` English vs. nonce-word invariance check.
  - *Known failure modes:* (1) *Global grammar-switch collapse* (failing when `then` and `after` coexist in the same language); (2) *Fixed-depth/length overfitting* (failing `k = 3, 4` extrapolation); (3) *Blind top-1 parse execution* (failing low-margin syntactic ambiguity); (4) *Outcome-summary leakage* (passing simulator `hidden_box_count` instead of deriving count from raw traces via frozen K.6 counter); (5) *Frontend-coupled memory drift* (storing parser hidden vectors instead of opaque lemma handles).
