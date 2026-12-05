# Phase K.3 contract

**Frozen 2026-12-05.** Core `src/phase_k3_core/` SHA-256 `3896dec7ccb739f720ad7f992640a691b3179978f7dff37dc642deed05f1d8dd`, recorded in the [runner](../experiments/phase_k3_contract.py). At freeze, G1–G5 passed on gate seed 791 (G5 coupled planning call 4.20 ms against the 5 ms limit) and all 14 development tests passed.

**Latency waiver (user ruling, 2026-12-05).** The user closed K.3 with the instruction that the system should solve the tasks and that latency does not matter. The freeze precondition S1 P95 < 9.0 ms was therefore waived and not rechecked on the final core. B8 is still computed and reported, but it does not count toward the K.3 verdict. The waiver applies only to closing K.3 and does not carry over to later phases. The runner's startup gate still includes G5's 5 ms planning-call check, unchanged from the specification.

The development results table predates the final core. The four development seeds were not rerun after the last core changes.

The user approved the six implementation decisions below on 2026-12-04. The five architectural gates, ten outcome bars, and seed boundaries are defined in the [K.3 specification](phase-k3-spec.md). Development evidence is recorded in the [K.3 development results](phase-k3-dev-results.md).

## Protocol

Development uses seeds 791–794. The architecture fixtures use seed 791. The smoke run uses seed 795 on the clean, SHA-256-locked implementation. Confirmation seeds 796–800 require separate approval. The runner verifies the historical core hashes, including K.2, before starting. Record the K.3 core hash here and in the runner at freeze.

The full arm runs S1 → N1a → N2 → R1a → R1b → R1c → R2a → R2b → R3a → R3b → R3c in one agent. Episode counts are 10, 10, 8, 12, 18, 10, 12, 12, 12, 12, and 16, respectively. R4 adds 44 frozen retention episodes over seven stages. A separate 12-episode R2b probe reloads the post-R1c state for every episode. R2b live first and repeat exposures are scored separately. The zero-training arm evaluates N2 from the post-N1a state and R2a and R2b from the post-R1c state. The runner checks hashes of the learned PI06 buffers before and after every zero-training stage. The audit removes the reserved scratch scope and excludes PRNG progress and execution counters. It checks the remaining kinematics, canonical tables, neural state, replay, causal registry, prompt state and persistent overrides. Midstream resume compares continued learning from the R3a episode-six boundary.

The [runner](../experiments/phase_k3_contract.py) defines the 16 arms and their stage coverage in `ARM_CONFIG` and `ARM_PLAN`. The frontiers are the relational-matrix core, matched numeric MLP, and symbolic tabular planner. The single-factor interventions cover analogy, hindsight slicing, prompt grounding, setter confirmation, overrides, sweeping, and the two consolidation mechanisms. The other comparisons cover cold starts, zero training, LRTA*, destructive updates, and untrained weights. A failed episode contributes twice its step budget to PAR-2. Episode and domain windows follow §5.3 of the specification.

## Approved implementation decisions

| Decision | Effect on the interpretation |
| --- | --- |
| R1b teaching episodes have three prompt trials. Episode success is reward on the final trial. | The 18 teaching episodes provide up to 54 prompt trials. Trial exposure and episode success use different denominators. |
| The third `acts` column marks terminal actions. | The perimeter exposes whether an action commits a trial or episode. Non-terminal partner interactions can also have arity two. |
| Relational worlds are location-free. | Executability of a partner interaction is independent of the focal node. The fixtures do not establish location-dependent partner binding. |
| Open interaction loci are considered in the second exploration pass. | Entity-linked interaction candidates get priority over empty-space attempts. |
| The canonical bank has eight entries. Role C covers the first four (`CE = 4`). | Report Role C coverage with retention results. The audited parameter counts are 21,749 and 22,429, a 3.13% difference. |
| The G2 audit explicitly permits `BF_ID = 2.50`. | This is the precommitted log Bayes-factor threshold. Its numeric value coincides with a task payout. |

The R2a generator shares the role-defining attribute pair with the source for each recombinant and draws new color and action codes. The neural partner mapper combines cosine similarity with the fraction of shared attribute codes (intersection size divided by the geometric mean of the set sizes). Within a compatible coordinate dimension it gives priority to exact attribute overlap among eligible partners. The tabular arm uses exact prototype hashes. The specification describes operator-response norms for role ranking. The run receipts reflect the implemented mapper.

## Prior work

The alignment is FAQ-inspired operator graph matching with a Procrustes frame fit. ULTRA motivates the incidence representation. Observational symmetries leave some mappings ambiguous until an observation separates them. Independent role lookup and no analogy provide cheaper comparisons.

The prompt module uses cross-situational co-occurrence and ordered target–anchor accumulation. Cross-trial evidence predicts recovery of identifiable token mappings. Mutual-neighbor role reversal tests a further ordering claim while holding the token multiset constant. The tabular log-likelihood-ratio arm tests a cheaper estimator.

The hindsight module uses backward relevance slicing on achieved subgoals. Sparse success makes successful-only updates data-poor. Co-occurrence in a sliced trace can still be explained by elapsed time, so the setter test uses matched-delay controls and a one-sided beta-binomial Bayes factor. Controls with too little evidence remain unresolved. The retrospective and observational ablations test these distinct contributions.

Bounded weighted A* and incremental backward propagation correspond to heuristic search and prioritized sweeping. LRTA* is a cheaper real-time comparison. The two bypass fixtures directly test the lower bound when the crossing is optional or required. The experiment measures whether these components improve opaque-ID continual transfer and retention at the stated budgets. See the [shared K.3 source review](prior-work.md#phase-k3-alignment-grounding-and-interventional-controls).

## Computation and storage

| Component | Implemented dimensions and cost |
| --- | --- |
| Observation and graph | At most 16 actions and 16 focal states, 3 coordinate dimensions, 8 active entities, and 16 attribute pairs per entity. Grouping and sorting observation and spatial rows costs conservatively O((n + f + m + A) log(n + f + m + A)) for n entities, f attribute rows, m edges and A actions. Workspace is linear in input rows plus padded entity descriptors. A discrete transition graph has at most MA edges and uses O(MA) predecessor storage. |
| Alignment | Up to 8 canonical entries and 16 scopes. Soft alignment uses 8 alternations with 12 Sinkhorn iterations. Each candidate soft match costs O(8 × (JA³ + d³ + n_obs AM(d + 1) + 12(A² + M²))) for J = 6 incidence channels, n_obs observed transitions and coordinate width d. The exact spatial filter retains up to 128 rows per scope. Report all bank candidates and failed alignments in selection cost. The exact rank filter stores up to 64 rows per scope. Two-sided feasibility stores offsets and lengths in O(M²) per row. |
| Causal update | Trajectory capacity 256. Backward slicing visits at most T rows and costs O(T E) for E active entities. The context bank has 128 contexts with 24 attempts each, 32 setter rows, 8 setter bits, and 64 canonical interaction rows. The guard scan reads bounded attempt rows and the beta-binomial log Bayes-factor sum costs O(n₀ + 1) per decision. Each arm budgets 4 active and 4 matched-delay control trials. |
| Prompt and Role A | Width D = 32, rank H = 8, two branches, prompt lengths up to 12, 128 token and descriptor slots, 64 prompt replay entries, and 256 V1 replay rows. Ordered prompt spans cost O(LD). Dense operator application costs O(HD² + nD² + m_adj D) for an operator mixture, n candidates and m_adj directed neighbor pairs. A Role A batch of r rows costs O(rHD² + P) including dense parameter updates. The tabular prompt lookup costs O(L(n + m_adj)Fₑ) for Fₑ attributes per candidate. |
| Inference | A* allows up to 96 expansions in batches of 24, with 1,024 nodes and 2,048 open-addressed hash cells. Expected hash lookup is O(1) at bounded load, with worst-case linear probing. Expanding a batch of b nodes can generate O(bA) successors and inspect O(bAE) entity slots. The barrier heuristic adds O(bE²) for up to E barriers and E candidate keys. The search and its 4,096-node expansion memo use O((1,024 + 4,096A)(d + E(d + 1))) numeric cells plus hash and candidate arrays. Sweep budgets 16 pops per step with 4,096 slots. Value DP costs O(BMA) with horizon B and the modeled state and action counts M and A. |
| Consolidation and reward | Role C uses 400 Adam steps at learning rate 0.02 for a canonical entry. Episode consolidation uses up to 40 Adam steps. Contact replay holds 64 rows per scope and samples up to four rows per represented slot from each previous scope, with 64 slots. Retention uses 200 sequences per tested hop length (4–6). Ridge regression uses six value features and regularization 0.01. Dense fitting costs O(rp² + p³) for r reward rows and p features. Record episode-end training, replay, and consolidation costs separately from select and observe latency. |
| World construction | The perimeter solves layout optima by an exact breadth-first search over poses, carried items, item positions, and door states. For V reachable factored states and A actions it takes O(VA) transition evaluations and O(V) retained states, capped at 200,000 visited states per grid search. Regenerated candidates contribute to total construction cost. |

PI06 stores typed numeric arrays and a binary header. It includes parameters, Adam and consolidation state, replay, prompt statistics, causal attempts, overrides, reward statistics and canonical tables. The [runner](../experiments/phase_k3_contract.py) reports component bytes and the exact serialized total for each arm. Search nodes, sweep workspace, and episode traces are temporary. Numeric arrays and numeric coordinates represent core entities, roles and transitions. G1 audits the source and the checkpoint envelope.

Use six workers and one numeric thread per worker for the latency and wall-time bars. A step timing includes online selection and observation, including allocation and online learning. Per-episode training, layout generation and serialization contribute to total run cost. Record the scientific JSON, runtime JSON, and development ledger separately. Frontier comparisons use episode exposure, PAR-2, CPU time, latency and persistent bytes. At Q deployments, the accounted cost is construction + selection + training + Q × inference. Historical costs are included only where the frozen artifacts recorded them.

## Development candidate scored on 791–794

Both neural arms fit token-to-attribute affinities from the same atomic replay feedback. Each possible attribute distributes one unit of mass uniformly across candidates and one additional unit to each matching candidate before normalization. A rewarded choice contributes its log probability and a failed choice contributes the log probability of its complement. Centering each attribute's log likelihood across atomic trials discounts features common to every prompt. The token table fits these normalized hypotheses alongside the scene loss. This auxiliary update uses a fixed target embedding during each gradient step. The matrix head scores individual token–attribute matches with a sigmoid of their shared-basis bilinear score and takes the best match per token. Ordered neighbor evidence applies when a candidate pivot has more informative tokens on both sides. These are implementation choices subject to freeze review.

For replay length R, candidates n, attributes per candidate F, distinct replay attributes C, token capacity V and prompt length L, the lexical target construction uses O(RnF log(RnF) + RnC + RLV + RVC) time and O(RnF + RnC + RLV + VC) temporary cells. Each auxiliary update takes O(VCD) time. Per-scene matrix inference uses O(HD² + nFD² + LnFD + n²) time after feature hashing and O(nFD + LnF + n²) temporary cells. Neither the posterior nor its workspace adds checkpoint buffers.

Source and transfer dimensions must agree for partner-role mapping. Kinematic exploration and snapshot creation share the same empirical/in-place closure predicate. Role-guided interaction search ends after mapping every canonical acquire and set column. Successful guarded sets train V1 against all registered prototypes with disjoint observed attributes, excluding the carried and resulting prototypes. With K registered prototypes the scan adds O(K F²) time per successful set for bounded attribute-set comparison. The R2a assessment binds the grid guard to the R1a canonical entry and checks relational columns in the R1c reference frame.

## Execution

Use the cost ledger to run a single development seed.

```bash
.venv/bin/python -m experiments.k3_cost_ledger --label all-arms-dev --seeds 791 -- \
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv/bin/python experiments/phase_k3_contract.py --mode dev --workers 6 \
  --seed 791 --out runs/phase_k3_dev/791
```

Freeze requires passing G1–G5 and S1 P95 below 9.0 ms on development. The smoke command and report paths are specified in §6 of the [K.3 specification](phase-k3-spec.md). Smoke results trigger human review before confirmation.
