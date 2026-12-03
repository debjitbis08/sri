"""Phase I.2 Causal Compositional Constructor Core (`src/phase_i2_core/`).

Zero-`z_ctx`, domain-ID-free, zero-`skill_kind` continual core implementing
`docs/phase-i2-design.md`:
  - `StreamScopeDetector`, `BoundedBOCPDTracker`, `RoleSignature`, `RoleAligner`
  - Dual-backend `PhaseI2Substrate` (`"views3"` vs. `"simple_mlp"`), `BeliefSlotState`,
    `RelationalNeighborhoodPooler`, `PI02` binary persistence (`< 5 MiB`)
  - Contact-Gated Local SCM (`ConceptInventor`, `CausalLatentSCM`, `ProvisionalSetterCandidate`,
    `beta_binomial_log_bf_plus0`, deterministic initial-state abduction)
  - Three-State Empirical Selection Diagrams (`SelectionDiagramSpec`, `TransportEngine`)
  - `BoundedCausalConstructor` (typed `CausalProgramSpec` AST + `uint16` bytecode VM +
    trace pruning + top-down Stitch DAG synthesis)
  - Single `UnifiedBeliefPlanner` (ZERO `skill_kind` handlers + universal cut-set dead-end gate)
  - Two-Stage L2 `InterventionalExplorer`, `CrossSituationalPromptGrounder`
  - `PhaseI2CoreConfig`, `PhaseI2CoreAgent`
"""

from .agent import PhaseI2CoreAgent, PhaseI2CoreConfig
from .constructor import (
    AchieveSubgoal,
    BoundedCausalConstructor,
    BoundedRepeat,
    CausalProgramSpec,
    CompiledBytecode,
    GoalTemplate,
    Guard,
    GuardAtom,
    GuardExpr,
    InvokeModule,
    PlanBudget,
    PrimCall,
    RoleParam,
    Seq,
    compile_bytecode,
    compute_call_depth,
    count_ast_nodes,
)
from .explorer import InterventionalExplorer
from .grounder import CrossSituationalPromptGrounder, GroundedPromptCandidate
from .planner import UnifiedBeliefPlanner
from .role_aligner import (
    BoundedBOCPDTracker,
    RoleAligner,
    RoleSignature,
    StreamScopeDetector,
    StreamSymbolTable,
)
from .scm import (
    ActiveSetterTrial,
    CausalLatentSCM,
    ConceptInventor,
    LatentCausalMotif,
    LatentVarSpec,
    ProvisionalSetterCandidate,
    RolePredicateSpec,
    beta_binomial_log_bf10,
    beta_binomial_log_bf_plus0,
    eval_v1_predicate,
)
from .substrate import (
    BeliefSlotState,
    HyperoctahedralBelief,
    NoisySensoryScrambler,
    PERSISTENT_BUDGET_BYTES,
    PI02_MAGIC,
    PhaseI2Substrate,
    PhaseI2SubstrateConfig,
    RelationalNeighborhoodPooler,
)
from .transport import (
    ALL_LOCI,
    LOCUS_ATTACH_RELEASE,
    LOCUS_OP_PRECOND_SET,
    LOCUS_OP_SIDE_EFFECT,
    LOCUS_PRIOR_P0,
    LOCUS_SETTER_BINDING,
    LOCUS_WITNESS_CHANNEL,
    SelectionDiagramSpec,
    TransportEngine,
    two_sided_beta_binomial_log_bf10,
)

__all__ = [
    "ALL_LOCI",
    "AchieveSubgoal",
    "ActiveSetterTrial",
    "BeliefSlotState",
    "BoundedBOCPDTracker",
    "BoundedCausalConstructor",
    "BoundedRepeat",
    "CausalLatentSCM",
    "CausalProgramSpec",
    "CompiledBytecode",
    "ConceptInventor",
    "CrossSituationalPromptGrounder",
    "GoalTemplate",
    "GroundedPromptCandidate",
    "Guard",
    "GuardAtom",
    "GuardExpr",
    "HyperoctahedralBelief",
    "InterventionalExplorer",
    "InvokeModule",
    "LOCUS_ATTACH_RELEASE",
    "LOCUS_OP_PRECOND_SET",
    "LOCUS_OP_SIDE_EFFECT",
    "LOCUS_PRIOR_P0",
    "LOCUS_SETTER_BINDING",
    "LOCUS_WITNESS_CHANNEL",
    "LatentCausalMotif",
    "LatentVarSpec",
    "NoisySensoryScrambler",
    "PERSISTENT_BUDGET_BYTES",
    "PI02_MAGIC",
    "PhaseI2CoreAgent",
    "PhaseI2CoreConfig",
    "PhaseI2Substrate",
    "PhaseI2SubstrateConfig",
    "PlanBudget",
    "PrimCall",
    "ProvisionalSetterCandidate",
    "RelationalNeighborhoodPooler",
    "RoleAligner",
    "RoleParam",
    "RolePredicateSpec",
    "RoleSignature",
    "SelectionDiagramSpec",
    "Seq",
    "StreamScopeDetector",
    "StreamSymbolTable",
    "TransportEngine",
    "UnifiedBeliefPlanner",
    "beta_binomial_log_bf10",
    "beta_binomial_log_bf_plus0",
    "compile_bytecode",
    "compute_call_depth",
    "count_ast_nodes",
    "eval_v1_predicate",
    "two_sided_beta_binomial_log_bf10",
]
