"""Phase I.1 Continual Vocabulary-Expansion Core (`src/phase_i_core/`).

Zero-`z_ctx`, single-`UnifiedBeliefPlanner` continual core implementing
`docs/phase-i1-design.md`:
  - `StreamScopeDetector`, `BoundedBOCPDTracker`, `RoleSignature`, `RoleAligner`
  - Dual-backend `PhaseISubstrate` (`"views3"` vs. `"simple_mlp"`), `BeliefSlotState`,
    `RelationalNeighborhoodPooler`, `PI01` binary persistence (`< 5 MiB`)
  - `ConceptInventor` (`V1`), `LatentStateInventor` (`V2`), `SkillLibrary` (`V3`)
  - Single `UnifiedBeliefPlanner`, `ResidualAndRoleExplorer`, `CrossSituationalPromptGrounder`
  - `PhaseICoreConfig`, `PhaseICoreAgent`
"""

from .agent import PhaseICoreAgent, PhaseICoreConfig
from .concept_inventor import ConceptInventor, RolePredicateSpec
from .explorer import ResidualAndRoleExplorer
from .grounder import CrossSituationalPromptGrounder, GroundedPromptCandidate
from .latent_state_inventor import (
    LatentCausalMotif,
    LatentStateInventor,
    LatentVarSpec,
    beta_binomial_log_bf10,
)
from .planner import UnifiedBeliefPlanner
from .role_aligner import (
    BoundedBOCPDTracker,
    RoleAligner,
    RoleSignature,
    StreamScopeDetector,
    StreamSymbolTable,
)
from .skill_library import DeclarativeSkillSpec, SkillLibrary
from .substrate import (
    BeliefSlotState,
    HyperoctahedralBelief,
    NoisySensoryScrambler,
    PERSISTENT_BUDGET_BYTES,
    PI01_MAGIC,
    PhaseISubstrate,
    PhaseISubstrateConfig,
    RelationalNeighborhoodPooler,
)

__all__ = [
    "BeliefSlotState",
    "BoundedBOCPDTracker",
    "ConceptInventor",
    "CrossSituationalPromptGrounder",
    "DeclarativeSkillSpec",
    "GroundedPromptCandidate",
    "HyperoctahedralBelief",
    "LatentCausalMotif",
    "LatentStateInventor",
    "LatentVarSpec",
    "NoisySensoryScrambler",
    "PERSISTENT_BUDGET_BYTES",
    "PI01_MAGIC",
    "PhaseICoreAgent",
    "PhaseICoreConfig",
    "PhaseISubstrate",
    "PhaseISubstrateConfig",
    "RelationalNeighborhoodPooler",
    "ResidualAndRoleExplorer",
    "RoleAligner",
    "RolePredicateSpec",
    "RoleSignature",
    "SkillLibrary",
    "StreamScopeDetector",
    "StreamSymbolTable",
    "UnifiedBeliefPlanner",
    "beta_binomial_log_bf10",
]
