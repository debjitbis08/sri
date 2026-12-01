"""Phase H Frozen-Core Small General Intelligence (`src/general_core/`)."""

from .agent import CoreConfig, GeneralCoreAgent, PERSISTENT_BUDGET_BYTES
from .audit import audit_adapter_file, compute_core_sha256
from .grounder import CrossSituationalGoalGrounder
from .inducer import (
    EffectSchema,
    EpisodicBindingCell,
    EpisodicParamSchema,
    Literal,
    ModeRuleCell,
    OrthogonalRuleAndGoalInducer,
    RuleHypothesis,
)
from .planner import CausalLinkAndWavefrontPlanner
from .prober import VersionSpaceActiveProber
from .types import (
    ActionCall,
    EpistemicStatus,
    GoalLiteral,
    RelState,
    RelStateScrambler,
    Scope,
    augment_coord_relations,
)
from .yoneda import YonedaTypeProfiler

__all__ = [
    "ActionCall",
    "CausalLinkAndWavefrontPlanner",
    "CoreConfig",
    "CrossSituationalGoalGrounder",
    "EffectSchema",
    "EpisodicBindingCell",
    "EpisodicParamSchema",
    "EpistemicStatus",
    "GeneralCoreAgent",
    "GoalLiteral",
    "Literal",
    "ModeRuleCell",
    "OrthogonalRuleAndGoalInducer",
    "PERSISTENT_BUDGET_BYTES",
    "RelState",
    "RelStateScrambler",
    "RuleHypothesis",
    "Scope",
    "VersionSpaceActiveProber",
    "YonedaTypeProfiler",
    "audit_adapter_file",
    "augment_coord_relations",
    "compute_core_sha256",
]
