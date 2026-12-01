"""Phase H-Op Trained Operator Core (`src/trained_core/`).

Built directly on `DynamicViews3Core` (`experiments/phase_f_core.py`) with:
  - §2.1: Typed slot state, bias-corrected `(w_change, q_assign, s_surprise)` perceptual
          filter, online + replay training of `DynamicViews3Core`, conditioned affine
          transition decoder, Laplace-ridge applicability uncertainty, and `DAVI` distance head;
  - §2.2: Unsupervised meta-relation discovery (`inverse`, `symmetric`, `subsumption`,
          `composition`, `transitive`, Yoneda typing, and $B_m$ hyperoctahedral frame belief);
  - §2.3: Closed `L_pin` pre-image composition, protected `s_start` links, conservative
          reset-then-shift threat envelopes, and correlated $K^2$ neural rollout tubes;
  - §2.4: Two-part epistemic exploration (`pi_prep o [a_probe]`) & pre-action prompt grounding.
"""

from __future__ import annotations

from src.general_core.audit import audit_adapter_file, compute_core_sha256
from src.general_core.types import ActionCall, GoalLiteral, RelState, RelStateScrambler

from .agent import TrainedCoreConfig, TrainedOperatorAgent
from .explorer import TwoPartEpistemicExplorer
from .grounder import GroundedPromptCandidate, PreActionPromptGrounder
from .meta_relations import (
    DiscoveredMetaRelation,
    HyperoctahedralBelief,
    MetaRelationEngine,
)
from .planner import (
    ConstraintBundle,
    DiffBox,
    IntervalStepOp,
    LinearHalfSpace,
    SimplexCapacity,
    TolerancePin,
    TrainedOperatorPlanner,
    TubeRolloutResult,
    affine_preimage_halfspace,
    check_halfspace_satisfaction,
    evaluate_conservative_threat_envelope,
    holder_robust_margin,
    propagate_correlated_tube,
    resolve_reset_shift_ordering,
)
from .substrate import (
    PERSISTENT_BUDGET_BYTES,
    DistanceMLP,
    NoisySensoryScrambler,
    OperatorModeSlot,
    OperatorSubstrate,
    PerceptualThreeSignalFilter,
    SlotState,
    SubstrateConfig,
    ThreeSignalOutput,
)

__all__ = [
    "ActionCall",
    "GoalLiteral",
    "RelState",
    "RelStateScrambler",
    "NoisySensoryScrambler",
    "audit_adapter_file",
    "compute_core_sha256",
    "PERSISTENT_BUDGET_BYTES",
    "SubstrateConfig",
    "SlotState",
    "ThreeSignalOutput",
    "PerceptualThreeSignalFilter",
    "DistanceMLP",
    "OperatorModeSlot",
    "OperatorSubstrate",
    "DiscoveredMetaRelation",
    "HyperoctahedralBelief",
    "MetaRelationEngine",
    "LinearHalfSpace",
    "DiffBox",
    "TolerancePin",
    "SimplexCapacity",
    "ConstraintBundle",
    "IntervalStepOp",
    "TubeRolloutResult",
    "holder_robust_margin",
    "check_halfspace_satisfaction",
    "affine_preimage_halfspace",
    "evaluate_conservative_threat_envelope",
    "resolve_reset_shift_ordering",
    "propagate_correlated_tube",
    "TrainedOperatorPlanner",
    "TwoPartEpistemicExplorer",
    "GroundedPromptCandidate",
    "PreActionPromptGrounder",
    "TrainedCoreConfig",
    "TrainedOperatorAgent",
]
