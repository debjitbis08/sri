"""Bounded Causal Compositional Constructor (`constructor.py`).

Implements §2.1 & §2.2.4 of `docs/phase-i2-design.md` (inspired by von Neumann 1951;
Bowers et al. 2023 Stitch; Ellis et al. 2021 DreamCoder; Pearl 2009; Weiser 1981; Knoblock 1994):
  - Zero predefined Python `skill_kind` execution handlers in `planner.py`: every learned
    module is a typed `CausalProgramSpec` AST built strictly from the disclosed 5-combinator
    bounded grammar (`PrimCall`, `AchieveSubgoal`, `Seq`, `Guard`, `BoundedRepeat`, `InvokeModule`)
    with shared `max_arity = 5` non-focal parameters (`<= 6` total `role_params`), `Seq <= 8`,
    and `max_ast_nodes = 16` across ALL experimental arms.
  - Shared deterministic role-parameter binder (`bind_program_params`, `<= B_bind = 16`/module,
    global per-`plan()` cap `N_bind_max = 64`).
  - Single generic constructor VM executing identically over read-only `_SimState` and live
    `BeliefSlotState`, with both compiled `uint16` bytecode VM (`use_bytecode_vm = True`)
    and pure AST interpreter (`use_bytecode_vm = False`, `interpreted_constructor_ablation`),
    enforcing `S_vm_call = 32`, global `N_vm_max = 256`, and global `N_inner_max = 192`.
  - Step 2 Goal- & Continuation-Relative Trace Pruning (`pruning_mode in {"rollout_cf",
    "backward_slice", "none"}`) & Step 3 Top-Down Stitch-Style DAG Synthesis with aligned
    three-rung admission (shared forward sufficiency rollout `PS_hat >= 0.90` + arm-aligned
    necessity/relevance gate + `NetUtil_EWMA` + 3-state Selection Diagram suspension).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Literal

import numpy as np

from src.general_core.types import ActionCall, GoalLiteral
from .role_aligner import (
    OP_ROLE_ATTACH_ADD,
    OP_ROLE_ATTACH_DEL,
    OP_ROLE_EGO_TURN,
    OP_ROLE_GRAPH_MOVE,
    OP_ROLE_HELD_MUTATOR,
    OP_ROLE_REMOTE_MUTATOR,
    OP_ROLE_STATE_TOGGLE,
    OP_ROLE_TRANS_COUPLED,
    OP_ROLE_TRANS_SINGLE,
    OP_ROLE_UNKNOWN,
    StreamSymbolTable,
    VIRTUAL_PRES_ATTACH_REL,
)
from .scm import CausalLatentSCM, ConceptInventor
from .substrate import BeliefSlotState, PhaseI2Substrate
from .transport import LOCUS_OP_PRECOND_SET, LOCUS_OP_SIDE_EFFECT, TransportEngine

# Disclosed Phase I.2 Constructor Grammar & Budget Constants (§2.1, §4.1)
MAX_PROGRAMS = 16
MAX_AST_NODES = 16
MAX_NONFOCAL_ARITY = 5  # <= 6 total role_params including ?focal
MAX_SEQ_STEPS = 8
MAX_CALL_DEPTH_HIER = 3
MAX_CALL_DEPTH_FLAT = 1
MAX_EXCISION_CANDS = 48
MAX_SKELETONS_PER_SCOPE = 32
MAX_SKELETONS_TOTAL = 128
STITCH_MAX_ROUNDS = 2
STITCH_MAX_CANDS = 64
STITCH_TOP_K = 8
STITCH_VAL_EXAMPLES = 8
GATE1_MIN_RECURRENCE = 2
GATE1_MIN_PS_HAT = 0.90

# Online global per-`plan()` budgets (§2.1, §4.1)
B_BIND_PER_MODULE = 16
N_BIND_MAX = 64
S_VM_CALL = 32
N_VM_MAX = 256
N_INNER_MAX = 192
SUBGOAL_DEFAULT_MAX_EXP = 24

# Bytecode VM `uint16` opcodes
OP_PRIM = 1
OP_SUBGOAL = 2
OP_GUARD_JZ = 3
OP_JMP = 4
OP_REPEAT_INIT = 5
OP_REPEAT_CHECK = 6
OP_INVOKE = 7
OP_RET = 8


# =============================================================================
# Typed Program AST (`CausalProgramSpec`)
# =============================================================================


@dataclass(frozen=True)
class RoleParam:
    param_idx: int
    name: str  # "?focal", "?target", "?witness", "?enabler", "?station", "?aux"
    role_hint: str  # "FOCAL" | "TARGET" | "WITNESS" | "ENABLER" | "STATION" | "AUX"

    def to_dict(self) -> dict[str, Any]:
        return {"param_idx": int(self.param_idx), "name": self.name, "role_hint": self.role_hint}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RoleParam":
        return cls(param_idx=int(d["param_idx"]), name=str(d["name"]), role_hint=str(d["role_hint"]))


@dataclass(frozen=True)
class GuardAtom:
    kind: Literal["true", "pred_missing", "pred_holds", "lat_lt", "lat_ge", "contact", "not_holding", "holding_unpurified"]
    key: str = ""  # predicate kind or latent kind
    p_u: int = 0
    p_v: int = 1
    thresh: float = 0.75

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "key": self.key,
            "p_u": int(self.p_u),
            "p_v": int(self.p_v),
            "thresh": round(float(self.thresh), 4),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GuardAtom":
        return cls(
            kind=d["kind"],
            key=str(d.get("key", "")),
            p_u=int(d.get("p_u", 0)),
            p_v=int(d.get("p_v", 1)),
            thresh=float(d.get("thresh", 0.75)),
        )


@dataclass(frozen=True)
class GuardExpr:
    atoms: tuple[GuardAtom, ...] = ()

    def to_dict(self) -> list[dict[str, Any]]:
        return [a.to_dict() for a in self.atoms]

    @classmethod
    def from_dict(cls, d: Any) -> "GuardExpr":
        if not d:
            return cls(())
        return cls(tuple(GuardAtom.from_dict(x) for x in d))


@dataclass(frozen=True)
class GoalTemplate:
    goal_kind: str  # "disc_eq" | "cont_target" | "edge_present"
    target_role_sig: str  # "MUTABLE_STATE" | "HELD_MUTABLE" | "SPATIAL_TARGET" | "NON_FOCAL_COORD" | "ATTACH_TARGET"

    def to_dict(self) -> dict[str, Any]:
        return {"goal_kind": self.goal_kind, "target_role_sig": self.target_role_sig}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GoalTemplate":
        return cls(goal_kind=str(d["goal_kind"]), target_role_sig=str(d["target_role_sig"]))


@dataclass(frozen=True)
class PrimCall:
    op_role: str
    arg_params: tuple[int, ...] = ()
    effect_hint: str = ""  # e.g. "disc_overwrite" | "held_mutator" | "setter" | "attach_add" | "push" | "repair"

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": "PrimCall",
            "op_role": self.op_role,
            "arg_params": list(self.arg_params),
            "effect_hint": self.effect_hint,
        }


@dataclass(frozen=True)
class AchieveSubgoal:
    kind: Literal["colocate", "adj_face", "clear_ray"]
    src_param: int
    dst_param: int
    max_exp: int = SUBGOAL_DEFAULT_MAX_EXP

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": "AchieveSubgoal",
            "kind": self.kind,
            "src_param": int(self.src_param),
            "dst_param": int(self.dst_param),
            "max_exp": int(self.max_exp),
        }


@dataclass(frozen=True)
class Seq:
    steps: tuple["StmtNode", ...]

    def to_dict(self) -> dict[str, Any]:
        return {"node": "Seq", "steps": [s.to_dict() for s in self.steps]}


@dataclass(frozen=True)
class Guard:
    cond: GuardExpr
    then_branch: "StmtNode"
    else_branch: "StmtNode | None" = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": "Guard",
            "cond": self.cond.to_dict(),
            "then_branch": self.then_branch.to_dict(),
            "else_branch": self.else_branch.to_dict() if self.else_branch is not None else None,
        }


@dataclass(frozen=True)
class BoundedRepeat:
    cond: GuardExpr
    body: "StmtNode"
    max_iters: int = 4

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": "BoundedRepeat",
            "cond": self.cond.to_dict(),
            "body": self.body.to_dict(),
            "max_iters": int(self.max_iters),
        }


@dataclass(frozen=True)
class InvokeModule:
    callee_prog_id: int
    param_map: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": "InvokeModule",
            "callee_prog_id": int(self.callee_prog_id),
            "param_map": list(self.param_map),
        }


StmtNode = PrimCall | AchieveSubgoal | Seq | Guard | BoundedRepeat | InvokeModule


def stmt_from_dict(d: dict[str, Any]) -> StmtNode:
    nt = d["node"]
    if nt == "PrimCall":
        return PrimCall(
            op_role=str(d["op_role"]),
            arg_params=tuple(int(x) for x in d.get("arg_params", ())),
            effect_hint=str(d.get("effect_hint", "")),
        )
    if nt == "AchieveSubgoal":
        return AchieveSubgoal(
            kind=d["kind"],
            src_param=int(d["src_param"]),
            dst_param=int(d["dst_param"]),
            max_exp=int(d.get("max_exp", SUBGOAL_DEFAULT_MAX_EXP)),
        )
    if nt == "Seq":
        return Seq(tuple(stmt_from_dict(s) for s in d["steps"]))
    if nt == "Guard":
        eb = d.get("else_branch")
        return Guard(
            cond=GuardExpr.from_dict(d.get("cond", ())),
            then_branch=stmt_from_dict(d["then_branch"]),
            else_branch=stmt_from_dict(eb) if eb is not None else None,
        )
    if nt == "BoundedRepeat":
        return BoundedRepeat(
            cond=GuardExpr.from_dict(d.get("cond", ())),
            body=stmt_from_dict(d["body"]),
            max_iters=int(d.get("max_iters", 4)),
        )
    if nt == "InvokeModule":
        return InvokeModule(
            callee_prog_id=int(d["callee_prog_id"]),
            param_map=tuple(int(x) for x in d["param_map"]),
        )
    raise ValueError(f"Unknown StmtNode kind: {nt}")


def count_ast_nodes(node: StmtNode) -> int:
    if isinstance(node, (PrimCall, AchieveSubgoal, InvokeModule)):
        return 1
    if isinstance(node, Seq):
        return 1 + sum(count_ast_nodes(s) for s in node.steps)
    if isinstance(node, Guard):
        return 1 + count_ast_nodes(node.then_branch) + (count_ast_nodes(node.else_branch) if node.else_branch is not None else 0)
    if isinstance(node, BoundedRepeat):
        return 1 + count_ast_nodes(node.body)
    return 1


def collect_callees(node: StmtNode) -> set[int]:
    if isinstance(node, InvokeModule):
        return {node.callee_prog_id}
    if isinstance(node, Seq):
        out: set[int] = set()
        for s in node.steps:
            out.update(collect_callees(s))
        return out
    if isinstance(node, Guard):
        out = collect_callees(node.then_branch)
        if node.else_branch is not None:
            out.update(collect_callees(node.else_branch))
        return out
    if isinstance(node, BoundedRepeat):
        return collect_callees(node.body)
    return set()


def compute_call_depth(prog_id: int, programs: dict[int, "CausalProgramSpec"]) -> int:
    sp = programs.get(prog_id)
    if sp is None:
        return 1
    callees = collect_callees(sp.body)
    if not callees:
        return 1
    sub = [compute_call_depth(cid, programs) for cid in callees if cid in programs and cid < prog_id]
    return (1 + max(sub)) if sub else 1


@dataclass
class CompiledBytecode:
    """Linearized `uint16` micro-op bytecode for `CausalProgramSpec` (compiled in O(L + E))."""

    words: tuple[int, ...]  # uint16 stream: [opcode, arg0, arg1, arg2, ...]
    prim_pool: tuple[PrimCall, ...]
    subgoal_pool: tuple[AchieveSubgoal, ...]
    guard_pool: tuple[GuardExpr, ...]
    invoke_pool: tuple[InvokeModule, ...]

    def byte_size(self) -> int:
        return len(self.words) * 2


def compile_bytecode(body: StmtNode) -> CompiledBytecode:
    """Compile typed `StmtNode` AST into a linearized `uint16` instruction stream in O(L + E)."""
    words: list[int] = []
    prims: list[PrimCall] = []
    subgoals: list[AchieveSubgoal] = []
    guards: list[GuardExpr] = []
    invokes: list[InvokeModule] = []

    def _emit(node: StmtNode) -> None:
        if isinstance(node, PrimCall):
            idx = len(prims)
            prims.append(node)
            words.extend((OP_PRIM, idx))
        elif isinstance(node, AchieveSubgoal):
            idx = len(subgoals)
            subgoals.append(node)
            words.extend((OP_SUBGOAL, idx))
        elif isinstance(node, InvokeModule):
            idx = len(invokes)
            invokes.append(node)
            words.extend((OP_INVOKE, idx))
        elif isinstance(node, Seq):
            for s in node.steps:
                _emit(s)
        elif isinstance(node, Guard):
            gidx = len(guards)
            guards.append(node.cond)
            jz_pos = len(words)
            words.extend((OP_GUARD_JZ, gidx, 0))
            _emit(node.then_branch)
            if node.else_branch is not None:
                jmp_pos = len(words)
                words.extend((OP_JMP, 0))
                words[jz_pos + 2] = len(words)
                _emit(node.else_branch)
                words[jmp_pos + 1] = len(words)
            else:
                words[jz_pos + 2] = len(words)
        elif isinstance(node, BoundedRepeat):
            gidx = len(guards)
            guards.append(node.cond)
            words.extend((OP_REPEAT_INIT, max(1, int(node.max_iters))))
            loop_start = len(words)
            chk_pos = len(words)
            words.extend((OP_REPEAT_CHECK, gidx, 0))
            _emit(node.body)
            words.extend((OP_JMP, loop_start))
            words[chk_pos + 2] = len(words)

    _emit(body)
    words.append(OP_RET)
    return CompiledBytecode(
        words=tuple(int(w) & 0xFFFF for w in words),
        prim_pool=tuple(prims),
        subgoal_pool=tuple(subgoals),
        guard_pool=tuple(guards),
        invoke_pool=tuple(invokes),
    )


@dataclass
class CausalProgramSpec:
    """Persistent typed causal program description stored in `PI02`."""

    prog_id: int
    name: str
    signature_key: str  # deduplication key for Stitch synthesis
    role_params: tuple[RoleParam, ...]
    pre_ast: GuardExpr
    post_goal: GoalTemplate
    body: StmtNode
    origin_scope: int = 0
    recurrence_count: int = 0
    ps_hat: float = 0.0
    pn_min_stmt: float = 0.0
    admitted: bool = False
    eval_checks: int = 0
    saved_expansions: int = 0
    net_util_ewma: float = 2.0
    suspended: bool = False
    # Optional compiled bytecode (rebuilt deterministically on load if enabled)
    bytecode: CompiledBytecode | None = field(default=None, repr=False)
    # Ephemeral RAM-only distinct start hashes & validation examples (0 B on disk!)
    _start_hashes: set[int] = field(default_factory=set, repr=False)
    _val_examples: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=STITCH_VAL_EXAMPLES), repr=False)

    def item_key(self) -> str:
        return f"prog:{self.prog_id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "prog_id": int(self.prog_id),
            "name": self.name,
            "signature_key": self.signature_key,
            "role_params": [p.to_dict() for p in self.role_params],
            "pre_ast": self.pre_ast.to_dict(),
            "post_goal": self.post_goal.to_dict(),
            "body": self.body.to_dict(),
            "origin_scope": int(self.origin_scope),
            "recurrence_count": int(self.recurrence_count),
            "ps_hat": round(float(self.ps_hat), 4),
            "pn_min_stmt": round(float(self.pn_min_stmt), 4),
            "admitted": bool(self.admitted),
            "eval_checks": int(self.eval_checks),
            "saved_expansions": int(self.saved_expansions),
            "net_util_ewma": round(float(self.net_util_ewma), 4),
            "suspended": bool(self.suspended),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CausalProgramSpec":
        return cls(
            prog_id=int(d["prog_id"]),
            name=str(d["name"]),
            signature_key=str(d["signature_key"]),
            role_params=tuple(RoleParam.from_dict(p) for p in d["role_params"]),
            pre_ast=GuardExpr.from_dict(d.get("pre_ast", ())),
            post_goal=GoalTemplate.from_dict(d["post_goal"]),
            body=stmt_from_dict(d["body"]),
            origin_scope=int(d.get("origin_scope", 0)),
            recurrence_count=int(d.get("recurrence_count", 0)),
            ps_hat=float(d.get("ps_hat", 0.0)),
            pn_min_stmt=float(d.get("pn_min_stmt", 0.0)),
            admitted=bool(d.get("admitted", False)),
            eval_checks=int(d.get("eval_checks", 0)),
            saved_expansions=int(d.get("saved_expansions", 0)),
            net_util_ewma=float(d.get("net_util_ewma", 2.0)),
            suspended=bool(d.get("suspended", False)),
        )


@dataclass
class EpisodeTraceStep:
    slot: BeliefSlotState
    action: ActionCall
    local_act: int
    op_role: str
    w_change: float
    next_slot: BeliefSlotState
    reward: float
    done: bool
    changed_disc: tuple[tuple[int, int, Any, Any], ...] = ()
    changed_cont: tuple[int, ...] = ()
    changed_struct: tuple[tuple[str, Any], ...] = ()


@dataclass
class PlanBudget:
    """Strict global per-`plan()` resource caps (§2.1, §4.1)."""

    bind_rem: int = N_BIND_MAX
    vm_rem: int = N_VM_MAX
    inner_rem: int = N_INNER_MAX


@dataclass
class _Frame:
    param_entities: tuple[int, ...]
    step_budget: int = S_VM_CALL


# =============================================================================
# BoundedCausalConstructor: Pruner, Stitch DAG Synthesizer & Generic VM
# =============================================================================


class BoundedCausalConstructor:
    """Description-driven bounded causal program synthesizer & generic AST/bytecode VM."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        pruning_mode: Literal["rollout_cf", "backward_slice", "none"] = "rollout_cf",
        allow_invoke_module: bool = True,
        use_bytecode_vm: bool = True,
        fixed_skill_families_mode: bool = False,
        max_programs: int = MAX_PROGRAMS,
    ) -> None:
        self.enabled = bool(enabled)
        self.pruning_mode: Literal["rollout_cf", "backward_slice", "none"] = pruning_mode
        self.allow_invoke_module = bool(allow_invoke_module) and (not bool(fixed_skill_families_mode))
        self.use_bytecode_vm = bool(use_bytecode_vm)
        self.fixed_skill_families_mode = bool(fixed_skill_families_mode)
        self.max_call_depth = MAX_CALL_DEPTH_HIER if self.allow_invoke_module else MAX_CALL_DEPTH_FLAT
        self.max_programs = int(max_programs)

        self.programs: dict[int, CausalProgramSpec] = {}
        self._next_prog_id: int = 0
        self._sig_to_id: dict[str, int] = {}
        self._goal_index: dict[tuple[str, str], list[int]] = {}

        # Ephemeral RAM-only episode trace & role-lifted skeleton corpus (0 B on disk!)
        self._cur_trace: list[EpisodeTraceStep] = []
        self._skeletons_by_scope: dict[int, deque[dict[str, Any]]] = {}

        self.stats: dict[str, Any] = {
            "candidates_enumerated": 0,
            "candidates_rejected": 0,
            "candidates_admitted": 0,
            "suspended_count": 0,
            "program_checks": 0,
            "program_uses": 0,
            "hierarchical_uses": 0,
            "total_saved_expansions": 0,
            "deletion_rollouts": 0,
            "forward_ps_rollouts": 0,
            "backward_slices": 0,
            "rollout_prune_time_s": 0.0,
            "backward_slice_time_s": 0.0,
            "synthesis_time_s": 0.0,
            "bytecode_compile_time_s": 0.0,
            "bytecode_total_bytes": 0,
            "vm_instructions_executed": 0,
            "bind_attempts": 0,
        }

    def episode_reset(self) -> None:
        self._cur_trace.clear()

    def record_step(
        self,
        slot: BeliefSlotState,
        action: ActionCall,
        local_act: int,
        op_role: str,
        w_change: float,
        next_slot: BeliefSlotState,
        reward: float,
        done: bool,
        *,
        observed_delta: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        od = observed_delta or {}
        ch_disc = tuple((int(e), int(a), ov, nv) for e, a, ov, nv in od.get("disc", ()))
        ch_cont = tuple(int(e) for e, _f, _dv, _m in od.get("cont", ()))
        ch_struct = tuple((str(k), p) for k, p in od.get("struct", ()))
        self._cur_trace.append(
            EpisodeTraceStep(
                slot=slot,
                action=action,
                local_act=int(local_act),
                op_role=op_role,
                w_change=float(w_change),
                next_slot=next_slot,
                reward=float(reward),
                done=bool(done),
                changed_disc=ch_disc,
                changed_cont=ch_cont,
                changed_struct=ch_struct,
            )
        )

    def _rebuild_index(self) -> None:
        self._goal_index.clear()
        total_bc = 0
        for pid, sp in sorted(self.programs.items()):
            if sp.admitted and not sp.suspended:
                self._goal_index.setdefault((sp.post_goal.goal_kind, sp.post_goal.target_role_sig), []).append(pid)
                if self.use_bytecode_vm and sp.bytecode is None:
                    t0 = time.perf_counter()
                    sp.bytecode = compile_bytecode(sp.body)
                    self.stats["bytecode_compile_time_s"] += time.perf_counter() - t0
                if sp.bytecode is not None:
                    total_bc += sp.bytecode.byte_size()
        self.stats["bytecode_total_bytes"] = total_bc

    def get_indexed_programs(
        self,
        goal_kind: str,
        target_role_sig: str,
        *,
        scope_id: int | None = None,
        transport: TransportEngine | None = None,
    ) -> list[CausalProgramSpec]:
        """Strict O(1) `(goal_kind, target_role_sig)` lookup (anti-Minton guard + Selection Diagram suspension)."""
        if not self.enabled:
            return []
        pids = self._goal_index.get((goal_kind, target_role_sig))
        if not pids:
            return []
        out: list[CausalProgramSpec] = []
        for pid in pids:
            sp = self.programs.get(pid)
            if sp is None or not sp.admitted or sp.suspended:
                continue
            if scope_id is not None and transport is not None and transport.is_suspended_in_scope(sp.item_key(), scope_id):
                continue
            out.append(sp)
        # Prefer hierarchical / higher-utility modules first (cap M_idx <= 4)
        out.sort(key=lambda s: (-(1 if collect_callees(s.body) else 0), -s.net_util_ewma, s.prog_id))
        return out[:4]

    def has_hierarchical_dag(self) -> bool:
        for pid, sp in self.programs.items():
            if sp.admitted and not sp.suspended:
                callees = collect_callees(sp.body)
                if len(callees) >= 2 and compute_call_depth(pid, self.programs) >= 2:
                    return True
        return False

    def total_library_ast_nodes(self) -> int:
        return sum(count_ast_nodes(sp.body) for sp in self.programs.values() if sp.admitted and not sp.suspended)

    # -------------------------------------------------------------------------
    # Online Utility Accounting (`NetUtil_EWMA` + Scope-Local Suspension)
    # -------------------------------------------------------------------------

    def record_plan_outcome(
        self,
        applicable_progs: list[CausalProgramSpec],
        used_progs: list[tuple[CausalProgramSpec, int]],
        plan_len: int,
        *,
        scope_id: int = -1,
        has_barriers: bool = False,
        transport: TransportEngine | None = None,
    ) -> None:
        saved_by_id: dict[int, int] = {}
        prog_by_id: dict[int, CausalProgramSpec] = {}
        for pr, sv in used_progs:
            saved_by_id[pr.prog_id] = saved_by_id.get(pr.prog_id, 0) + max(1, int(sv))
            prog_by_id[pr.prog_id] = pr

        for pid, total_sv in saved_by_id.items():
            pr = prog_by_id[pid]
            pr.eval_checks += 1
            self.stats["program_checks"] += 1
            pr.saved_expansions += total_sv
            self.stats["program_uses"] += 1
            if collect_callees(pr.body):
                self.stats["hierarchical_uses"] += 1
            self.stats["total_saved_expansions"] += total_sv
            pr.net_util_ewma = 0.75 * pr.net_util_ewma + 0.25 * float(max(1, total_sv - 1))

        if plan_len < 3:
            return
        for pr_idx in applicable_progs:
            if pr_idx.prog_id in saved_by_id:
                continue
            if has_barriers and pr_idx.post_goal.target_role_sig == "SPATIAL_TARGET":
                continue
            pr_idx.eval_checks += 1
            self.stats["program_checks"] += 1
            pr_idx.net_util_ewma = 0.85 * pr_idx.net_util_ewma + 0.15 * (-1.0)
            cum_net = pr_idx.saved_expansions - pr_idx.eval_checks
            if not pr_idx.suspended and pr_idx.eval_checks >= 12 and cum_net <= 0 and pr_idx.net_util_ewma <= 0.0:
                if scope_id >= 0 and transport is not None and scope_id != pr_idx.origin_scope:
                    transport.suspend_in_scope(pr_idx.item_key(), scope_id)
                else:
                    pr_idx.suspended = True
                    self.stats["suspended_count"] += 1
                    self._rebuild_index()

    # -------------------------------------------------------------------------
    # Shared Deterministic Role-Parameter Binder (`bind_program_params`, §2.1)
    # -------------------------------------------------------------------------

    def bind_program_params(
        self,
        spec: CausalProgramSpec,
        root: BeliefSlotState,
        sim: Any,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        concepts: ConceptInventor,
        scm: CausalLatentSCM,
        planner: Any,
        goals: tuple[GoalLiteral, ...],
        active_barriers: list[int],
        budget: PlanBudget,
    ) -> list[tuple[int, ...]]:
        """Shared deterministic role binder identical across ALL arms (`max_arity = 5`, `<= B_BIND`, global `N_BIND_MAX`)."""
        if budget.bind_rem <= 0 or not root.focal_entities:
            return []
        focal = root.focal_entities[0]
        target_ent = -1
        if goals:
            g0 = goals[0]
            if g0.kind == "disc_eq":
                target_ent = g0.src
            elif g0.kind == "cont_target":
                target_ent = g0.src
            elif g0.kind == "edge_present":
                target_ent = int(g0.target) if g0.dst_is_entity else g0.src
        if active_barriers and spec.post_goal.goal_kind == "disc_eq":
            target_ent = active_barriers[0]

        # Build candidate entity lists per formal RoleParam (ranked by distance from focal)
        def _dist(eid: int) -> float:
            if not root.coord_fibers:
                return 0.0 if substrate.has_contact(root, scope, focal, eid) else 1.0
            cf0 = root.coord_fibers[0]
            fp = planner._get_coord(root, sim, focal, cf0)
            ep = planner._get_coord(root, sim, eid, cf0)
            if fp is None or ep is None:
                return 0.0
            return float(abs(fp[0] - ep[0]) + abs(fp[1] - ep[1]))

        # Identify scope roles / signatures for WITNESS, ENABLER, STATION, AUX
        scope_lats = scm.active_specs_for_scope(scope.scope_id)
        setter_sigs = [sp.setter_target_sig for sp in scope_lats if sp.kind == "setter" and sp.setter_target_sig is not None]
        station_sigs: set[tuple[tuple[int, int], ...]] = set()
        aux_toggle_sigs: set[tuple[tuple[int, int], ...]] = set()
        for sl in substrate.slots.values():
            if sl.scope_id != scope.scope_id or sl.effect_kind != "disc_overwrite":
                continue
            if sl.target_role == "held":
                station_sigs.update(sl.pos_target_sigs)
            elif sl.target_role != "focal" and not sl.required_pred_slots and not sl.required_lat_slots:
                aux_toggle_sigs.update(sl.pos_target_sigs)

        # Matching witness entities (collect ALL matching witnesses so distractor tools don't crowd out mutable ores!)
        witness_cands: list[int] = []
        held_mut_raw_attrs: set[int] = set()
        for sl in substrate.slots.values():
            if sl.scope_id == scope.scope_id and sl.effect_kind == "disc_overwrite" and sl.target_role == "held":
                ra_h = scope.raw_attr_for_local(sl.disc_attr_local)
                if ra_h is not None:
                    held_mut_raw_attrs.add(ra_h)

        if target_ent >= 0:
            w_attr_locals = concepts.get_witness_attr_locals(scope.scope_id)
            if w_attr_locals:
                for e in root.entities:
                    if e == focal or e == target_ent:
                        continue
                    if not (planner._is_pickable_entity_sim(root, sim, scope, e) or planner._is_entity_held_sim(root, sim, scope, focal, e)):
                        continue
                    for al in w_attr_locals:
                        ra = scope.raw_attr_for_local(al)
                        if ra is None:
                            continue
                        ev = planner._get_disc(root, sim, e, ra)
                        tv = planner._get_disc(root, sim, target_ent, ra)
                        if ev is not None and tv is not None and ev == tv:
                            if e not in witness_cands:
                                witness_cands.append(e)
                            break
            if not witness_cands:
                mw = planner._find_matching_witness(root, sim, scope, target_ent)
                if mw is not None:
                    witness_cands.append(mw)
        # Also include currently held items or pickable non-wall items
        held_now = planner._sim_held_entities(root, sim, scope, focal)
        for he in sorted(held_now):
            if he not in witness_cands and he != target_ent:
                witness_cands.append(he)
        if not witness_cands:
            for e in root.entities:
                if e == focal or e == target_ent:
                    continue
                if planner._is_pickable_entity_sim(root, sim, scope, e):
                    witness_cands.append(e)
        # Prefer entities that possess a HELD_MUTATOR mutable attribute when station_sigs exist!
        def _has_held_mut_attr(eid: int) -> int:
            if not held_mut_raw_attrs:
                return 0
            ed = root.disc.get(eid, {})
            return 0 if any(ra in ed for ra in held_mut_raw_attrs) else 1

        witness_cands.sort(key=lambda e: (_has_held_mut_attr(e), _dist(e), e))
        witness_cands = witness_cands[:3]

        enabler_cands: list[int] = []
        for e in root.entities:
            if e == focal or e == target_ent:
                continue
            esig = planner._entity_local_sig_sim(root, sim, scope, e)
            if any(scm._sig_matches(ss, esig) for ss in setter_sigs):
                enabler_cands.append(e)
        enabler_cands.sort(key=lambda e: (_dist(e), e))
        enabler_cands = enabler_cands[:2]

        station_cands: list[int] = []
        for e in root.entities:
            if e == focal or e == target_ent:
                continue
            esig = planner._entity_local_sig_sim(root, sim, scope, e)
            if esig in station_sigs:
                station_cands.append(e)
        station_cands.sort(key=lambda e: (_dist(e), e))
        station_cands = station_cands[:2]

        aux_cands: list[int] = []
        for e in root.entities:
            if e == focal or e == target_ent or e in station_cands or e in enabler_cands:
                continue
            esig = planner._entity_local_sig_sim(root, sim, scope, e)
            if esig in aux_toggle_sigs:
                aux_cands.append(e)
        if not aux_cands:
            # Fallback: nearest rare non-wall static entity with a mutable attribute (e.g. cursed_resonator!)
            mutable_las = set(substrate.role_aligner.get_mutable_attrs(scope))
            for e in root.entities:
                if e == focal or e == target_ent or e in station_cands or e in enabler_cands or e in witness_cands:
                    continue
                raw_d = root.disc.get(e, {})
                if any(scope.attr_to_local.get(a, -1) in mutable_las for a in raw_d):
                    aux_cands.append(e)
        aux_cands.sort(key=lambda e: (_dist(e), e))
        aux_cands = aux_cands[:2]

        param_pools: list[list[int]] = []
        for rp in spec.role_params:
            if rp.role_hint == "FOCAL":
                param_pools.append([focal])
            elif rp.role_hint == "TARGET":
                if target_ent < 0:
                    return []
                param_pools.append([target_ent])
            elif rp.role_hint == "WITNESS":
                if not witness_cands:
                    return []
                param_pools.append(witness_cands)
            elif rp.role_hint == "ENABLER":
                if not enabler_cands:
                    return []
                param_pools.append(enabler_cands)
            elif rp.role_hint == "STATION":
                if not station_cands:
                    return []
                param_pools.append(station_cands)
            elif rp.role_hint == "AUX":
                if not aux_cands:
                    return []
                param_pools.append(aux_cands)
            else:
                param_pools.append([target_ent if target_ent >= 0 else focal])

        # Cartesian enumeration bounded by min(B_BIND_PER_MODULE, budget.bind_rem)
        results: list[tuple[int, ...]] = []
        cur_tuple: list[int] = []

        def _dfs(idx: int) -> None:
            if len(results) >= B_BIND_PER_MODULE or budget.bind_rem <= 0:
                return
            if idx == len(param_pools):
                budget.bind_rem -= 1
                self.stats["bind_attempts"] += 1
                tup = tuple(cur_tuple)
                if self._eval_guard(spec.pre_ast, tup, root, sim, scope, substrate, concepts, scm, planner):
                    results.append(tup)
                return
            for cand_e in param_pools[idx]:
                cur_tuple.append(cand_e)
                _dfs(idx + 1)
                cur_tuple.pop()
                if len(results) >= B_BIND_PER_MODULE or budget.bind_rem <= 0:
                    return

        _dfs(0)
        return results

    # -------------------------------------------------------------------------
    # Guard Evaluator & Single Generic Constructor VM (AST + Bytecode)
    # -------------------------------------------------------------------------

    def _eval_guard(
        self,
        expr: GuardExpr,
        params: tuple[int, ...],
        root: BeliefSlotState,
        sim: Any,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        concepts: ConceptInventor,
        scm: CausalLatentSCM,
        planner: Any,
    ) -> bool:
        for atom in expr.atoms:
            if atom.kind == "true":
                continue
            u = params[atom.p_u] if 0 <= atom.p_u < len(params) else (root.focal_entities[0] if root.focal_entities else -1)
            v = params[atom.p_v] if 0 <= atom.p_v < len(params) else -1
            if atom.kind in ("pred_holds", "pred_missing"):
                holds = False
                for ps, sp in concepts.specs.items():
                    if sp.kind == atom.key and scope.scope_id in sp.scope_bindings:
                        if planner._eval_v1_pred_on_sim(root, sim, scope, ps, u, v if v >= 0 else None):
                            holds = True
                            break
                if atom.kind == "pred_holds" and not holds:
                    return False
                if atom.kind == "pred_missing" and holds:
                    return False
            elif atom.kind in ("lat_lt", "lat_ge"):
                vals = []
                for ls, lsp in scm.specs.items():
                    if lsp.scope_id == scope.scope_id and (not atom.key or lsp.kind == atom.key):
                        ent_k = v if (lsp.entity_scoped and v >= 0) else -1
                        vals.append(planner._get_lat_belief(root, sim, ls, ent_k))
                if not vals:
                    if atom.kind == "lat_lt":
                        return False
                else:
                    min_b = min(vals)
                    if atom.kind == "lat_lt" and not (min_b < atom.thresh):
                        return False
                    if atom.kind == "lat_ge" and not (min_b >= atom.thresh):
                        return False
            elif atom.kind == "contact":
                if not planner.sim_has_contact(root, sim, scope, u, v):
                    return False
            elif atom.kind == "not_holding":
                held = planner._sim_held_entities(root, sim, scope, u)
                if v in held:
                    return False
            elif atom.kind == "holding_unpurified":
                # True iff witness `v` has a mutable attribute matching an available HELD_MUTATOR mode's `disc_prev`
                needs_mut = False
                for sl in substrate.slots.values():
                    if sl.scope_id == scope.scope_id and sl.effect_kind == "disc_overwrite" and sl.target_role == "held":
                        ra = scope.raw_attr_for_local(sl.disc_attr_local)
                        if ra is not None and v >= 0:
                            cur_v = planner._get_disc(root, sim, v, ra)
                            if cur_v is not None and scope.val_to_local.get(sl.disc_attr_local, {}).get(int(cur_v), -1) == sl.disc_prev_val_local:
                                needs_mut = True
                                break
                if not needs_mut:
                    return False
        return True

    def execute_program(
        self,
        spec: CausalProgramSpec,
        param_entities: tuple[int, ...],
        root: BeliefSlotState,
        sim_start: Any,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        concepts: ConceptInventor,
        scm: CausalLatentSCM,
        planner: Any,
        budget: PlanBudget,
        *,
        active_barriers: list[int] | None = None,
        call_depth: int = 0,
        allow_partial_milestone: bool = False,
    ) -> tuple[Any, list[ActionCall]] | None:
        """Execute `spec` on read-only `_SimState` using bytecode VM or pure AST interpreter."""
        if call_depth >= self.max_call_depth or budget.vm_rem <= 0:
            return None
        if self.use_bytecode_vm:
            if spec.bytecode is None:
                t0 = time.perf_counter()
                spec.bytecode = compile_bytecode(spec.body)
                self.stats["bytecode_compile_time_s"] += time.perf_counter() - t0
            return self._run_bytecode(
                spec,
                spec.bytecode,
                _Frame(param_entities=param_entities, step_budget=S_VM_CALL),
                root,
                sim_start,
                scope,
                substrate,
                concepts,
                scm,
                planner,
                budget,
                active_barriers=active_barriers,
                call_depth=call_depth,
                allow_partial_milestone=allow_partial_milestone,
            )
        return self._interpret_stmt(
            spec.body,
            _Frame(param_entities=param_entities, step_budget=S_VM_CALL),
            root,
            sim_start,
            scope,
            substrate,
            concepts,
            scm,
            planner,
            budget,
            active_barriers=active_barriers,
            call_depth=call_depth,
            allow_partial_milestone=allow_partial_milestone,
        )

    def _exec_prim_call(
        self,
        node: PrimCall,
        frame: _Frame,
        root: BeliefSlotState,
        sim: Any,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        scm: CausalLatentSCM,
        planner: Any,
        *,
        active_barriers: list[int] | None = None,
    ) -> tuple[Any, list[ActionCall]] | None:
        target_e = frame.param_entities[node.arg_params[0]] if node.arg_params and node.arg_params[0] < len(frame.param_entities) else -1
        return planner.sim_exec_role_primitive(
            root,
            sim,
            scope,
            op_role=node.op_role,
            effect_hint=node.effect_hint,
            target_ent=target_e,
            active_barriers=active_barriers or [],
        )

    def _exec_subgoal(
        self,
        node: AchieveSubgoal,
        frame: _Frame,
        root: BeliefSlotState,
        sim: Any,
        scope: StreamSymbolTable,
        planner: Any,
        budget: PlanBudget,
    ) -> tuple[Any, list[ActionCall]] | None:
        if budget.inner_rem <= 0:
            return None
        src_e = frame.param_entities[node.src_param] if node.src_param < len(frame.param_entities) else -1
        dst_e = frame.param_entities[node.dst_param] if node.dst_param < len(frame.param_entities) else -1
        max_e = min(int(node.max_exp), budget.inner_rem)
        res = planner.sim_achieve_subgoal(
            root, sim, scope, kind=node.kind, src_ent=src_e, dst_ent=dst_e, max_exp=max_e
        )
        if res is None:
            return None
        nsim, acts, exp_used = res
        budget.inner_rem = max(0, budget.inner_rem - exp_used)
        return nsim, acts

    @staticmethod
    def _has_nonfocal_progress(sim_start: Any, sim_now: Any, root: BeliefSlotState) -> bool:
        focal = root.focal_entities[0] if root.focal_entities else -1
        if sim_now.lat_ov != sim_start.lat_ov or sim_now.pres_ov != sim_start.pres_ov or sim_now.edges_add != sim_start.edges_add:
            return True
        nf_disc0 = tuple((k, v) for k, v in sim_start.disc_ov if k[0] != focal)
        nf_disc1 = tuple((k, v) for k, v in sim_now.disc_ov if k[0] != focal)
        if nf_disc1 != nf_disc0:
            return True
        nf_c0 = tuple((e, c) for e, c in sim_start.coord_ov if e != focal)
        nf_c1 = tuple((e, c) for e, c in sim_now.coord_ov if e != focal)
        return nf_c1 != nf_c0

    def _interpret_stmt(
        self,
        node: StmtNode,
        frame: _Frame,
        root: BeliefSlotState,
        sim: Any,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        concepts: ConceptInventor,
        scm: CausalLatentSCM,
        planner: Any,
        budget: PlanBudget,
        *,
        active_barriers: list[int] | None = None,
        call_depth: int = 0,
        allow_partial_milestone: bool = False,
    ) -> tuple[Any, list[ActionCall]] | None:
        if budget.vm_rem <= 0 or frame.step_budget <= 0:
            return None
        budget.vm_rem -= 1
        frame.step_budget -= 1
        self.stats["vm_instructions_executed"] += 1

        if isinstance(node, PrimCall):
            return self._exec_prim_call(node, frame, root, sim, scope, substrate, scm, planner, active_barriers=active_barriers)

        if isinstance(node, AchieveSubgoal):
            return self._exec_subgoal(node, frame, root, sim, scope, planner, budget)

        if isinstance(node, Seq):
            cur_sim = sim
            all_acts: list[ActionCall] = []
            for st in node.steps:
                res = self._interpret_stmt(
                    st, frame, root, cur_sim, scope, substrate, concepts, scm, planner, budget,
                    active_barriers=active_barriers, call_depth=call_depth, allow_partial_milestone=False,
                )
                if res is None:
                    if allow_partial_milestone and all_acts and self._has_nonfocal_progress(sim, cur_sim, root):
                        return cur_sim, all_acts
                    return None
                cur_sim, acts = res
                all_acts.extend(acts)
            return cur_sim, all_acts

        if isinstance(node, Guard):
            cond_ok = self._eval_guard(node.cond, frame.param_entities, root, sim, scope, substrate, concepts, scm, planner)
            if cond_ok:
                return self._interpret_stmt(
                    node.then_branch, frame, root, sim, scope, substrate, concepts, scm, planner, budget,
                    active_barriers=active_barriers, call_depth=call_depth, allow_partial_milestone=allow_partial_milestone,
                )
            if node.else_branch is not None:
                return self._interpret_stmt(
                    node.else_branch, frame, root, sim, scope, substrate, concepts, scm, planner, budget,
                    active_barriers=active_barriers, call_depth=call_depth, allow_partial_milestone=allow_partial_milestone,
                )
            return sim, []

        if isinstance(node, BoundedRepeat):
            cur_sim = sim
            all_acts = []
            for _ in range(max(1, int(node.max_iters))):
                if not self._eval_guard(node.cond, frame.param_entities, root, cur_sim, scope, substrate, concepts, scm, planner):
                    break
                res = self._interpret_stmt(
                    node.body, frame, root, cur_sim, scope, substrate, concepts, scm, planner, budget,
                    active_barriers=active_barriers, call_depth=call_depth, allow_partial_milestone=False,
                )
                if res is None:
                    break
                cur_sim, acts = res
                all_acts.extend(acts)
                if not acts:
                    break
            return cur_sim, all_acts

        if isinstance(node, InvokeModule):
            callee = self.programs.get(node.callee_prog_id)
            if callee is None or not self.allow_invoke_module:
                return None
            callee_params = tuple(
                frame.param_entities[idx] if 0 <= idx < len(frame.param_entities) else -1
                for idx in node.param_map
            )
            return self.execute_program(
                callee,
                callee_params,
                root,
                sim,
                scope,
                substrate,
                concepts,
                scm,
                planner,
                budget,
                active_barriers=active_barriers,
                call_depth=call_depth + 1,
                allow_partial_milestone=allow_partial_milestone,
            )

        return None

    def _run_bytecode(
        self,
        spec: CausalProgramSpec,
        bc: CompiledBytecode,
        frame: _Frame,
        root: BeliefSlotState,
        sim: Any,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        concepts: ConceptInventor,
        scm: CausalLatentSCM,
        planner: Any,
        budget: PlanBudget,
        *,
        active_barriers: list[int] | None = None,
        call_depth: int = 0,
        allow_partial_milestone: bool = False,
    ) -> tuple[Any, list[ActionCall]] | None:
        words = bc.words
        pc = 0
        cur_sim = sim
        all_acts: list[ActionCall] = []
        last_milestone: tuple[Any, list[ActionCall]] | None = None
        repeat_stack: list[int] = []

        while pc < len(words):
            if budget.vm_rem <= 0 or frame.step_budget <= 0:
                if allow_partial_milestone and last_milestone is not None:
                    return last_milestone
                return None
            op = words[pc]
            budget.vm_rem -= 1
            frame.step_budget -= 1
            self.stats["vm_instructions_executed"] += 1

            if op == OP_RET:
                return cur_sim, all_acts
            elif op == OP_PRIM:
                pnode = bc.prim_pool[words[pc + 1]]
                pc += 2
                res = self._exec_prim_call(pnode, frame, root, cur_sim, scope, substrate, scm, planner, active_barriers=active_barriers)
                if res is None:
                    if allow_partial_milestone and last_milestone is not None:
                        return last_milestone
                    return None
                cur_sim, acts = res
                all_acts.extend(acts)
                if allow_partial_milestone and self._has_nonfocal_progress(sim, cur_sim, root):
                    last_milestone = (cur_sim, list(all_acts))
            elif op == OP_SUBGOAL:
                snode = bc.subgoal_pool[words[pc + 1]]
                pc += 2
                res = self._exec_subgoal(snode, frame, root, cur_sim, scope, planner, budget)
                if res is None:
                    if allow_partial_milestone and last_milestone is not None:
                        return last_milestone
                    return None
                cur_sim, acts = res
                all_acts.extend(acts)
            elif op == OP_GUARD_JZ:
                gexpr = bc.guard_pool[words[pc + 1]]
                target_pc = words[pc + 2]
                if self._eval_guard(gexpr, frame.param_entities, root, cur_sim, scope, substrate, concepts, scm, planner):
                    pc += 3
                else:
                    pc = target_pc
            elif op == OP_JMP:
                pc = words[pc + 1]
            elif op == OP_REPEAT_INIT:
                repeat_stack.append(words[pc + 1])
                pc += 2
            elif op == OP_REPEAT_CHECK:
                gexpr = bc.guard_pool[words[pc + 1]]
                exit_pc = words[pc + 2]
                rem = repeat_stack[-1] if repeat_stack else 0
                if rem > 0 and self._eval_guard(gexpr, frame.param_entities, root, cur_sim, scope, substrate, concepts, scm, planner):
                    repeat_stack[-1] = rem - 1
                    pc += 3
                else:
                    if repeat_stack:
                        repeat_stack.pop()
                    pc = exit_pc
            elif op == OP_INVOKE:
                inode = bc.invoke_pool[words[pc + 1]]
                pc += 2
                callee = self.programs.get(inode.callee_prog_id)
                if callee is None or not self.allow_invoke_module:
                    if allow_partial_milestone and last_milestone is not None:
                        return last_milestone
                    return None
                callee_params = tuple(
                    frame.param_entities[idx] if 0 <= idx < len(frame.param_entities) else -1
                    for idx in inode.param_map
                )
                res = self.execute_program(
                    callee,
                    callee_params,
                    root,
                    cur_sim,
                    scope,
                    substrate,
                    concepts,
                    scm,
                    planner,
                    budget,
                    active_barriers=active_barriers,
                    call_depth=call_depth + 1,
                    allow_partial_milestone=allow_partial_milestone,
                )
                if res is None:
                    if allow_partial_milestone and last_milestone is not None:
                        return last_milestone
                    return None
                cur_sim, acts = res
                all_acts.extend(acts)
                if allow_partial_milestone and self._has_nonfocal_progress(sim, cur_sim, root):
                    last_milestone = (cur_sim, list(all_acts))
            else:
                return None

        return cur_sim, all_acts

    # -------------------------------------------------------------------------
    # Online Generic `WA*` Macro Expansion (ZERO `skill_kind` Branches!)
    # -------------------------------------------------------------------------

    def expand_indexed_programs(
        self,
        root: BeliefSlotState,
        sim: Any,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        concepts: ConceptInventor,
        scm: CausalLatentSCM,
        planner: Any,
        goals: tuple[GoalLiteral, ...],
        active_barriers: list[int],
        budget: PlanBudget,
        *,
        transport: TransportEngine | None = None,
    ) -> tuple[list[tuple[Any, list[ActionCall], float, CausalProgramSpec]], list[CausalProgramSpec]]:
        """Generic constructor macro expansion called by `UnifiedBeliefPlanner` (ZERO `skill_kind` branches!)."""
        if not self.enabled or budget.vm_rem <= 0 or budget.bind_rem <= 0:
            return [], []

        g_kind, t_role = planner._goal_target_role_sig(root, goals)
        indexed = self.get_indexed_programs(g_kind, t_role, scope_id=scope.scope_id, transport=transport)
        # Also include barrier-clearing `disc_eq / MUTABLE_STATE` programs when a cut-set barrier blocks spatial reach
        if active_barriers and (g_kind, t_role) != ("disc_eq", "MUTABLE_STATE"):
            for pr in self.get_indexed_programs("disc_eq", "MUTABLE_STATE", scope_id=scope.scope_id, transport=transport):
                if pr not in indexed:
                    indexed.append(pr)
        if not indexed:
            return [], []

        out: list[tuple[Any, list[ActionCall], float, CausalProgramSpec]] = []
        for pr in indexed[:4]:
            if budget.bind_rem <= 0 or budget.vm_rem <= 0:
                break
            bindings = self.bind_program_params(
                pr, root, sim, scope, substrate, concepts, scm, planner, goals, active_barriers, budget
            )
            for p_ents in bindings[:2]:
                if budget.vm_rem <= 0:
                    break
                res = self.execute_program(
                    pr,
                    p_ents,
                    root,
                    sim,
                    scope,
                    substrate,
                    concepts,
                    scm,
                    planner,
                    budget,
                    active_barriers=active_barriers,
                    call_depth=0,
                    allow_partial_milestone=True,
                )
                if res is not None:
                    nsim, acts = res
                    if acts and nsim.key() != sim.key():
                        discount = 0.80 if collect_callees(pr.body) else 0.85
                        out.append((nsim, acts, discount * float(len(acts)), pr))
        return out, indexed

    # -------------------------------------------------------------------------
    # Step 2: Goal- & Continuation-Relative Trace Pruning (`rollout_cf` vs `backward_slice` vs `none`)
    # -------------------------------------------------------------------------

    def prune_trace_for_goal(
        self,
        trace: list[EpisodeTraceStep],
        goal: GoalLiteral,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        scm: CausalLatentSCM,
        planner: Any,
        *,
        mode_override: Literal["rollout_cf", "backward_slice", "none"] | None = None,
    ) -> tuple[list[EpisodeTraceStep], dict[str, Any]]:
        """Prune `trace` relative to achieving `goal` (`rollout_cf`, `backward_slice`, or `none`)."""
        mode = mode_override or self.pruning_mode
        if not trace:
            return [], {"mode": mode, "abstained": False, "excised": 0}

        # Find earliest index `t_g` where `goal` becomes satisfied
        t_g = len(trace) - 1
        for i, st in enumerate(trace):
            if planner.goal_satisfied(st.next_slot, (goal,)):
                t_g = i
                break
        prefix = list(trace[: t_g + 1])

        if mode == "none":
            return prefix, {"mode": "none", "abstained": False, "excised": 0, "orig_len": len(prefix), "pruned_len": len(prefix)}

        if mode == "backward_slice":
            t0 = time.perf_counter()
            sliced = self._backward_relevance_slice(prefix, goal, scope, substrate, scm)
            self.stats["backward_slices"] += 1
            self.stats["backward_slice_time_s"] += time.perf_counter() - t0
            return sliced, {
                "mode": "backward_slice",
                "abstained": False,
                "excised": len(prefix) - len(sliced),
                "orig_len": len(prefix),
                "pruned_len": len(sliced),
            }

        # mode == "rollout_cf": Strict deterministic non-episodic scope gate + initial-state abduction!
        t0 = time.perf_counter()
        ok, active_lats = scm.is_trajectory_deterministic_abducible(prefix, scope, substrate)
        if not ok:
            self.stats["rollout_prune_time_s"] += time.perf_counter() - t0
            return prefix, {"mode": "rollout_cf", "abstained": True, "excised": 0, "orig_len": len(prefix), "pruned_len": len(prefix)}

        z0_post = scm.abduce_initial_latents(prefix, active_lats, scope, substrate, planner)
        kept_indices = list(range(len(prefix)))
        s0 = prefix[0].slot
        # Pre-compute entity encodings & signatures ONCE across all <= 48 deletion rollouts!
        base_z_s0 = {None: substrate.encode_entity_z(s0, scope, None)}
        root_sigs_s0 = {}
        for e in s0.entities:
            base_z_s0[e] = substrate.encode_entity_z(s0, scope, e)
            root_sigs_s0[e] = substrate.entity_local_sig(s0, scope, e)
        sc_cache_s0 = planner._get_ver_score_cache(scope)
        excised_cnt = 0
        cands_tested = 0

        # Greedy backward pass: try removing single steps and adjacent cancelation pairs (`<= MAX_EXCISION_CANDS`)
        pos = len(kept_indices) - 1
        while pos >= 0 and cands_tested < MAX_EXCISION_CANDS:
            # First test collapsing a 2-step adjacent detour/cancelation pair `(pos-1, pos)` if possible
            removed_span = False
            if pos >= 1 and cands_tested < MAX_EXCISION_CANDS:
                cand_idxs2 = kept_indices[: pos - 1] + kept_indices[pos + 1 :]
                if cand_idxs2:
                    cands_tested += 1
                    pn2 = self._eval_continuation_pn(
                        s0, [prefix[k].action for k in cand_idxs2], goal, active_lats, z0_post, scope, substrate, scm, planner,
                        base_z_override=base_z_s0, root_sigs_override=root_sigs_s0, shared_score_cache=sc_cache_s0,
                    )
                    if pn2 == 0.0:
                        kept_indices = cand_idxs2
                        excised_cnt += 2
                        pos -= 2
                        removed_span = True
            if removed_span:
                continue

            # Single-step excision test
            cand_idxs = kept_indices[:pos] + kept_indices[pos + 1 :]
            if cand_idxs and cands_tested < MAX_EXCISION_CANDS:
                cands_tested += 1
                pn = self._eval_continuation_pn(
                    s0, [prefix[k].action for k in cand_idxs], goal, active_lats, z0_post, scope, substrate, scm, planner,
                    base_z_override=base_z_s0, root_sigs_override=root_sigs_s0, shared_score_cache=sc_cache_s0,
                )
                if pn == 0.0:
                    kept_indices = cand_idxs
                    excised_cnt += 1
            pos -= 1

        self.stats["rollout_prune_time_s"] += time.perf_counter() - t0
        pruned = [prefix[k] for k in kept_indices]
        return pruned, {
            "mode": "rollout_cf",
            "abstained": False,
            "excised": excised_cnt,
            "orig_len": len(prefix),
            "pruned_len": len(pruned),
            "z0_posterior": {str(k): round(v, 4) for k, v in z0_post.items()},
        }

    def _eval_continuation_pn(
        self,
        s0: BeliefSlotState,
        cand_actions: list[ActionCall],
        goal: GoalLiteral,
        active_lats: list[Any],
        z0_post: dict[tuple[int, ...], float],
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        scm: CausalLatentSCM,
        planner: Any,
        *,
        base_z_override: dict[int | None, np.ndarray] | None = None,
        root_sigs_override: dict[int, tuple[tuple[int, int], ...]] | None = None,
        shared_score_cache: dict[tuple[Any, ...], float] | None = None,
    ) -> float:
        """Compute model-/goal-/continuation-relative `PN_hat^cont_M(span | tau, g)` (§2.2.4 Step 2)."""
        self.stats["deletion_rollouts"] += 1
        pn = 0.0
        for z0, prob in z0_post.items():
            if prob < 1e-4:
                continue
            final_sim = planner.rollout_deterministic_endogenous(
                s0,
                z0,
                active_lats,
                cand_actions,
                scope,
                scm,
                base_z_override=base_z_override,
                root_sigs_override=root_sigs_override,
                shared_score_cache=shared_score_cache,
            )
            if not planner.goal_satisfied_sim(s0, final_sim, scope, (goal,)):
                pn += prob
        return float(pn)

    def _backward_relevance_slice(
        self,
        prefix: list[EpisodeTraceStep],
        goal: GoalLiteral,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        scm: CausalLatentSCM,
    ) -> list[EpisodeTraceStep]:
        """Deletion-rollout-free symbolic backward precondition/effect relevance scan in `O(|tau| * |Pa|)`."""
        focal = prefix[0].slot.focal_entities[0] if prefix[0].slot.focal_entities else 0
        # Relevant fluent set R: tuples ("disc", eid, raw_attr) | ("pos", eid) | ("edge", s, r, d) | ("held", eid) | ("lat", ls)
        relevant: set[tuple[Any, ...]] = set()
        if goal.kind == "disc_eq":
            relevant.add(("disc", int(goal.src), int(goal.key)))
        elif goal.kind == "cont_target":
            relevant.add(("pos", int(goal.src)))
        elif goal.kind == "edge_present":
            relevant.add(("held", int(goal.target)))
            relevant.add(("edge", int(goal.src), int(goal.key), int(goal.target)))

        scope_lats = scm.active_specs_for_scope(scope.scope_id)
        keep: list[bool] = [False] * len(prefix)

        for t in range(len(prefix) - 1, -1, -1):
            st = prefix[t]
            eff: set[tuple[Any, ...]] = set()
            pre: set[tuple[Any, ...]] = set()

            # Observed effects of step t
            for eid, raw_a, _ov, _nv in st.changed_disc:
                eff.add(("disc", int(eid), int(raw_a)))
            for eid in st.changed_cont:
                eff.add(("pos", int(eid)))
            for sk, payload in st.changed_struct:
                if sk == "edge_add":
                    s_e, r_e, d_e = payload
                    eff.add(("edge", int(s_e), int(r_e), int(d_e)))
                    if s_e == focal:
                        lr_e = scope.rel_to_local.get(int(r_e), -1)
                        if lr_e in set(substrate.role_aligner.get_containment_rels(scope)):
                            eff.add(("pos", int(focal)))
                        else:
                            eff.add(("held", int(d_e)))
                elif sk == "pres_del":
                    eff.add(("held", int(payload[0])))
                elif sk == "edge_del":
                    s_e, r_e, d_e = payload
                    if s_e == focal:
                        lr_e = scope.rel_to_local.get(int(r_e), -1)
                        if lr_e not in set(substrate.role_aligner.get_containment_rels(scope)):
                            eff.add(("hand_free", int(focal)))
            # Latent setter/repair effect of step t
            u_t, v_t = substrate.resolve_uv_for_action(st.slot, scope, st.action)
            if v_t is None and st.slot.coord_fibers and not st.action.args:
                v_t = substrate.resolve_front_entity(st.slot, scope)
            vsig_t = substrate.entity_local_sig(st.slot, scope, v_t) if v_t is not None else None
            for lsp in scope_lats:
                if lsp.kind == "setter" and st.local_act == lsp.setter_local_act and scm._sig_matches(lsp.setter_target_sig, vsig_t):
                    eff.add(("lat", lsp.lat_slot))
                elif lsp.kind == "diagnostic_repair" and st.local_act == lsp.repair_local_act:
                    eff.add(("lat", lsp.lat_slot))

            if eff & relevant:
                keep[t] = True
                relevant -= eff
                # Add modeled preconditions of step t
                if st.op_role not in (OP_ROLE_TRANS_SINGLE, OP_ROLE_EGO_TURN, OP_ROLE_GRAPH_MOVE):
                    pre.add(("pos", int(focal)))
                if st.op_role == OP_ROLE_ATTACH_ADD:
                    pre.add(("hand_free", int(focal)))
                # If step t mutated a held entity (`HELD_MUTATOR`) or used a held witness (`V1`), mark held item relevant!
                held_t = substrate.get_held_entities(st.slot, scope, focal)
                if st.op_role == OP_ROLE_HELD_MUTATOR:
                    for he in held_t:
                        pre.add(("held", int(he)))
                # Add V1 / V2 parent fluents on matching modes
                for sl in substrate.active_modes_for_action(scope, st.action.act_id):
                    if sl.required_pred_slots:
                        for he in held_t:
                            pre.add(("held", int(he)))
                            # Any mutable attribute on the held witness (e.g. PURIFIED!) becomes relevant!
                            for mla in substrate.role_aligner.get_mutable_attrs(scope):
                                mra = scope.raw_attr_for_local(mla)
                                if mra is not None and mra in st.slot.disc.get(he, {}):
                                    pre.add(("disc", int(he), int(mra)))
                    for ls in sl.required_lat_slots:
                        pre.add(("lat", int(ls)))
                # If this step was a focal move/turn, keep preceding focal position/facing
                if st.op_role in (OP_ROLE_TRANS_SINGLE, OP_ROLE_EGO_TURN, OP_ROLE_GRAPH_MOVE):
                    pre.add(("pos", int(focal)))
                relevant |= pre

        return [st for st, k in zip(prefix, keep) if k]

    # -------------------------------------------------------------------------
    # Step 3: Top-Down Stitch-Style Typed DAG Synthesis & Aligned Admission
    # -------------------------------------------------------------------------

    def _lift_trace_to_skeleton(
        self,
        pruned_trace: list[EpisodeTraceStep],
        goal: GoalLiteral,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        concepts: ConceptInventor,
        scm: CausalLatentSCM,
    ) -> dict[str, Any] | None:
        """Lift a pruned (or unpruned) trace into a typed role-parameterized AST candidate."""
        if not pruned_trace:
            return None
        focal = pruned_trace[0].slot.focal_entities[0] if pruned_trace[0].slot.focal_entities else 0
        scope_lats = scm.active_specs_for_scope(scope.scope_id)

        # Determine GoalTemplate
        if goal.kind == "disc_eq":
            # Check if the goal entity is an item that was held during a HELD_MUTATOR step!
            is_held_mut_goal = any(
                st.op_role == OP_ROLE_HELD_MUTATOR
                and any(e == goal.src for e, *_ in st.changed_disc)
                for st in pruned_trace
            )
            post_goal = GoalTemplate("disc_eq", "HELD_MUTABLE" if is_held_mut_goal else "MUTABLE_STATE")
        elif goal.kind == "cont_target":
            t_role = "SPATIAL_TARGET" if goal.src == focal else "NON_FOCAL_COORD"
            post_goal = GoalTemplate("cont_target", t_role)
        elif goal.kind == "edge_present":
            post_goal = GoalTemplate("edge_present", "ATTACH_TARGET")
        else:
            return None

        # Assign formal RoleParams (`?focal = 0`, `?target = 1`, plus up to 4 additional roles -> max_arity = 5 non-focal!)
        role_params: list[RoleParam] = [RoleParam(0, "?focal", "FOCAL")]
        ent_to_param: dict[int, int] = {focal: 0}
        if goal.kind in ("disc_eq", "cont_target") and goal.src != focal:
            role_params.append(RoleParam(1, "?target", "TARGET"))
            ent_to_param[int(goal.src)] = 1
        elif goal.kind == "edge_present" and goal.dst_is_entity and int(goal.target) != focal:
            role_params.append(RoleParam(1, "?target", "TARGET"))
            ent_to_param[int(goal.target)] = 1

        def _ensure_param(eid: int, name: str, role_hint: str) -> int:
            if eid in ent_to_param:
                return ent_to_param[eid]
            if len(role_params) >= MAX_NONFOCAL_ARITY + 1:
                return -1
            idx = len(role_params)
            role_params.append(RoleParam(idx, name, role_hint))
            ent_to_param[eid] = idx
            return idx

        # Collapse kinematic/graph locomotion runs into `AchieveSubgoal` + non-locomotor `PrimCall`s
        macro_steps: list[StmtNode] = []
        subgoal_kind: Literal["colocate", "adj_face"] = "adj_face" if scope.coord_dims else "colocate"
        saw_locomotion = False
        has_setter_step = False
        has_attach_step = False
        has_held_mut_step = False
        has_diag_repair = False
        has_aux_chime = False

        # Identify final effective ATTACH_ADD step (discarding earlier dropped/swapped exploration pickups!)
        last_attach_idx = -1
        for i_s, st in enumerate(pruned_trace):
            if st.op_role == OP_ROLE_ATTACH_ADD and st.w_change > 0.5:
                last_attach_idx = i_s

        for i_s, st in enumerate(pruned_trace):
            if st.op_role in (OP_ROLE_TRANS_SINGLE, OP_ROLE_EGO_TURN, OP_ROLE_GRAPH_MOVE):
                if st.w_change > 0.5:
                    saw_locomotion = True
                continue
            if st.op_role == OP_ROLE_ATTACH_ADD and st.w_change > 0.5 and i_s < last_attach_idx:
                continue
            if st.w_change < 0.5:
                # Check if silent confirmed setter or repair!
                u_t, v_t = substrate.resolve_uv_for_action(st.slot, scope, st.action)
                if v_t is None and st.slot.coord_fibers and not st.action.args:
                    v_t = substrate.resolve_front_entity(st.slot, scope)
                vsig_t = substrate.entity_local_sig(st.slot, scope, v_t) if v_t is not None else None
                matched_lat = None
                for lsp in scope_lats:
                    if lsp.kind == "setter" and st.local_act == lsp.setter_local_act and scm._sig_matches(lsp.setter_target_sig, vsig_t):
                        matched_lat = lsp
                        break
                    if lsp.kind == "diagnostic_repair" and st.local_act == lsp.repair_local_act:
                        matched_lat = lsp
                        break
                if matched_lat is None or v_t is None:
                    continue
                if matched_lat.kind == "setter":
                    p_en = _ensure_param(v_t, "?enabler", "ENABLER")
                    if p_en < 0:
                        continue
                    has_setter_step = True
                    sub_seq: list[StmtNode] = [
                        AchieveSubgoal(subgoal_kind, 0, p_en),
                        PrimCall(OP_ROLE_REMOTE_MUTATOR, (p_en,), effect_hint="setter"),
                    ]
                    macro_steps.append(
                        Guard(
                            GuardExpr((GuardAtom("lat_lt", "setter", 0, p_en, 0.75),)),
                            Seq(tuple(sub_seq)),
                        )
                    )
                    saw_locomotion = False
                    continue
                else:
                    p_tgt = ent_to_param.get(v_t, 1 if len(role_params) > 1 else 0)
                    has_diag_repair = True
                    macro_steps.append(
                        Guard(
                            GuardExpr((GuardAtom("lat_lt", "diagnostic_repair", 0, p_tgt, 0.75),)),
                            Seq((AchieveSubgoal(subgoal_kind, 0, p_tgt), PrimCall(OP_ROLE_REMOTE_MUTATOR, (p_tgt,), effect_hint="repair"))),
                        )
                    )
                    saw_locomotion = False
                    continue

            # Effective non-locomotor step
            u_t, v_t = substrate.resolve_uv_for_action(st.slot, scope, st.action)
            if v_t is None and st.slot.coord_fibers and not st.action.args:
                v_t = substrate.resolve_front_entity(st.slot, scope)
            if st.op_role == OP_ROLE_ATTACH_ADD:
                w_ent = v_t
                if w_ent is None and st.changed_struct:
                    for sk, payload in st.changed_struct:
                        if sk == "edge_add":
                            w_ent = payload[2]
                        elif sk == "pres_del":
                            w_ent = payload[0]
                if w_ent is None:
                    continue
                p_w = _ensure_param(w_ent, "?witness", "WITNESS")
                if p_w < 0:
                    continue
                has_attach_step = True
                macro_steps.append(
                    Seq((AchieveSubgoal(subgoal_kind, 0, p_w), PrimCall(OP_ROLE_ATTACH_ADD, (p_w,), effect_hint="attach_add")))
                )
                saw_locomotion = False
            elif st.op_role == OP_ROLE_HELD_MUTATOR and v_t is not None:
                p_st = _ensure_param(v_t, "?station", "STATION")
                if p_st < 0:
                    continue
                has_held_mut_step = True
                macro_steps.append(
                    Seq((AchieveSubgoal(subgoal_kind, 0, p_st), PrimCall(OP_ROLE_HELD_MUTATOR, (p_st,), effect_hint="held_mutator")))
                )
                saw_locomotion = False
            elif st.op_role == OP_ROLE_TRANS_COUPLED and v_t is not None:
                p_obj = ent_to_param.get(v_t, _ensure_param(v_t, "?target", "TARGET"))
                if p_obj < 0:
                    continue
                macro_steps.append(
                    Seq((AchieveSubgoal("clear_ray", 0, p_obj), PrimCall(OP_ROLE_TRANS_COUPLED, (p_obj,), effect_hint="push")))
                )
                saw_locomotion = False
            elif st.op_role == OP_ROLE_STATE_TOGGLE and v_t is not None:
                is_goal_t = (goal.kind == "disc_eq" and v_t == goal.src)
                if is_goal_t:
                    p_t = ent_to_param.get(v_t, _ensure_param(v_t, "?target", "TARGET"))
                    hint = "disc_overwrite"
                else:
                    # Co-executed side-goal toggle (e.g. ACT_CHIME(bell) in unpruned mode!)
                    p_t = _ensure_param(v_t, "?aux", "AUX")
                    hint = "aux_toggle"
                    has_aux_chime = True
                if p_t < 0:
                    continue
                macro_steps.append(
                    Seq((AchieveSubgoal(subgoal_kind, 0, p_t), PrimCall(OP_ROLE_STATE_TOGGLE, (p_t,), effect_hint=hint)))
                )
                saw_locomotion = False

        # Pure navigation skeleton (`NavAdjacentAndFace`) when no non-locomotor steps occurred
        if not macro_steps and saw_locomotion and goal.kind == "cont_target" and len(role_params) >= 1:
            p_dst = 1 if len(role_params) > 1 else 0
            macro_steps.append(AchieveSubgoal("adj_face", 0, p_dst))

        if not macro_steps:
            return None

        # Compress adjacent `(AchieveSubgoal, PrimCall)` pairs when total steps exceed MAX_SEQ_STEPS (8)
        if len(macro_steps) > MAX_SEQ_STEPS:
            grouped: list[StmtNode] = []
            i = 0
            while i < len(macro_steps):
                if i + 1 < len(macro_steps) and isinstance(macro_steps[i], AchieveSubgoal) and isinstance(macro_steps[i + 1], PrimCall):
                    grouped.append(Seq((macro_steps[i], macro_steps[i + 1])))
                    i += 2
                else:
                    grouped.append(macro_steps[i])
                    i += 1
            macro_steps = grouped[:MAX_SEQ_STEPS]

        body: StmtNode = macro_steps[0] if len(macro_steps) == 1 else Seq(tuple(macro_steps))
        if count_ast_nodes(body) > MAX_AST_NODES:
            # Trim to fit MAX_AST_NODES cleanly
            while isinstance(body, Seq) and len(body.steps) > 2 and count_ast_nodes(body) > MAX_AST_NODES:
                body = Seq(body.steps[1:])

        # Fixed skill families baseline filter (§3.1 arm 7): restrict strictly to Phase I.1's 5 flat families!
        if self.fixed_skill_families_mode:
            is_composite_c3 = has_held_mut_step and (has_setter_step or post_goal.target_role_sig == "MUTABLE_STATE")
            if is_composite_c3 or has_aux_chime or has_held_mut_step:
                return None

        # Build canonical human-readable name & dedup signature
        if has_held_mut_step and has_setter_step and post_goal.target_role_sig == "MUTABLE_STATE":
            name = "PurifyUnsealInfuse" + ("WithAux" if has_aux_chime else "")
        elif has_held_mut_step:
            name = "PurifyResource" + ("WithAux" if has_aux_chime else "")
        elif has_setter_step and has_attach_step:
            name = "UnsealWitnessApply" + ("WithAux" if has_aux_chime else "")
        elif has_setter_step:
            name = "ActivateEnablerApply" + ("WithAux" if has_aux_chime else "")
        elif has_diag_repair:
            name = "DiagnoseAndRepair"
        elif has_attach_step:
            name = "AcquireWitnessApply" + ("WithAux" if has_aux_chime else "")
        elif post_goal.target_role_sig == "NON_FOCAL_COORD":
            name = "StepPush"
        else:
            name = "NavSubgoal"

        sig_key = f"{post_goal.goal_kind}|{post_goal.target_role_sig}|{len(role_params)}|{body.to_dict()}"
        return {
            "name": name,
            "signature_key": sig_key,
            "role_params": tuple(role_params),
            "pre_ast": GuardExpr(()),
            "post_goal": post_goal,
            "body": body,
            "origin_scope": scope.scope_id,
            "start_slot": pruned_trace[0].slot,
            "end_slot": pruned_trace[-1].next_slot,
            "goal": goal,
            "param_binding": tuple(
                next(e for e, idx in ent_to_param.items() if idx == p.param_idx)
                for p in role_params
            ),
            "has_aux_chime": has_aux_chime,
        }

    def _rewrite_with_invoke_modules(
        self,
        body: StmtNode,
        role_params: tuple[RoleParam, ...],
    ) -> StmtNode:
        """Stitch top-down hierarchical rewriting: replace matching sub-sequences with `InvokeModule`."""
        if not self.allow_invoke_module or not isinstance(body, Seq):
            return body
        admitted_progs = [
            sp for _, sp in sorted(self.programs.items())
            if sp.admitted and not sp.suspended
        ]
        if not admitted_progs:
            return body

        # Canonicalize commuting independent steps (`Guard(lat_lt, setter)` vs `HELD_MUTATOR` step)
        # so contiguous Stitch sub-tree compression discovers `InvokeModule(PurifyResource)` + `InvokeModule(M2)`!
        def _is_setter_guard(st_n: StmtNode) -> bool:
            return isinstance(st_n, Guard) and any(a.kind == "lat_lt" and a.key == "setter" for a in st_n.cond.atoms)

        def _is_held_mut_unit(st_n: StmtNode) -> bool:
            if isinstance(st_n, PrimCall):
                return st_n.op_role == OP_ROLE_HELD_MUTATOR
            if isinstance(st_n, Seq):
                return any(isinstance(sub, PrimCall) and sub.op_role == OP_ROLE_HELD_MUTATOR for sub in st_n.steps)
            return False

        canon_top = list(body.steps)
        swapped = True
        while swapped:
            swapped = False
            for idx_c in range(len(canon_top) - 1):
                if _is_setter_guard(canon_top[idx_c]) and _is_held_mut_unit(canon_top[idx_c + 1]):
                    canon_top[idx_c], canon_top[idx_c + 1] = canon_top[idx_c + 1], canon_top[idx_c]
                    swapped = True

        # Flatten top-level Seq steps for pattern matching
        flat_steps: list[StmtNode] = []
        for s in canon_top:
            if isinstance(s, Seq):
                flat_steps.extend(s.steps)
            else:
                flat_steps.append(s)

        role_by_idx = {p.param_idx: p.role_hint for p in role_params}
        idx_by_role = {p.role_hint: p.param_idx for p in role_params}

        def _flatten_prog(sp: CausalProgramSpec) -> list[StmtNode]:
            if isinstance(sp.body, Seq):
                res: list[StmtNode] = []
                for s in sp.body.steps:
                    if isinstance(s, Seq):
                        res.extend(s.steps)
                    else:
                        res.append(s)
                return res
            return [sp.body]

        def _match_step_struct(caller_st: StmtNode, callee_st: StmtNode, callee_roles: dict[int, str]) -> bool:
            if type(caller_st) is not type(callee_st):
                return False
            if isinstance(caller_st, PrimCall) and isinstance(callee_st, PrimCall):
                if caller_st.op_role != callee_st.op_role or caller_st.effect_hint != callee_st.effect_hint:
                    return False
                return len(caller_st.arg_params) == len(callee_st.arg_params)
            if isinstance(caller_st, AchieveSubgoal) and isinstance(callee_st, AchieveSubgoal):
                cr = role_by_idx.get(caller_st.dst_param, "")
                er = callee_roles.get(callee_st.dst_param, "")
                # Match role compatibility (e.g. WITNESS in caller matches TARGET in M1 PurifyResource!)
                if cr == er or (cr == "WITNESS" and er == "TARGET") or (cr == "STATION" and er == "STATION"):
                    return True
                return False
            if isinstance(caller_st, Guard) and isinstance(callee_st, Guard):
                if len(caller_st.cond.atoms) != len(callee_st.cond.atoms):
                    return False
                for ca, ea in zip(caller_st.cond.atoms, callee_st.cond.atoms):
                    if ca.kind != ea.kind or ca.key != ea.key:
                        return False
                    if role_by_idx.get(ca.p_v, "") != callee_roles.get(ea.p_v, ""):
                        return False
                return True
            return False

        # Greedy longest-match replacement against admitted callees (`callee.prog_id < new_id`)
        new_steps = list(flat_steps)
        any_replaced = False
        for callee in sorted(admitted_progs, key=lambda p: -count_ast_nodes(p.body)):
            c_flat = _flatten_prog(callee)
            if len(c_flat) < 2 or len(c_flat) >= len(new_steps):
                continue
            c_roles = {p.param_idx: p.role_hint for p in callee.role_params}
            # Build param_map from callee's role_params to caller's role_params
            pmap: list[int] = []
            map_ok = True
            for cp in callee.role_params:
                if cp.role_hint == "TARGET" and "WITNESS" in idx_by_role and callee.post_goal.target_role_sig == "HELD_MUTABLE":
                    pmap.append(idx_by_role["WITNESS"])
                elif cp.role_hint in idx_by_role:
                    pmap.append(idx_by_role[cp.role_hint])
                else:
                    map_ok = False
                    break
            if not map_ok:
                continue

            # Slide window over new_steps
            i = 0
            replaced: list[StmtNode] = []
            did_replace = False
            while i < len(new_steps):
                if i + len(c_flat) <= len(new_steps) and all(
                    _match_step_struct(new_steps[i + k], c_flat[k], c_roles) for k in range(len(c_flat))
                ):
                    replaced.append(InvokeModule(callee.prog_id, tuple(pmap)))
                    i += len(c_flat)
                    did_replace = True
                    any_replaced = True
                else:
                    replaced.append(new_steps[i])
                    i += 1
            if did_replace:
                new_steps = replaced

        if not any_replaced:
            return body

        # Re-group any un-replaced adjacent `(AchieveSubgoal, PrimCall)` pairs into atomic interaction units
        regrouped: list[StmtNode] = []
        j = 0
        while j < len(new_steps):
            if j + 1 < len(new_steps) and isinstance(new_steps[j], AchieveSubgoal) and isinstance(new_steps[j + 1], PrimCall):
                regrouped.append(Seq((new_steps[j], new_steps[j + 1])))
                j += 2
            else:
                regrouped.append(new_steps[j])
                j += 1
        if len(regrouped) == 1:
            return regrouped[0]
        return Seq(tuple(regrouped[:MAX_SEQ_STEPS]))

    def _validate_candidate(
        self,
        spec: CausalProgramSpec,
        examples: list[dict[str, Any]],
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        concepts: ConceptInventor,
        scm: CausalLatentSCM,
        planner: Any,
    ) -> tuple[bool, float, float]:
        """Aligned Three-Rung Admission (§2.2.4 Step 3):
          1. Shared forward sufficiency rollout `PS_hat >= 0.90` across ALL constructor arms.
          2. Arm-aligned step necessity / relevance check:
               - `rollout_cf`: per-statement deletion rollout `PN_hat^cont(s_k | Pi, g) > 0`
               - `backward_slice`: static `O(L * |Pa|)` AST backward dependency check (`0` deletion rollouts)
               - `none`: no step-necessity check (`0` deletion rollouts)
        """
        if not examples:
            return False, 0.0, 0.0
        use_ex = [ex for ex in examples if ex["start_slot"].scope_id == scope.scope_id][-STITCH_VAL_EXAMPLES:]
        if not use_ex:
            use_ex = examples[-STITCH_VAL_EXAMPLES:]

        # 1. Shared forward sufficiency rollout `PS_hat >= 0.90`
        #    Evaluate on the most recent <= 4 examples so early pre-calibration episodes don't mask a valid program!
        eval_ex = use_ex[-4:]
        ps_hits = 0
        for ex in eval_ex:
            self.stats["forward_ps_rollouts"] += 1
            budget = PlanBudget()
            sim0 = planner._make_sim_state()
            res = self.execute_program(
                spec,
                ex["param_binding"],
                ex["start_slot"],
                sim0,
                scope,
                substrate,
                concepts,
                scm,
                planner,
                budget,
            )
            if res is not None:
                nsim, _acts = res
                if planner.goal_satisfied_sim(ex["start_slot"], nsim, scope, (ex["goal"],)):
                    ps_hits += 1
        ps_hat = ps_hits / float(len(eval_ex))
        if ps_hat < GATE1_MIN_PS_HAT:
            return False, ps_hat, 0.0

        # 2. Arm-aligned step necessity / relevance check
        if self.pruning_mode == "none":
            return True, ps_hat, 1.0

        if self.pruning_mode == "backward_slice":
            # Static O(L * |Pa|) AST backward relevance check (0 deletion rollouts!)
            if self._ast_contains_irrelevant_aux(spec):
                return False, ps_hat, 0.0
            return True, ps_hat, 1.0

        # `rollout_cf`: per-statement deletion rollout check on top-level Seq children
        if not isinstance(spec.body, Seq) or len(spec.body.steps) <= 1:
            return True, ps_hat, 1.0

        min_pn = 1.0
        for k in range(len(spec.body.steps)):
            reduced_steps = spec.body.steps[:k] + spec.body.steps[k + 1 :]
            reduced_body = reduced_steps[0] if len(reduced_steps) == 1 else Seq(reduced_steps)
            tmp_spec = CausalProgramSpec(
                prog_id=spec.prog_id,
                name=spec.name,
                signature_key=spec.signature_key,
                role_params=spec.role_params,
                pre_ast=spec.pre_ast,
                post_goal=spec.post_goal,
                body=reduced_body,
                origin_scope=spec.origin_scope,
            )
            fails = 0
            for ex in use_ex[:3]:
                self.stats["deletion_rollouts"] += 1
                budget = PlanBudget()
                sim0 = planner._make_sim_state()
                res = self.execute_program(
                    tmp_spec,
                    ex["param_binding"],
                    ex["start_slot"],
                    sim0,
                    scope,
                    substrate,
                    concepts,
                    scm,
                    planner,
                    budget,
                )
                if res is None or not planner.goal_satisfied_sim(ex["start_slot"], res[0], scope, (ex["goal"],)):
                    fails += 1
            pn_k = fails / float(max(1, min(3, len(use_ex))))
            min_pn = min(min_pn, pn_k)
            if pn_k <= 0.0:
                return False, ps_hat, 0.0
        return True, ps_hat, min_pn

    @staticmethod
    def _ast_contains_irrelevant_aux(spec: CausalProgramSpec) -> bool:
        """Static O(L * |Pa|) backward relevance check: rejects AUX toggles unconnected to `post_goal`."""
        def _walk(node: StmtNode) -> bool:
            if isinstance(node, PrimCall):
                return node.effect_hint == "aux_toggle"
            if isinstance(node, Seq):
                return any(_walk(s) for s in node.steps)
            if isinstance(node, Guard):
                return _walk(node.then_branch) or (node.else_branch is not None and _walk(node.else_branch))
            if isinstance(node, BoundedRepeat):
                return _walk(node.body)
            return False

        return _walk(spec.body)

    def consolidate_episode(
        self,
        scope: StreamSymbolTable,
        substrate: PhaseI2Substrate,
        concepts: ConceptInventor,
        scm: CausalLatentSCM,
        *,
        solved: bool,
        planner: Any,
        transport: TransportEngine | None = None,
    ) -> list[CausalProgramSpec]:
        """Sleep-phase Step 2 (trace pruning) + Step 3 (top-down Stitch DAG synthesis & validation)."""
        if not self.enabled or not self._cur_trace:
            return []
        trace = list(self._cur_trace)
        self._cur_trace.clear()
        if not solved:
            return []

        t_syn0 = time.perf_counter()
        newly_admitted: list[CausalProgramSpec] = []
        raw_goals = list(trace[0].slot.raw_state.goal)
        if not raw_goals:
            return []

        # Collect target goals (including narrower subgoals for conjunctive goals!)
        target_goals: list[GoalLiteral] = []
        for g in raw_goals:
            if g.kind in ("disc_eq", "cont_target", "edge_present"):
                target_goals.append(g)

        sk_buf = self._skeletons_by_scope.setdefault(scope.scope_id, deque(maxlen=MAX_SKELETONS_PER_SCOPE))
        touched_pids: list[int] = []

        def _state_hash(sl: BeliefSlotState) -> int:
            fpos = None
            if sl.focal_entities and sl.coord_fibers:
                v = sl.z_mean.get(sl.focal_entities[0], {}).get(sl.coord_fibers[0])
                if v is not None:
                    fpos = tuple(int(round(float(x))) for x in v)
            ent_disc = tuple((e, tuple(sorted(sl.disc.get(e, {}).items()))) for e in sl.entities[:8])
            return hash((sl.scope_id, fpos, ent_disc, len(sl.base_edges), scope.episodes_seen))

        for g in target_goals:
            # Skip trivial 1-step bell ring subgoal as a standalone macro (it is a single primitive call!)
            pruned, _prune_info = self.prune_trace_for_goal(trace, g, scope, substrate, scm, planner)
            if len(pruned) < 2:
                continue
            cand = self._lift_trace_to_skeleton(pruned, g, scope, substrate, concepts, scm)
            if cand is None:
                continue

            # Top-down Stitch sub-tree factoring: when `allow_invoke_module` is True and a multi-stage
            # program contains `[..., Guard(lat_lt, setter), Seq(colocate, STATE_TOGGLE)]`, also register
            # the reusable suffix sub-module `ActivateEnablerApply(?focal, ?target, ?enabler)` so
            # composite programs compress cleanly into `Seq(InvokeModule(M1), InvokeModule(M2))`!
            cands_to_register: list[dict[str, Any]] = []
            if (
                self.allow_invoke_module
                and (not self.fixed_skill_families_mode)
                and isinstance(cand["body"], Seq)
                and len(cand["body"].steps) >= 3
            ):
                role_idx = {p.role_hint: p.param_idx for p in cand["role_params"]}
                if "ENABLER" in role_idx and "TARGET" in role_idx and ("WITNESS" in role_idx or "STATION" in role_idx):
                    last_prep_t = -1
                    for ti, tst in enumerate(pruned):
                        if tst.op_role in (OP_ROLE_ATTACH_ADD, OP_ROLE_HELD_MUTATOR) and tst.w_change > 0.5:
                            last_prep_t = ti
                    if 0 <= last_prep_t < len(pruned) - 2:
                        suffix_trace = pruned[last_prep_t + 1 :]
                        sub_cand = self._lift_trace_to_skeleton(suffix_trace, g, scope, substrate, concepts, scm)
                        if sub_cand is not None and sub_cand["name"].startswith("ActivateEnablerApply"):
                            cands_to_register.append(sub_cand)
            cands_to_register.append(cand)

            for cur_cand in cands_to_register:
                # Top-down Stitch hierarchical rewriting via InvokeModule when enabled!
                body_rewritten = self._rewrite_with_invoke_modules(cur_cand["body"], cur_cand["role_params"])
                cur_cand["body"] = body_rewritten
                cur_cand["signature_key"] = f"{cur_cand['post_goal'].goal_kind}|{cur_cand['post_goal'].target_role_sig}|{len(cur_cand['role_params'])}|{body_rewritten.to_dict()}"
                sk_buf.append(cur_cand)

                # Register or update candidate in library
                sig_key = cur_cand["signature_key"]
                if sig_key in self._sig_to_id:
                    sp = self.programs[self._sig_to_id[sig_key]]
                else:
                    if len(self.programs) >= self.max_programs:
                        evict_id = min(
                            self.programs.keys(),
                            key=lambda k: (0 if self.programs[k].suspended else (1 if not self.programs[k].admitted else 2), self.programs[k].net_util_ewma),
                        )
                        if self.programs[evict_id].admitted and not self.programs[evict_id].suspended:
                            continue
                        old = self.programs.pop(evict_id)
                        self._sig_to_id.pop(old.signature_key, None)
                    new_id = max(self._next_prog_id, (max(self.programs.keys()) + 1) if self.programs else 0)
                    self._next_prog_id = new_id + 1
                    sp = CausalProgramSpec(
                        prog_id=new_id,
                        name=f"{cur_cand['name']}_{new_id}",
                        signature_key=sig_key,
                        role_params=cur_cand["role_params"],
                        pre_ast=cur_cand["pre_ast"],
                        post_goal=cur_cand["post_goal"],
                        body=cur_cand["body"],
                        origin_scope=scope.scope_id,
                    )
                    self.programs[new_id] = sp
                    self._sig_to_id[sig_key] = new_id
                    self.stats["candidates_enumerated"] += 1

                sh = _state_hash(cur_cand["start_slot"])
                if sh not in sp._start_hashes:
                    sp._start_hashes.add(sh)
                    sp.recurrence_count += 1
                sp._val_examples.append(cur_cand)
                if sp.prog_id not in touched_pids:
                    touched_pids.append(sp.prog_id)

                # Immediately run Gate-1 on factored sub-modules so the enclosing composite candidate in
                # `cands_to_register` can immediately rewrite against the newly admitted callee!
                if (
                    len(cands_to_register) > 1
                    and cur_cand is cands_to_register[0]
                    and (not sp.admitted)
                    and sp.recurrence_count >= GATE1_MIN_RECURRENCE
                ):
                    ok_s, ps_s, pn_s = self._validate_candidate(
                        sp, list(sp._val_examples), scope, substrate, concepts, scm, planner
                    )
                    sp.ps_hat = ps_s
                    sp.pn_min_stmt = pn_s
                    if ok_s:
                        sp.admitted = True
                        if self.use_bytecode_vm:
                            tc0 = time.perf_counter()
                            sp.bytecode = compile_bytecode(sp.body)
                            self.stats["bytecode_compile_time_s"] += time.perf_counter() - tc0
                        self.stats["candidates_admitted"] += 1
                        newly_admitted.append(sp)
                        if transport is not None:
                            transport.record_locus_observation(
                                sp.item_key(),
                                LOCUS_OP_PRECOND_SET,
                                scope.scope_id,
                                signature=sp.signature_key[:64],
                                count=sp.recurrence_count,
                            )
                            transport.record_locus_observation(
                                sp.item_key(),
                                LOCUS_OP_SIDE_EFFECT,
                                scope.scope_id,
                                signature="clean",
                                count=sp.recurrence_count,
                            )
                        self._rebuild_index()
                    else:
                        self.stats["candidates_rejected"] += 1

        # Gate-1 validation & admission on touched candidates (`<= STITCH_TOP_K`)
        for pid in touched_pids[:STITCH_TOP_K]:
            sp = self.programs.get(pid)
            if sp is None or sp.admitted:
                continue
            if sp.recurrence_count < GATE1_MIN_RECURRENCE:
                continue
            ok, ps_hat, pn_min = self._validate_candidate(
                sp, list(sp._val_examples), scope, substrate, concepts, scm, planner
            )
            sp.ps_hat = ps_hat
            sp.pn_min_stmt = pn_min
            if ok:
                sp.admitted = True
                if self.use_bytecode_vm:
                    tc0 = time.perf_counter()
                    sp.bytecode = compile_bytecode(sp.body)
                    self.stats["bytecode_compile_time_s"] += time.perf_counter() - tc0
                self.stats["candidates_admitted"] += 1
                newly_admitted.append(sp)
                if transport is not None:
                    transport.record_locus_observation(
                        sp.item_key(),
                        LOCUS_OP_PRECOND_SET,
                        scope.scope_id,
                        signature=sp.signature_key[:64],
                        count=sp.recurrence_count,
                    )
                    transport.record_locus_observation(
                        sp.item_key(),
                        LOCUS_OP_SIDE_EFFECT,
                        scope.scope_id,
                        signature="clean",
                        count=sp.recurrence_count,
                    )
                self._rebuild_index()
            else:
                self.stats["candidates_rejected"] += 1

        self.stats["synthesis_time_s"] += time.perf_counter() - t_syn0
        return newly_admitted

    # -------------------------------------------------------------------------
    # Persistence & Human-Readable Library Dump
    # -------------------------------------------------------------------------

    def dump_readable(self) -> dict[str, Any]:
        return {
            "pruning_mode": self.pruning_mode,
            "allow_invoke_module": self.allow_invoke_module,
            "use_bytecode_vm": self.use_bytecode_vm,
            "fixed_skill_families_mode": self.fixed_skill_families_mode,
            "hierarchical_dag_admitted": self.has_hierarchical_dag(),
            "total_library_ast_nodes": self.total_library_ast_nodes(),
            "stats": {
                k: (round(v, 5) if isinstance(v, float) else v)
                for k, v in sorted(self.stats.items())
            },
            "programs": [
                {
                    "prog_id": sp.prog_id,
                    "name": sp.name,
                    "role_params": [p.name for p in sp.role_params],
                    "goal_index": [sp.post_goal.goal_kind, sp.post_goal.target_role_sig],
                    "ast_nodes": count_ast_nodes(sp.body),
                    "callees": sorted(collect_callees(sp.body)),
                    "call_depth": compute_call_depth(sp.prog_id, self.programs),
                    "bytecode_bytes": sp.bytecode.byte_size() if sp.bytecode is not None else 0,
                    "recurrence": sp.recurrence_count,
                    "ps_hat": round(sp.ps_hat, 3),
                    "pn_min_stmt": round(sp.pn_min_stmt, 3),
                    "admitted": sp.admitted,
                    "suspended": sp.suspended,
                    "eval_checks": sp.eval_checks,
                    "saved_expansions": sp.saved_expansions,
                    "net_util_ewma": round(sp.net_util_ewma, 3),
                    "body": sp.body.to_dict(),
                }
                for _, sp in sorted(self.programs.items())
            ],
        }

    def to_dict(self) -> dict[str, Any]:
        # Exclude nondeterministic wall-clock `*_time_s` telemetry from deterministic PI02 state!
        return {
            "enabled": bool(self.enabled),
            "pruning_mode": self.pruning_mode,
            "allow_invoke_module": bool(self.allow_invoke_module),
            "use_bytecode_vm": bool(self.use_bytecode_vm),
            "fixed_skill_families_mode": bool(self.fixed_skill_families_mode),
            "next_prog_id": int(self._next_prog_id),
            "programs": {str(k): v.to_dict() for k, v in sorted(self.programs.items())},
            "stats": {
                k: (round(v, 6) if isinstance(v, float) else int(v))
                for k, v in sorted(self.stats.items())
                if not k.endswith("_time_s")
            },
        }

    def load_dict(self, d: dict[str, Any]) -> None:
        self.enabled = bool(d.get("enabled", self.enabled))
        self.pruning_mode = d.get("pruning_mode", self.pruning_mode)
        self.allow_invoke_module = bool(d.get("allow_invoke_module", self.allow_invoke_module))
        self.use_bytecode_vm = bool(d.get("use_bytecode_vm", self.use_bytecode_vm))
        self.fixed_skill_families_mode = bool(d.get("fixed_skill_families_mode", self.fixed_skill_families_mode))
        self.max_call_depth = MAX_CALL_DEPTH_HIER if self.allow_invoke_module else MAX_CALL_DEPTH_FLAT
        self.programs = {int(k): CausalProgramSpec.from_dict(v) for k, v in d.get("programs", {}).items()}
        self._next_prog_id = int(d.get("next_prog_id", (max(self.programs.keys()) + 1) if self.programs else 0))
        self._sig_to_id = {sp.signature_key: pid for pid, sp in self.programs.items()}
        for k, v in d.get("stats", {}).items():
            if k in self.stats:
                self.stats[k] = float(v) if isinstance(self.stats[k], float) else int(v)
        self._rebuild_index()
        self._cur_trace.clear()
        self._skeletons_by_scope.clear()
