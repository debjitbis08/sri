"""Engine 2: CausalLinkAndWavefrontPlanner.

Implements Section 4.2 of `docs/phase-h-general-core-reset.md`:
  1. `AC-3` / MAC variable contraction binding existential query vars (`-1, -2, ...`)
     to candidate concrete entities in `S_t` (with Yoneda domain ordering).
  2. `SNLP` Causal-Link Partial-Order Planning (`|S| <= 12` abstract steps):
     selecting supporting operators or Mode-Bridge steps, recording causal links
     `s_prod --c--> s_cons`, and resolving delete/overwrite threats via Promotion/Demotion
     with incremental DAG transitive closure (`O(|S|^2)`).
  3. Causal-Graph (`CG`) SCC Mode-Bridge wavefronts (automatically coupling `(coord, dir)`),
     with formal 3-part concrete forward verification `(C1) Frame Invariance`,
     `(C2) Guard Satisfaction`, `(C3) Bridge Target Hit`, plus two-way refinement:
       - Case A: Cut-Set Guard Escalation to `SNLP` on `UNSAT`;
       - Case B: `CEGAR` blame-variable refinement (cap `M_max = 1,024`) or `SNLP` step splitting.
  4. Finite-horizon reward allocation (`"maximize_reward"`) via single-entity mode wavefronts
     and bounded branch-and-bound (`<= 64` macro evaluations).
  5. Optional ablation controls (`position_only_wavefront_no_cegar`, `ac3_no_snlp_threats`,
     `naive_relstate_astar`) sharing the exact same frozen codebase.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
from typing import Any, Callable, Iterable, Sequence

from .grounder import check_relational_modifier
from .inducer import (
    EffectSchema,
    Literal,
    ModeRuleCell,
    OrthogonalRuleAndGoalInducer,
    RuleHypothesis,
    apply_effect_schema,
    eval_literal,
    match_precond,
)
from .types import (
    ActionCall,
    EpistemicStatus,
    GoalLiteral,
    RelState,
    augment_coord_relations,
    derived_rel_adj_any,
    is_derived_rel,
)
from .yoneda import YonedaTypeProfiler


# ---------------------------------------------------------------------------
# Internal Unified Conditions & Plan Structures
# ---------------------------------------------------------------------------

# Condition tuple formats:
#   ("disc_eq", eid, attr_id, val)
#   ("disc_neq", eid, attr_id, val)
#   ("edge", src_e, rel_id, dst_e)
#   ("not_edge_any_dst", src_e, rel_id)
#   ("cont_eq", eid, fiber_id, target_vec_tuple)
Condition = tuple[Any, ...]

# State variable key formats for Causal Graph & Mode Tuple V_M:
#   ("disc", eid, attr_id)
#   ("cont", eid, fiber_id)
#   ("edge_src", eid, rel_id)
VarKey = tuple[Any, ...]


def condition_holds(cond: Condition, state: RelState) -> bool:
    kind = cond[0]
    if kind == "disc_eq":
        _, eid, ak, val = cond
        return state.disc_attrs.get(eid, {}).get(ak) == val
    if kind == "disc_neq":
        _, eid, ak, val = cond
        ad = state.disc_attrs.get(eid, {})
        return ak in ad and ad[ak] != val
    if kind == "edge":
        _, s, r, d = cond
        return check_relational_modifier(state, s, r, d)
    if kind == "not_edge_any_dst":
        _, s, r = cond
        return not any(es == s and er == r for es, er, _ed in state.edges)
    if kind == "cont_eq":
        _, eid, fk, target = cond
        vec = state.cont_attrs.get(eid, {}).get(fk)
        if vec is None or len(vec) != len(target):
            return False
        return all(abs(a - b) <= 1e-3 for a, b in zip(vec, target))
    return False


def goals_satisfied(goals: Sequence[GoalLiteral], state: RelState) -> bool:
    if not goals:
        return False
    for g in goals:
        if g.kind == "maximize_reward":
            return False
        if g.kind == "disc_eq":
            if state.disc_attrs.get(g.src, {}).get(g.key) != g.target:
                return False
        elif g.kind == "edge_present":
            assert isinstance(g.target, int)
            if not check_relational_modifier(state, g.src, g.key, g.target):
                return False
        elif g.kind == "cont_target":
            assert isinstance(g.target, tuple)
            vec = state.cont_attrs.get(g.src, {}).get(g.key)
            if vec is None or len(vec) != len(g.target):
                return False
            if any(abs(a - b) > 1e-3 for a, b in zip(vec, g.target)):
                return False
    return True


def goal_to_condition(g: GoalLiteral) -> Condition | None:
    if g.kind == "disc_eq":
        return ("disc_eq", g.src, g.key, int(g.target))  # type: ignore[arg-type]
    if g.kind == "edge_present":
        return ("edge", g.src, g.key, int(g.target))  # type: ignore[arg-type]
    if g.kind == "cont_target":
        assert isinstance(g.target, tuple)
        return ("cont_eq", g.src, g.key, tuple(round(float(x), 4) for x in g.target))
    return None


def changed_state_vars(prev_state: RelState, next_state: RelState) -> set[VarKey]:
    """Compute exact set of state variables mutated between `prev_state` and `next_state`."""
    changed: set[VarKey] = set()
    prev_ents = set(prev_state.entities)
    next_ents = set(next_state.entities)
    for eid in prev_ents & next_ents:
        pd = prev_state.disc_attrs.get(eid, {})
        nd = next_state.disc_attrs.get(eid, {})
        for ak in set(pd.keys()) | set(nd.keys()):
            if pd.get(ak) != nd.get(ak):
                changed.add(("disc", eid, ak))
        pc = prev_state.cont_attrs.get(eid, {})
        nc = next_state.cont_attrs.get(eid, {})
        for fk in set(pc.keys()) | set(nc.keys()):
            pv = pc.get(fk)
            nv = nc.get(fk)
            if pv is None or nv is None or len(pv) != len(nv) or any(abs(a - b) > 1e-4 for a, b in zip(pv, nv)):
                changed.add(("cont", eid, fk))
    p_edges = {e for e in prev_state.edges if not is_derived_rel(e[1])}
    n_edges = {e for e in next_state.edges if not is_derived_rel(e[1])}
    for s, r, _d in (p_edges ^ n_edges):
        changed.add(("edge_src", s, r))
    return changed


# ---------------------------------------------------------------------------
# Causal Graph (CG) & Mode SCC Extraction (Helmert 2006)
# ---------------------------------------------------------------------------

def _tarjan_scc(nodes: Iterable[VarKey], adj: dict[VarKey, set[VarKey]]) -> dict[VarKey, set[VarKey]]:
    index_counter = 0
    stack: list[VarKey] = []
    on_stack: set[VarKey] = set()
    indices: dict[VarKey, int] = {}
    lowlink: dict[VarKey, int] = {}
    node_to_scc: dict[VarKey, set[VarKey]] = {}

    def strongconnect(v: VarKey) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, ()):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: set[VarKey] = set()
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.add(w)
                if w == v:
                    break
            for member in comp:
                node_to_scc[member] = comp

    for n in nodes:
        if n not in indices:
            strongconnect(n)
    return node_to_scc


def build_mode_variables(
    target_var: VarKey,
    state: RelState,
    inducer: OrthogonalRuleAndGoalInducer,
    *,
    position_only: bool = False,
) -> tuple[VarKey, ...]:
    """Compute coupled mode variable tuple `V_M` via Causal-Graph SCC + self-transitionable ancestors.

    Automatically couples `(focal, coord)` with `(focal, dir)` when `forward` reads `dir`
    and `turn` self-mutates `dir`, while keeping external objects (`door.state`, `holds`, etc.)
    clamped in `V_bar`.
    """
    if position_only:
        return (target_var,)

    target_ent = target_var[1]
    rules = inducer.all_active_rules()

    nodes: set[VarKey] = {target_var}
    adj: dict[VarKey, set[VarKey]] = {}
    rev_adj: dict[VarKey, set[VarKey]] = {}
    self_mutable_vars: set[VarKey] = set()

    def _add_edge(u: VarKey, v: VarKey) -> None:
        nodes.add(u)
        nodes.add(v)
        adj.setdefault(u, set()).add(v)
        rev_adj.setdefault(v, set()).add(u)

    for cell, hyp in rules:
        eff = cell.effect
        # Only analyze single-entity / focal transitions for building the causal graph around target_ent
        # Map core var 0 (focal or arg0) to target_ent
        if eff.n_effect_vars == 0:
            continue
        mutated: set[VarKey] = set()
        for vi, ak, _nv in eff.disc_sets:
            if vi == 0:
                mutated.add(("disc", target_ent, ak))
        for vi, fk, _dv in eff.cont_deltas:
            if vi == 0:
                mutated.add(("cont", target_ent, fk))
        for vi, r, _vj in eff.edge_adds:
            if vi == 0 and any(dvi == 0 and dr == r for dvi, dr, _ in eff.edge_dels):
                mutated.add(("edge_src", target_ent, r))
        # Also handle graph move where args=(target_node,) -> var 0 is target_node, var 1 is focal!
        if eff.n_args >= 1 and eff.n_focal >= 1:
            f_vi = eff.n_args
            for vi, r, _vj in eff.edge_adds:
                if vi == f_vi and any(dvi == f_vi and dr == r for dvi, dr, _ in eff.edge_dels):
                    mutated.add(("edge_src", target_ent, r))

        if not mutated:
            continue

        # Identify variables on target_ent read in hyp.precond
        read_vars: set[VarKey] = set()
        for lit in hyp.precond:
            if lit.kind in ("disc_eq", "disc_neq") and lit.args[0] == 0:
                read_vars.add(("disc", target_ent, lit.args[1]))

        # Self-transitionable internal mode variable (mutates only itself on target_ent, no external effects)
        has_external_effect = (
            len(eff.ent_removes) > 0
            or any(vi != 0 for vi, _, _ in eff.disc_sets)
            or any(vi != 0 for vi, _, _ in eff.cont_deltas)
            or (eff.n_args == 0 and len(eff.edge_adds) > 0 and not any(dvi == 0 for dvi, _, _ in eff.edge_dels))
        )
        if not has_external_effect and len(mutated) == 1:
            self_mutable_vars.update(mutated)

        # Add CG edges: read -> mutated, and co-mutated <-> co-mutated
        for u in read_vars:
            for v in mutated:
                _add_edge(u, v)
        mut_list = list(mutated)
        for i in range(len(mut_list)):
            for j in range(i + 1, len(mut_list)):
                _add_edge(mut_list[i], mut_list[j])
                _add_edge(mut_list[j], mut_list[i])

    scc_map = _tarjan_scc(nodes, adj)
    mode_set: set[VarKey] = set(scc_map.get(target_var, {target_var}))

    # Include self-transitionable internal ancestors on target_ent (e.g., `(focal, dir)` for `(focal, coord)`)
    queue = deque(mode_set)
    visited = set(mode_set)
    while queue:
        cur = queue.popleft()
        for pred in rev_adj.get(cur, ()):
            if pred not in visited and pred in self_mutable_vars and pred[1] == target_ent:
                visited.add(pred)
                mode_set.add(pred)
                queue.append(pred)

    return tuple(sorted(mode_set, key=lambda vk: (vk[0], vk[1], vk[2])))


def _extract_mode_signature(state: RelState, mode_vars: Sequence[VarKey]) -> tuple[Any, ...]:
    vals: list[Any] = []
    for vk in mode_vars:
        kind, eid, key = vk
        if kind == "disc":
            vals.append(state.disc_attrs.get(eid, {}).get(key))
        elif kind == "cont":
            vec = state.cont_attrs.get(eid, {}).get(key)
            vals.append(tuple(round(float(x), 3) for x in vec) if vec is not None else None)
        elif kind == "edge_src":
            dsts = tuple(sorted(d for s, r, d in state.edges if s == eid and r == key))
            vals.append(dsts)
    return tuple(vals)


# ---------------------------------------------------------------------------
# Wavefront Bridge Result & Concrete Verifier (Section 4.2.2)
# ---------------------------------------------------------------------------

@dataclass
class BridgeResult:
    status: str  # "SOUND" | "BLOCKED_GUARD" | "SPLIT_TO_SNLP" | "UNSAT"
    actions: tuple[ActionCall, ...] = ()
    end_state: RelState | None = None
    blocking_guards: tuple[Condition, ...] = ()
    split_var: VarKey | None = None
    split_action: ActionCall | None = None
    expanded_states: int = 0
    cegar_refinements: int = 0


# ---------------------------------------------------------------------------
# SNLP Partial-Order Plan Representation (McAllester & Rosenblitt 1991)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlanStep:
    step_id: int
    kind: str  # "START" | "GOAL" | "OP" | "BRIDGE"
    # For "OP":
    act_id: int = -1
    mode_id: int = -1
    action_call: ActionCall | None = None
    binding: tuple[tuple[int, int], ...] = ()
    effect: EffectSchema | None = None
    preconds: tuple[Condition, ...] = ()
    # For "BRIDGE":
    bridge_target: Condition | None = None
    bridge_mode_vars: tuple[VarKey, ...] = ()
    bridge_blocked_guards: tuple[Condition, ...] = ()
    # Penalty for stochastic / untrusted steps
    step_cost: float = 1.0


@dataclass(frozen=True)
class CausalLink:
    prod: int
    cond: Condition
    cons: int


@dataclass
class PartialPlan:
    steps: tuple[PlanStep, ...]
    orderings: frozenset[tuple[int, int]]
    links: tuple[CausalLink, ...]
    open_conds: tuple[tuple[Condition, int], ...]
    cost: float = 0.0

    def can_order(self, a: int, b: int) -> bool:
        if a == b:
            return False
        # Check if b reaches a in current DAG (O(|S|^2), |S| <= 12)
        if (b, a) in self.orderings:
            return False
        # BFS from b to see if a is reachable
        visited = {b}
        q = deque([b])
        while q:
            cur = q.popleft()
            for x, y in self.orderings:
                if x == cur and y not in visited:
                    if y == a:
                        return False
                    visited.add(y)
                    q.append(y)
        return True

    def is_ordered_before(self, a: int, b: int) -> bool:
        if (a, b) in self.orderings:
            return True
        visited = {a}
        q = deque([a])
        while q:
            cur = q.popleft()
            for x, y in self.orderings:
                if x == cur and y not in visited:
                    if y == b:
                        return True
                    visited.add(y)
                    q.append(y)
        return False

    def with_ordering(self, a: int, b: int) -> frozenset[tuple[int, int]]:
        return self.orderings | {(a, b)}

    def topological_order(self) -> list[PlanStep] | None:
        ids = [s.step_id for s in self.steps]
        indeg = {i: 0 for i in ids}
        adj: dict[int, list[int]] = {i: [] for i in ids}
        for a, b in self.orderings:
            if a in adj and b in indeg:
                adj[a].append(b)
                indeg[b] += 1
        # Deterministic priority: START first, GOAL last, then step_id
        ready = sorted(i for i, d in indeg.items() if d == 0)
        order: list[int] = []
        while ready:
            # Prefer non-GOAL steps before GOAL
            non_goal = [i for i in ready if i != 1]
            cur = non_goal[0] if non_goal else ready[0]
            ready.remove(cur)
            order.append(cur)
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
                    ready.sort()
        if len(order) != len(ids):
            return None
        by_id = {s.step_id: s for s in self.steps}
        return [by_id[i] for i in order]


def _step_clobbers_condition(step: PlanStep, cond: Condition, focal_entities: tuple[int, ...]) -> bool:
    """Return True if `step` deletes or overwrites protected condition `cond`."""
    if step.kind in ("START", "GOAL"):
        return False

    ckind = cond[0]
    if step.kind == "BRIDGE":
        # A Bridge clobbers spatial derived edges ONLY if it mutates a spatial `cont` variable;
        # turning in place (`disc` only) does NOT clobber spatial adjacency!
        cont_moved_ents = {vk[1] for vk in step.bridge_mode_vars if vk[0] == "cont"}
        if ckind == "edge":
            _, s, r, d = cond
            if is_derived_rel(r) and (s in cont_moved_ents or d in cont_moved_ents):
                return True
            if ("edge_src", s, r) in step.bridge_mode_vars:
                return True
        elif ckind == "cont_eq":
            _, eid, fk, _ = cond
            if ("cont", eid, fk) in step.bridge_mode_vars:
                return True
        elif ckind == "disc_eq":
            _, eid, ak, _ = cond
            if ("disc", eid, ak) in step.bridge_mode_vars:
                return True
        return False

    # kind == "OP"
    eff = step.effect
    if eff is None:
        return False
    b = dict(step.binding)
    if ckind == "disc_eq":
        _, eid, ak, val = cond
        for vi, e_ak, e_nv in eff.disc_sets:
            if b.get(vi) == eid and e_ak == ak and e_nv != val:
                return True
    elif ckind == "disc_neq":
        _, eid, ak, val = cond
        for vi, e_ak, e_nv in eff.disc_sets:
            if b.get(vi) == eid and e_ak == ak and e_nv == val:
                return True
    elif ckind == "edge":
        _, s, r, d = cond
        for vi, er, vj in eff.edge_dels:
            if b.get(vi) == s and er == r and b.get(vj) == d:
                return True
        if is_derived_rel(r):
            moved = {b.get(vi) for vi, _, _ in eff.cont_deltas} | {b.get(vi) for vi, _ in eff.cont_removes}
            if s in moved or d in moved:
                return True
        # Removing entity s or d deletes edge
        rems = {b.get(vi) for vi in eff.ent_removes}
        if s in rems or d in rems:
            return True
    elif ckind == "not_edge_any_dst":
        _, s, r = cond
        for vi, er, _vj in eff.edge_adds:
            if b.get(vi) == s and er == r:
                return True
    elif ckind == "cont_eq":
        _, eid, fk, _tgt = cond
        for vi, efk, _dv in eff.cont_deltas:
            if b.get(vi) == eid and efk == fk:
                return True
    return False


# ---------------------------------------------------------------------------
# Engine 2: CausalLinkAndWavefrontPlanner
# ---------------------------------------------------------------------------

class CausalLinkAndWavefrontPlanner:
    """AC-3 + SNLP + CG/CEGAR Mode-Bridge Wavefront Planner + Finite-Horizon Reward Allocator."""

    def __init__(
        self,
        inducer: OrthogonalRuleAndGoalInducer,
        yoneda: YonedaTypeProfiler,
        *,
        max_snlp_steps: int = 12,
        max_snlp_nodes: int = 384,
        m_max_wavefront: int = 1024,
        max_bb_evals: int = 64,
        position_only_wavefront_no_cegar: bool = False,
        ac3_no_snlp_threats: bool = False,
        naive_relstate_astar: bool = False,
        astar_max_expansions: int = 2000,
    ) -> None:
        self.inducer = inducer
        self.yoneda = yoneda
        self.max_snlp_steps = max_snlp_steps
        self.max_snlp_nodes = max_snlp_nodes
        self.m_max_wavefront = m_max_wavefront
        self.max_bb_evals = max_bb_evals
        self.position_only_wavefront_no_cegar = position_only_wavefront_no_cegar
        self.ac3_no_snlp_threats = ac3_no_snlp_threats
        self.naive_relstate_astar = naive_relstate_astar
        self.astar_max_expansions = astar_max_expansions

        # Cached concrete plan for O(1) unsurprised execution
        self._cached_plan: deque[ActionCall] = deque()
        self._cached_goal_sig: Any = None

        # Runtime/scientific telemetry counters
        self.stats: dict[str, int] = {
            "plan_calls": 0,
            "cache_hits": 0,
            "snlp_nodes_expanded": 0,
            "snlp_threats_resolved": 0,
            "wavefront_calls": 0,
            "wavefront_states_expanded": 0,
            "concrete_verifications": 0,
            "soundness_violations": 0,
            "cutset_escalations": 0,
            "cegar_refinements": 0,
            "cegar_step_splits": 0,
            "bb_evals": 0,
            "astar_expansions": 0,
        }

    def clear_cache(self) -> None:
        self._cached_plan.clear()
        self._cached_goal_sig = None

    def next_cached_action(self, state: RelState, goal_sig: Any) -> ActionCall | None:
        if self._cached_goal_sig != goal_sig or not self._cached_plan:
            return None
        nxt = self._cached_plan[0]
        if nxt in state.available_actions:
            self._cached_plan.popleft()
            self.stats["cache_hits"] += 1
            return nxt
        self._cached_plan.clear()
        return None

    # -----------------------------------------------------------------------
    # Step 1: AC-3 / MAC Existential Goal Variable Contraction
    # -----------------------------------------------------------------------

    def bind_goal_variables_ac3(
        self, goals: Sequence[GoalLiteral], state: RelState
    ) -> list[tuple[GoalLiteral, ...]]:
        """Bind negative existential query vars (`-1, -2, ...`) via AC-3 + Yoneda ordering."""
        qvars: list[int] = sorted(
            {
                v
                for g in goals
                for v in (
                    (g.src,)
                    + ((int(g.target),) if (g.dst_is_entity and isinstance(g.target, int)) else ())
                )
                if v < 0
            }
        )
        if not qvars:
            return [tuple(goals)]

        # Identify mutable discrete attributes so AC-3 doesn't filter out achievable goal targets!
        mutable_disc_attrs: set[int] = set()
        mutable_rels: set[int] = set()
        for cell, _ in self.inducer.all_active_rules():
            for _, ak, _ in cell.effect.disc_sets:
                mutable_disc_attrs.add(ak)
            for _, r, _ in cell.effect.edge_adds:
                mutable_rels.add(r)

        focal_set = set(state.focal_entities)
        # Initialize domains ordered by Yoneda entity priority (ties preserve state.entities order)
        ent_order = {e: i for i, e in enumerate(state.entities)}
        ordered_ents = sorted(
            state.entities,
            key=lambda e: (
                1 if e in focal_set else 0,
                -self.yoneda.entity_priority(state.disc_attrs.get(e, {})),
                ent_order[e],
            ),
        )
        domains: dict[int, list[int]] = {q: list(ordered_ents) for q in qvars}

        # Unary filtering on static (non-mutable) disc_eq constraints
        for g in goals:
            if g.kind == "disc_eq" and g.src < 0:
                if g.key not in mutable_disc_attrs:
                    filtered = [e for e in domains[g.src] if state.disc_attrs.get(e, {}).get(g.key) == g.target]
                    if filtered:
                        domains[g.src] = filtered

        # AC-3 arc consistency on static / spatial binary constraints
        binary_arcs: list[tuple[int, int, int, bool]] = []  # (q_src, rel_id, q_dst, is_concrete_dst)
        for g in goals:
            if g.kind == "edge_present" and g.dst_is_entity and isinstance(g.target, int):
                if g.key not in mutable_rels and not (g.src in focal_set and is_derived_rel(g.key)):
                    if g.src < 0 and g.target < 0:
                        binary_arcs.append((g.src, g.key, g.target, False))
                    elif g.src < 0 and g.target >= 0:
                        filtered = [
                            e for e in domains[g.src] if check_relational_modifier(state, e, g.key, g.target)
                        ]
                        if filtered:
                            domains[g.src] = filtered
                    elif g.src >= 0 and g.target < 0:
                        filtered = [
                            e for e in domains[g.target] if check_relational_modifier(state, g.src, g.key, e)
                        ]
                        if filtered:
                            domains[g.target] = filtered

        # Run standard AC-3 queue over variable-variable arcs
        arc_queue: deque[tuple[int, int, int, bool]] = deque()
        for qs, r, qd, _ in binary_arcs:
            arc_queue.append((qs, r, qd, True))   # forward check qs -> qd
            arc_queue.append((qd, r, qs, False))  # backward check qd <- qs

        while arc_queue:
            qa, r, qb, fwd = arc_queue.popleft()
            new_dom: list[int] = []
            for ea in domains[qa]:
                ok = any(
                    (check_relational_modifier(state, ea, r, eb) if fwd else check_relational_modifier(state, eb, r, ea))
                    for eb in domains[qb]
                    if eb != ea
                )
                if ok:
                    new_dom.append(ea)
            if len(new_dom) < len(domains[qa]) and new_dom:
                domains[qa] = new_dom
                for qs, r2, qd, _ in binary_arcs:
                    if qd == qa and qs != qb:
                        arc_queue.append((qs, r2, qd, True))
                    if qs == qa and qd != qb:
                        arc_queue.append((qd, r2, qs, False))

        # Enumerate up to 8 concrete assignments
        assignments: list[dict[int, int]] = []

        def _backtrack(idx: int, cur: dict[int, int]) -> None:
            if len(assignments) >= 8:
                return
            if idx == len(qvars):
                assignments.append(dict(cur))
                return
            q = qvars[idx]
            for e in domains[q][:8]:
                if e in cur.values():
                    continue
                ok = True
                for qs, r, qd, _ in binary_arcs:
                    if qs == q and qd in cur and not check_relational_modifier(state, e, r, cur[qd]):
                        ok = False
                        break
                    if qd == q and qs in cur and not check_relational_modifier(state, cur[qs], r, e):
                        ok = False
                        break
                if ok:
                    cur[q] = e
                    _backtrack(idx + 1, cur)
                    del cur[q]

        _backtrack(0, {})
        out: list[tuple[GoalLiteral, ...]] = []
        for asn in assignments:
            bound_g = tuple(
                GoalLiteral(
                    kind=g.kind,
                    src=asn.get(g.src, g.src),
                    key=g.key,
                    target=asn.get(int(g.target), g.target) if (g.dst_is_entity and isinstance(g.target, int)) else g.target,
                    dst_is_entity=g.dst_is_entity,
                )
                for g in goals
            )
            out.append(bound_g)
        return out

    # -----------------------------------------------------------------------
    # Step 3 & 4: CG-Projected Mode-Bridge Wavefront + Concrete Verifier + CEGAR
    # -----------------------------------------------------------------------

    def _collect_boundary_guard_conditions(
        self,
        state: RelState,
        action: ActionCall,
        mode_vars: set[VarKey],
        cell: ModeRuleCell,
        hyp: RuleHypothesis,
    ) -> list[Condition]:
        """Inspect why `hyp.precond` failed on `(state, action)` and extract violated clamped guards."""
        base_b = self.inducer._canonical_base_binding(state, action)
        guards: list[Condition] = []
        for lit in hyp.precond:
            if lit.kind == "not_edge_dst_attr":
                vi, r, ak, blocked_val = lit.args
                src_e = base_b.get(vi)
                if src_e is None:
                    continue
                for s, er, d in state.edges:
                    if s == src_e and er == r and state.disc_attrs.get(d, {}).get(ak) == blocked_val:
                        # Only escalate if `d`'s `ak` is actually mutable by some learned rule!
                        if any(
                            any(e_ak == ak and e_nv != blocked_val for _, e_ak, e_nv in c.effect.disc_sets)
                            for c, _ in self.inducer.all_active_rules()
                        ):
                            guards.append(("disc_neq", d, ak, blocked_val))
                        elif any(
                            any(e_vi == 0 or True for e_vi in c.effect.ent_removes)
                            for c, _ in self.inducer.all_active_rules()
                        ):
                            # Could be removable/pushable object; check if any rule moves or removes `d`
                            pass
            elif lit.kind == "disc_eq":
                vi, ak, val = lit.args
                ent = base_b.get(vi)
                if ent is not None and ("disc", ent, ak) not in mode_vars:
                    if state.disc_attrs.get(ent, {}).get(ak) != val:
                        guards.append(("disc_eq", ent, ak, val))
            elif lit.kind == "edge":
                vi, r, vj = lit.args
                e1, e2 = base_b.get(vi), base_b.get(vj)
                if e1 is not None and e2 is not None and not is_derived_rel(r):
                    if ("edge_src", e1, r) not in mode_vars and (e1, r, e2) not in state.edges:
                        guards.append(("edge", e1, r, e2))
        return guards

    def _concrete_verify_bridge(
        self,
        entry_state: RelState,
        actions: Sequence[ActionCall],
        target_cond: Condition,
        mode_vars: set[VarKey],
    ) -> tuple[bool, RelState, VarKey | None, ActionCall | None]:
        """Formal 3-part concrete forward verification O(|pi|) (§4.2.2(2)):
          (C1) Frame Invariance: changed_vars(S_{t-1}, S_t) <= V_M
          (C2) Guard Satisfaction: predict succeeds (p_succ > 0, state changes)
          (C3) Bridge Target Hit: S_k |= target_cond
        """
        self.stats["concrete_verifications"] += 1
        cur = entry_state
        for act in actions:
            nxt, _rew, p_succ, _untr = self.inducer.predict(cur, act)
            if p_succ <= 0.0:
                self.stats["soundness_violations"] += 1
                return False, cur, None, act
            delta_vars = changed_state_vars(cur, nxt)
            # Check (C1) Frame Invariance
            omitted_mutated = delta_vars - mode_vars
            if omitted_mutated:
                blame_var = sorted(omitted_mutated, key=lambda v: (v[0], v[1], v[2]))[0]
                return False, cur, blame_var, act
            cur = nxt
        # Check (C3) Bridge Target Hit
        if not condition_holds(target_cond, cur):
            return False, cur, None, None
        return True, cur, None, None

    def _fast_spatial_wavefront(
        self,
        aug_entry: RelState,
        target_cond: Condition,
        mode_vars_list: list[VarKey],
        excluded: set[tuple[int, int]],
    ) -> tuple[tuple[ActionCall, ...] | None, list[Condition], int] | None:
        """Zero-clone table/dict Bellman wavefront for pure focal `(coord[, dir])` mode tuples.

        Pre-indexes static non-focal entities by rounded coordinate ONCE in O(N), avoiding
        Python RelState/frozenset cloning inside the BFS inner loop (>100x CPU speedup),
        and enforces the observed scene bounding box so unlearned wall guards never walk to infinity.
        Returns `None` if `mode_vars_list` is not a pure single-entity spatial mode tuple.
        """
        if not aug_entry.coord_fibers:
            return None
        focal_ents = {vk[1] for vk in mode_vars_list}
        if len(focal_ents) != 1:
            return None
        fe = next(iter(focal_ents))
        if fe not in aug_entry.focal_entities:
            return None
        cont_vks = [vk for vk in mode_vars_list if vk[0] == "cont"]
        disc_vks = [vk for vk in mode_vars_list if vk[0] == "disc"]
        if len(cont_vks) != 1 or len(cont_vks) + len(disc_vks) != len(mode_vars_list):
            return None

        fk = cont_vks[0][2]
        if fk not in aug_entry.coord_fibers:
            return None
        f_slot = aug_entry.coord_fibers.index(fk)
        start_vec = aug_entry.cont_attrs.get(fe, {}).get(fk)
        if not start_vec:
            return None
        dim = len(start_vec)
        disc_attrs_keys = [vk[2] for vk in disc_vks]

        # Compute observed spatial bounding box from all entities in aug_entry (+ target_cond)
        mins = [float(start_vec[k]) for k in range(dim)]
        maxs = [float(start_vec[k]) for k in range(dim)]
        coord_to_ents: dict[tuple[int, ...], list[tuple[int, dict[int, int]]]] = {}
        for eid in aug_entry.entities:
            vec = aug_entry.cont_attrs.get(eid, {}).get(fk)
            if vec is None or len(vec) != dim:
                continue
            for k in range(dim):
                if vec[k] < mins[k]:
                    mins[k] = float(vec[k])
                if vec[k] > maxs[k]:
                    maxs[k] = float(vec[k])
            if eid != fe:
                iv = tuple(int(round(v)) for v in vec)
                coord_to_ents.setdefault(iv, []).append((eid, aug_entry.disc_attrs.get(eid, {})))

        if target_cond[0] == "cont_eq" and target_cond[1] == fe and target_cond[2] == fk:
            tvec = target_cond[3]
            for k in range(dim):
                mins[k] = min(mins[k], float(tvec[k]))
                maxs[k] = max(maxs[k], float(tvec[k]))

        # Expand bounding box by 1 unit margin for safe reachability
        box_lo = tuple(int(round(m)) - 1 for m in mins)
        box_hi = tuple(int(round(m)) + 1 for m in maxs)

        # Decode derived spatial relation IDs for this fiber slot
        from .types import (
            derived_rel_adj_any as _rel_adj_any,
            derived_rel_adj_neg as _rel_adj_neg,
            derived_rel_adj_pos as _rel_adj_pos,
            derived_rel_same_coord as _rel_same,
        )

        rel_same_id = _rel_same(f_slot)
        rel_adj_any_id = _rel_adj_any(f_slot)
        rel_offset_map: dict[int, tuple[int, ...]] = {rel_same_id: tuple(0 for _ in range(dim))}
        unit_offsets: list[tuple[int, ...]] = []
        for k in range(dim):
            p_off = tuple(1 if j == k else 0 for j in range(dim))
            n_off = tuple(-1 if j == k else 0 for j in range(dim))
            rel_offset_map[_rel_adj_pos(f_slot, k)] = p_off
            rel_offset_map[_rel_adj_neg(f_slot, k)] = n_off
            unit_offsets.append(p_off)
            unit_offsets.append(n_off)

        # Collect eligible zero-arg mode rules (moves & turns)
        avail_zero = {a.act_id: a for a in aug_entry.available_actions if not a.args}
        mode_rules: list[tuple[ActionCall, ModeRuleCell, RuleHypothesis]] = []
        for cell, hyp in self.inducer.all_active_rules():
            if cell.act_id not in avail_zero or (cell.act_id, cell.mode_id) in excluded or cell.untrusted:
                continue
            eff = cell.effect
            if eff.n_args != 0:
                continue
            # Check if rule only mutates variables in mode_vars (or focal's coord/dir)
            touches_coord = any(vi == 0 and efk == fk for vi, efk, _ in eff.cont_deltas)
            touches_disc = any(vi == 0 and ak in disc_attrs_keys for vi, ak, _ in eff.disc_sets)
            if not (touches_coord or touches_disc):
                continue
            # Ensure all precondition literals are evaluable in our fast table
            if any(lit.kind not in ("disc_eq", "disc_neq", "not_edge_dst_attr", "not_edge_any_dst", "edge") for lit in hyp.precond):
                return None
            mode_rules.append((avail_zero[cell.act_id], cell, hyp))

        if not mode_rules:
            return None

        # Precompute target predicate over (pos_int_tuple, disc_vals_tuple)
        target_eid: int | None = None
        target_pos_int: tuple[int, ...] | None = None
        if target_cond[0] == "cont_eq" and target_cond[1] == fe and target_cond[2] == fk:
            target_pos_int = tuple(int(round(v)) for v in target_cond[3])
        elif target_cond[0] == "edge" and target_cond[1] == fe and is_derived_rel(target_cond[2]):
            target_eid = int(target_cond[3])
            tvec = aug_entry.cont_attrs.get(target_eid, {}).get(fk)
            if tvec is None:
                return None
            target_pos_int = tuple(int(round(v)) for v in tvec)
        elif target_cond[0] == "disc_eq" and target_cond[1] == fe and target_cond[2] in disc_attrs_keys:
            pass
        else:
            return None

        def _hits_target(pos: tuple[int, ...], dvals: tuple[Any, ...]) -> bool:
            if target_cond[0] == "cont_eq":
                return pos == target_pos_int
            if target_cond[0] == "disc_eq":
                idx = disc_attrs_keys.index(target_cond[2])
                return dvals[idx] == target_cond[3]
            if target_cond[0] == "edge" and target_pos_int is not None:
                rel_r = target_cond[2]
                diff = tuple(target_pos_int[k] - pos[k] for k in range(dim))
                if rel_r == rel_adj_any_id:
                    return sum(abs(x) for x in diff) == 1
                if rel_r in rel_offset_map:
                    return diff == rel_offset_map[rel_r]
            return False

        # Base focal disc attrs (for static attrs not in disc_attrs_keys)
        base_focal_disc = aug_entry.disc_attrs.get(fe, {})
        mutable_disc_attrs = {
            e_ak
            for c, _ in self.inducer.all_active_rules()
            for _, e_ak, _ in c.effect.disc_sets
        }

        start_pos = tuple(int(round(v)) for v in start_vec)
        start_dvals = tuple(base_focal_disc.get(ak) for ak in disc_attrs_keys)
        start_key = (start_pos, start_dvals)

        if _hits_target(start_pos, start_dvals):
            return (), [], 0

        visited: dict[tuple[tuple[int, ...], tuple[Any, ...]], tuple[ActionCall, ...]] = {start_key: ()}
        frontier: deque[tuple[tuple[int, ...], tuple[Any, ...]]] = deque([start_key])
        boundary_guards: list[Condition] = []
        seen_guards: set[Condition] = set()
        expanded = 0

        while frontier and len(visited) < self.m_max_wavefront:
            cur_pos, cur_dvals = frontier.popleft()
            cur_path = visited[(cur_pos, cur_dvals)]
            expanded += 1

            # Build quick focal disc lookup
            f_disc = dict(base_focal_disc)
            for ak, av in zip(disc_attrs_keys, cur_dvals):
                f_disc[ak] = av

            for act_call, cell, hyp in mode_rules:
                ok = True
                blocked_guard: Condition | None = None
                for lit in hyp.precond:
                    lk = lit.kind
                    if lk == "disc_eq":
                        vi, ak, val = lit.args
                        if vi == 0:
                            if f_disc.get(ak) != val:
                                ok = False
                                break
                        else:
                            # Non-core existential var (e.g. floor switch) -> cannot evaluate purely here; fallback
                            ok = False
                            break
                    elif lk == "disc_neq":
                        vi, ak, val = lit.args
                        if vi == 0 and f_disc.get(ak) == val:
                            ok = False
                            break
                    elif lk == "not_edge_dst_attr":
                        vi, r, ak, bval = lit.args
                        if vi != 0:
                            continue
                        if r == rel_adj_any_id:
                            for off in unit_offsets:
                                np_c = tuple(cur_pos[k] + off[k] for k in range(dim))
                                for oe, od in coord_to_ents.get(np_c, ()):
                                    if od.get(ak) == bval:
                                        ok = False
                                        if ak in mutable_disc_attrs:
                                            blocked_guard = ("disc_neq", oe, ak, bval)
                                        break
                                if not ok:
                                    break
                        elif r in rel_offset_map:
                            off = rel_offset_map[r]
                            np_c = tuple(cur_pos[k] + off[k] for k in range(dim))
                            for oe, od in coord_to_ents.get(np_c, ()):
                                if od.get(ak) == bval:
                                    ok = False
                                    if ak in mutable_disc_attrs:
                                        blocked_guard = ("disc_neq", oe, ak, bval)
                                    break
                        if not ok:
                            break
                    elif lk == "not_edge_any_dst":
                        vi, r = lit.args
                        if vi == 0 and r in rel_offset_map:
                            off = rel_offset_map[r]
                            np_c = tuple(cur_pos[k] + off[k] for k in range(dim))
                            if coord_to_ents.get(np_c):
                                ok = False
                                break
                    elif lk == "edge":
                        vi, r, vj = lit.args
                        # Existential edge in precond (e.g. co-mutating floor switch): check if any entity at offset matches
                        if vi == 0 and r in rel_offset_map:
                            off = rel_offset_map[r]
                            np_c = tuple(cur_pos[k] + off[k] for k in range(dim))
                            if not coord_to_ents.get(np_c):
                                ok = False
                                break
                        else:
                            ok = False
                            break

                if not ok:
                    if blocked_guard is not None and blocked_guard not in seen_guards:
                        seen_guards.add(blocked_guard)
                        boundary_guards.append(blocked_guard)
                    continue

                # Apply effect delta to (cur_pos, cur_dvals) in O(1)!
                nxt_pos = cur_pos
                for vi, efk, dv in cell.effect.cont_deltas:
                    if vi == 0 and efk == fk:
                        nxt_pos = tuple(cur_pos[k] + int(round(dv[k])) for k in range(dim))
                # Bounding-box spatial guard!
                if any(nxt_pos[k] < box_lo[k] or nxt_pos[k] > box_hi[k] for k in range(dim)):
                    continue

                nxt_dvals_list = list(cur_dvals)
                for vi, ak, nv in cell.effect.disc_sets:
                    if vi == 0 and ak in disc_attrs_keys:
                        nxt_dvals_list[disc_attrs_keys.index(ak)] = nv
                nxt_dvals = tuple(nxt_dvals_list)
                nxt_key = (nxt_pos, nxt_dvals)
                if nxt_key == (cur_pos, cur_dvals):
                    continue

                nxt_path = cur_path + (act_call,)
                if _hits_target(nxt_pos, nxt_dvals):
                    return nxt_path, boundary_guards, expanded
                if nxt_key not in visited and len(visited) < self.m_max_wavefront:
                    visited[nxt_key] = nxt_path
                    frontier.append(nxt_key)

        return None, boundary_guards, expanded

    def solve_bridge(
        self,
        entry_state: RelState,
        target_cond: Condition,
        initial_mode_vars: Sequence[VarKey],
        *,
        excluded_act_modes: set[tuple[int, int]] | None = None,
        max_cegar_iters: int = 3,
    ) -> BridgeResult:
        """Run CG-projected Mode-Bridge wavefront with concrete verification & CEGAR refinement."""
        self.stats["wavefront_calls"] += 1
        aug_entry = augment_coord_relations(entry_state)
        if condition_holds(target_cond, aug_entry):
            return BridgeResult(status="SOUND", actions=(), end_state=aug_entry)

        excluded = set(excluded_act_modes or ())
        mode_vars_list = list(initial_mode_vars)
        cegar_iters = 0

        for _attempt in range(max_cegar_iters + 1):
            mode_vars_set = set(mode_vars_list)
            found_path: tuple[ActionCall, ...] | None = None
            boundary_guards: list[Condition] = []
            expanded = 0

            # Fast zero-clone table wavefront when V_M is a pure single-entity spatial mode tuple!
            fast_res = self._fast_spatial_wavefront(aug_entry, target_cond, mode_vars_list, excluded)
            if fast_res is not None:
                found_path, boundary_guards, expanded = fast_res
                self.stats["wavefront_states_expanded"] += expanded
            else:
                start_sig = _extract_mode_signature(aug_entry, mode_vars_list)
                visited: dict[tuple[Any, ...], tuple[RelState, tuple[ActionCall, ...]]] = {
                    start_sig: (aug_entry, ())
                }
                frontier: deque[tuple[Any, ...]] = deque([start_sig])
                seen_guards: set[Condition] = set()

                mode_act_ids: set[int] = set()
                for cell, _hyp in self.inducer.all_active_rules():
                    if (cell.act_id, cell.mode_id) in excluded or cell.untrusted:
                        continue
                    eff = cell.effect
                    touches_mode = (
                        any(any(vk[0] == "disc" and vk[2] == ak for vk in mode_vars_set) for _, ak, _ in eff.disc_sets)
                        or any(any(vk[0] == "cont" and vk[2] == fk for vk in mode_vars_set) for _, fk, _ in eff.cont_deltas)
                        or any(any(vk[0] == "edge_src" and vk[2] == r for vk in mode_vars_set) for _, r, _ in eff.edge_adds)
                    )
                    if touches_mode:
                        mode_act_ids.add(cell.act_id)

                while frontier and len(visited) < self.m_max_wavefront:
                    cur_sig = frontier.popleft()
                    cur_state, cur_path = visited[cur_sig]
                    expanded += 1

                    for act in cur_state.available_actions:
                        if act.act_id not in mode_act_ids:
                            continue
                        matches = self.inducer.matching_committed_cells(cur_state, act)
                        valid_matches = [
                            (c, b) for c, b in matches if (c.act_id, c.mode_id) not in excluded and not c.untrusted
                        ]
                        if not valid_matches:
                            base_b = self.inducer._canonical_base_binding(cur_state, act)
                            for c in self.inducer.cells.get(act.act_id, {}).values():
                                if (c.act_id, c.mode_id) in excluded or c.untrusted:
                                    continue
                                if c.status == EpistemicStatus.UNCERTAIN and c.beam and c.null_weight <= self.inducer.tau_null:
                                    sols = match_precond(
                                        c.beam[0].precond,
                                        cur_state,
                                        base_b,
                                        required_vars=range(c.effect.n_effect_vars),
                                        max_solutions=1,
                                    )
                                    if sols:
                                        valid_matches.append((c, sols[0]))
                                        break

                        if not valid_matches:
                            for c, h in self.inducer.all_active_rules():
                                if c.act_id == act.act_id and (c.act_id, c.mode_id) not in excluded:
                                    gs = self._collect_boundary_guard_conditions(cur_state, act, mode_vars_set, c, h)
                                    for g in gs:
                                        if g not in seen_guards:
                                            seen_guards.add(g)
                                            boundary_guards.append(g)
                            continue

                        cell, binding = valid_matches[0]
                        nxt_state = apply_effect_schema(cur_state, cell.effect, binding, refresh_coords=True)
                        nxt_sig = _extract_mode_signature(nxt_state, mode_vars_list)
                        if nxt_sig == cur_sig:
                            continue
                        nxt_path = cur_path + (act,)

                        if condition_holds(target_cond, nxt_state):
                            found_path = nxt_path
                            break

                        if nxt_sig not in visited and len(visited) < self.m_max_wavefront:
                            visited[nxt_sig] = (nxt_state, nxt_path)
                            frontier.append(nxt_sig)

                    if found_path is not None:
                        break

                self.stats["wavefront_states_expanded"] += expanded

            if found_path is None:
                if boundary_guards:
                    self.stats["cutset_escalations"] += 1
                    return BridgeResult(
                        status="BLOCKED_GUARD",
                        blocking_guards=tuple(boundary_guards[:4]),
                        expanded_states=expanded,
                        cegar_refinements=cegar_iters,
                    )
                return BridgeResult(status="UNSAT", expanded_states=expanded, cegar_refinements=cegar_iters)

            # Run formal O(|pi|) concrete verification (C1)-(C3)!
            sound, end_st, blame_var, blame_act = self._concrete_verify_bridge(
                aug_entry, found_path, target_cond, mode_vars_set
            )
            if sound:
                return BridgeResult(
                    status="SOUND",
                    actions=found_path,
                    end_state=end_st,
                    expanded_states=expanded,
                    cegar_refinements=cegar_iters,
                )

            # Concrete check failed!
            if self.position_only_wavefront_no_cegar:
                self.stats["soundness_violations"] += 1
                return BridgeResult(status="UNSAT", expanded_states=expanded)

            if blame_var is not None:
                est_factor = 4 if blame_var[0] == "disc" else 32
                est_product = max(expanded, 16) * est_factor
                if est_product <= self.m_max_wavefront and blame_var not in mode_vars_set:
                    mode_vars_list.append(blame_var)
                    cegar_iters += 1
                    self.stats["cegar_refinements"] += 1
                    continue
                self.stats["cegar_step_splits"] += 1
                return BridgeResult(
                    status="SPLIT_TO_SNLP",
                    split_var=blame_var,
                    split_action=blame_act,
                    expanded_states=expanded,
                    cegar_refinements=cegar_iters,
                )

            return BridgeResult(status="UNSAT", expanded_states=expanded, cegar_refinements=cegar_iters)

        return BridgeResult(status="UNSAT", cegar_refinements=cegar_iters)

    # -----------------------------------------------------------------------
    # Step 2: SNLP Causal-Link Partial-Order Planning
    # -----------------------------------------------------------------------

    def _is_bridgeable_condition(self, cond: Condition, state: RelState) -> VarKey | None:
        """Return target Mode VarKey if `cond` can be achieved by a Mode-Bridge wavefront."""
        ckind = cond[0]
        focal_set = set(state.focal_entities)
        if ckind == "edge":
            _, s, r, d = cond
            if is_derived_rel(r) and s in focal_set and state.coord_fibers:
                return ("cont", s, state.coord_fibers[0])
            if is_derived_rel(r) and d in focal_set and state.coord_fibers:
                return ("cont", d, state.coord_fibers[0])
            # Functional graph navigation edge (e.g. `at(focal, node)` in Dev-D1)
            if s in focal_set:
                for cell, _ in self.inducer.all_active_rules():
                    if any(er == r for _, er, _ in cell.effect.edge_adds) and any(
                        er == r for _, er, _ in cell.effect.edge_dels
                    ):
                        return ("edge_src", s, r)
        elif ckind == "cont_eq":
            _, eid, fk, _ = cond
            if eid in focal_set:
                return ("cont", eid, fk)
            # Single-entity continuous shift (e.g., stone/vector target)
            for cell, _ in self.inducer.all_active_rules():
                if any(efk == fk for _, efk, _ in cell.effect.cont_deltas):
                    return ("cont", eid, fk)
        elif ckind == "disc_eq":
            _, eid, ak, _ = cond
            if eid in focal_set:
                for cell, _ in self.inducer.all_active_rules():
                    if any(eak == ak for _, eak, _ in cell.effect.disc_sets) and len(cell.effect.disc_sets) == 1:
                        return ("disc", eid, ak)
        return None

    def _instantiate_op_achievers(
        self,
        cond: Condition,
        state: RelState,
        next_step_id: int,
    ) -> list[PlanStep]:
        """Find all concrete `OP` PlanSteps from active rules whose effect establishes `cond`."""
        achievers: list[PlanStep] = []
        ckind = cond[0]
        focal_list = state.focal_entities

        for cell, hyp in self.inducer.all_active_rules():
            eff = cell.effect
            # Match `cond` against `eff` to obtain partial var binding
            partial_bindings: list[dict[int, int]] = []

            if ckind == "disc_eq":
                _, eid, ak, val = cond
                for vi, eak, env in eff.disc_sets:
                    if eak == ak and env == val:
                        partial_bindings.append({vi: eid})
            elif ckind == "disc_neq":
                _, eid, ak, blocked_val = cond
                for vi, eak, env in eff.disc_sets:
                    if eak == ak and env != blocked_val:
                        partial_bindings.append({vi: eid})
            elif ckind == "edge":
                _, s, r, d = cond
                for vi, er, vj in eff.edge_adds:
                    if er == r:
                        partial_bindings.append({vi: s, vj: d})
            elif ckind == "not_edge_any_dst":
                _, s, r = cond
                for vi, er, vj in eff.edge_dels:
                    if er == r:
                        # Bind vj to any currently held/attached dst in `state`
                        for es, er2, ed in state.edges:
                            if es == s and er2 == r:
                                partial_bindings.append({vi: s, vj: ed})
            elif ckind == "cont_eq":
                _, eid, fk, target_vec = cond
                # Focal's own spatial walk belongs to Mode-Bridge wavefronts (never chained step-by-step in SNLP!);
                # monotone OP regression is strictly for non-focal manipulated objects (e.g. BoxPush).
                if eid not in state.focal_entities:
                    for vi, efk, dv in eff.cont_deltas:
                        if efk == fk:
                            cur_vec = state.cont_attrs.get(eid, {}).get(fk)
                            if cur_vec is not None and len(cur_vec) == len(dv) and len(target_vec) == len(dv):
                                prev_vec = tuple(round(target_vec[k] - dv[k], 4) for k in range(len(dv)))
                                d_cur = sum(abs(target_vec[k] - cur_vec[k]) for k in range(len(dv)))
                                d_prev = sum(abs(prev_vec[k] - cur_vec[k]) for k in range(len(dv)))
                                if d_prev < d_cur - 1e-4:
                                    partial_bindings.append({vi: eid, -99: prev_vec})  # type: ignore[dict-item]

            for pb in partial_bindings:
                # Extract optional regressed continuous pre-image condition (for multi-step cont_eq chains)
                extra_regressed_cond: Condition | None = None
                b = {k: v for k, v in pb.items() if k >= 0}
                if -99 in pb and ckind == "cont_eq":
                    extra_regressed_cond = ("cont_eq", cond[1], cond[2], pb[-99])
                # Bind focal vars automatically
                if eff.n_focal >= 1 and focal_list:
                    f_vi = eff.n_args
                    if f_vi in b and b[f_vi] != focal_list[0]:
                        continue
                    b[f_vi] = focal_list[0]

                # Resolve remaining variables in hyp.precond (e.g., existential `?tool` with `disc_same(col)`)
                all_vars: set[int] = set(range(eff.n_effect_vars))
                for lit in hyp.precond:
                    all_vars.update(lit.referenced_vars())
                unbound = sorted(v for v in all_vars if v not in b)

                # Filter candidate entities for each unbound var using static disc_eq / disc_same
                # AND already-true edges in `state` (so e.g. `at(?door, ?node)` immediately binds ?node)!
                complete_bindings: list[dict[int, int]] = [b]
                for uv in unbound:
                    next_bindings: list[dict[int, int]] = []
                    for cur_b in complete_bindings[:4]:
                        edge_hits_static: set[int] = set()
                        edge_hits_focal: set[int] = set()
                        focal_set_local = set(state.focal_entities)
                        for lit in hyp.precond:
                            if lit.kind == "edge" and not is_derived_rel(lit.args[1]):
                                sv, r, dv = lit.args
                                if dv == uv and sv in cur_b:
                                    se = cur_b[sv]
                                    bucket = edge_hits_focal if se in focal_set_local else edge_hits_static
                                    for es, er, ed in state.edges:
                                        if es == se and er == r:
                                            bucket.add(ed)
                                elif sv == uv and dv in cur_b:
                                    de = cur_b[dv]
                                    bucket = edge_hits_focal if de in focal_set_local else edge_hits_static
                                    for es, er, ed in state.edges:
                                        if ed == de and er == r:
                                            bucket.add(es)

                        cands: list[int] = []
                        for e in state.entities:
                            if e in cur_b.values():
                                continue
                            test_b = dict(cur_b)
                            test_b[uv] = e
                            static_ok = True
                            for lit in hyp.precond:
                                if lit.kind == "disc_same" and uv in lit.referenced_vars():
                                    if all(v in test_b for v in lit.referenced_vars()):
                                        if not eval_literal(lit, state, test_b):
                                            static_ok = False
                                            break
                                elif lit.kind == "disc_eq" and lit.args[0] == uv:
                                    ak = lit.args[1]
                                    is_mut = any(
                                        any(eak == ak for _, eak, _ in rc.effect.disc_sets)
                                        for rc, _ in self.inducer.all_active_rules()
                                    )
                                    if not is_mut and not eval_literal(lit, state, test_b):
                                        static_ok = False
                                        break
                            if static_ok:
                                cands.append(e)
                        # Strongly prefer entities linked by a non-focal anchor edge in `state`
                        # (e.g. `at(key, n1)` or `at(door, n3)`), then focal edges, then Yoneda priority!
                        cands.sort(
                            key=lambda e: (
                                0 if e in edge_hits_static else (1 if e in edge_hits_focal else 2),
                                -self.yoneda.entity_priority(state.disc_attrs.get(e, {}), cell.act_id),
                            )
                        )
                        for e in cands[:4]:
                            nb = dict(cur_b)
                            nb[uv] = e
                            next_bindings.append(nb)
                    complete_bindings = next_bindings
                    if not complete_bindings:
                        break

                for full_b in complete_bindings[:4]:
                    # Construct concrete ActionCall
                    act_args = tuple(full_b[i] for i in range(eff.n_args)) if eff.n_args > 0 else ()
                    act_call = ActionCall(act_id=cell.act_id, args=act_args)

                    # Convert hyp.precond into concrete SNLP open Conditions (skip already-true static attrs)
                    step_preconds: list[Condition] = []
                    if extra_regressed_cond is not None:
                        step_preconds.append(extra_regressed_cond)
                    valid_inst = True
                    for lit in hyp.precond:
                        if lit.kind == "disc_eq":
                            vi, ak, val = lit.args
                            ent = full_b[vi]
                            c = ("disc_eq", ent, ak, val)
                            is_mut = any(
                                any(eak == ak for _, eak, _ in rc.effect.disc_sets)
                                for rc, _ in self.inducer.all_active_rules()
                            )
                            if is_mut:
                                # Always keep mutable disc_eq in SNLP preconds so causal links protect it from clobbering!
                                step_preconds.append(c)
                            elif not condition_holds(c, state):
                                valid_inst = False
                                break
                        elif lit.kind == "disc_neq":
                            vi, ak, val = lit.args
                            ent = full_b[vi]
                            c = ("disc_neq", ent, ak, val)
                            is_mut = any(
                                any(eak == ak for _, eak, _ in rc.effect.disc_sets)
                                for rc, _ in self.inducer.all_active_rules()
                            )
                            if is_mut:
                                step_preconds.append(c)
                            elif not condition_holds(c, state):
                                valid_inst = False
                                break
                        elif lit.kind == "disc_same":
                            if not eval_literal(lit, state, full_b):
                                valid_inst = False
                                break
                        elif lit.kind == "edge":
                            vi, r, vj = lit.args
                            step_preconds.append(("edge", full_b[vi], r, full_b[vj]))
                        elif lit.kind == "not_edge_any_dst":
                            vi, r = lit.args
                            step_preconds.append(("not_edge_any_dst", full_b[vi], r))
                        elif lit.kind == "not_edge_dst_attr":
                            vi, r, _ak, _dv = lit.args
                            if not is_derived_rel(r):
                                # Non-derived blocking attachment (e.g. 1-slot `holds`) -> require empty slot
                                if not eval_literal(lit, state, full_b):
                                    step_preconds.append(("not_edge_any_dst", full_b[vi], r))

                    if not valid_inst:
                        continue

                    cost = 1.0 + (10.0 if cell.untrusted else 0.0) + (1.0 - hyp.p_succ) * 2.0
                    achievers.append(
                        PlanStep(
                            step_id=next_step_id,
                            kind="OP",
                            act_id=cell.act_id,
                            mode_id=cell.mode_id,
                            action_call=act_call,
                            binding=tuple(sorted(full_b.items())),
                            effect=eff,
                            preconds=tuple(step_preconds),
                            step_cost=cost,
                        )
                    )

        return achievers

    def _find_first_threat(
        self, plan: PartialPlan, focal_entities: tuple[int, ...]
    ) -> tuple[PlanStep, CausalLink] | None:
        if self.ac3_no_snlp_threats:
            return None
        for link in plan.links:
            for step in plan.steps:
                if step.step_id in (link.prod, link.cons, 0, 1):
                    continue
                if plan.is_ordered_before(step.step_id, link.prod):
                    continue
                if plan.is_ordered_before(link.cons, step.step_id):
                    continue
                if _step_clobbers_condition(step, link.cond, focal_entities):
                    return step, link
        return None

    def _expand_and_verify_linear_plan(
        self,
        plan: PartialPlan,
        start_state: RelState,
        goals: Sequence[GoalLiteral],
        excluded_act_modes: set[tuple[int, int]],
        bridge_memo: dict[tuple[Any, ...], BridgeResult] | None = None,
    ) -> tuple[str, list[ActionCall], Condition | None, int | None, tuple[int, int] | None]:
        """Linearize a complete SNLP plan, expand Mode-Bridges with CG/CEGAR verification, and simulate.

        Returns `(status, actions, escalated_guard, escalated_bridge_step_id, split_mode_pair)`.
        """
        seq = plan.topological_order()
        if seq is None:
            return "FAIL", [], None, None, None

        cur_state = start_state
        full_actions: list[ActionCall] = []

        for step in seq:
            if step.kind == "START":
                continue
            if step.kind == "GOAL":
                if goals_satisfied(goals, cur_state):
                    return "SUCCESS", full_actions, None, None, None
                return "FAIL", [], None, None, None

            if step.kind == "BRIDGE":
                assert step.bridge_target is not None
                memo_key = (
                    _extract_mode_signature(cur_state, step.bridge_mode_vars),
                    step.bridge_target,
                    step.bridge_mode_vars,
                    frozenset(excluded_act_modes),
                    len(full_actions),
                )
                if bridge_memo is not None and memo_key in bridge_memo:
                    bres = bridge_memo[memo_key]
                else:
                    bres = self.solve_bridge(
                        cur_state,
                        step.bridge_target,
                        step.bridge_mode_vars,
                        excluded_act_modes=excluded_act_modes,
                    )
                    if bridge_memo is not None:
                        bridge_memo[memo_key] = bres
                if bres.status == "SOUND":
                    full_actions.extend(bres.actions)
                    assert bres.end_state is not None
                    cur_state = bres.end_state
                elif bres.status == "BLOCKED_GUARD" and bres.blocking_guards:
                    return "ESCALATE_GUARD", [], bres.blocking_guards[0], step.step_id, None
                elif bres.status == "SPLIT_TO_SNLP" and bres.split_action is not None:
                    # Identify which (act_id, mode_id) to exclude from background walks
                    matches = self.inducer.matching_committed_cells(cur_state, bres.split_action)
                    split_pair = (matches[0][0].act_id, matches[0][0].mode_id) if matches else (bres.split_action.act_id, 0)
                    return "SPLIT_MODE", [], None, step.step_id, split_pair
                else:
                    return "FAIL", [], None, None, None

            elif step.kind == "OP":
                assert step.action_call is not None
                if step.action_call not in cur_state.available_actions:
                    return "FAIL", [], None, None, None
                nxt, _r, p_succ, _untr = self.inducer.predict(cur_state, step.action_call)
                if p_succ <= 0.0:
                    return "FAIL", [], None, None, None
                full_actions.append(step.action_call)
                cur_state = nxt

        if goals_satisfied(goals, cur_state):
            return "SUCCESS", full_actions, None, None, None
        return "FAIL", [], None, None, None

    def plan_snlp(
        self,
        state: RelState,
        goals: Sequence[GoalLiteral],
    ) -> list[ActionCall] | None:
        """Run AC-3 + SNLP + CG/CEGAR Wavefront planning for concrete or existential `goals`."""
        aug_state = augment_coord_relations(state)
        if goals_satisfied(goals, aug_state):
            return []

        bound_goal_options = self.bind_goal_variables_ac3(goals, aug_state)
        for concrete_goals in bound_goal_options:
            if goals_satisfied(concrete_goals, aug_state):
                return []
            res = self._plan_snlp_concrete(aug_state, concrete_goals)
            if res is not None:
                return res
        return None

    def _plan_snlp_concrete(
        self,
        start_state: RelState,
        goals: tuple[GoalLiteral, ...],
    ) -> list[ActionCall] | None:
        init_conds: list[tuple[Condition, int]] = []
        for g in goals:
            c = goal_to_condition(g)
            if c is not None:
                init_conds.append((c, 1))
        if not init_conds:
            return None

        s_start = PlanStep(step_id=0, kind="START")
        s_goal = PlanStep(step_id=1, kind="GOAL")
        root = PartialPlan(
            steps=(s_start, s_goal),
            orderings=frozenset({(0, 1)}),
            links=(),
            open_conds=tuple(init_conds),
            cost=float(len(init_conds)),
        )

        # Priority queue of (priority, tie_id, PartialPlan, excluded_act_modes)
        counter = 0
        pq: list[tuple[float, int, PartialPlan, frozenset[tuple[int, int]]]] = [
            (root.cost, counter, root, frozenset())
        ]
        nodes_expanded = 0
        bridge_memo: dict[tuple[Any, ...], BridgeResult] = {}

        while pq and nodes_expanded < self.max_snlp_nodes:
            _prio, _tid, plan, excl_modes = heapq.heappop(pq)
            nodes_expanded += 1
            self.stats["snlp_nodes_expanded"] += 1

            # 1. Resolve clobbering threats first!
            threat = self._find_first_threat(plan, start_state.focal_entities)
            if threat is not None:
                t_step, link = threat
                self.stats["snlp_threats_resolved"] += 1
                # Demotion: t_step < link.prod
                if link.prod != 0 and plan.can_order(t_step.step_id, link.prod):
                    p_dem = PartialPlan(
                        steps=plan.steps,
                        orderings=plan.with_ordering(t_step.step_id, link.prod),
                        links=plan.links,
                        open_conds=plan.open_conds,
                        cost=plan.cost + 0.05,
                    )
                    counter += 1
                    heapq.heappush(pq, (p_dem.cost, counter, p_dem, excl_modes))
                # Promotion: link.cons < t_step
                if link.cons != 1 and plan.can_order(link.cons, t_step.step_id):
                    p_pro = PartialPlan(
                        steps=plan.steps,
                        orderings=plan.with_ordering(link.cons, t_step.step_id),
                        links=plan.links,
                        open_conds=plan.open_conds,
                        cost=plan.cost + 0.05,
                    )
                    counter += 1
                    heapq.heappush(pq, (p_pro.cost, counter, p_pro, excl_modes))
                continue

            # 2. If no open conditions remain, linearize, expand Bridges, & verify concretely!
            if not plan.open_conds:
                status, actions, esc_guard, esc_sid, split_pair = self._expand_and_verify_linear_plan(
                    plan, start_state, goals, set(excl_modes), bridge_memo=bridge_memo
                )
                if status == "SUCCESS":
                    return actions
                if status == "ESCALATE_GUARD" and esc_guard is not None and esc_sid is not None:
                    # Case A Cut-Set Escalation: add blocking guard as open condition BEFORE esc_sid!
                    if len(plan.steps) < self.max_snlp_steps:
                        p_esc = PartialPlan(
                            steps=plan.steps,
                            orderings=plan.orderings,
                            links=plan.links,
                            open_conds=((esc_guard, esc_sid),),
                            cost=plan.cost + 1.0,
                        )
                        counter += 1
                        heapq.heappush(pq, (p_esc.cost, counter, p_esc, excl_modes))
                elif status == "SPLIT_MODE" and split_pair is not None:
                    # Case B Step Splitting: exclude co-mutating mode from background walks & re-plan
                    new_excl = excl_modes | {split_pair}
                    counter += 1
                    heapq.heappush(pq, (plan.cost + 0.5, counter, plan, new_excl))
                continue

            # 3. Pop next open condition (prefer non-Bridge OP preconditions first, Bridges last)
            cond, cons_id = plan.open_conds[0]
            rest_open = plan.open_conds[1:]

            # Option A: Direct reuse of START if condition already holds in start_state
            start_holds = condition_holds(cond, start_state)
            if start_holds:
                p_start = PartialPlan(
                    steps=plan.steps,
                    orderings=plan.with_ordering(0, cons_id),
                    links=plan.links + (CausalLink(0, cond, cons_id),),
                    open_conds=rest_open,
                    cost=plan.cost - 0.5,
                )
                counter += 1
                heapq.heappush(pq, (p_start.cost, counter, p_start, excl_modes))
                # If already true at START and not a bridgeable focal location, don't waste
                # nodes branching on redundant OP achievers unless a threat later forces it.
                if self._is_bridgeable_condition(cond, start_state) is None:
                    continue

            # Option B: Direct reuse of an existing step in plan.steps
            for ex_step in plan.steps:
                if ex_step.step_id in (0, 1, cons_id):
                    continue
                if not plan.can_order(ex_step.step_id, cons_id):
                    continue
                establishes = False
                if ex_step.kind == "BRIDGE" and ex_step.bridge_target == cond:
                    establishes = True
                elif ex_step.kind == "OP" and ex_step.effect is not None:
                    b = dict(ex_step.binding)
                    if cond[0] == "disc_eq":
                        establishes = any(
                            b.get(vi) == cond[1] and ak == cond[2] and nv == cond[3]
                            for vi, ak, nv in ex_step.effect.disc_sets
                        )
                    elif cond[0] == "edge":
                        establishes = any(
                            b.get(vi) == cond[1] and r == cond[2] and b.get(vj) == cond[3]
                            for vi, r, vj in ex_step.effect.edge_adds
                        )
                if establishes:
                    p_reuse = PartialPlan(
                        steps=plan.steps,
                        orderings=plan.with_ordering(ex_step.step_id, cons_id),
                        links=plan.links + (CausalLink(ex_step.step_id, cond, cons_id),),
                        open_conds=rest_open,
                        cost=plan.cost - 0.2,
                    )
                    counter += 1
                    heapq.heappush(pq, (p_reuse.cost, counter, p_reuse, excl_modes))

            if len(plan.steps) >= self.max_snlp_steps:
                continue

            next_sid = len(plan.steps)

            # Option C: Insert a CG-Projected Mode-Bridge step if condition is mode-bridgeable
            target_var = self._is_bridgeable_condition(cond, start_state)
            if target_var is not None:
                mode_vars = build_mode_variables(
                    target_var,
                    start_state,
                    self.inducer,
                    position_only=self.position_only_wavefront_no_cegar,
                )
                b_step = PlanStep(
                    step_id=next_sid,
                    kind="BRIDGE",
                    bridge_target=cond,
                    bridge_mode_vars=mode_vars,
                    step_cost=1.2,
                )
                new_ords = plan.orderings | {(0, next_sid), (next_sid, cons_id), (next_sid, 1)}
                p_br = PartialPlan(
                    steps=plan.steps + (b_step,),
                    orderings=new_ords,
                    links=plan.links + (CausalLink(next_sid, cond, cons_id),),
                    open_conds=rest_open,
                    cost=plan.cost + b_step.step_cost,
                )
                counter += 1
                heapq.heappush(pq, (p_br.cost, counter, p_br, excl_modes))

            # Option D: Insert an explicit supporting OP step from learned rules
            achievers = self._instantiate_op_achievers(cond, start_state, next_sid)
            for op_step in achievers[:6]:
                new_open = tuple((pc, next_sid) for pc in op_step.preconds) + rest_open
                new_ords = plan.orderings | {(0, next_sid), (next_sid, cons_id), (next_sid, 1)}
                p_op = PartialPlan(
                    steps=plan.steps + (op_step,),
                    orderings=new_ords,
                    links=plan.links + (CausalLink(next_sid, cond, cons_id),),
                    open_conds=new_open,
                    cost=plan.cost + op_step.step_cost + 0.5 * len(op_step.preconds),
                )
                counter += 1
                heapq.heappush(pq, (p_op.cost, counter, p_op, excl_modes))

        return None

    # -----------------------------------------------------------------------
    # Step 4 (Special Case): Finite-Horizon Reward Allocation ("maximize_reward")
    # -----------------------------------------------------------------------

    def plan_maximize_reward(
        self,
        state: RelState,
        *,
        horizon: int = 20,
    ) -> list[ActionCall] | None:
        """Bounded branch-and-bound (`<= 64` macro evals) + single-entity mode wavefronts (§4.2.2(4))."""
        aug = augment_coord_relations(state)

        # Find all legal reward-producing actions (must have observed non-zero reward!)
        active_reward_act_ids = {
            aid for aid, rm in self.inducer.reward_models.items() if rm.max_abs_reward > 1e-9
        }
        reward_acts: list[ActionCall] = [
            a for a in aug.available_actions if a.act_id in active_reward_act_ids
        ]
        # Find all transforming actions (episodic schemas OR committed rules mutating cont/disc attrs)
        transform_act_ids: set[int] = set(self.inducer.episodic_schemas.keys())
        for cell, _ in self.inducer.all_active_rules():
            if cell.effect.cont_deltas or cell.effect.disc_sets:
                if cell.act_id not in active_reward_act_ids:
                    transform_act_ids.add(cell.act_id)

        if not reward_acts:
            return None

        # Group rewardable entities (arg 0 of reward actions)
        reward_act_by_ent: dict[int, ActionCall] = {}
        for ra in reward_acts:
            if ra.args:
                reward_act_by_ent[ra.args[0]] = ra
            elif aug.focal_entities:
                reward_act_by_ent[aug.focal_entities[0]] = ra

        if not reward_act_by_ent:
            return None

        # Group available consumable resource entities by their (act_id, param_val) signature
        # E.g. potions grouped by color!
        resource_pools: dict[tuple[int, int], list[int]] = {}
        for a in aug.available_actions:
            if a.act_id in self.inducer.episodic_schemas and len(a.args) >= 2:
                sch = self.inducer.episodic_schemas[a.act_id]
                pe = a.args[sch.param_var]
                pval = aug.disc_attrs.get(pe, {}).get(sch.param_attr)
                if pval is not None:
                    key = (a.act_id, pval)
                    pool = resource_pools.setdefault(key, [])
                    if pe not in pool:
                        pool.append(pe)

        # Build per-entity single-object mode wavefront (m <= 16 states, max depth 4)
        # Each plan option for entity `e`: (predicted_reward, resource_usage_dict, action_templates)
        # Action templates: list of (act_id, pval_or_None, concrete_fallback_call)
        ent_options: dict[int, list[tuple[float, dict[tuple[int, int], int], list[tuple[int, int | None, ActionCall]]]]] = {}

        for eid, dep_act in reward_act_by_ent.items():
            # Option 0: leave untouched (0 reward, 0 steps, 0 resources)
            opts: list[tuple[float, dict[tuple[int, int], int], list[tuple[int, int | None, ActionCall]]]] = [
                (0.0, {}, [])
            ]
            # Option 1: immediate deposit/claim
            r0 = self.inducer.predict_reward(aug, dep_act)
            if r0 > 0.0:
                opts.append((r0, {}, [(dep_act.act_id, None, dep_act)]))

            # BFS over single-entity continuous/discrete states using committed episodic/persistent transforms
            # Keep compact visited table per entity's cont/disc signature
            def _ent_sig(st: RelState) -> tuple[Any, ...]:
                cd = tuple(sorted((fk, tuple(round(x, 3) for x in v)) for fk, v in st.cont_attrs.get(eid, {}).items()))
                dd = tuple(sorted(st.disc_attrs.get(eid, {}).items()))
                return (cd, dd)

            start_esig = _ent_sig(aug)
            vis: dict[tuple[Any, ...], int] = {start_esig: 0}
            q: deque[tuple[RelState, dict[tuple[int, int], int], list[tuple[int, int | None, ActionCall]], int]] = deque(
                [(aug, {}, [], 0)]
            )

            while q and len(vis) < 16:
                cur_st, used_res, path, depth = q.popleft()
                if depth >= 3:
                    continue
                # Try one representative resource from each committed episodic pool
                for (aid, pval), pool in resource_pools.items():
                    eb = self.inducer.episodic_bindings.get((aid, pval))
                    if eb is None or eb.status != EpistemicStatus.COMMITTED:
                        continue
                    used_cnt = used_res.get((aid, pval), 0)
                    if used_cnt >= len(pool):
                        continue
                    res_eid = pool[used_cnt]
                    call = ActionCall(act_id=aid, args=(eid, res_eid))
                    nxt_st, _r, p_succ, _untr = self.inducer.predict(cur_st, call, refresh_coords=False)
                    if p_succ <= 0.0:
                        continue
                    nsig = _ent_sig(nxt_st)
                    if nsig == _ent_sig(cur_st):
                        continue
                    if nsig not in vis or depth + 1 < vis[nsig]:
                        vis[nsig] = depth + 1
                        new_used = dict(used_res)
                        new_used[(aid, pval)] = used_cnt + 1
                        new_path = path + [(aid, pval, call)]
                        r_after = self.inducer.predict_reward(nxt_st, dep_act)
                        if r_after > 0.0:
                            opts.append((r_after, new_used, new_path + [(dep_act.act_id, None, dep_act)]))
                        q.append((nxt_st, new_used, new_path, depth + 1))

                # Also try committed non-episodic transforms on `eid` (e.g. AlchemyCraft / Dev-D2)
                for a in cur_st.available_actions:
                    if a.act_id not in transform_act_ids or a.act_id in self.inducer.episodic_schemas:
                        continue
                    if a.args and a.args[0] != eid:
                        continue
                    nxt_st, _r, p_succ, untr = self.inducer.predict(cur_st, a, refresh_coords=False)
                    if p_succ <= 0.0 or untr:
                        continue
                    nsig = _ent_sig(nxt_st)
                    if nsig == _ent_sig(cur_st):
                        continue
                    if nsig not in vis:
                        vis[nsig] = depth + 1
                        new_path = path + [(a.act_id, None, a)]
                        r_after = self.inducer.predict_reward(nxt_st, dep_act)
                        if r_after > 0.0:
                            opts.append((r_after, dict(used_res), new_path + [(dep_act.act_id, None, dep_act)]))
                        q.append((nxt_st, dict(used_res), new_path, depth + 1))

            # Pareto-prune options per entity (sort by reward descending, keep top 5)
            opts.sort(key=lambda o: (-o[0], len(o[2])))
            ent_options[eid] = opts[:5]

        # Bounded Branch-and-Bound joint allocation across entities (`<= max_bb_evals = 64`)
        ent_list = list(ent_options.keys())
        pool_caps = {k: len(v) for k, v in resource_pools.items()}

        # Precompute optimistic upper bound per remaining suffix
        suffix_ub = [0.0] * (len(ent_list) + 1)
        for i in range(len(ent_list) - 1, -1, -1):
            suffix_ub[i] = suffix_ub[i + 1] + max(o[0] for o in ent_options[ent_list[i]])

        best_val = 0.0
        best_choice: list[tuple[float, dict[tuple[int, int], int], list[tuple[int, int | None, ActionCall]]]] = []
        evals = 0

        def _bb(
            idx: int,
            cur_val: float,
            cur_steps: int,
            rem_caps: dict[tuple[int, int], int],
            chosen: list[tuple[float, dict[tuple[int, int], int], list[tuple[int, int | None, ActionCall]]]],
        ) -> None:
            nonlocal best_val, best_choice, evals
            if evals >= self.max_bb_evals:
                return
            if cur_val + suffix_ub[idx] <= best_val + 1e-9:
                return
            if idx == len(ent_list):
                evals += 1
                self.stats["bb_evals"] += 1
                if cur_val > best_val + 1e-9:
                    best_val = cur_val
                    best_choice = list(chosen)
                return

            eid = ent_list[idx]
            for opt in ent_options[eid]:
                rew, used, seq = opt
                if cur_steps + len(seq) > horizon:
                    continue
                if any(used[k] > rem_caps.get(k, 0) for k in used):
                    continue
                for k, cnt in used.items():
                    rem_caps[k] -= cnt
                chosen.append(opt)
                _bb(idx + 1, cur_val + rew, cur_steps + len(seq), rem_caps, chosen)
                chosen.pop()
                for k, cnt in used.items():
                    rem_caps[k] += cnt

        _bb(0, 0.0, 0, dict(pool_caps), [])

        if best_val <= 1e-9 or not best_choice:
            return None

        # Materialize concrete ActionCalls with distinct resource entity IDs
        pool_cursors: dict[tuple[int, int], int] = {k: 0 for k in resource_pools}
        concrete_plan: list[ActionCall] = []
        # Execute highest-reward entity sequences first
        ranked_choices = sorted(best_choice, key=lambda o: (-o[0], len(o[2])))
        for _rew, _used, seq in ranked_choices:
            for aid, pval, fallback_call in seq:
                if pval is not None and (aid, pval) in resource_pools:
                    cur_idx = pool_cursors[(aid, pval)]
                    pool_cursors[(aid, pval)] = cur_idx + 1
                    res_eid = resource_pools[(aid, pval)][cur_idx]
                    concrete_plan.append(ActionCall(act_id=aid, args=(fallback_call.args[0], res_eid)))
                else:
                    concrete_plan.append(fallback_call)
        return concrete_plan if concrete_plan else None

    # -----------------------------------------------------------------------
    # Ablation Baseline: Primitive-Step RelState A* (Section 5.2(5))
    # -----------------------------------------------------------------------

    def _state_hash_key(self, state: RelState) -> tuple[Any, ...]:
        disc = tuple(
            (e, tuple(sorted(state.disc_attrs.get(e, {}).items()))) for e in state.entities
        )
        cont = tuple(
            (e, tuple(sorted((fk, tuple(round(x, 3) for x in v)) for fk, v in state.cont_attrs.get(e, {}).items())))
            for e in state.entities
        )
        edges = tuple(sorted(e for e in state.edges if not is_derived_rel(e[1])))
        return (state.entities, disc, cont, edges)

    def plan_naive_relstate_astar(
        self, state: RelState, goals: Sequence[GoalLiteral]
    ) -> list[ActionCall] | None:
        """Primitive-step RelState A*/BFS control (`<= 2,000` expansions/step) for CPU scaling comparison."""
        aug = augment_coord_relations(state)
        bound_opts = self.bind_goal_variables_ac3(goals, aug)
        if not bound_opts:
            return None
        concrete_goals = bound_opts[0]
        if goals_satisfied(concrete_goals, aug):
            return []

        start_key = self._state_hash_key(aug)
        visited: set[tuple[Any, ...]] = {start_key}
        counter = 0
        pq: list[tuple[int, int, int, RelState, list[ActionCall]]] = [(0, 0, counter, aug, [])]
        expansions = 0

        while pq and expansions < self.astar_max_expansions:
            _f, g_cost, _c, cur_st, path = heapq.heappop(pq)
            expansions += 1
            self.stats["astar_expansions"] += 1

            for act in cur_st.available_actions:
                nxt, _r, p_succ, untr = self.inducer.predict(cur_st, act)
                if p_succ <= 0.0 or untr:
                    continue
                nkey = self._state_hash_key(nxt)
                if nkey in visited:
                    continue
                npath = path + [act]
                if goals_satisfied(concrete_goals, nxt):
                    return npath
                visited.add(nkey)
                # Admissible unit heuristic: count unsatisfied goal literals
                h_unsat = sum(
                    0 if condition_holds(c, nxt) else 1
                    for gl in concrete_goals
                    for c in (goal_to_condition(gl),)
                    if c is not None
                )
                counter += 1
                heapq.heappush(pq, (g_cost + 1 + h_unsat, g_cost + 1, counter, nxt, npath))
        return None

    # -----------------------------------------------------------------------
    # Main Entrypoint
    # -----------------------------------------------------------------------

    def plan(
        self,
        state: RelState,
        goals: Sequence[GoalLiteral] | None = None,
        *,
        horizon: int = 20,
    ) -> list[ActionCall] | None:
        self.stats["plan_calls"] += 1
        active_goals = tuple(goals) if goals is not None else state.goal
        if not active_goals:
            return None

        if any(g.kind == "maximize_reward" for g in active_goals):
            return self.plan_maximize_reward(state, horizon=horizon)

        if self.naive_relstate_astar:
            return self.plan_naive_relstate_astar(state, active_goals)

        return self.plan_snlp(state, active_goals)
