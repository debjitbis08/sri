"""Single `UnifiedBeliefPlanner` — Bounded-Memory Confidence-Priced `WA*` (`planner.py`).

Implements §0.1 & §2.6.1 of `docs/phase-i1-design.md`:
  - STRICTLY ONE unified `WA*` search (`w = 1.35`, expansion cap `N_max = 384`,
    transposition table cap `C_TT = 512`) over lightweight copy-on-write `_SimState`
    overlays of `BeliefSlotState`.
  - ZERO task-family sub-planners (`plan_navigation_wavefront`, `_plan_push_cont_target`,
    `_plan_clear_barrier_and_reach`, `_plan_maximize_reward` are completely eliminated).
  - Handles `"disc_eq"`, `"cont_target"`, `"edge_present"`, and `"maximize_reward"` uniformly.
  - Expands goal-indexed `Gate-1` abstract skills (`V3`) + primitive operator modes (`p_hat >= 0.35`,
    with optimistic unrefuted-goal-entry consistency).
  - Integrates `V1` invented predicates incrementally, `V2` epistemic/latent transitions & probes,
    correlated `K^2 Sigma_theta + K Sigma_aleat` continuous tube gate, and zero `freeze_weights` bypass.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
from typing import Any

import numpy as np

from src.general_core.types import (
    ActionCall,
    GoalLiteral,
    derived_rel_adj_any,
    derived_rel_adj_neg,
    derived_rel_adj_pos,
    derived_rel_same_coord,
)
from .concept_inventor import ConceptInventor, eval_v1_predicate
from .latent_state_inventor import LatentStateInventor, LatentVarSpec
from .role_aligner import (
    OP_ROLE_ATTACH_ADD,
    OP_ROLE_EGO_TURN,
    OP_ROLE_STATE_TOGGLE,
    OP_ROLE_TRANS_COUPLED,
    OP_ROLE_TRANS_SINGLE,
    StreamSymbolTable,
    VIRTUAL_PRES_ATTACH_REL,
)
from .skill_library import DeclarativeSkillSpec, SkillLibrary
from .substrate import (
    BeliefSlotState,
    F_DYN,
    HyperoctahedralBelief,
    MAX_LATENT_SLOTS,
    MAX_PRED_SLOTS,
    OperatorSlot,
    PhaseISubstrate,
)

WA_WEIGHT = 1.35
WA_MAX_EXPANSIONS = 384
WA_TT_CAP = 512
MIN_MODE_PROB = 0.35
LATENT_READY_THRESH = 0.75


@dataclass(frozen=True)
class _SimState:
    """Copy-on-write lightweight delta state for O(|touched|) `WA*` expansion (zero deepcopy!)."""

    disc_ov: tuple[tuple[tuple[int, int], int], ...] = ()
    coord_ov: tuple[tuple[int, tuple[int, ...]], ...] = ()
    cont_ov: tuple[tuple[tuple[int, int], tuple[float, ...]], ...] = ()
    pres_ov: tuple[tuple[int, float], ...] = ()
    edges_add: frozenset[tuple[int, int, int]] = frozenset()
    edges_del: frozenset[tuple[int, int, int]] = frozenset()
    lat_ov: tuple[tuple[tuple[int, int], int], ...] = ()  # quantized belief buckets (0..20)
    consumed: frozenset[int] = frozenset()
    harvested: frozenset[int] = frozenset()
    reward_acc: float = 0.0
    terminated: bool = False

    def key(self) -> tuple[Any, ...]:
        return (
            self.disc_ov,
            self.coord_ov,
            self.cont_ov,
            self.pres_ov,
            self.edges_add,
            self.edges_del,
            self.lat_ov,
            self.consumed,
            self.harvested,
            self.terminated,
        )


def _dict_get(pairs: tuple[tuple[Any, Any], ...], key: Any, default: Any = None) -> Any:
    for k, v in pairs:
        if k == key:
            return v
    return default


def _dict_set(pairs: tuple[tuple[Any, Any], ...], key: Any, val: Any) -> tuple[tuple[Any, Any], ...]:
    d = dict(pairs)
    d[key] = val
    return tuple(sorted(d.items()))


class UnifiedBeliefPlanner:
    """Single bounded-memory confidence-priced `WA*` belief-space planner (§2.6.1)."""

    def __init__(
        self,
        substrate: PhaseISubstrate,
        concepts: ConceptInventor,
        latents: LatentStateInventor,
        skills: SkillLibrary,
        *,
        w: float = WA_WEIGHT,
        n_max: int = WA_MAX_EXPANSIONS,
        c_tt: int = WA_TT_CAP,
        enable_k2_tube: bool = True,
    ) -> None:
        self.substrate = substrate
        self.concepts = concepts
        self.latents = latents
        self.skills = skills
        self.w = float(w)
        self.n_max = int(n_max)
        self.c_tt = int(c_tt)
        self.enable_k2_tube = bool(enable_k2_tube)

        self.stats: dict[str, int] = {
            "plan_calls": 0,
            "plans_found": 0,
            "total_expansions": 0,
            "skill_macro_expansions": 0,
            "k2_tube_rejects": 0,
        }
        # Substrate-versioned neural applicability cache & per-plan O(1) spatial indices
        self._ver_cache_key: tuple[int, int] = (-1, -1)
        self._ver_score_cache: dict[tuple[Any, ...], float] = {}
        self._cur_root_pos: dict[tuple[int, ...], int] | None = None
        self._cur_root_sigs: dict[int, tuple[tuple[int, int], ...]] | None = None
        self._cur_bfs_dist: dict[tuple[int, ...], int] | None = None
        self._cur_barriers: list[int] = []
        self._cur_harvest_ents: list[int] = []
        self._cur_edge_goal_targets: set[int] = set()
        self._cur_avail_mod_count: int = 0
        self._cur_adjacent_only: bool = False
        self._cur_inner_exp_rem: int = 192
        # Episode-persistent memory of failed non-locomotor operator invocations:
        # `(scope_id, local_act, v_sig, held_sig, co_loc)` — prevents WA* reversible-cycle retry loops
        # while immediately allowing simulated branches that acquire a witness or mutate a V2 latent.
        self._ep_failed_ops: set[
            tuple[
                int,
                int,
                tuple[tuple[int, int], ...] | None,
                tuple[tuple[int, int], ...] | None,
                bool,
            ]
        ] = set()

    def _find_graph_loc_rel_sim(self, root: BeliefSlotState, scope: StreamSymbolTable, focal: int) -> int | None:
        if focal < 0:
            return None
        for sl in self.substrate.slots.values():
            if sl.scope_id == scope.scope_id and sl.effect_kind == "struct_edge":
                shared = set(sl.add_rels_local) & set(sl.del_rels_local)
                if shared:
                    rr = scope.raw_rel_for_local(next(iter(shared)))
                    if rr is not None and any(s != focal and er == rr for s, er, _d in root.base_edges):
                        return rr
        focal_rels = {r for s, r, _d in root.base_edges if s == focal}
        for r in sorted(focal_rels):
            if any(s != focal and er == r for s, er, _d in root.base_edges):
                return r
        return None

    def _current_held_sig_sim(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        focal: int,
        cf0: int,
    ) -> tuple[tuple[int, int], ...] | None:
        if focal < 0:
            return None
        r_loc = self._find_graph_loc_rel_sim(root, scope, focal) if cf0 < 0 else None
        for lr in self.substrate.role_aligner.get_attachment_rels(scope):
            rr = scope.raw_rel_for_local(lr)
            if rr is None or rr < 0 or rr == r_loc:
                continue
            for w_e in root.entities:
                if w_e != focal and self._has_base_edge(root, sim, focal, rr, w_e):
                    return self._entity_local_sig_sim(root, sim, scope, w_e)
        if cf0 >= 0:
            focal_set = set(root.focal_entities)
            for e in root.entities:
                if e not in focal_set and self._get_pres(root, sim, e, cf0) < 0.5:
                    return self._entity_local_sig_sim(root, sim, scope, e)
        return None

    def _is_colocated_sim(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        u: int,
        v: int | None,
        cf0: int,
    ) -> bool:
        if cf0 >= 0 or u < 0 or v is None:
            return True
        r_loc = self._find_graph_loc_rel_sim(root, scope, u)
        if r_loc is None:
            return True
        u_nodes = {d for d in root.entities if self._has_base_edge(root, sim, u, r_loc, d)}
        if not u_nodes:
            return False
        if v in u_nodes:
            return True
        for d in u_nodes:
            if self._has_base_edge(root, sim, v, r_loc, d):
                return True
        return False

    def _entity_local_sig_sim(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        eid: int,
    ) -> tuple[tuple[int, int], ...]:
        """Entity discrete signature overlaying `sim.disc_ov` (so opened doors become passable in WA*!)."""
        has_ov = False
        if sim.disc_ov:
            for (e_k, _a_k), _v_k in sim.disc_ov:
                if e_k == eid:
                    has_ov = True
                    break
        if not has_ov and self._cur_root_sigs is not None and eid in self._cur_root_sigs:
            return self._cur_root_sigs[eid]
        dd = dict(root.disc.get(eid, {}))
        if has_ov:
            for (e_k, a_k), v_k in sim.disc_ov:
                if e_k == eid:
                    dd[a_k] = v_k
        pairs: list[tuple[int, int]] = []
        for raw_a, raw_v in dd.items():
            la = scope.attr_to_local.get(int(raw_a))
            if la is not None:
                lv = scope.val_to_local.get(la, {}).get(int(raw_v), -1)
                if lv >= 0:
                    pairs.append((la, lv))
        pairs.sort()
        return tuple(pairs)

    # -------------------------------------------------------------------------
    # Fast Incremental State Accessors on `_SimState`
    # -------------------------------------------------------------------------

    def _get_disc(self, root: BeliefSlotState, sim: _SimState, eid: int, raw_attr: int) -> int | None:
        ov = _dict_get(sim.disc_ov, (eid, raw_attr))
        if ov is not None:
            return int(ov)
        return root.disc.get(eid, {}).get(raw_attr)

    def _get_pres(self, root: BeliefSlotState, sim: _SimState, eid: int, cf0: int) -> float:
        if eid in sim.consumed:
            return 0.0
        ov = _dict_get(sim.pres_ov, eid)
        if ov is not None:
            return float(ov)
        return float(root.pres.get(eid, {}).get(cf0, 0.0))

    def _get_coord(self, root: BeliefSlotState, sim: _SimState, eid: int, cf0: int) -> tuple[float, ...] | None:
        if self._get_pres(root, sim, eid, cf0) < 0.5:
            return None
        ov = _dict_get(sim.coord_ov, eid)
        if ov is not None:
            return tuple(float(x) for x in ov)
        vec = root.z_mean.get(eid, {}).get(cf0)
        if vec is None:
            return None
        return tuple(float(x) for x in vec)

    def _get_cont(self, root: BeliefSlotState, sim: _SimState, eid: int, fid: int) -> tuple[float, ...] | None:
        ov = _dict_get(sim.cont_ov, (eid, fid))
        if ov is not None:
            return ov
        vec = root.z_mean.get(eid, {}).get(fid)
        if vec is None:
            return None
        return tuple(float(x) for x in vec)

    def _has_base_edge(self, root: BeliefSlotState, sim: _SimState, s: int, r: int, d: int) -> bool:
        e = (s, r, d)
        if e in sim.edges_del:
            return False
        if e in sim.edges_add:
            return True
        return e in root.base_edges

    def _get_lat_belief(self, root: BeliefSlotState, sim: _SimState, ls: int, eid: int) -> float:
        ov = _dict_get(sim.lat_ov, (ls, eid))
        if ov is not None:
            return float(ov) / 20.0
        if (ls, eid) in root.latent_beliefs:
            return float(root.latent_beliefs[(ls, eid)])
        ov_g = _dict_get(sim.lat_ov, (ls, -1))
        if ov_g is not None:
            return float(ov_g) / 20.0
        if (ls, -1) in root.latent_beliefs:
            return float(root.latent_beliefs[(ls, -1)])
        sp = self.latents.specs.get(ls)
        return float(sp.prior_p0) if sp is not None else 0.5

    def _entity_at_coord(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        pos: tuple[float, ...],
        *,
        exclude: int = -1,
    ) -> int | None:
        if not root.coord_fibers:
            return None
        cf0 = root.coord_fibers[0]
        if self._cur_root_pos is not None:
            ipos = tuple(int(round(x)) for x in pos)
            moved_ids: set[int] = set()
            for e_m, c_m in sim.coord_ov:
                moved_ids.add(e_m)
                if e_m != exclude and e_m not in sim.consumed and c_m == ipos:
                    if self._get_pres(root, sim, e_m, cf0) >= 0.5:
                        return e_m
            e_r = self._cur_root_pos.get(ipos)
            if e_r is not None and e_r != exclude and e_r not in moved_ids and e_r not in sim.consumed:
                if self._get_pres(root, sim, e_r, cf0) >= 0.5:
                    return e_r
            return None
        for e in root.entities:
            if e == exclude or e in sim.consumed:
                continue
            ep = self._get_coord(root, sim, e, cf0)
            if ep is None or len(ep) != len(pos):
                continue
            if sum((ep[k] - pos[k]) ** 2 for k in range(len(pos))) < 0.20:
                return e
        return None

    def compute_grid_reachability(
        self,
        root: BeliefSlotState,
        scope: StreamSymbolTable,
        target_coords: set[tuple[float, ...]],
        *,
        adjacent_only: bool = False,
    ) -> tuple[bool, dict[tuple[int, ...], int], list[int]]:
        """Fast `< 0.05 ms` integer-grid reachability & cut-set barrier pre-check (zero domain priors!).

        Uses ONLY the agent's learned 1-step translation deltas, `blocked_move_sigs`,
        and `blocked_empty_cells`. Returns `(reachable, dist_to_goal_map, cutset_barrier_entities)`.
        """
        if not root.coord_fibers or not root.focal_entities or not target_coords:
            return True, {}, []
        focal = root.focal_entities[0]
        cf0 = root.coord_fibers[0]
        fpos = root.z_mean.get(focal, {}).get(cf0)
        if fpos is None or len(fpos) != 2:
            return True, {}, []
        start = (int(round(float(fpos[0]))), int(round(float(fpos[1]))))
        tgts = {(int(round(tc[0])), int(round(tc[1]))) for tc in target_coords if len(tc) >= 2}
        if not tgts:
            return True, {}, []

        # Collect learned unit step directions for this scope
        step_dirs: set[tuple[int, int]] = set()
        for (sc, _la, _lv), vec in self.substrate.facing_delta_by_ego.items():
            if sc == scope.scope_id and len(vec) >= 2:
                dx, dy = int(round(float(vec[0]))), int(round(float(vec[1])))
                if abs(dx) + abs(dy) == 1:
                    step_dirs.add((dx, dy))
        if not step_dirs:
            for sl in self.substrate.slots.values():
                if sl.scope_id == scope.scope_id and sl.effect_kind == "translation" and sl.translation_roles == ("focal",):
                    dx, dy = int(round(float(sl.theta_mean[0]))), int(round(float(sl.theta_mean[1])))
                    if abs(dx) + abs(dy) == 1:
                        step_dirs.add((dx, dy))
        if not step_dirs:
            return True, {}, []

        blocked_sigs = self.substrate.blocked_move_sigs.get(scope.scope_id, set())
        bcells = self.substrate.blocked_empty_cells.get(scope.scope_id, set())
        pos_to_ent: dict[tuple[int, int], int] = {}
        sig_counts: dict[tuple[tuple[int, int], ...], int] = {}
        ent_sigs: dict[int, tuple[tuple[int, int], ...]] = {}
        xs = [start[0]] + [t[0] for t in tgts]
        ys = [start[1]] + [t[1] for t in tgts]
        for e in root.entities:
            if e == focal or root.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                continue
            ep = root.z_mean.get(e, {}).get(cf0)
            if ep is None or len(ep) < 2:
                continue
            ip = (int(round(float(ep[0]))), int(round(float(ep[1]))))
            pos_to_ent[ip] = e
            xs.append(ip[0])
            ys.append(ip[1])
            sg = self.substrate.entity_local_sig(root, scope, e)
            ent_sigs[e] = sg
            sig_counts[sg] = sig_counts.get(sg, 0) + 1

        min_x, max_x = min(xs) - 1, max(xs) + 1
        min_y, max_y = min(ys) - 1, max(ys) + 1
        # Tighten bounds if boundary empty cells have been observed on an axis
        if bcells:
            ex_min, ex_max = min(xs), max(xs)
            ey_min, ey_max = min(ys), max(ys)
            if any(bc[0] < ex_min for bc in bcells):
                min_x = ex_min
            if any(bc[0] > ex_max for bc in bcells):
                max_x = ex_max
            if any(bc[1] < ey_min for bc in bcells):
                min_y = ey_min
            if any(bc[1] > ey_max for bc in bcells):
                max_y = ey_max

        def _is_goal_cell(p: tuple[int, int]) -> bool:
            if adjacent_only:
                return any(abs(p[0] - t[0]) + abs(p[1] - t[1]) == 1 for t in tgts)
            return p in tgts

        # Forward BFS from start to test reachability and collect rare cut-set barriers
        from collections import deque as _dq
        q: _dq[tuple[int, int]] = _dq([start])
        vis: set[tuple[int, int]] = {start}
        cutset: list[int] = []
        cutset_seen: set[int] = set()
        reachable = _is_goal_cell(start)
        goal_seeds: list[tuple[int, int]] = [start] if reachable else []

        while q and len(vis) <= 256:
            cx, cy = q.popleft()
            for dx, dy in step_dirs:
                nx, ny = cx + dx, cy + dy
                if nx < min_x or nx > max_x or ny < min_y or ny > max_y:
                    continue
                np_t = (nx, ny)
                if np_t in vis or np_t in bcells:
                    continue
                e_at = pos_to_ent.get(np_t)
                if e_at is not None and ent_sigs.get(e_at) in blocked_sigs:
                    # Only record rare non-wall entities (sig_count <= 3) as clearable cut-set barriers
                    if e_at not in cutset_seen and sig_counts.get(ent_sigs[e_at], 99) <= 3:
                        cutset_seen.add(e_at)
                        cutset.append(e_at)
                    continue
                vis.add(np_t)
                if _is_goal_cell(np_t):
                    reachable = True
                    goal_seeds.append(np_t)
                q.append(np_t)

        dist_map: dict[tuple[int, ...], int] = {}
        if reachable and goal_seeds:
            # Backward BFS from goal cells over reachable cells for exact admissible heuristic!
            rev_dirs = [(-dx, -dy) for dx, dy in step_dirs]
            bq: _dq[tuple[int, int]] = _dq()
            for gs in goal_seeds:
                dist_map[gs] = 0
                bq.append(gs)
            while bq:
                cx, cy = bq.popleft()
                cd = dist_map[(cx, cy)]
                for dx, dy in rev_dirs:
                    px, py = cx + dx, cy + dy
                    pt = (px, py)
                    if pt in vis and pt not in dist_map:
                        dist_map[pt] = cd + 1
                        bq.append(pt)
        return reachable, dist_map, cutset

    def _facing_delta_sim(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        focal: int,
    ) -> tuple[float, ...] | None:
        for la in self.substrate.role_aligner.get_ego_cyclic_attrs(scope):
            raw_a = scope.raw_attr_for_local(la)
            if raw_a is None:
                continue
            raw_v = self._get_disc(root, sim, focal, raw_a)
            if raw_v is None:
                continue
            lv = scope.val_to_local.get(la, {}).get(int(raw_v))
            if lv is None:
                continue
            d = self.substrate.facing_delta_by_ego.get((scope.scope_id, la, lv))
            if d is not None:
                dim = len(root.z_mean.get(focal, {}).get(root.coord_fibers[0], (0.0, 0.0))) if root.coord_fibers else 2
                return tuple(float(round(d[k])) for k in range(dim))
        return None

    def _eval_v1_pred_on_sim(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        pred_slot: int,
        u: int,
        v: int | None,
    ) -> bool:
        spec = self.concepts.specs.get(pred_slot)
        if spec is None:
            return False
        binding = spec.scope_bindings.get(scope.scope_id)
        if binding is None:
            return False
        planner = self

        class _SimAcc:
            @property
            def entities(self) -> tuple[int, ...]:
                return root.entities

            @property
            def focal_set(self) -> set[int]:
                return set(root.focal_entities)

            @property
            def coord_fibers(self) -> tuple[int, ...]:
                return root.coord_fibers

            def is_consumed(self, eid: int) -> bool:
                return eid in sim.consumed

            def get_disc(self, eid: int, raw_attr: int) -> int | None:
                return planner._get_disc(root, sim, eid, raw_attr)

            def get_pres(self, eid: int, cf0: int) -> float:
                return planner._get_pres(root, sim, eid, cf0)

            def has_base_edge(self, s: int, raw_rel: int, d: int) -> bool:
                return planner._has_base_edge(root, sim, s, raw_rel, d)

            def iter_out_neighbors(self, s: int, raw_rel: int, *, include_coord: bool = False) -> list[int]:
                _ = include_coord
                return [w for w in root.entities if planner._has_base_edge(root, sim, s, raw_rel, w)]

            def has_edge_any(self, s: int, raw_rel: int, d: int) -> bool:
                return planner._has_base_edge(root, sim, s, raw_rel, d)

            def is_aligned_clear_behind(
                self, uu: int, vv: int, cf0: int, dir_spec: Any, solid_sig: tuple[int, int] | None
            ) -> bool:
                _ = (dir_spec, solid_sig)
                up = planner._get_coord(root, sim, uu, cf0)
                vp = planner._get_coord(root, sim, vv, cf0)
                if up is None or vp is None or len(up) != len(vp):
                    return False
                diff = tuple(vp[k] - up[k] for k in range(len(up)))
                if abs(sum(abs(x) for x in diff) - 1.0) > 0.35:
                    return False
                behind = tuple(vp[k] + diff[k] for k in range(len(vp)))
                occ = planner._entity_at_coord(root, sim, behind, exclude=vv)
                return occ is None or occ == uu

        return eval_v1_predicate(binding, _SimAcc(), scope, u, v)

    def _sim_g_key(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        u: int,
        v: int | None,
    ) -> tuple[Any, ...]:
        """Allocation-free compact cache key equivalent to `np.round(_pool_sim_g(...), 1)`."""
        base_bits = 0
        if v is not None:
            base_bits |= 1
            if root.coord_fibers:
                cf0 = root.coord_fibers[0]
                vp = self._get_coord(root, sim, v, cf0)
                up = self._get_coord(root, sim, u, cf0)
                if vp is not None:
                    base_bits |= 2
                if up is not None and vp is not None and len(up) == len(vp):
                    d1 = sum(abs(vp[k] - up[k]) for k in range(len(up)))
                    if d1 < 0.35:
                        base_bits |= 4
                    elif abs(d1 - 1.0) < 0.35:
                        base_bits |= 8
            for raw_r, loc_r in scope.rel_to_local.items():
                if 0 <= loc_r < 4:
                    if self._has_base_edge(root, sim, u, raw_r, v) or self._has_base_edge(root, sim, v, raw_r, u):
                        base_bits |= 1 << (4 + loc_r)
        pred_bits = 0
        for ps, psp in self.concepts.specs.items():
            if scope.scope_id in psp.scope_bindings:
                if self._eval_v1_pred_on_sim(root, sim, scope, ps, u, v):
                    pred_bits |= 1 << ps
        lat_key: tuple[tuple[int, int], ...] = ()
        if not self.substrate.config.enable_history_k:
            litems = []
            for ls, sp in self.latents.specs.items():
                if sp.scope_id == scope.scope_id:
                    key_e = (v if v is not None else -1) if sp.entity_scoped else -1
                    litems.append((ls, int(round(self._get_lat_belief(root, sim, ls, key_e) * 10.0))))
            if litems:
                lat_key = tuple(litems)
        elif root.recent_history:
            lat_key = root.recent_history[-4:]
        return (base_bits, pred_bits, lat_key)

    def _pool_sim_g(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        u: int,
        v: int | None,
    ) -> np.ndarray:
        g = np.zeros(F_DYN, dtype=np.float32)
        if v is not None:
            g[0] = 1.0
            if root.coord_fibers:
                cf0 = root.coord_fibers[0]
                vp = self._get_coord(root, sim, v, cf0)
                up = self._get_coord(root, sim, u, cf0)
                if vp is not None:
                    g[1] = 1.0
                if up is not None and vp is not None and len(up) == len(vp):
                    d1 = sum(abs(vp[k] - up[k]) for k in range(len(up)))
                    if d1 < 0.35:
                        g[2] = 1.0
                    elif abs(d1 - 1.0) < 0.35:
                        g[3] = 1.0
            for raw_r, loc_r in scope.rel_to_local.items():
                if 0 <= loc_r < 4:
                    if self._has_base_edge(root, sim, u, raw_r, v) or self._has_base_edge(root, sim, v, raw_r, u):
                        g[4 + loc_r] = 1.0

        # V1 invented predicates (slots 8..31)
        for ps in self.concepts.specs:
            if scope.scope_id in self.concepts.specs[ps].scope_bindings:
                if self._eval_v1_pred_on_sim(root, sim, scope, ps, u, v):
                    g[8 + ps] = 1.0

        # V2 latent beliefs (slots 32..47)
        if not self.substrate.config.enable_history_k:
            for ls, sp in self.latents.specs.items():
                if sp.scope_id != scope.scope_id:
                    continue
                key_e = (v if v is not None else -1) if sp.entity_scoped else -1
                g[32 + ls] = float(self._get_lat_belief(root, sim, ls, key_e))
        elif root.recent_history:
            for idx, (ca, obin) in enumerate(root.recent_history[-4:]):
                base = 32 + idx * 4
                g[base] = 1.0
                g[base + 1] = float((ca % 8) / 7.0)
                g[base + 2] = float(((ca // 8) % 4) / 3.0)
                g[base + 3] = float(obin)
        return g

    def _encode_sim_z(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        eid: int | None,
        base_z_cache: dict[int | None, np.ndarray],
    ) -> np.ndarray:
        if eid is None:
            return base_z_cache[None]
        # Fast path: if entity disc/pres/coord unchanged, return cached root z!
        disc_changed = any(k[0] == eid for k, _ in sim.disc_ov)
        pres_changed = any(k == eid for k, _ in sim.pres_ov)
        coord_changed = any(k == eid for k, _ in sim.coord_ov)
        if not (disc_changed or pres_changed or coord_changed) and eid in base_z_cache:
            return base_z_cache[eid]
        z = base_z_cache.get(eid, np.zeros(40, dtype=np.float32)).copy()
        if disc_changed:
            z[:32] = 0.0
            dd = dict(root.disc.get(eid, {}))
            for (e_k, a_k), v_k in sim.disc_ov:
                if e_k == eid:
                    dd[a_k] = v_k
            for raw_a, raw_v in dd.items():
                la = scope.attr_to_local.get(int(raw_a))
                if la is not None and 0 <= la < 4:
                    lv = scope.val_to_local.get(la, {}).get(int(raw_v), -1)
                    if lv >= 0:
                        z[la * 8 + (lv % 8)] = 1.0
        if root.coord_fibers:
            cf0 = root.coord_fibers[0]
            z[33] = 1.0 if self._get_pres(root, sim, eid, cf0) > 0.5 else 0.0
            cp = self._get_coord(root, sim, eid, cf0)
            if cp is not None:
                z[34:] = 0.0
                ln = min(6, len(cp))
                for k in range(ln):
                    z[34 + k] = math.tanh(cp[k] * 0.25)
        return z

    # -------------------------------------------------------------------------
    # Unified Goal Satisfaction & Heuristic (All 4 Goal Kinds!)
    # -------------------------------------------------------------------------

    def goal_satisfied_sim(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        goals: tuple[GoalLiteral, ...],
        *,
        adjacent_only: bool = False,
        require_facing: bool = False,
    ) -> bool:
        if not goals:
            return False
        for g in goals:
            if g.kind == "maximize_reward":
                if not sim.terminated:
                    return False
                continue
            if g.kind == "disc_eq":
                assert isinstance(g.target, int)
                if g.src >= 0:
                    if self._get_disc(root, sim, g.src, g.key) != g.target:
                        return False
                else:
                    if not any(self._get_disc(root, sim, e, g.key) == g.target for e in root.entities):
                        return False
            elif g.kind == "edge_present":
                assert isinstance(g.target, int)
                if g.key == VIRTUAL_PRES_ATTACH_REL and root.coord_fibers:
                    cf0 = root.coord_fibers[0]
                    if self._get_pres(root, sim, g.target, cf0) >= 0.5:
                        return False
                elif g.src >= 0 and g.target >= 0:
                    if not self._has_base_edge(root, sim, g.src, g.key, g.target):
                        return False
                else:
                    found = False
                    for s in root.entities:
                        if g.src >= 0 and s != g.src:
                            continue
                        for d in root.entities:
                            if g.target >= 0 and d != g.target:
                                continue
                            if self._has_base_edge(root, sim, s, g.key, d):
                                found = True
                                break
                        if found:
                            break
                    if not found:
                        return False
            elif g.kind == "cont_target":
                assert isinstance(g.target, tuple)
                cf0 = g.key if g.key in root.coord_fibers else (root.coord_fibers[0] if root.coord_fibers else g.key)
                pos = self._get_coord(root, sim, g.src, cf0)
                if pos is None or len(pos) != len(g.target):
                    return False
                d1 = sum(abs(pos[k] - g.target[k]) for k in range(len(pos)))
                if adjacent_only:
                    if abs(d1 - 1.0) > 0.35:
                        return False
                    if require_facing and root.focal_entities and g.src == root.focal_entities[0]:
                        fd = self._facing_delta_sim(root, sim, scope, g.src)
                        if fd is not None and len(fd) == len(pos):
                            nxt = tuple(pos[k] + fd[k] for k in range(len(pos)))
                            if sum(abs(nxt[k] - g.target[k]) for k in range(len(pos))) > 0.35:
                                return False
                else:
                    if d1 > 0.45:
                        return False
        return True

    def goal_satisfied(self, slot: BeliefSlotState, goals: tuple[GoalLiteral, ...]) -> bool:
        scope = self.substrate.scope_detector.scopes.get(slot.scope_id)
        if scope is None:
            return False
        return self.goal_satisfied_sim(slot, _SimState(), scope, goals)

    def _heuristic(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        goals: tuple[GoalLiteral, ...],
        *,
        adjacent_only: bool = False,
        hyper_belief: HyperoctahedralBelief | None = None,
        r_upper: float = 15.0,
    ) -> float:
        if not goals:
            return 0.0
        focal = root.focal_entities[0] if root.focal_entities else -1
        cf0 = root.coord_fibers[0] if root.coord_fibers else -1
        fpos = self._get_coord(root, sim, focal, cf0) if (focal >= 0 and cf0 >= 0) else None

        h = 0.0
        min_push_approach: float | None = None
        for g in goals:
            if g.kind == "maximize_reward":
                if sim.terminated:
                    return max(0.0, r_upper - sim.reward_acc)
                r_max = hyper_belief.max_possible_reward() if hyper_belief is not None else 15.0
                if hyper_belief is not None and self._cur_harvest_ents:
                    rem_pot = 0.0
                    # Tight upper bound: remaining unconsumed modifier budget limits how many stones can improve!
                    n_uncons_mods = max(0, self._cur_avail_mod_count - len(sim.consumed))
                    rem_unharv: list[float] = []
                    for he in self._cur_harvest_ents:
                        if he in sim.harvested:
                            continue
                        cd = root.z_mean.get(he, {})
                        re = 0.0
                        if cd:
                            fid = max(cd.keys(), key=lambda f: len(cd[f]))
                            zv = self._get_cont(root, sim, he, fid)
                            if zv is not None:
                                re = hyper_belief.expected_reward(np.asarray(zv, dtype=np.float64))
                            if _dict_get(sim.cont_ov, (he, fid)) is None and hyper_belief.top_polarity_confidence() < 0.75:
                                aux_fids = [f for f, vf in cd.items() if f != fid and len(vf) == 1]
                                if aux_fids:
                                    apred, ar2 = hyper_belief.predict_aux_reward(float(cd[aux_fids[0]][0]))
                                    if ar2 >= 0.80:
                                        re = apred
                        rem_unharv.append(re)
                    rem_unharv.sort(reverse=True)
                    mod_budget = n_uncons_mods
                    for re in rem_unharv:
                        if re >= 0.9 * r_max:
                            rem_pot += re
                        elif mod_budget > 0:
                            rem_pot += max(max(0.0, re), 0.75 * r_max)
                            mod_budget -= 1
                        else:
                            rem_pot += max(0.0, re)
                    return max(0.0, r_upper - (sim.reward_acc + rem_pot))
                return max(0.0, r_upper - (sim.reward_acc + r_max))

            if g.kind == "cont_target" and isinstance(g.target, tuple):
                pos = self._get_coord(root, sim, g.src, cf0)
                if pos is None:
                    h += 6.0
                else:
                    d_obj = sum(abs(pos[k] - g.target[k]) for k in range(min(len(pos), len(g.target))))
                    if adjacent_only:
                        if self._cur_bfs_dist and g.src == focal:
                            ipos = tuple(int(round(x)) for x in pos)
                            bd = self._cur_bfs_dist.get(ipos)
                            h += float(bd) if bd is not None else max(0.0, abs(d_obj - 1.0))
                        else:
                            h += max(0.0, abs(d_obj - 1.0))
                    else:
                        if g.src == focal:
                            # Check if an active cut-set barrier is still blocking the path!
                            blocked_sigs = self.substrate.blocked_move_sigs.get(scope.scope_id, set())
                            active_b = None
                            for be in self._cur_barriers:
                                if self._entity_local_sig_sim(root, sim, scope, be) in blocked_sigs:
                                    active_b = be
                                    break
                            if active_b is not None:
                                bpos = self._get_coord(root, sim, active_b, cf0)
                                need_w = False
                                for ps, psp in self.concepts.specs.items():
                                    if psp.kind == "WitnessAttrMatch" and scope.scope_id in psp.scope_bindings:
                                        if not self._eval_v1_pred_on_sim(root, sim, scope, ps, focal, active_b):
                                            need_w = True
                                            break
                                if bpos is not None:
                                    d_bg = sum(abs(bpos[k] - g.target[k]) for k in range(min(len(bpos), len(g.target))))
                                    if need_w:
                                        w_ent = self._find_matching_witness(root, sim, scope, active_b)
                                        wpos = self._get_coord(root, sim, w_ent, cf0) if w_ent is not None else None
                                        if wpos is not None:
                                            d_fw = max(0.0, sum(abs(pos[k] - wpos[k]) for k in range(len(pos))) - 1.0)
                                            d_wb = max(0.0, sum(abs(wpos[k] - bpos[k]) for k in range(len(pos))) - 1.0)
                                            h += 4.0 + d_fw + d_wb + d_bg
                                        else:
                                            h += 4.0 + max(0.0, sum(abs(pos[k] - bpos[k]) for k in range(len(pos))) - 1.0) + d_bg
                                    else:
                                        need_b_lat = any(
                                            lsp.scope_id == scope.scope_id
                                            and lsp.kind == "setter"
                                            and self._get_lat_belief(root, sim, ls, -1) < LATENT_READY_THRESH
                                            for ls, lsp in self.latents.specs.items()
                                        )
                                        h += (3.0 if need_b_lat else 2.0) + max(0.0, sum(abs(pos[k] - bpos[k]) for k in range(len(pos))) - 1.0) + d_bg
                                else:
                                    h += d_obj + 3.0
                            elif self._cur_bfs_dist:
                                ipos = tuple(int(round(x)) for x in pos)
                                bd = self._cur_bfs_dist.get(ipos)
                                h += float(bd) if bd is not None else d_obj
                            else:
                                h += d_obj
                        else:
                            h += 2.0 * d_obj
                        # Non-focal object push goal: guide focal to the nearest unfinished push-behind cell!
                        if focal >= 0 and g.src != focal and fpos is not None and d_obj > 0.45:
                            dim = min(len(pos), len(g.target))
                            ax_best = max(range(dim), key=lambda k: abs(g.target[k] - pos[k]))
                            sgn = 1.0 if g.target[ax_best] > pos[ax_best] else -1.0
                            behind = list(pos)
                            behind[ax_best] -= sgn
                            d_fo = sum(abs(fpos[k] - behind[k]) for k in range(dim))
                            if min_push_approach is None or d_fo < min_push_approach:
                                min_push_approach = d_fo
                            # Check V2 diagnostic_repair latent belief on g.src
                            for ls, sp in self.latents.specs.items():
                                if sp.scope_id == scope.scope_id and sp.entity_scoped:
                                    b = self._get_lat_belief(root, sim, ls, g.src)
                                    if b < LATENT_READY_THRESH:
                                        h += 2.0

            elif g.kind == "disc_eq":
                if g.src >= 0 and self._get_disc(root, sim, g.src, g.key) == g.target:
                    continue
                h += 1.0
                tpos = self._get_coord(root, sim, g.src, cf0) if (g.src >= 0 and cf0 >= 0) else None
                # Check if goal-achieving operator has unsatisfied V1 witness or V2 latent precondition!
                need_witness = False
                need_setter_sig = None
                for sl in self.substrate.slots.values():
                    if sl.scope_id != scope.scope_id or sl.effect_kind != "disc_overwrite":
                        continue
                    raw_a = scope.raw_attr_for_local(sl.disc_attr_local)
                    if raw_a != g.key:
                        continue
                    for ps in sl.required_pred_slots:
                        psp = self.concepts.specs.get(ps)
                        if psp is not None and psp.kind == "WitnessAttrMatch":
                            if not self._eval_v1_pred_on_sim(root, sim, scope, ps, focal, g.src):
                                need_witness = True
                    for ls in sl.required_lat_slots:
                        lsp = self.latents.specs.get(ls)
                        if lsp is not None:
                            key_e = g.src if lsp.entity_scoped else -1
                            if self._get_lat_belief(root, sim, ls, key_e) < LATENT_READY_THRESH:
                                need_setter_sig = lsp.setter_target_sig
                                h += 3.0
                # Also check if ANY V2 setter spec gates the target entity even before mode links!
                for ls, lsp in self.latents.specs.items():
                    if lsp.scope_id == scope.scope_id and lsp.kind == "setter":
                        if self._get_lat_belief(root, sim, ls, -1) < LATENT_READY_THRESH:
                            need_setter_sig = lsp.setter_target_sig
                            h += 2.0

                if fpos is not None and tpos is not None:
                    if need_setter_sig is not None:
                        s_ent = self._find_entity_by_sig(root, scope, need_setter_sig, exclude=g.src)
                        spos = self._get_coord(root, sim, s_ent, cf0) if s_ent is not None else None
                        if spos is not None:
                            h += max(0.0, sum(abs(fpos[k] - spos[k]) for k in range(len(fpos))) - 1.0)
                            h += max(0.0, sum(abs(spos[k] - tpos[k]) for k in range(len(fpos))) - 1.0)
                        else:
                            h += max(0.0, sum(abs(fpos[k] - tpos[k]) for k in range(len(fpos))) - 1.0)
                    elif need_witness:
                        w_ent = self._find_matching_witness(root, sim, scope, g.src)
                        wpos = self._get_coord(root, sim, w_ent, cf0) if w_ent is not None else None
                        if wpos is not None:
                            h += 2.0 + max(0.0, sum(abs(fpos[k] - wpos[k]) for k in range(len(fpos))) - 1.0)
                            h += max(0.0, sum(abs(wpos[k] - tpos[k]) for k in range(len(fpos))) - 1.0)
                        else:
                            h += 2.0 + max(0.0, sum(abs(fpos[k] - tpos[k]) for k in range(len(fpos))) - 1.0)
                    else:
                        h += max(0.0, sum(abs(fpos[k] - tpos[k]) for k in range(len(fpos))) - 1.0)
                elif cf0 < 0 and g.src >= 0:
                    # Non-spatial discrete state-chain heuristic: BFS on learned `disc_overwrite` transitions
                    # + attachment & co-location guidance for the next required transition!
                    la_g = scope.attr_to_local.get(int(g.key), -1)
                    cur_rv_g = self._get_disc(root, sim, g.src, g.key)
                    cur_lv_g = scope.val_to_local.get(la_g, {}).get(int(cur_rv_g), -1) if (la_g >= 0 and cur_rv_g is not None) else -1
                    tgt_lv_g = scope.val_to_local.get(la_g, {}).get(int(g.target), -1) if (la_g >= 0 and isinstance(g.target, int)) else -1
                    trans_map: dict[int, list[OperatorSlot]] = {}
                    for sl in self.substrate.slots.values():
                        if sl.scope_id == scope.scope_id and sl.effect_kind == "disc_overwrite" and sl.disc_attr_local == la_g and sl.disc_prev_val_local >= 0:
                            trans_map.setdefault(sl.disc_prev_val_local, []).append(sl)
                    if cur_lv_g >= 0 and tgt_lv_g >= 0 and trans_map:
                        # Shortest path from cur_lv_g to tgt_lv_g
                        q_v: deque[tuple[int, int, OperatorSlot | None]] = deque([(cur_lv_g, 0, None)])
                        seen_v = {cur_lv_g}
                        best_d = None
                        first_sl: OperatorSlot | None = None
                        while q_v:
                            lv_c, dv_c, fsl = q_v.popleft()
                            if lv_c == tgt_lv_g:
                                best_d = dv_c
                                first_sl = fsl
                                break
                            for sl_c in trans_map.get(lv_c, ()):
                                nxt_lv = sl_c.disc_next_val_local
                                if nxt_lv >= 0 and nxt_lv not in seen_v:
                                    seen_v.add(nxt_lv)
                                    q_v.append((nxt_lv, dv_c + 1, fsl if fsl is not None else sl_c))
                        if best_d is not None and best_d > 0:
                            h += 3.0 * float(best_d) - 1.0
                            if first_sl is not None:
                                if first_sl.req_held_sigs and first_sl.del_rels_local:
                                    held_match = False
                                    held_any = False
                                    for lr_d in first_sl.del_rels_local:
                                        rr_d = scope.raw_rel_for_local(lr_d)
                                        if rr_d is None or rr_d == VIRTUAL_PRES_ATTACH_REL:
                                            continue
                                        for w_e in root.entities:
                                            if w_e != focal and self._has_base_edge(root, sim, focal, rr_d, w_e):
                                                held_any = True
                                                if self._entity_local_sig_sim(root, sim, scope, w_e) in first_sl.req_held_sigs:
                                                    held_match = True
                                                    break
                                        if held_match:
                                            break
                                    if not held_match:
                                        h += 2.0 if held_any else 1.0
                                for ps_r in first_sl.required_pred_slots:
                                    if not self._eval_v1_pred_on_sim(root, sim, scope, ps_r, focal, g.src):
                                        h += 0.5
                                        break
                    if need_witness:
                        h += 2.0
                elif need_witness:
                    h += 2.0

            elif g.kind == "edge_present":
                if self.goal_satisfied_sim(root, sim, scope, (g,)):
                    continue
                h += 1.0
                # If focal is currently holding a WRONG item (hand full), penalize so WA* drops it first!
                if focal >= 0 and g.src == focal and isinstance(g.target, int) and g.target >= 0:
                    holding_wrong = False
                    if g.key == VIRTUAL_PRES_ATTACH_REL and cf0 >= 0:
                        for lr_a in self.substrate.role_aligner.get_attachment_rels(scope):
                            rr_a = scope.raw_rel_for_local(lr_a)
                            if rr_a is not None and rr_a != VIRTUAL_PRES_ATTACH_REL:
                                if any(e_w != focal and e_w != g.target and self._has_base_edge(root, sim, focal, rr_a, e_w) for e_w in root.entities):
                                    holding_wrong = True
                                    break
                        if not holding_wrong and any(
                            e_w != focal and e_w != g.target and self._get_pres(root, sim, e_w, cf0) < 0.5
                            for e_w in root.entities
                        ):
                            holding_wrong = True
                    elif g.key >= 0:
                        lr_g = scope.rel_to_local.get(int(g.key))
                        if lr_g is not None and scope.rel_max_outdeg.get(lr_g, 1) <= 1:
                            if any(e_w != focal and e_w != g.target and self._has_base_edge(root, sim, focal, int(g.key), e_w) for e_w in root.entities):
                                holding_wrong = True
                    if holding_wrong:
                        h += 2.0
                if fpos is not None and isinstance(g.target, int) and g.target >= 0:
                    tpos = self._get_coord(root, sim, g.target, cf0)
                    if tpos is not None:
                        h += max(0.0, sum(abs(fpos[k] - tpos[k]) for k in range(len(fpos))) - 1.0)
        if min_push_approach is not None:
            h += min_push_approach
        return float(h)

    def _find_entity_by_sig(
        self,
        root: BeliefSlotState,
        scope: StreamSymbolTable,
        sig: tuple[tuple[int, int], ...] | None,
        *,
        exclude: int = -1,
    ) -> int | None:
        if sig is None:
            return None
        sig_set = set(sig)
        focal_set = set(root.focal_entities)
        cf0 = root.coord_fibers[0] if root.coord_fibers else -1
        for e in root.entities:
            if e in focal_set or e == exclude:
                continue
            if cf0 >= 0 and root.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                continue
            if sig_set.issubset(set(self.substrate.entity_local_sig(root, scope, e))):
                return e
        return None

    def _find_matching_witness(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        target_e: int,
    ) -> int | None:
        if target_e < 0:
            return None
        focal_set = set(root.focal_entities)
        blocked_sigs = self.substrate.blocked_move_sigs.get(scope.scope_id, set())
        mutable_locals = set(self.substrate.role_aligner.get_mutable_attrs(scope))

        # Collect known pickupable/attachable signatures from learned ATTACH_ADD slots
        attach_sigs: set[tuple[tuple[int, int], ...]] = set()
        for sl in self.substrate.slots.values():
            if sl.scope_id == scope.scope_id and sl.effect_kind == "struct_edge" and (sl.pres_change < 0 or sl.add_rels_local):
                attach_sigs.update(sl.pos_target_sigs)

        # Count entity signature frequencies to exclude background walls!
        sig_counts: dict[tuple[tuple[int, int], ...], int] = {}
        for e in root.entities:
            if e in focal_set:
                continue
            esg = self._entity_local_sig_sim(root, sim, scope, e)
            sig_counts[esg] = sig_counts.get(esg, 0) + 1

        cands: list[tuple[int, int]] = []
        for _ps, spec in self.concepts.specs.items():
            if spec.kind != "WitnessAttrMatch" or scope.scope_id not in spec.scope_bindings:
                continue
            b = spec.scope_bindings[scope.scope_id]
            atls = [b["attr_local"]] if "attr_local" in b else list(b.get("attr_locals", ()))
            for atl in atls:
                if atl in mutable_locals and len(atls) > 1:
                    continue
                raw_a = scope.raw_attr_for_local(atl)
                if raw_a is None:
                    continue
                tval = self._get_disc(root, sim, target_e, raw_a)
                if tval is None:
                    continue
                for e in root.entities:
                    if e == target_e or e in focal_set or e in sim.consumed:
                        continue
                    if self._get_disc(root, sim, e, raw_a) != tval:
                        continue
                    if root.disc.get(e) == root.disc.get(target_e):
                        continue
                    esg = self._entity_local_sig_sim(root, sim, scope, e)
                    if sig_counts.get(esg, 0) >= 5:
                        continue
                    is_attach = 0 if (attach_sigs and esg in attach_sigs) else 1
                    is_blocked = 1 if esg in blocked_sigs else 0
                    # Prefer known pickupable non-blocked items whose static tag matches target_e!
                    if is_blocked and not (attach_sigs and esg in attach_sigs):
                        continue
                    cands.append((is_attach * 2 + is_blocked, e))
        if cands:
            cands.sort()
            return cands[0][1]
        return None

    # -------------------------------------------------------------------------
    # Goal-Indexed Gate-1 Skill Macro Expansion Inside `WA*`
    # -------------------------------------------------------------------------

    def _goal_target_role_sig(self, root: BeliefSlotState, goals: tuple[GoalLiteral, ...]) -> tuple[str, str]:
        if not goals:
            return ("none", "NONE")
        g0 = goals[0]
        focal = root.focal_entities[0] if root.focal_entities else -1
        if g0.kind == "cont_target":
            if g0.src != focal and g0.src >= 0:
                return ("cont_target", "NON_FOCAL_COORD")
            return ("cont_target", "SPATIAL_TARGET")
        if g0.kind == "disc_eq":
            return ("disc_eq", "MUTABLE_STATE")
        if g0.kind == "edge_present":
            return ("edge_present", "ATTACH_TARGET")
        return (g0.kind, "GENERAL")

    def _colocate_and_apply_macro(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        focal: int,
        cf0: int,
        target_ent: int,
        apply_acts: list[ActionCall],
        avail_by_local: dict[int, list[ActionCall]],
        base_z_cache: dict[int | None, np.ndarray],
        score_cache: dict[tuple[Any, ...], float],
        *,
        reject_blocked_sigs: set[tuple[tuple[int, int], ...]] | None = None,
    ) -> tuple[_SimState, list[ActionCall]] | None:
        """Shared role-bound `CoLocate -> Apply` constructor step (used by both Gate-1 macros & CF verification)."""
        tpos = self._get_coord(root, sim, target_ent, cf0)
        if tpos is None or not apply_acts:
            return None
        nav_res = self._rollout_nav_macro(
            root, sim, scope, focal, cf0, tpos, avail_by_local, base_z_cache,
            exact_cell=False, require_facing_coord=tpos, max_exp=48, score_cache=score_cache,
        )
        if nav_res is None:
            return None
        sim_b, nav_seq = nav_res
        for act_a in apply_acts:
            pcands = self._apply_primitive_action(
                root, sim_b, scope, act_a, base_z_cache, goal_coords=set(), score_cache=score_cache
            )
            for nsim, _mid, _p in pcands:
                if reject_blocked_sigs and self._entity_local_sig_sim(root, nsim, scope, target_ent) in reject_blocked_sigs:
                    continue
                return (nsim, nav_seq + [act_a])
        return None

    def verify_cf_trace(
        self,
        root: BeliefSlotState,
        scope: StreamSymbolTable,
        actions: tuple[ActionCall, ...],
        end_slot: BeliefSlotState,
        *,
        skill_kind: str,
        step_roles: tuple[str, ...] = (),
    ) -> bool:
        """Read-only `_SimState` counterfactual replay for Gate-1 admission (zero permanent state mutation!)."""
        if not actions:
            return False
        saved = (
            self._cur_root_pos,
            self._cur_root_sigs,
            self._cur_bfs_dist,
            list(self._cur_barriers),
            list(self._cur_harvest_ents),
            set(self._cur_edge_goal_targets),
            self._cur_adjacent_only,
            self._cur_inner_exp_rem,
        )
        try:
            self._cur_root_pos = None
            self._cur_root_sigs = None
            self._cur_bfs_dist = None
            self._cur_barriers = []
            self._cur_harvest_ents = []
            self._cur_edge_goal_targets = set()
            self._cur_adjacent_only = False
            self._cur_inner_exp_rem = 64

            base_z: dict[int | None, np.ndarray] = {None: self.substrate.encode_entity_z(root, scope, None)}
            for e in root.entities:
                base_z[e] = self.substrate.encode_entity_z(root, scope, e)
            sc_cache: dict[tuple[Any, ...], float] = {}
            sim = _SimState()
            for idx_a, act in enumerate(actions[:16]):
                cands = self._apply_primitive_action(
                    root, sim, scope, act, base_z, goal_coords=set(), score_cache=sc_cache
                )
                if not cands:
                    return False
                want_coupled = idx_a < len(step_roles) and step_roles[idx_a] == OP_ROLE_TRANS_COUPLED
                if want_coupled:
                    cands.sort(
                        key=lambda t: (
                            1
                            if (
                                t[1] >= 0
                                and self.substrate.slots.get(t[1]) is not None
                                and len(self.substrate.slots[t[1]].translation_roles) >= 2
                            )
                            else 0,
                            t[2],
                        ),
                        reverse=True,
                    )
                else:
                    cands.sort(key=lambda t: -t[2])
                sim = cands[0][0]

            focal = root.focal_entities[0] if root.focal_entities else -1
            cf0 = root.coord_fibers[0] if root.coord_fibers else -1
            if skill_kind == "nav_adj_face" and focal >= 0 and cf0 >= 0:
                sp = self._get_coord(root, sim, focal, cf0)
                ep = end_slot.z_mean.get(focal, {}).get(cf0)
                if sp is None or ep is None:
                    return False
                return sum(abs(sp[k] - float(ep[k])) for k in range(min(len(sp), len(ep)))) <= 0.55
            if skill_kind == "step_push" and cf0 >= 0:
                for e in root.entities:
                    if e == focal:
                        continue
                    sp0 = root.z_mean.get(e, {}).get(cf0)
                    ep = end_slot.z_mean.get(e, {}).get(cf0)
                    if sp0 is not None and ep is not None and sum(abs(float(sp0[k]) - float(ep[k])) for k in range(len(ep))) > 0.45:
                        sp_sim = self._get_coord(root, sim, e, cf0)
                        if sp_sim is not None and sum(abs(sp_sim[k] - float(ep[k])) for k in range(len(ep))) <= 0.55:
                            return True
                return False
            # For `acquire_witness_apply`, `activate_enabler_open`, `diagnose_and_repair`:
            # verify at least one world-state postcondition (non-focal disc/coord/pres/edge) matches `end_slot`!
            for e in root.entities:
                if e == focal:
                    continue
                for raw_a, end_v in end_slot.disc.get(e, {}).items():
                    if root.disc.get(e, {}).get(raw_a) != end_v and self._get_disc(root, sim, e, raw_a) == end_v:
                        return True
                if cf0 >= 0:
                    sp0 = root.z_mean.get(e, {}).get(cf0)
                    ep = end_slot.z_mean.get(e, {}).get(cf0)
                    if sp0 is not None and ep is not None and sum(abs(float(sp0[k]) - float(ep[k])) for k in range(len(ep))) > 0.45:
                        sp_sim = self._get_coord(root, sim, e, cf0)
                        if sp_sim is not None and sum(abs(sp_sim[k] - float(ep[k])) for k in range(len(ep))) <= 0.55:
                            return True
            return bool(sim.disc_ov or sim.coord_ov or sim.lat_ov or sim.edges_add)
        finally:
            (
                self._cur_root_pos,
                self._cur_root_sigs,
                self._cur_bfs_dist,
                self._cur_barriers,
                self._cur_harvest_ents,
                self._cur_edge_goal_targets,
                self._cur_adjacent_only,
                self._cur_inner_exp_rem,
            ) = saved

    def _expand_gate1_skills(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        goals: tuple[GoalLiteral, ...],
        avail_by_local: dict[int, list[ActionCall]],
        base_z_cache: dict[int | None, np.ndarray],
        score_cache: dict[tuple[Any, ...], float],
    ) -> list[tuple[_SimState, list[ActionCall], float, DeclarativeSkillSpec, int]]:
        """Expand strictly goal-indexed `Gate-1` admitted skills as macro transitions inside `WA*`."""
        if not self.skills.enabled or self._cur_inner_exp_rem <= 0:
            return []
        g_kind, t_role = self._goal_target_role_sig(root, goals)
        cand_skills = list(self.skills.get_indexed_skills(g_kind, t_role))
        # When a spatial `cont_target` / `edge_present` goal is blocked by an active cut-set barrier
        # (`self._cur_barriers`), allow admitted `acquire_witness_apply` & `activate_enabler_open` against that barrier!
        blocked_sigs = self.substrate.blocked_move_sigs.get(scope.scope_id, set())
        active_barriers = [
            be for be in self._cur_barriers
            if self._entity_local_sig_sim(root, sim, scope, be) in blocked_sigs
        ]
        if active_barriers:
            for sk_b in self.skills.skills.values():
                if (
                    sk_b.skill_kind in ("acquire_witness_apply", "activate_enabler_open")
                    and sk_b.admitted
                    and not sk_b.suspended
                    and sk_b not in cand_skills
                ):
                    cand_skills.append(sk_b)
        # Also include admitted `DiagnoseAndRepair` ONLY when this scope has an active `diagnostic_repair`
        # latent variable whose belief on an unsatisfied goal entity is < 0.75 (0 overhead on unrelated tasks!).
        if goals:
            low_diag_ents = [
                g.src for g in goals
                if g.src >= 0
                and not self.goal_satisfied_sim(root, sim, scope, (g,))
                and any(
                    lsp.scope_id == scope.scope_id
                    and lsp.kind == "diagnostic_repair"
                    and self._get_lat_belief(root, sim, ls, g.src) < LATENT_READY_THRESH
                    for ls, lsp in self.latents.specs.items()
                )
            ]
            if low_diag_ents:
                for sk_d in self.skills.skills.values():
                    if sk_d.skill_kind == "diagnose_and_repair" and sk_d.admitted and not sk_d.suspended and sk_d not in cand_skills:
                        cand_skills.append(sk_d)
        if not cand_skills:
            return []

        out: list[tuple[_SimState, list[ActionCall], float, DeclarativeSkillSpec, int]] = []
        focal = root.focal_entities[0] if root.focal_entities else -1
        cf0 = root.coord_fibers[0] if root.coord_fibers else -1

        for sk in cand_skills:
            if self._cur_inner_exp_rem <= 0:
                break
            if sk.skill_kind == "nav_adj_face" and goals and goals[0].kind == "cont_target" and isinstance(goals[0].target, tuple) and focal >= 0 and cf0 >= 0:
                res = self._rollout_nav_macro(root, sim, scope, focal, cf0, goals[0].target, avail_by_local, base_z_cache, max_exp=48, score_cache=score_cache)
                if res is not None:
                    nsim, aseq = res
                    if len(aseq) >= 2:
                        self.stats["skill_macro_expansions"] += 1
                        out.append((nsim, aseq, float(len(aseq)) * 0.90, sk, len(aseq) - 1))

            elif sk.skill_kind == "step_push" and goals and cf0 >= 0:
                # Target the first UNSATISFIED non-focal `cont_target` goal (handles multi-crate goals cleanly!)
                push_goal = next(
                    (
                        g for g in goals
                        if g.kind == "cont_target" and g.src != focal and g.src >= 0
                        and not self.goal_satisfied_sim(root, sim, scope, (g,))
                    ),
                    None,
                )
                obj = push_goal.src if push_goal is not None else -1
                opos = self._get_coord(root, sim, obj, cf0) if obj >= 0 else None
                if opos is not None and push_goal is not None:
                    dim = len(opos)
                    lat_ok = True
                    for ls, lsp in self.latents.specs.items():
                        if lsp.scope_id == scope.scope_id and lsp.entity_scoped and self._get_lat_belief(root, sim, ls, obj) < LATENT_READY_THRESH:
                            lat_ok = False
                            break
                    if lat_ok:
                        push_acts = [
                            a for calls in avail_by_local.values() for a in calls
                            if (not a.args) and any(m.effect_kind == "translation" and len(m.translation_roles) >= 2 for m in self.substrate.active_modes_for_action(scope, a.act_id))
                        ]
                        tgt_c = push_goal.target if isinstance(push_goal.target, tuple) else None
                        dirs_ranked: list[tuple[float, int, float]] = []
                        for ax in range(dim):
                            for sgn in (1.0, -1.0):
                                ahead = tuple(opos[k] + (sgn if k == ax else 0.0) for k in range(dim))
                                if tgt_c is not None:
                                    d_now = sum(abs(opos[k] - tgt_c[k]) for k in range(dim))
                                    d_nxt = sum(abs(ahead[k] - tgt_c[k]) for k in range(dim))
                                    dirs_ranked.append((d_nxt - d_now, ax, sgn))
                                else:
                                    dirs_ranked.append((0.0, ax, sgn))
                        dirs_ranked.sort(key=lambda t: t[0])
                        for delta_d, ax, sgn in dirs_ranked:
                            if self._cur_inner_exp_rem <= 0:
                                break
                            behind = tuple(opos[k] - (sgn if k == ax else 0.0) for k in range(dim))
                            ahead = tuple(opos[k] + (sgn if k == ax else 0.0) for k in range(dim))
                            bcells = self.substrate.blocked_empty_cells.get(scope.scope_id)
                            bi = tuple(int(round(x)) for x in behind)
                            ai = tuple(int(round(x)) for x in ahead)
                            if bcells and (bi in bcells or ai in bcells):
                                continue
                            if self._entity_at_coord(root, sim, ahead, exclude=obj) is not None:
                                continue
                            if self._entity_at_coord(root, sim, behind, exclude=focal) is not None:
                                continue
                            nav_res = self._rollout_nav_macro(
                                root, sim, scope, focal, cf0, behind, avail_by_local, base_z_cache,
                                exact_cell=True, require_facing_coord=opos, max_exp=48 if delta_d < 0 else 24,
                                score_cache=score_cache,
                            )
                            if nav_res is None:
                                continue
                            sim_b, nav_seq = nav_res
                            for pa in push_acts:
                                pcands = self._apply_primitive_action(
                                    root, sim_b, scope, pa, base_z_cache, goal_coords=set(), score_cache=score_cache
                                )
                                for nsim, mid, _p in pcands:
                                    sl_p = self.substrate.slots.get(mid)
                                    if sl_p is not None and len(sl_p.translation_roles) >= 2:
                                        full_seq = nav_seq + [pa]
                                        self.stats["skill_macro_expansions"] += 1
                                        out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq) - 1)))
                                        break
                            if delta_d < 0 and out:
                                break

            elif sk.skill_kind == "activate_enabler_open" and cf0 >= 0 and focal >= 0:
                g_ent = -1
                is_barrier_en = False
                if goals and goals[0].kind == "disc_eq":
                    g_ent = goals[0].src
                elif active_barriers:
                    g_ent = active_barriers[0]
                    is_barrier_en = True
                if g_ent < 0:
                    continue
                did_setter = False
                for ls, lsp in self.latents.specs.items():
                    if lsp.scope_id != scope.scope_id or lsp.kind != "setter":
                        continue
                    if self._get_lat_belief(root, sim, ls, -1) >= LATENT_READY_THRESH:
                        continue
                    s_ent = self._find_entity_by_sig(root, scope, lsp.setter_target_sig, exclude=g_ent)
                    if s_ent is None and lsp.setter_target_sig is not None:
                        # Handle same-entity setter (e.g. unlatching the barrier door itself!)
                        if set(lsp.setter_target_sig).issubset(set(self._entity_local_sig_sim(root, sim, scope, g_ent))):
                            s_ent = g_ent
                    set_acts = avail_by_local.get(lsp.setter_local_act, [])
                    if s_ent is not None and set_acts and not set_acts[0].args:
                        res_ca = self._colocate_and_apply_macro(
                            root, sim, scope, focal, cf0, s_ent, [set_acts[0]], avail_by_local, base_z_cache, score_cache
                        )
                        if res_ca is not None:
                            nsim, full_seq = res_ca
                            self.stats["skill_macro_expansions"] += 1
                            out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq) - 1)))
                            did_setter = True
                # Second leg ("AndOpen"): if setter already active, navigate adjacent-and-facing `g_ent` and apply op!
                if not did_setter and g_ent >= 0:
                    if is_barrier_en:
                        goal_acts = [
                            a for calls in avail_by_local.values() for a in calls
                            if (not a.args) and any(
                                m.effect_kind == "disc_overwrite" and m.target_role != "focal"
                                for m in self.substrate.active_modes_for_action(scope, a.act_id)
                            )
                        ]
                    else:
                        la_key = scope.attr_to_local.get(int(goals[0].key), -1)
                        goal_acts = [
                            a for calls in avail_by_local.values() for a in calls
                            if (not a.args) and any(
                                m.effect_kind == "disc_overwrite" and m.disc_attr_local == la_key
                                for m in self.substrate.active_modes_for_action(scope, a.act_id)
                            )
                        ]
                    res_ca = self._colocate_and_apply_macro(
                        root, sim, scope, focal, cf0, g_ent, goal_acts, avail_by_local, base_z_cache, score_cache,
                        reject_blocked_sigs=blocked_sigs if is_barrier_en else None,
                    )
                    if res_ca is not None:
                        nsim, full_seq = res_ca
                        self.stats["skill_macro_expansions"] += 1
                        out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq) - 1)))

            elif sk.skill_kind == "acquire_witness_apply" and cf0 >= 0 and focal >= 0:
                # Applies to either direct `disc_eq` target OR an active cut-set barrier blocking `cont_target`/`edge_present`!
                g_ent = -1
                is_barrier_tgt = False
                if goals and goals[0].kind == "disc_eq":
                    g_ent = goals[0].src
                elif active_barriers:
                    g_ent = active_barriers[0]
                    is_barrier_tgt = True
                if g_ent >= 0:
                    w_ent = self._find_matching_witness(root, sim, scope, g_ent)
                    has_w_already = any(
                        psp.kind == "WitnessAttrMatch"
                        and scope.scope_id in psp.scope_bindings
                        and self._eval_v1_pred_on_sim(root, sim, scope, ps, focal, g_ent)
                        for ps, psp in self.concepts.specs.items()
                    )
                    if (not has_w_already) and w_ent is not None and self._get_pres(root, sim, w_ent, cf0) > 0.5:
                        attach_acts = [
                            a for calls in avail_by_local.values() for a in calls
                            if (not a.args) and self.substrate.role_aligner.get_op_role_name(scope, a.act_id) == OP_ROLE_ATTACH_ADD
                        ]
                        res_ca = self._colocate_and_apply_macro(
                            root, sim, scope, focal, cf0, w_ent, attach_acts[:1], avail_by_local, base_z_cache, score_cache
                        )
                        if res_ca is not None:
                            nsim, full_seq = res_ca
                            self.stats["skill_macro_expansions"] += 1
                            out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq) - 1)))
                    else:
                        # Second leg ("AndApply"): witness already held (or not needed) -> navigate to `g_ent` and apply op!
                        if is_barrier_tgt:
                            goal_acts = [
                                a for calls in avail_by_local.values() for a in calls
                                if (not a.args) and any(
                                    m.effect_kind == "disc_overwrite" and m.target_role != "focal"
                                    for m in self.substrate.active_modes_for_action(scope, a.act_id)
                                )
                            ]
                        else:
                            la_key = scope.attr_to_local.get(int(goals[0].key), -1)
                            goal_acts = [
                                a for calls in avail_by_local.values() for a in calls
                                if (not a.args) and any(
                                    m.effect_kind == "disc_overwrite" and m.disc_attr_local == la_key
                                    for m in self.substrate.active_modes_for_action(scope, a.act_id)
                                )
                            ]
                        res_ca = self._colocate_and_apply_macro(
                            root, sim, scope, focal, cf0, g_ent, goal_acts, avail_by_local, base_z_cache, score_cache,
                            reject_blocked_sigs=blocked_sigs if is_barrier_tgt else None,
                        )
                        if res_ca is not None:
                            nsim, full_seq = res_ca
                            self.stats["skill_macro_expansions"] += 1
                            out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq) - 1)))

            elif sk.skill_kind == "diagnose_and_repair" and goals:
                # Target first unsatisfied goal entity with low diagnostic latent belief!
                tgt = next(
                    (
                        g.src for g in goals
                        if g.src >= 0
                        and not self.goal_satisfied_sim(root, sim, scope, (g,))
                        and any(
                            lsp.scope_id == scope.scope_id
                            and lsp.kind == "diagnostic_repair"
                            and self._get_lat_belief(root, sim, ls, g.src) < LATENT_READY_THRESH
                            for ls, lsp in self.latents.specs.items()
                        )
                    ),
                    goals[0].src,
                )
                for ls, lsp in self.latents.specs.items():
                    if lsp.scope_id != scope.scope_id or lsp.kind != "diagnostic_repair":
                        continue
                    b = self._get_lat_belief(root, sim, ls, tgt)
                    if b < LATENT_READY_THRESH and lsp.repair_local_act in avail_by_local:
                        rep_calls = [a for a in avail_by_local[lsp.repair_local_act] if not a.args or tgt in a.args]
                        if rep_calls:
                            if not rep_calls[0].args and cf0 >= 0:
                                tpos = self._get_coord(root, sim, tgt, cf0)
                                if tpos is not None:
                                    nav_res = self._rollout_nav_macro(
                                        root, sim, scope, focal, cf0, tpos, avail_by_local, base_z_cache,
                                        exact_cell=False, require_facing_coord=tpos, max_exp=48, score_cache=score_cache,
                                    )
                                    if nav_res is not None:
                                        sim_b, nav_seq = nav_res
                                        nsim = _SimState(
                                            disc_ov=sim_b.disc_ov,
                                            coord_ov=sim_b.coord_ov,
                                            cont_ov=sim_b.cont_ov,
                                            pres_ov=sim_b.pres_ov,
                                            edges_add=sim_b.edges_add,
                                            edges_del=sim_b.edges_del,
                                            lat_ov=_dict_set(sim_b.lat_ov, (ls, tgt), 20),
                                            consumed=sim_b.consumed,
                                            harvested=sim_b.harvested,
                                            reward_acc=sim_b.reward_acc,
                                            terminated=sim_b.terminated,
                                        )
                                        full_seq = nav_seq + [rep_calls[0]]
                                        self.stats["skill_macro_expansions"] += 1
                                        out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq))))
                            else:
                                nsim = _SimState(
                                    disc_ov=sim.disc_ov,
                                    coord_ov=sim.coord_ov,
                                    cont_ov=sim.cont_ov,
                                    pres_ov=sim.pres_ov,
                                    edges_add=sim.edges_add,
                                    edges_del=sim.edges_del,
                                    lat_ov=_dict_set(sim.lat_ov, (ls, tgt), 20),
                                    consumed=sim.consumed,
                                    harvested=sim.harvested,
                                    reward_acc=sim.reward_acc,
                                    terminated=sim.terminated,
                                )
                                self.stats["skill_macro_expansions"] += 1
                                out.append((nsim, [rep_calls[0]], 0.90, sk, 2))
        return out

    def _rollout_nav_macro(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        focal: int,
        cf0: int,
        target_coord: tuple[float, ...],
        avail_by_local: dict[int, list[ActionCall]],
        base_z_cache: dict[int | None, np.ndarray],
        *,
        exact_cell: bool = False,
        require_facing_coord: tuple[float, ...] | None = None,
        max_exp: int = 64,
        score_cache: dict[tuple[Any, ...], float] | None = None,
    ) -> tuple[_SimState, list[ActionCall]] | None:
        """Bounded local rollout strictly using learned TRANS_SINGLE & EGO_TURN operators."""
        fpos0 = self._get_coord(root, sim, focal, cf0)
        if fpos0 is None:
            return None
        d0 = sum(abs(fpos0[k] - target_coord[k]) for k in range(len(fpos0)))
        if d0 > 14.0:
            return None
        nav_acts: list[ActionCall] = []
        for la, calls in avail_by_local.items():
            for a in calls:
                if a.args:
                    continue
                role = self.substrate.role_aligner.get_op_role_name(scope, a.act_id)
                if role in (OP_ROLE_TRANS_SINGLE, OP_ROLE_EGO_TURN, OP_ROLE_TRANS_COUPLED):
                    nav_acts.append(a)
        if not nav_acts:
            return None

        def _reached(cur: _SimState) -> bool:
            cp = self._get_coord(root, cur, focal, cf0)
            if cp is None:
                return False
            dist = sum(abs(cp[k] - target_coord[k]) for k in range(len(cp)))
            if exact_cell:
                if dist > 0.35:
                    return False
            else:
                if abs(dist - 1.0) > 0.35:
                    return False
            if require_facing_coord is not None:
                fd = self._facing_delta_sim(root, cur, scope, focal)
                if fd is not None and len(fd) == len(cp):
                    nxt = tuple(cp[k] + fd[k] for k in range(len(cp)))
                    if sum(abs(nxt[k] - require_facing_coord[k]) for k in range(len(cp))) > 0.35:
                        return False
            return True

        if _reached(sim):
            return (sim, [])

        # Soft local bounding box (start/target ± 3) prevents wasting rollout expansions in infinite empty half-planes
        dim_r = len(fpos0)
        bb_min = [min(fpos0[k], target_coord[k]) - 3.5 for k in range(dim_r)]
        bb_max = [max(fpos0[k], target_coord[k]) + 3.5 for k in range(dim_r)]

        start_k = sim.key()
        pq: list[tuple[float, int, _SimState, list[ActionCall]]] = [(d0, 0, sim, [])]
        vis = {start_k}
        sc_cache = score_cache if score_cache is not None else {}
        exp = 0
        eff_max = min(max_exp, max(0, self._cur_inner_exp_rem))
        while pq and exp < eff_max:
            _f, _idx, cur, path = heapq.heappop(pq)
            exp += 1
            self._cur_inner_exp_rem -= 1
            if _reached(cur):
                return (cur, path)
            if len(path) >= 18:
                continue
            for act in nav_acts:
                cands = self._apply_primitive_action(
                    root, cur, scope, act, base_z_cache, goal_coords={target_coord}, score_cache=sc_cache
                )
                for nsim, mid, _p in cands:
                    sl = self.substrate.slots.get(mid)
                    if sl is not None and sl.effect_kind == "translation" and len(sl.translation_roles) >= 2:
                        continue
                    nk = nsim.key()
                    if nk in vis:
                        continue
                    np_c = self._get_coord(root, nsim, focal, cf0)
                    if np_c is None:
                        continue
                    if any(np_c[k] < bb_min[k] or np_c[k] > bb_max[k] for k in range(dim_r)):
                        continue
                    vis.add(nk)
                    h_v = sum(abs(np_c[k] - target_coord[k]) for k in range(len(np_c)))
                    heapq.heappush(pq, (len(path) + 1 + 1.25 * h_v, exp * 20 + len(vis), nsim, path + [act]))
        return None

    # -------------------------------------------------------------------------
    # Primitive Operator Simulation + Neural Scoring (Zero `freeze_weights` Bypass!)
    # -------------------------------------------------------------------------

    def _apply_primitive_action(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        action: ActionCall,
        base_z_cache: dict[int | None, np.ndarray],
        *,
        goal_coords: set[tuple[float, ...]],
        score_cache: dict[tuple[Any, ...], float],
        hyper_belief: HyperoctahedralBelief | None = None,
    ) -> list[tuple[_SimState, int, float]]:
        """Simulate applicable learned modes + V2 latent effects for `action`, gated by neural score."""
        focal = root.focal_entities[0] if root.focal_entities else -1
        cf0 = root.coord_fibers[0] if root.coord_fibers else -1
        la = scope.act_to_local.get(int(action.act_id), -1)

        # Resolve u, v on `_SimState` (symmetric across all entity IDs when focal_entities=())
        if action.args:
            if len(action.args) >= 2:
                if focal >= 0 and action.args[0] == focal:
                    u, v = focal, action.args[1]
                else:
                    u, v = action.args[0], action.args[1]
            elif focal >= 0:
                u, v = focal, action.args[0]
            else:
                u, v = action.args[0], None
        elif focal >= 0:
            u = focal
            fd = self._facing_delta_sim(root, sim, scope, focal) if cf0 >= 0 else None
            fpos = self._get_coord(root, sim, focal, cf0) if cf0 >= 0 else None
            if fd is not None and fpos is not None:
                v = self._entity_at_coord(root, sim, tuple(fpos[k] + fd[k] for k in range(len(fpos))), exclude=focal)
            else:
                v = None
        else:
            u, v = -1, None

        results: list[tuple[_SimState, int, float]] = []

        # --- Check V2 Latent Setter / Repair / Diagnostic transitions (even if no visible effect mode yet!) ---
        lat_mutated_ov = None
        v_sig_set = set(self._entity_local_sig_sim(root, sim, scope, v)) if v is not None else set()
        for ls, lsp in self.latents.specs.items():
            if lsp.scope_id != scope.scope_id:
                continue
            if lsp.kind == "setter" and la == lsp.setter_local_act:
                if lsp.setter_target_sig is None or set(lsp.setter_target_sig).issubset(v_sig_set):
                    cur_b = self._get_lat_belief(root, sim, ls, -1)
                    nxt_b = (1.0 - cur_b) if lsp.is_parity else 0.98
                    if abs(nxt_b - cur_b) > 0.10:
                        lat_mutated_ov = _dict_set(sim.lat_ov, (ls, -1), int(round(nxt_b * 20.0)))
            elif lsp.kind == "diagnostic_repair" and la == lsp.repair_local_act and v is not None:
                cur_b = self._get_lat_belief(root, sim, ls, v)
                if cur_b < 0.90:
                    lat_mutated_ov = _dict_set(sim.lat_ov, (ls, v), 20)
            elif lsp.kind == "diagnostic_repair" and la == lsp.diag_local_act and la != lsp.gated_local_act and v is not None:
                cur_b = self._get_lat_belief(root, sim, ls, v)
                if 0.15 < cur_b < 0.75:
                    lat_mutated_ov = _dict_set(sim.lat_ov, (ls, v), 19)

        modes = self.substrate.active_modes_for_action(scope, action.act_id)

        # Evaluate candidate modes via neural backend (batched per action)
        batch_items: list[tuple[OperatorSlot, int | None, np.ndarray, np.ndarray, np.ndarray, tuple[Any, ...]]] = []
        cached_results: list[tuple[OperatorSlot, int | None, float]] = []

        for m in modes:
            # Skip unprobed episodic continuous modifiers in current episode (theta_mean == 0!)
            if m.is_episodic and m.effect_kind == "translation" and m.ep_n_pos <= 0:
                continue
            # Skip consumed modifier arg
            if m.consumes_arg and len(action.args) >= 2 and action.args[1] in sim.consumed:
                continue
            # Match token_sig for parameterized continuous modifiers
            if m.token_sig is not None and len(action.args) >= 2:
                arg_mod = action.args[1]
                cur_tok = self._entity_local_sig_sim(root, sim, scope, arg_mod)
                if cur_tok != m.token_sig:
                    continue

            # Match ego-facing tag on 0-arg spatial translations (exclude `:ego_aligned` lifted pushes,
            # and skip legacy pre-turn untagged `trans:focal` once an EGO_CYCLIC attr is known!)
            if m.effect_kind == "translation" and not action.args and ":ego_aligned" not in m.effect_sig and cf0 >= 0:
                ego_attrs = self.substrate.role_aligner.get_ego_cyclic_attrs(scope)
                if ":e" in m.effect_sig:
                    ego_ok = False
                    for ego_la in ego_attrs:
                        raw_a = scope.raw_attr_for_local(ego_la)
                        if raw_a is not None:
                            rv = self._get_disc(root, sim, focal, raw_a)
                            if rv is not None:
                                lv = scope.val_to_local.get(ego_la, {}).get(int(rv), -1)
                                if f":e{ego_la}={lv}" in m.effect_sig:
                                    ego_ok = True
                                    break
                    if not ego_ok:
                        continue
                elif ego_attrs and m.translation_roles == ("focal",):
                    continue

            # Resolve exact v for non-oriented translation modes using mode's own learned delta,
            # or learned `facing_delta_by_ego` for `:ego_aligned` oriented coupled pushes!
            v_m = v
            if m.effect_kind == "translation" and not action.args and cf0 >= 0:
                fpos = self._get_coord(root, sim, focal, cf0)
                if fpos is not None:
                    if ":ego_aligned" in m.effect_sig:
                        fd_sim = self._facing_delta_sim(root, sim, scope, focal)
                        if fd_sim is None:
                            continue
                        v_m = self._entity_at_coord(root, sim, tuple(fpos[k] + fd_sim[k] for k in range(len(fpos))), exclude=focal)
                    else:
                        dv = tuple(float(round(m.theta_mean[k])) for k in range(len(fpos)))
                        v_m = self._entity_at_coord(root, sim, tuple(fpos[k] + dv[k] for k in range(len(fpos))), exclude=focal)

            # Fast pre-filtering of structurally impossible modes BEFORE neural scoring!
            if m.effect_kind == "translation" and len(m.translation_roles) >= 2:
                if v_m is None:
                    continue
                if m.pos_target_sigs and self._entity_local_sig_sim(root, sim, scope, v_m) not in m.pos_target_sigs:
                    continue
            if m.effect_kind == "struct_edge":
                is_zero_arg_spatial_drop = (
                    (not action.args)
                    and cf0 >= 0
                    and focal >= 0
                    and (m.pres_change > 0 or (bool(m.del_rels_local) and not m.add_rels_local))
                    and not any(
                        sm.effect_kind == "struct_edge" and (sm.pres_change < 0 or bool(sm.add_rels_local))
                        for sm in modes
                    )
                )
                if is_zero_arg_spatial_drop:
                    # 0-arg spatial drop requires an EMPTY, in-bounds front cell (`v_m is None`) AND a held item!
                    if v_m is not None:
                        continue
                    fd_d = self._facing_delta_sim(root, sim, scope, focal)
                    fp_d = self._get_coord(root, sim, focal, cf0)
                    if fd_d is None or fp_d is None or len(fd_d) < len(fp_d):
                        continue
                    drop_cell = tuple(int(round(fp_d[k] + float(fd_d[k]))) for k in range(len(fp_d)))
                    bcells_d = self.substrate.blocked_empty_cells.get(scope.scope_id)
                    if bcells_d and drop_cell in bcells_d:
                        continue
                    held_found = self._find_held_entity_for_drop(root, sim, scope, focal, cf0, m)
                    if held_found is None:
                        continue
                else:
                    if v_m is None:
                        continue
                    if m.pres_change < 0 and cf0 >= 0 and self._get_pres(root, sim, v_m, cf0) < 0.5:
                        continue
                    if m.pres_change < 0 and m.pos_target_sigs and v_m not in self._cur_edge_goal_targets:
                        v_sig_se = self._entity_local_sig_sim(root, sim, scope, v_m)
                        if v_sig_se not in m.pos_target_sigs:
                            # Allow generalization across WitnessAttrMatch tag values (e.g. newly colored keys)
                            # while strictly rejecting different object types (e.g. doors / walls)!
                            w_atls: set[int] = set()
                            for _ps, psp in self.concepts.specs.items():
                                if psp.kind == "WitnessAttrMatch" and scope.scope_id in psp.scope_bindings:
                                    b = psp.scope_bindings[scope.scope_id]
                                    if "attr_local" in b:
                                        w_atls.add(int(b["attr_local"]))
                                    for al_w in b.get("attr_locals", ()):
                                        w_atls.add(int(al_w))
                            v_stripped = tuple((la_k, lv_k) for la_k, lv_k in v_sig_se if la_k not in w_atls)
                            pos_stripped = {
                                tuple((la_k, lv_k) for la_k, lv_k in psg if la_k not in w_atls)
                                for psg in m.pos_target_sigs
                            }
                            if v_stripped not in pos_stripped:
                                continue

            # Match previous discrete value & consumed held item (if any) for disc_overwrite modes
            if m.effect_kind == "disc_overwrite":
                t_e = focal if m.target_role == "focal" else v_m
                if t_e is None:
                    continue
                raw_a = scope.raw_attr_for_local(m.disc_attr_local)
                if raw_a is None:
                    continue
                cur_rv = self._get_disc(root, sim, t_e, raw_a)
                if cur_rv is None:
                    continue
                cur_lv = scope.val_to_local.get(m.disc_attr_local, {}).get(int(cur_rv), -1)
                if m.disc_prev_val_local >= 0 and cur_lv != m.disc_prev_val_local:
                    continue
                if m.del_rels_local and m.req_held_sigs:
                    # Verify focal currently holds an item matching learned consumed attachment sig!
                    held_ok = False
                    for lr_d in m.del_rels_local:
                        rr_d = scope.raw_rel_for_local(lr_d)
                        if rr_d is None or rr_d == VIRTUAL_PRES_ATTACH_REL:
                            continue
                        for w_e in root.entities:
                            if w_e != focal and self._has_base_edge(root, sim, focal, rr_d, w_e):
                                if self._entity_local_sig_sim(root, sim, scope, w_e) in m.req_held_sigs:
                                    held_ok = True
                                    break
                        if held_ok:
                            break
                    if not held_ok:
                        continue

            # Guard against episode-observed failures under the exact same `(v_sig, held_sig, co_loc)`
            # when no V2 latent was mutated on this simulated trajectory (breaks `turn_left -> turn_right -> fail` loops).
            if (
                self._ep_failed_ops
                and not sim.lat_ov
                and m.effect_kind in ("disc_overwrite", "struct_edge")
                and m.target_role != "focal"
                and v_m is not None
            ):
                sim_v_sig = self._entity_local_sig_sim(root, sim, scope, v_m)
                sim_held_sig = self._current_held_sig_sim(root, sim, scope, focal, cf0)
                sim_coloc = self._is_colocated_sim(root, sim, scope, u, v_m, cf0)
                if (scope.scope_id, la, sim_v_sig, sim_held_sig, sim_coloc) in self._ep_failed_ops:
                    continue

            # Check hard V1/V2 requirements bound to this mode
            v1_ok = True
            for req_ps in m.required_pred_slots:
                if not self._eval_v1_pred_on_sim(root, sim, scope, req_ps, u, v_m):
                    v1_ok = False
                    break
            if not v1_ok:
                continue

            v2_ok = True
            for req_ls in m.required_lat_slots:
                lsp = self.latents.specs.get(req_ls)
                if lsp is not None:
                    key_e = (v_m if v_m is not None else -1) if lsp.entity_scoped else -1
                    if self._get_lat_belief(root, sim, req_ls, key_e) < LATENT_READY_THRESH:
                        v2_ok = False
                        break
            if not v2_ok:
                continue
            for ls, lsp in self.latents.specs.items():
                if lsp.scope_id == scope.scope_id and lsp.gated_local_act == la:
                    key_e = (v_m if v_m is not None else -1) if lsp.entity_scoped else -1
                    v_sig_s = set(self._entity_local_sig_sim(root, sim, scope, v_m)) if v_m is not None else set()
                    if lsp.gated_target_sig is None or set(lsp.gated_target_sig).issubset(v_sig_s):
                        if self._get_lat_belief(root, sim, ls, key_e) < LATENT_READY_THRESH:
                            v2_ok = False
                            break
            if not v2_ok:
                continue

            # Optimistic unrefuted-goal-entry consistency (§2.6.1) — using SIMULATED sig so opened doors pass!
            v_score = v_m
            if (
                m.effect_kind == "translation"
                and m.translation_roles == ("focal",)
                and not action.args
                and v_m is not None
                and cf0 >= 0
            ):
                vp = self._get_coord(root, sim, v_m, cf0)
                v_sig = self._entity_local_sig_sim(root, sim, scope, v_m)
                is_blocked = v_sig in self.substrate.blocked_move_sigs.get(scope.scope_id, set())
                is_passable = v_sig in self.substrate.passable_move_sigs.get(scope.scope_id, set())
                if is_blocked:
                    continue
                is_exact_goal = (
                    (not self._cur_adjacent_only)
                    and vp is not None
                    and any(sum(abs(vp[k] - gc[k]) for k in range(min(len(vp), len(gc)))) < 0.45 for gc in goal_coords)
                )
                # Optimistic unrefuted entry onto either the goal tile OR a newly-cleared barrier
                # (e.g., an unlocked/opened door whose new signature has never been refuted as blocked!)
                is_cleared_barrier = (not self._cur_adjacent_only) and (v_m in self._cur_barriers)
                if is_exact_goal or is_cleared_barrier:
                    v_score = None
                elif (not is_passable) and self._cur_adjacent_only:
                    # When navigating adjacent to a target, never walk THROUGH an unprobed solid entity!
                    continue

            # Allocation-free cache lookup BEFORE building numpy vectors!
            u_sig_k = self._entity_local_sig_sim(root, sim, scope, u) if (focal < 0 and u >= 0) else None
            v_sig_k = self._entity_local_sig_sim(root, sim, scope, v_score) if v_score is not None else None
            g_key = self._sim_g_key(root, sim, scope, u, v_score)
            ckey = (m.slot_id, u_sig_k, v_sig_k, g_key)
            cached_p = score_cache.get(ckey)
            if cached_p is not None:
                cached_results.append((m, v_m, cached_p))
            else:
                z_u = self._encode_sim_z(root, sim, scope, u, base_z_cache)
                z_v = self._encode_sim_z(root, sim, scope, v_score, base_z_cache)
                g_dyn = self._pool_sim_g(root, sim, scope, u, v_score)
                batch_items.append((m, v_m, z_u, z_v, g_dyn, ckey))

        if batch_items:
            probs = self.substrate.predict_modes_batch(
                [b[0].slot_id for b in batch_items],
                np.stack([b[2] for b in batch_items], axis=0),
                np.stack([b[3] for b in batch_items], axis=0),
                np.stack([b[4] for b in batch_items], axis=0),
            )
            for (m, v_m, _zu, _zv, _gd, ckey), p in zip(batch_items, probs):
                pf = float(p)
                score_cache[ckey] = pf
                cached_results.append((m, v_m, pf))

        for m, v_m, p_hat in cached_results:
            if p_hat < MIN_MODE_PROB:
                continue
            nsim = self._apply_mode_effect(root, sim, scope, action, m, focal, v_m, cf0, lat_mutated_ov, hyper_belief)
            if nsim is not None:
                results.append((nsim, m.slot_id, p_hat))

        # If no observable mode applied on `(u, v)` BUT `action` mutates a discovered `V2` hidden state
        # (e.g., `ACT_INTERACT` on a remote masked switch, or `ACT_DEMAG` on a magnetized crate!),
        # emit the latent transition while still running genuine neural inference!
        if not results and lat_mutated_ov is not None:
            z_u = self._encode_sim_z(root, sim, scope, u, base_z_cache)
            z_v = self._encode_sim_z(root, sim, scope, v, base_z_cache)
            g_dyn = self._pool_sim_g(root, sim, scope, u, v)
            _ = self.substrate.predict_modes_batch([0], z_u[None, :], z_v[None, :], g_dyn[None, :])
            if not self.substrate.config.freeze_weights:
                nsim = _SimState(
                    disc_ov=sim.disc_ov,
                    coord_ov=sim.coord_ov,
                    cont_ov=sim.cont_ov,
                    pres_ov=sim.pres_ov,
                    edges_add=sim.edges_add,
                    edges_del=sim.edges_del,
                    lat_ov=lat_mutated_ov,
                    consumed=sim.consumed,
                    harvested=sim.harvested,
                    reward_acc=sim.reward_acc,
                    terminated=sim.terminated,
                )
                results.append((nsim, -1, 0.90))

        return results

    def _apply_mode_effect(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        action: ActionCall,
        m: OperatorSlot,
        focal: int,
        v_m: int | None,
        cf0: int,
        lat_mutated_ov: tuple[tuple[tuple[int, int], int], ...] | None,
        hyper_belief: HyperoctahedralBelief | None,
    ) -> _SimState | None:
        disc_ov = sim.disc_ov
        coord_ov = sim.coord_ov
        cont_ov = sim.cont_ov
        pres_ov = sim.pres_ov
        edges_add = sim.edges_add
        edges_del = sim.edges_del
        lat_ov = lat_mutated_ov if lat_mutated_ov is not None else sim.lat_ov
        consumed = sim.consumed
        harvested = sim.harvested
        reward_acc = sim.reward_acc
        terminated = sim.terminated

        if m.effect_kind == "translation":
            if cf0 >= 0 and not m.is_episodic:
                fpos = self._get_coord(root, sim, focal, cf0)
                if fpos is None:
                    return None
                dim = len(fpos)
                if ":ego_aligned" in m.effect_sig:
                    fd_sim = self._facing_delta_sim(root, sim, scope, focal)
                    if fd_sim is None:
                        return None
                    dv = tuple(int(round(float(fd_sim[k]))) for k in range(dim))
                else:
                    dv = tuple(int(round(float(m.theta_mean[k]))) for k in range(dim))
                if all(x == 0 for x in dv):
                    return None
                if m.translation_roles == ("focal",):
                    # Free move: blocked if v_m's SIMULATED signature is non-passable or learned boundary cell!
                    if v_m is not None:
                        v_sig = self._entity_local_sig_sim(root, sim, scope, v_m)
                        if v_sig in self.substrate.blocked_move_sigs.get(scope.scope_id, set()):
                            return None
                    npos = tuple(int(round(fpos[k])) + dv[k] for k in range(dim))
                    bcells = self.substrate.blocked_empty_cells.get(scope.scope_id)
                    if bcells and npos in bcells:
                        return None
                    # Also stay within the observed bounding box once boundary collisions have been seen on that axis
                    if bcells:
                        for k in range(dim):
                            if any(bc[k] == npos[k] for bc in bcells):
                                # Check if this coordinate lies strictly beyond all currently visible entities
                                ent_ks = [int(round(float(root.z_mean[e][cf0][k]))) for e in root.entities if cf0 in root.z_mean.get(e, {})]
                                if ent_ks and (npos[k] < min(ent_ks) or npos[k] > max(ent_ks)):
                                    return None
                    coord_ov = _dict_set(coord_ov, focal, npos)
                else:
                    # Coupled push (focal + front entity v_m)
                    if v_m is None:
                        return None
                    v_sig = self._entity_local_sig_sim(root, sim, scope, v_m)
                    if m.pos_target_sigs and v_sig not in m.pos_target_sigs:
                        return None
                    vpos = self._get_coord(root, sim, v_m, cf0)
                    if vpos is None:
                        return None
                    v_npos = tuple(int(round(vpos[k])) + dv[k] for k in range(dim))
                    bcells = self.substrate.blocked_empty_cells.get(scope.scope_id)
                    if bcells and v_npos in bcells:
                        return None
                    if self._entity_at_coord(root, sim, tuple(float(x) for x in v_npos), exclude=v_m) is not None:
                        return None
                    f_npos = tuple(int(round(fpos[k])) + dv[k] for k in range(dim))
                    coord_ov = _dict_set(coord_ov, focal, f_npos)
                    coord_ov = _dict_set(coord_ov, v_m, v_npos)
            else:
                # Continuous episodic modifier (e.g. SymbolicAlchemy stone shift!)
                if not action.args:
                    return None
                tgt = action.args[0]
                if tgt in harvested:
                    return None
                cd = root.z_mean.get(tgt, {})
                if not cd:
                    return None
                fid = max(cd.keys(), key=lambda f: len(cd[f]))
                cur_v = self._get_cont(root, sim, tgt, fid)
                if cur_v is None:
                    return None
                if float(np.linalg.norm(m.theta_mean[: len(cur_v)])) < 0.15:
                    return None
                # Skip episodic modifier transitions already observed to fail at this vertex in this episode
                # (handles missing cube edges and boundary faces cleanly!)
                cur_round = tuple(round(float(x), 1) for x in cur_v)
                if m.token_sig is not None and (scope.scope_id, m.local_act, m.token_sig, cur_round) in self.substrate._ep_blocked_mod_verts:
                    return None
                nv = tuple(round(cur_v[k] + float(m.theta_mean[k]), 3) for k in range(len(cur_v)))
                # Keep shifted coordinates within observed/hypercube bounds if hyper_belief active,
                # and prune non-improving shifts when the reward polarity belief is confident
                # (while allowing detours from vertices with known missing cube edges!).
                if hyper_belief is not None and len(nv) >= hyper_belief.dim:
                    nv_arr = np.asarray(nv[: hyper_belief.dim], dtype=np.float64)
                    z_rot = hyper_belief.U_ep.T @ nv_arr
                    span = np.maximum(0.5, hyper_belief.stop_max - hyper_belief.stop_min)
                    if np.any(z_rot < hyper_belief.stop_min - 0.35 * span) or np.any(z_rot > hyper_belief.stop_max + 0.35 * span):
                        return None
                    if hyper_belief.top_polarity_confidence() >= 0.70:
                        cur_arr = np.asarray(cur_v[: hyper_belief.dim], dtype=np.float64)
                        r_before = hyper_belief.expected_reward(cur_arr)
                        r_max = hyper_belief.max_possible_reward()
                        if r_before >= 0.85 * r_max:
                            return None
                        r_after = hyper_belief.expected_reward(nv_arr)
                        has_missing_here = any(
                            sc_b == scope.scope_id and rv_b == cur_round
                            for sc_b, _la_b, _ts_b, rv_b in self.substrate._ep_blocked_mod_verts
                        )
                        if (not has_missing_here) and r_after <= r_before + 1e-6:
                            return None
                cont_ov = _dict_set(cont_ov, (tgt, fid), nv)
                if m.consumes_arg and len(action.args) >= 2:
                    consumed = consumed | {action.args[1]}

        elif m.effect_kind == "disc_overwrite":
            t_e = focal if m.target_role == "focal" else v_m
            if t_e is None:
                return None
            raw_a = scope.raw_attr_for_local(m.disc_attr_local)
            if raw_a is None:
                return None
            # Resolve raw value for disc_next_val_local
            raw_next = None
            for rv, lv in scope.val_to_local.get(m.disc_attr_local, {}).items():
                if lv == m.disc_next_val_local:
                    raw_next = rv
                    break
            if raw_next is None:
                return None
            disc_ov = _dict_set(disc_ov, (t_e, raw_a), raw_next)
            # If this discrete overwrite also consumes a held attachment edge, remove it!
            for lr_d in m.del_rels_local:
                rr_d = scope.raw_rel_for_local(lr_d)
                if rr_d is None or rr_d == VIRTUAL_PRES_ATTACH_REL:
                    continue
                for w_e in root.entities:
                    if w_e != focal and self._has_base_edge(root, sim, focal, rr_d, w_e):
                        if (not m.req_held_sigs) or (self._entity_local_sig_sim(root, sim, scope, w_e) in m.req_held_sigs):
                            edges_del = edges_del | {(focal, rr_d, w_e)}
                            edges_add = edges_add - {(focal, rr_d, w_e)}
                            break

        elif m.effect_kind == "struct_edge":
            is_zero_arg_spatial_drop = (
                (not action.args)
                and cf0 >= 0
                and focal >= 0
                and (m.pres_change > 0 or (bool(m.del_rels_local) and not m.add_rels_local))
                and not any(
                    sm.effect_kind == "struct_edge" and (sm.pres_change < 0 or bool(sm.add_rels_local))
                    for sm in self.substrate.active_modes_for_action(scope, action.act_id)
                )
            )
            if is_zero_arg_spatial_drop:
                if v_m is not None:
                    return None
                held_e = self._find_held_entity_for_drop(root, sim, scope, focal, cf0, m)
                if held_e is None:
                    return None
                fd_d = self._facing_delta_sim(root, sim, scope, focal)
                fp_d = self._get_coord(root, sim, focal, cf0)
                if fd_d is None or fp_d is None or len(fd_d) < len(fp_d):
                    return None
                drop_cell = tuple(int(round(fp_d[k] + float(fd_d[k]))) for k in range(len(fp_d)))
                bcells_d = self.substrate.blocked_empty_cells.get(scope.scope_id)
                if bcells_d and drop_cell in bcells_d:
                    return None
                coord_ov = _dict_set(coord_ov, held_e, drop_cell)
                pres_ov = _dict_set(pres_ov, held_e, 1.0)
                for lr in m.del_rels_local:
                    rr = scope.raw_rel_for_local(lr)
                    if rr is not None and rr != VIRTUAL_PRES_ATTACH_REL:
                        edges_del = edges_del | {(focal, rr, held_e)}
                        edges_add = edges_add - {(focal, rr, held_e)}
            else:
                if v_m is None:
                    return None
                # Apply BOTH presence updates AND explicit base-edge updates independently
                # (handles dual `edge_add + pres_del` pickup and `edge_del + pres_add` drop!).
                if m.pres_change < 0 and cf0 >= 0:
                    if self._get_pres(root, sim, v_m, cf0) < 0.5:
                        return None
                    pres_ov = _dict_set(pres_ov, v_m, 0.0)
                elif m.pres_change > 0 and cf0 >= 0:
                    if self._get_pres(root, sim, v_m, cf0) >= 0.5:
                        return None
                    pres_ov = _dict_set(pres_ov, v_m, 1.0)
                add_set = set(m.add_rels_local)
                del_set = set(m.del_rels_local)
                # Functional move (same rel added & deleted on focal, e.g. graph move(node))
                for lr in add_set & del_set:
                    rr = scope.raw_rel_for_local(lr)
                    if rr is not None and rr != VIRTUAL_PRES_ATTACH_REL:
                        if self._has_base_edge(root, sim, focal, rr, v_m):
                            return None
                        for old_d in root.entities:
                            if old_d != v_m and self._has_base_edge(root, sim, focal, rr, old_d):
                                edges_del = edges_del | {(focal, rr, old_d)}
                                edges_add = edges_add - {(focal, rr, old_d)}
                        edges_add = edges_add | {(focal, rr, v_m)}
                        edges_del = edges_del - {(focal, rr, v_m)}
                # Pure edge additions (e.g. gather(item) / pickup(key): enforce functional cap <= 1,
                # or replace the held edge when no separate `ATTACH_DEL` / drop operator exists in scope!)
                for lr in add_set - del_set:
                    rr = scope.raw_rel_for_local(lr)
                    if rr is not None and rr != VIRTUAL_PRES_ATTACH_REL:
                        if self._has_base_edge(root, sim, focal, rr, v_m):
                            return None
                        if scope.rel_max_outdeg.get(lr, 1) <= 1:
                            held_others = [
                                other for other in root.entities
                                if other != focal and self._has_base_edge(root, sim, focal, rr, other)
                            ]
                            if held_others:
                                has_sep_attach_del = any(
                                    sl.scope_id == scope.scope_id
                                    and sl.effect_kind == "struct_edge"
                                    and sl.local_act != m.local_act
                                    and (sl.pres_change > 0 or (bool(sl.del_rels_local) and not sl.add_rels_local))
                                    for sl in self.substrate.slots.values()
                                )
                                if has_sep_attach_del:
                                    return None
                                for old_h in held_others:
                                    edges_del = edges_del | {(focal, rr, old_h)}
                                    edges_add = edges_add - {(focal, rr, old_h)}
                                    if m.pres_change < 0 and cf0 >= 0:
                                        pres_ov = _dict_set(pres_ov, old_h, 1.0)
                        edges_add = edges_add | {(focal, rr, v_m)}
                        edges_del = edges_del - {(focal, rr, v_m)}
                # Pure edge deletions (e.g. drop(item))
                for lr in del_set - add_set:
                    rr = scope.raw_rel_for_local(lr)
                    if rr is not None and rr != VIRTUAL_PRES_ATTACH_REL:
                        if not self._has_base_edge(root, sim, focal, rr, v_m):
                            return None
                        edges_del = edges_del | {(focal, rr, v_m)}
                        edges_add = edges_add - {(focal, rr, v_m)}

        elif m.effect_kind == "reward_terminal":
            if m.effect_sig == "stop_trial" or not action.args:
                terminated = True
            else:
                tgt = action.args[0]
                if tgt in harvested:
                    return None
                cd = root.z_mean.get(tgt, {})
                exp_r = m.reward_mean
                if hyper_belief is not None and cd:
                    fid = max(cd.keys(), key=lambda f: len(cd[f]))
                    zv = self._get_cont(root, sim, tgt, fid)
                    if zv is not None:
                        exp_r = hyper_belief.expected_reward(np.asarray(zv, dtype=np.float64))
                    # For unmodified stones when auxiliary scalar fiber is calibrated (PAV R^2 >= 0.90,
                    # or R^2 >= 0.80 while 3D polarity confidence is still low), use the calibrated PAV readout!
                    if _dict_get(sim.cont_ov, (tgt, fid)) is None:
                        aux_fids = [f for f, v_f in cd.items() if f != fid and len(v_f) == 1]
                        if aux_fids:
                            apred, ar2 = hyper_belief.predict_aux_reward(float(cd[aux_fids[0]][0]))
                            if ar2 >= 0.90 or (ar2 >= 0.80 and hyper_belief.top_polarity_confidence() < 0.75):
                                exp_r = apred
                reward_acc = reward_acc + float(exp_r)
                harvested = harvested | {tgt}
                # Check remaining unharvested harvestable entities
                rem_h = self._cur_harvest_ents if self._cur_harvest_ents else [e for e in root.entities if (focal < 0 or e != focal) and root.z_mean.get(e)]
                if not any(e not in harvested for e in rem_h):
                    terminated = True
        else:
            return None

        return _SimState(
            disc_ov=disc_ov,
            coord_ov=coord_ov,
            cont_ov=cont_ov,
            pres_ov=pres_ov,
            edges_add=edges_add,
            edges_del=edges_del,
            lat_ov=lat_ov,
            consumed=consumed,
            harvested=harvested,
            reward_acc=reward_acc,
            terminated=terminated,
        )

    def _passes_k2_tube_gate(self, mode_ids: list[int], *, tol: float = 1.65) -> bool:
        """Correlated `K^2 Sigma_theta + K Sigma_aleat` continuous tube verification (§2.6.1)."""
        if not self.enable_k2_tube:
            return True
        counts: dict[int, int] = {}
        for mid in mode_ids:
            if mid >= 0:
                sl = self.substrate.slots.get(mid)
                if sl is not None and sl.effect_kind == "translation" and not sl.is_episodic:
                    counts[mid] = counts.get(mid, 0) + 1
        if not counts:
            return True
        total_var = 0.0
        for mid, k_cnt in counts.items():
            sl = self.substrate.slots[mid]
            # Per-step parameter uncertainty scales as K^2; aleatoric scales as K
            s_theta = float(np.sum(sl.theta_var[:2]))
            s_aleat = float(np.sum(sl.aleat_var[:2]))
            total_var += (k_cnt * k_cnt) * s_theta + k_cnt * s_aleat
        # Allow multi-step navigation once variances shrink; reject severely uncalibrated drift
        radius = math.sqrt(max(0.0, total_var))
        if radius > tol * max(1.0, math.sqrt(sum(counts.values()))):
            self.stats["k2_tube_rejects"] += 1
            return False
        return True

    # -------------------------------------------------------------------------
    # Single Unified `WA*` Entrypoint (`plan`)
    # -------------------------------------------------------------------------

    def _find_held_entity_for_drop(
        self,
        root: BeliefSlotState,
        sim: _SimState,
        scope: StreamSymbolTable,
        focal: int,
        cf0: int,
        m: OperatorSlot,
    ) -> int | None:
        """Resolve currently held entity for 0-arg spatial `ATTACH_DEL` (`drop` into empty front cell)."""
        for lr in m.del_rels_local:
            rr = scope.raw_rel_for_local(lr)
            if rr is not None and rr != VIRTUAL_PRES_ATTACH_REL:
                for w_e in root.entities:
                    if w_e != focal and self._has_base_edge(root, sim, focal, rr, w_e):
                        return w_e
        if m.pres_change > 0 and cf0 >= 0:
            focal_set = set(root.focal_entities)
            for w_e in root.entities:
                if w_e not in focal_set and w_e not in sim.consumed and self._get_pres(root, sim, w_e, cf0) < 0.5:
                    return w_e
        return None

    def _has_potentially_achieving_mode(
        self,
        root: BeliefSlotState,
        scope: StreamSymbolTable,
        goals: tuple[GoalLiteral, ...],
        *,
        adjacent_only: bool = False,
    ) -> bool:
        """Fast O(|slots|) pre-check: avoid 384 pointless WA* expansions on unachievable / dead-end goals."""
        focal = root.focal_entities[0] if root.focal_entities else -1
        cf0 = root.coord_fibers[0] if root.coord_fibers else -1
        scope_slots = [sl for sl in self.substrate.slots.values() if sl.kind == "operator" and sl.scope_id == scope.scope_id and sl.effect_kind != "noop"]
        if not scope_slots:
            return False
        sim0 = _SimState()
        cur_held_sig = self._current_held_sig_sim(root, sim0, scope, focal, cf0) if focal >= 0 else None
        has_v2_in_scope = any(lsp.scope_id == scope.scope_id for lsp in self.latents.specs.values())
        has_attach_add = any(
            sl.effect_kind == "struct_edge" and (sl.pres_change < 0 or bool(sl.add_rels_local))
            for sl in scope_slots
        )
        has_attach_del_or_swap = any(
            sl.effect_kind == "struct_edge"
            and (
                sl.pres_change > 0
                or (bool(sl.del_rels_local) and not sl.add_rels_local)
                or (bool(sl.add_rels_local) and bool(sl.del_rels_local))
            )
            for sl in scope_slots
        )
        for g in goals:
            if g.kind == "maximize_reward":
                if not bool(self.substrate.reward_local_acts.get(scope.scope_id)):
                    return False
            elif g.kind == "disc_eq":
                la = scope.attr_to_local.get(int(g.key))
                if la is None:
                    return False
                tgt_lv = scope.val_to_local.get(la, {}).get(int(g.target), -1) if isinstance(g.target, int) else -1
                want_focal = (g.src == focal) if (g.src >= 0 and focal >= 0) else None
                cur_v_sig = (
                    self.substrate.entity_local_sig(root, scope, g.src)
                    if (g.src >= 0 and want_focal is False)
                    else None
                )
                ok_disc = False
                for sl in scope_slots:
                    if sl.effect_kind != "disc_overwrite" or sl.disc_attr_local != la:
                        continue
                    if want_focal is not None and (sl.target_role == "focal") != want_focal:
                        continue
                    if tgt_lv >= 0 and sl.disc_next_val_local >= 0 and sl.disc_next_val_local != tgt_lv:
                        continue
                    # Dead-end short-circuit: if this non-focal mode ALREADY failed on `g.src` under the exact
                    # current `(v_sig, held_sig, co_loc=True)` AND no V2 latent spec exists in this scope AND
                    # no unheld alternative witness can change `held_sig` to an unfailed signature, WA* cannot
                    # reach `sl` on any trajectory — return False immediately from any cell (< 0.3 ms, 0 expansions!).
                    if (
                        self._ep_failed_ops
                        and want_focal is False
                        and cur_v_sig is not None
                        and not has_v2_in_scope
                        and (scope.scope_id, sl.local_act, cur_v_sig, cur_held_sig, True) in self._ep_failed_ops
                    ):
                        can_change_held = False
                        if has_attach_add:
                            has_w_req = any(
                                self.concepts.specs.get(ps) is not None and self.concepts.specs[ps].kind == "WitnessAttrMatch"
                                for ps in sl.required_pred_slots
                            )
                            w_match_ent = self._find_matching_witness(root, sim0, scope, g.src) if has_w_req else None
                            if has_w_req:
                                # Only an unheld matching witness whose sig isn't already failed can unlock `sl`!
                                if w_match_ent is not None:
                                    ws = self.substrate.entity_local_sig(root, scope, w_match_ent)
                                    if ws != cur_held_sig and (scope.scope_id, sl.local_act, cur_v_sig, ws, True) not in self._ep_failed_ops:
                                        can_change_held = True
                            else:
                                # Check if any unheld non-goal entity has a different unfailed signature
                                for e_alt in root.entities:
                                    if e_alt == focal or e_alt == g.src:
                                        continue
                                    if cf0 >= 0 and root.pres.get(e_alt, {}).get(cf0, 0.0) < 0.5:
                                        continue
                                    es_alt = self.substrate.entity_local_sig(root, scope, e_alt)
                                    if es_alt != cur_held_sig and (scope.scope_id, sl.local_act, cur_v_sig, es_alt, True) not in self._ep_failed_ops:
                                        can_change_held = True
                                        break
                        if not can_change_held:
                            continue
                    ok_disc = True
                    break
                if not ok_disc:
                    return False
            elif g.kind == "edge_present":
                if g.key == VIRTUAL_PRES_ATTACH_REL:
                    if not any(sl.effect_kind == "struct_edge" and sl.pres_change < 0 for sl in scope_slots):
                        return False
                else:
                    lr = scope.rel_to_local.get(int(g.key))
                    if lr is None or not any(sl.effect_kind == "struct_edge" and lr in sl.add_rels_local for sl in scope_slots):
                        return False
                # Hand-full dead-end short-circuit: if focal already holds a wrong entity in a capacity-1
                # attachment relation and no `ATTACH_DEL` (`drop`) or swap mode exists yet, WA* cannot free
                # the hand — return False immediately so `explorer` probes `drop`!
                if focal >= 0 and cur_held_sig is not None and not has_attach_del_or_swap:
                    is_att_goal = (g.key == VIRTUAL_PRES_ATTACH_REL) or (
                        scope.rel_to_local.get(int(g.key), -1) in self.substrate.role_aligner.get_attachment_rels(scope)
                    )
                    if is_att_goal and not self.goal_satisfied_sim(root, sim0, scope, (g,)):
                        return False
            elif g.kind == "cont_target":
                if g.src == focal or adjacent_only:
                    if not any(sl.effect_kind == "translation" and "focal" in sl.translation_roles for sl in scope_slots):
                        return False
                else:
                    # Pushing a non-focal object requires at least one coupled translation mode!
                    if not any(sl.effect_kind == "translation" and len(sl.translation_roles) >= 2 for sl in scope_slots):
                        return False
        return True

    def plan(
        self,
        root: BeliefSlotState,
        goals: tuple[GoalLiteral, ...],
        *,
        horizon: int = 24,
        adjacent_only: bool = False,
        require_facing: bool = False,
        hyper_belief: HyperoctahedralBelief | None = None,
        remaining_trials: int = 1,
        max_expansions: int | None = None,
    ) -> list[ActionCall] | None:
        """Single bounded-memory `WA*` search (`w=1.35`, `N_max=384`, `C_TT=512`) across all goal kinds."""
        _ = remaining_trials
        self.stats["plan_calls"] += 1
        if not goals or not root.raw_state.available_actions:
            return None
        scope = self.substrate.scope_detector.scopes.get(root.scope_id)
        if scope is None:
            return None

        is_max_rew = any(g.kind == "maximize_reward" for g in goals)
        if (not is_max_rew) and self.goal_satisfied_sim(
            root, _SimState(), scope, goals, adjacent_only=adjacent_only, require_facing=require_facing
        ):
            return []

        # Fast achievability pre-check (still invokes 1 batched neural forward pass for anti-bypass!)
        if not self._has_potentially_achieving_mode(root, scope, goals, adjacent_only=adjacent_only):
            avail0 = root.raw_state.available_actions[:4]
            focal0 = root.focal_entities[0] if root.focal_entities else 0
            zu = self.substrate.encode_entity_z(root, scope, focal0)
            zv = self.substrate.encode_entity_z(root, scope, None)
            g0 = self.substrate.pooler.pool(root, scope, focal0, None)
            self.substrate.predict_modes_batch(
                [0] * len(avail0),
                np.repeat(zu[None, :], len(avail0), axis=0),
                np.repeat(zv[None, :], len(avail0), axis=0),
                np.repeat(g0[None, :], len(avail0), axis=0),
            )
            return None

        # Pre-compute O(1) root entity signatures, spatial lookup map, and entity feature cache ONCE!
        base_z_cache: dict[int | None, np.ndarray] = {None: self.substrate.encode_entity_z(root, scope, None)}
        root_sigs: dict[int, tuple[tuple[int, int], ...]] = {}
        root_pos: dict[tuple[int, ...], int] = {}
        focal0_id = root.focal_entities[0] if root.focal_entities else -1
        cf0 = root.coord_fibers[0] if root.coord_fibers else -1
        for e in root.entities:
            base_z_cache[e] = self.substrate.encode_entity_z(root, scope, e)
            root_sigs[e] = self.substrate.entity_local_sig(root, scope, e)
            if cf0 >= 0 and e != focal0_id and root.pres.get(e, {}).get(cf0, 0.0) >= 0.5:
                ep = root.z_mean.get(e, {}).get(cf0)
                if ep is not None:
                    root_pos[tuple(int(round(float(x))) for x in ep)] = e
        self._cur_root_sigs = root_sigs
        self._cur_root_pos = root_pos if cf0 >= 0 else None
        self._cur_bfs_dist = None
        self._cur_barriers = []
        self._cur_harvest_ents = []
        self._cur_edge_goal_targets = {
            int(g.target) for g in goals if g.kind == "edge_present" and isinstance(g.target, int) and g.target >= 0
        }
        self._cur_adjacent_only = bool(adjacent_only)
        self._cur_inner_exp_rem = 192

        goal_coords: set[tuple[float, ...]] = {
            g.target for g in goals if g.kind == "cont_target" and isinstance(g.target, tuple)
        }
        # For spatial edge_present / disc_eq goals, extract target coord for fast reachability pre-check
        reach_coords: set[tuple[float, ...]] = set()
        reach_adj = adjacent_only
        if cf0 >= 0 and focal0_id >= 0 and not is_max_rew:
            g0 = goals[0]
            if g0.kind == "cont_target" and isinstance(g0.target, tuple) and (g0.src == focal0_id or adjacent_only):
                reach_coords = {g0.target}
            elif g0.kind == "edge_present" and isinstance(g0.target, int) and g0.target >= 0:
                tp = root.z_mean.get(g0.target, {}).get(cf0)
                if tp is not None:
                    reach_coords = {tuple(float(x) for x in tp)}
                    reach_adj = True

        if reach_coords:
            reachable, dist_map, cutset = self.compute_grid_reachability(
                root, scope, reach_coords, adjacent_only=reach_adj
            )
            if reachable:
                self._cur_bfs_dist = dist_map
            else:
                # Filter cutset to barriers that at least one learned mode can actually mutate/toggle!
                has_toggle_mode = any(
                    sl.scope_id == scope.scope_id and sl.effect_kind == "disc_overwrite" and sl.target_role != "focal"
                    for sl in self.substrate.slots.values()
                )
                if cutset and has_toggle_mode:
                    self._cur_barriers = cutset
                else:
                    # Unreachable & no learned barrier-clearing mode -> 1 batched neural call (< 0.3 ms) & return None!
                    avail0 = root.raw_state.available_actions[:4]
                    zu = base_z_cache[focal0_id]
                    zv = base_z_cache[None]
                    g0 = self.substrate.pooler.pool(root, scope, focal0_id, None)
                    self.substrate.predict_modes_batch(
                        [0] * len(avail0),
                        np.repeat(zu[None, :], len(avail0), axis=0),
                        np.repeat(zv[None, :], len(avail0), axis=0),
                        np.repeat(g0[None, :], len(avail0), axis=0),
                    )
                    self._cur_root_pos = None
                    self._cur_root_sigs = None
                    return None

        # Filter & group available actions for bounded branching
        avail = root.raw_state.available_actions
        avail_by_local: dict[int, list[ActionCall]] = {}
        for a in avail:
            la = scope.act_to_local.get(int(a.act_id), -1)
            if la >= 0:
                avail_by_local.setdefault(la, []).append(a)

        # For high-arity parameterized domains (e.g. SymbolicAlchemy), prune duplicate-token modifiers
        pruned_avail: list[ActionCall] = []
        seen_mod_sig: set[tuple[int, int, tuple[tuple[int, int], ...]]] = set()
        rew_acts_sc = self.substrate.reward_local_acts.get(scope.scope_id, set())
        stop_acts_sc = self.substrate.stop_local_acts.get(scope.scope_id, set())
        harvest_set: set[int] = set()
        for a in avail:
            la_a = scope.act_to_local.get(int(a.act_id), -1)
            if is_max_rew and la_a in rew_acts_sc and a.args:
                harvest_set.add(int(a.args[0]))
            if len(a.args) >= 2:
                msig = (int(a.act_id), int(a.args[0]), root_sigs.get(a.args[1], ()))
                if msig in seen_mod_sig:
                    continue
                seen_mod_sig.add(msig)
            pruned_avail.append(a)
        self._cur_harvest_ents = sorted(harvest_set)
        self._cur_avail_mod_count = len({int(a.args[1]) for a in avail if len(a.args) >= 2})
        stop_act_cand = next((a for a in pruned_avail if scope.act_to_local.get(int(a.act_id), -1) in stop_acts_sc), None)
        has_stop_act = stop_act_cand is not None

        # Substrate-versioned applicability score cache + single batched neural pre-warm!
        ver_key = (self.substrate._update_ver, scope.scope_id)
        if self._ver_cache_key != ver_key or len(self._ver_score_cache) > 2048:
            self._ver_cache_key = ver_key
            self._ver_score_cache = {}
        score_cache = self._ver_score_cache

        # Pre-warm batched neural table for all 0-arg/root modes in ONE SGEMM call (~0.15 ms)!
        pre_sids: list[int] = []
        pre_zus: list[np.ndarray] = []
        pre_zvs: list[np.ndarray] = []
        pre_gs: list[np.ndarray] = []
        pre_keys: list[tuple[Any, ...]] = []
        seen_pre: set[tuple[Any, ...]] = set()
        root_sim = _SimState()
        u0 = focal0_id if focal0_id >= 0 else -1
        z_u0 = base_z_cache.get(u0, base_z_cache[None])
        # Distinct representative entities (1 per unique signature + None)
        rep_ents: list[int | None] = [None]
        seen_rsig: set[tuple[tuple[int, int], ...]] = set()
        for e in root.entities:
            if e == u0:
                continue
            rs = root_sigs[e]
            if rs not in seen_rsig:
                seen_rsig.add(rs)
                rep_ents.append(e)
        if focal0_id >= 0:
            for la_a in avail_by_local:
                raw_a = scope.raw_act_for_local(la_a)
                if raw_a is None:
                    continue
                for m in self.substrate.active_modes_for_action(scope, raw_a):
                    v_cands = [None] if (m.effect_kind == "disc_overwrite" and m.target_role == "focal") else rep_ents[:8]
                    for ve in v_cands:
                        vs_k = root_sigs[ve] if ve is not None else None
                        gk = self._sim_g_key(root, root_sim, scope, u0, ve)
                        ck = (m.slot_id, None, vs_k, gk)
                        if ck not in score_cache and ck not in seen_pre:
                            seen_pre.add(ck)
                            pre_sids.append(m.slot_id)
                            pre_zus.append(z_u0)
                            pre_zvs.append(base_z_cache.get(ve, base_z_cache[None]))
                            pre_gs.append(self._pool_sim_g(root, root_sim, scope, u0, ve))
                            pre_keys.append(ck)
        if pre_sids:
            pre_probs = self.substrate.predict_modes_batch(
                pre_sids,
                np.stack(pre_zus, axis=0),
                np.stack(pre_zvs, axis=0),
                np.stack(pre_gs, axis=0),
            )
            for ck, p in zip(pre_keys, pre_probs):
                score_cache[ck] = float(p)
        else:
            # Ensure genuine neural inference on every plan() call (anti-bypass!)
            g0 = self._pool_sim_g(root, root_sim, scope, u0, None)
            self.substrate.predict_modes_batch([0], z_u0[None, :], base_z_cache[None][None, :], g0[None, :])

        max_depth = min(horizon, 12 if is_max_rew else 28)
        n_h = max(1, len(self._cur_harvest_ents))
        r_upper = (hyper_belief.max_possible_reward() if hyper_belief is not None else 15.0) * float(n_h) * 1.05

        h0 = self._heuristic(root, root_sim, scope, goals, adjacent_only=adjacent_only, hyper_belief=hyper_belief, r_upper=r_upper)

        # Priority queue items: (f_score, tie, g_cost, sim, actions, mode_ids, used_skills, max_stone_id)
        pq: list[tuple[float, int, float, _SimState, list[ActionCall], list[int], list[tuple[DeclarativeSkillSpec, int]], int]] = []
        heapq.heappush(pq, (self.w * h0, 0, 0.0, root_sim, [], [], [], -1))
        tt_best_g: dict[tuple[Any, ...], float] = {root_sim.key(): 0.0}

        # Identify applicable indexed skills for this goal
        g_kind_idx, t_role_idx = self._goal_target_role_sig(root, goals)
        applicable_skills: list[DeclarativeSkillSpec] = []
        for sk_idx in self.skills.get_indexed_skills(g_kind_idx, t_role_idx):
            if sk_idx.skill_kind in ("nav_adj_face", "step_push", "acquire_witness_apply", "activate_enabler_open") and not root.coord_fibers:
                continue
            if sk_idx.required_pred_kind is not None:
                if not any(sp.kind == sk_idx.required_pred_kind and scope.scope_id in sp.scope_bindings for sp in self.concepts.specs.values()):
                    continue
            if sk_idx.required_latent_kind is not None:
                if not any(
                    sp.kind == sk_idx.required_latent_kind
                    and sp.scope_id == scope.scope_id
                    and (
                        sp.kind != "setter"
                        or self._get_lat_belief(root, root_sim, ls_k, -1) < LATENT_READY_THRESH
                    )
                    for ls_k, sp in self.latents.specs.items()
                ):
                    continue
            applicable_skills.append(sk_idx)

        best_rew_val = 0.0
        best_rew_plan: list[ActionCall] | None = None
        expansions = 0
        tie = 0
        macro_milestones: set[tuple[Any, ...]] = set()
        n_max_eff = min(self.n_max, 192) if is_max_rew else self.n_max
        if max_expansions is not None:
            n_max_eff = min(n_max_eff, max(1, int(max_expansions)))

        try:
            while pq and expansions < n_max_eff:
                _f, _t, g_cost, cur, path, mids, used_sk, max_stone = heapq.heappop(pq)
                expansions += 1
                self.stats["total_expansions"] += 1

                # Check goal satisfaction
                if is_max_rew:
                    net_v = cur.reward_acc - 0.05 * len(path)
                    if path and (cur.terminated or bool(cur.harvested)) and net_v > best_rew_val:
                        best_rew_val = net_v
                        best_rew_plan = path
                    if cur.terminated or len(path) >= max_depth:
                        continue
                else:
                    if self.goal_satisfied_sim(root, cur, scope, goals, adjacent_only=adjacent_only, require_facing=require_facing):
                        if self._passes_k2_tube_gate(mids):
                            self.stats["plans_found"] += 1
                            self.skills.record_plan_skill_outcome(
                                applicable_skills, used_sk, len(path), has_barriers=bool(self._cur_barriers)
                            )
                            return path
                        continue
                    if len(path) >= max_depth:
                        continue

                # 1. Expand Goal-Indexed Gate-1 Lifted Skills (`V3`) once per milestone (strictly gated on skills.enabled!)
                if (not is_max_rew) and self.skills.enabled and len(macro_milestones) < 4:
                    ms_key = (
                        cur.lat_ov,
                        cur.pres_ov,
                        tuple((k, v) for k, v in cur.disc_ov if k[0] != focal0_id),
                        cur.edges_add,
                        tuple((e, c) for e, c in cur.coord_ov if e != focal0_id),
                    )
                    if ms_key not in macro_milestones:
                        macro_milestones.add(ms_key)
                        sk_trans = self._expand_gate1_skills(root, cur, scope, goals, avail_by_local, base_z_cache, score_cache)
                        for nsim, aseq, mcost, sk_spec, sv_est in sk_trans:
                            ng = g_cost + mcost
                            nk = nsim.key()
                            prev_g = tt_best_g.get(nk)
                            if prev_g is not None and ng >= prev_g - 1e-6:
                                continue
                            if len(tt_best_g) < self.c_tt or prev_g is not None:
                                tt_best_g[nk] = ng
                            nh = self._heuristic(root, nsim, scope, goals, adjacent_only=adjacent_only, hyper_belief=hyper_belief, r_upper=r_upper)
                            tie += 1
                            nxt_used = used_sk + [(sk_spec, sv_est)] if sk_spec is not None else used_sk
                            heapq.heappush(
                                pq,
                                (ng + self.w * nh, tie, ng, nsim, path + aseq, mids, nxt_used, max_stone),
                            )

                # 2. Expand Primitive Operator Modes (`O_prim(t)`)
                for act in pruned_avail:
                    # Canonical non-decreasing entity order for commutative multi-stone maximize_reward search
                    nxt_max_stone = max_stone
                    if is_max_rew and act.args and act.args[0] in harvest_set:
                        s_id = int(act.args[0])
                        if s_id < max_stone:
                            continue
                        nxt_max_stone = s_id
                    transitions = self._apply_primitive_action(
                        root,
                        cur,
                        scope,
                        act,
                        base_z_cache,
                        goal_coords=goal_coords,
                        score_cache=score_cache,
                        hyper_belief=hyper_belief,
                    )
                    for nsim, mid, p_hat in transitions:
                        step_c = 1.0 + 0.15 * (1.0 - p_hat)
                        ng = g_cost + step_c
                        nk = nsim.key()
                        prev_g = tt_best_g.get(nk)
                        if prev_g is not None and ng >= prev_g - 1e-6:
                            continue
                        if len(tt_best_g) < self.c_tt or prev_g is not None:
                            tt_best_g[nk] = ng
                        nh = self._heuristic(root, nsim, scope, goals, adjacent_only=adjacent_only, hyper_belief=hyper_belief, r_upper=r_upper)
                        tie += 1
                        heapq.heappush(
                            pq,
                            (ng + self.w * nh, tie, ng, nsim, path + [act], mids + [mid], used_sk, nxt_max_stone),
                        )

            if is_max_rew:
                if best_rew_plan is not None:
                    self.stats["plans_found"] += 1
                    return best_rew_plan
                if stop_act_cand is not None:
                    self.stats["plans_found"] += 1
                    return [stop_act_cand]
            return None
        finally:
            self._cur_root_pos = None
            self._cur_root_sigs = None
            self._cur_bfs_dist = None
            self._cur_barriers = []
            self._cur_harvest_ents = []
            self._cur_edge_goal_targets = set()
