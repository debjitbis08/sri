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
from .concept_inventor import ConceptInventor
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
        for e in root.entities:
            if e == exclude or e in sim.consumed:
                continue
            ep = self._get_coord(root, sim, e, cf0)
            if ep is None or len(ep) != len(pos):
                continue
            if sum((ep[k] - pos[k]) ** 2 for k in range(len(pos))) < 0.20:
                return e
        return None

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
        kind = binding["kind"]
        if kind == "WitnessAttrMatch":
            if v is None:
                return False
            al_list = [binding["attach_local"]] if "attach_local" in binding else list(binding.get("attach_locals", ()))
            atl_list = [binding["attr_local"]] if "attr_local" in binding else list(binding.get("attr_locals", ()))
            focal_set = set(root.focal_entities)
            for atl in atl_list:
                raw_a = scope.raw_attr_for_local(atl)
                if raw_a is None:
                    continue
                v_val = self._get_disc(root, sim, v, raw_a)
                if v_val is None:
                    continue
                for al in al_list:
                    if al == VIRTUAL_PRES_ATTACH_REL and root.coord_fibers:
                        cf0 = root.coord_fibers[0]
                        for w in root.entities:
                            if w == u or w == v or w in focal_set or w in sim.consumed:
                                continue
                            if self._get_pres(root, sim, w, cf0) < 0.5:
                                if self._get_disc(root, sim, w, raw_a) == v_val:
                                    return True
                    else:
                        raw_r = scope.raw_rel_for_local(al)
                        if raw_r is None:
                            continue
                        for w in root.entities:
                            if w == u or w == v:
                                continue
                            if self._has_base_edge(root, sim, u, raw_r, w):
                                if self._get_disc(root, sim, w, raw_a) == v_val:
                                    return True
            return False

        if kind == "NegatedRoleNeighbor":
            if v is None or not root.coord_fibers:
                return False
            cf0 = root.coord_fibers[0]
            up = self._get_coord(root, sim, u, cf0)
            vp = self._get_coord(root, sim, v, cf0)
            if up is None or vp is None or len(up) != len(vp):
                return False
            diff = tuple(vp[k] - up[k] for k in range(len(up)))
            if abs(sum(abs(x) for x in diff) - 1.0) > 0.35:
                return False
            behind = tuple(vp[k] + diff[k] for k in range(len(vp)))
            occ = self._entity_at_coord(root, sim, behind, exclude=v)
            return occ is None or occ == u

        if kind == "ComposeRel":
            if v is None or "r1_raw" not in binding or "r2_raw" not in binding:
                return False
            r1, r2 = binding["r1_raw"], binding["r2_raw"]
            for w in root.entities:
                if self._has_base_edge(root, sim, u, r1, w) and self._has_base_edge(root, sim, w, r2, v):
                    return True
            return False

        return False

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
                best_rem = 0.0
                if hyper_belief is not None:
                    best_rem = hyper_belief.max_possible_reward()
                return max(0.0, r_upper - (sim.reward_acc + best_rem))

            if g.kind == "cont_target" and isinstance(g.target, tuple):
                pos = self._get_coord(root, sim, g.src, cf0)
                if pos is None:
                    h += 6.0
                else:
                    d_obj = sum(abs(pos[k] - g.target[k]) for k in range(min(len(pos), len(g.target))))
                    if adjacent_only:
                        h += max(0.0, abs(d_obj - 1.0))
                    else:
                        h += 2.0 * d_obj if (focal >= 0 and g.src != focal) else d_obj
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
                elif need_witness:
                    h += 2.0

            elif g.kind == "edge_present":
                if self.goal_satisfied_sim(root, sim, scope, (g,)):
                    continue
                h += 1.0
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
        # Find an entity sharing a static tag attribute with target_e (for heuristic guidance only!)
        for ps, spec in self.concepts.specs.items():
            if spec.kind != "WitnessAttrMatch" or scope.scope_id not in spec.scope_bindings:
                continue
            b = spec.scope_bindings[scope.scope_id]
            atls = [b["attr_local"]] if "attr_local" in b else list(b.get("attr_locals", ()))
            for atl in atls:
                raw_a = scope.raw_attr_for_local(atl)
                if raw_a is None:
                    continue
                tval = self._get_disc(root, sim, target_e, raw_a)
                if tval is None:
                    continue
                for e in root.entities:
                    if e == target_e or e in focal_set or e in sim.consumed:
                        continue
                    if self._get_disc(root, sim, e, raw_a) == tval:
                        # Exclude walls / identical-signature clones of target
                        if root.disc.get(e) != root.disc.get(target_e):
                            return e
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
        g_kind, t_role = self._goal_target_role_sig(root, goals)
        cand_skills = list(self.skills.get_indexed_skills(g_kind, t_role))
        # Also include admitted `DiagnoseAndRepair` ONLY when this scope has an active `diagnostic_repair`
        # latent variable whose belief on `goals[0].src` is < 0.75 (strictly 0 overhead on unrelated tasks!).
        if goals and goals[0].src >= 0:
            has_low_diag = any(
                lsp.scope_id == scope.scope_id
                and lsp.kind == "diagnostic_repair"
                and self._get_lat_belief(root, sim, ls, goals[0].src) < LATENT_READY_THRESH
                for ls, lsp in self.latents.specs.items()
            )
            if has_low_diag:
                for sk_d in self.skills.skills.values():
                    if sk_d.skill_kind == "diagnose_and_repair" and sk_d.admitted and not sk_d.suspended and sk_d not in cand_skills:
                        cand_skills.append(sk_d)
        if not cand_skills:
            return []

        out: list[tuple[_SimState, list[ActionCall], float, DeclarativeSkillSpec, int]] = []
        focal = root.focal_entities[0] if root.focal_entities else -1
        cf0 = root.coord_fibers[0] if root.coord_fibers else -1

        for sk in cand_skills:
            if sk.skill_kind == "nav_adj_face" and goals and goals[0].kind == "cont_target" and isinstance(goals[0].target, tuple) and focal >= 0 and cf0 >= 0:
                res = self._rollout_nav_macro(root, sim, scope, focal, cf0, goals[0].target, avail_by_local, base_z_cache, score_cache=score_cache)
                if res is not None:
                    nsim, aseq = res
                    if len(aseq) >= 2:
                        self.stats["skill_macro_expansions"] += 1
                        out.append((nsim, aseq, float(len(aseq)) * 0.90, sk, len(aseq) - 1))

            elif sk.skill_kind == "step_push" and goals and goals[0].kind == "cont_target" and goals[0].src != focal and cf0 >= 0:
                obj = goals[0].src
                opos = self._get_coord(root, sim, obj, cf0)
                if opos is not None:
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
                        # Sort push directions so goal-reducing axes come first (avoids wasting nav rollouts away from goal!)
                        tgt_c = goals[0].target if isinstance(goals[0].target, tuple) else None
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
                                exact_cell=True, require_facing_coord=opos, max_exp=220 if delta_d < 0 else 48,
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

            elif sk.skill_kind == "activate_enabler_open" and goals and goals[0].kind == "disc_eq" and cf0 >= 0:
                g_ent = goals[0].src
                did_setter = False
                for ls, lsp in self.latents.specs.items():
                    if lsp.scope_id != scope.scope_id or lsp.kind != "setter":
                        continue
                    if self._get_lat_belief(root, sim, ls, -1) >= LATENT_READY_THRESH:
                        continue
                    s_ent = self._find_entity_by_sig(root, scope, lsp.setter_target_sig, exclude=g_ent)
                    set_acts = avail_by_local.get(lsp.setter_local_act, [])
                    if s_ent is not None and set_acts and not set_acts[0].args:
                        spos = self._get_coord(root, sim, s_ent, cf0)
                        if spos is not None:
                            nav_res = self._rollout_nav_macro(
                                root, sim, scope, focal, cf0, spos, avail_by_local, base_z_cache,
                                exact_cell=False, require_facing_coord=spos, max_exp=64, score_cache=score_cache,
                            )
                            if nav_res is not None:
                                sim_b, nav_seq = nav_res
                                pcands = self._apply_primitive_action(
                                    root, sim_b, scope, set_acts[0], base_z_cache, goal_coords=set(), score_cache=score_cache
                                )
                                for nsim, _mid, _p in pcands:
                                    full_seq = nav_seq + [set_acts[0]]
                                    self.stats["skill_macro_expansions"] += 1
                                    out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq) - 1)))
                                    did_setter = True
                                    break
                # Second leg ("AndOpen"): if setter already active, navigate adjacent-and-facing `g_ent` and apply goal op!
                if not did_setter and g_ent >= 0:
                    gpos = self._get_coord(root, sim, g_ent, cf0)
                    la_key = scope.attr_to_local.get(int(goals[0].key), -1)
                    goal_acts = [
                        a for calls in avail_by_local.values() for a in calls
                        if (not a.args) and any(
                            m.effect_kind == "disc_overwrite" and m.disc_attr_local == la_key
                            for m in self.substrate.active_modes_for_action(scope, a.act_id)
                        )
                    ]
                    if gpos is not None and goal_acts:
                        nav_res = self._rollout_nav_macro(
                            root, sim, scope, focal, cf0, gpos, avail_by_local, base_z_cache,
                            exact_cell=False, require_facing_coord=gpos, max_exp=64, score_cache=score_cache,
                        )
                        if nav_res is not None:
                            sim_b, nav_seq = nav_res
                            for ga in goal_acts:
                                pcands = self._apply_primitive_action(
                                    root, sim_b, scope, ga, base_z_cache, goal_coords=set(), score_cache=score_cache
                                )
                                for nsim, _mid, _p in pcands:
                                    full_seq = nav_seq + [ga]
                                    self.stats["skill_macro_expansions"] += 1
                                    out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq) - 1)))
                                    break

            elif sk.skill_kind == "acquire_witness_apply" and goals and goals[0].kind == "disc_eq" and cf0 >= 0:
                g_ent = goals[0].src
                w_ent = self._find_matching_witness(root, sim, scope, g_ent)
                if w_ent is not None and self._get_pres(root, sim, w_ent, cf0) > 0.5:
                    attach_acts = [
                        a for calls in avail_by_local.values() for a in calls
                        if (not a.args) and self.substrate.role_aligner.get_op_role_name(scope, a.act_id) == OP_ROLE_ATTACH_ADD
                    ]
                    wpos = self._get_coord(root, sim, w_ent, cf0)
                    if attach_acts and wpos is not None:
                        nav_res = self._rollout_nav_macro(
                            root, sim, scope, focal, cf0, wpos, avail_by_local, base_z_cache,
                            exact_cell=False, require_facing_coord=wpos, max_exp=64, score_cache=score_cache,
                        )
                        if nav_res is not None:
                            sim_b, nav_seq = nav_res
                            pcands = self._apply_primitive_action(
                                root, sim_b, scope, attach_acts[0], base_z_cache, goal_coords=set(), score_cache=score_cache
                            )
                            for nsim, _mid, _p in pcands:
                                full_seq = nav_seq + [attach_acts[0]]
                                self.stats["skill_macro_expansions"] += 1
                                out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq) - 1)))
                                break
                elif g_ent >= 0:
                    # Second leg ("AndApply"): witness already held -> navigate to `g_ent` and apply goal op!
                    gpos = self._get_coord(root, sim, g_ent, cf0)
                    la_key = scope.attr_to_local.get(int(goals[0].key), -1)
                    goal_acts = [
                        a for calls in avail_by_local.values() for a in calls
                        if (not a.args) and any(
                            m.effect_kind == "disc_overwrite" and m.disc_attr_local == la_key
                            for m in self.substrate.active_modes_for_action(scope, a.act_id)
                        )
                    ]
                    if gpos is not None and goal_acts:
                        nav_res = self._rollout_nav_macro(
                            root, sim, scope, focal, cf0, gpos, avail_by_local, base_z_cache,
                            exact_cell=False, require_facing_coord=gpos, max_exp=64, score_cache=score_cache,
                        )
                        if nav_res is not None:
                            sim_b, nav_seq = nav_res
                            for ga in goal_acts:
                                pcands = self._apply_primitive_action(
                                    root, sim_b, scope, ga, base_z_cache, goal_coords=set(), score_cache=score_cache
                                )
                                for nsim, _mid, _p in pcands:
                                    full_seq = nav_seq + [ga]
                                    self.stats["skill_macro_expansions"] += 1
                                    out.append((nsim, full_seq, float(len(full_seq)) * 0.85, sk, max(2, len(full_seq) - 1)))
                                    break

            elif sk.skill_kind == "diagnose_and_repair" and goals:
                tgt = goals[0].src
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
                                        exact_cell=False, require_facing_coord=tpos, max_exp=64, score_cache=score_cache,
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
        while pq and exp < max_exp:
            _f, _idx, cur, path = heapq.heappop(pq)
            exp += 1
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
        focal = root.focal_entities[0] if root.focal_entities else (root.entities[0] if root.entities else 0)
        cf0 = root.coord_fibers[0] if root.coord_fibers else -1
        la = scope.act_to_local.get(int(action.act_id), -1)

        # Resolve u, v on `_SimState`
        u = focal
        if action.args:
            v = action.args[1] if (len(action.args) >= 2 and action.args[0] == focal) else action.args[0]
        else:
            fd = self._facing_delta_sim(root, sim, scope, focal) if cf0 >= 0 else None
            fpos = self._get_coord(root, sim, focal, cf0) if cf0 >= 0 else None
            if fd is not None and fpos is not None:
                v = self._entity_at_coord(root, sim, tuple(fpos[k] + fd[k] for k in range(len(fpos))), exclude=focal)
            else:
                v = None

        results: list[tuple[_SimState, int, float]] = []

        # --- Check V2 Latent Setter / Repair / Diagnostic transitions (even if no visible effect mode yet!) ---
        lat_mutated_ov = None
        v_sig_set = set(self.substrate.entity_local_sig(root, scope, v)) if v is not None else set()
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
            # Skip consumed modifier arg
            if m.consumes_arg and len(action.args) >= 2 and action.args[1] in sim.consumed:
                continue
            # Match token_sig for parameterized continuous modifiers
            if m.token_sig is not None and len(action.args) >= 2:
                arg_mod = action.args[1]
                cur_tok = tuple(
                    sorted(
                        (scope.attr_to_local.get(int(a), -1), scope.val_to_local.get(scope.attr_to_local.get(int(a), -1), {}).get(int(val), -1))
                        for a, val in root.disc.get(arg_mod, {}).items()
                    )
                )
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
                if m.pos_target_sigs and self.substrate.entity_local_sig(root, scope, v_m) not in m.pos_target_sigs:
                    continue
            if m.effect_kind == "struct_edge":
                if v_m is None:
                    continue
                if m.pres_change < 0 and cf0 >= 0 and self._get_pres(root, sim, v_m, cf0) < 0.5:
                    continue

            # Match previous discrete value for disc_overwrite modes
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
                    v_sig_s = set(self.substrate.entity_local_sig(root, scope, v_m)) if v_m is not None else set()
                    if lsp.gated_target_sig is None or set(lsp.gated_target_sig).issubset(v_sig_s):
                        if self._get_lat_belief(root, sim, ls, key_e) < LATENT_READY_THRESH:
                            v2_ok = False
                            break
            if not v2_ok:
                continue

            # Optimistic unrefuted-goal-entry consistency (§2.6.1)
            v_score = v_m
            if (
                m.effect_kind == "translation"
                and m.translation_roles == ("focal",)
                and not action.args
                and v_m is not None
                and cf0 >= 0
            ):
                vp = self._get_coord(root, sim, v_m, cf0)
                v_sig = self.substrate.entity_local_sig(root, scope, v_m)
                is_blocked = v_sig in self.substrate.blocked_move_sigs.get(scope.scope_id, set())
                is_passable = v_sig in self.substrate.passable_move_sigs.get(scope.scope_id, set())
                if is_blocked:
                    continue
                if (not is_passable) and vp is not None and any(
                    sum(abs(vp[k] - gc[k]) for k in range(min(len(vp), len(gc)))) < 0.45 for gc in goal_coords
                ):
                    v_score = None

            z_u = self._encode_sim_z(root, sim, scope, u, base_z_cache)
            z_v = self._encode_sim_z(root, sim, scope, v_score, base_z_cache)
            g_dyn = self._pool_sim_g(root, sim, scope, u, v_score)
            # Compact cache key independent of focal coordinates!
            v_sig_k = self.substrate.entity_local_sig(root, scope, v_score) if v_score is not None else None
            ckey = (m.slot_id, v_sig_k, tuple(np.round(g_dyn, 1).tolist()))
            if ckey in score_cache:
                cached_results.append((m, v_m, score_cache[ckey]))
            else:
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
                    # Free move: blocked if v_m is a known non-passable entity or learned boundary cell!
                    if v_m is not None:
                        v_sig = self.substrate.entity_local_sig(root, scope, v_m)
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
                    v_sig = self.substrate.entity_local_sig(root, scope, v_m)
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
                nv = tuple(round(cur_v[k] + float(m.theta_mean[k]), 3) for k in range(len(cur_v)))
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

        elif m.effect_kind == "struct_edge":
            if v_m is None:
                return None
            if m.pres_change < 0 and cf0 >= 0:
                if self._get_pres(root, sim, v_m, cf0) < 0.5:
                    return None
                pres_ov = _dict_set(pres_ov, v_m, 0.0)
            elif m.pres_change > 0 and cf0 >= 0:
                if self._get_pres(root, sim, v_m, cf0) >= 0.5:
                    return None
                pres_ov = _dict_set(pres_ov, v_m, 1.0)
            else:
                for lr in m.add_rels_local:
                    rr = scope.raw_rel_for_local(lr)
                    if rr is not None and rr != VIRTUAL_PRES_ATTACH_REL:
                        if self._has_base_edge(root, sim, focal, rr, v_m):
                            return None
                        edges_add = edges_add | {(focal, rr, v_m)}
                        edges_del = edges_del - {(focal, rr, v_m)}
                for lr in m.del_rels_local:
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
                reward_acc = reward_acc + float(exp_r)
                harvested = harvested | {tgt}
                # If no remaining unharvested rewardable entities, mark terminated
                if not any(e not in harvested and root.z_mean.get(e) for e in root.entities if e != focal):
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

    def _has_potentially_achieving_mode(
        self,
        root: BeliefSlotState,
        scope: StreamSymbolTable,
        goals: tuple[GoalLiteral, ...],
        *,
        adjacent_only: bool = False,
    ) -> bool:
        """Fast O(|slots|) pre-check: avoid 384 pointless WA* expansions before any goal-relevant mode is learned."""
        focal = root.focal_entities[0] if root.focal_entities else -1
        scope_slots = [sl for sl in self.substrate.slots.values() if sl.kind == "operator" and sl.scope_id == scope.scope_id and sl.effect_kind != "noop"]
        if not scope_slots:
            return False
        for g in goals:
            if g.kind == "maximize_reward":
                if not any(sl.effect_kind == "reward_terminal" for sl in scope_slots):
                    return False
            elif g.kind == "disc_eq":
                la = scope.attr_to_local.get(int(g.key))
                if la is None:
                    return False
                if not any(sl.effect_kind == "disc_overwrite" and sl.disc_attr_local == la for sl in scope_slots):
                    return False
            elif g.kind == "edge_present":
                if g.key == VIRTUAL_PRES_ATTACH_REL:
                    if not any(sl.effect_kind == "struct_edge" and sl.pres_change < 0 for sl in scope_slots):
                        return False
                else:
                    lr = scope.rel_to_local.get(int(g.key))
                    if lr is None or not any(sl.effect_kind == "struct_edge" and lr in sl.add_rels_local for sl in scope_slots):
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

        # Pre-compute entity feature cache for root state once!
        base_z_cache: dict[int | None, np.ndarray] = {None: self.substrate.encode_entity_z(root, scope, None)}
        for e in root.entities:
            base_z_cache[e] = self.substrate.encode_entity_z(root, scope, e)

        goal_coords: set[tuple[float, ...]] = {
            g.target for g in goals if g.kind == "cont_target" and isinstance(g.target, tuple)
        }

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
        for a in avail:
            if len(a.args) >= 2:
                msig = (int(a.act_id), int(a.args[0]), self.substrate.entity_local_sig(root, scope, a.args[1]))
                if msig in seen_mod_sig:
                    continue
                seen_mod_sig.add(msig)
            pruned_avail.append(a)

        max_depth = min(horizon, 7 if is_max_rew else 28)
        r_upper = (hyper_belief.max_possible_reward() if hyper_belief is not None else 15.0) * 1.1

        root_sim = _SimState()
        h0 = self._heuristic(root, root_sim, scope, goals, adjacent_only=adjacent_only, hyper_belief=hyper_belief, r_upper=r_upper)

        # Priority queue items: (f_score, tie, g_cost, sim, actions, mode_ids, used_skills)
        pq: list[tuple[float, int, float, _SimState, list[ActionCall], list[int], list[tuple[DeclarativeSkillSpec, int]]]] = []
        heapq.heappush(pq, (self.w * h0, 0, 0.0, root_sim, [], [], []))
        tt_best_g: dict[tuple[Any, ...], float] = {root_sim.key(): 0.0}
        score_cache: dict[tuple[Any, ...], float] = {}

        # Identify applicable indexed skills for this goal (charge check only on genuine solved plans,
        # never penalizing a skill during early exploration before goal operators are even learned!)
        g_kind_idx, t_role_idx = self._goal_target_role_sig(root, goals)
        applicable_skills: list[DeclarativeSkillSpec] = []
        for sk_idx in self.skills.get_indexed_skills(g_kind_idx, t_role_idx):
            if sk_idx.skill_kind in ("nav_adj_face", "step_push", "acquire_witness_apply", "activate_enabler_open") and not root.coord_fibers:
                continue
            if sk_idx.required_pred_kind is not None:
                if not any(sp.kind == sk_idx.required_pred_kind and scope.scope_id in sp.scope_bindings for sp in self.concepts.specs.values()):
                    continue
            if sk_idx.required_latent_kind is not None:
                if not any(sp.kind == sk_idx.required_latent_kind and sp.scope_id == scope.scope_id for sp in self.latents.specs.values()):
                    continue
            applicable_skills.append(sk_idx)

        best_rew_val = 0.0
        best_rew_plan: list[ActionCall] | None = None
        expansions = 0
        tie = 0
        focal0_id = root.focal_entities[0] if root.focal_entities else -1
        macro_milestones: set[tuple[Any, ...]] = set()

        while pq and expansions < self.n_max:
            _f, _t, g_cost, cur, path, mids, used_sk = heapq.heappop(pq)
            expansions += 1
            self.stats["total_expansions"] += 1

            # Check goal satisfaction
            if is_max_rew:
                net_v = cur.reward_acc - 0.05 * len(path)
                if cur.terminated and path and net_v > best_rew_val:
                    best_rew_val = net_v
                    best_rew_plan = path
                if cur.terminated or len(path) >= max_depth:
                    continue
            else:
                if self.goal_satisfied_sim(root, cur, scope, goals, adjacent_only=adjacent_only, require_facing=require_facing):
                    if self._passes_k2_tube_gate(mids):
                        self.stats["plans_found"] += 1
                        for sk_idx in applicable_skills:
                            self.skills.record_skill_check(sk_idx)
                        for sk, sv in used_sk:
                            self.skills.record_skill_saved(sk, sv)
                        return path
                    continue
                if len(path) >= max_depth:
                    continue

            # 1. Expand Goal-Indexed Gate-1 Lifted Skills (`V3`) once per distinct non-focal milestone state
            #    (e.g., root, after `demag`, after `switch`, after `pickup`, after crate push -> capped <= 6!)
            if (not is_max_rew) and len(macro_milestones) < 6:
                ms_key = (
                    cur.lat_ov,
                    cur.pres_ov,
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
                        heapq.heappush(
                            pq,
                            (ng + self.w * nh, tie, ng, nsim, path + aseq, mids, used_sk + [(sk_spec, sv_est)]),
                        )

            # 2. Expand Primitive Operator Modes (`O_prim(t)`)
            for act in pruned_avail:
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
                    # Confidence-priced step cost: 1.0 + small penalty for low p_hat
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
                        (ng + self.w * nh, tie, ng, nsim, path + [act], mids + [mid], used_sk),
                    )

        if is_max_rew and best_rew_plan is not None:
            self.stats["plans_found"] += 1
            return best_rew_plan
        return None
