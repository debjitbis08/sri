"""Continual Stream Scope Isolation & Empirical Yoneda Role Alignment (`role_aligner.py`).

Implements §2.1 of `docs/phase-i1-design.md`:
  - `BoundedBOCPDTracker`: bounded run-length Bayesian Online Changepoint Detection
    (Adams & MacKay 2007) over binary transition surprise rates (`s_surprise > 0.5`),
    triggering unannounced stream scope splits on recycled raw IDs (`P(cp) > 0.80`
    over `>= 4` consecutive surprises).
  - `StreamSymbolTable` & `StreamScopeDetector`: domain-ID-free symbol isolation
    (`<= 12` cached scopes, zero `agent.set_domain(...)` hint). Automatically isolates
    disjoint OR recycled raw symbol namespaces while preserving exact scope recall
    during post-stream frozen backward retention (`Stage B6`).
  - `RoleSignature` & `RoleAligner`: empirical 16-D interaction signatures mapping
    attributes (`EGO_CYCLIC`, `STATIC_TAG`, `MUTABLE_STATE`), relations (`SPATIAL_ADJ`,
    `ATTACHMENT_DEG1`, `CONTAINMENT`, `REL_GRAPH`), and operators (`TRANS_SINGLE`,
    `TRANS_COUPLED`, `EGO_TURN`, `ATTACH_ADD`, `ATTACH_DEL`, `STATE_TOGGLE`,
    `REMOTE_MUTATOR`, `REWARD_TERMINAL`) into scrambler-invariant canonical roles
    via cosine similarity (`sim >= 0.80`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from src.general_core.types import RelState, is_derived_rel

MAX_STREAM_SCOPES = 12
ROLE_SIG_DIM = 16

# Canonical attribute role names
ATTR_ROLE_EGO_CYCLIC = "EGO_CYCLIC"
ATTR_ROLE_STATIC_TAG = "STATIC_TAG"
ATTR_ROLE_MUTABLE_STATE = "MUTABLE_STATE"

# Canonical relation role names
REL_ROLE_SPATIAL_ADJ = "SPATIAL_ADJ"
REL_ROLE_ATTACHMENT_DEG1 = "ATTACHMENT_DEG1"
REL_ROLE_CONTAINMENT = "CONTAINMENT"
REL_ROLE_REL_GRAPH = "REL_GRAPH"

# Sentinel local relation ID for presence-absence attachment (`pres(w, cf) == 0`)
VIRTUAL_PRES_ATTACH_REL = -9001

# Canonical operator role names
OP_ROLE_TRANS_SINGLE = "TRANS_SINGLE"
OP_ROLE_TRANS_COUPLED = "TRANS_COUPLED"
OP_ROLE_GRAPH_MOVE = "GRAPH_MOVE"
OP_ROLE_EGO_TURN = "EGO_TURN"
OP_ROLE_ATTACH_ADD = "ATTACH_ADD"
OP_ROLE_ATTACH_DEL = "ATTACH_DEL"
OP_ROLE_STATE_TOGGLE = "STATE_TOGGLE"
OP_ROLE_HELD_MUTATOR = "HELD_MUTATOR"
OP_ROLE_REMOTE_MUTATOR = "REMOTE_MUTATOR"
OP_ROLE_REWARD_TERMINAL = "REWARD_TERMINAL"
OP_ROLE_UNKNOWN = "UNKNOWN"


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class BoundedBOCPDTracker:
    """Bounded-memory Bayesian Online Changepoint Detector over binary surprise events.

    Maintains a run-length posterior `P(r_t | s_{1:t})` up to `max_run_len` using a
    Beta-Bernoulli predictive model (prior Beta(1, 5) favoring low steady-state surprise)
    and constant hazard rate `hazard`. Reports `changepoint_prob = P(r_t <= short_window)`
    and `consecutive_surprises`.
    """

    def __init__(
        self,
        *,
        hazard: float = 0.05,
        max_run_len: int = 64,
        alpha0: float = 1.0,
        beta0: float = 1.0,
    ) -> None:
        self.hazard = float(hazard)
        self.max_run_len = int(max_run_len)
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)
        self.reset()

    def reset(self) -> None:
        self.run_probs = np.array([1.0], dtype=np.float64)
        self.alpha = np.array([self.alpha0], dtype=np.float64)
        self.beta = np.array([self.beta0], dtype=np.float64)
        self.consecutive_surprises: int = 0
        self.total_steps: int = 0
        self.last_cp_prob: float = 0.0

    def update(self, is_surprise: bool) -> tuple[float, int]:
        x = 1.0 if is_surprise else 0.0
        if is_surprise:
            self.consecutive_surprises += 1
        else:
            self.consecutive_surprises = 0
        self.total_steps += 1

        # Predictive probability P(x_t | r_{t-1}) under Beta-Bernoulli
        denom = self.alpha + self.beta
        p_one = self.alpha / np.maximum(denom, 1e-8)
        pred = p_one if is_surprise else (1.0 - p_one)

        # Growth and changepoint unnormalized posteriors
        growth = self.run_probs * pred * (1.0 - self.hazard)
        cp = float(np.sum(self.run_probs * pred) * self.hazard)

        new_probs = np.empty(min(len(growth) + 1, self.max_run_len), dtype=np.float64)
        new_probs[0] = cp
        keep = len(new_probs) - 1
        new_probs[1:] = growth[:keep]
        if len(growth) > keep:
            new_probs[-1] += float(np.sum(growth[keep:]))

        s = float(np.sum(new_probs))
        if s > 1e-12:
            new_probs /= s
        else:
            new_probs = np.zeros_like(new_probs)
            new_probs[0] = 1.0

        new_alpha = np.empty_like(new_probs)
        new_beta = np.empty_like(new_probs)
        new_alpha[0] = self.alpha0 + x
        new_beta[0] = self.beta0 + (1.0 - x)
        new_alpha[1:] = self.alpha[:keep] + x
        new_beta[1:] = self.beta[:keep] + (1.0 - x)

        self.run_probs = new_probs
        self.alpha = new_alpha
        self.beta = new_beta

        # Changepoint probability mass on recent regime (r_t <= max(4, consecutive_surprises))
        win = min(len(self.run_probs), max(5, self.consecutive_surprises + 1))
        self.last_cp_prob = float(np.sum(self.run_probs[:win]))
        return self.last_cp_prob, self.consecutive_surprises

    def should_split(self, *, min_scope_obs: int = 10) -> bool:
        return (
            self.total_steps >= min_scope_obs
            and self.consecutive_surprises >= 4
            and self.last_cp_prob > 0.80
        )


@dataclass
class RoleSignature:
    """Empirical 16-D interaction profile for an attribute, relation, or operator."""

    kind: str  # "attr" | "rel" | "op"
    role_name: str
    vec: np.ndarray = field(default_factory=lambda: np.zeros(ROLE_SIG_DIM, dtype=np.float32))
    obs_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "role_name": self.role_name,
            "vec": [round(float(x), 5) for x in self.vec.tolist()],
            "obs_count": int(self.obs_count),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RoleSignature":
        return cls(
            kind=str(d["kind"]),
            role_name=str(d["role_name"]),
            vec=np.asarray(d["vec"], dtype=np.float32),
            obs_count=int(d.get("obs_count", 0)),
        )


@dataclass
class StreamSymbolTable:
    """Per-stream-scope raw->local symbol table and empirical role bindings (~2 KB each)."""

    scope_id: int
    coord_dims: tuple[int, ...] = ()
    has_prompts: bool = False
    goal_kinds: set[str] = field(default_factory=set)
    raw_act_ids: set[int] = field(default_factory=set)
    raw_act_arities: dict[int, set[int]] = field(default_factory=dict)
    raw_attr_ids: set[int] = field(default_factory=set)
    raw_rel_ids: set[int] = field(default_factory=set)
    raw_fiber_ids: set[int] = field(default_factory=set)
    init_raw_act_ids: set[int] = field(default_factory=set)
    init_raw_attr_ids: set[int] = field(default_factory=set)
    parent_scope_id: int = -1
    episodes_seen: int = 0
    obs_count: int = 0
    last_active_step: int = 0

    # Raw -> local canonical indices within this scope
    act_to_local: dict[int, int] = field(default_factory=dict)
    attr_to_local: dict[int, int] = field(default_factory=dict)
    val_to_local: dict[int, dict[int, int]] = field(default_factory=dict)  # local_attr -> {raw_val -> local_val}
    rel_to_local: dict[int, int] = field(default_factory=dict)
    fiber_to_local: dict[int, int] = field(default_factory=dict)
    tok_to_local: dict[int, int] = field(default_factory=dict)

    # Empirical statistics for role classification (lightweight counters)
    attr_focal_seen: dict[int, int] = field(default_factory=dict)
    attr_nonfocal_seen: dict[int, int] = field(default_factory=dict)
    attr_focal_mutated: dict[int, int] = field(default_factory=dict)
    attr_nonfocal_mutated: dict[int, int] = field(default_factory=dict)
    attr_vals_seen: dict[int, set[int]] = field(default_factory=dict)

    rel_max_outdeg: dict[int, int] = field(default_factory=dict)
    rel_max_indeg: dict[int, int] = field(default_factory=dict)
    rel_add_count: dict[int, int] = field(default_factory=dict)
    rel_del_count: dict[int, int] = field(default_factory=dict)
    rel_seen_count: dict[int, int] = field(default_factory=dict)
    uses_pres_attach: bool = False

    # Role assignments: local_id -> RoleSignature
    attr_roles: dict[int, RoleSignature] = field(default_factory=dict)
    rel_roles: dict[int, RoleSignature] = field(default_factory=dict)
    op_roles: dict[int, RoleSignature] = field(default_factory=dict)  # local_act -> RoleSignature

    # Per-action empirical effect counters for RoleSignature vectors
    act_effect_counts: dict[int, dict[str, int]] = field(default_factory=dict)

    # Ephemeral role-version counters for O(1) cache invalidation (not serialized)
    _attr_roles_ver: int = 0
    _rel_roles_ver: int = 0

    def local_act(self, raw_act: int, *, freeze: bool = False) -> int:
        ra = int(raw_act)
        if ra in self.act_to_local:
            return self.act_to_local[ra]
        if freeze:
            return -1
        idx = len(self.act_to_local)
        self.act_to_local[ra] = idx
        self.raw_act_ids.add(ra)
        return idx

    def local_attr(self, raw_attr: int, *, freeze: bool = False) -> int:
        ra = int(raw_attr)
        if ra in self.attr_to_local:
            return self.attr_to_local[ra]
        if freeze:
            return -1
        idx = len(self.attr_to_local)
        self.attr_to_local[ra] = idx
        self.raw_attr_ids.add(ra)
        return idx

    def local_val(self, local_attr: int, raw_val: int, *, freeze: bool = False) -> int:
        rv = int(raw_val)
        mp = self.val_to_local.setdefault(local_attr, {})
        if rv in mp:
            return mp[rv]
        if freeze:
            return -1
        idx = len(mp)
        mp[rv] = idx
        self.attr_vals_seen.setdefault(local_attr, set()).add(idx)
        return idx

    def local_rel(self, raw_rel: int, *, freeze: bool = False) -> int:
        rr = int(raw_rel)
        if is_derived_rel(rr) or rr == VIRTUAL_PRES_ATTACH_REL:
            return rr
        if rr in self.rel_to_local:
            return self.rel_to_local[rr]
        if freeze:
            return -1
        idx = len(self.rel_to_local)
        self.rel_to_local[rr] = idx
        self.raw_rel_ids.add(rr)
        return idx

    def local_fiber(self, raw_fiber: int, *, freeze: bool = False) -> int:
        rf = int(raw_fiber)
        if rf in self.fiber_to_local:
            return self.fiber_to_local[rf]
        if freeze:
            return -1
        idx = len(self.fiber_to_local)
        self.fiber_to_local[rf] = idx
        self.raw_fiber_ids.add(rf)
        return idx

    def local_tok(self, raw_tok: int, *, freeze: bool = False) -> int:
        rt = int(raw_tok)
        if rt in self.tok_to_local:
            return self.tok_to_local[rt]
        if freeze:
            return -1
        idx = len(self.tok_to_local)
        self.tok_to_local[rt] = idx
        return idx

    def raw_attr_for_local(self, loc_attr: int) -> int | None:
        for k, v in self.attr_to_local.items():
            if v == loc_attr:
                return k
        return None

    def raw_rel_for_local(self, loc_rel: int) -> int | None:
        if is_derived_rel(loc_rel) or loc_rel == VIRTUAL_PRES_ATTACH_REL:
            return loc_rel
        for k, v in self.rel_to_local.items():
            if v == loc_rel:
                return k
        return None

    def raw_act_for_local(self, loc_act: int) -> int | None:
        for k, v in self.act_to_local.items():
            if v == loc_act:
                return k
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_id": int(self.scope_id),
            "coord_dims": list(self.coord_dims),
            "has_prompts": bool(self.has_prompts),
            "goal_kinds": sorted(self.goal_kinds),
            "raw_act_ids": sorted(self.raw_act_ids),
            "raw_act_arities": {str(k): sorted(v) for k, v in self.raw_act_arities.items()},
            "raw_attr_ids": sorted(self.raw_attr_ids),
            "raw_rel_ids": sorted(self.raw_rel_ids),
            "raw_fiber_ids": sorted(self.raw_fiber_ids),
            "init_raw_act_ids": sorted(self.init_raw_act_ids),
            "init_raw_attr_ids": sorted(self.init_raw_attr_ids),
            "parent_scope_id": int(self.parent_scope_id),
            "episodes_seen": int(self.episodes_seen),
            "obs_count": int(self.obs_count),
            "last_active_step": int(self.last_active_step),
            "act_to_local": {str(k): int(v) for k, v in self.act_to_local.items()},
            "attr_to_local": {str(k): int(v) for k, v in self.attr_to_local.items()},
            "val_to_local": {str(la): {str(rv): int(lv) for rv, lv in d.items()} for la, d in self.val_to_local.items()},
            "rel_to_local": {str(k): int(v) for k, v in self.rel_to_local.items()},
            "fiber_to_local": {str(k): int(v) for k, v in self.fiber_to_local.items()},
            "tok_to_local": {str(k): int(v) for k, v in self.tok_to_local.items()},
            "attr_focal_seen": {str(k): int(v) for k, v in self.attr_focal_seen.items()},
            "attr_nonfocal_seen": {str(k): int(v) for k, v in self.attr_nonfocal_seen.items()},
            "attr_focal_mutated": {str(k): int(v) for k, v in self.attr_focal_mutated.items()},
            "attr_nonfocal_mutated": {str(k): int(v) for k, v in self.attr_nonfocal_mutated.items()},
            "attr_vals_seen": {str(k): sorted(v) for k, v in self.attr_vals_seen.items()},
            "rel_max_outdeg": {str(k): int(v) for k, v in self.rel_max_outdeg.items()},
            "rel_max_indeg": {str(k): int(v) for k, v in self.rel_max_indeg.items()},
            "rel_add_count": {str(k): int(v) for k, v in self.rel_add_count.items()},
            "rel_del_count": {str(k): int(v) for k, v in self.rel_del_count.items()},
            "rel_seen_count": {str(k): int(v) for k, v in self.rel_seen_count.items()},
            "uses_pres_attach": bool(self.uses_pres_attach),
            "attr_roles": {str(k): v.to_dict() for k, v in self.attr_roles.items()},
            "rel_roles": {str(k): v.to_dict() for k, v in self.rel_roles.items()},
            "op_roles": {str(k): v.to_dict() for k, v in self.op_roles.items()},
            "act_effect_counts": {str(k): dict(v) for k, v in self.act_effect_counts.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StreamSymbolTable":
        st = cls(
            scope_id=int(d["scope_id"]),
            coord_dims=tuple(int(x) for x in d.get("coord_dims", ())),
            has_prompts=bool(d.get("has_prompts", False)),
            goal_kinds=set(d.get("goal_kinds", ())),
            raw_act_ids={int(x) for x in d.get("raw_act_ids", ())},
            raw_act_arities={int(k): {int(x) for x in v} for k, v in d.get("raw_act_arities", {}).items()},
            raw_attr_ids={int(x) for x in d.get("raw_attr_ids", ())},
            raw_rel_ids={int(x) for x in d.get("raw_rel_ids", ())},
            raw_fiber_ids={int(x) for x in d.get("raw_fiber_ids", ())},
            init_raw_act_ids={int(x) for x in d.get("init_raw_act_ids", d.get("raw_act_ids", ()))},
            init_raw_attr_ids={int(x) for x in d.get("init_raw_attr_ids", d.get("raw_attr_ids", ()))},
            parent_scope_id=int(d.get("parent_scope_id", -1)),
            episodes_seen=int(d.get("episodes_seen", 0)),
            obs_count=int(d.get("obs_count", 0)),
            last_active_step=int(d.get("last_active_step", 0)),
            act_to_local={int(k): int(v) for k, v in d.get("act_to_local", {}).items()},
            attr_to_local={int(k): int(v) for k, v in d.get("attr_to_local", {}).items()},
            val_to_local={int(la): {int(rv): int(lv) for rv, lv in vd.items()} for la, vd in d.get("val_to_local", {}).items()},
            rel_to_local={int(k): int(v) for k, v in d.get("rel_to_local", {}).items()},
            fiber_to_local={int(k): int(v) for k, v in d.get("fiber_to_local", {}).items()},
            tok_to_local={int(k): int(v) for k, v in d.get("tok_to_local", {}).items()},
            attr_focal_seen={int(k): int(v) for k, v in d.get("attr_focal_seen", {}).items()},
            attr_nonfocal_seen={int(k): int(v) for k, v in d.get("attr_nonfocal_seen", {}).items()},
            attr_focal_mutated={int(k): int(v) for k, v in d.get("attr_focal_mutated", {}).items()},
            attr_nonfocal_mutated={int(k): int(v) for k, v in d.get("attr_nonfocal_mutated", {}).items()},
            attr_vals_seen={int(k): {int(x) for x in v} for k, v in d.get("attr_vals_seen", {}).items()},
            rel_max_outdeg={int(k): int(v) for k, v in d.get("rel_max_outdeg", {}).items()},
            rel_max_indeg={int(k): int(v) for k, v in d.get("rel_max_indeg", {}).items()},
            rel_add_count={int(k): int(v) for k, v in d.get("rel_add_count", {}).items()},
            rel_del_count={int(k): int(v) for k, v in d.get("rel_del_count", {}).items()},
            rel_seen_count={int(k): int(v) for k, v in d.get("rel_seen_count", {}).items()},
            uses_pres_attach=bool(d.get("uses_pres_attach", False)),
            attr_roles={int(k): RoleSignature.from_dict(v) for k, v in d.get("attr_roles", {}).items()},
            rel_roles={int(k): RoleSignature.from_dict(v) for k, v in d.get("rel_roles", {}).items()},
            op_roles={int(k): RoleSignature.from_dict(v) for k, v in d.get("op_roles", {}).items()},
            act_effect_counts={int(k): {str(ek): int(ev) for ek, ev in vd.items()} for k, vd in d.get("act_effect_counts", {}).items()},
        )
        return st


def _extract_state_fingerprint(state: RelState) -> dict[str, Any]:
    act_ids: set[int] = set()
    act_arities: dict[int, set[int]] = {}
    for a in state.available_actions:
        aid = int(a.act_id)
        act_ids.add(aid)
        act_arities.setdefault(aid, set()).add(len(a.args))
    attr_ids: set[int] = set()
    for d in state.disc_attrs.values():
        attr_ids.update(int(k) for k in d.keys())
    rel_ids: set[int] = set()
    for _s, r, _d in state.edges:
        if not is_derived_rel(r):
            rel_ids.add(int(r))
    fiber_ids = {int(f) for f in state.coord_fibers}
    for cd in state.cont_attrs.values():
        fiber_ids.update(int(f) for f in cd.keys())
    coord_dims_list: list[int] = []
    for cf in state.coord_fibers:
        dim = 0
        for e in state.entities:
            vec = state.cont_attrs.get(e, {}).get(cf)
            if vec:
                dim = len(vec)
                break
        coord_dims_list.append(dim)
    goal_kinds = {g.kind for g in state.goal}
    has_prompts = bool(state.prompt_tokens)
    return {
        "act_ids": act_ids,
        "act_arities": act_arities,
        "attr_ids": attr_ids,
        "rel_ids": rel_ids,
        "fiber_ids": fiber_ids,
        "coord_dims": tuple(coord_dims_list),
        "goal_kinds": goal_kinds,
        "has_prompts": has_prompts,
    }


class StreamScopeDetector:
    """Domain-ID-free continual stream scope detector + BOCPD regime-shift splitter."""

    def __init__(self, *, max_scopes: int = MAX_STREAM_SCOPES) -> None:
        self.max_scopes = int(max_scopes)
        self.scopes: dict[int, StreamSymbolTable] = {}
        self.active_scope_id: int = -1
        self.global_step: int = 0
        self.bocpd = BoundedBOCPDTracker()
        self.bocpd_splits: int = 0
        self._episode_scope_locked: bool = False
        # Track structural signature -> most recent scope_id (important for recycled IDs!)
        self._recent_recycled_split_scope: int = -1
        # Pending `(parent_scope_id, child_scope_id)` kinematics inheritance for strict action-superset scopes
        self._pending_superset_inherit: tuple[int, int] | None = None

    def consume_pending_superset_inherit(self) -> tuple[int, int] | None:
        pair = self._pending_superset_inherit
        self._pending_superset_inherit = None
        return pair

    def episode_reset(self) -> None:
        self._episode_scope_locked = False

    def get_active_scope(self) -> StreamSymbolTable:
        if self.active_scope_id not in self.scopes:
            return self._allocate_scope(
                coord_dims=(),
                has_prompts=False,
                goal_kinds=set(),
            )
        return self.scopes[self.active_scope_id]

    def _allocate_scope(
        self,
        *,
        coord_dims: tuple[int, ...],
        has_prompts: bool,
        goal_kinds: set[str],
    ) -> StreamSymbolTable:
        if len(self.scopes) >= self.max_scopes:
            # Evict least-recently-active scope if cap exceeded
            lru_id = min(self.scopes.keys(), key=lambda sid: self.scopes[sid].last_active_step)
            del self.scopes[lru_id]
        new_id = 0
        while new_id in self.scopes:
            new_id += 1
        st = StreamSymbolTable(
            scope_id=new_id,
            coord_dims=coord_dims,
            has_prompts=has_prompts,
            goal_kinds=set(goal_kinds),
            last_active_step=self.global_step,
        )
        self.scopes[new_id] = st
        self.active_scope_id = new_id
        self.bocpd.reset()
        return st

    def detect_scope_for_relational(
        self,
        raw_rels: set[int],
        *,
        freeze: bool = False,
    ) -> StreamSymbolTable:
        """Select or allocate a scope for isolated episodic relational graphs (e.g., CLUTRR)."""
        best_sid = -1
        best_overlap = 0.0
        for sid, st in self.scopes.items():
            if st.coord_dims or st.raw_act_ids:
                continue
            if not st.raw_rel_ids:
                continue
            inter = len(raw_rels & st.raw_rel_ids)
            union = max(1, len(raw_rels | st.raw_rel_ids))
            jacc = inter / float(union)
            if inter > 0 and jacc >= best_overlap:
                best_overlap = jacc
                best_sid = sid
        if best_sid >= 0:
            self.active_scope_id = best_sid
            self.scopes[best_sid].last_active_step = self.global_step
            return self.scopes[best_sid]
        if freeze and self.scopes:
            # Fallback to best relational-only scope
            rel_scopes = [sid for sid, st in self.scopes.items() if not st.raw_act_ids]
            if rel_scopes:
                self.active_scope_id = rel_scopes[0]
                return self.scopes[rel_scopes[0]]
        st = self._allocate_scope(coord_dims=(), has_prompts=False, goal_kinds={"relational"})
        st.raw_rel_ids.update(int(r) for r in raw_rels)
        return st

    def detect_scope(self, state: RelState, *, freeze: bool = False) -> StreamSymbolTable:
        """Identify active `StreamSymbolTable` from raw `RelState` with zero domain hints."""
        self.global_step += 1
        if self._episode_scope_locked and self.active_scope_id in self.scopes:
            st = self.scopes[self.active_scope_id]
            st.last_active_step = self.global_step
            return st

        fp = _extract_state_fingerprint(state)
        act_ids: set[int] = fp["act_ids"]
        act_arities: dict[int, set[int]] = fp["act_arities"]
        attr_ids: set[int] = fp["attr_ids"]
        rel_ids: set[int] = fp["rel_ids"]
        fiber_ids: set[int] = fp["fiber_ids"]
        coord_dims: tuple[int, ...] = fp["coord_dims"]
        goal_kinds: set[str] = fp["goal_kinds"]
        has_prompts: bool = fp["has_prompts"]

        best_sid = -1
        best_score = -1.0
        is_zero_arg_domain = bool(act_arities) and all(0 in ars and len(ars) == 1 for ars in act_arities.values())
        for sid, st in self.scopes.items():
            # Relational-only scopes never match interactive action states
            if not st.raw_act_ids and act_ids:
                continue
            # Coordinate fiber geometry must match
            if st.coord_dims != coord_dims:
                continue
            # Require exact act_ids & arity-map agreement (prevents B4 BoxPush vs B5a DoorKey collision!)
            # Note: changing goal_kinds or has_prompts does NOT change world transition physics, so
            # B3_unlock, B5a_doorkey_5x5, and B5c_pickup_loc reuse one shared MiniGrid physics scope!
            if act_ids and st.raw_act_ids:
                act_inter = act_ids & st.raw_act_ids
                if not act_inter:
                    continue
                st_is_zero_arg = bool(st.raw_act_arities) and all(
                    0 in ars and len(ars) == 1 for ars in st.raw_act_arities.values()
                )
                if is_zero_arg_domain != st_is_zero_arg:
                    continue
                # Check exact arity-map consistency on all overlapping actions
                arity_conflict = False
                for aid in act_inter:
                    prev_ar = st.raw_act_arities.get(aid, set())
                    cur_ar = act_arities.get(aid, set())
                    if prev_ar and cur_ar and prev_ar != cur_ar:
                        arity_conflict = True
                        break
                if arity_conflict:
                    continue
                if is_zero_arg_domain:
                    # 0-arg interactive domains always expose their full action set at reset!
                    ref_acts = st.init_raw_act_ids if st.init_raw_act_ids else st.raw_act_ids
                    if act_ids != ref_acts or act_ids != st.raw_act_ids:
                        continue
                else:
                    # Parameterized domains (e.g. AlchemyCraft clobber_start or D1GraphCatalyst)
                    # may omit conditional actions (like drop) at reset, so allow subset/high-Jaccard
                    # when all arities match, while still rejecting disjoint/unrelated action sets.
                    act_jacc_chk = len(act_inter) / float(max(1, len(act_ids | st.raw_act_ids)))
                    if act_jacc_chk < 0.65 and not (act_ids <= st.raw_act_ids):
                        continue
                act_jacc = len(act_inter) / float(max(1, len(act_ids | st.raw_act_ids)))
            else:
                act_jacc = 0.0

            # Disjoint fiber IDs indicate distinct Alien scramblers!
            if fiber_ids and st.raw_fiber_ids and not (fiber_ids & st.raw_fiber_ids):
                continue

            # Compatible attribute channel sets: spatial domains must have identical channel sets
            # (prevents unoriented/2-attr grids merging into oriented/3-attr grids!)
            attr_jacc = 0.0
            if attr_ids and st.raw_attr_ids:
                ref_attrs = st.init_raw_attr_ids if st.init_raw_attr_ids else st.raw_attr_ids
                if coord_dims and attr_ids != ref_attrs:
                    continue
                attr_inter = len(attr_ids & st.raw_attr_ids)
                if attr_inter == 0:
                    continue
                attr_jacc = attr_inter / float(max(1, len(attr_ids | st.raw_attr_ids)))
                if attr_jacc < 0.75:
                    continue

            # Soft preference for matching goal_kinds / prompt mode (transition physics already matched!)
            goal_bonus = 0.25 if (goal_kinds and st.goal_kinds and (goal_kinds & st.goal_kinds)) else 0.0
            prompt_bonus = 0.10 if (st.has_prompts == has_prompts) else 0.0

            # Prefer exact symbol overlap + most recently active (handles recycled-ID BOCPD splits!)
            recency = 1e-6 * st.last_active_step
            if sid == self.active_scope_id:
                recency += 0.05
            score = 2.0 * act_jacc + 1.0 * attr_jacc + goal_bonus + prompt_bonus + recency
            if score > best_score:
                best_score = score
                best_sid = sid

        if best_sid >= 0:
            if best_sid != self.active_scope_id:
                self.bocpd.reset()
            self.active_scope_id = best_sid
            st = self.scopes[best_sid]
        elif freeze and self.scopes:
            # Frozen fallback: pick closest scope by coord_dims / recency
            cands = [sid for sid, st in self.scopes.items() if st.raw_act_ids]
            if not cands:
                cands = list(self.scopes.keys())
            best_sid = max(cands, key=lambda sid: (self.scopes[sid].coord_dims == coord_dims, self.scopes[sid].last_active_step))
            self.active_scope_id = best_sid
            st = self.scopes[best_sid]
        else:
            # Check if this brand-new scope is a strict action-superset of an existing physics scope
            # (identical coord_dims, attr_ids, fiber_ids, and matching overlapping arities — e.g. B5b {0..6} > B3/B5a {0..5})
            superset_base: StreamSymbolTable | None = None
            if coord_dims and act_ids and attr_ids:
                best_base_len = -1
                for _bsid, bst in self.scopes.items():
                    if bst.coord_dims != coord_dims or not bst.raw_act_ids:
                        continue
                    ref_b_acts = bst.init_raw_act_ids if bst.init_raw_act_ids else bst.raw_act_ids
                    ref_b_attrs = bst.init_raw_attr_ids if bst.init_raw_attr_ids else bst.raw_attr_ids
                    if not (ref_b_acts < act_ids) or ref_b_attrs != attr_ids:
                        continue
                    if fiber_ids and bst.raw_fiber_ids and not (fiber_ids & bst.raw_fiber_ids):
                        continue
                    if any(
                        bst.raw_act_arities.get(a) and act_arities.get(a) and bst.raw_act_arities[a] != act_arities[a]
                        for a in ref_b_acts
                    ):
                        continue
                    if len(ref_b_acts) > best_base_len:
                        best_base_len = len(ref_b_acts)
                        superset_base = bst
            st = self._allocate_scope(
                coord_dims=coord_dims,
                has_prompts=has_prompts,
                goal_kinds=goal_kinds,
            )
            if superset_base is not None:
                st.parent_scope_id = int(superset_base.scope_id)
                st.act_to_local = dict(superset_base.act_to_local)
                st.attr_to_local = dict(superset_base.attr_to_local)
                st.val_to_local = {k: dict(v) for k, v in superset_base.val_to_local.items()}
                st.rel_to_local = dict(superset_base.rel_to_local)
                st.fiber_to_local = dict(superset_base.fiber_to_local)
                st.uses_pres_attach = bool(superset_base.uses_pres_attach)
                st.attr_roles = {
                    k: RoleSignature(kind=v.kind, role_name=v.role_name, vec=v.vec.copy(), obs_count=v.obs_count)
                    for k, v in superset_base.attr_roles.items()
                }
                st.rel_roles = {
                    k: RoleSignature(kind=v.kind, role_name=v.role_name, vec=v.vec.copy(), obs_count=v.obs_count)
                    for k, v in superset_base.rel_roles.items()
                }
                st.op_roles = {
                    k: RoleSignature(kind=v.kind, role_name=v.role_name, vec=v.vec.copy(), obs_count=v.obs_count)
                    for k, v in superset_base.op_roles.items()
                }
                self._pending_superset_inherit = (int(superset_base.scope_id), int(st.scope_id))

        if not freeze:
            if st.episodes_seen == 0:
                st.init_raw_act_ids = set(act_ids)
                st.init_raw_attr_ids = set(attr_ids)
            st.raw_act_ids.update(act_ids)
            for aid, ars in act_arities.items():
                st.raw_act_arities.setdefault(aid, set()).update(ars)
            st.raw_attr_ids.update(attr_ids)
            st.raw_rel_ids.update(rel_ids)
            st.raw_fiber_ids.update(fiber_ids)
            st.goal_kinds.update(goal_kinds)
            st.episodes_seen += 1
        st.last_active_step = self.global_step
        self._episode_scope_locked = True
        return st

    def split_child_scope_from_aliasing(
        self,
        state: RelState,
        parent_scope: StreamSymbolTable,
        *,
        inherit_roles: bool = True,
    ) -> StreamSymbolTable:
        """Allocate a clean child scope on aliasing/BOCPD split, optionally inheriting RoleSignatures."""
        fp = _extract_state_fingerprint(state)
        new_st = self._allocate_scope(
            coord_dims=fp["coord_dims"],
            has_prompts=fp["has_prompts"],
            goal_kinds=fp["goal_kinds"],
        )
        new_st.parent_scope_id = int(parent_scope.scope_id)
        new_st.init_raw_act_ids = set(fp["act_ids"])
        new_st.init_raw_attr_ids = set(fp["attr_ids"])
        new_st.raw_act_ids.update(fp["act_ids"])
        for aid, ars in fp["act_arities"].items():
            new_st.raw_act_arities.setdefault(aid, set()).update(ars)
        new_st.raw_attr_ids.update(fp["attr_ids"])
        new_st.raw_rel_ids.update(fp["rel_ids"])
        new_st.raw_fiber_ids.update(fp["fiber_ids"])
        if inherit_roles:
            new_st.act_to_local = dict(parent_scope.act_to_local)
            new_st.attr_to_local = dict(parent_scope.attr_to_local)
            new_st.val_to_local = {k: dict(v) for k, v in parent_scope.val_to_local.items()}
            new_st.rel_to_local = dict(parent_scope.rel_to_local)
            new_st.fiber_to_local = dict(parent_scope.fiber_to_local)
            new_st.uses_pres_attach = bool(parent_scope.uses_pres_attach)
            new_st.attr_roles = {
                k: RoleSignature(kind=v.kind, role_name=v.role_name, vec=v.vec.copy(), obs_count=v.obs_count)
                for k, v in parent_scope.attr_roles.items()
            }
            new_st.rel_roles = {
                k: RoleSignature(kind=v.kind, role_name=v.role_name, vec=v.vec.copy(), obs_count=v.obs_count)
                for k, v in parent_scope.rel_roles.items()
            }
            new_st.op_roles = {
                k: RoleSignature(kind=v.kind, role_name=v.role_name, vec=v.vec.copy(), obs_count=v.obs_count)
                for k, v in parent_scope.op_roles.items()
            }
        new_st.episodes_seen = 1
        new_st.last_active_step = self.global_step
        self._episode_scope_locked = True
        self.bocpd_splits += 1
        return new_st

    def observe_surprise_for_bocpd(
        self,
        state: RelState,
        is_surprise: bool,
        *,
        freeze: bool = False,
        high_conf_violation: bool = False,
        aliasing_split: bool = False,
    ) -> int | None:
        """Update BOCPD on active scope; split into a fresh scope if recycled-ID or aliasing shift detected.

        Returns `parent_scope_id` if a split occurred, else `None`.
        """
        if freeze or self.active_scope_id not in self.scopes:
            return None
        st = self.scopes[self.active_scope_id]
        st.obs_count += 1
        if aliasing_split and st.episodes_seen >= 4 and st.obs_count >= 30:
            parent_id = st.scope_id
            self.split_child_scope_from_aliasing(state, st, inherit_roles=True)
            return parent_id
        # Only feed confirmed high-confidence violations on established scopes into BOCPD
        # so normal exploration no-ops never cause a false scope split inside a domain!
        if st.episodes_seen >= 4 and st.obs_count >= 45:
            self.bocpd.update(bool(high_conf_violation))
        else:
            self.bocpd.update(False)
        if st.episodes_seen >= 4 and st.obs_count >= 45 and self.bocpd.should_split(min_scope_obs=10):
            parent_id = st.scope_id
            self.split_child_scope_from_aliasing(state, st, inherit_roles=False)
            return parent_id
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_scope_id": int(self.active_scope_id),
            "global_step": int(self.global_step),
            "bocpd_splits": int(self.bocpd_splits),
            "scopes": {str(k): v.to_dict() for k, v in self.scopes.items()},
        }

    def load_dict(self, d: dict[str, Any]) -> None:
        self.active_scope_id = int(d.get("active_scope_id", -1))
        self.global_step = int(d.get("global_step", 0))
        self.bocpd_splits = int(d.get("bocpd_splits", 0))
        self.scopes = {int(k): StreamSymbolTable.from_dict(v) for k, v in d.get("scopes", {}).items()}
        self.bocpd.reset()
        self._episode_scope_locked = False


class RoleAligner:
    """Computes empirical 16-D `RoleSignature`s and aligns symbols across stream scopes.

    Signature dimensions (normalized L2 in R^16):
      [0] focal_only          [1] non_focal          [2] cyclic_reversible  [3] static_invariant
      [4] cardinality_ge2     [5] deg1_functional    [6] many_to_one        [7] spatial_coord_adj
      [8] moves_1_ent         [9] moves_ge2_ents     [10] mutates_focal_d   [11] mutates_nonfocal_d
      [12] adds_attach_pres0  [13] dels_attach_pres1 [14] reward_terminal   [15] takes_entity_arg
    """

    # Prototype unit signatures for cosine role alignment (`sim >= 0.80`)
    _PROTOTYPES: dict[str, np.ndarray] = {}

    def __init__(self) -> None:
        if not RoleAligner._PROTOTYPES:
            RoleAligner._PROTOTYPES = self._build_prototypes()
        self._ego_cyclic_cache: dict[int, tuple[int, int, list[int]]] = {}
        self._static_tag_cache: dict[int, tuple[int, int, list[int]]] = {}
        self._mutable_cache: dict[int, tuple[int, int, list[int]]] = {}
        self._attach_rel_cache: dict[int, tuple[int, int, list[int]]] = {}
        self._containment_rel_cache: dict[int, tuple[int, int, list[int]]] = {}

    @staticmethod
    def _unit(indices: list[tuple[int, float]]) -> np.ndarray:
        v = np.zeros(ROLE_SIG_DIM, dtype=np.float32)
        for idx, val in indices:
            v[idx] = float(val)
        n = float(np.linalg.norm(v))
        return v / max(n, 1e-8)

    @classmethod
    def _build_prototypes(cls) -> dict[str, np.ndarray]:
        return {
            ATTR_ROLE_EGO_CYCLIC: cls._unit([(0, 1.0), (2, 1.0), (4, 0.7), (10, 0.8)]),
            ATTR_ROLE_STATIC_TAG: cls._unit([(1, 1.0), (3, 1.0), (4, 0.8)]),
            ATTR_ROLE_MUTABLE_STATE: cls._unit([(1, 1.0), (4, 0.7), (11, 1.0)]),
            REL_ROLE_SPATIAL_ADJ: cls._unit([(7, 1.0)]),
            REL_ROLE_ATTACHMENT_DEG1: cls._unit([(5, 1.0), (12, 0.8), (13, 0.5)]),
            REL_ROLE_CONTAINMENT: cls._unit([(6, 1.0)]),
            REL_ROLE_REL_GRAPH: cls._unit([(1, 0.5), (6, 0.4)]),
            OP_ROLE_TRANS_SINGLE: cls._unit([(8, 1.0)]),
            OP_ROLE_TRANS_COUPLED: cls._unit([(9, 1.0)]),
            OP_ROLE_GRAPH_MOVE: cls._unit([(6, 0.9), (8, 0.7), (15, 0.6)]),
            OP_ROLE_EGO_TURN: cls._unit([(0, 0.8), (2, 0.9), (10, 1.0)]),
            OP_ROLE_ATTACH_ADD: cls._unit([(5, 0.6), (12, 1.0)]),
            OP_ROLE_ATTACH_DEL: cls._unit([(5, 0.6), (13, 1.0)]),
            OP_ROLE_STATE_TOGGLE: cls._unit([(1, 0.6), (11, 1.0)]),
            OP_ROLE_HELD_MUTATOR: cls._unit([(1, 0.5), (5, 0.6), (11, 1.0), (12, 0.4)]),
            OP_ROLE_REMOTE_MUTATOR: cls._unit([(1, 0.6), (15, 0.8)]),
            OP_ROLE_REWARD_TERMINAL: cls._unit([(14, 1.0)]),
        }

    def update_from_state(self, scope: StreamSymbolTable, state: RelState, *, freeze: bool = False) -> None:
        if freeze:
            return
        focal_set = set(state.focal_entities)
        # Update attribute observation stats
        for e in state.entities:
            is_f = e in focal_set
            for raw_a, raw_v in state.disc_attrs.get(e, {}).items():
                la = scope.local_attr(raw_a)
                scope.local_val(la, raw_v)
                if is_f:
                    scope.attr_focal_seen[la] = scope.attr_focal_seen.get(la, 0) + 1
                else:
                    scope.attr_nonfocal_seen[la] = scope.attr_nonfocal_seen.get(la, 0) + 1

        # Update relation out-degree / in-degree stats
        out_deg: dict[tuple[int, int], int] = {}
        in_deg: dict[tuple[int, int], int] = {}
        for s, raw_r, d in state.edges:
            if is_derived_rel(raw_r):
                continue
            lr = scope.local_rel(raw_r)
            scope.rel_seen_count[lr] = scope.rel_seen_count.get(lr, 0) + 1
            out_deg[(lr, s)] = out_deg.get((lr, s), 0) + 1
            in_deg[(lr, d)] = in_deg.get((lr, d), 0) + 1
        for (lr, _s), cnt in out_deg.items():
            if cnt > scope.rel_max_outdeg.get(lr, 0):
                scope.rel_max_outdeg[lr] = cnt
        for (lr, _d), cnt in in_deg.items():
            if cnt > scope.rel_max_indeg.get(lr, 0):
                scope.rel_max_indeg[lr] = cnt

        # Refresh static/mutable attribute classifications early
        self._recompute_attr_roles(scope)
        self._recompute_rel_roles(scope)

    def update_from_transition(
        self,
        scope: StreamSymbolTable,
        prev_state: RelState,
        raw_act: int,
        action_args: tuple[int, ...],
        observed_delta: dict[str, Any],
        *,
        reward: float = 0.0,
        done: bool = False,
        trial_reset: bool = False,
        freeze: bool = False,
    ) -> None:
        if freeze:
            return
        la_act = scope.local_act(raw_act)
        ec = scope.act_effect_counts.setdefault(la_act, {})
        ec["total"] = ec.get("total", 0) + 1
        if action_args:
            ec["has_arg"] = ec.get("has_arg", 0) + 1

        focal_set = set(prev_state.focal_entities)
        disc_changes = observed_delta.get("disc", [])
        cont_changes = observed_delta.get("cont", [])
        struct_changes = observed_delta.get("struct", [])

        # Identify currently attached/held non-focal entities (for held-item mutator role detection)
        held_ents: set[int] = set()
        if prev_state.focal_entities:
            f0 = prev_state.focal_entities[0]
            attach_lrs = set(self.get_attachment_rels(scope))
            for s_e, raw_r, d_e in prev_state.edges:
                if s_e == f0 and not is_derived_rel(raw_r):
                    lr_e = scope.rel_to_local.get(int(raw_r))
                    if lr_e in attach_lrs:
                        held_ents.add(d_e)
            if prev_state.coord_fibers:
                cf0 = prev_state.coord_fibers[0]
                for e_h in prev_state.entities:
                    if e_h not in focal_set and cf0 not in prev_state.cont_attrs.get(e_h, {}):
                        held_ents.add(e_h)

        # Discrete attribute mutations
        for eid, raw_a, _old_v, new_v in disc_changes:
            la = scope.local_attr(raw_a)
            if new_v is not None:
                scope.local_val(la, new_v)
            if eid in focal_set:
                scope.attr_focal_mutated[la] = scope.attr_focal_mutated.get(la, 0) + 1
                ec["mut_focal_disc"] = ec.get("mut_focal_disc", 0) + 1
            else:
                scope.attr_nonfocal_mutated[la] = scope.attr_nonfocal_mutated.get(la, 0) + 1
                if eid in held_ents and (not action_args or eid not in action_args):
                    ec["mut_held_disc"] = ec.get("mut_held_disc", 0) + 1
                else:
                    ec["mut_nonfocal_disc"] = ec.get("mut_nonfocal_disc", 0) + 1

        # Spatial translations
        moved_ents = {eid for eid, _fid, dvec, _m in cont_changes if float(np.linalg.norm(dvec)) > 0.20}
        if len(moved_ents) == 1:
            ec["moves_1"] = ec.get("moves_1", 0) + 1
        elif len(moved_ents) >= 2:
            ec["moves_ge2"] = ec.get("moves_ge2", 0) + 1

        # Edge / presence attachment changes (separate focal containment relocation from attachment!)
        focal_added_lrs: set[int] = set()
        focal_deleted_lrs: set[int] = set()
        for kind, payload in struct_changes:
            if kind == "edge_add":
                s, raw_r, _d = payload
                lr = scope.local_rel(raw_r)
                scope.rel_add_count[lr] = scope.rel_add_count.get(lr, 0) + 1
                if s in focal_set:
                    focal_added_lrs.add(lr)
            elif kind == "edge_del":
                s, raw_r, _d = payload
                lr = scope.local_rel(raw_r)
                scope.rel_del_count[lr] = scope.rel_del_count.get(lr, 0) + 1
                if s in focal_set:
                    focal_deleted_lrs.add(lr)
            elif kind == "pres_del":
                e, _fid = payload
                if e not in focal_set:
                    scope.uses_pres_attach = True
                    ec["attach_add"] = ec.get("attach_add", 0) + 1
            elif kind == "pres_add":
                e, _fid = payload
                if e not in focal_set:
                    scope.uses_pres_attach = True
                    ec["attach_del"] = ec.get("attach_del", 0) + 1

        reloc_lrs = focal_added_lrs & focal_deleted_lrs
        if reloc_lrs:
            ec["graph_move"] = ec.get("graph_move", 0) + 1
        for lr in focal_added_lrs - reloc_lrs:
            ec["attach_add"] = ec.get("attach_add", 0) + 1
        for lr in focal_deleted_lrs - reloc_lrs:
            ec["attach_del"] = ec.get("attach_del", 0) + 1

        if (abs(reward) > 1e-6 or trial_reset) and not moved_ents and not disc_changes:
            ec["reward_term"] = ec.get("reward_term", 0) + 1
        elif abs(reward) > 1e-6 and any(g.kind == "maximize_reward" for g in prev_state.goal):
            ec["reward_term"] = ec.get("reward_term", 0) + 1

        self._recompute_attr_roles(scope)
        self._recompute_rel_roles(scope)
        self._recompute_op_role(scope, la_act)

    def _recompute_attr_roles(self, scope: StreamSymbolTable) -> None:
        all_la = set(scope.attr_focal_seen.keys()) | set(scope.attr_nonfocal_seen.keys())
        for la in all_la:
            f_seen = scope.attr_focal_seen.get(la, 0)
            nf_seen = scope.attr_nonfocal_seen.get(la, 0)
            f_mut = scope.attr_focal_mutated.get(la, 0)
            nf_mut = scope.attr_nonfocal_mutated.get(la, 0)
            n_vals = len(scope.attr_vals_seen.get(la, set()))

            v = np.zeros(ROLE_SIG_DIM, dtype=np.float32)
            if f_seen > 0 and nf_seen == 0:
                v[0] = 1.0
            if nf_seen > 0:
                v[1] = 1.0
            if f_mut > 0:
                v[2] = 1.0
                v[10] = 1.0
            if nf_mut > 0:
                v[11] = 1.0
            if nf_seen > 0 and nf_mut == 0:
                v[3] = 1.0
            if n_vals >= 2:
                v[4] = 0.8

            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                v /= nrm

            if f_mut > 0 and nf_mut == 0:
                role = ATTR_ROLE_EGO_CYCLIC
            elif nf_mut > 0:
                role = ATTR_ROLE_MUTABLE_STATE
            elif nf_seen > 0 and n_vals >= 2:
                role = ATTR_ROLE_STATIC_TAG
            elif f_seen > 0 and nf_seen == 0 and n_vals >= 2:
                role = ATTR_ROLE_EGO_CYCLIC
            else:
                role = ATTR_ROLE_STATIC_TAG
            scope.attr_roles[la] = RoleSignature(
                kind="attr",
                role_name=role,
                vec=v,
                obs_count=f_seen + nf_seen,
            )
        scope._attr_roles_ver += 1

    def _recompute_rel_roles(self, scope: StreamSymbolTable) -> None:
        all_lr = set(scope.rel_seen_count.keys()) | set(scope.rel_add_count.keys()) | set(scope.rel_del_count.keys())
        for lr in all_lr:
            max_out = scope.rel_max_outdeg.get(lr, 0)
            max_in = scope.rel_max_indeg.get(lr, 0)
            adds = scope.rel_add_count.get(lr, 0)
            dels = scope.rel_del_count.get(lr, 0)
            seen = scope.rel_seen_count.get(lr, 0)

            v = np.zeros(ROLE_SIG_DIM, dtype=np.float32)
            if max_out <= 1 and max_in >= 2:
                v[6] = 1.0
                role = REL_ROLE_CONTAINMENT
            elif max_out <= 1 and max_in <= 1 and (adds > 0 or dels > 0):
                v[5] = 1.0
                if adds > 0:
                    v[12] = 0.8
                if dels > 0:
                    v[13] = 0.5
                role = REL_ROLE_ATTACHMENT_DEG1
            else:
                v[1] = 0.5
                v[6] = 0.4
                role = REL_ROLE_REL_GRAPH
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                v /= nrm
            scope.rel_roles[lr] = RoleSignature(kind="rel", role_name=role, vec=v, obs_count=seen + adds + dels)

        if scope.uses_pres_attach:
            v = self._unit([(5, 1.0), (12, 0.8), (13, 0.5)])
            scope.rel_roles[VIRTUAL_PRES_ATTACH_REL] = RoleSignature(
                kind="rel",
                role_name=REL_ROLE_ATTACHMENT_DEG1,
                vec=v,
                obs_count=max(1, scope.obs_count),
            )
        scope._rel_roles_ver += 1

    def _recompute_op_role(self, scope: StreamSymbolTable, la_act: int) -> None:
        ec = scope.act_effect_counts.get(la_act, {})
        tot = max(1, ec.get("total", 0))
        m1 = ec.get("moves_1", 0)
        m2 = ec.get("moves_ge2", 0)
        gm = ec.get("graph_move", 0)
        mf = ec.get("mut_focal_disc", 0)
        mnf = ec.get("mut_nonfocal_disc", 0)
        mhd = ec.get("mut_held_disc", 0)
        aa = ec.get("attach_add", 0)
        ad = ec.get("attach_del", 0)
        rt = ec.get("reward_term", 0)
        ha = ec.get("has_arg", 0)

        v = np.zeros(ROLE_SIG_DIM, dtype=np.float32)
        if m1 > 0:
            v[8] = m1 / float(tot)
        if m2 > 0:
            v[9] = m2 / float(tot)
        if gm > 0:
            v[6] = 0.9 * (gm / float(tot))
            v[8] = max(v[8], 0.7 * (gm / float(tot)))
        if mf > 0:
            v[0] = 0.7
            v[2] = 0.8
            v[10] = mf / float(tot)
        if mnf > 0:
            v[1] = 0.6
            v[11] = mnf / float(tot)
        if mhd > 0:
            v[1] = max(v[1], 0.5)
            v[5] = max(v[5], 0.6)
            v[11] = max(v[11], mhd / float(tot))
            v[12] = max(v[12], 0.4 * (mhd / float(tot)))
        if aa > 0:
            v[5] = 0.6
            v[12] = aa / float(tot)
        if ad > 0:
            v[5] = 0.6
            v[13] = ad / float(tot)
        if rt > 0:
            v[14] = rt / float(tot)
        if ha > 0:
            v[15] = 0.5

        nrm = float(np.linalg.norm(v))
        if nrm > 1e-8:
            v /= nrm

        # Prioritize dominant observed transition semantics
        if rt > 0 and rt >= max(m1, m2, gm, mf, mnf, mhd, aa, ad):
            role = OP_ROLE_REWARD_TERMINAL
        elif m2 > 0 and m2 >= m1:
            role = OP_ROLE_TRANS_COUPLED
        elif m1 > 0:
            role = OP_ROLE_TRANS_SINGLE
        elif gm > 0 and gm >= max(aa, ad, mnf, mhd):
            role = OP_ROLE_GRAPH_MOVE
        elif mf > 0 and mnf == 0 and mhd == 0:
            role = OP_ROLE_EGO_TURN
        elif mhd > 0 and mhd >= mnf:
            role = OP_ROLE_HELD_MUTATOR
        elif mnf > 0 and mnf >= max(aa, ad):
            role = OP_ROLE_STATE_TOGGLE
        elif aa > 0 and aa >= ad:
            role = OP_ROLE_ATTACH_ADD
        elif ad > 0:
            role = OP_ROLE_ATTACH_DEL
        elif mnf > 0:
            role = OP_ROLE_STATE_TOGGLE
        else:
            role = OP_ROLE_REMOTE_MUTATOR if ha > 0 else OP_ROLE_UNKNOWN

        scope.op_roles[la_act] = RoleSignature(kind="op", role_name=role, vec=v, obs_count=tot)

    def align_role(
        self,
        scope: StreamSymbolTable,
        kind: str,
        target_role_name: str,
        *,
        min_sim: float = 0.80,
    ) -> list[int]:
        """Return all local IDs in `scope` aligned to `target_role_name` (`sim >= 0.80` or exact role match)."""
        proto = self._PROTOTYPES.get(target_role_name)
        if kind == "attr":
            table = scope.attr_roles
        elif kind == "rel":
            table = scope.rel_roles
        else:
            table = scope.op_roles
        out: list[tuple[float, int]] = []
        for lid, rs in table.items():
            if rs.role_name == target_role_name:
                out.append((1.0, lid))
            elif proto is not None:
                sim = _cosine_sim(rs.vec, proto)
                if sim >= min_sim:
                    out.append((sim, lid))
        out.sort(key=lambda t: (-t[0], t[1]))
        return [lid for _, lid in out]

    def get_op_role_name(self, scope: StreamSymbolTable, raw_act: int) -> str:
        la = scope.act_to_local.get(int(raw_act))
        if la is None:
            return OP_ROLE_UNKNOWN
        rs = scope.op_roles.get(la)
        return rs.role_name if rs is not None else OP_ROLE_UNKNOWN

    def get_attachment_rels(self, scope: StreamSymbolTable) -> list[int]:
        entry = self._attach_rel_cache.get(scope.scope_id)
        if entry is not None and entry[0] == id(scope) and entry[1] == scope._rel_roles_ver:
            return entry[2]
        res = self.align_role(scope, "rel", REL_ROLE_ATTACHMENT_DEG1)
        self._attach_rel_cache[scope.scope_id] = (id(scope), scope._rel_roles_ver, res)
        return res

    def get_containment_rels(self, scope: StreamSymbolTable) -> list[int]:
        entry = self._containment_rel_cache.get(scope.scope_id)
        if entry is not None and entry[0] == id(scope) and entry[1] == scope._rel_roles_ver:
            return entry[2]
        res = self.align_role(scope, "rel", REL_ROLE_CONTAINMENT)
        self._containment_rel_cache[scope.scope_id] = (id(scope), scope._rel_roles_ver, res)
        return res

    def get_static_tag_attrs(self, scope: StreamSymbolTable) -> list[int]:
        entry = self._static_tag_cache.get(scope.scope_id)
        if entry is not None and entry[0] == id(scope) and entry[1] == scope._attr_roles_ver:
            return entry[2]
        res = self.align_role(scope, "attr", ATTR_ROLE_STATIC_TAG)
        # Also include any attribute seen on non-focal entities without non-focal mutation
        # (e.g., when raw attr 0 is shared by focal direction and non-focal object type!)
        for la, nf_cnt in sorted(scope.attr_nonfocal_seen.items()):
            if nf_cnt > 0 and scope.attr_nonfocal_mutated.get(la, 0) == 0 and len(scope.attr_vals_seen.get(la, set())) >= 2:
                if la not in res:
                    res.append(la)
        self._static_tag_cache[scope.scope_id] = (id(scope), scope._attr_roles_ver, res)
        return res

    def get_mutable_attrs(self, scope: StreamSymbolTable) -> list[int]:
        entry = self._mutable_cache.get(scope.scope_id)
        if entry is not None and entry[0] == id(scope) and entry[1] == scope._attr_roles_ver:
            return entry[2]
        res = self.align_role(scope, "attr", ATTR_ROLE_MUTABLE_STATE)
        for la, nf_mut in sorted(scope.attr_nonfocal_mutated.items()):
            if nf_mut > 0 and la not in res:
                res.append(la)
        self._mutable_cache[scope.scope_id] = (id(scope), scope._attr_roles_ver, res)
        return res

    def get_ego_cyclic_attrs(self, scope: StreamSymbolTable) -> list[int]:
        entry = self._ego_cyclic_cache.get(scope.scope_id)
        if entry is not None and entry[0] == id(scope) and entry[1] == scope._attr_roles_ver:
            return entry[2]
        res = self.align_role(scope, "attr", ATTR_ROLE_EGO_CYCLIC)
        # Preserve focal-mutated ego-orientation channels even when non-focal entities
        # share the same raw attribute channel for mutable state (e.g., agent_dir & door_state in ch2)!
        for la, f_mut in sorted(scope.attr_focal_mutated.items()):
            if f_mut > 0 and la not in res:
                res.append(la)
        self._ego_cyclic_cache[scope.scope_id] = (id(scope), scope._attr_roles_ver, res)
        return res
