"""Scoped Cross-Situational Prompt Grounder (`grounder.py`).

Implements §2.6.3 of `docs/phase-i1-design.md` (Siskind 1996; Fazly et al. 2010):
  - Strictly scoped per `StreamScopeDetector` scope so disjoint/recycled prompt token IDs
    across continual domains never collide.
  - Zero hardcoded verb or color vocabularies: learns attribute PMI/lift, terminal effect
    signatures (`adjacent`, `pres_del`, `edge_add:r`, `disc_change:a:v`), Rayleigh-concentrated
    egocentric directions in the agent's initial pose frame `Z_0` (lazily resolved via the
    latest learned `facing_delta_by_ego`!), and allocentric relational pivot offsets.
  - Resolves `GoalLiteral`s over both observed relations and invented predicates `V_pred(t)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from src.general_core.types import GoalLiteral
from .role_aligner import StreamSymbolTable, VIRTUAL_PRES_ATTACH_REL
from .substrate import BeliefSlotState, PhaseISubstrate


@dataclass(frozen=True)
class GroundedPromptCandidate:
    target_entity: int
    effect_key: str  # "adjacent" | "pres_del" | "edge_add:<lr>" | "disc_change:<la>:<lv>"
    goal_literals: tuple[GoalLiteral, ...]
    adjacent_only: bool
    require_facing: bool
    score: float


@dataclass
class _ScopeGroundingTable:
    tok_attr_pos: dict[int, dict[tuple[int, int], int]] = field(default_factory=dict)
    tok_attr_neg: dict[int, dict[tuple[int, int], int]] = field(default_factory=dict)
    tok_total: dict[int, int] = field(default_factory=dict)
    attr_totals: dict[tuple[int, int], int] = field(default_factory=dict)
    total_terminals: int = 0
    tok_effect_counts: dict[int, dict[str, int]] = field(default_factory=dict)
    effect_totals: dict[str, int] = field(default_factory=dict)
    ego_dir_sum: dict[int, list[float]] = field(default_factory=dict)
    ego_dir_cnt: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tok_attr_pos": {str(t): {f"{a}:{v}": c for (a, v), c in d.items()} for t, d in self.tok_attr_pos.items()},
            "tok_attr_neg": {str(t): {f"{a}:{v}": c for (a, v), c in d.items()} for t, d in self.tok_attr_neg.items()},
            "tok_total": {str(t): int(c) for t, c in self.tok_total.items()},
            "attr_totals": {f"{a}:{v}": int(c) for (a, v), c in self.attr_totals.items()},
            "total_terminals": int(self.total_terminals),
            "tok_effect_counts": {str(t): dict(d) for t, d in self.tok_effect_counts.items()},
            "effect_totals": dict(self.effect_totals),
            "ego_dir_sum": {str(t): [round(float(x), 4) for x in v] for t, v in self.ego_dir_sum.items()},
            "ego_dir_cnt": {str(t): int(c) for t, c in self.ego_dir_cnt.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_ScopeGroundingTable":
        def _parse_av(m: dict[str, Any]) -> dict[tuple[int, int], int]:
            out: dict[tuple[int, int], int] = {}
            for k, c in m.items():
                a, v = k.split(":")
                out[(int(a), int(v))] = int(c)
            return out

        return cls(
            tok_attr_pos={int(t): _parse_av(m) for t, m in d.get("tok_attr_pos", {}).items()},
            tok_attr_neg={int(t): _parse_av(m) for t, m in d.get("tok_attr_neg", {}).items()},
            tok_total={int(t): int(c) for t, c in d.get("tok_total", {}).items()},
            attr_totals=_parse_av(d.get("attr_totals", {})),
            total_terminals=int(d.get("total_terminals", 0)),
            tok_effect_counts={int(t): {str(ek): int(ev) for ek, ev in m.items()} for t, m in d.get("tok_effect_counts", {}).items()},
            effect_totals={str(k): int(v) for k, v in d.get("effect_totals", {}).items()},
            ego_dir_sum={int(t): [float(x) for x in v] for t, v in d.get("ego_dir_sum", {}).items()},
            ego_dir_cnt={int(t): int(c) for t, c in d.get("ego_dir_cnt", {}).items()},
        )


class CrossSituationalPromptGrounder:
    """Per-scope cross-situational word & egocentric direction grounder (§2.6.3)."""

    def __init__(self, substrate: PhaseISubstrate) -> None:
        self.substrate = substrate
        self.tables: dict[int, _ScopeGroundingTable] = {}  # scope_id -> table

        # Ephemeral episodic state
        self._init_focal_pos: np.ndarray | None = None
        self._init_focal_disc: dict[int, int] = {}
        self._init_ent_pos: dict[int, np.ndarray] = {}
        self._failed_pairs: set[tuple[str, int]] = set()

    def episode_reset(self) -> None:
        self._init_focal_pos = None
        self._init_focal_disc = {}
        self._init_ent_pos.clear()
        self._failed_pairs.clear()

    def _table(self, scope_id: int) -> _ScopeGroundingTable:
        if scope_id not in self.tables:
            self.tables[scope_id] = _ScopeGroundingTable()
        return self.tables[scope_id]

    def register_initial_state(self, slot: BeliefSlotState) -> None:
        if self._init_focal_pos is not None or not slot.focal_entities or not slot.coord_fibers:
            return
        focal = slot.focal_entities[0]
        cf0 = slot.coord_fibers[0]
        fp = slot.z_mean.get(focal, {}).get(cf0)
        if fp is not None:
            self._init_focal_pos = fp.copy()
            self._init_focal_disc = dict(slot.disc.get(focal, {}))
            for e in slot.entities:
                ep = slot.z_mean.get(e, {}).get(cf0)
                if ep is not None:
                    self._init_ent_pos[e] = ep.copy()

    def _resolve_init_fwd(self, scope: StreamSymbolTable) -> np.ndarray:
        """Lazily resolve initial forward direction from LATEST learned `facing_delta_by_ego`!"""
        fd = self.substrate.get_facing_delta_for_disc(scope, self._init_focal_disc)
        if fd is not None and len(fd) >= 2 and float(np.linalg.norm(fd[:2])) > 0.2:
            return (fd[:2] / float(np.linalg.norm(fd[:2]))).astype(np.float64)
        return np.array([1.0, 0.0], dtype=np.float64)

    def _ego_unit_vec(self, scope: StreamSymbolTable, target_ent: int, slot: BeliefSlotState) -> np.ndarray | None:
        if self._init_focal_pos is None:
            return None
        tpos = self._init_ent_pos.get(target_ent)
        if tpos is None and slot.coord_fibers:
            tpos = slot.z_mean.get(target_ent, {}).get(slot.coord_fibers[0])
        if tpos is None or len(tpos) < 2 or len(self._init_focal_pos) < 2:
            return None
        diff = (tpos[:2] - self._init_focal_pos[:2]).astype(np.float64)
        nrm = float(np.linalg.norm(diff))
        if nrm < 1e-6:
            return None
        u = diff / nrm
        fwd = self._resolve_init_fwd(scope)
        right = np.array([-fwd[1], fwd[0]], dtype=np.float64)
        return np.array([float(np.dot(u, fwd)), float(np.dot(u, right))], dtype=np.float64)

    def _candidate_entities(self, slot: BeliefSlotState, scope: StreamSymbolTable, focal: int) -> list[int]:
        """Exclude majority background/wall signatures without hardcoded `sig_freq > 4`."""
        sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
        for e in slot.entities:
            if e == focal:
                continue
            s = self.substrate.entity_local_sig(slot, scope, e)
            sig_freq[s] = sig_freq.get(s, 0) + 1
        n_nonf = max(1, len(slot.entities) - (1 if focal in slot.entities else 0))
        blocked = self.substrate.blocked_move_sigs.get(scope.scope_id, set())
        out = []
        for e in slot.entities:
            if e == focal:
                continue
            s = self.substrate.entity_local_sig(slot, scope, e)
            # Exclude dominant static background/wall tiles (> 40% of entities)
            if sig_freq.get(s, 0) / float(n_nonf) > 0.40 and sig_freq.get(s, 0) >= 6:
                continue
            if s in blocked and sig_freq.get(s, 0) >= 5:
                continue
            out.append(e)
        return out if out else [e for e in slot.entities if e != focal]

    def mark_target_failed(
        self,
        target_entity: int,
        effect_key: str,
        slot: BeliefSlotState,
        scope: StreamSymbolTable,
    ) -> None:
        self._failed_pairs.add((effect_key, int(target_entity)))
        if self.substrate.config.freeze_weights or not slot.raw_state.prompt_tokens:
            return
        tbl = self._table(scope.scope_id)
        focal = slot.focal_entities[0] if slot.focal_entities else -1
        t_disc = slot.disc.get(target_entity, {})
        has_twin = any(e != focal and e != target_entity and slot.disc.get(e, {}) == t_disc for e in slot.entities)
        ctoks = [scope.local_tok(t) for t in slot.raw_state.prompt_tokens]
        if not has_twin:
            pairs = {
                (scope.local_attr(a), scope.local_val(scope.local_attr(a), v))
                for a, v in t_disc.items()
            }
            for tk in set(ctoks):
                nd = tbl.tok_attr_neg.setdefault(tk, {})
                for p in pairs:
                    nd[p] = nd.get(p, 0) + 1
        else:
            # Failed on identical-attribute spatial twin -> contrastive negative egocentric direction!
            # Guard until total_terminals >= 2 so ubiquitous verb tokens ("pick", "up", "the")
            # are filtered by frequency (> 0.65) before accumulating direction vectors.
            u_ego = self._ego_unit_vec(scope, target_entity, slot)
            if u_ego is not None and tbl.total_terminals >= 2:
                n_term = tbl.total_terminals
                for tk in set(ctoks):
                    tot_tk = tbl.tok_total.get(tk, 0)
                    if tot_tk / float(n_term) > 0.65:
                        continue
                    vsum = tbl.ego_dir_sum.setdefault(tk, [0.0, 0.0])
                    vsum[0] -= float(u_ego[0])
                    vsum[1] -= float(u_ego[1])
                    tbl.ego_dir_cnt[tk] = tbl.ego_dir_cnt.get(tk, 0) + 1

    def observe_terminal(
        self,
        prev_slot: BeliefSlotState,
        next_slot: BeliefSlotState,
        scope: StreamSymbolTable,
        *,
        reward: float,
        done: bool,
    ) -> None:
        if self.substrate.config.freeze_weights or not done or reward <= 0.0:
            return
        if not prev_slot.raw_state.prompt_tokens:
            return
        tbl = self._table(scope.scope_id)
        ctoks = [scope.local_tok(t) for t in prev_slot.raw_state.prompt_tokens]
        focal = prev_slot.focal_entities[0] if prev_slot.focal_entities else -1
        cf0 = prev_slot.coord_fibers[0] if prev_slot.coord_fibers else -1

        # Identify which target entity & terminal effect caused success
        target_ent = -1
        effect_key = "adjacent"
        # 1. Presence deletion (pickup!)
        if cf0 >= 0:
            for e in prev_slot.entities:
                if e == focal:
                    continue
                if prev_slot.pres.get(e, {}).get(cf0, 0.0) > 0.5 and next_slot.pres.get(e, {}).get(cf0, 0.0) < 0.5:
                    target_ent = e
                    effect_key = "pres_del"
                    break
        # 2. Added edge
        if target_ent < 0:
            added = sorted(next_slot.base_edges - prev_slot.base_edges)
            if added:
                s, raw_r, d = added[0]
                target_ent = d if d != focal else s
                effect_key = f"edge_add:{scope.local_rel(raw_r)}"
        # 3. Non-focal discrete change
        if target_ent < 0:
            for e in prev_slot.entities:
                if e == focal:
                    continue
                pd = prev_slot.disc.get(e, {})
                nd = next_slot.disc.get(e, {})
                for a, nv in nd.items():
                    if pd.get(a) != nv:
                        la = scope.local_attr(a)
                        lv = scope.local_val(la, nv)
                        target_ent = e
                        effect_key = f"disc_change:{la}:{lv}"
                        break
                if target_ent >= 0:
                    break
        # 4. Adjacent & facing entity at terminal step
        if target_ent < 0 and cf0 >= 0 and focal >= 0:
            v_front = self.substrate.resolve_front_entity(next_slot, scope)
            if v_front is not None:
                target_ent = v_front
                effect_key = "adjacent"
            else:
                fpos = next_slot.z_mean.get(focal, {}).get(cf0)
                if fpos is not None:
                    best_d = 1.6
                    for e in self._candidate_entities(next_slot, scope, focal):
                        ep = next_slot.z_mean.get(e, {}).get(cf0)
                        if ep is not None:
                            d = float(np.linalg.norm(ep - fpos))
                            if d < best_d:
                                best_d = d
                                target_ent = e
                                effect_key = "adjacent"

        if target_ent < 0:
            return

        tbl.total_terminals += 1
        tbl.effect_totals[effect_key] = tbl.effect_totals.get(effect_key, 0) + 1
        t_pairs = {
            (scope.local_attr(a), scope.local_val(scope.local_attr(a), v))
            for a, v in prev_slot.disc.get(target_ent, {}).items()
        }
        for pair in t_pairs:
            tbl.attr_totals[pair] = tbl.attr_totals.get(pair, 0) + 1

        u_ego = self._ego_unit_vec(scope, target_ent, prev_slot)
        for tk in set(ctoks):
            tbl.tok_total[tk] = tbl.tok_total.get(tk, 0) + 1
            ad = tbl.tok_attr_pos.setdefault(tk, {})
            for pair in t_pairs:
                ad[pair] = ad.get(pair, 0) + 1
            ed = tbl.tok_effect_counts.setdefault(tk, {})
            ed[effect_key] = ed.get(effect_key, 0) + 1
            if u_ego is not None:
                vsum = tbl.ego_dir_sum.setdefault(tk, [0.0, 0.0])
                vsum[0] += float(u_ego[0])
                vsum[1] += float(u_ego[1])
                tbl.ego_dir_cnt[tk] = tbl.ego_dir_cnt.get(tk, 0) + 1

    def compile_prompt(
        self,
        slot: BeliefSlotState,
        scope: StreamSymbolTable,
    ) -> list[GroundedPromptCandidate]:
        """Rank candidate `(target_entity, effect_key, GoalLiteral)` tuples for prompt tokens."""
        if not slot.raw_state.prompt_tokens:
            return []
        self.register_initial_state(slot)
        tbl = self._table(scope.scope_id)
        focal = slot.focal_entities[0] if slot.focal_entities else -1
        cf0 = slot.coord_fibers[0] if slot.coord_fibers else -1
        ctoks = [scope.local_tok(t, freeze=True) for t in slot.raw_state.prompt_tokens]
        ctoks = [t for t in ctoks if t >= 0]

        cands_ents = self._candidate_entities(slot, scope, focal)
        if not cands_ents:
            return []

        # 1. Infer desired effect_key from learned token-effect counts (NO hardcoded verbs!)
        eff_scores: dict[str, float] = {}
        n_term = max(1, tbl.total_terminals)
        for ek, etot in tbl.effect_totals.items():
            base = etot / float(n_term)
            sc = base
            for tk in set(ctoks):
                tot_tk = max(1, tbl.tok_total.get(tk, 0))
                cnt = tbl.tok_effect_counts.get(tk, {}).get(ek, 0)
                conf = cnt / float(tot_tk)
                sc += max(0.0, conf - base)
            eff_scores[ek] = sc
        if eff_scores:
            best_eff = max(eff_scores.items(), key=lambda kv: kv[1])[0]
        else:
            # Cold-start: prefer pres_del if an ATTACH_ADD operator with pres_change < 0 is learned, else adjacent
            has_pickup = any(
                sl.scope_id == scope.scope_id and sl.effect_kind == "struct_edge" and sl.pres_change < 0
                for sl in self.substrate.slots.values()
            )
            best_eff = "pres_del" if has_pickup else "adjacent"

        # 2. Score each candidate entity by attribute PMI/lift + Rayleigh-concentrated egocentric direction!
        ranked: list[GroundedPromptCandidate] = []
        has_turns = bool(self.substrate.role_aligner.get_ego_cyclic_attrs(scope))

        for e in cands_ents:
            if (best_eff, e) in self._failed_pairs:
                continue
            e_pairs = {
                (scope.attr_to_local.get(int(a), -1), scope.val_to_local.get(scope.attr_to_local.get(int(a), -1), {}).get(int(v), -1))
                for a, v in slot.disc.get(e, {}).items()
            }
            attr_sc = 0.0
            for tk in set(ctoks):
                tot_tk = tbl.tok_total.get(tk, 0)
                if tot_tk == 0:
                    continue
                ad = tbl.tok_attr_pos.get(tk, {})
                nd = tbl.tok_attr_neg.get(tk, {})
                # Check best attribute associated with token `tk`
                best_pair = None
                best_lift = 0.0
                for pair, pcnt in ad.items():
                    conf = pcnt / float(tot_tk + nd.get(pair, 0))
                    base = tbl.attr_totals.get(pair, 0) / float(n_term)
                    lift = conf - base
                    if conf >= 0.55 and lift > best_lift:
                        best_lift = lift
                        best_pair = pair
                if best_pair is not None and best_lift >= 0.15:
                    if best_pair in e_pairs:
                        attr_sc += 2.0 * best_lift
                    else:
                        attr_sc -= 2.0 * best_lift

            # Rayleigh-concentrated egocentric directional alignment in Z_0
            dir_sc = 0.0
            u_ego = self._ego_unit_vec(scope, e, slot)
            if u_ego is not None:
                for tk in set(ctoks):
                    cnt = tbl.ego_dir_cnt.get(tk, 0)
                    if cnt < 1:
                        continue
                    vs = tbl.ego_dir_sum.get(tk, [0.0, 0.0])
                    vvec = np.asarray(vs, dtype=np.float64)
                    R = float(np.linalg.norm(vvec)) / float(cnt)
                    if R >= 0.35:
                        mean_dir = vvec / max(1e-8, float(np.linalg.norm(vvec)))
                        dir_sc += 1.5 * R * float(np.dot(u_ego, mean_dir))

            # Compile GoalLiteral
            gl: tuple[GoalLiteral, ...] = ()
            adj_only = False
            req_face = False
            if best_eff == "pres_del" and cf0 >= 0:
                gl = (GoalLiteral(kind="edge_present", src=focal, key=VIRTUAL_PRES_ATTACH_REL, target=e, dst_is_entity=True),)
            elif best_eff.startswith("edge_add:"):
                lr = int(best_eff.split(":")[1])
                rr = scope.raw_rel_for_local(lr)
                if rr is not None:
                    gl = (GoalLiteral(kind="edge_present", src=focal, key=rr, target=e, dst_is_entity=True),)
            elif best_eff.startswith("disc_change:"):
                parts = best_eff.split(":")
                la, lv = int(parts[1]), int(parts[2])
                ra = scope.raw_attr_for_local(la)
                rv = next((k for k, v in scope.val_to_local.get(la, {}).items() if v == lv), None)
                if ra is not None and rv is not None:
                    gl = (GoalLiteral(kind="disc_eq", src=e, key=ra, target=rv, dst_is_entity=False),)
            if not gl and cf0 >= 0:
                ep = slot.z_mean.get(e, {}).get(cf0)
                if ep is not None:
                    gl = (GoalLiteral(kind="cont_target", src=focal, key=cf0, target=tuple(float(x) for x in ep), dst_is_entity=True),)
                    adj_only = True
                    req_face = has_turns

            if gl:
                ranked.append(
                    GroundedPromptCandidate(
                        target_entity=e,
                        effect_key=best_eff,
                        goal_literals=gl,
                        adjacent_only=adj_only,
                        require_facing=req_face,
                        score=attr_sc + dir_sc,
                    )
                )

        ranked.sort(key=lambda c: (-c.score, c.target_entity))
        return ranked

    def to_dict(self) -> dict[str, Any]:
        return {"tables": {str(k): v.to_dict() for k, v in sorted(self.tables.items())}}

    def load_dict(self, d: dict[str, Any]) -> None:
        self.tables = {int(k): _ScopeGroundingTable.from_dict(v) for k, v in d.get("tables", {}).items()}
        self.episode_reset()
