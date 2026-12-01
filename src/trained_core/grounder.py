"""§2.4.2 Pre-Action Prompt Grounding (`grounder.py`).

On terminal reward `r_T > 0`, aligns `prompt_tokens` with `DynamicViews3Core` embeddings
of the PRE-ACTION target state `Z_{T-1}` (preserving pre-pickup coordinates!) and relative
spatial offsets `z_{e^*}^{(coord)}(T-1) - z_{anc}^{(coord)}(T-1)` around relational pivot
tokens (e.g. "left of"). Strictly scrambler-invariant via canonical token/attr indexing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from src.general_core.types import GoalLiteral
from .substrate import OperatorSubstrate, SlotState


@dataclass(frozen=True)
class GroundedPromptCandidate:
    target_entity: int
    verb_kind: str  # "goto" | "pickup"
    goal_literals: tuple[GoalLiteral, ...]
    score: float


class PreActionPromptGrounder:
    """Cross-situational neural+relational prompt grounder operating on pre-action state `Z_{T-1}`."""

    def __init__(self, substrate: OperatorSubstrate) -> None:
        self.substrate = substrate
        # Canonical token ID mapping (scrambler-invariant)
        self.tok_to_canon: dict[int, int] = {}
        # Persistent token alignments:
        # 1. Token -> mean DynamicViews3Core entity embedding (R^d) & count
        self.tok_emb_sum: dict[int, np.ndarray] = {}
        self.tok_emb_cnt: dict[int, int] = {}
        # 2. Token -> canonical attribute value counts: canon_tok -> {(canon_attr, canon_val): (pos, tot)}
        self.tok_attr_pos: dict[int, dict[tuple[int, int], int]] = {}
        self.tok_total: dict[int, int] = {}
        # 3. Token -> verb kind counts ("goto" vs "pickup" + holds rel_id)
        self.tok_verb_counts: dict[int, dict[str, int]] = {}
        self.holds_rel_id: int | None = None
        # 4. Relational pivot tokens: canon_tok -> (mean unit offset vector, count)
        self.pivot_offset_sum: dict[int, np.ndarray] = {}
        self.pivot_offset_cnt: dict[int, int] = {}
        # Episodic state (cleared on episode_reset): tracks failed `(verb_kind, target_entity)` pairs
        self._init_slot: SlotState | None = None
        self._failed_pairs: set[tuple[str, int]] = set()

    def episode_reset(self) -> None:
        self._init_slot = None
        self._failed_pairs.clear()

    def register_initial_state(self, slot: SlotState) -> None:
        if self._init_slot is None:
            self._init_slot = slot

    def mark_target_failed(self, target_entity: int, verb_kind: str = "goto") -> None:
        self._failed_pairs.add((str(verb_kind), int(target_entity)))

    def _canon_tok(self, raw_tok: int) -> int:
        if raw_tok not in self.tok_to_canon:
            self.tok_to_canon[raw_tok] = len(self.tok_to_canon)
        return self.tok_to_canon[raw_tok]

    def _entity_views3_emb(self, slot: SlotState, eid: int) -> np.ndarray:
        z = self.substrate.encode_entity_features(slot, eid)
        embs = self.substrate.embed_entity_live(z)
        v = np.mean([e.numpy() for e in embs], axis=0).astype(np.float32)
        nrm = float(np.linalg.norm(v))
        return (v / nrm) if nrm > 1e-8 else v

    def observe_terminal(
        self,
        prev_slot: SlotState,
        next_slot: SlotState,
        *,
        reward: float,
        done: bool,
    ) -> None:
        """Align `prompt_tokens` with PRE-ACTION target state `Z_{T-1}` on positive terminal reward."""
        if not done or reward <= 0.0 or self.substrate.config.freeze_weights:
            return
        raw_tokens = prev_slot.raw_state.prompt_tokens
        if not raw_tokens or not prev_slot.focal_entities:
            return
        focal = prev_slot.focal_entities[0]
        ctoks = [self._canon_tok(t) for t in raw_tokens]

        # 1. Identify terminal target entity e* and verb kind from (Z_{T-1} -> Z_T)
        added_edges = next_slot.edges - prev_slot.edges
        target_eid: int | None = None
        verb_kind = "goto"
        for s, r, d in added_edges:
            if s == focal:
                target_eid = d
                verb_kind = "pickup"
                self.holds_rel_id = r
                break

        if target_eid is None and next_slot.coord_fibers:
            cf = next_slot.coord_fibers[0]
            fpos = next_slot.z_mean.get(focal, {}).get(cf)
            if fpos is not None:
                best_d = 999.0
                for e in next_slot.entities:
                    if e == focal:
                        continue
                    ep = next_slot.z_mean.get(e, {}).get(cf)
                    if ep is None:
                        continue
                    dist = float(np.linalg.norm(ep - fpos))
                    # Ignore majority background tiles (walls)
                    if dist < best_d and dist <= 1.45:
                        best_d = dist
                        target_eid = e

        if target_eid is None or target_eid not in prev_slot.alive:
            return

        # 2. Extract PRE-ACTION features & DynamicViews3Core embedding of e* in Z_{T-1}!
        e_emb = self._entity_views3_emb(prev_slot, target_eid)
        e_attrs: set[tuple[int, int]] = set()
        for raw_a, raw_v in prev_slot.disc.get(target_eid, {}).items():
            ca = self.substrate.canon_attr(raw_a)
            cv = self.substrate.canon_val(ca, raw_v)
            e_attrs.add((ca, cv))

        # Check for relational structure: if another non-background entity shares exact attrs with e*
        # in Z_{T-1} (e.g., two identical red boxes), learn pivot offset to distinct anchor entity!
        same_attr_distractors = [
            e for e in prev_slot.entities
            if e != focal and e != target_eid and prev_slot.disc.get(e, {}) == prev_slot.disc.get(target_eid, {})
        ]

        # Detect potential pivot split if len(ctoks) >= 4
        pivot_idx: int | None = None
        if len(ctoks) >= 4 and prev_slot.coord_fibers:
            cf = prev_slot.coord_fibers[0]
            t_pos = prev_slot.z_mean.get(target_eid, {}).get(cf)
            if t_pos is not None:
                # Find nearest non-background anchor entity in Z_{T-1} (distinct from distractors)
                sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
                for e in prev_slot.entities:
                    sg = tuple(sorted(prev_slot.disc.get(e, {}).items()))
                    sig_freq[sg] = sig_freq.get(sg, 0) + 1

                best_anc: int | None = None
                best_dist = 999.0
                for e in prev_slot.entities:
                    if e in (focal, target_eid) or e in same_attr_distractors:
                        continue
                    if sig_freq.get(tuple(sorted(prev_slot.disc.get(e, {}).items())), 0) > 4:
                        continue
                    ep = prev_slot.z_mean.get(e, {}).get(cf)
                    if ep is None:
                        continue
                    dist = float(np.linalg.norm(t_pos - ep))
                    if 0.25 < dist < best_dist:
                        best_dist = dist
                        best_anc = e

                if best_anc is not None and (same_attr_distractors or len(ctoks) >= 5):
                    # Identify pivot token as the interior token with lowest target-attr association
                    best_p_idx = len(ctoks) // 2
                    min_assoc = 1e9
                    for idx in range(1, len(ctoks) - 1):
                        tk = ctoks[idx]
                        assoc = max(self.tok_attr_pos.get(tk, {}).values(), default=0) / max(1, self.tok_total.get(tk, 1))
                        if assoc < min_assoc:
                            min_assoc = assoc
                            best_p_idx = idx
                    pivot_idx = best_p_idx
                    anc_pos = prev_slot.z_mean[best_anc][cf]
                    # PRE-ACTION relative offset z_{e^*}(T-1) - z_{anc}(T-1)!
                    rel_off = (t_pos - anc_pos).astype(np.float64)
                    nrm = float(np.linalg.norm(rel_off))
                    if nrm > 1e-6:
                        unit_off = rel_off / nrm
                        ptk = ctoks[pivot_idx]
                        if ptk not in self.pivot_offset_sum:
                            self.pivot_offset_sum[ptk] = np.zeros_like(unit_off)
                        self.pivot_offset_sum[ptk] = self.pivot_offset_sum[ptk] + unit_off
                        self.pivot_offset_cnt[ptk] = self.pivot_offset_cnt.get(ptk, 0) + 1

        # Update unary token alignments ONLY on left span (before pivot) so anchor tokens aren't polluted!
        target_span = ctoks[:pivot_idx] if pivot_idx is not None else ctoks
        for tk in target_span:
            self.tok_total[tk] = self.tok_total.get(tk, 0) + 1
            if tk not in self.tok_emb_sum:
                self.tok_emb_sum[tk] = np.zeros_like(e_emb)
            self.tok_emb_sum[tk] = self.tok_emb_sum[tk] + e_emb
            self.tok_emb_cnt[tk] = self.tok_emb_cnt.get(tk, 0) + 1
            ad = self.tok_attr_pos.setdefault(tk, {})
            for pair in e_attrs:
                ad[pair] = ad.get(pair, 0) + 1
            vd = self.tok_verb_counts.setdefault(tk, {})
            vd[verb_kind] = vd.get(verb_kind, 0) + 1

    def compile_prompt(self, slot: SlotState) -> list[GroundedPromptCandidate]:
        """Score candidate target entities in `slot` strictly via learned embeddings, attrs & pivot offsets."""
        if self.substrate.config.freeze_weights or not slot.raw_state.prompt_tokens or not slot.focal_entities:
            return []
        focal = slot.focal_entities[0]
        ctoks = [self._canon_tok(t) for t in slot.raw_state.prompt_tokens]

        # Infer holds_rel_id from trained substrate struct_edge modes if not yet seen on a terminal pickup
        if self.holds_rel_id is None:
            for sl in self.substrate.slots.values():
                if sl.kind == "action_mode" and sl.effect_kind == "struct_edge" and sl.pres_del and sl.add_rels:
                    self.holds_rel_id = sl.add_rels[0]
                    break

        # Determine verb scores from learned token-verb statistics
        v_scores = {"goto": 0.0, "pickup": 0.0}
        for tk in ctoks:
            vd = self.tok_verb_counts.get(tk)
            if not vd:
                continue
            tot = sum(vd.values())
            for vk in ("goto", "pickup"):
                p = vd.get(vk, 0) / max(1, tot)
                if p > 0.65:
                    v_scores[vk] += p - 0.5
        verb_order = ["pickup", "goto"] if (v_scores["pickup"] > v_scores["goto"]) else ["goto", "pickup"]
        if self.holds_rel_id is None:
            verb_order = ["goto"]

        # Detect known relational pivot token in prompt
        pivot_idx: int | None = None
        for idx, tk in enumerate(ctoks):
            if self.pivot_offset_cnt.get(tk, 0) >= 1 and 0 < idx < len(ctoks) - 1:
                pivot_idx = idx
                break

        left_toks = ctoks[:pivot_idx] if pivot_idx is not None else ctoks
        right_toks = ctoks[pivot_idx + 1 :] if pivot_idx is not None else []

        # Collect candidate non-background entities
        sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
        for e in slot.entities:
            sg = tuple(sorted(slot.disc.get(e, {}).items()))
            sig_freq[sg] = sig_freq.get(sg, 0) + 1

        cands: list[int] = []
        for e in slot.entities:
            if e == focal:
                continue
            if slot.coord_fibers and sig_freq.get(tuple(sorted(slot.disc.get(e, {}).items())), 0) > 4:
                continue
            if slot.coord_fibers and slot.pres.get(e, {}).get(slot.coord_fibers[0], 0.0) < 0.5:
                continue
            cands.append(e)

        if not cands:
            return []

        def unary_score(eid: int, toks: list[int]) -> float:
            e_emb = self._entity_views3_emb(slot, eid)
            e_attrs = {
                (self.substrate.canon_attr(a), self.substrate.canon_val(self.substrate.canon_attr(a), v))
                for a, v in slot.disc.get(eid, {}).items()
            }
            sc = 0.0
            for tk in toks:
                cnt = self.tok_emb_cnt.get(tk, 0)
                if cnt == 0:
                    continue
                proto = self.tok_emb_sum[tk] / float(cnt)
                pn = float(np.linalg.norm(proto))
                if pn > 1e-8:
                    sc += 0.5 * float(np.dot(e_emb, proto / pn))
                ad = self.tok_attr_pos.get(tk, {})
                tot = max(1, self.tok_total.get(tk, 1))
                for pair, pcnt in ad.items():
                    conf = pcnt / float(tot)
                    if conf >= 0.70:
                        sc += (1.5 * conf) if pair in e_attrs else (-1.0 * conf)
            return sc

        anchor_eid: int | None = None
        pivot_unit: np.ndarray | None = None
        if pivot_idx is not None and right_toks and slot.coord_fibers:
            anchor_eid = max(cands, key=lambda e: unary_score(e, right_toks))
            ptk = ctoks[pivot_idx]
            psum = self.pivot_offset_sum[ptk]
            pn = float(np.linalg.norm(psum))
            if pn > 1e-8:
                pivot_unit = psum / pn

        results: list[GroundedPromptCandidate] = []
        cf = slot.coord_fibers[0] if slot.coord_fibers else None
        for v_rank, vk in enumerate(verb_order):
            v_bonus = 2.0 * v_scores[vk] - 0.5 * v_rank
            for e in cands:
                if (vk, e) in self._failed_pairs:
                    continue
                sc = unary_score(e, left_toks) + v_bonus
                if pivot_unit is not None and anchor_eid is not None and e != anchor_eid and cf is not None:
                    ep = slot.z_mean.get(e, {}).get(cf)
                    ap = slot.z_mean.get(anchor_eid, {}).get(cf)
                    if ep is not None and ap is not None:
                        diff = ep - ap
                        dn = float(np.linalg.norm(diff))
                        if dn > 1e-6:
                            cos_rel = float(np.dot(diff / dn, pivot_unit))
                            sc += 3.0 * cos_rel - 0.15 * dn

                if vk == "pickup" and self.holds_rel_id is not None:
                    gl = (GoalLiteral("edge_present", focal, self.holds_rel_id, e, dst_is_entity=True),)
                elif cf is not None and e in slot.z_mean and cf in slot.z_mean[e]:
                    ep = slot.z_mean[e][cf]
                    gl = (GoalLiteral("cont_target", focal, cf, tuple(float(x) for x in ep)),)
                else:
                    continue
                results.append(GroundedPromptCandidate(e, vk, gl, float(sc)))

        results.sort(key=lambda c: (-c.score, c.target_entity))
        return results

    def to_persistent_dict(self) -> dict[str, Any]:
        return {
            "tok_to_canon": {str(k): v for k, v in self.tok_to_canon.items()},
            "tok_emb_sum": {str(k): v.tolist() for k, v in self.tok_emb_sum.items()},
            "tok_emb_cnt": {str(k): v for k, v in self.tok_emb_cnt.items()},
            "tok_attr_pos": {str(k): [[a, v, c] for (a, v), c in d.items()] for k, d in self.tok_attr_pos.items()},
            "tok_total": {str(k): v for k, v in self.tok_total.items()},
            "tok_verb_counts": {str(k): dict(v) for k, v in self.tok_verb_counts.items()},
            "holds_rel_id": self.holds_rel_id,
            "pivot_offset_sum": {str(k): v.tolist() for k, v in self.pivot_offset_sum.items()},
            "pivot_offset_cnt": {str(k): v for k, v in self.pivot_offset_cnt.items()},
        }

    def load_persistent_dict(self, data: dict[str, Any]) -> None:
        self.tok_to_canon = {int(k): int(v) for k, v in data.get("tok_to_canon", {}).items()}
        self.tok_emb_sum = {int(k): np.asarray(v, dtype=np.float32) for k, v in data.get("tok_emb_sum", {}).items()}
        self.tok_emb_cnt = {int(k): int(v) for k, v in data.get("tok_emb_cnt", {}).items()}
        self.tok_attr_pos = {
            int(k): {(int(a), int(v)): int(c) for a, v, c in rows}
            for k, rows in data.get("tok_attr_pos", {}).items()
        }
        self.tok_total = {int(k): int(v) for k, v in data.get("tok_total", {}).items()}
        self.tok_verb_counts = {int(k): {str(vk): int(vc) for vk, vc in d.items()} for k, d in data.get("tok_verb_counts", {}).items()}
        self.holds_rel_id = data.get("holds_rel_id")
        self.pivot_offset_sum = {int(k): np.asarray(v, dtype=np.float64) for k, v in data.get("pivot_offset_sum", {}).items()}
        self.pivot_offset_cnt = {int(k): int(v) for k, v in data.get("pivot_offset_cnt", {}).items()}
        self.episode_reset()
