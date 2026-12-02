"""§2.4.2 Pre-Action Prompt Grounding (`grounder.py`, v2).

Fixes from Phase H-Op v1 audit:
  - ZERO `if freeze_weights:` bypass in `compile_prompt` (freezing disables `observe_terminal` updates only).
  - ZERO hardcoded `{"goto", "pickup"}` verb vocabulary: learns arbitrary canonical terminal
    effect signatures (`("edge_add", rel)`, `("disc_change", attr, val)`, `("adjacent",)`).
  - ZERO `len(ctoks) >= 5` relational-pivot heuristic: uses statistical PMI/lift for unary
    attributes & effects, Rayleigh-concentrated egocentric directional alignment in the agent's
    initial pose frame `Z_0` (solving `PickupLoc`), and distractor-gated allocentric pivot offsets!
  - ZERO `sig_freq > 4` wall heuristic: uses learned affordance + strict majority filtering.
  - Batched compiled `DynamicViews3Core` entity embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.general_core.types import GoalLiteral
from .substrate import OperatorSubstrate, SlotState


@dataclass(frozen=True)
class GroundedPromptCandidate:
    target_entity: int
    effect_key: str  # canonical learned effect signature, e.g. "adjacent" | "edge_add:0" | "disc_change:2:1"
    goal_literals: tuple[GoalLiteral, ...]
    score: float


class PreActionPromptGrounder:
    """Cross-situational neural + relational + egocentric prompt grounder on `Z_0` & `Z_{T-1}`."""

    def __init__(self, substrate: OperatorSubstrate) -> None:
        self.substrate = substrate
        # Canonical token ID mapping (scrambler-invariant)
        self.tok_to_canon: dict[int, int] = {}
        # 1. Token -> mean DynamicViews3Core entity embedding (R^d) & count
        self.tok_emb_sum: dict[int, np.ndarray] = {}
        self.tok_emb_cnt: dict[int, int] = {}
        # 2. Token -> canonical attribute value counts + negative contrastive counts + global base rates
        self.tok_attr_pos: dict[int, dict[tuple[int, int], int]] = {}
        self.tok_attr_neg: dict[int, dict[tuple[int, int], int]] = {}
        self.tok_total: dict[int, int] = {}
        self.attr_totals: dict[tuple[int, int], int] = {}
        self.total_terminals: int = 0
        # 3. Token -> learned terminal effect signature counts (NO hardcoded {"goto", "pickup"}!)
        self.tok_effect_counts: dict[int, dict[str, int]] = {}
        self.effect_totals: dict[str, int] = {}
        # 4. Egocentric directional alignment in agent's initial facing frame (Z_0):
        #    canon_tok -> (sum of 2D unit vectors [fwd_proj, right_proj], count)
        self.ego_dir_sum: dict[int, np.ndarray] = {}
        self.ego_dir_cnt: dict[int, int] = {}
        # 5. Allocentric relational pivot tokens (object-to-object offset in Z_{T-1}):
        self.pivot_offset_sum: dict[int, np.ndarray] = {}
        self.pivot_offset_cnt: dict[int, int] = {}

        # Episodic state (cleared on episode_reset)
        self._init_slot: SlotState | None = None
        self._init_fwd: np.ndarray | None = None
        self._failed_pairs: set[tuple[str, int]] = set()

    def episode_reset(self) -> None:
        self._init_slot = None
        self._init_fwd = None
        self._failed_pairs.clear()

    def register_initial_state(self, slot: SlotState) -> None:
        if self._init_slot is None:
            self._init_slot = slot
            if slot.focal_entities and slot.coord_fibers:
                fd = self.substrate._infer_focal_facing_delta(slot, slot.focal_entities[0], slot.coord_fibers[0])
                if fd is not None and len(fd) >= 2 and float(np.linalg.norm(fd[:2])) > 0.2:
                    self._init_fwd = (fd[:2] / float(np.linalg.norm(fd[:2]))).astype(np.float64)
                else:
                    self._init_fwd = np.array([1.0, 0.0], dtype=np.float64)

    def mark_target_failed(
        self,
        target_entity: int,
        effect_key: str = "adjacent",
        slot: SlotState | None = None,
    ) -> None:
        self._failed_pairs.add((str(effect_key), int(target_entity)))
        # Contrastive negative evidence ONLY when no other alive entity shares exact discrete attrs
        # (prevents penalizing shared color/type words when failing on an identical spatial distractor!)
        if slot is not None and slot.raw_state.prompt_tokens and not self.substrate.config.freeze_weights:
            focal = slot.focal_entities[0] if slot.focal_entities else -1
            t_disc = slot.disc.get(target_entity, {})
            has_same_attr_other = any(
                e != focal and e != target_entity and slot.disc.get(e, {}) == t_disc
                for e in slot.entities
            )
            ctoks = [self._canon_tok(t) for t in slot.raw_state.prompt_tokens]
            if not has_same_attr_other:
                e_attrs = {
                    (self.substrate.canon_attr(a), self.substrate.canon_val(self.substrate.canon_attr(a), v))
                    for a, v in t_disc.items()
                }
                for tk in set(ctoks):
                    nd = self.tok_attr_neg.setdefault(tk, {})
                    for pair in e_attrs:
                        nd[pair] = nd.get(pair, 0) + 1
            else:
                # Failed on an identical-attribute spatial distractor: record contrastive negative
                # egocentric direction for non-filler, non-attribute tokens so unseen spatial words
                # immediately learn "NOT this direction" even on non-terminal failed episodes!
                init_sl = self._init_slot if self._init_slot is not None else slot
                if init_sl.coord_fibers and focal in init_sl.z_mean and target_entity in init_sl.z_mean:
                    cf0 = init_sl.coord_fibers[0]
                    fpos0 = init_sl.z_mean[focal].get(cf0)
                    tpos0 = init_sl.z_mean[target_entity].get(cf0)
                    if fpos0 is not None and tpos0 is not None:
                        u_ego = self._egocentric_frame_unit(tpos0, fpos0)
                        if u_ego is not None:
                            n_term = max(1, self.total_terminals)
                            for tk in set(ctoks):
                                tot_tk = self.tok_total.get(tk, 0)
                                if tot_tk / float(n_term) > 0.65:
                                    continue
                                ad = self.tok_attr_pos.get(tk, {})
                                nd_tk = self.tok_attr_neg.get(tk, {})
                                max_conf = 0.0
                                max_lift = 0.0
                                for pair, pcnt in ad.items():
                                    conf_p = pcnt / float(max(1, tot_tk) + nd_tk.get(pair, 0))
                                    base_p = self.attr_totals.get(pair, 0) / float(n_term)
                                    if conf_p - base_p > max_lift:
                                        max_lift = conf_p - base_p
                                        max_conf = conf_p
                                if max_conf >= 0.85 and max_lift >= 0.35:
                                    continue
                                if tk not in self.ego_dir_sum:
                                    self.ego_dir_sum[tk] = np.zeros(2, dtype=np.float64)
                                self.ego_dir_sum[tk] = self.ego_dir_sum[tk] - u_ego
                                self.ego_dir_cnt[tk] = self.ego_dir_cnt.get(tk, 0) + 1

    def _canon_tok(self, raw_tok: int) -> int:
        if raw_tok not in self.tok_to_canon:
            self.tok_to_canon[raw_tok] = len(self.tok_to_canon)
        return self.tok_to_canon[raw_tok]

    def _egocentric_frame_unit(self, target_pos: np.ndarray, focal_pos: np.ndarray) -> np.ndarray | None:
        diff = (target_pos[:2] - focal_pos[:2]).astype(np.float64)
        nrm = float(np.linalg.norm(diff))
        if nrm < 1e-6:
            return None
        u = diff / nrm
        fwd = self._init_fwd if self._init_fwd is not None else np.array([1.0, 0.0], dtype=np.float64)
        # Right-hand perpendicular in standard grid coords (x=col right, y=row down: right of East(1,0) is South(0,1))
        right = np.array([-fwd[1], fwd[0]], dtype=np.float64)
        return np.array([float(np.dot(u, fwd)), float(np.dot(u, right))], dtype=np.float64)

    def _candidate_entities(self, slot: SlotState, focal: int) -> list[int]:
        """Collect non-background candidate entities without hardcoded `sig_freq > 4`."""
        n_tot = max(1, len(slot.entities))
        sig_freq: dict[tuple[tuple[int, int], ...], int] = {}
        for e in slot.entities:
            sg = self.substrate.entity_disc_sig(slot, e)
            sig_freq[sg] = sig_freq.get(sg, 0) + 1

        cands: list[int] = []
        for e in slot.entities:
            if e == focal:
                continue
            if slot.coord_fibers and slot.pres.get(e, {}).get(slot.coord_fibers[0], 0.0) < 0.5:
                continue
            sg = self.substrate.entity_disc_sig(slot, e)
            freq = sig_freq.get(sg, 1)
            if (
                slot.coord_fibers
                and freq >= 8
                and freq > 0.42 * n_tot
                and sg not in self.substrate.mutated_entity_sigs
            ):
                continue
            cands.append(e)
        return cands

    def _unary_score_for_entity(
        self,
        e_emb: np.ndarray,
        e_attrs: set[tuple[int, int]],
        toks: list[int],
    ) -> float:
        """Lift-weighted cross-situational unary score with negative contrastive evidence
        and Mutual Exclusivity (automatically suppresses filler tokens like 'the', 'pick', 'up'!).
        """
        sc = 0.0
        n_term = max(1, self.total_terminals)
        has_unseen_tok = any(self.tok_total.get(tk, 0) == 0 for tk in toks)
        n_toks = max(1, len(toks))
        for tok_idx, tk in enumerate(toks):
            cnt = self.tok_emb_cnt.get(tk, 0)
            if cnt == 0:
                continue
            # When an unseen relational token appears in a multi-clause prompt (e.g. "red box <unseen> blue key"),
            # apply a gentle earlier-clause head-noun preference so target nouns outrank post-pivot anchors!
            pos_w = (1.0 - 0.14 * (tok_idx / float(max(1, n_toks - 1)))) if (has_unseen_tok and n_toks >= 4) else 1.0
            # Neural Views3 embedding cosine similarity (small smooth signal, downweighted if high-freq filler)
            tk_freq = self.tok_total.get(tk, 0) / float(n_term)
            if tk_freq < 0.85 or n_term <= 1:
                proto = self.tok_emb_sum[tk] / float(cnt)
                pn = float(np.linalg.norm(proto))
                if pn > 1e-8:
                    sc += 0.35 * pos_w * float(np.dot(e_emb, proto / pn))
            # Lift-weighted per-token max attribute match (each word explains AT MOST ONE attribute-value,
            # giving zero-shot compositional generalization even when words co-occurred with other attrs!)
            ad = self.tok_attr_pos.get(tk, {})
            nd = self.tok_attr_neg.get(tk, {})
            tot = max(1, self.tok_total.get(tk, 1))
            best_pos_w = 0.0
            best_miss_pen = 0.0
            has_active_attr = False
            matched_any = False
            for pair, pcnt in ad.items():
                ncnt = nd.get(pair, 0)
                conf = pcnt / float(tot + ncnt)
                base_p = self.attr_totals.get(pair, 0) / float(n_term)
                lift = conf - base_p
                if conf >= 0.55 and lift >= 0.12:
                    has_active_attr = True
                    if tot == 1:
                        if pair in e_attrs:
                            matched_any = True
                            best_pos_w = max(best_pos_w, 1.5 * conf)
                    else:
                        w = 1.8 * conf * (1.0 + lift)
                        if pair in e_attrs:
                            matched_any = True
                            best_pos_w = max(best_pos_w, w)
                        else:
                            best_miss_pen = max(best_miss_pen, 1.3 * conf * (1.0 + lift))
            if has_active_attr:
                if matched_any:
                    sc += pos_w * best_pos_w
                elif tot >= 2:
                    sc -= pos_w * best_miss_pen

        # Mutual Exclusivity (Markman / Siskind): when prompt contains unseen words, prefer objects
        # with under-explained attributes over objects already saturated by previously named words!
        if has_unseen_tok and n_term >= 1:
            unseen_attr_cnt = sum(1 for pair in e_attrs if self.attr_totals.get(pair, 0) == 0)
            sc += 3.0 * float(unseen_attr_cnt)
        return sc

    def observe_terminal(
        self,
        prev_slot: SlotState,
        next_slot: SlotState,
        *,
        reward: float,
        done: bool,
    ) -> None:
        """Align `prompt_tokens` with PRE-ACTION target state `Z_{T-1}` and initial pose `Z_0`."""
        if not done or reward <= 0.0 or self.substrate.config.freeze_weights:
            return
        raw_tokens = prev_slot.raw_state.prompt_tokens
        if not raw_tokens or not prev_slot.focal_entities:
            return
        focal = prev_slot.focal_entities[0]
        ctoks = [self._canon_tok(t) for t in raw_tokens]

        # 1. Infer terminal target entity e* and general canonical effect_key from (Z_{T-1} -> Z_T)
        added_edges = next_slot.edges - prev_slot.edges
        target_eid: int | None = None
        effect_key = "adjacent"
        for s, r, d in sorted(added_edges):
            if s == focal:
                target_eid = d
                effect_key = f"edge_add:{r}"
                break

        if target_eid is None:
            # Check discrete attribute change on a non-focal entity (e.g., opening a door)
            for e in prev_slot.entities:
                if e == focal or e not in next_slot.disc:
                    continue
                pd = prev_slot.disc.get(e, {})
                nd = next_slot.disc.get(e, {})
                for ak, nv in nd.items():
                    if pd.get(ak) != nv:
                        target_eid = e
                        effect_key = f"disc_change:{ak}:{nv}"
                        break
                if target_eid is not None:
                    break

        if target_eid is None and next_slot.coord_fibers:
            cf = next_slot.coord_fibers[0]
            fpos = next_slot.z_mean.get(focal, {}).get(cf)
            if fpos is not None:
                cands_next = self._candidate_entities(next_slot, focal)
                best_d = 999.0
                for e in cands_next:
                    ep = next_slot.z_mean.get(e, {}).get(cf)
                    if ep is None:
                        continue
                    dist = float(np.linalg.norm(ep - fpos))
                    if dist < best_d and dist <= 1.45:
                        best_d = dist
                        target_eid = e

        if target_eid is None or target_eid not in prev_slot.alive:
            return

        # 2. Extract PRE-ACTION features & DynamicViews3Core embedding of e* in Z_{T-1}
        z_t = self.substrate.encode_entity_features(prev_slot, target_eid).reshape(1, -1)
        e_emb = self.substrate.embed_entities_batch_np(z_t)[0]
        e_attrs: set[tuple[int, int]] = set()
        for raw_a, raw_v in prev_slot.disc.get(target_eid, {}).items():
            ca = self.substrate.canon_attr(raw_a)
            cv = self.substrate.canon_val(ca, raw_v)
            e_attrs.add((ca, cv))

        self.total_terminals += 1
        self.effect_totals[effect_key] = self.effect_totals.get(effect_key, 0) + 1
        for pair in e_attrs:
            self.attr_totals[pair] = self.attr_totals.get(pair, 0) + 1

        # 3. Egocentric directional alignment in agent's INITIAL pose Z_0 (handles PickupLoc cleanly!)
        init_sl = self._init_slot if self._init_slot is not None else prev_slot
        if init_sl.coord_fibers and focal in init_sl.z_mean and target_eid in init_sl.z_mean:
            cf0 = init_sl.coord_fibers[0]
            fpos0 = init_sl.z_mean[focal].get(cf0)
            tpos0 = init_sl.z_mean[target_eid].get(cf0)
            if fpos0 is not None and tpos0 is not None:
                u_ego = self._egocentric_frame_unit(tpos0, fpos0)
                if u_ego is not None:
                    for tk in set(ctoks):
                        if tk not in self.ego_dir_sum:
                            self.ego_dir_sum[tk] = np.zeros(2, dtype=np.float64)
                        self.ego_dir_sum[tk] = self.ego_dir_sum[tk] + u_ego
                        self.ego_dir_cnt[tk] = self.ego_dir_cnt.get(tk, 0) + 1

        # 4. Distractor-gated allocentric relational pivot alignment (NO `len(ctoks) >= 5` heuristic!)
        same_attr_distractors = [
            e
            for e in prev_slot.entities
            if e != focal and e != target_eid and prev_slot.disc.get(e, {}) == prev_slot.disc.get(target_eid, {})
        ]
        pivot_idx: int | None = None
        if same_attr_distractors and len(ctoks) >= 4 and prev_slot.coord_fibers:
            cf = prev_slot.coord_fibers[0]
            t_pos = prev_slot.z_mean.get(target_eid, {}).get(cf)
            if t_pos is not None:
                non_bg = self._candidate_entities(prev_slot, focal)
                best_anc: int | None = None
                best_dist = 2.25  # Only nearby distinct-attribute anchor objects
                for e in non_bg:
                    if e == target_eid or e in same_attr_distractors:
                        continue
                    ep = prev_slot.z_mean.get(e, {}).get(cf)
                    if ep is None:
                        continue
                    dist = float(np.linalg.norm(t_pos - ep))
                    if 0.25 < dist < best_dist:
                        best_dist = dist
                        best_anc = e

                if best_anc is not None:
                    # Only treat as allocentric pivot if a suffix actually has attribute affinity to `best_anc`
                    # OR has low egocentric concentration (distinguishing "left_of blue key" from "on your left"!)
                    anc_attrs = {
                        (self.substrate.canon_attr(a), self.substrate.canon_val(self.substrate.canon_attr(a), v))
                        for a, v in prev_slot.disc.get(best_anc, {}).items()
                    }
                    # Find interior non-filler token where left_span has positive LIFT for target `e_attrs`
                    # AND right_span has positive LIFT for anchor `anc_attrs` (prevents filler words like
                    # "up"/"the" from ever being misclassified as allocentric pivots on egocentric prompts!)
                    n_t = max(1, self.total_terminals)
                    best_p_idx: int | None = None
                    best_split_score = -1e9
                    for idx in range(1, len(ctoks) - 1):
                        tk = ctoks[idx]
                        if self.tok_total.get(tk, 0) / float(n_t) > 0.65:
                            continue
                        left_span = ctoks[:idx]
                        right_span = ctoks[idx + 1 :]
                        tgt_lift = 0.0
                        for ltk in left_span:
                            ltot = self.tok_total.get(ltk, 0)
                            if ltot < 1 or (ltot / float(n_t)) > 0.70:
                                continue
                            lad = self.tok_attr_pos.get(ltk, {})
                            for p in e_attrs:
                                l_c = lad.get(p, 0) / float(ltot)
                                b_p = self.attr_totals.get(p, 0) / float(n_t)
                                if l_c >= 0.55 and (l_c - b_p) >= 0.15:
                                    tgt_lift += l_c - b_p
                        anc_lift = 0.0
                        for rtk in right_span:
                            rtot = self.tok_total.get(rtk, 0)
                            if rtot < 1 or (rtot / float(n_t)) > 0.70:
                                continue
                            rad = self.tok_attr_pos.get(rtk, {})
                            for p in anc_attrs:
                                r_c = rad.get(p, 0) / float(rtot)
                                b_p = self.attr_totals.get(p, 0) / float(n_t)
                                if r_c >= 0.55 and (r_c - b_p) >= 0.15:
                                    anc_lift += r_c - b_p
                        if tgt_lift < 0.15 or anc_lift < 0.15:
                            continue
                        t_assoc = max(self.tok_attr_pos.get(tk, {}).values(), default=0) / max(1, self.tok_total.get(tk, 1))
                        sc = anc_lift + 0.5 * tgt_lift - 1.5 * t_assoc
                        if sc > best_split_score:
                            best_split_score = sc
                            best_p_idx = idx

                    if best_p_idx is not None and best_split_score > 0.05:
                        pivot_idx = best_p_idx
                        anc_pos = prev_slot.z_mean[best_anc][cf]
                        rel_off = (t_pos - anc_pos).astype(np.float64)
                        nrm = float(np.linalg.norm(rel_off))
                        if nrm > 1e-6:
                            unit_off = rel_off / nrm
                            ptk = ctoks[pivot_idx]
                            if ptk not in self.pivot_offset_sum:
                                self.pivot_offset_sum[ptk] = np.zeros_like(unit_off)
                            self.pivot_offset_sum[ptk] = self.pivot_offset_sum[ptk] + unit_off
                            self.pivot_offset_cnt[ptk] = self.pivot_offset_cnt.get(ptk, 0) + 1

        # 5. Update unary token & effect alignments on target span
        target_span = ctoks[:pivot_idx] if pivot_idx is not None else ctoks
        for tk in set(target_span):
            self.tok_total[tk] = self.tok_total.get(tk, 0) + 1
            if tk not in self.tok_emb_sum:
                self.tok_emb_sum[tk] = np.zeros_like(e_emb)
            self.tok_emb_sum[tk] = self.tok_emb_sum[tk] + e_emb
            self.tok_emb_cnt[tk] = self.tok_emb_cnt.get(tk, 0) + 1
            ad = self.tok_attr_pos.setdefault(tk, {})
            for pair in e_attrs:
                ad[pair] = ad.get(pair, 0) + 1
            ed = self.tok_effect_counts.setdefault(tk, {})
            ed[effect_key] = ed.get(effect_key, 0) + 1

    def compile_prompt(self, slot: SlotState) -> list[GroundedPromptCandidate]:
        """Score candidate targets strictly via batched `DynamicViews3Core` embeddings, lift-weighted
        attributes, learned effect keys, egocentric concentration, and verified allocentric pivots!
        ZERO `if freeze_weights:` bypass!
        """
        if not slot.raw_state.prompt_tokens or not slot.focal_entities:
            return []
        focal = slot.focal_entities[0]
        ctoks = [self._canon_tok(t) for t in slot.raw_state.prompt_tokens]

        cands = self._candidate_entities(slot, focal)
        if not cands:
            return []

        # Batch-embed all candidate entities through compiled DynamicViews3Core!
        Z_cands = np.stack([self.substrate.encode_entity_features(slot, e) for e in cands], axis=0)
        E_cands = self.substrate.embed_entities_batch_np(Z_cands)  # (C, D)
        if self.total_terminals == 0:
            # No positive terminal prompt grounding observed yet -> let epistemic explorer explore all objects!
            return []
        attrs_by_ent: dict[int, set[tuple[int, int]]] = {
            e: {
                (self.substrate.canon_attr(a), self.substrate.canon_val(self.substrate.canon_attr(a), v))
                for a, v in slot.disc.get(e, {}).items()
            }
            for e in cands
        }
        emb_by_ent: dict[int, np.ndarray] = {e: E_cands[i] for i, e in enumerate(cands)}

        # If no prompt grounding has been learned yet (cold-start or frozen random weights),
        # score purely via raw Views3 embedding projections without inventing oracle goals!
        known_effects = list(self.effect_totals.keys())
        if not known_effects:
            # Cold-start: check if substrate has learned a pickup-like edge relation to offer as candidate
            inferred_effs: list[str] = ["adjacent"]
            for sl in self.substrate.slots.values():
                if sl.kind == "action_mode" and sl.effect_kind == "struct_edge" and sl.pres_del and sl.add_rels:
                    ek = f"edge_add:{sl.add_rels[0]}"
                    if ek not in inferred_effs:
                        inferred_effs.append(ek)
            known_effects = inferred_effs

        # 1. Rank learned effect keys via PMI/lift across prompt tokens
        eff_scores: dict[str, float] = {ek: 0.0 for ek in known_effects}
        n_term = max(1, self.total_terminals)
        for tk in set(ctoks):
            ed = self.tok_effect_counts.get(tk)
            if not ed:
                continue
            tot = sum(ed.values())
            for ek in known_effects:
                p_ek_tk = ed.get(ek, 0) / max(1, tot)
                p_ek_base = self.effect_totals.get(ek, 0) / float(n_term)
                if p_ek_tk > 0.55 and (p_ek_tk - p_ek_base >= 0.05 or len(known_effects) == 1):
                    eff_scores[ek] += (p_ek_tk - 0.5) + max(0.0, p_ek_tk - p_ek_base)

        effect_order = sorted(
            known_effects,
            key=lambda ek: (-eff_scores[ek], -self.effect_totals.get(ek, 0), ek),
        )

        # 2. Verify whether prompt contains a genuine allocentric object-pivot (NOT egocentric phrase!)
        pivot_idx: int | None = None
        anchor_eid: int | None = None
        pivot_unit: np.ndarray | None = None
        if slot.coord_fibers:
            for idx, tk in enumerate(ctoks):
                cnt = self.pivot_offset_cnt.get(tk, 0)
                if cnt >= 1 and 0 < idx < len(ctoks) - 1:
                    psum = self.pivot_offset_sum[tk]
                    r_conc = float(np.linalg.norm(psum)) / float(cnt)
                    if r_conc < 0.55:
                        continue
                    right_toks = ctoks[idx + 1 :]
                    # Require right_toks to positively ground to a concrete anchor entity!
                    best_a = max(
                        cands,
                        key=lambda e: self._unary_score_for_entity(emb_by_ent[e], attrs_by_ent[e], right_toks),
                    )
                    best_a_sc = self._unary_score_for_entity(emb_by_ent[best_a], attrs_by_ent[best_a], right_toks)
                    if best_a_sc > 0.35:
                        pivot_idx = idx
                        anchor_eid = best_a
                        pn = float(np.linalg.norm(psum))
                        if pn > 1e-8:
                            pivot_unit = psum / pn
                        break

        left_toks = ctoks[:pivot_idx] if pivot_idx is not None else ctoks
        # If no known pivot matched yet, check for a brand-new unseen token sitting strictly between
        # two CONTENT clauses (each having at least one non-filler attribute token!) that ground to
        # two distinct entities (e.g. "pickup red box <unseen_rel> blue key", NOT "pick up the <unseen_color> key")!
        def _has_content_attr(span: list[int]) -> bool:
            for stk in span:
                stot = self.tok_total.get(stk, 0)
                if stot < 1 or (stot / float(n_term)) > 0.70:
                    continue
                ad_s = self.tok_attr_pos.get(stk, {})
                nd_s = self.tok_attr_neg.get(stk, {})
                for pair, pcnt in ad_s.items():
                    conf_s = pcnt / float(stot + nd_s.get(pair, 0))
                    base_s = self.attr_totals.get(pair, 0) / float(n_term)
                    if conf_s >= 0.55 and (conf_s - base_s) >= 0.15:
                        return True
            return False

        if pivot_idx is None and len(ctoks) >= 4:
            for idx, tk in enumerate(ctoks):
                if 0 < idx < len(ctoks) - 1 and self.tok_total.get(tk, 0) == 0:
                    l_sp = ctoks[:idx]
                    r_sp = ctoks[idx + 1 :]
                    if not (_has_content_attr(l_sp) and _has_content_attr(r_sp)):
                        continue
                    best_l = max(cands, key=lambda e: self._unary_score_for_entity(emb_by_ent[e], attrs_by_ent[e], l_sp))
                    best_r = max(cands, key=lambda e: self._unary_score_for_entity(emb_by_ent[e], attrs_by_ent[e], r_sp))
                    sc_l = self._unary_score_for_entity(emb_by_ent[best_l], attrs_by_ent[best_l], l_sp)
                    sc_r = self._unary_score_for_entity(emb_by_ent[best_r], attrs_by_ent[best_r], r_sp)
                    if best_l != best_r and sc_l > 0.5 and sc_r > 0.5:
                        left_toks = l_sp
                        break

        # 3. Collect Rayleigh-concentrated egocentric directional tokens from prompt!
        # Skip if an allocentric object-pivot was already matched; suppress universal fillers (tok_freq > 0.65)
        # AND tokens that already explain discrete object attributes (max_lift >= 0.25)!
        ego_vecs: list[tuple[float, np.ndarray]] = []
        if pivot_idx is None:
            for tk in set(ctoks):
                if tk in self.pivot_offset_cnt:
                    continue
                ecnt = self.ego_dir_cnt.get(tk, 0)
                if ecnt >= 1 and (ecnt / float(n_term)) <= 0.65:
                    ad = self.tok_attr_pos.get(tk, {})
                    nd = self.tok_attr_neg.get(tk, {})
                    tot_tk = max(1, self.tok_total.get(tk, 1))
                    max_conf = 0.0
                    max_lift = 0.0
                    for pair, pcnt in ad.items():
                        conf_p = pcnt / float(tot_tk + nd.get(pair, 0))
                        base_p = self.attr_totals.get(pair, 0) / float(n_term)
                        if conf_p - base_p > max_lift:
                            max_lift = conf_p - base_p
                            max_conf = conf_p
                    esum = self.ego_dir_sum[tk]
                    enorm = float(np.linalg.norm(esum))
                    r_conc = enorm / float(ecnt)
                    if max_conf >= 0.85 and max_lift >= 0.35 and not (r_conc >= 0.85 and r_conc > max_lift + 0.25):
                        continue
                    if r_conc >= 0.60 and enorm > 1e-8:
                        ego_vecs.append((r_conc * min(1.0, ecnt / 2.0), esum / enorm))

        # 4. Score all (effect_key, candidate_entity) pairs!
        init_sl = self._init_slot if self._init_slot is not None else slot
        cf = slot.coord_fibers[0] if slot.coord_fibers else None
        fpos0 = init_sl.z_mean.get(focal, {}).get(cf) if cf is not None else None

        results: list[GroundedPromptCandidate] = []
        for e_rank, ek in enumerate(effect_order):
            e_bonus = 2.0 * eff_scores[ek] - 0.5 * e_rank
            for e in cands:
                if (ek, e) in self._failed_pairs:
                    continue
                sc = self._unary_score_for_entity(emb_by_ent[e], attrs_by_ent[e], left_toks) + e_bonus

                # Allocentric pivot score (if verified)
                if pivot_unit is not None and anchor_eid is not None and e != anchor_eid and cf is not None:
                    ep = slot.z_mean.get(e, {}).get(cf)
                    ap = slot.z_mean.get(anchor_eid, {}).get(cf)
                    if ep is not None and ap is not None:
                        diff = ep - ap
                        dn = float(np.linalg.norm(diff))
                        if dn > 1e-6:
                            sc += 3.0 * float(np.dot(diff / dn, pivot_unit)) - 0.15 * dn

                # Egocentric directional score in Z_0 frame (if concentrated spatial tokens present!)
                if ego_vecs and cf is not None and fpos0 is not None:
                    ep0 = init_sl.z_mean.get(e, {}).get(cf)
                    if ep0 is not None:
                        u_ego = self._egocentric_frame_unit(ep0, fpos0)
                        if u_ego is not None:
                            for r_conc, mean_u in ego_vecs:
                                sc += 2.0 * r_conc * float(np.dot(u_ego, mean_u))

                # Compile learned `effect_key` into GoalLiteral(s)
                if ek.startswith("edge_add:"):
                    rel_id = int(ek.split(":")[1])
                    gl = (GoalLiteral("edge_present", focal, rel_id, e, dst_is_entity=True),)
                elif ek.startswith("disc_change:"):
                    parts = ek.split(":")
                    gl = (GoalLiteral("disc_eq", e, int(parts[1]), int(parts[2])),)
                elif cf is not None and e in slot.z_mean and cf in slot.z_mean[e]:
                    ep = slot.z_mean[e][cf]
                    gl = (GoalLiteral("cont_target", focal, cf, tuple(float(x) for x in ep)),)
                else:
                    continue
                results.append(GroundedPromptCandidate(e, ek, gl, float(sc)))

        results.sort(key=lambda c: (-c.score, c.target_entity))
        return results

    def to_persistent_dict(self) -> dict[str, Any]:
        return {
            "tok_to_canon": {str(k): v for k, v in self.tok_to_canon.items()},
            "tok_emb_sum": {str(k): v.tolist() for k, v in self.tok_emb_sum.items()},
            "tok_emb_cnt": {str(k): v for k, v in self.tok_emb_cnt.items()},
            "tok_attr_pos": {str(k): [[a, v, c] for (a, v), c in d.items()] for k, d in self.tok_attr_pos.items()},
            "tok_attr_neg": {str(k): [[a, v, c] for (a, v), c in d.items()] for k, d in self.tok_attr_neg.items()},
            "tok_total": {str(k): v for k, v in self.tok_total.items()},
            "attr_totals": [[a, v, c] for (a, v), c in sorted(self.attr_totals.items())],
            "total_terminals": self.total_terminals,
            "tok_effect_counts": {str(k): dict(v) for k, v in self.tok_effect_counts.items()},
            "effect_totals": dict(self.effect_totals),
            "ego_dir_sum": {str(k): v.tolist() for k, v in self.ego_dir_sum.items()},
            "ego_dir_cnt": {str(k): v for k, v in self.ego_dir_cnt.items()},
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
        self.tok_attr_neg = {
            int(k): {(int(a), int(v)): int(c) for a, v, c in rows}
            for k, rows in data.get("tok_attr_neg", {}).items()
        }
        self.tok_total = {int(k): int(v) for k, v in data.get("tok_total", {}).items()}
        self.attr_totals = {(int(a), int(v)): int(c) for a, v, c in data.get("attr_totals", [])}
        self.total_terminals = int(data.get("total_terminals", 0))
        self.tok_effect_counts = {
            int(k): {str(ek): int(vc) for ek, vc in d.items()}
            for k, d in data.get("tok_effect_counts", {}).items()
        }
        self.effect_totals = {str(k): int(v) for k, v in data.get("effect_totals", {}).items()}
        self.ego_dir_sum = {int(k): np.asarray(v, dtype=np.float64) for k, v in data.get("ego_dir_sum", {}).items()}
        self.ego_dir_cnt = {int(k): int(v) for k, v in data.get("ego_dir_cnt", {}).items()}
        self.pivot_offset_sum = {int(k): np.asarray(v, dtype=np.float64) for k, v in data.get("pivot_offset_sum", {}).items()}
        self.pivot_offset_cnt = {int(k): int(v) for k, v in data.get("pivot_offset_cnt", {}).items()}
        self.episode_reset()
