"""Open-component reachability helpers for exploration-probe prioritization (ported unchanged from K-Dyna `dyna.py`).

These never produce plan values or reachability verdicts for goal execution (that is Option-BRTDP's job); they rank
entities for epistemic probes: the focal's open component, cut barriers bordering it, and topological separation of
the focal from the goal under the current model.
"""

from __future__ import annotations

import numpy as np

from . import planner as PL
from .state import D_MAX, NE_ACT, mix64

BFS_CELL_CAP = 2048
COMP_SLOTS = 8


def _hash_ver(ctx_ver: int) -> int:
    h = mix64(int(ctx_ver) ^ 0x517CC1B7)
    return h if h != 0 else 1


def proto_causal_flags(ctx: PL.Ctx) -> np.ndarray:
    """Precomputed [PL.PC] boolean array indicating whether prototype pj has any causal role."""
    flags = ~ctx.pass_any
    flags = flags | ctx.acq_ok
    flags = flags | np.any(ctx.ix_type[: ctx.na] != 0, axis=0)
    flags = flags | np.any(ctx.ix_set[: ctx.na] != 0, axis=0)
    flags = flags | (ctx.kfp[:, 0, 1] > 0) | (ctx.kfp[:, 1, 1] > 0)
    return flags


def _open_component_bfs(ctx: PL.Ctx, seed_pos: np.ndarray, es: np.ndarray, ep: np.ndarray,
                        reverse: bool, open_p: np.ndarray | None = None) -> np.ndarray:
    """Integer-key BFS from seed_pos over known displacements and known portal edges, avoiding blocking entities.

    Used only for exploration-probe prioritization (never for value or reachability verdicts). Returns an empty
    array (meaning "unknown") when the component exceeds BFS_CELL_CAP cells instead of a truncated component.
    """
    if ctx.d <= 0 or ctx.disp_set.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    d = int(ctx.d)
    steps = ctx.disp_set
    zero_k = int(PL.pack_pos(np.zeros((1, D_MAX), dtype=np.int64), d)[0])
    step_ks = PL.pack_pos(steps, d) - zero_k
    dks = (-step_ks if reverse else step_ks).tolist()
    n_pt = int(ctx.portal_u.shape[0]) if ctx.portal_u.ndim == 2 else 0
    if n_pt > 0:
        pu_k = PL.pack_pos(ctx.portal_u, d)
        pv_k = PL.pack_pos(ctx.portal_v, d)
        pt_src = pv_k if reverse else pu_k
        pt_dst = pu_k if reverse else pv_k
    else:
        pt_src = pt_dst = np.zeros(0, dtype=np.int64)
    blocked_list: list[int] = []
    if ctx.s_keys.size:
        blk_st = ctx.s_keys[~ctx.pass_any[ctx.s_proto]]
        if blk_st.size:
            blocked_list.extend(blk_st.tolist())
    for j in range(ctx.ne):
        if int(ep[j, 0]) == PL.POS_NONE:
            continue
        pj = int(es[j])
        if 0 <= pj < PL.PC and not bool(ctx.pass_any[pj]) and (open_p is None or not bool(open_p[pj])):
            blocked_list.append(int(PL.pack_pos(ep[j : j + 1], d)[0]))
    blk_arr = np.sort(np.unique(np.asarray(blocked_list, dtype=np.int64))) if blocked_list else np.zeros(0, dtype=np.int64)
    seed_k = int(PL.pack_pos(seed_pos.reshape(1, D_MAX), d)[0])
    # Fixed-rank open-addressed visited hash table (2 * BFS_CELL_CAP slots)
    vis_ht = np.zeros(2 * BFS_CELL_CAP, dtype=np.int64)
    vis_mask = 2 * BFS_CELL_CAP - 1
    q = np.empty(BFS_CELL_CAP, dtype=np.int64)
    q[0] = seed_k
    h0 = int(mix64(seed_k)) & vis_mask
    vis_ht[h0] = seed_k
    head, tail = 0, 1
    overflow = False
    while head < tail and not overflow:
        ck = int(q[head])
        head += 1
        nbrs = [ck + dk for dk in dks]
        if pt_src.size:
            hit_pt = np.flatnonzero(pt_src == ck)
            for ip in hit_pt.tolist():
                nbrs.append(int(pt_dst[ip]))
        for nk in nbrs:
            if nk == 0:
                continue
            if blk_arr.size > 0:
                bi = int(np.searchsorted(blk_arr, nk))
                if bi < blk_arr.size and int(blk_arr[bi]) == nk:
                    continue
            slot = int(mix64(nk)) & vis_mask
            found = False
            while vis_ht[slot] != 0:
                if int(vis_ht[slot]) == nk:
                    found = True
                    break
                slot = (slot + 1) & vis_mask
            if found:
                continue
            if tail >= BFS_CELL_CAP:
                overflow = True
                break
            vis_ht[slot] = nk
            q[tail] = nk
            tail += 1
    if overflow:
        return np.zeros(0, dtype=np.int64)
    return np.sort(q[:tail])


def goal_open_component(ctx: PL.Ctx, es: np.ndarray, ep: np.ndarray) -> np.ndarray:
    """Sorted packed-position keys reachable from goal_pos using known passable displacements (no door opening)."""
    if ctx.goal_kind != PL.GK_FOCAL_POS:
        return np.zeros(0, dtype=np.int64)
    return _open_component_bfs(ctx, ctx.goal_pos, es, ep, reverse=True)


def start_open_component(ctx: PL.Ctx, start_pos: np.ndarray, es: np.ndarray, ep: np.ndarray) -> np.ndarray:
    """Sorted packed-position keys reachable from start_pos using known passable displacements (no door opening)."""
    return _open_component_bfs(ctx, start_pos, es, ep, reverse=False)


def open_path_exists(ctx: PL.Ctx, pos: np.ndarray, es: np.ndarray, ep: np.ndarray,
                     comp: np.ndarray | None = None) -> bool:
    """True iff an open passable path already connects pos to goal_pos (beta_sep == 0)."""
    if ctx.d <= 0 or ctx.goal_kind != PL.GK_FOCAL_POS:
        return True
    pk = int(PL.pack_pos(pos.reshape(1, D_MAX), ctx.d)[0])
    gk = int(PL.pack_pos(ctx.goal_pos.reshape(1, D_MAX), ctx.d)[0])
    if pk == gk:
        return True
    c = goal_open_component(ctx, es, ep) if comp is None else comp
    if c.size == 0:
        return True
    i = int(np.searchsorted(c, pk))
    return i < c.size and int(c[i]) == pk


class Reach:
    """Fixed-rank caches of open components (goal side and start side)."""

    def __init__(self) -> None:
        self.comp_ver = np.zeros(COMP_SLOTS, dtype=np.int64)
        self.comp_sig = np.zeros(COMP_SLOTS, dtype=np.int64)
        self.comp_len = np.zeros(COMP_SLOTS, dtype=np.int32)
        self.comp_data = np.zeros((COMP_SLOTS, BFS_CELL_CAP), dtype=np.int64)
        self._comp_next = 0
        self.scomp_ver = np.zeros(4, dtype=np.int64)
        self.scomp_sig = np.zeros(4, dtype=np.int64)
        self.scomp_len = np.zeros(4, dtype=np.int32)
        self.scomp_data = np.zeros((4, BFS_CELL_CAP), dtype=np.int64)
        self._scomp_next = 0
        self._last_ctx_ver = -1

    def reset(self) -> None:
        self.comp_ver[:] = 0
        self.scomp_ver[:] = 0
        self._last_ctx_ver = -1

    def _get_start_comp(self, ctx: PL.Ctx, start_pos: np.ndarray, es: np.ndarray, ep: np.ndarray,
                        ctx_ver: tuple | int) -> tuple[np.ndarray, int]:
        ver_h = _hash_ver(ctx_ver)
        sig = self._barrier_sig(ctx, es, ep)
        spk = int(PL.pack_pos(start_pos.reshape(1, D_MAX), max(int(ctx.d), 1))[0]) if ctx.d > 0 else 0
        for i in range(4):
            if int(self.scomp_ver[i]) == ver_h and int(self.scomp_sig[i]) == sig:
                c_i = self.scomp_data[i, : int(self.scomp_len[i])]
                ii = int(np.searchsorted(c_i, spk)) if c_i.size else 0
                if ii < c_i.size and int(c_i[ii]) == spk:
                    return c_i, sig
        comp = start_open_component(ctx, start_pos, es, ep)
        slot = self._scomp_next % 4
        self._scomp_next = (slot + 1) % 4
        self.scomp_ver[slot] = ver_h
        self.scomp_sig[slot] = sig
        ln = min(comp.size, BFS_CELL_CAP)
        self.scomp_len[slot] = np.int32(ln)
        self.scomp_data[slot, :ln] = comp[:ln]
        return self.scomp_data[slot, :ln], sig

    def cut_barriers(self, ctx: PL.Ctx, pos0: np.ndarray, es: np.ndarray, ep: np.ndarray,
                     ctx_ver: tuple | int = 0) -> np.ndarray | None:
        """Boolean mask [NE_ACT] of non-acquirable blocking entities bordering start_open_component and exterior cells
        (exploration-probe prioritization only)."""
        if ctx.d <= 0 or ctx.disp_set.shape[0] == 0 or ctx.ne == 0:
            return None
        ne = min(int(ctx.ne), NE_ACT)
        comp, _ = self._get_start_comp(ctx, pos0, es, ep, ctx_ver)
        if comp.size == 0:
            return None
        d = int(ctx.d)
        p0k = int(PL.pack_pos(pos0.reshape(1, D_MAX), d)[0])
        i0 = int(np.searchsorted(comp, p0k))
        if not (i0 < comp.size and int(comp[i0]) == p0k):
            return None
        steps = ctx.disp_set
        cut = np.zeros(NE_ACT, dtype=bool)
        for b in range(ne):
            if int(ep[b, 0]) == PL.POS_NONE:
                continue
            pb = int(es[b])
            if not (0 <= pb < PL.PC) or bool(ctx.pass_any[pb]) or bool(ctx.acq_ok[pb]):
                continue
            epb = ep[b]
            hit_in = False
            hit_out = False
            for m in range(steps.shape[0]):
                nb_pos = epb.copy()
                nb_pos[:d] += steps[m, :d]
                nbk = int(PL.pack_pos(nb_pos.reshape(1, D_MAX), d)[0])
                ii = int(np.searchsorted(comp, nbk))
                if ii < comp.size and int(comp[ii]) == nbk:
                    hit_in = True
                else:
                    sp = int(PL.proto_at(ctx, np.array([nbk], dtype=np.int64))[0])
                    if (sp == 0 or bool(ctx.pass_any[sp])) and not bool(PL.act_at(ep[None, :, :], nb_pos[None, :], ne, d)[1][0]):
                        hit_out = True
            if hit_in and hit_out:
                cut[b] = True
        return cut if bool(cut.any()) else None

    def _barrier_sig(self, ctx: PL.Ctx, es: np.ndarray, ep: np.ndarray) -> int:
        h = 0x13579BDF
        for j in range(ctx.ne):
            if int(ep[j, 0]) == PL.POS_NONE:
                continue
            pj = int(es[j])
            if 0 <= pj < PL.PC and not bool(ctx.pass_any[pj]):
                h = mix64(h ^ ((j + 1) * 0x10001 + pj * 257))
        return h

    def _get_comp(self, ctx: PL.Ctx, es: np.ndarray, ep: np.ndarray, ctx_ver: tuple | int,
                  ver_h: int | None = None) -> np.ndarray:
        vh = _hash_ver(ctx_ver) if ver_h is None else int(ver_h)
        sig = self._barrier_sig(ctx, es, ep)
        for i in range(COMP_SLOTS):
            if int(self.comp_ver[i]) == vh and int(self.comp_sig[i]) == sig:
                return self.comp_data[i, : int(self.comp_len[i])]
        comp = goal_open_component(ctx, es, ep)
        slot = self._comp_next % COMP_SLOTS
        self._comp_next = (slot + 1) % COMP_SLOTS
        self.comp_ver[slot] = vh
        self.comp_sig[slot] = sig
        ln = min(comp.size, BFS_CELL_CAP)
        self.comp_len[slot] = np.int32(ln)
        self.comp_data[slot, :ln] = comp[:ln]
        return self.comp_data[slot, :ln]

    def sep_for(self, ctx: PL.Ctx, pos: np.ndarray, es: np.ndarray, ep: np.ndarray,
                ctx_ver: tuple | int = 0, ver_h: int | None = None) -> float:
        """Cached topological separation indicator in {0.0, 1.0} (exploration-probe prioritization only; never enters
        V_theta, w_fast, or controller reachability arbitration)."""
        if ctx.d <= 0 or ctx.goal_kind != PL.GK_FOCAL_POS or ctx.disp_set.shape[0] == 0:
            return 0.0
        comp = self._get_comp(ctx, es, ep, ctx_ver, ver_h=ver_h)
        return 0.0 if open_path_exists(ctx, pos, es, ep, comp) else 1.0

    def start_comp_cached(self, ctx: PL.Ctx, pos0: np.ndarray, es: np.ndarray, ep: np.ndarray) -> np.ndarray:
        """Cached open component of the focal start position (empty when unknown / too large)."""
        if ctx.d <= 0 or ctx.disp_set.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        comp, _ = self._get_start_comp(ctx, pos0, es, ep, self._last_ctx_ver)
        return comp

    @staticmethod
    def ent_reachable(ctx: PL.Ctx, epj: np.ndarray, comp: np.ndarray) -> bool:
        """True iff an entity cell lies in, or borders, the focal open component (True when the component is unknown)."""
        if comp.size == 0 or ctx.d <= 0:
            return True
        d = int(ctx.d)
        cells = np.repeat(epj.reshape(1, D_MAX), ctx.disp_set.shape[0] + 1, axis=0)
        cells[1:, :d] += ctx.disp_set[:, :d]
        ks = PL.pack_pos(cells, d)
        ii = np.searchsorted(comp, ks)
        ii = np.minimum(ii, comp.size - 1)
        return bool(np.any(comp[ii] == ks))

