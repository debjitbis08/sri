"""Table-free Neural-Relational Dyna-2 planner (design §1.1, §2.3).

Strict language-independence: fixed-rank numeric arrays only, zero semantic strings, zero lambdas or closures.
Never calls PL.astar, PL.Sweep, PL.Search, or PL.h_rel.
Uses true undiscounted SSP Bellman equations (step reward -1, 0 absorbing at goal) with zero hand-coded
key/door heuristics and zero explicit graph-search frontier trees.

Transient STM memory (0 PI06 bytes, strictly O(1) independent of clutter N or continuous coordinates R^d):
  w_fast          float32[4096] = 16,384 B (16 KiB) fast causal-delta multi-scale tile weights (fine-dominant psi_k)
  priority_ring   256-slot prioritized-sweeping replay of simulated/real transitions (~92 KiB); never used for
                  graph exhaustion, reachability verdicts, or pointer-chased policy following
  rollout_path    ROLLOUT_MAX_DEPTH-step RTDP trajectory buffer (rollouts re-simulate the model at every step;
                  no stored fringe of world states)
  traj_buffer     64-step episode trajectory buffer for V_theta distillation (~135 KiB)
All scratch buffers are preallocated fixed-rank numeric arrays reported verbatim by `scratch_bytes()`.
"""

from __future__ import annotations

import math

import numpy as np

from . import causal as CA
from . import planner as PL
from .relcore import D, snorm
from .state import A_MAX, D_MAX, NE_ACT, Rng, mix64, mix64_v

F_FAST = 4096  # fixed-width fast STM weight vector (16 KiB float32)
K_TILE = 4  # multi-scale coarse-to-fine feature tiles per state
K_SIM = 256  # bounded state-indexed priority ring capacity
HT_CAP = 512  # power-of-2 open-addressed hash table capacity (load <= 0.5)
HT_MASK = HT_CAP - 1
COMP_SLOTS = 8  # fixed-rank open-component cache slots
# Multi-scale coarse-to-fine linear features psi_k(s, g), fine tile dominant (design doc section 2.3).
# A diagonally dominant feature Gram matrix keeps cross-talk between states that share only coarse tiles small,
# so undiscounted bootstrapping between unanchored neighbours cannot self-amplify; coarse tiles still carry 45%.
TILE_W = np.array([0.55, 0.20, 0.15, 0.10], dtype=np.float32)
ALPHA_FAST = 0.5  # damped normalized-LMS semi-gradient step
_TILE_NORM2 = float(np.dot(TILE_W, TILE_W))
_STEP_W = (ALPHA_FAST / _TILE_NORM2) * TILE_W.astype(np.float64)
SW0, SW1, SW2, SW3 = float(_STEP_W[0]), float(_STEP_W[1]), float(_STEP_W[2]), float(_STEP_W[3])
PRIO_EPS = 1e-4  # SSP Bellman convergence tolerance on V_theta + w_fast^T psi
TW0 = float(TILE_W[0])
TW1 = float(TILE_W[1])
TW2 = float(TILE_W[2])
TW3 = float(TILE_W[3])
TILE_SALTS = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x517CC1B727220A95)
TILE_SALTS_U = np.array(TILE_SALTS, dtype=np.uint64)
BANK_SIZE = F_FAST // K_TILE  # even partition: 1024 hash buckets per tile
BANK_OFF_U = np.array([0, BANK_SIZE, 2 * BANK_SIZE, 3 * BANK_SIZE], dtype=np.uint64)
BANK_MOD_U = np.full(K_TILE, BANK_SIZE, dtype=np.uint64)
BFS_CELL_CAP = 2048
ROLLOUT_MAX_DEPTH = 48


def _mix_state_key(pos_q: np.ndarray, v: int, carry_proto: int, mut_hash: int, v2: int, goal_key: int) -> int:
    h = mix64(int(goal_key) ^ 0x243F6A8885A308D3)
    h = mix64(h ^ (int(v) + 131))
    h = mix64(h ^ ((int(carry_proto) + 2) * 0x9E37))
    h = mix64(h ^ int(mut_hash))
    h = mix64(h ^ (int(v2) * 0x517CC1B7))
    for i in range(pos_q.shape[0]):
        h = mix64(h ^ (int(pos_q[i]) + 1048576 + i * 31))
    return h if h != 0 else 1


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


def causal_entity_mask(ctx: PL.Ctx, es: np.ndarray, ep: np.ndarray, car: int = -1,
                       p_flags: np.ndarray | None = None,
                       init_es: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask [NE_ACT] identifying causally active entities (blocking, acquirable, mutable, V2, movable, goal).

    Marks slot j causal if either its current prototype es[j] or its initial prototype init_es[j] has a causal role,
    so opening a locked door into a passable state still hashes into delta_mut_hash while passive clutter stays excluded.
    """
    n = min(int(ctx.ne), NE_ACT)
    mask = np.zeros(NE_ACT, dtype=bool)
    pf = proto_causal_flags(ctx) if p_flags is None else p_flags
    gj = int(ctx.goal_j)
    for j in range(n):
        if j == car or j == gj:
            mask[j] = True
            continue
        pj = int(es[j])
        if (0 <= pj < PL.PC and bool(pf[pj])) or (
                init_es is not None and 0 <= int(init_es[j]) < PL.PC and bool(pf[int(init_es[j])])):
            mask[j] = True
    return mask


def delta_mut_hash(es: np.ndarray, ep: np.ndarray, init_es: np.ndarray, init_ep: np.ndarray,
                   ne: int, d: int, causal_mask: np.ndarray | None = None,
                   pass_any: np.ndarray | None = None) -> int:
    """Hash causally mutated entities: discrete state changes, scene presence changes, and blocking-entity moves.

    Never hashes floor coordinates of passable dropped items so DROP lands on the true depressed value surface.
    """
    h = 0x7F4A7C15
    n = min(int(ne), NE_ACT)
    for j in range(n):
        if causal_mask is not None and not bool(causal_mask[j]):
            continue
        ej = int(es[j])
        if ej != int(init_es[j]):
            h = mix64(h ^ ((j + 1) * 0x10001 + ej * 257))
        if d > 0:
            now_none = (int(ep[j, 0]) == PL.POS_NONE)
            init_none = (int(init_ep[j, 0]) == PL.POS_NONE)
            if now_none != init_none:
                h = mix64(h ^ ((j + 33) * 0x30005 + (1 if now_none else 2)))
            elif not now_none:
                is_blocking = True if pass_any is None else (0 <= ej < pass_any.shape[0] and not bool(pass_any[ej]))
                if is_blocking:
                    moved = False
                    for di in range(d):
                        if int(ep[j, di]) != int(init_ep[j, di]):
                            moved = True
                            break
                    if moved:
                        pk = int(ep[j, 0]) + 1048576
                        if d > 1:
                            pk ^= (int(ep[j, 1]) + 1048576) << 21
                        if d > 2:
                            pk ^= (int(ep[j, 2]) + 1048576) << 42
                        h = mix64(h ^ ((j + 17) * 0x20003) ^ pk)
    return h


def tile_indices(pos: np.ndarray, d: int, v: int, carry_proto: int, mut_hash: int, v2: int,
                 goal_key: int) -> tuple[np.ndarray, int]:
    """Map delta-coded state (discrete or continuous R^d) to K_TILE multi-scale indices in [0, F_FAST) and exact key.

    For d > 0: 4 genuinely distinct spatial scales (coordinates in motion-step units, no rounding before hashing):
      k = 0: fine unit cell rint(x) with orientation v (exact cell)
      k = 1: unit cell rint(x) without orientation (generalizes across headings)
      k = 2: 2x coarse cell floor(x / 2)
      k = 3: 4x coarse cell floor((x + 2) / 4) (shifted against k = 2)
    With psi = [0.55, 0.20, 0.15, 0.10] coarse tiles carry 45% of the value while a backup's cross-talk onto
    a state sharing only coarse tiles stays small.
    For d == 0: 4 distinct (v, carry_proto, mut_hash, v2) projections.
    """
    idx = np.empty(K_TILE, dtype=np.int32)
    dd = min(int(d), pos.shape[0])
    if dd > 0:
        base_nov = mix64(int(goal_key) ^ 0x243F6A8885A308D3)
        base_nov = mix64(base_nov ^ ((int(carry_proto) + 2) * 0x9E37))
        base_nov = mix64(base_nov ^ int(mut_hash))
        base_nov = mix64(base_nov ^ (int(v2) * 0x517CC1B7))
        base_v = mix64(base_nov ^ (int(v) + 131))
        h0 = base_v
        hk = base_v
        h1 = h2 = h3 = base_nov
        for i in range(dd):
            pi = float(pos[i])
            off = 1048576 + i * 31
            q1 = int(math.floor(pi * 2.0 + 0.5)) + off
            q0 = int(round(pi)) + off
            h0 = mix64(h0 ^ q0)
            hk = mix64(hk ^ q1)
            h1 = mix64(h1 ^ q0)
            h2 = mix64(h2 ^ (int(math.floor(pi * 0.5)) + off))
            h3 = mix64(h3 ^ (int(math.floor((pi + 2.0) * 0.25)) + off))
        skey = hk if (hk != 0 and hk != -1) else 1
        idx[0] = np.int32(int(mix64(h0 ^ 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF) % BANK_SIZE)
        idx[1] = np.int32(BANK_SIZE + (int(mix64(h1 ^ 0xBF58476D1CE4E5B9) & 0x7FFFFFFFFFFFFFFF) % BANK_SIZE))
        idx[2] = np.int32(2 * BANK_SIZE + (int(mix64(h2 ^ 0x94D049BB133111EB) & 0x7FFFFFFFFFFFFFFF) % BANK_SIZE))
        idx[3] = np.int32(3 * BANK_SIZE + (int(mix64(h3 ^ 0x517CC1B727220A95) & 0x7FFFFFFFFFFFFFFF) % BANK_SIZE))
    else:
        empty = np.zeros(0, dtype=np.int64)
        skey = _mix_state_key(empty, v, carry_proto, mut_hash, v2, goal_key)
        if skey == 0 or skey == -1:
            skey = 1
        h0 = skey
        h1 = _mix_state_key(empty, v, carry_proto, 0, v2, goal_key)
        h2 = _mix_state_key(empty, v, -1, mut_hash, 0, goal_key)
        h3 = _mix_state_key(empty, 0, carry_proto, mut_hash, v2, goal_key)
        idx[0] = np.int32(int(mix64(h0 ^ 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF) % BANK_SIZE)
        idx[1] = np.int32(BANK_SIZE + (int(mix64(h1 ^ 0xBF58476D1CE4E5B9) & 0x7FFFFFFFFFFFFFFF) % BANK_SIZE))
        idx[2] = np.int32(2 * BANK_SIZE + (int(mix64(h2 ^ 0x94D049BB133111EB) & 0x7FFFFFFFFFFFFFFF) % BANK_SIZE))
        idx[3] = np.int32(3 * BANK_SIZE + (int(mix64(h3 ^ 0x517CC1B727220A95) & 0x7FFFFFFFFFFFFFFF) % BANK_SIZE))
    return idx, skey


def tile_indices_batch(pos: np.ndarray, d: int, v: np.ndarray, carry_proto: np.ndarray,
                       mut_hash: np.ndarray, v2: np.ndarray, goal_key: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized multi-scale tile_indices for a batch of N states -> (idx[N, K_TILE] int32, skey[N] int64)."""
    n = pos.shape[0]
    if n == 0:
        return np.zeros((0, K_TILE), dtype=np.int32), np.zeros(0, dtype=np.int64)
    dd = min(int(d), pos.shape[1])
    gk_u = np.uint64(int(goal_key) & 0xFFFFFFFFFFFFFFFF) ^ np.uint64(0x243F6A8885A308D3)
    if dd > 0:
        base_nov = mix64_v(np.full(n, gk_u, dtype=np.uint64))
        base_nov = mix64_v(base_nov ^ ((carry_proto.astype(np.int64) + 2) * 0x9E37).view(np.uint64))
        base_nov = mix64_v(base_nov ^ mut_hash.astype(np.int64).view(np.uint64))
        base_nov = mix64_v(base_nov ^ (v2.astype(np.int64) * 0x517CC1B7).view(np.uint64))
        base_v = mix64_v(base_nov ^ (v.astype(np.int64) + 131).view(np.uint64))
        h0 = base_v.copy()
        hk = base_v.copy()
        h1 = base_nov.copy()
        h2 = base_nov.copy()
        h3 = base_nov.copy()
        pf = pos[:, :dd].astype(np.float64)
        q0 = np.rint(pf).astype(np.int64)
        q1 = np.floor(pf * 2.0 + 0.5).astype(np.int64)
        q2 = np.floor(pf * 0.5).astype(np.int64)
        q3 = np.floor((pf + 2.0) * 0.25).astype(np.int64)
        for i in range(dd):
            off = 1048576 + i * 31
            q1_u = (q1[:, i] + off).view(np.uint64)
            q0_u = (q0[:, i] + off).view(np.uint64)
            h0 = mix64_v(h0 ^ q0_u)
            hk = mix64_v(hk ^ q1_u)
            h1 = mix64_v(h1 ^ q0_u)
            h2 = mix64_v(h2 ^ (q2[:, i] + off).view(np.uint64))
            h3 = mix64_v(h3 ^ (q3[:, i] + off).view(np.uint64))
        skey = hk.view(np.int64).copy()
        skey[(skey == 0) | (skey == -1)] = 1
        hs = np.stack([h0, h1, h2, h3], axis=1)
        idx = (BANK_OFF_U[None, :] + ((mix64_v(hs ^ TILE_SALTS_U[None, :]) & np.uint64(0x7FFFFFFFFFFFFFFF)) % BANK_MOD_U[None, :])).astype(np.int32)
        return idx, skey
    idx_out = np.empty((n, K_TILE), dtype=np.int32)
    sk_out = np.empty(n, dtype=np.int64)
    for i in range(n):
        ti, tk = tile_indices(pos[i], 0, int(v[i]), int(carry_proto[i]), int(mut_hash[i]), int(v2[i]), goal_key)
        idx_out[i] = ti
        sk_out[i] = tk
    return idx_out, sk_out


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


class Dyna2Planner:
    """Table-free Neural-Relational Dyna-2 planner with fixed 16 KiB w_fast and fixed-rank numeric arrays."""

    def __init__(self, seed: int = 0, uniform_backups: bool = False) -> None:
        self.w_fast = np.zeros(F_FAST, dtype=np.float32)  # strictly 16,384 bytes
        self.rng = Rng(int(seed) * 2654435761 + 97)
        self.uniform_backups = bool(uniform_backups)  # G-D4 ablation: replay draws uniform instead of prioritized
        # 256-slot state-indexed transition ring (stores transitions only; values live strictly in V_theta + w_fast)
        self.tr_s_idx = np.zeros((K_SIM, K_TILE), dtype=np.uint16)
        self.tr_s_key = np.zeros(K_SIM, dtype=np.int64)
        self.tr_vth_s = np.zeros(K_SIM, dtype=np.float32)
        self.tr_sp_idx = np.zeros((K_SIM, A_MAX, K_TILE), dtype=np.uint16)
        self.tr_sp_key = np.zeros((K_SIM, A_MAX), dtype=np.int64)
        self.tr_sp_slot = np.full((K_SIM, A_MAX), -1, dtype=np.int16)  # cached ring slot for tr_sp_key (-1 if outside ring)
        self.tr_vth_sp = np.zeros((K_SIM, A_MAX), dtype=np.float32)
        self.tr_valid_m = np.zeros(K_SIM, dtype=np.uint16)  # bitmask of legal actions stored in slot
        self.tr_valid_a = np.zeros((K_SIM, A_MAX), dtype=np.uint8)  # compact list of legal action indices
        self.tr_n_a = np.zeros(K_SIM, dtype=np.uint8)  # number of legal actions stored in slot
        self.tr_hit_m = np.zeros(K_SIM, dtype=np.uint16)    # bitmask of goal-hitting actions
        self.tr_self_m = np.zeros(K_SIM, dtype=np.uint16)   # bitmask of self-loop actions
        self.tr_prio = np.zeros(K_SIM, dtype=np.float32)
        self.tr_tick = np.zeros(K_SIM, dtype=np.int32)
        self.tr_used = np.zeros(K_SIM, dtype=np.uint8)
        self.tr_full = np.zeros(K_SIM, dtype=np.uint8)  # 1 iff slot holds all legal actions via push_state
        self.tr_pred = np.full((K_SIM, 16), -1, dtype=np.int16)  # O(1) reverse-edge predecessor slots
        self.tr_pred_n = np.zeros(K_SIM, dtype=np.uint8)
        self._in_path = np.zeros(K_SIM, dtype=np.uint8)  # O(1) rollout cycle marker
        self._has_hit = False  # True iff at least one ring slot has tr_hit_m != 0
        # Open-addressed hash table: s_key -> ring slot
        self.ht_key = np.zeros(HT_CAP, dtype=np.int64)
        self.ht_slot = np.full(HT_CAP, -1, dtype=np.int16)
        self.n_slots = 0
        self._tick = 0
        # Episode delta-coding baseline (initial active entity states/positions)
        self.init_es = np.full(NE_ACT, -1, dtype=np.int64)
        self.init_ep = np.full((NE_ACT, D_MAX), PL.POS_NONE, dtype=np.int64)
        self.has_init = False
        # Fixed-rank open-component caches (goal_open_component & start_open_component)
        self.comp_ver = np.full(COMP_SLOTS, -1, dtype=np.int64)
        self.comp_sig = np.zeros(COMP_SLOTS, dtype=np.int64)
        self.comp_len = np.zeros(COMP_SLOTS, dtype=np.int32)
        self.comp_data = np.zeros((COMP_SLOTS, BFS_CELL_CAP), dtype=np.int64)
        self._comp_next = 0
        self.scomp_ver = np.full(4, -1, dtype=np.int64)
        self.scomp_sig = np.zeros(4, dtype=np.int64)
        self.scomp_len = np.zeros(4, dtype=np.int32)
        self.scomp_data = np.zeros((4, BFS_CELL_CAP), dtype=np.int64)
        self._scomp_next = 0
        self._last_ctx_ver = -1
        # Fixed-rank RTDP rollout path buffer (zero stored fringe states; rollouts re-simulate the model)
        self.path_slots = np.zeros(ROLLOUT_MAX_DEPTH, dtype=np.int32)
        self.path_keys = np.zeros(ROLLOUT_MAX_DEPTH, dtype=np.int64)
        self._last_root_key = 0
        self._last_root_vec: tuple = ()
        self._last_had_hit = False
        # Episode trajectory buffer for episode-end V_theta distillation (float32 compact)
        self.traj_n = 0
        self.traj_cap = 64
        self.traj_d0 = np.zeros(self.traj_cap, dtype=np.float32)
        self.traj_z = np.zeros((self.traj_cap, D), dtype=np.float32)
        self.traj_q = np.zeros((self.traj_cap, D), dtype=np.float32)
        self.traj_er = np.zeros((self.traj_cap, NE_ACT, D), dtype=np.float32)
        self.traj_rm = np.zeros((self.traj_cap, NE_ACT), dtype=bool)
        self.traj_dent = np.zeros((self.traj_cap, NE_ACT), dtype=np.float32)
        self.traj_eb = np.zeros((self.traj_cap, NE_ACT, D), dtype=np.float32)
        self.traj_bm = np.zeros((self.traj_cap, NE_ACT), dtype=bool)
        self.traj_dblk = np.zeros((self.traj_cap, NE_ACT), dtype=np.float32)
        self.traj_skey = np.zeros(self.traj_cap, dtype=np.int64)
        self.traj_goal = np.zeros(self.traj_cap, dtype=bool)
        # Continuous R^d sub-cell residuals (fpos * pos_scale - pos) of the current percept: focal, active entities and
        # goal; zero on integer grids. Added to the integer model coordinates in tile_indices, d0 and d_ent.
        self.cont_foff = np.zeros(D_MAX, dtype=np.float64)
        self.cont_eoff = np.zeros((NE_ACT, D_MAX), dtype=np.float64)
        self.cont_goff = np.zeros(D_MAX, dtype=np.float64)
        self._cont_on = False
        # Diagnostic counters
        self.backups_total = 0
        self.real_updates = 0
        self.lookahead_expansions = 0
        self._en_pk_id = -1
        self._en_pk_sig = ()
        self._en_pk = np.zeros((PL.PC, PL.PC + 1), dtype=bool)

    def scratch_bytes(self) -> np.ndarray:
        """Exact byte counts [w_fast, priority_ring, rollout_path, search_workspace, component_cache, traj_buffer]."""
        ring_b = int(sum(x.nbytes for x in (
            self.tr_s_idx, self.tr_s_key, self.tr_vth_s, self.tr_sp_idx, self.tr_sp_key,
            self.tr_sp_slot, self.tr_vth_sp, self.tr_valid_m, self.tr_valid_a, self.tr_n_a,
            self.tr_hit_m, self.tr_self_m,
            self.tr_prio, self.tr_tick, self.tr_used, self.tr_full, self.tr_pred, self.tr_pred_n, self._in_path,
            self.ht_key, self.ht_slot, self._en_pk)))
        fringe_b = int(self.path_slots.nbytes + self.path_keys.nbytes
                       + self.cont_foff.nbytes + self.cont_eoff.nbytes + self.cont_goff.nbytes)
        explore_b = 0
        comp_b = int(sum(x.nbytes for x in (
            self.comp_ver, self.comp_sig, self.comp_len, self.comp_data,
            self.scomp_ver, self.scomp_sig, self.scomp_len, self.scomp_data)))
        traj_b = int(sum(x.nbytes for x in (
            self.traj_d0, self.traj_z, self.traj_q, self.traj_er, self.traj_rm, self.traj_dent,
            self.traj_eb, self.traj_bm, self.traj_dblk, self.traj_skey, self.traj_goal)))
        return np.array([int(self.w_fast.nbytes), ring_b, fringe_b, explore_b, comp_b, traj_b], dtype=np.int64)

    def _ht_clear(self) -> None:
        self.ht_key[...] = 0
        self.ht_slot[...] = -1

    def _ht_find(self, key: int) -> int:
        hk = self.ht_key
        slot = int(mix64(key)) & HT_MASK
        for _ in range(HT_CAP):
            k = int(hk[slot])
            if k == key:
                return int(self.ht_slot[slot])
            if k == 0:
                return -1
            slot = (slot + 1) & HT_MASK
        return -1

    def _ht_set(self, key: int, val: int) -> None:
        hk = self.ht_key
        slot = int(mix64(key)) & HT_MASK
        first_tomb = -1
        for _ in range(HT_CAP):
            k = int(hk[slot])
            if k == key:
                self.ht_slot[slot] = np.int16(val)
                return
            if k == -1 and first_tomb < 0:
                first_tomb = slot
            elif k == 0:
                dst = first_tomb if first_tomb >= 0 else slot
                hk[dst] = key
                self.ht_slot[dst] = np.int16(val)
                return
            slot = (slot + 1) & HT_MASK
        if first_tomb >= 0:
            hk[first_tomb] = key
            self.ht_slot[first_tomb] = np.int16(val)

    def _ht_del(self, key: int) -> None:
        hk = self.ht_key
        slot = int(mix64(key)) & HT_MASK
        for _ in range(HT_CAP):
            k = int(hk[slot])
            if k == key:
                hk[slot] = -1
                self.ht_slot[slot] = np.int16(-1)
                return
            if k == 0:
                return
            slot = (slot + 1) & HT_MASK

    def _clear_ring(self) -> None:
        self.tr_used[...] = 0
        self.tr_full[...] = 0
        self.tr_valid_m[...] = 0
        self.tr_n_a[...] = 0
        self.tr_hit_m[...] = 0
        self.tr_self_m[...] = 0
        self.tr_prio[...] = 0.0
        self.tr_tick[...] = 0
        self.tr_s_key[...] = 0
        self.tr_sp_key[...] = 0
        self.tr_sp_slot[...] = -1
        self.tr_pred_n[...] = 0
        self._has_hit = False
        self.n_slots = 0
        self._tick = 0
        self._ht_clear()
        self._last_root_key = 0
        self._last_root_vec = ()

    def reset_episode(self) -> None:
        """Reset transient STM w_fast, state-indexed priority ring, and component cache at episode / trial start."""
        self.w_fast[...] = 0.0
        self._clear_ring()
        self.init_es[...] = -1
        self.init_ep[...] = PL.POS_NONE
        self.has_init = False
        self.comp_ver[...] = -1
        self.comp_len[...] = 0
        self._comp_next = 0
        self.scomp_ver[...] = -1
        self.scomp_len[...] = 0
        self._scomp_next = 0
        self._last_ctx_ver = -1
        self._last_had_hit = False
        self.traj_n = 0
        self.set_cont_offsets(None, None, None)

    def set_cont_offsets(self, foff: np.ndarray | None, eoff: np.ndarray | None, goff: np.ndarray | None) -> None:
        """Set continuous sub-cell residuals for the current percept (None clears them to the integer grid)."""
        self.cont_foff[...] = 0.0
        self.cont_eoff[...] = 0.0
        self.cont_goff[...] = 0.0
        if foff is not None:
            self.cont_foff[:] = foff[:D_MAX]
        if eoff is not None:
            n = min(eoff.shape[0], NE_ACT)
            self.cont_eoff[:n] = eoff[:n, :D_MAX]
        if goff is not None:
            self.cont_goff[:] = goff[:D_MAX]
        self._cont_on = bool(np.any(self.cont_foff != 0.0) or np.any(self.cont_eoff != 0.0)
                             or np.any(self.cont_goff != 0.0))

    def set_init_entities(self, es: np.ndarray, ep: np.ndarray, ne: int) -> None:
        n = min(int(ne), NE_ACT)
        self.init_es[:n] = es[:n]
        self.init_ep[:n] = ep[:n]
        self.has_init = True

    def v_fast(self, idx: np.ndarray) -> float:
        wf = self.w_fast
        return TW0 * float(wf[idx[0]]) + TW1 * float(wf[idx[1]]) + TW2 * float(wf[idx[2]]) + TW3 * float(wf[idx[3]])

    def slot_v(self, slot: int) -> float:
        """Linear Dyna-2 state value V(s, g) = V_theta(s, g) + w_fast^T psi(s, g), clamped <= -1.0 for non-goal."""
        v = float(self.tr_vth_s[slot]) + self.v_fast(self.tr_s_idx[slot])
        return -1.0 if v > -1.0 else (-128.0 if v < -128.0 else v)

    def _add_pred(self, dst: int, src: int) -> None:
        if dst < 0 or src < 0 or dst == src:
            return
        pn = int(self.tr_pred_n[dst])
        row = self.tr_pred[dst]
        for j in range(pn):
            if int(row[j]) == src:
                return
        if pn < 16:
            row[pn] = np.int16(src)
            self.tr_pred_n[dst] = np.uint8(pn + 1)

    def _alloc_state_slot(self, s_key: int) -> int:
        slot = self._ht_find(s_key)
        if slot >= 0:
            self._tick += 1
            self.tr_tick[slot] = np.int32(self._tick)
            return slot
        if self.n_slots < K_SIM:
            slot = self.n_slots
            self.n_slots += 1
        else:
            ticks = np.where(self.tr_hit_m[:K_SIM] > 0, np.int32(1 << 30), self.tr_tick[:K_SIM])
            slot = int(np.argmin(ticks))
            old_key = int(self.tr_s_key[slot])
            if old_key != 0:
                self._ht_del(old_key)
                n_cur = self.n_slots
                self.tr_sp_slot[:n_cur][self.tr_sp_slot[:n_cur] == slot] = -1
            self.tr_valid_m[slot] = np.uint16(0)
            self.tr_n_a[slot] = np.uint8(0)
            self.tr_hit_m[slot] = np.uint16(0)
            self.tr_self_m[slot] = np.uint16(0)
            self.tr_full[slot] = np.uint8(0)
            self.tr_sp_key[slot, :] = 0
            self.tr_sp_slot[slot, :] = -1
            self.tr_pred_n[slot] = np.uint8(0)
        self._tick += 1
        self.tr_tick[slot] = np.int32(self._tick)
        self.tr_s_key[slot] = s_key
        self.tr_used[slot] = np.uint8(1)
        self._ht_set(s_key, slot)
        # Link any existing ring edges pointing to s_key into cached tr_sp_slot and tr_pred
        n_cur = self.n_slots
        if n_cur > 0:
            m_link = (self.tr_sp_key[:n_cur] == s_key)
            if bool(m_link.any()):
                self.tr_sp_slot[:n_cur][m_link] = np.int16(slot)
                for ps in np.flatnonzero(m_link.any(axis=1)).tolist():
                    self._add_pred(slot, ps)
        return slot

    def _state_best_q(self, slot: int, prefer_unexp: bool = False) -> tuple[float, int]:
        """Compute (max_{a in A(s)} Q(s, a, g), best_a) reading V(s', g) = V_theta(s', g) + w_fast^T psi(s', g)."""
        na_s = int(self.tr_n_a[slot])
        if na_s == 0:
            return self.slot_v(slot), -1
        hm = int(self.tr_hit_m[slot])
        sm = int(self.tr_self_m[slot])
        wf = self.w_fast
        tr_full = self.tr_full
        tr_vth_s = self.tr_vth_s
        v_cur = self.slot_v(slot)
        va_row = self.tr_valid_a[slot]
        sp_slot_row = self.tr_sp_slot[slot]
        sp_idx_row = self.tr_sp_idx[slot]
        vth_row = self.tr_vth_sp[slot]
        best_y = -1e9
        best_a = -1
        best_unexp = False
        for a in va_row[:na_s].tolist():
            unexp = False
            if (hm >> a) & 1:
                ya = -1.0
            elif (sm >> a) & 1:
                continue
            else:
                i0, i1, i2, i3 = sp_idx_row[a].tolist()
                vf = TW0 * float(wf[i0]) + TW1 * float(wf[i1]) + TW2 * float(wf[i2]) + TW3 * float(wf[i3])
                sp_slot = int(sp_slot_row[a])
                vth_sp = float(tr_vth_s[sp_slot]) if sp_slot >= 0 else float(vth_row[a])
                v_sp = vth_sp + vf
                if v_sp > -1.0:
                    v_sp = -1.0
                elif v_sp < -128.0:
                    v_sp = -128.0
                ya = -1.0 + v_sp
                unexp = (sp_slot < 0) or (int(tr_full[sp_slot]) == 0)
            if prefer_unexp:
                if ya > best_y + 1e-6 or (abs(ya - best_y) <= 1e-6 and unexp and not best_unexp):
                    best_y = ya
                    best_a = a
                    best_unexp = unexp
            elif ya > best_y:
                best_y = ya
                best_a = a
        if best_a < 0:
            best_y = -1.0 + v_cur
        if best_y > -1.0:
            best_y = -1.0
        elif best_y < -128.0:
            best_y = -128.0
        return best_y, best_a

    def _cached_step_action(self, slot: int, path_keys: np.ndarray) -> int:
        """Greedy action at a cached ring slot excluding successors already on the rollout path (no cycles), random
        tie-breaking that prefers successors not yet expanded in full."""
        na_s = int(self.tr_n_a[slot])
        if na_s == 0:
            return -1
        sm = int(self.tr_self_m[slot])
        hm = int(self.tr_hit_m[slot])
        wf = self.w_fast
        best_y = -1e9
        cands: list[int] = []
        unexp_c: list[bool] = []
        for a in self.tr_valid_a[slot, :na_s].tolist():
            if (sm >> a) & 1:
                continue
            if (hm >> a) & 1:
                ya = -1.0
                unexp = False
            else:
                nk = int(self.tr_sp_key[slot, a])
                if nk == 0 or bool(np.any(path_keys == nk)):
                    continue
                i0, i1, i2, i3 = self.tr_sp_idx[slot, a].tolist()
                sp_slot = int(self.tr_sp_slot[slot, a])
                vth_sp = float(self.tr_vth_s[sp_slot]) if sp_slot >= 0 else float(self.tr_vth_sp[slot, a])
                v_sp = vth_sp + TW0 * float(wf[i0]) + TW1 * float(wf[i1]) + TW2 * float(wf[i2]) + TW3 * float(wf[i3])
                v_sp = min(max(v_sp, -128.0), -1.0)
                ya = -1.0 + v_sp
                unexp = sp_slot < 0 or int(self.tr_full[sp_slot]) == 0
            if ya > best_y + 1e-6:
                best_y = ya
                cands = [a]
                unexp_c = [unexp]
            elif abs(ya - best_y) <= 1e-6:
                cands.append(a)
                unexp_c.append(unexp)
        if not cands:
            return -1
        pool = [a for a, u in zip(cands, unexp_c) if u] or cands
        return int(pool[self.rng.integers(len(pool))]) if len(pool) > 1 else int(pool[0])

    def push_transition(self, s_idx: np.ndarray, s_key: int, a: int, r: float, sp_idx: np.ndarray, sp_key: int,
                        hit: bool, self_loop: bool, vth_s: float, vth_sp: float, force_prio: float = 0.0) -> int:
        """Insert or update one action `a` in state `s_key`'s slot and recompute the Bellman residual (no backup)."""
        aa = int(a)
        if aa < 0 or aa >= A_MAX:
            aa = aa % A_MAX
        sk = int(s_key)
        if sk == 0 or sk == -1:
            sk = 1
        spk = int(sp_key)
        if spk == 0 or spk == -1:
            spk = 1
        slot = self._alloc_state_slot(sk)
        self.tr_s_idx[slot] = s_idx.astype(np.uint16)
        self.tr_vth_s[slot] = np.float32(vth_s)
        self.tr_sp_idx[slot, aa] = sp_idx.astype(np.uint16)
        spk_store = 0 if (self_loop or spk == sk) else spk
        self.tr_sp_key[slot, aa] = spk_store
        sp_sl = self._ht_find(spk_store) if spk_store != 0 else -1
        self.tr_sp_slot[slot, aa] = np.int16(sp_sl)
        if sp_sl >= 0:
            self._add_pred(sp_sl, slot)
        self.tr_vth_sp[slot, aa] = np.float32(0.0 if hit else vth_sp)
        bit = np.uint16(1 << aa)
        old_vm = int(self.tr_valid_m[slot])
        if (old_vm & int(bit)) == 0:
            na_s = int(self.tr_n_a[slot])
            self.tr_valid_a[slot, na_s] = np.uint8(aa)
            self.tr_n_a[slot] = np.uint8(na_s + 1)
        self.tr_valid_m[slot] = np.uint16(old_vm | int(bit))
        if hit:
            self.tr_hit_m[slot] = np.uint16(int(self.tr_hit_m[slot]) | int(bit))
            self._has_hit = True
        else:
            self.tr_hit_m[slot] = np.uint16(int(self.tr_hit_m[slot]) & (~int(bit) & 0xFFFF))
        if self_loop:
            self.tr_self_m[slot] = np.uint16(int(self.tr_self_m[slot]) | int(bit))
        else:
            self.tr_self_m[slot] = np.uint16(int(self.tr_self_m[slot]) & (~int(bit) & 0xFFFF))
        v_cur = self.slot_v(slot)
        best_y, _ = self._state_best_q(slot)
        prio = max(abs(best_y - v_cur), float(force_prio))
        self.tr_prio[slot] = np.float32(prio)
        return slot

    def push_state(self, s_idx: np.ndarray, s_key: int, vth_s: float, acts: np.ndarray,
                   sp_idxs: np.ndarray, sp_keys: np.ndarray, vth_sps: np.ndarray,
                   hits: np.ndarray, self_loops: np.ndarray) -> int:
        """Store all legal actions of state `s_key` in its transition ring slot (zero uncounted backups)."""
        sk = int(s_key)
        if sk == 0 or sk == -1:
            sk = 1
        slot = self._alloc_state_slot(sk)
        self.tr_s_idx[slot] = s_idx.astype(np.uint16)
        self.tr_vth_s[slot] = np.float32(vth_s)
        self.tr_sp_key[slot, :] = 0
        self.tr_sp_slot[slot, :] = -1
        vm, hm, sm, na_c = 0, 0, 0, 0
        n_a = acts.shape[0]
        va_row = self.tr_valid_a[slot]
        for i in range(n_a):
            aa = int(acts[i])
            if aa < 0 or aa >= A_MAX:
                continue
            bit = 1 << aa
            if (vm & bit) == 0:
                va_row[na_c] = np.uint8(aa)
                na_c += 1
            vm |= bit
            self.tr_sp_idx[slot, aa] = sp_idxs[i].astype(np.uint16)
            spk = int(sp_keys[i])
            is_h = bool(hits[i])
            is_s = bool(self_loops[i])
            spk_store = 0 if (is_s or spk == sk) else spk
            self.tr_sp_key[slot, aa] = spk_store
            sp_sl = self._ht_find(spk_store) if spk_store != 0 else -1
            self.tr_sp_slot[slot, aa] = np.int16(sp_sl)
            if sp_sl >= 0:
                self._add_pred(sp_sl, slot)
            self.tr_vth_sp[slot, aa] = np.float32(0.0 if is_h else float(vth_sps[i]))
            if is_h:
                hm |= bit
                self._has_hit = True
            if is_s:
                sm |= bit
        self.tr_valid_m[slot] = np.uint16(vm)
        self.tr_n_a[slot] = np.uint8(na_c)
        self.tr_hit_m[slot] = np.uint16(hm)
        self.tr_self_m[slot] = np.uint16(sm)
        self.tr_full[slot] = np.uint8(1)
        v_old = self.slot_v(slot)
        best_y, _ = self._state_best_q(slot)
        self.tr_prio[slot] = np.float32(abs(best_y - v_old))
        return slot

    def _backup_slot(self, slot: int) -> float:
        """Perform one counted semi-gradient SSP Bellman backup directly on w_fast."""
        if not int(self.tr_used[slot]) or int(self.tr_valid_m[slot]) == 0:
            self.tr_prio[slot] = np.float32(0.0)
            return 0.0
        si = self.tr_s_idx[slot]
        wf = self.w_fast
        i0, i1, i2, i3 = si.tolist()
        v_cur = float(self.tr_vth_s[slot]) + (
            TW0 * float(wf[i0]) + TW1 * float(wf[i1]) + TW2 * float(wf[i2]) + TW3 * float(wf[i3]))
        best_y, _ = self._state_best_q(slot)
        if best_y > -1.0:
            best_y = -1.0
        elif best_y < -128.0:
            best_y = -128.0
        delta = best_y - v_cur
        ad = delta if delta >= 0.0 else -delta
        self.backups_total += 1
        if ad > 1e-6:
            w0 = float(wf[i0]) + SW0 * delta
            w1 = float(wf[i1]) + SW1 * delta
            w2 = float(wf[i2]) + SW2 * delta
            w3 = float(wf[i3]) + SW3 * delta
            wf[i0] = np.float32(-128.0 if w0 < -128.0 else (128.0 if w0 > 128.0 else w0))
            wf[i1] = np.float32(-128.0 if w1 < -128.0 else (128.0 if w1 > 128.0 else w1))
            wf[i2] = np.float32(-128.0 if w2 < -128.0 else (128.0 if w2 > 128.0 else w2))
            wf[i3] = np.float32(-128.0 if w3 < -128.0 else (128.0 if w3 > 128.0 else w3))
        self.tr_prio[slot] = np.float32(0.0)
        if ad > PRIO_EPS:
            pn = int(self.tr_pred_n[slot])
            if pn > 0:
                prow = self.tr_pred[slot]
                for pi in range(pn):
                    ps = int(prow[pi])
                    if ps == slot or not int(self.tr_used[ps]) or int(self.tr_valid_m[ps]) == 0:
                        continue
                    # Predecessor priority is its own Bellman residual after this change, not the child's delta
                    by_ps, _ = self._state_best_q(ps)
                    r_ps = abs(by_ps - self.slot_v(ps))
                    if r_ps > float(self.tr_prio[ps]):
                        self.tr_prio[ps] = np.float32(r_ps)
        return ad

    def run_backups(self, budget: int, uniform: bool = False) -> int:
        """Execute up to `budget` prioritized (or uniform, for the G-D4 ablation) semi-gradient backups on w_fast."""
        uniform = bool(uniform or self.uniform_backups)
        n = self.n_slots
        if budget <= 0 or n == 0:
            return 0
        if not uniform:
            if float(np.max(self.tr_prio[:n])) <= PRIO_EPS:
                return 0
        done = 0
        prios_v = self.tr_prio[:n]
        used_v = self.tr_used[:n]
        tick_v = self.tr_tick[:n]
        for _ in range(int(budget)):
            if uniform:
                live = np.flatnonzero(used_v > 0)
                if live.size == 0:
                    break
                slot = int(live[self.rng.integers(live.size)])
            else:
                slot = int(np.argmax(prios_v))
                mx_p = float(prios_v[slot])
                if mx_p <= PRIO_EPS or not int(used_v[slot]):
                    break
                # Gauss-Seidel tie-break on top-priority slots
                top = np.flatnonzero(prios_v >= mx_p - 1e-5)
                if top.size > 1:
                    slot = int(top[int(np.argmax(tick_v[top]))])
            self._backup_slot(slot)
            done += 1
        return done

    def real_update(self, s_idx: np.ndarray, s_key: int, a: int, r: float, sp_idx: np.ndarray, sp_key: int,
                    hit: bool, self_loop: bool, vth_s: float, vth_sp: float, budget: int = 0) -> None:
        """Record a real transition, perform a 1-step real TD update, and optionally run B backups."""
        slot = self.push_transition(s_idx, s_key, a, r, sp_idx, sp_key, hit, self_loop, vth_s, vth_sp, force_prio=1.0)
        self._backup_slot(slot)
        self.real_updates += 1
        if budget > 0:
            self.run_backups(budget)

    def _state_vectors(self, ctx: PL.Ctx, nd: tuple, e_eff: np.ndarray, focal_e: np.ndarray,
                       q_g: np.ndarray, p_flags: np.ndarray | None = None) -> tuple:
        """Pack batch of N factored nodes into inputs for RelCore.v_potential.

        d_ent holds the pure kinematic distance ||x - x_i||_1 / v_max to each causally active entity (no waypoint
        legs through the goal and no hand-coded carry penalties); which entities matter and how much is left to the
        learned attention / potential heads of V_theta.
        """
        pos, v, car, es, ep = nd[0], nd[1], nd[2], nd[3], nd[4]
        n = pos.shape[0]
        d0 = PL.h_base(ctx, pos, use_portal=True, v=v)
        if self._cont_on and ctx.goal_kind == PL.GK_FOCAL_POS and int(ctx.d) > 0:
            # Continuous coordinates: replace the integer metric leg by the true sub-cell L1 distance
            d_c0 = int(ctx.d)
            xi = pos[:, :d_c0].astype(np.float64)
            gi = ctx.goal_pos[None, :d_c0].astype(np.float64)
            l1_i = np.abs(xi - gi).sum(axis=1)
            l1_c = np.abs((xi + self.cont_foff[None, :d_c0]) - (gi + self.cont_goff[None, :d_c0])).sum(axis=1)
            d0 = np.maximum(d0 + (l1_c - l1_i) / max(float(ctx.vmax), 1.0), 0.0)
        gmask = PL.is_goal(ctx, nd)
        if ctx.goal_kind == PL.GK_ENT:
            d0 = np.where(gmask, 0.0, 1.0)
        na_c = int(ctx.na)
        cid = int(ctx.ctx_id)
        csig = ctx.ix_sig
        if cid == 0 or self._en_pk_id != cid or self._en_pk_sig != csig:
            ix_nd = (ctx.ix_type[:na_c, :PL.PC] != 0) & (ctx.ix_type[:na_c, :PL.PC] != CA.EF_DROP)
            self._en_pk = (ix_nd[:, :, None] & ctx.ix_ok[:na_c, :PL.PC, :]).any(axis=0)
            self._en_pk_id = cid
            self._en_pk_sig = csig
        ne = min(int(ctx.ne), NE_ACT)
        z_self = np.broadcast_to(focal_e[None, :], (n, D)).copy()
        valid_c = (car >= 0) & (car < ctx.ne)
        if bool(valid_c.any()) and e_eff.shape[0] > 0:
            ci_idx = np.flatnonzero(valid_c)
            kps = es[ci_idx, car[ci_idx]]
            ok_kp = (kps >= 0) & (kps < e_eff.shape[0])
            if bool(ok_kp.any()):
                ci_ok = ci_idx[ok_kp]
                if int(ctx.d) > 0:
                    z_self[ci_ok] = e_eff[kps[ok_kp]]
                else:
                    z_self[ci_ok] = snorm(focal_e[None, :] + e_eff[kps[ok_kp]])[0]
        q_b = np.broadcast_to(q_g[None, :], (n, D))
        ne_w = max(ne, 1)
        e_rel = np.zeros((n, ne_w, D), dtype=np.float64)
        rel_mask = np.zeros((n, ne_w), dtype=bool)
        d_ent = np.zeros((n, ne_w), dtype=np.float64)
        e_blk = np.zeros((n, ne_w, D), dtype=np.float64)
        blk_mask = np.zeros((n, ne_w), dtype=bool)
        if ne > 0 and e_eff.shape[0] > 0:
            gj = int(ctx.goal_j)
            d_c = int(ctx.d)
            inv_vm = (1.0 / max(float(ctx.vmax), 1.0)) if d_c > 0 else 1.0
            es_n = es[:, :ne]
            ep_n = ep[:, :ne]
            pj = np.clip(es_n, 0, e_eff.shape[0] - 1)
            pj_pc = np.clip(es_n, 0, PL.PC - 1)
            p_ok = (es_n >= 0) & (es_n < e_eff.shape[0]) & (ep_n[:, :, 0] != PL.POS_NONE)
            # State-conditioned E_rel(s): non-acquirable blockers, movables (kfp), goal entity, or useful interactions
            mov_m = (ctx.kfp[:PL.PC, 0, 1] > 0) | (ctx.kfp[:PL.PC, 1, 1] > 0)
            kc_idx = np.zeros(n, dtype=np.int64)
            if bool(valid_c.any()):
                ci_k = np.flatnonzero(valid_c)
                kc_idx[ci_k] = np.clip(es[ci_k, car[ci_k]] + 1, 0, ctx.ix_ok.shape[2] - 1)
            # Causally useful under any carry condition (not only the current one), so unpicked keys stay in E_rel
            # while a decoy or vetoed item is held
            has_en = self._en_pk[pj_pc].any(axis=-1)
            non_acq_blk = (~ctx.pass_any[pj_pc]) & (~ctx.acq_ok[pj_pc])
            causal_m = p_ok & (non_acq_blk | mov_m[pj_pc] | has_en)
            if 0 <= gj < ne:
                causal_m[:, gj] |= p_ok[:, gj]
            is_blk = causal_m & non_acq_blk
            emb = e_eff[pj]
            # Unified active-entity set E_act with pure kinematic d_i = ||x - x_i||_1 / v_max
            e_rel[:, :ne, :] = np.where(causal_m[:, :, None], emb, 0.0)
            rel_mask[:, :ne] = causal_m
            if d_c > 0:
                if self._cont_on:
                    xf = pos[:, None, :d_c].astype(np.float64) + self.cont_foff[None, None, :d_c]
                    ef = ep_n[:, :, :d_c].astype(np.float64) + self.cont_eoff[None, :ne, :d_c]
                    dist = np.abs(xf - ef).sum(axis=2)
                else:
                    dist = np.abs(pos[:, None, :d_c] - ep_n[:, :, :d_c]).sum(axis=2).astype(np.float64)
                d_ent[:, :ne] = np.where(causal_m, dist * inv_vm, 0.0)
            e_blk[:, :ne, :] = np.where(is_blk[:, :, None], emb, 0.0)
            blk_mask[:, :ne] = is_blk
        z_dummy = np.zeros((n, ne_w), dtype=np.float64)
        return d0, z_self, q_b, e_rel, rel_mask, d_ent, e_blk, blk_mask, z_dummy, gmask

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

    def eval_v_theta(self, core, ctx: PL.Ctx, nd: tuple, e_eff: np.ndarray, focal_e: np.ndarray,
                     q_g: np.ndarray) -> np.ndarray:
        d0, z_self, q_b, e_rel, rel_mask, d_ent, e_blk, blk_mask, d_blk, gmask = self._state_vectors(
            ctx, nd, e_eff, focal_e, q_g)
        return core.v_potential(d0, z_self, q_b, e_rel, rel_mask, e_blk, blk_mask, gmask,
                                d_ent=d_ent, d_blk=d_blk)

    def node_tiles(self, ctx: PL.Ctx, nd: tuple, row_idx: int, goal_key: int,
                   p_flags: np.ndarray | None = None) -> tuple[np.ndarray, int]:
        pos = nd[0][row_idx]
        v = int(nd[1][row_idx])
        car = int(nd[2][row_idx])
        es = nd[3][row_idx]
        ep = nd[4][row_idx]
        v2 = int(nd[5][row_idx])
        cproto = int(es[car]) if (0 <= car < ctx.ne) else -1
        if self.has_init:
            cm = causal_entity_mask(ctx, es, ep, car, p_flags=p_flags, init_es=self.init_es)
            mh = delta_mut_hash(es, ep, self.init_es, self.init_ep, ctx.ne, ctx.d,
                                causal_mask=cm, pass_any=(ctx.pass_any | ctx.acq_ok))
        else:
            mh = 0
        if self._cont_on:
            pos = pos.astype(np.float64) + self.cont_foff[: pos.shape[0]]
        return tile_indices(pos, ctx.d, v, cproto, mh, v2, goal_key)

    def node_tiles_batch(self, ctx: PL.Ctx, nd: tuple, goal_key: int,
                         p_flags: np.ndarray, parent_nd: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized multi-scale tile indices for a batch of N factored nodes (reuses parent mh when unchanged)."""
        pos, v, car, es, ep, v2 = nd[0], nd[1], nd[2], nd[3], nd[4], nd[5]
        n = pos.shape[0]
        ne = min(int(ctx.ne), NE_ACT)
        cproto = np.full(n, -1, dtype=np.int64)
        valid_c = (car >= 0) & (car < ne)
        if bool(valid_c.any()):
            vc_i = np.flatnonzero(valid_c)
            cproto[vc_i] = es[vc_i, car[vc_i]]
        mh = np.zeros(n, dtype=np.int64)
        if self.has_init and ne > 0:
            pa_mh = ctx.pass_any | ctx.acq_ok
            if parent_nd is not None:
                p_car = int(parent_nd[2][0])
                p_es = parent_nd[3][0]
                p_ep = parent_nd[4][0]
                p_cm = causal_entity_mask(ctx, p_es, p_ep, p_car, p_flags=p_flags, init_es=self.init_es)
                p_mh = delta_mut_hash(p_es, p_ep, self.init_es, self.init_ep, ne, ctx.d,
                                      causal_mask=p_cm, pass_any=pa_mh)
                mh[:] = p_mh
                d_c = max(int(ctx.d), 1)
                same_car = (car == p_car)
                same_es = np.all(es[:, :ne] == p_es[None, :ne], axis=1)
                same_ep = np.all(ep[:, :ne, :d_c] == p_ep[None, :ne, :d_c], axis=(1, 2))
                changed_i = np.flatnonzero(~(same_car & same_es & same_ep))
                for i in changed_i.tolist():
                    cm = causal_entity_mask(ctx, es[i], ep[i], int(car[i]), p_flags=p_flags, init_es=self.init_es)
                    mh[i] = delta_mut_hash(es[i], ep[i], self.init_es, self.init_ep, ne, ctx.d,
                                           causal_mask=cm, pass_any=pa_mh)
            else:
                for i in range(n):
                    cm = causal_entity_mask(ctx, es[i], ep[i], int(car[i]), p_flags=p_flags, init_es=self.init_es)
                    mh[i] = delta_mut_hash(es[i], ep[i], self.init_es, self.init_ep, ne, ctx.d,
                                           causal_mask=cm, pass_any=pa_mh)
        if self._cont_on:
            pos = pos.astype(np.float64) + self.cont_foff[None, : pos.shape[1]]
        return tile_indices_batch(pos, ctx.d, v, cproto, mh, v2, goal_key)

    def record_traj(self, d0: float, z_self: np.ndarray, q_g: np.ndarray, e_rel: np.ndarray,
                    rel_mask: np.ndarray, d_ent: np.ndarray, e_blk: np.ndarray, blk_mask: np.ndarray,
                    d_blk: np.ndarray, is_g: bool, skey: int = 0) -> None:
        if self.traj_n >= self.traj_cap:
            return
        i = self.traj_n
        self.traj_d0[i] = np.float32(d0)
        self.traj_z[i] = z_self.astype(np.float32)
        self.traj_q[i] = q_g.astype(np.float32)
        nw = min(e_rel.shape[0], NE_ACT)
        self.traj_er[i, ...] = 0.0
        self.traj_rm[i, ...] = False
        self.traj_dent[i, ...] = 0.0
        self.traj_eb[i, ...] = 0.0
        self.traj_bm[i, ...] = False
        self.traj_dblk[i, ...] = 0.0
        self.traj_er[i, :nw] = e_rel[:nw].astype(np.float32)
        self.traj_rm[i, :nw] = rel_mask[:nw]
        self.traj_dent[i, :nw] = d_ent[:nw].astype(np.float32)
        self.traj_eb[i, :nw] = e_blk[:nw].astype(np.float32)
        self.traj_bm[i, :nw] = blk_mask[:nw]
        self.traj_dblk[i, :nw] = d_blk[:nw].astype(np.float32)
        self.traj_skey[i] = int(skey)
        self.traj_goal[i] = bool(is_g)
        self.traj_n = i + 1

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

    def _expand_eval(self, core, ctx: PL.Ctx, nd_c: tuple, ck: int, e_eff: np.ndarray, focal_e: np.ndarray,
                     q_g: np.ndarray, goal_key: int, p_flags: np.ndarray, act_mask: np.ndarray) -> tuple:
        """Simulate every allowed action of node nd_c through the learned model and score successors with V_theta."""
        na = int(ctx.na)
        is_ev = (ctx.goal_kind == PL.GK_EVENT)
        nd2, _, valid, _, ak_n, aok_n, _ = PL.expand(ctx, PL.node_key(*nd_c, ctx.d, ctx.ne), nd_c, ctx.use_override)
        ok_i = np.flatnonzero(valid & act_mask[:na])
        if ok_i.size == 0:
            return ok_i, None, None, None, None, None, None
        sub_nd = (nd2[0][ok_i], nd2[1][ok_i], nd2[2][ok_i], nd2[3][ok_i], nd2[4][ok_i], nd2[5][ok_i])
        hits = (aok_n[ok_i] & (ok_i == ctx.ev_a) & (ak_n[ok_i] == ctx.ev_k)) if is_ev else PL.is_goal(ctx, sub_nd)
        d0_s, z_s, q_s, er_s, rm_s, de_s, eb_s, bm_s, db_s, gm_s = self._state_vectors(
            ctx, sub_nd, e_eff, focal_e, q_g, p_flags=p_flags)
        vths = core.v_potential(d0_s, z_s, q_s, er_s, rm_s, eb_s, bm_s, gm_s, d_ent=de_s, d_blk=db_s)
        sp_idxs, sp_keys = self.node_tiles_batch(ctx, sub_nd, goal_key, p_flags, parent_nd=nd_c)
        b_self = (sp_keys == ck) & (~hits)
        return ok_i, sub_nd, hits, vths, sp_idxs, sp_keys, b_self

    def _rollouts(self, core, ctx: PL.Ctx, nd0: tuple, key0: int, idx0: np.ndarray, vth0: float,
                  e_eff: np.ndarray, focal_e: np.ndarray, q_g: np.ndarray, goal_key: int,
                  legal_mask: np.ndarray, p_flags: np.ndarray, b_rem: int) -> None:
        """Budgeted RTDP trajectory sampling from s0 through the learned model; all backups via `run_backups`.

        Rollouts only push transitions into the ring (zero backups while simulating). States already held in full
        in the ring (tr_full == 1) are stepped through cheaply with the cached successor values (one model step to
        carry the world state, no V_theta evaluation, preferring unexpanded successors on ties); only an uncached
        state is expanded and scored with V_theta (exp_used += 1). After the rollouts,
        all <= B backups then run through `run_backups` (prioritized sweeping, or uniform for the G-D4 ablation) on
        the same simulated state set. Cached stepping never steps back into a state already on the rollout path.
        Total backups <= b_rem and V_theta expansions <= b_rem.
        """
        na = int(ctx.na)
        base_ok = (~ctx.commit[:na]) & (~ctx.forbid[:na])
        root_ok = base_ok & legal_mask[:na]
        exp_used = 0
        path_keys = self.path_keys
        stall = 0
        while exp_used < b_rem:
            nd_c = nd0
            ck = int(key0)
            cidx = idx0
            cvth = float(vth0)
            path_n = 0
            exp_before = exp_used
            for depth in range(ROLLOUT_MAX_DEPTH):
                sl = self._ht_find(ck)
                if sl >= 0 and int(self.tr_full[sl]) == 1:
                    # Cached state: step through the ring without a V_theta evaluation
                    path_keys[path_n] = ck
                    path_n += 1
                    if int(self.tr_hit_m[sl]) != 0:
                        break
                    a = self._cached_step_action(sl, path_keys[:path_n])
                    if a < 0:
                        break
                    nk = int(self.tr_sp_key[sl, a])
                    nd2 = PL.expand(ctx, PL.node_key(*nd_c, ctx.d, ctx.ne), nd_c, ctx.use_override)[0]
                    nd_c = (nd2[0][a : a + 1], nd2[1][a : a + 1], nd2[2][a : a + 1],
                            nd2[3][a : a + 1], nd2[4][a : a + 1], nd2[5][a : a + 1])
                    cidx = self.tr_sp_idx[sl, a].astype(np.int32)
                    cvth = float(self.tr_vth_sp[sl, a])
                    ck = nk
                    continue
                if exp_used >= b_rem:
                    break
                out = self._expand_eval(core, ctx, nd_c, ck, e_eff, focal_e, q_g, goal_key, p_flags,
                                        root_ok if depth == 0 else base_ok)
                exp_used += 1
                self.lookahead_expansions += 1
                ok_i = out[0]
                if ok_i.size == 0:
                    break
                _, sub_nd, hits, vths, sp_idxs, sp_keys, b_self = out
                self.push_state(cidx, ck, cvth, ok_i, sp_idxs, sp_keys, vths, hits, b_self)
                path_keys[path_n] = ck
                path_n += 1
                if bool(hits.any()):
                    break
                # Greedy successor under V_theta + w_fast with random tie-breaking
                vf = self.w_fast[sp_idxs] @ TILE_W
                v_sp = np.clip(vths + vf, -128.0, -1.0)
                q_m = np.where(b_self, -1e9, -1.0 + v_sp)
                best = float(np.max(q_m))
                if best <= -1e8:
                    break
                tied = np.flatnonzero(q_m >= best - 1e-6)
                pick = int(tied[self.rng.integers(tied.size)]) if tied.size > 1 else int(tied[0])
                nk = int(sp_keys[pick])
                if bool(np.any(path_keys[:path_n] == nk)):
                    break
                nd_c = (sub_nd[0][pick : pick + 1], sub_nd[1][pick : pick + 1], sub_nd[2][pick : pick + 1],
                        sub_nd[3][pick : pick + 1], sub_nd[4][pick : pick + 1], sub_nd[5][pick : pick + 1])
                ck = nk
                cidx = sp_idxs[pick]
                cvth = float(vths[pick])
            if exp_used == exp_before:
                stall += 1
                if stall >= 3:
                    break
            else:
                stall = 0
        # All <= B counted backups run after simulation, so prioritized and uniform replay see the same state set
        self.run_backups(b_rem)

    def plan_and_select(self, core, ctx: PL.Ctx, nd0: tuple, e_eff: np.ndarray, focal_e: np.ndarray,
                        q_g: np.ndarray, legal_mask: np.ndarray, goal_key: int, budget: int,
                        ctx_ver: int = 0) -> tuple[int, float]:
        """Run strict B-budgeted RTDP Dyna-2 rollouts + prioritized SSP backups on w_fast, then pick argmax Q(s0, a, g).

        Strictly respects `budget = cfg.dyna_b`: total simulated backups never exceed `budget` (0 when budget == 0),
        and model expansions never exceed `budget`. Uses pure linear Dyna-2 V(s, g) = V_theta(s, g) + w_fast^T psi(s, g)
        with true undiscounted SSP Bellman equations (r = -1). Never returns a reachability verdict: `_last_had_hit`
        only reports whether any simulated trajectory under the current model version has reached the goal.
        """
        if not self.has_init:
            self.set_init_entities(nd0[3][0], nd0[4][0], ctx.ne)
        legal = np.flatnonzero(legal_mask)
        if legal.size == 0:
            return -1, -1e9
        ver_h = _hash_ver(ctx_ver)
        p_flags = proto_causal_flags(ctx)
        d0_0, z_0, q_0, er_0, rm_0, de_0, eb_0, bm_0, db_0, gm_0 = self._state_vectors(
            ctx, nd0, e_eff, focal_e, q_g, p_flags=p_flags)
        vth0 = float(core.v_potential(d0_0, z_0, q_0, er_0, rm_0, eb_0, bm_0, gm_0, d_ent=de_0, d_blk=db_0)[0])
        idx0, key0 = self.node_tiles(ctx, nd0, 0, goal_key, p_flags=p_flags)
        self._last_root_key = int(key0)
        self._last_root_vec = (idx0, key0, vth0, float(d0_0[0]), z_0[0].copy(), q_g.copy(),
                               er_0[0].copy(), rm_0[0].copy(), de_0[0].copy(),
                               eb_0[0].copy(), bm_0[0].copy(), db_0[0].copy(),
                               goal_key, focal_e.copy())
        na = int(ctx.na)
        acts = np.arange(na, dtype=np.int64)
        if ver_h != self._last_ctx_ver:
            self._last_ctx_ver = ver_h
            self._clear_ring()
        out0 = self._expand_eval(core, ctx, nd0, int(key0), e_eff, focal_e, q_g, goal_key, p_flags,
                                 legal_mask[:na])
        ok0_i = out0[0]
        if ok0_i.size == 0:
            self._last_had_hit = False
            return -1, -1e9
        _, sub0, hits0, vths0, sp_idx0, sp_key0, _ = out0
        has_immediate_hit = bool(hits0.any())
        b_rem = max(int(budget), 0)
        if b_rem > 0 and not has_immediate_hit:
            # Cache the root expansion in the ring so rollouts step from it without re-evaluating s0
            self.push_state(idx0, int(key0), vth0, ok0_i, sp_idx0, sp_key0, vths0, hits0, out0[6])
            self._rollouts(core, ctx, nd0, int(key0), idx0, vth0, e_eff, focal_e, q_g, goal_key,
                           legal_mask, p_flags, b_rem)
        self._last_had_hit = bool(has_immediate_hit or self._has_hit)
        # 1-step lookahead evaluation strictly via Q(s0, a, g) = -1 + (0 if hit else V_theta(s', g) + w_fast^T psi(s', g))
        q_vals = np.full(na, -1e9, dtype=np.float64)
        vfast_s = self.w_fast[sp_idx0] @ TILE_W
        for m_i in range(ok0_i.size):
            aa = int(acts[ok0_i[m_i]])
            if bool(hits0[m_i]):
                qa = -1.0
            elif int(sp_key0[m_i]) == int(key0):
                qa = -1e6
            else:
                v_sp = float(vths0[m_i]) + float(vfast_s[m_i])
                if v_sp > -1.0:
                    v_sp = -1.0
                elif v_sp < -128.0:
                    v_sp = -128.0
                qa = -1.0 + v_sp
            q_vals[aa] = qa
        best_q = float(np.max(q_vals[legal]))
        if best_q <= -1e5:
            return -1, -1e9
        tied = legal[q_vals[legal] >= best_q - 1e-6]
        best_a = int(tied[self.rng.integers(tied.size)]) if tied.size > 1 else int(tied[0])
        return best_a, best_q

    def _explore_target_pos(self, ctx: PL.Ctx, nd0: tuple, mode: int) -> np.ndarray | None:
        """Select nearest candidate target position for table-free exploration rollouts (zero PL.h_ix calls)."""
        if ctx.d <= 0:
            return None
        p0 = nd0[0][0]
        d = int(ctx.d)
        if mode == PL.XT_IX:
            es0, ep0 = nd0[3][0], nd0[4][0]
            car0 = int(nd0[2][0])
            pref_k = int(ctx.ix_pref_k)
            best_d = 1e18
            best_pos = None
            comp = self.start_comp_cached(ctx, p0, es0, ep0)
            cand = np.flatnonzero(ctx.ix_cand[: int(ctx.na)] & ~ctx.forbid[: int(ctx.na)])
            kc0 = (int(es0[car0]) if 0 <= car0 < ctx.ne else -1) + 1
            for pass_i in range(3):
                for j in range(ctx.ne):
                    if int(ep0[j, 0]) == PL.POS_NONE or j == car0:
                        continue
                    kj = int(es0[j])
                    # Skip entities whose every candidate interaction is already tried, and entities behind closed
                    # barriers (not reachable from the focal open component)
                    if cand.size and kj > 0:
                        keys = PL.ix_key(cand, np.full(cand.size, kj, dtype=np.int64),
                                         np.full(cand.size, kc0, dtype=np.int64))
                        if bool(PL._in_sorted(keys, ctx.ix_tried).all()):
                            continue
                    if not self.ent_reachable(ctx, ep0[j], comp):
                        continue
                    if pass_i == 0:
                        if pref_k <= 0 or kj != pref_k:
                            continue
                    elif pass_i == 1:
                        # Prefer blocking entities (e.g. unexplored doors) when carrying, else any non-passable/acquirable entity
                        if not (0 < kj < PL.PC):
                            continue
                        if car0 >= 0 and (bool(ctx.pass_any[kj]) or bool(ctx.acq_ok[kj])):
                            continue
                        if car0 < 0 and bool(ctx.pass_any[kj]) and not bool(ctx.acq_ok[kj]):
                            continue
                    dist = float(np.abs(p0[:d] - ep0[j, :d]).sum())
                    if dist < best_d:
                        best_d = dist
                        best_pos = ep0[j]
                if best_pos is not None:
                    return best_pos
            return None
        if mode == PL.XT_NOVEL:
            es0, ep0 = nd0[3][0], nd0[4][0]
            best_d = 1e18
            best_pos = None
            for j in range(ctx.ne):
                if int(ep0[j, 0]) == PL.POS_NONE:
                    continue
                kj = int(es0[j])
                if 0 < kj < PL.PC and bool(ctx.novel[kj].any()):
                    dist = float(np.abs(p0[:d] - ep0[j, :d]).sum())
                    if dist < best_d:
                        best_d = dist
                        best_pos = ep0[j]
            return best_pos
        return None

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

    @staticmethod
    def _explore_hits(ctx: PL.Ctx, sub_nd: tuple, nov_sub: np.ndarray, mode: int) -> np.ndarray:
        if mode == PL.XT_NOVEL:
            return nov_sub
        if mode == PL.XT_IX:
            return PL.ix_untried(ctx, sub_nd)
        if mode == PL.XT_FREE:
            return PL.unattempted(ctx, sub_nd[0], sub_nd[1]) & PL.free_pose(ctx, sub_nd[0], sub_nd[4])
        return PL.unattempted(ctx, sub_nd[0], sub_nd[1])

    def plan_explore(self, ctx: PL.Ctx, nd0: tuple, mode: int, legal_mask: np.ndarray,
                     max_exp: int = 32) -> int:
        """Table-free in-place short forward rollouts for XT_FREE/XT_ANY/XT_NOVEL/XT_IX (0 graph search, 0 PL.h_ix)."""
        legal = np.flatnonzero(legal_mask)
        if legal.size == 0:
            return -1
        na = int(ctx.na)
        base_ok = (~ctx.commit[:na]) & (~ctx.forbid[:na])
        d = int(ctx.d)

        # 1-step immediate check
        k0_arr = PL.node_key(*nd0, d, ctx.ne)
        nd1, _, val1, nov1, _, _, _ = PL.expand(ctx, k0_arr, nd0, ctx.use_override)
        ok1 = val1 & base_ok & legal_mask[:na]
        ok1_i = np.flatnonzero(ok1)
        if ok1_i.size == 0:
            return -1
        sub1 = (nd1[0][ok1_i], nd1[1][ok1_i], nd1[2][ok1_i], nd1[3][ok1_i], nd1[4][ok1_i], nd1[5][ok1_i])
        k0 = int(k0_arr[0])
        k1s = PL.node_key(*sub1, d, ctx.ne)
        h1 = np.flatnonzero(self._explore_hits(ctx, sub1, nov1[ok1_i], mode) & (k1s != k0))
        if h1.size > 0:
            return int(ok1_i[int(h1[0])])
        exp_cap = max(int(max_exp), 0)
        if exp_cap == 0:
            return -1

        tgt = self._explore_target_pos(ctx, nd0, mode)
        n_roll = min(max(exp_cap // 14, 1), 8, exp_cap)
        max_depth = 14
        # Vectorized K-rollout in-place stepping (O(K) local state, zero graph search, zero PL.h_ix, counted in lookahead)
        cur_pos = np.repeat(nd0[0], n_roll, axis=0)
        cur_v = np.repeat(nd0[1], n_roll, axis=0)
        cur_car = np.repeat(nd0[2], n_roll, axis=0)
        cur_es = np.repeat(nd0[3], n_roll, axis=0)
        cur_ep = np.repeat(nd0[4], n_roll, axis=0)
        cur_v2 = np.repeat(nd0[5], n_roll, axis=0)
        ck_arr = np.full(n_roll, k0, dtype=np.int64)
        prev_arr = np.zeros(n_roll, dtype=np.int64)
        first_a = np.full(n_roll, -1, dtype=np.int64)
        alive = np.ones(n_roll, dtype=bool)
        adj_off = 1.0 if mode in (PL.XT_IX, PL.XT_NOVEL) else 0.0
        dist0 = max(float(np.abs(nd0[0][0, :d] - tgt[:d]).sum()) - adj_off, 0.0) if (tgt is not None and d > 0) else 0.0
        best_roll_dist = dist0
        best_roll_a = -1
        exp_done = 0
        for dep in range(1, max_depth + 1):
            if exp_done >= exp_cap:
                break
            act_r = np.flatnonzero(alive)
            if act_r.size == 0:
                break
            rem_e = exp_cap - exp_done
            if act_r.size > rem_e:
                act_r = act_r[:rem_e]
            m_b = int(act_r.size)
            exp_done += m_b
            self.lookahead_expansions += m_b
            nd_cur = (cur_pos[act_r], cur_v[act_r], cur_car[act_r],
                      cur_es[act_r], cur_ep[act_r], cur_v2[act_r])
            nd_n, _, val_n, nov_n, _, _, _ = PL.expand(ctx, ck_arr[act_r], nd_cur, ctx.use_override)
            ok_n = val_n & np.tile(base_ok, m_b)
            if dep == 1:
                ok_n &= np.tile(legal_mask[:na], m_b)
            ok_ni = np.flatnonzero(ok_n)
            if ok_ni.size == 0:
                break
            sub_n = (nd_n[0][ok_ni], nd_n[1][ok_ni], nd_n[2][ok_ni],
                     nd_n[3][ok_ni], nd_n[4][ok_ni], nd_n[5][ok_ni])
            nkeys = PL.node_key(*sub_n, d, ctx.ne)
            par_k = ck_arr[act_r[ok_ni // na]]
            hn = np.flatnonzero(self._explore_hits(ctx, sub_n, nov_n[ok_ni], mode) & (nkeys != par_k))
            if hn.size > 0:
                ri = int(ok_ni[int(hn[0])])
                r_idx = int(act_r[ri // na])
                return int(ri % na) if dep == 1 else int(first_a[r_idx])
            if tgt is not None and d > 0:
                par_car = cur_car[act_r[ok_ni // na]]
                mv_i = np.flatnonzero((nkeys != par_k) & (sub_n[2] == par_car))
                if mv_i.size > 0:
                    d_mv = np.maximum(np.abs(sub_n[0][mv_i, :d] - tgt[None, :d]).sum(axis=1).astype(np.float64) - adj_off, 0.0)
                    bm_i = int(np.argmin(d_mv))
                    if float(d_mv[bm_i]) < best_roll_dist - 1e-9:
                        best_roll_dist = float(d_mv[bm_i])
                        ri_b = int(ok_ni[int(mv_i[bm_i])])
                        r_b = int(act_r[ri_b // na])
                        best_roll_a = int(ri_b % na) if dep == 1 else int(first_a[r_b])
            # Advance each alive rollout in-place by one greedy/noisy/exploratory step
            for bi in range(m_b):
                r_idx = int(act_r[bi])
                lo = bi * na
                hi = lo + na
                in_b = np.flatnonzero((ok_ni >= lo) & (ok_ni < hi))
                if d > 0 and in_b.size > 0:
                    in_b = in_b[sub_n[2][in_b] == int(cur_car[r_idx])]
                if in_b.size == 0:
                    alive[r_idx] = False
                    continue
                b_keys = nkeys[in_b]
                ck_r = int(ck_arr[r_idx])
                pk_r = int(prev_arr[r_idx])
                nl = in_b[(b_keys != ck_r) & (b_keys != pk_r)]
                cand = nl if nl.size > 0 else in_b[b_keys != ck_r]
                if cand.size == 0:
                    alive[r_idx] = False
                    continue
                if tgt is not None and d > 0:
                    dists = np.abs(sub_n[0][cand, :d] - tgt[None, :d]).sum(axis=1).astype(np.float64)
                    if r_idx > 0:
                        noise_hi = 2.5 if r_idx >= 4 else 1.1
                        for ci_n in range(cand.size):
                            dists[ci_n] += noise_hi * self.rng.uniform()
                    pick = int(cand[int(np.argmin(dists))])
                else:
                    pick = int(cand[self.rng.integers(cand.size)])
                if dep == 1:
                    first_a[r_idx] = int(ok_ni[pick]) % na
                prev_arr[r_idx] = ck_r
                ck_arr[r_idx] = int(nkeys[pick])
                cur_pos[r_idx] = sub_n[0][pick]
                cur_v[r_idx] = sub_n[1][pick]
                cur_car[r_idx] = sub_n[2][pick]
                cur_es[r_idx] = sub_n[3][pick]
                cur_ep[r_idx] = sub_n[4][pick]
                cur_v2[r_idx] = sub_n[5][pick]
        if tgt is not None and d > 0:
            if best_roll_a >= 0:
                return best_roll_a
            nl = np.flatnonzero(k1s != k0)
            if nl.size > 0:
                dists1 = np.maximum(np.abs(sub1[0][nl, :d] - tgt[None, :d]).sum(axis=1).astype(np.float64) - adj_off, 0.0)
                bi = int(np.argmin(dists1))
                if float(dists1[bi]) < dist0 - 1e-9:
                    return int(ok1_i[int(nl[bi])])
        return -1
