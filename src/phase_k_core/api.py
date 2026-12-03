"""K.1 agent: perception -> scope/alignment -> prior + overrides -> graph -> action; learning from transitions.

Episode protocol used by the runner:  begin_episode(); loop { a = select(obs); observe(next_obs) }; end_episode().
Weights-frozen mode disables scorer training, canonical-bank writes, persistent scope creation and
persistent override writes; live episode state (ephemeral scope tables, episode override table, value
tables) keeps updating from observed transitions.
"""

from __future__ import annotations

import time

import numpy as np

from . import interface as IO
from . import persist as PZ
from . import planner as PL
from .effects import Kinematics
from .override import MK_ROTATE, MK_TRANSLATE, OverrideTable
from .relcore import Scorer
from .state import E_MAX, EPH, PROTO_CAP, SCOPE_CAP, Rng, hash_seq, perceive, phi_of_pairs

PERSISTENT_BUDGET_BYTES = 5 * 1024 * 1024
(ST_STEPS, ST_INFER, ST_PROBES, ST_SURPRISE, ST_SOLVES, ST_XSOLVES, ST_LRTA, ST_RANDOM, ST_OPT, ST_CANON_W, ST_OVR_W,
 ST_DESTRUCT, ST_SOLVE_ITERS, ST_EPISODES, ST_REBUILDS, ST_ROWS) = range(16)
N_ST = 16
(EP_STEPS, EP_PROBES, EP_SURPRISE, EP_ALIGN_DONE, EP_SOLVES, EP_XSOLVES, EP_LRTA, EP_FALLBACK) = range(8)
N_EP = 8
K_UNKNOWN, K_ROTATE, K_TRANSLATE, K_STAY = 0, 1, 2, 3


class Config:
    def __init__(self, seed: int = 0, backend: int = 0, use_align: int = 1, use_override: int = 1, sweep: int = 1,
                 planner_lrta: int = 0, ewc_mode: int = 0, destructive: int = 0, canon_write: int = 1,
                 freeze_weights: int = 0, curiosity: int = 1) -> None:
        self.seed = int(seed)
        self.backend = int(backend)
        self.use_align = int(use_align)
        self.use_override = int(use_override)
        self.sweep = int(sweep)
        self.planner_lrta = int(planner_lrta)
        self.ewc_mode = int(ewc_mode)
        self.destructive = int(destructive)
        self.canon_write = int(canon_write)
        self.freeze_weights = int(freeze_weights)
        self.curiosity = int(curiosity)

    def load(self, v: np.ndarray) -> None:
        (self.seed, self.backend, self.use_align, self.use_override, self.sweep, self.planner_lrta, self.ewc_mode,
         self.destructive, self.canon_write, self.freeze_weights, self.curiosity) = (int(x) for x in v.tolist())

    def vector(self) -> np.ndarray:
        return np.array([self.seed, self.backend, self.use_align, self.use_override, self.sweep, self.planner_lrta,
                         self.ewc_mode, self.destructive, self.canon_write, self.freeze_weights, self.curiosity],
                        dtype=np.int64)


class PhaseK1Agent:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.kin = Kinematics()
        self.scorer = Scorer(cfg.backend, cfg.seed, cfg.ewc_mode)
        self.ovr = OverrideTable()
        self.ovr_ep = OverrideTable()
        self.rng = Rng(cfg.seed * 1_000_003 + 17)
        self.stats = np.zeros(N_ST, dtype=np.int64)
        self.last_scope = np.full(1, -1, dtype=np.int64)
        self.weights_frozen = bool(cfg.freeze_weights)
        self.step_latencies_ms: list[float] = []
        self.pcache = np.zeros((SCOPE_CAP, PROTO_CAP, 3))  # (valid, p_pass, p_push)
        self.ep = np.zeros(N_EP, dtype=np.int64)
        self._ep_reset()

    # ------------------------------------------------------------------ episode protocol
    def set_frozen(self, frozen: bool) -> None:
        self.weights_frozen = bool(frozen) or bool(self.cfg.freeze_weights)

    def _ep_reset(self) -> None:
        self.scope = -1
        self.layout = 0
        self.graph = None
        self.V = None
        self.Vx = None
        self.h = None
        self.dirty = True
        self.built_hash = np.zeros(0, dtype=np.int64)
        self.rows_phi: list[np.ndarray] = []
        self.rows_slot: list[int] = []
        self.rows_y: list[float] = []
        self.rows_pairs: list[np.ndarray] = []
        self.pre = None
        self._memo = None
        self.ep_T = np.zeros((0, 0), dtype=np.int64)
        self.ep = np.zeros(N_EP, dtype=np.int64)
        self.ep[EP_ALIGN_DONE] = -1
        self.ovr_ep.clear()

    def begin_episode(self) -> None:
        self._ep_reset()

    def end_episode(self) -> None:
        s = self.scope
        if not self.weights_frozen and s >= 0 and s != EPH and self.rows_y:
            n = self.scorer.train(s, np.stack(self.rows_phi), np.asarray(self.rows_slot, dtype=np.int64),
                                  np.asarray(self.rows_y, dtype=np.float64), np.stack(self.rows_pairs), self.rng)
            self.stats[ST_OPT] += n
            self.pcache[:, :, 0] = 0.0
        self.stats[ST_EPISODES] += 1
        self._ep_reset()

    # ------------------------------------------------------------------ scope entry
    def _enter_scope(self, raw: np.ndarray) -> int:
        kin = self.kin
        s = kin.find_scope(raw)
        if s < 0:
            s = kin.add_scope(raw, ephemeral=self.weights_frozen)
            self.pcache[s] = 0.0
            if self.cfg.use_align and int(kin.c_n[0]) > 0:
                self._align_to_bank(s)
        if not self.weights_frozen:
            if int(self.last_scope[0]) >= 0 and s != int(self.last_scope[0]):
                self.scorer.consolidate_scope()
            self.last_scope[0] = s
        return s

    def _align_to_bank(self, s: int) -> bool:
        kin = self.kin
        kin.s_tried[s] = int(kin.c_version[0])
        for c in range(int(kin.c_n[0])):
            if int(kin.c_nact[c]) != int(kin.s_nact[s]):
                continue
            kin.start_alignment(s, c)
            if kin.aligned(s):
                return True
        kin.s_canon[s] = -1
        return False

    # ------------------------------------------------------------------ model assembly
    def _cell_protos(self, s: int, p) -> np.ndarray:
        out = np.zeros(p.cell_hash.size, dtype=np.int64)
        nz = np.flatnonzero(p.cell_hash)
        if nz.size == 0:
            return out
        u, first, inv = np.unique(p.cell_hash[nz], return_index=True, return_inverse=True)
        ids = np.array([self.kin.proto(s, int(u[i]), p.cell_pairs[nz[first[i]]]) for i in range(u.size)], dtype=np.int64)
        out[nz] = ids[inv]
        return out

    def _scorer_probs(self, s: int, k: int) -> tuple[float, float]:
        if self.pcache[s, k, 0] < 0.5:
            pp, pu = self.scorer.predict(s, phi_of_pairs(self.kin.p_pairs[s, k]))
            self.pcache[s, k] = (1.0, pp, pu)
            self.stats[ST_INFER] += 2
        return float(self.pcache[s, k, 1]), float(self.pcache[s, k, 2])

    def _proto_classes(self, s: int) -> tuple[np.ndarray, ...]:
        n = int(self.kin.p_n[s])
        cls = np.zeros(PROTO_CAP, dtype=np.int64)
        cls_prior = np.zeros(PROTO_CAP, dtype=np.int64)
        novel = np.zeros(PROTO_CAP, dtype=bool)
        unrel_tr = np.zeros(PROTO_CAP, dtype=bool)
        rot = np.zeros(PROTO_CAP, dtype=np.int64)
        unrel_rot = np.zeros(PROTO_CAP, dtype=bool)
        for k in range(1, n):
            if self.scorer.familiar(self.kin.p_pairs[s, k]):
                pp, pu = self._scorer_probs(s, k)
                cls_prior[k] = PL.CL_PASS if pp >= 0.5 else (PL.CL_PUSH if pu >= 0.5 else PL.CL_BLOCK)
            else:
                cls_prior[k] = PL.CL_PASS
                novel[k] = True
        cls[:] = cls_prior
        if self.cfg.use_override:
            for tab in (self.ovr, self.ovr_ep):
                for k in range(1, n):
                    i = tab.find(tab.k2(s, k, MK_TRANSLATE))
                    if i >= 0:
                        novel[k] = False
                        if tab.w_prior(i) < 0.5:
                            if tab.flags[i, 0] == 1 and tab.flags[i, 1] == 0:
                                cls[k] = PL.CL_BLOCK if int(tab.out[i, 0]) == 0 else PL.CL_PASS
                                unrel_tr[k] = False
                            else:
                                unrel_tr[k] = True
                    j = tab.find(tab.k2(s, k, MK_ROTATE))
                    if j >= 0 and tab.w_prior(j) < 0.5:
                        if tab.flags[j, 0] == 1 and tab.flags[j, 1] == 0:
                            rot[k] = int(tab.out[j, 2])
                        else:
                            unrel_rot[k] = True
        return cls, cls_prior, novel, unrel_tr, rot, unrel_rot

    def _exact_rows(self, s: int) -> np.ndarray:
        if not self.cfg.use_override:
            return np.zeros((0, 5), dtype=np.int64)
        rows = []
        for tab in (self.ovr, self.ovr_ep):
            for i in tab.active_exact(s, self.layout).tolist():
                rows.append((int(tab.meta[i, 3]), int(tab.meta[i, 4]), int(tab.out[i, 0]), int(tab.out[i, 1]),
                             int(tab.flags[i, 1])))
        return np.asarray(rows, dtype=np.int64).reshape(-1, 5)

    def _rebuild(self, s: int, p, cell_proto: np.ndarray) -> None:
        kin = self.kin
        nxt, disp, known, nd = kin.model(s)
        self.stats[ST_INFER] += 1
        self.kin_next, self.kin_disp, self.kin_known, self.kin_nd = nxt, disp, known, nd
        if self.ep[EP_ALIGN_DONE] < 0 and bool(known[: int(kin.s_nact[s])].all()):
            self.ep[EP_ALIGN_DONE] = self.ep[EP_STEPS]
        cls, cls_prior, novel, unrel_tr, rot, unrel_rot = self._proto_classes(s)
        self.cls_prior = cls_prior
        ego_canon = np.full(E_MAX, -1, dtype=np.int64)
        if kin.aligned(s):
            ego_canon = kin.canonical_maps(s)[1]
        self.ego_canon = ego_canon
        if not self.cfg.use_override:
            cls = cls_prior
        na = int(kin.s_nact[s])
        if self.ep_T.shape != (p.W * p.H * E_MAX, na):
            self.ep_T = np.full((p.W * p.H * E_MAX, na), -1, dtype=np.int64)
        self.graph = PL.build_graph(p.W, p.H, na, cell_proto, p.goal_cell, nxt, disp, known, cls, novel,
                                    unrel_tr, rot, unrel_rot, ego_canon, self._exact_rows(s), self.ep_T)
        self.stats[ST_REBUILDS] += 1
        if self.cfg.sweep or self.V is None or self.V.size != self.graph.N:
            self.V = None
        self.Vx = None
        self.built_hash = p.cell_hash.copy()
        self.dirty = False

    # ------------------------------------------------------------------ prior (override-free) prediction
    def _prior_next(self, p, cell_proto: np.ndarray, cell: int, e: int, a: int) -> tuple[int, int, int, int, int]:
        """(kind, next_cell, next_slot, dest_cell, prior_class)."""
        if e < 0 or not self.kin_known[a, e]:
            return K_UNKNOWN, cell, e, -1, -1
        dx, dy = int(self.kin_disp[a, e, 0]), int(self.kin_disp[a, e, 1])
        e2 = int(self.kin_next[a, e])
        if dx == 0 and dy == 0:
            return (K_ROTATE if e2 != e else K_STAY), cell, e2, cell, -1
        x, y = cell % p.W + dx, cell // p.W + dy
        if x < 0 or y < 0 or x >= p.W or y >= p.H:
            return K_TRANSLATE, cell, e2, -1, PL.CL_BLOCK
        d = y * p.W + x
        k = int(cell_proto[d])
        c = PL.CL_PASS if (k == 0 or d == p.goal_cell) else int(self.cls_prior[k])
        if c == PL.CL_PASS:
            return K_TRANSLATE, d, e2, d, c
        if c == PL.CL_PUSH:
            bx, by = x + dx, y + dy
            if 0 <= bx < p.W and 0 <= by < p.H and int(cell_proto[by * p.W + bx]) == 0:
                return K_TRANSLATE, d, e2, d, c
        return K_TRANSLATE, cell, e2, d, c

    # ------------------------------------------------------------------ action selection
    def _perceive(self, arr: tuple) -> object:
        """Perception with a one-entry memo (the observation after a step is the next step's input)."""
        m = self._memo
        if m is not None and all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(arr, m[0])):
            return m[1]
        p = perceive(*arr)
        self._memo = (arr, p)
        return p

    def select(self, obs) -> int:
        t0 = time.perf_counter()
        arr = IO.encode(obs)
        p = self._perceive(arr)
        if self.scope < 0:
            self.scope = self._enter_scope(p.raw_acts)
            self.layout = hash_seq(np.concatenate([[p.W, p.H], p.cell_hash]))
        s = self.scope
        e = self.kin.ego_slot(s, p.ego_hash)
        cell_proto = self._cell_protos(s, p)
        if self.dirty or self.graph is None or not np.array_equal(p.cell_hash, self.built_hash):
            self._rebuild(s, p, cell_proto)
        es = max(e, 0)
        state = p.focal_cell * E_MAX + es
        a = self._probe_action(p, s, es, cell_proto)
        if a >= 0:
            self.stats[ST_PROBES] += 1
            self.ep[EP_PROBES] += 1
        elif self.cfg.planner_lrta:
            if self.h is None:
                self.h = PL.manhattan(self.graph, p.goal_cell)
            a = PL.lrta_step(self.graph, self.h, state, self.rng)
            self.stats[ST_LRTA] += 1
            self.ep[EP_LRTA] += 1
        else:
            a = self._plan_action(state, p.goal_cell)
        prior = self._prior_next(p, cell_proto, p.focal_cell, e, a)
        self.pre = (s, state, p.focal_cell, e, a, prior, cell_proto, p.W, p.H, p.x0, p.y0)
        self.stats[ST_STEPS] += 1
        self.ep[EP_STEPS] += 1
        self._t_select = time.perf_counter() - t0
        return int(p.raw_acts[a])

    def _probe_action(self, p, s: int, e: int, cell_proto: np.ndarray) -> int:
        if not self.cfg.curiosity:
            return -1
        if self.weights_frozen and s != EPH:
            return -1
        na = int(self.kin.s_nact[s])
        unknown = np.flatnonzero(~self.kin_known[:na, e])
        if not (~self.kin_known[:na]).any():
            return -1
        c = p.focal_cell
        x, y = c % p.W, c // p.W
        if cell_proto[c] != 0 or x < 1 or y < 1 or x > p.W - 2 or y > p.H - 2:
            return -1
        if cell_proto[c - 1] or cell_proto[c + 1] or cell_proto[c - p.W] or cell_proto[c + p.W]:
            return -1
        if unknown.size == 0:
            # current ego complete: take a known pure rotation toward an ego that still has unknown entries
            rot = [a for a in range(na) if self.kin_known[a, e] and int(self.kin_next[a, e]) != e
                   and not self.kin_disp[a, e].any() and (~self.kin_known[:na, int(self.kin_next[a, e])]).any()]
            if not rot:
                rot = [a for a in range(na) if self.kin_known[a, e] and int(self.kin_next[a, e]) != e
                       and not self.kin_disp[a, e].any()]
            return int(rot[0]) if rot else -1
        if self.kin.aligned(s):
            nd = self.kin_nd[unknown, e]
            return int(unknown[int(np.argmax(nd))])
        return int(unknown[0])

    def _plan_action(self, state: int, goal_cell: int) -> int:
        g = self.graph
        if self.V is None:
            self.V, it = PL.solve(g, drop_nonlocal=not self.cfg.sweep)
            self.stats[ST_SOLVES] += 1
            self.stats[ST_INFER] += 1
            self.stats[ST_SOLVE_ITERS] += it
            self.ep[EP_SOLVES] += 1
        V = self.V
        if V[state] < PL.INF / 2:
            Q = g.cost[state] + V[g.T[state]]
            if not self.cfg.sweep:
                m = float(Q.min())
                if m > V[state]:
                    V[state] = m
            return PL.greedy(Q)
        if self.Vx is None:
            self.Vx, it = PL.solve_explore(g, drop_nonlocal=not self.cfg.sweep)
            self.stats[ST_XSOLVES] += 1
            self.stats[ST_INFER] += 1
            self.stats[ST_SOLVE_ITERS] += it
            self.ep[EP_XSOLVES] += 1
        if self.Vx[state] < PL.INF / 2:
            Q = np.where(g.novel[state], 0.0, g.cost[state] + self.Vx[g.T[state]])
            return PL.greedy(Q)
        if self.h is None:
            self.h = PL.manhattan(g, goal_cell)
        self.stats[ST_RANDOM] += 1
        self.ep[EP_FALLBACK] += 1
        return PL.lrta_step(g, self.h, state, self.rng)

    # ------------------------------------------------------------------ learning from the realized transition
    def observe(self, obs) -> None:
        t0 = time.perf_counter()
        if self.pre is None:
            return
        s, state, cell, e, a, prior, cproto, W, H, x0, y0 = self.pre
        kind, pn_cell, pn_slot, dcell, pclass = prior
        arr = IO.encode(obs)
        p2 = self._perceive(arr)
        e2 = self.kin.ego_slot(s, p2.ego_hash)
        x1, y1 = cell % W + x0, cell // W + y0
        x2, y2 = p2.focal_cell % p2.W + p2.x0, p2.focal_cell // p2.W + p2.y0
        d = np.array([x2 - x1, y2 - y1], dtype=np.int64)
        cell2 = (y2 - y0) * W + (x2 - x0)
        frozen = self.weights_frozen
        kin_live = (not frozen) or s == EPH
        moved = bool(d[0] != 0 or d[1] != 0)
        nonlocal_ = int(abs(int(d[0])) + abs(int(d[1]))) > 1
        if e >= 0 and e2 >= 0 and kin_live and self._clean(cproto, cell, d, e, e2, W, H):
            before = self.kin.vs_alive[s].sum() if self.kin.aligned(s) else -1
            newly = self.kin.emp_n[s, a, e] == 0
            self.kin.observe(s, a, e, e2, d, bool(self.cfg.use_align))
            after = self.kin.vs_alive[s].sum() if self.kin.aligned(s) else -1
            if newly or before != after:
                self.dirty = True
            self._maybe_snapshot(s)
        if e2 >= 0 and 0 <= cell2 < W * H and self.ep_T.shape[0] == W * H * E_MAX:
            if self.ep_T[state, a] != cell2 * E_MAX + e2:
                self.ep_T[state, a] = cell2 * E_MAX + e2
                if kind == K_UNKNOWN:
                    self.dirty = True
        surprise = kind != K_UNKNOWN and (cell2 != pn_cell or e2 != pn_slot)
        if surprise:
            self.stats[ST_SURPRISE] += 1
            self.ep[EP_SURPRISE] += 1
        if self.cfg.use_override and e2 >= 0:
            tab = self.ovr_ep if (frozen or s == EPH) else self.ovr
            if tab.record_exact(s, self.layout, state, a, cell2, e2, surprise, nonlocal_):
                self.dirty = True
                self.stats[ST_OVR_W] += 1
            self._record_class(tab, s, kind, dcell, pclass, cproto, cell, d, e, pn_slot, e2, W, p2, nonlocal_)
        elif self.cfg.destructive and surprise and not frozen and e2 >= 0:
            if self.kin.overwrite_canon(s, a, e, e2, d):
                self.stats[ST_DESTRUCT] += 1
                self.dirty = True
        if kind == K_TRANSLATE and dcell >= 0 and int(cproto[dcell]) > 0 and not frozen and s != EPH:
            self._contact_rows(s, int(cproto[dcell]), dcell, cell, cell2, d, p2, W, H)
        self.step_latencies_ms.append((self._t_select + time.perf_counter() - t0) * 1000.0)

    def _clean(self, cproto: np.ndarray, cell: int, d: np.ndarray, e: int, e2: int, W: int, H: int) -> bool:
        if int(cproto[cell]) != 0:
            return False
        n1 = abs(int(d[0])) + abs(int(d[1]))
        if n1 > 1:
            return False
        x, y = cell % W, cell // W
        if n1 == 1:
            return int(cproto[(y + int(d[1])) * W + x + int(d[0])]) == 0
        if e2 != e:
            return True
        if x < 1 or y < 1 or x > W - 2 or y > H - 2:
            return False
        return not (cproto[cell - 1] or cproto[cell + 1] or cproto[cell - W] or cproto[cell + W])

    def _record_class(self, tab: OverrideTable, s: int, kind: int, dcell: int, pclass: int, cproto: np.ndarray, cell: int,
                      d: np.ndarray, e: int, pn_slot: int, e2: int, W: int, p2, nonlocal_: bool) -> None:
        if kind == K_TRANSLATE and dcell >= 0 and dcell != cell:
            k = int(cproto[dcell])
            if k == 0 or pclass == PL.CL_PUSH or int(p2.cell_hash[dcell]) != int(self.built_hash[dcell]):
                return
            ux, uy = dcell % W - cell % W, dcell // W - cell // W
            along = int(d[0]) * ux + int(d[1]) * uy
            lateral = int(d[0]) * (-uy) + int(d[1]) * ux
            rel = (along, lateral, int(e2 == pn_slot))
            prior_rel = (1 if pclass == PL.CL_PASS else 0, 0, 1)
            big = nonlocal_ or abs(along) > 1 or lateral != 0
            if tab.record_class(s, k, MK_TRANSLATE, rel, rel != prior_rel, big):
                self.dirty = True
                self.stats[ST_OVR_W] += 1
        elif kind == K_ROTATE and int(cproto[cell]) > 0 and self.ego_canon[0] >= 0:
            k = int(cproto[cell])
            ec = self.ego_canon
            d_pred = (int(ec[pn_slot]) - int(ec[e])) % 4
            if d_pred not in (1, 3):
                return
            d_real = (int(ec[e2]) - int(ec[e])) % 4
            rel = (0, 0, (d_real * d_pred) % 4)
            moved = int(d[0]) != 0 or int(d[1]) != 0
            if tab.record_class(s, k, MK_ROTATE, rel, rel[2] != 1, moved or rel[2] in (0, 2)):
                self.dirty = True
                self.stats[ST_OVR_W] += 1

    def _contact_rows(self, s: int, k: int, dcell: int, cell: int, cell2: int, d: np.ndarray, p2, W: int, H: int) -> None:
        pairs = self.kin.p_pairs[s, k]
        phi = phi_of_pairs(pairs)
        entered = cell2 != cell
        ent_stayed = int(p2.cell_hash[dcell]) == int(self.built_hash[dcell])
        self.rows_phi.append(phi)
        self.rows_slot.append(0)
        self.rows_y.append(1.0 if (entered and ent_stayed) else 0.0)
        self.rows_pairs.append(pairs.copy())
        ux, uy = dcell % W - cell % W, dcell // W - cell // W
        bx, by = dcell % W + ux, dcell // W + uy
        beyond_free = 0 <= bx < W and 0 <= by < H and int(self.built_hash[by * W + bx]) == 0
        if entered and not ent_stayed:
            y = 1.0
        elif not entered and beyond_free:
            y = 0.0
        else:
            y = -1.0
        if y >= 0.0:
            self.rows_phi.append(phi)
            self.rows_slot.append(1)
            self.rows_y.append(y)
            self.rows_pairs.append(pairs.copy())
        self.stats[ST_ROWS] += 1

    def _maybe_snapshot(self, s: int) -> None:
        kin = self.kin
        if self.weights_frozen or s == EPH or not self.cfg.canon_write or kin.aligned(s) or not kin.emp_complete(s):
            return
        if int(kin.s_tried[s]) == int(kin.c_version[0]):
            return
        if self.cfg.use_align and int(kin.c_n[0]) > 0 and self._align_to_bank(s):
            self.dirty = True
            return
        kin.s_tried[s] = int(kin.c_version[0])
        c = kin.write_canon(s)
        if c < 0:
            return
        self.stats[ST_CANON_W] += 1
        if int(self.scorer.probe_trained[0]) == 0:
            self.scorer.train_probe(kin.c_next[c], int(kin.c_nact[c]))
        if self.cfg.use_align:
            kin.start_alignment(s, c)
        self.dirty = True

    # ------------------------------------------------------------------ persistence (PI04)
    def _arrays(self) -> list[np.ndarray]:
        return ([self.cfg.vector(), self.stats, self.last_scope, self.rng.state, self.pcache] + self.kin.arrays()
                + self.scorer.arrays() + self.ovr.arrays())

    def export_persistent_state(self) -> bytes:
        return PZ.pack(self._arrays())

    def import_persistent_state(self, blob: bytes) -> None:
        arrs = PZ.unpack(blob)
        dst = self._arrays()
        if len(arrs) != len(dst):
            raise ValueError("PI04 layout mismatch")
        self.cfg.load(arrs[0])
        for a, b in zip(dst[1:], arrs[1:]):
            a[...] = b
        self.kin.invalidate_tables()
        self.ovr.version += 1
        self._ep_reset()

    def persistent_state_sha256(self) -> str:
        return PZ.sha256(self.export_persistent_state())
