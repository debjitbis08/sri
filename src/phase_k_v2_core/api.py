"""K.1-v2 agent: perception -> scope/alignment -> prior + overrides -> PState planning -> learning.

Episode protocol: begin_episode(); loop { a = select(obs); observe(next_obs) }; end_episode().
weights_frozen disables Role A/C training, effect-slot creation, canonical-bank writes, persistent scope
creation and persistent override writes; live state (ephemeral scope tables, the episode contact table, the
episode override table, sweep values, plans) keeps updating from observed transitions. The ephemeral scope and
its contact table carry over between consecutive frozen episodes with the same raw action set (one unseen
domain); a different action set replaces them.
learn_transitions = 0 additionally disables every kinematic table update (untrained control).
"""

from __future__ import annotations

import time

import numpy as np

from . import interface as IO
from . import override as OV
from . import persist as PZ
from . import planner as PL
from .effects import NULL, Kinematics
from .relcore import G, RelCore
from .state import A_MAX, D_MAX, EPH, GK_ATTR, GK_POS, M_MAX, PAIR_CAP, PROTO_CAP, SCOPE_CAP, Rng, pack_pos, perceive

PERSISTENT_BUDGET_BYTES = 5 * 1024 * 1024
(ST_STEPS, ST_INFER, ST_PROBES, ST_SURPRISE, ST_PLANS, ST_EXPANSIONS, ST_SWEEP_POPS, ST_MAX_SWEEPS_STEP, ST_LRTA,
 ST_RANDOM, ST_OPT, ST_CANON_W, ST_OVR_W, ST_DESTRUCT, ST_EPISODES, ST_ROWS, ST_CTX, ST_EXPLORE, ST_MAX_EXP,
 ST_OVR_FIRED, ST_OVR_MISS) = range(21)
N_ST = 21
(EP_STEPS, EP_PROBES, EP_SURPRISE, EP_ALIGN_DONE, EP_PLANS, EP_FALLBACK, EP_EXPLORE, EP_SWEEP_POPS,
 EP_IDENTIFIED) = range(9)
N_EP = 9
LRTA_CAP = 8192
ATT_CAP = 2048
ROLE_C_STEPS = 400


class Config:
    FIELDS = 13

    def __init__(self, seed: int = 0, backend: int = 0, use_align: int = 1, use_override: int = 1, sweep: int = 1,
                 planner_lrta: int = 0, ewc_mode: int = 0, destructive: int = 0, canon_write: int = 1,
                 freeze_weights: int = 0, curiosity: int = 1, learn_transitions: int = 1, portal_term: int = 1) -> None:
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
        self.learn_transitions = int(learn_transitions)
        self.portal_term = int(portal_term)

    def vector(self) -> np.ndarray:
        return np.array([self.seed, self.backend, self.use_align, self.use_override, self.sweep, self.planner_lrta,
                         self.ewc_mode, self.destructive, self.canon_write, self.freeze_weights, self.curiosity,
                         self.learn_transitions, self.portal_term], dtype=np.int64)

    def load(self, v: np.ndarray) -> None:
        (self.seed, self.backend, self.use_align, self.use_override, self.sweep, self.planner_lrta, self.ewc_mode,
         self.destructive, self.canon_write, self.freeze_weights, self.curiosity, self.learn_transitions,
         self.portal_term) = (int(x) for x in v.tolist())


class PhaseK1V2Agent:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.kin = Kinematics()
        self.core = RelCore(cfg.backend, cfg.seed, cfg.ewc_mode)
        self.ovr = OV.OverrideTable()
        self.ovr_ep = OV.OverrideTable()
        self.rng = Rng(cfg.seed * 1_000_003 + 17)
        self.stats = np.zeros(N_ST, dtype=np.int64)
        self.last_scope = np.full(1, -1, dtype=np.int64)
        self.weights_frozen = bool(cfg.freeze_weights)
        self.step_latencies_ms: list[float] = []
        self.sweep = PL.Sweep()
        self.lrta_key = np.zeros(LRTA_CAP, dtype=np.int64)
        self.lrta_h = np.zeros(LRTA_CAP)
        self.lrta_n = 0
        self.eph_eff = None  # ephemeral-scope contact table carried between consecutive frozen episodes
        self.eph_seen = None
        self._ep_reset()

    # ------------------------------------------------------------------ episode protocol
    def set_frozen(self, frozen: bool) -> None:
        self.weights_frozen = bool(frozen) or bool(self.cfg.freeze_weights)

    def _ep_reset(self) -> None:
        self.scope = -1
        self.ep = np.zeros(N_EP, dtype=np.int64)
        self.ep[EP_ALIGN_DONE] = -1
        self.ep[EP_IDENTIFIED] = -1
        self.ep_eff = np.full((PROTO_CAP, 2), -1, dtype=np.int64)  # observed effect slot per (prototype, beyond_empty)
        self.ep_eff_ver = 0
        self.ep_seen = np.zeros(PROTO_CAP, dtype=bool)
        self.ep_att = np.zeros(ATT_CAP, dtype=np.int64)  # keys of (pose, raw state, action) tried this episode
        self.ep_att_n = 0
        self.ep_att_ver = 0
        self.ent_proto = np.zeros(0, dtype=np.int64)
        self.ctx = None
        self.ctx_ver = None
        self.plan_a = np.zeros(0, dtype=np.int64)
        self.plan_k = np.zeros(0, dtype=np.int64)
        self.plan_i = 0
        self.plan_goal = False
        self.plan_ver = None
        self._free_cache = (-1, False, None, None)
        self.rows_pu: list[np.ndarray] = []
        self.rows_pv: list[np.ndarray] = []
        self.rows_g: list[np.ndarray] = []
        self.rows_y: list[int] = []
        self.pre = None
        self._memo = None
        self._search_step = -1
        self._search_res = None
        self._fail_key = None
        self.mov_ent = np.zeros(0, dtype=np.int64)
        self.sweep.reset()
        self.lrta_key[:] = 0
        self.lrta_h[:] = 0.0
        self.lrta_n = 0
        self.ovr_ep.clear()

    def begin_episode(self) -> None:
        self._ep_reset()

    def end_episode(self) -> None:
        s = self.scope
        if not self.weights_frozen and s >= 0 and s != EPH:
            pu = np.stack(self.rows_pu) if self.rows_pu else np.zeros((0, PAIR_CAP), dtype=np.int64)
            pv = np.stack(self.rows_pv) if self.rows_pv else np.zeros((0, PAIR_CAP), dtype=np.int64)
            g = np.stack(self.rows_g) if self.rows_g else np.zeros((0, G))
            y = np.asarray(self.rows_y, dtype=np.int64)
            self.core.n_slots[0] = self.kin.sl_n[0]
            self.stats[ST_OPT] += self.core.train(s, pu, pv, g, y, self.rng)
        self.stats[ST_EPISODES] += 1
        if s == EPH:
            self.eph_eff, self.eph_seen = self.ep_eff.copy(), self.ep_seen.copy()
        else:
            self.eph_eff, self.eph_seen = None, None
        self._ep_reset()

    # ------------------------------------------------------------------ scope entry and alignment
    def _enter_scope(self, p) -> int:
        kin = self.kin
        s = kin.find_scope(p.raw_acts)
        if s == EPH and self.weights_frozen and self.eph_eff is not None:
            # same action set as the previous frozen episode: the ephemeral scope (alignment, kinematic tables,
            # prototype contacts) is live stream state and carries over; nothing persistent is written
            self.ep_eff[:] = self.eph_eff
            self.ep_seen[:] = self.eph_seen
            self.ep_eff_ver += 1
        elif s == EPH and self.weights_frozen:
            s = -1
        if s < 0:
            s = kin.add_scope(p.raw_acts, p.d, ephemeral=self.weights_frozen)
            if self.cfg.use_align and int(kin.c_n[0]) > 0:
                self._align_to_bank(s)
        if not self.weights_frozen:
            if int(self.last_scope[0]) >= 0 and s != int(self.last_scope[0]):
                self.core.consolidate_scope()
            self.last_scope[0] = s
        return s

    def _align_to_bank(self, s: int) -> bool:
        kin = self.kin
        kin.s_tried[s] = int(kin.c_version[0])
        order = []
        for c in range(int(kin.c_n[0])):
            if kin.eligible(s, c) and int(kin.c_meta[c, 3]) != s:
                order.append((kin.soft_prior(s, c), c))
        for _, c in sorted(order):
            if kin.start_alignment(s, c, identity=False):
                return True
        kin.s_canon[s] = -1
        kin.version[s] += 1
        return False

    def _maybe_snapshot(self, s: int) -> None:
        kin = self.kin
        if self.weights_frozen or s == EPH or not self.cfg.canon_write or kin.aligned(s) or not kin.emp_closed(s):
            return
        if int(kin.s_tried[s]) == int(kin.c_version[0]):
            return
        if self.cfg.use_align and int(kin.c_n[0]) > 0 and self._align_to_bank(s):
            return
        kin.s_tried[s] = int(kin.c_version[0])
        c = kin.write_canon(s)
        if c < 0:
            return
        self.stats[ST_CANON_W] += 1
        if int(self.core.rc_meta[0]) == 0:
            na, ns = int(kin.c_meta[c, 0]), int(kin.c_meta[c, 1])
            self.core.set_canonical(kin.c_T[c], na, ns, s)
            self.core.n_slots[0] = kin.sl_n[0]
            self.stats[ST_OPT] += self.core.train_roleC(s, ROLE_C_STEPS, 0.02, self.rng)
        kin.start_alignment(s, c, identity=True)
        kin.s_tried[s] = int(kin.c_version[0])

    # ------------------------------------------------------------------ context (model + map) assembly
    def _perceive(self, arr: tuple):
        m = self._memo
        if m is not None and all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(arr, m[0])):
            return m[1]
        p = perceive(*arr)
        self._memo = (arr, p)
        return p

    def _protos(self, s: int, p) -> None:
        self.ent_proto = np.zeros(p.n, dtype=np.int64)
        u, first, inv = np.unique(p.ehash, return_index=True, return_inverse=True)
        ids = np.array([self.kin.proto(s, int(u[i]), p.xd[first[i]]) for i in range(u.size)], dtype=np.int64)
        self.ent_proto = ids[inv]
        self.ent_proto[p.f] = 0

    def _effect_pattern(self, s: int, p, k: int, b: int) -> tuple[int, int, int]:
        """(k_f, k_p, novel) for the focal acting on prototype k with beyond_empty = b."""
        sl = int(self.ep_eff[k, b])
        if sl < 0:
            sl = int(self.ep_eff[k, 1 - b]) if int(self.kin.sl[max(int(self.ep_eff[k, 1 - b]), 0), 1]) == 0 else -1
        if sl >= 0:
            return int(self.kin.sl[sl, 0]), int(self.kin.sl[sl, 1]), 0
        pairs = self.kin.p_pairs[s, k]
        if int(self.kin.sl_n[0]) > 0 and self._pred_fam[k]:
            pr = self._pred[k, b]
            j = int(np.argmax(pr))
            if pr[j] >= 0.5:
                return int(self.kin.sl[j, 0]), int(self.kin.sl[j, 1]), 0
        # nearest observed prototype by shared attribute codes (episode contact table)
        obs_k = np.flatnonzero((self.ep_eff[:, b] >= 0) | (self.ep_eff[:, 1 - b] >= 0))
        if obs_k.size:
            pk = pairs[pairs != 0]
            ov = np.array([np.isin(self.kin.p_pairs[s, j], pk).sum() for j in obs_k.tolist()])
            if ov.max() > 0:
                j = int(obs_k[int(np.argmax(ov))])
                sl = int(self.ep_eff[j, b]) if int(self.ep_eff[j, b]) >= 0 else int(self.ep_eff[j, 1 - b])
                return int(self.kin.sl[sl, 0]), int(self.kin.sl[sl, 1]), 0
        seen = bool(self.ep_seen[k]) or bool(self.kin.p_seen[s, k])
        return 1, 0, int(not seen)

    def _batch_predict(self, s: int, p, npro: int) -> None:
        """Role A effect-slot probabilities for every familiar prototype and both contexts in one call."""
        from .relcore import S_CAP
        self._pred = np.zeros((PROTO_CAP, 2, S_CAP))
        self._pred_fam = np.zeros(PROTO_CAP, dtype=bool)
        if int(self.kin.sl_n[0]) == 0:
            return
        ks = [k for k in range(1, npro) if self.core.familiar(self.kin.p_pairs[s, k])]
        if not ks:
            return
        self.core.n_slots[0] = self.kin.sl_n[0]
        fu = self.kin.focal_invariant(s, p.xd[p.f], False)
        kk = np.repeat(np.asarray(ks, dtype=np.int64), 2)
        bb = np.tile(np.array([0.0, 1.0]), len(ks))
        pr = self.core.predict(s, np.repeat(fu[None, :], kk.size, axis=0), self.kin.p_pairs[s, kk], np.stack([np.ones(kk.size), bb], axis=1))
        self._pred[kk, bb.astype(np.int64)] = pr
        self._pred_fam[np.asarray(ks)] = True
        self.stats[ST_INFER] += 1

    def _build_ctx(self, s: int, p) -> PL.Ctx:
        kin = self.kin
        ctx = PL.Ctx()
        act_c, T, Dw, known, nd, nst, _ = kin.model(s)
        self.stats[ST_INFER] += 1
        na, d = int(kin.s_meta[s, 0]), p.d
        ctx.d, ctx.na, ctx.nst, ctx.ncols = d, na, max(nst, 1), NULL + 1
        ctx.act_c = act_c[:na].copy()
        ctx.T = T
        ctx.Dw = Dw
        ctx.known = known[:na, : ctx.nst].copy()
        ctx.nd = nd[:na, : ctx.nst].copy()
        kc = np.zeros((NULL + 1, ctx.nst), dtype=bool)
        for a in range(na):
            if act_c[a] >= 0:
                kc[act_c[a]] |= ctx.known[a]
        kc[NULL] = True
        ctx.known_col = kc
        npro = int(kin.p_n[s])
        cls = np.zeros(PROTO_CAP, dtype=np.int64)
        novel = np.zeros(PROTO_CAP, dtype=bool)
        kf = np.ones((PROTO_CAP, 2), dtype=np.int64)
        kp = np.zeros((PROTO_CAP, 2), dtype=np.int64)
        self._batch_predict(s, p, npro)
        for k in range(1, npro):
            for b in (0, 1):
                f_, p_, nv_ = self._effect_pattern(s, p, k, b)
                kf[k, b], kp[k, b] = f_, p_
                if b == 1:
                    novel[k] = bool(nv_)
            cls[k] = PL.CL_PASS if kf[k, 1] == 1 else PL.CL_BLOCK
        # movable entities: some context moves the partner
        ents = np.flatnonzero((p.haspos > 0) & (np.arange(p.n) != p.f))
        if d == 0:
            ents = ents[:0]
        ep_ = self.ent_proto[ents]
        movable = (kp[ep_, 1] != 0) | (kp[ep_, 0] != 0)
        self.mov_ent = ents[movable][: PL.NM_MAX]
        ctx.nm = int(self.mov_ent.size)
        ctx.mov_eff = np.stack([kf[ep_[movable][: PL.NM_MAX]], kp[ep_[movable][: PL.NM_MAX]]], axis=2).reshape(-1, 2, 2)
        st = ents[~movable]
        o = np.argsort(p.pkey[st], kind="stable")
        ctx.s_keys = p.pkey[st][o]
        ctx.s_proto = self.ent_proto[st][o]
        ctx.cls = cls
        ctx.novel = novel
        tabs = [self.ovr, self.ovr_ep] if self.cfg.use_override else []
        surf, loc, locv, disc, portal, hazard, _ = OV.dense_tables(tabs, s, kin.p_key[s], npro, NULL + 1, ctx.nst)
        ctx.surf, ctx.loc, ctx.locv, ctx.disc, ctx.hazard = surf, loc, locv, disc, hazard
        ctx.exit_pos = np.zeros((PROTO_CAP, D_MAX), dtype=np.int64)
        ctx.has_exit = np.zeros(PROTO_CAP, dtype=bool)
        pu, pv = [], []
        for k in np.flatnonzero(portal).tolist():
            hit = np.flatnonzero((p.ehash == int(portal[k])) & (p.haspos > 0))
            if hit.size == 1:
                ctx.exit_pos[k] = p.pos[int(hit[0])]
                ctx.has_exit[k] = True
                for e in np.flatnonzero((self.ent_proto == k) & (p.haspos > 0)).tolist():
                    pu.append(p.pos[e])
                    pv.append(p.pos[int(hit[0])])
        ctx.portal_u = np.asarray(pu, dtype=np.int64).reshape(-1, D_MAX)
        ctx.portal_v = np.asarray(pv, dtype=np.int64).reshape(-1, D_MAX)
        if self.cfg.use_override:
            ex = OV.exact_rows(self.ovr_ep, s)
            o = np.argsort(ex[:, 0], kind="stable")
            ctx.ex_in = ex[o, 0]
            ctx.ex_out = np.zeros((ex.shape[0], D_MAX), dtype=np.int64)
            for i in range(ex.shape[0]):
                ctx.ex_out[i] = PL.unpack(int(ex[o[i], 1]), d)
        ctx.goal_kind = p.goal_kind
        ctx.goal_pos = p.goal_pos.copy()
        ctx.goal_states = np.zeros(ctx.nst, dtype=bool)
        if p.goal_kind == GK_ATTR:
            rs = kin.state_slot(s, p.goal_hash, create=False)
            vg = kin.canon_state(s, rs)
            if vg >= 0:
                ctx.goal_states[vg] = True
            elif kin.aligned(s):
                for v in range(ctx.nst):
                    ctx.goal_states[v] = kin.raw_of(s, v) < 0
        # learned translation set for the sweep and the heuristic scale
        mv = known[:na, : ctx.nst]
        cols = np.clip(act_c[:na], 0, NULL)
        D_all = Dw[cols][:, : ctx.nst][mv]
        D_all = D_all[np.any(D_all != 0, axis=1)]
        ctx.disp_set = np.unique(D_all, axis=0) if D_all.size else np.zeros((0, D_MAX), dtype=np.int64)
        ctx.vmax = float(np.abs(ctx.disp_set).sum(axis=1).max()) if ctx.disp_set.shape[0] else 1.0
        ctx.disp_rank = int(np.linalg.matrix_rank(ctx.disp_set[:, :d].astype(np.float64))) if d and ctx.disp_set.shape[0] else 0
        self.stats[ST_CTX] += 1
        return ctx

    @staticmethod
    def _costs_only_rose(a: PL.Ctx, b: PL.Ctx) -> bool:
        """True when the new model can only lengthen position-level paths (no new moves, passages or shortcuts)."""
        if a.d != b.d or not np.array_equal(a.disp_set, b.disp_set) or a.goal_kind != b.goal_kind:
            return False
        if not np.array_equal(a.goal_pos, b.goal_pos) or not np.array_equal(a.s_keys, b.s_keys):
            return False
        n = min(a.cls.size, b.cls.size)
        if np.any((a.cls[:n] == PL.CL_BLOCK) & (b.cls[:n] == PL.CL_PASS)) or np.any(a.hazard[:n] & ~b.hazard[:n]):
            return False
        if np.any(b.has_exit & ~a.has_exit) or not np.array_equal(a.surf[:, -1] == OV.M_SLIDE, b.surf[:, -1] == OV.M_SLIDE):
            return False
        return b.ex_in.size == a.ex_in.size

    @staticmethod
    def _sweep_inputs_equal(a: PL.Ctx, b: PL.Ctx) -> bool:
        """Same goal, translation set, static map, passability, hazards, slides and portal exits."""
        if a.d != b.d or a.goal_kind != b.goal_kind or a.ncols != b.ncols or a.cls.size != b.cls.size:
            return False
        pairs = ((a.goal_pos, b.goal_pos), (a.disp_set, b.disp_set), (a.s_keys, b.s_keys), (a.s_proto, b.s_proto),
                 (a.cls, b.cls), (a.hazard, b.hazard), (a.has_exit, b.has_exit), (a.exit_pos, b.exit_pos),
                 (a.surf[:, -1], b.surf[:, -1]), (a.novel, b.novel))
        return all(x.shape == y.shape and np.array_equal(x, y) for x, y in pairs)

    def _ctx_version(self, s: int) -> tuple:
        return (int(self.kin.version[s]), int(self.ovr.version[0]), int(self.ovr_ep.version[0]), self.ep_eff_ver,
                int(self.kin.sl_n[0]))

    def _ensure_ctx(self, s: int, p) -> PL.Ctx:
        ver = self._ctx_version(s)
        if self.ctx is None or ver != self.ctx_ver:
            old = self.ctx
            self.ctx = self._build_ctx(s, p)
            self.ctx_ver = ver
            if self.cfg.sweep:
                if old is not None and self._sweep_inputs_equal(old, self.ctx):
                    return self.ctx  # nothing the backward sweep reads changed: keep its settled distances
                if old is not None and self._costs_only_rose(old, self.ctx):
                    self.sweep.keep_lower_bounds()
                else:
                    self.sweep.drop_lower_bounds()
                self.sweep.start(self.ctx)
        return self.ctx

    # ------------------------------------------------------------------ action selection
    def _node(self, p, s: int) -> tuple[np.ndarray, int, np.ndarray]:
        rs = self.kin.state_slot(s, p.focal_hash, create=self._learn_live(s))
        v = self.kin.canon_state(s, rs)
        mov = np.zeros((max(self.ctx.nm, 1), D_MAX), dtype=np.int64)
        if self.ctx.nm:
            mov[: self.ctx.nm] = p.pos[self.mov_ent]
        return p.pos[p.f].copy(), v, mov

    def _learn_live(self, s: int) -> bool:
        return bool(self.cfg.learn_transitions) and (not self.weights_frozen or s == EPH)

    def select(self, obs) -> int:
        t0 = time.perf_counter()
        p = self._perceive(IO.encode(obs))
        if self.scope < 0:
            self.scope = self._enter_scope(p)
            self._protos(self.scope, p)
        s = self.scope
        self.kin.state_slot(s, p.focal_hash, create=self._learn_live(s))
        self.kin.focal_invariant(s, p.xd[p.f], self._learn_live(s))
        ctx = self._ensure_ctx(s, p)
        pos, v, mov = self._node(p, s)
        self._focal_hash = p.focal_hash
        pops = self.sweep.step(ctx, PL.B_SWEEP) if self.cfg.sweep else 0
        self.stats[ST_SWEEP_POPS] += pops
        self.ep[EP_SWEEP_POPS] += pops
        self.stats[ST_MAX_SWEEPS_STEP] = max(int(self.stats[ST_MAX_SWEEPS_STEP]), pops)
        if self.ep[EP_ALIGN_DONE] < 0 and self.kin.complete(ctx.known, ctx.act_c, ctx.na, ctx.nst) and v >= 0:
            self.ep[EP_ALIGN_DONE] = self.ep[EP_STEPS]
        if self.ep[EP_IDENTIFIED] < 0 and self.kin.aligned(s):
            n = int(self.kin.hyp_n[s])
            if bool(np.all(self.kin.hA[s, :n, : ctx.na] >= 0)):
                self.ep[EP_IDENTIFIED] = self.ep[EP_PROBES]  # probe steps until every raw action is identified
        a = -1
        if not self._following(ctx, pos, v, mov):
            if self._navigable(s, ctx, v) and (self._goal_plan(ctx, pos, v, mov) or self._goal_progress(ctx, pos, v, mov)):
                a = -1  # transfer: exploit as soon as the known operators reach (or make progress toward) the goal
            else:
                a = self._probe_action(p, s, ctx, pos, v)
        if a >= 0:
            self.stats[ST_PROBES] += 1
            self.ep[EP_PROBES] += 1
        elif self.cfg.planner_lrta:
            a = self._lrta(ctx, pos, v, mov)
        else:
            a = self._plan_action(ctx, pos, v, mov)
        self.pre = (s, pos, v, mov, a, p)
        self._focal_hash = p.focal_hash
        self.stats[ST_STEPS] += 1
        self.ep[EP_STEPS] += 1
        self._t_select = time.perf_counter() - t0
        return int(p.raw_acts[a])

    def _free_here(self, p, pos: np.ndarray) -> bool:
        step = int(self.stats[ST_STEPS]) * 2 + int(self.pre is not None and self.pre[5] is p)
        if self._free_cache[0] == step and self._free_cache[2] is p and np.array_equal(self._free_cache[3], pos):
            return self._free_cache[1]
        out = self._free_here_raw(p, pos)
        self._free_cache = (step, out, p, pos.copy())
        return out

    def _free_here_raw(self, p, pos: np.ndarray) -> bool:
        d = p.d
        if d == 0:
            return True
        occ = p.s_keys
        pk = pack_pos(pos[None, :], d)
        if occ.size and np.isin(pk, occ).any():
            return False
        nb = np.repeat(pos[None, :], 2 * d, axis=0)
        for i in range(d):
            nb[2 * i, i] += 1
            nb[2 * i + 1, i] -= 1
        return not np.isin(pack_pos(nb, d), occ).any()

    def _probe_action(self, p, s: int, ctx: PL.Ctx, pos: np.ndarray, v: int) -> int:
        if not self.cfg.curiosity or not self._learn_live(s):
            return -1
        if self.kin.complete(ctx.known, ctx.act_c, ctx.na, ctx.nst) and v >= 0:
            return -1
        if not self._locus_empty(p, pos):
            return -1
        na = ctx.na
        rs = self.kin.state_slot(s, p.focal_hash, create=False)
        safe = np.array([self._outcome_clean(s, p, pos, a, rs) for a in range(na)], dtype=bool)
        fresh = self._fresh(pos, p.d, rs, na) & safe
        tried = self.kin.emp_n[s, :na].sum(axis=1) > 0
        untried = np.flatnonzero(~tried & fresh)
        if untried.size:
            return self._attempt(untried[0], pos, p.d, rs)
        if v < 0:
            f = np.flatnonzero(self._fresh(pos, p.d, rs, na))
            return self._attempt(int(f[0]), pos, p.d, rs) if f.size else -1
        unk = np.flatnonzero(~ctx.known[:, v] & fresh)
        if unk.size:
            return self._attempt(unk[int(np.argmax(ctx.nd[unk, v]))], pos, p.d, rs)
        if not self._free_here(p, pos):
            return -1
        return self._move_to_unknown(p, s, ctx, pos, v)

    def _move_to_unknown(self, p, s: int, ctx: PL.Ctx, pos: np.ndarray, v: int) -> int:
        """First action of the shortest known in-place path to a state that still has unknown actions."""
        na = ctx.na
        target = np.zeros(ctx.nst, dtype=bool)
        for u in range(ctx.nst):
            ru = self.kin.raw_of(s, u)
            target[u] = bool(np.any(~ctx.known[:, u] & (self._fresh(pos, p.d, ru, na) if ru >= 0 else True)))
        prev = np.full(ctx.nst, -1, dtype=np.int64)
        first = np.full(ctx.nst, -1, dtype=np.int64)
        prev[v] = v
        frontier = [v]
        while frontier:
            nxt = []
            for u in frontier:
                if target[u] and u != v:
                    return int(first[u])
                for a in range(na):
                    c = int(ctx.act_c[a])
                    if c < 0 or not ctx.known[a, u] or ctx.Dw[c, u].any():
                        continue
                    w = int(ctx.T[c, u])
                    if 0 <= w < ctx.nst and prev[w] < 0:
                        prev[w] = u
                        first[w] = a if u == v else first[u]
                        nxt.append(w)
            frontier = nxt
        return -1

    def _outcome_clean(self, s: int, p, pos: np.ndarray, a: int, rs: int) -> bool:
        """Would any outcome of action a here be a clean observation? True when every surviving hypothesis
        predicts no motion or a resolved move into an empty position (a blocked move is then impossible)."""
        if self._free_here(p, pos):
            return True
        if not self._locus_empty(p, pos):
            return False
        ok, dw, res = self.kin.hyp_disp(s, a, rs)
        if not ok or not res.all():
            return False
        mv = np.abs(dw).sum(axis=1) > 1e-9
        if not mv.any():
            return True
        tgt = pos[None, :] + np.rint(dw[mv]).astype(np.int64)
        return not np.isin(pack_pos(tgt, p.d), p.s_keys).any()

    def _att_keys(self, pos: np.ndarray, d: int, rs: int, acts: np.ndarray) -> np.ndarray:
        pk = pack_pos(pos[None, :], d)[0]
        return PL.attempt_key(np.full(acts.size, pk), np.full(acts.size, rs), acts)

    def _fresh(self, pos: np.ndarray, d: int, rs: int, na: int) -> np.ndarray:
        k = self._att_keys(pos, d, rs, np.arange(na))
        return ~np.isin(k, self.ep_att[: self.ep_att_n])

    def _attempt(self, a: int, pos: np.ndarray, d: int, rs: int) -> int:
        k = int(self._att_keys(pos, d, rs, np.array([int(a)]))[0])
        if self.ep_att_n < ATT_CAP and not np.isin(k, self.ep_att[: self.ep_att_n]):
            self.ep_att[self.ep_att_n] = k
            self.ep_att_n += 1
            self.ep_att_ver += 1
        return int(a)

    def _locus_empty(self, p, pos: np.ndarray) -> bool:
        if p.d == 0 or p.s_keys.size == 0:
            return True
        return not np.isin(pack_pos(pos[None, :], p.d), p.s_keys).any()

    def _following(self, ctx: PL.Ctx, pos: np.ndarray, v: int, mov: np.ndarray) -> bool:
        if not (self.plan_goal and self.plan_i < self.plan_a.size and v >= 0):
            return False
        if self.plan_i > 0:
            key = int(PL.node_key(pos[None, :], np.array([v]), mov[None, : ctx.nm], ctx.d)[0])
            if int(self.plan_k[self.plan_i - 1]) != key:
                return False
        if self.plan_ver != self.ctx_ver:
            # the model changed since planning: keep the plan only while its next step is still predicted the same
            a = int(self.plan_a[self.plan_i])
            npos, nv, nmov, _, valid, _, _ = PL.successors(ctx, pos[None, :], np.array([v]), mov[None, :, :],
                                                           bool(self.cfg.use_override))
            nk = int(PL.node_key(npos[a][None, :], nv[a:a + 1], nmov[a][None, : ctx.nm], ctx.d)[0])
            if not valid[a] or nk != int(self.plan_k[self.plan_i]):
                self.plan_a = np.zeros(0, dtype=np.int64)
                return False
        return True

    def _goal_search(self, ctx: PL.Ctx, pos: np.ndarray, v: int, mov: np.ndarray) -> tuple:
        """Goal-directed weighted A*, computed at most once per environment step."""
        if self._search_step == int(self.stats[ST_STEPS]):
            return self._search_res
        key = (int(PL.node_key(pos[None, :], np.array([v]), mov[None, : ctx.nm], ctx.d)[0]), self.ctx_ver, self.sweep.done)
        if self._fail_key == key:  # same node, same model, no new heuristic information: same failed search
            res = self._search_res
        else:
            uo, up = bool(self.cfg.use_override), bool(self.cfg.sweep and self.cfg.portal_term)
            res = PL.astar(ctx, self.sweep, pos, v, mov, uo, up, PL.XT_GOAL, PL.BUDGET)
            self._count_plan(res[3])
            self._fail_key = key if not (res[0].size and res[2] == PL.EX_GOAL) else None
        self._search_step, self._search_res = int(self.stats[ST_STEPS]), res
        return res

    def _navigable(self, s: int, ctx: PL.Ctx, v: int) -> bool:
        """Aligned scope whose known translations span every coordinate: the planner can move anywhere."""
        return bool(self.kin.aligned(s) and v >= 0 and not self.cfg.planner_lrta and ctx.disp_rank == ctx.d)

    def _goal_progress(self, ctx: PL.Ctx, pos: np.ndarray, v: int, mov: np.ndarray) -> bool:
        """A partial goal search that still lowers the heuristic: moving along it beats probing more actions."""
        acts, _, out, _, prog = self._goal_search(ctx, pos, v, mov)
        return bool(ctx.d > 0 and acts.size and out != PL.EX_GOAL and prog > 1e-9)

    def _goal_plan(self, ctx: PL.Ctx, pos: np.ndarray, v: int, mov: np.ndarray) -> bool:
        acts, keys, out, _, _ = self._goal_search(ctx, pos, v, mov)
        if acts.size and out == PL.EX_GOAL:
            self.plan_a, self.plan_k, self.plan_i, self.plan_goal, self.plan_ver = acts, keys, 0, True, self.ctx_ver
            return True
        return False

    def _plan_action(self, ctx: PL.Ctx, pos: np.ndarray, v: int, mov: np.ndarray) -> int:
        """Follow a full plan; else plan to the goal; else explore for kinematics; else progress / explore / random."""
        if self._following(ctx, pos, v, mov):
            a = int(self.plan_a[self.plan_i])
            self.plan_i += 1
            return a
        live = self._learn_live(self.scope)
        incomplete = not self.kin.complete(ctx.known, ctx.act_c, ctx.na, ctx.nst)
        rs = self.kin.state_slot(self.scope, self._focal_hash, create=False)
        acts = np.zeros(0, dtype=np.int64)
        prog = 0.0
        uo, up = bool(self.cfg.use_override), bool(self.cfg.sweep and self.cfg.portal_term)
        if v >= 0:
            acts, keys, out, exp, prog = self._goal_search(ctx, pos, v, mov)
            if acts.size and out == PL.EX_GOAL:
                self.plan_a, self.plan_k, self.plan_i, self.plan_goal, self.plan_ver = acts, keys, 1, True, self.ctx_ver
                return int(acts[0])
            if acts.size and prog > 1e-9 and self._navigable(self.scope, ctx, v):
                # navigable model: real-time progress toward the goal comes before completing the kinematics
                self.plan_a, self.plan_k, self.plan_i, self.plan_goal, self.plan_ver = acts, keys, 1, True, self.ctx_ver
                return int(acts[0])
        if live and incomplete:
            self.stats[ST_EXPLORE] += 1
            self.ep[EP_EXPLORE] += 1
            unk = ~ctx.known[:, max(v, 0)] if v >= 0 else np.ones(ctx.na, dtype=bool)
            fresh = unk & self._fresh(pos, ctx.d, rs, ctx.na)
            p = self._memo[1]
            safe = fresh & np.array([self._outcome_clean(self.scope, p, pos, a, rs) for a in range(ctx.na)], dtype=bool)
            if safe.any():
                return self._attempt(int(np.flatnonzero(safe)[0]), pos, ctx.d, rs)
            ctx.att = np.sort(self.ep_att[: self.ep_att_n])
            ctx.raw_state = np.array([self.kin.raw_of(self.scope, u) for u in range(ctx.nst)], dtype=np.int64)
            for mode in (PL.XT_FREE, -1, PL.XT_ANY):
                if mode < 0:
                    if fresh.any():
                        f = np.flatnonzero(fresh)
                        return self._attempt(int(f[self.rng.integers(f.size)]), pos, ctx.d, rs)
                    continue
                if v < 0:
                    continue
                eacts, ekeys, _, exp, _ = PL.astar(ctx, self.sweep, pos, v, mov, uo, up, mode, PL.BUDGET)
                self._count_plan(exp)
                if eacts.size:
                    self.plan_a, self.plan_k, self.plan_i, self.plan_goal, self.plan_ver = eacts, ekeys, 1, True, self.ctx_ver
                    return int(eacts[0])
        if acts.size and prog > 1e-9:
            # real-time search: move along the whole path to the most promising frontier node, then replan
            self.plan_a, self.plan_k, self.plan_i, self.plan_goal, self.plan_ver = acts, keys, 1, True, self.ctx_ver
            return int(acts[0])
        if acts.size and self.cfg.sweep and self.sweep.active and not self.sweep.done:
            # the goal may still be reachable: the sweep has not settled yet, so step toward the best frontier
            # node (one step, then replan) instead of exploring novel prototypes
            self.plan_a, self.plan_k, self.plan_i, self.plan_goal, self.plan_ver = acts[:1], keys[:1], 1, True, self.ctx_ver
            return int(acts[0])
        if v >= 0:
            self.stats[ST_EXPLORE] += 1
            self.ep[EP_EXPLORE] += 1
            eacts, ekeys, _, exp, _ = PL.astar(ctx, self.sweep, pos, v, mov, uo, up, PL.XT_NOVEL, PL.BUDGET)
            self._count_plan(exp)
            if eacts.size:
                self.plan_a, self.plan_k, self.plan_i, self.plan_goal, self.plan_ver = eacts, ekeys, 1, True, self.ctx_ver
                return int(eacts[0])
        return self._random_known(ctx, v)

    def _count_plan(self, exp: int) -> None:
        self.stats[ST_PLANS] += 1
        self.stats[ST_INFER] += 1
        self.stats[ST_EXPANSIONS] += exp
        self.stats[ST_MAX_EXP] = max(int(self.stats[ST_MAX_EXP]), exp)
        self.ep[EP_PLANS] += 1

    def _random_known(self, ctx: PL.Ctx, v: int) -> int:
        self.stats[ST_RANDOM] += 1
        self.ep[EP_FALLBACK] += 1
        if v >= 0:
            kn = np.flatnonzero(ctx.known[:, v])
            if kn.size:
                return int(kn[self.rng.integers(kn.size)])
        return self.rng.integers(ctx.na)

    def _lrta(self, ctx: PL.Ctx, pos: np.ndarray, v: int, mov: np.ndarray) -> int:
        """Korf (1990) LRTA* over (position, state) keys with an optimistic value for unknown actions."""
        self.stats[ST_LRTA] += 1
        self.stats[ST_INFER] += 1
        if v < 0:
            return self._random_known(ctx, v)
        npos, nv, _, cost, valid, _, _ = PL.successors(ctx, pos[None, :], np.array([v]), mov[None, :, :],
                                                       bool(self.cfg.use_override))
        hs = self._lrta_get(pos[None, :], np.array([v]), ctx)[0]
        hn = self._lrta_get(npos, nv, ctx)
        unknown = ~ctx.known[:, v]
        Q = np.where(valid, cost + hn, np.where(unknown, hs, PL.INF))
        if PL.is_goal(ctx, npos, nv).any():
            Q = np.where(PL.is_goal(ctx, npos, nv) & valid, 0.0, Q)
        m = float(Q.min())
        if m < PL.INF / 2 and m > hs:
            self._lrta_set(pos, v, m, ctx)
        ties = np.flatnonzero(Q <= m + 1e-9)
        return int(ties[self.rng.integers(ties.size)])

    def _lrta_keys(self, pos: np.ndarray, v: np.ndarray, ctx: PL.Ctx) -> np.ndarray:
        return PL.focal_key(pos, v, ctx.d)

    def _lrta_get(self, pos: np.ndarray, v: np.ndarray, ctx: PL.Ctx) -> np.ndarray:
        k = self._lrta_keys(pos, v, ctx)
        out = PL.h_base(ctx, pos, False)
        if self.lrta_n:
            hit = np.isin(k, self.lrta_key[: self.lrta_n])
            if hit.any():
                o = np.argsort(self.lrta_key[: self.lrta_n])
                i = np.searchsorted(self.lrta_key[: self.lrta_n][o], k[hit])
                out[hit] = self.lrta_h[o[i]]
        return out

    def _lrta_set(self, pos: np.ndarray, v: int, val: float, ctx: PL.Ctx) -> None:
        k = int(self._lrta_keys(pos[None, :], np.array([v]), ctx)[0])
        hit = np.flatnonzero(self.lrta_key[: self.lrta_n] == k)
        if hit.size:
            self.lrta_h[int(hit[0])] = val
        elif self.lrta_n < LRTA_CAP:
            self.lrta_key[self.lrta_n] = k
            self.lrta_h[self.lrta_n] = val
            self.lrta_n += 1

    # ------------------------------------------------------------------ learning from the realized transition
    def observe(self, obs) -> None:
        t0 = time.perf_counter()
        if self.pre is None:
            return
        s, pos, v, mov, a, p = self.pre
        ctx = self.ctx
        p2 = self._perceive(IO.encode(obs))
        d = p.d
        live = self._learn_live(s)
        rs2 = self.kin.state_slot(s, p2.focal_hash, create=live)
        rs1 = self.kin.state_slot(s, p.focal_hash, create=False)
        rpos = p2.pos[p2.f].copy()
        dl = rpos - pos
        # 1. clean kinematic observation (free space, identity only with an empty neighbourhood)
        if v < 0 or not bool(ctx.known[a, v]):
            self._attempt(a, pos, d, rs1)
        if (live and self.cfg.use_align and rs1 >= 0 and rs2 == rs1 and not dl.any() and self.kin.aligned(s)
                and self._locus_empty(p, pos) and not self._clean(p, pos, dl, rs1, rs2)):
            self._weak_identity(s, p, pos, a, rs1)
        if live and rs1 >= 0 and rs2 >= 0 and self._clean(p, pos, dl, rs1, rs2):
            if self.kin.observe(s, a, rs1, rs2, dl, bool(self.cfg.use_align)):
                self.plan_a = np.zeros(0, dtype=np.int64)
            self._maybe_snapshot(s)
        v2 = self.kin.canon_state(s, rs2)
        # 2. predictions for the chosen action (prior: no overrides; effective: with overrides)
        if v >= 0:
            prior = PL.successors(ctx, pos[None, :], np.array([v]), mov[None, :, :], False)
            eff = PL.successors(ctx, pos[None, :], np.array([v]), mov[None, :, :], bool(self.cfg.use_override))
            pp, pv_, pvalid = prior[0][a], int(prior[1][a]), bool(prior[4][a])
            ep_, ev_, evalid = eff[0][a], int(eff[1][a]), bool(eff[4][a])
            c = int(ctx.act_c[a])
            pdl = ctx.Dw[max(c, 0), v] if c >= 0 else np.zeros(D_MAX, dtype=np.int64)
            pknown = bool(ctx.known[a, v])
        else:
            pp, pv_, pvalid, ep_, ev_, evalid, c, pdl, pknown = pos, -1, False, pos, -1, False, -1, np.zeros(D_MAX, dtype=np.int64), False
        if not (evalid and np.array_equal(ep_, rpos) and ev_ == v2) or p2.failed:
            self.plan_a = np.zeros(0, dtype=np.int64)
        if self.cfg.use_override and pknown and (not np.array_equal(pp, ep_) or pv_ != ev_ or pvalid != evalid):
            self.stats[ST_OVR_FIRED] += 1
            if not (np.array_equal(ep_, rpos) and ev_ == v2) and not (not evalid and p2.failed):
                self.stats[ST_OVR_MISS] += 1
        # 3. contact effects (Role A rows) for an attempted known translation into an occupied position
        if pknown and pdl.any() and d > 0:
            self._mark_seen(s, p, pos + pdl)
            self._contact(s, p, p2, pos, pdl, rpos)
        # 4. overrides from prior contradictions
        surprise = pknown and pvalid and (not np.array_equal(pp, rpos) or pv_ != v2) or (pknown and bool(p2.failed))
        if surprise:
            self.stats[ST_SURPRISE] += 1
            self.ep[EP_SURPRISE] += 1
            if self.cfg.use_override:
                self._record_override(s, ctx, p, p2, pos, v, c, pdl, rpos, v2)
            elif self.cfg.destructive and not self.weights_frozen and v2 >= 0:
                ca = self.kin.overwrite_canon(s, a, v, v2, rpos - pos)
                if ca >= 0:
                    self.stats[ST_DESTRUCT] += 1
                    if int(self.kin.c_meta[int(self.kin.s_canon[s]), 3]) == int(self.core.rc_meta[2]):
                        self.stats[ST_OPT] += self.core.overwrite_roleC(ca, v, v2, s, self.rng)
        self.step_latencies_ms.append((self._t_select + time.perf_counter() - t0) * 1000.0)

    def _weak_identity(self, s: int, p, pos: np.ndarray, a: int, rs: int) -> None:
        """A no-motion outcome that may be a blocked move still rules out every candidate that, under every
        hypothesis row, would have changed the focal state or moved it into an empty position."""
        ok, dw, res = self.kin.hyp_disp(s, a, rs)
        if not ok or dw.shape[0] == 0:
            return
        cols, turn = self.kin._last_cols, self.kin._last_turn
        mv = np.abs(dw).sum(axis=1) > 1e-9
        tgt = pos[None, :] + np.rint(dw).astype(np.int64)
        empty = ~np.isin(pack_pos(tgt, p.d), p.s_keys)
        rule_out_row = turn | (mv & res & empty)
        bad = []
        for c in np.unique(cols).tolist():
            if np.all(rule_out_row[cols == c]):
                bad.append(c)
        if self.kin.eliminate(s, a, np.asarray(bad, dtype=np.int64)):
            self.plan_a = np.zeros(0, dtype=np.int64)

    def _clean(self, p, pos: np.ndarray, dl: np.ndarray, u: int, w: int) -> bool:
        d = p.d
        if d == 0:
            return True
        occ = p.s_keys
        if occ.size and np.isin(pack_pos(pos[None, :], d), occ).any():
            return False
        n1 = int(np.abs(dl).sum())
        if n1 > 0:
            return not np.isin(pack_pos((pos + dl)[None, :], d), occ).any() and n1 <= 1
        if w != u:
            return True
        return self._outcome_clean(self.scope, p, pos, int(self.pre[4]), u)

    def _mark_seen(self, s: int, p, t: np.ndarray) -> None:
        hit = np.flatnonzero((p.pkey == pack_pos(t[None, :], p.d)[0]) & (np.arange(p.n) != p.f))
        if hit.size == 0:
            return
        k = int(self.ent_proto[int(hit[0])])
        if k > 0 and not self.ep_seen[k]:
            self.ep_seen[k] = True
            self.ep_eff_ver += 1
            if not (self.weights_frozen or s == EPH):
                self.kin.p_seen[s, k] = 1

    def _contact(self, s: int, p, p2, pos: np.ndarray, pdl: np.ndarray, rpos: np.ndarray) -> None:
        d = p.d
        t = pos + pdl
        tk = pack_pos(t[None, :], d)[0]
        hit = np.flatnonzero((p.pkey == tk) & (np.arange(p.n) != p.f))
        if hit.size == 0:
            return
        e = int(hit[0])
        k = int(self.ent_proto[e])
        if k <= 0:
            return
        dlr = rpos - pos
        if np.array_equal(dlr, pdl):
            kf = 1
        elif not dlr.any():
            kf = 0
        else:
            return  # not a plain contact outcome (slide, jump): overrides handle it
        j = np.flatnonzero(p2.ids == int(p.ids[e]))
        if j.size == 0:
            return
        pm = p2.pos[int(j[0])] - p.pos[e]
        if np.array_equal(pm, pdl):
            kpp = 1
        elif not pm.any():
            kpp = 0
        else:
            return
        bk = pack_pos((t + pdl)[None, :], d)[0]
        b = int(not np.any((p.pkey == bk) & (np.arange(p.n) != p.f)))
        frozen = self.weights_frozen or s == EPH
        sl = self.kin.slot_of(kf, kpp, create=not frozen)
        if sl < 0:
            return
        if int(self.ep_eff[k, b]) != sl:
            self.ep_eff[k, b] = sl
            self.ep_eff_ver += 1
        if not frozen:
            self.rows_pu.append(self.kin.focal_invariant(s, p.xd[p.f], False))
            self.rows_pv.append(p.xd[e].copy())
            self.rows_g.append(np.array([1.0, float(b)]))
            self.rows_y.append(sl)
            self.stats[ST_ROWS] += 1

    def _record_override(self, s: int, ctx: PL.Ctx, p, p2, pos: np.ndarray, v: int, c: int, pdl: np.ndarray,
                         rpos: np.ndarray, v2: int) -> None:
        tab = self.ovr_ep if (self.weights_frozen or s == EPH) else self.ovr
        d = p.d
        changed = False
        dlr = rpos - pos
        # hazard: the episode ended in failure at the landing cell
        if p2.failed and d > 0:
            lk = pack_pos(rpos[None, :], d)[0]
            hit = np.flatnonzero((p.pkey == lk) & (np.arange(p.n) != p.f))
            if hit.size:
                changed |= tab.record(s, OV.R_HAZARD, int(p.ehash[int(hit[0])]), 0, OV.M_HAZARD, 0, 0, True)
        lp_e = np.flatnonzero((p.pkey == pack_pos(pos[None, :], d)[0]) & (np.arange(p.n) != p.f)) if d > 0 else np.zeros(0, dtype=np.int64)
        locus = False
        if lp_e.size and c >= 0:
            lh = int(p.ehash[int(lp_e[0])])
            # locus effect: which canonical operator reproduces the realized outcome from this state?
            cols = [c2 for c2 in range(ctx.ncols) if c2 != c and ctx.known_col[c2, v] and int(ctx.T[c2, v]) == v2
                    and np.array_equal(ctx.Dw[c2, v], dlr)]
            locus = True
            if cols:
                changed |= tab.record(s, OV.R_LOCUS, lh, c, OV.M_OPSUB, int(cols[0]), 0, True)
            elif pdl.any() and np.array_equal(dlr, -pdl) and v2 == int(ctx.T[c, v]):
                changed |= tab.record(s, OV.R_LOCUS, lh, c, OV.M_LINEAR, -1, 0, True)
            elif v2 >= 0 and v2 != int(ctx.T[c, v]) and not dlr.any():
                changed |= tab.record(s, OV.R_LOCUS, lh, c + 64 * (v + 1), OV.M_DISC, v2, 0, True)
            else:
                locus = False
        if not locus and pdl.any() and c >= 0:
            t = pos + pdl
            hit = np.flatnonzero((p.pkey == pack_pos(t[None, :], d)[0]) & (np.arange(p.n) != p.f))
            if hit.size:
                e = int(hit[0])
                sh = int(p.ehash[e])
                k = int(self.ent_proto[e])
                n1 = int(np.abs(pdl).sum())
                along = int(np.dot(dlr, pdl)) // max(n1 * n1, 1)
                collinear = np.array_equal(dlr, along * pdl)
                if not dlr.any() and not ctx.novel[k]:
                    changed |= tab.record(s, OV.R_SURFACE, sh, c, OV.M_BLOCK, 0, 0, True)
                    changed |= tab.record(s, OV.R_SURFACE, sh, OV.ANY_OP, OV.M_BLOCK, 0, 0, True)
                elif collinear and along >= 2 and self._slide_fits(ctx, pos, pdl, k, rpos):
                    changed |= tab.record(s, OV.R_SURFACE, sh, c, OV.M_SLIDE, 0, 0, True)
                    changed |= tab.record(s, OV.R_SURFACE, sh, OV.ANY_OP, OV.M_SLIDE, 0, 0, True)
                elif dlr.any() and not np.array_equal(dlr, pdl):
                    lk = pack_pos(rpos[None, :], d)[0]
                    land = np.flatnonzero((p.pkey == lk) & (np.arange(p.n) != p.f))
                    if land.size and not p2.failed:
                        changed |= tab.record(s, OV.R_PORTAL, sh, 0, OV.M_PORTAL, int(p.ehash[int(land[0])]), 0, True)
                    elif not p2.failed:
                        changed |= self.ovr_ep.record(s, OV.R_EXACT, int(pack_pos(t[None, :], d)[0]), 0, OV.M_EXACT,
                                                      int(lk), 0, True)
        if changed:
            self.stats[ST_OVR_W] += 1
            self.plan_a = np.zeros(0, dtype=np.int64)

    def _slide_fits(self, ctx: PL.Ctx, pos: np.ndarray, pdl: np.ndarray, k: int, rpos: np.ndarray) -> bool:
        """Does collinear continuation over prototype k reproduce the realized landing?"""
        surf = ctx.surf
        ctx.surf = surf.copy()
        ctx.surf[k, ctx.ncols] = OV.M_SLIDE
        haz = ctx.hazard
        ctx.hazard = np.zeros_like(haz)
        out = PL.Sweep.simulate(ctx, pos[None, :], pdl)
        ctx.surf, ctx.hazard = surf, haz
        return out is not None and np.array_equal(out, rpos)

    # ------------------------------------------------------------------ persistence (PI05)
    def _arrays(self) -> list[np.ndarray]:
        return ([self.cfg.vector(), self.stats, self.last_scope, self.rng.state] + self.kin.arrays()
                + self.core.arrays() + self.ovr.arrays())

    def export_persistent_state(self) -> bytes:
        return PZ.pack(self._arrays())

    def import_persistent_state(self, blob: bytes) -> None:
        arrs = PZ.unpack(blob)
        dst = self._arrays()
        if len(arrs) != len(dst):
            raise ValueError("PI05 layout mismatch")
        self.cfg.load(arrs[0])
        for x, y in zip(dst[1:], arrs[1:]):
            x[...] = y
        self.ovr.version[0] += 1
        self.eph_eff, self.eph_seen = None, None
        self._ep_reset()

    def persistent_state_sha256(self) -> str:
        return PZ.sha256(self.export_persistent_state())


def scope_count() -> int:
    return SCOPE_CAP


def state_cap() -> int:
    return M_MAX


def goal_kind_pos() -> int:
    return GK_POS
