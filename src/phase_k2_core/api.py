"""K.2 agent: perception -> scope/alignment -> prior + overrides -> planning (A* / finite-horizon value) -> learning.

Episode protocol: begin_episode(); loop { a = select(obs); observe(next_obs) }; end_episode().
weights_frozen disables Role A/C training, effect-slot creation, canonical-bank writes, persistent scope
creation and persistent override / reward / commit-identification writes; live state (ephemeral scope tables, the
episode contact table, the episode override table, the episodic chemistry belief, sweep values, plans) keeps
updating from observed transitions. The ephemeral scope and its contact table carry over between consecutive
frozen episodes with the same raw action set (one unseen domain); a different action set replaces them.
learn_transitions = 0 additionally disables every kinematic table update (untrained control).

Goals: GK_POS / GK_ATTR use weighted A* (+ bounded backward sweep); GK_MAX_VAL maximizes the exact undiscounted
predicted return over the remaining budget (value.dp_plan) with commit actions (arity 2) as terminal choices.
Commit actions are never probed. Cube scopes with trial structure use the episodic chemistry belief (chem.py),
cleared at begin_episode (and at every trial reset only under clear_ep_on_trial_reset = 1).
"""

from __future__ import annotations

import time

import numpy as np

from . import chem as CH
from . import interface as IO
from . import override as OV
from . import persist as PZ
from . import planner as PL
from . import value as VL
from .effects import K_CV, MP, NULL, RW_CAP, Kinematics
from .relcore import G, RelCore, TabCore
from .state import A_MAX, C_MAX, D_MAX, EPH, GK_ATTR, GK_MAX_VAL, GK_POS, M_MAX, PAIR_CAP, PROTO_CAP, SCOPE_CAP, Rng, pack_pos, perceive

PERSISTENT_BUDGET_BYTES = 5 * 1024 * 1024
(ST_STEPS, ST_INFER, ST_PROBES, ST_SURPRISE, ST_PLANS, ST_EXPANSIONS, ST_SWEEP_POPS, ST_MAX_SWEEPS_STEP, ST_LRTA,
 ST_RANDOM, ST_OPT, ST_CANON_W, ST_OVR_W, ST_DESTRUCT, ST_EPISODES, ST_ROWS, ST_CTX, ST_EXPLORE, ST_MAX_EXP,
 ST_OVR_FIRED, ST_OVR_MISS, ST_VALUE_OVR, ST_CHEM_EXPLORE, ST_DP) = range(24)
N_ST = 24
(EP_STEPS, EP_PROBES, EP_SURPRISE, EP_ALIGN_DONE, EP_PLANS, EP_FALLBACK, EP_EXPLORE, EP_SWEEP_POPS,
 EP_IDENTIFIED, EP_COMMITS, EP_TRIALS) = range(11)
N_EP = 11
LRTA_CAP = 8192
ATT_CAP = 2048
ROLE_C_STEPS = 400
TR_CAP_LSTD = 512
B_DEFAULT = 32  # planning horizon when the world reports no budget


class Config:
    FIELDS = 17

    def __init__(self, seed: int = 0, backend: int = 0, use_align: int = 1, use_override: int = 1, sweep: int = 1,
                 planner_lrta: int = 0, ewc_mode: int = 0, destructive: int = 0, canon_write: int = 1,
                 freeze_weights: int = 0, curiosity: int = 1, learn_transitions: int = 1, portal_term: int = 1,
                 use_replay: int = 1, clear_ep_on_trial_reset: int = 0, use_rew_regression: int = 1,
                 value_mode: int = 0) -> None:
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
        self.use_replay = int(use_replay)
        self.clear_ep_on_trial_reset = int(clear_ep_on_trial_reset)
        self.use_rew_regression = int(use_rew_regression)
        self.value_mode = int(value_mode)

    def vector(self) -> np.ndarray:
        return np.array([self.seed, self.backend, self.use_align, self.use_override, self.sweep, self.planner_lrta,
                         self.ewc_mode, self.destructive, self.canon_write, self.freeze_weights, self.curiosity,
                         self.learn_transitions, self.portal_term, self.use_replay, self.clear_ep_on_trial_reset,
                         self.use_rew_regression, self.value_mode], dtype=np.int64)

    def load(self, v: np.ndarray) -> None:
        (self.seed, self.backend, self.use_align, self.use_override, self.sweep, self.planner_lrta, self.ewc_mode,
         self.destructive, self.canon_write, self.freeze_weights, self.curiosity, self.learn_transitions,
         self.portal_term, self.use_replay, self.clear_ep_on_trial_reset, self.use_rew_regression,
         self.value_mode) = (int(x) for x in v.tolist())


class PhaseK2Agent:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.kin = Kinematics(TR_CAP_LSTD if cfg.value_mode == 1 else 1)
        self.core = TabCore(cfg.seed) if cfg.backend == 2 else RelCore(cfg.backend, cfg.seed, cfg.ewc_mode, cfg.use_replay)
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
        self.ep_seen = np.zeros((PROTO_CAP, 2), dtype=bool)  # contact tried per (prototype, beyond_empty)
        self.ent_proto = np.zeros(0, dtype=np.int64)
        self.mov_ent = np.zeros(0, dtype=np.int64)
        self.chem_c = -1
        self.chem_ok = np.zeros((A_MAX, C_MAX, 2), dtype=np.uint8)
        self.chem_null = np.zeros(A_MAX, dtype=np.uint8)
        self.chem_ver = 0
        self.rows_pu: list[np.ndarray] = []
        self.rows_pv: list[np.ndarray] = []
        self.rows_g: list[np.ndarray] = []
        self.rows_y: list[int] = []
        self._trial_reset_tables()
        self.kin.end_episode()
        self.sweep.reset()
        self.lrta_key[:] = 0
        self.lrta_h[:] = 0.0
        self.lrta_n = 0
        self.ovr_ep.clear()

    def _trial_reset_tables(self) -> None:
        """Planning caches and attempt keys (cleared at every episode start and every trial reset)."""
        self.ep_att = np.zeros(ATT_CAP, dtype=np.int64)  # keys of (pose, raw state, action) tried this episode
        self.ep_att_n = 0
        self.ep_att_ver = 0
        self.ctx = None
        self.ctx_ver = None
        self.plan_a = np.zeros(0, dtype=np.int64)
        self.plan_k = np.zeros(0, dtype=np.int64)
        self.plan_i = 0
        self.plan_goal = False
        self.plan_ver = None
        self._free_cache = (-1, False, None, None)
        self.pre = None
        self._memo = None
        self._search_step = -1
        self._search_res = None
        self._fail_key = None
        self._succ_cache = None
        self._succ1 = None
        self._trial_start = True
        self._focal_hash = 0
        self._last_a = -1
        self._last_moved = False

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
            s = kin.add_scope(p.raw_acts, p.arity, p.d, p.dv, ephemeral=self.weights_frozen)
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
        if self._chem_entry(s) >= 0:
            return
        if (self.cfg.use_align and int(kin.c_n[0]) > 0 and int(kin.s_tried[s]) != int(kin.c_version[0])
                and self._align_to_bank(s)):
            return
        kin.s_tried[s] = int(kin.c_version[0])
        c = kin.write_canon(s)
        if c < 0:
            return
        self.stats[ST_CANON_W] += 1
        na, ns = int(kin.c_meta[c, 0]), int(kin.c_meta[c, 1])
        self.core.set_canonical(c, kin.c_T[c], na, ns, s, (kin.c_commit[c] == 0))
        self.core.n_slots[0] = kin.sl_n[0]
        self.stats[ST_OPT] += self.core.train_roleC(s, ROLE_C_STEPS, 0.02, self.rng)
        kin.start_alignment(s, c, identity=True)
        kin.s_tried[s] = int(kin.c_version[0])
        kin.snapshot_rewards(s, final=kin.design_identifiable(s))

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
        """(k_f, k_p, novel) for the focal acting on prototype k with beyond_empty = b.

        Context separation (K.1-v2 B1 fix): an observed contact under b = 1 that left both entities in place
        ([0, 0]) also predicts b = 0; a contact under b = 0 never predicts b = 1, and seen flags are per (k, b)."""
        sl = int(self.ep_eff[k, b])
        if sl < 0 and b == 0:
            o = int(self.ep_eff[k, 1])
            if o >= 0 and int(self.kin.sl[o, 0]) == 0 and int(self.kin.sl[o, 1]) == 0:
                sl = o
        if sl >= 0:
            return int(self.kin.sl[sl, 0]), int(self.kin.sl[sl, 1]), 0
        if int(self.kin.sl_n[0]) > 0 and self._pred_fam[k, b]:
            pr = self._pred[k, b]
            j = int(np.argmax(pr))
            if pr[j] >= 0.5:
                return int(self.kin.sl[j, 0]), int(self.kin.sl[j, 1]), 0
        if int(self.kin.sl_n[0]) > 0 and b == 0 and self._pred_fam[k, 1]:
            pr = self._pred[k, 1]
            j = int(np.argmax(pr))
            if pr[j] >= 0.5 and int(self.kin.sl[j, 0]) == 0 and int(self.kin.sl[j, 1]) == 0:
                return 0, 0, 0  # blocked with free space behind => blocked with an entity behind
        seen = bool(self.ep_seen[k, b]) or bool(self.kin.p_seen[s, k, b])
        return 1, 0, int(not seen)

    def contact_prediction(self, p, e: int) -> np.ndarray:
        """Predicted (k_f, k_p) of entity e for b = 0 and b = 1 (diagnostic: first-contact accuracy)."""
        s = self.scope
        k = int(self.ent_proto[e])
        self._batch_predict(s, p, int(self.kin.p_n[s]))
        out = np.zeros((2, 2), dtype=np.int64)
        for b in (0, 1):
            f_, p_, _ = self._effect_pattern(s, p, k, b)
            out[b] = (f_, p_)
        return out

    def _batch_predict(self, s: int, p, npro: int) -> None:
        """Role A effect-slot probabilities for every familiar prototype and both contexts in one call."""
        from .relcore import S_CAP
        self._pred = np.zeros((PROTO_CAP, 2, S_CAP))
        self._pred_fam = np.zeros((PROTO_CAP, 2), dtype=bool)
        if int(self.kin.sl_n[0]) == 0:
            return
        for k in range(1, npro):
            for b in (0, 1):
                self._pred_fam[k, b] = self.core.familiar(self.kin.p_pairs[s, k], b)
        ks = [k for k in range(1, npro) if self._pred_fam[k].any()]
        if not ks:
            return
        self.core.n_slots[0] = self.kin.sl_n[0]
        fu = self.kin.focal_invariant(s, p.xd[p.f], False)
        kk = np.repeat(np.asarray(ks, dtype=np.int64), 2)
        bb = np.tile(np.array([0.0, 1.0]), len(ks))
        pr = self.core.predict(s, np.repeat(fu[None, :], kk.size, axis=0), self.kin.p_pairs[s, kk], np.stack([np.ones(kk.size), bb], axis=1))
        self._pred[kk, bb.astype(np.int64)] = pr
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
        ctx.commit = kin.s_ar[s, :na] == 2
        npro = int(kin.p_n[s])
        cls = np.zeros((PROTO_CAP, 2), dtype=np.int64)
        novel = np.zeros((PROTO_CAP, 2), dtype=bool)
        kf = np.ones((PROTO_CAP, 2), dtype=np.int64)
        kp = np.zeros((PROTO_CAP, 2), dtype=np.int64)
        self._batch_predict(s, p, npro)
        for k in range(1, npro):
            for b in (0, 1):
                f_, p_, nv_ = self._effect_pattern(s, p, k, b)
                kf[k, b], kp[k, b] = f_, p_
                novel[k, b] = bool(nv_)
                cls[k, b] = PL.CL_PASS if f_ == 1 else PL.CL_BLOCK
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
        ctx.pass_any = (cls == PL.CL_PASS).any(axis=1)
        tabs = [self.ovr, self.ovr_ep] if self.cfg.use_override else []
        surf, loc, locv, disc, portal, hazard, _ = OV.dense_tables(tabs, s, kin.p_key[s], npro, NULL + 1, ctx.nst)
        ctx.surf, ctx.loc, ctx.locv, ctx.disc, ctx.hazard = surf, loc, locv, disc, hazard
        if d == 0:
            for tab in tabs:
                hs, ops, nh = tab.state_rows(s)
                for h_, op_, n_ in zip(hs.tolist(), ops.tolist(), nh.tolist()):
                    u = self._planner_state_of_hash(s, h_)
                    w = self._planner_state_of_hash(s, n_)
                    if 0 <= op_ <= NULL and 0 <= u < ctx.nst and 0 <= w < ctx.nst:
                        ctx.disc[0, op_, u] = w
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
        rank_scope = bool(kin.aligned(s) and int(kin.s_mode[s]) == 1)
        ms = kin.rank_model(s)[1] if rank_scope else ctx.nst
        if p.goal_kind == GK_ATTR:
            rs = kin.state_slot(s, p.goal_hash, create=False)
            vg = kin.canon_state(s, rs)
            if vg >= 0:
                ctx.goal_states[vg] = True
            elif kin.aligned(s):
                for v in range(min(ctx.nst, ms)):
                    ctx.goal_states[v] = kin.raw_of(s, v) < 0
        ctx.rank_h = rank_scope
        ctx.goal_ranks = np.flatnonzero(ctx.goal_states[:ms]) if rank_scope else np.zeros(0, dtype=np.int64)
        ctx.use_ovr_sweep = bool(self.cfg.use_override)
        # learned translation set for the sweep and the heuristic scale
        mv = known[:na, : ctx.nst]
        cols = np.clip(act_c[:na], 0, NULL)
        D_all = Dw[cols][:, : ctx.nst][mv]
        D_all = D_all[np.any(D_all != 0, axis=1)]
        ctx.disp_set = np.unique(D_all, axis=0) if D_all.size else np.zeros((0, D_MAX), dtype=np.int64)
        ctx.vmax = float(np.abs(ctx.disp_set).sum(axis=1).max()) if ctx.disp_set.shape[0] else 1.0
        if rank_scope:
            stp = np.abs(kin.steps_of(int(kin.s_canon[s]))[np.clip(act_c[:na], 0, NULL)])
            stp = stp[(act_c[:na] >= 0) & ~ctx.commit]
            ctx.vmax = float(max(int(stp.max()) if stp.size else 1, 1))
        ctx.disp_rank = int(np.linalg.matrix_rank(ctx.disp_set[:, :d].astype(np.float64))) if d and ctx.disp_set.shape[0] else 0
        self.stats[ST_CTX] += 1
        return ctx

    def _planner_state_of_hash(self, s: int, h: int) -> int:
        rs = self.kin.state_slot(s, int(h), create=False)
        return self.kin.canon_state(s, rs)

    @staticmethod
    def _costs_only_rose(a: PL.Ctx, b: PL.Ctx) -> bool:
        """True when the new model can only lengthen position-level paths (no new moves, passages or shortcuts)."""
        if a.d != b.d or a.d == 0 or not np.array_equal(a.disp_set, b.disp_set) or a.goal_kind != b.goal_kind:
            return False
        if not np.array_equal(a.goal_pos, b.goal_pos) or not np.array_equal(a.s_keys, b.s_keys):
            return False
        n = min(a.pass_any.size, b.pass_any.size)
        if np.any(~a.pass_any[:n] & b.pass_any[:n]) or np.any(a.hazard[:n] & ~b.hazard[:n]):
            return False
        if np.any(b.has_exit & ~a.has_exit) or not np.array_equal(a.surf[:, -1] == OV.M_SLIDE, b.surf[:, -1] == OV.M_SLIDE):
            return False
        return b.ex_in.size == a.ex_in.size

    @staticmethod
    def _sweep_inputs_equal(a: PL.Ctx, b: PL.Ctx) -> bool:
        """Same goal, translation set, static map, passability, hazards, slides and portal exits (d > 0)."""
        if a.d != b.d or a.d == 0 or a.goal_kind != b.goal_kind or a.ncols != b.ncols or a.cls.shape != b.cls.shape:
            return False
        pairs = ((a.goal_pos, b.goal_pos), (a.disp_set, b.disp_set), (a.s_keys, b.s_keys), (a.s_proto, b.s_proto),
                 (a.pass_any, b.pass_any), (a.hazard, b.hazard), (a.has_exit, b.has_exit), (a.exit_pos, b.exit_pos),
                 (a.surf[:, -1], b.surf[:, -1]), (a.novel, b.novel))
        return all(x.shape == y.shape and np.array_equal(x, y) for x, y in pairs)

    def _ctx_version(self, s: int) -> tuple:
        return (int(self.kin.version[s]), int(self.ovr.version[0]), int(self.ovr_ep.version[0]), self.ep_eff_ver,
                int(self.kin.sl_n[0]), len(self.kin.pend), int(self.kin.c_version[0]))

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
        live = self._learn_live(s)
        if p.trial_reset:
            self.ep[EP_TRIALS] += 1
            if live:
                self.kin.s_trial[s] = 1
            if self.ep[EP_STEPS] > 0:
                self._new_trial()
                p = self._perceive(IO.encode(obs))
        self.kin.state_slot(s, p.focal_hash, create=live, cv=p.cv[p.f])
        self.kin.focal_invariant(s, p.xd[p.f], live)
        self.kin.opt = p.goal_kind == GK_MAX_VAL
        if self.chem_c < 0 and self._chem_entry(s) >= 0:
            self._chem_init(s)
        ctx = self._ensure_ctx(s, p)
        pos, v, mov = self._node(p, s)
        self._focal_hash = p.focal_hash
        pops = self.sweep.step(ctx, PL.B_SWEEP) if self.cfg.sweep else 0
        self.stats[ST_SWEEP_POPS] += pops
        self.ep[EP_SWEEP_POPS] += pops
        self.stats[ST_MAX_SWEEPS_STEP] = max(int(self.stats[ST_MAX_SWEEPS_STEP]), pops)
        if self.ep[EP_ALIGN_DONE] < 0 and self.kin.complete(ctx.known, ctx.act_c, ctx.na, ctx.nst) and v >= 0:
            self.ep[EP_ALIGN_DONE] = self.ep[EP_STEPS]
        if self.ep[EP_IDENTIFIED] < 0 and self.kin.aligned(s) and self.kin.identified(s):
            self.ep[EP_IDENTIFIED] = self.ep[EP_PROBES]  # probe steps until every raw action is identified
        a = -1
        if p.goal_kind == GK_MAX_VAL:
            a = self._value_action(p, s, ctx, pos, v, mov)
        else:
            if not self._following(ctx, pos, v, mov):
                if self._navigable(s, ctx, v) and (self._goal_plan(ctx, pos, v, mov) or self._goal_progress(ctx, pos, v, mov)):
                    a = -1  # transfer: exploit as soon as the known operators reach (or make progress toward) the goal
                elif self._unranked(s, v):
                    a = self._link_action(p, s, ctx, pos)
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

    def _new_trial(self) -> None:
        """A trial reset inside the episode: plans and attempt keys restart; under clear_ep_on_trial_reset every
        episode-local table (chemistry belief, contacts, episode overrides, sweep, LRTA*) is cleared as well."""
        self._trial_reset_tables()
        if self.cfg.clear_ep_on_trial_reset:
            self.chem_c = -1
            self.chem_ok[...] = 0
            self.chem_null[...] = 0
            self.ep_eff[...] = -1
            self.ep_seen[...] = False
            self.ep_eff_ver += 1
            self.ovr_ep.clear()
            self.sweep.reset()
            self.lrta_key[:] = 0
            self.lrta_h[:] = 0.0
            self.lrta_n = 0
            self.kin.end_episode()

    def _rank_scope(self, s: int) -> bool:
        return bool(self.kin.aligned(s) and int(self.kin.s_mode[s]) == 1)

    def _unranked(self, s: int, v: int) -> bool:
        """Rank scope whose current state has no rank yet (unvisited or not linked to the ranked chain)."""
        return self._rank_scope(s) and (v < 0 or v >= int(self.kin.rank_model(s)[1]))

    def _link_action(self, p, s: int, ctx: PL.Ctx, pos: np.ndarray) -> int:
        """Unranked current state of a rank scope: step with the smallest identified rank shift (upward first) until
        a transition links the state to a ranked one."""
        kin = self.kin
        if not self.cfg.learn_transitions:
            return -1
        c = int(kin.s_canon[s])
        st = kin.steps_of(c)
        n = int(kin.rk_n[s])
        rs = kin.state_slot(s, p.focal_hash, create=False)
        fresh = self._fresh(pos, p.d, rs, ctx.na)
        cand = []
        for a in kin.unary(s).tolist():
            col = int(kin.rk_A[s, 0, a])
            if col < 0 or np.any(kin.rk_A[s, :n, a] != col) or int(st[col]) == 0:
                continue
            cand.append((abs(int(st[col])), -int(st[col]), a))
        if not self._learn_live(s) and self._last_a >= 0 and self._last_moved:
            # frozen: the unranked state cannot be ranked, so keep sweeping the chain in the direction of travel
            for _, _, a in cand:
                if a == self._last_a and fresh[a]:
                    return self._attempt(a, pos, p.d, rs)
        for _, _, a in sorted(cand):
            if fresh[a]:
                return self._attempt(a, pos, p.d, rs)
        return self._probe_action(p, s, ctx, pos, -1)

    # ------------------------------------------------------------------ value planning (GK_MAX_VAL)
    def _value_entry(self, s: int) -> int:
        """Canonical entry whose reward snapshot predicts this scope's payouts (-1: none)."""
        if self.kin.aligned(s):
            return int(self.kin.s_canon[s])
        return self._chem_entry(s)

    def _commit_cols(self, s: int, a: int) -> np.ndarray:
        kin = self.kin
        c = self._value_entry(s)
        if c < 0:
            return np.zeros(0, dtype=np.int64)
        if int(kin.s_ident[s]):
            return np.array([a], dtype=np.int64)
        cols = kin.candidates(c, 2)
        ok = cols[kin.cmt_ok[s, a, cols] > 0]
        return ok if ok.size else cols

    def _state_feats(self, s: int, nst: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(phi[S, NF], features available[S], raw slot[S], state hash[S]) of the planner states 0..S-1."""
        kin = self.kin
        raw = np.array([kin.raw_of(s, v) for v in range(nst)], dtype=np.int64)
        hashes = np.where(raw >= 0, kin.s_st[s, np.clip(raw, 0, M_MAX - 1)], 0)
        rn = np.zeros(nst)
        cv = np.zeros((nst, C_MAX))
        if int(kin.s_dv[s]) > 0:
            cv = kin.s_cv[s, np.clip(raw, 0, M_MAX - 1)]
            ok = raw >= 0
        else:
            rk, ms = kin.state_rank(s)
            ok = rk[:nst] >= 0 if ms > 0 else np.zeros(nst, dtype=bool)
            rn = np.where(ok, rk[:nst] / max(ms - 1, 1), 0.0)
        return VL.feats(rn, cv), ok, raw, hashes

    def _commit_matrix(self, s: int, phi: np.ndarray, ok: np.ndarray, raw: np.ndarray, hashes: np.ndarray,
                       na: int) -> tuple[np.ndarray, float]:
        """Terminal payout predictions commit[na, S] (NEG for unary actions) and the unary step reward."""
        kin = self.kin
        S = phi.shape[0]
        out = np.full((na, S), VL.NEG)
        c = self._value_entry(s)
        # a provisional snapshot (design not yet identifiable) is the source scope's own live fit: use it with
        # identifiability (optimism elsewhere) there, and as the best available prior in aligned scopes
        has_c = c >= 0 and (int(kin.c_wset[c]) == 2 or (int(kin.c_wset[c]) == 1 and not int(kin.s_ident[s])))
        nobs = int(min(kin.rw_n[s], RW_CAP))
        obs_r = kin.rw_r[s, :nobs]
        U = max(0.0, float(obs_r.max()) if nobs else 0.0) + 1.0
        W, fit, Phi_o = (None, None, None)
        exists = np.ones(S, dtype=bool)
        if self._rank_scope(s):
            # rank scope: positions outside the representative ladder do not exist (unranked visited states do)
            rk, _ = kin.state_rank(s)
            Sr = int(kin.rank_model(s)[1])
            exists = (rk[:S] >= 0) | (np.arange(S) >= Sr)
        if kin.rs_n[s] > 0:
            step = float(kin.rs_sum[s] / kin.rs_n[s])
        elif has_c:
            un = np.flatnonzero(kin.c_commit[c, : int(kin.c_meta[c, 0])] == 0)
            step = float(kin.c_w[c, int(un[0]), 0]) if un.size else 0.0
        else:
            step = 0.0
        for a in np.flatnonzero(kin.s_ar[s, :na] == 2).tolist():
            pred = np.full(S, np.nan)
            cols = self._commit_cols(s, a)
            mo = (kin.rw_a[s, :nobs] == a)
            if self.cfg.value_mode == 1:
                if has_c:
                    pred = np.where(ok, phi @ kin.c_lw[c], np.nan)
                elif kin.tr_n[s] > 0 and ok.any():
                    pred = np.where(ok, phi @ kin.fit_lstd(s), np.nan)
            elif not self.cfg.use_rew_regression:
                pred = self._tabular_pred(s, a, raw, c, has_c, cols, S)
            elif has_c and cols.size:
                pred = np.where(ok, (phi @ kin.c_w[c, cols].T).mean(axis=1), np.nan)
            elif ok.any() and mo.any():
                if W is None:
                    W, fit, Phi_o = kin.fit_scope(s)
                if fit[a]:
                    _, oko = kin.slot_feats(s, kin.rw_slot[s, :nobs])
                    ident = VL.identifiable(Phi_o[mo & oko], phi)
                    pred = np.where(ok & ident, phi @ W[a], np.nan)
            miss = np.isnan(pred)
            if miss.any() and mo.any():
                tp = self._tabular_pred(s, a, raw, -1, False, cols, S)
                pred = np.where(miss, tp, pred)
            pred = np.where(np.isnan(pred), U, pred)
            pred = np.where(exists, pred, VL.NEG)
            if self.cfg.use_override:
                op = int(cols[0]) if cols.size == 1 else -1
                for tab in (self.ovr, self.ovr_ep):
                    hs, ops, vf, w = tab.value_rows(s)
                    for h_, o_, f_, w_ in zip(hs.tolist(), ops.tolist(), vf.tolist(), w.tolist()):
                        if o_ != op:
                            continue
                        hit = np.flatnonzero(hashes == h_)
                        pred[hit] = w_ * pred[hit] + (1.0 - w_) * f_
            out[a] = pred
        return out, step

    def _tabular_pred(self, s: int, a: int, raw: np.ndarray, c: int, has_c: bool, cols: np.ndarray, S: int) -> np.ndarray:
        """Per-state mean payouts: the scope's own observations, else the canonical per-state means (same state for
        the source scope, same absolute rank for rank scopes); NaN where neither exists."""
        kin = self.kin
        nobs = int(min(kin.rw_n[s], RW_CAP))
        pred = np.full(S, np.nan)
        for v in range(S):
            u = int(raw[v])
            if u >= 0:
                m = (kin.rw_a[s, :nobs] == a) & (kin.rw_slot[s, :nobs] == u)
                if m.any():
                    pred[v] = float(kin.rw_r[s, :nobs][m].mean())
        if has_c and cols.size:
            rk, ms = kin.state_rank(s)
            ns = int(kin.c_meta[c, 1])
            inv = np.full(MP, -1, dtype=np.int64)
            if int(kin.c_lin[c]):
                inv[kin.c_rank[c, :ns]] = np.arange(ns)
            for v in range(S):
                if not np.isnan(pred[v]):
                    continue
                if int(kin.s_ident[s]):
                    cs = v if v < ns else -1
                elif ms > 0 and rk[v] >= 0:
                    cs = int(inv[rk[v]])
                else:
                    cs = -1
                if cs >= 0 and kin.c_tabn[c, cols, cs].max() > 0:
                    m = kin.c_tabn[c, cols, cs] > 0
                    pred[v] = float(kin.c_tab[c, cols, cs][m].mean())
        return pred

    def _succ_all(self, ctx: PL.Ctx) -> tuple[np.ndarray, np.ndarray]:
        """Successor table of every planner state (d = 0): nxt[na, S], valid[na, S] (commits excluded)."""
        if self._succ_cache is not None and self._succ_cache[0] == self.ctx_ver:
            return self._succ_cache[1], self._succ_cache[2]
        nst, na = ctx.nst, ctx.na
        z = np.zeros((nst, D_MAX), dtype=np.int64)
        _, nv, _, _, valid, _, _ = PL.successors(ctx, z, np.arange(nst), np.zeros((nst, 1, D_MAX), dtype=np.int64),
                                                 bool(self.cfg.use_override))
        nxt, val = nv.reshape(nst, na).T.copy(), valid.reshape(nst, na).T.copy()
        self._succ_cache = (self.ctx_ver, nxt, val)
        return nxt, val

    def _value_action(self, p, s: int, ctx: PL.Ctx, pos: np.ndarray, v: int, mov: np.ndarray) -> int:
        kin = self.kin
        B = int(p.budget) if p.budget > 0 else B_DEFAULT
        na = ctx.na
        cm = np.flatnonzero(ctx.commit)
        c_chem = self._chem_entry(s)
        if c_chem >= 0:
            return self._chem_action(p, s, c_chem, B)
        live = self._learn_live(s)
        if self._rank_scope(s):
            incomplete = not kin.identified(s)
        else:
            incomplete = not kin.complete(ctx.known, ctx.act_c, na, ctx.nst)
        if v < 0 or self._unranked(s, v):
            if B >= 2:
                a = self._link_action(p, s, ctx, pos) if self._rank_scope(s) else self._probe_action(p, s, ctx, pos, v)
                if a >= 0:
                    self.stats[ST_PROBES] += 1
                    self.ep[EP_PROBES] += 1
                    return a
            if B >= 2 or cm.size == 0:
                return self._random_known(ctx, v)
            return int(cm[0])
        if live and self.cfg.curiosity and incomplete and B >= 2:
            a = self._probe_action(p, s, ctx, pos, v)
            if a >= 0:
                self.stats[ST_PROBES] += 1
                self.ep[EP_PROBES] += 1
                return a
            a = self._explore_kin(ctx, pos, v, mov)
            if a >= 0:
                return a
        nxt, valid = self._succ_all(ctx)
        phi, ok, raw, hashes = self._state_feats(s, ctx.nst)
        commit, step = self._commit_matrix(s, phi, ok, raw, hashes, na)
        V, Q = VL.dp_plan(nxt, valid, np.full((na, ctx.nst), step), commit, B)
        self.stats[ST_DP] += 1
        self.stats[ST_INFER] += 1
        q = Q[:, v] + 1e-9 * ctx.commit
        return int(np.argmax(q))

    # ------------------------------------------------------------------ episodic chemistry belief (cube scopes)
    def _chem_entry(self, s: int) -> int:
        kin = self.kin
        if int(kin.s_dv[s]) == 0 or not int(kin.s_trial[s]) or int(kin.s_ident[s]) or kin.aligned(s):
            return -1
        nu, nc = kin.unary(s).size, kin.commits(s).size
        for c in range(int(kin.c_n[0])):
            if kin.kind(c) != K_CV or int(kin.c_meta[c, 5]) != int(kin.s_dv[s]):
                continue
            ncol = int(kin.c_meta[c, 0])
            cm = kin.c_commit[c, :ncol]
            if int((cm == 0).sum()) == nu and int((cm > 0).sum()) == nc:
                return c
        return -1

    def _chem_init(self, s: int) -> None:
        kin = self.kin
        c = self._chem_entry(s)
        na = int(kin.s_meta[s, 0])
        ok, nul = CH.fresh(kin.c_axis[c], int(kin.c_meta[c, 0]), kin.s_ar[s], na)
        self.chem_ok[...] = ok
        self.chem_null[...] = nul
        self.chem_c = c
        self.chem_ver += 1

    def chem_belief(self) -> tuple[np.ndarray, np.ndarray]:
        return self.chem_ok.copy(), self.chem_null.copy()

    def _chem_update(self, s: int, a: int, z: np.ndarray, z2: np.ndarray) -> None:
        kin = self.kin
        c = self.chem_c
        if c < 0 or kin.s_ar[s, a] != 1:
            return
        dv = int(kin.s_dv[s])
        if CH.update(self.chem_ok, self.chem_null, a, z, z2, dv):
            cap, _ = CH.capacity(kin.c_axis[c], int(kin.c_meta[c, 0]))
            CH.propagate(self.chem_ok, self.chem_null, cap, int(kin.s_meta[s, 0]))
            self.chem_ver += 1

    def chem_model(self, s: int, c: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(corners Z[nst, C], nxt[na, nst], valid[na, nst]) under the actions the belief pins."""
        kin = self.kin
        dv = int(kin.s_dv[s])
        na = int(kin.s_meta[s, 0])
        nst = int(kin.c_meta[c, 1])
        Z = kin.c_cv[c, :nst]
        nxt = np.tile(np.arange(nst), (na, 1))
        valid = np.zeros((na, nst), dtype=bool)
        for a in kin.unary(s).tolist():
            kn, j, si = CH.known_effect(self.chem_ok, self.chem_null, a)
            if kn == 0:
                continue
            for k in range(nst):
                nxt[a, k] = CH.corner_index(kin.c_cv[c], nst, CH.apply(Z[k], j, si), dv)
                valid[a, k] = nxt[a, k] >= 0
        return Z, nxt, valid

    def _chem_action(self, p, s: int, c: int, B: int) -> int:
        kin = self.kin
        dv = int(kin.s_dv[s])
        na = int(kin.s_meta[s, 0])
        nst = int(kin.c_meta[c, 1])
        z = p.cv[p.f]
        zi = CH.corner_index(kin.c_cv[c], nst, z, dv)
        Z, nxt, valid = self.chem_model(s, c)
        phi = VL.feats(np.zeros(nst), Z)
        commit, step = self._commit_matrix(s, phi, np.ones(nst, dtype=bool), np.full(nst, -1, dtype=np.int64),
                                           np.zeros(nst, dtype=np.int64), na)
        V, Q = VL.dp_plan(nxt, valid, np.full((na, nst), step), commit, B)
        self.stats[ST_DP] += 1
        un = kin.unary(s)
        if zi < 0:
            return int(un[0]) if un.size else 0
        q = Q[:, zi] + 1e-9 * (kin.s_ar[s, :na] == 2)
        best_known = float(V[B, zi])
        ham = (np.abs(Z[:, :dv] - z[None, :dv]) > 1e-6).sum(axis=1)
        reach = ham <= B - 1
        cbest = commit.max(axis=0)
        ideal = float((cbest + step * ham)[reach].max()) if reach.any() else best_known
        if best_known >= ideal - 1e-9 or B <= 1:
            return int(np.argmax(q))
        score = np.array([CH.expected_elimination(self.chem_ok, self.chem_null, a, z, dv) for a in un.tolist()])
        if score.size == 0 or float(score.max()) <= 0.0:
            return int(np.argmax(q))
        self.stats[ST_CHEM_EXPLORE] += 1
        self.ep[EP_EXPLORE] += 1
        return int(un[int(np.argmax(score))])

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
        # acting on uncertainty is allowed with frozen weights (an unknown transition may reach the goal);
        # only learning from the outcome is gated by _learn_live
        if not self.cfg.curiosity or not self.cfg.learn_transitions:
            return -1
        if self.kin.complete(ctx.known, ctx.act_c, ctx.na, ctx.nst) and v >= 0:
            return -1
        if not self._locus_empty(p, pos):
            return -1
        na = ctx.na
        un = self.kin.s_ar[s, :na] == 1  # commit actions end the episode / trial: never probed
        rs = self.kin.state_slot(s, p.focal_hash, create=False)
        safe = np.array([self._outcome_clean(s, p, pos, a, rs) for a in range(na)], dtype=bool) & un
        fresh = self._fresh(pos, p.d, rs, na) & safe
        tried = self.kin.emp_n[s, :na].sum(axis=1) > 0
        untried = np.flatnonzero(~tried & fresh)
        if untried.size:
            return self._attempt(untried[0], pos, p.d, rs)
        if v < 0:
            f = np.flatnonzero(self._fresh(pos, p.d, rs, na) & un)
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
        """Attempt keys of (pose, state, action); a state without a slot (frozen, unvisited) uses its own hash."""
        pk = pack_pos(pos[None, :], d)[0]
        st = rs if rs >= 0 else int(self._focal_hash)
        return PL.attempt_key(np.full(acts.size, pk), np.full(acts.size, st), acts)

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
        if self.cfg.curiosity and self.cfg.learn_transitions and incomplete:
            a = self._explore_kin(ctx, pos, v, mov)
            if a >= 0:
                return a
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

    def _explore_kin(self, ctx: PL.Ctx, pos: np.ndarray, v: int, mov: np.ndarray) -> int:
        """Kinematic exploration: a fresh unknown unary action here, else a path to a pose with untried unknown
        actions (free pose first), else a random fresh action. -1 when nothing is left to explore."""
        self.stats[ST_EXPLORE] += 1
        self.ep[EP_EXPLORE] += 1
        rs = self.kin.state_slot(self.scope, self._focal_hash, create=False)
        uo, up = bool(self.cfg.use_override), bool(self.cfg.sweep and self.cfg.portal_term)
        un = ~ctx.commit if ctx.commit.size else np.ones(ctx.na, dtype=bool)
        unk = ~ctx.known[:, max(v, 0)] if v >= 0 else np.ones(ctx.na, dtype=bool)
        fresh = unk & un & self._fresh(pos, ctx.d, rs, ctx.na)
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
        return -1

    def _count_plan(self, exp: int) -> None:
        self.stats[ST_PLANS] += 1
        self.stats[ST_INFER] += 1
        self.stats[ST_EXPANSIONS] += exp
        self.stats[ST_MAX_EXP] = max(int(self.stats[ST_MAX_EXP]), exp)
        self.ep[EP_PLANS] += 1

    def _random_known(self, ctx: PL.Ctx, v: int) -> int:
        self.stats[ST_RANDOM] += 1
        self.ep[EP_FALLBACK] += 1
        un = ~ctx.commit if ctx.commit.size else np.ones(ctx.na, dtype=bool)
        if v >= 0:
            kn = np.flatnonzero(ctx.known[:, v] & un)
            if kn.size:
                return int(kn[self.rng.integers(kn.size)])
        cand = np.flatnonzero(un)
        return int(cand[self.rng.integers(cand.size)]) if cand.size else self.rng.integers(ctx.na)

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
        unknown = ~ctx.known[:, v] & (~ctx.commit if ctx.commit.size else True)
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
        kin = self.kin
        p2 = self._perceive(IO.encode(obs))
        d = p.d
        live = self._learn_live(s)
        commit = int(kin.s_ar[s, a]) == 2
        self._last_a, self._last_moved = a, bool(p2.focal_hash != p.focal_hash)
        rs1 = kin.state_slot(s, p.focal_hash, create=False)
        self._learn_reward(s, p, v, a, rs1, float(p2.reward), commit, live)
        if commit or p2.trial_reset:
            # a commit ends the episode / trial; the next observation is not a transition of this state
            if live and rs1 >= 0:
                kin.record_step(s, rs1, float(p2.reward), -1, int(self.ep[EP_STEPS] == 1 or self._trial_start))
            self.ep[EP_COMMITS] += int(commit)
            self.plan_a = np.zeros(0, dtype=np.int64)
            self._trial_start = True
            self.step_latencies_ms.append((self._t_select + time.perf_counter() - t0) * 1000.0)
            return
        rs2 = kin.state_slot(s, p2.focal_hash, create=live, cv=p2.cv[p2.f])
        if live and rs1 >= 0:
            kin.record_step(s, rs1, float(p2.reward), rs2, int(self._trial_start))
        self._trial_start = False
        if self.chem_c >= 0:
            self._chem_update(s, a, p.cv[p.f], p2.cv[p2.f])
        rpos = p2.pos[p2.f].copy()
        dl = rpos - pos
        rank = self._rank_scope(s)
        # 1. clean kinematic observation (free space, identity only with an empty neighbourhood)
        if v < 0 or not bool(ctx.known[a, v]):
            self._attempt(a, pos, d, rs1)
        if (live and self.cfg.use_align and rs1 >= 0 and rs2 == rs1 and not dl.any() and kin.aligned(s) and not rank
                and self._locus_empty(p, pos) and not self._clean(p, pos, dl, rs1, rs2)):
            self._weak_identity(s, p, pos, a, rs1)
        contra = False
        if live and rs1 >= 0 and rs2 >= 0 and self._clean(p, pos, dl, rs1, rs2):
            if kin.observe(s, a, rs1, rs2, dl, bool(self.cfg.use_align)):
                self.plan_a = np.zeros(0, dtype=np.int64)
            contra = kin.last_contra
            self._maybe_snapshot(s)
        v2 = kin.canon_state(s, rs2)
        # 2. predictions for the chosen action (prior: no overrides; effective: with overrides), one cached call
        if v >= 0:
            prior, eff = self._pred_pair(ctx, pos, v, mov)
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
            self._mark_seen(s, p, pos, pdl)
            self._contact(s, p, p2, pos, pdl, rpos)
        # 4. overrides from prior contradictions (rank scopes: only observations no rank row explains)
        if rank:
            surprise = contra
        else:
            surprise = pknown and pvalid and (not np.array_equal(pp, rpos) or pv_ != v2) or (pknown and bool(p2.failed))
        if surprise:
            self.stats[ST_SURPRISE] += 1
            self.ep[EP_SURPRISE] += 1
            if rank:
                c = int(kin.rk_A[s, 0, a])
            if self.cfg.use_override:
                self._record_override(s, ctx, p, p2, pos, v, c, pdl, rpos, v2)
            elif self.cfg.destructive and not self.weights_frozen and v2 >= 0 and v >= 0:
                ca = kin.overwrite_canon(s, a, v, v2, rpos - pos)
                if ca >= 0:
                    self.stats[ST_DESTRUCT] += 1
                    e = int(kin.s_canon[s])
                    if int(self.core.rc_meta[e, 0]) > 0:
                        vv, ww = (v, v2) if not rank else self._canon_states_of_ranks(s, v, v2)
                        if vv >= 0 and ww >= 0:
                            self.stats[ST_OPT] += self.core.overwrite_roleC(e, ca, vv, ww, s, self.rng)
        self.step_latencies_ms.append((self._t_select + time.perf_counter() - t0) * 1000.0)

    def _canon_states_of_ranks(self, s: int, r1: int, r2: int) -> tuple[int, int]:
        c = int(self.kin.s_canon[s])
        ns = int(self.kin.c_meta[c, 1])
        inv = np.full(MP, -1, dtype=np.int64)
        inv[self.kin.c_rank[c, :ns]] = np.arange(ns)
        return int(inv[r1]) if 0 <= r1 < MP else -1, int(inv[r2]) if 0 <= r2 < MP else -1

    def _pred_pair(self, ctx: PL.Ctx, pos: np.ndarray, v: int, mov: np.ndarray) -> tuple:
        """Prior and effective one-node successor predictions, computed once per (node, model)."""
        key = (int(PL.node_key(pos[None, :], np.array([v]), mov[None, : ctx.nm], ctx.d)[0]), self.ctx_ver)
        if self._succ1 is not None and self._succ1[0] == key:
            return self._succ1[1], self._succ1[2]
        prior = PL.successors(ctx, pos[None, :], np.array([v]), mov[None, :, :], False)
        eff = PL.successors(ctx, pos[None, :], np.array([v]), mov[None, :, :], True) if self.cfg.use_override else prior
        self._succ1 = (key, prior, eff)
        return prior, eff

    def _feat_of(self, s: int, v: int, z: np.ndarray) -> tuple[np.ndarray, bool]:
        kin = self.kin
        if int(kin.s_dv[s]) > 0:
            return VL.feats(np.zeros(1), z[None, :])[0], True
        rk, ms = kin.state_rank(s)
        if ms > 0 and 0 <= v < MP and rk[v] >= 0:
            return VL.feats(np.array([rk[v] / max(ms - 1, 1)]), np.zeros((1, C_MAX)))[0], True
        return np.zeros(VL.NF), False

    def _learn_reward(self, s: int, p, v: int, a: int, rs1: int, r: float, commit: bool, live: bool) -> None:
        """Reward bookkeeping: scope buffers; for commits under a canonical reward snapshot, commit-column feedback,
        provisional refits of the source scope, and contradictions routed to VALUE overrides (or, in the
        destructive control, into the shared canonical fit)."""
        kin = self.kin
        if live and rs1 >= 0:
            kin.record_reward(s, rs1, a, r)
        if not commit:
            return
        c = self._value_entry(s)
        if c < 0 or int(kin.c_wset[c]) == 0:
            return
        if int(kin.s_ident[s]) and int(kin.c_wset[c]) == 1:
            if live:
                kin.snapshot_rewards(s, final=kin.design_identifiable(s))
            return
        phi, ok = self._feat_of(s, v, p.cv[p.f])
        if not ok:
            return
        cols = self._commit_cols(s, a)
        if cols.size == 0:
            return
        preds = kin.c_w[c, cols] @ phi
        if cols.size > 1 and live:
            kin.commit_feedback(s, a, cols, preds, r)
            cols = self._commit_cols(s, a)
            preds = kin.c_w[c, cols] @ phi
        if cols.size != 1:
            return
        surprise = abs(r - float(preds[0])) > 1.0
        op = int(cols[0])
        if self.cfg.use_override:
            tab = self.ovr_ep if (self.weights_frozen or s == EPH) else self.ovr
            if surprise or tab.find(tab.kfor(s, OV.R_VALUE, p.focal_hash, op)) >= 0:
                tab.record_value(s, p.focal_hash, op, r, surprise)
                self.stats[ST_VALUE_OVR] += int(surprise)
        elif surprise and self.cfg.destructive and not self.weights_frozen:
            kin.destructive_refit(c, op, phi, r)
            self.stats[ST_DESTRUCT] += 1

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

    def _mark_seen(self, s: int, p, pos: np.ndarray, pdl: np.ndarray) -> None:
        """The focal tried to enter the entity at pos + pdl in context b = beyond_empty (seen per (prototype, b))."""
        t = pos + pdl
        hit = np.flatnonzero((p.pkey == pack_pos(t[None, :], p.d)[0]) & (np.arange(p.n) != p.f))
        if hit.size == 0:
            return
        k = int(self.ent_proto[int(hit[0])])
        bk = pack_pos((t + pdl)[None, :], p.d)[0]
        b = int(not np.any((p.pkey == bk) & (np.arange(p.n) != p.f)))
        if k > 0 and not self.ep_seen[k, b]:
            self.ep_seen[k, b] = True
            self.ep_eff_ver += 1
            if not (self.weights_frozen or s == EPH):
                self.kin.p_seen[s, k, b] = 1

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
        if d == 0:
            # coordinate-free scope: the exception is keyed by the focal state hash and the canonical operator
            if c >= 0:
                changed |= tab.record(s, OV.R_STATE, int(p.focal_hash), c, OV.M_DISC, int(p2.focal_hash), 0, True)
            if changed:
                self.stats[ST_OVR_W] += 1
                self.plan_a = np.zeros(0, dtype=np.int64)
            return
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
                bk = pack_pos((t + pdl)[None, :], d)[0]
                bb = int(not np.any((p.pkey == bk) & (np.arange(p.n) != p.f)))
                if not dlr.any() and not ctx.novel[k, bb]:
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
