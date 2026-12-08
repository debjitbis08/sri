"""K.5 controller over the K.4 numerical grounding and successor model."""

import numpy as np

from src.phase_k4_core import persist, planner as PL

from . import evidence as E, planning as P

VERSION = 501
ACTIVE, COSINE, OFF = range(3)
STAT_POSES, STAT_EDGES, STAT_OPTIONS, STAT_TRUNCATED, STAT_READOUTS, STAT_FALLBACK = range(6)


class Agent:
    def __init__(self, substrate, width, mode=ACTIVE):
        self.base = substrate
        self.mode = mode
        self.model = E.Model(width)
        self.train = False
        self.stats = np.zeros(6, dtype=np.int64)
        self.begin_state()

    def begin_state(self):
        self.ep = E.Episode(self.model.width)
        self.raw = -1
        self.frame = None
        self.guard = 0
        self.before = None
        self.first_forced = np.full(3, -1, dtype=np.int64)
        self.acq_locus = np.empty(0, dtype=np.int64)
        self.trace = np.empty((0, 7), dtype=np.int64)
        self.safe = -1
        self.prefix_key = np.empty(0, dtype=np.int64)
        self.prefix_scene = np.empty(0, dtype=np.int64)
        self.prefix_poses = np.empty((0, PL.D_MAX + E.ATTR), dtype=np.int64)
        self.prefix_block = E.Episode(0)

    def begin(self):
        self.begin_state()
        self.base.begin_episode()

    def end(self):
        self.base.end_episode()

    def witnessed_effects(self, scope, na):
        out = np.zeros(na, dtype=np.int64)
        for i in self.base.cz.scope_contexts(scope):
            if self.base.cz.counts(i)[0]:
                a = int(self.base.cz.cx_meta[i, 1])
                if 0 <= a < na:
                    eff = int(self.base.cz.effect(i)[0])
                    out[a] = eff if out[a] in (0, eff) else -1
        return out

    def choose(self, fallback, features):
        ag = self.base
        s, nd, a, p = ag.pre
        self.before = p
        self.frame = features
        self.guard = int(nd[5][0])
        self.raw = int(fallback)
        if self.train:
            return self.raw
        ctx = ag.ctx
        active = ag._act_idx(p)
        valid = active >= 0
        fit = self.ep.read(p, features, self.model, self.mode != OFF, self.guard)
        fit_active = np.where(valid, fit[np.maximum(active, 0)], -2.)
        held = int(nd[2][0])
        barrier = np.zeros(ctx.ne, dtype=bool)
        if held >= 0 and ctx.ne:
            cut = ag.reach.cut_barriers(ctx, nd[0][0], nd[3][0], nd[4][0], ctx.ctx_id)
            barrier |= (ctx.ix_type[:, nd[3][0, :ctx.ne]] == PL.EF_SET).any(axis=0)
            if cut is not None:
                barrier |= cut[:ctx.ne]
            self.ep.blockers = np.union1d(self.ep.blockers, p.ids[active[barrier & valid]])
            barrier |= np.isin(p.ids[np.maximum(active, 0)], self.ep.blockers)
        scope_effect = self.witnessed_effects(s, ctx.na)
        tried = self.ep.tried_actions(p, self.guard) | self.prefix_block.tried_actions(p, self.guard)
        options, poses, edges, truncated = P.reachable_options(
            ctx, ag._ctx_opt(ctx), nd, int(p.budget), scope_effect, barrier, tried, self.acq_locus)
        if p.goal_ent >= 0 and active.size and options.size:
            t = options[:, P.TARGET]
            goal = (t >= 0) & (active[np.maximum(t, 0)] == p.goal_ent)
            options = options[~goal]
        if options.size:
            selected = options[:, P.FIRST]
            options = options[~tried[selected]]
        exhausted = (held >= 0 and not truncated and barrier.any() and ag.kin.identified(s)
                     and self.ep.trials.size > 0 and np.any(self.ep.outcomes[:, 0] == E.held_id(p)))
        first = P.choose(options, p.ids[np.maximum(active, 0)], fit_active, held, a, exhausted)
        selected = int(first[P.FIRST])
        rejected = held >= 0 and fit_active[held] < -1
        if first[P.MODE] < 0:
            self.stats[STAT_FALLBACK] += 1
            if rejected:
                selected = self.release_calibration(ctx, nd, scope_effect, tried, a)
            elif tried[selected]:
                fresh = np.flatnonzero(~tried & ~ag._fb(ctx) & ~ctx.commit)
                if fresh.size:
                    selected = int(ag._max_entropy_probe(s, fresh, int(nd[1][0])))
        self.stats[:4] += np.array([poses, edges, options.shape[0], truncated], dtype=np.int64)
        ag.pre = (s, nd, selected, p)
        target = int(first[P.TARGET])
        eid = int(p.ids[active[target]]) if target >= 0 and active[target] >= 0 else -1
        self.start_prefix(p, int(first[P.MODE]), eid, int(first[P.COST]))
        self.raw = int(p.raw_acts[selected])
        self.trace = np.vstack((self.trace, [self.raw, first[P.MODE], first[P.TARGET],
                                             int(options.shape[0]), int(rejected), -1, -1]))
        return self.raw

    def scene(self, p):
        rows = np.flatnonzero(np.arange(p.n) != p.f)
        entities = np.column_stack((p.ids[rows], p.haspos[rows], p.pos[rows], E.intrinsic(p)[rows]))
        return np.concatenate(([p.n, p.E.shape[0]], entities.ravel(), p.E.ravel()))

    def pose(self, p):
        return np.concatenate((p.pos[p.f], E.intrinsic(p)[p.f]))

    def start_prefix(self, p, mode, entity, cost):
        key = np.array([mode, entity, self.guard], dtype=np.int64)
        scene = self.scene(p)
        if cost < 2 or mode < 0:
            self.prefix_key = np.empty(0, dtype=np.int64)
            return
        if not np.array_equal(key, self.prefix_key) or not np.array_equal(scene, self.prefix_scene):
            self.prefix_key = key
            self.prefix_scene = scene
            self.prefix_poses = self.pose(p)[None, :]

    def verify_prefix(self, pre, post):
        if not self.prefix_key.size or not np.array_equal(self.prefix_scene, self.scene(post)):
            self.prefix_key = np.empty(0, dtype=np.int64)
            return
        successor = self.pose(post)
        if np.array_equal(self.pose(pre), successor):
            self.prefix_key = np.empty(0, dtype=np.int64)
            return
        if np.any(np.all(self.prefix_poses == successor, axis=1)):
            self.prefix_block.record_null(self.raw, pre, self.guard)
            self.prefix_key = np.empty(0, dtype=np.int64)
            return
        self.prefix_poses = np.vstack((self.prefix_poses, successor))

    def release_calibration(self, ctx, nd, effects, tried, fallback):
        """Probe plausible release commands, preferring non-translating ones."""
        candidates = ~ctx.forbid & ~ctx.commit & ~tried & np.isin(effects, [0, PL.EF_DROP])
        if 0 <= nd[1][0] < ctx.nst:
            v = int(nd[1][0])
            cols = np.maximum(ctx.act_c, 0)
            mobile = ctx.known[:, v] & (ctx.act_c >= 0) & np.any(ctx.Dw[cols, v] != 0, axis=1)
            candidates &= ~mobile
        usable = np.flatnonzero(candidates)
        if usable.size:
            known = usable[ctx.ix_cand[usable] | (effects[usable] == PL.EF_DROP)]
            choices = known if known.size else usable
            return int(self.base._max_entropy_probe(self.base.scope, choices, int(nd[1][0])))
        if self.safe >= 0:
            rows = np.flatnonzero(self.before.raw_acts == self.safe)
            if rows.size:
                return int(rows[0])
        return fallback

    def force(self, raw):
        s, nd, _, p = self.base.pre
        index = int(np.flatnonzero(p.raw_acts == raw)[0])
        self.base.pre = (s, nd, index, p)
        self.prefix_key = np.empty(0, dtype=np.int64)
        self.raw = int(raw)
        self.probe_pre_fit = self.ep.read(p, self.frame, self.model, self.mode != OFF, self.guard)
        self.probe_pre_carry = self.ep.read(p, self.frame, self.model, False, self.guard, carry=True)
        if self.trace.shape[0]:
            self.trace[-1, 0] = raw

    def transition(self, post, load):
        s, nd, action, pre = self.base.pre
        ag = self.base
        scope = self.witnessed_effects(s, pre.raw_acts.size)
        effect = int(scope[action])
        partner = -1
        proven_locus = bool(pre.partner[action] >= 0 or ag.cz.loc_col[s, action] >= 0)
        if effect > 0 and proven_locus:
            partner = ag._partner_of(s, pre, action, int(nd[1][0]), nd[0][0])
        if effect == PL.EF_ACQUIRE and partner >= 0 and ag.ctx is not None:
            # A model's ambiguous occupancy cannot certify a failed contact.
            overlap = pre.haspos & np.all(pre.pos == pre.pos[partner], axis=1)
            overlap[pre.f] = False
            if np.count_nonzero(overlap) != 1:
                partner = -1
        if E.held_id(pre) < 0 and post.carry >= 0:
            row = E.row_of(pre, E.held_id(post))
            if row >= 0 and pre.haspos[row]:
                self.acq_locus = np.concatenate((pre.pos[pre.f], pre.pos[row]))
        self.verify_prefix(pre, post)
        self.ep.observe(pre, post, self.frame, load, self.raw, partner, max(0, effect), self.raw,
                        self.guard, self.train, self.model, not self.train and self.mode != COSINE)
        if self.ep.steps == 1:
            self.first_forced[:] = (effect, partner, self.ep.outcome)
        if self.trace.shape[0]:
            self.trace[-1, 5:] = (effect if partner >= 0 else -1, self.ep.outcome)
        if (effect == 0 and self.ep.outcome == E.UNRESOLVED and ag.ctx is not None
                and ag.ctx.nst > 0 and 0 <= nd[1][0] < ag.ctx.nst):
            v = int(nd[1][0])
            col = int(ag.ctx.act_c[action])
            if col >= 0 and ag.ctx.known[action, v] and not np.any(ag.ctx.Dw[col, v]) and ag.ctx.T[col, v] == v:
                self.safe = self.raw

    def export(self):
        historical = np.frombuffer(self.base.export_persistent_state(), dtype=np.uint8)
        config = np.array([VERSION, self.model.width, self.mode], dtype=np.int32)
        return persist.pack([config, self.model.index, self.model.values, historical])

    def restore(self, blob, mode):
        config, index, values, historical = persist.unpack(blob)
        if (config.shape != (3,) or config.dtype != np.int32 or config[0] != VERSION
                or config[1] != self.model.width or index.dtype != np.int32
                or index.shape != self.model.index.shape or values.dtype != np.float64
                or values.shape != self.model.values.shape or index[0, 0] != PL.EF_ACQUIRE
                or not 0 <= index[0, 2] <= index[0, 1] <= 4 or not np.all(np.isfinite(values))
                or historical.dtype != np.uint8 or historical.ndim != 1):
            raise ValueError("invalid K.5 checkpoint")
        if persist.pack([config, index, values, historical]) != blob:
            raise ValueError("invalid K.5 checkpoint length or encoding")
        raw = historical.tobytes()
        if persist.pack(persist.unpack(raw)) != raw:
            raise ValueError("invalid inherited checkpoint")
        self.base.import_persistent_state(raw)
        self.model.index[...] = index
        self.model.values[...] = values
        self.mode = int(mode)
        self.begin_state()
