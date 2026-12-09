"""K.5 controller over the K.4 numerical grounding and successor model."""

import numpy as np

from src.phase_k4_core import persist, planner as PL

from . import curiosity as C, evidence as E, planning as P
from . import plan_curiosity as PC
from . import outcome_curiosity as OC

VERSION = 501
ACTIVE, COSINE, OFF = range(3)
STAT_POSES, STAT_EDGES, STAT_OPTIONS, STAT_TRUNCATED, STAT_READOUTS, STAT_FALLBACK = range(6)


class Agent:
    def __init__(self, substrate, width, mode=ACTIVE, *, curiosity_steps=0,
                 curiosity_policy=C.FRONTIER):
        self.base = substrate
        self.mode = mode
        self.curiosity_steps = int(curiosity_steps)
        self.curiosity_policy = int(curiosity_policy)
        if self.curiosity_steps < 0 or self.curiosity_policy not in (C.LOCAL, C.FRONTIER, C.PLAN, C.OUTCOME):
            raise ValueError("invalid curiosity configuration")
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
        self.curiosity = None
        self.plan_curiosity = None
        self.cycle = np.empty(0, dtype=np.int64)

    def begin(self):
        self.begin_state()
        self.base.begin_episode()

    def end(self):
        if self.plan_curiosity is not None:
            self.plan_curiosity.finish(PC.TERMINAL, self.ep.steps)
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
        exhausted = (held >= 0 and not truncated and barrier.any()
                     and self.ep.trials.size > 0 and np.any(self.ep.outcomes[:, 0] == E.held_id(p)))
        if exhausted and p.carry >= 0 and not (options.size and np.any(options[:, P.MODE] == P.MUTATE)):
            self.ep.record(E.ROLE_REFUTED, E.held_id(p), -1, self.guard, E.intrinsic(p)[p.carry])
            fit_active[held] = -2.
        rejected = held >= 0 and fit_active[held] < -1
        if self.curiosity_steps and self.curiosity_policy in (C.PLAN, C.OUTCOME):
            options, selected = self.explore_plans(
                p, options, fit_active, active, held, a, exhausted, rejected, tried, scope_effect, barrier)
        elif self.curiosity_steps:
            options, selected = self.explore(
                p, options, fit_active, active, held, a, exhausted, rejected, tried, scope_effect)
        else:
            selected = -1
        first = P.choose(options, p.ids[np.maximum(active, 0)], fit_active, held, a, exhausted)
        exploring = selected >= 0
        if not exploring:
            selected = int(first[P.FIRST])
        if not exploring and first[P.MODE] < 0:
            self.stats[STAT_FALLBACK] += 1
            if rejected or exhausted:
                selected = self.release_calibration(ctx, nd, scope_effect, tried, a)
            elif tried[selected]:
                fresh = np.flatnonzero(~tried & ~ag._fb(ctx) & ~ctx.commit)
                if fresh.size:
                    selected = int(ag._max_entropy_probe(s, fresh, int(nd[1][0])))
        if self.plan_curiosity is not None:
            self.plan_curiosity.record_choice(self.ep, p, held, first, selected)
        self.stats[:4] += np.array([poses, edges, options.shape[0], truncated], dtype=np.int64)
        ag.pre = (s, nd, selected, p)
        target = int(first[P.TARGET])
        eid = int(p.ids[active[target]]) if target >= 0 and active[target] >= 0 else -1
        self.start_prefix(p, -1 if exploring else int(first[P.MODE]), eid, int(first[P.COST]))
        self.raw = int(p.raw_acts[selected])
        self.trace = np.vstack((self.trace, [self.raw, first[P.MODE], first[P.TARGET],
                                             int(options.shape[0]), int(rejected), -1, -1]))
        return self.raw

    def explore_plans(self, p, options, fit, active, held, fallback, exhausted, rejected, tried, effects, barrier):
        ag = self.base
        _, root, _, _ = ag.pre
        ctx = ag.ctx
        if self.plan_curiosity is None:
            planner = OC.OutcomePlans if self.curiosity_policy == C.OUTCOME else PC.Plans
            self.plan_curiosity = planner(int(p.budget), self.curiosity_steps)
        search = self.plan_curiosity
        step = self.ep.steps + 1
        if rejected:
            search.finish(PC.RELEASE, step)
            return options, -1
        applicable = ~ctx.forbid & ~ctx.commit
        bound = P.effects(ctx, effects)
        if held >= 0:
            acquisition = self.ep.context[self.ep.context[:, 1] == E.ACQUIRED, 2]
            applicable &= (bound != PL.EF_ACQUIRE) & ~np.isin(p.raw_acts, acquisition)
            if not exhausted:
                applicable &= bound != PL.EF_DROP
        allowed = applicable & ~ag._fb(ctx) & ~tried
        tried |= ~allowed
        options = options[allowed[options[:, P.FIRST]]]
        ids = p.ids[np.maximum(active, 0)]
        grounded = options[options[:, P.GROUND] > 0]
        task = P.choose(grounded, ids, fit, held, fallback, exhausted)
        selected = search.next_action(root, allowed, p, step)
        if task[P.MODE] >= 0 and (task[P.MODE] == P.GOAL or not self.cycle.size):
            search.finish(PC.GROUNDED, step, raw=int(p.raw_acts[task[P.FIRST]]))
            return grounded, -1
        if selected < 0 and search.left > 0:
            # Known relational vetoes also constrain the terminal probe row.
            probe_fit = fit.copy()
            if held < 0:
                for row in np.flatnonzero(active >= 0):
                    seen = self.ep.matches(p.ids[active[row]], E.intrinsic(p)[active[row]], self.guard)
                    if np.any(seen == E.REFUTED):
                        probe_fit[row] = -2.
            selected = search.propose(ag, p, root, allowed, applicable, bound, barrier, active, probe_fit,
                                      fallback, self.acq_locus, self.ep.steps, self.scene(p))
        return options, selected

    def explore(self, p, options, fit, active, held, fallback, exhausted, rejected, tried, effects):
        ag = self.base
        s, nd, _, _ = ag.pre
        ctx = ag.ctx
        if self.curiosity is None:
            self.curiosity = C.Curiosity(int(p.budget), self.curiosity_steps, p.raw_acts)
        c = self.curiosity
        c.arrive(C.snapshot(p, self.guard))
        c.step_kind = -1
        scene = self.scene(p)
        if self.cycle.size and c.evidence[1] == 0:
            c.stalled, c.scene = self.cycle, scene
        if c.stalled.size and (self.guard != c.stalled[2] or not np.array_equal(c.scene, scene)):
            c.stalled = np.empty(0, dtype=np.int64)
        ids = p.ids[np.maximum(active, 0)]
        allowed = ~ag._fb(ctx) & ~ctx.forbid & ~ctx.commit & ~tried & ~c.rejected[c.current]
        bound = P.effects(ctx, effects)
        percept_fit = np.full(p.n, 0.)
        percept_fit[active[active >= 0]] = fit[active >= 0]
        for action in np.flatnonzero(allowed & (bound == PL.EF_ACQUIRE)):
            row = ag._partner_of(s, p, int(action), int(nd[1][0]), nd[0][0])
            if row >= 0:
                allowed[action] = percept_fit[row] >= -1
        if held >= 0 and not rejected and not exhausted:
            # Even a provisional local release is reserved for the inherited
            # release policy. Its availability does not license a probe.
            release = options[(options[:, P.MODE] == P.RELEASE) & (options[:, P.COST] == 1)]
            allowed[release[:, P.ACTION]] = False
            allowed[bound == PL.EF_DROP] = False
        # The inherited no-option branch shares the exact-context exclusion.
        tried |= ~allowed
        options = options[allowed[options[:, P.FIRST]]]
        targets = options[:, P.TARGET]
        if c.stalled.size and options.size:
            entities = np.where(targets >= 0, ids[np.maximum(targets, 0)], -1)
            same = (options[:, P.MODE] == c.stalled[0]) & (entities == c.stalled[1])
            options = options[~same]
        grounded = options[options[:, P.GROUND] > 0]
        plan = P.choose(grounded, ids, fit, held, fallback, exhausted)
        release = rejected and plan[P.MODE] == P.RELEASE
        if c.active:
            reason = -1
            if plan[P.MODE] == P.GOAL:
                reason = C.GOAL_ROUTE
            elif plan[P.MODE] >= 0 and c.evidence[1] > 0:
                reason = C.EVIDENCE
            elif rejected:
                reason = C.RELEASE_PRIORITY
            elif c.left <= 0:
                reason = C.BUDGET
            if reason >= 0:
                c.event(self.ep.steps + 1, reason, plan)
                c.active = False
                c.clear_route()
                if reason in (C.GOAL_ROUTE, C.EVIDENCE):
                    return grounded, -1
        if c.left <= 0 or release:
            return options, -1
        # Release calibration stays on the inherited path while rejection holds.
        if rejected:
            return options, -1
        cycle = self.cycle.size > 0 and c.evidence[1] == 0
        if not c.active and (cycle or plan[P.MODE] < 0):
            c.active = True
            c.event(self.ep.steps + 1, C.CYCLE if cycle else C.NO_GROUND, plan)
        local = options[(options[:, P.COST] == 1) & (options[:, P.TARGET] >= 0)]
        local = local[(local[:, P.MODE] == P.RELEASE) | (fit[local[:, P.TARGET]] >= -1)]
        interactions = np.zeros(ctx.na, dtype=bool)
        interactions[local[:, P.ACTION]] = True
        c.interactions[c.current] = interactions & allowed
        if c.active:
            action = c.select(self.curiosity_policy, allowed, interactions, int(p.budget))
            if action >= 0:
                return options, action
        return grounded, -1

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
            if self.curiosity_steps:
                self.cycle = self.prefix_key.copy()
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
        if self.plan_curiosity is not None:
            self.plan_curiosity.finish(PC.OVERRIDE, self.ep.steps + 1, raw=raw)
        if self.curiosity is not None:
            c = self.curiosity
            c.step_kind = -1
            c.clear_route()
            if c.event_count and c.events[c.event_count - 1, 0] == self.ep.steps + 1:
                reason = c.events[c.event_count - 1, 1]
                if reason in (C.NO_GROUND, C.CYCLE):
                    c.event_count -= 1
                    c.active = False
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
        self.cycle = np.empty(0, dtype=np.int64)
        self.verify_prefix(pre, post)
        prior_context = self.ep.context
        self.ep.observe(pre, post, self.frame, load, self.raw, partner, max(0, effect), self.raw,
                        self.guard, self.train, self.model, not self.train and self.mode != COSINE)
        if self.ep.steps == 1:
            self.first_forced[:] = (effect, partner, self.ep.outcome)
        if self.trace.shape[0]:
            self.trace[-1, 5:] = (effect if partner >= 0 else -1, self.ep.outcome)
        if self.plan_curiosity is not None:
            prefix_scene = self.plan_curiosity.scene
            same_scene = (E.held_id(pre) == E.held_id(post)
                          and np.array_equal(prefix_scene, self.scene(post)))
            self.plan_curiosity.observe(ag.ctx, nd, action, pre, post, self.ep.outcome,
                                        self.ep.steps, same_scene,
                                        int(pre.ids[partner]) if partner >= 0 else -1)
        if self.curiosity is not None:
            scene_changed = (E.held_id(pre) != E.held_id(post)
                             or not np.array_equal(self.scene(pre), self.scene(post)))
            progress = scene_changed or post.reward > 0 or post.solved
            new_context = not np.array_equal(prior_context, self.ep.context)
            motion = not progress and not np.array_equal(self.pose(pre), self.pose(post))
            rejected = self.ep.outcome in (E.REFUTED, E.LOAD_OUTLIER)
            self.curiosity.record(action, motion, rejected)
            self.curiosity.evidence[:] = (self.ep.steps, int(progress) | (int(new_context) << 1),
                                          self.raw, self.ep.outcome)
            raw_state = ag.kin.state_slot(s, pre.focal_hash, create=False)
            self.curiosity_before = np.array(
                [s, action, raw_state, ag.kin.obs_n[s], effect, ag.cz.loc_col[s, action]],
                dtype=np.int64)
        if (effect == 0 and self.ep.outcome == E.UNRESOLVED and ag.ctx is not None
                and ag.ctx.nst > 0 and 0 <= nd[1][0] < ag.ctx.nst):
            v = int(nd[1][0])
            col = int(ag.ctx.act_c[action])
            if col >= 0 and ag.ctx.known[action, v] and not np.any(ag.ctx.Dw[col, v]) and ag.ctx.T[col, v] == v:
                self.safe = self.raw

    def after_observe(self):
        if self.curiosity is None:
            return
        s, action, state, count, effect, locus = self.curiosity_before
        ag = self.base
        new_effect = self.witnessed_effects(s, ag.ctx.na)[action]
        grounded = ((new_effect > 0 and new_effect != effect)
                    or (locus < 0 <= ag.cz.loc_col[s, action]))
        unary = state >= 0 and ag.kin.obs_n[s] > count
        self.curiosity.evidence[1] |= (int(grounded) << 2) | (int(unary) << 3)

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
