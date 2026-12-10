import numpy as np

from src.phase_k4_core import planner as PL
from src.phase_k5_core import agent as prior, curiosity as C, evidence as E, planning as P
from src.phase_k5_core.agent import ACTIVE, OFF

from . import evidence, outcome_curiosity as OC
from .counter import Counter, EVENTS, EVT_INC, EVT_NULL, TAU_STOP, advance, stop
from .grounding import box_audit, box_signature
from .persist import pack, unpack


class Agent(prior.Agent):
    def __init__(self, substrate, width, mode=ACTIVE, *, seed=821, curiosity_steps=32):
        self.counter = Counter(seed)
        self.delivery = np.full(2, -1, dtype=np.int64)
        self.recipient = np.full(E.ATTR, -1, dtype=np.int64)
        self.event_index = -1
        self.consistent = np.ones(4, dtype=bool)
        self.front_actions = np.empty(0, dtype=np.int64)
        super().__init__(substrate, width, mode, curiosity_steps=curiosity_steps, curiosity_policy=C.OUTCOME)

    def begin_state(self):
        super().begin_state()
        self.ep = evidence.Episode(self.model.width)
        self.counter.begin_episode()
        self.signature = np.zeros(4, dtype=bool)
        self.hypothesis_state = np.zeros(4, dtype=np.float64)
        self.feedback_query = False
        self.curiosity_extensions = np.zeros(2, dtype=np.int64)

    def explore_plans(self, p, options, fit, active, held, fallback, exhausted, rejected, tried, effects, barrier):
        if self.plan_curiosity is None:
            self.plan_curiosity = OC.OutcomePlans(int(p.budget), self.curiosity_steps)
        options, selected = super().explore_plans(p, options, fit, active, held, fallback, exhausted,
                                                   rejected, tried, effects, barrier)
        search = self.plan_curiosity
        limit = min(int(p.budget) // 2, 80)
        if rejected or selected >= 0 or np.any(options[:, P.GROUND] > 0) or search.left >= limit:
            return options, selected
        grant = limit - search.left
        # The inherited tables store full proposed prefixes, including ones
        # longer than the initial per-episode allowance.
        extra = max(0, limit - search.paths.shape[1])
        if extra:
            padding = ((0, 0), (0, extra), (0, 0))
            search.paths = np.pad(search.paths, padding, constant_values=-1)
            search.comparison_prefix = np.pad(search.comparison_prefix, padding, constant_values=-1)
        search.allowance += grant
        search.left = limit
        self.curiosity_extensions += (1, grant)
        return super().explore_plans(p, options, fit, active, held, fallback, exhausted,
                                     rejected, tried, effects, barrier)

    def front_col(self, ctx):
        raw = self.base.pre[3].raw_acts
        for action in self.front_actions:
            hits = np.flatnonzero(raw == action)
            if hits.size and ctx.act_c[hits[0]] >= 0:
                return int(ctx.act_c[hits[0]])
        return -1

    def facing(self, p, root, ctx, action):
        col = self.front_col(ctx)
        heading = root[1][0]
        if col >= 0 and 0 <= heading < ctx.nst and ctx.known_col[col, heading]:
            delta = ctx.Dw[col, heading]
            if delta.any():
                hit = np.flatnonzero(p.haspos & np.all(p.pos == p.pos[p.f] + delta, axis=1))
                return int(hit[0]) if hit.size == 1 else -1
        return self.base._partner_of(self.base.scope, p, action, int(heading), root[0][0])

    def recipient_row(self, p):
        if self.delivery[0] < 0:
            return -1
        rows = np.flatnonzero(p.haspos & np.all(E.intrinsic(p) == self.recipient, axis=1))
        return int(rows[0]) if rows.size == 1 else -1

    def contact_contrast(self):
        if not self.feedback_query or np.count_nonzero(self.consistent) < 2 or self.delivery[0] < 0:
            return False
        action, recipient = self.delivery
        null_contact = box_signature(-1, -1, recipient, action, self.delivery, False, False)
        params = self.counter.counter_params
        values = self.hypothesis_state[self.consistent]
        events = EVENTS[np.where(null_contact[self.consistent], EVT_INC, EVT_NULL)]
        successor = advance(params, values, events)
        spread = np.ptp(values * params[4])
        # Use an empty contact only if it separates two currently aliased
        # predictions by more than the joint stopping tolerance.
        return bool(spread <= 2 * TAU_STOP and np.ptp(successor * params[4]) > 2 * TAU_STOP)

    def contact_options(self, p, options, active, held, tried, effects, barrier, contrast):
        ag = self.base
        ctx = ag.ctx
        if self.delivery[0] < 0:
            # Unbound contact tests may ask about any positioned active
            # neighbour while carrying. A test is not blocker evidence.
            candidates = (active >= 0) & (np.arange(ctx.ne) != held)
            return options, barrier | (candidates & (p.haspos[np.maximum(active, 0)] > 0)), effects
        recipient = self.recipient_row(p)
        targets = (active >= 0) & (active == recipient)
        actions = np.flatnonzero(p.raw_acts == self.delivery[0])
        if not targets.any() or not actions.size:
            return options, barrier, effects
        a = int(actions[0])
        _, root, _, _ = ag.pre
        bound = effects.copy()
        bound[a] = 0 if contrast else PL.EF_SET
        admitted = np.zeros(ctx.na, dtype=bool)
        admitted[a] = True
        witnessed = self.witnessed_options(root, bound, targets, tried, admitted, contrast)
        if contrast:
            return (witnessed if witnessed.size else options), barrier, bound
        unrelated = (options[:, P.MODE] != P.MUTATE) | (options[:, P.ACTION] != a)
        return np.vstack((witnessed, options[unrelated])), barrier | targets, bound

    def witnessed_options(self, root, effects, targets, tried, admitted, probe=False):
        ag = self.base
        ctx = ag.ctx
        p = ag.pre[3]
        col = self.front_col(ctx)
        empty = np.empty((0, P.COLUMNS), dtype=np.int64)
        if col < 0 or not admitted.any():
            return empty
        contact = ag._ctx_opt(ctx)
        contact.locc = ctx.locc.copy()
        contact.locc[admitted] = col
        contact.forbid = ctx.forbid | ~admitted
        if probe:
            contact.ix_cand = ctx.ix_cand | admitted
        elif np.any(effects[admitted] == PL.EF_SET):
            # A witnessed consumption can change possession without changing
            # recipient state. Its rejection evidence comes from the actual
            # transition and exact-context action trials.
            contact.ix_tried = np.empty(0, dtype=np.int64)
        else:
            # K.4 tracks successful trials to stop re-probing them.
            # A witnessed task effect can be executed again. Keep the
            # failure entries and the independent hazard and pose vetoes.
            successful = (ag.ix_fail_t < 0) & np.isin(ag.ix_tri[:, 0], np.flatnonzero(admitted))
            done = PL.tried_key(ag.ix_tried[successful], ag.ix_lay[successful])
            failed = ag._retry_mask() & (ag.ix_fail_t >= 0)
            failures = PL.tried_key(ag.ix_tried[failed], ag.ix_lay[failed])
            contact.ix_tried = ctx.ix_tried[~np.isin(ctx.ix_tried, np.setdiff1d(done, failures))]
        excluded = tried | ag._fb(ctx) | ctx.forbid | ctx.commit
        poses, head, first, depth, edges, truncated = P.motion_wave(ctx, root, int(p.budget), excluded)
        witnessed = P.provisional_options(contact, root, effects, targets, excluded, self.acq_locus,
                                          poses, head, first, depth, empty)
        witnessed[:, P.GROUND] = 1
        self.stats[:4] += (poses.shape[0], edges, len(witnessed), truncated)
        return witnessed

    def choose(self, fallback, features):
        ag = self.base
        s, nd, a, p = ag.pre
        self.before = p
        self.frame = features
        self.guard = int(nd[5][0])
        self.raw = int(fallback)
        if self.train:
            faced = self.facing(p, nd, ag.ctx, a)
            self.ep.faced = int(p.ids[faced]) if faced >= 0 else -1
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
        if p.prompt.size:
            recipient = self.recipient_row(p)
            if recipient >= 0:
                self.ep.blockers = np.union1d(self.ep.blockers, p.ids[recipient])
                barrier |= valid & (active == recipient)
        scope_effect = self.witnessed_effects(s, ctx.na)
        tried = self.ep.tried_actions(p, self.guard) | self.prefix_block.tried_actions(p, self.guard)
        options, poses, edges, truncated = P.reachable_options(
            ctx, ag._ctx_opt(ctx), nd, int(p.budget), scope_effect, barrier, tried, self.acq_locus)
        # Witnessed options enter the same root table as inherited options,
        # so exhaustion sees all currently admissible interactions.
        probe_barrier = barrier
        contrast = p.prompt.size and held < 0 and self.contact_contrast()
        if p.prompt.size and ((held >= 0 and fit_active[held] >= -1) or contrast):
            options, probe_barrier, scope_effect = self.contact_options(
                p, options, active, held, tried, scope_effect, barrier, contrast)
        if p.prompt.size and held < 0 and self.delivery[0] >= 0 and not contrast:
            # Apply the observed acquisition operator at its calibrated
            # locus across candidates. All such options compete on the
            # usual fit and evidence, including farther candidates.
            acquisition = scope_effect == PL.EF_ACQUIRE
            witnessed = self.witnessed_options(nd, scope_effect, valid, tried, acquisition)
            options = np.vstack((witnessed, options))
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
                p, options, fit_active, active, held, a, exhausted, rejected, tried, scope_effect, probe_barrier)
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
            self.stats[prior.STAT_FALLBACK] += 1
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
        faced = self.facing(p, nd, ctx, selected)
        self.ep.faced = int(p.ids[faced]) if faced >= 0 else -1
        return self.raw

    def event_transition(self, post, load):
        ag = self.base
        _, root, action, pre = ag.pre
        raw = int(pre.raw_acts[action])
        before, after = E.held_id(pre), E.held_id(post)
        facing = self.facing(pre, root, ag.ctx, action)
        faced_id = int(pre.ids[facing]) if facing >= 0 else -1
        emptied = before >= 0 and after < 0
        old_item = E.row_of(post, before)
        if before < 0 and after >= 0:
            old_row = E.row_of(pre, after)
            if old_row >= 0:
                delta = pre.pos[old_row] - pre.pos[pre.f]
                h = int(root[1][0])
                if 0 <= h < ag.ctx.nst:
                    cols = np.maximum(ag.ctx.act_c, 0)
                    matches = ((ag.ctx.act_c >= 0) & ag.ctx.known[:, h]
                               & np.all(ag.ctx.Dw[cols, h] == delta, axis=1))
                    self.front_actions = np.union1d(self.front_actions, pre.raw_acts[matches])
        landed = emptied and old_item >= 0 and bool(post.haspos[old_item])
        if landed:
            col = self.front_col(ag.ctx)
            heading = int(root[1][0])
            if col >= 0 and 0 <= heading < ag.ctx.nst and ag.ctx.known_col[col, heading]:
                landed = np.array_equal(post.pos[old_item], pre.pos[pre.f] + ag.ctx.Dw[col, heading])
            else:
                landed = np.abs(post.pos[old_item] - pre.pos[pre.f]).sum() == 1
        light_interval = self.model.interval()
        value = E.load_value(load)
        light = bool(light_interval.size and light_interval[0] <= value <= light_interval[1])
        if self.delivery[0] < 0 and emptied and not landed and faced_id >= 0:
            self.delivery[:] = raw, faced_id
            self.recipient[:] = E.intrinsic(pre)[facing]
        recipient = self.recipient_row(pre)
        local_pair = np.array([self.delivery[0], pre.ids[recipient] if recipient >= 0 else -1], dtype=np.int64)
        self.signature[:] = box_signature(before, after, faced_id, raw, local_pair, light, landed)
        matched = local_pair[0] >= 0 and raw == local_pair[0] and faced_id == local_pair[1]
        stationary = (np.array_equal(pre.pos[pre.f], post.pos[post.f])
                      and pre.focal_hash == post.focal_hash)
        if matched and stationary and before >= 0 and before == after:
            self.ep.record(E.ROLE_REFUTED, before, raw, self.guard, E.intrinsic(pre)[pre.carry])
        events = EVENTS[np.where(self.signature, EVT_INC, EVT_NULL)]
        self.hypothesis_state[:] = advance(self.counter.counter_params, self.hypothesis_state, events)
        self.counter.step(events[self.event_index] if self.event_index >= 0 else EVENTS[EVT_NULL])

    def should_finish(self, target, query):
        if self.event_index >= 0:
            return self.counter.should_stop(target)
        if not query:
            return False
        # A binary terminal query at a predicted hit is informative even
        # while the transition model has several surviving hypotheses.
        value = self.hypothesis_state[self.consistent]
        return bool(np.any(stop(self.counter.counter_params, value, target)))

    def end_calibration(self, signatures, lengths, targets, solved):
        self.consistent[:] = box_audit(self.counter, signatures, lengths, targets, solved)
        leaders = np.flatnonzero(self.consistent)
        self.event_index = int(leaders[0]) if leaders.size == 1 else -1
        if self.event_index < 0:
            return 0
        events = EVENTS[np.where(signatures[:, :, self.event_index], EVT_INC, EVT_NULL)]
        return self.counter.fit_binary(events, lengths, targets, solved)

    def export_k6(self):
        outer = np.frombuffer(super().export(), dtype=np.uint8)
        counter = np.frombuffer(self.counter.export(), dtype=np.uint8)
        config = np.array([self.event_index, self.curiosity_steps], dtype=np.int64)
        return pack((outer, counter, config, self.delivery, self.recipient, self.front_actions, self.consistent.astype(np.uint8)))

    def restore_k6(self, blob, mode):
        outer, counter, config, delivery, recipient, front, consistent = unpack(blob)
        super().restore(outer.tobytes(), mode)
        self.counter.restore(counter.tobytes())
        self.event_index, self.curiosity_steps = map(int, config)
        self.delivery[:] = delivery
        self.recipient[:] = recipient
        self.front_actions = front
        self.consistent[:] = consistent
