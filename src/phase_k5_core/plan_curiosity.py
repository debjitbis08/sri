"""Bounded numerical prefixes ending in a specific transition test."""

import numpy as np

from src.phase_k4_core import planner as PL, planner_brtdp as PB

from . import evidence as E, planning as P

KINEMATIC = 4
QUESTION, ACTION, TARGET, NODE, COST, TRIALS = range(6)
OPEN, GROUNDED, MISMATCH, ANSWER, INCONCLUSIVE, RELEASE, BUDGET, OVERRIDE, TERMINAL = range(9)
POSE_CHANGED, SCENE_CHANGED, POSSESSION_CHANGED, EFFECT_OBSERVED, NEGATIVE = (1, 2, 4, 8, 16)


def route(tree, poses, heading, end, length):
    """Raw operator rows and expected focal successor coordinates."""
    prefix = np.empty((length, PL.D_MAX + 2), dtype=np.int64)
    for i in range(length - 1, -1, -1):
        parent, action = tree[end]
        prefix[i] = (action, heading[end], *poses[end])
        end = parent
    return prefix


def rank(rows, fallback):
    interaction = rows[:, QUESTION] != KINEMATIC
    calibration = (rows[:, NODE] == 0) & (rows[:, ACTION] == fallback)
    return int(np.lexsort((rows[:, NODE], rows[:, TARGET], rows[:, ACTION], ~calibration,
                           rows[:, COST], rows[:, TRIALS], ~interaction))[0])


class Plans:
    def __init__(self, budget, allowance):
        self.allowance = min(budget, allowance)
        self.left = self.allowance
        self.history = np.empty((budget, 3), dtype=np.int64)
        self.log = np.full((budget, 16 + PL.D_MAX), -1, dtype=np.int64)
        self.paths = np.full((budget, self.allowance, PL.D_MAX + 2), -1, dtype=np.int64)
        self.observations = np.full((budget, PL.D_MAX + 3), -1, dtype=np.int64)
        self.n = 0
        self.work = np.zeros(5, dtype=np.int64)
        self.prefix = np.empty((0, PL.D_MAX + 2), dtype=np.int64)
        self.cursor = 0
        self.active = -1
        self.selected = False
        self.scene = np.empty(0, dtype=np.int64)
        self.guard = -1
        self.first_carry = np.full(11, -1, dtype=np.int64)

    def finish(self, reason, step, bits=-1, raw=-1):
        if self.active >= 0:
            self.log[self.active, -4:] = (reason, step, bits, raw)
            self.active = -1
            self.selected = False

    def record_choice(self, ep, p, held, plan, action):
        if (held >= 0 and self.first_carry[0] < 0
                and ep.outcome in (E.ACQUIRED, E.LOAD_OUTLIER)):
            self.first_carry[:9] = (ep.steps, E.held_id(p), ep.outcome, plan[P.MODE],
                                    self.active if self.selected else -1, p.raw_acts[action],
                                    plan[P.TARGET], plan[P.COST], plan[P.GROUND])

    def next_action(self, root, allowed, p, step):
        if self.active < 0:
            return -1
        row = self.log[self.active]
        if self.cursor:
            expected = self.prefix[self.cursor - 1]
            aligned = int(root[1][0]) == expected[1]
            if not aligned or int(root[5][0]) != self.guard:
                self.finish(MISMATCH, step)
                return -1
        action = int(self.prefix[self.cursor, 0] if self.cursor < self.prefix.shape[0] else row[ACTION])
        if not allowed[action] or row[COST] - self.cursor > min(self.left, p.budget):
            self.finish(BUDGET if self.left == 0 else MISMATCH, step)
            return -1
        self.selected = True
        return action

    def propose(self, ag, p, root, allowed, applicable, effects, barrier,
                active, fit, fallback, landmark, step, scene):
        ctx = ag.ctx
        room = min(self.left, int(p.budget))
        if room <= 0:
            return -1
        tree = np.full((PB.KW_CAP, 2), -1, dtype=np.int64)
        poses, heading, first, depth, edges, truncated = P.motion_wave(ctx, root, room, ~allowed, tree)
        self.work[:4] += (1, poses.shape[0], edges, int(truncated))
        held = int(root[2][0])
        contact = np.full((ctx.na, ctx.ne), -1, dtype=np.int64)
        if ctx.ne and ctx.d > 0 and heading[0] >= 0:
            P.provisional_options(ctx, root, effects, barrier, ~allowed, landmark, poses, heading,
                                  first, depth, np.empty((0, P.COLUMNS), dtype=np.int64), contact)
        contact[~applicable] = -1
        valid_target = (active >= 0) & (active != p.goal_ent)
        if held < 0:
            valid_target &= fit >= -1
        action, target = np.nonzero((contact >= 0) & valid_target[None, :])
        node = contact[action, target]
        kind = P.ACQ if held < 0 else P.MUTATE
        trials = np.zeros(node.size, dtype=np.int64)
        interactions = np.column_stack((np.full(node.size, kind), action, p.ids[active[target]],
                                        node, depth[node] + 1, trials))
        prerequisites, conditional = self.prerequisites(
            ag, p, poses, heading, depth, effects, allowed, applicable, fallback)
        rows = np.vstack((interactions, prerequisites))
        nd = (poses, heading) + tuple(np.repeat(x, poses.shape[0], axis=0) for x in root[2:])
        keys = PL.node_key(*nd, ctx.d, ctx.ne).view(np.int64)
        history = self.history[:step]
        for focus, action, _ in history:
            rows[:, TRIALS] += (keys[rows[:, NODE]] == focus) & (rows[:, ACTION] == action)
        # Test an unresolved occurrence once per exact numeric node and operator.
        rows = rows[rows[:, TRIALS] == 0]
        self.work[4] += rows.shape[0]
        if not rows.size:
            return -1
        choice = self.select_row(rows, ag, p, root, nd, tree, effects, barrier, active,
                                 fit, fallback, landmark, step)
        row = rows[choice]
        node, cost, action = map(int, row[[NODE, COST, ACTION]])
        self.prefix = route(tree, poses, heading, node, cost - 1)
        self.cursor = 0
        self.guard = int(root[5][0])
        self.scene = scene
        self.active = self.n
        self.n += 1
        log = self.log[self.active]
        log[:6] = row
        log[6:11] = (step + 1, p.raw_acts[action], heading[node], E.held_id(p), self.guard)
        log[11:11 + PL.D_MAX] = poses[node]
        log[-5] = int(row[QUESTION] != KINEMATIC or not conditional)
        path = self.paths[self.active, :cost - 1]
        path[:] = self.prefix
        path[:, 0] = p.raw_acts[path[:, 0]]
        return self.next_action(root, allowed, p, step + 1)

    def select_row(self, rows, ag, p, root, nodes, tree, effects, barrier, active, fit, fallback, landmark, step):
        return rank(rows, fallback)

    def prerequisites(self, ag, p, poses, heading, depth, effects, allowed, applicable, fallback):
        ctx = ag.ctx
        scope = ag.scope
        unary = (applicable & (p.arity == 1)
                 & (effects <= 0) & (ag.cz.ix_col[scope, :ctx.na] < 0))
        possible = np.broadcast_to(unary, (poses.shape[0], ctx.na)).copy()
        known_heading = (heading >= 0) & (heading < ctx.nst)
        v = np.clip(heading, 0, ctx.nst - 1)
        possible &= ~ctx.known_obs[:, v].T | ~known_heading[:, None]
        possible[0] &= allowed
        node, candidate = np.nonzero(possible)
        keep = np.zeros(node.size, dtype=bool)
        for i, (j, a) in enumerate(zip(node, candidate)):
            raw_state = (ag.kin.state_slot(scope, p.focal_hash, create=False) if j == 0
                         else ag.kin.raw_of(scope, int(heading[j])))
            keep[i] = ag._outcome_clean(scope, p, poses[j], int(a), raw_state)
        conditional = not keep.any() and bool(possible[0, fallback])
        if conditional:
            # A positive pose change can identify this transition even where
            # the inherited observer cannot distinguish a null from collision.
            keep |= (node == 0) & (candidate == fallback)
        node, candidate = node[keep], candidate[keep]
        rows = np.column_stack((np.full(node.size, KINEMATIC), candidate, np.full(node.size, -1),
                                node, depth[node] + 1, np.zeros(node.size, dtype=np.int64)))
        return rows, conditional

    def observe(self, ctx, root, action, pre, post, outcome, step, scene_admissible, observed_target):
        focus = PL.node_key(*root, ctx.d, ctx.ne).view(np.int64)[0]
        self.history[step - 1] = (focus, action, outcome)
        if self.first_carry[0] == step - 1:
            self.first_carry[9:] = (E.held_id(post), outcome)
        if self.active < 0 or not self.selected:
            return
        self.selected = False
        self.left -= 1
        raw = int(pre.raw_acts[action])
        before, after = E.held_id(pre), E.held_id(post)
        self.observations[self.active] = (*post.pos[post.f], post.focal_hash, after, step)
        moved = (not np.array_equal(pre.pos[pre.f], post.pos[post.f])
                 or pre.focal_hash != post.focal_hash)
        bits = int(moved) * POSE_CHANGED | int(not scene_admissible) * SCENE_CHANGED
        bits |= int(before != after) * POSSESSION_CHANGED
        if self.cursor < self.prefix.shape[0]:
            row = self.prefix[self.cursor]
            if not scene_admissible or not np.array_equal(post.pos[post.f], row[2:]):
                self.finish(MISMATCH, step, bits, raw)
            elif post.solved or post.failed or post.budget <= 0:
                self.finish(TERMINAL, step, bits, raw)
            else:
                self.cursor += 1
            return
        question, target = self.log[self.active, [QUESTION, TARGET]]
        if question == KINEMATIC:
            answered = scene_admissible and (moved or self.log[self.active, -5] > 0)
        elif question == P.ACQ:
            answered = after == target and before < 0
            if outcome == E.REFUTED and observed_target == target:
                bits |= NEGATIVE
                answered = True
        else:
            old, new = E.row_of(pre, target), E.row_of(post, target)
            answered = old >= 0 and new >= 0 and np.any(E.intrinsic(pre)[old] != E.intrinsic(post)[new])
        if answered:
            bits |= EFFECT_OBSERVED
        self.finish(ANSWER if answered else INCONCLUSIVE, step, bits, raw)

    def retained_bytes(self):
        return sum(a.nbytes for a in (self.history, self.log, self.paths, self.observations, self.work,
                                      self.scene, self.prefix, self.first_carry))
