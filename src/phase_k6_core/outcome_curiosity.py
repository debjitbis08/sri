
import numpy as np

from src.phase_k4_core import planner as PL, planner_brtdp as PB

from src.phase_k5_core import outcome_curiosity as prior, plan_curiosity as PC, planning as P

MODE, TARGET, FIRST, TIME, GROUND, RELEVANCE = range(6)
INFORMATIVE, INCONCLUSIVE = range(2)
K_CUR_SHORT = 6
H_CUR_CAP = 24
NO_CONTINUATION = np.array([-1, -1, -1, -1, -1, 0], dtype=np.float64)


def scenario_scores(costs, branches, recovery, budget):
    remaining = np.maximum(0, budget - costs[:, None] - branches[:, :, TIME])
    utilities = np.where(branches[:, :, MODE] >= 0,
                         branches[:, :, RELEVANCE] * remaining / budget, 0.)
    recovery_cost = np.where(recovery >= 0, recovery, budget - costs)
    scores = utilities.mean(axis=1) - recovery_cost / (2 * budget)
    return utilities, scores, recovery_cost


def select(costs, branches, recovery, budget):
    utilities, scores, recovery_cost = scenario_scores(costs, branches, recovery, budget)
    leaves = branches[:, INFORMATIVE]
    unchanged = branches[:, INCONCLUSIVE]
    useful = (utilities[:, INFORMATIVE] > 0) & np.any(leaves != unchanged, axis=1)
    if not useful.any():
        return 0, utilities, scores
    indices = np.flatnonzero(useful)
    index = int(indices[np.lexsort((indices, recovery_cost[indices], -scores[indices]))[0]])
    return index, utilities, scores


def shortlist(rows, fallback, ids, fit, cheap_first=True, capped=True):
    cheap = (rows[:, PC.QUESTION] == PC.KINEMATIC) & (rows[:, PC.COST] <= 2)
    eligible = np.flatnonzero(cheap) if cheap_first and cheap.any() else np.arange(rows.shape[0])
    selected = rows[eligible]
    if not capped:
        return eligible[prior.shortlist(selected, fallback)]
    interaction = selected[:, PC.QUESTION] != PC.KINEMATIC
    calibration = (selected[:, PC.NODE] == 0) & (selected[:, PC.ACTION] == fallback)
    relevance = np.zeros(selected.shape[0])
    for j, eid in enumerate(selected[:, PC.TARGET]):
        hits = np.flatnonzero(ids == eid)
        if eid >= 0 and hits.size:
            relevance[j] = fit[hits[0]]
    order = np.lexsort((selected[:, PC.NODE], selected[:, PC.TARGET], selected[:, PC.ACTION],
                        ~calibration, selected[:, PC.COST], -relevance,
                        selected[:, PC.TRIALS], ~interaction))
    groups = selected[order][:, [PC.QUESTION, PC.TARGET]]
    leaders = np.sort(np.unique(groups, axis=0, return_index=True)[1])
    return eligible[order[leaders[:K_CUR_SHORT]]]


def kinematics_ready(ctx, heading):
    if not 0 <= heading < ctx.nst:
        return False
    columns = np.maximum(ctx.act_c, 0)
    observed = (ctx.act_c >= 0) & ctx.known_obs[:, heading]
    translated = np.any(ctx.Dw[columns, heading] != 0, axis=1)
    turned = ctx.T[columns, heading] != heading
    return bool(np.any(observed & translated) and np.any(observed & turned))


def local_recovery(tested, node, action):
    return np.any((tested[:, PC.NODE] == node) & (tested[:, PC.ACTION] != action))


class OutcomePlans(PC.Plans):
    def __init__(self, budget, allowance, cheap_first=True, capped=True):
        super().__init__(budget, allowance)
        self.cheap_first = cheap_first
        self.capped = capped
        self.comparison_step = -1
        self.comparison_indices = np.full(2, -1, dtype=np.int64)
        self.comparison_rows = np.empty((0, 6), dtype=np.int64)
        self.comparison_branches = np.empty((0, 2, 6), dtype=np.float64)
        self.comparison_value = np.empty((0, 4), dtype=np.float64)
        self.comparison_pos = np.empty((0, PL.D_MAX + 1), dtype=np.int64)
        self.comparison_raws = np.empty(0, dtype=np.int64)
        self.comparison_prefix = np.full((2, allowance, PL.D_MAX + 2), -1, dtype=np.int64)
        self.outcome_work = np.zeros(7, dtype=np.int64)

    def select_row(self, rows, ag, p, root, nodes, tree, effects, barrier, active, fit, fallback, landmark, step):
        ctx = ag.ctx
        optimistic = ag._ctx_opt(ctx)
        ids = p.ids[np.maximum(active, 0)]
        needs_calibration = self.cheap_first and not kinematics_ready(ctx, int(root[1][0]))
        candidates = shortlist(rows, fallback, ids, fit, needs_calibration, self.capped)
        tested = rows[candidates]
        branches = np.broadcast_to(NO_CONTINUATION, (tested.shape[0], 2, 6)).copy()
        recovery = np.zeros(tested.shape[0], dtype=np.int64)
        goal = (active == p.goal_ent) & (active >= 0)
        self.outcome_work[:2] += (1, tested.shape[0])
        for i, (question, action, target, node, cost, _) in enumerate(tested):
            end = tuple(x[node:node + 1] for x in nodes)
            room = int(p.budget) - int(cost)
            if self.capped:
                room = min(H_CUR_CAP, room)
            target_hits = np.flatnonzero((active >= 0) & (ids == target))
            j = int(target_hits[0]) if target_hits.size else -1
            same = np.flatnonzero(np.all(tested[:i][:, [PC.QUESTION, PC.TARGET, PC.NODE, PC.COST]]
                                         == tested[i, [PC.QUESTION, PC.TARGET, PC.NODE, PC.COST]], axis=1))
            if question == P.ACQ and same.size:
                branches[i, INFORMATIVE] = branches[same[0], INFORMATIVE]
            else:
                success = self.successor(optimistic, end, question, action, j)
                if success is not None:
                    branches[i, INFORMATIVE] = self.continue_from(
                        ag, optimistic, success, room, effects, barrier, fit, ids, goal, landmark, -1)
            branches[i, INCONCLUSIVE] = self.continue_from(
                ag, optimistic, end, room, effects, barrier, fit, ids, goal, landmark, action)
            if branches[i, INCONCLUSIVE, MODE] < 0:
                recovery[i] = self.recover(ctx, end, root, room, node, action, tested)
        chosen, utilities, scores = select(tested[:, PC.COST], branches, recovery, int(p.budget))
        if chosen and self.comparison_step < 0:
            self.comparison_step = step + 1
            self.comparison_indices[:] = (0, chosen)
            self.comparison_rows = tested.copy()
            self.comparison_branches = branches
            self.comparison_value = np.column_stack((utilities, recovery, scores))
            self.comparison_pos = np.column_stack((nodes[0][tested[:, PC.NODE]], nodes[1][tested[:, PC.NODE]]))
            self.comparison_raws = p.raw_acts.copy()
            for k, item in enumerate(tested[self.comparison_indices]):
                length = int(item[PC.COST]) - 1
                prefix = PC.route(tree, nodes[0], nodes[1], item[PC.NODE], length)
                prefix[:, 0] = p.raw_acts[prefix[:, 0]]
                self.comparison_prefix[k, :length] = prefix
        return int(candidates[chosen])

    def successor(self, optimistic, node, question, action, target):
        if question == P.ACQ and target >= 0:
            # This is a hypothetical acquisition outcome in the same numeric
            # state coordinates used by the existing successor operator.
            result = tuple(x.copy() for x in node)
            result[2][0], result[4][0, target] = target, PL.POS_NONE
            return result
        nxt, _, valid, _, _, _ = PL.successors(optimistic, node, True)
        if not valid[action]:
            return None
        result = tuple(x[action:action + 1] for x in nxt)
        if question == P.MUTATE and target >= 0:
            if result[3][0, target] != node[3][0, target]:
                return result
        elif question == PC.KINEMATIC and all(np.array_equal(a, b) for a, b in zip(result[2:], node[2:])):
            if any(not np.array_equal(a, b) for a, b in zip(result[:2], node[:2])):
                return result
        return None

    def continue_from(self, ag, optimistic, node, room, effects, barrier, fit, ids, goal, landmark, exclude):
        ctx = ag.ctx
        if room < 0:
            return NO_CONTINUATION
        if PL.is_goal(ctx, node)[0]:
            return np.array([P.GOAL, -1, -1, 0, 1, 1.])
        if room == 0:
            return NO_CONTINUATION
        held = int(node[2][0])
        local_barrier = barrier
        if held >= 0:
            local_barrier = barrier | (ctx.ix_type[:, node[3][0, :ctx.ne]] == PL.EF_SET).any(axis=0)
            cut = ag.reach.cut_barriers(ctx, node[0][0], node[3][0], node[4][0], ctx.ctx_id)
            if cut is not None:
                local_barrier |= cut[:ctx.ne]
        excluded = ctx.forbid | ctx.commit
        if exclude >= 0:
            excluded[exclude] = True
        # A provisional guarded prerequisite must still have a real motion
        # prefix, supplied by the same contact option generator.
        opts, poses, edges, truncated = P.reachable_options(
            ctx, optimistic, node, room, effects, local_barrier, excluded, landmark)
        self.outcome_work[2:6] += (1, poses, edges, int(truncated))
        if goal.any():
            targets = opts[:, P.TARGET]
            opts = opts[~((targets >= 0) & goal[np.maximum(targets, 0)])]
        option = P.choose(opts, ids, fit, held, 0)
        mode, target, _, first, cost, grounded = map(int, option)
        if mode < 0 or (mode == P.GOAL and not grounded):
            return NO_CONTINUATION
        relevance = 1.0 if mode == P.GOAL else max(0., (fit[held if held >= 0 else target] + 1.) / 2.)
        entity = int(ids[target]) if target >= 0 and mode != P.GOAL else -1
        return np.array([mode, entity, first, cost, grounded, relevance])

    def recover(self, ctx, end, root, room, node, action, tested):
        if room <= 0:
            return -1
        if local_recovery(tested, node, action):
            return 1
        at_root = all(np.array_equal(x, y) for x, y in zip(end[:2], root[:2]))
        if at_root:
            alternative = (tested[:, PC.NODE] != 0) | (tested[:, PC.ACTION] != action)
            return 1 if np.any(alternative) else -1
        if room <= 1:
            return -1
        excluded = ctx.forbid | ctx.commit
        excluded[action] = True
        tree = np.full((PB.KW_CAP, 2), -1, dtype=np.int64)
        poses, heading, _, depth, edges, truncated = P.motion_wave(ctx, end, room, excluded, tree)
        self.outcome_work[3:7] += (poses.shape[0], edges, int(truncated), 1)
        home = (heading == root[1][0]) & np.all(poses == root[0][0], axis=1)
        return int(depth[home].min()) + 1 if np.any(home) else -1

    def retained_bytes(self):
        comparison = (self.comparison_indices, self.comparison_rows, self.comparison_branches,
                      self.comparison_value, self.comparison_pos, self.comparison_raws,
                      self.comparison_prefix, self.outcome_work)
        return super().retained_bytes() + sum(x.nbytes for x in comparison)
