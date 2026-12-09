"""Common bounded option generation and root arbitration."""

import numpy as np

from src.phase_k4_core import planner as PL, planner_brtdp as PB
from src.phase_k4_core.state import D_MAX

ACQ, RELEASE, MUTATE, GOAL = range(4)
MODE, TARGET, ACTION, FIRST, COST, GROUND = range(6)
COLUMNS = 6


def motion_wave(ctx, root, budget, excluded, tree=None):
    """Kinematic wave over the frozen successor model, retaining contact poses."""
    cap = PB.KW_CAP
    poses = np.zeros((cap, D_MAX), dtype=np.int64)
    heading = np.empty(cap, dtype=np.int64)
    first = np.full(cap, -1, dtype=np.int64)
    depth = np.zeros(cap, dtype=np.int64)
    poses[0], heading[0] = root[0][0], root[1][0]
    n, lo = 1, 0
    tried_edges = 0
    truncated = False
    while lo < n and depth[lo] + 1 < budget:
        hi = n
        nodes = (poses[lo:hi], heading[lo:hi]) + tuple(np.repeat(a, hi-lo, axis=0) for a in root[2:])
        nxt, _, valid, _, _, _ = PL.successors(ctx, nodes, True)
        src = np.repeat(np.arange(hi-lo), ctx.na)
        if tree is not None:
            heading_ok = (nodes[1][src] >= 0) & (nodes[1][src] < ctx.nst)
            v = np.clip(nodes[1][src], 0, ctx.nst - 1)
            valid &= heading_ok & ctx.known_obs[np.arange(src.size) % ctx.na, v]
        tried_edges += src.size
        still = (nxt[2] == nodes[2][src]) & (nxt[5] == nodes[5][src])
        still &= np.all(nxt[3] == nodes[3][src], axis=1)
        still &= np.all(nxt[4] == nodes[4][src], axis=(1, 2))
        moved = (nxt[1] != nodes[1][src]) | np.any(nxt[0] != nodes[0][src], axis=1)
        if lo == 0:
            valid = valid & ~excluded
        available = np.flatnonzero(valid & moved & still)
        keys = PL.focal_key(nxt[0][available], nxt[1][available], ctx.d)
        current = PL.focal_key(poses[:n], heading[:n], ctx.d)
        ix = np.sort(np.unique(keys, return_index=True)[1])
        available = available[ix[~np.isin(keys[ix], current)]]
        remain = cap - n
        if available.size > remain:
            truncated = True
            available = available[:remain]
        k = available.size
        parents = lo + src[available]
        end = n+k
        poses[n:end], heading[n:end] = nxt[0][available], nxt[1][available]
        depth[n:end] = depth[parents] + 1
        first[n:end] = np.where(first[parents] >= 0, first[parents], available % ctx.na)
        if tree is not None:
            tree[n:end, 0], tree[n:end, 1] = parents, available % ctx.na
        n, lo = end, hi
    return poses[:n], heading[:n], first[:n], depth[:n], tried_edges, truncated


def effects(ctx, scope_effect):
    """Locally witnessed effects, excluding cross-scope prototypes."""
    out = scope_effect.copy()
    for a in range(ctx.na):
        locally = np.unique(ctx.ix_type[a][ctx.ix_type[a] > 0])
        if out[a] == 0 and locally.size == 1:
            out[a] = locally[0]
    return out


def reachable_options(ctx, optimistic, root, budget, scope_effect, barrier, excluded, landmark):
    wave = PB.kinwave(ctx, optimistic, root, budget, True)
    opts = np.empty((0, COLUMNS), dtype=np.int64)
    held = int(root[2][0])
    for i in range(wave.n_opt):
        a, new = int(wave.a[i]), int(wave.succ[2][i])
        mode, target = -1, -1
        if wave.kind[i] == PB.OPT_GOAL:
            mode = GOAL
        elif held < 0 and new >= 0:
            mode, target = ACQ, new
        elif held >= 0 and new < 0:
            mode, target = RELEASE, held
        elif held >= 0 and wave.mech[i] >= PB.M_SET_PASS:
            hit = np.flatnonzero(wave.succ[3][i, :ctx.ne] != root[3][0, :ctx.ne])
            if hit.size == 1:
                mode, target = MUTATE, int(hit[0])
        if mode >= 0:
            opts = np.vstack((opts, [mode, target, a, wave.first[i], wave.tau[i], int(wave.real_ok[i])]))
    opts = opts[~excluded[opts[:, FIRST]]]
    if not ctx.ne or ctx.d <= 0 or root[1][0] < 0:
        return opts, wave.poses, 0, not wave.complete
    poses, heading, first, depth, edges, truncated = motion_wave(ctx, root, budget, excluded)
    opts = provisional_options(ctx, root, scope_effect, barrier, excluded, landmark,
                               poses, heading, first, depth, opts)
    return limit_options(opts), wave.poses + poses.shape[0], edges, bool(truncated or not wave.complete)


def provisional_options(ctx, root, scope_effect, barrier, excluded, landmark,
                        poses, heading, first, depth, opts, probes=None):
    held = int(root[2][0])
    heading_ok = (heading >= 0) & (heading < ctx.nst)
    v = np.clip(heading, 0, ctx.nst - 1)
    carried = int(root[3][0, held]) if held >= 0 else -1
    bound = effects(ctx, scope_effect)
    for a in range(ctx.na):
        if ctx.forbid[a] or ctx.commit[a] or bound[a] not in (0, PL.EF_ACQUIRE, PL.EF_DROP, PL.EF_SET):
            continue
        # Unbound commands enter this table only with a still-plausible
        # non-kinematic effect under the inherited calibration model.
        if not ctx.ix_cand[a] and bound[a] == 0:
            continue
        if ctx.part[a] >= 0:
            contacts = np.full((poses.shape[0], 1), int(ctx.part[a]), dtype=np.int64)
            free = np.zeros(poses.shape[0], dtype=bool)
        else:
            if ctx.locc[a] >= 0:
                cols = np.array([ctx.locc[a]])
            else:
                cols = np.flatnonzero(np.any(ctx.Dw != 0, axis=(1, 2)))
            delta = ctx.Dw[cols[:, None], v[None, :]].transpose(1, 0, 2)
            loc = poses[:, None, :] + delta
            nonzero = np.any(delta != 0, axis=2) & ctx.known_col[cols[:, None], v[None, :]].T
            valid = nonzero & heading_ok[:, None]
            occupied = np.all(loc[:, :, None, :] == root[4][0, None, None, :ctx.ne, :], axis=3)
            hits = occupied & valid[:, :, None]
            contacts = np.where(hits.any(axis=1), np.arange(ctx.ne)[None, :], -1)
            flat = PL.pack_pos(loc.reshape(-1, D_MAX), ctx.d)
            empty = PL.proto_at(ctx, flat).reshape(valid.shape) == 0
            free = np.any(valid & empty & ~occupied.any(axis=2), axis=1)
            # A demonstrated contact locus is available at the current pose
            # even if the translational operator for that offset is unaligned.
            if held >= 0 and landmark.size and np.array_equal(landmark[:D_MAX], poses[0]):
                location = landmark[D_MAX:]
                empty_here = not np.any(np.all(root[4][0, :ctx.ne] == location, axis=1))
                empty_here &= int(PL.proto_at(ctx, PL.pack_pos(location[None, :], ctx.d))[0]) == 0
                free[0] |= empty_here
        step_available = (depth > 0) | ~excluded[a]
        first_action = np.where(first >= 0, first, a)
        action_available = step_available & (first_action >= 0)
        if held >= 0 and bound[a] in (0, PL.EF_DROP):
            release = np.flatnonzero(free & action_available)
            if release.size:
                k = int(release[0])
                opts = np.vstack((opts, [RELEASE, held, a, first_action[k], depth[k]+1, int(bound[a] == PL.EF_DROP)]))
        if held < 0 and bound[a] not in (0, PL.EF_ACQUIRE):
            continue
        if held >= 0 and bound[a] not in (0, PL.EF_SET):
            continue
        for j in range(ctx.ne):
            kp = int(root[3][0, j])
            if j == held or kp <= 0 or (held >= 0 and not barrier[j]) or ctx.forbid_pair[a, kp]:
                continue
            at = np.any(contacts == j, axis=1) & action_available
            if not at.any():
                continue
            nodes = np.flatnonzero(at)
            # Use the inherited contextual retry mask for provisional trials.
            context_nodes = (poses[nodes], heading[nodes]) + tuple(np.repeat(x, nodes.size, axis=0) for x in root[2:])
            lay = PL.lay_key(context_nodes, ctx.d, ctx.ne)
            keys = PL.ix_key(np.full(nodes.size, a), np.full(nodes.size, kp),
                             np.full(nodes.size, carried + 1))
            fresh = ~PL._tried_in(ctx, keys, lay)
            eligible = nodes[fresh]
            if eligible.size:
                k = int(eligible[0])
                mode = ACQ if held < 0 else MUTATE
                if probes is None:
                    opts = np.vstack((opts, [mode, j, a, first_action[k], depth[k]+1, 0]))
                else:
                    probes[a, j] = k
    return opts


def limit_options(options):
    """Cap emitted rows independently of the appearance or load arm."""
    if options.size == 0:
        return options
    order = np.lexsort((options[:, ACTION], -options[:, GROUND], options[:, COST]))
    rows = options[order]
    _, first = np.unique(rows[:, :3], axis=0, return_index=True)
    rows = rows[np.sort(first)]
    _, first = np.unique(rows[:, :2], axis=0, return_index=True)
    take = np.concatenate((np.sort(first), np.setdiff1d(np.arange(rows.shape[0]), first)))
    return rows[take[:PB.K_OPT_MAX]]


def choose(options, ids, fit, held, fallback, exhausted=False):
    if held >= 0 and fit[held] < -1:
        choices = options[options[:, MODE] == RELEASE]
    else:
        direct = options[options[:, MODE] == GOAL]
        if direct.size:
            return direct[0]
        mode = ACQ if held < 0 else MUTATE
        choices = options[options[:, MODE] == mode]
        if held < 0:
            choices = choices[fit[choices[:, TARGET]] >= -1]
        if held >= 0 and exhausted and not choices.size:
            choices = options[options[:, MODE] == RELEASE]
    if not choices.size:
        return np.array([-1, -1, fallback, fallback, 0, 0], dtype=np.int64)
    targets = choices[:, TARGET]
    prior = fit[targets] if held < 0 else np.zeros(choices.shape[0])
    best = np.lexsort((choices[:, ACTION], -choices[:, GROUND], ids[targets], choices[:, COST], -prior))[0]
    return choices[best]
