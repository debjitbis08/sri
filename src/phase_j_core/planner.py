"""Model-based planning over numeric primary states.

Two levels, both driven only by learned Role B slots gated by Role A feasibility:
  * `nav_reach`: breadth-first search over integer (cell, focal ego code) pairs using locomotion slots
    (slots whose primary support is the focal entity alone, optionally with a vanishing occupant);
  * `search`: uniform-cost search over primary-state copies. Edges are arg-actions applied in place, or
    "reach pose, then act" macro edges for 0-arg actions whose locus holds an entity (one pose per
    (entity, action), or per (entity, action, ego) for translating actions, whose direction matters).
Execution requires the moderated probability >= P_EXEC; contexts with past terminal failures need
P_HAZARD. Unexplored interaction contexts are optimistic frontiers valued by goal relevance/novelty.
"""

from __future__ import annotations

import heapq

import numpy as np

from .effects import N_ROLES, PState, cell_entity, ego_slot, inventory_entity, occ_map, roles_for
from .state import D_MAX, EGO_MAX, hash_ints

P_EXEC = 0.5
P_HAZARD = 0.85


def goal_satisfied(ps: PState, goals: np.ndarray) -> bool:
    if goals.shape[0] == 0:
        return False
    for g in goals:
        kind, src = int(g[0]), int(g[1])
        if kind == 0:
            if src < 0 or ps.xd[src, int(g[2])] != int(g[3]):
                return False
        elif kind == 1:
            nd = int(g[4])
            if src < 0 or ps.haspos[src] == 0 or not np.array_equal(ps.pos[src, :nd], g[5 : 5 + nd].astype(np.int64)):
                return False
        elif kind == 2:
            dst = int(g[3])
            if src < 0 or dst < 0 or ps.E.shape[0] == 0:
                return False
            if not np.any((ps.E[:, 0] == src) & (ps.E[:, 1] == int(g[2])) & (ps.E[:, 2] == dst)):
                return False
        else:
            return False
    return True


def goal_entities(goals: np.ndarray) -> np.ndarray:
    out = [int(g[1]) for g in goals if int(g[1]) >= 0]
    out += [int(g[3]) for g in goals if int(g[0]) == 2 and int(g[3]) >= 0]
    return np.asarray(sorted(set(out)), dtype=np.int64)


def at_pose(ps: PState, cell: tuple, egorow: np.ndarray) -> PState:
    """Copy of `ps` with the focal entity moved to `cell` with ego attributes `egorow` (occupancy shared)."""
    q = ps.copy()
    q.occ = ps.occ
    f = ps.focal
    q.pos[f, : ps.dims] = np.asarray(cell, dtype=np.int64)
    q.xd[f] = egorow
    return q


class Planner:
    def __init__(self, agent) -> None:
        self.ag = agent
        self.expansions = 0

    # ------------------------------------------------------------------ one action instance
    def predict(self, ps: PState, row: np.ndarray, rr: np.ndarray | None = None):
        """(slot, p, ucb, lcb, rr, kappa, hazard) for the most likely effect slot of `row` in `ps`."""
        ag = self.ag
        if rr is None:
            rr = roles_for(ps, ag.scope, row, ag.poss, ag.unary)
        k = ag.kappa_of(ps, row, rr, create=False)
        best = (-1, 0.0, 0.0, 0.0)
        if k >= 0 and ag.vetoed(ps, row, rr, k):
            return -1, 0.0, 0.0, 0.0, rr, k, int(ag.bank.kap[k, 7] > 0)
        if k >= 0:
            for s in ag.bank.slots_of(k).tolist():
                p, u, l = ag.score_slot(s, ps, rr)
                if p > best[1]:
                    best = (s, p, u, l)
        hazard = int(k >= 0 and ag.bank.kap[k, 7] > 0)
        return best[0], best[1], best[2], best[3], rr, k, hazard

    # ------------------------------------------------------------------ navigation
    def _loco_step(self, ps, cell, eg, row, ctx, memo):
        ag = self.ag
        a = int(row[0])
        D = ps.dims
        if ag.unary[a]:
            key = (a, eg)
            hit = memo.get(key)
            if hit is None:
                q = at_pose(ps, cell, ag.egorow[eg])
                s, p, u, l, rr, k, hz = self.predict(q, row)
                hit = (-1, -1)
                if s >= 0 and p >= P_EXEC and ag.is_loco_slot_cached(s):
                    nq, unc = ag.bank.apply(q, s, rr)
                    eg2 = ego_slot(nq, ag.scope)
                    if unc == 0 and 0 <= eg2 < EGO_MAX:
                        hit = (eg2, 0)
                memo[key] = hit
            if hit[0] < 0:
                return None
            return cell, hit[0]
        d = ctx[0][a][eg]
        if d is None:
            return None
        loc = tuple(c + x for c, x in zip(cell, d))
        lo, hi = ctx[1], ctx[2]
        if lo is not None and any(c < l - 1 or c > h_ for c, l, h_ in zip(loc, lo, hi)):
            return None
        occ = ctx[3]
        lb = np.asarray(loc, dtype=np.int64).tobytes()
        e = occ.get(lb, -1)
        beyond = int(occ.get(np.asarray([c + x for c, x in zip(loc, d)], dtype=np.int64).tobytes(), -1) >= 0)
        inb = 1 if lo is None else int(all(l <= c <= h_ for c, l, h_ in zip(loc, lo[:D], hi[:D])))
        key = (a, eg, -1 if e < 0 else ctx[4][e], beyond, inb)
        hit = memo.get(key)
        if hit is None:
            q = at_pose(ps, cell, ag.egorow[eg])
            s, p, u, l, rr, k, hz = self.predict(q, row)
            hit = (-1,)
            if s >= 0 and p >= P_EXEC and ag.is_loco_slot_cached(s) and not (hz and p < P_HAZARD):
                if ag.bank.mv[s, 0] in (1, 5) and not ag.bank.amask[s, 0].any():
                    hit = (s,)
            memo[key] = hit
        if hit[0] < 0:
            return None
        s = hit[0]
        step = d if ag.bank.mv[s, 0] == 1 else tuple(ag.bank.raw[s, 0, :D].tolist())
        return tuple(c + x for c, x in zip(cell, step)), eg

    def nav_context(self, ps: PState):
        ag = self.ag
        sc = ag.scope
        D = ps.dims
        n_ego = min(sc.egos.n, EGO_MAX)
        disp = []
        for a in range(min(sc.acts.n, len(ag.unary))):
            row = []
            for eg in range(n_ego):
                d = sc.act_disp(a, eg, D)
                row.append(None if d is None or not np.any(d != 0) else tuple(d.tolist()))
            disp.append(row)
        lo = hi = None
        if sc.bbox_set:
            lo, hi = tuple(sc.bbox[0, :D].tolist()), tuple((sc.bbox[1, :D] + 1).tolist())
        codes = [ps.xd[i].tobytes() for i in range(ps.n)]
        return disp, lo, hi, occ_map(ps), codes

    def nav_reach(self, ps: PState, *, max_nodes: int = 500) -> dict:
        """(cell, ego) -> list of rows reaching that pose, in breadth-first order."""
        ag = self.ag
        f = ps.focal
        if ps.dims == 0 or f < 0 or ps.haspos[f] == 0:
            return {}
        eg0 = ego_slot(ps, ag.scope)
        start = (tuple(ps.pos[f, : ps.dims].tolist()), eg0)
        out = {start: []}
        if eg0 < 0 or eg0 >= EGO_MAX:
            return out
        loco = ag.locomotion_rows()
        if loco.shape[0] == 0:
            return out
        ctx = self.nav_context(ps)
        memo: dict = {}
        order = [start]
        head = 0
        while head < len(order) and len(out) < max_nodes:
            cell, eg = order[head]
            head += 1
            path = out[(cell, eg)]
            for row in loco:
                if int(row[0]) >= len(ctx[0]) or eg >= len(ctx[0][int(row[0])]):
                    continue
                nxt = self._loco_step(ps, cell, eg, row, ctx, memo)
                self.expansions += 1
                if nxt is None or nxt in out:
                    continue
                out[nxt] = path + [row]
                order.append(nxt)
        return out

    # ------------------------------------------------------------------ candidate generation
    def _candidates(self, cur: PState, rows: np.ndarray, poses: dict):
        """List of (state at pose, nav path, row)."""
        ag = self.ag
        sc = ag.scope
        spatial = bool(poses)
        out = []
        if not spatial:
            for row in rows:
                out.append((cur, [], row))
            return out
        D = cur.dims
        occ = occ_map(cur)
        seen = set()
        zero = [r for r in rows if r[1] < 0 and r[2] < 0]
        for row in rows:  # current pose: arg actions and 0-arg non-unary actions
            if row[1] >= 0 or row[2] >= 0:
                out.append((cur, [], row))
        for (cell, eg), path in poses.items():
            if eg < 0 or eg >= EGO_MAX:
                continue
            for row in zero:
                a = int(row[0])
                if ag.unary[a]:
                    continue
                d = sc.act_disp(a, eg, D)
                trans = d is not None
                if d is None:
                    d = sc.face_vec(eg, D)
                if d is None:
                    if not path:
                        out.append((cur, [], row))
                    continue
                loc = np.asarray(cell, dtype=np.int64) + d
                e = occ.get(loc.tobytes(), -1)
                if e < 0:
                    if not path and not trans:
                        out.append((cur, [], row))
                    elif trans and sc.act_disp(a, eg, D) is None:
                        pass
                    continue
                key = (e, a, eg) if trans else (e, a)
                if key in seen:
                    continue
                seen.add(key)
                q = cur if not path else at_pose(cur, cell, ag.egorow[eg])
                out.append((q, path, row))
        return out

    # ------------------------------------------------------------------ macro search
    def search(self, ps0: PState, goals: np.ndarray, rows: np.ndarray, *, budget: int = 60, explore: bool = True):
        """Uniform-cost search; returns (kind, plan rows, info). kind: 1 goal, 2 frontier, 0 none."""
        ag = self.ag
        if goal_satisfied(ps0, goals):
            return 1, [], None
        if not (ps0.dims > 0 and ps0.focal >= 0 and ps0.haspos[ps0.focal] == 1):
            budget = 4 * budget  # non-spatial macro nodes are cheap (no navigation layer)
        gents = goal_entities(goals)
        counter = 0
        heap = [(0.0, counter, ps0, [])]
        seen = {ps0.key(): 0.0}
        best_frontier = None
        dead: set = set()
        n_exp = 0
        while heap and n_exp < budget:
            cost, _, cur, plan = heapq.heappop(heap)
            n_exp += 1
            self.expansions += 1
            poses = self.nav_reach(cur) if (cur.dims > 0 and cur.focal >= 0 and cur.haspos[cur.focal] == 1) else {}
            if poses and goals.shape[0] and np.all(goals[:, 1] == cur.focal):
                for (cell, eg), path in poses.items():
                    if path:
                        q = at_pose(cur, cell, ag.egorow[eg])
                        if goal_satisfied(q, goals):
                            return 1, plan + path, None
            if explore and poses:
                fr = ag.kinematic_frontier(cur, poses, rows)
                if fr is not None:
                    score = fr[0] - 0.04 * (cost + len(fr[1]))
                    if best_frontier is None or score > best_frontier[0]:
                        best_frontier = (score, plan + fr[1], None)
            for q, path, row in self._candidates(cur, rows, poses):
                rr = roles_for(q, ag.scope, row, ag.poss, ag.unary)
                k = ag.kappa_of(q, row, rr, create=False)
                ck = ag.ctx_hash(q, row, rr, k)
                if ck in dead:
                    continue  # an identical no-effect context was already evaluated closer to the agent
                s, p, u, l, rr, k, hz = self.predict(q, row, rr)
                depth = cost + len(path) + 1
                if s >= 0 and p >= P_EXEC and not (hz and p < P_HAZARD):
                    if poses and ag.is_loco_slot_cached(s) and ag.bank.mv[s, 1] == 0:
                        continue  # pure locomotion is covered by nav_reach
                    nq, unc = ag.bank.apply(q, s, rr)
                    if goal_satisfied(nq, goals):
                        return 1, plan + path + [row], None
                    if unc:
                        # feasible but the effect on these attribute values is untested: information frontier
                        if explore and ag.nov_count(ag.ctx_hash(q, row, rr, k)) == 0:
                            val = 1.0 + (2.0 if int(rr[1]) in gents.tolist() else 0.0)
                            score = val - 0.04 * depth
                            if best_frontier is None or score > best_frontier[0]:
                                best_frontier = (score, plan + path + [row], (k, s))
                        continue
                    kk = nq.key()
                    if kk in seen and seen[kk] <= depth:
                        continue
                    seen[kk] = depth
                    counter += 1
                    heapq.heappush(heap, (depth, counter, nq, plan + path + [row]))
                else:
                    nq = ag.silent_successor(q, row, rr, k, s, p)
                    if nq is None:
                        dead.add(ck)
                    if nq is not None:
                        kk = nq.key()
                        if not (kk in seen and seen[kk] <= depth):
                            seen[kk] = depth
                            counter += 1
                            heapq.heappush(heap, (depth + 0.5, counter, nq, plan + path + [row]))
                    if explore:
                        val = ag.frontier_value(q, row, rr, k, s, p, u, gents)
                        if val > 0:
                            score = val - 0.04 * depth
                            if best_frontier is None or score > best_frontier[0]:
                                best_frontier = (score, plan + path + [row], (k, s))
        if best_frontier is not None:
            return 2, best_frontier[1], best_frontier[2]
        return 0, [], None


def context_hash(parts) -> int:
    return hash_ints(np.asarray(parts, dtype=np.int64))


__all__ = ["Planner", "goal_satisfied", "goal_entities", "P_EXEC", "N_ROLES", "D_MAX", "cell_entity", "at_pose"]
