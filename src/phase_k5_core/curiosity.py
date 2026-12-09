"""Episode-local numerical attempt counts and observed transition routing."""

import numpy as np

from . import evidence as E, planning as P

LOCAL, FRONTIER, PLAN, OUTCOME = range(4)
NO_GROUND, CYCLE, EVIDENCE, GOAL_ROUTE, BUDGET, RELEASE_PRIORITY = range(6)
ROUTE, PROBE = range(2)


def snapshot(p, guard):
    contacts = np.where(p.partner >= 0, p.ids[np.maximum(p.partner, 0)], -1)
    return np.concatenate(([guard], E.tried_state(p), contacts))


class Curiosity:
    def __init__(self, budget, allowance, actions):
        self.left = min(allowance, budget)
        self.raw_actions = actions.copy()
        na = actions.size
        self.keys = np.empty((budget + 1, 0), dtype=np.int64)
        self.widths = np.zeros(budget + 1, dtype=np.int64)
        self.counts = np.zeros((budget + 1, na), dtype=np.int64)
        self.probes = np.zeros_like(self.counts, dtype=bool)
        self.rejected = np.zeros_like(self.probes)
        self.edges = np.full_like(self.counts, -1)
        self.interactions = np.zeros_like(self.probes)
        self.depth = np.empty(budget + 1, dtype=np.int64)
        self.queue = np.empty_like(self.depth)
        self.parent = np.empty_like(self.depth)
        self.incoming = np.empty_like(self.depth)
        self.route = np.empty((budget, 3), dtype=np.int64)
        self.events = np.empty((2 * budget, 8), dtype=np.int64)
        self.event_count = 0
        self.visits = 0
        self.searches = 0
        self.routed = 0
        self.used = 0
        self.n = 0
        self.active = False
        self.step_kind = -1
        self.prev = -1
        self.action = -1
        self.motion = False
        self.cursor = self.end = 0
        self.destination = self.probe = -1
        self.current = -1
        self.stalled = np.empty(0, dtype=np.int64)
        self.scene = np.empty(0, dtype=np.int64)
        self.evidence = np.full(4, -1, dtype=np.int64)

    def locate(self, key):
        width = key.size
        if width > self.keys.shape[1]:
            self.keys = np.pad(self.keys, ((0, 0), (0, width - self.keys.shape[1])))
        same = (self.widths[:self.n] == width) & np.all(self.keys[:self.n, :width] == key, axis=1)
        hit = np.flatnonzero(same)
        if hit.size:
            return int(hit[0])
        row = self.n
        self.n += 1
        self.widths[row] = width
        self.keys[row, :width] = key
        return row

    def arrive(self, key):
        self.current = self.locate(key)
        if self.prev < 0:
            return
        expected = self.edges[self.prev, self.action]
        observed = self.current if self.motion and self.current != self.prev else -1
        self.edges[self.prev, self.action] = observed
        if self.step_kind == ROUTE:
            if observed >= 0 and observed == expected:
                self.cursor += 1
            else:
                self.clear_route()
        self.prev = -1

    def record(self, action, motion, rejected=False):
        self.counts[self.current, action] += 1
        self.rejected[self.current, action] |= rejected
        if self.step_kind >= 0:
            self.left -= 1
            self.used += 1
            self.routed += int(self.step_kind == ROUTE)
            if self.step_kind == PROBE:
                self.probes[self.current, action] = True
                self.clear_route()
        self.prev, self.action, self.motion = self.current, action, motion

    def clear_route(self):
        self.cursor = self.end = 0
        self.destination = self.probe = -1

    def search(self, root, room, allowed):
        self.searches += 1
        self.depth[:self.n] = -1
        self.depth[root] = 0
        self.queue[0] = root
        read, write = 0, 1
        while read < write:
            node = self.queue[read]
            read += 1
            self.visits += 1
            fresh = self.interactions[node] & (self.counts[node] == 0)
            hits = np.flatnonzero(fresh)
            if hits.size:
                self.destination, self.probe = int(node), int(hits[0])
                self.end = int(self.depth[node])
                for i in range(self.end - 1, -1, -1):
                    parent = self.parent[node]
                    self.route[i] = (parent, self.incoming[node], node)
                    node = parent
                return
            if self.depth[node] + 1 >= room:
                continue
            edges = self.edges[node] >= 0
            if node == root:
                edges &= allowed
            for action in np.flatnonzero(edges):
                child = self.edges[node, action]
                if self.depth[child] < 0:
                    self.depth[child] = self.depth[node] + 1
                    self.parent[child], self.incoming[child] = node, action
                    self.queue[write] = child
                    write += 1

    def route_action(self, allowed, room):
        if self.destination < 0 or self.end - self.cursor + 1 > room:
            return -1
        if self.cursor < self.end:
            node, action, successor = self.route[self.cursor]
            if node == self.current and allowed[action] and self.edges[node, action] == successor:
                self.step_kind = ROUTE
                return int(action)
        elif (self.destination == self.current and self.interactions[self.current, self.probe]
              and self.counts[self.current, self.probe] == 0 and allowed[self.probe]):
            self.step_kind = PROBE
            return self.probe
        return -1

    def select(self, policy, allowed, interactions, room):
        room = min(room, self.left)
        self.interactions[self.current] = interactions & allowed
        if policy == FRONTIER:
            action = self.route_action(allowed, room)
            if action < 0:
                self.clear_route()
                self.search(self.current, room, allowed)
                action = self.route_action(allowed, room)
            if action >= 0:
                return action
        choices = np.flatnonzero(allowed)
        if not choices.size:
            return -1
        self.step_kind = PROBE
        return int(choices[np.argmin(self.counts[self.current, choices])])

    def event(self, step, reason, option):
        self.events[self.event_count] = (
            step, reason, *self.evidence, option[P.MODE], option[P.ACTION])
        self.event_count += 1

    def storage_bytes(self):
        return sum(a.nbytes for a in (
            self.raw_actions, self.keys, self.widths, self.counts, self.probes, self.rejected, self.edges,
            self.interactions, self.depth, self.queue, self.parent, self.incoming,
            self.route, self.events, self.stalled, self.scene, self.evidence))
