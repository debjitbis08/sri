"""V2 latent setters with three epistemic states.

A latent is minted when a slot's outcomes are explained only by a silent-interaction history bit
(the setter candidate). Rows: [scope, slot, code, per_entity, status, n1, s1, n0, s0, n_group, probes, t_star].
  status 0 UNRESOLVED  - several co-executed candidates (group disjunction) or contrast insufficient
  status 1 PROVISIONAL - single consistent candidate from observational screening
  status 2 IDENTIFIED  - bounded randomized do(set=1) vs matched-delay do(set=0) contrast with
                         ln BF_{+0} >= 2.5, control success rate <= 0.2 and no collinear co-candidates.
Only IDENTIFIED setters may be compiled into reusable library skills; the planner may still try
PROVISIONAL / UNRESOLVED candidates locally within an episode.
"""

from __future__ import annotations

import math

import numpy as np

UNRESOLVED, PROVISIONAL, IDENTIFIED = 0, 1, 2
LN_BF_MIN = 2.5
EPS = 0.05
L_CAP = 64


def ln_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def ln_bf(n1: int, s1: int, n0: int, s0: int) -> float:
    """ln BF of H+ (setter causes success) vs H0 (common success rate, Beta(1,1))."""
    if n1 + n0 == 0:
        return 0.0
    f1, f0 = n1 - s1, n0 - s0
    lh1 = s1 * math.log(1 - EPS) + f1 * math.log(EPS) + s0 * math.log(EPS) + f0 * math.log(1 - EPS)
    lh0 = ln_beta(s1 + s0 + 1, f1 + f0 + 1)
    return lh1 - lh0


class LatentTable:
    def __init__(self) -> None:
        self.rows = np.zeros((L_CAP, 12), dtype=np.int64)
        self.n = 0

    def find(self, scope: int, slot: int, code: int) -> int:
        hit = np.flatnonzero((self.rows[: self.n, 0] == scope) & (self.rows[: self.n, 1] == slot) & (self.rows[: self.n, 2] == code))
        return int(hit[0]) if hit.size else -1

    def register(self, scope: int, slot: int, code: int, per_entity: bool, bits, y, dtab) -> None:
        if self.find(scope, slot, code) >= 0 or self.n >= L_CAP:
            return
        # co-executed candidates: other history descriptors also true on every positive
        from .effects import D_HIST, D_HIST_P

        nd = dtab.n
        types = dtab.rows[:nd, 0]
        hmask = (types == D_HIST) | (types == D_HIST_P)
        pos = bits[y == 1, :nd]
        cover = pos.mean(axis=0) if pos.shape[0] else np.zeros(nd)
        codes = np.unique(dtab.rows[:nd, 1][hmask & (cover >= 0.999)])
        n_group = int(codes.size)
        self.rows[self.n] = (scope, slot, code, int(per_entity), PROVISIONAL if n_group <= 1 else UNRESOLVED, 0, 0, 0, 0, n_group, 0, 0)
        self.n += 1

    def is_relevant(self, scope: int, code: int, agent=None) -> bool:
        return bool(np.any((self.rows[: self.n, 0] == scope) & (self.rows[: self.n, 2] == code)))

    def code_mask(self, scope: int, h: int) -> np.ndarray:
        m = np.zeros(h, dtype=np.uint8)
        sel = self.rows[: self.n][self.rows[: self.n, 0] == scope]
        for c in sel[:, 2].tolist():
            if 0 <= c < h:
                m[c] = 1
        return m

    def status_of(self, i: int) -> int:
        return int(self.rows[i, 4])

    def update_status(self, i: int, *, allow_identify: bool) -> None:
        r = self.rows[i]
        n1, s1, n0, s0, ng = (int(x) for x in r[5:10])
        lbf = ln_bf(n1, s1, n0, s0)
        ctrl = s0 / float(n0) if n0 else 1.0
        if allow_identify and ng <= 1 and n0 >= 1 and n1 >= 1 and lbf >= LN_BF_MIN and ctrl <= 0.2:
            r[4] = IDENTIFIED
        elif r[4] == IDENTIFIED and (lbf < LN_BF_MIN or ctrl > 0.2):
            r[4] = PROVISIONAL if ng <= 1 else UNRESOLVED

    def record_trial(self, i: int, setter_done: bool, success: bool, arm: int, step: int) -> bool:
        """arm 1 = randomized do(set=1) episode, arm 2 = matched-delay do(set=0) episode."""
        if arm == 1 and setter_done:
            self.rows[i, 5] += 1
            self.rows[i, 6] += int(success)
            self.rows[i, 11] = max(int(self.rows[i, 11]), int(step))
            return True
        if arm == 2 and not setter_done:
            self.rows[i, 7] += 1
            self.rows[i, 8] += int(success)
            return True
        return False

    def pick_probe(self, scope: int, cap: int) -> tuple[int, int]:
        """(latent row, arm) for the next probe episode, or (-1, 0)."""
        for i in range(self.n):
            r = self.rows[i]
            if r[0] != scope or r[4] != PROVISIONAL or r[9] > 1 or r[10] >= cap:
                continue
            arm = 2 if r[7] <= r[5] and r[5] > 0 else 1
            r[10] += 1
            return i, arm
        return -1, 0

    def regroup(self, i: int, agent) -> None:
        """Re-screen co-executed candidates on all retained positives of the target slot."""
        from .effects import D_HIST, D_HIST_P

        slot = int(self.rows[i, 1])
        k = int(agent.bank.slot[slot, 0])
        idx = np.flatnonzero((agent.m_k[: agent.m_n] == k) & (agent.m_fired[: agent.m_n] == slot))
        if idx.size == 0:
            return
        dt = agent.dtab
        nd = dt.n
        types = dt.rows[:nd, 0]
        hmask = (types == D_HIST) | (types == D_HIST_P)
        cover = agent.m_bits[idx, :nd].mean(axis=0)
        codes = np.unique(dt.rows[:nd, 1][hmask & (cover >= 0.999)])
        self.rows[i, 9] = int(codes.size)
        if self.rows[i, 4] != IDENTIFIED:
            if int(self.rows[i, 2]) not in codes.tolist():
                self.rows[i, 4] = UNRESOLVED  # candidate no longer covers every success
            else:
                self.rows[i, 4] = PROVISIONAL if codes.size <= 1 else UNRESOLVED

    def end_episode(self, agent) -> None:
        """Fold this episode's attempts of each latent's target slot into the intervention counts."""
        for i in range(self.n):
            sc, slot, code = (int(x) for x in self.rows[i, :3])
            if sc != agent.scope.index:
                continue
            self.regroup(i, agent)
            k = int(agent.bank.slot[slot, 0])
            nd = agent.dtab.rows.shape[0]
            par = [d for d in agent.parents[slot].tolist() if d >= 0 and int(agent.dtab.rows[d % nd, 0]) not in (10, 11)]
            if agent.probe_latent != i:
                continue
            for kk, fired, hist, step, arm, bits in agent.ep_attempts:
                if kk != k or not all((bits[d] == 1) if d < nd else (bits[d - nd] == 0) for d in par):
                    continue
                if self.record_trial(i, bool(hist[code]) if code < hist.size else False, fired == slot, arm, step):
                    break  # one trial per probe episode
            self.update_status(i, allow_identify=bool(agent.cfg.enable_confirm))
