"""V3 skills: goal-relative backward slicing into fixed-width int16 microcode + Role A initiation slots.

Microcode row = (opcode, binding, guard, order). Opcodes:
  1 ACT_GOAL   act on the goal entity (binding 0)
  2 ACQUIRE    make an entity sharing an attribute value with the goal entity the inventory entity
  3 SET        perform a silent setter interaction on a non-goal entity (compiled only when IDENTIFIED,
               or PROVISIONAL in the no-confirmation ablation)
  4 TRANSFORM  change the inventory entity's own attributes through an interaction with another entity
Slicing is O(T): each satisfied parent literal of a goal transition is resolved by one backward scan.
Transport: in a scope with no plan to its goal, the union of library opcodes whose initiation slot
predicts >= 0.5 (LCB-revoked after failures) re-weights exploration frontiers toward template steps.
"""

from __future__ import annotations

import numpy as np

from .effects import D_ATTR_EQ, D_HIST, D_HIST_P, D_WITNESS, DESC_MAX

OP_ACT_GOAL, OP_ACQUIRE, OP_SET, OP_TRANSFORM = 1, 2, 3, 4
ROWS = 8
LIB_CAP = 32
SK_G = 4  # initiation context bits


class SkillLibrary:
    def __init__(self) -> None:
        self.code = np.zeros((LIB_CAP, ROWS, 4), dtype=np.int16)
        self.nrows = np.zeros(LIB_CAP, dtype=np.int16)
        self.meta = np.zeros((LIB_CAP, 4), dtype=np.int64)  # scope, support, uses, successes
        self.n = 0

    def slot_of(self, i: int, s_cap: int) -> int:
        return s_cap - 1 - i

    def add(self, scope: int, rows: np.ndarray) -> int:
        for i in range(self.n):
            if self.nrows[i] == rows.shape[0] and np.array_equal(self.code[i, : rows.shape[0], :2], rows[:, :2]):
                self.meta[i, 1] += 1
                return i
        if self.n >= LIB_CAP or rows.shape[0] == 0:
            return -1
        i = self.n
        self.n += 1
        self.code[i, : rows.shape[0]] = rows
        self.nrows[i] = rows.shape[0]
        self.meta[i] = (scope, 1, 0, 0)
        return i


def backward_slice(agent, trace: list) -> np.ndarray:
    """trace rows: (k, fired, patient_id, inv_id, set_code, gdelta, bits, step, inv_changed)."""
    dt = agent.dtab
    out: list[tuple[int, int, int, int]] = []
    T = len(trace)
    for t in range(T - 1, -1, -1):
        k, fired, pid, hid, setc, gd, bits, step, invch = trace[t]
        if gd <= 0 or fired < 0:
            continue
        out.append((OP_ACT_GOAL, 0, 0, t))
        for d in agent.parents[fired].tolist():
            if d < 0 or d >= DESC_MAX:
                continue
            if bits[d] != 1:
                continue
            typ = int(dt.rows[d, 0])
            if typ in (D_WITNESS, D_ATTR_EQ) and hid >= 0:
                acq = -1
                for u in range(t - 1, -1, -1):  # last acquisition of the inventory entity
                    if trace[u][2] == hid and trace[u][1] >= 0:
                        acq = u
                        break
                if acq >= 0:
                    out.append((OP_ACQUIRE, 1, 0, acq))
                    for u in range(acq + 1, t):
                        if trace[u][8]:
                            out.append((OP_TRANSFORM, 3, 0, u))
                            break
            elif typ in (D_HIST, D_HIST_P):
                code = int(dt.rows[d, 1])
                for u in range(t - 1, -1, -1):
                    if trace[u][4] == code:
                        lat = agent.latents.find(agent.scope.index, fired, code)
                        status = agent.latents.status_of(lat) if lat >= 0 else 0
                        need = 2 if agent.cfg.enable_confirm else 1
                        if status >= need:
                            out.append((OP_SET, 2, int(status), u))
                        break
        break  # slice from the last goal transition only
    if not out:
        return np.zeros((0, 4), dtype=np.int16)
    arr = np.unique(np.asarray(out, dtype=np.int64), axis=0)
    arr = arr[np.argsort(arr[:, 3], kind="stable")]
    rows = np.asarray([(int(r[0]), int(r[1]), int(r[2]), i) for i, r in enumerate(arr)], dtype=np.int16)
    return rows[:ROWS]


def initiation_bits(ps, goals: np.ndarray) -> np.ndarray:
    """Scope-free context for a skill's initiation slot."""
    g = np.zeros(8, dtype=np.uint8)
    disc = [int(r[1]) for r in goals if int(r[0]) == 0 and int(r[1]) >= 0]
    g[0] = int(len(disc) > 0)
    if disc:
        G = disc[0]
        xg = ps.xd[G]
        for e in range(ps.n):
            if e == G or e == ps.focal:
                continue
            m = (ps.xd[e] >= 0) & (ps.xd[e] == xg) & (xg >= 0)
            if m.any() and int(m.sum()) < int(((ps.xd[e] >= 0) & (xg >= 0)).sum()):
                g[1] = 1
                break
        g[2] = int(ps.n > 3)
    g[3] = int(ps.dims > 0)
    return g
