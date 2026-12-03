"""Perimeter adapter: `RelState` objects <-> flat numeric arrays (the only host-object boundary).

Everything inside `src/phase_j_core/` except this file sees integer/float arrays only. Goal-kind
strings are mapped to integer codes here (the single permitted string table, < 120 LOC).
"""

from __future__ import annotations

import numpy as np

GOAL_KIND_CODES = {"disc_eq": 0, "cont_target": 1, "edge_present": 2, "maximize_reward": 3}
DMAX = 3  # max coordinate / goal-vector width


def encode_state(st) -> tuple[np.ndarray, ...]:
    """Return raw numeric arrays (raw opaque keys; scope-local slotting happens in the core).

    ids[n] int64, focal int64[1], disc[k,3] (ent_idx, raw_attr, value) int64,
    cont[c, 3+DMAX] float64 (ent_idx, raw_fiber, is_coord, v0..), dims[c] int64,
    edges[e,3] (src_idx, raw_rel, dst_idx) int64, acts[m,3] (raw_act, arg0_idx, arg1_idx) int64,
    goals[g, 5+DMAX] float64 (kind, src_idx, raw_key, scalar_target, n_vec, vec..), prompt[t] int64,
    flags int64[2] (goal_satisfied in {-1,0,1}, n_args_max).
    """
    ids = np.asarray(st.entities, dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    idx = {int(e): i for i, e in enumerate(ids)}
    focal = np.array([idx.get(int(st.focal_entities[0]), -1) if st.focal_entities else -1], dtype=np.int64)
    disc = [(idx[int(e)], int(k), int(v)) for e, ad in st.disc_attrs.items() if int(e) in idx for k, v in ad.items()]
    disc_a = np.array(sorted(disc), dtype=np.int64).reshape(-1, 3)
    coord = set(int(f) for f in st.coord_fibers)
    cont_rows, dims = [], []
    for e, cd in st.cont_attrs.items():
        if int(e) not in idx:
            continue
        for f, vec in cd.items():
            row = [idx[int(e)], int(f), 1.0 if int(f) in coord else 0.0] + [0.0] * DMAX
            for j, x in enumerate(tuple(vec)[:DMAX]):
                row[3 + j] = float(x)
            cont_rows.append(row)
            dims.append(min(len(tuple(vec)), DMAX))
    cont_a = np.array(cont_rows, dtype=np.float64).reshape(-1, 3 + DMAX)
    edges = [(idx[int(s)], int(r), idx[int(d)]) for s, r, d in st.edges if int(s) in idx and int(d) in idx]
    edges_a = np.array(sorted(edges), dtype=np.int64).reshape(-1, 3)
    acts = []
    for a in st.available_actions:
        args = [idx.get(int(x), -2) for x in a.args] + [-1, -1]
        acts.append((int(a.act_id), args[0], args[1]))
    acts_a = np.array(acts, dtype=np.int64).reshape(-1, 3)
    goals = []
    for g in st.goal:
        row = [float(GOAL_KIND_CODES.get(g.kind, 3)), float(idx.get(int(g.src), -1)), float(g.key), 0.0, 0.0] + [0.0] * DMAX
        if isinstance(g.target, tuple):
            row[4] = float(min(len(g.target), DMAX))
            for j, x in enumerate(g.target[:DMAX]):
                row[5 + j] = float(x)
        elif g.dst_is_entity:
            row[3] = float(idx.get(int(g.target), -1))
        else:
            row[3] = float(g.target)
        goals.append(row)
    goals_a = np.array(goals, dtype=np.float64).reshape(-1, 5 + DMAX)
    prompt = np.asarray(st.prompt_tokens, dtype=np.int64)
    gs = -1 if st.goal_satisfied is None else int(bool(st.goal_satisfied))
    nargs = max([len(a.args) for a in st.available_actions] + [0])
    flags = np.array([gs, nargs], dtype=np.int64)
    return ids, focal, disc_a, cont_a, np.asarray(dims, dtype=np.int64), edges_a, acts_a, goals_a, prompt, flags


def action_row(st, act) -> int:
    """Index of `act` in `st.available_actions` (or -1)."""
    for i, a in enumerate(st.available_actions):
        if int(a.act_id) == int(act.act_id) and tuple(int(x) for x in a.args) == tuple(int(x) for x in act.args):
            return i
    return -1


def decode_action(st, row: int):
    return st.available_actions[int(row)]


def encode_story(edges) -> np.ndarray:
    return np.asarray([(int(s), int(r), int(d)) for s, r, d in edges], dtype=np.int64).reshape(-1, 3)
