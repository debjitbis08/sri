"""Fixed-order flattening of the whole resumable learner state into numeric arrays (and back).

Order is part of the PI03 format. Saved at episode boundaries; derived caches are rebuilt on load.
"""

from __future__ import annotations

import numpy as np
import torch

from .effects import DescriptorTable
from .state import ACT_MAX, EGO_MAX, A_MAX, IntTable, Scope

N_SCOPE_META = 6


def _t2n(t: torch.Tensor) -> np.ndarray:
    return t.detach().numpy().astype(np.float32).copy()


def export_arrays(ag) -> list[np.ndarray]:
    c = ag.core
    out: list[np.ndarray] = []
    # 0: identity / config vector
    cfgv = np.asarray([ag.cfg.seed, ag.cfg.backend, ag.cfg.freeze_weights, ag.cfg.enable_v1, ag.cfg.enable_v2,
                       ag.cfg.enable_skills, ag.cfg.enable_confirm, ag.cfg.enable_transport], dtype=np.int64)
    out.append(cfgv)
    # core parameters, EWC anchors, empirical Fisher (accumulated and pending), calibration
    n_par = len(c.params)
    out.append(np.asarray([n_par, c.fisher_n, c.steps], dtype=np.int64))
    for i in range(n_par):
        out += [_t2n(c.params[i]), _t2n(c.anchor[i]), _t2n(c.fisher[i]), _t2n(c.fisher_acc[i])]
    out += [c.temp.copy(), c.corr.copy(), c.lap_prec.copy()]
    # effect bank
    b = ag.bank
    out += [np.asarray([b.nk, b.ns], dtype=np.int64), b.kap, b.slot, b.mv, b.raw, b.amask, b.cvmask, b.vmap, b.cvkey,
            b.cvnew, b.cvdel, b.cvdel_ok, b.eops, b.cvctx_key, b.cvctx_del, b.cvctx_ok]
    # scopes
    out.append(np.asarray([len(ag.scopes), -1 if ag.scope is None else ag.scope.index], dtype=np.int64))
    for i, sc in enumerate(ag.scopes):
        out.append(np.asarray([sc.sig, sc.index, sc.n_episodes, sc.cv_used, sc.bbox_set, 0], dtype=np.int64))
        out += [sc.acts.to_array(), sc.act_arity, sc.attrs.to_array(), sc.rels.to_array(), sc.fibers.to_array(),
                sc.fiber_off, sc.fiber_dim, sc.protos.to_array(), sc.egos.to_array(), sc.kin, sc.kin_bad, sc.kin_try,
                sc.rel_multi, sc.bbox, sc.face_hint]
        dt = ag.dtabs[i]
        out += [np.asarray([dt.n], dtype=np.int64), dt.rows, ag.htabs[i].to_array(), ag.hcode_k[i], ag.hcode_ng[i],
                ag.ego_rows[i]]
    # slot structure, sample memory, novelty, latents, library
    out += [ag.parents, ag.explained]
    out += [np.asarray([ag.m_n, ag.m_clock, ag.nov_n], dtype=np.int64), ag.m_k, ag.m_fired, ag.m_t, ag.m_bits, ag.m_pu,
            ag.m_pv, ag.m_nu, ag.m_nv, ag.m_hv, ag.m_cens, ag.nov_key, ag.nov_cnt]
    out += [np.asarray([ag.latents.n], dtype=np.int64), ag.latents.rows]
    lib = ag.library
    out += [np.asarray([lib.n], dtype=np.int64), lib.code, lib.nrows, lib.meta, ag.sk_rows]
    # relational module
    rm = ag.rel
    out += [rm.rels.to_array(), rm.paths, np.asarray([rm.steps], dtype=np.int64), rm.anchors]
    # counters, calibration log, PRNG counter
    out += [ag.stats, ag.calib, ag.rng_ctr, np.asarray([ag.planner.expansions], dtype=np.int64)]
    out += [ag.rw_X, ag.rw_y, ag.rw_n]
    return out


def import_arrays(ag, arrs: list[np.ndarray]) -> None:
    it = iter(arrs)
    nxt = it.__next__
    cfgv = nxt()
    ag.cfg.seed = int(cfgv[0])  # the checkpoint carries its learner identity
    c = ag.core
    n_par, c.fisher_n, c.steps = (int(x) for x in nxt())
    with torch.no_grad():
        for i in range(n_par):
            c.params[i].copy_(torch.as_tensor(nxt()))
            c.anchor[i] = torch.as_tensor(nxt()).clone()
            c.fisher[i] = torch.as_tensor(nxt()).clone()
            c.fisher_acc[i] = torch.as_tensor(nxt()).clone()
    c.temp, c.corr, c.lap_prec = nxt(), nxt(), nxt()
    c.invalidate()
    b = ag.bank
    b.nk, b.ns = (int(x) for x in nxt())
    b.kap, b.slot, b.mv, b.raw, b.amask, b.cvmask = nxt(), nxt(), nxt(), nxt(), nxt(), nxt()
    b.vmap, b.cvkey, b.cvnew, b.cvdel, b.cvdel_ok, b.eops = nxt(), nxt(), nxt(), nxt(), nxt(), nxt()
    b.cvctx_key, b.cvctx_del, b.cvctx_ok = nxt(), nxt(), nxt()
    n_sc, cur = (int(x) for x in nxt())
    ag.scopes, ag.dtabs, ag.htabs, ag.hcode_k, ag.hcode_ng, ag.ego_rows = [], [], [], [], [], []
    for _ in range(n_sc):
        meta = nxt()
        sc = Scope(int(meta[0]), int(meta[1]))
        sc.n_episodes, sc.cv_used, sc.bbox_set = int(meta[2]), int(meta[3]), int(meta[4])
        sc.acts = IntTable.from_array(nxt())
        sc.act_arity = nxt()
        sc.attrs, sc.rels, sc.fibers = IntTable.from_array(nxt()), IntTable.from_array(nxt()), IntTable.from_array(nxt())
        sc.fiber_off, sc.fiber_dim = nxt(), nxt()
        sc.protos, sc.egos = IntTable.from_array(nxt()), IntTable.from_array(nxt())
        sc.kin, sc.kin_bad, sc.kin_try, sc.rel_multi, sc.bbox, sc.face_hint = nxt(), nxt(), nxt(), nxt(), nxt(), nxt()
        ag.scopes.append(sc)
        dt = DescriptorTable()
        dt.n = int(nxt()[0])
        dt.rows = nxt()
        ag.dtabs.append(dt)
        ag.htabs.append(IntTable.from_array(nxt()))
        ag.hcode_k.append(nxt())
        ag.hcode_ng.append(nxt())
        ag.ego_rows.append(nxt())
    if cur >= 0:
        ag._set_scope(cur)
    ag.parents, ag.explained = nxt(), nxt()
    ag.m_n, ag.m_clock, ag.nov_n = (int(x) for x in nxt())
    ag.m_k, ag.m_fired, ag.m_t, ag.m_bits, ag.m_pu, ag.m_pv = nxt(), nxt(), nxt(), nxt(), nxt(), nxt()
    ag.m_nu, ag.m_nv, ag.m_hv, ag.m_cens, ag.nov_key, ag.nov_cnt = nxt(), nxt(), nxt(), nxt(), nxt(), nxt()
    ag.latents.n = int(nxt()[0])
    ag.latents.rows = nxt()
    lib = ag.library
    lib.n = int(nxt()[0])
    lib.code, lib.nrows, lib.meta, ag.sk_rows = nxt(), nxt(), nxt(), nxt()
    rm = ag.rel
    rm.rels = IntTable.from_array(nxt())
    rm.paths = nxt()
    rm.steps = int(nxt()[0])
    rm.anchors = nxt()
    ag.stats, ag.calib, ag.rng_ctr = nxt(), nxt(), nxt()
    ag.planner.expansions = int(nxt()[0])
    ag.rw_X, ag.rw_y, ag.rw_n = nxt(), nxt(), nxt()
    ag._loco_key = None
    ag._smask_key = None
    assert ACT_MAX and EGO_MAX and A_MAX


def inference_bytes(arrs: list[np.ndarray], n_par: int) -> int:
    """Bytes of the inference-only subset (parameters, bank, scopes, tables; excludes anchors, Fisher,
    sample memory, novelty counts and logs)."""
    total = sum(int(a.nbytes) for a in arrs)
    drop = 0
    base = 2
    for i in range(n_par):
        drop += sum(int(arrs[base + 4 * i + j].nbytes) for j in (1, 2, 3))
    return total - drop
