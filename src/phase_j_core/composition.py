"""Role C: relational composition.

(a) Observed scene graphs: exact Boolean / max-product witness composition over present entities,
    (R1 o R2)[u, w] = max_v R1[u, v] * R2[v, w]  (used for V1 path predicates and audits).
(b) Latent relational graphs (CLUTRR): hop-by-hop query propagation h_{t+1} = sNorm(h_t M_{r_t}) with
    M_r = sum_h a_{r,h} B_h on the shared Role A basis (reverse hops use M_r^T), trained directly with a
    multi-hop path loss (Guu et al. 2015). The MLP backend uses a learned message function instead.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .relcore import REL_CAP, snorm_np, snorm_t
from .state import IntTable

N_ANCH = 8
MAX_HOPS = 8


def bool_compose(R1: np.ndarray, R2: np.ndarray) -> np.ndarray:
    """Max-product (Boolean for 0/1 inputs) composition of two relation matrices."""
    return np.max(R1[:, :, None] * R2[None, :, :], axis=1)


def shortest_path(edges: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Shortest oriented path as rows (rel_slot, forward_flag); empty array if none."""
    if edges.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int64)
    nodes = np.unique(np.concatenate([edges[:, 0], edges[:, 2], np.array([src, dst])]))
    n = nodes.size
    s_i = np.searchsorted(nodes, edges[:, 0])
    d_i = np.searchsorted(nodes, edges[:, 2])
    a, b = int(np.searchsorted(nodes, src)), int(np.searchsorted(nodes, dst))
    prev = np.full(n, -1, dtype=np.int64)
    prev_e = np.full(n, -1, dtype=np.int64)
    prev_f = np.zeros(n, dtype=np.int64)
    seen = np.zeros(n, dtype=bool)
    seen[a] = True
    frontier = [a]
    while frontier and not seen[b]:
        nxt = []
        for u in frontier:
            for e in np.flatnonzero(s_i == u).tolist():
                v = int(d_i[e])
                if not seen[v]:
                    seen[v], prev[v], prev_e[v], prev_f[v] = True, u, e, 1
                    nxt.append(v)
            for e in np.flatnonzero(d_i == u).tolist():
                v = int(s_i[e])
                if not seen[v]:
                    seen[v], prev[v], prev_e[v], prev_f[v] = True, u, e, 0
                    nxt.append(v)
        frontier = nxt
    if not seen[b] or a == b:
        return np.zeros((0, 2), dtype=np.int64)
    out = []
    v = b
    while v != a:
        out.append((int(edges[prev_e[v], 1]), int(prev_f[v])))
        v = int(prev[v])
    return np.asarray(out[::-1], dtype=np.int64)


class RelationalModule:
    """Stores story paths and trains / queries the relation operators on the core's basis."""

    def __init__(self, core, seed: int) -> None:
        self.core = core
        self.rels = IntTable()
        g = torch.Generator().manual_seed(int(seed) + 777)
        a = torch.randn(N_ANCH, core.p.d, generator=g)
        self.anchors = (a / a.norm(dim=-1, keepdim=True)).numpy().astype(np.float32)
        self.paths = np.zeros((0, MAX_HOPS * 2 + 2), dtype=np.int64)  # [len, target, (rel, fwd) * MAX_HOPS]
        self.steps = 0

    def _slot(self, raw: int, *, add: bool) -> int:
        j = self.rels.add(raw) if add else self.rels.find(raw)
        return j if j < REL_CAP else -1

    def observe(self, story: np.ndarray, src: int, dst: int, target_raw: int) -> None:
        st = story.copy()
        st[:, 1] = [self._slot(int(r), add=True) for r in story[:, 1].tolist()]
        tgt = self._slot(int(target_raw), add=True)
        p = shortest_path(st, src, dst)
        if p.shape[0] == 0 or p.shape[0] > MAX_HOPS or tgt < 0:
            return
        row = np.full(MAX_HOPS * 2 + 2, -1, dtype=np.int64)
        row[0], row[1] = p.shape[0], tgt
        row[2 : 2 + 2 * p.shape[0]] = p.reshape(-1)
        self.paths = np.vstack([self.paths, row[None, :]])

    # ------------------------------------------------------------------ training
    def _rel_mats_t(self) -> torch.Tensor:
        P = self.core.p
        if P.backend == 0:
            return torch.einsum("rh,hij->rij", P.A_rel, P.B)
        return P.rel_emb

    def _propagate_t(self, paths: np.ndarray) -> torch.Tensor:
        P = self.core.p
        B = paths.shape[0]
        anch = torch.as_tensor(self.anchors)
        L = int(paths[0, 0])
        if P.backend == 0:
            M = self._rel_mats_t()
            h = anch.unsqueeze(0).expand(B, -1, -1)
            for t in range(L):
                r = torch.as_tensor(paths[:, 2 + 2 * t], dtype=torch.long)
                fw = torch.as_tensor(paths[:, 3 + 2 * t], dtype=torch.float32)[:, None, None]
                Ms = M[r]
                Me = fw * Ms + (1 - fw) * Ms.transpose(-1, -2)
                h = snorm_t(torch.bmm(h, Me))
            return h
        E = P.rel_emb
        h = anch[:1].expand(B, -1)
        for t in range(L):
            r = torch.as_tensor(paths[:, 2 + 2 * t], dtype=torch.long)
            sgn = torch.as_tensor(paths[:, 3 + 2 * t], dtype=torch.float32)[:, None] * 2 - 1
            h = snorm_t(F.gelu(torch.cat([h, E[r] * sgn], dim=-1) @ P.M1) @ P.M2)
        return h

    def _targets_t(self) -> torch.Tensor:
        P = self.core.p
        nr = self.rels.n
        anch = torch.as_tensor(self.anchors)
        if P.backend == 0:
            M = self._rel_mats_t()[:nr]
            return snorm_t(torch.einsum("ad,rde->rae", anch, M))
        E = P.rel_emb[:nr]
        h0 = anch[:1].expand(nr, -1)
        return snorm_t(F.gelu(torch.cat([h0, E], dim=-1) @ P.M1) @ P.M2).unsqueeze(1)

    def train(self, *, steps: int, lr: float, rng: np.random.Generator) -> tuple[int, float]:
        if self.core.frozen or self.paths.shape[0] == 0:
            return 0, float("nan")
        P = self.core.p
        if P.backend == 0:
            params = [P.A_rel, P.B]
        else:
            params = [P.rel_emb, P.M1, P.M2]
        pidx = [next(i for i, q in enumerate(self.core.params) if q is t) for t in params]
        opt = torch.optim.Adam(params, lr=lr)
        lens = np.unique(self.paths[:, 0])
        last = 0.0
        for _ in range(int(steps)):
            opt.zero_grad()
            loss = torch.zeros(())
            tg = self._targets_t()
            for L in lens.tolist():
                idx = np.flatnonzero(self.paths[:, 0] == L)
                if idx.size > 256:
                    idx = rng.choice(idx, size=256, replace=False)
                pp = self.paths[idx]
                h = self._propagate_t(pp)
                if P.backend == 0:
                    logits = torch.einsum("bad,rad->br", h, tg) * (8.0 / N_ANCH)
                else:
                    logits = torch.einsum("bd,rd->br", h, tg[:, 0]) * 8.0
                loss = loss + F.cross_entropy(logits, torch.as_tensor(pp[:, 1], dtype=torch.long))
            loss = loss / float(len(lens))
            loss.backward()
            for i, t in zip(pidx, params):
                if t.grad is not None:
                    self.core.fisher_acc[i] += t.grad.detach() ** 2
            self.core.fisher_n += 1
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            last = float(loss.item())
            self.steps += 1
        self.core.invalidate()
        self.core.snapshot_anchor()
        return int(steps), last

    # ------------------------------------------------------------------ inference
    def predict(self, story: np.ndarray, src: int, dst: int, cand_raw: np.ndarray) -> int:
        st = story.copy()
        st[:, 1] = [self._slot(int(r), add=False) for r in story[:, 1].tolist()]
        st = st[st[:, 1] >= 0]
        p = shortest_path(st, src, dst)
        cands = np.array([self._slot(int(r), add=False) for r in cand_raw.tolist()], dtype=np.int64)
        if p.shape[0] == 0 or p.shape[0] > MAX_HOPS or not np.any(cands >= 0):
            return int(cand_raw[0])
        row = np.full((1, MAX_HOPS * 2 + 2), -1, dtype=np.int64)
        row[0, 0] = p.shape[0]
        row[0, 2 : 2 + 2 * p.shape[0]] = p.reshape(-1)
        with torch.no_grad():
            h = self._propagate_t(row)[0].numpy()
            tg = self._targets_t().numpy()
        sc = np.full(cands.size, -1e9)
        for i, c in enumerate(cands.tolist()):
            if c >= 0:
                sc[i] = float(np.sum(h * tg[c])) if h.ndim == 2 else float(np.sum(h * tg[c, 0]))
        return int(cand_raw[int(np.argmax(sc))])

    def converse_error(self) -> float | None:
        """Mean over relations of min_{r'} ||M_{r'} - M_r^T||_F / ||M_r||_F (bilinear backend only)."""
        if self.core.p.backend != 0 or self.rels.n < 2:
            return None
        with torch.no_grad():
            M = self._rel_mats_t()[: self.rels.n].numpy()
        errs = []
        for r in range(M.shape[0]):
            nr = float(np.linalg.norm(M[r])) + 1e-12
            e = [float(np.linalg.norm(M[q] - M[r].T)) / nr for q in range(M.shape[0]) if q != r]
            errs.append(min(e))
        return float(np.mean(errs))


__all__ = ["RelationalModule", "bool_compose", "shortest_path", "snorm_np", "math"]
