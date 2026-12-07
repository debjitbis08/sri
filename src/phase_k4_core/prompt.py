"""Ordered cross-situational prompt-to-referent grounding (spec §3.2): statistics, spans and the tabular grounder.

A prompt is an opaque int64 token sequence p = (tau_0, ..., tau_{L-1}); a scene offers candidate referents i with
attribute codes F(i) and cardinal neighbours N(i). Learning is cross-situational: after a terminal interaction the
posterior over the referent is the chosen candidate (rewarded) or uniform over the others (unrewarded).

Shared statistics (both backends, read-only while weights are frozen):
  informativeness  g(tau) = clip(1 - H_emp(F_int | tau) / H_max, 0.05, 1): the empirical entropy of the referent's
                   attribute set (its full attribute-code hash) over the episodes containing tau, H_max = log of the
                   number of distinct referent attribute sets seen
  pivot gate       rho(tau) = clip((P(nb | tau) - P(nb)) / (1 - P(nb)), 0, 1) * (1 - g(tau))
                   (nb = the referent has a neighbouring candidate; a relational token lifts it and is uninformative
                   about the referent's own attributes)
  ordered spans    c_pre(k) = (1 - rho_k) prod_{m<k} (1 - rho_m),  c_post(k) = (1 - rho_k) (1 - prod_{m<k} (1 - rho_m)),
                   rho_tot = 1 - prod_m (1 - rho_m)
Tabular grounder (symbolic_tabular_planner_baseline, 0 neural parameters): float32 LLR[T_CAP, P_CAP] from soft
role-weighted co-occurrence counts, and a 2-state direction score dir_llr comparing (pre -> self, post -> neighbour)
with (post -> self, pre -> neighbour):
  S_tab(p, i) = sum_k c_tgt(k) g_k LLR[tau_k, F(i)] + rho_tot max_{j in N(i)} sum_k c_anc(k) g_k LLR[tau_k, F(j)],
  with LLR[tau, F(i)] = max(0, max_{f in F(i)} LLR[tau, f]) (each token aligned to its best attribute code, the
  Viterbi form of IBM Model 1: an unseen colour / shape combination is not penalized by the cross terms).
No token position, token identity or attribute key is hard-coded; tokens and codes are table slots.
"""

from __future__ import annotations

import numpy as np

from .state import L_MAX, P_CAP, PAIR_CAP, T_CAP

ALPHA = 0.5
G_MIN = 0.05
SET_CAP = 64  # referent attribute-set slots (entropy of the referent given a token)
DIR_EPS = 1e-6


def _hb(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


class PromptStats:
    def __init__(self) -> None:
        self.tok_key = np.zeros(T_CAP, dtype=np.int64)  # token id per slot (0 = empty)
        self.tok_cnt = np.zeros((T_CAP, 3))  # (prompts containing tau, rewarded nb count, rewarded prompts)
        self.at_key = np.zeros(P_CAP, dtype=np.int64)  # attribute code per slot
        self.n_tf = np.zeros((T_CAP, P_CAP), dtype=np.float32)  # soft role-weighted co-occurrence counts
        self.n_f = np.zeros(P_CAP)  # base rate: soft count of candidates carrying f (per episode, normalized)
        self.glob = np.zeros(3)  # (episodes, rewarded referent-has-neighbour count, rewarded episodes)
        self.set_key = np.zeros(SET_CAP, dtype=np.int64)  # referent attribute-set hash per slot
        self.n_ts = np.zeros((T_CAP, SET_CAP), dtype=np.float32)  # soft (token, referent attribute set) counts
        self.dir_llr = np.zeros(2)
        self.version = np.zeros(1, dtype=np.int64)

    # ------------------------------------------------------------------ slots
    def tok_slots(self, toks: np.ndarray, create: bool) -> np.ndarray:
        out = np.full(toks.size, -1, dtype=np.int64)
        for i, t in enumerate(toks.tolist()):
            hit = np.flatnonzero(self.tok_key == t)
            if hit.size:
                out[i] = int(hit[0])
            elif create:
                free = np.flatnonzero(self.tok_key == 0)
                if free.size:
                    j = int(free[0])
                    self.tok_key[j] = t
                    out[i] = j
        return out

    def at_slots(self, codes: np.ndarray, create: bool) -> np.ndarray:
        out = np.full(codes.size, -1, dtype=np.int64)
        for i, c in enumerate(codes.tolist()):
            if c == 0:
                continue
            hit = np.flatnonzero(self.at_key == c)
            if hit.size:
                out[i] = int(hit[0])
            elif create:
                free = np.flatnonzero(self.at_key == 0)
                if free.size:
                    j = int(free[0])
                    self.at_key[j] = c
                    out[i] = j
        return out

    # ------------------------------------------------------------------ informativeness and pivot gates
    def g_of(self, slots: np.ndarray) -> np.ndarray:
        g = np.ones(slots.size)
        act = self.set_key != 0
        nset = int(act.sum())
        hmax = float(np.log(max(nset, 2)))
        for i, j in enumerate(slots.tolist()):
            if j < 0 or self.tok_cnt[j, 0] <= 0:
                continue
            row = self.n_ts[j].astype(np.float64)
            tot = float(row.sum())
            if tot <= 0:
                g[i] = G_MIN
                continue
            if nset >= 2:
                ra = row[act] + 0.25
                q = ra / float(ra.sum())
            else:
                q = row[row > 0] / tot
            h = float(-(q * np.log(q)).sum())
            g[i] = float(np.clip(1.0 - h / hmax, G_MIN, 1.0))
        return g

    def rho_of(self, slots: np.ndarray, g: np.ndarray) -> np.ndarray:
        rho = np.zeros(slots.size)
        ne, nnb = float(self.glob[2]), float(self.glob[1])
        if ne <= 0:
            return rho
        pnb = (nnb + ALPHA) / (ne + 2 * ALPHA)
        for i, j in enumerate(slots.tolist()):
            if j < 0 or self.tok_cnt[j, 2] <= 0:
                continue
            pt = (float(self.tok_cnt[j, 1]) + ALPHA) / (float(self.tok_cnt[j, 2]) + 2 * ALPHA)
            lift = (pt - pnb) / max(1.0 - pnb, 1e-9)
            rho[i] = float(np.clip(lift, 0.0, 1.0)) * (1.0 - float(g[i]))
        return rho

    def _raw_spans(self, toks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        toks = np.asarray(toks, dtype=np.int64)[:L_MAX]
        slots = self.tok_slots(toks, create=False)
        g = self.g_of(slots)
        rho = self.rho_of(slots, g)
        # A pivot separates two descriptive spans. Discount accidental neighbour
        # correlations at positions without a more informative token on both sides.
        if g.size:
            before = np.maximum.accumulate(np.r_[0.0, g[:-1]])
            after = np.maximum.accumulate(np.r_[0.0, g[:0:-1]])[::-1]
            rho = np.where((g < before) & (g < after), rho, 0.0)
        rho_s = np.where(rho > 0.25, np.clip(1.8 * rho, 0.0, 0.96), rho)
        keep = np.cumprod(np.concatenate([[1.0], 1.0 - rho_s[:-1]])) if rho_s.size else np.zeros(0)
        c_pre = (1.0 - rho_s) * keep
        c_post = (1.0 - rho_s) * (1.0 - keep)
        rho_tot = float(1.0 - np.prod(1.0 - rho_s)) if rho_s.size else 0.0
        return slots, c_pre, c_post, g, rho_tot

    def spans(self, toks: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """(token slots[L], w[3, L] = (c_tgt, c_anc, g), rho_tot) of a prompt (no new slots)."""
        slots, c_pre, c_post, g, rho_tot = self._raw_spans(toks)
        if g.size == 0:
            return slots, np.zeros((3, 0)), 0.0
        if rho_tot > 0.25:
            ct, ca = self.roles(np.stack([c_pre, c_post]))
        else:
            ct, ca = c_pre + c_post, np.zeros_like(c_pre)
        return slots, np.stack([ct, ca, g]), rho_tot

    def roles(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(c_tgt, c_anc) from the learned direction score (equal mixture while undecided)."""
        d = float(self.dir_llr[0] - self.dir_llr[1])
        if d > DIR_EPS:
            return w[0], w[1]
        if d < -DIR_EPS:
            return w[1], w[0]
        m = 0.5 * (w[0] + w[1])
        return m, m

    # ------------------------------------------------------------------ tabular LLR grounder
    def llr(self) -> np.ndarray:
        ne = float(self.glob[0])
        n = self.tok_cnt[:, 0][:, None]
        p = (self.n_tf.astype(np.float64) + ALPHA) / (n + 2 * ALPHA)
        b = (self.n_f + ALPHA) / (ne + 2 * ALPHA)
        out = np.log(p) - np.log(b)[None, :]
        out[self.tok_key == 0] = 0.0
        out[:, self.at_key == 0] = 0.0
        out[self.tok_cnt[:, 0] <= 0] = 0.0
        return out.astype(np.float32)

    def _cand_llr(self, L: np.ndarray, slots: np.ndarray, pairs: np.ndarray) -> np.ndarray:
        """LLR[tau_k, F(i)] = max(0, max over the candidate's attribute codes) for every token: [n, L]."""
        n = pairs.shape[0]
        out = np.zeros((n, slots.size))
        for i in range(n):
            fs = self.at_slots(pairs[i][pairs[i] != 0], create=False)
            fs = fs[fs >= 0]
            if fs.size == 0:
                continue
            ok = slots >= 0
            out[i, ok] = np.maximum(L[slots[ok]][:, fs].max(axis=1), 0.0)
        return out

    def tab_scores(self, toks: np.ndarray, pairs: np.ndarray, adj: np.ndarray, d_override: int = -1) -> np.ndarray:
        slots, c_pre, c_post, g, rho_tot = self._raw_spans(toks)
        if pairs.shape[0] == 0 or slots.size == 0:
            return np.zeros(pairs.shape[0])
        if d_override == 0:
            ct, ca = c_pre, c_post
        elif d_override == 1:
            ct, ca = c_post, c_pre
        elif rho_tot > 0.25:
            ct, ca = self.roles(np.stack([c_pre, c_post]))
        else:
            ct, ca = c_pre + c_post, np.zeros_like(c_pre)
        CL = self._cand_llr(self.llr(), slots, pairs)
        s_self = CL @ (ct * g)
        s_anc = CL @ (ca * g)
        nb = np.where(adj > 0, s_anc[None, :], -1e30)
        has = (adj > 0).any(axis=1)
        return s_self + (rho_tot * np.where(has, nb.max(axis=1) + 0.1, 0.0) if rho_tot > 0.25 else 0.0)

    # ------------------------------------------------------------------ cross-situational update
    def update(self, toks: np.ndarray, pairs: np.ndarray, adj: np.ndarray, chosen: int, reward: int) -> None:
        """Soft update from one terminal interaction (only while weights are not frozen)."""
        toks = np.asarray(toks, dtype=np.int64)[:L_MAX]
        n = pairs.shape[0]
        if n == 0 or toks.size == 0:
            return
        post = np.zeros(n)
        if reward:
            post[chosen] = 1.0
        elif n > 1:
            post[:] = 1.0 / (n - 1)
            post[chosen] = 0.0
        else:
            return
        # direction evidence first (with the statistics before this episode)
        L0 = self.llr()
        slots0, w0, rho0 = self.spans(toks)
        if rho0 > 0.25 and n > 1:
            for d in (0, 1):
                s = self.tab_scores(toks, pairs, adj, d_override=d)
                z = s - s.max()
                pr = np.exp(z) / np.exp(z).sum()
                if reward:
                    self.dir_llr[d] += float(np.log(max(pr[chosen], 1e-9)))
                else:
                    self.dir_llr[d] += float(np.log(max(1.0 - pr[chosen], 1e-9)))
        slots = self.tok_slots(np.unique(toks), create=True)
        has_nb = (adj > 0).any(axis=1).astype(np.float64)
        self.glob[0] += 1.0
        if reward:
            self.glob[1] += float(has_nb[chosen])
            self.glob[2] += 1.0
        sl_all = self.tok_slots(toks, create=False)
        if rho0 > 0.25 and w0.shape[1] == toks.size:
            ct, ca = w0[0], w0[1]
        else:  # no relational pivot: every token describes the referent itself
            ct, ca = np.ones(toks.size), np.zeros(toks.size)
        anc = np.zeros(n)
        for i in range(n):
            nbs = np.flatnonzero(adj[i] > 0)
            if nbs.size:
                anc[nbs] += post[i] / nbs.size
        fsl = [self.at_slots(pairs[i][pairs[i] != 0], create=True) for i in range(n)]
        sset = np.full(n, -1, dtype=np.int64)
        for i in range(n):
            nz = np.sort(pairs[i][pairs[i] != 0])
            hkey = int(np.bitwise_xor.reduce(nz * 0x9E3779B1 + np.arange(nz.size))) if nz.size else 0
            hkey = hkey if hkey != 0 else 1
            hit = np.flatnonzero(self.set_key == hkey)
            if hit.size:
                sset[i] = int(hit[0])
            else:
                free = np.flatnonzero(self.set_key == 0)
                if free.size:
                    sset[i] = int(free[0])
                    self.set_key[sset[i]] = hkey
        for i in range(n):
            fs = fsl[i][fsl[i] >= 0]
            if fs.size:
                self.n_f[fs] += 1.0 / n
        for j in np.unique(slots[slots >= 0]).tolist():
            self.tok_cnt[j, 0] += 1.0
            ks = np.flatnonzero(sl_all == j)
            wt = float(ct[ks].max()) if ks.size else 1.0
            wa = float(ca[ks].max()) if ks.size else 0.0
            if reward:
                self.tok_cnt[j, 1] += float(has_nb[chosen])
                self.tok_cnt[j, 2] += 1.0
                if sset[chosen] >= 0 and wt > 0:
                    self.n_ts[j, sset[chosen]] += np.float32(wt)
            for i in range(n):
                fs = fsl[i][fsl[i] >= 0]
                if fs.size == 0:
                    continue
                inc = wt * post[i] + wa * anc[i]
                if inc > 0:
                    self.n_tf[j, fs] += np.float32(inc)
        if rho0 <= 0.25 and n > 1:
            sl1, cp1, cq1, g1, rho1 = self._raw_spans(toks)
            if rho1 > 0.25 and sl1.size:
                CL0 = self._cand_llr(L0, sl1, pairs)
                has_a = (adj > 0).any(axis=1)
                for d in (0, 1):
                    ct1, ca1 = (cp1, cq1) if d == 0 else (cq1, cp1)
                    s_self = CL0 @ (ct1 * g1)
                    s_anc = CL0 @ (ca1 * g1)
                    nb = np.where(adj > 0, s_anc[None, :], -1e30)
                    sc1 = s_self + rho1 * np.where(has_a, nb.max(axis=1), 0.0)
                    z = sc1 - sc1.max()
                    pr = np.exp(z) / np.exp(z).sum()
                    if reward:
                        self.dir_llr[d] += float(np.log(max(pr[chosen], 1e-9)))
                    else:
                        self.dir_llr[d] += float(np.log(max(1.0 - pr[chosen], 1e-9)))
        self.version[0] += 1

    def arrays(self) -> list[np.ndarray]:
        return [self.tok_key, self.tok_cnt, self.at_key, self.n_tf, self.n_f, self.glob, self.dir_llr, self.set_key,
                self.n_ts]


def pad_pairs(pairs: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, PAIR_CAP), dtype=np.int64)
    k = min(n, pairs.shape[0])
    out[:k] = pairs[:k]
    return out
