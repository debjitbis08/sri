"""V1 / V2 precondition gating, the conjugate Beta-Binomial setter rule and single-pass O(T) HER slicing (spec §3.3).

Interaction contexts. A context is (scope, raw action a, partner prototype hash pi): an action applied to one partner
entity (the entity at the action's locus for arity-1 actions in coordinate scopes, the named partner for arity-2
actions). Each context keeps fixed-width attempt rows (outcome y in {0, 1}, carried prototype hash, carry flag, step,
the hashes of up to N_ST other stateful entities, and the bitmask of IDENTIFIED setters executed earlier in the
episode) and its learned primary effect (type, resulting partner hash). Nothing here knows what a key or a door is.

V1 (observable) guards over g in {carry_proto == p, carry < 0, ent_st[m] == h}:
  p+(g) = (n+,g + 1) / (n+,g + n-,g + 2),  p+(not g) = (n+,not g + 1) / (n+,not g + n-,not g + 2),  recall = n+,g / n+
  and the minimal guard with p+(g) >= 0.85, recall >= 0.90 and p+(g) - p+(not g) >= 0.50 is selected.
V2 (latent) setters: states UNRESOLVED 0, PROVISIONAL 1, IDENTIFIED 2, CONFOUNDED 3. A candidate c (a non-locomotion
context executed before a success of an unexplained bimodal target) collects at most one outcome per episode from the
first target attempt at t >= t_ref(c): isolated active trials (k1, n1) and matched-delay controls (k0, n0), scored by
  ln BF10 = ln 2 + ln B(a, b) - ln B(k1 + k0 + 1, n1 - k1 + n0 - k0 + 1)
            + ln sum_{m=a}^{N} C(N, m) B(k1 + m + 1, n1 - k1 + N - m + 1),   a = k0 + 1, b = n0 - k0 + 1, N = n0 + 1
(H1: theta1, theta0 iid Beta(1, 1) | theta1 > theta0 vs H0: theta1 = theta0 ~ Beta(1, 1)).
  IDENTIFIED  n1 >= 3, n0 >= 3, ln BF10 >= 2.50, k0 / n0 <= 0.25   (emits an OP_SET bit)
  CONFOUNDED  n0 >= 3, k0 / n0 > 0.40, ln BF10 < 1.00                (permanently excluded)
  UNRESOLVED  neither, after the available trials                   (no OP_SET)
Backward slice: one reverse pass over the episode with a single shared requirement tuple (carry, entity states, V2
bits, adjacency prototype); <= T iterations and O(T * NE_ACT) work whatever the number of salient events.
"""

from __future__ import annotations

import math

import numpy as np

from .align import interaction_channels
from .state import A_MAX, D_MAX, NE_ACT, PAIR_CAP, SCOPE_CAP, mix64

CTX_CAP = 128  # interaction contexts (all scopes)
ROW_CAP = 24  # attempt rows per context (ring)
N_ST = 6  # other stateful entity hashes per row
RC_Y, RC_CARRY, RC_CFLAG, RC_T, RC_BITS, RC_ST0 = range(6)
RC_W = RC_ST0 + N_ST
EF_NONE, EF_ACQUIRE, EF_DROP, EF_SET = range(4)
SET_CAP = 32  # V2 candidate rows
UNRESOLVED, PROVISIONAL, IDENTIFIED, CONFOUNDED = range(4)
B_PROBE = 4
MIN_TRIALS = 3
BF_ID = 2.50
BF_CONF = 1.00
K0_ID = 0.25
K0_CONF = 0.40
V1_PREC = 0.85
V1_RECALL = 0.90
V1_CONTRAST = 0.50
TREF_CAP = 8  # success steps kept per candidate (median)
V2_BITS = 8  # IDENTIFIED V2 preconditions carried in a search node (uint8)
G_CARRY_EQ, G_CARRY_NONE, G_ENT_EQ = range(3)
CI_CAP = 64  # canonical interaction rows (all bank entries)
PH_CAP = 256  # prototype hash -> attribute codes (for role similarity and Role A V1 rows)
(CI_ENT, CI_COL, CI_PH, CI_EFF, CI_RES, CI_GK, CI_GV, CI_LOC, CI_SCOL, CI_SPH, CI_RPASS, CI_PBLOCK) = range(12)
CI_W = 12


def _lbeta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def ln_bf10(k1: int, n1: int, k0: int, n0: int) -> float:
    """Exact conjugate Beta-Binomial log Bayes factor (finite-sum incomplete-Beta identity), O(n0) terms."""
    a, b, N = k0 + 1, n0 - k0 + 1, n0 + 1
    terms = [math.lgamma(N + 1) - math.lgamma(m + 1) - math.lgamma(N - m + 1) + _lbeta(k1 + m + 1, n1 - k1 + N - m + 1)
             for m in range(a, N + 1)]
    mx = max(terms)
    lse = mx + math.log(sum(math.exp(t - mx) for t in terms))
    return math.log(2.0) + _lbeta(a, b) - _lbeta(k1 + k0 + 1, n1 - k1 + n0 - k0 + 1) + lse


def setter_state(k1: int, n1: int, k0: int, n0: int, cur: int) -> int:
    """Deterministic state transition of a V2 candidate (CONFOUNDED is absorbing)."""
    if cur == CONFOUNDED:
        return CONFOUNDED
    bf = ln_bf10(k1, n1, k0, n0)
    if n1 >= MIN_TRIALS and n0 >= MIN_TRIALS and bf >= BF_ID and k0 <= K0_ID * n0:
        return IDENTIFIED
    if n0 >= MIN_TRIALS and k0 > K0_CONF * n0 and bf < BF_CONF:
        return CONFOUNDED
    return PROVISIONAL if cur == PROVISIONAL else UNRESOLVED


def lap(n_pos: int, n_neg: int) -> float:
    return (n_pos + 1.0) / (n_pos + n_neg + 2.0)


class Causal:
    """Persistent interaction contexts, V1 attempt rows and V2 setter rows (fixed-width numeric arrays)."""

    def __init__(self) -> None:
        self.cx_key = np.zeros(CTX_CAP, dtype=np.int64)
        self.cx_meta = np.zeros((CTX_CAP, 4), dtype=np.int64)  # (scope, raw action, partner hash, rows written)
        self.cx_eff = np.zeros((CTX_CAP, 4), dtype=np.int64)  # (effect type, result partner hash, n success, n fail)
        self.cx_rows = np.zeros((CTX_CAP, ROW_CAP, RC_W), dtype=np.int64)
        self.cx_n = np.zeros(1, dtype=np.int64)
        self.ov_eff = np.zeros((CTX_CAP, 4), dtype=np.int64)  # episode overlay (not persistent)
        self.st_meta = np.zeros((SET_CAP, 6), dtype=np.int64)  # (target ctx, cand scope, cand action, cand hash, state, bit)
        self.st_cnt = np.zeros((SET_CAP, 4), dtype=np.int64)  # (k1, n1, k0, n0)
        self.st_tref = np.zeros((SET_CAP, TREF_CAP), dtype=np.int64)  # success steps (ring), count in st_tn
        self.st_tn = np.zeros(SET_CAP, dtype=np.int64)
        self.st_n = np.zeros(1, dtype=np.int64)
        # canonical interaction model rows (entry, column, partner hash, effect, result hash, guard kind / hash,
        # locus column, setter column / partner hash, result passable (+1 / -1 / 0), partner blocking before)
        self.ci = np.zeros((CI_CAP, CI_W), dtype=np.int64)
        self.ci_n = np.zeros(1, dtype=np.int64)
        self.ph_key = np.zeros(PH_CAP, dtype=np.int64)
        self.ph_pairs = np.zeros((PH_CAP, PAIR_CAP), dtype=np.int64)
        self.ph_n = np.zeros(1, dtype=np.int64)
        # per scope: canonical (entry, column) of each raw interaction action, and the raw translation action whose
        # displacement gives its locus (scope-stable; resolved to a planner column through the current model)
        self.ix_ent = np.full(SCOPE_CAP, -1, dtype=np.int64)
        self.ix_col = np.full((SCOPE_CAP, A_MAX), -1, dtype=np.int64)
        self.loc_col = np.full((SCOPE_CAP, A_MAX), -1, dtype=np.int64)
        self.loc_rs = np.full((SCOPE_CAP, A_MAX), -1, dtype=np.int64)
        self.loc_off = np.zeros((SCOPE_CAP, A_MAX, D_MAX), dtype=np.int64)
        # interaction statistics behind J channels 3-5 (per scope, raw actions)
        self.j_en = np.zeros((SCOPE_CAP, A_MAX, A_MAX))  # ht: a's post-condition satisfied a requirement of b
        self.j_ex = np.zeros((SCOPE_CAP, A_MAX, A_MAX))  # hh: b undid a's partner-slot effect
        self.j_tt = np.zeros((SCOPE_CAP, A_MAX, A_MAX))  # tt: shared partner prototype
        self.j_n = np.zeros((SCOPE_CAP, A_MAX))
        self.version = np.zeros(1, dtype=np.int64)

    # ------------------------------------------------------------------ contexts
    @staticmethod
    def key(scope: int, a: int, ph: int) -> int:
        k = mix64(mix64(int(scope) * 131 + int(a) + 7) ^ int(ph))
        return k if k != 0 else 1

    def find(self, scope: int, a: int, ph: int) -> int:
        n = int(self.cx_n[0])
        hit = np.flatnonzero(self.cx_key[:n] == self.key(scope, a, ph))
        return int(hit[0]) if hit.size else -1

    def ensure(self, scope: int, a: int, ph: int) -> int:
        i = self.find(scope, a, ph)
        if i >= 0:
            return i
        n = int(self.cx_n[0])
        if n >= CTX_CAP:
            return -1
        self.cx_key[n] = self.key(scope, a, ph)
        self.cx_meta[n] = (scope, a, ph, 0)
        self.cx_eff[n] = (EF_NONE, 0, 0, 0)
        self.cx_n[0] = n + 1
        self.version[0] += 1
        return n

    def scope_contexts(self, scope: int) -> np.ndarray:
        n = int(self.cx_n[0])
        return np.flatnonzero(self.cx_meta[:n, 0] == scope)

    def record(self, i: int, y: int, carry_h: int, t: int, bits: int, states: np.ndarray, eff: int, res_h: int) -> None:
        """One attempt row (ring of ROW_CAP); effect summaries are committed separately (commit_overlay)."""
        w = int(self.cx_meta[i, 3])
        j = w % ROW_CAP
        row = np.zeros(RC_W, dtype=np.int64)
        row[RC_Y] = int(y)
        row[RC_CARRY] = int(carry_h)
        row[RC_CFLAG] = int(carry_h != 0)
        row[RC_T] = int(t)
        row[RC_BITS] = int(bits)
        k = min(states.size, N_ST)
        row[RC_ST0:RC_ST0 + k] = states[:k]
        self.cx_rows[i, j] = row
        self.cx_meta[i, 3] = w + 1
        self.version[0] += 1

    def rows(self, i: int) -> np.ndarray:
        n = min(int(self.cx_meta[i, 3]), ROW_CAP)
        return self.cx_rows[i, :n]

    # ------------------------------------------------------------------ V1 guard induction
    def v1_guard(self, i: int) -> tuple[int, int, float]:
        """(guard kind, guard value, precision) of the minimal V1 guard of a bimodal context, (-1, 0, 0) if none.

        Candidate guards are evaluated in a fixed order (carry equality, empty carry, entity-state equality) and the
        first one meeting precision >= 0.85, recall >= 0.90 and contrast >= 0.50 is minimal (one literal)."""
        R = self.rows(i)
        if R.shape[0] == 0:
            return -1, 0, 0.0
        y = R[:, RC_Y] > 0
        npos, nneg = int(y.sum()), int((~y).sum())
        if npos < 1 or nneg < 1:
            return -1, 0, 0.0
        cands: list[tuple[int, int, np.ndarray]] = []
        for h in np.unique(R[y, RC_CARRY]).tolist():
            if h != 0:
                cands.append((G_CARRY_EQ, int(h), R[:, RC_CARRY] == h))
        cands.append((G_CARRY_NONE, 0, R[:, RC_CFLAG] == 0))
        sts = R[y][:, RC_ST0:RC_ST0 + N_ST]
        for h in np.unique(sts[sts != 0]).tolist():
            cands.append((G_ENT_EQ, int(h), np.any(R[:, RC_ST0:RC_ST0 + N_ST] == h, axis=1)))
        ids = self.identified(i)
        hstar = self.success_carry(i) if ids.size else 0
        ctrl_neg = max([int(self.st_cnt[j, 3] - self.st_cnt[j, 2]) for j in ids.tolist()], default=0) if ids.size else 0
        for kind, val, g in cands:
            n_neg_g = int((~y & g).sum())
            if kind == G_CARRY_EQ and val == hstar and ctrl_neg > 0:
                n_neg_g = max(0, n_neg_g - ctrl_neg)
            pg = lap(int((y & g).sum()), n_neg_g)
            png = lap(int((y & ~g).sum()), int((~y & ~g).sum()))
            rec = (y & g).sum() / float(npos)
            if pg >= V1_PREC and rec >= V1_RECALL and pg - png >= V1_CONTRAST:
                return kind, val, pg
        return -1, 0, 0.0

    def counts(self, i: int) -> tuple[int, int]:
        """(successes, failures) including this episode's uncommitted overlay."""
        return int(self.cx_eff[i, 2] + self.ov_eff[i, 2]), int(self.cx_eff[i, 3] + self.ov_eff[i, 3])

    def effect(self, i: int) -> tuple[int, int]:
        """(effect type, result hash) of a context (this episode's overlay first)."""
        if int(self.ov_eff[i, 2]) > 0:
            return int(self.ov_eff[i, 0]), int(self.ov_eff[i, 1])
        return int(self.cx_eff[i, 0]), int(self.cx_eff[i, 1])

    def success_carry(self, i: int) -> int:
        """The carried prototype hash shared by every recorded success (0 if none or if they differ): a necessary
        observable condition the planner and the trial counting hold fixed (no V1 induction thresholds involved)."""
        R = self.rows(i)
        y = R[:, RC_Y] > 0
        if not y.any():
            return 0
        hs = np.unique(R[y, RC_CARRY])
        return int(hs[0]) if hs.size == 1 and int(hs[0]) != 0 else 0

    def outcome(self, i: int) -> int:
        """0 never succeeded, 1 always succeeded, 2 bimodal."""
        s, f = self.counts(i)
        if s == 0:
            return 0
        return 1 if f == 0 else 2

    def separable(self, i: int) -> bool:
        """Some observable guard holds on every recorded success and on no recorded failure: a single literal
        (carry equality, empty carry, entity-state equality) or the carried-prototype set of the successes (every
        success carried something, and no failure carried any prototype that ever succeeded). The set guard is the
        explanation _local_rule plans with when several distinct carried prototypes each succeed; a later failure
        with one of them removes it and reopens latent-cause screening."""
        R = self.rows(i)
        y = R[:, RC_Y] > 0
        if not y.any() or y.all():
            return False
        cands = [_guard_mask(R, G_CARRY_EQ, int(h)) for h in np.unique(R[y, RC_CARRY]).tolist() if h != 0]
        if bool(np.all(R[y, RC_CARRY] != 0)):
            cands.append(np.isin(R[:, RC_CARRY], np.unique(R[y, RC_CARRY])))
        cands.append(_guard_mask(R, G_CARRY_NONE, 0))
        sts = R[y][:, RC_ST0:RC_ST0 + N_ST]
        cands += [_guard_mask(R, G_ENT_EQ, int(h)) for h in np.unique(sts[sts != 0]).tolist()]
        return any(bool(np.all(g[y]) and not np.any(g[~y])) for g in cands)

    def unexplained(self, i: int) -> bool:
        """Bimodal context whose outcomes no observable guard can separate (a latent precondition may exist)."""
        R = self.rows(i)
        y = R[:, RC_Y] > 0
        return self.outcome(i) == 2 and bool(y.any() and (~y).any()) and not self.separable(i)

    def overlay(self, i: int, y: int, eff: int, res: int) -> None:
        """This episode's uncommitted outcome of a context (committed at episode end when the HER gate allows)."""
        if y:
            self.ov_eff[i, 0] = int(eff)
            self.ov_eff[i, 1] = int(res)
            self.ov_eff[i, 2] += 1
        else:
            self.ov_eff[i, 3] += 1
        self.version[0] += 1

    def commit_overlay(self, keep: np.ndarray) -> None:
        """Add the overlay of the contexts in `keep` to the persistent summaries, then clear the overlay."""
        for i in keep.tolist():
            if int(self.ov_eff[i, 2]) > 0:
                self.cx_eff[i, 0] = self.ov_eff[i, 0]
                self.cx_eff[i, 1] = self.ov_eff[i, 1]
            self.cx_eff[i, 2] += self.ov_eff[i, 2]
            self.cx_eff[i, 3] += self.ov_eff[i, 3]
        self.ov_eff[:] = 0
        self.version[0] += 1

    # ------------------------------------------------------------------ V2 setter rows
    def setter_rows(self, tgt: int) -> np.ndarray:
        n = int(self.st_n[0])
        return np.flatnonzero(self.st_meta[:n, 0] == tgt)

    def find_setter(self, tgt: int, scope: int, a: int, ph: int) -> int:
        n = int(self.st_n[0])
        m = ((self.st_meta[:n, 0] == tgt) & (self.st_meta[:n, 1] == scope) & (self.st_meta[:n, 2] == a)
             & (self.st_meta[:n, 3] == ph))
        hit = np.flatnonzero(m)
        return int(hit[0]) if hit.size else -1

    def add_candidate(self, tgt: int, scope: int, a: int, ph: int, t_success: int) -> int:
        """Screen a non-locomotion context executed before a success of an unexplained target into PROVISIONAL."""
        j = self.find_setter(tgt, scope, a, ph)
        if j < 0:
            n = int(self.st_n[0])
            if n >= SET_CAP:
                return -1
            j = n
            self.st_meta[j] = (tgt, scope, a, ph, PROVISIONAL, -1)
            self.st_cnt[j] = 0
            self.st_tref[j] = 0
            self.st_tn[j] = 0
            self.st_n[0] = n + 1
            self.version[0] += 1
        if int(self.st_meta[j, 4]) in (UNRESOLVED, PROVISIONAL):
            self.st_meta[j, 4] = PROVISIONAL
            k = int(self.st_tn[j])
            self.st_tref[j, k % TREF_CAP] = int(t_success)
            self.st_tn[j] = k + 1
        return j

    def t_ref(self, j: int) -> int:
        k = min(int(self.st_tn[j]), TREF_CAP)
        if k == 0:
            return 0
        return int(np.min(self.st_tref[j, :k]))

    def add_trial(self, j: int, active: bool, y: int, require_intervention: bool) -> int:
        """One isolated active trial or matched-delay control outcome; returns the new state."""
        if active:
            self.st_cnt[j, 0] += int(y)
            self.st_cnt[j, 1] += 1
        else:
            self.st_cnt[j, 2] += int(y)
            self.st_cnt[j, 3] += 1
        self.version[0] += 1
        return self.update_state(j, require_intervention)

    def update_state(self, j: int, require_intervention: bool) -> int:
        k1, n1, k0, n0 = (int(x) for x in self.st_cnt[j])
        cur = int(self.st_meta[j, 4])
        if require_intervention:
            new = setter_state(k1, n1, k0, n0, cur)
            if new == PROVISIONAL and n1 >= B_PROBE and n0 >= B_PROBE:
                new = UNRESOLVED  # probe budget spent without a decision
        elif cur != CONFOUNDED and k1 >= MIN_TRIALS:
            new = IDENTIFIED  # observational_no_confirm_ablation: promote once k1 >= 3, no matched controls
        else:
            new = cur
        if new != cur:
            self.st_meta[j, 4] = new
            if new == IDENTIFIED and int(self.st_meta[j, 5]) < 0:
                sc = int(self.st_meta[j, 1])
                used = self.st_meta[: int(self.st_n[0]), 5][self.st_meta[: int(self.st_n[0]), 1] == sc]
                b = 0
                while b < V2_BITS and np.any(used == b):
                    b += 1
                self.st_meta[j, 5] = b if b < V2_BITS else -1
            self.version[0] += 1
        return new

    def finalize(self, j: int) -> int:
        """No further trials are available (budget or collinearity): an undecided candidate becomes UNRESOLVED."""
        if int(self.st_meta[j, 4]) == PROVISIONAL:
            self.st_meta[j, 4] = UNRESOLVED
            self.version[0] += 1
        return int(self.st_meta[j, 4])

    def wants_trial(self, j: int) -> tuple[bool, bool]:
        """(needs an isolated active trial, needs a matched-delay control) under the B_probe budget."""
        if int(self.st_meta[j, 4]) != PROVISIONAL:
            return False, False
        return bool(self.st_cnt[j, 1] < B_PROBE), bool(self.st_cnt[j, 3] < B_PROBE)

    def identified(self, tgt: int) -> np.ndarray:
        rows = self.setter_rows(tgt)
        return rows[(self.st_meta[rows, 4] == IDENTIFIED) & (self.st_meta[rows, 5] >= 0)]

    def n_identified(self) -> int:
        n = int(self.st_n[0])
        return int((self.st_meta[:n, 4] == IDENTIFIED).sum())

    # ------------------------------------------------------------------ prototype attribute codes
    def remember(self, h: int, pairs: np.ndarray) -> None:
        if h == 0:
            return
        n = int(self.ph_n[0])
        if np.any(self.ph_key[:n] == h):
            return
        j = n if n < PH_CAP else int(np.uint64(h & ((1 << 64) - 1)) % np.uint64(PH_CAP))
        self.ph_key[j] = h
        self.ph_pairs[j] = pairs
        self.ph_n[0] = min(n + 1, PH_CAP)

    def pairs_of(self, h: int) -> np.ndarray:
        n = int(self.ph_n[0])
        hit = np.flatnonzero(self.ph_key[:n] == h)
        return self.ph_pairs[int(hit[0])].copy() if hit.size else np.zeros(PAIR_CAP, dtype=np.int64)

    # ------------------------------------------------------------------ canonical interaction rows
    def canon_rows(self, entry: int) -> np.ndarray:
        n = int(self.ci_n[0])
        return np.flatnonzero(self.ci[:n, CI_ENT] == entry)

    def write_canon_rows(self, entry: int, rows: np.ndarray) -> None:
        """Replace the interaction rows of one bank entry (refreshed while the entry's source scope learns)."""
        n = int(self.ci_n[0])
        keep = self.ci[:n][self.ci[:n, CI_ENT] != entry]
        out = np.concatenate([keep, rows.reshape(-1, CI_W)])[:CI_CAP]
        self.ci[:] = 0
        self.ci[: out.shape[0]] = out
        self.ci_n[0] = out.shape[0]
        self.version[0] += 1

    # ------------------------------------------------------------------ J channels 3-5
    def interaction_J(self, s: int, J: np.ndarray, nact: int) -> np.ndarray:
        n = np.maximum(self.j_n[s], 1.0)[:, None]
        return interaction_channels(J, self.j_en[s] / n, self.j_ex[s] / n, self.j_tt[s] / n, nact)

    # ------------------------------------------------------------------ persistence
    def arrays(self) -> list[np.ndarray]:
        return [self.cx_key, self.cx_meta, self.cx_eff, self.cx_rows, self.cx_n, self.st_meta, self.st_cnt, self.st_tref,
                self.st_tn, self.st_n, self.ci, self.ci_n, self.ph_key, self.ph_pairs, self.ph_n, self.ix_ent,
                self.ix_col, self.loc_col, self.loc_rs, self.loc_off, self.j_en, self.j_ex, self.j_tt, self.j_n]

    def reset_scope(self, s: int) -> None:
        """A scope slot is reused (ephemeral scope): its maps and interaction statistics restart; its contexts and
        setter rows are dropped."""
        self.ix_ent[s] = -1
        self.ix_col[s] = -1
        self.loc_col[s] = -1
        self.loc_rs[s] = -1
        self.loc_off[s] = 0
        self.j_en[s] = 0.0
        self.j_ex[s] = 0.0
        self.j_tt[s] = 0.0
        self.j_n[s] = 0.0
        n = int(self.cx_n[0])
        keep = np.flatnonzero(self.cx_meta[:n, 0] != s)
        remap = np.full(CTX_CAP, -1, dtype=np.int64)
        remap[keep] = np.arange(keep.size)
        if keep.size != n:
            for arr in (self.cx_key, self.cx_meta, self.cx_eff, self.cx_rows):
                arr[: keep.size] = arr[keep]
                arr[keep.size:] = 0
            self.cx_n[0] = keep.size
        m = int(self.st_n[0])
        sk = np.flatnonzero((self.st_meta[:m, 1] != s) & (remap[np.clip(self.st_meta[:m, 0], 0, CTX_CAP - 1)] >= 0))
        if sk.size != m or keep.size != n:
            for arr in (self.st_meta, self.st_cnt, self.st_tref, self.st_tn):
                arr[: sk.size] = arr[sk]
                arr[sk.size:] = 0
            self.st_meta[: sk.size, 0] = remap[self.st_meta[: sk.size, 0]]
            self.st_n[0] = sk.size
        self.version[0] += 1


def _guard_mask(R: np.ndarray, kind: int, val: int) -> np.ndarray:
    if kind == G_CARRY_EQ:
        return R[:, RC_CARRY] == val
    if kind == G_CARRY_NONE:
        return R[:, RC_CFLAG] == 0
    if kind == G_ENT_EQ:
        return np.any(R[:, RC_ST0:RC_ST0 + N_ST] == val, axis=1)
    return np.zeros(R.shape[0], dtype=bool)


def guard_mask(R: np.ndarray, kind: int, val: int) -> np.ndarray:
    return _guard_mask(R, kind, val)


# ---------------------------------------------------------------------- single-pass O(T) backward slice
TR_W = 8 + 2 * NE_ACT  # trajectory row width
(TR_SAL, TR_DCARRY, TR_CARRY_PRE, TR_CARRY_POST, TR_V2_PRE, TR_V2_POST, TR_ADJ_PRE, TR_ADJ_POST) = range(8)
TR_ST_PRE = 8  # NE_ACT entity state hashes before the step
TR_ST_POST = 8 + NE_ACT  # ... and after


def backward_slice(traj: np.ndarray, T: int, ne: int) -> tuple[np.ndarray, np.ndarray, int]:
    """One reverse loop over an episode trajectory (rows of TR_W int64 columns, first T used).

    Row t holds: salient flag (a non-locomotion primary delta: carry change, non-focal entity-state change, or an
    IDENTIFIED v2 change), the carried hash before / after, v2 bits before / after, the adjacency (locus partner)
    prototype hash before / after, and the active entities' state hashes before / after the step.
    A step is kept iff it is salient or its post-condition satisfies an active requirement of the shared tuple
    (need_carry, need_ent[NE_ACT], need_v2, need_adj); kept steps clear the requirements they satisfy and union their
    own preconditions (pre-state carry, entity states, v2 bits, adjacency) into the tuple.
    Returns (keep[T] uint8, link[T] = index of the later kept step whose requirement step t satisfied or -1,
    visited iterations) -- visited <= T by construction."""
    keep = np.zeros(max(T, 0), dtype=np.uint8)
    link = np.full(max(T, 0), -1, dtype=np.int64)
    need_carry = 0
    need_carry_by = -1
    need_ent = np.zeros(NE_ACT, dtype=np.int64)
    need_ent_by = np.full(NE_ACT, -1, dtype=np.int64)
    need_v2 = 0
    need_v2_by = -1
    need_adj = 0
    need_adj_by = -1
    visited = 0
    k = min(int(ne), NE_ACT)
    for t in range(T - 1, -1, -1):
        visited += 1
        r = traj[t]
        hit = -1
        if need_carry != 0 and int(r[TR_CARRY_POST]) == need_carry and int(r[TR_CARRY_PRE]) != need_carry:
            hit = need_carry_by
            need_carry = 0
        post = r[TR_ST_POST:TR_ST_POST + k]
        pre = r[TR_ST_PRE:TR_ST_PRE + k]
        sat = (need_ent[:k] != 0) & (post == need_ent[:k]) & (pre != need_ent[:k])
        if sat.any():
            hit = int(need_ent_by[:k][sat][0]) if hit < 0 else hit
            need_ent[:k][sat] = 0
        if need_v2 != 0 and (int(r[TR_V2_POST]) & need_v2) and not (int(r[TR_V2_PRE]) & need_v2):
            hit = need_v2_by if hit < 0 else hit
            need_v2 &= ~int(r[TR_V2_POST])
        if need_adj != 0 and int(r[TR_ADJ_POST]) == need_adj and int(r[TR_ADJ_PRE]) != need_adj:
            hit = need_adj_by if hit < 0 else hit
            need_adj = 0
        if int(r[TR_SAL]) or hit >= 0:
            keep[t] = 1
            link[t] = hit
            if int(r[TR_CARRY_PRE]) != 0:
                need_carry, need_carry_by = int(r[TR_CARRY_PRE]), t
            st = pre != 0
            need_ent[:k] = np.where(st, pre, need_ent[:k])
            need_ent_by[:k] = np.where(st, t, need_ent_by[:k])
            if int(r[TR_V2_PRE]):
                need_v2, need_v2_by = need_v2 | int(r[TR_V2_PRE]), t
            if int(r[TR_ADJ_PRE]) != 0:
                need_adj, need_adj_by = int(r[TR_ADJ_PRE]), t
    return keep, link, visited
