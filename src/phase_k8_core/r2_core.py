import numpy as np

from src.phase_k6_core.counter import EVENTS, EVT_INC, EVT_NULL, advance, stop
from . import persist
from .event_encoder import RawTraceEventEncoder
from .model import C_MAX, E_MAX, F_MAX, V_MAX, K8LanguageCore, _log_softmax_1d

R2_V_MAX = 48
ETA_POS = 6.0
ETA_COMP = 3.0
ETA_NEG = 1.0


class K8R2Core:
    def __init__(self, seed=0):
        self.k6_counter_params = np.zeros(5, dtype=np.float64)
        self.vocab_ids = np.zeros(R2_V_MAX, dtype=np.int64)
        self.num_logp = np.full((R2_V_MAX, C_MAX), -np.log(float(C_MAX)), dtype=np.float64)
        self.conn_logp = np.full((R2_V_MAX, 2), -np.log(2.0), dtype=np.float64)
        self.verb_logp = np.full((R2_V_MAX, 2), -np.log(2.0), dtype=np.float64)
        self.shape_logp = np.full((R2_V_MAX, 2), -np.log(2.0), dtype=np.float64)
        self.weight_logp = np.full((R2_V_MAX, 2), -np.log(2.0), dtype=np.float64)
        # flags: [n_vocab, n_updates, event_hyp, drop_act_id, away_code, seed_val, 0, 0]
        self.flags = np.zeros(8, dtype=np.int64)
        self.flags[5] = int(seed)
        self.k5_thresh = np.array([0.62], dtype=np.float64)
        self.event_enc = RawTraceEventEncoder()
        self._tie_v = np.zeros((R2_V_MAX, 2), dtype=np.float64)
        self._tie_s = np.zeros((R2_V_MAX, 2), dtype=np.float64)
        self._tie_w = np.zeros((R2_V_MAX, 2), dtype=np.float64)
        self._init_ties(int(seed))

    def _init_ties(self, seed):
        gen = np.random.default_rng(int(seed) + 20011)
        self._tie_v[:] = gen.uniform(0.0, 1e-4, size=(R2_V_MAX, 2))
        self._tie_s[:] = gen.uniform(0.0, 1e-4, size=(R2_V_MAX, 2))
        self._tie_w[:] = gen.uniform(0.0, 1e-4, size=(R2_V_MAX, 2))

    def load_from_r1_k801(self, r1_blob):
        r1 = K8LanguageCore(seed=0)
        r1.restore_k8(r1_blob)
        self.k6_counter_params[:] = r1.k6_counter_params
        n_v = int(r1.flags[0])
        self.vocab_ids[:n_v] = r1.vocab_ids[:n_v]
        self.num_logp[:n_v] = r1.num_logp[:n_v]
        self.conn_logp[:n_v] = r1.conn_logp[:n_v]
        self.flags[0] = n_v

    def vocab_slot(self, lemma_id, create=True):
        lid = int(lemma_id)
        if lid == 0:
            return -1
        n_v = int(self.flags[0])
        hits = np.flatnonzero(self.vocab_ids[:n_v] == lid)
        if hits.size > 0:
            return int(hits[0])
        if not create or n_v >= R2_V_MAX:
            return -1
        self.vocab_ids[n_v] = lid
        self.num_logp[n_v, :] = -np.log(float(C_MAX))
        self.conn_logp[n_v, :] = -np.log(2.0)
        self.verb_logp[n_v, :] = -np.log(2.0)
        self.shape_logp[n_v, :] = -np.log(2.0)
        self.weight_logp[n_v, :] = -np.log(2.0)
        self.flags[0] = n_v + 1
        return n_v

    def fit_event_encoder(self, traces_loads, traces_discs, traces_acts, targets, solved_bits, drop_act_id, away_code):
        h = self.event_enc.fit_from_traces(
            self.k6_counter_params,
            traces_loads,
            traces_discs,
            traces_acts,
            targets,
            solved_bits,
            drop_act_id,
            away_code,
        )
        self.flags[2] = h
        self.flags[3] = int(drop_act_id)
        self.flags[4] = int(away_code)
        return h

    def _lookup_row(self, arr, key_id):
        hits = np.flatnonzero(arr[:, 0] == int(key_id))
        return int(hits[0]) if hits.size > 0 else -1

    def decode_clauses(self, mentions_k, frames_k, edges_k, root_id):
        """Decode binary tree in slot `k` into `int64[N_clauses, 7]`:
        `[verb, shape, weight, count, polarity, lm_shape, lm_weight]`."""
        if int(root_id) == 0:
            return np.zeros((0, 7), dtype=np.int64)
        out = np.zeros((F_MAX, 7), dtype=np.int64)
        cursor = 0
        stack = np.zeros(F_MAX + E_MAX + 2, dtype=np.int64)
        sp = 0
        stack[sp] = int(root_id)
        sp += 1

        while sp > 0:
            sp -= 1
            nid = int(stack[sp])
            f_row = self._lookup_row(frames_k, nid)
            if f_row >= 0:
                pred_id = int(frames_k[f_row, 1])
                arg1_m = int(frames_k[f_row, 3])
                prep_id = int(frames_k[f_row, 4])
                prep_m = int(frames_k[f_row, 5])
                pol = int(frames_k[f_row, 6])
                m_row = self._lookup_row(mentions_k, arg1_m)
                if m_row < 0:
                    return np.zeros((0, 7), dtype=np.int64)
                head_id = int(mentions_k[m_row, 1])
                mod_id = int(mentions_k[m_row, 2])
                num_id = int(mentions_k[m_row, 3])

                pv = self.vocab_slot(pred_id, create=False)
                hv = self.vocab_slot(head_id, create=False)
                mv = self.vocab_slot(mod_id, create=False)
                nv = self.vocab_slot(num_id, create=False)
                if pv < 0 or hv < 0 or mv < 0 or nv < 0:
                    return np.zeros((0, 7), dtype=np.int64)
                verb = int(np.argmax(self.verb_logp[pv]))
                shape = int(np.argmax(self.shape_logp[hv]))
                weight = int(np.argmax(self.weight_logp[mv]))
                count = int(np.argmax(self.num_logp[nv])) + 1

                lm_s = -1
                lm_w = -1
                if prep_id != 0 and prep_m != 0:
                    lm_row = self._lookup_row(mentions_k, prep_m)
                    if lm_row < 0:
                        return np.zeros((0, 7), dtype=np.int64)
                    lhv = self.vocab_slot(int(mentions_k[lm_row, 1]), create=False)
                    lmv = self.vocab_slot(int(mentions_k[lm_row, 2]), create=False)
                    if lhv < 0 or lmv < 0:
                        return np.zeros((0, 7), dtype=np.int64)
                    lm_s = int(np.argmax(self.shape_logp[lhv]))
                    lm_w = int(np.argmax(self.weight_logp[lmv]))

                out[cursor] = [verb, shape, weight, count, pol, lm_s, lm_w]
                cursor += 1
                continue

            e_row = self._lookup_row(edges_k, nid)
            if e_row < 0:
                return np.zeros((0, 7), dtype=np.int64)
            lc = int(edges_k[e_row, 1])
            rc = int(edges_k[e_row, 2])
            rv = self.vocab_slot(int(edges_k[e_row, 3]), create=False)
            if rv < 0:
                return np.zeros((0, 7), dtype=np.int64)
            d = int(np.argmax(self.conn_logp[rv]))
            if d == 0:
                stack[sp] = rc
                stack[sp + 1] = lc
            else:
                stack[sp] = lc
                stack[sp + 1] = rc
            sp += 2

        return out[:cursor].copy()

    def propose_single_clause(self, mentions_k, frames_k, root_id, tried_tuples, n_tried):
        """Model-ranked proposal over `(verb, shape, weight, lm_shape, lm_weight)` for T2 / nonce training."""
        f_row = self._lookup_row(frames_k, int(root_id))
        if f_row < 0:
            return np.zeros((0, 7), dtype=np.int64), np.full(8, -1, dtype=np.int64)
        pred_id = int(frames_k[f_row, 1])
        arg1_m = int(frames_k[f_row, 3])
        prep_id = int(frames_k[f_row, 4])
        prep_m = int(frames_k[f_row, 5])
        pol = int(frames_k[f_row, 6])
        m_row = self._lookup_row(mentions_k, arg1_m)
        if m_row < 0:
            return np.zeros((0, 7), dtype=np.int64), np.full(8, -1, dtype=np.int64)
        pv = self.vocab_slot(pred_id, create=True)
        hv = self.vocab_slot(int(mentions_k[m_row, 1]), create=True)
        mv = self.vocab_slot(int(mentions_k[m_row, 2]), create=True)
        nv = self.vocab_slot(int(mentions_k[m_row, 3]), create=True)
        count = int(np.argmax(self.num_logp[nv])) + 1

        lm_s = -1
        lm_w = -1
        if prep_id != 0 and prep_m != 0:
            lm_row = self._lookup_row(mentions_k, prep_m)
            if lm_row >= 0:
                lhv = self.vocab_slot(int(mentions_k[lm_row, 1]), create=True)
                lmv = self.vocab_slot(int(mentions_k[lm_row, 2]), create=True)
                lm_s = int(np.argmax(self.shape_logp[lhv]))
                lm_w = int(np.argmax(self.weight_logp[lmv]))

        best_sc = -1e18
        best_vsw = (-1, -1, -1)
        cand_row = np.zeros(3, dtype=np.int64)
        for vb in (0, 1):
            for sh in (0, 1):
                for wt in (0, 1):
                    # Valid physical object classes: (key, light), (key, heavy), (ball, light)
                    if sh == 1 and wt == 1:
                        continue
                    cand_row[0], cand_row[1], cand_row[2] = vb, sh, wt
                    seen = False
                    for ti in range(n_tried):
                        if np.array_equal(tried_tuples[ti], cand_row):
                            seen = True
                            break
                    if seen:
                        continue
                    sc = (
                        float(self.verb_logp[pv, vb] + self._tie_v[pv, vb])
                        + float(self.shape_logp[hv, sh] + self._tie_s[hv, sh])
                        + float(self.weight_logp[mv, wt] + self._tie_w[mv, wt])
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_vsw = (vb, sh, wt)

        if best_vsw[0] < 0:
            return np.zeros((0, 7), dtype=np.int64), np.full(8, -1, dtype=np.int64)
        vb, sh, wt = best_vsw
        clauses = np.array([[vb, sh, wt, count, pol, lm_s, lm_w]], dtype=np.int64)
        meta = np.array([pv, hv, mv, vb, sh, wt, -1, -1], dtype=np.int64)
        return clauses, meta

    def observe_r2_outcome(self, meta, solved, *, freeze_existing_below=-1):
        pv, hv, mv, vb, sh, wt = [int(meta[i]) for i in range(6)]
        if pv < 0:
            return
        self.flags[1] += 1
        n_v = int(self.flags[0])
        if int(solved) == 1:
            if pv >= freeze_existing_below:
                self.verb_logp[pv, vb] += ETA_POS
                self.verb_logp[pv] = _log_softmax_1d(self.verb_logp[pv])
                if freeze_existing_below < 0:
                    for ov in range(n_v):
                        if ov != pv:
                            self.verb_logp[ov, vb] -= ETA_COMP
                            self.verb_logp[ov] = _log_softmax_1d(self.verb_logp[ov])
            if hv >= freeze_existing_below:
                self.shape_logp[hv, sh] += ETA_POS
                self.shape_logp[hv] = _log_softmax_1d(self.shape_logp[hv])
                if freeze_existing_below < 0:
                    for ov in range(n_v):
                        if ov != hv:
                            self.shape_logp[ov, sh] -= ETA_COMP
                            self.shape_logp[ov] = _log_softmax_1d(self.shape_logp[ov])
            if mv >= freeze_existing_below:
                self.weight_logp[mv, wt] += ETA_POS
                self.weight_logp[mv] = _log_softmax_1d(self.weight_logp[mv])
                if freeze_existing_below < 0:
                    for ov in range(n_v):
                        if ov != mv:
                            self.weight_logp[ov, wt] -= ETA_COMP
                            self.weight_logp[ov] = _log_softmax_1d(self.weight_logp[ov])
        else:
            if pv >= freeze_existing_below:
                self.verb_logp[pv, vb] -= ETA_NEG
                self.verb_logp[pv] = _log_softmax_1d(self.verb_logp[pv])
            if hv >= freeze_existing_below:
                self.shape_logp[hv, sh] -= ETA_NEG
                self.shape_logp[hv] = _log_softmax_1d(self.shape_logp[hv])
            if mv >= freeze_existing_below:
                self.weight_logp[mv, wt] -= ETA_NEG
                self.weight_logp[mv] = _log_softmax_1d(self.weight_logp[mv])

    def permute_vocab_ids(self, old_ids, new_ids):
        n_v = int(self.flags[0])
        updated = self.vocab_ids[:n_v].copy()
        for i in range(n_v):
            hits = np.flatnonzero(old_ids == self.vocab_ids[i])
            if hits.size > 0:
                updated[i] = new_ids[hits[0]]
        self.vocab_ids[:n_v] = updated

    def export_k8(self):
        return persist.pack((
            self.k6_counter_params,
            self.vocab_ids,
            self.num_logp,
            self.conn_logp,
            self.verb_logp,
            self.shape_logp,
            self.weight_logp,
            self.flags,
            self.k5_thresh,
        ))

    def restore_k8(self, blob):
        arrs = persist.unpack(blob)
        if len(arrs) != 9:
            raise ValueError
        (
            self.k6_counter_params[:],
            self.vocab_ids[:],
            self.num_logp[:],
            self.conn_logp[:],
            self.verb_logp[:],
            self.shape_logp[:],
            self.weight_logp[:],
            self.flags[:],
            self.k5_thresh[:],
        ) = arrs
        self.event_enc.selected_hyp[0] = int(self.flags[2])
        self.event_enc.meta_ids[0] = int(self.flags[3])
        self.event_enc.meta_ids[1] = int(self.flags[4])
        self._init_ties(int(self.flags[5]))
