import numpy as np

from . import persist

V_MAX = 32
A_MAX = 8
C_MAX = 3
L_CAP = 32
F_MAX = 8
E_MAX = 8

ETA_POS = 6.0
ETA_COMP = 3.0
ETA_NEG = 0.75
CONF_THRESH = 0.90


def _log_softmax_1d(logits):
    m = float(np.max(logits))
    shifted = logits - m
    return shifted - float(np.log(np.sum(np.exp(shifted))))


class K8LanguageCore:
    def __init__(self, seed=0):
        self.k6_counter_params = np.zeros(5, dtype=np.float64)
        self.vocab_ids = np.zeros(V_MAX, dtype=np.int64)
        self.action_ids = np.zeros(A_MAX, dtype=np.int64)
        self.pred_logp = np.zeros((V_MAX, A_MAX), dtype=np.float64)
        self.num_logp = np.full((V_MAX, C_MAX), -np.log(float(C_MAX)), dtype=np.float64)
        self.conn_logp = np.full((V_MAX, 2), -np.log(2.0), dtype=np.float64)
        self.cal_local_codes = np.zeros(L_CAP, dtype=np.int64)
        self.cal_p_exec = np.full((L_CAP, A_MAX), -1, dtype=np.int32)
        self.cal_t_next = np.zeros((L_CAP, A_MAX), dtype=np.int64)
        # flags: [n_vocab, n_actions, n_cal_codes, n_updates, freeze_k6, seed_val, 0, 0]
        self.flags = np.zeros(8, dtype=np.int64)
        self.flags[4] = 1
        self.flags[5] = int(seed)
        # Ephemeral training-only refutation mask (not persisted in K801)
        self.refuted_k1 = np.zeros((V_MAX, V_MAX, A_MAX, C_MAX), dtype=np.uint8)
        self._tie_bias_pred = np.zeros((V_MAX, A_MAX), dtype=np.float64)
        self._tie_bias_num = np.zeros((V_MAX, C_MAX), dtype=np.float64)
        self._init_tie_bias(int(seed))

    def _init_tie_bias(self, seed):
        gen = np.random.default_rng(int(seed) + 10007)
        self._tie_bias_pred[:] = gen.uniform(0.0, 1e-4, size=(V_MAX, A_MAX))
        self._tie_bias_num[:] = gen.uniform(0.0, 1e-4, size=(V_MAX, C_MAX))

    def set_k6_counter(self, params):
        arr = np.asarray(params, dtype=np.float64)
        if arr.shape != (5,) or not np.all(np.isfinite(arr)):
            raise ValueError
        self.k6_counter_params[:] = arr

    def register_actions_from_obs(self, obs_acts):
        non_done = np.sort(obs_acts[obs_acts[:, 2] == 0, 0].astype(np.int64))
        n = int(non_done.size)
        if n == 0 or n > A_MAX:
            raise ValueError
        if int(self.flags[1]) == 0:
            self.action_ids[:n] = non_done
            self.flags[1] = n
            self.pred_logp[:, :n] = -np.log(float(n))
            self.pred_logp[:, n:] = -1e9
        return n

    def action_slot(self, act_id):
        n_a = int(self.flags[1])
        hits = np.flatnonzero(self.action_ids[:n_a] == int(act_id))
        return int(hits[0]) if hits.size > 0 else -1

    def vocab_slot(self, lemma_id, create=True):
        lid = int(lemma_id)
        if lid == 0:
            return -1
        n_v = int(self.flags[0])
        hits = np.flatnonzero(self.vocab_ids[:n_v] == lid)
        if hits.size > 0:
            return int(hits[0])
        if not create or n_v >= V_MAX:
            return -1
        self.vocab_ids[n_v] = lid
        n_a = int(self.flags[1])
        if n_a > 0:
            self.pred_logp[n_v, :n_a] = -np.log(float(n_a))
            self.pred_logp[n_v, n_a:] = -1e9
        self.num_logp[n_v, :] = -np.log(float(C_MAX))
        self.conn_logp[n_v, :] = -np.log(2.0)
        self.flags[0] = n_v + 1
        return n_v

    def _local_slot(self, local_code, create=True):
        lc = int(local_code)
        n_l = int(self.flags[2])
        hits = np.flatnonzero(self.cal_local_codes[:n_l] == lc)
        if hits.size > 0:
            return int(hits[0])
        if not create or n_l >= L_CAP:
            return -1
        self.cal_local_codes[n_l] = lc
        self.flags[2] = n_l + 1
        return n_l

    def observe_calibration_step(self, local_pre, act_id, no_exec_code, exec_post, local_post):
        a_slot = self.action_slot(act_id)
        if a_slot < 0:
            return
        l_slot = self._local_slot(local_pre, create=True)
        if l_slot < 0:
            return
        succ = 1 if int(exec_post) != int(no_exec_code) else 0
        self.cal_p_exec[l_slot, a_slot] = np.int32(succ)
        self.cal_t_next[l_slot, a_slot] = int(local_post)

    def _renorm_pred(self, v_idx):
        n_a = int(self.flags[1])
        self.pred_logp[v_idx, :n_a] = _log_softmax_1d(self.pred_logp[v_idx, :n_a])

    def _renorm_num(self, v_idx):
        self.num_logp[v_idx, :] = _log_softmax_1d(self.num_logp[v_idx, :])

    def _renorm_conn(self, v_idx):
        self.conn_logp[v_idx, :] = _log_softmax_1d(self.conn_logp[v_idx, :])

    def _extract_slot_arrays(self, mentions_k, frames_k, edges_k, root_id):
        n_f = int(np.count_nonzero(frames_k[:, 0] != 0))
        n_e = int(np.count_nonzero(edges_k[:, 0] != 0))
        return n_f, n_e, int(root_id)

    def _lookup_num_for_mention(self, mentions_k, mid):
        if int(mid) == 0:
            return 0
        hits = np.flatnonzero(mentions_k[:, 0] == int(mid))
        return int(mentions_k[hits[0], 3]) if hits.size > 0 else 0

    def _lookup_frame_row(self, frames_k, fid):
        hits = np.flatnonzero(frames_k[:, 0] == int(fid))
        return int(hits[0]) if hits.size > 0 else -1

    def _lookup_edge_row(self, edges_k, pid):
        hits = np.flatnonzero(edges_k[:, 0] == int(pid))
        return int(hits[0]) if hits.size > 0 else -1

    def decode_slot(self, mentions_k, frames_k, edges_k, root_id):
        n_a = int(self.flags[1])
        if n_a == 0 or int(root_id) == 0:
            return np.zeros((0, 2), dtype=np.int64)

        out = np.zeros((F_MAX, 2), dtype=np.int64)
        cursor = 0
        stack = np.zeros(F_MAX + E_MAX + 2, dtype=np.int64)
        sp = 0
        stack[sp] = int(root_id)
        sp += 1

        while sp > 0:
            sp -= 1
            nid = int(stack[sp])
            f_row = self._lookup_frame_row(frames_k, nid)
            if f_row >= 0:
                pred_lid = int(frames_k[f_row, 1])
                num_lid = self._lookup_num_for_mention(mentions_k, int(frames_k[f_row, 3]))
                p_idx = self.vocab_slot(pred_lid, create=False)
                n_idx = self.vocab_slot(num_lid, create=False)
                if p_idx < 0 or n_idx < 0:
                    return np.zeros((0, 2), dtype=np.int64)
                a_idx = int(np.argmax(self.pred_logp[p_idx, :n_a]))
                c_idx = int(np.argmax(self.num_logp[n_idx, :]))
                out[cursor, 0] = self.action_ids[a_idx]
                out[cursor, 1] = c_idx + 1
                cursor += 1
                continue
            e_row = self._lookup_edge_row(edges_k, nid)
            if e_row < 0:
                return np.zeros((0, 2), dtype=np.int64)
            lc = int(edges_k[e_row, 1])
            rc = int(edges_k[e_row, 2])
            rel_lid = int(edges_k[e_row, 3])
            r_idx = self.vocab_slot(rel_lid, create=False)
            if r_idx < 0:
                return np.zeros((0, 2), dtype=np.int64)
            d = int(np.argmax(self.conn_logp[r_idx, :]))
            # LIFO stack: push second-to-execute first, first-to-execute on top
            if d == 0:
                stack[sp] = rc
                stack[sp + 1] = lc
            else:
                stack[sp] = lc
                stack[sp + 1] = rc
            sp += 2

        return out[:cursor].copy()

    def simulate_prefix_feasible(self, clauses, local_code_0):
        cur = int(local_code_0)
        for i in range(clauses.shape[0]):
            act_id = int(clauses[i, 0])
            cnt = int(clauses[i, 1])
            a_slot = self.action_slot(act_id)
            if a_slot < 0:
                return False
            for _ in range(cnt):
                l_slot = self._local_slot(cur, create=False)
                if l_slot < 0:
                    return False
                pe = int(self.cal_p_exec[l_slot, a_slot])
                if pe <= 0:
                    return False
                nxt = int(self.cal_t_next[l_slot, a_slot])
                if nxt == cur:
                    return True
                cur = nxt
        return True

    def choose_alt_and_decode(self, mentions, frames, edges, roots, alt_valid, local_code_0):
        if int(alt_valid[1]) == 0:
            return 0, self.decode_slot(mentions[0], frames[0], edges[0], int(roots[0]))
        c0 = self.decode_slot(mentions[0], frames[0], edges[0], int(roots[0]))
        c1 = self.decode_slot(mentions[1], frames[1], edges[1], int(roots[1]))
        f0 = c0.shape[0] > 0 and self.simulate_prefix_feasible(c0, local_code_0)
        f1 = c1.shape[0] > 0 and self.simulate_prefix_feasible(c1, local_code_0)
        if f0 and not f1:
            return 0, c0
        if f1 and not f0:
            return 1, c1
        if f0 and f1:
            return 0, c0
        return -1, np.zeros((0, 2), dtype=np.int64)

    def _seq_in_tried(self, seq_flat, tried_seqs, n_tried):
        for i in range(n_tried):
            if np.array_equal(tried_seqs[i], seq_flat):
                return True
        return False

    def propose_attempt(self, mentions_k, frames_k, edges_k, root_id, tried_seqs, n_tried):
        """Unified model-ranked proposal for k=1 and k=2 (including unbound k=2 leaves).

        Returns `(clauses: int64[k, 2], meta: int64[8])` where:
          - for k=1: `meta = [1, p_idx, n_idx, a_idx, c_idx, -1, -1, -1]`
          - for k=2: `meta = [2, p0, n0, a0, c0, p1, n1, d]` + second leaf in `meta2` packed via
            returned tuple `(clauses, meta_k, meta_leaf0, meta_leaf1, meta_conn)`.
        """
        n_a = int(self.flags[1])
        n_f, n_e, rid = self._extract_slot_arrays(mentions_k, frames_k, edges_k, root_id)

        if n_f == 1:
            f_row = self._lookup_frame_row(frames_k, rid)
            p_idx = self.vocab_slot(int(frames_k[f_row, 1]), create=True)
            n_idx = self.vocab_slot(self._lookup_num_for_mention(mentions_k, int(frames_k[f_row, 3])), create=True)
            best_score = -1e18
            best_ac = (-1, -1)
            seq_flat = np.zeros(4, dtype=np.int64)
            for a in range(n_a):
                for c in range(C_MAX):
                    if self.refuted_k1[p_idx, n_idx, a, c] != 0:
                        continue
                    seq_flat[0] = self.action_ids[a]
                    seq_flat[1] = c + 1
                    seq_flat[2] = 0
                    seq_flat[3] = 0
                    if self._seq_in_tried(seq_flat, tried_seqs, n_tried):
                        continue
                    sc = (
                        float(self.pred_logp[p_idx, a])
                        + float(self.num_logp[n_idx, c])
                        + float(self._tie_bias_pred[p_idx, a])
                        + float(self._tie_bias_num[n_idx, c])
                    )
                    if sc > best_score:
                        best_score = sc
                        best_ac = (a, c)
            if best_ac[0] < 0:
                return np.zeros((0, 2), dtype=np.int64), np.full(10, -1, dtype=np.int64)
            a, c = best_ac
            clauses = np.array([[self.action_ids[a], c + 1]], dtype=np.int64)
            meta = np.array([1, p_idx, n_idx, a, c, -1, -1, -1, -1, -1], dtype=np.int64)
            return clauses, meta

        if n_f == 2 and n_e == 1:
            e_row = self._lookup_edge_row(edges_k, rid)
            lc = int(edges_k[e_row, 1])
            rc = int(edges_k[e_row, 2])
            r_idx = self.vocab_slot(int(edges_k[e_row, 3]), create=True)
            f0 = self._lookup_frame_row(frames_k, lc)
            f1 = self._lookup_frame_row(frames_k, rc)
            p0 = self.vocab_slot(int(frames_k[f0, 1]), create=True)
            n0 = self.vocab_slot(self._lookup_num_for_mention(mentions_k, int(frames_k[f0, 3])), create=True)
            p1 = self.vocab_slot(int(frames_k[f1, 1]), create=True)
            n1 = self.vocab_slot(self._lookup_num_for_mention(mentions_k, int(frames_k[f1, 3])), create=True)

            # Build ranked per-leaf candidate lists (always non-empty even when both leaves unbound)
            cands0 = []
            cands1 = []
            for a in range(n_a):
                for c in range(C_MAX):
                    if self.refuted_k1[p0, n0, a, c] == 0:
                        s0 = (
                            float(self.pred_logp[p0, a])
                            + float(self.num_logp[n0, c])
                            + float(self._tie_bias_pred[p0, a])
                            + float(self._tie_bias_num[n0, c])
                        )
                        cands0.append((s0, a, c))
                    if self.refuted_k1[p1, n1, a, c] == 0:
                        s1 = (
                            float(self.pred_logp[p1, a])
                            + float(self.num_logp[n1, c])
                            + float(self._tie_bias_pred[p1, a])
                            + float(self._tie_bias_num[n1, c])
                        )
                        cands1.append((s1, a, c))
            cands0.sort(reverse=True)
            cands1.sort(reverse=True)
            cands0 = cands0[:15]
            cands1 = cands1[:15]

            best_score = -1e18
            best_tuple = None
            seq_flat = np.zeros(4, dtype=np.int64)
            for s0, a0, c0 in cands0:
                for s1, a1, c1 in cands1:
                    if p0 != p1 and a0 == a1:
                        continue
                    for d in (0, 1):
                        if d == 0:
                            seq_flat[0], seq_flat[1] = self.action_ids[a0], c0 + 1
                            seq_flat[2], seq_flat[3] = self.action_ids[a1], c1 + 1
                        else:
                            seq_flat[0], seq_flat[1] = self.action_ids[a1], c1 + 1
                            seq_flat[2], seq_flat[3] = self.action_ids[a0], c0 + 1
                        if self._seq_in_tried(seq_flat, tried_seqs, n_tried):
                            continue
                        sc = s0 + s1 + float(self.conn_logp[r_idx, d]) + (1e-5 if d == 0 else 0.0)
                        if sc > best_score:
                            best_score = sc
                            best_tuple = (a0, c0, a1, c1, d)

            if best_tuple is None:
                return np.zeros((0, 2), dtype=np.int64), np.full(10, -1, dtype=np.int64)
            a0, c0, a1, c1, d = best_tuple
            if d == 0:
                clauses = np.array([[self.action_ids[a0], c0 + 1], [self.action_ids[a1], c1 + 1]], dtype=np.int64)
            else:
                clauses = np.array([[self.action_ids[a1], c1 + 1], [self.action_ids[a0], c0 + 1]], dtype=np.int64)
            meta = np.array([2, p0, n0, a0, c0, p1, n1, a1, c1, (r_idx << 1) | d], dtype=np.int64)
            return clauses, meta

        return np.zeros((0, 2), dtype=np.int64), np.full(10, -1, dtype=np.int64)

    def _reinforce_leaf(self, p_idx, n_idx, a_idx, c_idx):
        n_v = int(self.flags[0])
        self.pred_logp[p_idx, a_idx] += ETA_POS
        for ov in range(n_v):
            if ov != p_idx:
                self.pred_logp[ov, a_idx] -= ETA_COMP
                self._renorm_pred(ov)
        self._renorm_pred(p_idx)

        self.num_logp[n_idx, c_idx] += ETA_POS
        for ov in range(n_v):
            if ov != n_idx:
                self.num_logp[ov, c_idx] -= ETA_COMP
                self._renorm_num(ov)
        self._renorm_num(n_idx)

    def _reinforce_conn(self, r_idx, d):
        n_v = int(self.flags[0])
        self.conn_logp[r_idx, d] += ETA_POS
        for ov in range(n_v):
            if ov != r_idx:
                self.conn_logp[ov, d] -= ETA_COMP
                self._renorm_conn(ov)
        self._renorm_conn(r_idx)

    def observe_outcome(self, meta, solved):
        kind = int(meta[0])
        if kind < 0:
            return
        self.flags[3] += 1
        if kind == 1:
            p_idx, n_idx, a_idx, c_idx = int(meta[1]), int(meta[2]), int(meta[3]), int(meta[4])
            if int(solved) == 1:
                self._reinforce_leaf(p_idx, n_idx, a_idx, c_idx)
            else:
                self.refuted_k1[p_idx, n_idx, a_idx, c_idx] = 1
                self.pred_logp[p_idx, a_idx] -= ETA_NEG
                self.num_logp[n_idx, c_idx] -= ETA_NEG
                self._renorm_pred(p_idx)
                self._renorm_num(n_idx)
        elif kind == 2:
            p0, n0, a0, c0 = int(meta[1]), int(meta[2]), int(meta[3]), int(meta[4])
            p1, n1, a1, c1 = int(meta[5]), int(meta[6]), int(meta[7]), int(meta[8])
            packed = int(meta[9])
            r_idx, d = packed >> 1, packed & 1
            if int(solved) == 1:
                self._reinforce_leaf(p0, n0, a0, c0)
                self._reinforce_leaf(p1, n1, a1, c1)
                self._reinforce_conn(r_idx, d)
            else:
                n_a = int(self.flags[1])
                leaves_conf = (
                    float(np.exp(self.pred_logp[p0, a0])) > CONF_THRESH
                    and float(np.exp(self.num_logp[n0, c0])) > CONF_THRESH
                    and float(np.exp(self.pred_logp[p1, a1])) > CONF_THRESH
                    and float(np.exp(self.num_logp[n1, c1])) > CONF_THRESH
                    and n_a > 0
                )
                if leaves_conf:
                    self.conn_logp[r_idx, d] -= ETA_POS
                    self._renorm_conn(r_idx)

    def permute_vocab_ids(self, old_ids, new_ids):
        """Apply a bijective renaming `old_ids[i] -> new_ids[i]` to registered vocab_ids."""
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
            self.action_ids,
            self.pred_logp,
            self.num_logp,
            self.conn_logp,
            self.cal_local_codes,
            self.cal_p_exec,
            self.cal_t_next,
            self.flags,
        ))

    def restore_k8(self, blob):
        arrs = persist.unpack(blob)
        if len(arrs) != 10:
            raise ValueError
        (
            self.k6_counter_params[:],
            self.vocab_ids[:],
            self.action_ids[:],
            self.pred_logp[:],
            self.num_logp[:],
            self.conn_logp[:],
            self.cal_local_codes[:],
            self.cal_p_exec[:],
            self.cal_t_next[:],
            self.flags[:],
        ) = arrs
        self.refuted_k1[:] = 0
        self._init_tie_bias(int(self.flags[5]))
