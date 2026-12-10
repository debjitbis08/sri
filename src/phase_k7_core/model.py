import numpy as np

from .persist import pack, unpack

V_MAX = 64
A_MAX = 16
C_MAX = 8
M_MAX = A_MAX + C_MAX + 1
CONN_COL = A_MAX + C_MAX
L2_M_MAX = 8
L2_PICK, L2_PUT, L2_LIGHT, L2_HEAVY, L2_KEY, L2_BALL, L2_NEG, L2_NUM = range(8)
LOG_HALF = float(-np.log(2.0))


def logsumexp_1d(vals):
    m = float(np.max(vals))
    return m + float(np.log(np.sum(np.exp(vals - m))))


def softmax_1d(vals):
    m = float(np.max(vals))
    ex = np.exp(vals - m)
    return ex / float(np.sum(ex))


def extract_event_blocks(trace):
    blocks = np.full((2, 2), -1, dtype=np.int64)
    if trace.shape[0] == 0:
        return blocks, 0
    n_blocks = 0
    prev_act = -1
    run_len = 0
    for i in range(trace.shape[0]):
        if int(trace[i, 1]) != 1:
            continue
        act = int(trace[i, 0])
        if act == prev_act:
            run_len += 1
        else:
            if prev_act >= 0 and n_blocks < 2:
                blocks[n_blocks, 0] = prev_act
                blocks[n_blocks, 1] = run_len
                n_blocks += 1
            prev_act = act
            run_len = 1
    if prev_act >= 0 and n_blocks < 2:
        blocks[n_blocks, 0] = prev_act
        blocks[n_blocks, 1] = run_len
        n_blocks += 1
    return blocks, n_blocks


class K7LanguageModel:
    def __init__(self):
        self.vocab_ids = np.zeros(V_MAX, dtype=np.int64)
        self.action_ids = np.zeros(A_MAX, dtype=np.int64)
        self.lex_logp = np.full((V_MAX, M_MAX), -np.log(float(M_MAX)), dtype=np.float64)
        self.lex_l2_logp = np.full((V_MAX, L2_M_MAX), -np.log(float(L2_M_MAX)), dtype=np.float64)
        self.struct_vc_dir = np.full(2, LOG_HALF, dtype=np.float64)
        self.struct_seq_dir = np.full(2, LOG_HALF, dtype=np.float64)
        self.struct_l2_dir = np.full(4, LOG_HALF, dtype=np.float64)
        self.k6_counter_params = np.zeros(5, dtype=np.float64)
        self.flags = np.zeros(5, dtype=np.int64)

    def set_k6_counter(self, params):
        self.k6_counter_params = np.array(params, dtype=np.float64, copy=True)

    def reset_struct(self):
        self.struct_vc_dir[:] = LOG_HALF
        self.struct_seq_dir[:] = LOG_HALF
        self.struct_l2_dir[:] = LOG_HALF

    def reset_lex(self):
        self.lex_logp[:, :] = -np.log(float(M_MAX))
        self.lex_l2_logp[:, :] = -np.log(float(L2_M_MAX))

    def lookup_token(self, tok_id):
        n = int(self.flags[3])
        if n == 0:
            return -1
        idx = np.flatnonzero(self.vocab_ids[:n] == int(tok_id))
        return int(idx[0]) if idx.size > 0 else -1

    def register_token(self, tok_id):
        idx = self.lookup_token(tok_id)
        if idx >= 0:
            return idx
        n = int(self.flags[3])
        if n >= V_MAX:
            raise ValueError
        self.vocab_ids[n] = int(tok_id)
        self.flags[3] = n + 1
        return n

    def lookup_action(self, act_id):
        n = int(self.flags[4])
        if n == 0:
            return -1
        idx = np.flatnonzero(self.action_ids[:n] == int(act_id))
        return int(idx[0]) if idx.size > 0 else -1

    def register_action(self, act_id):
        idx = self.lookup_action(act_id)
        if idx >= 0:
            return idx
        n = int(self.flags[4])
        if n >= A_MAX:
            raise ValueError
        self.action_ids[n] = int(act_id)
        self.flags[4] = n + 1
        return n

    def clause_score(self, u, w, a_idx, cnt, d_vc):
        c_col = A_MAX + cnt - 1
        if d_vc == 0:
            return float(self.lex_logp[u, a_idx] + self.lex_logp[w, c_col])
        return float(self.lex_logp[u, c_col] + self.lex_logp[w, a_idx])

    def score_1(self, t0, t1, a_idx, cnt, d_vc):
        return float(self.struct_vc_dir[d_vc]) + self.clause_score(t0, t1, a_idx, cnt, d_vc)

    def score_2(self, t0, t1, t2, t3, t4, a0, n0, a1, n1, d_vc, d_seq):
        if d_seq == 0:
            la, ln, ra, rn = a0, n0, a1, n1
        else:
            la, ln, ra, rn = a1, n1, a0, n0
        return (
            float(self.struct_vc_dir[d_vc])
            + float(self.struct_seq_dir[d_seq])
            + float(self.lex_logp[t2, CONN_COL])
            + self.clause_score(t0, t1, la, ln, d_vc)
            + self.clause_score(t3, t4, ra, rn, d_vc)
        )

    def _prepare_dataset(self, tokens_batch, blocks_batch, n_blocks_arr, solved_mask):
        n_eps = tokens_batch.shape[0]
        tok_idx_list = []
        blk_idx_list = []
        for i in range(n_eps):
            if int(solved_mask[i]) != 1:
                continue
            raw_toks = tokens_batch[i]
            nonpad = raw_toks[raw_toks != 0]
            if nonpad.size not in (2, 5):
                continue
            t_idx = np.array([self.register_token(int(t)) for t in nonpad], dtype=np.int64)
            nb = int(n_blocks_arr[i])
            if nb <= 0:
                continue
            b_idx = np.full((nb, 2), -1, dtype=np.int64)
            valid = True
            for j in range(nb):
                aid = int(blocks_batch[i, j, 0])
                cnt = int(blocks_batch[i, j, 1])
                if aid < 0 or cnt <= 0 or cnt > C_MAX:
                    valid = False
                    break
                b_idx[j, 0] = self.register_action(aid)
                b_idx[j, 1] = cnt
            if valid:
                tok_idx_list.append(t_idx)
                blk_idx_list.append(b_idx)
        return tok_idx_list, blk_idx_list

    def _normalize_lex(self, counts, alpha, prev_n_vocab):
        if int(self.flags[1]) == 1:
            return
        n_v = int(self.flags[3])
        start_v = prev_n_vocab if int(self.flags[2]) == 1 else 0
        for v in range(start_v, n_v):
            row = counts[v] + alpha
            self.lex_logp[v] = np.log(row / float(np.sum(row)))

    def _normalize_struct(self, vc_counts, seq_counts, alpha):
        if int(self.flags[0]) == 1:
            return
        vc = vc_counts + alpha
        sq = seq_counts + alpha
        self.struct_vc_dir = np.log(vc / float(np.sum(vc)))
        self.struct_seq_dir = np.log(sq / float(np.sum(sq)))

    def _init_cooccurrence(self, tok_idx_list, blk_idx_list, alpha_init, prev_n_vocab):
        n_v = int(self.flags[3])
        co = np.zeros((n_v, M_MAX), dtype=np.float64)
        for t_idx, b_idx in zip(tok_idx_list, blk_idx_list):
            if t_idx.size == 2 and b_idx.shape[0] == 1:
                a0, n0 = int(b_idx[0, 0]), int(b_idx[0, 1])
                for v in np.unique(t_idx):
                    co[int(v), a0] += 1.0
                    co[int(v), A_MAX + n0 - 1] += 1.0
            elif t_idx.size == 5 and b_idx.shape[0] == 2:
                a0, n0 = int(b_idx[0, 0]), int(b_idx[0, 1])
                a1, n1 = int(b_idx[1, 0]), int(b_idx[1, 1])
                for v in np.unique(t_idx):
                    co[int(v), a0] += 1.0
                    co[int(v), A_MAX + n0 - 1] += 1.0
                    co[int(v), a1] += 1.0
                    co[int(v), A_MAX + n1 - 1] += 1.0
                    co[int(v), CONN_COL] += 1.0
        self._normalize_lex(co, alpha_init, prev_n_vocab)
        if int(self.flags[0]) == 0:
            self.struct_vc_dir[:] = LOG_HALF
            self.struct_seq_dir[:] = LOG_HALF

    def _e_step_and_ll(self, tok_idx_list, blk_idx_list):
        n_v = int(self.flags[3])
        e_lex = np.zeros((n_v, M_MAX), dtype=np.float64)
        e_vc = np.zeros(2, dtype=np.float64)
        e_seq = np.zeros(2, dtype=np.float64)
        total_ll = 0.0

        for t_idx, b_idx in zip(tok_idx_list, blk_idx_list):
            if t_idx.size == 2 and b_idx.shape[0] == 1:
                t0, t1 = int(t_idx[0]), int(t_idx[1])
                a0, n0 = int(b_idx[0, 0]), int(b_idx[0, 1])
                scores = np.array(
                    [
                        self.score_1(t0, t1, a0, n0, 0),
                        self.score_1(t0, t1, a0, n0, 1),
                    ],
                    dtype=np.float64,
                )
                total_ll += logsumexp_1d(scores)
                q = softmax_1d(scores)
                e_vc += q
                c_col = A_MAX + n0 - 1
                e_lex[t0, a0] += q[0]
                e_lex[t1, c_col] += q[0]
                e_lex[t0, c_col] += q[1]
                e_lex[t1, a0] += q[1]
            elif t_idx.size == 5:
                t0, t1, t2, t3, t4 = (int(t_idx[k]) for k in range(5))
                if b_idx.shape[0] == 2:
                    splits = ((int(b_idx[0, 0]), int(b_idx[0, 1]), int(b_idx[1, 0]), int(b_idx[1, 1])),)
                    log_sp = 0.0
                elif b_idx.shape[0] == 1 and int(b_idx[0, 1]) >= 2:
                    a_tot = int(b_idx[0, 0])
                    n_tot = int(b_idx[0, 1])
                    splits = tuple((a_tot, k, a_tot, n_tot - k) for k in range(1, n_tot))
                    log_sp = float(-np.log(float(len(splits))))
                else:
                    continue
                n_cand = 4 * len(splits)
                scores = np.empty(n_cand, dtype=np.float64)
                meta = []
                idx = 0
                for a0, n0, a1, n1 in splits:
                    for d_vc in (0, 1):
                        for d_seq in (0, 1):
                            scores[idx] = self.score_2(t0, t1, t2, t3, t4, a0, n0, a1, n1, d_vc, d_seq) + log_sp
                            meta.append((a0, n0, a1, n1, d_vc, d_seq))
                            idx += 1
                total_ll += logsumexp_1d(scores)
                q = softmax_1d(scores)
                for p, (a0, n0, a1, n1, d_vc, d_seq) in zip(q, meta):
                    e_vc[d_vc] += p
                    e_seq[d_seq] += p
                    e_lex[t2, CONN_COL] += p
                    if d_seq == 0:
                        la, ln, ra, rn = a0, n0, a1, n1
                    else:
                        la, ln, ra, rn = a1, n1, a0, n0
                    lc = A_MAX + ln - 1
                    rc = A_MAX + rn - 1
                    if d_vc == 0:
                        e_lex[t0, la] += p
                        e_lex[t1, lc] += p
                        e_lex[t3, ra] += p
                        e_lex[t4, rc] += p
                    else:
                        e_lex[t0, lc] += p
                        e_lex[t1, la] += p
                        e_lex[t3, rc] += p
                        e_lex[t4, ra] += p
        return e_lex, e_vc, e_seq, total_ll

    def fit_em(
        self,
        tokens_batch,
        blocks_batch,
        n_blocks_arr,
        solved_mask,
        *,
        n_iters=15,
        alpha_init=0.1,
        alpha_m=0.05,
        skip_init=False,
    ):
        prev_n_vocab = int(self.flags[3])
        tok_idx_list, blk_idx_list = self._prepare_dataset(
            tokens_batch, blocks_batch, n_blocks_arr, solved_mask
        )
        if not tok_idx_list:
            return np.array([0.0, 0.0, 0.0], dtype=np.float64)
        if not skip_init:
            self._init_cooccurrence(tok_idx_list, blk_idx_list, alpha_init, prev_n_vocab)
        init_ll = 0.0
        final_ll = 0.0
        for it in range(int(n_iters)):
            e_lex, e_vc, e_seq, ll = self._e_step_and_ll(tok_idx_list, blk_idx_list)
            if it == 0:
                init_ll = ll
            final_ll = ll
            self._normalize_lex(e_lex, alpha_m, prev_n_vocab)
            self._normalize_struct(e_vc, e_seq, alpha_m)
        _, _, _, final_ll = self._e_step_and_ll(tok_idx_list, blk_idx_list)
        return np.array([init_ll, final_ll, float(n_iters)], dtype=np.float64)

    def fit_enum_4dir(
        self,
        tokens_batch,
        blocks_batch,
        n_blocks_arr,
        solved_mask,
        *,
        alpha_m=0.05,
    ):
        prev_n_vocab = int(self.flags[3])
        tok_idx_list, blk_idx_list = self._prepare_dataset(
            tokens_batch, blocks_batch, n_blocks_arr, solved_mask
        )
        if not tok_idx_list:
            return np.zeros(4, dtype=np.float64)
        n_v = int(self.flags[3])
        lls = np.full(4, -1e30, dtype=np.float64)
        best_ll = -1e30
        best_lex = None
        best_dirs = (0, 0)

        idx = 0
        for d_vc in (0, 1):
            for d_seq in (0, 1):
                c_lex = np.zeros((n_v, M_MAX), dtype=np.float64)
                for t_idx, b_idx in zip(tok_idx_list, blk_idx_list):
                    if t_idx.size == 2 and b_idx.shape[0] == 1:
                        t0, t1 = int(t_idx[0]), int(t_idx[1])
                        a0, n0 = int(b_idx[0, 0]), int(b_idx[0, 1])
                        c_col = A_MAX + n0 - 1
                        if d_vc == 0:
                            c_lex[t0, a0] += 1.0
                            c_lex[t1, c_col] += 1.0
                        else:
                            c_lex[t0, c_col] += 1.0
                            c_lex[t1, a0] += 1.0
                    elif t_idx.size == 5:
                        t0, t1, t2, t3, t4 = (int(t_idx[k]) for k in range(5))
                        if b_idx.shape[0] == 2:
                            splits = ((int(b_idx[0, 0]), int(b_idx[0, 1]), int(b_idx[1, 0]), int(b_idx[1, 1])),)
                        elif b_idx.shape[0] == 1 and int(b_idx[0, 1]) >= 2:
                            a_tot = int(b_idx[0, 0])
                            n_tot = int(b_idx[0, 1])
                            splits = tuple((a_tot, k, a_tot, n_tot - k) for k in range(1, n_tot))
                        else:
                            continue
                        w_sp = 1.0 / float(len(splits))
                        c_lex[t2, CONN_COL] += 1.0
                        for a0, n0, a1, n1 in splits:
                            if d_seq == 0:
                                la, ln, ra, rn = a0, n0, a1, n1
                            else:
                                la, ln, ra, rn = a1, n1, a0, n0
                            lc = A_MAX + ln - 1
                            rc = A_MAX + rn - 1
                            if d_vc == 0:
                                c_lex[t0, la] += w_sp
                                c_lex[t1, lc] += w_sp
                                c_lex[t3, ra] += w_sp
                                c_lex[t4, rc] += w_sp
                            else:
                                c_lex[t0, lc] += w_sp
                                c_lex[t1, la] += w_sp
                                c_lex[t3, rc] += w_sp
                                c_lex[t4, ra] += w_sp

                self._normalize_lex(c_lex, alpha_m, prev_n_vocab)
                vc_c = np.zeros(2, dtype=np.float64)
                sq_c = np.zeros(2, dtype=np.float64)
                vc_c[d_vc] = float(len(tok_idx_list))
                sq_c[d_seq] = float(len(tok_idx_list))
                self._normalize_struct(vc_c, sq_c, alpha_m)
                _, _, _, ll = self._e_step_and_ll(tok_idx_list, blk_idx_list)
                lls[idx] = ll
                if ll > best_ll:
                    best_ll = ll
                    best_lex = self.lex_logp.copy()
                    best_dirs = (d_vc, d_seq)
                idx += 1

        self.lex_logp[:, :] = best_lex
        vc_c = np.zeros(2, dtype=np.float64)
        sq_c = np.zeros(2, dtype=np.float64)
        vc_c[best_dirs[0]] = float(len(tok_idx_list))
        sq_c[best_dirs[1]] = float(len(tok_idx_list))
        self._normalize_struct(vc_c, sq_c, alpha_m)
        return lls

    def _best_clause_for_dir(self, u, w, d_vc, n_acts):
        best_s = -1e30
        best_a = 0
        best_n = 1
        for a in range(n_acts):
            for n in range(1, C_MAX + 1):
                s = self.clause_score(u, w, a, n, d_vc)
                if s > best_s:
                    best_s = s
                    best_a = a
                    best_n = n
        return best_a, best_n, best_s

    def decode(self, tokens):
        goal = np.array([[-1, 0], [-1, 0]], dtype=np.int64)
        n_acts = int(self.flags[4])
        if n_acts == 0:
            return goal
        nonpad = tokens[tokens != 0]
        if nonpad.size == 2:
            t0 = self.lookup_token(int(nonpad[0]))
            t1 = self.lookup_token(int(nonpad[1]))
            if t0 < 0 or t1 < 0:
                return goal
            best_s = -1e30
            best_a = 0
            best_n = 1
            for d_vc in (0, 1):
                a, n, cs = self._best_clause_for_dir(t0, t1, d_vc, n_acts)
                s = float(self.struct_vc_dir[d_vc]) + cs
                if s > best_s:
                    best_s = s
                    best_a = a
                    best_n = n
            goal[0, 0] = int(self.action_ids[best_a])
            goal[0, 1] = int(best_n)
            return goal

        if nonpad.size == 5:
            ts = [self.lookup_token(int(nonpad[k])) for k in range(5)]
            if any(t < 0 for t in ts):
                return goal
            t0, t1, t2, t3, t4 = ts
            best_s = -1e30
            best_tuple = (0, 1, 0, 1)
            for d_vc in (0, 1):
                la, ln, ls = self._best_clause_for_dir(t0, t1, d_vc, n_acts)
                ra, rn, rs = self._best_clause_for_dir(t3, t4, d_vc, n_acts)
                for d_seq in (0, 1):
                    s = (
                        float(self.struct_vc_dir[d_vc])
                        + float(self.struct_seq_dir[d_seq])
                        + float(self.lex_logp[t2, CONN_COL])
                        + ls
                        + rs
                    )
                    if s > best_s:
                        best_s = s
                        if d_seq == 0:
                            best_tuple = (la, ln, ra, rn)
                        else:
                            best_tuple = (ra, rn, la, ln)
            goal[0, 0] = int(self.action_ids[best_tuple[0]])
            goal[0, 1] = int(best_tuple[1])
            goal[1, 0] = int(self.action_ids[best_tuple[2]])
            goal[1, 1] = int(best_tuple[3])
            return goal
        return goal

    def _l2_np_alignments(self, np_toks, req_shape, req_load):
        """Return list of (score, d_mr, d_neg, token_meaning_pairs) under unified L2 model."""
        out = []
        if np_toks.size == 2:
            u, w = int(np_toks[0]), int(np_toks[1])
            m_ld = L2_LIGHT + req_load
            m_sh = L2_KEY + req_shape
            s0 = float(self.struct_l2_dir[0] + self.lex_l2_logp[u, m_ld] + self.lex_l2_logp[w, m_sh])
            out.append((s0, 0, -1, ((u, m_ld), (w, m_sh))))
            s1 = float(self.struct_l2_dir[1] + self.lex_l2_logp[u, m_sh] + self.lex_l2_logp[w, m_ld])
            out.append((s1, 1, -1, ((u, m_sh), (w, m_ld))))
            return out
        if np_toks.size == 3:
            u0, u1, u2 = int(np_toks[0]), int(np_toks[1]), int(np_toks[2])
            # d_neg=0: prefix NEG attaches right -> p_neg in {0, 1}
            # d_neg=1: postfix NEG attaches left -> p_neg in {1, 2}
            neg_configs = (
                (0, u0, u1, True, u2, False),
                (0, u1, u0, False, u2, True),
                (1, u1, u0, True, u2, False),
                (1, u2, u0, False, u1, True),
            )
            for d_neg, t_neg, tx, neg_x, ty, neg_y in neg_configs:
                base = float(self.struct_l2_dir[2 + d_neg] + self.lex_l2_logp[t_neg, L2_NEG])
                # d_mr=0: x is MOD, y is ROLE
                ld0 = (1 - req_load) if neg_x else req_load
                sh0 = (1 - req_shape) if neg_y else req_shape
                s0 = base + float(
                    self.struct_l2_dir[0]
                    + self.lex_l2_logp[tx, L2_LIGHT + ld0]
                    + self.lex_l2_logp[ty, L2_KEY + sh0]
                )
                out.append((s0, 0, d_neg, ((t_neg, L2_NEG), (tx, L2_LIGHT + ld0), (ty, L2_KEY + sh0))))
                # d_mr=1: x is ROLE, y is MOD
                sh1 = (1 - req_shape) if neg_x else req_shape
                ld1 = (1 - req_load) if neg_y else req_load
                s1 = base + float(
                    self.struct_l2_dir[1]
                    + self.lex_l2_logp[tx, L2_KEY + sh1]
                    + self.lex_l2_logp[ty, L2_LIGHT + ld1]
                )
                out.append((s1, 1, d_neg, ((t_neg, L2_NEG), (tx, L2_KEY + sh1), (ty, L2_LIGHT + ld1))))
        return out

    def fit_l2_em(self, tokens_batch, targets_batch, solved_mask, *, n_iters=15, alpha_init=0.1, alpha_m=0.05):
        """Fit unified L2 (MOD, ROLE, NEG, PICK/PUT) EM using shared L1 numerals in lex_logp."""
        n_eps = tokens_batch.shape[0]
        samples = []
        for i in range(n_eps):
            if int(solved_mask[i]) != 1:
                continue
            raw = tokens_batch[i]
            nonpad = raw[raw != 0]
            if nonpad.size not in (3, 4, 5):
                continue
            t_idx = np.array([self.register_token(int(t)) for t in nonpad], dtype=np.int64)
            verb, cnt, sh, ld = (int(targets_batch[i, k]) for k in range(4))
            if verb not in (0, 1) or cnt <= 0 or sh < 0 or ld < 0:
                continue
            samples.append((t_idx, verb, cnt, sh, ld))
        if not samples:
            return np.array([0.0, 0.0, 0.0], dtype=np.float64)

        n_v = int(self.flags[3])
        # Smoothed cross-situational co-occurrence initialization on L2
        co = np.zeros((n_v, L2_M_MAX), dtype=np.float64)
        for t_idx, verb, cnt, sh, ld in samples:
            uniq = np.unique(t_idx)
            is_neg = (verb == 0 and t_idx.size == 4) or (verb == 1 and t_idx.size == 5)
            for v in uniq:
                vi = int(v)
                co[vi, L2_PICK if verb == 0 else L2_PUT] += 1.0
                if not is_neg:
                    co[vi, L2_LIGHT + ld] += 1.0
                    co[vi, L2_KEY + sh] += 1.0
                else:
                    co[vi, L2_NEG] += 1.0
                if verb == 1:
                    co[vi, L2_NUM] += 1.0
        for v in range(n_v):
            row = co[v] + alpha_init
            self.lex_l2_logp[v] = np.log(row / float(np.sum(row)))
        if int(self.flags[0]) == 0:
            self.struct_l2_dir[:] = LOG_HALF

        init_ll = 0.0
        final_ll = 0.0
        for it in range(int(n_iters)):
            e_l2 = np.zeros((n_v, L2_M_MAX), dtype=np.float64)
            e_mr = np.zeros(2, dtype=np.float64)
            e_neg = np.zeros(2, dtype=np.float64)
            ll = 0.0
            for t_idx, verb, cnt, sh, ld in samples:
                if verb == 0:
                    np_toks = t_idx[1:]
                    prefix_s = float(self.lex_l2_logp[int(t_idx[0]), L2_PICK])
                    pref_pairs = ((int(t_idx[0]), L2_PICK),)
                else:
                    np_toks = t_idx[2:]
                    prefix_s = float(
                        self.lex_l2_logp[int(t_idx[0]), L2_PUT]
                        + self.lex_l2_logp[int(t_idx[1]), L2_NUM]
                        + self.lex_logp[int(t_idx[1]), A_MAX + cnt - 1]
                    )
                    pref_pairs = ((int(t_idx[0]), L2_PUT), (int(t_idx[1]), L2_NUM))
                aligns = self._l2_np_alignments(np_toks, sh, ld)
                if not aligns:
                    continue
                scores = np.array([prefix_s + a[0] for a in aligns], dtype=np.float64)
                ll += logsumexp_1d(scores)
                q = softmax_1d(scores)
                for tv, tm in pref_pairs:
                    e_l2[tv, tm] += 1.0
                for p, (_, d_mr, d_neg, pairs) in zip(q, aligns):
                    e_mr[d_mr] += p
                    if d_neg >= 0:
                        e_neg[d_neg] += p
                    for tv, tm in pairs:
                        e_l2[tv, tm] += p
            if it == 0:
                init_ll = ll
            final_ll = ll
            if int(self.flags[1]) == 0:
                for v in range(n_v):
                    row = e_l2[v] + alpha_m
                    self.lex_l2_logp[v] = np.log(row / float(np.sum(row)))
            if int(self.flags[0]) == 0:
                mr = e_mr + alpha_m
                ng = e_neg + alpha_m
                self.struct_l2_dir[0:2] = np.log(mr / float(np.sum(mr)))
                self.struct_l2_dir[2:4] = np.log(ng / float(np.sum(ng)))
        return np.array([init_ll, final_ll, float(n_iters)], dtype=np.float64)

    def decode_l2(self, tokens):
        """Exact MAP decode under the unified L2 model, reusing shared L1 numerals from lex_logp."""
        goal = np.array([-1, 0, -1, -1], dtype=np.int64)
        nonpad = tokens[tokens != 0]
        if nonpad.size not in (3, 4, 5):
            return goal
        t_idx = np.array([self.lookup_token(int(t)) for t in nonpad], dtype=np.int64)
        if np.any(t_idx < 0):
            return goal

        best_s = -1e30
        best_g = (-1, 0, -1, -1)
        # Candidate verb=PICK (0) when len in {3, 4}
        if t_idx.size in (3, 4):
            np_toks = t_idx[1:]
            pref_s = float(self.lex_l2_logp[int(t_idx[0]), L2_PICK])
            for sh in (0, 1):
                for ld in (0, 1):
                    for s_np, _, _, _ in self._l2_np_alignments(np_toks, sh, ld):
                        s = pref_s + s_np
                        if s > best_s:
                            best_s = s
                            best_g = (0, 1, sh, ld)
        # Candidate verb=PUT (1) when len in {4, 5}
        if t_idx.size in (4, 5):
            np_toks = t_idx[2:]
            v_s = float(self.lex_l2_logp[int(t_idx[0]), L2_PUT] + self.lex_l2_logp[int(t_idx[1]), L2_NUM])
            for cnt in range(1, C_MAX + 1):
                pref_s = v_s + float(self.lex_logp[int(t_idx[1]), A_MAX + cnt - 1])
                for sh in (0, 1):
                    for ld in (0, 1):
                        for s_np, _, _, _ in self._l2_np_alignments(np_toks, sh, ld):
                            s = pref_s + s_np
                            if s > best_s:
                                best_s = s
                                best_g = (1, cnt, sh, ld)
        goal[:] = best_g
        return goal

    def export_k7(self):
        return pack(
            [
                self.vocab_ids,
                self.action_ids,
                self.lex_logp,
                self.lex_l2_logp,
                self.struct_vc_dir,
                self.struct_seq_dir,
                self.struct_l2_dir,
                self.k6_counter_params,
                self.flags,
            ]
        )

    def restore_k7(self, blob):
        arrs = unpack(blob)
        self.vocab_ids = arrs[0].copy()
        self.action_ids = arrs[1].copy()
        self.lex_logp = arrs[2].copy()
        self.lex_l2_logp = arrs[3].copy()
        self.struct_vc_dir = arrs[4].copy()
        self.struct_seq_dir = arrs[5].copy()
        self.struct_l2_dir = arrs[6].copy()
        self.k6_counter_params = arrs[7].copy()
        self.flags = arrs[8].copy()
