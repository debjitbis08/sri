import numpy as np

from src.phase_k6_core.counter import EVENTS, EVT_INC, EVT_NULL, rollout, stop

HYP_RELEASED = 0
HYP_RECIP_CHANGED = 1
HYP_DROP_AT_RECIP = 2
HYP_RELEASED_AND_RECIP = 3
N_HYPS = 4


def encode_step_event(hyp_id, load_pre, load_post, disc_pre, disc_post, act_id, drop_act_id, away_code):
    released = np.isfinite(load_pre) and (not np.isfinite(load_post))
    recip_changed = int(disc_post[2, 2]) != int(disc_pre[2, 2])
    at_recip = int(disc_pre[1, 2]) != int(away_code)
    h = int(hyp_id)
    if h == HYP_RELEASED:
        return EVT_INC if released else EVT_NULL
    if h == HYP_RECIP_CHANGED:
        return EVT_INC if recip_changed else EVT_NULL
    if h == HYP_DROP_AT_RECIP:
        return EVT_INC if (int(act_id) == int(drop_act_id) and at_recip) else EVT_NULL
    if h == HYP_RELEASED_AND_RECIP:
        return EVT_INC if (released and recip_changed) else EVT_NULL
    return EVT_NULL


def encode_trace_events(hyp_id, loads, discs, acts, drop_act_id, away_code):
    n_steps = int(acts.shape[0])
    out = np.full(n_steps, EVT_NULL, dtype=np.int64)
    for t in range(n_steps):
        out[t] = encode_step_event(
            hyp_id,
            float(loads[t]),
            float(loads[t + 1]),
            discs[t],
            discs[t + 1],
            int(acts[t]),
            drop_act_id,
            away_code,
        )
    return out


class RawTraceEventEncoder:
    def __init__(self):
        self.hyp_scores = np.zeros(N_HYPS, dtype=np.int64)
        self.hyp_refuted = np.zeros(N_HYPS, dtype=np.uint8)
        self.selected_hyp = np.zeros(1, dtype=np.int64)
        self.meta_ids = np.full(2, -1, dtype=np.int64)  # [drop_act_id, away_code]

    def fit_from_traces(self, k6_params, traces_loads, traces_discs, traces_acts, targets, solved_bits, drop_act_id, away_code):
        self.meta_ids[0] = int(drop_act_id)
        self.meta_ids[1] = int(away_code)
        self.hyp_scores[:] = 0
        self.hyp_refuted[:] = 0
        n_tr = len(targets)
        for h in range(N_HYPS):
            for i in range(n_tr):
                evts = encode_trace_events(
                    h, traces_loads[i], traces_discs[i], traces_acts[i], drop_act_id, away_code
                )
                # Exclude final DONE step from counter rollout
                seq = EVENTS[evts[:-1]] if evts.size > 0 else np.zeros((0, 3), dtype=np.float64)
                val = rollout(k6_params, seq)
                pred_ok = int(stop(k6_params, val, float(targets[i])))
                if pred_ok == int(solved_bits[i]):
                    self.hyp_scores[h] += 1
                else:
                    self.hyp_refuted[h] = 1
        un_ref = np.flatnonzero(self.hyp_refuted == 0)
        if un_ref.size > 0:
            self.selected_hyp[0] = int(un_ref[0])
        else:
            self.selected_hyp[0] = int(np.argmax(self.hyp_scores))
        return int(self.selected_hyp[0])

    def step_event(self, load_pre, load_post, disc_pre, disc_post, act_id):
        return encode_step_event(
            int(self.selected_hyp[0]),
            load_pre,
            load_post,
            disc_pre,
            disc_post,
            act_id,
            int(self.meta_ids[0]),
            int(self.meta_ids[1]),
        )
