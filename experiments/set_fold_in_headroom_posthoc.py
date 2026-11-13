"""Fold-in headroom v1, post hoc read on the saved states (not part of the frozen contract's readings).

For each base and seed, on the unaffected old queries (oracle types):
  direction   changed answers split by correctness before and after (right->wrong, wrong->right, wrong->wrong, and
              right->right, which can only be a change in the meaningless flag and should be zero)
  overlap     how far the sets of changed queries coincide between a continuation and its introduction arm, between
              the early and the verdict snapshot of one continuation, and between ops and all continuations


Added fit (outside the contract): v1's frozen-operator `fold-in-bce` at d = 384 continued to 9,000 updates, the
counterpart of the contract's d512 `bce-frozen` extended read. Its 2,250 codes must equal v1's saved codes.

  .venv/bin/python -m experiments.set_fold_in_headroom_posthoc
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json
import multiprocessing
import resource
import subprocess
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import set_new_entities as NE
from experiments import set_extensible_base as XB
from experiments import set_coadaptive_fold_in as CO
from experiments import set_fold_in_headroom as H

ROOT, nc = H.ROOT, H.nc
NAME = 'set-fold-in-headroom-posthoc'
SEEDS = (450, 451, 452, 453)
READS = {'d384': (('continue-ops', 2000), ('continue-ops', 16000), ('continue-all', 16000),
                  ('ops-interleaved', 18000), ('all-interleaved', 18000), ('bce-frozen', 2250)),
         'd512': (('continue-ops', 2000), ('continue-ops', 16000), ('continue-all', 16000),
                  ('ops-interleaved', 18000), ('all-interleaved', 18000), ('bce-frozen', 2250),
                  ('bce-frozen', 9000)),
         'd384-long': (('continue-ops', 2000), ('continue-ops', 16000), ('ops-interleaved', 18000))}
PAIRS = (('continue-ops@16000', 'ops-interleaved@18000'), ('continue-all@16000', 'all-interleaved@18000'),
         ('continue-ops@2000', 'continue-ops@16000'), ('continue-ops@16000', 'continue-all@16000'),
         ('continue-ops@16000', 'bce-frozen@2250'))


def state(base, arm, step, seed):
    if base == 'd384' and arm in ('ops-interleaved', 'all-interleaved', 'bce-frozen'):
        sds, _, files, _ = H.stored(f'reread-{arm}', seed)
        return sds[str(step)]
    _, res, _ = DUR.load(H.RUNS / 'done' / f'{H.key_of((base, arm, seed))}.json.gz')
    ck = res['states'][str(step)]
    assert nc.sha256(ROOT / ck['file']) == ck['sha256']
    return torch.load(ROOT / ck['file'], weights_only=True)


def flat(items, preds, tru, unaff):
    """Per query over the whole old suite: kind, unaffected, prediction key, correct."""
    kind, un, ml, pr, ok = [], [], [], [], []
    for (ts, lab, S), (m, p), (tm, y), u in zip(items, preds, tru, unaff):
        kind.append(np.full(len(S), lab.startswith('chain/')))
        un.append(u)
        ml.append(m)
        pr.append(p)
        ok.append((m == tm) & ((p == y).all(1) | tm))
    return np.concatenate(kind), np.concatenate(un), ml, pr, np.concatenate(ok)


def changed(ml0, pr0, ml1, pr1):
    return np.concatenate([(a != b) | (p != q).any(1) for a, p, b, q in zip(ml0, pr0, ml1, pr1)])


def one(base, seed):
    b = H.load_base(base, seed)
    w, prob, pre_sys, groups, (oi, op, ot, ob) = H.context(b)
    unaff = [(ta == tb) & (ya == yb).all(1) for (ta, ya), (tb, yb) in zip(ot, ob)]
    chain, un, ml0, pr0, ok0 = flat(oi, op, ot, unaff)
    newmask = np.zeros(w.n, bool)
    newmask[prob.fitted_np] = True
    out, ch = {'unaffected': {'hop': int((un & ~chain).sum()), 'chain': int((un & chain).sum())},
               'base_wrong': {'hop': int((un & ~chain & ~ok0).sum()), 'chain': int((un & chain & ~ok0).sum())},
               'reads': {}, 'overlap': {}}, {}
    for arm, step in READS[base]:
        sd = H.full_state(b, state(base, arm, step, seed))
        b2, p2 = CO.moved(b, prob, sd)
        has_new = arm not in H.CONT
        E = p2.E0.index_put((p2.fitted,), sd['X']).detach() if has_new else p2.E0
        sysm = NE.Sys(b2, E, np.ones(w.n, bool) if has_new else ~newmask)
        post = NE.predict(XB.oracle_ex(b2, w, sysm), oi)
        _, _, ml1, pr1, ok1 = flat(oi, post, ot, unaff)
        c = changed(ml0, pr0, ml1, pr1) & un
        ch[f'{arm}@{step}'] = c
        r = {}
        for name, m in (('hop', ~chain), ('chain', chain)):
            r[name] = {'changed': int((c & m).sum()),
                       'right_to_wrong': int((c & m & ok0 & ~ok1).sum()),
                       'wrong_to_right': int((c & m & ~ok0 & ok1).sum()),
                       'wrong_to_wrong': int((c & m & ~ok0 & ~ok1).sum()),
                       'right_to_right': int((c & m & ok0 & ok1).sum()),
                       'wrong_after': int((un & m & ~ok1).sum())}
        out['reads'][f'{arm}@{step}'] = r
    for a, b_ in PAIRS:
        if a in ch and b_ in ch:
            both = int((ch[a] & ch[b_]).sum())
            out['overlap'][f'{a}|{b_}'] = {'a': int(ch[a].sum()), 'b': int(ch[b_].sum()), 'both': both,
                                          'share_of_a': both / max(int(ch[a].sum()), 1),
                                          'share_of_b': both / max(int(ch[b_].sum()), 1)}
    return out


def direction(oi, op, ot, unaff, post):
    chain, un, ml0, pr0, ok0 = flat(oi, op, ot, unaff)
    _, _, ml1, pr1, ok1 = flat(oi, post, ot, unaff)
    c = changed(ml0, pr0, ml1, pr1) & un
    return {name: {'changed': int((c & m).sum()), 'right_to_wrong': int((c & m & ok0 & ~ok1).sum()),
                   'wrong_to_right': int((c & m & ~ok0 & ok1).sum()),
                   'wrong_to_wrong': int((c & m & ~ok0 & ~ok1).sum())}
            for name, m in (('hop', ~chain), ('chain', chain))}


def bce_d384(seed):
    """v1's fold-in-bce at d384 on v1's streams, to 9,000 updates; evaluated as the contract's bce-frozen arm."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    b = H.load_base('d384', seed)
    w, prob, pre_sys, groups, old = H.context(b)
    codes, log, tfit = NE.fold_in(prob, [seed] + NE.stream_of('detached', 'all', 'fold-in-bce'), (2250, 9000),
                                  H.LOSS, False)
    v1 = H.stored('reread-bce-frozen', seed)[0]['2250']['X']
    out = {'reproduces_v1_codes_at_2250': bool(torch.equal(codes[2250], v1)), 'snapshots': {},
           'ms_per_update': 1000 * tfit / 9000}
    oi, op, ot, ob = old
    unaff = [(ta == tb) & (ya == yb).all(1) for (ta, ya), (tb, yb) in zip(ot, ob)]
    for step, X in codes.items():
        ev = H.evaluate(b, w, prob, {'X': X}, groups, old, pre_sys, True)
        sd = H.full_state(b, {'X': X})
        b2, p2 = CO.moved(b, prob, sd)
        sysm = NE.Sys(b2, p2.E0.index_put((p2.fitted,), X).detach(), np.ones(w.n, bool))
        post = NE.predict(XB.oracle_ex(b2, w, sysm), oi)
        out['snapshots'][str(step)] = {
            'R_changed': ev['retention']['changed_fraction'], 'R_pass': ev['retention']['pass'],
            'P1': ev['placement']['P1']['nonempty_f1'], 'P1_pass': ev['placement']['P1']['pass'],
            'P2': ev['placement']['P2']['chain_f1'], 'P2_pass': ev['placement']['P2']['pass'],
            'cold_P1': ev['cold']['nonempty_f1'], 'change_split': ev['change_split'],
            'gain_parent': ev['gain']['rel']['parent/fwd']['projection_gain_median'],
            'gain_child': ev['gain']['rel']['child/fwd']['projection_gain_median'],
            'direction': direction(oi, op, ot, unaff, post)}
    out['wall_seconds'] = time.perf_counter() - t0
    return seed, out


def main():
    torch.set_num_threads(1)
    w_, c_ = time.perf_counter(), time.process_time()
    with multiprocessing.get_context('fork').Pool(4) as pool:
        extra = dict(pool.map(bce_d384, SEEDS))
    t_extra = time.perf_counter() - w_
    res = {base: {str(s): one(base, s) for s in SEEDS} for base in READS}
    res['bce_frozen_d384_to_9000'] = {str(s): extra[s] for s in SEEDS}
    (ROOT / 'reports' / f'{NAME}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + '\n')
    rt = {'command': '.venv/bin/python -m experiments.set_fold_in_headroom_posthoc',
          'script_sha256': nc.sha256(__file__),
          'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
          'wall_seconds': time.perf_counter() - w_, 'cpu_seconds': time.process_time() - c_,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'selection': 'none',
          'fits': 4, 'optimizer_updates': 36000, 'added_fit_wall_seconds_4_workers': t_extra,
          'added_fit_worker_wall_seconds': {str(s): extra[s]['wall_seconds'] for s in SEEDS},
          'children_peak_rss_kib_max': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          'states_read': sum(len(v) for v in READS.values()) * len(SEEDS), 'torch_threads': 1,
          'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__}
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(json.dumps(rt, indent=2, sort_keys=True) + '\n')
    for s, o in res['bce_frozen_d384_to_9000'].items():
        print('bce d384', s, 'v1 codes reproduced', o['reproduces_v1_codes_at_2250'],
              {k: (round(v['R_changed'], 4), v['R_pass'], round(v['P1'], 4), v['P1_pass'], round(v['P2'], 4),
                   v['direction']) for k, v in o['snapshots'].items()})
    for base, v in res.items():
        if base not in READS:
            continue
        for s, o in v.items():
            print(base, s, 'base wrong', o['base_wrong'], 'unaffected', o['unaffected'])
            for k, r in o['reads'].items():
                print('   ', k, 'hop', r['hop'], 'chain', r['chain'])
            for k, r in o['overlap'].items():
                print('    overlap', k, r['a'], r['b'], r['both'], round(r['share_of_a'], 2), round(r['share_of_b'], 2))
    print('Wall seconds:', rt['wall_seconds'])


if __name__ == '__main__':
    main()
