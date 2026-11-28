"""Interface and chains contract: docs/memory-interface-v6-interface-contract.md. The snap pilot's design, option (a)
only: the seeded `noise` heads (mix2-cos, kb4, annealed branch-score noise) with the `plain-co` and `noisy-co` K-query
snaps trained alongside on E_v.detach(), on fresh seeds 551-555 at f = 0.05 and 0.8. The `-after` variants are dropped.

Learners, mixtures, fusion rules and chains are the pilot's (experiments/memory_interface_v6_snap_pilot.py), imported
unchanged. Changes against the pilot's run(): seeds are per job; train_after is not called; snap extras are also
recorded on told rows.

Usage: NFI_DEVICE=cuda EV_WORKERS=2 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_interface_contract
       (EV_SMOKE=1: 200 updates, mechanics only; EV_SEEDS=551 limits the seeds)
"""
import json
import multiprocessing
import os
import platform
import resource
import sys
import time

import numpy as np
import torch

from experiments import memory_interface_v6_snap_pilot as SP

SW, P5, P2, MI, TF, DUR = SP.SW, SP.P5, SP.P2, SP.MI, SP.TF, SP.DUR
N, VIEWS = SP.N, SP.VIEWS
NAME = 'memory-interface-v6-interface-contract' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SEEDS = tuple(int(s) for s in os.environ.get('EV_SEEDS', '551,552,553,554,555').split(','))
FRACS = ('0.05', '0.8')
JOBS = [(f, s) for s in SEEDS for f in FRACS]
ARMS = ('plain-co', 'noisy-co')
RULES = ('veto', 'fallback')
MIN_SEEDS = 4                                                   # a reading holds on at least 4 of 5 seeds
TOL = 0.02
HOLD = 0.80
CRIT = 0.05
CHECK_SHARE = 0.05                                              # snap-critic pair checks <= 5% of heads-all's


def run(job):
    tag, seed = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, chains, starts, told_world = MI.world(seed, N)
    told, ev = TF.masks(seed, N, float(tag), R.shape[0])
    if tag == '0.8':
        assert torch.equal(told[:SP.N_OLD], told_world[:SP.N_OLD]), 'chain told rows differ from the world told mask'
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    views, w, L, log, sets, T = SP.train_all(R, told, ev, seed + 1000)
    t1, c1 = time.perf_counter(), time.process_time()
    mix = P5.Mixture(views, w)
    res = {'untold': P2.family_reads(mix, R, ~ev), 'told': P2.family_reads(mix, R, told),
           'rel_untold': SW.rel_reads(mix, R, ~ev), 'rel_told': SW.rel_reads(mix, R, told),
           'views_untold': {v: P2.family_reads(m, R, ~ev) for v, m in zip(VIEWS, views)},
           'branches': {v: SW.branches(m, told) for v, m in zip(VIEWS, views)},
           'weights_end': w.tolist(), 'prequential_nll': L.tolist(), 'log': log,
           'family': SW.V6.FAMILY, 'kinds': P2.KINDS, 'snaps': {}}
    with torch.no_grad():
        Es = [m.E for m in views]
        hmix = SP.LogMixture(views, w)
        res['heads_logmix_untold'] = P2.family_reads(hmix, R, ~ev)
        smix = {}
        for v, ss in sets.items():
            reads = ss.reads(Es)
            sm = SP.LogMixture(reads, ss.w)
            smix[v] = sm
            res['snaps'][v] = {
                'untold': P2.family_reads(sm, R, ~ev), 'told': P2.family_reads(sm, R, told),
                'rel_untold': SW.rel_reads(sm, R, ~ev), 'rel_told': SW.rel_reads(sm, R, told),
                'untold_heads_w': P2.family_reads(SP.LogMixture(reads, w), R, ~ev),
                'views_untold': {x: P2.family_reads(m, R, ~ev) for x, m in zip(VIEWS, reads)},
                'views_told': {x: P2.family_reads(m, R, told) for x, m in zip(VIEWS, reads)},
                'extras_untold': SP.snap_extras(sm, R, ~ev), 'extras_told': SP.snap_extras(sm, R, told),
                'live': {x: SP.snap_live(s, E, R, told) for x, s, E in zip(VIEWS, ss.snaps, Es)},
                'weights_end': ss.w.tolist(), 'prequential_nll': ss.L.tolist(), 'log': ss.log,
                'fusion_untold': SP.fusion_mix(hmix, sm, R, ~ev), 'fusion_told': SP.fusion_mix(hmix, sm, R, told)}
        t2, c2 = time.perf_counter(), time.process_time()
        if tag == '0.8':
            res['chains'] = SP.chains_all(SP.ChainHeads(hmix, Es, w), smix, R, told, chains, starts)
    t3, c3 = time.perf_counter(), time.process_time()
    ck = RUNS / 'states' / f'f{tag}-s{seed}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'views': [{k: v.cpu() for k, v in m.state_dict().items()} for m in views], 'w': w.cpu(),
                'snaps': {v: {'snaps': [{k: x.cpu() for k, x in s.state_dict().items()} for s in ss.snaps],
                              'w': ss.w.cpu()} for v, ss in sets.items()}}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(MI.ROOT)), 'sha256': MI.nc.sha256(ck), 'bytes': ck.stat().st_size}
    rt = {'heads_and_snaps_wall_seconds': t1 - t0, 'heads_and_snaps_cpu_seconds': c1 - c0,
          'single_hop_reads_wall_seconds': t2 - t1, 'single_hop_reads_cpu_seconds': c2 - c1,
          'chains_wall_seconds': t3 - t2, 'chains_cpu_seconds': c3 - c2,
          'process_cpu_seconds': time.process_time() - c0, 'updates': T,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(tag, seed, 'heads', {k: round(v['exact'], 3) for k, v in res['untold'].items()}, flush=True)
    for v in sets:
        print(' ', v, {k: round(x['exact'], 3) for k, x in res['snaps'][v]['untold'].items()}, flush=True)
    return f'f{tag}-s{seed}', res, rt


# ---------------------------------------------------------------- readings

def fused_cells(d, rule):
    """SW.cells for a fusion rule: exact for maps and v5's sets, F1 for class, ball and order."""
    return {k: (v[rule]['f1'] if k.split('/')[0] in ('class', 'ball', 'order') else v[rule]['exact'])
            for k, v in d.items()}


def heads_general(res, seed):
    sub = {f'noise-f{f}': res[f'f{f}-s{seed}'] for f in FRACS}
    out = SW.per_arm(sub, 'noise')
    out['general'] = out['old general'] and all(out['new families learned at 819 (F1 >= 0.90)'].values())
    return out


def chains_seed(res, seed, arm):
    c = SP.chain_readings(res[f'f0.8-s{seed}']['chains'])
    sc, ha = c[f'snap-critic/{arm}'], c['heads-all']
    out = dict(sc)
    out['within 0.02 of heads-all (map d8, set d3)'] = bool(sc['map exact d8'] >= ha['map exact d8'] - TOL and
                                                            sc['set F1 d3'] >= ha['set F1 d3'] - TOL)
    out['pair-check share of heads-all (d1)'] = sc['head evals per row d1 (pair checks)'] / \
        ha['head evals per row d1 (pair checks)']
    out['chains pass'] = bool(sc['holds (both >= 0.80)'] and sc['critic separates (both <= 0.05)'] and
                              sc['critic adds (snap-critic - snap, map d8 >= 0.05)'] and
                              out['within 0.02 of heads-all (map d8, set d3)'] and
                              out['pair-check share of heads-all (d1)'] <= CHECK_SHARE)
    out['snap alone'] = c[f'snap/{arm}']
    out['shortlist-query'] = c[f'shortlist-query/{arm}']
    out['heads-all'] = ha
    return out


def single_hop(res, arm):
    """Mean over seeds of fused - heads, per rule and cell: every family at 0.8, perm maps and sets at 0.05."""
    out = {}
    for rule in RULES:
        for f in FRACS:
            keys = None if f == '0.8' else ('perm/map', 'perm/set')
            diffs = {}
            for s in SEEDS:
                d = res[f'f{f}-s{s}']
                fc, hc = fused_cells(d['snaps'][arm]['fusion_untold'], rule), SW.cells(d)
                for k in (keys or fc):
                    diffs.setdefault(k, []).append(fc[k] - hc[k])
            out[f'{rule} @ {f}'] = {k: {'mean': float(np.mean(v)), 'min': float(np.min(v))} for k, v in diffs.items()}
    out['non-inferior (every mean >= -0.02)'] = all(x['mean'] >= -TOL for k, d in out.items() for x in d.values())
    return out


def fused_perm_51(res, arm, s):
    """Mean of fallback's untold perm map exact and perm set exact at 51 rows (the decision rule's tie-break)."""
    fu = res[f'f0.05-s{s}']['snaps'][arm]['fusion_untold']
    return (fu['perm/map']['fallback']['exact'] + fu['perm/set']['fallback']['exact']) / 2


def readings(res):
    out = {}
    if not all(f'f{f}-s{s}' in res for f in FRACS for s in SEEDS):
        return out
    hg = {str(s): heads_general(res, s) for s in SEEDS}
    n = sum(hg[str(s)]['general'] for s in SEEDS)
    out['heads'] = {'per seed': hg, 'general seeds': n, f'heads replicate (general on >= {MIN_SEEDS})': n >= MIN_SEEDS}
    arms = {}
    for a in ARMS:
        ch = {str(s): chains_seed(res, s, a) for s in SEEDS}
        nc = sum(ch[str(s)]['chains pass'] for s in SEEDS)
        sh = single_hop(res, a)
        fp = [fused_perm_51(res, a, s) for s in SEEDS]
        arms[a] = {'chains per seed': ch, 'chains pass seeds': nc,
                   f'chains pass on >= {MIN_SEEDS}': nc >= MIN_SEEDS, 'single hop': sh,
                   'fallback perm at 51 (mean of map and set exact)': {'per seed': fp, 'mean': float(np.mean(fp))},
                   'snap-critic pair checks per row d1 (mean)':
                       float(np.mean([ch[str(s)]['head evals per row d1 (pair checks)'] for s in SEEDS]))}
        arms[a]['interface passes'] = bool(arms[a][f'chains pass on >= {MIN_SEEDS}'] and
                                           sh['non-inferior (every mean >= -0.02)'])
    out['arms'] = arms
    pp, pn = arms['plain-co']['interface passes'], arms['noisy-co']['interface passes']
    gap = arms['noisy-co']['fallback perm at 51 (mean of map and set exact)']['mean'] - \
        arms['plain-co']['fallback perm at 51 (mean of map and set exact)']['mean']
    out['noisy - plain fallback perm at 51'] = gap
    if pp and pn:
        dec = 'noisy-co (both pass; noisy ahead by > 0.02 on fused perm at 51)' if gap > TOL else \
            'plain-co (both pass; the simpler arm within or ahead)'
    elif pp or pn:
        dec = f'{"plain-co" if pp else "noisy-co"} (only arm that passes)'
    else:
        dec = 'no interface arm confirmed'
    if not out['heads'][f'heads replicate (general on >= {MIN_SEEDS})']:
        dec += '; heads do not replicate, so the interface is not confirmed on these heads'
    out['decision'] = dec
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 2))
    task = DUR.durable(run, RUNS / 'done', 'f{0}-s{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
          'runner_sha256': MI.nc.sha256(__file__), 'pilot_runner_sha256': MI.nc.sha256(SP.__file__),
          'device': str(MI.DEV),
          'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
          'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
          'dtype': 'float32', 'workers': workers, 'wall_seconds': time.perf_counter() - t0,
          'worker_cpu_seconds_total': sum(r['process_cpu_seconds'] for _, _, r in out),
          'seed_policy': 'seeds 551-555; world seed*10+n; s = seed+1000: views s(+100j), batches s+7, '
                         'snap init s+2000(+100j), snap noise generator s+3000(+100j), heads noise generator s+4000(+100j)',
          'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(rd), indent=1))


if __name__ == '__main__':
    main()
