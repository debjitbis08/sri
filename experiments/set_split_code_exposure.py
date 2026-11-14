"""Post hoc to split code v1 (docs/set-split-code-v1-results.md): `split` at matched exposure per context.

Not part of the frozen contract. The main run gave s <= 8 one budget of 16,000 updates, so a context at s = 8 had one
eighth of the s = 1 exposure. Here s in {2, 4, 8} at d in {48, 64} train for 16,000 * s updates on the main run's
initialisation and query stream. The state at 16,000 updates must equal the main run's checkpoint bit for bit.

Usage: EV_WORKERS=5 .venv/bin/python -m experiments.set_split_code_exposure      (rerun to resume)
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json
import multiprocessing
import resource
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import set_scaling as S
from experiments import set_split_code as SC

NAME = 'set-split-code-exposure-posthoc'
RUNS, REPORT = SC.ROOT / 'runs' / NAME, SC.ROOT / 'reports' / NAME
MAIN_RUNS = SC.ROOT / 'runs' / 'set-split-code-v1'
SCALES, DIMS, SEEDS = (2, 4, 8), (48, 64), SC.SEEDS
T0 = SC.T_MAIN


def read_gate(model, s):
    E = model.E.detach()
    reads = [SC.full_read(SC.view(model, E[c])) for c in range(s)]
    return SC.gate_mean(reads)


def run(job):
    torch.set_num_threads(1)
    s, d, seed = job
    w, c = time.perf_counter(), time.process_time()
    steps = T0 * s
    model = SC.Split(s, d, seed)
    opt = torch.optim.Adam(model.parameters(), lr=SC.LR)
    rng = np.random.default_rng([seed, SC.TRAIN_STREAM])
    marks = {T0 * 2 ** k for k in range(8) if T0 * 2 ** k <= steps}
    res = {'s': s, 'd': d, 'seed': seed, 'steps': steps, 'gates': {}, 'curve': []}
    train_cpu = 0.0
    for step in range(1, steps + 1):
        t = time.process_time()
        rs, cs, Sl = SC.batch(rng, s, SC.STRUCT_IDX, SC.MEM)
        loss = SC.hop_loss(model.E, model.ops(), model.beta, rs, cs, Sl, 'base', model.d)
        opt.zero_grad()
        loss.backward()
        opt.step()
        train_cpu += time.process_time() - t
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        if step % T0 == 0:
            with torch.no_grad():
                res['curve'].append([step, SC.rows_read(SC.view(model, model.E[0]), model.ops(), SC.ROWS)['all']['f1']])
        if step == T0:
            main = torch.load(MAIN_RUNS / f'split-s{s}-d{d}-seed{seed}.pt')['model']
            res['equals_main_run_at_16000'] = all(torch.equal(v, main[k]) for k, v in model.state_dict().items())
        if step in marks:
            g = read_gate(model, s)
            res['gates'][step] = {'values': g['values'], 'all_pass': g['all_pass'], 'contexts_passing': g['contexts_passing']}
    E = model.E.detach()
    pairs = []
    for i in range(s):
        nn_, mt = SC.match(E[i], E[(i + 1) % s])
        p = dict(mt)
        if i < SC.SNAP_PAIRS:
            p['snapped'] = {k: SC.full_read(SC.view(model, E[(i + 1) % s][nn_]))['gate']['values'][k] for k in SC.ACQ}
        pairs.append(p)
    res['edges_preserved'] = float(np.mean([p['edges_preserved'] for p in pairs]))
    res['snapped_acquisition'] = {k: SC.V1.mean_or_none([np.nan if p['snapped'][k] is None else p['snapped'][k]
                                                         for p in pairs if 'snapped' in p]) for k in SC.ACQ}
    RUNS.mkdir(parents=True, exist_ok=True)
    ck = RUNS / f's{s}-d{d}-seed{seed}.pt'
    torch.save({'model': model.state_dict()}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(SC.ROOT)), 'sha256': SC.nc.sha256(ck)}
    rt = {'optimizer_steps': steps, 'query_exposures': steps * SC.BATCH, 'full_reads': s * len(marks) + min(s, SC.SNAP_PAIRS),
          'training_cpu_seconds': train_cpu, 'ms_per_update': 1000 * train_cpu / steps,
          'wall_seconds': time.perf_counter() - w, 'cpu_seconds': time.process_time() - c,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'trainable_parameters': sum(p.numel() for p in model.parameters())}
    key = f's{s}-d{d}-seed{seed}'
    print(f'Finished {key} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key, res, rt


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 4))
    js = sorted([(s, d, seed) for s in SCALES for d in DIMS for seed in SEEDS], key=lambda j: -j[0] * j[1])
    wrap = DUR.durable(run, RUNS / 'done', 's{0}-d{1}-seed{2}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = list(pool.imap_unordered(wrap, js, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    cells = {}
    for s in SCALES:
        for d in DIMS:
            rs = [r for r in results.values() if (r['s'], r['d']) == (s, d)]
            by = {}
            for step in sorted({int(k) for r in rs for k in r['gates']}):
                vals = [r['gates'][str(step)]['values'] for r in rs]
                mean = {k: SC.V1.mean_or_none([np.nan if v[k] is None else v[k] for v in vals]) for k in vals[0]}
                p = S.passes(mean)
                by[step] = {'mean_values': mean, 'mean_pass': all(p.values()), 'failing_checks': [k for k, v in p.items() if not v],
                            'seed_passes': sum(r['gates'][str(step)]['all_pass'] for r in rs)}
            cells[f's{s}/d{d}'] = {'by_updates': by, 'equals_main_run_at_16000': [r['equals_main_run_at_16000'] for r in rs],
                                   'edges_preserved': [r['edges_preserved'] for r in rs],
                                   'snapped_edge_f1': [r['snapped_acquisition']['edge_f1'] for r in rs],
                                   'snapped_single_hop_set_f1': [r['snapped_acquisition']['single_hop_set_f1'] for r in rs]}
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'workers': workers, 'threads_per_worker': 1,
          'revision': SC.X.git('rev-parse', 'HEAD'), 'runner_sha256': SC.nc.sha256(__file__),
          'main_runner_sha256': SC.nc.sha256(SC.__file__), 'device': 'cpu', 'dtype': 'float32',
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values() if not r.get('resumed'))),
          'resumed_tasks': sum(bool(r.get('resumed')) for r in tasks.values()), 'fits': len(tasks),
          'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'full_reads': int(sum(r['full_reads'] for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'tuning_cost': 'none run'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'cells': DUR.roundtrip(cells), 'results': results},
                                                  sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    for k, v in cells.items():
        print(k, 'same state at 16,000:', v['equals_main_run_at_16000'],
              {u: (b['mean_pass'], b['seed_passes'], round(b['mean_values']['single_hop_set_f1'], 3),
                   round(b['mean_values']['held2_f1'], 3)) for u, b in v['by_updates'].items()})


if __name__ == '__main__':
    main()
