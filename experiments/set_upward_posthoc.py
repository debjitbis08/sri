"""Descriptive reads of existing scaling checkpoints; no fitting or tuning.

Run: .venv/bin/python -m experiments.set_upward_posthoc
Time per checkpoint: O(R K d² + n d² + n² d); workspace O(R n² + n d + K d²).
Fixture construction uses the existing dense oracle builder and is timed separately.
"""
import json
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import set_scaling as SS


def read(model, inputs, targets, operator):
    code = model.code(inputs)
    expected = model.code(targets)
    actual = code if operator is None else code @ operator.T
    scores = model.score(actual).numpy()
    truth = targets.astype(bool)
    assert np.all(truth.sum(1) == 1)
    ids = truth.argmax(1)
    pred = scores > 0
    tp = (pred & truth).sum(1)
    rows = np.arange(len(ids))
    gain = (actual * expected).sum(1) / expected.square().sum(1)
    cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=1)
    return {
        'queries': len(ids),
        'f1': float(np.mean(2 * tp / (pred.sum(1) + 1))),
        'top1_correct': float(np.mean(scores.argmax(1) == ids)),
        'true_above_threshold': float(np.mean(scores[rows, ids] > 0)),
        'empty_prediction_fraction': float(np.mean(pred.sum(1) == 0)),
        'mean_false_positives': float(np.mean((pred & ~truth).sum(1))),
        'mean_true_score': float(np.mean(scores[rows, ids])),
        'mean_target_projection_gain': float(gain.mean()),
        'mean_target_cosine': float(cosine.mean()),
    }


def main():
    wall, cpu = time.perf_counter(), time.process_time()
    torch.set_num_threads(1)
    phases = {'fixtures': 0., 'load_and_hash': 0., 'reads': 0.}
    output = []
    for fixture in ('copies8', 'grown8'):
        t = time.perf_counter()
        fx = SS.get_fixture(fixture)
        phases['fixtures'] += time.perf_counter() - t
        up = fx.A['child']
        starts = np.flatnonzero(up.any(1))
        targets = up[starts]
        parent_ids = np.flatnonzero(fx.A['parent'].any(1))
        siblings = fx.A['parent'][parent_ids]
        assert np.all(siblings.sum(1) == 2)
        for d in (256, 384):
            for seed in (450, 451, 452, 453):
                t = time.perf_counter()
                key = f'{fixture}-bank-std-d{d}-T16000-seed{seed}'
                _, result, _ = DUR.load(SS.RUNS / 'done' / f'{key}.json.gz')
                ck = result['checkpoint']
                model = SS.Model('bank', d, seed, fx)
                model.load_state_dict(torch.load(SS.ROOT / ck['file'], weights_only=True))
                model.eval()
                phases['load_and_hash'] += time.perf_counter() - t
                t = time.perf_counter()
                with torch.no_grad():
                    op = model.ops()[SS.RELS.index('child')]
                    row = {'fixture': fixture, 'd': d, 'seed': seed, 'checkpoint': ck,
                           'beta': float(model.beta),
                           'singleton_up': read(model, fx.onehot(starts), targets, op),
                           'canonical_parent': read(model, targets, targets, None),
                           'sibling_pair_up': read(model, siblings, fx.onehot(parent_ids), op)}
                phases['reads'] += time.perf_counter() - t
                output.append(row)
    path = SS.ROOT / 'reports/set-operators-upward-posthoc.json'
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    runtime = {
        'scope': 'Whole post hoc read, including imports excluded from timers; no training, tuning or selection.',
        'command': '.venv/bin/python -m experiments.set_upward_posthoc',
        'script_sha256': SS.nc.sha256(__file__),
        'scaling_source_sha256': SS.nc.sha256(SS.__file__),
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=SS.ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=SS.ROOT, text=True),
        'wall_seconds': time.perf_counter() - wall,
        'process_cpu_seconds': time.process_time() - cpu,
        'phase_wall_seconds': phases, 'checkpoints': len(output),
        'new_fits': 0, 'optimizer_steps': 0, 'workers': 1, 'torch_threads': 1,
        'dtype': 'float32', 'python': sys.version, 'torch': torch.__version__,
        'numpy': np.__version__, 'platform': platform.platform(),
        'torch_build_config': torch.__config__.show(),
        'peak_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    path.with_name('set-operators-upward-posthoc-runtime.json').write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    for fixture in ('copies8', 'grown8'):
        for d in (256, 384):
            rows = [r for r in output if r['fixture'] == fixture and r['d'] == d]
            print(fixture, d, {kind: {metric: round(float(np.mean([r[kind][metric] for r in rows])), 4)
                  for metric in rows[0][kind]} for kind in ('singleton_up', 'canonical_parent', 'sibling_pair_up')})
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
