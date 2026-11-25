"""Post hoc read for docs/memory-interface-v3-told-fraction.md (suggested in review, not in the frozen contract).
In the told-fraction study the predictor reads codes that the heads learned from the same f, so a low snap score at
small f mixes the predictor's own sample needs with worse codes. Here the predictor is trained at each f on v3's saved
n = 1,024 codes (heads trained on all 819 told rows; never on the 205 untold evaluation rows), with the told-fraction
masks and v3's predictor settings.

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v3_told_fraction_crossread
Writes reports/memory-interface-v3-told-fraction-crossread.json
"""
import json
import time

import numpy as np
import torch

from experiments import durable as DUR
from experiments import memory_interface_v3_told_fraction as TF

MI = TF.MI
FRACS = (0.05, 0.2, 0.4)


def main():
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    out, rt = {}, {}
    for seed in TF.SEEDS:
        R, kinds, _, _, told_v3 = MI.world(seed, TF.N)
        heads = MI.Heads(TF.N, R.shape[0], seed + 1000)
        st = torch.load(MI.ROOT / f'runs/memory-interface-v3/states/n1024-seed{seed}.pt')
        heads.load_state_dict(st['heads'])
        heads = heads.to(MI.DEV)
        E = heads.E.detach()
        R = R.to(MI.DEV)
        for f in FRACS:
            ts, cs = time.perf_counter(), time.process_time()
            train, ev = TF.masks(seed, TF.N, f, R.shape[0])
            assert torch.equal(ev, told_v3)
            train, ev = train.to(MI.DEV), ev.to(MI.DEV)
            pred, _ = MI.train_predictor(E, R, train, TF.N, seed + 2000)
            a = MI.single_hop_fit(heads, pred, R, train, kinds, TF.N)
            b = MI.single_hop_fit(heads, pred, R, ev, kinds, TF.N)
            out[f'f{f}-seed{seed}'] = {k: v for k, v in {**{k: a[k] for k in a if k.endswith('_told')},
                                                         **{k: b[k] for k in b if k.endswith('_untold')}}.items()
                                       if k.startswith('snap')}
            rt[f'f{f}-seed{seed}'] = {'wall_seconds': time.perf_counter() - ts, 'cpu_seconds': time.process_time() - cs}
            print(seed, f, round(out[f'f{f}-seed{seed}']['snap_map_exact_untold'], 3), flush=True)
    means = {str(f): float(np.mean([out[f'f{f}-seed{s}']['snap_map_exact_untold'] for s in TF.SEEDS])) for f in FRACS}
    res = {'results': out, 'snap_map_exact_untold_mean': means,
           'runtime': {'scope': 'nondeterministic timing', 'wall_seconds': time.perf_counter() - t0,
                       'cpu_seconds': time.process_time() - c0, 'per_fit': rt, 'device': str(MI.DEV),
                       'revision': MI.X.git('rev-parse', 'HEAD'), 'runner_sha256': MI.nc.sha256(__file__)}}
    DUR.atomic_write(str(MI.ROOT / 'reports/memory-interface-v3-told-fraction-crossread.json'),
                     json.dumps(DUR.roundtrip(res), sort_keys=True, indent=1).encode())
    print(means)


if __name__ == '__main__':
    main()
