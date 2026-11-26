"""Post hoc on saved arms of the 51-told-row diagnostic (docs/memory-interface-small-told-diagnostic.md), no training,
asked in review after wave 4: why does `mix-lin` rank every untold map answer first yet return extra answers?

Per arm (wave 4 `mix-lin`, `bil-recon16`; wave 3 `bil-lin`), per readout path (`sum` = the trained readout;
`bilinear` = the bilinear forms plus the shared relation bias; `gated` = the gated forms plus the same bias):
- map rows (told, untold): exact at 0, top-1, false positives per row, margin = answer score - best distractor,
  and the gap between the answer score and 0;
- thresholds: one global tau and one per relation, each chosen on told rows (maximising told exact; ties broken
  by the midpoint of the maximising range), read on untold rows; the same chosen on untold rows (oracle, diagnostic
  only); `separable`: whether any single tau would make every untold row exact;
- set rows: F1 and exact at 0 and at the told-chosen per-relation tau.

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_small_told_threshold_posthoc
Writes reports/memory-interface-small-told-threshold-posthoc.json (scientific) and ...-runtime.json (timing).
"""
import json
import os
import sys
import time

import torch

WAVE5 = os.environ.get('EV_WAVE') == '5'                            # wave 5 arms (K-branch readout)
os.environ['EV_WAVE'] = '5' if WAVE5 else '4'
from experiments import durable as DUR                                      # noqa: E402
from experiments import memory_interface_small_told_diagnostic as SD        # noqa: E402

MI, TF, N = SD.MI, SD.TF, SD.N
OUT = MI.ROOT / ('reports/memory-interface-small-told-threshold-posthoc' + ('-w5' if WAVE5 else ''))
ARMS = {'mix-lin': ('w4', SD.W4['mix-lin']), 'bil-recon16': ('w4', SD.W4['bil-recon16']),
        'bil-lin': ('w3', dict(arm='bil-lin', D=64, H=64, wd=0.1, hb=False, mix=False))}
if WAVE5:
    ARMS = {k: ('w5', v) for k, v in SD.W5.items()}
GRID = torch.linspace(-30, 30, 1201, device=MI.DEV)


def load(name, wave, cfg):
    MI.D, MI.H = cfg['D'], cfg['H']
    model = SD.Arm(cfg['arm'], 20, SD.SEED + 1000, mix=cfg['mix'], K=cfg.get('K', 0),
                   tau=cfg.get('tau', 1.0)).to(MI.DEV)
    st = torch.load(MI.ROOT / f'runs/memory-interface-small-told-diagnostic-{wave}/states/{name}.pt')
    model.load_state_dict({k: v.to(MI.DEV) for k, v in st.items()})
    return model


def paths(model, rel, src):
    """Scores per path, (S, n). The shared relation bias c[:, -1] is in every path."""
    full = model.logits(rel, src)
    if not model.mix:
        return {'sum': full}
    E = model.E
    lin = E[src] @ model.M[rel] @ E.T
    bias = model.code[rel, -1]
    return {'sum': full, 'bilinear': lin + bias, 'gated': full - lin}


def pick(scores, ys):
    """tau maximising exact over the rows given; midpoint of the maximising range."""
    ex = torch.stack([torch.cat([(s > t).eq(y).all(1) for s, y in zip(scores, ys)]).float().mean() for t in GRID])
    best = torch.nonzero(ex == ex.max())[:, 0]
    return float(GRID[best].float().mean()), float(ex.max())


def exact(scores, ys, taus):
    return float(torch.cat([(s > t).eq(y).all(1) for s, y, t in zip(scores, ys, taus)]).float().mean())


def f1(scores, ys, taus):
    tp = fp = fn = 0
    for s, y, t in zip(scores, ys, taus):
        p = s > t
        tp += int((p & y).sum()); fp += int((p & ~y).sum()); fn += int((~p & y).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def read(name, wave, cfg):
    R, kinds, _, _, _ = MI.world(SD.SEED, N)
    model = load(name, wave, cfg)
    train, ev = TF.masks(SD.SEED, N, SD.FRAC, R.shape[0])
    R, train, ev = R.to(MI.DEV), train.to(MI.DEV), ev.to(MI.DEV)
    out = {}
    with torch.no_grad():
        for kind in ('map', 'set'):
            rels = [i for i, k in enumerate(kinds) if k == kind]
            sc = {}
            for r in rels:
                for split, sel in (('told', train[r]), ('untold', ~ev[r])):
                    src = torch.nonzero(sel)[:, 0]
                    for p, s in paths(model, r, src).items():
                        sc.setdefault(p, {}).setdefault(split, []).append((s, R[r, src]))
            for p, d in sc.items():
                ts, ty = [s for s, _ in d['told']], [y for _, y in d['told']]
                us, uy = [s for s, _ in d['untold']], [y for _, y in d['untold']]
                g_told, _ = pick(ts, ty)
                g_or, g_or_ex = pick(us, uy)
                per_told = [pick([s], [y])[0] for s, y in zip(ts, ty)]
                per_or = [pick([s], [y])[0] for s, y in zip(us, uy)]
                o = {'tau_global_told': g_told, 'tau_global_oracle': g_or,
                     'untold_exact_at_0': exact(us, uy, [0.] * len(us)),
                     'told_exact_at_0': exact(ts, ty, [0.] * len(ts)),
                     'untold_exact_global_told_tau': exact(us, uy, [g_told] * len(us)),
                     'untold_exact_per_relation_told_tau': exact(us, uy, per_told),
                     'untold_exact_global_oracle': g_or_ex,
                     'untold_exact_per_relation_oracle': exact(us, uy, per_or),
                     'untold_f1_at_0': f1(us, uy, [0.] * len(us)),
                     'untold_f1_per_relation_told_tau': f1(us, uy, per_told)}
                s, y = torch.cat(us), torch.cat(uy)
                ans_min = torch.where(y, s, torch.full_like(s, float('inf'))).min(1).values   # weakest answer
                dis_max = torch.where(~y, s, torch.full_like(s, -float('inf'))).max(1).values
                margin = ans_min - dis_max
                o['untold_rows_answer_above_distractors'] = float((margin > 0).float().mean())
                o['separable_global'] = bool(ans_min.min() > dis_max.max())
                o['untold_margin_quartiles'] = [float(x) for x in torch.quantile(margin, torch.tensor([.25, .5, .75],
                                                device=MI.DEV))]
                o['untold_weakest_answer_quartiles'] = [float(x) for x in torch.quantile(ans_min, torch.tensor(
                    [.25, .5, .75], device=MI.DEV))]
                o['untold_best_distractor_quartiles'] = [float(x) for x in torch.quantile(dis_max, torch.tensor(
                    [.25, .5, .75], device=MI.DEV))]
                if kind == 'map':
                    o['untold_fp_per_row_at_0'] = float(((s > 0) & ~y).sum(1).float().mean())
                out[f'{kind}/{p}'] = o
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    res = {name: read(name, *v) for name, v in ARMS.items()}
    for name, d in res.items():
        for k, o in d.items():
            print(name, k, {q: (round(v, 3) if isinstance(v, float) else v) for q, v in o.items()
                            if not q.endswith('quartiles') and not q.startswith('tau')}, flush=True)
    DUR.atomic_write(f'{OUT}.json', json.dumps(DUR.roundtrip({'results': res}), sort_keys=True, indent=1).encode())
    rt = {'scope': 'nondeterministic timing', 'wall_seconds': time.perf_counter() - t0,
          'cpu_seconds': time.process_time() - c0, 'device': str(MI.DEV), 'command': ' '.join(sys.argv),
          'revision': MI.X.git('rev-parse', 'HEAD'), 'runner_sha256': MI.nc.sha256(__file__),
          'threshold_grid': [float(GRID[0]), float(GRID[-1]), len(GRID)],
          'gpu_peak_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    DUR.atomic_write(f'{OUT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())


if __name__ == '__main__':
    main()
