"""Diagnostic, not part of a frozen contract: why the memory interface v3 heads stop improving on untold rows as n
grows. At n = 1,024 the two seeds that fit told rows (535, 536; final loss ~4e-7) answer 0.41-0.42 of untold map rows,
about the n = 256 level (0.43-0.48), while the predictor's snap rises to 0.79-0.83. Candidate causes:
  optimisation  the heads have not converged (seed 533: told map exact 0.67, loss 1.5e-3)
  capacity      H = 64 gated forms are too few (the v2 derivation says 28 suffice, so unlikely)
  memorisation  the heads fit told rows without the rule; Adam with no weight decay has no pressure towards the
                simpler rule (cf. grokking: Power et al. 2022; Liu et al. 2022, Omnigrok, weight norm)
Heads only (no predictor, no chains), probe seed 520 (used only for probes), v3 heads exactly (unit-norm sense codes
times a learned gain) except the variant's change. Untold and told exact are read at 12 points during training.

Variants:
  base     v3 exactly (T = 48,000 updates at n = 1,024, H = 64, Adam lr 1e-2, cosine schedule)
  long4    4x updates
  h32, h128, h256   H changed
  wd0.1, wd1        AdamW with that decoupled weight decay (all parameters, including the encoder)
  long4-wd0.1       both

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v3_heads_diagnostic <variant> <n>
Writes reports/memory-interface-v3-heads-diagnostic-<variant>-n<n>.json
"""
import json
import sys
import time

import torch

from experiments import durable as DUR
from experiments import memory_interface_v2_fit_diagnostic as FD
from experiments import memory_interface_v3 as V3

MI = V3.MI
SEED = 520
VARIANTS = {'base': {}, 'long4': {'mult': 4}, 'h32': {'H': 32}, 'h128': {'H': 128}, 'h256': {'H': 256},
            'wd0.1': {'wd': 0.1}, 'wd1': {'wd': 1.0}, 'long4-wd0.1': {'mult': 4, 'wd': 0.1}}
N_EVAL = 12


def train(R, told, kinds, n, seed, mult, wd):
    model = MI.Heads(n, R.shape[0], seed).to(MI.DEV)
    T = MI.updates(MI.T_HEADS, n) * mult
    opt = (torch.optim.AdamW(model.parameters(), lr=MI.LR_HEADS, weight_decay=wd) if wd
           else torch.optim.Adam(model.parameters(), lr=MI.LR_HEADS))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    g = torch.Generator().manual_seed(seed + 7)
    allr = torch.arange(R.shape[0], device=MI.DEV)
    curve = []
    for t in range(T):
        src = torch.randperm(n, generator=g)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        loss = MI.balanced(model.logits(allr, src), R[:, src], told[:, src]).mean()
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % (T // N_EVAL) == 0:
            fit = FD.heads_fit(model, R, told, kinds, n)
            pnorm = float(sum(p.detach().pow(2).sum() for p in model.parameters()) ** .5)
            curve.append({'update': t + 1, 'loss': float(loss), 'param_norm': pnorm, 'gain': float(model.gain),
                          **{k: fit[k] for k in ('map_exact_told', 'map_exact_untold', 'set_f1_untold')}})
            print(t + 1, {k: round(v, 4) for k, v in curve[-1].items() if k != 'update'}, flush=True)
    return model, curve, T


def main():
    variant, n = sys.argv[1], int(sys.argv[2])
    cfg = VARIANTS[variant]
    MI.H = cfg.get('H', 64)
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, _, _, told = MI.world(SEED, n)
    R, told = R.to(MI.DEV), told.to(MI.DEV)
    heads, curve, T = train(R, told, kinds, n, SEED + 1000, cfg.get('mult', 1), cfg.get('wd', 0.))
    out = {'variant': variant, 'config': cfg, 'H': MI.H, 'updates': T, 'n': n, 'seed': SEED,
           'fit': FD.heads_fit(heads, R, told, kinds, n), 'curve': curve,
           'runtime': {'scope': 'nondeterministic timing', 'wall_seconds': time.perf_counter() - t0,
                       'cpu_seconds': time.process_time() - c0, 'device': str(MI.DEV),
                       'revision': MI.X.git('rev-parse', 'HEAD'), 'runner_sha256': MI.nc.sha256(__file__)}}
    path = MI.ROOT / 'reports' / f'memory-interface-v3-heads-diagnostic-{variant}-n{n}.json'
    DUR.atomic_write(str(path), json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())
    print(variant, n, {k: round(v, 3) for k, v in out['fit'].items()}, flush=True)


if __name__ == '__main__':
    main()
