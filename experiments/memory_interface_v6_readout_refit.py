"""Readout refit on frozen codes: docs/memory-interface-v6-readout-refit.md. The sense codes E saved by the parity-set
diagnostic are frozen; only the readout is refitted from a fresh init, on the same told rows and relations as the
original arm. Three readouts, all K = 4 branches over a shared bilinear bank, M_rk = sum_h c_rkh B_h (+ transposes):

  kb4       control: s_rk(i, j) = (M_rk E_i) . E_j + b_rk, logit = logsumexp_k s_rk          (the current readout)
  unit      gated unit-norm queries: s_rk(i, j) = gamma_rk sigmoid(g_rk(i)) normalize(M_rk E_i) . E_j + b_rk,
            logit = logsumexp_k s_rk; g_rk(i) = u_rk . E_i + c_rk
  noisy-or  per-branch pointers: p_rk(j | i) = sigmoid(g_rk(i)) softmax_j((M_rk E_i) . E_j),
            P(j) = 1 - prod_k (1 - p_rk(j | i)); trained by row-summed binary cross-entropy (not MI.balanced)

lr 3e-3 cosine from update 0, 48,000 updates, batch 64, decay 0.1 on B and the branch codes. Checkpoints from
runs/memory-interface-v6-parity-sets/ (nl-cos and nl-cos-par on seeds 520 and 544).

Usage: NFI_DEVICE=cuda EV_WORKERS=6 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_readout_refit
       (EV_SMOKE=1: 200 updates; mechanics only)
"""
import json
import multiprocessing
import os
import platform
import resource
import sys
import time

import torch
import torch.nn.functional as F

from experiments import memory_interface_v6_parity_sets as PS

NS, P5 = PS.NS, PS.P5
P2, V6, MI, TF, DUR, V4, N, K = P5.P2, P5.V6, P5.MI, P5.TF, P5.DUR, P5.V4, P5.N, P5.K
NAME = 'memory-interface-v6-readout-refit' + ('-smoke' if MI.SMOKE else '')
RUNS, REPORT = MI.ROOT / 'runs' / NAME, MI.ROOT / 'reports' / NAME
SRC = MI.ROOT / 'runs' / 'memory-interface-v6-parity-sets'
CKPTS = (('nl-cos', 520), ('nl-cos', 544), ('nl-cos-par', 520), ('nl-cos-par', 544))
READOUTS = ('kb4', 'unit', 'noisy-or')
JOBS = [(ro, a, s) for a, s in CKPTS for ro in READOUTS]
H, D = P5.H, P5.D
LIVE = 5.0                                                       # branch-code norm above which a branch counts as live


class Readout(torch.nn.Module):
    def __init__(self, kind, E, n_rel, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.kind = kind
        self.register_buffer('Ef', E)
        self.B = torch.nn.Parameter(rn(H, D, D) / D ** .5)
        self.kcode = torch.nn.Parameter(rn(n_rel, K, 2 * H) / (2 * H) ** .5)
        self.kbias = torch.nn.Parameter(torch.zeros(n_rel, K))
        if kind != 'kb4':
            self.u = torch.nn.Parameter(torch.zeros(n_rel, K, D))
            self.c = torch.nn.Parameter(torch.full((n_rel, K), 2.0 if kind == 'unit' else 0.0))
        if kind == 'unit':
            self.lgamma = torch.nn.Parameter(torch.full((n_rel, K), float(torch.log(torch.tensor(10.)))))

    @property
    def E(self):
        return self.Ef

    def queries(self, r, src):
        c = self.kcode[r]
        M = torch.einsum('rkh,hde->rkde', c[..., :H], self.B) + torch.einsum('rkh,hed->rkde', c[..., H:], self.B)
        return torch.einsum('rkde,se->rksd', M, self.Ef[src])                          # (R, K, S, D)

    def gate(self, r, src):
        return torch.einsum('rkd,sd->rks', self.u[r], self.Ef[src]) + self.c[r][:, :, None]   # (R, K, S)

    def branch_scores(self, r, src):
        q = self.queries(r, src)
        if self.kind == 'unit':
            q = F.normalize(q, dim=-1) * (self.lgamma[r].exp()[:, :, None] * torch.sigmoid(self.gate(r, src)))[..., None]
        return torch.einsum('rksd,cd->rksc', q, self.Ef)                                 # (R, K, S, n)

    def log_p(self, r, src):
        """noisy-or: (log P, log (1 - P)) per candidate, (R, S, n)."""
        s = self.branch_scores(r, src)
        lp = torch.log_softmax(s, -1) + F.logsigmoid(self.gate(r, src))[..., None]       # log p_k
        l1m = torch.log1p(-lp.exp().clamp(max=1 - 1e-6)).sum(1)                          # log prod (1 - p_k)
        return torch.log1p(-l1m.exp().clamp(max=1 - 1e-6)), l1m

    def logits(self, rel, src, cand=None):
        assert cand is None
        one = isinstance(rel, int)
        r = torch.as_tensor([rel] if one else rel, device=self.Ef.device)
        if self.kind == 'noisy-or':
            lp, l1m = self.log_p(r, src)
            out = lp - l1m
        else:
            out = torch.logsumexp(self.branch_scores(r, src) + self.kbias[r][:, :, None, None], dim=1)
        return out[0] if one else out

    def loss(self, r, src, y, mask):
        if self.kind != 'noisy-or':
            return MI.balanced(self.logits(r, src), y, mask)
        lp, l1m = self.log_p(r, src)
        bce = -(y.float() * lp + (1 - y.float()) * l1m).sum(-1)                          # (R, S)
        return (bce * mask).sum(1) / mask.sum(1).clamp(min=1)


def branch_stats(m, R, told):
    out = {}
    with torch.no_grad():
        for r in range(R.shape[0]):
            norms = m.kcode[r].norm(dim=-1)
            d = {'kcode_norm': norms.tolist(), 'live': int((norms > LIVE).sum())}
            if m.kind != 'kb4':
                src = torch.nonzero(told[r]).flatten()
                d['gate_mean'] = torch.sigmoid(m.gate(torch.tensor([r], device=src.device), src))[0].mean(1).tolist()
            out[str(r)] = d
    return out


def run(job):
    ro, arm, seed = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, _, _, _ = MI.world(seed, N)
    nr = R.shape[0]
    told, ev = TF.masks(seed, N, float(NS.FRAC), nr)
    src_view = P5.View('nl', P2.Routed(nr, seed + 1000, False).z, nr, seed + 1000 + 100 * NS.NL_INDEX)
    src_view.load_state_dict(torch.load(SRC / f'{arm}-s{seed}.pt', map_location='cpu'))
    with torch.no_grad():
        E = src_view.E.detach().clone()
    R, told, ev = R.to(MI.DEV), told.to(MI.DEV), ev.to(MI.DEV)
    m = Readout(ro, E, nr, seed + 2000).to(MI.DEV)
    named = list(m.named_parameters())
    opt = torch.optim.AdamW([{'params': [p for k, p in named if k in ('B', 'kcode')], 'weight_decay': V4.WD},
                             {'params': [p for k, p in named if k not in ('B', 'kcode')], 'weight_decay': 0.}],
                            lr=V4.LR)
    T = MI.updates(MI.T_HEADS, N)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: NS.lr_cos(t, T))
    rel_ok = torch.tensor([f == 'parity' for f in V6.FAMILY], device=MI.DEV) if arm.endswith('-par') \
        else torch.ones(nr, dtype=torch.bool, device=MI.DEV)
    allr = torch.arange(nr, device=MI.DEV)
    gen = torch.Generator().manual_seed(seed + 7)
    log = []
    for t in range(T):
        src = torch.randperm(N, generator=gen)[:MI.BATCH].to(MI.DEV)
        a = told[:, src] & rel_ok[:, None]
        opt.zero_grad()
        per = m.loss(allr, src, R[:, src], a)
        loss = per[rel_ok].mean()
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % NS.EVERY == 0:
            log.append({'update': t + 1, 'loss': float(loss.detach()),
                        'untold_parity_set': P2.family_reads(m, R, ~ev)['parity/set']['exact']})
    t1 = time.perf_counter()
    sets = [r for r, (f, k) in enumerate(zip(V6.FAMILY, P2.KINDS)) if f == 'parity' and k == 'set']
    res = {'untold': P2.family_reads(m, R, ~ev), 'told': P2.family_reads(m, R, told), 'log': log,
           'parity_sets': {str(r): {'untold': PS.set_diag(m, R, ~ev, r), 'told': PS.set_diag(m, R, told, r)}
                           for r in sets},
           'branches': branch_stats(m, R, told), 'family': V6.FAMILY, 'kinds': P2.KINDS}
    rt = {'train_wall_seconds': t1 - t0, 'read_wall_seconds': time.perf_counter() - t1,
          'process_cpu_seconds': time.process_time() - c0, 'updates': T,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None}
    print(ro, arm, seed, {r: round(d['untold']['exact'], 3) for r, d in res['parity_sets'].items()}, flush=True)
    return f'{ro}-{arm}-s{seed}', res, rt


def readings(res):
    g = lambda ro, a, s: res.get(f'{ro}-{a}-s{s}')
    rel = lambda d, r: d['parity_sets'][str(r)]['untold']['exact']
    out = {'per_fit': {k: {r: round(v['untold']['exact'], 3) for r, v in d['parity_sets'].items()}
                       for k, d in sorted(res.items())}}
    if g('kb4', 'nl-cos', 520):
        out['control reproduces the s520 rel 13 failure (< 0.80)'] = rel(g('kb4', 'nl-cos', 520), 13) < 0.80
    if g('kb4', 'nl-cos-par', 544):
        out['control reproduces the par-s544 rel 15 failure (< 0.95)'] = rel(g('kb4', 'nl-cos-par', 544), 15) < 0.95
    for ro in ('unit', 'noisy-or'):
        if all(g(ro, a, s) for a, s in CKPTS):
            out[f'{ro} repairs both loci (>= 0.95)'] = rel(g(ro, 'nl-cos', 520), 13) >= 0.95 and \
                rel(g(ro, 'nl-cos-par', 544), 15) >= 0.95
            out[f'{ro} every parity set >= 0.95 on every checkpoint'] = all(
                rel(g(ro, a, s), r) >= 0.95 for a, s in CKPTS for r in (13, 15, 18))
        if all(g(x, 'nl-cos', s) for x in ('kb4', ro) for s in (520, 544)):
            out[f'{ro} costs nothing elsewhere (all families, maps and sets, >= control - 0.02)'] = all(
                g(ro, 'nl-cos', s)['untold'][f]['exact'] >= g('kb4', 'nl-cos', s)['untold'][f]['exact'] - 0.02
                for s in (520, 544) for f in g('kb4', 'nl-cos', s)['untold'] if f != 'parity/set')
    return out


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 6))
    task = DUR.durable(run, RUNS / 'done', '{0}-{1}-s{2}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, JOBS, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    rd = readings(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': MI.X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')), 'device': str(MI.DEV),
          'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
          'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
          'dtype': 'float32', 'workers': workers, 'wall_seconds': time.perf_counter() - t0,
          'worker_cpu_seconds_total': sum(r['process_cpu_seconds'] for _, _, r in out),
          'tasks': {k: r for k, _, r in out}}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results, 'readings': rd},
                                                  sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps({k: v for k, v in rd.items()}, indent=1))


if __name__ == '__main__':
    main()
