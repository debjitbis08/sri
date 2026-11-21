"""Frozen contract: docs/relation-roleheads-family-v1.md. The role-heads relation structure on the split code line's
withheld-child fixture.

Eight contexts of the family fixture (86 entities each, seven structural relations), one table of entity codes per
context, relation codes shared by all contexts. `child` and `near` are taught in contexts 0-3 and never in 4-7, as in
split code pressure v1 and threshold rule v1. Arms: `linear` (the line's bank, K = 4 matrices, one mixing row per
relation: the split code model), `heads` (16 shared bilinear heads) and `roleheads` (role-dependent linear argument
tokens of width 32 read by 16 shared heads symmetric in their two slots; the converse of a relation is one point of its code
space). All arms are trained the same way here: singleton rows, full batch, balanced loss.

Usage: EV_WORKERS=6 .venv/bin/python -m experiments.relation_roleheads_family   (EV_SMOKE=1 for the smoke run)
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
from experiments import relation_overlap as RO
from experiments import set_split_code as SC

nc, ROOT, X = RO.nc, RO.ROOT, RO.X
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'relation-roleheads-family-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/relation-roleheads-family-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (484,) if SMOKE else (484, 485, 486, 487)
ARMS = ('roleheads', 'linear', 'heads')
S_CTX, GROUP_A, N1, D = 8, 4, SC.N1, 96
K_BANK, H, Q, HT = 4, 16, 8, 32
T_TRAIN = 300 if SMOKE else 3000
LR = 1e-2
REL = list(SC.STRUCT_IDX)                       # the seven structural relations, indices into SC.RELS
NAMES = [SC.RELS[r] for r in REL]
WITHHELD = ('child', 'near')
GRID = np.arange(-10., 10.01, .25)
torch.set_num_threads(1)

A = torch.tensor(SC.A1[REL] > 0)                # (7, 86, 86): [r, i, j] = j answers i
DOMAIN = torch.zeros(len(REL), N1, dtype=torch.bool)
for k, r in enumerate(REL):
    DOMAIN[k, SC.MEM[r]] = True
TAUGHT = torch.ones(S_CTX, len(REL), dtype=torch.bool)
for c in range(GROUP_A, S_CTX):
    for w in WITHHELD:
        TAUGHT[c, NAMES.index(w)] = False


class Model(torch.nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        self.arm = arm
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.E = torch.nn.Parameter(rn(S_CTX, N1, D) / D ** .5)
        if arm == 'linear':
            self.B = torch.nn.Parameter(rn(K_BANK, D, D) / D ** .5)
            cd = K_BANK + 1
        elif arm == 'heads':
            self.B = torch.nn.Parameter(rn(H, D, D) / D ** .5)
            self.hb = torch.nn.Parameter(torch.zeros(H))
            cd = H + 1
        else:
            self.A0 = torch.nn.Parameter(torch.eye(D, HT) + rn(D, HT) / D)
            self.A = torch.nn.Parameter(rn(Q, D, HT) / D)
            self.B = torch.nn.Parameter(rn(H, HT, HT) / HT)
            self.hb = torch.nn.Parameter(torch.zeros(H))
            cd = H + 2 * Q + 1
        self.code = torch.nn.Parameter(rn(len(REL), cd) / cd ** .5)

    def score(self, codes, E):
        """codes (R, cd), E (C, N, D) -> logits (C, R, N, N), [c, r, i, j] for 'j answers i'."""
        if self.arm == 'linear':
            M = torch.einsum('rk,kde->rde', codes[:, :-1], self.B)
            return torch.einsum('cje,rde,cid->crij', E, M, E) + codes[None, :, -1, None, None]
        if self.arm == 'heads':
            G = torch.sigmoid(torch.einsum('cje,hde,cid->chij', E, self.B, E) + self.hb[None, :, None, None])
            return torch.einsum('rh,chij->crij', codes[:, :-1], G) + codes[None, :, -1, None, None]
        w, a, b, bias = codes[:, :H], codes[:, H:H + Q], codes[:, H + Q:H + 2 * Q], codes[:, -1]
        Aa = self.A0 + torch.einsum('rq,qdx->rdx', a, self.A)
        Ab = self.A0 + torch.einsum('rq,qdx->rdx', b, self.A)
        ti, tj = torch.einsum('cid,rdx->crix', E, Aa), torch.einsum('cid,rdx->crix', E, Ab)
        S = self.B + self.B.transpose(1, 2)
        G = torch.sigmoid(torch.einsum('crix,hxy,crjy->crhij', ti, S, tj) + self.hb[None, None, :, None, None])
        return torch.einsum('rh,crhij->crij', w, G) + bias[None, :, None, None]


def loss_fn(s):
    """Balanced loss over taught (context, relation) rows whose source is in the relation's domain."""
    y = A[None].expand_as(s).float()
    row = (TAUGHT[:, :, None] & DOMAIN[None]).float()[..., None]
    pos, neg = y * row, (1 - y) * row
    lp = (torch.nn.functional.softplus(-s) * pos).sum((0, 2, 3)) / pos.sum((0, 2, 3)).clamp(min=1)
    ln = (torch.nn.functional.softplus(s) * neg).sum((0, 2, 3)) / neg.sum((0, 2, 3)).clamp(min=1)
    return ((lp + ln) / 2).mean()


def f1_rows(pred, y):
    ne = y.any(1)
    tp = (pred & y).sum(1)
    return float((2 * tp / np.maximum(pred.sum(1) + y.sum(1), 1))[ne].mean())


def rel_reads(sc, k, tau):
    """sc: (C, N, N) logits for relation k on the given contexts. F1 over source rows with an answer, rejection
    of rows without one, ranking of the answers above every non-answer."""
    dom = DOMAIN[k].numpy()
    y = A[k].numpy()[dom]
    f1s, rej, rk = [], [], []
    for c in range(sc.shape[0]):
        s = sc[c][dom]
        f1s.append(f1_rows(s > tau, y))
        e = ~y.any(1)
        rej.append(float((~(s[e] > tau).any(1)).mean()) if e.any() else None)
        ne = np.flatnonzero(y.any(1))
        rk.append(float(np.mean([s[i][y[i]].min() > s[i][~y[i]].max() for i in ne])))
    return {'f1': float(np.mean(f1s)), 'empty_rejection': None if rej[0] is None else float(np.mean(rej)),
            'ranked_first': float(np.mean(rk))}


def low_tau(sc_taught, k):
    f = [float(np.mean([rel_reads(sc_taught[c:c + 1], k, t)['f1'] for c in range(sc_taught.shape[0])])) for t in GRID]
    return float(GRID[int(np.flatnonzero(np.array(f) >= max(f) - 1e-9)[0])])


def read(model):
    with torch.no_grad():
        S = model.score(model.code, model.E).numpy()
    out = {'threshold_0': {}, 'rule': {}, 'tau': {}}
    for k, nm in enumerate(NAMES):
        tau = low_tau(S[:GROUP_A, k], k)
        out['tau'][nm] = tau
        for key, t in (('threshold_0', 0.), ('rule', tau)):
            out[key][nm] = {'contexts_0_3': rel_reads(S[:GROUP_A, k], k, t), 'contexts_4_7': rel_reads(S[GROUP_A:, k], k, t)}
    if model.arm == 'roleheads':
        # construction check, not a finding: parent's code with the role vectors exchanged, read as `child`
        c = model.code.detach()[NAMES.index('parent')].clone()
        c[H:H + Q], c[H + Q:H + 2 * Q] = c[H + Q:H + 2 * Q].clone(), c[H:H + Q].clone()
        with torch.no_grad():
            Sw = model.score(c[None], model.E).numpy()[:, 0]
        kc = NAMES.index('child')
        out['swapped_parent_as_child'] = {'contexts_0_3': rel_reads(Sw[:GROUP_A], kc, 0.),
                                          'contexts_4_7': rel_reads(Sw[GROUP_A:], kc, 0.)}
        cc = model.code.detach()[kc]
        out['child_code_distance_to_swapped_parent'] = float((cc - c).norm() / cc.norm())
    # converse agreement on contexts 4-7: correlation of child's scores with parent's transposed scores, people rows
    kp, kc = NAMES.index('parent'), NAMES.index('child')
    dom = DOMAIN[kc].numpy()
    agr = [float(np.corrcoef(S[c, kc][np.ix_(dom, dom)].ravel(), S[c, kp].T[np.ix_(dom, dom)].ravel())[0, 1])
           for c in range(GROUP_A, S_CTX)]
    out['converse_agreement_4_7'] = float(np.mean(agr))
    return out


def run(job):
    arm, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    model = Model(arm, seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_TRAIN)
    curve = []
    for t in range(T_TRAIN):
        opt.zero_grad()
        loss = loss_fn(model.score(model.code, model.E))
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T_TRAIN // 8) == 0:
            curve.append([t + 1, float(loss)])
    t1, c1 = time.perf_counter(), time.process_time()
    reads = read(model)
    key = f'{arm}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict()}, ck)
    res = {'reads': reads, 'loss_curve': curve, 'n_params_shared': int(sum(p.numel() for n, p in model.named_parameters()
                                                                          if n not in ('code', 'E'))),
           'n_params_tables': int(model.E.numel()), 'code_dim': int(model.code.shape[1]),
           'checkpoint': {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}}
    rt = {'train_wall_seconds': t1 - t0, 'train_cpu_seconds': c1 - c0, 'read_cpu_seconds': time.process_time() - c1,
          'cpu_seconds': time.process_time() - c0, 'optimizer_steps': T_TRAIN, 'resumed': False,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


def summarize(results):
    cells, readings = {}, {}
    for arm in ARMS:
        rs = [results[f'{arm}-seed{s}']['reads'] for s in SEEDS]
        col = lambda f: [f(r) for r in rs]
        taught = lambda key: col(lambda r: float(np.mean([r[key][nm]['contexts_0_3']['f1'] for nm in NAMES])))
        told47 = lambda key: col(lambda r: float(np.mean([r[key][nm]['contexts_4_7']['f1'] for nm in NAMES
                                                          if nm not in WITHHELD])))
        c = {'taught_f1_threshold_0': taught('threshold_0'), 'taught_f1_rule': taught('rule'),
             'told_on_4_7_f1_rule': told47('rule'),
             'converse_agreement_4_7': col(lambda r: r['converse_agreement_4_7'])}
        for w in WITHHELD:
            for key in ('threshold_0', 'rule'):
                for f in ('f1', 'ranked_first', 'empty_rejection'):
                    c[f'{w}_withheld_{f}_{key}'] = col(lambda r: r[key][w]['contexts_4_7'][f])
        if arm == 'roleheads':
            c['swapped_parent_as_child_f1_4_7'] = col(lambda r: r['swapped_parent_as_child']['contexts_4_7']['f1'])
            c['child_code_distance_to_swapped_parent'] = col(lambda r: r['child_code_distance_to_swapped_parent'])
        cells[arm] = c
        fm = lambda v: float(np.mean(v))
        readings[arm] = {
            'fits': bool(sum(x >= .98 for x in c['taught_f1_threshold_0']) >= 3),
            'answered': bool(sum(x >= .90 for x in c['child_withheld_f1_rule']) >= 3),
            'child_f1_rule_mean': fm(c['child_withheld_f1_rule']),
            'near_answered': bool(sum(x >= .90 for x in c['near_withheld_f1_rule']) >= 3)}
    readings['roleheads_above_linear'] = bool(
        np.mean(cells['roleheads']['child_withheld_f1_rule']) - np.mean(cells['linear']['child_withheld_f1_rule']) >= .10
        and sum(a > b for a, b in zip(cells['roleheads']['child_withheld_f1_rule'], cells['linear']['child_withheld_f1_rule'])) >= 3)
    return {'cells': cells, 'readings': readings}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 6))
    jobs = [(a, s) for a in ARMS for s in SEEDS]
    task = DUR.durable(run, RUNS / 'done', '{0}-seed{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'python': sys.version, 'torch': torch.__version__, 'device': 'cpu', 'dtype': 'float32',
          'workers': workers, 'threads_per_worker': 1, 'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; model init from seed + 1000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
