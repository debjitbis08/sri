"""Frozen contract: docs/set-jepa-v1.md. Does a structured (additive) set embedding space give a JEPA-style
predictor untaught composition and few-row discovery that an unstructured set embedding of the same dimension does not?

World: relation overlap v1's family world (n = 48 entities with hidden +-1 features) plus 8 sparse family relations
for two-hop chains. Training is masked-object prediction in latent space: from the relation code and the source's
embedding, predict the embedding of the source's answer set. No decoder is trained with the model; collapse is
prevented by VICReg variance and covariance terms (no stop-gradient, no EMA target).

Arms = set space x predictor:
  space  `struct`: f(x) = x E (sum of entity codes; additive)
         `free`  : f(x) = g(x E), g a 2-layer ReLU MLP (DeepSets with a nonlinear readout; not additive)
  predictor `lin`: P(rho, h) = (sum_k rho_k B_k) h
            `mlp`: P(rho, h) = MLP([rho; h])
After training everything is frozen; an MLP probe from embeddings to membership is fitted on training embeddings only.
Reads: training fit; untaught two-hop chains by latent rollout, with probe cleanup between hops, and with the true
intermediate set; held-out converse, intersection and union codes fitted from a few rows in latent loss.

Usage: EV_WORKERS=6 .venv/bin/python -m experiments.set_jepa   (EV_SMOKE=1 for the smoke run; EV_PROBE=lr for
the pre-freeze learning-rate probe, training reads only)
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
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import number_systems as X

nc, ROOT = X.nc, X.ROOT
SMOKE = bool(os.environ.get('EV_SMOKE'))
PROBE_LR = os.environ.get('EV_PROBE')
NAME = 'set-jepa-v1' + ('-smoke' if SMOKE else '') + (
    f"-probe-lr{PROBE_LR}-d{os.environ.get('EV_D', 32)}-t{os.environ.get('EV_T', 4000)}-w{os.environ.get('EV_W', 'size')}-k{os.environ.get('EV_K', 48)}" if PROBE_LR else '')
CONTRACT = ROOT / 'docs/set-jepa-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (508,) if (SMOKE or PROBE_LR) else (508, 509, 510, 511)
SPACES, PREDS = ('struct', 'free'), ('lin', 'mlp')
ARMS = tuple(f'{s}-{p}' for s in SPACES for p in PREDS)
N, HID = 48, 128
_probe_env = lambda k, v: type(v)(os.environ.get(k, v)) if PROBE_LR else v   # overrides only in pre-freeze probes
K = _probe_env('EV_K', 48)
D = _probe_env('EV_D', 32)
N_BASE, P_BASE, N_SPARSE, P_SPARSE, P = 16, 0.2, 8, 0.05, 8
N_CHAINS = 16
T_TRAIN = 300 if SMOKE else _probe_env('EV_T', 4000)
LR = float(PROBE_LR) if PROBE_LR else 3e-3
LR_CODE, FIT_STEPS, RESTARTS = 5e-2, (60 if SMOKE else 200), 4
PROBE_STEPS, LR_PROBE = (300 if SMOKE else 2000), 3e-3
W_INV, W_VAR, W_COV = 25., 25., 1.
ROW_WEIGHT = _probe_env('EV_W', 'size')
KS = (4, 12)
TYPES = ('converse', 'and', 'or')
torch.set_num_threads(1)


# ---------------------------------------------------------------- world

def world(seed):
    """Training relations (names, bool R x N x N), held-out targets with controls, support rows, chain pairs."""
    g = np.random.default_rng(seed)
    z = g.choice([-1., 1.], size=(N, P))
    def fam(gen, density):
        s = z @ gen.standard_normal((P, P)) @ z.T
        return s > np.quantile(s, 1 - density)
    base = np.stack([fam(g, P_BASE) for _ in range(N_BASE)])
    sparse = np.stack([fam(g, P_SPARSE) for _ in range(N_SPARSE)])
    pairs = [(a, b) for a in range(N_BASE) for b in range(a + 1, N_BASE)]
    order = g.permutation(len(pairs))
    p_and, p_or = [pairs[i] for i in order[:8]], [pairs[i] for i in order[8:16]]
    t_and, t_or = [pairs[i] for i in order[16:20]], [pairs[i] for i in order[20:24]]
    names = [f'B{i}' for i in range(N_BASE)] + [f'S{i}' for i in range(N_SPARSE)]
    rels = list(base) + list(sparse)
    for i in range(8):
        names.append(f'conv(B{i})'); rels.append(base[i].T)
    for a, b in p_and:
        names.append(f'B{a}&B{b}'); rels.append(base[a] & base[b])
    for a, b in p_or:
        names.append(f'B{a}|B{b}'); rels.append(base[a] | base[b])
    targets = [(f'conv(B{i})', 'converse', base[i].T) for i in range(8, 12)]
    targets += [(f'B{a}&B{b}', 'and', base[a] & base[b]) for a, b in t_and]
    targets += [(f'B{a}|B{b}', 'or', base[a] | base[b]) for a, b in t_or]
    gc = np.random.default_rng(seed + 60000)
    targets += [(f'control-{nm}', 'control-' + ty, fam(gc, r.mean())) for nm, ty, r in list(targets)]
    support = {nm: np.sort(gc.permutation(N)[:max(KS)]) for nm, _, _ in targets}
    ordered = [(a, b) for a in range(N_SPARSE) for b in range(N_SPARSE) if a != b]
    chains = [ordered[i] for i in np.random.default_rng(seed + 70000).permutation(len(ordered))[:N_CHAINS]]
    chains = [(N_BASE + a, N_BASE + b) for a, b in chains]           # indices into the training relations
    return names, torch.tensor(np.stack(rels)), targets, support, chains


# ---------------------------------------------------------------- model

class Net(torch.nn.Module):
    def __init__(self, arm, n_rel, seed):
        super().__init__()
        self.space, self.pred = arm.split('-')
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.E = torch.nn.Parameter(rn(N, D) / D ** .5)
        self.code = torch.nn.Parameter(rn(n_rel, K) / K ** .5)
        if self.space == 'free':
            self.g1, self.g2 = torch.nn.Parameter(rn(D, HID) / D ** .5), torch.nn.Parameter(rn(HID, D) / HID ** .5)
            self.gb1, self.gb2 = torch.nn.Parameter(torch.zeros(HID)), torch.nn.Parameter(torch.zeros(D))
        if self.pred == 'lin':
            self.B = torch.nn.Parameter(rn(K, D, D) / D ** .5)
        else:
            self.p1c, self.p1h = torch.nn.Parameter(rn(K, HID) / K ** .5), torch.nn.Parameter(rn(D, HID) / D ** .5)
            self.p2 = torch.nn.Parameter(rn(HID, HID) / HID ** .5)
            self.p3 = torch.nn.Parameter(rn(HID, D) / HID ** .5)
            self.pb1, self.pb2, self.pb3 = (torch.nn.Parameter(torch.zeros(k)) for k in (HID, HID, D))

    def embed(self, x):
        """Set embedding of multi-hot rows x (..., N)."""
        h = x.float() @ self.E
        if self.space == 'free':
            h = F.relu(h @ self.g1 + self.gb1) @ self.g2 + self.gb2
        return h

    def predict(self, codes, h):
        """codes (C, K), h (C, M, D) -> (C, M, D)."""
        if self.pred == 'lin':
            M = torch.einsum('ck,kde->cde', codes, self.B)
            return torch.einsum('cde,cme->cmd', M, h)
        a = F.relu((codes @ self.p1c)[:, None] + h @ self.p1h + self.pb1)
        a = F.relu(a @ self.p2 + self.pb2)
        return a @ self.p3 + self.pb3

    def shared_params(self):
        return [p for n, p in self.named_parameters() if n != 'code']


def vicreg_terms(z):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var = F.relu(1 - std).mean()
    c = (z.T @ z) / (len(z) - 1)
    cov = (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]
    return var, cov


def eye():
    return torch.eye(N, dtype=torch.bool)


def jepa_loss(model, codes, R):
    """R (C, N, N) bool rows; context = each source as a singleton."""
    ctx = model.embed(eye())                                        # (N, D)
    tgt = model.embed(R)                                            # (C, N, D)
    pred = model.predict(codes, ctx.expand(len(codes), N, D))
    if ROW_WEIGHT == 'size':
        w = 1 / (R.float().sum(-1) + 1)                                # (C, N): 1 / (|S| + 1)
        inv = ((pred - tgt).pow(2).mean(-1) * w).sum() / w.sum()
    else:
        inv = (pred - tgt).pow(2).mean()
    var, cov = vicreg_terms(torch.cat([tgt.reshape(-1, D), ctx]))
    return W_INV * inv + W_VAR * var + W_COV * cov, (float(inv), float(var), float(cov))


# ---------------------------------------------------------------- probe and reads

class Probe(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.w1, self.w2 = torch.nn.Parameter(rn(D, HID) / D ** .5), torch.nn.Parameter(rn(HID, N) / HID ** .5)
        self.b1, self.b2 = torch.nn.Parameter(torch.zeros(HID)), torch.nn.Parameter(torch.zeros(N))

    def forward(self, h):
        return F.relu(h @ self.w1 + self.b1) @ self.w2 + self.b2


def balanced_bce(s, y):
    y = y.float()
    lp = (F.softplus(-s) * y).sum() / y.sum().clamp(min=1)
    ln = (F.softplus(s) * (1 - y)).sum() / (1 - y).sum().clamp(min=1)
    return (lp + ln) / 2


def fit_probe(model, R, seed):
    """Membership probe on training embeddings only (true answer sets of training rows and singletons)."""
    with torch.no_grad():
        X_ = torch.cat([R.reshape(-1, N), eye()])
        Z = model.embed(X_)
    probe = Probe(seed)
    opt = torch.optim.Adam(probe.parameters(), lr=LR_PROBE)
    for _ in range(PROBE_STEPS):
        opt.zero_grad()
        balanced_bce(probe(Z), X_).backward()
        opt.step()
    for p in probe.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        fit = f1(probe(Z) > 0, X_)
    return probe, fit


def f1(pred, y):
    tp = float((pred & y).sum()); fp = float((pred & ~y).sum()); fn = float((~pred & y).sum())
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def retrieval(model, pred, cands, rows):
    """pred (M, D) for query rows `rows` of the candidate sets cands (N, N) bool. Correct if the nearest candidate
    embedding (L2) has the same set as the query's true set."""
    with torch.no_grad():
        ce = model.embed(cands)
        nn_ = torch.cdist(pred, ce).argmin(1)
    return float(np.mean([bool((cands[int(j)] == cands[int(r)]).all()) for j, r in zip(nn_, rows)]))


def read(model, probe, pred, Y, rows):
    """Retrieval among all N rows of Y and probe micro F1, on query rows."""
    with torch.no_grad():
        return {'retrieval': retrieval(model, pred, Y, rows), 'f1': f1(probe(pred) > 0, Y[rows])}


def fit_code(model, init_codes, Y, rows):
    """New code fitted in latent loss on the given rows, everything else frozen; multi-start from the RESTARTS
    initial codes with lowest support loss."""
    with torch.no_grad():
        ctx = model.embed(eye())[rows]
        tgt = model.embed(Y[rows])
        l0 = (model.predict(init_codes, ctx.expand(len(init_codes), *ctx.shape)) - tgt).pow(2).mean((1, 2))
    keep = torch.argsort(l0, stable=True)[:RESTARTS]
    codes = torch.nn.Parameter(init_codes[keep].clone())
    opt = torch.optim.Adam([codes], lr=LR_CODE)
    for _ in range(FIT_STEPS):
        opt.zero_grad()
        (model.predict(codes, ctx.expand(len(keep), *ctx.shape)) - tgt).pow(2).mean((1, 2)).sum().backward()
        opt.step()
    with torch.no_grad():
        lf = (model.predict(codes, ctx.expand(len(keep), *ctx.shape)) - tgt).pow(2).mean((1, 2))
    return codes.detach()[int(torch.argmin(lf))]


def read_target(model, probe, init_codes, rel, sup):
    Y = torch.tensor(rel)
    with torch.no_grad():
        ctx = model.embed(eye())
    out = {}
    for k, rows in (('full', np.arange(N)),) + tuple((f'k{k}', sup[:k]) for k in KS):
        code = fit_code(model, init_codes, Y, rows)
        held = np.arange(N) if k == 'full' else np.setdiff1d(np.arange(N), rows)
        with torch.no_grad():
            pred = model.predict(code[None], ctx[held][None])[0]
        out[k] = read(model, probe, pred, Y, held)
    return out


def read_chains(model, probe, R, chains):
    ctx = model.embed(eye())
    allr = np.arange(N)
    out = []
    with torch.no_grad():
        for a, b in chains:
            A, Bm = R[a], R[b]
            Y = (A.float() @ Bm.float()) > 0
            ca, cb = model.code[a][None], model.code[b][None]
            h1 = model.predict(ca, ctx[None])[0]
            latent = model.predict(cb, h1[None])[0]
            cleaned = model.predict(cb, model.embed(probe(h1) > 0)[None])[0]
            oracle = model.predict(cb, model.embed(A)[None])[0]
            hop1 = read(model, probe, h1, A, allr)
            out.append({'pair': [a, b], 'density': float(Y.float().mean()), 'hop1': hop1,
                        'latent': read(model, probe, latent, Y, allr),
                        'cleanup': read(model, probe, cleaned, Y, allr),
                        'oracle': read(model, probe, oracle, Y, allr),
                        'hop1_set_exact': float((probe(h1) > 0).eq(A).all(1).float().mean())})
    return out


# ---------------------------------------------------------------- run

def run(job):
    arm, seed = job
    t0, c0 = time.perf_counter(), time.process_time()
    names, R, targets, support, chains = world(seed)
    model = Net(arm, len(names), seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_TRAIN)
    curve = []
    for t in range(T_TRAIN):
        opt.zero_grad()
        loss, parts = jepa_loss(model, model.code, R)
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T_TRAIN // 8) == 0:
            curve.append([t + 1, float(loss), *parts])
    t1, c1 = time.perf_counter(), time.process_time()
    for p in model.parameters():
        p.requires_grad_(False)
    probe, probe_fit = fit_probe(model, R, seed + 2000)
    t2, c2 = time.perf_counter(), time.process_time()
    with torch.no_grad():
        ctx = model.embed(eye())
        P_ = model.predict(model.code, ctx.expand(len(names), N, D))
        train = {nm: read(model, probe, P_[r], R[r], np.arange(N)) for r, nm in enumerate(names)}
        emb = model.embed(eye())
        geom = {'singleton_norm_median': float(emb.norm(dim=1).median()),
                'target_norm_median': float(model.embed(R).norm(dim=-1).median())}
    res = {'train': train,
           'train_retrieval_mean': float(np.mean([v['retrieval'] for v in train.values()])),
           'train_f1_mean': float(np.mean([v['f1'] for v in train.values()])),
           'probe_fit_f1': probe_fit, 'loss_curve': curve, 'geometry': geom,
           'n_params_shared': int(sum(p.numel() for p in model.shared_params())), 'n_relations': len(names)}
    if not PROBE_LR:
        res['chains'] = read_chains(model, probe, R, chains)
        init_codes = torch.cat([model.code.detach(), torch.zeros(1, K)])
        res['targets'] = {nm: {'type': ty, **read_target(model, probe, init_codes, rel, support[nm])}
                          for nm, ty, rel in targets}
    key = f'{arm}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'probe': probe.state_dict(), 'names': names}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}
    rt = {'train_wall_seconds': t1 - t0, 'train_cpu_seconds': c1 - c0,
          'probe_wall_seconds': t2 - t1, 'probe_cpu_seconds': c2 - c1,
          'read_wall_seconds': time.perf_counter() - t2, 'read_cpu_seconds': time.process_time() - c2,
          'cpu_seconds': time.process_time() - c0, 'optimizer_steps': T_TRAIN, 'probe_steps': PROBE_STEPS,
          'code_fit_steps': 0 if PROBE_LR else len(targets) * (1 + len(KS)) * FIT_STEPS * RESTARTS,
          'resumed': False, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


# ---------------------------------------------------------------- summary

def summarize(results):
    fm = lambda v: float(np.mean(v))
    nseed = min(3, len(SEEDS))
    out = {}
    for arm in ARMS:
        rs = [results[f'{arm}-seed{s}'] for s in SEEDS]
        cell = {'train_retrieval': [r['train_retrieval_mean'] for r in rs],
                'train_f1': [r['train_f1_mean'] for r in rs], 'probe_fit_f1': [r['probe_fit_f1'] for r in rs]}
        cell['fits'] = bool(sum(a >= .95 and b >= .90 for a, b in zip(cell['train_retrieval'], cell['train_f1']))
                            >= nseed)
        if PROBE_LR:
            out[arm] = cell
            continue
        for mode in ('hop1', 'latent', 'cleanup', 'oracle'):
            cell[f'chain_{mode}'] = {m: [fm([c[mode][m] for c in r['chains']]) for r in rs]
                                     for m in ('retrieval', 'f1')}
        lat = cell['chain_latent']
        cell['composes'] = bool(cell['fits'] and fm(lat['retrieval']) >= .80 and fm(lat['f1']) >= .80)
        cell['cleanup_gain'] = [c - l for c, l in zip(cell['chain_cleanup']['f1'], lat['f1'])]
        cell['cleanup_needed'] = bool(fm(cell['cleanup_gain']) >= .10)
        def tmean(r, ty, k, m):
            return fm([t[k][m] for t in r['targets'].values() if t['type'] == ty])
        for ty in TYPES:
            c = {k: {m: [tmean(r, ty, k, m) for r in rs] for m in ('retrieval', 'f1')}
                 for k in ('full',) + tuple(f'k{k}' for k in KS)}
            for k in ('full',) + tuple(f'k{k}' for k in KS):
                for m in ('retrieval', 'f1'):
                    c[k][f'control_{m}'] = [tmean(r, 'control-' + ty, k, m) for r in rs]
            k = f'k{max(KS)}'
            gains = [a - b for a, b in zip(c[k]['f1'], c[k]['control_f1'])]
            c['gain'] = gains
            c['discovered'] = bool(cell['fits'] and fm(c[k]['f1']) >= .80 and fm(gains) >= .20
                                   and sum(x > .10 for x in gains) >= nseed)
            c['partial'] = bool(cell['fits'] and fm(gains) >= .10 and not c['discovered'])
            c['representable'] = bool(fm(c['full']['f1']) >= .95)
            cell[ty] = c
        out[arm] = cell
    readings = {arm: {'fits': c['fits']} for arm, c in out.items()}
    if not PROBE_LR:
        for arm, c in out.items():
            readings[arm].update({'composes': c['composes'], 'cleanup_needed': c['cleanup_needed'],
                                  **{ty: ('discovered' if c[ty]['discovered'] else 'partial' if c[ty]['partial']
                                          else 'no') for ty in TYPES},
                                  **{f'{ty}_representable': c[ty]['representable'] for ty in TYPES}})
        for p in PREDS:
            s, f = out[f'struct-{p}'], out[f'free-{p}']
            gain = [a - b for a, b in zip(s['chain_latent']['f1'], f['chain_latent']['f1'])]
            readings[f'structure_helps_composition_{p}'] = bool(
                s['composes'] and not f['composes'] and fm(gain) >= .20 and sum(g > .10 for g in gain) >= nseed)
            readings[f'structure_chain_f1_gain_{p}'] = gain
            for ty in TYPES:
                readings[f'structure_helps_{ty}_{p}'] = bool(s[ty]['discovered'] and not f[ty]['discovered'])
    return {'cells': out, 'readings': readings}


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
          'cpu': 'see /proc/cpuinfo; AMD Ryzen 5 3600 expected', 'workers': workers, 'threads_per_worker': 1,
          'wall_seconds': time.perf_counter() - t0,
          'aggregate_worker_cpu_seconds': float(sum(r['cpu_seconds'] for r in tasks.values())),
          'aggregate_train_cpu_seconds': float(sum(r['train_cpu_seconds'] for r in tasks.values())),
          'aggregate_probe_cpu_seconds': float(sum(r['probe_cpu_seconds'] for r in tasks.values())),
          'aggregate_read_cpu_seconds': float(sum(r['read_cpu_seconds'] for r in tasks.values())),
          'fits': len(tasks), 'optimizer_updates': int(sum(r['optimizer_steps'] for r in tasks.values())),
          'probe_updates': int(sum(r['probe_steps'] for r in tasks.values())),
          'code_fit_updates': int(sum(r['code_fit_steps'] for r in tasks.values())),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; world from seed, model init seed + 1000, probe init seed + 2000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
