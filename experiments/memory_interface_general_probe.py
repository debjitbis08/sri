"""Probe, not a frozen contract: plan in docs/memory-interface-general-probe.md. One architecture checked on both
fixtures before a fresh-seed contract: does a K-branch bilinear readout with a residual nonlinear sense learn from
51 told rows (v4 world) and still handle v5's rule families at 819 told rows?

Sense (arm `res-l<lambda>`): E = normalize(z W + w0 + u(z)), u = v4's two-layer ReLU encoder (P -> 128 -> d); the
penalty lambda * mean_i |u(z_i)|^2 over all n entities each update. Correction after the first wave: this penalty is
escapable by shrinking W, w0 and u together (E unchanged, penalty falls as c^2). Wave 2 arms `nres-l<lambda>`:
E = normalize(normalize(z W + w0) + u(z)), the linear path unit-norm by construction, same penalty; u's initial
output scaled by 1/sqrt(d), so at init nres-l0.64 equals wave 1's res-l0.01 (|zW + w0| ~ sqrt(d) = 8) with the escape closed.
Arm `base`: v4's sense, normalize(u(z)), no penalty (ablation).
Heads: K = 4 branch soft-OR bilinear readout over the shared forms (wave 5 `kb4`).
Predictor (snap): K = 4 bilinear queries per relation, q_rk(i) = Q_rk E_i, read against the memory keys E by
logsumexp_k(q_rk(i) . E_j + b_rk); trained on the heads' frozen codes, as v4's predictor.
Wave 2 also trains a factorised predictor (`fsnap`) on the same frozen codes: Q_rk = U_rk V_rk^T, decay on U and V
(the product's decay is a nuclear-norm penalty on Q, as the heads' shared-basis product; Srebro et al. 2005).
Settings otherwise v4's (AdamW lr 3e-3, decay 0.1 on B, branch codes and Q; 48,000 updates each; batch 64; cosine).

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_general_probe <fixture> <arm>
       fixture v4-51 (v4 world, 51 told rows) or v5-819 (v5 world, 819 told rows); EV_SMOKE=1 for 200 updates
       ... summary
Writes reports/memory-interface-general-probe-<fixture>-<arm>.json, ...-runtime.json, ...-summary.json
"""
import json
import resource
import sys
import time

import torch
import torch.nn.functional as F

FIXTURE = sys.argv[1] if len(sys.argv) > 2 else None
if FIXTURE == 'v5-819':
    from experiments import memory_interface_v5 as V5                      # noqa: F401  patches the world
from experiments import durable as DUR                                      # noqa: E402
from experiments import memory_interface_small_told_diagnostic as SD        # noqa: E402
from experiments import memory_interface_v4_small_told_posthoc as PH        # noqa: E402

MI, TF, V4, N = SD.MI, SD.TF, SD.V4, SD.N
SEED, K = 520, 4
NAME = 'memory-interface-general-probe' + ('-smoke' if MI.SMOKE else '')
FIXTURES = {'v4-51': 0.05, 'v5-819': 0.8}
ARMS = {'res-l0.1': 0.1, 'res-l0.01': 0.01, 'base': None}
ARMS2 = {'nres-l0.64': 0.64, 'nres-l0.01': 0.01}   # wave 2: unit-norm linear path
ALL_ARMS = {**ARMS, **ARMS2}
FAM = (['perm'] * 4 + ['parity'] * 4 + ['cond'] * 4 + ['perm', 'parity', 'cond', 'parity', 'cond', 'perm', 'parity',
                                                       'cond'])


class Sense(SD.Arm):
    """kb4 heads with v4's sense (res=False) or the residual sense (res=True)."""

    def __init__(self, n_rel, seed, res, unit=False):
        super().__init__('base', n_rel, seed, K=K)
        self.res, self.unit = res, unit
        if res:
            g = torch.Generator().manual_seed(seed + 53)
            P = self.z.shape[1]
            self.l1 = torch.nn.Parameter(torch.randn(P, MI.D, generator=g) / P ** .5)
            self.lb = torch.nn.Parameter(torch.zeros(MI.D))
            if unit:   # u's init output / sqrt(d), so normalize(lin/|lin| + u) at init equals wave 1's normalize(lin + 8u)
                with torch.no_grad():
                    self.e2.div_(MI.D ** .5); self.eb2.div_(MI.D ** .5)

    def u(self):
        return torch.relu(self.z @ self.e1 + self.eb1) @ self.e2 + self.eb2

    def raw_linear(self):
        return self.z @ self.l1 + self.lb

    def linear(self):
        return F.normalize(self.raw_linear(), dim=1) if self.unit else self.raw_linear()

    @property
    def E(self):
        if self.res:
            return F.normalize(self.linear() + self.u(), dim=1)
        return super().E


class KPred(torch.nn.Module):
    """K bilinear queries per relation read against the memory keys, combined by logsumexp."""

    def __init__(self, n_rel, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.Q = torch.nn.Parameter(torch.randn(n_rel, K, MI.D, MI.D, generator=g) / MI.D)
        self.b = torch.nn.Parameter(torch.zeros(n_rel, K))

    def scores(self, rels, Es, E):
        """rels: tensor (R,) of relation indices; Es (S, d) source codes; returns (R, S, n)."""
        q = torch.einsum('rkde,se->rksd', self.Q[rels], Es)
        s = torch.einsum('rksd,cd->rksc', q, E) + self.b[rels][:, :, None, None]
        return torch.logsumexp(s, dim=1)


class FPred(KPred):
    """KPred with Q_rk = U_rk V_rk^T, U and V decayed (init scaled so U V^T entries match KPred's 1/D)."""

    def __init__(self, n_rel, seed):
        super().__init__(n_rel, seed)
        del self.Q
        g = torch.Generator().manual_seed(seed + 1)
        a = MI.D ** -0.75
        self.U = torch.nn.Parameter(torch.randn(n_rel, K, MI.D, MI.D, generator=g) * a)
        self.V = torch.nn.Parameter(torch.randn(n_rel, K, MI.D, MI.D, generator=g) * a)

    @property
    def Q(self):
        return self.U @ self.V.transpose(-1, -2)


def evaluate(score, R, rows, kinds, fams):
    """score(r, src) -> (S, n). Map exact, top-1, false positives / negatives per row; set exact and F1; over the
    relations whose family is in fams and the rows selected by rows (n_rel, n)."""
    out = {}
    with torch.no_grad():
        for kind in ('map', 'set'):
            a = dict(rows=0, exact=0, top1=0, fp=0, fn=0, tp=0)
            for r in [i for i, k in enumerate(kinds) if k == kind and FAM[i] in fams]:
                src = torch.nonzero(rows[r])[:, 0]
                if len(src) == 0:
                    continue
                s = torch.cat([score(r, src[lo:lo + 256]) for lo in range(0, len(src), 256)])
                y, p = R[r, src], s > 0
                a['rows'] += len(src); a['exact'] += int(p.eq(y).all(1).sum())
                a['top1'] += int(y.gather(1, s.argmax(1, keepdim=True)).sum())
                a['tp'] += int((p & y).sum()); a['fp'] += int((p & ~y).sum()); a['fn'] += int((~p & y).sum())
            n_ = max(a['rows'], 1)
            out[f'{kind}_exact'] = a['exact'] / n_
            out[f'{kind}_f1'] = 2 * a['tp'] / max(2 * a['tp'] + a['fp'] + a['fn'], 1)
            if kind == 'map':
                out['map_top1'] = a['top1'] / n_
                out['map_fp_per_row'], out['map_fn_per_row'] = a['fp'] / n_, a['fn'] / n_
    return out


def reads(heads, pred, R, train, ev, kinds, fixture, fpred=None):
    E = heads.E
    groups = {'all': ('perm', 'parity', 'cond')}
    if fixture == 'v5-819':
        groups.update({f: (f,) for f in ('perm', 'parity', 'cond')})
    hs = lambda r, src: heads.logits(r, src)
    ps = lambda r, src: pred.scores(torch.tensor([r], device=MI.DEV), E[src], E)[0]
    learners = [('heads', hs), ('snap', ps)]
    if fpred is not None:
        learners.append(('fsnap', lambda r, src: fpred.scores(torch.tensor([r], device=MI.DEV), E[src], E)[0]))
    out = {}
    for g, fams in groups.items():
        for who, fn in learners:
            for split, rows in (('told', train), ('untold', ~ev)):
                for k, v in evaluate(fn, R, rows, kinds, fams).items():
                    out[f'{g}/{who}_{k}_{split}'] = v
    with torch.no_grad():
        maps = [i for i, k in enumerate(kinds) if k == 'map' and FAM[i] == 'perm']
        out['ridge_map_on_codes_perm_untold'] = PH.linear_reader(E, R, train, ev, maps, SD.LAM)
        if heads.res:
            lin, u = heads.linear(), heads.u()
            out['u_to_linear_norm_ratio_mean'] = float((u.norm(dim=1) / lin.norm(dim=1)).mean())
            out['raw_linear_norm_mean'] = float(heads.raw_linear().norm(dim=1).mean())
    return out


def fit(model, decay, rest, step_loss, seed, every=None):
    T = MI.updates(MI.T_HEADS, N)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': V4.WD}, {'params': rest, 'weight_decay': 0.0}],
                            lr=V4.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    g = torch.Generator().manual_seed(seed + 7)
    curve = []
    for t in range(T):
        src = torch.randperm(N, generator=g)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        loss, extra = step_loss(src)
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T // 6) == 0:
            curve.append({'update': t + 1, 'loss': float(loss.detach()), **extra(), **(every() if every else {})})
            print(t + 1, {k: round(v, 4) for k, v in curve[-1].items()}, flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return curve, T


def run(fixture, arm):
    path = MI.ROOT / 'reports' / f'{NAME}-{fixture}-{arm}.json'
    if path.exists():
        print(fixture, arm, 'done already', flush=True)
        return
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, _, _, told_world = MI.world(SEED, N)
    train, ev = TF.masks(SEED, N, FIXTURES[fixture], R.shape[0])
    assert torch.equal(ev, told_world)
    R, train, ev = R.to(MI.DEV), train.to(MI.DEV), ev.to(MI.DEV)
    lam = ALL_ARMS[arm]
    wave2 = arm in ARMS2
    heads = Sense(R.shape[0], SEED + 1000, res=lam is not None, unit=wave2).to(MI.DEV)
    named = [(k, p) for k, p in heads.named_parameters() if p.requires_grad]
    allr = torch.arange(R.shape[0], device=MI.DEV)
    state = {}

    def heads_loss(src):
        loss = MI.balanced(heads.logits(allr, src), R[:, src], train[:, src]).mean()
        if lam is not None:
            state['pen'] = heads.u().pow(2).sum(1).mean()
            loss = loss + lam * state['pen']
        return loss, lambda: ({'u_sq_mean': float(state['pen'])} if lam is not None else {})

    def heads_reads():
        r = evaluate(lambda rr, s: heads.logits(rr, s), R, ~ev, kinds, ('perm', 'parity', 'cond'))
        t = evaluate(lambda rr, s: heads.logits(rr, s), R, train, kinds, ('perm', 'parity', 'cond'))
        return {'map_exact_told': t['map_exact'], 'map_exact_untold': r['map_exact'], 'set_f1_untold': r['set_f1']}
    hcurve, T = fit(heads, [p for k, p in named if k in ('B', 'kcode')], [p for k, p in named if k not in ('B', 'kcode')],
                    heads_loss, SEED + 1000, heads_reads)
    t1, c1 = time.perf_counter(), time.process_time()
    E = heads.E.detach()
    pred = KPred(R.shape[0], SEED + 2000).to(MI.DEV)

    def pred_loss(src):
        return MI.balanced(pred.scores(allr, E[src], E), R[:, src], train[:, src]).mean(), dict
    pcurve, _ = fit(pred, [pred.Q], [pred.b], pred_loss, SEED + 2000)
    fpred, fcurve, tf = None, None, None
    if wave2:
        tf0 = time.perf_counter()
        fpred = FPred(R.shape[0], SEED + 2000).to(MI.DEV)

        def fpred_loss(src):
            return MI.balanced(fpred.scores(allr, E[src], E), R[:, src], train[:, src]).mean(), dict
        fcurve, _ = fit(fpred, [fpred.U, fpred.V], [fpred.b], fpred_loss, SEED + 2000)
        tf = time.perf_counter() - tf0
    t2, c2 = time.perf_counter(), time.process_time()
    res = {'fixture': fixture, 'arm': arm, 'lambda': lam, 'K': K, 'seed': SEED, 'updates_each': T,
           'told_rows_per_relation': int(round(FIXTURES[fixture] * N)), 'heads_curve': hcurve, 'pred_curve': pcurve,
           'reads': reads(heads, pred, R, train, ev, kinds, fixture, fpred)}
    if wave2:
        res['fpred_curve'] = fcurve
    ck = MI.ROOT / 'runs' / NAME / 'states' / f'{fixture}-{arm}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'heads': {k: v.cpu() for k, v in heads.state_dict().items()},
                'pred': {k: v.cpu() for k, v in pred.state_dict().items()},
                'fpred': {k: v.cpu() for k, v in fpred.state_dict().items()} if fpred else None}, ck)
    res['checkpoint'] = str(ck.relative_to(MI.ROOT))
    rt = {'scope': 'nondeterministic timing', 'fixture': fixture, 'arm': arm,
          'heads_wall_seconds': t1 - t0, 'pred_wall_seconds': t2 - t1, 'fpred_wall_seconds_within_pred': tf, 'read_wall_seconds': time.perf_counter() - t2,
          'heads_cpu_seconds': c1 - c0, 'pred_cpu_seconds': c2 - c1, 'cpu_seconds': time.process_time() - c0,
          'device': str(MI.DEV), 'gpu_peak_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'torch': torch.__version__,
          'revision': MI.X.git('rev-parse', 'HEAD'), 'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
          'runner_sha256': MI.nc.sha256(__file__),
          'parameters': {'heads': sum(p.numel() for p in heads.parameters()), 'pred': sum(p.numel() for p in pred.parameters()),
                         'fpred': sum(p.numel() for p in fpred.parameters()) if fpred else None}}
    DUR.atomic_write(str(path).replace('.json', '-runtime.json'), json.dumps(DUR.roundtrip(rt), sort_keys=True,
                                                                             indent=1).encode())
    DUR.atomic_write(str(path), json.dumps(DUR.roundtrip(res), sort_keys=True, indent=1).encode())
    print(fixture, arm, {k: round(v, 3) for k, v in res['reads'].items() if 'untold' in k and ('exact' in k or 'f1' in k)
                         and 'set_exact' not in k}, flush=True)


def summary():
    out = {}
    for fx in FIXTURES:
        for arm in ALL_ARMS:
            p = MI.ROOT / 'reports' / f'{NAME}-{fx}-{arm}.json'
            if not p.exists():
                continue
            r = json.load(open(p))['reads']
            row = {}
            if fx == 'v4-51':
                for who in [w for w in ('heads', 'snap', 'fsnap') if f'all/{w}_map_exact_untold' in r]:
                    m, s = r[f'all/{who}_map_exact_untold'], r[f'all/{who}_set_f1_untold']
                    row[who] = {'maps learn': m >= 0.5, 'sets learn': s >= 0.5, 'untold map exact': m,
                                'untold set f1': s, 'told map exact': r[f'all/{who}_map_exact_told']}
            else:
                for who in [w for w in ('heads', 'snap', 'fsnap') if f'all/{w}_map_exact_untold' in r]:
                    row[who] = {f: {'handles': r[f'{f}/{who}_map_exact_told'] >= 0.99 and r[f'{f}/{who}_map_exact_untold'] >= 0.90,
                                    'untold map exact': r[f'{f}/{who}_map_exact_untold'],
                                    'untold set f1': r[f'{f}/{who}_set_f1_untold']} for f in ('perm', 'parity', 'cond')}
            row['ridge_map_on_codes_perm_untold'] = r['ridge_map_on_codes_perm_untold']
            for q in ('u_to_linear_norm_ratio_mean', 'raw_linear_norm_mean'):
                if q in r:
                    row[q] = r[q]
            out[f'{fx}/{arm}'] = row
    passes = {}
    for arm in ALL_ARMS:
        a, b = out.get(f'v4-51/{arm}'), out.get(f'v5-819/{arm}')
        if a and b:
            passes[arm] = {who: bool(a[who]['maps learn'] and a[who]['sets learn']
                                     and all(b[who][f]['handles'] for f in ('perm', 'parity', 'cond')))
                           for who in ('heads', 'snap', 'fsnap') if who in a and who in b}
    out['passes both'] = passes
    DUR.atomic_write(str(MI.ROOT / 'reports' / f'{NAME}-summary.json'),
                     json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(out), indent=1))


if __name__ == '__main__':
    summary() if sys.argv[1] == 'summary' else run(sys.argv[1], sys.argv[2])
