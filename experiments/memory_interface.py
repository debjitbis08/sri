"""Frozen contract: docs/memory-interface-v1.md. How should two-way heads (pair scorers) and an entity memory meet in a
hop, and do the snap (validity) and the critic (correctness) do separate jobs as entities grow?

World: n entities (64, 256, 1024) with hidden +-1 features; 12 `map` relations (feature-structured permutations, one
answer per source) and 8 `set` relations (feature-structured, about 2.5 answers per source). Every fact is told.
Components, all trained on single hops only:
  heads     : two-way heads (relation two-way v1's scorer) with entity codes E, trained by balanced BCE on sampled rows;
  memory    : the n entity codes E (frozen after the heads are trained) as keys and stored states;
  predictor : an MLP from [relation code; entity code] to a query (a vector and a bias) read against the memory keys
              by dot product; trained by balanced BCE over all keys, E frozen.
20% of each relation's rows are never told (neither the heads nor the predictor train on them); chains pass through
them, so errors of generalization are what the snap and the critic meet.
A hop maps every member of the current state and takes the union of answers. Interfaces:
  heads-all        : heads score all n candidates; accept logit > 0 (reference; full cost)
  shortlist-source : memory proposes the k keys nearest the member's own code (no predictor); heads decide
  shortlist-query  : memory proposes the k keys nearest the predictor's query; heads decide
  snap             : memory snap of the query: keys whose read score q . E_j + bias > 0; no check
  snap-critic      : the snap's members plus the next 2 keys by the same score; heads accept logit > 0
Reads along map chains (depth 8) and set chains (depth 3), per hop: exact rows, F1, candidate recall, snap members
that are valid but wrong, critic false accepts and false rejects, query margin, cost in head evaluations.

Usage: EV_WORKERS=6 .venv/bin/python -m experiments.memory_interface   (EV_SMOKE=1 smoke; EV_PROBE=1 fits only)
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
from scipy.optimize import linear_sum_assignment

from experiments import durable as DUR
from experiments import number_systems as X

nc, ROOT = X.nc, X.ROOT
SMOKE = bool(os.environ.get('EV_SMOKE'))
PROBE = bool(os.environ.get('EV_PROBE'))
TAG = os.environ.get('EV_TAG', '')
NAME = 'memory-interface-v1' + ('-smoke' if SMOKE else '') + ('-probe' if PROBE else '') + TAG
CONTRACT = ROOT / 'docs/memory-interface-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (520,) if (SMOKE or PROBE) else (524, 525, 526, 527)
NS = tuple(int(x) for x in os.environ.get('EV_NS', '64,256,1024').split(',')) if PROBE else (64, 256, 1024)
P = 12
N_MAPS, N_SETS, SET_ANSWERS = 12, 8, 2.5
D = int(os.environ.get('EV_D', 64)) if PROBE else 64
H = int(os.environ.get('EV_H', 64)) if PROBE else 64
HID = int(os.environ.get('EV_HID', 512)) if PROBE else 512
T_HEADS = 200 if SMOKE else int(os.environ.get('EV_TH', 3000)) if PROBE else 3000
T_PRED = 200 if SMOKE else int(os.environ.get('EV_TP', 3000)) if PROBE else 3000
BATCH = 64
LR_HEADS, LR_PRED = 1e-2, 3e-3
K_SHORT, RETRY = 8, 2
STATE_CAP = 64
N_CHAINS, N_READ = 12, 96
UNTOLD = 0.2
MAP_DEPTH, SET_DEPTH = 8, 3
ARMS = ('heads-all', 'shortlist-source', 'shortlist-query', 'snap', 'snap-critic')
torch.set_num_threads(1)
DEV = torch.device(os.environ.get('NFI_DEVICE', 'cpu'))
if DEV.type == 'cuda':
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
SCALE_UPDATES = (os.environ.get('EV_TSCALE', '1') == '1') if PROBE else True


def updates(base, n):
    """Updates grow with n so that each source is visited about as often at every size."""
    return base * max(1, n // 64) if SCALE_UPDATES and not SMOKE else base


# ---------------------------------------------------------------- world

def world(seed, n):
    g = np.random.default_rng(seed * 10 + n)
    z = g.choice([-1., 1.], size=(n, P))
    rels, kinds = [], []
    for _ in range(N_MAPS):
        s = z @ g.standard_normal((P, P)) @ z.T + 1e-6 * g.standard_normal((n, n))
        _, cols = linear_sum_assignment(-s)
        m = np.zeros((n, n), bool); m[np.arange(n), cols] = True
        rels.append(m); kinds.append('map')
    for _ in range(N_SETS):
        s = z @ g.standard_normal((P, P)) @ z.T + 1e-6 * g.standard_normal((n, n))
        rels.append(s > np.quantile(s, 1 - SET_ANSWERS / n)); kinds.append('set')
    gc = np.random.default_rng(seed * 10 + n + 5)
    chains = {'map': [[int(x) for x in gc.integers(0, N_MAPS, MAP_DEPTH)] for _ in range(N_CHAINS)],
              'set': [[int(x) for x in N_MAPS + gc.integers(0, N_SETS, SET_DEPTH)] for _ in range(N_CHAINS)]}
    starts = {k: [np.sort(gc.choice(n, min(n, N_READ), replace=False)) for _ in range(N_CHAINS)] for k in chains}
    gt = np.random.default_rng(seed * 10 + n + 9)
    told = np.ones((len(rels), n), bool)
    for r in range(len(rels)):
        told[r, gt.permutation(n)[:int(round(UNTOLD * n))]] = False
    return torch.tensor(np.stack(rels)), kinds, chains, starts, torch.tensor(told)


# ---------------------------------------------------------------- heads

class Heads(torch.nn.Module):
    def __init__(self, n, n_rel, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.E = torch.nn.Parameter(rn(n, D) / D ** .5)
        self.B = torch.nn.Parameter(rn(H, D, D) / D ** .5)
        self.hb = torch.nn.Parameter(torch.zeros(H))
        self.code = torch.nn.Parameter(rn(n_rel, 2 * H + 1) / (2 * H + 1) ** .5)

    def logits(self, rel, src, cand=None):
        """rel: relation index (int) or tensor (R,) of indices; src (S,) sources; cand (S, C) candidates or None for
        all entities. Returns (len(rel), S, C) or (S, C) for an int relation."""
        E = self.E
        Es = E[src]
        Ec = E if cand is None else E[cand]                                   # (n, D) or (S, C, D)
        fw = torch.einsum('hde,se->shd', self.B, Es)                          # B_h E_i
        bw = torch.einsum('hed,se->shd', self.B, Es)                          # B_h^T E_i
        if cand is None:
            Gf = torch.sigmoid(torch.einsum('shd,cd->hsc', fw, Ec) + self.hb[:, None, None])
            Gb = torch.sigmoid(torch.einsum('shd,cd->hsc', bw, Ec) + self.hb[:, None, None])
        else:
            Gf = torch.sigmoid(torch.einsum('shd,scd->hsc', fw, Ec) + self.hb[:, None, None])
            Gb = torch.sigmoid(torch.einsum('shd,scd->hsc', bw, Ec) + self.hb[:, None, None])
        c = self.code[rel] if not isinstance(rel, int) else self.code[rel][None]
        out = (torch.einsum('rh,hsc->rsc', c[:, :H], Gf) + torch.einsum('rh,hsc->rsc', c[:, H:2 * H], Gb)
               + c[:, -1, None, None])
        return out[0] if isinstance(rel, int) else out


def balanced(s, y, mask):
    """Per first index: (mean loss on positives + mean loss on negatives) / 2 over the told rows (mask broadcast over
    the candidate axis)."""
    mask = mask[..., None].float()
    pos, neg = y.float() * mask, (1 - y.float()) * mask
    lp = (F.softplus(-s) * pos).flatten(1).sum(1) / pos.flatten(1).sum(1).clamp(min=1)
    ln = (F.softplus(s) * neg).flatten(1).sum(1) / neg.flatten(1).sum(1).clamp(min=1)
    return (lp + ln) / 2


def train_heads(R, told, n, seed):
    model = Heads(n, R.shape[0], seed).to(DEV)
    T = updates(T_HEADS, n)
    opt = torch.optim.Adam(model.parameters(), lr=LR_HEADS)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    g = torch.Generator().manual_seed(seed + 7)
    allr = torch.arange(R.shape[0], device=DEV)
    curve = []
    for t in range(T):
        src = torch.randperm(n, generator=g)[:BATCH].to(DEV)
        opt.zero_grad()
        loss = balanced(model.logits(allr, src), R[:, src], told[:, src]).mean()
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T // 6) == 0:
            curve.append([t + 1, float(loss)])
    for p in model.parameters():
        p.requires_grad_(False)
    return model, curve


# ---------------------------------------------------------------- predictor

class Predictor(torch.nn.Module):
    def __init__(self, n_rel, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.code = torch.nn.Parameter(rn(n_rel, 32) / 32 ** .5)
        self.w1 = torch.nn.Parameter(rn(32 + D, HID) / (32 + D) ** .5)
        self.w2 = torch.nn.Parameter(rn(HID, HID) / HID ** .5)
        self.w3 = torch.nn.Parameter(rn(HID, D + 1) / HID ** .5)
        self.b1, self.b2, self.b3 = (torch.nn.Parameter(torch.zeros(k)) for k in (HID, HID, D + 1))

    def forward(self, rel, h):
        """rel (M,) relation indices; h (M, D) entity codes. Returns the query (M, D + 1): a vector read against the
        memory keys by dot product, and a bias."""
        a = F.relu(torch.cat([self.code[rel], h], -1) @ self.w1 + self.b1)
        a = F.relu(a @ self.w2 + self.b2)
        return a @ self.w3 + self.b3


def read_memory(q, E):
    """Memory read: one score per stored key, q . E_j + bias."""
    return q[:, :-1] @ E.T + q[:, -1:]


def train_predictor(E, R, told, n, seed):
    pred = Predictor(R.shape[0], seed).to(DEV)
    T = updates(T_PRED, n)
    opt = torch.optim.Adam(pred.parameters(), lr=LR_PRED)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    g = torch.Generator().manual_seed(seed + 7)
    nr = R.shape[0]
    curve = []
    for t in range(T):
        src = torch.randperm(n, generator=g)[:BATCH].to(DEV)
        rel = torch.arange(nr, device=DEV).repeat_interleave(len(src))
        s = src.repeat(nr)
        opt.zero_grad()
        sc = read_memory(pred(rel, E[s]), E).reshape(nr, len(src), n)
        loss = balanced(sc, R[rel, s].reshape(nr, len(src), n), told[rel, s].reshape(nr, len(src))).mean()
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % max(1, T // 6) == 0:
            curve.append([t + 1, float(loss)])
    for p in pred.parameters():
        p.requires_grad_(False)
    return pred, curve


# ---------------------------------------------------------------- hops

def hop_chunk(arm, heads, pred, r, members):
    """One hop of relation r for a list of member entities (duplicates allowed). Returns (per-member answer sets,
    stats aligned with `members`)."""
    E = heads.E
    n = E.shape[0]
    st = {'head_evals': 0, 'cand': [], 'snap': [], 'query': None}
    m = torch.tensor(members, device=DEV)
    if arm == 'heads-all':
        lg = heads.logits(r, m)
        st['head_evals'] = len(m) * n
        return [set(torch.nonzero(row > 0)[:, 0].tolist()) for row in lg], st
    if arm == 'shortlist-source':
        cand = torch.cdist(E[m], E).topk(K_SHORT, largest=False).indices
    else:
        q = pred(torch.full((len(m),), r, device=DEV), E[m])
        score = read_memory(q, E)
        st['query'] = q
        if arm == 'shortlist-query':
            cand = score.topk(K_SHORT).indices
        else:
            pos = score > 0
            snap = [torch.nonzero(row)[:, 0] for row in pos]
            st['snap'] = [set(x.tolist()) for x in snap]
            if arm == 'snap':
                return st['snap'], st
            width = min(n, int(pos.sum(1).max()) + RETRY)
            top = score.topk(width).indices
            keep = [torch.cat([x, c[~torch.isin(c, x)]])[:len(x) + RETRY] for x, c in zip(snap, top)]
            cand = torch.nn.utils.rnn.pad_sequence(keep, batch_first=True, padding_value=-1)
    valid = cand >= 0
    cc = cand.clamp(min=0)
    lg = heads.logits(r, m, cc)
    st['head_evals'] = int(valid.sum())
    ccl, vl, al = cc.tolist(), valid.tolist(), ((lg > 0) & valid).tolist()
    st['cand'] = [{c for c, v in zip(cr, vr) if v} for cr, vr in zip(ccl, vl)]
    return [{c for c, a in zip(cr, ar) if a} for cr, ar in zip(ccl, al)], st


def hop(arm, heads, pred, r, members, chunk=256):
    ans, st = [], {'head_evals': 0, 'cand': [], 'snap': [], 'query': []}
    for lo in range(0, len(members), chunk):
        a, s_ = hop_chunk(arm, heads, pred, r, members[lo:lo + chunk])
        ans += a
        st['head_evals'] += s_['head_evals']; st['cand'] += s_['cand']; st['snap'] += s_['snap']
        if s_['query'] is not None:
            st['query'].append(s_['query'])
    st['query'] = torch.cat(st['query']) if st['query'] else None
    return ans, st


def run_chain(arm, heads, pred, Rn, toldn, seq, start):
    """Every start entity is followed separately; one batched hop per step over all members of all states."""
    recs = []
    states = [{int(s0)} for s0 in start]
    truths = [{int(s0)} for s0 in start]
    for t, r in enumerate(seq):
        rc = dict(exact=0., tp=0., fp=0., fn=0., cand_recall_num=0., cand_recall_den=0., snap_members=0.,
                  snap_wrong=0., crit_wrong_cand=0., crit_false_acc=0., crit_true_cand=0., crit_false_rej=0.,
                  head_evals=0., capped=0, margin=[], rows=len(states), mt_rows=0., mt_exact=0., mu_rows=0.,
                  mu_exact=0., mu_wrong_cand=0., mu_false_acc=0., mu_snap=0., mu_snap_wrong=0.)
        row_truth = lambda j: set(np.flatnonzero(Rn[r, j]).tolist())
        pairs = [(si, mbr) for si, stt in enumerate(states) for mbr in sorted(stt)]
        per_ans, st = hop(arm, heads, pred, r, [mbr for _, mbr in pairs]) if pairs else ([], {
            'head_evals': 0, 'cand': [], 'snap': [], 'query': None})
        rc['head_evals'] = st['head_evals']
        if st['query'] is not None:
            sc = read_memory(st['query'], heads.E)
        new_states = [set() for _ in states]
        for k, (si, mbr) in enumerate(pairs):
            new_states[si] |= per_ans[k]
            tr = row_truth(mbr)
            is_told = bool(toldn[r, mbr])
            rc['mt_rows' if is_told else 'mu_rows'] += 1
            rc['mt_exact' if is_told else 'mu_exact'] += float(per_ans[k] == tr)
            if st['cand']:
                c = st['cand'][k]
                rc['cand_recall_num'] += len(c & tr); rc['cand_recall_den'] += len(tr)
                if arm == 'snap-critic':
                    acc_k = per_ans[k]
                    wrong, right = c - tr, c & tr
                    rc['crit_wrong_cand'] += len(wrong); rc['crit_false_acc'] += len(wrong & acc_k)
                    rc['crit_true_cand'] += len(right); rc['crit_false_rej'] += len(right - acc_k)
                    if not is_told:
                        rc['mu_wrong_cand'] += len(wrong); rc['mu_false_acc'] += len(wrong & acc_k)
            if st['snap']:
                sn = st['snap'][k]
                rc['snap_members'] += len(sn); rc['snap_wrong'] += len(sn - tr)
                if not is_told:
                    rc['mu_snap'] += len(sn); rc['mu_snap_wrong'] += len(sn - tr)
            if st['query'] is not None and len(tr) == 1:
                y = next(iter(tr))
                row = sc[k].clone()
                v = float(row[y]); row[y] = -float('inf')
                rc['margin'].append(v - float(row.max()))
        new_truths = []
        for si, tru in enumerate(truths):
            nt = set(np.flatnonzero(Rn[r, sorted(tru)].any(0)).tolist()) if tru else set()
            new_truths.append(nt)
            ans = new_states[si]
            rc['exact'] += float(ans == nt)
            rc['tp'] += len(ans & nt); rc['fp'] += len(ans - nt); rc['fn'] += len(nt - ans)
            if len(ans) > STATE_CAP:
                rc['capped'] += 1
                new_states[si] = set(sorted(ans)[:STATE_CAP])
        states, truths = new_states, new_truths
        recs.append(rc)
    out = []
    for rc in recs:
        rows = max(rc['rows'], 1)
        tp, fp, fn = rc['tp'], rc['fp'], rc['fn']
        out.append({'exact': rc['exact'] / rows,
                    'f1': 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn),
                    'cand_recall': rc['cand_recall_num'] / rc['cand_recall_den'] if rc['cand_recall_den'] else None,
                    'snap_wrong_frac': rc['snap_wrong'] / rc['snap_members'] if rc['snap_members'] else None,
                    'snap_members_per_row': rc['snap_members'] / rows,
                    'critic_false_accept': rc['crit_false_acc'] / rc['crit_wrong_cand'] if rc['crit_wrong_cand'] else None,
                    'critic_false_reject': rc['crit_false_rej'] / rc['crit_true_cand'] if rc['crit_true_cand'] else None,
                    'margin_mean': float(np.mean(rc['margin'])) if rc['margin'] else None,
                    'margin_positive': float(np.mean([x > 0 for x in rc['margin']])) if rc['margin'] else None,
                    'head_evals_per_row': rc['head_evals'] / rows, 'capped_rows': rc['capped'],
                    'member_exact_told': rc['mt_exact'] / rc['mt_rows'] if rc['mt_rows'] else None,
                    'member_exact_untold': rc['mu_exact'] / rc['mu_rows'] if rc['mu_rows'] else None,
                    'untold_member_frac': rc['mu_rows'] / max(rc['mt_rows'] + rc['mu_rows'], 1),
                    'snap_wrong_frac_untold': rc['mu_snap_wrong'] / rc['mu_snap'] if rc['mu_snap'] else None,
                    'critic_false_accept_untold': rc['mu_false_acc'] / rc['mu_wrong_cand'] if rc['mu_wrong_cand']
                    else None})
    return out


def single_hop_fit(heads, pred, R, told, kinds, n):
    """Single-hop exact rows and F1 per relation kind, on all sources, split into told rows (fit) and untold rows
    (generalization): heads at threshold 0; predictor query read against memory, score > 0."""
    out = {}
    E = heads.E
    with torch.no_grad():
        for kind in ('map', 'set'):
            idx = [i for i, k in enumerate(kinds) if k == kind]
            for who in ('heads', 'snap'):
                stats = {True: [0., 0., 0., 0., 0.], False: [0., 0., 0., 0., 0.]}     # rows, exact, tp, fp, fn
                for r in idx:
                    for lo in range(0, n, 256):
                        src = torch.arange(lo, min(n, lo + 256), device=DEV)
                        if who == 'heads':
                            pr = heads.logits(r, src) > 0
                        else:
                            pr = read_memory(pred(torch.full((len(src),), r, device=DEV), E[src]), E) > 0
                        y = R[r, src]
                        ex = pr.eq(y).all(-1)
                        for tl in (True, False):
                            sel = told[r, src] == tl
                            a = stats[tl]
                            a[0] += float(sel.sum()); a[1] += float(ex[sel].sum())
                            a[2] += float((pr & y)[sel].sum()); a[3] += float((pr & ~y)[sel].sum())
                            a[4] += float((~pr & y)[sel].sum())
                for tl, name in ((True, 'told'), (False, 'untold')):
                    rows, ex, tp, fp, fn = stats[tl]
                    out[f'{who}_{kind}_exact_{name}'] = ex / max(rows, 1)
                    out[f'{who}_{kind}_f1_{name}'] = 2 * tp / max(2 * tp + fp + fn, 1)
    return out


def run(job):
    n, seed = job
    if DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, chains, starts, told = world(seed, n)
    R, told = R.to(DEV), told.to(DEV)
    heads, hcurve = train_heads(R, told, n, seed + 1000)
    t1, c1 = time.perf_counter(), time.process_time()
    pred, pcurve = train_predictor(heads.E.detach(), R, told, n, seed + 2000)
    t2, c2 = time.perf_counter(), time.process_time()
    fit = single_hop_fit(heads, pred, R, told, kinds, n)
    res = {'fit': fit, 'heads_curve': hcurve, 'pred_curve': pcurve,
           'E_norm_median': float(heads.E.norm(dim=1).median()),
           'E_nearest_cos_median': float((lambda C: (C - 2 * torch.eye(n, device=DEV)).max(1).values.median())(
               F.normalize(heads.E, dim=1) @ F.normalize(heads.E, dim=1).T).cpu())}
    if not PROBE:
        with torch.no_grad():
            Rn, toldn = R.cpu().numpy(), told.cpu().numpy()
            res['chains'] = {arm: {kind: [run_chain(arm, heads, pred, Rn, toldn, seq, st)
                                          for seq, st in zip(chains[kind], starts[kind])]
                                   for kind in ('map', 'set')} for arm in ARMS}
    key = f'n{n}-seed{seed}'
    ck = RUNS / 'states' / f'{key}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'heads': {k: v.cpu() for k, v in heads.state_dict().items()},
                'pred': {k: v.cpu() for k, v in pred.state_dict().items()}}, ck)
    res['checkpoint'] = {'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)}
    rt = {'heads_cpu_seconds': c1 - c0, 'pred_cpu_seconds': c2 - c1, 'read_cpu_seconds': time.process_time() - c2,
          'heads_wall_seconds': t1 - t0, 'pred_wall_seconds': t2 - t1, 'read_wall_seconds': time.perf_counter() - t2,
          'cpu_seconds': time.process_time() - c0, 'heads_updates': updates(T_HEADS, n),
          'pred_updates': updates(T_PRED, n), 'device': str(DEV),
          'resumed': False, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return key, res, rt


# ---------------------------------------------------------------- summary

def summarize(results):
    nseed = min(3, len(SEEDS))
    fm = lambda v: float(np.mean(v))
    def mean_hops(r, arm, kind, field):
        L = MAP_DEPTH if kind == 'map' else SET_DEPTH
        out = []
        for t in range(L):
            v = [ch[t][field] for ch in r['chains'][arm][kind] if ch[t][field] is not None]
            out.append(float(np.mean(v)) if v else None)
        return out
    cells, readings = {}, {}
    for n in NS:
        rs = [results[f'n{n}-seed{s}'] for s in SEEDS]
        c = {'fit': {k: [r['fit'][k] for r in rs] for k in rs[0]['fit']},
             'E_nearest_cos_median': [r['E_nearest_cos_median'] for r in rs]}
        c['heads_fit'] = bool(sum(a >= .95 and b >= .90 for a, b in zip(c['fit']['heads_map_exact_told'],
                                                                         c['fit']['heads_set_f1_told'])) >= nseed)
        c['predictor_fit'] = bool(sum(a >= .95 and b >= .90 for a, b in zip(c['fit']['snap_map_exact_told'],
                                                                             c['fit']['snap_set_f1_told'])) >= nseed)
        if PROBE:
            cells[f'n{n}'] = c; readings[f'n{n}'] = {'heads_fit': c['heads_fit'], 'predictor_fit': c['predictor_fit']}
            continue
        for arm in ARMS:
            for kind in ('map', 'set'):
                c[f'{arm}-{kind}'] = {f: [mean_hops(r, arm, kind, f) for r in rs]
                                      for f in ('exact', 'f1', 'cand_recall', 'snap_wrong_frac', 'snap_members_per_row',
                                                'critic_false_accept', 'critic_false_reject', 'margin_mean',
                                                'margin_positive', 'head_evals_per_row', 'capped_rows',
                                                'member_exact_told', 'member_exact_untold', 'untold_member_frac',
                                                'snap_wrong_frac_untold', 'critic_false_accept_untold')}
        rd = {'heads_fit': c['heads_fit'], 'predictor_fit': c['predictor_fit']}
        last = lambda arm, kind, f: [x[-1] for x in c[f'{arm}-{kind}'][f]]
        ok = c['heads_fit'] and c['predictor_fit']
        ref8 = fm(last('heads-all', 'map', 'exact'))
        for arm in ARMS:
            e8 = fm(last(arm, 'map', 'exact')); s3 = fm(last(arm, 'set', 'f1'))
            rd[f'{arm}_map_exact_d8'] = e8
            rd[f'{arm}_set_f1_d3'] = s3
            rd[f'{arm}_holds'] = bool(ok and e8 >= .80 and s3 >= .80)
            rd[f'{arm}_matches_full'] = bool(ok and arm != 'heads-all' and e8 >= ref8 - .05
                                             and s3 >= fm(last('heads-all', 'set', 'f1')) - .05)
            rd[f'{arm}_head_evals_per_row_d1'] = fm([x[0] for x in c[f'{arm}-map']['head_evals_per_row']])
        sw = [x for v in c['snap-map']['snap_wrong_frac'] for x in v if x is not None]
        rd['snap_valid_but_wrong_map'] = fm(sw) if sw else None
        fa = [x for v in c['snap-critic-map']['critic_false_accept'] for x in v if x is not None]
        fr = [x for v in c['snap-critic-map']['critic_false_reject'] for x in v if x is not None]
        rd['critic_false_accept_map'] = fm(fa) if fa else None
        rd['critic_false_reject_map'] = fm(fr) if fr else None
        rd['critic_separates'] = bool(ok and fa and fr and fm(fa) <= .05 and fm(fr) <= .05)
        add = [a - b for a, b in zip(last('snap-critic', 'map', 'exact'), last('snap', 'map', 'exact'))]
        rd['critic_gain_map_d8'] = add
        rd['critic_adds'] = bool(ok and fm(add) >= .05 and sum(x > 0 for x in add) >= nseed)
        for who in ('heads', 'snap'):
            rd[f'{who}_untold_map_exact'] = fm(c['fit'][f'{who}_map_exact_untold'])
            rd[f'{who}_untold_set_f1'] = fm(c['fit'][f'{who}_set_f1_untold'])
        swu = [x for v in c['snap-map']['snap_wrong_frac_untold'] for x in v if x is not None]
        rd['snap_valid_but_wrong_untold_map'] = fm(swu) if swu else None
        fau = [x for v in c['snap-critic-map']['critic_false_accept_untold'] for x in v if x is not None]
        rd['critic_false_accept_untold_map'] = fm(fau) if fau else None
        cells[f'n{n}'], readings[f'n{n}'] = c, rd
    if not PROBE:
        for arm in ARMS:
            readings[f'{arm}_scales'] = bool(all(readings[f'n{n}'][f'{arm}_holds'] for n in NS))
    return {'cells': cells, 'readings': readings}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 6))
    jobs = sorted([(n, s) for n in NS for s in SEEDS], key=lambda j: -j[0])
    task = DUR.durable(run, RUNS / 'done', 'n{0}-seed{1}')
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    results = DUR.roundtrip({k: r for k, r, _ in out})
    tasks = {k: r for k, _, r in out}
    summary = summarize(results)
    agg = lambda f: float(sum(r[f] for r in tasks.values()))
    rt = {'scope': 'nondeterministic timing', 'command': ' '.join(sys.argv), 'revision': X.git('rev-parse', 'HEAD'),
          'dirty_including_untracked': bool(X.git('status', '--porcelain')),
          'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None, 'runner_sha256': nc.sha256(__file__),
          'python': sys.version, 'torch': torch.__version__, 'device': str(DEV), 'dtype': 'float32',
          'gpu': torch.cuda.get_device_name(0) if DEV.type == 'cuda' else None,
          'cpu': 'see /proc/cpuinfo; AMD Ryzen 5 3600 expected', 'workers': workers, 'threads_per_worker': 1,
          'wall_seconds': time.perf_counter() - t0, 'aggregate_worker_cpu_seconds': agg('cpu_seconds'),
          'aggregate_heads_cpu_seconds': agg('heads_cpu_seconds'), 'aggregate_pred_cpu_seconds': agg('pred_cpu_seconds'),
          'aggregate_read_cpu_seconds': agg('read_cpu_seconds'), 'fits': len(tasks),
          'resumed_tasks': int(sum(bool(r.get('resumed')) for r in tasks.values())),
          'largest_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, 'tasks': tasks,
          'seed_policy': f'seeds {SEEDS}; world seed*10+n, heads seed+1000, predictor seed+2000'}
    DUR.atomic_write(f'{REPORT}.json', json.dumps({'status': NAME, 'results': results}, sort_keys=True).encode())
    DUR.atomic_write(f'{REPORT}-summary.json', json.dumps(DUR.roundtrip(summary), sort_keys=True, indent=1).encode())
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(summary['readings']), indent=1))


if __name__ == '__main__':
    main()
