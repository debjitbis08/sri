"""Hop controller v1 (contract: docs/set-controller-v1.md).

A learned controller chooses, at every step, one relation to apply or STOP. The executor is fixed: frozen copies8
d = 384 entity codes and operators, one hop, then calibrated hard re-encoding (the processor study's baseline). It
keeps the current set S and the accumulated set A (union of all sets reached), and exposes the codes of S and of the
newly reached members N = S and not A_before. The question is (mode, relation, k): `repeat` applies the relation
exactly k times and answers S; `closure` applies it until nothing new is reached and answers A. The readout (S or A)
is part of the question; the controller chooses the relations and when to stop.

Arms: told (supervised on oracle action sequences, teacher-forced; reference), answer (REINFORCE from the answer score
minus 0.01 per hop; main), answer-nonovelty (the same without the N input), plus untrained references
oracle-program (true actions and true stop) and stop-rule (built-in: repeat k times, or apply until N is empty).

  EV_WORKERS=4 .venv/bin/python -m experiments.set_controller        (rerun to resume)
  EV_SMOKE=1 ... mechanics check (seed 450, 150 updates)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import gzip
import json
import multiprocessing
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import set_scaling as SS
from experiments import set_norm_decoder as ND

ROOT, nc = SS.ROOT, SS.nc
SMOKE = bool(os.environ.get('EV_SMOKE'))
NAME = 'set-controller-v1' + ('-smoke' if SMOKE else '')
CONTRACT = ROOT / 'docs/set-controller-v1.md'
RUNS, REPORT = ROOT / 'runs' / NAME, ROOT / 'reports' / NAME
SEEDS = (450,) if SMOKE else (450, 451, 452, 453)
REC = 'runs/set-operators-scaling-v1/done/copies8-bank-std-d384-T16000-seed{s}.json.gz'
D = 384
RELS, DOM, RNG_ = SS.RELS, SS.DOM, SS.RNG_
STRUCT = [r for r in RELS if r != 'likes']
STOP = len(RELS)
T = 150 if SMOKE else 3000
BATCH, LR, ENT, HOP_COST, BUDGET = 64, 1e-3, 0.01, 0.01, 24
TRAINED = ('told', 'answer', 'answer-nonovelty')
REFS = ('oracle-program', 'stop-rule')
TRAIN_STREAM, EVAL_STREAM = 2060, 2061
CAP_SECONDS = 3 * 3600


# ---------------------------------------------------------------- executor

class Executor:
    def __init__(self, seed):
        _, res, _ = DUR.load(ROOT / REC.format(s=seed))
        self.ck = res['checkpoint']
        self.fx = fx = SS.get_fixture('copies8')
        m = SS.Model('bank', D, seed, fx)
        m.load_state_dict(torch.load(ROOT / self.ck['file'], weights_only=True))
        m.eval()
        self.E, self.beta, self.M = m.E.detach(), m.beta.detach(), m.ops().detach()
        evw = SS.eval_sets(fx, 'windowed')
        keys = {(r, S.tobytes()) for r in RELS for st in SS.STRATA for S in evw[(r,)][st]}
        ND.NRM = (self.E ** 2).sum(1)
        cal = ND.calibrate(fx, m, seed, keys, 'bias')
        self.cal = {'tau_per_relation': cal['tau_per_relation'], 'queries': cal['queries']}
        self.tau = torch.tensor([cal['tau_per_relation'].get(r, 0.) for r in RELS])
        self.n = fx.n

    def hop(self, S, a):
        """S: (B, n) bool tensor, a: (B,) relation indices -> re-encoded next set."""
        v = torch.einsum('bd,bed->be', S.float() @ self.E, self.M[a])
        return (v @ self.E.T + self.beta) > self.tau[a][:, None]

    def code(self, S):
        return S.float() @ self.E


# ---------------------------------------------------------------- questions

def levels(fx):
    lev = np.full(fx.n, -1)
    for c in range(fx.s):
        for t in range(2):
            for l in range(fx.L + 1):
                for i in range(2 ** l):
                    lev[fx.person(c, t, l, i)] = l
    return lev


def truth(fx, mode, r, k, start):
    A = fx.A[r]
    S = np.zeros(fx.n, bool)
    S[start] = True
    if mode == 'repeat':
        for _ in range(k):
            S = SS.image(A, S[None])[0]
        return S, k
    acc = np.zeros(fx.n, bool)
    hops = 0
    while True:
        S = SS.image(A, S[None])[0]
        hops += 1
        new = S & ~acc
        acc |= S
        if not new.any():
            return acc, hops


def question_sets(fx):
    """Training and test question families: name -> list of (mode, r, k, start)."""
    lev = levels(fx)
    people = fx.members('people')
    by_level = {l: people[lev[people] == l] for l in range(fx.L + 1)}
    q = {'train': {}, 'test': {}}
    for r in STRUCT:
        q['train'][f'repeat/{r}/1'] = [('repeat', r, 1, s) for s in fx.members(DOM[r])]
        if RNG_[r] == DOM[r]:
            q['train'][f'repeat/{r}/2'] = [('repeat', r, 2, s) for s in fx.members(DOM[r])]
    q['train']['closure/child/levels0-2'] = [('closure', 'child', 0, s) for l in (0, 1, 2) for s in by_level[l]]
    q['train']['closure/parent/levels1-3'] = [('closure', 'parent', 0, s) for l in (1, 2, 3) for s in by_level[l]]
    q['test']['closure/child/level3'] = [('closure', 'child', 0, s) for s in by_level[3]]
    q['test']['closure/parent/level0'] = [('closure', 'parent', 0, s) for s in by_level[0]]
    for r in ('step', 'near', 'flip', 'owns', 'made-in'):
        q['test'][f'closure/{r}'] = [('closure', r, 0, s) for s in fx.members(DOM[r])]
    return q


def encode_q(items):
    mode = torch.tensor([0 if m == 'repeat' else 1 for m, _, _, _ in items])
    rel = torch.tensor([RELS.index(r) for _, r, _, _ in items])
    k = torch.tensor([k for _, _, k, _ in items])
    start = [s for _, _, _, s in items]
    return mode, rel, k, start


# ---------------------------------------------------------------- controller

class Controller(nn.Module):
    def __init__(self, d, novelty, seed):
        super().__init__()
        torch.manual_seed(seed + 11)
        self.novelty = novelty
        self.mode = nn.Embedding(2, 8)
        self.rel = nn.Embedding(len(RELS), 16)
        self.k = nn.Embedding(3, 8)
        self.act = nn.Embedding(len(RELS) + 2, 8)            # 9 actions plus 'none' at step 0
        self.ps = nn.Linear(d, 32)
        self.pn = nn.Linear(d, 32) if novelty else None
        self.cell = nn.GRUCell(32 + 32 + (32 if novelty else 0) + 8, 64)
        self.head = nn.Linear(64, len(RELS) + 1)

    def init(self, mode, rel, k):
        return torch.zeros(len(mode), 64), torch.cat([self.mode(mode), self.rel(rel), self.k(k)], 1)

    def step(self, h, q, code_s, code_n, prev):
        x = [q, torch.tanh(self.ps(code_s))]
        if self.novelty:
            x.append(torch.tanh(self.pn(code_n)))
        x.append(self.act(prev))
        h = self.cell(torch.cat(x, 1), h)
        return h, self.head(h)


def rollout(ex, ctl, items, policy, greedy=False, forced_actions=None):
    """Runs a batch of episodes. policy: 'net' (ctl), 'oracle' (true action sequence), 'rule' (built-in stop)."""
    fx = ex.fx
    B = len(items)
    mode, rel, k, start = encode_q(items)
    S = torch.zeros(B, ex.n, dtype=torch.bool)
    S[torch.arange(B), torch.tensor(start)] = True
    acc = torch.zeros_like(S)
    new = S.clone()
    done = torch.zeros(B, dtype=torch.bool)
    exhausted = torch.zeros(B, dtype=torch.bool)
    hops = torch.zeros(B, dtype=torch.long)
    wrong_rel = torch.zeros(B, dtype=torch.bool)
    logps, ents, ce = [], [], []
    prev = torch.full((B,), len(RELS) + 1)
    if policy == 'net':
        h, q = ctl.init(mode, rel, k)
    oracle_hops = torch.tensor([truth(fx, *it)[1] for it in items]) if policy == 'oracle' or forced_actions else None
    for t in range(BUDGET + 1):
        if done.all():
            break
        if policy == 'net':
            dn = done.clone()                                  # `done` is updated in place below
            h, logits = ctl.step(h, q, ex.code(S), ex.code(new), prev)
            dist = torch.distributions.Categorical(logits=logits)
            if forced_actions:
                a = torch.where(hops < oracle_hops, rel, torch.full_like(rel, STOP))
                ce.append(torch.where(dn, torch.zeros(B), F.cross_entropy(logits, a, reduction='none')))
            else:
                a = logits.argmax(1) if greedy else dist.sample()
                logps.append(torch.where(dn, torch.zeros(B), dist.log_prob(a)))
                ents.append(torch.where(dn, torch.zeros(B), dist.entropy()))
        elif policy == 'oracle':
            a = torch.where(hops < oracle_hops, rel, torch.full_like(rel, STOP))
        else:
            if t == 0:
                a = rel.clone()
            else:
                stop = torch.where(mode == 0, hops >= k, ~new.any(1))
                a = torch.where(stop, torch.full_like(rel, STOP), rel)
        a = torch.where(done, torch.full_like(a, STOP), a)
        if t == BUDGET:
            exhausted |= ~done & (a != STOP)
            done |= True
            break
        go = ~done & (a != STOP)
        done |= ~go
        if go.any():
            idx = go.nonzero().squeeze(1)
            Sn = ex.hop(S[idx], a[idx])
            new_i = Sn & ~acc[idx]
            acc[idx] |= Sn
            S[idx], new[idx] = Sn, new_i
            hops[idx] += 1
            wrong_rel[idx] |= a[idx] != rel[idx]
        prev = torch.where(go, a, torch.full_like(a, STOP))
    answer = torch.where((mode == 1)[:, None], acc, S)
    return {'answer': answer.numpy(), 'hops': hops.numpy(), 'exhausted': exhausted.numpy(),
            'wrong_rel': wrong_rel.numpy(), 'logps': logps, 'ents': ents, 'ce': ce}


def query_score(pred, y):
    tp = (pred & y).sum(1)
    den = pred.sum(1) + y.sum(1)
    return np.where(den == 0, 1.0, 2 * tp / np.maximum(den, 1))


# ---------------------------------------------------------------- training

def fit(ex, ctl, arm, seed, train_q):
    opt = torch.optim.Adam(ctl.parameters(), lr=LR)
    rng = np.random.default_rng([TRAIN_STREAM, seed])
    fams = sorted(train_q)
    base = {f: 0. for f in fams}
    truths = {}
    log = []
    episodes = 0
    for step in range(1, T + 1):
        fi = rng.integers(len(fams), size=BATCH)
        items = [train_q[fams[f]][int(rng.integers(len(train_q[fams[f]])))] for f in fi]
        if arm == 'told':
            out = rollout(ex, ctl, items, 'net', forced_actions=True)
            loss = torch.stack(out['ce']).sum(0).mean()
        else:
            out = rollout(ex, ctl, items, 'net')
            ys = []
            for it in items:
                key = (it[0], it[1], it[2], int(it[3]))
                if key not in truths:
                    truths[key] = truth(ex.fx, *it)[0]
                ys.append(truths[key])
            reward = query_score(out['answer'], np.stack(ys)) - HOP_COST * out['hops']
            b = np.array([base[fams[f]] for f in fi])
            adv = torch.tensor(reward - b, dtype=torch.float32)
            for f in set(fi.tolist()):
                base[fams[f]] = .9 * base[fams[f]] + .1 * float(reward[fi == f].mean())
            lp = torch.stack(out['logps']).sum(0)
            ent = torch.stack(out['ents']).sum(0)
            loss = -(adv * lp).mean() - ENT * ent.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        episodes += BATCH
        if step % max(1, T // 30) == 0:
            log.append([step, float(loss)] + ([float(reward.mean())] if arm != 'told' else []))
    return log, episodes


# ---------------------------------------------------------------- evaluation

def evaluate(ex, ctl, policy, qsets):
    out = {}
    for split, fams in qsets.items():
        for fam, items in fams.items():
            res = rollout(ex, ctl, items, policy, greedy=True)
            rule = res if policy == 'rule' else rollout(ex, None, items, 'rule')
            ys, need = zip(*[truth(ex.fx, *it) for it in items])
            y, need = np.stack(ys), np.array(need)
            pred, hops = res['answer'], res['hops']
            ne = y.any(1)
            tp = (pred & y).sum(1)
            f1 = 2 * tp / np.maximum(pred.sum(1) + y.sum(1), 1)
            out[f'{split}/{fam}'] = {
                'queries': len(items), 'required_hops_mean': float(need.mean()),
                'nonempty_f1': float(f1[ne].mean()) if ne.any() else None,
                'empty_rejection': float((pred.sum(1) == 0)[~ne].mean()) if (~ne).any() else None,
                'exact': float((pred == y).all(1).mean()),
                'correct_stop': float((hops == need).mean()), 'premature': float((hops < need).mean()),
                'extra': float(((hops > need) & ~res['exhausted']).mean()),
                'budget_exhausted': float(res['exhausted'].mean()), 'wrong_relation': float(res['wrong_rel'].mean()),
                'mean_hops': float(hops.mean()),
                'agrees_with_rule': float(((hops == rule['hops']) & ~res['wrong_rel'] & ~res['exhausted']).mean())}
    return out


def key_of(task):
    arm, seed = task
    return f'copies8-d{D}-{arm}-seed{seed}'


def job(task):
    torch.set_num_threads(1)
    arm, seed = task
    w, c = time.perf_counter(), time.process_time()
    ph = {}
    t0 = time.perf_counter()
    ex = Executor(seed)
    qsets = question_sets(ex.fx)
    ph['load_calibrate'] = time.perf_counter() - t0
    res = {'arm': arm, 'seed': seed, 'executor_checkpoint': ex.ck, 'calibration': ex.cal}
    rt = {}
    if arm == 'refs':
        res['refs'] = {}
        for p in REFS:
            t1 = time.perf_counter()
            res['refs'][p] = evaluate(ex, None, 'oracle' if p == 'oracle-program' else 'rule', qsets)
            ph[f'evaluation_{p}'] = time.perf_counter() - t1
    else:
        ctl = Controller(D, arm != 'answer-nonovelty', seed)
        params = sum(p.numel() for p in ctl.parameters())
        t1 = time.perf_counter()
        log, episodes = fit(ex, ctl, arm, seed, qsets['train'])
        ph['training'] = time.perf_counter() - t1
        t1 = time.perf_counter()
        with torch.no_grad():
            res['eval'] = evaluate(ex, ctl, 'net', qsets)
        ph['evaluation'] = time.perf_counter() - t1
        RUNS.mkdir(parents=True, exist_ok=True)
        ck = RUNS / f'{key_of(task)}.pt'
        torch.save(ctl.state_dict(), ck)
        res.update(log=log, checkpoint={'file': str(ck.relative_to(ROOT)), 'sha256': nc.sha256(ck)})
        rt.update(trainable_parameters=params, parameter_bytes=4 * params, adam_moment_bytes=8 * params,
                  optimizer_steps=T, batch=BATCH, training_episodes=episodes, ms_per_update=1000 * ph['training'] / T)
    rt.update(phases_wall_seconds=ph, wall_seconds=time.perf_counter() - w, cpu_seconds=time.process_time() - c,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f'Finished {key_of(task)} ({rt["wall_seconds"]:.0f}s)', flush=True)
    return key_of(task), res, rt


DEADLINE = time.time() + CAP_SECONDS


class Wrap:
    def __call__(self, task):
        path = RUNS / 'done' / f'{key_of(task)}.json.gz'
        if path.exists():
            try:
                return DUR.load(path)
            except (OSError, ValueError, json.JSONDecodeError, EOFError):
                pass
        if time.time() > DEADLINE:
            return key_of(task), None, {'skipped': 'cap'}
        k, res, rt = job(task)
        if res.get('checkpoint'):
            DUR.fsync_path(ROOT / res['checkpoint']['file'])
        o = DUR.roundtrip((k, res, rt))
        DUR.atomic_write(path, gzip.compress(json.dumps(o, sort_keys=True).encode()))
        return o[0], o[1], o[2]


# ---------------------------------------------------------------- summary

LONG = ('test/closure/child/level3', 'test/closure/parent/level0')
HELD = ('test/closure/step', 'test/closure/near', 'test/closure/flip', 'test/closure/owns', 'test/closure/made-in')


def get(results, arm, seed):
    if arm in REFS:
        r = results.get(key_of(('refs', seed)))
        return r and r['refs'][arm]
    r = results.get(key_of((arm, seed)))
    return r and r['eval']


def summarize(results):
    out = {'arms': {}, 'verdicts': {}}
    for arm in TRAINED + REFS:
        ev = [get(results, arm, s) for s in SEEDS]
        if not all(ev):
            continue
        out['arms'][arm] = {fam: {m: (float(np.mean([e[fam][m] for e in ev])) if ev[0][fam][m] is not None else None)
                                  for m in ev[0][fam]} for fam in ev[0]}
        out['arms'][arm]['per_seed'] = {fam: [e[fam]['agrees_with_rule'] for e in ev] for fam in LONG + HELD}
    for arm in TRAINED:
        ev = [get(results, arm, s) for s in SEEDS]
        orc = [get(results, 'oracle-program', s) for s in SEEDS]
        if not all(ev) or not all(orc):
            continue
        train_fams = [f for f in ev[0] if f.startswith('train/')]
        comp = [np.mean([e[f]['exact'] for f in train_fams]) - np.mean([o[f]['exact'] for f in train_fams])
                for e, o in zip(ev, orc)]
        long_stop = [np.mean([e[f]['agrees_with_rule'] for f in LONG]) for e in ev]
        held_stop = [np.mean([e[f]['agrees_with_rule'] for f in HELD]) for e in ev]
        out['verdicts'][arm] = {
            'in_distribution_exact_minus_oracle': comp,
            'competent': bool(sum(x >= -.05 for x in comp) >= 3),
            'long_agrees_with_rule': long_stop, 'extends_depth': bool(sum(x >= .8 for x in long_stop) >= 3),
            'heldout_agrees_with_rule': held_stop, 'transfers': bool(sum(x >= .8 for x in held_stop) >= 3)}
    return out


def main():
    w, c = time.perf_counter(), time.process_time()
    tasks = [('refs', s) for s in SEEDS] + [(arm, s) for s in SEEDS for arm in TRAINED]
    workers = int(os.environ.get('EV_WORKERS', '4'))
    with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=2) as pool:
        out = pool.map(Wrap(), tasks, chunksize=1)
    results = {k: r for k, r, _ in out if r is not None}
    runtimes = {k: rt for k, _, rt in out}
    summary = summarize(results)
    with gzip.open(str(REPORT) + '.json.gz', 'wt') as f:
        json.dump({'results': results}, f, sort_keys=True)
    (ROOT / 'reports' / f'{NAME}-summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    runtime = {
        'command': ('EV_SMOKE=1 ' if SMOKE else '') + '.venv/bin/python -m experiments.set_controller',
        'contract_sha256': nc.sha256(CONTRACT) if CONTRACT.exists() else None,
        'script_sha256': nc.sha256(__file__),
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'wall_seconds': time.perf_counter() - w, 'parent_cpu_seconds': time.process_time() - c,
        'worker_cpu_seconds_sum': sum(rt.get('cpu_seconds', 0) for rt in runtimes.values()),
        'workers': workers, 'torch_threads': 1, 'dtype': 'float32', 'python': sys.version, 'torch': torch.__version__,
        'numpy': np.__version__, 'platform': platform.platform(), 'tasks': runtimes,
        'parent_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'children_peak_rss_kib_max': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}
    (ROOT / 'reports' / f'{NAME}-runtime.json').write_text(json.dumps(runtime, indent=2, sort_keys=True, default=float) + '\n')
    for arm, a in summary['arms'].items():
        print(arm, {f.split('/', 1)[1]: (round(a[f]['exact'], 2), round(a[f]['correct_stop'], 2)) for f in a if f != 'per_seed'})
    print(json.dumps(summary['verdicts'], indent=1))
    print('Wall seconds:', runtime['wall_seconds'])


if __name__ == '__main__':
    main()
