"""Post hoc reads on memory interface v4's saved fits (docs/memory-interface-v4.md), no training: where does the
51-told-row memorisation sit, in the codes or in the readers? Map relations only, untold rows (v3's evaluation set).

Reads per fit (f = 0.8 / 0.2 / 0.05, seeds 537-539):
- answer rank: rank of the true target among all n entities under the heads' logit and the snap's read score
  (near misses versus no rule);
- code geometry: participation ratio of the code covariance; linear decodability of the P features from the codes
  (ridge, fitted on half the entities, signs read on the other half);
- linear-map reader on the codes: per map relation, ridge regression E[i] -> E[T(i)] on the told rows, answer = the
  nearest code by cosine, exact on untold rows. Same reader on the raw features z (reference: a signed permutation
  is a linear map of z, so a handful of rows fix it).
- coverage: untold exact split by how often the source and the answer appear in any told row of any relation.

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v4_small_told_posthoc
"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import memory_interface_v4 as V4

MI, TF, N = V4.MI, V4.TF, V4.N
REPORT = MI.ROOT / 'reports/memory-interface-v4-small-told-posthoc.json'
RIDGE = (1e-3, 1e-2, 1e-1, 1.0)


def ridge_map(X, Y, lam):
    d = X.shape[1]
    return torch.linalg.solve(X.T @ X + lam * torch.eye(d, device=X.device, dtype=X.dtype), X.T @ Y)


def linear_reader(K, R, train, ev, maps, lam):
    """Exact rate on untold map rows of the ridge map K[i] -> K[T(i)] fitted on told rows; answer = nearest key."""
    Kn = F.normalize(K, dim=1)
    hit, tot = 0, 0
    for r in maps:
        tgt = R[r].float().argmax(1)
        tr = torch.nonzero(train[r])[:, 0]
        un = torch.nonzero(~ev[r])[:, 0]
        A = ridge_map(K[tr], K[tgt[tr]], lam)
        guess = (F.normalize(K[un] @ A, dim=1) @ Kn.T).argmax(1)
        hit += int((guess == tgt[un]).sum()); tot += len(un)
    return hit / tot


def read(tag, seed):
    f = float(tag)
    R, kinds, _, _, told_world = MI.world(seed, N)
    train, ev = TF.masks(seed, N, f, R.shape[0])
    R, train, ev = R.to(MI.DEV), train.to(MI.DEV), ev.to(MI.DEV)
    st = torch.load(V4.RUNS / 'states' / f'f{tag}-seed{seed}.pt')
    heads = MI.Heads(N, R.shape[0], seed + 1000).to(MI.DEV)
    heads.load_state_dict({k: v.to(MI.DEV) for k, v in st['heads'].items()})
    pred = MI.Predictor(R.shape[0], seed + 2000).to(MI.DEV)
    pred.load_state_dict({k: v.to(MI.DEV) for k, v in st['pred'].items()})
    maps = [i for i, k in enumerate(kinds) if k == 'map']
    z = heads.z.to(MI.DEV)
    out = {}
    with torch.no_grad():
        E = heads.E
        # answer ranks on untold map rows
        ranks = {'heads': [], 'snap': []}
        cover_src, cover_ans, ex_heads, ex_snap = [], [], [], []
        appear = torch.zeros(N, device=MI.DEV)
        for r in range(R.shape[0]):
            tr = torch.nonzero(train[r])[:, 0]
            appear.index_add_(0, tr, torch.ones(len(tr), device=MI.DEV))
            appear += (R[r][tr].float()).sum(0)
        for r in maps:
            un = torch.nonzero(~ev[r])[:, 0]
            tgt = R[r, un].float().argmax(1)
            lg = heads.logits(r, un)
            sc = MI.read_memory(pred(torch.full((len(un),), r, device=MI.DEV), E[un]), E)
            for who, s in (('heads', lg), ('snap', sc)):
                ranks[who].append((s > s.gather(1, tgt[:, None])).sum(1).float())
            ex_heads.append((lg > 0).eq(R[r, un]).all(1)); ex_snap.append((sc > 0).eq(R[r, un]).all(1))
            cover_src.append(appear[un]); cover_ans.append(appear[tgt])
        for who in ranks:
            rk = torch.cat(ranks[who])
            out[f'{who}_rank_median'] = float(rk.median())
            out[f'{who}_rank_mean'] = float(rk.mean())
            for k in (1, 10, 100):
                out[f'{who}_top{k}'] = float((rk < k).float().mean())
        cs, ca = torch.cat(cover_src), torch.cat(cover_ans)
        eh, es = torch.cat(ex_heads).float(), torch.cat(ex_snap).float()
        out['appearances_median_source'] = float(cs.median())
        q = float(torch.quantile(torch.minimum(cs, ca), 0.5))
        lo = torch.minimum(cs, ca) <= q
        out['coverage_split'] = {'threshold_min_appearances': q,
                                 'heads_exact_low': float(eh[lo].mean()), 'heads_exact_high': float(eh[~lo].mean()),
                                 'snap_exact_low': float(es[lo].mean()), 'snap_exact_high': float(es[~lo].mean()),
                                 'never_seen_source_or_answer': int(((cs == 0) | (ca == 0)).sum())}
        # code geometry
        C = E - E.mean(0)
        ev_ = torch.linalg.eigvalsh(C.T @ C / N).clamp(min=0)
        out['participation_ratio'] = float(ev_.sum() ** 2 / (ev_ ** 2).sum())
        g = torch.Generator().manual_seed(seed + 77)
        perm = torch.randperm(N, generator=g).to(MI.DEV)
        a, b = perm[:N // 2], perm[N // 2:]
        Xa = torch.cat([E[a], torch.ones(len(a), 1, device=MI.DEV)], 1)
        Xb = torch.cat([E[b], torch.ones(len(b), 1, device=MI.DEV)], 1)
        out['feature_decode_sign_acc'] = {str(l): float(((Xb @ ridge_map(Xa, z[a], l)).sign() == z[b]).float().mean())
                                          for l in RIDGE}
        out['linear_reader_codes'] = {str(l): linear_reader(E, R, train, ev, maps, l) for l in RIDGE}
        out['linear_reader_features'] = {str(l): linear_reader(z, R, train, ev, maps, l) for l in RIDGE}
        out['heads_map_exact_untold'] = float(eh.mean()); out['snap_map_exact_untold'] = float(es.mean())
    return out


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    res = {}
    for tag in V4.FRACS:
        for seed in V4.SEEDS:
            res[f'f{tag}-seed{seed}'] = read(tag, seed)
            print(tag, seed, {k: v for k, v in res[f'f{tag}-seed{seed}'].items() if not isinstance(v, dict)},
                  flush=True)
    rt = {'scope': 'nondeterministic timing', 'wall_seconds': time.perf_counter() - t0,
          'cpu_seconds': time.process_time() - c0, 'device': str(MI.DEV), 'revision': MI.X.git('rev-parse', 'HEAD')}
    DUR.atomic_write(str(REPORT), json.dumps(DUR.roundtrip({'results': res, 'runtime': rt}), sort_keys=True,
                                             indent=1).encode())


if __name__ == '__main__':
    main()
