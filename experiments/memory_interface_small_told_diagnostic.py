"""Diagnostic, not a frozen contract: plan in docs/memory-interface-small-told-diagnostic.md. Why the v4 heads
memorise 51 told rows per relation at n = 1,024. Post hoc reads on v4's saved fits
(experiments/memory_interface_v4_small_told_posthoc.py) found the codes learned from 51 rows are not linear in the
entity features, while a ridge map on the raw features answers every untold row from the same 51 rows.

Heads only, probe seed 520, n = 1,024, the told-fraction f = 0.05 masks, v4 heads settings (AdamW lr 3e-3, decay 0.1
on B and relation codes, gain fixed at 1, 48,000 updates, cosine) except the arm's change:
  base        v4 heads exactly
  enc-wd      decay 0.1 on the encoder weights too
  lin         linear encoder (P -> d, bias), unit-normalised
  recon       base + a linear decoder d -> P trained to reconstruct each entity's features from its code
              (MSE, weight 1, all n entities every update: the sense reconstructs its own input)
  rand-lin    fixed random linear encoder, not trained (reference only: fixed codes)
  good-codes  codes frozen from the stabilisation probe's selected heads (fitted on 737 told rows of this seed;
              reference only: a cross-read)
Reads 12 times during training: told / untold map exact, untold set F1, feature decodability of the codes and the
ridge linear-map reader on the codes (post hoc script's reads).

Usage: NFI_DEVICE=cuda /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_small_told_diagnostic <arm>
       ... summary
Writes reports/memory-interface-small-told-diagnostic-<arm>.json (skipped if present) and ...-summary.json
"""
import json
import resource
import sys
import time

import torch
import torch.nn.functional as F

from experiments import durable as DUR
from experiments import memory_interface_v4 as V4
from experiments import memory_interface_v4_small_told_posthoc as PH

MI, TF, N = V4.MI, V4.TF, V4.N
SEED, FRAC, N_EVAL, LAM = 520, 0.05, 12, 0.1
import os
WAVE = os.environ.get('EV_WAVE', '')                              # '3': wave 3 (reads below, states saved)
NAME = 'memory-interface-small-told-diagnostic' + ('-w' + WAVE if WAVE else '') + ('-smoke' if MI.SMOKE else '')
W4 = {  # wave 4: name -> base arm (wave 1-3 naming), code dimension D, forms H, decay on the gated readout, decay
        # on the gate biases hb, mix = gated readout plus one pure bilinear form per relation (M, decay 0.1)
    'lin-hbwd':    dict(arm='lin', D=64, H=64, wd=0.1, hb=True, mix=False),
    'lin-wd0.5':   dict(arm='lin', D=64, H=64, wd=0.5, hb=True, mix=False),
    'lin-h16':     dict(arm='lin', D=64, H=16, wd=0.1, hb=False, mix=False),
    'mix-lin':     dict(arm='lin', D=64, H=64, wd=0.5, hb=True, mix=True),
    'bil-recon16': dict(arm='bil-recon', D=16, H=64, wd=0.1, hb=False, mix=False),
    'mix-recon16': dict(arm='recon', D=16, H=64, wd=0.5, hb=True, mix=True),
}
W5 = {  # wave 5: K-branch disjunctive bilinear readout on the trained linear encoder. Branch k of relation r scores
        # E_j^T M_rk E_i + b_rk with M_rk = sum_h (cf_rkh B_h + cb_rkh B_h^T) over the shared forms B; the branches
        # combine by tau * logsumexp(s_k / tau). Decay 0.1 on B and the branch codes, none on the branch biases.
    'kb2-lin':      dict(arm='lin', D=64, H=64, wd=0.1, hb=False, mix=False, K=2, tau=1.0),
    'kb4-lin':      dict(arm='lin', D=64, H=64, wd=0.1, hb=False, mix=False, K=4, tau=1.0),
    'kb2-lin-t0.25': dict(arm='lin', D=64, H=64, wd=0.1, hb=False, mix=False, K=2, tau=0.25),
}
ARMS = (('rand-lin', 'good-codes', 'bil-rand-lin', 'bil-good-codes', 'bil-lin', 'bil-base') if WAVE == '3'
        else tuple(W5) if WAVE == '5' else tuple(W4) if WAVE == '4' else ('base', 'enc-wd', 'lin', 'recon', 'rand-lin', 'good-codes'))
GOOD = MI.ROOT / 'runs/memory-interface-v3-stabilisation-probe/E-h-wdBC-lr3e-3-g1.pt'


class Arm(MI.Heads):
    """v4 heads (v3 unit-norm sense heads, gain fixed) with the arm's encoder."""

    def __init__(self, arm, n_rel, seed, mix=False, K=0, tau=1.0):
        super().__init__(N, n_rel, seed)
        self.mix, self.K, self.tau = mix, K, tau
        if K:
            gk = torch.Generator().manual_seed(seed + 97)
            H2 = 2 * self.B.shape[0]
            self.kcode = torch.nn.Parameter(torch.randn(n_rel, K, H2, generator=gk) / H2 ** .5)
            self.kbias = torch.nn.Parameter(torch.zeros(n_rel, K))
            self.code.requires_grad_(False); self.hb.requires_grad_(False)
        if mix:
            gm = torch.Generator().manual_seed(seed + 91)
            self.M = torch.nn.Parameter(torch.randn(n_rel, MI.D, MI.D, generator=gm) / MI.D)
        self.bil = arm.startswith('bil-')                        # wave 3: pure bilinear readout (no gates)
        arm = arm[4:] if self.bil else arm
        if self.bil:
            self.hb.requires_grad_(False)
        self.arm = arm
        self.gain.requires_grad_(False)
        P = self.z.shape[1]
        g = torch.Generator().manual_seed(seed + 61)
        if arm in ('lin', 'rand-lin'):
            self.l1 = torch.nn.Parameter(torch.randn(P, MI.D, generator=g) / P ** .5)
            self.lb = torch.nn.Parameter(torch.zeros(MI.D))
            if arm == 'rand-lin':
                self.lb.data.zero_()
                self.l1.requires_grad_(False); self.lb.requires_grad_(False)
        if arm == 'recon':
            self.dec = torch.nn.Parameter(torch.randn(MI.D, P, generator=g) / MI.D ** .5)
            self.decb = torch.nn.Parameter(torch.zeros(P))
        if arm == 'good-codes':
            self.register_buffer('fixed', torch.load(GOOD))
        if arm in ('lin', 'rand-lin', 'good-codes'):
            for k in ('e1', 'e2', 'eb1', 'eb2'):
                getattr(self, k).requires_grad_(False)

    @property
    def E(self):
        if self.arm in ('lin', 'rand-lin'):
            return F.normalize(self.z @ self.l1 + self.lb, dim=1)
        if self.arm == 'good-codes':
            return self.fixed
        return super().E

    def logits(self, rel, src, cand=None):
        if self.K:
            assert cand is None
            E, H = self.E, self.B.shape[0]
            r = torch.as_tensor([rel] if isinstance(rel, int) else rel, device=E.device)
            c = self.kcode[r]                                                       # (R, K, 2H)
            M = (torch.einsum('rkh,hde->rkde', c[..., :H], self.B)
                 + torch.einsum('rkh,hed->rkde', c[..., H:], self.B))              # score E_c^T M E_s
            s = torch.einsum('rksd,cd->rksc', torch.einsum('rkde,se->rksd', M, E[src]), E)
            s = s + self.kbias[r][:, :, None, None]
            out = self.tau * torch.logsumexp(s / self.tau, dim=1)
            return out[0] if isinstance(rel, int) else out
        if self.mix:
            E = self.E
            M = self.M[rel] if not isinstance(rel, int) else self.M[rel][None]
            lin = torch.einsum('sd,rde,ce->rsc', E[src], M, E)
            g = super().logits(rel, src, cand)
            return g + (lin[0] if isinstance(rel, int) else lin)
        if not self.bil:
            return super().logits(rel, src, cand)
        assert cand is None
        E = self.E
        Es, H = E[src], self.B.shape[0]
        Gf = torch.einsum('shd,cd->hsc', torch.einsum('hde,se->shd', self.B, Es), E)
        Gb = torch.einsum('shd,cd->hsc', torch.einsum('hed,se->shd', self.B, Es), E)
        c = self.code[rel] if not isinstance(rel, int) else self.code[rel][None]
        out = (torch.einsum('rh,hsc->rsc', c[:, :H], Gf) + torch.einsum('rh,hsc->rsc', c[:, H:2 * H], Gb)
               + c[:, -1, None, None])
        return out[0] if isinstance(rel, int) else out


def reads(model, R, train, ev, kinds):
    maps = [i for i, k in enumerate(kinds) if k == 'map']
    out = {}
    with torch.no_grad():
        E = model.E
        for kind in ('map', 'set'):
            st = {'told': [0] * 5, 'untold': [0] * 5}
            for r in [i for i, k in enumerate(kinds) if k == kind]:
                for name, sel in (('told', train[r]), ('untold', ~ev[r])):
                    src = torch.nonzero(sel)[:, 0]
                    pr = torch.cat([model.logits(r, src[lo:lo + 256]) for lo in range(0, len(src), 256)]) > 0
                    y = R[r, src]
                    a = st[name]
                    a[0] += len(src); a[1] += int(pr.eq(y).all(1).sum()); a[2] += int((pr & y).sum())
                    a[3] += int((pr & ~y).sum()); a[4] += int((~pr & y).sum())
            for name, (rows, ex, tp, fp, fn) in st.items():
                out[f'{kind}_exact_{name}'] = ex / max(rows, 1)
                out[f'{kind}_f1_{name}'] = 2 * tp / max(2 * tp + fp + fn, 1)
        z = model.z
        g = torch.Generator().manual_seed(SEED + 77)
        perm = torch.randperm(N, generator=g).to(MI.DEV)
        a, b = perm[:N // 2], perm[N // 2:]
        one = lambda i: torch.cat([E[i], torch.ones(len(i), 1, device=MI.DEV)], 1)
        out['feature_decode'] = float(((one(b) @ PH.ridge_map(one(a), z[a], LAM)).sign() == z[b]).float().mean())
        out['linear_reader_codes'] = PH.linear_reader(E, R, train, ev, maps, LAM)
        ranks, top1, size, fn, fp = [], [], [], [], []
        for r in maps:
            un = torch.nonzero(~ev[r])[:, 0]
            lg = model.logits(r, un)
            y = R[r, un]
            ranks.append((lg > lg.gather(1, y.float().argmax(1)[:, None])).sum(1).float())
            top1.append(y.gather(1, lg.argmax(1, keepdim=True))[:, 0].float())
            size.append((lg > 0).sum(1).float()); fn.append((~(lg > 0) & y).sum(1).float())
            fp.append(((lg > 0) & ~y).sum(1).float())
        out['heads_rank_median'] = float(torch.cat(ranks).median())
        out['map_top1_untold'] = float(torch.cat(top1).mean())
        out['map_set_size_untold'] = float(torch.cat(size).mean())
        out['map_fn_per_row_untold'] = float(torch.cat(fn).mean())
        out['map_fp_per_row_untold'] = float(torch.cat(fp).mean())
    return out


def run(arm):
    path = MI.ROOT / 'reports' / f'{NAME}-{arm}.json'
    if path.exists():
        print(arm, 'done already', flush=True)
        return
    if WAVE in ('4', '5'):
        MI.D, MI.H = (W5 if WAVE == '5' else W4)[arm]['D'], (W5 if WAVE == '5' else W4)[arm]['H']
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, _, _, _ = MI.world(SEED, N)
    train, ev = TF.masks(SEED, N, FRAC, R.shape[0])
    R, train, ev = R.to(MI.DEV), train.to(MI.DEV), ev.to(MI.DEV)
    cfg = W5[arm] if WAVE == '5' else W4[arm] if WAVE == '4' else dict(arm=arm, wd=V4.WD, hb=False, mix=False)
    model = Arm(cfg['arm'], R.shape[0], SEED + 1000, mix=cfg['mix'], K=cfg.get('K', 0),
                tau=cfg.get('tau', 1.0)).to(MI.DEV)
    named = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    dec_keys = ('B', 'code', 'kcode') + (('e1', 'e2') if arm == 'enc-wd' else ()) + (('hb',) if cfg['hb'] else ())
    opt = torch.optim.AdamW([{'params': [p for k, p in named if k in dec_keys], 'weight_decay': cfg['wd']},
                             {'params': [p for k, p in named if k == 'M'], 'weight_decay': V4.WD},
                             {'params': [p for k, p in named if k not in dec_keys + ('M',)], 'weight_decay': 0.0}],
                            lr=V4.LR)
    T = MI.updates(MI.T_HEADS, N)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    g = torch.Generator().manual_seed(SEED + 1000 + 7)
    allr = torch.arange(R.shape[0], device=MI.DEV)
    curve = []
    for t in range(T):
        src = torch.randperm(N, generator=g)[:MI.BATCH].to(MI.DEV)
        opt.zero_grad()
        loss = MI.balanced(model.logits(allr, src), R[:, src], train[:, src]).mean()
        if model.arm == 'recon':
            rec = F.mse_loss(model.E @ model.dec + model.decb, model.z)
            loss = loss + rec
        loss.backward()
        opt.step()
        sched.step()
        if (t + 1) % (T // N_EVAL) == 0:
            pnorm = float(sum(p.detach().pow(2).sum() for k, p in named) ** .5)
            curve.append({'update': t + 1, 'loss': float(loss), 'param_norm': pnorm,
                          **({'recon_mse': float(rec)} if model.arm == 'recon' else {}),
                          **reads(model, R, train, ev, kinds)})
            print(arm, t + 1, {k: round(v, 4) for k, v in curve[-1].items() if k != 'update'}, flush=True)
    ck = MI.ROOT / 'runs' / NAME / 'states' / f'{arm}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ck)
    out = {'config': {k: v for k, v in cfg.items()}, 'D': MI.D, 'H': MI.H, 'checkpoint': str(ck.relative_to(MI.ROOT)), 'arm': arm, 'seed': SEED, 'n': N, 'told_rows_per_relation': int(round(FRAC * N)), 'updates': T,
           'end': curve[-1], 'curve': curve}
    rt = {'scope': 'nondeterministic timing', 'arm': arm, **{'wall_seconds': time.perf_counter() - t0,
                       'cpu_seconds': time.process_time() - c0, 'device': str(MI.DEV),
                       'gpu_peak_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None,
                       'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       'revision': MI.X.git('rev-parse', 'HEAD'),
                       'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
                       'runner_sha256': MI.nc.sha256(__file__), 'torch': torch.__version__}}
    DUR.atomic_write(str(path).replace('.json', '-runtime.json'), json.dumps(DUR.roundtrip(rt), sort_keys=True,
                                                                             indent=1).encode())
    DUR.atomic_write(str(path), json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())


def summary():
    res = {a: json.load(open(MI.ROOT / 'reports' / f'{NAME}-{a}.json')) for a in ARMS}
    rows = {}
    for a, r in res.items():
        e = r['end']
        best = max(r['curve'], key=lambda c: c['map_exact_untold'])
        label = ('learns' if e['map_exact_untold'] >= 0.5 else
                 'memorises' if e['map_exact_told'] >= 0.99 and e['map_exact_untold'] <= 0.10 else 'partial')
        rows[a] = {'reading': label, **{k: e[k] for k in ('map_exact_told', 'map_exact_untold', 'set_f1_untold',
                                                          'feature_decode', 'linear_reader_codes',
                                                          'heads_rank_median')},
                   'best_untold': best['map_exact_untold'], 'best_update': best['update'],
                   }
    out = {'arms': rows}
    DUR.atomic_write(str(MI.ROOT / 'reports' / f'{NAME}-summary.json'),
                     json.dumps(DUR.roundtrip(out), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(out), indent=1))


if __name__ == '__main__':
    summary() if sys.argv[1] == 'summary' else run(sys.argv[1])
