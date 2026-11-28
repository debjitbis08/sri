"""Zero-training 51-row error decomposition and threshold-calibration check on the 5 frozen f=0.05 checkpoints
(seeds 551-555) from memory-interface-v6-interface-contract.

Tests the cheaper baseline before freezing Option A (peer disagreement pilot):
  - Exact / F1 / FP-per-row / FN-per-row decomposition of heads_mix, heads_lin, poe_views, plain_veto,
    plain_fallback, noisy_veto, noisy_fallback, lin_veto_only.
  - Scalar threshold calibration (l > tau) on heads_mix, heads_lin, and poe_views:
      * per-seed oracle tau (strict upper bound on what any single-head threshold shift can achieve);
      * leave-one-seed-out (LOSO) out-of-sample tau (honest calibrated threshold).
  - Top-1 accuracy on perm/map (separating ranking errors from threshold errors).

Usage: .venv/bin/python -m experiments.memory_interface_v6_51row_decomp
"""
import gzip
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments import memory_interface_v6_checkpoint_diagnostics as CD
from experiments import memory_interface_v6_snap_pilot as SP

MI, DUR = SP.MI, SP.DUR
NAME = 'memory-interface-v6-51row-decomp'
REPORT = MI.ROOT / 'reports' / NAME
IC_REPORT = MI.ROOT / 'reports' / 'memory-interface-v6-interface-contract.json.gz'
SEEDS = (551, 552, 553, 554, 555)
TAUS = [round(-2.0 + 0.25 * k, 2) for k in range(33)]  # -2.00 to +6.00 in 0.25 steps
FAMS = [('perm/map', [0, 1, 2, 3]), ('perm/set', [12, 17]), ('cond/map', [8, 9, 10, 11])]


def eval_pred(pred, y):
    n_rows = int(y.shape[0])
    ex = int(pred.eq(y).all(1).sum())
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    f1 = 1.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    return {'n_rows': n_rows, 'exact': ex / n_rows, 'f1': float(f1),
            'fp_per_row': fp / n_rows, 'fn_per_row': fn / n_rows}


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    ic = json.loads(gzip.open(IC_REPORT, 'rb').read())['results']
    per_seed = {}
    # Store sweep curves per seed, fam, model for oracle & LOSO calibration
    sweep_raw = {fam: {m: {} for m in ('heads_mix', 'heads_lin', 'poe_views')} for fam, _ in FAMS}
    base_methods = ('heads_mix', 'heads_lin', 'poe_views', 'plain_veto', 'plain_fallback',
                    'noisy_veto', 'noisy_fallback', 'lin_veto_plain', 'lin_veto_noisy', 'heads_with_plain_w')

    with torch.no_grad():
        for s in SEEDS:
            exp_sha = ic[f'f0.05-s{s}']['checkpoint']['sha256']
            st = CD.load_checkpoint('0.05', s, exp_sha)
            R, ev, w, cviews, Es = st['R'].cpu().bool(), st['ev'].cpu().bool(), st['w'].cpu(), st['cviews'], st['Es']
            hmix = SP.LogMixture(cviews, st['w'])
            h_pw = SP.LogMixture(cviews, st['snaps']['plain-co'][1])
            sm_p = SP.LogMixture([SP.SnapRead(m, E) for m, E in zip(st['snaps']['plain-co'][0], Es)], st['snaps']['plain-co'][1])
            sm_n = SP.LogMixture([SP.SnapRead(m, E) for m, E in zip(st['snaps']['noisy-co'][0], Es)], st['snaps']['noisy-co'][1])
            sl_p = SP.SnapRead(st['snaps']['plain-co'][0][0], Es[0])
            sl_n = SP.SnapRead(st['snaps']['noisy-co'][0][0], Es[0])

            s_out = {'sha256': st['sha256'], 'families': {}}
            for fam, rels in FAMS:
                ys, l_mixs, l_lins, l_poes, l_hpws, l_sps, l_sns, l_slps, l_slns = [], [], [], [], [], [], [], [], []
                for r in rels:
                    src = torch.nonzero(~ev[r]).flatten().to(MI.DEV)
                    ys.append(R[r][~ev[r]])
                    ll = cviews[0].logits(r, src).cpu().double()
                    ln = cviews[1].logits(r, src).cpu().double()
                    l_lins.append(ll)
                    l_mixs.append(hmix.logits(r, src).cpu())
                    l_poes.append(w[r, 0].double() * ll + w[r, 1].double() * ln)
                    l_hpws.append(h_pw.logits(r, src).cpu())
                    l_sps.append(sm_p.logits(r, src).cpu())
                    l_sns.append(sm_n.logits(r, src).cpu())
                    l_slps.append(sl_p.logits(r, src).cpu().double())
                    l_slns.append(sl_n.logits(r, src).cpu().double())
                y = torch.cat(ys, 0)
                lm, ll, lp, lhpw = torch.cat(l_mixs, 0), torch.cat(l_lins, 0), torch.cat(l_poes, 0), torch.cat(l_hpws, 0)
                lsp, lsn, lslp, lsln = torch.cat(l_sps, 0), torch.cat(l_sns, 0), torch.cat(l_slps, 0), torch.cat(l_slns, 0)

                def fb(hd_lg, sn_lg):
                    hd, sn = hd_lg > 0, sn_lg > 0
                    veto = hd & sn
                    t8 = torch.zeros_like(sn)
                    t8.scatter_(1, sn_lg.topk(8, dim=1).indices, True)
                    return torch.where(veto.any(1, keepdim=True), veto, t8 & hd)

                preds = {
                    'heads_mix': lm > 0, 'heads_lin': ll > 0, 'poe_views': lp > 0,
                    'plain_veto': (lm > 0) & (lsp > 0), 'plain_fallback': fb(lm, lsp),
                    'noisy_veto': (lm > 0) & (lsn > 0), 'noisy_fallback': fb(lm, lsn),
                    'lin_veto_plain': (ll > 0) & (lslp > 0), 'lin_veto_noisy': (ll > 0) & (lsln > 0),
                    'heads_with_plain_w': lhpw > 0,
                }
                f_res = {m: eval_pred(p, y) for m, p in preds.items()}
                if fam.endswith('/map'):
                    f_res['top1'] = {
                        'heads_mix': float(y.gather(1, lm.argmax(1, keepdim=True)).float().mean()),
                        'heads_lin': float(y.gather(1, ll.argmax(1, keepdim=True)).float().mean()),
                        'poe_views': float(y.gather(1, lp.argmax(1, keepdim=True)).float().mean()),
                    }
                # Threshold sweep
                for mname, lgt in [('heads_mix', lm), ('heads_lin', ll), ('poe_views', lp)]:
                    curve = {str(tau): eval_pred(lgt > tau, y) for tau in TAUS}
                    sweep_raw[fam][mname][s] = curve
                s_out['families'][fam] = f_res
            per_seed[str(s)] = s_out

    # Aggregate 5-seed summary + Oracle & Leave-One-Seed-Out (LOSO) threshold calibration
    summary = {}
    for fam, _ in FAMS:
        f_sum = {'methods': {}, 'threshold_calibration': {}}
        for m in base_methods:
            vals = [per_seed[str(s)]['families'][fam][m] for s in SEEDS]
            f_sum['methods'][m] = {k: float(np.mean([v[k] for v in vals])) for k in ('exact', 'f1', 'fp_per_row', 'fn_per_row')}
        if fam.endswith('/map'):
            f_sum['top1'] = {k: float(np.mean([per_seed[str(s)]['families'][fam]['top1'][k] for s in SEEDS]))
                             for k in ('heads_mix', 'heads_lin', 'poe_views')}
        for mname in ('heads_mix', 'heads_lin', 'poe_views'):
            # Per-seed oracle tau (strict upper bound)
            oracle_ex, oracle_fp, oracle_fn, oracle_taus = [], [], [], []
            for s in SEEDS:
                best_t = max(TAUS, key=lambda t: sweep_raw[fam][mname][s][str(t)]['exact'])
                c = sweep_raw[fam][mname][s][str(best_t)]
                oracle_taus.append(best_t); oracle_ex.append(c['exact']); oracle_fp.append(c['fp_per_row']); oracle_fn.append(c['fn_per_row'])
            # Shared-tau oracle (one tau across all 5 seeds)
            best_shared = max(TAUS, key=lambda t: float(np.mean([sweep_raw[fam][mname][s][str(t)]['exact'] for s in SEEDS])))
            sh_vals = [sweep_raw[fam][mname][s][str(best_shared)] for s in SEEDS]
            # Leave-one-seed-out (LOSO) out-of-sample calibrated tau
            loso_ex, loso_fp, loso_fn, loso_taus = [], [], [], []
            for s_held in SEEDS:
                tr_seeds = [s for s in SEEDS if s != s_held]
                t_cal = max(TAUS, key=lambda t: float(np.mean([sweep_raw[fam][mname][s][str(t)]['exact'] for s in tr_seeds])))
                c = sweep_raw[fam][mname][s_held][str(t_cal)]
                loso_taus.append(t_cal); loso_ex.append(c['exact']); loso_fp.append(c['fp_per_row']); loso_fn.append(c['fn_per_row'])
            f_sum['threshold_calibration'][mname] = {
                'per_seed_oracle': {'taus': oracle_taus, 'exact': float(np.mean(oracle_ex)),
                                    'fp_per_row': float(np.mean(oracle_fp)), 'fn_per_row': float(np.mean(oracle_fn))},
                'shared_oracle': {'tau': best_shared, 'exact': float(np.mean([v['exact'] for v in sh_vals])),
                                  'fp_per_row': float(np.mean([v['fp_per_row'] for v in sh_vals])),
                                  'fn_per_row': float(np.mean([v['fn_per_row'] for v in sh_vals]))},
                'loso_calibrated': {'taus': loso_taus, 'exact': float(np.mean(loso_ex)),
                                    'fp_per_row': float(np.mean(loso_fp)), 'fn_per_row': float(np.mean(loso_fn))},
            }
        summary[fam] = f_sum

    payload = json.dumps({'status': NAME, 'seeds': list(SEEDS), 'taus': TAUS,
                          'per_seed': DUR.roundtrip(per_seed), 'summary': DUR.roundtrip(summary)},
                         sort_keys=True, indent=1).encode()
    DUR.atomic_write(f'{REPORT}.json', payload)
    rt = {
        'scope': 'nondeterministic timing',
        'command': ' '.join(sys.argv),
        'revision': MI.X.git('rev-parse', 'HEAD'),
        'dirty_including_untracked': bool(MI.X.git('status', '--porcelain')),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scientific_sha256': hashlib.sha256(payload).hexdigest(),
        'device': str(MI.DEV), 'python': sys.version.split()[0], 'torch': torch.__version__,
        'platform': platform.platform(), 'torch_num_threads': torch.get_num_threads(),
        'wall_seconds': time.perf_counter() - t0, 'process_cpu_seconds': time.process_time() - c0,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())

    for fam, _ in FAMS:
        print(f'\n=== {fam} (5-seed mean at f=0.05) ===')
        for m, v in summary[fam]['methods'].items():
            print(f"  {m:20s}: exact={v['exact']:.4f} f1={v['f1']:.4f} fp={v['fp_per_row']:.3f} fn={v['fn_per_row']:.3f}")
        if 'top1' in summary[fam]:
            print('  top1:', {k: round(v, 4) for k, v in summary[fam]['top1'].items()})
        print('  Threshold calibration (l > tau):')
        for mname, tc in summary[fam]['threshold_calibration'].items():
            lo = tc['loso_calibrated']; oc = tc['per_seed_oracle']; sh = tc['shared_oracle']
            print(f"    {mname:10s} LOSO(taus={lo['taus']}): exact={lo['exact']:.4f} fp={lo['fp_per_row']:.3f} fn={lo['fn_per_row']:.3f} | "
                  f"shared_oracle(tau={sh['tau']}): exact={sh['exact']:.4f} | per_seed_oracle: exact={oc['exact']:.4f}")
    print(f'\nDone in {rt["wall_seconds"]:.2f}s wall, {rt["process_cpu_seconds"]:.2f}s cpu')


if __name__ == '__main__':
    main()
