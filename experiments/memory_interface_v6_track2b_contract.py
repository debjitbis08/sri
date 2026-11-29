"""Step 3 / Track 2b confirmation contract: sparse/on-demand event & pair nodes over frozen views3 codes (fresh seeds 556-560).

Contract: docs/memory-interface-v6-track2b-contract.md (frozen before running).

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track2b_contract
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_track2b_contract
"""
import gc
import gzip
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments import memory_interface_v6_disagreement_contract as DC
from experiments import memory_interface_v6_disagreement_pilot as DP
from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_contract as TC
from experiments import memory_interface_v6_track2b_pilot as T2B

SW, P2, MI = SP.SW, SP.P2, SP.MI
N = SP.N
SMOKE = MI.SMOKE
SEEDS = (556,) if SMOKE else tuple(int(s) for s in os.environ.get('EV_SEEDS', '556,557,558,559,560').split(','))
NAME = 'memory-interface-v6-track2b-contract' + ('-smoke' if SMOKE else '')
REPORT = MI.ROOT / 'reports' / NAME
CONTRACT_DOC = MI.ROOT / 'docs' / 'memory-interface-v6-track2b-contract.md'


def load_views3_f08_for_2b(seed, exp_sha):
    t0, c0 = time.perf_counter(), time.process_time()
    R, _, _, _, _ = MI.world(seed, N)
    nr = R.shape[0]
    ck_path = MI.ROOT / 'runs' / 'memory-interface-v6-disagreement-contract' / 'states' / f'f0.8-s{seed}.pt'
    actual_sha = TC.sha256_file(ck_path)
    assert actual_sha == exp_sha, f'SHA mismatch for {ck_path}'
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    z = P2.Routed(nr, seed + 1000, False).z

    vs0 = [DP.ScaledNoiseView(v, z, nr, seed + 1000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
    for m, sd in zip(vs0, ck['views0']):
        m.load_state_dict(sd); m.eval()
    lin1 = DP.ScaledNoiseView('lin', z, nr, seed + 6000)
    lin1.load_state_dict(ck['lin1']); lin1.eval()
    cv_fwd = DP.compile_peer_views([vs0[0], vs0[1], lin1])
    v3m = DC.views3_matrices(cv_fwd, ck['w_v3'].cpu())
    pred_t = v3m['l_lpm'] > 0
    miss = int((pred_t & ~v3m['b2_lpm']).sum().item())
    assert miss == 0, f'B2-inter miss s={seed}: {miss}'

    E, val, val_to_id = T2B.extract_views3_codes_and_bits(seed, ck['views0'], z)
    return {
        'E': E, 'val': val, 'val_to_id': val_to_id,
        'pred_v3': pred_t.numpy().astype(bool), 'Rn': R.cpu().bool().numpy(),
        'ck_meta': {'file': str(ck_path.relative_to(MI.ROOT)), 'sha256': actual_sha, 'bytes': ck_path.stat().st_size},
        'miss': miss, 'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0,
    }


def mean_of(vals):
    return float(np.mean(vals))


def aggregate_and_judge(per_seed):
    skeys = [f's{s}' for s in SEEDS]
    ops = ('T1_xor', 'T2_mod_add', 'T3_dihedral')

    def m(op, arm, field):
        return mean_of([per_seed[k][op][arm][field] for k in skeys])

    # Reading 1
    r1_bin_ok = all(m(op, 'binary_proj_baseline', 'unseen_fwd_f1') <= 0.01 for op in ops)
    r1_sp_ok = all(m(op, 'sparse_observed_events', 'unseen_fwd_acc') == 0.0 for op in ops)
    r1_pi_ok = all(m(op, 'on_demand_pair_net', 'pi1_unseen_acc') >= 0.99 and
                   m(op, 'on_demand_pair_net', 'pi2_unseen_acc') >= 0.99 and
                   (m(op, 'on_demand_pair_net', 'pi1_unseen_acc') - m(op, 'sym_sum_pair', 'pi1_unseen_acc')) >= 0.45
                   for op in ops)
    r1_xor_u = m('T1_xor', 'on_demand_pair_net', 'unseen_fwd_acc')
    r1_add_u = m('T2_mod_add', 'on_demand_pair_net', 'unseen_fwd_acc')
    r1_dih_u = m('T3_dihedral', 'on_demand_pair_net', 'unseen_fwd_acc')
    r1_dih_sym = m('T3_dihedral', 'sym_sum_pair', 'unseen_fwd_acc')

    r1_bars = {
        'binary_proj_le_0.01': r1_bin_ok,
        'sparse_obs_unseen_0': r1_sp_ok,
        'pi1_pi2_ge_0.99_and_beat_sym_0.45': r1_pi_ok,
        'xor_unseen_ge_0.99': r1_xor_u >= 0.99,
        'add_unseen_ge_0.98': r1_add_u >= 0.98,
        'dih_unseen_ge_0.92': r1_dih_u >= 0.92,
        'dih_beat_sym_by_0.50': (r1_dih_u - r1_dih_sym) >= 0.50,
    }
    r1_pass = all(r1_bars.values())

    # Reading 2
    r2_c2_xor = m('T1_xor', 'on_demand_pair_net', 'chain2_unseen_acc')
    r2_c2_add = m('T2_mod_add', 'on_demand_pair_net', 'chain2_unseen_acc')
    r2_c2_dih = m('T3_dihedral', 'on_demand_pair_net', 'chain2_unseen_acc')
    r2_c2_dih_sym = m('T3_dihedral', 'sym_sum_pair', 'chain2_unseen_acc')
    r2_inv_xor = m('T1_xor', 'on_demand_pair_net', 'unseen_inv_acc')
    r2_inv_add = m('T2_mod_add', 'on_demand_pair_net', 'unseen_inv_acc')
    r2_inv_dih = m('T3_dihedral', 'on_demand_pair_net', 'unseen_inv_acc')
    r2_csp_vals = [m(op, 'on_demand_pair_net', 'ternary_csp_valid_rate') for op in ops]
    r2_csp_sp = [m(op, 'sparse_observed_events', 'ternary_csp_valid_rate') for op in ops]
    r2_csp_pairs = mean_of([m(op, 'on_demand_pair_net', 'ternary_csp_mean_ondemand_pairs') for op in ops])
    r2_pair_red = mean_of([m(op, 'on_demand_pair_net', 'pair_node_reduction_vs_N2') for op in ops])
    r2_store_red = m('T1_xor', 'on_demand_pair_net', 'storage_reduction_vs_full_table_bytes')

    r2_bars = {
        'chain2_xor_ge_0.98': r2_c2_xor >= 0.98,
        'chain2_add_ge_0.96': r2_c2_add >= 0.96,
        'chain2_dih_ge_0.88_and_beat_sym_0.55': (r2_c2_dih >= 0.88 and (r2_c2_dih - r2_c2_dih_sym) >= 0.55),
        'inv_xor_0.98_add_0.88_dih_0.80': (r2_inv_xor >= 0.98 and r2_inv_add >= 0.88 and r2_inv_dih >= 0.80),
        'csp_all_ge_0.98_and_beat_sparse_0.55': all(v >= 0.98 and (v - s) >= 0.55 for v, s in zip(r2_csp_vals, r2_csp_sp)),
        'csp_pairs_le_150_and_red_ge_7000x': (r2_csp_pairs <= 150.0 and r2_pair_red >= 7000.0),
        'storage_red_ge_400x': r2_store_red >= 400.0,
    }
    r2_pass = all(r2_bars.values())

    # Reading 3
    r3_t4_f1 = mean_of([per_seed[k]['T4_decomposable']['binary_proj_baseline']['f1'] for k in skeys])
    r3_t5_sp_obs = mean_of([per_seed[k]['T5_episodic_random']['sparse_observed_events']['obs_fwd_acc'] for k in skeys])
    r3_t5_od_uns = mean_of([per_seed[k]['T5_episodic_random']['on_demand_pair_net']['unseen_fwd_acc'] for k in skeys])
    r3_t5_od_obs = mean_of([per_seed[k]['T5_episodic_random']['on_demand_pair_net']['obs_fwd_acc'] for k in skeys])

    r3_bars = {
        't4_decomposable_ge_0.99': r3_t4_f1 >= 0.99,
        't5_episodic_ondemand_unseen_le_0.01': r3_t5_od_uns <= 0.01,
        't5_episodic_sparse_obs_1.000': r3_t5_sp_obs == 1.0,
    }
    r3_pass = all(r3_bars.values())

    verdict = 'CONFIRMED' if (r1_pass and r2_pass and r3_pass) else ('PARTIAL' if (r1_pass or r2_pass or r3_pass) else 'REJECTED')
    summary_table = {}
    for op in ops:
        summary_table[op] = {
            'binary_proj_f1': m(op, 'binary_proj_baseline', 'unseen_fwd_f1'),
            'sparse_obs_csp': m(op, 'sparse_observed_events', 'ternary_csp_valid_rate'),
            'sym_pi1_pi2': [m(op, 'sym_sum_pair', 'pi1_unseen_acc'), m(op, 'sym_sum_pair', 'pi2_unseen_acc')],
            'sym_unseen_chain2_csp': [m(op, 'sym_sum_pair', 'unseen_fwd_acc'),
                                      m(op, 'sym_sum_pair', 'chain2_unseen_acc'),
                                      m(op, 'sym_sum_pair', 'ternary_csp_valid_rate')],
            'od_pi1_pi2': [m(op, 'on_demand_pair_net', 'pi1_unseen_acc'), m(op, 'on_demand_pair_net', 'pi2_unseen_acc')],
            'od_unseen_chain2_inv_csp': [m(op, 'on_demand_pair_net', 'unseen_fwd_acc'),
                                         m(op, 'on_demand_pair_net', 'chain2_unseen_acc'),
                                         m(op, 'on_demand_pair_net', 'unseen_inv_acc'),
                                         m(op, 'on_demand_pair_net', 'ternary_csp_valid_rate')],
            'od_csp_pairs_and_red': [m(op, 'on_demand_pair_net', 'ternary_csp_mean_ondemand_pairs'),
                                     m(op, 'on_demand_pair_net', 'pair_node_reduction_vs_N2')],
        }

    return {
        'verdict': verdict,
        'reading1': {'pass': r1_pass, 'bars': r1_bars},
        'reading2': {'pass': r2_pass, 'bars': r2_bars, 'storage_red': r2_store_red},
        'reading3': {'pass': r3_pass, 'bars': r3_bars,
                     't4_binary_f1': r3_t4_f1, 't5_sparse_obs': r3_t5_sp_obs,
                     't5_od_obs': r3_t5_od_obs, 't5_od_unseen': r3_t5_od_uns},
        'summary_table': summary_table,
    }


def strip_timing(obj):
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items() if not k.endswith('_seconds')}
    return obj


def main():
    torch.set_num_threads(4)
    t_all0, c_all0 = time.perf_counter(), time.process_time()
    contract_sha = TC.sha256_file(CONTRACT_DOC)
    exp_shas = TC.expected_ck_shas()
    print(f'=== Track 2b confirmation contract (seeds={SEEDS}, smoke={SMOKE}, contract={contract_sha[:12]}) ===', flush=True)

    per_seed = {}
    seed_timing = {}
    inputs_meta = {}
    param_bytes = None

    for idx, seed in enumerate(SEEDS):
        ts0, cs0 = time.perf_counter(), time.process_time()
        print(f'\n--- Seed {seed} ({idx + 1}/{len(SEEDS)}) ---', flush=True)
        pack = load_views3_f08_for_2b(seed, exp_shas[f'f0.8-s{seed}'])
        inputs_meta[f'f0.8-s{seed}'] = {**pack['ck_meta'], 'miss': pack['miss']}

        res = {}
        for op_name in ('T1_xor', 'T2_mod_add', 'T3_dihedral'):
            res[op_name] = T2B.eval_algebraic_regime(
                op_name, pack['E'], pack['val'], pack['val_to_id'], pack['pred_v3'], pack['Rn'], seed)
            od = res[op_name]['on_demand_pair_net']
            sy = res[op_name]['sym_sum_pair']
            print(f'  {op_name:11s}: od pi={od["pi1_unseen_acc"]:.3f}/{od["pi2_unseen_acc"]:.3f} '
                  f'uns={od["unseen_fwd_acc"]:.4f} c2={od["chain2_unseen_acc"]:.4f} '
                  f'inv={od["unseen_inv_acc"]:.4f} csp={od["ternary_csp_valid_rate"]:.4f} | '
                  f'sym uns={sy["unseen_fwd_acc"]:.3f} c2={sy["chain2_unseen_acc"]:.3f}', flush=True)
        ctrls = T2B.eval_controls(pack['E'], pack['pred_v3'], pack['Rn'], seed)
        res.update(ctrls)
        print(f'  controls   : T4_f1={ctrls["T4_decomposable"]["binary_proj_baseline"]["f1"]:.4f} '
              f'T5_od_uns={ctrls["T5_episodic_random"]["on_demand_pair_net"]["unseen_fwd_acc"]:.4f}', flush=True)

        if param_bytes is None:
            param_bytes = res['T1_xor']['on_demand_pair_net']['param_bytes']
        per_seed[f's{seed}'] = res
        seed_timing[f's{seed}'] = {
            'load_wall': pack['wall_seconds'],
            'seed_total_wall': time.perf_counter() - ts0,
            'seed_total_cpu': time.process_time() - cs0,
        }
        del pack
        gc.collect()

    agg = aggregate_and_judge(per_seed)
    scaling = T2B.storage_scaling_table(param_bytes)
    print(f'\n=== VERDICT: {agg["verdict"]} (R1={agg["reading1"]["pass"]}, R2={agg["reading2"]["pass"]}, R3={agg["reading3"]["pass"]}) ===', flush=True)
    for rk in ('reading1', 'reading2', 'reading3'):
        fails = [k for k, v in agg[rk]['bars'].items() if not v]
        print(f'  {rk}: pass={agg[rk]["pass"]} fails={fails}', flush=True)

    sci = {
        'study': NAME, 'seeds': list(SEEDS), 'smoke': SMOKE,
        'contract_doc': str(CONTRACT_DOC.relative_to(MI.ROOT)),
        'contract_sha256': contract_sha,
        'inputs': inputs_meta,
        'aggregate': agg,
        'storage_scaling': scaling,
        'per_seed': strip_timing(per_seed),
    }
    sci_path = Path(str(REPORT) + '.json.gz')
    sci_bytes = json.dumps(sci, indent=2, sort_keys=True).encode('utf-8')
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()
    sci_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(sci_path, 'wb', mtime=0) as f:
        f.write(sci_bytes)

    ru = resource.getrusage(resource.RUSAGE_SELF)
    runtime = {
        'study': NAME, 'seeds': list(SEEDS), 'smoke': SMOKE,
        'command': ' '.join(sys.argv),
        'script_sha256': TC.sha256_file(__file__),
        'contract_sha256': contract_sha,
        'scientific_json_sha256': sci_sha,
        **TC.git_info(),
        'environment': {
            'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
            'platform': platform.platform(), 'cpu_threads': torch.get_num_threads(),
            'device': 'cpu', 'dtype_params': 'float32',
        },
        'timing': {
            'total_wall_seconds': time.perf_counter() - t_all0,
            'total_cpu_seconds': time.process_time() - c_all0,
            'per_seed': seed_timing,
            'peak_rss_kib': int(ru.ru_maxrss), 'peak_rss_mib': float(ru.ru_maxrss / 1024.0),
            'peak_cuda_bytes': None, 'peak_cuda_reason': 'CPU-only compact pair-encoder confirmation',
        },
    }
    rt_path = Path(str(REPORT) + '-runtime.json')
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + '\n')
    print(f'Wrote {sci_path.relative_to(MI.ROOT)} (sha256 {sci_sha[:12]}) and {rt_path.relative_to(MI.ROOT)}', flush=True)
    print(f'Total wall={runtime["timing"]["total_wall_seconds"]:.1f}s ({runtime["timing"]["total_wall_seconds"]/60:.2f} min) '
          f'cpu={runtime["timing"]["total_cpu_seconds"]:.1f}s peak_rss={runtime["timing"]["peak_rss_mib"]:.0f} MiB', flush=True)


if __name__ == '__main__':
    main()
