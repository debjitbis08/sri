"""Post-v6 closure confirmation contract: fresh-seed v3_margin_pos (tau=2.71), margin_bidir,
C5 combinator induction, and Track 1c soft min-sum log-odds BP on fresh seeds 576-580 (f=0.05).

Contract: docs/memory-interface-v6-f05-margin-contract.md (frozen before running).

Two clean phases:
  --phase train   Trains 5 fresh f=0.05 views3 (lin_0, nl_0, lin_1) + base (w_base) checkpoints
                  on GPU (bit-for-bit identical to Stage 1 of disagreement_contract.py, skipping peer1),
                  saving states/f0.05-s{576..580}.pt and train-manifest.json.
  --phase eval    Verifies checkpoint SHA-256s, runs Readings 1-4 on CPU (torch.set_num_threads(1)),
                  and writes separate deterministic scientific .json.gz and -runtime.json reports.
  --phase all     Runs train then eval (used for EV_SMOKE=1 end-to-end verification).

Usage:
  EV_SMOKE=1 .venv/bin/python -m experiments.memory_interface_v6_f05_margin_contract --phase all
  NFI_DEVICE=cuda EV_WORKERS=2 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v6_f05_margin_contract --phase train
  .venv/bin/python -m experiments.memory_interface_v6_f05_margin_contract --phase eval
"""
import argparse
import gc
import gzip
import hashlib
import json
import math
import multiprocessing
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
from experiments import memory_interface_v6_track1_f05_margin_followup as MF
from experiments import memory_interface_v6_track1_pilot as P
from experiments import memory_interface_v6_track1c_contract as T1C
from experiments import memory_interface_v6_track1c_pilot as P1C

SW, P5, P2, MI, TF, DUR = SP.SW, SP.P5, SP.P2, SP.MI, SP.TF, SP.DUR
N, K, H, D = SP.N, SP.K, SP.H, SP.D
SMOKE = MI.SMOKE
NAME = 'memory-interface-v6-f05-margin-contract' + ('-smoke' if SMOKE else '')
RUNS = MI.ROOT / 'runs' / NAME
REPORT = MI.ROOT / 'reports' / NAME
CONTRACT_DOC = MI.ROOT / 'docs' / 'memory-interface-v6-f05-margin-contract.md'
SEEDS = (576,) if SMOKE else tuple(int(s) for s in os.environ.get('EV_SEEDS', '576,577,578,579,580').split(','))

# Frozen hyperparameters (all fixed from pilot seed 520; zero tuning on 576-580)
TAU_V3_MARGIN_POS = TC.TAU_V3_MARGIN_POS       # 2.71
TAU_BASE_MARGIN_POS = TC.TAU_BASE_MARGIN_POS   # 2.145
TAU_REL_PIOU = TC.TAU_REL_PIOU                 # 0.45
TAU_NL_DOM = TC.TAU_NL_DOM                     # 0.75
TAU_ROW_CIOU = TC.TAU_ROW_CIOU                 # 0.35
M_PROBE = TC.M_PROBE                           # 256
MARGIN_BETA = TC.MARGIN_BETA                   # 4.0
N_QUERIES_B = 12 if SMOKE else 64
N_Q_P2 = 12 if SMOKE else 64
M_ROWS_LIST = (1, 3, 5) if SMOKE else (1, 2, 3, 5, 10)
N_HELD_OUT_C = 64 if SMOKE else 256


# ---------------------------------------------------------------- Phase 1: GPU views3 (+base) training

def train_views3_stage1(R, told, seed_s):
    """Exact Stage 1 of DC.train_coupled: trains base (lin_0, nl_0) + views3 lin_1 on shared events0,
    tracking both w_base and w_v3 with zero prequential leakage. Bit-for-bit identical to standalone base & views3."""
    nr = R.shape[0]
    z = P2.Routed(nr, seed_s, False).z.to(MI.DEV)
    T = MI.updates(MI.T_HEADS, N)

    DC.sync(); t0, c0 = time.perf_counter(), time.process_time()
    views0 = DP.make_view_pair(z, nr, seed_s, seed_s + 4000, scale=None)  # [lin_0, nl_0]
    lin1 = DP.ScaledNoiseView('lin', z, nr, seed_s + 5000).to(MI.DEV)
    lin1.gen = torch.Generator(device=MI.DEV).manual_seed(seed_s + 9000)
    lin1.eval()
    all_v3 = [views0[0], views0[1], lin1]
    opt0, sched0 = DP.make_opt(views0, T)
    opt_l1, sched_l1 = DP.make_opt([lin1], T)
    events0 = P5.reveal_schedule(told, seed_s, T)
    avail0 = torch.zeros_like(told)
    w_base = torch.full((nr, 2), 0.5, device=MI.DEV)
    L_base = torch.zeros(nr, 2, device=MI.DEV)
    w_v3 = torch.full((nr, 3), 1.0 / 3.0, device=MI.DEV)
    L_v3 = torch.zeros(nr, 3, device=MI.DEV)
    allr = torch.arange(nr, device=MI.DEV)
    gen0 = torch.Generator().manual_seed(seed_s + 7)
    gen_l1 = torch.Generator().manual_seed(seed_s + 5007)
    ev_i = 0
    for t in range(T):
        new = []
        while ev_i < len(events0) and events0[ev_i][0] == t:
            new.append(events0[ev_i][1:]); ev_i += 1
        if new:
            with torch.no_grad():
                srcs = sorted({i for _, i in new})
                col = {i: k for k, i in enumerate(srcs)}
                st = torch.tensor(srcs, device=MI.DEV)
                lgs = [m.logits(allr, st) for m in all_v3]
                DP.prequential_step(w_base, L_base, lgs[:2], new, R, col)
                DP.prequential_step(w_v3, L_v3, lgs, new, R, col)
                for r, i in new:
                    avail0[r, i] = True
        src0 = torch.randperm(N, generator=gen0)[:MI.BATCH].to(MI.DEV)
        src1 = torch.randperm(N, generator=gen_l1)[:MI.BATCH].to(MI.DEV)
        sig = SW.sigma_at(t, T)
        opt0.zero_grad()
        if bool(avail0[:, src0].any()):
            for m in views0:
                m.sigma = sig; m.train()
            loss0 = sum(MI.balanced(m.logits(allr, src0), R[:, src0], avail0[:, src0]).mean() for m in views0)
            for m in views0:
                m.eval()
            loss0.backward()
            opt0.step()
        sched0.step()
        opt_l1.zero_grad()
        if bool(avail0[:, src1].any()):
            lin1.sigma = sig; lin1.train()
            loss1 = MI.balanced(lin1.logits(allr, src1), R[:, src1], avail0[:, src1]).mean()
            lin1.eval()
            loss1.backward()
            opt_l1.step()
        sched_l1.step()
    DC.sync(); t1, c1 = time.perf_counter(), time.process_time()
    return views0, w_base, lin1, w_v3, T, {'views3_stage_wall_seconds': t1 - t0, 'views3_stage_cpu_seconds': c1 - c0}


def train_seed_job(job):
    (seed,) = job
    if MI.DEV.type == 'cuda':
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.cuda.reset_peak_memory_stats()
    t0, c0 = time.perf_counter(), time.process_time()
    R, P2.KINDS, _, _, _ = MI.world(seed, N)
    told, ev = TF.masks(seed, N, 0.05, R.shape[0])
    R_dev, told_dev = R.to(MI.DEV), told.to(MI.DEV)
    R_cpu, ev_cpu = R.cpu().bool(), ev.cpu().bool()
    s_prime = seed + 1000

    views0, w_base, lin1, w_v3, T, stage_rt = train_views3_stage1(R_dev, told_dev, s_prime)

    # Quick sanity check on perm51 accuracy and B2-inter 0 misses
    cv0 = DP.compile_peer_views(views0)
    cv_v3 = [cv0[0], cv0[1], DP.compile_peer_views([lin1])[0]]
    l0, _, b2_0 = DP.peer_full_matrices(cv0, w_base)
    v3m = DC.views3_matrices(cv_v3, w_v3)
    b2_base = DP.b2_stats(b2_0, l0 > 0, ~ev_cpu)
    b2_v3 = DP.b2_stats(v3m['b2_lpm'], v3m['l_lpm'] > 0, ~ev_cpu)
    assert b2_base['total_missed'] == 0, f'base B2 miss s={seed}: {b2_base["total_missed"]}'
    assert b2_v3['total_missed'] == 0, f'views3 B2 miss s={seed}: {b2_v3["total_missed"]}'
    base_u, _ = DP.eval_pred_by_family(l0 > 0, R_cpu, ~ev_cpu)
    v3_u, _ = DP.eval_pred_by_family(v3m['l_lpm'] > 0, R_cpu, ~ev_cpu)

    ck = RUNS / 'states' / f'f0.05-s{seed}.pt'
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'views0': [{k: v.cpu() for k, v in m.state_dict().items()} for m in views0],
        'w_base': w_base.cpu(),
        'lin1': {k: v.cpu() for k, v in lin1.state_dict().items()},
        'w_v3': w_v3.cpu(),
    }, ck)
    sha = TC.sha256_file(ck)
    rt = {
        **stage_rt,
        'total_wall_seconds': time.perf_counter() - t0,
        'process_cpu_seconds': time.process_time() - c0,
        'updates': T,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated() if MI.DEV.type == 'cuda' else None,
    }
    meta = {
        'seed': seed,
        'checkpoint': {'file': str(ck.relative_to(MI.ROOT)), 'sha256': sha, 'bytes': ck.stat().st_size},
        'base_perm51': {'map': base_u['perm/map']['exact'], 'set': base_u['perm/set']['exact'],
                        'mean': 0.5 * (base_u['perm/map']['exact'] + base_u['perm/set']['exact'])},
        'views3_perm51': {'map': v3_u['perm/map']['exact'], 'set': v3_u['perm/set']['exact'],
                          'mean': 0.5 * (v3_u['perm/map']['exact'] + v3_u['perm/set']['exact'])},
        'b2_misses_train_check': {'base': b2_base['total_missed'], 'views3': b2_v3['total_missed']},
    }
    print(f'[train] f=0.05 s={seed} | base=({base_u["perm/map"]["exact"]:.3f}/{base_u["perm/set"]["exact"]:.3f}) '
          f'views3=({v3_u["perm/map"]["exact"]:.3f}/{v3_u["perm/set"]["exact"]:.3f}) '
          f'in {rt["total_wall_seconds"]:.1f}s sha={sha[:12]}', flush=True)
    return f'f0.05-s{seed}', meta, rt


def verify_smoke_train_equivalence():
    """Verify train_views3_stage1 produces bit-for-bit identical parameters to standalone base & views3."""
    seed = SEEDS[0]
    s_prime = seed + 1000
    R, P2.KINDS, _, _, _ = MI.world(seed, N)
    told, _ = TF.masks(seed, N, 0.05, R.shape[0])
    R_dev, told_dev = R.to(MI.DEV), told.to(MI.DEV)
    ck = torch.load(RUNS / 'states' / f'f0.05-s{seed}.pt', map_location='cpu', weights_only=True)
    vb, wb, _, _ = DP.train_single_peer(R_dev, told_dev, s_prime, s_prime + 7, s_prime, s_prime, s_prime + 4000)
    assert all(torch.equal(ck['views0'][j][k], vb[j].state_dict()[k].cpu())
               for j in range(2) for k in ck['views0'][j]), 'stage1 views0 != standalone base'
    assert torch.equal(ck['w_base'], wb.cpu()), 'stage1 w_base != standalone base'
    vv3, wv3, _, _ = DP.train_views3(R_dev, told_dev, s_prime)
    assert all(torch.equal(ck['lin1'][k], vv3[2].state_dict()[k].cpu()) for k in ck['lin1']), 'stage1 lin1 != views3'
    assert torch.equal(ck['w_v3'], wv3.cpu()), 'stage1 w_v3 != standalone views3'
    print('[smoke] BIT-FOR-BIT EQUIVALENCE TO STANDALONE base AND views3: PASSED!', flush=True)


def run_train_phase():
    t0 = time.perf_counter()
    workers = int(os.environ.get('EV_WORKERS', 1 if SMOKE else 2))
    jobs = [(s,) for s in SEEDS]
    task = DUR.durable(train_seed_job, RUNS / 'done', 'f0.05-s{0}')
    if workers <= 1:
        out = sorted([task(j) for j in jobs])
    else:
        with multiprocessing.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
            out = sorted(pool.imap_unordered(task, jobs, chunksize=1))
    if SMOKE:
        verify_smoke_train_equivalence()
    manifest = {
        'name': NAME,
        'seeds': list(SEEDS),
        'device': str(MI.DEV),
        'device_name': torch.cuda.get_device_name() if MI.DEV.type == 'cuda' else platform.processor(),
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'platform': platform.platform(),
        'workers': workers,
        'wall_seconds': time.perf_counter() - t0,
        'worker_cpu_seconds_total': sum(r['process_cpu_seconds'] for _, _, r in out),
        'meta': {k: m for k, m, _ in out},
        'tasks': {k: r for k, _, r in out},
    }
    DUR.atomic_write(RUNS / 'train-manifest.json', json.dumps(DUR.roundtrip(manifest), sort_keys=True, indent=1).encode())
    print(f'[train] phase complete in {manifest["wall_seconds"]:.1f}s ({len(out)} seeds)', flush=True)
    return manifest


# ---------------------------------------------------------------- Phase 2: CPU evaluation (Readings 1-4)

def load_fresh_pack05(seed, exp_sha):
    """Loads freshly trained f=0.05 views3+base checkpoint (SHA-256 verified), compiles forward/converse views,
    computes exact matrices, and asserts 0 B2-inter misses in both directions."""
    t0, c0 = time.perf_counter(), time.process_time()
    R, kinds, chains_v3, starts_v3, _ = MI.world(seed, N)
    P2.KINDS = kinds
    told, ev = TF.masks(seed, N, 0.05, R.shape[0])
    nr = R.shape[0]
    ck_path = RUNS / 'states' / f'f0.05-s{seed}.pt'
    actual_sha = TC.sha256_file(ck_path)
    assert actual_sha == exp_sha, f'SHA mismatch for {ck_path}: {actual_sha} != {exp_sha}'
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)

    z = P2.Routed(nr, seed + 1000, False).z
    vs0 = [DP.ScaledNoiseView(v, z, nr, seed + 1000 + 100 * j) for j, v in enumerate(('lin', 'nl'))]
    for m, sd in zip(vs0, ck['views0']):
        m.load_state_dict(sd); m.eval()
    lin1 = DP.ScaledNoiseView('lin', z, nr, seed + 6000)
    lin1.load_state_dict(ck['lin1']); lin1.eval()
    vs3 = [vs0[0], vs0[1], lin1]
    w_v3 = ck['w_v3'].cpu()
    w_base = ck['w_base'].cpu()

    tc0, cc0 = time.perf_counter(), time.process_time()
    cv_fwd = DP.compile_peer_views(vs3)
    cv_bwd = [c.transposed() for c in cv_fwd]
    compile_wall = time.perf_counter() - tc0
    compile_cpu = time.process_time() - cc0

    v3m_fwd = DC.views3_matrices(cv_fwd, w_v3)
    v3m_bwd = DC.views3_matrices(cv_bwd, w_v3)
    pred_fwd = v3m_fwd['l_lpm'] > 0
    pred_bwd = v3m_bwd['l_lpm'] > 0
    miss_fwd = int((pred_fwd & ~v3m_fwd['b2_lpm']).sum().item())
    miss_bwd = int((pred_bwd & ~v3m_bwd['b2_lpm']).sum().item())
    assert miss_fwd == 0, f'B2-inter forward miss s={seed}: {miss_fwd}'
    assert miss_bwd == 0, f'B2-inter backward miss s={seed}: {miss_bwd}'
    sym_diff = int((pred_bwd != pred_fwd.transpose(1, 2)).sum().item())
    max_logit_diff = float((v3m_bwd['l_lpm'] - v3m_fwd['l_lpm'].transpose(1, 2)).abs().max().item())

    all_src = torch.arange(N)
    v_preds = []
    with torch.no_grad():
        for j in range(3):
            p = torch.empty((nr, N, N), dtype=torch.bool)
            for r in range(nr):
                p[r] = cv_fwd[j].logits(r, all_src) > 0
            v_preds.append(p)

    bl, _, bb2 = DP.peer_full_matrices(cv_fwd[:2], w_base)
    base_pred = bl > 0
    base_checks = bb2.sum(2)
    base_miss = int((base_pred & ~bb2).sum().item())
    assert base_miss == 0, f'base B2-inter miss s={seed}: {base_miss}'

    return {
        'tag': '0.05', 'seed': seed, 'R': R.cpu().bool(), 'Rn': R.cpu().bool().numpy(),
        'kinds': kinds, 'chains_v3': chains_v3, 'starts_v3': starts_v3,
        'told': told.cpu().bool(), 'ev': ev.cpu().bool(),
        'w': w_v3, 'w_base': w_base, 'cv_fwd': cv_fwd, 'cv_bwd': cv_bwd,
        'v3m_fwd': v3m_fwd, 'v3m_bwd': v3m_bwd,
        'pred_fwd': pred_fwd, 'pred_bwd': pred_bwd,
        'checks_fwd': v3m_fwd['b2_lpm'].sum(2), 'checks_bwd': v3m_bwd['b2_lpm'].sum(2),
        'v_preds': v_preds,
        'base_logits': bl, 'base_pred': base_pred, 'base_checks': base_checks,
        'ck_file': str(ck_path.relative_to(MI.ROOT)), 'ck_sha': actual_sha, 'ck_bytes': ck_path.stat().st_size,
        'sanity': {'miss_fwd': miss_fwd, 'miss_bwd': miss_bwd, 'base_miss': base_miss,
                   'transpose_pred_diff': sym_diff, 'transpose_max_logit_diff': max_logit_diff},
        'compile_wall_seconds': compile_wall, 'compile_cpu_seconds': compile_cpu,
        'load_wall_seconds': time.perf_counter() - t0, 'load_cpu_seconds': time.process_time() - c0,
    }


def synthesize_told_rows_tol(env, src_idx, target_rows, bit_tol=0.80, f1_tol=0.80):
    """Pre-registered diagnostic comparator mitm_oe_tol80: identical to TC.synthesize_told_rows_v2
    in mitm_oe noise_tol=True mode, parameterized by (bit_tol, f1_tol) to remove 4/5 = 0.80 quantization."""
    m = len(src_idx)
    cands_scored = 0
    oe_atoms = []
    seen_sigs = set()
    for expr, sz, mat, deg in env.atoms:
        rows = mat[src_idx]
        cands_scored += 1
        sig = rows.tobytes()
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        oe_atoms.append((expr, sz, rows, deg))

    best = None

    def _consider(expr, rows):
        nonlocal best
        f1, ex = P.rows_f1_exact(rows, target_rows)
        sz = env.expr_size(expr)
        if f1 < f1_tol:
            return
        key = (0 if ex == 1.0 else 1, -round(f1, 6), sz, str(expr))
        if best is None or key < best[0]:
            best = (key, expr)

    for expr, sz, rows, _ in oe_atoms:
        _consider(expr, rows)
    if best is not None and best[0][0] == 0:
        return best[1], {'candidates_scored': cands_scored}

    H_cnt = int(target_rows.sum())
    supersets, subsets, disjoints = [], [], []
    for item in oe_atoms:
        expr, sz, rows, deg = item
        if expr[0] == 'id':
            continue
        A_cnt = int(rows.sum())
        inter_cnt = int((target_rows & rows).sum())
        if (H_cnt > 0) and (inter_cnt / H_cnt >= bit_tol):
            supersets.append(item)
        if (A_cnt > 0) and (inter_cnt / A_cnt >= bit_tol):
            subsets.append(item)
        if (H_cnt > 0) and (inter_cnt / H_cnt <= 1.0 - bit_tol):
            disjoints.append(item)

    for i in range(len(supersets)):
        e1, _, r1, _ = supersets[i]
        for j in range(i + 1, len(supersets)):
            e2, _, r2, _ = supersets[j]
            cands_scored += 1
            _consider(('inter', e1, e2), r1 & r2)
    for i in range(len(subsets)):
        e1, _, r1, _ = subsets[i]
        for j in range(i + 1, len(subsets)):
            e2, _, r2, _ = subsets[j]
            cands_scored += 1
            _consider(('union', e1, e2), r1 | r2)
    for e1, _, r1, _ in supersets:
        for e2, _, r2, _ in disjoints:
            if e1 == e2:
                continue
            cands_scored += 1
            _consider(('diff', e1, e2), r1 & (~r2))

    if best is not None and best[0][0] == 0 and best[0][2] <= 3:
        return best[1], {'candidates_scored': cands_scored}

    dir_atoms = env.sparse_dir_atoms
    anchors = []
    for i in range(m):
        ts = np.flatnonzero(target_rows[i])
        if len(ts) > 0:
            anchors.append((i, int(src_idx[i]), int(ts[0])))
    if anchors and dir_atoms:
        fwd1 = {e: mat[src_idx] for e, mat, _ in dir_atoms}
        k_miss = m - math.ceil(0.8 * m)
        use_anchors = anchors[:min(len(anchors), k_miss + 1)]
        cand_pairs = set()
        for ai, a0, b0 in use_anchors:
            node_to_e2 = {}
            for e2, _, _ in dir_atoms:
                r2, d2 = e2[1], e2[2]
                inv_row = env.adj_bwd[r2][b0] if d2 == +1 else env.adj_fwd[r2][b0]
                for u in np.flatnonzero(inv_row):
                    node_to_e2.setdefault(int(u), []).append(e2)
            for e1, _, _ in dir_atoms:
                for u in np.flatnonzero(fwd1[e1][ai]):
                    for e2 in node_to_e2.get(int(u), ()):
                        cand_pairs.add((e1, e2))
        for e1, e2 in sorted(cand_pairs):
            cands_scored += 1
            r1 = fwd1[e1]; m2 = env.atom_map[e2]
            comp = np.zeros_like(target_rows)
            for si in range(m):
                cols = np.flatnonzero(r1[si])
                if len(cols):
                    comp[si] = m2[cols].any(axis=0)
            _consider(('comp', e1, e2), comp)

        if best is not None and best[0][0] == 0:
            return best[1], {'candidates_scored': cands_scored}

        map_atoms = [(e, mat, deg) for e, mat, deg in dir_atoms if deg <= 2.5]
        cand_triples = set()
        for ai, a0, b0 in use_anchors:
            node_to_e3 = {}
            for e3, _, _ in map_atoms:
                r3, d3 = e3[1], e3[2]
                inv_row = env.adj_bwd[r3][b0] if d3 == +1 else env.adj_fwd[r3][b0]
                for u in np.flatnonzero(inv_row):
                    node_to_e3.setdefault(int(u), []).append(e3)
            for e1, m1, _ in map_atoms:
                s1 = np.flatnonzero(m1[a0])
                if len(s1) == 0:
                    continue
                for e2, m2, _ in map_atoms:
                    s2 = np.flatnonzero(m2[s1].any(axis=0))
                    for u in s2:
                        for e3 in node_to_e3.get(int(u), ()):
                            cand_triples.add((e1, e2, e3))
        for e1, e2, e3 in sorted(cand_triples):
            cands_scored += 1
            comp = env.eval_rows(('comp', e1, e2, e3), src_idx)
            _consider(('comp', e1, e2, e3), comp)

    return (best[1] if best else None), {'candidates_scored': cands_scored}


def eval_c5_tol80(pack05, active_rels, seed, bit_tol=0.80, f1_tol=0.80):
    """Evaluates mitm_oe_tol80 on the exact same C5 targets and train/test splits as TC.eval_part_c_regime_v2."""
    t0, c0 = time.perf_counter(), time.process_time()
    Rn = pack05['Rn']
    gt_rels = [0, 1, 2, 3, 12, 17, 20, 21, 22, 23, 24, 25]
    gt_env = P.CombinatorEnv(Rn, Rn.transpose(0, 2, 1), gt_rels)
    mod_env = P.CombinatorEnv(pack05['pred_fwd'].numpy(), pack05['pred_bwd'].numpy(), active_rels)
    old_nt = P.N_TARGETS_PER_CLASS
    P.N_TARGETS_PER_CLASS = TC.N_TARGETS_PER_CLASS
    targets = P.build_target_suite(Rn, gt_env, regime='f05', seed=seed)
    P.N_TARGETS_PER_CLASS = old_nt
    rng = np.random.default_rng(seed * 100 + 32)
    target_splits = []
    for t in targets:
        perm = rng.permutation(N)
        train_pool = perm[:max(M_ROWS_LIST) + 20]
        test_idx = np.sort(perm[max(M_ROWS_LIST) + 20:max(M_ROWS_LIST) + 20 + N_HELD_OUT_C])
        target_splits.append((train_pool, test_idx))
    out = {}
    for m in M_ROWS_LIST:
        by_cls = {}
        for t, (train_pool, test_idx) in zip(targets, target_splits):
            nonempty = [int(u) for u in train_pool if t['mat'][u].any()]
            src = np.array(nonempty[:m] if len(nonempty) >= m else train_pool[:m], dtype=np.int64)
            expr, st = synthesize_told_rows_tol(mod_env, src, t['mat'][src], bit_tol=bit_tol, f1_tol=f1_tol)
            if expr is None:
                abstained, ho_f1, ho_ex = True, 0.0, 0.0
            else:
                abstained = False
                pred_ho = mod_env.eval_rows(expr, test_idx)
                ho_f1, ho_ex = P.rows_f1_exact(pred_ho, t['mat'][test_idx])
            by_cls.setdefault(t['cls'], []).append({
                'abstained': abstained, 'ho_f1': ho_f1, 'ho_exact': ho_ex, 'cands': st['candidates_scored'],
            })
        cls_agg = {}
        nc_f1, nc_ex = [], []
        for cls, recs in by_cls.items():
            agg = {
                'n': len(recs),
                'abstain_rate': float(np.mean([r['abstained'] for r in recs])),
                'held_out_f1': float(np.mean([r['ho_f1'] for r in recs])),
                'held_out_exact': float(np.mean([r['ho_exact'] for r in recs])),
                'mean_candidates_scored': float(np.mean([r['cands'] for r in recs])),
            }
            cls_agg[cls] = agg
            if cls not in ('unrep', 'closure'):
                nc_f1.append(agg['held_out_f1']); nc_ex.append(agg['held_out_exact'])
        out[str(m)] = {
            'by_class': cls_agg,
            'macro_non_closure': {'held_out_f1': float(np.mean(nc_f1)), 'held_out_exact': float(np.mean(nc_ex))},
            'unrep_false_accept_rate': 1.0 - cls_agg['unrep']['abstain_rate'],
        }
    return out, {'wall_seconds': time.perf_counter() - t0, 'cpu_seconds': time.process_time() - c0}


def eval_seed(seed, exp_sha, run_live_bp=False):
    ts0, cs0 = time.perf_counter(), time.process_time()
    pack05 = load_fresh_pack05(seed, exp_sha)
    nr = pack05['R'].shape[0]
    Rn05 = pack05['Rn']
    learned = [1 if SW.V6.FAMILY[r] in ('perm', 'class', 'ball', 'order') else 0 for r in range(nr)]

    # Sanity check: 51-row perm accuracy (views3 vs base)
    v3_u, _ = DP.eval_pred_by_family(pack05['pred_fwd'], pack05['R'], ~pack05['ev'])
    base_u, _ = DP.eval_pred_by_family(pack05['base_pred'], pack05['R'], ~pack05['ev'])
    perm51_check = {
        'base_perm_map': base_u['perm/map']['exact'], 'base_perm_set': base_u['perm/set']['exact'],
        'base_perm_mean': 0.5 * (base_u['perm/map']['exact'] + base_u['perm/set']['exact']),
        'views3_perm_map': v3_u['perm/map']['exact'], 'views3_perm_set': v3_u['perm/set']['exact'],
        'views3_perm_mean': 0.5 * (v3_u['perm/map']['exact'] + v3_u['perm/set']['exact']),
    }

    # ---------------- Reading 1: v3_margin_pos (full & live m_probe=256) + comparators + 51-row chains
    tr1_0, cr1_0 = time.perf_counter(), time.process_time()
    rng_p = np.random.default_rng(seed * 100 + 17)
    probe_idx = np.sort(rng_p.choice(N, M_PROBE, replace=False))
    sig05_full = P.compute_relation_signals(pack05, None)
    mpos_full = sig05_full['margin_pos']
    mpos_p256, rt_probe = MF.live_v3_margin_pos_probe(pack05['cv_fwd'], pack05['w'], probe_idx)

    # Exact float64 agreement between live B2-inter probe and matrix slice
    p_t = torch.as_tensor(probe_idx, dtype=torch.long)
    l_f05 = pack05['v3m_fwd']['l_lpm']
    mpos_p256_ref = [float(l_f05[r, p_t][l_f05[r, p_t] > 0].mean().item())
                     if (l_f05[r, p_t] > 0).any() else 0.0 for r in range(nr)]
    max_probe_ref_diff = float(max(abs(a - b) for a, b in zip(mpos_p256, mpos_p256_ref)))
    assert max_probe_ref_diff < 1e-10, f'Live v3_margin_pos probe mismatch s={seed}: {max_probe_ref_diff}'

    bl = pack05['base_logits']
    bp = bl > 0
    base_mpos = [float(bl[r][bp[r]].mean().item()) if bp[r].any() else 0.0 for r in range(nr)]
    sgate_top2 = [max(sig05_full['p_iou_top2'][r], 1.0 if sig05_full['w_nl'][r] >= TAU_NL_DOM else 0.0)
                  for r in range(nr)]

    trust_masks = {
        'v3_margin_pos_full': [v >= TAU_V3_MARGIN_POS for v in mpos_full],
        'v3_margin_pos_p256': [v >= TAU_V3_MARGIN_POS for v in mpos_p256],
        'base_margin_pos': [v >= TAU_BASE_MARGIN_POS for v in base_mpos],
        'rel_piou_top2': P.relation_trust_mask(sig05_full, 'piou_top2_nl75', TAU_REL_PIOU, TAU_NL_DOM),
    }

    def _gate_stats(vals, mask):
        lv = [v for v, y in zip(vals, learned) if y == 1]
        uv = [v for v, y in zip(vals, learned) if y == 0]
        tp = sum(int(m and y == 1) for m, y in zip(mask, learned))
        tn = sum(int((not m) and y == 0) for m, y in zip(mask, learned))
        return {
            'auroc': P.binary_auroc(vals, learned),
            'min_learned': float(min(lv)), 'max_unlearned': float(max(uv)),
            'gap': float(min(lv) - max(uv)),
            'tp_of_12': tp, 'tn_of_14': tn, 'acc': (tp + tn) / nr,
            'trusted_rels': [r for r in range(nr) if mask[r]],
        }

    gate_stats = {
        'v3_margin_pos_full': _gate_stats(mpos_full, trust_masks['v3_margin_pos_full']),
        'v3_margin_pos_p256': _gate_stats(mpos_p256, trust_masks['v3_margin_pos_p256']),
        'base_margin_pos': _gate_stats(base_mpos, trust_masks['base_margin_pos']),
        'rel_piou_top2': _gate_stats(sgate_top2, trust_masks['rel_piou_top2']),
        'p256_decision_agreement_of_26': int(sum(a == b for a, b in zip(trust_masks['v3_margin_pos_full'],
                                                                         trust_masks['v3_margin_pos_p256']))),
        'p256_max_abs_diff_vs_full': float(max(abs(a - b) for a, b in zip(mpos_full, mpos_p256))),
        'p256_live_max_ref_diff': max_probe_ref_diff,
    }

    # 51-row chains (pure-perm and mixed)
    p51_ch, p51_st = DC.perm51_chains(seed, pack05['told'])
    base_mixed_ung = DC.eval_chain_suite(pack05['base_pred'], pack05['base_checks'], Rn05,
                                         pack05['chains_v3'], pack05['starts_v3'], 4, 2)
    v3_perm_ung = DC.eval_chain_suite(pack05['pred_fwd'], pack05['checks_fwd'], Rn05, p51_ch, p51_st, 4, 2)
    v3_mixed_ung = DC.eval_chain_suite(pack05['pred_fwd'], pack05['checks_fwd'], Rn05,
                                       pack05['chains_v3'], pack05['starts_v3'], 4, 2)

    chains_r1 = {'base_mixed_ungated': base_mixed_ung, 'v3_perm_ungated': v3_perm_ung, 'v3_mixed_ungated': v3_mixed_ung,
                 'by_gate': {}}
    for gname, tmask in trust_masks.items():
        pred_g = pack05['pred_fwd'].clone()
        for r in range(nr):
            if not tmask[r]:
                pred_g[r] = False
        g_perm = DC.eval_chain_suite(pred_g, pack05['checks_fwd'], Rn05, p51_ch, p51_st, 4, 2)
        g_mixed = DC.eval_chain_suite(pred_g, pack05['checks_fwd'], Rn05,
                                      pack05['chains_v3'], pack05['starts_v3'], 4, 2)
        fp_red_m = 1.0 - g_mixed['map']['fp_per_row'] / max(base_mixed_ung['map']['fp_per_row'], 1e-9)
        fp_red_s = 1.0 - g_mixed['set']['fp_per_row'] / max(base_mixed_ung['set']['fp_per_row'], 1e-9)
        ret_m = g_perm['map']['exact'] / max(v3_perm_ung['map']['exact'], 1e-9)
        ret_s = g_perm['set']['f1'] / max(v3_perm_ung['set']['f1'], 1e-9)
        chains_r1['by_gate'][gname] = {
            'mixed_fp_red_map': fp_red_m, 'mixed_fp_red_set': fp_red_s,
            'mixed_fp_red_mean': 0.5 * (fp_red_m + fp_red_s),
            'perm_ret_map': ret_m, 'perm_ret_set': ret_s,
            'perm_ret_mean': 0.5 * (ret_m + ret_s),
        }
    rt_r1 = {'wall_seconds': time.perf_counter() - tr1_0, 'cpu_seconds': time.process_time() - cr1_0,
             'live_probe_m256': rt_probe}

    # ---------------- Reading 2: B4 51-row search safety & margin_bidir (beta = 4.0)
    tr2_0, cr2_0 = time.perf_counter(), time.process_time()
    ones = np.ones((nr, N), dtype=np.int64)
    gt_b4_perm = P.DirectedBank(Rn05, Rn05.transpose(0, 2, 1), ones, ones, [0, 1, 2, 3, 12, 17])
    q_b4 = P.sample_shortest_path_queries(gt_b4_perm, (2, 3, 4), N_QUERIES_B, seed * 100 + 24)
    mod_b4_ung = P.DirectedBank(pack05['pred_fwd'].numpy(), pack05['pred_bwd'].numpy(),
                                pack05['checks_fwd'].numpy(), pack05['checks_bwd'].numpy(), list(range(20)))

    # Per-row IoU gated bank (same as Track 1 contract)
    iou_fwd = DC.row_iou_3d(pack05['v3m_fwd']['b2_l0'], pack05['v3m_fwd']['b2_l1'])
    iou_bwd = DC.row_iou_3d(pack05['v3m_bwd']['b2_l0'], pack05['v3m_bwd']['b2_l1'])
    gate_nl_mask = pack05['w'][:, 1] < 0.5
    pf_row = pack05['pred_fwd'].clone()
    pb_row = pack05['pred_bwd'].clone()
    for r in range(20):
        if gate_nl_mask[r]:
            pf_row[r][iou_fwd[r] < TAU_ROW_CIOU] = False
            pb_row[r][iou_bwd[r] < TAU_ROW_CIOU] = False
    mod_b4_row_iou = P.DirectedBank(pf_row.numpy(), pb_row.numpy(),
                                    pack05['checks_fwd'].numpy(), pack05['checks_bwd'].numpy(), list(range(20)))

    trust_full = trust_masks['v3_margin_pos_full']
    trust_p256 = trust_masks['v3_margin_pos_p256']
    trusted_sparse_full = [r for r in range(20) if trust_full[r]]
    trusted_sparse_p256 = [r for r in range(20) if trust_p256[r]]
    mod_b4_full = P.DirectedBank(pack05['pred_fwd'].numpy(), pack05['pred_bwd'].numpy(),
                                 pack05['checks_fwd'].numpy(), pack05['checks_bwd'].numpy(), trusted_sparse_full)
    mod_b4_p256 = (mod_b4_full if trusted_sparse_p256 == trusted_sparse_full else
                   P.DirectedBank(pack05['pred_fwd'].numpy(), pack05['pred_bwd'].numpy(),
                                  pack05['checks_fwd'].numpy(), pack05['checks_bwd'].numpy(), trusted_sparse_p256))
    lf05 = pack05['v3m_fwd']['l_lpm'].numpy()
    lb05 = pack05['v3m_bwd']['l_lpm'].numpy()

    b4_res = {'trusted_sparse_full': trusted_sparse_full, 'trusted_sparse_p256': trusted_sparse_p256, 'by_depth': {}}
    for d, qs in q_b4.items():
        b4_res['by_depth'][str(d)] = {}
        arms = [
            ('ungated_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_ung, a, b, dd, 'pohl')),
            ('per_row_iou_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_row_iou, a, b, dd, 'pohl')),
            ('mpos_p256_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_p256, a, b, dd, 'pohl')),
            ('mpos_p256_margin_bidir', lambda a, b, dd: TC.search_margin_bidir_2q(mod_b4_p256, lf05, lb05, a, b, dd, MARGIN_BETA)),
            ('mpos_full_bidir_pohl', lambda a, b, dd: P.search_bidirectional_bfs(mod_b4_full, a, b, dd, 'pohl')),
            ('mpos_full_margin_bidir', lambda a, b, dd: TC.search_margin_bidir_2q(mod_b4_full, lf05, lb05, a, b, dd, MARGIN_BETA)),
        ]
        for aname, fn in arms:
            recs = [{'a': a, 'b': b, 'path': p, 'stats': st} for a, b, td in qs for p, st in [fn(a, b, td)]]
            b4_res['by_depth'][str(d)][aname] = P.summarize_search_runs(recs, Rn05)
    rt_r2 = {'wall_seconds': time.perf_counter() - tr2_0, 'cpu_seconds': time.process_time() - cr2_0}

    # ---------------- Reading 3: C5 51-row combinator induction (p256 primary, full, + mitm_oe_tol80)
    tr3_0, cr3_0 = time.perf_counter(), time.process_time()
    active_p256 = [r for r in range(nr) if trust_p256[r]]
    active_full = [r for r in range(nr) if trust_full[r]]
    c5_p256, rt_c5_p256 = TC.eval_part_c_regime_v2(
        pack05, active_p256, 'f05', True, seed, 32, run_naive=False, run_pairs=True)
    if active_full == active_p256:
        c5_full, rt_c5_full = c5_p256, {'reused_identical_mask': True}
    else:
        c5_full, rt_c5_full = TC.eval_part_c_regime_v2(
            pack05, active_full, 'f05', True, seed, 32, run_naive=False, run_pairs=True)
    c5_tol80_p256, rt_c5_tol80 = eval_c5_tol80(pack05, active_p256, seed, bit_tol=0.80, f1_tol=0.80)
    rt_r3 = {'wall_seconds': time.perf_counter() - tr3_0, 'cpu_seconds': time.process_time() - cr3_0,
             'p256': rt_c5_p256, 'full': rt_c5_full, 'tol80_p256': rt_c5_tol80}

    # ---------------- Reading 4: Track 1c Reading 2 soft min-sum log-odds BP on fresh seeds 576-580
    T1C.N_Q_P2 = N_Q_P2
    r4_res = T1C.eval_part2_seed(pack05, seed, run_live_check=run_live_bp)
    rt_r4 = {'wall_seconds': r4_res['wall_seconds'], 'cpu_seconds': r4_res['cpu_seconds'],
             'p256_probe_wall': r4_res['v3_margin_pos_p256_probe_wall']}
    r4_sci = {k: v for k, v in r4_res.items() if k not in ('wall_seconds', 'cpu_seconds', 'v3_margin_pos_p256_probe_wall')}

    sci_s = {
        'seed': seed,
        'checkpoint': {'file': pack05['ck_file'], 'sha256': pack05['ck_sha'], 'bytes': pack05['ck_bytes']},
        'sanity': pack05['sanity'],
        'perm51_check': perm51_check,
        'R1_gating': {'stats': gate_stats, 'chains': chains_r1},
        'R2_B4_search': b4_res,
        'R3_C5_induction': {'p256': c5_p256, 'full': c5_full, 'tol80_p256': c5_tol80_p256},
        'R4_track1c_soft_bp': r4_sci,
    }
    rt_s = {
        'load': {'wall_seconds': pack05['load_wall_seconds'], 'cpu_seconds': pack05['load_cpu_seconds'],
                 'compile_wall_seconds': pack05['compile_wall_seconds'], 'compile_cpu_seconds': pack05['compile_cpu_seconds']},
        'R1': rt_r1, 'R2': rt_r2, 'R3': rt_r3, 'R4': rt_r4,
        'seed_wall_seconds': time.perf_counter() - ts0,
        'seed_cpu_seconds': time.process_time() - cs0,
    }
    print(f'[eval] s={seed} | mpos_full={gate_stats["v3_margin_pos_full"]["acc"]:.3f} '
          f'mpos_p256={gate_stats["v3_margin_pos_p256"]["acc"]:.3f} '
          f'd3_marg={b4_res["by_depth"]["3"]["mpos_p256_margin_bidir"]["valid_proof_rate"]:.3f} '
          f'd4_marg={b4_res["by_depth"]["4"]["mpos_p256_margin_bidir"]["valid_proof_rate"]:.3f} '
          f'mdl5={c5_p256["pos_pair_mdl_interface"]["mitm_mdl"]["5"]["macro_representable"]["held_out_f1"]:.3f} '
          f'bp_dec={r4_sci["arms"]["soft_bp_decimate"]["sat_valid_mean"]:.3f} '
          f'in {rt_s["seed_wall_seconds"]:.1f}s', flush=True)
    del pack05
    gc.collect()
    return sci_s, rt_s


def evaluate_contract_bars(per_seed):
    seeds = sorted(per_seed.keys())
    ns = len(seeds)
    min4 = 1 if ns == 1 else 4
    m10_key = '5' if SMOKE else '10'

    # ---- Reading 1
    r1_full_acc = float(np.mean([per_seed[s]['R1_gating']['stats']['v3_margin_pos_full']['acc'] for s in seeds]))
    r1_full_auroc = float(np.mean([per_seed[s]['R1_gating']['stats']['v3_margin_pos_full']['auroc'] for s in seeds]))
    r1_p256_acc = float(np.mean([per_seed[s]['R1_gating']['stats']['v3_margin_pos_p256']['acc'] for s in seeds]))
    r1_p256_agree = float(np.mean([per_seed[s]['R1_gating']['stats']['p256_decision_agreement_of_26'] for s in seeds]))
    r1_p256_diff = float(max(per_seed[s]['R1_gating']['stats']['p256_live_max_ref_diff'] for s in seeds))
    r1_base_acc = float(np.mean([per_seed[s]['R1_gating']['stats']['base_margin_pos']['acc'] for s in seeds]))
    r1_piou_acc = float(np.mean([per_seed[s]['R1_gating']['stats']['rel_piou_top2']['acc'] for s in seeds]))
    r1_fp_red = float(np.mean([per_seed[s]['R1_gating']['chains']['by_gate']['v3_margin_pos_p256']['mixed_fp_red_mean'] for s in seeds]))
    r1_perm_ret = float(np.mean([per_seed[s]['R1_gating']['chains']['by_gate']['v3_margin_pos_p256']['perm_ret_mean'] for s in seeds]))
    r1_joint_seeds = sum(
        int(per_seed[s]['R1_gating']['chains']['by_gate']['v3_margin_pos_p256']['mixed_fp_red_mean'] >= 0.85 and
            per_seed[s]['R1_gating']['chains']['by_gate']['v3_margin_pos_p256']['perm_ret_mean'] >= 0.95)
        for s in seeds
    )
    b2_misses = sum(per_seed[s]['sanity']['miss_fwd'] + per_seed[s]['sanity']['miss_bwd'] for s in seeds)

    r1_bars = {
        'R1.1_full_acc_auroc': bool(r1_full_acc >= 0.92 and r1_full_auroc >= 0.98),
        'R1.2_p256_acc_agree': bool(r1_p256_acc >= 0.92 and r1_p256_agree >= 25.0 and r1_p256_diff < 1e-10),
        'R1.3_chains_joint': bool(r1_fp_red >= 0.85 and r1_perm_ret >= 0.95 and r1_joint_seeds >= min4),
        'R1.4_zero_b2_misses': bool(b2_misses == 0),
        'R1.5_beats_comparators': bool(r1_p256_acc >= r1_base_acc and r1_p256_acc >= r1_piou_acc),
    }

    # ---- Reading 2 (B4 search under mpos_p256)
    def _b4_agg(d, arm):
        vs = [per_seed[s]['R2_B4_search']['by_depth'][d][arm]['valid_proof_rate'] for s in seeds]
        fps = [per_seed[s]['R2_B4_search']['by_depth'][d][arm]['false_proof_rate'] for s in seeds]
        chks = [per_seed[s]['R2_B4_search']['by_depth'][d][arm]['mean_pair_checks'] for s in seeds]
        return {'valid': float(np.mean(vs)), 'fp': float(np.mean(fps)), 'checks': float(np.mean(chks)),
                'seeds_ge_075': sum(int(v >= 0.75) for v in vs), 'per_seed_valid': vs}

    b4_sum = {}
    for d in ('2', '3', '4'):
        b4_sum[d] = {arm: _b4_agg(d, arm) for arm in (
            'ungated_bidir_pohl', 'per_row_iou_bidir_pohl',
            'mpos_p256_bidir_pohl', 'mpos_p256_margin_bidir',
            'mpos_full_bidir_pohl', 'mpos_full_margin_bidir')}
        u_fp = max(b4_sum[d]['ungated_bidir_pohl']['fp'], 1e-9)
        for arm in ('mpos_p256_bidir_pohl', 'mpos_p256_margin_bidir', 'mpos_full_bidir_pohl', 'mpos_full_margin_bidir'):
            b4_sum[d][arm]['fp_red_vs_ungated'] = float(1.0 - b4_sum[d][arm]['fp'] / u_fp)

    r2_bars = {
        'R2.1_d2_safety': bool(
            b4_sum['2']['mpos_p256_bidir_pohl']['fp_red_vs_ungated'] >= 0.70 and
            b4_sum['2']['mpos_p256_bidir_pohl']['seeds_ge_075'] >= min4 and
            b4_sum['2']['mpos_p256_margin_bidir']['fp_red_vs_ungated'] >= 0.70 and
            b4_sum['2']['mpos_p256_margin_bidir']['seeds_ge_075'] >= min4),
        'R2.2_d3_safety': bool(
            b4_sum['3']['mpos_p256_bidir_pohl']['fp_red_vs_ungated'] >= 0.70 and
            b4_sum['3']['mpos_p256_bidir_pohl']['seeds_ge_075'] >= min4 and
            b4_sum['3']['mpos_p256_margin_bidir']['fp_red_vs_ungated'] >= 0.70 and
            b4_sum['3']['mpos_p256_margin_bidir']['seeds_ge_075'] >= min4),
        'R2.3_d3_beats_row_iou': bool(
            b4_sum['3']['mpos_p256_bidir_pohl']['valid'] - b4_sum['3']['per_row_iou_bidir_pohl']['valid'] >= 0.30),
        'R2.4_d4_margin_suppression': bool(
            b4_sum['4']['mpos_p256_bidir_pohl']['fp'] - b4_sum['4']['mpos_p256_margin_bidir']['fp'] >= 0.15 and
            b4_sum['4']['mpos_p256_margin_bidir']['valid'] >= 0.75),
    }

    # ---- Reading 3 (C5 induction under mpos_p256)
    mdl5_f1 = float(np.mean([per_seed[s]['R3_C5_induction']['p256']['pos_pair_mdl_interface']['mitm_mdl']['5']['macro_representable']['held_out_f1'] for s in seeds]))
    mdl5_fa = float(np.mean([per_seed[s]['R3_C5_induction']['p256']['pos_pair_mdl_interface']['mitm_mdl']['5']['unrep_false_accept_rate'] for s in seeds]))
    oe3_f1 = float(np.mean([per_seed[s]['R3_C5_induction']['p256']['told_row_interface']['mitm_oe']['3']['macro_non_closure']['held_out_f1'] for s in seeds]))
    oe5_f1 = float(np.mean([per_seed[s]['R3_C5_induction']['p256']['told_row_interface']['mitm_oe']['5']['macro_non_closure']['held_out_f1'] for s in seeds]))
    oe10_f1 = float(np.mean([per_seed[s]['R3_C5_induction']['p256']['told_row_interface']['mitm_oe'][m10_key]['macro_non_closure']['held_out_f1'] for s in seeds]))
    oe5_fa = float(np.mean([per_seed[s]['R3_C5_induction']['p256']['told_row_interface']['mitm_oe']['5']['unrep_false_accept_rate'] for s in seeds]))
    tol80_3_f1 = float(np.mean([per_seed[s]['R3_C5_induction']['tol80_p256']['3']['macro_non_closure']['held_out_f1'] for s in seeds]))
    tol80_5_f1 = float(np.mean([per_seed[s]['R3_C5_induction']['tol80_p256']['5']['macro_non_closure']['held_out_f1'] for s in seeds]))
    tol80_10_f1 = float(np.mean([per_seed[s]['R3_C5_induction']['tol80_p256'][m10_key]['macro_non_closure']['held_out_f1'] for s in seeds]))
    tol80_5_fa = float(np.mean([per_seed[s]['R3_C5_induction']['tol80_p256']['5']['unrep_false_accept_rate'] for s in seeds]))

    r3_bars = {
        'R3.1_mdl5_f1_fa': bool(mdl5_f1 >= 0.85 and mdl5_fa <= 0.05),
        'R3.2_oe_orig_m10_mono_fa': bool(oe10_f1 >= 0.85 and (oe10_f1 - oe3_f1) >= -0.03 and oe5_fa <= 0.05),
        'R3.3_tol80_m5_f1_fa': bool(tol80_5_f1 >= 0.85 and tol80_5_fa <= 0.05),
    }

    # ---- Reading 4 (Track 1c Reading 2 soft BP)
    bp_v = [per_seed[s]['R4_track1c_soft_bp']['arms']['soft_bp_decimate']['sat_valid_mean'] for s in seeds]
    bp_su = [per_seed[s]['R4_track1c_soft_bp']['arms']['soft_bp_decimate']['sat_spurious_unsat_mean'] for s in seeds]
    bp_fa = [per_seed[s]['R4_track1c_soft_bp']['arms']['soft_bp_decimate']['sat_false_assign_mean'] for s in seeds]
    bp_chk = [per_seed[s]['R4_track1c_soft_bp']['arms']['soft_bp_decimate']['all_mean_checks'] for s in seeds]
    bp_db2 = [per_seed[s]['R4_track1c_soft_bp']['arms']['soft_bp_decimate']['sat_mean_dense_b2_calls'] for s in seeds]
    bp_ufsat = [per_seed[s]['R4_track1c_soft_bp']['arms']['soft_bp_decimate']['unsat_false_sat'] for s in seeds]
    bp_auroc = [per_seed[s]['R4_track1c_soft_bp']['soft_bp_sat_vs_unsat_auroc']['decimate'] for s in seeds]
    hd_v = [per_seed[s]['R4_track1c_soft_bp']['arms']['hard_mac_gated']['sat_valid_mean'] for s in seeds]
    hd_su = [per_seed[s]['R4_track1c_soft_bp']['arms']['hard_mac_gated']['sat_spurious_unsat_mean'] for s in seeds]
    rl_v = [per_seed[s]['R4_track1c_soft_bp']['arms']['relaxed_thresh_mac']['sat_valid_mean'] for s in seeds]
    fb_v = [per_seed[s]['R4_track1c_soft_bp']['arms']['hard_then_soft_bp']['sat_valid_mean'] for s in seeds]
    fb_chk = [per_seed[s]['R4_track1c_soft_bp']['arms']['hard_then_soft_bp']['all_mean_checks'] for s in seeds]
    su_red = 1.0 - float(np.mean(bp_su)) / max(float(np.mean(hd_su)), 1e-9)
    fb_speedup = float(np.mean(bp_chk)) / max(float(np.mean(fb_chk)), 1e-9)
    live_ok = (per_seed[seeds[0]]['R4_track1c_soft_bp']['live_agreement'] == '8/8')

    r4_bars = {
        'R4.1_bp_valid_and_seeds': bool(float(np.mean(bp_v)) >= 0.95 and sum(int(v >= 0.93) for v in bp_v) >= min4),
        'R4.2_bp_beats_hard_and_relaxed': bool(
            float(np.mean(bp_v)) - float(np.mean(hd_v)) >= 0.10 and
            float(np.mean(bp_v)) - float(np.mean(rl_v)) >= 0.04 and
            float(np.mean(bp_fa)) <= 0.01),
        'R4.3_spurious_unsat_reduction': bool(su_red >= 0.75),
        'R4.4_unsat_fsat_auroc_dense': bool(
            float(np.mean(bp_ufsat)) <= 0.03 and float(np.mean(bp_auroc)) >= 0.99 and float(np.mean(bp_db2)) == 0.0),
        'R4.5_two_stage_efficiency': bool(abs(float(np.mean(fb_v)) - float(np.mean(bp_v))) <= 0.01 and fb_speedup >= 2.5),
        'R4.6_live_agreement_8_of_8': bool(live_ok),
    }

    r_pass = {
        'R1': all(r1_bars.values()),
        'R2': all(r2_bars.values()),
        'R3': all(r3_bars.values()),
        'R4': all(r4_bars.values()),
    }
    all_bars = {**r1_bars, **r2_bars, **r3_bars, **r4_bars}
    n_pass = sum(int(v) for v in all_bars.values())
    n_tot = len(all_bars)
    if all(r_pass.values()):
        decision = 'CONFIRMED'
    elif r_pass['R1'] and sum(int(r_pass[k]) for k in ('R2', 'R3', 'R4')) >= 2:
        decision = 'PARTIAL'
    else:
        decision = 'REJECTED'

    return {
        'decision': decision,
        'readings_pass': r_pass,
        'sub_bars_passed': f'{n_pass}/{n_tot}',
        'bars': {'R1': r1_bars, 'R2': r2_bars, 'R3': r3_bars, 'R4': r4_bars},
        'summary': {
            'perm51_views3_mean': float(np.mean([per_seed[s]['perm51_check']['views3_perm_mean'] for s in seeds])),
            'perm51_base_mean': float(np.mean([per_seed[s]['perm51_check']['base_perm_mean'] for s in seeds])),
            'R1': {
                'v3_margin_pos_full_acc': r1_full_acc, 'v3_margin_pos_full_auroc': r1_full_auroc,
                'v3_margin_pos_p256_acc': r1_p256_acc, 'p256_decision_agreement_of_26': r1_p256_agree,
                'p256_live_max_ref_diff': r1_p256_diff,
                'base_margin_pos_acc': r1_base_acc, 'rel_piou_top2_acc': r1_piou_acc,
                'mixed_fp_red_mean': r1_fp_red, 'perm_ret_mean': r1_perm_ret,
                'joint_chain_pass_seeds': r1_joint_seeds, 'b2_misses_total': b2_misses,
                'min_learned_full_across_seeds': float(min(per_seed[s]['R1_gating']['stats']['v3_margin_pos_full']['min_learned'] for s in seeds)),
                'max_unlearned_full_across_seeds': float(max(per_seed[s]['R1_gating']['stats']['v3_margin_pos_full']['max_unlearned'] for s in seeds)),
            },
            'R2_B4': b4_sum,
            'R3_C5': {
                'mdl5_f1': mdl5_f1, 'mdl5_unrep_fa': mdl5_fa,
                'oe_orig_m3_f1': oe3_f1, 'oe_orig_m5_f1': oe5_f1, 'oe_orig_m10_f1': oe10_f1,
                'oe_orig_mono_3_to_10': oe10_f1 - oe3_f1, 'oe_orig_m5_unrep_fa': oe5_fa,
                'tol80_m3_f1': tol80_3_f1, 'tol80_m5_f1': tol80_5_f1, 'tol80_m10_f1': tol80_10_f1,
                'tol80_m5_unrep_fa': tol80_5_fa,
            },
            'R4_soft_bp': {
                'hard_mac_valid': float(np.mean(hd_v)), 'hard_mac_spurious_unsat': float(np.mean(hd_su)),
                'relaxed_mac_valid': float(np.mean(rl_v)),
                'soft_bp_dec_valid': float(np.mean(bp_v)), 'soft_bp_dec_per_seed_valid': bp_v,
                'soft_bp_dec_spurious_unsat': float(np.mean(bp_su)), 'spurious_unsat_reduction': float(su_red),
                'soft_bp_dec_false_assign': float(np.mean(bp_fa)),
                'soft_bp_dec_unsat_fsat': float(np.mean(bp_ufsat)),
                'soft_bp_dec_auroc': float(np.mean(bp_auroc)),
                'soft_bp_dec_mean_checks': float(np.mean(bp_chk)), 'soft_bp_dec_dense_b2': float(np.mean(bp_db2)),
                'hard_then_soft_bp_valid': float(np.mean(fb_v)),
                'hard_then_soft_bp_mean_checks': float(np.mean(fb_chk)),
                'two_stage_check_speedup': float(fb_speedup),
                'live_agreement_seed0': per_seed[seeds[0]]['R4_track1c_soft_bp']['live_agreement'],
            },
        },
    }


def run_eval_phase():
    torch.set_num_threads(1)
    t0, c0 = time.perf_counter(), time.process_time()
    git = TC.git_info()
    contract_sha = TC.sha256_file(CONTRACT_DOC)
    runner_sha = TC.sha256_file(__file__)

    manifest_path = RUNS / 'train-manifest.json'
    assert manifest_path.exists(), f'Missing train manifest: {manifest_path}'
    manifest = json.loads(manifest_path.read_text())

    per_seed = {}
    rt_seeds = {}
    for idx, s in enumerate(SEEDS):
        exp_sha = manifest['meta'][f'f0.05-s{s}']['checkpoint']['sha256']
        sci_s, rt_s = eval_seed(s, exp_sha, run_live_bp=(idx == 0))
        per_seed[str(s)] = sci_s
        rt_seeds[str(s)] = rt_s

    verdict = evaluate_contract_bars(per_seed)
    sci = {
        'status': NAME,
        'seeds': list(SEEDS),
        'frozen_params': {
            'tau_v3_margin_pos': TAU_V3_MARGIN_POS, 'tau_base_margin_pos': TAU_BASE_MARGIN_POS,
            'tau_rel_piou': TAU_REL_PIOU, 'tau_nl_dom': TAU_NL_DOM, 'tau_row_ciou': TAU_ROW_CIOU,
            'm_probe': M_PROBE, 'margin_beta': MARGIN_BETA,
            'tau_unsat': T1C.TAU_UNSAT, 'tau_rel_baseline': T1C.TAU_REL_BASELINE,
        },
        'verdict': verdict,
        'per_seed': per_seed,
    }
    payload = json.dumps(DUR.roundtrip(sci), sort_keys=True).encode()
    sci_sha = hashlib.sha256(payload).hexdigest()
    if SMOKE:
        DUR.atomic_write(f'{REPORT}.json', payload)
    else:
        DUR.atomic_write(f'{REPORT}.json.gz', gzip.compress(payload, compresslevel=9, mtime=0))

    rt = {
        'scope': 'nondeterministic timing',
        'command': ' '.join(sys.argv),
        'git_rev': git['git_rev'],
        'dirty_including_untracked': git['dirty_including_untracked'],
        'contract_sha256': contract_sha,
        'runner_sha256': runner_sha,
        'scientific_uncompressed_sha256': sci_sha,
        'eval_device': 'cpu',
        'eval_python': sys.version.split()[0],
        'eval_torch': torch.__version__,
        'eval_platform': platform.platform(),
        'eval_threads': torch.get_num_threads(),
        'eval_wall_seconds': time.perf_counter() - t0,
        'eval_cpu_seconds': time.process_time() - c0,
        'eval_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'eval_peak_cuda_bytes': None,
        'eval_per_seed': rt_seeds,
        'train_phase': {
            'device': manifest['device'], 'device_name': manifest['device_name'],
            'python': manifest['python'], 'torch': manifest['torch'], 'workers': manifest['workers'],
            'wall_seconds': manifest['wall_seconds'],
            'worker_cpu_seconds_total': manifest['worker_cpu_seconds_total'],
            'tasks': manifest['tasks'],
        },
    }
    DUR.atomic_write(f'{REPORT}-runtime.json', json.dumps(DUR.roundtrip(rt), sort_keys=True, indent=1).encode())
    print(json.dumps(DUR.roundtrip(verdict), indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('train', 'eval', 'all'), default='all')
    args = ap.parse_args()
    if args.phase in ('train', 'all'):
        run_train_phase()
    if args.phase in ('eval', 'all'):
        run_eval_phase()


if __name__ == '__main__':
    main()
