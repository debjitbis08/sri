"""Step 3 / Track 1b targeted ablative follow-up:
Recovering from neural "ghost doorway" hallucinations via:
  1. Offline self-checks (confidence-priced step costs + cross-head inverse/compositional consistency);
  2. Online Plan -> Execute -> Bump -> Replan backtracking with blocked-edge nogoods
     (both per-query episodic nogoods and cross-query persistent nogood memory);
  3. Combined offline self-checks + online bump-and-replan.

Evaluated with ZERO views3 retraining on saved Track 1b checkpoints:
  - Calibration: pilot seed 520 ONLY
  - Follow-up evaluation (targeted ablative, NOT independent fresh-seed confirmation):
      * W1 RoomsGrid-1024 f = 0.8 (seeds 561-565): Q1 (L=16-20), Q3b (split rooms), Q4a (intensional goals)
      * W1 RoomsGrid-1024 f = 0.20 (seeds 561-563): noisy bottleneck maze (L=12)
      * W2a D_512 raw (seeds 556-560, unchecked BilinearPairNet): noisy redundant Cayley graph (L=12)

Report: docs/memory-interface-v6-track1b-recovery-followup.md

Usage:
  .venv/bin/python -m experiments.memory_interface_v6_track1b_recovery_followup
"""
import gzip
import hashlib
import heapq
import json
import math
import platform
import resource
import sys
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np
import torch

from experiments import memory_interface_v6_snap_pilot as SP
from experiments import memory_interface_v6_track1_pilot as P
from experiments import memory_interface_v6_track1b_contract as T1BC
from experiments import memory_interface_v6_track1b_core as C
from experiments import memory_interface_v6_track1b_pilot as PL
from experiments import memory_interface_v6_track1b_world as W1

MI = SP.MI
N = 1024
NAME = 'memory-interface-v6-track1b-recovery-followup'
REPORT = MI.ROOT / 'reports' / NAME

W1_SEEDS = (561, 562, 563, 564, 565)
W1_LOW_SEEDS = (561, 562, 563)
W2_SEEDS = (556, 557, 558, 559, 560)


# ---------------------------------------------------------------- Cross-Head Self-Consistency Filter (Zero GT Labels)

def build_w1_selfcheck_bank(bank_base):
    """Filters W1 8-op spatial bank using ONLY internal cross-head consistency (zero GT labels!):
      - Cardinal inverse check across INDEPENDENTLY learned heads:
          north(r0) <-> south(r1), east(r2) <-> west(r3)
          accept u --north--> v iff south(v) contains u (and vice versa);
      - Compositional check for composite diagonal heads against cardinal heads:
          diag_ne(u, v) iff (v in north(east(u))) AND (v in east(north(u)))
          diag_nw(u, v) iff (v in north(west(u))) AND (v in west(north(u)))
          (and exact converses diag_sw, diag_se).
    Charges every cross-check's B2-inter cost honestly inside `op_costs`!
    Returns (filtered_bank, filter_stats)."""
    # Build fast lookup sets from neural bank_base.nbrs (ops: 0=N, 1=S, 2=E, 3=W, 4=NE, 5=SW, 6=NW, 7=SE)
    nset = [{u: {v: m for v, m in bank_base.nbrs[op][u]} for u in range(N)} for op in range(8)]

    new_nbrs = [[[] for _ in range(N)] for _ in range(8)]
    new_costs = bank_base.op_costs.copy()
    kept_tp = kept_fp = rej_tp = rej_fp = 0

    # 1. Cardinal ops 0..3: cross-check opposite independent head (N<->S, E<->W)
    opp = {0: 1, 1: 0, 2: 3, 3: 2}
    for op in range(4):
        iop = opp[op]
        for u in range(N):
            for v, m in bank_base.nbrs[op][u]:
                # Cross-check costs 1 pointwise check on opposite head (u in iop(v))
                new_costs[op, u] += 1
                is_gt = bool(bank_base.gt_adj[op, u, v])
                if u in nset[iop][v]:
                    m_eff = min(m, nset[iop][v][u])
                    new_nbrs[op][u].append((v, m_eff))
                    if is_gt: kept_tp += 1
                    else: kept_fp += 1
                else:
                    if is_gt: rej_tp += 1
                    else: rej_fp += 1

    # Verified cardinal lookup maps for compositional diagonal checks
    vmap = [{u: {v: m for v, m in new_nbrs[op][u]} for u in range(N)} for op in range(4)]

    # 2. Composite diagonal ops 4..7: must decompose along BOTH 2-step cardinal paths!
    #    4=NE: (N, E) & (E, N); 5=SW: (S, W) & (W, S); 6=NW: (N, W) & (W, N); 7=SE: (S, E) & (E, S)
    comp_defs = {4: (0, 2), 5: (1, 3), 6: (0, 3), 7: (1, 2)}
    for op, (a, b) in comp_defs.items():
        for u in range(N):
            for v, m in bank_base.nbrs[op][u]:
                # Check a->b and b->a using verified cardinal edges (2 pointwise lookups)
                new_costs[op, u] += 2
                ok_ab = any(v in vmap[b][mid] for mid in vmap[a][u])
                ok_ba = any(v in vmap[a][mid] for mid in vmap[b][u])
                is_gt = bool(bank_base.gt_adj[op, u, v])
                if ok_ab and ok_ba:
                    # Effective margin combines diagonal logit and supporting cardinal logits
                    m_ab = max((min(m_a, vmap[b][mid][v]) for mid, m_a in vmap[a][u].items() if v in vmap[b][mid]), default=m)
                    m_ba = max((min(m_b, vmap[a][mid][v]) for mid, m_b in vmap[b][u].items() if v in vmap[a][mid]), default=m)
                    new_nbrs[op][u].append((v, min(m, m_ab, m_ba)))
                    if is_gt: kept_tp += 1
                    else: kept_fp += 1
                else:
                    if is_gt: rej_tp += 1
                    else: rej_fp += 1

    filt_bank = C.OpBank(
        name=f'{bank_base.name}_selfcheck',
        cost_unit=bank_base.cost_unit,
        op_names=bank_base.op_names,
        nbrs=new_nbrs,
        op_costs=new_costs,
        op_readouts=bank_base.op_readouts.copy(),
        gt_adj=bank_base.gt_adj,
        E_code=bank_base.E_code,
        inv_op=bank_base.inv_op,
    )
    stats = {'kept_tp': kept_tp, 'kept_fp': kept_fp, 'rej_tp': rej_tp, 'rej_fp': rej_fp}
    return filt_bank, stats


# ---------------------------------------------------------------- Blocked-Edge-Aware Planners & Online Bump-and-Replan

def _plan_wa_star(bank, start, goal_set, h_fn, blocked_edges, w=1.5, beta=0.0, tau_cost=5.0, budget=4000, multi_goal=False):
    if start in goal_set:
        return True, [], 0, 0, 0, 1
    if multi_goal:
        hs0, he = h_fn([start])
        h0 = hs0[0]
    else:
        h0 = h_fn([start])[0]
        he = 1
    best_g = {start: 0.0}
    parent = {start: None}
    heap = [(w * h0, 0.0, 0, start)]
    tie = 0
    exp = checks = 0
    peak = 1
    while heap and exp < budget:
        f, g, _, u = heapq.heappop(heap)
        if g > best_g.get(u, 1e18) + 1e-9:
            continue
        if u in goal_set:
            p = []
            cur = u
            while parent[cur] is not None:
                par, op = parent[cur]
                p.append((op, cur))
                cur = par
            p.reverse()
            return True, p, exp, checks, he, peak
        exp += 1
        checks += int(bank.node_expand_cost[u])
        to_eval = []
        for op, v, m in bank.node_nbrs_edges[u]:
            if (u, op, v) in blocked_edges:
                continue
            ng = g + C._step_cost(m, beta, tau_cost)
            if ng < best_g.get(v, 1e18) - 1e-9:
                best_g[v] = ng
                parent[v] = (u, op)
                to_eval.append((v, ng))
        if to_eval:
            vs = [v for v, _ in to_eval]
            if multi_goal:
                hs, dh = h_fn(vs); he += dh
            else:
                hs = h_fn(vs); he += len(vs)
            for (v, ng), hv in zip(to_eval, hs):
                tie += 1
                heapq.heappush(heap, (ng + w * hv, ng, tie, v))
        peak = max(peak, len(best_g))
    return False, [], exp, checks, he, peak


def _plan_ida_tt(bank, start, goal_set, h_fn, blocked_edges, c_tt=128, w=1.5, beta=0.0, tau_cost=5.0,
                 delta_f=1.0, budget=4000, max_depth=40, multi_goal=False):
    if start in goal_set:
        return True, [], 0, 0, 0, 1
    if multi_goal:
        hs0, he = h_fn([start])
        bound = w * hs0[0]
    else:
        bound = w * h_fn([start])[0]
        he = 1
    exp = checks = 0
    peak = 1
    while exp < budget and bound < 1e9:
        tt = OrderedDict() if c_tt > 0 else None
        path = []
        pset = {start}
        min_exc = 1e18
        found = False

        def dfs(u, g, depth):
            nonlocal exp, checks, he, peak, min_exc, found
            if u in goal_set:
                found = True
                return True
            if exp >= budget or depth >= max_depth:
                return False
            if tt is not None:
                pg = tt.get(u)
                if pg is not None and g >= pg - 1e-9:
                    return False
                tt[u] = g
                tt.move_to_end(u)
                if len(tt) > c_tt:
                    tt.popitem(last=False)
            cur_m = len(pset) + (len(tt) if tt is not None else 0)
            if cur_m > peak:
                peak = cur_m
            exp += 1
            checks += int(bank.node_expand_cost[u])
            best_v = {}
            for op, v, m in bank.node_nbrs_edges[u]:
                if v in pset or (u, op, v) in blocked_edges:
                    continue
                sc = C._step_cost(m, beta, tau_cost)
                if v not in best_v or sc < best_v[v][1]:
                    best_v[v] = (op, sc)
            if not best_v:
                return False
            for v, (op, sc) in best_v.items():
                if v in goal_set:
                    if g + sc <= bound + 1e-9:
                        path.append((op, v))
                        found = True
                        return True
                    elif g + sc < min_exc:
                        min_exc = g + sc
            vs = list(best_v.keys())
            if multi_goal:
                hs, dh = h_fn(vs); he += dh
            else:
                hs = h_fn(vs); he += len(vs)
            scored = []
            for v, hv in zip(vs, hs):
                op, sc = best_v[v]
                fv = g + sc + w * hv
                if fv <= bound + 1e-9:
                    scored.append((fv, sc, op, v))
                elif fv < min_exc:
                    min_exc = fv
            scored.sort(key=lambda x: x[0])
            for _, sc, op, v in scored:
                path.append((op, v))
                pset.add(v)
                if dfs(v, g + sc, depth + 1):
                    return True
                pset.remove(v)
                path.pop()
                if exp >= budget:
                    return False
            return False

        if dfs(start, 0.0, 0) and found:
            return True, path, exp, checks, he, peak
        if min_exc >= 1e17:
            break
        bound = max(min_exc, bound + delta_f)
    return False, [], exp, checks, he, peak


def run_online_replan_episode(bank, start, goal_set, h_fn, planner='wa_star',
                              w=1.5, beta=0.0, tau_cost=5.0, c_tt=128,
                              max_bumps=12, max_exec_steps=64, budget=4000,
                              persistent_blocked=None, multi_goal=False):
    """Executes Plan -> Step -> Bump -> Record Blocked-Edge Nogood -> Replan/Backtrack.
    Every executed step is strictly verified against real world `bank.gt_adj`.
    If an attempted step `(u, op, v)` hits an invisible wall (`not gt_adj[op, u, v]`),
    the agent stays at `u`, records `(u, op, v)` (and its symmetric reverse) as a nogood,
    and replans from `u`!"""
    blocked = persistent_blocked if persistent_blocked is not None else set()
    cur = start
    exec_path = []
    tot_exp = tot_chk = tot_he = 0
    peak_mem = 1
    bumps = 0
    replans = 0
    first_try_valid = None

    while cur not in goal_set and bumps <= max_bumps and len(exec_path) < max_exec_steps:
        replans += 1
        if planner == 'wa_star':
            ok, plan, e1, ch1, he1, pk1 = _plan_wa_star(
                bank, cur, goal_set, h_fn, blocked, w=w, beta=beta, tau_cost=tau_cost, budget=budget, multi_goal=multi_goal
            )
        elif planner == 'ida_tt':
            ok, plan, e1, ch1, he1, pk1 = _plan_ida_tt(
                bank, cur, goal_set, h_fn, blocked, c_tt=c_tt, w=w, beta=beta, tau_cost=tau_cost, budget=budget, multi_goal=multi_goal
            )
        else:
            raise ValueError(planner)
        tot_exp += e1; tot_chk += ch1; tot_he += he1
        peak_mem = max(peak_mem, pk1 + len(blocked))
        if not ok or not plan:
            if first_try_valid is None:
                first_try_valid = False
            break

        # Execute planned path step-by-step against real world
        bumped_this_plan = False
        for op, v in plan:
            if bank.gt_adj[op, cur, v]:
                exec_path.append((op, v))
                cur = v
                if cur in goal_set or len(exec_path) >= max_exec_steps:
                    break
            else:
                # BUMP! Hallucinated edge ("ghost doorway") detected at runtime!
                if first_try_valid is None:
                    first_try_valid = False
                bumps += 1
                bumped_this_plan = True
                blocked.add((cur, op, v))
                if bank.inv_op is not None:
                    blocked.add((v, bank.inv_op[op], cur))
                break
        if not bumped_this_plan and cur in goal_set:
            if first_try_valid is None:
                first_try_valid = True
            break

    reached = (cur in goal_set) and bank.verify_path(start, goal_set, exec_path)
    return {
        'reached_valid': bool(reached),
        'first_try_valid': bool(first_try_valid) if first_try_valid is not None else False,
        'bumps': int(bumps),
        'replans': int(replans),
        'exec_len': len(exec_path) if reached else -1,
        'expansions': int(tot_exp),
        'checks': int(tot_chk),
        'h_evals': int(tot_he),
        'peak_entries': int(peak_mem),
        'nogoods_size': len(blocked),
    }


def summarize_online(runs, opt_lens):
    reached = [r['reached_valid'] for r in runs]
    first = [r['first_try_valid'] for r in runs]
    bumps = [r['bumps'] for r in runs]
    chks = [r['checks'] for r in runs]
    exps = [r['expansions'] for r in runs]
    pks = [r['peak_entries'] for r in runs]
    ratios = [r['exec_len'] / max(1, int(ls)) for r, ls in zip(runs, opt_lens) if r['reached_valid']]
    return {
        'n': len(runs),
        'first_try_valid': float(np.mean(first)),
        'final_reached_valid': float(np.mean(reached)),
        'mean_bumps': float(np.mean(bumps)),
        'max_bumps': int(np.max(bumps)) if bumps else 0,
        'mean_expansions': float(np.mean(exps)),
        'mean_checks': float(np.mean(chks)),
        'mean_peak_entries': float(np.mean(pks)),
        'mean_exec_L_ratio': float(np.mean(ratios)) if ratios else None,
        'p90_exec_L_ratio': float(np.percentile(ratios, 90)) if ratios else None,
    }


# ---------------------------------------------------------------- W1 & D512 Evaluation Drivers

def eval_w1_recovery(seed, ckpt_path, frac_tag='0.8', tau_cost=5.0, beta=4.0):
    world = W1.build_rooms_grid(seed)
    _, cv, ww, st = W1.load_rooms_views3(ckpt_path, world=world, device='cpu')
    E_code = C.extract_v3_codes(cv)
    op_specs = [
        ('north', 0, False, 1), ('south', 1, False, 0),
        ('east',  2, False, 3), ('west',  3, False, 2),
        ('diag_ne', 4, False, 5), ('diag_sw', 4, True, 4),
        ('diag_nw', 5, False, 7), ('diag_se', 5, True, 6),
    ]
    bank_raw, v3m = C.build_views3_opbank(f'W1_f{frac_tag}_raw', cv, ww, world['R'], op_specs, E_code)
    bank_sc, sc_stats = build_w1_selfcheck_bank(bank_raw)
    D_gt = bank_raw.apsp_gt()

    # Train self-supervised DAVI heuristic ONCE on the self-checked bank (zero GT labels!)
    # (for f=0.20, also filter rollouts at tau_margin=4.0 as in Track 1b contract)
    tau_roll = 4.0 if frac_tag == '0.2' else -1e9
    _, m_davi_raw, _ = C.train_d_hat_her_and_davi(
        bank_raw, seed, n_walks=1800, walk_len=36, tau_margin=tau_roll,
        her_steps=500, davi_rounds=28, davi_steps_per_round=100, alpha=0.50,
    )
    h_davi = C.LearnedHeuristic(m_davi_raw, E_code)

    trap_nodes = np.flatnonzero(np.isin(world['room_id'], world['trap_rooms']))
    if frac_tag == '0.8':
        pairs = PL.sample_pairs_by_L(D_gt, (16, 20), n_per_L=30, seed=seed * 10 + 11, prefer_starts=trap_nodes)
    else:
        pairs = PL.sample_pairs_by_L(D_gt, (12,), n_per_L=50, seed=seed + 404)
    ls = [L for _, _, L in pairs]

    out = {'seed': seed, 'frac': frac_tag, 'selfcheck_edge_stats': sc_stats, 'arms': {}}

    def run_arm(name, bank_use, planner, beta_use, online, persistent=False):
        mb = 12 if online else 0
        pb = set() if persistent else None
        runs = [run_online_replan_episode(
            bank_use, s, {g}, h_davi.precompute_to_goal(g),
            planner=planner, w=1.5, beta=beta_use, tau_cost=tau_cost, c_tt=128,
            max_bumps=mb, persistent_blocked=pb,
        ) for s, g, _ in pairs]
        res = summarize_online(runs, ls)
        if persistent:
            res['final_persistent_nogoods'] = len(pb)
        out['arms'][name] = res

    # Compare offline raw, offline margin, offline selfcheck, offline combined,
    # online bump-replan (episodic & persistent), and combined offline+online!
    for pl in ('wa_star', 'ida_tt'):
        run_arm(f'{pl}_offline_raw', bank_raw, pl, 0.0, online=False)
        run_arm(f'{pl}_offline_margin', bank_raw, pl, beta, online=False)
        run_arm(f'{pl}_offline_selfcheck', bank_sc, pl, 0.0, online=False)
        run_arm(f'{pl}_offline_sc_margin', bank_sc, pl, beta, online=False)
        run_arm(f'{pl}_online_raw_ep', bank_raw, pl, 0.0, online=True, persistent=False)
        run_arm(f'{pl}_online_raw_persist', bank_raw, pl, 0.0, online=True, persistent=True)
        run_arm(f'{pl}_combined_ep', bank_sc, pl, beta, online=True, persistent=False)
        run_arm(f'{pl}_combined_persist', bank_sc, pl, beta, online=True, persistent=True)

    # Also test Q3b (split rooms) and Q4a (intensional goals) with self-checked bank on f=0.8!
    if frac_tag == '0.8':
        quot_sc = C.auto_discover_quotient(v3m, bank_sc, seed=seed)
        rng_sp = np.random.default_rng(seed + 202)
        sp_nodes = np.flatnonzero(np.isin(world['room_id'], list(world['split_rooms'])))
        cand_sp = []
        for L, cnt in ((12, 16), (16, 17), (20, 17)):
            xs, ys = np.where(D_gt == L)
            ixs = np.flatnonzero(np.isin(xs, sp_nodes) | np.isin(ys, sp_nodes))
            for ci in rng_sp.choice(ixs, size=min(cnt, len(ixs)), replace=False):
                cand_sp.append((int(xs[ci]), int(ys[ci]), int(L)))
        sp_ls = [p[2] for p in cand_sp]
        q3b_sp = PL.summarize_runs([C.solve_hierarchical(bank_sc, quot_sc, s, g, allow_backtrack=True) for s, g, _ in cand_sp], sp_ls)
        q3b_gen = PL.summarize_runs([C.solve_hierarchical(bank_sc, quot_sc, s, g, allow_backtrack=True) for s, g, _ in pairs], ls)
        out['q3b_selfcheck'] = {'split_bt': q3b_sp, 'gen_bt': q3b_gen}

        # Q4a intensional goals with self-checked bank + margin + online replan
        rng_q4 = np.random.default_rng(seed + 303)
        Rn = world['Rn']
        pred = (v3m['l_lpm'] > 0).numpy()
        b2 = v3m['b2_lpm'].numpy()
        q4_runs_off, q4_runs_on, q4_ls = [], [], []
        tries = 0
        while len(q4_ls) < 50 and tries < 20000:
            tries += 1
            c_room = int(rng_q4.integers(0, N))
            rm_nodes = np.flatnonzero(Rn[8, c_room])
            c_south = int(rng_q4.choice(rm_nodes))
            c_west = int(rng_q4.choice(rm_nodes))
            gt_g = np.flatnonzero(Rn[8, c_room] & Rn[10, c_south] & Rn[11, c_west])
            if 1 <= len(gt_g) <= 8:
                min_d = D_gt[:, gt_g].min(axis=1)
                ok_s = np.flatnonzero((min_d >= 12) & (min_d <= 16))
                if len(ok_s) > 0:
                    s = int(rng_q4.choice(ok_s))
                    d_room = np.flatnonzero(pred[8, c_room])
                    d_goal = [int(x) for x in d_room if pred[10, c_south, x] and pred[11, c_west, x]]
                    gset_gt = set(gt_g.tolist())
                    q4_ls.append(int(min_d[s]))
                    if d_goal:
                        hf_set = h_davi.precompute_to_goal_set(d_goal)
                        r_off = run_online_replan_episode(bank_sc, s, gset_gt, hf_set, planner='ida_tt',
                                                          w=1.5, beta=beta, tau_cost=tau_cost, c_tt=64, max_bumps=0, multi_goal=True)
                        r_on = run_online_replan_episode(bank_sc, s, gset_gt, hf_set, planner='ida_tt',
                                                         w=1.5, beta=beta, tau_cost=tau_cost, c_tt=64, max_bumps=12, multi_goal=True)
                    else:
                        r_off = r_on = {'reached_valid': False, 'first_try_valid': False, 'bumps': 0, 'replans': 0,
                                        'exec_len': -1, 'expansions': 0, 'checks': 0, 'h_evals': 0, 'peak_entries': 1, 'nogoods_size': 0}
                    q4_runs_off.append(r_off)
                    q4_runs_on.append(r_on)
        out['q4a_selfcheck'] = {
            'offline_sc_margin': summarize_online(q4_runs_off, q4_ls),
            'online_combined': summarize_online(q4_runs_on, q4_ls),
        }
    return out


def eval_d512_raw_recovery(seed, tau_cost=3.0, beta=4.0):
    v6 = T1BC.load_v6_f08_seed(seed)
    E_code, val_np, v2e_np = v6['E_code'], v6['val'], v6['val_to_id']
    bank_raw_all, base_idx, _, pnet_raw, _ = C.build_w2a_opbank(
        'D512', seed, E_code, v2e_np, val_np, inv_check=False, min_margin=0.0, steps=1200
    )
    bank_raw = bank_raw_all.subset(base_idx, name='D512_raw_base')
    D_gt = bank_raw.apsp_gt()
    _, m_davi_raw, _ = C.train_d_hat_her_and_davi(
        bank_raw, seed + 25, n_walks=1800, walk_len=36, tau_margin=2.5,
        her_steps=500, davi_rounds=26, davi_steps_per_round=100, alpha=0.50,
    )
    h_davi = C.LearnedHeuristic(m_davi_raw, E_code)
    pairs = PL.sample_pairs_by_L(D_gt, (12,), n_per_L=50, seed=seed + 91)
    ls = [L for _, _, L in pairs]

    out = {'seed': seed, 'raw_step_acc': pnet_raw['raw_gen_step_acc'], 'arms': {}}
    for pl in ('wa_star', 'ida_tt'):
        for name, b_use, online, persist in (
            (f'{pl}_offline_raw', 0.0, False, False),
            (f'{pl}_offline_margin', beta, False, False),
            (f'{pl}_online_raw_ep', 0.0, True, False),
            (f'{pl}_online_raw_persist', 0.0, True, True),
            (f'{pl}_combined_ep', beta, True, False),
            (f'{pl}_combined_persist', beta, True, True),
        ):
            mb = 12 if online else 0
            pb = set() if persist else None
            runs = [run_online_replan_episode(
                bank_raw, s, {g}, h_davi.precompute_to_goal(g),
                planner=pl, w=1.5, beta=b_use, tau_cost=tau_cost, c_tt=64,
                max_bumps=mb, persistent_blocked=pb,
            ) for s, g, _ in pairs]
            res = summarize_online(runs, ls)
            if persist:
                res['final_persistent_nogoods'] = len(pb)
            out['arms'][name] = res
    return out


def main():
    torch.set_num_threads(4)
    t0, c0 = time.perf_counter(), time.process_time()
    print('=== Track 1b Targeted Recovery Follow-up (Offline Self-Checks + Online Bump-and-Replan) ===', flush=True)

    # 1. Pilot seed 520 sanity check / calibration (f=0.8)
    ck520 = MI.ROOT / 'runs' / 'memory-interface-v6-track1b-pilot' / 'states' / 'rooms-f0.8-s520.pt'
    p520 = eval_w1_recovery(520, ck520, frac_tag='0.8', tau_cost=5.0, beta=4.0)
    print(f'\n[Pilot s520 f=0.8] selfcheck edges: {p520["selfcheck_edge_stats"]}', flush=True)
    for k in ('wa_star_offline_raw', 'wa_star_offline_selfcheck', 'wa_star_online_raw_ep', 'wa_star_combined_persist',
              'ida_tt_offline_raw', 'ida_tt_offline_selfcheck', 'ida_tt_online_raw_ep', 'ida_tt_combined_persist'):
        v = p520['arms'][k]
        print(f'  {k:28s}: first={v["first_try_valid"]:.3f} final={v["final_reached_valid"]:.3f} '
              f'bumps={v["mean_bumps"]:.3f} chk={v["mean_checks"]:6.1f} L/L*={v["mean_exec_L_ratio"] or 0:.3f}', flush=True)

    # 2. W1 f=0.8 across saved confirmation seeds 561-565
    w1_08 = {}
    for s in W1_SEEDS:
        ck = T1BC.STATE_DIR / f'rooms-f0.8-s{s}.pt'
        w1_08[f's{s}'] = eval_w1_recovery(s, ck, frac_tag='0.8', tau_cost=5.0, beta=4.0)
        sc = w1_08[f's{s}']['selfcheck_edge_stats']
        print(f'  [W1 f=0.8 s{s}] selfcheck kept_fp={sc["kept_fp"]} rej_fp={sc["rej_fp"]} rej_tp={sc["rej_tp"]} | '
              f'WA* raw={w1_08[f"s{s}"]["arms"]["wa_star_offline_raw"]["final_reached_valid"]:.3f} -> '
              f'sc={w1_08[f"s{s}"]["arms"]["wa_star_offline_selfcheck"]["final_reached_valid"]:.3f} -> '
              f'comb_ep={w1_08[f"s{s}"]["arms"]["wa_star_combined_ep"]["final_reached_valid"]:.3f}(bumps={w1_08[f"s{s}"]["arms"]["wa_star_combined_ep"]["mean_bumps"]:.3f}) | '
              f'IDA raw={w1_08[f"s{s}"]["arms"]["ida_tt_offline_raw"]["final_reached_valid"]:.3f} -> '
              f'comb_ep={w1_08[f"s{s}"]["arms"]["ida_tt_combined_ep"]["final_reached_valid"]:.3f}', flush=True)

    # 3. W1 f=0.20 across saved seeds 561-563
    w1_20 = {}
    for s in W1_LOW_SEEDS:
        ck = T1BC.STATE_DIR / f'rooms-f0.2-s{s}.pt'
        w1_20[f's{s}'] = eval_w1_recovery(s, ck, frac_tag='0.2', tau_cost=5.0, beta=8.0)
        sc = w1_20[f's{s}']['selfcheck_edge_stats']
        print(f'  [W1 f=0.2 s{s}] selfcheck kept_fp={sc["kept_fp"]} rej_fp={sc["rej_fp"]} rej_tp={sc["rej_tp"]} | '
              f'WA* raw={w1_20[f"s{s}"]["arms"]["wa_star_offline_raw"]["final_reached_valid"]:.3f} -> '
              f'online_ep={w1_20[f"s{s}"]["arms"]["wa_star_online_raw_ep"]["final_reached_valid"]:.3f}(bumps={w1_20[f"s{s}"]["arms"]["wa_star_online_raw_ep"]["mean_bumps"]:.2f}) -> '
              f'comb_ep={w1_20[f"s{s}"]["arms"]["wa_star_combined_ep"]["final_reached_valid"]:.3f}(bumps={w1_20[f"s{s}"]["arms"]["wa_star_combined_ep"]["mean_bumps"]:.2f})', flush=True)

    # 4. W2a D512 raw across saved seeds 556-560
    d512_raw = {}
    for s in W2_SEEDS:
        d512_raw[f's{s}'] = eval_d512_raw_recovery(s, tau_cost=3.0, beta=4.0)
        a = d512_raw[f's{s}']['arms']
        print(f'  [D512 raw s{s}] WA* raw={a["wa_star_offline_raw"]["final_reached_valid"]:.3f} -> '
              f'online_ep={a["wa_star_online_raw_ep"]["final_reached_valid"]:.3f}(bumps={a["wa_star_online_raw_ep"]["mean_bumps"]:.2f}) -> '
              f'comb_ep={a["wa_star_combined_ep"]["final_reached_valid"]:.3f}(bumps={a["wa_star_combined_ep"]["mean_bumps"]:.2f}) | '
              f'IDA comb_ep={a["ida_tt_combined_ep"]["final_reached_valid"]:.3f}(bumps={a["ida_tt_combined_ep"]["mean_bumps"]:.2f})', flush=True)

    # Aggregate 5-seed / 3-seed means
    def agg_arms(per_seed):
        keys = list(next(iter(per_seed.values()))['arms'].keys())
        out_a = {}
        for k in keys:
            vs = [v['arms'][k] for v in per_seed.values()]
            out_a[k] = {
                'first_try_valid': float(np.mean([x['first_try_valid'] for x in vs])),
                'final_reached_valid': float(np.mean([x['final_reached_valid'] for x in vs])),
                'mean_bumps': float(np.mean([x['mean_bumps'] for x in vs])),
                'mean_checks': float(np.mean([x['mean_checks'] for x in vs])),
                'mean_peak_entries': float(np.mean([x['mean_peak_entries'] for x in vs])),
                'mean_exec_L_ratio': float(np.mean([x['mean_exec_L_ratio'] for x in vs if x['mean_exec_L_ratio'] is not None])),
            }
        return out_a

    agg = {
        'w1_f08_5seed': agg_arms(w1_08),
        'w1_f08_q3b_selfcheck': {
            'split_bt_valid': float(np.mean([v['q3b_selfcheck']['split_bt']['valid_rate'] for v in w1_08.values()])),
            'gen_bt_valid': float(np.mean([v['q3b_selfcheck']['gen_bt']['valid_rate'] for v in w1_08.values()])),
            'split_bt_L': float(np.mean([v['q3b_selfcheck']['split_bt']['mean_L_ratio'] for v in w1_08.values()])),
        },
        'w1_f08_q4a_selfcheck': {
            'offline_sc_margin_valid': float(np.mean([v['q4a_selfcheck']['offline_sc_margin']['final_reached_valid'] for v in w1_08.values()])),
            'online_combined_valid': float(np.mean([v['q4a_selfcheck']['online_combined']['final_reached_valid'] for v in w1_08.values()])),
            'online_combined_bumps': float(np.mean([v['q4a_selfcheck']['online_combined']['mean_bumps'] for v in w1_08.values()])),
        },
        'w1_f020_3seed': agg_arms(w1_20),
        'd512_raw_5seed': agg_arms(d512_raw),
    }

    print('\n================ SUMMARY (MACRO MEANS) ================', flush=True)
    for sec in ('w1_f08_5seed', 'w1_f020_3seed', 'd512_raw_5seed'):
        print(f'\n--- {sec} ---', flush=True)
        for k, v in agg[sec].items():
            print(f'  {k:28s}: first={v["first_try_valid"]:.3f} final={v["final_reached_valid"]:.3f} '
                  f'bumps={v["mean_bumps"]:.3f} chk={v["mean_checks"]:7.1f} L/L*={v["mean_exec_L_ratio"]:.3f} mem={v["mean_peak_entries"]:5.1f}', flush=True)
    print(f'\nW1 f=0.8 Q3b selfcheck: {agg["w1_f08_q3b_selfcheck"]}', flush=True)
    print(f'W1 f=0.8 Q4a selfcheck: {agg["w1_f08_q4a_selfcheck"]}', flush=True)

    sci = {
        'study': NAME, 'note': 'Targeted ablative follow-up on saved Track 1b checkpoints (NOT independent fresh-seed confirmation)',
        'pilot_s520': p520, 'agg': agg,
        'w1_f08_per_seed': w1_08, 'w1_f020_per_seed': w1_20, 'd512_raw_per_seed': d512_raw,
    }
    sci_path = Path(str(REPORT) + '.json.gz')
    sci_bytes = json.dumps(sci, indent=2, sort_keys=True).encode('utf-8')
    sci_sha = hashlib.sha256(sci_bytes).hexdigest()
    sci_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(sci_path, 'wb', mtime=0) as f:
        f.write(sci_bytes)

    ru = resource.getrusage(resource.RUSAGE_SELF)
    runtime = {
        'study': NAME, 'command': ' '.join(sys.argv),
        'script_sha256': T1BC.sha256_file(__file__), 'scientific_json_sha256': sci_sha,
        **P.git_info(),
        'environment': {
            'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
            'platform': platform.platform(), 'cpu_threads': torch.get_num_threads(), 'device': 'cpu',
        },
        'timing': {'total_wall_seconds': time.perf_counter() - t0, 'total_cpu_seconds': time.process_time() - c0},
        'max_rss_kb': ru.ru_maxrss,
    }
    rt_path = Path(str(REPORT) + '-runtime.json')
    rt_path.write_text(json.dumps(runtime, indent=2, sort_keys=True))
    print(f'\nSaved {sci_path} (sha={sci_sha[:12]}) and {rt_path} ({runtime["timing"]["total_wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
