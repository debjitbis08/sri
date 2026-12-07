"""Read-only development diagnostic on gate seed 791 (no core or gate edits; seeds 801-810 untouched).

Rebuilds four startup-gate fixtures exactly as experiments/phase_k4_gates.py does and traces them:
  1. G-K4-2 open_bypass Step 0: bank / hypothesis-model inputs and the full root option table, plus steps 0-2.
  2. G-K4-1 domain_b (first 30 steps) and domain_a_post (first 25 steps), bank before vs after domain_b.
  3. G-K4-3 R3a episodes 1 and 2 from r1a_blob.
  4. G-K4-5 S2: kinematics after S1 teaching, probes of trials 0-2, per-step trace of trial 0 through step 35.
The Step-0 option table recomputes the root KinWave with the pure function PB.kinwave on the agent's own context.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from experiments import phase_k2_worlds as K2W
from experiments import phase_k3_contract as K3R
from experiments import phase_k3_worlds as WD
from experiments import phase_k4_gates as G
from experiments import phase_k4_step_a as STEPA
from src.phase_k4_core import analogy as AN
from src.phase_k4_core import api as API
from src.phase_k4_core import planner_brtdp as PB

SEED = 791
KIND = ("GOAL", "NAV", "WAIT", "PUSH", "DROP", "IX")
np.set_printoptions(precision=3, suppress=True, linewidth=200)


def _ctl(ag) -> str:
    return STEPA.CT_NAMES[int(ag.ctl)] if 0 <= int(ag.ctl) < len(STEPA.CT_NAMES) else str(int(ag.ctl))


def _canon_of_idx(ag, w, a: int) -> int:
    p = ag.pre[3] if ag.pre is not None else None
    if p is None or not (0 <= a < p.raw_acts.size):
        return -1
    return int(w.canon_of_raw(int(p.raw_acts[a])))


def _bank(ag, tag: str) -> None:
    b = ag.bank
    r = b.count()
    print(f"  [{tag}] bank.count={r}")
    if r:
        print(f"  [{tag}] beta_hat=\n{b.beta_hat()}")
        print(f"  [{tag}] C_k[:,:,0]=\n{b.C_k[:r, :r, 0]}")
        print(f"  [{tag}] C_n[:,:,0]=\n{b.C_n[:r, :r, 0]}")


def _ix_type(ag, tag: str) -> None:
    ctx = ag.ctx
    if ctx is None:
        print(f"  [{tag}] ctx None")
        return
    nz = np.argwhere(ctx.ix_type[: ctx.na] != 0)
    print(f"  [{tag}] ix_type nonzero (a, kp, type): {[(int(a), int(k), int(ctx.ix_type[a, k])) for a, k in nz]}")


def _grid_step(ag, w) -> str:
    return (f"ctl={_ctl(ag)} canon={-9} pos={list(map(int, w.pos))} ori={int(w.ori)} carry={int(w.carry)} "
            f"plan={np.round(ag.plan_info[:6], 3).tolist()}")


# ------------------------------------------------------------------------------------------------ fixtures
def _fixtures():
    ag_s1 = G._agent(SEED)
    G._teach_s1(ag_s1, SEED)
    s1_blob = ag_s1.export_persistent_state()
    sc_a = WD.make_gschema(np.random.default_rng([SEED, 101]), n_dist=0, opaque_frame=False)
    for t in range(3):
        w_a = G._two_room_fast(sc_a, np.random.default_rng([SEED, 102, t]), max_steps=64)
        K3R._her_trajectory(ag_s1, w_a, np.random.default_rng([SEED, 103, t]), True, 64)
    her_blob = ag_s1.export_persistent_state()
    sch = WD.stage_schemas(SEED)
    ag_r1a = G._agent(SEED)
    ag_r1a.import_persistent_state(s1_blob)
    for ep in (0, 1, 2, 4):
        rep = G._run_ep(ag_r1a, G._episode_world_fast(SEED, "R1a", ep, sch))
        print(f"  [r1a ep {ep}] solved={rep['solved']} steps={rep['steps']} first_plan={rep['first_plan_info']}")
    r1a_blob = ag_r1a.export_persistent_state()
    return her_blob, sc_a, r1a_blob, sch


# ------------------------------------------------------------------------------------------------ 1. G-K4-2
def trace_open_bypass(her_blob: bytes, sc_a) -> None:
    print("\n=== 1. G-K4-2 open_bypass ===")
    ag = G._agent(SEED)
    ag.import_persistent_state(her_blob)
    G._run_ep(ag, G._two_room_fast(sc_a, np.random.default_rng([SEED, 104]), max_steps=48))
    w = K3R._bypass_world(sc_a, True, np.random.default_rng([SEED, 841, 1]))
    print(f"  start pos={list(map(int, w.pos))} ori={int(w.ori)} optimal={int(w.optimal)} goal={w.lay.goal}")
    ag.begin_episode()
    for t in range(3):
        raw = ag.select(w.observe())
        a_idx = int(ag.pre[2])
        canon = int(w.canon_of_raw(raw))
        if t == 0:
            ctx = ag.ctx
            r = ag.bank.count()
            hm = ag._hyp_model(ctx)
            print(f"  beta_hat=\n{ag.bank.beta_hat()}")
            print(f"  C_k[:r,:r,0]=\n{ag.bank.C_k[:r, :r, 0]}\n  C_n[:r,:r,0]=\n{ag.bank.C_n[:r, :r, 0]}")
            print(f"  hm.needs_unlock={hm.needs_unlock}\n  hm.p_act=\n{hm.p_act}")
            pb = ag.brtdp
            nd = ag.pre[1]
            h0 = int(ag.plan_info[7])
            wv = PB.kinwave(ctx, ag._ctx_opt(ctx), nd, h0, bool(ag.cfg.use_override), cap=pb.kw_cap)
            qL, qU = pb.root_q()
            b = int(pb.o_base[0])
            print(f"  root: n_opt={int(pb.o_n[0])} certified={bool(pb.certified)} best={pb.best} h0={h0} "
                  f"wave.n_opt={wv.n_opt} wave.complete={wv.complete}")
            used = np.zeros(wv.n_opt, dtype=bool)
            print("  (o, kind, first_a, canon_first, opt_a, canon_opt_a, kp, kc1, mech, nout, p, tau, QL, QU)")
            for k in range(int(pb.o_n[0])):
                o = b + k
                kind, first = int(pb.o_kind[o]), int(pb.o_first[o])
                tau0 = int(pb.o_tau[o, 0])
                m = [j for j in range(wv.n_opt) if not used[j] and int(wv.kind[j]) == kind
                     and int(wv.first[j]) == first and int(wv.tau[j]) == tau0]
                j = m[0] if m else -1
                if j >= 0:
                    used[j] = True
                oa = int(wv.a[j]) if j >= 0 else -1
                row = (k, KIND[kind], first, _canon_of_idx(ag, w, first), oa, _canon_of_idx(ag, w, oa) if oa >= 0 else -1,
                       int(wv.kp[j]) if j >= 0 else -9, int(wv.kc1[j]) if j >= 0 else -9,
                       int(wv.mech[j]) if j >= 0 else -9, int(pb.o_nout[o]),
                       [round(float(x), 4) for x in pb.o_p[o, : int(pb.o_nout[o])]],
                       [int(x) for x in pb.o_tau[o, : int(pb.o_nout[o])]], round(float(qL[k]), 4), round(float(qU[k]), 4))
                print("   ", row)
        print(f"  step {t}: ctl={_ctl(ag)} a_idx={a_idx} canon={canon} pos={list(map(int, w.pos))} ori={int(w.ori)} "
              f"carry={int(w.carry)} plan={np.round(ag.plan_info[:6], 3).tolist()}")
        w.step(canon)
        ag.observe(w.observe())
    ag.end_episode()


# ------------------------------------------------------------------------------------------------ 2. G-K4-1
def trace_domain_b(her_blob: bytes, sc_a) -> None:
    print("\n=== 2. G-K4-1 domain_b / domain_a_post ===")
    ag = G._agent(SEED)
    ag.import_persistent_state(her_blob)
    G._run_ep(ag, G._two_room_fast(sc_a, np.random.default_rng([SEED, 104]), max_steps=48))
    e_before = ag.bank.e_star[: ag.bank.count()].copy()
    _bank(ag, "before domain_b")
    sc_b = WD.make_gschema(np.random.default_rng([SEED, 201]), n_dist=2, opaque_frame=False)
    w_b = G._two_room_fast(sc_b, np.random.default_rng([SEED, 202]), max_steps=128)
    xw, yd = w_b.lay.w // 2, int(w_b.doors[0].pos[1])
    sx, sy = int(w_b.pos[0]), int(w_b.pos[1])
    left = [(x, y) for (x, y) in WD._free(w_b.lay, set()) if x < xw and (x, y) != (sx, sy) and (x, y) != (xw - 1, yd)]
    far = [c for c in left if abs(c[0] - sx) + abs(c[1] - sy) >= 2]
    pool = far if len(far) >= 3 else left
    pool.sort(key=lambda c: (abs(c[0] - (xw - 1)) + abs(c[1] - yd), c))
    key_cell, obj_cell, ball_cell = pool[-1], pool[0], pool[1]
    w_b.items[0].pos, w_b.items[1].pos = key_cell, ball_cell
    w_b.lay.items = list(w_b.items)
    w_b.objs = [WD.Obj(0, 0, obj_cell)]
    w_b.lay.objs = list(w_b.objs)
    w_b.max_steps = 128
    deceptive = (int(sc_a.k_kind), int(sc_a.kinds["key"]))
    base_obs = w_b.observe

    def obs_b() -> WD.Obs:
        o = base_obs()
        hit = np.flatnonzero((o.cont[:, 1] > 0.5) & (np.rint(o.cont[:, 2]) == obj_cell[0])
                             & (np.rint(o.cont[:, 3]) == obj_cell[1]))
        if hit.size == 0:
            return o
        row = np.array([[int(o.cont[int(hit[0]), 0]), deceptive[0], deceptive[1]]], dtype=np.int64)
        disc = np.concatenate([o.disc, row], axis=0)
        return dataclasses.replace(o, disc=disc[np.lexsort((disc[:, 2], disc[:, 1], disc[:, 0]))])

    print(f"  domain_b: start={[sx, sy]} key={key_cell} ball={ball_cell} lookalike={obj_cell} door={w_b.doors[0].pos} "
          f"door_state={w_b.doors[0].state} goal={w_b.lay.goal}")
    ag.begin_episode()
    t = 0
    while not w_b.done():
        raw = ag.select(obs_b())
        canon = int(w_b.canon_of_raw(raw))
        if t == 0:
            s_b = int(ag.scope)
            print(f"  s_b={s_b} _has_ix_prior(s_b)={ag._has_ix_prior(s_b)}")
            _ix_type(ag, "domain_b step 0")
        if t < 128:
            print(f"   t={t} ctl={_ctl(ag)} a_idx={int(ag.pre[2])} canon={canon} pos={list(map(int, w_b.pos))} ori={int(w_b.ori)} "
                  f"carry={int(w_b.carry)} door={w_b.doors[0].state} plan={np.round(ag.plan_info[:6], 3).tolist()}")
        w_b.step(canon)
        ag.observe(obs_b())
        t += 1
    _ix_type(ag, "domain_b end")
    print(f"  domain_b solved={int(w_b.solved())} steps={int(w_b.steps)} door_state={w_b.doors[0].state} "
          f"pickups={int(getattr(w_b, 'pickups', 0))}")
    ag.end_episode()
    r = ag.bank.count()
    _bank(ag, "after domain_b")
    n0 = e_before.shape[0]
    print(f"  max |e_star change| over the {n0} pre-existing concepts = "
          f"{float(np.max(np.abs(ag.bank.e_star[:n0] - e_before))) if n0 else 0.0}; e_star rows now {r}")
    w_a = G._two_room_fast(sc_a, np.random.default_rng([SEED, 105]), max_steps=64)
    print(f"  domain_a_post: start={list(map(int, w_a.pos))} key={w_a.items[0].pos if w_a.items else None} "
          f"door={w_a.doors[0].pos} door_state={w_a.doors[0].state} goal={w_a.lay.goal}")
    ag.begin_episode()
    t = 0
    while not w_a.done():
        raw = ag.select(w_a.observe())
        canon = int(w_a.canon_of_raw(raw))
        if t == 0:
            print(f"  s_a={int(ag.scope)} _has_ix_prior={ag._has_ix_prior(int(ag.scope))}")
            _ix_type(ag, "domain_a_post step 0")
        if t < 25:
            print(f"   t={t} ctl={_ctl(ag)} canon={canon} pos={list(map(int, w_a.pos))} ori={int(w_a.ori)} "
                  f"carry={int(w_a.carry)} plan={np.round(ag.plan_info[:6], 3).tolist()}")
        w_a.step(canon)
        ag.observe(w_a.observe())
        t += 1
    print(f"  domain_a_post solved={int(w_a.solved())} steps={int(w_a.steps)} door_state={w_a.doors[0].state}")
    ag.end_episode()


# ------------------------------------------------------------------------------------------------ 3. G-K4-3
def _r3a_episode(ag, w, tag: str) -> None:
    print(f"  {tag}: start={list(map(int, w.pos))} keys={[it.pos for it in w.items]} "
          f"doors={[(d.pos, d.state) for d in w.doors]} goal={w.lay.goal}")
    ag.begin_episode()
    t = 0
    while not w.done():
        raw = ag.select(w.observe())
        canon = int(w.canon_of_raw(raw))
        if t == 0:
            s = int(ag.scope)
            print(f"  s_r3a={s} _has_ix_prior={ag._has_ix_prior(s)}")
            _ix_type(ag, f"{tag} step 0")
            r_n = ag.bank.count()
            for kp in range(1, ag.ana.n_protos):
                eb = ag.ana.expected_beta(kp, ag.bank)
                print(f"    proto {kp}: gamma={ag.ana.gamma[kp]} vis_prior={np.round(ag.ana.vis_prior[kp, :r_n], 3).tolist()} "
                      f"phi_post={np.round(ag.ana.phi_post[kp, :r_n], 3).tolist()} eb_acq_mut={np.round(eb[[AN.B_ACQ, AN.B_MUT]], 3).tolist()}")
        print(f"   t={t} ctl={_ctl(ag)} canon={canon} pos={list(map(int, w.pos))} ori={int(w.ori)} carry={int(w.carry)} "
              f"doors={[int(d.state) for d in w.doors]} plan={np.round(ag.plan_info[:6], 3).tolist()}")
        w.step(canon)
        ag.observe(w.observe())
        t += 1
    print(f"  {tag}: solved={int(w.solved())} steps={int(w.steps)} doors={[int(d.state) for d in w.doors]}")
    ag.end_episode()


def trace_r3a(r1a_blob: bytes, sch) -> None:
    print("\n=== 3. G-K4-3 R3a ===")
    ag = G._agent(SEED)
    ag.import_persistent_state(r1a_blob)
    _bank(ag, "r1a_blob")
    _r3a_episode(ag, G._gen_r3a_fast(np.random.default_rng([SEED, 861]), sch["R3a"]), "Ep1")
    _r3a_episode(ag, G._gen_r3a_fast(np.random.default_rng([SEED, 861]), sch["R3a"]), "Ep2")


# ------------------------------------------------------------------------------------------------ 4. G-K4-5 S2
def trace_s2() -> None:
    print("\n=== 4. G-K4-5 S2 ===")
    ag = G._agent(SEED)
    G._teach_s1(ag, SEED, 501)
    print(f"  after _teach_s1: kin.c_n[0]={int(ag.kin.c_n[0])} c_meta[0]={ag.kin.c_meta[0].tolist()}")
    for trial in range(3):
        sch_s2 = K2W.make_schema(np.random.default_rng([SEED, 502, trial]), n_act=8, opaque_frame=True, distractors=True)
        w = WD.Spatial(K2W.gen_s2(np.random.default_rng([SEED, 503, trial]), sch_s2, 4.0))
        ag.begin_episode()
        probes = []
        t = 0
        while not w.done():
            n_pr = int(ag.ep[API.EP_PROBES])
            raw = ag.select(w.observe())
            a_idx = int(ag.pre[2]) if ag.pre is not None else -1
            canon = int(w.canon_of_raw(raw))
            if int(ag.ep[API.EP_PROBES]) > n_pr:
                probes.append((t, a_idx, canon))
            if trial == 0 and t <= 35:
                s = int(ag.scope)
                ds = ag.ctx.disp_set[:, : max(int(ag.ctx.d), 1)] if ag.ctx is not None else np.zeros((0, 1))
                rank = int(np.linalg.matrix_rank(ds)) if ds.shape[0] else 0
                print(f"   t={t} ctl={_ctl(ag)} a_idx={a_idx} canon={canon} pos={getattr(w, 'pos', None)} "
                      f"ori={getattr(w, 'ori', None)} hyp_n={int(ag.kin.hyp_n[s]) if s >= 0 else -1} disp_rank={rank} "
                      f"plan={np.round(ag.plan_info[:6], 3).tolist()}")
            w.step(canon)
            ag.observe(w.observe())
            t += 1
        s = int(ag.scope)
        cols = [int(ag.kin.hA[s, 0, a]) if s >= 0 and 0 <= a < ag.kin.hA.shape[2] else -9 for (_, a, _) in probes]
        print(f"  trial {trial}: solved={int(w.solved())} steps={t} hyp_n={int(ag.kin.hyp_n[s]) if s >= 0 else -1} "
              f"(NULL={API.NULL})")
        print(f"   probes (step, a_idx, canon, end_hA_col): {[(st, a, c, col) for (st, a, c), col in zip(probes, cols)]}")
        ag.end_episode()


def main() -> None:
    her_blob, sc_a, r1a_blob, sch = _fixtures()
    trace_open_bypass(her_blob, sc_a)
    trace_domain_b(her_blob, sc_a)
    trace_r3a(r1a_blob, sch)
    trace_s2()


if __name__ == "__main__":
    main()
