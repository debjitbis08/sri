from experiments.k4_gate_trace_diag import _fixtures, _ctl
from experiments import phase_k4_gates as G
from src.phase_k4_core import planner as PL
import numpy as np

_, _, blob, sch = _fixtures()
ag = G._agent(791)
ag.import_persistent_state(blob)
G._run_ep(ag, G._gen_r3a_fast(np.random.default_rng([791, 861]), sch["R3a"]))
w = G._gen_r3a_fast(np.random.default_rng([791, 861]), sch["R3a"])
ag.begin_episode()
for t in range(8):
    raw = ag.select(w.observe())
    ctx = ag.ctx
    print(t, _ctl(ag), raw, w.canon_of_raw(raw), ag.plan_info.tolist())
    if t in (0, 4):
        print("slots", ctx.ne, ag.act_e, "protos", ag.ent_proto)
        print("coupled rows", list(zip(ctx.cp_a, ctx.cp_k, ctx.cp_kc, ctx.cp_tgt, ctx.cp_new)))
        print("veto", np.where(ctx.ix_veto[:, :, 0]), np.where(ctx.ix_veto[:, :, 7]))
        print("effects", [(a, k, int(ctx.ix_type[a,k]), int(ctx.ix_new[a,k])) for a,k in zip(*np.where(ctx.ix_type))])
        print("optimistic on key protos", [(a, k, ag._ctx_opt(ctx).ix_ok[a,k,0]) for a,k in zip(*np.where(ctx.ix_type))])
        pb = ag.brtdp; print("root", pb.best_option())
        print("planner attrs", [k for k in vars(ag) if "brtdp" in k or "planner" in k])
        for i in range(pb.n_node):
            print("node", i, "carried", pb.car[i], "protos", pb.es[i, :ctx.ne], "interval", pb.L[i], pb.U[i], "complete", pb.complete[i], "trunc", pb.u_trunc[i]); b, n = int(pb.o_base[i]), int(pb.o_n[i]); print("options", [(int(pb.o_kind[o]), int(pb.o_first[o]), tuple(pb.o_child[o]), tuple(pb.o_p[o]), pb._q_bounds(o)) for o in range(b, b + n)])
    w.step(w.canon_of_raw(raw))
    ag.observe(w.observe())
