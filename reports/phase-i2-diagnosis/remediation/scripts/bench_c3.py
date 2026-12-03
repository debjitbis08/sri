import sys
from experiments.phase_i2_curricula import build_c3_stages, build_c3_incompat_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig

seed = int(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "full"

cfg_kw = {"seed": seed}
if mode == "incompat":
    sources, target = build_c3_incompat_stages()
else:
    sources, target = build_c3_stages()
if mode == "no_cf":
    cfg_kw["use_counterfactual_pruning"] = False
elif mode == "bwd_slice":
    cfg_kw["use_backward_relevance_slicing"] = True
    cfg_kw["use_counterfactual_pruning"] = False
elif mode == "flat":
    cfg_kw["enable_hierarchical_inversion"] = False
elif mode == "fixed_i1":
    cfg_kw["fixed_skill_families_i1"] = True
elif mode == "interp":
    cfg_kw["use_bytecode_vm"] = False

ag = PhaseI2CoreAgent(PhaseI2CoreConfig(**cfg_kw))
s_res = []
for st in sources:
    r = run_stage(ag, st, seed)
    s_res.append(f"{st.name}:{r['late_solve_rate']:.2f}")
rt = run_stage(ag, target, seed)
st_d = ag.collect_stats()
vc = st_d["vocab_counts"]
print(
    f"seed={seed} mode={mode:10s} | {' '.join(s_res)} | "
    f"T: early={rt['early_aulc_1_6']:.2f} late={rt['late_solve_rate']:.2f} "
    f"exp={rt['mean_expansions_per_solved']:.1f} p50={st_d['p50_latency_ms']:.2f}ms "
    f"hdag={vc['hierarchical_dag_admitted']} huses={st_d['constructor_stats'].get('hierarchical_uses', 0)} "
    f"ast={vc['total_library_ast_nodes']} ep={rt['ep_solved']}",
    flush=True,
)
