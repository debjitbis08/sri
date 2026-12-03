import sys
from experiments.phase_i2_curricula import build_c1_stages, build_c2_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
seed = int(sys.argv[1]); which = sys.argv[2]
if which == "C1": src, tgt = build_c1_stages()
elif which == "C1r": src, tgt = build_c1_stages(recycled_ids=True)
else: src, tgt = build_c2_stages()
ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed, sleep_on_episode_timeout=(sys.argv[3]=="1")))
out = [f"{s.name}:{run_stage(ag, s, seed)['late_solve_rate']:.2f}" for s in src]
r = run_stage(ag, tgt, seed)
print(f"{which} seed={seed} | {' '.join(out)} | T early={r['early_aulc_1_6']:.2f} late={r['late_solve_rate']:.2f} exp={r['mean_expansions_per_solved']:.1f} ep={r['ep_solved']}", flush=True)
