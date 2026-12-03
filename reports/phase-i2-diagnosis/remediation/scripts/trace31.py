import sys, json
from experiments.phase_i2_curricula import build_c3_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
seed=int(sys.argv[1])
ag=PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
src,tgt=build_c3_stages()
for st in src: run_stage(ag,st,seed)
old=ag.episode_reset; ep=[0]
def reset():
    L=ag.latents
    sp=[(ls,s.name,s.gated_target_sig,s.setter_target_sig,s.provisional,s.episodes_unconfirmed) for ls,s in L.specs.items() if s.scope_id==L._cur_ep_scope]
    print('EP',ep[0],'specs',sp,'tried',sorted(map(str,L._tried_motif_setters.get(L._cur_ep_scope,()))),'stats',{k:v for k,v in L.stats.items() if v}, flush=True)
    ep[0]+=1
    return old()
ag.episode_reset=reset
r=run_stage(ag,tgt,seed); print(r['ep_solved'])
