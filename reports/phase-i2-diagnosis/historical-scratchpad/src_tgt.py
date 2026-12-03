import sys
from collections import Counter
import experiments.phase_i2_curricula as cur
from experiments.phase_i2_curricula import build_c3_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
W = cur.AlchemicalVaultWorld
N = {0:"L",1:"R",2:"F",3:"P",4:"C",5:"D",6:"T",7:"I"}
seed = int(sys.argv[1])
ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
st = {"ep": -1, "seq": [], "tags": [], "on": False, "tag": None}
ex = ag.explorer; pl = ag.planner
o_ex = ex.select_exploration_action; o_plan = pl.plan
def sx(*a, **k):
    st["tag"] = "t" if (ag.latents.active_trial is not None and not ag.latents.active_trial.sealed) else "x"
    return o_ex(*a, **k)
def sp(*a, **k):
    r = o_plan(*a, **k); st["plan"] = r; return r
ex.select_exploration_action = sx; pl.plan = sp
o_sel = ag.select_action
def sel(state, **k):
    st["tag"] = "c"; st["plan"] = None
    a = o_sel(state, **k)
    if st["tag"] == "c" and st["plan"]: st["tag"] = "p" + ("M" if ag._ep_last_used_prog_ids else "")
    if st["on"]: st["tags"].append(st["tag"])
    return a
ag.select_action = sel
o_reset = W.reset
def reset(self, ep_seed=None):
    if st["on"] and st["ep"] >= 0:
        print(f"ep{st['ep']} tr={self.transmuted} src={dict(Counter(x.split('/')[1] for x in st['seq']))}", flush=True)
        print("  ", " ".join(st["seq"]), flush=True)
    if st["on"]: st["ep"] += 1
    st["seq"] = []; st["tags"] = []
    return o_reset(self, ep_seed)
o_step = W.step
def step(self, a):
    r = o_step(self, a)
    if st["on"]: st["seq"].append(N[a.act_id] + "/" + st["tags"][len(st["seq"])])
    return r
W.step = step
W.reset = reset
sources, target = build_c3_stages()
for s in sources: run_stage(ag, s, seed)
st["on"] = True
r = run_stage(ag, target, seed); print(r["ep_solved"])
