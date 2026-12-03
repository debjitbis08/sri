import sys
from collections import Counter
import experiments.phase_i2_curricula as cur
from experiments.phase_i2_curricula import build_c3_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
W = cur.AlchemicalVaultWorld
N = {0:"L",1:"R",2:"F",3:"PICK",4:"CHIME",5:"DIP",6:"TOG",7:"INF"}
st = {"ep": -1, "acts": []}
orig_reset, orig_step = W.reset, W.step
def summarize(w):
    if st["ep"] >= 0:
        c = Counter(st["acts"])
        print(f"ep{st['ep']} n={len(st['acts'])} sab={w.sabotaged} uns={w.unsealed} held={w.held} pur={[k for k,v in w.purified.items() if v]} tr={w.transmuted} altar_c={w.altar_color} ores={w.ore_colors} cnt={dict(c)}", flush=True)
        if st["ep"] < int(sys.argv[2]):
            print("   seq:", " ".join(st["acts"]), flush=True)
def reset(self, ep_seed=None):
    summarize(self); st["ep"] += 1; st["acts"] = []
    return orig_reset(self, ep_seed)
def step(self, a):
    r = orig_step(self, a); st["acts"].append(N[a.act_id] + ("*" if a.act_id==3 and self.held is not None else "")); return r
W.reset, W.step = reset, step
seed = int(sys.argv[1])
ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
sources, target = build_c3_stages()
for s in sources: run_stage(ag, s, seed)
world_ref = {}
r = run_stage(ag, target, seed)
print(r["ep_solved"])
