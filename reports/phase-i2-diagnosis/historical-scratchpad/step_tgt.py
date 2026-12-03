import sys
import experiments.phase_i2_curricula as cur
from experiments.phase_i2_curricula import build_c3_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
W = cur.AlchemicalVaultWorld
N = {0:"L",1:"R",2:"F",3:"PICK",4:"CHIME",5:"DIP",6:"TOG",7:"INF"}
seed = int(sys.argv[1]); eps = set(int(x) for x in sys.argv[2].split(","))
ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
st = {"ep": -1, "on": False}
o_reset, o_step = W.reset, W.step
def reset(self, ep_seed=None):
    if st["on"]: st["ep"] += 1
    r = o_reset(self, ep_seed)
    if st["on"] and st["ep"] in eps:
        print(f"=== ep{st['ep']} altar_c={self.altar_color} ores={self.ore_colors} tools={self.tool_colors} items={self.item_pos} basin={self.basin_pos} switch={self.switch_pos} altar={self.altar_pos} pos={self.agent_pos} dir={self.agent_dir}", flush=True)
    return r
def step(self, a):
    r = o_step(self, a)
    if st["on"] and st["ep"] in eps:
        print(f"  {N[a.act_id]:5s} pos={self.agent_pos} front={self._front_pos()} held={self.held} pur={[k for k,v in self.purified.items() if v]} uns={self.unsealed} sab={self.sabotaged}", flush=True)
    return r
W.reset, W.step = reset, step
sources, target = build_c3_stages()
for s in sources: run_stage(ag, s, seed)
st["on"] = True
r = run_stage(ag, target, seed); print(r["ep_solved"])
