import sys
import experiments.phase_i2_curricula as cur
from experiments.phase_i2_curricula import build_c3_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
W = cur.D3CompositeSanctumWorld
NAMES = {0:"MOVE",1:"PICK",2:"DROP",3:"CHIME",4:"DIP",5:"TOGGLE",6:"INFUSE"}
state = {"ep": -1}
orig_reset = W.reset; orig_step = W.step
def reset(self, ep_seed=None):
    state["ep"] += 1; state["log"] = []
    r = orig_reset(self, ep_seed)
    if state["ep"] >= 1 and state["ep"] <= 3:
        print(f"--- ep{state['ep']} ore_colors={self.ore_colors} altar={self.altar_color}@{self.altar_node} basin@{self.basin_node} switch@{self.switch_node} items={self.item_nodes}", flush=True)
    return r
def step(self, a):
    r = orig_step(self, a)
    if 1 <= state["ep"] <= 3:
        print(f"  {NAMES[a.act_id]}{a.args} focal@{self.focal_node} held={self.held} pur={[k for k,v in self.purified.items() if v]} uns={self.unsealed} rung={self.rung} tr={self.transmuted}", flush=True)
    return r
W.reset = reset; W.step = step
seed = int(sys.argv[1])
ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
sources, target = build_c3_stages()
for st in sources:
    r = run_stage(ag, st, seed); print(st.name, r["ep_solved"], flush=True)
    if st.name.startswith("D3"): break
