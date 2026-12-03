import sys, json
import experiments.phase_i1_contract as c
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
c._make_agent = lambda arm, seed: PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
c.PhaseICoreAgent = PhaseI2CoreAgent; c.PhaseICoreConfig = PhaseI2CoreConfig
r = c._run_tier_b_continual_stream("continual_full", int(sys.argv[1]))
def short(v):
    if isinstance(v, dict):
        return {k: short(x) for k, x in v.items() if not isinstance(x, list) or len(x) < 20}
    return v
print(json.dumps(short(r.get("stages", r)), indent=1, default=str)[:8000])
