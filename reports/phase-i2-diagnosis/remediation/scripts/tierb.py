# Tier B continual stream (I.1 runner) with the Phase I.2 agent substituted.
# experiments/phase_i1_contract.py inserts its *resolved* repo root at the front of sys.path, so in a
# copied source tree `experiments/` must be a real copy, not a symlink, or the repo's src/ is loaded.
import sys, json
from pathlib import Path
import experiments.phase_i1_contract as c
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
import src.phase_i2_core.scm as _scm
assert Path(_scm.__file__).resolve().is_relative_to(Path.cwd().resolve()), f"loaded {_scm.__file__}, not the tree under {Path.cwd()}"
print("LOADED", _scm.__file__, file=sys.stderr)
c._make_agent = lambda arm, seed: PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
c.PhaseICoreAgent = PhaseI2CoreAgent; c.PhaseICoreConfig = PhaseI2CoreConfig
r = c._run_tier_b_continual_stream("continual_full", int(sys.argv[1]))
def short(v):
    if isinstance(v, dict):
        return {k: short(x) for k, x in v.items() if not isinstance(x, list) or len(x) < 20}
    return v
print(json.dumps(short(r.get("stages", r)), indent=1, default=str)[:8000])
