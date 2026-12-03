import sys, json
from experiments.phase_i2_curricula import build_c3_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
seed = int(sys.argv[1])
ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
sources, target = build_c3_stages()
for s in sources:
    r = run_stage(ag, s, seed); print(s.name, r["ep_solved"])
d = ag.constructor.dump_readable()
print(json.dumps(d, indent=1, default=str)[:6000])
print("V1:", [(ps, sp.name) for ps, sp in ag.concepts.specs.items()])
print("V2:", ag.latents.dump_readable() if hasattr(ag.latents, "dump_readable") else "")
