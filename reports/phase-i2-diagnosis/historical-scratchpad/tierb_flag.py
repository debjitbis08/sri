import sys, json
import experiments.phase_i1_contract as c
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
c._make_agent = lambda arm, seed: PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed, sleep_on_episode_timeout=(sys.argv[2]=="1")))
c.PhaseICoreAgent = PhaseI2CoreAgent; c.PhaseICoreConfig = PhaseI2CoreConfig
r = c._run_tier_b_continual_stream("continual_full", int(sys.argv[1]))
def short(v):
    if isinstance(v, dict):
        return {k: short(x) for k, x in v.items() if not isinstance(x, list) or len(x) < 20}
    return v
b=r["stages"]["B5b_hiddenlock_doorkey_5x5"]; print(sys.argv, "B5b", b["ep_solved"], b["solve_rate_late"], "B5d", r["stages"]["B5d_symbolic_alchemy"]["mean_reward_eval_3_6"])
