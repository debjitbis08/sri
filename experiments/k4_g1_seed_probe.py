"""Run the original G-K4-1 gate fixture on given seeds and report pass, crash or outcome (outreach seed probe)."""
import sys, traceback, numpy as np
from experiments import phase_k4_gates as gates
from outreach.tools import k4_analogy_demo as demo
for seed in map(int, sys.argv[1:]):
    schema = demo.source_schema(seed)
    agent = gates._agent(seed)
    gates._teach_s1(agent, seed)
    for run in range(3):
        world = gates._two_room_fast(schema, np.random.default_rng([seed, 102, run]), max_steps=64)
        gates.K3R._her_trajectory(agent, world, np.random.default_rng([seed, 103, run]), True, 64)
    cp = agent.export_persistent_state()
    try:
        g = gates.gate_k4_1(seed, cp, schema)
        print(seed, "gate ok passed", g["passed"], "b solved", g["domain_b_solved"])
    except Exception as e:
        print(seed, "gate CRASH", type(e).__name__, e)
