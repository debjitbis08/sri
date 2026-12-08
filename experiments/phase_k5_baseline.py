"""Dedicated Phase K.5 gate-seed baseline runner."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time

import numpy as np

from experiments import phase_k4_gates as K4
from experiments import phase_k5_gate as gate
from experiments.phase_k5_worlds import PerceptionRun, SEED, unit
from src.phase_k4_core import analogy as AN, api as API, persist


class K4Readout:
    """Historical agent plus observation-only, read-only score instrumentation."""

    def __init__(self, agent):
        self.agent = agent
        self.key_concept = -1
        self.capture_forced_pickup = False
        self.fit_calls = 0
        self.initial_stats = agent.stats.copy()

    def find_key_concept(self):
        if self.agent.bank.count():
            self.key_concept = int(np.argmax(self.agent.bank.beta_hat()[:, AN.B_ACQ]))

    def begin(self):
        self.agent.begin_episode()

    def end(self):
        self.agent.end_episode()

    def select(self, obs):
        self.last_obs = obs
        return self.agent.select(obs)

    def force(self, raw):
        s, node, _, percept = self.agent.pre
        action = int(np.flatnonzero(percept.raw_acts == raw)[0])
        if self.capture_forced_pickup:
            self.probe_pre_fit = self.scores(self.last_obs)
            self.probe_pre_carry = self.scores(self.last_obs, carriability=True)
        self.agent.pre = (s, node, action, percept)

    def observe(self, obs):
        self.agent.observe(obs)

    def scores(self, obs, *, masked=False, carriability=False):
        self.fit_calls += 1
        result = np.zeros(len(obs.ids))
        if masked or self.key_concept < 0:
            return result
        ag = self.agent
        percept = API.perceive(*API.IO.encode(obs))
        for i in range(percept.n):
            proto = ag._proto_index(ag.scope, int(percept.ehash[i]))
            if 0 < proto < ag.ana.n_protos:
                row = int(np.searchsorted(obs.ids, percept.ids[i]))
                result[row] = (ag.ana.expected_beta(proto, ag.bank)[AN.B_ACQ] if carriability
                               else ag.ana.phi_post[proto, self.key_concept])
        return result


@contextmanager
def phase(runtime, name):
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        yield
    finally:
        runtime["phases"][name] = {
            "wall_s": time.perf_counter() - wall, "cpu_s": time.process_time() - cpu,
        }


def counts(client):
    stats = client.agent.stats - client.initial_stats
    return {
        "select_calls": int(stats[API.ST_STEPS]), "inference_calls": int(stats[API.ST_INFER]),
        "optimizer_steps": int(stats[API.ST_OPT]), "plans": int(stats[API.ST_PLANS]),
        "expansions": int(stats[API.ST_EXPANSIONS]), "fit_readouts": client.fit_calls,
    }


def execute(runtime):
    with phase(runtime, "audit_and_construction"):
        audit = K4.PJR.verify_language_independence(K4.CORE_DIR)
        if not audit["passed"]:
            raise RuntimeError(f"K.4 numerical core audit failed: {audit}")
        run = PerceptionRun()
    with phase(runtime, "familiar_preparation"):
        agent = K4._agent(SEED)
        K4._teach_s1(agent, SEED)
        s1_calls = int(agent.stats[API.ST_STEPS])
        trainer = K4Readout(agent)
        familiar = [run.familiar(i) for i in range(4)]
        examples = np.stack([gate.contrast_trial(room, trainer) for room in familiar])
        blob = agent.export_persistent_state()
        if persist.pack(persist.unpack(blob)) != blob:
            raise RuntimeError("numeric checkpoint round-trip failed")
        preparation = counts(trainer)
        preparation["s1_select_calls"] = s1_calls
        preparation["familiar_observations"] = sum(room.observation_calls for room in familiar)

    with phase(runtime, "cosine_fit"):
        cosine = examples, unit(examples.mean(axis=0))

    def clone(*, analogy=True, probe=False):
        copy = K4._agent(SEED, use_entity_analogy=int(analogy))
        copy.import_persistent_state(blob)
        client = K4Readout(copy)
        client.find_key_concept()
        client.capture_forced_pickup = probe
        return client

    workload = {}
    with phase(runtime, "retention_before"):
        client = clone()
        retention = gate.free_episode(run.familiar(0), client)
        workload["retention_before"] = counts(client)
    free, off = [], []
    for layout in range(4):
        with phase(runtime, f"layout_{layout}_active_and_cosine"):
            client = clone()
            record = gate.free_episode(run.transfer(layout), client, cosine=cosine,
                                       permuted=run.transfer(layout, permuted=True))
            record["retention"] = gate.free_episode(run.familiar(0), client)
            free.append(record)
            workload[f"active_{layout}"] = counts(client)
        with phase(runtime, f"layout_{layout}_analogy_off"):
            client = clone(analogy=False)
            off.append(gate.free_episode(run.transfer(layout), client))
            workload[f"off_{layout}"] = counts(client)
    probes = {}
    for name, heavy, mode in (("light", False, 0), ("heavy", True, 0), ("matched", True, 2),
                              ("light_ablated", False, 1), ("heavy_ablated", True, 1)):
        with phase(runtime, f"load_{name}"):
            client = clone(probe=True)
            probes[name] = gate.load_probe(run.transfer(0), client, heavy=heavy, load_mode=mode)
            workload[f"load_{name}"] = counts(client)
    with phase(runtime, "fixed_pickup"):
        client = clone(probe=True)
        fixed = gate.fixed_probe(run.transfer(0), client)
        workload["fixed"] = counts(client)
    scoring = gate.score_gate(free, off, list(probes.values()), fixed, retention["solved"])
    return {
        "seed": SEED, "role_order": gate.ROLE_NAMES, "gate": scoring,
        "free": free, "analogy_off": off, "retention_before": retention,
        "load": probes, "fixed": fixed, "audit": audit,
        "workload": {
            "independent_positives": len(examples), "preparation": preparation,
            "cosine_fits": 2, "cosine_candidate_scores": sum(
                16 for row in free if row["interaction"] is not None),
            "runs": workload, "checkpoint_bytes": len(blob),
            "mean_bytes": examples[0].nbytes, "nearest_bytes": examples.nbytes,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.runtime.resolve():
        parser.error("scientific and runtime outputs must be distinct")
    runtime = {"phases": {}, "dtype": "float64 features and cosine; historical mixed-dtype K.4"}
    from io import StringIO
    from contextlib import redirect_stdout

    backend = StringIO()
    with redirect_stdout(backend):
        np.show_config()
    runtime["numpy_configuration"] = backend.getvalue()
    try:
        result = execute(runtime)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        print(json.dumps(result["gate"], sort_keys=True))
    finally:
        args.runtime.parent.mkdir(parents=True, exist_ok=True)
        args.runtime.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
