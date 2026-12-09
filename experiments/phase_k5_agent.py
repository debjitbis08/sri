"""Reviewed K.5 agent evaluation using the unchanged baseline evaluator."""

import argparse
from pathlib import Path
import json

import numpy as np

from experiments import phase_k4_gates as K4, phase_k5_gate as gate
from experiments.phase_k5_baseline import phase
from experiments.phase_k5_worlds import D, SEED, PerceptionRun
from src.phase_k4_core import api as API, persist
from src.phase_k5_core.agent import ACTIVE, COSINE, OFF, Agent
from src.phase_k5_core.evidence import ACQUIRED, LOAD_OUTLIER, REFUTED
from src.phase_k5_core.interface import Client

ROOT = Path(__file__).resolve().parents[1]
ARMS = (("active", ACTIVE), ("cosine", COSINE), ("analogy_off", OFF))
LOAD = (("light", False, 0), ("heavy", True, 0), ("matched", True, 2),
        ("light_ablated", False, 1), ("heavy_ablated", True, 1))


def core(seed=SEED, **kwargs):
    return Agent(K4._agent(seed, use_entity_analogy=0), D, **kwargs)


def measures(agent, initial, initial_wave):
    s = agent.base.stats - initial
    wave = agent.stats - initial_wave
    return dict(zip(
        ("selects", "core_inference", "optimizer_steps", "plans", "expansions",
         "wave_poses", "provisional_edges", "emitted_options", "truncated_decisions",
         "readouts", "fallback_decisions"),
        map(int, [s[API.ST_STEPS], s[API.ST_INFER], s[API.ST_OPT], s[API.ST_PLANS],
                  s[API.ST_EXPANSIONS], *wave])))


def pickup_diagnosis(agent):
    effect, target, outcome = map(int, agent.first_forced)
    acquired = outcome in (ACQUIRED, LOAD_OUTLIER)
    if acquired:
        status = "observed acquisition"
    elif outcome == REFUTED:
        status = "grounded failure updated"
    elif target < 0 or effect <= 0:
        status = "unresolved action or contact binding"
    else:
        status = "grounded attempt without evidence update"
    return {"pre_binding_effect": effect, "pre_target_row": target, "outcome": outcome, "status": status}


def eval_episode(runtime, name, blob, mode, fn, *, config=None, inspect_episode=None, seed=SEED):
    with phase(runtime, name):
        agent = core(seed, **(config or {}))
        agent.restore(blob, mode)
        initial, initial_wave = agent.base.stats.copy(), agent.stats.copy()
        model = agent.model.values.copy(), agent.model.index.copy()
        result = fn(Client(agent))
        result["agent_trace"] = agent.trace.tolist()
        result["workload"] = measures(agent, initial, initial_wave)
        result["final_load"] = float(agent.ep.first_load) if np.isfinite(agent.ep.first_load) else None
        result["numeric_stats_unchanged"] = bool(
            np.array_equal(model[0], agent.model.values) and np.array_equal(model[1], agent.model.index))
        if not result["numeric_stats_unchanged"]:
            raise RuntimeError("K.5 prototype or load statistics changed during evaluation")
        if inspect_episode is not None:
            result["curiosity"] = inspect_episode(agent)
        return result, agent


def prepare(run, runtime):
    with phase(runtime, "preparation"):
        ag = core(run.seed)
        initial, initial_wave = ag.base.stats.copy(), ag.stats.copy()
        K4._teach_s1(ag.base, run.seed)
        s1_steps = int(ag.base.stats[API.ST_STEPS])
        ag.train = True
        provenance = []
        for i in range(4):
            familiar = run.familiar(i)
            sample = gate.contrast_trial(familiar, Client(ag))
            if ag.ep.admitted.shape[0] != 1 or not np.array_equal(sample, ag.ep.learned[0, :-1]):
                raise RuntimeError(f"contrast provenance mismatch in familiar episode {i}")
            entity, step, row = map(int, ag.ep.admitted[0])
            load = float(ag.ep.learned[0, -1])
            provenance.append({"episode": i, "entity_id": entity, "step": step, "row": row,
                               "first_load": load if np.isfinite(load) else None,
                               "observations": familiar.observation_calls})
        blob = ag.export()
        prep = measures(ag, initial, initial_wave)
        prep.update(s1_steps=s1_steps, checkpoint_bytes=len(blob),
                    model_bytes=ag.model.index.nbytes + ag.model.values.nbytes,
                    inherited_checkpoint_bytes=len(ag.base.export_persistent_state()),
                    provenance=provenance, load_interval=ag.model.interval().tolist(),
                    fit_counts=ag.model.index[0, 1:].tolist(),
                    visual_model=ag.model.values[0, :D].tolist())
        if persist.pack(persist.unpack(blob)) != blob:
            raise RuntimeError("K.5 typed-buffer audit failed")
        return blob, prep


def prepare_evaluation(runtime, *, seed=SEED):
    with phase(runtime, "audit_and_world_basis"):
        audit = {name: K4.PJR.verify_language_independence(ROOT / "src" / name)
                 for name in ("phase_k4_core", "phase_k5_core")}
        if not all(record["passed"] for record in audit.values()):
            raise RuntimeError(f"language-independence audit failed: {audit}")
        run = PerceptionRun(seed)
    blob, prep = prepare(run, runtime)
    return run, blob, prep, audit


def calibrate_probes(run, blob, runtime):
    with phase(runtime, "probe_calibration"):
        ag = core(run.seed)
        ag.restore(blob, ACTIVE)
        model = ag.model.values.copy(), ag.model.index.copy()
        gate.calibrate_transfer_schema(run.transfer_calibration(), Client(ag))
        if not (np.array_equal(model[0], ag.model.values) and np.array_equal(model[1], ag.model.index)):
            raise RuntimeError("K.5 prototype or load statistics changed during probe calibration")
        probe_blob = ag.export()
        if persist.pack(persist.unpack(probe_blob)) != probe_blob:
            raise RuntimeError("K.5 calibrated probe typed-buffer audit failed")
        return probe_blob


def execute(runtime, *, prepared=None, config=None, inspect_episode=None, arms=ARMS):
    run, blob, prep, audit = prepared if prepared is not None else prepare_evaluation(runtime)
    probe_blob = calibrate_probes(run, blob, runtime)
    kwargs = {"config": config, "inspect_episode": inspect_episode, "seed": run.seed}
    results = {}
    for name, mode in arms:
        before, _ = eval_episode(runtime, f"{name}_retention_before", blob, mode,
                                 lambda client: gate.free_episode(run.familiar(0), client), **kwargs)
        episodes = []
        for i in range(4):
            result, agent = eval_episode(
                runtime, f"{name}_free_{i}", blob, mode,
                lambda client: gate.free_episode(run.transfer(i), client,
                                                 permuted=run.transfer(i, permuted=True)), **kwargs)
            # Keep the post-transfer persistent state in the same instance.
            initial, initial_wave = agent.base.stats.copy(), agent.stats.copy()
            with phase(runtime, f"{name}_retention_after_{i}"):
                result["retention"] = gate.free_episode(run.familiar(0), Client(agent))
            result["retention"]["workload"] = measures(agent, initial, initial_wave)
            result["retention"]["agent_trace"] = agent.trace.tolist()
            if inspect_episode is not None:
                result["retention"]["curiosity"] = inspect_episode(agent)
            episodes.append(result)
        block = {"free": episodes, "retention_before": before}
        if mode != OFF:
            probes = {}
            for label, heavy, load_mode in LOAD:
                record, agent = eval_episode(
                    runtime, f"{name}_load_{label}", probe_blob, mode,
                    lambda client: gate.load_probe(run.transfer(0), client, heavy=heavy, load_mode=load_mode),
                    **kwargs)
                record["binding"] = pickup_diagnosis(agent)
                probes[label] = record
            fixed, agent = eval_episode(runtime, f"{name}_fixed", probe_blob, mode,
                                        lambda client: gate.fixed_probe(run.transfer(0), client), **kwargs)
            fixed["binding"] = pickup_diagnosis(agent)
            block.update(load=probes, fixed=fixed)
        results[name] = block
    active = results["active"]
    verdict = gate.score_gate(active["free"], results["analogy_off"]["free"],
                              list(active["load"].values()), active["fixed"],
                              active["retention_before"]["solved"])
    # A repeated short frozen probe checks that the complete numeric restore
    # reproduces both policy choices and evidence outcomes for a fixed input stream.
    repeated, agent = eval_episode(runtime, "checkpoint_trace_audit", probe_blob, ACTIVE,
                                   lambda client: gate.load_probe(run.transfer(0), client), **kwargs)
    repeated["binding"] = pickup_diagnosis(agent)
    if repeated != active["load"]["light"]:
        raise RuntimeError("numeric checkpoint did not reproduce action/evidence trace")
    runtime["replay_work"] = {"workload": repeated["workload"],
                              "outcome_work": repeated.get("curiosity", {}).get("outcome_work", {})}
    return {"seed": run.seed, "role_order": gate.ROLE_NAMES, "gate": verdict,
            "arms": results, "preparation": prep, "checkpoint_trace_equal": True, "static_audit": audit}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    args = parser.parse_args()
    if args.out.resolve() == args.runtime.resolve():
        parser.error("specify separate outputs")
    runtime = {"phases": {}, "dtype": "float64 K.5, inherited mixed-dtype K.4",
               "numpy_configuration": np.show_config(mode="dicts")}
    try:
        result = execute(runtime)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        print(json.dumps(result["gate"], sort_keys=True))
    finally:
        args.runtime.parent.mkdir(parents=True, exist_ok=True)
        args.runtime.write_text(json.dumps(runtime, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
