"""Gate-seed B1 probe and learned-versus-reset counter receipt."""
from experiments import phase_k6_eval as E
from experiments.phase_k5_validation import write
from experiments.phase_k6_worlds import GATE_SEED, K6Run
from src.phase_k6_core.counter import Counter, EVENTS
from src.phase_k6_core.grounding import B1_TARGETS

import numpy as np


def main():
    run = K6Run(GATE_SEED)
    trained, _, _ = E.train_world_a(run)
    trained.freeze_counter = 1
    frozen_grounder, calibration = E.motion_calibration(run, trained)
    reset = Counter(GATE_SEED)
    reset_grounder, reset_calibration = E.motion_calibration(run, reset)
    end_to_end = {
        "frozen": E.evaluate_b1(run, trained, frozen_grounder),
        "reset": E.evaluate_b1(run, reset, reset_grounder),
    }
    same = Counter(GATE_SEED)
    events = np.zeros((4, 32, 3))
    lengths = np.zeros(4, dtype=np.int64)
    solved = np.array([r["solved"] for r in calibration["episodes"]], dtype=bool)
    for i, record in enumerate(calibration["episodes"]):
        world = run.world_b1(record["target"], 200 + i)
        for action, _ in record["trajectory"]:
            E.execute(world, action)
            events[i, lengths[i]] = EVENTS[E.truth_event(1, world, action)]
            lengths[i] += 1
        same.fit_binary(events[:i + 1], lengths[:i + 1], np.asarray(B1_TARGETS[:i + 1]), solved[:i + 1])
    oracle = {
        "frozen": E.evaluate_b1(run, trained, frozen_grounder, oracle=True),
        "reset": E.evaluate_b1(run, same, frozen_grounder, oracle=True),
    }
    result = {"seed": GATE_SEED, "calibration": calibration, "reset_calibration": reset_calibration,
              "end_to_end": end_to_end, "same_history": oracle}
    result["passed"] = (
        E.perfect(end_to_end["frozen"], E.STRATA[:-1])
        and end_to_end["frozen"]["paired_probes"]["paired_probe_accuracy"] == 1
        and E.beats(end_to_end["frozen"], end_to_end["reset"])
        and E.beats(oracle["frozen"], oracle["reset"]))
    write(E.OUTPUT / "b1-821-revised.json", result)
    print("G-K6-2", result["passed"], "binding", calibration["selected"])
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
