"""Check that step tracing in experiments/phase_k4_step_a.py leaves results unchanged (gate seed 791, first stages).

  .venv/bin/python -m experiments.k4_cost_ledger --label trace-check --seeds 791 -- \
      .venv/bin/python -m experiments.k4_trace_check [n_stages]
"""
import json
import sys

from experiments import phase_k4_step_a as SA


def run(trace: bool, stages) -> tuple[list, list]:
    SA._TRACE = [] if trace else None
    sch = SA.stage_schemas(SA.GATE_SEED)
    ag = SA.make_agent("k4_relmatrix_full", SA.GATE_SEED)
    out = []
    for st in stages:
        r = SA.run_stage(ag, SA.GATE_SEED, st, sch)
        out.append((st, r["ep_solved"], r["ep_steps"], r["ep_ctl"]))
    tr, SA._TRACE = SA._TRACE, None
    return out, tr or []


def main() -> None:
    stages = SA.MAIN[: int(sys.argv[1]) if len(sys.argv) > 1 else 4]
    a, _ = run(False, stages)
    b, tr = run(True, stages)
    n = sum(len(e["steps"]) for e in tr)
    ok = a == b and n == sum(sum(x[2]) for x in a) and len(tr) == sum(len(x[1]) for x in a)
    blob = json.dumps(tr, separators=(",", ":"))
    print(json.dumps({"stages": list(stages), "results_equal": a == b, "episodes": len(tr), "steps": n,
                      "bytes": len(blob), "worlds": sorted({e["world"] for e in tr}), "ok": ok}))
    print(json.dumps(tr[-1]["static"])[:600])
    print(json.dumps(tr[-1]["steps"][0])[:600])
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
