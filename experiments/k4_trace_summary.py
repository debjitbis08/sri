"""Read-only summary of a Step (a) step trace (runs/phase_k4_dev/onecell-e18e6df/step-a-<seed>-trace.json.gz).

Per grid episode of a stage: solved, steps, which items were picked (by kind/colour and start cell), drops and where
they landed or were refused (door / other), door state changes. Grid action ids are the canonical G_* ids of
experiments/phase_k3_worlds.py.

  .venv/bin/python -m experiments.k4_cost_ledger --label trace-summary -- \
      .venv/bin/python -m experiments.k4_trace_summary <trace.json.gz> <stage> [<stage> ...]
"""
import gzip
import json
import sys

from experiments import phase_k3_worlds as WD

NAMES = {WD.G_TL: "L", WD.G_TR: "R", WD.G_FWD: "F", WD.G_BWD: "B", WD.G_PICK: "pick", WD.G_DROP: "drop",
         WD.G_TOG: "tog", WD.G_NOOP: "noop"}
DIRS = [tuple(int(v) for v in d) for d in WD.DIRS]


def grid_episode(e: dict) -> dict:
    lay = e["static"]["lay"]
    doors = {tuple(d["pos"]): i for i, d in enumerate(lay["doors"])}
    prev = e["start"]
    picks, drops, door_events, acts = [], [], [], []
    for t, s in enumerate(e["steps"]):
        st, a = s["state"], s["canon"]
        acts.append(NAMES.get(a, f"x{a}"))
        front = (prev["pos"][0] + DIRS[prev["ori"]][0], prev["pos"][1] + DIRS[prev["ori"]][1])
        if a == WD.G_PICK and st["carry"] >= 0 and prev["carry"] < 0:
            it = lay["items"][st["carry"]]
            picks.append((t, f"{it['kind']}{it['color']}@{tuple(it['pos'])}"))
        if a == WD.G_DROP and prev["carry"] >= 0:
            ok = st["carry"] < 0
            drops.append((t, list(front), "ok" if ok else ("refused:door" if front in doors else "refused")))
        for i, (d0, d1) in enumerate(zip(prev["doors"], st["doors"])):
            if d0["state"] != d1["state"]:
                door_events.append((t, i, d0["state"], d1["state"]))
        prev = st
    return {"solved": e["solved"], "steps": e["n_steps"], "budget": e["static"]["max_steps"], "picks": picks,
            "drops": drops, "door_changes": door_events, "ctl": sorted({s["ctl"] for s in e["steps"]}),
            "actions": " ".join(acts)}


def main() -> None:
    t = json.loads(gzip.open(sys.argv[1]).read())
    eps = t["arms"]["k4_relmatrix_full"]
    stages = sys.argv[2:]
    for e in eps:
        if e["stage"] in stages and e["world"] == "GridWorld":
            print(e["stage"], e["ep"], json.dumps(grid_episode(e)))
    door_refusals = sum(1 for e in eps if e["world"] == "GridWorld"
                        for d in grid_episode(e)["drops"] if d[2] == "refused:door")
    print(json.dumps({"seed": t["seed"], "drops_refused_onto_door_all_stages": door_refusals}))


if __name__ == "__main__":
    main()
