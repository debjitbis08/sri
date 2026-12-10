"""Record one no-grid (relational) R2a domain from the reported K.4 development stream, for the explainer page.

The full arm runs the main stream exactly as experiments/phase_k4_step_a.run_arm does, from S1 through R1c and the
first R2a episodes. The three episodes of one relational R2a domain are then recorded with read-only world telemetry.
Their outcomes and step counts are checked against the reported results file for the same seed, so the page shows
the episodes of the reported run. Work is linear in the stream's episode count plus the agent's computation.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from experiments import phase_k3_worlds as WD
from experiments import phase_k4_step_a as SA

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outreach" / "site" / "phase-k4" / "relational-replay.json"
SEED = 803
DOMAIN = 2
ARM = "k4_relmatrix_full"


def label(world, act) -> tuple[str, str | None]:
    """Readable action name and the entity it names. Agent-side codes stay opaque; names are for the page only."""
    if act in ("next", "prev"):
        return ("Step to the next node" if act == "next" else "Step to the previous node"), None
    if act == "noop":
        return "Wait", None
    if act == "drop":
        return "Put down", None
    if act == "process":
        return "Process the vessel", "vessel"
    if isinstance(act, tuple) and act[0] == "take":
        return "Take", act[1]
    if isinstance(act, tuple) and act[0] == "act":
        return "Activate", act[1]
    if isinstance(act, tuple) and act[0] == "dist":
        return "Unused control", None
    return str(act), None


def record(agent, world) -> dict:
    def frame(action=None, target=None, raw=None):
        return dict(node=int(world.node), carry=world.carry or None, flag=bool(world.flag), vessel=world.v_state,
                    action=action, target=target, raw=raw)

    agent.begin_episode()
    frames = [frame()]
    while not world.done():
        raw = int(agent.select(world.observe()))
        canon = world.canon_of_raw(raw)
        name, target = label(world, world.actions[canon])
        world.step(canon)
        agent.observe(world.observe())
        frames.append(frame(name, target, raw))
    out = dict(items=world.items, switches=world.switches, nodes=int(world.sc.n_nodes), budget=int(world.max_steps),
               optimal=int(world.optimal), solved=bool(world.solved()), steps=int(world.steps),
               familiar=sorted(world.sc.rec), frames=frames)
    agent.end_episode()
    return out


def main():
    schemas = SA.stage_schemas(SEED)
    agent = SA.make_agent(ARM, SEED)
    for stage, fresh, frozen in SA.ARM_PLAN[ARM]:
        if stage == "R2a":
            break
        assert not fresh and not frozen
        agent.cfg.use_align = SA.ARM_CONFIG[ARM].get("use_align", 1)
        agent.set_frozen(False)
        SA.run_stage(agent, SEED, stage, schemas)
        SA.roundtrip_audit(agent, ARM, SEED)
    agent.cfg.use_align = SA.ARM_CONFIG[ARM].get("use_align", 1)
    agent.set_frozen(False)
    first = DOMAIN * WD.R2A_EPS_PER_DOMAIN
    SA.run_stage(agent, SEED, "R2a", schemas, range(0, first))
    episodes = [record(agent, WD.episode_world(SEED, "R2a", ep, schemas))
                for ep in range(first, first + WD.R2A_EPS_PER_DOMAIN)]

    reported = json.load(gzip.open(ROOT / "runs" / "phase_k4_dev" / f"step-a-{SEED}.json.gz"))
    stage = reported["arms"][ARM]["stages"]["R2a"]
    for i, ep in enumerate(episodes):
        assert int(ep["solved"]) == stage["ep_solved"][first + i], (i, ep["solved"])
        assert ep["steps"] == stage["ep_steps"][first + i], (i, ep["steps"])
    OUT.write_text(json.dumps(dict(seed=SEED, stage="R2a", domain=DOMAIN, episodes=episodes),
                              separators=(",", ":")) + "\n")
    for i, ep in enumerate(episodes):
        print("episode", first + i, "solved", ep["solved"], "steps", ep["steps"], "optimal", ep["optimal"],
              "actions", [f["action"] + (" " + f["target"] if f["target"] else "") for f in ep["frames"][1:]])


if __name__ == "__main__":
    main()
