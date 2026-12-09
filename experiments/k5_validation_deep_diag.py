"""Read-only deep dive into 802 L2 and 803 L0-L3 failures in frozen receipts."""

from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "runs/phase_k5/validation"


def read(seed):
    return json.loads((DIRECTORY / f"{seed}.json").read_text())


def summarize_layout(seed, layout_idx, policy="outcome"):
    d = read(seed)
    ep = d["policies"][policy]["arms"]["active"]["free"][layout_idx]
    trace = ep["agent_trace"]
    cur = ep.get("curiosity", {})
    plans = cur.get("plans", [])
    print(f"\n=== Seed {seed} Layout {layout_idx} ({policy}) | solved={ep['solved']} steps={ep['steps']} first_pickup={ep['first_pickup']} wrong={ep['wrong_tries']} exp={len(ep['expenses'])} ===")
    print("  interaction:", ep["interaction"].get("step"), ep["interaction"].get("target"), [round(x, 3) for x in ep["interaction"].get("scores", [])])
    print("  curiosity steps:", cur.get("steps"), "total plans:", len(plans), "reasons:", dict(Counter(p.get("reason") for p in plans)))
    # Show all transitions where outcome != 0 (col 6) or rejected == 1 (col 4) or mode == 1 (RELEASE)
    events = [(i, row) for i, row in enumerate(trace) if row[6] != 0 or row[4] != 0 or row[1] == 1]
    print(f"  key trace events (outcome!=0 / rejected / release): count={len(events)}")
    for i, row in events[:20]:
        print(f"    step {i:3d}: raw={row[0]} mode={row[1]} target={row[2]} n_opt={row[3]} rej={row[4]} eff={row[5]} out={row[6]}")
    # Check mode distribution across whole episode
    modes = Counter(row[1] for row in trace)
    print("  mode counts (-1=none,0=ACQ,1=REL,2=MUT,3=GOAL):", dict(sorted(modes.items())))
    # Check attempts
    print("  attempts:", ep.get("attempts"))
    # Show last 12 steps
    print("  last 12 steps:")
    for i in range(max(0, len(trace) - 12), len(trace)):
        row = trace[i]
        print(f"    step {i:3d}: raw={row[0]} mode={row[1]} target={row[2]} n_opt={row[3]} rej={row[4]} eff={row[5]} out={row[6]}")


if __name__ == "__main__":
    summarize_layout(802, 2, "outcome")
    for idx in (0, 1, 2, 3):
        summarize_layout(803, idx, "outcome")
