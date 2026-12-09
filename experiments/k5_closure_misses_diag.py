"""Read-only analysis of the two remaining outcome-ranked misses on 0d86731 (802 L2, 803 L3)."""

from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "runs/phase_k5/closure"


def read(seed):
    return json.loads((DIR / f"{seed}.json").read_text())


def analyze_802_l2():
    d = read(802)
    ep = d["policies"]["outcome"]["arms"]["active"]["free"][2]
    trace = ep["agent_trace"]
    cur = ep["curiosity"]
    print("=== 802 LAYOUT 2 (outcome, 0d86731) ===")
    print("solved:", ep["solved"], "steps:", ep["steps"], "wrong:", ep["wrong_tries"], "exp:", len(ep["expenses"]))
    print("first_pickup:", ep["first_pickup"], "attempts:", ep["attempts"])
    print("interaction:", ep["interaction"]["step"], ep["interaction"]["target"],
          [round(x, 3) for x in ep["interaction"]["scores"]])
    print("curiosity steps:", cur["steps"], "first_ranking_divergence:", cur.get("first_ranking_divergence") is not None)
    print("first_carry_decision:", cur.get("first_carry_decision"))
    print("curiosity plans (last 8):")
    for p in cur["plans"][-8:]:
        print(f"  id={p['id']:2d} step={p['selected_at']:2d}->{p['ended_at']:2d} kind={p['kind']} "
              f"target={p['target_id']} pos={p['probe_position']} h={p['probe_heading']} "
              f"raw={p['probe_raw']} reason={p['reason']} obs={p['observed']}")
    print("trace steps 35..60:")
    for i in range(35, min(61, len(trace))):
        r = trace[i]
        print(f"  step {i:3d}: raw={r[0]} mode={r[1]:2d} target={r[2]:2d} n_opt={r[3]:2d} rej={r[4]} eff={r[5]:2d} out={r[6]}")
    print("expenses (first 12):", ep["expenses"][:12])
    print("workload:", ep["workload"])


def analyze_803_l3():
    d = read(803)
    ep = d["policies"]["outcome"]["arms"]["active"]["free"][3]
    trace = ep["agent_trace"]
    cur = ep["curiosity"]
    print("\n=== 803 LAYOUT 3 (outcome, 0d86731) ===")
    print("solved:", ep["solved"], "steps:", ep["steps"], "wrong:", ep["wrong_tries"], "exp:", len(ep["expenses"]))
    print("first_pickup:", ep["first_pickup"], "attempts:", ep["attempts"])
    print("interaction:", ep["interaction"]["step"], ep["interaction"]["target"],
          [round(x, 3) for x in ep["interaction"]["scores"]])
    print("curiosity steps:", cur["steps"], "plans:", len(cur["plans"]),
          "reasons:", dict(Counter(p["reason"] for p in cur["plans"])))
    print("curiosity plans (last 8):")
    for p in cur["plans"][-8:]:
        print(f"  id={p['id']:2d} step={p['selected_at']:2d}->{p['ended_at']:2d} kind={p['kind']} "
              f"target={p['target_id']} pos={p['probe_position']} h={p['probe_heading']} "
              f"raw={p['probe_raw']} reason={p['reason']} obs={p['observed']}")
    print("trace steps 32..128 grouped by (mode, target, rej, eff, out):")
    for i in range(32, len(trace)):
        r = trace[i]
        if i in (32, 33, 34, 35, 36, 37, 38, 39, 40) or r[6] != 0 or r[4] != 0 or r[1] in (1, 2, -1) or i >= 80:
            print(f"  step {i:3d}: raw={r[0]} mode={r[1]:2d} target={r[2]:2d} n_opt={r[3]:2d} rej={r[4]} eff={r[5]:2d} out={r[6]}")
    print("mode/target counts steps 32..128:", Counter((r[1], r[2]) for r in trace[32:]))
    print("workload:", ep["workload"])


if __name__ == "__main__":
    analyze_802_l2()
    analyze_803_l3()
