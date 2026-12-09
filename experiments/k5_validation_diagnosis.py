"""Read-only diagnostic analysis of frozen Phase K.5 validation receipts."""

from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "runs/phase_k5/validation"


def read(seed):
    return json.loads((DIRECTORY / f"{seed}.json").read_text())


def diagnose_load():
    print("=== 1. LOAD PROBE TRACE ANALYSIS (791 vs 801-804, outcome policy) ===")
    for seed in (791, 801, 802, 803, 804):
        d = read(seed)
        ld = d["policies"]["outcome"]["arms"]["active"]["load"]
        crit = d["policies"]["outcome"]["gate"]["criteria"]
        print(f"\nSeed {seed} | load_probe={crit['load_probe']} load_matched={crit['load_matched']} load_ablated={crit['load_ablated']}")
        for arm in ("light", "heavy", "matched"):
            ep = ld[arm]
            trace = ep["agent_trace"]
            cur = ep.get("curiosity", {})
            print(
                f"  [{arm:7s}] decision={ep['decision']:18s} pre_fit={ep['pre_fit']:.4f} "
                f"post_fit={ep['post_fit']:.4f} steps={ep['steps']} cur_steps={cur.get('steps')} "
                f"trace={trace}"
            )


def diagnose_fixed():
    print("\n=== 2. FIXED PROBE ANALYSIS (791 vs 801-804, outcome policy) ===")
    for seed in (791, 801, 802, 803, 804):
        d = read(seed)
        fx = d["policies"]["outcome"]["arms"]["active"]["fixed"]
        crit = d["policies"]["outcome"]["gate"]["criteria"]["fixed_probe"]
        print(
            f"Seed {seed}: passed={crit} pickup_failed={fx['pickup_failed']} "
            f"pre_fit={fx['pre_fit']:.6f} post_fit={fx['post_fit']:.6f} delta_fit={fx['post_fit'] - fx['pre_fit']:+.6f} "
            f"pre_carry={fx['pre_carry']} post_carry={fx['post_carry']} retries={len(fx['retries'])} "
            f"binding={fx['binding']}"
        )


def diagnose_free_failures():
    print("\n=== 3. UNSOLVED FREE-CHOICE LAYOUTS (801-804, outcome policy) ===")
    for seed in (801, 802, 803, 804):
        d = read(seed)
        free_eps = d["policies"]["outcome"]["arms"]["active"]["free"]
        for idx, ep in enumerate(free_eps):
            if ep["solved"]:
                continue
            trace = ep["agent_trace"]
            # Check what each trace item looks like
            actions = Counter(tuple(t) if isinstance(t, list) else t for t in trace)
            cur = ep.get("curiosity", {})
            inter = ep.get("interaction", {})
            print(
                f"\nSeed {seed} Layout {idx}: solved={ep['solved']} steps={ep['steps']} "
                f"first_pickup={ep.get('first_pickup')} wrong_tries={ep['wrong_tries']} "
                f"expenses={len(ep['expenses'])} curiosity_steps={cur.get('steps')}"
            )
            print("  ep keys:", sorted(ep.keys()))
            print("  interaction:", {k: v for k, v in inter.items() if k != "permuted"})
            print("  expenses (first 8):", ep["expenses"][:8])
            print("  trace sample (first 10):", trace[:10])
            print("  trace sample (last 10):", trace[-10:])
            print("  most common trace rows (top 6):", actions.most_common(6))
            print("  curiosity summary:", {k: v for k, v in cur.items() if k not in ("decisions", "events", "traces", "queries", "divergence")})
            queries = cur.get("queries", [])
            if queries:
                reasons = Counter(q.get("reason") for q in queries)
                kinds = Counter(q.get("question") for q in queries)
                print("  curiosity query count:", len(queries), "reasons:", dict(reasons))
                print("  curiosity questions:", dict(kinds))


if __name__ == "__main__":
    diagnose_load()
    diagnose_fixed()
    diagnose_free_failures()
