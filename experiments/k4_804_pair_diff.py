"""First differing decision between two k4_804_paired run files (read-only).

  python experiments/k4_804_pair_diff.py <a.json> <b.json> [context_steps]
For each episode: first step whose (action, controller, position, orientation, carry) differs, the records around it,
the causal contexts that differ at episode end, and whether the persistent state differs at episode end.
"""

from __future__ import annotations

import json
import sys

KEYS = ("canon", "a_idx", "ctl", "pos", "ori", "carry")
SHOW = ("canon", "a_idx", "ctl", "pos", "ori", "carry", "front_item", "front_door", "doors", "car_proto",
        "release_typed", "release_observed", "ix_pred", "untried")


def main() -> None:
    a, b = (json.load(open(p, encoding="utf-8"))["episodes"] for p in sys.argv[1:3])
    ctx_n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    for e in sorted(a, key=int):
        ta, tb = a[e]["trace"], b[e]["trace"]
        fd = next((t for t in range(min(len(ta), len(tb))) if any(ta[t].get(k) != tb[t].get(k) for k in KEYS)), None)
        ca, cb = set(map(tuple, a[e]["contexts_after"])), set(map(tuple, b[e]["contexts_after"]))
        same_p = a[e]["persistent_sha_after"] == b[e]["persistent_sha_after"]
        print(f"\n== ep {e}: A solved={a[e]['solved']} steps={a[e]['steps']} | B solved={b[e]['solved']} "
              f"steps={b[e]['steps']} | first differing decision={fd} | persistent state equal after={same_p}")
        if ca != cb:
            print(f"   contexts only in A: {sorted(ca - cb)}")
            print(f"   contexts only in B: {sorted(cb - ca)}")
        if fd is None:
            continue
        for t in range(max(fd - 1, 0), min(fd + ctx_n, max(len(ta), len(tb)))):
            for tag, tr in (("A", ta), ("B", tb)):
                if t < len(tr):
                    print(f"   t={t:2d} {tag} " + " ".join(f"{k}={tr[t].get(k)}" for k in SHOW))


if __name__ == "__main__":
    main()
