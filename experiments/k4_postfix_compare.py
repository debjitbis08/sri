"""Post-diagnosis development comparison of Step-(a) receipts: original (9bbc6a1) against the fix commit (a2e7267).

Read-only. Original receipts: runs/phase_k4_dev/step-a-<seed>.json.gz. Post-fix receipts:
runs/phase_k4_dev/postfix-a2e7267/step-a-<seed>.json.gz. Prints markdown-ready tables for
docs/phase-k4-r3a-r1c-postfix-dev-comparison.md.

  .venv/bin/python -m experiments.k4_cost_ledger --label postfix-compare -- \
      .venv/bin/python -m experiments.k4_postfix_compare 802 803 804
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

RUNS = Path(__file__).resolve().parents[1] / "runs" / "phase_k4_dev"
CT_PROBE, CT_WAIT, CT_GOAL = 1, 2, 11
FULL, PHYS, NOANA = "k4_relmatrix_full", "physical_only_no_belief_ablation", "no_entity_analogy_ablation"


def load(seed: int, post: bool) -> dict:
    p = RUNS / ("postfix-a2e7267" if post else "") / f"step-a-{seed}.json.gz"
    return json.loads(gzip.open(p).read())


def stages(arm: dict) -> dict:
    st = arm.get("stages", arm)
    return {k: v for k, v in st.items() if isinstance(v, dict) and "ep_solved" in v}


def ep_line(label: str, xs: list) -> str:
    return f"| {label} | " + " | ".join(str(x) for x in xs) + " |"


def r3a(seed: int, o: dict, n: dict) -> None:
    for arm in (FULL, PHYS, NOANA) if seed == 803 else (FULL,):
        a, b = stages(o["arms"][arm])["R3a"], stages(n["arms"][arm])["R3a"]
        k = len(a["ep_solved"])
        print(f"\n#### {seed} R3a `{arm}`: {sum(a['ep_solved'])}/{k} -> {sum(b['ep_solved'])}/{k}\n")
        print("| | " + " | ".join(str(i) for i in range(k)) + " |")
        print("|---" * (k + 1) + "|")
        print(ep_line("budget", a["ep_budget"]))
        for tag, r in (("orig", a), ("fix", b)):
            print(ep_line(f"{tag} solved", r["ep_solved"]))
            print(ep_line(f"{tag} steps", r["ep_steps"]))
            print(ep_line(f"{tag} belief exp.", r["ep_belief_expansions"]))
            print(ep_line(f"{tag} fallback", r["ep_fallback_steps"]))
        one = [i for i in range(k) if not b["ep_solved"][i] and b["ep_belief_expansions"][i] == b["ep_steps"][i]]
        print(f"\nfix: unsolved episodes with belief expansions == steps (one node per step): {one}")


def r1c(seed: int, o: dict, n: dict) -> None:
    a, b = stages(o["arms"][FULL])["R1c"], stages(n["arms"][FULL])["R1c"]
    k = len(a["ep_solved"])
    print(f"\n#### {seed} R1c `{FULL}`: {sum(a['ep_solved'])}/{k} -> {sum(b['ep_solved'])}/{k}"
          f" (late {a['late_solved']}/{a['late_n']} -> {b['late_solved']}/{b['late_n']})\n")
    print("| | " + " | ".join(str(i) for i in range(k)) + " |")
    print("|---" * (k + 1) + "|")
    for tag, r in (("orig", a), ("fix", b)):
        print(ep_line(f"{tag} solved", r["ep_solved"]))
        print(ep_line(f"{tag} steps", r["ep_steps"]))
        print(ep_line(f"{tag} waits", [c[CT_WAIT] for c in r["ep_ctl"]]))
        print(ep_line(f"{tag} probes", [c[CT_PROBE] for c in r["ep_ctl"]]))
        print(ep_line(f"{tag} fallback", r["ep_fallback_steps"]))
        print(ep_line(f"{tag} goal supplied", [q[1][0] for q in r["ep_qmode"]]))
        print(ep_line(f"{tag} goal steps", [c[CT_GOAL] for c in r["ep_ctl"]]))


def summary(seed: int, o: dict, n: dict) -> None:
    print(f"\n#### {seed} all arms and stages (overall solved, late solved; orig -> fix; changed cells only)\n")
    print("| arm | stage | orig overall | fix overall | orig late | fix late | extra |")
    print("|---|---|---|---|---|---|---|")
    for arm in sorted(o["arms"]):
        so, sn = stages(o["arms"][arm]), stages(n["arms"].get(arm, {}))
        for st in so:
            x, y = so[st], sn.get(st)
            if y is None:
                print(f"| {arm} | {st} | missing in fix receipt | | | | |")
                continue
            ex = ""
            if st == "R3c":
                ex = f"transfer {x.get('transfer_solve_rate')} -> {y.get('transfer_solve_rate')}"
            same = (x["ep_solved"] == y["ep_solved"] and x["ep_steps"] == y["ep_steps"])
            if not same or st == "R3c":
                print(f"| {arm} | {st} | {sum(x['ep_solved'])}/{len(x['ep_solved'])} | {sum(y['ep_solved'])}/"
                      f"{len(y['ep_solved'])} | {x['late_solved']}/{x['late_n']} | {y['late_solved']}/{y['late_n']} | "
                      f"{ex}{'' if same else (' steps changed' if x['ep_solved'] == y['ep_solved'] else '')} |")
    for arm, r in sorted(o.get("resume", {}).items()):
        r2 = n.get("resume", {}).get(arm, {})
        keys = sorted(k for k in r if not isinstance(r[k], (dict, list)))
        diff = {k: (r[k], r2.get(k)) for k in keys if r[k] != r2.get(k)}
        print(f"\nresume/{arm}: {'identical scalar fields' if not diff else diff}")


def totals(seed: int, o: dict, n: dict) -> None:
    to = sum(sum(v["ep_solved"]) for a in o["arms"].values() for v in stages(a).values())
    tn = sum(sum(v["ep_solved"]) for a in n["arms"].values() for v in stages(a).values())
    fo = sum(sum(stages(o["arms"][FULL])[s]["ep_solved"]) for s in stages(o["arms"][FULL]))
    fn = sum(sum(stages(n["arms"][FULL])[s]["ep_solved"]) for s in stages(n["arms"][FULL]))
    print(f"\n{seed}: all-arm solved episodes {to} -> {tn}; K.4 full solved episodes {fo} -> {fn}")


def main() -> None:
    for seed in [int(x) for x in sys.argv[1:]] or [802, 803, 804]:
        o, n = load(seed, False), load(seed, True)
        print(f"\n### Seed {seed}")
        r3a(seed, o, n)
        r1c(seed, o, n)
        summary(seed, o, n)
        totals(seed, o, n)


if __name__ == "__main__":
    main()
