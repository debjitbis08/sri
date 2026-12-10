"""Every 802-804 count stated on the Phase K.4 outreach page, from one set of Step-(a) receipts. Read-only.

  .venv/bin/python -m experiments.k4_cost_ledger --label outreach-numbers -- \
      .venv/bin/python -m experiments.k4_outreach_numbers [receipt-subdir]

With no argument it reads the original Step (a) receipts (runs/phase_k4_dev/step-a-80{2,3,4}.json.gz, 9bbc6a1), which
reproduces the counts the page carried before; with onecell-e18e6df it reads the e18e6df rerun.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

RUNS = Path(__file__).resolve().parents[1] / "runs" / "phase_k4_dev"
SEEDS = (802, 803, 804)
FULL, MLP = "k4_relmatrix_full", "fair_adapted_mlp_numeric"
STAGES = ("S1", "N1a", "N2", "R1a", "R1b", "R1c", "R2a", "R2b", "R3a", "R3b", "R3c")
R3C_SOURCE, R2A_GRID_EPS = 8, 6


def stages(arm: dict) -> dict:
    st = arm.get("stages", arm)
    return {k: v for k, v in st.items() if isinstance(v, dict) and "ep_solved" in v}


def main() -> None:
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    rec = {s: json.loads(gzip.open(RUNS / sub / f"step-a-{s}.json.gz").read()) for s in SEEDS}
    arms = sorted(rec[SEEDS[0]]["arms"])

    def st(arm: str, seed: int) -> dict:
        return stages(rec[seed]["arms"][arm])

    def tot(arm: str, pred) -> tuple[int, int]:
        sol = [sum(v["ep_solved"]) for s in SEEDS for k, v in st(arm, s).items() if pred(k)]
        n = [len(v["ep_solved"]) for s in SEEDS for k, v in st(arm, s).items() if pred(k)]
        return sum(sol), sum(n)

    main_ = lambda k: not k.startswith("R4")  # noqa: E731
    r4 = lambda k: k.startswith("R4")  # noqa: E731
    out: dict = {"receipts": sub or "(original 9bbc6a1)"}
    out["stage_chart"] = {
        g: [sum(sum(st(a, s)[g]["ep_solved"]) for s in SEEDS) for a in (FULL, MLP)] for g in STAGES}
    out["stage_chart"]["R4"] = [tot(a, r4)[0] for a in (FULL, MLP)]
    out["stage_chart_n"] = {g: sum(len(st(FULL, s)[g]["ep_solved"]) for s in SEEDS) for g in STAGES}
    out["main_stream"] = {a: tot(a, main_) for a in arms}
    out["retention_R4"] = {a: tot(a, r4) for a in arms if tot(a, r4)[1]}
    out["main_by_seed"] = {a: [sum(sum(v["ep_solved"]) for k, v in st(a, s).items() if main_(k)) for s in SEEDS]
                           for a in (FULL, MLP, "symbolic_tabular_planner_baseline", "physical_only_no_belief_ablation")}
    out["r2b_first_exposure"] = {a: sum(round(st(a, s)["R2b"]["first_exposure_solve"] * 4) for s in SEEDS)
                                 for a in (FULL, MLP)}
    out["r1b_late"] = {a: [sum(st(a, s)["R1b"]["late_solved"] for s in SEEDS),
                           sum(st(a, s)["R1b"]["late_n"] for s in SEEDS)] for a in (FULL, MLP)}
    out["r4_r1b"] = {a: tot(a, lambda k: k == "R4_R1b") for a in (FULL, MLP)}
    r2a = {}
    for a in (FULL, "no_entity_analogy_ablation", MLP, "symbolic_tabular_planner_baseline"):
        g = sum(sum(st(a, s)["R2a"]["ep_solved"][:R2A_GRID_EPS]) for s in SEEDS)
        r = sum(sum(st(a, s)["R2a"]["ep_solved"][R2A_GRID_EPS:]) for s in SEEDS)
        r2a[a] = {"spatial": g, "relational": r}
    out["r2a_split_of_18"] = r2a
    r3c = {}
    for a in (FULL, "observational_no_confirm_ablation"):
        x = [st(a, s)["R3c"] for s in SEEDS]
        r3c[a] = {"confounded_verdicts": [v.get("source_setters", {}).get("n_confounded") for v in x],
                  "identified_verdicts": [v.get("source_setters", {}).get("n_identified") for v in x],
                  "transfer_solved": sum(sum(v["ep_solved"][R3C_SOURCE:]) for v in x),
                  "transfer_eps_with_pull": sum(sum(1 for e in v["ep_extra"][R3C_SOURCE:] if e.get("lever_pulls", 0) > 0)
                                                for v in x),
                  "transfer_n": sum(len(v["ep_solved"][R3C_SOURCE:]) for v in x)}
    out["r3c"] = r3c
    out["r3a_full_by_seed"] = [sum(st(FULL, s)["R3a"]["ep_solved"]) for s in SEEDS]
    out["r3a_physical_by_seed"] = [sum(st("physical_only_no_belief_ablation", s)["R3a"]["ep_solved"]) for s in SEEDS]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
