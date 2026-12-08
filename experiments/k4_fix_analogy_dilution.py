"""Isolated check of the R3a seed-803 'concept-count dilution' hypothesis (docs/phase-k4-r3a-r1c-fix.md §5).

A bank of R concepts: concept 0 is a mutable barrier (B_MUT seen 5/5); the other R - 1 concepts never mutate and the
prototype's visual prior does not match them (logit 0). The prototype matches concept 0 with visual logit L (scope
trust 1, no behavioural evidence). Prints E[B_MUT] = phi_post @ beta_hat against R and L, and whether it clears the
0.45 cutoff of _analogy_ix_rules. No agent, no worlds, no seeds.

  .venv/bin/python -m experiments.k4_cost_ledger --label fix-analogy-dilution -- \
      .venv/bin/python -m experiments.k4_fix_analogy_dilution
"""

from __future__ import annotations

import numpy as np

from src.phase_k4_core import analogy as AN


def eb_mut(r_n: int, logit: float) -> tuple[float, float]:
    bank = AN.EntityConceptBank()
    bank.n_concepts[0] = r_n
    bank.beta_n[:r_n, AN.B_MUT] = 5.0
    bank.beta_k[0, AN.B_MUT] = 5.0
    ana = AN.TempEntityAnalogy()
    ana.gamma[1] = 1.0
    ana.vis_prior[1, 0] = logit
    ana.recompute_proto(1, bank)
    return float(ana.phi_post[1, :r_n].sum()), float(ana.expected_beta(1, bank)[AN.B_MUT])


def main() -> None:
    print("R  l_null  " + "  ".join(f"L={x:.1f}(mass,E[MUT])" for x in (3.0, 4.0, 5.0, 6.0)))
    for r_n in (4, 5, 7, 10):
        cells = []
        for logit in (3.0, 4.0, 5.0, 6.0):
            m, e = eb_mut(r_n, logit)
            cells.append(f"{m:.3f},{e:.3f}{'*' if e >= 0.45 else ' '}")
        print(f"{r_n:2d} {AN.L_NULL + np.log(r_n):6.2f}  " + "      ".join(cells))
    print("* = clears the 0.45 mutability cutoff")


if __name__ == "__main__":
    main()
