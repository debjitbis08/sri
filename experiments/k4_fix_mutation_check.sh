#!/usr/bin/env bash
# Mutation check for the two corrected assertions in TestPhaseK4R3aR1cFixes (docs/phase-k4-r3a-r1c-fix.md §3).
# Usage: experiments/k4_fix_mutation_check.sh <scratch worktree> ; copies the current core and tests into it, applies
# one mutation at a time to the copy, and runs the two affected tests. Each mutation must make its test fail.
set -u
WT="$1"; PY="$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python"; SRC="$(cd "$(dirname "$0")/.." && pwd)"
run() {  # name, sed expression, test
  cp "$SRC"/src/phase_k4_core/*.py "$WT/src/phase_k4_core/"; cp "$SRC/tests/test_phase_k4_dev.py" "$WT/tests/"
  if [ -n "$2" ]; then sed -i "$2" "$WT/src/phase_k4_core/planner.py"; fi
  out=$(cd "$WT" && "$PY" -m unittest "tests.test_phase_k4_dev.TestPhaseK4R3aR1cFixes.$3" 2>&1)
  echo "== $1: $(echo "$out" | tail -1) | $(echo "$out" | grep -m1 -oE 'line [0-9]+, in test_[a-z_]+')"
}
run "unmutated / passage" "" test_bound_release_is_not_probed_onto_a_passable_entity
run "unmutated / partner" "" test_excluded_pair_blocks_only_that_partner_at_each_node
# M1: exclude every verb while carrying (over-broad release filter)
run "M1 all verbs excluded while carrying" 's/        releases = (car >= 0) \& (ctx.ix_type\[a, carried_k\] == EF_DROP)/        releases = (car >= 0)/' test_bound_release_is_not_probed_onto_a_passable_entity
# M2: carried fallback for any verb (no known-release condition)
run "M2 carried partner for any verb" 's/            free = loc_ok \& ~hl \& (sp == 0) \& (car >= 0) \& rel/            free = loc_ok \& ~hl \& (sp == 0) \& (car >= 0)/' test_excluded_pair_blocks_only_that_partner_at_each_node
# M3: carried fallback even with an empty hand (car = -1 clipped to entity 0)
run "M3 release partner with empty hand" 's/            free = loc_ok \& ~hl \& (sp == 0) \& (car >= 0) \& rel/            free = loc_ok \& ~hl \& (sp == 0)/' test_excluded_pair_blocks_only_that_partner_at_each_node
# M4: no carried fallback at all
run "M4 no carried release partner" 's/            jp = np.where(free, car, jp)/            jp = jp/' test_excluded_pair_blocks_only_that_partner_at_each_node
