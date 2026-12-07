# Research workflow

Keep README.md focused on describing the project. Put experiment contracts,
results and research-progress updates in docs/ rather than adding them to the
README.

For new experiments and substantive extensions, follow
`docs/computation-reporting.md`: specify theoretical time/storage complexity
and collect measured computation data, including selection and tuning costs.
Keep nondeterministic timing separate from deterministic scientific results.
Do not rewrite frozen historical artifacts to retrofit this requirement;
identify missing historical cost data explicitly in comparisons. Set up and use
the phase's cost-ledger wrapper before running the very first test, gate,
diagnostic, or development command so zero pre-freeze compute goes unrecorded,
and keep diagnostic scripts inside the repository rather than running
unversioned scripts from `/tmp`.

Before freezing a new contract, review prior work as described in
`docs/literature-review.md`: name the established methods the design
corresponds to, what theory or earlier results already predict, known failure
modes and cheaper alternatives. Record shared findings in `docs/prior-work.md`.

For new core architectures and substantive extensions after Phase I.2, enforce
strict programming-language independence as specified in
`docs/language-independent-architecture.md`: represent all states, concepts,
causal structures, and skills as numerical arrays and relational-matrix
coordinates rather than host-language AST objects or string role/kind tags, and
persist checkpoints as raw numeric buffers verified by static audit.

## Generality, tuning discipline, and seed hygiene

- **General structure over disguised shortcuts:** Fix failures through general,
  domain-independent mechanisms. Never add benchmark-specific heuristics (such
  as multi-leg waypoint formulas or fixed grid/dimension assumptions),
  fabricated supervision, or weight/threshold choices that collapse a general
  module into a special-case rule or exact lookup table.
- **Never weaken tests or gates to pass:** Do not relax gate thresholds, add
  fixture warm-ups, or rewrite failing unit tests to match broken behavior
  without explicit human approval.
- **No endless tuning — stop for guidance when stuck:** Distinguish mechanical
  implementation bugs from architectural capability limits. Do not iterate
  through parameter, weight, or arbitration tweaks trying to tape over an
  architectural shortcoming. If unit tests or gates still fail after initial
  implementation and at most two targeted bug-fix passes, stop immediately,
  report the exact diagnosis (bug vs. architectural limit), and wait for user
  guidance.
- **Strict seed hygiene:** Debug mechanics on unit tests and the designated gate
  seed first. Run development curriculum seeds only after all unit tests and
  startup gates pass cleanly—never use development seeds in an inner debugging
  loop—and never run smoke or confirmation seeds without explicit user approval
  on a clean git commit.
