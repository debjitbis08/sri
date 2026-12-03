# Research workflow

Keep README.md focused on describing the project. Put experiment contracts,
results and research-progress updates in docs/ rather than adding them to the
README.

For new experiments and substantive extensions, follow
`docs/computation-reporting.md`: specify theoretical time/storage complexity
and collect measured computation data, including selection and tuning costs.
Keep nondeterministic timing separate from deterministic scientific results.
Do not rewrite frozen historical artifacts to retrofit this requirement;
identify missing historical cost data explicitly in comparisons.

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
