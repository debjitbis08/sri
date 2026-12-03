# Host-language independence for core architectures

Effective 2026-12-03. Applies to all new core packages, experiment contracts,
and substantive architectural extensions after frozen Phase I.2
(`src/phase_i2_core/`, SHA-256 `4bbf760b...`). Frozen historical code and
artifacts remain unchanged.

The intelligence architecture must be independent of the programming language
used to run it. Python, NumPy, PyTorch, and BLAS serve strictly as a numerical
execution substrate—never as a representational medium or semantic crutch.

## Core invariants

1. **Numerical arrays and explicit algebra only.** Represent all internal
   states, entity codes, relational operators, invented predicates, latent
   beliefs, causal dependencies, and constructed skills as fixed-rank numerical
   arrays (`float32`, `float64`, `int32`, `int16`, `uint8`) updated by explicit
   mathematical operations (matrix/tensor contractions, elementwise
   nonlinearities, reductions, top-$k$/thresholding, and flat index-table
   reads/writes). Do not represent learned knowledge as host-language AST
   classes, closures, dynamic object graphs, string-keyed dictionaries,
   reflection, or `isinstance` dispatch.

2. **Zero semantic strings in core logic.** Core perception, state filtering,
   alignment, planning, exploration, and skill construction/execution must
   contain zero semantic string tags or string-literal branches (for example,
   no `"STATE_TOGGLE"`, `"disc_eq"`, `"colocate"`, or `"WitnessAttrMatch"`
   checks). Translating the array equations line-by-line into a language with
   no string type and no object system (such as plain C, Fortran, or WGSL) must
   preserve identical state transitions, learned libraries, and action choices
   up to floating-point associativity. Boundary adapters may translate external
   benchmark interfaces into numeric tensors at the perimeter only.

3. **Relational operator matrices as the shared coordinate space.** Primitives,
   invented predicates, and constructed skills must inhabit the same numerical
   operator substrate—such as shared-basis operator codes $(c_f, c_b)$
   generating $M_{s,k} = \sum_h (c_{f,skh} B_h + c_{b,skh} B_h^\top)$ together
   with operator-response geometry $[\|M_s E\|_2, \|M_s^\top E\|_2]$. Cross-task
   role alignment and entity typing must be computed from these numerical
   operator invariants rather than discrete string role enums. Where multi-step
   temporal skills require intermediate entity snapping, variable-horizon
   subgoals, or conditional guards (which single matrix products $M_2 M_1$
   cannot express), store them as fixed-width numeric microcode tables indexing
   directly into the operator-matrix bank alongside a learned skill-level
   operator slot.

4. **Raw numeric persistence and mechanical audit.** Persistent checkpoints
   must serialize strictly as raw typed numeric buffers behind a compact binary
   header (zero JSON strings, pickled objects, or serialized ASTs). Every new
   contract runner must run an automated AST/static check on its core package
   verifying the absence of semantic string-literal branching and host-AST
   skill dispatch.
