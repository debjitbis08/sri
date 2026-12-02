# Universal construction, abstraction and reuse

Date: 2026-12-02. Discussion note, not an experiment contract or an empirical
claim. No code, frozen contracts, or experimental receipts changed.

## Sources and evidence

Searches: `von Neumann general logical theory automata constructor A copying B
instruction I D 1951`; `DreamCoder growing generalizable interpretable knowledge
library abstraction program synthesis 2021 paper`; `"von Neumann" "general and
logical" pdf automata`. Primary sources checked:

- **[read: relevant passage]** von Neumann, *The General and Logical Theory of
  Automata* (1951), self-reproduction construction, printed pp. 315–317 in
  [Collected Works scan](https://www.cs.jhu.edu/~basu/Papers/VonNeumann1951.pdf).
  A constructs an automaton from its instruction; B copies the instruction; C
  coordinates construction, instruction insertion and separation. Supplying the
  combined system's description closes the reproductive loop. This is a
  construction argument in an idealized component reservoir, not a learning
  algorithm or an empirical result about abstraction.
- **[abstract]** Ellis et al., [DreamCoder](https://arxiv.org/abs/2006.08381):
  learns programs, extends a language with reusable abstractions, and learns
  neural search guidance through wake/sleep. This supplies a direct established
  connection to library learning. Its abstract does not establish transfer to
  this project's online, partially observed relational environments.

## Project interpretation

**[derived]** Construction and reproduction are separate. Removing the copying
and offspring-packaging loop does not remove description-driven construction.
Repeatedly reading a retained description is sufficient for repeated
construction; reproducing the whole constructor is unnecessary. A constructor
that remains universal for a class containing itself can still construct its own
structure if supplied that description. Omitting reproduction is different from
proving self-construction impossible. Universality is relative to a specified
constructible class and resources, not a claim of unrestricted real-world power.

**[analogy; untested project hypothesis]** Treat learned operators and predicates
as components, a typed relational program as a description, and a generic
interpreter/compiler as the constructor of an executable module. This is a
software analogy; executing a program is not automatically physical universal
construction. A bounded compositional compiler is the appropriate initial claim.

**[read: local code]** `src/phase_i_core/skill_library.py` defines
`DeclarativeSkillSpec` with role information, admission evidence and utility.
It also enumerates five skill kinds; `planner.py::_expand_gate1_skills` branches
on these kinds. The inspected working tree has ongoing code changes, so this
observation describes the current files, not a new audit of a frozen revision.
The Phase H-Op boundary checkpoint identifies fixed vocabulary and non-executable
macro telemetry as limitations; Phase I adds predicate, latent-state and skill
invention. The v3 contract documents remediation, not confirmed general success.

**[derived]** A useful next distinction is between selecting/filling a predefined
skill family and discovering a new executable composition with no new handler.
Construction provides an execution interface; induction must still discover
descriptions, role binding must ground them, and validation must establish their
applicability. Neither compositional expressivity nor a short description proves
that a learned abstraction will generalize.

## Candidate direction, not a frozen proposal

**[analogy; untested]** Use typed descriptions containing role parameters,
preconditions, effects, termination, and a body built from calls, sequencing,
guards and bounded iteration. Permit references to previously admitted modules.
Retain shared module descriptions and parameters; allocate separate execution
state per invocation. Keep neural primitive learning and uncertainty checking.
The explicit construction grammar is an architectural prior and must be disclosed.

An illustrative reusable pattern is obtaining an enabling resource, establishing
a relation to a target, then applying an operator. Transfer from a key/lock to a
catalyst/reaction requires observed matching causal structure; surface similarity
alone is insufficient. A constructor cannot infer a missing hidden state variable
without the evidence and discovery machinery required by V2.

**[derived]** The cheaper comparator is a generic interpreter for the same
descriptions. Compilation must justify its added storage/construction cost.
Additional controls: current fixed-family skills; no reusable library; and flat
macros without parameterized roles. A future test should hold out compositions
and role renamings, then check successful reuse without new family-specific code,
negative transfer, retention, and unrelated-task search overhead. Library growth
can increase branching; incorrect role binding and stale preconditions can make
reuse harmful. Keep admission, utility measurement and eviction.

**[derived: conditional cost model]** For an acyclic typed description DAG with
L nodes and E edges, fixed-arity local checks and shared references permit
structural validation/instantiation in O(L+E) time and space. This excludes
semantic verification, role-assignment search, neural parameter allocation and
execution. Enumerating b choices at each of depth d positions can cost O(b^d);
construction does not remove induction cost. A future contract must account for
all candidate search, fitting, validation, binding, compilation, retained library
bytes and per-call workspace, compare total cost over Q uses, and keep measured
timing separate from deterministic results per computation-reporting.md. No
experiment was run here and no speedup or measured cost is claimed.
