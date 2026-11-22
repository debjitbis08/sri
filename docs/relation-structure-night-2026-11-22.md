# Relation structure: overnight studies of 2026-11-22 (summary)

The user's direction (2026-11-22, about 02:00): "We should not hard code meta relations such as transpose. It should
be representable, let the training discover it ... I want a structure capable of representing any relation. And a
model should be able to learn such representations. There should be relation level 'overlap' happening internally."
Then: "Run as many studies you can by morning." Every design below was mine; each study has a frozen contract
committed before its run, and a results document.

## What was asked of a relation structure

Three things, tested separately:

1. **Representable**: with every shared parameter frozen after training, a code alone reaches the relation.
2. **Discovered**: the code is found from a few rows of the relation (k = 4 or 12 of 48), better than a new relation of
   the same density fitted the same way (the matched control), with nothing saying which trained relation it overlaps.
3. **Held internally**: relations that overlap have related codes, by a consistent operation, without being told.

Overlap types: converse, intersection, union, composition; and, on the split code fixture, `child` as `parent`
reversed and `near` as `step` both ways.

## Studies

| Study | Question | Outcome |
|---|---|---|
| [Relation overlap v1](relation-overlap-v1-results.md) | which of four standard relation spaces reach converse, intersection, union | bilinear spaces (`linear` TuckER bank, `heads` shared bilinear heads): union discovered, intersection partial (0.75–0.77 against 0.12–0.16), no converse. Role-tagged scorer (`roles`): converse 0.85 against 0.35, does not fit. ER-MLP: neither. Post hoc: bilinear codes hold intersection and union as one learned code operation (zero-shot 0.87, 0.94) |
| [Relation role-heads v1](relation-roleheads-v1-results.md) | role-dependent argument maps before shared heads | keeps converse (0.80–0.88), loses intersection (0.33) and union (0.63): the role maps make each relation's features its own |
| [Relation two-way heads v1](relation-twoway-v1-results.md) | shared heads read by each relation in either argument order | **all three**: converse 1.00 from 12 rows (0.96 from 4; also with no converse trained), union 0.91, intersection 0.74 (partial). Trained converse codes come out as exchanged codes, untold (7–8% apart) |
| [Relation composition v1](relation-compose-v1-results.md) | composition (a then b) as a single code | not reachable in any arm (target equal to control); needs a hop |
| [Relation breadth v1](relation-breadth-v1-results.md) | does training on more relations make a frozen space general | more general (new relations up to 0.93 with all rows at m = 72), never general (0.95); breadth dilutes the overlap advantage (intersection 0.91 → 0.51 from 12 rows); converse never from few rows; a converse code map emerges with 128 pairs (0.69, post hoc) |
| [Role-heads family v1](relation-roleheads-family-v1-results.md) | role-heads on the split code withheld-child fixture | above the bank (0.40 against 0.05), bimodal: 2 of 4 seeds land near `parent`'s swapped code and answer at 0.70–0.72, 2 do not (0.05–0.13) |
| [Two-way family v1](relation-twoway-family-v1-results.md) | two-way heads on the withheld-child fixture | frozen threshold rule: not answered (0.16; wrong rule for this structure, my error). At threshold 0: `child` 0.89–1.00, `near` 1.00 |
| [Two-way family confirmation v1](relation-twoway-family-confirm-v1-results.md) | threshold 0 fixed, fresh seeds | **every reading passes**: withheld `child` 0.94–1.00, rejection 1.00, every parent ranked first; `near` 1.00 |
| [Two-way breadth v1](relation-twoway-breadth-v1-results.md) | `twoway` at 40 and 160 relations | converse still exact by code and found from 12 rows at 160 (0.89–0.92), not from 4 (0.63); intersection and union dilute as in `heads` |
| [Two-way bind v1](relation-twoway-bind-v1-results.md) | a new context bound by fitting only its table | placed; `child` ranked right (0.96–1.00) and answered only 0.61–0.94: direction transfers, scale does not |

## What the night shows

- **[evidence]** Intersection and union of relations come from shared features: if every relation is a weighted
  combination of the same pair features, a new combination is a few coordinates away, and the trained codes hold the
  operation consistently.
- **[evidence]** Converse comes from letting a relation choose the order in which it reads its arguments. Where that
  choice is part of the code, converse is found from a few rows, even when no converse was trained, and the trained
  converse pairs end up as exchanged codes without being told.
- **[evidence]** The two must be combined in the right order: shared features first, order choice per feature
  (`twoway`). Role maps before the features (`roleheads`) lose the shared features.
- **[evidence]** On the split code fixture this fixes the direction of an untaught `child` completely (ranked first
  1.00, agreement with `parent` reversed 0.98–1.00) and answers it at the trained threshold on jointly trained
  tables (confirmation 0.94–1.00), with `near` at 1.00. On a table bound afterwards the scale does not follow
  (0.61–0.94).
- **[evidence]** Breadth and overlap pull against each other in a fixed code space: more training relations make
  unrelated relations more reachable and overlapping ones less special. Even `twoway`'s converse, exact by
  construction, is found from 4 rows only at small breadth (0.97 at 40 relations, 0.63 at 160).
- **[evidence]** Composition is not a pointwise overlap and is not held by any single-code space here; it belongs to
  hops.

## For the user to decide

1. **Is reading features in either argument order "hard-coding transpose"?** `twoway` gives no converse operation
   and never says which relations are converses; but every feature is available in both orders, which makes the
   transpose of every relation reachable by construction. The `roles` and `roleheads` arms learn continuous role
   vectors instead and are weaker. For relations with more arguments the general form is reading features under any
   assignment of arguments to slots.
2. **Whether to move the line's relation operators to a shared-feature, two-order space**, keeping hops for
   composition. Open there: set queries (the heads are nonlinear in the source, so a set is not a sum of members),
   chains, and the score scale on bound tables.
3. **How new relation codes are formed.** Few-row discovery dilutes with breadth in every arm; a learned encoder from
   examples (MetaR-style) or a search over combinations of trained codes is the likely next piece.
4. **The threshold**: the threshold rule adopted after threshold rule v1 is wrong for `twoway` (it only lowers the
   bar); threshold 0 worked on jointly trained tables.

## Computation

About 40 CPU hours across ten studies, their probes and the stopped first breadth run, on the 6-core Ryzen 5 3600, often oversubscribed (several runs
at once); per-study figures are in each results document.
