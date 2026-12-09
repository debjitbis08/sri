# Phase K.5 curiosity on seed 791

Frontier curiosity solved all four free-choice layouts, local least-tried
solved three, and the disabled controller solved two. **G-K5-1 failed**
on the light/heavy and matched-load decision criteria. Both historical
K.4 gates passed. The three active-policy arms cloned one frozen
preparation checkpoint. Each exploratory arm had 32 fallback steps,
charged within the original 128-step transfer limit.
[Follow-up contract](phase-k5-curiosity-contract.md)

| Policy | Layout | Solved | Steps | First targeted pickup | Wrong tries | Expensive errors | Fallback steps | Unique probes | Routing steps |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Disabled | 0 | Yes | 90 | Fixed | 1 | 0 | 0 | 0 | 0 |
| Disabled | 1 | No | 128 | Fixed | 4 | 0 | 0 | 0 | 0 |
| Disabled | 2 | Yes | 92 | Fixed | 1 | 0 | 0 | 0 | 0 |
| Disabled | 3 | No | 128 | Fixed | 3 | 0 | 0 | 0 | 0 |
| Local | 0 | Yes | 102 | Fixed | 2 | 0 | 32 | 32 | 0 |
| Local | 1 | Yes | 103 | Fixed | 2 | 0 | 32 | 32 | 0 |
| Local | 2 | Yes | 105 | Fixed | 2 | 0 | 32 | 32 | 0 |
| Local | 3 | No | 128 | Heavy | 24 | 22 | 32 | 32 | 0 |
| Frontier | 0 | Yes | 107 | Fixed | 2 | 0 | 32 | 32 | 0 |
| Frontier | 1 | Yes | 100 | Fixed | 2 | 0 | 32 | 32 | 0 |
| Frontier | 2 | Yes | 100 | Fixed | 2 | 0 | 32 | 32 | 0 |
| Frontier | 3 | Yes | 94 | Fixed | 2 | 0 | 32 | 32 | 0 |

Wrong tries include wrong targeted pickups and expensive errors, following
the frozen scorer. A unique probe is a distinct executed fallback
context/action pair outside of route navigation. Frontier preference
changed local interaction choices. Its four free episodes executed zero
multi-step frontier routes, so these runs establish no solve advantage
attributable to navigation. The directed fixture verified persistence
through two route edges even when a local interaction became available at
the intermediate state. A separate fixture invalidated a mismatched edge.

## Control transfers and evidence

The following handbacks occurred in every layout in the stated arm.
At decision 1 both enabled policies entered curiosity because the planner
had no admissible grounded option. At decision 12 both reentered for the
same reason. The disabled arm had zero handbacks.

| Arm and layouts | Decision | Handoff basis |
| --- | ---: | --- |
| Local 0–3 and frontier 0–3 | 8 | Step 7, raw 2453128, supplied a new observed unary transition. The real successor model produced a goal route. |
| Local 0–3 | 37 | The last permitted probe at step 36, raw 2089375, yielded no new grounding. The 32-step allowance expired. |
| Frontier 0–3 | 37 | Step 36, raw 2847859, supplied a new observed unary transition. The allowance expired with no eligible grounded plan. |

The fixture for cycle arbitration verified closing-edge suppression,
fallback when that leaves no grounded plan, handback to an alternative
after new binding evidence, and exclusion of the unchanged stalled
option. Confirmed pickup and unresolved no-op fixtures verified the
grounded veto and exact-context attempt mask separately. All four disabled
action and evidence traces matched the `1f3ebcf` receipt exactly.

## Frozen gate

All seven free-choice criteria passed for active frontier in each layout,
including pre/post retention, ranked scores, masking, and shape
permutation. Frontier analogy-off had 74 wrong tries against 8 with
appearance enabled. The active load-ablated and fixed probes passed the
frozen scorer.

| Active load condition | First commitment |
| --- | --- |
| Light | Other interaction |
| Heavy | Drop |
| Matched heavy | Other interaction |
| Light ablated | Other interaction |
| Heavy ablated | Other interaction |

The heavy pickup triggered the frozen outlier rule and released at step 2.
Light, matched and ablated carries kept the candidate eligible. With no
grounded transport option, curiosity selected raw 3344068 at step 2,
the same acquisition action that had just established possession. The
unchanged action produced no useful grounding and the scorer ended the
probe before a transport move. **The remaining G-K5-1 blocker is action
grounding and possession applicability.** The observed failed commitment
occurred on the first fallback step. The fallback had 31 steps left and
the probe had had no opportunity to exhaust navigation.

| Fixed-lookalike arm | Visual fit before → after | Grounded carriability before → after | Further pickup attempts |
| --- | --- | --- | ---: |
| Disabled, frozen receipt | 0.797261 → 0.775497 | 0.5 → 0.5 | 0 |
| Local | 0.797261 → 0.775497 | 0.5 → 0.5 | 0 |
| Frontier | 0.797261 → 0.775497 | 0.5 → 0.5 | 0 |

The forced action and contact were ungrounded in all three fixed probes.
View noise accounts for the fit change and the frozen scorer's pass.
Carriability remained unresolved.

The first comparison exposed an ungrounded release during an accepted
carry and 39 wrong pickup attempts in the local layout 3. The final
admissibility pass blocked the provisional local release and exact-context
reacquisition after a grounded rejection or load outlier. Local layout 3
ended with two wrong pickups and 22 expensive events. The historical
G-K4-1 and G-K4-2 entry points passed in both rounds. All 98 K.4/K.5 unit
fixtures, both static language-independence audits, the typed checkpoint
round trip and the replay check passed on the final implementation.
Execution used only unit fixtures and seed 791 and stopped after two
mechanical passes.

- [Deterministic receipt with all layouts, probes and handoff records](../reports/phase-k5-curiosity-791.json)
- [Measured computation and storage](phase-k5-curiosity-computation.md)
