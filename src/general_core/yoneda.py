"""Engine 4 (Milestone H.1a): Compact deterministic Yoneda operator-response typing (< 64 KB).

Implements Section 4.1.1(2) and Section 4.4(1) of `docs/phase-h-general-core-reset.md`:
each entity and `(attr_c, val_v)` pair accumulates an empirical interaction signature
recording which `(act_id, mode_id)` transitions it undergoes, enables as an attachment/arg,
or blocks as a neighbor. Equivalent symbols cluster into latent types invariant to Alien-ID
scrambling and guide literal ranking and AC-3 domain ordering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


@dataclass
class YonedaTypeProfiler:
    """Empirical operator-response profile tracker (strictly deterministic, SGD-free).

    Tracks three interaction channels per `(attr_id, attr_val)` pair:
      - `undergoes`: `(act_id, mode_id)` transitions where an entity with `(attr_id==val)` was mutated.
      - `enables`:   `(act_id, mode_id)` transitions where an entity with `(attr_id==val)` was an arg
                     or 1-hop attached witness during a successful transition.
      - `blocks`:    `act_id` transitions where an entity with `(attr_id==val)` was adjacent/arg
                     during a blocked (empty-delta) transition.

    Also tracks attribute-level informativity (how often each `attr_id` discriminates
    between distinct response profiles) for literal ranking and AC-3 ordering.
    """

    max_entries: int = 512
    # (attr_id, val) -> {channel_code: set of opaque response signatures}
    # Channels: 0=undergoes, 1=enables, 2=blocks
    _profiles: dict[tuple[int, int], dict[int, set[tuple[int, int]]]] = field(default_factory=dict)
    _counts: dict[tuple[int, int], int] = field(default_factory=dict)

    def record_observation(
        self,
        *,
        disc_attrs: dict[int, dict[int, int]],
        act_id: int,
        mode_id: int,
        mutated_entities: Iterable[int],
        witness_entities: Iterable[int],
        blocked_entities: Iterable[int],
    ) -> None:
        sig = (int(act_id), int(mode_id))
        for channel, ents in (
            (0, mutated_entities),
            (1, witness_entities),
            (2, blocked_entities),
        ):
            for eid in ents:
                ad = disc_attrs.get(eid)
                if not ad:
                    continue
                for ak, av in ad.items():
                    key = (int(ak), int(av))
                    if key not in self._profiles:
                        if len(self._profiles) >= self.max_entries:
                            continue
                        self._profiles[key] = {0: set(), 1: set(), 2: set()}
                        self._counts[key] = 0
                    self._profiles[key][channel].add(sig)
                    self._counts[key] += 1

    def signature(self, attr_id: int, attr_val: int) -> tuple[frozenset[tuple[int, int]], ...]:
        prof = self._profiles.get((int(attr_id), int(attr_val)))
        if prof is None:
            empty: frozenset[tuple[int, int]] = frozenset()
            return (empty, empty, empty)
        return (frozenset(prof[0]), frozenset(prof[1]), frozenset(prof[2]))

    def latent_type_id(self, attr_id: int, attr_val: int) -> int:
        """Return a stable canonical integer cluster ID for `(attr_id, attr_val)` based on its
        Yoneda response signature (invariant to raw ID values)."""
        sig = self.signature(attr_id, attr_val)
        if not any(sig):
            return -1
        # Map distinct nonempty signatures in insertion order of first-seen profile
        seen: dict[tuple[frozenset[tuple[int, int]], ...], int] = {}
        for k, prof in self._profiles.items():
            s = (frozenset(prof[0]), frozenset(prof[1]), frozenset(prof[2]))
            if any(s) and s not in seen:
                seen[s] = len(seen)
        return seen.get(sig, -1)

    def attr_discriminative_score(self, attr_id: int) -> float:
        """Higher score if values of `attr_id` produce distinct operator-response signatures."""
        sigs: set[tuple[frozenset[tuple[int, int]], ...]] = set()
        total_events = 0
        for (ak, av), prof in self._profiles.items():
            if ak == attr_id:
                s = (frozenset(prof[0]), frozenset(prof[1]), frozenset(prof[2]))
                if any(s):
                    sigs.add(s)
                    total_events += self._counts.get((ak, av), 0)
        if not sigs:
            return 0.0
        # Distinct response classes + bounded log evidence weight
        return float(len(sigs)) + min(1.0, total_events / 20.0)

    def relevance_for_action(self, attr_id: int, attr_val: int, act_id: int) -> float:
        """Score how strongly `(attr_id == attr_val)` participates in `act_id`."""
        prof = self._profiles.get((int(attr_id), int(attr_val)))
        if prof is None:
            return 0.0
        score = 0.0
        if any(a == act_id for a, _ in prof[0]):
            score += 2.0
        if any(a == act_id for a, _ in prof[1]):
            score += 1.5
        if any(a == act_id for a, _ in prof[2]):
            score += 2.5
        return score

    def entity_priority(self, disc_attrs_for_ent: dict[int, int], act_id: int | None = None) -> float:
        """Priority score for AC-3 domain ordering (higher = more active/interactive entity)."""
        if not disc_attrs_for_ent:
            return 0.0
        total = 0.0
        for ak, av in disc_attrs_for_ent.items():
            if act_id is not None:
                total += self.relevance_for_action(ak, av, act_id)
            else:
                prof = self._profiles.get((int(ak), int(av)))
                if prof is not None:
                    total += 1.5 * len(prof[0]) + 1.0 * len(prof[1]) + 0.25 * len(prof[2])
        return total

    def to_state_dict(self) -> dict[str, Any]:
        entries: list[list[Any]] = []
        for (ak, av), prof in self._profiles.items():
            entries.append(
                [
                    ak,
                    av,
                    self._counts.get((ak, av), 0),
                    sorted([list(x) for x in prof[0]]),
                    sorted([list(x) for x in prof[1]]),
                    sorted([list(x) for x in prof[2]]),
                ]
            )
        return {"max_entries": self.max_entries, "entries": entries}

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> "YonedaTypeProfiler":
        obj = cls(max_entries=int(data.get("max_entries", 512)))
        for ak, av, cnt, p0, p1, p2 in data.get("entries", []):
            key = (int(ak), int(av))
            obj._profiles[key] = {
                0: {(int(a), int(m)) for a, m in p0},
                1: {(int(a), int(m)) for a, m in p1},
                2: {(int(a), int(m)) for a, m in p2},
            }
            obj._counts[key] = int(cnt)
        return obj
