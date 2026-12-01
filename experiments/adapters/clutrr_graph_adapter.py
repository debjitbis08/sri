"""Stateless < 60 LOC dumb I/O adapter for CLUTRR clean graphs (`k = 2..6`).

Maps `data/phase_g/clutrr/{train,test}.csv` story graphs to opaque integer relation IDs
and `RelState` objects with zero reasoning, search, or hardcoded kinship rules.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path

from src.general_core.types import GoalLiteral, RelState


class ClutrrGraphAdapter:
    """Stateless loader converting CLUTRR graph CSV rows into opaque integer triples & `RelState`."""

    def __init__(self, data_dir: Path | str = "data/phase_g/clutrr") -> None:
        self.data_dir = Path(data_dir)
        self.rel_to_id: dict[str, int] = {}

    def _intern_rel(self, name: str) -> int:
        if name not in self.rel_to_id:
            self.rel_to_id[name] = len(self.rel_to_id)
        return self.rel_to_id[name]

    def load_split(self, split: str, *, k_values: tuple[int, ...] = (2, 3, 4, 5, 6), limit: int = 300) -> list[dict]:
        path = self.data_dir / f"{split}.csv"
        allowed = {f"task_1.{k}" for k in k_values}
        rows: list[dict] = []
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for rec in csv.DictReader(fh):
                tname = rec.get("task_name", "")
                if tname not in allowed:
                    continue
                edges_raw = ast.literal_eval(rec["story_edges"])
                etypes = ast.literal_eval(rec["edge_types"])
                q_src, q_dst = ast.literal_eval(rec["query_edge"])
                tgt_id = self._intern_rel(rec["target_text"].strip())
                triples = [
                    (int(u), self._intern_rel(et.strip()), int(v))
                    for (u, v), et in zip(edges_raw, etypes)
                ]
                ents = tuple(sorted({e for u, _r, v in triples for e in (u, v)} | {int(q_src), int(q_dst)}))
                state = RelState(
                    entities=ents,
                    disc_attrs={e: {} for e in ents},
                    cont_attrs={},
                    edges=frozenset(triples),
                    goal=(GoalLiteral("edge_present", int(q_src), tgt_id, int(q_dst), dst_is_entity=True),),
                )
                rows.append(
                    {
                        "k": int(tname.split(".")[-1]),
                        "edges": triples,
                        "query_src": int(q_src),
                        "query_dst": int(q_dst),
                        "target_rel": tgt_id,
                        "state": state,
                    }
                )
                if len(rows) >= limit:
                    break
        return rows
