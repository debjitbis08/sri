"""Deterministic `ParseSlate` -> `Numeric ParseSlate` perimeter adapter for Phase K.8.

Freezes the exact padded array shapes, `LemmaTable` namespace ownership,
deterministic binary discourse-tree projection, attachment-ambiguity candidate
selection (`alt_attachments[0]`), and structural validation checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

K_ALT = 2
M_MAX = 8
F_MAX = 8
E_MAX = 8

STATUS_OK = 0
STATUS_OK_AMBIGUOUS = 1
STATUS_UNSUPPORTED_GRAPH = 2
STATUS_UNSUPPORTED_CONSTRUCTION = 3
STATUS_EMPTY_PARSE = 4

STATUS_NAMES = {
    STATUS_OK: "OK",
    STATUS_OK_AMBIGUOUS: "OK_AMBIGUOUS",
    STATUS_UNSUPPORTED_GRAPH: "UNSUPPORTED_GRAPH",
    STATUS_UNSUPPORTED_CONSTRUCTION: "UNSUPPORTED_CONSTRUCTION",
    STATUS_EMPTY_PARSE: "EMPTY_PARSE",
}

_NUMERAL_WORDS = frozenset({"one", "two", "three", "four", "1", "2", "3", "4"})
# Syntactic precedence when a single head frame has both `conj` and `advcl` children:
# lower number binds tighter (wrapped first into inner binary node).
_EDGE_PRECEDENCE = {
    "TEMPORAL_THEN": 0,
    "CONJ": 0,
    "CONTRAST": 0,
    "TEMPORAL_AFTER": 1,
    "TEMPORAL_BEFORE": 1,
    "CONDITIONAL": 1,
    "CAUSAL": 1,
}


class LemmaTable:
    """Perimeter-owned monotonic `lemma_str -> opaque int64 ID` namespace (`0` = pad)."""

    def __init__(self, initial_lemmas: tuple[str, ...] = ()) -> None:
        self._str_to_id: dict[str, int] = {}
        self._id_to_str: dict[int, str] = {}
        self.v_known: int = 0
        for lem in initial_lemmas:
            self.lookup_or_add(lem)
        self.v_known = len(self._str_to_id)

    def lookup_or_add(self, lemma: str | None) -> int:
        if not lemma:
            return 0
        key = lemma.strip().lower()
        if not key:
            return 0
        if key not in self._str_to_id:
            new_id = len(self._str_to_id) + 1
            self._str_to_id[key] = new_id
            self._id_to_str[new_id] = key
        return self._str_to_id[key]

    def is_unseen(self, lemma_id: int) -> bool:
        return lemma_id > self.v_known

    def decode(self, lemma_id: int) -> str:
        return self._id_to_str.get(int(lemma_id), "<pad>" if lemma_id == 0 else f"<id:{lemma_id}>")

    def snapshot(self) -> dict[str, int]:
        return dict(self._str_to_id)


@dataclass(frozen=True)
class NumericParseSlate:
    """Frozen fixed-rank numeric perimeter arrays (zero strings, zero hidden vectors)."""

    mentions: np.ndarray        # (K_ALT, M_MAX, 6) int64
    frames: np.ndarray          # (K_ALT, F_MAX, 7) int64
    discourse_edges: np.ndarray # (K_ALT, E_MAX, 4) int64
    root_node_id: np.ndarray    # (K_ALT,) int64
    alt_valid: np.ndarray       # (K_ALT,) uint8
    tag_margin: float           # single utterance-level token-tagging uncertainty
    projection_status: int      # STATUS_* code


def empty_numeric_parseslate(status: int, tag_margin: float = 0.0) -> NumericParseSlate:
    return NumericParseSlate(
        mentions=np.zeros((K_ALT, M_MAX, 6), dtype=np.int64),
        frames=np.zeros((K_ALT, F_MAX, 7), dtype=np.int64),
        discourse_edges=np.zeros((K_ALT, E_MAX, 4), dtype=np.int64),
        root_node_id=np.zeros((K_ALT,), dtype=np.int64),
        alt_valid=np.zeros((K_ALT,), dtype=np.uint8),
        tag_margin=float(tag_margin),
        projection_status=int(status),
    )


def validate_numeric_parseslate(nps: NumericParseSlate) -> list[str]:
    """Verify exact shapes, dtypes, zero-padding, invalid-slot zeroing, and ID references."""
    errors: list[str] = []
    if nps.mentions.shape != (K_ALT, M_MAX, 6) or nps.mentions.dtype != np.int64:
        errors.append(f"bad mentions shape/dtype: {nps.mentions.shape}/{nps.mentions.dtype}")
    if nps.frames.shape != (K_ALT, F_MAX, 7) or nps.frames.dtype != np.int64:
        errors.append(f"bad frames shape/dtype: {nps.frames.shape}/{nps.frames.dtype}")
    if nps.discourse_edges.shape != (K_ALT, E_MAX, 4) or nps.discourse_edges.dtype != np.int64:
        errors.append(f"bad discourse_edges shape/dtype: {nps.discourse_edges.shape}/{nps.discourse_edges.dtype}")
    if nps.root_node_id.shape != (K_ALT,) or nps.root_node_id.dtype != np.int64:
        errors.append(f"bad root_node_id shape/dtype: {nps.root_node_id.shape}/{nps.root_node_id.dtype}")
    if nps.alt_valid.shape != (K_ALT,) or nps.alt_valid.dtype != np.uint8:
        errors.append(f"bad alt_valid shape/dtype: {nps.alt_valid.shape}/{nps.alt_valid.dtype}")
    if errors:
        return errors

    for k in range(K_ALT):
        if nps.alt_valid[k] == 0:
            if (
                np.any(nps.mentions[k] != 0)
                or np.any(nps.frames[k] != 0)
                or np.any(nps.discourse_edges[k] != 0)
                or int(nps.root_node_id[k]) != 0
            ):
                errors.append(f"alt {k} marked invalid but contains non-zero entries")
            continue

        # Collect valid mention IDs
        m_ids: set[int] = set()
        for row in nps.mentions[k]:
            mid = int(row[0])
            if mid == 0:
                if np.any(row != 0):
                    errors.append(f"alt {k} padded mention row has non-zero columns")
            else:
                if mid in m_ids:
                    errors.append(f"alt {k} duplicate mention_id {mid}")
                m_ids.add(mid)

        # Collect valid frame IDs & check mention references
        f_ids: set[int] = set()
        for row in nps.frames[k]:
            fid = int(row[0])
            if fid == 0:
                if np.any(row != 0):
                    errors.append(f"alt {k} padded frame row has non-zero columns")
            else:
                if fid in f_ids:
                    errors.append(f"alt {k} duplicate frame_id {fid}")
                f_ids.add(fid)
                for col_idx, col_name in ((2, "arg0_mention"), (3, "arg1_mention"), (5, "prep_arg_mention")):
                    ref = int(row[col_idx])
                    if ref != 0 and ref not in m_ids:
                        errors.append(f"alt {k} frame {fid} {col_name}={ref} not in mentions")

        # Collect discourse internal node IDs & check child/root references
        internal_ids: set[int] = set()
        edge_map: dict[int, tuple[int, int]] = {}
        for row in nps.discourse_edges[k]:
            pid = int(row[0])
            if pid == 0:
                if np.any(row != 0):
                    errors.append(f"alt {k} padded edge row has non-zero columns")
            else:
                if pid in f_ids or pid in internal_ids:
                    errors.append(f"alt {k} colliding parent_node_id {pid}")
                internal_ids.add(pid)
                edge_map[pid] = (int(row[1]), int(row[2]))
        all_nodes = f_ids | internal_ids
        for pid, (lc, rc) in edge_map.items():
            if lc == pid or rc == pid:
                errors.append(f"alt {k} edge {pid} self-reference ({lc}, {rc})")
            if lc == rc:
                errors.append(f"alt {k} edge {pid} duplicate child {lc}")
            if lc not in all_nodes or rc not in all_nodes:
                errors.append(f"alt {k} edge {pid} references missing child ({lc}, {rc})")
        root = int(nps.root_node_id[k])
        if root == 0 or root not in all_nodes:
            errors.append(f"alt {k} root_node_id={root} not in node set")
        elif not errors:
            # Verify one rooted binary tree reaching every populated node exactly once
            visited: set[int] = set()
            stack: list[int] = [root]
            cycle_or_shared = False
            while stack:
                nid = stack.pop()
                if nid in visited:
                    errors.append(f"alt {k} node {nid} reached more than once (cycle or shared child)")
                    cycle_or_shared = True
                    break
                visited.add(nid)
                if nid in edge_map:
                    lc, rc = edge_map[nid]
                    stack.append(lc)
                    stack.append(rc)
            if not cycle_or_shared and visited != all_nodes:
                missing = sorted(all_nodes - visited)
                errors.append(f"alt {k} unreachable populated nodes from root {root}: {missing}")

    return errors


def _build_binary_discourse_tree(
    n_frames: int,
    edges: list[Any],
    lemma_table: LemmaTable,
) -> tuple[list[tuple[int, int, int, int]], int] | None:
    """Deterministically project directed `DiscourseEdge`s into a binary tree.

    Returns `(edge_rows, root_node_id)` with 1-based frame IDs `1..n_frames` and
    internal node IDs `n_frames+1..`, or `None` if the graph is cyclic,
    disconnected, or exceeds `E_MAX`.
    """
    if n_frames == 1:
        if edges:
            return None
        return [], 1

    # Require a rooted directed spanning tree over 0..n_frames-1
    if len(edges) != n_frames - 1:
        return None

    in_deg = [0] * n_frames
    children: dict[int, list[Any]] = {i: [] for i in range(n_frames)}
    for e in edges:
        if not (0 <= e.src_frame_id < n_frames and 0 <= e.dst_frame_id < n_frames):
            return None
        if e.src_frame_id == e.dst_frame_id:
            return None
        in_deg[e.dst_frame_id] += 1
        children[e.src_frame_id].append(e)

    roots = [i for i, d in enumerate(in_deg) if d == 0]
    if len(roots) != 1 or any(d > 1 for d in in_deg):
        return None
    root_f = roots[0]

    # Cycle / reachability check via DFS
    visited: set[int] = set()
    edge_rows: list[tuple[int, int, int, int]] = []
    next_node_id = n_frames + 1

    def dfs(fid: int) -> int | None:
        nonlocal next_node_id
        if fid in visited:
            return None
        visited.add(fid)
        cur_node = fid + 1  # 1-based leaf frame_id
        # Sort outgoing edges deterministically by syntactic precedence then dst_frame_id
        ordered = sorted(
            children[fid],
            key=lambda e: (_EDGE_PRECEDENCE.get(e.kind, 2), e.dst_frame_id),
        )
        for e in ordered:
            child_node = dfs(e.dst_frame_id)
            if child_node is None:
                return None
            parent_id = next_node_id
            next_node_id += 1
            rel_id = lemma_table.lookup_or_add(e.marker)
            edge_rows.append((parent_id, cur_node, child_node, rel_id))
            cur_node = parent_id
        return cur_node

    root_node = dfs(root_f)
    if root_node is None or len(visited) != n_frames or len(edge_rows) > E_MAX:
        return None
    return edge_rows, root_node


def _project_single_slate(
    slate: Any,
    lemma_table: LemmaTable,
    *,
    alt_attachment: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Project one `ParseSlate` (optionally applying one alt_attachment) into 1 candidate slot.

    Returns `(mentions_k, frames_k, edges_k, root_node_id, status)`.
    """
    mentions_k = np.zeros((M_MAX, 6), dtype=np.int64)
    frames_k = np.zeros((F_MAX, 7), dtype=np.int64)
    edges_k = np.zeros((E_MAX, 4), dtype=np.int64)

    n_frames = len(slate.frames)
    if n_frames == 0:
        return mentions_k, frames_k, edges_k, 0, STATUS_EMPTY_PARSE
    if n_frames > F_MAX or len(slate.mentions) > M_MAX:
        return mentions_k, frames_k, edges_k, 0, STATUS_UNSUPPORTED_GRAPH

    # Detect cross-clause pronoun re-entrancy (shared argument across predicates -> unsupported)
    if n_frames > 1:
        for m in slate.mentions:
            if m.is_pronoun and len(m.coref_candidates) > 0:
                return mentions_k, frames_k, edges_k, 0, STATUS_UNSUPPORTED_CONSTRUCTION

    # Project binary discourse tree
    tree = _build_binary_discourse_tree(n_frames, list(slate.discourse_edges), lemma_table)
    if tree is None:
        return mentions_k, frames_k, edges_k, 0, STATUS_UNSUPPORTED_GRAPH
    edge_rows, root_node = tree

    # Populate mentions (1-based mention_id = m.mention_id + 1)
    for idx, m in enumerate(slate.mentions):
        mid = m.mention_id + 1
        head_id = lemma_table.lookup_or_add(m.head_lemma)
        num_lem = next((w for w in m.modifiers if w.lower() in _NUMERAL_WORDS), None)
        mod_lem = next((w for w in m.modifiers if w.lower() not in _NUMERAL_WORDS), None)
        mod_id = lemma_table.lookup_or_add(mod_lem)
        num_id = lemma_table.lookup_or_add(num_lem)
        mentions_k[idx] = [mid, head_id, mod_id, num_id, 1, 0]

    # Populate frames (1-based frame_id = f.frame_id + 1)
    for idx, f in enumerate(slate.frames):
        fid = f.frame_id + 1
        pred_id = lemma_table.lookup_or_add(f.pred_lemma)
        arg0_m = (f.arg0_mention + 1) if f.arg0_mention is not None else 0
        arg1_m = (f.arg1_mention + 1) if f.arg1_mention is not None else 0

        prep_id = 0
        prep_arg_m = 0
        if f.prep_args:
            chosen_prep, chosen_mid = f.prep_args[0]
            prep_id = lemma_table.lookup_or_add(chosen_prep)
            prep_arg_m = chosen_mid + 1

        frames_k[idx] = [fid, pred_id, arg0_m, arg1_m, prep_id, prep_arg_m, int(f.polarity)]

    for idx, row in enumerate(edge_rows):
        edges_k[idx] = list(row)

    return mentions_k, frames_k, edges_k, root_node, STATUS_OK


def project_parseslate_to_numeric(
    slate: Any,
    lemma_table: LemmaTable,
) -> tuple[NumericParseSlate, dict[str, Any]]:
    """Project `ReadingSense v1` `ParseSlate` into validated `NumericParseSlate` arrays.

    PP-attachment ambiguity rule for Milestone 1:
      The single-prep-slot `frames` schema (`prep_lemma_id, prep_arg_mention`) cannot
      faithfully represent a noun-attached vs. verb-attached PP without overwriting the
      PP's object or dropping a second PP. Any `alt_attachments` from `ReadingSense v1`
      therefore leave `alt 1` invalid (`alt_valid = [1, 0]`, zero-filled) and are counted
      honestly in `diag["n_unrepresented_alts"]` as candidate-coverage misses.
      (Controlled R1 discourse-tree alternatives remain fully representable in `alt 0/1`.)
    """
    tag_margin = float(slate.uncertainty.min_tag_margin)
    alt_atts = tuple(slate.uncertainty.alt_attachments)
    m0, f0, e0, r0, status0 = _project_single_slate(slate, lemma_table, alt_attachment=None)
    if status0 != STATUS_OK:
        nps = empty_numeric_parseslate(status0, tag_margin=tag_margin)
        errs = validate_numeric_parseslate(nps)
        if errs:
            raise ValueError(f"NumericParseSlate validation failed: {errs}")
        return nps, {"n_alt_attachments": len(alt_atts), "n_unrepresented_alts": len(alt_atts)}

    mentions = np.zeros((K_ALT, M_MAX, 6), dtype=np.int64)
    frames = np.zeros((K_ALT, F_MAX, 7), dtype=np.int64)
    edges = np.zeros((K_ALT, E_MAX, 4), dtype=np.int64)
    roots = np.zeros((K_ALT,), dtype=np.int64)
    alt_valid = np.zeros((K_ALT,), dtype=np.uint8)

    mentions[0], frames[0], edges[0], roots[0], alt_valid[0] = m0, f0, e0, r0, 1

    # Do not fabricate a corrupted PP-attachment alt 1; mark unrepresentable alts invalid
    nps = NumericParseSlate(
        mentions=mentions,
        frames=frames,
        discourse_edges=edges,
        root_node_id=roots,
        alt_valid=alt_valid,
        tag_margin=tag_margin,
        projection_status=STATUS_OK,
    )
    errs = validate_numeric_parseslate(nps)
    if errs:
        raise ValueError(f"NumericParseSlate validation failed: {errs}")
    return nps, {"n_alt_attachments": len(alt_atts), "n_unrepresented_alts": len(alt_atts)}
