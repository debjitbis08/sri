"""Mechanical audit utilities for the Frozen-Core & Dumb I/O Adapter contract (Sections 3.2 & 5.3)."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any

FORBIDDEN_ADAPTER_NAMES: frozenset[str] = frozenset(
    {
        "OBJECT_TO_IDX",
        "COLOR_TO_IDX",
        "STATE_TO_IDX",
        "IDX_TO_OBJECT",
        "IDX_TO_COLOR",
        "IDX_TO_STATE",
        "unwrapped",
        "heapq",
        "astar",
        "bfs",
        "dijkstra",
        "shortest_path",
        "plan_path",
    }
)

FORBIDDEN_ADAPTER_ATTRS: frozenset[str] = frozenset(
    {
        "unwrapped",
        "mission_instr",
        "instrs",
        "_chemistry",
        "chemistry",
        "latent_stones",
        "latent_potions",
    }
)


def compute_core_sha256(core_dir: Path | None = None) -> dict[str, Any]:
    """Compute per-file and aggregate SHA-256 over all `.py` files in `src/general_core/`."""
    root = core_dir or Path(__file__).resolve().parent
    files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    per_file: dict[str, str] = {}
    agg = hashlib.sha256()
    for fp in files:
        rel = fp.relative_to(root).as_posix()
        raw = fp.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        per_file[rel] = h
        agg.update(rel.encode("utf-8"))
        agg.update(b"\0")
        agg.update(h.encode("ascii"))
        agg.update(b"\n")
    return {
        "core_sha256": agg.hexdigest(),
        "file_count": len(files),
        "files": per_file,
    }


def count_effective_loc(source: str) -> int:
    """Count non-blank, non-comment, non-docstring physical lines."""
    lines = source.splitlines()
    # Identify docstring line ranges via AST
    tree = ast.parse(source)
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                start = node.body[0].lineno
                end = node.body[0].end_lineno or start
                doc_lines.update(range(start, end + 1))

    count = 0
    for idx, line in enumerate(lines, start=1):
        if idx in doc_lines:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        count += 1
    return count


def audit_adapter_file(path: Path, *, max_loc: int = 120) -> dict[str, Any]:
    """Static LOC and AST audit enforcing Section 3.2 dumb I/O adapter bright line."""
    source = path.read_text(encoding="utf-8")
    loc = count_effective_loc(source)
    tree = ast.parse(source, filename=str(path))

    violations: list[str] = []
    if loc >= max_loc:
        violations.append(f"Effective LOC {loc} >= max_loc {max_loc}")

    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            violations.append(f"Line {node.lineno}: `while` loop forbidden in stateless I/O adapter")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_ADAPTER_NAMES:
            violations.append(f"Line {node.lineno}: forbidden identifier `{node.id}`")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ADAPTER_ATTRS:
            violations.append(f"Line {node.lineno}: forbidden attribute access `.{node.attr}`")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "verifier" in mod or "constants" in mod:
                    violations.append(f"Line {node.lineno}: forbidden benchmark internals import `{mod}`")
                for alias in node.names:
                    if alias.name in FORBIDDEN_ADAPTER_NAMES:
                        violations.append(f"Line {node.lineno}: forbidden imported symbol `{alias.name}`")
            else:
                for alias in node.names:
                    if alias.name in FORBIDDEN_ADAPTER_NAMES:
                        violations.append(f"Line {node.lineno}: forbidden import `{alias.name}`")

    return {
        "path": str(path),
        "effective_loc": loc,
        "max_loc": max_loc,
        "passed": len(violations) == 0,
        "violations": violations,
    }
