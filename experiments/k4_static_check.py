"""Development static check for src/phase_k4_core (no third-party linters).

Reports, per core file:
  * module-alias attribute references (e.g. PB.foo) whose target does not define the name;
  * `self.<name>` reads in a class body that no method of the class assigns and that is not a method/class attribute;
  * bare names that are neither builtins, module globals, imports, parameters nor locals (scope-approximate).
Exit status 1 if anything is reported. Diagnostic only; no seeds, no worlds.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "src" / "phase_k4_core"


def _aliases(tree: ast.Module) -> dict[str, str]:
    out = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            for a in node.names:
                if node.module is None:
                    out[a.asname or a.name] = a.name
    return out


def _module_attrs(tree: ast.Module, file: Path) -> list[str]:
    problems = []
    for alias, mod in _aliases(tree).items():
        m = importlib.import_module(f"src.phase_k4_core.{mod}")
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == alias
                    and not hasattr(m, node.attr)):
                problems.append(f"{file.name}:{node.lineno}: {alias}.{node.attr} not defined in {mod}")
    return problems


def _self_attrs(tree: ast.Module, file: Path) -> list[str]:
    problems = []
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        defined = set()
        for n in cls.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined.add(n.name)
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in tg:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            defined.add(x.id)
        for n in ast.walk(cls):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self" \
                    and isinstance(n.ctx, ast.Store):
                defined.add(n.attr)
        for n in ast.walk(cls):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self" \
                    and isinstance(n.ctx, ast.Load) and n.attr not in defined:
                problems.append(f"{file.name}:{n.lineno}: self.{n.attr} never assigned in class {cls.name}")
    return problems


def _bare_names(tree: ast.Module, file: Path) -> list[str]:
    glob = set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                glob.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            glob.add(node.name)
            if not isinstance(node, ast.ClassDef):
                for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
                    glob.add(a.arg)
                if node.args.vararg:
                    glob.add(node.args.vararg.arg)
                if node.args.kwarg:
                    glob.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            glob.add(node.id)
        elif isinstance(node, ast.arg):
            glob.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            glob.add(node.name)
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in glob:
            problems.append(f"{file.name}:{node.lineno}: name {node.id} undefined")
    return problems


def main() -> int:
    sys.path.insert(0, str(ROOT))
    problems = []
    for f in sorted(CORE.glob("*.py")):
        tree = ast.parse(f.read_text())
        problems += _module_attrs(tree, f) + _self_attrs(tree, f) + _bare_names(tree, f)
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s)")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
