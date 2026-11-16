"""Compile LLM-written rule code under an allow-list.

Guards against accidents (I/O, stray imports, `while` loops), not against a malicious author. There is
no time limit, so a very long `for` loop can still stall synthesis.
"""
from __future__ import annotations

import ast
import builtins
import fractions
import inspect
import itertools
import math
from types import SimpleNamespace
from typing import Callable


class UnsafeCode(ValueError):
    pass


def _facade(module, names) -> SimpleNamespace:
    return SimpleNamespace(**{name: getattr(module, name) for name in names})


MODULES = {
    "math": _facade(math, [name for name in dir(math) if not name.startswith("_")]),
    "itertools": _facade(itertools, ["chain", "combinations", "combinations_with_replacement", "permutations",
                                     "product"]),
    "fractions": _facade(fractions, ["Fraction"]),
}
SAFE_BUILTINS = {name: getattr(builtins, name) for name in (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset", "int", "isinstance",
    "len", "list", "map", "max", "min", "pow", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple",
    "zip", "ArithmeticError", "Exception", "IndexError", "KeyError", "TypeError", "ValueError", "ZeroDivisionError",
)}
BANNED_NODES = (ast.While, ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom)
TOP_LEVEL_NODES = (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Assign)


class _Guard(ast.NodeTransformer):
    """Rejects banned syntax and turns allowed imports into names provided directly."""

    def __init__(self):
        self.provided = {"math": MODULES["math"], "itertools": MODULES["itertools"],
                         "Fraction": fractions.Fraction}

    def generic_visit(self, node):
        if isinstance(node, BANNED_NODES):
            raise UnsafeCode(f"banned syntax: {type(node).__name__}")
        return super().generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name not in MODULES:
                raise UnsafeCode(f"import {alias.name}")
            self.provided[alias.asname or alias.name] = MODULES[alias.name]
        return ast.Pass()

    def visit_ImportFrom(self, node):
        facade = MODULES.get(node.module)
        for alias in node.names:
            if facade is None or not hasattr(facade, alias.name):
                raise UnsafeCode(f"from {node.module} import {alias.name}")
            self.provided[alias.asname or alias.name] = getattr(facade, alias.name)
        return ast.Pass()

    def visit_Attribute(self, node):
        if node.attr.startswith("_"):
            raise UnsafeCode(f"private attribute {node.attr}")
        return self.generic_visit(node)

    def visit_Name(self, node):
        if node.id.startswith("__"):
            raise UnsafeCode(f"dunder name {node.id}")
        return node


def compile_source(source: str) -> dict[str, Callable]:
    """Execute `source` in a restricted namespace and return its functions by name."""
    tree = ast.parse(source)
    for node in tree.body:
        is_docstring = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if not isinstance(node, TOP_LEVEL_NODES) and not is_docstring:
            raise UnsafeCode(f"top-level {type(node).__name__}")
    guard = _Guard()
    tree = ast.fix_missing_locations(guard.visit(tree))
    namespace = {"__builtins__": SAFE_BUILTINS, **guard.provided}
    exec(compile(tree, "<llm-rules>", "exec"), namespace)
    return {name: value for name, value in namespace.items() if inspect.isfunction(value)}
