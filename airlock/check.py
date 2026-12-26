"""Reads a plan before it runs and lists everything wrong with it.

Nothing here has seen any data: the messages depend only on the plan and the tool
signatures, so they are safe to send back to the planner. Catching a mistake here
also means catching it before the first email goes out, not after.
"""

from __future__ import annotations

import ast
import difflib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .tools import Tool

MUTATORS = {"append", "extend", "insert", "remove", "clear", "sort", "reverse", "add", "update", "discard"}
KEY_FUNCTIONS = {"sorted", "min", "max"}
IMPORTS_IGNORED = {"datetime", "typing", "__future__"}

STATEMENTS = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.If, ast.For, ast.While,
              ast.Break, ast.Continue, ast.Pass, ast.Import, ast.ImportFrom)
EXPRESSIONS = (ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.Slice, ast.Call, ast.keyword,
               ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.List, ast.Tuple, ast.Dict,
               ast.Set, ast.JoinedStr, ast.FormattedValue, ast.ListComp, ast.SetComp, ast.DictComp,
               ast.GeneratorExp, ast.comprehension, ast.Lambda, ast.arguments, ast.arg, ast.Starred,
               ast.expr_context, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)

HINTS = {
    ast.FunctionDef: "functions cannot be defined; write the steps out in order",
    ast.ClassDef: "classes cannot be defined; give ask_reader a dict such as {'name': str}",
    ast.Try: "try/except is not supported; use an if instead",
    ast.With: "with is not supported",
    ast.Return: "return is not supported; use print for the answer",
    ast.Raise: "raise is not supported; use print to tell the user",
    ast.Assert: "assert is not supported; use an if",
    ast.Delete: "del is not supported",
    ast.NamedExpr: "assign the variable on its own line first",
    ast.Match: "match is not supported; use if and elif",
}


def written_names(nodes: Iterable[ast.AST]) -> set[str]:
    """Every variable that these statements could set or change, whether or not they run."""
    names: set[str] = set()
    for top in nodes:
        for node in ast.walk(top):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            elif isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, ast.Store):
                names.add(root_name(node))
            elif is_mutation(node):
                names.add(root_name(node.func.value))
    return names - {""}


def is_mutation(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS


def root_name(node: ast.AST) -> str:
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


@dataclass(frozen=True)
class DictOf:
    """`dict[str, float]`: names that are not known beforehand, each with a value of one type."""

    values: Any


def returns_of(node: ast.expr) -> Any:
    """The form the reader fills in: str, list[str], {'name': str}, [{'name': str}], dict[str, float] and so on."""
    simple = {"str": str, "int": int, "float": float, "bool": bool, "list": [str], "dict": DictOf(str)}
    match node:
        case ast.Name(id=name) if name in simple:
            return simple[name]
        case ast.List(elts=[inner]) | ast.Subscript(value=ast.Name(id="list"), slice=inner):
            return [returns_of(inner)]
        case ast.Subscript(value=ast.Name(id="dict"), slice=ast.Tuple(elts=[ast.Name(id="str"), inner])):
            return DictOf(returns_of(inner))
        case ast.Dict(keys=keys, values=values) if keys and all(
                isinstance(k, ast.Constant) and isinstance(k.value, str) for k in keys):
            return {k.value: returns_of(v) for k, v in zip(keys, values, strict=True)}
        case ast.BinOp(left=left, op=ast.BitOr()):  # str | None
            return returns_of(left)
    raise ValueError("returns must be str, int, float, bool, list[str], dict[str, float], {'name': str} or [{'name': str}]")


def check(source: str, tools: dict[str, Tool], builtins: Iterable[str]) -> tuple[ast.Module | None, list[str]]:
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return None, [f"line {e.lineno}: syntax error: {e.msg}"]
    checker = _Checker(tools, set(builtins))
    checker.run(tree)
    return tree, checker.problems


class _Checker(ast.NodeVisitor):
    def __init__(self, tools: dict[str, Tool], builtins: set[str]) -> None:
        self.tools, self.builtins = tools, builtins
        self.problems: list[str] = []

    def bad(self, node: ast.AST, message: str) -> None:
        text = f"line {getattr(node, 'lineno', '?')}: {message}"
        if text not in self.problems:
            self.problems.append(text)

    def run(self, tree: ast.Module) -> None:
        self.defined = written_names([tree]) | {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
        self.mutation_statements = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
        self.keys = {id(k.value) for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords if k.arg == "key"}
        self.called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        self._borrowed(tree)
        for stmt in tree.body:
            self.visit(stmt)
        if not any(isinstance(n, ast.Call) for n in ast.walk(tree)):
            self.problems.append("the plan calls no tool and prints nothing")

    def _borrowed(self, tree: ast.Module) -> None:
        """`a = b[0]` then `a.append(x)` would change b in Python. Here values are never shared."""
        borrowed: set[str] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, (ast.Name, ast.Subscript, ast.Attribute)):
                borrowed |= {t.id for t in n.targets if isinstance(t, ast.Name)}
            elif isinstance(n, ast.For):
                borrowed |= {t.id for t in ast.walk(n.target) if isinstance(t, ast.Name)}
        for n in ast.walk(tree):
            stores = isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)
            target = n.func.value if is_mutation(n) else n if stores else None
            if target is not None and root_name(target) in borrowed:
                name = root_name(target)
                self.bad(n, f"'{name}' was taken from another variable and is changed here; start from a copy, "
                            f"such as {name} = list(...), or change the original variable")

    def generic_visit(self, node: ast.AST) -> None:
        if not isinstance(node, STATEMENTS + EXPRESSIONS):
            hint = HINTS.get(type(node), f"{type(node).__name__} is not supported")
            self.bad(node, hint)
            return
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            if a.name not in IMPORTS_IGNORED or a.asname:
                self.bad(node, f"'{a.name}' cannot be imported; only the listed functions exist")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module not in IMPORTS_IGNORED or any(a.asname for a in node.names):
            self.bad(node, f"'{node.module}' cannot be imported; only the listed functions exist")

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            if node.id in self.tools or node.id in self.builtins:
                self.bad(node, f"'{node.id}' is a function; pick another variable name")
            return
        if node.id in self.tools and id(node) not in self.called:
            self.bad(node, f"call {node.id}(...) directly; it cannot be passed around")
        elif node.id not in self.defined and node.id not in self.builtins and node.id not in self.tools:
            close = difflib.get_close_matches(node.id, [*self.tools, *self.defined, *self.builtins], 1)
            self.bad(node, f"'{node.id}' does not exist" + (f"; did you mean '{close[0]}'?" if close else ""))

    def visit_For(self, node: ast.For | ast.While) -> None:
        if node.orelse:
            self.bad(node, "else after a loop is not supported; use a variable to remember what happened")
        self.generic_visit(node)

    visit_While = visit_For

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self.bad(node, f"'{node.attr}' is not available")
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        if id(node) not in self.keys:
            self.bad(node, "lambda only works as key= in sorted, min and max; use a list comprehension")
        if any(isinstance(n, ast.Name) and n.id in self.tools for n in ast.walk(node)):
            self.bad(node, "a lambda cannot call a tool")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if is_mutation(node):
            if id(node) not in self.mutation_statements:
                self.bad(node, f".{node.func.attr}() must be on a line of its own")
            elif not root_name(node.func.value):
                self.bad(node, f".{node.func.attr}() needs a variable to change")
        if isinstance(node.func, ast.Name) and node.func.id in self.tools:
            self._signature(node, self.tools[node.func.id])
        elif not isinstance(node.func, (ast.Name, ast.Attribute)):
            self.bad(node, "only named functions can be called")
        if isinstance(node.func, ast.Name) and node.func.id == "ask_reader":
            self._reader(node)
        self.generic_visit(node)

    def _reader(self, node: ast.Call) -> None:
        given = dict(zip(("question", "data", "returns"), node.args, strict=False)) | {k.arg: k.value for k in node.keywords}
        if not {"question", "data"} <= set(given) <= {"question", "data", "returns"} or len(node.args) > 3:
            self.bad(node, "use ask_reader(question, data, returns=str)")
        elif "returns" in given:
            try:
                returns_of(given["returns"])
            except ValueError as e:
                self.bad(node, f"ask_reader: {e}")

    def _signature(self, node: ast.Call, tool: Tool) -> None:
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            self.bad(node, f"{tool.name}: write the arguments out instead of using * or **")
            return
        names = list(tool.params)
        if len(node.args) > len(names):
            self.bad(node, f"{tool.name} takes {len(names)} arguments, not {len(node.args)}")
            return
        given = names[: len(node.args)]
        for k in node.keywords:
            if k.arg not in names:
                self.bad(node, f"{tool.name} has no argument '{k.arg}'; it takes {', '.join(names) or 'none'}")
            elif k.arg in given:
                self.bad(node, f"{tool.name} got '{k.arg}' twice")
            given.append(k.arg)
        missing = [n for n, p in tool.params.items() if p.required and n not in given]
        if missing:
            self.bad(node, f"{tool.name} is missing {', '.join(missing)}")
