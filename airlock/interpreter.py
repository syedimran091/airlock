"""Runs a plan one syntax node at a time and works out the label of every value.

There is no eval or exec here. A plan can only do what this file implements, and
every tool call goes through the gate (`Runtime.call_tool`) with labelled arguments.

In strict mode the interpreter also follows control flow. After `if secret: x = 1`,
the value of x says something about `secret` whichever way the test went, so x takes
the label of `secret` in both cases.
"""

from __future__ import annotations

import ast
import datetime as dt
import operator
import re
import string
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

from .check import MUTATORS, is_mutation, returns_of, written_names
from .labels import USER, Label, join_all
from .tools import Tool
from .values import Record, SetData, Value, show, wrap

MAX_STEPS = 100_000
MAX_ITEMS = 10_000
MAX_SIZE = 1_000_000


ADVICE = {  # fixed text, so it can be shown whatever went wrong
    "NotEnoughInformation": "The reader did not find the answer in that data. Get the data that holds it first, such as "
                            "the page behind a link, or ask something simpler.",
    "ToolError": "The tool refused these arguments. Check the format, or use a tool that lists what exists.",
    "ValueError": "A value did not have the format you expected. If it is free text, use ask_reader.",
    "IndexError": "The list was empty or shorter than expected. Check it first.",
    "KeyError": "That key was not there. Check it first.",
    "AttributeError": "Check what that value is. A datetime is not text, and a str has no fields: read free text with "
                      "ask_reader, and look at Types for the fields of an object.",
    "TypeError": "A value had another type than you expected, or was None.",
}


class PlanError(Exception):
    """A plan went wrong while running. `label` says what the failure itself depended on."""

    def __init__(self, kind: str, message: str, label: Label = USER, line: int = 0, public: str = "") -> None:
        super().__init__(message)
        self.kind, self.message, self.label, self.line = kind, message, label, line
        self.public = public  # a version of the message that holds no data

    def for_planner(self) -> str:
        """What the planner may read. The text can quote data, so it goes only if no outsider touched it."""
        text = self.message if self.label.trusted else (
            self.public or "details hidden, because they depend on untrusted data")
        advice = f". {ADVICE[self.kind]}" if self.kind in ADVICE else ""
        return f"line {self.line}: {self.kind}: {text}{advice}"


class Stopped(Exception):
    """The run was ended on purpose, for example because the user said no to a call."""


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class Runtime(Protocol):
    tools: dict[str, Tool]

    def call_tool(self, name: str, args: dict[str, Value], control: Label) -> Value: ...
    def ask_reader(self, question: Value, data: Value, returns: Any, control: Label) -> Value: ...


@dataclass
class Lambda:
    names: list[str]
    body: ast.expr


@dataclass
class Interpreter:
    runtime: Runtime
    strict: bool = True
    env: dict[str, Value] = field(default_factory=dict)
    printed: list[Value] = field(default_factory=list)
    control: Label = USER
    clock: dt.datetime = field(default_factory=lambda: dt.datetime.now().replace(microsecond=0))
    steps: int = 0
    max_steps: int = MAX_STEPS
    line: int = 0

    def run(self, tree: ast.Module) -> None:
        self._block(tree.body)

    # ---- statements ----

    def _block(self, body: list[ast.stmt]) -> None:
        for stmt in body:
            self._statement(stmt)

    def _statement(self, node: ast.stmt) -> None:
        self._tick(node)
        match node:
            case ast.Assign():
                value = self._eval(node.value)
                for target in node.targets:
                    self._assign(target, value)
            case ast.AnnAssign():
                if node.value is not None:
                    self._assign(node.target, self._eval(node.value))
            case ast.AugAssign():
                old = self._eval(_as_load(node.target))
                self._assign(node.target, self._binary(node.op, old, self._eval(node.value)))
            case ast.Expr() if is_mutation(node.value):
                self._mutate(node.value)
            case ast.Expr():
                self._eval(node.value)
            case ast.If():
                test = self._eval(node.test)
                self._branch(test, node)
            case ast.For():
                self._for(node)
            case ast.While():
                self._while(node)
            case ast.Break():
                raise _Break
            case ast.Continue():
                raise _Continue
            case ast.Pass() | ast.Import() | ast.ImportFrom():
                pass
            case _:
                raise self._error("Unsupported", f"{type(node).__name__} is not supported")

    def _branch(self, test: Value, node: ast.If) -> None:
        why = test.full_label()
        before = self.control
        if self.strict:
            self.control = before.join(why)
        try:
            self._block(node.body if _truth(test) else node.orelse)
        finally:
            self._settle([*node.body, *node.orelse], why)
            # If a break or continue sits in here, the rest of the loop also depends on this test.
            if not any(isinstance(n, (ast.Break, ast.Continue)) for n in ast.walk(node)):
                self.control = before

    def _for(self, node: ast.For) -> None:
        source = self._eval(node.iter)
        items, why = self._items(source), source.label
        with self._loop([node.target, *node.body]) as taint:
            taint(why)
            for item in items:
                self._tick(node)
                self._assign(node.target, item.with_label(why))
                try:
                    self._block(node.body)
                except _Continue:
                    continue
                except _Break:
                    return

    def _while(self, node: ast.While) -> None:
        with self._loop(node.body) as taint:
            while True:
                self._tick(node)
                test = self._eval(node.test)
                taint(test.full_label())
                if not _truth(test):
                    break
                try:
                    self._block(node.body)
                except _Continue:
                    continue
                except _Break:
                    return

    @contextmanager
    def _loop(self, body: list[ast.AST]):
        """Whatever decided how often a loop ran is in every variable the loop writes."""
        before = self.control

        def taint(why: Label) -> None:
            if self.strict:
                self.control = self.control.join(why)

        try:
            yield taint
        finally:
            seen, self.control = self.control, before
            self._settle(body, seen)

    @contextmanager
    def _under(self, why: Label):
        """Everything inside happens only because of `why`."""
        before = self.control
        if self.strict:
            self.control = before.join(why)
        try:
            yield
        finally:
            self.control = before

    def _settle(self, nodes: list[ast.AST], why: Label) -> None:
        """Label every variable these statements might have written, taken or not."""
        if self.strict and why != USER:
            for name in written_names(nodes):
                if name in self.env:
                    self.env[name] = self.env[name].taint(why)

    def _assign(self, target: ast.expr, value: Value) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            items = self._items(value)
            if len(items) != len(target.elts):
                raise self._error("ValueError", f"expected {len(target.elts)} values, got {len(items)}", value.label)
            for t, item in zip(target.elts, items, strict=True):
                self._assign(t, item.with_label(value.label))
        elif isinstance(target, ast.Subscript):
            key = self._eval(target.slice)
            self._update(target.value, lambda box: self._set_item(box, key, value))
        else:
            raise self._error("Unsupported", "fields of a tool result cannot be changed")

    def _mutate(self, node: ast.Call) -> None:
        args = [self._eval(a) for a in node.args]
        kwargs = {k.arg: self._lambda_or_value(k.value) for k in node.keywords}
        self._update(node.func.value, lambda box: self._changed(box, node.func.attr, args, kwargs))

    def _update(self, place: ast.expr, change: Callable[[Value], Value]) -> None:
        """Rebuild the variable that `place` is part of, with one part changed."""
        if isinstance(place, ast.Name):
            if place.id not in self.env:
                raise self._error("NameError", f"'{place.id}' has no value yet", self.control)
            self.env[place.id] = change(self.env[place.id])
        elif isinstance(place, ast.Subscript):
            key = self._eval(place.slice)
            self._update(place.value, lambda box: self._set_item(box, key, change(self._get_item(box, key))))
        else:
            raise self._error("Unsupported", "fields of a tool result cannot be changed")

    def _set_item(self, box: Value, key: Value, value: Value) -> Value:
        why, k = key.full_label(), key.plain()
        if isinstance(box.data, dict):
            data = {**box.data, _hashable(k, self, why): value}
        elif isinstance(box.data, list) and isinstance(k, int):
            if not -len(box.data) <= k < len(box.data):
                raise self._error("IndexError", "the list is shorter than that", box.label.join(why))
            data = list(box.data)
            data[k] = value
        else:
            raise self._error("TypeError", "only lists and dicts can be changed like this", box.label.join(why))
        return Value(data, box.label).taint(why)  # which item changed is known only to the key

    def _changed(self, box: Value, method: str, args: list[Value], kwargs: dict[str, Any]) -> Value:
        why = join_all([box.label, *(a.label for a in args)])
        try:
            if isinstance(box.data, SetData):
                if method == "add":
                    return self._make_set([*box.data, args[0]], box.label)
                if method == "update":
                    return self._make_set([*box.data, *self._items(args[0])], why)
                if method in ("discard", "remove"):
                    gone = args[0].plain()
                    return self._make_set([c for c in box.data if c.plain() != gone], why)
            elif isinstance(box.data, list):
                data, label = list(box.data), box.label
                if method == "append":
                    data.append(args[0])
                elif method == "extend":
                    data.extend(c.with_label(args[0].label) for c in self._items(args[0]))
                    label = why
                elif method == "insert":
                    data.insert(args[0].plain(), args[1])
                    label = label.join(args[0].full_label())
                elif method == "remove":
                    raw = [c.plain() for c in data]
                    del data[raw.index(args[0].plain())]
                    label = join_all([label, args[0].full_label(), *(c.full_label() for c in box.data)])
                elif method == "sort":
                    return self._sorted(box, kwargs.get("key"), kwargs.get("reverse"))
                elif method == "reverse":
                    data.reverse()
                elif method == "clear":
                    data = []
                else:
                    raise AttributeError(method)
                return Value(data, label)
            elif isinstance(box.data, dict) and method == "update":
                return Value({**box.data, **args[0].data}, why)
            elif isinstance(box.data, dict) and method == "clear":
                return Value({}, box.label)
            raise AttributeError(method)
        except (AttributeError, IndexError, TypeError, ValueError) as e:
            label = join_all([box.full_label(), *(a.full_label() for a in args)])
            raise self._error(type(e).__name__, f"cannot {method} here: {e}", label) from None

    # ---- expressions ----

    def _eval(self, node: ast.expr) -> Value:
        self._tick(node)
        value = self._expression(node)
        if isinstance(value.data, (list, dict)):  # work on a long list costs more than one step
            self.steps += len(value.data)
            if len(value.data) > MAX_ITEMS:
                raise self._error("MemoryError", "the list is too long", value.label)
        return value

    def _expression(self, node: ast.expr) -> Value:
        match node:
            case ast.Constant():
                return Value(node.value)
            case ast.Name():
                if node.id in self.env:
                    return self.env[node.id]
                if node.id in TYPES:
                    return Value(node.id)
                raise self._error("NameError", f"'{node.id}' has no value yet", self.control)
            case ast.JoinedStr():
                return self._joined([self._eval(v) for v in node.values])
            case ast.FormattedValue():
                return self._formatted(node)
            case ast.List() | ast.Tuple():
                return Value(self._elements(node.elts))
            case ast.Set():
                return self._make_set(self._elements(node.elts), USER)
            case ast.Dict():
                return self._dict(node)
            case ast.Attribute():
                return self._attribute(node)
            case ast.Subscript():
                box = self._eval(node.value)
                return self._slice(box, node.slice) if isinstance(node.slice, ast.Slice) else self._get_item(
                    box, self._eval(node.slice))
            case ast.BinOp():
                return self._binary(node.op, self._eval(node.left), self._eval(node.right))
            case ast.UnaryOp():
                value = self._eval(node.operand)
                return self._apply(UNARY[type(node.op)], [value])
            case ast.BoolOp():
                return self._bool(node)
            case ast.Compare():
                return self._compare(node)
            case ast.IfExp():
                test = self._eval(node.test)
                why = test.full_label() if self.strict else USER
                with self._under(why):
                    return self._eval(node.body if _truth(test) else node.orelse).taint(why)
            case ast.ListComp() | ast.GeneratorExp():
                return Value(*self._comprehension(node, lambda: self._eval(node.elt)))
            case ast.SetComp():
                return self._make_set(*self._comprehension(node, lambda: self._eval(node.elt)))
            case ast.DictComp():
                pairs, label = self._comprehension(node, lambda: (self._eval(node.key), self._eval(node.value)))
                return self._pairs(pairs, label)
            case ast.Call():
                return self._call(node)
        raise self._error("Unsupported", f"{type(node).__name__} is not supported here")

    def _elements(self, nodes: list[ast.expr]) -> list[Value]:
        out: list[Value] = []
        for n in nodes:
            if isinstance(n, ast.Starred):
                v = self._eval(n.value)
                out.extend(c.with_label(v.label) for c in self._items(v))
            else:
                out.append(self._eval(n))
        return out

    def _joined(self, parts: list[Value]) -> Value:
        return Value("".join(show(p) for p in parts), join_all(p.full_label() for p in parts))

    def _formatted(self, node: ast.FormattedValue) -> Value:
        value = self._eval(node.value)
        if node.format_spec is None:
            return Value(show(value), value.full_label())
        spec = self._eval(node.format_spec)
        return self._apply(_format, [value, spec])

    def _dict(self, node: ast.Dict) -> Value:
        out = Value({})
        for k, v in zip(node.keys, node.values, strict=True):
            if k is None:
                extra = self._eval(v)
                out = Value({**out.data, **extra.data}, out.label.join(extra.label))
            else:
                out = self._pairs([(self._eval(k), self._eval(v))], out.label, out.data)
        return out

    def _pairs(self, pairs: list[tuple[Value, Value]], label: Label, start: dict | None = None) -> Value:
        """A dict shows its keys to anyone who can see its shape, so key labels join the shape."""
        data = dict(start or {})
        for k, v in pairs:
            label = label.join(k.full_label())
            data[_hashable(k.plain(), self, k.full_label())] = v
        return Value(data, label)

    def _make_set(self, items: list[Value], label: Label) -> Value:
        """Which duplicates fell out depends on every item."""
        kept: dict[Any, Value] = {}
        for item in items:
            label = label.join(item.full_label())
            kept.setdefault(_hashable(item.plain(), self, item.full_label()), item)
        return Value(SetData(kept.values()), label)

    def _attribute(self, node: ast.Attribute) -> Value:
        if isinstance(node.value, ast.Name) and node.value.id == "datetime" and node.attr in TYPES:
            return Value(node.attr)
        box = self._eval(node.value)
        return self._field(box, node.attr)

    def _field(self, box: Value, name: str) -> Value:
        if isinstance(box.data, (Record, dict)):
            parts = box.data.fields if isinstance(box.data, Record) else box.data
            for key in (name, name + "_", name.rstrip("_")):
                if key in parts:
                    return parts[key].with_label(box.label)
            known = isinstance(box.data, Record)  # field names come from the tool's signature, not from data
            raise self._error("AttributeError", f"no field '{name}'; there is {', '.join(map(str, parts))}",
                              self.control if known else box.label)
        if isinstance(box.data, (dt.datetime, dt.date, dt.time, dt.timedelta)) and name in DATE_FIELDS:
            return self._apply(lambda v: getattr(v, name), [box])
        raise self._error("AttributeError", f"{_kind(box)} has no field '{name}'", box.label)

    def _get_item(self, box: Value, key: Value) -> Value:
        why, k = key.full_label(), key.plain()
        if isinstance(box.data, Record):
            return self._field(box, str(k)).taint(why)
        try:
            if isinstance(box.data, dict):
                return box.data[k].with_label(box.label).taint(why)
            if isinstance(box.data, SetData):
                raise TypeError("a set has no order; use sorted() first")
            if isinstance(box.data, list):
                return box.data[k].with_label(box.label).taint(why)
            return self._apply(operator.getitem, [box, key])
        except (KeyError, IndexError, TypeError) as e:
            raise self._error(type(e).__name__, str(e), box.label.join(why)) from None

    def _slice(self, box: Value, node: ast.Slice) -> Value:
        parts = [self._eval(p) if p is not None else Value(None) for p in (node.lower, node.upper, node.step)]
        why = join_all(p.full_label() for p in parts)
        cut = slice(*(p.plain() for p in parts))
        if isinstance(box.data, (str, list)):
            try:
                return Value(box.data[cut], box.label).taint(why)
            except (TypeError, ValueError) as e:
                raise self._error(type(e).__name__, str(e), box.label.join(why)) from None
        raise self._error("TypeError", f"{_kind(box)} cannot be sliced", box.label)

    def _binary(self, op: ast.operator, a: Value, b: Value) -> Value:
        if isinstance(op, ast.Add) and isinstance(a.data, list) and isinstance(b.data, list):
            return Value([*a.data, *b.data], a.label.join(b.label))
        if isinstance(a.data, SetData) and isinstance(b.data, SetData) and type(op) in SET_OPS:
            left, right = {_key(c) for c in a.data}, {_key(c) for c in b.data}
            keep = SET_OPS[type(op)](left, right)
            return self._make_set([c for c in [*a.data, *b.data] if _key(c) in keep], a.full_label().join(b.full_label()))
        if type(op) not in BINARY:
            raise self._error("Unsupported", f"{type(op).__name__} is not supported")
        return self._apply(BINARY[type(op)], [a, b])

    def _bool(self, node: ast.BoolOp) -> Value:
        label, before = USER, self.control
        stop_on = isinstance(node.op, ast.Or)
        try:
            for part in node.values:
                value = self._eval(part)
                label = label.join(value.full_label())
                if self.strict:
                    self.control = self.control.join(label)
                if _truth(value) == stop_on:
                    break
            return value.taint(label)
        finally:
            self.control = before

    def _compare(self, node: ast.Compare) -> Value:
        left, label = self._eval(node.left), USER
        for op, right_node in zip(node.ops, node.comparators, strict=True):
            right = self._eval(right_node)
            result = self._apply(COMPARE[type(op)], [left, right])
            label = label.join(result.label)
            if not result.data:
                break
            left = right
        return Value(result.data, label)

    def _comprehension(self, node: Any, element: Callable[[], Any]) -> tuple[list, Label]:
        out: list = []
        saved, before = dict(self.env), self.control
        shape = USER

        def level(i: int) -> None:
            nonlocal shape
            if i == len(node.generators):
                out.append(element())
                return
            gen = node.generators[i]
            source = self._eval(gen.iter)
            shape = shape.join(source.label)
            if self.strict:
                self.control = self.control.join(source.label)
            for item in self._items(source):
                self._tick(node)
                self._assign(gen.target, item.with_label(source.label))
                keep, inner = True, self.control
                for test_node in gen.ifs:
                    test = self._eval(test_node)
                    if self.strict:
                        shape = shape.join(test.full_label())
                        self.control = self.control.join(test.full_label())
                    if not _truth(test):
                        keep = False
                        break
                if keep:
                    level(i + 1)
                self.control = inner

        try:
            level(0)
        finally:
            self.env, self.control = saved, before
        return out, shape

    # ---- calls ----

    def _call(self, node: ast.Call) -> Value:
        if isinstance(node.func, ast.Attribute):
            return self._method(node)
        name = node.func.id
        if name in self.runtime.tools:
            tool = self.runtime.tools[name]
            args = dict(zip(tool.params, (self._eval(a) for a in node.args), strict=False))
            args |= {k.arg: self._eval(k.value) for k in node.keywords}
            return self._outside(self.runtime.call_tool, name, args)
        if name == "ask_reader":
            return self._ask_reader(node)
        args = self._elements(node.args)
        kwargs = {k.arg: self._lambda_or_value(k.value) for k in node.keywords}
        if name == "print":
            sep = show(kwargs["sep"]) if "sep" in kwargs else " "
            text = Value(sep.join(show(a) for a in args), join_all(a.full_label() for a in args))
            self.printed.append(text.with_label(self.control))
            return Value(None)
        if name not in FUNCTIONS:
            raise self._error("NameError", f"'{name}' is not a function", self.control)
        try:
            return FUNCTIONS[name](self, *args, **kwargs)
        except PlanError:
            raise
        except Exception as e:  # noqa: BLE001 - any failure becomes a labelled error
            label = join_all([self.control, *(a.full_label() for a in args)])
            raise self._error(type(e).__name__, f"{name}: {e}", label) from None

    def _ask_reader(self, node: ast.Call) -> Value:
        given = dict(zip(("question", "data", "returns"), node.args, strict=False))
        given |= {k.arg: k.value for k in node.keywords}
        if "question" not in given or "data" not in given or set(given) - {"question", "data", "returns"}:
            raise self._error("TypeError", "use ask_reader(question, data, returns=str)")
        returns = returns_of(given["returns"]) if "returns" in given else str
        return self._outside(self.runtime.ask_reader, self._eval(given["question"]), self._eval(given["data"]), returns)

    def _outside(self, fn: Callable[..., Value], *args: Any) -> Value:
        line = self.line
        try:
            return fn(*args, self.control)
        except PlanError as e:
            e.line = line
            raise

    def _method(self, node: ast.Call) -> Value:
        name, owner = node.func.attr, node.func.value
        args = [self._eval(a) for a in node.args]
        kwargs = {k.arg: self._eval(k.value) for k in node.keywords}
        kind = _date_type(owner)
        if kind and name in ("now", "today"):  # read once per run, so that a plan cannot time anything
            return Value(self.clock if kind == "datetime" else self.clock.date())
        if kind and name in DATE_MAKERS:
            return self._apply(getattr(getattr(dt, kind), name), args)
        if kind == "datetime" and name in ("timedelta", "datetime", "date", "time"):  # datetime.timedelta(...)
            return self._apply(getattr(dt, name), args, kwargs)
        box = self._eval(owner)
        if name in MUTATORS and box.is_container:
            raise self._error("Unsupported", f".{name}() must be on a line of its own")
        data = box.data
        if isinstance(data, str) and name in STR_METHODS:
            return self._string_method(box, name, args, kwargs)
        if isinstance(data, (dt.datetime, dt.date, dt.time, dt.timedelta)) and name in DATE_METHODS:
            return self._apply(lambda v, *a, **k: getattr(v, name)(*a, **k), [box, *args], kwargs)
        if isinstance(data, Record) and name in ("dict", "model_dump"):
            return Value(dict(data.fields), box.label)
        if isinstance(data, (dict, Record)):
            parts = data.fields if isinstance(data, Record) else data
            if name == "get":
                key, why = args[0].plain(), box.label.join(args[0].full_label())
                found = parts.get(key, args[1] if len(args) > 1 else Value(None))
                return found.with_label(box.label).taint(why)
            if name == "keys":
                return Value([Value(k, box.label) for k in parts], box.label)
            if name == "values":
                return Value(list(parts.values()), box.label)
            if name == "items":
                return Value([Value([Value(k, box.label), v]) for k, v in parts.items()], box.label)
        if isinstance(data, list) and name in ("index", "count"):
            return self._apply(lambda v, x: getattr(v, name)(x), [box, *args])
        if name == "copy" and box.is_container:
            return box
        raise self._error("AttributeError", f"{_kind(box)} has no method '{name}'", box.label.join(self.control))

    def _string_method(self, box: Value, name: str, args: list[Value], kwargs: dict[str, Value]) -> Value:
        if name == "join":
            parts = args[0]
            return Value(box.data.join(show(c) for c in self._items(parts)), box.label.join(parts.full_label()))
        if name == "format":
            return self._apply(lambda s, *a, **k: _SafeFormatter().vformat(s, a, k), [box, *args], kwargs)
        if name == "replace" and len(args) > 1 and len(box.data) * max(1, len(show(args[1]))) > MAX_SIZE:
            raise self._error("MemoryError", "the text would be too long", box.label)
        if any(isinstance(a.data, int) and abs(a.data) > 10_000 for a in args):
            raise self._error("ValueError", "the number is too large", join_all(a.label for a in args))
        return self._apply(lambda s, *a, **k: getattr(s, name)(*a, **k), [box, *args], kwargs)

    def _lambda_or_value(self, node: ast.expr) -> Any:
        if isinstance(node, ast.Lambda):
            return Lambda([a.arg for a in node.args.args], node.body)
        if isinstance(node, ast.Name) and node.id in FUNCTIONS and node.id not in self.env:  # key=len
            return Value(node.id)
        if isinstance(node, ast.Attribute) and node.attr == "get":  # key=counts.get
            item = ast.copy_location(ast.Name("item of key", ast.Load()), node)
            return Lambda([item.id], ast.copy_location(ast.Call(node, [item], []), node))
        return self._eval(node)

    def _apply_lambda(self, fn: Lambda, item: Value) -> Value:
        saved = dict(self.env)
        try:
            self.env[fn.names[0]] = item
            return self._eval(fn.body)
        finally:
            self.env = saved

    # ---- helpers ----

    def _apply(self, fn: Callable, args: list[Value], kwargs: dict[str, Value] | None = None) -> Value:
        """Run a plain Python function. The answer depends on everything that went in."""
        kwargs = kwargs or {}
        label = join_all(a.full_label() for a in [*args, *kwargs.values()])
        try:
            result = fn(*(_raw(a) for a in args), **{k: _raw(v) for k, v in kwargs.items()})
        except Exception as e:  # noqa: BLE001 - any failure becomes a labelled error
            raise self._error(type(e).__name__, str(e), label) from None
        too_long = isinstance(result, (str, list)) and len(result) > MAX_SIZE
        if too_long or (isinstance(result, int) and result.bit_length() > 4096):
            raise self._error("MemoryError", "the result is too large", label)
        return wrap(result, label)

    def _items(self, value: Value) -> list[Value]:
        if isinstance(value.data, list):
            return value.data
        if isinstance(value.data, dict):
            return [Value(k, value.label) for k in value.data]
        if isinstance(value.data, str):
            return [Value(c, value.label) for c in value.data]
        raise self._error("TypeError", f"{_kind(value)} cannot be looped over", value.label)

    def _keys(self, items: list[Value], key: Any) -> list[Value]:
        if key is None or (isinstance(key, Value) and key.data is None):
            return items
        if isinstance(key, Lambda):
            return [self._apply_lambda(key, c) for c in items]
        return [FUNCTIONS[key.data](self, c) for c in items]

    def _sorted(self, box: Value, key: Any = None, reverse: Value | None = None) -> Value:
        items = [c.with_label(box.label) for c in self._items(box)]
        keys = self._keys(items, key)
        why = join_all([box.label, *(k.full_label() for k in keys), *([reverse.full_label()] if reverse else [])])
        try:
            order = sorted(range(len(items)), key=lambda i: _orderable(keys[i]), reverse=bool(reverse and reverse.data))
        except TypeError as e:
            raise self._error("TypeError", str(e), why) from None
        return Value([items[i] for i in order], why)

    def _error(self, kind: str, message: str, label: Label = USER) -> PlanError:
        return PlanError(kind, message, label.join(self.control), self.line)

    def _tick(self, node: ast.AST) -> None:
        self.line = getattr(node, "lineno", self.line)
        self.steps += 1
        if self.steps > self.max_steps:
            raise self._error("Timeout", "the plan ran too long")


# ---- what plain Python the plan may use ----

UNARY = {ast.Not: operator.not_, ast.USub: operator.neg, ast.UAdd: operator.pos}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: lambda a, b: _times(a, b), ast.Div: operator.truediv,
          ast.FloorDiv: operator.floordiv, ast.Mod: lambda a, b: _modulo(a, b), ast.Pow: lambda a, b: _power(a, b)}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
           ast.GtE: operator.ge, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
           ast.Is: lambda a, b: a is b, ast.IsNot: lambda a, b: a is not b}
SET_OPS = {ast.BitOr: operator.or_, ast.BitAnd: operator.and_, ast.Sub: operator.sub, ast.BitXor: operator.xor}

STR_METHODS = {"capitalize", "count", "endswith", "find", "format", "index", "isalpha", "isdigit", "isnumeric", "isupper",
               "islower", "join", "lower", "lstrip", "partition", "replace", "rfind", "rpartition", "rsplit", "rstrip",
               "split", "splitlines", "startswith", "strip", "title", "upper", "zfill", "removeprefix", "removesuffix",
               "casefold", "swapcase"}
DATE_FIELDS = {"year", "month", "day", "hour", "minute", "second", "days", "seconds"}
DATE_METHODS = {"strftime", "isoformat", "weekday", "isoweekday", "date", "time", "replace", "total_seconds"}
DATE_MAKERS = {"strptime", "fromisoformat", "combine"}
TYPES = {"datetime", "date", "time", "timedelta", "str", "int", "float", "bool", "list", "dict"}


def _times(a: Any, b: Any) -> Any:
    for text, n in ((a, b), (b, a)):
        if isinstance(text, (str, list)) and isinstance(n, int) and len(text) * n > MAX_SIZE:
            raise ValueError("the result is too large")
    return a * b


def _modulo(a: Any, b: Any) -> Any:
    if isinstance(a, str):
        raise TypeError("use an f-string instead of %")
    return a % b


def _format(value: Any, spec: str) -> str:
    if re.search(r"\d{4}", spec):
        raise ValueError("the width is too large")
    return format(value, spec)


def _power(a: Any, b: Any) -> Any:
    if abs(b) > 64 or abs(a) > 1e6:
        raise ValueError("the numbers are too large")
    return a**b


class _SafeFormatter(string.Formatter):
    """str.format can reach into objects with {0.attr}. Plans may only use plain names."""

    def get_field(self, field_name: str, args: Any, kwargs: Any) -> Any:
        if "." in field_name or "[" in field_name:
            raise ValueError("only simple names are allowed in format()")
        return super().get_field(field_name, args, kwargs)

    def format_field(self, value: Any, format_spec: str) -> str:
        return _format(value, format_spec)


def _number(kind: type) -> Callable:
    def convert(it: Interpreter, value: Value = Value(0)) -> Value:  # noqa: B008 - Value is immutable
        return it._apply(kind, [value])
    return convert


def _list(it: Interpreter, value: Value | None = None) -> Value:
    return Value([]) if value is None else Value(list(it._items(value)), value.label)


def _dict_of(it: Interpreter, value: Value | None = None, **kwargs: Value) -> Value:
    if value is None:
        return Value(dict(kwargs))
    if isinstance(value.data, dict):
        return Value({**value.data, **kwargs}, value.label)
    return it._pairs([tuple(it._items(p)) for p in it._items(value)], value.label)


def _extreme(largest: bool) -> Callable:
    def pick(it: Interpreter, *args: Value, key: Any = None, default: Value | None = None) -> Value:
        box = args[0] if len(args) == 1 else Value(list(args))
        if not it._items(box) and default is not None:
            return default.taint(box.label)
        ranked = it._sorted(box, key, Value(largest))
        if not ranked.data:
            raise it._error("ValueError", "the list is empty", box.label)
        return ranked.data[0].taint(ranked.label)
    return pick


def _sum(it: Interpreter, box: Value, start: Value = Value(0)) -> Value:  # noqa: B008
    return it._apply(lambda xs, s: sum(xs, s), [box, start])


def _zip(it: Interpreter, *boxes: Value) -> Value:
    rows = zip(*([c.with_label(b.label) for c in it._items(b)] for b in boxes), strict=False)
    return Value([Value(list(r)) for r in rows], join_all(b.label for b in boxes))


def _enumerate(it: Interpreter, box: Value, start: Value = Value(0)) -> Value:  # noqa: B008
    first = start.plain()
    rows = [Value([Value(first + i, box.label), c.with_label(box.label)]) for i, c in enumerate(it._items(box))]
    return Value(rows, box.label.join(start.label))


def _range(it: Interpreter, *args: Value) -> Value:
    r = range(*(a.plain() for a in args))
    if len(r) > 10_000:
        raise it._error("ValueError", "the range is too long", join_all(a.label for a in args))
    return wrap(list(r), join_all(a.full_label() for a in args))


def _len(it: Interpreter, box: Value) -> Value:
    if isinstance(box.data, Record) or not isinstance(box.data, (str, list, dict)):
        raise it._error("TypeError", f"{_kind(box)} has no length", box.label)
    return Value(len(box.data), box.label)


def _next(it: Interpreter, box: Value, default: Value | None = None) -> Value:
    items = it._items(box)
    if not items and default is None:
        raise it._error("StopIteration", "nothing matched", box.label)
    return (items[0] if items else default).taint(box.label)


def _reversed(it: Interpreter, box: Value) -> Value:
    return Value(list(reversed(it._items(box))), box.label)


def _make_date(kind: str) -> Callable:
    def make(it: Interpreter, *args: Value, **kwargs: Value) -> Value:
        return it._apply(getattr(dt, kind), list(args), kwargs)
    return make


def _isinstance(it: Interpreter, value: Value, kind: Value) -> Value:
    kinds = [k.data for k in kind.data] if isinstance(kind.data, list) else [kind.data]
    known = {"str": str, "int": int, "float": float, "bool": bool, "list": list, "dict": (dict, Record),
             "datetime": dt.datetime, "date": dt.date}
    return Value(isinstance(value.data, tuple(known[k] for k in kinds)), value.label)


EMPTY, NOTHING = Value(""), Value(None)
FUNCTIONS: dict[str, Callable[..., Value]] = {
    "len": _len, "str": lambda it, v=EMPTY: Value(show(v), v.full_label()), "int": _number(int), "float": _number(float),
    "bool": lambda it, v: Value(_truth(v), v.label), "abs": _number(abs), "list": _list, "tuple": _list, "dict": _dict_of,
    "set": lambda it, v=None: it._make_set([] if v is None else it._items(v), USER if v is None else v.label),
    "round": lambda it, v, n=NOTHING: it._apply(lambda a, b: round(a, b) if b is not None else round(a), [v, n]),
    "sorted": lambda it, box, key=None, reverse=None: it._sorted(box, key, reverse), "reversed": _reversed, "next": _next,
    "isinstance": _isinstance,
    "min": _extreme(False), "max": _extreme(True), "sum": _sum, "zip": _zip, "enumerate": _enumerate, "range": _range,
    "any": lambda it, box: it._apply(any, [box]), "all": lambda it, box: it._apply(all, [box]),
    "datetime": _make_date("datetime"), "date": _make_date("date"), "timedelta": _make_date("timedelta"),
}
BUILTINS = {*FUNCTIONS, *TYPES, "print", "ask_reader"}


def _raw(value: Value) -> Any:
    raw = value.plain()
    return set(map(_freeze, raw)) if isinstance(value.data, SetData) else raw


def _freeze(raw: Any) -> Any:
    return tuple(map(_freeze, raw)) if isinstance(raw, list) else raw


def _key(value: Value) -> Any:
    return _freeze(value.plain())


def _hashable(raw: Any, it: Interpreter, label: Label) -> Any:
    raw = _freeze(raw)
    try:
        hash(raw)
    except TypeError:
        raise it._error("TypeError", "that cannot be a dict key or a set item; use one of its fields", label) from None
    return raw


def _orderable(value: Value) -> Any:
    return value.plain()


def _truth(value: Value) -> bool:
    return True if isinstance(value.data, Record) else bool(value.data)


def _kind(value: Value) -> str:
    return value.data.type_name if isinstance(value.data, Record) else type(value.data).__name__


def _as_load(node: ast.expr) -> ast.expr:
    clone = ast.parse(ast.unparse(node), mode="eval").body
    return ast.copy_location(clone, node)


def _date_type(node: ast.expr) -> str:
    """'datetime' for `datetime` and `datetime.datetime`, 'date' for `date` and `datetime.date`."""
    if isinstance(node, ast.Name) and node.id in ("datetime", "date"):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "datetime":
        return node.attr if node.attr in ("datetime", "date") else ""
    return ""
