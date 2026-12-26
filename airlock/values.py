"""Python values with a label on every part.

A list of emails is a labelled list of labelled records of labelled fields, so
`emails[0].id_` can be trusted while `emails[0].body` is not.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel

from .labels import USER, Label, join_all

SCALARS = (str, int, float, bool, type(None), dt.datetime, dt.date, dt.time, dt.timedelta)


@dataclass(frozen=True)
class Record:
    """An object with named fields: a tool's typed result, or what the reader filled in."""

    type_name: str
    fields: dict[str, Value]


class SetData(list):
    """A set, kept as a list without duplicates so that its items can have labels."""


@dataclass(frozen=True, eq=False)
class Value:
    """`data` is a scalar, list[Value], dict[scalar, Value] or Record.

    `label` covers the value itself. For a container that means its shape: which
    items are in it, in what order and how many. Values are never changed in place,
    so two variables can never share a list that one of them edits.
    """

    data: Any
    label: Label = field(default=USER)

    def children(self) -> list[Value]:
        if isinstance(self.data, list):
            return self.data
        if isinstance(self.data, dict):
            return list(self.data.values())
        if isinstance(self.data, Record):
            return list(self.data.fields.values())
        return []

    def full_label(self) -> Label:
        """The label of the value and everything inside it."""
        return join_all([self.label, *(c.full_label() for c in self.children())])

    def with_label(self, extra: Label) -> Value:
        """The same data with `extra` joined to the top label only."""
        return self if extra == USER else Value(self.data, self.label.join(extra))

    def taint(self, extra: Label) -> Value:
        """The same data with `extra` joined all the way down."""
        return self if extra == USER else self.map(lambda c: c.taint(extra)).with_label(extra)

    def map(self, fn: Callable[[Value], Value]) -> Value:
        data = self.data
        if isinstance(data, list):
            data = type(data)(fn(c) for c in data)
        elif isinstance(data, dict):
            data = {k: fn(c) for k, c in data.items()}
        elif isinstance(data, Record):
            data = Record(data.type_name, {k: fn(c) for k, c in data.fields.items()})
        return Value(data, self.label)

    @property
    def is_container(self) -> bool:
        return isinstance(self.data, (list, dict, Record))

    def plain(self) -> Any:
        """The value without labels, as plain Python."""
        if isinstance(self.data, list):
            return [c.plain() for c in self.data]
        if isinstance(self.data, dict):
            return {k: c.plain() for k, c in self.data.items()}
        if isinstance(self.data, Record):
            return {k: c.plain() for k, c in self.data.fields.items()}
        return self.data


Labeller = Callable[[tuple, Any], Label]


def wrap(raw: Any, label: Label | Labeller = USER, path: tuple = ()) -> Value:
    """Label plain Python data. `label` may be a function of the path into the data."""
    here = label if isinstance(label, Label) else label(path, raw)
    if isinstance(raw, Value):
        raw = raw.plain()
    if isinstance(raw, Enum):
        raw = raw.value
    if isinstance(raw, BaseModel):
        fields = {k: wrap(getattr(raw, k), label, (*path, k)) for k in type(raw).model_fields}
        return Value(Record(type(raw).__name__, fields), here)
    if isinstance(raw, dict):
        return Value({k: wrap(v, label, (*path, k)) for k, v in raw.items()}, here)
    if isinstance(raw, (list, tuple, set, frozenset)):
        items = sorted(raw, key=repr) if isinstance(raw, (set, frozenset)) else raw
        return Value([wrap(v, label, (*path, "[]")) for v in items], here)
    if isinstance(raw, SCALARS):
        return Value(raw, here)
    return Value(str(raw), here)


def show(value: Value) -> str:
    """How a value reads when a plan prints it or puts it in a string."""
    raw = value.plain()
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dt.datetime):
        return raw.strftime("%Y-%m-%d %H:%M") if not raw.second else str(raw)
    if isinstance(raw, dict):
        return ", ".join(f"{k}: {show(v)}" for k, v in _items(value))
    if isinstance(raw, list):
        sep = "\n" if any(c.is_container for c in value.data) else ", "
        return sep.join(show(c) for c in value.data)
    return str(raw)


def _items(value: Value):
    return value.data.fields.items() if isinstance(value.data, Record) else value.data.items()
