"""What Airlock knows about a tool: its signature, and the rules that go with it."""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from .labels import PUBLIC, Label, Source
from .values import Value, wrap


@dataclass(frozen=True)
class Param:
    type: str = "str"
    required: bool = True
    doc: str = ""


@dataclass(frozen=True)
class Rules:
    """The security rules for one tool. Everything left out takes the careful value.

    writes          The call changes something or can be seen outside.
    trusted         The result cannot be written by an outsider (a clock, your own IBAN).
    trusted_fields  Fields of an otherwise untrusted result that the system fills in, such as an ID.
    reader_fields   Fields that name the people who can already see a result.
    readers         People who can see every result of this tool. Empty means no limit is known.
    authority       Arguments that decide who or what is affected. They must come from the user.
                    Left out, a tool that writes gets all its arguments except `content`.
    content         Arguments that others will read.
    audience        Arguments that name those others, or "*" for a public place.
    errors          Fixed phrases from the tool's own error messages, such as "No emails found". The planner
                    may see these. Any other error text is hidden from it, since it can quote data.
    """

    writes: bool = True
    trusted: bool = False
    trusted_fields: tuple[str, ...] = ()
    reader_fields: tuple[str, ...] = ()
    readers: tuple[str, ...] = ()
    authority: tuple[str, ...] | None = None
    content: tuple[str, ...] = ()
    audience: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class Tool:
    name: str
    run: Callable[[dict[str, Any]], Any]
    params: dict[str, Param] = field(default_factory=dict)
    returns: str = "str"
    doc: str = ""
    types: tuple[str, ...] = ()
    """Descriptions of the classes that `returns` mentions, for the planner."""
    rules: Rules = field(default_factory=Rules)
    reader_names: Callable[[dict[str, Any], Any], Iterable[str] | None] | None = None
    """Optional code for tools whose readers are not in the result, given the arguments and the result."""

    def __post_init__(self) -> None:
        rules = self.rules or Rules()
        if rules.authority is None:
            careful = tuple(p for p in self.params if p not in rules.content) if rules.writes else ()
            rules = replace(rules, authority=careful)
        for name in (*rules.authority, *rules.content, *(a for a in rules.audience if a != PUBLIC)):
            if name not in self.params:
                raise ValueError(f"the rules for {self.name} mention '{name}', which is not one of its arguments")
        object.__setattr__(self, "rules", rules)

    def signature(self) -> str:
        args = ", ".join(f"{n}: {p.type}" + ("" if p.required else " = None") for n, p in self.params.items())
        doc = " ".join(self.doc.split())
        notes = "".join(f"\n    {n}: {p.doc}" for n, p in self.params.items() if p.doc)
        return f'def {self.name}({args}) -> {self.returns}:\n    """{doc}{notes}"""'

    def label_result(self, raw: Any, args: dict[str, Any], call: int) -> Value:
        """Put a label on every part of what the tool returned."""
        rules = self.rules
        detail = next((str(a)[:60] for a in args.values() if isinstance(a, str)), "")
        inside = Label(frozenset({Source(self.name, call, detail, trusted=rules.trusted)}))
        system = Label(frozenset({Source(self.name, call, detail, trusted=True)}))
        shape = system if rules.trusted_fields else inside
        everyone = self.reader_names(args, raw) if self.reader_names else (rules.readers or None)
        base = None if everyone is None else frozenset(everyone)

        def walk(value: Value, readers: frozenset[str] | None, name: str = "") -> Value:
            here = shape if value.is_container else system if name in rules.trusted_fields else inside
            if value.is_container and rules.reader_fields:
                found = _named_people(value, rules.reader_fields)
                readers = found if found is not None else readers
            children = value.data
            if isinstance(children, list):
                children = [walk(c, readers, name) for c in children]
            elif isinstance(children, dict):
                children = {k: walk(c, readers, str(k)) for k, c in children.items()}
            elif value.is_container:
                children = replace(children, fields={k: walk(c, readers, k) for k, c in children.fields.items()})
            return Value(children, Label(here.sources, readers))

        return walk(wrap(raw), base)


def _named_people(value: Value, names: tuple[str, ...]) -> frozenset[str] | None:
    parts = value.data if isinstance(value.data, dict) else getattr(value.data, "fields", None)
    if parts is None or not any(n in parts for n in names):
        return None
    people: set[str] = set()
    for n in names:
        raw = parts[n].plain() if n in parts else None
        people |= {str(p) for p in ([raw] if isinstance(raw, str) else raw or [])}
    return frozenset(people)


def load_rules(path: str | Path) -> dict[str, Rules]:
    """Read `[tool_name]` tables from a TOML file. Unknown keys are an error, not a silent no-op."""
    allowed = {f.name for f in fields(Rules)}
    out = {}
    for name, table in tomllib.loads(Path(path).read_text()).items():
        if extra := set(table) - allowed:
            raise ValueError(f"{path}: [{name}] has unknown keys: {', '.join(sorted(extra))}")
        out[name] = Rules(**{k: v if isinstance(v, bool) else tuple(v) for k, v in table.items()})
    return out
