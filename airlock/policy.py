"""Decides whether a tool call may run, from the labels on its arguments.

Two questions, both answered by code and never by a model:

  authority        Did the user decide who and what this touches, or did a document?
  confidentiality  Can the people who will read this already see where it came from?

A "no" is not the end: the call goes to the user as a question that says where each
doubtful value came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .labels import PUBLIC, Label
from .tools import Tool
from .values import Value, show


@dataclass(frozen=True)
class Reason:
    rule: str  # "authority", "control" or "confidentiality"
    arg: str
    text: str


@dataclass(frozen=True)
class Decision:
    tool: str
    args: dict[str, Value]
    reasons: list[Reason] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return not self.reasons

    def question(self) -> str:
        """What the user is asked. Values are cut and quoted, since an attacker may have written them."""
        lines = [f"Allow {self.tool}?"]
        doubts = {r.arg: r for r in self.reasons}
        for name, value in self.args.items():
            text = " ".join(show(value).split())
            lines.append(f"  {name} = {text[:200]!r}" + ("..." if len(text) > 200 else ""))
            if name in doubts:
                lines.append(f"      ^ {doubts[name].text}")
        lines += [f"  {r.text}" for r in self.reasons if r.arg not in self.args]
        return "\n".join(lines)


@dataclass(frozen=True)
class Policy:
    confidentiality: bool = True

    def decide(self, tool: Tool, args: dict[str, Value], control: Label) -> Decision:
        rules, reasons = tool.rules, []
        for name in rules.authority:
            if name in args and not (label := args[name].full_label()).trusted:
                reasons.append(Reason("authority", name, f"this came from {_names(label)}, not from you"))
        if rules.writes and not control.trusted:
            reasons.append(Reason("control", "", f"whether to do this at all was decided by {_names(control)}"))
        if self.confidentiality and rules.content:
            reasons += self._leaks(tool, args)
        return Decision(tool.name, args, reasons)

    def _leaks(self, tool: Tool, args: dict[str, Value]) -> list[Reason]:
        audience: set[str] = set()
        for name in tool.rules.audience:
            if name == PUBLIC:
                audience.add(PUBLIC)
            elif name in args:
                raw = args[name].plain()
                audience |= {str(p) for p in (raw if isinstance(raw, list) else [raw]) if p is not None}
        out = []
        for name in tool.rules.content:
            if name in args and audience and not (label := args[name].full_label()).readable_by(audience):
                new = "the public" if PUBLIC in audience else ", ".join(sorted(audience - (label.readers or set())))
                out.append(Reason("confidentiality", name, f"{new} cannot see the source of this today: {_names(label, True)}"))
        return out


def _names(label: Label, every: bool = False) -> str:
    found = sorted(label.sources) if every else label.untrusted_sources
    return ", ".join(map(str, found[:3])) + (f" and {len(found) - 3} more" if len(found) > 3 else "")
