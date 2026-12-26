"""Where a value came from, and who is allowed to see it.

Every value in a running plan carries a Label. Joining two labels is a union of
sources and an intersection of readers, so a label can only get more careful.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

MANY = 40


@dataclass(frozen=True, order=True)
class Source:
    """One tool result that a value depends on, such as `read_file#2 (bill.txt)`."""

    tool: str
    call: int = 0
    detail: str = ""
    trusted: bool = False

    def __str__(self) -> str:
        return self.tool + (f"#{self.call}" if self.call else "") + (f" ({self.detail})" if self.detail else "")


@dataclass(frozen=True)
class Label:
    """`sources` is empty for values the user's own request put in the plan.

    `readers` is None when anyone may see the value, else the set of people who may.
    """

    sources: frozenset[Source] = frozenset()
    readers: frozenset[str] | None = None

    @property
    def trusted(self) -> bool:
        return all(s.trusted for s in self.sources)

    @property
    def untrusted_sources(self) -> list[Source]:
        return sorted(s for s in self.sources if not s.trusted)

    def join(self, other: Label) -> Label:
        if other is self or other == USER:
            return self
        if self == USER:
            return other
        if self.readers is None:
            readers = other.readers
        elif other.readers is None:
            readers = self.readers
        else:
            readers = self.readers & other.readers
        sources = self.sources | other.sources
        if len(sources) > MANY:  # name the tools instead of every single call
            sources = frozenset(Source(s.tool, 0, "many calls", s.trusted) for s in sources)
        return Label(sources, readers)

    def readable_by(self, people: Iterable[str]) -> bool:
        if self.readers is None:
            return True
        return PUBLIC not in (who := set(people)) and who <= self.readers


USER = Label()
PUBLIC = "*"  # an audience of "anyone at all", such as a web page


def join_all(labels: Iterable[Label]) -> Label:
    out = USER
    for label in labels:
        out = out.join(label)
    return out
