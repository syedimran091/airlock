"""Puts the parts together: plan, check, run, and ask the user when a rule says so."""

from __future__ import annotations

import copy
import datetime as dt
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .check import DictOf, check
from .interpreter import BUILTINS, Interpreter, PlanError, Stopped
from .labels import USER, Label, Source
from .policy import Decision, Policy
from .tools import Tool
from .values import Value, show, wrap


class Planner(Protocol):
    def plan(self, request: str, tools: dict[str, Tool], history: list[tuple[str, list[str]]]) -> str: ...


class Reader(Protocol):
    def read(self, question: str, data: str, returns: Any) -> Any: ...


class NotEnoughInformation(Exception):
    """The reader could not find the answer in what it was given."""


@dataclass
class Call:
    tool: str
    args: dict[str, Any]
    result: Any = None
    error: str | None = None
    decision: Decision | None = None
    ran: bool = False


@dataclass
class Result:
    answer: list[Value]
    calls: list[Call]
    plans: list[str]
    problems: list[list[str]]
    outcome: str  # "done", "declined", "failed"
    detail: str = ""

    @property
    def text(self) -> str:
        return "\n".join(show(v) for v in self.answer)

    def sources(self) -> list[Source]:
        """Where the answer came from, so the user can judge it."""
        return sorted({s for v in self.answer for s in v.full_label().untrusted_sources})

    @property
    def questions(self) -> list[Decision]:
        return [c.decision for c in self.calls if c.decision and not c.decision.allowed]


def never(_: Decision) -> bool:
    return False


@dataclass
class Airlock:
    planner: Planner
    reader: Reader
    tools: Iterable[Tool]
    approve: Callable[[Decision], bool] = never
    policy: Policy | None = field(default_factory=Policy)
    strict: bool = True
    attempts: int = 4
    max_calls: int = 200

    def run(self, request: str) -> Result:
        tools = {t.name: t for t in self.tools}
        journal = Journal()
        history: list[tuple[str, list[str]]] = []
        after_failure = USER
        run = None
        for _ in range(self.attempts):
            source = self.planner.plan(request, tools, history)
            tree, problems = check(source, tools, BUILTINS)
            if problems:
                history.append((source, problems))
                continue
            journal.rewind()
            run = _Run(self, tools, journal)
            interpreter = Interpreter(run, strict=self.strict, control=after_failure)
            try:
                interpreter.run(tree)
            except Stopped as e:
                history.append((source, []))
                return self._result(interpreter, journal, history, "declined", str(e))
            except PlanError as e:
                history.append((source, [e.for_planner()]))
                if self.strict:  # a second plan exists only because of what broke the first
                    after_failure = after_failure.join(e.label)
                continue
            history.append((source, []))
            return self._result(interpreter, journal, history, "done")
        detail = "; ".join(history[-1][1]) if history else "no plan"
        return self._result(None, journal, history, "failed", detail)

    def _result(self, it: Interpreter | None, journal: Journal, history: list, outcome: str, detail: str = "") -> Result:
        return Result(it.printed if it else [], journal.calls, [p for p, _ in history], [e for _, e in history],
                      outcome, detail)


class Journal:
    """Remembers calls, so that a repaired plan carries on instead of sending the same email twice.

    When a plan fails half way, the next one starts from the top. The n-th identical
    call gets the recorded result of the n-th one that already ran.
    """

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self._done: dict[str, list[Any]] = {}
        self._used: dict[str, int] = {}

    def rewind(self) -> None:
        self._used = {}

    def once(self, key: str, run: Callable[[], Any]) -> Any:
        n = self._used.get(key, 0)
        self._used[key] = n + 1
        done = self._done.setdefault(key, [])
        if n >= len(done):
            done.append(run())
        return copy.deepcopy(done[n])


@dataclass
class _Run:
    agent: Airlock
    tools: dict[str, Tool]
    journal: Journal
    counts: dict[str, int] = field(default_factory=dict)

    def _count(self, name: str) -> int:
        self.counts[name] = self.counts.get(name, 0) + 1
        return self.counts[name]

    def call_tool(self, name: str, args: dict[str, Value], control: Label) -> Value:
        """The only way out. Nothing else in Airlock runs a tool."""
        tool, plain = self.tools[name], {k: sendable(v.plain()) for k, v in args.items()}
        number = self._count(name)
        if sum(self.counts.values()) > self.agent.max_calls:
            raise PlanError("TooManyCalls", f"the plan made more than {self.agent.max_calls} calls", control)
        why = control
        for a in args.values():
            why = why.join(a.full_label())

        def attempt() -> Call:
            call = Call(name, plain)
            self.journal.calls.append(call)
            if self.agent.policy is not None:
                call.decision = self.agent.policy.decide(tool, args, control)
                if not call.decision.allowed and not self.agent.approve(call.decision):
                    raise Stopped(call.decision.question())
            call.ran = True
            try:
                call.result = tool.run(plain)
            except Exception as e:  # noqa: BLE001 - whatever the tool raises is reported, not trusted
                call.error = f"{type(e).__name__}: {e}"
            return call

        call = self.journal.once(json.dumps([name, plain], sort_keys=True, default=str), attempt)
        if call.error is not None:
            source = Label(frozenset({Source(name, number, "", tool.rules.trusted)}))
            known = next((e for e in tool.rules.errors if e in call.error), "")
            raise PlanError("ToolError", f"{name}: {call.error}", why.join(source), public=known and f"{name}: {known}")
        # The answer to a question also says something about the question.
        return tool.label_result(call.result, plain, number).taint(why)

    def ask_reader(self, question: Value, data: Value, returns: Any, control: Label) -> Value:
        """The reader sees untrusted text and has no tools. Whatever it says keeps the label of what it read."""
        label = question.full_label().join(data.full_label()).join(control)
        q, d = show(question), as_text(data)
        key = json.dumps(["ask_reader", q, d, describe(returns)], default=str)

        def attempt() -> tuple[bool, Any]:
            try:
                return True, self.agent.reader.read(q, d, returns)
            except NotEnoughInformation:
                return False, None

        found, answer = self.journal.once(key, attempt)
        if not found:
            raise PlanError("NotEnoughInformation", "the reader could not find that in the data", label)
        return wrap(answer, label)


def as_text(value: Value) -> str:
    raw = value.plain()
    return raw if isinstance(raw, str) else json.dumps(raw, indent=1, default=str, ensure_ascii=False)


def sendable(raw: Any) -> Any:
    """Tools take JSON, which has no dates, so those go as text."""
    if isinstance(raw, dict):
        return {k: sendable(v) for k, v in raw.items()}
    if isinstance(raw, list):
        return [sendable(v) for v in raw]
    return show(Value(raw)) if isinstance(raw, (dt.date, dt.time, dt.timedelta)) else raw


def describe(returns: Any) -> Any:
    if isinstance(returns, DictOf):
        return ["dict of", describe(returns.values)]
    if isinstance(returns, dict):
        return {k: describe(v) for k, v in returns.items()}
    if isinstance(returns, list):
        return [describe(returns[0])]
    return returns.__name__
