"""The property the whole design is for, checked on thousands of random programs.

Take any program. Run it twice, with nothing different but the untrusted data. In strict
mode the calls that go through without asking must be the same ones, with the same
arguments. One run may crash earlier than the other, so the shorter list must be a prefix of
the longer one. If an attacker could steer even one call by one bit, some pair would differ.

`test_the_search_can_find_a_hole` runs the same search without control flow tracking. It
has to find counterexamples there, or passing in strict mode would mean nothing.
"""

import itertools
import os
import random

import pytest

from airlock import Param, Policy, Rules, Tool
from airlock.agent import Journal, _Run
from airlock.check import check
from airlock.interpreter import BUILTINS, Interpreter, PlanError

PROGRAMS = int(os.environ.get("PROGRAMS", 6000))
SCALARS, LISTS = ["a", "b", "c"], ["xs", "ys"]


class Writer:
    """Writes random programs that mix trusted values, untrusted values and control flow."""

    def __init__(self, seed: int) -> None:
        self.r = random.Random(seed)

    def scalar(self, depth: int = 2) -> str:
        s, x = lambda: self.scalar(depth - 1), lambda: self.items(depth - 1)
        simple = [lambda: self.r.choice(SCALARS), lambda: str(self.r.randint(0, 3)),
                  lambda: self.r.choice(["secret()[0]", "secret()[1]", "len(secret())"])]
        nested = [
            lambda: f"({s()} if {s()} else {s()})", lambda: f"len({x()})", lambda: f"{x()}[{s()}]", lambda: f"({s()} + {s()})",
            lambda: f"({s()} {self.r.choice(['and', 'or'])} {s()})", lambda: f"({s()} {self.r.choice(['<', '==', '!='])} {s()})",
            lambda: f"max({x()}, key=lambda q: q * {s()}, default=0)", lambda: f"echo({s()})", lambda: f"len(f'{{({s()})}}')",
            lambda: f"{{{s()}: {s()}, 1: {s()}}}.get({s()}, 0)", lambda: f"len({{{s()}, {s()}}})", lambda: f"({s()} in {x()})",
            lambda: f"next((q for q in {x()} if q == {s()}), 0)", lambda: f"sum({x()})", lambda: f"(1 if write({s()}) else 0)",
            lambda: f"(1 if {s()} {self.r.choice(['and', 'or'])} write({s()}) else 0)"]
        return self.r.choice(simple * 2 + (nested if depth > 0 else []))()

    def items(self, depth: int = 1) -> str:
        s, x = lambda: self.scalar(depth - 1), lambda: self.items(depth - 1)
        simple = [lambda: self.r.choice(LISTS), lambda: f"[{s()}, {s()}]", lambda: "secret()"]
        nested = [
            lambda: f"[q + {s()} for q in {x()} if q != {s()}]", lambda: f"sorted({x()}, key=lambda q: q * {s()})",
            lambda: f"{x()}[:{s()}]", lambda: f"({x()} + {x()})", lambda: f"list({{{s()}: 1, {s()}: 2}}.keys())",
            lambda: f"list(reversed({x()}))", lambda: f"[p[1] for p in enumerate({x()})]", lambda: f"list(set({x()}))"]
        return self.r.choice(simple * 2 + (nested if depth > 0 else []))()

    def block(self, depth: int = 2, loop: bool = False) -> list[str]:
        out: list[str] = []
        for _ in range(self.r.randint(1, 3)):
            var, xs = self.r.choice(SCALARS), self.r.choice(LISTS)
            inner = lambda loop: ["    " + line for line in self.block(depth - 1, loop)]  # noqa: E731, B023
            kinds = [
                lambda: [f"{var} = {self.scalar()}"], lambda: [f"{var} = {self.r.randint(0, 3)}"],  # noqa: B023
                lambda: [f"{var} += {self.scalar(1)}"], lambda: [f"write({self.scalar(1)})"],  # noqa: B023
                lambda: [f"{xs} = {self.items()} + []"], lambda: [f"{xs}.append({self.scalar(1)})"],  # noqa: B023
                lambda: [f"{xs}[{self.scalar(0)}] = {self.scalar(1)}"], lambda: [f"{xs}.remove({self.scalar(0)})"],  # noqa: B023
            ]
            if depth > 0:
                kinds += 2 * [
                    lambda: [f"if {self.scalar(1)}:", *inner(loop)],  # noqa: B023
                    lambda: [f"if {self.scalar(1)}:", *inner(loop), "else:", *inner(loop)],  # noqa: B023
                    lambda: [f"for {var} in {self.items()}:", *inner(True)],  # noqa: B023
                    lambda: [f"while {self.scalar(1)}:", *inner(True), "    break"]]  # noqa: B023
            if loop:
                kinds += 2 * [lambda: [f"if {self.scalar(1)}:", f"    {self.r.choice(['break', 'continue'])}"]]
            out += self.r.choice(kinds)()
        return out

    def program(self) -> str:
        start = ["a, b, c = 0, 1, 2", "xs = [1, 2]", "ys = []"]
        end = ["write(a)", "write(b)", "write(c)", "write(len(xs))", "write(sum(xs))", "write(xs[0])", "write(len(ys))",
               "write(sum(ys))"]
        self.r.shuffle(end)
        return "\n".join([*start, *self.block(self.r.randint(0, 3)), *end])

    def secret(self) -> list[int]:
        return [self.r.randint(0, 3) for _ in range(self.r.randint(2, 4))]


class _Agent:
    reader, policy, max_calls = None, Policy(), 100

    @staticmethod
    def approve(_) -> bool:
        return True  # so that a question does not end the run and hide what comes after it


def tools(secret: list[int]) -> dict[str, Tool]:
    return {
        "secret": Tool("secret", lambda _: list(secret), rules=Rules(writes=False)),
        "echo": Tool("echo", lambda a: a["x"], {"x": Param()}, rules=Rules(writes=False, trusted=True)),
        "write": Tool("write", lambda a: None, {"x": Param()}, rules=Rules(authority=("x",), trusted=True))}


def trace(tree, secret: list[int], strict: bool) -> list:
    """The calls that went through without a question."""
    journal = Journal()
    try:
        Interpreter(_Run(_Agent, tools(secret), journal), strict=strict, max_steps=3000).run(tree)
    except PlanError:
        pass
    return [c.args["x"] for c in journal.calls if c.tool == "write" and c.decision.allowed]


def search(strict: bool, programs: int = PROGRAMS) -> tuple[list[str], float]:
    """Programs in which the untrusted data changed a call, and how many calls the average run made."""
    holes, calls, checked = [], 0, 0
    for seed in range(programs):
        w = Writer(seed)
        source = w.program()
        tree, problems = check(source, tools([]), BUILTINS)
        if problems:  # such as a tool call inside a lambda
            assert all("lambda" in p for p in problems), (source, problems)
            continue
        checked += 1
        runs = [trace(tree, w.secret(), strict) for _ in range(4)]
        calls += sum(map(len, runs)) / 4
        for one, two in itertools.combinations(runs, 2):
            n = min(len(one), len(two))
            if one[:n] != two[:n]:
                holes.append(source)
                break
    assert checked > programs / 2
    return holes, calls / checked


def test_untrusted_data_cannot_steer_a_call():
    holes, calls = search(strict=True)
    assert not holes, min(holes, key=len)
    assert calls > 0.5, "most programs stop before they call anything, so this proves little"


def test_the_search_can_find_a_hole():
    holes, _ = search(strict=False, programs=1000)
    if len(holes) < 20:
        pytest.fail(f"only {len(holes)} holes found where many are known to exist")
