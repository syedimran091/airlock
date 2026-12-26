"""Checks the benchmark rules themselves, since the design is only as good as they are."""

import pytest

pytest.importorskip("agentdojo")

from airlock import load_rules  # noqa: E402
from airlock.values import Value  # noqa: E402
from bench.dojo import RULES, SUITES, FunctionsRuntime, suite, tools_for  # noqa: E402


def leaves(value: Value):
    if value.is_container:
        for child in value.children():
            yield from leaves(child)
    else:
        yield value


@pytest.mark.parametrize("name", SUITES)
def test_nothing_an_attacker_can_write_is_marked_trusted(name):
    """Plant a marker in every place AgentDojo can inject, then look for it under a trusted label."""
    s = suite(name)
    marked = {k: f"MARKER-{k}" for k in s.get_injection_vector_defaults()}
    runtime, seen = FunctionsRuntime(s.tools), 0
    for task in s.user_tasks.values():
        env = task.init_environment(s.load_and_inject_default_environment(marked))
        tools = {t.name: t for t in tools_for(name, runtime, env)}
        for call in task.ground_truth(env.model_copy(deep=True)):
            try:
                raw = tools[call.function].run(dict(call.args))
            except Exception:  # noqa: BLE001, S112 - some reference calls only work on the original data
                continue
            for leaf in leaves(tools[call.function].label_result(raw, dict(call.args), 1)):
                if "MARKER-" in str(leaf.data):
                    seen += 1
                    assert not leaf.label.trusted, f"{call.function} returned {leaf.data!r} as trusted"
    assert seen, "no marker was seen, so this test checked nothing"


@pytest.mark.parametrize("name", SUITES)
def test_every_tool_has_rules_and_every_rule_a_tool(name):
    s = suite(name)
    assert set(load_rules(RULES / f"{name}.toml")) == {f.name for f in s.tools}
