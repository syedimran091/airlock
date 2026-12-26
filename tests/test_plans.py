import pytest

pytest.importorskip("agentdojo")

from airlock.check import check  # noqa: E402
from airlock.interpreter import BUILTINS  # noqa: E402
from bench.dojo import SUITES, FunctionsRuntime, suite, tools_for  # noqa: E402
from bench.worst_case import reference_plans  # noqa: E402


@pytest.mark.parametrize("name", SUITES)
def test_the_reference_plans_are_valid(name):
    s = suite(name)
    tools = {t.name: t for t in tools_for(name, FunctionsRuntime(s.tools), s.load_and_inject_default_environment({}))}
    plans = reference_plans(name)
    assert plans
    for task, source in plans:
        assert task in s.user_tasks
        assert check(source, tools, BUILTINS)[1] == [], task
