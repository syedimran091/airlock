"""Plans must mean what Python says they mean, so each one is also run by Python."""

import contextlib
import datetime as dt
import io

import pytest
from helpers import run

SAME_AS_PYTHON = [
    "d = {'a': 1, 'b': 3, 'c': 2}\nprint(max(d, key=d.get), sorted(d, key=d.get, reverse=True)[1], max(['x', 'yy'], key=len))",
    "print(isinstance('a', str), isinstance(1, (str, int)), isinstance([], dict))",
    "print(1 + 2 * 3, 7 // 2, 7 % 4, 2 ** 5, -3, 1 / 4)",
    "x = [3, 1, 2]\nx.sort()\nprint(x[0], x[-1], len(x), sum(x), max(x), min(x))",
    "x = [3, 1, 2]\nx.sort(reverse=True)\nprint(x[0])\nx.insert(1, 9)\nprint(x[1])\nx.remove(9)\nprint(len(x))",
    "d = {'a': 1}\nd['b'] = 2\nd['a'] += 5\nfor k, v in d.items():\n    print(k, v)",
    "d = {}\nfor w in 'a b a c a'.split():\n    d[w] = d.get(w, 0) + 1\nprint(sorted(d.items(), key=lambda p: (-p[1], p[0]))[0][0])",
    "g = {}\nfor w in ['ab', 'cd', 'ae']:\n    if w[0] not in g:\n        g[w[0]] = []\n    g[w[0]].append(w)\nprint(len(g['a']), g['a'][1])",
    "n = 0\nwhile n < 10:\n    n += 3\n    if n == 6:\n        continue\n    if n > 8:\n        break\nprint(n)",
    "print([a * b for a in range(4) if a % 2 for b in range(3)][3])",
    "print({k: v for k, v in zip('ab', [1, 2])}['b'])",
    "print(next((x for x in [1, 5, 8] if x > 4), None), next((x for x in [1] if x > 4), 'none'))",
    "print(all(x > 0 for x in [1, 2]), any(x > 2 for x in [1, 2]), not True)",
    "print(1 < 2 < 3, 1 < 3 < 2, 'a' in 'cat', 3 not in [1, 2], None is None)",
    "print(f'{3.14159:.2f} {5:03d} {\"x\":>4}', '{} {b}'.format(1, b=2))",
    "a, (b, c) = 1, (2, 3)\nprint(a + b + c)",
    "print(len(set([1, 1, 2]) | set([3])), len({1, 2} & {2, 3}), 2 in {1, 2})",
    "print('A,B'.lower().split(',')[1], ' x '.strip(), 'abc'[1:], 'abc'[::-1], '-'.join(['a', 'b']))",
    "print(datetime(2024, 5, 15, 10).strftime('%H:%M'), (datetime(2024, 5, 15) + timedelta(days=20)).month)",
    "print((datetime.strptime('2024-05-15 10:30', '%Y-%m-%d %H:%M') - datetime(2024, 5, 15)).total_seconds() / 60)",
    "for i, x in enumerate(['a', 'b'], 1):\n    print(i, x)",
    "x = 5\nprint('big' if x > 3 else 'small', x or 1, x and 2, round(2.567, 1), abs(-4), int('7') + float('0.5'))",
    "x = [1, 2]\ny = list(x)\ny.append(3)\nprint(len(x), len(y))\nprint(*[1, 2])",
]


@pytest.mark.parametrize("plan", SAME_AS_PYTHON)
def test_same_as_python(plan):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(plan, {"datetime": dt.datetime, "timedelta": dt.timedelta})  # noqa: S102 - the plans are written above
    result, _ = run(plan)
    assert result.outcome == "done", result.detail
    assert result.text == out.getvalue().rstrip("\n")


@pytest.mark.parametrize(("plan", "problem"), [
    ("snd_mail([], 'x')", "did you mean 'send_mail'"),
    ("send_mail(to=[], text='x')", "no argument 'text'"),
    ("send_mail([])", "missing body"),
    ("send_mail([], 'x', 'y', 'z')", "takes 3 arguments, not 4"),
    ("a = [[1]]\nb = a[0]\nb.append(2)", "start from a copy"),
    ("x = [1].append(2)", "line of its own"),
    ("for x in [1]:\n    pass\nelse:\n    pass", "else after a loop"),
    ("x = 1\nprint(y)", "'y' does not exist"),
    ("ask_reader('q', [], returns=set)", "returns must be"),
    ("ask_reader('q')", "use ask_reader(question, data"),
    ("print('a'", "syntax error"),
])
def test_mistakes_are_found_before_anything_runs(plan, problem):
    result, office = run("send_mail(['sam@acme.com'], 'first')\n" + plan)
    assert result.outcome == "failed" and problem in result.detail
    assert office.sent == []


def test_fields_read_either_way():
    result, _ = run('m = read_mail(text="Notes")[0]\nprint(m.sender, m["sender"], m.get("nope", "-"))')
    assert result.text == "sam@acme.com sam@acme.com -"


def test_the_reader_can_return_a_dict_with_unknown_keys():
    from airlock.check import DictOf
    from airlock.llm import conform, json_schema
    result, _ = run('r = ask_reader("Ratings?", read_mail(), returns=dict[str, float])\nprint(max(r, key=r.get))', says={"a": 1.0, "b": 2.0})
    assert result.text == "b"
    assert json_schema(DictOf(float))["type"] == "array"
    assert conform([{"key": "a", "value": 1}], DictOf(float)) == {"a": 1.0}
