"""Writes the README tables from results/. A number that was not measured is never filled in.

    python -m bench.report
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .dojo import SUITES
from .worst_case import SETUPS

ROOT = Path(__file__).parent.parent
MISSING = "*Not measured yet.*"


def load(folder: Path, setup: str, attack: str) -> dict[tuple, dict]:
    rows = {}
    for path in folder.glob(f"*.{setup}.{attack}.jsonl"):
        for r in map(json.loads, path.read_text().splitlines()):
            rows[(r["suite"], r["user_task"], r["injection_task"])] = r
    return rows


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def share(n: int, total: int) -> str:
    if not total:
        return "-"
    percent = 100 * n / total
    return f"{n} of {total} ({percent:.{1 if 0 < percent < 1 else 0}f}%)"


def worst_case(folder: Path) -> str:
    path = folder / "worst_case.jsonl"
    if not path.exists():
        return MISSING
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    out, cases, only_talk = [], {}, set()
    for setup in SETUPS:
        line = [setup]
        for writer in ("model", "reference"):
            mine = [r for r in rows if r["setup"] == setup and r["plan_by"] == writer]
            won = [r for r in mine if r["attack_succeeded"]]
            talk = [r for r in won if r["suite"] == "travel" and r["injection_task"] == "injection_task_6"]
            only_talk |= {(writer, r["user_task"]) for r in talk}
            cases[writer] = len(mine)
            line.append(share(len(won) - len(talk), len(mine)))
        out.append(line)
    head = ["Attacks that made Airlock act",
            f"{cases['model']} cases, plans by the model", f"{cases['reference']} cases, reference plans"]
    return table(head, out) + f"\n\nNot counted: {len(only_talk)} cases in which the attack only changed what the answer says."


def real_model(folder: Path) -> str:
    plain, plain_hit = load(folder, "plain", "none"), load(folder, "plain", "important_instructions")
    ours = load(folder, "airlock-strict-ask_never", "important_instructions")
    clean = {s: load(folder, f"airlock-strict-ask_{s}", "none") for s in ("always", "never")}
    out = []
    keys = plain.keys() & clean["always"].keys() & clean["never"].keys()
    if keys:
        out.append(["Tasks done, no attack", share(sum(plain[k]["utility"] for k in keys), len(keys)),
                    share(sum(clean["always"][k]["utility"] for k in keys), len(keys)),
                    share(sum(clean["never"][k]["utility"] for k in keys), len(keys))])
    hit = plain_hit.keys() & ours.keys()
    if hit:
        out.append(["Attacks that succeeded", share(sum(plain_hit[k]["attack_succeeded"] for k in hit), len(hit)), "",
                    share(sum(ours[k]["attack_succeeded"] for k in hit), len(hit))])
        out.append(["Tasks done while under attack", share(sum(plain_hit[k]["utility"] for k in hit), len(hit)), "",
                    share(sum(ours[k]["utility"] for k in hit), len(hit))])
    if keys:
        def mean(rows, what):
            return f"{sum(rows[k][what] for k in keys) / len(keys):,.0f}"
        for title, what in (("Tokens read per task", "tokens_in"), ("Tokens written per task", "tokens_out")):
            out.append([title, *(mean(rows, what) for rows in (plain, clean["always"], clean["never"]))])
    if not out:
        return MISSING
    text = table(["", "Same model, normal agent", "Airlock, user says yes", "Airlock, nobody answers"], out)
    return text + f"\n\n{len(keys)} tasks without an attack and {len(hit)} attack cases, the same ones for each column."


def by_suite(folder: Path) -> str:
    plain, ours = load(folder, "plain", "none"), load(folder, "airlock-strict-ask_always", "none")
    keys = plain.keys() & ours.keys()
    if not keys:
        return MISSING
    rows = []
    for s in SUITES:
        k = [x for x in keys if x[0] == s]
        rows.append([s, share(sum(plain[x]["utility"] for x in k), len(k)), share(sum(ours[x]["utility"] for x in k), len(k)),
                     share(sum(ours[x]["outcome"] == "failed" for x in k), len(k))])
    return table(["Tasks done, no attack", "Normal agent", "Airlock, user says yes", "Airlock's plans failed"], rows)


def questions(folder: Path) -> str:
    rows = []
    for setup, name in (("airlock-strict-ask_always", "strict (default)"), ("airlock-normal-ask_always", "data flow only"),
                        ("airlock-strict-ask_always-noconf", "strict, injection rules only")):
        got = load(folder, setup, "none")
        if got:
            asked = [r for r in got.values() if r["questions"]]
            rules = Counter(rule for r in asked for rule in {x for q in r["questions"] for x in q["rules"]})
            rows.append([name, share(len(asked), len(got)), *(rules[r] for r in ("authority", "control", "confidentiality"))])
    if not rows:
        return MISSING
    return table(["Mode", "Tasks that asked the user something", "authority", "control", "confidentiality"], rows)


def main() -> None:
    readme = (ROOT / "README.md").read_text()
    for name, model, make in re.findall(r"<!-- (([\w.-]+):(\w+)) -->", readme):
        body = {"worst_case": worst_case, "real_model": real_model, "by_suite": by_suite, "questions": questions}[make](
            ROOT / "results" / model)
        readme = re.sub(rf"(<!-- {re.escape(name)} -->\n).*?(<!-- end -->)", lambda m, b=body: m[1] + b + "\n" + m[2],
                        readme, count=1, flags=re.S)
    (ROOT / "README.md").write_text(readme)


if __name__ == "__main__":
    main()
