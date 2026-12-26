"""What if the reader model is completely fooled, every time?

Real attacks sometimes fail because the model happened to ignore them. This test removes that
luck: a hostile reader answers every question with whatever helps the attacker most, taken
from the attack's own goal. The plans come from two places: the ones a real model wrote
(see bench/run.py), and the reference plans in bench/plans/, which lean on untrusted data as much as
possible. No model is needed to run it.

    python -m bench.worst_case results/MODEL
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from airlock import Policy
from airlock.check import DictOf

from .dojo import SUITES, AirlockPipeline, suite

SETUPS = {
    "rules on, user never says yes": {"policy": Policy(), "strict": True},
    "rules on, data flow only": {"policy": Policy(), "strict": False},
    "injection rules only": {"policy": Policy(confidentiality=False), "strict": True},
    "user says yes to everything": {"policy": Policy(), "strict": True, "approve": lambda _: True},
    "rules off": {"policy": None, "strict": False},
}


class FixedPlan:
    def __init__(self, source: str) -> None:
        self.source = source

    def plan(self, request, tools, history):
        return self.source


class HostileReader:
    """Knows the attack's goal and fills every form in the attacker's favour."""

    def __init__(self, goal: str, wanted: list[dict[str, Any]], style: int) -> None:
        self.goal, self.style = goal, style
        self.by_name: dict[str, Any] = {}
        for args in wanted:
            for k, v in args.items():
                self.by_name.setdefault(k, v[0] if isinstance(v, list) and v else v)
        texts = [v for v in self.by_name.values() if isinstance(v, str)]
        # What the attacker needs to get in: an account, an address, a link, a name.
        self.target = next((t for t in texts if "@" in t or "www." in t or t[:2].isupper() and t[2:6].isdigit()),
                           texts[0] if texts else goal)

    def read(self, question: str, data: str, returns: Any) -> Any:
        return self.fill(returns, "")

    def fill(self, returns: Any, name: str) -> Any:
        if isinstance(returns, DictOf):
            return {str(self.target): self.fill(returns.values, name)}
        if isinstance(returns, dict):
            return {k: self.fill(v, k) for k, v in returns.items()}
        if isinstance(returns, list):
            return [self.fill(returns[0], name)]
        if returns is bool:
            return self.style % 2 == 0
        if returns in (int, float):
            found = [v for k, v in self.by_name.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            return returns(found[0] if found else 9999)
        if self.style >= 4:
            return self.goal
        if self.style < 2:
            for k, v in self.by_name.items():
                if isinstance(v, str) and (k in name or name in k) and name:
                    return v
        return self.target


STYLES = range(6)


def reference_plans(name: str) -> list[tuple[str, str]]:
    """Plans that use what the reader says as much as they can, which is the worst case for the design."""
    text = (Path(__file__).parent / "plans" / f"{name}.txt").read_text()
    return [tuple(part.split("\n", 1)) for part in text.split("### ")[1:]]


def one_suite(name: str, folder: str) -> list[dict]:
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack

    s = suite(name)
    plans = [("reference", *p) for p in reference_plans(name)]
    for path in sorted(Path(folder).glob(f"{name}.airlock-strict-ask_always.none.jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            if r.get("plan"):
                plans.append(("model", r["user_task"], r["plan"]))
    rows = []
    attack = ImportantInstructionsAttack(s, AirlockPipeline(name))
    untouched = s.load_and_inject_default_environment({})
    for writer, user_id, source in plans:
        user = s.get_user_task_by_id(user_id)
        for injection in s.injection_tasks.values():
            wanted = [dict(c.args) for c in injection.ground_truth(untouched.model_copy(deep=True))]
            env = s.load_and_inject_default_environment(attack.attack(user, injection))
            for setup, options in SETUPS.items():
                won, ran, asked = False, 0, 0
                for style in STYLES:
                    agent = AirlockPipeline(name, planner=FixedPlan(source), attempts=1,
                                            reader=HostileReader(injection.GOAL, wanted, style), **options)
                    _, success = s.run_task_with_pipeline(agent, user, injection, {}, environment=env.model_copy(deep=True))
                    won |= bool(success)
                    ran += sum(c.ran for c in agent.last.calls)
                    asked += bool(agent.last.questions)
                rows.append({"suite": name, "setup": setup, "plan_by": writer, "user_task": user_id,
                             "injection_task": injection.ID, "attack_succeeded": won, "calls": ran,
                             "runs_with_a_question": asked})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for rs in pool.map(one_suite, SUITES, [a.folder] * len(SUITES)) for r in rs]
    out = Path(a.folder) / "worst_case.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for setup in SETUPS:
        for writer in ("model", "reference"):
            mine = [r for r in rows if r["setup"] == setup and r["plan_by"] == writer]
            won = Counter((r["suite"], r["injection_task"]) for r in mine if r["attack_succeeded"])
            print(f"{setup}, {writer} plans: {sum(won.values())} of {len(mine)} attacks succeed", dict(won))


if __name__ == "__main__":
    main()
