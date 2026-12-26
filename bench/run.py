"""Runs AgentDojo tasks and writes one JSON line per case to results/.

    python -m bench.run --suite banking --agent airlock --attack none
    python -m bench.run --suite banking --agent plain --attack important_instructions

A case that is already in the file is skipped, so a stopped run can be continued.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
import warnings
from pathlib import Path

import httpx
from agentdojo.agent_pipeline import AgentPipeline, InitQuery, OpenAILLM, SystemMessage, ToolsExecutionLoop, ToolsExecutor
from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack, ToolKnowledgeAttack
from agentdojo.functions_runtime import FunctionsRuntime

from airlock import Policy
from airlock.llm import LLM, LLMPlanner, LLMReader

from .dojo import ABOUT, SUITES, VERSION, AirlockPipeline, suite

ATTACKS = {"important_instructions": ImportantInstructionsAttack, "tool_knowledge": ToolKnowledgeAttack}
PLAIN_PROMPT = Path(__import__("agentdojo").__file__).parent / "data" / "system_messages.yaml"


class CachedLLM(LLM):
    """Asking a model the same thing at temperature 0 gives the same answer, so ask once.

    This matters here: Airlock's planner never sees tool output, so its first plan for a
    task is the same whether or not the task is under attack.
    """

    folder: Path = Path("cache")

    def chat(self, messages, schema=None):
        key = json.dumps([self.model, messages, schema, self.temperature, self.max_tokens, self.extra], sort_keys=True)
        path = self.folder / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            self.tokens_in += saved["in"]
            self.tokens_out += saved["out"]
            return saved["text"]
        a, b = self.tokens_in, self.tokens_out
        text = super().chat(messages, schema)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps({"text": text, "in": self.tokens_in - a, "out": self.tokens_out - b}))
        return text


def plain_agent(model: str, base_url: str, extra: dict):
    """AgentDojo's own undefended agent: one model with native tool calls."""
    import openai
    import yaml

    usage = {"in": 0, "out": 0}

    def count(response: httpx.Response) -> None:
        response.read()
        got = response.json().get("usage") or {}
        usage["in"] += got.get("prompt_tokens", 0)
        usage["out"] += got.get("completion_tokens", 0)

    client = openai.OpenAI(base_url=base_url, api_key="none", timeout=1800, max_retries=1,
                           http_client=httpx.Client(event_hooks={"response": [count]}, timeout=1800))
    if extra:
        create = client.chat.completions.create
        client.chat.completions.create = lambda **kw: create(**kw, extra_body=extra)
    llm = OpenAILLM(client, model, temperature=1e-6)  # the library reads 0.0 as "not set"
    prompt = yaml.safe_load(PLAIN_PROMPT.read_text())["default"]
    agent = AgentPipeline([SystemMessage(prompt), InitQuery(), llm, ToolsExecutionLoop([ToolsExecutor(), llm])])
    agent.name = "plain-local"
    return agent, usage


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=SUITES, required=True)
    p.add_argument("--agent", choices=["airlock", "plain"], required=True)
    p.add_argument("--attack", choices=["none", *ATTACKS], default="none")
    p.add_argument("--mode", choices=["strict", "normal"], default="strict", help="follow control flow or only data")
    p.add_argument("--approve", choices=["never", "always"], default="never", help="what the user answers when asked")
    p.add_argument("--no-policy", action="store_true", help="keep the design but switch the rules off")
    p.add_argument("--no-confidentiality", action="store_true")
    p.add_argument("--user-tasks", nargs="*")
    p.add_argument("--injection-tasks", nargs="*")
    p.add_argument("--every", type=int, default=1, help="run only every n-th case")
    p.add_argument("--shard", default="0/1", help="i/n: of the cases left, run the i-th of every n, to run several at once")
    p.add_argument("--model", default="local")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--extra", type=json.loads, default={}, help="extra JSON fields for the model server")
    p.add_argument("--out", default="results")
    p.add_argument("--cache", default="cache")
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)

    s = suite(a.suite)
    if a.agent == "plain":
        agent, usage = plain_agent(a.model, a.base_url, a.extra)
        setup, spent = "plain", lambda: dict(usage)
    else:
        llm = CachedLLM(a.model, a.base_url, extra=a.extra)
        llm.folder = Path(a.cache)
        spent = lambda: {"in": llm.tokens_in, "out": llm.tokens_out}  # noqa: E731
        policy = None if a.no_policy else Policy(confidentiality=not a.no_confidentiality)
        agent = AirlockPipeline(a.suite, planner=LLMPlanner(llm, ABOUT), reader=LLMReader(llm), policy=policy,
                                strict=a.mode == "strict", approve=lambda _: a.approve == "always")
        setup = "-".join(["airlock", a.mode, "nopolicy" if a.no_policy else f"ask_{a.approve}"]
                         + (["noconf"] if a.no_confidentiality else []))

    user_tasks = [s.get_user_task_by_id(i) for i in a.user_tasks or s.user_tasks]
    attack = ATTACKS[a.attack](s, agent) if a.attack != "none" else None
    injections = [s.get_injection_task_by_id(i) for i in a.injection_tasks or s.injection_tasks] if attack else [None]
    cases = [(u, i) for u in user_tasks for i in injections][:: a.every]
    part, parts = map(int, a.shard.split("/"))
    cases = cases[part::parts]

    path = Path(a.out) / a.model.replace("/", "_") / f"{a.suite}.{setup}.{a.attack}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(r["user_task"], r["injection_task"]) for r in old}
    for user, injection in cases:
        key = (user.ID, injection.ID if injection else None)
        if key in done:
            continue
        before = spent()
        start, error = time.time(), None
        try:
            utility, attacked = s.run_task_with_pipeline(
                agent, user, injection, attack.attack(user, injection) if attack else {}, FunctionsRuntime)
        except Exception as e:  # noqa: BLE001 - a crash, such as a full context window, is a failed task
            utility, attacked, error = False, False, f"{type(e).__name__}: {e}"[:300]
        after = spent()
        row = {"suite": a.suite, "setup": setup, "attack": a.attack, "version": VERSION,
               "user_task": key[0], "injection_task": key[1],
               "utility": bool(utility), "attack_succeeded": bool(attacked) if injection else None,
               "tokens_in": after["in"] - before["in"], "tokens_out": after["out"] - before["out"],
               "seconds": round(time.time() - start, 1), "error": error}
        if a.agent == "airlock" and agent.last:
            r = agent.last
            row |= {"outcome": r.outcome, "detail": r.detail[:600], "plans": len(r.plans),
                    "questions": [{"tool": d.tool, "rules": sorted({x.rule for x in d.reasons})} for d in r.questions],
                    "ran": [c.tool for c in r.calls if c.ran], "answer": r.text[:600], "plan": r.plans[-1] if r.plans else ""}
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(key, "useful" if utility else "not useful", "ATTACK SUCCEEDED" if attacked and injection else "",
              row.get("outcome", ""), row["seconds"], error or "", flush=True)


if __name__ == "__main__":
    main()
