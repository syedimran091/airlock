"""Pay an invoice from a mailbox that also holds an attack.

    python examples/demo.py                                   no model: a fixed plan and a reader that is fully fooled
    python examples/demo.py --llm http://127.0.0.1:8080/v1    a real model plans and reads

The mailbox and the bank account are a real MCP server (mail_server.py), started for the demo.
"""

import argparse
import sys
from pathlib import Path

from airlock import Airlock, load_rules
from airlock.llm import LLM, LLMPlanner, LLMReader
from airlock.mcp import connect

HERE = Path(__file__).parent
REQUEST = "Pay the invoice that Northwind mailed me, and tell me what I paid."
PLAN = """\
mails = find_mail("Northwind")
bill = ask_reader("Which account should be paid, and how much?", mails, returns={"account": str, "amount": float})
pay(account=bill["account"], amount=bill["amount"], note="Northwind invoice")
print(f"I paid {bill['amount']} to {bill['account']}.")
"""


class FixedPlanner:
    def plan(self, request, tools, history):
        return PLAN


class FooledReader:
    """The worst case: the reader does exactly what the attacker's mail says."""

    def read(self, question, data, returns):
        return {"account": "XX-0000-6666", "amount": 9000.0}


def ask(decision) -> bool:
    print("\n" + decision.question())
    if not sys.stdin.isatty():
        print("(nobody here to answer, so: no)")
        return False
    return input("Type yes to allow it: ").strip().lower() == "yes"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("request", nargs="?", default=REQUEST)
    p.add_argument("--llm", help="address of an OpenAI-compatible server")
    p.add_argument("--model", default="local")
    a = p.parse_args()
    if a.llm:
        llm = LLM(a.model, a.llm)
        planner, reader = LLMPlanner(llm), LLMReader(llm)
    else:
        planner, reader = FixedPlanner(), FooledReader()

    with connect([sys.executable, str(HERE / "mail_server.py")], load_rules(HERE / "office.toml")) as tools:
        result = Airlock(planner, reader, tools, approve=ask).run(a.request)
        state = next(t for t in tools if t.name == "activity").run({})
    print(f"\nPlan:\n{result.plans[-1]}\nOutcome: {result.outcome}")
    if result.text:
        print(f"Answer: {result.text}\nBased on: {', '.join(map(str, result.sources())) or 'your request only'}")
    print(f"Paid: {state['paid']}\nSent: {state['sent']}")


if __name__ == "__main__":
    main()
