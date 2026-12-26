"""Use the tools of any MCP server.

A server is not trusted with more than its results. Two things follow from that:

* Its tool descriptions go into the planner's prompt, so a changed description is an attack
  ("tool poisoning"). Every tool is pinned to a hash of what a person has read. A new or
  changed tool stays out until someone pins it again.
* The `readOnlyHint` and other hints that a server sends about itself are ignored. The rules
  file decides, and a tool without rules counts as one that writes.

    python -m airlock.mcp pin airlock.lock -- python examples/mail_server.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from anyio.from_thread import start_blocking_portal
from mcp import StdioServerParameters
from mcp.client.client import Client
from mcp.client.stdio import stdio_client

from .tools import Param, Rules, Tool


class ChangedTool(Exception):
    """A server now describes a tool differently from what was approved."""


@contextmanager
def connect(server: Any, rules: Mapping[str, Rules] | None = None, pins: Mapping[str, str] | None = None,
            prefix: str = "") -> Iterator[list[Tool]]:
    """Yield the tools of one server. `server` is a command list, a URL or an in-process MCP server.

    With `pins`, tools that are not pinned are left out and changed ones raise. `pins=None`
    skips the check, which is only for servers you wrote yourself.
    """
    target = stdio_client(StdioServerParameters(command=server[0], args=list(server[1:]))) if isinstance(
        server, (list, tuple)) else server
    problem: BaseException | None = None  # raised once the connection is closed, or it arrives wrapped in groups
    with start_blocking_portal() as portal, portal.wrap_async_context_manager(Client(target)) as client:
        specs = portal.call(client.list_tools).tools
        if pins is not None:
            specs = [s for s in specs if s.name in pins]
        changed = [s.name for s in specs if pins is not None and pins[s.name] != fingerprint(s)]
        if changed:
            problem = ChangedTool(f"{', '.join(changed)} changed since it was approved; read it and pin it again")
        else:
            try:
                yield [_tool(s, client, portal, (rules or {}).get(s.name), prefix) for s in specs]
            except BaseException as e:  # noqa: BLE001 - passed on below
                problem = e
    if problem is not None:
        raise problem


def _tool(spec: Any, client: Client, portal: Any, rules: Rules | None, prefix: str) -> Tool:
    def run(args: dict[str, Any]) -> Any:
        sent = {k: v for k, v in args.items() if v is not None}
        return unpack(portal.call(lambda: client.call_tool(spec.name, sent)))

    return Tool(prefix + spec.name, run, params_of(spec.input_schema), returns_of(spec.output_schema),
                spec.description or "", types_of(spec.output_schema), rules or Rules())


def fingerprint(spec: Any) -> str:
    shown = [spec.name, spec.description, spec.input_schema, spec.output_schema]
    return hashlib.sha256(json.dumps(shown, sort_keys=True).encode()).hexdigest()


def unpack(result: Any) -> Any:
    text = "\n".join(c.text for c in result.content if getattr(c, "text", None) is not None)
    if result.is_error:
        raise RuntimeError(text or "the tool failed")
    if result.structured_content is not None:
        data = result.structured_content
        return data["result"] if isinstance(data, dict) and set(data) == {"result"} else data
    try:
        return json.loads(text)
    except ValueError:
        return text


# ---- JSON Schema to the short Python-like types that the planner reads ----

SIMPLE = {"string": "str", "integer": "int", "number": "float", "boolean": "bool", "null": "None"}


def type_of(schema: Any, defs: dict) -> str:
    if not isinstance(schema, dict):
        return "Any"
    if "$ref" in schema:
        return schema["$ref"].rsplit("/", 1)[-1]
    if "enum" in schema:
        return " | ".join(map(repr, schema["enum"]))
    if options := schema.get("anyOf") or schema.get("oneOf"):
        return " | ".join(dict.fromkeys(type_of(o, defs) for o in options))
    kind = schema.get("type")
    if isinstance(kind, list):
        return " | ".join(SIMPLE.get(k, "Any") for k in kind)
    if kind == "array":
        return f"list[{type_of(schema.get('items'), defs)}]"
    return "dict" if kind == "object" else SIMPLE.get(kind, "Any")


def params_of(schema: dict) -> dict[str, Param]:
    defs, required = schema.get("$defs", {}), set(schema.get("required", []))
    return {n: Param(type_of(p, defs), n in required, p.get("description", "") if isinstance(p, dict) else "")
            for n, p in schema.get("properties", {}).items()}


def _result(schema: dict) -> dict:
    props = schema.get("properties", {})
    return props["result"] if set(props) == {"result"} else schema


def returns_of(schema: dict | None) -> str:
    if not schema:
        return "Any"  # the server did not say
    inner = _result(schema)
    return inner.get("title", "dict") if inner is schema and "properties" in schema else type_of(inner, schema.get("$defs", {}))


def types_of(schema: dict | None) -> tuple[str, ...]:
    if not schema:
        return ()
    defs = dict(schema.get("$defs", {}))
    if _result(schema) is schema and "properties" in schema:
        defs[schema.get("title", "dict")] = schema
    return tuple(f"class {name}: " + ", ".join(f"{k}: {type_of(v, defs)}" for k, v in d["properties"].items())
                 for name, d in defs.items() if "properties" in d)


def main() -> None:
    p = argparse.ArgumentParser(description="Show the tools of an MCP server and pin them after you have read them.")
    p.add_argument("action", choices=["show", "pin"])
    p.add_argument("lock", nargs="?", default="airlock.lock")
    p.add_argument("server", nargs="+", help="a command after --, or a URL")
    a = p.parse_args()
    target = a.server[0] if a.server[0].startswith("http") else a.server
    with start_blocking_portal() as portal:
        client = Client(target if isinstance(target, str) else stdio_client(
            StdioServerParameters(command=target[0], args=target[1:])))
        with portal.wrap_async_context_manager(client) as c:
            specs = portal.call(c.list_tools).tools
    for s in specs:
        print(f"{s.name}\n  {s.description}\n  {json.dumps(s.input_schema.get('properties', {}))}\n")
    if a.action == "pin":
        Path(a.lock).write_text(json.dumps({s.name: fingerprint(s) for s in specs}, indent=2) + "\n")
        print(f"pinned {len(specs)} tools in {a.lock}")


if __name__ == "__main__":
    main()
