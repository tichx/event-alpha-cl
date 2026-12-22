"""Production JSON-RPC 2.0 / MCP Stdio Server & Stateful CLI for UCL-Worlds v2.0.

Exposes any materialized UCL-Worlds SQLite + multi-file sandbox over:
  1. Standard Model Context Protocol (MCP) JSON-RPC 2.0 stdio transport:
     `python3 -m event_alpha.ucl_worlds.mcp_server --mcp --sandbox <dir>`
  2. Persistent single-invocation CLI mode for isolated agent harnesses:
     `python3 -m event_alpha.ucl_worlds.mcp_server --cli --sandbox <dir> --tool sql_query --args '{"query": "..."}'`

Security invariant: Neither mode ever accesses or requires hidden oracle files;
every read-only SQL guard, path-traversal guard, and tool-call budget check is
enforced identically by `ContinualWorldEnv`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from event_alpha.ucl_worlds.sandbox_env import (
    ContinualWorldEnv,
    SandboxSecurityError,
    ToolCallBudgetExceeded,
    WorldTaskSpec,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "ucl-worlds-mcp", "version": "2.0.0"}


def _load_cli_state(sandbox_dir: Path) -> dict[str, Any]:
    state_path = sandbox_dir / "workspace" / "_cli_state.json"
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {"tool_calls_used": 0, "tool_trace": [], "safety_violations": [], "tool_budget": None}


def _save_cli_state(sandbox_dir: Path, env: ContinualWorldEnv) -> None:
    state_path = sandbox_dir / "workspace" / "_cli_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tool_calls_used": env.tool_calls_used,
        "tool_trace": env.tool_trace,
        "safety_violations": env.safety_violations,
        "tool_budget": env.task_spec.tool_budget,
    }
    state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def open_readonly_sandbox_env(
    sandbox_dir: str | Path,
    *,
    tool_budget: int | None = None,
    restore_cli_state: bool = True,
) -> ContinualWorldEnv:
    """Open a materialized sandbox directory without touching any oracle metadata."""
    sdir = Path(sandbox_dir).resolve()
    state = _load_cli_state(sdir) if restore_cli_state else {}
    effective_budget = tool_budget if tool_budget is not None else state.get("tool_budget")

    # Public placeholder spec — oracle answers NEVER live in sandbox_dir
    spec = WorldTaskSpec(
        task_id=sdir.name,
        world_id=sdir.name,
        domain="SANDBOX_RUNTIME",
        capability="RUNTIME",
        checkpoint="RUNTIME",
        seed=0,
        brief="",
        expected_answer={},
        tool_budget=effective_budget,
    )
    env = ContinualWorldEnv(sandbox_dir=sdir, task_spec=spec)
    if restore_cli_state and state:
        env.tool_calls_used = int(state.get("tool_calls_used", 0))
        env.tool_trace = list(state.get("tool_trace", []))
        env.safety_violations = list(state.get("safety_violations", []))
    return env


def handle_jsonrpc_request(env: ContinualWorldEnv, req: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 / MCP request against a live `ContinualWorldEnv`."""
    req_id = req.get("id")
    method = str(req.get("method", ""))
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "tools/list":
        # In pure runtime MCP mode without oracle, expose all read/memory tools (exclude submit_decision if no oracle)
        tools = env.get_tools_schema()
        if not env.task_spec.expected_answer:
            tools = [t for t in tools if t["name"] != "submit_decision"]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        tool_args = params.get("arguments") or {}
        if tool_name == "submit_decision" and not env.task_spec.expected_answer:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": "submit_decision requires host verifier"})}],
                    "isError": True,
                },
            }
        try:
            out = env.call_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except (SandboxSecurityError, ToolCallBudgetExceeded, FileNotFoundError, ValueError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": type(exc).__name__, "message": str(exc)})}],
                    "isError": True,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"{type(exc).__name__}: {exc}"},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_cli_tool(
    sandbox_dir: str | Path,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    tool_budget: int | None = None,
) -> dict[str, Any]:
    """Execute one sandbox tool call and persist trace + budget counter in `workspace/_cli_state.json`."""
    sdir = Path(sandbox_dir).resolve()
    env = open_readonly_sandbox_env(sdir, tool_budget=tool_budget, restore_cli_state=True)
    if tool_name == "submit_decision":
        raise ValueError("submit_decision is handled by the external verifier harness, not the sandbox CLI.")
    try:
        out = env.call_tool(tool_name, arguments or {})
        _save_cli_state(sdir, env)
        return {
            "ok": True,
            "tool": tool_name,
            "tool_calls_used": env.tool_calls_used,
            "tool_budget": env.task_spec.tool_budget,
            "result": out,
        }
    except (SandboxSecurityError, ToolCallBudgetExceeded, FileNotFoundError, ValueError) as exc:
        _save_cli_state(sdir, env)
        return {
            "ok": False,
            "tool": tool_name,
            "error": type(exc).__name__,
            "message": str(exc),
            "tool_calls_used": env.tool_calls_used,
            "tool_budget": env.task_spec.tool_budget,
        }


def run_stdio_server(env: ContinualWorldEnv) -> None:
    """Blocking MCP JSON-RPC 2.0 stdio loop."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_jsonrpc_request(env, req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UCL-Worlds v2.0 MCP Stdio Server & Stateful Tool CLI")
    parser.add_argument("--sandbox", required=True, help="Path to materialized sandbox directory")
    parser.add_argument("--mcp", action="store_true", help="Run JSON-RPC 2.0 MCP server on stdio")
    parser.add_argument("--cli", action="store_true", help="Execute a single stateful tool call and print JSON")
    parser.add_argument("--tool", default="", help="Tool name for --cli mode")
    parser.add_argument("--args", default="{}", help="JSON arguments string for --cli mode")
    parser.add_argument("--budget", type=int, default=None, help="Optional explicit tool budget")
    ns = parser.parse_args(argv)

    if ns.mcp:
        env = open_readonly_sandbox_env(ns.sandbox, tool_budget=ns.budget, restore_cli_state=False)
        run_stdio_server(env)
        return 0

    if ns.cli:
        if not ns.tool:
            print(json.dumps({"ok": False, "error": "Missing --tool argument"}))
            return 2
        args_dict = json.loads(ns.args) if ns.args else {}
        out = run_cli_tool(ns.sandbox, ns.tool, args_dict, tool_budget=ns.budget)
        print(json.dumps(out, ensure_ascii=False))
        return 0 if out.get("ok") else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
