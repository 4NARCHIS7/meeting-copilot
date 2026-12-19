"""``mc mcp``: read-only local MCP server over stdio."""

from __future__ import annotations

import argparse
import sys

from meeting_copilot.config import Mode, Settings


def cmd_mcp(settings: Settings, _args: argparse.Namespace) -> int:
    if settings.mode is Mode.DEMO:
        print("MCP server is disabled in demo mode (MC_MODE=demo).", file=sys.stderr)
        return 2
    from meeting_copilot.mcp.server import serve_stdio

    return serve_stdio(settings)


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("mcp", help="run the local read-only MCP server over stdio")
    p.set_defaults(func=cmd_mcp)
