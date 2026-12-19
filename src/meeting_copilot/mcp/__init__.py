"""Read-only local MCP server package (thin proxy + SQLite FTS5 fallback)."""

from meeting_copilot.mcp.server import MCPServer, build_base_url, serve_stdio

__all__ = ["MCPServer", "build_base_url", "serve_stdio"]
