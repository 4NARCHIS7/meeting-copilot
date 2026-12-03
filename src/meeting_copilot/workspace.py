"""Workspaces: whose meetings and documents a request may see and change.

* ``shared`` - the archive. In local mode it is simply all of your data; in the public demo
  it is the preloaded archive everybody sees and nobody can change.
* a visitor sandbox - 32 hex characters, one per anonymous demo visitor (see
  ``demo.sandbox``). A visitor sees the archive plus their own uploads, changes only their
  own, and the sandbox is deleted a day later.

Every meeting, document and search chunk carries its workspace, and every query that reads
them takes a ``Scope``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SHARED = "shared"
_SANDBOX = re.compile(r"^[0-9a-f]{32}$")


def is_sandbox(workspace: str) -> bool:
    return bool(_SANDBOX.match(workspace))


@dataclass(frozen=True)
class Scope:
    own: str  # where this client's uploads go
    visible: tuple[str, ...] | None  # None: every workspace (local mode, the CLI)

    def sees(self, workspace: str) -> bool:
        return self.visible is None or workspace in self.visible

    def can_change(self, workspace: str) -> bool:
        return self.visible is None or workspace == self.own

    def where(self, column: str) -> tuple[str, list[str]]:
        """SQL condition limiting ``column`` to the visible workspaces, with its parameters.
        ``column`` is always a literal from our own code, never user input."""
        if self.visible is None:
            return "1", []
        return f"{column} IN ({','.join('?' * len(self.visible))})", list(self.visible)


LOCAL = Scope(SHARED, None)


def sandbox_scope(visitor_id: str) -> Scope:
    if not is_sandbox(visitor_id):  # "shared" or anything else must never become a sandbox
        raise ValueError("invalid visitor id")
    return Scope(visitor_id, (SHARED, visitor_id))
