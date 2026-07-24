"""Shared ambient-provenance checks for memory output boundaries."""

from __future__ import annotations

from ..types import Memory

_AMBIENT_MARKER = "[ambient]"
_AMBIENT_TAG = "__ambient__"


def text_contains_ambient_marker(text: str | None) -> bool:
    """Return whether text contains an ambient marker at any position."""
    return bool(text and _AMBIENT_MARKER in text.casefold())


def is_ambient_memory(memory: Memory) -> bool:
    """Conservatively quarantine structurally or textually ambient memory."""
    return (
        bool(memory.metadata.get("ambient"))
        or bool(memory.metadata.get("quarantined"))
        or _AMBIENT_TAG in memory.tags
        or text_contains_ambient_marker(memory.content)
        or text_contains_ambient_marker(memory.summary)
    )
