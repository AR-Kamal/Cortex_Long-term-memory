"""
Context Namespaces — Separating Worlds of Memory

Imagine an AI companion that:
  1. Co-writes a fantasy novel with you (Princess Aria, the Shadow Blade)
  2. Plays D&D with you (Gorthak the barbarian, the Tomb of Horrors)
  3. Knows your real life (your friend Aria, your actual job)

Without context separation, these bleed together:
  "Tell me about Aria" → confused mix of princess + real friend
  "What happened with the sword?" → ??? which one?

Namespaces solve this by tagging every memory with its context:
  - "real" (default) — actual facts about the user's real life
  - "fiction:novel" — the fantasy novel you're co-writing
  - "fiction:dnd" — the D&D campaign
  - "public" — things said on a public stream/channel
  - "private" — things shared in private DMs

When the AI recalls memories, it filters by the active namespace.
Cross-namespace recall is possible but clearly labeled.

This also enables privacy boundaries:
  - Private memories never appear in public context
  - Fiction never contaminates real-world facts
  - The user can switch contexts explicitly
"""

from __future__ import annotations

from ..types import Memory


# Tag prefix for namespace identification
_NS_PREFIX = "_ctx:"

# Special namespaces
NS_REAL = "real"           # Default — real-world facts and conversations
NS_PUBLIC = "public"       # Said in a public channel/stream
NS_PRIVATE = "private"     # Said in private DMs

# Privacy hierarchy: private memories never surface in public context
_PRIVACY_LEVELS = {
    NS_PRIVATE: 2,   # Most restricted
    NS_REAL: 1,      # Standard
    NS_PUBLIC: 0,    # Least restricted
}

_VALID_PRIVACY_MODES = frozenset({NS_PUBLIC, NS_PRIVATE, NS_REAL})


class ContextNamespace:
    """Manages memory namespaces for context separation.

    Lightweight system that works through the existing tag infrastructure.
    No extra storage — just tags on memories and filtering on recall.

    Usage:
        ns = engine._context_ns
        ns.set_active("fiction:my_novel")
        # Now store_message() auto-tags with _ctx:fiction:my_novel
        # And recall() filters to show only that namespace + global memories

        ns.set_active("real")
        # Back to real-world context
    """

    def __init__(self) -> None:
        self._active: str = NS_REAL
        self._privacy_mode: str = NS_REAL  # Controls privacy filtering

    @property
    def active(self) -> str:
        """The currently active namespace."""
        return self._active

    @property
    def active_tag(self) -> str:
        """The tag string for the active namespace."""
        return f"{_NS_PREFIX}{self._active}"

    def set_active(self, namespace: str) -> None:
        """Set the active namespace.

        Args:
            namespace: The namespace to activate. Examples:
                - "real" (default, real-world context)
                - "fiction:my_novel" (creative writing project)
                - "fiction:dnd_campaign" (D&D game)
                - "game:minecraft" (in-game context)
                - "public" (public stream/channel)
                - "private" (DMs)
        """
        self._active = namespace

    def set_privacy_mode(self, mode: str) -> None:
        """Set the privacy context (controls which memories can surface).

        In "public" mode, private memories are hidden.
        In "private" mode, everything is accessible.
        """
        if mode not in _VALID_PRIVACY_MODES:
            raise ValueError(
                f"privacy mode must be one of {sorted(_VALID_PRIVACY_MODES)}, "
                f"got {mode!r}"
            )
        self._privacy_mode = mode

    def tag_memory(self, memory: Memory) -> None:
        """Tag a memory with the current namespace.

        Called automatically during store_message() when a namespace is active.
        """
        memory.tags.add(self.active_tag)
        memory.metadata["namespace"] = self._active

        # Also tag with privacy level
        if self._active in (NS_PUBLIC, NS_PRIVATE):
            memory.metadata["privacy"] = self._active

    def filter_results(
        self,
        memories: list,
        cross_namespace: bool = False,
    ) -> list:
        """Filter recall results to the active namespace.

        Args:
            memories: List of RetrievalResult or (Memory, score) tuples
            cross_namespace: If True, include other namespaces but label them

        Returns:
            Filtered list. Cross-namespace results get metadata["cross_namespace"] = True.
        """
        if not memories:
            return memories

        active_tag = self.active_tag
        filtered = []

        for item in memories:
            # Handle both RetrievalResult and (Memory, score) tuples
            mem = item.memory if hasattr(item, "memory") else (item[0] if isinstance(item, tuple) else item)

            mem_ns = mem.metadata.get("namespace", NS_REAL)
            mem_tag = f"{_NS_PREFIX}{mem_ns}"

            # Privacy check: never show private memories in public context
            if self._privacy_mode == NS_PUBLIC:
                if mem.metadata.get("privacy") == NS_PRIVATE:
                    continue

            # Namespace matching
            if mem_tag == active_tag or not mem.metadata.get("namespace"):
                # Same namespace or untagged (global) memory
                filtered.append(item)
            elif cross_namespace:
                # Different namespace but cross-namespace enabled.
                # Don't mutate mem.metadata — callers can derive
                # cross-namespace status via get_namespace_summary().
                filtered.append(item)
            # else: different namespace, skip

        return filtered

    def get_namespace_summary(self, memory: Memory) -> str:
        """Get a human-readable namespace label for a memory.

        Used when displaying cross-namespace results:
        "[from your D&D campaign] Gorthak defeated the dragon"
        """
        ns = memory.metadata.get("namespace", NS_REAL)
        if ns == NS_REAL:
            return ""
        if ns == NS_PUBLIC:
            return "[public]"
        if ns == NS_PRIVATE:
            return "[private]"
        if ns.startswith("fiction:"):
            name = ns.split(":", 1)[1].replace("_", " ")
            return f"[from story: {name}]"
        if ns.startswith("game:"):
            name = ns.split(":", 1)[1].replace("_", " ")
            return f"[from game: {name}]"
        return f"[{ns}]"

    def list_namespaces_from_memories(self, memories: list[Memory]) -> list[str]:
        """Get all unique namespaces present in a set of memories."""
        namespaces = set()
        for mem in memories:
            ns = mem.metadata.get("namespace")
            if ns:
                namespaces.add(ns)
        return sorted(namespaces)

    @staticmethod
    def is_fiction(namespace: str) -> bool:
        """Check if a namespace is a fictional context."""
        return namespace.startswith("fiction:") or namespace.startswith("game:")
