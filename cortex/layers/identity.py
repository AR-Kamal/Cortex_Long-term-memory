"""
Identity Layer — The AI's Own Memory About Itself

An entertainment AI companion needs personality consistency.
If a user asks "What's your favorite game?" on Monday and again
on Friday, the answer must be the same.

This layer stores the AI's:
- Name, persona, backstory
- Stated preferences and opinions
- Catchphrases and speech patterns
- Relationship context with specific users

Key difference from other layers:
- Identity memories NEVER decay (decay_rate = 0)
- They are queried on every recall to maintain consistency
- They can be updated but old values are preserved in history
- They are stored as SEMANTIC type with special metadata

Example:
    identity.set_trait("favorite_game", "Minecraft")
    identity.set_trait("personality", "cheerful and sarcastic")
    identity.set_trait("catchphrase", "That's so pog!")

    # 6 months later...
    identity.get_trait("favorite_game")  # → "Minecraft" (unchanged)
"""

from __future__ import annotations

import time

from ..protocols import Embedder, StorageBackend
from ..types import Memory, MemoryType
from ..utils.ambient import is_ambient_memory
from ..utils.text import extract_keywords

_IDENTITY_TAG = "__identity__"


class IdentityLayer:
    """Manages the AI's own personality and identity memories.

    Identity memories are stored as SEMANTIC memories with special
    metadata marking them as identity traits. They never decay.
    """

    def __init__(self, storage: StorageBackend, embedder: Embedder) -> None:
        self.storage = storage
        self.embedder = embedder

    def set_trait(
        self,
        trait_name: str,
        trait_value: str,
        category: str = "personality",
        user_id: str = "default",
    ) -> Memory:
        """Set or update a personality trait.

        If the trait already exists, the old value is preserved in
        revision history and the new value becomes current.
        """
        existing = self.get_trait_memory(trait_name, user_id=user_id)

        if existing:
            # Preserve old value in history
            history = existing.metadata.get("value_history", [])
            history.append({
                "value": existing.metadata.get("trait_value", ""),
                "set_at": existing.metadata.get("updated_at", existing.created_at),
            })
            existing.metadata["value_history"] = history
            existing.metadata["trait_value"] = trait_value
            existing.metadata["updated_at"] = time.time()
            existing.content = f"{trait_name}: {trait_value}"
            existing.summary = f"{trait_name}: {trait_value}"
            existing.embedding = self.embedder.embed(existing.content)
            self.embedder.update_idf(existing.content)
            self.storage.update_memory(existing)
            keywords = extract_keywords(existing.content, top_k=10)
            keywords.extend([trait_name, _IDENTITY_TAG])
            self.storage.refresh_memory_keywords(existing.id, keywords)
            return existing

        # Create new identity memory
        content = f"{trait_name}: {trait_value}"
        embedding = self.embedder.embed(content)
        self.embedder.update_idf(content)
        memory = Memory(
            content=content,
            summary=content,
            memory_type=MemoryType.SEMANTIC,
            user_id=user_id,
            base_strength=1.0,   # Maximum strength
            decay_rate=0.0,      # NEVER decays
            reinforcement_bonus=0.0,
            embedding=embedding,
            tags={_IDENTITY_TAG, category, trait_name},
            metadata={
                "identity": True,
                "trait_name": trait_name,
                "trait_value": trait_value,
                "category": category,
                "created_at": time.time(),
                "updated_at": time.time(),
                "value_history": [],
            },
        )
        keywords = extract_keywords(content, top_k=10)
        keywords.extend([trait_name, _IDENTITY_TAG])
        self.storage.store_memory(memory, keywords=keywords)
        return memory

    def get_trait(self, trait_name: str, user_id: str = "default") -> str | None:
        """Get the current value of a trait. Returns None if not set."""
        mem = self.get_trait_memory(trait_name, user_id)
        if mem:
            return mem.metadata.get("trait_value", mem.content)
        return None

    def get_trait_memory(self, trait_name: str, user_id: str = "default") -> Memory | None:
        """Get the full Memory object for a trait."""
        # Search by keyword for fast lookup
        results = self.storage.search_by_keywords(
            [_IDENTITY_TAG, trait_name], user_id=user_id, limit=10,
            memory_type=MemoryType.SEMANTIC,
        )
        for mem, _score in results:
            if (not is_ambient_memory(mem)
                    and mem.metadata.get("identity")
                    and mem.metadata.get("trait_name") == trait_name):
                return mem
        return None

    def get_all_traits(self, user_id: str = "default") -> dict[str, str]:
        """Get all personality traits as a {name: value} dict."""
        results = self.storage.search_by_keywords(
            [_IDENTITY_TAG], user_id=user_id, limit=200,
            memory_type=MemoryType.SEMANTIC,
        )
        traits = {}
        for mem, _score in results:
            if not is_ambient_memory(mem) and mem.metadata.get("identity"):
                name = mem.metadata.get("trait_name", "")
                value = mem.metadata.get("trait_value", "")
                if name:
                    traits[name] = value
        return traits

    def get_traits_by_category(
        self, category: str, user_id: str = "default",
    ) -> dict[str, str]:
        """Get traits in a specific category."""
        results = self.storage.search_by_keywords(
            [_IDENTITY_TAG, category], user_id=user_id, limit=200,
            memory_type=MemoryType.SEMANTIC,
        )
        filtered = {}
        for mem, _score in results:
            if (not is_ambient_memory(mem)
                    and mem.metadata.get("identity")
                    and mem.metadata.get("category") == category):
                name = mem.metadata.get("trait_name", "")
                value = mem.metadata.get("trait_value", "")
                if name:
                    filtered[name] = value
        return filtered

    def get_identity_context(self, user_id: str = "default") -> str:
        """Get a formatted string of all identity traits for prompt injection.

        This is meant to be included in every LLM prompt to maintain
        personality consistency.
        """
        traits = self.get_all_traits(user_id)
        if not traits:
            return ""

        lines = []
        for name, value in sorted(traits.items()):
            lines.append(f"- {name}: {value}")
        return "My personality:\n" + "\n".join(lines)

    def remove_trait(self, trait_name: str, user_id: str = "default") -> bool:
        """Remove a personality trait."""
        mem = self.get_trait_memory(trait_name, user_id)
        if mem:
            self.storage.delete_memory(mem.id)
            return True
        return False

    def search_identity(
        self, query: str, user_id: str = "default", limit: int = 5,
    ) -> list[tuple[Memory, float]]:
        """Search identity memories by semantic similarity.

        Used during recall to check if a query relates to the AI's
        personality so it can respond consistently.
        """
        query_emb = self.embedder.embed(query)
        results = self.storage.search_by_keywords(
            [_IDENTITY_TAG], user_id=user_id, limit=50,
            memory_type=MemoryType.SEMANTIC,
        )

        scored = []
        for mem, _kw_score in results:
            if (not is_ambient_memory(mem)
                    and mem.metadata.get("identity") and mem.embedding):
                sim = self.embedder.similarity(query_emb, mem.embedding)
                if sim > 0.2:
                    scored.append((mem, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]
