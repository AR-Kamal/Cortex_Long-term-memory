"""
Relationship Tracking — The Social Web

An entertainment AI companion hears about people constantly:
  "My friend Sarah loves horror movies"
  "Tell Bob I said hi"
  "My sister just graduated"
  "I was talking to Jake about this"

This layer extracts and tracks the people users mention, their
relationships, and facts about those people. It builds a social
graph around each user.

This enables:
- "Who's Sarah?" → "Your friend who loves horror movies"
- "What do you know about my family?" → sister, mom, dad facts
- Cross-referencing: "Sarah mentioned something about..." → finds it

Storage: Relationships are stored as SEMANTIC memories with special
metadata, using the existing keyword and embedding infrastructure.
"""

from __future__ import annotations

import re
import time

from ..protocols import Embedder, StorageBackend
from ..types import Memory, MemoryType
from ..utils.ambient import is_ambient_memory
from ..utils.text import extract_keywords

# Invariant: all internal keyword lookups pass memory_type=MemoryType.SEMANTIC

_PARTNER_RELATIONS = frozenset({
    "wife", "husband", "partner", "girlfriend", "boyfriend",
    "fiance", "fiancee", "fiancé", "fiancée",
})
_FAMILY_RELATIONS = frozenset({
    "mom", "mother", "dad", "father", "sister", "brother",
    "son", "daughter", "grandma", "grandmother", "grandpa",
    "grandfather", "aunt", "uncle", "cousin", "niece", "nephew",
})
_PET_RELATIONS = frozenset({
    "dog", "cat", "pet", "bird", "fish", "hamster", "rabbit",
})
_PROFESSIONAL_RELATIONS = frozenset({
    "boss", "coworker", "colleague", "manager",
    "teacher", "professor", "mentor",
})


_RELATIONSHIP_TAG = "__relationship__"

# Words that should never be captured as person/pet names
_NON_NAMES = frozenset({
    "is", "was", "are", "were", "named", "called", "the", "a", "an",
    "in", "at", "on", "to", "and", "or", "but", "not", "very",
    "really", "also", "just", "has", "had", "have", "been", "being",
})

# Patterns to extract "my X named Y" or "my friend Sarah"
# Each name capture requires 2+ letters and is validated against _NON_NAMES.
_RELATIONSHIP_PATTERNS = [
    # "my [relation] [Name]" (direct), "my [relation] named [Name]", "my [relation], [Name]"
    # Partner
    (re.compile(
        r"\bmy\s+(wife|husband|partner|girlfriend|boyfriend|fianc[eé]+)"
        r"(?:(?:\s+is)?\s+(?:named|called)|,)?\s+([A-Z][a-z]{2,})", re.I),
     "partner"),
    # Family
    (re.compile(
        r"\bmy\s+(mom|mother|dad|father|sister|brother|son|daughter|"
        r"grandma|grandmother|grandpa|grandfather|aunt|uncle|cousin|niece|nephew)"
        r"(?:(?:\s+is)?\s+(?:named|called)|,)?\s+([A-Z][a-z]{2,})", re.I),
     "family"),
    # Friends
    (re.compile(
        r"\bmy\s+(?:best\s+)?(friend|buddy|pal|mate)"
        r"(?:(?:\s+is)?\s+(?:named|called)|,)?\s+([A-Z][a-z]{2,})", re.I),
     "friend"),
    # Professional
    (re.compile(
        r"\bmy\s+(boss|coworker|colleague|manager|teacher|professor|mentor)"
        r"(?:(?:\s+is)?\s+(?:named|called)|,)?\s+([A-Z][a-z]{2,})", re.I),
     "professional"),
    # Pets
    (re.compile(
        r"\bmy\s+(dog|cat|pet|bird|fish|hamster|rabbit)"
        r"(?:'s name is|(?:\s+is)?\s+(?:named|called)|,)?\s+([A-Z][a-z]{2,})", re.I),
     "pet"),
    # "[Name] is my [relation]"
    (re.compile(
        r"\b([A-Z][a-z]{2,})\s+is\s+my\s+(wife|husband|partner|girlfriend|boyfriend|"
        r"friend|sister|brother|mom|dad|mother|father|son|daughter|boss|coworker|"
        r"dog|cat|pet)\b", re.I),
     None),  # category derived from match
    # "[Name], who is/who's my [relation]"
    (re.compile(
        r"\b([A-Z][a-z]{2,}),?\s+who(?:'s|\s+is)\s+my\s+(wife|husband|partner|"
        r"girlfriend|boyfriend|friend|sister|brother|mom|dad|mother|father|"
        r"son|daughter|boss|coworker|dog|cat|pet)\b", re.I),
     None),
    # "a [relation] of mine, [Name]" / "a [relation] of mine named [Name]"
    (re.compile(
        r"\ba\s+(friend|colleague|coworker|buddy|pal)\s+of\s+mine"
        r"(?:,\s*|\s+(?:named|called)\s+)([A-Z][a-z]{2,})", re.I),
     "friend"),
]


class RelationshipTracker:
    """Extracts and tracks people mentioned by users.

    Relationships are stored as SEMANTIC memories with metadata:
    - person_name: The name of the person
    - relationship: How they relate to the user (friend, sister, etc.)
    - category: family, friend, professional, pet
    - facts: List of things known about this person
    """

    def __init__(
        self,
        storage: StorageBackend,
        embedder: Embedder,
        ner=None,
    ) -> None:
        self.storage = storage
        self.embedder = embedder
        self._ner = ner

    def extract_and_store(
        self, content: str, user_id: str = "default",
    ) -> list[Memory]:
        """Scan a message for relationship mentions and store them.

        Called automatically during message ingestion. Uses regex
        patterns as the primary extractor. When NER is available,
        supplements with spaCy PERSON entities to catch mentions
        the regexes miss.

        Returns list of new/updated relationship memories.
        """
        stored = []
        stored_names: set[str] = set()

        # Regex-based extraction (always runs)
        for pattern, default_category in _RELATIONSHIP_PATTERNS:
            for match in pattern.finditer(content):
                groups = match.groups()
                if len(groups) == 2:
                    relation, name = groups
                else:
                    continue

                # For "Name is my relation" pattern, swap order
                category = default_category
                if category is None:
                    name, relation = groups
                    category = self._categorize_relation(relation)

                name = name.strip()
                relation = relation.strip().lower()

                # Validate: skip if "name" is actually a common word
                if name.lower() in _NON_NAMES or len(name) < 3:
                    continue

                category = category or self._categorize_relation(relation)

                mem = self._store_relationship(
                    person_name=name,
                    relationship=relation,
                    category=category,
                    context=content,
                    user_id=user_id,
                )
                if mem:
                    stored.append(mem)
                    stored_names.add(name.lower())

        # NER-based extraction (supplements regex when available)
        if self._ner is not None:
            candidates = self._ner.extract_relationship_candidates(content)
            for cand in candidates:
                name = cand["name"]
                if name.lower() in stored_names or name.lower() in _NON_NAMES:
                    continue
                if len(name) < 3:
                    continue
                mem = self._store_relationship(
                    person_name=name,
                    relationship=cand["relationship"],
                    category=cand["category"],
                    context=content,
                    user_id=user_id,
                )
                if mem:
                    stored.append(mem)
                    stored_names.add(name.lower())

        return stored

    def get_person(
        self, person_name: str, user_id: str = "default",
    ) -> dict | None:
        """Get everything known about a person.

        Returns {name, relationship, category, facts, first_mentioned}.
        """
        results = self.storage.search_by_keywords(
            [_RELATIONSHIP_TAG, person_name.lower()],
            user_id=user_id, limit=10,
            memory_type=MemoryType.SEMANTIC,
        )
        for mem, _score in results:
            if is_ambient_memory(mem):
                continue
            if (mem.metadata.get("relationship_entry")
                    and mem.metadata.get("person_name", "").lower() == person_name.lower()):
                return {
                    "name": mem.metadata["person_name"],
                    "relationship": mem.metadata.get("relationship", ""),
                    "category": mem.metadata.get("rel_category", ""),
                    "facts": mem.metadata.get("person_facts", []),
                    "first_mentioned": mem.created_at,
                    "last_mentioned": mem.metadata.get("last_mentioned", mem.created_at),
                    "mention_count": mem.metadata.get("mention_count", 1),
                    "memory_id": mem.id,
                }
        return None

    def get_all_people(self, user_id: str = "default") -> list[dict]:
        """Get all known people for a user."""
        results = self.storage.search_by_keywords(
            [_RELATIONSHIP_TAG], user_id=user_id, limit=200,
            memory_type=MemoryType.SEMANTIC,
        )
        people = []
        for mem, _score in results:
            if is_ambient_memory(mem):
                continue
            if mem.metadata.get("relationship_entry"):
                people.append({
                    "name": mem.metadata.get("person_name", ""),
                    "relationship": mem.metadata.get("relationship", ""),
                    "category": mem.metadata.get("rel_category", ""),
                    "facts": mem.metadata.get("person_facts", []),
                    "last_mentioned": mem.metadata.get("last_mentioned", mem.created_at),
                    "mention_count": mem.metadata.get("mention_count", 1),
                })
        return people

    def get_people_by_category(
        self, category: str, user_id: str = "default",
    ) -> list[dict]:
        """Get people in a relationship category (family, friend, etc.)."""
        all_people = self.get_all_people(user_id)
        return [p for p in all_people if p["category"] == category]

    def get_stale_relationships(
        self, days: float = 90, user_id: str = "default",
    ) -> list[dict]:
        """Get people the user hasn't mentioned in a while.

        Useful for the AI to notice: "You haven't mentioned Sarah
        in a few months — how's she doing?"

        Returns list of person dicts sorted by staleness (most stale first).
        """
        cutoff = time.time() - (days * 86400)
        all_people = self.get_all_people(user_id)
        stale = []
        for person in all_people:
            last = person.get("last_mentioned", 0)
            if last < cutoff:
                days_ago = (time.time() - last) / 86400
                person["days_since_mentioned"] = round(days_ago, 1)
                stale.append(person)
        stale.sort(key=lambda p: p.get("last_mentioned", 0))
        return stale

    def add_fact_about_person(
        self, person_name: str, fact: str, user_id: str = "default",
    ) -> bool:
        """Add a fact about a known person.

        "Sarah loves horror movies" → adds to Sarah's facts list.
        """
        results = self.storage.search_by_keywords(
            [_RELATIONSHIP_TAG, person_name.lower()],
            user_id=user_id, limit=10,
            memory_type=MemoryType.SEMANTIC,
        )
        for mem, _score in results:
            if is_ambient_memory(mem):
                continue
            if (mem.metadata.get("relationship_entry")
                    and mem.metadata.get("person_name", "").lower() == person_name.lower()):
                facts = mem.metadata.get("person_facts", [])
                if fact not in facts:
                    facts.append(fact)
                    mem.metadata["person_facts"] = facts
                    mem.content = self._build_content(mem.metadata)
                    mem.embedding = self.embedder.embed(mem.content)
                    self.embedder.update_idf(mem.content)
                    self.storage.update_memory(mem)
                    self._refresh_relationship_keywords(mem)
                return True
        return False

    def search_people(
        self, query: str, user_id: str = "default", limit: int = 5,
    ) -> list[tuple[dict, float]]:
        """Search relationship memories by semantic similarity."""
        query_emb = self.embedder.embed(query)
        results = self.storage.search_by_keywords(
            [_RELATIONSHIP_TAG], user_id=user_id, limit=50,
            memory_type=MemoryType.SEMANTIC,
        )
        scored = []
        for mem, _kw_score in results:
            if is_ambient_memory(mem):
                continue
            if mem.metadata.get("relationship_entry") and mem.embedding:
                sim = self.embedder.similarity(query_emb, mem.embedding)
                if sim > 0.2:
                    person = {
                        "name": mem.metadata.get("person_name", ""),
                        "relationship": mem.metadata.get("relationship", ""),
                        "category": mem.metadata.get("rel_category", ""),
                        "facts": mem.metadata.get("person_facts", []),
                    }
                    scored.append((person, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    # === Internal ===

    def _store_relationship(
        self,
        person_name: str,
        relationship: str,
        category: str,
        context: str,
        user_id: str,
    ) -> Memory | None:
        """Store or update a relationship entry."""
        # Check if we already know this person
        existing = self.get_person(person_name, user_id)
        if existing:
            # Already know them — update staleness and add fact if novel
            mem = self.storage.get_memory(existing["memory_id"])
            if mem:
                mem.metadata["last_mentioned"] = time.time()
                mem.metadata["mention_count"] = mem.metadata.get("mention_count", 1) + 1
                fact = self._extract_fact_from_context(context, person_name)
                if fact:
                    facts = mem.metadata.get("person_facts", [])
                    if fact not in facts:
                        facts.append(fact)
                        mem.metadata["person_facts"] = facts
                        mem.content = self._build_content(mem.metadata)
                        mem.embedding = self.embedder.embed(mem.content)
                        self.embedder.update_idf(mem.content)
                self.storage.update_memory(mem)
                self._refresh_relationship_keywords(mem)
            return None

        # New person — create relationship memory
        content = f"User's {relationship}: {person_name}"
        fact = self._extract_fact_from_context(context, person_name)
        facts = [fact] if fact else []

        metadata = {
            "relationship_entry": True,
            "person_name": person_name,
            "relationship": relationship,
            "rel_category": category,
            "person_facts": facts,
            "last_mentioned": time.time(),
            "mention_count": 1,
        }

        full_content = self._build_content(metadata)
        embedding = self.embedder.embed(full_content)
        self.embedder.update_idf(full_content)
        memory = Memory(
            content=full_content,
            summary=content,
            memory_type=MemoryType.SEMANTIC,
            user_id=user_id,
            base_strength=0.8,
            decay_rate=0.005,  # Very slow decay — people are important
            embedding=embedding,
            tags={_RELATIONSHIP_TAG, category, person_name.lower(), relationship},
            metadata=metadata,
        )

        keywords = [_RELATIONSHIP_TAG, person_name.lower(), relationship, category]
        keywords.extend(extract_keywords(full_content, top_k=5))
        self.storage.store_memory(memory, keywords=keywords)
        return memory

    def _refresh_relationship_keywords(self, mem: Memory) -> None:
        """Refresh keywords while preserving relationship-specific tags."""
        name = mem.metadata.get("person_name", "")
        rel = mem.metadata.get("relationship", "")
        cat = mem.metadata.get("rel_category", "")
        keywords = [_RELATIONSHIP_TAG, name.lower(), rel.lower(), cat]
        keywords.extend(extract_keywords(mem.content, top_k=10))
        self.storage.refresh_memory_keywords(mem.id, keywords)

    def _build_content(self, metadata: dict) -> str:
        """Build searchable content string from relationship metadata."""
        name = metadata.get("person_name", "")
        rel = metadata.get("relationship", "")
        facts = metadata.get("person_facts", [])
        parts = [f"User's {rel}: {name}"]
        for fact in facts:
            parts.append(f"  - {fact}")
        return "\n".join(parts)

    def _extract_fact_from_context(self, context: str, person_name: str) -> str:
        """Try to extract a specific fact about a person from context.

        Skips bot commands and very short fragments.
        """
        sentences = re.split(r'[.!?]+', context)
        for sentence in sentences:
            stripped = sentence.strip()
            if len(stripped) <= 20:
                continue
            if person_name.lower() not in stripped.lower():
                continue
            if stripped.startswith(("!", "/", "\\")) or stripped.lower().startswith(("hey ", "ok ")):
                continue
            return stripped
        return ""

    @staticmethod
    def _categorize_relation(relation: str) -> str:
        """Categorize a relationship type."""
        relation = relation.lower()
        if relation in _PARTNER_RELATIONS:
            return "partner"
        if relation in _FAMILY_RELATIONS:
            return "family"
        if relation in _PET_RELATIONS:
            return "pet"
        if relation in _PROFESSIONAL_RELATIONS:
            return "professional"
        return "friend"
