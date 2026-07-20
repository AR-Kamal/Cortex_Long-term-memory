"""
Named Entity Recognition via spaCy

Optional dependency — spaCy and a language model must be installed:

    pip install spacy
    python -m spacy download en_core_web_sm

Uses the same lazy-import pattern as TransformerEmbedder: the module
is importable without spaCy installed, but constructing SpacyNER
raises ImportError with a clear install message.

Integration points:
- RelationshipTracker.extract_and_store() — better people detection
- MemoryConsolidator._extract_personal_info() — entity-based fact extraction
- CortexEngine._extract_people_context() — recall-time people matching
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


class SpacyNER:
    """Named Entity Recognition using spaCy.

    Wraps a spaCy pipeline to extract PERSON, ORG, GPE, DATE, and
    other entity types from text. Designed as an optional enhancement
    that sits alongside the existing regex patterns — when available,
    it catches entities the regexes miss.

    The spaCy model is loaded once at construction and reused for all
    calls. For multi-user deployments, share one SpacyNER instance
    across all engines (models are stateless after loading).
    """

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        try:
            import spacy
        except ImportError:
            raise ImportError(
                "spaCy is required for NER support. Install with:\n"
                "  pip install spacy\n"
                "  python -m spacy download en_core_web_sm"
            ) from None

        try:
            self._nlp = spacy.load(model_name)
        except OSError:
            raise OSError(
                f"spaCy model '{model_name}' not found. Download with:\n"
                f"  python -m spacy download {model_name}"
            ) from None

        self.model_name = model_name

    def extract_entities(
        self, text: str,
    ) -> list[tuple[str, str, int, int]]:
        """Extract all named entities from text.

        Returns list of (entity_text, label, start_char, end_char).
        Labels follow the OntoNotes scheme: PERSON, ORG, GPE, DATE,
        EVENT, WORK_OF_ART, PRODUCT, NORP, FAC, LOC, etc.
        """
        if not text or not text.strip():
            return []
        doc = self._nlp(text)
        return [
            (ent.text, ent.label_, ent.start_char, ent.end_char)
            for ent in doc.ents
        ]

    def extract_people(self, text: str) -> list[str]:
        """Extract person names from text (deduplicated, order-preserved)."""
        if not text or not text.strip():
            return []
        doc = self._nlp(text)
        return list(dict.fromkeys(
            ent.text for ent in doc.ents if ent.label_ == "PERSON"
        ))

    def extract_personal_info(
        self, text: str,
    ) -> list[tuple[str, str, float]]:
        """Extract personal information as (fact_text, category, confidence).

        Uses entity labels and surrounding context to produce structured
        facts compatible with the consolidator's fact format.

        Mapping:
            PERSON + context("name is", "i'm") → identity
            ORG    + context("work", "job")     → identity
            GPE    + context("live", "from")    → identity
            DATE   + context("birthday", "born")→ identity
        """
        if not text or not text.strip():
            return []

        doc = self._nlp(text)
        facts: list[tuple[str, str, float]] = []
        seen: set[str] = set()

        for ent in doc.ents:
            fact = self._entity_to_fact(text, ent)
            if fact and fact[0] not in seen:
                seen.add(fact[0])
                facts.append(fact)

        return facts

    def extract_relationship_candidates(
        self, text: str,
    ) -> list[dict]:
        """Extract potential relationship mentions from text.

        Returns dicts with keys: name, relationship, category, confidence.
        Only produces candidates where a PERSON entity appears near a
        relationship word. The caller (RelationshipTracker) decides
        whether to store these.
        """
        if not text or not text.strip():
            return []

        doc = self._nlp(text)
        candidates: list[dict] = []
        seen_names: set[str] = set()

        for ent in doc.ents:
            if ent.label_ != "PERSON" or ent.text in seen_names:
                continue
            if len(ent.text.strip()) < 2:
                continue

            window = self._get_context_window(text, ent.start_char, ent.end_char, 60)
            rel = self._detect_relationship_word(window)
            if rel:
                name, relationship, category = rel
                seen_names.add(ent.text)
                candidates.append({
                    "name": ent.text.strip(),
                    "relationship": relationship,
                    "category": category,
                    "confidence": 0.7,
                })

        return candidates

    # === Internal ===

    _RELATION_CATEGORIES: dict[str, str] = {
        "wife": "partner", "husband": "partner", "partner": "partner",
        "girlfriend": "partner", "boyfriend": "partner",
        "fiance": "partner", "fiancee": "partner",
        "mom": "family", "mother": "family", "dad": "family",
        "father": "family", "sister": "family", "brother": "family",
        "son": "family", "daughter": "family",
        "grandma": "family", "grandmother": "family",
        "grandpa": "family", "grandfather": "family",
        "aunt": "family", "uncle": "family", "cousin": "family",
        "niece": "family", "nephew": "family",
        "friend": "friend", "buddy": "friend", "pal": "friend",
        "mate": "friend",
        "boss": "professional", "coworker": "professional",
        "colleague": "professional", "manager": "professional",
        "teacher": "professional", "professor": "professional",
        "mentor": "professional",
        "dog": "pet", "cat": "pet", "pet": "pet",
    }

    def _entity_to_fact(
        self, text: str, ent: object,
    ) -> tuple[str, str, float] | None:
        """Convert a spaCy entity + context into a fact tuple."""
        start = getattr(ent, "start_char", 0)
        end = getattr(ent, "end_char", len(text))
        ent_text = getattr(ent, "text", "")
        label = getattr(ent, "label_", "")

        window = self._get_context_window(text, start, end, 40)

        if label == "PERSON":
            if any(w in window for w in ("name is", "i'm ", "i am ", "call me")):
                return (f"my name is {ent_text}", "identity", 0.9)

        elif label == "ORG":
            if any(w in window for w in ("work", "job", "company", "employ")):
                return (f"i work at {ent_text}", "identity", 0.8)

        elif label == "GPE":
            if any(w in window for w in ("live", "from", "moved", "hometown")):
                return (f"i live in {ent_text}", "identity", 0.8)

        elif label == "DATE":
            if any(w in window for w in ("birthday", "born", "birth")):
                return (f"my birthday is {ent_text}", "identity", 0.9)

        return None

    @staticmethod
    def _get_context_window(
        text: str, start: int, end: int, radius: int,
    ) -> str:
        """Get lowercase text around an entity span."""
        left = max(0, start - radius)
        right = min(len(text), end + radius)
        return text[left:right].lower()

    def _detect_relationship_word(
        self, window: str,
    ) -> tuple[str, str, str] | None:
        """Check if a context window contains a relationship indicator.

        Returns (name_placeholder, relationship, category) or None.
        """
        window_lower = window.lower()
        for rel_word, category in self._RELATION_CATEGORIES.items():
            if f"my {rel_word}" in window_lower:
                return ("", rel_word, category)
        return None
