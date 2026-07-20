"""
LLM-Based Fact Extraction for Memory Consolidation

Replaces the keyword-frequency heuristic in _extract_facts() with
actual LLM summarization. Given a cluster of related episodic memories,
the LLM extracts structured facts with categories and importance.

Falls back to heuristic extraction if the LLM call fails.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..protocols import LLMProvider
    from ..types import Memory

logger = logging.getLogger(__name__)

_EXTRACTION_PROMPT_TEMPLATE = (
    "You are a memory consolidation system. Below are related conversation excerpts "
    "from a user's chat history. Extract the key facts that should be remembered "
    "long-term.\n\n"
    "For each fact, provide:\n"
    '- "fact": a concise statement (max 200 chars)\n'
    '- "category": one of "identity", "preferences", "personal", "relationships", "general"\n'
    '- "strength": importance from 0.5 to 0.95 (0.95 = critical personal info like name, '
    "0.5 = minor preference)\n\n"
    "Return ONLY a JSON array of objects. No other text.\n\n"
    "Example output:\n"
    '[\n'
    '  {{"fact": "User\'s name is Alex", "category": "identity", "strength": 0.9}},\n'
    '  {{"fact": "User enjoys hiking on weekends", "category": "preferences", "strength": 0.7}}\n'
    ']\n\n'
    "Conversation excerpts:\n"
    "{cluster_text}\n\n"
    "Extract the facts:"
)


def build_cluster_text(cluster: list[Memory], max_chars: int = 8000) -> str:
    """Build the cluster text for the prompt, respecting token budget."""
    lines = []
    total = 0
    for mem in cluster:
        line = f"- {mem.content}"
        if total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line)
    return "\n".join(lines)


def extract_facts_with_llm(
    llm: LLMProvider,
    cluster: list[Memory],
    max_cluster_chars: int = 8000,
) -> list[tuple[str, str, float]] | None:
    """Extract facts from a memory cluster using an LLM.

    Returns list of (fact_text, category, strength) tuples on success,
    or None if the LLM call fails (caller should fall back to heuristics).
    """
    cluster_text = build_cluster_text(cluster, max_chars=max_cluster_chars)
    prompt = _EXTRACTION_PROMPT_TEMPLATE.format(cluster_text=cluster_text)

    try:
        response = llm.complete(prompt)
    except Exception as exc:
        logger.warning("LLM consolidation failed: %s", exc)
        return None

    return parse_llm_response(response)


_VALID_CATEGORIES = {"identity", "preferences", "personal", "relationships", "general"}


def parse_llm_response(response: str) -> list[tuple[str, str, float]] | None:
    """Parse the LLM's JSON response into fact tuples.

    Tolerant of minor formatting issues (markdown fences, trailing commas).
    Returns None if parsing fails entirely.
    """
    text = response.strip()

    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try extracting array from surrounding text
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                logger.warning("LLM response not valid JSON")
                return None
        else:
            logger.warning("LLM response contains no JSON array")
            return None

    if not isinstance(data, list):
        logger.warning("LLM response is not a JSON array")
        return None

    facts = []
    for item in data:
        if not isinstance(item, dict):
            continue

        fact_text = str(item.get("fact", "")).strip()
        if not fact_text or len(fact_text) < 5:
            continue

        category = str(item.get("category", "general")).lower().strip()
        if category not in _VALID_CATEGORIES:
            category = "general"

        try:
            strength = float(item.get("strength", 0.7))
        except (TypeError, ValueError):
            strength = 0.7
        strength = max(0.5, min(0.95, strength))

        facts.append((fact_text[:200], category, strength))

    if not facts:
        logger.warning("LLM response contained no valid facts")
        return None

    return facts
