"""
Proactive Memory Surfacing — "That Reminds Me..."

An entertainment AI shouldn't only recall memories when asked.
Good conversation partners naturally say things like:
  "Oh that reminds me, didn't your friend Sarah study in Rome?"
  "You mentioned you were applying for jobs — how did that go?"
  "Last time you were here you told me about your new puppy!"

This layer finds memories worth mentioning proactively — lateral
connections to the current conversation that would feel natural
and personal if the AI brought them up.

Key difference from recall:
- recall() answers "what do you know about X?" (direct)
- suggest() answers "what's interesting to bring up right now?" (lateral)

Surfacing criteria:
- Connected to current topic but not obvious/redundant
- Emotionally significant or personally meaningful
- Not recently surfaced (novelty filter)
- Strong enough to be worth mentioning (strength threshold)
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ..protocols import Embedder, StorageBackend
from ..retrieval.vector_index import vector_search
from ..types import EmotionalState, MemoryType
from ..utils.ambient import is_ambient_memory
from ..utils.text import extract_keywords

if TYPE_CHECKING:
    from .relationship import RelationshipTracker


# Minimum similarity to current conversation to be considered relevant
_MIN_RELEVANCE = 0.15
# Maximum similarity — above this it's too obvious (the user already said it)
_MAX_RELEVANCE = 0.75
# Don't re-surface the same memory within this window (seconds)
_COOLDOWN_SECONDS = 3600  # 1 hour


class ProactiveMemory:
    """Finds memories worth surfacing proactively during conversation.

    Unlike recall (which finds the best match for a query), proactive
    surfacing finds memories that are:
    1. Related to the current conversation (but not redundant)
    2. Personally meaningful (relationships, life events, preferences)
    3. Not recently mentioned (novelty)
    4. Strong enough to be worth bringing up
    """

    def __init__(
        self,
        storage: StorageBackend,
        embedder: Embedder,
        relationship_tracker: RelationshipTracker | None = None,
    ) -> None:
        self.storage = storage
        self.embedder = embedder
        self.relationships = relationship_tracker
        self._recently_surfaced: dict[str, float] = {}
        self._load_cooldowns()

    def suggest(
        self,
        current_content: str,
        user_id: str = "default",
        limit: int = 3,
        current_emotion: EmotionalState | None = None,
        mood_trend: str | None = None,
    ) -> list[dict]:
        """Suggest memories the AI could mention proactively.

        Args:
            current_content: The current conversation turn(s) to find connections to
            user_id: User to search memories for
            limit: Max suggestions to return
            current_emotion: Current emotional context (boosts emotional memories)
            mood_trend: Recent mood trend ("improving", "declining", "volatile",
                "stable", or None). When declining/volatile, sensitive and
                negative memories are suppressed to avoid tone-deaf surfacing.

        Returns:
            List of suggestion dicts with keys:
            - memory: The Memory object
            - reason: Why this is worth mentioning (human-readable)
            - relevance: How connected it is to current conversation
            - score: Overall suggestion quality score
        """
        # When the user is emotionally vulnerable, be cautious
        mood_caution = mood_trend in ("declining", "volatile")
        self._clean_cooldowns()

        content_keywords = set(extract_keywords(current_content, top_k=15))

        candidates: dict[str, dict] = {}

        all_scores = vector_search(
            self.storage, self.embedder, current_content,
            user_id=user_id, limit=200, threshold=_MIN_RELEVANCE,
        )
        for mem_id, sim in all_scores.items():
            if sim < _MAX_RELEVANCE and mem_id not in self._recently_surfaced:
                candidates[mem_id] = {
                    "relevance": sim,
                    "reasons": [],
                    "bonus": 0.0,
                }

        if not candidates:
            return []

        # 2. Batch-fetch all candidate memories in one query
        memories_batch = self.storage.get_memories_batch(list(candidates.keys()))

        # 3. Score each candidate on multiple signals
        suggestions = []
        for mem_id, info in candidates.items():
            mem = memories_batch.get(mem_id)
            if not mem or mem.user_id != user_id:
                continue
            if is_ambient_memory(mem):
                continue

            score = info["relevance"]
            reasons = []

            # Relationship memories are great proactive surfaces
            if mem.metadata.get("relationship_entry"):
                person = mem.metadata.get("person_name", "")
                score += 0.25
                reasons.append(f"involves {person}")

            # Personal facts (semantic memories with identity/preferences)
            if mem.memory_type == MemoryType.SEMANTIC:
                category = mem.metadata.get("category", "")
                if category in ("identity", "preferences", "personal"):
                    score += 0.15
                    reasons.append("personal fact")

            # Emotionally significant memories
            # When mood is declining/volatile, skip negative emotional memories
            # entirely — proactively surfacing sadness during a bad week is harmful
            if mood_caution and mem.emotion.valence < -0.2 and mem.emotion.intensity() > 0.3:
                continue

            if mem.emotion.intensity() > 0.4:
                emo_bonus = mem.emotion.intensity() * 0.2
                if mood_caution:
                    emo_bonus *= 0.3  # Dampen emotional weight during vulnerable periods
                score += emo_bonus
                reasons.append("emotionally significant")

            # Mood congruence bonus — if the user is happy, happy memories
            # feel more natural to bring up
            if current_emotion and current_emotion.intensity() > 0.2:
                emo_sim = current_emotion.similarity(mem.emotion)
                if emo_sim > 0.6:
                    score += 0.1
                    reasons.append("matches current mood")

            # Keyword overlap bonus (but not too much — we want lateral, not direct)
            mem_keywords = mem.tags
            overlap = len(content_keywords & mem_keywords)
            if 1 <= overlap <= 3:
                score += 0.1 * overlap
                reasons.append("topic connection")

            # Strength bonus — stronger memories are more worth mentioning
            strength = mem.current_strength
            score *= (0.5 + 0.5 * strength)

            # Recency of creation — very old memories get a "callback" bonus
            # ("Remember way back when you told me...")
            days_old = (time.time() - mem.created_at) / 86400
            if days_old > 14:
                score += min(0.15, days_old / 200)
                reasons.append("callback to older conversation")

            # Penalize sensitive memories — don't proactively bring up grief, etc.
            if mem.metadata.get("sensitive"):
                if mood_caution:
                    continue  # Never surface sensitive content when user is vulnerable
                score *= 0.2
                reasons.append("sensitive (deprioritized)")

            # Skip superseded beliefs
            if mem.metadata.get("superseded"):
                continue

            if not reasons:
                reasons.append("related topic")

            suggestions.append({
                "memory": mem,
                "reason": "; ".join(reasons),
                "relevance": info["relevance"],
                "score": score,
            })

        # Rank by score and take top results
        suggestions.sort(key=lambda s: s["score"], reverse=True)
        top = suggestions[:limit]

        # Mark these as recently surfaced
        for s in top:
            self._recently_surfaced[s["memory"].id] = time.time()
        if top:
            self._save_cooldowns()

        return top

    def suggest_for_returning_user(
        self,
        user_id: str = "default",
        limit: int = 3,
        min_absence_hours: float = 24,
        mood_trend: str | None = None,
    ) -> list[dict]:
        """Suggest memories for a user who hasn't been seen in a while.

        This is the "Welcome back! Last time you mentioned..." capability.

        Finds the most interesting/unresolved topics from the user's
        last session that would be natural to bring up as a greeting.
        """
        # Find their most recent session
        sessions = self.storage.get_session_history(user_id=user_id, limit=5)
        if not sessions:
            return []

        last_session = sessions[0]
        last_time = last_session.get("ended_at") or last_session.get("started_at", 0)
        hours_away = (time.time() - last_time) / 3600

        if hours_away < min_absence_hours:
            return []  # They haven't been gone long enough

        # Get memories from their last session(s)
        suggestions = []
        for session in sessions[:2]:
            sid = session.get("session_id", "")
            if not sid:
                continue

            memories = self.storage.get_memories_by_session(
                session_id=sid, user_id=user_id,
            )

            mood_caution = mood_trend in ("declining", "volatile")

            for mem in memories:
                if is_ambient_memory(mem):
                    continue
                score = 0.0
                reasons = []

                # Skip negative/sensitive content when mood is declining
                if mood_caution:
                    if mem.emotion.valence < -0.2 and mem.emotion.intensity() > 0.3:
                        continue
                    if mem.metadata.get("sensitive"):
                        continue

                # Life events are great follow-ups ("How did the interview go?")
                importance_signals = mem.metadata.get("importance_signals", [])
                has_life_event = any("life_event" in s for s in importance_signals)
                if has_life_event:
                    score += 0.6
                    reasons.append("life event worth following up on")

                # High importance messages
                importance = mem.metadata.get("importance", 0.0)
                if importance >= 0.5:
                    score += importance * 0.4
                    reasons.append("important topic")

                # Emotional memories
                if mem.emotion.intensity() > 0.4:
                    emo_bonus = 0.3
                    if mood_caution:
                        emo_bonus *= 0.3
                    score += emo_bonus
                    reasons.append("emotionally significant moment")

                # Relationship mentions
                if mem.metadata.get("relationship_entry"):
                    score += 0.2
                    reasons.append("mentioned a person")

                # How long they've been away boosts the "welcome back" factor
                away_bonus = min(0.2, hours_away / 720)  # caps at ~1 month
                score += away_bonus

                # Penalize sensitive content
                if mem.metadata.get("sensitive"):
                    score *= 0.3

                if score > 0.2 and reasons:
                    suggestions.append({
                        "memory": mem,
                        "reason": "; ".join(reasons),
                        "relevance": 0.0,
                        "score": score,
                        "hours_away": hours_away,
                    })

        # Add stale relationship suggestions ("You haven't mentioned X in a while")
        if self.relationships and hours_away >= min_absence_hours:
            stale_people = self.relationships.get_stale_relationships(
                days=60, user_id=user_id,
            )
            for person in stale_people[:3]:
                name = person.get("name", "")
                days_ago = person.get("days_since_mentioned", 0)
                rel = person.get("relationship", "someone")
                score = min(0.8, 0.3 + days_ago / 365)
                suggestions.append({
                    "memory": None,
                    "reason": f"haven't mentioned {rel} {name} in {int(days_ago)} days",
                    "relevance": 0.0,
                    "score": score,
                    "hours_away": hours_away,
                    "stale_person": person,
                })

        suggestions.sort(key=lambda s: s["score"], reverse=True)
        return suggestions[:limit]

    def format_suggestion(self, suggestion: dict) -> str:
        """Format a suggestion into a natural prompt hint for the LLM.

        Returns a string like:
        "[Proactive: User mentioned friend Sarah studied in Rome — relevant
         because they just said they're going to Italy]"
        """
        reason = suggestion["reason"]

        # Stale relationship suggestions have no memory object
        if suggestion.get("stale_person"):
            person = suggestion["stale_person"]
            name = person.get("name", "someone")
            return f"[Proactive: User {reason} — could ask how {name} is doing]"

        mem = suggestion["memory"]
        content = mem.summary or mem.content[:120]
        return f"[Proactive recall: {content} — {reason}]"

    def _clean_cooldowns(self) -> None:
        """Remove expired cooldown entries and enforce a hard cap."""
        now = time.time()
        expired = [
            mid for mid, ts in self._recently_surfaced.items()
            if now - ts > _COOLDOWN_SECONDS
        ]
        for mid in expired:
            del self._recently_surfaced[mid]

        if len(self._recently_surfaced) > 1000:
            by_time = sorted(self._recently_surfaced.items(), key=lambda kv: kv[1])
            for mid, _ in by_time[:len(self._recently_surfaced) - 500]:
                del self._recently_surfaced[mid]

    def _save_cooldowns(self) -> None:
        """Persist cooldown state so it survives engine restarts."""
        self.storage.save_component_state(
            "proactive_cooldowns", self._recently_surfaced,
        )

    def _load_cooldowns(self) -> None:
        """Restore cooldown state from storage."""
        state = self.storage.load_component_state("proactive_cooldowns")
        if state:
            now = time.time()
            self._recently_surfaced = {
                mid: ts for mid, ts in state.items()
                if now - ts <= _COOLDOWN_SECONDS
            }
