"""
Emotional Memory Layer

Manages the emotional dimension of memory — the amygdala of Cortex.

This isn't just about storing emotional tags. The emotional layer:
1. Colors retrieval — current emotional context biases what's recalled
2. Tracks emotional patterns — detects recurring moods and triggers
3. Enables empathy — "I remember you felt this way before"
4. Modulates importance — emotional memories are naturally stronger

For an entertainment AI companion, emotional memory is crucial:
- Remembering what made the user laugh (joy triggers)
- Knowing what topics to avoid (sadness/anger triggers)
- Matching energy levels (high arousal activities vs calm conversations)
- Building emotional rapport over time
"""

from __future__ import annotations

import time
from collections import Counter

from ..protocols import StorageBackend
from ..types import (
    EmotionalState,
    EmotionalTone,
    Memory,
    MemoryType,
)
from ..utils.ambient import is_ambient_memory
from ..utils.text import extract_keywords

_TONE_STATES: dict[EmotionalTone, EmotionalState] = {
    EmotionalTone.JOY: EmotionalState(valence=0.8, arousal=0.6, tone=EmotionalTone.JOY),
    EmotionalTone.SADNESS: EmotionalState(valence=-0.7, arousal=0.3, tone=EmotionalTone.SADNESS),
    EmotionalTone.ANGER: EmotionalState(valence=-0.6, arousal=0.8, tone=EmotionalTone.ANGER),
    EmotionalTone.FEAR: EmotionalState(valence=-0.5, arousal=0.7, tone=EmotionalTone.FEAR),
    EmotionalTone.SURPRISE: EmotionalState(valence=0.2, arousal=0.8, tone=EmotionalTone.SURPRISE),
    EmotionalTone.TRUST: EmotionalState(valence=0.6, arousal=0.3, tone=EmotionalTone.TRUST),
    EmotionalTone.ANTICIPATION: EmotionalState(valence=0.4, arousal=0.6, tone=EmotionalTone.ANTICIPATION),
    EmotionalTone.NEUTRAL: EmotionalState(valence=0.0, arousal=0.1, tone=EmotionalTone.NEUTRAL),
}


class EmotionalLayer:
    """Manages emotional associations and patterns."""

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def store_emotional_marker(
        self,
        content: str,
        emotion: EmotionalState,
        trigger: str = "",
        user_id: str = "default",
        session_id: str = "",
    ) -> Memory:
        """Store an emotional marker — a record of what caused an emotional state.

        These are the building blocks for understanding the user's
        emotional patterns.
        """
        keywords = extract_keywords(content, top_k=10)
        tags = {emotion.tone.value} | set(keywords[:5])

        memory = Memory(
            content=content,
            summary=f"[{emotion.tone.value}] {content[:100]}",
            memory_type=MemoryType.EMOTIONAL,
            emotion=emotion,
            base_strength=0.4 + 0.4 * emotion.intensity(),
            decay_rate=0.02,  # Emotional memories persist
            user_id=user_id,
            session_id=session_id,
            tags=tags,
            metadata={"trigger": trigger} if trigger else {},
        )
        self.storage.store_memory(memory, keywords=keywords)
        return memory

    def get_emotional_history(
        self, user_id: str = "default", limit: int = 100
    ) -> list[Memory]:
        """Get the user's emotional history (most recent first)."""
        return [
            memory for memory in self.storage.get_memories_by_type(
                MemoryType.EMOTIONAL, user_id=user_id, limit=limit,
            )
            if not is_ambient_memory(memory)
        ]

    def get_emotional_profile(self, user_id: str = "default") -> dict[str, float]:
        """Build an emotional profile — what's the user's typical emotional state?

        Returns a distribution over emotional tones.
        Uses 200 most recent memories — older ones contribute
        negligible weight due to exponential recency decay.
        """
        history = self.get_emotional_history(user_id=user_id, limit=200)
        if not history:
            return {tone.value: 0.0 for tone in EmotionalTone}

        # Weighted by recency and strength
        tone_weights: dict[str, float] = Counter()
        total_weight = 0.0
        now = time.time()

        for mem in history:
            # Recency weighting (exponential decay over days)
            days_ago = (now - mem.created_at) / 86400
            recency_weight = 0.95 ** days_ago
            weight = recency_weight * mem.current_strength
            tone_weights[mem.emotion.tone.value] += weight
            total_weight += weight

        if total_weight == 0:
            return {tone.value: 0.0 for tone in EmotionalTone}

        profile = {tone.value: 0.0 for tone in EmotionalTone}
        for tone_val, weight in tone_weights.items():
            profile[tone_val] = weight / total_weight
        return profile

    def find_similar_moments(
        self,
        emotion: EmotionalState,
        user_id: str = "default",
        limit: int = 5,
    ) -> list[tuple[Memory, float]]:
        """Find past moments with similar emotional states.

        "I remember you felt this way when..."
        Pre-filters by valence range to avoid scanning all emotional memories.
        """
        margin = 0.6
        valence_range = (emotion.valence - margin, emotion.valence + margin)
        if hasattr(self.storage, "get_emotional_memories_filtered"):
            history = self.storage.get_emotional_memories_filtered(
                user_id=user_id,
                valence_range=valence_range,
                limit=200,
            )
        else:
            history = self.get_emotional_history(user_id=user_id, limit=500)

        scored = []
        for mem in history:
            if is_ambient_memory(mem):
                continue
            sim = emotion.similarity(mem.emotion)
            if sim > 0.4:
                scored.append((mem, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def detect_triggers(
        self,
        tone: EmotionalTone,
        user_id: str = "default",
    ) -> list[str]:
        """Identify what topics/keywords tend to trigger a specific emotion.

        Returns a list of trigger keywords, most frequent first.
        Pre-filters by tone to avoid loading all emotional memories.
        """
        if hasattr(self.storage, "get_emotional_memories_filtered"):
            matching = self.storage.get_emotional_memories_filtered(
                user_id=user_id,
                tone=tone.value,
                limit=500,
            )
        else:
            history = self.get_emotional_history(user_id=user_id, limit=500)
            matching = [m for m in history if m.emotion.tone == tone]

        keyword_counts: Counter = Counter()
        for mem in matching:
            if is_ambient_memory(mem):
                continue
            keyword_counts.update(mem.tags)
            trigger = mem.metadata.get("trigger")
            if trigger:
                keyword_counts[trigger] += 2

        return [kw for kw, _ in keyword_counts.most_common(10)]

    def compute_mood_bias(
        self,
        current_emotion: EmotionalState,
    ) -> dict[str, float]:
        """Compute retrieval bias based on current emotional state.

        In psychology, this is "mood-congruent memory" — when you're happy,
        you're more likely to recall happy memories, and vice versa.

        Returns weight adjustments for different emotional tones.
        """
        biases: dict[str, float] = {}
        for tone in EmotionalTone:
            tone_state = _TONE_STATES[tone]
            congruence = current_emotion.similarity(tone_state)
            biases[tone.value] = 0.8 + 0.4 * congruence

        return biases

    @staticmethod
    def _tone_to_state(tone: EmotionalTone) -> EmotionalState:
        """Map discrete tones to valence/arousal coordinates."""
        return _TONE_STATES.get(tone, _TONE_STATES[EmotionalTone.NEUTRAL])
