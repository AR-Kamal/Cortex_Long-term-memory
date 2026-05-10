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
from typing import Optional

from ..types import (
    EmotionalState, EmotionalTone, Memory, MemoryType,
)
from ..protocols import StorageBackend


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
        from ..utils.text import extract_keywords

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
        return self.storage.get_memories_by_type(
            MemoryType.EMOTIONAL, user_id=user_id, limit=limit
        )

    def get_emotional_profile(self, user_id: str = "default") -> dict[str, float]:
        """Build an emotional profile — what's the user's typical emotional state?

        Returns a distribution over emotional tones.
        """
        history = self.get_emotional_history(user_id=user_id, limit=500)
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

        return {
            tone: count / total_weight
            for tone, count in tone_weights.items()
        }

    def find_similar_moments(
        self,
        emotion: EmotionalState,
        user_id: str = "default",
        limit: int = 5,
    ) -> list[tuple[Memory, float]]:
        """Find past moments with similar emotional states.

        "I remember you felt this way when..."
        """
        history = self.get_emotional_history(user_id=user_id, limit=500)
        scored = []
        for mem in history:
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
        """
        history = self.get_emotional_history(user_id=user_id, limit=500)
        matching = [m for m in history if m.emotion.tone == tone]

        keyword_counts: Counter = Counter()
        for mem in matching:
            keyword_counts.update(mem.tags)
            trigger = mem.metadata.get("trigger")
            if trigger:
                keyword_counts[trigger] += 2  # Explicit triggers weighted double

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
            # Congruent emotions get a boost
            tone_state = self._tone_to_state(tone)
            congruence = current_emotion.similarity(tone_state)
            # Mild bias (not too strong, or we'd create echo chambers)
            biases[tone.value] = 0.8 + 0.4 * congruence

        return biases

    @staticmethod
    def _tone_to_state(tone: EmotionalTone) -> EmotionalState:
        """Map discrete tones to valence/arousal coordinates."""
        mapping = {
            EmotionalTone.JOY: (0.8, 0.6),
            EmotionalTone.SADNESS: (-0.7, 0.3),
            EmotionalTone.ANGER: (-0.6, 0.8),
            EmotionalTone.FEAR: (-0.5, 0.7),
            EmotionalTone.SURPRISE: (0.2, 0.8),
            EmotionalTone.TRUST: (0.6, 0.3),
            EmotionalTone.ANTICIPATION: (0.4, 0.6),
            EmotionalTone.NEUTRAL: (0.0, 0.1),
        }
        v, a = mapping.get(tone, (0.0, 0.1))
        return EmotionalState(valence=v, arousal=a, tone=tone)
