"""
Cortex Memory System - Core Types

Every memory in the system is modeled after how the human brain categorizes
and stores different kinds of information. This isn't just a key-value store
or a vector database — it's a multi-dimensional memory architecture.
"""

from __future__ import annotations

import time
import uuid
import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class MemoryType(Enum):
    """Maps to distinct brain memory systems."""
    EPISODIC = auto()    # Specific events/conversations (hippocampus)
    SEMANTIC = auto()    # Facts and knowledge (neocortex)
    EMOTIONAL = auto()   # Emotional associations (amygdala)


class AssociationType(Enum):
    """How two memories are connected."""
    TEMPORAL = auto()     # Happened near each other in time
    CAUSAL = auto()       # One led to or caused the other
    THEMATIC = auto()     # Share a topic or theme
    EMOTIONAL = auto()    # Share emotional resonance
    IDENTITY = auto()     # About the same entity/person
    CONTRAST = auto()     # Opposing or contrasting information


class EmotionalTone(Enum):
    """Discrete emotional categories for fast filtering."""
    JOY = "joy"
    SADNESS = "sadness"
    ANGER = "anger"
    FEAR = "fear"
    SURPRISE = "surprise"
    TRUST = "trust"
    ANTICIPATION = "anticipation"
    NEUTRAL = "neutral"


@dataclass
class EmotionalState:
    """Two-dimensional emotional model: valence + arousal.

    Valence: -1 (negative) to +1 (positive)
    Arousal: 0 (calm) to 1 (intense)
    Tone: discrete category for fast filtering

    Values are clamped to their valid ranges on construction.
    """
    valence: float = 0.0
    arousal: float = 0.0
    tone: EmotionalTone = EmotionalTone.NEUTRAL

    def __post_init__(self) -> None:
        self.valence = max(-1.0, min(1.0, self.valence))
        self.arousal = max(0.0, min(1.0, self.arousal))

    def intensity(self) -> float:
        """How emotionally charged is this state.

        Uses Euclidean distance from the neutral origin in valence-arousal
        space so that high-arousal states with neutral valence (e.g. pure
        surprise/shock) still register as intense.
        """
        return math.sqrt(self.valence ** 2 + self.arousal ** 2) / math.sqrt(2)

    def similarity(self, other: EmotionalState) -> float:
        """Emotional similarity between two states."""
        v_diff = abs(self.valence - other.valence) / 2.0
        a_diff = abs(self.arousal - other.arousal) / 2.0
        dist = math.sqrt(v_diff ** 2 + a_diff ** 2) / math.sqrt(2)
        return 1.0 - dist


@dataclass
class Memory:
    """A single memory unit in the Cortex system.

    Unlike flat document stores, each memory carries rich metadata that
    affects how it's stored, retrieved, decayed, and associated.
    """
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    content: str = ""
    summary: str = ""  # Compressed version for fast scanning
    memory_type: MemoryType = MemoryType.EPISODIC

    # Temporal
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)

    # Strength model (inspired by ACT-R memory theory)
    base_strength: float = 0.5       # Initial importance (0-1)
    access_count: int = 0             # Times retrieved
    decay_rate: float = 0.05          # How fast strength fades (per day)
    reinforcement_bonus: float = 0.1  # Boost per access

    # Emotional coloring
    emotion: EmotionalState = field(default_factory=EmotionalState)

    # Embedding vector (set by the embedding system)
    embedding: list[float] | None = None

    # Context
    session_id: str = ""
    user_id: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)

    # Tags for fast filtering
    tags: set[str] = field(default_factory=set)

    @property
    def current_strength(self) -> float:
        """Calculate memory strength with temporal decay and reinforcement.

        Based on the ACT-R memory model: strength decays logarithmically
        with time but is reinforced by each access.
        Cached for 1 second to avoid redundant recomputation during
        batch operations like deduplication.
        """
        now = time.time()
        cached = getattr(self, '_strength_cache', None)
        if cached is not None and (now - cached[1]) < 1.0:
            return cached[0]

        days_since_creation = (now - self.created_at) / 86400
        days_since_access = (now - self.last_accessed) / 86400

        decay = self.decay_rate * math.log1p(days_since_creation)
        reinforcement = self.reinforcement_bonus * math.log1p(self.access_count)
        recency = 0.2 * math.exp(-0.5 * days_since_access)
        emotional_persistence = 0.15 * self.emotion.intensity()

        strength = (
            self.base_strength
            - decay
            + reinforcement
            + recency
            + emotional_persistence
        )
        result = max(0.0, min(1.0, strength))
        self._strength_cache = (result, now)
        return result

    def reinforce(self) -> None:
        """Called when this memory is accessed/retrieved.

        Frequently accessed memories gradually decay slower, creating
        a self-organizing system where important memories persist.
        Floor at 0.01 to prevent memories from becoming immortal.
        """
        self.access_count += 1
        self.last_accessed = time.time()
        self.decay_rate = max(0.01, self.decay_rate * 0.95)
        self._strength_cache = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "summary": self.summary,
            "memory_type": self.memory_type.name,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "base_strength": self.base_strength,
            "access_count": self.access_count,
            "decay_rate": self.decay_rate,
            "reinforcement_bonus": self.reinforcement_bonus,
            "emotion_valence": self.emotion.valence,
            "emotion_arousal": self.emotion.arousal,
            "emotion_tone": self.emotion.tone.value,
            "embedding": self.embedding,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "metadata": self.metadata,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Memory:
        return cls(
            id=data["id"],
            content=data["content"],
            summary=data.get("summary", ""),
            memory_type=MemoryType[data["memory_type"]],
            created_at=data["created_at"],
            last_accessed=data["last_accessed"],
            base_strength=data["base_strength"],
            access_count=data["access_count"],
            decay_rate=data["decay_rate"],
            reinforcement_bonus=data["reinforcement_bonus"],
            emotion=EmotionalState(
                valence=data.get("emotion_valence", 0.0),
                arousal=data.get("emotion_arousal", 0.0),
                tone=EmotionalTone(data.get("emotion_tone", "neutral")),
            ),
            embedding=data.get("embedding"),
            session_id=data.get("session_id", ""),
            user_id=data.get("user_id", "default"),
            metadata=data.get("metadata", {}),
            tags=set(data.get("tags", [])),
        )


@dataclass
class Association:
    """A weighted, typed edge between two memories.

    This is what makes Cortex different from a flat memory store.
    Memories form a graph, and retrieval traverses this graph.
    """
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    source_id: str = ""
    target_id: str = ""
    association_type: AssociationType = AssociationType.THEMATIC
    strength: float = 0.5  # 0-1
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def reinforce(self, amount: float = 0.05) -> None:
        self.strength = min(1.0, self.strength + amount)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "association_type": self.association_type.name,
            "strength": self.strength,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Association:
        return cls(
            id=data["id"],
            source_id=data["source_id"],
            target_id=data["target_id"],
            association_type=AssociationType[data["association_type"]],
            strength=data["strength"],
            created_at=data["created_at"],
            metadata=data.get("metadata", {}),
        )


@dataclass
class RetrievalResult:
    """A memory returned by the retrieval system, with scoring details."""
    memory: Memory
    relevance_score: float = 0.0    # How semantically relevant
    strength_score: float = 0.0     # Memory strength (decay-adjusted)
    emotional_score: float = 0.0    # Emotional resonance with query
    association_score: float = 0.0  # Reached via association graph
    ripple_depth: int = 0           # How many hops from the query
    final_score: float = 0.0       # Weighted combination

    def compute_final_score(
        self,
        w_relevance: float = 0.4,
        w_strength: float = 0.2,
        w_emotional: float = 0.2,
        w_association: float = 0.2,
    ) -> float:
        self.final_score = (
            w_relevance * self.relevance_score
            + w_strength * self.strength_score
            + w_emotional * self.emotional_score
            + w_association * self.association_score
        )
        # Penalize distant ripple results
        if self.ripple_depth > 0:
            self.final_score *= 0.8 ** self.ripple_depth
        return self.final_score


@dataclass
class ConversationTurn:
    """A single turn in a conversation — the raw input to the memory system."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: float = field(default_factory=time.time)
    session_id: str = ""
    emotion: EmotionalState = field(default_factory=EmotionalState)
    metadata: dict[str, Any] = field(default_factory=dict)
