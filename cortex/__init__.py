"""
Cortex — A Brain-Inspired Long-Term Memory System for AI Companions

Cortex is not another RAG wrapper. It's a multi-layered memory architecture
inspired by how the human brain stores, associates, consolidates, and retrieves
memories. Designed for entertainment AI companions that need fast, rich,
emotionally-aware memory.

Usage:
    from cortex import CortexEngine, CortexConfig

    engine = CortexEngine(CortexConfig(user_id="alex"))
    engine.store_message("user", "My dog Max loves playing fetch!")
    engine.store_message("assistant", "Max sounds like a great dog!")

    # Later...
    context = engine.recall("tell me about my pets")
    # Returns memories about Max, associated with the user's positive emotion

Quick start:
    See examples/companion_demo.py for a full interactive demo.
"""

from .engine import CortexEngine
from .async_engine import AsyncCortexEngine
from .config import CortexConfig
from .scaling import CortexManager
from .types import (
    Memory,
    MemoryType,
    Association,
    AssociationType,
    EmotionalState,
    EmotionalTone,
    ConversationTurn,
    RetrievalResult,
)
from .protocols import Embedder, LLMProvider, StorageBackend
from .embedding import BuiltinEmbedder

try:
    from .embedding import TransformerEmbedder
except ImportError:
    pass

try:
    from .nlp import SpacyNER
except (ImportError, Exception):
    pass
from .sub_apis import (
    IdentityAPI,
    PeopleAPI,
    MoodAPI,
    HabitsAPI,
    CalendarAPI,
    ForgettingAPI,
    ProactiveAPI,
    RapportAPI,
    ContextAPI,
)

__version__ = "0.4.0"
__all__ = [
    "CortexEngine",
    "AsyncCortexEngine",
    "CortexConfig",
    "CortexManager",
    "Memory",
    "MemoryType",
    "Association",
    "AssociationType",
    "EmotionalState",
    "EmotionalTone",
    "ConversationTurn",
    "RetrievalResult",
    "IdentityAPI",
    "PeopleAPI",
    "MoodAPI",
    "HabitsAPI",
    "CalendarAPI",
    "ForgettingAPI",
    "ProactiveAPI",
    "RapportAPI",
    "ContextAPI",
    "Embedder",
    "LLMProvider",
    "StorageBackend",
    "BuiltinEmbedder",
    "TransformerEmbedder",
    "SpacyNER",
]
