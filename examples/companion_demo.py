"""
Cortex Memory System — Interactive Companion Demo

This demo simulates an entertainment AI companion that uses Cortex
for long-term memory. It shows how memories are stored, associated,
consolidated, and recalled across conversations.

Run with: python -m examples.companion_demo
"""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cortex import (
    CortexEngine, CortexConfig, EmotionalState, EmotionalTone,
)
from cortex.utils.timing import timer


def simulate_conversations(engine: CortexEngine) -> None:
    """Simulate a series of conversations to populate memory."""

    print("\n--- Conversation 1: Getting to know the user ---\n")
    session1 = engine.start_session()

    exchanges = [
        ("user", "Hey! My name is Alex.", EmotionalState(0.5, 0.4, EmotionalTone.JOY)),
        ("assistant", "Hi Alex! Great to meet you! What do you like to do for fun?", EmotionalState(0.6, 0.5, EmotionalTone.JOY)),
        ("user", "I love playing guitar and hiking with my dog Max.", EmotionalState(0.7, 0.5, EmotionalTone.JOY)),
        ("assistant", "A guitar-playing hiker with a dog named Max — sounds like a great life!", EmotionalState(0.5, 0.4, EmotionalTone.JOY)),
        ("user", "Yeah, Max is a golden retriever. He's 3 years old.", EmotionalState(0.6, 0.3, EmotionalTone.TRUST)),
        ("assistant", "Golden retrievers are amazing hiking buddies! Does Max have a favorite trail?", EmotionalState(0.5, 0.4, EmotionalTone.ANTICIPATION)),
        ("user", "We usually go to Pine Ridge trail. It's about 5 miles and Max loves the creek there.", EmotionalState(0.5, 0.3, EmotionalTone.JOY)),
    ]

    for role, content, emotion in exchanges:
        engine.store_message(role, content, emotion)
        print(f"  {role}: {content}")

    engine.end_session()

    print("\n--- Conversation 2: Sharing feelings ---\n")
    session2 = engine.start_session()

    exchanges = [
        ("user", "Had a rough day at work today.", EmotionalState(-0.5, 0.4, EmotionalTone.SADNESS)),
        ("assistant", "I'm sorry to hear that, Alex. Want to talk about it?", EmotionalState(-0.2, 0.3, EmotionalTone.TRUST)),
        ("user", "My project deadline got moved up and my boss wasn't happy with the progress.", EmotionalState(-0.6, 0.6, EmotionalTone.ANGER)),
        ("assistant", "That sounds really stressful. Tight deadlines are the worst.", EmotionalState(-0.3, 0.3, EmotionalTone.TRUST)),
        ("user", "Yeah, but playing guitar for a bit after work helped me feel better.", EmotionalState(0.3, 0.3, EmotionalTone.JOY)),
        ("assistant", "Music is such a great stress reliever! What did you play?", EmotionalState(0.3, 0.4, EmotionalTone.ANTICIPATION)),
        ("user", "Some blues stuff. I've been learning Stevie Ray Vaughan songs lately.", EmotionalState(0.5, 0.5, EmotionalTone.JOY)),
    ]

    for role, content, emotion in exchanges:
        engine.store_message(role, content, emotion)
        print(f"  {role}: {content}")

    engine.end_session()

    print("\n--- Conversation 3: Weekend plans ---\n")
    session3 = engine.start_session()

    exchanges = [
        ("user", "Thinking about what to do this weekend.", EmotionalState(0.2, 0.3, EmotionalTone.ANTICIPATION)),
        ("assistant", "Any ideas so far?", EmotionalState(0.2, 0.3, EmotionalTone.ANTICIPATION)),
        ("user", "Maybe take Max to the beach. He's never been!", EmotionalState(0.6, 0.6, EmotionalTone.ANTICIPATION)),
        ("assistant", "Oh that would be amazing! Golden retrievers usually love water!", EmotionalState(0.6, 0.5, EmotionalTone.JOY)),
        ("user", "I know right? I also want to check out this new sushi place downtown.", EmotionalState(0.4, 0.4, EmotionalTone.ANTICIPATION)),
        ("assistant", "Nice! Are you a big sushi fan?", EmotionalState(0.3, 0.3, EmotionalTone.ANTICIPATION)),
        ("user", "Oh yeah, it's my favorite food! Especially salmon sashimi.", EmotionalState(0.7, 0.5, EmotionalTone.JOY)),
    ]

    for role, content, emotion in exchanges:
        engine.store_message(role, content, emotion)
        print(f"  {role}: {content}")

    engine.end_session()

    # Store some direct facts
    engine.store_fact("Alex's name is Alex", category="identity")
    engine.store_fact("Alex has a golden retriever named Max, 3 years old", category="personal")
    engine.store_fact("Alex plays guitar and is learning Stevie Ray Vaughan", category="hobbies")
    engine.store_fact("Alex loves hiking at Pine Ridge trail", category="hobbies")
    engine.store_fact("Alex's favorite food is sushi, especially salmon sashimi", category="preferences")


def demo_recall(engine: CortexEngine) -> None:
    """Demonstrate memory recall with different queries."""

    print("\n" + "=" * 60)
    print("  MEMORY RECALL DEMONSTRATIONS")
    print("=" * 60)

    queries = [
        ("Tell me about my dog", None),
        ("What are my hobbies?", None),
        ("What food should we order?", None),
        ("I'm feeling stressed today",
         EmotionalState(-0.4, 0.5, EmotionalTone.SADNESS)),
        ("Let's do something fun this weekend",
         EmotionalState(0.5, 0.6, EmotionalTone.ANTICIPATION)),
        ("What music do I like?", None),
    ]

    for query, emotion in queries:
        print(f"\n--- Query: \"{query}\" ---")
        if emotion:
            print(f"    (emotional context: {emotion.tone.value}, "
                  f"valence={emotion.valence:.1f})")

        with timer("recall") as t:
            results = engine.recall(query, current_emotion=emotion, max_results=5)

        print(f"    Retrieved {len(results)} memories in {t['elapsed_ms']:.1f}ms:\n")

        for i, result in enumerate(results, 1):
            mem = result.memory
            content = mem.summary or mem.content[:120]
            print(f"    {i}. [{mem.memory_type.name}] {content}")
            print(f"       Score: {result.final_score:.3f} "
                  f"(relevance={result.relevance_score:.2f}, "
                  f"strength={result.strength_score:.2f}, "
                  f"emotion={result.emotional_score:.2f}, "
                  f"assoc={result.association_score:.2f})")

    # Show context format
    print("\n" + "=" * 60)
    print("  FORMATTED CONTEXT FOR LLM PROMPT")
    print("=" * 60)

    context = engine.recall_context(
        "How has Alex been feeling lately?",
        max_tokens=1000,
    )
    print(context)


def demo_consolidation(engine: CortexEngine) -> None:
    """Demonstrate memory consolidation."""
    print("\n" + "=" * 60)
    print("  MEMORY CONSOLIDATION")
    print("=" * 60)

    print("\nBefore consolidation:")
    stats = engine.get_stats()
    for mtype, count in stats["memory_counts"].items():
        print(f"  {mtype}: {count} memories")

    print("\nRunning consolidation...")
    result = engine.consolidate()
    print(f"  Episodes processed: {result['episodes_processed']}")
    print(f"  Clusters found: {result['clusters_found']}")
    print(f"  Facts extracted: {result['facts_extracted']}")
    print(f"  Duplicates removed: {result['duplicates_removed']}")

    print("\nAfter consolidation:")
    stats = engine.get_stats()
    for mtype, count in stats["memory_counts"].items():
        print(f"  {mtype}: {count} memories")


def demo_profiles(engine: CortexEngine) -> None:
    """Show user and emotional profiles."""
    print("\n" + "=" * 60)
    print("  USER PROFILE")
    print("=" * 60)

    profile = engine.get_user_profile()
    for category, facts in profile.items():
        print(f"\n  [{category}]")
        for fact in facts:
            print(f"    - {fact}")

    print("\n" + "=" * 60)
    print("  EMOTIONAL PROFILE")
    print("=" * 60)

    emo_profile = engine.get_emotional_profile()
    if emo_profile:
        sorted_emotions = sorted(emo_profile.items(), key=lambda x: x[1], reverse=True)
        for tone, weight in sorted_emotions:
            if weight > 0.01:
                bar = "#" * int(weight * 40)
                print(f"  {tone:15s} {bar} ({weight:.1%})")

    # Emotional triggers
    print("\n  Joy triggers:", engine.get_emotional_triggers(EmotionalTone.JOY))
    print("  Stress triggers:", engine.get_emotional_triggers(EmotionalTone.SADNESS))


def main():
    print("=" * 60)
    print("  CORTEX MEMORY SYSTEM — Companion Demo")
    print("  Brain-inspired long-term memory for AI companions")
    print("=" * 60)

    config = CortexConfig(
        user_id="alex",
        data_dir="./demo_data",
    )

    with CortexEngine(config) as engine:
        # Simulate conversations
        simulate_conversations(engine)

        # Run consolidation
        demo_consolidation(engine)

        # Demonstrate recall
        demo_recall(engine)

        # Show profiles
        demo_profiles(engine)

        # Performance report
        print("\n" + engine.performance_report())

    print("\n\nDemo complete! Memory database saved to ./demo_data/")


if __name__ == "__main__":
    main()
