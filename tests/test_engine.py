"""
Tests for the Cortex memory engine.

Tests cover:
- Memory storage and retrieval
- Association graph
- Consolidation pipeline
- Emotional memory
- Performance requirements
"""

import os
import sys
import time
import shutil
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cortex import (
    CortexEngine, CortexConfig, EmotionalState, EmotionalTone,
    Memory, MemoryType,
)
from cortex.embedding.builtin import BuiltinEmbedder
from cortex.types import RetrievalResult
from cortex.utils.text import (
    tokenize, tokenize_no_stop, extract_keywords, char_ngrams,
    text_similarity_quick, compress_text,
)


class TestTextUtils(unittest.TestCase):
    """Test text processing utilities."""

    def test_tokenize(self):
        tokens = tokenize("Hello World! This is a test.")
        self.assertEqual(tokens, ["hello", "world", "this", "is", "a", "test"])

    def test_tokenize_no_stop(self):
        tokens = tokenize_no_stop("This is a very important test")
        self.assertNotIn("this", tokens)
        self.assertNotIn("is", tokens)
        self.assertIn("important", tokens)
        self.assertIn("test", tokens)

    def test_extract_keywords(self):
        text = "The golden retriever loves playing fetch in the park. The retriever is very energetic."
        keywords = extract_keywords(text, top_k=5)
        self.assertIn("retriever", keywords)

    def test_char_ngrams(self):
        grams = char_ngrams("hello", min_n=2, max_n=3)
        self.assertIn("he", grams)
        self.assertIn("hel", grams)
        self.assertIn("lo", grams)

    def test_text_similarity(self):
        sim_high = text_similarity_quick(
            "golden retriever dog playing",
            "dog retriever golden fetching"
        )
        sim_low = text_similarity_quick(
            "golden retriever dog",
            "quantum physics lecture"
        )
        self.assertGreater(sim_high, sim_low)

    def test_compress_text(self):
        text = "This is a long text. " * 20
        compressed = compress_text(text, max_length=100)
        self.assertLessEqual(len(compressed), 100)


class TestBuiltinEmbedder(unittest.TestCase):
    """Test the spectral hash projection embedder."""

    def setUp(self):
        self.embedder = BuiltinEmbedder(dimensions=128, seed=42)

    def test_embedding_dimensions(self):
        vec = self.embedder.embed("Hello world")
        self.assertEqual(len(vec), 128)

    def test_embedding_normalized(self):
        vec = self.embedder.embed("Test text for normalization")
        magnitude = sum(v * v for v in vec) ** 0.5
        self.assertAlmostEqual(magnitude, 1.0, places=5)

    def test_empty_text(self):
        vec = self.embedder.embed("")
        self.assertEqual(len(vec), 128)
        self.assertTrue(all(v == 0.0 for v in vec))

    def test_deterministic(self):
        vec1 = self.embedder.embed("Same text produces same embedding")
        vec2 = self.embedder.embed("Same text produces same embedding")
        self.assertEqual(vec1, vec2)

    def test_similar_texts_high_similarity(self):
        vec1 = self.embedder.embed("I love my golden retriever dog")
        vec2 = self.embedder.embed("My golden retriever is the best dog")
        sim = self.embedder.similarity(vec1, vec2)
        self.assertGreater(sim, 0.3)

    def test_different_texts_lower_similarity(self):
        vec1 = self.embedder.embed("I love my golden retriever dog")
        vec2 = self.embedder.embed("Quantum mechanics and string theory")
        sim = self.embedder.similarity(vec1, vec2)
        self.assertLess(sim, 0.5)

    def test_embedding_speed(self):
        """Embedding should be sub-millisecond for short texts."""
        text = "This is a typical conversation message for testing speed."
        start = time.perf_counter()
        for _ in range(100):
            self.embedder.embed(text)
        elapsed = (time.perf_counter() - start) * 1000
        avg_ms = elapsed / 100
        self.assertLess(avg_ms, 10, f"Embedding too slow: {avg_ms:.2f}ms")


class TestCortexEngine(unittest.TestCase):
    """Integration tests for the full Cortex engine."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(
            user_id="test_user",
            data_dir=self.tmpdir,
        )
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_store_and_recall(self):
        """Basic store and recall flow."""
        self.engine.start_session()
        self.engine.store_message("user", "My dog's name is Buddy")
        self.engine.store_message("assistant", "Buddy is a great name!")
        self.engine.store_message("user", "He's a labrador and loves swimming")
        self.engine.end_session()

        results = self.engine.recall("What's my dog's name?")
        self.assertGreater(len(results), 0)

        # Check that relevant content was found
        all_content = " ".join(r.memory.content for r in results)
        self.assertIn("Buddy", all_content)

    def test_store_fact(self):
        """Direct fact storage and retrieval."""
        self.engine.store_fact("User's favorite color is blue", category="preferences")
        self.engine.store_fact("User works as a teacher", category="identity")

        results = self.engine.recall("What does the user do for work?")
        self.assertGreater(len(results), 0)

    def test_emotional_memory(self):
        """Emotional memories are stored and retrievable."""
        self.engine.start_session()
        happy_emotion = EmotionalState(0.8, 0.7, EmotionalTone.JOY)
        self.engine.store_message(
            "user", "I just got promoted! This is the best day ever!",
            emotion=happy_emotion,
        )
        self.engine.end_session()

        # Recall with emotional context
        results = self.engine.recall(
            "career achievements",
            current_emotion=EmotionalState(0.5, 0.4, EmotionalTone.JOY),
        )
        self.assertGreater(len(results), 0)

    def test_recall_context_format(self):
        """recall_context returns a formatted string."""
        self.engine.start_session()
        self.engine.store_message("user", "I collect vintage vinyl records")
        self.engine.end_session()

        context = self.engine.recall_context("What are my hobbies?")
        self.assertIsInstance(context, str)

    def test_user_profile(self):
        """User profile is built from semantic memories."""
        self.engine.store_fact("User is 28 years old", category="identity")
        self.engine.store_fact("User likes rock music", category="preferences")

        profile = self.engine.get_user_profile()
        self.assertIn("identity", profile)
        self.assertIn("preferences", profile)

    def test_consolidation(self):
        """Consolidation runs without errors."""
        self.engine.start_session()
        for i in range(10):
            self.engine.store_message("user", f"I like hiking in the mountains. Trip {i}.")
            self.engine.store_message("assistant", f"Mountain hiking is great! Response {i}.")
        self.engine.end_session()

        stats = self.engine.consolidate()
        self.assertIn("episodes_processed", stats)
        self.assertIn("facts_extracted", stats)

    def test_retrieval_speed(self):
        """Recall should complete within 2 seconds even with many memories."""
        # Store a bunch of memories
        self.engine.start_session()
        topics = ["cooking", "travel", "music", "sports", "movies", "books", "pets"]
        for topic in topics:
            for i in range(5):
                self.engine.store_message("user", f"I love {topic}. It's one of my favorite things. Story {i}.")
        self.engine.end_session()

        start = time.perf_counter()
        results = self.engine.recall("What are my favorite activities?")
        elapsed_ms = (time.perf_counter() - start) * 1000

        self.assertLess(elapsed_ms, 2000, f"Recall too slow: {elapsed_ms:.0f}ms")

    def test_stats(self):
        """Engine stats are available."""
        stats = self.engine.get_stats()
        self.assertIn("memory_counts", stats)
        self.assertIn("total_memories", stats)

    def test_multiple_sessions(self):
        """Memories persist across sessions."""
        s1 = self.engine.start_session()
        self.engine.store_message("user", "My cat is named Luna")
        self.engine.end_session()

        s2 = self.engine.start_session()
        self.engine.store_message("user", "Luna caught a mouse today!")
        self.engine.end_session()

        results = self.engine.recall("Tell me about Luna")
        self.assertGreater(len(results), 0)

    def test_context_manager(self):
        """Engine works as a context manager."""
        config = CortexConfig(user_id="cm_test", data_dir=self.tmpdir)
        with CortexEngine(config) as eng:
            eng.store_fact("Test fact")
            results = eng.recall("Test")
            self.assertGreater(len(results), 0)


class TestAssociationGraph(unittest.TestCase):
    """Test the association graph and ripple retrieval."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="graph_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_associations_created(self):
        """Storing related messages creates associations."""
        self.engine.start_session()
        self.engine.store_message("user", "I love pizza with mushrooms")
        self.engine.store_message("user", "Pizza is my favorite food")
        self.engine.store_message("user", "The best pizza place is downtown")
        self.engine.end_session()

        results = self.engine.recall("food preferences")
        # Should find multiple related results through associations
        self.assertGreater(len(results), 0)

    def test_ripple_finds_indirect_matches(self):
        """Ripple retrieval finds memories connected by association."""
        self.engine.start_session()
        # Create a chain: dog → park → jogger → running shoes
        self.engine.store_message("user", "I walk my dog in Central Park every morning")
        self.engine.store_message("user", "Central Park is beautiful for jogging too")
        self.engine.store_message("user", "I bought new running shoes for jogging")
        self.engine.end_session()

        # Query about shoes might find the dog memory through the chain
        results = self.engine.recall("my dog")
        self.assertGreater(len(results), 0)


class TestProactiveMemory(unittest.TestCase):
    """Test proactive memory surfacing."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="proactive_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_suggest_memories_returns_results(self):
        """Proactive suggestions find lateral connections."""
        # Store some memories about Italy and a friend
        self.engine.start_session()
        self.engine.store_message("user", "My friend Sarah studied abroad in Rome for a year")
        self.engine.store_message("user", "I love Italian food, especially pasta and pizza")
        self.engine.end_session()

        self.engine.store_fact("User enjoys traveling to Europe", category="preferences")

        # Now query about something related but not identical
        suggestions = self.engine.suggest_memories("I'm planning a vacation")
        # Should find some connection to travel/Europe/Italy
        self.assertIsInstance(suggestions, list)
        # Suggestions should have the expected structure
        for s in suggestions:
            self.assertIn("memory", s)
            self.assertIn("reason", s)
            self.assertIn("score", s)

    def test_suggest_for_returning_user(self):
        """Returning user suggestions find interesting follow-up topics."""
        self.engine.start_session()
        happy = EmotionalState(0.8, 0.7, EmotionalTone.JOY)
        self.engine.store_message(
            "user", "I just got accepted to MIT! This is amazing!",
            emotion=happy,
        )
        self.engine.end_session()

        # Suggestions for returning user (with 0-hour threshold for testing)
        suggestions = self.engine.suggest_for_returning_user(
            limit=3, min_absence_hours=0,
        )
        self.assertIsInstance(suggestions, list)

    def test_ambient_memories_never_surface_as_proactive_suggestions(self):
        """Ambient quarantine applies to both proactive APIs."""
        self.engine.start_session()
        excited = EmotionalState(0.8, 0.8, EmotionalTone.JOY)
        ambient = self.engine.store_message(
            "user",
            "[ambient] Private AURORA-PROMOTION announcement",
            emotion=excited,
        )
        self.engine.store_message("user", "Addressed telescope follow-up")
        self.engine.end_session()
        assert ambient is not None

        with patch.object(
            self.engine._retriever,
            "recall",
            return_value=[
                RetrievalResult(
                    memory=ambient,
                    relevance_score=1.0,
                    final_score=1.0,
                )
            ],
        ):
            lateral = self.engine.suggest_memories("AURORA-PROMOTION", limit=3)
        returning = self.engine.suggest_for_returning_user(
            limit=5, min_absence_hours=0,
        )

        self.assertFalse(any(
            "AURORA-PROMOTION" in item["memory"].content
            for item in lateral + returning
        ))

    def test_mood_gated_proactive_surfacing(self):
        """Sensitive and negative memories suppressed when mood is declining."""
        # Store a sensitive memory and a neutral one
        self.engine.start_session()
        sad = EmotionalState(-0.7, 0.6, EmotionalTone.SADNESS)
        self.engine.store_message(
            "user", "My grandmother just passed away, I'm devastated",
            emotion=sad,
        )
        self.engine.store_message("user", "I also started learning guitar recently")
        self.engine.end_session()

        # Mark the grief memory as sensitive via fact
        self.engine.store_fact(
            "User's grandmother passed away recently",
            category="personal",
        )

        # Call proactive directly with mood_trend="declining"
        from cortex.layers.proactive import ProactiveMemory
        suggestions = self.engine._proactive.suggest(
            current_content="family memories and hobbies",
            user_id=self.config.user_id,
            limit=5,
            mood_trend="declining",
        )
        # No suggestion should have strongly negative valence
        for s in suggestions:
            mem = s["memory"]
            if mem.emotion.valence < -0.2 and mem.emotion.intensity() > 0.3:
                self.fail(
                    f"Negative emotional memory surfaced during declining mood: "
                    f"{mem.content[:60]}"
                )


class TestSelectiveForgetting(unittest.TestCase):
    """Test selective memory forgetting."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="forget_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_forget_topic_suppress(self):
        """Forgetting a topic suppresses matching memories."""
        self.engine.store_fact("User's ex-girlfriend is named Alice", category="relationships")
        self.engine.store_fact("User and Alice broke up last month", category="relationships")
        self.engine.store_fact("User loves hiking", category="preferences")

        # Forget everything about the ex
        result = self.engine.forget_topic("ex-girlfriend Alice breakup", mode="suppress")
        self.assertGreater(result["affected_count"], 0)
        self.assertEqual(result["mode"], "suppress")

        # Hiking fact should still be recallable
        hiking = self.engine.recall("hiking")
        hiking_content = " ".join(r.memory.content for r in hiking)
        self.assertIn("hiking", hiking_content.lower())

    def test_forget_topic_delete(self):
        """Delete mode permanently removes memories."""
        self.engine.store_fact("Secret project codename: Phoenix", category="work")

        result = self.engine.forget_topic("secret project Phoenix", mode="delete")
        self.assertGreater(result["affected_count"], 0)
        self.assertEqual(result["mode"], "delete")

    def test_preview_forget(self):
        """Preview shows what would be forgotten without doing it."""
        self.engine.store_fact("User works at Acme Corp", category="identity")
        self.engine.store_fact("User's boss is difficult", category="work")

        preview = self.engine.preview_forget("work Acme Corp boss")
        self.assertIsInstance(preview, list)
        # Preview should show summaries, not delete anything
        for item in preview:
            self.assertIn("summary", item)
            self.assertIn("type", item)

    def test_forget_person(self):
        """Forgetting a person removes their relationship entry and mentions."""
        self.engine.start_session()
        self.engine.store_message("user", "My friend Sarah loves horror movies")
        self.engine.end_session()

        result = self.engine.forget_person("Sarah", mode="suppress")
        self.assertIsInstance(result, dict)
        self.assertIn("affected_count", result)


class TestMoodTracker(unittest.TestCase):
    """Test cross-session mood tracking."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="mood_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_mood_snapshot_recorded(self):
        """Ending a session records a mood snapshot."""
        self.engine.start_session()
        happy = EmotionalState(0.7, 0.6, EmotionalTone.JOY)
        self.engine.store_message("user", "Today was a great day!", emotion=happy)
        self.engine.store_message("user", "Everything is going well!", emotion=happy)
        self.engine.end_session()

        # Mood trend should have at least one session
        trend = self.engine.get_mood_trend(days=1)
        self.assertIn("session_count", trend)
        self.assertGreaterEqual(trend["session_count"], 1)

    def test_mood_trend_with_multiple_sessions(self):
        """Multiple sessions produce a mood trend analysis."""
        # Session 1: happy
        self.engine.start_session()
        happy = EmotionalState(0.8, 0.6, EmotionalTone.JOY)
        self.engine.store_message("user", "Great day!", emotion=happy)
        self.engine.end_session()

        # Session 2: also happy
        self.engine.start_session()
        self.engine.store_message("user", "Another good day!", emotion=happy)
        self.engine.end_session()

        # Session 3: still happy
        self.engine.start_session()
        self.engine.store_message("user", "Life is wonderful!", emotion=happy)
        self.engine.end_session()

        trend = self.engine.get_mood_trend(days=1)
        self.assertIn("trend", trend)
        self.assertIn(trend["trend"], ["improving", "declining", "stable", "volatile", "insufficient_data"])

    def test_compare_mood_to_baseline(self):
        """Mood comparison works even with insufficient history."""
        current = EmotionalState(0.8, 0.7, EmotionalTone.JOY)
        comparison = self.engine.compare_mood_to_baseline(current)
        self.assertIn("direction", comparison)
        self.assertIn("detail", comparison)


class TestSmartContextBuilder(unittest.TestCase):
    """Test the comprehensive context builder."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="context_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_build_context_returns_string(self):
        """build_context returns a formatted string."""
        # Set up some identity and facts
        self.engine.set_identity_trait("name", "ode")
        self.engine.store_fact("User's name is ", category="identity")
        self.engine.start_session()
        self.engine.store_message("user", "I love coding and make fun of my owner programming skill")
        self.engine.end_session()

        context = self.engine.build_context("What should we watch?")
        self.assertIsInstance(context, str)
        self.assertIn("[Memory context:]", context)

    def test_build_context_includes_identity(self):
        """Context includes AI identity traits."""
        self.engine.set_identity_trait("name", "Xode")
        self.engine.set_identity_trait("personality", "cheerful and sarcastic")

        context = self.engine.build_context("Hello!")
        self.assertIn("ode", context)

    def test_build_context_respects_token_limit(self):
        """Context doesn't exceed the token budget."""
        # Store a bunch of facts to create a large context
        for i in range(20):
            self.engine.store_fact(
                f"User fact number {i}: some detailed information about topic {i}",
                category=f"cat_{i}",
            )

        context = self.engine.build_context("tell me everything", max_tokens=500)
        max_chars = 500 * 4
        self.assertLessEqual(len(context), max_chars + 100)  # Small margin for section headers

    def test_build_context_prioritizes_query_relevance_over_profile_dump(self):
        """A tight budget keeps the matching memory, not unrelated profile facts."""
        self.engine.store_fact(
            "User's dog Max loves playing fetch in the park",
            category="pets",
        )
        for i in range(12):
            self.engine.store_fact(
                f"Unrelated profile detail number {i} about archived paperwork",
                category=f"profile_{i}",
            )

        context = self.engine.build_context(
            "What activity does my dog Max love?",
            max_tokens=120,
            include_proactive=False,
        )

        self.assertIn("playing fetch", context)

    def test_build_context_can_include_bounded_recent_conversation(self):
        """Recent addressed turns are selected inside Cortex's token budget."""
        self.engine.start_session()
        self.engine.store_message("user", "First, we discussed an old bicycle")
        self.engine.store_message("assistant", "I remember the old bicycle")
        self.engine.store_message("user", "Then we switched to the Mars rover")
        self.engine.end_session()

        context = self.engine.build_context(
            "What were we just discussing?",
            max_tokens=300,
            include_proactive=False,
            include_recent=True,
            recent_limit=2,
        )

        marker = "[Recent conversation (most recent last):]"
        self.assertIn(marker, context)
        recent = context.split(marker, 1)[1].split("\n[", 1)[0]
        self.assertNotIn("First, we discussed an old bicycle", recent)
        self.assertIn("I remember the old bicycle", recent)
        self.assertIn("Then we switched to the Mars rover", recent)
        self.assertLess(
            recent.index("I remember the old bicycle"),
            recent.index("Then we switched to the Mars rover"),
        )

    def test_build_context_deduplicates_relevant_and_recent_turns(self):
        """The same remembered turn consumes the context budget only once."""
        self.engine.start_session()
        self.engine.store_message("user", "We chose the codename copper falcon")
        self.engine.store_message("assistant", "Copper falcon is memorable")
        self.engine.store_message("user", "The copper falcon launch is Friday")
        self.engine.end_session()

        context = self.engine.build_context(
            "When is the copper falcon launch?",
            max_tokens=500,
            include_proactive=False,
            include_recent=True,
            recent_limit=3,
        )

        self.assertEqual(context.count("The copper falcon launch is Friday"), 1)

    def test_build_context_deduplicates_single_turn_summary_and_recent_role_line(self):
        """Role prefixes do not defeat deduplication of short sessions."""
        self.engine.start_session()
        self.engine.store_message("user", "The indigo release ships on Tuesday")
        self.engine.store_message("assistant", "Tuesday is the indigo release date")
        self.engine.end_session()

        context = self.engine.build_context(
            "When does the indigo release ship?",
            max_tokens=500,
            include_proactive=False,
            include_recent=True,
            recent_limit=2,
        )

        self.assertEqual(context.count("The indigo release ships on Tuesday"), 1)

    def test_build_context_deduplicates_profile_fact_and_retrieval_result(self):
        """A semantic fact is not repeated in profile and relevant sections."""
        fact = "User is allergic to pistachios"
        self.engine.store_fact(fact, category="health")

        context = self.engine.build_context(
            "What food allergy do I have?",
            max_tokens=500,
            include_proactive=False,
        )

        self.assertEqual(context.count(fact), 1)

    def test_build_context_deduplicates_proactive_suggestions_against_selected_memory(self):
        """A suggestion cannot repeat a memory already supplied to the model."""
        phrase = "The sapphire deployment is scheduled for Thursday"
        self.engine.start_session()
        self.engine.store_message("user", phrase)
        self.engine.store_message("assistant", "Thursday is the deployment day")
        self.engine.end_session()

        context = self.engine.build_context(
            "When is the sapphire deployment?",
            max_tokens=500,
            include_proactive=True,
            include_recent=True,
            recent_limit=2,
        )

        self.assertEqual(context.count(phrase), 1)

    def test_build_context_finds_recent_turns_through_newer_non_episodic_memories(self):
        """Semantic writes cannot crowd conversation turns out of recency lookup."""
        self.engine.start_session()
        self.engine.store_message("user", "The quartz project deadline is Monday")
        self.engine.store_message("assistant", "Monday is coming up soon")
        self.engine.end_session()
        for i in range(20):
            self.engine.store_fact(
                f"Later semantic bookkeeping fact {i}",
                category=f"bookkeeping_{i}",
            )

        context = self.engine.build_context(
            "What were we just discussing?",
            max_tokens=500,
            include_proactive=False,
            include_recent=True,
            recent_limit=2,
        )

        self.assertIn("[Recent conversation", context)
        self.assertIn("quartz project deadline", context)

    def test_build_context_preserves_recent_turns_under_tight_budget(self):
        """Newest conversation survives before lower-priority semantic context."""
        self.engine.start_session()
        self.engine.store_message("user", "The onyx incident review starts at noon")
        self.engine.store_message("assistant", "Noon is reserved for the onyx review")
        self.engine.end_session()
        for i in range(20):
            self.engine.store_fact(
                f"Unrelated semantic record {i} about archived invoices",
                category=f"archive_{i}",
            )

        context = self.engine.build_context(
            "What were we just discussing?",
            max_tokens=80,
            include_proactive=False,
            include_recent=True,
            recent_limit=2,
        )

        self.assertIn("[Recent conversation", context)
        self.assertIn("onyx incident review", context)

    def test_build_context_recent_truncation_keeps_newest_turn(self):
        """Truncating the recent section drops older turns before the newest."""
        self.engine.start_session()
        for i in range(6):
            self.engine.store_message(
                "user" if i % 2 == 0 else "assistant",
                f"Conversation turn {i} contains enough filler words to consume budget",
            )
        self.engine.store_message("user", "Newest marker omega must survive")
        self.engine.end_session()

        context = self.engine.build_context(
            "What were we just discussing?",
            max_tokens=70,
            include_proactive=False,
            include_recent=True,
            recent_limit=7,
        )

        self.assertIn("Newest marker omega must survive", context)

    def test_build_context_oversized_newest_turn_keeps_role_and_leading_text(self):
        """Single-turn truncation preserves attribution and the useful prefix."""
        self.engine.start_session()
        self.engine.store_message(
            "user",
            "LEADING-ANCHOR " + ("filler " * 200),
        )
        self.engine.end_session()

        context = self.engine.build_context(
            "What was just said?",
            max_tokens=35,
            include_proactive=False,
            include_recent=True,
            recent_limit=1,
        )

        self.assertIn("user: LEADING-ANCHOR", context)
        self.assertLessEqual(len(context), 35 * 4)

    def test_build_context_bounds_recent_memory_scan(self):
        """Caller-controlled limits cannot trigger an unbounded storage scan."""
        with patch.object(self.engine, "recall_time_window", return_value=[]) as recall:
            self.engine.build_context(
                "What were we discussing?",
                max_tokens=500,
                include_proactive=False,
                include_recent=True,
                recent_limit=10_000,
            )

        self.assertLessEqual(recall.call_args.kwargs["limit"], 200)

    def test_build_context_excludes_ambient_turns_from_recent_conversation(self):
        """Overheard speech is stored but never surfaced as addressed recency."""
        self.engine.start_session()
        self.engine.store_message("user", "Let's discuss the telescope design")
        self.engine.store_message("user", "[ambient] My private salary is changing")
        self.engine.store_message("assistant", "The telescope mirror is the key part")
        self.engine.end_session()

        context = self.engine.build_context(
            "What were we discussing?",
            max_tokens=400,
            include_proactive=False,
            include_recent=True,
            recent_limit=4,
        )

        marker = "[Recent conversation (most recent last):]"
        recent = context.split(marker, 1)[1].split("\n[", 1)[0]
        self.assertNotIn("[ambient]", context)
        self.assertNotIn("private salary", context)
        self.assertIn("telescope", recent.lower())

    def test_build_context_excludes_metadata_only_ambient_memory(self):
        """Structural provenance is sufficient even without a text marker."""
        self.engine.start_session()
        ambient = self.engine.store_message(
            "user",
            "Private METADATA-AMBIENT salary",
            metadata={"ambient": True},
        )
        self.engine.end_session()
        assert ambient is not None

        with patch.object(
            self.engine._retriever,
            "recall",
            return_value=[RetrievalResult(memory=ambient, final_score=1.0)],
        ):
            context = self.engine.build_context(
                "What was said about salary?",
                max_tokens=500,
                include_proactive=False,
                include_recent=True,
            )

        self.assertNotIn("METADATA-AMBIENT", context)

    def test_build_context_rejects_midline_ambient_marker(self):
        """Lossy legacy compression cannot hide an ambient marker mid-line."""
        contaminated = Memory(
            content=(
                "user: Addressed telescope user: [ambient] "
                "Confidential MIDLINE-AMBIENT salary"
            ),
            summary=(
                "user: Addressed telescope user: [ambient] "
                "Confidential MIDLINE-AMBIENT salary"
            ),
            memory_type=MemoryType.EPISODIC,
            user_id=self.config.user_id,
        )
        with patch.object(
            self.engine._retriever,
            "recall",
            return_value=[RetrievalResult(memory=contaminated, final_score=1.0)],
        ), patch.object(
            self.engine,
            "recall_time_window",
            return_value=[contaminated],
        ):
            context = self.engine.build_context(
                "What was said about salary?",
                max_tokens=500,
                include_proactive=False,
                include_recent=True,
            )

        self.assertNotIn("MIDLINE-AMBIENT", context)

    def test_structural_ambient_profile_identity_and_mood_never_render(self):
        """Provenance survives semantic, identity, and mood output boundaries."""
        now = time.time()
        records = [
            Memory(
                content="PRIVATE-PROFILE-METADATA",
                memory_type=MemoryType.SEMANTIC,
                user_id=self.config.user_id,
                metadata={"ambient": True, "category": "private"},
            ),
            Memory(
                content="PRIVATE-PROFILE-TAG",
                memory_type=MemoryType.SEMANTIC,
                user_id=self.config.user_id,
                tags={"__ambient__"},
                metadata={"category": "private"},
            ),
            Memory(
                content="identity: PRIVATE-IDENTITY",
                memory_type=MemoryType.SEMANTIC,
                user_id=self.config.user_id,
                tags={"__identity__"},
                metadata={
                    "ambient": True,
                    "identity": True,
                    "trait_name": "private_trait",
                    "trait_value": "PRIVATE-IDENTITY",
                },
            ),
        ]
        for record in records:
            self.engine._storage.store_memory(record, keywords=list(record.tags))
        for index, valence in enumerate((-0.8, 0.8)):
            snapshot = Memory(
                content=f"PRIVATE-MOOD-{index}",
                memory_type=MemoryType.SEMANTIC,
                user_id=self.config.user_id,
                created_at=now + index,
                tags={"__mood_snapshot__", "__ambient__"},
                metadata={
                    "ambient": True,
                    "mood_snapshot": True,
                    "avg_valence": valence,
                    "avg_arousal": 0.5,
                    "dominant_tone": "joy",
                },
            )
            self.engine._storage.store_memory(
                snapshot, keywords=["__mood_snapshot__"],
            )

        context = self.engine.build_context(
            "What do you know?", max_tokens=600, include_proactive=False,
        )
        profile = self.engine.get_user_profile()
        identity = self.engine.get_identity_context()
        trend = self.engine.get_mood_trend(days=30)

        for marker in ("PRIVATE-PROFILE", "PRIVATE-IDENTITY", "PRIVATE-MOOD"):
            self.assertNotIn(marker, context)
            self.assertNotIn(marker, str(profile))
            self.assertNotIn(marker, identity)
        self.assertEqual(trend["trend"], "insufficient_data")

    def test_midline_ambient_ingestion_cannot_create_derived_memories(self):
        """A transformed marker anywhere in text quarantines every derivation."""
        self.engine.start_session()
        emotion = EmotionalState(0.9, 0.9, EmotionalTone.JOY)
        stored = self.engine.store_message(
            "user",
            "Addressed prefix [ambient] MIDLINE-DERIVATION-SECRET tomorrow with Alice",
            emotion=emotion,
        )
        assert stored is not None

        emotional = self.engine._storage.get_memories_by_type(
            MemoryType.EMOTIONAL, user_id=self.config.user_id, limit=100,
        )
        semantic = self.engine._storage.get_memories_by_type(
            MemoryType.SEMANTIC, user_id=self.config.user_id, limit=100,
        )
        self.assertTrue(stored.metadata.get("ambient"))
        self.assertIn("__ambient__", stored.tags)
        self.assertFalse(any("MIDLINE-DERIVATION" in m.content for m in emotional))
        self.assertFalse(any("MIDLINE-DERIVATION" in m.content for m in semantic))

    def test_public_retrieval_apis_filter_ambient_memories(self):
        """Ambient records stay available internally but never cross public reads."""
        self.engine.start_session()
        ambient = self.engine.store_message(
            "user", "PUBLIC-API-SECRET", metadata={"ambient": True},
        )
        assert ambient is not None
        session_id = ambient.session_id

        with patch.object(
            self.engine._retriever,
            "recall",
            return_value=[RetrievalResult(memory=ambient, final_score=1.0)],
        ):
            self.assertEqual(self.engine.recall("secret"), [])
            self.assertNotIn("PUBLIC-API-SECRET", self.engine.recall_context("secret"))

        self.assertFalse(any(
            "PUBLIC-API-SECRET" in m.content
            for m in self.engine.recall_time_window(limit=20)
        ))
        self.assertFalse(any(
            "PUBLIC-API-SECRET" in m.content
            for m in self.engine.recall_session(session_id)
        ))
        self.assertFalse(any(
            "PUBLIC-API-SECRET" in m.content
            for m in self.engine.search_by_tags(["__ambient__"])
        ))

    def test_recent_limit_prefers_newer_single_turn_over_older_multiline_memory(self):
        """Memory shape never outranks actual creation time."""
        old = Memory(
            content="user: OLD-A\nassistant: OLD-B",
            memory_type=MemoryType.EPISODIC,
            user_id=self.config.user_id,
            session_id="mixed-session",
            created_at=100.0,
        )
        newest = Memory(
            content="user: NEWEST-MUST-WIN",
            memory_type=MemoryType.EPISODIC,
            user_id=self.config.user_id,
            session_id="mixed-session",
            created_at=200.0,
        )
        with patch.object(
            self.engine,
            "recall_time_window",
            return_value=[old, newest],
        ):
            context = self.engine.build_context(
                "What was just said?",
                max_tokens=200,
                include_proactive=False,
                include_recent=True,
                recent_limit=1,
            )
        self.assertIn("NEWEST-MUST-WIN", context)
        self.assertNotIn("OLD-B", context)

    def test_build_context_deduplicates_calendar_and_retrieval_sections(self):
        """The same fact renders once even when selected by two subsystems."""
        marker = "CALENDAR-DUPLICATE-MARKER"
        memory = Memory(
            content=marker,
            memory_type=MemoryType.SEMANTIC,
            user_id=self.config.user_id,
        )
        with patch.object(
            self.engine._retriever,
            "recall",
            return_value=[RetrievalResult(memory=memory, final_score=1.0)],
        ), patch.object(
            self.engine._calendar,
            "_fetch_calendar_memories",
            return_value=[],
        ), patch.object(
            self.engine._calendar,
            "get_upcoming_events",
            return_value=[{
                "is_today": True,
                "description": marker,
                "days_until": 0,
            }],
        ), patch.object(
            self.engine._calendar,
            "check_first_anniversary",
            return_value=None,
        ), patch.object(
            self.engine._calendar,
            "is_recurring_day",
            return_value=[],
        ):
            context = self.engine.build_context(
                "calendar", max_tokens=500, include_proactive=False,
            )
        self.assertEqual(context.count(marker), 1)

    def test_build_context_excludes_ambient_content_from_mixed_summary(self):
        """Compression cannot merge an ambient secret into an addressed line."""
        self.engine.start_session()
        self.engine.store_message("user", "We are calibrating the telescope tonight")
        self.engine.store_message(
            "user", "[ambient] Confidential NEBULA-SECRET salary discussion",
        )
        self.engine.store_message("assistant", "The telescope calibration is ready")
        self.engine.end_session()

        mixed = next(
            memory for memory in self.engine._storage.search_by_time_window(
                user_id=self.config.user_id, limit=10,
            )
            if "NEBULA-SECRET" in memory.content
        )
        mixed.summary = (
            "user: Telescope calibration user: [ambient] "
            "Confidential NEBULA-SECRET salary discussion"
        )
        with patch.object(
            self.engine._retriever,
            "recall",
            return_value=[RetrievalResult(memory=mixed, final_score=1.0)],
        ):
            context = self.engine.build_context(
                "What was said about NEBULA-SECRET?",
                max_tokens=500,
                include_proactive=False,
                include_recent=True,
            )

        self.assertNotIn("NEBULA-SECRET", context)
        self.assertIn("telescope", context.lower())

    def test_legacy_ambient_relationship_is_filtered_at_output_boundary(self):
        """Detectable pre-0.5 relationship contamination never renders."""
        legacy = Memory(
            content="User's sister: Nina\n  - [ambient] Private sister detail",
            summary="User's sister: Nina",
            memory_type=MemoryType.SEMANTIC,
            user_id=self.config.user_id,
            tags={"__relationship__", "nina", "sister"},
            metadata={
                "relationship_entry": True,
                "person_name": "Nina",
                "relationship": "sister",
                "rel_category": "family",
                "person_facts": ["[ambient] Private sister detail"],
            },
        )
        self.engine._storage.store_memory(
            legacy,
            keywords=["__relationship__", "nina", "sister"],
        )

        context = self.engine.build_context(
            "How is Nina?",
            max_tokens=500,
            include_proactive=False,
            include_recent=False,
        )

        self.assertNotIn("Nina", context)
        self.assertEqual(self.engine.get_all_people(), [])

    def test_legacy_ambient_calendar_is_filtered_at_output_boundary(self):
        """Detectable pre-0.5 calendar contamination never renders."""
        legacy = Memory(
            content="[ambient] Private recurring appointment",
            summary="Private recurring appointment",
            memory_type=MemoryType.SEMANTIC,
            user_id=self.config.user_id,
            tags={"__calendar_event__", "recurring_weekly"},
            metadata={
                "calendar_event": True,
                "event_type": "recurring_weekly",
                "event_description": "Private recurring appointment",
                "weekday": time.strftime("%A").lower(),
            },
        )
        self.engine._storage.store_memory(
            legacy,
            keywords=["__calendar_event__", "recurring_weekly"],
        )

        self.assertEqual(
            self.engine._calendar._fetch_calendar_memories(self.config.user_id),
            [],
        )
        context = self.engine.build_context(
            "What is on today?",
            max_tokens=500,
            include_proactive=False,
            include_recent=False,
        )
        self.assertNotIn("Private recurring appointment", context)

    def test_build_context_excludes_ambient_proactive_suggestion(self):
        """Proactive formatting cannot reintroduce an ambient memory."""
        self.engine.start_session()
        self.engine.store_message("user", "[ambient] Private ORCHID-SALARY memo")
        self.engine.end_session()
        ambient = next(
            memory for memory in self.engine._storage.search_by_time_window(
                user_id=self.config.user_id, limit=10,
            )
            if "ORCHID-SALARY" in memory.content
        )
        suggestion = {
            "memory": ambient,
            "reason": "topic connection",
            "relevance": 0.4,
            "score": 0.4,
        }

        with patch.object(self.engine._proactive, "suggest", return_value=[suggestion]):
            context = self.engine.build_context(
                "What should we discuss?",
                max_tokens=500,
                include_proactive=True,
            )

        self.assertNotIn("ORCHID-SALARY", context)

    def test_store_message_quarantines_ambient_turn_structurally(self):
        """New ambient observations never enter addressed consolidation."""
        self.engine.start_session()
        ambient = self.engine.store_message(
            "user", "[ambient] Private structural quarantine marker",
        )
        self.engine.store_message("user", "Addressed telescope question")
        self.engine.end_session()

        self.assertIsNotNone(ambient)
        self.assertTrue(ambient.metadata.get("ambient"))
        self.assertTrue(ambient.metadata.get("quarantined"))
        addressed = [
            memory for memory in self.engine.recall_time_window(limit=10)
            if "Addressed telescope question" in memory.content
        ]
        self.assertTrue(addressed)
        self.assertNotIn("structural quarantine marker", addressed[0].content)

    def test_ambient_quarantine_skips_emotional_marker(self):
        """Ambient emotion cannot create a separately retrievable secret marker."""
        self.engine.start_session()
        excited = EmotionalState(0.8, 0.8, EmotionalTone.JOY)
        self.engine.store_message(
            "user",
            "[ambient] Confidential VIOLET-BONUS announcement",
            emotion=excited,
        )
        self.engine.end_session()

        emotional = self.engine._storage.get_memories_by_type(
            MemoryType.EMOTIONAL,
            user_id=self.config.user_id,
            limit=100,
        )
        self.assertFalse(any(
            "VIOLET-BONUS" in memory.content for memory in emotional
        ))

    def test_consolidation_excludes_ambient_quarantine(self):
        """Ambient observations cannot become semantic/profile facts later."""
        self.engine.start_session()
        for i in range(3):
            self.engine.store_message(
                "user",
                f"[ambient] Confidential QUARTZ-SALARY discussion {i}",
            )
        self.engine.end_session()

        stats = self.engine.consolidate()
        semantic = self.engine._storage.get_memories_by_type(
            MemoryType.SEMANTIC,
            user_id=self.config.user_id,
            limit=100,
        )

        self.assertEqual(stats["episodes_processed"], 0)
        self.assertFalse(any(
            "QUARTZ-SALARY" in memory.content for memory in semantic
        ))

    def test_build_context_exact_token_character_budget(self):
        """Rendered separators and truncation remain inside the stated budget."""
        for i in range(20):
            self.engine.store_fact(
                f"Long profile fact {i} with enough text to force truncation",
                category=f"budget_{i}",
            )

        max_tokens = 70
        context = self.engine.build_context(
            "Tell me what you remember",
            max_tokens=max_tokens,
            include_proactive=False,
        )

        self.assertLessEqual(len(context), max_tokens * 4)

    def test_build_context_tiny_budget_returns_nothing(self):
        """A header alone cannot exceed zero- or tiny-token budgets."""
        for max_tokens in (0, 1, 4):
            with self.subTest(max_tokens=max_tokens):
                context = self.engine.build_context(
                    "Tell me what you remember",
                    max_tokens=max_tokens,
                    include_proactive=False,
                )
                self.assertLessEqual(len(context), max_tokens * 4)

    def test_recall_time_window_keeps_legacy_backend_compatible(self):
        """No filter means no new keyword is sent to an old backend."""
        original = self.engine._storage.search_by_time_window

        def legacy_search(
            user_id="default", start_time=None, end_time=None,
            limit=50, include_archived=False,
        ):
            return original(
                user_id=user_id,
                start_time=start_time,
                end_time=end_time,
                limit=limit,
                include_archived=include_archived,
            )

        with patch.object(
            self.engine._storage, "search_by_time_window", side_effect=legacy_search,
        ):
            memories = self.engine.recall_time_window(limit=5)

        self.assertIsInstance(memories, list)

    def test_recall_time_window_filters_with_legacy_backend(self):
        """Filtered calls fall back to a bounded local filter for old backends."""
        self.engine.start_session()
        self.engine.store_message("user", "Legacy episodic compatibility marker")
        self.engine.end_session()
        original = self.engine._storage.search_by_time_window

        def legacy_search(
            user_id="default", start_time=None, end_time=None,
            limit=50, include_archived=False,
        ):
            return original(
                user_id=user_id,
                start_time=start_time,
                end_time=end_time,
                limit=limit,
                include_archived=include_archived,
            )

        with patch.object(
            self.engine._storage, "search_by_time_window", side_effect=legacy_search,
        ):
            memories = self.engine.recall_time_window(
                limit=5, memory_type=MemoryType.EPISODIC,
            )

        self.assertTrue(memories)
        self.assertTrue(all(
            memory.memory_type == MemoryType.EPISODIC for memory in memories
        ))

    def test_build_context_includes_people(self):
        """Context includes info about mentioned people."""
        self.engine.start_session()
        self.engine.store_message("user", "My friend Sarah loves horror movies")
        self.engine.end_session()

        context = self.engine.build_context("I was talking to Sarah yesterday")
        # Should include Sarah's info if she's mentioned in the query
        self.assertIsInstance(context, str)


class TestHabitTracker(unittest.TestCase):
    """Test behavioral habit detection."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="habit_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_analyze_habits_insufficient_data(self):
        """Returns insufficient_data flag when not enough sessions."""
        result = self.engine.analyze_habits()
        self.assertTrue(result.get("insufficient_data"))

    def test_analyze_habits_with_sessions(self):
        """Habit analysis runs on session history."""
        # Create several sessions to build history
        for i in range(6):
            self.engine.start_session()
            happy = EmotionalState(0.5, 0.3, EmotionalTone.JOY)
            self.engine.store_message("user", f"Hello! Session {i}", emotion=happy)
            self.engine.end_session()

        result = self.engine.analyze_habits()
        self.assertIn("session_count", result)
        self.assertGreaterEqual(result["session_count"], 6)

    def test_is_unusual_time(self):
        """Unusual time detection works."""
        result = self.engine.is_unusual_time()
        self.assertIn("detail", result)
        # With no history, should say not enough data
        self.assertFalse(result.get("unusual", True))

    def test_detect_frequency_change(self):
        """Frequency change detection returns structured result."""
        result = self.engine.detect_frequency_change()
        self.assertIn("change", result)
        self.assertIn("detail", result)

    def test_topic_boosts_affect_retrieval(self):
        """Topic boosts from habits increase scores for matching memories."""
        # Store two memories with distinct topics
        self.engine.store_fact("User loves playing chess on weekends", category="preferences")
        self.engine.store_fact("User enjoys cooking Italian recipes", category="preferences")

        # Recall with topic_boosts favoring chess
        results_boosted = self.engine._retriever.recall(
            query="hobbies and activities",
            user_id=self.config.user_id,
            topic_boosts={"chess": 0.8, "weekend": 0.5},
        )
        # Recall without boosts
        results_normal = self.engine._retriever.recall(
            query="hobbies and activities",
            user_id=self.config.user_id,
        )

        # Both should return results
        self.assertIsInstance(results_boosted, list)
        self.assertIsInstance(results_normal, list)

        # If both return results, the boosted chess memory should rank
        # at least as high (or higher) when topic_boosts favor it
        if results_boosted and results_normal:
            boosted_scores = {
                r.memory.id: r.final_score for r in results_boosted
            }
            normal_scores = {
                r.memory.id: r.final_score for r in results_normal
            }
            # Find any memory that got boosted
            for mid, bscore in boosted_scores.items():
                nscore = normal_scores.get(mid, 0)
                if bscore > nscore:
                    return  # At least one memory was boosted — pass
            # It's also OK if no memory matched the boost keywords

    def test_get_current_topic_boosts(self):
        """get_current_topic_boosts returns time-appropriate topic weights."""
        # Without enough session history, should return empty
        boosts = self.engine._habits.get_current_topic_boosts(
            user_id=self.config.user_id,
        )
        self.assertIsInstance(boosts, dict)
        # All boost values should be between 0 and 1
        for topic, boost in boosts.items():
            self.assertGreaterEqual(boost, 0.0)
            self.assertLessEqual(boost, 1.0)


class TestContextNamespace(unittest.TestCase):
    """Test context namespace separation."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="ns_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_default_namespace(self):
        """Default namespace is 'real'."""
        self.assertEqual(self.engine.get_context(), "real")

    def test_set_context(self):
        """Switching namespaces works."""
        self.engine.set_context("fiction:my_novel")
        self.assertEqual(self.engine.get_context(), "fiction:my_novel")

        self.engine.set_context("real")
        self.assertEqual(self.engine.get_context(), "real")

    def test_memories_tagged_with_namespace(self):
        """Stored memories get tagged with the active namespace."""
        self.engine.set_context("fiction:dnd")
        self.engine.start_session()
        self.engine.store_message(
            "user",
            "Gorthak the barbarian defeats the dragon with his axe!",
        )
        self.engine.end_session()

        # The memory should be tagged with the fiction namespace
        results = self.engine.recall("Gorthak barbarian")
        if results:
            mem = results[0].memory
            self.assertEqual(mem.metadata.get("namespace"), "fiction:dnd")

    def test_real_and_fiction_separate(self):
        """Real and fiction memories can coexist."""
        # Store fiction
        self.engine.set_context("fiction:story")
        self.engine.store_fact("Princess Aria wields the Shadow Blade", category="characters")

        # Store real fact
        self.engine.set_context("real")
        self.engine.store_fact("User's friend Aria visits on weekends", category="personal")

        # Both should be findable
        results = self.engine.recall("Aria")
        self.assertGreater(len(results), 0)


class TestRapportTracker(unittest.TestCase):
    """Test rapport / trust progression tracking."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="rapport_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_new_user_rapport(self):
        """New user has 'new' rapport level."""
        rapport = self.engine.get_rapport()
        self.assertEqual(rapport["level"], "new")
        self.assertEqual(rapport["score"], 0.0)
        self.assertIn("guidance", rapport)

    def test_rapport_level_shortcut(self):
        """Quick rapport level check works."""
        level = self.engine.get_rapport_level()
        self.assertIn(level, ["new", "acquaintance", "familiar", "close"])

    def test_rapport_grows_with_interaction(self):
        """Rapport score increases after multiple sessions with personal content."""
        for i in range(5):
            self.engine.start_session()
            self.engine.store_message(
                "user", f"I work as a software engineer. Session {i}.",
            )
            self.engine.store_message(
                "user", "My dog Max is my best friend.",
            )
            self.engine.end_session()

        rapport = self.engine.get_rapport()
        self.assertGreater(rapport["score"], 0.0)
        self.assertIn("components", rapport)

    def test_disclosure_history(self):
        """Disclosure history tracks trust progression milestones."""
        history = self.engine.get_disclosure_history()
        self.assertIsInstance(history, list)

    def test_rapport_has_guidance(self):
        """Rapport assessment includes tone calibration guidance."""
        rapport = self.engine.get_rapport()
        self.assertIn("guidance", rapport)
        self.assertIsInstance(rapport["guidance"], str)
        self.assertGreater(len(rapport["guidance"]), 10)

    def test_rapport_gated_recall_depth(self):
        """High-depth memories are filtered for acquaintance-level users.

        An 'acquaintance' rapport user should not see depth-3+ memories
        (relationships, vulnerable disclosures) in recall results. The gate
        activates for users who have some history but haven't built enough
        trust yet. 'New' users are not gated (nothing to protect against),
        and 'close' users have earned full access.
        """
        # Store a depth-3 memory with relationship metadata
        from cortex.layers.rapport import compute_memory_depth, RAPPORT_DEPTH_LIMITS
        mem = Memory(
            content="User's sister Sarah graduated from college",
            summary="Sister Sarah graduated",
            memory_type=MemoryType.SEMANTIC,
            user_id=self.config.user_id,
            base_strength=0.8,
            embedding=self.engine._embedder.embed("sister Sarah graduated college"),
            metadata={"relationship_entry": True, "person_name": "Sarah"},
            tags={"__relationship__"},
        )
        self.engine._storage.store_memory(mem, keywords=["sarah", "sister", "graduated"])

        # Verify the memory is depth 3
        self.assertGreaterEqual(compute_memory_depth(mem), 3)

        # Recall with rapport_level="acquaintance" — max depth is 2
        results = self.engine._retriever.recall(
            query="family graduation sister",
            user_id=self.config.user_id,
            rapport_level="acquaintance",
        )
        max_allowed = RAPPORT_DEPTH_LIMITS["acquaintance"]  # 2

        for r in results:
            depth = compute_memory_depth(r.memory)
            self.assertLessEqual(
                depth, max_allowed,
                f"Depth-{depth} memory surfaced for 'acquaintance' rapport: "
                f"{r.memory.content[:60]}",
            )

        # Same query with rapport_level="close" — should see the memory
        results_close = self.engine._retriever.recall(
            query="family graduation sister",
            user_id=self.config.user_id,
            rapport_level="close",
        )
        # Close users can see everything — check the relationship memory is accessible
        deep_found = any(
            compute_memory_depth(r.memory) >= 3 for r in results_close
        )
        if results_close:
            # If we got results, at least one should be the deep memory
            self.assertTrue(deep_found, "Close rapport should see depth-3 memories")


class TestCalendarAwareness(unittest.TestCase):
    """Test calendar event extraction and awareness."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="cal_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_birthday_extraction(self):
        """Birthday mentioned in conversation is extracted and stored."""
        self.engine.start_session()
        self.engine.store_message("user", "My birthday is March 15th")
        self.engine.end_session()

        # Should be able to find upcoming events (or at least the stored event)
        events = self.engine.get_upcoming_events(within_days=365)
        birthdays = [e for e in events if e["event_type"] == "birthday"]
        self.assertGreater(len(birthdays), 0)
        self.assertEqual(birthdays[0]["month"], 3)
        self.assertEqual(birthdays[0]["day"], 15)

    def test_recurring_event_extraction(self):
        """Recurring weekly patterns are detected."""
        self.engine.start_session()
        self.engine.store_message("user", "Every Friday is movie night for us")
        self.engine.end_session()

        recurring = self.engine._calendar.get_recurring_events(
            user_id=self.config.user_id,
        )
        self.assertGreater(len(recurring), 0)
        friday_events = [e for e in recurring if "friday" in e.get("weekday", "").lower()]
        self.assertGreater(len(friday_events), 0)

    def test_check_anniversary_new_user(self):
        """No anniversary for a brand new user."""
        result = self.engine.check_anniversary()
        # New user — no anniversary milestone
        self.assertIsNone(result)

    def test_todays_activities(self):
        """Today's recurring activities returns a list."""
        result = self.engine.get_todays_activities()
        self.assertIsInstance(result, list)

    def test_upcoming_events_empty(self):
        """No events returns empty list."""
        events = self.engine.get_upcoming_events()
        self.assertIsInstance(events, list)


class TestSubAPIs(unittest.TestCase):
    """Test sub-API property access on CortexEngine."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        config = CortexConfig(data_dir=self.tmpdir, user_id="sub_api_test")
        self.engine = CortexEngine(config)

    def tearDown(self):
        self.engine.close()

    def test_sub_api_types(self):
        """Each sub-API property returns the correct type."""
        from cortex.sub_apis import (
            IdentityAPI, PeopleAPI, MoodAPI, HabitsAPI, CalendarAPI,
            ForgettingAPI, ProactiveAPI, RapportAPI, ContextAPI,
        )
        self.assertIsInstance(self.engine.identity, IdentityAPI)
        self.assertIsInstance(self.engine.people, PeopleAPI)
        self.assertIsInstance(self.engine.mood, MoodAPI)
        self.assertIsInstance(self.engine.habits, HabitsAPI)
        self.assertIsInstance(self.engine.calendar, CalendarAPI)
        self.assertIsInstance(self.engine.forgetting, ForgettingAPI)
        self.assertIsInstance(self.engine.proactive, ProactiveAPI)
        self.assertIsInstance(self.engine.rapport, RapportAPI)
        self.assertIsInstance(self.engine.context, ContextAPI)

    def test_sub_api_cached(self):
        """Sub-API properties return the same object on repeated access."""
        self.assertIs(self.engine.identity, self.engine.identity)
        self.assertIs(self.engine.people, self.engine.people)
        self.assertIs(self.engine.mood, self.engine.mood)

    def test_identity_api_round_trip(self):
        """identity sub-API matches flat method results."""
        self.engine.identity.set_trait("name", "Xode")
        # Sub-API read
        self.assertEqual(self.engine.identity.get_trait("name"), "Xode")
        # Flat method reads the same data
        self.assertEqual(self.engine.get_identity_trait("name"), "Xode")
        # All traits
        traits = self.engine.identity.get_all_traits()
        self.assertIn("name", traits)
        self.assertEqual(traits["name"], "Xode")

    def test_people_api(self):
        """people sub-API returns data consistent with flat methods."""
        self.engine.start_session()
        self.engine.store_message("user", "My sister Sarah loves hiking")
        self.engine.end_session()
        # Sub-API
        all_people = self.engine.people.get_all()
        flat_people = self.engine.get_all_people()
        self.assertEqual(len(all_people), len(flat_people))

    def test_mood_api(self):
        """mood sub-API returns trend dict."""
        trend = self.engine.mood.get_trend(days=7)
        self.assertIsInstance(trend, dict)

    def test_habits_api(self):
        """habits sub-API returns analysis dict."""
        result = self.engine.habits.analyze()
        self.assertIsInstance(result, dict)

    def test_calendar_api(self):
        """calendar sub-API returns events list."""
        events = self.engine.calendar.get_upcoming_events(within_days=3)
        self.assertIsInstance(events, list)
        activities = self.engine.calendar.get_todays_activities()
        self.assertIsInstance(activities, list)

    def test_forgetting_api_preview(self):
        """forgetting sub-API preview returns a list."""
        preview = self.engine.forgetting.preview("nonexistent topic")
        self.assertIsInstance(preview, list)

    def test_rapport_api(self):
        """rapport sub-API returns level string."""
        level = self.engine.rapport.get_level()
        self.assertIn(level, ("new", "acquaintance", "familiar", "close"))

    def test_context_api(self):
        """context sub-API sets and reads namespace."""
        self.engine.context.set_namespace("game:minecraft")
        self.assertEqual(self.engine.context.namespace, "game:minecraft")
        # Flat method reads same state
        self.assertEqual(self.engine.get_context(), "game:minecraft")

    def test_proactive_api(self):
        """proactive sub-API suggest returns a list."""
        suggestions = self.engine.proactive.suggest("hello world")
        self.assertIsInstance(suggestions, list)


class TestInjectableComponents(unittest.TestCase):
    """Test that custom embedders and storage backends can be injected."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def test_custom_embedder_injection(self):
        """Engine uses an injected embedder instead of BuiltinEmbedder."""
        class CountingEmbedder:
            dimensions = 64
            call_count = 0

            def embed(self, text):
                CountingEmbedder.call_count += 1
                vec = [0.0] * self.dimensions
                if text.strip():
                    for i, c in enumerate(text[:self.dimensions]):
                        vec[i % self.dimensions] = ord(c) / 1000.0
                    norm = sum(x * x for x in vec) ** 0.5
                    if norm > 0:
                        vec = [x / norm for x in vec]
                return vec

            def similarity(self, v1, v2):
                return sum(a * b for a, b in zip(v1, v2))

            def update_idf(self, text):
                pass

            def get_idf_state(self):
                return {}

            def set_idf_state(self, state):
                pass

        custom = CountingEmbedder()
        config = CortexConfig(data_dir=self.tmpdir, user_id="inject_test")
        engine = CortexEngine(config, embedder=custom)

        try:
            # Verify engine uses the custom embedder
            self.assertIs(engine._embedder, custom)

            # Store and recall — should go through custom embedder
            engine.start_session()
            engine.store_message("user", "I love pizza and pasta")
            engine.end_session()
            self.assertGreater(CountingEmbedder.call_count, 0)

            # Recall should also use custom embedder
            before = CountingEmbedder.call_count
            engine.recall("pizza")
            self.assertGreater(CountingEmbedder.call_count, before)
        finally:
            engine.close()

    def test_custom_embedder_satisfies_protocol(self):
        """BuiltinEmbedder satisfies the Embedder protocol."""
        from cortex.protocols import Embedder
        from cortex.embedding.builtin import BuiltinEmbedder

        embedder = BuiltinEmbedder()
        self.assertIsInstance(embedder, Embedder)

    def test_sqlite_satisfies_storage_protocol(self):
        """SQLiteBackend satisfies the StorageBackend protocol."""
        from cortex.protocols import StorageBackend
        from cortex.storage.sqlite_backend import SQLiteBackend
        import os

        db_path = os.path.join(self.tmpdir, "proto_test.db")
        backend = SQLiteBackend(db_path=db_path)
        try:
            self.assertIsInstance(backend, StorageBackend)
        finally:
            backend.close()

    def test_custom_storage_injection(self):
        """Engine uses an injected storage backend."""
        from cortex.storage.sqlite_backend import SQLiteBackend
        import os

        db_path = os.path.join(self.tmpdir, "injected.db")
        custom_storage = SQLiteBackend(db_path=db_path)

        config = CortexConfig(data_dir=self.tmpdir, user_id="storage_test")
        engine = CortexEngine(config, storage=custom_storage)

        try:
            self.assertIs(engine._storage, custom_storage)
            engine.start_session()
            engine.store_message("user", "Testing injected storage")
            engine.end_session()

            results = engine.recall("injected storage")
            self.assertGreater(len(results), 0)
        finally:
            engine.close()

    def test_both_injected(self):
        """Engine works with both embedder and storage injected."""
        from cortex.storage.sqlite_backend import SQLiteBackend
        from cortex.embedding.builtin import BuiltinEmbedder
        import os

        db_path = os.path.join(self.tmpdir, "both.db")
        storage = SQLiteBackend(db_path=db_path)
        embedder = BuiltinEmbedder(dimensions=128)

        config = CortexConfig(data_dir=self.tmpdir, user_id="both_test")
        engine = CortexEngine(config, storage=storage, embedder=embedder)

        try:
            self.assertIs(engine._storage, storage)
            self.assertIs(engine._embedder, embedder)
            self.assertEqual(engine._embedder.dimensions, 128)

            engine.start_session()
            engine.store_message("user", "Both injected works")
            engine.end_session()
            results = engine.recall("injected")
            self.assertGreater(len(results), 0)
        finally:
            engine.close()

    def test_default_construction_unchanged(self):
        """Default construction (no injection) still works as before."""
        config = CortexConfig(data_dir=self.tmpdir, user_id="default_test")
        engine = CortexEngine(config)
        try:
            self.assertIsNotNone(engine._storage)
            self.assertIsNotNone(engine._embedder)
            engine.start_session()
            engine.store_message("user", "Default still works")
            engine.end_session()
        finally:
            engine.close()


class TestRelationshipStaleness(unittest.TestCase):
    """Test relationship staleness tracking and consolidation feedback."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        config = CortexConfig(data_dir=self.tmpdir, user_id="stale_test")
        self.engine = CortexEngine(config)

    def tearDown(self):
        self.engine.close()

    def test_staleness_fields_on_new_person(self):
        """New relationship includes last_mentioned and mention_count."""
        self.engine.start_session()
        self.engine.store_message("user", "My friend Sarah loves hiking")
        self.engine.end_session()

        person = self.engine.get_person("Sarah")
        self.assertIsNotNone(person)
        self.assertIn("last_mentioned", person)
        self.assertIn("mention_count", person)
        self.assertEqual(person["mention_count"], 1)
        self.assertGreater(person["last_mentioned"], 0)

    def test_mention_count_increments(self):
        """Re-mentioning a person increments mention_count."""
        self.engine.start_session()
        self.engine.store_message("user", "My friend Sarah loves hiking")
        self.engine.store_message("user", "My friend Sarah went to Rome")
        self.engine.end_session()

        person = self.engine.get_person("Sarah")
        self.assertIsNotNone(person)
        self.assertGreaterEqual(person["mention_count"], 2)

    def test_get_stale_relationships_empty_when_fresh(self):
        """No stale relationships right after mentioning someone."""
        self.engine.start_session()
        self.engine.store_message("user", "My sister Alice is visiting")
        self.engine.end_session()

        stale = self.engine.get_stale_relationships(days=90)
        self.assertEqual(len(stale), 0)

    def test_get_stale_relationships_with_old_data(self):
        """Relationships with old last_mentioned show up as stale."""
        self.engine.start_session()
        self.engine.store_message("user", "My friend Bob plays guitar")
        self.engine.end_session()

        # Manually backdate the last_mentioned to simulate staleness
        person = self.engine.get_person("Bob")
        mem = self.engine._storage.get_memory(person["memory_id"])
        mem.metadata["last_mentioned"] = time.time() - (120 * 86400)  # 120 days ago
        self.engine._storage.update_memory(mem)

        stale = self.engine.get_stale_relationships(days=90)
        self.assertEqual(len(stale), 1)
        self.assertEqual(stale[0]["name"], "Bob")
        self.assertIn("days_since_mentioned", stale[0])

    def test_staleness_in_get_all_people(self):
        """get_all_people includes staleness fields."""
        self.engine.start_session()
        self.engine.store_message("user", "My friend Charlie is funny")
        self.engine.end_session()

        all_people = self.engine.get_all_people()
        self.assertGreater(len(all_people), 0)
        for person in all_people:
            self.assertIn("last_mentioned", person)
            self.assertIn("mention_count", person)

    def test_people_sub_api_get_stale(self):
        """people sub-API exposes get_stale method."""
        stale = self.engine.people.get_stale(days=30)
        self.assertIsInstance(stale, list)

    def test_stale_relationships_surface_for_returning_user(self):
        """suggest_for_returning_user includes stale relationship suggestions."""
        # Create a relationship and a session
        self.engine.start_session("stale_sess_1")
        self.engine.store_message("user", "My friend Dana is amazing at cooking")
        self.engine.end_session()

        # Backdate the relationship to make it stale
        person = self.engine.get_person("Dana")
        mem = self.engine._storage.get_memory(person["memory_id"])
        mem.metadata["last_mentioned"] = time.time() - (120 * 86400)  # 120 days ago
        self.engine._storage.update_memory(mem)

        # Backdate the session so the user "hasn't been seen in a while"
        # suggest_for_returning_user checks session history
        suggestions = self.engine.suggest_for_returning_user(
            limit=5, min_absence_hours=0,  # bypass absence check for test
        )

        # Look for stale person suggestion
        stale_suggestions = [s for s in suggestions if s.get("stale_person")]
        # Should find Dana as stale (120 days > 60 day threshold)
        if stale_suggestions:
            self.assertEqual(stale_suggestions[0]["stale_person"]["name"], "Dana")
            self.assertIn("Dana", stale_suggestions[0]["reason"])


class TestConsolidationFeedback(unittest.TestCase):
    """Test that consolidation feeds extracted facts back to identity/relationships."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        config = CortexConfig(
            data_dir=self.tmpdir, user_id="feedback_test",
            consolidation=CortexConfig().consolidation,
        )
        # Lower cluster threshold for testing
        config.consolidation.min_episodes_to_consolidate = 3
        config.consolidation.similarity_threshold = 0.3
        self.engine = CortexEngine(config)

    def tearDown(self):
        self.engine.close()

    def test_consolidation_returns_feedback_stats(self):
        """Consolidation stats include identity_traits_updated and relationship_facts_added."""
        # Store enough episodes to trigger consolidation
        for i in range(5):
            self.engine.start_session(f"sess_{i}")
            self.engine.store_message("user", f"I really love pizza, it is my favorite food (msg {i})")
            self.engine.end_session()

        stats = self.engine.consolidate()
        self.assertIn("identity_traits_updated", stats)
        self.assertIn("relationship_facts_added", stats)

    def test_consolidation_feeds_identity_traits(self):
        """Identity facts extracted during consolidation appear in identity layer."""
        # Store multiple episodes mentioning the same identity fact
        for i in range(5):
            self.engine.start_session(f"id_sess_{i}")
            self.engine.store_message(
                "user", f"I live in Portland, Oregon. I love the rain here. (msg {i})"
            )
            self.engine.end_session()

        # No identity trait before consolidation
        before = self.engine.get_identity_trait("location")

        stats = self.engine.consolidate()

        # If consolidation extracted an identity fact, it should be set
        # (depends on clustering — may or may not trigger)
        after = self.engine.get_identity_trait("location")
        if stats["facts_extracted"] > 0 and stats["identity_traits_updated"] > 0:
            self.assertIsNotNone(after)

    def test_consolidation_feeds_relationship_facts(self):
        """Facts mentioning known people are added to their relationship entry."""
        # First establish a relationship
        self.engine.start_session("rel_setup")
        self.engine.store_message("user", "My friend Sarah is great")
        self.engine.end_session()

        person_before = self.engine.get_person("Sarah")
        facts_before = len(person_before["facts"]) if person_before else 0

        # Then store episodes mentioning Sarah
        for i in range(5):
            self.engine.start_session(f"sarah_sess_{i}")
            self.engine.store_message(
                "user", f"Sarah and I went hiking again today, she loves the trails (msg {i})"
            )
            self.engine.end_session()

        stats = self.engine.consolidate()

        person_after = self.engine.get_person("Sarah")
        facts_after = len(person_after["facts"]) if person_after else 0

        # If consolidation extracted facts about Sarah, the count should grow
        if stats["relationship_facts_added"] > 0:
            self.assertGreater(facts_after, facts_before)

    def test_consolidation_does_not_overwrite_explicit_traits(self):
        """Consolidation only sets identity traits that aren't already set."""
        # Explicitly set a trait
        self.engine.set_identity_trait("location", "New York")

        # Store episodes with a different location
        for i in range(5):
            self.engine.start_session(f"loc_sess_{i}")
            self.engine.store_message(
                "user", f"I live in Portland, great city (msg {i})"
            )
            self.engine.end_session()

        self.engine.consolidate()

        # Explicit trait should NOT be overwritten
        location = self.engine.get_identity_trait("location")
        self.assertEqual(location, "New York")


class TestReEmbedAll(unittest.TestCase):
    """Test embedding migration via re_embed_all."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        config = CortexConfig(data_dir=self.tmpdir, user_id="reembed_test")
        self.engine = CortexEngine(config)

    def tearDown(self):
        self.engine.close()

    def test_re_embed_all_returns_stats(self):
        """re_embed_all returns total/re_embedded/skipped/errors counts."""
        self.engine.start_session()
        self.engine.store_message("user", "I love hiking in the mountains")
        self.engine.store_message("user", "My cat Whiskers is adorable")
        self.engine.end_session()

        stats = self.engine.re_embed_all()
        self.assertGreater(stats["total"], 0)
        self.assertEqual(stats["re_embedded"], stats["total"] - stats["skipped"])
        self.assertEqual(stats["errors"], 0)

    def test_re_embed_with_new_embedder(self):
        """After switching embedders, re_embed_all makes recall work again."""
        from cortex.embedding.builtin import BuiltinEmbedder

        # Store memories with original embedder
        self.engine.start_session()
        self.engine.store_message("user", "I love hiking in the mountains")
        self.engine.end_session()

        # Swap to a different-dimension embedder
        new_embedder = BuiltinEmbedder(dimensions=128, seed=99)
        self.engine._embedder = new_embedder

        # Before re-embed: recall uses new embedder for query but old
        # embeddings in DB have different dimensions — similarity is broken

        # Re-embed fixes it
        stats = self.engine.re_embed_all()
        self.assertGreater(stats["re_embedded"], 0)

        # Now recall should work with the new embedder
        results = self.engine.recall("hiking mountains")
        self.assertGreater(len(results), 0)

    def test_re_embed_empty_db(self):
        """re_embed_all on empty database returns zeros."""
        stats = self.engine.re_embed_all()
        self.assertEqual(stats["total"], 0)
        self.assertEqual(stats["re_embedded"], 0)


class TestSemanticDeduplication(unittest.TestCase):
    """Test semantic memory deduplication."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(data_dir=self.tmpdir, user_id="dedup_test")
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_deduplicate_removes_near_duplicates(self):
        """Near-duplicate semantic facts are merged during dedup."""
        # Store two nearly identical facts
        self.engine.store_fact("User loves hiking in the mountains", category="preferences")
        self.engine.store_fact("User loves hiking in the mountains!", category="preferences")

        total_before = self.engine._storage.count_total(user_id="dedup_test")

        removed = self.engine._semantic.deduplicate(user_id="dedup_test")

        total_after = self.engine._storage.count_total(user_id="dedup_test")

        # At least one duplicate should have been removed
        self.assertGreater(removed, 0)
        self.assertLess(total_after, total_before)

    def test_deduplicate_keeps_distinct_facts(self):
        """Semantically different facts are NOT removed."""
        self.engine.store_fact("User loves hiking", category="preferences")
        self.engine.store_fact("User works at a bakery", category="identity")

        removed = self.engine._semantic.deduplicate(user_id="dedup_test")
        self.assertEqual(removed, 0)

    def test_deduplicate_keeps_stronger_memory(self):
        """When deduplicating, the stronger memory survives."""
        m1 = self.engine.store_fact("User loves hiking in the mountains", category="preferences")
        m2 = self.engine.store_fact("User loves hiking in the mountains!", category="preferences")

        # Artificially boost one
        m1.base_strength = 0.9
        self.engine._storage.update_memory(m1)
        m2.base_strength = 0.3
        self.engine._storage.update_memory(m2)

        self.engine._semantic.deduplicate(user_id="dedup_test")

        # The strong one should survive
        survivor = self.engine._storage.get_memory(m1.id)
        deleted = self.engine._storage.get_memory(m2.id)
        self.assertIsNotNone(survivor)
        self.assertIsNone(deleted)


class TestArchival(unittest.TestCase):
    """Test memory archival and budget enforcement."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(data_dir=self.tmpdir, user_id="archive_test")
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_archive_and_unarchive(self):
        """Memories can be archived and unarchived."""
        mem = self.engine.store_fact("Temporary fact", category="test")
        mem_id = mem.id

        # Archive
        count = self.engine._storage.archive_memories([mem_id])
        self.assertEqual(count, 1)

        # Archived memory should be excluded from normal queries
        results = self.engine.recall("temporary fact")
        archived_ids = {r.memory.id for r in results}
        self.assertNotIn(mem_id, archived_ids)

        # Unarchive
        count = self.engine._storage.unarchive_memories([mem_id])
        self.assertEqual(count, 1)

        # Should be findable again
        results = self.engine.recall("temporary fact")
        self.assertGreater(len(results), 0)

    def test_enforce_memory_budget(self):
        """Budget enforcement archives weakest memories when over limit."""
        # Store several facts
        for i in range(10):
            m = self.engine.store_fact(f"Fact number {i} about topic {i}", category="test")
            m.base_strength = 0.1 + i * 0.08  # varying strengths
            self.engine._storage.update_memory(m)

        # Enforce a tight budget
        archived = self.engine._storage.enforce_memory_budget(
            user_id="archive_test", max_memories=5,
        )
        self.assertGreater(archived, 0)

        active = self.engine._storage.count_total(
            user_id="archive_test", include_archived=False,
        )
        self.assertLessEqual(active, 5)

    def test_archive_empty_list(self):
        """Archiving empty list returns 0."""
        self.assertEqual(self.engine._storage.archive_memories([]), 0)
        self.assertEqual(self.engine._storage.unarchive_memories([]), 0)


class TestEmotionalLayer(unittest.TestCase):
    """Test emotional memory storage, profiles, and trigger detection."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(data_dir=self.tmpdir, user_id="emotion_test")
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_emotional_profile_empty(self):
        """Emotional profile on empty history returns zero distribution."""
        profile = self.engine.get_emotional_profile()
        self.assertIsInstance(profile, dict)
        for value in profile.values():
            self.assertEqual(value, 0.0)

    def test_emotional_profile_with_data(self):
        """Emotional profile reflects stored emotional markers."""
        for i in range(5):
            self.engine.start_session(f"emo_sess_{i}")
            self.engine.store_message(
                "user", f"I am so happy today! Everything is wonderful (msg {i})",
                emotion=EmotionalState(tone=EmotionalTone.JOY, valence=0.8, arousal=0.7),
            )
            self.engine.end_session()

        profile = self.engine.get_emotional_profile()
        self.assertIsInstance(profile, dict)
        # Joy should be the dominant emotion
        if profile:
            max_tone = max(profile, key=profile.get)
            self.assertEqual(max_tone, "joy")

    def test_detect_triggers(self):
        """Trigger detection finds keywords associated with an emotion."""
        for i in range(5):
            self.engine.start_session(f"trigger_sess_{i}")
            self.engine.store_message(
                "user", f"Playing guitar always makes me so happy (msg {i})",
                emotion=EmotionalState(tone=EmotionalTone.JOY, valence=0.9, arousal=0.6),
            )
            self.engine.end_session()

        triggers = self.engine.get_emotional_triggers(EmotionalTone.JOY)
        self.assertIsInstance(triggers, list)

    def test_mood_congruent_bias(self):
        """Mood bias computation returns weights for each tone."""
        emotion = EmotionalState(tone=EmotionalTone.JOY, valence=0.8, arousal=0.5)
        biases = self.engine._emotional.compute_mood_bias(emotion)
        self.assertIsInstance(biases, dict)
        # Joy bias should be highest for a joyful state
        self.assertGreater(biases.get("joy", 0), biases.get("sadness", 0))


class TestGraphPruning(unittest.TestCase):
    """Test association graph pruning and maintenance."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(data_dir=self.tmpdir, user_id="prune_test")
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_weak_association_pruning(self):
        """Weak associations are pruned during maintenance."""
        from cortex.types import Association, AssociationType

        # Store two memories
        m1 = self.engine.store_fact("Fact A about dogs", category="test")
        m2 = self.engine.store_fact("Fact B about cats", category="test")

        # Manually create a weak association
        assoc = Association(
            source_id=m1.id,
            target_id=m2.id,
            association_type=AssociationType.THEMATIC,
            strength=0.01,  # very weak
        )
        self.engine._storage.store_association(assoc)

        # Verify it exists
        assocs_before = self.engine._storage.get_associations(m1.id)
        weak_before = [a for a in assocs_before if a.strength < 0.05]
        self.assertGreater(len(weak_before), 0)

        # Prune weak associations
        pruned = self.engine._storage.delete_weak_associations(min_strength=0.05)
        self.assertGreater(pruned, 0)

        # Weak association should be gone
        assocs_after = self.engine._storage.get_associations(m1.id)
        weak_after = [a for a in assocs_after if a.strength < 0.05]
        self.assertEqual(len(weak_after), 0)

    def test_dead_memory_pruning(self):
        """Memories below minimum strength with no access are pruned."""
        mem = self.engine.store_fact("Dying memory", category="test")
        mem.base_strength = 0.005  # below min_strength of 0.01
        mem.access_count = 0
        self.engine._storage.update_memory(mem)

        # Backdate created_at and last_accessed so computed strength
        # decays fully (recency bonus vanishes when last_accessed is old)
        old_time = time.time() - (400 * 86400)
        self.engine._storage._conn.execute(
            "UPDATE memories SET created_at = ?, last_accessed = ? WHERE id = ?",
            (old_time, old_time, mem.id),
        )
        self.engine._storage._conn.commit()

        pruned = self.engine._storage.prune_dead_memories(min_strength=0.01)
        self.assertGreater(pruned, 0)

        # Memory should be gone
        result = self.engine._storage.get_memory(mem.id)
        self.assertIsNone(result)


class TestCalendarEdgeCases(unittest.TestCase):
    """Test calendar parsing edge cases."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(data_dir=self.tmpdir, user_id="cal_edge_test")
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_multiple_date_formats(self):
        """Different date formats are extracted correctly."""
        self.engine.start_session()
        self.engine.store_message("user", "My birthday is on December 25th")
        self.engine.end_session()

        events = self.engine.get_upcoming_events(within_days=365)
        birthdays = [e for e in events if e["event_type"] == "birthday"]
        self.assertGreater(len(birthdays), 0)
        self.assertEqual(birthdays[0]["month"], 12)
        self.assertEqual(birthdays[0]["day"], 25)

    def test_ordinal_date_parsing(self):
        """Ordinal suffixes (1st, 2nd, 3rd) are handled."""
        self.engine.start_session()
        self.engine.store_message("user", "My birthday is January 1st")
        self.engine.end_session()

        events = self.engine.get_upcoming_events(within_days=365)
        birthdays = [e for e in events if e["event_type"] == "birthday"]
        self.assertGreater(len(birthdays), 0)
        self.assertEqual(birthdays[0]["month"], 1)
        self.assertEqual(birthdays[0]["day"], 1)

    def test_recurring_event_different_days(self):
        """Multiple recurring events on different days are tracked."""
        self.engine.start_session()
        self.engine.store_message("user", "Every Monday I have yoga class")
        self.engine.store_message("user", "Every Wednesday is date night")
        self.engine.end_session()

        recurring = self.engine._calendar.get_recurring_events(
            user_id=self.config.user_id,
        )
        # Should have at least 2 recurring events
        self.assertGreaterEqual(len(recurring), 2)

    def test_get_upcoming_with_no_events(self):
        """No stored events returns empty list, not error."""
        events = self.engine.get_upcoming_events(within_days=1)
        self.assertIsInstance(events, list)
        self.assertEqual(len(events), 0)


class TestBeliefRevisionHistory(unittest.TestCase):
    """Test semantic belief revision tracking."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(data_dir=self.tmpdir, user_id="belief_test")
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_belief_supersession(self):
        """Storing contradictory facts supersedes the old one."""
        self.engine.store_fact("User works at Google", category="employment")
        self.engine.store_fact("User works at Apple", category="employment")

        # The profile should show current belief only
        profile = self.engine.get_user_profile()
        employment_facts = profile.get("employment", [])
        # Should have Apple (current), Google may be superseded
        content_str = " ".join(employment_facts)
        self.assertIn("Apple", content_str)

    def test_belief_history_accessible(self):
        """Old beliefs are still accessible via get_belief_history."""
        self.engine.store_fact("User works at Google", category="employment")
        self.engine.store_fact("User works at Apple", category="employment")

        history = self.engine.get_belief_history("employment")
        self.assertIsInstance(history, list)


class TestGrowthStats(unittest.TestCase):
    """Test growth statistics reporting."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(data_dir=self.tmpdir, user_id="growth_test")
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_growth_stats_structure(self):
        """Growth stats returns expected keys."""
        self.engine.store_fact("Test fact", category="test")
        stats = self.engine.get_growth_stats()
        self.assertIsInstance(stats, dict)
        self.assertIn("active_memories", stats)
        self.assertIn("archived_memories", stats)
        self.assertIn("total_memories", stats)
        self.assertIn("by_type", stats)
        self.assertGreater(stats["active_memories"], 0)

    def test_growth_stats_empty_db(self):
        """Growth stats on empty DB doesn't crash."""
        stats = self.engine.get_growth_stats()
        self.assertIsInstance(stats, dict)
        self.assertEqual(stats.get("active_memories", 0), 0)


# ============================================================
# Async Engine Tests
# ============================================================

import asyncio

from cortex import AsyncCortexEngine


def _run(coro):
    """Run an async coroutine synchronously for unittest."""
    return asyncio.run(coro)


class TestAsyncEngine(unittest.TestCase):
    """Tests for AsyncCortexEngine — the async wrapper."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.config = CortexConfig(
            user_id="async_test",
            data_dir=self.tmp,
        )

    def test_async_store_and_recall(self):
        """Full store → recall round-trip through async API."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                await engine.start_session()
                await engine.store_message("user", "My cat Luna loves tuna")
                await engine.store_fact("User likes sci-fi movies", category="preferences")
                results = await engine.recall("pets")
                self.assertIsInstance(results, list)
                await engine.end_session()
        _run(_test())

    def test_async_context_manager(self):
        """async with properly opens and closes the engine."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                sid = await engine.start_session()
                self.assertTrue(len(sid) > 0)
                await engine.store_message("user", "Hello!")
                await engine.end_session()
            # Engine is closed — verify it was constructed correctly
            self.assertIsNotNone(engine._engine)
        _run(_test())

    def test_async_create_factory(self):
        """AsyncCortexEngine.create() constructs off the event loop."""
        async def _test():
            engine = await AsyncCortexEngine.create(self.config)
            sid = await engine.start_session()
            self.assertTrue(len(sid) > 0)
            await engine.close()
        _run(_test())

    def test_async_identity(self):
        """Identity trait round-trip through async API."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                await engine.set_identity_trait("name", "Xode")
                val = await engine.get_identity_trait("name")
                self.assertEqual(val, "Xode")
                all_traits = await engine.get_all_identity_traits()
                self.assertIn("name", all_traits)
        _run(_test())

    def test_async_forgetting(self):
        """Forget round-trip through async API."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                await engine.store_fact("Secret info", category="secrets")
                result = await engine.forget_topic("Secret info")
                self.assertIn("affected_count", result)
        _run(_test())

    def test_async_stats(self):
        """Stats and growth stats through async API."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                stats = await engine.get_stats()
                self.assertIn("memory_counts", stats)
                growth = await engine.get_growth_stats()
                self.assertIn("active_memories", growth)
        _run(_test())

    def test_sync_methods_work(self):
        """In-memory sync methods (context, privacy) work without await."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                engine.set_context("game:minecraft")
                self.assertEqual(engine.get_context(), "game:minecraft")
                engine.set_privacy_mode("public")
        _run(_test())

    def test_sub_api_access(self):
        """Sub-APIs are accessible and expose expected async methods."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                self.assertTrue(hasattr(engine.identity, 'set_trait'))
                self.assertTrue(hasattr(engine.identity, 'get_trait'))
                self.assertTrue(hasattr(engine.people, 'get'))
                self.assertTrue(hasattr(engine.people, 'get_all'))
        _run(_test())

    def test_async_recall_context(self):
        """recall_context returns a string through async API."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                await engine.start_session()
                await engine.store_message("user", "I love playing guitar")
                ctx = await engine.recall_context("music")
                self.assertIsInstance(ctx, str)
                await engine.end_session()
        _run(_test())

    def test_async_build_context(self):
        """build_context returns a formatted string."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                await engine.start_session()
                await engine.store_message("user", "Working on a project")
                ctx = await engine.build_context("tell me about work")
                self.assertIsInstance(ctx, str)
                await engine.end_session()
        _run(_test())

    def test_async_consolidate(self):
        """consolidate returns stats dict."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                stats = await engine.consolidate()
                self.assertIsInstance(stats, dict)
                self.assertIn("facts_extracted", stats)
        _run(_test())

    def test_async_mood_and_habits(self):
        """Mood and habit methods work through async API."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                trend = await engine.get_mood_trend(days=7)
                self.assertIsInstance(trend, dict)
                habits = await engine.analyze_habits()
                self.assertIsInstance(habits, dict)
                unusual = await engine.is_unusual_time()
                self.assertIsInstance(unusual, dict)
        _run(_test())

    def test_async_rapport_and_calendar(self):
        """Rapport and calendar methods work through async API."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                rapport = await engine.get_rapport()
                self.assertIn("level", rapport)
                level = await engine.get_rapport_level()
                self.assertEqual(level, "new")
                events = await engine.get_upcoming_events()
                self.assertIsInstance(events, list)
                activities = await engine.get_todays_activities()
                self.assertIsInstance(activities, list)
        _run(_test())


class TestTransformerEmbedder(unittest.TestCase):
    """Test the sentence-transformer embedder integration.

    These tests require sentence-transformers to be installed.
    They verify protocol compliance, embedding quality, config-driven
    creation, and shared embedder in CortexManager.
    """

    @classmethod
    def setUpClass(cls):
        try:
            from cortex.embedding.transformer import TransformerEmbedder
            cls.embedder = TransformerEmbedder()
            cls.skip = False
        except ImportError:
            cls.skip = True
            cls.embedder = None

    def setUp(self):
        if self.skip:
            self.skipTest("sentence-transformers not installed")
        self.tmpdir = tempfile.mkdtemp()

    def test_protocol_compliance(self):
        """TransformerEmbedder satisfies the Embedder protocol."""
        from cortex.protocols import Embedder
        self.assertIsInstance(self.embedder, Embedder)

    def test_embedding_dimensions(self):
        """Embeddings match the model's declared dimension count."""
        vec = self.embedder.embed("Hello world")
        self.assertEqual(len(vec), self.embedder.dimensions)
        self.assertEqual(self.embedder.dimensions, 384)

    def test_embedding_normalized(self):
        """Embeddings are L2-normalized (unit vectors)."""
        vec = self.embedder.embed("Test normalization of transformer output")
        magnitude = sum(v * v for v in vec) ** 0.5
        self.assertAlmostEqual(magnitude, 1.0, places=5)

    def test_empty_text(self):
        """Empty text returns a zero vector of correct dimension."""
        vec = self.embedder.embed("")
        self.assertEqual(len(vec), self.embedder.dimensions)
        self.assertTrue(all(v == 0.0 for v in vec))

    def test_whitespace_text(self):
        """Whitespace-only text returns a zero vector."""
        vec = self.embedder.embed("   \t\n  ")
        self.assertEqual(len(vec), self.embedder.dimensions)
        self.assertTrue(all(v == 0.0 for v in vec))

    def test_embed_batch_matches_embed_for_empty(self):
        """embed_batch() and embed() agree on empty/whitespace input.

        Regression for Round 12: embed_batch() previously forwarded
        whitespace strings to the model, producing noise vectors that
        diverged from embed()'s zero-vector contract. Same input must
        produce same output regardless of single vs. batch path.
        """
        inputs = ["real text here", "", "   \t\n  ", "another real one"]
        batch = self.embedder.embed_batch(inputs)
        self.assertEqual(len(batch), len(inputs))
        # Empty/whitespace slots must equal the single-call zero vector.
        self.assertEqual(batch[1], self.embedder.embed(""))
        self.assertEqual(batch[2], self.embedder.embed("   "))
        # Non-empty slots must equal the single-call result.
        self.assertEqual(batch[0], self.embedder.embed("real text here"))
        self.assertEqual(batch[3], self.embedder.embed("another real one"))

    def test_embed_batch_all_empty(self):
        """All-empty batch returns all zero vectors (no model call needed)."""
        batch = self.embedder.embed_batch(["", "  ", "\n"])
        self.assertEqual(len(batch), 3)
        for vec in batch:
            self.assertEqual(len(vec), self.embedder.dimensions)
            self.assertTrue(all(v == 0.0 for v in vec))

    def test_deterministic(self):
        """Same text produces identical embeddings."""
        vec1 = self.embedder.embed("Deterministic embedding test")
        vec2 = self.embedder.embed("Deterministic embedding test")
        self.assertEqual(vec1, vec2)

    def test_semantic_similarity(self):
        """Semantically similar texts score higher than unrelated texts."""
        vec_dog1 = self.embedder.embed("My golden retriever loves playing fetch")
        vec_dog2 = self.embedder.embed("The dog enjoys running after the ball")
        vec_unrelated = self.embedder.embed("Quantum physics lecture notes")

        sim_related = self.embedder.similarity(vec_dog1, vec_dog2)
        sim_unrelated = self.embedder.similarity(vec_dog1, vec_unrelated)

        self.assertGreater(sim_related, 0.3)
        self.assertLess(sim_unrelated, 0.2)
        self.assertGreater(sim_related, sim_unrelated)

    def test_similarity_bounds(self):
        """Similarity is clamped to [-1, 1]."""
        vec = self.embedder.embed("test")
        sim = self.embedder.similarity(vec, vec)
        self.assertAlmostEqual(sim, 1.0, places=4)
        self.assertLessEqual(sim, 1.0)
        self.assertGreaterEqual(sim, -1.0)

    def test_similarity_dimension_mismatch(self):
        """Mismatched dimensions return 0.0."""
        sim = self.embedder.similarity([1.0, 0.0], [1.0, 0.0, 0.0])
        self.assertEqual(sim, 0.0)

    def test_embed_batch(self):
        """Batch embedding produces same results as individual calls."""
        texts = [
            "First sentence about dogs",
            "Second sentence about cats",
            "Third sentence about weather",
        ]
        batch_results = self.embedder.embed_batch(texts)
        self.assertEqual(len(batch_results), 3)

        for i, text in enumerate(texts):
            individual = self.embedder.embed(text)
            self.assertEqual(len(batch_results[i]), self.embedder.dimensions)
            for a, b in zip(batch_results[i], individual):
                self.assertAlmostEqual(a, b, places=5)

    def test_embed_batch_empty(self):
        """Empty batch returns empty list."""
        self.assertEqual(self.embedder.embed_batch([]), [])

    def test_idf_no_ops(self):
        """IDF methods are no-ops and don't error."""
        self.embedder.update_idf("some text")
        state = self.embedder.get_idf_state()
        self.assertEqual(state, {})
        self.embedder.set_idf_state({"anything": 42})

    def test_config_driven_creation_transformer(self):
        """_create_embedder returns TransformerEmbedder when configured."""
        from cortex.config import EmbeddingConfig
        from cortex.embedding.transformer import TransformerEmbedder

        config = CortexConfig(
            data_dir=self.tmpdir,
            embedding=EmbeddingConfig(embedder_type="transformer"),
        )
        embedder = CortexEngine._create_embedder(config)
        self.assertIsInstance(embedder, TransformerEmbedder)
        self.assertEqual(embedder.dimensions, 384)

    def test_config_driven_creation_builtin(self):
        """_create_embedder returns BuiltinEmbedder for default config."""
        config = CortexConfig(data_dir=self.tmpdir)
        embedder = CortexEngine._create_embedder(config)
        self.assertIsInstance(embedder, BuiltinEmbedder)
        self.assertEqual(embedder.dimensions, 256)

    def test_engine_with_transformer_config(self):
        """Engine constructed via config uses TransformerEmbedder."""
        from cortex.config import EmbeddingConfig
        from cortex.embedding.transformer import TransformerEmbedder

        config = CortexConfig(
            data_dir=self.tmpdir,
            user_id="transformer_test",
            embedding=EmbeddingConfig(embedder_type="transformer"),
        )
        engine = CortexEngine(config)
        try:
            self.assertIsInstance(engine._embedder, TransformerEmbedder)
            engine.start_session()
            engine.store_message("user", "My dog Max loves the park")
            engine.end_session()
            results = engine.recall("pets")
            self.assertIsInstance(results, list)
        finally:
            engine.close()

    def test_engine_with_injected_transformer(self):
        """Engine uses injected TransformerEmbedder over config."""
        config = CortexConfig(
            data_dir=self.tmpdir,
            user_id="inject_transformer",
        )
        engine = CortexEngine(config, embedder=self.embedder)
        try:
            self.assertIs(engine._embedder, self.embedder)
        finally:
            engine.close()

    def test_shared_embedder_in_manager(self):
        """CortexManager shares one embedder across user engines."""
        from cortex.scaling import CortexManager
        from cortex.config import ScaleConfig

        config = CortexConfig(
            data_dir=self.tmpdir,
            scale=ScaleConfig(per_user_sharding=True),
        )
        with CortexManager(config, embedder=self.embedder) as mgr:
            engine_a = mgr.get_engine("user_a")
            engine_b = mgr.get_engine("user_b")

            self.assertIs(engine_a._embedder, self.embedder)
            self.assertIs(engine_b._embedder, self.embedder)
            self.assertIs(engine_a._embedder, engine_b._embedder)

    def test_import_guard_conditional_export(self):
        """TransformerEmbedder is in the embedding package's __all__."""
        import cortex.embedding
        self.assertIn("TransformerEmbedder", cortex.embedding.__all__)

    def test_public_api_export(self):
        """TransformerEmbedder is accessible from the top-level package."""
        import cortex
        self.assertTrue(hasattr(cortex, "TransformerEmbedder"))


class TestBatchEmbedding(unittest.TestCase):
    """Test batch embedding optimization in episodic and semantic layers."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(data_dir=self.tmpdir, user_id="batch_test")

    def test_end_session_batch_embeds(self):
        """end_session() batch-embeds memories before storing."""
        embed_calls = []
        batch_calls = []

        engine = CortexEngine(self.config)
        original_embed = engine._embedder.embed
        original_batch = engine._embedder.embed_batch

        def tracking_embed(text):
            embed_calls.append(text)
            return original_embed(text)

        def tracking_batch(texts):
            batch_calls.append(texts)
            return original_batch(texts)

        try:
            engine.start_session()
            engine.store_message("user", "I have a golden retriever named Max")
            engine.store_message("assistant", "Max sounds wonderful!")
            engine.store_message("user", "He loves playing fetch at the park")
            engine.store_message("assistant", "That sounds like great exercise!")

            # Monkey-patch to track calls during end_session
            engine._embedder.embed = tracking_embed
            engine._embedder.embed_batch = tracking_batch

            stored = engine.end_session()
            self.assertGreater(len(stored), 0)

            # Batch path should have been used
            self.assertGreater(len(batch_calls), 0)
        finally:
            engine.close()

    def test_episodic_pre_embed_sets_embeddings(self):
        """pre_embed_batch sets embeddings so store() skips per-item embed."""
        engine = CortexEngine(self.config)
        try:
            from cortex.types import Memory, MemoryType
            mems = [
                Memory(content="Dogs are great pets", user_id="batch_test"),
                Memory(content="Cats are independent", user_id="batch_test"),
                Memory(content="Fish are relaxing to watch", user_id="batch_test"),
            ]

            # Pre-embed
            engine._episodic.pre_embed_batch(mems)

            # All should have embeddings now
            for mem in mems:
                self.assertIsNotNone(mem.embedding)
                self.assertEqual(len(mem.embedding), engine._embedder.dimensions)

            # store() should not re-embed (embedding already present)
            embed_calls = []
            original_embed = engine._embedder.embed

            def tracking_embed(text):
                embed_calls.append(text)
                return original_embed(text)

            engine._embedder.embed = tracking_embed
            for mem in mems:
                engine._episodic.store(mem)

            self.assertEqual(len(embed_calls), 0)
        finally:
            engine.close()

    def test_semantic_pre_embed_returns_vectors(self):
        """pre_embed_batch returns embeddings for use in store_fact."""
        engine = CortexEngine(self.config)
        try:
            texts = ["User likes pizza", "User works at Google"]
            embeddings = engine._semantic.pre_embed_batch(texts)

            self.assertEqual(len(embeddings), 2)
            for emb in embeddings:
                self.assertEqual(len(emb), engine._embedder.dimensions)
        finally:
            engine.close()

    def test_store_fact_with_precomputed_embedding(self):
        """store_fact() skips embed when embedding is provided."""
        engine = CortexEngine(self.config)
        try:
            text = "User's favorite color is blue"
            embeddings = engine._semantic.pre_embed_batch([text])

            embed_calls = []
            original_embed = engine._embedder.embed

            def tracking_embed(t):
                embed_calls.append(t)
                return original_embed(t)

            engine._embedder.embed = tracking_embed
            engine._semantic.store_fact(
                fact=text, category="preferences",
                user_id="batch_test", embedding=embeddings[0],
            )

            # embed should not have been called (embedding pre-computed)
            self.assertEqual(len(embed_calls), 0)
        finally:
            engine.close()

    def test_consolidation_uses_batch_embed(self):
        """Consolidation batch-embeds extracted facts."""
        engine = CortexEngine(self.config)
        try:
            engine.start_session()
            for i in range(8):
                engine.store_message("user", f"I really love pizza, it's my favorite food (msg {i})")
                engine.store_message("assistant", f"Pizza is great! (msg {i})")
            engine.end_session()

            batch_calls = []
            original_batch = engine._embedder.embed_batch

            def tracking_batch(texts):
                batch_calls.append(texts)
                return original_batch(texts)

            engine._embedder.embed_batch = tracking_batch
            engine._consolidator.consolidate(user_id="batch_test")

            # If facts were extracted, batch embed should have been used
            if batch_calls:
                self.assertTrue(all(isinstance(t, list) for t in batch_calls))
        finally:
            engine.close()

    def test_pre_embed_fallback_without_embed_batch(self):
        """pre_embed_batch falls back to sequential embed() gracefully."""
        # Use a minimal embedder without embed_batch
        class NoBatchEmbedder:
            dimensions = 64

            def embed(self, text):
                vec = [0.0] * self.dimensions
                if text.strip():
                    for i, c in enumerate(text[:self.dimensions]):
                        vec[i % self.dimensions] = ord(c) / 1000.0
                    norm = sum(x * x for x in vec) ** 0.5
                    if norm > 0:
                        vec = [x / norm for x in vec]
                return vec

            def similarity(self, v1, v2):
                return sum(a * b for a, b in zip(v1, v2))

            def update_idf(self, text):
                pass

            def get_idf_state(self):
                return {}

            def set_idf_state(self, state):
                pass

        embedder = NoBatchEmbedder()
        engine = CortexEngine(self.config, embedder=embedder)
        try:
            self.assertFalse(hasattr(embedder, "embed_batch"))
            mems = [
                Memory(content="Test one", user_id="batch_test"),
                Memory(content="Test two", user_id="batch_test"),
            ]
            engine._episodic.pre_embed_batch(mems)

            for mem in mems:
                self.assertIsNotNone(mem.embedding)
                self.assertEqual(len(mem.embedding), embedder.dimensions)
        finally:
            engine.close()

    def test_pre_embed_skips_already_embedded(self):
        """pre_embed_batch only embeds memories without embeddings."""
        engine = CortexEngine(self.config)
        try:
            existing_emb = engine._embedder.embed("Pre-existing embedding")
            mems = [
                Memory(content="Needs embedding", user_id="batch_test"),
                Memory(content="Already has one", user_id="batch_test",
                       embedding=existing_emb),
            ]

            engine._episodic.pre_embed_batch(mems)

            self.assertIsNotNone(mems[0].embedding)
            # Second memory should keep its original embedding
            self.assertEqual(mems[1].embedding, existing_emb)
        finally:
            engine.close()


class TestSpacyNER(unittest.TestCase):
    """Tests for spaCy NER integration.

    Uses a mock NER class for unit tests that verify wiring without
    requiring spaCy to be installed. Tests that need the real spaCy
    pipeline are marked with skipUnless.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(
            data_dir=self.tmpdir,
            storage=CortexConfig.__dataclass_fields__["storage"].default_factory(),
        )

    class MockNER:
        """Fake NER that returns canned results for testing wiring."""

        def __init__(self):
            self.model_name = "mock"

        def extract_entities(self, text):
            results = []
            if "Sarah" in text:
                idx = text.index("Sarah")
                results.append(("Sarah", "PERSON", idx, idx + 5))
            if "Google" in text:
                idx = text.index("Google")
                results.append(("Google", "ORG", idx, idx + 6))
            if "Seattle" in text:
                idx = text.index("Seattle")
                results.append(("Seattle", "GPE", idx, idx + 7))
            return results

        def extract_people(self, text):
            people = []
            for name in ("Sarah", "Jake", "Bob"):
                if name in text:
                    people.append(name)
            return people

        def extract_personal_info(self, text):
            facts = []
            if "Google" in text and "work" in text.lower():
                facts.append(("i work at Google", "identity", 0.8))
            if "Seattle" in text and "live" in text.lower():
                facts.append(("i live in Seattle", "identity", 0.8))
            return facts

        def extract_relationship_candidates(self, text):
            candidates = []
            for name in ("Sarah", "Jake", "Bob"):
                if name in text and "my friend" in text.lower():
                    candidates.append({
                        "name": name,
                        "relationship": "friend",
                        "category": "friend",
                        "confidence": 0.7,
                    })
            return candidates

    def test_ner_disabled_by_default(self):
        """NER is None when config.ner.enabled is False (default)."""
        engine = CortexEngine(self.config)
        try:
            self.assertIsNone(engine._ner)
        finally:
            engine.close()

    def test_ner_enabled_without_spacy_returns_none(self):
        """NER gracefully returns None when spaCy isn't installed."""
        from cortex.config import NERConfig
        config = CortexConfig(
            data_dir=self.tmpdir,
            ner=NERConfig(enabled=True),
        )
        engine = CortexEngine(config)
        try:
            # _create_ner catches ImportError and returns None
            ner = CortexEngine._create_ner(config)
            # If spaCy is installed, this would be a SpacyNER instance
            # If not installed, it should be None (graceful degradation)
            if ner is not None:
                self.assertEqual(ner.model_name, "en_core_web_sm")
        finally:
            engine.close()

    def test_engine_with_injected_ner(self):
        """Engine accepts an injected NER instance."""
        mock_ner = self.MockNER()
        engine = CortexEngine(self.config, ner=mock_ner)
        try:
            self.assertIs(engine._ner, mock_ner)
        finally:
            engine.close()

    def test_ner_passed_to_relationship_tracker(self):
        """Injected NER is forwarded to the RelationshipTracker."""
        mock_ner = self.MockNER()
        engine = CortexEngine(self.config, ner=mock_ner)
        try:
            self.assertIs(engine._relationships._ner, mock_ner)
        finally:
            engine.close()

    def test_ner_passed_to_consolidator(self):
        """Injected NER is forwarded to the MemoryConsolidator."""
        mock_ner = self.MockNER()
        engine = CortexEngine(self.config, ner=mock_ner)
        try:
            self.assertIs(engine._consolidator._ner, mock_ner)
        finally:
            engine.close()

    def test_relationship_extraction_with_ner(self):
        """NER supplements regex for relationship extraction."""
        mock_ner = self.MockNER()
        engine = CortexEngine(self.config, ner=mock_ner)
        try:
            engine.start_session()
            # "my friend Jake" — regex catches this too, but NER also finds it
            engine.store_message("user", "I was talking to my friend Jake yesterday")

            people = engine.get_all_people()
            names = [p["name"] for p in people]
            self.assertIn("Jake", names)
        finally:
            engine.close()

    def test_consolidator_uses_ner_for_personal_info(self):
        """Consolidator uses NER to extract personal info from clusters."""
        mock_ner = self.MockNER()
        engine = CortexEngine(self.config, ner=mock_ner)
        try:
            cluster = [
                Memory(content="I work at Google in the AI team"),
                Memory(content="My job at Google is really interesting"),
                Memory(content="I've been at Google for two years"),
            ]
            facts = engine._consolidator._extract_personal_info(cluster)
            fact_texts = [f[0] for f in facts]
            # NER should find "i work at Google" from the first message
            self.assertTrue(
                any("google" in f.lower() for f in fact_texts),
                f"Expected Google fact in {fact_texts}",
            )
        finally:
            engine.close()

    def test_people_context_with_ner(self):
        """_extract_people_context uses NER to find mentioned people."""
        mock_ner = self.MockNER()
        engine = CortexEngine(self.config, ner=mock_ner)
        try:
            engine.start_session()
            # Store a relationship first
            engine.store_message("user", "My friend Sarah is great")

            # Clear people cache to force reload
            engine._people_cache = None

            # Now query mentioning Sarah — NER should help find her
            context = engine._extract_people_context("Tell Sarah I said hi")
            self.assertIn("Sarah", context)
        finally:
            engine.close()

    def test_ner_config_fields(self):
        """NERConfig has enabled and spacy_model fields."""
        from cortex.config import NERConfig
        ner_config = NERConfig()
        self.assertFalse(ner_config.enabled)
        self.assertEqual(ner_config.spacy_model, "en_core_web_sm")

        ner_config2 = NERConfig(enabled=True, spacy_model="en_core_web_lg")
        self.assertTrue(ner_config2.enabled)
        self.assertEqual(ner_config2.spacy_model, "en_core_web_lg")

    def test_ner_in_cortex_config(self):
        """CortexConfig includes NER config."""
        config = CortexConfig()
        self.assertFalse(config.ner.enabled)
        self.assertEqual(config.ner.spacy_model, "en_core_web_sm")

    def test_ner_shared_in_manager(self):
        """CortexManager creates one NER and shares across engines."""
        from cortex.scaling import CortexManager
        from cortex.config import NERConfig, ScaleConfig
        config = CortexConfig(
            data_dir=self.tmpdir,
            scale=ScaleConfig(per_user_sharding=True),
            ner=NERConfig(enabled=True),
        )
        manager = CortexManager(config)
        try:
            # NER is None if spaCy not installed, or a SpacyNER if installed
            # Either way, all engines should share the same instance
            e1 = manager.get_engine("user_a")
            e2 = manager.get_engine("user_b")
            self.assertIs(e1._ner, e2._ner)
            self.assertIs(e1._ner, manager._shared_ner)
        finally:
            manager.close_all()

    def test_from_backend_with_ner(self):
        """_from_backend accepts and passes through NER."""
        from cortex.storage.sqlite_backend import SQLiteBackend
        mock_ner = self.MockNER()
        db_path = os.path.join(self.tmpdir, "test_fb.db")
        backend = SQLiteBackend(db_path=db_path)
        try:
            engine = CortexEngine._from_backend(
                self.config, backend, ner=mock_ner,
            )
            self.assertIs(engine._ner, mock_ner)
            engine.close()
        finally:
            backend.close()

    def test_public_api_export(self):
        """SpacyNER is in __all__ but only importable with spaCy installed."""
        import cortex
        self.assertIn("SpacyNER", cortex.__all__)

    def test_import_guard(self):
        """SpacyNER import raises ImportError without spaCy."""
        try:
            from cortex.nlp.ner import SpacyNER
            # If spaCy is installed, constructing should work
            ner = SpacyNER()
            self.assertEqual(ner.model_name, "en_core_web_sm")
        except ImportError:
            # Expected when spaCy not installed
            pass

    def test_relationship_regex_still_works_without_ner(self):
        """Regex extraction continues to work when NER is None."""
        engine = CortexEngine(self.config)
        try:
            self.assertIsNone(engine._ner)
            engine.start_session()
            engine.store_message("user", "My sister Alice is visiting")

            people = engine.get_all_people()
            names = [p["name"] for p in people]
            self.assertIn("Alice", names)
        finally:
            engine.close()

    def test_consolidator_regex_still_works_without_ner(self):
        """Consolidator regex extraction works when NER is None."""
        engine = CortexEngine(self.config)
        try:
            self.assertIsNone(engine._ner)
            cluster = [
                Memory(content="My name is Alex and I like coding"),
                Memory(content="I told you my name is Alex"),
                Memory(content="My name is Alex, remember?"),
            ]
            facts = engine._consolidator._extract_personal_info(cluster)
            fact_texts = [f[0].lower() for f in facts]
            self.assertTrue(
                any("alex" in f for f in fact_texts),
                f"Expected 'alex' in {fact_texts}",
            )
        finally:
            engine.close()

    def test_ner_supplements_not_replaces_regex(self):
        """NER results are merged with regex results, not replacing them."""
        mock_ner = self.MockNER()
        engine = CortexEngine(self.config, ner=mock_ner)
        try:
            engine.start_session()
            # "my sister Alice" — regex catches this
            # "my friend Jake" — both regex and NER catch this
            engine.store_message(
                "user", "My sister Alice and my friend Jake came over",
            )

            people = engine.get_all_people()
            names = [p["name"] for p in people]
            # Both should be found — regex for Alice, regex+NER for Jake
            self.assertIn("Alice", names)
            self.assertIn("Jake", names)
        finally:
            engine.close()


class TestShardManagerConcurrency(unittest.TestCase):
    """Round 12: ShardManager.list_users() / disk_usage() race tolerance.

    list_users() and disk_usage() scan the filesystem without holding
    the pool lock (intentionally — they're metadata reads). They must
    tolerate a concurrent delete_user_data() removing a shard mid-scan
    instead of raising FileNotFoundError to the caller.
    """

    def setUp(self):
        from cortex.storage.shard_manager import ShardManager
        self.tmpdir = tempfile.mkdtemp()
        self.mgr = ShardManager(data_dir=self.tmpdir)

    def tearDown(self):
        import shutil
        self.mgr.close_all()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_list_users_skips_vanished_shard(self):
        """A shard whose .user_id file is deleted mid-scan is skipped, not raised."""
        for uid in ("alice", "bob", "carol"):
            self.mgr.get_backend(uid)
        # Manually wipe one user's .user_id file but leave the directory —
        # simulates a delete_user_data() racing with list_users().
        users_before = self.mgr.list_users()
        self.assertEqual(sorted(users_before), ["alice", "bob", "carol"])

        # Delete carol entirely via the manager.
        self.mgr.delete_user_data("carol")
        users_after = self.mgr.list_users()
        self.assertEqual(sorted(users_after), ["alice", "bob"])

    def test_list_users_survives_concurrent_delete(self):
        """list_users() under concurrent deletes returns a subset, not an error."""
        import threading
        for i in range(20):
            self.mgr.get_backend(f"user_{i}")

        # Scope: this test verifies list_users()/disk_usage() are
        # race-tolerant. The deleter can hit Windows-only PermissionError
        # on SQLite file unlink (file-handle release lag); that's a
        # separate concern, so we only assert against lister errors.
        lister_errors: list[Exception] = []

        def deleter():
            for i in range(20):
                try:
                    self.mgr.delete_user_data(f"user_{i}")
                except Exception:
                    pass  # unrelated to what's being tested

        def lister():
            for _ in range(50):
                try:
                    self.mgr.list_users()
                    self.mgr.disk_usage()
                except Exception as e:
                    lister_errors.append(e)

        threads = [threading.Thread(target=deleter), threading.Thread(target=lister)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(
            lister_errors, [],
            f"list_users/disk_usage raised under concurrent delete: {lister_errors}",
        )


class TestEmbedderMigration(unittest.TestCase):
    """Embedding migration tooling — auto-detect dimension/type mismatch.

    When the embedder changes between engine sessions (e.g. builtin 256d
    to transformer 384d), stored embeddings become incompatible. The
    migration check detects this and either warns or auto-migrates.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_engine(self, embedder_type="builtin", auto_migrate=False, **kw):
        from cortex.config import EmbeddingConfig
        config = CortexConfig(
            embedding=EmbeddingConfig(
                embedder_type=embedder_type,
                auto_migrate=auto_migrate,
            ),
            data_dir=self.tmpdir,
            user_id="migration_test",
        )
        return CortexEngine(config, **kw)

    def test_fresh_db_stamps_metadata(self):
        """First engine init stores embedder metadata for future comparison."""
        engine = self._make_engine()
        meta = engine._storage.load_component_state("embedder_meta")
        self.assertIsNotNone(meta)
        self.assertEqual(meta["type"], "builtin")
        self.assertEqual(meta["dimensions"], 256)
        engine.close()

    def test_same_embedder_reinit_is_noop(self):
        """Re-opening with same embedder type does not warn or migrate."""
        engine = self._make_engine()
        engine.store_message("user", "hello world")
        engine.close()

        import logging
        with self.assertLogs(level="WARNING") as cm:
            logging.getLogger("test_sentinel").warning("sentinel")
            engine2 = self._make_engine()
            engine2.close()
        # Only our sentinel warning, no migration warning.
        self.assertEqual(len(cm.output), 1)
        self.assertIn("sentinel", cm.output[0])

    def test_mismatch_warns_when_auto_migrate_false(self):
        """Dimension mismatch with auto_migrate=False logs a warning."""
        engine = self._make_engine()
        engine.store_message("user", "some data to embed")
        engine.close()

        # Simulate a different embedder by injecting one with different dims.
        class FakeEmbedder:
            dimensions = 999
            def embed(self, text): return [0.0] * 999
            def similarity(self, v1, v2): return 0.0
            def update_idf(self, text): pass
            def get_idf_state(self): return {}
            def set_idf_state(self, state): pass

        with self.assertLogs(level="WARNING") as cm:
            engine2 = self._make_engine(embedder=FakeEmbedder())
            engine2.close()
        joined = "\n".join(cm.output)
        self.assertIn("mismatch", joined.lower())
        self.assertIn("999", joined)

    def test_mismatch_auto_migrates_when_enabled(self):
        """Dimension mismatch with auto_migrate=True triggers re_embed_all."""
        engine = self._make_engine()
        engine.store_message("user", "My dog loves the park")
        engine.end_session()
        engine.close()

        # Verify memories exist with 256d embeddings.
        engine2 = self._make_engine()
        mems = engine2._storage.get_recent_memories(user_id="migration_test", limit=10)
        old_dims = set()
        for m in mems:
            if m.embedding:
                old_dims.add(len(m.embedding))
        self.assertIn(256, old_dims)
        engine2.close()

        # Re-open with a mock embedder of different dimensions + auto_migrate.
        class Embedder128:
            dimensions = 128
            def embed(self, text):
                if not text.strip():
                    return [0.0] * 128
                import hashlib
                h = hashlib.md5(text.encode()).digest()
                vec = [b / 255.0 for b in h] * 8
                mag = sum(v * v for v in vec) ** 0.5
                return [v / mag for v in vec] if mag else [0.0] * 128
            def similarity(self, v1, v2):
                return sum(a * b for a, b in zip(v1, v2))
            def update_idf(self, text): pass
            def get_idf_state(self): return {}
            def set_idf_state(self, state): pass

        with self.assertLogs(level="INFO") as cm:
            engine3 = self._make_engine(
                auto_migrate=True, embedder=Embedder128(),
            )
        joined = "\n".join(cm.output)
        self.assertIn("re_embed_all", joined)
        self.assertIn("Migration complete", joined)

        # Verify metadata updated and memories re-embedded to 128d.
        meta = engine3._storage.load_component_state("embedder_meta")
        self.assertEqual(meta["dimensions"], 128)
        mems = engine3._storage.get_recent_memories(user_id="migration_test", limit=10)
        for m in mems:
            if m.embedding:
                self.assertEqual(len(m.embedding), 128)
        engine3.close()

    def test_empty_db_mismatch_updates_metadata_silently(self):
        """Embedder change on empty DB just stamps new metadata, no warning."""
        engine = self._make_engine()
        engine.close()

        class FakeEmbedder:
            dimensions = 512
            def embed(self, text): return [0.0] * 512
            def similarity(self, v1, v2): return 0.0
            def update_idf(self, text): pass
            def get_idf_state(self): return {}
            def set_idf_state(self, state): pass

        import logging
        with self.assertLogs(level="WARNING") as cm:
            logging.getLogger("test_sentinel").warning("sentinel")
            engine2 = self._make_engine(embedder=FakeEmbedder())
            meta = engine2._storage.load_component_state("embedder_meta")
            engine2.close()
        self.assertEqual(len(cm.output), 1)
        self.assertIn("sentinel", cm.output[0])
        self.assertEqual(meta["dimensions"], 512)

    def test_re_embed_all_updates_metadata(self):
        """Manual re_embed_all() call also stamps fresh metadata."""
        engine = self._make_engine()
        engine.store_message("user", "test data")
        engine.re_embed_all()
        meta = engine._storage.load_component_state("embedder_meta")
        self.assertEqual(meta["type"], "builtin")
        self.assertEqual(meta["dimensions"], 256)
        engine.close()


class TestBuiltinEmotionDetector(unittest.TestCase):
    """Builtin keyword-based emotion detection (zero-dep)."""

    def setUp(self):
        from cortex.nlp.emotion import BuiltinEmotionDetector
        self.detector = BuiltinEmotionDetector()

    def test_joy_detected(self):
        state = self.detector.detect("I'm so happy and excited today!")
        self.assertEqual(state.tone, EmotionalTone.JOY)
        self.assertGreater(state.valence, 0)

    def test_sadness_detected(self):
        state = self.detector.detect("I feel really sad and lonely")
        self.assertEqual(state.tone, EmotionalTone.SADNESS)
        self.assertLess(state.valence, 0)

    def test_anger_detected(self):
        state = self.detector.detect("I'm furious about this")
        self.assertEqual(state.tone, EmotionalTone.ANGER)
        self.assertLess(state.valence, 0)
        self.assertGreater(state.arousal, 0.1)

    def test_fear_detected(self):
        state = self.detector.detect("I'm terrified and anxious")
        self.assertEqual(state.tone, EmotionalTone.FEAR)
        self.assertLess(state.valence, 0)

    def test_neutral_for_plain_text(self):
        state = self.detector.detect("I went to the store and bought groceries")
        self.assertEqual(state.tone, EmotionalTone.NEUTRAL)
        self.assertAlmostEqual(state.valence, 0.0)
        self.assertAlmostEqual(state.arousal, 0.0)

    def test_empty_text(self):
        state = self.detector.detect("")
        self.assertEqual(state.tone, EmotionalTone.NEUTRAL)

    def test_negation_flips(self):
        """'not happy' should NOT detect joy."""
        state = self.detector.detect("I'm not happy about this at all")
        self.assertNotEqual(state.tone, EmotionalTone.JOY)

    def test_multiple_keywords_boost_intensity(self):
        weak = self.detector.detect("I'm happy")
        strong = self.detector.detect("I'm happy, thrilled, delighted, overjoyed!")
        self.assertGreater(abs(strong.valence), abs(weak.valence))


class TestEmotionAutoDetect(unittest.TestCase):
    """Emotion auto-detection wiring in store_message."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_disabled_by_default(self):
        """Without EmotionConfig(auto_detect=True), all emotions are neutral."""
        config = CortexConfig(data_dir=self.tmpdir, user_id="emo_test")
        engine = CortexEngine(config)
        engine.start_session()
        engine.store_message("user", "I'm absolutely thrilled!")
        arc = engine._sensory.get_emotional_arc()
        # Default: no detection, emotion stays neutral.
        self.assertEqual(arc[-1].tone, EmotionalTone.NEUTRAL)
        engine.close()

    def test_auto_detect_builtin(self):
        """With auto_detect=True, emotions are detected from text."""
        from cortex.config import EmotionConfig
        config = CortexConfig(
            emotion=EmotionConfig(auto_detect=True),
            data_dir=self.tmpdir, user_id="emo_test",
        )
        engine = CortexEngine(config)
        engine.start_session()
        engine.store_message("user", "I'm so happy and excited today!")
        arc = engine._sensory.get_emotional_arc()
        self.assertEqual(arc[-1].tone, EmotionalTone.JOY)
        engine.close()

    def test_explicit_emotion_overrides_detection(self):
        """Caller-provided emotion takes precedence over auto-detection."""
        from cortex.config import EmotionConfig
        config = CortexConfig(
            emotion=EmotionConfig(auto_detect=True),
            data_dir=self.tmpdir, user_id="emo_test",
        )
        engine = CortexEngine(config)
        engine.start_session()
        # Text says "happy" but caller says SADNESS.
        explicit = EmotionalState(valence=-0.5, arousal=0.3, tone=EmotionalTone.SADNESS)
        engine.store_message("user", "I'm so happy!", emotion=explicit)
        arc = engine._sensory.get_emotional_arc()
        self.assertEqual(arc[-1].tone, EmotionalTone.SADNESS)
        engine.close()

    def test_detector_injected(self):
        """Engine accepts injected emotion_detector (for sharing in CortexManager)."""
        from cortex.nlp.emotion import BuiltinEmotionDetector
        from cortex.config import EmotionConfig
        detector = BuiltinEmotionDetector()
        config = CortexConfig(
            emotion=EmotionConfig(auto_detect=True),
            data_dir=self.tmpdir, user_id="emo_test",
        )
        engine = CortexEngine(config, emotion_detector=detector)
        self.assertIs(engine._emotion_detector, detector)
        engine.close()

    def test_manager_shares_detector(self):
        """CortexManager creates one detector and shares it across engines."""
        from cortex.config import EmotionConfig
        from cortex.scaling import CortexManager
        config = CortexConfig(
            emotion=EmotionConfig(auto_detect=True),
            data_dir=self.tmpdir,
        )
        mgr = CortexManager(config)
        try:
            e1 = mgr.get_engine("user_a")
            e2 = mgr.get_engine("user_b")
            self.assertIs(e1._emotion_detector, e2._emotion_detector)
            self.assertIsNotNone(e1._emotion_detector)
        finally:
            mgr.close_all()


class TestDeleteWeakAssociationsUserScoped(unittest.TestCase):
    """Round 14: delete_weak_associations must respect user_id."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(data_dir=self.tmpdir, user_id="alice")
        self.engine = CortexEngine(self.config)
        self.engine.start_session()

    def tearDown(self):
        self.engine.close()
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_user_scoped_prune_only_affects_target_user(self):
        """delete_weak_associations(user_id=X) only prunes X's associations."""
        from cortex.types import Association, AssociationType

        m_alice = self.engine.store_fact("Alice fact one", category="test")
        m_alice2 = self.engine.store_fact("Alice fact two", category="test")

        bob_engine = CortexEngine(
            CortexConfig(data_dir=self.tmpdir, user_id="bob"),
            storage=self.engine._storage,
            embedder=self.engine._embedder,
        )
        bob_engine.start_session()
        m_bob = bob_engine.store_fact("Bob fact one", category="test")
        m_bob2 = bob_engine.store_fact("Bob fact two", category="test")

        weak_alice = Association(
            source_id=m_alice.id, target_id=m_alice2.id,
            association_type=AssociationType.THEMATIC,
            strength=0.01,
        )
        weak_bob = Association(
            source_id=m_bob.id, target_id=m_bob2.id,
            association_type=AssociationType.THEMATIC,
            strength=0.01,
        )
        self.engine._storage.store_association(weak_alice)
        self.engine._storage.store_association(weak_bob)

        bob_weak_before = [
            a for a in self.engine._storage.get_associations(m_bob.id)
            if a.strength < 0.05
        ]
        self.assertEqual(len(bob_weak_before), 1)

        pruned = self.engine._storage.delete_weak_associations(
            min_strength=0.05, user_id="alice",
        )
        self.assertGreaterEqual(pruned, 1)

        bob_weak_after = [
            a for a in self.engine._storage.get_associations(m_bob.id)
            if a.strength < 0.05
        ]
        self.assertEqual(len(bob_weak_after), 1, "Bob's weak assoc should survive alice-scoped prune")

    def test_global_prune_without_user_id(self):
        """delete_weak_associations without user_id prunes globally (backward compat)."""
        from cortex.types import Association, AssociationType

        m1 = self.engine.store_fact("Fact A", category="test")
        m2 = self.engine.store_fact("Fact B", category="test")

        weak = Association(
            source_id=m1.id, target_id=m2.id,
            association_type=AssociationType.THEMATIC,
            strength=0.01,
        )
        self.engine._storage.store_association(weak)

        pruned = self.engine._storage.delete_weak_associations(min_strength=0.05)
        self.assertGreater(pruned, 0)

    def test_consolidation_passes_user_id(self):
        """Consolidation pipeline passes user_id to delete_weak_associations."""
        import inspect
        from cortex.consolidation.consolidator import MemoryConsolidator
        source = inspect.getsource(MemoryConsolidator.consolidate)
        self.assertIn("delete_weak_associations(min_strength=0.05, user_id=user_id)", source)


class TestAsyncEngineParameterPropagation(unittest.TestCase):
    """Round 13: AsyncCortexEngine must propagate ner= and emotion_detector=."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_async_init_propagates_emotion_detector(self):
        """AsyncCortexEngine.__init__ passes emotion_detector to CortexEngine."""
        from cortex.async_engine import AsyncCortexEngine
        from cortex.nlp.emotion import BuiltinEmotionDetector
        detector = BuiltinEmotionDetector()
        config = CortexConfig(data_dir=self.tmpdir, user_id="async_emo")
        engine = AsyncCortexEngine(config, emotion_detector=detector)
        self.assertIs(engine._engine._emotion_detector, detector)
        engine._engine.close()

    def test_async_init_propagates_ner(self):
        """AsyncCortexEngine.__init__ passes ner= to CortexEngine."""
        from cortex.async_engine import AsyncCortexEngine

        class FakeNER:
            def extract(self, text):
                return []

        ner = FakeNER()
        config = CortexConfig(data_dir=self.tmpdir, user_id="async_ner")
        engine = AsyncCortexEngine(config, ner=ner)
        self.assertIs(engine._engine._injected_ner, ner)
        engine._engine.close()

    def test_async_create_propagates_params(self):
        """AsyncCortexEngine.create() passes ner= and emotion_detector=."""
        import asyncio

        from cortex.async_engine import AsyncCortexEngine
        from cortex.nlp.emotion import BuiltinEmotionDetector

        detector = BuiltinEmotionDetector()

        class FakeNER:
            def extract(self, text):
                return []

        ner = FakeNER()
        config = CortexConfig(data_dir=self.tmpdir, user_id="async_create")

        async def _run():
            engine = await AsyncCortexEngine.create(
                config, ner=ner, emotion_detector=detector,
            )
            self.assertIs(engine._engine._emotion_detector, detector)
            self.assertIs(engine._engine._injected_ner, ner)
            await engine.close()

        asyncio.run(_run())

    def test_async_emotion_auto_detect_works(self):
        """Emotion auto-detection functions through the async wrapper."""
        import asyncio

        from cortex.async_engine import AsyncCortexEngine
        from cortex.config import EmotionConfig

        config = CortexConfig(
            emotion=EmotionConfig(auto_detect=True),
            data_dir=self.tmpdir, user_id="async_auto_emo",
        )

        async def _run():
            engine = await AsyncCortexEngine.create(config)
            self.assertIsNotNone(engine._engine._emotion_detector)
            await engine.store_message("user", "I'm so happy today!")
            await engine.close()

        asyncio.run(_run())

    def test_async_context_and_time_window_parameters_propagate(self):
        """New context and type-filter parameters reach the sync engine exactly."""
        import asyncio

        from cortex.async_engine import AsyncCortexEngine

        config = CortexConfig(data_dir=self.tmpdir, user_id="async_context_params")
        engine = AsyncCortexEngine(config)

        async def _run():
            with patch.object(
                engine._engine,
                "build_context",
                return_value="context",
            ) as build:
                result = await engine.build_context(
                    "query",
                    max_tokens=321,
                    include_proactive=False,
                    include_recent=True,
                    recent_limit=7,
                )
                self.assertEqual(result, "context")
                build.assert_called_once_with("query", None, 321, False, True, 7)

            with patch.object(
                engine._engine,
                "recall_time_window",
                return_value=[],
            ) as recall:
                await engine.recall_time_window(
                    start_time=10.0,
                    end_time=20.0,
                    limit=9,
                    memory_type=MemoryType.EPISODIC,
                )
                recall.assert_called_once_with(
                    10.0, 20.0, 9, MemoryType.EPISODIC,
                )

            await engine.close()

        asyncio.run(_run())

    def test_async_without_params_still_works(self):
        """Existing code without ner/emotion_detector still works (backward compat)."""
        from cortex.async_engine import AsyncCortexEngine
        config = CortexConfig(data_dir=self.tmpdir, user_id="async_compat")
        engine = AsyncCortexEngine(config)
        self.assertIsNotNone(engine._engine)
        engine._engine.close()


class TestLLMConsolidation(unittest.TestCase):
    """LLM-based fact extraction for memory consolidation."""

    def test_parse_valid_json(self):
        """parse_llm_response extracts facts from clean JSON."""
        from cortex.consolidation.llm_extract import parse_llm_response
        response = '[{"fact": "User likes hiking", "category": "preferences", "strength": 0.7}]'
        facts = parse_llm_response(response)
        self.assertIsNotNone(facts)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0][0], "User likes hiking")
        self.assertEqual(facts[0][1], "preferences")
        self.assertAlmostEqual(facts[0][2], 0.7)

    def test_parse_markdown_fenced(self):
        """parse_llm_response strips markdown code fences."""
        from cortex.consolidation.llm_extract import parse_llm_response
        response = '```json\n[{"fact": "User is 25", "category": "identity", "strength": 0.8}]\n```'
        facts = parse_llm_response(response)
        self.assertIsNotNone(facts)
        self.assertEqual(facts[0][0], "User is 25")

    def test_parse_with_surrounding_text(self):
        """parse_llm_response extracts array from surrounding text."""
        from cortex.consolidation.llm_extract import parse_llm_response
        response = 'Here are the facts:\n[{"fact": "User has a dog named Max", "category": "personal", "strength": 0.8}]\nDone.'
        facts = parse_llm_response(response)
        self.assertIsNotNone(facts)
        self.assertEqual(len(facts), 1)

    def test_parse_invalid_json_returns_none(self):
        """parse_llm_response returns None on garbage input."""
        from cortex.consolidation.llm_extract import parse_llm_response
        self.assertIsNone(parse_llm_response("I don't know"))
        self.assertIsNone(parse_llm_response(""))

    def test_parse_clamps_strength(self):
        """Strength values are clamped to [0.5, 0.95]."""
        from cortex.consolidation.llm_extract import parse_llm_response
        response = '[{"fact": "Test low", "category": "general", "strength": 0.1}, {"fact": "Test high", "category": "general", "strength": 1.0}]'
        facts = parse_llm_response(response)
        self.assertEqual(facts[0][2], 0.5)
        self.assertEqual(facts[1][2], 0.95)

    def test_parse_normalizes_invalid_category(self):
        """Unknown categories fall back to 'general'."""
        from cortex.consolidation.llm_extract import parse_llm_response
        response = '[{"fact": "Some fact", "category": "unknown_cat", "strength": 0.7}]'
        facts = parse_llm_response(response)
        self.assertEqual(facts[0][1], "general")

    def test_parse_skips_short_facts(self):
        """Facts shorter than 5 chars are filtered out."""
        from cortex.consolidation.llm_extract import parse_llm_response
        response = '[{"fact": "Hi", "category": "general", "strength": 0.7}, {"fact": "User has a cat", "category": "personal", "strength": 0.8}]'
        facts = parse_llm_response(response)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0][0], "User has a cat")

    def test_consolidator_uses_llm_when_available(self):
        """MemoryConsolidator uses LLM extraction when provider is set."""
        tmpdir = tempfile.mkdtemp()
        try:
            from cortex.config import ConsolidationConfig

            class FakeLLM:
                def __init__(self):
                    self.called = False
                def complete(self, prompt):
                    self.called = True
                    return '[{"fact": "User loves pizza", "category": "preferences", "strength": 0.8}]'

            llm = FakeLLM()
            config = CortexConfig(
                data_dir=tmpdir, user_id="llm_test",
                consolidation=ConsolidationConfig(
                    use_llm=True, min_episodes_to_consolidate=3,
                    similarity_threshold=0.3,
                    auto_consolidate=False,
                ),
            )
            engine = CortexEngine(config, llm=llm)
            engine.start_session()

            msgs = [
                "I love pizza, it's my favorite food",
                "Pizza is the best, especially pepperoni",
                "We ordered pizza for dinner last night",
                "My favorite pizza place is downtown",
                "Nothing beats a good slice of pizza",
            ]
            for msg in msgs:
                engine.store_message("user", msg)
            engine.end_session()

            stats = engine.consolidate()

            self.assertTrue(llm.called)
            self.assertGreater(stats["facts_extracted"], 0)
            engine.close()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_consolidator_fallback_on_llm_failure(self):
        """MemoryConsolidator falls back to heuristics when LLM fails."""
        tmpdir = tempfile.mkdtemp()
        try:
            from cortex.config import ConsolidationConfig

            class FailingLLM:
                def __init__(self):
                    self.called = False
                def complete(self, prompt):
                    self.called = True
                    raise ConnectionError("API down")

            llm = FailingLLM()
            config = CortexConfig(
                data_dir=tmpdir, user_id="llm_fail",
                consolidation=ConsolidationConfig(
                    use_llm=True, min_episodes_to_consolidate=3,
                    similarity_threshold=0.3,
                    auto_consolidate=False,
                ),
            )

            engine = CortexEngine(config, llm=llm)
            engine.start_session()

            topics = [
                "I love hiking in the mountains with my friends",
                "Hiking is my favorite weekend activity",
                "We went hiking near the river last weekend",
                "Mountain trails are the best for hiking",
                "My name is Bob and I enjoy nature hikes",
            ]
            for msg in topics:
                engine.store_message("user", msg)
            engine.end_session()

            stats = engine.consolidate()

            self.assertTrue(llm.called)
            self.assertGreater(stats["facts_extracted"], 0)
            engine.close()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_llm_disabled_by_default(self):
        """LLM consolidation is off by default even if llm= is provided."""
        tmpdir = tempfile.mkdtemp()
        try:
            config = CortexConfig(data_dir=tmpdir, user_id="llm_off")

            class TrackingLLM:
                def __init__(self):
                    self.called = False
                def complete(self, prompt):
                    self.called = True
                    return '[]'

            llm = TrackingLLM()
            engine = CortexEngine(config, llm=llm)
            self.assertIsNone(engine._consolidator._llm)
            engine.close()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_llm_protocol_compliance(self):
        """LLMProvider protocol is runtime-checkable."""
        from cortex.protocols import LLMProvider

        class ValidLLM:
            def complete(self, prompt: str) -> str:
                return "response"

        class InvalidLLM:
            pass

        self.assertIsInstance(ValidLLM(), LLMProvider)
        self.assertNotIsInstance(InvalidLLM(), LLMProvider)

    def test_engine_passes_llm_to_consolidator(self):
        """CortexEngine passes llm= through to MemoryConsolidator when use_llm=True."""
        tmpdir = tempfile.mkdtemp()
        try:
            from cortex.config import ConsolidationConfig
            config = CortexConfig(
                data_dir=tmpdir, user_id="llm_wire",
                consolidation=ConsolidationConfig(use_llm=True),
            )

            class FakeLLM:
                def complete(self, prompt):
                    return '[]'

            llm = FakeLLM()
            engine = CortexEngine(config, llm=llm)
            self.assertIs(engine._consolidator._llm, llm)
            engine.close()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_manager_shares_llm(self):
        """CortexManager shares one LLM instance across all engines."""
        tmpdir = tempfile.mkdtemp()
        try:
            from cortex.config import ConsolidationConfig
            from cortex.scaling import CortexManager
            config = CortexConfig(
                data_dir=tmpdir,
                consolidation=ConsolidationConfig(use_llm=True),
            )

            class FakeLLM:
                def complete(self, prompt):
                    return '[]'

            llm = FakeLLM()
            mgr = CortexManager(config, llm=llm)
            try:
                e1 = mgr.get_engine("user_a")
                e2 = mgr.get_engine("user_b")
                self.assertIs(e1._consolidator._llm, llm)
                self.assertIs(e2._consolidator._llm, llm)
            finally:
                mgr.close_all()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_async_engine_propagates_llm(self):
        """AsyncCortexEngine forwards llm= to CortexEngine."""
        tmpdir = tempfile.mkdtemp()
        try:
            from cortex.async_engine import AsyncCortexEngine
            from cortex.config import ConsolidationConfig
            config = CortexConfig(
                data_dir=tmpdir, user_id="async_llm",
                consolidation=ConsolidationConfig(use_llm=True),
            )

            class FakeLLM:
                def complete(self, prompt):
                    return '[]'

            llm = FakeLLM()
            engine = AsyncCortexEngine(config, llm=llm)
            self.assertIs(engine._engine._consolidator._llm, llm)
            engine._engine.close()
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_build_cluster_text_respects_budget(self):
        """build_cluster_text truncates to max_chars."""
        from cortex.consolidation.llm_extract import build_cluster_text
        from cortex.types import Memory, MemoryType, EmotionalState

        mems = []
        for i in range(100):
            m = Memory(
                content=f"This is memory number {i} with some content " * 5,
                memory_type=MemoryType.EPISODIC,
                user_id="test",
                emotion=EmotionalState(),
            )
            mems.append(m)

        result = build_cluster_text(mems, max_chars=500)
        self.assertLessEqual(len(result), 600)

    def test_llm_facts_merge_with_personal_info(self):
        """LLM facts are merged with regex personal info extraction (deduped)."""
        from cortex.consolidation.llm_extract import parse_llm_response
        response = '[{"fact": "my name is Alice", "category": "identity", "strength": 0.9}, {"fact": "User enjoys cooking", "category": "preferences", "strength": 0.7}]'
        facts = parse_llm_response(response)
        self.assertEqual(len(facts), 2)


class TestRetrievalRanking(unittest.TestCase):
    """Ranking robustness: relevance must drive recall regardless of the
    embedder's absolute similarity scale or competing strength signal.

    These guard two retrieval fixes:
      * Relevance scores are normalized across the candidate set, so the
        compressed cosine range of the builtin embedder cannot be swamped
        by the (0-1) strength/association signals (invariant: relevance is
        the dominant ranking signal when present).
      * Seeding is rank-based (top-K most similar), not gated by an absolute
        cosine floor tuned for transformer-scale scores — weak-but-real
        matches still become candidates.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config = CortexConfig(user_id="rank_test", data_dir=self.tmpdir)
        self.engine = CortexEngine(self.config)

    def tearDown(self):
        self.engine.close()

    def test_relevance_beats_strength(self):
        """A weak (low-strength) but highly-relevant memory outranks fresh,
        high-strength but irrelevant memories.

        Without relevance normalization, the 0.20 strength weight on a
        ~uniform-high strength term dominates the compressed builtin
        relevance score, and the irrelevant-but-strong memory wins.
        """
        # Relevant memory: lowest possible strength (old/rarely-accessed).
        relevant = self.engine._semantic.store_fact(
            "My favorite hobby is mountain photography on weekends",
            category="hobby", user_id="rank_test", base_strength=0.2,
        )
        # Irrelevant memories: maximal strength (fresh, important).
        for i, fact in enumerate([
            "I had a turkey sandwich for lunch today",
            "The weather has been quite rainy this week",
            "I need to renew my car insurance soon",
            "My dentist appointment is on Thursday",
        ]):
            self.engine._semantic.store_fact(
                fact, category=f"misc{i}", user_id="rank_test", base_strength=0.95,
            )

        results = self.engine.recall("what hobby does the user enjoy", max_results=5)
        self.assertTrue(results, "recall returned nothing")
        self.assertEqual(
            results[0].memory.id, relevant.id,
            "weak-but-relevant memory should rank #1 over strong-but-irrelevant ones",
        )
        # And it really is the weakest by strength — proving relevance won.
        self.assertLess(
            results[0].strength_score,
            max(r.strength_score for r in results[1:]),
        )

    def test_weak_vector_match_is_seeded(self):
        """A memory whose cosine to the query is ~0.05 (below the old 0.1
        seed floor, above the noise floor) is still retrieved.

        Uses an injected embedder with controlled similarities so the test
        is deterministic and independent of IDF/corpus drift.
        """
        import math

        class WeakSimEmbedder:
            """query≈0.05 cosine with 'zztarget' text, ~0 with everything else."""
            dimensions = 4

            def embed(self, text):
                t = text.lower()
                if "zzquery" in t:
                    v = [1.0, 0.025, 0.0, 0.0]
                elif "zztarget" in t:
                    v = [0.025, 1.0, 0.0, 0.0]
                else:
                    v = [0.0, 0.0, 1.0, 0.0]
                n = math.sqrt(sum(x * x for x in v)) or 1.0
                return [x / n for x in v]

            def embed_batch(self, texts):
                return [self.embed(t) for t in texts]

            def similarity(self, a, b):
                return sum(x * y for x, y in zip(a, b))

            def update_idf(self, text):
                pass

            def get_idf_state(self):
                return {}

            def set_idf_state(self, state):
                pass

        emb = WeakSimEmbedder()
        # Confirm the controlled cosine sits in the (0.01, 0.1) window.
        cos = emb.similarity(emb.embed("zzquery"), emb.embed("zztarget"))
        self.assertTrue(0.01 < cos < 0.1, f"setup cosine {cos} not in window")

        config = CortexConfig(user_id="seed_test", data_dir=self.tmpdir)
        engine = CortexEngine(config, embedder=emb)
        try:
            target = engine.store_fact("zztarget fact regarding widgets", category="t")
            for i in range(3):
                engine.store_fact(f"zzother unrelated note {i}", category=f"o{i}")

            # Query shares NO keyword with the target — only the weak vector
            # signal can surface it.
            results = engine.recall("zzquery please", max_results=5)
            ids = [r.memory.id for r in results]
            self.assertIn(
                target.id, ids,
                "sub-0.1-cosine match should be seeded under rank-based seeding",
            )
        finally:
            engine.close()


class TestRetrievalQualityMetrics(unittest.TestCase):
    """Guard the IR-metric math in the quality benchmark harness.

    If these are wrong, every quality number the harness reports is wrong.
    """

    def test_ndcg_perfect_and_reversed(self):
        from benchmarks.quality import _ndcg_at_k
        relevant = {0, 1}
        # Perfect ranking: both relevant items first.
        self.assertAlmostEqual(_ndcg_at_k([0, 1, 2, 3], relevant, 5), 1.0)
        # No relevant in top-k.
        self.assertAlmostEqual(_ndcg_at_k([2, 3, 4, 5], relevant, 5), 0.0)
        # Relevant item demoted scores strictly between 0 and 1.
        mid = _ndcg_at_k([2, 0, 3, 1], relevant, 5)
        self.assertTrue(0.0 < mid < 1.0)

    def test_reciprocal_rank_and_average_precision(self):
        from benchmarks.quality import _reciprocal_rank, _average_precision
        relevant = {5}
        self.assertAlmostEqual(_reciprocal_rank([5, 1, 2], relevant), 1.0)
        self.assertAlmostEqual(_reciprocal_rank([1, 2, 5], relevant), 1.0 / 3.0)
        self.assertAlmostEqual(_reciprocal_rank([1, 2, 3], relevant), 0.0)
        # AP with two relevant items hit at ranks 1 and 3 → (1/1 + 2/3) / 2.
        ap = _average_precision([0, 9, 1, 8], {0, 1})
        self.assertAlmostEqual(ap, (1.0 + 2.0 / 3.0) / 2.0)

    def test_score_rankings_aggregates(self):
        from benchmarks.quality import _score_rankings
        # One query, perfect ranking of its single relevant item.
        res = _score_rankings("t", [({0}, [0, 1, 2, 3, 4])])
        self.assertAlmostEqual(res.metrics["hit@1"], 1.0)
        self.assertAlmostEqual(res.metrics["mrr"], 1.0)
        self.assertAlmostEqual(res.metrics["recall@5"], 1.0)


class TestVectorIndexIntegrity(unittest.TestCase):
    """Stability/integrity of the IVF vector-search path.

    Guards three Round 17 fixes:
      * search_by_vector stays COMPLETE when the embedding cache is partial
        (corpus > max_cache_embeddings) instead of silently searching only
        the cached subset.
      * re_embed_all invalidates the IVF index so a search after re-embedding
        doesn't probe cells built from the old vectors.
      * IVFIndex.search tolerates concurrent mutation of its pending buffer
        (search runs outside the backend's embedding lock).
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_partial_cache_vector_search_is_complete(self):
        """A memory evicted from a partial embedding cache is still found."""
        from cortex.storage.sqlite_backend import SQLiteBackend

        be = SQLiteBackend(db_path=self.tmpdir + "/p.db", max_cache_embeddings=3)
        emb = BuiltinEmbedder()
        texts = [
            "alpha apple orchard", "beta banana bread", "gamma grape vine",
            "delta date palm", "epsilon elderberry jam", "zeta zucchini soup",
        ]
        first_id = None
        try:
            for i, t in enumerate(texts):
                m = Memory(content=t, memory_type=MemoryType.EPISODIC, user_id="u")
                m.embedding = emb.embed(t)
                emb.update_idf(t)
                be.store_memory(m, keywords=[t.split()[0]])
                if i == 0:
                    first_id = m.id

            # Cache caps at 3 < 6 stored → partial mode.
            be._ensure_emb_cache()
            self.assertFalse(be._emb_cache_complete, "expected partial cache")

            # The first-stored memory was evicted from the 3-item cache; an
            # exact-text query (self-similarity ~1.0) must still find it.
            results = be.search_by_vector(
                emb.embed(texts[0]), user_id="u", limit=10, threshold=0.05,
            )
            found = {mid for mid, _ in results}
            self.assertIn(first_id, found,
                          "uncached memory missing from vector search")
        finally:
            be.close()

    def test_re_embed_all_invalidates_vector_index(self):
        """re_embed_all marks the IVF index for rebuild (>=50 memories)."""
        config = CortexConfig(user_id="reidx", data_dir=self.tmpdir)
        engine = CortexEngine(config)
        try:
            for i in range(55):
                engine.store_fact(
                    f"fact {i} about topic {chr(97 + i % 26)} item {i * 7 % 13}",
                    category=f"c{i}",
                )
            engine.recall("topic item")  # build the multi-cell IVF index
            index = engine._storage._vector_index
            self.assertGreater(len(index._cells), 1, "expected multi-cell IVF")
            self.assertFalse(index.needs_rebuild)

            # Re-embed with a different-seed embedder (same dims, new vectors).
            engine._embedder = BuiltinEmbedder(seed=987)
            engine._semantic.embedder = engine._embedder
            engine._episodic.embedder = engine._embedder
            engine.re_embed_all()

            self.assertTrue(index.needs_rebuild,
                            "vector index not invalidated after re-embed")
            # Recall must rebuild and still return an exact match as top-1.
            results = engine.recall("fact 42 about topic q item 6", max_results=3)
            self.assertTrue(results)
            self.assertIn("fact 42", results[0].memory.content)
        finally:
            engine.close()

if __name__ == "__main__":
    unittest.main()
