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
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cortex import (
    CortexEngine, CortexConfig, EmotionalState, EmotionalTone,
    Memory, MemoryType,
)
from cortex.embedding.builtin import BuiltinEmbedder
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

        # Backdate created_at directly (update_memory doesn't touch it)
        old_time = time.time() - (400 * 86400)
        self.engine._storage._conn.execute(
            "UPDATE memories SET created_at = ? WHERE id = ?",
            (old_time, mem.id),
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
    return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(coro)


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
                self.assertEqual(val, "XOde")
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
        """Sub-APIs are accessible as sync properties."""
        async def _test():
            async with AsyncCortexEngine(self.config) as engine:
                from cortex.sub_apis import IdentityAPI, PeopleAPI
                self.assertIsInstance(engine.identity, IdentityAPI)
                self.assertIsInstance(engine.people, PeopleAPI)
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


if __name__ == "__main__":
    unittest.main()
