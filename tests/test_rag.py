"""
tests/test_rag.py — Tests for rag.py (RAG pipeline)
=====================================================
These tests verify the full RAG pipeline — ChromaDB loading, vector search,
prompt building, and the ask_recipe_question() orchestrator.

All IBM API calls are mocked — these tests run without real credentials
or any network connection.

ChromaDB is built in a temporary folder (pytest's tmp_path fixture) so
the tests never touch the real .chroma/ database.

Run with: pytest tests/test_rag.py -v

IMPORTANT: requires chromadb and sentence-transformers to be installed.
  pip install chromadb sentence-transformers
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Windows SQLite patch — must appear before any chromadb import
# (matches the patch at the top of rag.py)
# ---------------------------------------------------------------------------
try:
    __import__("pysqlite3")
    import sys as _sys
    _sys.modules["sqlite3"] = _sys.modules.pop("pysqlite3")
except ImportError:
    pass

import pytest
from unittest.mock import patch, MagicMock

# ---------------------------------------------------------------------------
# Attempt to import rag modules — skip entire file if packages are missing
# ---------------------------------------------------------------------------
try:
    import rag
    import granite
    _PACKAGES_AVAILABLE = True
except ImportError as _err:
    _PACKAGES_AVAILABLE = False
    _IMPORT_MSG = str(_err)

pytestmark = pytest.mark.skipif(
    not _PACKAGES_AVAILABLE,
    reason=f"Required packages not installed. Run: pip install -r requirements.txt",
)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(scope="module")
def tmp_chroma(tmp_path_factory):
    """
    Provide a temporary ChromaDB path for the entire test module.

    Why scope="module"?
        Loading the sentence-transformer embedding model takes ~2 seconds.
        Using module scope means it loads only once for all tests, not once
        per test.

    Why tmp_path_factory?
        Each test module gets its own temp folder.
        This keeps tests isolated from the real .chroma/ database.
    """
    return str(tmp_path_factory.mktemp("chroma"))


@pytest.fixture(scope="module")
def populated_chroma(tmp_chroma):
    """
    Load all recipes into a temporary ChromaDB and return the path.
    This fixture is reused by all tests that need a populated collection.
    """
    count = rag.load_recipes_to_chroma(chroma_path=tmp_chroma)
    assert count > 0, "load_recipes_to_chroma() should return > 0 for 41 recipes"
    return tmp_chroma


# ===========================================================================
# load_recipes_to_chroma
# ===========================================================================

class TestLoadRecipesToChroma:
    def test_returns_positive_count(self, tmp_chroma):
        """Should return a positive integer — the number of indexed recipes."""
        count = rag.load_recipes_to_chroma(chroma_path=tmp_chroma)
        assert isinstance(count, int)
        assert count > 0

    def test_returns_41_for_full_dataset(self, tmp_chroma):
        """The full dataset has 41 recipes — collection should contain 41."""
        count = rag.load_recipes_to_chroma(chroma_path=tmp_chroma)
        assert count == 41

    def test_idempotent_second_call(self, tmp_chroma):
        """Calling twice should not create duplicates — count stays the same."""
        count1 = rag.load_recipes_to_chroma(chroma_path=tmp_chroma)
        count2 = rag.load_recipes_to_chroma(chroma_path=tmp_chroma)
        assert count1 == count2

    def test_force_rebuild_repopulates(self, tmp_chroma):
        """force_rebuild=True should delete and repopulate, same final count."""
        count = rag.load_recipes_to_chroma(chroma_path=tmp_chroma, force_rebuild=True)
        assert count == 41


# ===========================================================================
# retrieve_context
# ===========================================================================

class TestRetrieveContext:
    def test_returns_list(self, populated_chroma):
        """Should always return a list (possibly empty)."""
        result = rag.retrieve_context("chicken recipe", chroma_path=populated_chroma)
        assert isinstance(result, list)

    def test_returns_dicts_with_correct_keys(self, populated_chroma):
        """Each result dict must have 'text', 'metadata', 'distance' keys."""
        results = rag.retrieve_context("chicken", chroma_path=populated_chroma)
        assert len(results) > 0
        for item in results:
            assert "text" in item
            assert "metadata" in item
            assert "distance" in item

    def test_text_is_string(self, populated_chroma):
        """The 'text' field must be a non-empty string."""
        results = rag.retrieve_context("potato", chroma_path=populated_chroma)
        for item in results:
            assert isinstance(item["text"], str)
            assert len(item["text"]) > 0

    def test_metadata_has_recipe_id(self, populated_chroma):
        """Metadata must contain recipe_id and name fields."""
        results = rag.retrieve_context("dal", chroma_path=populated_chroma)
        for item in results:
            meta = item["metadata"]
            assert "recipe_id" in meta
            assert "name" in meta

    def test_distance_is_float(self, populated_chroma):
        """Distance must be a float (cosine similarity distance 0 to 2)."""
        results = rag.retrieve_context("rice lentils", chroma_path=populated_chroma)
        for item in results:
            assert isinstance(item["distance"], float)
            assert 0.0 <= item["distance"] <= 2.0

    def test_n_results_clamped_to_collection_size(self, populated_chroma):
        """Requesting more results than the collection has should not crash."""
        results = rag.retrieve_context("recipe", n_results=9999, chroma_path=populated_chroma)
        assert len(results) <= 41  # Can't return more than what's in the collection

    def test_empty_query_returns_empty(self, populated_chroma):
        """An empty query must return an empty list."""
        result = rag.retrieve_context("", chroma_path=populated_chroma)
        assert result == []

    def test_whitespace_query_returns_empty(self, populated_chroma):
        """A whitespace-only query must return an empty list."""
        result = rag.retrieve_context("   ", chroma_path=populated_chroma)
        assert result == []

    def test_diet_filter_vegan(self, populated_chroma):
        """With diet_filter='vegan', all results must have diet_type='vegan'."""
        results = rag.retrieve_context(
            "rice dish",
            chroma_path=populated_chroma,
            diet_filter="vegan",
        )
        for item in results:
            assert item["metadata"]["diet_type"] == "vegan", (
                f"Expected vegan, got: {item['metadata']['diet_type']} "
                f"for recipe: {item['metadata']['name']}"
            )

    def test_semantic_search_finds_related(self, populated_chroma):
        """
        A query about 'Bengali potato dish' should find recipes related to
        Bengali cuisine or potato-based recipes — not an empty result.
        """
        results = rag.retrieve_context("Bengali potato dish", chroma_path=populated_chroma)
        assert len(results) > 0


# ===========================================================================
# build_prompt
# ===========================================================================

class TestBuildPrompt:
    def _make_context_chunk(self, name="Test Recipe", text="Some recipe text."):
        return {
            "text":     text,
            "metadata": {"recipe_id": "TEST-001", "name": name, "diet_type": "vegan"},
            "distance": 0.12,
        }

    def test_returns_string(self):
        result = rag.build_prompt("What can I cook?", [])
        assert isinstance(result, str)

    def test_contains_question(self):
        query = "How do I make Aloo Posto?"
        result = rag.build_prompt(query, [])
        assert "Aloo Posto" in result

    def test_contains_recipe_context(self):
        chunks = [self._make_context_chunk("Khichuri", "Rice and lentils dish")]
        result = rag.build_prompt("rice dish", chunks)
        assert "Khichuri" in result or "Rice and lentils" in result

    def test_contains_system_instruction(self):
        """The prompt must include the system-role instruction."""
        result = rag.build_prompt("test", [])
        assert "SmartChef AI" in result

    def test_empty_context_fallback_message(self):
        """When no context chunks are provided, the prompt must still indicate this."""
        result = rag.build_prompt("vegan breakfast", [])
        assert "No matching" in result or "not found" in result.lower()

    def test_bengali_language_instruction(self):
        """When language='bengali', the prompt must contain Bengali text."""
        result = rag.build_prompt("rice", [], user_context={"language": "bengali"})
        # Should contain Bengali characters or Bangla keyword
        assert any(ord(c) > 2432 for c in result)  # Bengali Unicode range

    def test_user_context_diet_included(self):
        """Available ingredients and diet from user_context should appear in prompt."""
        ctx = {"available_ingredients": ["rice", "potato"], "diet_preference": "vegan"}
        result = rag.build_prompt("what can I cook?", [], user_context=ctx)
        assert "rice" in result.lower() or "potato" in result.lower()

    def test_no_double_answer_section(self):
        """The [Answer] section should appear exactly once."""
        result = rag.build_prompt("test", [])
        assert result.count("[Answer]") == 1


# ===========================================================================
# get_collection_info
# ===========================================================================

class TestGetCollectionInfo:
    def test_returns_dict(self, populated_chroma):
        info = rag.get_collection_info(chroma_path=populated_chroma)
        assert isinstance(info, dict)

    def test_has_count_key(self, populated_chroma):
        info = rag.get_collection_info(chroma_path=populated_chroma)
        assert "count" in info
        assert isinstance(info["count"], int)

    def test_has_ready_key(self, populated_chroma):
        info = rag.get_collection_info(chroma_path=populated_chroma)
        assert "ready" in info
        assert isinstance(info["ready"], bool)

    def test_ready_is_true_when_populated(self, populated_chroma):
        info = rag.get_collection_info(chroma_path=populated_chroma)
        assert info["ready"] is True

    def test_count_is_41_for_full_dataset(self, populated_chroma):
        info = rag.get_collection_info(chroma_path=populated_chroma)
        assert info["count"] == 41

    def test_empty_path_returns_not_ready(self, tmp_path):
        """An empty chroma folder should return ready=False."""
        empty_path = str(tmp_path / "empty_chroma")
        info = rag.get_collection_info(chroma_path=empty_path)
        assert info["ready"] is False


# ===========================================================================
# ask_recipe_question  (IBM API mocked)
# ===========================================================================

class TestAskRecipeQuestion:
    """
    Tests for the main public function ask_recipe_question().

    The IBM Granite API is always mocked here — these tests run without
    real credentials and without network access.
    """

    def _mock_granite(self, response_text="Mocked AI answer about recipes."):
        """Return a patcher that replaces granite.generate_response."""
        return patch.object(
            granite,
            "generate_response",
            return_value=response_text,
        )

    def test_returns_string(self, populated_chroma):
        """The function must always return a string."""
        with self._mock_granite():
            result = rag.ask_recipe_question(
                "What can I cook with chicken?",
                chroma_path=populated_chroma,
            )
        assert isinstance(result, str)

    def test_non_empty_response(self, populated_chroma):
        """The response must not be empty."""
        with self._mock_granite("Recipe: Chicken Curry is a great option."):
            result = rag.ask_recipe_question(
                "chicken recipe",
                chroma_path=populated_chroma,
            )
        assert len(result) > 0

    def test_returns_mock_text(self, populated_chroma):
        """The returned text must be what the mocked granite returned."""
        expected = "Here is a great Bengali recipe for you."
        with self._mock_granite(expected):
            result = rag.ask_recipe_question(
                "Bengali recipe",
                chroma_path=populated_chroma,
            )
        assert result == expected

    def test_empty_query_returns_guidance(self, populated_chroma):
        """An empty query must return a guidance string — no API call."""
        with self._mock_granite() as mock_fn:
            result = rag.ask_recipe_question("", chroma_path=populated_chroma)
        # The guard should fire before calling granite
        assert isinstance(result, str)
        assert len(result) > 0
        mock_fn.assert_not_called()

    def test_whitespace_query_returns_guidance(self, populated_chroma):
        """A whitespace-only query must not call the API."""
        with self._mock_granite() as mock_fn:
            result = rag.ask_recipe_question("   ", chroma_path=populated_chroma)
        assert isinstance(result, str)
        mock_fn.assert_not_called()

    def test_with_diet_filter_in_context(self, populated_chroma):
        """Should pass diet_preference from user_context into retrieve_context."""
        user_context = {
            "diet_preference": "vegan",
            "available_ingredients": ["rice", "potato"],
            "language": "english",
        }
        with self._mock_granite("Vegan recipe answer"):
            result = rag.ask_recipe_question(
                "vegan recipe",
                user_context=user_context,
                chroma_path=populated_chroma,
            )
        assert isinstance(result, str)

    def test_with_bengali_language_context(self, populated_chroma):
        """Should not raise when language='bengali' is in user_context."""
        user_context = {"language": "bengali"}
        with self._mock_granite("বাংলায় রেসিপি"):
            result = rag.ask_recipe_question(
                "rice dish",
                user_context=user_context,
                chroma_path=populated_chroma,
            )
        assert isinstance(result, str)

    def test_granite_error_returned_as_string(self, populated_chroma):
        """If granite returns an error string, ask_recipe_question passes it through."""
        error_msg = "🔑 IBM Authentication Error (HTTP 401) — test"
        with self._mock_granite(error_msg):
            result = rag.ask_recipe_question(
                "dal recipe",
                chroma_path=populated_chroma,
            )
        assert result == error_msg


# ===========================================================================
# rebuild_collection
# ===========================================================================

class TestRebuildCollection:
    def test_returns_success_string(self, tmp_chroma):
        result = rag.rebuild_collection(chroma_path=tmp_chroma)
        assert isinstance(result, str)
        assert "✅" in result or "successfully" in result.lower()

    def test_contains_count(self, tmp_chroma):
        result = rag.rebuild_collection(chroma_path=tmp_chroma)
        # Should mention how many documents were indexed
        assert "41" in result
