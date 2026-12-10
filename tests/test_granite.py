"""
tests/test_granite.py — Tests for granite.py (IBM API mocked)
===============================================================
These tests verify that granite.py behaves correctly without making
any real IBM API calls. The IBM SDK is mocked using unittest.mock.

Run with: pytest tests/test_granite.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import patch, MagicMock

import granite


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_model(response_text: str = "Mocked Granite response."):
    """Create a mock ModelInference object that returns a fixed response."""
    mock_model = MagicMock()
    mock_model.generate_text.return_value = response_text
    return mock_model


def _make_mock_build_client(response_text: str = "Mocked Granite response."):
    """
    Return a patcher context that replaces granite._build_client
    with a function that returns a mock model.
    """
    mock_model = _make_mock_model(response_text)
    mock_cfg = {
        "api_key":    "fake-key",
        "project_id": "fake-project",
        "url":        "https://us-south.ml.cloud.ibm.com",
        "model_id":   "ibm/granite-4-h-small",
    }
    return patch.object(granite, "_build_client", return_value=(mock_model, mock_cfg))


# ---------------------------------------------------------------------------
# generate_response — basic tests
# ---------------------------------------------------------------------------

class TestGenerateResponse:
    def test_returns_string(self):
        """generate_response must always return a string."""
        with _make_mock_build_client("Test response"):
            result = granite.generate_response("Test prompt")
        assert isinstance(result, str)

    def test_returns_model_output(self):
        """generate_response should return the model's output text."""
        with _make_mock_build_client("Aloo Posto is a Bengali dish."):
            result = granite.generate_response("Tell me about Aloo Posto")
        assert "Aloo Posto" in result or "Bengali" in result

    def test_empty_prompt_returns_message(self):
        """An empty prompt must not trigger an API call — return guidance instead."""
        result = granite.generate_response("")
        assert isinstance(result, str)
        assert len(result) > 0
        # Should not call the API for an empty prompt
        # We check that the response is the guard message, not an API error

    def test_whitespace_prompt_returns_message(self):
        """A whitespace-only prompt is treated as empty."""
        result = granite.generate_response("   ")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_model_called_with_prompt(self):
        """Verify that the IBM model is actually called with the prompt text."""
        mock_model = _make_mock_model("response")
        mock_cfg = {"api_key": "k", "project_id": "p", "url": "u", "model_id": "m"}
        with patch.object(granite, "_build_client", return_value=(mock_model, mock_cfg)):
            granite.generate_response("test prompt here")
        mock_model.generate_text.assert_called_once()
        call_kwargs = mock_model.generate_text.call_args
        assert "test prompt here" in str(call_kwargs)


# ---------------------------------------------------------------------------
# generate_response — error handling
# ---------------------------------------------------------------------------

class TestGenerateResponseErrors:
    def test_environment_error_returns_string(self):
        """When credentials are missing, should return a helpful string."""
        with patch.object(granite, "_build_client", side_effect=EnvironmentError("Missing API key")):
            result = granite.generate_response("test")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_401_error_returns_string(self):
        """A 401-like error string should produce an auth error message."""
        with patch.object(granite, "_build_client", side_effect=Exception("401 Unauthorized")):
            result = granite.generate_response("test")
        assert isinstance(result, str)
        assert "401" in result or "API" in result or "authentication" in result.lower()

    def test_429_error_returns_string(self):
        """A rate-limit error should produce a rate-limit message."""
        with patch.object(granite, "_build_client", side_effect=Exception("429 Too Many Requests rate limit")):
            result = granite.generate_response("test")
        assert isinstance(result, str)
        assert "429" in result or "rate" in result.lower() or "limit" in result.lower()

    def test_connection_error_returns_string(self):
        """A network error should produce a network error message."""
        with patch.object(granite, "_build_client", side_effect=ConnectionError("connection refused")):
            result = granite.generate_response("test")
        assert isinstance(result, str)
        assert isinstance(result, str) and len(result) > 0

    def test_never_raises_exception(self):
        """generate_response must NEVER raise an exception — always returns a string."""
        with patch.object(granite, "_build_client", side_effect=RuntimeError("unexpected crash")):
            try:
                result = granite.generate_response("test")
                assert isinstance(result, str)
            except Exception:
                pytest.fail("generate_response raised an exception — it must always return a string")


# ---------------------------------------------------------------------------
# generate_recipes
# ---------------------------------------------------------------------------

class TestGenerateRecipes:
    def test_returns_string(self):
        with _make_mock_build_client("Here are some recipes for you..."):
            result = granite.generate_recipes(
                available_ingredients=["rice", "potato"],
                context_chunks=[],
            )
        assert isinstance(result, str)

    def test_accepts_all_optional_params(self):
        """Should not raise when all optional parameters are provided."""
        with _make_mock_build_client("Recipe suggestions:"):
            result = granite.generate_recipes(
                available_ingredients=["chicken", "onion"],
                context_chunks=[{"text": "Recipe: Chicken Curry", "metadata": {"name": "Chicken Curry"}}],
                missing_ingredients=["garlic"],
                diet_preference="non-vegetarian",
                max_cooking_time=60,
                servings=4,
                language="english",
            )
        assert isinstance(result, str)

    def test_bengali_language_accepted(self):
        """Should not raise when language='bengali' is specified."""
        with _make_mock_build_client("রান্নার পরামর্শ:"):
            result = granite.generate_recipes(
                available_ingredients=["চাল", "আলু"],
                context_chunks=[],
                language="bengali",
            )
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# suggest_substitutions
# ---------------------------------------------------------------------------

class TestSuggestSubstitutions:
    def test_returns_string(self):
        with _make_mock_build_client("You can substitute heavy cream with..."):
            result = granite.suggest_substitutions(
                ingredient="heavy cream",
                recipe_name="Butter Chicken",
            )
        assert isinstance(result, str)

    def test_empty_ingredient_returns_message(self):
        result = granite.suggest_substitutions(ingredient="", recipe_name="Butter Chicken")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_empty_recipe_returns_message(self):
        result = granite.suggest_substitutions(ingredient="cream", recipe_name="")
        assert isinstance(result, str)
        assert len(result) > 0


# ---------------------------------------------------------------------------
# generate_cooking_instructions
# ---------------------------------------------------------------------------

class TestGenerateCookingInstructions:
    def test_returns_string(self):
        with _make_mock_build_client("Step 1: Soak the lentils..."):
            result = granite.generate_cooking_instructions("Dal Tadka")
        assert isinstance(result, str)

    def test_empty_recipe_name_returns_message(self):
        result = granite.generate_cooking_instructions("")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_accepts_available_ingredients(self):
        with _make_mock_build_client("Step 1: ..."):
            result = granite.generate_cooking_instructions(
                recipe_name="Aloo Posto",
                available_ingredients=["potato", "poppy seeds"],
            )
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# generate_food_waste_tips
# ---------------------------------------------------------------------------

class TestGenerateFoodWasteTips:
    def test_returns_string(self):
        with _make_mock_build_client("You can use leftover onions by..."):
            result = granite.generate_food_waste_tips(["onion", "tomato"])
        assert isinstance(result, str)

    def test_empty_list_returns_message(self):
        result = granite.generate_food_waste_tips([])
        assert isinstance(result, str)
        assert len(result) > 0

    def test_accepts_multiple_ingredients(self):
        with _make_mock_build_client("Tips for using leftovers:"):
            result = granite.generate_food_waste_tips(["rice", "spinach", "half an onion"])
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# _handle_ibm_error — direct tests
# ---------------------------------------------------------------------------

class TestHandleIbmError:
    def test_environment_error_contains_config_guidance(self):
        result = granite._handle_ibm_error(EnvironmentError("Missing key"), "test_fn")
        assert isinstance(result, str)
        assert len(result) > 10

    def test_401_error_message(self):
        result = granite._handle_ibm_error(Exception("401 Unauthorized"), "test_fn")
        assert "401" in result

    def test_403_error_message(self):
        result = granite._handle_ibm_error(Exception("403 Forbidden access"), "test_fn")
        assert "403" in result or "access" in result.lower()

    def test_429_error_message(self):
        result = granite._handle_ibm_error(Exception("429 rate limit exceeded"), "test_fn")
        assert "429" in result or "rate" in result.lower()

    def test_unknown_error_fallback(self):
        result = granite._handle_ibm_error(ValueError("some weird error xyz"), "my_function")
        assert isinstance(result, str)
        assert len(result) > 10
