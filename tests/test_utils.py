"""
tests/test_utils.py — Tests for utils.py
==========================================
Run with: pytest tests/test_utils.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import chunk_text, clean_text, format_recipe, recipe_to_document, parse_cooking_minutes


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------

class TestCleanText:
    def test_strips_leading_trailing_spaces(self):
        assert clean_text("  hello  ") == "hello"

    def test_collapses_multiple_spaces(self):
        assert clean_text("hello   world") == "hello world"

    def test_replaces_newlines_with_space(self):
        assert clean_text("line1\nline2") == "line1 line2"

    def test_replaces_tabs(self):
        assert clean_text("a\tb") == "a b"

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_non_string_returns_empty(self):
        assert clean_text(None) == ""
        assert clean_text(123) == ""

    def test_already_clean_string_unchanged(self):
        assert clean_text("hello world") == "hello world"


# ---------------------------------------------------------------------------
# chunk_text
# ---------------------------------------------------------------------------

class TestChunkText:
    def test_short_text_returns_single_chunk(self):
        text = "short text"
        result = chunk_text(text, chunk_size=500, overlap=50)
        assert len(result) == 1
        assert result[0] == "short text"

    def test_long_text_splits_into_multiple_chunks(self):
        # 600 chars with chunk_size=500, overlap=50 should give 2 chunks
        text = "a" * 600
        result = chunk_text(text, chunk_size=500, overlap=50)
        assert len(result) == 2

    def test_first_chunk_is_correct_size(self):
        text = "a" * 600
        result = chunk_text(text, chunk_size=500, overlap=50)
        assert len(result[0]) == 500

    def test_overlap_preserved_between_chunks(self):
        # The last 50 chars of chunk 1 should equal the first 50 chars of chunk 2
        text = "abcde" * 120  # 600 chars
        result = chunk_text(text, chunk_size=500, overlap=50)
        assert len(result) >= 2
        # The end of chunk 1 should match the start of chunk 2
        assert result[0][-50:] == result[1][:50]

    def test_exact_size_text_returns_one_chunk(self):
        text = "x" * 500
        result = chunk_text(text, chunk_size=500, overlap=50)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# format_recipe
# ---------------------------------------------------------------------------

class TestFormatRecipe:
    def _make_recipe(self):
        return {
            "recipe_id": "TEST-001",
            "name": "Test Recipe",
            "description": "A test recipe.",
            "ingredients": [
                {"item": "potato", "quantity": "2 medium", "allergen": None},
                {"item": "milk", "quantity": "1 cup", "allergen": "dairy"},
            ],
            "instructions": ["Step 1: do this.", "Step 2: do that."],
            "cooking_time": "30 minutes",
            "servings": 2,
            "diet_type": "vegetarian",
            "category": "Vegetarian",
            "difficulty": "easy",
            "substitutions": {"milk": "oat milk"},
            "food_safety_notes": "Contains dairy.",
        }

    def test_returns_string(self):
        result = format_recipe(self._make_recipe())
        assert isinstance(result, str)

    def test_contains_recipe_name(self):
        result = format_recipe(self._make_recipe())
        assert "Test Recipe" in result

    def test_contains_ingredient_names(self):
        result = format_recipe(self._make_recipe())
        assert "potato" in result
        assert "milk" in result

    def test_contains_allergen_warning(self):
        result = format_recipe(self._make_recipe())
        assert "dairy" in result

    def test_contains_instructions(self):
        result = format_recipe(self._make_recipe())
        assert "Step 1: do this." in result

    def test_contains_substitutions(self):
        result = format_recipe(self._make_recipe())
        assert "oat milk" in result

    def test_empty_recipe_returns_message(self):
        result = format_recipe({})
        assert isinstance(result, str)

    def test_none_recipe_returns_message(self):
        result = format_recipe(None)
        assert "No recipe data" in result


# ---------------------------------------------------------------------------
# recipe_to_document
# ---------------------------------------------------------------------------

class TestRecipeToDocument:
    def _make_recipe(self):
        return {
            "recipe_id": "BNG-002",
            "name": "Aloo Posto",
            "description": "Potato in poppy seed paste.",
            "ingredients": [
                {"item": "potatoes", "quantity": "4 medium", "allergen": None},
                {"item": "poppy seeds", "quantity": "4 tablespoons", "allergen": "seeds"},
            ],
            "instructions": ["Soak seeds.", "Grind to paste.", "Cook potatoes."],
            "cooking_time": "35 minutes",
            "servings": 3,
            "diet_type": "vegan",
            "category": "Bengali",
            "difficulty": "easy",
            "substitutions": {},
            "food_safety_notes": "Contains seeds.",
        }

    def test_returns_string(self):
        result = recipe_to_document(self._make_recipe())
        assert isinstance(result, str)

    def test_contains_recipe_name(self):
        result = recipe_to_document(self._make_recipe())
        assert "Aloo Posto" in result

    def test_contains_diet_type(self):
        result = recipe_to_document(self._make_recipe())
        assert "vegan" in result

    def test_contains_category(self):
        result = recipe_to_document(self._make_recipe())
        assert "Bengali" in result

    def test_contains_ingredient_names(self):
        result = recipe_to_document(self._make_recipe())
        assert "potatoes" in result
        assert "poppy seeds" in result

    def test_contains_allergen_info(self):
        result = recipe_to_document(self._make_recipe())
        assert "seeds" in result

    def test_no_double_spaces(self):
        result = recipe_to_document(self._make_recipe())
        assert "  " not in result  # No double spaces after clean_text()


# ---------------------------------------------------------------------------
# parse_cooking_minutes
# ---------------------------------------------------------------------------

class TestParseCookingMinutes:
    def test_simple_minutes(self):
        assert parse_cooking_minutes("30 minutes") == 30

    def test_one_hour(self):
        assert parse_cooking_minutes("1 hour") == 60

    def test_hours_and_minutes(self):
        assert parse_cooking_minutes("1 hour 30 minutes") == 90

    def test_with_parenthetical(self):
        # Only the main time should be extracted, not the soak time
        result = parse_cooking_minutes("35 minutes (plus 20 minutes soaking)")
        assert result == 35

    def test_no_number_returns_9999(self):
        assert parse_cooking_minutes("Not specified") == 9999

    def test_empty_string_returns_9999(self):
        assert parse_cooking_minutes("") == 9999
