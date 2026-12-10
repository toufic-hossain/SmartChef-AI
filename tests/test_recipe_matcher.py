"""
tests/test_recipe_matcher.py — Tests for recipe_matcher.py
============================================================
These tests verify the deterministic ingredient matching and ranking logic.
No AI or IBM API is used — these tests run entirely locally.

Run with: pytest tests/test_recipe_matcher.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from recipe_matcher import (
    normalise_ingredient,
    match_ingredients,
    find_by_ingredient,
    find_by_name,
    list_all_recipes,
    format_match_result,
    _match_one_recipe,
    _normalise_set,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def all_recipes():
    """Load all recipes once for the entire test module."""
    recipes = list_all_recipes()
    assert len(recipes) > 0, "recipes.json must be loadable for these tests"
    return recipes


@pytest.fixture
def khichuri_recipe(all_recipes):
    """Return the Vegetable Khichuri recipe for specific tests."""
    recipe = next((r for r in all_recipes if r.get("recipe_id") == "BNG-001"), None)
    assert recipe is not None, "BNG-001 (Khichuri) must exist in recipes.json"
    return recipe


# ---------------------------------------------------------------------------
# normalise_ingredient
# ---------------------------------------------------------------------------

class TestNormaliseIngredient:
    def test_lowercase(self):
        assert normalise_ingredient("Chicken") == "chicken"

    def test_strips_whitespace(self):
        assert normalise_ingredient("  potato  ") == "potato"

    def test_removes_parenthetical(self):
        result = normalise_ingredient("rice (basmati)")
        assert "basmati" not in result
        assert "rice" in result

    def test_uppercase_ingredient(self):
        assert normalise_ingredient("SALT") == "salt"

    def test_non_string_returns_empty(self):
        assert normalise_ingredient(None) == ""
        assert normalise_ingredient(123) == ""

    def test_empty_string(self):
        assert normalise_ingredient("") == ""


# ---------------------------------------------------------------------------
# _match_one_recipe — core algorithm tests
# ---------------------------------------------------------------------------

class TestMatchOneRecipe:
    def _make_recipe_with_ingredients(self, items: list) -> dict:
        """Helper: create a minimal recipe dict with the given ingredient names."""
        return {
            "recipe_id": "MOCK-001",
            "name": "Mock Recipe",
            "diet_type": "vegan",
            "category": "Vegan",
            "cooking_time": "30 minutes",
            "servings": 2,
            "ingredients": [{"item": item, "quantity": "1 unit", "allergen": None} for item in items],
        }

    def test_full_coverage(self):
        """User has all ingredients → 100% coverage."""
        recipe = self._make_recipe_with_ingredients(["rice", "potato", "onion"])
        user_set = {"rice", "potato", "onion"}
        result = _match_one_recipe(recipe, user_set)
        assert result["coverage_pct"] == 100.0
        assert result["missing"] == []

    def test_zero_coverage(self):
        """User has none of the ingredients → 0% coverage."""
        recipe = self._make_recipe_with_ingredients(["rice", "potato", "onion"])
        user_set = {"apple", "banana"}
        result = _match_one_recipe(recipe, user_set)
        assert result["coverage_pct"] == 0.0
        assert len(result["matched"]) == 0

    def test_partial_coverage(self):
        """3 out of 5 ingredients available → 60%."""
        recipe = self._make_recipe_with_ingredients(["rice", "lentils", "potato", "carrot", "peas"])
        user_set = {"rice", "potato", "peas", "onion"}
        result = _match_one_recipe(recipe, user_set)
        assert result["coverage_pct"] == 60.0
        assert result["matched_count"] == 3
        assert result["total_count"] == 5

    def test_matched_ingredients_are_correct(self):
        """The matched list must only contain ingredients the user actually has."""
        recipe = self._make_recipe_with_ingredients(["rice", "lentils", "potato"])
        user_set = {"rice", "potato", "onion"}
        result = _match_one_recipe(recipe, user_set)
        assert "lentils" not in result["matched"]
        assert "rice" in result["matched"]
        assert "potato" in result["matched"]

    def test_missing_ingredients_are_correct(self):
        """The missing list must only contain recipe ingredients NOT in user set."""
        recipe = self._make_recipe_with_ingredients(["rice", "lentils", "potato"])
        user_set = {"rice", "potato"}
        result = _match_one_recipe(recipe, user_set)
        assert "lentils" in result["missing"]
        assert "rice" not in result["missing"]

    def test_unused_user_ingredients(self):
        """Unused ingredients are those the user has but the recipe does not need."""
        recipe = self._make_recipe_with_ingredients(["rice", "potato"])
        user_set = {"rice", "potato", "onion", "peas"}
        result = _match_one_recipe(recipe, user_set)
        assert "onion" in result["unused_user_ingredients"]
        assert "peas" in result["unused_user_ingredients"]
        assert "rice" not in result["unused_user_ingredients"]

    def test_never_marks_missing_as_available(self):
        """RULE: missing ingredients must NEVER appear in matched list."""
        recipe = self._make_recipe_with_ingredients(["rice", "saffron", "truffle"])
        user_set = {"rice"}  # user only has rice
        result = _match_one_recipe(recipe, user_set)
        # saffron and truffle are missing — must NOT appear in matched
        assert "saffron" not in result["matched"]
        assert "truffle" not in result["matched"]


# ---------------------------------------------------------------------------
# match_ingredients — integration tests
# ---------------------------------------------------------------------------

class TestMatchIngredients:
    def test_returns_list(self, all_recipes):
        result = match_ingredients(["rice", "potato"], all_recipes)
        assert isinstance(result, list)

    def test_sorted_by_coverage_descending(self, all_recipes):
        """Results must be sorted with highest coverage first."""
        result = match_ingredients(["rice", "potato", "onion", "peas"], all_recipes)
        assert len(result) >= 2
        for i in range(len(result) - 1):
            assert result[i]["coverage_pct"] >= result[i + 1]["coverage_pct"]

    def test_empty_ingredients_returns_empty(self, all_recipes):
        assert match_ingredients([], all_recipes) == []

    def test_empty_recipes_returns_empty(self):
        assert match_ingredients(["rice", "potato"], []) == []

    def test_diet_filter_vegan(self, all_recipes):
        """With vegan filter, all results must be vegan."""
        result = match_ingredients(["rice", "potato"], all_recipes, diet_filter="vegan")
        for item in result:
            assert item["recipe"]["diet_type"] == "vegan", (
                f"Expected vegan, got {item['recipe']['diet_type']} for {item['recipe']['name']}"
            )

    def test_diet_filter_non_vegetarian(self, all_recipes):
        """With non-vegetarian filter, all results must be non-vegetarian."""
        result = match_ingredients(["chicken", "onion"], all_recipes, diet_filter="non-vegetarian")
        for item in result:
            assert item["recipe"]["diet_type"] == "non-vegetarian"

    def test_time_filter_excludes_long_recipes(self, all_recipes):
        """With max_minutes=15, only quick recipes should appear."""
        result = match_ingredients(["water", "milk", "tea"], all_recipes, max_minutes=15)
        for item in result:
            recipe_name = item["recipe"]["name"]
            cooking_time = item["recipe"]["cooking_time"]
            # Every returned recipe must have a cooking time we can parse as <= 15
            from utils import parse_cooking_minutes
            parsed = parse_cooking_minutes(cooking_time)
            assert parsed <= 15 or parsed == 9999, (
                f"Recipe '{recipe_name}' with time '{cooking_time}' should have been filtered out"
            )

    def test_case_insensitive_matching(self, all_recipes):
        """'CHICKEN', 'Chicken', 'chicken' must all match the same recipes."""
        lower = match_ingredients(["chicken"], all_recipes)
        upper = match_ingredients(["CHICKEN"], all_recipes)
        mixed = match_ingredients(["Chicken"], all_recipes)

        lower_names = {r["recipe"]["recipe_id"] for r in lower}
        upper_names = {r["recipe"]["recipe_id"] for r in upper}
        mixed_names = {r["recipe"]["recipe_id"] for r in mixed}
        assert lower_names == upper_names == mixed_names

    def test_khichuri_coverage(self, khichuri_recipe):
        """
        Specific coverage test: Vegetable Khichuri scenario from AGENTS.md.
        User provides: rice, potato, onion, peas
        Khichuri needs: rice, lentils, potato, carrot, peas, ...
        Matched: rice, potato, peas (at minimum)
        """
        result = _match_one_recipe(
            recipe=khichuri_recipe,
            user_ingredient_set={"rice", "potato", "onion", "peas"},
        )
        assert "rice" in result["matched"] or "peas" in result["matched"] or "potato" in result["matched"]
        assert result["coverage_pct"] > 0
        assert result["coverage_pct"] < 100  # Not all ingredients available


# ---------------------------------------------------------------------------
# find_by_ingredient
# ---------------------------------------------------------------------------

class TestFindByIngredient:
    def test_finds_chicken_recipes(self, all_recipes):
        result = find_by_ingredient("chicken", all_recipes)
        assert len(result) > 0

    def test_case_insensitive(self, all_recipes):
        lower = find_by_ingredient("chicken", all_recipes)
        upper = find_by_ingredient("CHICKEN", all_recipes)
        assert len(lower) == len(upper)

    def test_nonexistent_ingredient_returns_empty(self, all_recipes):
        result = find_by_ingredient("zzzzznotarealingredient", all_recipes)
        assert result == []

    def test_empty_ingredient_returns_empty(self, all_recipes):
        assert find_by_ingredient("", all_recipes) == []

    def test_returns_list_of_dicts(self, all_recipes):
        result = find_by_ingredient("potato", all_recipes)
        assert isinstance(result, list)
        if result:
            assert isinstance(result[0], dict)


# ---------------------------------------------------------------------------
# find_by_name
# ---------------------------------------------------------------------------

class TestFindByName:
    def test_finds_dal_recipes(self, all_recipes):
        result = find_by_name("dal", all_recipes)
        assert len(result) > 0

    def test_case_insensitive(self, all_recipes):
        lower = find_by_name("dal", all_recipes)
        upper = find_by_name("DAL", all_recipes)
        assert len(lower) == len(upper)

    def test_nonexistent_name_returns_empty(self, all_recipes):
        result = find_by_name("zzzzznotarealrecipe", all_recipes)
        assert result == []

    def test_finds_khichuri(self, all_recipes):
        result = find_by_name("khichuri", all_recipes)
        assert len(result) >= 1
        assert any("Khichuri" in r["name"] for r in result)
