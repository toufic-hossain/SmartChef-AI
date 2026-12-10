"""
tests/test_recipes.py — Automated Tests for the Recipe Knowledge Base
=======================================================================
These tests verify that recipes.json is correctly structured and that
the validation logic in validate_recipes.py works correctly.

What is pytest?
    pytest is a testing framework for Python.
    You run these tests with:    pytest tests/test_recipes.py -v

    Each function whose name starts with 'test_' is automatically
    discovered and run. If a function raises an AssertionError, the
    test FAILS. If it completes without an error, the test PASSES.

What does 'assert' mean?
    assert <condition>, "message if condition is False"
    If the condition is True, nothing happens.
    If the condition is False, the test fails and shows the message.

Run all tests with:
    pytest tests/ -v

Expected output (all passing):
    tests/test_recipes.py::test_recipes_file_exists PASSED
    tests/test_recipes.py::test_recipes_is_valid_json PASSED
    tests/test_recipes.py::test_minimum_recipe_count PASSED
    tests/test_recipes.py::test_all_required_fields_present PASSED
    tests/test_recipes.py::test_diet_type_values PASSED
    tests/test_recipes.py::test_difficulty_values PASSED
    tests/test_recipes.py::test_category_values PASSED
    tests/test_recipes.py::test_ingredients_are_structured_objects PASSED
    tests/test_recipes.py::test_allergens_are_null_or_string PASSED
    tests/test_recipes.py::test_instructions_are_non_empty_lists PASSED
    tests/test_recipes.py::test_no_duplicate_recipe_ids PASSED
    tests/test_recipes.py::test_bengali_dishes_present PASSED
    tests/test_recipes.py::test_vegan_dishes_present PASSED
    tests/test_recipes.py::test_egg_based_dishes_present PASSED
    tests/test_recipes.py::test_specific_recipe_aloo_posto PASSED
    tests/test_recipes.py::test_specific_recipe_khichuri PASSED
    tests/test_recipes.py::test_validation_catches_missing_field PASSED
    tests/test_recipes.py::test_validation_catches_invalid_diet_type PASSED
    tests/test_recipes.py::test_validation_catches_empty_instructions PASSED
    tests/test_recipes.py::test_servings_are_positive_integers PASSED
"""

import json
import sys
import pytest
from pathlib import Path

# Add the project root to the Python path so we can import validate_recipes
sys.path.insert(0, str(Path(__file__).parent.parent))

from validate_recipes import (
    load_recipes,
    validate_recipe,
    check_duplicate_ids,
    REQUIRED_FIELDS,
    ALLOWED_DIET_TYPES,
    ALLOWED_DIFFICULTIES,
    ALLOWED_CATEGORIES,
)


# ===========================================================================
# FIXTURES
# A fixture is a reusable setup function. pytest automatically runs it
# before any test that asks for it by name.
# ===========================================================================


@pytest.fixture(scope="module")
def recipes():
    """
    Load recipes.json once and share it across all tests in this file.
    scope="module" means it only runs once per test file, not once per test.
    """
    return load_recipes("recipes.json")


# ===========================================================================
# TEST 1 — File existence
# ===========================================================================

def test_recipes_file_exists():
    """
    Test that recipes.json exists in the project root.
    This is the most basic sanity check — if the file is missing,
    no other tests can run.
    """
    path = Path("recipes.json")
    assert path.exists(), (
        "recipes.json not found in the project root. "
        "Make sure you are running pytest from the SmartChef-AI directory."
    )


# ===========================================================================
# TEST 2 — Valid JSON
# ===========================================================================

def test_recipes_is_valid_json():
    """
    Test that recipes.json contains valid, parseable JSON.
    If this test fails, there is a syntax error in the file
    (e.g. a missing comma, an unclosed bracket).
    """
    path = Path("recipes.json")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        pytest.fail(f"recipes.json is not valid JSON: {e}")

    assert isinstance(data, list), (
        "recipes.json must be a JSON array (list) at the top level, "
        f"got {type(data).__name__}"
    )


# ===========================================================================
# TEST 3 — Minimum recipe count
# ===========================================================================

def test_minimum_recipe_count(recipes):
    """
    Test that there are at least 30 recipes in the dataset.
    The requirement was 30 to 50 recipes.
    """
    assert len(recipes) >= 30, (
        f"Expected at least 30 recipes, found only {len(recipes)}. "
        "Add more recipes to meet the project requirement."
    )


# ===========================================================================
# TEST 4 — All 12 required fields present in every recipe
# ===========================================================================

def test_all_required_fields_present(recipes):
    """
    Test that every recipe has all 12 required fields.
    Missing fields would cause errors when ChromaDB tries to index them.
    """
    missing_field_errors = []

    for recipe in recipes:
        recipe_id = recipe.get("recipe_id", "UNKNOWN")
        for field in REQUIRED_FIELDS:
            if field not in recipe:
                missing_field_errors.append(
                    f"Recipe '{recipe_id}' is missing field: '{field}'"
                )

    assert len(missing_field_errors) == 0, (
        f"Found {len(missing_field_errors)} missing field(s):\n" +
        "\n".join(missing_field_errors)
    )


# ===========================================================================
# TEST 5 — diet_type uses only allowed values
# ===========================================================================

def test_diet_type_values(recipes):
    """
    Test that every recipe's diet_type is one of:
    'vegetarian', 'vegan', 'non-vegetarian', 'eggetarian'

    These are the only valid values. Any other string is an error.
    """
    invalid = []
    for recipe in recipes:
        diet = recipe.get("diet_type", "")
        if diet not in ALLOWED_DIET_TYPES:
            invalid.append(
                f"Recipe '{recipe.get('recipe_id')}' has invalid diet_type: '{diet}'"
            )

    assert len(invalid) == 0, (
        f"Found {len(invalid)} recipe(s) with invalid diet_type:\n" +
        "\n".join(invalid)
    )


# ===========================================================================
# TEST 6 — difficulty uses only allowed values
# ===========================================================================

def test_difficulty_values(recipes):
    """
    Test that every recipe's difficulty is 'easy', 'medium', or 'hard'.
    """
    invalid = []
    for recipe in recipes:
        diff = recipe.get("difficulty", "")
        if diff not in ALLOWED_DIFFICULTIES:
            invalid.append(
                f"Recipe '{recipe.get('recipe_id')}' has invalid difficulty: '{diff}'"
            )

    assert len(invalid) == 0, (
        f"Found {len(invalid)} recipe(s) with invalid difficulty:\n" +
        "\n".join(invalid)
    )


# ===========================================================================
# TEST 7 — category uses only allowed values
# ===========================================================================

def test_category_values(recipes):
    """
    Test that every recipe's category is from the allowed set.
    """
    invalid = []
    for recipe in recipes:
        cat = recipe.get("category", "")
        if cat not in ALLOWED_CATEGORIES:
            invalid.append(
                f"Recipe '{recipe.get('recipe_id')}' has invalid category: '{cat}'"
            )

    assert len(invalid) == 0, (
        f"Found {len(invalid)} recipe(s) with invalid category:\n" +
        "\n".join(invalid)
    )


# ===========================================================================
# TEST 8 — Ingredients are structured objects (not plain strings)
# ===========================================================================

def test_ingredients_are_structured_objects(recipes):
    """
    Test that every ingredient is a dict with 'item', 'quantity', 'allergen'.
    The old schema used plain strings like "400g chicken".
    The new schema uses structured objects — this test enforces that.
    """
    errors = []
    for recipe in recipes:
        recipe_id = recipe.get("recipe_id", "UNKNOWN")
        for i, ing in enumerate(recipe.get("ingredients", [])):
            if not isinstance(ing, dict):
                errors.append(
                    f"Recipe '{recipe_id}' ingredient[{i}] is not a dict: {ing}"
                )
            else:
                for key in ("item", "quantity", "allergen"):
                    if key not in ing:
                        errors.append(
                            f"Recipe '{recipe_id}' ingredient[{i}] missing key '{key}'"
                        )

    assert len(errors) == 0, (
        f"Found {len(errors)} ingredient structure error(s):\n" +
        "\n".join(errors[:10])  # Show first 10 to keep output readable
    )


# ===========================================================================
# TEST 9 — Allergen field is null or a string (never a number or list)
# ===========================================================================

def test_allergens_are_null_or_string(recipes):
    """
    Test that every ingredient's allergen value is either:
    - null (Python None) — no allergen
    - a string — describing the allergen
    It must never be a number, list, or boolean.
    """
    errors = []
    for recipe in recipes:
        recipe_id = recipe.get("recipe_id", "UNKNOWN")
        for i, ing in enumerate(recipe.get("ingredients", [])):
            allergen = ing.get("allergen")
            if allergen is not None and not isinstance(allergen, str):
                errors.append(
                    f"Recipe '{recipe_id}' ingredient[{i}] allergen "
                    f"must be null or string, got {type(allergen).__name__}: {allergen}"
                )

    assert len(errors) == 0, "\n".join(errors)


# ===========================================================================
# TEST 10 — Instructions are non-empty lists of strings
# ===========================================================================

def test_instructions_are_non_empty_lists(recipes):
    """
    Test that:
    - every recipe has at least 1 instruction step
    - every step is a non-empty string
    """
    errors = []
    for recipe in recipes:
        recipe_id = recipe.get("recipe_id", "UNKNOWN")
        instructions = recipe.get("instructions", [])

        if not isinstance(instructions, list) or len(instructions) == 0:
            errors.append(f"Recipe '{recipe_id}' has no instructions")
            continue

        for i, step in enumerate(instructions):
            if not isinstance(step, str) or len(step.strip()) == 0:
                errors.append(
                    f"Recipe '{recipe_id}' step {i} is not a valid string"
                )

    assert len(errors) == 0, "\n".join(errors)


# ===========================================================================
# TEST 11 — No duplicate recipe IDs
# ===========================================================================

def test_no_duplicate_recipe_ids(recipes):
    """
    Test that every recipe has a unique recipe_id.
    Duplicate IDs would cause ChromaDB to overwrite existing entries.
    """
    duplicate_errors = check_duplicate_ids(recipes)
    assert len(duplicate_errors) == 0, (
        f"Found duplicate recipe IDs:\n" + "\n".join(duplicate_errors)
    )


# ===========================================================================
# TEST 12 — Bengali dishes are present
# ===========================================================================

def test_bengali_dishes_present(recipes):
    """
    Test that the dataset includes Bengali dishes specifically.
    The requirement explicitly asked for Bengali dishes including
    Vegetable Khichuri and Aloo Posto.
    """
    bengali_recipes = [r for r in recipes if r.get("category") == "Bengali"]
    assert len(bengali_recipes) >= 4, (
        f"Expected at least 4 Bengali recipes, found {len(bengali_recipes)}. "
        "Add more Bengali dishes to the dataset."
    )


# ===========================================================================
# TEST 13 — Vegan dishes are present
# ===========================================================================

def test_vegan_dishes_present(recipes):
    """
    Test that the dataset includes vegan recipes.
    """
    vegan_recipes = [r for r in recipes if r.get("diet_type") == "vegan"]
    assert len(vegan_recipes) >= 5, (
        f"Expected at least 5 vegan recipes, found {len(vegan_recipes)}."
    )


# ===========================================================================
# TEST 14 — Egg-based dishes are present
# ===========================================================================

def test_egg_based_dishes_present(recipes):
    """
    Test that the dataset includes egg-based / eggetarian recipes.
    """
    egg_recipes = [
        r for r in recipes
        if r.get("diet_type") == "eggetarian" or r.get("category") == "Egg-based"
    ]
    assert len(egg_recipes) >= 3, (
        f"Expected at least 3 egg-based recipes, found {len(egg_recipes)}."
    )


# ===========================================================================
# TEST 15 — Specific recipe: Aloo Posto exists and has correct fields
# ===========================================================================

def test_specific_recipe_aloo_posto(recipes):
    """
    Test that Aloo Posto specifically is in the dataset with correct data.
    This is a named dish from the original requirement.

    Checks:
    - recipe_id is BNG-002
    - diet_type is 'vegan'
    - category is 'Bengali'
    - ingredients include 'white poppy seeds (posto)'
    - food_safety_notes mentions poppy seeds
    """
    aloo_posto = next(
        (r for r in recipes if r.get("recipe_id") == "BNG-002"), None
    )

    assert aloo_posto is not None, (
        "Aloo Posto (recipe_id: BNG-002) not found in recipes.json"
    )
    assert aloo_posto["name"] == "Aloo Posto", (
        f"Expected name 'Aloo Posto', got '{aloo_posto['name']}'"
    )
    assert aloo_posto["diet_type"] == "vegan", (
        "Aloo Posto should be labelled as vegan"
    )
    assert aloo_posto["category"] == "Bengali", (
        "Aloo Posto should be in the Bengali category"
    )

    ingredient_names = [ing["item"] for ing in aloo_posto.get("ingredients", [])]
    assert any("poppy" in name.lower() for name in ingredient_names), (
        "Aloo Posto must contain poppy seeds (posto) in its ingredients"
    )

    assert "poppy" in aloo_posto.get("food_safety_notes", "").lower(), (
        "food_safety_notes for Aloo Posto should mention poppy seeds"
    )


# ===========================================================================
# TEST 16 — Specific recipe: Vegetable Khichuri exists and has correct fields
# ===========================================================================

def test_specific_recipe_khichuri(recipes):
    """
    Test that Vegetable Khichuri (Bhoger Khichuri) is in the dataset.
    This is an explicitly named dish from the original requirement.

    Checks:
    - recipe_id is BNG-001
    - category is 'Bengali'
    - ingredients include ghee
    - difficulty is 'medium' or 'hard'
    """
    khichuri = next(
        (r for r in recipes if r.get("recipe_id") == "BNG-001"), None
    )

    assert khichuri is not None, (
        "Vegetable Khichuri (recipe_id: BNG-001) not found in recipes.json"
    )
    assert khichuri["category"] == "Bengali", (
        "Vegetable Khichuri should be in the Bengali category"
    )
    assert khichuri["difficulty"] in {"medium", "hard"}, (
        f"Khichuri difficulty should be 'medium' or 'hard', got '{khichuri['difficulty']}'"
    )

    ingredient_names = [ing["item"].lower() for ing in khichuri.get("ingredients", [])]
    assert any("ghee" in name for name in ingredient_names), (
        "Khichuri must contain ghee as an ingredient"
    )


# ===========================================================================
# TEST 17 — Validation logic catches a missing required field
# ===========================================================================

def test_validation_catches_missing_field():
    """
    Test that validate_recipe() correctly identifies a recipe with
    a missing required field.

    This tests the validator itself — not the real recipe data.
    We deliberately create a broken recipe and check that the error
    is detected.
    """
    broken_recipe = {
        "recipe_id": "TEST-001",
        "name": "Test Recipe",
        # 'description' is intentionally missing
        "ingredients": [{"item": "water", "quantity": "1 cup", "allergen": None}],
        "instructions": ["Boil water."],
        "cooking_time": "5 minutes",
        "servings": 1,
        "diet_type": "vegan",
        "category": "Vegan",
        "difficulty": "easy",
        "substitutions": {},
        "food_safety_notes": "No concerns.",
    }

    errors = validate_recipe(broken_recipe)
    assert len(errors) > 0, (
        "validate_recipe() should have reported an error for missing 'description' field"
    )
    assert any("description" in err for err in errors), (
        "The error message should mention 'description' as the missing field"
    )


# ===========================================================================
# TEST 18 — Validation logic catches an invalid diet_type
# ===========================================================================

def test_validation_catches_invalid_diet_type():
    """
    Test that validate_recipe() rejects a recipe with an invalid diet_type.
    'pescatarian' is not in the allowed set.
    """
    broken_recipe = {
        "recipe_id": "TEST-002",
        "name": "Fish Fry",
        "description": "A fried fish dish.",
        "ingredients": [{"item": "fish", "quantity": "200g", "allergen": "fish"}],
        "instructions": ["Fry fish."],
        "cooking_time": "10 minutes",
        "servings": 2,
        "diet_type": "pescatarian",   # <-- this is NOT in the allowed list
        "category": "Non-Vegetarian",
        "difficulty": "easy",
        "substitutions": {},
        "food_safety_notes": "Cook fish thoroughly.",
    }

    errors = validate_recipe(broken_recipe)
    assert len(errors) > 0, (
        "validate_recipe() should report an error for invalid diet_type 'pescatarian'"
    )
    assert any("diet_type" in err for err in errors), (
        "The error message should mention 'diet_type'"
    )


# ===========================================================================
# TEST 19 — Validation logic catches empty instructions
# ===========================================================================

def test_validation_catches_empty_instructions():
    """
    Test that validate_recipe() rejects a recipe with no instructions.
    A recipe with an empty instructions list cannot be used by the RAG engine.
    """
    broken_recipe = {
        "recipe_id": "TEST-003",
        "name": "Mystery Dish",
        "description": "A mysterious dish.",
        "ingredients": [{"item": "mystery", "quantity": "1 unit", "allergen": None}],
        "instructions": [],   # <-- empty list, should fail
        "cooking_time": "30 minutes",
        "servings": 2,
        "diet_type": "vegan",
        "category": "Vegan",
        "difficulty": "easy",
        "substitutions": {},
        "food_safety_notes": "No concerns.",
    }

    errors = validate_recipe(broken_recipe)
    assert len(errors) > 0, (
        "validate_recipe() should report an error for empty instructions"
    )
    assert any("instructions" in err for err in errors), (
        "The error message should mention 'instructions'"
    )


# ===========================================================================
# TEST 20 — servings are positive integers
# ===========================================================================

def test_servings_are_positive_integers(recipes):
    """
    Test that all recipes have servings as a positive integer (>= 1).
    Zero or negative servings, or servings as a string, are not valid.
    """
    errors = []
    for recipe in recipes:
        recipe_id = recipe.get("recipe_id", "UNKNOWN")
        servings = recipe.get("servings")
        if not isinstance(servings, int) or servings < 1:
            errors.append(
                f"Recipe '{recipe_id}' has invalid servings: {servings!r} "
                f"(must be a positive integer)"
            )

    assert len(errors) == 0, "\n".join(errors)
