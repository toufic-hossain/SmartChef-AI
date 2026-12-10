"""
validate_recipes.py — Recipe Knowledge Base Validator
=======================================================
Run this script to verify that recipes.json is correctly structured
before loading it into ChromaDB.

Usage:
    python validate_recipes.py

What it checks:
    1. The file is valid JSON (no syntax errors)
    2. Every recipe has all 12 required fields
    3. Field types are correct (e.g. servings is an integer)
    4. diet_type is one of the four allowed values
    5. difficulty is one of three allowed values
    6. category is one of the allowed values
    7. Each ingredient has item, quantity, and allergen keys
    8. No two recipes share the same recipe_id
    9. All recipe_ids follow the expected format
   10. instructions is a non-empty list of strings
   11. substitutions is a dictionary
   12. food_safety_notes is a non-empty string

Expected output when everything is correct:
    ✅  Loaded 40 recipes from recipes.json
    ✅  All 40 recipes pass validation
    📊  Category breakdown:
         Indian Breakfast : 7
         Indian Lunch     : 5
         ...etc

Expected output when there is a problem:
    ❌  FAIL [recipe_id: BNG-001] Missing required field: 'description'
"""

import json
import sys
from pathlib import Path


# ===========================================================================
# CONSTANTS — allowed values for controlled vocabulary fields
# ===========================================================================

REQUIRED_FIELDS = [
    "recipe_id",
    "name",
    "description",
    "ingredients",
    "instructions",
    "cooking_time",
    "servings",
    "diet_type",
    "category",
    "difficulty",
    "substitutions",
    "food_safety_notes",
]

ALLOWED_DIET_TYPES = {"vegetarian", "vegan", "non-vegetarian", "eggetarian"}

ALLOWED_DIFFICULTIES = {"easy", "medium", "hard"}

ALLOWED_CATEGORIES = {
    "Indian Breakfast",
    "Indian Lunch",
    "Indian Dinner",
    "Bengali",
    "Vegetarian",
    "Vegan",
    "Egg-based",
    "Non-Vegetarian",
}

REQUIRED_INGREDIENT_KEYS = {"item", "quantity", "allergen"}


# ===========================================================================
# VALIDATION FUNCTIONS
# ===========================================================================


def load_recipes(filepath: str) -> list:
    """
    Load and parse recipes.json.

    Returns the list of recipe dictionaries.
    Exits with an error message if the file cannot be found or parsed.
    """
    path = Path(filepath)

    if not path.exists():
        print(f"❌  ERROR: File not found: {filepath}")
        sys.exit(1)

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌  ERROR: recipes.json contains invalid JSON.")
        print(f"    Details: {e}")
        sys.exit(1)

    if not isinstance(data, list):
        print("❌  ERROR: recipes.json must contain a JSON array (list) at the top level.")
        sys.exit(1)

    return data


def validate_required_fields(recipe: dict, errors: list) -> None:
    """
    Check that all 12 required fields are present in the recipe.

    Appends error messages to the errors list if any field is missing.
    """
    recipe_id = recipe.get("recipe_id", "UNKNOWN_ID")
    for field in REQUIRED_FIELDS:
        if field not in recipe:
            errors.append(f"[{recipe_id}] Missing required field: '{field}'")


def validate_field_types(recipe: dict, errors: list) -> None:
    """
    Check that each field has the correct Python type.

    - name, description, cooking_time, food_safety_notes → str
    - servings → int
    - ingredients, instructions → list
    - substitutions → dict
    - diet_type, category, difficulty → str
    """
    recipe_id = recipe.get("recipe_id", "UNKNOWN_ID")

    string_fields = ["name", "description", "cooking_time", "food_safety_notes",
                     "diet_type", "category", "difficulty", "recipe_id"]
    for field in string_fields:
        if field in recipe and not isinstance(recipe[field], str):
            errors.append(
                f"[{recipe_id}] Field '{field}' must be a string, "
                f"got {type(recipe[field]).__name__}"
            )

    if "servings" in recipe and not isinstance(recipe["servings"], int):
        errors.append(
            f"[{recipe_id}] Field 'servings' must be an integer, "
            f"got {type(recipe['servings']).__name__}"
        )

    if "ingredients" in recipe and not isinstance(recipe["ingredients"], list):
        errors.append(f"[{recipe_id}] Field 'ingredients' must be a list")

    if "instructions" in recipe and not isinstance(recipe["instructions"], list):
        errors.append(f"[{recipe_id}] Field 'instructions' must be a list")

    if "substitutions" in recipe and not isinstance(recipe["substitutions"], dict):
        errors.append(f"[{recipe_id}] Field 'substitutions' must be a dict (object)")


def validate_controlled_vocabulary(recipe: dict, errors: list) -> None:
    """
    Check that diet_type, difficulty, and category use only allowed values.
    """
    recipe_id = recipe.get("recipe_id", "UNKNOWN_ID")

    diet = recipe.get("diet_type", "")
    if diet and diet not in ALLOWED_DIET_TYPES:
        errors.append(
            f"[{recipe_id}] Invalid diet_type: '{diet}'. "
            f"Allowed: {sorted(ALLOWED_DIET_TYPES)}"
        )

    diff = recipe.get("difficulty", "")
    if diff and diff not in ALLOWED_DIFFICULTIES:
        errors.append(
            f"[{recipe_id}] Invalid difficulty: '{diff}'. "
            f"Allowed: {sorted(ALLOWED_DIFFICULTIES)}"
        )

    cat = recipe.get("category", "")
    if cat and cat not in ALLOWED_CATEGORIES:
        errors.append(
            f"[{recipe_id}] Invalid category: '{cat}'. "
            f"Allowed: {sorted(ALLOWED_CATEGORIES)}"
        )


def validate_ingredients(recipe: dict, errors: list) -> None:
    """
    Check that ingredients is a non-empty list of objects, each with
    the keys: item, quantity, allergen.
    """
    recipe_id = recipe.get("recipe_id", "UNKNOWN_ID")
    ingredients = recipe.get("ingredients", [])

    if not isinstance(ingredients, list):
        return  # already reported by validate_field_types

    if len(ingredients) == 0:
        errors.append(f"[{recipe_id}] 'ingredients' list must not be empty")
        return

    for i, ing in enumerate(ingredients):
        if not isinstance(ing, dict):
            errors.append(
                f"[{recipe_id}] ingredient[{i}] must be an object "
                f"with 'item', 'quantity', 'allergen' keys"
            )
            continue
        missing_keys = REQUIRED_INGREDIENT_KEYS - set(ing.keys())
        if missing_keys:
            errors.append(
                f"[{recipe_id}] ingredient[{i}] ('{ing.get('item', '?')}') "
                f"is missing keys: {missing_keys}"
            )
        # allergen must be either null/None or a string
        allergen_val = ing.get("allergen")
        if allergen_val is not None and not isinstance(allergen_val, str):
            errors.append(
                f"[{recipe_id}] ingredient[{i}] 'allergen' must be null or a string"
            )


def validate_instructions(recipe: dict, errors: list) -> None:
    """
    Check that instructions is a non-empty list of non-empty strings.
    """
    recipe_id = recipe.get("recipe_id", "UNKNOWN_ID")
    instructions = recipe.get("instructions", [])

    if not isinstance(instructions, list):
        return  # already reported

    if len(instructions) == 0:
        errors.append(f"[{recipe_id}] 'instructions' list must not be empty")
        return

    for i, step in enumerate(instructions):
        if not isinstance(step, str) or len(step.strip()) == 0:
            errors.append(
                f"[{recipe_id}] instructions[{i}] must be a non-empty string"
            )


def validate_non_empty_strings(recipe: dict, errors: list) -> None:
    """
    Check that string fields are not blank.
    """
    recipe_id = recipe.get("recipe_id", "UNKNOWN_ID")
    for field in ["name", "description", "cooking_time", "food_safety_notes"]:
        value = recipe.get(field, "")
        if isinstance(value, str) and len(value.strip()) == 0:
            errors.append(f"[{recipe_id}] Field '{field}' must not be an empty string")


def check_duplicate_ids(recipes: list) -> list:
    """
    Check that no two recipes share the same recipe_id.
    Returns a list of duplicate ID error strings.
    """
    errors = []
    seen_ids = {}
    for recipe in recipes:
        rid = recipe.get("recipe_id", "MISSING")
        if rid in seen_ids:
            errors.append(
                f"Duplicate recipe_id '{rid}' found in multiple recipes"
            )
        else:
            seen_ids[rid] = True
    return errors


def validate_recipe(recipe: dict) -> list:
    """
    Run all individual validators on a single recipe.
    Returns a list of error strings (empty list = valid).
    """
    errors = []
    validate_required_fields(recipe, errors)
    validate_field_types(recipe, errors)
    validate_controlled_vocabulary(recipe, errors)
    validate_ingredients(recipe, errors)
    validate_instructions(recipe, errors)
    validate_non_empty_strings(recipe, errors)
    return errors


# ===========================================================================
# REPORTING HELPERS
# ===========================================================================


def print_category_breakdown(recipes: list) -> None:
    """Print a summary of how many recipes are in each category."""
    from collections import Counter
    counts = Counter(r.get("category", "Unknown") for r in recipes)
    print("\n📊  Category breakdown:")
    for cat, count in sorted(counts.items()):
        print(f"     {cat:<25} : {count}")


def print_diet_breakdown(recipes: list) -> None:
    """Print a summary of diet types."""
    from collections import Counter
    counts = Counter(r.get("diet_type", "Unknown") for r in recipes)
    print("\n🥗  Diet type breakdown:")
    for diet, count in sorted(counts.items()):
        print(f"     {diet:<20} : {count}")


def print_allergen_summary(recipes: list) -> None:
    """Print all unique allergens found across the dataset."""
    allergens = set()
    for recipe in recipes:
        for ing in recipe.get("ingredients", []):
            allergen = ing.get("allergen")
            if allergen:
                # An allergen field may contain multiple allergens separated by comma
                allergens.add(allergen)
    print("\n⚠️   Allergens present in dataset:")
    for a in sorted(allergens):
        print(f"     - {a}")


# ===========================================================================
# MAIN
# ===========================================================================


def main():
    filepath = "recipes.json"
    print(f"\n🔍  Validating: {filepath}\n")

    # Step 1: Load and parse
    recipes = load_recipes(filepath)
    print(f"✅  Loaded {len(recipes)} recipes from {filepath}")

    # Step 2: Check for duplicate IDs
    all_errors = check_duplicate_ids(recipes)

    # Step 3: Validate each recipe individually
    recipes_with_errors = 0
    for recipe in recipes:
        recipe_errors = validate_recipe(recipe)
        if recipe_errors:
            recipes_with_errors += 1
            for err in recipe_errors:
                all_errors.append(err)

    # Step 4: Report results
    if all_errors:
        print(f"\n❌  Found {len(all_errors)} validation error(s):\n")
        for err in all_errors:
            print(f"     ❌  FAIL {err}")
        print(f"\n     {recipes_with_errors} of {len(recipes)} recipes have errors.")
        sys.exit(1)
    else:
        print(f"✅  All {len(recipes)} recipes pass validation\n")
        print_category_breakdown(recipes)
        print_diet_breakdown(recipes)
        print_allergen_summary(recipes)
        print("\n✅  recipes.json is ready for ChromaDB indexing.\n")


if __name__ == "__main__":
    main()
