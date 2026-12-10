"""
recipe_matcher.py — Deterministic Ingredient Matching and Ranking
==================================================================
This file provides FAST, AI-free recipe lookups based on ingredient matching.

Why have this when we already have AI and ChromaDB?
    1. Speed: Ingredient matching is instant (< 1ms). IBM Granite takes 2-5 seconds.
    2. Cost: No API credits are used for a simple "can I make X with Y?" question.
    3. Precision: Vector search finds semantically similar recipes, but it cannot
       guarantee that a recipe literally contains "chicken". This module can.
    4. Filtering: Dietary and time filters are deterministic — a vegan user should
       NEVER see non-vegan recipes, regardless of similarity scores.

How ingredient matching works (the algorithm):

    Example:
        User provides: rice, potato, onion, peas
        Recipe "Vegetable Khichuri" needs: rice, lentils, potato, carrot, peas

        Step 1 — Normalise:
            User: {"rice", "potato", "onion", "peas"}
            Recipe: {"rice", "lentils", "potato", "carrot", "peas"}

        Step 2 — Match:
            Matched: rice, potato, peas  (3 items)
            Missing: lentils, carrot     (2 items)

        Step 3 — Coverage:
            Coverage = 3 / 5 = 60%

        Step 4 — Rank all recipes by coverage descending.

Public functions:
    match_ingredients(user_ingredients, recipes, diet_filter=None,
                      max_minutes=None) -> list[dict]
        Main function. Accepts user's ingredients, all recipes from recipes.json,
        optional dietary filter, and optional time filter.
        Returns a list of match result dicts, sorted by coverage descending.

    find_by_ingredient(ingredient, recipes) -> list[dict]
        Simple keyword search — returns recipes that contain an ingredient.

    find_by_name(name, recipes) -> list[dict]
        Returns recipes whose name contains the given keyword.

    list_all_recipes() -> list[dict]
        Loads and returns all recipes from recipes.json.

    normalise_ingredient(text) -> str
        Normalises an ingredient name for consistent comparison.

Match result dict structure:
    {
        "recipe":        <full recipe dict from recipes.json>,
        "matched":       ["rice", "potato", "peas"],
        "missing":       ["lentils", "carrot"],
        "coverage_pct":  60.0,
        "matched_count": 3,
        "total_count":   5,
        "unused_user_ingredients": ["onion"]
    }
"""

import json
import re
from pathlib import Path

from utils import parse_cooking_minutes


# ---------------------------------------------------------------------------
# _RECIPES_PATH — location of recipes.json relative to this file
# ---------------------------------------------------------------------------
_RECIPES_PATH = Path(__file__).parent / "recipes.json"


# ---------------------------------------------------------------------------
# list_all_recipes
# ---------------------------------------------------------------------------

def list_all_recipes() -> list:
    """
    Load and return all recipes from recipes.json.

    Returns:
        A list of recipe dicts. Returns an empty list if the file is missing
        or unreadable — never raises an exception.
    """
    if not _RECIPES_PATH.exists():
        return []
    try:
        with open(_RECIPES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


# ---------------------------------------------------------------------------
# normalise_ingredient
# ---------------------------------------------------------------------------

def normalise_ingredient(text: str) -> str:
    """
    Normalise an ingredient name for consistent matching.

    What normalisation does:
        1. Lowercase: "Chicken" → "chicken"
        2. Strip leading/trailing whitespace: "  rice  " → "rice"
        3. Collapse internal whitespace: "green   chili" → "green chili"
        4. Remove parenthetical qualifiers: "rice (basmati)" → "rice"
        5. Remove common measurement words that sometimes appear in names:
           "2 cups rice" → "rice"
           "fresh ginger" is kept as-is (adjective is meaningful)

    Why normalise?
        Without normalisation, "Chicken" and "chicken" would not match,
        and "rice (basmati)" would not match "rice". Normalisation ensures
        that minor variations in how users type ingredients still produce
        correct matches.

    Args:
        text: Raw ingredient text from user input or recipes.json.

    Returns:
        A normalised lowercase string.

    Examples:
        normalise_ingredient("Chicken")           → "chicken"
        normalise_ingredient("  POTATO  ")        → "potato"
        normalise_ingredient("rice (basmati)")    → "rice"
        normalise_ingredient("fresh ginger")      → "fresh ginger"
        normalise_ingredient("2 cups flour")      → "flour"
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower().strip()

    # Remove content in parentheses: "rice (basmati)" → "rice "
    text = re.sub(r"\(.*?\)", "", text)

    # Remove leading numbers and common measurement words
    # e.g. "2 cups rice" → "rice", "1 teaspoon salt" → "salt"
    text = re.sub(
        r"^\d+[\d./]*\s*(cup|cups|tablespoon|tbsp|teaspoon|tsp|gram|grams|g|kg|ml|litre|liter|oz|lb|piece|pieces|clove|cloves|inch|small|medium|large|whole|fresh|dried|frozen|canned|chopped|sliced|minced|grated|diced|peeled|boneless|bone-in)s?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def _normalise_set(ingredients_list: list) -> set:
    """
    Convert a list of ingredient strings into a normalised set.

    Used internally to prepare both user ingredients and recipe ingredients
    for set-based comparison.
    """
    return {normalise_ingredient(item) for item in ingredients_list if item}


# ---------------------------------------------------------------------------
# _recipe_ingredient_names
# ---------------------------------------------------------------------------

def _recipe_ingredient_names(recipe: dict) -> list:
    """
    Extract the ingredient item names from a recipe dict.

    Args:
        recipe: A recipe dict from recipes.json.

    Returns:
        A list of ingredient name strings, e.g. ["chicken", "lemon", "garlic"].
    """
    return [
        ing.get("item", "")
        for ing in recipe.get("ingredients", [])
        if ing.get("item")
    ]


# ---------------------------------------------------------------------------
# _match_one_recipe
# ---------------------------------------------------------------------------

def _match_one_recipe(recipe: dict, user_ingredient_set: set) -> dict:
    """
    Calculate how well a single recipe matches the user's available ingredients.

    This is the core matching algorithm. It:
    1. Gets the normalised recipe ingredient names.
    2. Intersects them with the user's normalised ingredients → matched.
    3. Finds what is in the recipe but NOT in the user's list → missing.
    4. Calculates coverage percentage.
    5. Finds user ingredients that are not needed by this recipe → unused.

    Args:
        recipe:               A recipe dict from recipes.json.
        user_ingredient_set:  A set of normalised user ingredient strings.

    Returns:
        A match result dict (see module docstring for structure).
    """
    raw_recipe_ings = _recipe_ingredient_names(recipe)
    recipe_set = _normalise_set(raw_recipe_ings)

    total_count = len(recipe_set)
    if total_count == 0:
        return {
            "recipe": recipe,
            "matched": [],
            "missing": [],
            "coverage_pct": 0.0,
            "matched_count": 0,
            "total_count": 0,
            "unused_user_ingredients": sorted(user_ingredient_set),
        }

    # Ingredients the user HAS that the recipe NEEDS
    matched_set = recipe_set & user_ingredient_set

    # Ingredients the recipe NEEDS that the user does NOT have
    missing_set = recipe_set - user_ingredient_set

    # User ingredients that are NOT needed by this recipe
    unused_set = user_ingredient_set - recipe_set

    coverage_pct = round((len(matched_set) / total_count) * 100, 1)

    return {
        "recipe": recipe,
        "matched": sorted(matched_set),
        "missing": sorted(missing_set),
        "coverage_pct": coverage_pct,
        "matched_count": len(matched_set),
        "total_count": total_count,
        "unused_user_ingredients": sorted(unused_set),
    }


# ---------------------------------------------------------------------------
# match_ingredients  (MAIN PUBLIC FUNCTION)
# ---------------------------------------------------------------------------

def match_ingredients(
    user_ingredients: list,
    recipes: list,
    diet_filter: str | None = None,
    max_minutes: int | None = None,
) -> list:
    """
    Match user-provided ingredients against all recipes and return ranked results.

    This is the MAIN function called by app.py and rag.py.

    Algorithm:
        1. Normalise user ingredients.
        2. Apply dietary filter (remove recipes that do not match).
        3. Apply cooking-time filter (remove recipes that take too long).
        4. For each remaining recipe, calculate coverage %.
        5. Sort by coverage descending (best match first).
        6. Return all results (caller decides how many to show).

    Args:
        user_ingredients: A list of ingredient strings the user has available.
                          e.g. ["rice", "potato", "Onion", "PEAS"]
        recipes:          The full recipe list (from list_all_recipes() or
                          passed in directly).
        diet_filter:      Optional. If provided, only recipes with this
                          diet_type are returned. Case-insensitive.
                          Allowed: "vegetarian", "vegan", "non-vegetarian",
                                   "eggetarian"
        max_minutes:      Optional. Maximum cooking time in minutes.
                          Recipes taking longer are excluded.
                          Does NOT include soaking/resting time.

    Returns:
        A list of match result dicts, sorted by coverage_pct descending.
        Returns an empty list if user_ingredients or recipes is empty.

    Example:
        results = match_ingredients(
            user_ingredients=["rice", "potato", "onion", "peas"],
            recipes=list_all_recipes(),
            diet_filter="vegan",
            max_minutes=60
        )
        # results[0] is the recipe with the highest ingredient coverage
        print(results[0]["recipe"]["name"])        # Vegetable Khichuri
        print(results[0]["coverage_pct"])          # 60.0
        print(results[0]["matched"])               # ['peas', 'potato', 'rice']
        print(results[0]["missing"])               # ['carrot', 'lentils', ...]
    """
    # Guard: empty inputs return nothing
    if not user_ingredients or not recipes:
        return []

    # Step 1 — Normalise user ingredients into a set
    user_set = _normalise_set(user_ingredients)
    if not user_set:
        return []

    # Step 2 — Apply dietary filter (before matching — saves work)
    if diet_filter:
        diet_lower = diet_filter.lower().strip()
        recipes = [
            r for r in recipes
            if r.get("diet_type", "").lower() == diet_lower
        ]

    # Step 3 — Apply cooking-time filter
    if max_minutes is not None and max_minutes > 0:
        recipes = [
            r for r in recipes
            if parse_cooking_minutes(r.get("cooking_time", "")) <= max_minutes
        ]

    if not recipes:
        return []

    # Step 4 — Match each recipe against user ingredients
    results = [_match_one_recipe(r, user_set) for r in recipes]

    # Step 5 — Sort by coverage descending, then by missing count ascending
    # (less missing = more achievable recipe)
    results.sort(
        key=lambda x: (-x["coverage_pct"], x["matched_count"] - x["total_count"])
    )

    return results


# ---------------------------------------------------------------------------
# find_by_ingredient
# ---------------------------------------------------------------------------

def find_by_ingredient(ingredient: str, recipes: list | None = None) -> list:
    """
    Return all recipes that contain a given ingredient.

    This is a simple keyword search — no coverage calculation.
    Use match_ingredients() for ranked results with coverage data.

    Args:
        ingredient: The ingredient to search for (case-insensitive).
        recipes:    Optional list of recipes. If None, loads from recipes.json.

    Returns:
        A list of recipe dicts whose ingredient list contains a match.

    Example:
        find_by_ingredient("chicken") → [ButterChicken, ChickenBiryani, ...]
        find_by_ingredient("zzz")     → []
    """
    if recipes is None:
        recipes = list_all_recipes()

    if not ingredient or not recipes:
        return []

    normalised_query = normalise_ingredient(ingredient)

    return [
        r for r in recipes
        if any(
            normalised_query in normalise_ingredient(ing.get("item", ""))
            for ing in r.get("ingredients", [])
        )
    ]


# ---------------------------------------------------------------------------
# find_by_name
# ---------------------------------------------------------------------------

def find_by_name(name: str, recipes: list | None = None) -> list:
    """
    Return all recipes whose name contains the given keyword (case-insensitive).

    Args:
        name:    The keyword to search for in recipe names.
        recipes: Optional list of recipes. If None, loads from recipes.json.

    Returns:
        A list of matching recipe dicts.

    Example:
        find_by_name("dal") → [DalMakhani, PalakDal, DalTadka, ...]
        find_by_name("xyz") → []
    """
    if recipes is None:
        recipes = list_all_recipes()

    if not name or not recipes:
        return []

    query = name.lower().strip()
    return [
        r for r in recipes
        if query in r.get("name", "").lower()
    ]


# ---------------------------------------------------------------------------
# format_match_result  (helper for display)
# ---------------------------------------------------------------------------

def format_match_result(result: dict) -> str:
    """
    Convert a single match result dict into a human-readable summary string.

    Used by app.py and test_retrieval.py to display results clearly.

    Args:
        result: A match result dict from match_ingredients().

    Returns:
        A formatted multi-line string.
    """
    recipe = result.get("recipe", {})
    name = recipe.get("name", "Unknown")
    diet = recipe.get("diet_type", "")
    cooking_time = recipe.get("cooking_time", "")
    difficulty = recipe.get("difficulty", "")
    coverage = result.get("coverage_pct", 0)
    matched = result.get("matched", [])
    missing = result.get("missing", [])
    unused = result.get("unused_user_ingredients", [])
    total = result.get("total_count", 0)
    matched_count = result.get("matched_count", 0)

    lines = [
        f"📋 {name}",
        f"   Diet: {diet} | Difficulty: {difficulty} | Time: {cooking_time}",
        f"   Coverage: {matched_count}/{total} = {coverage}%",
        f"   ✅ You have:  {', '.join(matched) if matched else 'none'}",
        f"   ❌ You need:  {', '.join(missing) if missing else 'nothing — you have everything!'}",
    ]
    if unused:
        lines.append(f"   🗂  Not used:  {', '.join(unused)}")

    return "\n".join(lines)
