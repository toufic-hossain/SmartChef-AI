"""
utils.py — Shared Helper Functions
====================================
This file contains small utility functions used by multiple modules.

Why have a utils.py?
    Some operations — like splitting long text into smaller pieces or
    cleaning up extra spaces — are needed by both rag.py and recipe_matcher.py.
    Instead of copy-pasting the same code into every file, we write it here
    once and import it wherever needed.

    This follows the DRY principle: Don't Repeat Yourself.

Public functions:
    chunk_text(text, chunk_size=500, overlap=50) -> list[str]
        Splits a long string into smaller overlapping pieces for ChromaDB.

    clean_text(text) -> str
        Removes extra whitespace and normalises line breaks.

    format_recipe(recipe) -> str
        Converts a recipe dict into a readable multi-line display string.

    recipe_to_document(recipe) -> str
        Converts a recipe dict into a single searchable text document
        for ChromaDB indexing. This is the key function for RAG.
"""

import re
from typing import Union


# ---------------------------------------------------------------------------
# chunk_text
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Split a long string into overlapping pieces of roughly chunk_size characters.

    Why split text into chunks?
        ChromaDB stores and searches text as fixed-size pieces called "chunks".
        A recipe might be 1500 characters long. If we store it as one piece,
        a question about "how to marinate chicken" might miss the recipe because
        the whole document was compared, not just the marinating part.
        Smaller overlapping chunks improve search accuracy.

    What is overlap?
        If we split at exactly 500 characters, an important sentence might be
        cut in half. The overlap means the last 50 characters of chunk 1 also
        appear at the start of chunk 2, so no sentence is ever completely lost.

    Args:
        text:       The text to split.
        chunk_size: Maximum characters per chunk (default: 500).
        overlap:    Characters repeated between adjacent chunks (default: 50).

    Returns:
        A list of strings, each roughly chunk_size characters long.
        Returns [text] unchanged if text is shorter than chunk_size.

    Example:
        chunk_text("abcde" * 120, chunk_size=100, overlap=10)
        → ["abcde...abcde" (100 chars), "bcde...abcde" (100 chars), ...]
    """
    text = clean_text(text)

    # If the whole text fits in one chunk, return it as-is
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)

        # Move the window forward by (chunk_size - overlap)
        # This guarantees the next chunk starts 'overlap' characters
        # before where this one ended, creating the overlap.
        start += chunk_size - overlap

        # Safety: avoid infinite loop if overlap >= chunk_size
        if chunk_size <= overlap:
            break

    return chunks


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Remove extra whitespace, normalise newlines, and strip leading/trailing spaces.

    Why clean text?
        Recipes often have inconsistent spacing when loaded from JSON.
        Cleaning ensures that "  hello   world  " becomes "hello world",
        which is easier to read and more consistent for embedding.

    Args:
        text: Any string, possibly with extra spaces or newlines.

    Returns:
        A clean string with single spaces between words.

    Example:
        clean_text("  Hello   World  \\n\\n  ") → "Hello World"
        clean_text("dal\\n\\nrice\\n") → "dal rice"
    """
    if not isinstance(text, str):
        return ""

    # Replace newlines and tabs with a single space
    text = text.replace("\n", " ").replace("\t", " ").replace("\r", " ")

    # Collapse multiple consecutive spaces into a single space
    text = re.sub(r" +", " ", text)

    # Remove leading and trailing whitespace
    return text.strip()


# ---------------------------------------------------------------------------
# format_recipe
# ---------------------------------------------------------------------------

def format_recipe(recipe: dict) -> str:
    """
    Convert a recipe dictionary (from recipes.json) into a human-readable
    multi-line string for display in the Streamlit UI.

    This is used when showing search results or recipe cards to the user.

    Args:
        recipe: A recipe dict with the 12 required fields from recipes.json.

    Returns:
        A formatted string ready for display.

    Example output:
        🍛 Aloo Posto
        Category: Bengali | Diet: vegan | Difficulty: easy
        Cooking time: 35 minutes (plus 20 minutes soaking) | Serves: 3

        Description:
        Tender potato cubes cooked in a creamy white poppy seed paste...

        Ingredients:
          • potatoes — 4 medium, peeled and cubed
          • white poppy seeds (posto) — 4 tablespoons  ⚠️ seeds
          ...

        Instructions:
          1. Soak poppy seeds in 3 tablespoons of warm water for 20 minutes.
          2. Drain and grind...
          ...

        Food Safety: Contains poppy seeds (potential seed allergen)...
    """
    if not recipe:
        return "No recipe data available."

    # --- Header ---
    name = recipe.get("name", "Unknown Recipe")
    category = recipe.get("category", "")
    diet = recipe.get("diet_type", "")
    difficulty = recipe.get("difficulty", "")
    cooking_time = recipe.get("cooking_time", "")
    servings = recipe.get("servings", "")
    description = recipe.get("description", "")

    lines = [
        f"🍛 {name}",
        f"Category: {category} | Diet: {diet} | Difficulty: {difficulty}",
        f"Cooking time: {cooking_time} | Serves: {servings}",
        "",
        "Description:",
        f"  {description}",
        "",
        "Ingredients:",
    ]

    # --- Ingredients ---
    for ing in recipe.get("ingredients", []):
        item = ing.get("item", "")
        qty = ing.get("quantity", "")
        allergen = ing.get("allergen")
        allergen_note = f"  ⚠️ {allergen}" if allergen else ""
        lines.append(f"  • {item} — {qty}{allergen_note}")

    # --- Instructions ---
    lines.append("")
    lines.append("Instructions:")
    for i, step in enumerate(recipe.get("instructions", []), start=1):
        lines.append(f"  {i}. {step}")

    # --- Substitutions ---
    substitutions = recipe.get("substitutions", {})
    if substitutions:
        lines.append("")
        lines.append("Substitutions:")
        for ing, sub in substitutions.items():
            lines.append(f"  • {ing}: {sub}")

    # --- Food safety ---
    food_safety = recipe.get("food_safety_notes", "")
    if food_safety:
        lines.append("")
        lines.append(f"⚠️  Food Safety: {food_safety}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# recipe_to_document
# ---------------------------------------------------------------------------

def recipe_to_document(recipe: dict) -> str:
    """
    Convert a recipe dictionary into a single flat text string for ChromaDB indexing.

    Why do we need this?
        ChromaDB stores plain text strings. It cannot search a Python dictionary.
        This function flattens all important recipe fields into one paragraph
        that captures the full meaning of the recipe in natural language.

        The richer this text is, the better ChromaDB's search results will be.
        For example, including "diet_type: vegan" means a search for
        "vegan breakfast" will find this recipe even if the word "vegan"
        does not appear literally in the instructions.

    What is included:
        - Name, category, diet type, difficulty, cooking time
        - Description
        - All ingredient names (without quantities — quantities are metadata)
        - All instruction steps
        - Allergen information (for dietary filtering)

    Args:
        recipe: A recipe dict with the 12 required fields from recipes.json.

    Returns:
        A clean, flat text string ready for embedding and ChromaDB insertion.

    Example output for Aloo Posto:
        "Recipe: Aloo Posto. Category: Bengali. Diet: vegan. Difficulty: easy.
         Cooking time: 35 minutes. Description: Tender potato cubes cooked in
         a creamy white poppy seed paste with green chili and mustard oil...
         Ingredients: potatoes, white poppy seeds (posto), green chili,
         mustard oil, nigella seeds (kalonji), turmeric, salt, sugar, water.
         Instructions: Soak poppy seeds in 3 tablespoons of warm water...
         Allergens: seeds."
    """
    name = recipe.get("name", "")
    category = recipe.get("category", "")
    diet_type = recipe.get("diet_type", "")
    difficulty = recipe.get("difficulty", "")
    cooking_time = recipe.get("cooking_time", "")
    description = recipe.get("description", "")
    servings = recipe.get("servings", "")

    # Collect ingredient item names (not quantities — keep the document concise)
    ingredient_names = [
        ing.get("item", "").strip()
        for ing in recipe.get("ingredients", [])
        if ing.get("item")
    ]

    # Collect allergens from all ingredients (non-null only)
    allergens = list({
        ing.get("allergen")
        for ing in recipe.get("ingredients", [])
        if ing.get("allergen")
    })

    # Join instruction steps into a paragraph
    instructions_text = " ".join(recipe.get("instructions", []))

    # Build the document as natural-language sentences
    # This format helps the sentence-transformer understand the content well
    parts = [
        f"Recipe: {name}.",
        f"Category: {category}.",
        f"Diet type: {diet_type}.",
        f"Difficulty: {difficulty}.",
        f"Cooking time: {cooking_time}.",
        f"Serves: {servings}.",
        f"Description: {description}",
        f"Ingredients: {', '.join(ingredient_names)}.",
        f"Instructions: {instructions_text}",
    ]

    if allergens:
        parts.append(f"Allergens present: {', '.join(sorted(allergens))}.")

    food_safety = recipe.get("food_safety_notes", "")
    if food_safety:
        parts.append(f"Food safety: {food_safety}")

    return clean_text(" ".join(parts))


# ---------------------------------------------------------------------------
# parse_cooking_minutes
# ---------------------------------------------------------------------------

def parse_cooking_minutes(cooking_time_str: str) -> int:
    """
    Extract the dominant cooking time in minutes from a free-text string.

    This is used by recipe_matcher.py when filtering recipes by maximum
    cooking time. We only extract the first time number found, which
    represents the main cooking time (not soak/rest time in parentheses).

    Args:
        cooking_time_str: e.g. "35 minutes (plus 20 minutes soaking)"
                          or "1 hour 30 minutes"
                          or "10 minutes"

    Returns:
        Integer minutes. Returns 9999 if no number is found (so the recipe
        is never excluded by a time filter).

    Examples:
        parse_cooking_minutes("30 minutes")          → 30
        parse_cooking_minutes("1 hour 30 minutes")   → 90
        parse_cooking_minutes("1 hour")              → 60
        parse_cooking_minutes("10 minutes")          → 10
        parse_cooking_minutes("Not specified")       → 9999
    """
    if not cooking_time_str:
        return 9999

    text = cooking_time_str.lower()

    # Extract hours
    hour_match = re.search(r"(\d+)\s*hour", text)
    # Extract the FIRST occurrence of minutes (before any parenthesis)
    # We only want the main cooking time, not soaking/resting time
    minute_match = re.search(r"(\d+)\s*min", text)

    hours = int(hour_match.group(1)) if hour_match else 0
    minutes = int(minute_match.group(1)) if minute_match else 0

    total = hours * 60 + minutes
    return total if total > 0 else 9999
