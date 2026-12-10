"""
test_retrieval.py — RAG Retrieval Demo Script
===============================================
Run this script to test the ChromaDB retrieval pipeline WITHOUT calling IBM Granite.
It shows you which recipes are retrieved for each query.

This script does NOT use your IBM credentials. It runs entirely locally.

Usage:
    py test_retrieval.py

What it does:
    1. Loads all recipes from recipes.json into ChromaDB (first run only)
    2. Runs 5 test queries against ChromaDB
    3. Shows the top-3 retrieved recipes for each query with their metadata
    4. Demonstrates the ingredient matching system

Expected output (actual recipe names will appear):
    ============================================================
     SmartChef AI — RAG Retrieval Test (No IBM API required)
    ============================================================

    Setting up ChromaDB...
    ✅ ChromaDB ready: 41 recipe documents indexed

    ─────────────────────────────────────────────────────────
    Query 1: "vegan Indian breakfast"
    Retrieved 3 results:
      1. Poha              (distance: 0.1823, diet: vegan)
      2. Upma              (distance: 0.2041, diet: vegetarian)
      3. Dosa with Coconut Chutney (distance: 0.2156, diet: vegan)
    ...
"""

import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

# ---------------------------------------------------------------------------
# Windows SQLite patch must run BEFORE importing rag
# ---------------------------------------------------------------------------
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

from rag import load_recipes_to_chroma, retrieve_context, get_collection_info, build_prompt
from recipe_matcher import match_ingredients, list_all_recipes, format_match_result


def print_separator(char="-", width=62):
    print(char * width)


def run_retrieval_tests():
    """Run 5 test queries and display the retrieved recipes."""

    print()
    print("=" * 62)
    print("  SmartChef AI — RAG Retrieval Test (No IBM API required)")
    print("=" * 62)
    print()

    # -------------------------------------------------------------------------
    # Step 1: Build the ChromaDB index
    # -------------------------------------------------------------------------
    print("  Setting up ChromaDB...")
    try:
        count = load_recipes_to_chroma()
        info = get_collection_info()
        print(f"  ✅ ChromaDB ready: {info['count']} recipe documents indexed")
        print()
    except FileNotFoundError as e:
        print(f"  ❌ Could not find recipes.json: {e}")
        print("  Run this script from the SmartChef-AI directory.")
        sys.exit(1)
    except Exception as e:
        print(f"  ❌ ChromaDB setup failed: {e}")
        print()
        print("  Troubleshooting tips:")
        print("  1. Install requirements: pip install -r requirements.txt")
        print("  2. Install torch (CPU): pip install torch --index-url https://download.pytorch.org/whl/cpu")
        print("  3. Windows SQLite fix: pip install pysqlite3-binary")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Step 2: Vector search tests
    # -------------------------------------------------------------------------

    test_queries = [
        {
            "label": "Query 1 — Bengali dishes with mustard oil",
            "query": "Bengali dish with mustard oil and fish",
            "diet_filter": None,
            "n": 3,
        },
        {
            "label": "Query 2 — Vegan Indian breakfast",
            "query": "quick vegan Indian breakfast",
            "diet_filter": "vegan",
            "n": 3,
        },
        {
            "label": "Query 3 — Poppy seeds recipe",
            "query": "potato cooked with poppy seeds posto",
            "diet_filter": None,
            "n": 3,
        },
        {
            "label": "Query 4 — Egg-based dishes",
            "query": "egg breakfast spiced scrambled",
            "diet_filter": None,
            "n": 3,
        },
        {
            "label": "Query 5 — Rice and lentils khichuri",
            "query": "rice and lentils cooked together Bengali festival",
            "diet_filter": None,
            "n": 3,
        },
    ]

    for test in test_queries:
        print_separator()
        print(f"  🔍 {test['label']}")
        print(f"  Query: \"{test['query']}\"")
        if test["diet_filter"]:
            print(f"  Diet filter: {test['diet_filter']}")
        print()

        results = retrieve_context(
            query=test["query"],
            n_results=test["n"],
            diet_filter=test["diet_filter"],
        )

        if not results:
            print("  ⚠️  No results returned (collection may be empty).")
        else:
            for i, result in enumerate(results, start=1):
                meta = result.get("metadata", {})
                name = meta.get("name", "Unknown")
                diet = meta.get("diet_type", "")
                category = meta.get("category", "")
                difficulty = meta.get("difficulty", "")
                distance = result.get("distance", "?")

                print(f"  {i}. {name}")
                print(f"     Category: {category} | Diet: {diet} | Difficulty: {difficulty}")
                print(f"     Similarity distance: {distance}  (lower = more relevant)")
                # Show first 120 chars of the stored document
                doc_preview = result.get("text", "")[:120] + "..."
                print(f"     Preview: {doc_preview}")
                print()

    # -------------------------------------------------------------------------
    # Step 3: Ingredient matching demo
    # -------------------------------------------------------------------------

    print("=" * 62)
    print("  🥕 Ingredient Matching Demo")
    print("=" * 62)
    print()
    print("  Scenario: User has rice, potato, onion, peas, ghee")
    print("  Filter: vegetarian only, max 60 minutes")
    print()

    user_ingredients = ["rice", "potato", "onion", "peas", "ghee"]
    all_recipes = list_all_recipes()

    match_results = match_ingredients(
        user_ingredients=user_ingredients,
        recipes=all_recipes,
        diet_filter="vegetarian",
        max_minutes=60,
    )

    if not match_results:
        print("  No matching recipes found for these filters.")
    else:
        print(f"  Found {len(match_results)} vegetarian recipes within 60 minutes.")
        print(f"  Showing top 5 by ingredient coverage:\n")
        for i, result in enumerate(match_results[:5], start=1):
            print(f"  {i}. {format_match_result(result)}")
            print()

    # -------------------------------------------------------------------------
    # Step 4: Show the prompt that would be sent to IBM Granite
    # -------------------------------------------------------------------------

    print("=" * 62)
    print("  📝 Sample RAG Prompt (what would be sent to IBM Granite)")
    print("=" * 62)
    print()
    print("  Query: 'How do I make Aloo Posto?'")
    print()

    sample_chunks = retrieve_context("How do I make Aloo Posto?", n_results=2)
    sample_prompt = build_prompt(
        query="How do I make Aloo Posto?",
        context_chunks=sample_chunks,
        user_context={"diet_preference": "vegan"},
    )

    # Show only the first 600 characters to keep output readable
    print("  First 600 characters of the prompt:")
    print("  " + "-" * 58)
    for line in sample_prompt[:600].split("\n"):
        print(f"  {line}")
    print("  ...")
    print("  " + "-" * 58)
    print()

    print("=" * 62)
    print("  ✅ Retrieval test complete.")
    print("     Next step: run 'py test_connection.py' to test IBM Granite.")
    print("=" * 62)
    print()


if __name__ == "__main__":
    run_retrieval_tests()
