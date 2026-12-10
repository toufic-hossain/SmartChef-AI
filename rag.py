"""
rag.py — Retrieval-Augmented Generation (RAG) Engine
======================================================
This file is the BRAIN of SmartChef AI.

What is RAG? (Explained simply)
    RAG = Retrieval-Augmented Generation.
    Instead of asking IBM Granite 4 to answer entirely from memory, we first
    SEARCH our recipe database for the most relevant recipes, then give those
    recipes to Granite as background reading before it generates an answer.

    Think of it like an open-book exam:
        Step 1 — Retrieval: Find the relevant pages in your recipe book.
        Step 2 — Generation: Read those pages and write your answer.

    This produces better, more accurate answers because Granite is grounded
    in real recipes rather than relying purely on its training data.

What is an embedding? (Explained simply)
    An embedding is a list of 384 numbers that represents the MEANING of a
    piece of text. Similar meanings produce similar number lists. This allows
    ChromaDB to find recipes that are semantically related to your question,
    even if they do not share the exact same words.

    Example:
        "Indian flatbread"       → [0.12, -0.34, 0.09, ...]  (384 numbers)
        "paratha roti naan"      → [0.11, -0.33, 0.10, ...]  (similar)
        "quantum physics"        → [0.78,  0.92, -0.45, ...]  (very different)

Public functions:
    load_recipes_to_chroma(chroma_path=".chroma", force_rebuild=False)
        Reads recipes.json, converts each recipe to a text document,
        embeds it, and stores it in ChromaDB. Idempotent — safe to call
        repeatedly without creating duplicates.

    retrieve_context(query, n_results=4, chroma_path=".chroma") -> list[dict]
        Searches ChromaDB for the top-N recipes most relevant to the query.
        Returns a list of result dicts with "text" and "metadata" keys.

    build_prompt(query, context_chunks, user_context=None) -> str
        Builds the final prompt string sent to IBM Granite 4.

    ask_recipe_question(user_query, user_context=None) -> str
        The MAIN PUBLIC FUNCTION called by app.py.
        Orchestrates: retrieve → build_prompt → granite.generate_response
        Returns the AI-generated answer as a plain string.

    get_collection_info() -> dict
        Returns the number of documents in ChromaDB and whether it is ready.

ChromaDB folder:  .chroma/   (auto-created on first run, never committed to Git)
Embedding model:  all-MiniLM-L6-v2  (runs locally, 80MB download)
Collection name:  recipes  (must match exactly throughout the project)
"""

# ---------------------------------------------------------------------------
# Windows SQLite compatibility patch for ChromaDB
# ChromaDB requires SQLite >= 3.35.
# Windows sometimes ships an older bundled SQLite.
# pysqlite3-binary provides a newer version.
# This patch must appear BEFORE any chromadb import.
# ---------------------------------------------------------------------------
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    # pysqlite3-binary is not installed — SQLite is probably new enough.
    # If ChromaDB fails later with "sqlite3 version" error, install it:
    #   pip install pysqlite3-binary
    pass

import json
import os
from pathlib import Path
from functools import lru_cache

import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

import granite
from utils import recipe_to_document, clean_text


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# This exact name must be used in every ChromaDB operation in this file.
COLLECTION_NAME = "recipes"

# Path to recipes.json (relative to this file's location)
_RECIPES_PATH = Path(__file__).parent / "recipes.json"

# Default path for the persistent ChromaDB database folder
_DEFAULT_CHROMA_PATH = str(Path(__file__).parent / ".chroma")

# Embedding model name — must match AGENTS.md
_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# _get_embedding_function (cached)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_embedding_function():
    """
    Load the sentence-transformer embedding model and return a ChromaDB-
    compatible embedding function.

    Why @lru_cache?
        Loading the model from disk takes ~2 seconds. With the cache, it only
        loads once per Python session, no matter how many times this function
        is called. Streamlit re-runs the entire script on every user
        interaction, so caching avoids a 2-second delay on every click.

    Returns:
        A chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction
        object that ChromaDB uses to convert text into vectors.
    """
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=_EMBEDDING_MODEL
    )


# ---------------------------------------------------------------------------
# _get_client
# ---------------------------------------------------------------------------

def _get_client(chroma_path: str):
    """
    Create or reuse a persistent ChromaDB client at the given path.

    What is a persistent client?
        A PersistentClient saves all embeddings to disk (in .chroma/).
        When you restart the application, all previously indexed recipes
        are still there — you do not need to re-index them.

    Args:
        chroma_path: Path to the ChromaDB folder (e.g. ".chroma").

    Returns:
        A chromadb.PersistentClient instance.
    """
    return chromadb.PersistentClient(path=chroma_path)


# ---------------------------------------------------------------------------
# _load_recipes_json
# ---------------------------------------------------------------------------

def _load_recipes_json() -> list:
    """
    Load all recipes from recipes.json.

    Returns:
        A list of recipe dicts. Raises FileNotFoundError if the file is missing.
    """
    if not _RECIPES_PATH.exists():
        raise FileNotFoundError(
            f"recipes.json not found at: {_RECIPES_PATH}\n"
            "Make sure you are running the app from the SmartChef-AI directory."
        )
    with open(_RECIPES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# load_recipes_to_chroma  (PUBLIC)
# ---------------------------------------------------------------------------

def load_recipes_to_chroma(
    chroma_path: str = _DEFAULT_CHROMA_PATH,
    force_rebuild: bool = False,
) -> int:
    """
    Index all recipes from recipes.json into ChromaDB.

    This function:
        1. Loads all recipes from recipes.json.
        2. Converts each recipe to a flat text document using recipe_to_document().
        3. Checks whether each recipe already exists in ChromaDB (by recipe_id).
        4. Only inserts recipes that are NOT already stored (idempotent).
        5. Returns the total number of documents now in the collection.

    Why idempotent?
        If you call this function twice, the second call does nothing —
        it does not create duplicate records. This is safe to call at
        application startup on every run.

    Args:
        chroma_path:   Path where ChromaDB will store its data.
                       Default: ".chroma" in the project root.
        force_rebuild: If True, deletes the existing collection and re-indexes
                       all recipes from scratch. Use this when recipes.json
                       has been updated with new or changed recipes.

    Returns:
        The total number of recipe documents now in the collection.

    Raises:
        FileNotFoundError: If recipes.json does not exist.
    """
    recipes = _load_recipes_json()
    client = _get_client(chroma_path)
    ef = _get_embedding_function()

    # If force_rebuild is True, delete the old collection completely
    if force_rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"[rag.py] Force rebuild: deleted existing '{COLLECTION_NAME}' collection.")
        except Exception:
            pass  # Collection did not exist — that is fine

    # Get or create the collection.
    # get_or_create_collection is idempotent — returns existing collection if
    # it already exists, or creates a new empty one if it does not.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},  # Use cosine similarity for search
    )

    # Find out which recipe_ids are already in ChromaDB
    existing = collection.get(include=[])  # Get IDs only — no need for documents
    existing_ids = set(existing.get("ids", []))

    # Build lists of new documents to insert
    new_ids = []
    new_documents = []
    new_metadatas = []

    for recipe in recipes:
        recipe_id = recipe.get("recipe_id", "")
        if not recipe_id:
            continue  # Skip recipes without an ID (should not happen with valid data)

        # Use recipe_id as the ChromaDB document ID
        # This ensures uniqueness and enables idempotency checks
        doc_id = recipe_id

        if doc_id in existing_ids:
            continue  # Already indexed — skip

        # Convert the recipe dict to a searchable text document
        document_text = recipe_to_document(recipe)

        # Collect metadata — stored alongside the embedding for filtering
        # and retrieval without re-loading the full recipe
        metadata = {
            "recipe_id":   recipe_id,
            "name":        recipe.get("name", ""),
            "diet_type":   recipe.get("diet_type", ""),
            "category":    recipe.get("category", ""),
            "difficulty":  recipe.get("difficulty", ""),
            "cooking_time": recipe.get("cooking_time", ""),
            "servings":    str(recipe.get("servings", "")),
        }

        new_ids.append(doc_id)
        new_documents.append(document_text)
        new_metadatas.append(metadata)

    # Insert new documents in one batch call (more efficient than one-by-one)
    if new_ids:
        collection.add(
            ids=new_ids,
            documents=new_documents,
            metadatas=new_metadatas,
        )
        print(f"[rag.py] Indexed {len(new_ids)} new recipe(s) into ChromaDB.")
    else:
        print(f"[rag.py] All {len(recipes)} recipes already in ChromaDB — nothing to add.")

    total = collection.count()
    print(f"[rag.py] ChromaDB collection '{COLLECTION_NAME}' now contains {total} document(s).")
    return total


# ---------------------------------------------------------------------------
# _ensure_collection_ready
# ---------------------------------------------------------------------------

def _ensure_collection_ready(chroma_path: str = _DEFAULT_CHROMA_PATH):
    """
    Check whether .chroma/ exists and has documents. If not, auto-build it.

    This is called at the start of retrieve_context() so that the first
    query automatically triggers indexing if ChromaDB is empty.
    """
    chroma_dir = Path(chroma_path)
    client = _get_client(chroma_path)
    ef = _get_embedding_function()

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
        )
        if collection.count() > 0:
            return  # Already populated — nothing to do
    except Exception:
        pass  # Collection does not exist yet

    # Build the index
    print("[rag.py] ChromaDB collection is empty or missing. Building index...")
    load_recipes_to_chroma(chroma_path=chroma_path)


# ---------------------------------------------------------------------------
# retrieve_context  (PUBLIC)
# ---------------------------------------------------------------------------

def retrieve_context(
    query: str,
    n_results: int = 4,
    chroma_path: str = _DEFAULT_CHROMA_PATH,
    diet_filter: str | None = None,
) -> list:
    """
    Search ChromaDB for the top-N recipe documents most relevant to the query.

    How it works:
        1. The query string is converted to a 384-dimensional vector (embedding)
           using the same all-MiniLM-L6-v2 model that was used for indexing.
        2. ChromaDB compares this query vector against all stored recipe vectors
           using cosine similarity.
        3. The N most similar recipes are returned.

    Why is this better than a simple keyword search?
        A keyword search for "Indian flatbread" would only find recipes
        that literally contain those words. A vector search also finds
        "paratha", "roti", "naan", "luchi" because they are semantically
        related, even without exact word matches.

    Important: vector search is for semantic relevance only. Use recipe_matcher.py
        for exact dietary restriction and ingredient availability filtering.

    Args:
        query:       The user's question or ingredient list.
        n_results:   How many recipe chunks to retrieve (default: 4).
        chroma_path: Path to the ChromaDB folder.
        diet_filter: Optional ChromaDB metadata filter. If provided, only
                     returns recipes with this diet_type. This is a hard
                     filter — not similarity-based.
                     Example: diet_filter="vegan"

    Returns:
        A list of dicts, each with:
            "text"     → the recipe document text that was stored
            "metadata" → dict with recipe_id, name, diet_type, category, etc.
            "distance" → cosine distance (lower = more similar; range 0 to 2)

    Returns [] if the query is empty or the collection is empty.
    """
    # Guard against empty query
    if not query or not query.strip():
        return []

    # Ensure the collection is ready (auto-builds if empty)
    _ensure_collection_ready(chroma_path)

    client = _get_client(chroma_path)
    ef = _get_embedding_function()

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )

    # Clamp n_results to the number of documents in the collection
    total_docs = collection.count()
    if total_docs == 0:
        return []
    n_results = min(n_results, total_docs)

    # Build optional ChromaDB where-filter for dietary restrictions
    # This is a HARD filter — only recipes with this diet_type are searched
    where_filter = None
    if diet_filter and diet_filter.strip():
        where_filter = {"diet_type": {"$eq": diet_filter.lower().strip()}}

    # Execute the vector similarity search
    query_kwargs = {
        "query_texts": [clean_text(query)],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter:
        query_kwargs["where"] = where_filter

    results = collection.query(**query_kwargs)

    # ChromaDB returns nested lists (one list per query text)
    # We only have one query text, so we take index [0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    # Zip into a list of clean dicts
    output = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        output.append({
            "text":     doc,
            "metadata": meta,
            "distance": round(float(dist), 4),
        })

    return output


# ---------------------------------------------------------------------------
# build_prompt  (PUBLIC)
# ---------------------------------------------------------------------------

def build_prompt(
    query: str,
    context_chunks: list,
    user_context: dict | None = None,
) -> str:
    """
    Build the final prompt string sent to IBM Granite 4.

    What goes into a good RAG prompt?
        1. A clear system instruction telling Granite its role.
        2. The retrieved recipe context (the "open book").
        3. Any extra user context (ingredients, dietary needs, language).
        4. The user's actual question.

    Why structure the prompt this way?
        IBM Granite 4 follows the standard instruction-tuned format.
        Putting the context before the question ensures Granite uses
        the retrieved recipes rather than relying only on its training.

    Args:
        query:          The user's question or request.
        context_chunks: Output of retrieve_context() — list of result dicts
                        with "text" and "metadata" keys.
        user_context:   Optional dict with extra information from the user:
                        {
                            "available_ingredients": ["rice", "potato", ...],
                            "diet_preference":       "vegan",
                            "max_cooking_minutes":   60,
                            "servings":              4,
                            "language":              "english" or "bengali"
                        }

    Returns:
        A complete prompt string ready to be sent to granite.generate_response().
    """
    user_context = user_context or {}
    language = user_context.get("language", "english").lower()

    # --- System instruction ---
    if language == "bengali":
        system_instruction = (
            "আপনি SmartChef AI, একটি সহায়ক রান্নার সহকারী। "
            "নিচে দেওয়া রেসিপি তথ্যের উপর ভিত্তি করে বাংলায় উত্তর দিন। "
            "শুধুমাত্র প্রদত্ত রেসিপি ব্যবহার করুন। "
            "কোনো পুষ্টিগত বা চিকিৎসা দাবি করবেন না।"
        )
    else:
        system_instruction = (
            "You are SmartChef AI, a helpful cooking assistant. "
            "Answer the user's cooking question using ONLY the recipe information provided below. "
            "If the retrieved recipes do not contain enough information to answer, say so clearly. "
            "Do not invent ingredients, steps, or nutritional facts. "
            "Do not make medical or health claims. "
            "Always mention food safety notes when relevant."
        )

    # --- Retrieved recipe context ---
    if context_chunks:
        context_lines = ["--- Retrieved Recipes ---"]
        for i, chunk in enumerate(context_chunks, start=1):
            meta = chunk.get("metadata", {})
            recipe_name = meta.get("name", f"Recipe {i}")
            relevance = chunk.get("distance", "?")
            context_lines.append(
                f"\n[Recipe {i}: {recipe_name} | similarity distance: {relevance}]"
            )
            context_lines.append(chunk.get("text", ""))
        context_text = "\n".join(context_lines)
    else:
        context_text = (
            "No matching recipes were found in the SmartChef AI recipe database "
            "for this query."
        )

    # --- User context section (optional extra information) ---
    extra_lines = []

    available = user_context.get("available_ingredients", [])
    if available:
        extra_lines.append(f"User's available ingredients: {', '.join(available)}")

    diet = user_context.get("diet_preference", "")
    if diet:
        extra_lines.append(f"User's dietary preference: {diet}")

    max_time = user_context.get("max_cooking_minutes")
    if max_time:
        extra_lines.append(f"Maximum cooking time the user has: {max_time} minutes")

    servings = user_context.get("servings")
    if servings:
        extra_lines.append(f"Number of servings needed: {servings}")

    extra_section = "\n".join(extra_lines)

    # --- Assemble the full prompt ---
    parts = [
        f"[System]\n{system_instruction}",
        f"\n[Context]\n{context_text}",
    ]

    if extra_section:
        parts.append(f"\n[User Context]\n{extra_section}")

    parts.append(f"\n[Question]\n{query}")
    parts.append("\n[Answer]")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# ask_recipe_question  (MAIN PUBLIC FUNCTION)
# ---------------------------------------------------------------------------

def ask_recipe_question(
    user_query: str,
    user_context: dict | None = None,
    n_results: int = 4,
    chroma_path: str = _DEFAULT_CHROMA_PATH,
) -> str:
    """
    The MAIN function called by app.py.

    Orchestrates the full RAG pipeline:
        1. Validate the query.
        2. Retrieve relevant recipes from ChromaDB.
        3. Build the prompt.
        4. Send to IBM Granite 4 for generation.
        5. Return the AI-generated answer.

    Args:
        user_query:   The user's question. Must be a non-empty string.
        user_context: Optional dict with available ingredients, dietary
                      preference, max cooking time, servings, language.
                      See build_prompt() docstring for the full schema.
        n_results:    Number of recipe chunks to retrieve (default: 4).
        chroma_path:  Path to ChromaDB folder.

    Returns:
        A string — either the AI-generated answer or a user-readable error message.
        Never raises an exception.
    """
    # Guard: empty query
    if not user_query or not user_query.strip():
        return (
            "Please ask a recipe question. "
            "For example: 'What can I cook with chicken and lemon?'"
        )

    # Step 1 — Retrieve relevant recipes from ChromaDB
    diet_filter = None
    if user_context:
        diet_filter = user_context.get("diet_preference")

    context_chunks = retrieve_context(
        query=user_query,
        n_results=n_results,
        chroma_path=chroma_path,
        diet_filter=diet_filter,
    )

    # Step 2 — Build the prompt
    prompt = build_prompt(
        query=user_query,
        context_chunks=context_chunks,
        user_context=user_context,
    )

    # Step 3 — Send to IBM Granite 4 and return the answer
    # granite.generate_response() never raises — it returns error strings
    return granite.generate_response(prompt)


# ---------------------------------------------------------------------------
# get_collection_info  (PUBLIC — used by app.py status display)
# ---------------------------------------------------------------------------

def get_collection_info(chroma_path: str = _DEFAULT_CHROMA_PATH) -> dict:
    """
    Return information about the current state of the ChromaDB collection.

    Used by app.py to show a status indicator in the sidebar.

    Returns:
        dict with keys:
            "count"   → number of documents in the collection (int)
            "ready"   → True if count > 0, False otherwise (bool)
            "path"    → the chroma_path string
    """
    try:
        client = _get_client(chroma_path)
        ef = _get_embedding_function()
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
        count = collection.count()
        return {"count": count, "ready": count > 0, "path": chroma_path}
    except Exception:
        return {"count": 0, "ready": False, "path": chroma_path}


# ---------------------------------------------------------------------------
# rebuild_collection  (PUBLIC — called by the "Reload" button in app.py)
# ---------------------------------------------------------------------------

def rebuild_collection(chroma_path: str = _DEFAULT_CHROMA_PATH) -> str:
    """
    Delete and completely rebuild the ChromaDB collection from recipes.json.

    When to use:
        Call this when you have added, removed, or edited recipes in
        recipes.json and want ChromaDB to reflect the changes.

    Returns:
        A user-readable status string.
    """
    try:
        count = load_recipes_to_chroma(chroma_path=chroma_path, force_rebuild=True)
        return f"✅ ChromaDB rebuilt successfully. {count} recipe documents indexed."
    except FileNotFoundError as e:
        return f"❌ Could not rebuild: {e}"
    except Exception as e:
        return f"❌ Unexpected error during rebuild: {e}"
