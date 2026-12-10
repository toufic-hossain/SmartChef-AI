"""
granite.py — IBM Granite 4 Connection and Text Generation
===========================================================
This is the ONLY file in SmartChef AI that imports and calls ibm_watsonx_ai.

What this file does:
    - Reads credentials from config.py (which reads from .env or st.secrets)
    - Builds a reusable IBM Granite 4 client
    - Provides four specialist generation functions for different tasks
    - Handles all IBM API errors with user-readable messages
    - Never raises exceptions to callers — always returns a string

RULE: No other file in SmartChef AI may import ibm_watsonx_ai.
      All AI generation must go through the functions in this file.

Public functions:
    generate_response(prompt) -> str
        Low-level general purpose text generation. Used by rag.py.

    generate_recipes(available_ingredients, context_chunks, missing_ingredients,
                     diet_preference, max_cooking_time, servings, language) -> str
        High-level recipe generation with full user context.

    suggest_substitutions(ingredient, recipe_name, diet_preference) -> str
        Suggests practical substitutions for a missing ingredient.

    generate_cooking_instructions(recipe_name, available_ingredients) -> str
        Generates step-by-step cooking instructions for a named recipe.

    generate_food_waste_tips(unused_ingredients) -> str
        Suggests how to use leftover or unused ingredients.

IBM Granite model: ibm/granite-4-h-small
    - 30 billion parameters
    - Context window: 131,072 tokens
    - Pricing: Paid tier (Class 18 input / Class 5 output)
      This draws from your IBM Cloud trial credits.

Error handling:
    Every function catches these specific error types and returns a
    plain-English message instead of a Python traceback:
        - EnvironmentError     → credentials not configured
        - 401 Unauthorized     → API key is invalid or expired
        - 403 Forbidden        → no access to this model
        - 429 Too Many Requests → rate limit or quota exceeded
        - ConnectionError      → no network or wrong URL
        - Timeout              → IBM server did not respond in time
        - Other exceptions     → generic "something went wrong" message
"""

from config import get_config


# ---------------------------------------------------------------------------
# _GENERATION_PARAMS
# Default parameters sent to IBM Granite 4 for text generation.
# ---------------------------------------------------------------------------
_GENERATION_PARAMS = {
    "max_new_tokens": 1024,   # Maximum tokens to generate in the response
    "temperature":    0.7,    # Creativity: 0 = deterministic, 1 = very creative
    "top_p":          0.9,    # Nucleus sampling: consider top 90% of probability mass
    "repetition_penalty": 1.1, # Slight penalty to avoid repetitive text
}

# Conservative params for factual tasks (substitutions, food safety)
_CONSERVATIVE_PARAMS = {
    "max_new_tokens": 512,
    "temperature":    0.3,    # Lower temperature = more focused, less creative
    "top_p":          0.9,
    "repetition_penalty": 1.1,
}


# ---------------------------------------------------------------------------
# _build_client
# ---------------------------------------------------------------------------

def _build_client():
    """
    Create and return a configured IBM Granite 4 ModelInference client.

    What is ModelInference?
        It is the IBM watsonx.ai Python SDK class that connects to the AI model.
        Think of it as the "phone" you use to call IBM Granite 4.
        You configure it once with your credentials, then call .generate_text()
        to get responses.

    Returns:
        A tuple (ModelInference instance, config dict) if successful.

    Raises:
        EnvironmentError: if credentials are not configured (from get_config()).
        Any IBM SDK error: re-raised to callers for specific handling.
    """
    # Import here (not at module top) so the import error is caught gracefully
    # if ibm-watsonx-ai is not installed yet
    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
    except ImportError:
        raise ImportError(
            "The 'ibm-watsonx-ai' package is not installed.\n"
            "Install it with:  pip install ibm-watsonx-ai"
        )

    # Load credentials from config.py (reads .env or st.secrets)
    cfg = get_config()

    # Create IBM Credentials object
    credentials = Credentials(
        url=cfg["url"],
        api_key=cfg["api_key"],
    )

    # Create the ModelInference client
    model = ModelInference(
        model_id=cfg["model_id"],
        credentials=credentials,
        project_id=cfg["project_id"],
        params=_GENERATION_PARAMS,
    )

    return model, cfg


# ---------------------------------------------------------------------------
# _handle_ibm_error
# ---------------------------------------------------------------------------

def _handle_ibm_error(error: Exception, function_name: str) -> str:
    """
    Convert an IBM API exception into a user-readable error message.

    What errors can happen?
        1. EnvironmentError   → .env file is not configured
        2. 401 Unauthorized   → Your WATSONX_API_KEY is wrong or expired
        3. 403 Forbidden      → Your account cannot access this model
        4. 429 Too Many Reqs  → You have hit the rate limit or used all credits
        5. ConnectionError    → No internet, or wrong WATSONX_URL
        6. TimeoutError       → IBM server did not respond in time
        7. Everything else    → Unexpected problem

    Args:
        error:         The caught exception.
        function_name: Name of the function where the error occurred.

    Returns:
        A user-readable string explaining what went wrong and how to fix it.
    """
    error_str    = str(error).lower()
    error_type   = type(error).__name__.lower()   # e.g. "connecterror", "timeouterror"
    full_str     = error_str + " " + error_type   # search both message and class name

    # ── 1. Credentials not configured ────────────────────────────────────────
    if isinstance(error, EnvironmentError):
        return (
            "⚙️  SmartChef AI is not configured yet.\n\n"
            f"{error}"
        )

    # ── 2. Missing package ───────────────────────────────────────────────────
    if isinstance(error, ImportError):
        return (
            "📦  Missing package: ibm-watsonx-ai\n\n"
            "Install it with:\n"
            "  pip install ibm-watsonx-ai\n\n"
            "Then restart the application."
        )

    # ── 3. Network / DNS failure (ConnectError, getaddrinfo, socket) ─────────
    # httpx raises ConnectError — the word "connect" is in the class name,
    # and "getaddrinfo" / "errno 11001" appear in the message.
    if (
        "connecterror" in full_str
        or "getaddrinfo" in full_str
        or "errno 11001" in full_str
        or "nodename nor servname" in full_str
        or "name or service not known" in full_str
        or "connection" in full_str
        or "network" in full_str
        or "unreachable" in full_str
        or "socket" in full_str
    ):
        return (
            "🌐  Network / DNS Error\n\n"
            "SmartChef AI could not reach IBM watsonx.ai.\n\n"
            "Most likely cause:\n"
            "  Your computer cannot resolve 'us-south.ml.cloud.ibm.com'.\n"
            "  This usually means you are offline or on a restricted network.\n\n"
            "How to fix:\n"
            "  1. Check your internet connection (open any website in a browser)\n"
            "  2. If using a VPN or corporate proxy — disable it temporarily\n"
            "  3. Confirm WATSONX_URL in your .env is:\n"
            "       https://us-south.ml.cloud.ibm.com\n"
            "  4. Try again after reconnecting\n\n"
            "IBM Cloud status: https://cloud.ibm.com/status"
        )

    # ── 4. Timeout ───────────────────────────────────────────────────────────
    if "timeout" in full_str or "timed out" in full_str:
        return (
            "⏰  IBM Request Timed Out\n\n"
            "The IBM Granite server did not respond in time.\n"
            "This is usually temporary — please try again in a few seconds."
        )

    # ── 5. HTTP 401 — bad API key ────────────────────────────────────────────
    if "401" in error_str or "unauthorized" in error_str or "authentication" in error_str:
        return (
            "🔑  IBM Authentication Error (HTTP 401)\n\n"
            "Your WATSONX_API_KEY is invalid or has expired.\n\n"
            "How to fix:\n"
            "  1. Go to: https://cloud.ibm.com\n"
            "  2. Navigate to: Manage → Access (IAM) → API Keys\n"
            "  3. Create a new API key\n"
            "  4. Update WATSONX_API_KEY in your .env file\n"
            "  5. Restart the application"
        )

    # ── 6. HTTP 403 — specific IBM error codes ───────────────────────────────
    if "403" in error_str or "forbidden" in error_str:

        # WML not associated with project
        if "no_associated_service_instance_error" in error_str:
            return (
                "🔗  IBM Service Not Linked (HTTP 403)\n\n"
                "Your watsonx.ai project is not associated with a\n"
                "Watson Machine Learning (WML) service instance.\n\n"
                "How to fix (5 minutes):\n"
                "  1. Open: https://dataplatform.cloud.ibm.com\n"
                "  2. Click your project → Manage tab\n"
                "  3. Click 'Services & integrations' in the left menu\n"
                "  4. Click 'Associate service' → select Watson Machine Learning\n"
                "  5. Click Associate\n"
                "  6. Try generating recipes again"
            )

        # WML instance is inactive/paused
        if "invalid_instance_status_error" in error_str or "inactive" in error_str:
            return (
                "😴  IBM WML Instance is Inactive (HTTP 403)\n\n"
                "Your Watson Machine Learning instance has been paused by IBM.\n"
                "This happens automatically on Lite (free) accounts after idle time.\n\n"
                "How to fix (2 minutes):\n"
                "  1. Open: https://cloud.ibm.com/resources\n"
                "  2. Find 'Watson Machine Learning' in the list\n"
                "  3. Click it → look for an 'Activate' or 'Resume' button\n"
                "  4. Wait 30 seconds for it to become Active\n"
                "  5. Try generating recipes again"
            )

        # Generic 403
        return (
            "🚫  IBM Access Denied (HTTP 403)\n\n"
            "Your account does not have permission to use this model.\n\n"
            "Possible causes:\n"
            "  • Your WATSONX_PROJECT_ID is incorrect\n"
            "  • Watson Machine Learning is not associated with your project\n"
            "  • The model 'ibm/granite-4-h-small' requires paid IBM credits\n\n"
            "Check your project at: https://dataplatform.cloud.ibm.com\n"
            "Check IBM billing at:  https://cloud.ibm.com/billing"
        )

    # ── 7. HTTP 429 — rate limit or credits exhausted ────────────────────────
    if "429" in error_str or "rate limit" in error_str or "quota" in error_str or "billing" in error_str:
        return (
            "⏱️  IBM Rate Limit or Credit Exhaustion (HTTP 429)\n\n"
            "You have either:\n"
            "  • Hit the per-minute request rate limit — wait 60 seconds and retry\n"
            "  • Exhausted your IBM Cloud trial credits\n\n"
            "Note: ibm/granite-4-h-small is a PAID-TIER model.\n"
            "Check your credit balance at: https://cloud.ibm.com/billing"
        )

    # ── 8. Fallback for any other unexpected error ───────────────────────────
    return (
        f"❌  An unexpected error occurred in {function_name}.\n\n"
        f"Error type: {type(error).__name__}\n"
        f"Details:    {error}\n\n"
        "If this problem persists, check:\n"
        "  • Your .env file has all four WATSONX_ variables set\n"
        "  • Your IBM Cloud account is active at: https://cloud.ibm.com\n"
        "  • Watson Machine Learning is associated with your project"
    )


# ---------------------------------------------------------------------------
# generate_response  (LOW-LEVEL — used by rag.py)
# ---------------------------------------------------------------------------

def generate_response(prompt: str) -> str:
    """
    Send a prompt to IBM Granite 4 and return the generated text.

    This is the low-level function used by rag.py. For high-level recipe
    generation with structured context, use generate_recipes() instead.

    Args:
        prompt: A complete prompt string (usually built by rag.build_prompt()).

    Returns:
        The AI-generated text as a string.
        Returns a user-readable error string if anything goes wrong.
        NEVER raises an exception.

    Example:
        answer = generate_response("How do I make Aloo Posto?")
        # answer = "Aloo Posto is a Bengali dish made with potatoes and..."
    """
    if not prompt or not prompt.strip():
        return "No prompt provided. Please ask a recipe question."

    try:
        model, cfg = _build_client()
        response = model.generate_text(prompt=prompt)

        # generate_text() returns a string directly
        # Strip leading/trailing whitespace
        result = response.strip() if isinstance(response, str) else str(response).strip()

        if not result:
            return (
                "IBM Granite 4 returned an empty response. "
                "Please try rephrasing your question."
            )
        return result

    except Exception as e:
        return _handle_ibm_error(e, "generate_response")


# ---------------------------------------------------------------------------
# generate_recipes  (HIGH-LEVEL — called by app.py)
# ---------------------------------------------------------------------------

def generate_recipes(
    available_ingredients: list,
    context_chunks: list,
    missing_ingredients: list | None = None,
    diet_preference: str | None = None,
    max_cooking_time: int | None = None,
    servings: int | None = None,
    language: str = "english",
) -> str:
    """
    Generate recipe suggestions based on available ingredients and RAG context.

    This is the main high-level generation function for the SmartChef AI
    recipe suggestion workflow.

    Args:
        available_ingredients: List of ingredients the user has.
                               e.g. ["rice", "potato", "onion", "peas"]
        context_chunks:        Retrieved recipe results from rag.retrieve_context().
                               Each item is a dict with "text" and "metadata" keys.
        missing_ingredients:   Optional list of ingredients needed but not available.
        diet_preference:       Optional dietary restriction (e.g. "vegan").
        max_cooking_time:      Optional maximum cooking time in minutes.
        servings:              Optional number of people to serve.
        language:              Response language: "english" or "bengali".

    Returns:
        A structured recipe suggestion string from IBM Granite 4.
        Returns a user-readable error string on failure.
    """
    # Build the context section from retrieved recipes
    if context_chunks:
        context_lines = []
        for i, chunk in enumerate(context_chunks, start=1):
            meta = chunk.get("metadata", {})
            name = meta.get("name", f"Recipe {i}")
            context_lines.append(f"\n[Retrieved Recipe {i}: {name}]")
            context_lines.append(chunk.get("text", ""))
        context_text = "\n".join(context_lines)
    else:
        context_text = "No specific recipes were found in the database for these ingredients."

    # Build structured prompt
    if language.lower() == "bengali":
        prompt = f"""আপনি SmartChef AI, একটি সহায়ক রান্নার সহকারী।

উপলব্ধ রেসিপি তথ্য:
{context_text}

ব্যবহারকারীর কাছে উপলব্ধ উপাদান: {', '.join(available_ingredients) if available_ingredients else 'নির্দিষ্ট করা হয়নি'}
{f"অনুপস্থিত উপাদান: {', '.join(missing_ingredients)}" if missing_ingredients else ""}
{f"খাদ্যাভ্যাস: {diet_preference}" if diet_preference else ""}
{f"সর্বোচ্চ রান্নার সময়: {max_cooking_time} মিনিট" if max_cooking_time else ""}
{f"পরিবেশন সংখ্যা: {servings}" if servings else ""}

উপরের রেসিপি তথ্য ব্যবহার করে বাংলায় রেসিপি পরামর্শ দিন। উপাদানের প্রাপ্যতা অনুযায়ী র‌্যাংক করুন।
পুষ্টিগত বা চিকিৎসা দাবি করবেন না।

উত্তর:"""
    else:
        prompt_parts = [
            "You are SmartChef AI, a helpful cooking assistant.",
            "",
            "RETRIEVED RECIPE KNOWLEDGE BASE:",
            context_text,
            "",
            "USER CONTEXT:",
            f"Available ingredients: {', '.join(available_ingredients) if available_ingredients else 'not specified'}",
        ]

        if missing_ingredients:
            prompt_parts.append(f"Missing ingredients: {', '.join(missing_ingredients)}")
        if diet_preference:
            prompt_parts.append(f"Dietary preference: {diet_preference}")
        if max_cooking_time:
            prompt_parts.append(f"Maximum cooking time: {max_cooking_time} minutes")
        if servings:
            prompt_parts.append(f"Number of servings needed: {servings}")

        prompt_parts += [
            "",
            "TASK:",
            "Using ONLY the recipe knowledge above, suggest recipes that best match the available ingredients.",
            "For each recipe:",
            "  1. Name the recipe and state which retrieved recipe it is based on",
            "  2. List which available ingredients match",
            "  3. List which ingredients are still needed (do NOT claim missing items are available)",
            "  4. Provide step-by-step cooking instructions",
            "  5. Include food safety reminders",
            "  6. Suggest practical substitutions for missing items where possible",
            "",
            "If the retrieved recipes do not match the available ingredients well,",
            "explain this clearly instead of inventing a recipe.",
            "Do not make nutritional or medical claims.",
            "",
            "RECIPE SUGGESTIONS:",
        ]

        prompt = "\n".join(prompt_parts)

    return generate_response(prompt)


# ---------------------------------------------------------------------------
# suggest_substitutions
# ---------------------------------------------------------------------------

def suggest_substitutions(
    ingredient: str,
    recipe_name: str,
    diet_preference: str | None = None,
) -> str:
    """
    Suggest practical substitutions for a missing ingredient.

    Args:
        ingredient:      The ingredient that is not available.
                         e.g. "heavy cream"
        recipe_name:     The recipe that needs this ingredient.
                         e.g. "Butter Chicken"
        diet_preference: Optional dietary restriction.
                         e.g. "vegan"

    Returns:
        A string with practical substitution suggestions.
        Returns a user-readable error string on failure.
    """
    if not ingredient or not recipe_name:
        return "Please provide both an ingredient name and a recipe name."

    diet_note = f" for someone following a {diet_preference} diet" if diet_preference else ""

    prompt = f"""You are SmartChef AI, a knowledgeable cooking assistant.

A user is making {recipe_name} but does not have {ingredient}.

Suggest 2 to 3 practical substitutes for {ingredient} in this recipe{diet_note}.

For each substitute:
  - Name the substitute
  - Explain how to use it in this recipe
  - Note any difference in taste or texture
  - Note if it changes the dietary classification of the dish

Be practical and realistic. Do not suggest rare or hard-to-find ingredients.
Do not make health or nutritional claims.

Substitution suggestions:"""

    return generate_response(prompt)


# ---------------------------------------------------------------------------
# generate_cooking_instructions
# ---------------------------------------------------------------------------

def generate_cooking_instructions(
    recipe_name: str,
    available_ingredients: list | None = None,
) -> str:
    """
    Generate clear, numbered step-by-step cooking instructions for a recipe.

    Args:
        recipe_name:           The name of the recipe to explain.
        available_ingredients: Optional list of ingredients the user has,
                               so the instructions can be tailored accordingly.

    Returns:
        A string with numbered cooking instructions.
        Returns a user-readable error string on failure.
    """
    if not recipe_name:
        return "Please provide a recipe name."

    ingredient_note = ""
    if available_ingredients:
        ingredient_note = (
            f"\nThe user has these ingredients available: "
            f"{', '.join(available_ingredients)}\n"
            "Tailor the instructions to use these ingredients where possible."
        )

    prompt = f"""You are SmartChef AI, a patient and clear cooking teacher.

Provide complete step-by-step cooking instructions for {recipe_name}.
{ingredient_note}

Your instructions must:
  1. Be numbered clearly (Step 1, Step 2, etc.)
  2. Include preparation time and cooking time for each step
  3. Specify temperatures in both Celsius and Fahrenheit
  4. Explain WHY each step is important (not just what to do)
  5. Include tips for common mistakes to avoid
  6. End with food safety notes (storage, temperature, etc.)

Write in simple language suitable for a beginner cook.
Do not make health or nutritional claims.

Step-by-step instructions for {recipe_name}:"""

    return generate_response(prompt)


# ---------------------------------------------------------------------------
# generate_food_waste_tips
# ---------------------------------------------------------------------------

def generate_food_waste_tips(unused_ingredients: list) -> str:
    """
    Suggest creative and practical ways to use leftover or unused ingredients.

    This helps users reduce food waste by finding uses for ingredients that
    were not needed by any of the matching recipes.

    Args:
        unused_ingredients: List of ingredients the user has that were not
                            needed by any matched recipe.
                            e.g. ["leftover rice", "half an onion", "tomatoes"]

    Returns:
        A string with practical food waste reduction tips.
        Returns a user-readable error string on failure.
    """
    if not unused_ingredients:
        return "No unused ingredients to suggest tips for."

    ingredient_list = ", ".join(unused_ingredients)

    prompt = f"""You are SmartChef AI, a cooking assistant focused on reducing food waste.

The user has these ingredients left over that were not used in their chosen recipe:
{ingredient_list}

Suggest 2 to 3 practical ways to use these ingredients before they go to waste.

For each suggestion:
  - Describe a simple dish or use
  - Mention how to store the ingredient properly if not using immediately
  - Mention how long the ingredient will last in the refrigerator

Keep suggestions simple and practical for a home cook.
Do not make health or nutritional claims.
Do not suggest discarding food unless it is a food safety issue.

Food waste reduction tips:"""

    return generate_response(prompt)
