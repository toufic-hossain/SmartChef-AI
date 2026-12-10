"""
app.py — SmartChef AI Web Interface
=====================================
Entry point for the SmartChef AI Streamlit application.

Launch with:
    streamlit run app.py

Pages:
    1. Home            — Welcome, quick demo, project overview
    2. Recipe Generator — Ingredient input form with all filters
    3. Recipe Results  — Matched recipe cards, AI response, cooking mode
    4. Waste Reduction — Ingredient utilisation dashboard
    5. About Project   — IBM AICTE-2026 project information

Architecture rules:
    - This file ONLY handles UI rendering and user interaction.
    - All AI logic is in granite.py (never imported directly here).
    - All database logic is in rag.py.
    - All matching logic is in recipe_matcher.py.
    - Credentials are handled by config.py — never touched here.
"""

import streamlit as st
from pathlib import Path

# ─── Page config — MUST be the very first Streamlit call ───────────────────
st.set_page_config(
    page_title="SmartChef AI",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "SmartChef AI — IBM AICTE-2026 Internship Project | Problem Statement No. 16",
    },
)

# ─── Import backend modules ─────────────────────────────────────────────────
# These imports are deferred so that if packages are not yet installed,
# we show a user-friendly error rather than a raw ImportError.
try:
    from recipe_matcher import list_all_recipes, match_ingredients, format_match_result
    from rag import ask_recipe_question, retrieve_context, get_collection_info, load_recipes_to_chroma
    import granite as _granite  # Only used through helper functions below
    _PACKAGES_AVAILABLE = True
except ImportError as _import_err:
    _PACKAGES_AVAILABLE = False
    _IMPORT_ERROR_MSG = str(_import_err)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 — CUSTOM CSS  (dark forest green + warm cream theme)
# ═══════════════════════════════════════════════════════════════════════════

def _inject_css():
    st.markdown("""
<style>
/* ── Global ───────────────────────────────────────────────────────────── */
:root {
    --green-dark:   #1B2D1B;
    --green-mid:    #2E5D2E;
    --green-accent: #4A7C59;
    --green-light:  #7BAE7F;
    --cream:        #FDFAF3;
    --cream-dark:   #F5F0E6;
    --text-dark:    #1C2B1C;
    --text-muted:   #5A6E5A;
    --white:        #FFFFFF;
    --warning:      #E07B39;
    --error:        #C0392B;
    --success:      #2E7D32;
    --shadow:       0 2px 8px rgba(27,45,27,0.12);
}

html, body, [class*="css"] {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background-color: var(--cream);
    color: var(--text-dark);
}

/* ── Sidebar ──────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--green-dark) 0%, var(--green-mid) 100%);
    border-right: 2px solid var(--green-accent);
}
[data-testid="stSidebar"] * { color: var(--cream) !important; }
[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,0.08) !important;
    color: var(--cream) !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    border-radius: 6px !important;
    width: 100%;
    text-align: left;
    margin: 2px 0;
    padding: 6px 12px;
    font-size: 0.85rem;
    transition: background 0.2s;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.18) !important;
}

/* ── Top header banner ────────────────────────────────────────────────── */
.sc-header {
    background: linear-gradient(135deg, var(--green-dark) 0%, var(--green-mid) 100%);
    color: var(--cream);
    padding: 20px 28px 16px;
    border-radius: 10px;
    margin-bottom: 24px;
    box-shadow: var(--shadow);
}
.sc-header h1 { margin: 0; font-size: 2.0rem; letter-spacing: -0.5px; }
.sc-header p  { margin: 4px 0 0; font-size: 0.95rem; opacity: 0.85; }

/* ── Recipe cards ─────────────────────────────────────────────────────── */
.recipe-card {
    background: var(--white);
    border-left: 4px solid var(--green-accent);
    border-radius: 8px;
    padding: 20px 24px;
    margin: 12px 0;
    box-shadow: var(--shadow);
}
.recipe-card h3 { margin: 0 0 4px; color: var(--green-dark); font-size: 1.15rem; }
.recipe-card .meta { color: var(--text-muted); font-size: 0.82rem; margin-bottom: 10px; }

/* ── Coverage bar ─────────────────────────────────────────────────────── */
.coverage-bar-wrap {
    background: var(--cream-dark);
    border-radius: 999px;
    height: 10px;
    width: 100%;
    margin: 6px 0 10px;
    overflow: hidden;
}
.coverage-bar-fill {
    height: 10px;
    border-radius: 999px;
    transition: width 0.4s ease;
}

/* ── Ingredient tags ──────────────────────────────────────────────────── */
.tag-available {
    display: inline-block;
    background: #E8F5E9;
    color: #2E7D32;
    border: 1px solid #A5D6A7;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    margin: 2px 3px 2px 0;
}
.tag-missing {
    display: inline-block;
    background: #FFF3E0;
    color: #E65100;
    border: 1px solid #FFCC80;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    margin: 2px 3px 2px 0;
}
.tag-unused {
    display: inline-block;
    background: #EDE7F6;
    color: #4527A0;
    border: 1px solid #B39DDB;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    margin: 2px 3px 2px 0;
}

/* ── Info/stat boxes ──────────────────────────────────────────────────── */
.stat-box {
    background: var(--cream-dark);
    border: 1px solid #D6CBBA;
    border-radius: 8px;
    padding: 14px 18px;
    text-align: center;
}
.stat-box .stat-num { font-size: 1.8rem; font-weight: 700; color: var(--green-accent); }
.stat-box .stat-label { font-size: 0.78rem; color: var(--text-muted); margin-top: 2px; }

/* ── Cooking mode step card ───────────────────────────────────────────── */
.step-card {
    background: var(--white);
    border: 2px solid var(--green-accent);
    border-radius: 10px;
    padding: 28px 32px;
    text-align: center;
    min-height: 160px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    box-shadow: var(--shadow);
}
.step-card .step-num {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--green-accent);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 10px;
}
.step-card .step-text { font-size: 1.08rem; line-height: 1.65; color: var(--text-dark); }

/* ── Section headings ─────────────────────────────────────────────────── */
.section-title {
    font-size: 1.0rem;
    font-weight: 600;
    color: var(--green-dark);
    border-bottom: 2px solid var(--green-accent);
    padding-bottom: 4px;
    margin: 18px 0 12px;
}

/* ── AI response box ──────────────────────────────────────────────────── */
.ai-response-box {
    background: linear-gradient(135deg, #F1F8F1 0%, #E8F4E8 100%);
    border: 1px solid #A5C8A5;
    border-left: 4px solid var(--green-accent);
    border-radius: 8px;
    padding: 20px 24px;
    margin: 16px 0;
    white-space: pre-wrap;
    line-height: 1.7;
    font-size: 0.93rem;
}

/* ── Waste reduction dashboard ────────────────────────────────────────── */
.waste-panel {
    background: var(--white);
    border-radius: 10px;
    padding: 20px 24px;
    border: 1px solid #D6E8D6;
    box-shadow: var(--shadow);
    margin: 12px 0;
}

/* ── Buttons ──────────────────────────────────────────────────────────── */
.stButton > button {
    border-radius: 7px !important;
    font-weight: 500 !important;
    transition: all 0.2s !important;
}

/* ── Error / warning callouts ─────────────────────────────────────────── */
.env-error {
    background: #FFF8F0;
    border: 1px solid #FFCC80;
    border-left: 4px solid var(--warning);
    border-radius: 8px;
    padding: 16px 20px;
    font-size: 0.88rem;
    color: var(--text-dark);
    white-space: pre-wrap;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 — SESSION STATE INITIALISATION
# ═══════════════════════════════════════════════════════════════════════════

def _init_state():
    """Initialise all session state keys on the very first run."""
    defaults = {
        "page":           "home",
        "results":        [],         # list of match dicts from recipe_matcher
        "ai_response":    "",         # string from granite / rag
        "last_inputs":    {},         # form values used for last search
        "cooking_mode":   {           # cooking step tracker
            "active":     False,
            "recipe_idx": 0,
            "step_idx":   0,
        },
        "language":       "english",
        "waste_mode":     False,
        "db_info":        None,       # cached get_collection_info() result
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 — CACHED RESOURCE LOADERS
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="📚 Loading recipe database…")
def _load_recipes():
    """
    Load all recipes from recipes.json once per session.

    @st.cache_resource means this function only runs once — on the first
    interaction — and the result is kept in memory for the entire session.
    This avoids reading the JSON file on every Streamlit re-run.
    """
    return list_all_recipes()


@st.cache_resource(show_spinner="🔧 Initialising ChromaDB…")
def _ensure_chroma():
    """
    Ensure the ChromaDB collection is populated and return its info.
    Called once at startup.
    """
    try:
        load_recipes_to_chroma()
        return get_collection_info()
    except Exception as exc:
        return {"count": 0, "ready": False, "error": str(exc)}


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 — HELPER: COVERAGE COLOUR
# ═══════════════════════════════════════════════════════════════════════════

def _coverage_color(pct: float) -> str:
    if pct >= 75:
        return "#2E7D32"   # dark green
    if pct >= 50:
        return "#7BAE7F"   # medium green
    if pct >= 25:
        return "#E07B39"   # amber
    return "#C0392B"       # red


def _coverage_label(pct: float) -> str:
    if pct >= 75:
        return "✅ Great match"
    if pct >= 50:
        return "👍 Good match"
    if pct >= 25:
        return "⚠️ Partial match"
    return "❌ Low match"


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 — SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

def _render_sidebar(db_info: dict):
    with st.sidebar:
        st.markdown("## 🍃 SmartChef AI")
        st.markdown(
            "<small style='opacity:0.75'>IBM AICTE-2026 · Problem Statement No. 16</small>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        # Navigation
        st.markdown("**Navigate**")
        nav_pages = {
            "🏠 Home":              "home",
            "🔍 Recipe Generator":  "generator",
            "📋 Recipe Results":    "results",
            "♻️ Waste Reduction":   "waste",
            "ℹ️ About Project":     "about",
        }
        for label, page_key in nav_pages.items():
            is_active = st.session_state["page"] == page_key
            btn_label = f"**{label}**" if is_active else label
            if st.button(btn_label, key=f"nav_{page_key}", use_container_width=True):
                st.session_state["page"] = page_key
                st.rerun()

        st.markdown("---")

        # Quick demo inputs
        st.markdown("**💡 Try these ingredients:**")
        demos = [
            ("🍗 Chicken & lemon",      ["chicken", "lemon", "onion", "garlic", "tomato"]),
            ("🌱 Vegan pantry",          ["rice", "lentils", "tomato", "onion", "ginger", "turmeric"]),
            ("🥚 Egg breakfast",         ["eggs", "onion", "tomato", "green chili", "salt"]),
            ("🍚 Bengali classics",      ["rice", "potato", "mustard oil", "panch phoron", "hilsa fish"]),
        ]
        for demo_label, demo_ings in demos:
            if st.button(demo_label, key=f"demo_{demo_label}"):
                st.session_state["_demo_ingredients"] = ", ".join(demo_ings)
                st.session_state["page"] = "generator"
                st.rerun()

        st.markdown("---")

        # DB status
        st.markdown("**🗄️ Database Status**")
        if db_info and db_info.get("ready"):
            st.markdown(
                f"<small>✅ {db_info['count']} recipes indexed</small>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<small>⏳ Database not ready</small>",
                unsafe_allow_html=True,
            )

        # Tech stack (bottom)
        st.markdown("---")
        st.markdown(
            "<small>"
            "🐍 Python 3.11 · 🤖 IBM Granite 4<br>"
            "🗃️ ChromaDB · 🔤 Sentence Transformers<br>"
            "🌐 Streamlit"
            "</small>",
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6 — PAGE: HOME
# ═══════════════════════════════════════════════════════════════════════════

def _page_home():
    st.markdown("""
<div class="sc-header">
  <h1>🍃 SmartChef AI</h1>
  <p>Cook Smart. Waste Less. Eat Better. &nbsp;·&nbsp; Powered by IBM Granite 4 &amp; ChromaDB RAG</p>
</div>
""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
<div class="stat-box">
  <div class="stat-num">41</div>
  <div class="stat-label">Curated Recipes</div>
</div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
<div class="stat-box">
  <div class="stat-num">8</div>
  <div class="stat-label">Cuisine Categories</div>
</div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
<div class="stat-box">
  <div class="stat-num">4</div>
  <div class="stat-label">Diet Types Supported</div>
</div>""", unsafe_allow_html=True)

    st.markdown("---")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("### What SmartChef AI does")
        st.markdown("""
SmartChef AI is an **AI-powered recipe preparation assistant** that:

- 🔍 **Finds recipes** based on the ingredients you already have
- 📊 **Ranks matches** by ingredient coverage — no guessing
- 🤖 **Generates natural-language explanations** using IBM Granite 4 (via RAG)
- ♻️ **Reduces food waste** by showing what gets used and what does not
- 🌐 **Supports Bengali** — responses in English or Bengali
- 👨‍🍳 **Cooking Mode** — step-by-step guided cooking with progress tracking

Built for the **IBM AICTE-2026 Internship Programme**, Problem Statement No. 16:
*Recipe Preparation Agent.*
""")
        if st.button("🚀 Start Generating Recipes →", type="primary", use_container_width=True):
            st.session_state["page"] = "generator"
            st.rerun()

    with c2:
        st.markdown("### How it works")
        st.markdown("""
```
1. You enter your ingredients
         ↓
2. recipe_matcher.py ranks recipes
   by ingredient coverage (%)
         ↓
3. rag.py retrieves the top-N recipes
   from ChromaDB using vector search
         ↓
4. granite.py sends a structured
   prompt to IBM Granite 4
         ↓
5. You get a detailed, grounded
   recipe suggestion
```
""")

    st.markdown("---")
    st.markdown("### 🌟 Supported Recipe Categories")
    cats = ["🍛 Bengali", "☀️ Indian Breakfast", "🥘 Indian Lunch",
            "🌙 Indian Dinner", "🍗 Non-Vegetarian", "🥚 Egg-based",
            "🌿 Vegetarian", "🌱 Vegan"]
    cols = st.columns(4)
    for i, cat in enumerate(cats):
        with cols[i % 4]:
            st.markdown(
                f"<div style='background:#F0F7F0;border:1px solid #A5C8A5;"
                f"border-radius:6px;padding:8px 12px;margin:4px 0;"
                f"font-size:0.85rem'>{cat}</div>",
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7 — PAGE: RECIPE GENERATOR
# ═══════════════════════════════════════════════════════════════════════════

def _page_generator(all_recipes: list):
    st.markdown("""
<div class="sc-header">
  <h1>🔍 Recipe Generator</h1>
  <p>Enter your available ingredients and preferences — SmartChef AI will find and explain the best recipes.</p>
</div>
""", unsafe_allow_html=True)

    # Pre-fill from sidebar demo button if present
    demo_fill = st.session_state.pop("_demo_ingredients", "")

    with st.form("recipe_form", clear_on_submit=False):
        st.markdown('<div class="section-title">🥕 Ingredients You Have</div>', unsafe_allow_html=True)

        ing_default = demo_fill or st.session_state["last_inputs"].get("ingredients", "")
        ingredients_raw = st.text_area(
            "List ingredients separated by commas:",
            value=ing_default,
            height=90,
            placeholder="e.g. chicken, lemon, onion, garlic, olive oil, tomato",
            help="Enter each ingredient separated by a comma. No need to be exact — partial matches work.",
        )

        st.markdown('<div class="section-title">⚙️ Preferences & Filters</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            diet_options = {
                "Any":              None,
                "Vegetarian 🌿":   "vegetarian",
                "Vegan 🌱":        "vegan",
                "Non-Vegetarian 🍗": "non-vegetarian",
                "Eggetarian 🥚":   "eggetarian",
            }
            diet_label = st.selectbox(
                "Dietary Preference",
                options=list(diet_options.keys()),
                index=0,
                help="Only recipes matching this diet type will be shown.",
            )

        with col2:
            max_time_options = {
                "Any":              None,
                "≤ 15 minutes":     15,
                "≤ 30 minutes":     30,
                "≤ 45 minutes":     45,
                "≤ 60 minutes":     60,
                "≤ 90 minutes":     90,
            }
            time_label = st.selectbox(
                "Maximum Cooking Time",
                options=list(max_time_options.keys()),
                index=0,
                help="Recipes taking longer than this will be excluded.",
            )

        with col3:
            servings = st.slider(
                "Number of Servings",
                min_value=1, max_value=10, value=4,
                help="Used to tailor the AI-generated explanation.",
            )

        col4, col5 = st.columns(2)
        with col4:
            language = st.radio(
                "Response Language",
                options=["English 🇬🇧", "Bengali 🇧🇩"],
                horizontal=True,
                help="IBM Granite 4 will generate the recipe explanation in this language.",
            )

        with col5:
            waste_mode = st.checkbox(
                "♻️ Enable Waste Reduction Mode",
                value=st.session_state.get("waste_mode", False),
                help=(
                    "Prioritises recipes that use the most of your available ingredients, "
                    "and shows what will be unused."
                ),
            )

        st.markdown("---")
        submitted = st.form_submit_button("🍳 Generate Recipes", type="primary", use_container_width=True)

    if submitted:
        # ── Validate input ─────────────────────────────────────────────
        raw_items = [x.strip() for x in ingredients_raw.split(",") if x.strip()]
        if not raw_items:
            st.error("⚠️ Please enter at least one ingredient before generating recipes.")
            return

        # Resolve selections
        diet_filter = diet_options.get(diet_label)
        max_minutes = max_time_options.get(time_label)
        lang_key = "bengali" if "Bengali" in language else "english"

        # Store inputs in session state so Results page can display them
        st.session_state["last_inputs"] = {
            "ingredients":  raw_items,
            "diet_filter":  diet_filter,
            "diet_label":   diet_label,
            "max_minutes":  max_minutes,
            "time_label":   time_label,
            "servings":     servings,
            "language":     lang_key,
            "waste_mode":   waste_mode,
        }
        st.session_state["language"]   = lang_key
        st.session_state["waste_mode"] = waste_mode

        # ── Step 1: Ingredient matching (instant, no API cost) ──────────
        with st.spinner("🔍 Matching ingredients against 41 recipes…"):
            match_results = match_ingredients(
                user_ingredients=raw_items,
                recipes=all_recipes,
                diet_filter=diet_filter,
                max_minutes=max_minutes,
            )

        if not match_results:
            st.warning(
                "No recipes matched your filters. "
                "Try removing the dietary preference or cooking time filter."
            )
            return

        st.session_state["results"] = match_results

        # ── Step 2: RAG retrieval + IBM Granite 4 generation ─────────────
        query = f"Recipe suggestions using: {', '.join(raw_items)}"
        if diet_filter:
            query += f". Diet: {diet_filter}."
        if max_minutes:
            query += f" Cooking time under {max_minutes} minutes."

        user_context = {
            "available_ingredients": raw_items,
            "diet_preference":       diet_filter or "",
            "max_cooking_minutes":   max_minutes,
            "servings":              servings,
            "language":              lang_key,
        }

        with st.spinner("🤖 IBM Granite 4 is thinking… (this may take 5–15 seconds)"):
            # ask_recipe_question() NEVER raises — it always returns a string.
            # granite._handle_ibm_error() converts all exceptions to readable strings.
            # We only catch EnvironmentError here (credentials truly not set),
            # which raises before the IBM SDK is even called.
            try:
                ai_text = ask_recipe_question(
                    user_query=query,
                    user_context=user_context,
                )
            except EnvironmentError as env_err:
                ai_text = f"ENV_ERROR:{env_err}"
            except Exception as exc:
                # Unexpected top-level error (should never happen)
                ai_text = f"UNEXPECTED:{exc}"
            st.session_state["ai_response"] = ai_text

        # ── Navigate to results ──────────────────────────────────────────
        st.session_state["page"] = "results"
        st.session_state["cooking_mode"] = {"active": False, "recipe_idx": 0, "step_idx": 0}
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 8 — RECIPE CARD RENDERER
# ═══════════════════════════════════════════════════════════════════════════

def _render_recipe_card(result: dict, card_index: int):
    """Render a single recipe match as a styled card with full detail."""
    recipe   = result["recipe"]
    matched  = result["matched"]
    missing  = result["missing"]
    unused   = result["unused_user_ingredients"]
    cov_pct  = result["coverage_pct"]
    matched_n = result["matched_count"]
    total_n   = result["total_count"]

    color = _coverage_color(cov_pct)
    label = _coverage_label(cov_pct)

    with st.container():
        # Card header
        st.markdown(
            f"""<div class="recipe-card">
  <h3>#{card_index + 1} &nbsp;{recipe.get('name','')}</h3>
  <div class="meta">
    🏷️ {recipe.get('category','')} &nbsp;·&nbsp;
    🥗 {recipe.get('diet_type','').title()} &nbsp;·&nbsp;
    ⏱️ {recipe.get('cooking_time','')} &nbsp;·&nbsp;
    📊 {recipe.get('difficulty','').title()} &nbsp;·&nbsp;
    👤 Serves {recipe.get('servings','')}
  </div>
  <div style="font-size:0.88rem; color:#444; margin-bottom:10px;">
    {recipe.get('description','')}
  </div>
  <div style="font-size:0.82rem;font-weight:600;margin-bottom:4px;">
    Ingredient coverage: <span style="color:{color}">{matched_n}/{total_n} ({cov_pct}%) — {label}</span>
  </div>
  <div class="coverage-bar-wrap">
    <div class="coverage-bar-fill" style="width:{cov_pct}%;background:{color}"></div>
  </div>
</div>""",
            unsafe_allow_html=True,
        )

    # Expandable detail
    with st.expander(f"📖 Details — {recipe.get('name','')}", expanded=(card_index == 0)):
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown('<div class="section-title">✅ You Have</div>', unsafe_allow_html=True)
            if matched:
                for item in matched:
                    st.markdown(f'<span class="tag-available">{item}</span>', unsafe_allow_html=True)
            else:
                st.caption("None of your ingredients match this recipe.")

            st.markdown('<div class="section-title">❌ Still Needed</div>', unsafe_allow_html=True)
            if missing:
                for item in missing:
                    st.markdown(f'<span class="tag-missing">{item}</span>', unsafe_allow_html=True)
            else:
                st.markdown("🎉 You have everything needed!", unsafe_allow_html=False)

            if unused:
                st.markdown('<div class="section-title">🗂️ Won\'t Be Used</div>', unsafe_allow_html=True)
                for item in unused:
                    st.markdown(f'<span class="tag-unused">{item}</span>', unsafe_allow_html=True)

        with col_b:
            st.markdown('<div class="section-title">📋 Ingredients</div>', unsafe_allow_html=True)
            for ing in recipe.get("ingredients", []):
                allergen = ing.get("allergen")
                allergen_badge = f" ⚠️ *{allergen}*" if allergen else ""
                st.markdown(f"• **{ing.get('item','')}** — {ing.get('quantity','')}{allergen_badge}")

        # Substitutions
        subs = recipe.get("substitutions", {})
        if subs:
            st.markdown('<div class="section-title">🔄 Substitutions</div>', unsafe_allow_html=True)
            for orig, sub in subs.items():
                st.markdown(f"• **{orig}** → {sub}")

        # Food safety
        fs = recipe.get("food_safety_notes", "")
        if fs:
            st.info(f"⚠️ **Food Safety:** {fs}")

        # Instructions (numbered)
        st.markdown('<div class="section-title">👨‍🍳 Cooking Instructions</div>', unsafe_allow_html=True)
        for i, step in enumerate(recipe.get("instructions", []), start=1):
            st.markdown(f"**Step {i}.** {step}")

        # Cooking Mode button
        if st.button(
            f"🎯 Enter Cooking Mode for {recipe.get('name','')}",
            key=f"cookmode_{card_index}",
        ):
            st.session_state["cooking_mode"] = {
                "active":     True,
                "recipe_idx": card_index,
                "step_idx":   0,
            }
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 9 — COOKING MODE
# ═══════════════════════════════════════════════════════════════════════════

def _render_cooking_mode(results: list):
    """Full-screen step-by-step cooking guide."""
    cm = st.session_state["cooking_mode"]
    if not cm.get("active") or not results:
        return

    recipe_idx = cm["recipe_idx"]
    step_idx   = cm["step_idx"]

    if recipe_idx >= len(results):
        st.session_state["cooking_mode"]["active"] = False
        return

    recipe = results[recipe_idx]["recipe"]
    steps  = recipe.get("instructions", [])
    total  = len(steps)

    if total == 0:
        st.warning("This recipe has no instructions.")
        if st.button("⬅ Exit Cooking Mode"):
            st.session_state["cooking_mode"]["active"] = False
            st.rerun()
        return

    # Clamp step index
    step_idx = max(0, min(step_idx, total - 1))
    st.session_state["cooking_mode"]["step_idx"] = step_idx

    st.markdown(f"""
<div class="sc-header">
  <h1>👨‍🍳 Cooking Mode — {recipe.get('name','')}</h1>
  <p>⏱️ {recipe.get('cooking_time','')} &nbsp;·&nbsp; Serves {recipe.get('servings','')} &nbsp;·&nbsp; Difficulty: {recipe.get('difficulty','').title()}</p>
</div>
""", unsafe_allow_html=True)

    # Progress bar
    progress_pct = int(((step_idx + 1) / total) * 100)
    st.progress(progress_pct / 100, text=f"Step {step_idx + 1} of {total}")

    # Step card
    st.markdown(f"""
<div class="step-card">
  <div class="step-num">Step {step_idx + 1} of {total}</div>
  <div class="step-text">{steps[step_idx]}</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Navigation buttons
    b_col1, b_col2, b_col3, b_col4 = st.columns([2, 2, 2, 2])

    with b_col1:
        if st.button("⬅ Previous Step", disabled=(step_idx == 0), use_container_width=True):
            st.session_state["cooking_mode"]["step_idx"] -= 1
            st.rerun()

    with b_col2:
        if st.button("➡ Next Step", disabled=(step_idx >= total - 1), use_container_width=True):
            st.session_state["cooking_mode"]["step_idx"] += 1
            st.rerun()

    with b_col3:
        if st.button("🔄 Restart", use_container_width=True):
            st.session_state["cooking_mode"]["step_idx"] = 0
            st.rerun()

    with b_col4:
        if st.button("✅ Exit Cooking Mode", use_container_width=True):
            st.session_state["cooking_mode"]["active"] = False
            st.rerun()

    # Show all steps as summary below
    with st.expander("📋 View all steps"):
        for i, step in enumerate(steps):
            prefix = "→ **" if i == step_idx else "  "
            suffix = "**" if i == step_idx else ""
            st.markdown(f"{prefix}Step {i + 1}: {step}{suffix}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 10 — PAGE: RECIPE RESULTS
# ═══════════════════════════════════════════════════════════════════════════

def _page_results():
    results   = st.session_state.get("results", [])
    ai_resp   = st.session_state.get("ai_response", "")
    inputs    = st.session_state.get("last_inputs", {})
    waste_on  = inputs.get("waste_mode", False)
    lang      = inputs.get("language", "english")

    if not results:
        st.info("No results yet. Go to the **Recipe Generator** page to search.")
        if st.button("🔍 Go to Recipe Generator"):
            st.session_state["page"] = "generator"
            st.rerun()
        return

    # If cooking mode is active, show it full-screen
    if st.session_state["cooking_mode"].get("active"):
        _render_cooking_mode(results)
        return

    # Header
    ings = inputs.get("ingredients", [])
    st.markdown(f"""
<div class="sc-header">
  <h1>📋 Recipe Results</h1>
  <p>Found {len(results)} recipe(s) for: {', '.join(ings[:5])}{'…' if len(ings) > 5 else ''}</p>
</div>
""", unsafe_allow_html=True)

    # Search summary bar
    pills = []
    if inputs.get("diet_label") and inputs["diet_label"] != "Any":
        pills.append(f"🥗 {inputs['diet_label']}")
    if inputs.get("time_label") and inputs["time_label"] != "Any":
        pills.append(f"⏱️ {inputs['time_label']}")
    if waste_on:
        pills.append("♻️ Waste Reduction Mode ON")
    if lang == "bengali":
        pills.append("🇧🇩 Bengali")

    if pills:
        st.markdown(
            " &nbsp; ".join(
                f"<span style='background:#E8F4E8;border:1px solid #A5C8A5;"
                f"border-radius:999px;padding:3px 10px;font-size:0.8rem'>{p}</span>"
                for p in pills
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

    # Reset button
    col_reset, _ = st.columns([1, 5])
    with col_reset:
        if st.button("🔄 New Search"):
            st.session_state["results"]     = []
            st.session_state["ai_response"] = ""
            st.session_state["last_inputs"] = {}
            st.session_state["page"]        = "generator"
            st.rerun()

    st.markdown("---")

    # ── Tab layout ──────────────────────────────────────────────────────
    tab_labels = ["🤖 AI Response", "🗂️ Recipe Cards"]
    if waste_on:
        tab_labels.append("♻️ Waste Dashboard")

    tabs = st.tabs(tab_labels)

    # ── Tab 0: AI Response ───────────────────────────────────────────────
    with tabs[0]:
        st.markdown('<div class="section-title">🤖 IBM Granite 4 Response</div>', unsafe_allow_html=True)

        # Detect what kind of response we have:
        #   ENV_ERROR:   → credentials not configured (from app.py catch)
        #   UNEXPECTED:  → rare top-level exception (from app.py catch)
        #   🌐 / 🔑 / 🚫 / 😴 / 🔗 / ⏰ / ⏱️ / 📦 / ⚙️ / ❌ prefix
        #                → IBM error string from granite._handle_ibm_error()
        #   otherwise    → real AI-generated text

        _IBM_ERROR_PREFIXES = (
            "🌐", "🔑", "🚫", "😴", "🔗", "⏰", "⏱", "📦", "⚙", "❌",
            "ENV_ERROR:", "UNEXPECTED:",
        )

        def _is_error_response(text: str) -> bool:
            return any(text.startswith(p) for p in _IBM_ERROR_PREFIXES)

        if not ai_resp:
            st.info("No AI response yet. Click **Generate Recipes** to generate one.")

        elif ai_resp.startswith("ENV_ERROR:"):
            err_msg = ai_resp[len("ENV_ERROR:"):]
            st.markdown(
                f'<div class="env-error">'
                f'⚙️ <strong>IBM Credentials Not Configured</strong><br><br>'
                f'{err_msg}</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "This is expected if you haven't created a .env file yet. "
                "The Recipe Cards tab works without IBM credentials."
            )

        elif ai_resp.startswith("UNEXPECTED:"):
            err_msg = ai_resp[len("UNEXPECTED:"):]
            st.error(f"An unexpected error occurred:\n\n{err_msg}")

        elif _is_error_response(ai_resp):
            # IBM API error returned as a clean string from granite._handle_ibm_error()
            # Display it as a styled warning box, not in the green AI response box.
            # Convert newlines to <br> for HTML display.
            import html as _html
            safe_msg = _html.escape(ai_resp).replace("\n", "<br>")
            st.markdown(
                f'<div class="env-error">{safe_msg}</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "The Recipe Cards tab below still works — "
                "click '🗂️ Recipe Cards' to see matched recipes without AI."
            )

        else:
            # Real successful AI response
            if lang == "bengali":
                st.markdown(
                    '<span style="font-size:0.8rem;color:#5A6E5A">🇧🇩 Response in Bengali</span>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                f'<div class="ai-response-box">{ai_resp}</div>',
                unsafe_allow_html=True,
            )

            # Food waste tips for top result if waste mode
            if waste_on and results:
                top_unused = results[0].get("unused_user_ingredients", [])
                if top_unused:
                    with st.expander("♻️ AI Food Waste Tips for Unused Ingredients"):
                        with st.spinner("Generating waste reduction tips…"):
                            tips = _granite.generate_food_waste_tips(top_unused)
                        # Tips may also be an error string
                        if _is_error_response(tips):
                            st.warning(tips)
                        else:
                            st.markdown(
                                f'<div class="ai-response-box">{tips}</div>',
                                unsafe_allow_html=True,
                            )

    # ── Tab 1: Recipe Cards ──────────────────────────────────────────────
    with tabs[1]:
        st.markdown(
            f'<div class="section-title">🗂️ {len(results)} Recipe(s) Found '
            f'— Sorted by Ingredient Coverage</div>',
            unsafe_allow_html=True,
        )
        for i, result in enumerate(results[:6]):  # Show top 6
            _render_recipe_card(result, i)
            if i < min(len(results), 6) - 1:
                st.markdown("---")

    # ── Tab 2: Waste Dashboard (optional) ────────────────────────────────
    if waste_on and len(tabs) > 2:
        with tabs[2]:
            _render_waste_dashboard(results, ings)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 11 — WASTE REDUCTION DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════

def _render_waste_dashboard(results: list, all_user_ingredients: list):
    """
    Waste reduction analysis panel.

    Formulas used (all based on REAL ingredient matching data):
      utilisation_pct = ingredients_used_by_top_recipe / total_user_ingredients * 100
      coverage_pct    = recipe_matched / recipe_total_ingredients * 100
      waste_risk_pct  = unused_user_ingredients / total_user_ingredients * 100

    DISCLAIMER: These are ESTIMATES based on ingredient name matching.
    They do not measure physical food waste.
    """
    if not results or not all_user_ingredients:
        st.info("No data available.")
        return

    total_user = len(all_user_ingredients)
    top_result = results[0]
    top_recipe = top_result["recipe"]

    top_used   = len(top_result["matched"])
    top_unused = top_result["unused_user_ingredients"]
    top_cov    = top_result["coverage_pct"]

    utilisation_pct = round((top_used / total_user) * 100, 1) if total_user else 0
    waste_risk_pct  = round((len(top_unused) / total_user) * 100, 1) if total_user else 0

    st.markdown("""
<div class="sc-header" style="padding:16px 24px 12px">
  <h1 style="font-size:1.4rem">♻️ Waste Reduction Dashboard</h1>
  <p style="font-size:0.85rem">Based on ingredient matching data · Not a measurement of physical waste</p>
</div>
""", unsafe_allow_html=True)

    # Top stats
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(f"""
<div class="stat-box">
  <div class="stat-num" style="color:{_coverage_color(utilisation_pct)}">{utilisation_pct}%</div>
  <div class="stat-label">Ingredient Utilisation<br>(top recipe)</div>
</div>""", unsafe_allow_html=True)
    with s2:
        st.markdown(f"""
<div class="stat-box">
  <div class="stat-num" style="color:{_coverage_color(top_cov)}">{top_cov}%</div>
  <div class="stat-label">Recipe Coverage<br>(ingredients matched)</div>
</div>""", unsafe_allow_html=True)
    with s3:
        st.markdown(f"""
<div class="stat-box">
  <div class="stat-num">{len(top_unused)}</div>
  <div class="stat-label">Unused Ingredients<br>(top recipe)</div>
</div>""", unsafe_allow_html=True)
    with s4:
        st.markdown(f"""
<div class="stat-box">
  <div class="stat-num" style="color:{'#C0392B' if waste_risk_pct > 50 else '#7BAE7F'}">{waste_risk_pct}%</div>
  <div class="stat-label">Potential Waste Risk<br>(unused / total)</div>
</div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Per-recipe utilisation table
    st.markdown('<div class="section-title">📊 Ingredient Utilisation per Recipe</div>', unsafe_allow_html=True)
    st.caption(
        "Formula: Utilisation = (ingredients_you_have that recipe uses) ÷ (total ingredients you entered) × 100"
    )

    for i, res in enumerate(results[:6]):
        name    = res["recipe"].get("name", "Unknown")
        used    = len(res["matched"])
        util    = round((used / total_user) * 100, 1) if total_user else 0
        col     = _coverage_color(util)
        badge   = _coverage_label(res["coverage_pct"])

        st.markdown(
            f"<div style='display:flex;align-items:center;gap:10px;margin:6px 0'>"
            f"<span style='width:200px;font-size:0.85rem;font-weight:500'>#{i+1} {name}</span>"
            f"<div style='flex:1;background:#F0F0F0;border-radius:999px;height:8px;overflow:hidden'>"
            f"<div style='width:{util}%;height:8px;background:{col};border-radius:999px'></div></div>"
            f"<span style='font-size:0.82rem;color:{col};width:60px;text-align:right'>{util}%</span>"
            f"<span style='font-size:0.75rem;color:#888'>{badge}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Unused ingredients
    if top_unused:
        st.markdown(
            '<div class="section-title">🗂️ Ingredients You Won\'t Use (Top Recipe)</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "These ingredients were not needed by the top-ranked recipe. "
            "Consider them for another dish or store them properly."
        )
        for item in top_unused:
            st.markdown(f'<span class="tag-unused">{item}</span>', unsafe_allow_html=True)
    else:
        st.success("🎉 All your ingredients are used by the top-ranked recipe!")

    # Cross-recipe ingredient usage
    st.markdown('<div class="section-title">🔄 Cross-Recipe Ingredient Usage</div>', unsafe_allow_html=True)
    st.caption("How many of the top 6 recipes use each ingredient you entered.")

    ingredient_use_count = {}
    for ing in all_user_ingredients:
        from recipe_matcher import normalise_ingredient
        norm = normalise_ingredient(ing)
        count = sum(
            1 for res in results[:6]
            if norm in res["matched"]
        )
        ingredient_use_count[ing] = count

    # Sort by usage descending
    sorted_ings = sorted(ingredient_use_count.items(), key=lambda x: -x[1])
    for ing, cnt in sorted_ings:
        bar_w = int((cnt / min(len(results), 6)) * 100)
        col   = _coverage_color(bar_w)
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:10px;margin:4px 0'>"
            f"<span style='width:140px;font-size:0.82rem'>{ing}</span>"
            f"<div style='flex:1;background:#F0F0F0;border-radius:999px;height:7px;overflow:hidden'>"
            f"<div style='width:{bar_w}%;height:7px;background:{col};border-radius:999px'></div></div>"
            f"<span style='font-size:0.8rem;color:#888;width:80px'>used in {cnt} recipe(s)</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Disclaimer
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption(
        "⚠️ Disclaimer: Utilisation percentages are estimates based on ingredient name matching "
        "and do not reflect actual quantities, preparation losses, or physical waste measurement."
    )


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 12 — PAGE: WASTE REDUCTION (standalone)
# ═══════════════════════════════════════════════════════════════════════════

def _page_waste():
    results = st.session_state.get("results", [])
    inputs  = st.session_state.get("last_inputs", {})
    ings    = inputs.get("ingredients", [])

    if not results:
        st.markdown("""
<div class="sc-header">
  <h1>♻️ Waste Reduction</h1>
  <p>Visualise how efficiently your ingredients are used by matched recipes.</p>
</div>
""", unsafe_allow_html=True)
        st.info(
            "No search results yet. Go to **Recipe Generator**, enter your ingredients, "
            "and enable **Waste Reduction Mode**. Then come back here."
        )
        if st.button("🔍 Go to Recipe Generator"):
            st.session_state["page"] = "generator"
            st.rerun()
        return

    _render_waste_dashboard(results, ings)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 13 — PAGE: ABOUT PROJECT
# ═══════════════════════════════════════════════════════════════════════════

def _page_about():
    st.markdown("""
<div class="sc-header">
  <h1>ℹ️ About SmartChef AI</h1>
  <p>IBM AICTE-2026 Internship Project · Problem Statement No. 16 · Recipe Preparation Agent</p>
</div>
""", unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("""
### Project Overview
SmartChef AI is an AI-powered recipe preparation assistant developed as part of the
**IBM AICTE-2026 Internship Programme**. It addresses **Problem Statement No. 16:
Recipe Preparation Agent**.

The core goal is to help users:
1. **Find recipes** they can cook with available ingredients
2. **Reduce food waste** by maximising ingredient utilisation
3. **Get clear cooking guidance** in both English and Bengali

### Technology Stack
| Component | Technology | Purpose |
|---|---|---|
| AI Model | IBM Granite 4 (`ibm/granite-4-h-small`) | Natural language generation |
| AI SDK | ibm-watsonx-ai ≥ 1.1.2 | Connects to watsonx.ai API |
| RAG Engine | ChromaDB + Sentence Transformers | Recipe retrieval via vector search |
| Embedding Model | `all-MiniLM-L6-v2` (384-dim) | Text → vector conversion |
| Web UI | Streamlit ≥ 1.35 | Interactive web interface |
| Language | Python 3.11.1 | Application runtime |
| Credential Mgmt | python-dotenv | Secure `.env` credential loading |

### RAG Architecture
```
User Query
    ↓
ChromaDB vector search (cosine similarity)
    ↓
Top-4 retrieved recipe documents
    ↓
Structured prompt → IBM Granite 4 (watsonx.ai)
    ↓
AI-generated natural language answer
```

### Security Design
- Credentials are NEVER hardcoded in source files
- `.env` file is in `.gitignore` — never committed to GitHub
- `config.py` is the **only** file that reads credentials
- `granite.py` is the **only** file that calls the IBM API

### Waste Reduction Methodology
Ingredient utilisation is calculated as:

```
Utilisation % = (Ingredients you have that a recipe uses)
                ─────────────────────────────────────────  × 100
                (Total ingredients you entered)
```

This is based on ingredient name matching, not physical measurement.
""")

    with col2:
        st.markdown("### Dataset Summary")
        st.markdown("""
| Category | Count |
|---|---|
| Bengali Recipes | 7 |
| Indian Breakfast | 6 |
| Indian Lunch | 5 |
| Indian Dinner | 5 |
| Non-Vegetarian | 5 |
| Egg-based | 5 |
| Vegetarian | 4 |
| Vegan | 4 |
| **Total** | **41** |

### Diet Type Coverage
| Diet | Count |
|---|---|
| Vegetarian | — |
| Vegan | — |
| Non-vegetarian | — |
| Eggetarian | — |
""")

        st.markdown("### File Structure")
        st.code("""
app.py           ← Streamlit UI
granite.py       ← IBM API
rag.py           ← RAG engine
recipe_matcher.py← Matching
config.py        ← Credentials
utils.py         ← Helpers
recipes.json     ← Dataset
tests/           ← pytest tests
.chroma/         ← Vector DB
.env             ← Secrets (local)
""", language="text")

    st.markdown("---")
    st.markdown("### How to Set Up IBM Credentials")
    st.markdown("""
1. **Create an IBM Cloud account** at [cloud.ibm.com](https://cloud.ibm.com) (free Lite tier)
2. **Enable watsonx.ai** service on your account
3. **Create a watsonx.ai project** at [dataplatform.cloud.ibm.com](https://dataplatform.cloud.ibm.com)
4. **Get your API Key**: IBM Cloud → Manage → Access (IAM) → API Keys
5. **Get your Project ID**: watsonx.ai project → Manage tab → General → Project ID
6. **Create `.env`** in the project root (copy from `.env.example`) and fill in:
   ```
   WATSONX_API_KEY=your_api_key_here
   WATSONX_PROJECT_ID=your_project_id_here
   WATSONX_URL=https://us-south.ml.cloud.ibm.com
   WATSONX_MODEL_ID=ibm/granite-4-h-small
   ```
> ⚠️ `ibm/granite-4-h-small` is a **paid-tier model** (Class 18 input / Class 5 output).
> It draws from your IBM Cloud trial credits. Monitor usage at cloud.ibm.com/billing.
""")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 14 — PACKAGE-NOT-INSTALLED ERROR PAGE
# ═══════════════════════════════════════════════════════════════════════════

def _page_install_error(error_msg: str):
    st.markdown("""
<div class="sc-header">
  <h1>🍃 SmartChef AI</h1>
  <p>Cook Smart. Waste Less. Eat Better.</p>
</div>
""", unsafe_allow_html=True)

    st.error("**Required packages are not installed.**")
    st.markdown(f"**Import error:** `{error_msg}`")
    st.markdown("""
### How to install all dependencies:

```powershell
# Step 1: CPU-only PyTorch (~700MB, NOT the 2GB CUDA version)
py -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# Step 2: All other dependencies
py -m pip install -r requirements.txt

# Step 3: Restart the Streamlit app
streamlit run app.py
```

> If you see `py` not found, try `python -m pip install ...` instead.
""")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 15 — MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    _inject_css()
    _init_state()

    # ── If packages are missing, show install instructions only ──────────
    if not _PACKAGES_AVAILABLE:
        _page_install_error(_IMPORT_ERROR_MSG)
        return

    # ── Warm up cached resources ─────────────────────────────────────────
    all_recipes = _load_recipes()
    db_info     = _ensure_chroma()

    if st.session_state["db_info"] is None:
        st.session_state["db_info"] = db_info

    # ── Sidebar ───────────────────────────────────────────────────────────
    _render_sidebar(db_info)

    # ── Page router ───────────────────────────────────────────────────────
    page = st.session_state.get("page", "home")

    if page == "home":
        _page_home()
    elif page == "generator":
        _page_generator(all_recipes)
    elif page == "results":
        _page_results()
    elif page == "waste":
        _page_waste()
    elif page == "about":
        _page_about()
    else:
        st.session_state["page"] = "home"
        st.rerun()


if __name__ == "__main__":
    main()
