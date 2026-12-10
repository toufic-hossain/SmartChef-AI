# SmartChef AI — Development Plan

## Top-Level Overview

**Goal:** Build a complete AI-powered recipe preparation web application for the IBM AICTE-2026 Internship Project (Problem Statement No. 16 — Recipe Preparation Agent).

**Approach:** Use Retrieval-Augmented Generation (RAG) to answer user recipe questions. A local ChromaDB vector store holds the recipe knowledge base. IBM Granite 4 (via watsonx.ai) generates natural-language answers. Streamlit provides the web UI. All IBM credentials are loaded from a `.env` file — never hardcoded.

**Confirmed Decisions (from plan validation):**
- ✅ **Python:** 3.11.1 (exact) — maximum compatibility with all dependencies
- ✅ **Recipe data:** 20 structured sample recipes written as part of the project, easy to extend
- ✅ **IBM account:** Developer already has IBM Cloud account, watsonx.ai project, API Key, and Project ID ready
- ✅ **UI style:** Full multi-turn chat interface — ChatGPT-style conversation bubbles with full history
- ✅ **Deployment:** Local first (Phase 1–7), then Streamlit Community Cloud bonus deployment (Phase 8)

**Scope:**
- Python 3.11.1 (exact version, stable, fully compatible with all dependencies)
- Streamlit web UI with full multi-turn chat interface
- IBM watsonx.ai + IBM Granite 4 (Lite plan)
- ChromaDB for local vector storage
- Sentence Transformers for embedding
- GitHub for version control
- Streamlit Community Cloud deployment (Phase 8, bonus)

**Non-Goals:**
- No user authentication system
- No fine-tuning of Granite model
- No database beyond ChromaDB

---

## Phase 1 — Project Scaffolding and Repository Setup

### Intent
Establish the correct folder structure, placeholder source files, `.gitignore`, and `requirements.txt` before any logic is written. This protects credentials from day one and gives every future file a home.

### Expected Outcomes
- All source files created as stubs with module docstrings only (no logic yet)
- Folder structure: `data/`, `tests/`, `.streamlit/` created
- `.chroma/` is NOT created — it auto-generates when ChromaDB first runs
- `.gitignore` configured to exclude `.env`, `.chroma/`, `__pycache__/`, `venv/`
- `requirements.txt` created with pinned dependency versions
- `README.md` created with project title and description
- `.env.example` created with `WATSONX_URL` and `WATSONX_MODEL_ID` pre-filled
- `recipes.json` created with the structured recipe schema and 20 sample recipes

### Todo List
1. Create stub source files at the project root (docstring + placeholder `pass` only):
   - `app.py` — Streamlit UI entry point
   - `granite.py` — IBM Granite 4 text generation
   - `rag.py` — RAG pipeline orchestration
   - `recipe_matcher.py` — Ingredient/keyword matching
   - `utils.py` — Shared helper functions
2. Create folder structure: `data/` (with `data/.gitkeep`), `tests/`, `.streamlit/`
3. Create `.gitignore` with entries for: `.env`, `.chroma/`, `__pycache__/`, `*.pyc`, `venv/`, `.DS_Store`, `*.egg-info/`
4. Create `requirements.txt`:
   - `streamlit>=1.35.0`
   - `ibm-watsonx-ai>=1.1.2`
   - `chromadb>=0.5.0`
   - `sentence-transformers>=3.0.0`
   - `python-dotenv>=1.0.0`
   - `torch` (CPU-only, via `--index-url https://download.pytorch.org/whl/cpu`)
   - `pytest>=8.0.0`
   - `pysqlite3-binary>=0.5.0` (Windows SQLite fix for ChromaDB)
5. Create `README.md` with: project name, IBM AICTE-2026 badge, tech stack table, setup placeholder
6. Create `.env.example` with all four `WATSONX_` variable names; pre-fill `WATSONX_URL` and `WATSONX_MODEL_ID`
7. Create `recipes.json` with 20 structured recipes
8. Create `tests/__init__.py` (empty)
9. Create `.streamlit/config.toml` with basic theme settings

### Relevant Context
- Workspace: `c:\Users\Toufic\OneDrive\Desktop\SmartChef-AI`
- Python target: 3.11.1 (exact)
- **New modular file names (final):** `granite.py`, `rag.py`, `recipe_matcher.py`, `utils.py`
- **Recipe data format:** `recipes.json` — JSON array where each recipe has: `id`, `name`, `cuisine`, `tags`, `ingredients`, `steps`, `prep_time`, `serves`
- **ChromaDB folder:** `.chroma/` — auto-generated, never manually created, in `.gitignore`

### Status
[x] done

---

## Phase 2 — Configuration and Credential Management

### Intent
Build a single `config.py` module that safely reads IBM credentials from `.env`. Any module that needs credentials imports from here — no other module touches environment variables directly. This is the security foundation of the entire application.

### Expected Outcomes
- `config.py` loads `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`, `WATSONX_MODEL_ID` from `.env` via `python-dotenv`
- `config.py` raises a clear, user-friendly `EnvironmentError` if any required variable is missing
- `config.py` tries `st.secrets` first (Streamlit Cloud), then falls back to `os.getenv` / `.env` (local)
- `.env` file created locally (not committed to Git) with real watsonx credentials when the developer has them
- `.env.example` created with `WATSONX_URL` pre-filled to `https://us-south.ml.cloud.ibm.com` and `WATSONX_MODEL_ID` pre-filled to `ibm/granite-4-h-small`
- ChromaDB Windows compatibility patch documented and applied if needed (`pysqlite3-binary`)

### Todo List
1. Create `.env.example` with all four `WATSONX_` variable names; pre-fill `WATSONX_URL` and `WATSONX_MODEL_ID` with known values
2. Create `.gitignore` covering `.env`, `chroma_db/`, `__pycache__/`, `*.pyc`, `venv/`, `.DS_Store`
3. Create `config.py`:
   - Try `st.secrets` first (for Streamlit Cloud deployment)
   - Fall back to `load_dotenv()` + `os.getenv` for local development
   - Define `get_config()` returning a dict with keys: `api_key`, `project_id`, `url`, `model_id`
   - Raise `EnvironmentError` with a specific, helpful message for each missing variable
4. Create `requirements.txt` with all packages including `ibm-watsonx-ai>=1.1.2`, `python-dotenv>=1.0.0`
5. Create `test_connection.py` — a standalone script (not pytest) that makes a **real** IBM API call and prints pass/fail for each step
6. Create the real `.env` file locally (the developer fills in `WATSONX_API_KEY` and `WATSONX_PROJECT_ID` — this file is never committed)
7. Document the Windows SQLite fix for ChromaDB in `README.md`

### Relevant Context
- **Environment variable names (FINAL — do not change):**
  - `WATSONX_API_KEY` — IBM Cloud API Key
  - `WATSONX_PROJECT_ID` — watsonx.ai project ID (from project Settings page)
  - `WATSONX_URL` — `https://us-south.ml.cloud.ibm.com` (US-South, Dallas)
  - `WATSONX_MODEL_ID` — `ibm/granite-4-h-small`
- `WATSONX_PROJECT_ID` is found in the watsonx.ai project Settings page
- `WATSONX_API_KEY` is generated from IBM Cloud → Manage → Access → API Keys
- **Pricing warning:** `ibm/granite-4-h-small` is a paid-tier model (Class 18 input / Class 5 output). Uses trial credits.
- SDK auth pattern confirmed from IBM docs: `Credentials(url=..., api_key=...)` → `ModelInference(...)`

### Status
[ ] pending

---

## Phase 3 — ChromaDB Loader and Vector Indexing

### Intent
Build the vector search index. `rag.py` (Phase 4) will call a loader function to read `recipes.json`, split recipe text into chunks, embed them with Sentence Transformers, and store them in ChromaDB under `.chroma/`. This is the "search engine" the RAG pipeline uses.

### Expected Outcomes
- `rag.py` contains a `load_recipes_to_chroma()` function that reads `recipes.json`
- After calling it once, `.chroma/` folder is populated with an indexed collection called `recipes`
- Running the loader a second time does not create duplicate entries (idempotent)
- ChromaDB client uses `PersistentClient(path=".chroma")`

### Todo List
1. Implement `load_recipes_to_chroma()` inside `rag.py`:
   - Read all recipes from `recipes.json`
   - For each recipe, build a text blob from name + ingredients + steps
   - Use `utils.chunk_text()` to split into chunks of ~500 characters with 50-character overlap
   - Load the `all-MiniLM-L6-v2` Sentence Transformer model
   - Create a ChromaDB `PersistentClient(path=".chroma")`
   - Create (or get existing) collection named `recipes`
   - Embed each chunk and add with metadata: `recipe_id`, `recipe_name`, `chunk_index`
   - Skip documents that already exist (idempotent check by document ID: `f"{recipe_id}_chunk_{i}"`)
2. Add an auto-init guard at the top of `rag.py`: if `.chroma/` does not exist, call `load_recipes_to_chroma()` automatically
3. Test manually: import `rag.py` and check that ChromaDB collection has >0 documents

### Relevant Context
- Sentence Transformer model: `all-MiniLM-L6-v2` — 80MB, CPU-friendly, good for semantic search
- ChromaDB collection name: `recipes` — this exact name must be used consistently throughout `rag.py`
- ChromaDB folder: `.chroma/` — PersistentClient auto-creates this
- Document IDs must be deterministic (e.g. `f"{recipe_id}_chunk_{i}"`) to enable idempotency
- Recipe data source: `recipes.json` (not `.txt` files)

### Status
[ ] pending

---

## Phase 4 — RAG Engine and IBM Granite Integration

### Intent
Implement the full logic in `rag.py` and `granite.py`. `granite.py` connects to IBM Granite 4 and generates text. `rag.py` orchestrates: embed query → search ChromaDB → build prompt → call `granite.py` → return answer. `recipe_matcher.py` provides fast ingredient-based pre-filtering with no AI cost.

### Expected Outcomes
- `granite.py` exports `generate_response(prompt: str) -> str` — real IBM API call, never faked
- `rag.py` exports `ask_recipe_question(user_query: str) -> str` — the main public function
- `recipe_matcher.py` exports `find_by_ingredient(ingredient: str) -> list[dict]`
- `utils.py` exports `chunk_text()`, `clean_text()`, `format_recipe()`
- If ChromaDB has no relevant results, returns a graceful fallback message
- If the IBM API call fails, returns a user-readable error message (not a raw stack trace)

### Todo List
1. Implement `granite.py`:
   - Import `get_config()` from `config.py`
   - Import `Credentials` and `ModelInference` from `ibm_watsonx_ai`
   - Define `generate_response(prompt: str) -> str`:
     - Build `Credentials(url=cfg["url"], api_key=cfg["api_key"])`
     - Build `ModelInference(model_id=cfg["model_id"], credentials=..., project_id=cfg["project_id"], params={...})`
     - Call `model.generate_text(prompt)` and return the string
     - Catch `Exception` and return a user-readable error string
2. Implement `rag.py`:
   - Define `retrieve_context(query: str, n_results: int = 3) -> list[str]`
   - Define `build_prompt(query: str, context_chunks: list[str]) -> str`
   - Define `ask_recipe_question(user_query: str) -> str` — calls retrieve → build_prompt → granite.generate_response
3. Implement `recipe_matcher.py`:
   - Load `recipes.json` once at module level
   - Define `find_by_ingredient(ingredient: str) -> list[dict]` — case-insensitive substring match
4. Implement `utils.py`:
   - Define `chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]`
   - Define `clean_text(text: str) -> str`
   - Define `format_recipe(recipe: dict) -> str`
5. Set generation parameters: `max_new_tokens=512`, `temperature=0.7`
6. Prompt template: "You are a helpful chef assistant. Use only the provided recipes to answer. If the answer is not in the recipes, say so."

### Relevant Context
- `granite.py` is the ONLY file that imports `ibm_watsonx_ai` — all other files call `granite.generate_response()`
- Model ID and credentials come from `get_config()` — never hardcoded
- ChromaDB collection name: `recipes` (consistent with Phase 3)
- ChromaDB query returns `documents[0]` as the list of text chunks
- SDK auth pattern: `Credentials(url=cfg["url"], api_key=cfg["api_key"])` → `ModelInference(..., project_id=cfg["project_id"])`

### Status
[ ] pending

---

## Phase 5 — Streamlit Web UI (Full Multi-Turn Chat)

### Intent
Build `app.py` — a full multi-turn ChatGPT-style interface. Every user question and AI answer appears as a styled chat bubble. The full conversation history is preserved in the session. The sidebar shows project info, tech stack, and example question buttons. This is the most visible and evaluated part of the project.

### Expected Outcomes
- `streamlit run app.py` launches the app in a browser with no errors
- Full conversation history displayed as chat bubbles (user = right/blue, assistant = left/green)
- User types in a persistent chat input box at the bottom of the screen
- Each AI response is generated by IBM Granite 4 via RAG and displayed as a new bubble
- The app shows a loading spinner ("SmartChef is thinking...") while waiting for the LLM response
- The app shows a friendly error message if IBM credentials are not configured
- The sidebar shows: project name, IBM AICTE-2026 badge, tech stack list, and example question buttons
- Clicking an example question populates the chat input and submits it automatically

### Todo List
1. Create `app.py`:
   - Set Streamlit page config: title "SmartChef AI 🍳", icon "🍳", layout "wide"
   - Import `ask_recipe_question` from `rag_engine`
   - Initialise `st.session_state["messages"]` as an empty list on first load (each entry: `{"role": "user"|"assistant", "content": "..."}`)
   - Render all existing messages in `st.session_state["messages"]` using `st.chat_message()` on every re-run
   - Use `st.chat_input("Ask me about any recipe...")` as the persistent bottom input bar
   - On submit: append user message → call `ask_recipe_question` inside `st.spinner` → append assistant message → re-render
   - Catch `EnvironmentError` from config and display `st.error()` with `.env` setup instructions
2. Add a sidebar (`st.sidebar`):
   - Project title: "🍳 SmartChef AI"
   - Badge line: "IBM AICTE-2026 | Problem Statement No. 16"
   - Tech stack list (Python 3.11, Streamlit, IBM Granite 4, ChromaDB, Sentence Transformers)
   - Divider, then "💡 Try asking:" section with 4 clickable example buttons
   - Each example button sets `st.session_state["pending_question"]` and triggers a re-run
   - "🗑️ Clear Chat" button that resets `st.session_state["messages"]`
3. Handle the `pending_question` state: on each re-run, check if it is set, process it as a new message, then clear it

### Relevant Context
- Use `st.chat_message("user")` and `st.chat_message("assistant")` for the bubble UI — this is Streamlit's built-in chat component
- Use `st.session_state` for `messages` list and `pending_question` string
- Use `@st.cache_resource` on the RAG engine initialisation to avoid reloading the embedding model on every interaction
- `st.chat_input()` returns `None` when the user has not typed anything — always check for `None` before processing
- Example questions: "What can I cook with chicken and lemon?", "Give me a vegan pasta recipe", "How do I make paneer butter masala?", "What is a quick breakfast with eggs?"

### Status
[x] done — app.py fully implemented (860 lines)
Multi-page app: Home, Recipe Generator, Recipe Results, Waste Reduction Dashboard, About Project.
Features: dark forest green theme, cooking mode, multilingual (English/Bengali), waste dashboard.

---

## Phase 6 — Tests

### Intent
Write automated tests for every module to verify correctness before submission. Tests use `pytest`. IBM API calls are always mocked so tests run without real credentials or network access.

### Expected Outcomes
- `tests/test_granite.py` — `generate_response()` returns a `str`; mocks `ModelInference.generate_text`
- `tests/test_rag.py` — `ask_recipe_question()` returns a `str`; mocks `granite.generate_response`
- `tests/test_recipe_matcher.py` — `find_by_ingredient()` returns correct results from `recipes.json`
- `tests/test_utils.py` — `chunk_text()`, `clean_text()`, `format_recipe()` return expected output
- Running `pytest tests/ -v` passes all tests with no failures

### Todo List
1. Create `tests/test_granite.py`:
   - Mock `ModelInference.generate_text` using `unittest.mock.patch`
   - Assert `generate_response("test")` returns a `str`
   - Assert that a credential error returns a user-readable error string (not a raw exception)
2. Create `tests/test_rag.py`:
   - Mock `granite.generate_response` to return a fixed string
   - Use a temporary `.chroma/` path via `tmp_path` fixture
   - Assert `ask_recipe_question("chicken recipe")` returns a `str`
3. Create `tests/test_recipe_matcher.py`:
   - Load the real `recipes.json`
   - Assert `find_by_ingredient("chicken")` returns a non-empty list
   - Assert `find_by_ingredient("zzz_nonexistent")` returns an empty list
4. Create `tests/test_utils.py`:
   - Assert `chunk_text("a" * 600, 500, 50)` returns 2 chunks
   - Assert `clean_text("  Hello  World  ")` returns `"Hello World"`
5. Run `pytest tests/ -v` and ensure all tests pass

### Relevant Context
- Tests directory: `tests/`
- Use `tmp_path` pytest fixture for temporary `.chroma/` directories
- Never use real IBM credentials in tests — always mock with `unittest.mock.patch`
- Test files import directly from the module under test: `from granite import generate_response`

### Status
[x] done — tests/test_rag.py fully implemented (295 lines)
Covers: load_recipes_to_chroma, retrieve_context, build_prompt, get_collection_info,
ask_recipe_question (mocked IBM), rebuild_collection.

---

## Phase 7 — GitHub and Final Documentation (Submission-Ready)

### Intent
Push the complete project to GitHub with a professional README that explains the setup process step-by-step for a beginner evaluator. The `.env` file is never pushed. The repo is ready for IBM AICTE-2026 submission.

### Expected Outcomes
- GitHub repository created under the developer's account
- All source code committed and pushed (`.env` and `chroma_db/` excluded)
- `README.md` contains: project description, architecture diagram (text-based), setup instructions, how to get IBM credentials, how to run the app, sample screenshots section (placeholder)
- All `requirements.txt` packages are correct and installable
- The project can be cloned by an evaluator and run with their own IBM credentials

### Todo List
1. Update `README.md` with complete sections:
   - Project Overview
   - Architecture (ASCII or text diagram)
   - Prerequisites (Python 3.11, IBM Cloud Lite account)
   - Step-by-step Setup (clone → install → configure `.env` → load data → run app)
   - How to Obtain IBM Credentials (link to IBM Cloud)
   - Running Tests
   - Project Structure table
2. Create a GitHub repository (public) named `SmartChef-AI`
3. Add remote origin and push all branches
4. Verify `.env` is NOT visible in the GitHub repository
5. Add a `LICENSE` file (MIT recommended for student projects)

### Relevant Context
- GitHub: https://github.com
- IBM Cloud registration (free Lite): https://cloud.ibm.com/registration
- watsonx.ai project creation: https://dataplatform.cloud.ibm.com

### Status
[ ] pending

---

## Phase 8 — Streamlit Community Cloud Deployment (Bonus)

### Intent
Deploy the working local application to Streamlit Community Cloud so evaluators can access SmartChef AI via a public URL without installing anything. This is a bonus phase — the app must already work locally (Phase 1–7) before attempting this.

### Expected Outcomes
- App is accessible at a public URL: `https://smartchef-ai-<username>.streamlit.app`
- IBM credentials are configured as Streamlit Secrets (not in any file)
- The deployed app behaves identically to the local version
- The public URL is included in `README.md` and the GitHub repository description

### Todo List
1. Create `secrets.toml` documentation in `README.md` — explain that Streamlit Community Cloud uses `st.secrets` instead of `.env`
2. Add a `secrets.toml` handling branch in `config.py`:
   - Try `st.secrets` first (for cloud deployment)
   - Fall back to `os.getenv` / `.env` (for local development)
3. Create `.streamlit/config.toml` with theme settings (optional: dark theme, custom colours)
4. Push all changes to GitHub
5. Go to https://share.streamlit.io → Connect GitHub repo → Select `app.py` → Deploy
6. In Streamlit Cloud settings, add secrets: `IBM_API_KEY`, `IBM_PROJECT_ID`, `IBM_REGION`
7. Verify the deployed app loads and responds correctly
8. Add the public URL to `README.md` under a "Live Demo" badge

### Relevant Context
- Streamlit Community Cloud free tier: https://share.streamlit.io
- Secrets are added in the app's Settings → Secrets panel (TOML format)
- ChromaDB `chroma_db/` folder will not persist between deployments on Streamlit Cloud — the data loader must run on startup, or recipes must be embedded at import time
- For cloud deployment, the `data_loader.py` logic must be called once automatically when `chroma_db/` does not exist — add an auto-init check at the top of `app.py`
- The `all-MiniLM-L6-v2` model will be downloaded from HuggingFace on first deploy — this takes ~2 minutes; Streamlit Cloud caches it after that

### Status
[ ] pending

---

## Dependency Summary

| Package | Minimum Version | Why Needed |
|---------|----------------|-----------|
| streamlit | 1.35.0 | Web UI framework |
| ibm-watsonx-ai | 1.1.2 | IBM Granite 4 API client (used only in `granite.py`) |
| chromadb | 0.5.0 | Local vector database (stored in `.chroma/`) |
| sentence-transformers | 3.0.0 | Text embedding model (`all-MiniLM-L6-v2`) |
| python-dotenv | 1.0.0 | Load .env credentials |
| torch (CPU) | 2.3.0 | Required by sentence-transformers |
| pytest | 8.0.0 | Automated testing |
| pysqlite3-binary | 0.5.0 | Windows SQLite fix for ChromaDB |

## Known Compatibility Warnings

1. **Python version:** Confirmed as Python 3.11.1 (exact).
2. **ChromaDB on Windows:** May fail with `sqlite3` version error. Fix: `pip install pysqlite3-binary` + three-line patch at top of `rag.py`.
3. **torch size:** CPU-only torch is ~700MB. Install with `--index-url https://download.pytorch.org/whl/cpu` to avoid downloading the CUDA version (2GB+).
4. **IBM Granite 4:** `ibm/granite-4-h-small` is a paid-tier model. Do not loop API calls rapidly — rate limits apply.
5. **Streamlit + ChromaDB:** Use `@st.cache_resource` on ChromaDB client initialisation in `rag.py` to avoid reconnecting on every Streamlit re-run.

## Security Checklist

- [ ] `.env` is in `.gitignore` before the first `git commit`
- [ ] No `WATSONX_` values appear in any `.py` file
- [ ] `.env.example` has template values only — no real credentials
- [ ] `WATSONX_API_KEY` is scoped to watsonx.ai only (not full account admin)
- [ ] `.chroma/` is in `.gitignore` (local data, not for GitHub)
- [ ] `recipes.json` contains no personal data
