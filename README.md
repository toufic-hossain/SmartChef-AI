# 🍳 SmartChef AI

**IBM AICTE-2026 Internship Project — Problem Statement No. 16: Recipe Preparation Agent**

SmartChef AI is an AI-powered recipe preparation assistant. Ask it any recipe question — it searches a curated recipe database and generates a helpful answer using IBM Granite 4 (via watsonx.ai).

---

## 🤖 How It Works

SmartChef AI uses **RAG (Retrieval-Augmented Generation)**:

```
Your question
     │
     ▼
Sentence Transformer embeds your question into a vector
     │
     ▼
ChromaDB finds the 3 most relevant recipe chunks
     │
     ▼
IBM Granite 4 reads those recipes and writes your answer
     │
     ▼
Answer displayed in the Streamlit chat interface
```

---

## 🛠️ Technology Stack

| Technology | Version | Purpose |
|-----------|---------|---------|
| Python | 3.11.1 | Programming language |
| Streamlit | ≥ 1.35 | Web interface |
| IBM watsonx.ai | ≥ 1.1.2 (SDK) | AI platform |
| IBM Granite 4 H Small | `ibm/granite-4-h-small` | Language model |
| ChromaDB | ≥ 0.5 | Vector database (stored in `.chroma/`) |
| Sentence Transformers | ≥ 3.0 | Text embedding (`all-MiniLM-L6-v2`) |

---

## 📁 Project Structure

```
SmartChef-AI/
├── app.py               ← Streamlit web UI (run this to start the app)
├── granite.py           ← IBM Granite 4 connection
├── rag.py               ← RAG engine (ChromaDB search + prompt building)
├── recipe_matcher.py    ← Fast ingredient matching (no AI cost)
├── utils.py             ← Shared helper functions
├── recipes.json         ← 20 structured sample recipes
├── data/                ← Folder for additional data files
├── tests/               ← Automated pytest tests
├── .env.example         ← Credential template (copy to .env and fill in)
├── requirements.txt     ← Python dependencies
└── README.md            ← This file
```

`.chroma/` — vector database folder — is auto-created on first run and excluded from Git.

---

## ⚙️ Setup Instructions

### Step 1 — Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/SmartChef-AI.git
cd SmartChef-AI
```

### Step 2 — Create a virtual environment and activate it
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install PyTorch (CPU-only, saves ~1.3GB)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Step 4 — Install all other dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — Set up your IBM credentials
```bash
# Copy the template to create your local credentials file
copy .env.example .env       # Windows
# cp .env.example .env       # macOS / Linux
```
Open `.env` in any text editor and fill in your real values:
```
WATSONX_API_KEY=your_actual_api_key_here
WATSONX_PROJECT_ID=your_actual_project_id_here
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_MODEL_ID=ibm/granite-4-h-small
```

**How to get your IBM credentials:**
- **API Key:** [IBM Cloud](https://cloud.ibm.com) → Manage → Access (IAM) → API Keys → Create
- **Project ID:** [watsonx.ai](https://dataplatform.cloud.ibm.com) → Your Project → Manage → General → Project ID

### Step 6 — Test your IBM connection
```bash
python test_connection.py
```

### Step 7 — Run the app
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

All tests mock the IBM API — no credentials required to run tests.

---

## 🔐 Security Notes

- **Never commit your `.env` file** — it is in `.gitignore` and must stay there
- **Never hardcode your API key** in any Python file
- The `.env.example` file (safe to commit) shows only variable names, not real values

---

## ⚠️ IBM Pricing Notice

`ibm/granite-4-h-small` is a **paid-tier model** (Class 18 input / Class 5 output pricing).
It draws from your IBM Cloud trial credits. Each recipe query uses a small number of tokens.

---

## 📚 References

- [IBM watsonx.ai](https://dataplatform.cloud.ibm.com)
- [IBM watsonx.ai Python SDK](https://ibm.github.io/watsonx-ai-python-sdk/)
- [ChromaDB Documentation](https://docs.trychroma.com)
- [Streamlit Documentation](https://docs.streamlit.io)
- [Sentence Transformers](https://www.sbert.net)

---

*IBM AICTE-2026 Internship | B.Tech Computer Science*
