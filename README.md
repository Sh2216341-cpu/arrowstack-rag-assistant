# Arrowstack RAG Knowledge Assistant — Render Free Deployment

Lightweight version optimized for **Render.com Free Web Service (512 MB RAM)** — zero PyTorch required!
Uses **Google Gemini Embeddings (`gemini-embedding-001`)** + **Gemini 3.5 Flash Lite** (with an automatic zero-RAM local fallback if no key is set).

## Deploy Free on Render in 4 Steps

1. Create a **public GitHub repository** (e.g. `arrowstack-rag-assistant`) at https://github.com/new.
2. Upload **everything inside `render_app/`** (`app.py`, `requirements.txt`, `render.yaml`, `README.md`, `src/`, `sample_docs/`).
   - Never upload `.env`, `.venv`, personal PDFs, or `.db` files.
3. Go to **https://dashboard.render.com** → **New + → Web Service** → connect your GitHub repo:
   - **Instance Type:** **Free**
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python app.py`
4. Add Environment Variables under **Environment**:
   - `GEMINI_API_KEY` = *(your rotated fresh key from Google AI Studio)*
   - `LLM_BACKEND` = `gemini`
   - `GEMINI_MODEL` = `gemini-3.5-flash-lite`
   - `GEMINI_EMBEDDING_MODEL` = `gemini-embedding-001`
   - `VECTOR_STORE_BACKEND` = `sqlite`
   - `MIN_SIMILARITY` = `0.35`

Click **Create Web Service** → wait ~2 minutes → get your permanent public link:
`https://arrowstack-rag-assistant.onrender.com`!

*(Note: Render Free sleeps after 15 minutes of inactivity and wakes up automatically in ~30–50 seconds on the first visit. Sample docs auto-load on every startup.)*
