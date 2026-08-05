# 📚 Course Q&A RAG System

A Retrieval-Augmented Generation (RAG) system that answers student questions using
real course materials (PDF, DOCX, CSV, TXT) — with source-attributed answers,
built end-to-end: extraction → chunking → embeddings → vector search → LLM generation → UI.

## ✨ Features

- **Multi-format ingestion**: PDF, DOCX, CSV, and TXT course files.
- **Multi-course knowledge base**: search across all courses or filter to one.
- **Semantic search**: `sentence-transformers` embeddings + ChromaDB vector store.
- **Grounded answers**: Claude (Anthropic API) answers *only* from retrieved content.
- **Source attribution**: every answer cites which file(s)/course it came from.
- **Streamlit UI**: chat-style interface, ready to deploy.

## 🏗️ Architecture

```
Course Files (PDF/DOCX/CSV/TXT)
        │
        ▼
   loaders.py        ──► extracts raw text per file
        │
        ▼
   chunker.py         ──► cleans text, splits into overlapping chunks
        │
        ▼
   vector_store.py    ──► embeds chunks (MiniLM) + stores in ChromaDB
        │
        ▼
   retriever.py        ──► semantic search: top-k relevant chunks for a query
        │
        ▼
   qa_chain.py         ──► builds prompt with context, calls Claude, returns
        │                  answer + sources
        ▼
      app.py            ──► Streamlit chat UI
```

## 📁 Project Structure

```
course-rag/
├── app.py                     # Streamlit application (entry point)
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   └── courses/
│       ├── course1_python_basics/       (.txt files)
│       ├── course2_data_structures/     (.csv, .txt files)
│       └── course3_ml_intro/            (.docx, .pdf files)
├── src/
│   ├── loaders.py              # extracts text from PDF/DOCX/CSV/TXT
│   ├── chunker.py               # cleaning + chunking logic
│   ├── vector_store.py          # embeddings + ChromaDB
│   ├── retriever.py             # semantic search
│   ├── qa_chain.py              # retrieval + LLM answer generation
│   └── ingest.py                # one-shot script to build the knowledge base
└── vectorstore/                 # generated locally, not committed to git
```

## 🚀 Setup & Run (Local)

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd course-rag

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your Anthropic API key
cp .env.example .env
# then edit .env and paste your key (or export it directly):
export ANTHROPIC_API_KEY=your_key_here

# 5. Build the knowledge base (extract + chunk + embed all course files)
python src/ingest.py

# 6. Launch the app
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

> First run downloads the embedding model (`all-MiniLM-L6-v2`, ~80MB) automatically — needs internet once.

## 🧠 How It Works

1. **Extraction**: `loaders.py` reads each file type with the right library
   (`pypdf` for PDF, `python-docx` for DOCX, Python's `csv` module for CSV, plain read for TXT).
2. **Chunking**: `chunker.py` cleans whitespace/noise, then splits text into ~800-character
   overlapping chunks (150-char overlap) so no context is lost at chunk boundaries.
3. **Embedding + Storage**: `vector_store.py` embeds every chunk with a local
   sentence-transformers model and stores vectors + metadata (`source`, `course`) in ChromaDB.
4. **Retrieval**: `retriever.py` embeds the user's question and finds the top-k
   most semantically similar chunks (optionally filtered by course).
5. **Generation**: `qa_chain.py` feeds the retrieved chunks + question to Claude with a
   strict system prompt: *answer only from context, say so if the answer isn't there,
   and list sources.*

## ➕ Adding Your Own Course Materials

1. Drop files into `data/courses/<your_course_name>/` (any mix of `.pdf`, `.docx`, `.csv`, `.txt`).
2. Re-run `python src/ingest.py` (or click **Rebuild knowledge base** in the sidebar).
3. Ask away.

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Vector DB | ChromaDB (local, persistent) |
| LLM | Claude (`claude-sonnet-4-6` via Anthropic API) |
| UI | Streamlit |
| Parsing | pypdf, python-docx, pandas/csv |

## 📌 Possible Improvements

- Swap Streamlit for Gradio, or add both.
- Add re-ranking (e.g., cross-encoder) after initial retrieval for higher precision.
- Add chat memory / follow-up question handling.
- Deploy on Streamlit Community Cloud / HuggingFace Spaces for a public demo link.

## 📄 License

MIT — free to use and modify for learning/portfolio purposes.
