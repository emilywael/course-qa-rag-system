"""
app.py
------
Streamlit UI for the Course Q&A RAG System.
Run with: streamlit run app.py
"""

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent / "src"))

from loaders import load_course_materials          # noqa: E402
from chunker import process_documents               # noqa: E402
from vector_store import build_vector_store         # noqa: E402
from qa_chain import QAChain                         # noqa: E402

st.set_page_config(page_title="Course Q&A RAG", page_icon="📚", layout="centered")

DATA_DIR = "data"
PERSIST_DIR = "vectorstore"
COURSES = ["course1_python_basics", "course2_data_structures", "course3_ml_intro"]

st.title("📚 Course Q&A RAG System")
st.caption("Ask questions about your course materials — answers are grounded only in the retrieved content, with sources.")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")

    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        value=os.environ.get("ANTHROPIC_API_KEY", ""),
        help="Get one at console.anthropic.com. Not stored anywhere.",
    )

    course_choice = st.selectbox(
        "Search scope",
        ["All courses"] + COURSES,
    )

    top_k = st.slider("Number of retrieved chunks (top-k)", 2, 8, 4)

    st.divider()
    if st.button("🔄 Rebuild knowledge base"):
        with st.spinner("Extracting, chunking, and embedding course materials..."):
            docs = load_course_materials(DATA_DIR)
            chunks = process_documents(docs)
            build_vector_store(chunks, persist_dir=PERSIST_DIR)
        st.success(f"Knowledge base rebuilt from {len(docs)} files ({len(chunks)} chunks).")

    st.caption("Run this once after adding new course files, or the first time you launch the app.")

# ---------- Main chat ----------
if "history" not in st.session_state:
    st.session_state.history = []

if not os.path.exists(PERSIST_DIR) or not os.listdir(PERSIST_DIR):
    st.warning("⚠️ Knowledge base not built yet. Click **Rebuild knowledge base** in the sidebar first.")

question = st.chat_input("Ask a question about the course materials...")

if question:
    if not api_key:
        st.error("Please enter your Anthropic API key in the sidebar.")
    else:
        with st.spinner("Retrieving relevant content and generating answer..."):
            try:
                qa = QAChain(api_key=api_key, top_k=top_k)
                course_filter = None if course_choice == "All courses" else course_choice
                result = qa.answer(question, course_filter=course_filter)
                st.session_state.history.append((question, result))
            except Exception as e:
                st.error(f"Error: {e}")

for q, result in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(result["answer"])
        if result["sources"]:
            with st.expander("📖 Sources"):
                for s in result["sources"]:
                    st.markdown(f"- **{s['source']}** ({s['course']}) — relevance: {s['score']}")
