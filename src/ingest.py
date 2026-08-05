"""
ingest.py
---------
Run this script whenever you add/change course materials.
It extracts -> cleans -> chunks -> embeds -> stores everything in the vector DB.

Usage:
    python src/ingest.py
"""

from loaders import load_course_materials
from chunker import process_documents
from vector_store import build_vector_store

DATA_DIR = "data"
PERSIST_DIR = "vectorstore"


def main():
    print("Step 1/3: Loading course materials (PDF, DOCX, CSV, TXT)...")
    documents = load_course_materials(DATA_DIR)
    print(f"  -> Loaded {len(documents)} files")

    print("Step 2/3: Cleaning and chunking text...")
    chunks = process_documents(documents)
    print(f"  -> Created {len(chunks)} chunks")

    print("Step 3/3: Generating embeddings and building vector store...")
    build_vector_store(chunks, persist_dir=PERSIST_DIR)

    print("\nDone! Knowledge base is ready. Run the app with:")
    print("  streamlit run app.py")


if __name__ == "__main__":
    main()
