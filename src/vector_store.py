"""
vector_store.py
----------------
Handles embedding generation and storage/retrieval using ChromaDB
(a lightweight local vector database — no external service needed).

Embeddings: sentence-transformers "all-MiniLM-L6-v2" (fast, free, runs locally,
384-dim, great quality/speed trade-off for course-material-sized corpora).
"""

import chromadb
from chromadb.utils import embedding_functions

COLLECTION_NAME = "course_materials"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_chroma_client(persist_dir: str = "vectorstore"):
    return chromadb.PersistentClient(path=persist_dir)


def get_embedding_function():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )


def build_vector_store(chunks: list[dict], persist_dir: str = "vectorstore"):
    """
    Embeds all chunks and stores them in a persistent Chroma collection.
    Re-creates the collection each time it's called (fresh build).
    """
    client = get_chroma_client(persist_dir)
    embedding_fn = get_embedding_function()

    # Fresh start: drop existing collection if present
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [{"source": c["source"], "course": c["course"]} for c in chunks]

    # Chroma recommends batching for large corpora; fine in one call for course-sized data
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        collection.add(
            ids=ids[i:i + batch_size],
            documents=documents[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
        )

    print(f"Stored {len(chunks)} chunks in vector store at '{persist_dir}'")
    return collection


def load_vector_store(persist_dir: str = "vectorstore"):
    """Loads an already-built collection (used by the app at query time)."""
    client = get_chroma_client(persist_dir)
    embedding_fn = get_embedding_function()
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)


if __name__ == "__main__":
    from loaders import load_course_materials
    from chunker import process_documents

    docs = load_course_materials("data")
    chunks = process_documents(docs)
    build_vector_store(chunks)
