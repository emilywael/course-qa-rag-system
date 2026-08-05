"""
chunker.py
----------
Cleans raw extracted text and splits it into overlapping chunks suitable
for embedding. Each chunk keeps a reference to its source file and course
so we can do source attribution later when answering questions.
"""

import re


def clean_text(text: str) -> str:
    """Basic cleaning: normalize whitespace, drop empty lines/noise."""
    text = text.replace("\r", " ")
    text = re.sub(r"\n{2,}", "\n", text)       # collapse multiple newlines
    text = re.sub(r"[ \t]{2,}", " ", text)     # collapse multiple spaces
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]  # drop empty lines
    return "\n".join(lines)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """
    Splits text into overlapping chunks by character count.
    chunk_size=800 / overlap=150 is a good default for course material:
    big enough to keep context, small enough for precise retrieval.
    """
    words = text.split(" ")
    chunks = []
    current_chunk = []
    current_len = 0

    for word in words:
        current_chunk.append(word)
        current_len += len(word) + 1
        if current_len >= chunk_size:
            chunk_str = " ".join(current_chunk)
            chunks.append(chunk_str)
            # keep the last `overlap` characters worth of words for context continuity
            overlap_words = chunk_str[-overlap:].split(" ")[1:]
            current_chunk = overlap_words
            current_len = sum(len(w) + 1 for w in overlap_words)

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return [c.strip() for c in chunks if c.strip()]


def process_documents(documents: list[dict], chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    """
    Takes documents from loaders.load_course_materials() and returns
    a flat list of chunk dicts: {"text", "source", "course", "chunk_id"}
    """
    all_chunks = []
    for doc in documents:
        cleaned = clean_text(doc["text"])
        chunks = chunk_text(cleaned, chunk_size, overlap)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": doc["source"],
                "course": doc["course"],
                "chunk_id": f"{doc['source']}_{i}",
            })
    return all_chunks


if __name__ == "__main__":
    from loaders import load_course_materials

    docs = load_course_materials("data")
    chunks = process_documents(docs)
    print(f"Created {len(chunks)} chunks from {len(docs)} documents")
    print("\nSample chunk:")
    print(chunks[0])
