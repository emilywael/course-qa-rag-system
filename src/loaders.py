"""
loaders.py
----------
Handles extraction of raw text from different file types (PDF, DOCX, CSV, TXT).
Each loader returns a list of dicts: {"text": str, "source": str}
so we always know which file (and course) a piece of content came from.
"""

import os
import csv
from pathlib import Path

from pypdf import PdfReader
from docx import Document


def load_txt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_pdf(filepath: str) -> str:
    reader = PdfReader(filepath)
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text_parts.append(page_text)
    return "\n".join(text_parts)


def load_docx(filepath: str) -> str:
    doc = Document(filepath)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def load_csv(filepath: str) -> str:
    """
    Converts each CSV row into a readable sentence-like block so it chunks
    and embeds well (raw CSV rows are bad for semantic search).
    """
    rows_text = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parts = [f"{key}: {value}" for key, value in row.items() if value]
            rows_text.append(" | ".join(parts))
    return "\n".join(rows_text)


LOADER_MAP = {
    ".txt": load_txt,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
}


def load_course_materials(data_dir: str) -> list[dict]:
    """
    Walks data_dir/courses/<course_name>/* and extracts text from every
    supported file. Returns a list of {"text", "source", "course"} dicts,
    ONE ENTRY PER FILE (chunking happens separately in chunker.py).
    """
    documents = []
    courses_path = Path(data_dir) / "courses"

    for course_folder in sorted(courses_path.iterdir()):
        if not course_folder.is_dir():
            continue
        course_name = course_folder.name

        for file_path in sorted(course_folder.iterdir()):
            ext = file_path.suffix.lower()
            loader = LOADER_MAP.get(ext)
            if not loader:
                continue  # skip unsupported file types

            try:
                text = loader(str(file_path))
            except Exception as e:
                print(f"[WARN] Failed to load {file_path}: {e}")
                continue

            if text.strip():
                documents.append({
                    "text": text,
                    "source": file_path.name,
                    "course": course_name,
                })

    return documents


if __name__ == "__main__":
    docs = load_course_materials("data")
    print(f"Loaded {len(docs)} documents:")
    for d in docs:
        print(f"  - [{d['course']}] {d['source']} ({len(d['text'])} chars)")
