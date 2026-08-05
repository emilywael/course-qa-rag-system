"""
retriever.py
------------
Wraps the vector store to retrieve the top-k most relevant chunks
for a given question, optionally filtered by course.
"""

from vector_store import load_vector_store


class Retriever:
    def __init__(self, persist_dir: str = "vectorstore", top_k: int = 4):
        self.collection = load_vector_store(persist_dir)
        self.top_k = top_k

    def retrieve(self, query: str, course_filter: str | None = None) -> list[dict]:
        """
        Returns a list of {"text", "source", "course", "score"} for the
        most relevant chunks to `query`. If course_filter is given, only
        searches within that course.
        """
        where = {"course": course_filter} if course_filter else None

        results = self.collection.query(
            query_texts=[query],
            n_results=self.top_k,
            where=where,
        )

        retrieved = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for text, meta, dist in zip(docs, metas, distances):
            retrieved.append({
                "text": text,
                "source": meta.get("source"),
                "course": meta.get("course"),
                # convert cosine distance -> similarity score (0-1, higher = better)
                "score": round(1 - dist, 3),
            })

        return retrieved


if __name__ == "__main__":
    r = Retriever(top_k=3)
    results = r.retrieve("What is Big O notation?")
    for res in results:
        print(f"[{res['score']}] ({res['course']}/{res['source']})")
        print(res["text"][:150], "...\n")
