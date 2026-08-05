"""
qa_chain.py
-----------
Connects the retriever to an LLM (Claude via Anthropic API) to generate
answers grounded ONLY in retrieved course material, with source attribution.
"""

import os
from anthropic import Anthropic
from retriever import Retriever

MODEL_NAME = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are a helpful teaching assistant that answers student questions
using ONLY the provided course material excerpts below. Follow these rules strictly:

1. Answer only using information found in the provided context.
2. If the context does not contain enough information to answer, say clearly:
   "I couldn't find this in the course materials." Do not make up information.
3. Keep answers clear, well-structured, and student-friendly.
4. At the end of your answer, list the sources you used in this format:
   Sources: [source_file (course_name)]
"""


class QAChain:
    def __init__(self, api_key: str | None = None, top_k: int = 4):
        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.retriever = Retriever(top_k=top_k)

    def _build_context(self, retrieved_chunks: list[dict]) -> str:
        blocks = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            blocks.append(
                f"[Excerpt {i}] (Source: {chunk['source']} | Course: {chunk['course']})\n{chunk['text']}"
            )
        return "\n\n".join(blocks)

    def answer(self, question: str, course_filter: str | None = None) -> dict:
        retrieved = self.retriever.retrieve(question, course_filter=course_filter)

        if not retrieved:
            return {
                "answer": "I couldn't find this in the course materials.",
                "sources": [],
            }

        context = self._build_context(retrieved)

        user_message = f"""Course material excerpts:

{context}

---
Student question: {question}
"""

        response = self.client.messages.create(
            model=MODEL_NAME,
            max_tokens=800,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        answer_text = "".join(
            block.text for block in response.content if block.type == "text"
        )

        # de-duplicate sources for a clean citation list
        seen = set()
        sources = []
        for chunk in retrieved:
            key = (chunk["source"], chunk["course"])
            if key not in seen:
                seen.add(key)
                sources.append({"source": chunk["source"], "course": chunk["course"], "score": chunk["score"]})

        return {"answer": answer_text, "sources": sources}


if __name__ == "__main__":
    qa = QAChain()
    result = qa.answer("What is the difference between a stack and a queue?")
    print("ANSWER:\n", result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"  - {s['source']} ({s['course']}) score={s['score']}")
