"""RAG pipeline: chunk → embed → retrieve → LLM."""

from dataclasses import dataclass

from chunker import chunk_text, Chunk
from embedder import get_embedder, EmbedError
from llm import get_provider, LLMError
from vector_store import VectorStore, Document


@dataclass
class RetrievedChunk:
    text: str
    score: float
    start: int
    end: int


RAG_SYSTEM = """You are a strict question-answering assistant.
Rules:
- You MUST answer ONLY using the provided context.
- If the context does not contain the answer, respond EXACTLY: "I don't have enough information."
- Do NOT use any outside knowledge.
- Do NOT make up information.
- Always answer in the SAME language as the question.
- Be concise (max 3 sentences)."""


class RAG:
    """Retrieval-Augmented Generation pipeline."""

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.embedder = get_embedder()
        self.llm = get_provider()
        self.store = VectorStore()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._ingested = False

    def ingest(self, text: str) -> int:
        """Chunk, embed, and store text. Returns number of chunks."""
        chunks: list[Chunk] = chunk_text(text, self.chunk_size, self.overlap)
        if not chunks:
            raise ValueError("no chunks produced — empty text?")

        for chunk in chunks:
            emb = self.embedder.embed(chunk.text)
            self.store.add(
                text=chunk.text,
                vector=emb.vector,
                metadata={"start": chunk.start, "end": chunk.end, "index": chunk.index},
            )
        self._ingested = True
        return len(chunks)

    def retrieve(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Embed question, find top-k chunks."""
        if not self._ingested:
            raise RuntimeError("call ingest() before retrieve()")
        q_emb = self.embedder.embed(question)
        results = self.store.search(q_emb.vector, top_k=top_k)
        return [
            RetrievedChunk(
                text=doc.text,
                score=score,
                start=doc.metadata.get("start", 0),
                end=doc.metadata.get("end", 0),
            )
            for doc, score in results
        ]

    def ask(self, question: str, top_k: int = 3) -> dict:
        """Full RAG: retrieve, build prompt, ask LLM."""
        retrieved = self.retrieve(question, top_k=top_k)
        if not retrieved:
            return {
                "answer": "I don't have enough information.",
                "sources": [],
            }

        context = "\n\n---\n\n".join(
            f"[Chunk {i + 1}, score {r.score:.2f}]\n{r.text}"
            for i, r in enumerate(retrieved)
        )

        prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't have enough information."

Context:
{context}

Question: {question}"""

        try:
            response = self.llm.complete(prompt=prompt, system=RAG_SYSTEM)
        except LLMError as e:
            raise LLMError(f"RAG ask failed: {e}") from e

        return {
            "answer": response.text.strip(),
            "sources": [
                {"chunk": i + 1, "score": round(r.score, 3),
                 "start": r.start, "end": r.end, "preview": r.text[:100]}
                for i, r in enumerate(retrieved)
            ],
            "tokens_in": response.tokens_in,
            "tokens_out": response.tokens_out,
        }