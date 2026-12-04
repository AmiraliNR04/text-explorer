"""In-memory vector store with cosine similarity search."""

import math
from dataclasses import dataclass, field


@dataclass
class Document:
    id: int
    text: str
    vector: list[float]
    metadata: dict = field(default_factory=dict)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors. Range: [-1, 1]."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """Simple in-memory store. For production, use Chroma/FAISS/Pinecone."""

    def __init__(self):
        self.documents: list[Document] = []
        self._next_id = 0

    def add(self, text: str, vector: list[float], metadata: dict = None) -> int:
        """Add a document. Returns its id."""
        doc_id = self._next_id
        self._next_id += 1
        self.documents.append(Document(
            id=doc_id,
            text=text,
            vector=vector,
            metadata=metadata or {},
        ))
        return doc_id

    def search(self, query_vector: list[float], top_k: int = 5) -> list[tuple[Document, float]]:
        """Return top_k most similar documents, with scores."""
        if not self.documents:
            return []
        scored = [
            (doc, cosine_similarity(query_vector, doc.vector))
            for doc in self.documents
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self.documents)