"""In-memory vector store. TF-IDF by default; API embeddings if EMBEDDING_MODEL is set."""
import math
import re
from collections import Counter

from .chunking import Chunk

STOPWORDS = set("""a an and any are as at be been by can do does for from has have how i in is it its
may must of on or should that the their there this to was what when which who why will with within
patient member synthetic note please tell me about our""".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())
    # Very light plural stemming keeps "signatures" and "signature" together.
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOPWORDS]


def cosine(a: dict, b: dict) -> float:
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


class VectorStore:
    def __init__(self, chunks: list[Chunk], embedder=None):
        self.chunks, self.embedder = chunks, embedder
        docs = [Counter(tokenize(c.searchable)) for c in chunks]
        df = Counter(term for d in docs for term in d)
        self.idf = {t: math.log((1 + len(docs)) / (1 + n)) + 1 for t, n in df.items()}
        self.unknown_idf = math.log(1 + len(docs)) + 1
        if embedder:
            self.vectors = [dict(enumerate(v)) for v in embedder([c.searchable for c in chunks])]
        else:
            self.vectors = [self._tfidf(d) for d in docs]

    def _tfidf(self, counts: Counter) -> dict:
        return {t: n * self.idf.get(t, self.unknown_idf) for t, n in counts.items()}

    def coverage(self, query: str, text: str) -> float:
        """IDF-weighted share of query terms present in text (0..1)."""
        q, found = set(tokenize(query)), set(tokenize(text))
        total = sum(self.idf.get(t, self.unknown_idf) for t in q)
        return sum(self.idf.get(t, self.unknown_idf) for t in q & found) / total if total else 0.0

    def search(self, query: str, top_k: int, min_score: float) -> list[tuple[Chunk, float]]:
        if not tokenize(query):
            return []
        if self.embedder:
            qv = dict(enumerate(self.embedder([query])[0]))
        else:
            qv = self._tfidf(Counter(tokenize(query)))
        scored = sorted(((c, cosine(qv, v)) for c, v in zip(self.chunks, self.vectors)),
                        key=lambda pair: pair[1], reverse=True)
        hits = [(c, s) for c, s in scored[:top_k] if s >= min_score]
        # Drop the weak tail: only chunks reasonably close to the best match are relevant.
        return [(c, s) for c, s in hits if s >= 0.35 * hits[0][1]]
