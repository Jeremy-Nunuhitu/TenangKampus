"""Lightweight local RAG retriever over markdown/text knowledge base files."""

import os
from pathlib import Path
import threading

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_KB_DIR = DATA_DIR / "knowledge_base"


class KnowledgeBaseRAG:
    """TF-IDF retriever over local markdown knowledge base documents."""

    # shortcut: TF-IDF lexical retrieval over local markdown (fast & <20 MB RAM on Streamlit Cloud);
    # upgrade to dense vector embeddings if the knowledge base exceeds ~100 documents or needs synonym-heavy retrieval.
    def __init__(self, kb_dir: Path = DEFAULT_KB_DIR, chunk_size: int = 700, chunk_overlap: int = 100):
        self.kb_dir = Path(kb_dir)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n## ", "\n### ", "\n\n", "\n", " "],
        )
        self.chunks: list[dict] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        if not self.kb_dir.exists():
            return

        resolved = self.kb_dir.resolve()
        # Use extended-length path prefix on Windows so >260-char filenames in subfolders are not skipped.
        scan_root = Path(f"\\\\?\\{resolved}") if os.name == "nt" and not str(resolved).startswith("\\\\?\\") else resolved
        files = sorted(
            [*scan_root.rglob("*.md"), *scan_root.rglob("*.txt")],
            key=lambda p: p.name.lower(),
        )
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if not text:
                continue
            for idx, chunk in enumerate(self.splitter.split_text(text)):
                self.chunks.append({"source": path.name, "chunk_id": idx, "content": chunk.strip()})

        if not self.chunks:
            return

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c["content"] for c in self.chunks])

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top-k relevant knowledge base chunks for the query."""
        if not query or not query.strip() or self.vectorizer is None or self.matrix is None:
            return []

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        ranked_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            item = self.chunks[int(idx)]
            results.append(
                {
                    "source": item["source"],
                    "score": round(score, 4),
                    "content": item["content"],
                }
            )
        return results


_RAG_LOCK = threading.Lock()
_RAG_CACHE: dict[str, KnowledgeBaseRAG] = {}


def get_rag_retriever(kb_dir: str = str(DEFAULT_KB_DIR)) -> KnowledgeBaseRAG:
    """Thread-safe cached retriever so documents are indexed once per process across concurrent users."""
    key = str(Path(kb_dir).resolve())
    cached = _RAG_CACHE.get(key)
    if cached is not None:
        return cached
    with _RAG_LOCK:
        cached = _RAG_CACHE.get(key)
        if cached is None:
            cached = KnowledgeBaseRAG(kb_dir=Path(kb_dir))
            _RAG_CACHE[key] = cached
        return cached
