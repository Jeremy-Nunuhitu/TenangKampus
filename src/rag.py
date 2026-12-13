"""Local RAG retriever with FAISS + fastembed ONNX (multilingual) and TF-IDF fallback."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading

from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import faiss
except ImportError:  # pragma: no cover - optional fallback when faiss-cpu is absent
    faiss = None

try:
    from fastembed import TextEmbedding
except ImportError:  # pragma: no cover - optional fallback when fastembed is absent
    TextEmbedding = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_KB_DIR = DATA_DIR / "knowledge_base"
DEFAULT_CHUNKS_PATH = DATA_DIR / "kb_chunks.jsonl"
DEFAULT_FAISS_DIR = DATA_DIR / "faiss_index"
DEFAULT_FAISS_INDEX_PATH = DEFAULT_FAISS_DIR / "kb.faiss"
DEFAULT_FAISS_META_PATH = DEFAULT_FAISS_DIR / "index_meta.json"
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_EMBED_DIM = 384
DEFAULT_FASTEMBED_CACHE = Path.home() / ".cache" / "fastembed"
HYBRID_DENSE_WEIGHT = 0.55
HYBRID_SPARSE_WEIGHT = 0.90

_FASTEMBED_LOCK = threading.Lock()
_FASTEMBED_MODELS: dict[tuple[str, str], object] = {}


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return L2-normalized contiguous float32 row vectors for cosine IndexFlatIP."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def file_sha256(path: Path) -> str:
    """Return SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class FastEmbedder:
    """In-process ONNX multilingual embedding client using fastembed."""

    def __init__(
        self,
        model: str = DEFAULT_EMBED_MODEL,
        cache_dir: Path | str | None = None,
    ):
        self.model = (model or DEFAULT_EMBED_MODEL).strip()
        raw_cache = str(cache_dir or os.getenv("FASTEMBED_CACHE_PATH") or DEFAULT_FASTEMBED_CACHE)
        self.cache_dir = str(Path(raw_cache).expanduser())

    def is_available(self) -> bool:
        return TextEmbedding is not None

    def _get_model(self):
        if TextEmbedding is None:
            raise ImportError("fastembed is not installed")
        cache_key = (self.model, self.cache_dir)
        cached = _FASTEMBED_MODELS.get(cache_key)
        if cached is not None:
            return cached
        with _FASTEMBED_LOCK:
            cached = _FASTEMBED_MODELS.get(cache_key)
            if cached is None:
                Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                cached = TextEmbedding(model_name=self.model, cache_dir=self.cache_dir)
                _FASTEMBED_MODELS[cache_key] = cached
            return cached

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = list(model.passage_embed(texts, batch_size=batch_size))
        return l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        model = self._get_model()
        vectors = list(model.query_embed([query.strip()]))
        return l2_normalize(np.asarray(vectors[0], dtype=np.float32))


class KnowledgeBaseRAG:
    """Hybrid FAISS semantic retriever with automatic TF-IDF fallback."""

    def __init__(
        self,
        kb_dir: Path = DEFAULT_KB_DIR,
        chunk_size: int = 900,
        chunk_overlap: int = 150,
        chunks_path: Path | None = None,
        faiss_dir: Path | None = None,
        use_faiss: bool = True,
    ):
        self.kb_dir = Path(kb_dir)
        self.chunks_path = Path(chunks_path) if chunks_path is not None else None
        self.faiss_dir = Path(faiss_dir) if faiss_dir is not None else None
        self.use_faiss = bool(use_faiss)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n# ", "\n## ", "\n### ", "\n#### ", "\n##### ", "\n###### ", "\n\n", "\n", " "],
        )
        self.chunks: list[dict] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.faiss_index = None
        self.faiss_meta: dict = {}
        self.embedder: FastEmbedder | None = None
        self._load_and_index()

    @property
    def active_backend(self) -> str:
        if self.faiss_index is not None and self.embedder is not None and self.embedder.is_available():
            return "faiss"
        return "tfidf"

    def _resolve_chunks_file(self) -> Path | None:
        if self.chunks_path is not None:
            return self.chunks_path if self.chunks_path.exists() else None
        if self.kb_dir.resolve() == DEFAULT_KB_DIR.resolve() and DEFAULT_CHUNKS_PATH.exists():
            return DEFAULT_CHUNKS_PATH
        return None

    def _resolve_faiss_dir(self) -> Path | None:
        if self.faiss_dir is not None:
            return self.faiss_dir
        if self.kb_dir.resolve() == DEFAULT_KB_DIR.resolve():
            return DEFAULT_FAISS_DIR
        return None

    def _try_load_faiss(self, chunks_file: Path | None) -> None:
        if not self.use_faiss or faiss is None or chunks_file is None:
            return
        target_dir = self._resolve_faiss_dir()
        if target_dir is None:
            return
        index_path = target_dir / "kb.faiss"
        meta_path = target_dir / "index_meta.json"
        if not (index_path.exists() and meta_path.exists()):
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("provider") != "fastembed":
                return
            if meta.get("chunks_sha256") != file_sha256(chunks_file):
                return
            index = faiss.read_index(str(index_path))
            dim = int(meta.get("dimension", DEFAULT_EMBED_DIM))
            if index.ntotal != len(self.chunks) or index.d != dim:
                return
            self.faiss_index = index
            self.faiss_meta = meta
            self.embedder = FastEmbedder(model=str(meta.get("model") or DEFAULT_EMBED_MODEL))
        except Exception:
            self.faiss_index = None
            self.faiss_meta = {}
            self.embedder = None

    def _load_and_index(self) -> None:
        index_texts: list[str] = []
        chunks_file = self._resolve_chunks_file()

        if chunks_file is not None:
            for line in chunks_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                content = str(rec.get("content", "")).strip()
                if not content:
                    continue
                lang = str(rec.get("language", ""))
                topics = rec.get("topics_id") or []
                search_text = (
                    f"{content}\nTopik: {', '.join(topics)}"
                    if lang == "en" and topics
                    else content
                )
                self.chunks.append(
                    {
                        "source": str(rec.get("source_file", "")),
                        "chunk_id": rec.get("chunk_id", len(self.chunks)),
                        "section_path": str(rec.get("section_path", "")),
                        "doc_type": str(rec.get("doc_type", "")),
                        "language": lang,
                        "content": content,
                    }
                )
                index_texts.append(search_text)
        elif self.kb_dir.exists():
            resolved = self.kb_dir.resolve()
            # Use extended-length path prefix on Windows so >260-char filenames in subfolders are not skipped.
            scan_root = (
                Path(f"\\\\?\\{resolved}")
                if os.name == "nt" and not str(resolved).startswith("\\\\?\\")
                else resolved
            )
            files = sorted(
                [*scan_root.rglob("*.md"), *scan_root.rglob("*.txt")],
                key=lambda p: p.name.lower(),
            )
            for path in files:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
                if not text:
                    continue
                for idx, chunk in enumerate(self.splitter.split_text(text)):
                    cleaned = chunk.strip()
                    self.chunks.append(
                        {
                            "source": path.name,
                            "chunk_id": idx,
                            "section_path": "",
                            "doc_type": "",
                            "language": "",
                            "content": cleaned,
                        }
                    )
                    index_texts.append(cleaned)

        if not self.chunks:
            return

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(index_texts)
        self._try_load_faiss(chunks_file)

    def _search_faiss(self, query: str, top_k: int) -> list[dict] | None:
        if self.faiss_index is None or self.embedder is None or not self.embedder.is_available():
            return None
        try:
            q_vec = self.embedder.embed_query(query)
            d_scores_arr, d_idx_arr = self.faiss_index.search(q_vec, len(self.chunks))
        except Exception:
            return None

        dense = np.zeros(len(self.chunks), dtype=np.float32)
        for score_raw, idx_raw in zip(d_scores_arr[0], d_idx_arr[0]):
            idx = int(idx_raw)
            if 0 <= idx < len(self.chunks) and score_raw > 0.0:
                dense[idx] = float(score_raw)

        if self.vectorizer is not None and self.matrix is not None:
            sparse = cosine_similarity(self.vectorizer.transform([query]), self.matrix).flatten().astype(np.float32)
            combined = np.minimum(1.0, HYBRID_DENSE_WEIGHT * dense + HYBRID_SPARSE_WEIGHT * sparse)
        else:
            combined = dense

        ranked_indices = combined.argsort()[::-1][:top_k]
        results: list[dict] = []
        for idx_raw in ranked_indices:
            idx = int(idx_raw)
            score = float(combined[idx])
            if score <= 0.0:
                continue
            item = self.chunks[idx]
            results.append(
                {
                    "source": item["source"],
                    "score": round(score, 4),
                    "content": item["content"],
                    "section_path": item.get("section_path", ""),
                    "doc_type": item.get("doc_type", ""),
                    "backend": "faiss",
                }
            )
        return results

    def _search_tfidf(self, query: str, top_k: int) -> list[dict]:
        if self.vectorizer is None or self.matrix is None:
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
                    "section_path": item.get("section_path", ""),
                    "doc_type": item.get("doc_type", ""),
                    "backend": "tfidf",
                }
            )
        return results

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top-k relevant knowledge base chunks using FAISS with TF-IDF fallback."""
        if not query or not query.strip() or not self.chunks:
            return []

        faiss_hits = self._search_faiss(query, top_k)
        if faiss_hits is not None:
            return faiss_hits
        return self._search_tfidf(query, top_k)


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
