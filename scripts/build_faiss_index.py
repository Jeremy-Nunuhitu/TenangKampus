"""Build a persistent, resumable FAISS cosine-similarity index over data/kb_chunks.jsonl via fastembed ONNX."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag import (  # noqa: E402
    DEFAULT_CHUNKS_PATH,
    DEFAULT_EMBED_MODEL,
    DEFAULT_FAISS_DIR,
    FastEmbedder,
    file_sha256,
)


def _save_checkpoint(
    out_dir: Path,
    vectors: np.ndarray,
    chunks_sha: str,
    model: str,
    dim: int,
    total: int,
    completed: int,
) -> None:
    ckpt_vec_path = out_dir / "vectors_ckpt.npy"
    ckpt_vec_tmp = out_dir / "vectors_ckpt_tmp.npy"
    ckpt_meta_path = out_dir / "ckpt_meta.json"
    ckpt_meta_tmp = out_dir / "ckpt_meta_tmp.json"

    with ckpt_vec_tmp.open("wb") as fh:
        np.save(fh, vectors)
    os.replace(ckpt_vec_tmp, ckpt_vec_path)

    meta = {
        "provider": "fastembed",
        "chunks_sha256": chunks_sha,
        "model": model,
        "dimension": dim,
        "total": total,
        "completed": completed,
    }
    ckpt_meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(ckpt_meta_tmp, ckpt_meta_path)


def _load_checkpoint(
    out_dir: Path,
    chunks_sha: str,
    model: str,
    total: int,
) -> tuple[np.ndarray | None, int]:
    ckpt_vec_path = out_dir / "vectors_ckpt.npy"
    ckpt_meta_path = out_dir / "ckpt_meta.json"
    if not (ckpt_vec_path.exists() and ckpt_meta_path.exists()):
        return None, 0
    try:
        meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("provider") != "fastembed"
            or meta.get("chunks_sha256") != chunks_sha
            or meta.get("model") != model
            or int(meta.get("total", -1)) != total
        ):
            return None, 0
        completed = int(meta.get("completed", 0))
        if completed <= 0 or completed > total:
            return None, 0
        arr = np.load(ckpt_vec_path)
        if arr.ndim != 2 or arr.shape[0] != completed or arr.shape[1] != int(meta.get("dimension", 0)):
            return None, 0
        return np.asarray(arr, dtype=np.float32), completed
    except Exception:
        return None, 0


def build_index(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    out_dir: Path = DEFAULT_FAISS_DIR,
    model: str = DEFAULT_EMBED_MODEL,
    batch_size: int = 64,
    limit: int | None = None,
    reset: bool = False,
) -> int:
    if not chunks_path.exists():
        print(f"Chunks file not found: {chunks_path}", flush=True)
        return 1

    records = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    if limit is not None and limit > 0:
        records = records[:limit]
    if not records:
        print(f"No chunk records found in: {chunks_path}", flush=True)
        return 1

    embedder = FastEmbedder(model=model)
    if not embedder.is_available():
        print("fastembed is not installed. Run: pip install fastembed", flush=True)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_sha = file_sha256(chunks_path)
    texts = [str(rec["content"]) for rec in records]
    total = len(texts)

    ckpt_vec_path = out_dir / "vectors_ckpt.npy"
    ckpt_meta_path = out_dir / "ckpt_meta.json"
    if reset:
        for p in (ckpt_vec_path, ckpt_meta_path):
            if p.exists():
                p.unlink()

    vectors_acc, completed = _load_checkpoint(out_dir, chunks_sha, embedder.model, total)
    if completed > 0 and vectors_acc is not None:
        print(f"Resuming from checkpoint: {completed}/{total} chunks", flush=True)

    t0 = time.perf_counter()
    done_this_run = 0

    for offset in range(completed, total, batch_size):
        end = min(offset + batch_size, total)
        batch_vecs = embedder.embed_documents(texts[offset:end], batch_size=batch_size)
        vectors_acc = batch_vecs if vectors_acc is None else np.vstack([vectors_acc, batch_vecs])
        completed = end
        done_this_run += end - offset
        dim = int(vectors_acc.shape[1])
        _save_checkpoint(out_dir, vectors_acc, chunks_sha, embedder.model, dim, total, completed)

        elapsed = time.perf_counter() - t0
        rate = done_this_run / max(elapsed, 1e-6)
        eta_sec = ((total - completed) / rate) if rate > 0 else 0.0
        print(
            f"[progress] {completed:4d}/{total} chunks ({completed / total * 100:5.1f}%) | "
            f"{elapsed:5.1f}s | {rate:5.1f} chunks/s | ETA {eta_sec:4.1f}s",
            flush=True,
        )

    assert vectors_acc is not None
    vectors = np.ascontiguousarray(vectors_acc, dtype=np.float32)
    dim = int(vectors.shape[1])
    if vectors.shape != (total, dim):
        raise ValueError(f"Unexpected embedding matrix shape: {vectors.shape}")
    if not np.all(np.isfinite(vectors)):
        raise ValueError("Non-finite values found in embeddings")

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    index_path = out_dir / "kb.faiss"
    meta_path = out_dir / "index_meta.json"
    faiss.write_index(index, str(index_path))

    meta = {
        "provider": "fastembed",
        "model": embedder.model,
        "dimension": dim,
        "num_chunks": total,
        "chunks_file": "data/kb_chunks.jsonl",
        "chunks_sha256": chunks_sha,
        "metric": "cosine_ip_l2",
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for p in (ckpt_vec_path, ckpt_meta_path):
        if p.exists():
            p.unlink()

    total_time = time.perf_counter() - t0
    print(
        f"\nFAISS index built: {index_path} ({index_path.stat().st_size:,} bytes), "
        f"ntotal={index.ntotal}, dim={dim}, run_time={total_time:.1f}s",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build FAISS index from data/kb_chunks.jsonl via fastembed ONNX.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="Source JSONL chunks file.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FAISS_DIR, help="Output directory for kb.faiss.")
    parser.add_argument("--model", type=str, default=DEFAULT_EMBED_MODEL, help="fastembed model name.")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size (default: 64).")
    parser.add_argument("--limit", type=int, default=None, help="Optional max chunks for smoke testing.")
    parser.add_argument("--reset", action="store_true", help="Ignore existing checkpoint and rebuild from zero.")
    args = parser.parse_args()
    return build_index(
        chunks_path=args.chunks,
        out_dir=args.out_dir,
        model=args.model,
        batch_size=args.batch_size,
        limit=args.limit,
        reset=args.reset,
    )


if __name__ == "__main__":
    raise SystemExit(main())
