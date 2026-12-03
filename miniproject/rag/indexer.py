"""Embedding generation and FAISS index building for DocMate."""

import json
import time
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding

from rag.config import DOCS_DIR, EMBED_MODEL, INDEX_DIR
from rag.ingest import chunk_pages, load_pdfs

_EMBED_MODEL: TextEmbedding | None = None


def get_embed_model() -> TextEmbedding:
    """Load and cache the FastEmbed model so it is initialized only once."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = TextEmbedding(model_name=EMBED_MODEL)
    return _EMBED_MODEL


def embed(texts: list[str]) -> np.ndarray:
    """Embed texts and return a float32 numpy array of L2-normalised vectors."""
    model = get_embed_model()
    vectors = np.array(list(model.embed(texts)), dtype=np.float32)

    # Normalise vectors to unit length (L2 norm = 1) so that inner product
    # in FAISS IndexFlatIP equals cosine similarity.
    faiss.normalize_L2(vectors)
    return vectors


def build_index(docs_dir: str | Path, index_dir: str | Path) -> tuple[int, int]:
    """Load PDFs, chunk text, embed chunks, and persist FAISS index and metadata."""
    pages = load_pdfs(docs_dir)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(f"No extractable text found in '{docs_dir}'.")

    texts = [chunk["text"] for chunk in chunks]
    vectors = embed(texts)
    dim = vectors.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out_dir / "faiss.index"))
    with open(out_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return len(chunks), dim


if __name__ == "__main__":
    start = time.perf_counter()
    num_chunks, dim = build_index(DOCS_DIR, INDEX_DIR)
    elapsed = time.perf_counter() - start
    print(f"Indexed {num_chunks} chunks, dimension {dim}, in {elapsed:.2f}s")
