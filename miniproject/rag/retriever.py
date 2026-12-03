"""Hybrid retriever combining FAISS vector search and BM25 keyword search via RRF."""

import argparse
import json
import re
from pathlib import Path

import faiss
from rank_bm25 import BM25Okapi

from rag.config import INDEX_DIR, TOP_K
from rag.indexer import embed


def _tokenize(text: str) -> list[str]:
    """Lowercase and split text into alphanumeric word tokens."""
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    vec_results: list[tuple[int, float]],
    kw_results: list[tuple[int, float]],
    rrf_k: int = 60,
) -> dict[int, float]:
    """Combine vector and keyword ranked lists using Reciprocal Rank Fusion."""
    rrf_scores: dict[int, float] = {}
    for rank, (cid, _) in enumerate(vec_results, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (cid, _) in enumerate(kw_results, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    return rrf_scores


class HybridRetriever:
    """Combines dense FAISS search and sparse BM25 search using Reciprocal Rank Fusion."""

    def __init__(self, index_dir: str | Path = INDEX_DIR) -> None:
        idx_path = Path(index_dir)
        self.index = faiss.read_index(str(idx_path / "faiss.index"))
        with open(idx_path / "chunks.json", "r", encoding="utf-8") as f:
            self.chunks: list[dict] = json.load(f)

        tokenized_corpus = [_tokenize(chunk["text"]) for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def vector_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return top-k (chunk_id, cosine_similarity) pairs from FAISS."""
        if not self.chunks:
            return []
        top_k = min(k, len(self.chunks))
        q_vec = embed([query])
        scores, indices = self.index.search(q_vec, top_k)
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx != -1
        ]

    def keyword_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return top-k (chunk_id, bm25_score) pairs from BM25Okapi."""
        if not self.chunks:
            return []
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(int(idx), float(scores[idx])) for idx in ranked_indices]

    def search(
        self,
        query: str,
        k: int = TOP_K,
        source_filter: str | None = None,
    ) -> list[dict]:
        """Combine 3*k vector and keyword candidates with RRF (k=60) and return top k."""
        n_candidates = 3 * k
        vec_results = self.vector_search(query, n_candidates)
        kw_results = self.keyword_search(query, n_candidates)

        rrf_scores = reciprocal_rank_fusion(vec_results, kw_results)
        sim_scores: dict[int, float] = {cid: sim for cid, sim in vec_results}

        sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
        if source_filter:
            sorted_ids = [
                cid for cid in sorted_ids if self.chunks[cid]["source"] == source_filter
            ]
        sorted_ids = sorted_ids[:k]

        results: list[dict] = []
        for cid in sorted_ids:
            chunk = self.chunks[cid]
            results.append({
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
                "rrf_score": rrf_scores[cid],
                "similarity": sim_scores.get(cid, 0.0),
            })
        return results


def _print_chunk_line(rank: int, chunk: dict, score_label: str, score: float) -> None:
    snippet = chunk["text"][:80].replace("\n", " ")
    print(f"  {rank}. [{chunk['source']} p.{chunk['page']}] {score_label}={score:.4f} | {snippet}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query DocMate hybrid retriever.")
    parser.add_argument("question", type=str, help="Question to search for")
    parser.add_argument("--compare", action="store_true", help="Also show vector-only and keyword-only top 3")
    args = parser.parse_args()

    retriever = HybridRetriever()
    print(f"Hybrid results for: {args.question!r}")
    for i, res in enumerate(retriever.search(args.question), start=1):
        _print_chunk_line(i, res, "sim", res["similarity"])

    if args.compare:
        print("\nVector-only top 3:")
        for i, (cid, sim) in enumerate(retriever.vector_search(args.question, 3), start=1):
            _print_chunk_line(i, retriever.chunks[cid], "sim", sim)

        print("\nKeyword-only top 3:")
        for i, (cid, bm25_score) in enumerate(retriever.keyword_search(args.question, 3), start=1):
            _print_chunk_line(i, retriever.chunks[cid], "bm25", bm25_score)
