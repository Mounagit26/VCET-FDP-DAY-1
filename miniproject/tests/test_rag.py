"""Offline unit tests for DocMate RAG components."""

from rag.generator import build_messages
from rag.ingest import chunk_pages
from rag.retriever import HybridRetriever, _tokenize, reciprocal_rank_fusion


def test_chunk_size_and_overlap():
    text = "Sentence one is here. " * 30  # ~660 chars
    pages = [{"source": "sample.pdf", "page": 1, "text": text}]
    chunks = chunk_pages(pages, size=200, overlap=40)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= 200

    # Verify overlap between consecutive chunks
    first_tail = chunks[0]["text"][-20:]
    assert first_tail in chunks[1]["text"]


def test_chunk_metadata():
    pages = [
        {"source": "a.pdf", "page": 1, "text": "Hello world."},
        {"source": "b.pdf", "page": 3, "text": "Second page."},
    ]
    chunks = chunk_pages(pages, size=800, overlap=120)

    assert len(chunks) == 2
    assert chunks[0] == {"id": 0, "source": "a.pdf", "page": 1, "text": "Hello world."}
    assert chunks[1] == {"id": 1, "source": "b.pdf", "page": 3, "text": "Second page."}


def test_tokenizer():
    tokens = _tokenize("Hello, World! Rs. 400 per-course.")
    assert tokens == ["hello", "world", "rs", "400", "per", "course"]


def test_reciprocal_rank_fusion_ordering():
    vec_results = [(2, 0.9), (0, 0.8), (1, 0.7)]
    kw_results = [(0, 5.0), (2, 4.0), (3, 1.0)]

    scores = reciprocal_rank_fusion(vec_results, kw_results, rrf_k=60)
    ranked = sorted(scores, key=lambda cid: scores[cid], reverse=True)

    # Both 0 and 2 appear at ranks (1, 2) and (2, 1), so they tie at the top above 1 and 3
    assert set(ranked[:2]) == {0, 2}
    assert scores[0] == scores[2]
    assert scores[0] > scores[1]
    assert scores[0] > scores[3]


def test_build_messages_numbers_sources_with_file_and_page():
    chunks = [
        {"source": "syllabus.pdf", "page": 2, "text": "Attendance is 80%."},
        {"source": "fees.pdf", "page": 5, "text": "Fee is Rs. 400."},
    ]
    messages = build_messages("What is the fee?", chunks)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    user_msg = messages[1]["content"]
    assert "[1] (syllabus.pdf, p. 2):" in user_msg
    assert "[2] (fees.pdf, p. 5):" in user_msg
    assert "Question: What is the fee?" in user_msg


def test_search_source_filter():
    ret = HybridRetriever.__new__(HybridRetriever)
    ret.chunks = [
        {"id": 0, "source": "a.pdf", "page": 1, "text": "Alpha"},
        {"id": 1, "source": "b.pdf", "page": 1, "text": "Beta"},
        {"id": 2, "source": "a.pdf", "page": 2, "text": "Gamma"},
    ]
    ret.vector_search = lambda q, k: [(1, 0.95), (0, 0.85), (2, 0.75)]
    ret.keyword_search = lambda q, k: [(1, 3.0), (2, 2.0), (0, 1.0)]

    filtered = ret.search("query", k=2, source_filter="a.pdf")
    assert len(filtered) == 2
    assert all(item["source"] == "a.pdf" for item in filtered)
