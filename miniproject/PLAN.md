# DocMate Implementation Plan

DocMate is a Retrieval-Augmented Generation (RAG) web application for students to upload course PDFs and ask questions, receiving answers grounded strictly in the uploaded documents with file name and page number citations.

## Fixed Technical Stack
- **Python**: 3.13 in `.venv/`
- **PDF Parsing**: PyMuPDF (`import pymupdf`)
- **Chunking**: Custom chunker (~800 chars, 120-char overlap, sentence-boundary aware)
- **Embeddings**: FastEmbed (`BAAI/bge-small-en-v1.5`)
- **Vector Store**: FAISS (`faiss-cpu`) `IndexFlatIP` with L2-normalized vectors, persisted in `index/`
- **Keyword Search**: `rank-bm25` (`BM25Okapi`)
- **Hybrid Search**: Reciprocal Rank Fusion (`k = 60`) combining FAISS and BM25 rankings
- **LLM**: Ollama (`llama3.2:3b`) or Groq (`llama-3.1-8b-instant`), selected via `LLM_PROVIDER` in `.env`
- **Web UI**: Streamlit
- **Testing & Config**: `pytest`, `python-dotenv`

---

## Project Structure & File Responsibilities

### Configuration & Setup
- **`requirements.txt`**: Lists all Python dependencies (`pymupdf`, `fastembed`, `faiss-cpu`, `rank-bm25`, `ollama`, `groq`, `streamlit`, `python-dotenv`, `pytest`).
- **`.env.example`**: Template for environment variables (`LLM_PROVIDER`, `GROQ_API_KEY`, `OLLAMA_MODEL`, `GROQ_MODEL`, etc.).
- **`.gitignore`**: Excludes `.venv/`, `.env`, `index/`, `__pycache__/`, `.pytest_cache/`, and uploaded PDFs in `docs/` (keeping `.gitkeep` if needed).
- **`README.md`**: Setup instructions, environment configuration, and usage guide.

### Core RAG Package (`rag/`)
- **`rag/__init__.py`**: Marks `rag/` as a Python package and exposes key symbols if needed.
- **`rag/config.py`**: Loads `.env` via `python-dotenv` and defines configuration constants (paths for `docs/` and `index/`, chunk size `800`, overlap `120`, embedding model `BAAI/bge-small-en-v1.5`, RRF `k=60`, `LLM_PROVIDER`, and model names).
  - *Main functions/classes*: `Settings` (or config dataclass/constants), `get_settings()`.
- **`rag/ingest.py`**: Reads PDFs page-by-page using `pymupdf` and splits text into overlapping chunks at sentence boundaries.
  - *Main functions*:
    - `extract_pages(pdf_path)` — extracts `(page_number, text)` pairs from a PDF.
    - `chunk_text(text, chunk_size=800, overlap=120)` — splits text into ~800-character chunks with 120-character overlap, cutting at sentence endings where possible.
    - `ingest_pdfs(docs_dir)` — processes all PDFs in `docs/` into chunk records with metadata (`source`, `page`, `chunk_id`, `text`).
- **`rag/indexer.py`**: Generates L2-normalized embeddings with FastEmbed, builds and saves the FAISS `IndexFlatIP` index and chunk metadata/BM25 corpus to `index/`, and loads them back.
  - *Main functions*:
    - `embed_texts(texts)` — computes L2-normalized embeddings using `BAAI/bge-small-en-v1.5`.
    - `build_index(chunks, index_dir)` — builds and persists `index.faiss`, `chunks.json` (metadata + text), and BM25 data in `index/`.
    - `load_index(index_dir)` — loads the FAISS index, chunk metadata, and initializes `BM25Okapi`.
- **`rag/retriever.py`**: Performs hybrid search using FAISS and `BM25Okapi`, fusing results with Reciprocal Rank Fusion (`k = 60`).
  - *Main functions*:
    - `vector_search(query, index, chunks, top_k)` — searches FAISS `IndexFlatIP` with the normalized query embedding.
    - `bm25_search(query, bm25, chunks, top_k)` — searches `BM25Okapi` with tokenized query.
    - `reciprocal_rank_fusion(rankings, k=60)` — merges ranked lists using RRF.
    - `retrieve(query, index_dir, top_k=5)` — orchestrates hybrid search and returns top-k chunks with scores and citations.
- **`rag/generator.py`**: Builds a strict prompt instructing the LLM to answer *only* from retrieved chunks and cite `(file name, page number)`, then calls either Ollama or Groq based on `LLM_PROVIDER`.
  - *Main functions*:
    - `build_prompt(query, retrieved_chunks)` — formats context with file name and page number for each chunk.
    - `generate_answer(query, retrieved_chunks)` — dispatches to `ollama` (`llama3.2:3b`) or `groq` (`llama-3.1-8b-instant`) and returns the grounded answer.

### Application, Tests & Evaluation
- **`app.py`**: Streamlit web interface allowing students to upload PDFs to `docs/`, trigger indexing into `index/`, ask questions, and view answers with source file name and page number citations.
- **`tests/`**: `pytest` unit tests covering chunking (`test_ingest.py`), indexing/loading (`test_indexer.py`), RRF and hybrid retrieval (`test_retriever.py`), and prompt/generator behavior (`test_generator.py`).
- **`eval/`**: Evaluation scripts and sample Q&A datasets to measure retrieval accuracy and citation faithfulness.

---

## Build Order (One File Per Step)
1. `requirements.txt`
2. `.env.example`
3. `.gitignore`
4. `rag/__init__.py`
5. `rag/config.py`
6. `rag/ingest.py`
7. `rag/indexer.py`
8. `rag/retriever.py`
9. `rag/generator.py`
10. `app.py`
11. `tests/` (unit tests with `pytest`)
12. `eval/` (evaluation harness)
13. `README.md`
