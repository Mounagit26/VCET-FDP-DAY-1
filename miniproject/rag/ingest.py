"""PDF loading and sentence-aware text chunking for DocMate."""

from pathlib import Path
import re
import pymupdf

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR


def load_pdfs(folder: str | Path) -> list[dict]:
    """Read every .pdf in folder and return non-empty page dicts."""
    folder_path = Path(folder)
    pages: list[dict] = []

    if not folder_path.exists():
        return pages

    for pdf_path in sorted(folder_path.glob("*.pdf")):
        doc = pymupdf.open(pdf_path)
        pdf_has_text = False

        # Extract text page by page (1-indexed page numbers)
        for page_idx in range(len(doc)):
            text = doc[page_idx].get_text()
            if not text or not text.strip():
                continue
            pdf_has_text = True
            pages.append({
                "source": pdf_path.name,
                "page": page_idx + 1,
                "text": text,
            })

        doc.close()

        # Warn if the entire PDF yielded no extractable text
        if not pdf_has_text:
            print(f"Warning: '{pdf_path.name}' has no extractable text (it may be a scanned PDF).")

    return pages


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split cleaned text into overlapping chunks, preferring full-stop boundaries."""
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))

        # If not at the end of text, try to cut just after a full stop
        if end < len(text):
            window = text[start:end]
            last_period = window.rfind(". ")
            if last_period != -1 and last_period > size // 3:
                end = start + last_period + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # Advance start with overlap, ensuring forward progress
        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks


def chunk_pages(
    pages: list[dict],
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Clean page text and split into overlapping chunks without mixing pages."""
    chunks: list[dict] = []
    chunk_id = 0

    for page in pages:
        # Collapse all whitespace runs into single spaces
        cleaned = re.sub(r"\s+", " ", page["text"]).strip()
        if not cleaned:
            continue

        for piece in _split_text(cleaned, size, overlap):
            chunks.append({
                "id": chunk_id,
                "source": page["source"],
                "page": page["page"],
                "text": piece,
            })
            chunk_id += 1

    return chunks


if __name__ == "__main__":
    loaded_pages = load_pdfs(DOCS_DIR)
    all_chunks = chunk_pages(loaded_pages)
    print(f"{len(loaded_pages)} pages -> {len(all_chunks)} chunks")
    if all_chunks:
        print("First chunk:", all_chunks[0])
