"""Answer generation using Ollama or Groq grounded strictly in retrieved chunks."""

import json
import os
import re
from rag.config import GROQ_MODEL, LLM_PROVIDER, MIN_SIMILARITY, OLLAMA_MODEL, TOP_K
from rag.retriever import HybridRetriever


SYSTEM_PROMPT = (
    "You are DocMate, a helpful assistant for college students. "
    "Answer the question ONLY using the provided sources. "
    "Cite the file name and page number for each fact, e.g. [file.pdf, p. 1]. "
    "If the answer is not in the provided sources, say: "
    "'I could not find that in the provided documents.'"
)


def build_messages(query: str, chunks: list[dict]) -> list[dict]:
    """Format system and user messages with numbered sources (file name and page)."""
    context_lines = []
    for i, chunk in enumerate(chunks, start=1):
        context_lines.append(
            f"[{i}] ({chunk['source']}, p. {chunk['page']}): {chunk['text']}"
        )
    context = "\n\n".join(context_lines)
    user_content = f"Sources:\n{context}\n\nQuestion: {query}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _call_ollama(messages: list[dict]) -> str:
    import ollama

    response = ollama.chat(model=OLLAMA_MODEL, messages=messages)
    return response["message"]["content"]


def _call_groq(messages: list[dict]) -> str:
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in .env.")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(model=GROQ_MODEL, messages=messages)
    return response.choices[0].message.content or ""


def answer(
    query: str,
    retriever: HybridRetriever | None = None,
    k: int = TOP_K,
    provider: str | None = None,
    source_filter: str | None = None,
) -> dict:
    """Retrieve relevant chunks and generate a grounded answer."""
    ret = retriever or HybridRetriever()
    chunks = ret.search(query, k=k, source_filter=source_filter)

    top_sim = max((c.get("similarity", 0.0) for c in chunks), default=0.0)
    if not chunks or top_sim < MIN_SIMILARITY:
        return {
            "answer": "I could not find that in the provided documents.",
            "sources": chunks,
        }

    messages = build_messages(query, chunks)
    selected_provider = (provider or LLM_PROVIDER).lower()
    if selected_provider == "groq":
        reply = _call_groq(messages)
    else:
        reply = _call_ollama(messages)

    return {"answer": reply, "sources": chunks}


def _extract_json_array(raw: str) -> list[dict]:
    """Parse and validate a JSON array of 3 MCQs from LLM output."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    data = json.loads(cleaned)
    if not isinstance(data, list) or not data:
        raise ValueError("Quiz response must be a non-empty JSON list.")

    validated: list[dict] = []
    for item in data[:3]:
        if not isinstance(item, dict):
            raise ValueError("Each quiz item must be a JSON object.")
        question = item.get("question")
        options = item.get("options")
        ans = item.get("answer")
        page = item.get("page")
        if (
            not isinstance(question, str)
            or not isinstance(options, list)
            or len(options) != 4
            or not all(isinstance(o, str) for o in options)
            or ans not in options
            or not isinstance(page, int)
        ):
            raise ValueError("Quiz item is missing required fields or has invalid format.")
        validated.append({
            "question": question,
            "options": options,
            "answer": ans,
            "page": page,
        })
    return validated


def generate_quiz(chunks: list[dict], provider: str | None = None) -> list[dict]:
    """Ask the LLM for 3 multiple-choice questions in JSON from the given chunks."""
    if not chunks:
        raise ValueError("No retrieved chunks available to generate a quiz.")

    context = "\n\n".join(
        f"({c['source']}, p. {c['page']}): {c['text']}" for c in chunks
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You create multiple-choice quizzes strictly from the provided text. "
                "Return ONLY a valid JSON array of 3 objects, each with keys: "
                '"question" (string), "options" (array of 4 strings), '
                '"answer" (string, exact match to one of the options), and "page" (integer).'
            ),
        },
        {
            "role": "user",
            "content": f"Create 3 multiple-choice questions from these sources:\n\n{context}",
        },
    ]

    selected_provider = (provider or LLM_PROVIDER).lower()
    raw = _call_groq(messages) if selected_provider == "groq" else _call_ollama(messages)
    return _extract_json_array(raw)
