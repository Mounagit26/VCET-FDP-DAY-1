"""Evaluation script for DocMate retrieval hit rate and answer accuracy."""

import json
from pathlib import Path

from rag.generator import answer
from rag.retriever import HybridRetriever


def main() -> None:
    questions_path = Path(__file__).parent / "questions.json"
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    retriever = HybridRetriever()

    answerable_total = 0
    retrieval_hits = 0
    answer_correct = 0
    answerable_sims: list[float] = []
    unanswerable_sims: list[float] = []

    for idx, item in enumerate(questions, start=1):
        q = item["question"]
        exp_file = item["expected_file"]
        exp_page = item["expected_page"]
        keyword = item["keyword"].lower()

        result = answer(q, retriever=retriever)
        reply = result["answer"]
        sources = result["sources"]

        top_sim = max((s.get("similarity", 0.0) for s in sources), default=0.0)
        passed = keyword in reply.lower()
        status = "PASS" if passed else "FAIL"
        if passed:
            answer_correct += 1

        if exp_page is not None:
            answerable_total += 1
            answerable_sims.append(top_sim)
            page_retrieved = any(
                s["source"] == exp_file and s["page"] == exp_page for s in sources
            )
            if page_retrieved:
                retrieval_hits += 1
            page_info = f"expected_page_retrieved={page_retrieved}"
        else:
            unanswerable_sims.append(top_sim)
            page_info = "expected_page_retrieved=N/A"

        print(f"Q{idx}: {status} | {page_info} | top_sim={top_sim:.4f} | {q}")

    hit_rate = (retrieval_hits / answerable_total * 100) if answerable_total else 0.0
    accuracy = (answer_correct / len(questions) * 100) if questions else 0.0

    print("\n--- Summary ---")
    print(f"Retrieval hit rate: {retrieval_hits}/{answerable_total} ({hit_rate:.1f}%)")
    print(f"Answer accuracy:    {answer_correct}/{len(questions)} ({accuracy:.1f}%)")

    if answerable_sims and unanswerable_sims:
        min_ans = min(answerable_sims)
        max_unans = max(unanswerable_sims)
        suggested = (min_ans + max_unans) / 2.0
        print(f"Lowest similarity (answerable):     {min_ans:.4f}")
        print(f"Highest similarity (not-in-docs):   {max_unans:.4f}")
        print(f"Suggested MIN_SIMILARITY:           {suggested:.4f}")


if __name__ == "__main__":
    main()
