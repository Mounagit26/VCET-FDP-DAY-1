"""Streamlit web interface for DocMate."""

from pathlib import Path
import streamlit as st

from rag.config import DOCS_DIR, INDEX_DIR, LLM_PROVIDER, TOP_K
from rag.indexer import build_index
from rag.retriever import HybridRetriever
import rag.generator as generator


st.set_page_config(page_title="DocMate", page_icon="📚", layout="wide")
st.title("DocMate — Course PDF Q&A")


@st.cache_resource
def get_retriever() -> HybridRetriever:
    """Load and cache the HybridRetriever."""
    return HybridRetriever(INDEX_DIR)


def index_exists() -> bool:
    """Check whether the FAISS index and chunk metadata exist."""
    return (INDEX_DIR / "faiss.index").exists() and (INDEX_DIR / "chunks.json").exists()


with st.sidebar:
    st.header("Documents & Settings")

    uploaded_files = st.file_uploader(
        "Upload course PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Build index", use_container_width=True):
        try:
            DOCS_DIR.mkdir(parents=True, exist_ok=True)
            if uploaded_files:
                for uploaded in uploaded_files:
                    dest = DOCS_DIR / Path(uploaded.name).name
                    dest.write_bytes(uploaded.getbuffer())

            with st.spinner("Indexing PDFs..."):
                num_chunks, _ = build_index(DOCS_DIR, INDEX_DIR)

            get_retriever.clear()
            st.success(f"Indexed {num_chunks} chunks.")
        except Exception as exc:
            st.error(f"Could not build index: {exc}")

    st.subheader("PDFs in docs/")
    pdf_files = sorted(DOCS_DIR.glob("*.pdf")) if DOCS_DIR.exists() else []
    if pdf_files:
        for pdf in pdf_files:
            st.write(f"- {pdf.name}")
    else:
        st.caption("No PDFs in docs/ yet.")

    st.divider()
    doc_options = ["All documents"] + [pdf.name for pdf in pdf_files]
    selected_doc = st.selectbox("Filter by document", options=doc_options)
    source_filter = None if selected_doc == "All documents" else selected_doc

    top_k = st.slider("Number of chunks", min_value=2, max_value=8, value=max(2, min(8, TOP_K)))

    providers = ["ollama", "groq"]
    default_idx = 0 if LLM_PROVIDER.lower() != "groq" else 1
    provider = st.radio("LLM Provider", options=providers, index=default_idx)


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.markdown(f"**{src['source']} (p. {src['page']})**")
                    st.caption(src["text"][:300])

if not index_exists():
    st.info("No index found yet. Please upload PDFs in the sidebar and click **Build index**.")
else:
    if prompt := st.chat_input("Ask a question about your course PDFs..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                retriever = get_retriever()
                with st.spinner("Searching and generating answer..."):
                    result = generator.answer(
                        prompt,
                        retriever=retriever,
                        k=top_k,
                        provider=provider,
                        source_filter=source_filter,
                    )

                if isinstance(result, dict):
                    answer_text = result.get("answer", "")
                    sources = result.get("sources", [])
                else:
                    answer_text = str(result)
                    sources = []

                st.markdown(answer_text)
                if sources:
                    with st.expander("Sources"):
                        for src in sources:
                            st.markdown(f"**{src['source']} (p. {src['page']})**")
                            st.caption(src["text"][:300])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                })
                st.session_state.last_sources = sources
                st.session_state.pop("quiz", None)
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")

    if st.session_state.get("last_sources"):
        if st.button("Quiz me"):
            try:
                with st.spinner("Generating quiz..."):
                    st.session_state.quiz = generator.generate_quiz(
                        st.session_state.last_sources,
                        provider=provider,
                    )
            except Exception as exc:
                st.error(f"Could not generate quiz: {exc}")

    if st.session_state.get("quiz"):
        st.subheader("Quick Quiz")
        with st.form("quiz_form"):
            user_answers = []
            for idx, q in enumerate(st.session_state.quiz, start=1):
                choice = st.radio(
                    f"Q{idx}. {q['question']}",
                    options=q["options"],
                    key=f"quiz_q_{idx}",
                )
                user_answers.append(choice)
            submitted = st.form_submit_button("Submit quiz")

        if submitted:
            score = sum(
                1
                for q, ans in zip(st.session_state.quiz, user_answers)
                if ans == q["answer"]
            )
            st.success(f"Score: {score} / {len(st.session_state.quiz)}")
            for idx, (q, ans) in enumerate(zip(st.session_state.quiz, user_answers), start=1):
                if ans == q["answer"]:
                    st.write(f"Q{idx}: Correct! (Source: p. {q['page']})")
                else:
                    st.write(f"Q{idx}: Incorrect. Correct answer: **{q['answer']}** (Source: p. {q['page']})")
