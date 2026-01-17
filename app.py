import os
import csv
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from src.rag import RAGEngine, RAGConfig


# Streamlit page setup (simple + clean)
st.set_page_config(page_title="Customer Support RAG", layout="wide")


def vector_store_ready() -> bool:
    """
    The app depends on the FAISS index built by scripts/prepare_vectors.py.

    If these files are missing, the app can't retrieve anything.
    """
    return (Path("vector_store") / "faiss.index").exists() and (Path("vector_store") / "meta.jsonl").exists()


def save_feedback(query: str, answer: str, rating: str, notes: str) -> None:
    """
    Simple feedback loop:
    - We store feedback locally in feedback/feedback.csv
    - Later you can use this file to improve prompts and measure quality.
    """
    feedback_dir = Path("feedback")
    feedback_dir.mkdir(exist_ok=True)

    feedback_file = feedback_dir / "feedback.csv"
    is_new_file = not feedback_file.exists()

    with feedback_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # Add header row only once
        if is_new_file:
            writer.writerow(["timestamp_utc", "query", "answer", "rating", "notes"])

        writer.writerow([datetime.utcnow().isoformat(), query, answer, rating, notes])


def main():
    # Load environment variables from .env
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        st.error("OPENAI_API_KEY is missing. Put your key in a .env file (project root).")
        st.stop()

    # These can be changed in .env without editing code
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    embed_model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

    st.title("AI Customer Support Assistant (RAG)")
    st.caption("Local FAISS vector store + OpenAI embeddings + LLM response generation")

    # Sidebar controls
    with st.sidebar:
        st.header("Settings")

        top_k = st.slider("Top-K retrieved tickets", min_value=1, max_value=10, value=5)

        st.divider()
        st.header("System status")

        if vector_store_ready():
            st.success("Vector store found ✅")
        else:
            st.warning("Vector store missing ❌")
            st.write("Run this once from the project root:")
            st.code("python scripts/prepare_vectors.py", language="bash")

    # Main input area
    st.subheader("Ask a customer question")

    query = st.text_input(
        "Example: “I forgot my password, what do I do?”",
        value="I forgot my password, what do I do?"
    )

    # This button triggers the main workflow
    if st.button("Generate response", type="primary"):
        if not vector_store_ready():
            st.error("Vector store is missing. Run: python scripts/prepare_vectors.py")
            st.stop()

        # Create OpenAI client
        client = OpenAI(api_key=api_key)

        # Load RAG engine (FAISS index + metadata)
        cfg = RAGConfig(
            vector_dir=Path("vector_store"),
            model=model,
            embed_model=embed_model,
            top_k=top_k
        )
        engine = RAGEngine(client, cfg)

        # 1) Retrieve
        with st.spinner("Retrieving relevant tickets..."):
            hits = engine.retrieve(query, top_k=top_k)

        st.markdown("### Retrieved tickets (top matches)")
        for h in hits:
            with st.expander(f"Ticket {h.get('ticket_id')} | Score: {h.get('score'):.4f}"):
                st.write(f"**Category:** {h.get('category')}")
                st.write(f"**Intent:** {h.get('intent')}")
                st.write(f"**Flags:** {h.get('flags')}")
                st.write(f"**Instruction:** {h.get('instruction')}")
                st.write(f"**Response:** {h.get('response')}")

        # 2) Generate answer
        st.markdown("### Final answer")
        with st.spinner("Generating answer..."):
            answer = engine.generate_answer(query, hits)

        st.write(answer)

        # 3) Feedback (optional but important for "end-to-end" story)
        st.divider()
        st.markdown("### Feedback")

        rating = st.selectbox("Rate the answer", ["👍 Good", "😐 Okay", "👎 Bad"])
        notes = st.text_area("Notes (optional)", placeholder="What was missing or incorrect?")

        if st.button("Save feedback"):
            save_feedback(query, answer, rating, notes)
            st.success("Saved to feedback/feedback.csv ✅")


if __name__ == "__main__":
    main()
