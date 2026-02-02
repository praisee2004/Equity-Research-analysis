import streamlit as st
from langchain.schema import Document

from backend import (
    load_documents_from_urls,
    load_text_from_notes,
    create_vector_db_from_documents,
    ask_question
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Equity Research Analysis",
    layout="centered"
)

st.title("📚 Equity Research Analysis")
st.write("Ask questions from website(s) or notes using Retrieval-Augmented Generation (RAG)")

# ---------------- INPUT TYPE ----------------
input_type = st.radio(
    "Choose input type:",
    ["Website URL", "Notes / Text"]
)

documents = []

# ---------------- URL INPUT ----------------
if input_type == "Website URL":
    st.write("Enter up to 3 website URLs (one per line)")
    urls_input = st.text_area(
        "Website URLs",
        height=120,
        placeholder="https://example.com/page1\nhttps://example.com/page2"
    )

    if urls_input.strip():
        urls = [u.strip() for u in urls_input.splitlines() if u.strip()]

        if len(urls) > 3:
            st.warning("⚠️ Please enter at most 3 URLs.")
        else:
            with st.spinner("🔎 Loading website content..."):
                documents = load_documents_from_urls(urls)

# ---------------- NOTES INPUT ----------------
else:
    notes = st.text_area(
        "Paste your notes or text here",
        height=200,
        placeholder="Paste any research notes, articles, or reports here..."
    )

    if notes.strip():
        text = load_text_from_notes(notes)
        documents = [
            Document(
                page_content=text,
                metadata={"source": "User Notes"}
            )
        ]

# ---------------- QUESTION INPUT ----------------
question = st.text_input(
    "Ask your question",
    placeholder="e.g. What is Tata Motors known for?"
)

# ---------------- ACTION BUTTON ----------------
if st.button("Get Answer"):
    if not documents:
        st.warning("⚠️ Please provide website URLs or notes first.")
    elif not question.strip():
        st.warning("⚠️ Please enter a question.")
    else:
        with st.spinner("📚 Creating knowledge base..."):
            db = create_vector_db_from_documents(documents)

        with st.spinner("🤖 Generating answer..."):
            answer, sources = ask_question(db, question)

        # ---------------- OUTPUT ----------------
        st.subheader("✅ Answer")

        # ✅ FORCE multi-line rendering
        st.markdown(answer.replace("\n", "  \n"))

        st.subheader("🔍 Source Evidence")

        shown_sources = set()
        for s in sources:
            if s["source"] in shown_sources:
                continue
            shown_sources.add(s["source"])

            st.markdown(f"🔗 **{s['source']}**")
            st.text(s["preview"])
