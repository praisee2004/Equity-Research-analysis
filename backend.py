import requests
from bs4 import BeautifulSoup

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

from transformers import pipeline


# -----------------------------
# 1. TEXT INGESTION (URL)
# -----------------------------
def load_documents_from_urls(urls: list[str]):
    documents = []
    headers = {"User-Agent": "Mozilla/5.0 (RAG Project)"}

    for url in urls:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        for p in soup.find_all("p"):
            clean_para = p.get_text(strip=True)
            if len(clean_para) > 120:
                documents.append(
                    Document(
                        page_content=clean_para,
                        metadata={"source": url}
                    )
                )

    return documents


def load_text_from_notes(notes: str) -> str:
    return notes.strip()


# -----------------------------
# 2. VECTOR DATABASE
# -----------------------------
def create_vector_db_from_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(chunks, embeddings)


# -----------------------------
# 3. LLM
# -----------------------------
llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=200
)


def ask_question(db, question: str):
    docs = db.similarity_search(question, k=6)

    # ---- Build clean, limited context ----
    clean_chunks = []
    for doc in docs:
        text = doc.page_content.replace("\n", " ").strip()
        if len(text) > 200:
            clean_chunks.append(text)

    context = "\n\n".join(clean_chunks[:4])

    prompt = (
        "Answer the question using ONLY the context below.\n"
        "Write a clear answer in 2 to 3 sentences.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        "Answer:"
    )

    result = llm(prompt)
    raw_answer = result[0]["generated_text"].strip()

    # ---- Remove prompt leakage ----
    if "Answer:" in raw_answer:
        raw_answer = raw_answer.split("Answer:")[-1].strip()

    # ---- GUARANTEED multi-line answer (2–3 lines) ----
    words = raw_answer.split()
    lines = []
    current = []

    for word in words:
        current.append(word)
        if len(current) >= 14:
            lines.append(" ".join(current))
            current = []
        if len(lines) == 3:
            break

    if current and len(lines) < 3:
        lines.append(" ".join(current))

    raw_answer = "\n".join(lines).strip()

    if not raw_answer.endswith("."):
        raw_answer += "."

    if not raw_answer:
        raw_answer = "The answer could not be generated clearly from the provided sources."

    # ---- Select ONE long evidence paragraph (≈10+ lines) ----
    source = None
    preview = None

    for doc in docs:
        para = doc.page_content.strip()
        if len(para.split()) >= 180:
            source = doc.metadata.get("source")
            preview = para
            break

    if not source:
        source = docs[0].metadata.get("source")
        preview = docs[0].page_content

    sources = [{
        "source": source,
        "preview": preview
    }]

    return raw_answer, sources
