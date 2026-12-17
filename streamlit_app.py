"""
NovaTech RAG Chatbot — Streamlit UI (ChromaDB version)
=======================================================

PURPOSE
-------
This is the full-featured version of the chatbot UI.
It uses ChromaDB for semantic/vector search — the "proper" RAG approach
where the search understands meaning, not just keywords.

WHEN TO USE THIS FILE
---------------------
- Local development and demonstration
- When you have enough RAM (2GB+) — ChromaDB needs ~300MB after loading
- When you want to show semantic search (understands synonyms and meaning)

HOW TO RUN LOCALLY
------------------
    streamlit run streamlit_app.py
    Open: http://localhost:8501

HOW STREAMLIT WORKS
-------------------
Streamlit re-runs the entire script from top to bottom on every user interaction
(every time someone types a message, clicks a button, etc.).

This means:
- Variables defined at the top level are recreated on every re-run
- @st.cache_resource prevents load_rag() from re-running on every re-run
- st.session_state persists data across re-runs within the same browser session

DEPENDENCIES
------------
- streamlit : web UI framework — builds interactive apps in pure Python
- chromadb  : in-memory vector database for semantic document search
- openai    : client library used to call Groq's OpenAI-compatible API
- python-dotenv : loads .env file for local API key management
"""

import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

# ──────────────────────────────────────
# CONFIG
# ──────────────────────────────────────

load_dotenv()


def get_groq_api_key() -> str | None:
    """Read GROQ_API_KEY from Streamlit Secrets first, then environment/.env."""
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass

    return (
        os.getenv("GROQ_API_KEY")
        or os.getenv("groq_api_key")
    )


GROQ_API_KEY = get_groq_api_key()
GROQ_MODEL = "openai/gpt-oss-20b"

# Absolute path to the _data/ folder, resolved relative to this file.
DATA_FOLDER = os.path.join(os.path.dirname(__file__), "_data")

GREETINGS = {"hi", "hello", "hey", "hii", "hiii", "good morning", "good afternoon", "good evening"}

# ──────────────────────────────────────
# PAGE SETUP
# ──────────────────────────────────────

st.set_page_config(
    page_title="NovaTech Assistant",
    page_icon="💬",
    layout="centered"
)

st.title("NovaTech Internal Assistant")
st.caption("Ask anything about company policies, products, or procedures.")
st.divider()

# ──────────────────────────────────────
# RAG SETUP
# ──────────────────────────────────────

@st.cache_resource
def load_rag():
    """
    Read all .txt files from _data/, chunk by paragraph, and index in ChromaDB.

    Returns:
        collection   : ChromaDB collection (ready to query)
        client       : Groq API client
        chunk_id     : total number of chunks indexed (for display)
    """
    if not GROQ_API_KEY:
        st.error(
            "GROQ_API_KEY is missing. Add `GROQ_API_KEY = \"gsk_...\"` to "
            "Streamlit Cloud Secrets (or to your local `.env` file), then reboot."
        )
        st.stop()

    if not os.path.exists(DATA_FOLDER):
        st.error(f"_data/ folder not found at: {DATA_FOLDER}")
        st.stop()

    client = OpenAI(
        api_key=GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1"
    )

    chroma = chromadb.EphemeralClient()

    try:
        chroma.delete_collection("docs")
    except Exception:
        pass

    collection = chroma.create_collection("docs")

    all_chunks = []
    all_ids = []
    all_metadatas = []
    chunk_id = 0

    for filename in sorted(os.listdir(DATA_FOLDER)):
        if not filename.endswith(".txt"):
            continue

        with open(os.path.join(DATA_FOLDER, filename), "r", encoding="utf-8") as f:
            text = f.read()

        for para in text.strip().split("\n\n"):
            para = para.strip()

            if len(para) < 50:
                continue

            if para.startswith("===="):
                continue

            all_chunks.append(para)
            all_ids.append(f"chunk_{chunk_id}")
            all_metadatas.append({"source": filename, "text": para})
            chunk_id += 1

    collection.add(
        documents=all_chunks,
        ids=all_ids,
        metadatas=all_metadatas
    )

    return collection, client, chunk_id


with st.spinner("Loading and indexing company documents..."):
    collection, groq_client, total_chunks = load_rag()

st.success(f"Ready — {total_chunks} document chunks indexed.", icon="✅")
st.divider()

# ──────────────────────────────────────
# CHAT HISTORY
# ──────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# ──────────────────────────────────────
# RAG FUNCTION
# ──────────────────────────────────────

def ask_rag(question: str) -> dict:
    """
    Execute the full RAG pipeline: retrieve -> augment -> generate.

    Args:
        question: the user's natural language question

    Returns:
        dict with keys:
            "answer"  : str — the LLM-generated answer
            "sources" : list[str] — deduplicated source filenames
            "chunks"  : list[tuple] — [(chunk_text, source_file), ...]
    """
    normalized = question.strip().lower().rstrip("!?.")
    if normalized in GREETINGS:
        return {
            "answer": (
                "Hello! I'm the NovaTech Internal Assistant. Ask me a question "
                "about company policies, onboarding, products, or procedures."
            ),
            "sources": [],
            "chunks": []
        }

    results = collection.query(query_texts=[question], n_results=3)

    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]

    context = "\n\n---\n\n".join(chunks)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful NovaTech company assistant. "
                "Answer questions using ONLY the provided context. "
                "If the context does not contain enough information, "
                "say 'I don't have enough information to answer this.' "
                "Be concise and direct."
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}"
        }
    ]

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.2
    )

    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": list(dict.fromkeys(sources)),
        "chunks": list(zip(chunks, sources))
    }

# ──────────────────────────────────────
# RENDER CHAT HISTORY
# ──────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and msg.get("sources"):
            st.caption(f"Sources: {', '.join(msg['sources'])}")

            with st.expander("View retrieved document chunks"):
                for i, (chunk_text, source_file) in enumerate(msg["chunks"], 1):
                    st.markdown(f"**Chunk {i} — `{source_file}`**")
                    st.info(chunk_text)

# ──────────────────────────────────────
# CHAT INPUT
# ──────────────────────────────────────

question = st.chat_input("Ask a question about NovaTech policies or products...")

if question:
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            result = ask_rag(question)

        st.markdown(result["answer"])
        if result["sources"]:
            st.caption(f"Sources: {', '.join(result['sources'])}")

            with st.expander("View retrieved document chunks"):
                for i, (chunk_text, source_file) in enumerate(result["chunks"], 1):
                    st.markdown(f"**Chunk {i} — `{source_file}`**")
                    st.info(chunk_text)

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "chunks": result["chunks"]
    })
