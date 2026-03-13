"""
rag_chain.py — Load FAISS index and build RAG chain.
LLM:        Groq (FREE — llama3)
Embeddings: HuggingFace (FREE — runs locally)
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableMap

INDEX_DIR   = Path(__file__).parent.parent / "faiss_index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHAT_MODEL  = "llama-3.3-70b-versatile"  # free on Groq

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a research assistant specializing in audio deepfake detection.
Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have enough information in the provided papers to answer this."

Context:
{context}

Question: {question}

Answer (be concise and cite the paper name when referencing specific findings):"""
)


def load_chain():
    if not INDEX_DIR.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {INDEX_DIR}. "
            "Run `python src/ingest.py` first."
        )

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
            "GROQ_API_KEY not set. "
            "Get a free key at https://console.groq.com and add it to .env"
        )

    embeddings = HuggingFaceEmbeddings(
        model_name    = EMBED_MODEL,
        model_kwargs  = {"device": "cpu"},
        encode_kwargs = {"normalize_embeddings": True},
    )

    vectorstore = FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectorstore.as_retriever(
        search_type   = "similarity",
        search_kwargs = {"k": 5},
    )

    llm = ChatGroq(
        model       = CHAT_MODEL,
        temperature = 0.1,
        max_tokens  = 800,
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        RunnableMap({
            "context":  retriever | format_docs,
            "question": RunnablePassthrough(),
        })
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    return retriever, chain


def format_sources(source_docs: list) -> list:
    seen, sources = set(), []
    for doc in source_docs:
        meta = doc.metadata
        key  = (meta.get("source", ""), meta.get("page", ""))
        if key not in seen:
            seen.add(key)
            sources.append({
                "file":    meta.get("source", "Unknown"),
                "title":   meta.get("title",  "Unknown"),
                "page":    meta.get("page",   "N/A"),
                "excerpt": doc.page_content[:200].strip() + "...",
            })
    return sources