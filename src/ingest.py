"""
ingest.py — Load PDFs from /papers, chunk, embed (HuggingFace, FREE), save FAISS index.

Usage:
    python src/ingest.py
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

PAPERS_DIR = Path(__file__).parent.parent / "papers"
INDEX_DIR  = Path(__file__).parent.parent / "faiss_index"

CHUNK_SIZE    = 800
CHUNK_OVERLAP = 100
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"  # free, runs locally


def load_pdfs(papers_dir: Path) -> list:
    pdf_files = list(papers_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"[!] No PDFs found in {papers_dir}")
        print("    Add your research papers there and re-run.")
        sys.exit(1)

    print(f"[+] Found {len(pdf_files)} PDF(s):")
    all_docs = []

    for pdf_path in pdf_files:
        print(f"    Loading: {pdf_path.name}")
        try:
            loader = PyPDFLoader(str(pdf_path))
            docs   = loader.load()

            for doc in docs:
                doc.metadata["source"] = pdf_path.name
                doc.metadata["title"]  = pdf_path.stem.replace("_", " ")

            all_docs.extend(docs)
            print(f"    -> {len(docs)} pages loaded")
        except Exception as e:
            print(f"    [!] Skipping {pdf_path.name}: {e}")

    print(f"\n[+] Total pages loaded: {len(all_docs)}")
    return all_docs


def chunk_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        separators    = ["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    # Filter out empty chunks
    chunks = [c for c in chunks if len(c.page_content.strip()) > 50]
    print(f"[+] Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def build_faiss_index(chunks: list) -> None:
    print(f"\n[+] Loading embedding model (downloads once, ~90MB)...")
    print(f"    Model: {EMBED_MODEL}")

    embeddings = HuggingFaceEmbeddings(
        model_name = EMBED_MODEL,
        model_kwargs = {"device": "cpu"},
        encode_kwargs = {"normalize_embeddings": True},
    )

    print(f"[+] Embedding {len(chunks)} chunks locally (no API cost)...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"[✓] FAISS index saved to: {INDEX_DIR}")


def main():
    print("=" * 50)
    print("  RAG Ingestion Pipeline (FREE version)")
    print("  Embeddings: HuggingFace (local, no cost)")
    print("=" * 50)

    docs   = load_pdfs(PAPERS_DIR)
    chunks = chunk_documents(docs)

    if not chunks:
        print("[!] No chunks created. Your PDFs may be scanned images.")
        print("    Try downloading text-based PDFs from arxiv.org")
        sys.exit(1)

    build_faiss_index(chunks)
    print("\n[✓] Done! Now run: python app.py")


if __name__ == "__main__":
    main()