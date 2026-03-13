"""
app.py — Flask REST API for the RAG pipeline.

Endpoints:
  GET  /health      -> liveness check
  POST /ask         -> {question} -> {answer, sources, latency_sec}
  GET  /index-info  -> papers indexed
"""

import os
import sys
import time
import logging
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))
from src.rag_chain import load_chain, format_sources

app = Flask(__name__, static_folder="static")
CORS(app)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

log.info("Loading RAG chain...")
retriever, chain = None, None
try:
    retriever, chain = load_chain()
    log.info("RAG chain ready.")
except Exception as e:
    log.error(f"Could not load chain: {e}")


@app.get("/health")
def health():
    return jsonify({
        "status":      "ok" if chain else "degraded",
        "chain_ready": chain is not None,
        "model":       "llama3-8b-8192 (Groq)",
        "embeddings":  "all-MiniLM-L6-v2 (HuggingFace local)",
    })


@app.post("/ask")
def ask():
    if chain is None:
        return jsonify({"error": "RAG chain not loaded. Run `python src/ingest.py` first."}), 503

    body     = request.get_json(silent=True) or {}
    question = (body.get("question") or "").strip()

    if not question:
        return jsonify({"error": "Field 'question' is required."}), 400
    if len(question) > 1000:
        return jsonify({"error": "Question too long (max 1000 chars)."}), 400

    log.info(f"Question: {question[:80]}")
    start = time.time()

    try:
        # Get answer from chain
        answer = chain.invoke(question)

        # Get source docs separately from retriever
        source_docs = retriever.invoke(question)
        sources     = format_sources(source_docs)
    except Exception as e:
        log.error(f"Chain error: {e}")
        return jsonify({"error": "Failed to generate answer.", "detail": str(e)}), 500

    return jsonify({
        "question":    question,
        "answer":      answer.strip(),
        "sources":     sources,
        "model":       "llama3-8b-8192",
        "latency_sec": round(time.time() - start, 2),
    })


@app.get("/index-info")
def index_info():
    papers_dir = Path("papers")
    index_dir  = Path("faiss_index")
    papers     = [f.name for f in papers_dir.glob("*.pdf")] if papers_dir.exists() else []
    return jsonify({
        "indexed":     index_dir.exists() and any(index_dir.iterdir()),
        "paper_count": len(papers),
        "papers":      papers,
    })


@app.get("/")
def serve_ui():
    return send_from_directory("static", "index.html")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("FLASK_DEBUG", "0") == "1")