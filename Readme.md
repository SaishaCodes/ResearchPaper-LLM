# 🎙️ DeepFakeRadar — Research Q&A

> An end-to-end Retrieval-Augmented Generation (RAG) system for querying audio deepfake detection research papers using natural language.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-3.0-black?style=flat-square&logo=flask)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green?style=flat-square)
![Groq](https://img.shields.io/badge/LLM-Groq%20LLaMA3-orange?style=flat-square)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## 📌 What is this?

**DeepFakeRadar** lets you upload audio deepfake detection research papers (PDFs) and ask natural language questions about them — getting precise answers with exact paper citations and page numbers.

Built as a portfolio project to demonstrate end-to-end RAG engineering: from PDF ingestion → semantic chunking → vector embeddings → LLM retrieval → REST API → deployed UI.

---

## ✨ Features

- 📄 **Multi-paper ingestion** — load any number of research PDFs
- 🔍 **Semantic search** — finds relevant chunks using vector similarity (FAISS)
- 🤖 **LLM-powered answers** — LLaMA 3.3 70B via Groq for fast, accurate responses
- 📚 **Source citations** — every answer links back to the paper + page number
- 🌐 **REST API** — clean Flask endpoints, easy to integrate
- 💻 **Chat UI** — minimal browser interface, no frontend framework needed
- 🐳 **Docker ready** — single command to containerize
- 🚀 **Railway deploy** — one-click cloud deployment

---

## 🏗️ Architecture

```
papers/ (PDFs)
    ↓
src/ingest.py
    ├── PyPDFLoader          → extract text
    ├── RecursiveTextSplitter → chunk (800 tokens, 100 overlap)
    └── HuggingFace Embeddings (all-MiniLM-L6-v2, local) → FAISS index

app.py (Flask API)
    ↓
src/rag_chain.py
    ├── FAISS retriever   → top-5 relevant chunks
    ├── Groq LLaMA 3.3   → generate answer with citations
    └── format_sources() → deduplicated paper + page refs

static/index.html (Chat UI)
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/deepfakeradar.git
cd deepfakeradar

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

### 2. Set up environment

```bash
cp .env.example .env
```

Edit `.env`:
```
GROQ_API_KEY=your_groq_key_here     # free at console.groq.com
FLASK_DEBUG=0
PORT=5000
```

### 3. Add research papers

Drop PDF files into the `papers/` folder. Good starting papers:
- [AASIST](https://arxiv.org/abs/2110.01200) — Audio Anti-Spoofing
- [ASVspoof 2019](https://arxiv.org/abs/1904.05441) — Benchmark dataset
- [RawBoost](https://arxiv.org/abs/2111.02840) — Data augmentation
- Any paper from your own research domain!

### 4. Ingest papers

```bash
python src/ingest.py
```

Output:
```
[+] Found 4 PDF(s)
    Loading: aasist.pdf -> 12 pages loaded
[+] Split into 184 chunks
[+] Embedding locally (no API cost)...
[✓] FAISS index saved!
```

### 5. Run

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) 🎉

---

## 🔌 API Reference

### `POST /ask`
Ask a question about the indexed papers.

**Request:**
```json
{
  "question": "What is the EER of AASIST on ASVspoof 2019?"
}
```

**Response:**
```json
{
  "question": "What is the EER of AASIST on ASVspoof 2019?",
  "answer": "According to the AASIST paper, the model achieves an EER of 0.83% on the ASVspoof 2019 LA evaluation set...",
  "sources": [
    {
      "file": "2110.01200v1.pdf",
      "title": "AASIST",
      "page": 4,
      "excerpt": "Table 1 shows the performance comparison..."
    }
  ],
  "model": "llama-3.3-70b-versatile",
  "latency_sec": 1.84
}
```

### `GET /health`
```json
{ "status": "ok", "chain_ready": true, "model": "llama-3.3-70b-versatile" }
```

### `GET /index-info`
```json
{ "indexed": true, "paper_count": 4, "papers": ["aasist.pdf", "..."] }
```

---

## 🐳 Docker

```bash
docker-compose up --build
```

---

## ☁️ Deploy to Railway

1. Push to GitHub
2. Go to [railway.app](https://railway.app) → New Project → Deploy from GitHub
3. Add environment variable: `GROQ_API_KEY`
4. Railway auto-detects the Dockerfile → deploys in ~2 minutes

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| API | Flask 3.0 |
| RAG Framework | LangChain 0.3 |
| LLM | LLaMA 3.3 70B via Groq (free) |
| Embeddings | all-MiniLM-L6-v2 via HuggingFace (local, free) |
| Vector Store | FAISS (Facebook AI) |
| PDF Parsing | PyPDF |
| Containerization | Docker + docker-compose |
| Deployment | Railway |

---

## 💰 Cost

| Component | Cost |
|---|---|
| Embeddings | **$0** — runs locally on CPU |
| LLM (Groq) | **$0** — free tier |
| Deployment (Railway) | **$0** — free tier |
| **Total** | **$0** |

---

## 📁 Project Structure

```
deepfakeradar/
├── app.py                  # Flask API
├── src/
│   ├── ingest.py           # PDF → chunks → FAISS index
│   └── rag_chain.py        # Retriever + LLM chain
├── static/
│   └── index.html          # Chat UI
├── papers/                 # Drop your PDFs here
├── faiss_index/            # Auto-generated vector index
├── Dockerfile
├── docker-compose.yml
├── railway.json
├── requirements.txt
└── .env.example
```

---

## 🙋 About

Built by **Saisha Suresh Bore** — CS undergraduate at IIIT Dharwad and IEEE published researcher in audio deepfake detection.

- 📧 saishabore6@gmail.com
- 🔗 [LinkedIn](https://www.linkedin.com/in/saisha-suresh-bore-47544328a)

---

## 📜 License

MIT — free to use, modify, and distribute.