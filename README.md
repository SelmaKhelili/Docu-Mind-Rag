<div align="center">

<br/>

<img src="docs/home-empty.png" alt="DocuMind" width="800"/>

<br/><br/>

# DocuMind

**Multi-document RAG — upload PDFs, images, and Word docs, then chat with them.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-latest-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![Groq](https://img.shields.io/badge/Groq-LLaMA_3.3_70B-orange?style=flat-square)](https://groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

---

## ✨ Features

- 📄 **Multi-format upload** — drag and drop PDFs, Word documents, and images (JPG, PNG, WEBP)
- 🔍 **Semantic search** — questions are matched to the most relevant passages using vector embeddings, not keyword search
- 💬 **Per-doc or global chat** — click a document to filter your search scope, or query all docs at once
- 🟡 **Source citations** — every answer shows the exact passage it came from, with page number and match score
- ⚡ **Streaming responses** — answers stream token by token in real time
- 📋 **Export summary** — generate and copy a structured report of your entire session
- 🖼️ **OCR support** — scanned PDFs and images are processed with Tesseract automatically

---

## 🖥️ Screenshots

<div align="center">

### Upload & Query
<img src="docs/home-query.png" alt="Chat with documents" width="750"/>

<br/><br/>

### Session Summary Export
<img src="docs/session-summary.png" alt="Export summary" width="750"/>

</div>

---

## 🏗️ Architecture

```
documind/
├── backend/
│   ├── main.py       # FastAPI server, all API endpoints
│   ├── parser.py     # Text extraction — PDF, DOCX, images (OCR)
│   ├── rag.py        # Chunking, embeddings, cosine similarity search
│   ├── llm.py        # Groq LLaMA — grounded prompt + streaming
│   ├── requirements.txt
│   └── .env          # GROQ_API_KEY
│
├── frontend/
│   └── index.html    # Full React UI — single file, no build step
│
└── docs/
    ├── home-empty.png
    ├── home-query.png
    └── session-summary.png
```

### The RAG pipeline

```
Document uploaded
       ↓
Parser extracts text per page (OCR if scanned)
       ↓
Text split into ~300 word overlapping chunks
       ↓
Each chunk → sentence-transformers → 384-dim vector
       ↓
Stored in memory (numpy array)

─────────────── query time ───────────────

User types question
       ↓
Question → same embedding model → vector
       ↓
Cosine similarity against all stored chunk vectors
       ↓
Top 5 most relevant chunks retrieved
       ↓
Chunks injected into LLaMA prompt as context
       ↓
LLaMA answers using ONLY the provided context
       ↓
Answer streams to UI + source cards highlighted
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11
- Conda (recommended on Windows)
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed and in PATH
- A free [Groq API key](https://console.groq.com)

### 1. Clone the repo

```bash
git clone https://github.com/yourusername/documind.git
cd documind
```

### 2. Create environment

```bash
conda create -n documind python=3.11
conda activate documind
```

### 3. Install dependencies

```bash
cd backend
pip install -r requirements.txt
```

> ⏳ First run downloads the embedding model (~80MB) automatically.

### 4. Add your Groq API key

Edit `backend/.env`:

```env
GROQ_API_KEY=gsk_your_key_here
```

### 5. Run

```bash
cd backend
python main.py
```

Open **http://localhost:8000** in your browser.

---

## 🔬 How RAG works

Traditional search finds documents by **keywords** — if you search "revenue", it finds pages containing that word.

RAG uses **semantic search** — your question and every text chunk are converted into high-dimensional vectors (numbers that represent *meaning*). Similar meanings end up close together in vector space. So asking *"how much money did the company make?"* finds the revenue section even if it never uses those exact words.

The LLM is then given only the retrieved chunks as context, and instructed to answer using *only* that information. This prevents hallucination — the model can't invent facts it wasn't given.

```
"how much money did the company make?"
         ↓ embed
[0.23, -0.41, 0.88, ...]   ← 384 numbers representing the question's meaning
         ↓ cosine similarity
finds: "Total revenue for FY2024 was $4.2B..."  ← closest chunk in meaning
```

---

## 🛠️ Tech Stack

| Component | Technology | Why |
|---|---|---|
| **Text extraction** | PyMuPDF + pytesseract | Handles native PDFs and scanned images |
| **Embeddings** | sentence-transformers `all-MiniLM-L6-v2` | Small (80MB), fast, great semantic quality |
| **Vector search** | NumPy cosine similarity | No external DB needed, runs in memory |
| **LLM** | LLaMA 3.3 70B on Groq | Best open-source quality, fast streaming |
| **Backend** | FastAPI + SSE | Server-Sent Events for real-time token streaming |
| **Frontend** | React 18 (no build step) | Single HTML file, zero toolchain |

---

## 💡 Things I learned building this

- **Chunking strategy matters** — chunks too small lose context, too large dilute the relevant signal. 300 words with 50-word overlap is a solid default.
- **Embedding models are surprisingly small** — `all-MiniLM-L6-v2` is only 80MB and runs on CPU in milliseconds, yet produces embeddings that genuinely capture semantic meaning.
- **Cosine similarity vs dot product** — you need to normalize vectors first. Two chunks can have similar *direction* (meaning) but different *magnitude* (length). Cosine similarity captures direction only, which is what we want.
- **Grounding the LLM** — telling the model to answer *only* from the provided context is what makes RAG trustworthy. Without that instruction, the model would blend retrieved facts with hallucinated ones.

---

## 📄 License

MIT — do whatever you want with it.

---

<div align="center">
  <sub>Built as Day 2 of a 30-day AI challenge 🚀</sub>
</div>
