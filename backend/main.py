"""
main.py — FastAPI backend for DocuMind
Endpoints:
  POST /upload          — upload one or more documents
  GET  /documents       — list all loaded documents
  DELETE /documents/{id} — remove a document
  POST /chat            — RAG query (streaming)
  POST /export          — generate and return chat summary
  GET  /                — serve frontend
"""
import os
import uuid
import json
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

load_dotenv()

from parser import parse_file
from rag import add_document, remove_document, list_documents, retrieve
from llm import stream_rag_response, generate_summary

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="../frontend"), name="static")

@app.get("/")
async def root():
    return FileResponse("../frontend/index.html")


# ── Upload ────────────────────────────────────────────────────
@app.post("/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    results = []
    for file in files:
        try:
            contents = await file.read()
            pages = parse_file(contents, file.filename)
            if not pages:
                results.append({"filename": file.filename, "status": "error", "message": "No text extracted"})
                continue
            doc_id = str(uuid.uuid4())
            chunk_count = add_document(doc_id, file.filename, pages)
            results.append({
                "filename": file.filename,
                "doc_id": doc_id,
                "pages": len(pages),
                "chunks": chunk_count,
                "status": "ok",
            })
        except Exception as e:
            results.append({"filename": file.filename, "status": "error", "message": str(e)})
    return {"results": results}


# ── Documents ─────────────────────────────────────────────────
@app.get("/documents")
async def get_documents():
    return {"documents": list_documents()}

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    remove_document(doc_id)
    return {"status": "ok"}


# ── Chat (streaming RAG) ──────────────────────────────────────
class ChatRequest(BaseModel):
    query: str
    doc_ids: Optional[list[str]] = None  # None = search all docs
    history: list[dict] = []

@app.post("/chat")
async def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Empty query")

    # Retrieve relevant chunks
    chunks = retrieve(req.query, req.doc_ids, top_k=5)

    if not chunks:
        async def no_docs():
            yield "data: " + json.dumps({"type": "error", "message": "No documents loaded or no relevant content found."}) + "\n\n"
        return StreamingResponse(no_docs(), media_type="text/event-stream")

    # Stream response as Server-Sent Events
    async def generate():
        # First send the source chunks so frontend can highlight them
        yield "data: " + json.dumps({
            "type": "sources",
            "chunks": [
                {
                    "text": c["text"][:300],  # preview
                    "page": c["page"],
                    "filename": c["filename"],
                    "doc_id": c["doc_id"],
                    "score": round(c["score"], 3),
                }
                for c in chunks
            ]
        }) + "\n\n"

        # Stream LLM tokens
        import asyncio
        import queue
        import threading

        token_queue = queue.Queue()

        def run_llm():
            try:
                for token in stream_rag_response(req.query, chunks):
                    token_queue.put(token)
            except Exception as ex:
                token_queue.put(("ERROR", str(ex)))
            finally:
                token_queue.put(None)

        threading.Thread(target=run_llm, daemon=True).start()

        while True:
            token = await asyncio.to_thread(token_queue.get)
            if token is None:
                break
            if isinstance(token, tuple) and token[0] == "ERROR":
                yield "data: " + json.dumps({"type": "error", "message": token[1]}) + "\n\n"
                break
            yield "data: " + json.dumps({"type": "token", "text": token}) + "\n\n"

        yield "data: " + json.dumps({"type": "done"}) + "\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── Export ────────────────────────────────────────────────────
class ExportRequest(BaseModel):
    history: list[dict]
    doc_names: list[str]

@app.post("/export")
async def export_summary(req: ExportRequest):
    if not req.history:
        raise HTTPException(status_code=400, detail="No chat history to export")
    summary = generate_summary(req.history, req.doc_names)
    return {"summary": summary}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
