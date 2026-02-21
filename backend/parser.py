"""
parser.py — extracts text + page info from PDF, DOCX, and images
Returns a list of pages: [{"page": 1, "text": "...", "source": "filename.pdf"}]
"""
import fitz  # pymupdf
import pytesseract
from PIL import Image
from docx import Document as DocxDocument
import io
import os

def parse_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    pages = []
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        # If page has no text (scanned PDF), OCR it
        if not text:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img).strip()
        if text:
            pages.append({"page": i + 1, "text": text, "source": filename})
    doc.close()
    return pages

def parse_image(file_bytes: bytes, filename: str) -> list[dict]:
    img = Image.open(io.BytesIO(file_bytes))
    text = pytesseract.image_to_string(img).strip()
    if text:
        return [{"page": 1, "text": text, "source": filename}]
    return []

def parse_docx(file_bytes: bytes, filename: str) -> list[dict]:
    doc = DocxDocument(io.BytesIO(file_bytes))
    pages = []
    # Group paragraphs into ~500 word chunks simulating "pages"
    chunk, chunk_num, word_count = [], 1, 0
    for para in doc.paragraphs:
        t = para.text.strip()
        if not t:
            continue
        chunk.append(t)
        word_count += len(t.split())
        if word_count >= 500:
            pages.append({"page": chunk_num, "text": "\n".join(chunk), "source": filename})
            chunk, chunk_num, word_count = [], chunk_num + 1, 0
    if chunk:
        pages.append({"page": chunk_num, "text": "\n".join(chunk), "source": filename})
    return pages

def parse_file(file_bytes: bytes, filename: str) -> list[dict]:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return parse_pdf(file_bytes, filename)
    elif ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"):
        return parse_image(file_bytes, filename)
    elif ext == ".docx":
        return parse_docx(file_bytes, filename)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
