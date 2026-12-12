"""Turn an uploaded document (PDF, DOCX, TXT, MD) into retrievable chunks.

Output chunks have the same shape the retriever stores for videos, with a
`page` number in place of a timestamp:
    {"text": str, "page": int}
"""
import hashlib
import io
from typing import Any, Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024   # 20 MB

DOC_CHUNK_SIZE = 1000      # characters
DOC_CHUNK_OVERLAP = 150


class DocumentError(ValueError):
    """Raised for unsupported or unreadable documents."""


def make_doc_id(content: bytes) -> str:
    """Stable id from file content, so re-uploading the same file is a no-op."""
    return "doc_" + hashlib.sha256(content).hexdigest()[:12]


def _read_pdf(content: bytes) -> List[Tuple[int, str]]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise DocumentError("This PDF is password protected.")
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    except DocumentError:
        raise
    except (PdfReadError, Exception) as exc:
        raise DocumentError(f"Could not read this PDF: {exc}") from exc


def _read_docx(content: bytes) -> List[Tuple[int, str]]:
    from docx import Document

    try:
        doc = Document(io.BytesIO(content))
    except Exception as exc:
        raise DocumentError(f"Could not read this Word file: {exc}") from exc

    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    # DOCX has no fixed pages, so everything is treated as page 1.
    return [(1, "\n".join(parts))]


def _read_text(content: bytes) -> List[Tuple[int, str]]:
    for encoding in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return [(1, content.decode(encoding))]
        except UnicodeDecodeError:
            continue
    raise DocumentError("Could not decode this text file.")


def extract_pages(filename: str, content: bytes) -> List[Tuple[int, str]]:
    name = filename.lower()
    if name.endswith(".pdf"):
        return _read_pdf(content)
    if name.endswith(".docx"):
        return _read_docx(content)
    if name.endswith((".txt", ".md")):
        return _read_text(content)
    raise DocumentError(
        f"Unsupported file type. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def chunk_document(filename: str, content: bytes) -> List[Dict[str, Any]]:
    """Extract text page by page and split it into overlapping chunks."""
    if not content:
        raise DocumentError("The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise DocumentError(f"File is too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=DOC_CHUNK_SIZE, chunk_overlap=DOC_CHUNK_OVERLAP
    )

    chunks: List[Dict[str, Any]] = []
    for page_no, text in extract_pages(filename, content):
        text = text.replace("\x00", "").strip()
        if not text:
            continue
        for piece in splitter.split_text(text):
            piece = piece.strip()
            if piece:
                chunks.append({"text": piece, "page": page_no})

    if not chunks:
        raise DocumentError(
            "No readable text found. Scanned/image-only documents need OCR, which is not supported yet."
        )
    return chunks
