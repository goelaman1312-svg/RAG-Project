import json
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.config import CHUNK_WINDOW_SEC, CHUNK_OVERLAP_SEC
from src.documents import chunk_document, make_doc_id, DocumentError, MAX_UPLOAD_BYTES, SUPPORTED_EXTENSIONS
from src.generator import llm, build_prompt, generate_answer
from src.retriever import retrieve, is_ingested, add_chunks, add_document_chunks, count_chunks
from src.youtube import extract_video_id, get_overlapping_time_chunks, TranscriptError

app = FastAPI(title="LectureLens API", description="RAG-powered Q&A over YouTube videos and documents.", version="2.0.0")

NOT_FOUND_MESSAGE = "This topic is not discussed in the source."


# ---------------------------------------------------------------- schemas
class IngestRequest(BaseModel):
    video_url_or_id: str


class IngestResponse(BaseModel):
    video_id: str          # for documents this is the document id
    message: str
    total_chunks: int
    source_type: str = "video"
    name: Optional[str] = None


class ChatRequest(BaseModel):
    video_id: str
    question: str


class SourceChunk(BaseModel):
    text: str
    start_time: int
    url: str
    score: Optional[float] = None
    source_type: str = "video"
    page: Optional[int] = None


class ChatResponse(BaseModel):
    answer: str
    source_chunks: List[SourceChunk]


# -------------------------------------------------------------- endpoints
@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    return {"status": "healthy", "service": "LectureLens API"}


@app.post("/api/v1/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
def ingest_video(payload: IngestRequest):
    try:
        video_id = extract_video_id(payload.video_url_or_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if is_ingested(video_id):
        return {"video_id": video_id, "message": "Already indexed.", "total_chunks": count_chunks(video_id)}

    try:
        chunks = get_overlapping_time_chunks(video_id, CHUNK_WINDOW_SEC, CHUNK_OVERLAP_SEC)
    except TranscriptError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))
    if not chunks:
        raise HTTPException(status_code=400, detail="No transcript data found to index.")

    add_chunks(video_id, chunks)
    return {"video_id": video_id, "message": "Video indexed successfully.", "total_chunks": len(chunks)}


@app.post("/api/v1/ingest/document", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_document(file: UploadFile = File(...)):
    filename = file.filename or "document"
    if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    doc_id = make_doc_id(content)

    if is_ingested(doc_id):
        return {"video_id": doc_id, "message": "Already indexed.", "total_chunks": count_chunks(doc_id),
                "source_type": "document", "name": filename}

    try:
        chunks = chunk_document(filename, content)
    except DocumentError as e:
        raise HTTPException(status_code=400, detail=str(e))

    add_document_chunks(doc_id, filename, chunks)
    return {"video_id": doc_id, "message": "Document indexed successfully.", "total_chunks": len(chunks),
            "source_type": "document", "name": filename}


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    sources = retrieve(payload.video_id, payload.question)
    if not sources:
        return {"answer": NOT_FOUND_MESSAGE, "source_chunks": []}

    return {"answer": generate_answer(payload.question, sources), "source_chunks": sources}


@app.post("/api/v1/chat/stream")
def chat_stream(payload: ChatRequest):
    sources = retrieve(payload.video_id, payload.question)

    def event_generator():
        yield json.dumps({"type": "sources", "data": sources}) + "\n"

        if not sources:
            yield json.dumps({"type": "token", "data": NOT_FOUND_MESSAGE}) + "\n"
            return

        try:
            for chunk in llm.stream(build_prompt(payload.question, sources)):
                yield json.dumps({"type": "token", "data": chunk.content}) + "\n"
        except Exception:
            yield json.dumps({"type": "token", "data": "\n\n⚠️ The model stopped responding. Please try again."}) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")
