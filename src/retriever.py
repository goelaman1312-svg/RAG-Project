from typing import List, Dict, Any, Optional
from src.config import OLLAMA_BASE_URL, RETRIEVAL_MODE
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from pathlib import Path



DB_DIR = str(Path(__file__).resolve().parent.parent / "chroma_store")
COLLECTION = "youtube_chunks"

_store = None

embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=OLLAMA_BASE_URL)


def get_store() -> Chroma:
    global _store
    if _store is None:
        _store = Chroma(
            collection_metadata={"hnsw:space": "cosine"},
            collection_name=COLLECTION,
            persist_directory=DB_DIR,
            embedding_function=embeddings,
        )
    return _store 

def is_ingested(video_id: str) -> bool:
    found = get_store().get(where={"video_id": video_id}, limit=1)
    return len(found["ids"]) > 0

def add_chunks(video_id: str, chunks: List[Dict[str, Any]]) -> None:
    docs = [
        Document(
            page_content=f"search_document: {c['text']}",
            metadata={"video_id": video_id, "start_time": c["start_time"], "raw_text": c["text"]},
        )
        for c in chunks
    ]
    get_store().add_documents(docs)


def add_document_chunks(doc_id: str, filename: str, chunks: List[Dict[str, Any]]) -> None:
    """Store uploaded-document chunks. `doc_id` goes in the same `video_id`
    metadata field, so retrieve() and is_ingested() work for documents too."""
    docs = [
        Document(
            page_content=f"search_document: {c['text']}",
            metadata={
                "video_id": doc_id,
                "start_time": 0,
                "page": int(c["page"]),
                "source_type": "document",
                "filename": filename,
                "raw_text": c["text"],
            },
        )
        for c in chunks
    ]
    get_store().add_documents(docs)


def make_url(video_id: str, start_time:int)-> str:
    return f"https://www.youtube.com/watch?v={video_id}&t={start_time}s"

VALID_MODES = ("vector", "hybrid", "hybrid_rerank")


def retrieve(
    video_id: str,
    question: str,
    k: int = 4,
    threshold: float = 0.20,
    mode: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Find the best chunks for a question. `mode` picks the search method;
    when not given, RETRIEVAL_MODE from the settings is used."""
    mode = mode or RETRIEVAL_MODE
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown retrieval mode {mode!r}. Choose one of: {', '.join(VALID_MODES)}")
    if mode != "vector":
        raise NotImplementedError(f"Retrieval mode {mode!r} is not built yet.")
    return _vector_search(video_id, question, k, threshold)


def _vector_search(video_id: str, question: str, k: int, threshold: float) -> List[Dict[str, Any]]:
    """Meaning search only (the original behaviour)."""
    results = get_store().similarity_search_with_relevance_scores(
        query=f"search_query: {question}", k=k, filter={"video_id": video_id}
    )

    sources = []
    for doc, score in results:
        if score >= threshold:
            start_time = int(doc.metadata.get("start_time", 0))
            is_document = doc.metadata.get("source_type") == "document"
            sources.append({
                "text": doc.metadata.get("raw_text", doc.page_content.replace("search_document: ", "")),
                "start_time": start_time,
                "url": "" if is_document else make_url(video_id, start_time),
                "score": round(score, 3),
                "source_type": "document" if is_document else "video",
                "page": doc.metadata.get("page"),
            })

    return sources
   
def count_chunks(video_id: str) -> int:
    return len(get_store().get(where={"video_id": video_id})["ids"])
