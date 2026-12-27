from typing import List, Dict, Any, Optional
from src.config import (
    MODEL_PROVIDER, RETRIEVAL_MODE, RETRIEVAL_K, RETRIEVAL_THRESHOLD,
    RERANKER_MODEL, RERANK_CANDIDATES,
)
from src.models import make_embeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import re
from pathlib import Path

from rank_bm25 import BM25Okapi



DB_DIR = str(Path(__file__).resolve().parent.parent / "chroma_store")
# Each provider gets its own collection: their embeddings cannot be mixed.
COLLECTION = "youtube_chunks" if MODEL_PROVIDER == "ollama" else f"youtube_chunks_{MODEL_PROVIDER}"

_store = None

embeddings = make_embeddings()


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
    k: Optional[int] = None,
    threshold: Optional[float] = None,
    mode: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Find the best chunks for a question. `mode`, `k` and `threshold` fall back
    to RETRIEVAL_MODE, RETRIEVAL_K and RETRIEVAL_THRESHOLD from the settings."""
    mode = mode or RETRIEVAL_MODE
    k = RETRIEVAL_K if k is None else k
    threshold = RETRIEVAL_THRESHOLD if threshold is None else threshold
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown retrieval mode {mode!r}. Choose one of: {', '.join(VALID_MODES)}")
    if mode == "vector":
        return _vector_search(video_id, question, k, threshold)
    if mode == "hybrid":
        return _hybrid_search(video_id, question, k, threshold)
    return _hybrid_rerank_search(video_id, question, k, threshold)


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
   
# ---------------------------------------------------------------- hybrid search
# Words too common to help a keyword search (they appear in almost every chunk).
STOPWORDS = frozenset(
    "a an and are as at be but by can do does did for from has have how i in is it its of on or "
    "that the their this to was were what when where which who why will with you your about "
    "according video document paper".split()
)
RRF_K = 60  # standard constant for Reciprocal Rank Fusion


def _tokenize(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def _chunk_key(start_time: int, page: Any, text: str):
    return (int(start_time or 0), page, text)


def _hybrid_search(video_id: str, question: str, k: int, threshold: float) -> List[Dict[str, Any]]:
    """Meaning search + exact-word search (BM25), merged with Reciprocal Rank Fusion.

    - Meaning list: every chunk of this source scored by similarity; only those
      at or above `threshold` count. If none do, we return nothing, so the app
      still refuses questions the source does not cover (same as "vector" mode).
    - Word list: chunks that share at least one meaningful word with the question,
      best match first.
    - A chunk ranked high in both lists ends up on top.
    """
    store = get_store()
    stored = store.get(where={"video_id": video_id}, include=["metadatas"])["metadatas"]
    if not stored:
        return []

    # 1) meaning ranking over all chunks of this source
    scored = store.similarity_search_with_relevance_scores(
        query=f"search_query: {question}", k=len(stored), filter={"video_id": video_id}
    )
    chunks = {}        # key -> info about the chunk
    vector_rank = []   # keys, best first, only those passing the threshold
    for doc, score in scored:
        m = doc.metadata
        text = m.get("raw_text", doc.page_content.replace("search_document: ", ""))
        key = _chunk_key(m.get("start_time", 0), m.get("page"), text)
        chunks[key] = {"text": text, "meta": m, "score": score}
        if score >= threshold:
            vector_rank.append(key)
    if not vector_rank:
        return []

    # 2) exact-word ranking
    keys = list(chunks)
    bm25 = BM25Okapi([_tokenize(chunks[key]["text"]) or [""] for key in keys])
    word_scores = bm25.get_scores(_tokenize(question))
    word_rank = [
        key for key, ws in sorted(zip(keys, word_scores), key=lambda p: p[1], reverse=True) if ws > 0
    ]

    # 3) merge: each list gives 1/(RRF_K + rank) points; highest total wins
    points: Dict[Any, float] = {}
    for ranking in (vector_rank, word_rank):
        for rank, key in enumerate(ranking, start=1):
            points[key] = points.get(key, 0.0) + 1.0 / (RRF_K + rank)

    sources = []
    for key in sorted(points, key=points.get, reverse=True)[:k]:
        info = chunks[key]
        start_time = int(info["meta"].get("start_time", 0))
        is_document = info["meta"].get("source_type") == "document"
        sources.append({
            "text": info["text"],
            "start_time": start_time,
            "url": "" if is_document else make_url(video_id, start_time),
            "score": round(info["score"], 3),
            "source_type": "document" if is_document else "video",
            "page": info["meta"].get("page"),
        })
    return sources


# ------------------------------------------------------------- reranker
_reranker = None


def _get_reranker():
    """Load the reranker model once (the first call downloads it if needed)."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def _hybrid_rerank_search(video_id: str, question: str, k: int, threshold: float) -> List[Dict[str, Any]]:
    """Hybrid search finds more candidates than we need, then a reranker model
    reads the question together with each candidate and keeps the best k."""
    candidates = _hybrid_search(video_id, question, max(k, RERANK_CANDIDATES), threshold)
    if len(candidates) <= 1:
        return candidates
    scores = _get_reranker().predict([(question, c["text"]) for c in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)
    return [c for c, _ in ranked[:k]]


def count_chunks(video_id: str) -> int:
    return len(get_store().get(where={"video_id": video_id})["ids"])
