"""End-to-end RAG pipeline: retriever -> generator.

Uses retrieve() from src/retriever.py and generate_answer() from
src/generator.py unchanged, so the whole system can be evaluated in one call.
"""
import time
from typing import Any, Dict, List, Optional

from src.config import RETRIEVAL_K, RETRIEVAL_THRESHOLD
from src.retriever import retrieve
from src.generator import generate_answer

DEFAULT_K = RETRIEVAL_K
DEFAULT_THRESHOLD = RETRIEVAL_THRESHOLD

NO_CONTEXT_ANSWER = "This is not discussed in the video."


def run_pipeline(
    video_id: str,
    question: str,
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve chunks for the question, then generate an answer from them.

    Returns a dict with:
      question, video_id, answer,
      sources           - full retriever output (text, start_time, url, score)
      retrieval_context - list of chunk texts (handy for DeepEval test cases)
      latency           - seconds spent in retrieval, generation and total
    """
    t0 = time.perf_counter()
    sources: List[Dict[str, Any]] = retrieve(video_id, question, k=k, threshold=threshold, mode=mode)
    t1 = time.perf_counter()

    if sources:
        answer = generate_answer(question, sources)
    else:
        # Nothing passed the threshold: skip the LLM call and refuse clearly.
        answer = NO_CONTEXT_ANSWER
    t2 = time.perf_counter()

    return {
        "question": question,
        "video_id": video_id,
        "answer": answer,
        "sources": sources,
        "retrieval_context": [s["text"] for s in sources],
        "latency": {
            "retrieval_s": round(t1 - t0, 3),
            "generation_s": round(t2 - t1, 3),
            "total_s": round(t2 - t0, 3),
        },
    }


if __name__ == "__main__":
    result = run_pipeline(
        "Qtl8lJwbd4g",
        "How was Darius hiding at the beginning of the challenge, and what happened to him shortly afterward?",
    )
    print("ANSWER:", result["answer"])
    for s in result["sources"]:
        print(f"  [{s['start_time']}s] score={s['score']} | {s['text'][:80]}")
    print("LATENCY:", result["latency"])
