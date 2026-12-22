import os
from dotenv import load_dotenv

load_dotenv(override=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
CHUNK_WINDOW_SEC = int(os.getenv("CHUNK_WINDOW_SEC", "30"))
CHUNK_OVERLAP_SEC = int(os.getenv("CHUNK_OVERLAP_SEC", "10"))

# How the retriever searches: "vector" (meaning search, the original behaviour),
# "hybrid" (meaning + keyword search) or "hybrid_rerank" (hybrid + reranker).
# Defaults below were chosen by the Step 5 tuning (eval/results/tuning_step5.json).
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid_rerank")
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))                    # chunks given to the answer model
RETRIEVAL_THRESHOLD = float(os.getenv("RETRIEVAL_THRESHOLD", "0.50"))  # minimum meaning-similarity score

# Reranker (used by the "hybrid_rerank" mode): a small model that re-scores the
# candidate chunks against the question. Downloaded once from Hugging Face.
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "8"))
