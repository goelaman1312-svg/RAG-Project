import os
from dotenv import load_dotenv

load_dotenv(override=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
CHUNK_WINDOW_SEC = int(os.getenv("CHUNK_WINDOW_SEC", "30"))
CHUNK_OVERLAP_SEC = int(os.getenv("CHUNK_OVERLAP_SEC", "10"))

# How the retriever searches: "vector" (meaning search, the original behaviour),
# "hybrid" (meaning + keyword search) or "hybrid_rerank" (hybrid + reranker).
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "vector")